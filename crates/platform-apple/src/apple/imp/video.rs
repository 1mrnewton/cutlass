//! VideoToolbox decode and encode.
//!
//! A decoded frame stays a retained pixel buffer, named by a platform token.
//! [`to_cpu`] copies that buffer to tightly packed RGBA. VideoToolbox itself
//! is asked for BGRA. A caller that asks for [`PixelFormat::Yuv420p`] gets
//! CPU 4:2:0 instead: VideoToolbox writes video-range NV12 and the planes are
//! copied out as packed Y, then U, then V. A decoder from
//! [`open_surface_decoder`] keeps that NV12 buffer as a [`Surface`] instead,
//! which preview samples in place and which copies its planes out only when
//! asked.
//!
//! Decode is asynchronous. A push submits its unit and returns the pictures
//! that have finished, so the next unit is read while the hardware works.
//! VideoToolbox finishes pictures in decode order. They are held for the
//! stream's reorder depth and leave in display order, each with its own
//! timestamp. A unit the
//! hardware rejects later is an error on the push that collects it. `drain`
//! waits for every picture still held. A session the hardware will not open is
//! [`CodecError::Unsupported`], so the factory can try a software codec.
//! A session the system invalidates, as iOS does when the app leaves the
//! foreground, is opened again on the same format by the next push or reset.
//! VP8 has no framework format id.
//!
//! The H.264 and HEVC encoders are given video-range NV12 that
//! `cutlass-color` made, not BGRA. VideoToolbox's own conversion drops the
//! fraction of each sample instead of rounding it, so white came out as 234,
//! and takes each chroma sample from one pixel of four. ProRes is given BGRA,
//! which VideoToolbox converts at ten bits. A session names the color its
//! parameters name, in the bitstream and the format description.

use std::collections::{HashMap, VecDeque};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cutlass_decode::{
    CodecError, CodecId, CodecParams, ColorMatrix, ColorPrimaries, ColorRange, Decoder,
    MatrixCoefficients, Output, Packet, PictureInfo, PictureOutput, PictureSamples, PixelFormat,
    Surface, Transfer,
};
use cutlass_encode::{AudioInput, CpuFrame, Encoder, FrameInput, FrameTime, PictureInput};

use super::cf::{self, Cf};
use super::sys::{self, CMSampleTimingInfo};
use crate::limits::{self, even_picture};
use crate::nal::{self, AvcConfig, Nal};
use crate::reorder::{self, Reorder};
use crate::status::{open_status, session_lost, unit_status};

const H264: u32 = u32::from_be_bytes(*b"avc1");
const HEVC: u32 = u32::from_be_bytes(*b"hvc1");
const AV1: u32 = u32::from_be_bytes(*b"av01");
const VP9: u32 = u32::from_be_bytes(*b"vp09");
const MPEG4: u32 = u32::from_be_bytes(*b"mp4v");
const MPEG2: u32 = u32::from_be_bytes(*b"mp2v");
const MJPEG: u32 = u32::from_be_bytes(*b"jpeg");
const PRORES: u32 = u32::from_be_bytes(*b"apcn");

struct Decompress {
    raw: *mut std::ffi::c_void,
}

impl Decompress {
    /// Release held pictures and wait until every callback has run.
    fn flush(&self) -> sys::OSStatus {
        // SAFETY: `raw` is the live session this owner made and has not yet
        // released. Both calls block until VideoToolbox has emitted every
        // frame, so no callback runs after they return.
        unsafe {
            let finished = sys::VTDecompressionSessionFinishDelayedFrames(self.raw);
            let waited = sys::VTDecompressionSessionWaitForAsynchronousFrames(self.raw);
            if finished != 0 { finished } else { waited }
        }
    }
}

impl Drop for Decompress {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.flush();
            // SAFETY: `raw` is live and owned by this value (Create rule), so
            // it is invalidated and released once, here, after the flush has
            // run every callback.
            unsafe {
                sys::VTDecompressionSessionInvalidate(self.raw);
                sys::CFRelease(self.raw);
            }
        }
    }
}

// SAFETY: a decompression session is not tied to the thread that made it.
// `Decompress` is not `Sync`, so its owner calls it from one thread at a time;
// the output callback only touches the `Sync` `Finished`.
unsafe impl Send for Decompress {}

struct Queue {
    packets: Vec<Packet>,
    attached: bool,
    /// The parameter sets the first keyframe carried: what the file's
    /// track says every later frame is coded with.
    config: Option<Vec<u8>>,
    /// The callback heard that the session can encode nothing more.
    lost: bool,
    /// A session opened again codes with other parameter sets than the
    /// file's track holds, so its frames would not decode there.
    changed: bool,
}

struct FrameMeta {
    pts: i64,
    duration: i64,
    timescale: u32,
}

/// What the output callback writes into. The session's refcon points here.
struct Finished {
    planar: bool,
    /// A planar picture stays an IOSurface-backed [`Surface`].
    surface: bool,
    /// The session reported it can decode nothing more.
    lost: AtomicBool,
    pictures: Mutex<VecDeque<Result<PictureOutput, CodecError>>>,
}

pub struct VideoDecoder {
    codec: CodecId,
    width: u32,
    height: u32,
    extra: Vec<u8>,
    format: Option<Cf>,
    /// Dropped before `finished`, so no callback outlives it.
    session: Option<Decompress>,
    finished: Box<Finished>,
    /// Finished pictures waiting for display order.
    reorder: Reorder<PictureOutput>,
}

pub struct VideoEncoder {
    codec: CodecId,
    width: u32,
    height: u32,
    bitrate: i32,
    /// Cap each second at the bitrate.
    constant: bool,
    /// The VideoToolbox codec type; for ProRes, the profile's.
    kind: u32,
    tags: ColorTags,
    session: *mut std::ffi::c_void,
    /// The session's refcon. The session is released before this is.
    output: Arc<EncodeOutput>,
    drained: bool,
    cancel: Arc<AtomicBool>,
}

/// CoreVideo's names for the color a session's pictures are in, each null
/// when the parameters do not name it.
#[derive(Clone, Copy)]
struct ColorTags {
    primaries: *const std::ffi::c_void,
    transfer: *const std::ffi::c_void,
    matrix: *const std::ffi::c_void,
}

impl ColorTags {
    /// Pictures are converted to limited-range BT.709 Y′CbCr, so any other
    /// matrix or range is [`CodecError::Unsupported`] and never a wrong tag.
    /// So are primaries or a transfer CoreVideo has no name for here.
    fn of(params: &CodecParams) -> Result<Self, CodecError> {
        const UNNAMED: CodecError = CodecError::Unsupported { what: "color" };
        if params.range == ColorRange::Full {
            return Err(UNNAMED);
        }
        // SAFETY: CoreVideo constants, set at load and never written.
        unsafe {
            Ok(Self {
                primaries: match params.primaries {
                    ColorPrimaries::Unspecified => ptr::null(),
                    ColorPrimaries::Bt709 => sys::kCVImageBufferColorPrimaries_ITU_R_709_2,
                    ColorPrimaries::Bt601 => sys::kCVImageBufferColorPrimaries_SMPTE_C,
                    ColorPrimaries::Bt2020 => sys::kCVImageBufferColorPrimaries_ITU_R_2020,
                    _ => return Err(UNNAMED),
                },
                transfer: match params.transfer {
                    Transfer::Unspecified => ptr::null(),
                    Transfer::Bt709 => sys::kCVImageBufferTransferFunction_ITU_R_709_2,
                    Transfer::Bt2020 => sys::kCVImageBufferTransferFunction_ITU_R_2020,
                    Transfer::Hlg => sys::kCVImageBufferTransferFunction_ITU_R_2100_HLG,
                    Transfer::Pq => sys::kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,
                    _ => return Err(UNNAMED),
                },
                matrix: match params.matrix {
                    MatrixCoefficients::Unspecified => ptr::null(),
                    MatrixCoefficients::Bt709 => sys::kCVImageBufferYCbCrMatrix_ITU_R_709_2,
                    _ => return Err(UNNAMED),
                },
            })
        }
    }

    /// Each session property with its value, leaving out what is not named.
    fn properties(
        self,
    ) -> impl Iterator<Item = (*const std::ffi::c_void, *const std::ffi::c_void)> {
        // SAFETY: VideoToolbox constants, set at load and never written.
        let keys = unsafe {
            [
                sys::kVTCompressionPropertyKey_ColorPrimaries,
                sys::kVTCompressionPropertyKey_TransferFunction,
                sys::kVTCompressionPropertyKey_YCbCrMatrix,
            ]
        };
        Self::named(keys, self)
    }

    /// Each pixel buffer attachment with its value. The samples are always
    /// BT.709 Y′CbCr, so the matrix is attached even when it is not named:
    /// VideoToolbox would otherwise guess it and might convert them again.
    fn attachments(
        self,
    ) -> impl Iterator<Item = (*const std::ffi::c_void, *const std::ffi::c_void)> {
        // SAFETY: CoreVideo constants, set at load and never written.
        let (keys, matrix) = unsafe {
            (
                [
                    sys::kCVImageBufferColorPrimariesKey,
                    sys::kCVImageBufferTransferFunctionKey,
                    sys::kCVImageBufferYCbCrMatrixKey,
                ],
                sys::kCVImageBufferYCbCrMatrix_ITU_R_709_2,
            )
        };
        Self::named(keys, Self { matrix, ..self })
    }

    fn named(
        keys: [*const std::ffi::c_void; 3],
        tags: Self,
    ) -> impl Iterator<Item = (*const std::ffi::c_void, *const std::ffi::c_void)> {
        keys.into_iter()
            .zip([tags.primaries, tags.transfer, tags.matrix])
            .filter(|(_, value)| !value.is_null())
    }
}

/// The pixel format an encoder for `codec` is given.
fn source_pixel(codec: CodecId) -> u32 {
    match codec {
        CodecId::H264 | CodecId::Hevc => sys::NV12,
        _ => sys::BGRA,
    }
}

/// What the compression callback reads and writes. The session's refcon
/// points here rather than at the encoder, and nothing ever borrows it
/// mutably (the queue is behind its mutex), so the callback's shared
/// reference never aliases the owner's `&mut VideoEncoder`.
struct EncodeOutput {
    codec: CodecId,
    queue: Mutex<Queue>,
}

// SAFETY: `session` is a compression session, which is not tied to the thread
// that made it, and the encoder owns it. `tags` points at constant strings. `VideoEncoder` is not `Sync`, so one
// thread calls it at a time. The output callback runs on VideoToolbox's
// thread but only touches the `Sync` `EncodeOutput`.
unsafe impl Send for VideoEncoder {}

pub fn open_decoder(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(video_decoder(params, false)?))
}

/// As [`open_decoder`], but a 4:2:0 picture stays in its IOSurface as a
/// [`Surface`] instead of being copied out.
pub fn open_surface_decoder(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(video_decoder(params, true)?))
}

fn video_decoder(params: &CodecParams, surface: bool) -> Result<VideoDecoder, CodecError> {
    let _ = codec_type(params.codec)?;
    let (width, height) = video_size(params.width, params.height)?;
    let mut decoder = VideoDecoder {
        codec: params.codec,
        width,
        height,
        extra: params.extra.clone(),
        format: None,
        session: None,
        finished: Box::new(Finished {
            planar: params.pixel == PixelFormat::Yuv420p,
            surface,
            lost: AtomicBool::new(false),
            pictures: Mutex::new(VecDeque::new()),
        }),
        reorder: Reorder::new(reorder::MAX_DEPTH),
    };
    if !params.extra.is_empty() || needs_sized_format(params.codec) {
        decoder.open_format(&params.extra)?;
    }
    Ok(decoder)
}

pub fn open_encoder(params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
    Ok(video_encoder(params)?)
}

fn video_encoder(params: &CodecParams) -> Result<Box<VideoEncoder>, CodecError> {
    let kind = encoder_type(params)?;
    let (width, height) = video_size(params.width, params.height)?;
    if params.pixel == PixelFormat::Yuv420p {
        return Err(CodecError::Unsupported {
            what: "yuv picture",
        });
    }
    let bitrate = target_bitrate(params);
    let tags = ColorTags::of(params)?;
    let mut encoder = Box::new(VideoEncoder {
        codec: params.codec,
        width,
        height,
        bitrate,
        constant: params.constant_rate,
        kind,
        tags,
        session: ptr::null_mut(),
        output: Arc::new(EncodeOutput {
            codec: params.codec,
            queue: Mutex::new(Queue {
                packets: Vec::new(),
                attached: false,
                config: None,
                lost: false,
                changed: false,
            }),
        }),
        drained: false,
        cancel: Arc::new(AtomicBool::new(false)),
    });
    encoder.session = create_compress(
        params.codec,
        kind,
        (width, height),
        bitrate,
        params.constant_rate,
        tags,
        encoder.refcon(),
    )?;
    Ok(encoder)
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        self.release_session();
    }
}

impl Decoder for VideoDecoder {
    fn codec(&self) -> CodecId {
        self.codec
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        limits::packet_ok(packet.data.len())?;
        if self.finished.lost.swap(false, Ordering::AcqRel) {
            self.reopen()?;
        }
        if self.session.is_none() {
            if let Some(extra) = config_of(packet) {
                self.open_format(extra)?;
            } else if let Some(extra) = in_band_config(self.codec, &packet.data)? {
                self.open_format(&extra)?;
            }
        }
        // The first submit gives its unit to the sample buffer, so a retry
        // on a new session builds the unit again.
        let mut status = self.submit(access_unit(self.codec, &packet.data)?, packet)?;
        if session_lost(status) {
            self.reopen()?;
            status = self.submit(access_unit(self.codec, &packet.data)?, packet)?;
        }
        unit_status(status, "videotoolbox")?;
        self.collect()
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        if let Some(session) = self.session.as_ref() {
            unit_status(session.flush(), "videotoolbox")?;
        }
        let mut outputs = self.collect()?;
        let mut held = Vec::new();
        self.reorder.flush(&mut held);
        outputs.extend(held.into_iter().map(Output::Picture));
        Ok(outputs)
    }

    fn reset(&mut self) {
        if self.finished.lost.swap(false, Ordering::AcqRel) {
            let _ = self.reopen();
            return;
        }
        if let Some(session) = self.session.as_ref() {
            let _ = session.flush();
            self.drop_in_flight();
            return;
        }
        self.format = None;
        if !self.extra.is_empty() || needs_sized_format(self.codec) {
            let extra = self.extra.clone();
            let _ = self.open_format(&extra);
        }
    }
}

impl VideoDecoder {
    fn open_format(&mut self, extra: &[u8]) -> Result<(), CodecError> {
        if self.session.is_some() {
            return Ok(());
        }
        let format = if needs_sized_format(self.codec) {
            sized_format(self.codec, self.width, self.height)?
        } else {
            parameter_format(self.codec, extra)?
        };
        let session = create_decompress(&format, self.surface(), self.refcon())?;
        self.reorder = Reorder::new(reorder_depth(self.codec, extra));
        self.format = Some(format);
        self.session = Some(session);
        Ok(())
    }

    /// Replace a session the system invalidated with a new one on the same
    /// format. The pictures in flight go with the old one. A session that
    /// will not open is tried again on the next push.
    fn reopen(&mut self) -> Result<(), CodecError> {
        // Dropping the old session waits for its callbacks first.
        self.session = None;
        self.drop_in_flight();
        let Some(format) = self.format.as_ref() else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "parameter sets",
            });
        };
        match create_decompress(format, self.surface(), self.refcon()) {
            Ok(session) => {
                self.session = Some(session);
                Ok(())
            }
            Err(error) => {
                self.finished.lost.store(true, Ordering::Release);
                Err(error)
            }
        }
    }

    /// Hand `access` to the session, which owns it from here on. The status
    /// is the session's own, so a lost session can be told apart from a bad
    /// unit.
    fn submit(&self, access: Vec<u8>, packet: &Packet) -> Result<sys::OSStatus, CodecError> {
        let (Some(session), Some(format)) = (self.session.as_ref(), self.format.as_ref()) else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "parameter sets",
            });
        };
        if access.is_empty() {
            return Ok(0);
        }
        let timescale = if packet.timescale == 0 {
            30
        } else {
            packet.timescale
        };
        decode_access(session.raw, format, access, packet.pts, timescale)
    }

    /// Drop the finished pictures and the ones held for display order.
    fn drop_in_flight(&mut self) {
        let finished: Vec<PictureOutput> = lock_pictures(&self.finished)
            .drain(..)
            .filter_map(Result::ok)
            .collect();
        for picture in finished.iter().chain(self.reorder.clear().iter()) {
            if let PictureSamples::Platform { token } = picture.samples() {
                let _ = release_buffer(token);
            }
        }
    }

    /// The pixel format VideoToolbox writes.
    fn surface(&self) -> Option<u32> {
        if self.finished.planar {
            Some(sys::NV12)
        } else if needs_sized_format(self.codec) {
            None
        } else {
            Some(sys::BGRA)
        }
    }

    /// The session's refcon: the [`Finished`] its callback writes into.
    fn refcon(&self) -> *mut std::ffi::c_void {
        let refcon: *const Finished = &raw const *self.finished;
        refcon.cast_mut().cast()
    }
}

impl VideoDecoder {
    /// Move finished pictures into the reorder buffer and return the ones it
    /// releases, in display order. An error stops the move. The pictures
    /// released before it are returned now and the error on the next call.
    fn collect(&mut self) -> Result<Vec<Output>, CodecError> {
        let mut released = Vec::new();
        let mut queue = lock_pictures(&self.finished);
        while let Some(next) = queue.pop_front() {
            match next {
                Ok(picture) => self.reorder.push(picture.pts(), picture, &mut released),
                Err(err) if released.is_empty() => return Err(err),
                Err(err) => {
                    queue.push_front(Err(err));
                    break;
                }
            }
        }
        Ok(released.into_iter().map(Output::Picture).collect())
    }
}

/// How many pictures the stream may finish ahead of display order.
///
/// H.264 and HEVC read their sequence parameter set; one that does not parse
/// holds [`reorder::MAX_DEPTH`]. MPEG-2 and MPEG-4 hold one anchor. Every
/// other codec here finishes in display order.
fn reorder_depth(codec: CodecId, extra: &[u8]) -> usize {
    match codec {
        CodecId::H264 => nal::avc_config(extra)
            .ok()
            .and_then(|config| config.sps.first().and_then(|sps| reorder::h264_depth(sps)))
            .unwrap_or(reorder::MAX_DEPTH),
        CodecId::Hevc => nal::read_hevc_sets(extra)
            .ok()
            .and_then(|config| {
                config
                    .nals
                    .iter()
                    .find(|set| nal::hevc_type(set) == Some(33))
                    .and_then(|sps| reorder::hevc_depth(sps))
            })
            .unwrap_or(reorder::MAX_DEPTH),
        CodecId::Mpeg2 | CodecId::Mpeg4 => 1,
        _ => 0,
    }
}

fn lock_pictures(
    finished: &Finished,
) -> std::sync::MutexGuard<'_, VecDeque<Result<PictureOutput, CodecError>>> {
    match finished.pictures.lock() {
        Ok(guard) => guard,
        Err(poison) => poison.into_inner(),
    }
}

impl Encoder for VideoEncoder {
    fn codec(&self) -> CodecId {
        self.codec
    }

    fn push(&mut self, _input: &AudioInput) -> Result<Vec<Packet>, CodecError> {
        Err(CodecError::Unsupported {
            what: "audio input",
        })
    }

    fn push_picture(&mut self, _input: &PictureInput) -> Result<Vec<Packet>, CodecError> {
        Err(CodecError::Unsupported {
            what: "picture input",
        })
    }

    fn push_frame(&mut self, input: &FrameInput) -> Result<Vec<Packet>, CodecError> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(CodecError::Cancelled);
        }
        if self.session.is_null() {
            return Err(CodecError::Unsupported {
                what: "videotoolbox",
            });
        }
        match input {
            FrameInput::Cpu(frame) => {
                let (width, height, bytes, time) = cpu_rgba(frame, self.width, self.height)?;
                let buffer = if source_pixel(self.codec) == sys::NV12 {
                    nv12_buffer(width, height, bytes, self.tags)?
                } else {
                    source_buffer(sys::BGRA, width, height, |buffer| write_bgra(buffer, bytes))?
                };
                self.encode_image(buffer.as_mut(), time)
            }
            FrameInput::Platform(frame) => {
                if frame.width() != self.width || frame.height() != self.height {
                    return Err(CodecError::Unsupported { what: "frame" });
                }
                let time = frame.time();
                let token = frame.token();
                self.encode_token(token, time)
            }
        }
    }

    fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
        if self.drained || self.session.is_null() {
            self.drained = true;
            return Ok(Vec::new());
        }
        // SAFETY: `session` is live (checked non-null above). An invalid time
        // completes every pending frame; callbacks finish before it returns.
        let status =
            unsafe { sys::VTCompressionSessionCompleteFrames(self.session, cf::time_invalid()) };
        self.drained = true;
        if status != 0 {
            clear_queue(&self.output.queue);
            return unit_status(status, "videotoolbox").map(|()| Vec::new());
        }
        Ok(take_packets(&self.output.queue))
    }

    fn reset(&mut self) {
        self.release_session();
        self.drained = false;
        clear_queue(&self.output.queue);
        if let Ok(session) = create_compress(
            self.codec,
            self.kind,
            (self.width, self.height),
            self.bitrate,
            self.constant,
            self.tags,
            self.refcon(),
        ) {
            self.session = session;
        }
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

impl VideoEncoder {
    fn encode_token(&mut self, token: u64, time: FrameTime) -> Result<Vec<Packet>, CodecError> {
        with_pixel_buffer(token, |image| {
            // SAFETY: `with_pixel_buffer` holds a retain on `image`, a
            // `CVPixelBuffer`, for this closure.
            let format = unsafe { sys::CVPixelBufferGetPixelFormatType(image) };
            if format != sys::BGRA {
                return Err(CodecError::Unsupported {
                    what: "pixel format",
                });
            }
            self.encode_image(image, time)
        })?
    }

    fn encode_image(
        &mut self,
        image: *mut std::ffi::c_void,
        time: FrameTime,
    ) -> Result<Vec<Packet>, CodecError> {
        let force = {
            let queue = lock_queue(&self.output.queue);
            !queue.attached && queue.packets.is_empty()
        };
        let mut status = self.submit(image, time, force)?;
        if session_lost(status) {
            // iOS invalidates a hardware session when the app leaves the
            // foreground. The frame goes to a new one, which starts on a
            // keyframe, so the movie carries on from here.
            self.reopen()?;
            status = self.submit(image, time, true)?;
        }
        if status != 0 {
            clear_queue(&self.output.queue);
            return unit_status(status, "videotoolbox").map(|()| Vec::new());
        }
        let mut queue = lock_queue(&self.output.queue);
        if queue.changed {
            queue.packets.clear();
            return Err(CodecError::Unsupported {
                what: "videotoolbox parameter sets",
            });
        }
        Ok(std::mem::take(&mut queue.packets))
    }

    /// Hand `image` to the session and wait for its packet. The status is
    /// the session's own, from the call or from its callback, so a lost
    /// session can be told apart from a bad frame.
    fn submit(
        &mut self,
        image: *mut std::ffi::c_void,
        time: FrameTime,
        force: bool,
    ) -> Result<sys::OSStatus, CodecError> {
        let mut meta = FrameMeta {
            pts: time.pts(),
            duration: time.duration(),
            timescale: time.timescale(),
        };
        let properties = if force { Some(force_keyframe()?) } else { None };
        // SAFETY: `session` is live (checked by the caller, and `reopen`
        // fails rather than leave a null one) and `image` is a live
        // `CVPixelBuffer` the caller holds; the session retains it.
        // `properties` is a live dictionary or null. The source refcon points
        // at `meta` on this stack, which `encode_output` reads; the
        // `CompleteFrames` below runs every callback before `meta` goes away.
        let status = unsafe {
            sys::VTCompressionSessionEncodeFrame(
                self.session,
                image,
                cf::time(meta.pts, i32::try_from(meta.timescale).unwrap_or(30)),
                cf::time(meta.duration, i32::try_from(meta.timescale).unwrap_or(30)),
                properties.as_ref().map(Cf::as_ptr).unwrap_or(ptr::null()),
                (&raw mut meta).cast(),
                ptr::null_mut(),
            )
        };
        if status != 0 {
            return Ok(status);
        }
        // SAFETY: `session` is live. An invalid time completes every pending
        // frame, so the callback for `meta` has run when this returns.
        let flushed =
            unsafe { sys::VTCompressionSessionCompleteFrames(self.session, cf::time_invalid()) };
        if flushed != 0 {
            return Ok(flushed);
        }
        if std::mem::take(&mut lock_queue(&self.output.queue).lost) {
            return Ok(crate::status::INVALID_SESSION);
        }
        Ok(0)
    }

    /// Replace a session the system invalidated with a new one of the same
    /// settings. What the old one left half done goes with it.
    fn reopen(&mut self) -> Result<(), CodecError> {
        self.release_session();
        {
            let mut queue = lock_queue(&self.output.queue);
            queue.packets.clear();
            queue.lost = false;
        }
        self.session = create_compress(
            self.codec,
            self.kind,
            (self.width, self.height),
            self.bitrate,
            self.constant,
            self.tags,
            self.refcon(),
        )?;
        Ok(())
    }

    /// The session's refcon: the [`EncodeOutput`] its callback writes into.
    fn refcon(&self) -> *mut std::ffi::c_void {
        Arc::as_ptr(&self.output).cast_mut().cast()
    }

    fn release_session(&mut self) {
        if !self.session.is_null() {
            // SAFETY: `session` is live and owned by this encoder (Create
            // rule); it is invalidated and released once, then nulled.
            // `encode_image` and `drain` complete every frame they submit, so
            // no callback that reads `output` is pending.
            unsafe {
                sys::VTCompressionSessionInvalidate(self.session);
                sys::CFRelease(self.session);
            }
            self.session = ptr::null_mut();
        }
    }
}

fn video_size(width: u32, height: u32) -> Result<(u32, u32), CodecError> {
    match even_picture(width, height) {
        Ok(()) => Ok((width, height)),
        Err(CodecError::Limit { .. }) => Err(CodecError::Unsupported {
            what: "picture size",
        }),
        Err(err) => Err(err),
    }
}

fn needs_sized_format(codec: CodecId) -> bool {
    !matches!(codec, CodecId::H264 | CodecId::Hevc)
}

fn codec_type(codec: CodecId) -> Result<u32, CodecError> {
    match codec {
        CodecId::H264 => Ok(H264),
        CodecId::Hevc => Ok(HEVC),
        CodecId::Av1 => Ok(AV1),
        CodecId::Vp9 => Ok(VP9),
        CodecId::Mpeg4 => Ok(MPEG4),
        CodecId::Mpeg2 => Ok(MPEG2),
        CodecId::Mjpeg => Ok(MJPEG),
        CodecId::Prores => Ok(PRORES),
        CodecId::Vp8 => Err(CodecError::Unsupported { what: "vp8" }),
        _ => Err(CodecError::Unsupported {
            what: "videotoolbox",
        }),
    }
}

/// ProRes profiles VideoToolbox writes, named by their sample entry.
const PRORES_PROFILES: [&[u8; 4]; 4] = [b"apco", b"apcs", b"apcn", b"apch"];

/// The codec type to compress with. A ProRes encoder takes its profile's
/// four-character code from `params.extra`, and 422 when there is none.
fn encoder_type(params: &CodecParams) -> Result<u32, CodecError> {
    let kind = codec_type(params.codec)?;
    if params.codec != CodecId::Prores || params.extra.is_empty() {
        return Ok(kind);
    }
    PRORES_PROFILES
        .iter()
        .find(|code| params.extra.as_slice() == code.as_slice())
        .map(|code| u32::from_be_bytes(**code))
        .ok_or(CodecError::Unsupported {
            what: "prores profile",
        })
}

fn target_bitrate(params: &CodecParams) -> i32 {
    if params.bitrate != 0 {
        return i32::try_from(params.bitrate).unwrap_or(i32::MAX);
    }
    let pixels = u64::from(params.width).saturating_mul(u64::from(params.height));
    let guess = pixels.saturating_mul(8).max(64_000);
    i32::try_from(guess).unwrap_or(i32::MAX)
}

fn config_of(packet: &Packet) -> Option<&[u8]> {
    packet.side.iter().find_map(|side| match side {
        cutlass_decode::SideData::Config(bytes) if !bytes.is_empty() => Some(bytes.as_slice()),
        _ => None,
    })
}

fn in_band_config(codec: CodecId, data: &[u8]) -> Result<Option<Vec<u8>>, CodecError> {
    if length_framed(data) {
        return Ok(None);
    }
    let nals = match nal::annex_b(data) {
        Ok(nals) => nals,
        Err(_) => return Ok(None),
    };
    match codec {
        CodecId::H264 => {
            let sps: Vec<Vec<u8>> = nals
                .iter()
                .filter(|nal| nal::h264_type(&nal.bytes) == Some(7))
                .map(|nal| nal.bytes.clone())
                .collect();
            let pps: Vec<Vec<u8>> = nals
                .iter()
                .filter(|nal| nal::h264_type(&nal.bytes) == Some(8))
                .map(|nal| nal.bytes.clone())
                .collect();
            if sps.is_empty() || pps.is_empty() {
                return Ok(None);
            }
            let profile = sps[0].get(1).copied().unwrap_or(0x42);
            let compatibility = sps[0].get(2).copied().unwrap_or(0);
            let level = sps[0].get(3).copied().unwrap_or(0x1f);
            Ok(Some(nal::write_avc_config(&AvcConfig {
                length_size: 4,
                profile,
                compatibility,
                level,
                sps,
                pps,
            })?))
        }
        CodecId::Hevc => {
            let sets: Vec<Vec<u8>> = nals
                .iter()
                .filter(|nal| matches!(nal::hevc_type(&nal.bytes), Some(32..=34)))
                .map(|nal| nal.bytes.clone())
                .collect();
            if sets.is_empty() {
                return Ok(None);
            }
            Ok(Some(nal::write_hevc_envelope(&sets)?))
        }
        _ => Ok(None),
    }
}

/// Four-byte NAL lengths that cover every byte of `data`.
///
/// A container packet is length framed. Its prefix can read as a start
/// code: a NAL of 256 to 511 bytes begins `00 00 01`. So length framing is
/// tried before Annex B.
fn length_framed(data: &[u8]) -> bool {
    nal::split_lengths(data, 4).is_ok()
}

fn access_unit(codec: CodecId, data: &[u8]) -> Result<Vec<u8>, CodecError> {
    if !matches!(codec, CodecId::H264 | CodecId::Hevc) || length_framed(data) {
        return Ok(data.to_vec());
    }
    if let Ok(nals) = nal::annex_b(data) {
        let vcl: Vec<Nal> = nals
            .into_iter()
            .filter(|nal| !is_parameter_set(codec, &nal.bytes))
            .collect();
        if vcl.is_empty() {
            return Ok(Vec::new());
        }
        return nal::annex_b_to_length(&nal::to_annex_b(&vcl));
    }
    let _ = nal::split_lengths(data, 4)?;
    Ok(data.to_vec())
}

fn is_parameter_set(codec: CodecId, nal: &[u8]) -> bool {
    match codec {
        CodecId::H264 => matches!(nal::h264_type(nal), Some(7..=9)),
        CodecId::Hevc => matches!(nal::hevc_type(nal), Some(32..=34)),
        _ => false,
    }
}

fn parameter_format(codec: CodecId, extra: &[u8]) -> Result<Cf, CodecError> {
    match codec {
        CodecId::H264 => {
            let config =
                nal::avc_config(extra).map_err(|_| CodecError::Unsupported { what: "avcC" })?;
            h264_format(&config)
        }
        CodecId::Hevc => {
            let config =
                nal::read_hevc_sets(extra).map_err(|_| CodecError::Unsupported { what: "hvcC" })?;
            hevc_format(&config.nals)
        }
        _ => Err(CodecError::Unsupported {
            what: "videotoolbox",
        }),
    }
}

fn h264_format(config: &AvcConfig) -> Result<Cf, CodecError> {
    let sets: Vec<&[u8]> = config
        .sps
        .iter()
        .chain(config.pps.iter())
        .map(Vec::as_slice)
        .collect();
    parameter_sets(sets.as_slice(), true)
}

fn hevc_format(nals: &[Vec<u8>]) -> Result<Cf, CodecError> {
    let sets: Vec<&[u8]> = nals.iter().map(Vec::as_slice).collect();
    parameter_sets(sets.as_slice(), false)
}

fn parameter_sets(nals: &[&[u8]], h264: bool) -> Result<Cf, CodecError> {
    let pointers: Vec<*const u8> = nals.iter().map(|nal| nal.as_ptr()).collect();
    let sizes: Vec<usize> = nals.iter().map(|nal| nal.len()).collect();
    let mut out = ptr::null_mut();
    // SAFETY: `pointers` and `sizes` both hold `nals.len()` entries, and
    // pointer `i` is valid for `sizes[i]` bytes, borrowed from `nals` for the
    // call; CoreMedia copies the sets. `out` is a live out pointer, and on
    // success the caller owns the format (Create rule).
    let status = unsafe {
        if h264 {
            sys::CMVideoFormatDescriptionCreateFromH264ParameterSets(
                ptr::null(),
                pointers.len(),
                pointers.as_ptr(),
                sizes.as_ptr(),
                4,
                &mut out,
            )
        } else {
            sys::CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                ptr::null(),
                pointers.len(),
                pointers.as_ptr(),
                sizes.as_ptr(),
                4,
                ptr::null(),
                &mut out,
            )
        }
    };
    open_status(status, "videotoolbox")?;
    Cf::from_owned(out).ok_or(CodecError::Unsupported {
        what: "videotoolbox",
    })
}

fn sized_format(codec: CodecId, width: u32, height: u32) -> Result<Cf, CodecError> {
    let mut out = ptr::null_mut();
    // SAFETY: the call takes plain values, null extensions, and a live out
    // pointer. On success the caller owns the format (Create rule).
    let status = unsafe {
        sys::CMVideoFormatDescriptionCreate(
            ptr::null(),
            codec_type(codec)?,
            i32::try_from(width).map_err(|_| CodecError::Limit {
                what: "picture edge",
            })?,
            i32::try_from(height).map_err(|_| CodecError::Limit {
                what: "picture edge",
            })?,
            ptr::null(),
            &mut out,
        )
    };
    open_status(status, "videotoolbox")?;
    Cf::from_owned(out).ok_or(CodecError::Unsupported {
        what: "videotoolbox",
    })
}

/// `surface` is the pixel format VideoToolbox writes. `None` keeps the
/// decoder's own format.
/// `refcon` is the [`Finished`] the callback writes into.
fn create_decompress(
    format: &Cf,
    surface: Option<u32>,
    refcon: *mut std::ffi::c_void,
) -> Result<Decompress, CodecError> {
    let attributes = match surface {
        Some(pixel) => Some(pixel_attributes(pixel)?),
        None => None,
    };
    let callback = sys::VTDecompressionOutputCallbackRecord {
        callback: decode_output,
        refcon,
    };
    let mut raw = ptr::null_mut();
    // SAFETY: `format` and `attributes` are live and retained by the session.
    // `callback` is read during the call. Its refcon is the decoder's boxed
    // `Finished`, which outlives the session (see `VideoDecoder::session`).
    // `raw` is a live out pointer, owned by the returned `Decompress`.
    let status = unsafe {
        sys::VTDecompressionSessionCreate(
            ptr::null(),
            format.as_ptr(),
            ptr::null(),
            attributes.as_ref().map(Cf::as_ptr).unwrap_or(ptr::null()),
            &callback,
            &mut raw,
        )
    };
    open_status(status, "videotoolbox")?;
    if raw.is_null() {
        return Err(CodecError::Unsupported {
            what: "videotoolbox",
        });
    }
    Ok(Decompress { raw })
}

/// The status of the decode call. A unit that could not be built is the error.
fn decode_access(
    session: *mut std::ffi::c_void,
    format: &Cf,
    access: Vec<u8>,
    pts: i64,
    timescale: u32,
) -> Result<sys::OSStatus, CodecError> {
    let size = access.len();
    let block = block_owning(access)?;
    let scale = i32::try_from(timescale).unwrap_or(30);
    let timing = CMSampleTimingInfo {
        duration: cf::time(1, scale),
        presentation: cf::time(pts, scale),
        decode: cf::time_invalid(),
    };
    let mut sample = ptr::null_mut();
    // SAFETY: `block` and `format` are live and retained by the sample.
    // `timing` and `size` are one entry each, for the one sample, and are
    // copied. `sample` is a live out pointer (Create rule).
    let status = unsafe {
        sys::CMSampleBufferCreateReady(
            ptr::null(),
            block.as_ptr(),
            format.as_ptr(),
            1,
            1,
            &timing,
            1,
            &size,
            &mut sample,
        )
    };
    unit_status(status, "videotoolbox")?;
    let sample = Cf::from_owned(sample).ok_or(CodecError::Malformed {
        at_bit: 0,
        what: "sample buffer",
    })?;
    // SAFETY: `session` is the decoder's live session and `sample` a live
    // sample buffer, which the session retains for as long as it decodes,
    // asynchronously too. The sample retains its block, and the block owns
    // the unit's bytes until it is finalized (see `block_owning`), so no
    // memory the session can still read is freed when this returns. The
    // source refcon and info out pointer are null, which is allowed.
    let status = unsafe {
        sys::VTDecompressionSessionDecodeFrame(
            session,
            sample.as_ptr(),
            sys::DECODE_ASYNC | sys::DECODE_TEMPORAL,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    Ok(status)
}

/// A block buffer that owns `bytes`: they are freed when CoreMedia
/// finalizes the block, on whichever thread releases it last, not when
/// this returns. `bytes` must not be empty.
fn block_owning(mut bytes: Vec<u8>) -> Result<Cf, CodecError> {
    let len = bytes.len();
    // Moving the vector into the box leaves its buffer where it is.
    let data = bytes.as_mut_ptr();
    let held = Box::into_raw(Box::new(bytes));
    let source = sys::CMBlockBufferCustomBlockSource {
        version: 0,
        allocate: None,
        free: Some(free_owned_block),
        refcon: held.cast(),
    };
    let mut raw = ptr::null_mut();
    // SAFETY: `data` is the start of the boxed vector's `len` bytes, which
    // nothing else refers to now, so CoreMedia may read or write them. The
    // header says the custom source is copied during the call and its free
    // routine "will be called once when the CMBlockBuffer is disposed",
    // with the refcon, so `free_owned_block` turns `held` back into its box
    // exactly once, after the last reference to the block is gone. `raw`
    // is a live out pointer (Create rule).
    let status = unsafe {
        sys::CMBlockBufferCreateWithMemoryBlock(
            ptr::null(),
            data.cast(),
            len,
            ptr::null(),
            &source,
            0,
            len,
            0,
            &mut raw,
        )
    };
    // A failed create may or may not have called the free routine, so the
    // box is left to leak rather than freed twice.
    unit_status(status, "videotoolbox")?;
    Cf::from_owned(raw).ok_or(CodecError::Malformed {
        at_bit: 0,
        what: "block buffer",
    })
}

/// The free routine of [`block_owning`]'s custom block source.
unsafe extern "C" fn free_owned_block(
    refcon: *mut std::ffi::c_void,
    _block: *mut std::ffi::c_void,
    _size: usize,
) {
    if refcon.is_null() {
        return;
    }
    // SAFETY: the refcon is the `Box<Vec<u8>>` that `block_owning` leaked
    // for this block, and CoreMedia calls this once, when the block is
    // disposed, so the box is rebuilt and dropped once.
    drop(unsafe { Box::from_raw(refcon.cast::<Vec<u8>>()) });
}

/// Runs on a VideoToolbox thread, once per unit, in display order.
///
/// A unit the decoder chose to drop has no image and no error. It adds nothing.
unsafe extern "C" fn decode_output(
    refcon: *mut std::ffi::c_void,
    _source: *mut std::ffi::c_void,
    status: sys::OSStatus,
    _flags: u32,
    image: *mut std::ffi::c_void,
    pts: sys::CMTime,
    _duration: sys::CMTime,
) {
    if refcon.is_null() || (status == 0 && image.is_null()) {
        return;
    }
    // SAFETY: the session's refcon is the decoder's boxed `Finished`, and the
    // session is flushed and invalidated before that box is dropped.
    let finished = unsafe { &*refcon.cast::<Finished>() };
    if session_lost(status) {
        finished.lost.store(true, Ordering::Release);
    }
    let timescale = u32::try_from(pts.timescale).unwrap_or(30);
    let picture = if status != 0 {
        Err(CodecError::Malformed {
            at_bit: 0,
            what: "videotoolbox",
        })
    } else if finished.planar && finished.surface {
        surface_picture(image, pts.value, timescale)
    } else if finished.planar {
        planar_picture(image, pts.value, timescale)
    } else {
        gpu_picture(image, pts.value, timescale)
    };
    lock_pictures(finished).push_back(picture);
}

struct HeldBuffer {
    buffer: *mut std::ffi::c_void,
}

// SAFETY: `buffer` is a retained `CVPixelBuffer`. The map is its owner, and
// a lookup retains it again before dropping the lock.
unsafe impl Send for HeldBuffer {}

fn buffers() -> &'static Mutex<HashMap<u64, HeldBuffer>> {
    static BUFFERS: std::sync::OnceLock<Mutex<HashMap<u64, HeldBuffer>>> =
        std::sync::OnceLock::new();
    BUFFERS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn next_token(held: &HashMap<u64, HeldBuffer>) -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    loop {
        let token = NEXT.fetch_add(1, Ordering::Relaxed);
        if token != 0 && !held.contains_key(&token) {
            return token;
        }
    }
}

fn lock_buffers() -> std::sync::MutexGuard<'static, HashMap<u64, HeldBuffer>> {
    match buffers().lock() {
        Ok(guard) => guard,
        Err(poison) => poison.into_inner(),
    }
}

/// Retain `image` and return the token that names it.
fn publish_buffer(image: *mut std::ffi::c_void) -> Result<u64, CodecError> {
    // SAFETY: the caller passes the live `CVPixelBuffer` the decode callback
    // was handed. The new retain is owned by the map entry.
    let retained = unsafe { sys::CFRetain(image) };
    if retained.is_null() {
        return Err(CodecError::Unsupported {
            what: "pixel buffer",
        });
    }
    let mut held = lock_buffers();
    let token = next_token(&held);
    held.insert(
        token,
        HeldBuffer {
            buffer: retained.cast_mut(),
        },
    );
    Ok(token)
}

/// Borrow the retained pixel buffer for `body`. The pointer is a BGRA
/// `CVPixelBuffer` and is only valid for that call.
pub fn with_pixel_buffer<T>(
    token: u64,
    body: impl FnOnce(*mut std::ffi::c_void) -> T,
) -> Result<T, CodecError> {
    let retained = {
        let held = lock_buffers();
        let Some(buffer) = held.get(&token) else {
            return Err(CodecError::Unsupported {
                what: "platform frame",
            });
        };
        // SAFETY: the map entry holds a retain on `buffer.buffer`, and the
        // map lock is held, so `release_buffer` cannot drop it first. This
        // retain is released after `body`.
        let retained = unsafe { sys::CFRetain(buffer.buffer) };
        if retained.is_null() {
            return Err(CodecError::Unsupported {
                what: "pixel buffer",
            });
        }
        retained.cast_mut()
    };
    let value = body(retained);
    // SAFETY: releases the one retain taken above, after `body` is done.
    unsafe { sys::CFRelease(retained) }
    Ok(value)
}

/// Drop one retained pixel buffer. A token this crate did not publish is
/// [`CodecError::Unsupported`].
pub fn release_buffer(token: u64) -> Result<(), CodecError> {
    let Some(held) = lock_buffers().remove(&token) else {
        return Err(CodecError::Unsupported {
            what: "platform frame",
        });
    };
    // SAFETY: the entry was removed from the map, so this releases the
    // map's one retain exactly once.
    unsafe { sys::CFRelease(held.buffer) }
    Ok(())
}

/// RGBA bytes for a picture. A CPU picture is cloned. A token this crate
/// published is copied out of its BGRA buffer.
pub fn to_cpu(picture: &PictureOutput) -> Result<PictureOutput, CodecError> {
    match picture.samples() {
        PictureSamples::Cpu(_) => Ok(picture.clone()),
        PictureSamples::Platform { token } => with_pixel_buffer(token, |image| {
            rgba_picture(image, picture.pts(), picture.timescale())
        })?,
        PictureSamples::Surface(surface) => PictureOutput::cpu(
            picture.info(),
            surface.yuv420p()?.as_ref().clone(),
            picture.pts(),
            picture.timescale(),
        ),
    }
}

fn gpu_picture(
    image: *mut std::ffi::c_void,
    pts: i64,
    timescale: u32,
) -> Result<PictureOutput, CodecError> {
    // SAFETY: `decode_output` passes the live `CVPixelBuffer` VideoToolbox
    // handed it, valid for the callback.
    let format = unsafe { sys::CVPixelBufferGetPixelFormatType(image) };
    if format != sys::BGRA {
        return Err(CodecError::Unsupported {
            what: "pixel format",
        });
    }
    // SAFETY: as above.
    let width = u32::try_from(unsafe { sys::CVPixelBufferGetWidth(image) }).map_err(|_| {
        CodecError::Limit {
            what: "picture edge",
        }
    })?;
    // SAFETY: as above.
    let height = u32::try_from(unsafe { sys::CVPixelBufferGetHeight(image) }).map_err(|_| {
        CodecError::Limit {
            what: "picture edge",
        }
    })?;
    limits::picture_ok(width, height)?;
    let token = publish_buffer(image)?;
    match PictureOutput::platform(
        PictureInfo::new(
            width,
            height,
            PixelFormat::Rgba8,
            ColorPrimaries::Bt709,
            Transfer::Unspecified,
        ),
        token,
        pts,
        timescale,
    ) {
        Ok(picture) => Ok(picture),
        Err(err) => {
            let _ = release_buffer(token);
            Err(err)
        }
    }
}

fn rgba_picture(
    image: *mut std::ffi::c_void,
    pts: i64,
    timescale: u32,
) -> Result<PictureOutput, CodecError> {
    // SAFETY: `with_pixel_buffer` holds a retain on `image` for this call.
    // Flag 1 is `kCVPixelBufferLock_ReadOnly`.
    let locked = unsafe { sys::CVPixelBufferLockBaseAddress(image, 1) };
    if locked != 0 {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel buffer",
        });
    }
    let result = copy_rgba(image, pts, timescale);
    // SAFETY: undoes the read-only lock above, after `copy_rgba` has dropped
    // its slice.
    unsafe {
        let _ = sys::CVPixelBufferUnlockBaseAddress(image, 1);
    }
    result
}

fn copy_rgba(
    image: *mut std::ffi::c_void,
    pts: i64,
    timescale: u32,
) -> Result<PictureOutput, CodecError> {
    // SAFETY: `rgba_picture` passes a retained `CVPixelBuffer` it has locked
    // for reading.
    let format = unsafe { sys::CVPixelBufferGetPixelFormatType(image) };
    if format != sys::BGRA {
        return Err(CodecError::Unsupported {
            what: "pixel format",
        });
    }
    // SAFETY: as above.
    let width = u32::try_from(unsafe { sys::CVPixelBufferGetWidth(image) }).map_err(|_| {
        CodecError::Limit {
            what: "picture edge",
        }
    })?;
    // SAFETY: as above.
    let height = u32::try_from(unsafe { sys::CVPixelBufferGetHeight(image) }).map_err(|_| {
        CodecError::Limit {
            what: "picture edge",
        }
    })?;
    limits::picture_ok(width, height)?;
    // SAFETY: as above.
    let stride = unsafe { sys::CVPixelBufferGetBytesPerRow(image) };
    // SAFETY: as above; the base address is valid while the lock is held.
    let base = unsafe { sys::CVPixelBufferGetBaseAddress(image) };
    if base.is_null() {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel buffer",
        });
    }
    let row = usize::try_from(width).unwrap_or(0).saturating_mul(4);
    if stride < row {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel stride",
        });
    }
    let height_usize = usize::try_from(height).unwrap_or(0);
    // SAFETY: a locked non-planar buffer holds `height` rows of `stride`
    // bytes from `base`, read-only. The lock and the retain outlast the
    // slice, which is dropped before `rgba_picture` unlocks.
    let bytes = unsafe { std::slice::from_raw_parts(base.cast::<u8>(), stride * height_usize) };
    let mut rgba = vec![0u8; row * height_usize];
    for y in 0..height_usize {
        let src = &bytes[y * stride..y * stride + row];
        let dst = &mut rgba[y * row..y * row + row];
        let mut x = 0;
        while x + 4 <= src.len() {
            dst[x] = src[x + 2];
            dst[x + 1] = src[x + 1];
            dst[x + 2] = src[x];
            dst[x + 3] = src[x + 3];
            x += 4;
        }
    }
    PictureOutput::cpu(
        PictureInfo::new(
            width,
            height,
            PixelFormat::Rgba8,
            ColorPrimaries::Bt709,
            Transfer::Unspecified,
        ),
        rgba,
        pts,
        timescale,
    )
}

fn planar_picture(
    image: *mut std::ffi::c_void,
    pts: i64,
    timescale: u32,
) -> Result<PictureOutput, CodecError> {
    // SAFETY: the decode callback passes the live `CVPixelBuffer` it was
    // handed. Flag 1 is `kCVPixelBufferLock_ReadOnly`.
    let locked = unsafe { sys::CVPixelBufferLockBaseAddress(image, 1) };
    if locked != 0 {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel buffer",
        });
    }
    let result = copy_planar(image, pts, timescale);
    // SAFETY: undoes the read-only lock above, after `copy_planar` has
    // dropped its plane slices.
    unsafe {
        let _ = sys::CVPixelBufferUnlockBaseAddress(image, 1);
    }
    result
}

/// One locked plane: its first byte, its row stride, and its rows.
fn plane(
    image: *mut std::ffi::c_void,
    index: usize,
    row: usize,
    rows: usize,
) -> Result<&'static [u8], CodecError> {
    // SAFETY: callers pass a live NV12 `CVPixelBuffer` they have locked, and
    // `index` is 0 or 1, a plane it has (`nv12_size` checked the count).
    let base = unsafe { sys::CVPixelBufferGetBaseAddressOfPlane(image, index) };
    // SAFETY: as above.
    let stride = unsafe { sys::CVPixelBufferGetBytesPerRowOfPlane(image, index) };
    // SAFETY: as above.
    let height = unsafe { sys::CVPixelBufferGetHeightOfPlane(image, index) };
    if base.is_null() || stride < row || height < rows {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel plane",
        });
    }
    let len = stride.checked_mul(rows).ok_or(CodecError::Limit {
        what: "picture bytes",
    })?;
    // SAFETY: the buffer is locked for the caller's copy, and `rows` rows of
    // `stride` bytes lie inside the plane.
    Ok(unsafe { std::slice::from_raw_parts(base.cast::<u8>(), len) })
}

/// The 4:2:0 size of a video-range NV12 buffer. An odd edge drops its last
/// column or row, since 4:2:0 needs even edges.
fn nv12_size(image: *mut std::ffi::c_void) -> Result<(u32, u32), CodecError> {
    // SAFETY: callers pass a live `CVPixelBuffer` they hold for the call.
    let format = unsafe { sys::CVPixelBufferGetPixelFormatType(image) };
    // SAFETY: as above.
    if format != sys::NV12 || unsafe { sys::CVPixelBufferGetPlaneCount(image) } != 2 {
        return Err(CodecError::Unsupported {
            what: "pixel format",
        });
    }
    // SAFETY: as above.
    let width = unsafe { sys::CVPixelBufferGetWidth(image) } & !1;
    // SAFETY: as above.
    let height = unsafe { sys::CVPixelBufferGetHeight(image) } & !1;
    let edge = |value: usize| {
        u32::try_from(value).map_err(|_| CodecError::Limit {
            what: "picture edge",
        })
    };
    let (picture_width, picture_height) = (edge(width)?, edge(height)?);
    limits::picture_ok(picture_width, picture_height)?;
    // SAFETY: as above; plane 1 exists, since the count is 2.
    if unsafe { sys::CVPixelBufferGetWidthOfPlane(image, 1) } < width / 2 {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel plane",
        });
    }
    Ok((picture_width, picture_height))
}

/// Packed Y, then U, then V out of a locked video-range NV12 buffer, at
/// [`nv12_size`].
pub(super) fn copy_nv12(image: *mut std::ffi::c_void) -> Result<Vec<u8>, CodecError> {
    let (width, height) = nv12_size(image)?;
    let (width, height) = (width as usize, height as usize);
    let (chroma_width, chroma_height) = (width / 2, height / 2);
    let luma = plane(image, 0, width, height)?;
    let chroma = plane(image, 1, chroma_width * 2, chroma_height)?;
    // SAFETY: callers pass a live, locked NV12 `CVPixelBuffer` with two
    // planes (`nv12_size` checked).
    let luma_stride = unsafe { sys::CVPixelBufferGetBytesPerRowOfPlane(image, 0) };
    // SAFETY: as above.
    let chroma_stride = unsafe { sys::CVPixelBufferGetBytesPerRowOfPlane(image, 1) };
    let chroma_len = chroma_width * chroma_height;
    let mut bytes = vec![0u8; width * height + chroma_len * 2];
    let (y, rest) = bytes.split_at_mut(width * height);
    let (u, v) = rest.split_at_mut(chroma_len);
    for (row, out) in y.chunks_exact_mut(width).enumerate() {
        let start = row * luma_stride;
        out.copy_from_slice(&luma[start..start + width]);
    }
    for row in 0..chroma_height {
        let start = row * chroma_stride;
        let pairs = &chroma[start..start + chroma_width * 2];
        let out = row * chroma_width;
        for (x, pair) in pairs.as_chunks::<2>().0.iter().enumerate() {
            u[out + x] = pair[0];
            v[out + x] = pair[1];
        }
    }
    Ok(bytes)
}

/// Copy a video-range NV12 buffer to packed Y, then U, then V.
fn copy_planar(
    image: *mut std::ffi::c_void,
    pts: i64,
    timescale: u32,
) -> Result<PictureOutput, CodecError> {
    let (width, height) = nv12_size(image)?;
    let bytes = copy_nv12(image)?;
    PictureOutput::cpu(buffer_info(image, width, height), bytes, pts, timescale)
}

/// Keep an IOSurface-backed NV12 buffer as a [`Surface`]. A buffer that is
/// not one, or has an odd edge, is copied out as [`planar_picture`] does.
fn surface_picture(
    image: *mut std::ffi::c_void,
    pts: i64,
    timescale: u32,
) -> Result<PictureOutput, CodecError> {
    let Ok((width, height)) = nv12_size(image) else {
        return planar_picture(image, pts, timescale);
    };
    // SAFETY: the decode callback passes the live `CVPixelBuffer` it was
    // handed, valid for the callback.
    let whole = unsafe {
        sys::CVPixelBufferGetWidth(image) == width as usize
            && sys::CVPixelBufferGetHeight(image) == height as usize
    };
    // SAFETY: as above. The surface is only tested for null, not kept.
    if !whole || unsafe { sys::CVPixelBufferGetIOSurface(image) }.is_null() {
        return planar_picture(image, pts, timescale);
    }
    let surface = super::surface::VtSurface::retain(image, width, height)?;
    PictureOutput::surface(
        buffer_info(image, width, height),
        Surface::new(Arc::new(surface)),
        pts,
        timescale,
    )
}

/// The 4:2:0 picture `image` stands for, with the colour VideoToolbox
/// attached to it. The buffer is `420v`, studio swing, which an unspecified
/// range already means.
fn buffer_info(image: *mut std::ffi::c_void, width: u32, height: u32) -> PictureInfo {
    let (primaries, transfer) = buffer_color(image);
    let mut info = PictureInfo::new(width, height, PixelFormat::Yuv420p, primaries, transfer);
    info.matrix = buffer_matrix(image);
    info.cicp_matrix = match info.matrix {
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Bt601 => 6,
        ColorMatrix::Bt2020 => 9,
        _ => 2,
    };
    info
}

/// The Y′CbCr matrix VideoToolbox attached to `image`. A missing or
/// other tag is unspecified, which converts as BT.709: SMPTE 240M, which
/// the colour crate has no matrix for, is within 0.001 of it.
fn buffer_matrix(image: *mut std::ffi::c_void) -> ColorMatrix {
    // SAFETY: callers pass a live `CVPixelBuffer`. The key and the names are
    // CoreVideo's constant strings, set at load and never written.
    unsafe {
        match attachment(image, sys::kCVImageBufferYCbCrMatrixKey) {
            Some(tag) if same(&tag, sys::kCVImageBufferYCbCrMatrix_ITU_R_709_2) => {
                ColorMatrix::Bt709
            }
            Some(tag) if same(&tag, sys::kCVImageBufferYCbCrMatrix_ITU_R_601_4) => {
                ColorMatrix::Bt601
            }
            Some(tag) if same(&tag, sys::kCVImageBufferYCbCrMatrix_ITU_R_2020) => {
                ColorMatrix::Bt2020
            }
            _ => ColorMatrix::Unspecified,
        }
    }
}

/// The primaries and transfer VideoToolbox attached to `image`.
///
/// A missing or unnamed tag is unspecified. CoreVideo has no SMPTE 170M
/// transfer, so a BT.601 stream reads back as the identical BT.709 curve.
fn buffer_color(image: *mut std::ffi::c_void) -> (ColorPrimaries, Transfer) {
    // SAFETY: callers pass a live `CVPixelBuffer`. The key and the names are
    // CoreVideo's constant strings, set at load and never written.
    let primaries = unsafe {
        match attachment(image, sys::kCVImageBufferColorPrimariesKey) {
            Some(tag) if same(&tag, sys::kCVImageBufferColorPrimaries_ITU_R_709_2) => {
                ColorPrimaries::Bt709
            }
            Some(tag)
                if same(&tag, sys::kCVImageBufferColorPrimaries_SMPTE_C)
                    || same(&tag, sys::kCVImageBufferColorPrimaries_EBU_3213) =>
            {
                ColorPrimaries::Bt601
            }
            Some(tag) if same(&tag, sys::kCVImageBufferColorPrimaries_ITU_R_2020) => {
                ColorPrimaries::Bt2020
            }
            _ => ColorPrimaries::Unspecified,
        }
    };
    // SAFETY: as above.
    let transfer = unsafe {
        match attachment(image, sys::kCVImageBufferTransferFunctionKey) {
            Some(tag) if same(&tag, sys::kCVImageBufferTransferFunction_ITU_R_709_2) => {
                Transfer::Bt709
            }
            Some(tag) if same(&tag, sys::kCVImageBufferTransferFunction_ITU_R_2020) => {
                Transfer::Bt2020
            }
            Some(tag) if same(&tag, sys::kCVImageBufferTransferFunction_ITU_R_2100_HLG) => {
                Transfer::Hlg
            }
            Some(tag) if same(&tag, sys::kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ) => {
                Transfer::Pq
            }
            _ => Transfer::Unspecified,
        }
    };
    (primaries, transfer)
}

fn attachment(image: *mut std::ffi::c_void, key: *const std::ffi::c_void) -> Option<Cf> {
    // SAFETY: callers pass a live `CVPixelBuffer` and a constant key. A null
    // mode pointer is allowed. The result is borrowed from the buffer (Get
    // rule), which nothing else changes while the caller reads its tags.
    let held = unsafe { sys::CVBufferGetAttachment(image, key, ptr::null_mut()) };
    if held.is_null() {
        return None;
    }
    // SAFETY: `held` is a live CF object, as above. The retain taken here is
    // the one `Cf` releases.
    Cf::from_owned(unsafe { sys::CFRetain(held) }.cast_mut())
}

fn same(tag: &Cf, name: *const std::ffi::c_void) -> bool {
    // SAFETY: `tag` is a live CF object, and `name` a non-null constant one.
    !name.is_null() && unsafe { sys::CFEqual(tag.as_ptr(), name) } != 0
}

fn create_compress(
    codec: CodecId,
    kind: u32,
    (width, height): (u32, u32),
    bitrate: i32,
    constant: bool,
    tags: ColorTags,
    refcon: *mut std::ffi::c_void,
) -> Result<*mut std::ffi::c_void, CodecError> {
    let attributes = pixel_attributes(source_pixel(codec))?;
    let mut raw = ptr::null_mut();
    // SAFETY: `attributes` is a live dictionary the session copies; the null
    // encoder spec and allocators are allowed. `encode_output` matches the
    // callback type, and `refcon` is the `EncodeOutput` shared by the
    // `VideoEncoder` that owns the session, which releases the session
    // before its `Arc` is dropped. `raw` is a live out pointer (Create rule).
    let status = unsafe {
        sys::VTCompressionSessionCreate(
            ptr::null(),
            i32::try_from(width).map_err(|_| CodecError::Limit {
                what: "picture edge",
            })?,
            i32::try_from(height).map_err(|_| CodecError::Limit {
                what: "picture edge",
            })?,
            kind,
            ptr::null(),
            attributes.as_ptr(),
            ptr::null(),
            encode_output,
            refcon,
            &mut raw,
        )
    };
    open_status(status, "videotoolbox")?;
    if raw.is_null() {
        return Err(CodecError::Unsupported {
            what: "videotoolbox",
        });
    }
    apply_properties(raw, codec, bitrate, constant);
    for (key, value) in tags.properties() {
        // SAFETY: `raw` is the live session just made, and `key` and `value`
        // are constant strings, the types these properties take. An encoder
        // that fixes its own color refuses, and keeps it.
        let _ = unsafe { sys::VTSessionSetProperty(raw, key, value) };
    }
    Ok(raw)
}

fn apply_properties(session: *mut std::ffi::c_void, codec: CodecId, bitrate: i32, constant: bool) {
    let Ok(rate) = cf::number_i32(bitrate) else {
        return;
    };
    // A constant rate caps each second at the bitrate: bytes, then seconds.
    let limits = if constant {
        let bytes = cf::number_i32(bitrate / 8).ok();
        let second = cf::number_f64(1.0).ok();
        bytes
            .zip(second)
            .and_then(|(bytes, second)| cf::array(&[bytes.as_ptr(), second.as_ptr()]).ok())
    } else {
        None
    };
    let Ok(interval) = cf::number_i32(30) else {
        return;
    };
    let Ok(fps) = cf::number_i32(30) else {
        return;
    };
    // SAFETY: `session` is the live session `create_compress` just made. Each
    // key is a VideoToolbox constant, and each value is a live CF object of
    // the type that key takes, held across the call; the session retains or
    // copies what it keeps.
    unsafe {
        let _ = sys::VTSessionSetProperty(
            session,
            sys::kVTCompressionPropertyKey_AverageBitRate,
            rate.as_ptr(),
        );
        if let Some(limits) = &limits {
            let _ = sys::VTSessionSetProperty(
                session,
                sys::kVTCompressionPropertyKey_DataRateLimits,
                limits.as_ptr(),
            );
        }
        let _ = sys::VTSessionSetProperty(
            session,
            sys::kVTCompressionPropertyKey_AllowFrameReordering,
            cf::boolean(false),
        );
        let _ = sys::VTSessionSetProperty(
            session,
            sys::kVTCompressionPropertyKey_MaxKeyFrameInterval,
            interval.as_ptr(),
        );
        let _ = sys::VTSessionSetProperty(
            session,
            sys::kVTCompressionPropertyKey_ExpectedFrameRate,
            fps.as_ptr(),
        );
        let _ = sys::VTSessionSetProperty(
            session,
            sys::kVTCompressionPropertyKey_RealTime,
            cf::boolean(true),
        );
        let profile = match codec {
            CodecId::H264 => Some(sys::kVTProfileLevel_H264_Baseline_AutoLevel),
            CodecId::Hevc => Some(sys::kVTProfileLevel_HEVC_Main_AutoLevel),
            _ => None,
        };
        if let Some(profile) = profile {
            let _ = sys::VTSessionSetProperty(
                session,
                sys::kVTCompressionPropertyKey_ProfileLevel,
                profile,
            );
        }
    }
}

fn force_keyframe() -> Result<Cf, CodecError> {
    // SAFETY: a VideoToolbox constant, set at load and never written.
    let key = unsafe { sys::kVTEncodeFrameOptionKey_ForceKeyFrame };
    let value = cf::boolean(true);
    cf::dictionary(&[key], &[value])
}

/// IOSurface-backed buffers in `pixel`.
fn pixel_attributes(pixel: u32) -> Result<Cf, CodecError> {
    let format = cf::number_i32(i32::try_from(pixel).unwrap_or(0))?;
    let surface = cf::dictionary(&[], &[])?;
    let metal = cf::boolean(true);
    // SAFETY: CoreVideo constants, set at load and never written.
    let keys = unsafe {
        [
            sys::kCVPixelBufferPixelFormatTypeKey,
            sys::kCVPixelBufferIOSurfacePropertiesKey,
            sys::kCVPixelBufferMetalCompatibilityKey,
        ]
    };
    cf::dictionary(&keys, &[format.as_ptr(), surface.as_ptr(), metal])
}

/// A new pixel buffer in `pixel`, filled by `write` while it is locked.
fn source_buffer(
    pixel: u32,
    width: u32,
    height: u32,
    write: impl FnOnce(*mut std::ffi::c_void) -> Result<(), CodecError>,
) -> Result<Cf, CodecError> {
    let attributes = pixel_attributes(pixel)?;
    let mut raw = ptr::null_mut();
    // SAFETY: plain sizes and format, a live attributes dictionary that is
    // copied, and a live out pointer. The buffer is owned (Create rule).
    let status = unsafe {
        sys::CVPixelBufferCreate(
            ptr::null(),
            usize::try_from(width).map_err(|_| CodecError::Limit {
                what: "picture edge",
            })?,
            usize::try_from(height).map_err(|_| CodecError::Limit {
                what: "picture edge",
            })?,
            pixel,
            attributes.as_ptr(),
            &mut raw,
        )
    };
    unit_status(status, "videotoolbox")?;
    let buffer = Cf::from_owned(raw).ok_or(CodecError::Unsupported {
        what: "pixel buffer",
    })?;
    // SAFETY: `buffer` is the live buffer just made and not yet shared. Flag
    // 0 locks it for writing.
    let locked = unsafe { sys::CVPixelBufferLockBaseAddress(buffer.as_mut(), 0) };
    if locked != 0 {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel buffer",
        });
    }
    let copied = write(buffer.as_mut());
    // SAFETY: undoes the write lock above, after `write` has dropped its
    // slices.
    unsafe {
        let _ = sys::CVPixelBufferUnlockBaseAddress(buffer.as_mut(), 0);
    }
    copied?;
    Ok(buffer)
}

/// `rgba` as a video-range NV12 buffer that names its color.
fn nv12_buffer(width: u32, height: u32, rgba: &[u8], tags: ColorTags) -> Result<Cf, CodecError> {
    let buffer = source_buffer(sys::NV12, width, height, |buffer| {
        write_nv12(buffer, width, height, rgba)
    })?;
    for (key, value) in tags.attachments() {
        // SAFETY: `buffer` is live and not yet shared, `key` and `value` are
        // CoreVideo's constant strings, and mode 1 is
        // `kCVAttachmentMode_ShouldPropagate`.
        unsafe { sys::CVBufferSetAttachment(buffer.as_mut(), key, value, 1) };
    }
    Ok(buffer)
}

fn write_nv12(
    buffer: *mut std::ffi::c_void,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), CodecError> {
    let bad = CodecError::Malformed {
        at_bit: 0,
        what: "pixel plane",
    };
    // SAFETY: `source_buffer` passes its live, write-locked NV12 buffer.
    if unsafe { sys::CVPixelBufferGetPlaneCount(buffer) } != 2 {
        return Err(bad);
    }
    let plane = |index: usize| {
        // SAFETY: as above, and `index` is 0 or 1. The base address is valid
        // while the lock is held.
        unsafe {
            (
                sys::CVPixelBufferGetBaseAddressOfPlane(buffer, index).cast::<u8>(),
                sys::CVPixelBufferGetBytesPerRowOfPlane(buffer, index),
                sys::CVPixelBufferGetHeightOfPlane(buffer, index),
            )
        }
    };
    let ((y, y_stride, y_rows), (uv, uv_stride, uv_rows)) = (plane(0), plane(1));
    let (Some(y_len), Some(uv_len)) =
        (y_stride.checked_mul(y_rows), uv_stride.checked_mul(uv_rows))
    else {
        return Err(bad);
    };
    if y.is_null() || uv.is_null() {
        return Err(bad);
    }
    // SAFETY: each plane of a locked buffer holds its rows of its stride from
    // its base, and the two planes do not overlap. Nothing else can see the
    // buffer yet, so these are the only references, and they are dropped
    // before `source_buffer` unlocks.
    let (y, uv) = unsafe {
        (
            std::slice::from_raw_parts_mut(y, y_len),
            std::slice::from_raw_parts_mut(uv, uv_len),
        )
    };
    cutlass_color::nv12::write_rgba(width, height, rgba, (y, y_stride), (uv, uv_stride))
}

fn write_bgra(buffer: *mut std::ffi::c_void, rgba: &[u8]) -> Result<(), CodecError> {
    // SAFETY: `source_buffer` passes its live, write-locked BGRA buffer.
    let stride = unsafe { sys::CVPixelBufferGetBytesPerRow(buffer) };
    // SAFETY: as above.
    let height = unsafe { sys::CVPixelBufferGetHeight(buffer) };
    // SAFETY: as above.
    let width = unsafe { sys::CVPixelBufferGetWidth(buffer) };
    // SAFETY: as above; the base address is valid while the lock is held.
    let base = unsafe { sys::CVPixelBufferGetBaseAddress(buffer) };
    if base.is_null() {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel buffer",
        });
    }
    let row = width.saturating_mul(4);
    if stride < row || rgba.len() < row.saturating_mul(height) {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pixel stride",
        });
    }
    // SAFETY: a locked non-planar buffer holds `height` rows of `stride`
    // bytes from `base`. Nothing else can see the buffer yet, so this is the
    // only reference, and it is dropped before `source_buffer` unlocks.
    let dest =
        unsafe { std::slice::from_raw_parts_mut(base.cast::<u8>(), stride.saturating_mul(height)) };
    for y in 0..height {
        let src = &rgba[y * row..y * row + row];
        let dst = &mut dest[y * stride..y * stride + row];
        let mut x = 0;
        while x + 4 <= src.len() {
            dst[x] = src[x + 2];
            dst[x + 1] = src[x + 1];
            dst[x + 2] = src[x];
            dst[x + 3] = src[x + 3];
            x += 4;
        }
    }
    Ok(())
}

fn cpu_rgba(
    frame: &CpuFrame,
    width: u32,
    height: u32,
) -> Result<(u32, u32, &[u8], FrameTime), CodecError> {
    if frame.pixel() != PixelFormat::Rgba8 || frame.width() != width || frame.height() != height {
        return Err(CodecError::Unsupported { what: "frame" });
    }
    Ok((frame.width(), frame.height(), frame.bytes(), frame.time()))
}

unsafe extern "C" fn encode_output(
    refcon: *mut std::ffi::c_void,
    source: *mut std::ffi::c_void,
    status: sys::OSStatus,
    _flags: u32,
    sample: *mut std::ffi::c_void,
) {
    // SAFETY: VideoToolbox calls this on its own thread with the refcon given
    // to `VTCompressionSessionCreate`: the encoder's `EncodeOutput`, kept
    // alive by its `Arc` until after the session is released. It is only
    // ever borrowed shared (its queue is behind a mutex), so this reference
    // aliases no unique one, even while the owner holds `&mut VideoEncoder`.
    // `source` is null or the `FrameMeta` on `encode_image`'s stack, alive
    // until its `CompleteFrames` returns. `sample` is a live sample buffer
    // for the call.
    unsafe {
        if refcon.is_null() {
            return;
        }
        let output = &*refcon.cast::<EncodeOutput>();
        if session_lost(status) {
            lock_queue(&output.queue).lost = true;
        }
        if status != 0 || sample.is_null() {
            return;
        }
        let meta = if source.is_null() {
            FrameMeta {
                pts: 0,
                duration: 1,
                timescale: 30,
            }
        } else {
            source.cast::<FrameMeta>().read()
        };
        let Some(bytes) = sample_bytes(sample) else {
            return;
        };
        let keyframe = sample_is_sync(sample);
        let mut packet = Packet {
            stream: 0,
            data: bytes,
            pts: meta.pts,
            duration: meta.duration,
            timescale: meta.timescale,
            keyframe,
            side: Vec::new(),
        };
        let mut queue = lock_queue(&output.queue);
        if keyframe && let Some(config) = sample_config(output.codec, sample) {
            if !queue.attached {
                queue.config = Some(config.clone());
                packet.side.push(cutlass_decode::SideData::Config(config));
                queue.attached = true;
            } else if queue.config.as_ref() != Some(&config) {
                queue.changed = true;
            }
        }
        queue.packets.push(packet);
    }
}

fn sample_bytes(sample: *mut std::ffi::c_void) -> Option<Vec<u8>> {
    // SAFETY: `encode_output` passes the live sample buffer it was handed. The
    // block buffer is borrowed from it (Get rule) and alive while it is.
    let block = unsafe { sys::CMSampleBufferGetDataBuffer(sample) };
    if block.is_null() {
        return None;
    }
    block_bytes(block)
}

/// Every data byte of `block`, which may be in more than one piece.
fn block_bytes(block: *const std::ffi::c_void) -> Option<Vec<u8>> {
    let mut data = ptr::null_mut();
    let mut length = 0usize;
    let mut total = 0usize;
    // SAFETY: callers pass a live block buffer they hold for this call. Each
    // out pointer is a live local of its C type.
    let status =
        unsafe { sys::CMBlockBufferGetDataPointer(block, 0, &mut length, &mut total, &mut data) };
    if status != 0 || total == 0 {
        return None;
    }
    if length == total && !data.is_null() {
        // SAFETY: the header says `length` bytes are addressable at `data`
        // while the block is referenced, which it is for this copy. Here
        // that is every byte.
        return Some(unsafe { std::slice::from_raw_parts(data, total) }.to_vec());
    }
    let mut bytes = vec![0u8; total];
    // SAFETY: `block` is live, and `bytes` has room for the `total` bytes
    // asked for. The header says the copy "deals with the possibility of
    // the desired range of data being noncontiguous".
    let status =
        unsafe { sys::CMBlockBufferCopyDataBytes(block, 0, total, bytes.as_mut_ptr().cast()) };
    (status == 0).then_some(bytes)
}

fn sample_is_sync(sample: *mut std::ffi::c_void) -> bool {
    // SAFETY: `encode_output` passes the live sample buffer it was handed.
    // With `create` 0 the attachments array is borrowed or null. Index 0 is
    // read only when the count is positive, and the dictionary and its value
    // are borrowed from the sample and only compared, not kept.
    unsafe {
        let array = sys::CMSampleBufferGetSampleAttachmentsArray(sample, 0);
        if array.is_null() {
            return true;
        }
        if sys::CFArrayGetCount(array) <= 0 {
            return true;
        }
        let dict = sys::CFArrayGetValueAtIndex(array, 0);
        if dict.is_null() {
            return true;
        }
        let value = sys::CFDictionaryGetValue(dict, sys::kCMSampleAttachmentKey_NotSync);
        value.is_null() || value != sys::kCFBooleanTrue
    }
}

fn sample_config(codec: CodecId, sample: *mut std::ffi::c_void) -> Option<Vec<u8>> {
    // SAFETY: `encode_output` passes the live sample buffer it was handed. The
    // format is borrowed from it (Get rule) and used only during the call.
    let format = unsafe { sys::CMSampleBufferGetFormatDescription(sample) };
    if format.is_null() {
        return None;
    }
    match codec {
        CodecId::H264 => h264_config(format).ok(),
        CodecId::Hevc => hevc_config(format).ok(),
        _ => None,
    }
}

fn h264_config(format: *const std::ffi::c_void) -> Result<Vec<u8>, CodecError> {
    let mut sps = Vec::new();
    let mut pps = Vec::new();
    for index in 0..8 {
        let Some(bytes) = parameter_set(format, index, true) else {
            break;
        };
        match nal::h264_type(&bytes) {
            Some(7) => sps.push(bytes),
            Some(8) => pps.push(bytes),
            _ => {}
        }
    }
    if sps.is_empty() || pps.is_empty() {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "avcC sets",
        });
    }
    nal::write_avc_config(&AvcConfig {
        length_size: 4,
        profile: sps[0].get(1).copied().unwrap_or(0x42),
        compatibility: sps[0].get(2).copied().unwrap_or(0),
        level: sps[0].get(3).copied().unwrap_or(0x1f),
        sps,
        pps,
    })
}

fn hevc_config(format: *const std::ffi::c_void) -> Result<Vec<u8>, CodecError> {
    let mut nals = Vec::new();
    for index in 0..8 {
        let Some(bytes) = parameter_set(format, index, false) else {
            break;
        };
        nals.push(bytes);
    }
    // A real `hvcC`: the file writers store these bytes as they are, and
    // no other player reads the private envelope.
    nal::write_hevc_config(&nals)
}

fn parameter_set(format: *const std::ffi::c_void, index: usize, h264: bool) -> Option<Vec<u8>> {
    let mut pointer = ptr::null();
    let mut size = 0usize;
    let mut count = 0usize;
    let mut nal_length = 0i32;
    // SAFETY: `format` is a live format description borrowed from the sample
    // in `encode_output`. Each out pointer is a live local of its C type.
    let status = unsafe {
        if h264 {
            sys::CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                format,
                index,
                &mut pointer,
                &mut size,
                &mut count,
                &mut nal_length,
            )
        } else {
            sys::CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                format,
                index,
                &mut pointer,
                &mut size,
                &mut count,
                &mut nal_length,
            )
        }
    };
    if status != 0 || pointer.is_null() || size == 0 {
        return None;
    }
    // SAFETY: on success `pointer` is the start of `size` bytes owned by
    // `format`, which stays alive through this copy.
    Some(unsafe { std::slice::from_raw_parts(pointer, size) }.to_vec())
}

fn lock_queue(queue: &Mutex<Queue>) -> std::sync::MutexGuard<'_, Queue> {
    match queue.lock() {
        Ok(guard) => guard,
        Err(poison) => poison.into_inner(),
    }
}

fn clear_queue(queue: &Mutex<Queue>) {
    lock_queue(queue).packets.clear();
}

fn take_packets(queue: &Mutex<Queue>) -> Vec<Packet> {
    std::mem::take(&mut lock_queue(queue).packets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_decode::{PictureSamples, SideData};
    use cutlass_encode::{CpuFrame, FrameTime, PlatformFrame};

    fn video_params(codec: CodecId, width: u32, height: u32) -> CodecParams {
        let mut params = CodecParams::with_format(codec, width, height, PixelFormat::Rgba8);
        params.bitrate = 500_000;
        params.primaries = ColorPrimaries::Bt709;
        params
    }

    fn solid(width: u32, height: u32, pixel: [u8; 4], pts: i64) -> FrameInput {
        let mut bytes = Vec::new();
        for _ in 0..width * height {
            bytes.extend(pixel);
        }
        FrameInput::Cpu(
            CpuFrame::new(
                width,
                height,
                PixelFormat::Rgba8,
                bytes,
                FrameTime::new(pts, 1, 30).expect("time"),
            )
            .expect("frame"),
        )
    }

    #[test]
    fn a_constant_rate_session_still_encodes() {
        let mut params = video_params(CodecId::H264, 64, 64);
        params.constant_rate = true;
        let Ok(mut encoder) = open_encoder(&params) else {
            return;
        };
        let mut packets = Vec::new();
        for pts in 0..4 {
            packets.extend(
                encoder
                    .push_frame(&solid(64, 64, [200, 30, 30, 255], pts))
                    .unwrap(),
            );
        }
        packets.extend(encoder.drain().unwrap());
        assert!(!packets.is_empty());
    }

    #[test]
    fn a_prores_profile_names_its_codec_type() {
        let mut params = video_params(CodecId::Prores, 64, 64);
        assert_eq!(encoder_type(&params).unwrap(), u32::from_be_bytes(*b"apcn"));
        params.extra = b"apch".to_vec();
        assert_eq!(encoder_type(&params).unwrap(), u32::from_be_bytes(*b"apch"));
        params.extra = b"ap4x".to_vec();
        assert!(encoder_type(&params).is_err());
        params.extra = b"apco".to_vec();
        let Ok(mut encoder) = open_encoder(&params) else {
            return;
        };
        let mut packets = encoder
            .push_frame(&solid(64, 64, [20, 200, 30, 255], 0))
            .unwrap();
        packets.extend(encoder.drain().unwrap());
        assert!(!packets.is_empty());
    }

    /// Every output of `packets`, then the pictures `drain` releases.
    fn decode_all(
        decoder: &mut dyn Decoder,
        packets: &[Packet],
    ) -> Result<Vec<Output>, CodecError> {
        let mut outputs = Vec::new();
        for packet in packets {
            outputs.extend(decoder.push(packet)?);
        }
        outputs.extend(decoder.drain()?);
        Ok(outputs)
    }

    fn channel_sum(bytes: &[u8], channel: usize) -> u64 {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| u64::from(pixel[channel]))
            .sum()
    }

    #[test]
    fn a_length_prefix_that_reads_as_a_start_code_stays_length_framed() {
        let mut nal = vec![0x41];
        nal.resize(300, 0x9a);
        let mut packet = u32::try_from(nal.len()).unwrap().to_be_bytes().to_vec();
        packet.extend(&nal);
        assert_eq!(&packet[..3], &[0, 0, 1]);
        assert_eq!(access_unit(CodecId::H264, &packet).unwrap(), packet);
        assert_eq!(in_band_config(CodecId::H264, &packet).unwrap(), None);
    }

    /// The encoder's HEVC configuration is the record a file holds as its
    /// `hvcC`, the three kinds of parameter set in it, and not the private
    /// envelope, which only this app reads.
    #[test]
    fn an_hevc_config_is_a_real_hvcc() {
        let Some((_, config)) = encoded(CodecId::Hevc, 2) else {
            return;
        };
        assert!(!config.starts_with(nal::HEVC_ENVELOPE));
        assert_eq!(config[0], 1, "configurationVersion");
        let sets = nal::hevc_config(&config).expect("a strict hvcC parse");
        assert_eq!(sets.length_size, 4);
        let kinds: Vec<_> = sets.nals.iter().map(|set| nal::hevc_type(set)).collect();
        assert_eq!(kinds, [Some(32), Some(33), Some(34)]);
    }

    fn encoded(codec: CodecId, frames: i64) -> Option<(Vec<Packet>, Vec<u8>)> {
        let mut encoder = open_encoder(&video_params(codec, 64, 48)).ok()?;
        let mut packets = Vec::new();
        for pts in 0..frames {
            let shade = u8::try_from(pts * 20 % 200).unwrap_or(0);
            packets.extend(
                encoder
                    .push_frame(&solid(64, 48, [shade, 40, 200, 255], pts))
                    .ok()?,
            );
        }
        packets.extend(encoder.drain().ok()?);
        let config = packets.iter().find_map(|packet| {
            packet.side.iter().find_map(|side| match side {
                SideData::Config(bytes) if !bytes.is_empty() => Some(bytes.clone()),
                _ => None,
            })
        })?;
        Some((packets, config))
    }

    fn yuv_pictures(
        open: fn(&CodecParams) -> Result<Box<dyn Decoder>, CodecError>,
        packets: &[Packet],
        config: &[u8],
    ) -> Vec<PictureOutput> {
        let mut params = CodecParams::with_format(CodecId::H264, 64, 48, PixelFormat::Yuv420p);
        params.extra = config.to_vec();
        let mut decoder = open(&params).expect("open");
        decode_all(decoder.as_mut(), packets)
            .expect("decode")
            .into_iter()
            .filter_map(|output| match output {
                Output::Picture(picture) => Some(picture),
                Output::Audio(_) => None,
            })
            .collect()
    }

    /// The first decoded picture of a flat 64×48 clip `codec` encodes in
    /// `rgb`: its description, and a Y, Cb and Cr from the middle.
    fn flat(params: &CodecParams, [r, g, b]: [u8; 3]) -> Option<(PictureInfo, [u8; 3])> {
        let mut encoder = open_encoder(params).ok()?;
        let mut packets = Vec::new();
        for pts in 0..2 {
            packets.extend(
                encoder
                    .push_frame(&solid(64, 48, [r, g, b, 255], pts))
                    .ok()?,
            );
        }
        packets.extend(encoder.drain().ok()?);
        let mut read = CodecParams::with_format(params.codec, 64, 48, PixelFormat::Yuv420p);
        read.extra = config_of(&packets[0])?.to_vec();
        let mut decoder = open_decoder(&read).expect("open");
        let outputs = decode_all(decoder.as_mut(), &packets).expect("decode");
        let Some(Output::Picture(picture)) = outputs.into_iter().next() else {
            panic!("no picture");
        };
        let info = picture.info();
        let PictureSamples::Cpu(bytes) = picture.samples() else {
            panic!("a CPU picture");
        };
        let (luma, chroma) = (64 * 48, 32 * 24);
        let middle = 12 * 32 + 16;
        Some((
            info,
            [
                bytes[24 * 64 + 32],
                bytes[luma + middle],
                bytes[luma + chroma + middle],
            ],
        ))
    }

    fn sdr_params(codec: CodecId) -> CodecParams {
        let mut params = video_params(codec, 64, 48);
        params.bitrate = 4_000_000;
        params.transfer = Transfer::Bt709;
        params.matrix = MatrixCoefficients::Bt709;
        params.range = ColorRange::Limited;
        params
    }

    #[test]
    fn a_flat_colour_is_coded_as_its_nearest_bt709_values() {
        for codec in [CodecId::H264, CodecId::Hevc] {
            for (rgb, want) in [
                ([255, 255, 255], [235, 128, 128]),
                ([0, 0, 0], [16, 128, 128]),
                ([128, 128, 128], [126, 128, 128]),
                ([200, 200, 200], [188, 128, 128]),
                ([255, 0, 0], [63, 102, 240]),
                ([0, 255, 0], [173, 42, 26]),
                ([0, 0, 255], [32, 240, 118]),
            ] {
                let Some((_, got)) = flat(&sdr_params(codec), rgb) else {
                    return;
                };
                assert_eq!(got, want, "{codec:?} {rgb:?}");
            }
        }
    }

    #[test]
    fn the_stream_names_the_colour_the_parameters_name() {
        for codec in [CodecId::H264, CodecId::Hevc] {
            let Some((info, _)) = flat(&sdr_params(codec), [40, 90, 200]) else {
                return;
            };
            assert_eq!(info.primaries, ColorPrimaries::Bt709, "{codec:?}");
            assert_eq!(info.transfer, Transfer::Bt709, "{codec:?}");
            assert_eq!(info.matrix, ColorMatrix::Bt709, "{codec:?}");
        }
    }

    #[test]
    fn a_colour_the_pictures_are_not_converted_to_is_refused() {
        let refused = |change: fn(&mut CodecParams)| {
            let mut params = sdr_params(CodecId::H264);
            change(&mut params);
            matches!(
                open_encoder(&params),
                Err(CodecError::Unsupported { what: "color" })
            )
        };
        assert!(refused(|params| params.matrix = MatrixCoefficients::Bt601));
        assert!(refused(|params| params.matrix = MatrixCoefficients::Bt2020));
        assert!(refused(|params| params.range = ColorRange::Full));
        assert!(refused(|params| params.primaries = ColorPrimaries::Film));
        assert!(refused(|params| params.transfer = Transfer::Linear));
    }

    #[test]
    fn the_custom_block_source_has_the_header_layout() {
        use std::mem::{align_of, offset_of, size_of};
        type Source = sys::CMBlockBufferCustomBlockSource;
        assert_eq!(offset_of!(Source, version), 0);
        assert_eq!(offset_of!(Source, allocate), 4);
        assert_eq!(offset_of!(Source, free), 4 + size_of::<usize>());
        assert_eq!(offset_of!(Source, refcon), 4 + 2 * size_of::<usize>());
        assert_eq!(size_of::<Source>(), 4 + 3 * size_of::<usize>());
        assert_eq!(align_of::<Source>(), 4);
    }

    #[test]
    fn a_block_keeps_its_bytes_after_they_are_handed_over() {
        let expected: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let block = block_owning(expected.clone()).expect("block");
        // Freed memory of the same size is likely to be handed out again.
        let noise: Vec<Vec<u8>> = (0..64).map(|_| vec![0xEE; expected.len()]).collect();
        let mut data = ptr::null_mut();
        let mut total = 0usize;
        // SAFETY: `block` is live; the out pointers are live locals.
        let status = unsafe {
            sys::CMBlockBufferGetDataPointer(
                block.as_ptr(),
                0,
                ptr::null_mut(),
                &mut total,
                &mut data,
            )
        };
        assert_eq!(status, 0);
        assert_eq!(total, expected.len());
        // SAFETY: the block is one piece of `total` bytes, alive with `block`.
        let held = unsafe { std::slice::from_raw_parts(data, total) };
        assert_eq!(held, expected.as_slice());
        drop(noise);
        drop(block);
        assert!(block_owning(Vec::new()).is_err());
    }

    /// An encoded sample's block may be in more than one piece; every byte
    /// is read, not only the first piece's.
    #[test]
    fn block_bytes_reads_a_block_in_two_pieces() {
        let first: Vec<u8> = (0..100u8).collect();
        let second: Vec<u8> = (0..150u8).map(|byte| byte ^ 0x5A).collect();
        let whole = [first.as_slice(), second.as_slice()].concat();
        let one = block_owning(whole.clone()).expect("block");
        assert_eq!(block_bytes(one.as_ptr()), Some(whole.clone()));

        let mut raw = ptr::null_mut();
        // SAFETY: a null allocator and no flags are allowed; `raw` is a live
        // out pointer (Create rule).
        let status = unsafe { sys::CMBlockBufferCreateEmpty(ptr::null(), 2, 0, &mut raw) };
        assert_eq!(status, 0);
        let joined = Cf::from_owned(raw).expect("empty block");
        for piece in [&first, &second] {
            let part = block_owning(piece.clone()).expect("piece");
            // SAFETY: both blocks are live; the joined block retains `part`
            // and refers to all of its `piece.len()` bytes.
            let status = unsafe {
                sys::CMBlockBufferAppendBufferReference(
                    joined.as_mut(),
                    part.as_mut(),
                    0,
                    piece.len(),
                    0,
                )
            };
            assert_eq!(status, 0);
        }
        let mut length = 0usize;
        let mut total = 0usize;
        // SAFETY: `joined` is live; the out pointers are live locals.
        let status = unsafe {
            sys::CMBlockBufferGetDataPointer(
                joined.as_ptr(),
                0,
                &mut length,
                &mut total,
                ptr::null_mut(),
            )
        };
        assert_eq!(status, 0);
        assert_eq!((length, total), (first.len(), whole.len()));
        assert_eq!(block_bytes(joined.as_ptr()), Some(whole));
    }

    /// Asynchronous decode may read a unit after `push` returns. Each packet
    /// here is freed as soon as `push` returns and its memory is filled with
    /// other bytes, and every round must still match the first decode.
    #[test]
    fn decoding_from_packets_freed_after_push_matches_every_round() {
        let Some((packets, config)) = encoded(CodecId::H264, 12) else {
            return;
        };
        let expected: Vec<Vec<u8>> = yuv_pictures(open_decoder, &packets, &config)
            .iter()
            .map(|picture| match picture.samples() {
                PictureSamples::Cpu(bytes) => bytes.to_vec(),
                _ => Vec::new(),
            })
            .collect();
        assert_eq!(expected.len(), 12);
        let mut params = CodecParams::with_format(CodecId::H264, 64, 48, PixelFormat::Yuv420p);
        params.extra = config;
        for _ in 0..40 {
            let mut decoder = open_decoder(&params).expect("open");
            let mut outputs = Vec::new();
            let mut noise = Vec::new();
            for packet in &packets {
                let copy = packet.clone();
                outputs.extend(decoder.push(&copy).expect("push"));
                let size = copy.data.len();
                drop(copy);
                noise.push(vec![0xA5u8; size]);
            }
            outputs.extend(decoder.drain().expect("drain"));
            let got: Vec<Vec<u8>> = outputs
                .iter()
                .filter_map(|output| match output {
                    Output::Picture(picture) => match picture.samples() {
                        PictureSamples::Cpu(bytes) => Some(bytes.to_vec()),
                        _ => None,
                    },
                    Output::Audio(_) => None,
                })
                .collect();
            assert_eq!(got, expected);
        }
    }

    /// A textured picture that moves `n` quarter samples right and down,
    /// so the Rust MPEG-4 encoder writes quarter-sample vectors.
    fn drifting(width: usize, height: usize, n: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(width * height * 3 / 2);
        for row in 0..height {
            for col in 0..width {
                let (x, y) = (col * 4 + n * 3, row * 4 + n);
                bytes.push(
                    u8::try_from((x * 7 + y * 5 + ((x ^ y) >> 2)) / 4 % 200 + 28).unwrap_or(0),
                );
            }
        }
        for plane in 0..2 {
            for row in 0..height / 2 {
                for col in 0..width / 2 {
                    let v = (col * 3 + row * (2 + plane) + n) % 60 + 98;
                    bytes.push(u8::try_from(v).unwrap_or(128));
                }
            }
        }
        bytes
    }

    /// The Rust encoder's export, Simple and Advanced Simple, decoded by
    /// VideoToolbox against the Rust decoder. Today the session does not
    /// open: an `mp4v` format description without its `esds` is refused
    /// with -12909, so playback falls back to the Rust decoder and this
    /// test says it skipped. When the session opens, the pictures must
    /// match: Apple's inverse transform is not FFmpeg's, and FFmpeg's own
    /// Simple streams come back from Apple's decoder at 42 to 51 dB.
    #[test]
    fn videotoolbox_decodes_the_rust_mpeg4_export() {
        for extra in [Vec::new(), cutlass_mpeg4::ADVANCED_SIMPLE.to_vec()] {
            mpeg4_export_through_videotoolbox(extra);
        }
    }

    fn mpeg4_export_through_videotoolbox(extra: Vec<u8>) {
        use cutlass_encode::EncodeFactory;

        let (width, height) = (176u32, 144u32);
        let advanced = !extra.is_empty();
        let mut factory = EncodeFactory::new();
        cutlass_mpeg4::register_engine_encoders(&mut factory);
        let mut params =
            CodecParams::with_format(CodecId::Mpeg4, width, height, PixelFormat::Yuv420p);
        params.bitrate = 600_000;
        params.extra = extra;
        let mut encoder = factory.open(&params).expect("rust mpeg4 encoder");
        let mut packets = Vec::new();
        for n in 0..12 {
            let frame = CpuFrame::new(
                width,
                height,
                PixelFormat::Yuv420p,
                drifting(176, 144, n),
                FrameTime::new(i64::try_from(n).unwrap_or(0), 1, 30).expect("time"),
            )
            .expect("frame");
            packets.extend(encoder.push_frame(&FrameInput::Cpu(frame)).expect("encode"));
        }
        packets.extend(encoder.drain().expect("drain"));
        let config = packets
            .iter()
            .find_map(|packet| {
                packet.side.iter().find_map(|side| match side {
                    SideData::Config(bytes) => Some(bytes.clone()),
                    _ => None,
                })
            })
            .expect("layer headers");
        let kinds: Vec<u8> = packets.iter().map(|p| p.data[4] >> 6).collect();
        assert_eq!(kinds.contains(&2), advanced, "B-VOPs: {kinds:?}");

        let mut decode =
            CodecParams::with_format(CodecId::Mpeg4, width, height, PixelFormat::Yuv420p);
        decode.extra = config;
        let pictures = |decoder: &mut dyn Decoder| -> Vec<(i64, Vec<u8>)> {
            decode_all(decoder, &packets)
                .expect("decode")
                .into_iter()
                .filter_map(|output| match output {
                    Output::Picture(picture) => match picture.samples() {
                        PictureSamples::Cpu(bytes) => Some((picture.pts(), bytes.to_vec())),
                        _ => None,
                    },
                    Output::Audio(_) => None,
                })
                .collect()
        };
        let mut rust = cutlass_mpeg4::EngineDecoder::open(&decode).expect("rust decoder");
        let want = pictures(&mut rust);
        let mut platform = match open_decoder(&decode) {
            Ok(decoder) => decoder,
            Err(CodecError::Unsupported { what }) => {
                eprintln!(
                    "skipped: VideoToolbox declines MPEG-4 Visual ({what}), advanced {advanced}"
                );
                return;
            }
            Err(error) => panic!("VideoToolbox open: {error}"),
        };
        let got = pictures(platform.as_mut());
        let times = |p: &[(i64, Vec<u8>)]| p.iter().map(|p| p.0).collect::<Vec<_>>();
        assert_eq!(times(&want), (0..12).collect::<Vec<_>>());
        assert_eq!(times(&got), times(&want), "VideoToolbox order");
        let mut worst = f64::INFINITY;
        for ((_, a), (pts, b)) in want.iter().zip(&got) {
            assert_eq!(a.len(), b.len());
            let luma = (width * height) as usize;
            let se: f64 = a[..luma]
                .iter()
                .zip(&b[..luma])
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum();
            let mse = se / luma as f64;
            let psnr = if mse == 0.0 {
                99.0
            } else {
                10.0 * (255.0 * 255.0 / mse).log10()
            };
            eprintln!("videotoolbox mpeg4 advanced {advanced} picture {pts} luma psnr {psnr:.2}");
            worst = worst.min(psnr);
        }
        assert!(
            worst >= 35.0,
            "VideoToolbox differs from the Rust decoder: {worst:.2} dB"
        );
    }

    #[test]
    fn a_surface_picture_holds_the_samples_the_planar_copy_does() {
        let Some((packets, config)) = encoded(CodecId::H264, 6) else {
            return;
        };
        let planar = yuv_pictures(open_decoder, &packets, &config);
        let surfaces = yuv_pictures(open_surface_decoder, &packets, &config);
        assert_eq!(planar.len(), 6);
        assert_eq!(surfaces.len(), planar.len());
        for (cpu, kept) in planar.iter().zip(&surfaces) {
            assert_eq!(cpu.info(), kept.info());
            assert_eq!(cpu.pts(), kept.pts());
            let PictureSamples::Cpu(bytes) = cpu.samples() else {
                panic!("planar picture is not on the cpu");
            };
            let PictureSamples::Surface(surface) = kept.samples() else {
                panic!("surface picture was copied out");
            };
            let copied = surface.yuv420p().expect("copy out");
            assert_eq!(copied.as_slice(), bytes);
            assert!(Arc::ptr_eq(&copied, &surface.yuv420p().expect("again")));
        }
    }

    #[test]
    fn a_buffer_names_the_matrix_its_attachment_names() {
        let tagged = |tag: Option<*const std::ffi::c_void>| {
            let mut raw = ptr::null_mut();
            // SAFETY: plain sizes and format, no attributes, and a live out
            // pointer. The buffer is owned (Create rule) and goes to `Cf`.
            let status = unsafe {
                sys::CVPixelBufferCreate(ptr::null(), 64, 48, sys::NV12, ptr::null(), &mut raw)
            };
            assert_eq!(status, 0);
            let buffer = Cf::from_owned(raw).expect("buffer");
            if let Some(tag) = tag {
                // SAFETY: a live buffer, CoreVideo's constant key and name,
                // and mode 1, `kCVAttachmentMode_ShouldPropagate`.
                unsafe {
                    sys::CVBufferSetAttachment(
                        buffer.as_mut(),
                        sys::kCVImageBufferYCbCrMatrixKey,
                        tag,
                        1,
                    );
                }
            }
            let info = buffer_info(buffer.as_mut(), 64, 48);
            (info.matrix, info.cicp_matrix)
        };
        // SAFETY: CoreVideo's constant names, set at load.
        let (bt601, bt2020, bt709) = unsafe {
            (
                sys::kCVImageBufferYCbCrMatrix_ITU_R_601_4,
                sys::kCVImageBufferYCbCrMatrix_ITU_R_2020,
                sys::kCVImageBufferYCbCrMatrix_ITU_R_709_2,
            )
        };
        assert_eq!(tagged(Some(bt601)), (ColorMatrix::Bt601, 6));
        assert_eq!(tagged(Some(bt2020)), (ColorMatrix::Bt2020, 9));
        assert_eq!(tagged(Some(bt709)), (ColorMatrix::Bt709, 1));
        assert_eq!(tagged(None), (ColorMatrix::Unspecified, 2));
    }

    #[test]
    fn an_attachment_outlives_the_buffer_it_was_read_from() {
        // Long enough to be a real object and not a tagged pointer.
        let text = "a colour name this long is kept on the heap";
        let mut raw = ptr::null_mut();
        // SAFETY: plain sizes and format, no attributes, and a live out
        // pointer. The buffer is owned (Create rule) and goes to `Cf`.
        let status = unsafe {
            sys::CVPixelBufferCreate(ptr::null(), 64, 48, sys::NV12, ptr::null(), &mut raw)
        };
        assert_eq!(status, 0);
        let buffer = Cf::from_owned(raw).expect("buffer");
        let name = cf::string(text).expect("name");
        // SAFETY: CoreVideo's constant key, set at load.
        let key = unsafe { sys::kCVImageBufferYCbCrMatrixKey };
        // SAFETY: a live buffer and value, a constant key, and mode 1,
        // `kCVAttachmentMode_ShouldPropagate`.
        unsafe { sys::CVBufferSetAttachment(buffer.as_mut(), key, name.as_ptr(), 1) };
        drop(name);
        let first = attachment(buffer.as_mut(), key).expect("attachment");
        drop(attachment(buffer.as_mut(), key));
        drop(buffer);
        let again = cf::string(text).expect("name");
        assert!(same(&first, again.as_ptr()));
    }

    /// The app is offered for macOS 11. A call that system does not have is
    /// bound when it is first made, and the app is killed there.
    #[cfg(target_os = "macos")]
    #[test]
    fn nothing_links_the_attachment_calls_macos_11_lacks() {
        let program = std::fs::read(std::env::current_exe().expect("path")).expect("program");
        // Put together here, so the names looked for are not in the program.
        let names = |verb: &str| ["_CVBuffer", verb, "Attachment"].concat();
        let links = |name: String| {
            program
                .windows(name.len())
                .any(|part| part == name.as_bytes())
        };
        assert!(links(names("Get")), "the program's imports were not read");
        for verb in ["Copy", "Has"] {
            assert!(!links(names(verb)), "{verb}");
        }
    }

    #[test]
    fn a_surface_imports_as_two_metal_planes() {
        let Some((packets, config)) = encoded(CodecId::H264, 2) else {
            return;
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, _queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };
        let surfaces = yuv_pictures(open_surface_decoder, &packets, &config);
        let PictureSamples::Surface(surface) = surfaces[0].samples() else {
            panic!("surface picture was copied out");
        };
        let [luma, chroma] = super::super::metal::import_surface(&device, surface).expect("import");
        assert_eq!((luma.width(), luma.height()), (64, 48));
        assert_eq!(luma.format(), wgpu::TextureFormat::R8Unorm);
        assert_eq!((chroma.width(), chroma.height()), (32, 24));
        assert_eq!(chroma.format(), wgpu::TextureFormat::Rg8Unorm);
        let cpu = Surface::new(Arc::new(Dummy));
        assert!(super::super::metal::import_surface(&device, &cpu).is_none());
    }

    #[derive(Debug)]
    struct Dummy;

    impl cutlass_decode::PictureSurface for Dummy {
        fn yuv420p(&self) -> Result<Arc<Vec<u8>>, CodecError> {
            Ok(Arc::new(Vec::new()))
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn pictures_leave_in_display_order_once_drained() {
        for codec in [CodecId::H264, CodecId::Hevc] {
            let Some((packets, config)) = encoded(codec, 12) else {
                continue;
            };
            let mut params = CodecParams::with_format(codec, 64, 48, PixelFormat::Yuv420p);
            params.extra = config;
            let mut decoder = open_decoder(&params).expect("decode open");
            let pts: Vec<i64> = decode_all(decoder.as_mut(), &packets)
                .expect("decode")
                .iter()
                .filter_map(|output| match output {
                    Output::Picture(picture) => Some(picture.pts()),
                    Output::Audio(_) => None,
                })
                .collect();
            assert_eq!(pts, (0..12).collect::<Vec<_>>(), "{codec:?}");
            assert!(decoder.drain().expect("second drain").is_empty());
        }
    }

    #[test]
    fn reset_drops_pictures_still_in_flight() {
        let (packets, config) = encoded(CodecId::H264, 6).expect("h264");
        let mut params = CodecParams::with_format(CodecId::H264, 64, 48, PixelFormat::Yuv420p);
        params.extra = config;
        let mut decoder = open_decoder(&params).expect("decode open");
        for packet in &packets {
            let _ = decoder.push(packet).expect("decode");
        }
        decoder.reset();
        assert!(decoder.drain().expect("drain").is_empty());
        let again = decode_all(decoder.as_mut(), &packets).expect("decode after reset");
        assert_eq!(again.len(), 6);
    }

    #[test]
    fn a_session_the_system_invalidates_is_opened_again() {
        let (packets, config) = encoded(CodecId::H264, 6).expect("h264");
        let mut params = CodecParams::with_format(CodecId::H264, 64, 48, PixelFormat::Yuv420p);
        params.extra = config;
        let mut decoder = video_decoder(&params, false).expect("decode open");
        assert_eq!(decode_all(&mut decoder, &packets).expect("decode").len(), 6);
        // What iOS does to a hardware session when the app leaves the foreground.
        let raw = decoder.session.as_ref().expect("session").raw;
        // SAFETY: `raw` is the decoder's live session. Invalidating does not
        // release it, and later calls on it fail with an error code, which is
        // what this test checks.
        unsafe { sys::VTDecompressionSessionInvalidate(raw) };
        decoder.reset();
        let again = decode_all(&mut decoder, &packets).expect("decode after invalidate");
        assert_eq!(again.len(), 6);
    }

    #[test]
    fn an_encoder_session_the_system_invalidates_is_opened_again() {
        let mut encoder = video_encoder(&video_params(CodecId::H264, 64, 48)).expect("encode open");
        let frame = |pts: i64| {
            let shade = u8::try_from(pts * 20 % 200).unwrap_or(0);
            solid(64, 48, [shade, 40, 200, 255], pts)
        };
        let mut packets = Vec::new();
        for pts in 0..3 {
            packets.extend(encoder.push_frame(&frame(pts)).expect("encode"));
        }
        assert_eq!(packets.len(), 3);
        // What iOS does to a hardware session when the app leaves the
        // foreground in the middle of an export.
        // SAFETY: `session` is the encoder's live session. Invalidating does
        // not release it, and later calls on it fail with an error code,
        // which is what this test checks.
        unsafe { sys::VTCompressionSessionInvalidate(encoder.session) };
        for pts in 3..6 {
            packets.extend(
                encoder
                    .push_frame(&frame(pts))
                    .expect("encode after invalidate"),
            );
        }
        packets.extend(encoder.drain().expect("drain"));
        // No frame is lost or written twice, and the new session starts on
        // a picture that needs none of the old one's.
        assert_eq!(
            packets.iter().map(|packet| packet.pts).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5]
        );
        assert!(packets[3].keyframe);
        // The file's track holds the first session's parameter sets: every
        // packet decodes with them, and only the first carries them.
        let configs: Vec<&Vec<u8>> = packets
            .iter()
            .flat_map(|packet| &packet.side)
            .filter_map(|side| match side {
                SideData::Config(bytes) => Some(bytes),
                _ => None,
            })
            .collect();
        assert_eq!(configs.len(), 1);
        let mut params = CodecParams::with_format(CodecId::H264, 64, 48, PixelFormat::Yuv420p);
        params.extra = configs[0].clone();
        let mut decoder = open_decoder(&params).expect("decode open");
        let pictures = decode_all(decoder.as_mut(), &packets).expect("decode");
        assert_eq!(pictures.len(), 6);
    }

    #[test]
    fn h264_decodes_to_cpu_yuv_when_asked() {
        let mut encoder = open_encoder(&video_params(CodecId::H264, 64, 48)).expect("encode open");
        let mut packets = encoder
            .push_frame(&solid(64, 48, [220, 10, 10, 255], 0))
            .expect("encode");
        packets.extend(encoder.drain().expect("drain"));
        let config = packets
            .iter()
            .find_map(|packet| {
                packet.side.iter().find_map(|side| match side {
                    SideData::Config(bytes) if !bytes.is_empty() => Some(bytes.clone()),
                    _ => None,
                })
            })
            .expect("avcC");
        let mut decode_params =
            CodecParams::with_format(CodecId::H264, 64, 48, PixelFormat::Yuv420p);
        decode_params.extra = config;
        let mut decoder = open_decoder(&decode_params).expect("decode open");
        let mut pictures = Vec::new();
        for output in decode_all(decoder.as_mut(), &packets).expect("decode") {
            let Output::Picture(picture) = output else {
                panic!("picture");
            };
            pictures.push(picture);
        }
        let picture = pictures.first().expect("a picture");
        assert_eq!(picture.info().pixel, PixelFormat::Yuv420p);
        assert_eq!((picture.info().width, picture.info().height), (64, 48));
        let PictureSamples::Cpu(bytes) = picture.samples() else {
            panic!("cpu");
        };
        assert_eq!(bytes.len(), 64 * 48 * 3 / 2);
        let mean = |plane: &[u8]| {
            plane.iter().map(|&value| u64::from(value)).sum::<u64>() / plane.len() as u64
        };
        let (y, rest) = bytes.split_at(64 * 48);
        let (u, v) = rest.split_at(32 * 24);
        let (y, u, v) = (mean(y), mean(u), mean(v));
        assert!((40..=90).contains(&y), "red luma {y}");
        assert!(u < 128 && v > 180, "red chroma u {u} v {v}");
    }

    #[test]
    fn h264_round_trips_a_solid_color() {
        let mut encoder = open_encoder(&video_params(CodecId::H264, 64, 64)).expect("encode open");
        let platform =
            PlatformFrame::new(64, 64, 0, FrameTime::new(0, 1, 30).expect("time")).expect("token");
        assert_eq!(
            encoder.push_frame(&FrameInput::Platform(platform)),
            Err(CodecError::Unsupported {
                what: "platform frame",
            })
        );
        let mut packets = encoder
            .push_frame(&solid(64, 64, [220, 10, 10, 255], 0))
            .expect("encode");
        packets.extend(
            encoder
                .push_frame(&solid(64, 64, [10, 200, 10, 255], 1))
                .expect("second"),
        );
        packets.extend(encoder.drain().expect("drain"));
        assert!(encoder.drain().expect("second drain").is_empty());
        assert!(!packets.is_empty(), "h264 produced no packets");
        assert!(packets[0].keyframe);
        let config = packets
            .iter()
            .find_map(|packet| {
                packet.side.iter().find_map(|side| match side {
                    SideData::Config(bytes) if !bytes.is_empty() => Some(bytes.clone()),
                    _ => None,
                })
            })
            .expect("avcC");
        let mut decode_params = video_params(CodecId::H264, 64, 64);
        decode_params.extra = config;
        let mut decoder = open_decoder(&decode_params).expect("decode open");
        let bad = decoder.push(&Packet {
            stream: 0,
            data: vec![0, 0, 0, 1, 0xff],
            pts: 0,
            duration: 1,
            timescale: 30,
            keyframe: false,
            side: Vec::new(),
        });
        assert!(bad.is_err(), "a broken access unit must fail");
        let mut pictures = Vec::new();
        for output in decode_all(decoder.as_mut(), &packets).expect("decode") {
            let Output::Picture(picture) = output else {
                panic!("picture");
            };
            pictures.push(picture);
        }
        assert!(
            !pictures.is_empty(),
            "no pictures from {} packets",
            packets.len()
        );
        let PictureSamples::Platform { token } = pictures[0].samples() else {
            panic!("platform");
        };
        let copied = to_cpu(&pictures[0]).expect("cpu copy");
        let PictureSamples::Cpu(bytes) = copied.samples() else {
            panic!("cpu");
        };
        let red = channel_sum(bytes, 0);
        let green = channel_sum(bytes, 1);
        let blue = channel_sum(bytes, 2);
        assert!(
            red > green.saturating_mul(4) && red > blue.saturating_mul(4),
            "red {red} green {green} blue {blue}"
        );
        release_buffer(token).expect("release");
        assert_eq!(
            release_buffer(token),
            Err(CodecError::Unsupported {
                what: "platform frame",
            })
        );
        for picture in pictures.iter().skip(1) {
            if let PictureSamples::Platform { token } = picture.samples() {
                release_buffer(token).expect("release");
            }
        }
    }

    #[test]
    fn a_retained_frame_encodes_without_a_cpu_copy() {
        let mut encoder = open_encoder(&video_params(CodecId::H264, 64, 64)).expect("encode open");
        let mut packets = encoder
            .push_frame(&solid(64, 64, [220, 10, 10, 255], 0))
            .expect("encode");
        packets.extend(encoder.drain().expect("drain"));
        let config = packets
            .iter()
            .find_map(|packet| {
                packet.side.iter().find_map(|side| match side {
                    SideData::Config(bytes) if !bytes.is_empty() => Some(bytes.clone()),
                    _ => None,
                })
            })
            .expect("avcC");
        let mut decode_params = video_params(CodecId::H264, 64, 64);
        decode_params.extra = config;
        let mut decoder = open_decoder(&decode_params).expect("decode open");
        let mut token = None;
        for output in decode_all(decoder.as_mut(), &packets).expect("decode") {
            let Output::Picture(picture) = output else {
                panic!("picture");
            };
            if token.is_none() {
                let PictureSamples::Platform { token: published } = picture.samples() else {
                    panic!("platform");
                };
                token = Some((published, picture.pts(), picture.timescale()));
            } else if let PictureSamples::Platform { token } = picture.samples() {
                release_buffer(token).expect("release extra");
            }
        }
        let (token, pts, timescale) = token.expect("retained frame");
        let mut again = open_encoder(&video_params(CodecId::H264, 64, 64)).expect("second encode");
        let frame = PlatformFrame::new(
            64,
            64,
            token,
            FrameTime::new(pts, 1, timescale).expect("time"),
        )
        .expect("platform frame");
        let mut encoded = again
            .push_frame(&FrameInput::Platform(frame))
            .expect("encode token");
        encoded.extend(again.drain().expect("drain"));
        assert!(!encoded.is_empty(), "token produced no packets");
        let second_config = encoded
            .iter()
            .find_map(|packet| {
                packet.side.iter().find_map(|side| match side {
                    SideData::Config(bytes) if !bytes.is_empty() => Some(bytes.clone()),
                    _ => None,
                })
            })
            .expect("second avcC");
        let mut second_params = video_params(CodecId::H264, 64, 64);
        second_params.extra = second_config;
        let mut second = open_decoder(&second_params).expect("second decode");
        let mut red = 0u64;
        for output in decode_all(second.as_mut(), &encoded).expect("decode token") {
            let Output::Picture(picture) = output else {
                continue;
            };
            let PictureSamples::Platform { token: decoded } = picture.samples() else {
                panic!("platform");
            };
            let copied = to_cpu(&picture).expect("cpu");
            release_buffer(decoded).expect("release decoded");
            let PictureSamples::Cpu(bytes) = copied.samples() else {
                panic!("cpu");
            };
            red += channel_sum(bytes, 0);
        }
        release_buffer(token).expect("release source");
        assert!(red > 0, "retained frame encoded to black");
    }

    #[test]
    fn vp8_is_declined() {
        let err = match open_encoder(&video_params(CodecId::Vp8, 64, 64)) {
            Err(err) => err,
            Ok(_) => panic!("vp8"),
        };
        assert_eq!(err, CodecError::Unsupported { what: "vp8" });
    }

    #[test]
    fn an_odd_h264_size_is_declined() {
        let err = match open_encoder(&video_params(CodecId::H264, 63, 64)) {
            Err(err) => err,
            Ok(_) => panic!("odd"),
        };
        assert_eq!(
            err,
            CodecError::Unsupported {
                what: "odd video size"
            }
        );
    }

    fn color_round_trip(codec: CodecId) -> Result<(), CodecError> {
        let mut encoder = open_encoder(&video_params(codec, 64, 64))?;
        let mut packets = encoder.push_frame(&solid(64, 64, [220, 10, 10, 255], 0))?;
        packets.extend(encoder.push_frame(&solid(64, 64, [220, 10, 10, 255], 1))?);
        packets.extend(encoder.drain()?);
        if packets.is_empty() {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "no packets",
            });
        }
        let mut decode_params = video_params(codec, 64, 64);
        if let Some(config) = packets.iter().find_map(|packet| {
            packet.side.iter().find_map(|side| match side {
                SideData::Config(bytes) if !bytes.is_empty() => Some(bytes.clone()),
                _ => None,
            })
        }) {
            decode_params.extra = config;
        }
        let mut decoder = open_decoder(&decode_params)?;
        let mut red = 0u64;
        let mut green = 0u64;
        let mut blue = 0u64;
        for output in decode_all(decoder.as_mut(), &packets)? {
            let Output::Picture(picture) = output else {
                continue;
            };
            let PictureSamples::Platform { token } = picture.samples() else {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "platform",
                });
            };
            let copied = to_cpu(&picture);
            let released = release_buffer(token);
            let copied = copied?;
            released?;
            let PictureSamples::Cpu(bytes) = copied.samples() else {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "cpu",
                });
            };
            red += channel_sum(bytes, 0);
            green += channel_sum(bytes, 1);
            blue += channel_sum(bytes, 2);
        }
        if red == 0 || red <= green.saturating_mul(4) || red <= blue.saturating_mul(4) {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "color",
            });
        }
        Ok(())
    }

    #[test]
    fn hevc_round_trips_a_solid_color_when_the_hardware_can() {
        match color_round_trip(CodecId::Hevc) {
            Ok(()) => {}
            Err(CodecError::Unsupported { .. }) => {}
            Err(err) => panic!("{err}"),
        }
    }

    #[test]
    fn prores_round_trips_a_solid_color_when_the_hardware_can() {
        match color_round_trip(CodecId::Prores) {
            Ok(()) => {}
            Err(CodecError::Unsupported { .. }) => {}
            Err(err) => panic!("{err}"),
        }
    }

    #[test]
    fn mjpeg_round_trips_a_solid_color_when_the_hardware_can() {
        match color_round_trip(CodecId::Mjpeg) {
            Ok(()) => {}
            Err(CodecError::Unsupported { .. }) => {}
            Err(err) => panic!("{err}"),
        }
    }

    #[test]
    fn later_video_codecs_decline_or_open() {
        for codec in [CodecId::Av1, CodecId::Vp9, CodecId::Mpeg4, CodecId::Mpeg2] {
            match color_round_trip(codec) {
                Ok(()) | Err(CodecError::Unsupported { .. }) => {}
                Err(err) => panic!("{codec:?} {err}"),
            }
        }
    }

    #[test]
    fn random_packets_fail_closed() {
        let mut decoder = open_decoder(&video_params(CodecId::H264, 64, 64)).expect("open");
        let mut state = 0x1234_5678u32;
        for _ in 0..32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let len = usize::try_from(state % 48).unwrap_or(0);
            let mut data = Vec::with_capacity(len);
            for index in 0..len {
                let byte = state.wrapping_add(u32::try_from(index).unwrap_or(0)) % 256;
                data.push(u8::try_from(byte).unwrap_or(0));
            }
            let result = decoder.push(&Packet {
                stream: 0,
                data,
                pts: 0,
                duration: 1,
                timescale: 30,
                keyframe: false,
                side: Vec::new(),
            });
            assert!(result.is_err());
        }
    }

    #[test]
    fn an_empty_h264_packet_is_an_invalid_call() {
        let mut decoder = open_decoder(&video_params(CodecId::H264, 64, 64)).expect("open");
        let err = decoder.push(&Packet {
            stream: 0,
            data: Vec::new(),
            pts: 0,
            duration: 1,
            timescale: 30,
            keyframe: true,
            side: Vec::new(),
        });
        assert_eq!(
            err,
            Err(CodecError::InvalidApi {
                what: "empty packet"
            })
        );
    }
}
