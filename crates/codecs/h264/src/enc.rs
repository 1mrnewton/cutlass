//! High-profile CABAC encoder.
//!
//! Each picture is one slice. A stream opens with an IDR picture, and another
//! follows when the keyframe interval has passed, when the picture is a scene
//! cut, or when the caller forces one. The parameter sets ride with each IDR
//! picture and with no other. A later picture is a P slice: skipped when it matches the previous reconstruction, and
//! 16×16 motion otherwise. One frame is held back so the picture in between
//! can be a B slice, using the previous and next reconstructions. The search
//! is a radius-1 diamond, the same shape x264 uses, then a half-pel diamond
//! and a quarter-pel diamond. A macroblock stays 16×16 unless a 16×8, 8×16,
//! or four 8×8 blocks predict it more cheaply. Inter luma uses an 8×8
//! transform when that residual is closer than sixteen 4×4 transforms.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cutlass_decode::{
    CodecError, CodecId, CodecParams, ColorRange, MatrixCoefficients, Packet, VideoDecoder,
};
use cutlass_encode::{VideoEncoder, VideoInput};

use crate::dec::H264Decoder;
use crate::nal;
use crate::subpel::{MAX_BLOCK, Subpel};
use crate::tables::{CABAC_MN, RANGE_LPS, TRANS_LPS, TRANS_MPS};

pub struct H264Encoder {
    width: u32,
    height: u32,
    /// Whole macroblocks: the encoder predicts and codes this size, the
    /// SPS crops it to `width` × `height`, and every decoder predicts from
    /// the uncropped reconstruction, so the encoder's planes are this size.
    coded_w: u32,
    coded_h: u32,
    mb_w: u32,
    mb_h: u32,
    length_size: u8,
    extra: Vec<u8>,
    cancel: Arc<AtomicBool>,
    drained: bool,
    idr_pic_id: u32,
    next_fn: u32,
    display: u32,
    mirror: H264Decoder,
    anchor: Option<Planes>,
    held: Option<Held>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    qp: i32,
    bitrate: u32,
    spent: u64,
    budget: u64,
    /// Hold the rate over each second: the budget does not carry past one.
    constant: bool,
    /// Time noted in the current second, in the input timescale.
    window: i64,
    /// What the VUI says about the samples.
    signal: Signal,
    /// `level_idc` in the SPS and the `avcC` record.
    level: u8,
    /// The first picture since the open or the last reset has set the level
    /// and the starting QP from its frame rate.
    settled: bool,
    /// Longest time from one IDR picture to the next, in milliseconds. Zero
    /// codes no IDR picture for time alone.
    keyframe_ms: u32,
    /// Code a scene cut as an IDR picture.
    scene_cut: bool,
    /// Time coded since the last IDR picture began, in `gop_timescale`.
    gop_ticks: i64,
    gop_timescale: u32,
    /// Pictures since the last IDR picture, that one included.
    gop_frames: u32,
    /// The last input picture, reduced, to tell a scene cut from.
    glance: Option<Glance>,
}

/// Two seconds, the keyframe interval when the caller names none.
const KEYFRAME_MS: u32 = 2000;

/// A frame rate no input is expected to pass. The keyframe interval counted
/// in pictures at this rate bounds a group whose durations say nothing.
const FASTEST_FPS: u64 = 150;

/// Pictures the decoder holds for reference and reorder, as the VUI says.
const DPB_FRAMES: u32 = 2;

/// The colour description for the VUI, as ISO/IEC 23091-2 codes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Signal {
    /// `None` when the caller did not name a range.
    full_range: Option<bool>,
    primaries: u8,
    transfer: u8,
    matrix: u8,
}

impl Signal {
    const UNSPECIFIED: u8 = 2;

    fn of(params: &CodecParams) -> Self {
        let full_range = match params.range {
            ColorRange::Unspecified => None,
            ColorRange::Limited | ColorRange::Studio => Some(false),
            ColorRange::Full => Some(true),
        };
        // Identity is for 4:4:4 only, and this encoder codes 4:2:0.
        let matrix = match params.matrix {
            MatrixCoefficients::Rgb => Self::UNSPECIFIED,
            other => other.cicp(),
        };
        Self {
            full_range,
            primaries: params.primaries.cicp(),
            transfer: params.transfer.cicp(),
            matrix,
        }
    }

    fn described(self) -> bool {
        self.primaries != Self::UNSPECIFIED
            || self.transfer != Self::UNSPECIFIED
            || self.matrix != Self::UNSPECIFIED
    }

    fn present(self) -> bool {
        self.full_range.is_some() || self.described()
    }
}

struct Held {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    pts: i64,
    duration: i64,
    timescale: u32,
    index: u32,
}

#[derive(Clone)]
struct Planes {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    /// Half-sample luma for the motion search, shared by clones of this picture.
    sub: Arc<Subpel>,
}

pub fn register_encoders(factory: &mut cutlass_encode::EncodeFactory) {
    factory.register_video(CodecId::H264, open_encoder);
}

fn open_encoder(params: &CodecParams) -> Result<Box<dyn VideoEncoder>, CodecError> {
    Ok(Box::new(H264Encoder::open(params)?))
}

impl H264Encoder {
    pub fn open(params: &CodecParams) -> Result<Self, CodecError> {
        if params.codec != CodecId::H264 {
            return Err(CodecError::Unsupported { what: "codec" });
        }
        if params.width == 0 || params.height == 0 || params.width > 4096 || params.height > 4096 {
            return Err(CodecError::Limit { what: "coded size" });
        }
        if !params.width.is_multiple_of(2) || !params.height.is_multiple_of(2) {
            return Err(CodecError::Unsupported {
                what: "chroma format",
            });
        }
        let pixels = u64::from(params.width) * u64::from(params.height);
        if pixels > 8_388_608 {
            return Err(CodecError::Limit { what: "coded size" });
        }
        let length_size = if params.nal_length_size == 0 {
            0
        } else if params.nal_length_size == 4 {
            4
        } else {
            return Err(CodecError::Unsupported {
                what: "nal length size",
            });
        };
        let mb_w = params.width.div_ceil(16);
        let mb_h = params.height.div_ceil(16);
        let signal = Signal::of(params);
        // The frame rate is not known until the first picture: 30 until then.
        let level = level_for(mb_w, mb_h, (30, 1), params.bitrate);
        let sps = sequence(mb_w, mb_h, params.width, params.height, level, signal);
        let pps = picture();
        let extra = avcc(&sps, &pps, level);
        Ok(Self {
            width: params.width,
            height: params.height,
            coded_w: mb_w * 16,
            coded_h: mb_h * 16,
            mb_w,
            mb_h,
            length_size,
            extra,
            cancel: Arc::new(AtomicBool::new(false)),
            drained: false,
            idr_pic_id: 0,
            next_fn: 1,
            display: 0,
            mirror: H264Decoder::open(params)?,
            anchor: None,
            held: None,
            sps,
            pps,
            qp: initial_qp(params.bitrate, params.width, params.height, (30, 1)),
            bitrate: params.bitrate,
            spent: 0,
            budget: 0,
            constant: params.constant_rate,
            window: 0,
            signal,
            level,
            settled: false,
            keyframe_ms: KEYFRAME_MS,
            scene_cut: true,
            gop_ticks: 0,
            gop_timescale: 0,
            gop_frames: 0,
            glance: None,
        })
    }

    /// The longest time from one IDR picture to the next, in milliseconds.
    /// It starts at two seconds. Zero codes no IDR picture for time alone:
    /// the first picture, a scene cut and `force_keyframe` still code one.
    pub fn set_keyframe_interval(&mut self, milliseconds: u32) {
        self.keyframe_ms = milliseconds;
    }

    /// Whether a scene cut is coded as an IDR picture. It starts on.
    pub fn set_scene_cut(&mut self, on: bool) {
        self.scene_cut = on;
        if !on {
            self.glance = None;
        }
    }

    /// Set the level and the starting QP from the first picture's frame
    /// rate. A level that differs from the one guessed at the open rewrites
    /// the SPS and the `avcC` record before any packet carries them.
    fn settle(&mut self, duration: i64, timescale: u32) {
        if self.settled {
            return;
        }
        self.settled = true;
        let rate = match u64::try_from(duration) {
            Ok(ticks) if ticks > 0 && timescale > 0 => (u64::from(timescale), ticks),
            _ => (30, 1),
        };
        self.qp = initial_qp(self.bitrate, self.width, self.height, rate);
        let level = level_for(self.mb_w, self.mb_h, rate, self.bitrate);
        if level != self.level {
            self.level = level;
            self.sps = sequence(
                self.mb_w,
                self.mb_h,
                self.width,
                self.height,
                level,
                self.signal,
            );
            self.extra = avcc(&self.sps, &self.pps, level);
        }
    }

    /// Whether `ticks` in `timescale` since the last IDR picture is at least
    /// `milliseconds`, or the pictures since then are that long at the
    /// fastest frame rate.
    fn group_is(&self, milliseconds: u32, timescale: u32) -> bool {
        let ticks = if self.gop_timescale == timescale || self.gop_timescale == 0 {
            i128::from(self.gop_ticks)
        } else {
            i128::from(self.gop_ticks) * i128::from(timescale) / i128::from(self.gop_timescale)
        };
        let by_time = ticks * 1000 >= i128::from(milliseconds) * i128::from(timescale);
        let by_count = u64::from(self.gop_frames) * 1000 >= u64::from(milliseconds) * FASTEST_FPS;
        by_time || by_count
    }

    /// Count one coded picture toward the group since the last IDR picture.
    fn count(&mut self, duration: i64, timescale: u32, idr: bool) {
        if idr {
            self.gop_ticks = 0;
            self.gop_frames = 0;
            self.gop_timescale = timescale;
        } else if self.gop_timescale != timescale && self.gop_timescale != 0 {
            let scaled =
                i128::from(self.gop_ticks) * i128::from(timescale) / i128::from(self.gop_timescale);
            self.gop_ticks = i64::try_from(scaled).unwrap_or(i64::MAX);
            self.gop_timescale = timescale;
        }
        self.gop_ticks = self.gop_ticks.saturating_add(duration.max(0));
        self.gop_frames = self.gop_frames.saturating_add(1);
    }

    fn hold(&mut self, input: &VideoInput, duration: i64) -> Held {
        let picture = &input.picture;
        let (w, h) = (self.width as usize, self.height as usize);
        let (cw, ch) = (self.coded_w as usize, self.coded_h as usize);
        let frame = Held {
            y: pad_plane(picture.y(), (w, h), (cw, ch)),
            u: pad_plane(picture.u(), (w / 2, h / 2), (cw / 2, ch / 2)),
            v: pad_plane(picture.v(), (w / 2, h / 2), (cw / 2, ch / 2)),
            pts: input.pts,
            duration,
            timescale: input.timescale,
            index: self.display,
        };
        self.display = self.display.wrapping_add(1);
        frame
    }

    fn encode_idr(&mut self, frame: Held) -> Result<Packet, CodecError> {
        let slice = intra_slice(
            self.mb_w,
            self.mb_h,
            self.idr_pic_id,
            &Source {
                y: &frame.y,
                u: &frame.u,
                v: &frame.v,
                width: self.coded_w,
                height: self.coded_h,
            },
            self.qp,
        );
        // Clause 7.4.3: `idr_pic_id` lies in 0 to 65535. Two IDR pictures
        // in a row still differ, 65535 then 0.
        self.idr_pic_id = (self.idr_pic_id + 1) & 0xFFFF;
        self.next_fn = 1;
        self.display = 1;
        let unit = self.unit(3, 5, &slice);
        self.absorb(&unit, frame.pts)?;
        self.note(unit.len(), frame.duration, frame.timescale);
        Ok(Packet::video(
            unit,
            frame.pts,
            frame.duration,
            frame.timescale,
            true,
        ))
    }

    fn encode_p(&mut self, frame: Held) -> Result<Packet, CodecError> {
        let Some(reference) = self.anchor.clone() else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "reference picture",
            });
        };
        let src = Source {
            y: &frame.y,
            u: &frame.u,
            v: &frame.v,
            width: self.coded_w,
            height: self.coded_h,
        };
        let poc = (frame.index.wrapping_mul(2)) & 15;
        let slice = if self
            .anchor
            .as_ref()
            .is_some_and(|plane| self.shows_the_same(plane, &frame))
        {
            p_skip_slice(self.mb_w, self.mb_h, self.next_fn, poc, self.qp)
        } else {
            p_slice(
                self.mb_w,
                self.mb_h,
                self.next_fn,
                poc,
                &src,
                &reference,
                self.qp,
            )
        };
        self.next_fn = (self.next_fn + 1) & 15;
        let unit = self.unit(3, 1, &slice);
        self.absorb(&unit, frame.pts)?;
        self.note(unit.len(), frame.duration, frame.timescale);
        Ok(Packet::video(
            unit,
            frame.pts,
            frame.duration,
            frame.timescale,
            false,
        ))
    }

    fn encode_b(
        &mut self,
        frame: Held,
        past: &Planes,
        future: &Planes,
    ) -> Result<Packet, CodecError> {
        let src = Source {
            y: &frame.y,
            u: &frame.u,
            v: &frame.v,
            width: self.coded_w,
            height: self.coded_h,
        };
        let poc = (frame.index.wrapping_mul(2)) & 15;
        let slice = b_slice(
            (self.mb_w, self.mb_h),
            self.next_fn,
            poc,
            &src,
            past,
            future,
            self.qp,
        );
        // No picture predicts from a B picture, so the mirror decoder is not
        // given it.
        let unit = self.unit(0, 1, &slice);
        self.note(unit.len(), frame.duration, frame.timescale);
        Ok(Packet::video(
            unit,
            frame.pts,
            frame.duration,
            frame.timescale,
            false,
        ))
    }

    /// Whether `frame` matches `plane` everywhere the crop shows. A P_Skip
    /// copies the reference's padding too, so the padding need not match.
    fn shows_the_same(&self, plane: &Planes, frame: &Held) -> bool {
        let (w, h) = (self.width as usize, self.height as usize);
        let cw = self.coded_w as usize;
        let same = |a: &[u8], b: &[u8], w: usize, h: usize, stride: usize| {
            (0..h).all(|row| a[row * stride..row * stride + w] == b[row * stride..row * stride + w])
        };
        same(&plane.y, &frame.y, w, h, cw)
            && same(&plane.u, &frame.u, w / 2, h / 2, cw / 2)
            && same(&plane.v, &frame.v, w / 2, h / 2, cw / 2)
    }

    /// One access unit. An IDR picture carries the parameter sets, so a
    /// decoder can start at any of them. No other picture repeats them.
    fn unit(&self, ref_idc: u8, kind: u8, slice: &[u8]) -> Vec<u8> {
        let mut unit = Vec::new();
        if kind == 5 {
            unit.extend(self.wrap(3, 7, &self.sps));
            unit.extend(self.wrap(3, 8, &self.pps));
        }
        unit.extend(self.wrap(ref_idc, kind, slice));
        unit
    }

    fn wrap(&self, ref_idc: u8, kind: u8, rbsp: &[u8]) -> Vec<u8> {
        if self.length_size == 0 {
            nal::annex_b_nal(ref_idc, kind, rbsp)
        } else {
            nal::length_nal(self.length_size, ref_idc, kind, rbsp)
        }
    }

    fn note(&mut self, bytes: usize, duration: i64, timescale: u32) {
        if self.bitrate == 0 || timescale == 0 || duration <= 0 {
            return;
        }
        let target = u64::from(self.bitrate).saturating_mul(u64::try_from(duration).unwrap_or(0))
            / u64::from(timescale);
        self.budget = self.budget.saturating_add(target);
        self.spent = self.spent.saturating_add((bytes as u64).saturating_mul(8));
        self.qp = next_qp(self.qp, self.spent, self.budget);
        if self.constant {
            self.window = self.window.saturating_add(duration);
            if self.window >= i64::from(timescale) {
                // A new second starts with its own budget: an easy second
                // does not save bits for a hard one.
                self.window = 0;
                self.spent = 0;
                self.budget = 0;
            }
        }
    }

    /// Decode a reference picture as every decoder will, and keep it to
    /// predict from.
    fn absorb(&mut self, unit: &[u8], pts: i64) -> Result<(), CodecError> {
        let packet = Packet::video(unit.to_vec(), pts, 1, 1, true);
        self.mirror.push(&packet)?;
        let coded = self.coded_w as usize * self.coded_h as usize;
        let Some((y, u, v)) = self
            .mirror
            .coded_picture_at(pts)
            .filter(|(y, u, v)| y.len() == coded && u.len() == coded / 4 && v.len() == coded / 4)
        else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "reference picture",
            });
        };
        // The planes are the whole macroblocks, as decoders predict from.
        let sub = Arc::new(Subpel::new(&y, self.coded_w, self.coded_h));
        self.anchor = Some(Planes { y, u, v, sub });
        Ok(())
    }
}

impl VideoEncoder for H264Encoder {
    fn codec(&self) -> CodecId {
        CodecId::H264
    }

    fn push(&mut self, input: &VideoInput) -> Result<Vec<Packet>, CodecError> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(CodecError::Cancelled);
        }
        if input.picture.width() != self.width || input.picture.height() != self.height {
            return Err(CodecError::InvalidApi {
                what: "picture size",
            });
        }
        if input.timescale == 0 {
            return Err(CodecError::InvalidApi { what: "timescale" });
        }
        self.drained = false;
        let duration = if input.duration == 0 {
            1
        } else {
            input.duration
        };
        self.settle(input.duration, input.timescale);
        let arrival = self.hold(input, duration);
        let mut key = input.force_keyframe
            || self.anchor.is_none()
            || (self.keyframe_ms != 0 && self.group_is(self.keyframe_ms, input.timescale));
        if self.scene_cut {
            let glance = Glance::of(&arrival.y, self.coded_w as usize, self.coded_h as usize);
            // A cut right after an IDR picture stays a P picture: a burst of
            // cuts must not become a burst of intra pictures.
            let apart = match self.keyframe_ms {
                0 => KEYFRAME_MS / 10,
                interval => interval / 10,
            };
            key = key
                || (self.group_is(apart, input.timescale)
                    && self
                        .glance
                        .as_ref()
                        .is_some_and(|last| glance.cuts_from(last)));
            self.glance = Some(glance);
        }
        self.count(duration, input.timescale, key);
        if key {
            let mut packets = Vec::new();
            if let Some(held) = self.held.take() {
                packets.push(self.encode_p(held)?);
            }
            packets.push(self.encode_idr(arrival)?);
            return Ok(packets);
        }
        let Some(held) = self.held.take() else {
            self.held = Some(arrival);
            return Ok(Vec::new());
        };
        let past = self.anchor.clone().ok_or(CodecError::Malformed {
            at_bit: 0,
            what: "reference picture",
        })?;
        let p = self.encode_p(arrival)?;
        let Some(future) = self.anchor.clone() else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "reference picture",
            });
        };
        let b = self.encode_b(held, &past, &future)?;
        Ok(vec![p, b])
    }

    fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
        if self.drained {
            return Ok(Vec::new());
        }
        self.drained = true;
        if let Some(held) = self.held.take() {
            return Ok(vec![self.encode_p(held)?]);
        }
        Ok(Vec::new())
    }

    fn reset(&mut self) {
        self.drained = false;
        self.idr_pic_id = 0;
        self.next_fn = 1;
        self.display = 0;
        self.anchor = None;
        self.held = None;
        self.qp = initial_qp(self.bitrate, self.width, self.height, (30, 1));
        self.spent = 0;
        self.budget = 0;
        self.window = 0;
        self.settled = false;
        self.gop_ticks = 0;
        self.gop_timescale = 0;
        self.gop_frames = 0;
        self.glance = None;
        self.mirror.reset();
        self.cancel.store(false, Ordering::Relaxed);
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn extradata(&self) -> &[u8] {
        &self.extra
    }
}

/// `src` at `size`, copied into a `coded` plane with its last column and
/// row repeated into the padding.
fn pad_plane(src: &[u8], size: (usize, usize), coded: (usize, usize)) -> Vec<u8> {
    let ((w, h), (cw, ch)) = (size, coded);
    if (w, h) == (cw, ch) {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(cw * ch);
    for row in src.chunks_exact(w).take(h) {
        out.extend_from_slice(row);
        let last = row.last().copied().unwrap_or(128);
        out.resize(out.len() + (cw - w), last);
    }
    let last_row = out.len().saturating_sub(cw);
    while out.len() < cw * ch {
        out.extend_from_within(last_row..last_row + cw);
    }
    out
}

/// A luma plane reduced by box averaging, small enough that comparing two
/// costs little next to coding one picture.
struct Glance {
    width: usize,
    height: usize,
    samples: Vec<u8>,
}

/// Side of the blocks a [`Glance`] is compared in.
const GLANCE_BLOCK: usize = 8;

/// How far, in reduced samples, a block looks for itself in the last picture.
const GLANCE_REACH: isize = 4;

/// The largest reduced plane, in samples.
const GLANCE_AREA: usize = 65_536;

impl Glance {
    /// `luma` is `width` × `height`, both multiples of 16. Each sample here
    /// is the mean of a square of 4, 8 or 16 luma samples a side.
    fn of(luma: &[u8], width: usize, height: usize) -> Self {
        let mut scale = 4;
        while scale < 16 && (width / scale) * (height / scale) > GLANCE_AREA {
            scale *= 2;
        }
        let (small_w, small_h) = (width / scale, height / scale);
        let mut samples = Vec::with_capacity(small_w * small_h);
        let mut sums = vec![0u32; small_w];
        let area = (scale * scale) as u32;
        for rows in luma.chunks_exact(width * scale).take(small_h) {
            sums.fill(0);
            for row in rows.chunks_exact(width) {
                for (sum, cells) in sums.iter_mut().zip(row.chunks_exact(scale)) {
                    *sum += cells.iter().map(|cell| u32::from(*cell)).sum::<u32>();
                }
            }
            samples.extend(
                sums.iter()
                    .map(|sum| u8::try_from((sum + area / 2) / area).unwrap_or(u8::MAX)),
            );
        }
        Self {
            width: small_w,
            height: small_h,
            samples,
        }
    }

    /// Sum of the block's samples and of each one's distance from the
    /// block's mean, the distance scaled by the sample count.
    fn block(&self, x: usize, y: usize, w: usize, h: usize) -> (i32, i32) {
        let rows = || (y..y + h).map(|row| &self.samples[row * self.width + x..][..w]);
        let sum: i32 = rows().flatten().map(|cell| i32::from(*cell)).sum();
        let count = (w * h) as i32;
        let spread = rows()
            .flatten()
            .map(|cell| (i32::from(*cell) * count - sum).abs())
            .sum();
        (sum, spread)
    }

    /// Whether this picture starts a new scene after `last`.
    ///
    /// Each block is matched against `last` within [`GLANCE_REACH`], with
    /// both blocks' means taken out, so a pan, a fade or a flash still
    /// matches. The picture is a cut when what is left after the best match
    /// is at least [`CUT_SHARE`] of what the block holds on its own, summed
    /// over the picture: predicting from `last` then saves too little over
    /// coding the picture intra. A picture that differs from `last` by less
    /// than [`CUT_FLOOR`] a sample is never a cut.
    fn cuts_from(&self, last: &Self) -> bool {
        let Some((inter, intra)) = self.costs_from(last) else {
            return false;
        };
        let samples = self.samples.len() as u64;
        inter >= samples * CUT_FLOOR && inter * 100 >= intra * CUT_SHARE
    }

    /// What predicting this picture from `last` leaves, and what the picture
    /// holds on its own, both as sums of sample differences. `None` when the
    /// two are not the same size.
    fn costs_from(&self, last: &Self) -> Option<(u64, u64)> {
        if (self.width, self.height) != (last.width, last.height) || self.samples.is_empty() {
            return None;
        }
        let (mut inter, mut intra) = (0u64, 0u64);
        for y in (0..self.height).step_by(GLANCE_BLOCK) {
            let h = GLANCE_BLOCK.min(self.height - y);
            for x in (0..self.width).step_by(GLANCE_BLOCK) {
                let w = GLANCE_BLOCK.min(self.width - x);
                let count = (w * h) as u64;
                let (sum, spread) = self.block(x, y, w, h);
                let left = self.best_match(last, (x, y, w, h), sum);
                inter += u64::from(left.unsigned_abs()) / count;
                intra += u64::from(spread.unsigned_abs()) / count;
            }
        }
        Some((inter, intra))
    }

    /// The least scaled difference between the block at `area` and a block
    /// of `last` within reach, means taken out.
    fn best_match(&self, last: &Self, area: (usize, usize, usize, usize), sum: i32) -> i32 {
        let (x, y, w, h) = area;
        let count = (w * h) as i32;
        let mut best = i32::MAX;
        for dy in -GLANCE_REACH..=GLANCE_REACH {
            let Some(top) = y
                .checked_add_signed(dy)
                .filter(|top| top + h <= last.height)
            else {
                continue;
            };
            for dx in -GLANCE_REACH..=GLANCE_REACH {
                let Some(left) = x
                    .checked_add_signed(dx)
                    .filter(|left| left + w <= last.width)
                else {
                    continue;
                };
                let theirs = |row: usize| &last.samples[(top + row) * last.width + left..][..w];
                let their_sum: i32 = (0..h).flat_map(theirs).map(|cell| i32::from(*cell)).sum();
                let offset = sum - their_sum;
                let mut cost = 0i32;
                for row in 0..h {
                    let ours = &self.samples[(y + row) * self.width + x..][..w];
                    cost += ours
                        .iter()
                        .zip(theirs(row))
                        .map(|(a, b)| ((i32::from(*a) - i32::from(*b)) * count - offset).abs())
                        .sum::<i32>();
                    if cost >= best {
                        break;
                    }
                }
                best = best.min(cost);
            }
        }
        best
    }
}

/// A cut leaves at least this many hundredths of the picture's own detail
/// unpredicted.
const CUT_SHARE: u64 = 75;

/// A cut changes the reduced picture by at least this much a sample.
const CUT_FLOOR: u64 = 2;

/// The QP to start from: `bitrate` over the luma samples in a second at
/// `rate`, frames per second as a fraction.
fn initial_qp(bitrate: u32, width: u32, height: u32, rate: (u64, u64)) -> i32 {
    if bitrate == 0 || width == 0 || height == 0 {
        return 26;
    }
    let pixels = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(rate.0);
    if pixels == 0 {
        return 26;
    }
    let bpp_milli = u64::from(bitrate)
        .saturating_mul(1000)
        .saturating_mul(rate.1)
        / pixels;
    if bpp_milli == 0 {
        return 40;
    }
    (28 + 6 * log2_ratio(200, bpp_milli)).clamp(10, 42)
}

fn log2_ratio(numer: u64, denom: u64) -> i32 {
    if numer == 0 || denom == 0 {
        return 0;
    }
    let mut n = numer;
    let mut d = denom;
    let mut shift = 0i32;
    while n < d && shift > -8 {
        n = n.saturating_mul(2);
        shift -= 1;
    }
    while n >= d.saturating_mul(2) && shift < 8 {
        d = d.saturating_mul(2);
        shift += 1;
    }
    shift
}

fn next_qp(qp: i32, spent: u64, budget: u64) -> i32 {
    if budget == 0 {
        return qp.clamp(10, 42);
    }
    let ratio = spent.saturating_mul(100) / budget;
    let stepped = if ratio > 150 {
        qp + 4
    } else if ratio > 120 {
        qp + 2
    } else if ratio > 105 {
        qp + 1
    } else if ratio < 50 {
        qp - 4
    } else if ratio < 80 {
        qp - 2
    } else if ratio < 95 {
        qp - 1
    } else {
        qp
    };
    stepped.clamp(10, 42)
}

/// One row of Table A-1. `max_br` is in units of 1250 bit/s, the High
/// profile's factor.
struct LevelLimit {
    idc: u8,
    max_mbps: u64,
    max_fs: u32,
    max_dpb_mbs: u32,
    max_br: u64,
}

const fn limit(idc: u8, max_mbps: u64, max_fs: u32, max_dpb_mbs: u32, max_br: u64) -> LevelLimit {
    LevelLimit {
        idc,
        max_mbps,
        max_fs,
        max_dpb_mbs,
        max_br,
    }
}

/// Table A-1, without level 1b: the High profile names it with `level_idc`
/// 9, and level 1.1 holds everything it does.
const LEVEL_LIMITS: [LevelLimit; 19] = [
    limit(10, 1_485, 99, 396, 64),
    limit(11, 3_000, 396, 900, 192),
    limit(12, 6_000, 396, 2_376, 384),
    limit(13, 11_880, 396, 2_376, 768),
    limit(20, 11_880, 396, 2_376, 2_000),
    limit(21, 19_800, 792, 4_752, 4_000),
    limit(22, 20_250, 1_620, 8_100, 4_000),
    limit(30, 40_500, 1_620, 8_100, 10_000),
    limit(31, 108_000, 3_600, 18_000, 14_000),
    limit(32, 216_000, 5_120, 20_480, 20_000),
    limit(40, 245_760, 8_192, 32_768, 20_000),
    limit(41, 245_760, 8_192, 32_768, 50_000),
    limit(42, 522_240, 8_704, 34_816, 50_000),
    limit(50, 589_824, 22_080, 110_400, 135_000),
    limit(51, 983_040, 36_864, 184_320, 240_000),
    limit(52, 2_073_600, 36_864, 184_320, 240_000),
    limit(60, 4_177_920, 139_264, 696_320, 240_000),
    limit(61, 8_355_840, 139_264, 696_320, 480_000),
    limit(62, 16_711_680, 139_264, 696_320, 800_000),
];

/// The lowest `level_idc` of Table A-1 that holds the picture size, the
/// macroblock rate at `rate` frames per second (a fraction), the decoded
/// picture buffer the VUI asks for, and `bitrate` when it is not zero.
/// Level 6.2 when none does.
fn level_for(mb_w: u32, mb_h: u32, rate: (u64, u64), bitrate: u32) -> u8 {
    let frame = u64::from(mb_w) * u64::from(mb_h);
    let fits = |level: &&LevelLimit| {
        let widest = u64::from(level.max_fs) * 8;
        frame <= u64::from(level.max_fs)
            && u64::from(mb_w) * u64::from(mb_w) <= widest
            && u64::from(mb_h) * u64::from(mb_h) <= widest
            && frame * u64::from(DPB_FRAMES) <= u64::from(level.max_dpb_mbs)
            && frame.saturating_mul(rate.0) <= level.max_mbps.saturating_mul(rate.1)
            && u64::from(bitrate) <= level.max_br * 1250
    };
    LEVEL_LIMITS.iter().find(fits).map_or(62, |level| level.idc)
}

fn sequence(mb_w: u32, mb_h: u32, width: u32, height: u32, level: u8, signal: Signal) -> Vec<u8> {
    let mut bits = Writer::new();
    bits.u(8, 100);
    bits.u(8, 0);
    bits.u(8, u32::from(level));
    bits.ue(0);
    bits.ue(1);
    bits.ue(0);
    bits.ue(0);
    bits.bit(false);
    bits.bit(false);
    bits.ue(0);
    bits.ue(0);
    bits.ue(0);
    bits.ue(DPB_FRAMES);
    bits.bit(false);
    bits.ue(mb_w.saturating_sub(1));
    bits.ue(mb_h.saturating_sub(1));
    bits.bit(true);
    bits.bit(true);
    let coded_w = mb_w.saturating_mul(16);
    let coded_h = mb_h.saturating_mul(16);
    let crop_r = coded_w.saturating_sub(width) / 2;
    let crop_b = coded_h.saturating_sub(height) / 2;
    if crop_r == 0 && crop_b == 0 {
        bits.bit(false);
    } else {
        bits.bit(true);
        bits.ue(0);
        bits.ue(crop_r);
        bits.ue(0);
        bits.ue(crop_b);
    }
    bits.bit(true);
    write_vui(&mut bits, signal);
    bits.trailing();
    bits.bytes
}

/// The VUI: the video signal type when the caller named a range or a
/// colour, then the bitstream restrictions. No aspect ratio, overscan,
/// chroma location, timing or HRD.
fn write_vui(bits: &mut Writer, signal: Signal) {
    // aspect_ratio_info_present_flag, overscan_info_present_flag.
    bits.bit(false);
    bits.bit(false);
    bits.bit(signal.present());
    if signal.present() {
        // video_format 5 is "unspecified".
        bits.u(3, 5);
        bits.bit(signal.full_range.unwrap_or(false));
        bits.bit(signal.described());
        if signal.described() {
            bits.u(8, u32::from(signal.primaries));
            bits.u(8, u32::from(signal.transfer));
            bits.u(8, u32::from(signal.matrix));
        }
    }
    // chroma_loc_info_present_flag, timing_info_present_flag.
    bits.bit(false);
    bits.bit(false);
    // nal_hrd_parameters_present_flag, vcl_hrd_parameters_present_flag,
    // pic_struct_present_flag.
    bits.bit(false);
    bits.bit(false);
    bits.bit(false);
    bits.bit(true);
    bits.bit(true);
    bits.ue(0);
    bits.ue(0);
    bits.ue(16);
    bits.ue(16);
    bits.ue(1);
    bits.ue(DPB_FRAMES);
}

fn picture() -> Vec<u8> {
    let mut bits = Writer::new();
    bits.ue(0);
    bits.ue(0);
    bits.bit(true);
    bits.bit(false);
    bits.ue(0);
    bits.ue(0);
    bits.ue(0);
    bits.bit(false);
    bits.u(2, 0);
    bits.se(0);
    bits.se(0);
    bits.se(0);
    bits.bit(true);
    bits.bit(false);
    bits.bit(false);
    bits.bit(true);
    bits.bit(false);
    bits.se(0);
    bits.trailing();
    bits.bytes
}

struct Source<'a> {
    y: &'a [u8],
    u: &'a [u8],
    v: &'a [u8],
    width: u32,
    height: u32,
}

struct Residual {
    /// Sixteen luma blocks in macroblock scan order, each in zigzag order.
    luma: [[i32; 16]; 16],
    cb: [i32; 4],
    cr: [i32; 4],
    /// Four chroma AC blocks in raster order, 15 non-DC zigzag coefficients each.
    cb_ac: [[i32; 15]; 4],
    cr_ac: [[i32; 15]; 4],
}

struct Nnz<'a> {
    luma: &'a mut [u8],
    cb: &'a mut [u8],
    cr: &'a mut [u8],
}

struct Flags<'a> {
    cb: &'a [bool],
    cr: &'a [bool],
    luma_cbp: &'a [u8],
    chroma_cbp: &'a [u8],
}

/// P slice, cabac_init_idc 0. Every macroblock is skipped, so the decoder copies
/// the previous reference. FFmpeg's skip context is 11 when both neighbours are
/// skipped or absent, which is this whole picture.
/// One `mb_skip_run_type` 1 bin, then an end-of-slice bin per macroblock.
/// The run infers every skip flag, so a second skip bin is not written.
#[cfg(test)]
pub(crate) fn rle_skip_payload(qp: i32, init: usize, count: u32) -> Vec<u8> {
    let mut bits = Writer::new();
    {
        let mut cab = CabacEnc::start(&mut bits, qp, init);
        cab.decision(1040, 1);
        for addr in 0..count {
            cab.terminate(addr + 1 == count);
        }
    }
    bits.pad_byte();
    bits.bytes
}

fn p_skip_slice(mb_w: u32, mb_h: u32, frame_num: u32, poc: u32, qp: i32) -> Vec<u8> {
    let mut bits = Writer::new();
    bits.ue(0);
    bits.ue(0);
    bits.ue(0);
    bits.u(4, frame_num & 15);
    bits.u(4, poc & 15);
    bits.bit(false);
    bits.bit(false);
    bits.bit(false);
    bits.ue(0);
    bits.se(qp - 26);
    bits.ue(0);
    bits.se(0);
    bits.se(0);
    bits.ones_to_byte();
    {
        let mut cab = CabacEnc::start(&mut bits, qp, 1);
        let total = mb_w.saturating_mul(mb_h);
        for addr in 0..total {
            cab.decision(11, 1);
            cab.terminate(addr + 1 == total);
        }
    }
    bits.pad_byte();
    bits.bytes
}

/// P slice of 16×16 blocks. A macroblock is skipped when the derived skip vector
/// already matches the source. Otherwise a diamond search picks an integer
/// vector and the slice codes that difference from the predicted vector.
/// FFmpeg reads the coded type as decision 14 = 0, 15 = 0, 16 = 0, then the
/// motion difference at contexts 40 and 47.
fn p_slice(
    mb_w: u32,
    mb_h: u32,
    frame_num: u32,
    poc: u32,
    src: &Source<'_>,
    reference: &Planes,
    qp: i32,
) -> Vec<u8> {
    let mut bits = Writer::new();
    bits.ue(0);
    bits.ue(0);
    bits.ue(0);
    bits.u(4, frame_num & 15);
    bits.u(4, poc & 15);
    bits.bit(false);
    bits.bit(false);
    bits.bit(false);
    bits.ue(0);
    bits.se(qp - 26);
    bits.ue(0);
    bits.se(0);
    bits.se(0);
    bits.ones_to_byte();
    {
        let mut cab = CabacEnc::start(&mut bits, qp, 1);
        write_p(&mut cab, mb_w, mb_h, src, reference, qp);
    }
    bits.pad_byte();
    bits.bytes
}

/// B slice, cabac_init_idc 0. The picture is not a reference. List 0 is the
/// previous reference and list 1 is the next one. Each macroblock is 16×16
/// on list 0, list 1, or both.
fn b_slice(
    grid: (u32, u32),
    frame_num: u32,
    poc: u32,
    src: &Source<'_>,
    past: &Planes,
    future: &Planes,
    qp: i32,
) -> Vec<u8> {
    let (mb_w, mb_h) = grid;
    let mut bits = Writer::new();
    bits.ue(0);
    bits.ue(1);
    bits.ue(0);
    bits.u(4, frame_num & 15);
    bits.u(4, poc & 15);
    bits.bit(true);
    bits.bit(false);
    bits.bit(false);
    bits.bit(false);
    bits.ue(0);
    bits.se(qp - 26);
    bits.ue(0);
    bits.se(0);
    bits.se(0);
    bits.ones_to_byte();
    {
        let mut cab = CabacEnc::start(&mut bits, qp, 1);
        write_b(&mut cab, mb_w, mb_h, src, past, future, qp);
    }
    bits.pad_byte();
    bits.bytes
}

fn write_b(
    cab: &mut CabacEnc<'_>,
    mb_w: u32,
    mb_h: u32,
    src: &Source<'_>,
    past: &Planes,
    future: &Planes,
    qp: i32,
) {
    let count = mb_w as usize * mb_h as usize;
    let skipped = vec![false; count];
    let mut used8 = vec![false; count];
    let mut cb_dc = vec![false; count];
    let mut cr_dc = vec![false; count];
    let mut luma_cbp = vec![0u8; count];
    let mut chroma_cbp = vec![0u8; count];
    let mut luma_nnz = vec![0u8; count * 16];
    let mut cb_nnz = vec![0u8; count * 4];
    let mut cr_nnz = vec![0u8; count * 4];
    let mut list0 = vec![None; count * 16];
    let mut list1 = vec![None; count * 16];
    let mut diff0 = vec![[0i16; 2]; count * 16];
    let mut diff1 = vec![[0i16; 2]; count * 16];
    let total = mb_w.saturating_mul(mb_h);
    for addr in 0..total {
        let mx = addr % mb_w;
        let my = addr / mb_w;
        let index = addr as usize;
        let none = [None; 16];
        let pred0 = predict_listed(&list0, &none, mb_w, (mx, my), (0, 0, 16, 16));
        let pred1 = predict_listed(&list1, &none, mb_w, (mx, my), (0, 0, 16, 16));
        let area = Area {
            x: mx * 16,
            y: my * 16,
            w: 16,
            h: 16,
        };
        let (mv0, cost0) = search_area(src, past, area, pred0);
        let (mv1, cost1) = search_area(src, future, area, pred1);
        let cost_bi = sad_bi(src, past, future, area, mv0, mv1);
        let (kind, use0, use1) = if cost_bi <= cost0 && cost_bi <= cost1 {
            (3u8, Some(mv0), Some(mv1))
        } else if cost1 < cost0 {
            (2, None, Some(mv1))
        } else {
            (1, Some(mv0), None)
        };
        let blocks0 = [use0.unwrap_or([0, 0]); 16];
        let blocks1 = [use1.unwrap_or([0, 0]); 16];
        let size = (src.width, src.height);
        let (pred, residual) = if kind == 3 {
            let pred = predict_bi(past, future, size, (mx, my), &blocks0, &blocks1);
            let residual = bi_residual(src, past, future, &pred, (mx, my), &blocks0, &blocks1, qp);
            (pred, residual)
        } else if kind == 2 {
            let pred = predict_luma(future, size, (mx, my), &blocks1);
            (pred, uni_residual(src, future, &pred, mx, my, &blocks1, qp))
        } else {
            let pred = predict_luma(past, size, (mx, my), &blocks0);
            (pred, uni_residual(src, past, &pred, mx, my, &blocks0, qp))
        };
        let picked = pick_luma(&pred, src.y, size, (mx, my), &residual.luma, qp);
        let luma = picked.cbp;
        let chroma = chroma_pattern(&residual);
        cab.decision(24 + skip_context(&skipped, mb_w, mx, my), 0);
        let ctx = usize::from(mx > 0) + usize::from(my > 0);
        write_b16(cab, kind, ctx);
        if let Some(mv) = use0 {
            let dx = i32::from(mv[0]) - i32::from(pred0[0]);
            let dy = i32::from(mv[1]) - i32::from(pred0[1]);
            write_mvd(cab, dx, mvd_at(&diff0, mb_w, mx, my, 0), 40);
            write_mvd(cab, dy, mvd_at(&diff0, mb_w, mx, my, 1), 47);
            let written = [clip_mv(dx), clip_mv(dy)];
            fill_option(&mut list0, mb_w, mx, my, Some(mv));
            fill_mvd(&mut diff0, mb_w, mx, my, written);
        }
        if let Some(mv) = use1 {
            let dx = i32::from(mv[0]) - i32::from(pred1[0]);
            let dy = i32::from(mv[1]) - i32::from(pred1[1]);
            write_mvd(cab, dx, mvd_at(&diff1, mb_w, mx, my, 0), 40);
            write_mvd(cab, dy, mvd_at(&diff1, mb_w, mx, my, 1), 47);
            let written = [clip_mv(dx), clip_mv(dy)];
            fill_option(&mut list1, mb_w, mx, my, Some(mv));
            fill_mvd(&mut diff1, mb_w, mx, my, written);
        }
        write_luma_cbp(cab, luma, &luma_cbp, mb_w, mx, my);
        write_chroma_cbp(cab, chroma, &chroma_cbp, mb_w, mx, my);
        if luma != 0 {
            cab.decision(
                399 + transform_ctx(&used8, mb_w, mx, my),
                u8::from(picked.use8),
            );
            if picked.use8 {
                used8[index] = true;
            }
        }
        if luma != 0 || chroma != 0 {
            cab.decision(60, 0);
        }
        if picked.use8 {
            write_luma8(cab, &picked.blocks8, luma, &mut luma_nnz, (mb_w, mx, my));
        } else {
            write_luma4(cab, &residual.luma, luma, &mut luma_nnz, (mb_w, mx, my, 0));
        }
        if chroma != 0 {
            write_dc4(cab, &residual.cb, dc_inc(mx, my, &cb_dc, mb_w, 0));
            write_dc4(cab, &residual.cr, dc_inc(mx, my, &cr_dc, mb_w, 0));
        }
        if chroma == 2 {
            write_chroma_ac(cab, &residual.cb_ac, &mut cb_nnz, (mb_w, mx, my, 0));
            write_chroma_ac(cab, &residual.cr_ac, &mut cr_nnz, (mb_w, mx, my, 0));
        }
        luma_cbp[index] = luma;
        chroma_cbp[index] = chroma;
        cb_dc[index] = residual.cb.iter().any(|level| *level != 0);
        cr_dc[index] = residual.cr.iter().any(|level| *level != 0);
        cab.terminate(addr + 1 == total);
    }
}

fn write_b16(cab: &mut CabacEnc<'_>, kind: u8, ctx: usize) {
    cab.decision(27 + ctx, 1);
    if kind == 3 {
        cab.decision(30, 1);
        cab.decision(31, 0);
        cab.decision(32, 0);
        cab.decision(32, 0);
        cab.decision(32, 0);
        return;
    }
    cab.decision(30, 0);
    cab.decision(32, u8::from(kind == 2));
}

fn fill_option(grid: &mut [Option<[i16; 2]>], mb_w: u32, mx: u32, my: u32, mv: Option<[i16; 2]>) {
    for slot in 0..16u32 {
        let index = ((my * mb_w + mx) * 16 + slot) as usize;
        if let Some(cell) = grid.get_mut(index) {
            *cell = mv;
        }
    }
}

fn fill_mvd(grid: &mut [[i16; 2]], mb_w: u32, mx: u32, my: u32, mv: [i16; 2]) {
    for slot in 0..16u32 {
        let index = ((my * mb_w + mx) * 16 + slot) as usize;
        if let Some(cell) = grid.get_mut(index) {
            *cell = mv;
        }
    }
}

fn mvd_at(grid: &[[i16; 2]], mb_w: u32, mx: u32, my: u32, component: usize) -> i32 {
    let left = if mx > 0 {
        grid.get(((my * mb_w + mx - 1) * 16 + 3) as usize)
            .map(|mv| i32::from(mv[component]).abs())
    } else {
        None
    };
    let above = if my > 0 {
        grid.get((((my - 1) * mb_w + mx) * 16 + 12) as usize)
            .map(|mv| i32::from(mv[component]).abs())
    } else {
        None
    };
    left.unwrap_or(0) + above.unwrap_or(0)
}

fn predict_listed(
    grid: &[Option<[i16; 2]>],
    here: &[Option<Option<[i16; 2]>>; 16],
    mb_w: u32,
    at: (u32, u32),
    piece: (u32, u32, u32, u32),
) -> [i16; 2] {
    let (x, y, w, h) = piece;
    let bx = (x / 4) as i32;
    let by = (y / 4) as i32;
    let a = listed_at(grid, here, mb_w, at, (bx - 1, by));
    let mut b = listed_at(grid, here, mb_w, at, (bx, by - 1));
    let above_right = listed_at(grid, here, mb_w, at, (bx + (w / 4) as i32, by - 1));
    let mut c = if above_right.0 {
        above_right
    } else {
        listed_at(grid, here, mb_w, at, (bx - 1, by - 1))
    };
    if w == 16 && h == 8 && by == 0 && b.2 == 0 {
        return b.1;
    }
    if w == 16 && h == 8 && by == 2 && a.2 == 0 {
        return a.1;
    }
    if w == 8 && h == 16 && bx == 0 && a.2 == 0 {
        return a.1;
    }
    if w == 8 && h == 16 && bx == 2 && c.2 == 0 {
        return c.1;
    }
    if !b.0 && !c.0 && a.0 {
        b = a;
        c = a;
    }
    let same = [a, b, c]
        .into_iter()
        .filter(|neighbor| neighbor.2 == 0)
        .count();
    if same == 1 {
        return [a, b, c]
            .into_iter()
            .find(|neighbor| neighbor.2 == 0)
            .map_or([0, 0], |neighbor| neighbor.1);
    }
    [
        median(a.1[0], b.1[0], c.1[0]),
        median(a.1[1], b.1[1], c.1[1]),
    ]
}

fn listed_at(
    grid: &[Option<[i16; 2]>],
    here: &[Option<Option<[i16; 2]>>; 16],
    mb_w: u32,
    at: (u32, u32),
    cell: (i32, i32),
) -> (bool, [i16; 2], i8) {
    let (cur_mx, cur_my) = at;
    let (mut bx, mut by) = cell;
    let mut mx = cur_mx as i32;
    let mut my = cur_my as i32;
    if bx < 0 {
        mx -= 1;
        bx += 4;
    } else if bx >= 4 {
        mx += 1;
        bx -= 4;
    }
    if by < 0 {
        my -= 1;
        by += 4;
    } else if by >= 4 {
        my += 1;
        by -= 4;
    }
    if mx < 0 || my < 0 || mx as u32 >= mb_w || !(0..4).contains(&bx) || !(0..4).contains(&by) {
        return (false, [0, 0], -1);
    }
    let slot = (by * 4 + bx) as usize;
    if mx as u32 == cur_mx && my as u32 == cur_my {
        return match here[slot] {
            None => (false, [0, 0], -1),
            Some(None) => (true, [0, 0], -1),
            Some(Some(mv)) => (true, mv, 0),
        };
    }
    let earlier = my < cur_my as i32 || (my == cur_my as i32 && mx < cur_mx as i32);
    if !earlier {
        return (false, [0, 0], -1);
    }
    let index = ((my as u32 * mb_w + mx as u32) * 16 + slot as u32) as usize;
    match grid.get(index) {
        Some(Some(mv)) => (true, *mv, 0),
        Some(None) => (true, [0, 0], -1),
        None => (false, [0, 0], -1),
    }
}

fn sad_bi(
    src: &Source<'_>,
    past: &Planes,
    future: &Planes,
    area: Area,
    mv0: [i16; 2],
    mv1: [i16; 2],
) -> i32 {
    let mut a = [0u8; MAX_BLOCK * MAX_BLOCK];
    let mut b = [0u8; MAX_BLOCK * MAX_BLOCK];
    if inside(src, area)
        && past.sub.block(bounds(area), mv0, &mut a).is_some()
        && future.sub.block(bounds(area), mv1, &mut b).is_some()
    {
        for (p, &q) in a.iter_mut().zip(&b) {
            *p = ((u16::from(*p) + u16::from(q) + 1) >> 1) as u8;
        }
        return sad_rows(src, area, &a);
    }
    let mut cost = 0i32;
    for row in 0..area.h {
        for col in 0..area.w {
            let sample = i32::from(at(src.y, src.width, src.height, area.x + col, area.y + row));
            let a = moved_pel(
                &past.y,
                src.width,
                src.height,
                area.x + col,
                area.y + row,
                mv0,
            );
            let b = moved_pel(
                &future.y,
                src.width,
                src.height,
                area.x + col,
                area.y + row,
                mv1,
            );
            cost += (sample - i32::from(crate::recon::avg(a, b))).abs();
        }
    }
    cost
}

#[allow(clippy::too_many_arguments)]
fn bi_residual(
    src: &Source<'_>,
    past: &Planes,
    future: &Planes,
    pred: &MbPred,
    at: (u32, u32),
    mv0: &[[i16; 2]; 16],
    mv1: &[[i16; 2]; 16],
    qp: i32,
) -> Residual {
    let (mx, my) = at;
    let luma = inter4(pred, src.y, (src.width, src.height), at, qp);
    let (cb, cb_ac) = chroma_bi(
        &past.u,
        &future.u,
        src.u,
        (src.width / 2, src.height / 2),
        (mx, my),
        (mv0, mv1),
        qp,
    );
    let (cr, cr_ac) = chroma_bi(
        &past.v,
        &future.v,
        src.v,
        (src.width / 2, src.height / 2),
        (mx, my),
        (mv0, mv1),
        qp,
    );
    Residual {
        luma,
        cb,
        cr,
        cb_ac,
        cr_ac,
    }
}

fn uni_residual(
    src: &Source<'_>,
    reference: &Planes,
    pred: &MbPred,
    mx: u32,
    my: u32,
    mv: &[[i16; 2]; 16],
    qp: i32,
) -> Residual {
    let luma = inter4(pred, src.y, (src.width, src.height), (mx, my), qp);
    let (cb, cb_ac) = chroma_inter(
        &reference.u,
        src.u,
        (src.width / 2, src.height / 2),
        (mx, my),
        mv,
        qp,
    );
    let (cr, cr_ac) = chroma_inter(
        &reference.v,
        src.v,
        (src.width / 2, src.height / 2),
        (mx, my),
        mv,
        qp,
    );
    Residual {
        luma,
        cb,
        cr,
        cb_ac,
        cr_ac,
    }
}

fn chroma_bi(
    past: &[u8],
    future: &[u8],
    src: &[u8],
    size: (u32, u32),
    at: (u32, u32),
    mv: (&[[i16; 2]; 16], &[[i16; 2]; 16]),
    luma_qp: i32,
) -> ([i32; 4], [[i32; 15]; 4]) {
    let (mv0, mv1) = mv;
    let (width, height) = size;
    let (mx, my) = at;
    let a = moved_chroma(past, width, height, mx, my, mv0);
    let b = moved_chroma(future, width, height, mx, my, mv1);
    let mut pred = [0u8; 64];
    for sample in 0..64 {
        pred[sample] = crate::recon::avg(a[sample], b[sample]);
    }
    chroma_from_pred(&pred, src, width, height, mx, my, luma_qp)
}

fn write_p(
    cab: &mut CabacEnc<'_>,
    mb_w: u32,
    mb_h: u32,
    src: &Source<'_>,
    reference: &Planes,
    qp: i32,
) {
    let count = mb_w as usize * mb_h as usize;
    let mut skipped = vec![false; count];
    let mut used8 = vec![false; count];
    let mut cb_dc = vec![false; count];
    let mut cr_dc = vec![false; count];
    let mut luma_cbp = vec![0u8; count];
    let mut chroma_cbp = vec![0u8; count];
    let mut luma_nnz = vec![0u8; count * 16];
    let mut cb_nnz = vec![0u8; count * 4];
    let mut cr_nnz = vec![0u8; count * 4];
    let mut motion = vec![[0i16; 2]; count * 16];
    let mut diffs = vec![[0i16; 2]; count * 16];
    let total = mb_w.saturating_mul(mb_h);
    for addr in 0..total {
        let mx = addr % mb_w;
        let my = addr / mb_w;
        let index = addr as usize;
        let none = [None; 16];
        let predicted = predict_part(&motion, &none, mb_w, (mx, my), (0, 0, 16, 16));
        let skipped_mv = derived_skip(&motion, mb_w, mx, my, predicted);
        if inter_empty(src, reference, mx, my, skipped_mv, qp) {
            let ctx = skip_context(&skipped, mb_w, mx, my);
            cab.decision(11 + ctx, 1);
            skipped[index] = true;
            fill_blocks(&mut motion, mb_w, mx, my, (0, 0, 16, 16), skipped_mv);
            cab.terminate(addr + 1 == total);
            continue;
        }
        let (kind, blocks) = choose_partition(src, reference, &motion, mb_w, mx, my);
        let pred = predict_luma(reference, (src.width, src.height), (mx, my), &blocks);
        let luma_blocks = inter4(&pred, src.y, (src.width, src.height), (mx, my), qp);
        let (cb_levels, cb_ac) = chroma_inter(
            &reference.u,
            src.u,
            (src.width / 2, src.height / 2),
            (mx, my),
            &blocks,
            qp,
        );
        let (cr_levels, cr_ac) = chroma_inter(
            &reference.v,
            src.v,
            (src.width / 2, src.height / 2),
            (mx, my),
            &blocks,
            qp,
        );
        let residual = Residual {
            luma: luma_blocks,
            cb: cb_levels,
            cr: cr_levels,
            cb_ac,
            cr_ac,
        };
        let picked = pick_luma(
            &pred,
            src.y,
            (src.width, src.height),
            (mx, my),
            &residual.luma,
            qp,
        );
        let luma = picked.cbp;
        let chroma = chroma_pattern(&residual);
        let ctx = skip_context(&skipped, mb_w, mx, my);
        cab.decision(11 + ctx, 0);
        write_p_type(cab, kind);
        let mut here = [None; 16];
        let mut here_diff = [None; 16];
        for (x, y, w, h) in pieces(kind) {
            if w == 0 || h == 0 {
                continue;
            }
            let pred = predict_part(&motion, &here, mb_w, (mx, my), (x, y, w, h));
            let mv = blocks[(y / 4 * 4 + x / 4) as usize];
            let dx = i32::from(mv[0]) - i32::from(pred[0]);
            let dy = i32::from(mv[1]) - i32::from(pred[1]);
            let bx = (x / 4) as i32;
            let by = (y / 4) as i32;
            write_mvd(
                cab,
                dx,
                mvd_sum(&diffs, &here_diff, mb_w, (mx, my), (bx, by), 0),
                40,
            );
            write_mvd(
                cab,
                dy,
                mvd_sum(&diffs, &here_diff, mb_w, (mx, my), (bx, by), 1),
                47,
            );
            let written = [clip_mv(dx), clip_mv(dy)];
            fill_local(&mut here, (x, y, w, h), mv);
            fill_local(&mut here_diff, (x, y, w, h), written);
        }
        for slot in 0..16 {
            let base = index * 16 + slot;
            motion[base] = here[slot].unwrap_or([0, 0]);
            diffs[base] = here_diff[slot].unwrap_or([0, 0]);
        }
        write_luma_cbp(cab, luma, &luma_cbp, mb_w, mx, my);
        write_chroma_cbp(cab, chroma, &chroma_cbp, mb_w, mx, my);
        if luma != 0 {
            cab.decision(
                399 + transform_ctx(&used8, mb_w, mx, my),
                u8::from(picked.use8),
            );
            if picked.use8 {
                used8[index] = true;
            }
        }
        if luma != 0 || chroma != 0 {
            cab.decision(60, 0);
        }
        if picked.use8 {
            write_luma8(cab, &picked.blocks8, luma, &mut luma_nnz, (mb_w, mx, my));
        } else {
            write_luma4(cab, &residual.luma, luma, &mut luma_nnz, (mb_w, mx, my, 0));
        }
        if chroma != 0 {
            write_dc4(cab, &residual.cb, dc_inc(mx, my, &cb_dc, mb_w, 0));
            write_dc4(cab, &residual.cr, dc_inc(mx, my, &cr_dc, mb_w, 0));
        }
        if chroma == 2 {
            write_chroma_ac(cab, &residual.cb_ac, &mut cb_nnz, (mb_w, mx, my, 0));
            write_chroma_ac(cab, &residual.cr_ac, &mut cr_nnz, (mb_w, mx, my, 0));
        }
        luma_cbp[index] = luma;
        chroma_cbp[index] = chroma;
        cb_dc[index] = residual.cb.iter().any(|level| *level != 0);
        cr_dc[index] = residual.cr.iter().any(|level| *level != 0);
        cab.terminate(addr + 1 == total);
    }
}

const SEARCH: i32 = 16;

fn inter_empty(
    src: &Source<'_>,
    reference: &Planes,
    mx: u32,
    my: u32,
    mv: [i16; 2],
    qp: i32,
) -> bool {
    let blocks = [mv; 16];
    let pred = predict_luma(reference, (src.width, src.height), (mx, my), &blocks);
    let luma = inter4(&pred, src.y, (src.width, src.height), (mx, my), qp);
    let (cb, cb_ac) = chroma_inter(
        &reference.u,
        src.u,
        (src.width / 2, src.height / 2),
        (mx, my),
        &blocks,
        qp,
    );
    let (cr, cr_ac) = chroma_inter(
        &reference.v,
        src.v,
        (src.width / 2, src.height / 2),
        (mx, my),
        &blocks,
        qp,
    );
    luma_pattern(&luma) == 0
        && chroma_pattern(&Residual {
            luma,
            cb,
            cr,
            cb_ac,
            cr_ac,
        }) == 0
}

/// Clause 8.4.1.3. `piece` is x, y, width, height inside the macroblock.
/// A 16×8 or 8×16 partition uses the neighbour the specification names for it.
fn predict_part(
    grid: &[[i16; 2]],
    here: &[Option<[i16; 2]>; 16],
    mb_w: u32,
    at: (u32, u32),
    piece: (u32, u32, u32, u32),
) -> [i16; 2] {
    let (x, y, w, h) = piece;
    let bx = (x / 4) as i32;
    let by = (y / 4) as i32;
    let a = block_mv(grid, here, mb_w, at, (bx - 1, by));
    let mut b = block_mv(grid, here, mb_w, at, (bx, by - 1));
    let above_right = block_mv(grid, here, mb_w, at, (bx + (w / 4) as i32, by - 1));
    let mut c = if above_right.0 {
        above_right
    } else {
        block_mv(grid, here, mb_w, at, (bx - 1, by - 1))
    };
    if w == 16 && h == 8 && by == 0 && b.0 {
        return b.1;
    }
    if w == 16 && h == 8 && by == 2 && a.0 {
        return a.1;
    }
    if w == 8 && h == 16 && bx == 0 && a.0 {
        return a.1;
    }
    if w == 8 && h == 16 && bx == 2 && c.0 {
        return c.1;
    }
    if !b.0 && !c.0 && a.0 {
        b = a;
        c = a;
    }
    let same = [a, b, c].into_iter().filter(|neighbor| neighbor.0).count();
    if same == 1 {
        return [a, b, c]
            .into_iter()
            .find(|neighbor| neighbor.0)
            .map_or([0, 0], |neighbor| neighbor.1);
    }
    [
        median(a.1[0], b.1[0], c.1[0]),
        median(a.1[1], b.1[1], c.1[1]),
    ]
}

/// Clause 8.4.1.1. A skip copies zero when either touching neighbour is missing or still.
fn derived_skip(grid: &[[i16; 2]], mb_w: u32, mx: u32, my: u32, predicted: [i16; 2]) -> [i16; 2] {
    let none = [None; 16];
    let left = block_mv(grid, &none, mb_w, (mx, my), (-1, 0));
    let above = block_mv(grid, &none, mb_w, (mx, my), (0, -1));
    let still = |neighbor: (bool, [i16; 2])| neighbor.0 && neighbor.1 == [0, 0];
    if !left.0 || !above.0 || still(left) || still(above) {
        [0, 0]
    } else {
        predicted
    }
}

fn block_mv(
    grid: &[[i16; 2]],
    here: &[Option<[i16; 2]>; 16],
    mb_w: u32,
    at: (u32, u32),
    cell: (i32, i32),
) -> (bool, [i16; 2]) {
    let (cur_mx, cur_my) = at;
    let (mut bx, mut by) = cell;
    let mut mx = cur_mx as i32;
    let mut my = cur_my as i32;
    if bx < 0 {
        mx -= 1;
        bx += 4;
    } else if bx >= 4 {
        mx += 1;
        bx -= 4;
    }
    if by < 0 {
        my -= 1;
        by += 4;
    } else if by >= 4 {
        my += 1;
        by -= 4;
    }
    if mx < 0 || my < 0 || mx as u32 >= mb_w || !(0..4).contains(&bx) || !(0..4).contains(&by) {
        return (false, [0, 0]);
    }
    let slot = (by * 4 + bx) as usize;
    if mx as u32 == cur_mx && my as u32 == cur_my {
        return match here[slot] {
            Some(mv) => (true, mv),
            None => (false, [0, 0]),
        };
    }
    let earlier = my < cur_my as i32 || (my == cur_my as i32 && mx < cur_mx as i32);
    if !earlier {
        return (false, [0, 0]);
    }
    let index = ((my as u32 * mb_w + mx as u32) * 16 + slot as u32) as usize;
    grid.get(index)
        .map(|mv| (true, *mv))
        .unwrap_or((false, [0, 0]))
}

fn median(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.max(c)).min(b.max(c))
}

#[derive(Clone, Copy)]
struct Area {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

/// Integer diamond of radius 1, for up to 16 steps, then half-pel and quarter-pel.
/// The vector found and its SAD. A step never goes back to where it came
/// from: that position already cost more than the one it left for.
fn search_area(
    src: &Source<'_>,
    reference: &Planes,
    area: Area,
    predicted: [i16; 2],
) -> ([i16; 2], i32) {
    let mut bx = (i32::from(predicted[0]) >> 2).clamp(-SEARCH, SEARCH);
    let mut by = (i32::from(predicted[1]) >> 2).clamp(-SEARCH, SEARCH);
    let mut best = sad_qpel(src, reference, area, bx * 4, by * 4);
    let zero = sad_qpel(src, reference, area, 0, 0);
    if zero < best {
        best = zero;
        bx = 0;
        by = 0;
    }
    let mut came = (0, 0);
    for _ in 0..SEARCH {
        let mut step = None;
        for (dx, dy) in [(0, -1), (0, 1), (-1, 0), (1, 0)] {
            let x = bx + dx;
            let y = by + dy;
            if (dx, dy) == came || x.abs() > SEARCH || y.abs() > SEARCH {
                continue;
            }
            let cost = sad_qpel(src, reference, area, x * 4, y * 4);
            if cost < best {
                best = cost;
                step = Some((x, y));
            }
        }
        let Some((x, y)) = step else {
            break;
        };
        came = (bx - x, by - y);
        bx = x;
        by = y;
    }
    let (qx, qy, best) = refine_subpel(src, reference, area, (bx * 4, by * 4, best), (2, 2));
    let (qx, qy, best) = refine_subpel(src, reference, area, (qx, qy, best), (1, 2));
    (
        [
            i16::try_from(qx).unwrap_or(0),
            i16::try_from(qy).unwrap_or(0),
        ],
        best,
    )
}

/// Half-pel steps are 2 quarter-units. Quarter-pel steps are 1. Same four-point diamond.
fn refine_subpel(
    src: &Source<'_>,
    reference: &Planes,
    area: Area,
    origin: (i32, i32, i32),
    step_iters: (i32, i32),
) -> (i32, i32, i32) {
    let (mut qx, mut qy, mut best) = origin;
    let (step, iters) = step_iters;
    let mut came = (0, 0);
    for _ in 0..iters {
        let mut step_to = None;
        for (dx, dy) in [(0, -step), (0, step), (-step, 0), (step, 0)] {
            let x = qx + dx;
            let y = qy + dy;
            if (dx, dy) == came || x.abs() > SEARCH * 4 || y.abs() > SEARCH * 4 {
                continue;
            }
            let cost = sad_qpel(src, reference, area, x, y);
            if cost < best {
                best = cost;
                step_to = Some((x, y));
            }
        }
        let Some((x, y)) = step_to else {
            break;
        };
        came = (qx - x, qy - y);
        qx = x;
        qy = y;
    }
    (qx, qy, best)
}

fn sad_qpel(src: &Source<'_>, reference: &Planes, area: Area, qx: i32, qy: i32) -> i32 {
    let mv = [
        i16::try_from(qx).unwrap_or(0),
        i16::try_from(qy).unwrap_or(0),
    ];
    if inside(src, area)
        && let Some(cost) = reference
            .sub
            .sad(bounds(area), mv, src.y, src.width as usize)
    {
        return cost as i32;
    }
    let mut cost = 0i32;
    for row in 0..area.h {
        for col in 0..area.w {
            let sample = i32::from(at(src.y, src.width, src.height, area.x + col, area.y + row));
            let predicted = i32::from(moved_pel(
                &reference.y,
                src.width,
                src.height,
                area.x + col,
                area.y + row,
                mv,
            ));
            cost += (sample - predicted).abs();
        }
    }
    cost
}

/// The block lies inside the coded picture, so its source samples need no edge value.
fn inside(src: &Source<'_>, area: Area) -> bool {
    area.x + area.w <= src.width && area.y + area.h <= src.height
}

fn bounds(area: Area) -> (u32, u32, u32, u32) {
    (area.x, area.y, area.w, area.h)
}

/// Sum of absolute differences between the source block and `pred`, whose
/// rows are [`MAX_BLOCK`] apart. The block must be [`inside`] the picture.
fn sad_rows(src: &Source<'_>, area: Area, pred: &[u8; MAX_BLOCK * MAX_BLOCK]) -> i32 {
    let w = area.w as usize;
    let stride = src.width as usize;
    let mut cost = 0u32;
    for row in 0..area.h as usize {
        let start = (area.y as usize + row) * stride + area.x as usize;
        let source = &src.y[start..start + w];
        let predicted = &pred[row * MAX_BLOCK..row * MAX_BLOCK + w];
        cost += source
            .iter()
            .zip(predicted)
            .map(|(&s, &p)| u32::from(s.abs_diff(p)))
            .sum::<u32>();
    }
    cost as i32
}

fn choose_partition(
    src: &Source<'_>,
    reference: &Planes,
    grid: &[[i16; 2]],
    mb_w: u32,
    mx: u32,
    my: u32,
) -> (u8, [[i16; 2]; 16]) {
    let none = [None; 16];
    let whole = Area {
        x: mx * 16,
        y: my * 16,
        w: 16,
        h: 16,
    };
    let pred = predict_part(grid, &none, mb_w, (mx, my), (0, 0, 16, 16));
    let (mv, mut best_cost) = search_area(src, reference, whole, pred);
    let mut best_kind = 0u8;
    let mut best = [mv; 16];
    for kind in [1u8, 2, 3] {
        let mut here = [None; 16];
        let mut blocks = [[0i16; 2]; 16];
        let mut cost = 0i32;
        for (x, y, w, h) in pieces(kind) {
            if w == 0 || h == 0 {
                continue;
            }
            let pred = predict_part(grid, &here, mb_w, (mx, my), (x, y, w, h));
            let area = Area {
                x: mx * 16 + x,
                y: my * 16 + y,
                w,
                h,
            };
            let (mv, part_cost) = search_area(src, reference, area, pred);
            cost += part_cost;
            fill_local(&mut here, (x, y, w, h), mv);
            fill_array(&mut blocks, (x, y, w, h), mv);
        }
        if cost + 64 < best_cost {
            best_cost = cost;
            best_kind = kind;
            best = blocks;
        }
    }
    (best_kind, best)
}

fn pieces(kind: u8) -> [(u32, u32, u32, u32); 4] {
    match kind {
        1 => [(0, 0, 16, 8), (0, 8, 16, 8), (0, 0, 0, 0), (0, 0, 0, 0)],
        2 => [(0, 0, 8, 16), (8, 0, 8, 16), (0, 0, 0, 0), (0, 0, 0, 0)],
        3 => [(0, 0, 8, 8), (8, 0, 8, 8), (0, 8, 8, 8), (8, 8, 8, 8)],
        _ => [(0, 0, 16, 16), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)],
    }
}

fn write_p_type(cab: &mut CabacEnc<'_>, kind: u8) {
    cab.decision(14, 0);
    if kind == 0 {
        cab.decision(15, 0);
        cab.decision(16, 0);
        return;
    }
    if kind == 3 {
        cab.decision(15, 0);
        cab.decision(16, 1);
        for _ in 0..4 {
            cab.decision(21, 1);
        }
        return;
    }
    cab.decision(15, 1);
    cab.decision(17, u8::from(kind == 1));
}

fn fill_blocks(
    grid: &mut [[i16; 2]],
    mb_w: u32,
    mx: u32,
    my: u32,
    piece: (u32, u32, u32, u32),
    mv: [i16; 2],
) {
    let (x, y, w, h) = piece;
    for by in (y / 4)..((y + h) / 4) {
        for bx in (x / 4)..((x + w) / 4) {
            let index = ((my * mb_w + mx) * 16 + by * 4 + bx) as usize;
            if let Some(slot) = grid.get_mut(index) {
                *slot = mv;
            }
        }
    }
}

fn fill_local(here: &mut [Option<[i16; 2]>; 16], piece: (u32, u32, u32, u32), mv: [i16; 2]) {
    let (x, y, w, h) = piece;
    for by in (y / 4)..((y + h) / 4) {
        for bx in (x / 4)..((x + w) / 4) {
            here[(by * 4 + bx) as usize] = Some(mv);
        }
    }
}

fn fill_array(blocks: &mut [[i16; 2]; 16], piece: (u32, u32, u32, u32), mv: [i16; 2]) {
    let (x, y, w, h) = piece;
    for by in (y / 4)..((y + h) / 4) {
        for bx in (x / 4)..((x + w) / 4) {
            blocks[(by * 4 + bx) as usize] = mv;
        }
    }
}

fn mvd_sum(
    grid: &[[i16; 2]],
    here: &[Option<[i16; 2]>; 16],
    mb_w: u32,
    at: (u32, u32),
    cell: (i32, i32),
    component: usize,
) -> i32 {
    let (bx, by) = cell;
    let left = block_mv(grid, here, mb_w, at, (bx - 1, by));
    let above = block_mv(grid, here, mb_w, at, (bx, by - 1));
    i32::from(left.1[component]).abs() + i32::from(above.1[component]).abs()
}

fn write_mvd(cab: &mut CabacEnc<'_>, value: i32, sum: i32, base: usize) {
    let ctx = usize::from(sum > 2) + usize::from(sum > 32);
    if value == 0 {
        cab.decision(base + ctx, 0);
        return;
    }
    cab.decision(base + ctx, 1);
    let mag = value.saturating_abs();
    let mut coded = 1i32;
    let mut context = base + 3;
    while coded < mag && coded < 9 {
        cab.decision(context, 1);
        if coded < 4 {
            context += 1;
        }
        coded += 1;
    }
    if mag < 9 {
        cab.decision(context, 0);
    } else {
        let mut k = 3i32;
        let mut base_val = 9i32;
        while k <= 16 && mag >= base_val + (1 << k) {
            cab.bypass(1);
            base_val += 1 << k;
            k += 1;
        }
        cab.bypass(0);
        let rest = mag - base_val;
        for bit in (0..k).rev() {
            cab.bypass(u8::from(((rest >> bit) & 1) == 1));
        }
    }
    cab.bypass(u8::from(value < 0));
}

fn clip_mv(value: i32) -> i16 {
    match i16::try_from(value) {
        Ok(value) => value,
        Err(_) if value < 0 => i16::MIN,
        Err(_) => i16::MAX,
    }
}

fn skip_context(skipped: &[bool], mb_w: u32, mx: u32, my: u32) -> usize {
    let mut ctx = 0usize;
    if mx > 0 && skipped.get((my * mb_w + mx - 1) as usize) == Some(&false) {
        ctx += 1;
    }
    if my > 0 && skipped.get(((my - 1) * mb_w + mx) as usize) == Some(&false) {
        ctx += 1;
    }
    ctx
}

fn intra_slice(mb_w: u32, mb_h: u32, idr_pic_id: u32, src: &Source<'_>, qp: i32) -> Vec<u8> {
    let mut bits = Writer::new();
    bits.ue(0);
    bits.ue(2);
    bits.ue(0);
    bits.u(4, 0);
    bits.ue(idr_pic_id);
    bits.u(4, 0);
    bits.bit(false);
    bits.bit(false);
    bits.se(qp - 26);
    bits.ue(0);
    bits.se(0);
    bits.se(0);
    bits.ones_to_byte();
    {
        let mut cab = CabacEnc::start(&mut bits, qp, 0);
        write_picture(&mut cab, mb_w, mb_h, src, qp);
    }
    bits.pad_byte();
    bits.bytes
}

fn write_picture(cab: &mut CabacEnc<'_>, mb_w: u32, mb_h: u32, src: &Source<'_>, qp: i32) {
    let coded_w = mb_w.saturating_mul(16);
    let coded_h = mb_h.saturating_mul(16);
    let chroma_w = mb_w.saturating_mul(8);
    let count = mb_w as usize * mb_h as usize;
    let mut luma = vec![0u8; coded_w as usize * coded_h as usize];
    let mut cb = vec![0u8; chroma_w as usize * mb_h as usize * 8];
    let mut cr = vec![0u8; chroma_w as usize * mb_h as usize * 8];
    let mut cb_dc = vec![false; count];
    let mut cr_dc = vec![false; count];
    let mut luma_cbp = vec![0u8; count];
    let mut chroma_cbp = vec![0u8; count];
    let mut luma_nnz = vec![0u8; count * 16];
    let mut cb_nnz = vec![0u8; count * 4];
    let mut cr_nnz = vec![0u8; count * 4];
    let total = mb_w.saturating_mul(mb_h);
    for addr in 0..total {
        let mx = addr % mb_w;
        let my = addr / mb_w;
        let luma_blocks = intra4(
            &mut luma,
            coded_w,
            src.y,
            (src.width, src.height),
            (mx, my),
            qp,
        );
        let (cb_levels, cb_ac) = chroma_mb(
            &cb,
            chroma_w,
            src.u,
            (src.width / 2, src.height / 2),
            (mx, my),
            qp,
        );
        let (cr_levels, cr_ac) = chroma_mb(
            &cr,
            chroma_w,
            src.v,
            (src.width / 2, src.height / 2),
            (mx, my),
            qp,
        );
        let residual = Residual {
            luma: luma_blocks,
            cb: cb_levels,
            cr: cr_levels,
            cb_ac,
            cr_ac,
        };
        write_intra4(
            cab,
            mx,
            my,
            &residual,
            &Flags {
                cb: &cb_dc,
                cr: &cr_dc,
                luma_cbp: &luma_cbp,
                chroma_cbp: &chroma_cbp,
            },
            mb_w,
            &mut Nnz {
                luma: &mut luma_nnz,
                cb: &mut cb_nnz,
                cr: &mut cr_nnz,
            },
        );
        reconstruct_chroma(&mut cb, chroma_w, mx, my, &residual.cb, &residual.cb_ac, qp);
        reconstruct_chroma(&mut cr, chroma_w, mx, my, &residual.cr, &residual.cr_ac, qp);
        let index = addr as usize;
        luma_cbp[index] = luma_pattern(&residual.luma);
        chroma_cbp[index] = chroma_pattern(&residual);
        cb_dc[index] = residual.cb.iter().any(|level| *level != 0);
        cr_dc[index] = residual.cr.iter().any(|level| *level != 0);
        cab.terminate(addr + 1 == total);
    }
}

fn write_intra4(
    cab: &mut CabacEnc<'_>,
    mx: u32,
    my: u32,
    residual: &Residual,
    flags: &Flags<'_>,
    mb_w: u32,
    nnz: &mut Nnz<'_>,
) {
    let chroma = chroma_pattern(residual);
    let luma = luma_pattern(&residual.luma);
    cab.decision(3, 0);
    cab.decision(399, 0);
    for _ in 0..16 {
        cab.decision(68, 1);
    }
    cab.decision(64, 0);
    write_luma_cbp(cab, luma, flags.luma_cbp, mb_w, mx, my);
    write_chroma_cbp(cab, chroma, flags.chroma_cbp, mb_w, mx, my);
    if luma != 0 || chroma != 0 {
        cab.decision(60, 0);
    }
    write_luma4(cab, &residual.luma, luma, nnz.luma, (mb_w, mx, my, 1));
    if chroma != 0 {
        write_dc4(cab, &residual.cb, dc_inc(mx, my, flags.cb, mb_w, 1));
        write_dc4(cab, &residual.cr, dc_inc(mx, my, flags.cr, mb_w, 1));
    }
    if chroma == 2 {
        write_chroma_ac(cab, &residual.cb_ac, nnz.cb, (mb_w, mx, my, 1));
        write_chroma_ac(cab, &residual.cr_ac, nnz.cr, (mb_w, mx, my, 1));
    }
}

fn luma_pattern(blocks: &[[i32; 16]; 16]) -> u8 {
    let mut bits = 0u8;
    for (i, block) in blocks.iter().enumerate() {
        if block.iter().any(|level| *level != 0) {
            let group = (blk_y(i) / 2) * 2 + blk_x(i) / 2;
            bits |= 1 << group;
        }
    }
    bits
}

fn chroma_pattern(residual: &Residual) -> u8 {
    let ac = plane_ac(&residual.cb_ac) || plane_ac(&residual.cr_ac);
    let dc =
        residual.cb.iter().any(|level| *level != 0) || residual.cr.iter().any(|level| *level != 0);
    if ac { 2 } else { u8::from(dc) }
}

fn plane_ac(ac: &[[i32; 15]; 4]) -> bool {
    ac.iter().any(|block| block.iter().any(|level| *level != 0))
}

fn write_luma_cbp(cab: &mut CabacEnc<'_>, bits: u8, prev: &[u8], mb_w: u32, mx: u32, my: u32) {
    let mut current = 0u8;
    for bit in 0..4 {
        let (left_mask, above_mask) = match bit {
            0 => (0x02u8, 0x04u8),
            1 => (0x01, 0x08),
            2 => (0x08, 0x01),
            _ => (0x04, 0x02),
        };
        let left = if bit == 1 || bit == 3 {
            current & left_mask != 0
        } else {
            cbp_bit(prev, mb_w, mx as i32 - 1, my as i32, left_mask)
        };
        let above = if bit == 2 || bit == 3 {
            current & above_mask != 0
        } else {
            cbp_bit(prev, mb_w, mx as i32, my as i32 - 1, above_mask)
        };
        let ctx = usize::from(!left) + 2 * usize::from(!above);
        let on = bits & (1 << bit) != 0;
        cab.decision(73 + ctx, u8::from(on));
        if on {
            current |= 1 << bit;
        }
    }
}

fn cbp_bit(prev: &[u8], mb_w: u32, mx: i32, my: i32, mask: u8) -> bool {
    if mx < 0 || my < 0 {
        return true;
    }
    prev.get((my as u32 * mb_w + mx as u32) as usize)
        .is_some_and(|bits| bits & mask != 0)
}

fn write_chroma_cbp(cab: &mut CabacEnc<'_>, value: u8, prev: &[u8], mb_w: u32, mx: u32, my: u32) {
    let left = chroma_cbp_at(prev, mb_w, mx as i32 - 1, my as i32);
    let above = chroma_cbp_at(prev, mb_w, mx as i32, my as i32 - 1);
    let ctx = usize::from(left > 0) + 2 * usize::from(above > 0);
    if value == 0 {
        cab.decision(77 + ctx, 0);
        return;
    }
    cab.decision(77 + ctx, 1);
    let ctx = 4 + usize::from(left == 2) + 2 * usize::from(above == 2);
    cab.decision(77 + ctx, u8::from(value == 2));
}

fn chroma_cbp_at(prev: &[u8], mb_w: u32, mx: i32, my: i32) -> u8 {
    if mx < 0 || my < 0 {
        return 0;
    }
    prev.get((my as u32 * mb_w + mx as u32) as usize)
        .copied()
        .unwrap_or(0)
}

fn write_luma4(
    cab: &mut CabacEnc<'_>,
    blocks: &[[i32; 16]; 16],
    cbp: u8,
    nnz: &mut [u8],
    at: (u32, u32, u32, usize),
) {
    let (mb_w, mx, my, missing) = at;
    let stride = mb_w as usize * 4;
    for (i, block) in blocks.iter().enumerate() {
        let bx = blk_x(i);
        let by = blk_y(i);
        let group = (by / 2) * 2 + bx / 2;
        if cbp & (1 << group) == 0 {
            continue;
        }
        let inc = coded_nnz(nnz, mb_w, (mx, bx as i32 - 1, my, by as i32), 4, missing)
            + 2 * coded_nnz(nnz, mb_w, (mx, bx as i32, my, by as i32 - 1), 4, missing);
        let coded = block.iter().any(|level| *level != 0);
        cab.decision(93 + inc, u8::from(coded));
        if coded {
            write_residual(cab, 2, block, 16);
        }
        let count = block.iter().filter(|level| **level != 0).count();
        let x = mx as usize * 4 + bx;
        let y = my as usize * 4 + by;
        nnz[y * stride + x] = u8::try_from(count).unwrap_or(0);
    }
}

fn write_luma8(
    cab: &mut CabacEnc<'_>,
    blocks: &[[i32; 64]; 4],
    cbp: u8,
    nnz: &mut [u8],
    at: (u32, u32, u32),
) {
    let (mb_w, mx, my) = at;
    let stride = mb_w as usize * 4;
    for (i, block) in blocks.iter().enumerate() {
        if cbp & (1 << i) == 0 {
            continue;
        }
        write_residual(cab, 5, block, 64);
        let count = block.iter().filter(|level| **level != 0).count();
        let stored = u8::try_from(count).unwrap_or(0);
        let bx = (i & 1) * 2;
        let by = (i >> 1) * 2;
        for dy in 0..2 {
            for dx in 0..2 {
                let x = mx as usize * 4 + bx + dx;
                let y = my as usize * 4 + by + dy;
                nnz[y * stride + x] = stored;
            }
        }
    }
}

fn transform_ctx(used: &[bool], mb_w: u32, mx: u32, my: u32) -> usize {
    let left = mx > 0 && used.get((my * mb_w + mx - 1) as usize) == Some(&true);
    let above = my > 0 && used.get(((my - 1) * mb_w + mx) as usize) == Some(&true);
    usize::from(left) + usize::from(above)
}

fn write_chroma_ac(
    cab: &mut CabacEnc<'_>,
    ac: &[[i32; 15]; 4],
    nnz: &mut [u8],
    at: (u32, u32, u32, usize),
) {
    let (mb_w, mx, my, missing) = at;
    let stride = mb_w as usize * 2;
    for (i, block) in ac.iter().enumerate() {
        let bx = i & 1;
        let by = i >> 1;
        let inc = coded_nnz(nnz, mb_w, (mx, bx as i32 - 1, my, by as i32), 2, missing)
            + 2 * coded_nnz(nnz, mb_w, (mx, bx as i32, my, by as i32 - 1), 2, missing);
        let coded = block.iter().any(|level| *level != 0);
        cab.decision(101 + inc, u8::from(coded));
        if coded {
            write_residual(cab, 4, block, 15);
        }
        let count = block.iter().filter(|level| **level != 0).count();
        let x = mx as usize * 2 + bx;
        let y = my as usize * 2 + by;
        nnz[y * stride + x] = u8::try_from(count).unwrap_or(0);
    }
}

fn coded_nnz(
    nnz: &[u8],
    mb_w: u32,
    at: (u32, i32, u32, i32),
    grid: usize,
    missing: usize,
) -> usize {
    let (mx, bx, my, by) = at;
    let (mx, bx) = if bx < 0 {
        (mx as i32 - 1, grid - 1)
    } else {
        (mx as i32, bx as usize)
    };
    let (my, by) = if by < 0 {
        (my as i32 - 1, grid - 1)
    } else {
        (my as i32, by as usize)
    };
    if mx < 0 || my < 0 {
        return missing;
    }
    let stride = mb_w as usize * grid;
    let x = mx as usize * grid + bx;
    let y = my as usize * grid + by;
    usize::from(nnz.get(y * stride + x).is_some_and(|count| *count > 0))
}

fn blk_x(i: usize) -> usize {
    (i & 1) | ((i >> 1) & 2)
}

fn blk_y(i: usize) -> usize {
    ((i >> 1) & 1) | ((i >> 2) & 2)
}

fn write_dc4(cab: &mut CabacEnc<'_>, levels: &[i32; 4], inc: usize) {
    let coded = levels.iter().any(|level| *level != 0);
    cab.decision(97 + inc, u8::from(coded));
    if coded {
        write_residual(cab, 3, levels, 4);
    }
}

/// Intra_4x4 DC prediction. Each block is reconstructed before the next one reads it.
fn intra4(
    recon: &mut [u8],
    stride: u32,
    src: &[u8],
    size: (u32, u32),
    at: (u32, u32),
    qp: i32,
) -> [[i32; 16]; 16] {
    let (width, height) = size;
    let (mx, my) = at;
    let mut blocks = [[0i32; 16]; 16];
    let x0 = mx * 16;
    let y0 = my * 16;
    for (i, levels) in blocks.iter_mut().enumerate() {
        let x = x0 + blk_x(i) as u32 * 4;
        let y = y0 + blk_y(i) as u32 * 4;
        let pred = predict4(recon, stride, x, y);
        *levels = quant4(&pred, src, width, height, x, y, qp);
        paint4(recon, stride, x, y, &pred, levels, qp);
    }
    blocks
}

fn predict4(recon: &[u8], stride: u32, x: u32, y: u32) -> [u8; 16] {
    let above_ok = y > 0;
    let left_ok = x > 0;
    let mut above = [128u8; 8];
    let mut left = [128u8; 4];
    let step = stride as usize;
    if above_ok {
        let row = (y - 1) as usize * step + x as usize;
        above[..4].copy_from_slice(&recon[row..row + 4]);
    }
    if left_ok {
        for (k, sample) in left.iter_mut().enumerate() {
            *sample = recon[(y as usize + k) * step + x as usize - 1];
        }
    }
    crate::recon::pred4(2, &above, &left, 128, above_ok, left_ok)
}

/// A macroblock's 16×16 luma prediction in raster order.
type MbPred = [u8; 256];

/// The luma prediction of a macroblock whose 4×4 blocks move by `mv`, in raster order.
fn predict_luma(
    reference: &Planes,
    size: (u32, u32),
    at: (u32, u32),
    mv: &[[i16; 2]; 16],
) -> MbPred {
    let (width, height) = size;
    let (mx, my) = at;
    let mut out = [0u8; 256];
    let mut block = [0u8; MAX_BLOCK * MAX_BLOCK];
    for by in 0..4usize {
        for bx in 0..4usize {
            let x = mx * 16 + bx as u32 * 4;
            let y = my * 16 + by as u32 * 4;
            let mv = mv[by * 4 + bx];
            let fast = reference.sub.block((x, y, 4, 4), mv, &mut block).is_some();
            for row in 0..4usize {
                for col in 0..4usize {
                    out[(by * 4 + row) * 16 + bx * 4 + col] = if fast {
                        block[row * MAX_BLOCK + col]
                    } else {
                        moved_pel(
                            &reference.y,
                            width,
                            height,
                            x + col as u32,
                            y + row as u32,
                            mv,
                        )
                    };
                }
            }
        }
    }
    out
}

/// The average of the two references' predictions, as a bi-predicted block uses.
fn predict_bi(
    past: &Planes,
    future: &Planes,
    size: (u32, u32),
    at: (u32, u32),
    mv0: &[[i16; 2]; 16],
    mv1: &[[i16; 2]; 16],
) -> MbPred {
    let mut out = predict_luma(past, size, at, mv0);
    let other = predict_luma(future, size, at, mv1);
    for (a, &b) in out.iter_mut().zip(&other) {
        *a = crate::recon::avg(*a, b);
    }
    out
}

fn inter4(pred: &MbPred, src: &[u8], size: (u32, u32), at: (u32, u32), qp: i32) -> [[i32; 16]; 16] {
    let (width, height) = size;
    let (mx, my) = at;
    let mut blocks = [[0i32; 16]; 16];
    for (i, levels) in blocks.iter_mut().enumerate() {
        let bx = blk_x(i);
        let by = blk_y(i);
        let mut block = [0u8; 16];
        for row in 0..4 {
            let start = (by * 4 + row) * 16 + bx * 4;
            block[row * 4..row * 4 + 4].copy_from_slice(&pred[start..start + 4]);
        }
        let x = mx * 16 + bx as u32 * 4;
        let y = my * 16 + by as u32 * 4;
        *levels = quant4(&block, src, width, height, x, y, qp);
    }
    blocks
}

fn moved_pel(plane: &[u8], width: u32, height: u32, x: u32, y: u32, mv: [i16; 2]) -> u8 {
    let mvx = i32::from(mv[0]);
    let mvy = i32::from(mv[1]);
    crate::recon::qpel(
        plane,
        width as usize,
        width as i32,
        height as i32,
        crate::recon::Pel {
            x: x as i32 + (mvx >> 2),
            y: y as i32 + (mvy >> 2),
            x_frac: mvx & 3,
            y_frac: mvy & 3,
        },
    )
}

fn moved_chroma(
    plane: &[u8],
    width: u32,
    height: u32,
    mx: u32,
    my: u32,
    mv: &[[i16; 2]; 16],
) -> [u8; 64] {
    let mut pred = [128u8; 64];
    let stride = width as usize;
    let mut done = [false; 16];
    // Each 4×4 luma block moves a 2×2 chroma block. One whose 3×3 reads are
    // all inside the plane needs no clamping, the same weights as `chroma_mc`.
    for (index, vector) in mv.iter().enumerate() {
        let (bx, by) = ((index % 4) as i32, (index / 4) as i32);
        let mvx = i32::from(vector[0]);
        let mvy = i32::from(vector[1]);
        let x0 = mx as i32 * 8 + bx * 2 + (mvx >> 3);
        let y0 = my as i32 * 8 + by * 2 + (mvy >> 3);
        if x0 < 0 || y0 < 0 || x0 + 3 > width as i32 || y0 + 3 > height as i32 {
            continue;
        }
        let (xf, yf) = (mvx & 7, mvy & 7);
        let weights = [(8 - xf) * (8 - yf), xf * (8 - yf), (8 - xf) * yf, xf * yf];
        for row in 0..2usize {
            let top = (y0 as usize + row) * stride + x0 as usize;
            let a = &plane[top..top + 3];
            let c = &plane[top + stride..top + stride + 3];
            for col in 0..2usize {
                let value = weights[0] * i32::from(a[col])
                    + weights[1] * i32::from(a[col + 1])
                    + weights[2] * i32::from(c[col])
                    + weights[3] * i32::from(c[col + 1]);
                let out = (by as usize * 2 + row) * 8 + bx as usize * 2 + col;
                pred[out] = ((value + 32) >> 6).clamp(0, 255) as u8;
            }
        }
        done[index] = true;
    }
    for row in 0..8i32 {
        for col in 0..8i32 {
            let bx = (col * 2 / 4) as usize;
            let by = (row * 2 / 4) as usize;
            if done[by * 4 + bx] {
                continue;
            }
            let vector = mv[by * 4 + bx];
            let mvx = i32::from(vector[0]);
            let mvy = i32::from(vector[1]);
            pred[(row * 8 + col) as usize] = crate::recon::chroma_mc(
                plane,
                width as usize,
                width as i32,
                height as i32,
                crate::recon::Pel {
                    x: mx as i32 * 8 + col + (mvx >> 3),
                    y: my as i32 * 8 + row + (mvy >> 3),
                    x_frac: mvx & 7,
                    y_frac: mvy & 7,
                },
            );
        }
    }
    pred
}

fn chroma_inter(
    reference: &[u8],
    src: &[u8],
    size: (u32, u32),
    at: (u32, u32),
    mv: &[[i16; 2]; 16],
    luma_qp: i32,
) -> ([i32; 4], [[i32; 15]; 4]) {
    let (width, height) = size;
    let (mx, my) = at;
    let pred = moved_chroma(reference, width, height, mx, my, mv);
    chroma_from_pred(&pred, src, width, height, mx, my, luma_qp)
}

fn chroma_from_pred(
    pred: &[u8; 64],
    src: &[u8],
    width: u32,
    height: u32,
    mx: u32,
    my: u32,
    luma_qp: i32,
) -> ([i32; 4], [[i32; 15]; 4]) {
    let qp = crate::recon::chroma_qp(luma_qp, 0);
    let mut dc = [0i32; 4];
    let mut ac = [[0i32; 15]; 4];
    let x0 = mx * 8;
    let y0 = my * 8;
    for (i, block) in ac.iter_mut().enumerate() {
        let bx = i & 1;
        let by = i >> 1;
        let pix = chroma_forward(pred, src, width, height, (x0, y0), (bx, by));
        dc[i] = pix[0];
        for (n, &pos) in crate::set::ZIGZAG4.iter().enumerate().skip(1) {
            block[n - 1] = quant_coeff(pix[pos], qp, 15, qclass(pos % 4, pos / 4));
        }
    }
    let mixed = hadamard2(dc);
    let mut levels = [0i32; 4];
    for (index, coeff) in mixed.iter().enumerate() {
        levels[index] = quant_coeff(*coeff, qp, 16, 0);
    }
    (levels, ac)
}

fn quant4(
    pred: &[u8; 16],
    src: &[u8],
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    qp: i32,
) -> [i32; 16] {
    let mut pix = [0i32; 16];
    for row in 0..4u32 {
        for col in 0..4u32 {
            let sample = i32::from(at(src, width, height, x + col, y + row));
            let predicted = i32::from(pred[(row * 4 + col) as usize]);
            pix[(row * 4 + col) as usize] = sample - predicted;
        }
    }
    forward4(&mut pix);
    let mut levels = [0i32; 16];
    for (n, &pos) in crate::set::ZIGZAG4.iter().enumerate() {
        levels[n] = quant_coeff(pix[pos], qp, 15, qclass(pos % 4, pos / 4));
    }
    levels
}

fn paint4(
    recon: &mut [u8],
    stride: u32,
    x: u32,
    y: u32,
    pred: &[u8; 16],
    levels: &[i32; 16],
    qp: i32,
) {
    let mut block = [0i32; 16];
    for (n, &pos) in crate::set::ZIGZAG4.iter().enumerate() {
        let (ry, rx) = (pos / 4, pos % 4);
        block[ry * 4 + rx] = crate::recon::scale4(levels[n], qp, rx, ry, 16);
    }
    crate::recon::idct4(&mut block);
    let step = stride as usize;
    for row in 0..4usize {
        for col in 0..4usize {
            let sample = (i32::from(pred[row * 4 + col]) + block[row * 4 + col]).clamp(0, 255);
            let at = (y as usize + row) * step + x as usize + col;
            recon[at] = u8::try_from(sample).unwrap_or(0);
        }
    }
}

fn qclass(x: usize, y: usize) -> usize {
    if x.is_multiple_of(2) && y.is_multiple_of(2) {
        0
    } else if !x.is_multiple_of(2) && !y.is_multiple_of(2) {
        1
    } else {
        2
    }
}

fn chroma_mb(
    recon: &[u8],
    stride: u32,
    src: &[u8],
    size: (u32, u32),
    at: (u32, u32),
    luma_qp: i32,
) -> ([i32; 4], [[i32; 15]; 4]) {
    let (width, height) = size;
    let (mx, my) = at;
    let pred = predict_chroma(recon, stride, mx, my);
    let qp = crate::recon::chroma_qp(luma_qp, 0);
    let mut dc = [0i32; 4];
    let mut ac = [[0i32; 15]; 4];
    let x0 = mx * 8;
    let y0 = my * 8;
    for (i, block) in ac.iter_mut().enumerate() {
        let bx = i & 1;
        let by = i >> 1;
        let pix = chroma_forward(&pred, src, width, height, (x0, y0), (bx, by));
        dc[i] = pix[0];
        for (n, &pos) in crate::set::ZIGZAG4.iter().enumerate().skip(1) {
            block[n - 1] = quant_coeff(pix[pos], qp, 15, qclass(pos % 4, pos / 4));
        }
    }
    let mixed = hadamard2(dc);
    let mut levels = [0i32; 4];
    for (index, coeff) in mixed.iter().enumerate() {
        levels[index] = quant_coeff(*coeff, qp, 16, 0);
    }
    (levels, ac)
}

fn chroma_forward(
    pred: &[u8; 64],
    src: &[u8],
    width: u32,
    height: u32,
    origin: (u32, u32),
    block: (usize, usize),
) -> [i32; 16] {
    let (x0, y0) = origin;
    let (bx, by) = block;
    let mut pix = [0i32; 16];
    for row in 0..4usize {
        for col in 0..4usize {
            let x = x0 + bx as u32 * 4 + col as u32;
            let y = y0 + by as u32 * 4 + row as u32;
            let sample = i32::from(at(src, width, height, x, y));
            let predicted = i32::from(pred[(by * 4 + row) * 8 + bx * 4 + col]);
            pix[row * 4 + col] = sample - predicted;
        }
    }
    forward4(&mut pix);
    pix
}

fn predict_chroma(recon: &[u8], stride: u32, mx: u32, my: u32) -> [u8; 64] {
    let mut above = [128u8; 8];
    let mut left = [128u8; 8];
    let x0 = mx * 8;
    let y0 = my * 8;
    if my > 0 {
        let row = (y0 - 1) * stride + x0;
        above.copy_from_slice(&recon[row as usize..row as usize + 8]);
    }
    if mx > 0 {
        for row in 0..8 {
            left[row] = recon[((y0 + row as u32) * stride + x0 - 1) as usize];
        }
    }
    crate::recon::pred_chroma(0, &above, &left, my > 0, mx > 0, 128)
}

fn hadamard2(dc: [i32; 4]) -> [i32; 4] {
    [
        dc[0] + dc[1] + dc[2] + dc[3],
        dc[0] - dc[1] + dc[2] - dc[3],
        dc[0] + dc[1] - dc[2] - dc[3],
        dc[0] - dc[1] - dc[2] + dc[3],
    ]
}

fn at(src: &[u8], width: u32, height: u32, x: u32, y: u32) -> u8 {
    if x >= width || y >= height {
        128
    } else {
        src.get((y * width + x) as usize).copied().unwrap_or(128)
    }
}

fn forward4(block: &mut [i32; 16]) {
    for row in 0..4 {
        let i = row * 4;
        let s0 = block[i] + block[i + 3];
        let s3 = block[i] - block[i + 3];
        let s1 = block[i + 1] + block[i + 2];
        let s2 = block[i + 1] - block[i + 2];
        block[i] = s0 + s1;
        block[i + 1] = (s3 << 1) + s2;
        block[i + 2] = s0 - s1;
        block[i + 3] = s3 - (s2 << 1);
    }
    for col in 0..4 {
        let s0 = block[col] + block[12 + col];
        let s3 = block[col] - block[12 + col];
        let s1 = block[4 + col] + block[8 + col];
        let s2 = block[4 + col] - block[8 + col];
        block[col] = s0 + s1;
        block[4 + col] = (s3 << 1) + s2;
        block[8 + col] = s0 - s1;
        block[12 + col] = s3 - (s2 << 1);
    }
}

/// Forward of the 8×8 integer transform. `idct8` is the inverse, with the
/// final rounding shift applied once after both passes.
fn forward8(block: &mut [i32; 64]) {
    let mut tmp = [0i32; 64];
    for col in 0..8 {
        let mut src = [0i32; 8];
        for row in 0..8 {
            src[row] = block[row * 8 + col];
        }
        let dst = forward8_1d(&src);
        for row in 0..8 {
            tmp[row * 8 + col] = dst[row];
        }
    }
    for row in 0..8 {
        let mut src = [0i32; 8];
        for col in 0..8 {
            src[col] = tmp[row * 8 + col];
        }
        let dst = forward8_1d(&src);
        for col in 0..8 {
            block[row * 8 + col] = dst[col];
        }
    }
}

fn forward8_1d(src: &[i32; 8]) -> [i32; 8] {
    let s07 = src[0] + src[7];
    let s16 = src[1] + src[6];
    let s25 = src[2] + src[5];
    let s34 = src[3] + src[4];
    let a0 = s07 + s34;
    let a1 = s16 + s25;
    let a2 = s07 - s34;
    let a3 = s16 - s25;
    let d07 = src[0] - src[7];
    let d16 = src[1] - src[6];
    let d25 = src[2] - src[5];
    let d34 = src[3] - src[4];
    let a4 = d16 + d25 + (d07 + (d07 >> 1));
    let a5 = d07 - d34 - (d25 + (d25 >> 1));
    let a6 = d07 + d34 - (d16 + (d16 >> 1));
    let a7 = d16 - d25 + (d34 + (d34 >> 1));
    [
        a0 + a1,
        a4 + (a7 >> 2),
        a2 + (a3 >> 1),
        a5 + (a6 >> 2),
        a0 - a1,
        a6 - (a5 >> 2),
        (a2 >> 1) - a3,
        (a4 >> 2) - a7,
    ]
}

fn quant8(coeff: i32, qp: i32, class: usize) -> i32 {
    // Six position classes. Flat weight 16, so the multiplier is unscaled.
    const MF: [[i32; 6]; 6] = [
        [13_107, 11_428, 20_972, 12_222, 16_777, 15_481],
        [11_916, 10_826, 19_174, 11_058, 14_980, 14_290],
        [10_082, 8_943, 15_978, 9_675, 12_710, 11_985],
        [9_362, 8_228, 14_913, 8_931, 11_984, 11_259],
        [8_192, 7_346, 13_159, 7_740, 10_486, 9_777],
        [7_282, 6_428, 11_570, 6_830, 9_118, 8_640],
    ];
    let qbits = u32::try_from(16 + qp / 6).unwrap_or(16);
    let row = usize::try_from(qp.rem_euclid(6)).unwrap_or(0);
    let mf = MF[row][class.min(5)];
    let bias = i64::from(1i32 << qbits.saturating_sub(1)) / 3;
    let mag = i64::from(coeff.unsigned_abs()) * i64::from(mf) + bias;
    let level = i32::try_from(mag >> qbits).unwrap_or(0);
    if coeff < 0 { -level } else { level }
}

fn quant_block8(pix: &[i32; 64], qp: i32) -> [i32; 64] {
    let mut block = *pix;
    forward8(&mut block);
    let mut levels = [0i32; 64];
    for (n, &pos) in crate::set::ZIGZAG8.iter().enumerate() {
        let (ry, rx) = (pos / 8, pos % 8);
        levels[n] = quant8(block[pos], qp, crate::recon::class8(rx, ry));
    }
    levels
}

fn inverse8(levels: &[i32; 64], qp: i32) -> [i32; 64] {
    let mut block = [0i32; 64];
    for (n, &pos) in crate::set::ZIGZAG8.iter().enumerate() {
        let (ry, rx) = (pos / 8, pos % 8);
        block[ry * 8 + rx] = crate::recon::scale8(levels[n], qp, rx, ry, 16);
    }
    crate::recon::idct8(&mut block);
    block
}

struct CodedLuma {
    use8: bool,
    cbp: u8,
    blocks8: [[i32; 64]; 4],
}

fn pick_luma(
    pred: &MbPred,
    src: &[u8],
    size: (u32, u32),
    at: (u32, u32),
    luma4: &[[i32; 16]; 16],
    qp: i32,
) -> CodedLuma {
    let (mx, my) = at;
    let lookup = |x: u32, y: u32| pred[((y - my * 16) * 16 + x - mx * 16) as usize];
    let (blocks8, sad8) = code8(src, size, at, lookup, qp);
    let sad4 = sad4_blocks(luma4, src, size, at, lookup, qp);
    choose_luma(luma4, blocks8, sad8, sad4)
}

fn choose_luma(
    luma4: &[[i32; 16]; 16],
    blocks8: [[i32; 64]; 4],
    sad8: u32,
    sad4: u32,
) -> CodedLuma {
    let pattern = pattern8(&blocks8);
    let use8 = pattern != 0 && sad8 <= sad4;
    CodedLuma {
        use8,
        cbp: if use8 { pattern } else { luma_pattern(luma4) },
        blocks8,
    }
}

fn code8(
    src: &[u8],
    size: (u32, u32),
    origin: (u32, u32),
    predicted: impl Fn(u32, u32) -> u8,
    qp: i32,
) -> ([[i32; 64]; 4], u32) {
    let (width, height) = size;
    let (mx, my) = origin;
    let mut levels = [[0i32; 64]; 4];
    let mut sad = 0u32;
    for (i, block) in levels.iter_mut().enumerate() {
        let ox = (i & 1) as u32 * 8;
        let oy = (i >> 1) as u32 * 8;
        let mut pix = [0i32; 64];
        let mut pred = [0u8; 64];
        for row in 0..8u32 {
            for col in 0..8u32 {
                let x = mx * 16 + ox + col;
                let y = my * 16 + oy + row;
                let sample = predicted(x, y);
                pred[(row * 8 + col) as usize] = sample;
                pix[(row * 8 + col) as usize] =
                    i32::from(at(src, width, height, x, y)) - i32::from(sample);
            }
        }
        *block = quant_block8(&pix, qp);
        sad += plane_sad(
            &pred,
            &inverse8(block, qp),
            8,
            src,
            (width, height),
            (mx * 16 + ox, my * 16 + oy),
        );
    }
    (levels, sad)
}

fn sad4_blocks(
    levels: &[[i32; 16]; 16],
    src: &[u8],
    size: (u32, u32),
    origin: (u32, u32),
    predicted: impl Fn(u32, u32) -> u8,
    qp: i32,
) -> u32 {
    let (width, height) = size;
    let (mx, my) = origin;
    let mut sad = 0u32;
    for (i, block) in levels.iter().enumerate() {
        let x = mx * 16 + blk_x(i) as u32 * 4;
        let y = my * 16 + blk_y(i) as u32 * 4;
        let mut pred = [0u8; 16];
        for row in 0..4u32 {
            for col in 0..4u32 {
                pred[(row * 4 + col) as usize] = predicted(x + col, y + row);
            }
        }
        sad += plane_sad(&pred, &inverse4(block, qp), 4, src, (width, height), (x, y));
    }
    sad
}

fn inverse4(levels: &[i32; 16], qp: i32) -> [i32; 16] {
    let mut block = [0i32; 16];
    for (n, &pos) in crate::set::ZIGZAG4.iter().enumerate() {
        let (ry, rx) = (pos / 4, pos % 4);
        block[ry * 4 + rx] = crate::recon::scale4(levels[n], qp, rx, ry, 16);
    }
    crate::recon::idct4(&mut block);
    block
}

fn plane_sad(
    pred: &[u8],
    residual: &[i32],
    n: usize,
    src: &[u8],
    size: (u32, u32),
    origin: (u32, u32),
) -> u32 {
    let (width, height) = size;
    let (x, y) = origin;
    let mut sad = 0u32;
    for row in 0..n {
        for col in 0..n {
            let sample = i32::from(pred[row * n + col]) + residual[row * n + col];
            let original = i32::from(at(
                src,
                width,
                height,
                x + u32::try_from(col).unwrap_or(0),
                y + u32::try_from(row).unwrap_or(0),
            ));
            sad += (sample.clamp(0, 255) - original).unsigned_abs();
        }
    }
    sad
}

fn pattern8(blocks: &[[i32; 64]; 4]) -> u8 {
    let mut bits = 0u8;
    for (i, block) in blocks.iter().enumerate() {
        if block.iter().any(|level| *level != 0) {
            bits |= 1 << i;
        }
    }
    bits
}

fn quant_coeff(coeff: i32, qp: i32, qbits_base: i32, class: usize) -> i32 {
    // Columns are the even/even, odd/odd, and mixed positions.
    const MF: [[i32; 3]; 6] = [
        [13_107, 8_192, 10_082],
        [11_916, 7_282, 9_362],
        [10_082, 6_554, 8_192],
        [9_362, 5_699, 7_282],
        [8_192, 5_243, 6_554],
        [7_282, 4_520, 5_699],
    ];
    let qbits = u32::try_from(qbits_base + qp / 6).unwrap_or(16);
    let row = usize::try_from(qp.rem_euclid(6)).unwrap_or(0);
    let mf = MF[row][class.min(2)];
    let bias = i64::from(1i32 << qbits.saturating_sub(1)) / 3;
    let mag = i64::from(coeff.unsigned_abs()) * i64::from(mf) + bias;
    let level = i32::try_from(mag >> qbits).unwrap_or(0);
    if coeff < 0 { -level } else { level }
}

fn reconstruct_chroma(
    recon: &mut [u8],
    stride: u32,
    mx: u32,
    my: u32,
    levels: &[i32; 4],
    ac: &[[i32; 15]; 4],
    luma_qp: i32,
) {
    let pred = predict_chroma(recon, stride, mx, my);
    let qp = crate::recon::chroma_qp(luma_qp, 0);
    let scaled = crate::recon::chroma_dc(levels[0], levels[1], levels[2], levels[3], qp, 16);
    let x0 = (mx * 8) as usize;
    let y0 = (my * 8) as usize;
    let stride = stride as usize;
    for (i, samples) in ac.iter().enumerate() {
        let bx = i & 1;
        let by = i >> 1;
        let mut coeffs = [0i32; 16];
        for (n, level) in samples.iter().enumerate() {
            coeffs[n + 1] = *level;
        }
        let mut block = [0i32; 16];
        for (n, &pos) in crate::set::ZIGZAG4.iter().enumerate() {
            let (ry, rx) = (pos / 4, pos % 4);
            let level = if n == 0 { scaled[i] } else { coeffs[n] };
            block[ry * 4 + rx] = if n == 0 {
                level
            } else {
                crate::recon::scale4(level, qp, rx, ry, 16)
            };
        }
        crate::recon::idct4(&mut block);
        for row in 0..4 {
            for col in 0..4 {
                let pred_s = i32::from(pred[(by * 4 + row) * 8 + bx * 4 + col]);
                let sample = (pred_s + block[row * 4 + col]).clamp(0, 255);
                let x = x0 + bx * 4 + col;
                let y = y0 + by * 4 + row;
                recon[y * stride + x] = u8::try_from(sample).unwrap_or(0);
            }
        }
    }
}

fn write_residual(cab: &mut CabacEnc<'_>, cat: usize, coeffs: &[i32], max: usize) {
    let (sig_base, last_base, level_base) = match cat {
        0 => (105, 166, 227),
        1 => (120, 181, 237),
        2 => (134, 195, 247),
        3 => (149, 210, 257),
        4 => (152, 213, 266),
        _ => (402, 417, 426),
    };
    let last = coeffs
        .iter()
        .take(max)
        .rposition(|coeff| *coeff != 0)
        .unwrap_or(0);
    let mut index = Vec::new();
    let end = max.saturating_sub(1);
    for (pos, coeff) in coeffs.iter().take(end).enumerate() {
        let on = *coeff != 0;
        let sig = if cat == 5 {
            sig_base + crate::cabac::sig8(pos)
        } else if cat == 3 {
            sig_base + pos.min(2)
        } else {
            sig_base + pos
        };
        cab.decision(sig, u8::from(on));
        if on {
            index.push(pos);
            let last_ctx = if cat == 5 {
                last_base + crate::cabac::last8(pos)
            } else if cat == 3 {
                last_base + pos.min(2)
            } else {
                last_base + pos
            };
            cab.decision(last_ctx, u8::from(pos == last));
            if pos == last {
                break;
            }
        }
    }
    if last == end {
        index.push(end);
    }
    write_levels(cab, level_base, &index, coeffs);
}

fn write_levels(cab: &mut CabacEnc<'_>, level_base: usize, index: &[usize], coeffs: &[i32]) {
    let level1 = [1usize, 2, 3, 4, 0, 0, 0, 0];
    let gt1 = [5usize, 5, 5, 5, 6, 7, 8, 9];
    let trans1 = [1usize, 2, 3, 3, 4, 5, 6, 7];
    let trans_gt = [4usize, 4, 4, 4, 5, 6, 7, 7];
    let mut node = 0usize;
    for &scan in index.iter().rev() {
        let value = coeffs.get(scan).copied().unwrap_or(0);
        let abs = value.unsigned_abs();
        let neg = u8::from(value < 0);
        if abs <= 1 {
            cab.decision(level_base + level1[node], 0);
            node = trans1[node];
        } else {
            cab.decision(level_base + level1[node], 1);
            let ctx = level_base + gt1[node];
            node = trans_gt[node];
            let mut coded = 2u32;
            while coded < abs && coded < 15 {
                cab.decision(ctx, 1);
                coded += 1;
            }
            if abs < 15 {
                cab.decision(ctx, 0);
            } else {
                write_suffix(cab, abs);
            }
        }
        cab.bypass(neg);
    }
}

fn write_suffix(cab: &mut CabacEnc<'_>, abs: u32) {
    let mag = abs.saturating_sub(14).max(1);
    let zeros = 31 - mag.leading_zeros();
    for _ in 0..zeros {
        cab.bypass(1);
    }
    cab.bypass(0);
    for shift in (0..zeros).rev() {
        cab.bypass(u8::from(((mag >> shift) & 1) == 1));
    }
}

fn dc_inc(mx: u32, my: u32, dc_coded: &[bool], mb_w: u32, missing: usize) -> usize {
    let left = if mx == 0 {
        missing
    } else {
        usize::from(dc_coded[(my * mb_w + mx - 1) as usize])
    };
    let above = if my == 0 {
        missing
    } else {
        usize::from(dc_coded[((my - 1) * mb_w + mx) as usize])
    };
    left + 2 * above
}

/// The `avcC` record. A High profile record ends with the chroma format,
/// the two bit depths and a count of SPS extensions: 4:2:0, 8-bit, none.
fn avcc(sps: &[u8], pps: &[u8], level: u8) -> Vec<u8> {
    let mut out = vec![1, 100, 0, level, 0xff, 0xe1];
    push_avcc_nal(&mut out, &raw_nal(3, 7, sps));
    out.push(1);
    push_avcc_nal(&mut out, &raw_nal(3, 8, pps));
    out.extend_from_slice(&[0xfc | 1, 0xf8, 0xf8, 0]);
    out
}

fn raw_nal(ref_idc: u8, kind: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut nal = nal::length_nal(1, ref_idc, kind, rbsp);
    nal.remove(0);
    nal
}

fn push_avcc_nal(out: &mut Vec<u8>, nal: &[u8]) {
    let len = u16::try_from(nal.len()).unwrap_or(u16::MAX);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(nal);
}

struct Writer {
    bytes: Vec<u8>,
    acc: u32,
    bits: u32,
}

impl Writer {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    fn bit(&mut self, one: bool) {
        self.acc = (self.acc << 1) | u32::from(one);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(u8::try_from(self.acc).unwrap_or(0));
            self.acc = 0;
            self.bits = 0;
        }
    }

    fn u(&mut self, n: u32, value: u32) {
        for shift in (0..n).rev() {
            self.bit(((value >> shift) & 1) == 1);
        }
    }

    fn ue(&mut self, value: u32) {
        let code = value.saturating_add(1);
        let width = 31 - code.leading_zeros();
        for _ in 0..width {
            self.bit(false);
        }
        self.u(width + 1, code);
    }

    fn se(&mut self, value: i32) {
        let code = if value > 0 {
            u32::try_from(value).unwrap_or(0).saturating_mul(2) - 1
        } else {
            value.unsigned_abs().saturating_mul(2)
        };
        self.ue(code);
    }

    fn ones_to_byte(&mut self) {
        while !self.bits.is_multiple_of(8) {
            self.bit(true);
        }
    }

    fn pad_byte(&mut self) {
        while self.bits != 0 {
            self.bit(false);
        }
    }

    fn trailing(&mut self) {
        self.bit(true);
        self.pad_byte();
    }
}

struct CabacEnc<'a> {
    out: &'a mut Writer,
    low: u32,
    range: u32,
    outstanding: u32,
    first: bool,
    state: [u8; crate::cabac::CONTEXTS],
    mps: [u8; crate::cabac::CONTEXTS],
}

impl<'a> CabacEnc<'a> {
    fn start(out: &'a mut Writer, qp: i32, init: usize) -> Self {
        let mut eng = Self {
            out,
            low: 0,
            range: 510,
            outstanding: 0,
            first: true,
            state: [0; crate::cabac::CONTEXTS],
            mps: [0; crate::cabac::CONTEXTS],
        };
        let slice_qp = qp.clamp(0, 51);
        let init = init.min(3);
        for (ctx, &(m, n)) in CABAC_MN[init].iter().enumerate() {
            if ctx == 276 {
                eng.state[276] = 63;
                eng.mps[276] = 0;
                continue;
            }
            let pre = (((i32::from(m) * slice_qp) >> 4) + i32::from(n)).clamp(1, 126);
            if pre <= 63 {
                eng.state[ctx] = u8::try_from(63 - pre).unwrap_or(0);
                eng.mps[ctx] = 0;
            } else {
                eng.state[ctx] = u8::try_from(pre - 64).unwrap_or(0);
                eng.mps[ctx] = 1;
            }
        }
        crate::cabac::init_rle(&mut eng.state, &mut eng.mps, slice_qp);
        eng
    }

    fn decision(&mut self, ctx: usize, bin: u8) {
        let ctx = ctx.min(crate::cabac::CONTEXTS - 1);
        let state = usize::from(self.state[ctx]);
        let mps = self.mps[ctx];
        let zone = usize::try_from((self.range >> 6) & 3).unwrap_or(0);
        let lps = u32::from(RANGE_LPS[state][zone]);
        self.range -= lps;
        if bin == mps {
            self.state[ctx] = TRANS_MPS[state];
        } else {
            self.low += self.range;
            self.range = lps;
            if state == 0 {
                self.mps[ctx] = 1 - mps;
            }
            self.state[ctx] = TRANS_LPS[state];
        }
        self.renorm();
    }

    fn bypass(&mut self, bin: u8) {
        self.low <<= 1;
        if bin != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.low -= 1024;
            self.put_bit(true);
        } else if self.low < 512 {
            self.put_bit(false);
        } else {
            self.outstanding += 1;
            self.low -= 512;
        }
    }

    fn terminate(&mut self, end: bool) {
        self.range = self.range.saturating_sub(2);
        if end {
            self.low += self.range;
            self.flush();
        } else {
            self.renorm();
        }
    }

    fn renorm(&mut self) {
        for _ in 0..32 {
            if self.range >= 256 {
                break;
            }
            if self.low < 256 {
                self.put_bit(false);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(true);
            } else {
                self.outstanding += 1;
                self.low -= 256;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    fn put_bit(&mut self, bit: bool) {
        if self.first {
            self.first = false;
        } else {
            self.out.bit(bit);
        }
        while self.outstanding > 0 {
            self.out.bit(!bit);
            self.outstanding -= 1;
        }
    }

    fn flush(&mut self) {
        self.range = 2;
        self.renorm();
        self.put_bit(((self.low >> 9) & 1) == 1);
        let tail = ((self.low >> 7) & 3) | 1;
        self.out.bit(((tail >> 1) & 1) == 1);
        self.out.bit((tail & 1) == 1);
    }
}

#[cfg(test)]
mod tests {
    use super::H264Encoder;

    /// What export does on a host with no platform encoder: RGBA frames in
    /// through the general factory, configuration on the first packet, and
    /// a stream the decoder reads back.
    #[test]
    fn export_reaches_the_rust_encoder_through_the_general_factory() {
        use cutlass_decode::{DecodeFactory, Decoder, Output, PictureSamples};
        use cutlass_encode::{
            CpuFrame, EncodeFactory, FrameInput, FrameTime, PixelFormat, SideData,
        };
        let mut encoders = EncodeFactory::new();
        super::register_encoders(&mut encoders);
        let params = CodecParams::with_format(CodecId::H264, 64, 32, PixelFormat::Rgba8);
        let mut encoder = encoders.open(&params).expect("adapted encoder");
        let mut packets = Vec::new();
        for index in 0..3 {
            let time = FrameTime::new(index, 1, 30).unwrap();
            let white = [255_u8, 255, 255, 255].repeat(64 * 32);
            let frame = CpuFrame::new(64, 32, PixelFormat::Rgba8, white, time).unwrap();
            packets.extend(encoder.push_frame(&FrameInput::Cpu(frame)).unwrap());
        }
        packets.extend(encoder.drain().unwrap());
        assert_eq!(packets.len(), 3);
        let configs: Vec<_> = packets
            .iter()
            .flat_map(|packet| &packet.side)
            .filter_map(|side| match side {
                SideData::Config(config) => Some(config.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(configs.len(), 1, "one configuration, on the first packet");
        assert!(matches!(packets[0].side.first(), Some(SideData::Config(_))));

        let mut decoders = DecodeFactory::new();
        crate::register_decoders(&mut decoders);
        let mut read = CodecParams::video(CodecId::H264, 64, 32);
        read.extra = configs[0].clone();
        let mut decoder = decoders.open(&read).expect("decoder");
        let mut pictures = Vec::new();
        for packet in &packets {
            pictures.extend(Decoder::push(decoder.as_mut(), packet).unwrap());
        }
        pictures.extend(Decoder::drain(decoder.as_mut()).unwrap());
        assert_eq!(pictures.len(), 3);
        let Output::Picture(picture) = &pictures[0] else {
            panic!("audio");
        };
        let PictureSamples::Cpu(bytes) = picture.samples() else {
            panic!("platform buffer");
        };
        // White is limited-range luma 235, give or take the quantizer.
        assert!(bytes[..64 * 32].iter().all(|luma| luma.abs_diff(235) <= 3));
    }
    use cutlass_decode::{CodecId, CodecParams, Packet, VideoDecoder, Yuv420p};
    use cutlass_encode::{VideoEncoder, VideoInput};

    use crate::dec::H264Decoder;

    #[test]
    fn idr_pic_id_stays_in_its_range() {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        encoder.idr_pic_id = 65_535;
        let mut ids = Vec::new();
        for pts in 0..2 {
            let packets = encoder
                .push(&VideoInput {
                    picture: Yuv420p::solid(16, 16, 40, 80, 160).unwrap(),
                    pts,
                    duration: 1,
                    timescale: 30,
                    force_keyframe: true,
                })
                .unwrap();
            let nals = crate::nal::access_unit(&packets[0].data, 0).unwrap();
            let slice = nals.iter().find(|nal| nal.kind == 5).expect("idr slice");
            let mut bits = crate::bits::Bits::new(&slice.rbsp);
            for _ in 0..3 {
                bits.ue().unwrap();
            }
            bits.u(4).unwrap();
            ids.push(bits.ue().unwrap());
        }
        assert_eq!(ids, vec![65_535, 0]);
    }

    fn settle(encoder: &mut H264Encoder, input: &VideoInput) -> Vec<Packet> {
        let packets = encoder.push(input).unwrap();
        if packets.is_empty() {
            encoder.drain().unwrap()
        } else {
            packets
        }
    }

    fn reveal(decoder: &mut H264Decoder, packet: &Packet) -> Vec<cutlass_decode::VideoOutput> {
        let mut frames = decoder.push(packet).unwrap();
        frames.extend(decoder.drain().unwrap());
        frames
    }

    #[test]
    fn redundant_picture_is_discarded() {
        let sps = super::sequence(
            1,
            1,
            16,
            16,
            31,
            super::Signal::of(&CodecParams::video(CodecId::H264, 16, 16)),
        );
        let mut pps = super::Writer::new();
        pps.ue(0);
        pps.ue(0);
        pps.bit(true);
        pps.bit(false);
        pps.ue(0);
        pps.ue(0);
        pps.ue(0);
        pps.bit(false);
        pps.u(2, 0);
        pps.se(0);
        pps.se(0);
        pps.se(0);
        pps.bit(true);
        pps.bit(false);
        pps.bit(true);
        pps.bit(true);
        pps.bit(false);
        pps.se(0);
        pps.trailing();
        let mut slice = super::Writer::new();
        slice.ue(0);
        slice.ue(2);
        slice.ue(0);
        slice.u(4, 0);
        slice.ue(0);
        slice.u(4, 0);
        slice.ue(1);
        slice.bit(false);
        slice.bit(false);
        slice.se(0);
        slice.ue(1);
        slice.trailing();
        let mut au = crate::nal::annex_b_nal(3, 7, &sps);
        au.extend(crate::nal::annex_b_nal(3, 8, &pps.bytes));
        au.extend(crate::nal::annex_b_nal(3, 5, &slice.bytes));
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        let pictures = decoder.push(&Packet::video(au, 0, 1, 30, true)).unwrap();
        assert!(pictures.is_empty());
    }

    #[test]
    fn cabac_decision_round_trips() {
        use crate::bits::Bits;
        use crate::cabac::Cabac;
        let mut bits = super::Writer::new();
        {
            let mut cab = super::CabacEnc::start(&mut bits, 26, 0);
            cab.decision(3, 1);
            cab.decision(6, 0);
            cab.decision(7, 0);
            cab.decision(9, 1);
            cab.decision(10, 0);
            cab.bypass(1);
            cab.bypass(0);
            cab.bypass(1);
            cab.terminate(true);
        }
        bits.pad_byte();
        let mut reader = Bits::new(&bits.bytes);
        let mut dec = Cabac::start(&mut reader, 26, 0).unwrap();
        assert_eq!(dec.decision(3).unwrap(), 1);
        assert_eq!(dec.decision(6).unwrap(), 0);
        assert_eq!(dec.decision(7).unwrap(), 0);
        assert_eq!(dec.decision(9).unwrap(), 1);
        assert_eq!(dec.decision(10).unwrap(), 0);
        assert_eq!(dec.bypass().unwrap(), 1);
        assert_eq!(dec.bypass().unwrap(), 0);
        assert_eq!(dec.bypass().unwrap(), 1);
        assert!(dec.terminate().unwrap());
    }

    #[test]
    fn forward8_round_trips_a_ramp() {
        let mut residual = [0i32; 64];
        for row in 0..8 {
            for col in 0..8 {
                residual[row * 8 + col] = row as i32 * 3 + col as i32 - 12;
            }
        }
        let levels = super::quant_block8(&residual, 26);
        assert!(levels.iter().any(|level| *level != 0));
        let back = super::inverse8(&levels, 26);
        let mut err = 0i32;
        for i in 0..64 {
            err += (back[i] - residual[i]).abs();
        }
        assert!(err < 64 * 6, "8x8 round trip error {err}");
    }

    /// The unclamped 2×2 path and the clamped per-sample path give the same
    /// chroma prediction, inside the plane and past each edge.
    #[test]
    fn moved_chroma_matches_chroma_mc() {
        let (w, h) = (24u32, 16u32);
        let plane: Vec<u8> = (0..w * h)
            .map(|i| ((i * 71 + (i / w) * 13) % 256) as u8)
            .collect();
        for (mx, my) in [(0u32, 0u32), (1, 1), (2, 0)] {
            for step in 0..400i16 {
                let mut mv = [[0i16; 2]; 16];
                for (k, vector) in mv.iter_mut().enumerate() {
                    let k = k as i16;
                    *vector = [
                        (step * 7 + k * 13) % 160 - 80,
                        (step * 11 + k * 5) % 120 - 60,
                    ];
                }
                let got = super::moved_chroma(&plane, w, h, mx, my, &mv);
                for row in 0..8i32 {
                    for col in 0..8i32 {
                        let vector = mv[(row / 2) as usize * 4 + (col / 2) as usize];
                        let (mvx, mvy) = (i32::from(vector[0]), i32::from(vector[1]));
                        let want = crate::recon::chroma_mc(
                            &plane,
                            w as usize,
                            w as i32,
                            h as i32,
                            crate::recon::Pel {
                                x: mx as i32 * 8 + col + (mvx >> 3),
                                y: my as i32 * 8 + row + (mvy >> 3),
                                x_frac: mvx & 7,
                                y_frac: mvy & 7,
                            },
                        );
                        assert_eq!(
                            got[(row * 8 + col) as usize],
                            want,
                            "mb {mx},{my} step {step}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn smooth_offset_uses_the_8x8_transform() {
        let reference = vec![100u8; 16 * 16];
        let mut src = vec![100u8; 16 * 16];
        for row in 0..16 {
            for col in 0..16 {
                src[row * 16 + col] = 108 + (col as u8) / 4;
            }
        }
        // A zero vector predicts the reference itself.
        let pred: super::MbPred = reference.try_into().unwrap();
        let luma4 = super::inter4(&pred, &src, (16, 16), (0, 0), 26);
        let picked = super::pick_luma(&pred, &src, (16, 16), (0, 0), &luma4, 26);
        assert!(picked.use8, "4x4 won, cbp {}", picked.cbp);
    }

    #[test]
    fn bitrate_stays_inside_a_quarter_of_the_request() {
        for target in [30_000u32, 50_000, 80_000] {
            let mut params = CodecParams::video(CodecId::H264, 64, 64);
            params.nal_length_size = 0;
            params.bitrate = target;
            let mut encoder = H264Encoder::open(&params).unwrap();
            let mut bytes = 0usize;
            for n in 0..30usize {
                let mut y = vec![0u8; 64 * 64];
                for row in 0..64usize {
                    for col in 0..64usize {
                        let shift = (n * 2) % 16;
                        y[row * 64 + col] =
                            u8::try_from(((row + col + shift).wrapping_mul(8)) & 255).unwrap_or(0);
                    }
                }
                let picture =
                    Yuv420p::try_new(64, 64, y, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
                let input = VideoInput {
                    picture,
                    pts: i64::try_from(n).unwrap_or(0),
                    duration: 1,
                    timescale: 30,
                    force_keyframe: n == 0,
                };
                for packet in settle(&mut encoder, &input) {
                    bytes += packet.data.len();
                }
            }
            let bits = bytes.saturating_mul(8);
            let wanted = usize::try_from(target).unwrap_or(0);
            let low = wanted * 3 / 4;
            let high = wanted * 5 / 4;
            assert!(
                bits >= low && bits <= high,
                "target {target}: payload {bits} bits, qp {}, wanted {low}..={high}",
                encoder.qp
            );
        }
    }

    /// Bits spent in each second of a still second then a busy one.
    fn second_bits(constant: bool) -> [usize; 2] {
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        params.bitrate = 50_000;
        params.constant_rate = constant;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut seconds = [0usize; 2];
        for n in 0..60usize {
            let shift = if n < 30 { 0 } else { (n * 2) % 16 };
            let mut y = vec![0u8; 64 * 64];
            for row in 0..64usize {
                for col in 0..64usize {
                    y[row * 64 + col] =
                        u8::try_from(((row + col + shift).wrapping_mul(8)) & 255).unwrap_or(0);
                }
            }
            let picture =
                Yuv420p::try_new(64, 64, y, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
            let input = VideoInput {
                picture,
                pts: i64::try_from(n).unwrap_or(0),
                duration: 1,
                timescale: 30,
                force_keyframe: n == 0,
            };
            for packet in settle(&mut encoder, &input) {
                seconds[n / 30] += packet.data.len() * 8;
            }
        }
        seconds
    }

    #[test]
    fn a_constant_rate_does_not_spend_a_still_second_s_savings() {
        let average = second_bits(false);
        let constant = second_bits(true);
        // The still second saves bits; on average the busy second spends
        // them, at a constant rate it does not.
        assert!(
            constant[1] < average[1],
            "busy second: constant {} bits, average {} bits",
            constant[1],
            average[1]
        );
    }

    #[test]
    fn eight_by_eight_transform_matches_ffmpeg() {
        let Some(ffmpeg) = ffmpeg() else {
            return;
        };
        let mut params = CodecParams::video(CodecId::H264, 32, 32);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let picture = Yuv420p::solid(32, 32, 100, 128, 128).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        let mut y = vec![0u8; 32 * 32];
        for row in 0..32 {
            for col in 0..32 {
                y[row * 32 + col] = 108 + (col as u8) / 4;
            }
        }
        input.picture =
            Yuv420p::try_new(32, 32, y, vec![128; 16 * 16], vec![128; 16 * 16]).unwrap();
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let _opened = reveal(&mut decoder, &first[0]);
        let frames = reveal(&mut decoder, &second[0]);
        assert_eq!(frames.len(), 1);
        let got = frames[0].picture.y();
        let dir = std::env::temp_dir().join("cutlass-h264-enc-dct8");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("dct8.h264");
        let yuv = dir.join("dct8.yuv");
        let mut bytes = first[0].data.clone();
        bytes.extend_from_slice(&second[0].data);
        std::fs::write(&coded, &bytes).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status()
            .unwrap();
        assert!(decoded.success(), "ffmpeg rejected the 8x8 transform");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 32 * 32 * 3 / 2;
        let second_raw = &raw[frame..frame * 2];
        assert_eq!(&second_raw[..got.len()], got);
        let u_at = got.len();
        let u_len = frames[0].picture.u().len();
        assert_eq!(&second_raw[u_at..u_at + u_len], frames[0].picture.u());
        assert_eq!(&second_raw[u_at + u_len..], frames[0].picture.v());
    }

    #[test]
    fn slice_header_reaches_intra4() {
        use crate::bits::Bits;
        use crate::cabac::Cabac;
        let (y, u, v) = gray_planes();
        let rbsp = super::intra_slice(
            4,
            4,
            0,
            &super::Source {
                y: &y,
                u: &u,
                v: &v,
                width: 64,
                height: 64,
            },
            26,
        );
        let mut reader = Bits::new(&rbsp);
        let _first = reader.ue().unwrap();
        let _slice_type = reader.ue().unwrap();
        let _pps = reader.ue().unwrap();
        let _fn = reader.u(4).unwrap();
        let _idr = reader.ue().unwrap();
        let _poc = reader.u(4).unwrap();
        let _no = reader.bit().unwrap();
        let _long = reader.bit().unwrap();
        let _qp = reader.se().unwrap();
        let deblock = reader.ue().unwrap();
        if deblock != 1 {
            let _ = reader.se().unwrap();
            let _ = reader.se().unwrap();
        }
        reader.cabac_align().unwrap();
        let mut cab = Cabac::start(&mut reader, 26, 0).unwrap();
        for addr in 0..16 {
            let mx = addr % 4;
            let my = addr / 4;
            assert_eq!(cab.decision(3).unwrap(), 0, "mb {addr} is intra 4x4");
            assert_eq!(cab.decision(399).unwrap(), 0, "mb {addr} transform");
            for _ in 0..16 {
                assert_eq!(cab.decision(68).unwrap(), 1, "mb {addr} mode");
            }
            assert_eq!(cab.decision(64).unwrap(), 0, "mb {addr} chroma mode");
            for bit in 0..4 {
                let left = if bit == 1 || bit == 3 { false } else { mx == 0 };
                let above = if bit == 2 || bit == 3 { false } else { my == 0 };
                let ctx = usize::from(!left) + 2 * usize::from(!above);
                assert_eq!(cab.decision(73 + ctx).unwrap(), 0, "mb {addr} cbp {bit}");
            }
            assert_eq!(cab.decision(77).unwrap(), 0, "mb {addr} chroma cbp");
            let end = cab.terminate().unwrap();
            assert_eq!(end, addr == 15, "mb {addr} end");
        }
    }

    #[test]
    fn gray_intra_round_trips() {
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let picture = Yuv420p::solid(64, 64, 128, 128, 128).unwrap();
        let input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let packets = settle(&mut encoder, &input);
        assert_eq!(packets.len(), 1);
        let nals = crate::nal::access_unit(&packets[0].data, 0).unwrap();
        assert!(nals.len() >= 3, "nals {}", nals.len());
        let slice = nals.iter().find(|nal| nal.kind == 5).unwrap();
        assert_eq!(slice.rbsp, {
            let (y, u, v) = gray_planes();
            super::intra_slice(
                4,
                4,
                0,
                &super::Source {
                    y: &y,
                    u: &u,
                    v: &v,
                    width: 64,
                    height: 64,
                },
                26,
            )
        });
        let sps_nal = nals.iter().find(|nal| nal.kind == 7).unwrap();
        let sps = crate::set::parse_sps(&sps_nal.rbsp).unwrap();
        assert_eq!(sps.log2_max_frame_num, 4, "frame num");
        assert_eq!(sps.log2_max_poc_lsb, 4, "poc");
        assert_eq!(sps.mb_width, 4);
        assert_eq!((sps.width, sps.height), (64, 64));
        let mut stored = [const { None }; crate::set::MAX_SPS];
        stored[0] = Some(sps);
        let pps_nal = nals.iter().find(|nal| nal.kind == 8).unwrap();
        let pps = crate::set::parse_pps_in(&pps_nal.rbsp, &stored, &[]).unwrap();
        assert!(pps.cabac);
        assert!(pps.deblocking_control);
        assert_eq!(pps.init_qp, 26);
        assert!(pps.transform_8x8);
        assert!(!pps.weighted_pred);
        assert_eq!(pps.weighted_bipred, 0);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let frames = reveal(&mut decoder, &packets[0]);
        let rest = decoder.drain().unwrap();
        let frames = if frames.is_empty() { rest } else { frames };
        assert_eq!(frames.len(), 1);
        assert!(frames[0].picture.y().iter().all(|sample| *sample == 128));
        assert!(frames[0].picture.u().iter().all(|sample| *sample == 128));
        assert!(frames[0].picture.v().iter().all(|sample| *sample == 128));
        if let Some(ffmpeg) = ffmpeg() {
            let dir = std::env::temp_dir().join("cutlass-h264-enc-gray");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let coded = dir.join("gray.h264");
            let yuv = dir.join("gray.yuv");
            std::fs::write(&coded, &packets[0].data).unwrap();
            let decoded = std::process::Command::new(ffmpeg)
                .args(["-y", "-i"])
                .arg(&coded)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .status()
                .unwrap();
            assert!(decoded.success(), "ffmpeg rejected the intra picture");
            let raw = std::fs::read(&yuv).unwrap();
            assert!(raw.iter().all(|sample| *sample == 128));
        }
    }

    #[test]
    fn length_prefixed_intra_round_trips() {
        let params = CodecParams::video(CodecId::H264, 32, 16);
        let mut encoder = H264Encoder::open(&params).unwrap();
        let picture = Yuv420p::solid(32, 16, 128, 128, 128).unwrap();
        let input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let packets = settle(&mut encoder, &input);
        let mut open = params.clone();
        open.extra = encoder.extradata().to_vec();
        let mut decoder = H264Decoder::open(&open).unwrap();
        let frames = reveal(&mut decoder, &packets[0]);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].picture.width(), 32);
        assert!(frames[0].picture.y().iter().all(|sample| *sample == 128));
    }

    #[test]
    fn solid_luma_keeps_its_level() {
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let picture = Yuv420p::solid(64, 64, 200, 40, 220).unwrap();
        let input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let packets = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let frames = reveal(&mut decoder, &packets[0]);
        assert_eq!(frames.len(), 1);
        let y = frames[0].picture.y();
        let worst = y
            .iter()
            .map(|sample| sample.abs_diff(200))
            .max()
            .unwrap_or(255);
        assert!(
            worst <= 8,
            "solid 200 reconstructed with error {worst}, first {}",
            y[0]
        );
        let u_err = frames[0]
            .picture
            .u()
            .iter()
            .map(|sample| sample.abs_diff(40))
            .max()
            .unwrap_or(255);
        let v_err = frames[0]
            .picture
            .v()
            .iter()
            .map(|sample| sample.abs_diff(220))
            .max()
            .unwrap_or(255);
        assert!(u_err <= 8, "chroma u error {u_err}");
        assert!(v_err <= 8, "chroma v error {v_err}");
        if let Some(ffmpeg) = ffmpeg() {
            let dir = std::env::temp_dir().join("cutlass-h264-enc-solid");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let coded = dir.join("solid.h264");
            let yuv = dir.join("solid.yuv");
            std::fs::write(&coded, &packets[0].data).unwrap();
            let decoded = std::process::Command::new(ffmpeg)
                .args(["-y", "-i"])
                .arg(&coded)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .status()
                .unwrap();
            assert!(decoded.success(), "ffmpeg rejected the solid picture");
            let raw = std::fs::read(&yuv).unwrap();
            assert_eq!(raw[..y.len()], y[..]);
        }
    }

    #[test]
    fn ramp_ac_matches_ffmpeg() {
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut y = vec![0u8; 64 * 64];
        for row in 0..64 {
            for col in 0..64 {
                y[row * 64 + col] = u8::try_from(col * 3).unwrap_or(0);
            }
        }
        let picture =
            Yuv420p::try_new(64, 64, y.clone(), vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        let input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let packets = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let frames = reveal(&mut decoder, &packets[0]);
        assert_eq!(frames.len(), 1);
        let got = frames[0].picture.y();
        let left: u32 = (0..64).map(|row| u32::from(got[row * 64])).sum::<u32>() / 64;
        let right: u32 = (0..64)
            .map(|row| u32::from(got[row * 64 + 63]))
            .sum::<u32>()
            / 64;
        assert!(
            left + 100 < right,
            "ramp did not rise, left {left} right {right}"
        );
        if let Some(ffmpeg) = ffmpeg() {
            let dir = std::env::temp_dir().join("cutlass-h264-enc-ramp");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let coded = dir.join("ramp.h264");
            let yuv = dir.join("ramp.yuv");
            std::fs::write(&coded, &packets[0].data).unwrap();
            let decoded = std::process::Command::new(ffmpeg)
                .args(["-y", "-i"])
                .arg(&coded)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .status()
                .unwrap();
            assert!(decoded.success(), "ffmpeg rejected the ramp");
            let raw = std::fs::read(&yuv).unwrap();
            assert_eq!(&raw[..got.len()], got);
        }
    }

    #[test]
    fn chroma_ramp_matches_ffmpeg() {
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut u = vec![0u8; 32 * 32];
        for row in 0..32 {
            for col in 0..32 {
                u[row * 32 + col] = u8::try_from(col * 6).unwrap_or(0);
            }
        }
        let picture =
            Yuv420p::try_new(64, 64, vec![128; 64 * 64], u.clone(), vec![128; 32 * 32]).unwrap();
        let input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let packets = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let frames = reveal(&mut decoder, &packets[0]);
        assert_eq!(frames.len(), 1);
        let got = frames[0].picture.u();
        let left: u32 = (0..32).map(|row| u32::from(got[row * 32])).sum::<u32>() / 32;
        let right: u32 = (0..32)
            .map(|row| u32::from(got[row * 32 + 31]))
            .sum::<u32>()
            / 32;
        assert!(
            left + 80 < right,
            "chroma ramp did not rise, left {left} right {right}"
        );
        if let Some(ffmpeg) = ffmpeg() {
            let dir = std::env::temp_dir().join("cutlass-h264-enc-chroma");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let coded = dir.join("chroma.h264");
            let yuv = dir.join("chroma.yuv");
            std::fs::write(&coded, &packets[0].data).unwrap();
            let decoded = std::process::Command::new(ffmpeg)
                .args(["-y", "-i"])
                .arg(&coded)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .status()
                .unwrap();
            assert!(decoded.success(), "ffmpeg rejected the chroma ramp");
            let raw = std::fs::read(&yuv).unwrap();
            let y_len = frames[0].picture.y().len();
            let u_len = got.len();
            assert_eq!(&raw[..y_len], frames[0].picture.y());
            assert_eq!(&raw[y_len..y_len + u_len], got);
            assert_eq!(&raw[y_len + u_len..], frames[0].picture.v());
        }
    }

    #[test]
    fn repeated_constant_picture_is_a_p_skip() {
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let picture = Yuv420p::solid(64, 64, 128, 128, 128).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let second_nals = crate::nal::access_unit(&second[0].data, 0).unwrap();
        assert!(
            second_nals.iter().any(|nal| nal.kind == 1),
            "a repeated constant picture stays intra"
        );
        let mut decoder = H264Decoder::open(&params).unwrap();
        let a = reveal(&mut decoder, &first[0]);
        let b = reveal(&mut decoder, &second[0]);
        assert_eq!(a.len(), 1);
        assert_eq!(b.len(), 1);
        assert!(b[0].picture.y().iter().all(|sample| *sample == 128));
        assert!(b[0].picture.u().iter().all(|sample| *sample == 128));
        assert!(b[0].picture.v().iter().all(|sample| *sample == 128));
        let mut ramp = vec![0u8; 64 * 64];
        for row in 0..64 {
            for col in 0..64 {
                ramp[row * 64 + col] = u8::try_from(col * 3).unwrap_or(0);
            }
        }
        let ramp_pic =
            Yuv420p::try_new(64, 64, ramp, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        input.picture = ramp_pic.clone();
        input.force_keyframe = false;
        input.pts = 2;
        let _ = settle(&mut encoder, &input);
        input.pts = 3;
        let again = settle(&mut encoder, &input);
        let again_nals = crate::nal::access_unit(&again[0].data, 0).unwrap();
        assert!(
            again_nals.iter().any(|nal| nal.kind == 1),
            "a repeated ramp stays an intra picture"
        );
        if let Some(ffmpeg) = ffmpeg() {
            let dir = std::env::temp_dir().join("cutlass-h264-enc-pskip");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let coded = dir.join("skip.h264");
            let yuv = dir.join("skip.yuv");
            let mut bytes = first[0].data.clone();
            bytes.extend_from_slice(&second[0].data);
            std::fs::write(&coded, &bytes).unwrap();
            let decoded = std::process::Command::new(ffmpeg)
                .args(["-y", "-i"])
                .arg(&coded)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .status()
                .unwrap();
            assert!(decoded.success(), "ffmpeg rejected the P skip");
            let raw = std::fs::read(&yuv).unwrap();
            assert_eq!(raw.len(), 64 * 64 * 3 / 2 * 2);
            assert!(raw.iter().all(|sample| *sample == 128));
        }
    }

    #[test]
    fn reconstructed_picture_is_a_p_skip() {
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut y = vec![0u8; 64 * 64];
        for row in 0..64 {
            for col in 0..64 {
                y[row * 64 + col] = u8::try_from(col * 3).unwrap_or(0);
            }
        }
        let picture = Yuv420p::try_new(64, 64, y, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let decoded = reveal(&mut decoder, &first[0]);
        let again = Yuv420p::try_new(
            64,
            64,
            decoded[0].picture.y().to_vec(),
            decoded[0].picture.u().to_vec(),
            decoded[0].picture.v().to_vec(),
        )
        .unwrap();
        input.picture = again;
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let nals = crate::nal::access_unit(&second[0].data, 0).unwrap();
        assert!(
            nals.iter().any(|nal| nal.kind == 1),
            "the reconstructed picture is coded again"
        );
        let frames = reveal(&mut decoder, &second[0]);
        assert_eq!(frames[0].picture.y(), decoded[0].picture.y());
        assert_eq!(frames[0].picture.u(), decoded[0].picture.u());
        assert_eq!(frames[0].picture.v(), decoded[0].picture.v());
    }

    #[test]
    fn changed_picture_is_a_p_residual() {
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut input = VideoInput {
            picture: Yuv420p::solid(64, 64, 128, 128, 128).unwrap(),
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        input.picture = Yuv420p::solid(64, 64, 180, 128, 128).unwrap();
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let nals = crate::nal::access_unit(&second[0].data, 0).unwrap();
        assert!(
            nals.iter().any(|nal| nal.kind == 1),
            "a changed picture stays intra"
        );
        let mut decoder = H264Decoder::open(&params).unwrap();
        let _ = reveal(&mut decoder, &first[0]);
        let frames = reveal(&mut decoder, &second[0]);
        assert_eq!(frames.len(), 1);
        let y = frames[0].picture.y();
        let mean = y.iter().map(|sample| u32::from(*sample)).sum::<u32>() / y.len() as u32;
        assert!(
            mean > 150,
            "the residual stayed near the reference, mean {mean}"
        );
        if let Some(ffmpeg) = ffmpeg() {
            let dir = std::env::temp_dir().join("cutlass-h264-enc-pres");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let coded = dir.join("pres.h264");
            let yuv = dir.join("pres.yuv");
            let mut bytes = first[0].data.clone();
            bytes.extend_from_slice(&second[0].data);
            std::fs::write(&coded, &bytes).unwrap();
            let decoded = std::process::Command::new(ffmpeg)
                .args(["-y", "-i"])
                .arg(&coded)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .status()
                .unwrap();
            assert!(decoded.success(), "ffmpeg rejected the P residual");
            let raw = std::fs::read(&yuv).unwrap();
            let frame = 64 * 64 * 3 / 2;
            assert_eq!(&raw[frame..frame + y.len()], y);
        }
    }

    #[test]
    fn repeated_ramp_residual_matches_ffmpeg() {
        let Some(ffmpeg) = ffmpeg() else {
            return;
        };
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut y = vec![0u8; 64 * 64];
        for row in 0..64 {
            for col in 0..64 {
                y[row * 64 + col] = u8::try_from(col * 3).unwrap_or(0);
            }
        }
        let picture = Yuv420p::try_new(64, 64, y, vec![40; 32 * 32], vec![200; 32 * 32]).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let _ = reveal(&mut decoder, &first[0]);
        let frames = reveal(&mut decoder, &second[0]);
        let dir = std::env::temp_dir().join("cutlass-h264-enc-pramp");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("pramp.h264");
        let yuv = dir.join("pramp.yuv");
        let mut bytes = first[0].data.clone();
        bytes.extend_from_slice(&second[0].data);
        std::fs::write(&coded, &bytes).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status()
            .unwrap();
        assert!(decoded.success(), "ffmpeg rejected the ramp residual");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 64 * 64 * 3 / 2;
        let got = &raw[frame..frame * 2];
        assert_eq!(&got[..frames[0].picture.y().len()], frames[0].picture.y());
        let u_at = frames[0].picture.y().len();
        let u_len = frames[0].picture.u().len();
        assert_eq!(&got[u_at..u_at + u_len], frames[0].picture.u());
        assert_eq!(&got[u_at + u_len..], frames[0].picture.v());
    }

    #[test]
    fn shifted_texture_matches_ffmpeg() {
        let Some(ffmpeg) = ffmpeg() else {
            return;
        };
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut y = vec![0u8; 64 * 64];
        for row in 0..64 {
            for col in 0..64 {
                y[row * 64 + col] =
                    u8::try_from((row * 13 + col * 7).wrapping_mul(17) & 255).unwrap_or(0);
            }
        }
        let picture =
            Yuv420p::try_new(64, 64, y.clone(), vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        let mut shifted = vec![0u8; 64 * 64];
        for row in 0..64usize {
            for col in 0..64usize {
                let from = col.saturating_sub(4);
                shifted[row * 64 + col] = y[row * 64 + from];
            }
        }
        input.picture =
            Yuv420p::try_new(64, 64, shifted, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let opened = reveal(&mut decoder, &first[0]);
        let frames = reveal(&mut decoder, &second[0]);
        assert_eq!(frames.len(), 1);
        let recon = opened[0].picture.y();
        let got = frames[0].picture.y();
        let mut moved = 0i32;
        let mut still = 0i32;
        for row in 0..64usize {
            for col in 0..64usize {
                let from = col.saturating_sub(4);
                moved += i32::from(got[row * 64 + col].abs_diff(recon[row * 64 + from]));
                still += i32::from(got[row * 64 + col].abs_diff(recon[row * 64 + col]));
            }
        }
        assert!(
            moved + 64 * 8 < still,
            "motion did not follow the shift, moved {moved} still {still}"
        );
        let dir = std::env::temp_dir().join("cutlass-h264-enc-shift");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("shift.h264");
        let yuv = dir.join("shift.yuv");
        let mut bytes = first[0].data.clone();
        bytes.extend_from_slice(&second[0].data);
        std::fs::write(&coded, &bytes).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status()
            .unwrap();
        assert!(decoded.success(), "ffmpeg rejected the shifted picture");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 64 * 64 * 3 / 2;
        let second_raw = &raw[frame..frame * 2];
        assert_eq!(&second_raw[..got.len()], got);
        let u_at = got.len();
        let u_len = frames[0].picture.u().len();
        assert_eq!(&second_raw[u_at..u_at + u_len], frames[0].picture.u());
        assert_eq!(&second_raw[u_at + u_len..], frames[0].picture.v());
    }

    #[test]
    fn half_pixel_shift_matches_ffmpeg() {
        let Some(ffmpeg) = ffmpeg() else {
            return;
        };
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut y = vec![0u8; 64 * 64];
        for row in 0..64usize {
            for col in 0..64usize {
                y[row * 64 + col] =
                    u8::try_from((row * 13 + col * 7).wrapping_mul(17) & 255).unwrap_or(0);
            }
        }
        let picture =
            Yuv420p::try_new(64, 64, y.clone(), vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        let mut shifted = vec![0u8; 64 * 64];
        for row in 0..64usize {
            for col in 0..64usize {
                let left = y[row * 64 + col.saturating_sub(1)];
                shifted[row * 64 + col] =
                    u8::try_from((u16::from(y[row * 64 + col]) + u16::from(left)).div_ceil(2))
                        .unwrap_or(0);
            }
        }
        input.picture =
            Yuv420p::try_new(64, 64, shifted, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let opened = reveal(&mut decoder, &first[0]);
        let frames = reveal(&mut decoder, &second[0]);
        let recon = opened[0].picture.y();
        let got = frames[0].picture.y();
        let mut half = 0i32;
        let mut still = 0i32;
        for row in 0..64usize {
            for col in 0..64usize {
                let left = recon[row * 64 + col.saturating_sub(1)];
                let between =
                    u8::try_from((u16::from(recon[row * 64 + col]) + u16::from(left)).div_ceil(2))
                        .unwrap_or(0);
                half += i32::from(got[row * 64 + col].abs_diff(between));
                still += i32::from(got[row * 64 + col].abs_diff(recon[row * 64 + col]));
            }
        }
        assert!(
            half + 64 * 4 < still,
            "half-pixel motion did not win, half {half} still {still}"
        );
        let dir = std::env::temp_dir().join("cutlass-h264-enc-half");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("half.h264");
        let yuv = dir.join("half.yuv");
        let mut bytes = first[0].data.clone();
        bytes.extend_from_slice(&second[0].data);
        std::fs::write(&coded, &bytes).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status()
            .unwrap();
        assert!(decoded.success(), "ffmpeg rejected the half-pixel picture");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 64 * 64 * 3 / 2;
        let second_raw = &raw[frame..frame * 2];
        assert_eq!(&second_raw[..got.len()], got);
    }

    #[test]
    fn split_partition_matches_ffmpeg() {
        let Some(ffmpeg) = ffmpeg() else {
            return;
        };
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut y = vec![0u8; 64 * 64];
        for row in 0..64usize {
            for col in 0..64usize {
                y[row * 64 + col] =
                    u8::try_from((row * 13 + col * 7).wrapping_mul(17) & 255).unwrap_or(0);
            }
        }
        let picture =
            Yuv420p::try_new(64, 64, y.clone(), vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        let mut shifted = vec![0u8; 64 * 64];
        for row in 0..64usize {
            let band = row % 16;
            for col in 0..64usize {
                let from = if band < 8 {
                    col.saturating_sub(8)
                } else {
                    (col + 8).min(63)
                };
                shifted[row * 64 + col] = y[row * 64 + from];
            }
        }
        input.picture =
            Yuv420p::try_new(64, 64, shifted, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let opened = reveal(&mut decoder, &first[0]);
        let frames = reveal(&mut decoder, &second[0]);
        let recon = opened[0].picture.y();
        let got = frames[0].picture.y();
        let mut split = 0i32;
        let mut still = 0i32;
        for row in 0..64usize {
            let band = row % 16;
            for col in 0..64usize {
                let from = if band < 8 {
                    col.saturating_sub(8)
                } else {
                    (col + 8).min(63)
                };
                split += i32::from(got[row * 64 + col].abs_diff(recon[row * 64 + from]));
                still += i32::from(got[row * 64 + col].abs_diff(recon[row * 64 + col]));
            }
        }
        assert!(
            split + 64 * 16 < still,
            "split motion did not win, split {split} still {still}"
        );
        let dir = std::env::temp_dir().join("cutlass-h264-enc-split");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("split.h264");
        let yuv = dir.join("split.yuv");
        let mut bytes = first[0].data.clone();
        bytes.extend_from_slice(&second[0].data);
        std::fs::write(&coded, &bytes).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status()
            .unwrap();
        assert!(decoded.success(), "ffmpeg rejected the split picture");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 64 * 64 * 3 / 2;
        let second_raw = &raw[frame..frame * 2];
        assert_eq!(&second_raw[..got.len()], got);
        let u_at = got.len();
        let u_len = frames[0].picture.u().len();
        assert_eq!(&second_raw[u_at..u_at + u_len], frames[0].picture.u());
        assert_eq!(&second_raw[u_at + u_len..], frames[0].picture.v());
    }

    #[test]
    fn vertical_split_matches_ffmpeg() {
        let Some(ffmpeg) = ffmpeg() else {
            return;
        };
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut y = vec![0u8; 64 * 64];
        for row in 0..64usize {
            for col in 0..64usize {
                y[row * 64 + col] =
                    u8::try_from((row * 13 + col * 7).wrapping_mul(17) & 255).unwrap_or(0);
            }
        }
        let picture =
            Yuv420p::try_new(64, 64, y.clone(), vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        let mut shifted = vec![0u8; 64 * 64];
        for row in 0..64usize {
            for col in 0..64usize {
                let band = col % 16;
                let from_col = if band < 8 {
                    col.saturating_sub(8)
                } else {
                    (col + 8).min(63)
                };
                let from_row = if band < 8 {
                    row.saturating_sub(4)
                } else {
                    (row + 4).min(63)
                };
                shifted[row * 64 + col] = y[from_row * 64 + from_col];
            }
        }
        input.picture =
            Yuv420p::try_new(64, 64, shifted, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let opened = reveal(&mut decoder, &first[0]);
        let frames = reveal(&mut decoder, &second[0]);
        let recon = opened[0].picture.y();
        let got = frames[0].picture.y();
        let mut split = 0i32;
        let mut still = 0i32;
        for row in 0..64usize {
            for col in 0..64usize {
                let band = col % 16;
                let from_col = if band < 8 {
                    col.saturating_sub(8)
                } else {
                    (col + 8).min(63)
                };
                let from_row = if band < 8 {
                    row.saturating_sub(4)
                } else {
                    (row + 4).min(63)
                };
                split += i32::from(got[row * 64 + col].abs_diff(recon[from_row * 64 + from_col]));
                still += i32::from(got[row * 64 + col].abs_diff(recon[row * 64 + col]));
            }
        }
        assert!(
            split + 64 * 16 < still,
            "vertical split did not win, split {split} still {still}"
        );
        let dir = std::env::temp_dir().join("cutlass-h264-enc-vsplit");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("vsplit.h264");
        let yuv = dir.join("vsplit.yuv");
        let mut bytes = first[0].data.clone();
        bytes.extend_from_slice(&second[0].data);
        std::fs::write(&coded, &bytes).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status()
            .unwrap();
        assert!(decoded.success(), "ffmpeg rejected the vertical split");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 64 * 64 * 3 / 2;
        assert_eq!(&raw[frame..frame + got.len()], got);
    }

    #[test]
    fn quadrant_blocks_match_ffmpeg() {
        let Some(ffmpeg) = ffmpeg() else {
            return;
        };
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut y = vec![0u8; 64 * 64];
        for row in 0..64usize {
            for col in 0..64usize {
                y[row * 64 + col] =
                    u8::try_from((row * 13 + col * 7).wrapping_mul(17) & 255).unwrap_or(0);
            }
        }
        let picture =
            Yuv420p::try_new(64, 64, y.clone(), vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        let mut input = VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        let first = settle(&mut encoder, &input);
        let mut shifted = vec![0u8; 64 * 64];
        for row in 0..64usize {
            for col in 0..64usize {
                let (from_row, from_col) = quadrant_source(row, col);
                shifted[row * 64 + col] = y[from_row * 64 + from_col];
            }
        }
        input.picture =
            Yuv420p::try_new(64, 64, shifted, vec![128; 32 * 32], vec![128; 32 * 32]).unwrap();
        input.force_keyframe = false;
        input.pts = 1;
        let second = settle(&mut encoder, &input);
        let mut decoder = H264Decoder::open(&params).unwrap();
        let opened = reveal(&mut decoder, &first[0]);
        let frames = reveal(&mut decoder, &second[0]);
        let recon = opened[0].picture.y();
        let got = frames[0].picture.y();
        let mut split = 0i32;
        let mut still = 0i32;
        for row in 0..64usize {
            for col in 0..64usize {
                let (from_row, from_col) = quadrant_source(row, col);
                split += i32::from(got[row * 64 + col].abs_diff(recon[from_row * 64 + from_col]));
                still += i32::from(got[row * 64 + col].abs_diff(recon[row * 64 + col]));
            }
        }
        assert!(
            split + 64 * 16 < still,
            "8x8 blocks did not win, split {split} still {still}"
        );
        let dir = std::env::temp_dir().join("cutlass-h264-enc-quad");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("quad.h264");
        let yuv = dir.join("quad.yuv");
        let mut bytes = first[0].data.clone();
        bytes.extend_from_slice(&second[0].data);
        std::fs::write(&coded, &bytes).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status()
            .unwrap();
        assert!(decoded.success(), "ffmpeg rejected the 8x8 picture");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 64 * 64 * 3 / 2;
        assert_eq!(&raw[frame..frame + got.len()], got);
    }

    fn quadrant_source(row: usize, col: usize) -> (usize, usize) {
        let top = row % 16 < 8;
        let left = col % 16 < 8;
        if top && left {
            (row, col.saturating_sub(6))
        } else if top {
            (row, (col + 6).min(63))
        } else if left {
            (row.saturating_sub(6), col)
        } else {
            ((row + 6).min(63), col)
        }
    }

    #[test]
    fn b_frame_comes_out_in_display_order() {
        let Some(ffmpeg) = ffmpeg() else {
            return;
        };
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut packets = Vec::new();
        for (index, luma) in [40u8, 80, 120].into_iter().enumerate() {
            let input = VideoInput {
                picture: Yuv420p::solid(64, 64, luma, 128, 128).unwrap(),
                pts: index as i64,
                duration: 1,
                timescale: 30,
                force_keyframe: index == 0,
            };
            packets.extend(encoder.push(&input).unwrap());
        }
        packets.extend(encoder.drain().unwrap());
        assert_eq!(packets.len(), 3, "idr, p, and b");
        let mut decoder = H264Decoder::open(&params).unwrap();
        let mut shown = Vec::new();
        for packet in &packets {
            shown.extend(decoder.push(packet).unwrap());
        }
        shown.extend(decoder.drain().unwrap());
        assert_eq!(shown.len(), 3);
        let mean = |picture: &Yuv420p| {
            let y = picture.y();
            y.iter().map(|sample| u32::from(*sample)).sum::<u32>() / y.len() as u32
        };
        assert!((mean(&shown[0].picture) as i32 - 40).abs() <= 8);
        assert!((mean(&shown[1].picture) as i32 - 80).abs() <= 8);
        assert!((mean(&shown[2].picture) as i32 - 120).abs() <= 8);
        assert_eq!(shown[0].pts, 0);
        assert_eq!(shown[1].pts, 1);
        assert_eq!(shown[2].pts, 2);
        let dir = std::env::temp_dir().join("cutlass-h264-enc-b");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("b.h264");
        let yuv = dir.join("b.yuv");
        let mut bytes = Vec::new();
        for packet in &packets {
            bytes.extend_from_slice(&packet.data);
        }
        std::fs::write(&coded, &bytes).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status()
            .unwrap();
        assert!(decoded.success(), "ffmpeg rejected the b frame");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 64 * 64 * 3 / 2;
        for (index, picture) in shown.iter().enumerate() {
            let start = index * frame;
            assert_eq!(
                &raw[start..start + picture.picture.y().len()],
                picture.picture.y()
            );
        }
    }

    #[test]
    fn testsrc2_meets_the_luma_and_rate_gates() {
        let Some(report) = encode_source(synthetic_testsrc2(), 320, 240, 500_000, 60) else {
            return;
        };
        assert!(
            report.psnr >= 30.0,
            "testsrc2 luma PSNR {:.2} dB",
            report.psnr
        );
        let target = 500_000usize * 2;
        assert!(
            report.bits >= target * 3 / 4 && report.bits <= target * 5 / 4,
            "testsrc2 payload {} bits, wanted {}..={}",
            report.bits,
            target * 3 / 4,
            target * 5 / 4
        );
    }

    #[test]
    fn natural_clip_meets_the_luma_gate() {
        let Some(source) = natural_clip() else {
            return;
        };
        let Some(report) = encode_source(Some(source), 640, 360, 800_000, 30) else {
            return;
        };
        assert!(
            report.psnr >= 28.0,
            "natural luma PSNR {:.2} dB",
            report.psnr
        );
        let target = 800_000usize;
        assert!(
            report.bits >= target * 3 / 4 && report.bits <= target * 5 / 4,
            "natural payload {} bits, wanted {}..={}",
            report.bits,
            target * 3 / 4,
            target * 5 / 4
        );
    }

    struct RateReport {
        bits: usize,
        psnr: f64,
    }

    fn synthetic_testsrc2() -> Option<Vec<u8>> {
        let ffmpeg = ffmpeg()?;
        let dir = std::env::temp_dir().join("cutlass-h264-enc-psnr-src");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let yuv = dir.join("testsrc2.yuv");
        let made = std::process::Command::new(ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x240:rate=30",
                "-frames:v",
                "60",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&yuv)
            .output()
            .unwrap();
        assert!(made.status.success(), "ffmpeg did not make testsrc2");
        Some(std::fs::read(yuv).unwrap())
    }

    fn natural_clip() -> Option<Vec<u8>> {
        let ffmpeg = ffmpeg()?;
        let root =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../local-files");
        let preferred = root.join("IMG_8146.MP4");
        let source = if preferred.is_file() {
            preferred
        } else {
            let alt = root.join("7150172-hd_720_1280_50fps.mp4");
            if alt.is_file() {
                alt
            } else {
                return None;
            }
        };
        let dir = std::env::temp_dir().join("cutlass-h264-enc-psnr-natural");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let yuv = dir.join("natural.yuv");
        let made = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&source)
            .args([
                "-vf",
                "scale=640:360",
                "-frames:v",
                "30",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&yuv)
            .output()
            .unwrap();
        assert!(
            made.status.success(),
            "ffmpeg did not scale the natural clip"
        );
        Some(std::fs::read(yuv).unwrap())
    }

    fn encode_source(
        raw: Option<Vec<u8>>,
        width: u32,
        height: u32,
        bitrate: u32,
        frames: usize,
    ) -> Option<RateReport> {
        let raw = raw?;
        let ffmpeg = ffmpeg()?;
        let y_size = (width as usize).saturating_mul(height as usize);
        let c_size = y_size / 4;
        let frame = y_size + c_size * 2;
        assert!(raw.len() >= frame * frames, "source {}", raw.len());
        let mut params = CodecParams::video(CodecId::H264, width, height);
        params.nal_length_size = 0;
        params.bitrate = bitrate;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut packets = Vec::new();
        for n in 0..frames {
            let start = n * frame;
            let plane = &raw[start..start + frame];
            let picture = Yuv420p::try_new(
                width,
                height,
                plane[..y_size].to_vec(),
                plane[y_size..y_size + c_size].to_vec(),
                plane[y_size + c_size..].to_vec(),
            )
            .unwrap();
            let input = VideoInput {
                picture,
                pts: i64::try_from(n).unwrap_or(0),
                duration: 1,
                timescale: 30,
                force_keyframe: n == 0,
            };
            packets.extend(encoder.push(&input).unwrap());
        }
        packets.extend(encoder.drain().unwrap());
        let mut coded = Vec::new();
        for packet in &packets {
            coded.extend_from_slice(&packet.data);
        }
        let dir = std::env::temp_dir().join(format!("cutlass-h264-enc-psnr-{width}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("coded.h264");
        let yuv = dir.join("decoded.yuv");
        std::fs::write(&path, &coded).unwrap();
        let decoded = std::process::Command::new(ffmpeg)
            .args(["-y", "-i"])
            .arg(&path)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .output()
            .unwrap();
        assert!(decoded.status.success(), "ffmpeg rejected the encoded clip");
        let got = std::fs::read(yuv).unwrap();
        assert_eq!(got.len(), frame * frames, "decoded {}", got.len());
        let mut err = 0f64;
        for n in 0..frames {
            let src = &raw[n * frame..n * frame + y_size];
            let dec = &got[n * frame..n * frame + y_size];
            for (a, b) in src.iter().zip(dec.iter()) {
                let delta = f64::from(*a) - f64::from(*b);
                err += delta * delta;
            }
        }
        let samples = (y_size * frames) as f64;
        let psnr = if err == 0.0 {
            100.0
        } else {
            10.0 * (255.0 * 255.0 * samples / err).log10()
        };
        Some(RateReport {
            bits: coded.len().saturating_mul(8),
            psnr,
        })
    }

    /// A scrolling texture, so motion vectors reach below the picture into
    /// the last macroblock row's padding.
    fn scrolling_frames(width: u32, height: u32, frames: u32) -> Vec<Yuv420p> {
        let texture = |x: u32, y: i64, scale: f64| {
            let (x, y) = (f64::from(x), y as f64);
            let wave = (x * 0.31 * scale + y * 0.23 * scale).sin() * 50.0
                + (x * 0.07 * scale - y * 0.11 * scale).cos() * 40.0;
            (128.0 + wave).round().clamp(16.0, 235.0) as u8
        };
        (0..frames)
            .map(|t| {
                let shift = i64::from(t) * 3;
                let y = (0..height)
                    .flat_map(|row| (0..width).map(move |col| (col, row)))
                    .map(|(col, row)| texture(col + t, i64::from(row) + shift, 1.0))
                    .collect();
                let chroma = |phase: u32| -> Vec<u8> {
                    (0..height / 2)
                        .flat_map(|row| (0..width / 2).map(move |col| (col, row)))
                        .map(|(col, row)| texture(col + phase + t, i64::from(row) + shift / 2, 2.0))
                        .collect()
                };
                Yuv420p::try_new(width, height, y, chroma(0), chroma(17)).unwrap()
            })
            .collect()
    }

    fn psnr(src: &[u8], got: &[u8]) -> f64 {
        let err: f64 = src
            .iter()
            .zip(got)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum();
        if err == 0.0 {
            return 100.0;
        }
        10.0 * (255.0 * 255.0 * src.len() as f64 / err).log10()
    }

    /// The bottom 24 rows, the last macroblock row and a half when the height
    /// is not a multiple of 16, decode as cleanly as the rest of the picture,
    /// in this crate's decoder and in FFmpeg. The encoder once predicted from
    /// the cropped reconstruction while decoders predict from the whole
    /// macroblocks, so motion reaching below the crop drifted.
    #[test]
    fn bottom_rows_survive_a_partial_macroblock_row() {
        for (width, height) in [(96u32, 72u32), (96, 80), (88, 72)] {
            let frames = scrolling_frames(width, height, 24);
            let mut params = CodecParams::video(CodecId::H264, width, height);
            params.nal_length_size = 0;
            params.bitrate = 400_000;
            let mut encoder = H264Encoder::open(&params).unwrap();
            let mut decoder = H264Decoder::open(&params).unwrap();
            let mut packets = Vec::new();
            for (n, picture) in frames.iter().enumerate() {
                let input = VideoInput {
                    picture: picture.clone(),
                    pts: n as i64,
                    duration: 1,
                    timescale: 25,
                    force_keyframe: n == 0,
                };
                packets.extend(encoder.push(&input).unwrap());
            }
            packets.extend(encoder.drain().unwrap());
            let mut shown = Vec::new();
            for packet in &packets {
                shown.extend(decoder.push(packet).unwrap());
            }
            shown.extend(decoder.drain().unwrap());
            assert_eq!(shown.len(), frames.len(), "height {height}");
            let rows = 24usize;
            let w = width as usize;
            let h = height as usize;
            for (n, (src, out)) in frames.iter().zip(&shown).enumerate() {
                let got = &out.picture;
                let luma_top = psnr(&src.y()[..w * (h - rows)], &got.y()[..w * (h - rows)]);
                let luma = psnr(&src.y()[w * (h - rows)..], &got.y()[w * (h - rows)..]);
                let cut = (w / 2) * (h - rows) / 2;
                let u = psnr(&src.u()[cut..], &got.u()[cut..]);
                let v = psnr(&src.v()[cut..], &got.v()[cut..]);
                // Broken, the bottom fell to 20 dB luma and 18 dB chroma.
                assert!(
                    luma >= 35.0 && u >= 28.0 && v >= 28.0 && luma_top >= 35.0,
                    "{width}x{height} frame {n}: bottom rows luma {luma:.1} dB \
                     (top {luma_top:.1}), cb {u:.1}, cr {v:.1}"
                );
            }
            let Some(ffmpeg) = ffmpeg() else {
                continue;
            };
            let dir = std::env::temp_dir().join(format!("cutlass-h264-enc-crop-{width}x{height}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let coded = dir.join("crop.h264");
            let yuv = dir.join("crop.yuv");
            let bytes: Vec<u8> = packets
                .iter()
                .flat_map(|p| p.data.iter().copied())
                .collect();
            std::fs::write(&coded, &bytes).unwrap();
            let decoded = std::process::Command::new(ffmpeg)
                .args(["-y", "-i"])
                .arg(&coded)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .output()
                .unwrap();
            assert!(decoded.status.success(), "ffmpeg rejected {width}x{height}");
            let raw = std::fs::read(&yuv).unwrap();
            let size = w * h * 3 / 2;
            assert_eq!(raw.len(), size * shown.len());
            for (n, out) in shown.iter().enumerate() {
                let picture = &out.picture;
                let ours = [picture.y(), picture.u(), picture.v()].concat();
                assert!(
                    raw[n * size..(n + 1) * size] == ours[..],
                    "{width}x{height} frame {n}: ffmpeg decodes differently"
                );
            }
        }
    }

    #[test]
    fn encoder_rejects_a_bad_configuration() {
        for params in [
            CodecParams::video(CodecId::H264, 0, 16),
            CodecParams::video(CodecId::H264, 4097, 16),
            CodecParams::video(CodecId::H264, 3000, 3000),
            CodecParams::video(CodecId::H264, 15, 16),
            CodecParams::video(CodecId::Aac, 16, 16),
        ] {
            assert!(H264Encoder::open(&params).is_err());
        }
        let mut sized = CodecParams::video(CodecId::H264, 16, 16);
        sized.nal_length_size = 1;
        assert!(H264Encoder::open(&sized).is_err());

        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let wrong_size = VideoInput {
            picture: Yuv420p::solid(32, 16, 1, 2, 3).unwrap(),
            pts: 0,
            duration: 1,
            timescale: 30,
            force_keyframe: true,
        };
        assert!(encoder.push(&wrong_size).is_err());
        let bad_time = VideoInput {
            picture: Yuv420p::solid(16, 16, 1, 2, 3).unwrap(),
            pts: 0,
            duration: 1,
            timescale: 0,
            force_keyframe: true,
        };
        assert!(encoder.push(&bad_time).is_err());
        let ok = VideoInput {
            timescale: 30,
            ..bad_time
        };
        assert!(!encoder.push(&ok).unwrap().is_empty());
    }

    /// Two minutes of small encodes and rejected configurations.
    /// `cargo test -p cutlass-h264 --release --lib -- --ignored
    /// bounded_encoder_campaign --nocapture` records the run.
    #[test]
    #[ignore]
    fn bounded_encoder_campaign() {
        let started = std::time::Instant::now();
        let mut state = 0xBEEF_4201u32;
        let mut encoded = 0u64;
        let mut rejected = 0u64;
        let mut decoded = 0u64;
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let mut decoder = H264Decoder::open(&params).unwrap();
        while started.elapsed() < std::time::Duration::from_secs(120) {
            let roll = next_u32(&mut state) % 5;
            if roll == 0 {
                let mut trial = CodecParams::video(
                    CodecId::H264,
                    next_u32(&mut state) % 5_000,
                    next_u32(&mut state) % 5_000,
                );
                trial.nal_length_size = u8::try_from(next_u32(&mut state) % 5).unwrap_or(0);
                if H264Encoder::open(&trial).is_err() {
                    rejected += 1;
                }
                continue;
            }
            let n = next_u32(&mut state);
            let y = u8::try_from(n & 0xFF).unwrap_or(0);
            let u = u8::try_from((n >> 8) & 0xFF).unwrap_or(0);
            let v = u8::try_from((n >> 16) & 0xFF).unwrap_or(0);
            let input = VideoInput {
                picture: Yuv420p::solid(16, 16, y, u, v).unwrap(),
                pts: i64::try_from(encoded).unwrap_or(0),
                duration: 1,
                timescale: 30,
                force_keyframe: encoded == 0,
            };
            let packets = encoder.push(&input).unwrap();
            for packet in packets {
                decoder.push(&packet).unwrap();
                decoded += 1;
            }
            encoded += 1;
        }
        let _ = encoder.drain().unwrap();
        eprintln!("h264 encoder campaign encoded={encoded} rejected={rejected} decoded={decoded}");
        assert!(encoded > 10, "{encoded}");
        assert!(rejected > 0, "{rejected}");
    }

    fn next_u32(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn gray_planes() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (vec![128; 64 * 64], vec![128; 32 * 32], vec![128; 32 * 32])
    }

    fn ffmpeg() -> Option<String> {
        [
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
            "ffmpeg",
        ]
        .into_iter()
        .find(|path| {
            std::process::Command::new(path)
                .arg("-version")
                .output()
                .is_ok()
        })
        .map(str::to_string)
    }

    /// Encode `frames` at `duration` over `timescale` a frame, Annex B.
    fn encode_frames(
        encoder: &mut H264Encoder,
        frames: &[Yuv420p],
        duration: i64,
        timescale: u32,
    ) -> Vec<Packet> {
        let mut packets = Vec::new();
        for (index, picture) in frames.iter().enumerate() {
            let input = VideoInput {
                picture: picture.clone(),
                pts: index as i64 * duration.max(1),
                duration,
                timescale,
                force_keyframe: false,
            };
            packets.extend(encoder.push(&input).unwrap());
        }
        packets.extend(encoder.drain().unwrap());
        packets
    }

    fn annex_b(width: u32, height: u32) -> CodecParams {
        let mut params = CodecParams::video(CodecId::H264, width, height);
        params.nal_length_size = 0;
        params
    }

    /// The display index of each keyframe, in order.
    fn keyframes(packets: &[Packet], duration: i64) -> Vec<i64> {
        let mut keys: Vec<i64> = packets
            .iter()
            .filter(|packet| packet.keyframe)
            .map(|packet| packet.pts / duration.max(1))
            .collect();
        keys.sort_unstable();
        keys
    }

    fn nal_kinds(packet: &Packet) -> Vec<u8> {
        crate::nal::access_unit(&packet.data, 0)
            .unwrap()
            .iter()
            .map(|nal| nal.kind)
            .collect()
    }

    fn decode_all(params: &CodecParams, packets: &[Packet]) -> Vec<cutlass_decode::VideoOutput> {
        let mut decoder = H264Decoder::open(params).unwrap();
        let mut shown = Vec::new();
        for packet in packets {
            shown.extend(decoder.push(packet).unwrap());
        }
        shown.extend(decoder.drain().unwrap());
        shown
    }

    /// A second scene: drifting blocks, nothing like [`scrolling_frames`].
    fn block_frames(width: u32, height: u32, frames: u32) -> Vec<Yuv420p> {
        let cell = |x: u32, y: u32, t: u32, size: u32| {
            let (bx, by) = ((x + t) / size, (y + 2 * t) / size);
            let mut state = bx.wrapping_mul(2_654_435_761) ^ by.wrapping_mul(40_503);
            (next_u32(&mut state) >> 24).clamp(16, 235) as u8
        };
        (0..frames)
            .map(|t| {
                let y = (0..height)
                    .flat_map(|row| (0..width).map(move |col| cell(col, row, t, 12)))
                    .collect();
                let chroma = |salt: u32| -> Vec<u8> {
                    (0..height / 2)
                        .flat_map(|row| (0..width / 2).map(move |col| cell(col + salt, row, t, 6)))
                        .collect()
                };
                Yuv420p::try_new(width, height, y, chroma(31), chroma(77)).unwrap()
            })
            .collect()
    }

    /// Two seconds at 30 frames a second is 60 pictures. Each keyframe
    /// carries the parameter sets and no other picture does, and a decoder
    /// that starts at a keyframe shows what one that read the whole stream
    /// shows from there on.
    #[test]
    fn keyframes_come_at_the_interval() {
        let frames = scrolling_frames(96, 80, 125);
        let params = annex_b(96, 80);
        let mut encoder = H264Encoder::open(&params).unwrap();
        let packets = encode_frames(&mut encoder, &frames, 1, 30);
        assert_eq!(packets.len(), 125);
        assert_eq!(keyframes(&packets, 1), [0, 60, 120]);
        for packet in &packets {
            let kinds = nal_kinds(packet);
            if packet.keyframe {
                assert_eq!(kinds, [7, 8, 5], "pts {}", packet.pts);
            } else {
                assert_eq!(kinds, [1], "pts {}", packet.pts);
            }
        }
        let whole = decode_all(&params, &packets);
        assert_eq!(whole.len(), 125);
        for (index, shown) in whole.iter().enumerate() {
            assert_eq!(shown.pts, index as i64);
            let quality = psnr(frames[index].y(), shown.picture.y());
            assert!(quality >= 30.0, "picture {index}: {quality:.2} dB");
        }
        for start in [60usize, 120] {
            let at = packets
                .iter()
                .position(|packet| packet.pts == start as i64)
                .unwrap();
            assert!(
                packets[at..]
                    .iter()
                    .all(|packet| packet.pts >= start as i64)
            );
            let tail = decode_all(&params, &packets[at..]);
            assert_eq!(tail.len(), 125 - start);
            for (seeked, read) in tail.iter().zip(&whole[start..]) {
                assert_eq!(seeked.pts, read.pts);
                assert_eq!(seeked.picture, read.picture, "pts {}", read.pts);
            }
        }
    }

    /// The interval is time, not a picture count: half a second of
    /// 29.97 frames a second is 15 pictures. Zero turns the interval off.
    #[test]
    fn the_interval_follows_the_timescale_and_can_be_set() {
        let frames = scrolling_frames(96, 80, 50);
        let params = annex_b(96, 80);
        let mut encoder = H264Encoder::open(&params).unwrap();
        encoder.set_keyframe_interval(500);
        let packets = encode_frames(&mut encoder, &frames, 1001, 30_000);
        assert_eq!(keyframes(&packets, 1001), [0, 15, 30, 45]);

        encoder.reset();
        encoder.set_keyframe_interval(0);
        let packets = encode_frames(&mut encoder, &frames, 1001, 30_000);
        assert_eq!(keyframes(&packets, 1001), [0]);
        assert_eq!(decode_all(&params, &packets).len(), 50);
    }

    /// `force_keyframe` still codes an IDR picture, and the interval is
    /// counted from it.
    #[test]
    fn a_forced_keyframe_restarts_the_interval() {
        let frames = scrolling_frames(96, 80, 40);
        let params = annex_b(96, 80);
        let mut encoder = H264Encoder::open(&params).unwrap();
        encoder.set_keyframe_interval(500);
        let mut packets = Vec::new();
        for (index, picture) in frames.iter().enumerate() {
            let input = VideoInput {
                picture: picture.clone(),
                pts: index as i64,
                duration: 1,
                timescale: 30,
                force_keyframe: index == 7,
            };
            packets.extend(encoder.push(&input).unwrap());
        }
        packets.extend(encoder.drain().unwrap());
        assert_eq!(keyframes(&packets, 1), [0, 7, 22, 37]);
        assert_eq!(decode_all(&params, &packets).len(), 40);
    }

    /// A picture with no usable duration cannot be timed, so the interval
    /// falls back to a picture count: two seconds at 150 frames a second.
    #[test]
    fn a_zero_duration_still_gets_keyframes() {
        let params = annex_b(16, 16);
        let mut encoder = H264Encoder::open(&params).unwrap();
        let frames: Vec<Yuv420p> = (0..305u32)
            .map(|index| Yuv420p::solid(16, 16, 60 + (index % 2) as u8, 128, 128).unwrap())
            .collect();
        let mut packets = Vec::new();
        for (index, picture) in frames.iter().enumerate() {
            let input = VideoInput {
                picture: picture.clone(),
                pts: index as i64,
                duration: if index % 2 == 0 { 0 } else { -3 },
                timescale: 90_000,
                force_keyframe: false,
            };
            packets.extend(encoder.push(&input).unwrap());
        }
        packets.extend(encoder.drain().unwrap());
        assert_eq!(keyframes(&packets, 1), [0, 300]);
        // No frame rate to read: the level and the QP stay at the 30 guess.
        assert_eq!(encoder.extradata()[3], 10);
    }

    /// A cut is an IDR picture, whether the picture before it was held for
    /// a B picture (cut at an even index) or not (odd). Both scenes decode
    /// cleanly on each side of it.
    #[test]
    fn a_scene_cut_is_a_keyframe() {
        for cut in [20usize, 21] {
            let mut frames = scrolling_frames(96, 80, cut as u32);
            frames.extend(block_frames(96, 80, 20));
            let params = annex_b(96, 80);
            let mut encoder = H264Encoder::open(&params).unwrap();
            let packets = encode_frames(&mut encoder, &frames, 1, 30);
            assert_eq!(keyframes(&packets, 1), [0, cut as i64], "cut at {cut}");
            let at = packets
                .iter()
                .position(|packet| packet.pts == cut as i64)
                .unwrap();
            assert!(packets[at..].iter().all(|packet| packet.pts >= cut as i64));
            let shown = decode_all(&params, &packets);
            assert_eq!(shown.len(), frames.len());
            for (index, picture) in shown.iter().enumerate() {
                let quality = psnr(frames[index].y(), picture.picture.y());
                assert!(
                    quality >= 30.0,
                    "cut {cut} picture {index}: {quality:.2} dB"
                );
            }

            let mut plain = H264Encoder::open(&params).unwrap();
            plain.set_scene_cut(false);
            let packets = encode_frames(&mut plain, &frames, 1, 30);
            assert_eq!(keyframes(&packets, 1), [0], "scene cut off");
        }
    }

    /// Motion, a flash and a fade are not cuts, and neither is a cut that
    /// comes a tenth of the interval or less after the last IDR picture.
    #[test]
    fn motion_a_flash_and_an_early_cut_are_not_keyframes() {
        let params = annex_b(96, 80);
        let brighter = |picture: &Yuv420p, by: i32| {
            let y = picture
                .y()
                .iter()
                .map(|sample| (i32::from(*sample) + by).clamp(0, 255) as u8)
                .collect();
            Yuv420p::try_new(96, 80, y, picture.u().to_vec(), picture.v().to_vec()).unwrap()
        };
        let mut frames = scrolling_frames(96, 80, 40);
        frames[20] = brighter(&frames[20], 40);
        for (index, frame) in frames.iter_mut().enumerate().skip(30) {
            *frame = brighter(frame, -8 * (index as i32 - 29));
        }
        let mut encoder = H264Encoder::open(&params).unwrap();
        let packets = encode_frames(&mut encoder, &frames, 1, 30);
        assert_eq!(keyframes(&packets, 1), [0]);

        let mut frames = scrolling_frames(96, 80, 3);
        frames.extend(block_frames(96, 80, 20));
        let mut encoder = H264Encoder::open(&params).unwrap();
        let packets = encode_frames(&mut encoder, &frames, 1, 30);
        assert_eq!(keyframes(&packets, 1), [0]);
    }

    #[test]
    fn the_glance_tells_a_cut_from_a_pan() {
        let reduce = |picture: &Yuv420p| super::Glance::of(picture.y(), 96, 80);
        let scroll = scrolling_frames(96, 80, 2);
        let blocks = block_frames(96, 80, 2);
        assert!(!reduce(&scroll[1]).cuts_from(&reduce(&scroll[0])));
        assert!(!reduce(&blocks[1]).cuts_from(&reduce(&blocks[0])));
        assert!(reduce(&blocks[0]).cuts_from(&reduce(&scroll[1])));
        assert!(reduce(&scroll[0]).cuts_from(&reduce(&blocks[1])));
        // To and from a flat picture.
        let flat = Yuv420p::solid(96, 80, 16, 128, 128).unwrap();
        assert!(reduce(&flat).cuts_from(&reduce(&scroll[0])));
        assert!(reduce(&scroll[0]).cuts_from(&reduce(&flat)));
        assert!(!reduce(&flat).cuts_from(&reduce(&flat)));
        let other = Yuv420p::solid(96, 80, 200, 128, 128).unwrap();
        assert!(!reduce(&other).cuts_from(&reduce(&flat)));
        // A picture of another size is never compared.
        let wide = super::Glance::of(&vec![90; 112 * 80], 112, 80);
        assert!(!wide.cuts_from(&reduce(&scroll[0])));
        // Every size reduces to at most the glance area.
        for (width, height) in [(16usize, 16usize), (1280, 720), (1920, 1088), (4096, 2048)] {
            let glance = super::Glance::of(&vec![77; width * height], width, height);
            assert!(glance.width * glance.height <= super::GLANCE_AREA);
            assert_eq!(glance.samples.len(), glance.width * glance.height);
            assert!(glance.samples.iter().all(|sample| *sample == 77));
        }
    }

    /// Table A-1 for the High profile, with the two-frame buffer the VUI
    /// asks for.
    #[test]
    fn the_level_is_the_lowest_table_a_1_row_that_fits() {
        let level = |width: u32, height: u32, fps: u64, bitrate: u32| {
            super::level_for(width.div_ceil(16), height.div_ceil(16), (fps, 1), bitrate)
        };
        assert_eq!(level(1280, 720, 30, 0), 31);
        assert_eq!(level(1920, 1080, 30, 0), 40);
        assert_eq!(level(1920, 1080, 60, 0), 42);
        assert_eq!(level(3840, 2160, 30, 0), 51);
        assert_eq!(level(3840, 2160, 60, 0), 52);
        assert_eq!(level(1280, 720, 60, 0), 32);
        assert_eq!(level(64, 64, 30, 0), 10);
        assert_eq!(level(176, 144, 15, 0), 10);
        assert_eq!(level(176, 144, 30, 0), 11);
        assert_eq!(level(352, 288, 30, 0), 13);
        assert_eq!(level(720, 576, 25, 0), 30);
        assert_eq!(level(4096, 2048, 30, 0), 51);
        // 29.97 frames a second is under the level 4 macroblock rate.
        assert_eq!(super::level_for(120, 68, (30_000, 1001), 0), 40);
        // The bitrate alone can raise it: level 4 carries 25 Mbit/s in High.
        assert_eq!(level(1920, 1080, 30, 25_000_000), 40);
        assert_eq!(level(1920, 1080, 30, 25_000_001), 41);
        assert_eq!(level(1280, 720, 30, 80_000_000), 50);
        // A strip too wide for its area's level: a side squared is at most
        // 8 * MaxFS, and 256 macroblocks squared is level 4's 8 * 8192.
        assert_eq!(level(4096, 16, 30, 0), 40);
        assert_eq!(level(16, 4096, 30, 0), 40);
        assert_eq!(level(2048, 16, 30, 0), 31);
        // Nothing holds this; the highest level is named.
        assert_eq!(level(4096, 2048, 100_000, 0), 62);
    }

    /// The SPS a stream opens with and the `avcC` record name the level of
    /// the frame rate the first picture shows, not the guess from the open.
    #[test]
    fn the_sps_and_the_avcc_carry_the_level() {
        for (width, height, fps, want) in [
            (1280u32, 720u32, 30u32, 31u8),
            (1920, 1080, 30, 40),
            (1920, 1080, 60, 42),
            (3840, 2160, 30, 51),
        ] {
            let params = annex_b(width, height);
            let mut encoder = H264Encoder::open(&params).unwrap();
            let packets = encoder
                .push(&VideoInput {
                    picture: Yuv420p::solid(width, height, 90, 128, 128).unwrap(),
                    pts: 0,
                    duration: 1,
                    timescale: fps,
                    force_keyframe: false,
                })
                .unwrap();
            assert_eq!(packets.len(), 1);
            let nals = crate::nal::access_unit(&packets[0].data, 0).unwrap();
            assert_eq!(nals[0].kind, 7);
            let sps = crate::set::parse_sps(&nals[0].rbsp).unwrap();
            assert_eq!(sps.level_idc, want, "{width}x{height} at {fps}");
            let extra = encoder.extradata();
            assert_eq!(&extra[..6], [1, 100, 0, want, 0xff, 0xe1]);
            assert_eq!(&extra[extra.len() - 4..], [0xfd, 0xf8, 0xf8, 0]);
            let (length_size, sets) = crate::nal::avcc(extra).unwrap();
            assert_eq!(length_size, 4);
            assert_eq!(sets.len(), 2);
            assert_eq!(sets[0].rbsp, nals[0].rbsp);
            assert_eq!(sets[1].rbsp, nals[1].rbsp);
            let shown = decode_all(&params, &packets);
            assert_eq!(
                (shown[0].picture.width(), shown[0].picture.height()),
                (width, height)
            );
        }
    }

    /// The level is set once: a reset reads the frame rate again.
    #[test]
    fn a_reset_settles_the_level_and_the_qp_again() {
        let mut params = annex_b(1280, 720);
        params.bitrate = 2_000_000;
        let mut encoder = H264Encoder::open(&params).unwrap();
        assert_eq!(encoder.extradata()[3], 31);
        encoder.settle(1, 60);
        assert_eq!(encoder.extradata()[3], 32);
        assert_eq!(encoder.qp, super::initial_qp(2_000_000, 1280, 720, (60, 1)));
        encoder.settle(1, 30);
        assert_eq!(encoder.extradata()[3], 32, "set once a stream");
        encoder.reset();
        encoder.settle(1001, 30_000);
        assert_eq!(encoder.extradata()[3], 31);
        assert_eq!(
            encoder.qp,
            super::initial_qp(2_000_000, 1280, 720, (30_000, 1001))
        );
    }

    /// The same bitrate over twice the pictures is half the bits a sample,
    /// one doubling of the quantizer step: six QP.
    #[test]
    fn the_first_qp_follows_the_frame_rate() {
        let at = |fps: u64| super::initial_qp(2_000_000, 1280, 720, (fps, 1));
        assert_eq!(at(60), at(30) + 6);
        assert_eq!(at(15), at(30) - 6);
        assert_eq!(
            super::initial_qp(2_000_000, 1280, 720, (30_000, 1001)),
            at(30)
        );
        assert_eq!(super::initial_qp(0, 1280, 720, (60, 1)), 26);
        assert_eq!(super::initial_qp(2_000_000, 1280, 720, (0, 1)), 26);
    }

    #[test]
    fn the_colour_description_round_trips() {
        use cutlass_decode::{
            ColorMatrix, ColorPrimaries, ColorRange, MatrixCoefficients, Transfer,
        };
        let coded = |range, primaries, transfer, matrix| {
            let mut params = annex_b(32, 32);
            params.range = range;
            params.primaries = primaries;
            params.transfer = transfer;
            params.matrix = matrix;
            let mut encoder = H264Encoder::open(&params).unwrap();
            let frames = vec![Yuv420p::solid(32, 32, 100, 90, 160).unwrap(); 3];
            let packets = encode_frames(&mut encoder, &frames, 1, 30);
            let shown = decode_all(&params, &packets);
            assert_eq!(shown.len(), 3);
            for picture in &shown[1..] {
                assert_eq!(
                    (
                        picture.range,
                        picture.primaries,
                        picture.transfer,
                        picture.matrix
                    ),
                    (
                        shown[0].range,
                        shown[0].primaries,
                        shown[0].transfer,
                        shown[0].matrix
                    )
                );
            }
            // The record a container stores says the same as the stream.
            let (_, sets) = crate::nal::avcc(encoder.extradata()).unwrap();
            let sps = crate::set::parse_sps(&sets[0].rbsp).unwrap();
            assert_eq!(
                (sps.range, sps.primaries, sps.transfer, sps.matrix),
                (
                    shown[0].range,
                    shown[0].primaries,
                    shown[0].transfer,
                    shown[0].matrix
                )
            );
            (
                shown[0].range,
                shown[0].primaries,
                shown[0].transfer,
                shown[0].matrix,
            )
        };
        assert_eq!(
            coded(
                ColorRange::Full,
                ColorPrimaries::Bt2020,
                Transfer::Hlg,
                MatrixCoefficients::Bt2020
            ),
            (
                ColorRange::Full,
                ColorPrimaries::Bt2020,
                Transfer::Hlg,
                ColorMatrix::Bt2020
            )
        );
        assert_eq!(
            coded(
                ColorRange::Limited,
                ColorPrimaries::Bt709,
                Transfer::Bt709,
                MatrixCoefficients::Bt709
            ),
            (
                ColorRange::Limited,
                ColorPrimaries::Bt709,
                Transfer::Bt709,
                ColorMatrix::Bt709
            )
        );
        assert_eq!(
            coded(
                ColorRange::Unspecified,
                ColorPrimaries::Smpte432,
                Transfer::Srgb,
                MatrixCoefficients::Bt601
            ),
            (
                ColorRange::Limited,
                ColorPrimaries::Smpte432,
                Transfer::Srgb,
                ColorMatrix::Bt601
            )
        );
        // A range alone: the three colour bytes are not written.
        assert_eq!(
            coded(
                ColorRange::Full,
                ColorPrimaries::Unspecified,
                Transfer::Unspecified,
                MatrixCoefficients::Unspecified
            ),
            (
                ColorRange::Full,
                ColorPrimaries::Unspecified,
                Transfer::Unspecified,
                ColorMatrix::Unspecified
            )
        );
        // Identity needs 4:4:4, so a 4:2:0 stream leaves the matrix unnamed.
        assert_eq!(
            coded(
                ColorRange::Full,
                ColorPrimaries::Bt709,
                Transfer::Srgb,
                MatrixCoefficients::Rgb
            ),
            (
                ColorRange::Full,
                ColorPrimaries::Bt709,
                Transfer::Srgb,
                ColorMatrix::Unspecified
            )
        );
    }

    /// With nothing named, the VUI has no video signal type: the SPS is the
    /// bytes it was before the encoder wrote one.
    #[test]
    fn an_unnamed_colour_writes_no_signal_type() {
        let plain = super::Signal::of(&annex_b(16, 16));
        assert!(!plain.present());
        let before = super::sequence(1, 1, 16, 16, 31, plain);
        assert_eq!(before, [100, 0, 31, 172, 237, 232, 7, 132, 66, 41, 192]);
        let mut named = annex_b(16, 16);
        named.range = cutlass_decode::ColorRange::Full;
        let full = super::sequence(1, 1, 16, 16, 31, super::Signal::of(&named));
        assert_ne!(full, before);
        let sps = crate::set::parse_sps(&full).unwrap();
        assert_eq!(sps.range, cutlass_decode::ColorRange::Full);
        assert_eq!((sps.max_reorder, sps.max_num_ref_frames), (1, 2));
    }

    fn ffprobe() -> Option<String> {
        let probe = ffmpeg()?.replace("ffmpeg", "ffprobe");
        std::process::Command::new(&probe)
            .arg("-version")
            .output()
            .is_ok()
            .then_some(probe)
    }

    /// FFmpeg reads the level, the colour and the keyframes this encoder
    /// wrote, and decodes every picture to the samples this crate's decoder
    /// does, which for a reference picture is the encoder's reconstruction.
    #[test]
    fn ffprobe_reads_the_level_colour_and_keyframes() {
        use cutlass_decode::{ColorPrimaries, ColorRange, MatrixCoefficients, Transfer};
        let (Some(ffmpeg), Some(ffprobe)) = (ffmpeg(), ffprobe()) else {
            return;
        };
        let mut frames = scrolling_frames(96, 80, 21);
        frames.extend(block_frames(96, 80, 64));
        let mut params = annex_b(96, 80);
        params.range = ColorRange::Full;
        params.primaries = ColorPrimaries::Bt2020;
        params.transfer = Transfer::Hlg;
        params.matrix = MatrixCoefficients::Bt2020;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let packets = encode_frames(&mut encoder, &frames, 1, 30);
        assert_eq!(keyframes(&packets, 1), [0, 21, 81]);
        let shown = decode_all(&params, &packets);
        assert_eq!(shown.len(), frames.len());

        let dir = std::env::temp_dir().join("cutlass-h264-enc-headers");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let coded = dir.join("gop.h264");
        let yuv = dir.join("gop.yuv");
        let bytes: Vec<u8> = packets
            .iter()
            .flat_map(|packet| packet.data.clone())
            .collect();
        std::fs::write(&coded, &bytes).unwrap();
        let probe = |args: &[&str]| {
            let out = std::process::Command::new(&ffprobe)
                .args(["-v", "error"])
                .args(args)
                .arg(&coded)
                .output()
                .unwrap();
            assert!(out.status.success(), "ffprobe rejected the stream");
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        let streams = probe(&["-show_streams"]);
        for line in [
            "profile=High",
            "level=10",
            "color_range=pc",
            "color_space=bt2020nc",
            "color_transfer=arib-std-b67",
            "color_primaries=bt2020",
            "has_b_frames=1",
        ] {
            assert!(
                streams.lines().any(|have| have == line),
                "no {line} in {streams}"
            );
        }
        let kinds = probe(&[
            "-show_frames",
            "-show_entries",
            "frame=key_frame,pict_type",
            "-of",
            "csv=p=0",
        ]);
        let kinds: Vec<&str> = kinds.lines().collect();
        assert_eq!(kinds.len(), frames.len());
        for (index, kind) in kinds.iter().enumerate() {
            let key = [0, 21, 81].contains(&index);
            assert_eq!(kind.starts_with("1,I"), key, "picture {index}: {kind}");
        }

        let decoded = std::process::Command::new(ffmpeg)
            .args(["-v", "error", "-y", "-i"])
            .arg(&coded)
            .args(["-f", "rawvideo", "-pix_fmt", "yuvj420p"])
            .arg(&yuv)
            .output()
            .unwrap();
        assert!(decoded.status.success(), "ffmpeg rejected the stream");
        let raw = std::fs::read(&yuv).unwrap();
        let frame = 96 * 80 * 3 / 2;
        assert_eq!(raw.len(), frame * frames.len());
        for (index, picture) in shown.iter().enumerate() {
            let got = &raw[index * frame..(index + 1) * frame];
            let (y, chroma) = got.split_at(96 * 80);
            let (u, v) = chroma.split_at(48 * 40);
            assert_eq!(y, picture.picture.y(), "luma {index}");
            assert_eq!(u, picture.picture.u(), "cb {index}");
            assert_eq!(v, picture.picture.v(), "cr {index}");
        }
    }

    /// FFmpeg names the Table A-1 level of the four sizes export uses most.
    #[test]
    fn ffprobe_reads_the_level_of_hd_and_uhd() {
        let Some(ffprobe) = ffprobe() else {
            return;
        };
        let dir = std::env::temp_dir().join("cutlass-h264-enc-levels");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (width, height, fps, want) in [
            (1280u32, 720u32, 30u32, 31u8),
            (1920, 1080, 30, 40),
            (1920, 1080, 60, 42),
            (3840, 2160, 30, 51),
        ] {
            let mut encoder = H264Encoder::open(&annex_b(width, height)).unwrap();
            let packets = encoder
                .push(&VideoInput {
                    picture: Yuv420p::solid(width, height, 90, 128, 128).unwrap(),
                    pts: 0,
                    duration: 1,
                    timescale: fps,
                    force_keyframe: false,
                })
                .unwrap();
            let coded = dir.join(format!("{width}x{height}at{fps}.h264"));
            std::fs::write(&coded, &packets[0].data).unwrap();
            let out = std::process::Command::new(&ffprobe)
                .args(["-v", "error", "-show_streams"])
                .arg(&coded)
                .output()
                .unwrap();
            assert!(out.status.success(), "ffprobe rejected {width}x{height}");
            let streams = String::from_utf8_lossy(&out.stdout);
            for line in [
                format!("level={want}"),
                format!("width={width}"),
                format!("height={height}"),
            ] {
                assert!(
                    streams.lines().any(|have| have == line),
                    "no {line} at {width}x{height} {fps} fps"
                );
            }
        }
    }
}
