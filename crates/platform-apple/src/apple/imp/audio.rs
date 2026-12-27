//! AudioToolbox audio conversion.
//!
//! PCM is little-endian interleaved. Compressed packets are one access unit.
//! The encoder's magic cookie is `SideData::Config` on the first packet, and
//! the decoder wants that cookie in `CodecParams.extra` or on the packet.

use std::mem::size_of_val;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cutlass_decode::{
    AudioOutput, ChannelLayout, CodecError, CodecId, CodecParams, Decoder, Output, Packet, Pcm,
    SampleFormat, SideData,
};
use cutlass_encode::{AudioInput, Encoder, FrameInput, Packet as Encoded, PictureInput};

use super::sys::{
    self, AudioBuffer, AudioBufferList, AudioStreamBasicDescription, AudioStreamPacketDescription,
};
use crate::limits::{self, audio_ok};
use crate::status::open_status;

const COOKIE: u32 = u32::from_be_bytes(*b"cmgc");
const COOKIE_IN: u32 = u32::from_be_bytes(*b"dmgc");
const BITRATE: u32 = u32::from_be_bytes(*b"brat");
const PRIME: u32 = u32::from_be_bytes(*b"prim");
/// What the input callback returns when it has no packet now. The converter
/// hands it back from the fill, which [`convert`] takes as success.
const NOTHING_YET: sys::OSStatus = 1;

struct Converter {
    raw: *mut std::ffi::c_void,
    /// The input [`feed_input`] last handed out, from `Box::into_raw`. It is
    /// a raw pointer, not a `Box`, so moving the converter asserts nothing
    /// over memory AudioToolbox may still read. Freed in `Drop`, after the
    /// converter is disposed.
    held: *mut Held,
}

/// What the input callback last handed the converter. The header says the
/// callback must not free or alter that input "until it is called again",
/// which can be after the fill that asked for it has returned, so it lives
/// here rather than with the fill. It is replaced only by the next call that
/// hands out new input, and freed only after the converter is disposed.
struct Held {
    bytes: Vec<u8>,
    desc: AudioStreamPacketDescription,
}

impl Converter {
    fn new(
        source: &AudioStreamBasicDescription,
        destination: &AudioStreamBasicDescription,
    ) -> Result<Self, CodecError> {
        let mut raw = ptr::null_mut();
        // SAFETY: both descriptions are borrowed for the call and copied by
        // the converter; `raw` is a live out pointer. On success the caller
        // owns the converter and `Drop` disposes it.
        let status = unsafe { sys::AudioConverterNew(source, destination, &mut raw) };
        open_status(status, "audiotoolbox")?;
        if raw.is_null() {
            return Err(CodecError::Unsupported {
                what: "audiotoolbox",
            });
        }
        let held = Box::into_raw(Box::new(Held {
            bytes: Vec::new(),
            desc: AudioStreamPacketDescription {
                start: 0,
                frames: 0,
                size: 0,
            },
        }));
        Ok(Self { raw, held })
    }
}

impl Drop for Converter {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `raw` is the converter `AudioConverterNew` gave this
            // owner, disposed once here and never used after.
            unsafe {
                let _ = sys::AudioConverterDispose(self.raw);
            }
        }
        if !self.held.is_null() {
            // SAFETY: `held` came from `Box::into_raw` in `new` and is rebuilt
            // once, here. The converter that could read it is disposed above.
            drop(unsafe { Box::from_raw(self.held) });
        }
    }
}

// SAFETY: an AudioConverter is not tied to the thread that made it. `Converter`
// is not `Sync`, and its owner calls it only through `&mut self` paths, so one
// thread uses it at a time. `held` is plain owned data, only touched by the
// input callback during a fill on that thread and by `Drop`.
unsafe impl Send for Converter {}

pub struct AudioDecoder {
    codec: CodecId,
    converter: Converter,
    rate: u32,
    /// Frames one compressed packet decodes to.
    packet_frames: usize,
    layout: ChannelLayout,
    format: SampleFormat,
    primed: bool,
    /// Sound has come out since the open or the last reset.
    sounded: bool,
}

pub struct AudioEncoder {
    codec: CodecId,
    converter: Converter,
    rate: u32,
    layout: ChannelLayout,
    format: SampleFormat,
    frame: u32,
    pending: Vec<u8>,
    cookie: Vec<u8>,
    leading: u32,
    /// Sample ticks coded so far: the next packet's presentation time.
    next_pts: i64,
    /// Frames taken in since the open or the last reset.
    accepted: i64,
    produced: bool,
    drained: bool,
    cancel: Arc<AtomicBool>,
}

pub fn open_decoder(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    let layout = layout_of(params)?;
    let format = params.sample_format.unwrap_or(SampleFormat::F32);
    let mut source = compressed_desc(params.codec, params.sample_rate, layout.len())?;
    // HE-AAC decodes a half-rate core and rebuilds the top band (and, in
    // v2, stereo from mono). Opened as plain AAC, AudioToolbox decodes the
    // core alone: half the frames, so the sound plays twice as fast, or v2
    // does not open at all.
    let mut rate = params.sample_rate;
    if params.codec == CodecId::Aac
        && let Some(he) = high_efficiency(&params.extra)
    {
        rate = he.rate;
        source.sample_rate = f64::from(rate);
        source.format_id = he.format_id;
        source.frames_per_packet = 2048;
    }
    let destination = pcm_desc(rate, layout.len(), format)?;
    let converter = Converter::new(&source, &destination)?;
    if !params.extra.is_empty() {
        set_bytes(
            converter.raw,
            COOKIE_IN,
            &cookie_for(params.codec, &params.extra),
        )?;
    }
    Ok(Box::new(AudioDecoder {
        codec: params.codec,
        converter,
        packet_frames: usize::try_from(source.frames_per_packet).unwrap_or(1024),
        rate,
        layout,
        format,
        primed: false,
        sounded: false,
    }))
}

/// How AudioToolbox opens an HE-AAC stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HighEfficiency {
    /// `aach` for SBR, `aacp` for SBR with parametric stereo.
    format_id: u32,
    /// The output rate: the core rate doubled, or the one the config names.
    rate: u32,
}

const AAC_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

/// The HE-AAC kind `extra` declares, or `None` for plain AAC or a config
/// this cannot read. `extra` is a bare AudioSpecificConfig or one inside
/// an ES descriptor. Both the explicit form (object type 5 or 29) and the
/// trailing sync extension (0x2b7) are read.
fn high_efficiency(extra: &[u8]) -> Option<HighEfficiency> {
    let config = specific_config(extra)?;
    let mut bits = Bits {
        bytes: config,
        at: 0,
    };
    let mut object = bits.object()?;
    let core = bits.rate()?;
    let _channels = bits.take(4)?;
    let (mut sbr, mut ps, mut rate) = (false, false, None);
    if object == 5 || object == 29 {
        sbr = true;
        ps = object == 29;
        rate = Some(bits.rate()?);
        object = bits.object()?;
    }
    if !sbr && matches!(object, 1..=4 | 6 | 7 | 17 | 19..=23) {
        // GASpecificConfig: frame length, core coder delay, extension flag.
        let _frame = bits.take(1)?;
        if bits.take(1)? == 1 {
            let _delay = bits.take(14)?;
        }
        let _extension = bits.take(1)?;
        if bits.left() >= 16 && bits.take(11)? == 0x2b7 && bits.object()? == 5 {
            sbr = bits.take(1)? == 1;
            if sbr {
                rate = Some(bits.rate()?);
                if bits.left() >= 12 && bits.take(11)? == 0x548 {
                    ps = bits.take(1)? == 1;
                }
            }
        }
    }
    if !sbr {
        return None;
    }
    Some(HighEfficiency {
        format_id: u32::from_be_bytes(if ps { *b"aacp" } else { *b"aach" }),
        rate: rate.unwrap_or(core.saturating_mul(2)),
    })
}

/// The AudioSpecificConfig in `extra`: `extra` itself, or the decoder
/// specific info inside an ES descriptor.
fn specific_config(extra: &[u8]) -> Option<&[u8]> {
    if extra.first() != Some(&0x03) {
        return (!extra.is_empty()).then_some(extra);
    }
    let mut at = 0;
    while at < extra.len() {
        let tag = extra[at];
        at += 1;
        let mut length = 0_usize;
        for _ in 0..4 {
            let byte = *extra.get(at)?;
            at += 1;
            length = (length << 7) | usize::from(byte & 0x7f);
            if byte & 0x80 == 0 {
                break;
            }
        }
        match tag {
            // ES descriptor: id and flags, then optional fields.
            0x03 => {
                let flags = *extra.get(at + 2)?;
                at += 3;
                if flags & 0x80 != 0 {
                    at += 2;
                }
                if flags & 0x40 != 0 {
                    at += 1 + usize::from(*extra.get(at)?);
                }
                if flags & 0x20 != 0 {
                    at += 2;
                }
            }
            // Decoder config: thirteen fixed bytes before what it holds.
            0x04 => at += 13,
            0x05 => return extra.get(at..at.checked_add(length)?),
            _ => at = at.checked_add(length)?,
        }
    }
    None
}

/// Reads an AudioSpecificConfig most significant bit first.
struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn left(&self) -> usize {
        (self.bytes.len() * 8).saturating_sub(self.at)
    }

    fn take(&mut self, count: usize) -> Option<u32> {
        if count > 32 || count > self.left() {
            return None;
        }
        let mut value = 0_u32;
        for _ in 0..count {
            let byte = self.bytes[self.at / 8];
            let bit = (byte >> (7 - self.at % 8)) & 1;
            value = (value << 1) | u32::from(bit);
            self.at += 1;
        }
        Some(value)
    }

    fn object(&mut self) -> Option<u32> {
        let object = self.take(5)?;
        if object == 31 {
            return Some(32 + self.take(6)?);
        }
        Some(object)
    }

    fn rate(&mut self) -> Option<u32> {
        let index = self.take(4)?;
        if index == 15 {
            return self.take(24);
        }
        AAC_RATES.get(usize::try_from(index).ok()?).copied()
    }
}

/// The magic cookie AudioToolbox takes for `extra`.
///
/// An MP4 carries AAC's AudioSpecificConfig bare. AudioToolbox wants it
/// inside an MPEG-4 ES descriptor, the body of an `esds` box, so a bare
/// config is wrapped. A cookie that already starts with the ES descriptor
/// tag, as this crate's encoder writes, is passed as it is. An
/// AudioSpecificConfig cannot start with that byte: it would name object
/// type zero.
fn cookie_for(codec: CodecId, extra: &[u8]) -> Vec<u8> {
    const ES: u8 = 0x03;
    const DECODER_CONFIG: u8 = 0x04;
    const SPECIFIC: u8 = 0x05;
    const SYNC_LAYER: u8 = 0x06;
    if codec != CodecId::Aac || extra.first() == Some(&ES) {
        return extra.to_vec();
    }
    let descriptor = |tag: u8, body: &[u8]| {
        let mut out = vec![tag];
        // Four-byte length, as `esds` writers use, so any size fits.
        let len = u32::try_from(body.len()).unwrap_or(0);
        out.extend([
            0x80 | ((len >> 21) & 0x7f) as u8,
            0x80 | ((len >> 14) & 0x7f) as u8,
            0x80 | ((len >> 7) & 0x7f) as u8,
            (len & 0x7f) as u8,
        ]);
        out.extend_from_slice(body);
        out
    };
    // Object type 0x40 is MPEG-4 audio; stream type 5 is audio, upstream 0,
    // reserved 1. Buffer size and bitrates are not needed to decode.
    let mut config = vec![0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    config.extend(descriptor(SPECIFIC, extra));
    let mut es = vec![0, 0, 0];
    es.extend(descriptor(DECODER_CONFIG, &config));
    es.extend(descriptor(SYNC_LAYER, &[0x02]));
    descriptor(ES, &es)
}

pub fn open_encoder(params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
    let layout = layout_of(params)?;
    let format = params.sample_format.unwrap_or(SampleFormat::F32);
    let source = pcm_desc(params.sample_rate, layout.len(), format)?;
    let destination = compressed_desc(params.codec, params.sample_rate, layout.len())?;
    let converter = Converter::new(&source, &destination)?;
    if params.bitrate != 0 && params.codec != CodecId::Pcm {
        let rate = params.bitrate;
        // SAFETY: `converter.raw` is live, and the property data is a live
        // `u32` of the 4 bytes `kAudioConverterEncodeBitRate` reads.
        unsafe {
            let _ =
                sys::AudioConverterSetProperty(converter.raw, BITRATE, 4, (&raw const rate).cast());
        }
    }
    let cookie = get_bytes(converter.raw, COOKIE).unwrap_or_default();
    let leading = prime_leading(converter.raw);
    let frame = if params.codec == CodecId::Pcm {
        1
    } else {
        destination.frames_per_packet.max(1)
    };
    Ok(Box::new(AudioEncoder {
        codec: params.codec,
        converter,
        rate: params.sample_rate,
        layout,
        format,
        frame,
        pending: Vec::new(),
        cookie,
        leading,
        next_pts: 0,
        accepted: 0,
        produced: false,
        drained: false,
        cancel: Arc::new(AtomicBool::new(false)),
    }))
}

fn layout_of(params: &CodecParams) -> Result<ChannelLayout, CodecError> {
    let Some(layout) = params.layout.clone() else {
        return Err(CodecError::Unsupported {
            what: "audio layout",
        });
    };
    audio_ok(params.sample_rate, layout.len())?;
    Ok(layout)
}

/// Samples in an E-AC-3 packet. Each syncframe's `numblkscod` is 1, 2, 3,
/// or 6 blocks of 256, and an MP4 sample may hold several short syncframes
/// in a row. Only program 0's independent syncframes add time: a dependent
/// substream or another program covers the same samples. A packet that is
/// not E-AC-3 leaves the caller on the six-block size.
fn eac3_packet_frames(data: &[u8]) -> Option<usize> {
    let mut at = 0usize;
    let mut frames = 0usize;
    while at < data.len() {
        let head = data.get(at..at + 6)?;
        if u16::from_be_bytes([head[0], head[1]]) != 0x0b77 {
            return None;
        }
        let bsid = head[5] >> 3;
        if !(11..=16).contains(&bsid) {
            return None;
        }
        if head[4] >> 6 == 0b11 {
            return None;
        }
        let strmtyp = head[2] >> 6;
        let substreamid = (head[2] >> 3) & 7;
        if strmtyp != 1 && substreamid == 0 {
            frames += [1, 2, 3, 6][usize::from((head[4] >> 4) & 3)] * 256;
        }
        let words = (usize::from(head[2] & 7) << 8 | usize::from(head[3])) + 1;
        at += words * 2;
    }
    (frames > 0).then_some(frames)
}

fn compressed_desc(
    codec: CodecId,
    rate: u32,
    channels: usize,
) -> Result<AudioStreamBasicDescription, CodecError> {
    let (format_id, frames) = match codec {
        CodecId::Aac => (u32::from_be_bytes(*b"aac "), 1024),
        CodecId::Alac => (u32::from_be_bytes(*b"alac"), 4096),
        CodecId::Flac => (u32::from_be_bytes(*b"flac"), 4096),
        CodecId::Mp3 => (u32::from_be_bytes(*b".mp3"), 1152),
        CodecId::Opus => (u32::from_be_bytes(*b"opus"), 960),
        CodecId::Ac3 => (u32::from_be_bytes(*b"ac-3"), 1536),
        // The description uses a six-block frame. A shorter syncframe asks
        // for its own length in `eac3_packet_frames`.
        CodecId::Eac3 => (u32::from_be_bytes(*b"ec-3"), 1536),
        CodecId::Pcm => return pcm_desc(rate, channels, SampleFormat::F32),
        CodecId::Vorbis => return Err(CodecError::Unsupported { what: "vorbis" }),
        _ => {
            return Err(CodecError::Unsupported {
                what: "audiotoolbox",
            });
        }
    };
    let channels = u32::try_from(channels).map_err(|_| CodecError::Limit { what: "channels" })?;
    Ok(AudioStreamBasicDescription {
        sample_rate: f64::from(rate),
        format_id,
        format_flags: 0,
        bytes_per_packet: 0,
        frames_per_packet: frames,
        bytes_per_frame: 0,
        channels,
        bits: 0,
        reserved: 0,
    })
}

fn pcm_desc(
    rate: u32,
    channels: usize,
    format: SampleFormat,
) -> Result<AudioStreamBasicDescription, CodecError> {
    let channels = u32::try_from(channels).map_err(|_| CodecError::Limit { what: "channels" })?;
    let (flags, bits) = match format {
        SampleFormat::F32 => (1u32 | 8, 32u32),
        SampleFormat::I16 => (4 | 8, 16),
    };
    let bytes = bits / 8 * channels;
    Ok(AudioStreamBasicDescription {
        sample_rate: f64::from(rate),
        format_id: u32::from_be_bytes(*b"lpcm"),
        format_flags: flags,
        bytes_per_packet: bytes,
        frames_per_packet: 1,
        bytes_per_frame: bytes,
        channels,
        bits,
        reserved: 0,
    })
}

fn set_bytes(
    converter: *mut std::ffi::c_void,
    property: u32,
    bytes: &[u8],
) -> Result<(), CodecError> {
    let size = u32::try_from(bytes.len()).map_err(|_| CodecError::Limit { what: "cookie" })?;
    // SAFETY: callers pass a live converter. `bytes` is valid for `size` bytes
    // during the call, and the converter copies a property it keeps.
    let status =
        unsafe { sys::AudioConverterSetProperty(converter, property, size, bytes.as_ptr().cast()) };
    if status != 0 {
        return Err(CodecError::Unsupported {
            what: "audiotoolbox cookie",
        });
    }
    Ok(())
}

fn get_bytes(converter: *mut std::ffi::c_void, property: u32) -> Option<Vec<u8>> {
    let mut bytes = vec![0u8; 4096];
    let mut size = u32::try_from(bytes.len()).ok()?;
    // SAFETY: callers pass a live converter. `size` says `bytes` has room for
    // 4096 bytes, and the converter writes at most `size` bytes and sets it to
    // the count written, which is checked below.
    let status = unsafe {
        sys::AudioConverterGetProperty(converter, property, &mut size, bytes.as_mut_ptr().cast())
    };
    if status != 0 || size == 0 {
        return None;
    }
    let size = usize::try_from(size).ok()?;
    if size > bytes.len() {
        return None;
    }
    bytes.truncate(size);
    Some(bytes)
}

fn prime_leading(converter: *mut std::ffi::c_void) -> u32 {
    let mut info = sys::AudioConverterPrimeInfo {
        leading: 0,
        trailing: 0,
    };
    let mut size = u32::try_from(size_of_val(&info)).unwrap_or(0);
    // SAFETY: callers pass a live converter. `info` is a live
    // `AudioConverterPrimeInfo` (two `u32`s, the C layout) and `size` is its
    // size.
    let status = unsafe {
        sys::AudioConverterGetProperty(converter, PRIME, &mut size, (&raw mut info).cast())
    };
    if status == 0 { info.leading } else { 0 }
}

/// One fill's input and how much of it has gone to the converter.
struct Feed {
    /// The bytes this fill hands out. The first call that hands any out
    /// moves them into the converter's [`Held`].
    input: Vec<u8>,
    /// The input has moved into `held`.
    taken: bool,
    /// Where the next hand-out starts in the held bytes.
    offset: usize,
    /// Bytes not yet handed out.
    size: u32,
    channels: u32,
    frames: u32,
    bytes_per_frame: u32,
    packet: bool,
    used: bool,
    /// The converter's `held`, set by [`convert`].
    held: *mut Held,
}

impl Feed {
    fn new(
        input: Vec<u8>,
        channels: u32,
        frames: u32,
        bytes_per_frame: u32,
        packet: bool,
    ) -> Result<Self, CodecError> {
        let size = u32::try_from(input.len()).map_err(|_| CodecError::Limit {
            what: "packet bytes",
        })?;
        Ok(Self {
            input,
            taken: false,
            offset: 0,
            size,
            channels,
            frames,
            bytes_per_frame,
            packet,
            used: false,
            held: ptr::null_mut(),
        })
    }
}

unsafe extern "C" fn feed_input(
    _converter: *mut std::ffi::c_void,
    packets: *mut u32,
    data: *mut AudioBufferList,
    descriptions: *mut *mut AudioStreamPacketDescription,
    user: *mut std::ffi::c_void,
) -> sys::OSStatus {
    // SAFETY: AudioToolbox calls this only from inside the
    // `AudioConverterFillComplexBuffer` in `convert`, on that thread, with
    // `user` the `&mut Feed` that `convert` holds for the call; null pointers
    // are refused first. `feed.held` is the converter's live `Held`, which
    // only this callback touches while `convert` holds `&mut Converter`.
    // `packets` and `data` point to the converter's own count and one-buffer
    // list, and `descriptions`, when not null, to a slot for one description
    // pointer. Being called again ends the converter's claim on what the
    // last call handed out, so the held bytes may be replaced now. The
    // buffer handed back points into the held bytes (`size` bytes, or
    // `give * bytes_per_frame` of the remaining frames) and the description
    // at the held one; both stay unchanged until the next call or until
    // `Converter::drop` disposes the converter, as the header requires.
    unsafe {
        if packets.is_null() || data.is_null() || user.is_null() {
            return -50;
        }
        let feed = &mut *user.cast::<Feed>();
        if feed.used || feed.size == 0 || feed.held.is_null() {
            *packets = 0;
            // A decoder says "nothing yet", not "the stream ended": HE-AAC
            // keeps state from one packet to the next and gives nothing
            // after an end. An encoder's end flushes its last frames.
            return if feed.packet { NOTHING_YET } else { 0 };
        }
        let held = &mut *feed.held;
        if !feed.taken {
            held.bytes = std::mem::take(&mut feed.input);
            feed.taken = true;
        }
        let start = held.bytes.as_mut_ptr().wrapping_add(feed.offset);
        if feed.packet {
            (*data).buffers = 1;
            (*data).buffer = AudioBuffer {
                channels: feed.channels,
                size: feed.size,
                data: start.cast(),
            };
            held.desc = AudioStreamPacketDescription {
                start: 0,
                frames: 0,
                size: feed.size,
            };
            if !descriptions.is_null() {
                *descriptions = &raw mut held.desc;
            }
            *packets = 1;
            feed.used = true;
            return 0;
        }
        let asked = *packets;
        if asked == 0 {
            return 0;
        }
        let give = asked.min(feed.frames);
        let bytes = give.saturating_mul(feed.bytes_per_frame);
        (*data).buffers = 1;
        (*data).buffer = AudioBuffer {
            channels: feed.channels,
            size: bytes,
            data: start.cast(),
        };
        if !descriptions.is_null() {
            *descriptions = ptr::null_mut();
        }
        *packets = give;
        feed.offset = feed
            .offset
            .saturating_add(usize::try_from(bytes).unwrap_or(0));
        feed.frames = feed.frames.saturating_sub(give);
        feed.size = feed.size.saturating_sub(bytes);
        if feed.frames == 0 {
            feed.used = true;
        }
        0
    }
}

fn convert(
    converter: &mut Converter,
    feed: &mut Feed,
    out_packets: u32,
    out_bytes: usize,
    variable: bool,
) -> Result<Vec<u8>, CodecError> {
    let mut output = vec![0u8; out_bytes];
    let channels = feed.channels;
    let mut list = AudioBufferList {
        buffers: 1,
        buffer: AudioBuffer {
            channels,
            size: u32::try_from(output.len()).map_err(|_| CodecError::Limit { what: "pcm" })?,
            data: output.as_mut_ptr().cast(),
        },
    };
    let mut count = out_packets;
    let mut desc = AudioStreamPacketDescription {
        start: 0,
        frames: 0,
        size: 0,
    };
    let desc_ptr = if variable { &mut desc } else { ptr::null_mut() };
    feed.held = converter.held;
    let feed_ptr: *mut Feed = feed;
    // SAFETY: `converter.raw` is live, and `&mut Converter` means no other
    // fill runs. `feed_ptr` is the exclusive borrow `feed`, used only by
    // `feed_input` during this call. Input the callback hands out lives in
    // the converter's `Held`, not in `feed`, so it outlives this call as the
    // header requires (see `feed_input`). `list` describes `output`,
    // `out_bytes` bytes long, which outlives the call. `desc_ptr` is null or
    // room for one description, and `count` (the decoder's frames, or 1 for
    // the encoder) does not ask for more than one variable-size packet.
    let status = unsafe {
        sys::AudioConverterFillComplexBuffer(
            converter.raw,
            feed_input,
            feed_ptr.cast(),
            &mut count,
            &mut list,
            desc_ptr,
        )
    };
    if status != 0 && status != 1 {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "audiotoolbox",
        });
    }
    if variable && desc.size != 0 {
        let start = usize::try_from(desc.start).unwrap_or(0);
        let size = usize::try_from(desc.size).unwrap_or(0);
        if start.saturating_add(size) <= output.len() && size != 0 {
            return Ok(output[start..start + size].to_vec());
        }
    }
    let written = usize::try_from(list.buffer.size).unwrap_or(0);
    output.truncate(written.min(output.len()));
    Ok(output)
}

impl Decoder for AudioDecoder {
    fn codec(&self) -> CodecId {
        self.codec
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        limits::packet_ok(packet.data.len())?;
        if self.codec == CodecId::Pcm {
            let pcm = bytes_to_pcm(&packet.data, self.rate, self.layout.clone(), self.format)?;
            return Ok(vec![Output::Audio(AudioOutput {
                pcm,
                pts: packet.pts,
                timescale: if packet.timescale == 0 {
                    self.rate
                } else {
                    packet.timescale
                },
                skip_leading: 0,
                skip_trailing: 0,
                concealed: false,
            })]);
        }
        if !self.primed {
            if let Some(SideData::Config(cookie)) = packet
                .side
                .iter()
                .find(|side| matches!(side, SideData::Config(_)))
            {
                let _ = set_bytes(
                    self.converter.raw,
                    COOKIE_IN,
                    &cookie_for(self.codec, cookie),
                );
            }
            self.primed = true;
        }
        let channels = u32::try_from(self.layout.len()).unwrap_or(1);
        let bytes_per_frame = match self.format {
            SampleFormat::F32 => 4 * channels,
            SampleFormat::I16 => 2 * channels,
        };
        let mut feed = Feed::new(
            packet.data.clone(),
            channels,
            0,
            bytes_per_frame,
            self.codec != CodecId::Pcm,
        )?;
        let frames = if self.codec == CodecId::Pcm {
            packet.data.len() / usize::try_from(bytes_per_frame).unwrap_or(1)
        } else if self.codec == CodecId::Eac3 {
            eac3_packet_frames(&packet.data).unwrap_or(self.packet_frames)
        } else {
            self.packet_frames
        };
        let out_packets = u32::try_from(frames).unwrap_or(1).max(1);
        let bytes = convert(
            &mut self.converter,
            &mut feed,
            out_packets,
            frames.saturating_mul(usize::try_from(bytes_per_frame).unwrap_or(1)),
            false,
        )?;
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        let pcm = bytes_to_pcm(&bytes, self.rate, self.layout.clone(), self.format)?;
        let timescale = if packet.timescale == 0 {
            self.rate
        } else {
            packet.timescale
        };
        // AudioToolbox drops its own warm-up from the first packet it
        // decodes, so that packet's sound is the end of the packet, not the
        // start. HE-AAC loses about a thousand frames this way. The packet's
        // own length counts, so a short E-AC-3 syncframe is not measured
        // against six blocks.
        let mut pts = packet.pts;
        if !self.sounded {
            self.sounded = true;
            let heard = usize::try_from(pcm.samples).unwrap_or(usize::MAX);
            let dropped = frames.saturating_sub(heard);
            let dropped = i64::try_from(dropped).unwrap_or(0);
            pts = pts.saturating_add(
                dropped.saturating_mul(i64::from(timescale)) / i64::from(self.rate.max(1)),
            );
        }
        let skip = packet
            .side
            .iter()
            .find_map(|side| match side {
                SideData::Gapless {
                    encoder_delay,
                    sample_rate,
                    ..
                } if *sample_rate == self.rate => Some(*encoder_delay),
                _ => None,
            })
            .unwrap_or(0);
        Ok(vec![Output::Audio(AudioOutput {
            pcm,
            pts,
            timescale,
            skip_leading: skip,
            skip_trailing: 0,
            concealed: false,
        })])
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {
        // SAFETY: the converter is live for the life of `self`, and `&mut
        // self` means no fill is running.
        unsafe {
            let _ = sys::AudioConverterReset(self.converter.raw);
        }
        self.primed = false;
        self.sounded = false;
    }
}

impl Encoder for AudioEncoder {
    fn codec(&self) -> CodecId {
        self.codec
    }

    fn push(&mut self, input: &AudioInput) -> Result<Vec<Encoded>, CodecError> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(CodecError::Cancelled);
        }
        let bytes = pcm_bytes(&input.pcm, self.format)?;
        if input.pcm.rate != self.rate || input.pcm.layout != self.layout {
            return Err(CodecError::InvalidApi {
                what: "audio format",
            });
        }
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        self.accepted = self.accepted.saturating_add(i64::from(input.pcm.samples));
        self.pending.extend_from_slice(&bytes);
        self.pull()
    }

    fn push_picture(&mut self, _input: &PictureInput) -> Result<Vec<Encoded>, CodecError> {
        Err(CodecError::Unsupported {
            what: "picture input",
        })
    }

    fn push_frame(&mut self, _input: &FrameInput) -> Result<Vec<Encoded>, CodecError> {
        Err(CodecError::Unsupported { what: "picture" })
    }

    fn drain(&mut self) -> Result<Vec<Encoded>, CodecError> {
        if self.drained {
            return Ok(Vec::new());
        }
        let channels = self.layout.len().max(1);
        let sample = match self.format {
            SampleFormat::F32 => 4 * channels,
            SampleFormat::I16 => 2 * channels,
        };
        let frame_bytes = sample.saturating_mul(usize::try_from(self.frame).unwrap_or(1));
        // The last packet is made whole with silence.
        if frame_bytes != 0 && !self.pending.is_empty() {
            let whole = self.pending.len().next_multiple_of(frame_bytes);
            self.pending.resize(whole, 0);
        }
        let mut packets = self.pull()?;
        self.flush(&mut packets)?;
        self.drained = true;
        self.pending.clear();
        Ok(packets)
    }

    fn reset(&mut self) {
        // SAFETY: the converter is live for the life of `self`, and `&mut
        // self` means no fill is running.
        unsafe {
            let _ = sys::AudioConverterReset(self.converter.raw);
        }
        self.pending.clear();
        self.produced = false;
        self.next_pts = 0;
        self.accepted = 0;
        self.drained = false;
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

impl AudioEncoder {
    fn pull(&mut self) -> Result<Vec<Encoded>, CodecError> {
        let channels = u32::try_from(self.layout.len()).unwrap_or(1);
        let bytes_per_frame = match self.format {
            SampleFormat::F32 => 4 * channels,
            SampleFormat::I16 => 2 * channels,
        };
        let frame_bytes = bytes_per_frame.saturating_mul(self.frame.max(1));
        let mut packets = Vec::new();
        while self.pending.len() >= usize::try_from(frame_bytes).unwrap_or(usize::MAX) {
            let take = usize::try_from(frame_bytes)
                .unwrap_or(self.pending.len())
                .min(self.pending.len());
            if take == 0 {
                break;
            }
            let chunk: Vec<u8> = self.pending.drain(..take).collect();
            let frames = u32::try_from(chunk.len() / usize::try_from(bytes_per_frame).unwrap_or(1))
                .unwrap_or(0);
            let encoded = if self.codec == CodecId::Pcm {
                chunk
            } else {
                let mut feed = Feed::new(chunk, channels, frames, bytes_per_frame, false)?;
                convert(&mut self.converter, &mut feed, 1, 16 * 1024, true)?
            };
            if encoded.is_empty() {
                break;
            }
            packets.push(self.stamped(encoded, frames));
        }
        Ok(packets)
    }

    /// Take out the sound the converter still holds. It runs `leading`
    /// frames behind its input, so without this the end of the sound is
    /// missing from the file. The last packet says how much of it is padding.
    fn flush(&mut self, packets: &mut Vec<Encoded>) -> Result<(), CodecError> {
        if self.leading == 0 || self.accepted == 0 {
            return Ok(());
        }
        let channels = u32::try_from(self.layout.len()).unwrap_or(1);
        let whole = self.accepted.saturating_add(i64::from(self.leading));
        while self.next_pts < whole {
            // No input tells the converter that the sound has ended.
            let mut feed = Feed::new(Vec::new(), channels, 0, 0, false)?;
            let encoded = convert(&mut self.converter, &mut feed, 1, 16 * 1024, true)?;
            if encoded.is_empty() {
                break;
            }
            packets.push(self.stamped(encoded, self.frame));
        }
        let padding = u32::try_from(self.next_pts.saturating_sub(whole)).unwrap_or(0);
        if let Some(last) = packets.last_mut() {
            last.side
                .retain(|side| !matches!(side, SideData::Gapless { .. }));
            last.side.push(SideData::Gapless {
                encoder_delay: self.leading,
                trailing_padding: padding,
                sample_rate: self.rate,
            });
        }
        Ok(())
    }

    /// `data` as the next packet, `frames` long. Each packet sits where its
    /// frames begin; a muxer that takes these as presentation times
    /// otherwise stacks them all at zero.
    fn stamped(&mut self, data: Vec<u8>, frames: u32) -> Encoded {
        let mut packet = Encoded {
            stream: 0,
            data,
            pts: self.next_pts,
            duration: i64::from(frames),
            timescale: self.rate,
            keyframe: true,
            side: Vec::new(),
        };
        self.next_pts = self.next_pts.saturating_add(i64::from(frames));
        if !self.produced {
            if !self.cookie.is_empty() {
                packet.side.push(SideData::Config(self.cookie.clone()));
            }
            if self.leading != 0 {
                packet.side.push(SideData::Gapless {
                    encoder_delay: self.leading,
                    trailing_padding: 0,
                    sample_rate: self.rate,
                });
            }
            self.produced = true;
        }
        packet
    }
}

fn pcm_bytes(pcm: &Pcm, format: SampleFormat) -> Result<Vec<u8>, CodecError> {
    if pcm.format != format {
        return Err(CodecError::InvalidApi {
            what: "sample format",
        });
    }
    match format {
        SampleFormat::F32 => {
            let Some(samples) = pcm.as_f32() else {
                return Err(CodecError::InvalidApi {
                    what: "sample format",
                });
            };
            for sample in samples {
                if !sample.is_finite() {
                    return Err(CodecError::NonFinite);
                }
                if sample.abs() > 1.0 {
                    return Err(CodecError::OutOfRange);
                }
            }
            let mut bytes = Vec::with_capacity(samples.len() * 4);
            for sample in samples {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            Ok(bytes)
        }
        SampleFormat::I16 => {
            let Some(samples) = pcm.as_i16() else {
                return Err(CodecError::InvalidApi {
                    what: "sample format",
                });
            };
            let mut bytes = Vec::with_capacity(samples.len() * 2);
            for sample in samples {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            Ok(bytes)
        }
    }
}

fn bytes_to_pcm(
    bytes: &[u8],
    rate: u32,
    layout: ChannelLayout,
    format: SampleFormat,
) -> Result<Pcm, CodecError> {
    match format {
        SampleFormat::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "pcm",
                });
            }
            let mut samples = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.as_chunks::<4>().0 {
                let sample = f32::from_le_bytes(*chunk);
                if !sample.is_finite() {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "pcm",
                    });
                }
                samples.push(sample);
            }
            Pcm::from_f32(rate, layout, samples).map_err(|_| CodecError::InvalidApi { what: "pcm" })
        }
        SampleFormat::I16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "pcm",
                });
            }
            let mut samples = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<2>().0 {
                samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Pcm::from_i16(rate, layout, samples).map_err(|_| CodecError::InvalidApi { what: "pcm" })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_decode::ChannelLayout;

    fn audio_params(codec: CodecId, rate: u32) -> CodecParams {
        let mut params = CodecParams::audio(codec, rate, ChannelLayout::mono());
        params.bitrate = 64_000;
        params
    }

    #[test]
    fn he_aac_configs_open_as_he_aac_and_plain_aac_does_not() {
        let sbr = HighEfficiency {
            format_id: u32::from_be_bytes(*b"aach"),
            rate: 44_100,
        };
        let ps = HighEfficiency {
            format_id: u32::from_be_bytes(*b"aacp"),
            rate: 44_100,
        };
        // Explicit SBR: a 22.05 kHz stereo core rebuilt to 44.1 kHz.
        assert_eq!(high_efficiency(&[0x2b, 0x92, 0x08, 0x00]), Some(sbr));
        // Explicit parametric stereo: a mono core.
        assert_eq!(high_efficiency(&[0xeb, 0x8a, 0x08, 0x00]), Some(ps));
        // The trailing sync extension on a plain AAC core.
        let implicit = [0x13, 0x90, 0x56, 0xe5, 0xa5, 0x48, 0x80];
        assert_eq!(high_efficiency(&implicit), Some(ps));
        // The same configs inside an ES descriptor, as an encoder hands them.
        assert_eq!(
            high_efficiency(&cookie_for(CodecId::Aac, &[0x2b, 0x92, 0x08, 0x00])),
            Some(sbr)
        );
        // Plain AAC LC, and configs too short or empty to read.
        assert_eq!(high_efficiency(&[0x12, 0x10]), None);
        assert_eq!(high_efficiency(&[0x2b]), None);
        assert_eq!(high_efficiency(&[]), None);
        assert_eq!(high_efficiency(&[0x03, 0x05]), None);
    }

    #[test]
    fn a_bare_aac_config_is_wrapped_as_an_es_descriptor_and_opens() {
        let cookie = cookie_for(CodecId::Aac, &[0x12, 0x10]);
        assert_eq!(cookie[0], 0x03);
        let specific = cookie
            .windows(7)
            .position(|window| window == [0x05, 0x80, 0x80, 0x80, 0x02, 0x12, 0x10])
            .expect("specific info");
        assert!(specific > 0);
        assert_eq!(cookie_for(CodecId::Aac, &cookie), cookie);
        assert_eq!(cookie_for(CodecId::Alac, &[1, 2]), [1, 2]);
        let mut params = CodecParams::audio(CodecId::Aac, 44_100, ChannelLayout::stereo());
        params.extra = vec![0x12, 0x10];
        assert!(open_decoder(&params).is_ok());
    }

    #[test]
    fn pcm_round_trips_the_samples() {
        let samples = vec![0.0, 0.25, -0.5, 1.0];
        let mut encoder = open_encoder(&audio_params(CodecId::Pcm, 48_000)).expect("encode open");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), samples.clone()).expect("pcm");
        let packets = encoder.push(&AudioInput { pcm }).expect("push");
        assert!(!packets.is_empty());
        let mut decoder = open_decoder(&audio_params(CodecId::Pcm, 48_000)).expect("decode open");
        let mut got = Vec::new();
        for packet in &packets {
            for output in decoder.push(packet).expect("decode") {
                let Output::Audio(audio) = output else {
                    panic!("audio")
                };
                got.extend_from_slice(audio.pcm.as_f32().expect("f32"));
            }
        }
        assert_eq!(got, samples);
    }

    #[test]
    fn a_non_finite_sample_adds_nothing() {
        let mut encoder = open_encoder(&audio_params(CodecId::Pcm, 48_000)).expect("open");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![f32::NAN]).expect("pcm");
        assert_eq!(
            encoder.push(&AudioInput { pcm }),
            Err(CodecError::NonFinite)
        );
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.5]).expect("pcm");
        assert!(encoder.push(&AudioInput { pcm }).is_ok());
    }

    fn tone(rate: u32, frames: usize) -> Vec<f32> {
        (0..frames)
            .map(|index| (index as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 0.5)
            .collect()
    }

    fn aac_packets(rate: u32, samples: &[f32]) -> Vec<Packet> {
        let mut encoder = open_encoder(&audio_params(CodecId::Aac, rate)).expect("encode open");
        let pcm = Pcm::from_f32(rate, ChannelLayout::mono(), samples.to_vec()).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("encode");
        packets.extend(encoder.drain().expect("drain"));
        packets
    }

    /// The bytes and description the input callback handed out stay with
    /// the converter after the fill returns, as the header requires, and the
    /// next fill replaces them.
    #[test]
    fn the_last_input_handed_out_outlives_the_fill() {
        let rate = 48_000;
        let packets = aac_packets(rate, &tone(rate, 1024 * 3));
        assert!(packets.len() >= 2);
        let source = compressed_desc(CodecId::Aac, rate, 1).expect("source");
        let destination = pcm_desc(rate, 1, SampleFormat::F32).expect("destination");
        let mut converter = Converter::new(&source, &destination).expect("converter");
        for packet in &packets[..2] {
            let mut feed = Feed::new(packet.data.clone(), 1, 0, 4, true).expect("feed");
            convert(&mut converter, &mut feed, 1024, 4096, false).expect("convert");
            assert!(feed.taken);
            assert!(feed.input.is_empty());
            drop(feed);
            // SAFETY: no fill is running, so nothing else touches `held`.
            let held = unsafe { &*converter.held };
            assert_eq!(held.bytes, packet.data);
            assert_eq!(usize::try_from(held.desc.size), Ok(packet.data.len()));
        }
    }

    /// A packet freed as soon as `push` returns, with its memory filled with
    /// other bytes, decodes the same every round; so does the encoder's
    /// input.
    #[test]
    fn aac_from_inputs_freed_after_each_call_matches_every_round() {
        let rate = 48_000;
        let samples = tone(rate, 1024 * 6);
        let packets = aac_packets(rate, &samples);
        let decode = |packets: &[Packet], scribble: bool| {
            let mut decoder = open_decoder(&audio_params(CodecId::Aac, rate)).expect("decode open");
            let mut got = Vec::new();
            let mut noise = Vec::new();
            for packet in packets {
                let copy = packet.clone();
                for output in decoder.push(&copy).expect("decode") {
                    let Output::Audio(audio) = output else {
                        panic!("audio");
                    };
                    got.extend_from_slice(audio.pcm.as_f32().expect("f32"));
                }
                let size = copy.data.len();
                drop(copy);
                if scribble {
                    noise.push(vec![0x5Au8; size]);
                }
            }
            got
        };
        let expected = decode(&packets, false);
        assert!(expected.len() >= 1024 * 4);
        for _ in 0..40 {
            assert_eq!(aac_packets(rate, &samples), packets);
            assert_eq!(decode(&packets, true), expected);
        }
    }

    #[test]
    fn aac_round_trips_a_tone() {
        let rate = 48_000u32;
        let frames = 1024 * 4;
        let samples: Vec<f32> = (0..frames)
            .map(|index| (index as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 0.5)
            .collect();
        let mut encoder = open_encoder(&audio_params(CodecId::Aac, rate)).expect("encode open");
        let pcm = Pcm::from_f32(rate, ChannelLayout::mono(), samples.clone()).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("encode");
        packets.extend(encoder.drain().expect("drain"));
        assert!(!packets.is_empty(), "aac produced no packets");
        let mut decoder = open_decoder(&audio_params(CodecId::Aac, rate)).expect("decode open");
        let mut got = Vec::new();
        for packet in &packets {
            for output in decoder.push(packet).expect("decode") {
                let Output::Audio(audio) = output else {
                    panic!("audio");
                };
                got.extend_from_slice(audio.pcm.as_f32().expect("f32"));
            }
        }
        let window = 1024;
        assert!(
            got.len() >= window,
            "decoded {} samples from {} packets",
            got.len(),
            packets.len()
        );
        let mut best = f64::NEG_INFINITY;
        let mut best_lag = 0usize;
        let last = got.len() - window;
        for lag in 0..=last {
            let mut error = 0.0f64;
            let mut energy = 0.0f64;
            for index in 0..window {
                let delta = f64::from(got[lag + index] - samples[index]);
                error += delta * delta;
                energy += f64::from(samples[index]) * f64::from(samples[index]);
            }
            let snr = 10.0 * (energy / error.max(1e-12)).log10();
            if snr > best {
                best = snr;
                best_lag = lag;
            }
        }
        assert!(
            best > 20.0,
            "best snr {best} at lag {best_lag}, decoded {}",
            got.len()
        );
    }

    #[test]
    fn an_empty_push_adds_no_packets() {
        let mut encoder = open_encoder(&audio_params(CodecId::Pcm, 48_000)).expect("open");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), Vec::new()).expect("pcm");
        assert!(encoder.push(&AudioInput { pcm }).expect("push").is_empty());
    }

    #[test]
    fn a_sample_past_full_scale_adds_nothing() {
        let mut encoder = open_encoder(&audio_params(CodecId::Pcm, 48_000)).expect("open");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![1.1]).expect("pcm");
        assert_eq!(
            encoder.push(&AudioInput { pcm }),
            Err(CodecError::OutOfRange)
        );
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.25]).expect("pcm");
        assert!(encoder.push(&AudioInput { pcm }).is_ok());
    }

    /// Every frame that went in comes out again between the delay and the
    /// padding the packets name, whether or not the sound ends on a packet.
    #[test]
    fn aac_keeps_the_sound_to_its_last_frame() {
        let rate = 48_000;
        for frames in [100, 1024, 4096, 48_000, 96_256, 144_001] {
            let samples = tone(rate, frames);
            let mut encoder = open_encoder(&audio_params(CodecId::Aac, rate)).expect("open");
            let mut packets = Vec::new();
            for part in samples.chunks(1600) {
                let pcm = Pcm::from_f32(rate, ChannelLayout::mono(), part.to_vec()).expect("pcm");
                packets.extend(encoder.push(&AudioInput { pcm }).expect("push"));
            }
            packets.extend(encoder.drain().expect("drain"));
            let trim = packets.iter().rev().find_map(|packet| {
                packet.side.iter().find_map(|side| match side {
                    SideData::Gapless {
                        encoder_delay,
                        trailing_padding,
                        ..
                    } => Some((*encoder_delay as usize, *trailing_padding as usize)),
                    _ => None,
                })
            });
            let (delay, padding) = trim.expect("a delay");
            assert_eq!(packets.len() * 1024, delay + frames + padding, "{frames}");
            assert!(padding < 1024, "{frames}: {padding}");

            let mut decoder = open_decoder(&audio_params(CodecId::Aac, rate)).expect("decoder");
            let mut got = vec![0.0; packets.len() * 1024];
            for packet in &packets {
                for output in decoder.push(packet).expect("decode") {
                    let Output::Audio(audio) = output else {
                        panic!("audio");
                    };
                    let at = usize::try_from(audio.pts).expect("pts");
                    let pcm = audio.pcm.as_f32().expect("f32");
                    got[at..at + pcm.len()].copy_from_slice(pcm);
                }
            }
            let end = frames.saturating_sub(2048);
            let heard = &got[delay + end..delay + frames];
            let (mut signal, mut noise) = (0.0f64, 0.0f64);
            for (want, got) in samples[end..].iter().zip(heard) {
                signal += f64::from(*want).powi(2);
                noise += f64::from(want - got).powi(2);
            }
            let snr = 10.0 * (signal / noise.max(1e-12)).log10();
            assert!(snr > 15.0, "{frames}: the end is {snr:.1} dB");
        }
    }

    /// Packets are stamped in order from zero, each where the one before
    /// ends, so a muxer writes no composition offsets for sound.
    #[test]
    fn aac_packets_follow_one_another_in_time() {
        let mut encoder = open_encoder(&audio_params(CodecId::Aac, 48_000)).expect("open");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.2; 48_000]).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
        packets.extend(encoder.drain().expect("drain"));
        assert!(packets.len() > 10, "{} packets", packets.len());
        let mut at = 0;
        for packet in &packets {
            assert_eq!(packet.pts, at);
            at += packet.duration;
        }
    }

    /// The encoder is `leading` frames late: a sound that is loud to its end
    /// is loud to its end again, and the padding after it is told.
    #[test]
    fn aac_keeps_the_sound_to_its_last_sample() {
        for length in [1_usize, 700, 1024, 48_000, 50_000] {
            let mut encoder = open_encoder(&audio_params(CodecId::Aac, 48_000)).expect("open");
            let tone: Vec<f32> = (0..length)
                .map(|index| (index as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
                .collect();
            let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), tone.clone()).expect("pcm");
            let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
            packets.extend(encoder.drain().expect("drain"));
            let mut told = packets.iter().rev().flat_map(|packet| &packet.side);
            let (delay, padding) = told
                .find_map(|side| match side {
                    SideData::Gapless {
                        encoder_delay,
                        trailing_padding,
                        ..
                    } => Some((*encoder_delay as usize, *trailing_padding as usize)),
                    _ => None,
                })
                .expect("a trim");
            assert_eq!(packets.len() * 1024, delay + length + padding);
            assert!(padding < 1024);
            let mut decoder = open_decoder(&audio_params(CodecId::Aac, 48_000)).expect("open");
            let mut got = Vec::new();
            for packet in &packets {
                for output in decoder.push(packet).expect("decode") {
                    let Output::Audio(audio) = output else {
                        panic!("audio");
                    };
                    got.extend_from_slice(audio.pcm.as_f32().expect("f32"));
                }
            }
            if length < 48_000 {
                continue;
            }
            let end = length - 1024;
            let power = |samples: &[f32]| samples.iter().map(|s| s * s).sum::<f32>();
            let apart: Vec<f32> = got[delay + end..delay + length]
                .iter()
                .zip(&tone[end..])
                .map(|(got, tone)| got - tone)
                .collect();
            assert!(
                power(&apart) < 0.05 * power(&tone[end..]),
                "{length}: the end is not the tone's"
            );
        }
    }

    #[test]
    fn a_cancelled_encoder_accepts_nothing() {
        let mut encoder = open_encoder(&audio_params(CodecId::Pcm, 48_000)).expect("open");
        encoder.cancel_flag().store(true, Ordering::Relaxed);
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.25]).expect("pcm");
        assert_eq!(
            encoder.push(&AudioInput { pcm }),
            Err(CodecError::Cancelled)
        );
    }

    #[test]
    fn the_wrong_sample_rate_leaves_the_buffer_empty() {
        let mut encoder = open_encoder(&audio_params(CodecId::Pcm, 48_000)).expect("open");
        let pcm = Pcm::from_f32(44_100, ChannelLayout::mono(), vec![0.25]).expect("pcm");
        assert_eq!(
            encoder.push(&AudioInput { pcm }),
            Err(CodecError::InvalidApi {
                what: "audio format"
            })
        );
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.25]).expect("pcm");
        let packets = encoder.push(&AudioInput { pcm }).expect("push");
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data.len(), 4);
    }

    #[test]
    fn reset_drops_a_partial_aac_frame() {
        let mut encoder = open_encoder(&audio_params(CodecId::Aac, 48_000)).expect("open");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.2; 100]).expect("pcm");
        assert!(
            encoder
                .push(&AudioInput { pcm })
                .expect("partial")
                .is_empty()
        );
        encoder.reset();
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.2; 100]).expect("pcm");
        assert!(encoder.push(&AudioInput { pcm }).expect("again").is_empty());
        let drained = encoder.drain().expect("drain");
        assert!(!drained.is_empty());
        assert!(encoder.drain().expect("second").is_empty());
    }

    /// An 8-byte E-AC-3 syncframe header: `frmsiz` 3 (four words), then
    /// `strmtyp`, `substreamid`, and `numblkscod` as given.
    fn eac3_head(strmtyp: u8, substreamid: u8, numblkscod: u8) -> [u8; 8] {
        let mut frame = [0u8; 8];
        frame[0] = 0x0b;
        frame[1] = 0x77;
        frame[2] = strmtyp << 6 | substreamid << 3;
        frame[3] = 3;
        frame[4] = numblkscod << 4;
        frame[5] = 11 << 3;
        frame
    }

    #[test]
    fn an_eac3_syncframe_asks_for_its_own_block_count() {
        let mut frame = eac3_head(0, 0, 1);
        assert_eq!(eac3_packet_frames(&frame), Some(512));
        frame[4] = 0b0011_0000;
        assert_eq!(eac3_packet_frames(&frame), Some(1536));
        frame[4] = 0b1100_0000;
        assert_eq!(eac3_packet_frames(&frame), None);
        frame[5] = 8 << 3;
        frame[4] = 0;
        assert_eq!(eac3_packet_frames(&frame), None);
    }

    /// Several one-block syncframes in one MP4 sample add up. A dependent
    /// substream and a second program cover the same time and add nothing.
    #[test]
    fn an_eac3_packet_of_short_syncframes_counts_each_one() {
        let mut packet = Vec::new();
        for _ in 0..3 {
            packet.extend_from_slice(&eac3_head(0, 0, 0));
            packet.extend_from_slice(&eac3_head(1, 0, 0));
            packet.extend_from_slice(&eac3_head(0, 1, 0));
        }
        assert_eq!(eac3_packet_frames(&packet), Some(768));
        packet.push(0);
        assert_eq!(eac3_packet_frames(&packet), None, "a trailing stray byte");
        assert_eq!(eac3_packet_frames(&eac3_head(1, 0, 3)), None);
    }

    #[test]
    fn vorbis_is_declined() {
        let err = match open_encoder(&audio_params(CodecId::Vorbis, 48_000)) {
            Err(err) => err,
            Ok(_) => panic!("vorbis"),
        };
        assert_eq!(err, CodecError::Unsupported { what: "vorbis" });
    }
}
