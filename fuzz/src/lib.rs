//! What the fuzz targets share: turning the fuzzer's bytes into codec
//! parameters and packets, and driving a decoder or demuxer through open,
//! read, seek, reset and drain.
//!
//! A codec target's input is a small header, the extradata, then packets:
//!
//! ```text
//! byte 0      sample rate (bits 0-2), channel layout (bits 3-4),
//!             NAL length size (bits 5-6), reset halfway (bit 7)
//! bytes 1-2   width and height, in 16-sample steps from 16
//! bytes 3-4   extradata length, little-endian
//! ...         the extradata
//! ...         packets, each a little-endian u16 length and that many bytes;
//!             a length past the end takes the rest
//! ```
//!
//! Only a panic, a hang, an out-of-memory or a sanitizer report is a
//! finding. An error from the codec or the container is the expected answer
//! to most inputs.

use cutlass_codec::access::{ChannelLayout, CodecParams, Packet};
use cutlass_codec::CodecId;
use cutlass_container::{Demux, SeekTo};
use cutlass_decode::DecodeFactory;

/// At most this many packets go into one decoder or come out of one demuxer
/// per read pass, so one input stays fast.
const MAX_PACKETS: usize = 64;

const SAMPLE_RATES: [u32; 8] = [8_000, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000];

/// The fuzzer's bytes split into parameters and packets.
pub struct CodecInput<'a> {
    pub params: CodecParams,
    pub packets: Vec<&'a [u8]>,
    pub reset_halfway: bool,
}

/// Splits `data` as the module docs lay out. `None` when the header is
/// not all there.
#[must_use]
pub fn codec_input(codec: CodecId, video: bool, data: &[u8]) -> Option<CodecInput<'_>> {
    let (&[flags, width, height, extra_low, extra_high], rest) = data.split_first_chunk::<5>()?;
    let extra_len = usize::from(u16::from_le_bytes([extra_low, extra_high]));
    let extra = rest.get(..extra_len.min(rest.len()))?;
    let mut rest = &rest[extra.len()..];
    let mut params = if video {
        let width = (u32::from(width) % 64 + 1) * 16;
        let height = (u32::from(height) % 64 + 1) * 16;
        CodecParams::video(codec, width, height)
    } else {
        let rate = SAMPLE_RATES[usize::from(flags & 7)];
        let layout = match (flags >> 3) & 3 {
            0 => ChannelLayout::mono(),
            1 => ChannelLayout::stereo(),
            _ => ChannelLayout::five_one(),
        };
        CodecParams::audio(codec, rate, layout)
    };
    params.extra = extra.to_vec();
    params.nal_length_size = [0, 1, 2, 4][usize::from((flags >> 5) & 3)];
    let mut packets = Vec::new();
    while !rest.is_empty() && packets.len() < MAX_PACKETS {
        let Some((&[low, high], body)) = rest.split_first_chunk::<2>() else {
            packets.push(rest);
            break;
        };
        let len = usize::from(u16::from_le_bytes([low, high])).min(body.len());
        packets.push(&body[..len]);
        rest = &body[len..];
    }
    Some(CodecInput {
        params,
        packets,
        reset_halfway: flags & 0x80 != 0,
    })
}

/// Opens the decoders `register` adds for `codec` (the engine's opener, and
/// the video opener when there is one) and pushes every packet into each,
/// as audio or video and as a still, then drains.
pub fn decode(register: fn(&mut DecodeFactory), codec: CodecId, video: bool, data: &[u8]) {
    let Some(input) = codec_input(codec, video, data) else {
        return;
    };
    let mut factory = DecodeFactory::new();
    register(&mut factory);
    let half = input.packets.len() / 2;
    if let Ok(mut decoder) = factory.open(&input.params) {
        for (index, bytes) in input.packets.iter().enumerate() {
            if input.reset_halfway && index == half {
                decoder.reset();
            }
            let packet = packet(bytes, index, video);
            let _ = decoder.push(&packet);
            let _ = decoder.decode_picture(&packet);
        }
        let _ = decoder.drain();
    }
    if let Ok(mut decoder) = factory.open_video(&input.params) {
        for (index, bytes) in input.packets.iter().enumerate() {
            if input.reset_halfway && index == half {
                decoder.reset();
            }
            let _ = decoder.push(&packet(bytes, index, video));
        }
        let _ = decoder.drain();
    }
}

fn packet(bytes: &[u8], index: usize, video: bool) -> Packet {
    let pts = i64::try_from(index).unwrap_or(0);
    if video {
        Packet::video(bytes.to_vec(), pts, 1, 30, index == 0)
    } else {
        Packet::audio(bytes.to_vec(), pts * 1024, 1024, 48_000)
    }
}

/// Asks for the file's clock, reads up to [`MAX_PACKETS`] packets, seeks
/// every track to a time drawn from `data`'s last bytes and reads a few
/// more, then seeks to the start and reads again. Whatever `open` returned, nothing may panic.
pub fn exercise(demux: &mut dyn Demux, data: &[u8]) {
    let _ = demux.clock();
    for _ in 0..MAX_PACKETS {
        match demux.read_packet() {
            Ok(Some(_)) => {}
            Ok(None) | Err(_) => break,
        }
    }
    let tail = data.len().saturating_sub(8);
    let time = data
        .get(tail..)
        .and_then(|bytes| <[u8; 8]>::try_from(bytes).ok())
        .map_or(0, i64::from_le_bytes);
    let tracks: Vec<u32> = demux
        .streams()
        .iter()
        .map(|stream| stream.id().get())
        .collect();
    for track in tracks {
        for to in [time, time.wrapping_abs() % 1_000_000, 0, -1, i64::MAX] {
            if demux.seek(SeekTo { track, time: to, end: None }).is_ok() {
                for _ in 0..4 {
                    if !matches!(demux.read_packet(), Ok(Some(_))) {
                        break;
                    }
                }
            }
        }
    }
    let _ = demux.consumed();
    demux.cancel();
    let _ = demux.read_packet();
}
