//! The engine's picture: what the opener `register_decoders` adds returns.
//!
//! A stream reaches the engine in its own chroma layout and, above 8 bits,
//! at its own depth, two little-endian bytes a sample, with its colour
//! description. libx264 writes the 8- and 10-bit streams here and FFmpeg's
//! software decoder is the oracle; those comparisons skip when `ffmpeg` or
//! libx264 is missing. The 9- to 14-bit pictures are checked in `depth.rs`
//! and `chroma.rs` through [`assert_engine_samples`].

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use cutlass_decode::{
    CodecId, CodecParams, ColorMatrix, ColorPrimaries, ColorRange, DecodeFactory, Decoder, Output,
    Packet, PictureOutput, PictureSamples, PixelFormat, Transfer,
};

use crate::high10::{access_units, ffmpeg_bin};
use crate::register_decoders;

/// A decoder as the engine opens it.
fn engine() -> Box<dyn Decoder> {
    let mut params = CodecParams::video(CodecId::H264, 16, 16);
    params.nal_length_size = 0;
    let mut factory = DecodeFactory::new();
    register_decoders(&mut factory);
    factory.open(&params).expect("the engine's decoder")
}

fn pictures(outputs: Vec<Output>) -> Vec<PictureOutput> {
    outputs
        .into_iter()
        .map(|output| match output {
            Output::Picture(picture) => picture,
            Output::Audio(_) => panic!("audio from a video decoder"),
        })
        .collect()
}

/// Every picture of `units`, as the engine takes them, on `decoder`.
fn decode_on(decoder: &mut dyn Decoder, units: &[Vec<u8>]) -> Vec<PictureOutput> {
    let mut out = Vec::new();
    for (index, unit) in units.iter().enumerate() {
        let packet = Packet::video(unit.clone(), index as i64, 1, 30, index == 0);
        let pushed = decoder
            .push(&packet)
            .unwrap_or_else(|err| panic!("access unit {index}: {err}"));
        out.extend(pictures(pushed));
    }
    out.extend(pictures(decoder.drain().expect("drain")));
    out
}

fn bytes(picture: &PictureOutput) -> &[u8] {
    let PictureSamples::Cpu(bytes) = picture.samples() else {
        panic!("the engine's picture is not on the CPU");
    };
    bytes
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

/// The planes of a picture `bits` deep a test reads elsewhere, `want`,
/// must reach the engine as `pixel`: 9 and 11 bits one bit up, 13 and 14
/// bits down to 12, the rest as they are.
pub(crate) fn assert_engine_samples(
    annex: &[u8],
    bits: u32,
    pixel: PixelFormat,
    want: [&[u16]; 3],
) {
    let mut decoder = engine();
    let got = decode_on(decoder.as_mut(), &[annex.to_vec()]);
    assert_eq!(got.len(), 1, "{bits}-bit: pictures");
    let picture = &got[0];
    assert_eq!(picture.info().pixel, pixel, "{bits}-bit: format");
    let moved = |sample: u16| match bits {
        9 | 11 => sample << 1,
        13 => sample >> 1,
        14 => sample >> 2,
        _ => sample,
    };
    let expect: Vec<u16> = want
        .iter()
        .flat_map(|plane| plane.iter().map(|s| moved(*s)))
        .collect();
    if bits == 8 {
        let eight: Vec<u16> = bytes(picture).iter().map(|b| u16::from(*b)).collect();
        assert_eq!(eight, expect, "{bits}-bit: samples");
    } else {
        assert_eq!(words(bytes(picture)), expect, "{bits}-bit: samples");
    }
}

struct Case {
    pix: &'static str,
    profile: &'static str,
    size: (u32, u32),
    pixel: PixelFormat,
    /// Full range (`fullrange=on`) instead of studio swing.
    full: bool,
}

const CASES: &[Case] = &[
    Case {
        pix: "yuv420p",
        profile: "high",
        size: (96, 64),
        pixel: PixelFormat::Yuv420p,
        full: false,
    },
    Case {
        pix: "yuv420p10le",
        profile: "high10",
        size: (96, 64),
        pixel: PixelFormat::Yuv420p10,
        full: false,
    },
    Case {
        pix: "yuv420p10le",
        profile: "high10",
        size: (66, 46),
        pixel: PixelFormat::Yuv420p10,
        full: true,
    },
    Case {
        pix: "yuv422p",
        profile: "high422",
        size: (96, 64),
        pixel: PixelFormat::Yuv422p,
        full: false,
    },
    // Sizes that are not whole macroblocks, so the stream crops.
    Case {
        pix: "yuv422p10le",
        profile: "high422",
        size: (96, 62),
        pixel: PixelFormat::Yuv422p10,
        full: false,
    },
    Case {
        pix: "yuv444p",
        profile: "high444",
        size: (96, 64),
        pixel: PixelFormat::Yuv444p,
        full: false,
    },
    Case {
        pix: "yuv444p10le",
        profile: "high444",
        size: (98, 62),
        pixel: PixelFormat::Yuv444p10,
        full: true,
    },
];

const FRAMES: usize = 12;

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "cutlass-h264-native-{name}-{}.h264",
        std::process::id()
    ))
}

/// `FRAMES` pictures of a moving test pattern written by libx264 with B
/// pictures, BT.2020 primaries, the PQ transfer and the BT.2020 matrix.
fn x264(ffmpeg: &Path, case: &Case, path: &Path) -> Option<Vec<u8>> {
    let (w, h) = case.size;
    let range = if case.full { "on" } else { "off" };
    let status = Command::new(ffmpeg)
        .args(["-y", "-v", "error", "-f", "lavfi", "-i"])
        .arg(format!("testsrc2=size={w}x{h}:rate=30"))
        .args(["-frames:v", &FRAMES.to_string(), "-c:v", "libx264"])
        .args(["-profile:v", case.profile, "-pix_fmt", case.pix])
        .arg("-x264-params")
        .arg(format!(
            "bframes=2:keyint=6:fullrange={range}:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc"
        ))
        .args(["-f", "h264"])
        .arg(path)
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    std::fs::read(path).ok()
}

/// Every picture FFmpeg decodes from `path`, in `pix`, one buffer each.
fn ffmpeg_frames(ffmpeg: &Path, path: &Path, pix: &str, frame_len: usize) -> Vec<Vec<u8>> {
    let raw = Command::new(ffmpeg)
        .args(["-v", "error", "-hwaccel", "none", "-threads", "1", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", pix, "-"])
        .stdout(Stdio::piped())
        .output()
        .expect("ffmpeg");
    assert!(raw.status.success(), "ffmpeg did not decode {pix}");
    assert_eq!(raw.stdout.len() % frame_len, 0, "{pix}: a part picture");
    raw.stdout.chunks(frame_len).map(<[u8]>::to_vec).collect()
}

fn frame_len(case: &Case) -> usize {
    cutlass_decode::picture_byte_len(case.size.0, case.size.1, case.pixel).expect("length")
}

#[test]
fn x264_streams_reach_the_engine_at_their_own_depth_layout_and_colour() {
    let Some(ffmpeg) = ffmpeg_bin() else {
        eprintln!("skipped: ffmpeg is not installed");
        return;
    };
    for (index, case) in CASES.iter().enumerate() {
        let name = format!("{} {}x{}", case.pix, case.size.0, case.size.1);
        let path = scratch(&index.to_string());
        let Some(annex) = x264(&ffmpeg, case, &path) else {
            eprintln!("skipped {name}: libx264 did not write it");
            continue;
        };
        let want = ffmpeg_frames(&ffmpeg, &path, case.pix, frame_len(case));
        let _ = std::fs::remove_file(&path);
        let got = decode_on(engine().as_mut(), &access_units(&annex));
        assert_eq!(got.len(), FRAMES, "{name}: pictures");
        assert_eq!(want.len(), FRAMES, "{name}: FFmpeg's pictures");
        for (at, (picture, want)) in got.iter().zip(&want).enumerate() {
            let info = picture.info();
            assert_eq!(info.pixel, case.pixel, "{name} picture {at}: format");
            assert_eq!((info.width, info.height), case.size, "{name}: size");
            assert!(
                bytes(picture) == want.as_slice(),
                "{name} picture {at}: samples"
            );
            assert_eq!(info.primaries, ColorPrimaries::Bt2020, "{name}");
            assert_eq!(info.transfer, Transfer::Pq, "{name}");
            assert_eq!(info.matrix, ColorMatrix::Bt2020, "{name}");
            assert_eq!(
                (info.cicp_primaries, info.cicp_transfer, info.cicp_matrix),
                (9, 16, 9)
            );
            let range = if case.full {
                ColorRange::Full
            } else {
                ColorRange::Limited
            };
            assert_eq!(info.range, range, "{name}");
        }
    }
}

/// A stream that goes from 8 bits to 10 at a new sequence: each picture
/// reaches the engine at the depth of its own sequence.
#[test]
fn a_new_sequence_changes_the_depth_the_engine_gets() {
    let Some(ffmpeg) = ffmpeg_bin() else {
        eprintln!("skipped: ffmpeg is not installed");
        return;
    };
    let (eight, ten) = (&CASES[0], &CASES[2]);
    let (eight_path, ten_path) = (scratch("switch8"), scratch("switch10"));
    let (Some(eight_annex), Some(ten_annex)) = (
        x264(&ffmpeg, eight, &eight_path),
        x264(&ffmpeg, ten, &ten_path),
    ) else {
        eprintln!("skipped: libx264 did not write both streams");
        return;
    };
    let mut want = ffmpeg_frames(&ffmpeg, &eight_path, eight.pix, frame_len(eight));
    want.extend(ffmpeg_frames(&ffmpeg, &ten_path, ten.pix, frame_len(ten)));
    let _ = std::fs::remove_file(&eight_path);
    let _ = std::fs::remove_file(&ten_path);
    let mut decoder = engine();
    let mut got = Vec::new();
    for annex in [&eight_annex, &ten_annex, &eight_annex] {
        let units = access_units(annex);
        for (index, unit) in units.iter().enumerate() {
            let packet = Packet::video(unit.clone(), got.len() as i64, 1, 30, index == 0);
            got.extend(pictures(decoder.push(&packet).expect("push")));
        }
    }
    got.extend(pictures(decoder.drain().expect("drain")));
    want.extend(want[..FRAMES].to_vec());
    assert_eq!(got.len(), want.len());
    for (at, (picture, want)) in got.iter().zip(&want).enumerate() {
        let pixel = if (FRAMES..2 * FRAMES).contains(&at) {
            PixelFormat::Yuv420p10
        } else {
            PixelFormat::Yuv420p
        };
        assert_eq!(picture.info().pixel, pixel, "picture {at}");
        assert!(bytes(picture) == want.as_slice(), "picture {at}: samples");
    }
}

/// Damaged 10-bit streams: the engine's decoder returns an error or
/// pictures, never a panic, and every picture it returns is 10-bit 4:2:0
/// of the stream's size with every sample inside 10 bits.
#[test]
fn damaged_ten_bit_streams_fail_closed() {
    let Some(ffmpeg) = ffmpeg_bin() else {
        eprintln!("skipped: ffmpeg is not installed");
        return;
    };
    let case = &CASES[1];
    let path = scratch("damaged");
    let Some(annex) = x264(&ffmpeg, case, &path) else {
        eprintln!("skipped: libx264 did not write High 10");
        return;
    };
    let _ = std::fs::remove_file(&path);
    let units = access_units(&annex);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for round in 0..64 {
        let mut damaged = units.clone();
        let unit = (next() as usize) % damaged.len();
        match round % 3 {
            // Cut short.
            0 => {
                let keep = (next() as usize) % damaged[unit].len().max(1);
                damaged[unit].truncate(keep);
            }
            // Bytes overwritten.
            1 => {
                for _ in 0..4 {
                    let len = damaged[unit].len();
                    let at = 4 + (next() as usize) % len.saturating_sub(4).max(1);
                    if let Some(byte) = damaged[unit].get_mut(at) {
                        *byte = next() as u8;
                    }
                }
            }
            // A unit lost.
            _ => {
                damaged.remove(unit);
            }
        }
        let mut decoder = engine();
        let mut got = Vec::new();
        for (index, unit) in damaged.iter().enumerate() {
            let packet = Packet::video(unit.clone(), index as i64, 1, 30, index == 0);
            if let Ok(out) = decoder.push(&packet) {
                got.extend(pictures(out));
            }
        }
        if let Ok(out) = decoder.drain() {
            got.extend(pictures(out));
        }
        for picture in &got {
            let info = picture.info();
            assert_eq!(info.pixel, PixelFormat::Yuv420p10, "round {round}");
            assert_eq!((info.width, info.height), case.size, "round {round}");
            assert!(
                words(bytes(picture)).iter().all(|&s| s < 1024),
                "round {round}"
            );
        }
    }
}

#[test]
fn deep_samples_are_shifted_to_the_engines_depths() {
    use crate::dec::{Shift, wide_format};
    let formats = [PixelFormat::Yuv422p10, PixelFormat::Yuv422p12];
    assert_eq!(
        wide_format(9, formats),
        (PixelFormat::Yuv422p10, Shift::Up(1))
    );
    assert_eq!(
        wide_format(10, formats),
        (PixelFormat::Yuv422p10, Shift::Up(0))
    );
    assert_eq!(
        wide_format(11, formats),
        (PixelFormat::Yuv422p12, Shift::Up(1))
    );
    assert_eq!(
        wide_format(12, formats),
        (PixelFormat::Yuv422p12, Shift::Up(0))
    );
    assert_eq!(
        wide_format(13, formats),
        (PixelFormat::Yuv422p12, Shift::Down(1))
    );
    assert_eq!(
        wide_format(14, formats),
        (PixelFormat::Yuv422p12, Shift::Down(2))
    );
}
