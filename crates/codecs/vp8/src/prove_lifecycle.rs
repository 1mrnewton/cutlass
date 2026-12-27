//! Lifecycle, malformed input, cancel, and the decoder fuzz run.

use std::sync::atomic::Ordering;

use cutlass_decode::video::VideoDecoder;
use cutlass_decode::{CodecError, CodecId, CodecParams, Packet};
use cutlass_encode::PixelFormat;
use cutlass_encode::video::{VideoEncoder, VideoInput};

use crate::decode::Decoder;
use crate::prove::{Ivf, decode_shown};
use crate::prove_encode::{crop, encode_synthetic, synthetic};
use crate::{Vp8Decoder, Vp8Encoder, Vp8Options};

fn input(width: u32, height: u32, t: u32) -> VideoInput {
    VideoInput {
        frame: synthetic(width, height, t),
        pts: i64::from(t),
        duration: 1,
        timescale: 30,
    }
}

fn pack(picture: &crate::Picture) -> Vec<u8> {
    let mut out = Vec::new();
    crop(&picture.frame, picture.width, picture.height, &mut out);
    out
}

#[test]
fn reset_drops_references() {
    let (frames, _) = encode_synthetic(48, 32, 3, Vp8Options::default());
    let mut decoder = Decoder::new();
    decoder.decode(&frames[0]).expect("key");
    decoder.decode(&frames[1]).expect("inter");
    decoder.reset();
    assert!(matches!(
        decoder.decode(&frames[2]),
        Err(CodecError::Malformed { .. })
    ));
    assert!(decoder.decode(&frames[0]).expect("key again").is_some());
}

#[test]
fn failed_frames_leave_the_decoder_as_it_was() {
    let (frames, _) = encode_synthetic(64, 48, 4, Vp8Options::default());
    let mut clean = Decoder::new();
    let want: Vec<_> = frames
        .iter()
        .map(|f| pack(&clean.decode(f).expect("clean").expect("shown")))
        .collect();
    let mut decoder = Decoder::new();
    for (index, frame) in frames.iter().enumerate() {
        // Before each good frame, frames that must fail.
        let truncated = &frame[..frame.len().min(5)];
        let mut lying = frame.clone();
        // A first partition longer than the packet.
        lying[0] |= 0xe0;
        lying[1] = 0xff;
        lying[2] = 0xff;
        for bad in [&[][..], &[0x00][..], truncated, &lying[..]] {
            assert!(decoder.decode(bad).is_err(), "frame {index}: {bad:?}");
        }
        let got = pack(&decoder.decode(frame).expect("good").expect("shown"));
        assert_eq!(got, want[index], "frame {index}");
    }
}

/// The bytes of a frame before its token partitions: the tag (and the key
/// frame's start code and size) and the first partition.
fn head_len(frame: &[u8]) -> usize {
    let tag = crate::header::parse_tag(frame).expect("tag");
    (if tag.key { 10 } else { 3 }) + tag.first_size
}

/// A partition that ends before its macroblocks do gave a picture made of
/// zeros, so that ten bytes bought a decode of 67 million pixels.
#[test]
fn partitions_that_run_out_are_errors() {
    // An 8192x8192 key frame with an empty first partition.
    let tiny = [0x10, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x00, 0x20, 0x00, 0x20];
    assert!(matches!(
        Decoder::new().decode(&tiny),
        Err(CodecError::Truncated { .. })
    ));

    let (frames, _) = encode_synthetic(320, 240, 3, Vp8Options::default());
    let mut decoder = Decoder::new();
    for (index, frame) in frames.iter().enumerate() {
        let head = head_len(frame);
        assert!(frame.len() > head + 64, "frame {index} has tokens");
        // Its token partition cut after 4 bytes, and halfway.
        for keep in [head, head + 4, (head + frame.len()) / 2] {
            assert!(
                matches!(
                    decoder.decode(&frame[..keep]),
                    Err(CodecError::Truncated { .. })
                ),
                "frame {index}, {keep} of {} bytes",
                frame.len()
            );
        }
        // Its first partition cut halfway, and the tag's size with it.
        let tag = u32::from_le_bytes([frame[0], frame[1], frame[2], 0]);
        let (size, short) = (tag >> 5, tag >> 6);
        let start = head - size as usize;
        let mut cut = frame.clone();
        cut.drain(start + short as usize..head);
        cut[..3].copy_from_slice(&((tag & 31) | (short << 5)).to_le_bytes()[..3]);
        assert!(
            matches!(decoder.decode(&cut), Err(CodecError::Truncated { .. })),
            "frame {index}, first partition"
        );
        // The decoder is as it was: the whole frame still decodes.
        assert!(decoder.decode(frame).expect("whole").is_some());
    }
}

#[test]
fn malformed_headers_are_rejected() {
    let (frames, _) = encode_synthetic(48, 32, 2, Vp8Options::default());
    let key = &frames[0];
    let mut decoder = Decoder::new();
    // An inter frame before any key frame.
    assert!(matches!(
        decoder.decode(&frames[1]),
        Err(CodecError::Malformed { .. })
    ));
    // A wrong start code.
    let mut bad = key.clone();
    bad[3] ^= 0xff;
    assert!(matches!(
        decoder.decode(&bad),
        Err(CodecError::Malformed { .. })
    ));
    // A zero size.
    let mut bad = key.clone();
    bad[6] = 0;
    bad[7] = 0;
    assert!(decoder.decode(&bad).is_err());
    // Eight partitions declared with no room for their sizes.
    let mut bad = key[..12].to_vec();
    bad.extend_from_slice(&[0xff; 4]);
    assert!(decoder.decode(&bad).is_err());
    // A version above 3 is not VP8.
    let mut bad = key.clone();
    bad[0] |= 0x0e;
    assert!(decoder.decode(&bad).is_err());
    // An area over the limit, with the decoder unchanged after it.
    let mut limited = Decoder::with_max_pixels(48 * 32 - 1);
    assert!(matches!(limited.decode(key), Err(CodecError::Limit { .. })));
    let mut enough = Decoder::with_max_pixels(48 * 32);
    assert!(enough.decode(key).expect("at the limit").is_some());
    assert!(decoder.decode(key).expect("still decodes").is_some());
}

#[test]
fn size_changes_at_key_frames() {
    let (a, ra) = encode_synthetic(48, 32, 3, Vp8Options::default());
    let (b, rb) = encode_synthetic(33, 47, 3, Vp8Options::default());
    let mut decoder = Decoder::new();
    let mut got = Vec::new();
    for frame in a.iter().chain(&b) {
        got.extend(pack(&decoder.decode(frame).expect("frame").expect("shown")));
    }
    let mut want = ra;
    want.extend(rb);
    assert_eq!(got, want);
    assert_eq!(decoder.size(), (33, 47));
}

#[test]
fn decoder_contract() {
    let (frames, recon) = encode_synthetic(40, 24, 3, Vp8Options::default());
    assert!(Vp8Decoder::open(&CodecParams::video(CodecId::Vp9, 40, 24)).is_err());
    assert!(matches!(
        Vp8Decoder::open(&CodecParams::video(CodecId::Vp8, 16384, 16)),
        Err(CodecError::Limit { .. })
    ));
    let mut decoder = Vp8Decoder::open(&CodecParams::video(CodecId::Vp8, 40, 24)).expect("open");
    assert_eq!(decoder.codec(), CodecId::Vp8);
    // An empty packet is a dropped frame.
    assert!(
        decoder
            .push(&Packet::video(Vec::new(), 0, 1, 30, false))
            .expect("empty")
            .is_empty()
    );
    let mut got = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        let out = decoder
            .push(&Packet::video(frame.clone(), 7 + i as i64, 2, 60, i == 0))
            .expect("push");
        assert_eq!(out.len(), 1);
        assert_eq!(
            (out[0].pts, out[0].duration, out[0].timescale),
            (7 + i as i64, 2, 60)
        );
        let f = &out[0].frame;
        assert_eq!((f.width, f.height), (40, 24));
        got.extend_from_slice(&f.y.samples);
        got.extend_from_slice(&f.u.samples);
        got.extend_from_slice(&f.v.samples);
    }
    assert_eq!(got, recon);
    assert!(decoder.drain().expect("drain").is_empty());
    assert!(decoder.drain().expect("drain twice").is_empty());
    decoder.reset();
    assert!(
        decoder
            .push(&Packet::video(frames[1].clone(), 0, 1, 30, false))
            .is_err()
    );
    decoder.cancel_flag().store(true, Ordering::Relaxed);
    assert!(matches!(
        decoder.push(&Packet::video(frames[0].clone(), 0, 1, 30, true)),
        Err(CodecError::Cancelled)
    ));
}

#[test]
fn encoder_contract() {
    let (w, h) = (48, 32);
    assert!(Vp8Encoder::open(&CodecParams::video(CodecId::Vp9, w, h)).is_err());
    assert!(Vp8Encoder::with_options(0, h, Vp8Options::default()).is_err());
    assert!(Vp8Encoder::with_options(16384, h, Vp8Options::default()).is_err());
    let bad_parts = Vp8Options {
        partitions: 3,
        ..Vp8Options::default()
    };
    assert!(Vp8Encoder::with_options(w, h, bad_parts).is_err());
    let mut encoder = Vp8Encoder::open(&CodecParams::video(CodecId::Vp8, w, h)).expect("open");
    assert_eq!(encoder.codec(), CodecId::Vp8);
    // A picture of the wrong size fails and adds nothing.
    assert!(matches!(
        encoder.push(&input(w + 2, h, 0)),
        Err(CodecError::InvalidApi { .. })
    ));
    let first: Vec<_> = (0..4)
        .map(|t| {
            let out = encoder.push(&input(w, h, t)).expect("push");
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].pts, i64::from(t));
            out[0].clone()
        })
        .collect();
    assert!(first[0].keyframe && !first[1].keyframe);
    assert!(encoder.drain().expect("drain").is_empty());
    assert!(encoder.drain().expect("drain twice").is_empty());
    // Reset starts over with a key frame and the same bytes.
    encoder.reset();
    for (t, want) in first.iter().enumerate() {
        let out = encoder.push(&input(w, h, t as u32)).expect("again");
        assert_eq!(out[0].data, want.data, "frame {t}");
    }
    // Bitrate mode needs a clock.
    let mut rated = Vp8Encoder::with_options(
        w,
        h,
        Vp8Options {
            bitrate: 100_000,
            ..Vp8Options::default()
        },
    )
    .expect("open");
    let mut clockless = input(w, h, 0);
    clockless.duration = 0;
    assert!(rated.push(&clockless).is_err());
    assert_eq!(input(w, h, 0).frame.format, PixelFormat::Yuv420p);
    encoder.cancel_flag().store(true, Ordering::Relaxed);
    assert!(matches!(
        encoder.push(&input(w, h, 9)),
        Err(CodecError::Cancelled)
    ));
    encoder.reset();
    assert!(
        matches!(encoder.push(&input(w, h, 9)), Err(CodecError::Cancelled)),
        "reset keeps the raised flag"
    );
}

/// The rate control counts bytes without overflowing, whatever the frame
/// clock and bitrate say a frame may spend.
#[test]
fn bitrate_mode_takes_any_frame_duration() {
    let (w, h) = (16, 16);
    for (bitrate, duration) in [(u32::MAX, i64::MAX), (50_000_000, i64::from(u32::MAX))] {
        let opts = Vp8Options {
            bitrate,
            ..Vp8Options::default()
        };
        let mut encoder = Vp8Encoder::with_options(w, h, opts).expect("open");
        let mut decoder = Decoder::new();
        for t in 0..400 {
            let mut frame = input(w, h, t % 4);
            frame.duration = duration;
            frame.timescale = 1;
            let out = encoder.push(&frame).expect("push");
            assert_eq!(out.len(), 1);
            assert!(decoder.decode(&out[0].data).expect("decode").is_some());
        }
    }
}

/// A picture whose planes hold fewer samples than its size fails the push
/// and adds nothing.
#[test]
fn a_picture_with_short_planes_is_refused() {
    let (w, h) = (32, 32);
    let mut encoder = Vp8Encoder::with_options(w, h, Vp8Options::default()).expect("open");
    let mut short_luma = input(w, h, 0);
    short_luma.frame.y = synthetic(16, 16, 0).y;
    let mut short_chroma = input(w, h, 0);
    short_chroma.frame.v = synthetic(2, 2, 0).v;
    let mut narrow_stride = input(w, h, 0);
    narrow_stride.frame.y.stride = 31;
    let mut missing_row = input(w, h, 0);
    missing_row.frame.u.stride = 17;
    for bad in [short_luma, short_chroma, narrow_stride, missing_row] {
        assert!(matches!(
            encoder.push(&bad),
            Err(CodecError::InvalidApi { .. })
        ));
    }
    let mut fresh = Vp8Encoder::with_options(w, h, Vp8Options::default()).expect("open");
    let want = fresh.push(&input(w, h, 0)).expect("push");
    assert_eq!(encoder.push(&input(w, h, 0)).expect("push"), want);
}

#[test]
fn hidden_frames_produce_no_picture() {
    let (frames, _) = encode_synthetic(32, 32, 2, Vp8Options::default());
    let mut hidden = frames[1].clone();
    hidden[0] &= !0x10;
    let mut decoder = Decoder::new();
    decoder.decode(&frames[0]).expect("key");
    assert!(decoder.decode(&hidden).expect("hidden").is_none());
    let stream = Ivf {
        width: 32,
        height: 32,
        frames: vec![frames[0].clone(), hidden],
    };
    assert_eq!(decode_shown(&stream).len(), 32 * 32 * 3 / 2);
}

/// The fuzz corpus: small streams over every coding path the encoder has.
fn fuzz_corpus() -> Vec<Vec<Vec<u8>>> {
    let mut streams = Vec::new();
    for (w, h, opts) in [
        (48, 32, Vp8Options::default()),
        (
            33,
            17,
            Vp8Options {
                quantizer: 4,
                partitions: 4,
                golden_interval: 2,
                ..Vp8Options::default()
            },
        ),
        (
            16,
            16,
            Vp8Options {
                quantizer: 100,
                keyframe_interval: 2,
                ..Vp8Options::default()
            },
        ),
    ] {
        streams.push(encode_synthetic(w, h, 4, opts).0);
    }
    streams
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
}

fn mutate(rng: &mut Rng, frame: &[u8]) -> Vec<u8> {
    let mut bytes = frame.to_vec();
    for _ in 0..=rng.below(4) {
        if bytes.is_empty() {
            bytes.push(rng.byte());
            continue;
        }
        match rng.below(6) {
            0 => {
                let at = rng.below(bytes.len());
                bytes[at] ^= 1 << rng.below(8);
            }
            1 => {
                let at = rng.below(bytes.len());
                bytes[at] = rng.byte();
            }
            2 => {
                let at = rng.below(bytes.len());
                bytes.truncate(at);
            }
            3 => {
                let at = rng.below(bytes.len() + 1);
                bytes.insert(at, rng.byte());
            }
            4 => {
                // Mostly the header, where the sizes and flags are.
                let at = rng.below(bytes.len().min(24));
                bytes[at] = rng.byte();
            }
            _ => {
                let extra: Vec<u8> = (0..rng.below(32)).map(|_| rng.byte()).collect();
                bytes.extend(extra);
            }
        }
    }
    bytes
}

/// A seed written in decimal or `0x` hex, with optional `_` separators.
fn parse_seed(text: &str) -> Option<u64> {
    let text = text.trim().replace('_', "");
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

/// The fuzz seed in `name`; a value that does not parse fails the run
/// instead of silently using `default`.
fn env_seed(name: &str, default: u64) -> u64 {
    match std::env::var(name) {
        Ok(text) => parse_seed(&text).unwrap_or_else(|| panic!("{name}={text} is not a seed")),
        Err(_) => default,
    }
}

#[test]
fn seeds_read_decimal_and_hex() {
    assert_eq!(parse_seed("0x5650_384b_4559"), Some(0x5650_384b_4559));
    assert_eq!(parse_seed("0X1f"), Some(31));
    assert_eq!(parse_seed(" 1234 "), Some(1234));
    assert_eq!(parse_seed("0xzz"), None);
    assert_eq!(parse_seed("seed"), None);
}

/// `VP8_FUZZ_SECS` (default 2) and `VP8_FUZZ_SEED`.
#[test]
fn decoder_fuzz_does_not_panic() {
    let secs = std::env::var("VP8_FUZZ_SECS")
        .ok()
        .and_then(|t| t.parse::<u64>().ok())
        .unwrap_or(2);
    let seed = env_seed("VP8_FUZZ_SEED", 0x5650_3800_f22d);
    let corpus = fuzz_corpus();
    let mut rng = Rng(seed.max(1));
    let started = std::time::Instant::now();
    let limit = std::time::Duration::from_secs(secs);
    let (mut inputs, mut pictures, mut errors) = (0u64, 0u64, 0u64);
    while started.elapsed() < limit {
        let stream = &corpus[rng.below(corpus.len())];
        // Decode a good prefix, then mutated frames, then check the
        // decoder still takes a good key frame.
        let mut decoder = Decoder::with_max_pixels(1 << 16);
        // The engine's decoder sees the same packets, with a random
        // container configuration.
        let mut params = CodecParams::video(CodecId::Vp8, 16, 16);
        params.extra = (0..rng.below(16)).map(|_| rng.byte()).collect();
        let mut engine = crate::EngineDecoder::open_limited(&params, 1 << 16).expect("engine");
        let prefix = rng.below(stream.len());
        for (i, frame) in stream[..prefix].iter().enumerate() {
            decoder.decode(frame).expect("corpus");
            let packet = Packet::video(frame.clone(), i as i64, 1, 30, i == 0);
            cutlass_decode::Decoder::push(&mut engine, &packet).expect("engine corpus");
        }
        for good in &stream[prefix..] {
            let bytes = if rng.below(3) == 0 {
                good.clone()
            } else if rng.below(16) == 0 {
                (0..rng.below(512)).map(|_| rng.byte()).collect()
            } else {
                mutate(&mut rng, good)
            };
            let packet = Packet::video(bytes.clone(), inputs as i64, 1, 30, false);
            let engine_out = cutlass_decode::Decoder::push(&mut engine, &packet);
            let core = decoder.decode(&bytes);
            // Both views of one decoder agree on picture, nothing, or error.
            match (&core, &engine_out) {
                (Ok(Some(_)), Ok(out)) => assert_eq!(out.len(), 1, "seed {seed:#x} input {inputs}"),
                (Ok(None), Ok(out)) => assert!(out.is_empty(), "seed {seed:#x} input {inputs}"),
                (Err(_), Err(_)) => {}
                // An empty packet is a dropped frame to the engine.
                (Err(_), Ok(out)) if bytes.is_empty() && out.is_empty() => {}
                _ => panic!(
                    "seed {seed:#x} input {inputs}: engine and core disagree: {} bytes, core {:?}, engine {:?}",
                    bytes.len(),
                    core.as_ref().map(Option::is_some),
                    engine_out.as_ref().map(Vec::len)
                ),
            }
            match core {
                Ok(Some(p)) => {
                    let (w, h) = decoder.size();
                    assert!(
                        p.width == w
                            && p.height == h
                            && p.frame.mbw == (w as usize).div_ceil(16)
                            && p.frame.mbh == (h as usize).div_ceil(16),
                        "seed {seed:#x} input {inputs}"
                    );
                    let _ = crate::decode::picture_frame(&p).expect("croppable");
                    pictures += 1;
                }
                Ok(None) => {}
                Err(_) => errors += 1,
            }
            inputs += 1;
        }
        let again = decoder.decode(&stream[0]).expect("key after noise");
        assert!(again.is_some(), "seed {seed:#x} input {inputs}");
    }
    eprintln!(
        "vp8 fuzz seed {seed:#x} seconds {secs} inputs {inputs} pictures {pictures} errors {errors} findings 0"
    );
}

/// `VP8_ENC_FUZZ_SECS` (default 2) and `VP8_ENC_FUZZ_SEED`: random
/// options (legal and not), sizes, content, and push, force-key, reset,
/// and drain orders. A refused open names an illegal option; every stream
/// decodes, one picture per shown frame, to the encoder's reconstruction.
#[test]
fn encoder_fuzz_does_not_panic() {
    let secs = std::env::var("VP8_ENC_FUZZ_SECS")
        .ok()
        .and_then(|t| t.parse::<u64>().ok())
        .unwrap_or(2);
    let seed = env_seed("VP8_ENC_FUZZ_SEED", 0x5650_3845_4e43);
    let mut rng = Rng(seed.max(1));
    let started = std::time::Instant::now();
    let limit = std::time::Duration::from_secs(secs);
    let (mut rounds, mut refused, mut frames, mut packets_out) = (0u64, 0u64, 0u64, 0u64);
    while started.elapsed() < limit {
        rounds += 1;
        let pick = |rng: &mut Rng, values: &[u32]| values[rng.below(values.len())];
        let hidden_altref = rng.below(3) == 0;
        let mut opts = Vp8Options {
            bitrate: pick(&mut rng, &[0, 0, 50_000, 400_000, 3_000_000]),
            quantizer: pick(&mut rng, &[0, 4, 24, 63, 127]) as u8,
            keyframe_interval: pick(&mut rng, &[0, 1, 2, 5, 150]),
            golden_interval: if hidden_altref {
                pick(&mut rng, &[2, 3, 5, 16])
            } else {
                pick(&mut rng, &[0, 1, 2, 3, 5, 16])
            },
            partitions: pick(&mut rng, &[1, 2, 4, 8]) as usize,
            speed: pick(&mut rng, &[0, 1, 2, 3]) as u8,
            segments: rng.below(2) == 0,
            version: pick(&mut rng, &[0, 0, 1, 2, 3]) as u8,
            hidden_altref,
            error_resilient: rng.below(4) == 0,
            sharpness: pick(&mut rng, &[0, 3, 7]) as u8,
            scale: [
                pick(&mut rng, &[0, 1, 3]) as u8,
                pick(&mut rng, &[0, 2, 3]) as u8,
            ],
            scene_cut: rng.below(2) == 0,
            copy_references: rng.below(3) == 0,
            hidden_golden: false,
            absolute_segments: false,
            color_space: rng.below(4) == 0,
            clamping_type: rng.below(4) == 0,
        };
        opts.hidden_golden = opts.hidden_altref && rng.below(2) == 0;
        opts.absolute_segments = opts.segments && rng.below(2) == 0;
        let mut width = pick(&mut rng, &[1, 2, 7, 16, 17, 33, 48, 80]);
        let mut height = pick(&mut rng, &[1, 3, 15, 16, 32, 47, 64]);
        // One round in eight breaks one setting.
        if rng.below(8) == 0 {
            match rng.below(9) {
                0 => opts.quantizer = 128 + rng.byte() % 128,
                1 => opts.partitions = pick(&mut rng, &[0, 3, 5, 9, 16]) as usize,
                2 => opts.version = 4 + rng.byte() % 252,
                3 => opts.sharpness = 8 + rng.byte() % 248,
                4 => opts.scale[rng.below(2)] = 4 + rng.byte() % 252,
                5 => {
                    opts.hidden_altref = true;
                    opts.golden_interval = pick(&mut rng, &[0, 1, 65, 1000]);
                }
                6 => width = 0,
                7 => height = 0,
                8 => match rng.below(3) {
                    0 => width = 16_384 + rng.below(4) as u32,
                    1 => {
                        opts.hidden_altref = false;
                        opts.hidden_golden = true;
                    }
                    _ => {
                        opts.segments = false;
                        opts.absolute_segments = true;
                    }
                },
                _ => unreachable!(),
            }
        }
        let legal = width > 0
            && height > 0
            && width <= 16_383
            && opts.quantizer <= 127
            && matches!(opts.partitions, 1 | 2 | 4 | 8)
            && opts.version <= 3
            && opts.sharpness <= 7
            && opts.scale.iter().all(|&s| s <= 3)
            && (!opts.hidden_altref || (2..=64).contains(&opts.golden_interval))
            && (!opts.hidden_golden || opts.hidden_altref)
            && (!opts.absolute_segments || opts.segments);
        let mut encoder = match Vp8Encoder::with_options(width, height, opts) {
            Ok(encoder) => encoder,
            Err(_) => {
                assert!(!legal, "seed {seed:#x} round {rounds}: refused {opts:?}");
                refused += 1;
                continue;
            }
        };
        assert!(legal, "seed {seed:#x} round {rounds}: accepted {opts:?}");
        let mut stream: Vec<Vec<u8>> = Vec::new();
        let check = |encoder: &Vp8Encoder, stream: &[Vec<u8>]| {
            let mut decoder = Decoder::new();
            let mut shown = 0;
            for frame in stream {
                if let Some(picture) = decoder.decode(frame).expect("our packets decode") {
                    let mut ours = Vec::new();
                    crop(&encoder.shown_recon[shown], width, height, &mut ours);
                    assert_eq!(pack(&picture), ours, "seed {seed:#x} round {rounds}");
                    shown += 1;
                }
            }
            assert_eq!(
                shown,
                encoder.shown_recon.len(),
                "seed {seed:#x} round {rounds}"
            );
        };
        for t in 0..1 + rng.below(12) as u32 {
            match rng.below(10) {
                0 => encoder.force_keyframe(),
                1 => {
                    check(&encoder, &stream);
                    encoder.reset();
                    stream.clear();
                    continue;
                }
                2 => {
                    stream.extend(encoder.drain().expect("drain").into_iter().map(|p| p.data));
                }
                _ => {}
            }
            let mut input = input(width, height, t);
            match rng.below(6) {
                // Noise, flat, or the moving picture.
                0 => {
                    for p in &mut input.frame.y.samples {
                        *p = rng.byte();
                    }
                }
                1 => {
                    let level = rng.byte();
                    input.frame.y.samples.fill(level);
                    input.frame.u.samples.fill(128);
                }
                _ => {}
            }
            input.duration = 1 + rng.below(3) as i64;
            if rng.below(20) == 0 {
                // A picture of another size is refused and changes nothing.
                let wrong = VideoInput {
                    frame: synthetic(width + 2, height, t),
                    ..input.clone()
                };
                assert!(encoder.push(&wrong).is_err());
            }
            let out = encoder.push(&input).expect("push");
            frames += 1;
            packets_out += out.len() as u64;
            stream.extend(out.into_iter().map(|p| p.data));
        }
        stream.extend(encoder.drain().expect("drain").into_iter().map(|p| p.data));
        check(&encoder, &stream);
    }
    eprintln!(
        "vp8 encoder fuzz seed {seed:#x} seconds {secs} rounds {rounds} refused {refused} frames {frames} packets {packets_out} findings 0"
    );
}
