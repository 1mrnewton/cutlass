//! The encoder's streams through this crate's decoder: every picture must
//! equal the encoder's reconstruction.

use cutlass_decode::{CodecId, CodecParams, Packet, VideoDecoder, Yuv420p};
use cutlass_encode::{VideoEncoder, VideoInput};

use super::HevcEncoder;
use crate::HevcDecoder;

/// A deterministic picture: gradients, texture, a moving square and a
/// little noise, so every tool has something to do.
pub fn scene(w: usize, h: usize, t: usize) -> Yuv420p {
    let mut seed = 0x9e37_79b9u64 ^ t as u64;
    let mut noise = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 59) as i32) - 16
    };
    let mut y = vec![0u8; w * h];
    let (sx, sy) = (t * 3 % w.max(1), t * 2 % h.max(1));
    for row in 0..h {
        for col in 0..w {
            let base = (col * 255 / w.max(1)) as i32 / 2 + (row * 255 / h.max(1)) as i32 / 3;
            let texture = (((col + t) / 4 + row / 4) % 2) as i32 * 40;
            let inside = col >= sx && col < sx + w / 4 && row >= sy && row < sy + h / 4;
            let square = if inside { 90 } else { 0 };
            y[row * w + col] = (base + texture + square + noise() / 4).clamp(0, 255) as u8;
        }
    }
    let (cw, ch) = (w / 2, h / 2);
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for row in 0..ch {
        for col in 0..cw {
            u[row * cw + col] = (96 + (col * 64 / cw.max(1)) as i32 + noise() / 8) as u8;
            v[row * cw + col] = (160 - (row * 64 / ch.max(1)) as i32 + (t % 7) as i32) as u8;
        }
    }
    Yuv420p::try_new(w as u32, h as u32, y, u, v).unwrap()
}

fn encode(
    enc: &mut HevcEncoder,
    frames: usize,
    w: usize,
    h: usize,
    every_key: bool,
) -> Vec<Packet> {
    let mut packets = Vec::new();
    for t in 0..frames {
        let input = VideoInput {
            picture: scene(w, h, t),
            pts: t as i64,
            duration: 1,
            timescale: 30,
            force_keyframe: every_key,
        };
        packets.extend(enc.push(&input).unwrap());
    }
    packets.extend(enc.drain().unwrap());
    packets
}

/// Decode `packets` and compare each picture, in output order, with the
/// encoder's reconstructions put in display order.
fn check(enc: &HevcEncoder, packets: &[Packet], w: usize, h: usize, annex_b: bool) {
    let mut params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    if annex_b {
        params.nal_length_size = 0;
    } else {
        params.extra = enc.extra.clone();
    }
    let mut dec = HevcDecoder::open_with_threads(&params, 1).unwrap();
    let mut out = Vec::new();
    for (i, p) in packets.iter().enumerate() {
        match VideoDecoder::push(&mut dec, p) {
            Ok(o) => out.extend(o),
            Err(e) => panic!("packet {i}: {e:?}"),
        }
    }
    out.extend(VideoDecoder::drain(&mut dec).unwrap());
    assert_eq!(out.len(), enc.recons.len());
    let mut order: Vec<usize> = (0..packets.len()).collect();
    order.sort_by_key(|&i| packets[i].pts);
    for (shown, &coded) in order.iter().enumerate() {
        let recon = &enc.recons[coded];
        let picture = &out[shown].picture;
        for (c, (plane, (pw, ph))) in [
            (picture.y(), (w, h)),
            (picture.u(), (w / 2, h / 2)),
            (picture.v(), (w / 2, h / 2)),
        ]
        .into_iter()
        .enumerate()
        {
            let stride = recon.stride(c);
            for row in 0..ph {
                assert_eq!(
                    &plane[row * pw..row * pw + pw],
                    &recon.plane(c)[row * stride..row * stride + pw],
                    "picture {shown} plane {c} row {row}"
                );
            }
        }
    }
}

#[test]
fn intra_pictures_decode_to_the_reconstruction() {
    let (w, h) = (96, 64);
    let mut params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    params.nal_length_size = 0;
    let mut enc = HevcEncoder::open(&params).unwrap();
    let packets = encode(&mut enc, 3, w, h, true);
    assert!(packets.iter().all(|p| p.keyframe));
    check(&enc, &packets, w, h, true);
}

#[test]
fn inter_pictures_decode_to_the_reconstruction() {
    let (w, h) = (128, 96);
    let params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    let mut enc = HevcEncoder::open(&params).unwrap();
    let packets = encode(&mut enc, 8, w, h, false);
    assert_eq!(packets.iter().filter(|p| p.keyframe).count(), 1);
    check(&enc, &packets, w, h, false);
}

#[test]
fn a_size_off_the_block_grid_is_cropped() {
    let (w, h) = (70, 42);
    let params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    let mut enc = HevcEncoder::open(&params).unwrap();
    let packets = encode(&mut enc, 5, w, h, false);
    check(&enc, &packets, w, h, false);
}

#[test]
fn still_pictures_skip_whole_coding_tree_blocks() {
    // A still scene codes 64×64 skipped units, whose neighbours read
    // their skip flag and motion.
    let (w, h) = (192, 128);
    let params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    let mut enc = HevcEncoder::open(&params).unwrap();
    let mut packets = Vec::new();
    for t in 0..6 {
        let input = VideoInput {
            picture: scene(w, h, 0),
            pts: t,
            duration: 1,
            timescale: 30,
            force_keyframe: false,
        };
        packets.extend(enc.push(&input).unwrap());
    }
    packets.extend(enc.drain().unwrap());
    check(&enc, &packets, w, h, false);
}

#[test]
fn the_stream_does_not_depend_on_the_thread_count() {
    let (w, h) = (200, 200);
    let streams: Vec<Vec<Packet>> = [1, 3, 8]
        .into_iter()
        .map(|threads| {
            let params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
            let mut enc = HevcEncoder::open(&params).unwrap();
            enc.set_threads(threads);
            let packets = encode(&mut enc, 5, w, h, false);
            check(&enc, &packets, w, h, false);
            packets
        })
        .collect();
    for other in &streams[1..] {
        assert!(streams[0].iter().zip(other).all(|(a, b)| a.data == b.data));
    }
}

#[test]
fn malformed_settings_are_refused() {
    let open = |f: &dyn Fn(&mut CodecParams)| {
        let mut params = CodecParams::video(CodecId::Hevc, 64, 64);
        f(&mut params);
        HevcEncoder::open(&params).err()
    };
    assert!(open(&|_| {}).is_none());
    assert!(open(&|p| p.codec = CodecId::H264).is_some());
    assert!(open(&|p| p.width = 0).is_some());
    assert!(open(&|p| p.height = 0).is_some());
    assert!(open(&|p| p.width = 63).is_some());
    assert!(open(&|p| p.height = 9).is_some());
    assert!(open(&|p| p.width = 8194).is_some());
    assert!(
        open(&|p| {
            p.width = 8192;
            p.height = 8192;
        })
        .is_some()
    );
    for size in [1, 2, 3, 5] {
        assert!(open(&|p| p.nal_length_size = size).is_some());
    }
    // The smallest picture and a huge bitrate are fine.
    assert!(
        open(&|p| {
            p.width = 2;
            p.height = 2;
            p.bitrate = u32::MAX;
        })
        .is_none()
    );
}

#[test]
fn wrong_input_is_refused_and_the_encoder_goes_on() {
    let (w, h) = (64, 48);
    let params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    let mut enc = HevcEncoder::open(&params).unwrap();
    let input = |picture: Yuv420p, timescale: u32| VideoInput {
        picture,
        pts: 0,
        duration: 1,
        timescale,
        force_keyframe: false,
    };
    assert!(enc.push(&input(scene(32, 48, 0), 30)).is_err());
    assert!(enc.push(&input(scene(w, h, 0), 0)).is_err());
    let packets = encode(&mut enc, 4, w, h, false);
    check(&enc, &packets, w, h, false);
}

#[test]
fn drain_reset_and_cancel_keep_the_stream_whole() {
    let (w, h) = (96, 80);
    let params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    let mut enc = HevcEncoder::open(&params).unwrap();
    let mut packets = encode(&mut enc, 3, w, h, false);
    // A second drain gives nothing; pictures after it start where it left.
    assert!(enc.drain().unwrap().is_empty());
    assert!(enc.drain().unwrap().is_empty());
    for t in 3..6 {
        let input = VideoInput {
            picture: scene(w, h, t),
            pts: t as i64,
            duration: 1,
            timescale: 30,
            force_keyframe: false,
        };
        packets.extend(enc.push(&input).unwrap());
    }
    packets.extend(enc.drain().unwrap());
    check(&enc, &packets, w, h, false);

    // After a reset the stream starts again with an IDR picture.
    enc.reset();
    enc.recons.clear();
    let first = VideoInput {
        picture: scene(w, h, 9),
        pts: 0,
        duration: 1,
        timescale: 30,
        force_keyframe: false,
    };
    let out = enc.push(&first).unwrap();
    assert!(out.len() == 1 && out[0].keyframe);
    let mut again = out;
    again.extend(enc.drain().unwrap());
    check(&enc, &again, w, h, false);

    enc.cancel_flag()
        .store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(matches!(
        enc.push(&first),
        Err(cutlass_decode::CodecError::Cancelled)
    ));
    enc.reset();
    assert!(enc.push(&first).is_ok());
}

#[test]
fn forced_keyframes_and_odd_durations_decode() {
    let (w, h) = (80, 64);
    let params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    let mut enc = HevcEncoder::open(&params).unwrap();
    enc.set_keyframe_interval(200);
    let mut packets = Vec::new();
    for t in 0..14 {
        let input = VideoInput {
            picture: scene(w, h, t),
            pts: t as i64 * 7,
            duration: if t % 3 == 0 { 0 } else { 7 },
            timescale: 90,
            force_keyframe: t == 5 || t == 6,
        };
        packets.extend(enc.push(&input).unwrap());
    }
    packets.extend(enc.drain().unwrap());
    assert_eq!(packets.len(), 14);
    assert!(packets.iter().filter(|p| p.keyframe).count() >= 3);
    check(&enc, &packets, w, h, false);
}

#[test]
fn rate_control_meets_the_bitrate() {
    let (w, h) = (160, 96);
    for bitrate in [150_000u32, 600_000] {
        let mut params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
        params.bitrate = bitrate;
        let mut enc = HevcEncoder::open(&params).unwrap();
        let frames = 90;
        let packets = encode(&mut enc, frames, w, h, false);
        let bits: usize = packets.iter().map(|p| p.data.len() * 8).sum();
        let rate = bits as f64 * 30.0 / frames as f64;
        let error = rate / f64::from(bitrate) - 1.0;
        assert!(error.abs() < 0.1, "{bitrate}: {rate:.0} bit/s");
    }
}

#[test]
fn extreme_pictures_decode() {
    let (w, h) = (72, 40);
    let params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
    for qp in [0, 51] {
        let mut enc = HevcEncoder::open(&params).unwrap();
        enc.set_qp(qp);
        let mut packets = Vec::new();
        for t in 0..4 {
            let (y, c) = (w * h, w * h / 4);
            let fill = |n: usize, k: usize| -> Vec<u8> {
                (0..n)
                    .map(|i| match t {
                        0 => 0,
                        1 => 255,
                        _ => ((i * 7919 + k * 31 + t * 13) % 256) as u8,
                    })
                    .collect()
            };
            let picture =
                Yuv420p::try_new(w as u32, h as u32, fill(y, 0), fill(c, 1), fill(c, 2)).unwrap();
            let input = VideoInput {
                picture,
                pts: t as i64,
                duration: 1,
                timescale: 30,
                force_keyframe: false,
            };
            packets.extend(enc.push(&input).unwrap());
        }
        packets.extend(enc.drain().unwrap());
        check(&enc, &packets, w, h, false);
    }
}

/// Bounded encoder fuzzing: random sizes, settings, pictures and call
/// orders, each stream decoded against the reconstruction. Runs for
/// `HEVC_ENC_FUZZ_SECONDS` (default 5) from seed `HEVC_ENC_FUZZ_SEED`.
#[test]
#[ignore = "a timed campaign; run with --ignored"]
fn fuzz_settings_pictures_and_call_order() {
    let seconds: u64 = std::env::var("HEVC_ENC_FUZZ_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let mut seed: u64 = std::env::var("HEVC_ENC_FUZZ_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let mut next = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize
    };
    let started = std::time::Instant::now();
    let mut runs = 0;
    while started.elapsed().as_secs() < seconds {
        let w = 2 * (1 + next() % 110);
        let h = 2 * (1 + next() % 80);
        let mut params = CodecParams::video(CodecId::Hevc, w as u32, h as u32);
        params.bitrate = match next() % 3 {
            0 => 0,
            1 => (next() % 2_000_000) as u32,
            _ => u32::MAX >> (next() % 32),
        };
        params.constant_rate = next() % 2 == 0;
        let annex_b = next() % 2 == 0;
        if annex_b {
            params.nal_length_size = 0;
        }
        let mut enc = HevcEncoder::open(&params).unwrap();
        if next() % 3 == 0 {
            enc.set_qp((next() % 52) as i32);
        }
        enc.set_threads(1 + next() % 4);
        enc.set_keyframe_interval((next() % 500) as u32);
        let kind = next() % 4;
        let mut packets = Vec::new();
        let frames = 1 + next() % 9;
        for t in 0..frames {
            let picture = match kind {
                0 => scene(w, h, t),
                1 => scene(w, h, 0),
                _ => {
                    let mut plane = |n: usize| -> Vec<u8> {
                        let flat = next() % 2 == 0;
                        let base = next() as u8;
                        (0..n)
                            .map(|_| if flat { base } else { next() as u8 })
                            .collect()
                    };
                    let (y, c) = (w * h, w * h / 4);
                    Yuv420p::try_new(w as u32, h as u32, plane(y), plane(c), plane(c)).unwrap()
                }
            };
            let input = VideoInput {
                picture,
                pts: t as i64,
                duration: (next() % 4) as i64,
                timescale: 1 + (next() % 90_000) as u32,
                force_keyframe: next() % 7 == 0,
            };
            packets.extend(enc.push(&input).unwrap());
        }
        packets.extend(enc.drain().unwrap());
        assert_eq!(packets.len(), frames, "{w}x{h} run {runs}");
        check(&enc, &packets, w, h, annex_b);
        runs += 1;
    }
    assert!(runs > 0);
}
