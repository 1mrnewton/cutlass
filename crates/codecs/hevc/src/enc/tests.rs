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
