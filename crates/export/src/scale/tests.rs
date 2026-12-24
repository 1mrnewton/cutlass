//! The scaler against the plain one it took over from, byte for byte.

use std::time::Instant;

use super::{Tap, byte, index_of, rgba_len, scale_rgba, weight_of};
use crate::ExportError;

/// A picture of noise in which some pixels are clear and some half clear.
fn noise(width: u32, height: u32) -> Vec<u8> {
    let mut state = 0x9E37_79B9_u32;
    (0..width * height)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let [red, green, blue, alpha] = state.to_le_bytes();
            let alpha = match alpha % 4 {
                0 => 0,
                1 => alpha,
                _ => 255,
            };
            [red, green, blue, alpha]
        })
        .collect()
}

#[test]
fn every_size_is_the_plain_scalers_to_the_byte() {
    for (from, to) in [
        ((64, 36), (32, 18)),
        ((64, 36), (853, 480)),
        ((64, 36), (852, 480)),
        ((96, 54), (71, 40)),
        ((54, 96), (108, 192)),
        ((100, 50), (100, 49)),
        ((100, 50), (99, 50)),
        ((50, 40), (60, 30)),
        ((50, 40), (30, 60)),
        ((50, 40), (50, 41)),
        ((1, 1), (7, 5)),
        ((7, 5), (1, 1)),
        ((640, 400), (333, 211)),
    ] {
        let src = noise(from.0, from.1);
        assert_eq!(
            scale_rgba(from.0, from.1, &src, to.0, to.1).unwrap(),
            plain(from.0, from.1, &src, to.0, to.1).unwrap(),
            "{from:?} to {to:?}"
        );
    }
}

#[test]
fn a_picture_that_is_not_its_size_or_has_no_edge_is_refused() {
    assert!(scale_rgba(2, 2, &[0; 15], 1, 1).is_err());
    assert!(scale_rgba(2, 2, &[0; 16], 0, 1).is_err());
    assert!(scale_rgba(0, 0, &[], 1, 1).is_err());
}

/// The time of one 1080p frame drawn at 4K. The plain scaler averages each
/// of the eight million pixels; a repeated row is only a copy. On one
/// thread, so that more cores do not hide the difference.
#[test]
fn growing_a_frame_takes_well_under_the_plain_scalers_time() {
    let src = noise(1920, 1080);
    let fastest = |scale: &dyn Fn() -> Vec<u8>| {
        (0..3)
            .map(|_| {
                let start = Instant::now();
                std::hint::black_box(scale());
                start.elapsed()
            })
            .min()
            .unwrap()
    };
    let before = fastest(&|| plain(1920, 1080, &src, 3840, 2160).unwrap());
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let now = one.install(|| fastest(&|| scale_rgba(1920, 1080, &src, 3840, 2160).unwrap()));
    assert!(now * 2 < before, "{now:?} against {before:?}");
}

/// `cargo test --release -p cutlass-export --lib -- --ignored --nocapture
/// time_of_a_frame`, with `SCALE=plain|now` and `/usr/bin/time -l` for the
/// instructions of one of them.
#[test]
#[ignore = "a measurement"]
fn time_of_a_frame() {
    let only = std::env::var("SCALE").unwrap_or_default();
    for (from, to) in [((3840, 2160), (1920, 1080)), ((1920, 1080), (3840, 2160))] {
        let src = noise(from.0, from.1);
        type Scale = fn(u32, u32, &[u8], u32, u32) -> Result<Vec<u8>, ExportError>;
        let scalers: [(&str, Scale); 2] = [("plain", plain), ("now", scale_rgba)];
        for (name, scale) in scalers {
            if !only.is_empty() && only != name {
                continue;
            }
            let mut times: Vec<_> = (0..30)
                .map(|_| {
                    let start = Instant::now();
                    std::hint::black_box(scale(from.0, from.1, &src, to.0, to.1).unwrap());
                    start.elapsed()
                })
                .collect();
            times.sort();
            println!(
                "{from:?} to {to:?} {name}: median {:?}, least {:?}",
                times[15], times[0]
            );
        }
    }
}

/// How the exporter scaled before: one row at a time on one thread.
/// `src` drawn at `dst_w` by `dst_h`. A smaller edge averages the source
/// pixels each output pixel covers, so detail does not shimmer; a larger
/// edge repeats each source pixel, as before, so a grown picture stays
/// exactly the preview's. Colour is weighted by alpha, so a transparent
/// pixel's colour does not bleed into its neighbours.
fn plain(
    src_w: u32,
    src_h: u32,
    src: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, ExportError> {
    let src_len = rgba_len(src_w, src_h).ok_or(ExportError::Canvas)?;
    if src.len() != src_len {
        return Err(ExportError::Picture("rgba length".to_owned()));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let dst_len = rgba_len(dst_w, dst_h).ok_or(ExportError::Limit)?;
    let columns = axis_taps(src_w, dst_w)?;
    let rows = axis_taps(src_h, dst_h)?;
    let src_row = usize::try_from(src_w)
        .ok()
        .and_then(|width| width.checked_mul(4))
        .ok_or(ExportError::Limit)?;
    let mut dst = Vec::with_capacity(dst_len);
    let mut line = vec![0.0_f32; src_row];
    for row in &rows {
        line.fill(0.0);
        for tap in row {
            let from = tap.index.checked_mul(src_row).ok_or(ExportError::Limit)?;
            let pixels = src
                .get(from..from.checked_add(src_row).ok_or(ExportError::Limit)?)
                .ok_or_else(|| ExportError::Picture("row".to_owned()))?;
            for (sum, pixel) in line
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(pixels.as_chunks::<4>().0)
            {
                let alpha = f32::from(pixel[3]) * tap.weight;
                sum[0] += f32::from(pixel[0]) * alpha;
                sum[1] += f32::from(pixel[1]) * alpha;
                sum[2] += f32::from(pixel[2]) * alpha;
                sum[3] += alpha;
            }
        }
        for column in &columns {
            let mut out = [0.0_f32; 4];
            for tap in column {
                let at = tap.index.checked_mul(4).ok_or(ExportError::Limit)?;
                let sum = line
                    .get(at..at + 4)
                    .ok_or_else(|| ExportError::Picture("column".to_owned()))?;
                for (out, sum) in out.iter_mut().zip(sum) {
                    *out += sum * tap.weight;
                }
            }
            let alpha = out[3];
            if alpha <= 0.0 {
                dst.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                dst.extend_from_slice(&[
                    byte(out[0] / alpha),
                    byte(out[1] / alpha),
                    byte(out[2] / alpha),
                    byte(alpha),
                ]);
            }
        }
    }
    Ok(dst)
}

/// For each output pixel on an edge, the source pixels it reads and their
/// weights, which add up to one. Shrinking covers the span the output pixel
/// stands for; growing reads the one source pixel it falls on.
fn axis_taps(src_edge: u32, dst_edge: u32) -> Result<Vec<Vec<Tap>>, ExportError> {
    if src_edge == 0 || dst_edge == 0 {
        return Err(ExportError::Canvas);
    }
    let src = f64::from(src_edge);
    let ratio = src / f64::from(dst_edge);
    let last = usize::try_from(src_edge - 1).map_err(|_| ExportError::Limit)?;
    let mut taps = Vec::with_capacity(usize::try_from(dst_edge).map_err(|_| ExportError::Limit)?);
    for out in 0..dst_edge {
        let out = f64::from(out);
        let mut pixel = Vec::new();
        if ratio > 1.0 {
            let start = out * ratio;
            let end = (start + ratio).min(src);
            let mut at = start.floor();
            while at < end {
                let covered = (at + 1.0).min(end) - at.max(start);
                if covered > 0.0 {
                    pixel.push(Tap {
                        index: index_of(at, last),
                        weight: weight_of(covered / ratio),
                    });
                }
                at += 1.0;
            }
        } else {
            pixel.push(Tap {
                index: index_of((out * ratio).floor(), last),
                weight: 1.0,
            });
        }
        taps.push(pixel);
    }
    Ok(taps)
}
