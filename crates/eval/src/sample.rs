//! Sampling of an RGBA picture, as the GPU compositor draws it.
//!
//! Pixel `i` spans `i..i + 1`, so its center is `i + 0.5`. A picture drawn
//! at its size or smaller is read bilinearly: a point is the four nearest
//! pixel centers, weighted by distance, and a point on a pixel center is
//! that pixel exactly. A picture drawn larger is read more and more through
//! a cubic B-spline over the sixteen nearest, all of it from 1.25 times its
//! size up: bilinear weights soften a picture's fine noise more between
//! pixel centers than on them, so an enlarged noisy picture shows a grid
//! as wide as its pixels, which the B-spline's even weights do not. The
//! edge pixel is repeated past the edge either way.
//!
//! A picture drawn smaller than its size is the mean of a grid of such
//! reads over the patch of picture one drawn pixel covers, one read per
//! picture pixel each way and at most [`MAX_TAPS`]: one read would skip the
//! pixels between, and a fine pattern would break into stripes that crawl
//! as it moves. The layer shader reads the same way.

use cutlass_picture::rgba_len;

/// How much of the B-spline a picture read `step` of its pixels to each
/// drawn pixel takes: none at its size or smaller, all from 1.25 times
/// its size (a step of 0.8), eased between.
pub(crate) fn spline_share(step: f64) -> f64 {
    let t = ((1.0 - step) / 0.2).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The picture at the continuous point `(u, v)`, read at its own size.
#[cfg(test)]
pub(crate) fn bilinear(src: &[u8], width: u32, height: u32, u: f64, v: f64) -> Option<[u8; 4]> {
    smoothed(src, width, height, u, v, 1.0)
}

/// Reads per drawn pixel along each way a shrunk picture is read, at most,
/// as the layer shader's `MAX_TAPS`.
pub(crate) const MAX_TAPS: u32 = 8;
/// So a picture at its size, whose slope may come out a hair over 1, is
/// still read once, as the layer shader's `TAP_SLACK`.
const TAP_SLACK: f64 = 0.001;

/// Reads along a way the picture moves `length` of its pixels per drawn
/// pixel.
fn taps(length: f64) -> u32 {
    if !length.is_finite() {
        return 1;
    }
    let wanted = (length - TAP_SLACK).ceil();
    if wanted <= 1.0 {
        1
    } else if wanted >= f64::from(MAX_TAPS) {
        MAX_TAPS
    } else {
        wanted as u32
    }
}

/// The picture over the patch one drawn pixel covers, centred on `(u, v)`:
/// `across` and `down` are how far the picture point moves for one drawn
/// pixel right and one down, and `step` is as [`smoothed`] takes it.
pub(crate) fn footprint(
    src: &[u8],
    width: u32,
    height: u32,
    (u, v): (f64, f64),
    across: (f64, f64),
    down: (f64, f64),
    step: f64,
) -> Option<[u8; 4]> {
    let nx = taps(across.0.hypot(across.1));
    let ny = taps(down.0.hypot(down.1));
    if nx == 1 && ny == 1 {
        return smoothed(src, width, height, u, v, step);
    }
    let mut sum = [0.0_f64; 4];
    for j in 0..ny {
        let fy = (f64::from(j) + 0.5) / f64::from(ny) - 0.5;
        for i in 0..nx {
            let fx = (f64::from(i) + 0.5) / f64::from(nx) - 0.5;
            let read = smoothed_value(
                src,
                width,
                height,
                u + across.0 * fx + down.0 * fy,
                v + across.1 * fx + down.1 * fy,
                step,
            )?;
            for (slot, channel) in sum.iter_mut().zip(read) {
                *slot += channel;
            }
        }
    }
    let count = f64::from(nx * ny);
    Some(rounded(sum.map(|channel| channel / count)))
}

/// The picture at the continuous point `(u, v)`, drawn `step` of its
/// pixels to each drawn pixel along its coarser axis.
pub(crate) fn smoothed(
    src: &[u8],
    width: u32,
    height: u32,
    u: f64,
    v: f64,
    step: f64,
) -> Option<[u8; 4]> {
    smoothed_value(src, width, height, u, v, step).map(rounded)
}

fn rounded(value: [f64; 4]) -> [u8; 4] {
    value.map(|channel| channel.round().clamp(0.0, 255.0) as u8)
}

/// As [`smoothed`], before it is rounded to bytes.
fn smoothed_value(
    src: &[u8],
    width: u32,
    height: u32,
    u: f64,
    v: f64,
    step: f64,
) -> Option<[f64; 4]> {
    if width == 0 || height == 0 || !u.is_finite() || !v.is_finite() {
        return None;
    }
    let (x, y) = (u - 0.5, v - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let last_x = f64::from(width - 1);
    let last_y = f64::from(height - 1);
    let column = |at: f64| at.clamp(0.0, last_x) as usize;
    let row = |at: f64| at.clamp(0.0, last_y) as usize;
    let stride = usize::try_from(width).ok()?.checked_mul(4)?;
    let pixel = |cx: usize, cy: usize| {
        let at = cy.checked_mul(stride)?.checked_add(cx.checked_mul(4)?)?;
        src.get(at..at + 4)
    };
    let (left, right) = (column(x0), column(x0 + 1.0));
    let (top, bottom) = (row(y0), row(y0 + 1.0));
    let (a, b) = (pixel(left, top)?, pixel(right, top)?);
    let (c, d) = (pixel(left, bottom)?, pixel(right, bottom)?);
    let mut value = [0.0_f64; 4];
    for (channel, slot) in value.iter_mut().enumerate() {
        let upper = f64::from(a[channel]) + (f64::from(b[channel]) - f64::from(a[channel])) * fx;
        let lower = f64::from(c[channel]) + (f64::from(d[channel]) - f64::from(c[channel])) * fx;
        *slot = upper + (lower - upper) * fy;
    }
    let share = spline_share(step);
    if share > 0.0 {
        let (wx, wy) = (spline_weights(fx), spline_weights(fy));
        let mut spline = [0.0_f64; 4];
        for (j, weight_y) in wy.iter().enumerate() {
            let cy = row(y0 - 1.0 + j as f64);
            for (i, weight_x) in wx.iter().enumerate() {
                let cx = column(x0 - 1.0 + i as f64);
                let texel = pixel(cx, cy)?;
                for (channel, slot) in spline.iter_mut().enumerate() {
                    *slot += f64::from(texel[channel]) * weight_x * weight_y;
                }
            }
        }
        for (slot, smooth) in value.iter_mut().zip(spline) {
            *slot += (smooth - *slot) * share;
        }
    }
    Some(value)
}

/// The cubic B-spline's weights for the four pixels around a point `f`
/// past the second one's center.
fn spline_weights(f: f64) -> [f64; 4] {
    let (f2, f3) = (f * f, f * f * f);
    [
        (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0,
        (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0,
        (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0,
        f3 / 6.0,
    ]
}

/// `src` scaled to `dst_w` by `dst_h`, each output pixel center mapped to
/// the matching point of the source and read bilinearly, as a backdrop is.
pub(crate) fn scale(src_w: u32, src_h: u32, src: &[u8], dst_w: u32, dst_h: u32) -> Option<Vec<u8>> {
    scale_with(src_w, src_h, src, dst_w, dst_h, false)
}

/// As [`scale`], for a placed picture: read smoother the larger it is
/// drawn, as [`smoothed`] says.
pub(crate) fn scale_placed(
    src_w: u32,
    src_h: u32,
    src: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> Option<Vec<u8>> {
    scale_with(src_w, src_h, src, dst_w, dst_h, true)
}

fn scale_with(
    src_w: u32,
    src_h: u32,
    src: &[u8],
    dst_w: u32,
    dst_h: u32,
    placed: bool,
) -> Option<Vec<u8>> {
    if src.len() != rgba_len(src_w, src_h)? || dst_w == 0 || dst_h == 0 {
        return None;
    }
    if (src_w, src_h) == (dst_w, dst_h) {
        return Some(src.to_vec());
    }
    let mut out = Vec::with_capacity(rgba_len(dst_w, dst_h)?);
    let kx = f64::from(src_w) / f64::from(dst_w);
    let ky = f64::from(src_h) / f64::from(dst_h);
    for y in 0..dst_h {
        let v = (f64::from(y) + 0.5) * ky;
        for x in 0..dst_w {
            let u = (f64::from(x) + 0.5) * kx;
            let pixel = if placed {
                footprint(src, src_w, src_h, (u, v), (kx, 0.0), (0.0, ky), kx.max(ky))?
            } else {
                smoothed(src, src_w, src_h, u, v, 1.0)?
            };
            out.extend_from_slice(&pixel);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pixel_center_is_that_pixel() {
        let src = [10, 0, 0, 255, 30, 0, 0, 255];
        assert_eq!(bilinear(&src, 2, 1, 0.5, 0.5), Some([10, 0, 0, 255]));
        assert_eq!(bilinear(&src, 2, 1, 1.5, 0.5), Some([30, 0, 0, 255]));
        assert_eq!(scale(2, 1, &src, 2, 1).unwrap(), src);
    }

    #[test]
    fn between_centers_blends_and_past_the_edge_repeats() {
        let src = [10, 0, 0, 255, 30, 0, 0, 255];
        assert_eq!(bilinear(&src, 2, 1, 1.0, 0.5), Some([20, 0, 0, 255]));
        assert_eq!(bilinear(&src, 2, 1, 0.0, 0.0), Some([10, 0, 0, 255]));
        assert_eq!(bilinear(&src, 2, 1, 2.0, 1.0), Some([30, 0, 0, 255]));
        // Doubling 2 pixels to 4: centers land a quarter in from each.
        let doubled = scale(2, 1, &src, 4, 1).unwrap();
        let reds: Vec<u8> = doubled.chunks(4).map(|pixel| pixel[0]).collect();
        assert_eq!(reds, [10, 15, 25, 30]);
    }

    #[test]
    fn a_picture_at_its_size_or_smaller_is_read_bilinearly() {
        let src = [10, 0, 0, 255, 30, 0, 0, 255];
        for step in [1.0, 1.5, 4.0] {
            assert_eq!(smoothed(&src, 2, 1, 1.0, 0.5, step), Some([20, 0, 0, 255]));
        }
        assert_eq!(spline_share(1.0), 0.0);
        assert_eq!(spline_share(0.8), 1.0);
        assert!((0.0..1.0).contains(&spline_share(0.9)));
    }

    /// A one-pixel checkerboard drawn 3.3 times smaller reads as the grey
    /// it averages to, wherever the drawn pixels fall on it; one read per
    /// drawn pixel lands on whole black or white squares.
    #[test]
    fn a_shrunk_checkerboard_reads_grey() {
        let side = 99_u32;
        let src: Vec<u8> = (0..side * side)
            .flat_map(|i| {
                let value = if (i % side + i / side).is_multiple_of(2) {
                    255
                } else {
                    0
                };
                [value, value, value, 255]
            })
            .collect();
        let k = 3.3;
        for shift in [0.0, 0.25, 0.5, 0.75] {
            for x in 2..28 {
                let u = (f64::from(x) + 0.5 + shift) * k;
                let v = 40.5 * k / 3.0;
                let pixel = footprint(&src, side, side, (u, v), (k, 0.0), (0.0, k), k).unwrap();
                assert!(pixel[0].abs_diff(128) <= 10, "{x} {shift}: {pixel:?}");
                assert_eq!(pixel[3], 255);
            }
        }
        // At its size it is one read, as smoothed.
        for u in [3.0, 3.25, 10.5] {
            assert_eq!(
                footprint(&src, side, side, (u, 7.5), (1.0, 0.0), (0.0, 1.0), 1.0),
                smoothed(&src, side, side, u, 7.5, 1.0)
            );
        }
        assert_eq!(taps(1.0), 1);
        assert_eq!(taps(1.0005), 1);
        assert_eq!(taps(2.0), 2);
        assert_eq!(taps(2.4), 3);
        assert_eq!(taps(50.0), MAX_TAPS);
        assert_eq!(taps(f64::NAN), 1);
    }

    /// A noisy picture drawn 1.25 times its size keeps its noise even
    /// across the five-pixel repeat, as the GPU draws it.
    #[test]
    fn an_enlarged_noisy_picture_keeps_its_noise_even() {
        let (side, drawn) = (64_u32, 80_u32);
        let mut seed = 7_u32;
        let src: Vec<u8> = (0..side * side)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let g = (64 + (seed >> 24) / 2) as u8;
                [g, g, g, 255]
            })
            .collect();
        let out = scale_placed(side, side, &src, drawn, drawn).unwrap();
        let out = &out;
        let mut spread = [0.0_f64; 5];
        for (phase, slot) in spread.iter_mut().enumerate() {
            let values: Vec<f64> = (4..drawn - 4)
                .flat_map(|y| {
                    (4..drawn - 4)
                        .filter(move |x| *x as usize % 5 == phase)
                        .map(move |x| f64::from(out[4 * (y * drawn + x) as usize]))
                })
                .collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            *slot = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        }
        let low = spread.iter().copied().fold(f64::MAX, f64::min);
        let high = spread.iter().copied().fold(0.0, f64::max);
        assert!(low / high > 0.8, "the noise swells and fades: {spread:?}");
        // A backdrop is still read bilinearly.
        assert_ne!(&scale(side, side, &src, drawn, drawn).unwrap(), out);
    }
}
