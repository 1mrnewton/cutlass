//! A glow as bright round a hairline as round a heavy letter.
//!
//! Blurred letters glow by how much ink is near, so thin ones hardly do.
//! Here the light depends on how far the nearest ink is and not on how
//! much of it there is: beside a wide straight edge it falls off as the
//! blurred glow does, and a thin stroke gets the same.

use cutlass_picture::blur::{blur_mask, larger};

/// The light is smoothed by this share of the glow's blur, so no crease
/// shows halfway between two letters.
const SMOOTHED: f32 = 0.2;
/// The least that counts as ink.
const INK: f32 = 0.02;

/// How brightly each pixel of `mask`, `width` by `height`, is lit by the
/// ink in it, from 0 to 1, fading out over one and a half times `blur`
/// pixels. Ink that is half clear lights half as much.
pub(crate) fn even_glow(mask: &[f32], width: usize, height: usize, blur: f32) -> Vec<f32> {
    let whole = width.checked_mul(height);
    if width == 0 || height == 0 || whole.is_none_or(|whole| mask.len() < whole) {
        return vec![0.0; mask.len()];
    }
    // A wide glow is worked out small and drawn back up.
    let mut shrink = 1_usize;
    while shrink < 8 && blur >= pixel(shrink) * 16.0 {
        shrink *= 2;
    }
    let (small_w, small_h) = (width.div_ceil(shrink), height.div_ceil(shrink));
    let mut peaks = vec![0.0_f32; small_w * small_h];
    for (y, row) in mask.chunks_exact(width).take(height).enumerate() {
        let to = &mut peaks[(y / shrink) * small_w..][..small_w];
        for (slot, square) in to.iter_mut().zip(row.chunks(shrink)) {
            *slot = square.iter().copied().fold(*slot, f32::max);
        }
    }
    // Three boxes this wide make the blurred glow: a straight edge's
    // light, doubled as the blurred glow's is, falls off like this.
    let reach = (blur / 2.0 / pixel(shrink)).max(0.5);
    let light = |distance: f32| {
        let along = distance / reach;
        if along <= 1.0 {
            1.0 - (9.0 * along - along * along * along) / 12.0
        } else {
            (3.0 - along).max(0.0).powi(3) / 24.0
        }
    };
    let bright = nearest(&peaks, small_w, small_h, |distance, from| {
        light(distance) * strongest(&peaks, small_w, small_h, from)
    });
    let smooth = blur_mask(&bright, small_w, small_h, blur * SMOOTHED / pixel(shrink));
    if shrink == 1 {
        return smooth;
    }
    let mut out = larger(&smooth, small_w, small_h, shrink, width, height);
    for value in &mut out {
        *value = value.clamp(0.0, 1.0);
    }
    out
}

/// The most of `mask` at `at` and the eight pixels round it: a letter's
/// edge is covered in part, and shines as the letter does.
fn strongest(mask: &[f32], width: usize, height: usize, at: usize) -> f32 {
    let (x, y) = (at % width, at / width);
    let across = x.saturating_sub(1)..(x + 2).min(width);
    (y.saturating_sub(1)..(y + 2).min(height))
        .filter_map(|y| mask.get(y * width..)?.get(across.clone()))
        .flatten()
        .copied()
        .fold(0.0, f32::max)
}

/// `lit` of each pixel's distance to the nearest ink in `mask` and where
/// that ink is; nothing where there is none.
fn nearest(mask: &[f32], width: usize, height: usize, lit: impl Fn(f32, usize) -> f32) -> Vec<f32> {
    // Down each column first: the nearest inked row, above or below.
    let mut rows = vec![usize::MAX; width * height];
    for x in 0..width {
        let mut last = None;
        for y in 0..height {
            if mask[y * width + x] > INK {
                last = Some(y);
            }
            rows[y * width + x] = last.unwrap_or(usize::MAX);
        }
        last = None;
        for y in (0..height).rev() {
            if mask[y * width + x] > INK {
                last = Some(y);
            }
            let kept = rows[y * width + x];
            if let Some(below) = last
                && (kept == usize::MAX || below - y < y - kept)
            {
                rows[y * width + x] = below;
            }
        }
    }
    // Then along each row: every column's ink is a parabola of squared
    // distances, and the lowest of them at a pixel is the nearest.
    let mut out = vec![0.0_f32; width * height];
    let mut lowest: Vec<(usize, f32)> = Vec::with_capacity(width);
    for y in 0..height {
        let columns = &rows[y * width..][..width];
        let down = |x: usize| pixel(columns[x].abs_diff(y));
        lowest.clear();
        for x in (0..width).filter(|x| columns[*x] != usize::MAX) {
            let rise = down(x) * down(x) + pixel(x) * pixel(x);
            // From where this column is nearer than the last kept one.
            let mut from = f32::NEG_INFINITY;
            while let Some((other, start)) = lowest.last().copied() {
                let fall = down(other) * down(other) + pixel(other) * pixel(other);
                from = (rise - fall) / (2.0 * pixel(x - other));
                if from > start {
                    break;
                }
                lowest.pop();
                from = f32::NEG_INFINITY;
            }
            lowest.push((x, from));
        }
        let mut at = 0;
        for (x, slot) in out[y * width..][..width].iter_mut().enumerate() {
            while lowest
                .get(at + 1)
                .is_some_and(|(_, from)| *from <= pixel(x))
            {
                at += 1;
            }
            if let Some((column, _)) = lowest.get(at) {
                let distance = pixel(x.abs_diff(*column)).hypot(down(*column));
                *slot = lit(distance, columns[*column] * width + column);
            }
        }
    }
    out
}

fn pixel(value: usize) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    {
        value as f32
    }
}

#[cfg(test)]
mod tests {
    use super::{even_glow, nearest};
    use cutlass_picture::blur::blur_mask;

    /// A mask with its columns `ink` covered, `cover` of each pixel.
    fn bar(width: usize, height: usize, ink: std::ops::Range<usize>, cover: f32) -> Vec<f32> {
        (0..width * height)
            .map(|at| {
                if ink.contains(&(at % width)) {
                    cover
                } else {
                    0.0
                }
            })
            .collect()
    }

    #[test]
    fn the_nearest_ink_is_found_as_looking_at_all_of_it_finds_it() {
        let (width, height) = (23, 17);
        let mut seed = 7_u32;
        let mask: Vec<f32> = (0..width * height)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                f32::from(u8::from((seed >> 16).is_multiple_of(40)))
            })
            .collect();
        let found = nearest(&mask, width, height, |distance, _| distance);
        for (at, found) in found.iter().enumerate() {
            let least = mask
                .iter()
                .enumerate()
                .filter(|(_, cover)| **cover > 0.0)
                .map(|(ink, _)| {
                    let across = (ink % width).abs_diff(at % width) as f32;
                    let down = (ink / width).abs_diff(at / width) as f32;
                    across.hypot(down)
                })
                .fold(f32::MAX, f32::min);
            assert!((found - least).abs() < 1e-3, "{at}: {found} {least}");
        }
        let empty = nearest(&[0.0; 6], 3, 2, |_, _| 1.0);
        assert_eq!(empty, [0.0; 6]);
    }

    #[test]
    fn a_hairline_is_lit_as_a_heavy_stroke_is_and_a_heavy_one_as_when_blurred() {
        let (width, height) = (400, 200);
        for blur in [10.0, 40.0, 80.0] {
            let row = height / 2 * width;
            let thin = even_glow(&bar(width, height, 200..203, 1.0), width, height, blur);
            let heavy = even_glow(&bar(width, height, 0..203, 1.0), width, height, blur);
            let blurred = blur_mask(&bar(width, height, 0..203, 1.0), width, height, blur);
            for past in [2_usize, 6, 12, 20, 40] {
                let at = row + 202 + past;
                let was = (blurred[at] * 2.0).min(1.0);
                assert!((thin[at] - heavy[at]).abs() < 0.15, "{blur} {past}");
                assert!((heavy[at] - was).abs() < 0.12, "{blur} {past}");
            }
            let half = even_glow(&bar(width, height, 200..203, 0.5), width, height, blur);
            let at = row + 206;
            assert!((half[at] * 2.0 - thin[at]).abs() < 0.02);
        }
    }
}
