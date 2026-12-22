//! A glass shape: a pane flat in the middle that rounds down to its
//! outline, so what is behind it bends through that rounded edge.
//!
//! The renderer needs to know, at each point of the shape, how far in
//! from the outline it is and which way is inward. That is the shape's
//! field: its outline filled, then every inside pixel's distance to the
//! nearest outside one (an exact Euclidean distance transform), and that
//! distance's slope. It is drawn once per outline and size and kept, so a
//! still or moving glass shape costs nothing on the CPU after its first
//! frame; a keyed resize draws it again only when its picture's size
//! steps, as a drawn mask's does.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use cutlass_effects::{Mask, MaskArt, MaskFrame, MaskShape};
use cutlass_model::{MaterialShape, ShapePoint};

/// The widest or tallest a field is: the distance it holds is smooth, so
/// a larger shape's is drawn smaller and read between pixels.
pub const MAX_FIELD_EDGE: u32 = 512;
/// The most fields kept; past it they all go.
const MAX_KEPT: usize = 32;

/// A glass shape's field: `width` by `height` RGBA bytes covering its box
/// from -`reach` to `reach` each way (y up, the top row first). Red is the
/// distance in from the outline as a share of half the shape's shorter
/// side, up to 1; green and blue the inward direction across and up, each
/// 0.5 plus half of it; alpha how much of the pixel the shape covers.
#[derive(Clone, Debug, PartialEq)]
pub struct GlassField {
    pub width: u32,
    pub height: u32,
    pub reach: f32,
    pub texels: Arc<[u8]>,
}

/// One glass shape at one frame, for the renderer's glass pass: its field,
/// the map from a canvas pixel to its box (-1 to 1 each way, y up), half
/// its size in its own pixels, and its look, each already faded with the
/// clip.
#[derive(Clone, Debug, PartialEq)]
pub struct GlassPass {
    pub field: GlassField,
    pub frame: MaskFrame,
    pub half: [f32; 2],
    /// How far in the glass curves, as a share of half the shorter side.
    pub edge: f32,
    pub bend: f32,
    pub shine: f32,
    pub split: f32,
    /// Where the light comes from, degrees counterclockwise from the
    /// canvas's right.
    pub light: f32,
}

fn kept() -> &'static Mutex<HashMap<u64, GlassField>> {
    static KEPT: OnceLock<Mutex<HashMap<u64, GlassField>>> = OnceLock::new();
    KEPT.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `shape`'s field, or `None` for a line or a shape with no inside.
#[must_use]
pub fn glass_field(shape: &MaterialShape) -> Option<GlassField> {
    let cubics = cutlass_generated::shape_outline(shape);
    let (width, height) = shape.size();
    let (half_w, half_h) = (width.abs() / 2.0, height.abs() / 2.0);
    if cubics.is_empty() || !(half_w > 0.0 && half_h > 0.0) {
        return None;
    }
    // Drawn at no more than MAX_FIELD_EDGE either way; the mask picture
    // rounds its size up in steps of its own.
    let longest = width.abs().max(height.abs());
    let scale = (f64::from(MAX_FIELD_EDGE) / longest).min(1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let side = |length: f64| {
        (length.abs() * scale)
            .floor()
            .clamp(1.0, f64::from(MAX_FIELD_EDGE)) as u32
    };
    let (columns, rows) = (side(width), side(height));
    let key = {
        let mut hasher = DefaultHasher::new();
        for cubic in &cubics {
            for [x, y] in cubic {
                // Measured from the middle, as a share of the half size,
                // so a resize that only stretches still finds its field.
                (x / half_w).to_bits().hash(&mut hasher);
                (y / half_h).to_bits().hash(&mut hasher);
            }
        }
        (columns, rows, half_w.to_bits(), half_h.to_bits()).hash(&mut hasher);
        hasher.finish()
    };
    if let Ok(kept) = kept().lock()
        && let Some(field) = kept.get(&key)
    {
        return Some(field.clone());
    }
    let part = |[x, y]: [f64; 2]| [x / half_w, y / half_h];
    let offset = |from: [f64; 2], to: [f64; 2]| part([to[0] - from[0], to[1] - from[1]]);
    let points = (0..cubics.len())
        .map(|index| {
            let leaving = &cubics[index];
            let arriving = &cubics[(index + cubics.len() - 1) % cubics.len()];
            ShapePoint {
                at: part(leaving[0]),
                handle_in: offset(arriving[3], arriving[2]),
                handle_out: offset(leaving[0], leaving[1]),
                round: 0.0,
            }
        })
        .collect();
    let mut mask = Mask::new(MaskShape::Pen);
    mask.width = 1.0;
    mask.height = 1.0;
    // It fills the shape's own box, so there is nothing to keep true.
    mask.true_shape = false;
    let art = crate::mask_art::art_picture(&MaskArt::Pen { points }, &mask, (columns, rows), 1.0)?;
    #[allow(clippy::cast_possible_truncation)]
    let field = field_of(
        &art.alpha,
        (art.width, art.height),
        art.reach,
        (half_w as f32, half_h as f32),
    );
    if let Ok(mut kept) = kept().lock() {
        if kept.len() >= MAX_KEPT {
            kept.clear();
        }
        kept.insert(key, field.clone());
    }
    Some(field)
}

/// The field of a coverage picture `size` pixels across, covering a box
/// `half` shape pixels each way from its middle out to `reach` times that.
pub(crate) fn field_of(
    coverage: &[u8],
    size: (u32, u32),
    reach: f32,
    half: (f32, f32),
) -> GlassField {
    let (columns, rows) = (size.0 as usize, size.1 as usize);
    #[allow(clippy::cast_precision_loss)]
    let spacing = (
        2.0 * reach * half.0 / columns as f32,
        2.0 * reach * half.1 / rows as f32,
    );
    let inside: Vec<bool> = coverage.iter().map(|&alpha| alpha >= 128).collect();
    // Past the picture is outside: a shape that fills its box, as a
    // rectangle does, meets its outline at the picture's edge.
    let (wide, tall) = (columns + 2, rows + 2);
    let mut framed = vec![false; wide * tall];
    for y in 0..rows {
        framed[(y + 1) * wide + 1..(y + 1) * wide + 1 + columns]
            .copy_from_slice(&inside[y * columns..(y + 1) * columns]);
    }
    let padded = inside_distance(&framed, wide, tall, spacing);
    let distance: Vec<f32> = (0..rows)
        .flat_map(|y| {
            padded[(y + 1) * wide + 1..(y + 1) * wide + 1 + columns]
                .iter()
                .copied()
        })
        .collect();
    let most = half.0.min(half.1).max(1e-3);
    let at = |x: usize, y: usize| distance[y * columns + x];
    let mut directions = vec![[0.0_f32; 2]; columns * rows];
    for y in 0..rows {
        for x in 0..columns {
            if !inside[y * columns + x] {
                continue;
            }
            let (left, right) = (x.saturating_sub(1), (x + 1).min(columns - 1));
            let (up, down) = (y.saturating_sub(1), (y + 1).min(rows - 1));
            #[allow(clippy::cast_precision_loss)]
            let across = (at(right, y) - at(left, y)) / (spacing.0 * (right - left).max(1) as f32);
            #[allow(clippy::cast_precision_loss)]
            let downward = (at(x, down) - at(x, up)) / (spacing.1 * (down - up).max(1) as f32);
            let length = across.hypot(downward);
            if length > 1e-6 {
                // Rows run down the picture; the field's direction is up.
                directions[y * columns + x] = [across / length, -downward / length];
            }
        }
    }
    // The nearest outside pixel jumps from one to the next along a curved
    // outline, so the raw direction jitters pixel to pixel; the glass
    // magnifies that into streaks. Averaged over a few pixels it turns as
    // smoothly as the outline does.
    let mut directions = smoothed(&directions, &inside, columns, rows, SMOOTH_RADIUS);
    // A pixel the edge only partly covers takes the direction of an inside
    // neighbour, so the rim bends right out to where the shape fades.
    let found = directions.clone();
    for y in 0..rows {
        for x in 0..columns {
            let index = y * columns + x;
            if inside[index] || coverage[index] == 0 {
                continue;
            }
            let near = (y.saturating_sub(1)..=(y + 1).min(rows - 1))
                .flat_map(|ny| {
                    (x.saturating_sub(1)..=(x + 1).min(columns - 1)).map(move |nx| (nx, ny))
                })
                .map(|(nx, ny)| found[ny * columns + nx])
                .find(|[dx, dy]| *dx != 0.0 || *dy != 0.0);
            if let Some(direction) = near {
                directions[index] = direction;
            }
        }
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    let texels: Vec<u8> = (0..columns * rows)
        .flat_map(|index| {
            let [dx, dy] = directions[index];
            [
                byte(distance[index] / most),
                byte(0.5 + dx * 0.5),
                byte(0.5 + dy * 0.5),
                coverage[index],
            ]
        })
        .collect();
    GlassField {
        width: size.0,
        height: size.1,
        reach,
        texels: texels.into(),
    }
}

/// How many pixels each way the inward direction is averaged over.
const SMOOTH_RADIUS: usize = 3;

/// `directions` averaged over a box `radius` pixels each way, twice,
/// counting inside pixels only, then made unit length again; outside
/// pixels stay none.
fn smoothed(
    directions: &[[f32; 2]],
    inside: &[bool],
    columns: usize,
    rows: usize,
    radius: usize,
) -> Vec<[f32; 2]> {
    let mut sums: Vec<[f32; 2]> = directions.to_vec();
    let mut line: Vec<[f32; 2]> = Vec::with_capacity(columns.max(rows));
    for _ in 0..2 {
        // Across each row, then down each column, as running sums.
        for y in 0..rows {
            line.clear();
            line.extend_from_slice(&sums[y * columns..(y + 1) * columns]);
            box_line(&line, radius, |x, value| sums[y * columns + x] = value);
        }
        for x in 0..columns {
            line.clear();
            line.extend((0..rows).map(|y| sums[y * columns + x]));
            box_line(&line, radius, |y, value| sums[y * columns + x] = value);
        }
    }
    sums.iter()
        .zip(inside)
        .map(|(&[dx, dy], &is)| {
            let length = dx.hypot(dy);
            if is && length > 1e-6 {
                [dx / length, dy / length]
            } else {
                [0.0, 0.0]
            }
        })
        .collect()
}

/// Each place of `line` as the sum of the places `radius` either side of
/// it, handed to `put`.
fn box_line(line: &[[f32; 2]], radius: usize, mut put: impl FnMut(usize, [f32; 2])) {
    let mut sum = [0.0_f32; 2];
    for value in line.iter().take(radius) {
        sum[0] += value[0];
        sum[1] += value[1];
    }
    for place in 0..line.len() {
        if let Some(entering) = line.get(place + radius) {
            sum[0] += entering[0];
            sum[1] += entering[1];
        }
        put(place, sum);
        if place >= radius {
            let leaving = line[place - radius];
            sum[0] -= leaving[0];
            sum[1] -= leaving[1];
        }
    }
}

/// Each inside pixel's distance to the shape's outline, in shape pixels,
/// pixels `spacing` apart each way; 0 outside. The outline is taken half
/// way between an inside pixel and the outside one nearest it.
fn inside_distance(inside: &[bool], columns: usize, rows: usize, spacing: (f32, f32)) -> Vec<f32> {
    let far = f32::MAX / 4.0;
    // Squared distance to the nearest outside pixel, a column at a time,
    // then a row at a time (Felzenszwalb and Huttenlocher's transform).
    let mut squared: Vec<f32> = inside
        .iter()
        .map(|&is| if is { far } else { 0.0 })
        .collect();
    let mut line = Vec::with_capacity(columns.max(rows));
    let mut out = vec![0.0; columns.max(rows)];
    let mut scratch = Scratch::new(columns.max(rows));
    for x in 0..columns {
        line.clear();
        line.extend((0..rows).map(|y| squared[y * columns + x]));
        envelope(&line, spacing.1, &mut out[..rows], &mut scratch);
        for y in 0..rows {
            squared[y * columns + x] = out[y];
        }
    }
    for y in 0..rows {
        line.clear();
        line.extend_from_slice(&squared[y * columns..(y + 1) * columns]);
        envelope(&line, spacing.0, &mut out[..columns], &mut scratch);
        squared[y * columns..(y + 1) * columns].copy_from_slice(&out[..columns]);
    }
    let half_step = 0.5 * spacing.0.min(spacing.1);
    squared
        .iter()
        .zip(inside)
        .map(|(&value, &is)| {
            if is && value < far {
                (value.sqrt() - half_step).max(0.0)
            } else {
                0.0
            }
        })
        .collect()
}

struct Scratch {
    sites: Vec<usize>,
    bounds: Vec<f32>,
}

impl Scratch {
    fn new(length: usize) -> Self {
        Self {
            sites: vec![0; length],
            bounds: vec![0.0; length + 1],
        }
    }
}

/// The lower envelope of parabolas `(i - q)² step² + f(q)` over `f`,
/// written into `out`: each place's squared distance along one line.
fn envelope(f: &[f32], step: f32, out: &mut [f32], scratch: &mut Scratch) {
    let far = f32::MAX / 4.0;
    let step2 = step * step;
    #[allow(clippy::cast_precision_loss)]
    let meet = |q: usize, v: usize| {
        let (qf, vf) = (q as f32, v as f32);
        ((f[q] + qf * qf * step2) - (f[v] + vf * vf * step2)) / (2.0 * step2 * (qf - vf))
    };
    let mut count = 0_usize;
    for (q, &value) in f.iter().enumerate() {
        if value >= far {
            continue;
        }
        if count == 0 {
            scratch.sites[0] = q;
            scratch.bounds[0] = f32::NEG_INFINITY;
            scratch.bounds[1] = f32::INFINITY;
            count = 1;
            continue;
        }
        let mut s = meet(q, scratch.sites[count - 1]);
        while count > 0 && s <= scratch.bounds[count - 1] {
            count -= 1;
            if count > 0 {
                s = meet(q, scratch.sites[count - 1]);
            }
        }
        if count == 0 {
            scratch.sites[0] = q;
            scratch.bounds[0] = f32::NEG_INFINITY;
            scratch.bounds[1] = f32::INFINITY;
            count = 1;
            continue;
        }
        scratch.sites[count] = q;
        scratch.bounds[count] = s;
        scratch.bounds[count + 1] = f32::INFINITY;
        count += 1;
    }
    if count == 0 {
        out.fill(far);
        return;
    }
    let mut k = 0;
    for (place, slot) in out.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let at = place as f32;
        while scratch.bounds[k + 1] < at {
            k += 1;
        }
        let site = scratch.sites[k];
        #[allow(clippy::cast_precision_loss)]
        let gap = (at - site as f32) * step;
        *slot = gap * gap + f[site];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_model::ShapeKind;

    fn texel(field: &GlassField, x: u32, y: u32) -> [u8; 4] {
        let at = ((y * field.width + x) * 4) as usize;
        field.texels[at..at + 4].try_into().unwrap()
    }

    #[test]
    fn the_transform_is_the_true_distance_to_the_nearest_outside_pixel() {
        // A 9 by 9 square with one outside pixel at a corner of a block
        // of inside ones, spaced 2 across and 1 down.
        let (columns, rows) = (9, 9);
        let mut inside = vec![true; columns * rows];
        inside[0] = false;
        let distance = inside_distance(&inside, columns, rows, (2.0, 1.0));
        for y in 0..rows {
            for x in 0..columns {
                #[allow(clippy::cast_precision_loss)]
                let truth = ((x as f32 * 2.0).hypot(y as f32) - 0.5).max(0.0);
                let got = distance[y * columns + x];
                assert!((got - truth).abs() < 1e-3, "({x}, {y}): {got} not {truth}");
            }
        }
        // All outside is no distance at all.
        assert!(
            inside_distance(&[false; 4], 2, 2, (1.0, 1.0))
                .iter()
                .all(|d| *d == 0.0)
        );
    }

    #[test]
    fn a_rectangle_field_deepens_inward_and_points_to_the_middle() {
        let shape = MaterialShape::preset("pane".into(), ShapeKind::Rectangle, 400.0, 200.0);
        let field = glass_field(&shape).unwrap();
        assert!(field.width >= 400 && field.height >= 200);
        assert_eq!(
            field.texels.len(),
            (field.width * field.height * 4) as usize
        );
        let middle_row = field.height / 2;
        // Deeper going in from the left edge, then flat at half the
        // shorter side.
        let depth: Vec<u8> = (0..field.width / 2)
            .map(|x| texel(&field, x, middle_row)[0])
            .collect();
        assert!(depth.windows(2).all(|pair| pair[0] <= pair[1]), "{depth:?}");
        assert!(texel(&field, field.width / 2, middle_row)[0] >= 250);
        // Near the left edge inward is to the right; near the top, down.
        let left = texel(&field, 6, middle_row);
        assert!(left[1] > 240 && (120..=136).contains(&left[2]), "{left:?}");
        let top = texel(&field, field.width / 2, 6);
        assert!(top[2] < 15 && (120..=136).contains(&top[1]), "{top:?}");
    }

    #[test]
    fn a_circle_rim_points_at_the_middle_without_jitter() {
        let circle = MaterialShape::preset("o".into(), ShapeKind::Circle, 300.0, 300.0);
        let field = glass_field(&circle).unwrap();
        let (w, h) = (field.width as f32, field.height as f32);
        let mut worst = 0.0_f32;
        for step in 0..360 {
            let turn = (step as f32).to_radians();
            // A little in from the outline, in picture pixels (rows down).
            let x = w / 2.0 + turn.cos() * w * 0.45;
            let y = h / 2.0 - turn.sin() * h * 0.45;
            let [_, gx, gy, cover] = texel(&field, x as u32, y as u32);
            assert!(cover > 200, "inside at {step}");
            let got = (f32::from(gy) / 127.5 - 1.0).atan2(f32::from(gx) / 127.5 - 1.0);
            // Inward is back toward the middle, with y up.
            let truth = (turn + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU);
            let off = (got.rem_euclid(std::f32::consts::TAU) - truth).abs();
            worst = worst.max(off.min(std::f32::consts::TAU - off));
        }
        assert!(
            worst < 4_f32.to_radians(),
            "{} degrees off",
            worst.to_degrees()
        );
    }

    #[test]
    fn a_line_has_no_field_and_a_big_shape_is_drawn_no_larger_than_the_cap() {
        let line = MaterialShape::preset("l".into(), ShapeKind::Line, 400.0, 0.0);
        assert_eq!(glass_field(&line), None);
        let big = MaterialShape::preset("b".into(), ShapeKind::Circle, 3_000.0, 1_500.0);
        let field = glass_field(&big).unwrap();
        assert!(field.width <= MAX_FIELD_EDGE && field.height <= MAX_FIELD_EDGE);
        // Kept: the same shape's field is the same picture, not drawn again.
        let again = glass_field(&big).unwrap();
        assert!(Arc::ptr_eq(&field.texels, &again.texels));
    }

    #[test]
    fn a_large_field_is_drawn_in_good_time() {
        // The cap's worst case: a 512 by 512 picture, all inside but its
        // border. Debug builds are slow, so the bound is coarse.
        let size = MAX_FIELD_EDGE as usize;
        let mut coverage = vec![255_u8; size * size];
        for i in 0..size {
            coverage[i] = 0;
            coverage[(size - 1) * size + i] = 0;
            coverage[i * size] = 0;
            coverage[i * size + size - 1] = 0;
        }
        let start = std::time::Instant::now();
        let field = field_of(
            &coverage,
            (MAX_FIELD_EDGE, MAX_FIELD_EDGE),
            1.0,
            (256.0, 256.0),
        );
        assert!(start.elapsed() < std::time::Duration::from_secs(2));
        assert!(texel(&field, 256, 256)[0] >= 250);
    }
}
