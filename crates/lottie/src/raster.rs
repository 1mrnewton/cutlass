//! The CPU rasterizer, the same arithmetic as the WGSL in [`crate::WGSL`].
//!
//! Each pixel holds sixteen samples, four rows of four, at `(i + 0.5) / 4`
//! of the pixel. A sample is inside a fill when the edges crossing its row
//! to its right wind round it (non-zero) or cross an odd number of times
//! (even-odd). An edge crosses a row at `y` when `y` is in `[y0, y1)`, its
//! ends taken in either order. Coverage is the share of samples inside. The
//! paint is read once, at the pixel center. Every draw lands with
//! premultiplied "over" and is rounded to bytes, as an 8-bit GPU target is.

use crate::scene::{
    Bounds, Edge, Fill, FillRule, Gradient, GradientKind, Group, Item, Mask, Paint, Scene, touched,
};

/// Samples per pixel edge; a pixel has this squared.
const GRID: u32 = 4;
const SAMPLES: f32 = (GRID * GRID) as f32;

/// The scene as premultiplied RGBA bytes, row by row.
#[must_use]
pub fn rasterize(scene: &Scene) -> Vec<u8> {
    let area = Bounds {
        x0: 0,
        y0: 0,
        x1: scene.width,
        y1: scene.height,
    };
    draw(&scene.items, area)
}

/// Where the pixel `(x, y)` of the output is in a canvas of `area`, row by
/// row from its top.
fn place(area: Bounds, x: u32, y: u32) -> usize {
    (y - area.y0) as usize * (area.x1 - area.x0) as usize + (x - area.x0) as usize
}

fn within(a: Bounds, b: Bounds) -> Option<Bounds> {
    let both = Bounds {
        x0: a.x0.max(b.x0),
        y0: a.y0.max(b.y0),
        x1: a.x1.min(b.x1),
        y1: a.y1.min(b.y1),
    };
    (both.x0 < both.x1 && both.y0 < both.y1).then_some(both)
}

/// The part of the output in `area`.
fn draw(items: &[Item], area: Bounds) -> Vec<u8> {
    let mut canvas = vec![0_u8; area.area() as usize * 4];
    for item in items {
        match item {
            Item::Fill(fill) => draw_fill(&mut canvas, area, fill),
            Item::Group(group) => draw_group(&mut canvas, area, group),
        }
    }
    canvas
}

fn to_byte(value: f32) -> u8 {
    (value * 255.0).round().clamp(0.0, 255.0) as u8
}

fn over(slot: &mut [u8], source: [f32; 4]) {
    let keep = 1.0 - source[3];
    for (channel, value) in slot.iter_mut().zip(source) {
        *channel = to_byte(value + f32::from(*channel) / 255.0 * keep);
    }
}

fn draw_fill(canvas: &mut [u8], area: Bounds, fill: &Fill) {
    let Some(bounds) = within(fill.bounds, area) else {
        return;
    };
    let solid = matches!(fill.paint, Paint::Solid(_)).then(|| shade(&fill.paint, 0.0, 0.0));
    sample_counts(&fill.edges, fill.rule, bounds, |y, x0, counts| {
        let row = place(area, x0, y);
        // One colour over pixels alike comes to the same bytes, and a
        // shape is mostly that: the last pixel's are written again.
        let mut last: Option<(u8, [u8; 4], [u8; 4])> = None;
        for (offset, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let x = x0 + offset as u32;
            let at = (row + offset) * 4;
            let Some(slot) = canvas.get_mut(at..at + 4) else {
                continue;
            };
            let under = [slot[0], slot[1], slot[2], slot[3]];
            if let Some((covered, was, now)) = last
                && covered == count
                && was == under
            {
                slot.copy_from_slice(&now);
                continue;
            }
            let coverage = f32::from(count) / SAMPLES;
            let color = solid.unwrap_or_else(|| shade(&fill.paint, x as f32 + 0.5, y as f32 + 0.5));
            over(slot, color.map(|channel| channel * coverage));
            if solid.is_some() {
                last = Some((count, under, [slot[0], slot[1], slot[2], slot[3]]));
            }
        }
    });
}

/// How much of each pixel of a `width` by `height` picture `edges` fill by
/// the non-zero rule, 0 to 255, row by row from the top.
#[must_use]
pub fn coverage(edges: &[Edge], width: u32, height: u32) -> Vec<u8> {
    let area = Bounds {
        x0: 0,
        y0: 0,
        x1: width,
        y1: height,
    };
    let mut map = vec![0_u8; area.area() as usize];
    coverage_map(edges, (width, height), area, &mut map);
    for value in &mut map {
        *value = to_byte(f32::from(*value) / SAMPLES);
    }
    map
}

/// Sample counts, 0 to 16, for every pixel of `edges` over `area` of the
/// output, into `map`, which holds that many.
fn coverage_map(edges: &[Edge], (width, height): (u32, u32), area: Bounds, map: &mut [u8]) {
    map.fill(0);
    if let Some(bounds) = Bounds::of(edges, width, height).and_then(|bounds| within(bounds, area)) {
        sample_counts(edges, FillRule::NonZero, bounds, |y, x0, counts| {
            let at = place(area, x0, y);
            if let Some(row) = map.get_mut(at..at + counts.len()) {
                row.copy_from_slice(counts);
            }
        });
    }
}

/// How much `masks` show of each pixel of `area`, one mask after another:
/// a layer may have thousands, and only the last one's cover is kept.
fn masked(masks: &[Mask], start: f32, area: Bounds) -> Vec<f32> {
    let pixels = area.area() as usize;
    let mut shown = vec![start; pixels];
    let mut map = vec![0_u8; pixels];
    let mut grown = Vec::new();
    // Bounds of the part drawn are all the output a mask's cover is read
    // for, so it need not be cut to the rest.
    let output = (area.x1, area.y1);
    for mask in masks {
        coverage_map(&mask.edges, output, area, &mut map);
        if let Some(expansion) = &mask.expansion {
            grown.resize(pixels, 0);
            coverage_map(&expansion.edges, output, area, &mut grown);
        }
        for (pixel, (value, cover)) in shown.iter_mut().zip(&map).enumerate() {
            let mut coverage = f32::from(*cover) / SAMPLES;
            if let Some(expansion) = &mask.expansion {
                let extra = f32::from(grown[pixel]) / SAMPLES;
                coverage = if expansion.grow {
                    coverage + extra - coverage * extra
                } else {
                    coverage * (1.0 - extra)
                };
            }
            let covered = if mask.inverted {
                1.0 - coverage
            } else {
                coverage
            };
            *value = mask.mode.combine(*value, covered * mask.opacity);
        }
    }
    shown
}

fn draw_group(canvas: &mut [u8], area: Bounds, group: &Group) {
    let Some(part) = touched(&group.items).and_then(|bounds| within(bounds, area)) else {
        return;
    };
    let child = draw(&group.items, part);
    let matte = group
        .matte
        .as_ref()
        .map(|matte| (matte.mode, draw(&matte.items, part)));
    let masks = (!group.masks.is_empty()).then(|| masked(&group.masks, group.mask_start(), part));
    let wide = (part.x1 - part.x0) as usize;
    for (row, own) in child.chunks_exact(wide * 4).enumerate() {
        let at = place(area, part.x0, part.y0 + row as u32) * 4;
        let Some(slots) = canvas.get_mut(at..at + wide * 4) else {
            continue;
        };
        for (column, (slot, own)) in slots
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(own.as_chunks::<4>().0)
            .enumerate()
        {
            if own[3] == 0 && own[..3].iter().all(|channel| *channel == 0) {
                continue;
            }
            let pixel = row * wide + column;
            let mut factor = group.opacity;
            if let Some(masks) = &masks {
                factor *= masks[pixel];
            }
            if let Some((mode, matte)) = &matte {
                let at = pixel * 4;
                let texel = [0, 1, 2, 3].map(|channel| f32::from(matte[at + channel]) / 255.0);
                factor *= mode.factor(texel);
            }
            let source = [0, 1, 2, 3].map(|channel| f32::from(own[channel]) / 255.0 * factor);
            over(slot, source);
        }
    }
}

/// Count the samples `left..right` of one sample row, [`GRID`] to a pixel,
/// into the pixels they fall in.
fn add_samples(counts: &mut [u8], left: u32, right: u32) {
    let (first, last) = ((left / GRID) as usize, (right / GRID) as usize);
    let (before, after) = ((left % GRID) as u8, (right % GRID) as u8);
    if first == last {
        counts[first] += after - before;
        return;
    }
    // The pixels wholly inside, then what the first lacks and the last has.
    for count in &mut counts[first..last] {
        *count += GRID as u8;
    }
    counts[first] -= before;
    if after > 0 {
        counts[last] += after;
    }
}

/// Visit each row of `bounds` with the sample count of each of its pixels.
fn sample_counts(
    edges: &[Edge],
    rule: FillRule,
    bounds: Bounds,
    mut visit: impl FnMut(u32, u32, &[u8]),
) {
    let Bounds { x0, y0, x1, y1 } = bounds;
    let mut counts = vec![0_u8; (x1 - x0) as usize];
    // Edges by the first pixel row they reach; a row keeps those it crosses.
    let rows = (y1 - y0) as usize;
    let mut starts: Vec<Vec<usize>> = vec![Vec::new(); rows];
    for (index, edge) in edges.iter().enumerate() {
        let top = edge.y0.min(edge.y1);
        let bottom = edge.y0.max(edge.y1);
        if !(bottom >= y0 as f32 && top < y1 as f32) {
            continue;
        }
        let row = (top.floor().max(y0 as f32) as u32).min(y1 - 1) - y0;
        starts[row as usize].push(index);
    }
    let mut active: Vec<usize> = Vec::new();
    let mut crossings: Vec<(f32, i32)> = Vec::new();
    let low = f64::from(x0 * GRID);
    let high = f64::from(x1 * GRID);
    for (row, starting) in starts.iter().enumerate() {
        let y = y0 + row as u32;
        active.extend_from_slice(starting);
        active.retain(|&index| edges[index].y0.max(edges[index].y1) > y as f32);
        counts.fill(0);
        for sub in 0..GRID {
            let ys = y as f32 + (sub as f32 + 0.5) * 0.25;
            crossings.clear();
            for &index in &active {
                let edge = &edges[index];
                if (edge.y0 <= ys && ys < edge.y1) || (edge.y1 <= ys && ys < edge.y0) {
                    let x = edge.x0 + (ys - edge.y0) * (edge.x1 - edge.x0) / (edge.y1 - edge.y0);
                    let dir = if edge.y1 > edge.y0 { 1 } else { -1 };
                    crossings.push((x, dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut winding: i32 = crossings.iter().map(|crossing| crossing.1).sum();
            // Sample `n` sits at x = (n + 0.5) / 4; it is right of a
            // crossing at `c` when n >= 4c - 0.5.
            let index_of = |x: f32| (4.0 * f64::from(x) - 0.5).ceil().clamp(low, high);
            let mut left = low;
            for at in 0..=crossings.len() {
                let right = crossings
                    .get(at)
                    .map_or(high, |crossing| index_of(crossing.0));
                let inside = match rule {
                    FillRule::NonZero => winding != 0,
                    FillRule::EvenOdd => winding % 2 != 0,
                };
                if inside && right > left {
                    add_samples(
                        &mut counts,
                        left as u32 - x0 * GRID,
                        right as u32 - x0 * GRID,
                    );
                }
                if let Some(crossing) = crossings.get(at) {
                    winding -= crossing.1;
                    left = left.max(right);
                }
            }
        }
        visit(y, x0, &counts);
    }
}

/// The premultiplied color of `paint` at the output point `(x, y)`.
#[must_use]
pub fn shade(paint: &Paint, x: f32, y: f32) -> [f32; 4] {
    let [r, g, b, a] = match paint {
        Paint::Solid(color) => *color,
        Paint::Gradient(gradient) => {
            let [r, g, b, a] = ramp(gradient, gradient_t(gradient, x, y));
            [r, g, b, a * gradient.opacity]
        }
    };
    [r * a, g * a, b * a, a]
}

/// Where the point `(x, y)` falls along the gradient, 0 to 1.
fn gradient_t(gradient: &Gradient, x: f32, y: f32) -> f32 {
    let [a, b, c, d, e, f] = gradient.to_gradient;
    let gx = a * x + b * y + c;
    let gy = d * x + e * y + f;
    let t = match gradient.kind {
        GradientKind::Linear => {
            let dx = gradient.end[0] - gradient.start[0];
            let dy = gradient.end[1] - gradient.start[1];
            let length = dx * dx + dy * dy;
            if length > 0.0 {
                ((gx - gradient.start[0]) * dx + (gy - gradient.start[1]) * dy) / length
            } else {
                1.0
            }
        }
        GradientKind::Radial => {
            let r = gradient.radius;
            let cx = gradient.start[0] - gradient.focal[0];
            let cy = gradient.start[1] - gradient.focal[1];
            let px = gx - gradient.focal[0];
            let py = gy - gradient.focal[1];
            let qa = cx * cx + cy * cy - r * r;
            let qb = px * cx + py * cy;
            let qc = px * px + py * py;
            if r <= 1e-6 || qa >= -1e-6 {
                1.0
            } else {
                (qb - (qb * qb - qa * qc).max(0.0).sqrt()) / qa
            }
        }
    };
    if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn ramp(gradient: &Gradient, t: f32) -> [f32; 4] {
    let stops = &gradient.stops;
    let Some(first) = stops.first() else {
        return [0.0; 4];
    };
    if t <= first.offset {
        return first.color;
    }
    // The first stop at or past `t`; a pixel may have hundreds to pass.
    let past = stops.partition_point(|stop| stop.offset < t);
    if let (Some(a), Some(b)) = (stops.get(past.wrapping_sub(1)), stops.get(past)) {
        let span = b.offset - a.offset;
        let k = if span > 0.0 {
            (t - a.offset) / span
        } else {
            1.0
        };
        return [0, 1, 2, 3]
            .map(|channel| a.color[channel] + (b.color[channel] - a.color[channel]) * k);
    }
    stops.last().map_or([0.0; 4], |last| last.color)
}

#[cfg(test)]
mod tests {
    /// Every group and mask on a canvas of the whole output: what the
    /// part of it a group touches has to come to.
    fn whole(items: &[Item], width: u32, height: u32) -> Vec<u8> {
        let area = Bounds {
            x0: 0,
            y0: 0,
            x1: width,
            y1: height,
        };
        let mut canvas = vec![0_u8; area.area() as usize * 4];
        for item in items {
            let group = match item {
                Item::Fill(fill) => {
                    draw_fill(&mut canvas, area, fill);
                    continue;
                }
                Item::Group(group) => group,
            };
            let child = whole(&group.items, width, height);
            let matte = group
                .matte
                .as_ref()
                .map(|matte| (matte.mode, whole(&matte.items, width, height)));
            let cover = |edges: &[Edge]| -> Vec<f32> {
                let bytes = coverage(edges, width, height);
                bytes.iter().map(|byte| f32::from(*byte) / 255.0).collect()
            };
            let covers: Vec<(Vec<f32>, Option<Vec<f32>>)> = group
                .masks
                .iter()
                .map(|mask| {
                    let grown = mask.expansion.as_ref().map(|grown| cover(&grown.edges));
                    (cover(&mask.edges), grown)
                })
                .collect();
            for (pixel, slot) in canvas.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let own = &child[pixel * 4..pixel * 4 + 4];
                if own == [0; 4] {
                    continue;
                }
                let mut value = group.mask_start();
                for (mask, (cover, grown)) in group.masks.iter().zip(&covers) {
                    let mut shown = cover[pixel];
                    if let (Some(expansion), Some(grown)) = (&mask.expansion, grown) {
                        let extra = grown[pixel];
                        shown = if expansion.grow {
                            shown + extra - shown * extra
                        } else {
                            shown * (1.0 - extra)
                        };
                    }
                    let shown = if mask.inverted { 1.0 - shown } else { shown };
                    value = mask.mode.combine(value, shown * mask.opacity);
                }
                let mut factor = group.opacity;
                if !group.masks.is_empty() {
                    factor *= value;
                }
                if let Some((mode, matte)) = &matte {
                    factor *= mode.factor(
                        [0, 1, 2, 3].map(|channel| f32::from(matte[pixel * 4 + channel]) / 255.0),
                    );
                }
                over(
                    slot,
                    [0, 1, 2, 3].map(|channel| f32::from(own[channel]) / 255.0 * factor),
                );
            }
        }
        canvas
    }

    /// A group is drawn where its items are and nowhere else, its masks
    /// one after another, and comes to what whole canvases would.
    #[test]
    fn a_group_drawn_in_part_is_the_group_drawn_whole() {
        const SIZE: u32 = 24;
        let mut seed = 5_u32;
        let mut next = |most: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % most
        };
        // Whole pixels, so a cover is 0 or 1 and its bytes are exact.
        let some = |next: &mut dyn FnMut(u32) -> u32| {
            let (x, y) = (next(20) as f32 - 4.0, next(20) as f32 - 4.0);
            square(x, y, x + 2.0 + next(12) as f32, y + 2.0 + next(12) as f32)
        };
        let modes = [
            MaskMode::Add,
            MaskMode::Subtract,
            MaskMode::Intersect,
            MaskMode::Lighten,
            MaskMode::Darken,
            MaskMode::Difference,
        ];
        let mut drawn = 0;
        for round in 0..200_u32 {
            let color = [0.5, 0.25, 1.0, 0.25 + next(4) as f32 * 0.25];
            let content = |edges: Vec<Edge>| {
                Bounds::of(&edges, SIZE, SIZE).map(|bounds| {
                    Item::Fill(Fill {
                        edges,
                        rule: FillRule::NonZero,
                        paint: Paint::Solid(color),
                        bounds,
                    })
                })
            };
            let masks = (0..round % 4)
                .map(|_| Mask {
                    mode: modes[next(6) as usize],
                    inverted: next(2) == 0,
                    opacity: 0.5 + next(2) as f32 * 0.5,
                    edges: some(&mut next),
                    expansion: (next(3) == 0).then(|| Expansion {
                        grow: next(2) == 0,
                        edges: some(&mut next),
                    }),
                })
                .collect();
            let matte = (round % 3 == 0).then(|| Matte {
                mode: [
                    MatteMode::Alpha,
                    MatteMode::AlphaInverted,
                    MatteMode::Luma,
                    MatteMode::LumaInverted,
                ][next(4) as usize],
                items: content(some(&mut next)).into_iter().collect(),
            });
            let inner = Group {
                opacity: 0.75,
                masks,
                matte,
                items: (0..2).filter_map(|_| content(some(&mut next))).collect(),
            };
            let outer = Group {
                opacity: 0.5,
                masks: Vec::new(),
                matte: None,
                items: content(some(&mut next))
                    .into_iter()
                    .chain([Item::Group(inner.clone())])
                    .collect(),
            };
            let items: Vec<Item> = content(some(&mut next))
                .into_iter()
                .chain([Item::Group(inner), Item::Group(outer)])
                .collect();
            let expected = whole(&items, SIZE, SIZE);
            drawn += usize::from(expected.iter().any(|byte| *byte != 0));
            let scene = Scene {
                width: SIZE,
                height: SIZE,
                items,
            };
            assert!(rasterize(&scene) == expected, "round {round}");
        }
        assert!(drawn > 150, "{drawn}");
    }

    use super::*;
    use crate::scene::{Expansion, MaskMode, Matte, MatteMode, Stop};

    fn square(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<Edge> {
        vec![
            Edge { x0: x1, y0, x1, y1 },
            Edge {
                x0,
                y0: y1,
                x1: x0,
                y1: y0,
            },
        ]
    }

    fn fill(edges: Vec<Edge>, color: [f32; 4], size: u32) -> Item {
        let bounds = Bounds::of(&edges, size, size).unwrap();
        Item::Fill(Fill {
            edges,
            rule: FillRule::NonZero,
            paint: Paint::Solid(color),
            bounds,
        })
    }

    fn pixel(bytes: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let at = (y * width + x) as usize * 4;
        [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
    }

    /// Whole runs of a shape are filled at once and its colour worked out
    /// once: the bytes are those of counting each sample and painting each
    /// pixel on its own.
    #[test]
    fn runs_paint_what_each_sample_and_pixel_would() {
        const SIZE: u32 = 40;
        let mut seed = 9_u32;
        let mut next = |most: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65_536.0 * most
        };
        for round in 0..60 {
            let items: Vec<(Vec<Edge>, FillRule, [f32; 4])> = (0..3)
                .map(|_| {
                    let points: Vec<[f32; 2]> = (0..3 + round % 5)
                        .map(|_| [next(50.0) - 5.0, next(50.0) - 5.0])
                        .collect();
                    let edges = (0..points.len())
                        .map(|at| {
                            let (from, to) = (points[at], points[(at + 1) % points.len()]);
                            Edge {
                                x0: from[0],
                                y0: from[1],
                                x1: to[0],
                                y1: to[1],
                            }
                        })
                        .collect();
                    let rule = if next(1.0) < 0.5 {
                        FillRule::NonZero
                    } else {
                        FillRule::EvenOdd
                    };
                    (
                        edges,
                        rule,
                        [next(1.0), next(1.0), next(1.0), next(1.4).min(1.0)],
                    )
                })
                .collect();
            let mut plain = vec![0_u8; (SIZE * SIZE * 4) as usize];
            for (edges, rule, color) in &items {
                for (index, slot) in plain.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (x, y) = (index as u32 % SIZE, index as u32 / SIZE);
                    let inside = (0..GRID * GRID)
                        .filter(|sample| {
                            let sx = f64::from(x * GRID + sample % GRID);
                            let sy = y as f32 + ((sample / GRID) as f32 + 0.5) * 0.25;
                            let winding: i32 = edges
                                .iter()
                                .filter(|edge| {
                                    (edge.y0 <= sy && sy < edge.y1)
                                        || (edge.y1 <= sy && sy < edge.y0)
                                })
                                .filter(|edge| {
                                    let at = edge.x0
                                        + (sy - edge.y0) * (edge.x1 - edge.x0)
                                            / (edge.y1 - edge.y0);
                                    sx < (4.0 * f64::from(at) - 0.5).ceil()
                                })
                                .map(|edge| if edge.y1 > edge.y0 { 1 } else { -1 })
                                .sum();
                            match rule {
                                FillRule::NonZero => winding != 0,
                                FillRule::EvenOdd => winding % 2 != 0,
                            }
                        })
                        .count();
                    if inside > 0 {
                        let cover = inside as f32 / SAMPLES;
                        let paint = shade(&Paint::Solid(*color), 0.0, 0.0);
                        over(slot, paint.map(|channel| channel * cover));
                    }
                }
            }
            let items = items
                .into_iter()
                .filter_map(|(edges, rule, color)| {
                    let bounds = Bounds::of(&edges, SIZE, SIZE)?;
                    Some(Item::Fill(Fill {
                        edges,
                        rule,
                        paint: Paint::Solid(color),
                        bounds,
                    }))
                })
                .collect();
            let scene = Scene {
                width: SIZE,
                height: SIZE,
                items,
            };
            assert!(rasterize(&scene) == plain, "round {round}");
        }
    }

    #[test]
    fn a_pixel_aligned_square_is_solid_inside_and_clear_outside() {
        let scene = Scene {
            width: 8,
            height: 8,
            items: vec![fill(square(2.0, 2.0, 6.0, 6.0), [1.0, 0.0, 0.0, 1.0], 8)],
        };
        let bytes = rasterize(&scene);
        assert_eq!(pixel(&bytes, 8, 2, 2), [255, 0, 0, 255]);
        assert_eq!(pixel(&bytes, 8, 5, 5), [255, 0, 0, 255]);
        assert_eq!(pixel(&bytes, 8, 6, 5), [0, 0, 0, 0]);
        assert_eq!(pixel(&bytes, 8, 1, 2), [0, 0, 0, 0]);
    }

    #[test]
    fn a_half_pixel_edge_covers_half_the_samples() {
        let scene = Scene {
            width: 4,
            height: 1,
            items: vec![fill(square(0.0, 0.0, 1.5, 1.0), [1.0, 1.0, 1.0, 1.0], 4)],
        };
        let bytes = rasterize(&scene);
        assert_eq!(pixel(&bytes, 4, 0, 0), [255; 4]);
        assert_eq!(pixel(&bytes, 4, 1, 0), [128; 4]);
        assert_eq!(pixel(&bytes, 4, 2, 0), [0; 4]);
    }

    #[test]
    fn even_odd_leaves_the_inner_square_open_and_non_zero_fills_it() {
        let mut edges = square(0.0, 0.0, 8.0, 8.0);
        edges.extend(square(2.0, 2.0, 6.0, 6.0));
        let bounds = Bounds::of(&edges, 8, 8).unwrap();
        let mut scene = Scene {
            width: 8,
            height: 8,
            items: vec![Item::Fill(Fill {
                edges,
                rule: FillRule::EvenOdd,
                paint: Paint::Solid([0.0, 0.0, 1.0, 1.0]),
                bounds,
            })],
        };
        let even_odd = rasterize(&scene);
        assert_eq!(pixel(&even_odd, 8, 4, 4), [0; 4]);
        assert_eq!(pixel(&even_odd, 8, 0, 0), [0, 0, 255, 255]);
        if let Item::Fill(fill) = &mut scene.items[0] {
            fill.rule = FillRule::NonZero;
        }
        let non_zero = rasterize(&scene);
        assert_eq!(pixel(&non_zero, 8, 4, 4), [0, 0, 255, 255]);
    }

    #[test]
    fn a_linear_gradient_runs_from_its_first_stop_to_its_last() {
        let gradient = Gradient {
            kind: GradientKind::Linear,
            to_gradient: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            start: [0.0, 0.0],
            end: [10.0, 0.0],
            focal: [0.0, 0.0],
            radius: 0.0,
            stops: vec![
                Stop {
                    offset: 0.0,
                    color: [0.0, 0.0, 0.0, 1.0],
                },
                Stop {
                    offset: 1.0,
                    color: [1.0, 1.0, 1.0, 1.0],
                },
            ],
            opacity: 1.0,
        };
        let paint = Paint::Gradient(gradient.clone());
        assert_eq!(shade(&paint, 0.0, 3.0), [0.0, 0.0, 0.0, 1.0]);
        assert!((shade(&paint, 5.0, 3.0)[0] - 0.5).abs() < 1e-6);
        assert_eq!(shade(&paint, 20.0, 3.0), [1.0, 1.0, 1.0, 1.0]);
        let radial = Paint::Gradient(Gradient {
            kind: GradientKind::Radial,
            ..gradient
        });
        let Paint::Gradient(mut radial_gradient) = radial else {
            unreachable!()
        };
        radial_gradient.radius = 10.0;
        let radial = Paint::Gradient(radial_gradient);
        assert!((shade(&radial, 5.0, 0.0)[0] - 0.5).abs() < 1e-6);
        assert!((shade(&radial, 0.0, 5.0)[0] - 0.5).abs() < 1e-6);
        assert_eq!(shade(&radial, 0.0, 0.0)[0], 0.0);
    }

    #[test]
    fn masks_and_mattes_limit_a_group() {
        let size = 8;
        let content = fill(square(0.0, 0.0, 8.0, 8.0), [1.0, 1.0, 1.0, 1.0], size);
        let left = square(0.0, 0.0, 4.0, 8.0);
        let group = |masks: Vec<Mask>, matte: Option<Matte>| Scene {
            width: size,
            height: size,
            items: vec![Item::Group(Group {
                opacity: 1.0,
                masks,
                matte,
                items: vec![content.clone()],
            })],
        };
        let add = Mask {
            mode: MaskMode::Add,
            inverted: false,
            opacity: 1.0,
            edges: left.clone(),
            expansion: None,
        };
        let masked = rasterize(&group(vec![add.clone()], None));
        assert_eq!(pixel(&masked, size, 1, 1), [255; 4]);
        assert_eq!(pixel(&masked, size, 6, 1), [0; 4]);
        let inverted = rasterize(&group(
            vec![Mask {
                inverted: true,
                ..add.clone()
            }],
            None,
        ));
        assert_eq!(pixel(&inverted, size, 1, 1), [0; 4]);
        assert_eq!(pixel(&inverted, size, 6, 1), [255; 4]);
        let subtract = rasterize(&group(
            vec![Mask {
                mode: MaskMode::Subtract,
                ..add.clone()
            }],
            None,
        ));
        assert_eq!(pixel(&subtract, size, 1, 1), [0; 4]);
        assert_eq!(pixel(&subtract, size, 6, 1), [255; 4]);
        let half = rasterize(&group(
            vec![Mask {
                opacity: 0.5,
                ..add.clone()
            }],
            None,
        ));
        assert_eq!(pixel(&half, size, 1, 1), [128; 4]);
        let intersect = rasterize(&group(
            vec![
                add,
                Mask {
                    mode: MaskMode::Intersect,
                    inverted: false,
                    opacity: 1.0,
                    edges: square(0.0, 0.0, 8.0, 4.0),
                    expansion: None,
                },
            ],
            None,
        ));
        assert_eq!(pixel(&intersect, size, 1, 1), [255; 4]);
        assert_eq!(pixel(&intersect, size, 1, 6), [0; 4]);
        assert_eq!(pixel(&intersect, size, 6, 1), [0; 4]);
        for (mode, inside, outside) in [
            (MatteMode::Alpha, 255, 0),
            (MatteMode::AlphaInverted, 0, 255),
            (MatteMode::Luma, 255, 0),
            (MatteMode::LumaInverted, 0, 255),
        ] {
            let matte = Matte {
                mode,
                items: vec![fill(left.clone(), [1.0, 1.0, 1.0, 1.0], size)],
            };
            let drawn = rasterize(&group(Vec::new(), Some(matte)));
            assert_eq!(pixel(&drawn, size, 1, 1)[3], inside, "{mode:?}");
            assert_eq!(pixel(&drawn, size, 6, 1)[3], outside, "{mode:?}");
        }
    }
}
