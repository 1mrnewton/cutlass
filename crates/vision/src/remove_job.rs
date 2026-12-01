//! The AI remove job: follow what the user picked through a clip's
//! stretch, as Custom removal does, to find the hole on every frame; grow
//! it; fill it; and write the filled frames into the project, where eval
//! draws the clip from them.
//!
//! Each frame is filled in two steps:
//!
//! 1. **Borrow.** In video the background behind a moving object usually
//!    shows in another frame. The nearest frames are tried in turn, one
//!    before, one after, two before and so on: every frame up to [`NEAR`]
//!    away, then farther ones ([`FAR`]) as far as memory allows. The two
//!    frames' backgrounds are lined up first (`cutlass_motion::align`, a
//!    homography the background agrees on, searched from the moves between
//!    neighbouring frames), so a camera that pans or shakes still lends. A
//!    frame votes only when, lined up, half the ring of pixels around the
//!    hole that neither frame hides matches within [`STILL`]. Each voting
//!    frame that shows a pixel of the hole, past a margin around its own
//!    hole, gives its colour there, and the pixel is borrowed when most
//!    agree ([`AGREE`]): someone who walks through in a few frames, and
//!    was not picked, is outvoted.
//! 2. **Invent.** What no frame shows goes to the fill model, LaMa,
//!    with the borrowed pixels as its surroundings. Its fine detail is
//!    kept, but the broad tone across the hole is spread in from what is
//!    known around it, so a big hole does not drift off the wall. Where it
//!    invented the same pixel on the frame before and the camera held
//!    still, the two are averaged, so the invented part flickers less.
//!
//! The lining up is one plane for the whole background, so what stands
//! far in front of it (a planter by a far wall) can sit a little off; the
//! ring check turns such a frame away.
//!
//! The filled video has a picture for each of the file's own frames at its
//! time, like a matte, so it fits the clip at any speed and trim, at the
//! frame's own size cut to even sides. The job needs no session and writes
//! no draft, so a shell runs it off the main thread. A stopped or failed
//! job leaves nothing behind.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use cutlass_effects::grow_hole;
use cutlass_eval::{ReaderFactory, RemoveAsk};
use cutlass_export::{ExportError, PictureMovie, video_bitrate, write_pictures_at};
use cutlass_model::TimeRange;
use cutlass_motion::{Backdrop, Gray, Plane, align, shrink};
use cutlass_store::removed_file;

use crate::matte_job::{follow_packed, lost, matte_times, open_frames, read_rgb};
use crate::{EnhanceJobError, Follower, Image, Inpainter, VisionError};

/// Every frame this many away or nearer may lend its pixels.
const NEAR: usize = 8;

/// Farther frames that may lend too, as long as [`WINDOW_BYTES`] holds
/// them: an object that stands still for a while hides the same
/// background in every frame near it.
const FAR: [usize; 9] = [12, 16, 24, 32, 48, 64, 96, 128, 192];

/// The most memory the frames held for lending may take.
const WINDOW_BYTES: usize = 1 << 30;

/// A frame lines up as still when no corner of the hole's box moves this
/// many pixels.
const STEADY: f64 = 0.5;

/// The most the ring around the hole may differ between two frames lined
/// up, in 8-bit levels for half its pixels, for them to show the same
/// background.
const STILL: f64 = 6.0;

/// The most frames that vote on a pixel's colour.
const VOTERS: usize = 24;

/// Frames agree on a pixel within this many 8-bit levels, on average.
const AGREE: u16 = 12;

/// The ring around the hole the still check reads, in pixels past the
/// hole's box.
const RING: usize = 24;

/// The fewest pixels of ring the still check needs to judge.
const RING_PIXELS: usize = 64;

/// The follower's level from which a pixel is part of the object: low, so
/// its soft edge, motion blur and stray hair go with it.
const HOLE_LEVEL: u8 = 24;

/// How far past its own hole a frame keeps from lending, as a share of the
/// short side: what the follower missed of a fast arm or hair there would
/// otherwise be copied in.
const LEND_MARGIN: f64 = 0.015;

/// The size, as a share of the short side, below which the fill model's
/// detail is kept; the broad tone above it comes from around the hole.
const DETAIL: f64 = 0.025;

/// The most the invented detail may stray from the broad tone, in spreads
/// of the real detail around the hole.
const BOLDEST: f32 = 3.0;

/// A way of inventing what no frame shows: the frame and its hole in, the
/// frame filled out.
pub(crate) type Invent<'a> = dyn FnMut(&Image<'_>, &[u8]) -> Result<Vec<u8>, VisionError> + 'a;

/// What filling one frame needs of a frame near it.
pub(crate) struct Near<'a> {
    /// How far it is from the frame filled, in frames: -1 the one before.
    pub offset: isize,
    pub rgb: &'a [u8],
    /// Where it may not lend: its hole and a margin past it, 128 or more.
    pub hole: &'a [u8],
}

/// Where a pixel of the frame filled is in a frame near it: the two
/// backgrounds lined up, in grey-copy pixels `shrink` frame pixels a side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Warp {
    pub plane: Plane,
    pub shrink: f64,
}

impl Warp {
    /// The same place.
    #[cfg(test)]
    pub const SAME: Self = Self {
        plane: Plane::SAME,
        shrink: 1.0,
    };

    /// Where frame pixel `(x, y)` is in the other frame.
    fn map(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if self.plane == Plane::SAME {
            return Some((x, y));
        }
        // A grey pixel's middle is the middle of the frame pixels it takes.
        let half = (self.shrink - 1.0) / 2.0;
        let q = self
            .plane
            .apply(((x - half) / self.shrink, (y - half) / self.shrink))?;
        Some((q.0 * self.shrink + half, q.1 * self.shrink + half))
    }

    /// Whether no corner of `bounds` moves [`STEADY`] or more.
    fn steady(&self, (x0, y0, x1, y1): (usize, usize, usize, usize)) -> bool {
        [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
            .iter()
            .all(|&(x, y)| {
                let (x, y) = (x as f64, y as f64);
                self.map(x, y)
                    .is_some_and(|q| (q.0 - x).abs() < STEADY && (q.1 - y).abs() < STEADY)
            })
    }
}

/// One frame filled, and which of its pixels the model made up.
pub(crate) struct Filled {
    pub rgb: Vec<u8>,
    pub invented: Vec<bool>,
}

/// Fill `rgb`'s `hole` (both `width` by `height`) from `near`, each lined
/// up by `warp` (from its offset; `None` when it cannot be), then with
/// `invent` for what none of them shows. `before` is the frame before as
/// filled, which evens out what is invented on both.
pub(crate) fn fill_frame(
    rgb: &[u8],
    hole: &[u8],
    (width, height): (usize, usize),
    near: &[Near<'_>],
    warp: &mut dyn FnMut(isize) -> Option<Warp>,
    before: Option<&Filled>,
    invent: &mut Invent<'_>,
) -> Result<Filled, VisionError> {
    let pixels = width * height;
    let mut out = rgb.to_vec();
    let mut left: Vec<u8> = hole
        .iter()
        .map(|v| if *v >= 128 { 255 } else { 0 })
        .collect();
    let Some(bounds) = bounds(&left, width, height) else {
        return Ok(Filled {
            rgb: out,
            invented: vec![false; pixels],
        });
    };
    let mut still_before = false;
    let mut order: Vec<&Near<'_>> = near.iter().filter(|n| n.offset != 0).collect();
    order.sort_by_key(|n| (n.offset.unsigned_abs(), n.offset > 0));
    // Each hole pixel's colour in every frame that lines up and shows it.
    let spots: Vec<usize> = (0..pixels).filter(|at| left[*at] == 255).collect();
    let mut seen: Vec<Vec<[u8; 3]>> = vec![Vec::new(); spots.len()];
    let mut voters = 0;
    for other in order {
        if voters == VOTERS {
            break;
        }
        if other.rgb.len() != rgb.len() || other.hole.len() != hole.len() {
            continue;
        }
        let Some(warp) = warp(other.offset) else {
            continue;
        };
        if !still(rgb, &left, other, &warp, width, bounds) {
            continue;
        }
        if other.offset == -1 {
            still_before = warp.steady(bounds);
        }
        voters += 1;
        for (spot, at) in spots.iter().enumerate() {
            if let Some(lent) = lent(other, &warp, width, height, *at) {
                seen[spot].push(lent);
            }
        }
    }
    for (spot, at) in spots.iter().enumerate() {
        if let Some(agreed) = agreed(&seen[spot]) {
            out[at * 3..at * 3 + 3].copy_from_slice(&agreed);
            left[*at] = 0;
        }
    }
    let invented: Vec<bool> = left.iter().map(|v| *v == 255).collect();
    if invented.iter().any(|v| *v) {
        let image = Image {
            width: width as u32,
            height: height as u32,
            rgb: &out,
        };
        let made = invent(&image, &left)?;
        if made.len() != out.len() {
            return Err(VisionError::Model {
                message: format!("a fill of {} bytes for {width}x{height}", made.len()),
            });
        }
        out = settled(&out, made, &invented, (width, height));
        if let Some(before) = before.filter(|_| still_before) {
            for at in 0..pixels {
                if invented[at] && before.invented.get(at) == Some(&true) {
                    for c in 0..3 {
                        let (a, b) = (out[at * 3 + c], before.rgb[at * 3 + c]);
                        out[at * 3 + c] = ((u16::from(a) + u16::from(b)).div_ceil(2)) as u8;
                    }
                }
            }
        }
    }
    Ok(Filled { rgb: out, invented })
}

/// `made`, with what it invented (`invented`) settled into what was known
/// around it in `known`: the model keeps its detail, finer than
/// [`DETAIL`] of the short side, but the broad tone across the hole comes
/// from the known pixels around it, spread smoothly over the hole, and the
/// detail is no bolder than the real detail around the hole. The model's
/// fill of a big hole drifts a shade off the wall, brighter in the middle,
/// and can grow a stripe from a speck: the object's shape would show.
fn settled(
    known: &[u8],
    mut made: Vec<u8>,
    invented: &[bool],
    (width, height): (usize, usize),
) -> Vec<u8> {
    let Some((x0, y0, x1, y1)) = bounds_of(invented, width, height) else {
        return made;
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let r = ((DETAIL * width.min(height) as f64).round() as usize).max(1);
    // Work in the hole's box and a border of known pixels around it.
    let pad = 2 * r;
    let (bx0, by0) = (x0.saturating_sub(pad), y0.saturating_sub(pad));
    let (bx1, by1) = ((x1 + pad).min(width), (y1 + pad).min(height));
    let (bw, bh) = (bx1 - bx0, by1 - by0);
    let mut known_box = vec![0.0_f32; bw * bh * 3];
    let mut made_box = vec![0.0_f32; bw * bh * 3];
    let mut hole_box = vec![false; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            let (at, here) = ((by0 + y) * width + bx0 + x, y * bw + x);
            hole_box[here] = invented[at];
            for c in 0..3 {
                known_box[here * 3 + c] = f32::from(known[at * 3 + c]);
                made_box[here * 3 + c] = f32::from(made[at * 3 + c]);
            }
        }
    }
    let broad = push_pull(&known_box, &hole_box, bw, bh);
    let fine = masked_blur(&made_box, &hole_box, bw, bh, r);
    // How bold the detail around the hole is, and the fill's: the fill's
    // is brought down to it, so a flat wall is not given a stripe the
    // model grew from a speck.
    let around: Vec<bool> = hole_box.iter().map(|v| !v).collect();
    let around_fine = masked_blur(&known_box, &around, bw, bh, r);
    let spread = |values: &[f32], blurred: &[f32], set: &[bool]| -> [f32; 3] {
        let mut sum = [0.0_f64; 3];
        let mut count = 0_usize;
        for (at, on) in set.iter().enumerate() {
            if *on {
                for c in 0..3 {
                    let d = f64::from(values[at * 3 + c] - blurred[at * 3 + c]);
                    sum[c] += d * d;
                }
                count += 1;
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        std::array::from_fn(|c| (sum[c] / count.max(1) as f64).sqrt() as f32)
    };
    let real = spread(&known_box, &around_fine, &around);
    let invented_spread = spread(&made_box, &fine, &hole_box);
    let scale: [f32; 3] = std::array::from_fn(|c| {
        if invented_spread[c] > real[c] {
            real[c] / invented_spread[c]
        } else {
            1.0
        }
    });
    let limit: [f32; 3] = std::array::from_fn(|c| (BOLDEST * real[c]).max(2.0));
    for y in 0..bh {
        for x in 0..bw {
            let here = y * bw + x;
            if !hole_box[here] {
                continue;
            }
            let at = (by0 + y) * width + bx0 + x;
            for c in 0..3 {
                let detail = (made_box[here * 3 + c] - fine[here * 3 + c]) * scale[c];
                let v = broad[here * 3 + c] + detail.clamp(-limit[c], limit[c]);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let v = v.round().clamp(0.0, 255.0) as u8;
                made[at * 3 + c] = v;
            }
        }
    }
    made
}

/// The box around the `true` pixels: left, top, right and bottom, past the
/// end.
fn bounds_of(set: &[bool], width: usize, height: usize) -> Option<(usize, usize, usize, usize)> {
    let marked: Vec<u8> = set.iter().map(|v| if *v { 255 } else { 0 }).collect();
    bounds(&marked, width, height)
}

/// One level of [`push_pull`]: three floats a pixel, how much of each is
/// known, and its size.
type Level = (Vec<f32>, Vec<f32>, usize, usize);

/// A frame read for filling.
struct Held {
    at: usize,
    rgb: Vec<u8>,
    hole: Vec<u8>,
    /// Where it may not lend: its hole and a margin past it.
    lend: Vec<u8>,
    backdrop: Backdrop,
    /// How its background lies against the first frame's, from the moves
    /// between neighbouring frames: a guess for lining it up with another.
    world: Plane,
}

/// `rgb` (three floats a pixel, `w` by `h`) with each `hole` pixel filled
/// smoothly from the others: averaged down by halves until every pixel has
/// a value, then brought back up, each level filling its holes from the
/// coarser one between its pixels.
fn push_pull(rgb: &[f32], hole: &[bool], w: usize, h: usize) -> Vec<f32> {
    let weight: Vec<f32> = hole.iter().map(|v| if *v { 0.0 } else { 1.0 }).collect();
    let mut levels: Vec<Level> = vec![(rgb.to_vec(), weight, w, h)];
    while let Some((values, weights, w, h)) = levels.last() {
        if (*w <= 1 && *h <= 1) || weights.iter().all(|v| *v > 0.0) {
            break;
        }
        let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
        let mut sums = vec![0.0_f32; nw * nh * 3];
        let mut total = vec![0.0_f32; nw * nh];
        for y in 0..*h {
            for x in 0..*w {
                let (at, to) = (y * w + x, (y / 2) * nw + x / 2);
                let k = weights[at];
                total[to] += k;
                for c in 0..3 {
                    sums[to * 3 + c] += values[at * 3 + c] * k;
                }
            }
        }
        for (to, sum) in total.iter_mut().enumerate() {
            if *sum > 0.0 {
                for c in 0..3 {
                    sums[to * 3 + c] /= *sum;
                }
                *sum = sum.min(1.0);
            }
        }
        levels.push((sums, total, nw, nh));
    }
    // Back up: a pixel keeps its own value as far as it has weight, and
    // takes the coarser level's, read between its four nearest, for the
    // rest.
    while levels.len() > 1 {
        let Some((coarse, _, cw, ch)) = levels.pop() else {
            break;
        };
        let Some((values, weights, w, h)) = levels.last_mut() else {
            break;
        };
        for y in 0..*h {
            for x in 0..*w {
                let at = y * *w + x;
                let k = weights[at];
                if k >= 1.0 {
                    continue;
                }
                let fx = ((x as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (cw - 1) as f32);
                let fy = ((y as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (ch - 1) as f32);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let (ax, ay) = (fx as usize, fy as usize);
                let (bx, by) = ((ax + 1).min(cw - 1), (ay + 1).min(ch - 1));
                let (tx, ty) = (fx - ax as f32, fy - ay as f32);
                for c in 0..3 {
                    let v = |x: usize, y: usize| coarse[(y * cw + x) * 3 + c];
                    let top = v(ax, ay) * (1.0 - tx) + v(bx, ay) * tx;
                    let bottom = v(ax, by) * (1.0 - tx) + v(bx, by) * tx;
                    let from = top * (1.0 - ty) + bottom * ty;
                    values[at * 3 + c] = values[at * 3 + c] * k + from * (1.0 - k);
                }
                weights[at] = 1.0;
            }
        }
    }
    levels
        .pop()
        .map(|(values, _, _, _)| values)
        .unwrap_or_default()
}

/// `rgb` blurred over the `hole` pixels only (three box blurs of radius
/// `r`, near a Gaussian), each pixel the average of the hole pixels near
/// it; other pixels are left as they are.
fn masked_blur(rgb: &[f32], hole: &[bool], w: usize, h: usize, r: usize) -> Vec<f32> {
    let (pixels, _) = rgb.as_chunks::<3>();
    let mut sums: Vec<f32> = pixels
        .iter()
        .zip(hole)
        .flat_map(|(px, on)| {
            let k = if *on { 1.0 } else { 0.0 };
            [px[0] * k, px[1] * k, px[2] * k, k]
        })
        .collect();
    for _ in 0..3 {
        box_pass(&mut sums, w, h, r, true);
        box_pass(&mut sums, w, h, r, false);
    }
    let mut out = rgb.to_vec();
    for (at, on) in hole.iter().enumerate() {
        let k = sums[at * 4 + 3];
        if *on && k > 0.0 {
            for c in 0..3 {
                out[at * 3 + c] = sums[at * 4 + c] / k;
            }
        }
    }
    out
}

/// One running box sum of radius `r` over four floats a pixel, along rows
/// or along columns.
fn box_pass(data: &mut [f32], w: usize, h: usize, r: usize, rows: bool) {
    let (lines, length) = if rows { (h, w) } else { (w, h) };
    let index = |line: usize, i: usize| if rows { line * w + i } else { i * w + line };
    let mut line_values = vec![0.0_f32; length * 4];
    for line in 0..lines {
        for i in 0..length {
            line_values[i * 4..i * 4 + 4]
                .copy_from_slice(&data[index(line, i) * 4..index(line, i) * 4 + 4]);
        }
        let mut sum = [0.0_f32; 4];
        for i in 0..r.min(length) {
            for c in 0..4 {
                sum[c] += line_values[i * 4 + c];
            }
        }
        for i in 0..length {
            if i + r < length {
                for c in 0..4 {
                    sum[c] += line_values[(i + r) * 4 + c];
                }
            }
            if i > r {
                for c in 0..4 {
                    sum[c] -= line_values[(i - r - 1) * 4 + c];
                }
            }
            data[index(line, i) * 4..index(line, i) * 4 + 4].copy_from_slice(&sum);
        }
    }
}

/// The box around the hole: left, top, right and bottom, past the end.
fn bounds(hole: &[u8], width: usize, height: usize) -> Option<(usize, usize, usize, usize)> {
    let (mut x0, mut y0, mut x1, mut y1) = (width, height, 0, 0);
    for (at, value) in hole.iter().enumerate() {
        if *value == 255 {
            let (x, y) = (at % width, at / width);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    (x1 > 0).then_some((x0, y0, x1, y1))
}

/// Whether `other`, lined up by `warp`, shows the same background as the
/// frame: the ring around the hole that neither hides matches on average.
fn still(
    rgb: &[u8],
    hole: &[u8],
    other: &Near<'_>,
    warp: &Warp,
    width: usize,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
) -> bool {
    let height = hole.len() / width;
    let (rx0, ry0) = (x0.saturating_sub(RING), y0.saturating_sub(RING));
    let (rx1, ry1) = ((x1 + RING).min(width), (y1 + RING).min(height));
    let mut off: Vec<u16> = Vec::new();
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let at = y * width + x;
            if hole[at] == 255 {
                continue;
            }
            let Some(lent) = lent(other, warp, width, height, at) else {
                continue;
            };
            off.push(
                (0..3)
                    .map(|c| u16::from(rgb[at * 3 + c].abs_diff(lent[c])))
                    .sum(),
            );
        }
    }
    if off.len() < RING_PIXELS {
        return false;
    }
    let middle = off.len() / 2;
    let (_, median, _) = off.select_nth_unstable(middle);
    f64::from(*median) / 3.0 <= STILL
}

/// The colour most of `seen` agree on: their median, when more than half
/// lie within [`AGREE`] of it. `None` without such a majority, so what
/// walked through in a few frames is not lent.
fn agreed(seen: &[[u8; 3]]) -> Option<[u8; 3]> {
    if seen.is_empty() {
        return None;
    }
    let median: [u8; 3] = std::array::from_fn(|c| {
        let mut values: Vec<u8> = seen.iter().map(|v| v[c]).collect();
        let middle = values.len() / 2;
        *values.select_nth_unstable(middle).1
    });
    let close: Vec<&[u8; 3]> = seen
        .iter()
        .filter(|v| {
            (0..3)
                .map(|c| u16::from(v[c].abs_diff(median[c])))
                .sum::<u16>()
                <= AGREE * 3
        })
        .collect();
    if close.len() * 2 <= seen.len() {
        return None;
    }
    Some(std::array::from_fn(|c| {
        let sum: usize = close.iter().map(|v| usize::from(v[c])).sum();
        #[allow(clippy::cast_possible_truncation)]
        {
            ((sum + close.len() / 2) / close.len()) as u8
        }
    }))
}

/// The colour `other` shows, lined up by `warp`, at the frame's pixel
/// `at`: `None` off its edge or where it may not lend.
fn lent(other: &Near<'_>, warp: &Warp, width: usize, height: usize, at: usize) -> Option<[u8; 3]> {
    if warp.plane == Plane::SAME {
        return (other.hole[at] < 128).then(|| {
            [
                other.rgb[at * 3],
                other.rgb[at * 3 + 1],
                other.rgb[at * 3 + 2],
            ]
        });
    }
    let (x, y) = warp.map((at % width) as f64, (at / width) as f64)?;
    if !(x >= 0.0 && y >= 0.0 && x <= (width - 1) as f64 && y <= (height - 1) as f64) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (ix, iy) = (x.floor() as usize, y.floor() as usize);
    let (nx, ny) = ((ix + 1).min(width - 1), (iy + 1).min(height - 1));
    let (fx, fy) = (x - ix as f64, y - iy as f64);
    let corners = [
        (iy * width + ix, (1.0 - fx) * (1.0 - fy)),
        (iy * width + nx, fx * (1.0 - fy)),
        (ny * width + ix, (1.0 - fx) * fy),
        (ny * width + nx, fx * fy),
    ];
    if corners.iter().any(|(i, _)| other.hole[*i] >= 128) {
        return None;
    }
    let mut out = [0_u8; 3];
    for (c, value) in out.iter_mut().enumerate() {
        let v: f64 = corners
            .iter()
            .map(|(i, k)| f64::from(other.rgb[i * 3 + c]) * k)
            .sum();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            *value = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    Some(out)
}

/// Make `ask`'s filled video in the project at `project`: `follower` finds
/// the hole from the picks, `inpainter` invents what no frame shows.
/// `progress` hears the share done, and stops the job by answering
/// `false`.
pub fn remove_clip(
    readers: &ReaderFactory,
    encoders: &cutlass_encode::EncodeFactory,
    follower: &mut dyn Follower,
    inpainter: &Inpainter,
    ask: &RemoveAsk,
    project: &Path,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    remove_with(
        readers,
        encoders,
        follower,
        &mut |image, hole| inpainter.fill(image, hole),
        ask,
        project,
        progress,
    )
}

/// [`remove_clip`] with any way of inventing what no frame shows.
pub(crate) fn remove_with(
    readers: &ReaderFactory,
    encoders: &cutlass_encode::EncodeFactory,
    follower: &mut dyn Follower,
    invent: &mut Invent<'_>,
    ask: &RemoveAsk,
    project: &Path,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    let hole_ask = ask.hole();
    let (mut frames, stretch) = open_frames(readers, &hole_ask)?;
    let count = frames.len();
    // Following is the first half of the work, filling the second.
    let followed = follow_packed(
        &mut frames,
        &stretch,
        follower,
        &ask.removal.picks,
        &mut |share| progress(share * 0.5),
    )?;
    let (width, height) = followed
        .first()
        .map(|(_, w, h)| (*w, *h))
        .ok_or_else(|| lost(0))?;
    if width < 2 || height < 2 {
        return Err(EnhanceJobError::Clip(cutlass_eval::EnhanceError::Frame {
            reason: format!("a {width}x{height} frame is too small"),
        }));
    }
    let grow = ask.removal.grow_pixels(width, height);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let margin = (LEND_MARGIN * f64::from(width.min(height))).round() as usize;
    let (w, h) = (width as usize, height as usize);
    // Each frame's hole, and where it may not lend.
    let hole_of = |k: usize| -> Result<(Vec<u8>, Vec<u8>), EnhanceJobError> {
        let (packed, fw, fh) = followed.get(k).ok_or_else(|| lost(k))?;
        if (*fw, *fh) != (width, height) {
            return Err(lost(k));
        }
        let mut hole: Vec<u8> = packed
            .unpack()
            .iter()
            .map(|v| if *v >= HOLE_LEVEL { 255 } else { 0 })
            .collect();
        grow_hole(&mut hole, w, h, grow);
        let mut lend = hole.clone();
        grow_hole(&mut lend, w, h, margin);
        Ok((hole, lend))
    };

    let (start, times) = matte_times(&stretch, &ask.range)?;
    let (out_w, out_h) = (width & !1, height & !1);
    let movie = PictureMovie {
        width: out_w,
        height: out_h,
        // Not read: each picture is at its frame's time.
        frame_rate: cutlass_model::FrameRate {
            numerator: 1,
            denominator: 1,
        },
        bitrate: video_bitrate(out_w.min(out_h)).saturating_mul(2),
        frames: count as u64,
    };
    let reach = times.last().map_or(0, |end| end.0);
    let file = removed_file(project, &ask.key(), &TimeRange::new(start.0, reach))
        .map_err(|error| EnhanceJobError::Store(error.to_string()))?;

    let reach = reach_for(w, h);
    let lends: Vec<usize> = (1..=NEAR).chain(FAR).filter(|d| *d <= reach).collect();
    let factor = shrink(width, height);

    // The frames from `reach` before the one filled to `reach` after.
    let mut window: VecDeque<Held> = VecDeque::new();
    let mut next = 0_usize;
    let mut before: Option<Filled> = None;
    let mut failed = None;
    let mut make = |k: usize| -> Result<Vec<u8>, EnhanceJobError> {
        while window.front().is_some_and(|held| held.at + reach < k) {
            window.pop_front();
        }
        while next < count && next <= k + reach {
            let (rgb, fw, fh) = read_rgb(&mut frames, next)?;
            if (fw, fh) != (width, height) {
                return Err(lost(next));
            }
            let (hole, lend) = hole_of(next)?;
            let gray = Gray::from_rgb(width, height, &rgb).map_err(|error| {
                EnhanceJobError::Clip(cutlass_eval::EnhanceError::Frame {
                    reason: error.to_string(),
                })
            })?;
            let hidden = hidden_of(&lend, (w, h), &gray, factor as usize);
            let backdrop = Backdrop::new(&gray, hidden);
            // Where this frame lies against the one before, carried back
            // to the first; as the one before when they do not line up.
            let world = match window.back() {
                Some(prev) if prev.at + 1 == next => align(&prev.backdrop, &backdrop, &Plane::SAME)
                    .and_then(|step| step.inverse())
                    .map_or(prev.world, |back| back.then(&prev.world)),
                _ => Plane::SAME,
            };
            window.push_back(Held {
                at: next,
                rgb,
                hole,
                lend,
                backdrop,
                world,
            });
            next += 1;
        }
        let here = window
            .iter()
            .find(|held| held.at == k)
            .ok_or_else(|| lost(k))?;
        let near: Vec<Near<'_>> = window
            .iter()
            .filter(|held| lends.contains(&held.at.abs_diff(k)))
            .map(|held| Near {
                offset: held.at as isize - k as isize,
                rgb: &held.rgb,
                hole: &held.lend,
            })
            .collect();
        let mut warp = |offset: isize| -> Option<Warp> {
            let other = window
                .iter()
                .find(|held| held.at as isize == k as isize + offset)?;
            let guess = here.world.then(&other.world.inverse()?);
            let plane = align(&here.backdrop, &other.backdrop, &guess).unwrap_or(guess);
            Some(Warp {
                plane,
                shrink: f64::from(factor),
            })
        };
        let filled = fill_frame(
            &here.rgb,
            &here.hole,
            (w, h),
            &near,
            &mut warp,
            before.as_ref(),
            invent,
        )
        .map_err(EnhanceJobError::Vision)?;
        let rgba = even_rgba(&filled.rgb, (w, h), (out_w as usize, out_h as usize));
        before = Some(filled);
        Ok(rgba)
    };
    let total = count as f32;
    let written = write_pictures_at(
        encoders,
        &movie,
        &times,
        &file,
        &mut |index| {
            let made = usize::try_from(index)
                .map_err(|_| lost(usize::MAX))
                .and_then(&mut make);
            made.map_err(|error| {
                let message = error.to_string();
                failed = Some(error);
                ExportError::Picture(message)
            })
        },
        &mut |done, _| progress(0.5 + 0.5 * done as f32 / total),
    );
    match written {
        Ok(()) => Ok(file),
        Err(ExportError::Cancelled) => {
            let _ = std::fs::remove_file(&file);
            Err(EnhanceJobError::Stopped)
        }
        Err(error) => {
            let _ = std::fs::remove_file(&file);
            Err(failed.unwrap_or(EnhanceJobError::Movie(error)))
        }
    }
}

/// How far from the frame filled a frame may lend, as far as
/// [`WINDOW_BYTES`] holds the frames between, each `w` by `h`: its pixels,
/// hole and margin, and its grey copy's pyramid.
fn reach_for(w: usize, h: usize) -> usize {
    let factor = shrink(w as u32, h as u32) as usize;
    let each = w * h * 5 + (w / factor) * (h / factor) * 17;
    let far = FAR.last().copied().unwrap_or(NEAR);
    (WINDOW_BYTES / each.max(1) / 2).clamp(NEAR, far)
}

/// `lend` (a byte a frame pixel, `w` by `h`) on `gray`'s pixels, each
/// `factor` frame pixels a side: hidden where any frame pixel it takes is.
fn hidden_of(lend: &[u8], (w, _): (usize, usize), gray: &Gray, factor: usize) -> Vec<bool> {
    let (gw, gh) = (gray.width() as usize, gray.height() as usize);
    let mut out = vec![false; gw * gh];
    for gy in 0..gh {
        for gx in 0..gw {
            out[gy * gw + gx] = (gy * factor..(gy + 1) * factor).any(|y| {
                lend[y * w + gx * factor..y * w + (gx + 1) * factor]
                    .iter()
                    .any(|v| *v >= 128)
            });
        }
    }
    out
}

/// `rgb`, `size`, as RGBA cut to `out` (each side at most one less).
fn even_rgba(rgb: &[u8], (w, _): (usize, usize), (ow, oh): (usize, usize)) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(ow * oh * 4);
    for y in 0..oh {
        for x in 0..ow {
            let at = (y * w + x) * 3;
            rgba.extend_from_slice(&[rgb[at], rgb[at + 1], rgb[at + 2], 255]);
        }
    }
    rgba
}

#[cfg(test)]
mod tests;
