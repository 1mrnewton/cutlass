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
//!    with the borrowed pixels as its surroundings, grown first by
//!    [`FILL_GROW`] so no rim of the object is left for it to continue. Where it
//!    invented the same pixel on the frame before and the camera held
//!    still, the two are averaged, so the invented part flickers less.
//!
//! The lining up is one plane for the whole background, so what stands
//! far in front of it (a planter by a far wall) can sit a little off; the
//! ring check turns such a frame away.
//!
//! A photo is one frame with no other to borrow from: LaMa fills it, and
//! its fill is one PNG where the video would be, like its matte.
//!
//! The filled video has a picture for each of the file's own frames at its
//! time, like a matte, so it fits the clip at any speed and trim, at the
//! frame's own size cut to even sides. The job needs no session and writes
//! no draft, so a shell runs it off the main thread. A stopped or failed
//! job leaves nothing behind.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

use cutlass_effects::grow_hole;
use cutlass_eval::{ReaderFactory, RemoveAsk};
use cutlass_export::{ExportError, PictureMovie, video_bitrate, write_pictures_at};
use cutlass_model::TimeRange;
use cutlass_motion::{Backdrop, Gray, Plane, align, shrink};
use cutlass_store::removed_file;
use image::codecs::png::PngEncoder;
use image::imageops::{self, FilterType};
use image::{ExtendedColorType, GrayImage, ImageEncoder};

use crate::matte_job::{follow_packed, lost, matte_times, open_frames, read_rgb};
use crate::{EnhanceJobError, Follower, Image, Inpainter, Matte, Prompt, Selector, VisionError};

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

/// The follower's level from which it is sure a pixel is the object.
const CORE_LEVEL: u8 = 128;

/// A colour lent within this many 8-bit levels, on average, of the
/// object's own where the follower is sure of it is the object again: a
/// part of it (a hand, say) the lender's follower missed. It is left for
/// the model instead.
const OWN: u16 = 20;

/// Such refused pixels in specks narrower than twice this are lent after
/// all: background that happens to match the object's colour.
const SPECK: usize = 2;

/// How far what is left to invent grows before the fill model sees it, as
/// a share of the short side. What the follower left of the object at its
/// edge (a rim of hair or sleeve, or the object as a frame that also
/// missed it lent it) would otherwise be carried into the hole by the
/// model, which continues what it sees around the hole.
const FILL_GROW: f64 = 0.04;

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

/// A frame with what other frames show of its hole borrowed: what is left
/// for the model to invent, and whether the frame before lined up still.
pub(crate) struct Borrowed {
    rgb: Vec<u8>,
    /// 255 where the model invents: what no frame showed, grown.
    left: Vec<u8>,
    still_before: bool,
}

/// Fill `rgb`'s `hole` (both `width` by `height`, with where the follower
/// is sure of the object) from `near`, each lined
/// up by `warp` (from its offset, and whether to search rather than take
/// the guess; `None` when it cannot be), then with `invent` for what none
/// of them shows. `before` is the frame before as filled, which evens out
/// what is invented on both. The job runs the two halves apart.
#[cfg(test)]
pub(crate) fn fill_frame(
    rgb: &[u8],
    (hole, core): (&[u8], &[bool]),
    size: (usize, usize),
    near: &[Near<'_>],
    warp: &mut dyn FnMut(isize, bool) -> Option<Warp>,
    before: Option<&Filled>,
    invent: &mut Invent<'_>,
) -> Result<Filled, VisionError> {
    let borrowed = borrow_frame(rgb, hole, core, size, near, warp);
    finish_frame(borrowed, size, before, invent)
}

/// The first half of [`fill_frame`]: what other frames show of the hole.
/// It needs no model, so it can run beside the model's work on another
/// frame.
pub(crate) fn borrow_frame(
    rgb: &[u8],
    hole: &[u8],
    core: &[bool],
    (width, height): (usize, usize),
    near: &[Near<'_>],
    warp: &mut dyn FnMut(isize, bool) -> Option<Warp>,
) -> Borrowed {
    let pixels = width * height;
    let mut out = rgb.to_vec();
    let mut left: Vec<u8> = hole
        .iter()
        .map(|v| if *v >= 128 { 255 } else { 0 })
        .collect();
    let Some(bounds) = bounds(&left, width, height) else {
        return Borrowed {
            rgb: out,
            left,
            still_before: false,
        };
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
        // The guess first: only when it does not hold is the move
        // searched for, which takes far longer.
        let Some(guess) = warp(other.offset, false) else {
            continue;
        };
        let warp = if still(rgb, &left, other, &guess, width, bounds) {
            guess
        } else {
            match warp(other.offset, true) {
                Some(found) if still(rgb, &left, other, &found, width, bounds) => found,
                _ => continue,
            }
        };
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
    let agreed: Vec<Option<[u8; 3]>> = seen.iter().map(|seen| agreed(seen)).collect();
    // Where the lenders agree on the object's own colour, in more than
    // specks.
    let mut own = vec![0_u8; pixels];
    for (at, colour) in spots.iter().zip(&agreed) {
        if let Some(colour) = colour
            && core.get(*at) == Some(&true)
            && (0..3)
                .map(|c| u16::from(colour[c].abs_diff(rgb[at * 3 + c])))
                .sum::<u16>()
                <= OWN * 3
        {
            own[*at] = 255;
        }
    }
    shrink_hole(&mut own, width, height, SPECK);
    grow_hole(&mut own, width, height, SPECK);
    for (at, colour) in spots.iter().zip(agreed) {
        if let Some(colour) = colour
            && own[*at] == 0
        {
            out[at * 3..at * 3 + 3].copy_from_slice(&colour);
            left[*at] = 0;
        }
    }
    if left.contains(&255) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let r = (FILL_GROW * width.min(height) as f64).round() as usize;
        grow_hole(&mut left, width, height, r);
    }
    Borrowed {
        rgb: out,
        left,
        still_before,
    }
}

/// The second half of [`fill_frame`]: the model invents what was left,
/// evened with `before` where that lined up still.
pub(crate) fn finish_frame(
    borrowed: Borrowed,
    (width, height): (usize, usize),
    before: Option<&Filled>,
    invent: &mut Invent<'_>,
) -> Result<Filled, VisionError> {
    let Borrowed {
        rgb: mut out,
        left,
        still_before,
    } = borrowed;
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
        out = made;
        if let Some(before) = before.filter(|_| still_before) {
            for (at, made) in invented.iter().enumerate() {
                if *made && before.invented.get(at) == Some(&true) {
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

/// `hole` with every pixel within `r` of its outside taken out of it.
fn shrink_hole(hole: &mut [u8], width: usize, height: usize, r: usize) {
    for value in hole.iter_mut() {
        *value = 255 - *value;
    }
    grow_hole(hole, width, height, r);
    for value in hole.iter_mut() {
        *value = 255 - *value;
    }
}

/// A frame's hole, where it may not lend, and where the follower is sure.
type Holes = (Vec<u8>, Vec<u8>, Vec<bool>);

/// A frame read for filling.
struct Held {
    at: usize,
    rgb: Vec<u8>,
    hole: Vec<u8>,
    /// Where it may not lend: its hole and a margin past it.
    lend: Vec<u8>,
    /// Where the follower is sure of the object.
    core: Vec<bool>,
    backdrop: Backdrop,
    /// How its background lies against the first frame's, from the moves
    /// between neighbouring frames: a guess for lining it up with another.
    world: Plane,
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
    if ask.still {
        return fill_still(
            &mut frames,
            &stretch,
            follower,
            invent,
            ask,
            project,
            progress,
        );
    }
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
    let (w, h) = (width as usize, height as usize);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let margin = (LEND_MARGIN * f64::from(width.min(height))).round() as usize;
    // Each frame's hole, and where it may not lend.
    let hole_of = |k: usize| -> Result<Holes, EnhanceJobError> {
        let (packed, fw, fh) = followed.get(k).ok_or_else(|| lost(k))?;
        if (*fw, *fh) != (width, height) {
            return Err(lost(k));
        }
        let soft = packed.unpack();
        let core: Vec<bool> = soft.iter().map(|v| *v >= CORE_LEVEL).collect();
        let mut hole: Vec<u8> = soft
            .iter()
            .map(|v| if *v >= HOLE_LEVEL { 255 } else { 0 })
            .collect();
        grow_hole(&mut hole, w, h, grow);
        let mut lend = hole.clone();
        grow_hole(&mut lend, w, h, margin);
        Ok((hole, lend, core))
    };

    let (out_w, out_h) = (width & !1, height & !1);

    let reach = reach_for(w, h);
    let lends: Vec<usize> = (1..=NEAR).chain(FAR).filter(|d| *d <= reach).collect();
    let factor = shrink(width, height);

    // The frames from `reach` before the one filled to `reach` after.
    let mut window: VecDeque<Held> = VecDeque::new();
    // Each pair's searched move, from the earlier frame into the later:
    // the later frame asks for it the other way round.
    let mut searched: HashMap<(usize, usize), Option<Plane>> = HashMap::new();
    let mut next = 0_usize;
    let mut before: Option<Filled> = None;
    // The next frame borrowed while the model filled this one.
    let mut pending: Option<(usize, Borrowed)> = None;
    let mut failed = None;
    let mut make = |k: usize| -> Result<Vec<u8>, EnhanceJobError> {
        while window.front().is_some_and(|held| held.at + reach < k) {
            window.pop_front();
        }
        if let Some(first) = window.front().map(|held| held.at) {
            searched.retain(|(a, _), _| *a >= first);
        }
        // A frame further than the one filled: the next is borrowed now.
        while next < count && next <= k + 1 + reach {
            let (rgb, fw, fh) = read_rgb(&mut frames, next)?;
            if (fw, fh) != (width, height) {
                return Err(lost(next));
            }
            let (hole, lend, core) = hole_of(next)?;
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
                core,
                backdrop,
                world,
            });
            next += 1;
        }
        let size = (w, h);
        let here = match pending.take() {
            Some((at, borrowed)) if at == k => borrowed,
            _ => {
                borrow_at(k, &window, &mut searched, &lends, factor, size).ok_or_else(|| lost(k))?
            }
        };
        // The model's work is mostly the GPU's; the next frame's borrowing
        // is the CPU's, so it runs beside it.
        let (filled, ahead) = std::thread::scope(|scope| {
            let worker = (k + 1 < count).then(|| {
                let (window, searched, lends) = (&window, &mut searched, &lends);
                scope.spawn(move || borrow_at(k + 1, window, searched, lends, factor, size))
            });
            let filled = finish_frame(here, size, before.as_ref(), invent);
            let ahead = worker.map(|worker| match worker.join() {
                Ok(borrowed) => borrowed,
                Err(panic) => std::panic::resume_unwind(panic),
            });
            (filled, ahead)
        });
        let filled = filled.map_err(EnhanceJobError::Vision)?;
        pending = ahead.flatten().map(|borrowed| (k + 1, borrowed));
        let rgba = even_rgba(&filled.rgb, (w, h), (out_w as usize, out_h as usize));
        before = Some(filled);
        Ok(rgba)
    };
    let (start, times) = matte_times(&stretch, &ask.range)?;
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

/// A photo's one frame filled: the follower finds the pick on a copy at
/// most [`STILL_FOLLOW_SIDE`] long (it reads frames smaller still), its
/// answer is stretched back, grown as a movie frame's is, and all of it
/// invented, since no other frame lends. Only the photo, its hole and the
/// fill are held at full size, so a phone's full-size photo fits in its
/// memory.
fn fill_still(
    frames: &mut cutlass_eval::EnhanceFrames,
    stretch: &crate::matte_job::Stretch,
    follower: &mut dyn Follower,
    invent: &mut Invent<'_>,
    ask: &RemoveAsk,
    project: &Path,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    let (rgb, soft, size) = follow_still(frames, stretch, follower, ask)?;
    finish_still(rgb, soft, size, invent, ask, project, progress)
}

/// AI remove on a photo with each model in memory only while it works:
/// `follower` loads, finds the pick and goes, then `fill` loads and fills,
/// so a phone never holds both with a full-size photo. `loaded` hears
/// when the follower is in.
///
/// # Errors
///
/// As [`remove_clip`]'s, and why a model did not load.
pub fn remove_photo(
    readers: &ReaderFactory,
    follower: &mut dyn FnMut() -> Result<Box<dyn Follower + Send>, VisionError>,
    fill: &mut dyn FnMut() -> Result<Inpainter, VisionError>,
    ask: &RemoveAsk,
    project: &Path,
    loaded: &mut dyn FnMut(),
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    if !ask.still {
        return Err(EnhanceJobError::Clip(cutlass_eval::EnhanceError::Clip {
            reason: "the clip is not a photo".into(),
        }));
    }
    let (mut frames, stretch) = open_frames(readers, &ask.hole())?;
    let mut model = follower().map_err(EnhanceJobError::Vision)?;
    loaded();
    let (rgb, soft, size) = follow_still(&mut frames, &stretch, model.as_mut(), ask)?;
    drop(model);
    drop(frames);
    crate::device::release_gpu_memory();
    let fill = fill().map_err(EnhanceJobError::Vision)?;
    finish_still(
        rgb,
        soft,
        size,
        &mut |image, hole| fill.fill(image, hole),
        ask,
        project,
        progress,
    )
}

/// A photo's picture, the follower's answer at its size, and that size.
type Followed = (Vec<u8>, Vec<u8>, (usize, usize));

/// The photo's picture and the follower's answer at its size: on a copy
/// at most [`STILL_FOLLOW_SIDE`] long, stretched back.
fn follow_still(
    frames: &mut cutlass_eval::EnhanceFrames,
    stretch: &crate::matte_job::Stretch,
    follower: &mut dyn Follower,
    ask: &RemoveAsk,
) -> Result<Followed, EnhanceJobError> {
    let (rgb, width, height) = read_rgb(frames, 0)?;
    if width < 2 || height < 2 {
        return Err(EnhanceJobError::Clip(cutlass_eval::EnhanceError::Frame {
            reason: format!("a {width}x{height} frame is too small"),
        }));
    }
    let size = (width as usize, height as usize);
    let picks = crate::matte_job::picked_frames(&ask.removal.picks, &stretch.times);
    let Some((_, prompt)) = picks.last() else {
        return Err(EnhanceJobError::Clip(cutlass_eval::EnhanceError::Clip {
            reason: "AI remove has nothing picked yet".into(),
        }));
    };
    follower.reset();
    let longer = width.max(height);
    if longer <= STILL_FOLLOW_SIDE {
        let image = Image {
            width,
            height,
            rgb: &rgb,
        };
        let alpha = crate::matte_job::prompted_step(follower, &image, Some(prompt), 0)?.alpha;
        crate::device::release_gpu_memory();
        return Ok((rgb, alpha, size));
    }
    let scale = f64::from(STILL_FOLLOW_SIDE) / f64::from(longer);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let side = |v: u32| ((f64::from(v) * scale).round() as u32).max(2);
    let (sw, sh) = (side(width), side(height));
    let photo = image::RgbImage::from_raw(width, height, rgb).ok_or_else(|| lost(0))?;
    let small = imageops::resize(&photo, sw, sh, FilterType::Triangle);
    let image = Image {
        width: sw,
        height: sh,
        rgb: small.as_raw(),
    };
    let matte = crate::matte_job::prompted_step(follower, &image, Some(prompt), 0)?;
    drop(small);
    // The follower is done with the photo: the GPU buffers it kept go
    // before the fill makes its own, a phone's memory being shared.
    crate::device::release_gpu_memory();
    let found = GrayImage::from_raw(sw, sh, matte.alpha).ok_or_else(|| lost(0))?;
    let soft = imageops::resize(&found, width, height, FilterType::Triangle).into_raw();
    Ok((photo.into_raw(), soft, size))
}

/// A photo's one frame picked with a selection model such as MobileSAM,
/// as a run of one frame for [`remove_photo`]: its hole is then what the
/// user saw selected while picking, where the follower, given the same
/// tap, can find another part (a face where the selection was the whole
/// person).
pub struct Selected<S: Selector>(pub S);

impl<S: Selector> Follower for Selected<S> {
    fn id(&self) -> &str {
        "selected"
    }

    fn reset(&mut self) {}

    fn step(&mut self, image: &Image<'_>, prompt: Option<&Prompt>) -> Result<Matte, VisionError> {
        let Some(prompt) = prompt.filter(|prompt| !prompt.clicks.is_empty()) else {
            return Err(VisionError::Clicks {
                reason: "a photo's pick needs a tap to select from",
            });
        };
        self.0.encode(image)?;
        let mask = self.0.select(&prompt.clicks)?;
        Matte::new(mask.width, mask.height, mask.alpha).ok_or(VisionError::Clicks {
            reason: "the selection is not the photo's size",
        })
    }
}

/// [`fill_still`] once the follower answered: `soft`, at the photo's
/// size, grown and invented in `rgb`, then kept.
fn finish_still(
    rgb: Vec<u8>,
    soft: Vec<u8>,
    (w, h): (usize, usize),
    invent: &mut Invent<'_>,
    ask: &RemoveAsk,
    project: &Path,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    if !progress(0.5) {
        return Err(EnhanceJobError::Stopped);
    }
    #[allow(clippy::cast_possible_truncation)]
    let grow = ask.removal.grow_pixels(w as u32, h as u32);
    // Only the user's grow widens a photo's hole, not a video's
    // [`FILL_GROW`] as well: that guards what other frames lend, which a
    // photo has none of, and on a 24 megapixel photo it was 160 pixels
    // more of hole, filled from a crop scaled down three times, a grey
    // haze over what was not picked.
    let mut left: Vec<u8> = soft
        .iter()
        .map(|v| if *v >= HOLE_LEVEL { 255 } else { 0 })
        .collect();
    drop(soft);
    grow_hole(&mut left, w, h, grow);
    let borrowed = Borrowed {
        rgb,
        left,
        still_before: false,
    };
    let filled = finish_frame(borrowed, (w, h), None, invent).map_err(EnhanceJobError::Vision)?;
    if !progress(0.9) {
        return Err(EnhanceJobError::Stopped);
    }
    #[allow(clippy::cast_possible_truncation)]
    let file = write_still(ask, project, &filled.rgb, (w as u32, h as u32))?;
    progress(1.0);
    Ok(file)
}

/// The longest side a photo is followed at: the follower reads a frame
/// at 1024 a side, so a phone's 24 megapixel photo is cut down first
/// rather than held at full size on the GPU.
const STILL_FOLLOW_SIDE: u32 = 2048;

/// A photo's filled picture, `rgb` at `size`, as a PNG where `ask`'s
/// filled video would be. It is written beside and then moved in, so a
/// half-written one is never found.
fn write_still(
    ask: &RemoveAsk,
    project: &Path,
    rgb: &[u8],
    size: (u32, u32),
) -> Result<PathBuf, EnhanceJobError> {
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes)
        .write_image(rgb, size.0, size.1, ExtendedColorType::Rgb8)
        .map_err(|error| EnhanceJobError::Store(error.to_string()))?;
    let file = removed_file(project, &ask.key(), &ask.range)
        .map_err(|error| EnhanceJobError::Store(error.to_string()))?;
    let part = file.with_extension("part");
    let stored =
        |error: std::io::Error| EnhanceJobError::Store(format!("{}: {error}", file.display()));
    cutlass_files::write_fresh(&part, &bytes).map_err(stored)?;
    std::fs::rename(&part, &file).map_err(|error| {
        let _ = std::fs::remove_file(&part);
        stored(error)
    })?;
    Ok(file)
}

/// Frame `k` of `window` with what the frames near it (`lends` away) show
/// of its hole borrowed, each lined up from its guessed move or, when that
/// does not hold, a searched one kept in `searched`. `None` when `k` is not
/// in the window.
fn borrow_at(
    k: usize,
    window: &VecDeque<Held>,
    searched: &mut HashMap<(usize, usize), Option<Plane>>,
    lends: &[usize],
    factor: u32,
    size: (usize, usize),
) -> Option<Borrowed> {
    let here = window.iter().find(|held| held.at == k)?;
    let near: Vec<Near<'_>> = window
        .iter()
        .filter(|held| lends.contains(&held.at.abs_diff(k)))
        .map(|held| Near {
            offset: held.at as isize - k as isize,
            rgb: &held.rgb,
            hole: &held.lend,
        })
        .collect();
    let mut warp = |offset: isize, search: bool| -> Option<Warp> {
        let other = window
            .iter()
            .find(|held| held.at as isize == k as isize + offset)?;
        let guess = here.world.then(&other.world.inverse()?);
        let plane = if search {
            let (early, late) = if offset > 0 {
                (here, other)
            } else {
                (other, here)
            };
            let forward = *searched.entry((early.at, late.at)).or_insert_with(|| {
                let guess = early.world.then(&late.world.inverse()?);
                align(&early.backdrop, &late.backdrop, &guess)
            });
            let found = if offset > 0 {
                forward
            } else {
                forward.and_then(|plane| plane.inverse())
            };
            found.unwrap_or(guess)
        } else {
            guess
        };
        Some(Warp {
            plane,
            shrink: f64::from(factor),
        })
    };
    Some(borrow_frame(
        &here.rgb, &here.hole, &here.core, size, &near, &mut warp,
    ))
}

/// How far from the frame filled a frame may lend, as far as
/// [`WINDOW_BYTES`] holds the frames between, each `w` by `h`: its pixels,
/// hole and margin, and its grey copy's pyramid.
fn reach_for(w: usize, h: usize) -> usize {
    let factor = shrink(w as u32, h as u32) as usize;
    let each = w * h * 6 + (w / factor) * (h / factor) * 17;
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
