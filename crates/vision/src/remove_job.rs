//! The AI remove job: follow what the user picked through a clip's
//! stretch, as Custom removal does, to find the hole on every frame; grow
//! it; fill it; and write the filled frames into the project, where eval
//! draws the clip from them.
//!
//! Each frame is filled in two steps:
//!
//! 1. **Borrow.** In video the background behind a moving object usually
//!    shows in another frame. The nearest frames are tried in turn, one
//!    before, one after, two before and so on up to [`REACH`] away. A frame
//!    lends its pixels only while the camera holds still between the two:
//!    the ring of pixels around the hole that neither frame hides must
//!    match within [`STILL`] on average. Each pixel of the hole that frame
//!    shows is copied as it is.
//! 2. **Invent.** What no frame shows goes to the fill model, MI-GAN,
//!    with the borrowed pixels as its surroundings. Where it invented the
//!    same pixel on the frame before and the camera held still, the two
//!    are averaged, so the invented part flickers less.
//!
//! A moving camera borrows nothing yet: every frame is invented. Optical
//! flow will let it borrow too.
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
use cutlass_store::removed_file;

use crate::matte_job::{follow_packed, lost, matte_times, open_frames, read_rgb};
use crate::{EnhanceJobError, Follower, Image, Inpainter, VisionError};

/// How many frames away a frame may lend its pixels.
const REACH: usize = 8;

/// The most the ring around the hole may differ between two frames, on
/// average in 8-bit levels, for the camera to count as still.
const STILL: f64 = 6.0;

/// The ring around the hole the still check reads, in pixels past the
/// hole's box.
const RING: usize = 24;

/// The fewest pixels of ring the still check needs to judge.
const RING_PIXELS: usize = 64;

/// A way of inventing what no frame shows: the frame and its hole in, the
/// frame filled out.
pub(crate) type Invent<'a> = dyn FnMut(&Image<'_>, &[u8]) -> Result<Vec<u8>, VisionError> + 'a;

/// What filling one frame needs of a frame near it.
pub(crate) struct Near<'a> {
    /// How far it is from the frame filled, in frames: -1 the one before.
    pub offset: isize,
    pub rgb: &'a [u8],
    /// Its hole, 255 where it is hidden.
    pub hole: &'a [u8],
}

/// One frame filled, and which of its pixels the model made up.
pub(crate) struct Filled {
    pub rgb: Vec<u8>,
    pub invented: Vec<bool>,
}

/// Fill `rgb`'s `hole` (both `width` by `height`) from `near`, then with
/// `invent` for what none of them shows. `before` is the frame before as
/// filled, which evens out what is invented on both.
pub(crate) fn fill_frame(
    rgb: &[u8],
    hole: &[u8],
    (width, height): (usize, usize),
    near: &[Near<'_>],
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
    for other in order {
        if other.rgb.len() != rgb.len() || other.hole.len() != hole.len() {
            continue;
        }
        if !still(rgb, &left, other, width, bounds) {
            continue;
        }
        if other.offset == -1 {
            still_before = true;
        }
        for at in 0..pixels {
            if left[at] == 255 && other.hole[at] < 128 {
                out[at * 3..at * 3 + 3].copy_from_slice(&other.rgb[at * 3..at * 3 + 3]);
                left[at] = 0;
            }
        }
        if left.iter().all(|v| *v == 0) {
            break;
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
        out = made;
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

/// Whether the camera held still between the frame and `other`: the ring
/// around the hole that neither hides matches on average.
fn still(
    rgb: &[u8],
    hole: &[u8],
    other: &Near<'_>,
    width: usize,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
) -> bool {
    let height = hole.len() / width;
    let (rx0, ry0) = (x0.saturating_sub(RING), y0.saturating_sub(RING));
    let (rx1, ry1) = ((x1 + RING).min(width), (y1 + RING).min(height));
    let (mut sum, mut count) = (0_u64, 0_usize);
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let at = y * width + x;
            if hole[at] == 255 || other.hole[at] >= 128 {
                continue;
            }
            for c in 0..3 {
                sum += u64::from(rgb[at * 3 + c].abs_diff(other.rgb[at * 3 + c]));
            }
            count += 1;
        }
    }
    count >= RING_PIXELS && (sum as f64 / (count * 3) as f64) <= STILL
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
    let (w, h) = (width as usize, height as usize);
    let hole_of = |k: usize| -> Result<Vec<u8>, EnhanceJobError> {
        let (packed, fw, fh) = followed.get(k).ok_or_else(|| lost(k))?;
        if (*fw, *fh) != (width, height) {
            return Err(lost(k));
        }
        let mut hole: Vec<u8> = packed
            .unpack()
            .iter()
            .map(|v| if *v >= 128 { 255 } else { 0 })
            .collect();
        grow_hole(&mut hole, w, h, grow);
        Ok(hole)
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

    // The frames from `REACH` before the one filled to `REACH` after.
    let mut window: VecDeque<(usize, Vec<u8>, Vec<u8>)> = VecDeque::new();
    let mut next = 0_usize;
    let mut before: Option<Filled> = None;
    let mut failed = None;
    let mut make = |k: usize| -> Result<Vec<u8>, EnhanceJobError> {
        while window.front().is_some_and(|(at, _, _)| at + REACH < k) {
            window.pop_front();
        }
        while next < count && next <= k + REACH {
            let (rgb, fw, fh) = read_rgb(&mut frames, next)?;
            if (fw, fh) != (width, height) {
                return Err(lost(next));
            }
            window.push_back((next, rgb, hole_of(next)?));
            next += 1;
        }
        let (_, rgb, hole) = window
            .iter()
            .find(|(at, _, _)| *at == k)
            .ok_or_else(|| lost(k))?;
        let near: Vec<Near<'_>> = window
            .iter()
            .map(|(at, rgb, hole)| Near {
                offset: *at as isize - k as isize,
                rgb,
                hole,
            })
            .collect();
        let filled = fill_frame(rgb, hole, (w, h), &near, before.as_ref(), invent)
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
