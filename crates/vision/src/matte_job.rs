//! The Remove BG job: read a clip's stretch frame by frame, find its
//! subject, and write a grey matte video into the project (white kept,
//! black removed), where eval cuts the clip with it.
//!
//! Auto removal ([`matte_clip`]) asks a [`Matter`] about each frame on its
//! own. A model that sees one frame at a time wavers on soft edges from
//! frame to frame, so a pixel that barely changed is eased toward the last
//! frame's value; one that changed a lot (the subject moved) takes the new
//! value at once.
//!
//! Custom removal ([`follow_clip`]) starts a [`Follower`] on the first
//! picked frame and runs it to the end of the stretch, correcting it on
//! each later pick, then runs it again from the first pick back to the
//! start. The backward run reads the file forward in short chunks, since a
//! file decodes forward from its key frames, and keeps its mattes packed
//! until they are written in order.
//!
//! A photo's matte is one picture, a grey PNG where the video would be: it
//! cuts the photo wherever the clip is trimmed.
//!
//! A movie's matte has a picture for each of the file's own frames in the
//! stretch, at that frame's time, so whichever frame the clip shows (sped
//! up, backwards, between the project's frames) its matte is the one made
//! from it.
//!
//! The matte is the frame's size, its short side at most [`MATTE_SIDE`].
//! The job needs no session and writes no draft, so a shell runs it off the
//! main thread. A stopped or failed job leaves no matte behind.

use std::path::{Path, PathBuf};

use cutlass_effects::{Brush, Pick};
use cutlass_eval::{EnhanceError, EnhanceFrames, MatteAsk, ReaderFactory};
use cutlass_export::{ExportError, PictureMovie, video_bitrate, write_pictures_at};
use cutlass_model::{Micros, TimeRange};
use cutlass_store::{MatteKey, matte_file};
use image::codecs::png::PngEncoder;
use image::imageops::{self, FilterType};
use image::{ExtendedColorType, GrayImage, ImageBuffer, ImageEncoder, Luma};

use crate::enhance_job::rgb_of;
use crate::{Click, EnhanceJobError, Follower, Image, Matte, Matter, Prompt, VisionError};

/// The longest short side a matte video has: enough for hair at 1080p,
/// and a 4K clip's matte is stretched.
pub const MATTE_SIDE: u32 = 1080;

/// A pixel whose matte moved less than this from the last frame is eased.
const STEADY: u8 = 48;

/// How many frames the backward run reads at once.
const CHUNK: usize = 16;

/// The most a smart brush's clicks are apart, in brush radii.
const SMART_STEP: f64 = 2.0;

/// Make `ask`'s matte video in the project at `project` with `matter`, for
/// Auto removal, and return its path. `progress` hears the share done after
/// each frame, and stops the job by answering `false`.
pub fn matte_clip(
    readers: &ReaderFactory,
    encoders: &cutlass_encode::EncodeFactory,
    matter: &mut dyn Matter,
    ask: &MatteAsk,
    project: &Path,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    let key = ask.key();
    matte_clip_as(readers, encoders, matter, ask, &key, project, progress)
}

/// [`matte_clip`], keeping the matte video under `key`: as the model that
/// made it, where that is not `ask`'s own (the phones' portrait matting).
pub fn matte_clip_as(
    readers: &ReaderFactory,
    encoders: &cutlass_encode::EncodeFactory,
    matter: &mut dyn Matter,
    ask: &MatteAsk,
    key: &MatteKey,
    project: &Path,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    let (frames, stretch) = open_frames(readers, ask)?;
    let count = frames.len();
    let began = std::time::Instant::now();
    // The next frames are read on their own thread while the model works
    // on this one: reading is about a tenth of a frame's time on a phone.
    let (made, reading, matting) = std::thread::scope(|scope| {
        let (send, frames_read) = std::sync::mpsc::sync_channel(READ_AHEAD);
        scope.spawn(move || read_ahead(frames, count, &send));
        let mut last: Option<Vec<u8>> = None;
        let (mut reading, mut matting) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut next = 0;
        let mut make = |k: usize| -> Result<Matte, EnhanceJobError> {
            if k != next {
                return Err(lost(k));
            }
            next += 1;
            let at = std::time::Instant::now();
            let (rgb, width, height) = frames_read.recv().map_err(|_| lost(k))??;
            let image = Image {
                width,
                height,
                rgb: &rgb,
            };
            let read = std::time::Instant::now();
            reading += read - at;
            let mut matte = matter.matte(&image).map_err(EnhanceJobError::Vision)?;
            matting += read.elapsed();
            check_size(&matte, width, height, k)?;
            if let Some(last) = &last
                && last.len() == matte.alpha.len()
            {
                ease(last, &mut matte.alpha);
            }
            last = Some(matte.alpha.clone());
            Ok(matte)
        };
        let total = count as f32;
        let made = write_mattes(
            encoders,
            ask,
            key,
            project,
            &stretch,
            &mut make,
            &mut |done| progress(done as f32 / total),
        );
        // Dropping the receiver ends the reader at its next frame.
        (made, reading, matting)
    });
    let all = began.elapsed();
    let each = |d: std::time::Duration| d.as_secs_f64() * 1e3 / count.max(1) as f64;
    cutlass_logger::info!(
        "matte job by {}: {count} frames in {:.1} s; a frame {:.1} ms waiting to read, {:.1} ms the model, {:.1} ms the rest (easing, encoding)",
        matter.id(),
        all.as_secs_f64(),
        each(reading),
        each(matting),
        each(all.saturating_sub(reading + matting)),
    );
    made
}

/// How many frames the reader may be ahead of the model.
const READ_AHEAD: usize = 2;

/// A frame as the model reads it, or why it could not be read.
type ReadFrame = Result<(Vec<u8>, u32, u32), EnhanceJobError>;

/// Read `frames` 0 to `count` in order into `send`, until it is full of
/// frames no one takes or a frame cannot be read.
fn read_ahead(
    mut frames: EnhanceFrames,
    count: usize,
    send: &std::sync::mpsc::SyncSender<ReadFrame>,
) {
    for k in 0..count {
        let read = read_rgb(&mut frames, k);
        let failed = read.is_err();
        if send.send(read).is_err() || failed {
            return;
        }
    }
}

/// Make `ask`'s matte video for Custom removal with `follower`, from the
/// picks in `ask.matting`, and return its path. `progress` hears the share
/// done, and stops the job by answering `false`.
pub fn follow_clip(
    readers: &ReaderFactory,
    encoders: &cutlass_encode::EncodeFactory,
    follower: &mut dyn Follower,
    ask: &MatteAsk,
    project: &Path,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    let (mut frames, stretch) = open_frames(readers, ask)?;
    let followed = follow_packed(
        &mut frames,
        &stretch,
        follower,
        &ask.matting.picks,
        progress,
    )?;
    let mut make = |k: usize| -> Result<Matte, EnhanceJobError> {
        let (packed, width, height) = followed.get(k).ok_or_else(|| lost(k))?;
        Matte::new(*width, *height, packed.unpack()).ok_or_else(|| lost(k))
    };
    // Every frame was read and followed above; writing only encodes.
    let key = ask.key();
    write_mattes(
        encoders,
        ask,
        &key,
        project,
        &stretch,
        &mut make,
        &mut |_| true,
    )
}

/// What `follower` finds on every frame of `frames` from `picks`, each
/// packed with its frame's size, hardened as Custom removal keeps it.
/// `progress` hears the share read, and stops the run by answering
/// `false`.
pub(crate) fn follow_packed(
    frames: &mut EnhanceFrames,
    stretch: &Stretch,
    follower: &mut dyn Follower,
    picks: &[Pick],
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<Vec<(Packed, u32, u32)>, EnhanceJobError> {
    let count = frames.len();
    let picks = picked_frames(picks, &stretch.times);
    let Some(&(first, _)) = picks.first() else {
        return Err(EnhanceJobError::Clip(EnhanceError::Clip {
            reason: "Custom removal has nothing picked yet".into(),
        }));
    };
    // The backward run and the forward run each read the frames they
    // cover once: `first + 1` frames back, then `count - first` forward.
    let total = (first + 1 + count - first) as f32;
    let mut heard = 0_usize;
    let mut tell = |progress: &mut dyn FnMut(f32) -> bool| -> bool {
        heard += 1;
        progress(heard as f32 / total)
    };

    // From the first pick back to the start, read forward a chunk at a
    // time and followed backward.
    let mut before: Vec<(Packed, u32, u32)> = Vec::with_capacity(first);
    follower.reset();
    let mut end = first + 1;
    while end > 0 {
        let start = end.saturating_sub(CHUNK);
        let mut chunk = Vec::with_capacity(end - start);
        for k in start..end {
            chunk.push(read_rgb(frames, k)?);
        }
        for (offset, (rgb, width, height)) in chunk.iter().enumerate().rev() {
            let k = start + offset;
            let image = Image {
                width: *width,
                height: *height,
                rgb,
            };
            let prompt = (k == first).then(|| &picks[0].1);
            let matte = prompted_step(follower, &image, prompt, k)?;
            if k < first {
                before.push((Packed::pack(&matte.alpha), *width, *height));
            }
            if !tell(progress) {
                return Err(EnhanceJobError::Stopped);
            }
        }
        end = start;
    }
    before.reverse();

    // From the first pick to the end.
    follower.reset();
    let mut all = before;
    for k in first..count {
        let (rgb, width, height) = read_rgb(frames, k)?;
        let image = Image {
            width,
            height,
            rgb: &rgb,
        };
        let prompt = picks
            .iter()
            .find(|(at, _)| *at == k)
            .map(|(_, prompt)| prompt);
        let matte = prompted_step(follower, &image, prompt, k)?;
        all.push((Packed::pack(&matte.alpha), width, height));
        if !tell(progress) {
            return Err(EnhanceJobError::Stopped);
        }
    }
    Ok(all)
}

/// One step of `follower` on frame `k`, with `prompt` when the frame was
/// picked. A pick's plain brush strokes paint the answer exactly, and the
/// painted answer is given back so the follower carries it on.
pub(crate) fn prompted_step(
    follower: &mut dyn Follower,
    image: &Image<'_>,
    prompt: Option<&PickPrompt>,
    k: usize,
) -> Result<Matte, EnhanceJobError> {
    let vision = EnhanceJobError::Vision;
    let Some(prompt) = prompt else {
        let mut matte = follower.step(image, None).map_err(vision)?;
        check_size(&matte, image.width, image.height, k)?;
        harden(&mut matte);
        return Ok(matte);
    };
    let clicks = prompt.clicks(image.width, image.height);
    let painted = prompt.painted();
    if painted.is_empty() {
        let mut matte = follower
            .step(image, Some(&Prompt { clicks, mask: None }))
            .map_err(vision)?;
        check_size(&matte, image.width, image.height, k)?;
        harden(&mut matte);
        return Ok(matte);
    }
    let mut base = if clicks.is_empty() {
        Matte::new(
            image.width,
            image.height,
            vec![0; image.width as usize * image.height as usize],
        )
        .ok_or_else(|| lost(k))?
    } else {
        let mut matte = follower
            .step(image, Some(&Prompt { clicks, mask: None }))
            .map_err(vision)?;
        check_size(&matte, image.width, image.height, k)?;
        harden(&mut matte);
        matte
    };
    paint(&mut base, &painted);
    let answer = follower
        .step(
            image,
            Some(&Prompt {
                clicks: Vec::new(),
                mask: Some(base.clone()),
            }),
        )
        .map_err(vision)?;
    check_size(&answer, image.width, image.height, k)?;
    // The user's paint is the truth on the frame they painted.
    Ok(base)
}

/// A pick, ready for the follower: the frame's clicks and strokes, in
/// unit coordinates until the frame's size is known.
pub(crate) struct PickPrompt {
    pick: Pick,
}

impl PickPrompt {
    /// The pick's clicks, and a smart brush's clicks along its path, in a
    /// `width` by `height` frame's pixels.
    fn clicks(&self, width: u32, height: u32) -> Vec<Click> {
        let (w, h) = (f64::from(width), f64::from(height));
        let short = w.min(h);
        let at = |x: f64, y: f64, keep: bool| {
            #[allow(clippy::cast_possible_truncation)]
            Click {
                x: (x * w).clamp(0.0, w) as f32,
                y: (y * h).clamp(0.0, h) as f32,
                keep,
            }
        };
        let mut clicks: Vec<Click> = self
            .pick
            .clicks
            .iter()
            .map(|click| at(click.x, click.y, click.keep))
            .collect();
        for brush in self.pick.brushes.iter().filter(|brush| brush.smart) {
            let step = (brush.radius * short * SMART_STEP).max(1.0);
            let mut walked = f64::INFINITY;
            let mut previous: Option<[f64; 2]> = None;
            for point in &brush.points {
                if let Some(p) = previous {
                    walked += ((point[0] - p[0]) * w).hypot((point[1] - p[1]) * h);
                }
                // A hair under a step is a step: sums of floats drift.
                if walked >= step - 1e-6 {
                    clicks.push(at(point[0], point[1], brush.keep));
                    walked = 0.0;
                }
                previous = Some(*point);
            }
        }
        clicks.truncate(crate::MAX_CLICKS);
        clicks
    }

    /// The plain brush strokes, which paint exactly.
    fn painted(&self) -> Vec<&Brush> {
        self.pick
            .brushes
            .iter()
            .filter(|brush| !brush.smart)
            .collect()
    }
}

/// A follower's matte cut at half: SAM 2 answers in or out, and its soft
/// values where it is unsure show as a grey haze with a faint grid, so the
/// edge's softness comes from Feather edge instead.
pub(crate) fn harden(matte: &mut Matte) {
    for value in &mut matte.alpha {
        *value = if *value >= 128 { 255 } else { 0 };
    }
}

/// Paint `strokes` onto `matte`: a keeping stroke sets what it covers to
/// 255, an erasing one to 0, each a round brush along its path.
fn paint(matte: &mut Matte, strokes: &[&Brush]) {
    let (w, h) = (f64::from(matte.width), f64::from(matte.height));
    let short = w.min(h);
    let (width, height) = (matte.width as usize, matte.height as usize);
    for brush in strokes {
        let radius = (brush.radius * short).max(0.5);
        let value = if brush.keep { 255 } else { 0 };
        let points: Vec<[f64; 2]> = brush.points.iter().map(|[x, y]| [x * w, y * h]).collect();
        let segments: Vec<([f64; 2], [f64; 2])> = if points.len() == 1 {
            vec![(points[0], points[0])]
        } else {
            points.windows(2).map(|pair| (pair[0], pair[1])).collect()
        };
        for (a, b) in segments {
            let (x0, x1) = (a[0].min(b[0]) - radius, a[0].max(b[0]) + radius);
            let (y0, y1) = (a[1].min(b[1]) - radius, a[1].max(b[1]) + radius);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let (xs, xe, ys, ye) = (
                x0.floor().max(0.0) as usize,
                (x1.ceil().max(0.0) as usize).min(width),
                y0.floor().max(0.0) as usize,
                (y1.ceil().max(0.0) as usize).min(height),
            );
            for y in ys..ye {
                for x in xs..xe {
                    let p = [x as f64 + 0.5, y as f64 + 0.5];
                    if distance_to_segment(p, a, b) <= radius {
                        matte.alpha[y * width + x] = value;
                    }
                }
            }
        }
    }
}

fn distance_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let length = dx * dx + dy * dy;
    let t = if length > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy)
}

/// Each pick's frame index among frames starting at `times`: the one
/// showing at its source time. In order; two picks on one frame keep the
/// later.
pub(crate) fn picked_frames(picks: &[Pick], times: &[Micros]) -> Vec<(usize, PickPrompt)> {
    let mut out: Vec<(usize, PickPrompt)> = Vec::new();
    if times.is_empty() {
        return out;
    }
    for pick in picks {
        let k = times
            .partition_point(|start| start.0 <= pick.frame.0)
            .saturating_sub(1);
        let prompt = PickPrompt { pick: pick.clone() };
        match out.last_mut() {
            Some((last, kept)) if *last == k => *kept = prompt,
            _ => out.push((k, prompt)),
        }
    }
    out
}

/// When the frames a job reads start, in the file's own time, and when the
/// last stops showing.
pub(crate) struct Stretch {
    pub(crate) times: Vec<Micros>,
    pub(crate) end: Micros,
}

pub(crate) fn open_frames(
    readers: &ReaderFactory,
    ask: &MatteAsk,
) -> Result<(EnhanceFrames, Stretch), EnhanceJobError> {
    let opened = if ask.still {
        let end = Micros(ask.range.start.0.saturating_add(ask.range.duration.0));
        EnhanceFrames::open_picture(readers, &ask.frames()).map(|frames| (frames, end))
    } else {
        EnhanceFrames::open_own(readers, &ask.frames())
    };
    let (frames, end) = opened.map_err(|error| {
        EnhanceJobError::Clip(match error {
            EnhanceError::Clip { reason } => EnhanceError::Clip {
                reason: reason.replace("enhanced", "cut out"),
            },
            other => other,
        })
    })?;
    if frames.is_empty() {
        return Err(EnhanceJobError::Clip(EnhanceError::Clip {
            reason: "the clip has no frames to cut out".into(),
        }));
    }
    let stretch = Stretch {
        times: frames.times().to_vec(),
        end,
    };
    Ok((frames, stretch))
}

pub(crate) fn read_rgb(
    frames: &mut EnhanceFrames,
    k: usize,
) -> Result<(Vec<u8>, u32, u32), EnhanceJobError> {
    let picture = frames.frame(k).map_err(EnhanceJobError::Clip)?;
    Ok((rgb_of(picture.rgba()), picture.width(), picture.height()))
}

fn check_size(matte: &Matte, width: u32, height: u32, k: usize) -> Result<(), EnhanceJobError> {
    if (matte.width, matte.height) == (width, height)
        && matte.alpha.len() == width as usize * height as usize
    {
        return Ok(());
    }
    Err(EnhanceJobError::Vision(VisionError::Model {
        message: format!(
            "frame {k}'s matte is {}x{}, not {width}x{height}",
            matte.width, matte.height
        ),
    }))
}

/// Ease `alpha` toward `last` where it barely moved.
fn ease(last: &[u8], alpha: &mut [u8]) {
    for (now, was) in alpha.iter_mut().zip(last) {
        if now.abs_diff(*was) < STEADY {
            #[allow(clippy::cast_possible_truncation)]
            let mid = (u16::from(*now) + u16::from(*was)).div_ceil(2) as u8;
            *now = mid;
        }
    }
}

/// The size a `width` by `height` frame's matte video is: its short side
/// at most [`MATTE_SIDE`], both sides even.
#[must_use]
pub fn matte_size(width: u32, height: u32) -> (u32, u32) {
    let short = width.min(height).max(1);
    let (w, h) = if short > MATTE_SIDE {
        let scale = f64::from(MATTE_SIDE) / f64::from(short);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let scaled = (
            (f64::from(width) * scale).round() as u32,
            (f64::from(height) * scale).round() as u32,
        );
        scaled
    } else {
        (width, height)
    };
    ((w & !1).max(2), (h & !1).max(2))
}

/// Write a matte from `make` for each frame of `stretch` as `ask`'s matte
/// video, each at its frame's time. The video starts where the first frame
/// does, at or before the stretch, and reaches at least its end.
fn write_mattes(
    encoders: &cutlass_encode::EncodeFactory,
    ask: &MatteAsk,
    key: &MatteKey,
    project: &Path,
    stretch: &Stretch,
    make: &mut dyn FnMut(usize) -> Result<Matte, EnhanceJobError>,
    progress: &mut dyn FnMut(u64) -> bool,
) -> Result<PathBuf, EnhanceJobError> {
    let count = stretch.times.len();
    let first = make(0)?;
    if first.width < 2 || first.height < 2 {
        return Err(EnhanceJobError::Clip(EnhanceError::Frame {
            reason: format!("a {}x{} frame is too small", first.width, first.height),
        }));
    }
    let (width, height) = matte_size(first.width, first.height);
    if ask.still {
        // Asked before the picture has its name: a shell may wait here for
        // as long as it likes, or never come back, and one that says the
        // matte is no good must find nothing to take away. A phone sent to
        // the background in the middle of the frame is closed while it
        // waits, and a matte left under its name would be found for good.
        if !progress(1) {
            return Err(EnhanceJobError::Stopped);
        }
        return write_still(ask, key, project, &first, (width, height));
    }
    let (start, times) = matte_times(stretch, &ask.range)?;
    let movie = PictureMovie {
        width,
        height,
        // Not read: each picture is at its frame's time.
        frame_rate: cutlass_model::FrameRate {
            numerator: 1,
            denominator: 1,
        },
        // Twice a picture's rate: soft edges are what the matte is for.
        bitrate: video_bitrate(width.min(height)).saturating_mul(2),
        frames: count as u64,
    };
    let reach = times.last().map_or(0, |end| end.0);
    let file = matte_file(project, key, &TimeRange::new(start.0, reach))
        .map_err(|error| EnhanceJobError::Store(error.to_string()))?;
    let mut first = Some(first);
    let mut failed = None;
    let written = write_pictures_at(
        encoders,
        &movie,
        &times,
        &file,
        &mut |index| {
            let made = usize::try_from(index)
                .map_err(|_| lost(usize::MAX))
                .and_then(|k| match first.take() {
                    Some(matte) if k == 0 => Ok(matte),
                    kept => {
                        first = kept;
                        make(k)
                    }
                })
                .and_then(|matte| grey_rgba(&matte, (width, height)));
            made.map_err(|error| {
                let message = error.to_string();
                failed = Some(error);
                ExportError::Picture(message)
            })
        },
        &mut |done, _| progress(done),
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

/// Where a matte video of `stretch` starts in the file's time, and each
/// picture's time from there with the end last: the last frame lasts at
/// least to the end of `range`, so the video covers what the clip shows.
pub(crate) fn matte_times(
    stretch: &Stretch,
    range: &TimeRange,
) -> Result<(Micros, Vec<Micros>), EnhanceJobError> {
    let uneven = || {
        EnhanceJobError::Clip(EnhanceError::Frame {
            reason: "the clip's frames do not come in order".into(),
        })
    };
    let start = *stretch.times.first().ok_or_else(uneven)?;
    let end = stretch
        .end
        .0
        .max(range.start.0.saturating_add(range.duration.0));
    let times: Vec<Micros> = stretch
        .times
        .iter()
        .map(|time| time.0)
        .chain([end])
        .map(|time| Micros(time - start.0))
        .collect();
    if times.windows(2).any(|pair| pair[1].0 <= pair[0].0) {
        return Err(uneven());
    }
    Ok((start, times))
}

/// A photo's `matte` at `size`, a grey PNG where `ask`'s matte video would
/// be. It is written beside and then moved in, so a half-written one is
/// never found.
fn write_still(
    ask: &MatteAsk,
    key: &MatteKey,
    project: &Path,
    matte: &Matte,
    size: (u32, u32),
) -> Result<PathBuf, EnhanceJobError> {
    let grey: Vec<u8> = grey_rgba(matte, size)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| pixel[0])
        .collect();
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes)
        .write_image(&grey, size.0, size.1, ExtendedColorType::L8)
        .map_err(|error| EnhanceJobError::Store(error.to_string()))?;
    let file = matte_file(project, key, &ask.range)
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

/// `matte` at `size` as grey RGBA.
fn grey_rgba(matte: &Matte, size: (u32, u32)) -> Result<Vec<u8>, EnhanceJobError> {
    let alpha = if (matte.width, matte.height) == size {
        matte.alpha.clone()
    } else {
        let image: GrayImage =
            ImageBuffer::<Luma<u8>, _>::from_raw(matte.width, matte.height, matte.alpha.clone())
                .ok_or_else(|| lost(0))?;
        imageops::resize(&image, size.0, size.1, FilterType::Triangle).into_raw()
    };
    Ok(alpha.iter().flat_map(|a| [*a, *a, *a, 255]).collect())
}

pub(crate) fn lost(k: usize) -> EnhanceJobError {
    EnhanceJobError::Clip(EnhanceError::Frame {
        reason: format!("the clip has no frame {k}"),
    })
}

/// A matte packed as runs of one value: most of a matte is all kept or all
/// removed, so a long backward run fits in memory.
pub(crate) struct Packed(Vec<(u32, u8)>);

impl Packed {
    pub(crate) fn pack(alpha: &[u8]) -> Self {
        let mut runs: Vec<(u32, u8)> = Vec::new();
        for value in alpha {
            match runs.last_mut() {
                Some((count, last)) if *last == *value && *count < u32::MAX => *count += 1,
                _ => runs.push((1, *value)),
            }
        }
        Self(runs)
    }

    pub(crate) fn unpack(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (count, value) in &self.0 {
            out.resize(out.len() + *count as usize, *value);
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests;
