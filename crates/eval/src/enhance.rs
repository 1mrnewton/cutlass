//! Enhance quality, Reduce image noise, Remove flicker and Optical flow,
//! as eval sees them: what a clip's copy is made from, the clip's frames
//! upright for the models, and which copy draws a clip.
//!
//! [`enhance_ask`] names the copy: the stretch of the clip's file its
//! timeline shows, at a frame rate, and the levels. A clip with more than
//! one on has one copy, its brightness evened, denoised, then filled with
//! frames made between its own, then enhanced. The copy's rate is the project's, or
//! with Optical flow on its frame rate over the clip's slowest speed, so a
//! slowed clip still plays that many different frames a second. The job
//! reads that stretch through [`EnhanceFrames`] and writes the copy where
//! `cutlass_store::enhanced_file` says. Nothing here runs a model or
//! writes the draft. Once the copy is there, a clip that asks for the
//! copy's levels draws from it, in preview and export alike; until then it
//! draws its own file.

use std::path::{Path, PathBuf};

use cutlass_codec::ContainerId;
use cutlass_engine::{DisplayQuarter, Media, ReaderFactory, decoded_picture};
use cutlass_model::{Draft, MaterialRef, Micros, MotionBlur, Segment, SegmentId, TimeRange};
use cutlass_picture::{CpuBytes, Picture};
use cutlass_store::{EnhanceKey, find_enhanced};

use crate::nested::{Missing, drawn_clips, missing};
use crate::stable::{StableError, source_times, stable_ask};

/// The model enhanced copies are made with. A copy made by another is not
/// used.
pub const ENHANCE_MODEL: &str = "realesr-general-x4v3";

/// The model denoised copies are made with.
pub const DENOISE_MODEL: &str = "fastdvdnet-clipped";

/// What evens out a deflickered copy's brightness: no model, the version
/// of Cutlass's own method, so a better one makes new copies.
pub const DEFLICKER_MODEL: &str = "cutlass-deflicker-1";

/// The model that makes the frames between a clip's own for Optical flow.
pub const INTERPOLATE_MODEL: &str = "rife-v4.26";

/// What blurs a copy: frames made between the clip's own, averaged.
pub const MOTION_BLUR_MODEL: &str = "rife-v4.26-shutter-1";

/// The slowest speed Optical flow fills for, so a copy's rate stays
/// bounded.
const SLOWEST: f64 = 0.01;

/// How many places along a speed curve are read for its slowest speed.
const SPEED_SAMPLES: usize = 256;

/// A frame made this close to one of the clip's own, as a share of the
/// time between them, is that frame.
const SNAP: f64 = 0.02;

/// The most of a file's own frames read for one copy.
const MAX_FILE_FRAMES: usize = 1_000_000;

/// Why a clip could not be enhanced.
#[derive(Clone, Debug, PartialEq)]
pub enum EnhanceError {
    /// The clip is not a video clip on the timeline, or has no file.
    Clip { reason: String },
    /// The file or one of its frames could not be read.
    Frame { reason: String },
}

impl std::fmt::Display for EnhanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Clip { reason } | Self::Frame { reason } => f.write_str(reason),
        }
    }
}

impl std::error::Error for EnhanceError {}

/// What a copy is made from: a stretch of one file at a frame rate, and
/// the levels it is enhanced, denoised and interpolated at.
#[derive(Clone, Debug, PartialEq)]
pub struct EnhanceAsk {
    /// The clip's file on disk.
    pub source: PathBuf,
    /// The stretch the clip shows, in the file's own time.
    pub range: TimeRange,
    /// Pictures per second of the file's time in the copy: the project's,
    /// or with Optical flow on its frame rate over the clip's slowest
    /// speed, whichever is more.
    pub rate: f64,
    /// The Enhance quality level; 0 makes a copy that is only denoised.
    pub level: i64,
    /// The Reduce image noise level; 0 makes a copy that is not denoised.
    pub denoise: i64,
    /// The Remove flicker level; 0 makes a copy whose brightness is the
    /// clip's own.
    pub deflicker: i64,
    /// The Optical flow frame rate; 0 makes a copy with only the clip's
    /// own frames.
    pub interpolate: i64,
    /// The Motion blur each frame of the copy gets, if any.
    pub motion_blur: Option<MotionBlur>,
    /// With Blur or Blend keyed, each frame of the copy's own Blur and
    /// Blend, in order; empty when neither is keyed.
    pub keyed_blur: Vec<(f64, f64)>,
}

impl EnhanceAsk {
    /// The share of the sharp frame mixed into frame `index` of the copy.
    #[must_use]
    pub fn blend_at(&self, index: usize) -> f64 {
        self.keyed_blur
            .get(index)
            .map(|(_, blend)| *blend)
            .or_else(|| self.motion_blur.as_ref().map(|blur| blur.blend))
            .unwrap_or(0.0)
    }

    /// The name its copy is kept under.
    #[must_use]
    pub fn key(&self) -> EnhanceKey {
        // In the order the job runs them.
        let model = [
            (self.deflicker > 0, DEFLICKER_MODEL),
            (self.denoise > 0, DENOISE_MODEL),
            (self.interpolate > 0, INTERPOLATE_MODEL),
            (self.motion_blur.is_some(), MOTION_BLUR_MODEL),
            (self.level > 0, ENHANCE_MODEL),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, model)| *model)
        .collect::<Vec<_>>()
        .join("+");
        EnhanceKey {
            source: self.source.clone(),
            level: self.level.max(0),
            denoise: self.denoise.max(0),
            deflicker: self.deflicker.max(0),
            interpolate: self.interpolate.max(0),
            motion_blur: self.motion_blur.as_ref().map_or_else(String::new, |blur| {
                let settings = format!(
                    "b{:.3}-m{:.3}-d{}-x{}",
                    blur.blur, blur.blend, blur.direction, blur.times
                );
                // Keyed settings make another copy whenever a key moves.
                if self.keyed_blur.is_empty() {
                    settings
                } else {
                    format!("{settings}-k{:016x}", keyed_digest(&self.keyed_blur))
                }
            }),
            model,
            rate: self.rate,
        }
    }
}

/// What enhancing clip `segment_id` at `level`, denoising it at `denoise`
/// and filling it to `interpolate` frames a second makes. A relative file
/// stays inside `root`.
pub fn enhance_ask(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
    level: i64,
    denoise: i64,
    interpolate: i64,
) -> Result<EnhanceAsk, EnhanceError> {
    copy_ask(draft, root, segment_id, level, denoise, interpolate, None)
}

/// [`enhance_ask`], with each frame of the copy blurred along its motion
/// as `motion_blur` says.
pub fn copy_ask(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
    level: i64,
    denoise: i64,
    interpolate: i64,
    motion_blur: Option<&MotionBlur>,
) -> Result<EnhanceAsk, EnhanceError> {
    clip_copy_ask(
        draft,
        root,
        segment_id,
        &CopyLevels {
            level,
            denoise,
            deflicker: 0,
            interpolate,
            motion_blur,
        },
    )
}

/// Every level a clip's copy is made at.
#[derive(Clone, Copy, Debug, Default)]
pub struct CopyLevels<'a> {
    /// Enhance quality.
    pub level: i64,
    /// Reduce image noise.
    pub denoise: i64,
    /// Remove flicker.
    pub deflicker: i64,
    /// The Optical flow frame rate.
    pub interpolate: i64,
    /// Motion blur.
    pub motion_blur: Option<&'a MotionBlur>,
}

impl CopyLevels<'_> {
    /// Whether any of them makes a copy.
    #[must_use]
    pub fn any(&self) -> bool {
        self.level > 0
            || self.denoise > 0
            || self.deflicker > 0
            || self.interpolate > 0
            || self.motion_blur.is_some()
    }
}

/// What making clip `segment_id`'s copy at `levels` makes. A relative
/// file stays inside `root`.
pub fn clip_copy_ask(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
    levels: &CopyLevels<'_>,
) -> Result<EnhanceAsk, EnhanceError> {
    let clip = |reason: &str| EnhanceError::Clip {
        reason: reason.into(),
    };
    let CopyLevels {
        level,
        denoise,
        deflicker,
        interpolate,
        motion_blur,
    } = *levels;
    if !levels.any() {
        return Err(clip(
            "Enhance quality, Reduce image noise, Remove flicker, Optical flow and Motion blur \
             are off for this clip",
        ));
    }
    let (source, range, own_rate, segment) = clip_stretch(draft, root, segment_id, "enhanced")?;
    let rate = if interpolate > 0 {
        let filled = interpolate as f64 / slowest_speed(draft, segment);
        filled.max(own_rate)
    } else {
        own_rate
    };
    let keyed_blur = match motion_blur {
        Some(blur)
            if cutlass_model::has_keys(segment, &cutlass_model::MOTION_BLUR_LENGTH_KEYS)
                || cutlass_model::has_keys(segment, &cutlass_model::MOTION_BLUR_BLEND_KEYS) =>
        {
            let copy = source_times(&range, rate).map_err(|error| EnhanceError::Clip {
                reason: error.to_string().replace("steady", "blur"),
            })?;
            copy.iter()
                .map(|time| {
                    let keyed = cutlass_model::motion_blur_at(
                        blur,
                        segment,
                        &draft.keyframe_graph_list,
                        time.0,
                    );
                    (keyed.blur, keyed.blend)
                })
                .collect()
        }
        _ => Vec::new(),
    };
    Ok(EnhanceAsk {
        source,
        range,
        rate,
        level: level.max(0),
        denoise: denoise.max(0),
        deflicker: deflicker.max(0),
        interpolate: interpolate.max(0),
        motion_blur: motion_blur.cloned(),
        keyed_blur,
    })
}

/// A digest of each frame's keyed Blur and Blend, the same on every run
/// and build, to name the copy they make.
fn keyed_digest(frames: &[(f64, f64)]) -> u64 {
    // FNV-1a over the values to the copy name's three places.
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    for (blur, blend) in frames {
        for value in [blur, blend] {
            #[allow(clippy::cast_possible_truncation)]
            let rounded = (value * 1_000.0).round() as i64;
            for byte in rounded.to_le_bytes() {
                digest ^= u64::from(byte);
                digest = digest.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    digest
}

/// The file clip `segment_id` shows, the stretch of it on the timeline,
/// the project's frame rate and the clip, with `done` naming what the
/// clip's refusal says could not be done to it. A relative file stays
/// inside `root`.
pub(crate) fn clip_stretch<'a>(
    draft: &'a Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
    done: &str,
) -> Result<(PathBuf, TimeRange, f64, &'a Segment), EnhanceError> {
    let clip = |reason: &str| EnhanceError::Clip {
        reason: reason.into(),
    };
    let file = stable_ask(draft, root, segment_id).map_err(|error| match error {
        StableError::Clip { reason } => EnhanceError::Clip {
            reason: reason.replace("steadied", done),
        },
        other => EnhanceError::Frame {
            reason: other.to_string(),
        },
    })?;
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
        .ok_or_else(|| clip("the clip is not on the timeline"))?;
    let range = segment
        .source_range
        .clone()
        .filter(|range| range.start.0 >= 0 && range.duration.0 > 0)
        .ok_or_else(|| clip("the clip shows none of its file"))?;
    Ok((file.source, range, file.rate, segment))
}

/// The slowest `segment` plays its file anywhere along it, no slower than
/// [`SLOWEST`]. A held frame and a map that will not read play at 1.
fn slowest_speed(draft: &Draft, segment: &Segment) -> f64 {
    let Ok(map) = cutlass_engine::placement_of(draft, segment) else {
        return 1.0;
    };
    let (start, length) = (map.target.start.0, map.target.duration.0.max(0));
    (0..=SPEED_SAMPLES)
        .filter_map(|k| {
            let at = start + (length as f64 * k as f64 / SPEED_SAMPLES as f64).round() as i64;
            cutlass_engine::speed_at(&map, Micros(at)).ok()
        })
        .filter(|speed| speed.is_finite() && *speed > 0.0)
        .reduce(f64::min)
        .map_or(1.0, |speed| speed.max(SLOWEST))
}

/// The copy `segment`'s own levels ask for; `None` when none is on
/// or it cannot have one.
fn own_copy_ask(draft: &Draft, root: &Path, segment: &Segment) -> Option<EnhanceAsk> {
    let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    let level = |algorithm: Option<&cutlass_model::Algorithm>| algorithm.map_or(0, |a| a.level);
    let blur = video.motion_blur();
    clip_copy_ask(
        draft,
        Some(root),
        &segment.id,
        &CopyLevels {
            level: level(video.enhance()),
            denoise: level(video.denoise()),
            deflicker: level(video.deflicker()),
            interpolate: level(video.interpolate()),
            motion_blur: blur.as_ref(),
        },
    )
    .ok()
}

/// The copies the clips of `draft` and of its compound clips draw from that
/// the project at `root` lacks. With `range` only those a frame there
/// shows. A photo has none, and a clip whose file cannot be read is passed
/// over.
#[must_use]
pub fn missing_copies(
    draft: &Draft,
    root: &Path,
    range: Option<&TimeRange>,
) -> Vec<Missing<EnhanceAsk>> {
    missing(drawn_clips(draft, range), |draft, segment| {
        match draft.materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Video(video)) if video.kind != "photo" => {}
            _ => return None,
        }
        let ask = own_copy_ask(draft, root, segment)?;
        (ask.source.is_file() && find_enhanced(root, &ask.key(), &ask.range).is_none())
            .then_some(ask)
    })
}

/// The copy that draws `segment_id` and where in the file it starts, when
/// the clip asks for a level that makes a copy and its copy is in the
/// project.
pub fn enhanced_copy(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
) -> Option<(PathBuf, Micros)> {
    let root = root?;
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)?;
    let ask = own_copy_ask(draft, root, segment)?;
    let (path, held) = find_enhanced(root, &ask.key(), &ask.range)?;
    Some((path, held.start))
}

/// One frame of a copy: frame `from` of the clip, or with `at` above 0
/// the frame made `at` of the way from it to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blend {
    pub from: usize,
    pub at: f32,
}

/// The frames of an [`EnhanceAsk`], upright, one at a time: the clip's
/// own, and for each frame of the copy, which of them it is or lies
/// between.
pub struct EnhanceFrames {
    media: Media,
    times: Vec<Micros>,
    blends: Vec<Blend>,
    /// For each frame of the copy, the frames averaged into it: its own
    /// blend alone, or with Motion blur on, those across its blur.
    samples: Vec<Vec<Blend>>,
    range: TimeRange,
    display: DisplayQuarter,
}

impl EnhanceFrames {
    /// Opens `ask`'s file. A still picture is refused. With Optical flow
    /// on, the clip's own frames are the file's, found by reading through
    /// the stretch once; otherwise they are the copy's.
    pub fn open(readers: &ReaderFactory, ask: &EnhanceAsk) -> Result<Self, EnhanceError> {
        Self::open_with(readers, ask, false)
    }

    /// [`Self::open`], a still picture too: its one picture at each time.
    /// What Remove BG reads, which cuts a photo out as it cuts a movie.
    pub fn open_picture(readers: &ReaderFactory, ask: &EnhanceAsk) -> Result<Self, EnhanceError> {
        Self::open_with(readers, ask, true)
    }

    /// The file's own frames that show in `ask`'s stretch, each at its own
    /// time, and when the last stops showing: what a Remove BG matte
    /// follows. A still picture is refused.
    pub fn open_own(
        readers: &ReaderFactory,
        ask: &EnhanceAsk,
    ) -> Result<(Self, Micros), EnhanceError> {
        let mut frames = Self::open(readers, ask)?;
        let (times, end) = own_times(&mut frames.media, &ask.range)?;
        frames.blends = (0..times.len())
            .map(|from| Blend { from, at: 0.0 })
            .collect();
        frames.samples = frames.blends.iter().map(|blend| vec![*blend]).collect();
        frames.times = times;
        Ok((frames, end))
    }

    fn open_with(
        readers: &ReaderFactory,
        ask: &EnhanceAsk,
        still: bool,
    ) -> Result<Self, EnhanceError> {
        let copy = source_times(&ask.range, ask.rate).map_err(|error| EnhanceError::Clip {
            reason: error.to_string().replace("steady", "enhance"),
        })?;
        let mut media = readers
            .open(&ask.source)
            .map_err(|error| EnhanceError::Frame {
                reason: format!("the clip's file could not be opened: {error}"),
            })?;
        if media.info().family == ContainerId::Still && !still {
            return Err(EnhanceError::Clip {
                reason: "only a video clip can be enhanced".into(),
            });
        }
        let display = media.info().display;
        let shutter = ask
            .motion_blur
            .as_ref()
            .map(|blur| shutter_times(&copy, ask.rate, blur, &ask.keyed_blur));
        let (times, blends) = if ask.interpolate > 0 || ask.motion_blur.is_some() {
            let times = file_times(&mut media, &ask.range)?;
            let blends = blends(&times, &copy);
            (times, blends)
        } else {
            let blends = (0..copy.len())
                .map(|from| Blend { from, at: 0.0 })
                .collect();
            (copy, blends)
        };
        let samples = match shutter {
            Some(shutter) => shutter
                .iter()
                .map(|across| self::blends(&times, across))
                .collect(),
            None => blends.iter().map(|blend| vec![*blend]).collect(),
        };
        Ok(Self {
            media,
            times,
            blends,
            samples,
            range: ask.range.clone(),
            display,
        })
    }

    /// How many of the clip's own frames there are to read.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Each frame of the copy, in order. Each one's `from` is at least the
    /// last one's.
    #[must_use]
    pub fn blends(&self) -> &[Blend] {
        &self.blends
    }

    /// For each frame of the copy, in order, the frames averaged into it.
    /// Each frame's first `from` is at least the last frame's, and within
    /// a frame they rise.
    #[must_use]
    pub fn samples(&self) -> &[Vec<Blend>] {
        &self.samples
    }

    /// When each frame read starts, in the file's own time.
    #[must_use]
    pub fn times(&self) -> &[Micros] {
        &self.times
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// The clip's own frame `index`, upright, as RGBA.
    pub fn frame(&mut self, index: usize) -> Result<CpuBytes, EnhanceError> {
        let time = *self.times.get(index).ok_or_else(|| EnhanceError::Frame {
            reason: format!("the clip has no frame {index}"),
        })?;
        let unreadable = |what: &str| EnhanceError::Frame {
            reason: format!("the clip's frame at {} µs {what}", time.0),
        };
        let held = self
            .media
            .decode_at(time, &self.range)
            .map_err(|error| unreadable(&format!("could not be decoded: {error}")))?;
        let Ok(Picture::Cpu(picture)) = decoded_picture(&held.frame) else {
            return Err(unreadable("is not in memory"));
        };
        upright_rgba(&picture, self.display).ok_or_else(|| unreadable("could not be turned"))
    }
}

/// When each of the file's own frames that show in `range` starts, the
/// first at or before its start, and when the last stops showing.
fn own_times(media: &mut Media, range: &TimeRange) -> Result<(Vec<Micros>, Micros), EnhanceError> {
    let end = range.start.0.saturating_add(range.duration.0);
    let mut times: Vec<Micros> = Vec::new();
    let mut last_end = range.start;
    let mut at = range.start;
    for _ in 0..MAX_FILE_FRAMES {
        let held = media
            .decode_at(at, range)
            .map_err(|error| EnhanceError::Frame {
                reason: format!(
                    "the clip's frame at {} µs could not be decoded: {error}",
                    at.0
                ),
            })?;
        // The file ended: the last frame came back again.
        if times.last().is_some_and(|last| held.start.0 <= last.0) {
            break;
        }
        times.push(held.start);
        last_end = held.end;
        if held.end.0 >= end || held.end.0 <= at.0 {
            break;
        }
        at = held.end;
    }
    if times.is_empty() {
        return Err(EnhanceError::Frame {
            reason: "the clip has no frames".into(),
        });
    }
    Ok((times, last_end))
}

/// When each of the file's own frames in `range` starts, and the one after
/// the stretch when there is one, for the frames made at its end.
fn file_times(media: &mut Media, range: &TimeRange) -> Result<Vec<Micros>, EnhanceError> {
    let end = range.start.0.saturating_add(range.duration.0);
    let mut times: Vec<Micros> = Vec::new();
    let mut at = range.start;
    for _ in 0..MAX_FILE_FRAMES {
        let held = media
            .decode_at(at, range)
            .map_err(|error| EnhanceError::Frame {
                reason: format!(
                    "the clip's frame at {} µs could not be decoded: {error}",
                    at.0
                ),
            })?;
        if times.last().is_some_and(|last| held.start.0 <= last.0) {
            break;
        }
        times.push(held.start);
        if held.start.0 >= end || held.end.0 <= at.0 {
            break;
        }
        at = held.end;
    }
    if times.is_empty() {
        return Err(EnhanceError::Frame {
            reason: "the clip has no frames".into(),
        });
    }
    Ok(times)
}

/// The times averaged into each frame of a copy at `copy`, `rate` frames a
/// second: `2 × times + 1` evenly across the blur, which is `blur` of a
/// frame's time long (each frame's own from `keyed`, when Blur is keyed)
/// and reaches after the frame, before it, or both.
fn shutter_times(
    copy: &[Micros],
    rate: f64,
    blur: &MotionBlur,
    keyed: &[(f64, f64)],
) -> Vec<Vec<Micros>> {
    let frame = 1_000_000.0 / rate;
    let count = (2 * blur.times.clamp(1, 6) + 1) as usize;
    copy.iter()
        .enumerate()
        .map(|(index, at)| {
            // A keyed Blur sets each frame's own length.
            let share = keyed.get(index).map_or(blur.blur, |(length, _)| *length);
            let length = share.clamp(0.0, 1.0) * frame;
            let start = match blur.direction {
                MotionBlur::FORWARD => 0.0,
                MotionBlur::BACKWARD => -length,
                _ => -length / 2.0,
            };
            (0..count)
                .map(|j| {
                    let offset = start + length * j as f64 / (count - 1) as f64;
                    Micros(at.0 + offset.round() as i64)
                })
                .collect()
        })
        .collect()
}

/// Where each time of `copy` lies among the file's frames at `times`: on
/// one, or a share of the way to the next. A time before the first frame
/// is the first, and one past the last is the last.
fn blends(times: &[Micros], copy: &[Micros]) -> Vec<Blend> {
    copy.iter()
        .map(|time| {
            let from = times
                .partition_point(|start| start.0 <= time.0)
                .saturating_sub(1);
            let Some(next) = times.get(from + 1) else {
                return Blend { from, at: 0.0 };
            };
            let start = times.get(from).map_or(time.0, |start| start.0);
            let share = ((time.0 - start) as f64 / (next.0 - start).max(1) as f64).clamp(0.0, 1.0);
            if share < SNAP {
                Blend { from, at: 0.0 }
            } else if share > 1.0 - SNAP {
                Blend {
                    from: from + 1,
                    at: 0.0,
                }
            } else {
                Blend {
                    from,
                    at: share as f32,
                }
            }
        })
        .collect()
}

/// `picture` turned by its file's display quarter, so it stands as shown.
pub(crate) fn upright_rgba(picture: &CpuBytes, display: DisplayQuarter) -> Option<CpuBytes> {
    if display == DisplayQuarter::Zero {
        return Some(picture.clone());
    }
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    let (out_w, out_h) = match display {
        DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (h, w),
        DisplayQuarter::Zero | DisplayQuarter::Half => (w, h),
    };
    let src = picture.rgba();
    let mut out = vec![0_u8; src.len()];
    for y in 0..h {
        for x in 0..w {
            let (ox, oy) = match display {
                DisplayQuarter::Zero => (x, y),
                DisplayQuarter::Clockwise90 => (h - 1 - y, x),
                DisplayQuarter::Half => (w - 1 - x, h - 1 - y),
                DisplayQuarter::Clockwise270 => (y, w - 1 - x),
            };
            let from = (y * w + x) * 4;
            let to = (oy * out_w + ox) * 4;
            out.get_mut(to..to + 4)?
                .copy_from_slice(src.get(from..from + 4)?);
        }
    }
    CpuBytes::new(u32::try_from(out_w).ok()?, u32::try_from(out_h).ok()?, out).ok()
}

#[cfg(test)]
mod tests;
