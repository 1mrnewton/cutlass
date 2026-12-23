//! 3D models: a clip whose picture is a mesh its camera looks at.
//!
//! The model stands in the canvas's space where the clip's card would be,
//! with a depth of its own, and the renderer's mesh pass draws it from
//! there. Only a GPU draws one.
//!
//! The clip's own time plays the file's animation, through the segment's
//! playback map as a movie's does, so speed, curves, reverse and freeze
//! apply. A model lasts as long as its clip: past the animation's end it
//! starts over, or with the clip's loop off holds the last pose.

use std::sync::Arc;

use cutlass_glb::{Model, Play, Pose};
use cutlass_gpu::Placement;
use cutlass_model::{
    Draft, MaterialRef, MaterialVideo, Micros, ModelAnimation, ModelLook, Segment, SegmentId,
    TimeRange, TrackAttribute,
};
use cutlass_picture::{PictureSource, Sample};

use crate::gpu::{GpuLayer, GpuSource, ModelFrame, ModelLight};
use crate::media::{OpenClips, model_transform, model_view};

/// The 3D model `segment` of `draft` shows, when it shows one.
pub(crate) fn model_video<'a>(draft: &'a Draft, segment: &Segment) -> Option<&'a MaterialVideo> {
    match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) if video.is_model() => Some(video),
        _ => None,
    }
}

/// Whether `segment` of `draft` shows a 3D model.
#[must_use]
pub fn shows_model(draft: &Draft, segment: &Segment) -> bool {
    model_video(draft, segment).is_some()
}

/// The shape of the card `video`'s model stands on: a model clip is never
/// cropped.
pub(crate) fn picture_of(video: &MaterialVideo) -> Option<(u32, u32)> {
    u32::try_from(video.width)
        .ok()
        .zip(u32::try_from(video.height).ok())
        .filter(|&(width, height)| width > 0 && height > 0)
}

/// How far into its animation the model of `segment` is at `time`, in
/// seconds of the file, before the animation starts over or holds. `None`
/// outside the clip.
fn played(draft: &Draft, segment: &Segment, time: Micros) -> Option<f64> {
    let map = cutlass_engine::placement_of(draft, segment).ok()?;
    let at = match map.freeze {
        // The moment it was frozen at, whatever part of the file is left.
        Some(at) => at,
        None => cutlass_engine::map_timeline(&map, time).ok()?,
    };
    #[allow(clippy::cast_precision_loss)]
    let seconds = at.0 as f64 / 1_000_000.0;
    Some(seconds)
}

/// `model` as `segment` of `draft` plays it at `time`.
fn pose_at(draft: &Draft, segment: &Segment, time: Micros, model: &Model) -> Option<Pose> {
    let seconds = played(draft, segment, time)?;
    let plain = ModelLook::default();
    let look = segment.model.as_ref().unwrap_or(&plain);
    let play = match look.animation {
        ModelAnimation::First => Play::First,
        ModelAnimation::Number(number) => usize::try_from(number).map_or(Play::First, Play::Number),
        ModelAnimation::Still => Play::Still,
    };
    Some(model.pose(seconds, play, look.repeats))
}

/// The light a clip's `look` asks for: its preset, turned round the model
/// and raised from the preset's own place.
fn light_of(look: &ModelLook) -> ModelLight {
    let studio = ModelLight::default();
    let (sun, sky) = match look.light.as_str() {
        "soft" => (0.4, 0.6),
        "hard" => (0.95, 0.05),
        "flat" => (0.0, 1.0),
        _ => (studio.sun, studio.sky),
    };
    let part = |value: f64| if value.is_finite() { value } else { 0.0 };
    let (angle, height) = (part(look.light_angle), part(look.light_height));
    let from = if angle == 0.0 && height == 0.0 {
        studio.from
    } else {
        let [x, y, z] = studio.from.map(f64::from);
        let round = x.atan2(z) + angle.to_radians();
        let up = (y.atan2(x.hypot(z)) + height.to_radians())
            .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
        #[allow(clippy::cast_possible_truncation)]
        let from = [round.sin() * up.cos(), up.sin(), round.cos() * up.cos()].map(|v| v as f32);
        from
    };
    ModelLight { from, sun, sky }
}

/// `segment`, a clip of `draft`, at `time` as `model` in `pose`, on a canvas
/// this size. The model fits the card of a `picture` wide and tall picture,
/// as a photo that size would lie, moves with the clip's keyframes, its
/// camera and the frameless compound it is in, and is lit as the clip says. `None` when nothing of it
/// shows: a clip faded out or scaled to nothing.
#[must_use]
pub fn model_layer(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
    picture: (u32, u32),
    model: Arc<Model>,
    pose: Pose,
) -> Option<GpuLayer> {
    let (clip, uniform) = cutlass_model::animated_at(draft, segment, time)?;
    let plain = ModelLook::default();
    let light = light_of(segment.model.as_ref().unwrap_or(&plain));
    let transform = model_transform(draft, time, &clip, &uniform, canvas)?;
    if transform.omitted() {
        return None;
    }
    let view = model_view(transform, picture, &model.bounds, canvas)?;
    Some(GpuLayer {
        source: GpuSource::Model(Arc::new(ModelFrame {
            model,
            pose,
            view,
            light,
        })),
        placement: Placement {
            opacity: f64::from(transform.opacity()) / 255.0,
            ..Placement::canvas(canvas.0, canvas.1)
        },
        backdrop: None,
    })
}

/// A model clip as a frame draws it.
pub(crate) struct PlacedModel {
    layer: GpuLayer,
    /// How far ahead of the camera the model's middle is, in canvas pixels.
    far: f64,
}

impl PlacedModel {
    pub(crate) fn gpu(&self) -> Vec<GpuLayer> {
        vec![self.layer.clone()]
    }

    /// See [`crate::media::depth_row`]: the whole model is as far away as
    /// its middle, so it is one softness all over.
    pub(crate) fn depth_row(&self) -> [f64; 3] {
        let near = 1.0 / self.far;
        // With its middle behind the camera it is drawn sharp.
        [0.0, 0.0, if near.is_finite() { near.max(0.0) } else { 0.0 }]
    }
}

impl PictureSource for PlacedModel {
    /// The CPU draws no model, and is never asked to: such a frame is
    /// refused before it is composed.
    fn sample(&self, _time: Micros) -> Sample {
        Sample::Miss
    }
}

/// The model clip `segment` at `time` on a canvas this size. `None` when it
/// is no model, shows nothing then, or its file is not here, yet or at all.
pub(crate) fn placed_model(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
    clips: &OpenClips,
) -> Option<PlacedModel> {
    let video = model_video(draft, segment)?;
    if !segment.visible || segment.source_range.is_none() {
        return None;
    }
    let model = clips.model(&video.path)?;
    let pose = pose_at(draft, segment, time, &model)?;
    let picture = picture_of(video).unwrap_or(canvas);
    let middle = [0, 1, 2]
        .map(|axis| (f64::from(model.bounds.min[axis]) + f64::from(model.bounds.max[axis])) / 2.0);
    let layer = model_layer(draft, segment, time, canvas, picture, model, pose)?;
    let GpuSource::Model(frame) = &layer.source else {
        return None;
    };
    let far = -frame.view.sees(middle)[2];
    Some(PlacedModel { layer, far })
}

pub(crate) struct ModelLayer {
    pub(crate) paint_layer: i32,
    pub(crate) track_index: usize,
    pub(crate) segment_index: usize,
    pub(crate) placed: PlacedModel,
}

/// The model clips of `draft` itself drawn at `time`, by track and place.
fn drawn_at(draft: &Draft, time: Micros) -> impl Iterator<Item = (usize, usize, &Segment)> {
    draft
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, track)| !track.attribute.contains(TrackAttribute::HIDE))
        .flat_map(|(row, track)| {
            let segments = track.segments.iter().enumerate();
            segments.map(move |(place, segment)| (row, place, segment))
        })
        .filter(move |(_, _, segment)| {
            let start = segment.target.start.0;
            segment.visible
                && segment.source_range.is_some()
                && time.0 >= start
                && time.0 - start < segment.target.duration.0
                && shows_model(draft, segment)
        })
}

/// Visible model clips whose target covers `time`.
pub(crate) fn model_layers(
    draft: &Draft,
    canvas: (u32, u32),
    time: Micros,
    clips: &OpenClips,
) -> Vec<ModelLayer> {
    let mut drawn = drawn_at(draft, time).peekable();
    if drawn.peek().is_none() {
        return Vec::new();
    }
    let painted = crate::media::painted(draft, time, canvas);
    drawn
        .filter_map(|(track_index, segment_index, segment)| {
            Some(ModelLayer {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                placed: placed_model(draft, segment, time, canvas, clips)?,
            })
        })
        .collect()
}

/// A model clip of `draft` itself that a frame at `time` shows, which the
/// CPU cannot draw.
pub(crate) fn undrawable(draft: &Draft, time: Micros) -> Option<SegmentId> {
    drawn_at(draft, time)
        .find(|(_, _, segment)| {
            // One faded out or shrunk to nothing is missed by nobody.
            cutlass_model::animated_at(draft, segment, time).is_some_and(|(clip, uniform)| {
                let size = if uniform.on {
                    (uniform.value, uniform.value)
                } else {
                    (clip.scale.x, clip.scale.y)
                };
                clip.alpha > 0.0 && size.0 != 0.0 && size.1 != 0.0
            })
        })
        .map(|(_, _, segment)| segment.id.clone())
}

/// The 3D model clips of `draft` a film of `range` shows, by id, a
/// compound's own in its place: what only a GPU draws, so a caller with
/// none can say which clips stand in the way.
///
/// A hidden clip and one on a hidden row are not shown. A clip is shown as
/// well where a transition reaches past its own ends. A compound shown in
/// `range` names every model it shows anywhere.
#[must_use]
pub fn model_clips(draft: &Draft, range: &TimeRange) -> Vec<SegmentId> {
    let mut clips = Vec::new();
    for (row, track) in draft.tracks.iter().enumerate() {
        for (place, segment) in track.segments.iter().enumerate() {
            let Some(span) = crate::transition::drawn_span(draft, row, place) else {
                continue;
            };
            if shows_model(draft, segment)
                && segment.visible
                && !track.attribute.contains(TrackAttribute::HIDE)
                && span.overlaps(range).unwrap_or(false)
            {
                clips.push(segment.id.clone());
            }
        }
    }
    for clip in crate::nested::drawn_clips(draft, Some(range)) {
        if shows_model(clip.draft, clip.segment) && !clips.contains(&clip.segment.id) {
            clips.push(clip.segment.id.clone());
        }
    }
    clips
}

/// What the person who added clip `id`'s 3D model calls it: its file's
/// name, or the clip's id for one that is no model of `draft`'s.
#[must_use]
pub fn model_name(draft: &Draft, id: &SegmentId) -> String {
    model_path(draft, id)
        .and_then(|stored| {
            std::path::Path::new(&stored)
                .file_name()?
                .to_str()
                .map(str::to_owned)
        })
        .unwrap_or_else(|| id.to_string())
}

/// The file of clip `id`'s 3D model as `draft` or the compound it is in
/// stores it. `None` for one that is no model.
#[must_use]
pub fn model_path(draft: &Draft, id: &SegmentId) -> Option<String> {
    crate::nested::nested_clips(draft, None)
        .iter()
        .find(|clip| clip.segment.id == *id)
        .and_then(|clip| model_video(clip.draft, clip.segment))
        .map(|video| video.path.clone())
}

#[cfg(test)]
mod tests;
