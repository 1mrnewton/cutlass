//! 3D model clips: a picture clip whose file is a mesh with a body of its
//! own.
//!
//! A model is always in 3D, so putting one on the timeline stands it up,
//! and what only means something to a flat card or to filmed frames is
//! refused with the reason. Every such refusal is here, in [`refused`].

use cutlass_model::{
    BEND_KEYS, CLIP_EDGE_KEYS, Draft, MAX_MODEL_LIGHT_ANGLE, MAX_MODEL_LIGHT_HEIGHT, MODEL_LIGHTS,
    MaterialRef, MaterialVideo, ModelAnimation, ModelLook, Segment, SegmentId, TemplateMark,
};
use serde_json::Value;

use super::{EditError, ensure_unlocked, locate};
use crate::request::{CanvasFit, Request};

const BODY: &str = "a 3D model has a body of its own, so it takes no thickness, bend or wave";
const BACK: &str = "a 3D model has a body of its own, so it has no back to hide";
const ALWAYS: &str = "a 3D model is always in 3D";
const EDGE: &str = "a 3D model is not a flat picture, so it has no edge to crop, round or border";
const FOOTAGE: &str = "a 3D model is not footage, so this has no frames to work on";
const BARS: &str = "a 3D model has no bars round it to fill; put the color or the background on the \
                    canvas, or on a clip under it";
const SILENT: &str = "a 3D model has no sound";
const SLOT: &str = "a 3D model cannot be a template's slot, though a template may contain one";
const NOT_MODEL: &str = "only a 3D model clip has these settings";
const LIGHT: &str = "a model's light is studio, soft, hard or flat";
const ANGLE: &str = "a model's light turns -180 to 180 degrees and rises -90 to 90";
const ANIMATION: &str = "a model's animation is its number, from 0, or \"none\"";
const LINK: &str = "a 3D model can only be linked to another GLB, and other media to none";

/// Whether the material `material_id` is a 3D model.
fn is_model(draft: &Draft, material_id: &str) -> bool {
    matches!(
        draft.materials.get(material_id),
        Some(MaterialRef::Video(video)) if video.is_model()
    )
}

/// `segment` as a clip of its own media: a model stands in 3D with nothing
/// on it that only a card has, and other media keeps no model's look.
pub(super) fn stand(draft: &Draft, segment: &mut Segment) {
    if !is_model(draft, segment.material_id.as_str()) {
        segment.model = None;
        return;
    }
    let space = &mut segment.clip.space;
    space.on = true;
    space.thickness = 0.0;
    space.bend = 0.0;
    space.wave = 0.0;
    space.hide_back = false;
    segment.edge = None;
}

/// Why `request` cannot be made of the 3D model it is asked of. `None` for
/// a request a model takes, and for one of any other clip. Taking off what
/// a model never has is let through: it changes nothing.
pub(super) fn refused(draft: &Draft, request: &Request) -> Option<EditError> {
    let (segment_id, why) = asked(request)?;
    let (track, index) = locate(draft, segment_id).ok()?;
    is_model(
        draft,
        draft.tracks[track].segments[index].material_id.as_str(),
    )
    .then_some(EditError::Model(why))
}

/// The clip `request` changes and why a model would not take it.
fn asked(request: &Request) -> Option<(&SegmentId, &'static str)> {
    let some = |value: &Option<f64>| value.is_some_and(|value| value != 0.0);
    let (segment_id, changes, why) = match request {
        Request::SetSpace { segment_id, on, .. } => (segment_id, !on, ALWAYS),
        Request::SetThickness {
            segment_id,
            thickness,
            ..
        } => (segment_id, *thickness != 0.0, BODY),
        Request::SetBend {
            segment_id,
            bend,
            wave,
            ..
        } => (segment_id, *bend != 0.0 || *wave != 0.0, BODY),
        Request::SetHideBack { segment_id, hide } => (segment_id, *hide, BACK),
        Request::KeyValues {
            segment_id, values, ..
        } => {
            let keys = |names: &[&str]| {
                values
                    .iter()
                    .any(|(name, value)| *value != 0.0 && names.contains(&name.as_str()))
            };
            let bends = keys(&BEND_KEYS);
            let why = if bends { BODY } else { EDGE };
            (segment_id, bends || keys(&CLIP_EDGE_KEYS), why)
        }
        Request::SetClipEdge {
            segment_id,
            corners,
            border_width,
            ..
        } => (segment_id, some(corners) || some(border_width), EDGE),
        Request::SetCrop { segment_id, crop } => {
            (segment_id, *crop != cutlass_model::Crop::default(), EDGE)
        }
        Request::SetFit {
            segment_id, fit, ..
        } => (segment_id, *fit == CanvasFit::Fill, EDGE),
        Request::SetLetterbox {
            segment_id, color, ..
        } => (segment_id, !color.trim().is_empty(), BARS),
        Request::SetLetterboxBlur {
            segment_id, blur, ..
        } => (segment_id, blur.is_some(), BARS),
        Request::SetLetterboxPattern {
            segment_id,
            pattern,
            ..
        } => (segment_id, pattern.is_some(), BARS),
        Request::SetStable { segment_id, level }
        | Request::SetEnhance { segment_id, level }
        | Request::SetDenoise { segment_id, level }
        | Request::SetDeflicker { segment_id, level }
        | Request::SetInterpolate {
            segment_id,
            fps: level,
        } => (segment_id, *level > 0, FOOTAGE),
        Request::SetRelight {
            segment_id, preset, ..
        } => (segment_id, !preset.is_empty(), FOOTAGE),
        Request::SetReframe {
            segment_id, ratio, ..
        } => (segment_id, !ratio.is_empty(), FOOTAGE),
        Request::SetMotionBlur { segment_id, on, .. } => (segment_id, *on, FOOTAGE),
        Request::SetReverse {
            segment_id, path, ..
        } => (segment_id, !path.is_empty(), FOOTAGE),
        Request::SetMatting {
            segment_id,
            matting,
            ..
        } => (segment_id, matting.is_some(), FOOTAGE),
        Request::SetRemoval {
            segment_id,
            removal,
            ..
        } => (segment_id, removal.is_some(), FOOTAGE),
        Request::SetSelection {
            segment_id,
            selection,
            ..
        } => (segment_id, selection.is_some(), FOOTAGE),
        Request::SetSkin {
            segment_id, value, ..
        } => (segment_id, *value != 0.0, FOOTAGE),
        Request::SetChroma {
            segment_id, color, ..
        } => (segment_id, !color.is_empty(), FOOTAGE),
        Request::Track { target, .. } => (target, true, FOOTAGE),
        Request::LockObject { segment_id, .. } => (segment_id, true, FOOTAGE),
        Request::ExtractAudio { source_id, .. } => (source_id, true, SILENT),
        Request::SetCleanVoice {
            segment_id,
            reduce_noise,
            enhance,
        } => (segment_id, *reduce_noise || enhance.is_some(), SILENT),
        Request::SetTemplateMark { segment_id, mark } => (
            segment_id,
            matches!(mark, Some(TemplateMark::Slot { .. })),
            SLOT,
        ),
        _ => return None,
    };
    changes.then_some((segment_id, why))
}

/// Refuse to play `material` on a clip marked as a template's slot when it
/// is a model.
pub(super) fn may_fill(segment: &Segment, material: &MaterialVideo) -> Result<(), EditError> {
    let slot = matches!(segment.template_mark, Some(TemplateMark::Slot { .. }));
    if slot && material.is_model() {
        return Err(EditError::Model(SLOT));
    }
    Ok(())
}

/// Refuse to point `video` at `path` when one is a model and the other is
/// not: its clips are set up for what they play.
pub(super) fn may_link(video: &MaterialVideo, path: &str) -> Result<(), EditError> {
    let linked = MaterialVideo {
        path: path.to_owned(),
        ..MaterialVideo::default()
    };
    if video.is_model() == linked.is_model() {
        Ok(())
    } else {
        Err(EditError::Model(LINK))
    }
}

/// The settings [`Request::SetModel`] names. An absent one keeps its value.
pub struct ModelChange<'a> {
    pub light: Option<&'a str>,
    pub light_angle: Option<f64>,
    pub light_height: Option<f64>,
    pub animation: Option<&'a Value>,
    pub repeats: Option<bool>,
    pub shadow: Option<bool>,
}

/// Light and play the 3D model clip `segment_id` as `change` says.
pub fn set_model(
    draft: &mut Draft,
    segment_id: &SegmentId,
    change: &ModelChange<'_>,
) -> Result<(), EditError> {
    let (track, index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track].attribute)?;
    let segment = &draft.tracks[track].segments[index];
    if !is_model(draft, segment.material_id.as_str()) {
        return Err(EditError::Model(NOT_MODEL));
    }
    let mut look = segment.model.clone().unwrap_or_default();
    if let Some(light) = change.light {
        if !MODEL_LIGHTS.iter().any(|known| known.id == light) {
            return Err(EditError::Model(LIGHT));
        }
        light.clone_into(&mut look.light);
    }
    for (value, stored, most) in [
        (
            change.light_angle,
            &mut look.light_angle,
            MAX_MODEL_LIGHT_ANGLE,
        ),
        (
            change.light_height,
            &mut look.light_height,
            MAX_MODEL_LIGHT_HEIGHT,
        ),
    ] {
        if let Some(value) = value {
            if !(-most..=most).contains(&value) {
                return Err(EditError::Model(ANGLE));
            }
            *stored = value;
        }
    }
    if let Some(animation) = change.animation {
        look.animation = match ModelAnimation::from_value(animation) {
            // Told apart, they would keep a clip put back as it was from
            // being as it was.
            Some(ModelAnimation::Number(0)) => ModelAnimation::First,
            Some(animation) => animation,
            None => return Err(EditError::Model(ANIMATION)),
        };
    }
    if let Some(repeats) = change.repeats {
        look.repeats = repeats;
    }
    if let Some(shadow) = change.shadow {
        look.shadow = shadow;
    }
    // A plain look is not stored, so a clip put back as it was is as it was.
    draft.tracks[track].segments[index].model = (look != ModelLook::default()).then_some(look);
    Ok(())
}

#[cfg(test)]
mod tests;
