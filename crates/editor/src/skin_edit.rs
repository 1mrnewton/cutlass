//! Retouch's skin sliders as every screen edits them: each slider as it
//! plays at a moment with its keys, and the requests that set one, keying
//! it where the playhead is when it is keyed, key or unkey one there, or
//! take them all off with their keys.

use cutlass_effects::{SkinKey, segment_skin, segment_skin_at};
use cutlass_model::{Draft, MaterialId, MaterialRef, Micros, SKIN_KEYS, Segment, SegmentId};
use cutlass_session::Request;

use crate::{key_here, value_keys};

/// One skin slider of a clip at a moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinSlider {
    pub key: SkinKey,
    /// 0 to 1, as it plays at the moment asked.
    pub value: f64,
    /// The slider has keys on this clip.
    pub keyed: bool,
    /// One of them is within a frame of the moment asked.
    pub key_here: bool,
}

/// Why a skin edit is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkinRefusal {
    /// The clip is not a video or a photo on the timeline.
    Clip,
    /// No slider has that name.
    Slider,
    /// The value is not from 0 to 1.
    Value,
    /// The moment is off the clip, so no key goes there.
    OffClip,
}

impl SkinRefusal {
    /// The refusal, for the user.
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::Clip => "only a video or photo clip can be retouched",
            Self::Slider => "that is not a skin slider",
            Self::Value => "the slider runs from 0 to 1",
            Self::OffClip => "move the playhead onto the clip to key it",
        }
    }
}

/// Clip `segment_id`, when it is a video or a photo: what Retouch takes.
fn retouched<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Option<&'a Segment> {
    draft
        .tracks
        .iter()
        .filter(|track| track.kind == cutlass_model::TrackType::Video)
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
        .filter(|segment| {
            matches!(
                draft.materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Video(video)) if !video.is_model()
            )
        })
}

/// Every skin slider of clip `segment_id` at `time`, in the page's order;
/// `None` for a clip Retouch does not take.
#[must_use]
pub fn skin_sliders(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
) -> Option<Vec<SkinSlider>> {
    let segment = retouched(draft, segment_id)?;
    let skin = segment_skin_at(draft, segment, time);
    Some(
        SkinKey::ALL
            .iter()
            .map(|&key| {
                let keys = value_keys(draft, segment_id, time, key.keyframes());
                SkinSlider {
                    key,
                    value: f64::from(skin.get(key)),
                    keyed: keys.as_ref().is_some_and(|keys| !keys.times.is_empty()),
                    key_here: keys.is_some_and(|keys| keys.here.is_some()),
                }
            })
            .collect(),
    )
}

/// The request that sets slider `key` (such as `skin_smooth`) of clip
/// `segment_id` to `value`: a keyed slider is keyed at `time`, since its
/// keys would play over a stored value; else the value is stored, under
/// `material_id` when the slider is new.
///
/// # Errors
///
/// [`SkinRefusal`] for a clip Retouch does not take, an unknown slider, a
/// value out of range, or a keyed slider with `time` off the clip.
pub fn skin_request(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    key: &str,
    value: f64,
    material_id: MaterialId,
) -> Result<Request, SkinRefusal> {
    let segment = retouched(draft, segment_id).ok_or(SkinRefusal::Clip)?;
    let slider = SkinKey::from_kind(key).ok_or(SkinRefusal::Slider)?;
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(SkinRefusal::Value);
    }
    if cutlass_model::has_keys(segment, slider.keyframes()) {
        return key_here(draft, segment_id, time, slider.keyframes(), &[value])
            .ok_or(SkinRefusal::OffClip);
    }
    Ok(Request::SetSkin {
        segment_id: segment_id.clone(),
        material_id,
        key: key.to_owned(),
        value,
    })
}

/// The request the slider's keyframe button makes at `time`: take off the
/// key of slider `key` there, else key the slider there as it plays now.
///
/// # Errors
///
/// [`SkinRefusal`] as [`skin_request`], with `time` off the clip refused
/// always.
pub fn skin_key_toggle(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    key: &str,
) -> Result<Request, SkinRefusal> {
    let segment = retouched(draft, segment_id).ok_or(SkinRefusal::Clip)?;
    let slider = SkinKey::from_kind(key).ok_or(SkinRefusal::Slider)?;
    let names = slider.keyframes();
    let keys = value_keys(draft, segment_id, time, names).ok_or(SkinRefusal::Clip)?;
    let offset = keys.offset_at(time).ok_or(SkinRefusal::OffClip)?;
    if keys.here.is_some() {
        return Ok(Request::UnkeyValues {
            segment_id: segment_id.clone(),
            offset,
            properties: names.iter().map(|&name| name.to_owned()).collect(),
        });
    }
    let value = f64::from(segment_skin_at(draft, segment, time).get(slider));
    Ok(Request::KeyValues {
        segment_id: segment_id.clone(),
        offset,
        values: vec![(names[0].to_owned(), value)],
    })
}

/// The requests that take every skin slider off clip `segment_id`, and
/// their keys with them: one undo step when applied together. Empty when
/// the clip has none, or Retouch does not take it. `fresh` names a
/// material, should a shared slider need its own to be zeroed.
#[must_use]
pub fn skin_reset(
    draft: &Draft,
    segment_id: &SegmentId,
    fresh: &mut dyn FnMut() -> MaterialId,
) -> Vec<Request> {
    let Some(segment) = retouched(draft, segment_id) else {
        return Vec::new();
    };
    let mut requests = Vec::new();
    if cutlass_model::has_keys(segment, &SKIN_KEYS) {
        requests.push(Request::SetKeyframes {
            segment_id: segment_id.clone(),
            keyframes: segment
                .common_keyframes
                .iter()
                .filter(|group| !SKIN_KEYS.contains(&group.property_type.as_str()))
                .cloned()
                .collect(),
        });
    }
    let stored = segment_skin(draft, segment);
    for key in SkinKey::ALL {
        if stored.get(key) != 0.0 {
            requests.push(Request::SetSkin {
                segment_id: segment_id.clone(),
                material_id: fresh(),
                key: key.kind().to_owned(),
                value: 0.0,
            });
        }
    }
    requests
}

#[cfg(test)]
mod tests;
