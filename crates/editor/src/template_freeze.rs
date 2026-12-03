//! Freeze frames inside a template that follow the media its slots are
//! filled with: which stills to draw again from which frame, and how the
//! drawn still goes into the fill.

use cutlass_model::{
    Draft, FreezeInfo, MaterialRef, MaterialVideo, Medium, Micros, Segment, SegmentId,
    template_clip, template_slots,
};
use cutlass_session::Request;

use crate::FreezeImage;

/// A freeze frame inside a template to draw again: the still's material
/// and the frame it now holds.
#[derive(Clone, Debug, PartialEq)]
pub struct FreezeFollow {
    pub still: String,
    pub freeze: FreezeInfo,
}

fn locate<'a>(draft: &'a Draft, id: &SegmentId) -> Option<&'a Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == id)
}

fn new_inside(requests: &[Request]) -> Option<&Draft> {
    requests.iter().rev().find_map(|request| match request {
        Request::SetInside { inside, .. } => Some(inside.as_ref()),
        _ => None,
    })
}

/// The freeze frames inside template clip `clip` that `requests`, a fill
/// of it, leave holding a frame of media no slot plays any more, each with
/// the frame of the slot's new media at the same time. Empty when the
/// author keeps freeze frames as they are. A frame past the new media's
/// end is taken from its last moment; a photo gives itself.
#[must_use]
pub fn template_freeze_follows(
    draft: &Draft,
    clip: &SegmentId,
    requests: &[Request],
) -> Vec<FreezeFollow> {
    let Some((material, old)) = template_clip(draft, clip) else {
        return Vec::new();
    };
    if !material.template_rules.freezes_follow {
        return Vec::new();
    }
    let Some(inside) = new_inside(requests) else {
        return Vec::new();
    };
    let swapped: Vec<(String, &MaterialVideo)> = template_slots(old)
        .into_iter()
        .filter_map(|slot| {
            let was = locate(old, &slot.segment_id)?;
            let now = locate(inside, &slot.segment_id)?;
            if was.material_id == now.material_id {
                return None;
            }
            let Some(MaterialRef::Video(video)) = inside.materials.get(now.material_id.as_str())
            else {
                return None;
            };
            Some((was.material_id.as_str().to_owned(), video))
        })
        .collect();
    inside
        .materials
        .videos
        .iter()
        .filter_map(|still| {
            let freeze = still.freeze.as_ref()?;
            let (_, source) = swapped
                .iter()
                .find(|(was, _)| *was == freeze.source_material_id)?;
            let timestamp = if Medium::of(source) == Medium::Video {
                Micros(freeze.timestamp.0.clamp(0, (source.duration.0 - 1).max(0)))
            } else {
                Micros(0)
            };
            Some(FreezeFollow {
                still: still.id.as_str().to_owned(),
                freeze: FreezeInfo {
                    source_material_id: source.id.as_str().to_owned(),
                    source_material_path: source.path.clone(),
                    reverse_material_path: String::new(),
                    timestamp,
                    rest: freeze.rest.clone(),
                },
            })
        })
        .collect()
}

/// Put the still drawn for `follow` into the fill `requests`.
pub fn follow_freeze(requests: &mut [Request], follow: FreezeFollow, image: FreezeImage) {
    let Some(Request::SetInside { inside, .. }) = requests
        .iter_mut()
        .rev()
        .find(|request| matches!(request, Request::SetInside { .. }))
    else {
        return;
    };
    if let Some(still) = inside
        .materials
        .videos
        .iter_mut()
        .find(|still| still.id.as_str() == follow.still)
    {
        still.path = image.path;
        still.width = image.width;
        still.height = image.height;
        still.freeze = Some(follow.freeze);
    }
}
