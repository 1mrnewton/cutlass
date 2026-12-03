//! Stabilize's level on a clip, as every screen shows it.

use cutlass_model::{Draft, MaterialRef, SegmentId};

/// Clip `segment_id`'s Stabilize level, 0 when it is not steadied; `None`
/// when it is not a video clip, which cannot be steadied.
#[must_use]
pub fn stable_level(draft: &Draft, segment_id: &SegmentId) -> Option<i64> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)?;
    let MaterialRef::Video(video) = draft.materials.get(segment.material_id.as_str())? else {
        return None;
    };
    if video.kind == "photo" {
        return None;
    }
    Some(
        video
            .stable
            .as_ref()
            .filter(|stable| stable.is_on())
            .map_or(0, |stable| stable.level),
    )
}
