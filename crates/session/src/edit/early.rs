//! A clip an edit carried to before the timeline starts.
//!
//! When a clip moves to the front, by a delete or a trim before it on the
//! packed main row, a reorder, a closed gap or a drag, what is linked to it
//! or grouped with it moves along, and a sound or a title that starts ahead
//! of it has no room there. Such a clip is cut at zero, so what is left
//! plays at the times it did against its picture. Any other edit that would
//! start a clip before zero is refused.

use cutlass_model::{Draft, LinkageSettings, MaterialRef, SegmentId};

use super::{EditError, linkage, locate, trim};

/// Start clip `id`, which an edit left before zero, at zero. Refused when
/// no other clip carried it there.
pub(super) fn start_at_zero(
    draft: &mut Draft,
    id: &SegmentId,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, id)?;
    let segment = &draft.tracks[track_index].segments[segment_index];
    // A compound made of a clip an older build left there keeps all of it
    // inside.
    let compound = matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Draft(_))
    );
    if !compound && !linkage::is_carried(draft, id, settings) {
        return Err(EditError::BeforeZero);
    }
    let next = if segment.target.end().0 > 0 {
        trim::from_zero(draft, segment)?
    } else {
        // Grouped with the carried clip and wholly ahead of it: nothing of
        // it would be left, so it stops at zero whole, where there is room.
        let mut whole = segment.clone();
        whole.target.start.0 = 0;
        super::ensure_clear(&draft.tracks[track_index], &whole, id)
            .map_err(|_| EditError::BeforeZero)?;
        whole
    };
    draft.tracks[track_index].segments[segment_index] = next;
    Ok(())
}
