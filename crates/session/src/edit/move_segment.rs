use std::collections::BTreeSet;

use cutlass_model::{Draft, Micros, SegmentId, TrackId};

use super::{EditError, ensure_unlocked};
use super::{ensure_clear, locate};

pub fn move_segment(
    draft: &mut Draft,
    segment_id: &SegmentId,
    track_id: &TrackId,
    start: Micros,
) -> Result<(), EditError> {
    let (from_index, segment_index) = locate(draft, segment_id)?;
    let segment = draft.tracks[from_index].segments[segment_index].clone();
    if segment.target.duration.0 <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    let to_index = draft
        .tracks
        .iter()
        .position(|track| &track.id == track_id)
        .ok_or_else(|| EditError::missing_track(track_id))?;
    ensure_unlocked(draft.tracks[from_index].attribute)?;
    ensure_unlocked(draft.tracks[to_index].attribute)?;
    super::lane::check(draft, &draft.tracks[to_index], &segment, start)?;

    let mut moved = segment;
    moved.target.start = start;
    // Asked for by name, so this is its row, though the magnet opened it.
    moved.lifted_from = None;
    let packed = super::magnet::packs(draft.config.maintrack_adsorb, &draft.tracks[to_index]);
    if !packed {
        // Clips grouped with it move along by as much once this one is in
        // place, and are held against the row then.
        let before = &draft.tracks[from_index].segments[segment_index];
        let mates = if moved.target.start == before.target.start {
            BTreeSet::new()
        } else {
            super::linkage::group_mates(draft, before)
        };
        if mates.is_empty() {
            ensure_clear(&draft.tracks[to_index], &moved, segment_id)?;
        } else {
            let mut row = draft.tracks[to_index].clone();
            row.segments.retain(|other| !mates.contains(&other.id));
            ensure_clear(&row, &moved, segment_id)?;
        }
    }

    draft.tracks[from_index].segments.remove(segment_index);
    let dest_index = draft
        .tracks
        .iter()
        .position(|track| &track.id == track_id)
        .ok_or_else(|| EditError::missing_track(track_id))?;
    let packed = super::magnet::packs(draft.config.maintrack_adsorb, &draft.tracks[dest_index]);
    let index = super::magnet::insert_at(
        &draft.tracks[dest_index].segments,
        moved.target.start.0,
        packed,
    );
    draft.tracks[dest_index].segments.insert(index, moved);
    Ok(())
}
