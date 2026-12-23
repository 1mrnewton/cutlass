//! A clip an edit carried to before the timeline starts.
//!
//! When a clip moves to the front, by a delete or a trim before it on the
//! packed main row, a reorder, a closed gap or a drag, what is linked to it
//! or grouped with it moves along, and a sound or a title that starts ahead
//! of it has no room there. Such a clip is cut at zero, so what is left
//! plays at the times it did against its picture. Any other edit that would
//! start a clip before zero is refused.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use cutlass_model::{Draft, LinkageSettings, MaterialRef, SegmentId, TrackId};

use super::{EditError, carry, linkage, locate, magnet, trim};

fn packed(draft: &Draft) -> bool {
    let main = draft.tracks.iter().find(|track| track.is_main());
    main.is_some_and(|row| magnet::packs(draft.config.maintrack_adsorb, row))
}

/// Add to `carried` each clip the packed main row just took to before zero:
/// a later request of the same edit may delete the clip that carried it.
pub(super) fn note_carried(
    draft: &Draft,
    settings: &LinkageSettings,
    carried: &mut BTreeSet<SegmentId>,
) {
    if !packed(draft) {
        return;
    }
    let clips = draft.tracks.iter().flat_map(|track| &track.segments);
    for clip in clips.filter(|clip| clip.target.start.0 < 0) {
        if linkage::is_carried(draft, &clip.id, settings) {
            carried.insert(clip.id.clone());
        }
    }
}

/// Start the clips `ids`, which an edit left before zero, at zero. Refused
/// when no other clip carried them there, now or, as `carried` has it, at an
/// earlier request of the edit.
pub(super) fn start_at_zero(
    draft: &mut Draft,
    ids: &BTreeSet<SegmentId>,
    carried: &BTreeSet<SegmentId>,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    let packed = packed(draft);
    // Grouped with the carried clip and wholly ahead of it: nothing of such
    // a clip would be left, so it stops at zero whole.
    let mut ahead: BTreeMap<TrackId, Vec<(SegmentId, i64)>> = BTreeMap::new();
    for id in ids {
        let (track_index, segment_index) = locate(draft, id)?;
        let track = &draft.tracks[track_index];
        let segment = &track.segments[segment_index];
        // A compound made of a clip an older build left there keeps all of
        // it inside.
        let compound = matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Draft(_))
        );
        if !compound && !carried.contains(id) && !linkage::is_carried(draft, id, settings) {
            return Err(EditError::BeforeZero);
        }
        let next = if segment.target.end().0 > 0 {
            trim::from_zero(draft, segment)?
        } else if packed {
            let clips = ahead.entry(track.id.clone()).or_default();
            clips.push((id.clone(), segment.target.start.0));
            continue;
        } else {
            let mut whole = segment.clone();
            whole.target.start.0 = 0;
            super::ensure_clear(track, &whole, id).map_err(|_| EditError::BeforeZero)?;
            whole
        };
        draft.tracks[track_index].segments[segment_index] = next;
    }
    stop_whole(draft, &ahead)
}

/// Stop the clips of each row in `ahead` at zero, those behind the first as
/// far from it as they were, on the rows opened over it too. A drop or a
/// delete on the packed main row is what was asked for, so one with no room
/// there goes to a row that has it.
fn stop_whole(
    draft: &mut Draft,
    ahead: &BTreeMap<TrackId, Vec<(SegmentId, i64)>>,
) -> Result<(), EditError> {
    if ahead.is_empty() {
        return Ok(());
    }
    let mut moved: HashMap<SegmentId, (u8, i64)> = HashMap::new();
    let mut at = 0;
    while at < draft.tracks.len() {
        let rows = at..at + carry::stack(&draft.tracks[at..]);
        at = rows.end;
        let rows = &mut draft.tracks[rows];
        let clips: BTreeMap<SegmentId, i64> = (rows.iter())
            .filter_map(|track| ahead.get(&track.id))
            .flatten()
            .cloned()
            .collect();
        let Some(first) = clips.values().min() else {
            continue;
        };
        let by = first.checked_neg().ok_or(EditError::BeforeZero)?;
        for track in rows {
            for segment in &mut track.segments {
                if clips.contains_key(&segment.id) {
                    let start = segment.target.start.0.checked_add(by);
                    segment.target.start.0 = start.ok_or(EditError::BeforeZero)?;
                    moved.insert(segment.id.clone(), (2, by));
                }
            }
            track.segments.sort_by_key(|segment| segment.target.start.0);
        }
    }
    // The rows were laid out for these places, so what lies over what here is
    // as it was before the edit.
    let was = linkage::segments_of(draft);
    carry::settle(draft, &was, &moved)
}
