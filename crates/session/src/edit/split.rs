use cutlass_model::{
    Draft, MaterialId, MaterialRef, Micros, Segment, SegmentId, TimeRange, blend_window,
};

use crate::edit::locate;
use crate::edit::speed::{curve_points, map_timeline_to_source, timeline_speed};

use super::{EditError, ensure_unlocked};

/// Split one segment. The right piece keeps a transition that ended at the old cut.
pub fn split(
    draft: &mut Draft,
    segment_id: &SegmentId,
    at: Micros,
    right_id: &SegmentId,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    if right_id.is_empty()
        || draft
            .tracks
            .iter()
            .any(|track| track.segments.iter().any(|segment| &segment.id == right_id))
    {
        return Err(EditError::duplicate_segment(right_id.as_str()));
    }
    if in_window(&windows(draft, track_index), at) {
        return Err(EditError::TransitionWindow);
    }
    cut_at(draft, track_index, segment_index, at, right_id)
}

/// [`split`] for a clip already found on a row that is not locked, at a
/// time no transition covers, with an id no clip has.
pub(super) fn cut_at(
    draft: &mut Draft,
    track_index: usize,
    segment_index: usize,
    at: Micros,
    right_id: &SegmentId,
) -> Result<(), EditError> {
    let current = draft.tracks[track_index].segments[segment_index].clone();
    let start = current.target.start.0;
    let end = start
        .checked_add(current.target.duration.0)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    let left_duration =
        at.0.checked_sub(start)
            .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    let right_duration = end
        .checked_sub(at.0)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    if left_duration <= 0 || right_duration <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    let speed = timeline_speed(draft, &current);
    let backward = current.plays_backward(&draft.materials);
    let mut left = current.clone();
    let mut right = current.clone();
    right.id = right_id.clone();
    left.target.duration = Micros(left_duration);
    right.target.start = at;
    right.target.duration = Micros(right_duration);
    cutlass_model::shift_keys(&mut right, -left_duration);
    let curve = curve_points(draft, &current);
    let curve_cut = match &curve {
        Some((_, points)) => {
            let share = left_duration as f64 / current.target.duration.0 as f64;
            let cut = cutlass_model::split_curve(points, share).map_err(EditError::Speed)?;
            split_curve_source(&mut left, &mut right, &current, cut.0, backward)?;
            Some(cut)
        }
        None => {
            split_source(&mut left, &mut right, &current, speed, backward)?;
            None
        }
    };
    super::mark::split_time_marks(draft, &mut left, &mut right, left_duration, right_id)?;
    super::beat::split_beats(draft, &mut left, &mut right, right_id)?;
    let transitions = transition_ids(draft, &current);
    left.extra_material_refs
        .retain(|material_id| !transitions.iter().any(|id| id == material_id));
    draft.tracks[track_index].segments[segment_index] = left;
    draft.tracks[track_index]
        .segments
        .insert(segment_index + 1, right);
    if let (Some((speed_id, _)), Some((_, before, after))) = (curve, curve_cut) {
        // Each half plays its own stretch of the curve.
        let right_speed = super::own::own(draft, track_index, segment_index + 1, &speed_id)?;
        let left_speed = super::own::own(draft, track_index, segment_index, &speed_id)?;
        for (id, points) in [(left_speed, before), (right_speed, after)] {
            if let Some(curve) = draft
                .materials
                .speeds
                .iter_mut()
                .find(|speed| speed.id == id)
                .and_then(|speed| speed.curve_speed.as_mut())
            {
                curve.speed_points = points;
            }
        }
    }
    Ok(())
}

/// Cut the source where a curve has played the share `x` of it.
fn split_curve_source(
    left: &mut Segment,
    right: &mut Segment,
    original: &Segment,
    x: f64,
    backward: bool,
) -> Result<(), EditError> {
    let Some(source) = original.source_range.clone() else {
        return Ok(());
    };
    let left_source = (source.duration.0 as f64 * x).round() as i64;
    let right_source = source.duration.0 - left_source;
    if left_source <= 0 || right_source <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    share_source(left, right, &source, left_source, right_source, backward)
}

fn split_source(
    left: &mut Segment,
    right: &mut Segment,
    original: &Segment,
    speed: f64,
    backward: bool,
) -> Result<(), EditError> {
    let Some(source) = original.source_range.clone() else {
        return Ok(());
    };
    let left_source = map_timeline_to_source(left.target.duration.0, speed)?;
    let right_source = map_timeline_to_source(right.target.duration.0, speed)?;
    if left_source <= 0 || right_source <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    share_source(left, right, &source, left_source, right_source, backward)
}

/// Give each piece the stretch of `source` it was playing. A clip that
/// plays `backward` meets the end of its source first, so its left piece
/// takes the end.
fn share_source(
    left: &mut Segment,
    right: &mut Segment,
    source: &TimeRange,
    left_source: i64,
    right_source: i64,
    backward: bool,
) -> Result<(), EditError> {
    let overflow = EditError::Range(cutlass_model::RangeError::EndOverflow);
    let start = source.start.0;
    let (left_start, right_start) = if backward {
        // From the source's own end, so a rounded length leaves the left
        // piece on the frame the clip started on.
        let end = start.checked_add(source.duration.0);
        let left_start = end.and_then(|end| end.checked_sub(left_source));
        (left_start.ok_or(overflow)?, start)
    } else {
        (start, start.checked_add(left_source).ok_or(overflow)?)
    };
    left.source_range = Some(TimeRange::new(left_start, left_source));
    right.source_range = Some(TimeRange::new(right_start, right_source));
    Ok(())
}

/// The stretches of a row its transitions blend over.
pub(super) fn windows(draft: &Draft, track_index: usize) -> Vec<(Micros, Micros)> {
    let mut windows = Vec::new();
    for segment in &draft.tracks[track_index].segments {
        let Some(cut) = segment
            .target
            .start
            .0
            .checked_add(segment.target.duration.0)
        else {
            continue;
        };
        for material_id in &segment.extra_material_refs {
            if let Some(MaterialRef::Transition(transition)) =
                draft.materials.get(material_id.as_str())
            {
                windows.extend(blend_window(
                    Micros(cut),
                    transition.duration,
                    transition.is_overlap,
                ));
            }
        }
    }
    windows
}

/// Whether `at` is inside one of `windows`.
pub(super) fn in_window(windows: &[(Micros, Micros)], at: Micros) -> bool {
    windows
        .iter()
        .any(|(start, end)| at.0 >= start.0 && at.0 < end.0)
}

fn transition_ids(draft: &Draft, segment: &Segment) -> Vec<MaterialId> {
    segment
        .extra_material_refs
        .iter()
        .filter(|material_id| {
            matches!(
                draft.materials.get(material_id.as_str()),
                Some(MaterialRef::Transition(_))
            )
        })
        .cloned()
        .collect()
}
