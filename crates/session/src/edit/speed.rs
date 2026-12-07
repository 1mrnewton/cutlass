use cutlass_model::{
    ConstantSpeedError, CurveSpeed, Draft, MaterialId, MaterialSpeed, Micros, Segment, SegmentId,
    SpeedMode, SpeedPoint,
};

use super::locate;
use super::{EditError, ensure_unlocked};

/// Timeline microseconds become source microseconds at `speed`.
///
/// One timeline microsecond covers `speed` source microseconds. The product
/// rounds to the nearest microsecond, the same rounding as
/// [`cutlass_model::constant_target_duration`].
pub(crate) fn map_timeline_to_source(delta: i64, speed: f64) -> Result<i64, EditError> {
    if !speed.is_finite() || speed <= 0.0 {
        return Err(EditError::Speed(ConstantSpeedError::NonPositiveSpeed));
    }
    if delta == 0 {
        return Ok(0);
    }
    if delta.unsigned_abs() > (1_u64 << 53) {
        return Err(EditError::Speed(ConstantSpeedError::Unrepresentable));
    }
    let mapped = (delta as f64) * speed;
    let mapped = mapped.round();
    if !(mapped.is_finite() && mapped > i64::MIN as f64 && mapped < i64::MAX as f64) {
        return Err(EditError::Speed(ConstantSpeedError::Unrepresentable));
    }
    Ok(mapped as i64)
}

/// Constant speed, or `1 / factor` when a curve with at least two points is in force.
pub(crate) fn timeline_speed(draft: &Draft, segment: &Segment) -> f64 {
    curve_equivalent(draft, segment).unwrap_or(segment.speed)
}

/// The curve-speed material in force on `segment`, and its points.
pub(crate) fn curve_points(
    draft: &Draft,
    segment: &Segment,
) -> Option<(MaterialId, Vec<SpeedPoint>)> {
    let material = segment.extra_material_refs.iter().find_map(|material_id| {
        draft
            .materials
            .speeds
            .iter()
            .find(|speed| &speed.id == material_id && speed.mode == SpeedMode::Curve)
    })?;
    let points = material.curve_speed.as_ref()?.speed_points.clone();
    cutlass_model::curve_speed_factor(&points).ok()?;
    Some((material.id.clone(), points))
}

fn curve_equivalent(draft: &Draft, segment: &Segment) -> Option<f64> {
    let material = segment.extra_material_refs.iter().find_map(|material_id| {
        draft
            .materials
            .speeds
            .iter()
            .find(|speed| &speed.id == material_id && speed.mode == SpeedMode::Curve)
    })?;
    let points = material.curve_speed.as_ref()?.speed_points.as_slice();
    let factor = cutlass_model::curve_speed_factor(points).ok()?;
    if !factor.is_finite() || factor <= 0.0 {
        return None;
    }
    Some(1.0 / factor)
}

pub fn set_curve_speed(
    draft: &mut Draft,
    segment_id: &SegmentId,
    speed_id: &MaterialId,
    points: &[SpeedPoint],
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    if let Err(error) = cutlass_model::curve_speed_factor(points)
        && error != ConstantSpeedError::TooFewPoints
    {
        return Err(EditError::Speed(error));
    }
    let current = draft.tracks[track_index].segments[segment_index].clone();
    let mut next = current.clone();
    // Taking a curve away plays the clip at normal speed again: its speed
    // number held the curve's mean, so the speed it had before is gone.
    let removing = cutlass_model::curve_speed_factor(points).is_err()
        && curve_points(draft, &current).is_some();
    if removing {
        next.speed = 1.0;
    }
    if let Some(source) = next.source_range.clone() {
        next.target.duration = match cutlass_model::curve_target_duration(source.duration, points) {
            Ok(duration) => duration,
            Err(ConstantSpeedError::TooFewPoints) => {
                cutlass_model::constant_target_duration(source.duration, next.speed)
                    .map_err(EditError::Speed)?
            }
            Err(error) => return Err(EditError::Speed(error)),
        };
    }
    if next.target.duration.0 <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    if !super::magnet::packs(draft.config.maintrack_adsorb, &draft.tracks[track_index]) {
        ensure_clear(&draft.tracks[track_index], &next, segment_id)?;
    }
    // The format stores a curve's mean speed as its speed, on the clip and
    // beside the points; a curve too short to play keeps the number it has.
    if let Ok(mean) = cutlass_model::curve_mean_speed(points) {
        next.speed = mean;
    }
    draft.tracks[track_index].segments[segment_index] = next;
    write_curve(draft, track_index, segment_index, speed_id, points)
}

fn write_curve(
    draft: &mut Draft,
    track_index: usize,
    segment_index: usize,
    speed_id: &MaterialId,
    points: &[SpeedPoint],
) -> Result<(), EditError> {
    let refs = draft.tracks[track_index].segments[segment_index]
        .extra_material_refs
        .clone();
    let segment_speed = draft.tracks[track_index].segments[segment_index].speed;
    if let Some(index) = draft
        .materials
        .speeds
        .iter()
        .position(|speed| refs.iter().any(|material_id| material_id == &speed.id))
    {
        // A copy or a split points at the same curve; the others keep theirs.
        let shared = draft.materials.speeds[index].id.clone();
        let own = super::own::own(draft, track_index, segment_index, &shared)?;
        let material = draft
            .materials
            .speeds
            .iter_mut()
            .find(|speed| speed.id == own)
            .ok_or(EditError::MissingMaterial)?;
        material.mode = SpeedMode::Curve;
        material.speed = cutlass_model::curve_mean_speed(points).unwrap_or(segment_speed);
        let curve = material.curve_speed.get_or_insert_with(CurveSpeed::default);
        curve.speed_points = points.to_vec();
        return Ok(());
    }
    if speed_id.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    if draft
        .materials
        .speeds
        .iter()
        .any(|speed| &speed.id == speed_id)
    {
        return Err(EditError::duplicate_material(speed_id.as_str()));
    }
    let speed_number = draft.tracks[track_index].segments[segment_index].speed;
    draft.materials.speeds.push(MaterialSpeed {
        id: speed_id.clone(),
        mode: SpeedMode::Curve,
        speed: speed_number,
        curve_speed: Some(CurveSpeed {
            speed_points: points.to_vec(),
            ..CurveSpeed::default()
        }),
        ..MaterialSpeed::default()
    });
    draft.tracks[track_index].segments[segment_index]
        .extra_material_refs
        .push(speed_id.clone());
    Ok(())
}

pub fn set_constant_speed(
    draft: &mut Draft,
    segment_id: &SegmentId,
    speed: f64,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let current = draft.tracks[track_index].segments[segment_index].clone();
    let mut next = current.clone();
    if let Some(source) = next.source_range.clone() {
        next.target.duration = cutlass_model::constant_target_duration(source.duration, speed)
            .map_err(EditError::Speed)?;
    } else if let Err(error) = cutlass_model::constant_target_duration(Micros(1), speed) {
        return Err(EditError::Speed(error));
    }
    if next.target.duration.0 <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    next.speed = speed;
    if !super::magnet::packs(draft.config.maintrack_adsorb, &draft.tracks[track_index]) {
        ensure_clear(&draft.tracks[track_index], &next, segment_id)?;
    }
    let refs = next.extra_material_refs.clone();
    draft.tracks[track_index].segments[segment_index] = next;
    for material_id in refs {
        if !draft
            .materials
            .speeds
            .iter()
            .any(|kept| kept.id == material_id)
        {
            continue;
        }
        let material_id = super::own::own(draft, track_index, segment_index, &material_id)?;
        if let Some(material) = draft
            .materials
            .speeds
            .iter_mut()
            .find(|material| material.id == material_id)
        {
            material.mode = SpeedMode::Normal;
            material.speed = speed;
        }
    }
    Ok(())
}

/// Let the clip's pitch follow its speed, or keep it.
pub fn set_change_pitch(
    draft: &mut Draft,
    segment_id: &SegmentId,
    on: bool,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    draft.tracks[track_index].segments[segment_index].is_tone_modify = on;
    Ok(())
}

/// [`super::ensure_clear`] for a span a speed change made, which must
/// still have a length.
fn ensure_clear(
    track: &cutlass_model::Track,
    candidate: &Segment,
    ignore: &SegmentId,
) -> Result<(), EditError> {
    if candidate.target.duration.0 <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    super::ensure_clear(track, candidate, ignore)
}
