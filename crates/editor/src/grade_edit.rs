//! A picture's colour grade as every screen edits it: its HSL, curves and
//! wheels at a moment, and the requests that change one, each keying a
//! keyed setting where the playhead is.

use cutlass_effects::{CurveChannel, Grade, Wheel, WheelSetting};
use cutlass_model::{Draft, MaterialId, Micros, Segment, SegmentId};
use cutlass_session::Request;

use crate::key_here;

fn segment<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Option<&'a Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
}

/// Clip `segment_id`'s curves, wheels and HSL, each keyed setting as it
/// plays at `time`. `None` when the clip is gone.
#[must_use]
pub fn clip_grade(draft: &Draft, segment_id: &SegmentId, time: Micros) -> Option<Grade> {
    let segment = segment(draft, segment_id)?;
    Some(cutlass_effects::keyed_grade(
        cutlass_effects::segment_grade(draft, segment),
        segment,
        &draft.keyframe_graph_list,
        time,
    ))
}

/// The requests that set HSL colour `color` (0 red to 7 magenta) on clip
/// `segment_id` to hue, saturation and lightness `values`, each -1 to 1,
/// keying at `time` each changed part that is keyed.
#[must_use]
pub fn hsl_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    color: u8,
    values: [f64; 3],
    material_id: MaterialId,
) -> Vec<Request> {
    let now = clip_grade(draft, segment_id, time);
    let [hue, saturation, lightness] = values;
    let mut requests = vec![Request::SetHsl {
        segment_id: segment_id.clone(),
        material_id,
        color,
        hue,
        saturation,
        lightness,
    }];
    for (part, value) in values.into_iter().enumerate() {
        let was = now
            .as_ref()
            .and_then(|grade| grade.hsl.get(usize::from(color)))
            .and_then(|values| values.get(part))
            .map(|was| f64::from(*was));
        if was.is_some_and(|was| (was - value).abs() > 1e-6)
            && let Some(key) = key_here(
                draft,
                segment_id,
                time,
                cutlass_effects::hsl_keys(usize::from(color), part),
                &[value],
            )
        {
            requests.push(key);
        }
    }
    requests
}

/// The request that sets curve `channel` on clip `segment_id` to `points`,
/// each `(x, y)` from 0 to 1; no points is the straight line.
#[must_use]
pub fn curve_request(
    segment_id: &SegmentId,
    channel: CurveChannel,
    points: &[(f32, f32)],
    material_id: MaterialId,
) -> Request {
    Request::SetCurve {
        segment_id: segment_id.clone(),
        material_id,
        channel: channel.key().to_owned(),
        points: points
            .iter()
            .map(|(x, y)| [f64::from(*x), f64::from(*y)])
            .collect(),
    }
}

/// The requests that set colour wheel `wheel` on clip `segment_id` to
/// `setting`, held to its range, keying at `time` the puck or ring when it
/// changed and is keyed.
#[must_use]
pub fn wheel_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    wheel: Wheel,
    setting: WheelSetting,
    material_id: MaterialId,
) -> Vec<Request> {
    let setting = setting.held();
    let now = clip_grade(draft, segment_id, time).map(|grade| grade.wheel(wheel));
    let mut requests = vec![Request::SetWheel {
        segment_id: segment_id.clone(),
        material_id,
        wheel: wheel.key().to_owned(),
        x: f64::from(setting.x),
        y: f64::from(setting.y),
        luma: f64::from(setting.luma),
    }];
    if let Some(now) = now {
        if (now.x, now.y) != (setting.x, setting.y)
            && let Some(key) = key_here(
                draft,
                segment_id,
                time,
                wheel.puck_keys(),
                &[f64::from(setting.x), f64::from(setting.y)],
            )
        {
            requests.push(key);
        }
        if now.luma != setting.luma
            && let Some(key) = key_here(
                draft,
                segment_id,
                time,
                wheel.luma_keys(),
                &[f64::from(setting.luma)],
            )
        {
            requests.push(key);
        }
    }
    requests
}

/// A stored curve's points as an editor shows them: the straight line's
/// two ends when it has fewer than two.
#[must_use]
pub fn grade_curve_points(stored: &[(f32, f32)]) -> Vec<(f32, f32)> {
    if stored.len() < 2 {
        vec![(0.0, 0.0), (1.0, 1.0)]
    } else {
        stored.to_vec()
    }
}

/// Add `point`, held to 0 to 1, to `points` in x order and give where it
/// went; `None` when the curve holds as many as it can.
pub fn grade_add_point(points: &mut Vec<(f32, f32)>, point: (f32, f32)) -> Option<usize> {
    if points.len() >= cutlass_effects::MAX_CURVE_POINTS {
        return None;
    }
    let point = (point.0.clamp(0.0, 1.0), point.1.clamp(0.0, 1.0));
    let at = points.partition_point(|other| other.0 < point.0);
    points.insert(at, point);
    Some(at)
}

/// Move point `at` to `point`, held to 0 to 1 and kept between its
/// neighbours.
pub fn grade_move_point(points: &mut [(f32, f32)], at: usize, point: (f32, f32)) {
    if at >= points.len() {
        return;
    }
    let low = if at == 0 {
        0.0
    } else {
        points[at - 1].0 + 0.01
    };
    let high = if at + 1 == points.len() {
        1.0
    } else {
        points[at + 1].0 - 0.01
    };
    points[at] = (point.0.clamp(low, high.max(low)), point.1.clamp(0.0, 1.0));
}

/// Take point `at` off, keeping at least two. Whether it went.
pub fn grade_remove_point(points: &mut Vec<(f32, f32)>, at: usize) -> bool {
    if points.len() <= 2 || at >= points.len() {
        return false;
    }
    points.remove(at);
    true
}

#[cfg(test)]
mod tests {
    use crate::{grade_add_point, grade_curve_points, grade_move_point, grade_remove_point};

    #[test]
    fn a_curve_point_is_added_in_order_kept_between_neighbours_and_removed_to_two() {
        let mut points = grade_curve_points(&[]);
        assert_eq!(points, [(0.0, 0.0), (1.0, 1.0)]);
        assert_eq!(grade_add_point(&mut points, (0.5, 1.4)), Some(1));
        assert_eq!(points[1], (0.5, 1.0));
        grade_move_point(&mut points, 1, (2.0, 0.3));
        assert_eq!(points[1], (0.99, 0.3));
        grade_move_point(&mut points, 0, (0.5, 0.2));
        assert!(points[0].0 <= points[1].0 - 0.01 + 1e-6);
        assert!(grade_remove_point(&mut points, 1));
        assert!(!grade_remove_point(&mut points, 0));
        while grade_add_point(&mut points, (0.3, 0.3)).is_some() {}
        assert_eq!(points.len(), cutlass_effects::MAX_CURVE_POINTS);
    }
}
