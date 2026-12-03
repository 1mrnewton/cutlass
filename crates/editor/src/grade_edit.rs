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
