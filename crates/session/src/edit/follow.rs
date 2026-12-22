//! Clips that follow a tracked target (`Request::Track`).
//!
//! The tracking job hands over the target's corners on the canvas frame by
//! frame. Each follower keeps its offset from the target as it is at the
//! anchor time: its place turns and scales about the target's middle as the
//! target turns and grows, and its own turn and scale change by the same
//! amounts. The poses are thinned to a few keys, and the path is kept as a
//! `video_tracking` record that each follower lists. A clip's mask can
//! follow instead, from the path in that clip's own frame.

use cutlass_effects::{COLOR_MASK, MASK, Mask, MaskShape, clip_aspect};
use cutlass_model::{
    Draft, FollowWith, MASK_KEYS, MaterialId, MaterialRef, Micros, POSE_KEYS, RawMaterial, Segment,
    SegmentId, TrackPath, TrackType, VIDEO_TRACKING, clip_at, mask_key, put_key,
};

use crate::TrackedMask;
use serde_json::{Map, Value, json};

use super::{EditError, ensure_unlocked, locate, masks as mask_list};

/// The most frames a path may hold: an hour at 60 frames a second.
pub const MAX_TRACK_SAMPLES: usize = 216_000;

/// The farthest a corner may be from the canvas middle, in canvas halves.
const MAX_REACH: f64 = 1_000.0;

/// How far a thinned key path may stray from the frame-by-frame one:
/// 0.004 canvas halves for place (about two pixels on a 1080p canvas),
/// half a degree, half a percent of scale. A real track jitters by about
/// that much from frame to frame, so a tighter path keys every frame.
pub(super) const PLACE_TOLERANCE: f64 = 0.004;
const TURN_TOLERANCE: f64 = 0.5;
pub(super) const SCALE_TOLERANCE: f64 = 0.005;

/// One `Track` request's parts.
pub struct TrackAsk<'a> {
    pub target: &'a SegmentId,
    pub followers: &'a [SegmentId],
    pub masks: &'a [TrackedMask],
    pub tracking_id: &'a MaterialId,
    pub anchor: Micros,
    pub path: &'a TrackPath,
    pub with: FollowWith,
}

/// Make `followers` follow `target` along `path`, each keeping its offset
/// from the target at `anchor` (grown with it as `with` says), and keep the
/// path as the `video_tracking` record `tracking_id`. Each of `masks` is a
/// clip's mask that follows instead, with the path in that clip's own
/// frame.
pub fn track(draft: &mut Draft, ask: &TrackAsk<'_>) -> Result<(), EditError> {
    let TrackAsk {
        target,
        followers,
        masks,
        tracking_id,
        anchor,
        path,
        with,
    } = *ask;
    check_path(path)?;
    for tracked in masks {
        check_path(&tracked.path)?;
    }
    let (track_index, segment_index) = locate(draft, target)?;
    let target_segment = &draft.tracks[track_index].segments[segment_index];
    if draft.tracks[track_index].kind != TrackType::Video
        || !matches!(
            draft.materials.get(target_segment.material_id.as_str()),
            Some(MaterialRef::Video(_))
        )
    {
        return Err(EditError::NotVideo);
    }
    let (first, last) = span(path);
    let target_range = target_segment.target.clone();
    if first.0 < target_range.start.0 || last.0 > target_range.end().0 {
        return Err(EditError::Track);
    }
    if !(first.0..=last.0).contains(&anchor.0) {
        return Err(EditError::Track);
    }
    if tracking_id.is_empty() || draft.materials.get(tracking_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(tracking_id.as_str()));
    }
    let canvas = (
        f64::from(draft.canvas_config.width),
        f64::from(draft.canvas_config.height),
    );
    if !(canvas.0 > 0.0 && canvas.1 > 0.0) {
        return Err(EditError::CanvasSize);
    }
    let poses = target_poses(path, canvas).ok_or(EditError::Track)?;
    let anchor_index = nearest(path, anchor);

    let mut placed = Vec::with_capacity(followers.len());
    for (i, id) in followers.iter().enumerate() {
        if id == target || followers[..i].contains(id) {
            return Err(EditError::Track);
        }
        let (t, s) = locate(draft, id)?;
        let track = &draft.tracks[t];
        ensure_unlocked(track.attribute)?;
        if !matches!(
            track.kind,
            TrackType::Video | TrackType::Sticker | TrackType::Text
        ) {
            return Err(EditError::Track);
        }
        let range = track.segments[s].target.clone();
        if range.end().0 <= first.0 || range.start.0 > last.0 {
            return Err(EditError::Track);
        }
        placed.push((t, s));
    }
    for (i, tracked) in masks.iter().enumerate() {
        let id = &tracked.segment_id;
        let same = |other: &TrackedMask| {
            other.segment_id == *id && other.index == tracked.index && other.color == tracked.color
        };
        if followers.contains(id) || masks[..i].iter().any(same) {
            return Err(EditError::Track);
        }
        let (t, s) = locate(draft, id)?;
        let track = &draft.tracks[t];
        ensure_unlocked(track.attribute)?;
        let takes = if tracked.color {
            matches!(
                track.kind,
                TrackType::Video | TrackType::Sticker | TrackType::Adjust | TrackType::Effect
            )
        } else {
            matches!(track.kind, TrackType::Video | TrackType::Sticker)
        };
        if !takes {
            return Err(EditError::Track);
        }
        let range = track.segments[s].target.clone();
        if range.end().0 <= first.0 || range.start.0 > last.0 {
            return Err(EditError::Track);
        }
    }
    if placed.is_empty() && masks.is_empty() {
        return Err(EditError::Track);
    }

    let graphs = draft.keyframe_graph_list.clone();
    for &(t, s) in &placed {
        let segment = &mut draft.tracks[t].segments[s];
        follow(segment, &graphs, path, &poses, anchor_index, canvas, with)?;
        list_record(segment, &draft.materials.video_trackings, tracking_id);
    }
    let mut followed = Vec::with_capacity(masks.len());
    for (index, tracked) in masks.iter().enumerate() {
        let mask_id = MaterialId::new(format!("{}-mask-{index}", tracking_id.as_str()));
        let record_id = follow_mask(draft, tracked, anchor, &mask_id)?;
        let (t, s) = locate(draft, &tracked.segment_id)?;
        let segment = &mut draft.tracks[t].segments[s];
        list_record(segment, &draft.materials.video_trackings, tracking_id);
        followed.push((&tracked.segment_id, record_id));
    }
    draft.materials.video_trackings.push(record(
        tracking_id,
        target,
        anchor,
        path,
        &followed,
        with,
    ));
    // A record no clip lists any more goes.
    let listed: Vec<MaterialId> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .flat_map(|segment| segment.extra_material_refs.iter().cloned())
        .collect();
    draft
        .materials
        .video_trackings
        .retain(|raw| listed.contains(&raw.id));
    Ok(())
}

/// List `tracking_id` on `segment`, in place of any tracking it listed.
fn list_record(segment: &mut Segment, trackings: &[RawMaterial], tracking_id: &MaterialId) {
    segment
        .extra_material_refs
        .retain(|id| !trackings.iter().any(|raw| &raw.id == id));
    segment.extra_material_refs.push(tracking_id.clone());
}

/// The target's box in one frame of a clip's own frame: its middle, its
/// turn in degrees (unwrapped), and half its width and height, all in the
/// units the mask that follows it is turned in.
#[derive(Clone, Copy, Debug)]
struct BoxPose {
    middle: (f64, f64),
    turn: f64,
    half: (f64, f64),
}

/// The box in each frame of `path`, its clip half `across` wide and `up`
/// tall ([`Mask::halves`]), so a box turned on a clip that is not square
/// keeps its size and its turn is the one seen.
fn box_poses(path: &TrackPath, (across, up): (f64, f64)) -> Option<Vec<BoxPose>> {
    let mut poses: Vec<BoxPose> = Vec::with_capacity(path.samples.len());
    let length = |a: (f64, f64), b: (f64, f64)| (b.0 - a.0).hypot(b.1 - a.1);
    for sample in &path.samples {
        let c = sample.corners.map(|(x, y)| (x * across, y * up));
        let middle = (
            c.iter().map(|p| p.0).sum::<f64>() / 4.0,
            c.iter().map(|p| p.1).sum::<f64>() / 4.0,
        );
        let across = (
            (c[1].0 - c[0].0) + (c[2].0 - c[3].0),
            (c[1].1 - c[0].1) + (c[2].1 - c[3].1),
        );
        let half = (
            (length(c[0], c[1]) + length(c[3], c[2])) / 4.0,
            (length(c[0], c[3]) + length(c[1], c[2])) / 4.0,
        );
        if !(half.0 > 0.0 && half.1 > 0.0 && half.0.is_finite() && half.1.is_finite()) {
            return None;
        }
        let mut turn = across.1.atan2(across.0).to_degrees();
        if let Some(before) = poses.last() {
            turn = before.turn + (turn - before.turn + 180.0).rem_euclid(360.0) - 180.0;
        }
        poses.push(BoxPose { middle, turn, half });
    }
    Some(poses)
}

/// Key `tracked`'s mask along its path, the target's box in the clip's
/// own frame, keeping the mask's place, size and turn relative to the box
/// at `anchor`. A clip with no mask of the kind gets a rectangle the size
/// of the box, stored as `mask_id`. Gives the mask's record.
fn follow_mask(
    draft: &mut Draft,
    tracked: &TrackedMask,
    anchor: Micros,
    mask_id: &MaterialId,
) -> Result<MaterialId, EditError> {
    let (id, clip_path) = (&tracked.segment_id, &tracked.path);
    let kind = if tracked.color { COLOR_MASK } else { MASK };
    let (t, s) = locate(draft, id)?;
    let segment = &draft.tracks[t].segments[s];
    let (start, end) = (segment.target.start, segment.target.end());
    let anchor_time = anchor
        .0
        .clamp(start.0, end.0.saturating_sub(1).max(start.0));
    let records = mask_list::records(draft, segment, kind);
    let existing = match records.get(tracked.index) {
        Some(record) => {
            let listed = cutlass_effects::listed_masks(draft, segment, kind)
                .into_iter()
                .find(|listed| listed.id == *record)
                .ok_or(EditError::Track)?;
            Some((
                record.clone(),
                listed.at(segment, &draft.keyframe_graph_list, Micros(anchor_time)),
            ))
        }
        None if records.is_empty() && tracked.index == 0 => None,
        None => return Err(EditError::MaskList),
    };
    let shape = existing
        .as_ref()
        .map_or_else(|| Mask::new(MaskShape::Rectangle), |(_, mask)| *mask);
    let (across, up) = shape.halves(clip_aspect(draft, segment, Micros(anchor_time)));
    let (across, up) = (f64::from(across), f64::from(up));
    let poses = box_poses(clip_path, (across, up)).ok_or(EditError::Track)?;
    let at = poses[nearest(clip_path, anchor)];
    #[allow(clippy::cast_possible_truncation)]
    let (record, base) = match existing {
        Some(found) => found,
        None => {
            let base = Mask {
                x: (at.middle.0 / across) as f32,
                y: (at.middle.1 / up) as f32,
                width: (at.half.0 / across) as f32,
                height: (at.half.1 / up) as f32,
                rotation: at.turn as f32,
                ..shape
            };
            mask_list::add_mask(draft, id, mask_id, &base, None, tracked.color)?;
            (mask_id.clone(), base)
        }
    };
    let key_record = mask_list::key_record(kind, tracked.index, record.as_str());
    // The mask's middle in the box's own turned, unit frame at the anchor.
    let (sin0, cos0) = at.turn.to_radians().sin_cos();
    let (dx, dy) = (
        f64::from(base.x) * across - at.middle.0,
        f64::from(base.y) * up - at.middle.1,
    );
    let local = (
        (cos0 * dx + sin0 * dy) / at.half.0,
        (-sin0 * dx + cos0 * dy) / at.half.1,
    );
    let segment = &mut draft.tracks[t].segments[s];
    let mut rows: Vec<(i64, [f64; 5])> = Vec::new();
    for (sample, pose) in clip_path.samples.iter().zip(&poses) {
        if sample.time.0 < start.0 || sample.time.0 >= end.0 {
            continue;
        }
        let (sin, cos) = pose.turn.to_radians().sin_cos();
        let (u, v) = (local.0 * pose.half.0, local.1 * pose.half.1);
        rows.push((
            sample.time.0 - start.0,
            [
                (pose.middle.0 + cos * u - sin * v) / across,
                (pose.middle.1 + sin * u + cos * v) / up,
                f64::from(base.width) * pose.half.0 / at.half.0,
                f64::from(base.height) * pose.half.1 / at.half.1,
                f64::from(base.rotation) + pose.turn - at.turn,
            ],
        ));
    }
    let names: Vec<String> = MASK_KEYS[..5]
        .iter()
        .map(|name| mask_key(name, key_record))
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let tolerances = [
        PLACE_TOLERANCE,
        PLACE_TOLERANCE,
        PLACE_TOLERANCE,
        PLACE_TOLERANCE,
        TURN_TOLERANCE,
    ];
    key_rows(segment, &rows, &names, &tolerances, anchor_time - start.0)?;
    Ok(record)
}

/// Key `rows` (offset and values) on `names`, thinned per value within
/// `tolerances` and always keyed at `anchor`, replacing those keys inside
/// the rows' span.
fn key_rows(
    segment: &mut Segment,
    rows: &[(i64, [f64; 5])],
    names: &[&str],
    tolerances: &[f64; 5],
    anchor: i64,
) -> Result<(), EditError> {
    if rows.is_empty()
        || rows
            .iter()
            .any(|(_, values)| values.iter().any(|v| !v.is_finite()))
    {
        return Err(EditError::Track);
    }
    let mut keep = vec![false; rows.len()];
    for (channel, tolerance) in tolerances.iter().enumerate() {
        let points: Vec<(f64, f64)> = rows
            .iter()
            .map(|(time, values)| (*time as f64, values[channel]))
            .collect();
        for i in thin(&points, *tolerance) {
            keep[i] = true;
        }
    }
    if let Some(i) = rows.iter().position(|row| row.0 == anchor) {
        keep[i] = true;
    }
    let (from, to) = (
        rows.first().map_or(0, |row| row.0),
        rows.last().map_or(0, |row| row.0),
    );
    for group in &mut segment.common_keyframes {
        if names.contains(&group.property_type.as_str()) {
            group
                .keyframe_list
                .retain(|key| key.time_offset.0 < from || key.time_offset.0 > to);
        }
    }
    segment
        .common_keyframes
        .retain(|group| !group.keyframe_list.is_empty());
    for ((time, values), _) in rows.iter().zip(&keep).filter(|(_, keep)| **keep) {
        for (property, value) in names.iter().zip(values) {
            put_key(segment, property, Micros(*time), *value);
        }
    }
    Ok(())
}

pub(super) fn check_path(path: &TrackPath) -> Result<(), EditError> {
    let samples = &path.samples;
    if samples.len() < 2 || samples.len() > MAX_TRACK_SAMPLES {
        return Err(EditError::Track);
    }
    let in_order = samples
        .windows(2)
        .all(|pair| pair[0].time.0 < pair[1].time.0);
    let finite = samples.iter().all(|sample| {
        sample.corners.iter().all(|&(x, y)| {
            x.is_finite() && y.is_finite() && x.abs() <= MAX_REACH && y.abs() <= MAX_REACH
        })
    });
    if !in_order || !finite {
        return Err(EditError::Track);
    }
    Ok(())
}

pub(super) fn span(path: &TrackPath) -> (Micros, Micros) {
    let first = path.samples.first().map_or(Micros(0), |s| s.time);
    let last = path.samples.last().map_or(Micros(0), |s| s.time);
    (first, last)
}

/// The sample whose time is nearest `time`.
pub(super) fn nearest(path: &TrackPath, time: Micros) -> usize {
    path.samples
        .iter()
        .enumerate()
        .min_by_key(|(_, sample)| sample.time.0.abs_diff(time.0))
        .map_or(0, |(i, _)| i)
}

/// The target's pose in one frame, in canvas pixels with y up.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pose {
    pub(super) middle: (f64, f64),
    /// Radians, counterclockwise, unwrapped so neighbours never jump a turn.
    pub(super) turn: f64,
    pub(super) size: f64,
}

/// The target's pose in each frame, or `None` when a target has no size.
pub(super) fn target_poses(path: &TrackPath, canvas: (f64, f64)) -> Option<Vec<Pose>> {
    let (hw, hh) = (canvas.0 / 2.0, canvas.1 / 2.0);
    let mut poses: Vec<Pose> = Vec::with_capacity(path.samples.len());
    for sample in &path.samples {
        let c = sample.corners.map(|(x, y)| (x * hw, y * hh));
        let middle = (
            c.iter().map(|p| p.0).sum::<f64>() / 4.0,
            c.iter().map(|p| p.1).sum::<f64>() / 4.0,
        );
        // The direction of the top and bottom edges together, so a tilt
        // that narrows one edge does not read as a turn.
        let across = (
            (c[1].0 - c[0].0) + (c[2].0 - c[3].0),
            (c[1].1 - c[0].1) + (c[2].1 - c[3].1),
        );
        let mut twice = 0.0;
        for i in 0..4 {
            let (a, b) = (c[i], c[(i + 1) % 4]);
            twice += a.0 * b.1 - b.0 * a.1;
        }
        let size = (twice / 2.0).abs().sqrt();
        if !(size > 0.0 && size.is_finite()) || across == (0.0, 0.0) {
            return None;
        }
        let mut turn = across.1.atan2(across.0);
        if let Some(before) = poses.last() {
            let tau = std::f64::consts::TAU;
            turn = before.turn + (turn - before.turn + std::f64::consts::PI).rem_euclid(tau)
                - std::f64::consts::PI;
        }
        poses.push(Pose { middle, turn, size });
    }
    Some(poses)
}

/// Key `segment`'s pose along the path, keeping its offset from the target
/// at `anchor`. Pose keys inside the tracked span are replaced. With
/// `with.scale` off the follower keeps its own size; with `with.distance`
/// off its gap to the target keeps its length as the target grows.
fn follow(
    segment: &mut Segment,
    graphs: &[cutlass_model::KeyframeGraph],
    path: &TrackPath,
    poses: &[Pose],
    anchor: usize,
    canvas: (f64, f64),
    with: FollowWith,
) -> Result<(), EditError> {
    let (hw, hh) = (canvas.0 / 2.0, canvas.1 / 2.0);
    let start = segment.target.start;
    let end = segment.target.end();
    let anchor_time = path.samples[anchor]
        .time
        .0
        .clamp(start.0, end.0.saturating_sub(1).max(start.0));
    let (clip, uniform) =
        clip_at(segment, graphs, Micros(anchor_time)).ok_or(EditError::KeysUnread)?;
    let (scale_x, scale_y) = if uniform.on {
        (uniform.value, uniform.value)
    } else {
        (clip.scale.x, clip.scale.y)
    };
    let at = poses[anchor];
    let place = (clip.transform.x * hw, clip.transform.y * hh);
    let offset = (place.0 - at.middle.0, place.1 - at.middle.1);

    // One row of values a frame: time, x, y, turn, scale x, scale y.
    let mut rows: Vec<(i64, [f64; 5])> = Vec::new();
    for (sample, pose) in path.samples.iter().zip(poses) {
        if sample.time.0 < start.0 || sample.time.0 >= end.0 {
            continue;
        }
        let k = pose.size / at.size;
        let grow = if with.scale { k } else { 1.0 };
        let reach = if with.distance { k } else { 1.0 };
        let turn = pose.turn - at.turn;
        let (sin, cos) = turn.sin_cos();
        let moved = (
            pose.middle.0 + reach * (cos * offset.0 - sin * offset.1),
            pose.middle.1 + reach * (sin * offset.0 + cos * offset.1),
        );
        rows.push((
            sample.time.0 - start.0,
            [
                moved.0 / hw,
                moved.1 / hh,
                clip.rotation + turn.to_degrees(),
                scale_x * grow,
                scale_y * grow,
            ],
        ));
    }
    if rows.is_empty() {
        return Err(EditError::Track);
    }
    if rows
        .iter()
        .any(|(_, values)| values.iter().any(|v| !v.is_finite()))
    {
        return Err(EditError::Track);
    }
    let tolerances = [
        PLACE_TOLERANCE,
        PLACE_TOLERANCE,
        TURN_TOLERANCE,
        SCALE_TOLERANCE,
        SCALE_TOLERANCE,
    ];
    let mut keep = vec![false; rows.len()];
    for (channel, tolerance) in tolerances.iter().enumerate() {
        let points: Vec<(f64, f64)> = rows
            .iter()
            .map(|(time, values)| (*time as f64, values[channel]))
            .collect();
        for i in thin(&points, *tolerance) {
            keep[i] = true;
        }
    }
    // A key at the anchor keeps the follower's own pose there exactly, so
    // tracking again from the same anchor finds the same offset.
    if let Some(i) = rows.iter().position(|row| row.0 == anchor_time - start.0) {
        keep[i] = true;
    }
    let (from, to) = (
        rows.first().map_or(0, |row| row.0),
        rows.last().map_or(0, |row| row.0),
    );
    for group in &mut segment.common_keyframes {
        if POSE_KEYS.contains(&group.property_type.as_str()) || group.property_type == "KFTypeScale"
        {
            group
                .keyframe_list
                .retain(|key| key.time_offset.0 < from || key.time_offset.0 > to);
        }
    }
    segment
        .common_keyframes
        .retain(|group| !group.keyframe_list.is_empty());
    for ((time, values), _) in rows.iter().zip(&keep).filter(|(_, keep)| **keep) {
        for (property, value) in POSE_KEYS.iter().zip(values) {
            put_key(segment, property, Micros(*time), *value);
        }
    }
    Ok(())
}

/// The indices Douglas-Peucker keeps of `points` (time, value), so the
/// straight lines between them stay within `tolerance` of every point.
/// The first and last are always kept.
pub(super) fn thin(points: &[(f64, f64)], tolerance: f64) -> Vec<usize> {
    let Some(last) = points.len().checked_sub(1) else {
        return Vec::new();
    };
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[last] = true;
    let mut spans = vec![(0, last)];
    while let Some((a, b)) = spans.pop() {
        if b <= a + 1 {
            continue;
        }
        let ((ta, va), (tb, vb)) = (points[a], points[b]);
        let mut worst = (0.0, a);
        for (i, &(t, v)) in points.iter().enumerate().take(b).skip(a + 1) {
            let line = if tb > ta {
                va + (vb - va) * (t - ta) / (tb - ta)
            } else {
                va
            };
            let off = (v - line).abs();
            if off > worst.0 {
                worst = (off, i);
            }
        }
        if worst.0 > tolerance {
            keep[worst.1] = true;
            spans.push((a, worst.1));
            spans.push((worst.1, b));
        }
    }
    keep.iter()
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect()
}

/// The `video_tracking` record: the reference editor's fields, the target,
/// and the path inline.
fn record(
    id: &MaterialId,
    target: &SegmentId,
    anchor: Micros,
    path: &TrackPath,
    masks: &[(&SegmentId, MaterialId)],
    with: FollowWith,
) -> RawMaterial {
    let (first, last) = span(path);
    let mut fields = Map::new();
    fields.insert("tracker_type".into(), json!(path.mode.tracker_type()));
    fields.insert("enable_video_tracking".into(), json!(true));
    fields.insert("enable_scale".into(), json!(with.scale));
    fields.insert("enable_relative_distance".into(), json!(with.distance));
    fields.insert(
        "tracking_time_range".into(),
        json!({ "start": first.0, "duration": last.0 - first.0 }),
    );
    fields.insert("segment_id".into(), json!(target.as_str()));
    fields.insert("anchor".into(), json!(anchor.0));
    if !masks.is_empty() {
        let mut ids: Vec<&str> = Vec::new();
        for (id, _) in masks {
            if !ids.contains(&id.as_str()) {
                ids.push(id.as_str());
            }
        }
        fields.insert("masks".into(), json!(ids));
        // Which of each clip's masks follow, by their records.
        let records: Vec<[&str; 2]> = masks
            .iter()
            .map(|(id, record)| [id.as_str(), record.as_str()])
            .collect();
        fields.insert("mask_records".into(), json!(records));
    }
    fields.insert("path".into(), path_rows(path));
    RawMaterial {
        id: id.clone(),
        kind: VIDEO_TRACKING.to_owned(),
        fields,
    }
}

/// A path as a record keeps it: a row a frame of the time and the four
/// corners' x and y.
pub(super) fn path_rows(path: &TrackPath) -> Value {
    Value::Array(
        path.samples
            .iter()
            .map(|sample| {
                let mut row = vec![json!(sample.time.0)];
                for (x, y) in sample.corners {
                    row.push(json!(x));
                    row.push(json!(y));
                }
                Value::Array(row)
            })
            .collect(),
    )
}

/// The key names of clip `id`'s masks that follow `record`, each by the
/// name its mask keys under now. A record from before masks were named
/// had the clip's first clip mask follow.
fn followed_keys(
    draft: &Draft,
    segment: &Segment,
    record: &RawMaterial,
    id: &SegmentId,
) -> Vec<String> {
    let named: Vec<&str> = record
        .fields
        .get("mask_records")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|pair| {
            let pair = pair.as_array()?;
            (pair.first()?.as_str()? == id.as_str()).then_some(pair.get(1)?.as_str()?)
        })
        .collect();
    if named.is_empty() && record.fields.get("mask_records").is_none() {
        return MASK_KEYS[..5]
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
    }
    let mut names = Vec::new();
    for mask in named {
        let Some(MaterialRef::Other(raw)) = draft.materials.get(mask) else {
            continue;
        };
        let records = mask_list::records(draft, segment, &raw.kind);
        let Some(index) = records.iter().position(|other| other.as_str() == mask) else {
            continue;
        };
        let key_record = mask_list::key_record(&raw.kind, index, mask);
        names.extend(MASK_KEYS[..5].iter().map(|name| mask_key(name, key_record)));
    }
    names
}

/// Stop clip `id` following the track it lists. The keys the track wrote
/// inside its span go: the pose keys of a clip that followed by its pose,
/// or the place, size and turn keys of its mask. The clip keeps its own
/// pose and mask, which the track never changed. A record no clip lists
/// any more goes too.
pub fn untrack(draft: &mut Draft, id: &SegmentId) -> Result<(), EditError> {
    let (t, s) = locate(draft, id)?;
    ensure_unlocked(draft.tracks[t].attribute)?;
    let segment = &draft.tracks[t].segments[s];
    let record = draft
        .materials
        .video_trackings
        .iter()
        .find(|raw| raw.kind == VIDEO_TRACKING && segment.extra_material_refs.contains(&raw.id))
        .ok_or(EditError::Track)?;
    let record_id = record.id.clone();
    let range = record
        .fields
        .get("tracking_time_range")
        .ok_or(EditError::Track)?;
    let first = range
        .get("start")
        .and_then(Value::as_i64)
        .ok_or(EditError::Track)?;
    let length = range
        .get("duration")
        .and_then(Value::as_i64)
        .ok_or(EditError::Track)?;
    let by_mask = record
        .fields
        .get("masks")
        .and_then(Value::as_array)
        .is_some_and(|ids| ids.iter().any(|v| v.as_str() == Some(id.as_str())));
    let names: Vec<String> = if by_mask {
        followed_keys(draft, segment, record, id)
    } else {
        [
            POSE_KEYS[0],
            POSE_KEYS[1],
            POSE_KEYS[2],
            POSE_KEYS[3],
            POSE_KEYS[4],
            "KFTypeScale",
        ]
        .map(str::to_owned)
        .to_vec()
    };
    let segment = &mut draft.tracks[t].segments[s];
    let start = segment.target.start.0;
    let (from, to) = (first - start, first + length - start);
    for group in &mut segment.common_keyframes {
        if names.contains(&group.property_type) {
            group
                .keyframe_list
                .retain(|key| key.time_offset.0 < from || key.time_offset.0 > to);
        }
    }
    segment
        .common_keyframes
        .retain(|group| !group.keyframe_list.is_empty());
    segment.extra_material_refs.retain(|r| r != &record_id);
    let listed = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .any(|segment| segment.extra_material_refs.contains(&record_id));
    if listed {
        if let Some(record) = draft
            .materials
            .video_trackings
            .iter_mut()
            .find(|raw| raw.id == record_id)
            && let Some(Value::Array(ids)) = record.fields.get_mut("masks")
        {
            ids.retain(|v| v.as_str() != Some(id.as_str()));
            if ids.is_empty() {
                record.fields.remove("masks");
            }
        }
    } else {
        draft
            .materials
            .video_trackings
            .retain(|raw| raw.id != record_id);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
