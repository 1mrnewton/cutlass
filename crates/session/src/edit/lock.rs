//! Camera tracking (`Request::LockObject`): a video clip's own picture
//! moves so a subject on it holds still on the canvas.
//!
//! The tracking job hands over the subject's corners on the canvas frame by
//! frame, measured with the clip drawn without camera tracking. At each
//! frame the picture is moved, and with Lock object size scaled about the
//! subject, so the subject's middle sits where it was at the anchor. Fit
//! to canvas then zooms every frame by the one amount, about the subject,
//! that keeps the picture's edges off the canvas on the frame that needs it
//! most. Blur canvas puts a blurred copy of the picture behind it, so what
//! the moving picture uncovers is not empty. The place and scale are
//! written as pose keys over the tracked span, thinned to a few, and the
//! path is kept as the clip's `lock_object` record, so changing a choice
//! plans the keys again without tracking again.
//!
//! The clip's own turn is left alone. The fit assumes an upright picture: a
//! turned clip may show a corner.

use cutlass_model::{
    Draft, LOCK_OBJECT, LockWith, MaterialId, MaterialRef, Micros, POSE_KEYS, RawMaterial, Segment,
    SegmentId, TrackPath, TrackType, clip_at, put_key,
};
use serde_json::{Map, Value, json};

use super::follow::{
    PLACE_TOLERANCE, SCALE_TOLERANCE, check_path, nearest, path_rows, span, target_poses, thin,
};
use super::{EditError, ensure_unlocked, locate};

/// How blurred Blur canvas's copy is, as a share of the short side: the
/// background picker's second strength.
pub const LOCK_BLUR: f64 = 0.05;

/// The most Fit to canvas zooms in. A subject that leaves the picture
/// would need more; the edge shows there instead.
pub const MAX_FIT_ZOOM: f64 = 8.0;

/// The pose keys camera tracking writes: place and both scales.
const LOCK_KEYS: [&str; 4] = [POSE_KEYS[0], POSE_KEYS[1], POSE_KEYS[3], POSE_KEYS[4]];

/// One `LockObject` request's parts.
pub struct LockAsk<'a> {
    pub segment_id: &'a SegmentId,
    pub lock_id: &'a MaterialId,
    pub anchor: Micros,
    pub path: &'a TrackPath,
    /// Half the clip's picture across and up on the canvas at scale 1, in
    /// canvas halves.
    pub picture: (f64, f64),
    pub with: LockWith,
    pub canvas_id: &'a MaterialId,
}

/// Hold the subject along `path` still on the canvas by moving clip
/// `segment_id`'s picture. Any camera tracking the clip had is replaced,
/// and its Auto reframe goes.
pub fn lock(draft: &mut Draft, ask: &LockAsk<'_>) -> Result<(), EditError> {
    let path = ask.path;
    check_path(path)?;
    let (t, s) = locate(draft, ask.segment_id)?;
    ensure_unlocked(draft.tracks[t].attribute)?;
    let segment = &draft.tracks[t].segments[s];
    let movie = matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Video(video)) if video.kind != "photo"
    );
    if draft.tracks[t].kind != TrackType::Video || !movie {
        return Err(EditError::NotVideo);
    }
    let (first, last) = span(path);
    let (start, end) = (segment.target.start, segment.target.end());
    if first.0 < start.0 || last.0 > end.0 || !(first.0..=last.0).contains(&ask.anchor.0) {
        return Err(EditError::Track);
    }
    let picture = ask.picture;
    if !(picture.0.is_finite() && picture.1.is_finite() && picture.0 > 0.0 && picture.1 > 0.0) {
        return Err(EditError::Track);
    }
    let fresh = ask.lock_id;
    let replaced = lock_record(draft, segment).map(|raw| raw.id.clone());
    if fresh.is_empty()
        || (draft.materials.get(fresh.as_str()).is_some() && replaced.as_ref() != Some(fresh))
    {
        return Err(EditError::duplicate_material(fresh.as_str()));
    }
    let canvas = (
        f64::from(draft.canvas_config.width),
        f64::from(draft.canvas_config.height),
    );
    if !(canvas.0 > 0.0 && canvas.1 > 0.0) {
        return Err(EditError::CanvasSize);
    }
    let poses = target_poses(path, canvas).ok_or(EditError::Track)?;
    // What an earlier lock wrote goes first, so the plan starts from the
    // clip's own pose.
    let had_canvas = match replaced {
        Some(_) => drop_lock(draft, ask.segment_id, false)?,
        None => None,
    };
    let (t, s) = locate(draft, ask.segment_id)?;
    let graphs = draft.keyframe_graph_list.clone();
    let segment = &draft.tracks[t].segments[s];
    let anchor = nearest(path, ask.anchor);
    let at = poses[anchor];
    let (hw, hh) = (canvas.0 / 2.0, canvas.1 / 2.0);
    // Where the subject's middle stays, in canvas halves.
    let still = (at.middle.0 / hw, at.middle.1 / hh);

    // A frame's own pose and how much the picture grows against the subject.
    struct Frame {
        offset: i64,
        place: (f64, f64),
        scale: (f64, f64),
        middle: (f64, f64),
        grow: f64,
    }
    let mut frames = Vec::with_capacity(path.samples.len());
    for (sample, pose) in path.samples.iter().zip(&poses) {
        if sample.time.0 < start.0 || sample.time.0 >= end.0 {
            continue;
        }
        let (clip, uniform) =
            clip_at(segment, &graphs, sample.time).ok_or(EditError::KeysUnread)?;
        let scale = if uniform.on {
            (uniform.value, uniform.value)
        } else {
            (clip.scale.x, clip.scale.y)
        };
        let grow = if ask.with.keep_size {
            at.size / pose.size
        } else {
            1.0
        };
        frames.push(Frame {
            offset: sample.time.0 - start.0,
            place: (clip.transform.x, clip.transform.y),
            scale,
            middle: (pose.middle.0 / hw, pose.middle.1 / hh),
            grow,
        });
    }
    if frames.is_empty() {
        return Err(EditError::Track);
    }
    // Where the picture sits at `zoom`: moved and scaled about the subject
    // so the subject's middle is at `still`.
    let placed = |frame: &Frame, zoom: f64| {
        let k = zoom * frame.grow;
        (
            (
                still.0 - k * (frame.middle.0 - frame.place.0),
                still.1 - k * (frame.middle.1 - frame.place.1),
            ),
            (frame.scale.0 * k, frame.scale.1 * k),
        )
    };
    let zoom = if ask.with.fit {
        frames
            .iter()
            .map(|frame| fit_zoom(|zoom| placed(frame, zoom), picture))
            .fold(1.0, f64::max)
    } else {
        1.0
    };
    let rows: Vec<(i64, [f64; 4])> = frames
        .iter()
        .map(|frame| {
            let (place, scale) = placed(frame, zoom);
            (frame.offset, [place.0, place.1, scale.0, scale.1])
        })
        .collect();
    if rows
        .iter()
        .any(|(_, values)| values.iter().any(|v| !v.is_finite()))
    {
        return Err(EditError::Track);
    }
    let anchor_offset = path.samples[anchor].time.0 - start.0;
    let segment = &mut draft.tracks[t].segments[s];
    key_lock(segment, &rows, anchor_offset);

    // The backdrop: kept, added, or taken off again.
    let mut added = had_canvas;
    if ask.with.blur {
        if canvas_of(draft, t, s).is_none() {
            super::canvas::set_letterbox_blur(
                draft,
                ask.segment_id,
                Some(LOCK_BLUR),
                ask.canvas_id,
            )?;
            added = canvas_of(draft, t, s);
        }
    } else if let Some(id) = added.take()
        && canvas_of(draft, t, s).as_ref() == Some(&id)
    {
        super::canvas::set_letterbox_blur(draft, ask.segment_id, None, &id)?;
    }
    // The clip's Auto reframe would cut the moved picture again.
    if draft
        .materials
        .get(draft.tracks[t].segments[s].material_id.as_str())
        .is_some_and(|m| matches!(m, MaterialRef::Video(video) if video.reframe().is_some()))
    {
        super::enhance::set_reframe(
            draft,
            ask.segment_id,
            "",
            cutlass_model::Reframe::DEFAULT,
            cutlass_model::Reframe::DEFAULT,
        )?;
    }
    let segment = &mut draft.tracks[t].segments[s];
    segment.extra_material_refs.push(fresh.clone());
    draft
        .materials
        .lock_objects
        .push(record(fresh, ask, (first, last), zoom, added.as_ref()));
    Ok(())
}

/// The least zoom, from 1 to [`MAX_FIT_ZOOM`], at which a picture `placed`
/// at that zoom covers the canvas, `picture` being its half size at a
/// scale of one. Covering only grows with the zoom while the subject is on
/// the picture, so halving finds it.
fn fit_zoom(placed: impl Fn(f64) -> ((f64, f64), (f64, f64)), picture: (f64, f64)) -> f64 {
    let covers = |zoom: f64| {
        let (place, scale) = placed(zoom);
        let half = (picture.0 * scale.0.abs(), picture.1 * scale.1.abs());
        // A hair of slack, so a picture that just covers is not zoomed.
        place.0.abs() + 1.0 <= half.0 + 1e-9 && place.1.abs() + 1.0 <= half.1 + 1e-9
    };
    if covers(1.0) {
        return 1.0;
    }
    if !covers(MAX_FIT_ZOOM) {
        return MAX_FIT_ZOOM;
    }
    let (mut low, mut high) = (1.0, MAX_FIT_ZOOM);
    for _ in 0..48 {
        let middle = (low + high) / 2.0;
        if covers(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    high
}

/// Key `rows` (offset, x, y, scale x, scale y) on the clip, thinned per
/// value and always keyed at the anchor, in place of the pose keys inside
/// the rows' span.
fn key_lock(segment: &mut Segment, rows: &[(i64, [f64; 4])], anchor: i64) {
    let tolerances = [
        PLACE_TOLERANCE,
        PLACE_TOLERANCE,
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
    if let Some(i) = rows.iter().position(|row| row.0 == anchor) {
        keep[i] = true;
    }
    let (from, to) = (
        rows.first().map_or(0, |row| row.0),
        rows.last().map_or(0, |row| row.0),
    );
    clear_keys(segment, from, to);
    for ((time, values), _) in rows.iter().zip(&keep).filter(|(_, keep)| **keep) {
        for (property, value) in LOCK_KEYS.iter().zip(values) {
            put_key(segment, property, Micros(*time), *value);
        }
    }
}

/// Take the place and scale keys off `segment` from offset `from` to `to`.
fn clear_keys(segment: &mut Segment, from: i64, to: i64) {
    for group in &mut segment.common_keyframes {
        if LOCK_KEYS.contains(&group.property_type.as_str()) || group.property_type == "KFTypeScale"
        {
            group
                .keyframe_list
                .retain(|key| key.time_offset.0 < from || key.time_offset.0 > to);
        }
    }
    segment
        .common_keyframes
        .retain(|group| !group.keyframe_list.is_empty());
}

fn canvas_of(draft: &Draft, t: usize, s: usize) -> Option<MaterialId> {
    draft.tracks[t].segments[s]
        .extra_material_refs
        .iter()
        .find(|id| {
            matches!(
                draft.materials.get(id.as_str()),
                Some(MaterialRef::Canvas(_))
            )
        })
        .cloned()
}

/// The `lock_object` record `segment` lists.
#[must_use]
pub fn lock_record<'a>(draft: &'a Draft, segment: &Segment) -> Option<&'a RawMaterial> {
    draft
        .materials
        .lock_objects
        .iter()
        .find(|raw| raw.kind == LOCK_OBJECT && segment.extra_material_refs.contains(&raw.id))
}

fn record(
    id: &MaterialId,
    ask: &LockAsk<'_>,
    (first, last): (Micros, Micros),
    zoom: f64,
    canvas: Option<&MaterialId>,
) -> RawMaterial {
    let mut fields = Map::new();
    fields.insert("segment_id".into(), json!(ask.segment_id.as_str()));
    fields.insert("locked_enable".into(), json!(true));
    fields.insert("adjust_fit".into(), json!(ask.with.fit));
    fields.insert("adjust_size".into(), json!(ask.with.keep_size));
    fields.insert("adjust_blur".into(), json!(ask.with.blur));
    fields.insert("anchor".into(), json!(ask.anchor.0));
    fields.insert(
        "locked_time_range".into(),
        json!({ "start": first.0, "duration": last.0 - first.0 }),
    );
    fields.insert("picture".into(), json!([ask.picture.0, ask.picture.1]));
    fields.insert("zoom".into(), json!(zoom));
    if let Some(canvas) = canvas {
        fields.insert("canvas".into(), json!(canvas.as_str()));
    }
    fields.insert("tracker_type".into(), json!(ask.path.mode.tracker_type()));
    fields.insert("path".into(), path_rows(ask.path));
    RawMaterial {
        id: id.clone(),
        kind: LOCK_OBJECT.to_owned(),
        fields,
    }
}

/// Stop camera tracking on clip `id`: its keys over the locked span, its
/// record and the backdrop it added go.
pub fn unlock(draft: &mut Draft, id: &SegmentId) -> Result<(), EditError> {
    let (t, _) = locate(draft, id)?;
    ensure_unlocked(draft.tracks[t].attribute)?;
    drop_lock(draft, id, true).map(|_| ())
}

/// Take clip `id`'s lock off: its keys and record, and with `canvas` the
/// backdrop it added. Gives that backdrop's id when it is left on.
fn drop_lock(
    draft: &mut Draft,
    id: &SegmentId,
    canvas: bool,
) -> Result<Option<MaterialId>, EditError> {
    let (t, s) = locate(draft, id)?;
    let record = lock_record(draft, &draft.tracks[t].segments[s])
        .ok_or(EditError::Track)?
        .clone();
    let range = record
        .fields
        .get("locked_time_range")
        .ok_or(EditError::Track)?;
    let first = range
        .get("start")
        .and_then(Value::as_i64)
        .ok_or(EditError::Track)?;
    let length = range
        .get("duration")
        .and_then(Value::as_i64)
        .ok_or(EditError::Track)?;
    let added = record
        .fields
        .get("canvas")
        .and_then(Value::as_str)
        .map(MaterialId::new);
    let segment = &mut draft.tracks[t].segments[s];
    let start = segment.target.start.0;
    clear_keys(segment, first - start, first + length - start);
    segment.extra_material_refs.retain(|r| r != &record.id);
    // The other half of a split clip lists the same record.
    if super::own::users(draft, &record.id) == 0 {
        draft
            .materials
            .lock_objects
            .retain(|raw| raw.id != record.id);
    }
    match added {
        Some(added) if canvas_of(draft, t, s).as_ref() == Some(&added) => {
            if canvas {
                super::canvas::set_letterbox_blur(draft, id, None, &added)?;
                Ok(None)
            } else {
                Ok(Some(added))
            }
        }
        _ => Ok(None),
    }
}

/// Take clip `id`'s camera tracking off, backdrop and all, when it has
/// any.
pub(super) fn drop_camera_tracking(draft: &mut Draft, id: &SegmentId) -> Result<(), EditError> {
    let (t, s) = locate(draft, id)?;
    if lock_record(draft, &draft.tracks[t].segments[s]).is_none() {
        return Ok(());
    }
    drop_lock(draft, id, true).map(|_| ())
}

/// `draft` with clip `id`'s camera tracking taken off: the clip as a new
/// track of it measures the subject. The same draft when it has none.
#[must_use]
pub fn unlocked(draft: &Draft, id: &SegmentId) -> Draft {
    let mut copy = draft.clone();
    if drop_lock(&mut copy, id, true).is_ok() {
        copy
    } else {
        draft.clone()
    }
}

#[cfg(test)]
mod tests;
