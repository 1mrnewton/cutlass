//! The rows a phone draws, and the clip edits it sends.
//!
//! Rows follow the editor's lanes: file order, an empty ordinary track left
//! out, and main kept when it is empty. A split keeps a frame on each side.

use std::collections::HashMap;
use std::path::Path;

use cutlass_editor::{
    GestureError, Lane, MoveGesture, MovePlan, Pointer, RowGroup, SnapTable, Snapping,
    TimelineScale, TrimGesture, lanes, plan_move, plan_move_between, plan_move_between_with,
    plan_move_with, row_group, row_off, trim_gesture, trim_gesture_with,
};
use cutlass_model::{MaterialRef, Segment, TrackAttribute, TrackType};
use cutlass_session::{Draft, Micros, Request, SegmentId, TrackId, TrimEdge};

use crate::error::FfiError;
use crate::media::{fresh, ids};

/// One clip on a row.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneClip {
    pub id: SegmentId,
    /// The file name, the text, or the segment id.
    pub name: String,
    pub start: Micros,
    pub duration: Micros,
    /// Linear gain: 1 is unity and 0 is silence.
    pub volume: f64,
    /// Constant speed: 2 plays twice as fast.
    pub speed: f64,
    /// Where its beats land on the timeline, earliest first.
    pub beats: Vec<Micros>,
}

/// One row, top first.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneLane {
    pub track_id: TrackId,
    pub kind: TrackType,
    pub main: bool,
    /// The kind of row it is grouped with: `None` for main and a row no
    /// group takes.
    pub group: Option<RowGroup>,
    pub locked: bool,
    /// Its clips are not heard.
    pub muted: bool,
    /// Turned off from its icon: not seen or heard, as its kind is turned
    /// off (see [`cutlass_editor::off_bits`]).
    pub off: bool,
    pub clips: Vec<PhoneClip>,
}

/// The rows of `draft`, top first.
#[must_use]
pub fn phone_lanes(draft: &Draft) -> Vec<PhoneLane> {
    let mut beats: HashMap<SegmentId, Vec<Micros>> = HashMap::new();
    for beat in cutlass_model::visible_beats(draft) {
        beats.entry(beat.segment_id).or_default().push(beat.time);
    }
    let materials = draft.materials.by_id();
    lanes(draft)
        .into_iter()
        .filter_map(|lane| {
            let track = draft.tracks.get(lane.track_index)?;
            let group = row_group(&lane.kind, lane.main);
            Some(PhoneLane {
                group,
                track_id: lane.track_id,
                kind: lane.kind,
                main: lane.main,
                locked: track.attribute.contains(TrackAttribute::LOCK),
                muted: track.attribute.contains(TrackAttribute::MUTE),
                off: row_off(group, track.attribute),
                clips: track
                    .segments
                    .iter()
                    .map(|segment| PhoneClip {
                        id: segment.id.clone(),
                        name: name_with(
                            draft,
                            segment,
                            materials.get(segment.material_id.as_str()).copied(),
                        ),
                        start: segment.target.start,
                        duration: segment.target.duration,
                        volume: segment.volume,
                        speed: segment.speed,
                        beats: beats.get(&segment.id).cloned().unwrap_or_default(),
                    })
                    .collect(),
            })
        })
        .collect()
}

pub(crate) fn clip_name(draft: &Draft, segment: &Segment) -> String {
    let material = draft.materials.get(segment.material_id.as_str());
    name_with(draft, segment, material)
}

/// The name of `segment`, which shows `material`.
fn name_with(draft: &Draft, segment: &Segment, material: Option<MaterialRef<'_>>) -> String {
    let file = |path: &str| {
        Path::new(path).file_name().map_or_else(
            || path.to_owned(),
            |name| name.to_string_lossy().into_owned(),
        )
    };
    match material {
        // A sticker from the shelf shows its own name, not its file's.
        Some(MaterialRef::Video(video)) if !video.path.is_empty() => {
            if let Some(name) = cutlass_stickers::own_name_of_stored(&video.path) {
                return name;
            }
            let name = file(&video.path);
            cutlass_stickers::sticker_of_file(&name).map_or(name, |sticker| sticker.name.to_owned())
        }
        Some(MaterialRef::Audio(audio)) if !audio.path.is_empty() => file(&audio.path),
        Some(MaterialRef::Text(text)) if text.words().is_some_and(|words| !words.is_empty()) => {
            text.words().unwrap_or_default().into_owned()
        }
        Some(MaterialRef::VideoEffect(effect)) if !effect.name.is_empty() => effect.name.clone(),
        // A template says how many of its clips are still to be replaced;
        // a compound clip shows its name.
        Some(MaterialRef::Draft(inner)) => {
            match cutlass_editor::template_badge(draft, &segment.id) {
                Some(badge) if !inner.name.is_empty() => format!("{} · {badge}", inner.name),
                Some(badge) => badge,
                None if !inner.name.is_empty() => inner.name.clone(),
                None => segment.id.as_str().to_owned(),
            }
        }
        Some(MaterialRef::Shape(shape)) if !shape.name.is_empty() => shape.name.clone(),
        // A filter carries its name; an adjustment layer has none.
        Some(MaterialRef::Effect(effect)) if !effect.name.is_empty() => effect.name.clone(),
        Some(MaterialRef::Effect(effect)) if effect.kind == cutlass_effects::ADJUSTMENT => {
            "Adjustment".to_owned()
        }
        _ => segment.id.as_str().to_owned(),
    }
}

/// The split request for `segment_id` at `at`, and the right piece's id.
///
/// Each piece keeps at least one frame at the draft rate.
pub(crate) fn split_request(
    draft: &Draft,
    segment_id: &SegmentId,
    at: Micros,
) -> Result<(Request, SegmentId), FfiError> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
        .ok_or_else(|| refused("the clip is not on the timeline"))?;
    let margin = draft
        .frame_rate()
        .and_then(|rate| rate.frame_start(1))
        .map_or(1, |time| time.0.max(1));
    let start = segment.target.start.0;
    let end = segment.target.end().0;
    if at.0 < start.saturating_add(margin) || at.0 > end.saturating_sub(margin) {
        return Err(refused("split is not available there"));
    }
    let right_id = SegmentId::new(fresh(&ids(draft), "seg"));
    Ok((
        Request::Split {
            segment_id: segment_id.clone(),
            at,
            right_id: right_id.clone(),
        },
        right_id,
    ))
}

/// Where a dragged clip lands, in the phone's own words: a row, a start,
/// and how near a cut, the playhead, or the timeline's start must be to pull
/// it there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drag {
    pub row: u32,
    pub time: Micros,
    pub snap: Micros,
    pub playhead: Micros,
}

/// What a drag's `row` names: that row, or the gap above it (the row count
/// is the gap under the last row). Rows count from the top, as
/// [`phone_lanes`] lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spot {
    On,
    Between,
}

/// Where a held clip would land: on row `row`, or in a new row opened in the
/// gap above row `row` when `opens` is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Landing {
    pub row: u32,
    pub opens: bool,
}

/// The requests for `segment_id` dropped at `drag`, and where it starts.
///
/// This is the desktop's planner. On a row, the clip lands on that row, or
/// the nearest row above of its kind, or a new row of its kind when both
/// are taken. In a gap, it opens a row there when its kind may sit there
/// and otherwise lands on the nearest row. A new row is inserted in the same
/// undo step. A drop off the rows is refused.
pub(crate) fn move_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    drag: Drag,
    spot: Spot,
) -> Result<(Vec<Request>, Micros), FfiError> {
    let new_track = TrackId::new(fresh(&ids(draft), "track"));
    let moves = plan(draft, segment_id, drag, spot)?.into_moves(segment_id, new_track);
    let start = moves
        .iter()
        .find(|plan| &plan.segment_id == segment_id)
        .map(|plan| plan.start)
        .ok_or_else(|| refused("the clip was dropped off the rows"))?;
    Ok((cutlass_editor::move_requests(draft, &moves), start))
}

/// Where `segment_id` would land if let go at `drag`, without writing the
/// draft. `None` when the drop would miss the rows.
#[cfg(test)]
pub(crate) fn landing(
    draft: &Draft,
    segment_id: &SegmentId,
    drag: Drag,
    spot: Spot,
) -> Result<Option<Landing>, FfiError> {
    let plan = plan(draft, segment_id, drag, spot)?;
    Ok(landing_of(&lanes(draft), plan))
}

/// The one of `rows` a planned drop lands on, as the phone counts them.
fn landing_of(rows: &[Lane], plan: MovePlan) -> Option<Landing> {
    let row_of = |index: usize| u32::try_from(index).unwrap_or(u32::MAX);
    match plan {
        MovePlan::Miss => None,
        MovePlan::Moves(moves) => moves
            .first()
            .and_then(|lead| rows.iter().position(|row| row.track_id == lead.track_id))
            .map(|row| Landing {
                row: row_of(row),
                opens: false,
            }),
        MovePlan::NewLane { lane, .. } => Some(Landing {
            row: row_of(
                rows.iter()
                    .filter(|row| row.track_index < lane.index)
                    .count(),
            ),
            opens: true,
        }),
    }
}

fn plan(
    draft: &Draft,
    segment_id: &SegmentId,
    drag: Drag,
    spot: Spot,
) -> Result<MovePlan, FfiError> {
    let gesture = move_drag(segment_id, drag);
    match spot {
        Spot::On => plan_move(draft, &gesture, &[]),
        Spot::Between => plan_move_between(draft, &gesture, drag.row as usize, &[]),
    }
    .map_err(gesture_refused)
}

fn move_drag(segment_id: &SegmentId, drag: Drag) -> MoveGesture {
    MoveGesture {
        segment_id: segment_id.clone(),
        pointer: Pointer {
            x: drag.time.0.max(0) as f64,
            y: f64::from(drag.row) + 0.5,
        },
        scale: UNIT,
        playhead: drag.playhead,
        snap_threshold: drag.snap,
    }
}

/// The trim request for the `start` or end edge of `segment_id` dragged to
/// `drag.time`, and where the edge lands.
///
/// The edge may snap, stays inside the clip's media, and stops at its
/// neighbor on the row. A trim leaves the clip at least one frame.
pub(crate) fn trim_request(
    draft: &Draft,
    segment_id: &SegmentId,
    start: bool,
    drag: Drag,
) -> Result<(Request, Micros), FfiError> {
    let plan = trim_gesture(draft, &trim_drag(segment_id, start, drag)).map_err(gesture_refused)?;
    Ok((plan.request(), plan.time))
}

fn trim_drag(segment_id: &SegmentId, start: bool, drag: Drag) -> TrimGesture {
    TrimGesture {
        segment_id: segment_id.clone(),
        edge: if start {
            TrimEdge::Start
        } else {
            TrimEdge::End
        },
        pointer: Pointer {
            x: drag.time.0 as f64,
            y: 0.0,
        },
        scale: UNIT,
        playhead: drag.playhead,
        snap_threshold: drag.snap,
    }
}

/// Where a dragged clip or edge sits under the finger, and the time of the
/// snap line it is pulled to, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapLook {
    /// A moved clip's start, or a trimmed edge's time.
    pub time: Micros,
    /// Where the snap line goes: the target the clip or edge lined up with.
    pub line: Option<Micros>,
}

/// A drag's snapping, worked out on a copy of the draft taken when the drag
/// began, so the phone asks it on every finger move without waiting on the
/// editor. It gives the snap and the landing the drop gives, so the clip
/// sits where it will land. The snap targets and the rows are worked out
/// once: they do not change while the clip is held.
#[derive(Clone, Debug)]
pub struct DragSnap {
    draft: Draft,
    rows: Vec<Lane>,
    targets: SnapTable,
    segment_id: SegmentId,
    /// `None` moves the whole clip; `Some(true)` trims its start edge.
    edge: Option<bool>,
    duration: Micros,
    snap: Micros,
}

impl DragSnap {
    /// Snapping for moving `segment_id`, or for trimming its `edge`, within
    /// `snap` of a target.
    pub fn new(
        draft: &Draft,
        segment_id: &SegmentId,
        edge: Option<bool>,
        snap: Micros,
    ) -> Result<Self, FfiError> {
        let duration = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == segment_id)
            .map(|segment| segment.target.duration)
            .ok_or_else(|| refused("the clip is not on the timeline"))?;
        Ok(Self {
            draft: draft.clone(),
            rows: lanes(draft),
            targets: SnapTable::new(draft, Some(segment_id)),
            segment_id: segment_id.clone(),
            edge,
            duration,
            snap,
        })
    }

    /// Where the clip starts, or the edge sits, with the finger at `time`
    /// and the playhead at `playhead`.
    #[must_use]
    pub fn at(&self, time: Micros, playhead: Micros) -> SnapLook {
        match self.edge {
            None => {
                let time = Micros(time.0.max(0));
                self.targets
                    .span(time, self.duration, playhead, self.snap)
                    .map_or(SnapLook { time, line: None }, |(start, line)| SnapLook {
                        time: start,
                        line: Some(line),
                    })
            }
            Some(start) => {
                let drag = Drag {
                    row: 0,
                    time,
                    snap: self.snap,
                    playhead,
                };
                let gesture = trim_drag(&self.segment_id, start, drag);
                match trim_gesture_with(&self.draft, &gesture, &self.targets) {
                    Ok(plan) => SnapLook {
                        time: plan.time,
                        line: plan.snapped.then_some(plan.time),
                    },
                    Err(_) => SnapLook { time, line: None },
                }
            }
        }
    }

    /// Where the clip would land if let go at `drag`, on the draft the drag
    /// began on: a row, or a new row opened in a gap. `None` when it would
    /// miss the rows.
    pub fn landing(&self, drag: Drag, spot: Spot) -> Result<Option<Landing>, FfiError> {
        let gesture = move_drag(&self.segment_id, drag);
        let plan = match spot {
            Spot::On => plan_move_with(&self.draft, &self.rows, &gesture, &[], &self.targets),
            Spot::Between => plan_move_between_with(
                &self.draft,
                &self.rows,
                &gesture,
                drag.row as usize,
                &[],
                &self.targets,
            ),
        }
        .map_err(gesture_refused)?;
        Ok(landing_of(&self.rows, plan))
    }
}

/// One pixel per microsecond and one pixel per row, so a phone passes times
/// and rows and the gesture's own geometry stays in Rust.
const UNIT: TimelineScale = TimelineScale {
    lane_height: 1.0,
    pixel_size: 1.0,
    empty_lanes: false,
};

fn gesture_refused(error: GestureError) -> FfiError {
    refused(match error {
        GestureError::UnknownSegment => "the clip is not on the timeline",
        GestureError::BadScale => "the time is not on the timeline",
        GestureError::EmptyDuration => "the clip has no length",
    })
}

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}
