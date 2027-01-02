use cutlass_model::{
    Draft, MaterialRef, Micros, Segment, SegmentId, SpeedMode, Track, TrackAttribute, TrackId,
    TrackType,
};
use cutlass_session::{Request, TrimEdge};

use crate::act::frame_margin;
use crate::hit::{BadScale, Pointer, TimelineScale, hit_test, lane_at, time_at};
use crate::lane::{Lane, lanes_for};
use crate::snap::{DraftSnap, Snapping, snap_span};

/// Why a gesture could not name a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GestureError {
    /// No segment has this id.
    UnknownSegment,
    /// The pixel size or the lane height cannot map the pointer.
    BadScale,
    /// The media duration is zero or negative, so it cannot occupy a lane.
    EmptyDuration,
}

/// What the drag became. A miss and a new lane do not rewrite the draft.
#[derive(Clone, Debug, PartialEq)]
pub enum GestureOutcome {
    /// One request. The session applies it.
    Edit(Request),
    /// The pointer is outside every lane.
    Miss,
    /// The lane under the pointer and the upper lane of this type are taken.
    /// `start` is the target start, after snap, on the new lane. This crate
    /// does not insert the track.
    NewLane { kind: TrackType, start: Micros },
}

/// Where a segment can land. The draft's tracks are not changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    Lane { track_id: TrackId },
    NewLane { kind: TrackType },
}

/// Where a library drop lands. The draft's tracks are not changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DropOutcome {
    /// `start` is the target start, in microseconds, after snap.
    Place { track_id: TrackId, start: Micros },
    /// The lane under the pointer and the upper lane of this type are taken.
    /// `start` is the target start the new lane would use.
    NewLane { kind: TrackType, start: Micros },
    /// The pointer is outside every lane.
    Miss,
}

/// A drop of library media onto the timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct DropGesture {
    pub kind: TrackType,
    pub duration: Micros,
    pub pointer: Pointer,
    pub scale: TimelineScale,
    pub playhead: Micros,
    /// How far, in microseconds, a snap target may sit from the pointer time.
    pub snap_threshold: Micros,
}

/// A drag of a segment that is already on the draft.
#[derive(Clone, Debug, PartialEq)]
pub struct MoveGesture {
    pub segment_id: SegmentId,
    pub pointer: Pointer,
    pub scale: TimelineScale,
    pub playhead: Micros,
    /// How far, in microseconds, a snap target may sit from the pointer time.
    pub snap_threshold: Micros,
}

/// Turn the drag into one session request.
///
/// Placement tries the lane under the pointer, then the nearest upper lane
/// of the same type, then a new lane. Snap may replace the pointer time.
/// Neither step writes the draft.
pub fn move_gesture(draft: &Draft, gesture: &MoveGesture) -> Result<GestureOutcome, GestureError> {
    let snapping = DraftSnap {
        draft,
        ignore: Some(&gesture.segment_id),
    };
    let rows = lanes_for(draft, gesture.scale.empty_lanes);
    move_gesture_with(draft, &rows, gesture, &snapping)
}

/// [`move_gesture`] with the draft's rows and the snapping given.
pub(crate) fn move_gesture_with(
    draft: &Draft,
    rows: &[Lane],
    gesture: &MoveGesture,
    snapping: &impl Snapping,
) -> Result<GestureOutcome, GestureError> {
    let located = locate(draft, &gesture.segment_id).ok_or(GestureError::UnknownSegment)?;
    let (lane, time) = match lane_at(rows, gesture.scale, gesture.pointer) {
        Ok(Some(hit)) => hit,
        Ok(None) => return Ok(GestureOutcome::Miss),
        Err(BadScale) => return Err(GestureError::BadScale),
    };
    let start = snapping
        .span(
            time,
            located.segment.target.duration,
            gesture.playhead,
            gesture.snap_threshold,
        )
        .map_or(time, |(start, _)| start);
    let placed = placement(
        draft,
        rows,
        lane.row,
        &located.track.kind,
        start,
        located.segment.target.duration,
        &gesture.segment_id,
    );
    Ok(match placed {
        Placement::Lane { track_id } => GestureOutcome::Edit(Request::Move {
            segment_id: gesture.segment_id.clone(),
            track_id,
            start,
        }),
        Placement::NewLane { kind } => GestureOutcome::NewLane { kind, start },
    })
}

/// Turn a library drop into a lane and a start time.
///
/// Placement tries the lane under the pointer, then the nearest upper lane
/// of `kind`, then a new lane. Snap may replace the pointer time. A negative
/// time becomes the start of the timeline. This does not write the draft
/// and does not build the segment.
pub fn drop_gesture(draft: &Draft, gesture: &DropGesture) -> Result<DropOutcome, GestureError> {
    if gesture.duration.0 <= 0 {
        return Err(GestureError::EmptyDuration);
    }
    let hit = match hit_test(draft, gesture.scale, gesture.pointer) {
        Ok(Some(hit)) => hit,
        Ok(None) => return Ok(DropOutcome::Miss),
        Err(BadScale) => return Err(GestureError::BadScale),
    };
    // A library clip has a known length too. Align either end just as
    // when moving the same clip after insertion.
    let snapped = snap_span(
        draft,
        hit.time,
        gesture.duration,
        gesture.playhead,
        gesture.snap_threshold,
        None,
    )
    .map_or(hit.time, |(start, _)| start);
    let start = Micros(snapped.0.max(0));
    let rows = lanes_for(draft, gesture.scale.empty_lanes);
    let placed = placement(
        draft,
        &rows,
        hit.lane.row,
        &gesture.kind,
        start,
        gesture.duration,
        &SegmentId::new(""),
    );
    Ok(match placed {
        Placement::Lane { track_id } => DropOutcome::Place { track_id, start },
        Placement::NewLane { kind } => DropOutcome::NewLane { kind, start },
    })
}

/// An edge drag. `pointer.x` is pixels from time zero. `pointer.y` is unused.
#[derive(Clone, Debug, PartialEq)]
pub struct TrimGesture {
    pub segment_id: SegmentId,
    pub edge: TrimEdge,
    pub pointer: Pointer,
    pub scale: TimelineScale,
    pub playhead: Micros,
    pub snap_threshold: Micros,
}

/// The trim a gesture would apply. The draft is unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrimPlan {
    pub segment_id: SegmentId,
    pub edge: TrimEdge,
    pub time: Micros,
    /// The pointer was pulled to a snap target, and the clamp left that time.
    pub snapped: bool,
}

impl TrimPlan {
    #[must_use]
    pub fn request(&self) -> Request {
        Request::Trim {
            segment_id: self.segment_id.clone(),
            edge: self.edge,
            time: self.time,
        }
    }
}

/// Turn an edge drag into one trim.
///
/// Snap may replace the pointer time. The edge then stays inside the source
/// already on the segment, it stops where the next clip on the lane begins,
/// and it leaves the clip at least one frame ([`frame_margin`]). A curve
/// speed is left for the session to map. This does not write the draft.
pub fn trim_gesture(draft: &Draft, gesture: &TrimGesture) -> Result<TrimPlan, GestureError> {
    let snapping = DraftSnap {
        draft,
        ignore: Some(&gesture.segment_id),
    };
    trim_gesture_with(draft, gesture, &snapping)
}

/// [`trim_gesture`] with the snapping given. It must leave out the trimmed
/// clip and come from this `draft`.
pub fn trim_gesture_with(
    draft: &Draft,
    gesture: &TrimGesture,
    snapping: &impl Snapping,
) -> Result<TrimPlan, GestureError> {
    let located = locate(draft, &gesture.segment_id).ok_or(GestureError::UnknownSegment)?;
    let pointer_time =
        time_at(gesture.scale.pixel_size, gesture.pointer.x).ok_or(GestureError::BadScale)?;
    let snapped_to = snapping
        .nearest(pointer_time, gesture.playhead, gesture.snap_threshold)
        .map(|target| target.time);
    let chosen = snapped_to.unwrap_or(pointer_time);
    let time = clamp_trim(draft, located.track, located.segment, gesture.edge, chosen);
    Ok(TrimPlan {
        segment_id: gesture.segment_id.clone(),
        edge: gesture.edge,
        time,
        snapped: snapped_to.is_some_and(|snapped| snapped == time && snapped != pointer_time),
    })
}

fn clamp_trim(
    draft: &Draft,
    track: &Track,
    segment: &Segment,
    edge: TrimEdge,
    time: Micros,
) -> Micros {
    let start = segment.target.start.0;
    let end = segment.target.end().0;
    // A trim leaves what a cut may leave. A clip already shorter than that
    // keeps its length, so holding its edge does not lengthen it.
    let least = frame_margin(draft).0.min(segment.target.duration.0).max(1);
    let mut time = time.0;
    let window = media_window(draft, segment);
    if let Some((earliest, latest)) = window {
        match edge {
            TrimEdge::Start => time = time.max(earliest),
            TrimEdge::End => time = time.min(latest),
        }
    }
    let packed = magnet_packs(draft, track);
    match edge {
        TrimEdge::Start => {
            if !packed && let Some(limit) = previous_end(track, segment) {
                time = time.max(limit);
            }
            // On a packed row the start may reach before 0 or the clip
            // before: the session keeps the clip's place and the row packs
            // again, so the first clip can show earlier footage. Only the
            // footage bounds it, so without a known window it stays at 0.
            if !packed || window.is_none() {
                time = time.max(0);
            }
            time = time.min(end.saturating_sub(least));
        }
        TrimEdge::End => {
            if !packed && let Some(limit) = next_start(track, segment) {
                time = time.min(limit);
            }
            time = time.max(start.saturating_add(least));
        }
    }
    Micros(time)
}

/// Earliest timeline start and latest timeline end the source can show.
///
/// The start cannot reveal media before the source origin, and may land
/// before 0, which only a packed row allows. The end cannot pass the
/// material. A clip played backward has the two the other way
/// round. A missing source, a missing duration, or a curve
/// leaves both edges to the caller.
pub(crate) fn media_window(draft: &Draft, segment: &Segment) -> Option<(i64, i64)> {
    let source = segment.source_range.as_ref()?;
    let speed = constant_speed(draft, segment)?;
    let material = material_limit(draft, segment)?;
    let start = segment.target.start.0;
    let end = segment.target.end().0;
    if segment.plays_backward(&draft.materials) {
        // How long the clip can be with one edge held: its start grows
        // into the material after its source, its end back to the origin.
        let longest = |room: i64| largest_duration(room, speed);
        let earliest = longest(material.saturating_sub(source.start.0))
            .map_or(start, |duration| end.saturating_sub(duration).min(start));
        let latest = longest(source.start.0.saturating_add(source.duration.0))
            .map_or(end, |duration| start.saturating_add(duration).max(end));
        return Some((earliest, latest));
    }
    let earliest = source
        .start
        .0
        .checked_neg()
        .and_then(|min_mapped| smallest_delta(min_mapped, speed))
        .map_or(start, |delta| start.saturating_add(delta).min(start));
    let room = material.saturating_sub(source.start.0);
    let latest = largest_duration(room, speed)
        .map_or(end, |duration| start.saturating_add(duration).max(end));
    Some((earliest, latest))
}

pub(crate) fn constant_speed(draft: &Draft, segment: &Segment) -> Option<f64> {
    let curve = segment.extra_material_refs.iter().any(|id| {
        draft
            .materials
            .speeds
            .iter()
            .any(|speed| speed.id == *id && speed.mode == SpeedMode::Curve)
    });
    if curve || !segment.speed.is_finite() || segment.speed <= 0.0 {
        return None;
    }
    Some(segment.speed)
}

fn material_limit(draft: &Draft, segment: &Segment) -> Option<i64> {
    match draft.materials.get(segment.material_id.as_str()) {
        // A 3D model plays on past its file's length.
        Some(MaterialRef::Video(video)) if video.is_model() => None,
        Some(MaterialRef::Video(video)) if video.duration.0 > 0 => Some(video.duration.0),
        Some(MaterialRef::Audio(audio)) if audio.duration.0 > 0 => Some(audio.duration.0),
        _ => None,
    }
}

fn previous_end(track: &Track, segment: &Segment) -> Option<i64> {
    let start = segment.target.start.0;
    let mut nearest = None;
    for other in &track.segments {
        if other.id == segment.id {
            continue;
        }
        let end = other.target.end().0;
        if end <= start {
            nearest = Some(nearest.map_or(end, |current: i64| current.max(end)));
        }
    }
    nearest
}

fn next_start(track: &Track, segment: &Segment) -> Option<i64> {
    let end = segment.target.end().0;
    let mut nearest = None;
    for other in &track.segments {
        if other.id == segment.id {
            continue;
        }
        let start = other.target.start.0;
        if start >= end {
            nearest = Some(nearest.map_or(start, |current: i64| current.min(start)));
        }
    }
    nearest
}

/// Timeline microseconds become source microseconds at `speed`.
///
/// One timeline microsecond covers `speed` source microseconds, rounded to
/// the nearest microsecond. This matches the session's trim mapping.
fn source_delta(delta: i64, speed: f64) -> Option<i64> {
    if !speed.is_finite() || speed <= 0.0 {
        return None;
    }
    if delta == 0 {
        return Some(0);
    }
    if delta.unsigned_abs() > (1_u64 << 53) {
        return None;
    }
    let mapped = (delta as f64) * speed;
    let mapped = mapped.round();
    if !(mapped.is_finite() && mapped > i64::MIN as f64 && mapped < i64::MAX as f64) {
        return None;
    }
    Some(mapped as i64)
}

fn smallest_delta(min_mapped: i64, speed: f64) -> Option<i64> {
    let approx = (min_mapped as f64) / speed;
    let mut delta = floor_i64(approx)?.saturating_sub(4);
    let mut found = None;
    for _ in 0..16 {
        if source_delta(delta, speed).is_some_and(|mapped| mapped >= min_mapped) {
            found = Some(delta);
            break;
        }
        delta = delta.saturating_add(1);
    }
    let mut delta = found?;
    for _ in 0..16 {
        let Some(previous) = delta.checked_sub(1) else {
            break;
        };
        if source_delta(previous, speed).is_some_and(|mapped| mapped >= min_mapped) {
            delta = previous;
        } else {
            break;
        }
    }
    Some(delta)
}

fn largest_duration(max_mapped: i64, speed: f64) -> Option<i64> {
    if max_mapped <= 0 {
        return None;
    }
    let approx = (max_mapped as f64) / speed;
    let mut duration = floor_i64(approx.ceil())?.saturating_add(4).max(1);
    let mut found = None;
    for _ in 0..16 {
        if source_delta(duration, speed).is_some_and(|mapped| mapped > 0 && mapped <= max_mapped) {
            found = Some(duration);
            break;
        }
        if duration <= 1 {
            break;
        }
        duration -= 1;
    }
    let mut duration = found?;
    for _ in 0..16 {
        let next = duration.saturating_add(1);
        if next == duration {
            break;
        }
        if source_delta(next, speed).is_some_and(|mapped| mapped > 0 && mapped <= max_mapped) {
            duration = next;
        } else {
            break;
        }
    }
    Some(duration)
}

fn floor_i64(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    let floored = value.floor();
    if floored < i64::MIN as f64 || floored >= i64::MAX as f64 {
        return None;
    }
    Some(floored as i64)
}

/// The lane under `pointer_row`, then the nearest upper lane of `kind`, then a new lane.
///
/// A lane of another type does not count. The segment named by `ignore` does
/// not block the lane it already sits on.
#[must_use]
pub fn placement(
    draft: &Draft,
    rows: &[Lane],
    pointer_row: usize,
    kind: &TrackType,
    start: Micros,
    duration: Micros,
    ignore: &SegmentId,
) -> Placement {
    if let Some(track_id) = open_lane(draft, rows.get(pointer_row), kind, start, duration, ignore) {
        return Placement::Lane { track_id };
    }
    let upper = rows
        .iter()
        .rev()
        .find(|lane| lane.row < pointer_row && &lane.kind == kind);
    if let Some(track_id) = open_lane(draft, upper, kind, start, duration, ignore) {
        return Placement::Lane { track_id };
    }
    Placement::NewLane { kind: kind.clone() }
}

fn open_lane(
    draft: &Draft,
    lane: Option<&Lane>,
    kind: &TrackType,
    start: Micros,
    duration: Micros,
    ignore: &SegmentId,
) -> Option<TrackId> {
    let lane = lane.filter(|lane| &lane.kind == kind)?;
    let track = draft
        .tracks
        .iter()
        .find(|track| track.id == lane.track_id)?;
    if magnet_packs(draft, track) || !blocked(track, start, duration, ignore) {
        Some(lane.track_id.clone())
    } else {
        None
    }
}

fn magnet_packs(draft: &Draft, track: &Track) -> bool {
    draft.config.maintrack_adsorb
        && track.is_main()
        && !track.attribute.contains(TrackAttribute::LOCK)
}

fn blocked(track: &Track, start: Micros, duration: Micros, ignore: &SegmentId) -> bool {
    if duration.0 <= 0 {
        return true;
    }
    let candidate = cutlass_model::TimeRange::new(start.0, duration.0);
    for segment in &track.segments {
        if &segment.id == ignore {
            continue;
        }
        match candidate.overlaps(&segment.target) {
            Ok(false) => {}
            Ok(true) | Err(_) => return true,
        }
    }
    false
}

struct Located<'a> {
    track: &'a Track,
    segment: &'a Segment,
}

fn locate<'a>(draft: &'a Draft, id: &SegmentId) -> Option<Located<'a>> {
    for track in &draft.tracks {
        if let Some(segment) = track.segments.iter().find(|segment| &segment.id == id) {
            return Some(Located { track, segment });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialAudio, MaterialVideo, Micros, Segment, TimeRange, Track, TrackAttribute,
        TrackFlag, TrackId, TrackType,
    };
    use cutlass_session::{EditError, Request, Session, TrimEdge};

    use super::*;

    fn scale() -> TimelineScale {
        TimelineScale {
            lane_height: 40.0,
            pixel_size: 1.0,
            empty_lanes: false,
        }
    }

    fn gesture(id: &str, x: f64, y: f64, threshold: i64) -> MoveGesture {
        MoveGesture {
            segment_id: SegmentId::new(id),
            pointer: Pointer { x, y },
            scale: scale(),
            playhead: Micros(9_000_000),
            snap_threshold: Micros(threshold),
        }
    }

    fn place(track: &TrackId, id: &str, start: i64, duration: i64) -> Request {
        Request::Place {
            track_id: track.clone(),
            segment: Box::new(Segment::new(id, "media", TimeRange::new(start, duration))),
        }
    }

    #[test]
    fn a_move_becomes_one_request_and_the_draft_matches() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.config.maintrack_adsorb = false;
        let track = TrackId::new("main");
        draft.tracks[0].id = track.clone();
        let mut session = Session::open(draft);
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();

        let outcome = move_gesture(session.draft(), &gesture("a", 2_000_000.0, 8.0, 0)).unwrap();
        let GestureOutcome::Edit(request) = outcome else {
            panic!("the drag ends as one request");
        };
        assert_eq!(
            request,
            Request::Move {
                segment_id: SegmentId::new("a"),
                track_id: track,
                start: Micros(2_000_000),
            }
        );
        session
            .apply(session.revision(), std::slice::from_ref(&request))
            .unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(2_000_000, 1_000_000)
        );
        assert_eq!(session.draft().duration, Micros(3_000_000));
        assert_eq!(session.draft().tracks.len(), 1);
    }

    #[test]
    fn a_miss_leaves_the_draft() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        let track = TrackId::new("main");
        draft.tracks[0].id = track.clone();
        let mut session = Session::open(draft);
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        let before = session.draft().clone();
        let outcome = move_gesture(session.draft(), &gesture("a", 100.0, 80.0, 0)).unwrap();
        assert_eq!(outcome, GestureOutcome::Miss);
        assert_eq!(session.draft(), &before);
        assert_eq!(session.revision(), 1);
    }

    #[test]
    fn a_snap_lands_on_an_edge() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        let track = TrackId::new("main");
        draft.tracks[0].id = track.clone();
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[
                    place(&track, "a", 0, 1_000_000),
                    place(&track, "b", 3_000_000, 1_000_000),
                ],
            )
            .unwrap();
        let outcome =
            move_gesture(session.draft(), &gesture("b", 1_200_000.0, 8.0, 300_000)).unwrap();
        let GestureOutcome::Edit(request) = outcome else {
            panic!("the drag ends as one request");
        };
        assert_eq!(
            request,
            Request::Move {
                segment_id: SegmentId::new("b"),
                track_id: track,
                start: Micros(1_000_000),
            }
        );
        session
            .apply(session.revision(), std::slice::from_ref(&request))
            .unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(0, 1_000_000)
        );
        assert_eq!(
            session.draft().tracks[0].segments[1].target,
            TimeRange::new(1_000_000, 1_000_000)
        );
    }

    #[test]
    fn a_locked_lane_refuses_the_gesture_and_leaves_the_draft() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 1_000_000)));
        let before = draft.clone();
        let mut session = Session::open(draft);
        let outcome = move_gesture(session.draft(), &gesture("a", 2_000_000.0, 8.0, 0)).unwrap();
        let GestureOutcome::Edit(request) = outcome else {
            panic!("the drag still names one request");
        };
        let error = session
            .apply(session.revision(), std::slice::from_ref(&request))
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft(), &before);
        assert_eq!(session.revision(), 0);
    }

    #[test]
    fn placement_tries_the_pointer_then_the_upper_lane_then_a_new_lane() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "b",
            "media",
            TimeRange::new(3_000_000, 1_000_000),
        ));
        let mut upper = Track::main("upper");
        upper.flag = TrackFlag::SubVideo;
        upper.segments.push(Segment::new(
            "later",
            "media",
            TimeRange::new(5_000_000, 1_000_000),
        ));
        let mut blocked = Track::main("blocked");
        blocked.flag = TrackFlag::SubVideo;
        blocked
            .segments
            .push(Segment::new("taken", "media", TimeRange::new(0, 1_000_000)));
        // File order is top to bottom: a free overlay, a taken overlay, then main.
        draft.tracks.insert(0, blocked);
        draft.tracks.insert(0, upper);
        let before = draft.clone();
        let rows = crate::lanes(&draft);
        let video = TrackType::Video;
        let dragged = SegmentId::new("b");

        let on_main = placement(
            &draft,
            &rows,
            2,
            &video,
            Micros(4_000_000),
            Micros(1_000_000),
            &dragged,
        );
        assert_eq!(
            on_main,
            Placement::Lane {
                track_id: TrackId::new("main")
            }
        );

        // The pointer lane and the nearest upper lane are both taken at time zero.
        let taken = placement(
            &draft,
            &rows,
            2,
            &video,
            Micros(0),
            Micros(1_000_000),
            &dragged,
        );
        assert_eq!(
            taken,
            Placement::NewLane {
                kind: TrackType::Video
            }
        );

        let outcome = move_gesture(&draft, &gesture("b", 0.0, 90.0, 0)).unwrap();
        assert_eq!(
            outcome,
            GestureOutcome::NewLane {
                kind: TrackType::Video,
                start: Micros(0),
            }
        );
        assert_eq!(draft, before);
        assert_eq!(draft.tracks.len(), 3);
    }

    #[test]
    fn an_upper_lane_move_is_one_request() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "b",
            "media",
            TimeRange::new(3_000_000, 1_000_000),
        ));
        let mut overlay = Track::main("over");
        overlay.flag = TrackFlag::SubVideo;
        overlay.segments.push(Segment::new(
            "later",
            "media",
            TimeRange::new(5_000_000, 1_000_000),
        ));
        draft.tracks.insert(0, overlay);
        let mut session = Session::open(draft);
        let outcome = move_gesture(session.draft(), &gesture("b", 0.0, 50.0, 0)).unwrap();
        let GestureOutcome::Edit(request) = outcome else {
            panic!("the upper lane is one move");
        };
        assert_eq!(
            request,
            Request::Move {
                segment_id: SegmentId::new("b"),
                track_id: TrackId::new("over"),
                start: Micros(0),
            }
        );
        session
            .apply(session.revision(), std::slice::from_ref(&request))
            .unwrap();
        assert_eq!(session.draft().tracks[0].segments.len(), 2);
        assert_eq!(session.draft().tracks[0].segments[0].id.as_str(), "b");
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(0, 1_000_000)
        );
        assert_eq!(session.draft().tracks[1].segments.len(), 1);
        assert_eq!(session.draft().tracks[1].segments[0].id.as_str(), "a");
    }

    #[test]
    fn a_segment_does_not_block_its_own_lane() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 2_000_000)));
        let rows = crate::lanes(&draft);
        let placed = placement(
            &draft,
            &rows,
            0,
            &TrackType::Video,
            Micros(500_000),
            Micros(2_000_000),
            &SegmentId::new("a"),
        );
        assert_eq!(
            placed,
            Placement::Lane {
                track_id: TrackId::new("main")
            }
        );
    }

    #[test]
    fn an_unknown_segment_is_not_a_request() {
        let draft = Draft::empty("D");
        let error = move_gesture(&draft, &gesture("missing", 0.0, 8.0, 0)).unwrap_err();
        assert_eq!(error, GestureError::UnknownSegment);
        assert_eq!(draft.tracks.len(), 1);
    }

    fn drop_at(
        kind: TrackType,
        duration: i64,
        x: f64,
        y: f64,
        playhead: i64,
        threshold: i64,
    ) -> DropGesture {
        DropGesture {
            kind,
            duration: Micros(duration),
            pointer: Pointer { x, y },
            scale: scale(),
            playhead: Micros(playhead),
            snap_threshold: Micros(threshold),
        }
    }

    #[test]
    fn a_drop_on_the_main_lane_names_that_lane_and_the_snapped_time() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.tracks[0].id = TrackId::new("main");
        let outcome = drop_gesture(
            &draft,
            &drop_at(TrackType::Video, 1_000_000, 50.0, 8.0, 0, 100),
        )
        .unwrap();
        assert_eq!(
            outcome,
            DropOutcome::Place {
                track_id: TrackId::new("main"),
                start: Micros(0),
            }
        );
        assert!(draft.tracks[0].segments.is_empty());
    }

    #[test]
    fn the_back_of_a_library_clip_can_land_on_the_playhead() {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        for (threshold, start) in [(100, 2_000_000), (99, 2_000_100), (-1, 2_000_100)] {
            let gesture = drop_at(
                TrackType::Video,
                1_000_000,
                2_000_100.0,
                8.0,
                3_000_000,
                threshold,
            );
            assert_eq!(
                drop_gesture(&draft, &gesture).unwrap(),
                DropOutcome::Place {
                    track_id: TrackId::new("main"),
                    start: Micros(start),
                }
            );
        }
    }

    #[test]
    fn a_drop_keeps_a_time_outside_the_snap_window() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.tracks[0].id = TrackId::new("main");
        let outcome = drop_gesture(
            &draft,
            &drop_at(TrackType::Video, 1_000_000, 2_000_000.0, 8.0, 9_000_000, 0),
        )
        .unwrap();
        assert_eq!(
            outcome,
            DropOutcome::Place {
                track_id: TrackId::new("main"),
                start: Micros(2_000_000),
            }
        );
    }

    #[test]
    fn a_drop_before_the_origin_starts_at_zero() {
        let draft = Draft::empty("D");
        let outcome = drop_gesture(
            &draft,
            &drop_at(TrackType::Video, 1_000_000, -10.0, 8.0, 0, 0),
        )
        .unwrap();
        assert_eq!(
            outcome,
            DropOutcome::Place {
                track_id: draft.tracks[0].id.clone(),
                start: Micros(0),
            }
        );
    }

    #[test]
    fn an_audio_drop_on_a_video_lane_asks_for_a_new_lane() {
        let draft = Draft::empty("D");
        let outcome = drop_gesture(
            &draft,
            &drop_at(TrackType::Audio, 1_000_000, 2_000_000.0, 8.0, 0, 0),
        )
        .unwrap();
        assert_eq!(
            outcome,
            DropOutcome::NewLane {
                kind: TrackType::Audio,
                start: Micros(2_000_000),
            }
        );
        assert_eq!(draft.tracks.len(), 1);
    }

    #[test]
    fn a_blocked_video_lane_asks_for_a_new_lane() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 1_000_000)));
        let outcome = drop_gesture(
            &draft,
            &drop_at(TrackType::Video, 1_000_000, 0.0, 8.0, 0, 0),
        )
        .unwrap();
        assert_eq!(
            outcome,
            DropOutcome::NewLane {
                kind: TrackType::Video,
                start: Micros(0),
            }
        );
    }

    #[test]
    fn a_magnet_drop_on_a_taken_main_lane_stays_on_that_lane() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 1_000_000)));
        let outcome = drop_gesture(
            &draft,
            &drop_at(TrackType::Video, 1_000_000, 0.0, 8.0, 0, 0),
        )
        .unwrap();
        assert_eq!(
            outcome,
            DropOutcome::Place {
                track_id: TrackId::new("main"),
                start: Micros(0),
            }
        );
    }

    #[test]
    fn a_drop_below_the_lanes_is_a_miss() {
        let draft = Draft::empty("D");
        let before = draft.clone();
        let outcome = drop_gesture(
            &draft,
            &drop_at(TrackType::Video, 1_000_000, 10.0, 80.0, 0, 0),
        )
        .unwrap();
        assert_eq!(outcome, DropOutcome::Miss);
        assert_eq!(draft, before);
    }

    #[test]
    fn a_drop_with_no_duration_is_refused() {
        let draft = Draft::empty("D");
        let error =
            drop_gesture(&draft, &drop_at(TrackType::Video, 0, 0.0, 8.0, 0, 0)).unwrap_err();
        assert_eq!(error, GestureError::EmptyDuration);
        assert!(draft.tracks[0].segments.is_empty());
    }

    fn trim_at(id: &str, edge: TrimEdge, x: f64, threshold: i64) -> TrimGesture {
        TrimGesture {
            segment_id: SegmentId::new(id),
            edge,
            pointer: Pointer { x, y: 8.0 },
            scale: scale(),
            playhead: Micros(9_000_000),
            snap_threshold: Micros(threshold),
        }
    }

    fn video(id: &str, duration: i64) -> MaterialVideo {
        let mut video = MaterialVideo::new(id);
        video.duration = Micros(duration);
        video
    }

    #[test]
    fn trimming_the_end_snaps_to_the_next_clip_and_stops_there() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(video("media", 10_000_000));
        let mut first = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        first.source_range = Some(TimeRange::new(0, 1_000_000));
        let mut second = Segment::new("b", "media", TimeRange::new(3_000_000, 1_000_000));
        second.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(first);
        draft.tracks[0].segments.push(second);
        let before = draft.clone();
        let plan =
            trim_gesture(&draft, &trim_at("a", TrimEdge::End, 3_200_000.0, 300_000)).unwrap();
        assert_eq!(plan.time, Micros(3_000_000));
        assert!(plan.snapped);
        assert_eq!(draft, before);
        let mut session = Session::open(draft);
        session
            .apply(session.revision(), std::slice::from_ref(&plan.request()))
            .unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(0, 3_000_000)
        );
        assert_eq!(
            session.draft().tracks[0].segments[0].source_range,
            Some(TimeRange::new(0, 3_000_000))
        );
        assert_eq!(
            session.draft().tracks[0].segments[1].target.start,
            Micros(3_000_000)
        );
    }

    #[test]
    fn trimming_the_start_stays_inside_the_source_and_the_previous_clip() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.config.maintrack_adsorb = false;
        draft.materials.audios.push(MaterialAudio {
            id: "sound".into(),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        draft.tracks[0].segments.push(Segment::new(
            "earlier",
            "sound",
            TimeRange::new(1_800_000, 1_000_000),
        ));
        let mut clip = Segment::new("a", "sound", TimeRange::new(3_000_000, 1_000_000));
        clip.source_range = Some(TimeRange::new(500_000, 1_000_000));
        draft.tracks[0].segments.push(clip);
        let mut open = Segment::new("open", "sound", TimeRange::new(6_000_000, 1_000_000));
        open.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(open);
        let origin = trim_gesture(&draft, &trim_at("open", TrimEdge::Start, 0.0, 0)).unwrap();
        assert_eq!(origin.time, Micros(6_000_000));
        let plan = trim_gesture(&draft, &trim_at("a", TrimEdge::Start, 0.0, 0)).unwrap();
        assert_eq!(plan.time, Micros(2_800_000));
        assert!(!plan.snapped);
        let mut session = Session::open(draft);
        session
            .apply(session.revision(), std::slice::from_ref(&plan.request()))
            .unwrap();
        let segment = &session.draft().tracks[0].segments[1];
        assert_eq!(segment.target, TimeRange::new(2_800_000, 1_200_000));
        assert_eq!(
            segment.source_range,
            Some(TimeRange::new(300_000, 1_200_000))
        );
    }

    #[test]
    fn a_magnet_end_trim_can_pass_the_next_main_clip() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(video("media", 10_000_000));
        let mut first = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        first.source_range = Some(TimeRange::new(0, 1_000_000));
        let mut second = Segment::new("b", "media", TimeRange::new(2_000_000, 1_000_000));
        second.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(first);
        draft.tracks[0].segments.push(second);
        let plan = trim_gesture(&draft, &trim_at("a", TrimEdge::End, 2_500_000.0, 0)).unwrap();
        assert_eq!(plan.time, Micros(2_500_000));
    }

    #[test]
    fn a_reversed_clip_grows_back_to_the_media_ends_and_no_further() {
        for speed in [1.0, 2.0] {
            // 1 s of media before the clip's source and 3 s after it.
            let mut draft = Draft::empty("D");
            draft.config.maintrack_adsorb = false;
            let length = (2_000_000.0 * speed) as i64;
            draft
                .materials
                .videos
                .push(video("media", 4_000_000 + length));
            let mut segment = Segment::new("a", "media", TimeRange::new(5_000_000, 2_000_000));
            segment.speed = speed;
            segment.reverse = true;
            segment.source_range = Some(TimeRange::new(1_000_000, length));
            draft.tracks[0].segments.push(segment);
            let start = trim_gesture(&draft, &trim_at("a", TrimEdge::Start, 0.0, 0)).unwrap();
            assert_eq!(start.time.0, 5_000_000 - (3_000_000.0 / speed) as i64);
            let end = trim_gesture(&draft, &trim_at("a", TrimEdge::End, 60e6, 0)).unwrap();
            assert_eq!(end.time.0, 7_000_000 + (1_000_000.0 / speed) as i64);
            // The session takes both, and the clip then plays all of it.
            let mut session = Session::open(draft);
            session.apply(0, &[start.request(), end.request()]).unwrap();
            assert_eq!(
                session.draft().tracks[0].segments[0].source_range,
                Some(TimeRange::new(0, 4_000_000 + length))
            );
        }
    }

    #[test]
    fn a_faster_clip_cannot_outrun_the_material() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(video("media", 4_000_000));
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        segment.speed = 2.0;
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(segment);
        let plan = trim_gesture(&draft, &trim_at("a", TrimEdge::End, 3_000_000.0, 0)).unwrap();
        assert_eq!(plan.time, Micros(2_000_000));
        let mut session = Session::open(draft);
        session
            .apply(session.revision(), std::slice::from_ref(&plan.request()))
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(0, 2_000_000));
        assert_eq!(segment.source_range, Some(TimeRange::new(0, 4_000_000)));
    }

    #[test]
    fn the_first_packed_clip_grows_its_start_into_earlier_footage() {
        // 1 s of footage before the clip, which sits at the row's start.
        let mut draft = Draft::empty("D");
        draft.config.maintrack_adsorb = true;
        draft.materials.videos.push(video("media", 4_000_000));
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(1_000_000, 2_000_000));
        draft.tracks[0].segments.push(segment);
        let plan = trim_gesture(&draft, &trim_at("a", TrimEdge::Start, -5e6, 0)).unwrap();
        assert_eq!(plan.time, Micros(-1_000_000));
        // The row packs from 0 again, with the earlier second shown.
        let mut session = Session::open(draft.clone());
        session.apply(0, &[plan.request()]).unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(0, 3_000_000));
        assert_eq!(segment.source_range, Some(TimeRange::new(0, 3_000_000)));
        // Off the magnet the start still stops at 0.
        draft.config.maintrack_adsorb = false;
        let plan = trim_gesture(&draft, &trim_at("a", TrimEdge::Start, -5e6, 0)).unwrap();
        assert_eq!(plan.time, Micros(0));
    }

    /// Each edge of "a" dragged far past the other: the start edge's plan,
    /// then the end edge's.
    fn past_the_other_edge(draft: &Draft) -> (TrimPlan, TrimPlan) {
        (
            trim_gesture(draft, &trim_at("a", TrimEdge::Start, 5_000_000.0, 0)).unwrap(),
            trim_gesture(draft, &trim_at("a", TrimEdge::End, 0.0, 0)).unwrap(),
        )
    }

    fn clip_of(duration: i64) -> Draft {
        let mut draft = Draft::empty("D");
        draft.tracks[0].segments.push(Segment::new(
            "a",
            "color",
            TimeRange::new(1_000_000, duration),
        ));
        draft
    }

    #[test]
    fn dragging_past_the_other_edge_keeps_one_frame() {
        for (fps, frame) in [(30.0, 33_334), (60.0, 16_667), (24.0, 41_667)] {
            for packed in [true, false] {
                let mut draft = clip_of(600_000);
                draft.fps = fps;
                draft.config.maintrack_adsorb = packed;
                assert_eq!(frame_margin(&draft), Micros(frame), "{fps}");
                let (start, end) = past_the_other_edge(&draft);
                assert_eq!(start.time, Micros(1_600_000 - frame), "{fps} {packed}");
                assert_eq!(end.time, Micros(1_000_000 + frame), "{fps} {packed}");
            }
        }
    }

    #[test]
    fn a_snap_closer_than_a_frame_to_the_other_edge_gives_way_to_the_frame() {
        let mut draft = clip_of(600_000);
        draft.config.maintrack_adsorb = false;
        let mut start = trim_at("a", TrimEdge::Start, 1_595_000.0, 20_000);
        start.playhead = Micros(1_590_000);
        let plan = trim_gesture(&draft, &start).unwrap();
        assert_eq!((plan.time, plan.snapped), (Micros(1_566_666), false));
    }

    #[test]
    fn a_clip_already_shorter_than_a_frame_grows_but_never_shrinks() {
        for length in [1, 10_000] {
            let mut draft = clip_of(length);
            draft.config.maintrack_adsorb = false;
            let (start, end) = past_the_other_edge(&draft);
            assert_eq!(start.time, Micros(1_000_000), "{length}");
            assert_eq!(end.time, Micros(1_000_000 + length), "{length}");
            let wider = trim_gesture(&draft, &trim_at("a", TrimEdge::End, 1_500_000.0, 0)).unwrap();
            assert_eq!(wider.time, Micros(1_500_000), "{length}");
        }
    }

    #[test]
    fn a_draft_with_no_frame_rate_keeps_one_microsecond() {
        let mut draft = clip_of(600_000);
        draft.fps = 0.0;
        let (start, end) = past_the_other_edge(&draft);
        assert_eq!(start.time, Micros(1_599_999));
        assert_eq!(end.time, Micros(1_000_001));
    }

    #[test]
    fn a_trim_of_a_missing_clip_is_refused() {
        let draft = Draft::empty("D");
        let error = trim_gesture(&draft, &trim_at("missing", TrimEdge::End, 10.0, 0)).unwrap_err();
        assert_eq!(error, GestureError::UnknownSegment);
    }

    #[test]
    fn a_trim_with_a_bad_scale_is_refused() {
        let mut draft = Draft::empty("D");
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "color", TimeRange::new(0, 1_000_000)));
        let mut gesture = trim_at("a", TrimEdge::End, 10.0, 0);
        gesture.scale.pixel_size = 0.0;
        let error = trim_gesture(&draft, &gesture).unwrap_err();
        assert_eq!(error, GestureError::BadScale);
    }
}
