//! Rolling a cut: the place where two touching clips meet moves, one clip
//! growing by what the other gives up, so nothing else on the timeline
//! moves.
//!
//! Each clip keeps playing the moments it played at the times it played
//! them, so an angle cut stays in step with its sound. The trim of one
//! edge cannot do this: on a packed row it moves the clips after it, and
//! on a loose one it opens a gap or runs into the neighbour.

use cutlass_model::{
    Draft, LinkageSettings, MaterialId, MaterialRef, Micros, Segment, SegmentId, SpeedPoint,
    TimeRange, Track, TrackType,
};

use crate::request::TrimEdge;

use super::linkage::Segments;
use super::nest::{end, length_of};
use super::speed::{curve_points, map_timeline_to_source};
use super::{EditError, ensure_clear, ensure_unlocked, locate, seconds};

/// Why a cut was not rolled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RollError {
    /// `left` does not end where `right` starts on the same track.
    Apart { left: SegmentId, right: SegmentId },
    /// A cut at `at` would leave nothing of one of the clips, which play
    /// from `from` to `to`.
    Time {
        at: Micros,
        from: Micros,
        to: Micros,
    },
    /// The transitions on clip `clip` need it to keep more than a cut at
    /// `at` leaves; the cut can go as far as `limit`.
    Transition {
        clip: SegmentId,
        at: Micros,
        limit: Micros,
    },
    /// Nothing would be left of the linked sound `clip`.
    Sound { clip: SegmentId },
}

impl From<RollError> for EditError {
    fn from(error: RollError) -> Self {
        Self::Roll(error)
    }
}

impl std::fmt::Display for RollError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Apart { left, right } => write!(
                f,
                "clip \"{right}\" does not start where clip \"{left}\" ends on the same track, so there is no cut between them to move"
            ),
            Self::Time { at, from, to } => write!(
                f,
                "a cut at {} ({} s) would leave nothing of one of the clips; it goes after {} and before {} ({} s to {} s)",
                at.0,
                seconds(*at),
                from.0,
                to.0,
                seconds(*from),
                seconds(*to)
            ),
            Self::Transition { clip, at, limit } => write!(
                f,
                "a cut at {} ({} s) leaves clip \"{clip}\" too short for its transitions; it can go to {} ({} s), or further with a shorter transition",
                at.0,
                seconds(*at),
                limit.0,
                seconds(*limit)
            ),
            Self::Sound { clip } => write!(
                f,
                "nothing would be left of the linked sound \"{clip}\"; unlink it, or move the cut less far"
            ),
        }
    }
}

/// A clip with one edge moved, and the points its speed curve has now.
struct Rolled {
    clip: Segment,
    curve: Option<(MaterialId, Vec<SpeedPoint>)>,
}

/// Move the cut between `left_id` and `right_id`, which touch on one row,
/// to `at`.
pub fn roll_cut(
    draft: &mut Draft,
    left_id: &SegmentId,
    right_id: &SegmentId,
    at: Micros,
) -> Result<(), EditError> {
    let (track_index, left_index) = locate(draft, left_id)?;
    let (right_track, right_index) = locate(draft, right_id)?;
    let track = &draft.tracks[track_index];
    let left = track.segments[left_index].clone();
    let right = draft.tracks[right_track].segments[right_index].clone();
    if track_index != right_track
        || left_index == right_index
        || end(&left.target) != right.target.start.0
    {
        return Err(RollError::Apart {
            left: left_id.clone(),
            right: right_id.clone(),
        }
        .into());
    }
    ensure_unlocked(track.attribute)?;
    let (from, to) = (left.target.start, Micros(end(&right.target)));
    if at.0 <= from.0 || at.0 >= to.0 {
        return Err(RollError::Time { at, from, to }.into());
    }
    if at == right.target.start {
        return Ok(());
    }
    ensure_blends_fit(draft, track, &left, &right, at)?;
    let (left, right) = roll_both(draft, &left, &right, at)?;
    ensure_holds(draft, &left.clip)?;
    ensure_holds(draft, &right.clip)?;
    store(draft, left)?;
    store(draft, right)
}

/// How far the blend at the end of `segment` reaches before the cut and
/// after it.
fn blend(draft: &Draft, segment: &Segment) -> (i64, i64) {
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Transition(blend)) => {
                cutlass_model::blend_extents(blend.duration, blend.is_overlap)
            }
            _ => None,
        })
        .map_or((0, 0), |(before, after)| (before.0, after.0))
}

/// Refuse a cut at `at` that leaves the clip it shortens with less than
/// the blends at its two ends play over.
fn ensure_blends_fit(
    draft: &Draft,
    track: &Track,
    left: &Segment,
    right: &Segment,
    at: Micros,
) -> Result<(), EditError> {
    let (start, finish) = (left.target.start.0, end(&right.target));
    let shortens_left = at.0 < right.target.start.0;
    let (into, out) = if shortens_left {
        let before = track.segments.iter().find(|s| end(&s.target) == start);
        (
            before.map_or((0, 0), |s| blend(draft, s)),
            blend(draft, left),
        )
    } else {
        let meets = track.segments.iter().any(|s| s.target.start.0 == finish);
        let out = if meets { blend(draft, right) } else { (0, 0) };
        (blend(draft, left), out)
    };
    // The clip a blend leads into is as long as the part before the cut.
    let need = into.1.saturating_add(out.0).max(into.0);
    let (clip, keeps, limit) = if shortens_left {
        (left, at.0 - start, start.saturating_add(need))
    } else {
        (right, finish - at.0, finish.saturating_sub(need))
    };
    if keeps < need {
        return Err(RollError::Transition {
            clip: clip.id.clone(),
            at,
            limit: Micros(limit),
        }
        .into());
    }
    Ok(())
}

/// Refuse a clip whose held frame is no longer in what it plays, since it
/// would draw nothing.
fn ensure_holds(draft: &Draft, segment: &Segment) -> Result<(), EditError> {
    let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str()) else {
        return Ok(());
    };
    let (Some(freeze), Some(source)) = (&video.freeze, &segment.source_range) else {
        return Ok(());
    };
    let (from, to) = (source.start, source.end());
    if video.is_still() || (from.0..=to.0).contains(&freeze.timestamp.0) {
        return Ok(());
    }
    Err(EditError::FreezeRange {
        clip: segment.id.clone(),
        at: freeze.timestamp,
        from,
        to,
    })
}

/// The two touching clips with their cut at `at`.
fn roll_both(
    draft: &Draft,
    left: &Segment,
    right: &Segment,
    at: Micros,
) -> Result<(Rolled, Rolled), EditError> {
    if let Some(both) = roll_curve(draft, left, right, at)? {
        return Ok(both);
    }
    Ok((
        roll_edge(draft, left, TrimEdge::End, at)?,
        roll_edge(draft, right, TrimEdge::Start, at)?,
    ))
}

/// The two clips when they are pieces of one speed curve that plays on
/// across the cut: the curve stays whole, and is cut at `at` instead, so
/// each moment plays when it did whichever clip has it. `None` for any
/// other two.
fn roll_curve(
    draft: &Draft,
    left: &Segment,
    right: &Segment,
    at: Micros,
) -> Result<Option<(Rolled, Rolled)>, EditError> {
    let (Some((left_id, _)), Some((right_id, _))) =
        (curve_points(draft, left), curve_points(draft, right))
    else {
        return Ok(None);
    };
    let (Some(a), Some(b)) = (&left.source_range, &right.source_range) else {
        return Ok(None);
    };
    if !same_footage(draft, left, right) || !super::multicam::runs_on(draft, left, right) {
        return Ok(None);
    }
    let start = left.target.start.0;
    let length = end(&right.target) - start;
    let run = [left.clone(), right.clone()];
    let Some((_, points)) = super::multicam::join_curves(draft, &run, start, length) else {
        return Ok(None);
    };
    #[allow(clippy::cast_precision_loss)]
    let share = (at.0 - start) as f64 / length as f64;
    let (played, before, after) =
        cutlass_model::split_curve(&points, share).map_err(EditError::Speed)?;
    let source = TimeRange::new(
        a.start.0.min(b.start.0),
        end(a).max(end(b)) - a.start.0.min(b.start.0),
    );
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let first = (source.duration.0 as f64 * played).round() as i64;
    let rest = source.duration.0 - first;
    if first <= 0 || rest <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    let (from, to) = (source.start.0, end(&source));
    let (a, b) = if left.plays_backward(&draft.materials) {
        (
            TimeRange::new(to - first, first),
            TimeRange::new(from, rest),
        )
    } else {
        (
            TimeRange::new(from, first),
            TimeRange::new(from + first, rest),
        )
    };
    let mut left = left.clone();
    left.target.duration = Micros(at.0 - start);
    left.source_range = Some(a);
    let mut right = right.clone();
    let moved = right.target.start.0 - at.0;
    cutlass_model::shift_keys(&mut right, moved);
    right.target = TimeRange::new(at.0, start + length - at.0);
    right.source_range = Some(b);
    Ok(Some((
        Rolled {
            clip: left,
            curve: Some((left_id, before)),
        },
        Rolled {
            clip: right,
            curve: Some((right_id, after)),
        },
    )))
}

/// Whether two clips play the same media, one of them maybe from a copy
/// made when it was cropped or reversed alone.
fn same_footage(draft: &Draft, left: &Segment, right: &Segment) -> bool {
    let (a, b) = (left.material_id.as_str(), right.material_id.as_str());
    if draft.materials.same_video(a, b) {
        return true;
    }
    match (draft.materials.get(a), draft.materials.get(b)) {
        (Some(MaterialRef::Draft(a)), Some(MaterialRef::Draft(b))) => {
            !a.combination_id.is_empty() && a.combination_id == b.combination_id
        }
        (Some(MaterialRef::Audio(a)), Some(MaterialRef::Audio(b))) => {
            !a.path.is_empty() && a.path == b.path
        }
        _ => false,
    }
}

/// `segment` with its `edge` at `at`. The frames it keeps stay at their
/// times. A curve that grows holds the speed it had at that edge.
fn roll_edge(
    draft: &Draft,
    segment: &Segment,
    edge: TrimEdge,
    at: Micros,
) -> Result<Rolled, EditError> {
    let backward = segment.plays_backward(&draft.materials);
    let grows = match edge {
        TrimEdge::Start => at.0 < segment.target.start.0,
        TrimEdge::End => at.0 > end(&segment.target),
    };
    let mut clip = segment.clone();
    if clip.source_range.is_none()
        && matches!(
            draft.materials.get(clip.material_id.as_str()),
            Some(MaterialRef::Draft(_))
        )
    {
        // A compound clip with no range plays its inside from the start.
        let length = map_timeline_to_source(clip.target.duration.0, clip.speed)?;
        clip.source_range = Some(TimeRange::new(0, length));
    }
    let curve = match curve_points(draft, segment) {
        Some((id, points)) => Some((id, curve_edge(&mut clip, points, edge, at, backward)?)),
        None => {
            super::trim::apply_edge(&mut clip, edge, at, segment.speed, backward)?;
            None
        }
    };
    // Forward, the start edge is on the footage's first frame played; a
    // clip that plays backward has its last there.
    let first = (edge == TrimEdge::Start) != backward;
    let rounded = curve.is_some() || (segment.speed - 1.0).abs() > 1e-9;
    keep_in_media(draft, &mut clip, grows, first, rounded)?;
    Ok(Rolled { clip, curve })
}

/// Move `edge` of a clip on the speed curve `points` to `at`, and return
/// the points it plays then.
fn curve_edge(
    clip: &mut Segment,
    points: Vec<SpeedPoint>,
    edge: TrimEdge,
    at: Micros,
    backward: bool,
) -> Result<Vec<SpeedPoint>, EditError> {
    let (start, was) = (clip.target.start.0, clip.target.duration.0);
    let (from, length) = match edge {
        TrimEdge::Start => (at.0, start + was - at.0),
        TrimEdge::End => (start, at.0 - start),
    };
    if length <= 0 || was <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    #[allow(clippy::cast_precision_loss)]
    let (old, new) = (was as f64, length as f64);
    let (part, points) = if length < was {
        let share = match edge {
            TrimEdge::Start => (old - new) / old,
            TrimEdge::End => new / old,
        };
        let (played, before, after) =
            cutlass_model::split_curve(&points, share).map_err(EditError::Speed)?;
        match edge {
            TrimEdge::Start => (1.0 - played, after),
            TrimEdge::End => (played, before),
        }
    } else {
        grown_curve(points, edge, old, new)?
    };
    if let Some(source) = clip.source_range.as_mut() {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let plays = (source.duration.0 as f64 * part).round() as i64;
        if plays <= 0 {
            return Err(EditError::Range(
                cutlass_model::RangeError::NonPositiveDuration,
            ));
        }
        if (edge == TrimEdge::Start) != backward {
            source.start = Micros(source.start.0.saturating_add(source.duration.0) - plays);
        }
        source.duration = Micros(plays);
    }
    cutlass_model::shift_keys(clip, start - from);
    clip.target = TimeRange::new(from, length);
    Ok(points)
}

/// The curve `points` over a clip that grows from `old` to `new` long at
/// `edge`, holding the speed it had there, and how many times the footage
/// it plays then.
fn grown_curve(
    mut points: Vec<SpeedPoint>,
    edge: TrimEdge,
    old: f64,
    new: f64,
) -> Result<(f64, Vec<SpeedPoint>), EditError> {
    let mean = cutlass_model::curve_mean_speed(&points).map_err(EditError::Speed)?;
    points.sort_by(|a, b| a.x.total_cmp(&b.x));
    let (first, last) = (
        cutlass_model::curve_speed_at(&points, 0.0),
        cutlass_model::curve_speed_at(&points, 1.0),
    );
    let held = match edge {
        TrimEdge::Start => first,
        TrimEdge::End => last,
    };
    let before = match edge {
        TrimEdge::Start => new - old,
        TrimEdge::End => 0.0,
    };
    let place = |x: f64| ((before + x * old) / new).clamp(0.0, 1.0);
    let mut grown = vec![SpeedPoint::new(place(0.0), first)];
    grown.extend(
        points
            .into_iter()
            .filter(|point| point.x > 0.0 && point.x < 1.0)
            .map(|mut point| {
                point.x = place(point.x);
                point
            }),
    );
    grown.push(SpeedPoint::new(place(1.0), last));
    match edge {
        TrimEdge::Start => grown.insert(0, SpeedPoint::new(0.0, held)),
        TrimEdge::End => grown.push(SpeedPoint::new(1.0, held)),
    }
    Ok((1.0 + held * (new - old) / (mean * old), grown))
}

/// Refuse a clip that `grows` past its media, at the `first` frame of it
/// or the last. A compound clip's media is its inside, which ends with its
/// last clip. At a speed that rounds, a microsecond over is brought back in.
fn keep_in_media(
    draft: &Draft,
    clip: &mut Segment,
    grows: bool,
    first: bool,
    rounded: bool,
) -> Result<(), EditError> {
    let length = match draft.materials.get(clip.material_id.as_str()) {
        Some(MaterialRef::Video(video)) if !video.is_still() => video.duration.0,
        Some(MaterialRef::Audio(audio)) => audio.duration.0,
        Some(MaterialRef::Draft(compound)) => compound.draft.as_deref().map_or(0, length_of),
        // A photo, a title or a shape shows the same however long it is.
        _ => {
            if let Some(source) = clip.source_range.as_mut() {
                source.start = Micros(source.start.0.max(0));
            }
            return Ok(());
        }
    };
    let Some(source) = clip.source_range.as_mut() else {
        return Ok(());
    };
    if rounded && source.start.0 == -1 {
        source.start = Micros(0);
    }
    if rounded && length > 0 && end(source) - length == 1 && source.duration.0 > 1 {
        source.duration = Micros(source.duration.0 - 1);
    }
    let past = if first {
        source.start.0 < 0
    } else {
        length > 0 && end(source) > length
    };
    if grows && past {
        return Err(EditError::SourceBounds);
    }
    Ok(())
}

/// Put `rolled` in the place of the clip it was. Its markers stay on the
/// moments they were set on.
fn store(draft: &mut Draft, rolled: Rolled) -> Result<(), EditError> {
    let (track, index) = locate(draft, &rolled.clip.id)?;
    let slot = &mut draft.tracks[track].segments[index];
    let by = slot.target.start.0 - rolled.clip.target.start.0;
    *slot = rolled.clip;
    super::mark::shift_time_marks(draft, track, index, by)?;
    if let Some((id, points)) = rolled.curve {
        let id = super::own::own(draft, track, index, &id)?;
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
    Ok(())
}

/// Take the sound linked to the two clips along with their cut. A linked
/// sound cut where they were is cut where they are now, playing on in step
/// with its picture; one cut elsewhere stays, as every other linked clip
/// does. A linked clip left with nothing of its own clip over it is linked
/// to the other one, which plays there now.
///
/// `before` has the clips as they were. The links of a trim are not used
/// here: they stretch a sound over its clip without moving what it plays.
pub(super) fn follow(
    draft: &mut Draft,
    before: &Segments,
    left_id: &SegmentId,
    right_id: &SegmentId,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    let Some(cut) = before.get(right_id).map(|segment| segment.target.start) else {
        return Ok(());
    };
    let (track, index) = locate(draft, right_id)?;
    let at = draft.tracks[track].segments[index].target.start;
    if at == cut || !settings.enabled {
        return Ok(());
    }
    let sounds = |draft: &Draft, owner: &SegmentId, edge: TrimEdge| -> Vec<Segment> {
        super::linkage::following(draft, owner, settings)
            .into_iter()
            .filter(|id| id != left_id && id != right_id)
            .filter_map(|id| locate(draft, &id).ok())
            .filter(|(track, _)| draft.tracks[*track].kind == TrackType::Audio)
            .map(|(track, index)| draft.tracks[track].segments[index].clone())
            .filter(|sound| match edge {
                TrimEdge::Start => sound.target.start == cut,
                TrimEdge::End => end(&sound.target) == cut.0,
            })
            .collect()
    };
    let ending = sounds(draft, left_id, TrimEdge::End);
    let mut starting = sounds(draft, right_id, TrimEdge::Start);
    let gone = (ending.iter().find(|sound| at.0 <= sound.target.start.0))
        .or_else(|| starting.iter().find(|sound| at.0 >= end(&sound.target)));
    if let Some(sound) = gone {
        return Err(RollError::Sound {
            clip: sound.id.clone(),
        }
        .into());
    }
    for sound in ending.iter().chain(&starting) {
        let (track, _) = locate(draft, &sound.id)?;
        ensure_unlocked(draft.tracks[track].attribute)?;
    }
    let mut moved = Vec::new();
    for sound in &ending {
        let (track, _) = locate(draft, &sound.id)?;
        let row = &draft.tracks[track].segments;
        let next = starting
            .iter()
            .position(|other| row.iter().any(|segment| segment.id == other.id));
        if let Some(next) = next {
            let (a, b) = roll_both(draft, sound, &starting.remove(next), at)?;
            moved.extend([a, b]);
        } else {
            moved.push(roll_edge(draft, sound, TrimEdge::End, at)?);
        }
    }
    for sound in &starting {
        moved.push(roll_edge(draft, sound, TrimEdge::Start, at)?);
    }
    let ids: Vec<SegmentId> = moved.iter().map(|rolled| rolled.clip.id.clone()).collect();
    for rolled in moved {
        store(draft, rolled)?;
    }
    for id in &ids {
        let (track, index) = locate(draft, id)?;
        let track = &draft.tracks[track];
        ensure_clear(track, &track.segments[index], id)?;
    }
    super::linkage::hand_over(draft, left_id, right_id)?;
    super::linkage::hand_over(draft, right_id, left_id)
}
