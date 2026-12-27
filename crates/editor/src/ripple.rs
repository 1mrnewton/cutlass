//! Ripple delete and close gap: the requests that take clips out of a row,
//! or a gap out of it, and pull the later clips on that row left to fill
//! the space. Clips on other rows stay, apart from those linked to a moved
//! clip, which the session moves with it.
//!
//! With the magnet on, the main row closes up by itself and takes what rides
//! on it along, so nothing here asks for that again. What is left to pull on
//! the other rows is pulled as far as there is room.

use std::collections::{BTreeMap, HashMap, HashSet};

use cutlass_model::{Draft, LinkageSettings, Micros, SegmentId, Track, TrackAttribute, TrackId};
use cutlass_session::{Request, Session};

/// Remove `segment_ids`, in an order the session takes whichever was picked
/// first. Empty when none of the ids is on the timeline.
#[must_use]
pub fn delete_clips(draft: &Draft, segment_ids: &[SegmentId]) -> Vec<Request> {
    in_order(draft, &segment_ids.iter().collect())
        .into_iter()
        .map(|segment_id| Request::Remove { segment_id })
        .collect()
}

/// Remove `segment_ids` and pull each later clip on their rows left by the
/// length removed before it. One undo step when applied together. Empty
/// when none of the ids is on the timeline. `linkage` is how the session
/// they go to has linked clips follow.
#[must_use]
pub fn ripple_delete(
    draft: &Draft,
    linkage: LinkageSettings,
    segment_ids: &[SegmentId],
) -> Vec<Request> {
    let doomed: HashSet<&SegmentId> = segment_ids.iter().collect();
    if packs(draft) {
        return packed_delete(draft, linkage, &doomed);
    }
    let mut removes = Vec::new();
    let mut moves = Vec::new();
    for track in &draft.tracks {
        let cut: Vec<(i64, i64)> = track
            .segments
            .iter()
            .filter(|segment| doomed.contains(&segment.id))
            .map(|segment| {
                let start = segment.target.start.0;
                (start, start.saturating_add(segment.target.duration.0))
            })
            .collect();
        if cut.is_empty() {
            continue;
        }
        removes.extend(
            track
                .segments
                .iter()
                .filter(|segment| doomed.contains(&segment.id))
                .map(|segment| Request::Remove {
                    segment_id: segment.id.clone(),
                }),
        );
        let mut kept: Vec<_> = track
            .segments
            .iter()
            .filter(|segment| !doomed.contains(&segment.id))
            .collect();
        kept.sort_by_key(|segment| segment.target.start.0);
        for segment in kept {
            let start = segment.target.start.0;
            let shift = removed_before(&cut, start);
            if shift > 0 {
                moves.push(moved(&segment.id, &track.id, start - shift));
            }
        }
    }
    removes.extend(moves);
    removes
}

/// Whether the magnet closes up the main row of `draft` at every edit.
fn packs(draft: &Draft) -> bool {
    let main = draft.tracks.iter().find(|track| track.is_main());
    let open = |row: &Track| !row.attribute.contains(TrackAttribute::LOCK);
    draft.config.maintrack_adsorb && main.is_some_and(open)
}

/// [`ripple_delete`] with the magnet on. The deletes run first, on a copy,
/// to see which clips they take away and how far main brings the others.
fn packed_delete(
    draft: &Draft,
    linkage: LinkageSettings,
    doomed: &HashSet<&SegmentId>,
) -> Vec<Request> {
    let mut requests: Vec<Request> = in_order(draft, doomed)
        .into_iter()
        .map(|segment_id| Request::Remove { segment_id })
        .collect();
    let mut session = Session::open(draft.clone());
    session.set_linkage(linkage);
    // The session says why when the deletes themselves are refused.
    let Ok(after) = session.preview(&requests) else {
        return requests;
    };
    let mut pulls = HashMap::new();
    for track in draft.tracks.iter().filter(|track| !track.is_main()) {
        let cut: Vec<(i64, i64)> = track
            .segments
            .iter()
            .filter(|segment| doomed.contains(&segment.id))
            .map(|segment| (segment.target.start.0, segment.target.end().0))
            .collect();
        for segment in &track.segments {
            let start = segment.target.start.0;
            let shift = removed_before(&cut, start);
            if shift > 0 {
                pulls.insert(segment.id.clone(), (start, shift));
            }
        }
    }
    requests.extend(taken(&session, &requests, &after, &pulls).unwrap_or_default());
    requests
}

/// The moves for `pulls`, as [`pulled`] has them in `after`, that `session`
/// takes behind `before`. A pull takes the clips grouped with it along, on
/// rows that may have no room or be locked, or to before zero, where they
/// are cut: then grouped clips stay.
fn taken(
    session: &Session,
    before: &[Request],
    after: &Draft,
    pulls: &HashMap<SegmentId, (i64, i64)>,
) -> Option<Vec<Request>> {
    let lengths = |draft: &Draft| -> HashMap<SegmentId, Micros> {
        let clips = draft.tracks.iter().flat_map(|track| &track.segments);
        clips
            .map(|segment| (segment.id.clone(), segment.target.duration))
            .collect()
    };
    let whole = lengths(after);
    [true, false].into_iter().find_map(|groups| {
        let moves = pulled(after, pulls, groups);
        if moves.is_empty() {
            return None;
        }
        let all: Vec<Request> = before.iter().chain(&moves).cloned().collect();
        let pulled = session.preview(&all).ok()?;
        (lengths(&pulled) == whole).then_some(moves)
    })
}

/// The clips `doomed` in an order the session takes: one linked to another
/// goes before it, as it would go with it.
fn in_order(draft: &Draft, doomed: &HashSet<&SegmentId>) -> Vec<SegmentId> {
    let clips = draft.tracks.iter().flat_map(|track| &track.segments);
    let clips = clips.filter(|segment| doomed.contains(&segment.id));
    let mut owners: HashMap<&SegmentId, &SegmentId> = HashMap::new();
    for links in draft
        .relationships
        .iter()
        .filter(|row| row.kind == "linkage")
    {
        for pair in &links.id_to_id {
            owners.insert(&pair.dependent, &pair.owner);
        }
    }
    // How many clips each hangs from, one from another.
    let depth = |id: &SegmentId| {
        let up = std::iter::successors(Some(id), |id| owners.get(id).copied());
        up.take(owners.len() + 1).count()
    };
    let mut ids: Vec<SegmentId> = clips.map(|segment| segment.id.clone()).collect();
    ids.sort_by_cached_key(|id| std::cmp::Reverse(depth(id)));
    ids
}

/// Pull each clip of `pulls`, which holds where it started and how far left
/// it is to go, on its row in `draft`. One that is gone, or that main has
/// moved already, is left alone, as is one grouped with a main clip, which
/// goes only where that does, and without `groups` any grouped one. One with
/// another clip in its way stops there.
fn pulled(draft: &Draft, pulls: &HashMap<SegmentId, (i64, i64)>, groups: bool) -> Vec<Request> {
    let main = draft.tracks.iter().filter(|track| track.is_main());
    let held: HashSet<&str> = main
        .flat_map(|track| &track.segments)
        .map(|segment| segment.group_id.as_str())
        .filter(|group| !group.is_empty())
        .collect();
    let mut moves = Vec::new();
    for track in draft.tracks.iter().filter(|track| !track.is_main()) {
        let mut row: BTreeMap<i64, i64> = track
            .segments
            .iter()
            .map(|segment| (segment.target.start.0, segment.target.end().0))
            .collect();
        let mut clips: Vec<_> = track.segments.iter().collect();
        clips.sort_by_key(|segment| segment.target.start.0);
        for segment in clips {
            let (start, end) = (segment.target.start.0, segment.target.end().0);
            let Some((was, shift)) = pulls.get(&segment.id) else {
                continue;
            };
            let group = segment.group_id.as_str();
            let stays = held.contains(group) || (!groups && !group.is_empty());
            if *was != start || stays {
                continue;
            }
            row.remove(&start);
            let before = |time: i64| row.range(..time).next_back().map_or(0, |(_, end)| *end);
            let to = (start - shift).max(0);
            let free = before(to + (end - start)) <= to;
            let to = if free { to } else { to.max(before(start)) };
            let to = to.min(start);
            row.insert(to, to + (end - start));
            if to < start {
                moves.push(moved(&segment.id, &track.id, to));
            }
        }
    }
    moves
}

/// The empty stretch on row `track_id` that `time` is in: from the end of
/// the clip before it, or the start, to the start of the clip after it.
/// `None` on a clip or past the last one.
#[must_use]
pub fn gap_at(draft: &Draft, track_id: &TrackId, time: Micros) -> Option<(Micros, Micros)> {
    let track = draft.tracks.iter().find(|track| &track.id == track_id)?;
    let mut start = 0_i64;
    let mut spans: Vec<(i64, i64)> = track
        .segments
        .iter()
        .map(|segment| {
            let from = segment.target.start.0;
            (from, from.saturating_add(segment.target.duration.0))
        })
        .collect();
    spans.sort_unstable();
    for (from, to) in spans {
        if time.0 < from {
            return (time.0 >= start).then_some((Micros(start), Micros(from)));
        }
        start = start.max(to);
    }
    None
}

/// Pull every clip after the gap at `time` on row `track_id` left by the
/// gap's length. Empty when there is no gap there. `linkage` is as in
/// [`ripple_delete`].
#[must_use]
pub fn close_gap(
    draft: &Draft,
    linkage: LinkageSettings,
    track_id: &TrackId,
    time: Micros,
) -> Vec<Request> {
    let Some((start, end)) = gap_at(draft, track_id, time) else {
        return Vec::new();
    };
    let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) else {
        return Vec::new();
    };
    let shift = end.0 - start.0;
    let mut later: Vec<_> = track
        .segments
        .iter()
        .filter(|segment| segment.target.start.0 >= end.0)
        .collect();
    if packs(draft) {
        let pulls = later
            .iter()
            .map(|segment| (segment.id.clone(), (segment.target.start.0, shift)))
            .collect();
        let mut session = Session::open(draft.clone());
        session.set_linkage(linkage);
        if let Some(moves) = taken(&session, &[], draft, &pulls) {
            return moves;
        }
        // Asked for as it is, so the session says why not.
    }
    later.sort_by_key(|segment| segment.target.start.0);
    later
        .into_iter()
        .map(|segment| moved(&segment.id, track_id, segment.target.start.0 - shift))
        .collect()
}

/// How much of the removed spans `cut` lies before `time`.
fn removed_before(cut: &[(i64, i64)], time: i64) -> i64 {
    cut.iter()
        .map(|&(from, to)| (to.min(time) - from).max(0))
        .sum()
}

fn moved(segment_id: &SegmentId, track_id: &TrackId, start: i64) -> Request {
    Request::Move {
        segment_id: segment_id.clone(),
        track_id: track_id.clone(),
        start: Micros(start.max(0)),
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Segment, TimeRange, Track};
    use cutlass_session::Session;

    use super::*;

    /// An overlay row with clips at 0–1, 2–3 and 5–6 seconds, and a main
    /// row clip that stays put.
    fn draft() -> Draft {
        let mut draft = Draft::empty("D");
        draft.config.maintrack_adsorb = false;
        draft.tracks[0]
            .segments
            .push(Segment::new("main", "m", TimeRange::new(0, 9_000_000)));
        let mut row = Track::main("row");
        for (id, start) in [("a", 0), ("b", 2_000_000), ("c", 5_000_000)] {
            row.segments
                .push(Segment::new(id, "m", TimeRange::new(start, 1_000_000)));
        }
        draft.tracks.push(row);
        draft
    }

    fn starts(draft: &Draft) -> Vec<(String, i64)> {
        draft.tracks[1]
            .segments
            .iter()
            .map(|segment| (segment.id.as_str().to_owned(), segment.target.start.0))
            .collect()
    }

    #[test]
    fn a_ripple_delete_pulls_the_later_clips_on_its_row_left() {
        let draft = draft();
        let requests = ripple_delete(&draft, LinkageSettings::default(), &[SegmentId::new("a")]);
        let mut session = Session::open(draft);
        session.apply(0, &requests).unwrap();
        assert_eq!(
            starts(session.draft()),
            [("b".to_owned(), 1_000_000), ("c".to_owned(), 4_000_000)]
        );
        assert_eq!(
            session.draft().tracks[0].segments[0].target.start,
            Micros(0)
        );
        session.undo().unwrap();
        assert_eq!(starts(session.draft()).len(), 3);
    }

    #[test]
    fn deleting_two_clips_pulls_each_later_one_by_what_went_before_it() {
        let draft = draft();
        let requests = ripple_delete(
            &draft,
            LinkageSettings::default(),
            &[SegmentId::new("a"), SegmentId::new("b")],
        );
        let mut session = Session::open(draft);
        session.apply(0, &requests).unwrap();
        assert_eq!(starts(session.draft()), [("c".to_owned(), 3_000_000)]);
        assert!(
            ripple_delete(
                session.draft(),
                session.linkage(),
                &[SegmentId::new("gone")]
            )
            .is_empty()
        );
    }

    #[test]
    fn a_gap_closes_and_the_clips_after_it_move_up() {
        let draft = draft();
        let row = TrackId::new("row");
        assert_eq!(
            gap_at(&draft, &row, Micros(3_500_000)),
            Some((Micros(3_000_000), Micros(5_000_000)))
        );
        assert_eq!(gap_at(&draft, &row, Micros(500_000)), None);
        assert_eq!(gap_at(&draft, &row, Micros(7_000_000)), None);
        let requests = close_gap(&draft, LinkageSettings::default(), &row, Micros(3_500_000));
        let mut session = Session::open(draft);
        session.apply(0, &requests).unwrap();
        assert_eq!(
            starts(session.draft()),
            [
                ("a".to_owned(), 0),
                ("b".to_owned(), 2_000_000),
                ("c".to_owned(), 3_000_000)
            ]
        );
        assert!(close_gap(session.draft(), session.linkage(), &row, Micros(500_000)).is_empty());
    }

    /// The magnet on: `a`, `b` and `c` of three seconds on main, and an
    /// overlay row. `linked` are pairs of an owner and what follows it.
    fn packed(over: &[(&str, i64, i64)], linked: &[(&str, &str)]) -> Session {
        const SECOND: i64 = 1_000_000;
        let mut draft = Draft::empty("D");
        let clip = |id: &str, start: i64, length: i64| {
            Segment::new(id, "m", TimeRange::new(start * SECOND, length * SECOND))
        };
        let main = &mut draft.tracks[0].segments;
        main.extend([clip("a", 0, 3), clip("b", 3, 3), clip("c", 6, 3)]);
        let mut row = Track::main("over");
        row.flag = cutlass_model::TrackFlag::SubVideo;
        row.segments.extend(
            over.iter()
                .map(|(id, start, length)| clip(id, *start, *length)),
        );
        draft.tracks.insert(0, row);
        let mut session = Session::open(draft);
        for (owner, dependent) in linked {
            let link = Request::Link {
                owner: (*owner).into(),
                dependent: (*dependent).into(),
            };
            session.apply(session.revision(), &[link]).unwrap();
        }
        session
    }

    fn placed(session: &Session, row: usize) -> Vec<(&str, i64)> {
        let clips = session.draft().tracks[row].segments.iter();
        clips
            .map(|clip| (clip.id.as_str(), clip.target.start.0 / 100_000))
            .collect()
    }

    fn deleted(session: &mut Session, ids: &[&str]) {
        let ids: Vec<SegmentId> = ids.iter().map(|id| (*id).into()).collect();
        let requests = ripple_delete(session.draft(), session.linkage(), &ids);
        session.apply(session.revision(), &requests).unwrap();
    }

    #[test]
    fn with_the_magnet_on_a_clip_goes_with_its_main_clip_and_not_once_more() {
        // `x` is linked to `a`, so it is gone when `a` is, and `z` is not.
        let over = [("x", 0, 1), ("y", 2, 1), ("z", 7, 1)];
        let mut session = packed(&over, &[("a", "x"), ("a", "y"), ("c", "z")]);
        let before = session.draft().clone();
        deleted(&mut session, &["a", "x"]);
        assert_eq!(placed(&session, 0), [("z", 40)]);
        assert_eq!(placed(&session, 1), [("b", 0), ("c", 30)]);
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_clip_that_follows_nothing_is_pulled_as_far_as_there_is_room() {
        // Main brings `r` to 4, where `f` would go. `g` has its room.
        let over = [("x", 0, 1), ("f", 5, 1), ("r", 7, 1), ("g", 9, 1)];
        let mut session = packed(&over, &[("c", "r")]);
        deleted(&mut session, &["a", "x"]);
        assert_eq!(placed(&session, 0), [("r", 40), ("f", 50), ("g", 80)]);
    }

    #[test]
    fn a_pulled_clip_leaves_its_group_when_that_has_no_room() {
        // `f` would take `h` onto `n`, and main holds `m` where it is.
        let mut session = packed(&[("x", 0, 1), ("f", 2, 1), ("m", 4, 1)], &[]);
        let mut draft = session.draft().clone();
        let mut row = draft.tracks[0].clone();
        row.id = "other".into();
        row.segments = vec![
            Segment::new("n", "m", TimeRange::new(0, 1_000_000)),
            Segment::new("h", "m", TimeRange::new(1_000_000, 1_000_000)),
        ];
        draft.tracks.insert(1, row);
        for (track, clip, group) in [(0, 1, "g"), (1, 1, "g"), (0, 2, "held"), (2, 1, "held")] {
            draft.tracks[track].segments[clip].group_id = group.to_owned();
        }
        session = Session::open(draft);
        deleted(&mut session, &["x"]);
        assert_eq!(placed(&session, 0), [("f", 20), ("m", 40)]);
        assert_eq!(placed(&session, 1), [("n", 0), ("h", 10)]);
    }

    #[test]
    fn a_gap_closes_up_to_a_clip_that_main_holds() {
        // `m` is grouped with `b`, which does not move, so `f` stops at it.
        let session = packed(&[("x", 0, 1), ("m", 3, 1), ("f", 5, 1)], &[]);
        let mut draft = session.draft().clone();
        draft.tracks[0].segments[1].group_id = "held".to_owned();
        draft.tracks[1].segments[1].group_id = "held".to_owned();
        let mut session = Session::open(draft);
        let row = TrackId::new("over");
        let gap = Micros(1_500_000);
        let requests = close_gap(session.draft(), session.linkage(), &row, gap);
        session.apply(0, &requests).unwrap();
        assert_eq!(placed(&session, 0), [("x", 0), ("m", 30), ("f", 40)]);
        assert_eq!(placed(&session, 1), [("a", 0), ("b", 30), ("c", 60)]);
    }
}
