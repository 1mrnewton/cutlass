//! Copy and paste of clips. A copy keeps each clip, its row, its gap to the
//! earliest copied clip, and its own markers and beats. A paste places the
//! copies at a time with fresh ids, as one undo step.
//!
//! A pasted clip goes on the row it was copied from when that row is clear
//! where it lands. When a clip is in the way it goes on the nearest row of
//! the same kind above that is clear, and on a new row when none is. The
//! new row opens just above the row the clip was copied from. Nothing on
//! the timeline moves to make room.
//!
//! A row that held only the clips that were cut goes with them. Their
//! paste opens a row of the same kind where that one stood, between the
//! rows that were beside it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cutlass_model::{
    Draft, MaterialId, Materials, Micros, Segment, SegmentId, TimeMarkItem, TimeRange, Track,
    TrackAttribute, TrackFlag, TrackId, TrackType, beat_timeline_time, segment_beats,
    segment_time_mark, time_mark_items, track_holds_beats, user_beats,
};
use cutlass_session::{Request, lane_fits, new_lane_index};

/// One clip kept for paste.
#[derive(Clone, Debug, PartialEq)]
pub struct CopiedClip {
    pub track_id: TrackId,
    /// The kind of its row, and the rows just above and below it, so a
    /// paste can open the row again where it stood once it is gone.
    pub kind: TrackType,
    pub above: Option<TrackId>,
    pub below: Option<TrackId>,
    /// Its start after the earliest copied clip's start.
    pub offset: Micros,
    /// The clip without its own marker and beat materials.
    pub segment: Segment,
    /// Offsets from the clip start. A paste stores them on a new material.
    pub marks: Vec<TimeMarkItem>,
    /// Source times. A paste stores them on a new material.
    pub beats: Vec<i64>,
    /// What the copied clips use, one set for all of them. A cut takes a
    /// title's words and a clip's fade off the project with the clip, so a
    /// paste puts back what is missing.
    pub materials: Arc<Materials>,
}

/// Why a copy or a paste does nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipboardMiss {
    /// No selected clip is on the timeline, or nothing was copied.
    Empty,
    /// A clip's row is locked.
    Locked,
}

/// Copy the selected clips in row order.
pub fn copy_clips(
    draft: &Draft,
    selection: &[SegmentId],
) -> Result<Vec<CopiedClip>, ClipboardMiss> {
    let mut copies = Vec::new();
    for (index, track) in draft.tracks.iter().enumerate() {
        let beside = |index: Option<usize>| {
            index
                .and_then(|index| draft.tracks.get(index))
                .map(|track| track.id.clone())
        };
        for segment in &track.segments {
            if !selection.contains(&segment.id) {
                continue;
            }
            if track.attribute.contains(TrackAttribute::LOCK) {
                return Err(ClipboardMiss::Locked);
            }
            let mark_raw = segment_time_mark(&draft.materials, segment);
            let beat_raw = segment_beats(&draft.materials, segment);
            let marks = mark_raw.map(time_mark_items).unwrap_or_default();
            let beats = match beat_raw {
                Some(raw) if track_holds_beats(&track.kind) => user_beats(raw),
                _ => Vec::new(),
            };
            let owned: Vec<&str> = mark_raw
                .iter()
                .chain(beat_raw.iter())
                .map(|raw| raw.id.as_str())
                .collect();
            let mut segment = segment.clone();
            segment
                .extra_material_refs
                .retain(|ref_id| !owned.contains(&ref_id.as_str()));
            copies.push(CopiedClip {
                track_id: track.id.clone(),
                kind: track.kind.clone(),
                above: beside(index.checked_sub(1)),
                below: beside(index.checked_add(1)),
                offset: segment.target.start,
                segment,
                marks,
                beats,
                materials: Arc::default(),
            });
        }
    }
    let earliest = copies
        .iter()
        .map(|item| item.offset.0)
        .min()
        .ok_or(ClipboardMiss::Empty)?;
    for item in &mut copies {
        item.offset = Micros(item.offset.0.saturating_sub(earliest));
    }
    let kept = Arc::new(used_from(&draft.materials, &copies));
    for item in &mut copies {
        item.materials = Arc::clone(&kept);
    }
    Ok(copies)
}

/// The materials of `pool` that the clips of `copies` use.
fn used_from(pool: &Materials, copies: &[CopiedClip]) -> Materials {
    let named: HashSet<&str> = copies
        .iter()
        .flat_map(|item| {
            let own = &item.segment.material_id;
            item.segment.extra_material_refs.iter().chain([own])
        })
        .map(MaterialId::as_str)
        .collect();
    let mut kept = pool.clone();
    kept.retain(|id| named.contains(id));
    kept
}

/// After `requests` from [`paste_requests`] have landed on `draft`: each
/// copy whose own row is gone takes the row its paste went to as its own,
/// with that row's neighbours. The next paste then looks to that row first
/// instead of opening another.
pub fn rehome(copies: &mut [CopiedClip], requests: &[Request], draft: &Draft) {
    let landed = requests.iter().filter_map(|request| match request {
        Request::Place { track_id, .. } => Some(track_id),
        _ => None,
    });
    for (item, row) in copies.iter_mut().zip(landed) {
        let at = |id: &TrackId| draft.tracks.iter().position(|track| &track.id == id);
        if at(&item.track_id).is_some() {
            continue;
        }
        let Some(index) = at(row) else {
            continue;
        };
        let beside = |index: Option<usize>| {
            index
                .and_then(|index| draft.tracks.get(index))
                .map(|track| track.id.clone())
        };
        item.track_id = row.clone();
        item.above = beside(index.checked_sub(1));
        item.below = beside(index.checked_add(1));
    }
}

/// Point each pasted clip at the copy of its partner, the clip it shows
/// through or an effect is bound to, when that was pasted with it. A matte
/// whose source was not, and is gone, is left off, as deleting its source
/// takes it off.
fn keep_partners(
    draft: &Draft,
    copies: &[CopiedClip],
    pasted: &[SegmentId],
    places: &mut [Request],
) {
    let copy_of = |id: &SegmentId| {
        let mut pairs = copies.iter().zip(pasted);
        pairs
            .find(|(item, _)| &item.segment.id == id)
            .map(|(_, copy)| copy.clone())
    };
    let stands = |id: &SegmentId| {
        let mut clips = draft.tracks.iter().flat_map(|track| &track.segments);
        clips.any(|clip| &clip.id == id)
    };
    for request in places {
        let Request::Place { segment, .. } = request else {
            continue;
        };
        if let Some(copy) = segment.bound_clip().as_ref().and_then(copy_of) {
            segment.bind_to(Some(&copy));
        }
        if let Some(matte) = segment.matte.as_mut() {
            if let Some(copy) = copy_of(&matte.source) {
                matte.source = copy;
            } else if !stands(&matte.source) {
                segment.matte = None;
            }
        }
    }
}

/// Whether `range` runs into a clip already on `track`, or one this paste
/// has put there. A range that cannot be compared counts as taken.
fn taken(
    track: Option<&Track>,
    track_id: &TrackId,
    range: &TimeRange,
    pasted: &[(TrackId, TimeRange)],
) -> bool {
    let hits = |other: &TimeRange| range.overlaps(other).unwrap_or(true);
    track.is_some_and(|track| track.segments.iter().any(|segment| hits(&segment.target)))
        || pasted
            .iter()
            .any(|(on, other)| on == track_id && hits(other))
}

/// Duplicate after the rightmost selected clip, leaving the clipboard alone.
pub fn duplicate_requests(
    draft: &Draft,
    selection: &[SegmentId],
    fresh: &mut dyn FnMut(&str) -> String,
) -> Result<(Vec<Request>, Vec<SegmentId>), ClipboardMiss> {
    let copies = copy_clips(draft, selection)?;
    let at = copies
        .iter()
        .map(|item| item.segment.target.end())
        .max_by_key(|time| time.0)
        .ok_or(ClipboardMiss::Empty)?;
    paste_requests(draft, &copies, at, fresh)
}

/// The requests that paste `copies` from `at` (time zero at the earliest),
/// and the new clips' ids. `fresh` makes an unused id from a prefix such as
/// `seg` or `track`. Markers past a clip's end and beats outside it are
/// dropped. A clip whose row is taken where it lands goes on the nearest
/// clear row of its kind above, or on a new row this paste opens just
/// above the row it was copied from.
pub fn paste_requests(
    draft: &Draft,
    copies: &[CopiedClip],
    at: Micros,
    fresh: &mut dyn FnMut(&str) -> String,
) -> Result<(Vec<Request>, Vec<SegmentId>), ClipboardMiss> {
    if copies.is_empty() {
        return Err(ClipboardMiss::Empty);
    }
    // A row that is gone is opened again further down; one that is there
    // and locked refuses.
    for item in copies {
        let locked = draft
            .tracks
            .iter()
            .find(|track| track.id == item.track_id)
            .is_some_and(|track| track.attribute.contains(TrackAttribute::LOCK));
        if locked {
            return Err(ClipboardMiss::Locked);
        }
    }
    let at = at.0.max(0);
    let mut places = Vec::new();
    let mut restore = Materials::default();
    let mut restored = HashMap::new();
    let mut groups = HashMap::new();
    let mut marks = Vec::new();
    let mut beats = Vec::new();
    let mut ids = Vec::new();
    let rows = crate::lanes_for(draft, true);
    // Where this paste has put a clip so far, and the rows it has opened,
    // each with the row its clips were copied from.
    let mut pasted: Vec<(TrackId, TimeRange)> = Vec::new();
    let mut opened: Vec<(TrackId, TrackId)> = Vec::new();
    // The rows top to bottom as they will stand once this paste's new rows
    // are in, so each new row is asked for at the place it ends up.
    // Each stands for its row by id, kind and flag, which is all a new
    // row's place is read from.
    let mut order: Vec<Track> = draft
        .tracks
        .iter()
        .map(|track| {
            let mut row = Track::main(track.id.clone());
            row.kind = track.kind.clone();
            row.flag = track.flag;
            row
        })
        .collect();
    for item in copies {
        let id = SegmentId::new(fresh("seg"));
        let start = at.saturating_add(item.offset.0);
        let mut segment = item.segment.clone();
        segment.id = id.clone();
        if !segment.group_id.is_empty() {
            segment.group_id = groups
                .entry(segment.group_id)
                .or_insert_with(|| fresh("group"))
                .clone();
        }
        // Keep references to unchanged media. If a material changed after
        // Copy, restore the snapshot under a new id. A compound always
        // gets its own child, even while the two drafts still match.
        for reference in segment
            .extra_material_refs
            .iter_mut()
            .chain([&mut segment.material_id])
        {
            let Some(saved) = item.materials.get(reference.as_str()) else {
                continue;
            };
            let nested = matches!(saved, cutlass_model::MaterialRef::Draft(_));
            let current = draft.materials.get(reference.as_str());
            if current == Some(saved) && !nested {
                continue;
            }
            if !nested && let Some(previous) = restored.get(reference) {
                *reference = MaterialId::clone(previous);
                continue;
            }
            let mut pool = item.materials.only(reference.as_str());
            let mut target = reference.clone();
            if current.is_some() || restore.get(reference.as_str()).is_some() {
                target = MaterialId::new(fresh("material"));
                if !pool.copy_as(reference.as_str(), &target) {
                    return Err(ClipboardMiss::Empty);
                }
                pool.retain(|id| id == target.as_str());
            }
            if nested
                && let Some(child) = pool.drafts.first_mut().and_then(|m| m.draft.as_deref_mut())
            {
                child.id = fresh("draft").into();
            }
            restore.absorb(pool);
            restored.insert(reference.clone(), target.clone());
            *reference = target;
        }
        segment.target = TimeRange::new(start, segment.target.duration.0);
        let duration = segment.target.duration.0;
        for mark in &item.marks {
            if (0..duration).contains(&mark.start.0) {
                let time = Micros(start.saturating_add(mark.start.0));
                marks.push((id.clone(), time, mark.color.clone()));
            }
        }
        for source in &item.beats {
            if beat_timeline_time(&segment, *source).is_some() {
                beats.push((id.clone(), Micros(*source)));
            }
        }
        let range = segment.target.clone();
        let track_of = |id: &TrackId| draft.tracks.iter().find(|track| &track.id == id);
        let clear = |id: &TrackId, pasted: &[(TrackId, TimeRange)]| {
            !taken(track_of(id), id, &range, pasted)
        };
        let own = rows.iter().find(|lane| lane.track_id == item.track_id);
        let above = own.and_then(|own| {
            rows.iter()
                .rev()
                .filter(|lane| lane.row < own.row && lane.kind == own.kind)
                .find(|lane| {
                    track_of(&lane.track_id)
                        .is_some_and(|track| !track.attribute.contains(TrackAttribute::LOCK))
                })
        });
        let track_id = if own.is_some() && clear(&item.track_id, &pasted) {
            item.track_id.clone()
        } else if let Some(lane) = above.filter(|lane| clear(&lane.track_id, &pasted)) {
            lane.track_id.clone()
        } else if let Some((_, row)) = opened
            .iter()
            .find(|(from, row)| from == &item.track_id && clear(row, &pasted))
        {
            row.clone()
        } else {
            let row = TrackId::new(fresh("track"));
            let at_row = |id: &TrackId| order.iter().position(|row| &row.id == id);
            // Just above the row the clip was copied from; for a row that
            // is gone, where it stood between its neighbours.
            let wanted = at_row(&item.track_id)
                .or_else(|| item.below.as_ref().and_then(at_row))
                .or_else(|| {
                    item.above
                        .as_ref()
                        .and_then(at_row)
                        .map(|above| above.saturating_add(1))
                });
            let index = wanted
                .filter(|index| lane_fits(&order, &item.kind, *index))
                .unwrap_or_else(|| new_lane_index(&order, &item.kind));
            let mut opening = Track::main(row.clone());
            opening.kind = item.kind.clone();
            opening.flag = if matches!(item.kind, TrackType::Video | TrackType::Mixed) {
                TrackFlag::SubVideo
            } else {
                TrackFlag::None
            };
            order.insert(index.min(order.len()), opening);
            places.push(Request::InsertTrackAt {
                track_id: row.clone(),
                kind: item.kind.clone(),
                index,
            });
            opened.push((item.track_id.clone(), row.clone()));
            row
        };
        pasted.push((track_id.clone(), range));
        places.push(Request::Place {
            track_id,
            segment: Box::new(segment),
        });
        ids.push(id);
    }
    if !restore.by_id().is_empty() {
        places.insert(
            0,
            Request::RestoreMaterials {
                materials: Box::new(restore),
            },
        );
    }
    keep_partners(draft, copies, &ids, &mut places);
    for (segment_id, at, color) in marks {
        places.push(Request::AddTimeMark {
            segment_id: Some(segment_id),
            at,
            color,
            material_id: MaterialId::new(fresh("time-mark")),
        });
    }
    for (segment_id, source) in beats {
        places.push(Request::AddBeat {
            segment_id,
            source,
            material_id: MaterialId::new(fresh("beats")),
        });
    }
    Ok((places, ids))
}

#[cfg(test)]
mod tests {
    use cutlass_session::Session;

    use super::*;

    fn animated_title() -> (Session, SegmentId) {
        let mut session = session();
        let id = SegmentId::new("title");
        let key = |offset, value| Request::KeyValues {
            segment_id: id.clone(),
            offset: Micros(offset),
            values: vec![("KFTypePositionX".into(), value)],
        };
        session
            .apply(
                0,
                &[
                    Request::AddText {
                        track_id: "titles".into(),
                        segment_id: id.clone(),
                        material_id: "words".into(),
                        start: Micros(0),
                        duration: Micros(1_500_000),
                        content: "Title ✨".into(),
                        face: "Inter-Regular".into(),
                    },
                    key(0, 0.0),
                    key(1_000_000, 1.0),
                    ease(&id, "Ease In"),
                ],
            )
            .unwrap();
        (session, id)
    }

    fn ease(id: &SegmentId, name: &str) -> Request {
        Request::SetKeyframeGraph {
            segment_id: id.clone(),
            offset: Micros(1_000_000),
            graph: Some(name.into()),
            properties: vec!["KFTypePositionX".into()],
        }
    }

    fn segment<'a>(draft: &'a Draft, id: &SegmentId) -> &'a Segment {
        draft
            .tracks
            .iter()
            .flat_map(|row| &row.segments)
            .find(|clip| clip.id == *id)
            .unwrap()
    }

    #[test]
    fn paste_keeps_the_words_at_copy_time() {
        let (mut session, id) = animated_title();
        let copies = copy_clips(session.draft(), std::slice::from_ref(&id)).unwrap();
        session
            .apply(
                session.revision(),
                &[Request::SetTextContent {
                    segment_id: id.clone(),
                    content: "Changed".into(),
                }],
            )
            .unwrap();
        let (plan, ids) =
            paste_requests(session.draft(), &copies, Micros(2_000_000), &mut counter()).unwrap();
        session.apply(session.revision(), &plan).unwrap();
        let words = |id| {
            let draft = session.draft();
            let material = &segment(draft, id).material_id;
            draft
                .materials
                .texts
                .iter()
                .find(|text| text.id == *material)
                .unwrap()
                .words()
                .unwrap()
                .into_owned()
        };
        assert_eq!(words(&id), "Changed");
        assert_eq!(words(&ids[0]), "Title ✨");
    }

    #[test]
    fn duplicate_starts_after_the_selection_and_preserves_its_gaps() {
        let mut session = session();
        let before = session.draft().clone();
        let (requests, ids) =
            duplicate_requests(&before, &["a".into(), "b".into()], &mut counter()).unwrap();
        session.apply(0, &requests).unwrap();
        assert_eq!(
            segment(session.draft(), &ids[0]).target.start,
            Micros(4_000_000)
        );
        assert_eq!(
            segment(session.draft(), &ids[1]).target.start,
            Micros(6_000_000)
        );
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn duplicated_groups_do_not_select_the_original_clips() {
        let mut draft = session().draft().clone();
        for clip in &mut draft.tracks[0].segments {
            clip.group_id = "original".into();
        }
        let (requests, ids) =
            duplicate_requests(&draft, &["a".into(), "b".into()], &mut counter()).unwrap();
        let mut session = Session::open(draft);
        session.apply(0, &requests).unwrap();
        let copied = &segment(session.draft(), &ids[0]).group_id;
        assert!(!copied.is_empty());
        assert_ne!(copied, "original");
        assert_eq!(copied, &segment(session.draft(), &ids[1]).group_id);
    }

    fn session() -> Session {
        let mut draft = Draft::empty("D");
        draft
            .materials
            .videos
            .push(cutlass_model::MaterialVideo::new("m"));
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = TrackId::new("main");
        for (id, start) in [("a", 1_000_000), ("b", 3_000_000)] {
            draft.tracks[0]
                .segments
                .push(Segment::new(id, "m", TimeRange::new(start, 1_000_000)));
        }
        Session::open(draft)
    }

    fn counter() -> impl FnMut(&str) -> String {
        let mut next = 0;
        move |prefix| {
            next += 1;
            format!("{prefix}-{next}")
        }
    }

    #[test]
    fn a_paste_keeps_the_gap_and_lands_as_one_step() {
        let mut session = session();
        let copies =
            copy_clips(session.draft(), &[SegmentId::new("a"), SegmentId::new("b")]).unwrap();
        assert_eq!(copies[1].offset, Micros(2_000_000));
        let (requests, ids) =
            paste_requests(session.draft(), &copies, Micros(10_000_000), &mut counter()).unwrap();
        assert_eq!(ids, vec![SegmentId::new("seg-1"), SegmentId::new("seg-2")]);
        let revision = session.revision();
        session.apply(revision, &requests).unwrap();
        let starts: Vec<i64> = session.draft().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.target.start.0)
            .collect();
        assert!(starts.contains(&10_000_000) && starts.contains(&12_000_000));
        assert_eq!(session.revision(), revision + 1);
    }

    fn rows(session: &Session) -> Vec<(String, Vec<(i64, i64)>)> {
        session
            .draft()
            .tracks
            .iter()
            .map(|track| {
                let mut clips: Vec<(i64, i64)> = track
                    .segments
                    .iter()
                    .map(|segment| (segment.target.start.0, segment.target.duration.0))
                    .collect();
                clips.sort_unstable();
                (track.id.as_str().to_owned(), clips)
            })
            .collect()
    }

    #[test]
    fn a_paste_onto_a_clip_goes_on_a_new_row_and_moves_nothing() {
        for magnet in [false, true] {
            let mut session = session();
            if magnet {
                let revision = session.revision();
                session
                    .apply(revision, &[Request::SetMagnet { on: true }])
                    .unwrap();
            }
            let before = rows(&session);
            let copies = copy_clips(session.draft(), &[SegmentId::new("a")]).unwrap();
            // The playhead is inside the second clip of the same row.
            let at = session.draft().tracks[0].segments[1].target.start.0 + 500_000;
            let mut fresh = counter();
            let (requests, ids) =
                paste_requests(session.draft(), &copies, Micros(at), &mut fresh).unwrap();
            assert!(
                matches!(requests[0], Request::InsertTrackAt { ref kind, .. }
                    if *kind == session.draft().tracks[0].kind),
                "{requests:?}"
            );
            let revision = session.revision();
            session.apply(revision, &requests).unwrap();
            assert_eq!(session.revision(), revision + 1, "one undo step");
            let after = rows(&session);
            assert_eq!(after.len(), 2, "magnet {magnet}: {after:?}");
            // The new row is above, holding the copy where the playhead is.
            assert_eq!(after[0].1, vec![(at, 1_000_000)]);
            assert_eq!(after[1], before[0], "the row pasted over is as it was");
            assert_eq!(ids.len(), 1);

            // Pasted there again, the row just opened is taken too, so
            // another opens; pasted where it is clear, the copy goes home.
            let (again, _) =
                paste_requests(session.draft(), &copies, Micros(at), &mut fresh).unwrap();
            assert!(matches!(again[0], Request::InsertTrackAt { .. }));
            let (clear, _) =
                paste_requests(session.draft(), &copies, Micros(20_000_000), &mut fresh).unwrap();
            assert!(
                matches!(&clear[0], Request::Place { track_id, .. } if track_id.as_str() == "main"),
                "{clear:?}"
            );
        }
    }

    #[test]
    fn a_paste_takes_the_clear_row_above_before_opening_one() {
        let mut session = session();
        let revision = session.revision();
        let kind = session.draft().tracks[0].kind.clone();
        session
            .apply(
                revision,
                &[
                    Request::InsertTrack {
                        track_id: TrackId::new("upper"),
                        kind: kind.clone(),
                    },
                    Request::InsertTrack {
                        track_id: TrackId::new("sound"),
                        kind: TrackType::Audio,
                    },
                ],
            )
            .unwrap();
        let copies =
            copy_clips(session.draft(), &[SegmentId::new("a"), SegmentId::new("b")]).unwrap();
        // Both copies land on clips of their own row: a at 1s, b at 3s.
        let mut fresh = counter();
        let (requests, _) =
            paste_requests(session.draft(), &copies, Micros(1_200_000), &mut fresh).unwrap();
        let on: Vec<&str> = requests
            .iter()
            .filter_map(|request| match request {
                Request::Place { track_id, .. } => Some(track_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            on,
            ["upper", "upper"],
            "a row of another kind is passed over"
        );
        assert!(
            !requests
                .iter()
                .any(|request| matches!(request, Request::InsertTrackAt { .. }))
        );
        let revision = session.revision();
        session.apply(revision, &requests).unwrap();

        // The row above now taken there, and locked besides, a new one opens
        // and both copies share it.
        let mut draft = session.draft().clone();
        let upper = draft
            .tracks
            .iter_mut()
            .find(|track| track.id.as_str() == "upper")
            .unwrap();
        upper.segments.clear();
        upper.attribute = TrackAttribute(TrackAttribute::LOCK);
        let (requests, _) = paste_requests(&draft, &copies, Micros(1_200_000), &mut fresh).unwrap();
        let opened: Vec<&TrackId> = requests
            .iter()
            .filter_map(|request| match request {
                Request::InsertTrackAt { track_id, .. } => Some(track_id),
                _ => None,
            })
            .collect();
        assert_eq!(opened.len(), 1, "{requests:?}");
        assert!(requests.iter().all(|request| match request {
            Request::Place { track_id, .. } => track_id == opened[0],
            _ => true,
        }));
    }

    #[test]
    fn a_new_row_opens_just_above_the_row_the_clip_was_copied_from() {
        // Top to bottom: a full overlay, the row copied from, another
        // overlay, main, and a sound row under main.
        let mut draft = session().draft().clone();
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new("tone"),
            ..Default::default()
        });
        let mut session = Session::open(draft);
        let kind = session.draft().tracks[0].kind.clone();
        let revision = session.revision();
        let overlay = |id: &str| Request::InsertTrackAt {
            track_id: TrackId::new(id),
            kind: kind.clone(),
            index: 0,
        };
        session
            .apply(
                revision,
                &[
                    overlay("low"),
                    overlay("from"),
                    overlay("top"),
                    Request::InsertTrack {
                        track_id: TrackId::new("sound"),
                        kind: TrackType::Audio,
                    },
                    Request::Place {
                        track_id: TrackId::new("top"),
                        segment: Box::new(Segment::new("t", "m", TimeRange::new(0, 9_000_000))),
                    },
                    Request::Place {
                        track_id: TrackId::new("from"),
                        segment: Box::new(Segment::new("f", "m", TimeRange::new(0, 1_000_000))),
                    },
                    Request::Place {
                        track_id: TrackId::new("sound"),
                        segment: Box::new(Segment::new("s", "tone", TimeRange::new(0, 1_000_000))),
                    },
                ],
            )
            .unwrap();
        let order = |session: &Session| -> Vec<String> {
            session
                .draft()
                .tracks
                .iter()
                .map(|track| track.id.as_str().to_owned())
                .collect()
        };
        assert_eq!(order(&session), ["top", "from", "low", "main", "sound"]);

        // The overlay clip and the sound clip pasted onto themselves: each
        // new row sits right above its own, not at the top of the stack.
        let copies =
            copy_clips(session.draft(), &[SegmentId::new("f"), SegmentId::new("s")]).unwrap();
        let mut fresh = counter();
        let (requests, _) =
            paste_requests(session.draft(), &copies, Micros(0), &mut fresh).unwrap();
        let revision = session.revision();
        session.apply(revision, &requests).unwrap();
        let after = order(&session);
        assert_eq!(after.len(), 7);
        assert_eq!(after[0], "top");
        assert_eq!(after[2], "from");
        assert_eq!(after[3], "low");
        assert_eq!(after[4], "main");
        assert_eq!(after[6], "sound");
        let holds = |row: usize| session.draft().tracks[row].segments.len();
        assert_eq!((holds(1), holds(5)), (1, 1), "{after:?}");
        assert_eq!(session.draft().tracks[1].kind, kind);
        assert_eq!(session.draft().tracks[5].kind, TrackType::Audio);
        session.undo().unwrap();
        assert_eq!(order(&session), ["top", "from", "low", "main", "sound"]);
    }

    #[test]
    fn a_cut_clip_whose_row_went_with_it_pastes_onto_a_row_opened_where_it_stood() {
        // Top to bottom: an overlay, the row that will be cut empty, main,
        // and two sound rows, the lower of which is cut empty too.
        let mut draft = session().draft().clone();
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new("tone"),
            ..Default::default()
        });
        let mut session = Session::open(draft);
        let kind = session.draft().tracks[0].kind.clone();
        let sound = TrackType::Audio;
        let overlay = |id: &str| Request::InsertTrackAt {
            track_id: TrackId::new(id),
            kind: kind.clone(),
            index: 0,
        };
        let place = |row: &str, id: &str, material: &str| Request::Place {
            track_id: TrackId::new(row),
            segment: Box::new(Segment::new(id, material, TimeRange::new(0, 1_000_000))),
        };
        let revision = session.revision();
        session
            .apply(
                revision,
                &[
                    overlay("cut"),
                    overlay("top"),
                    Request::InsertTrackAt {
                        track_id: TrackId::new("low"),
                        kind: sound.clone(),
                        index: 3,
                    },
                    Request::InsertTrackAt {
                        track_id: TrackId::new("high"),
                        kind: sound.clone(),
                        index: 3,
                    },
                    place("top", "t", "m"),
                    place("cut", "c", "m"),
                    place("high", "h", "tone"),
                    place("low", "l", "tone"),
                ],
            )
            .unwrap();
        let order = |session: &Session| -> Vec<(String, usize)> {
            session
                .draft()
                .tracks
                .iter()
                .map(|track| (track.id.as_str().to_owned(), track.segments.len()))
                .collect()
        };
        let names = |session: &Session| -> Vec<String> {
            order(session).into_iter().map(|(id, _)| id).collect()
        };
        assert_eq!(names(&session), ["top", "cut", "main", "high", "low"]);

        // Cut: copy, then remove. Each row that held only its clip goes.
        let copies =
            copy_clips(session.draft(), &[SegmentId::new("c"), SegmentId::new("l")]).unwrap();
        assert_eq!(copies[0].kind, kind);
        assert_eq!(
            (copies[0].above.clone(), copies[0].below.clone()),
            (Some(TrackId::new("top")), Some(TrackId::new("main")))
        );
        assert_eq!(copies[1].below, None);
        let revision = session.revision();
        session
            .apply(
                revision,
                &[
                    Request::Remove {
                        segment_id: SegmentId::new("c"),
                    },
                    Request::Remove {
                        segment_id: SegmentId::new("l"),
                    },
                ],
            )
            .unwrap();
        assert_eq!(names(&session), ["top", "main", "high"]);

        // Pasted, each clip is back on a row of its kind where its own stood:
        // the overlay between top and main, the sound under high.
        let mut fresh = counter();
        let (requests, ids) =
            paste_requests(session.draft(), &copies, Micros(0), &mut fresh).unwrap();
        assert_eq!(ids.len(), 2);
        let revision = session.revision();
        session.apply(revision, &requests).unwrap();
        let after = order(&session);
        assert_eq!(after.len(), 5, "{after:?}");
        assert_eq!(
            [&after[0].0, &after[2].0, &after[3].0],
            ["top", "main", "high"]
        );
        assert_eq!((after[1].1, after[4].1), (1, 1), "{after:?}");
        assert_eq!(session.draft().tracks[1].kind, kind);
        assert_eq!(session.draft().tracks[4].kind, sound);

        // The copies now call those rows their own, so pasted again further
        // on they go there and no more rows open.
        let mut copies = copies;
        rehome(&mut copies, &requests, session.draft());
        assert_eq!(copies[0].track_id, session.draft().tracks[1].id);
        assert_eq!(copies[0].above, Some(TrackId::new("top")));
        assert_eq!(copies[1].track_id, session.draft().tracks[4].id);
        let (again, _) =
            paste_requests(session.draft(), &copies, Micros(5_000_000), &mut fresh).unwrap();
        assert!(
            again
                .iter()
                .all(|request| matches!(request, Request::Place { .. })),
            "{again:?}"
        );

        // With the rows that stood beside it gone as well, the new row
        // goes where a row of its kind does by default.
        let mut bare = session.draft().clone();
        bare.tracks.retain(|track| track.is_main());
        let (requests, _) = paste_requests(&bare, &copies, Micros(0), &mut fresh).unwrap();
        let mut alone = Session::open(bare);
        alone.apply(0, &requests).unwrap();
        let kinds: Vec<_> = alone
            .draft()
            .tracks
            .iter()
            .map(|track| (track.kind.clone(), track.is_main()))
            .collect();
        assert_eq!(kinds, [(kind.clone(), false), (kind, true), (sound, false)]);
    }

    #[test]
    fn nothing_selected_and_a_locked_row_refuse() {
        let session = session();
        assert_eq!(copy_clips(session.draft(), &[]), Err(ClipboardMiss::Empty));
        let copies = copy_clips(session.draft(), &[SegmentId::new("a")]).unwrap();
        let mut locked = session.draft().clone();
        locked.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        assert_eq!(
            copy_clips(&locked, &[SegmentId::new("a")]),
            Err(ClipboardMiss::Locked)
        );
        assert_eq!(
            paste_requests(&locked, &copies, Micros(0), &mut counter()).map(|_| ()),
            Err(ClipboardMiss::Locked)
        );
    }

    /// Cut `ids` and paste them at `at`, as the desktop does.
    fn cut_and_paste(session: &mut Session, ids: &[&str], at: i64) -> Vec<SegmentId> {
        let ids: Vec<SegmentId> = ids.iter().map(|id| SegmentId::new(*id)).collect();
        let copies = copy_clips(session.draft(), &ids).unwrap();
        let cut: Vec<Request> = ids
            .into_iter()
            .map(|segment_id| Request::Remove { segment_id })
            .collect();
        session.apply(session.revision(), &cut).unwrap();
        let mut fresh = counter();
        let (requests, pasted) =
            paste_requests(session.draft(), &copies, Micros(at), &mut fresh).unwrap();
        session.apply(session.revision(), &requests).unwrap();
        pasted
    }

    #[test]
    fn a_cut_title_and_a_cut_clips_speed_come_back_with_the_paste() {
        let mut session = session();
        session
            .apply(
                0,
                &[
                    Request::AddText {
                        track_id: TrackId::new("titles"),
                        segment_id: SegmentId::new("t"),
                        material_id: MaterialId::new("t-text"),
                        start: Micros(0),
                        duration: Micros(1_000_000),
                        content: "Hello".to_owned(),
                        face: "Inter-Regular".to_owned(),
                    },
                    Request::SetCurveSpeed {
                        segment_id: SegmentId::new("a"),
                        speed_id: MaterialId::new("a-speed"),
                        points: vec![],
                        ease: false,
                    },
                ],
            )
            .unwrap();
        let text = session.draft().materials.texts.clone();
        let speeds = session.draft().materials.speeds.clone();
        assert_eq!((text.len(), speeds.len()), (1, 1));
        cut_and_paste(&mut session, &["t", "a"], 9_000_000);
        assert_eq!(session.draft().materials.texts, text);
        assert_eq!(session.draft().materials.speeds, speeds);
        for clip in session.draft().tracks.iter().flat_map(|row| &row.segments) {
            for id in clip.extra_material_refs.iter().chain([&clip.material_id]) {
                assert!(
                    session.draft().materials.get(id.as_str()).is_some(),
                    "{} names {id:?}, which is gone",
                    clip.id
                );
            }
        }
    }

    #[test]
    fn a_pasted_matte_shows_through_the_copy_of_its_source() {
        let mut session = session();
        session
            .apply(
                0,
                &[Request::SetMatte {
                    segment_id: SegmentId::new("a"),
                    source_id: Some(SegmentId::new("b")),
                    mode: cutlass_model::MatteMode::Alpha,
                    invert: false,
                }],
            )
            .unwrap();
        let source = |session: &Session, id: &SegmentId| {
            let mut clips = session.draft().tracks.iter().flat_map(|row| &row.segments);
            let clip = clips.find(|clip| &clip.id == id).unwrap();
            clip.matte.as_ref().map(|matte| matte.source.clone())
        };
        let mut both = session.clone();
        let pasted = cut_and_paste(&mut both, &["a", "b"], 9_000_000);
        assert_eq!(source(&both, &pasted[0]), Some(pasted[1].clone()));

        // Copied alone it shows through the same clip as the original,
        // while there is one.
        let copies = copy_clips(session.draft(), &[SegmentId::new("a")]).unwrap();
        let (requests, there) =
            paste_requests(session.draft(), &copies, Micros(9_000_000), &mut counter()).unwrap();
        session.apply(session.revision(), &requests).unwrap();
        assert_eq!(source(&session, &there[0]), Some(SegmentId::new("b")));
        session.undo().unwrap();
        let remove = Request::Remove {
            segment_id: SegmentId::new("b"),
        };
        session.apply(session.revision(), &[remove]).unwrap();
        let (requests, gone) =
            paste_requests(session.draft(), &copies, Micros(9_000_000), &mut counter()).unwrap();
        session.apply(session.revision(), &requests).unwrap();
        assert_eq!(source(&session, &gone[0]), None);
    }
}
