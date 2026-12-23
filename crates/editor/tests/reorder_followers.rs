//! A main clip dropped at another place in the order, with clips riding on
//! the main row, by the request the phones send.

#![cfg(test)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, BTreeSet};

use cutlass_editor::{place_of, reorder_start};
use cutlass_model::{
    Draft, MaterialAudio, MaterialId, MaterialText, MaterialVideo, Micros, Segment, SegmentId,
    TimeRange, Track, TrackFlag, TrackType,
};
use cutlass_session::{EditError, Request, Session};

const SECOND: i64 = 1_000_000;
const STILL: i64 = 3 * SECOND;

/// An empty project, the magnet on, with rows for titles and overlays over
/// main and one for sound under it.
fn empty() -> Draft {
    let mut draft = Draft::empty("D");
    let row = |id: &str, kind: TrackType, flag| {
        let mut row = Track::main(id);
        row.kind = kind;
        row.flag = flag;
        row
    };
    let mut main = draft.tracks.remove(0);
    main.id = "main".into();
    draft.config.maintrack_adsorb = true;
    draft.tracks = vec![
        row("text", TrackType::Text, TrackFlag::None),
        row("over", TrackType::Video, TrackFlag::SubVideo),
        main,
        row("sound", TrackType::Audio, TrackFlag::None),
    ];
    draft.materials.videos.push(MaterialVideo::new("film"));
    draft.materials.texts.push(MaterialText {
        id: MaterialId::new("words"),
        ..MaterialText::default()
    });
    draft.materials.audios.push(MaterialAudio {
        id: MaterialId::new("song"),
        duration: Micros(100 * SECOND),
        ..MaterialAudio::default()
    });
    draft
}

fn put(draft: &mut Draft, row: &str, id: String, start: i64, length: i64) {
    let row = draft
        .tracks
        .iter_mut()
        .find(|track| track.id.as_str() == row)
        .unwrap();
    let media = match row.kind {
        TrackType::Text => "words",
        TrackType::Audio => "song",
        _ => "film",
    };
    let mut clip = Segment::new(id, media, TimeRange::new(start, length));
    clip.source_range = Some(TimeRange::new(0, length));
    row.segments.push(clip);
}

fn link(owner: &str, dependent: &str) -> Request {
    Request::Link {
        owner: owner.into(),
        dependent: dependent.into(),
    }
}

/// What rides on the main clips.
#[derive(Clone, Copy, Debug)]
enum Riders {
    /// The project of the report: photos of three seconds on main, and
    /// overlays of two and a half every four seconds on three rows. Only an
    /// overlay that sat on one main clip when it was added follows it.
    Big,
    /// Two overlays back to back on every main clip, which reach its ends.
    BackToBack,
    /// Overlays that start on their clip and run on over the next.
    Overhang,
    /// A sound linked to every main clip, as long as it.
    Sound,
    /// A title grouped with every main clip.
    Grouped,
    /// Captions end to end, three to a clip.
    Captions,
}

const ALL: [Riders; 6] = [
    Riders::Big,
    Riders::BackToBack,
    Riders::Overhang,
    Riders::Sound,
    Riders::Grouped,
    Riders::Captions,
];

/// `count` clips on main with `riders` on them.
fn project(count: i64, riders: Riders) -> Session {
    let mut draft = empty();
    let mut requests = Vec::new();
    for n in 0..count {
        put(&mut draft, "main", format!("m{n}"), n * STILL, STILL);
    }
    let owner = |start: i64| format!("m{}", start / STILL);
    let mut ride = |draft: &mut Draft, row: &str, id: String, start: i64, length: i64| {
        put(draft, row, id.clone(), start, length);
        requests.push(link(&owner(start), &id));
    };
    match riders {
        Riders::Big => {
            let over = draft.tracks[1].clone();
            for row in 0..3 {
                let name = format!("over{row}");
                draft.tracks.insert(
                    1,
                    Track {
                        id: name.as_str().into(),
                        ..over.clone()
                    },
                );
                let mut n = 0;
                while n * 4 * SECOND + row * 300_000 < count * STILL {
                    let start = n * 4 * SECOND + row * 300_000;
                    let id = format!("o{row}-{n}");
                    if start / STILL == (start + STILL - 1) / STILL {
                        ride(&mut draft, &name, id, start, 2_500_000);
                    } else {
                        put(&mut draft, &name, id, start, 2_500_000);
                    }
                    n += 1;
                }
            }
        }
        Riders::BackToBack => {
            for n in 0..count {
                for half in 0..2 {
                    let start = n * STILL + half * STILL / 2;
                    ride(&mut draft, "over", format!("o{n}-{half}"), start, STILL / 2);
                }
            }
        }
        Riders::Overhang => {
            for n in 0..count {
                ride(
                    &mut draft,
                    "over",
                    format!("o{n}"),
                    n * STILL + 2 * SECOND,
                    STILL,
                );
            }
        }
        Riders::Sound => {
            for n in 0..count {
                ride(&mut draft, "sound", format!("s{n}"), n * STILL, STILL);
            }
        }
        Riders::Grouped => {
            for n in 0..count {
                put(
                    &mut draft,
                    "text",
                    format!("t{n}"),
                    n * STILL + SECOND,
                    STILL,
                );
                for track in &mut draft.tracks {
                    for clip in &mut track.segments {
                        if clip.id.as_str() == format!("m{n}")
                            || clip.id.as_str() == format!("t{n}")
                        {
                            clip.group_id = format!("g{n}");
                        }
                    }
                }
            }
        }
        Riders::Captions => {
            for n in 0..count * 3 {
                ride(&mut draft, "text", format!("c{n}"), n * SECOND, SECOND);
            }
        }
    }
    // The pairs are written, not asked for one by one, as a thousand
    // requests take a while.
    let mut session = Session::open(draft.clone());
    if let Some(first) = requests.first() {
        session.apply(0, std::slice::from_ref(first)).unwrap();
        let mut draft = session.draft().clone();
        draft.relationships[0].id_to_id = requests
            .iter()
            .filter_map(|request| match request {
                Request::Link { owner, dependent } => Some(cutlass_model::LinkPair {
                    owner: owner.clone(),
                    dependent: dependent.clone(),
                }),
                _ => None,
            })
            .collect();
        session = Session::open(draft);
    }
    session
}

/// Drop `id` at `place` of the main row's order, as the phones do.
fn reorder(session: &mut Session, id: &str, place: usize) -> Result<(), EditError> {
    let main = session.draft().main_track().unwrap();
    let start = reorder_start(main, &id.into(), place).unwrap();
    let request = Request::Move {
        segment_id: id.into(),
        track_id: main.id.clone(),
        start,
    };
    session.apply(session.revision(), &[request]).map(|_| ())
}

fn clips(draft: &Draft) -> BTreeMap<SegmentId, Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .map(|clip| (clip.id.clone(), clip.clone()))
        .collect()
}

/// What a reorder must keep: every clip and its length, no overlap, each
/// rider where it was on its clip, each other clip where it was in time.
fn check(before: &Draft, after: &Draft) {
    let (was, now) = (clips(before), clips(after));
    assert_eq!(
        was.keys().collect::<Vec<_>>(),
        now.keys().collect::<Vec<_>>()
    );
    assert_eq!(before.relationships, after.relationships);
    let main: BTreeSet<&SegmentId> = (before.main_track().unwrap().segments.iter())
        .map(|clip| &clip.id)
        .collect();
    let mut on: BTreeMap<&SegmentId, &SegmentId> = BTreeMap::new();
    for pair in before
        .relationships
        .iter()
        .flat_map(|links| &links.id_to_id)
    {
        on.insert(&pair.dependent, &pair.owner);
    }
    let mut groups: BTreeMap<&str, &SegmentId> = BTreeMap::new();
    for id in &main {
        if !was[*id].group_id.is_empty() {
            groups.entry(&was[*id].group_id).or_insert(id);
        }
    }
    for (id, old) in &was {
        let new = &now[id];
        assert_eq!(old.target.duration, new.target.duration, "{id}");
        if main.contains(id) {
            continue;
        }
        let owner = on.get(id).or_else(|| groups.get(old.group_id.as_str()));
        let carried = owner.map_or(0, |owner| {
            now[*owner].target.start.0 - was[*owner].target.start.0
        });
        assert_eq!(new.target.start.0 - old.target.start.0, carried, "{id}");
    }
    let mut end = 0;
    for clip in &after.main_track().unwrap().segments {
        assert_eq!(clip.target.start.0, end, "main is packed");
        end = clip.target.end().0;
    }
    for track in &after.tracks {
        assert!(!track.segments_overlap().unwrap(), "{}", track.id);
        assert!(track.segments.is_sorted_by_key(|clip| clip.target.start.0));
    }
}

/// Clips `a`, `b` and `c` of three seconds on main, `clips` on other rows and
/// `links` from a main clip to one of them.
fn three(clips: &[(&str, &str, i64, i64)], links: &[(&str, &str)]) -> Session {
    let mut draft = empty();
    for (n, id) in ["a", "b", "c"].into_iter().enumerate() {
        let start = i64::try_from(n).unwrap() * STILL;
        put(&mut draft, "main", id.to_owned(), start, STILL);
    }
    for (row, id, start, length) in clips {
        put(&mut draft, row, (*id).to_owned(), *start, *length);
    }
    let mut session = Session::open(draft);
    let links: Vec<Request> = links.iter().map(|(on, id)| link(on, id)).collect();
    if !links.is_empty() {
        session.apply(0, &links).unwrap();
    }
    session
}

/// Each row's clips and starts, top row first.
fn rows(session: &Session) -> Vec<(String, Vec<(String, i64)>)> {
    let row = |track: &Track| {
        let clips = track.segments.iter();
        clips
            .map(|clip| (clip.id.to_string(), clip.target.start.0))
            .collect()
    };
    let tracks = session.draft().tracks.iter();
    tracks
        .filter(|track| !track.segments.is_empty())
        .map(|track| (track.id.to_string(), row(track)))
        .collect()
}

fn shown(row: &str, clips: &[(&str, i64)]) -> (String, Vec<(String, i64)>) {
    let clips = clips.iter().map(|(id, start)| ((*id).to_owned(), *start));
    (row.to_owned(), clips.collect())
}

#[test]
fn a_rider_may_pass_over_another_on_the_way_to_its_place() {
    // Until `c` closes up, `a1` would lie where `c1` is.
    let mut session = three(
        &[("over", "a1", 0, SECOND), ("over", "c1", 2 * STILL, SECOND)],
        &[("a", "a1"), ("c", "c1")],
    );
    let before = session.draft().clone();
    reorder(&mut session, "a", 1).unwrap();
    check(&before, session.draft());
    assert_eq!(
        rows(&session),
        [
            shown("over", &[("a1", STILL), ("c1", 2 * STILL)]),
            shown("main", &[("b", 0), ("a", STILL), ("c", 2 * STILL)]),
        ]
    );
}

#[test]
fn a_rider_that_comes_to_lie_over_a_free_clip_goes_to_a_row_with_room() {
    // `free` follows nothing, so it stays while `b1` moves up with `b`.
    let clips = [
        ("over", "free", 2_500_000, 2_500_000),
        ("over", "b1", 5 * SECOND, SECOND),
    ];
    let mut session = three(&clips, &[("b", "b1")]);
    let before = session.draft().clone();
    reorder(&mut session, "a", 2).unwrap();
    check(&before, session.draft());
    let moved = [
        shown("over+row2", &[("b1", 2 * SECOND)]),
        shown("over", &[("free", 2_500_000)]),
        shown("main", &[("b", 0), ("c", STILL), ("a", 2 * STILL)]),
    ];
    assert_eq!(rows(&session), moved);
    session.undo().unwrap();
    assert_eq!(session.draft(), &before);
    session.redo().unwrap();
    assert_eq!(rows(&session), moved);
}

#[test]
fn a_rider_joins_no_other_row_as_what_covers_what_would_change() {
    // `logo` is over all of `over`. With room on its row when `b1` has to
    // give way, `b1` still goes under it, and stays under it when `logo`
    // comes along later.
    let clips = [
        ("over", "free", 2_500_000, 2_500_000),
        ("over", "b1", 5 * SECOND, SECOND),
    ];
    let mut draft = three(&clips, &[("b", "b1")]).draft().clone();
    let at = draft
        .tracks
        .iter()
        .position(|row| row.id.as_str() == "over");
    let mut logos = draft.tracks[at.unwrap()].clone();
    logos.id = "logos".into();
    logos.segments.clear();
    draft.tracks.insert(at.unwrap(), logos);
    put(&mut draft, "logos", "logo".to_owned(), 0, SECOND);
    let mut session = Session::open(draft.clone());
    reorder(&mut session, "a", 2).unwrap();
    check(&draft, session.draft());
    let order = |session: &Session| -> Vec<String> {
        rows(session).into_iter().map(|(row, _)| row).collect()
    };
    assert_eq!(order(&session), ["logos", "over+row2", "over", "main"]);
    let slide = Request::Move {
        segment_id: "logo".into(),
        track_id: "logos".into(),
        start: Micros(2 * SECOND),
    };
    session.apply(session.revision(), &[slide]).unwrap();
    assert_eq!(order(&session), ["logos", "over+row2", "over", "main"]);
}

#[test]
fn a_drop_and_the_drop_back_leave_the_project_as_it_was() {
    for riders in ALL {
        let mut session = project(20, riders);
        let before = session.draft().clone();
        for (from, to) in [(0, 19), (3, 11), (12, 2), (19, 0)] {
            let id = format!("m{from}");
            reorder(&mut session, &id, to).unwrap();
            reorder(&mut session, &id, from).unwrap();
            let after = session.draft();
            assert_eq!(after.tracks, before.tracks, "{riders:?} {id} to {to}");
            assert_eq!(after.relationships, before.relationships);
        }
    }
}

/// How many clips of one row and the rows opened from it lie over each other
/// at most, added up for every row but main.
fn deepest(draft: &Draft) -> usize {
    let mut first: BTreeMap<&str, Vec<&Segment>> = BTreeMap::new();
    for track in draft.tracks.iter().filter(|track| !track.is_main()) {
        let name = track.id.as_str().split("+row").next().unwrap();
        first.entry(name).or_default().extend(&track.segments);
    }
    let deep = |clips: Vec<&Segment>| {
        let at = |time: Micros| {
            let on = |clip: &&&Segment| clip.target.start <= time && time < clip.target.end();
            clips.iter().filter(on).count()
        };
        let most = clips.iter().map(|clip| at(clip.target.start)).max();
        most.unwrap_or(0).max(1)
    };
    first.into_values().map(deep).sum()
}

/// The rows after each of two hundred drops, and the rows its overlaps need.
fn after_two_hundred_drops(count: usize) -> Vec<(usize, usize)> {
    // Overlays that run on over the next clip follow theirs too, but for one
    // in twelve, which stays where it is.
    let session = project(i64::try_from(count).unwrap(), Riders::Big);
    let mut draft = session.draft().clone();
    let links = &mut draft.relationships[0].id_to_id;
    let over = draft.tracks.iter().filter(|track| !track.is_main());
    for (n, clip) in over.flat_map(|track| &track.segments).enumerate() {
        if n % 12 != 0 && links.iter().all(|pair| pair.dependent != clip.id) {
            links.push(cutlass_model::LinkPair {
                owner: format!("m{}", clip.target.start.0 / STILL).as_str().into(),
                dependent: clip.id.clone(),
            });
        }
    }
    let there = clips(&draft).len();
    let mut session = Session::open(draft);
    let mut draw = 7_usize;
    let mut next = || {
        draw = draw.wrapping_mul(1_103_515_245).wrapping_add(12_345) % 2_147_483_648;
        draw / 65_536 % count
    };
    let mut after = Vec::new();
    for _ in 0..200 {
        reorder(&mut session, &format!("m{}", next()), next()).unwrap();
        let draft = session.draft();
        after.push((draft.tracks.len() - 1, deepest(draft)));
    }
    assert_eq!(clips(session.draft()).len(), there);
    after
}

#[test]
fn two_hundred_drops_open_only_the_rows_their_overlaps_need() {
    let after = after_two_hundred_drops(60);
    // A few more may be in use for a while, as captions that touch go
    // together and a clip that stays is not moved.
    let over = after.iter().filter(|(rows, need)| rows > &(need + 3));
    assert_eq!(over.count(), 0, "rows and what was needed: {after:?}");
    let last = after.last().unwrap();
    assert!(last.0 <= last.1 + 1, "{last:?}");
}

#[test]
fn rows_opened_on_the_way_are_gone_at_the_end_of_one_edit() {
    // `b1` lands on `free` when `a` goes, and `free` goes next.
    let clips = [
        ("over", "free", 2_500_000, 2_500_000),
        ("over", "b1", 5 * SECOND, SECOND),
    ];
    let mut session = three(&clips, &[("b", "b1")]);
    let delete = |id: &str| Request::Remove {
        segment_id: id.into(),
    };
    session
        .apply(session.revision(), &[delete("a"), delete("free")])
        .unwrap();
    assert_eq!(
        rows(&session),
        [
            shown("over", &[("b1", 2 * SECOND)]),
            shown("main", &[("b", 0), ("c", STILL)]),
        ]
    );
}

#[test]
fn a_rider_stays_when_its_own_clip_does_though_its_group_moves() {
    // `c` comes in between `a` and `b`; `a`, in its group, stays at zero.
    let mut session = three(&[("over", "a1", SECOND, SECOND)], &[("a", "a1")]);
    let group = Request::SetGroup {
        segment_ids: ["a", "c", "a1"].map(Into::into).to_vec(),
        group_id: "g".into(),
    };
    session.apply(session.revision(), &[group]).unwrap();
    reorder(&mut session, "c", 1).unwrap();
    assert_eq!(
        rows(&session),
        [
            shown("over", &[("a1", SECOND)]),
            shown("main", &[("a", 0), ("c", STILL), ("b", 2 * STILL)]),
        ]
    );
}

#[test]
fn grouped_clips_with_no_room_at_zero_do_not_stop_a_delete() {
    // `t1` and `t2` are wholly ahead of `b`, which goes to zero.
    let clips = [
        ("text", "title", 0, SECOND),
        ("text", "t1", SECOND, SECOND / 2),
        ("text", "t2", 2 * SECOND, SECOND / 2),
    ];
    let mut session = three(&clips, &[]);
    let group = Request::SetGroup {
        segment_ids: ["b", "t1", "t2"].map(Into::into).to_vec(),
        group_id: "g".into(),
    };
    session.apply(session.revision(), &[group]).unwrap();
    let before = session.draft().clone();
    let delete = Request::Remove {
        segment_id: "a".into(),
    };
    session.apply(session.revision(), &[delete]).unwrap();
    assert_eq!(
        rows(&session),
        [
            shown("text+row2", &[("t1", 0)]),
            shown("text", &[("title", 0), ("t2", SECOND)]),
            shown("main", &[("b", 0), ("c", STILL)]),
        ]
    );
    session.undo().unwrap();
    assert_eq!(session.draft(), &before);
}

#[test]
fn a_delete_of_two_clips_keeps_a_title_of_the_second() {
    // Without `a`, `t` starts before zero with `b`, which goes next.
    let mut session = three(&[("text", "t", STILL - SECOND, 2 * SECOND)], &[]);
    let group = Request::SetGroup {
        segment_ids: ["b", "t"].map(Into::into).to_vec(),
        group_id: "g".into(),
    };
    session.apply(session.revision(), &[group]).unwrap();
    let both = cutlass_editor::ripple_delete(
        session.draft(),
        session.linkage(),
        &["a".into(), "b".into()],
    );
    session.apply(session.revision(), &both).unwrap();
    assert_eq!(
        rows(&session),
        [shown("text", &[("t", 0)]), shown("main", &[("c", 0)])]
    );
}

#[test]
fn a_clip_that_comes_back_to_its_place_takes_no_rider_away() {
    // Dragging `g1` takes `c`, its group, along; the magnet puts `c` back.
    // `far` follows `c` and was dragged off it before.
    let clips = [
        ("text", "g1", 2 * STILL, SECOND),
        ("over", "far", 12 * SECOND, SECOND),
    ];
    let mut session = three(&clips, &[("c", "far")]);
    let group = Request::SetGroup {
        segment_ids: ["c", "g1"].map(Into::into).to_vec(),
        group_id: "g".into(),
    };
    session.apply(session.revision(), &[group]).unwrap();
    let before = session.draft().clone();
    let drag = Request::Move {
        segment_id: "g1".into(),
        track_id: "text".into(),
        start: Micros(2 * STILL + SECOND),
    };
    session.apply(session.revision(), &[drag]).unwrap();
    assert_eq!(session.draft().tracks, before.tracks);
}

#[test]
fn riders_that_touch_go_to_a_new_row_together() {
    let mut session = three(
        &[
            ("text", "free", 2 * SECOND, SECOND),
            ("text", "b1", 4 * SECOND, SECOND),
            ("text", "b2", 5 * SECOND, SECOND),
            ("text", "c1", 6 * SECOND, SECOND),
            ("text", "c2", 8 * SECOND, SECOND),
        ],
        &[("b", "b1"), ("b", "b2"), ("c", "c1"), ("c", "c2")],
    );
    let before = session.draft().clone();
    reorder(&mut session, "a", 2).unwrap();
    check(&before, session.draft());
    assert_eq!(
        rows(&session)[..2],
        [
            shown(
                "text+row2",
                &[("b1", SECOND), ("b2", 2 * SECOND), ("c1", 3 * SECOND)]
            ),
            shown("text", &[("free", 2 * SECOND), ("c2", 5 * SECOND)]),
        ]
    );
}

#[test]
fn a_clip_put_on_an_opened_row_by_hand_stays_there() {
    let clips = [
        ("over", "free", 2_500_000, 2_500_000),
        ("over", "b1", 5 * SECOND, SECOND),
        ("over", "mine", 20 * SECOND, SECOND),
    ];
    let put_by_hand = |session: &mut Session, id: &str, start: i64| {
        let drag = Request::Move {
            segment_id: id.into(),
            track_id: "over+row2".into(),
            start: Micros(start),
        };
        session.apply(session.revision(), &[drag]).unwrap();
    };
    let saved = |session: &Session| -> Session {
        let text = serde_json::to_string(session.draft()).unwrap();
        Session::open(serde_json::from_str(&text).unwrap())
    };
    let mut session = three(&clips, &[("b", "b1")]);
    reorder(&mut session, "a", 2).unwrap();
    put_by_hand(&mut session, "mine", 20 * SECOND);
    let mut session = saved(&session);
    reorder(&mut session, "c", 1).unwrap();
    session.undo().unwrap();
    // `b1` was lifted there, so it goes back where it was; `mine` was not.
    reorder(&mut session, "a", 0).unwrap();
    let over = shown("over", &[("free", 2_500_000), ("b1", 5 * SECOND)]);
    let main = shown("main", &[("a", 0), ("b", STILL), ("c", 2 * STILL)]);
    assert_eq!(
        rows(&session),
        [
            shown("over+row2", &[("mine", 20 * SECOND)]),
            over,
            main.clone()
        ]
    );
    // The one that was lifted stays too once it is put there by hand, and
    // still goes with its clip.
    reorder(&mut session, "a", 2).unwrap();
    put_by_hand(&mut session, "b1", 2 * SECOND);
    let mut session = saved(&session);
    reorder(&mut session, "a", 0).unwrap();
    assert_eq!(
        rows(&session),
        [
            shown("over+row2", &[("b1", 5 * SECOND), ("mine", 20 * SECOND)]),
            shown("over", &[("free", 2_500_000)]),
            main
        ]
    );
}

#[test]
fn a_clip_put_on_an_opened_row_by_hand_comes_back_to_that_row() {
    // `c1` is put over `b1` by hand. A drop takes it onto `far`, which was
    // put on that row too, and the drop back leaves room again.
    let clips = [
        ("over", "free", 2_500_000, 2_500_000),
        ("over", "b1", 5 * SECOND, SECOND),
        ("over", "far", 12 * SECOND, 2 * SECOND),
        ("over", "c1", 7 * SECOND, SECOND),
    ];
    let mut session = three(&clips, &[("b", "b1"), ("c", "c1")]);
    reorder(&mut session, "a", 2).unwrap();
    let drag = |id: &str, start: i64| Request::Move {
        segment_id: id.into(),
        track_id: "over+row2".into(),
        start: Micros(start),
    };
    let both = [drag("c1", 4 * SECOND), drag("far", 7 * SECOND)];
    session.apply(session.revision(), &both).unwrap();
    let before = rows(&session);
    reorder(&mut session, "c", 2).unwrap();
    let row = |session: &Session, id: &str| -> String {
        let has = |clips: &[(String, i64)]| clips.iter().any(|(clip, _)| clip == id);
        let rows = rows(session);
        rows.into_iter().find(|(_, clips)| has(clips)).unwrap().0
    };
    assert_eq!(row(&session, "c1"), "over+row3");
    assert_eq!(row(&session, "far"), "over+row2");
    reorder(&mut session, "c", 1).unwrap();
    assert_eq!(rows(&session), before);
}

#[test]
fn a_clip_that_stops_at_zero_stays_under_what_was_over_it() {
    // `g` goes six seconds left with `c` and stops at zero, where `lifted`
    // still is, over it as before.
    let clips = [("over", "g", SECOND, SECOND), ("text", "lifted", 0, SECOND)];
    let mut draft = three(&clips, &[]).draft().clone();
    let mut opened = draft.tracks[1].clone();
    opened.id = "over+row2".into();
    opened.segments.clear();
    let mut lifted = draft.tracks[0].segments.remove(0);
    lifted.material_id = MaterialId::new("film");
    lifted.target = TimeRange::new(SECOND / 2, SECOND);
    lifted.lifted_from = Some("over".into());
    opened.segments.push(lifted);
    draft.tracks.insert(1, opened);
    let mut session = Session::open(draft);
    let group = Request::SetGroup {
        segment_ids: ["c", "g"].map(Into::into).to_vec(),
        group_id: "g".into(),
    };
    session.apply(session.revision(), &[group]).unwrap();
    reorder(&mut session, "c", 0).unwrap();
    assert_eq!(
        rows(&session)[..2],
        [
            shown("over+row2", &[("lifted", SECOND / 2)]),
            shown("over", &[("g", 0)]),
        ]
    );
}

#[test]
fn a_clip_that_stops_at_zero_stays_over_what_it_was_over() {
    // `g` is over `mine` and goes six seconds left with `c`. Its own row has
    // room at zero, but there it would be under `mine`.
    let clips = [("over", "far", 20 * SECOND, SECOND)];
    let mut draft = three(&clips, &[]).draft().clone();
    let own = |row: &Track| row.id.as_str() == "over";
    let at = draft.tracks.iter().position(own).unwrap();
    let opened = |id: &str, clip: &str, start: i64, from: Option<cutlass_model::TrackId>| {
        let mut row = draft.tracks[at].clone();
        row.id = id.into();
        row.segments[0].id = clip.into();
        row.segments[0].target = TimeRange::new(start, SECOND);
        row.segments[0].lifted_from = from;
        row
    };
    let rows_over = [
        opened("over+row3", "g", 0, Some("over".into())),
        opened("over+row2", "mine", SECOND / 2, None),
    ];
    draft.tracks.splice(at..at, rows_over);
    let mut session = Session::open(draft);
    let group = Request::SetGroup {
        segment_ids: ["c", "g"].map(Into::into).to_vec(),
        group_id: "g".into(),
    };
    session.apply(session.revision(), &[group]).unwrap();
    reorder(&mut session, "c", 0).unwrap();
    assert_eq!(
        rows(&session)[..2],
        [
            shown("over+row3", &[("g", 0)]),
            shown("over+row2", &[("mine", SECOND / 2)]),
        ]
    );
}

#[test]
fn grouped_main_clips_side_by_side_change_places_together() {
    let group = |ids: &[&str]| Request::SetGroup {
        segment_ids: ids.iter().map(|id| (*id).into()).collect(),
        group_id: "g".into(),
    };
    let mut session = three(
        &[
            ("text", "a1", SECOND, SECOND),
            ("over", "b1", 4 * SECOND, SECOND),
        ],
        &[("b", "b1")],
    );
    session
        .apply(session.revision(), &[group(&["a", "b", "a1"])])
        .unwrap();
    let before = session.draft().clone();
    let main = shown("main", &[("c", 0), ("a", STILL), ("b", 2 * STILL)]);
    reorder(&mut session, "a", 2).unwrap();
    check(&before, session.draft());
    assert_eq!(rows(&session)[2], main);
    // Back again by the second of them.
    reorder(&mut session, "b", 0).unwrap();
    assert_eq!(rows(&session), rows(&Session::open(before)));
}

#[test]
fn a_delete_moves_what_rides_on_the_clips_that_close_the_gap() {
    let clips = [
        ("over", "free", 2_500_000, 2_500_000),
        ("over", "b1", 5 * SECOND, SECOND),
    ];
    let mut session = three(&clips, &[("b", "b1")]);
    let delete = Request::Remove {
        segment_id: "a".into(),
    };
    session.apply(session.revision(), &[delete]).unwrap();
    assert_eq!(
        rows(&session),
        [
            shown("over+row2", &[("b1", 2 * SECOND)]),
            shown("over", &[("free", 2_500_000)]),
            shown("main", &[("b", 0), ("c", STILL)]),
        ]
    );
}

#[test]
fn a_rider_on_a_locked_row_still_refuses_the_drop() {
    let mut session = three(&[("over", "b1", 4 * SECOND, SECOND)], &[("b", "b1")]);
    let lock = Request::SetTrackAttribute {
        track_id: "over".into(),
        bit: cutlass_model::TrackAttribute::LOCK,
        on: true,
    };
    session.apply(session.revision(), &[lock]).unwrap();
    let before = session.draft().clone();
    assert_eq!(reorder(&mut session, "a", 2), Err(EditError::LockedTrack));
    assert_eq!(session.draft(), &before);
}

/// Every shape at one size: the first, a middle and the last clip, each to
/// the start, second, the middle, near the end and the end.
fn every_drop(count: i64) {
    let mut failed = Vec::new();
    let end = usize::try_from(count).unwrap() - 1;
    for riders in ALL {
        let opened = project(count, riders);
        let draft = opened.draft().clone();
        for from in [0, end / 2, end] {
            for place in [0, 1, end / 3, end / 2, end - 1, end] {
                let mut session = Session::open(draft.clone());
                let id = format!("m{from}");
                if let Err(error) = reorder(&mut session, &id, place) {
                    failed.push(format!("{riders:?} {id} to {place}: {error}"));
                    continue;
                }
                check(&draft, session.draft());
                let opened = session.draft().tracks.len() - draft.tracks.len();
                assert!(
                    opened <= 3,
                    "{riders:?} {id} to {place}: {opened} rows opened"
                );
                let main = session.draft().main_track().unwrap();
                assert_eq!(place_of(main, &id.as_str().into()), Some(place));
                if session.revision() > 0 {
                    let after = session.draft().clone();
                    session.undo().unwrap();
                    assert_eq!(session.draft(), &draft, "{riders:?} {id} to {place}");
                    session.redo().unwrap();
                    assert_eq!(session.draft(), &after);
                }
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{}:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

#[test]
fn any_of_twenty_main_clips_drops_at_any_place() {
    every_drop(20);
}

#[test]
fn any_of_a_hundred_main_clips_drops_at_any_place() {
    every_drop(100);
}

#[test]
#[ignore = "a minute in a debug build"]
fn any_of_a_thousand_main_clips_drops_at_any_place() {
    every_drop(1_000);
}

/// `cargo test --release -p cutlass-editor --test reorder_followers -- --ignored --nocapture time`
#[test]
#[ignore = "prints times, for a release build"]
#[allow(clippy::print_stderr)]
fn time_of_a_reorder_among_a_thousand() {
    for riders in ALL {
        let draft = project(1_000, riders).draft().clone();
        let mut times = Vec::new();
        let mut refused = 0;
        for place in [999, 500, 998, 999, 250] {
            let mut session = Session::open(draft.clone());
            let began = std::time::Instant::now();
            refused += u32::from(reorder(&mut session, "m0", place).is_err());
            times.push(began.elapsed());
        }
        times.sort();
        eprintln!(
            "{riders:?}: median {:?}, most {:?}, {refused} refused",
            times[2], times[4]
        );
    }
}
