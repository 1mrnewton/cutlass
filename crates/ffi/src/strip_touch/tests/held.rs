//! The held clip against what the phones' own code answered, and the life
//! of a drag.

use std::sync::Arc;

use cutlass_model::{Draft, MaterialVideo, Segment, TimeRange, Track, TrackFlag};

use super::super::held::{EDGE_LEAD, LEAST_WIDTH, pace};
use super::*;
use crate::timeline::{DragSnap, SnapLook};

const HELD: &str = include_str!("../../../tests/data/strip/held.json");
/// The fixtures' usual zoom: 60 points a second.
const ZOOM: f64 = FIRST_PIXEL_SIZE;

fn time(value: &Value) -> Micros {
    Micros(value.as_i64().unwrap())
}

/// A time within 0.01 point at `zoom`, or the microsecond a cut may lose.
fn close_time(ours: Micros, theirs: &Value, zoom: f64, what: &str) {
    let apart = (ours.0 - time(theirs).0).abs();
    assert!(
        apart <= 1 || apart as f64 * zoom < 0.01,
        "{what}: {ours:?}, not {theirs}"
    );
}

fn grab(value: &Value) -> Grab {
    match value.as_str().unwrap() {
        "move" => Grab::Move,
        "trim_start" => Grab::TrimStart,
        "trim_end" => Grab::TrimEnd,
        other => panic!("{other}"),
    }
}

/// What the case says the snapping answered: right under the finger when it
/// had not come or caught nothing.
fn pulled(answer: &Value, asked: Micros) -> SnapLook {
    let Some(time_us) = answer.get("time_us") else {
        return SnapLook {
            time: asked,
            line: None,
        };
    };
    SnapLook {
        time: time(time_us),
        line: answer["line_us"].as_i64().map(Micros),
    }
}

fn measured(width: f64, zoom: f64) -> StripTouch {
    let mut strip = StripTouch::new();
    strip.set_view(width, 400.0, zoom);
    strip
}

#[test]
fn a_held_clip_shows_where_the_phones_showed_it() {
    let mut checked = 0;
    for case in cases_of(HELD) {
        let given = &case["in"];
        if given.get("grab").is_none() {
            continue;
        }
        checked += 1;
        let name = case["name"].as_str().unwrap();
        let answer = chosen(&case["answer"]);
        let zoom = number(&given["pixel_size"]);
        let width = number(&given["strip_width"]);
        let mut strip = measured(width, zoom);
        strip.set_lanes(lanes(&case), None);
        let id = SegmentId::new(given["clip"].as_str().unwrap());
        let grab = grab(&given["grab"]);
        let (dx, dy) = (number(&given["dx"]), number(&given["dy"]));
        let playhead = time(&given["playhead_us"]);

        let begun = strip
            .begin(&id, grab, time(&given["held_at_us"]))
            .unwrap_or_else(|| panic!("{name}"));
        assert_eq!(begun.snap, time(&answer["snap_reach_us"]), "{name}");
        // The finger is in the middle, where nothing slides.
        strip.drag(dx, dy, width / 2.0, playhead).unwrap();
        let mut asked = None;
        let look = strip
            .look_pulled(strip.held.as_ref().unwrap(), playhead, |at| {
                asked = Some(at);
                pulled(&given["snap"], at)
            })
            .unwrap();
        // Until the snapping came the phones asked nothing.
        if !answer["asked_us"].is_null() {
            assert_eq!(asked, Some(time(&answer["asked_us"])), "{name}");
        }
        assert_eq!(look.line, answer["line_us"].as_i64().map(Micros), "{name}");

        let own = strip.lane_of(&id).unwrap();
        let lane = &strip.lanes[own];
        let clip = lane.clips.iter().find(|clip| clip.id == id).unwrap();
        let (clip_start, end) = (clip.start, clip.start.0 + clip.duration.0);
        let points = |time: Micros| time.0 as f64 * zoom;
        let (left, shown_width, shown, by, push, lead) = match look.place {
            HeldPlace::Move { x, y, opens_y } => {
                assert_eq!((y, opens_y), (dy, None), "{name}");
                assert!(answer["edge_us"].is_null(), "{name}");
                (0.0, points(clip.duration), clip.duration, x, 0.0, 0.0)
            }
            HeldPlace::Trim {
                cut,
                width,
                shown,
                push,
                lead,
                edge,
            } => {
                close_time(edge, &answer["edge_us"], zoom, name);
                (cut, width, shown, 0.0, push, lead)
            }
            HeldPlace::Reorder { .. } => panic!("{name}"),
        };
        close(points(clip.start) + left, &answer["left"], name);
        close(left, &answer["cut_left"], name);
        close(shown_width, &answer["width"], name);
        close_time(shown, &answer["shown_us"], zoom, name);
        // Clips are drawn one point in from their time.
        let origin = width / 2.0 - points(playhead);
        close(
            origin + points(clip.start) + left + by + 1.0,
            &answer["on_screen"],
            name,
        );
        close(lead, &answer["lead"], name);
        for (other, theirs) in lane.clips.iter().zip(list(&answer["pushed"])) {
            let ours = if other.start.0 >= end { push } else { 0.0 };
            close(ours, theirs, name);
        }

        let edge = match strip.drop_held(dx, dy, playhead) {
            Dropped::Move { start, .. } => start,
            Dropped::Trim { time, .. } => time,
            // The phones recorded an edit that changes nothing.
            Dropped::Nothing => {
                let rest = if grab == Grab::TrimEnd {
                    Micros(end)
                } else {
                    clip_start
                };
                assert_eq!(rest, time(&answer["drop_us"]), "{name}");
                continue;
            }
            Dropped::Reorder { .. } => panic!("{name}"),
        };
        assert_eq!(edge, time(&answer["drop_us"]), "{name}");
    }
    assert!(checked > 100, "{checked}");
}

#[test]
fn time_slides_near_a_side_as_it_did_on_the_phones() {
    let (mut slid, mut ties) = (0, 0);
    for case in cases_of(HELD) {
        let given = &case["in"];
        let Some(points) = given.get("sides") else {
            continue;
        };
        let name = case["name"].as_str().unwrap();
        let answer = chosen(&case["answer"]);
        let playhead = time(&given["playhead_us"]);
        let duration = time(&given["duration_us"]);
        let mut strip = measured(number(&given["strip_width"]), number(&given["pixel_size"]));
        strip.set_lanes(some_lanes(), None);
        for (point, theirs) in list(points).iter().zip(list(&answer["sides"])) {
            let (x, from) = (number(&point[0]), number(&point[1]));
            // Exactly as far as the lead: 64-bit rounding decided, either way.
            if ((x - from).abs() - EDGE_LEAD).abs() < 1e-6 {
                ties += 1;
                continue;
            }
            strip
                .begin(&SegmentId::new("a"), Grab::Move, playhead)
                .unwrap();
            let look = strip.drag(x - from, 0.0, x, playhead).unwrap();
            let pace = strip.held.as_ref().unwrap().pace;
            assert!(
                (pace - number(&theirs["speed"])).abs() < 1e-6,
                "{name}: {point}"
            );
            assert_eq!(look.ticking, pace != 0.0);
            let tick = strip.tick(number(&given["seconds"]), playhead);
            assert_eq!(tick.going, pace != 0.0);
            // A seek stops at the ends of the timeline.
            let at = tick
                .seek
                .map_or(playhead, |seek| seek.clamp(Micros(0), duration));
            assert_eq!(at, time(&theirs["playhead_us"]), "{name}: {point}");
            slid += usize::from(tick.going);
        }
    }
    assert!(slid > 50 && ties > 10, "{slid} slid, {ties} ties");
}

/// Twelve points is not yet "more than twelve", however the finger's own
/// places round. Told apart from the phones on purpose.
#[test]
fn a_finger_exactly_on_the_lead_stays_still() {
    for (x, dx) in [(31.9, -12.0), (0.0, -12.0), (358.1, 12.0), (390.0, 12.0)] {
        assert_eq!(pace(x, dx, 390.0), 0.0, "{x}");
        assert!(pace(x, dx * 1.001, 390.0) != 0.0, "{x}");
    }
}

/// A draft with the clips of `lanes`, all of them pictures with no known
/// length, so only a neighbour or a target stops them.
fn draft(lanes: &[PhoneLane]) -> Draft {
    let mut draft = Draft::empty("D");
    draft.materials.videos.push(MaterialVideo::new("film"));
    draft.tracks = lanes
        .iter()
        .map(|lane| {
            let mut track = Track::main(lane.track_id.as_str());
            track.kind = lane.kind.clone();
            if !lane.main && lane.kind == TrackType::Video {
                track.flag = TrackFlag::SubVideo;
            }
            track.segments = lane
                .clips
                .iter()
                .map(|clip| {
                    let time = TimeRange::new(clip.start.0, clip.duration.0);
                    Segment::new(clip.id.as_str(), "film", time)
                })
                .collect();
            track
        })
        .collect();
    draft
}

const SECOND: i64 = 1_000_000;

/// Two overlays, main with three clips, and a song.
fn film() -> Vec<PhoneLane> {
    vec![
        overlay("o1", vec![clip("a", SECOND, 2 * SECOND)]),
        overlay(
            "o2",
            vec![
                clip("b", 2 * SECOND, SECOND),
                clip("c", 12 * SECOND, SECOND),
            ],
        ),
        main_lane(vec![
            clip("m1", 0, 4 * SECOND),
            clip("m2", 4 * SECOND, 3 * SECOND),
            clip("m3", 7 * SECOND, 5 * SECOND),
        ]),
        song("s", vec![clip("s", 0, 8 * SECOND)]),
    ]
}

fn film_strip(focus: Option<RowGroup>) -> StripTouch {
    let mut strip = measured(390.0, ZOOM);
    strip.set_lanes(film(), focus);
    strip
}

fn snap_of(id: &str, grab: Grab) -> Arc<DragSnap> {
    let reach = Micros(166_666);
    Arc::new(DragSnap::new(&draft(&film()), &SegmentId::new(id), grab.edge(), reach).unwrap())
}

fn begin(strip: &mut StripTouch, id: &str, grab: Grab) -> u64 {
    let begun = strip.begin(&SegmentId::new(id), grab, Micros(0)).unwrap();
    begun.look.drag
}

fn moved(look: &HeldLook) -> (f64, f64, Option<f64>) {
    match look.place {
        HeldPlace::Move { x, y, opens_y } => (x, y, opens_y),
        HeldPlace::Trim { .. } | HeldPlace::Reorder { .. } => panic!("{look:?}"),
    }
}

/// 60 points right of `a`'s place is one second, so 175 is within ten
/// points of the cut four seconds in.
#[test]
fn the_snapping_pulls_the_clip_once_it_comes() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    let begun = strip
        .begin(&SegmentId::new("a"), Grab::Move, Micros(0))
        .unwrap();
    assert_eq!(begun.snap, Micros(166_666));
    assert_eq!(moved(&begun.look), (0.0, 0.0, None));
    assert!(!begun.look.ticking && begun.look.line.is_none());
    let look = strip.drag(175.0, 3.0, 200.0, Micros(0)).unwrap();
    assert!((moved(&look).0 - 175.0).abs() < 1e-3 && look.line.is_none());

    let given = strip
        .give_snap(begun.look.drag, snap_of("a", Grab::Move), Micros(0))
        .unwrap();
    assert_eq!(given.line, Some(Micros(4 * SECOND)));
    assert!((moved(&given).0 - 180.0).abs() < 1e-3);
    assert_eq!(strip.look(Micros(0)), Some(given));
}

#[test]
fn a_late_snap_for_an_old_drag_is_ignored() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    let old = begin(&mut strip, "a", Grab::Move);
    let late = snap_of("a", Grab::Move);
    strip.cancel();
    assert_eq!(strip.give_snap(old, Arc::clone(&late), Micros(0)), None);

    // The phones took it for a new drag of the same clip; here its number
    // tells it apart.
    let new = begin(&mut strip, "a", Grab::Move);
    assert_ne!(old, new);
    let shown = strip.drag(175.0, 0.0, 200.0, Micros(0));
    assert_eq!(strip.give_snap(old, Arc::clone(&late), Micros(0)), None);
    assert_eq!(strip.look(Micros(0)), shown);
    assert!(strip.give_snap(new, Arc::clone(&late), Micros(0)).is_some());
    assert_ne!(strip.look(Micros(0)), shown);

    // Nor once that drag was let go.
    strip.drop_held(175.0, 0.0, Micros(0));
    assert_eq!(strip.give_snap(new, late, Micros(0)), None);
}

#[test]
fn an_old_drag_does_not_land_for_the_one_after_it() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    let first = begin(&mut strip, "a", Grab::Move);
    strip.drag(30.0, 0.0, 200.0, Micros(0)).unwrap();
    assert!(!strip.landed(first), "still under the finger");
    assert!(matches!(
        strip.drop_held(30.0, 0.0, Micros(0)),
        Dropped::Move { .. }
    ));
    let second = begin(&mut strip, "b", Grab::Move);
    assert!(!strip.landed(first));
    assert_eq!(strip.look(Micros(0)).unwrap().drag, second);
    strip.drag(10.0, 0.0, 200.0, Micros(0)).unwrap();
    strip.drop_held(10.0, 0.0, Micros(0));
    assert!(!strip.landed(first) && !strip.landed(second + 1));
    assert!(strip.landed(second));
    assert_eq!(strip.look(Micros(0)), None);
    assert!(!strip.landed(second), "once");
}

/// On both phones a clip let go stays put until it is read back, and
/// neither time nor a late finger moves it.
#[test]
fn a_clip_let_go_stays_until_it_lands() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    let drag = begin(&mut strip, "a", Grab::Move);
    strip.give_snap(drag, snap_of("a", Grab::Move), Micros(0));
    strip.drag(175.0, 20.0, 200.0, Micros(0)).unwrap();
    strip.drop_held(175.0, 20.0, Micros(0));
    let left = strip.look(Micros(0)).unwrap();
    assert!((moved(&left).0 - 180.0).abs() < 1e-3, "{left:?}");
    assert_eq!((left.line, left.ticking), (None, false));
    assert_eq!(moved(&left).2, None);
    assert_eq!(strip.look(Micros(5 * SECOND)), Some(left.clone()));
    assert_eq!(strip.drag(0.0, 0.0, 389.0, Micros(0)), None);
    assert_eq!(strip.drop_held(0.0, 0.0, Micros(0)), Dropped::Nothing);
    assert_eq!(strip.tick(0.1, Micros(0)), Tick::default());
    // Its edit is on the way, so a cancel does not put it back.
    strip.cancel();
    assert_eq!(strip.look(Micros(0)), Some(left));
    // Zooming keeps it at its time.
    strip.set_view(390.0, 400.0, ZOOM * 2.0);
    assert!((moved(&strip.look(Micros(0)).unwrap()).0 - 360.0).abs() < 1e-3);
    assert!(strip.landed(drag));
}

#[test]
fn a_cancelled_drag_goes_back_and_records_nothing() {
    for (id, grab) in [
        ("a", Grab::Move),
        ("m1", Grab::TrimStart),
        ("m3", Grab::TrimEnd),
    ] {
        let mut strip = film_strip(Some(RowGroup::Overlays));
        let drag = begin(&mut strip, id, grab);
        assert!(strip.drag(30.0, 0.0, 389.0, Micros(0)).unwrap().ticking);
        strip.cancel();
        assert_eq!(strip.look(Micros(0)), None);
        assert_eq!(strip.drag(40.0, 0.0, 200.0, Micros(0)), None);
        assert_eq!(strip.tick(0.1, Micros(0)), Tick::default());
        assert_eq!(strip.drop_held(40.0, 0.0, Micros(0)), Dropped::Nothing);
        assert!(!strip.landed(drag));
    }
}

/// Android sent a move to the same place, which could snap.
#[test]
fn a_hold_the_finger_never_moved_records_nothing() {
    for (id, grab) in [("a", Grab::Move), ("m1", Grab::TrimEnd)] {
        let mut strip = film_strip(Some(RowGroup::Overlays));
        let drag = begin(&mut strip, id, grab);
        strip.give_snap(drag, snap_of(id, grab), Micros(0));
        strip.look(Micros(9)).unwrap();
        assert_eq!(strip.drop_held(0.0, 0.0, Micros(0)), Dropped::Nothing);
        assert_eq!(strip.look(Micros(0)), None);
        assert!(!strip.landed(drag));
    }
}

/// The phones sent these as edits, and each left an undo step that changed
/// nothing.
#[test]
fn a_clip_or_edge_brought_back_records_nothing() {
    // The last one: down into the gap by its own row, where it is alone.
    for (id, grab, dy) in [
        ("a", Grab::Move, 0.0),
        ("m2", Grab::TrimStart, 0.0),
        ("m1", Grab::TrimEnd, 0.0),
        ("a", Grab::Move, 24.0),
    ] {
        let mut strip = film_strip(Some(RowGroup::Overlays));
        let drag = begin(&mut strip, id, grab);
        strip.give_snap(drag, snap_of(id, grab), Micros(0));
        strip.drag(60.0, dy, 200.0, Micros(0)).unwrap();
        assert_eq!(strip.drop_held(0.0, dy, Micros(0)), Dropped::Nothing);
        assert_eq!(strip.look(Micros(0)), None, "{id}: rests at once");
        assert!(!strip.landed(drag));
    }
}

/// Back at its time is still a move when it goes to another row.
#[test]
fn a_clip_at_its_own_time_on_another_row_is_a_move() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    let drag = begin(&mut strip, "c", Grab::Move);
    strip.give_snap(drag, snap_of("c", Grab::Move), Micros(0));
    strip.drag(0.0, -48.0, 200.0, Micros(0)).unwrap();
    let dropped = strip.drop_held(0.0, -48.0, Micros(0));
    let up = DropSpot {
        row: 0,
        between: false,
    };
    assert!(
        matches!(dropped, Dropped::Move { spot, start: Micros(12_000_000), .. } if spot == up),
        "{dropped:?}"
    );
    assert!(strip.landed(drag));
}

#[test]
fn a_locked_or_unknown_clip_is_not_taken() {
    let mut lanes = film();
    lanes[1].locked = true;
    lanes[2].locked = true;
    let mut strip = measured(390.0, ZOOM);
    strip.set_lanes(lanes, None);
    for (id, grab) in [
        // Its row still shows, as only one of the row's lanes is locked.
        ("b", Grab::Move),
        ("m1", Grab::TrimStart),
        ("m1", Grab::TrimEnd),
        ("gone", Grab::Move),
        ("gone", Grab::TrimEnd),
    ] {
        assert_eq!(strip.begin(&SegmentId::new(id), grab, Micros(0)), None);
        assert_eq!(strip.look(Micros(0)), None);
    }
    // A drag that is going on is not disturbed, and main is not moved.
    let mut strip = film_strip(Some(RowGroup::Overlays));
    let drag = begin(&mut strip, "a", Grab::Move);
    for (id, grab) in [("gone", Grab::Move), ("m1", Grab::Move)] {
        assert_eq!(strip.begin(&SegmentId::new(id), grab, Micros(0)), None);
    }
    assert_eq!(strip.look(Micros(0)).unwrap().drag, drag);
}

/// The reach is time, so a zoom while a clip is held would change it.
#[test]
fn the_snap_reach_is_the_one_the_drag_began_with() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    begin(&mut strip, "a", Grab::Move);
    strip.set_view(390.0, 400.0, ZOOM * 4.0);
    strip.drag(20.0, 0.0, 200.0, Micros(0)).unwrap();
    let dropped = strip.drop_held(20.0, 0.0, Micros(0));
    let Dropped::Move { snap, .. } = dropped else {
        panic!("{dropped:?}")
    };
    assert_eq!(snap, Micros(166_666));
}

#[test]
fn time_goes_on_sliding_while_the_finger_is_still() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    begin(&mut strip, "a", Grab::Move);
    // At the right side after going there: the fastest, 720 points a second.
    let look = strip.drag(100.0, 0.0, 390.0, Micros(0)).unwrap();
    assert!(look.ticking);
    let mut playhead = Micros(0);
    for frame in 1..=5 {
        let tick = strip.tick(0.1, playhead);
        assert!(tick.going);
        playhead = tick.seek.unwrap();
        // 72 points are 1.2 seconds, and the clip stays under the finger.
        assert!((playhead.0 - frame * 1_200_000).abs() <= frame);
        let look = strip.look(playhead).unwrap();
        let slid = playhead.0 as f64 * ZOOM;
        assert!((moved(&look).0 - slid - 100.0).abs() < 1e-3);
        assert!(look.ticking);
    }
    let Dropped::Move { start, .. } = strip.drop_held(100.0, 0.0, playhead) else {
        panic!()
    };
    assert!((start.0 - (SECOND + 1_666_666 + 6 * SECOND)).abs() <= 6);
    // Away from the side it stops, as it does when the finger lifts.
    begin(&mut strip, "a", Grab::Move);
    strip.drag(-100.0, 0.0, 0.0, playhead).unwrap();
    assert!(strip.tick(0.1, playhead).seek.unwrap() < playhead);
    assert!(!strip.drag(-100.0, 0.0, 33.0, playhead).unwrap().ticking);
    assert_eq!(strip.tick(0.1, playhead), Tick::default());
}

/// The line follows time as it slides, where the phones' went stale.
#[test]
fn the_landing_line_follows_time_under_a_still_finger() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    // "b" goes up to the row of "a", the topmost: there is room five seconds
    // on, and none once time has slid it back onto "a".
    let drag = begin(&mut strip, "b", Grab::Move);
    strip.give_snap(drag, snap_of("b", Grab::Move), Micros(0));
    let free = strip.drag(300.0, -48.0, 200.0, Micros(0)).unwrap();
    assert_eq!(moved(&free).2, None);
    let taken = strip.look(Micros(-5 * SECOND)).unwrap();
    assert!(moved(&taken).2.is_some(), "{taken:?}");
}

#[test]
fn a_clip_held_over_a_gap_shows_the_row_it_would_open() {
    // Rows: main at 0, "o1" at 64, "o2" at 112.
    let mut strip = film_strip(Some(RowGroup::Overlays));
    let drag = begin(&mut strip, "a", Grab::Move);
    let gap = strip.drag(0.0, 72.0, 200.0, Micros(0)).unwrap();
    assert_eq!(moved(&gap).2, None, "nothing knows the draft yet");
    let look = strip
        .give_snap(drag, snap_of("a", Grab::Move), Micros(0))
        .unwrap();
    assert_eq!(moved(&look), (0.0, 72.0, Some(156.0)));
    let dropped = strip.drop_held(0.0, 72.0, Micros(0));
    let under_the_last = DropSpot {
        row: 2,
        between: true,
    };
    assert!(
        matches!(dropped, Dropped::Move { spot, .. } if spot == under_the_last),
        "{dropped:?}"
    );
}

/// The kinds' rows stay as they were while a clip is held, as the selection
/// a hold makes would open its kind under the finger.
#[test]
fn the_rows_stay_until_the_clip_lands_or_the_drag_is_cancelled() {
    for lands in [true, false] {
        let mut strip = film_strip(None);
        let id = SegmentId::new("a");
        let before = strip.set_focus(None);
        let drag = begin(&mut strip, "a", Grab::Move);
        assert_eq!(strip.focus_after(Some(&id)), None);
        assert_eq!(strip.set_focus(Some(RowGroup::Overlays)), before);
        assert_eq!(strip.set_lanes(film(), Some(RowGroup::Audio)), before);
        if lands {
            strip.drag(10.0, 0.0, 200.0, Micros(0)).unwrap();
            strip.drop_held(10.0, 0.0, Micros(0));
            assert_eq!(strip.focus_after(Some(&id)), None);
            assert_eq!(strip.set_focus(Some(RowGroup::Overlays)), before);
            assert!(strip.landed(drag));
        } else {
            strip.cancel();
        }
        assert_eq!(strip.focus_after(Some(&id)), Some(RowGroup::Overlays));
        assert_ne!(strip.set_focus(Some(RowGroup::Overlays)), before);
    }
    // A trim does not hold them: its clip was selected before.
    let mut strip = film_strip(None);
    begin(&mut strip, "a", Grab::TrimEnd);
    assert_eq!(strip.set_focus(Some(RowGroup::Overlays)).rows.len(), 3);
}

#[test]
fn a_clip_on_a_row_of_several_lanes_moves_in_time_only() {
    let mut strip = film_strip(None);
    for dy in [-300.0, 0.0, 24.0, 300.0] {
        begin(&mut strip, "b", Grab::Move);
        strip.drag(60.0, dy, 200.0, Micros(0)).unwrap();
        let dropped = strip.drop_held(60.0, dy, Micros(0));
        let own = DropSpot {
            row: 1,
            between: false,
        };
        assert!(
            matches!(dropped, Dropped::Move { spot, start: Micros(3_000_000), .. } if spot == own),
            "{dy}: {dropped:?}"
        );
    }
}

#[test]
fn lanes_that_change_during_a_drag_keep_it_only_while_its_clip_can_be_held() {
    let held = |lanes: Vec<PhoneLane>| {
        let mut strip = film_strip(Some(RowGroup::Overlays));
        let drag = begin(&mut strip, "a", Grab::Move);
        strip.give_snap(drag, snap_of("a", Grab::Move), Micros(0));
        strip.drag(175.0, 0.0, 389.0, Micros(0)).unwrap();
        strip.set_lanes(lanes, Some(RowGroup::Overlays));
        (strip, drag)
    };
    // The same lanes change nothing.
    let (strip, _) = held(film());
    let look = strip.look(Micros(0)).unwrap();
    assert_eq!(look.line, Some(Micros(4 * SECOND)));

    // Its row goes under another, and its rest a second later: it is
    // followed there, without targets that may have gone.
    let mut other = film();
    other[0].clips[0].start = Micros(2 * SECOND);
    other.insert(0, overlay("new", vec![clip("n", 0, SECOND)]));
    let (mut strip, drag) = held(other);
    let look = strip.look(Micros(0)).unwrap();
    assert!((moved(&look).0 - 175.0).abs() < 1e-3 && look.line.is_none());
    assert!(look.ticking);
    // New snapping for the same drag is taken.
    assert!(
        strip
            .give_snap(drag, snap_of("a", Grab::Move), Micros(0))
            .is_some()
    );
    let dropped = strip.drop_held(180.0, 0.0, Micros(0));
    let own = DropSpot {
        row: 1,
        between: false,
    };
    assert!(
        matches!(dropped, Dropped::Move { spot, start: Micros(5_000_000), .. } if spot == own),
        "{dropped:?}"
    );

    let mut gone = film();
    gone[0].clips.clear();
    let mut locked = film();
    locked[0].locked = true;
    for lanes in [gone, locked] {
        let (mut strip, drag) = held(lanes);
        assert_eq!(strip.look(Micros(0)), None);
        assert_eq!(strip.drag(1.0, 0.0, 389.0, Micros(0)), None);
        assert_eq!(strip.tick(0.1, Micros(0)), Tick::default());
        assert_eq!(strip.drop_held(1.0, 0.0, Micros(0)), Dropped::Nothing);
        assert!(!strip.landed(drag));
    }
}

/// Once let go, its edit is waited for even if the clip has gone.
#[test]
fn a_clip_that_goes_after_it_was_let_go_still_lands() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    let drag = begin(&mut strip, "a", Grab::Move);
    strip.drag(5.0, 0.0, 200.0, Micros(0));
    strip.drop_held(5.0, 0.0, Micros(0));
    strip.set_lanes(Vec::new(), None);
    assert_eq!(strip.look(Micros(0)), None);
    assert!(strip.landed(drag));
}

#[test]
fn places_and_times_off_the_scale_do_not_move_the_clip_wrong() {
    let mut strip = film_strip(Some(RowGroup::Overlays));
    begin(&mut strip, "a", Grab::Move);
    let kept = moved(&strip.drag(20.0, 5.0, 200.0, Micros(0)).unwrap());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let look = strip.drag(bad, bad, bad, Micros(0)).unwrap();
        assert_eq!((moved(&look), look.ticking), (kept, false));
    }
    strip.drag(100.0, 5.0, 390.0, Micros(0)).unwrap();
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        let tick = strip.tick(bad, Micros(7));
        assert_eq!((tick.seek, tick.going), (Some(Micros(7)), true), "{bad}");
    }
    // The ends of time hold.
    let far = strip.tick(f64::MAX, Micros(5)).seek;
    assert_eq!(far, Some(Micros(i64::MAX)));
    for playhead in [i64::MIN, i64::MAX] {
        for (id, grab) in [("a", Grab::Move), ("m1", Grab::TrimEnd)] {
            for dx in [f64::MIN, f64::MAX] {
                let drag = begin(&mut strip, id, grab);
                strip.give_snap(drag, snap_of(id, grab), Micros(playhead));
                let look = strip.drag(dx, dx, 200.0, Micros(playhead)).unwrap();
                match look.place {
                    HeldPlace::Move { x, .. } => assert!(x.is_finite()),
                    HeldPlace::Trim { width, .. } => assert!(width >= LEAST_WIDTH),
                    HeldPlace::Reorder { .. } => panic!("{look:?}"),
                }
                strip.drop_held(dx, dx, Micros(playhead));
            }
        }
    }
}
