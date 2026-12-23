//! Main's squares against what the phones' own code answered, the life of a
//! reorder, and where the editor then puts the clip.

use super::*;
use crate::tests::{Roots, Temp, fixture, still};

const REORDER: &str = include_str!("../../../tests/data/strip/reorder.json");
const SECOND: i64 = 1_000_000;
const ZOOM: f64 = FIRST_PIXEL_SIZE;

/// Main with `count` clips of two seconds, "m0" first, and an overlay.
fn film(count: usize) -> Vec<PhoneLane> {
    let clips = (0..count)
        .map(|index| {
            let start = i64::try_from(index).unwrap() * 2 * SECOND;
            clip(&format!("m{index}"), start, 2 * SECOND)
        })
        .collect();
    vec![
        overlay("o", vec![clip("o1", SECOND, 2 * SECOND)]),
        main_lane(clips),
    ]
}

fn film_strip(count: usize, width: f64) -> StripTouch {
    let mut strip = StripTouch::new();
    strip.set_view(width, 400.0, ZOOM);
    strip.set_lanes(film(count), None);
    strip
}

/// Take `id` with the middle of its two seconds under the playhead.
fn take(strip: &mut StripTouch, index: usize) -> HeldLook {
    let id = SegmentId::new(format!("m{index}"));
    let playhead = Micros((2 * i64::try_from(index).unwrap() + 1) * SECOND);
    strip.begin(&id, Grab::Reorder, playhead).unwrap().look
}

fn drag(strip: &mut StripTouch, dx: f64) -> HeldLook {
    strip.drag(dx, 0.0, 200.0, Micros(0)).unwrap()
}

fn drop_at(strip: &mut StripTouch, dx: f64) -> Dropped {
    strip.drop_held(dx, 0.0, Micros(0))
}

fn reordered(id: &str, place: usize) -> Dropped {
    Dropped::Reorder {
        clip: SegmentId::new(id),
        place,
    }
}

/// The held square's middle, the first place's left edge, and the place.
fn squares(look: &HeldLook) -> (f64, f64, usize) {
    match look.place {
        HeldPlace::Reorder {
            middle,
            first,
            place,
            square,
            step,
        } => {
            assert_eq!((square, step), (52.0, 58.0));
            assert_eq!(look.line, None);
            (middle, first, place)
        }
        _ => panic!("{look:?}"),
    }
}

/// Where the other clips are drawn: every place but the held clip's.
fn slots(look: &HeldLook, count: usize) -> Vec<f64> {
    let (_, first, place) = squares(look);
    (0..count)
        .filter(|index| *index != place)
        .map(|index| first + index as f64 * 58.0)
        .collect()
}

/// Tick at 60 a second until the row stops, and say how many it took.
fn scroll_out(strip: &mut StripTouch) -> usize {
    for ticks in 1..10_000 {
        let tick = strip.tick(1.0 / 60.0, Micros(0));
        assert_eq!(tick.seek, None, "time stays still");
        let look = strip.look(Micros(0)).unwrap();
        assert_eq!(look.ticking, tick.going);
        if !tick.going {
            return ticks;
        }
    }
    panic!("the row never stops")
}

#[test]
fn the_squares_gather_where_the_phones_had_them() {
    let (mut checked, mut off_main) = (0, 0);
    for case in cases_of(REORDER) {
        let given = &case["in"];
        let Some(playheads) = given.get("playheads_us") else {
            continue;
        };
        let name = case["name"].as_str().unwrap();
        let answer = chosen(&case["answer"]);
        let mut strip = StripTouch::new();
        let zoom = number(&given["pixel_size"]);
        strip.set_view(number(&given["strip_width"]), 400.0, zoom);
        strip.set_lanes(lanes(&case), None);
        let id = SegmentId::new(given["clip"].as_str().unwrap());
        for (playhead, theirs) in list(playheads).iter().zip(list(&answer["middle"])) {
            let playhead = Micros(playhead.as_i64().unwrap());
            let Some(begun) = strip.begin(&id, Grab::Reorder, playhead) else {
                // The phones worked it out for an overlay too, though a
                // finger never reorders one.
                assert_eq!(name, "where the square of a clip off main starts");
                off_main += 1;
                continue;
            };
            close(strip.held.as_ref().unwrap().squares.press, theirs, name);
            assert!(squares(&begun.look).0 <= number(&given["strip_width"]));
            checked += 1;
        }
    }
    assert!(checked > 500 && off_main == 3, "{checked}, {off_main}");
}

#[test]
fn the_squares_follow_the_finger_as_on_the_phones() {
    let (mut checked, mut halves, mut gone) = (0, 0, 0);
    for case in cases_of(REORDER) {
        let given = &case["in"];
        let Some(points) = given.get("points") else {
            continue;
        };
        let name = case["name"].as_str().unwrap();
        let answer = chosen(&case["answer"]);
        let press = number(&given["press"]);
        let id = SegmentId::new(given["clip"].as_str().unwrap());
        let lanes = lanes(&case);
        let count = lanes.iter().find(|lane| lane.main).unwrap().clips.len();
        let mut strip = StripTouch::new();
        strip.set_view(number(&given["strip_width"]), 400.0, ZOOM);
        strip.set_lanes(lanes, None);
        for ((point, theirs), both) in list(points)
            .iter()
            .zip(list(&answer["points"]))
            .zip(list(&case["answer"]["points"]))
        {
            let Some(_) = strip.begin(&id, Grab::Reorder, Micros(0)) else {
                // The phones went on with the first place. Here it is over.
                assert_eq!(id, SegmentId::new("gone"), "{name}");
                gone += 1;
                continue;
            };
            let at = format!("{name}: {point}");
            // The row anywhere at all, past its limits too.
            let held = strip.held.as_mut().unwrap();
            held.squares.press = press;
            held.squares.shift = number(&point[1]);
            let look = drag(&mut strip, number(&point[0]) - press);
            let (middle, _, place) = squares(&look);
            close(middle, &theirs["held"], &at);
            assert_eq!(json!(place), theirs["place"], "{at}");
            let ours = slots(&look, count);
            assert_eq!(ours.len(), list(&theirs["slots"]).len(), "{at}");
            for (ours, theirs) in ours.into_iter().zip(list(&theirs["slots"])) {
                close(ours, theirs, &at);
            }
            // The iPhone's answer was taken where the two rounded a half
            // square differently.
            halves += usize::from(both["place"].is_object());

            strip.tick(number(&given["seconds"]), Micros(0));
            let shift = strip.held.as_ref().unwrap().squares.shift;
            close(shift, &theirs["scrolled"], &at);
            checked += 1;
        }
    }
    assert_eq!((halves, gone), (10, 6));
    assert!(checked > 500, "{checked}");
}

/// Android rounded a half to the right on both sides, so a clip dragged
/// left landed one place later there. Here both sides are alike.
#[test]
fn halfway_to_a_place_is_that_place_on_both_sides() {
    for (dx, place) in [
        (28.9, 4),
        (29.0, 5),
        (87.0, 6),
        (-28.9, 4),
        (-29.0, 3),
        (-87.0, 2),
    ] {
        let mut strip = film_strip(9, 1024.0);
        take(&mut strip, 4);
        assert_eq!(squares(&drag(&mut strip, dx)).2, place, "{dx}");
    }
}

#[test]
fn one_clip_has_nowhere_to_go() {
    let mut strip = film_strip(1, 390.0);
    let look = take(&mut strip, 0);
    assert_eq!(squares(&look), (195.0, 169.0, 0));
    assert!(!look.ticking);
    for dx in [-900.0, -60.0, 0.0, 60.0, 900.0] {
        take(&mut strip, 0);
        let look = drag(&mut strip, dx);
        assert_eq!((squares(&look).2, look.ticking), (0, false), "{dx}");
        assert!(slots(&look, 1).is_empty());
        assert_eq!(drop_at(&mut strip, dx), Dropped::Nothing);
        assert_eq!(strip.look(Micros(0)), None);
    }
}

#[test]
fn two_clips_change_places() {
    for (index, dx) in [(0, 29.0), (0, 500.0), (1, -29.0), (1, -500.0)] {
        let mut strip = film_strip(2, 390.0);
        take(&mut strip, index);
        let look = drag(&mut strip, dx);
        let other = 1 - index;
        let (_, first, place) = squares(&look);
        assert_eq!(place, other);
        // The other takes the place the held one left.
        assert_eq!(slots(&look, 2), [first + index as f64 * 58.0]);
        let dropped = drop_at(&mut strip, dx);
        assert_eq!(dropped, reordered(&format!("m{index}"), other));
    }
}

#[test]
fn a_row_that_fits_never_scrolls() {
    // Five squares are 284 wide, and 390 leaves 314 for them.
    for index in 0..5 {
        for dx in [-400.0, -20.0, 0.0, 20.0, 400.0] {
            let mut strip = film_strip(5, 390.0);
            take(&mut strip, index);
            let look = drag(&mut strip, dx);
            let (_, first, _) = squares(&look);
            assert!(first >= 8.0 && first + 284.0 <= 322.0, "{index}: {first}");
            assert!(!look.ticking, "{index} by {dx}");
            assert_eq!(strip.tick(0.1, Micros(0)), Tick::default());
            assert_eq!(strip.look(Micros(0)), Some(look));
        }
    }
}

#[test]
fn a_long_row_scrolls_to_both_ends_and_stops() {
    let mut strip = film_strip(20, 390.0);
    let look = take(&mut strip, 10);
    assert!(!look.ticking, "in the middle");

    // At the right side: 360 points a second, half of what time slides at.
    let look = drag(&mut strip, 400.0);
    assert!(look.ticking);
    let (middle, first, place) = squares(&look);
    // The add button keeps it out of the last 60 points.
    assert_eq!(middle, 390.0 - 60.0 - 26.0);
    assert!(strip.tick(0.1, Micros(0)).going);
    let (still, later, further) = squares(&strip.look(Micros(0)).unwrap());
    assert_eq!(still, middle);
    assert!((later - (first - 36.0)).abs() < 1e-9 && further >= place);
    scroll_out(&mut strip);
    let look = strip.look(Micros(0)).unwrap();
    let (_, first, place) = squares(&look);
    assert!((first + 19.0 * 58.0 + 52.0 - 322.0).abs() < 1e-9);
    assert_eq!(place, 19);
    assert_eq!(strip.tick(0.1, Micros(0)), Tick::default());
    assert_eq!(strip.look(Micros(0)), Some(look), "it stays there");

    // Then all the way back to the left.
    assert!(drag(&mut strip, -400.0).ticking);
    assert!(scroll_out(&mut strip) > 100);
    let (middle, first, place) = squares(&strip.look(Micros(0)).unwrap());
    assert!((first - 8.0).abs() < 1e-9);
    assert_eq!((middle, place), (28.0, 0));
    assert_eq!(drop_at(&mut strip, -400.0), reordered("m10", 0));
}

/// The nearer the side, the faster, and only within 32 points of it.
#[test]
fn the_row_scrolls_faster_nearer_the_side() {
    let mut last = 0.0;
    for (left, pace) in [(32.0, 0.0), (31.0, 69.375), (16.0, 210.0), (2.0, 341.25)] {
        let mut strip = film_strip(20, 390.0);
        let press = squares(&take(&mut strip, 10)).0;
        let look = drag(&mut strip, left + 26.0 - press);
        assert_eq!(look.ticking, pace > 0.0, "{left}");
        let before = squares(&look).1;
        strip.tick(0.01, Micros(0));
        let gone = squares(&strip.look(Micros(0)).unwrap()).1 - before;
        assert!((gone - pace * 0.01).abs() < 1e-9, "{left}: {gone}");
        assert!(gone >= last);
        last = gone;
    }
}

#[test]
fn a_strip_narrower_than_the_squares_still_reorders() {
    for width in [0.0, 40.0, 80.0, 130.0] {
        let mut strip = film_strip(5, width);
        take(&mut strip, 2);
        for dx in [-300.0, 0.0, 300.0] {
            let (middle, first, place) = squares(&drag(&mut strip, dx));
            assert!(middle.is_finite() && first.is_finite() && place < 5);
            for _ in 0..200 {
                strip.tick(0.1, Micros(0));
            }
            assert!(!strip.look(Micros(0)).unwrap().ticking, "{width}");
        }
        strip.cancel();
    }
    // The 80 point case of the fixtures, to its end.
    let mut strip = film_strip(5, 80.0);
    take(&mut strip, 2);
    scroll_out(&mut strip);
    let (middle, first, place) = squares(&strip.look(Micros(0)).unwrap());
    assert_eq!((middle, first, place), (-6.0, 8.0, 0));
}

/// Scrubbed out of sight between the press and the hold, or taken by a
/// finger on what is left of it.
#[test]
fn a_clip_out_of_sight_is_held_from_the_middle() {
    let mut strip = film_strip(40, 390.0);
    let id = SegmentId::new("m20");
    for playhead in [i64::MIN, -9_000 * SECOND, 0, 79 * SECOND, i64::MAX] {
        let begun = strip.begin(&id, Grab::Reorder, Micros(playhead)).unwrap();
        assert_eq!(squares(&begun.look).0, 195.0, "{playhead}");
        assert_eq!(squares(&begun.look).2, 20);
        assert_eq!(drop_at(&mut strip, 0.0), Dropped::Nothing);
    }
}

#[test]
fn a_clip_put_back_in_its_place_records_nothing() {
    let mut strip = film_strip(5, 390.0);
    let drag_no = take(&mut strip, 2).drag;
    assert_eq!(squares(&drag(&mut strip, 60.0)).2, 3);
    assert_eq!(squares(&drag(&mut strip, 20.0)).2, 2);
    assert_eq!(drop_at(&mut strip, 20.0), Dropped::Nothing);
    assert_eq!(strip.look(Micros(0)), None);
    assert!(!strip.landed(drag_no), "nothing is waited for");
    // Nor a hold with no drag at all.
    take(&mut strip, 2);
    assert_eq!(drop_at(&mut strip, 0.0), Dropped::Nothing);
}

/// Held near a side, the row goes by under a finger that never moved. The
/// picture shows it at another place, so that is where it goes.
#[test]
fn a_still_finger_drops_where_the_row_scrolled_to() {
    let mut strip = film_strip(20, 390.0);
    let id = SegmentId::new("m10");
    // Its part on screen is at the right side.
    let begun = strip
        .begin(&id, Grab::Reorder, Micros(17 * SECOND))
        .unwrap();
    assert!(begun.look.ticking, "before any drag");
    scroll_out(&mut strip);
    assert_eq!(drop_at(&mut strip, 0.0), reordered("m10", 19));
}

#[test]
fn a_cancelled_reorder_folds_back_and_records_nothing() {
    let mut strip = film_strip(20, 390.0);
    let rows = strip.set_focus(None);
    let drag_no = take(&mut strip, 10).drag;
    assert!(drag(&mut strip, 400.0).ticking);
    strip.tick(0.5, Micros(0));
    strip.cancel();
    assert_eq!(strip.look(Micros(0)), None);
    assert_eq!(strip.tick(0.1, Micros(0)), Tick::default());
    assert_eq!(strip.drag(1.0, 0.0, 200.0, Micros(0)), None);
    assert_eq!(drop_at(&mut strip, 400.0), Dropped::Nothing);
    assert!(!strip.landed(drag_no));
    assert_eq!(strip.set_focus(None), rows);
    // The next one starts with the row unscrolled.
    let (middle, first, place) = squares(&take(&mut strip, 10));
    assert_eq!((first, place), (middle - 26.0 - 580.0, 10));
}

#[test]
fn the_squares_stay_until_the_new_order_is_read_back() {
    let mut strip = film_strip(20, 390.0);
    let drag_no = take(&mut strip, 10).drag;
    drag(&mut strip, 400.0);
    strip.tick(0.1, Micros(0));
    let shown = strip.look(Micros(0)).unwrap();
    let place = squares(&shown).2;
    assert_eq!(drop_at(&mut strip, 400.0), reordered("m10", place));
    let left = strip.look(Micros(0)).unwrap();
    assert_eq!((&left.place, left.ticking), (&shown.place, false));
    assert_eq!(strip.tick(0.1, Micros(0)), Tick::default());
    // Its edit is on the way, so neither a cancel nor a finger undoes it.
    strip.cancel();
    assert_eq!(strip.drag(0.0, 0.0, 200.0, Micros(0)), None);
    assert_eq!(drop_at(&mut strip, 0.0), Dropped::Nothing);

    let mut after = film(20);
    let clips = &mut after[1].clips;
    let held = clips.remove(10);
    clips.insert(place, held);
    strip.set_lanes(after, None);
    assert_eq!(strip.look(Micros(0)), Some(left), "no jump as it is read");
    assert!(!strip.landed(drag_no + 1) && strip.landed(drag_no));
    assert_eq!(strip.look(Micros(0)), None);
}

#[test]
fn a_clip_that_goes_during_the_hold_ends_it() {
    let mut gone = film(5);
    gone[1].clips.remove(2);
    let mut locked = film(5);
    locked[1].locked = true;
    let mut off_main = film(5);
    let clip = off_main[1].clips.remove(2);
    off_main[0].clips.push(clip);
    for lanes in [gone, locked, off_main, Vec::new()] {
        let mut strip = film_strip(5, 390.0);
        let drag_no = take(&mut strip, 2).drag;
        drag(&mut strip, 60.0);
        strip.set_lanes(lanes, None);
        assert_eq!(strip.look(Micros(0)), None);
        assert_eq!(strip.drag(70.0, 0.0, 200.0, Micros(0)), None);
        assert_eq!(strip.tick(0.1, Micros(0)), Tick::default());
        assert_eq!(drop_at(&mut strip, 70.0), Dropped::Nothing);
        assert!(!strip.landed(drag_no));
    }
}

#[test]
fn another_clip_that_comes_or_goes_keeps_the_hold() {
    let mut strip = film_strip(20, 390.0);
    take(&mut strip, 10);
    drag(&mut strip, 400.0);
    scroll_out(&mut strip);
    // Fewer clips: the last square is still at the add button's margin.
    let mut fewer = film(20);
    fewer[1].clips.truncate(14);
    fewer[1].clips.remove(0);
    strip.set_lanes(fewer, None);
    let (_, first, place) = squares(&strip.look(Micros(0)).unwrap());
    assert!((first + 12.0 * 58.0 + 52.0 - 322.0).abs() < 1e-9, "{first}");
    assert_eq!(place, 12);
    // One clip left, itself.
    let mut alone = film(20);
    alone[1].clips.retain(|clip| clip.id.as_str() == "m10");
    strip.set_lanes(alone, None);
    assert_eq!(squares(&strip.look(Micros(0)).unwrap()).2, 0);
    assert_eq!(drop_at(&mut strip, 400.0), Dropped::Nothing);
}

/// The strip can change width in a hold: the row is kept in the new limits.
#[test]
fn a_wider_strip_keeps_the_row_in_its_limits() {
    let mut strip = film_strip(20, 390.0);
    take(&mut strip, 10);
    drag(&mut strip, 400.0);
    scroll_out(&mut strip);
    strip.set_view(700.0, 400.0, ZOOM);
    let look = strip.look(Micros(0)).unwrap();
    let (_, first, _) = squares(&look);
    assert!(first + 19.0 * 58.0 + 52.0 >= 632.0 - 1e-9, "{first}");
    let held = strip.held.as_ref().unwrap().squares;
    assert_eq!(held, held.scrolled(held.shift, 700.0));
}

#[test]
fn only_a_clip_on_main_is_reordered() {
    let mut strip = film_strip(3, 390.0);
    for id in ["o1", "gone"] {
        let id = SegmentId::new(id);
        assert_eq!(strip.begin(&id, Grab::Reorder, Micros(0)), None);
    }
    let mut lanes = film(3);
    lanes[1].locked = true;
    strip.set_lanes(lanes, None);
    let id = SegmentId::new("m1");
    assert_eq!(strip.begin(&id, Grab::Reorder, Micros(0)), None);
}

/// Time does not slide under a reorder and nothing pulls it, so neither the
/// finger's place in the strip nor a snapping changes it.
#[test]
fn a_reorder_neither_snaps_nor_slides_time() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let media = host
        .import_probed(&fixture("pattern.png"), still(2 * SECOND))
        .unwrap();
    let ids = [(); 5].map(|()| host.append(&media).unwrap());
    let mut strip = StripTouch::new();
    strip.set_view(390.0, 400.0, ZOOM);
    strip.set_lanes(host.lanes(), None);
    let begun = strip.begin(&ids[1], Grab::Reorder, Micros(0)).unwrap();
    let snap = host.drag_snap(&ids[1], None, begun.snap).unwrap();
    let snap = std::sync::Arc::new(snap);
    assert_eq!(strip.give_snap(begun.look.drag, snap, Micros(0)), None);
    let look = strip.drag(60.0, 90.0, 389.0, Micros(0)).unwrap();
    assert_eq!((look.line, look.ticking), (None, false));
    assert_eq!(strip.look(Micros(9 * SECOND)), Some(look));
}

#[test]
fn places_off_the_scale_do_not_move_the_square_wrong() {
    let mut strip = film_strip(20, 390.0);
    take(&mut strip, 10);
    let kept = drag(&mut strip, 60.0);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(strip.drag(bad, bad, bad, Micros(0)), Some(kept.clone()));
        strip.tick(bad, Micros(0));
        assert_eq!(strip.look(Micros(0)), Some(kept.clone()));
    }
    for (dx, place) in [(f64::MAX, 19), (f64::MIN, 0)] {
        assert!(drag(&mut strip, dx).ticking);
        for bad in [f64::NAN, -1.0] {
            let before = strip.look(Micros(0));
            strip.tick(bad, Micros(0));
            assert_eq!(strip.look(Micros(0)), before);
        }
        // An hour between two frames goes to the end and no further.
        assert!(!strip.tick(3_600.0, Micros(0)).going);
        assert_eq!(squares(&strip.look(Micros(0)).unwrap()).2, place);
    }
}

/// What the last look shows is the order `reorder` gives, in one undo step.
#[test]
fn a_clip_lands_at_the_place_the_last_look_left_open() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let source = fixture("pattern.png");
    let ids: Vec<SegmentId> = (1..=12)
        .map(|tenths| {
            let length = still(tenths * SECOND / 2);
            let media = host.import_probed(&source, length).unwrap();
            host.append(&media).unwrap()
        })
        .collect();
    let order = |host: &crate::PhoneHost| -> Vec<SegmentId> {
        let lanes = host.lanes();
        let main = lanes.iter().find(|lane| lane.main).unwrap();
        main.clips.iter().map(|clip| clip.id.clone()).collect()
    };
    assert_eq!(order(&host), ids);
    let mut strip = StripTouch::new();
    strip.set_view(390.0, 400.0, ZOOM);
    strip.set_lanes(host.lanes(), Some(RowGroup::Overlays));
    let (mut moved, mut kept) = (0, 0);
    for (index, id) in ids.iter().enumerate() {
        for dx in [-400.0, -130.0, -29.0, -10.0, 0.0, 29.0, 100.0, 400.0] {
            for ticks in [0, 20] {
                let before = host.draft().clone();
                let revision = host.revision();
                let begun = strip.begin(id, Grab::Reorder, Micros(9 * SECOND)).unwrap();
                strip.drag(dx, 0.0, 200.0, Micros(0)).unwrap();
                for _ in 0..ticks {
                    strip.tick(1.0 / 60.0, Micros(0));
                }
                let place = squares(&strip.look(Micros(0)).unwrap()).2;
                assert_eq!(host.revision(), revision, "a look records nothing");
                match drop_at(&mut strip, dx) {
                    Dropped::Nothing => {
                        assert_eq!(place, index);
                        kept += 1;
                        continue;
                    }
                    Dropped::Reorder { clip, place: to } => {
                        assert_eq!((&clip, to), (id, place));
                        host.reorder(&clip, u32::try_from(to).unwrap()).unwrap();
                    }
                    other => panic!("{other:?}"),
                }
                let mut wanted = ids.clone();
                let held = wanted.remove(index);
                wanted.insert(place, held);
                assert_eq!(order(&host), wanted);
                strip.set_lanes(host.lanes(), None);
                assert!(strip.landed(begun.look.drag));
                host.undo().unwrap();
                strip.set_lanes(host.lanes(), None);
                assert_eq!(host.draft(), &before, "one undo");
                moved += 1;
            }
        }
    }
    assert!(moved > 80 && kept > 20, "{moved} {kept}");
}
