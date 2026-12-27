//! What a phone pays for each finger move of a drag on a large project, and
//! for its rows after an edit.
//!
//! The printed times are for a release build:
//! `cargo test --release -p cutlass-ffi --test strip_touch_timing -- --ignored --nocapture`

#![cfg(test)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cutlass_editor::{MoveGesture, Pointer, TimelineScale, plan_move, plan_move_between};
use cutlass_ffi::{Drag, DragSnap, Grab, RowGroup, SnapLook, Spot, StripTouch, phone_lanes};
use cutlass_model::{
    Draft, MaterialAudio, MaterialId, MaterialSpeed, MaterialText, MaterialVideo, Micros,
    RawMaterial, Segment, SegmentId, TimeRange, Track, TrackFlag, TrackType,
};

const CLIPS: usize = 1_000;
const ROWS: usize = 4;
const LENGTH: i64 = 1_000_000;
const SNAP: Micros = Micros(100_000);
/// 60 points a second.
const PIXEL_SIZE: f64 = 60.0 / 1_000_000.0;
/// On its own row, and in the gap under it, where it opens one.
const DOWN: [(f64, &str); 2] = [(0.0, "on a row"), (24.0, "in a gap")];

/// Text, an overlay, main and sound, with the clips shared out between them
/// and `refs` materials of its own on every clip.
fn large(refs: usize) -> Draft {
    let mut draft = Draft::empty("D");
    let mut text = Track::main("text");
    text.kind = TrackType::Text;
    let mut overlay = Track::main("overlay");
    overlay.flag = TrackFlag::SubVideo;
    let mut main = draft.tracks.remove(0);
    main.id = "main".into();
    let mut sound = Track::main("sound");
    sound.kind = TrackType::Audio;
    draft.tracks = vec![text, overlay, main, sound];

    draft.materials.texts.push(MaterialText {
        id: MaterialId::new("words"),
        ..MaterialText::default()
    });
    draft.materials.videos.push(MaterialVideo::new("film"));
    draft.materials.audios.push(MaterialAudio {
        id: MaterialId::new("song"),
        ..MaterialAudio::default()
    });

    for (row, media) in ["words", "film", "film", "song"].into_iter().enumerate() {
        for index in 0..CLIPS / ROWS {
            // Every row has gaps, and no two rows line up.
            let start =
                i64::try_from(index).unwrap() * 2 * LENGTH + i64::try_from(row).unwrap() * 210_000;
            let name = format!("{row}-{index}");
            let mut clip = Segment::new(name.as_str(), media, TimeRange::new(start, LENGTH));
            for extra in 0..refs {
                let id = MaterialId::new(format!("{name}-{extra}"));
                clip.extra_material_refs.push(id.clone());
                if extra == 0 {
                    draft.materials.speeds.push(MaterialSpeed {
                        id,
                        ..MaterialSpeed::default()
                    });
                    continue;
                }
                let raw = RawMaterial {
                    id,
                    kind: "extra".to_owned(),
                    fields: Default::default(),
                };
                if extra == 1 {
                    draft.materials.sound_channel_mappings.push(raw);
                } else {
                    draft.materials.vocal_separations.push(raw);
                }
            }
            draft.tracks[row].segments.push(clip);
        }
    }
    draft.duration = Micros(i64::try_from(CLIPS / ROWS).unwrap() * 2 * LENGTH);
    draft
}

/// `draft` with an effect of its own on every text, overlay and main clip:
/// a row of them for each, as the clips of one row can overlap another's.
/// Working out the rows looks up the clip each effect rides on.
fn with_effects(mut draft: Draft) -> Draft {
    let rows: Vec<Track> = draft
        .tracks
        .iter()
        .filter(|row| row.kind != TrackType::Audio)
        .map(|row| {
            let mut effects = Track::main(format!("effects-{}", row.id.as_str()).as_str());
            effects.kind = TrackType::Effect;
            for clip in &row.segments {
                let name = format!("effect-{}", clip.id.as_str());
                let mut effect = Segment::new(name.as_str(), "look", clip.target.clone());
                effect.bind_to(Some(&clip.id));
                effects.segments.push(effect);
            }
            effects
        })
        .collect();
    draft.tracks.splice(0..0, rows);
    draft
}

/// An overlay clip in the middle of the project.
fn held() -> SegmentId {
    SegmentId::new("1-125")
}

/// Where the finger is on its `step`th move.
fn finger(step: usize) -> Micros {
    Micros(200_000_000 + i64::try_from(step).unwrap() * 37_111)
}

fn gesture(step: usize, row: u32) -> MoveGesture {
    MoveGesture {
        segment_id: held(),
        pointer: Pointer {
            x: finger(step).0 as f64,
            y: f64::from(row) + 0.5,
        },
        scale: TimelineScale {
            lane_height: 1.0,
            pixel_size: 1.0,
            empty_lanes: false,
        },
        playhead: Micros(9_000_000),
        snap_threshold: SNAP,
    }
}

/// One finger move of a held clip: where it snaps, and where it would land.
fn move_and_land(snap: &DragSnap, step: usize, spot: Spot) {
    let playhead = Micros(9_000_000);
    black_box(snap.at(finger(step), playhead));
    let drag = Drag {
        row: 1,
        time: finger(step),
        snap: SNAP,
        playhead,
    };
    black_box(snap.landing(drag, spot).unwrap());
}

/// A strip on `draft` with the overlays open and a clip held by `grab`, its
/// snapping come. An overlay is moved; a main clip is trimmed, as everything
/// behind it is pushed, or reordered, which snaps to nothing.
fn holding(draft: &Draft, grab: Grab) -> StripTouch {
    let id = SegmentId::new(if grab == Grab::Move { "1-125" } else { "2-125" });
    let mut strip = StripTouch::new();
    strip.set_view(390.0, 300.0, PIXEL_SIZE);
    strip.set_lanes(phone_lanes(draft), Some(RowGroup::Overlays));
    let begun = strip.begin(&id, grab, Micros(9_000_000)).unwrap();
    if grab == Grab::Reorder {
        return strip;
    }
    let snap = DragSnap::new(draft, &id, grab.edge(), begun.snap).unwrap();
    let given = strip.give_snap(begun.look.drag, Arc::new(snap), Micros(9_000_000));
    assert!(given.is_some());
    strip
}

/// All a phone asks for on one finger move: the snap, the landing and its
/// line, and the look. `dy` is the row under the finger.
fn drag(strip: &mut StripTouch, step: usize, dy: f64) {
    let dx = step as f64 * 2.3 - 200.0;
    black_box(strip.drag(dx, dy, 200.0, Micros(9_000_000)).unwrap());
}

/// `draft` with every overlay clip on one of `rows` rows, so they are drawn
/// on one line.
fn with_overlays_on(mut draft: Draft, rows: usize) -> Draft {
    let overlay = draft.tracks.remove(1);
    let mut lanes: Vec<Track> = (0..rows)
        .map(|row| Track {
            id: format!("overlay-{row}").into(),
            segments: Vec::new(),
            ..overlay.clone()
        })
        .collect();
    for (index, clip) in overlay.segments.into_iter().enumerate() {
        lanes[index % rows].segments.push(clip);
    }
    draft.tracks.splice(1..1, lanes);
    draft
}

/// The median and the fastest of `rounds` calls.
fn timed(rounds: usize, mut call: impl FnMut(usize)) -> (Duration, Duration) {
    let mut times: Vec<Duration> = (0..rounds)
        .map(|step| {
            let began = Instant::now();
            call(step);
            began.elapsed()
        })
        .collect();
    times.sort_unstable();
    (times[rounds / 2], times[0])
}

fn line(refs: &str, what: &str, (median, fastest): (Duration, Duration)) {
    println!(
        "STRIPTOUCH refs={refs:<10} {what:<28} median {:>9.1} us  fastest {:>9.1} us",
        median.as_secs_f64() * 1e6,
        fastest.as_secs_f64() * 1e6
    );
}

/// Looking up every clip's materials on each move took over 40 ms in a
/// release build and far longer in a debug one. The fastest of several moves
/// is what counts, so a busy machine does not fail this.
#[test]
fn a_finger_move_does_not_search_the_whole_project_again() {
    let draft = with_effects(large(3));
    for edge in [None, Some(true), Some(false)] {
        let snap = DragSnap::new(&draft, &held(), edge, SNAP).unwrap();
        for spot in [Spot::On, Spot::Between] {
            let (_, fastest) = timed(9, |step| move_and_land(&snap, step, spot));
            assert!(
                fastest < Duration::from_millis(10),
                "{edge:?} {spot:?}: {fastest:?}"
            );
        }
    }
}

/// The same for the whole call, on the main thread inside a frame.
#[test]
fn a_whole_drag_call_does_not_search_the_project_again() {
    let draft = with_effects(large(3));
    for grab in [Grab::Move, Grab::TrimStart, Grab::TrimEnd, Grab::Reorder] {
        let mut strip = holding(&draft, grab);
        for (dy, what) in DOWN {
            let (_, fastest) = timed(9, |step| drag(&mut strip, step, dy));
            assert!(
                fastest < Duration::from_millis(10),
                "{grab:?} {what}: {fastest:?}"
            );
        }
    }
}

/// A held clip's rows are worked out once, not on every finger move: that
/// made a move over a hundred times slower with a look on every clip. Two
/// times taken one after the other on the same machine, so a busy one does
/// not fail this.
#[test]
fn effects_on_the_clips_do_not_slow_a_finger_move() {
    let plain = large(0);
    let effects = with_effects(large(0));
    for (dy, what) in DOWN {
        let fastest = |draft| {
            let mut strip = holding(draft, Grab::Move);
            timed(101, |step| drag(&mut strip, step, dy)).1
        };
        let (without, with) = (fastest(&plain), fastest(&effects));
        assert!(with < without * 10, "{what}: {without:?}, then {with:?}");
    }
}

/// The strip answers on the main thread, so its rows and its drops have to
/// fit well inside a frame. Loose, for a debug build on a busy machine.
#[test]
fn the_rows_and_drops_of_a_large_project_are_quick() {
    let lanes = phone_lanes(&with_overlays_on(large(0), 20));
    let mut strip = StripTouch::new();
    let (_, rows) = timed(9, |_| {
        black_box(strip.set_lanes(lanes.clone(), None));
    });
    assert!(rows < Duration::from_millis(100), "{rows:?}");
    let (_, drop) = timed(9, |step| {
        black_box(strip.drop_spot(&held(), 1, step as f64));
    });
    assert!(drop < Duration::from_millis(10), "{drop:?}");
}

#[test]
#[ignore = "prints times; run it in release"]
fn the_time_the_rows_take_on_a_large_project() {
    for (what, draft) in [
        ("4 rows", large(1)),
        ("23 rows", with_overlays_on(large(1), 20)),
    ] {
        let lanes = phone_lanes(&draft);
        let mut strip = StripTouch::new();
        line(
            what,
            "copying the lanes",
            timed(201, |_| {
                black_box(lanes.clone());
            }),
        );
        line(
            what,
            "set_lanes and the copy",
            timed(201, |_| {
                black_box(strip.set_lanes(lanes.clone(), None));
            }),
        );
        line(
            what,
            "set_focus",
            timed(201, |step| {
                let focus = (step % 2 == 0).then_some(RowGroup::Overlays);
                black_box(strip.set_focus(focus));
            }),
        );
        strip.set_focus(Some(RowGroup::Overlays));
        line(
            what,
            "drop_spot",
            timed(201, |step| {
                black_box(strip.drop_spot(&held(), 1, step as f64));
            }),
        );
        line(
            what,
            "gap_y",
            timed(201, |step| {
                black_box(strip.gap_y(&held(), step % 4));
            }),
        );
        line(
            what,
            "scroll_to",
            timed(201, |step| {
                black_box(strip.scroll_to(-(step as f64)));
            }),
        );
    }
}

#[test]
#[ignore = "prints times; run it in release"]
fn the_time_a_finger_move_takes_on_a_large_project() {
    let playhead = Micros(9_000_000);
    for (refs, draft) in [
        ("0", large(0)),
        ("1", large(1)),
        ("3", large(3)),
        ("3, effects", with_effects(large(3))),
    ] {
        let id = held();
        line(
            refs,
            "DragSnap::new",
            timed(31, |_| {
                black_box(DragSnap::new(&draft, &id, None, SNAP).unwrap());
            }),
        );
        for (edge, what) in [
            (None, "DragSnap::at, a move"),
            (Some(true), "DragSnap::at, a start trim"),
            (Some(false), "DragSnap::at, an end trim"),
        ] {
            let snap = DragSnap::new(&draft, &id, edge, SNAP).unwrap();
            line(
                refs,
                what,
                timed(201, |step| {
                    black_box::<SnapLook>(snap.at(finger(step), playhead));
                }),
            );
        }
        for (dy, what) in DOWN {
            let mut strip = holding(&draft, Grab::Move);
            let what = format!("drag, a move {what}");
            line(refs, &what, timed(201, |step| drag(&mut strip, step, dy)));
        }
        for (grab, what) in [
            (Grab::TrimStart, "drag, a start trim"),
            (Grab::TrimEnd, "drag, an end trim"),
            (Grab::Reorder, "drag, a reorder"),
        ] {
            let mut strip = holding(&draft, grab);
            line(refs, what, timed(201, |step| drag(&mut strip, step, 0.0)));
        }
        let snap = DragSnap::new(&draft, &id, None, SNAP).unwrap();
        for (spot, what) in [
            (Spot::On, "snap and landing, on a row"),
            (Spot::Between, "snap and landing, in a gap"),
        ] {
            line(
                refs,
                what,
                timed(201, |step| move_and_land(&snap, step, spot)),
            );
        }
        line(
            refs,
            "planner alone, on a row",
            timed(201, |step| {
                black_box(plan_move(&draft, &gesture(step, 1), &[]).unwrap());
            }),
        );
        line(
            refs,
            "planner alone, in a gap",
            timed(201, |step| {
                black_box(plan_move_between(&draft, &gesture(step, 1), 1, &[]).unwrap());
            }),
        );
    }
}
