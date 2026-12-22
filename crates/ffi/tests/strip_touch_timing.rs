//! What a phone pays for each finger move of a drag on a large project.
//!
//! The printed times are for a release build:
//! `cargo test --release -p cutlass-ffi --test strip_touch_timing -- --ignored --nocapture`

use std::hint::black_box;
use std::time::{Duration, Instant};

use cutlass_editor::{MoveGesture, Pointer, TimelineScale, plan_move, plan_move_between};
use cutlass_ffi::{DragSnap, SnapLook};
use cutlass_model::{
    Draft, MaterialAudio, MaterialId, MaterialSpeed, MaterialText, MaterialVideo, Micros,
    RawMaterial, Segment, SegmentId, TimeRange, Track, TrackFlag, TrackType,
};

const CLIPS: usize = 1_000;
const ROWS: usize = 4;
const LENGTH: i64 = 1_000_000;
const SNAP: Micros = Micros(100_000);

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

fn line(refs: usize, what: &str, (median, fastest): (Duration, Duration)) {
    println!(
        "STRIPTOUCH refs={refs} {what:<28} median {:>9.1} us  fastest {:>9.1} us",
        median.as_secs_f64() * 1e6,
        fastest.as_secs_f64() * 1e6
    );
}

#[test]
#[ignore = "prints times; run it in release"]
fn the_time_a_finger_move_takes_on_a_large_project() {
    let playhead = Micros(9_000_000);
    for refs in [0, 1, 3] {
        let draft = large(refs);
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
