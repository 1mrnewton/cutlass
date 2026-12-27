//! Moving the cut between two touching clips.

use cutlass_model::{FreezeInfo, KindSwitches, LinkageSettings, time_mark_items};

use super::*;
use crate::edit::RollError;

fn roll(left: &str, right: &str, at: i64) -> Request {
    Request::RollCut {
        left_id: left.into(),
        right_id: right.into(),
        at: Micros(at),
    }
}

/// Clips `a` (0 to 4 s, from 10 s of its media), `b` (4 to 8 s, from 20 s)
/// and `c` (8 to 10 s) on the main row, with a title-like overlay `over`
/// and a song across the cut.
fn three(magnet: bool, speed: f64, reverse: bool) -> Bench {
    let mut draft = footage(magnet);
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let make = |id: &str, media: &str, start: i64, length: i64, from: i64| {
        let mut segment = clip(id, start, length);
        segment.material_id = media.into();
        segment.speed = speed;
        segment.reverse = reverse;
        let source = (length as f64 * speed).round() as i64;
        segment.source_range = Some(TimeRange::new(from, source));
        segment
    };
    draft.tracks[1].segments = vec![
        make("a", "m-one", 0, 4 * S, 10 * S),
        make("b", "m-two", 4 * S, 4 * S, 20 * S),
        make("c", "m-shot", 8 * S, 2 * S, 5 * S),
    ];
    draft.duration = Micros(12 * S);
    Bench::new(draft)
}

/// The footage moment `segment` plays at the timeline time `at`, worked out
/// from what is stored and not by the code under test.
#[allow(clippy::cast_precision_loss)]
fn moment(draft: &Draft, segment: &Segment, at: i64) -> f64 {
    let source = segment.source_range.as_ref().unwrap();
    let into = (at - segment.target.start.0) as f64;
    let played = match curve_points(draft, segment) {
        Some((_, points)) => {
            let share = into / segment.target.duration.0 as f64;
            cutlass_model::curve_source_share(&points, share).unwrap() * source.duration.0 as f64
        }
        None => into * segment.speed,
    };
    if segment.plays_backward(&draft.materials) {
        end(source) as f64 - played
    } else {
        source.start.0 as f64 + played
    }
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 2.0, "{a} is not {b}");
}

/// What each clip but `a` and `b` is and where, to see that none moved.
fn others(bench: &Bench) -> Vec<Segment> {
    let rows = bench.draft().tracks.iter().flat_map(|row| &row.segments);
    rows.filter(|clip| !["a", "b"].contains(&clip.id.as_str()))
        .cloned()
        .collect()
}

#[test]
fn a_rolled_cut_keeps_every_moment_at_its_time_and_moves_nothing_else() {
    for magnet in [true, false] {
        for (speed, reverse) in [
            (1.0, false),
            (2.0, false),
            (1.0, true),
            (2.0, true),
            (0.3, false),
        ] {
            let given = three(magnet, speed, reverse);
            for at in [10, 2_333_333, 3_999_999, 4_000_001, 6 * S + 77, 8 * S - 10] {
                let mut bench = Bench::new(given.draft().clone());
                bench.apply(roll("a", "b", at));
                let (a, b) = (bench.segment("a"), bench.segment("b"));
                assert_eq!(a.target, TimeRange::new(0, at));
                assert_eq!(b.target, TimeRange::new(at, 8 * S - at));
                assert_eq!(others(&bench), others(&given));
                assert_eq!(bench.draft().duration, given.draft().duration);
                for time in [0, at / 2, at, (at + 8 * S) / 2, 8 * S] {
                    let was = |id: &str| moment(given.draft(), given.segment(id), time);
                    // A clip that grew plays on as fast as it did.
                    if time <= at {
                        near(moment(bench.draft(), a, time), was("a"));
                    }
                    if time >= at {
                        near(moment(bench.draft(), b, time), was("b"));
                    }
                }
            }
        }
    }
}

#[test]
fn a_cut_rolled_out_and_back_is_the_cut_it_was() {
    for (speed, reverse) in [(1.0, false), (2.0, false), (1.5, true)] {
        let mut bench = three(true, speed, reverse);
        let before = bench.draft().clone();
        for at in [1_234_567, 7_654_321, 4 * S] {
            bench.apply(roll("a", "b", at));
        }
        assert_eq!(bench.draft(), &before);
        // Where it is already, it is left alone.
        bench.apply(roll("a", "b", 4 * S));
        assert_eq!(bench.draft(), &before);
    }
}

#[test]
fn a_cut_stays_inside_its_two_clips() {
    let mut bench = three(true, 1.0, false);
    for at in [-1, 0, 8 * S, 9 * S, i64::MIN, i64::MAX] {
        let why = RollError::Time {
            at: Micros(at),
            from: Micros(0),
            to: Micros(8 * S),
        };
        bench.refuse(roll("a", "b", at), &why.into());
    }
}

#[test]
fn only_two_clips_that_meet_on_one_row_have_a_cut_to_roll() {
    let mut bench = three(false, 1.0, false);
    let apart = |left: &str, right: &str| {
        EditError::from(RollError::Apart {
            left: left.into(),
            right: right.into(),
        })
    };
    for (left, right) in [("a", "c"), ("b", "a"), ("a", "a"), ("three", "b")] {
        bench.refuse(roll(left, right, 3 * S), &apart(left, right));
    }
    bench.refuse(roll("a", "none", 3 * S), &EditError::MissingSegment);
    bench.refuse(roll("none", "b", 3 * S), &EditError::MissingSegment);
    // A gap of a microsecond is a gap.
    let mut draft = bench.draft().clone();
    draft.tracks[1].segments[0].target.duration = Micros(4 * S - 1);
    let mut bench = Bench::new(draft);
    bench.refuse(roll("a", "b", 3 * S), &apart("a", "b"));
    bench.given(lock("main"));
    bench.refuse(roll("b", "c", 7 * S), &EditError::LockedTrack);
}

#[test]
fn a_clip_does_not_roll_past_its_media() {
    // (reversed, the source of each clip, how far the cut can go each way)
    for (reverse, a, b) in [
        (false, 60 * S - 5 * S, S),
        // Backward, `a` ends on its first frame and `b` starts on its last.
        (true, S, 60 * S - 5 * S),
    ] {
        let mut draft = three(true, 1.0, reverse).draft().clone();
        draft.tracks[1].segments[0].source_range = Some(TimeRange::new(a, 4 * S));
        draft.tracks[1].segments[1].source_range = Some(TimeRange::new(b, 4 * S));
        let mut bench = Bench::new(draft);
        bench.refuse(roll("a", "b", 3 * S - 1), &EditError::SourceBounds);
        bench.refuse(roll("a", "b", 5 * S + 1), &EditError::SourceBounds);
        bench.apply(roll("a", "b", 3 * S));
        bench.apply(roll("a", "b", 5 * S));
    }
}

#[test]
fn a_compound_clip_does_not_roll_past_its_inside() {
    for reverse in [false, true] {
        let mut draft = filmed().draft().clone();
        let mut first = draft.tracks[main_row(&draft)].segments[0].clone();
        let mut second = first.clone();
        second.id = "next".into();
        // The inside is 12 s, and each clip plays 4 s of it, a second from
        // its end at the cut and a second from its start.
        let (late, early) = (TimeRange::new(7 * S, 4 * S), TimeRange::new(S, 4 * S));
        first.source_range = Some(if reverse { early.clone() } else { late.clone() });
        second.source_range = Some(if reverse { late } else { early });
        first.target = TimeRange::new(0, 4 * S);
        second.target = TimeRange::new(4 * S, 4 * S);
        first.reverse = reverse;
        second.reverse = reverse;
        let main = main_row(&draft);
        draft.tracks[main].segments = vec![first, second];
        let mut bench = Bench::new(draft);
        bench.refuse(roll("cam", "next", 5 * S + 1), &EditError::SourceBounds);
        bench.refuse(roll("cam", "next", 3 * S - 1), &EditError::SourceBounds);
        bench.apply(roll("cam", "next", 5 * S));
        bench.apply(roll("cam", "next", 3 * S));
    }
}

#[test]
fn a_compound_clip_with_no_range_of_its_own_stays_in_step() {
    let mut draft = filmed().draft().clone();
    let main = main_row(&draft);
    let mut second = draft.tracks[main].segments[0].clone();
    second.id = "next".into();
    second.target = TimeRange::new(12 * S, 4 * S);
    second.source_range = None;
    draft.tracks[main].segments.truncate(1);
    draft.tracks[main].segments.push(second);
    let mut bench = Bench::new(draft);
    bench.apply(roll("cam", "next", 12 * S)); // nothing to do
    bench.refuse(roll("cam", "next", 11 * S), &EditError::SourceBounds);
    let mut draft = bench.draft().clone();
    draft.tracks[main].segments[0].source_range = Some(TimeRange::new(0, 6 * S));
    draft.tracks[main].segments[0].target.duration = Micros(6 * S);
    draft.tracks[main].segments[1].target.start = Micros(6 * S);
    let mut bench = Bench::new(draft);
    bench.apply(roll("cam", "next", 7 * S));
    let next = bench.segment("next").source_range.clone();
    assert_eq!(next, Some(TimeRange::new(S, 3 * S)));
}

/// The inside moment played at each half second of the main row.
fn heard_at(bench: &Bench) -> Vec<f64> {
    let row = &bench.draft().tracks[main_row(bench.draft())];
    let cuts = || row.segments.iter().filter(|cut| cut.angle.is_some());
    let last = cuts().map(|cut| end(&cut.target)).max().unwrap();
    (0..last)
        .step_by(250_000)
        .map(|at| {
            let cut = cuts()
                .find(|cut| cut.target.start.0 <= at && at < end(&cut.target))
                .unwrap();
            moment(bench.draft(), cut, at)
        })
        .collect()
}

#[test]
fn an_angle_cut_rolls_with_the_sound_in_step_at_any_speed() {
    let curve = [(0.0, 0.5), (0.4, 3.0), (1.0, 1.0)]
        .map(|(x, y)| SpeedPoint::new(x, y))
        .to_vec();
    for reverse in [false, true] {
        for speed in [Some(1.0), Some(2.0), Some(0.75), None] {
            let mut bench = filmed();
            bench.given(match speed {
                Some(speed) => Request::SetConstantSpeed {
                    segment_id: "cam".into(),
                    speed,
                },
                None => Request::SetCurveSpeed {
                    segment_id: "cam".into(),
                    speed_id: "curve".into(),
                    points: curve.clone(),
                    ease: false,
                },
            });
            if reverse {
                bench.given(Request::SetReverse {
                    segment_id: "cam".into(),
                    reverse: true,
                    path: String::new(),
                });
            }
            bench.given(cut_list(
                "cam",
                vec![cut(2 * S, "b"), cut(4 * S, "a")],
                false,
            ));
            // One cut cropped alone plays a copy of the material.
            bench.given(Request::SetCrop {
                segment_id: "cam-cut-1".into(),
                crop: cutlass_model::Crop {
                    upper_right_x: 0.5,
                    lower_right_x: 0.5,
                    lower_left_y: 0.5,
                    lower_right_y: 0.5,
                    ..cutlass_model::Crop::default()
                },
            });
            let before = heard_at(&bench);
            for (left, right, at) in [
                ("cam", "cam-cut-1", 700_001),
                ("cam-cut-1", "cam-cut-2", 5 * S),
                ("cam", "cam-cut-1", 3_333_333),
            ] {
                bench.apply(roll(left, right, at));
                assert_eq!(bench.segment(right).target.start, Micros(at));
                for (now, was) in heard_at(&bench).into_iter().zip(&before) {
                    assert!((now - was).abs() <= 6.0, "{now} was {was}, {speed:?}");
                }
            }
        }
    }
}

#[test]
fn a_curve_that_grows_holds_its_speed_and_keeps_what_it_played() {
    for reverse in [false, true] {
        let mut bench = three(true, 1.0, reverse);
        for (id, points) in [
            ("a", [(0.0, 1.0), (1.0, 2.0)]),
            ("b", [(0.0, 4.0), (1.0, 1.0)]),
        ] {
            bench.given(Request::SetCurveSpeed {
                segment_id: id.into(),
                speed_id: format!("curve-{id}").as_str().into(),
                points: points.map(|(x, y)| SpeedPoint::new(x, y)).to_vec(),
                ease: false,
            });
        }
        let given = Bench::new(bench.draft().clone());
        let cut = given.segment("b").target.start.0;
        let last = end(&given.segment("b").target);
        for at in [cut - S, cut + S / 2] {
            let mut bench = Bench::new(given.draft().clone());
            bench.apply(roll("a", "b", at));
            assert_eq!(end(&bench.segment("b").target), last);
            for time in (0..=last).step_by(100_000) {
                let id = if time < at { "a" } else { "b" };
                let now = moment(bench.draft(), bench.segment(id), time);
                let was = given.segment(id);
                #[allow(clippy::cast_precision_loss)]
                let want = if time < was.target.start.0 {
                    // `b` starts at 4 times the speed, and `a` ends at 2.
                    let more = (cut - time) as f64 * 4.0;
                    moment(given.draft(), was, cut) + if reverse { more } else { -more }
                } else if time > end(&was.target) {
                    let more = (time - cut) as f64 * 2.0;
                    moment(given.draft(), was, cut) + if reverse { -more } else { more }
                } else {
                    moment(given.draft(), was, time)
                };
                assert!(
                    (now - want).abs() <= 6.0,
                    "{id} at {time}: {now}, not {want}"
                );
            }
        }
    }
}

#[test]
fn sounds_photos_and_titles_roll_too() {
    // Two pieces of the recorder on the sound row.
    let mut bench = Bench::new(footage(true));
    bench.given(Request::Split {
        segment_id: "tape".into(),
        at: Micros(5 * S),
        right_id: "tape-2".into(),
    });
    bench.apply(roll("tape", "tape-2", 7 * S));
    assert_eq!(
        bench.row("sound"),
        [span("tape", 0.0, 7.0), span("tape-2", 7.0, 12.0)]
    );
    let next = bench.segment("tape-2").source_range.clone();
    assert_eq!(next, Some(TimeRange::new(7 * S, 5 * S)));
    // A photo has one frame, however long it is shown.
    let mut draft = three(true, 1.0, false).draft().clone();
    let photo = draft
        .materials
        .videos
        .iter_mut()
        .find(|v| v.id.as_str() == "m-two");
    let photo = photo.unwrap();
    photo.kind = "photo".to_owned();
    photo.duration = Micros(S);
    draft.tracks[1].segments[1].source_range = Some(TimeRange::new(0, 4 * S));
    let mut bench = Bench::new(draft);
    bench.apply(roll("a", "b", S));
    let photo = bench.segment("b");
    assert_eq!(photo.target, TimeRange::new(S, 7 * S));
    assert_eq!(photo.source_range, Some(TimeRange::new(0, 7 * S)));
}

/// [`three`] with the sound of `a` and `b` taken off them onto a row.
fn with_sounds(speed: f64, reverse: bool) -> Bench {
    let mut bench = three(true, speed, reverse);
    for id in ["a", "b"] {
        bench.given(Request::ExtractAudio {
            source_id: id.into(),
            track_id: "voices".into(),
            segment_id: format!("{id}-sound").as_str().into(),
            material_id: format!("{id}-voice").as_str().into(),
        });
    }
    bench
}

#[test]
fn linked_sound_cut_at_the_same_place_rolls_in_step() {
    for (speed, reverse) in [(1.0, false), (2.0, false), (1.0, true)] {
        for at in [S, 6 * S] {
            let mut bench = with_sounds(speed, reverse);
            bench.apply(roll("a", "b", at));
            for id in ["a", "b"] {
                let (picture, sound) = (bench.segment(id), bench.segment(&format!("{id}-sound")));
                assert_eq!(picture.target, sound.target);
                assert_eq!(picture.source_range, sound.source_range);
            }
        }
    }
    // With linkage off the sound stays as it was cut.
    let mut bench = with_sounds(1.0, false);
    bench.session.set_linkage(LinkageSettings {
        enabled: false,
        ..LinkageSettings::default()
    });
    bench.apply(roll("a", "b", S));
    assert_eq!(bench.segment("a-sound").target, TimeRange::new(0, 4 * S));
    let mut bench = with_sounds(1.0, false);
    bench.session.set_linkage(LinkageSettings {
        follow: KindSwitches {
            audio: false,
            ..KindSwitches::ALL
        },
        ..LinkageSettings::default()
    });
    bench.apply(roll("a", "b", S));
    assert_eq!(
        bench.segment("b-sound").target,
        TimeRange::new(4 * S, 4 * S)
    );
}

#[test]
fn linked_sound_that_cannot_follow_refuses_the_roll() {
    let mut bench = with_sounds(1.0, false);
    bench.given(lock("voices"));
    bench.refuse(roll("a", "b", 3 * S), &EditError::LockedTrack);
    // The sound of `a` was cut to its last half second.
    let mut bench = with_sounds(1.0, false);
    let change = |bench: &Bench, id: &str, from: i64, length: i64, source: i64| {
        let mut draft = bench.draft().clone();
        let (track, index) = locate(&draft, &id.into()).unwrap();
        let sound = &mut draft.tracks[track].segments[index];
        sound.target = TimeRange::new(from, length);
        sound.source_range = Some(TimeRange::new(source, length));
        Bench::new(draft)
    };
    bench = change(&bench, "a-sound", 3 * S + S / 2, S / 2, 13 * S + S / 2);
    let why = RollError::Sound {
        clip: "a-sound".into(),
    };
    bench.refuse(roll("a", "b", 3 * S), &why.clone().into());
    bench.apply(roll("a", "b", 3 * S + S / 2 + 1));
    let mut bench = change(&with_sounds(1.0, false), "b-sound", 4 * S, S, 20 * S);
    let why = RollError::Sound {
        clip: "b-sound".into(),
    };
    bench.refuse(roll("a", "b", 5 * S), &why.into());
    // Its media ends before the picture's does.
    let mut bench = change(&with_sounds(1.0, false), "a-sound", 0, 4 * S, 55 * S);
    bench.refuse(roll("a", "b", 5 * S + 1), &EditError::SourceBounds);
    // Another sound is in the way.
    let mut draft = with_sounds(1.0, false).draft().clone();
    let (track, index) = locate(&draft, &"b-sound".into()).unwrap();
    draft.tracks[track].segments[index].target = TimeRange::new(4 * S + 1, 4 * S - 1);
    draft.tracks[track].segments[index].id = "in-the-way".into();
    draft.relationships.clear();
    let mut bench = Bench::new(draft);
    bench.given(Request::Link {
        owner: "a".into(),
        dependent: "a-sound".into(),
    });
    let why = EditError::Overlap {
        clip: "in-the-way".into(),
        by: Micros(S - 1),
    };
    bench.refuse(roll("a", "b", 5 * S), &why);
}

#[test]
fn linked_clips_cut_elsewhere_stay_and_keep_a_clip_over_them() {
    let mut draft = three(true, 1.0, false).draft().clone();
    // `three` plays 1 to 3 s and `tape` 0 to 12 s, both over `a`.
    draft.tracks[0].segments[0].target = TimeRange::new(3 * S, S);
    let mut bench = Bench::new(draft);
    for dependent in ["three", "tape"] {
        bench.given(Request::Link {
            owner: "a".into(),
            dependent: dependent.into(),
        });
    }
    let owner = |bench: &Bench, id: &str| -> String {
        let pairs = bench.draft().relationships.iter().flat_map(|r| &r.id_to_id);
        let mut owners = pairs.filter(|pair| pair.dependent.as_str() == id);
        let owner = owners.next().unwrap().owner.to_string();
        assert!(owners.next().is_none());
        owner
    };
    let was = (
        bench.segment("three").clone(),
        bench.segment("tape").clone(),
    );
    bench.apply(roll("a", "b", 3 * S + 1));
    assert_eq!(owner(&bench, "three"), "a");
    bench.apply(roll("a", "b", 2 * S));
    assert_eq!(owner(&bench, "three"), "b");
    assert_eq!(owner(&bench, "tape"), "a");
    assert_eq!(bench.segment("three"), &was.0);
    assert_eq!(bench.segment("tape"), &was.1);
}

fn blend(id: &str, on: &str, length: i64, overlap: bool) -> Request {
    Request::SetTransition {
        segment_id: on.into(),
        transition: Box::new(MaterialTransition {
            id: id.into(),
            duration: Micros(length),
            is_overlap: overlap,
            ..MaterialTransition::default()
        }),
    }
}

#[test]
fn a_transition_stays_while_the_shorter_clip_has_room_for_it() {
    let mut bench = three(true, 1.0, false);
    // A second each side of both cuts.
    bench.given(blend("first", "a", 2 * S, true));
    bench.given(blend("second", "b", 2 * S, true));
    let refs = |bench: &Bench| ["a", "b"].map(|id| bench.segment(id).extra_material_refs.clone());
    let was = refs(&bench);
    let why = |clip: &str, at: i64, limit: i64| {
        EditError::from(RollError::Transition {
            clip: clip.into(),
            at: Micros(at),
            limit: Micros(limit),
        })
    };
    // `a` has one blend to keep, and `b` one at each end.
    bench.refuse(roll("a", "b", S - 1), &why("a", S - 1, S));
    bench.refuse(roll("a", "b", 6 * S + 1), &why("b", 6 * S + 1, 6 * S));
    bench.apply(roll("a", "b", S));
    bench.apply(roll("a", "b", 6 * S));
    assert_eq!(refs(&bench), was);
    assert_eq!(bench.draft().materials.transitions.len(), 2);
    // And the clip after it: `b` can not end before both have played.
    let why = why("b", 7 * S + S / 2, 8 * S);
    bench.refuse(roll("b", "c", 7 * S + S / 2), &why);
}

#[test]
fn markers_and_keys_stay_on_their_moments() {
    let mut bench = three(true, 1.0, false);
    for (id, at) in [("a", S), ("b", 4 * S + S / 2), ("b", 6 * S)] {
        bench.given(Request::AddTimeMark {
            segment_id: Some(id.into()),
            at: Micros(at),
            color: "#E8B931".to_owned(),
            material_id: format!("mark-{id}").as_str().into(),
        });
    }
    bench.given(Request::KeyValues {
        segment_id: "b".into(),
        offset: Micros(2 * S),
        values: vec![(VOLUME_KEY.to_owned(), 0.5)],
    });
    let marks = |bench: &Bench, id: &str| -> Vec<i64> {
        let clip = bench.segment(id);
        cutlass_model::segment_time_mark(&bench.draft().materials, clip)
            .map(time_mark_items)
            .unwrap_or_default()
            .iter()
            .map(|item| clip.target.start.0 + item.start.0)
            .collect()
    };
    let key = |bench: &Bench| {
        let clip = bench.segment("b");
        clip.target.start.0 + clip.common_keyframes[0].keyframe_list[0].time_offset.0
    };
    bench.apply(roll("a", "b", 3 * S));
    assert_eq!(marks(&bench, "a"), [S]);
    assert_eq!(marks(&bench, "b"), [4 * S + S / 2, 6 * S]);
    assert_eq!(key(&bench), 6 * S);
    bench.apply(roll("a", "b", 5 * S));
    assert_eq!(marks(&bench, "b"), [6 * S]);
    assert_eq!(key(&bench), 6 * S);
    bench.apply(roll("a", "b", 7 * S));
    assert_eq!(marks(&bench, "b"), [0_i64; 0]);
}

#[test]
fn a_held_frame_stays_in_its_clip() {
    let mut bench = three(true, 1.0, false);
    bench.given(Request::SetFreeze {
        segment_id: "b".into(),
        freeze: Some(FreezeInfo {
            timestamp: Micros(21 * S),
            ..FreezeInfo::default()
        }),
    });
    bench.apply(roll("a", "b", 5 * S));
    let why = EditError::FreezeRange {
        clip: "b".into(),
        at: Micros(21 * S),
        from: Micros(21 * S + 1),
        to: Micros(24 * S),
    };
    bench.refuse(roll("a", "b", 5 * S + 1), &why);
}
