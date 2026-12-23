//! Taking a cut multi-camera clip apart into plain clips.

use cutlass_model::{
    CommonKeyframe, CommonKeyframeGroup, Crop, CurveSpeed, MaterialAudioFade, MaterialSpeed,
    MaterialVideoEffect, Matte, MatteMode, Normalize, SpeedMode, SpeedPoint, time_mark_items,
};

use super::*;
use crate::edit::FlattenError;

fn flat(id: &str, sound: &str) -> Request {
    Request::FlattenMulticam {
        segment_id: id.into(),
        sound_track_id: sound.into(),
        prefix: "flat".to_owned(),
    }
}

/// Six seconds of the clip of [`all`] from 4 s inside, where every camera
/// was rolling, played at `speed` and cut to camera two and then three. The
/// other shot comes after.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn covered(speed: f64) -> Draft {
    let mut bench = filmed();
    bench.given(sound(Some("t"), false));
    let mut draft = bench.draft().clone();
    let main = main_row(&draft);
    let length = (6.0 * S as f64 / speed).round() as i64;
    let row = &mut draft.tracks[main].segments;
    row[0].target = TimeRange::new(0, length);
    row[0].source_range = Some(TimeRange::new(4 * S, 6 * S));
    row[0].speed = speed;
    row[1].target.start = Micros(length);
    draft.duration = Micros(length + 2 * S);
    let mut bench = Bench::new(draft);
    let third = length / 3;
    let mut cuts = vec![cut(0, "a"), cut(third, "b"), cut(2 * third, "c")];
    cuts[1].segment_id = "cut-b".into();
    cuts[2].segment_id = "cut-c".into();
    bench.given(cut_list("cam", cuts, false));
    bench.draft().clone()
}

fn edited(speed: f64, edit: impl FnOnce(&mut Draft)) -> Bench {
    let mut draft = covered(speed);
    edit(&mut draft);
    Bench::new(draft)
}

fn on_main<'a>(draft: &'a mut Draft, id: &str) -> &'a mut Segment {
    let main = main_row(draft);
    let mut row = draft.tracks[main].segments.iter_mut();
    row.find(|clip| clip.id.as_str() == id).unwrap()
}

fn inner_of(draft: &mut Draft) -> &mut Draft {
    draft.materials.drafts[0].draft.as_deref_mut().unwrap()
}

fn camera<'a>(draft: &'a mut Draft, id: &str) -> &'a mut Segment {
    let rows = inner_of(draft).tracks.iter_mut();
    rows.flat_map(|row| &mut row.segments)
        .find(|clip| clip.id.as_str() == id)
        .unwrap()
}

fn row_kind(kind: TrackType, id: &str) -> Request {
    Request::InsertTrack {
        track_id: id.into(),
        kind,
    }
}

/// The file a clip plays, and where it starts in it.
fn plays(draft: &Draft, segment: &Segment) -> (String, i64) {
    let path = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => video.path.clone(),
        Some(MaterialRef::Audio(audio)) => audio.path.clone(),
        _ => panic!("a clip of no file"),
    };
    (path, segment.source_range.as_ref().unwrap().start.0)
}

fn fade(id: &str, into: i64, out: i64) -> MaterialAudioFade {
    MaterialAudioFade {
        id: id.into(),
        fade_in_duration: Micros(into),
        fade_out_duration: Micros(out),
        ..MaterialAudioFade::default()
    }
}

fn keys(kind: &str, at: &[(i64, f64)]) -> CommonKeyframeGroup {
    CommonKeyframeGroup {
        property_type: kind.to_owned(),
        keyframe_list: at
            .iter()
            .map(|(time, value)| CommonKeyframe {
                id: format!("{kind}-{time}"),
                curve_type: "Line".to_owned(),
                time_offset: Micros(*time),
                values: vec![*value],
                ..CommonKeyframe::default()
            })
            .collect(),
        ..CommonKeyframeGroup::default()
    }
}

fn offsets(segment: &Segment) -> Vec<(i64, f64)> {
    let list = segment.common_keyframes.iter();
    list.flat_map(|group| &group.keyframe_list)
        .map(|key| (key.time_offset.0, key.values[0]))
        .collect()
}

#[test]
fn each_cut_becomes_the_piece_of_its_camera_over_one_sound() {
    // Any one of the cuts will do.
    for id in ["cam", "cut-b", "cut-c"] {
        let mut bench = Bench::new(covered(1.0));
        bench.apply(flat(id, "kept"));
        assert_eq!(
            bench.row("main"),
            [
                span("flat-1", 0.0, 2.0),
                span("flat-2", 2.0, 4.0),
                span("flat-3", 4.0, 6.0),
                span("shot", 6.0, 8.0)
            ]
        );
        for (id, path, from) in [
            // Inside, camera one is at 1 s, two at 3 s and three at 4 s.
            ("flat-1", "/one.mp4", 3 * S),
            ("flat-2", "/two.mp4", 3 * S),
            ("flat-3", "/three.mp4", 4 * S),
            ("flat-sound-1", "/tape.wav", 4 * S),
        ] {
            let piece = bench.segment(id);
            assert_eq!(plays(bench.draft(), piece), (path.to_owned(), from));
            assert_eq!(piece.speed, 1.0);
            assert_eq!(piece.angle, None);
        }
        assert_eq!(bench.row("kept"), [span("flat-sound-1", 0.0, 6.0)]);
        // The pictures are silent, and the footage in the library is not.
        for id in ["flat-1", "flat-2", "flat-3"] {
            let media = bench.segment(id).material_id.clone();
            let video = |id: &str| {
                let mut all = bench.draft().materials.videos.iter();
                all.find(|video| video.id.as_str() == id).unwrap()
            };
            assert!(video(media.as_str()).has_sound_separated);
        }
        for id in ["m-one", "m-two", "m-three"] {
            let mut all = bench.draft().materials.videos.iter();
            let video = all.find(|video| video.id.as_str() == id).unwrap();
            assert!(!video.has_sound_separated);
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn a_cuts_steady_speed_multiplies_through() {
    for (speed, own) in [(2.0, 1.0), (0.3, 1.0), (1.7, 2.0), (1.0, 0.5)] {
        let mut bench = edited(speed, |draft| {
            // Camera two was itself played at another speed, inside.
            let two = camera(draft, "two");
            two.speed = own;
            #[allow(clippy::cast_possible_truncation)]
            let source = (8.0 * S as f64 * own) as i64;
            two.source_range = Some(TimeRange::new(0, source));
        });
        let given = Bench::new(bench.draft().clone());
        bench.apply(flat("cam", "kept"));
        let ids = [("cam", "flat-1"), ("cut-b", "flat-2"), ("cut-c", "flat-3")];
        for ((was, is), (own, start)) in ids.into_iter().zip([(1.0, 1.0), (own, 3.0), (1.0, 4.0)]) {
            let (was, is) = (given.segment(was), bench.segment(is));
            assert_eq!(is.target, was.target, "a cut stays where it was");
            assert!((is.speed - speed * own).abs() < 1e-9);
            let from = was.source_range.as_ref().unwrap().start.0 as f64;
            for step in 0..=4 {
                let into = was.target.duration.0 as f64 * f64::from(step) / 4.0;
                let before = (from + into * speed - start * S as f64) * own;
                let source = is.source_range.as_ref().unwrap();
                let after = source.start.0 as f64 + into * is.speed;
                assert!((before - after).abs() <= 3.0, "{before} is not {after}");
            }
        }
        let kept = bench.row("kept");
        assert_eq!(kept.len(), 1, "one sound at {speed}: {kept:?}");
    }
}

#[test]
fn a_cameras_own_sound_kept_is_a_sound_of_its_file() {
    let mut bench = edited(1.0, |draft| {
        let cams = draft.materials.drafts[0].multicam.as_mut().unwrap();
        cams.sound = Some("b".to_owned());
    });
    bench.apply(flat("cam", "kept"));
    assert_eq!(bench.row("kept"), [span("flat-sound-1", 0.0, 6.0)]);
    let piece = bench.segment("flat-sound-1");
    assert_eq!(plays(bench.draft(), piece), ("/two.mp4".to_owned(), S));
    assert!(matches!(
        bench.draft().materials.get(piece.material_id.as_str()),
        Some(MaterialRef::Audio(_))
    ));
}

#[test]
fn with_follow_each_clip_keeps_its_own_sound() {
    let mut bench = edited(1.0, |draft| {
        let cams = draft.materials.drafts[0].multicam.as_mut().unwrap();
        cams.follow = true;
        on_main(draft, "cut-b").volume = 0.5;
        camera(draft, "two").volume = 0.5;
    });
    let rows = bench.draft().tracks.len();
    // No row is needed, and none is made.
    bench.apply(flat("cam", ""));
    assert_eq!(bench.draft().tracks.len(), rows);
    for (id, media, volume) in [
        ("flat-1", "m-one", 1.0),
        ("flat-2", "m-two", 0.25),
        ("flat-3", "m-three", 1.0),
    ] {
        let piece = bench.segment(id);
        assert_eq!((piece.material_id.as_str(), piece.volume), (media, volume));
    }
}

#[test]
fn a_camera_whose_file_has_no_sound_gives_no_sound_clip() {
    // An older build could keep the sound of one.
    let mut bench = edited(1.0, |draft| {
        draft.materials.drafts[0].multicam.as_mut().unwrap().sound = Some("b".to_owned());
        for video in &mut inner_of(draft).materials.videos {
            video.note_sound(false);
        }
    });
    bench.apply(flat("cam", "kept"));
    assert_eq!(bench.row("main").len(), 4);
    let mut rows = bench.draft().tracks.iter();
    assert!(!rows.any(|row| row.id.as_str() == "kept"));
}

#[test]
fn a_gap_in_an_angle_gets_no_clip() {
    let mut given = Bench::new(footage(false));
    given.given(create(all()));
    // Camera one ran from 1 s to 11 s and three from 4 s to 10 s, of 12 s.
    given.given(cut_list("cam", vec![cut(0, "a"), cut(5 * S, "c")], false));
    let mut bench = Bench::new(given.draft().clone());
    bench.apply(flat("cam", "kept"));
    assert_eq!(
        bench.row("main"),
        [
            span("flat-1", 1.0, 5.0),
            span("flat-2", 5.0, 10.0),
            span("shot", 18.0, 20.0)
        ]
    );
    assert_eq!(bench.row("kept"), [span("flat-sound-1", 0.0, 12.0)]);
    // On a packed row the gap would close, and nothing would be in step.
    let mut draft = given.draft().clone();
    draft.config.maintrack_adsorb = true;
    let main = main_row(&draft);
    draft.tracks[main].segments[2].target.start = Micros(12 * S);
    let mut bench = Bench::new(draft);
    let why = FlattenError::Gap { at: Micros(0) };
    bench.refuse(flat("cam", "kept"), &why.into());
}

#[test]
fn cuts_with_no_footage_at_all_are_refused() {
    let mut bench = Bench::new(footage(false));
    bench.given(create(all()));
    let mut draft = bench.draft().clone();
    let main = main_row(&draft);
    let cam = &mut draft.tracks[main].segments[0];
    cam.target = TimeRange::new(0, S);
    cam.source_range = Some(TimeRange::new(0, S));
    let mut bench = Bench::new(draft);
    bench.refuse(flat("cam", "kept"), &FlattenError::Nothing.into());
}

#[test]
fn the_sound_is_split_only_where_it_changes() {
    let mut bench = edited(1.0, |draft| {
        on_main(draft, "cut-c").volume = 0.5;
        camera(draft, "tape").volume = 0.8;
    });
    bench.apply(flat("cam", "kept"));
    assert_eq!(
        bench.row("kept"),
        [
            span("flat-sound-1", 0.0, 4.0),
            span("flat-sound-2", 4.0, 6.0)
        ]
    );
    assert_eq!(bench.segment("flat-sound-1").volume, 0.8);
    assert_eq!(bench.segment("flat-sound-2").volume, 0.4);
}

#[test]
fn volume_keys_and_gains_come_along_in_time() {
    // The cut's keys over the recorder's volume.
    let mut bench = edited(1.0, |draft| {
        on_main(draft, "cut-b").common_keyframes = vec![keys(VOLUME_KEY, &[(0, 1.0), (S, 0.5)])];
        camera(draft, "tape").volume = 0.5;
    });
    bench.apply(flat("cam", "kept"));
    assert_eq!(bench.row("kept").len(), 3);
    assert_eq!(
        offsets(bench.segment("flat-sound-2")),
        [(0, 0.5), (S, 0.25)]
    );
    // The picture has no use for them.
    assert!(offsets(bench.segment("flat-2")).is_empty());

    // The recorder's own keys, under cuts at twice the speed.
    let mut bench = edited(2.0, |draft| {
        camera(draft, "tape").common_keyframes =
            vec![keys(VOLUME_KEY, &[(4 * S, 1.0), (8 * S, 0.5)])];
        for id in ["cam", "cut-b", "cut-c"] {
            on_main(draft, id).volume = 0.5;
            on_main(draft, id).normalize = Some(Normalize::new(-14.0, 6.0));
        }
    });
    bench.apply(flat("cam", "kept"));
    let sound = bench.segment("flat-sound-1");
    assert_eq!(offsets(sound), [(0, 0.5), (2 * S, 0.25)]);
    assert_eq!(sound.normalize.as_ref().unwrap().gain_db, 6.0);

    let mut bench = edited(1.0, |draft| {
        on_main(draft, "cut-b").common_keyframes = vec![keys(VOLUME_KEY, &[(0, 1.0)])];
        camera(draft, "tape").common_keyframes = vec![keys(VOLUME_KEY, &[(0, 1.0)])];
    });
    let why = FlattenError::TwoVolumes {
        cut: "cut-b".into(),
        clip: "tape".into(),
    };
    bench.refuse(flat("cam", "kept"), &why.into());
}

#[test]
fn a_fade_stays_whole_or_is_refused() {
    let faded = |into: i64, out: i64| {
        edited(1.0, move |draft| {
            draft.materials.audio_fades.push(fade("dip", into, out));
            on_main(draft, "cam").extra_material_refs.push("dip".into());
        })
    };
    let mut bench = faded(S, S);
    bench.apply(flat("cam", "kept"));
    // The first cut's sound is its own clip, with the cut's fade.
    assert_eq!(
        bench.row("kept"),
        [
            span("flat-sound-1", 0.0, 2.0),
            span("flat-sound-2", 2.0, 6.0)
        ]
    );
    let kept = |id: &str| -> Vec<(Micros, Micros)> {
        let refs = bench.segment(id).extra_material_refs.iter();
        refs.filter_map(|id| match bench.draft().materials.get(id.as_str()) {
            Some(MaterialRef::Fade(fade)) => Some((fade.fade_in_duration, fade.fade_out_duration)),
            _ => None,
        })
        .collect()
    };
    // A fade is the picture's as much as the sound's.
    assert_eq!(kept("flat-sound-1"), [(Micros(S), Micros(S))]);
    assert_eq!(kept("flat-1"), [(Micros(S), Micros(S))]);
    assert_eq!(kept("flat-2"), []);

    // The recorder fades in over its first 5 s, and the clip starts at 4 s.
    let mut bench = edited(1.0, |draft| {
        let inside = inner_of(draft);
        inside.materials.audio_fades.push(fade("slow", 5 * S, 0));
        let tape = camera(draft, "tape");
        tape.extra_material_refs.push("slow".into());
    });
    let why = FlattenError::Fade {
        clip: "tape".into(),
    };
    bench.refuse(flat("cam", "kept"), &why.into());

    let mut bench = edited(1.0, |draft| {
        draft.materials.audio_fades.push(fade("dip", S, 0));
        on_main(draft, "cam").extra_material_refs.push("dip".into());
        let inside = inner_of(draft);
        inside.materials.audio_fades.push(fade("quick", S, 0));
        let tape = camera(draft, "tape");
        tape.extra_material_refs.push("quick".into());
    });
    let why = FlattenError::TwoVolumes {
        cut: "cam".into(),
        clip: "tape".into(),
    };
    bench.refuse(flat("cam", "kept"), &why.into());
}

fn blend(id: &str, length: i64) -> MaterialTransition {
    MaterialTransition {
        id: id.into(),
        effect_id: "cutlass-dissolve".to_owned(),
        duration: Micros(length),
        is_overlap: true,
        ..MaterialTransition::default()
    }
}

#[test]
fn a_transition_between_cuts_stays_on_the_cut() {
    let mut bench = edited(1.0, |draft| {
        draft.materials.transitions.push(blend("mix", S));
        draft.materials.transitions.push(blend("out", S));
        on_main(draft, "cam").extra_material_refs.push("mix".into());
        on_main(draft, "cut-c")
            .extra_material_refs
            .push("out".into());
    });
    bench.apply(flat("cam", "kept"));
    let has = |id: &str, blend: &str| {
        let refs = &bench.segment(id).extra_material_refs;
        refs.iter().any(|id| id.as_str() == blend)
    };
    assert!(has("flat-1", "mix") && has("flat-3", "out"));
    assert!(!has("flat-2", "mix"));

    // Camera three stops 0.2 s into the blend, and there is a gap after.
    let mut bench = edited(1.0, |draft| {
        draft.config.maintrack_adsorb = false;
        draft.materials.transitions.push(blend("mix", S));
        on_main(draft, "cut-b")
            .extra_material_refs
            .push("mix".into());
        let three = camera(draft, "three");
        three.target.duration = Micros(4_200_000);
        three.source_range = Some(TimeRange::new(0, 4_200_000));
    });
    let why = FlattenError::Transition { at: Micros(4 * S) };
    bench.refuse(flat("cam", "kept"), &why.into());
}

/// Camera one stopped at 5 s inside and started again at once, with a
/// transition of a second between.
fn restarted(draft: &mut Draft) {
    let inside = inner_of(draft);
    inside.materials.transitions.push(blend("inner", S));
    let row = inside
        .tracks
        .iter_mut()
        .find(|row| row.segments.iter().any(|clip| clip.id.as_str() == "one"))
        .unwrap();
    let mut second = row.segments[0].clone();
    row.segments[0].target = TimeRange::new(S, 4 * S);
    row.segments[0].source_range = Some(TimeRange::new(0, 4 * S));
    row.segments[0].extra_material_refs.push("inner".into());
    second.id = "one-again".into();
    second.target = TimeRange::new(5 * S, 6 * S);
    second.source_range = Some(TimeRange::new(20 * S, 6 * S));
    row.segments.push(second);
}

#[test]
fn a_camera_stopped_and_started_gives_two_clips_and_their_transition() {
    let mut bench = edited(1.0, restarted);
    bench.apply(flat("cam", "kept"));
    assert_eq!(
        bench.row("main")[..2],
        [span("flat-1", 0.0, 1.0), span("flat-2", 1.0, 2.0)]
    );
    let again = bench.segment("flat-2");
    assert_eq!(again.source_range, Some(TimeRange::new(20 * S, S)));
    let refs = &bench.segment("flat-1").extra_material_refs;
    assert!(refs.contains(&"inner".into()));

    // At twice the speed the blend would be half as long.
    let mut bench = edited(2.0, restarted);
    let why = FlattenError::Transition { at: Micros(S / 2) };
    bench.refuse(flat("cam", "kept"), &why.into());
    // A cut in the middle of the blend plays only a part of it.
    let mut bench = edited(1.0, |draft| {
        restarted(draft);
        on_main(draft, "cam").source_range = Some(TimeRange::new(4_700_000, 2 * S));
    });
    let why = FlattenError::Transition {
        at: Micros(300_000),
    };
    bench.refuse(flat("cam", "kept"), &why.into());
}

#[test]
fn a_look_on_either_side_comes_along_and_two_are_refused() {
    let mut bench = edited(1.0, |draft| {
        let cut = on_main(draft, "cam");
        cut.clip.scale.x = 0.5;
        cut.common_keyframes = vec![keys("KFTypePositionX", &[(0, 0.0), (S, 0.5)])];
        let three = camera(draft, "three");
        three.clip.alpha = 0.4;
        three.common_keyframes = vec![keys("KFTypePositionX", &[(4 * S, 0.0), (5 * S, 0.5)])];
    });
    bench.apply(flat("cam", "kept"));
    assert_eq!(bench.segment("flat-1").clip.scale.x, 0.5);
    assert_eq!(offsets(bench.segment("flat-1")), [(0, 0.0), (S, 0.5)]);
    let third = bench.segment("flat-3");
    assert_eq!(third.clip.alpha, 0.4);
    // The piece starts 4 s into camera three's clip, where the first key is.
    assert_eq!(offsets(third), [(0, 0.0), (S, 0.5)]);

    let looks: [fn(&mut Draft); 3] = [
        |draft| camera(draft, "one").clip.alpha = 0.4,
        |draft| {
            inner_of(draft).materials.videos[0].crop = half();
        },
        |draft| camera(draft, "one").move_blur = 1.0,
    ];
    for look in looks {
        let mut bench = edited(1.0, |draft| {
            on_main(draft, "cam").clip.scale.x = 0.5;
            look(draft);
        });
        let why = FlattenError::TwoLooks {
            cut: "cam".into(),
            clip: "one".into(),
        };
        bench.refuse(flat("cam", "kept"), &why.into());
    }
}

/// The left half of a picture.
fn half() -> Crop {
    Crop {
        upper_right_x: 0.5,
        lower_left_y: 1.0,
        lower_right_x: 0.5,
        lower_right_y: 1.0,
        ..Crop::default()
    }
}

#[test]
fn a_cut_cropped_alone_is_still_one_of_the_cuts() {
    let mut bench = edited(1.0, |draft| {
        let mut copy = draft.materials.drafts[0].clone();
        copy.id = "cams-cropped".into();
        copy.crop = half();
        draft.materials.drafts.push(copy);
        on_main(draft, "cut-b").material_id = "cams-cropped".into();
    });
    bench.apply(flat("cam", "kept"));
    assert_eq!(bench.row("main").len(), 4);
    assert_eq!(bench.row("kept").len(), 1, "the sound plays on under it");
    let crop = |id: &str| {
        let media = &bench.segment(id).material_id;
        let mut all = bench.draft().materials.videos.iter();
        all.find(|video| &video.id == media).unwrap().crop
    };
    assert_eq!(crop("flat-2"), half());
    assert_ne!(crop("flat-1"), half());
}

#[test]
fn a_canvas_of_another_shape_is_refused_unless_the_picture_covers_it() {
    let tall = |draft: &mut Draft| {
        draft.canvas_config.width = 1080;
        draft.canvas_config.height = 1920;
    };
    let wide = |draft: &mut Draft| {
        let inside = inner_of(draft);
        inside.canvas_config.width = 1920;
        inside.canvas_config.height = 1080;
    };
    let mut bench = edited(1.0, |draft| {
        tall(draft);
        wide(draft);
    });
    bench.apply(flat("cam", "kept"));
    let mut bench = edited(1.0, |draft| {
        tall(draft);
        wide(draft);
        inner_of(draft).materials.videos[0].width = 1440;
    });
    let why = FlattenError::Canvas { clip: "one".into() };
    bench.refuse(flat("cam", "kept"), &why.into());
    // On canvases of one shape it only matters to what is laid on it.
    let square = |draft: &mut Draft| {
        inner_of(draft).materials.videos[0].width = 1080;
    };
    let mut bench = edited(1.0, square);
    bench.apply(flat("cam", "kept"));
    let mut bench = edited(1.0, |draft| {
        square(draft);
        on_main(draft, "cam").move_blur = 1.0;
    });
    let why = FlattenError::Shape {
        cut: "cam".into(),
        clip: "one".into(),
    };
    bench.refuse(flat("cam", "kept"), &why.into());
}

#[test]
fn a_curve_or_a_reverse_is_refused() {
    let curved = |id: &str| {
        let points = [(0.0, 1.0), (1.0, 2.0)];
        MaterialSpeed {
            id: id.into(),
            kind: "speed".to_owned(),
            mode: SpeedMode::Curve,
            speed: 1.0,
            curve_speed: Some(CurveSpeed {
                speed_points: points.map(|(x, y)| SpeedPoint::new(x, y)).to_vec(),
                ..CurveSpeed::default()
            }),
            rest: serde_json::Map::new(),
        }
    };
    let mut bench = edited(1.0, |draft| {
        draft.materials.speeds.push(curved("ramp"));
        on_main(draft, "cut-b")
            .extra_material_refs
            .insert(0, "ramp".into());
    });
    let why = |clip: &str| FlattenError::Curve { clip: clip.into() };
    bench.refuse(flat("cam", "kept"), &why("cut-b").into());
    for clip in ["two", "tape"] {
        let mut bench = edited(1.0, |draft| {
            inner_of(draft).materials.speeds.push(curved("ramp"));
            let clip = camera(draft, clip);
            clip.extra_material_refs.insert(0, "ramp".into());
        });
        bench.refuse(flat("cam", "kept"), &why(clip).into());
    }
    let why = |clip: &str| FlattenError::Backward { clip: clip.into() };
    let mut bench = edited(1.0, |draft| on_main(draft, "cut-c").reverse = true);
    bench.refuse(flat("cam", "kept"), &why("cut-c").into());
    for clip in ["two", "tape"] {
        let mut bench = edited(1.0, |draft| camera(draft, clip).reverse = true);
        bench.refuse(flat("cam", "kept"), &why(clip).into());
    }
}

#[test]
fn a_row_that_is_no_angle_is_refused() {
    let mut bench = edited(1.0, |draft| {
        let mut row = Track::main("extra");
        row.name = "Titles".to_owned();
        row.flag = TrackFlag::SubVideo;
        row.segments.push(clip("three", 0, S));
        row.segments[0].id = "extra-clip".into();
        inner_of(draft).tracks.push(row);
    });
    let why = FlattenError::ExtraRow {
        row: "Titles".to_owned(),
    };
    bench.refuse(flat("cam", "kept"), &why.into());
}

#[test]
fn what_runs_over_a_whole_clip_is_not_cut_up() {
    // A backdrop shows where the camera had no footage too.
    let mut bench = edited(1.0, |draft| {
        draft.config.maintrack_adsorb = false;
        let mut canvas = cutlass_model::MaterialCanvas {
            id: "back".into(),
            kind: "canvas_color".to_owned(),
            ..cutlass_model::MaterialCanvas::default()
        };
        canvas.color = "#ff0000".to_owned();
        draft.materials.canvases.push(canvas);
        on_main(draft, "cam")
            .extra_material_refs
            .push("back".into());
        let one = camera(draft, "one");
        one.target = TimeRange::new(5 * S, 6 * S);
        one.source_range = Some(TimeRange::new(0, 6 * S));
    });
    let whole = |clip: &str| FlattenError::Whole { clip: clip.into() };
    bench.refuse(flat("cam", "kept"), &whole("cam").into());
    // The angle's clip is shown through another's picture.
    let mut bench = edited(1.0, |draft| {
        camera(draft, "one").matte = Some(Matte::new("two", MatteMode::default(), false));
    });
    bench.refuse(flat("cam", "kept"), &whole("one").into());
}

#[test]
fn links_effects_and_markers_go_to_the_new_clips() {
    let mut bench = edited(1.0, |draft| {
        let mut song = Track::main("song");
        song.kind = TrackType::Audio;
        song.segments.push(clip("tape", 2 * S, S));
        song.segments[0].id = "jingle".into();
        draft.tracks.push(song);
        draft.materials.video_effects.push(MaterialVideoEffect {
            id: "glow".into(),
            effect_id: "recipe/glow".to_owned(),
            ..MaterialVideoEffect::default()
        });
        let mut effects = Track::main("effects");
        effects.kind = TrackType::Effect;
        let mut glow = Segment::new("glow-clip", "glow", TimeRange::new(4 * S, S));
        glow.bind_to(Some(&"cut-c".into()));
        effects.segments.push(glow);
        draft.tracks.insert(0, effects);
        draft.relationships.push(cutlass_model::Relationship {
            kind: "linkage".to_owned(),
            id_to_id: vec![LinkPair {
                owner: "cut-b".into(),
                dependent: "jingle".into(),
            }],
            ..cutlass_model::Relationship::default()
        });
    });
    bench.given(Request::AddTimeMark {
        segment_id: Some("cut-b".into()),
        material_id: "mark".into(),
        at: Micros(3 * S),
        color: "#ff0000".to_owned(),
    });
    bench.apply(flat("cam", "kept"));
    let owner = &bench.draft().relationships[0].id_to_id[0].owner;
    assert_eq!(owner.as_str(), "flat-2");
    assert_eq!(
        bench.segment("glow-clip").bound_clip(),
        Some("flat-3".into())
    );
    let marks = cutlass_model::segment_time_mark(&bench.draft().materials, bench.segment("flat-2"));
    let marks = time_mark_items(marks.unwrap());
    assert_eq!(marks.len(), 1);
    assert_eq!(marks[0].start, Micros(S));
}

#[test]
fn footage_comes_out_of_the_clip_under_a_free_id() {
    let one = |draft: &Draft| {
        let mut all = draft.materials.videos.iter();
        let one = all.find(|video| video.id.as_str() == "m-one").unwrap();
        one.path.clone()
    };
    // The library's own was taken away: it comes back.
    let gone = |draft: &mut Draft| {
        let videos = &mut draft.materials.videos;
        videos.retain(|video| video.id.as_str() == "m-shot");
        draft.materials.audios.clear();
    };
    // Another file has its id: that one stays, and it gets a new one.
    let taken = |draft: &mut Draft| {
        let mut videos = draft.materials.videos.iter_mut();
        let one = videos.find(|video| video.id.as_str() == "m-one").unwrap();
        one.path = "/another.mp4".to_owned();
    };
    for (bench, path) in [
        (edited(1.0, gone), "/one.mp4"),
        (edited(1.0, taken), "/another.mp4"),
    ] {
        let mut bench = bench;
        bench.apply(flat("cam", "kept"));
        assert_eq!(one(bench.draft()), path);
        let first = plays(bench.draft(), bench.segment("flat-1"));
        assert_eq!(first, ("/one.mp4".to_owned(), 3 * S));
        let sound = plays(bench.draft(), bench.segment("flat-sound-1"));
        assert_eq!(sound, ("/tape.wav".to_owned(), 4 * S));
    }
}

#[test]
fn the_sound_of_a_compound_with_pictures_has_no_row_to_go_on() {
    let given = || {
        edited(1.0, |draft| {
            let mut nest = Draft::empty("nest");
            nest.canvas_config = inner_of(draft).canvas_config.clone();
            nest.tracks[0].segments.push(clip("three", 0, 6 * S));
            let mut video = MaterialVideo::new("m-three");
            video.kind = "video".to_owned();
            video.path = "/three.mp4".to_owned();
            video.duration = Micros(60 * S);
            nest.materials.videos.push(video);
            let nest = MaterialDraft::compound("nest".into(), "Camera", nest);
            inner_of(draft).materials.drafts.push(nest);
            camera(draft, "three").material_id = "nest".into();
        })
    };
    let mut draft = given().draft().clone();
    let cams = draft.materials.drafts[0].multicam.as_mut().unwrap();
    cams.sound = Some("c".to_owned());
    let why = FlattenError::CompoundSound {
        clip: "three".into(),
    };
    Bench::new(draft).refuse(flat("cam", "kept"), &why.into());
    // Seen and not heard it is a silent compound clip.
    let mut bench = given();
    bench.apply(flat("cam", "kept"));
    let third = bench.segment("flat-3");
    assert_eq!((third.material_id.as_str(), third.volume), ("nest", 0.0));
}

#[test]
fn only_touching_cuts_of_the_same_clip_are_taken() {
    let mut bench = edited(1.0, |draft| {
        draft.config.maintrack_adsorb = false;
        let main = main_row(draft);
        for clip in &mut draft.tracks[main].segments[2..] {
            clip.target.start.0 += S;
        }
    });
    bench.apply(flat("cam", "kept"));
    let row: Vec<String> = bench.row("main").into_iter().map(|clip| clip.0).collect();
    assert_eq!(row, ["flat-1", "flat-2", "cut-c", "shot"]);
    assert_eq!(bench.row("kept"), [span("flat-sound-1", 0.0, 4.0)]);
    // The rest can go on the same row after, under names of its own.
    let mut rest = flat("cut-c", "kept");
    bench.refuse(rest.clone(), &EditError::duplicate_segment("flat-1"));
    if let Request::FlattenMulticam { prefix, .. } = &mut rest {
        prefix.clear();
    }
    bench.apply(rest);
    let row: Vec<String> = bench.row("kept").into_iter().map(|clip| clip.0).collect();
    assert_eq!(row, ["flat-sound-1", "cut-c-flat-sound-1"]);
}

#[test]
fn the_sounds_row_must_be_a_free_open_sound_row() {
    let mut bench = Bench::new(covered(1.0));
    bench.refuse(flat("cam", ""), &FlattenError::NoSoundRow.into());
    bench.refuse(flat("cam", "main"), &EditError::TrackKind);
    bench.given(row_kind(TrackType::Audio, "taken"));
    bench.apply(flat("cam", "taken"));
    bench.session.undo().unwrap();

    let with_row = |edit: fn(&mut Track)| {
        edited(1.0, |draft| {
            let mut row = Track::main("taken");
            row.kind = TrackType::Audio;
            row.segments.push(clip("tape", 7 * S, S));
            edit(&mut row);
            draft.tracks.push(row);
        })
    };
    with_row(|_| {}).apply(flat("cam", "taken"));
    let mut bench = with_row(|row| row.attribute = TrackAttribute(TrackAttribute::LOCK));
    bench.refuse(flat("cam", "taken"), &EditError::LockedTrack);
    let mut bench = with_row(|row| row.attribute = TrackAttribute(TrackAttribute::MUTE));
    let why = FlattenError::Muted {
        row: "taken".into(),
    };
    bench.refuse(flat("cam", "taken"), &why.into());
    let mut bench = with_row(|row| row.segments[0].target.start = Micros(5 * S));
    let before = bench.draft().clone();
    let revision = bench.session.revision();
    let refused = bench.session.apply(revision, &[flat("cam", "taken")]);
    assert!(matches!(refused, Err(EditError::Overlap { .. })));
    assert_eq!(bench.draft(), &before);
}

#[test]
fn a_muted_row_gives_a_muted_sound_row() {
    let mut bench = edited(1.0, |draft| {
        let main = main_row(draft);
        draft.tracks[main].attribute = TrackAttribute(TrackAttribute::MUTE);
    });
    bench.apply(flat("cam", "kept"));
    let mut rows = bench.draft().tracks.iter();
    let kept = rows.find(|row| row.id.as_str() == "kept").unwrap();
    assert!(kept.attribute.is_muted());
}

#[test]
fn only_an_open_multi_camera_clip_is_flattened() {
    let mut bench = Bench::new(covered(1.0));
    bench.refuse(flat("none", "kept"), &EditError::MissingSegment);
    bench.refuse(
        flat("shot", "kept"),
        &MulticamError::NotMulticam {
            clip: "shot".into(),
        }
        .into(),
    );
    bench.given(lock("main"));
    bench.refuse(flat("cam", "kept"), &EditError::LockedTrack);
}

#[test]
fn a_pitch_that_would_change_is_refused() {
    let mut bench = edited(2.0, |draft| {
        let tape = camera(draft, "tape");
        tape.speed = 1.5;
        tape.source_range = Some(TimeRange::new(0, 18 * S));
        tape.is_tone_modify = true;
    });
    let why = FlattenError::Pitch {
        cut: "cam".into(),
        clip: "tape".into(),
    };
    bench.refuse(flat("cam", "kept"), &why.into());
}

#[test]
fn a_long_cut_list_keeps_every_cut_and_one_sound() {
    let mut bench = Bench::new(covered(1.0));
    let cuts = (0..600)
        .map(|n| cut(n * 10_000, ["a", "b", "c"][usize::try_from(n % 3).unwrap()]))
        .collect();
    bench.given(cut_list("cam", cuts, true));
    bench.apply(flat("cam", "kept"));
    assert_eq!(bench.row("main").len(), 601);
    assert_eq!(bench.row("kept"), [span("flat-sound-1", 0.0, 6.0)]);
    // One silent copy of each camera is enough.
    assert_eq!(bench.draft().materials.videos.len(), 3 + 3 + 1);
}

/// How long the quickest of a few tries at flattening `count` takes of one
/// camera, each a file of its own, takes.
fn time_to_flatten(count: i64) -> std::time::Duration {
    let mut made = filmed();
    made.given(sound(Some("t"), false));
    let mut draft = made.draft().clone();
    let (main, each) = (main_row(&draft), 20_000);
    let cut = &mut draft.tracks[main].segments[0];
    cut.target = TimeRange::new(0, count * each);
    cut.source_range = Some(TimeRange::new(0, count * each));
    draft.tracks[main].segments.truncate(1);
    draft.duration = Micros(count * each);
    let inside = inner_of(&mut draft);
    let row = inside
        .tracks
        .iter_mut()
        .find(|row| row.segments.iter().any(|clip| clip.id.as_str() == "one"))
        .unwrap();
    let take = row.segments[0].clone();
    row.segments.clear();
    for at in 0..count {
        let mut clip = take.clone();
        clip.id = format!("take-{at}").into();
        clip.material_id = format!("file-{at}").into();
        clip.target = TimeRange::new(at * each, each);
        clip.source_range = Some(TimeRange::new(0, each));
        row.segments.push(clip);
        let mut video = MaterialVideo::new(format!("file-{at}"));
        video.kind = "video".to_owned();
        video.path = format!("/take-{at}.mp4");
        video.duration = Micros(S);
        inside.materials.videos.push(video);
    }
    let tries = (0..3).map(|_| {
        let mut bench = Bench::new(draft.clone());
        let started = std::time::Instant::now();
        bench.given(flat("cam", "kept"));
        let took = started.elapsed();
        assert_eq!(bench.row("main").len() as i64, count);
        took
    });
    tries.min().unwrap()
}

#[test]
fn flattening_many_takes_costs_no_more_for_each_one() {
    // Copying every file's material for each take made it a hundred times.
    let (short, long) = (time_to_flatten(150), time_to_flatten(1_500));
    eprintln!("{short:?} for 150, {long:?} for 1500");
    assert!(long < short * 40, "{short:?} for 150, {long:?} for 1500");
}

/// How long it takes to flatten `count` cuts with three captions linked to
/// each.
fn time_to_hand_on(count: i64) -> std::time::Duration {
    let mut made = captioned(true);
    made.given(create(all()));
    let mut draft = made.draft().clone();
    // Both cameras film from 4 s to 11 s; before and after there are gaps,
    // which a packed row cannot have.
    draft.config.maintrack_adsorb = false;
    let (from, length) = (4 * S, 7 * S);
    let captions = 3 * count;
    let mut words = made.segment("hello").clone();
    let row = draft
        .tracks
        .iter_mut()
        .find(|row| row.id.as_str() == "words");
    let row = &mut row.unwrap().segments;
    row.clear();
    draft.relationships[0].id_to_id.clear();
    for at in 0..captions {
        words.id = format!("words-{at}").into();
        words.target = TimeRange::new(from + at * length / captions, length / captions);
        row.push(words.clone());
        draft.relationships[0].id_to_id.push(LinkPair {
            owner: "cam".into(),
            dependent: words.id.clone(),
        });
    }
    let mut cut = Bench::new(draft);
    let list = (0..count).map(|at| {
        let angle = if at % 2 == 0 { "a" } else { "b" };
        self::cut(from + at * length / count, angle)
    });
    cut.given(cut_list("cam", list.collect(), false));
    let tries = (0..3).map(|_| {
        let mut bench = Bench::new(cut.draft().clone());
        let started = std::time::Instant::now();
        bench.given(flat("cam", "kept"));
        let took = started.elapsed();
        for (words, clip) in owners(&bench) {
            let (words, clip) = (bench.segment(&words), bench.segment(&clip));
            let (at, plays) = (words.target.start, &clip.target);
            assert!(plays.start <= at && at < plays.end(), "{at:?} in {plays:?}");
        }
        took
    });
    tries.min().unwrap()
}

#[test]
fn captions_linked_to_many_cuts_are_handed_on_in_one_go() {
    // Going over every caption and clip for each cut made it a hundred times.
    let (short, long) = (time_to_hand_on(60), time_to_hand_on(600));
    eprintln!("{short:?} for 60, {long:?} for 600");
    assert!(long < short * 40, "{short:?} for 60, {long:?} for 600");
}
