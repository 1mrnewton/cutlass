//! Faults that only long runs of random edits reached, each kept as the
//! shortest run that showed it. The runs themselves are the `random_edits`
//! test of `cutlass-editor`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use cutlass_model::{
    Draft, MaterialAudio, MaterialVideo, Micros, Segment, TimeRange, Track, TrackFlag, TrackType,
};
use cutlass_session::{EditError, Request, Session, TrimEdge};

/// A picture lane over an empty main lane and a sound lane under it, the
/// magnet off, with a 20 s video `film`, which has sound, and a 20 s `song`.
fn session() -> Session {
    let mut draft = Draft::empty("D");
    draft.config.maintrack_adsorb = false;
    let mut film = MaterialVideo::new("film");
    film.kind = "video".to_owned();
    film.path = "/nowhere/film.mp4".to_owned();
    film.duration = Micros(20_000_000);
    film.has_audio = true;
    draft.materials.videos.push(film);
    draft.materials.audios.push(MaterialAudio {
        id: "song".into(),
        kind: "music".to_owned(),
        duration: Micros(20_000_000),
        ..MaterialAudio::default()
    });
    draft.tracks[0].id = "main".into();
    let mut over = Track::main("over");
    over.flag = TrackFlag::SubVideo;
    draft.tracks.insert(0, over);
    let mut music = Track::main("music");
    music.kind = TrackType::Audio;
    music.flag = TrackFlag::None;
    draft.tracks.push(music);
    Session::open(draft)
}

/// A clip of `material` on `track` that plays it from 5 s in.
fn place(track: &str, id: &str, material: &str, start: i64, length: i64) -> Request {
    let mut segment = Segment::new(id, material, TimeRange::new(start, length));
    segment.source_range = Some(TimeRange::new(5_000_000, length));
    Request::Place {
        track_id: track.into(),
        segment: Box::new(segment),
    }
}

fn apply(session: &mut Session, requests: &[Request]) -> Result<(), EditError> {
    let revision = session.revision();
    session.apply(revision, requests).map(|_| ())
}

fn trim(id: &str, edge: TrimEdge, time: i64) -> Request {
    Request::Trim {
        segment_id: id.into(),
        edge,
        time: Micros(time),
    }
}

fn clip<'a>(draft: &'a Draft, id: &str) -> &'a Segment {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id.as_str() == id)
        .unwrap()
}

#[test]
fn no_trim_or_follow_starts_a_clip_before_the_timeline() {
    let mut session = session();
    apply(
        &mut session,
        &[place("over", "a", "film", 2_000_000, 3_000_000)],
    )
    .unwrap();
    let before = session.draft().clone();
    // The media has the footage; the timeline has no time for it.
    let trimmed = apply(&mut session, &[trim("a", TrimEdge::Start, -1)]);
    assert_eq!(trimmed, Err(EditError::BeforeZero));
    assert_eq!(session.draft(), &before);

    // The clip fits at zero, and the sound that follows it starts ahead of
    // it: the sound loses what has no room, and stays in sync.
    apply(
        &mut session,
        &[
            place("music", "s", "song", 1_000_000, 4_000_000),
            link("a", "s"),
        ],
    )
    .unwrap();
    let before = session.draft().clone();
    apply(
        &mut session,
        &[Request::Move {
            segment_id: "a".into(),
            track_id: "over".into(),
            start: Micros(0),
        }],
    )
    .unwrap();
    let sound = clip(session.draft(), "s");
    assert_eq!(sound.target, TimeRange::new(0, 3_000_000));
    assert_eq!(
        sound.source_range,
        Some(TimeRange::new(6_000_000, 3_000_000))
    );
    session.undo().unwrap();
    assert_eq!(session.draft(), &before);
}

fn link(owner: &str, dependent: &str) -> Request {
    Request::Link {
        owner: owner.into(),
        dependent: dependent.into(),
    }
}

/// Two clips on the packed main row, and a sound linked to the second that
/// starts a second ahead of it, with a key 2 s into the sound.
fn sound_ahead() -> Session {
    let mut session = session();
    apply(
        &mut session,
        &[
            Request::SetMagnet { on: true },
            place("main", "a", "film", 0, 3_000_000),
            place("main", "b", "film", 3_000_000, 3_000_000),
            place("music", "s", "song", 2_000_000, 4_000_000),
            Request::KeyValues {
                segment_id: "s".into(),
                offset: Micros(2_000_000),
                values: vec![("KFTypeVolume".to_owned(), 0.5)],
            },
            link("b", "s"),
        ],
    )
    .unwrap();
    session
}

#[test]
fn a_sound_ahead_of_its_picture_does_not_stop_a_delete_a_trim_or_a_reorder() {
    let remove = Request::Remove {
        segment_id: "a".into(),
    };
    let reorder = Request::Move {
        segment_id: "b".into(),
        track_id: "main".into(),
        start: Micros(0),
    };
    for (edit, start) in [
        (remove, 0),
        (reorder, 0),
        (trim("a", TrimEdge::End, 500_000), 500_000),
    ] {
        let mut session = sound_ahead();
        let before = session.draft().clone();
        apply(&mut session, std::slice::from_ref(&edit)).unwrap();
        let picture = clip(session.draft(), "b");
        assert_eq!(picture.target, TimeRange::new(start, 3_000_000), "{edit:?}");
        // 6 s into the song was under the picture's first frame, and is.
        let sound = clip(session.draft(), "s");
        let ahead = start;
        assert_eq!(
            sound.target,
            TimeRange::new(0, 3_000_000 + ahead),
            "{edit:?}"
        );
        assert_eq!(
            sound.source_range,
            Some(TimeRange::new(6_000_000 - ahead, 3_000_000 + ahead)),
            "{edit:?}"
        );
        assert_eq!(
            sound.common_keyframes[0].keyframe_list[0].time_offset,
            Micros(1_000_000 + ahead),
            "{edit:?}"
        );
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
        session.redo().unwrap();
        assert_eq!(clip(session.draft(), "s").target.start, Micros(0));
    }
}

#[test]
fn a_group_mate_wholly_ahead_stops_at_zero_whole() {
    let mut session = session();
    let group = |id: &str| Request::SetGroup {
        segment_ids: vec![id.into()],
        group_id: "g".to_owned(),
    };
    apply(
        &mut session,
        &[
            Request::SetMagnet { on: true },
            place("main", "a", "film", 0, 3_000_000),
            place("main", "b", "film", 3_000_000, 3_000_000),
            place("music", "s", "song", 1_000_000, 1_000_000),
            group("b"),
            group("s"),
            Request::Remove {
                segment_id: "a".into(),
            },
        ],
    )
    .unwrap();
    let mate = clip(session.draft(), "s");
    assert_eq!(mate.target, TimeRange::new(0, 1_000_000));
    assert_eq!(
        mate.source_range,
        Some(TimeRange::new(5_000_000, 1_000_000))
    );
}

/// An older build left a carried sound before zero, and saved it.
#[test]
fn a_clip_already_before_zero_goes_into_a_compound_that_starts_at_zero() {
    let mut draft = sound_ahead().draft().clone();
    draft.config.maintrack_adsorb = false;
    for clip in draft.tracks.iter_mut().flat_map(|row| &mut row.segments) {
        clip.target.start.0 -= 3_000_000;
    }
    draft
        .tracks
        .iter_mut()
        .for_each(|row| row.segments.retain(|clip| clip.id.as_str() != "a"));
    let mut session = Session::open(draft);
    assert_eq!(clip(session.draft(), "s").target.start, Micros(-1_000_000));
    apply(
        &mut session,
        &[Request::CreateCompound {
            segment_ids: vec!["b".into(), "s".into()],
            segment_id: "nest".into(),
            material_id: "inside".into(),
        }],
    )
    .unwrap();
    let nest = clip(session.draft(), "nest");
    assert_eq!(nest.target, TimeRange::new(0, 3_000_000));
    // The picture is where it was: 1 s into the compound, which starts there.
    assert_eq!(
        nest.source_range,
        Some(TimeRange::new(1_000_000, 3_000_000))
    );
}

#[test]
fn a_caption_too_long_to_count_is_refused() {
    let mut session = session();
    apply(
        &mut session,
        &[place("over", "a", "film", 1_000_000, 3_000_000)],
    )
    .unwrap();
    let words = cutlass_model::WordColumns {
        start_time: vec![0],
        end_time: vec![400],
        text: vec!["word".to_owned()],
        ..Default::default()
    };
    let added = apply(
        &mut session,
        &[Request::AddCaption {
            source_id: "a".into(),
            track_id: "captions".into(),
            segment_id: "line".into(),
            material_id: "line-text".into(),
            words,
            span: Some(Box::new(TimeRange::new(1_500_000, i64::MAX))),
            face: String::new(),
            heard: None,
        }],
    );
    assert!(added.is_err(), "{added:?}");
}

/// JSON has no NaN: it is written as null, and the project then does not
/// open.
#[test]
fn a_clip_or_key_that_is_not_a_number_is_refused() {
    use cutlass_model::{CommonKeyframe, CommonKeyframeGroup};
    let mut session = session();
    let Request::Place { segment, .. } = place("over", "a", "film", 0, 1_000_000) else {
        unreachable!()
    };
    let keys = |value: f64| {
        vec![CommonKeyframeGroup {
            property_type: "KFTypeVolume".to_owned(),
            keyframe_list: vec![CommonKeyframe {
                values: vec![value],
                ..CommonKeyframe::default()
            }],
            ..CommonKeyframeGroup::default()
        }]
    };
    let spoil: [fn(&mut Segment); 5] = [
        |clip| clip.speed = f64::NAN,
        |clip| clip.volume = f64::INFINITY,
        |clip| clip.last_nonzero_volume = f64::NAN,
        |clip| clip.clip.transform.x = f64::NEG_INFINITY,
        |clip| clip.uniform_scale.value = f64::NAN,
    ];
    let mut spoiled: Vec<Segment> = spoil
        .iter()
        .map(|spoil| {
            let mut segment = (*segment).clone();
            spoil(&mut segment);
            segment
        })
        .collect();
    let mut keyed = (*segment).clone();
    keyed.common_keyframes = keys(f64::NAN);
    spoiled.push(keyed);
    for segment in spoiled {
        let told = format!("{segment:?}");
        let placed = apply(
            &mut session,
            &[Request::Place {
                track_id: "over".into(),
                segment: Box::new(segment),
            }],
        );
        assert!(placed.is_err(), "{told}");
    }
    apply(&mut session, &[place("over", "a", "film", 0, 1_000_000)]).unwrap();
    let set = |value: f64| Request::SetKeyframes {
        segment_id: "a".into(),
        keyframes: keys(value),
    };
    assert!(apply(&mut session, &[set(f64::INFINITY)]).is_err());
    apply(&mut session, &[set(0.5)]).unwrap();
}

#[test]
fn a_speed_curve_never_takes_the_id_of_another_material() {
    let mut session = session();
    apply(&mut session, &[place("over", "a", "film", 0, 1_000_000)]).unwrap();
    let point = |x, y| cutlass_model::SpeedPoint {
        x,
        y,
        rest: Default::default(),
    };
    let curve = |id: &str| Request::SetCurveSpeed {
        segment_id: "a".into(),
        speed_id: id.into(),
        points: vec![point(0.0, 1.0), point(1.0, 2.0)],
        ease: false,
    };
    let taken = apply(&mut session, &[curve("song")]);
    assert!(
        matches!(taken, Err(EditError::DuplicateMaterial { .. })),
        "{taken:?}"
    );
    apply(&mut session, &[curve("curve")]).unwrap();
}

#[test]
fn reversing_a_shape_makes_no_video_of_the_shapes_id() {
    let mut session = session();
    apply(
        &mut session,
        &[Request::AddShape {
            track_id: "shapes".into(),
            segment_id: "box".into(),
            material_id: "box-shape".into(),
            start: Micros(0),
            duration: Micros(1_000_000),
            kind: cutlass_model::ShapeKind::Rectangle,
        }],
    )
    .unwrap();
    let before = session.draft().clone();
    let reversed = apply(
        &mut session,
        &[Request::SetReverse {
            segment_id: "box".into(),
            reverse: true,
            path: "/nowhere/back.mp4".to_owned(),
        }],
    );
    assert!(matches!(reversed, Err(EditError::NotVideo)), "{reversed:?}");
    assert_eq!(session.draft(), &before);
}

#[test]
fn a_sound_taken_off_its_picture_stays_in_sync_when_the_picture_is_trimmed() {
    for magnet in [false, true] {
        let mut session = session();
        let row = if magnet { "main" } else { "over" };
        apply(
            &mut session,
            &[
                Request::SetMagnet { on: magnet },
                place(row, "a", "film", 0, 6_000_000),
                Request::ExtractAudio {
                    source_id: "a".into(),
                    track_id: "music".into(),
                    segment_id: "s".into(),
                    material_id: "s-sound".into(),
                },
            ],
        )
        .unwrap();
        let end = clip(session.draft(), "a").target.end().0;
        for request in [
            trim("a", TrimEdge::Start, 2_000_000),
            trim("a", TrimEdge::End, end - 3_000_000),
            trim("a", TrimEdge::End, end - 2_500_000),
        ] {
            apply(&mut session, std::slice::from_ref(&request)).unwrap();
            let (picture, sound) = (clip(session.draft(), "a"), clip(session.draft(), "s"));
            assert_eq!(sound.target, picture.target, "magnet {magnet}: {request:?}");
            assert_eq!(
                sound.source_range, picture.source_range,
                "magnet {magnet}: {request:?}"
            );
        }
    }
}

/// The volume keys of a sound taken off its picture sit on moments of the
/// sound, so a trim of the picture's front moves them with it.
#[test]
fn a_trim_keeps_the_keys_of_a_sound_taken_off_its_picture_on_their_moments() {
    for (magnet, backward) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut session = session();
        let row = if magnet { "main" } else { "over" };
        let key = |id: &str, name: &str| Request::KeyValues {
            segment_id: id.into(),
            offset: Micros(3_000_000),
            values: vec![(name.to_owned(), 0.5)],
        };
        apply(
            &mut session,
            &[
                Request::SetMagnet { on: magnet },
                place(row, "a", "film", 0, 6_000_000),
                Request::SetConstantSpeed {
                    segment_id: "a".into(),
                    speed: 1.5,
                },
                Request::SetReverse {
                    segment_id: "a".into(),
                    reverse: backward,
                    path: String::new(),
                },
                Request::ExtractAudio {
                    source_id: "a".into(),
                    track_id: "music".into(),
                    segment_id: "s".into(),
                    material_id: "s-sound".into(),
                },
                key("a", "KFTypeAlpha"),
                key("s", "KFTypeVolume"),
            ],
        )
        .unwrap();
        for request in [
            trim("a", TrimEdge::Start, 700_001),
            trim("a", TrimEdge::End, 3_000_000),
        ] {
            apply(&mut session, std::slice::from_ref(&request)).unwrap();
            let offset = |id: &str| {
                clip(session.draft(), id).common_keyframes[0].keyframe_list[0].time_offset
            };
            assert_eq!(offset("a"), Micros(3_000_000 - 700_001));
            assert_eq!(offset("s"), offset("a"), "{magnet} {backward} {request:?}");
        }
    }
}

#[test]
fn a_matte_does_not_reach_across_the_edge_of_a_compound() {
    for (grouped, left) in [("a", "b"), ("b", "a")] {
        let mut session = session();
        apply(
            &mut session,
            &[
                place("over", "a", "film", 0, 1_000_000),
                place("main", "b", "film", 0, 1_000_000),
                Request::SetMatte {
                    segment_id: "a".into(),
                    source_id: Some("b".into()),
                    mode: cutlass_model::MatteMode::Alpha,
                    invert: false,
                },
                Request::CreateCompound {
                    segment_ids: vec![grouped.into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                },
            ],
        )
        .unwrap();
        let draft = session.draft();
        let inside = draft.materials.drafts[0].draft.as_deref().unwrap();
        assert_eq!(clip(draft, left).matte, None);
        assert_eq!(clip(inside, grouped).matte, None);
    }
}

#[test]
fn a_matte_follows_a_clip_that_comes_out_of_a_compound_renamed() {
    let mut session = session();
    apply(
        &mut session,
        &[
            place("over", "a", "film", 0, 1_000_000),
            place("main", "b", "film", 0, 2_000_000),
            place("over", "c", "film", 1_000_000, 1_000_000),
            Request::SetMatte {
                segment_id: "b".into(),
                source_id: Some("a".into()),
                mode: cutlass_model::MatteMode::Alpha,
                invert: false,
            },
            Request::CreateCompound {
                segment_ids: vec!["a".into(), "b".into(), "c".into()],
                segment_id: "nest".into(),
                material_id: "inside".into(),
            },
            // Its id is used again while it is inside.
            place("main", "a", "film", 9_000_000, 1_000_000),
        ],
    )
    .unwrap();
    let mut cut = session.clone();
    apply(
        &mut session,
        &[Request::Ungroup {
            segment_id: "nest".into(),
        }],
    )
    .unwrap();
    let source = |session: &Session| {
        clip(session.draft(), "b")
            .matte
            .as_ref()
            .map(|matte| matte.source.as_str().to_owned())
    };
    assert_eq!(source(&session).as_deref(), Some("nest-a"));
    // Its source is not in the part the compound still shows.
    apply(
        &mut cut,
        &[
            trim("nest", TrimEdge::Start, 1_000_000),
            Request::Ungroup {
                segment_id: "nest".into(),
            },
        ],
    )
    .unwrap();
    assert_eq!(source(&cut), None);
}

#[test]
fn ungrouping_opens_each_row_on_its_side_of_the_main_row() {
    // On the main row: the filter's own row went when the compound was made.
    let mut session = session();
    apply(
        &mut session,
        &[
            place("main", "b", "film", 0, 2_000_000),
            Request::AddFilter {
                track_id: "looks".into(),
                segment_id: "look".into(),
                material_id: "look-filter".into(),
                start: Micros(0),
                duration: Micros(1_000_000),
                filter_id: "look/warm".to_owned(),
            },
            Request::CreateCompound {
                segment_ids: vec!["look".into(), "b".into()],
                segment_id: "nest".into(),
                material_id: "inside".into(),
            },
            Request::Ungroup {
                segment_id: "nest".into(),
            },
        ],
    )
    .unwrap();
    assert_sides(session.draft());

    // On an overlay: the clip from the main row has no room there now.
    let mut session = self::session();
    apply(
        &mut session,
        &[
            place("over", "a", "film", 0, 2_000_000),
            place("main", "b", "film", 0, 2_000_000),
            place("music", "s", "song", 0, 2_000_000),
            Request::CreateCompound {
                segment_ids: vec!["a".into(), "b".into(), "s".into()],
                segment_id: "nest".into(),
                material_id: "inside".into(),
            },
            place("main", "c", "film", 1_000_000, 2_000_000),
            Request::Ungroup {
                segment_id: "nest".into(),
            },
        ],
    )
    .unwrap();
    assert_sides(session.draft());
    let row = |id: &str| {
        session
            .draft()
            .tracks
            .iter()
            .position(|track| track.segments.iter().any(|clip| clip.id.as_str() == id))
            .unwrap()
    };
    assert!(row("a") < row("b") && row("b") < row("c"));
}

/// One main row, sound rows under it and every other row over it.
fn assert_sides(draft: &Draft) {
    let rows: Vec<_> = draft
        .tracks
        .iter()
        .map(|track| (track.id.as_str(), &track.kind, track.is_main()))
        .collect();
    assert_eq!(rows.iter().filter(|row| row.2).count(), 1, "{rows:?}");
    let main = rows.iter().position(|row| row.2).unwrap();
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(*row.1 == TrackType::Audio, index > main, "{rows:?}");
    }
}

#[test]
fn a_clip_a_compound_cuts_at_its_start_keeps_its_keys_on_their_moments() {
    let mut session = session();
    apply(
        &mut session,
        &[
            place("over", "a", "film", 0, 4_000_000),
            Request::KeyValues {
                segment_id: "a".into(),
                offset: Micros(3_000_000),
                values: vec![("KFTypeAlpha".to_owned(), 0.5)],
            },
            Request::CreateCompound {
                segment_ids: vec!["a".into()],
                segment_id: "nest".into(),
                material_id: "inside".into(),
            },
            trim("nest", TrimEdge::Start, 1_000_000),
            Request::Ungroup {
                segment_id: "nest".into(),
            },
        ],
    )
    .unwrap();
    let clip = clip(session.draft(), "a");
    assert_eq!(clip.target, TimeRange::new(1_000_000, 3_000_000));
    assert_eq!(
        clip.common_keyframes[0].keyframe_list[0].time_offset,
        Micros(2_000_000)
    );
}

#[test]
fn ungrouping_leaves_the_clips_that_followed_the_compound() {
    let mut session = session();
    apply(
        &mut session,
        &[
            place("over", "a", "film", 0, 2_000_000),
            place("music", "s", "song", 0, 2_000_000),
            Request::CreateCompound {
                segment_ids: vec!["a".into()],
                segment_id: "nest".into(),
                material_id: "inside".into(),
            },
            Request::Link {
                owner: "nest".into(),
                dependent: "s".into(),
            },
            Request::Ungroup {
                segment_id: "nest".into(),
            },
        ],
    )
    .unwrap();
    assert_eq!(
        clip(session.draft(), "s").target,
        TimeRange::new(0, 2_000_000)
    );
    assert!(
        session
            .draft()
            .relationships
            .iter()
            .all(|relationship| relationship.id_to_id.is_empty())
    );
}

#[test]
fn a_crop_that_is_not_a_number_is_refused() {
    let mut session = session();
    apply(&mut session, &[place("over", "a", "film", 0, 1_000_000)]).unwrap();
    let crop = cutlass_model::Crop {
        upper_left_x: f64::NAN,
        upper_right_x: 1.0,
        lower_right_x: 1.0,
        lower_left_y: 1.0,
        lower_right_y: 1.0,
        ..Default::default()
    };
    let cropped = apply(
        &mut session,
        &[Request::SetCrop {
            segment_id: "a".into(),
            crop,
        }],
    );
    assert!(cropped.is_err(), "{cropped:?}");
}

/// A saved compound has no crop for its whole picture, so one stored would
/// be gone when the project opens again.
#[test]
fn a_compound_cropped_to_its_whole_picture_is_not_cropped() {
    let mut session = session();
    apply(
        &mut session,
        &[
            place("over", "a", "film", 0, 1_000_000),
            Request::CreateCompound {
                segment_ids: vec!["a".into()],
                segment_id: "nest".into(),
                material_id: "inside".into(),
            },
            Request::SetFit {
                segment_id: "nest".into(),
                fit: cutlass_session::CanvasFit::Fill,
                focus: None,
            },
        ],
    )
    .unwrap();
    assert_eq!(
        session.draft().materials.drafts[0].crop,
        cutlass_model::Crop::default()
    );
}

#[test]
fn a_clip_placed_from_before_its_media_starts_is_refused() {
    let mut session = session();
    for source in [
        TimeRange::new(-1, 1_000_000),
        TimeRange::new(i64::MIN, 1_000_000),
        TimeRange::new(0, -1),
    ] {
        let mut segment = Segment::new("a", "film", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(source.clone());
        let placed = apply(
            &mut session,
            &[Request::Place {
                track_id: "over".into(),
                segment: Box::new(segment),
            }],
        );
        assert!(
            matches!(placed, Err(EditError::SourceBounds)),
            "{source:?}: {placed:?}"
        );
    }
}

#[test]
fn a_pasted_look_or_a_tilt_that_is_not_a_number_is_refused() {
    let mut session = session();
    apply(&mut session, &[place("over", "a", "film", 0, 1_000_000)]).unwrap();
    let clip = clip(session.draft(), "a").clone();
    let mut turned = clip.clip.clone();
    turned.rotation = f64::NAN;
    let mut tilted = clip.clip.clone();
    tilted.space.rotation_x = f64::INFINITY;
    for look in [turned, tilted.clone()] {
        let pasted = apply(
            &mut session,
            &[Request::PasteAttributes {
                segment_ids: vec!["a".into()],
                attributes: Box::new(cutlass_session::ClipAttributes {
                    clip: Some(look),
                    uniform_scale: None,
                    volume: None,
                }),
            }],
        );
        assert!(pasted.is_err(), "{pasted:?}");
    }
    let mut placed = clip;
    placed.id = "b".into();
    placed.target.start = Micros(5_000_000);
    placed.clip = tilted;
    let placed = apply(
        &mut session,
        &[Request::Place {
            track_id: "over".into(),
            segment: Box::new(placed),
        }],
    );
    assert!(placed.is_err(), "{placed:?}");
}

/// Two clips on one row that share a blend, as the copies of a clip do.
fn sharing_a_blend() -> Session {
    let mut session = session();
    let blend = cutlass_model::MaterialTransition {
        id: "blend".into(),
        duration: Micros(200_000),
        ..Default::default()
    };
    apply(
        &mut session,
        &[
            place("over", "a", "film", 0, 1_000_000),
            Request::SetTransition {
                segment_id: "a".into(),
                transition: Box::new(blend),
            },
        ],
    )
    .unwrap();
    let mut copy = clip(session.draft(), "a").clone();
    copy.id = "b".into();
    copy.target.start = Micros(2_000_000);
    let copy = Request::Place {
        track_id: "over".into(),
        segment: Box::new(copy),
    };
    apply(&mut session, &[copy]).unwrap();
    session
}

fn blend_of<'a>(session: &'a Session, id: &str) -> &'a cutlass_model::MaterialTransition {
    let refs = &clip(session.draft(), id).extra_material_refs;
    session
        .draft()
        .materials
        .transitions
        .iter()
        .find(|blend| refs.contains(&blend.id))
        .unwrap()
}

#[test]
fn a_copys_blend_stays_when_the_clips_own_is_changed_or_taken_off() {
    let mut session = sharing_a_blend();
    for id in ["blend", "other"] {
        let mut longer = blend_of(&session, "a").clone();
        longer.id = id.into();
        longer.duration = Micros(400_000);
        apply(
            &mut session,
            &[Request::SetTransition {
                segment_id: "a".into(),
                transition: Box::new(longer),
            }],
        )
        .unwrap();
        assert_eq!(blend_of(&session, "a").duration, Micros(400_000));
        assert_eq!(blend_of(&session, "b").duration, Micros(200_000));
    }

    let mut session = sharing_a_blend();
    let taken = Request::RemoveTransition {
        segment_id: "a".into(),
    };
    apply(&mut session, &[taken]).unwrap();
    assert!(clip(session.draft(), "a").extra_material_refs.is_empty());
    assert_eq!(blend_of(&session, "b").duration, Micros(200_000));
}

#[test]
fn a_split_clips_other_half_keeps_its_camera_tracking() {
    let mut session = session();
    let square = |time: i64, x: f64| {
        serde_json::json!({
            "time": time,
            "corners": [[x - 0.2, 0.2], [x + 0.2, 0.2], [x + 0.2, -0.2], [x - 0.2, -0.2]],
        })
    };
    let path = serde_json::json!({
        "mode": "object",
        "samples": [square(0, 0.0), square(1_000_000, 0.05), square(2_000_000, 0.1)],
    });
    apply(
        &mut session,
        &[
            place("over", "a", "film", 0, 2_000_000),
            Request::LockObject {
                segment_id: "a".into(),
                lock_id: "lock".into(),
                anchor: Micros(0),
                path: serde_json::from_value(path).unwrap(),
                picture: (1.0, 1.0),
                with: cutlass_model::LockWith::default(),
                canvas_id: "backdrop".into(),
            },
            Request::Split {
                segment_id: "a".into(),
                at: Micros(1_000_000),
                right_id: "b".into(),
            },
            Request::Unlock {
                segment_id: "b".into(),
            },
        ],
    )
    .unwrap();
    let draft = session.draft();
    assert!(
        !clip(draft, "b")
            .extra_material_refs
            .contains(&"lock".into())
    );
    assert!(
        clip(draft, "a")
            .extra_material_refs
            .contains(&"lock".into())
    );
    assert!(draft.materials.get("lock").is_some());
}

#[test]
fn a_still_that_starts_at_the_end_of_time_takes_other_media() {
    let mut session = session();
    let mut photo = MaterialVideo::new("photo");
    photo.kind = "photo".to_owned();
    photo.path = "/nowhere/photo.png".to_owned();
    let mut still = Segment::new("a", "photo", TimeRange::new(0, 1_000_000));
    still.source_range = Some(TimeRange::new(i64::MAX, 1_000_000));
    apply(
        &mut session,
        &[
            Request::Import {
                medium: cutlass_session::ImportedMedium::Video(Box::new(photo)),
            },
            Request::Place {
                track_id: "over".into(),
                segment: Box::new(still),
            },
            Request::ReplaceMedia {
                segment_id: "a".into(),
                material_id: "film".into(),
                keep: cutlass_session::ReplaceKeep::default(),
            },
        ],
    )
    .unwrap();
    let source = clip(session.draft(), "a").source_range.clone();
    assert_eq!(source, Some(TimeRange::new(0, 1_000_000)));
}

#[test]
fn holding_a_frame_of_a_colour_makes_no_video_of_the_colours_id() {
    let mut session = session();
    let colour = Request::AddColor {
        track_id: "main".into(),
        segment_id: "a".into(),
        material_id: "colour".into(),
        start: Micros(0),
        duration: Micros(1_000_000),
        color: "#ffffff".to_owned(),
    };
    apply(&mut session, &[colour]).unwrap();
    let held = Request::SetFreeze {
        segment_id: "a".into(),
        freeze: Some(cutlass_model::FreezeInfo::default()),
    };
    assert_eq!(apply(&mut session, &[held]), Err(EditError::NotVideo));
}

/// It takes materials as they are, unchecked, so only this program makes
/// one: no agent or file can send it, and it never writes over a material.
#[test]
fn putting_materials_back_is_not_read_from_json_and_replaces_nothing() {
    let restore = |materials: &cutlass_model::Materials| Request::RestoreMaterials {
        materials: Box::new(materials.clone()),
    };
    for sent in [
        r#"{"op":"restore_materials","materials":{}}"#,
        r#"{"op":"RestoreMaterials","materials":{}}"#,
    ] {
        assert!(serde_json::from_str::<Request>(sent).is_err(), "{sent}");
    }
    let mut session = session();
    let before = session.draft().clone();
    assert!(serde_json::to_string(&restore(&before.materials)).is_err());
    let taken = apply(&mut session, &[restore(&before.materials)]);
    assert!(
        matches!(taken, Err(EditError::DuplicateMaterial { .. })),
        "{taken:?}"
    );
    assert_eq!(session.draft(), &before);
}

/// Each level takes a clip that is there into a compound of its own.
fn nest(session: &mut Session, levels: usize) -> Result<(), EditError> {
    for _ in 0..levels {
        let n = session.revision();
        let mut clips = session.draft().tracks.iter().flat_map(|row| &row.segments);
        let clip = clips.next().unwrap().id.clone();
        apply(
            session,
            &[Request::CreateCompound {
                segment_ids: vec![clip],
                segment_id: format!("c{n}").as_str().into(),
                material_id: format!("d{n}").as_str().into(),
            }],
        )?;
    }
    Ok(())
}

#[test]
fn compounds_go_only_as_deep_as_a_project_file_reads_back() {
    let mut session = session();
    let film = place("main", "a", "film", 0, 1_000_000);
    let key = |time| cutlass_model::CommonKeyframe {
        time_offset: Micros(time),
        values: vec![0.5],
        ..cutlass_model::CommonKeyframe::default()
    };
    let keys = Request::SetKeyframes {
        segment_id: "a".into(),
        keyframes: vec![cutlass_model::CommonKeyframeGroup {
            property_type: "KFTypeAlpha".into(),
            keyframe_list: vec![key(0), key(500_000)],
            ..cutlass_model::CommonKeyframeGroup::default()
        }],
    };
    apply(&mut session, &[film, keys]).unwrap();
    nest(&mut session, 16).unwrap();
    assert_eq!(nest(&mut session, 1), Err(EditError::CompoundDepth));
    // Room is left for the files that hold a draft a few levels down.
    let mut kept = serde_json::to_value(session.draft()).unwrap();
    for _ in 0..12 {
        kept = serde_json::json!([kept]);
    }
    let kept = serde_json::to_string(&kept).unwrap();
    assert!(serde_json::from_str::<serde_json::Value>(&kept).is_ok());

    // A project made deeper by an older build is edited as before.
    let mut deep = session.draft().clone();
    for n in 0..5 {
        let mut outer = Draft::empty("D");
        let clip = Segment::new("o", "deep", TimeRange::new(0, 1_000_000));
        outer.tracks[0].segments.push(clip);
        let inside = cutlass_model::MaterialDraft::compound("deep".into(), "Compound clip", deep);
        outer.materials.drafts.push(inside);
        outer.name = n.to_string();
        deep = outer;
    }
    let mut session = Session::open(deep);
    let split = Request::Split {
        segment_id: "o".into(),
        at: Micros(400_000),
        right_id: "p".into(),
    };
    apply(&mut session, &[split]).unwrap();
    assert_eq!(nest(&mut session, 1), Err(EditError::CompoundDepth));
}

/// Each material was found by copying the whole library, twice.
#[test]
fn ungrouping_many_clips_takes_no_longer_than_making_them_one() {
    let mut draft = Draft::empty("D");
    let count = 1_200;
    for n in 0..count {
        let id = format!("m{n}");
        let mut film = MaterialVideo::new(id.as_str());
        film.kind = "video".to_owned();
        film.duration = Micros(1_000_000);
        draft.materials.videos.push(film);
        let mut clip = Segment::new(
            format!("s{n}").as_str(),
            id.as_str(),
            TimeRange::new(n * 100_000, 100_000),
        );
        clip.source_range = Some(TimeRange::new(0, 100_000));
        draft.tracks[0].segments.push(clip);
    }
    let mut session = Session::open(draft);
    let all = (0..count)
        .map(|n| format!("s{n}").as_str().into())
        .collect();
    let started = std::time::Instant::now();
    apply(
        &mut session,
        &[Request::CreateCompound {
            segment_ids: all,
            segment_id: "nest".into(),
            material_id: "inside".into(),
        }],
    )
    .unwrap();
    let made = started.elapsed();
    let started = std::time::Instant::now();
    let ungroup = Request::Ungroup {
        segment_id: "nest".into(),
    };
    apply(&mut session, &[ungroup]).unwrap();
    let ungrouped = started.elapsed();
    assert_eq!(session.draft().tracks[0].segments.len(), count as usize);
    assert!(
        ungrouped < made * 8 + std::time::Duration::from_millis(500),
        "{ungrouped:?} to ungroup, {made:?} to group"
    );
}

#[test]
fn a_material_with_no_id_a_length_below_zero_or_a_blend_of_days_is_refused() {
    let mut session = session();
    let film = || place("main", "a", "film", 0, 1_000_000);
    apply(&mut session, &[film()]).unwrap();
    let before = session.draft().clone();
    let ask = |json: &str| serde_json::from_str::<Request>(json).unwrap();
    for (request, refused) in [
        (
            ask(
                r#"{"op":"add_text","track_id":"text","segment_id":"t","material_id":"","start":0,"duration":1000000,"content":"hi","face":"Inter[opsz,wght].ttf"}"#,
            ),
            EditError::MissingMaterial,
        ),
        (
            ask(
                r#"{"op":"import","medium":{"video":{"id":"n","type":"video","path":"/n","duration":-1}}}"#,
            ),
            EditError::SourceBounds,
        ),
        (
            ask(
                r#"{"op":"set_transition","segment_id":"a","transition":{"id":"b","duration":9000000000000000}}"#,
            ),
            EditError::TooLong,
        ),
    ] {
        assert_eq!(
            apply(&mut session, std::slice::from_ref(&request)),
            Err(refused)
        );
        assert_eq!(session.draft(), &before);
    }
}
