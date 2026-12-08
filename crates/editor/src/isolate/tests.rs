use cutlass_model::{MaterialVideo, SpeedPoint, TrackType};
use cutlass_session::{Request, Session};

use super::*;

/// A session with picture clip `a` on the main track for 2 s, playing 2 s of its
/// file from 0.5 s at half volume, and a sound row busy under it.
fn open() -> Session {
    let mut draft = Draft::empty("D");
    draft.tracks[0].id = TrackId::new("main");
    let mut video = MaterialVideo::new("film");
    video.path = "/film.mp4".to_owned();
    video.duration = Micros(5_000_000);
    draft.materials.videos.push(video);
    draft.materials.audios.push(MaterialAudio {
        id: MaterialId::new("song"),
        path: "/song.wav".to_owned(),
        duration: Micros(5_000_000),
        ..MaterialAudio::default()
    });
    let mut session = Session::open(draft);
    let mut clip = Segment::new("a", "film", TimeRange::new(1_000_000, 2_000_000));
    clip.source_range = Some(TimeRange::new(500_000, 2_000_000));
    clip.volume = 0.5;
    let mut busy = Segment::new("busy", "song", TimeRange::new(0, 4_000_000));
    busy.source_range = Some(TimeRange::new(0, 4_000_000));
    session
        .apply(
            0,
            &[
                Request::Place {
                    track_id: TrackId::new("main"),
                    segment: Box::new(clip),
                },
                Request::InsertTrack {
                    track_id: TrackId::new("music"),
                    kind: TrackType::Audio,
                },
                Request::Place {
                    track_id: TrackId::new("music"),
                    segment: Box::new(busy),
                },
            ],
        )
        .unwrap();
    session
}

fn sounds(rest: bool) -> IsolatedSounds {
    IsolatedSounds {
        name: "Talk".to_owned(),
        voice: "Resources/audio_separated/v.wav".to_owned(),
        rest: rest.then(|| "Resources/audio_separated/r.wav".to_owned()),
        duration: Micros(2_000_000),
    }
}

fn fresh() -> impl FnMut(&str) -> String {
    let mut next = 0;
    move |prefix| {
        next += 1;
        format!("{prefix}-{next}")
    }
}

fn find<'a>(draft: &'a Draft, id: &str) -> (&'a TrackId, &'a Segment) {
    draft
        .tracks
        .iter()
        .find_map(|track| {
            track
                .segments
                .iter()
                .find(|segment| segment.id.as_str() == id)
                .map(|segment| (&track.id, segment))
        })
        .unwrap()
}

#[test]
fn the_voice_and_the_rest_go_on_rows_of_their_own_in_one_undo_step() {
    let mut session = open();
    let before = session.draft().clone();
    let requests = isolate_requests(
        session.draft(),
        &SegmentId::new("a"),
        &sounds(true),
        &mut fresh(),
    )
    .unwrap();
    session.apply(1, &requests).unwrap();
    let draft = session.draft();
    let new: Vec<&Segment> = draft
        .tracks
        .iter()
        .filter(|track| track.kind == TrackType::Audio && track.id.as_str() != "music")
        .flat_map(|track| &track.segments)
        .collect();
    assert_eq!(new.len(), 2);
    let rows: Vec<&TrackId> = new
        .iter()
        .map(|segment| find(draft, segment.id.as_str()).0)
        .collect();
    assert_ne!(rows[0], rows[1]);
    for segment in &new {
        assert_eq!(segment.target, find(draft, "a").1.target);
        assert_eq!(segment.source_range, Some(TimeRange::new(0, 2_000_000)));
        assert_eq!(segment.volume, 0.5);
    }
    let paths: Vec<&str> = draft
        .materials
        .audios
        .iter()
        .map(|audio| audio.path.as_str())
        .filter(|path| path.starts_with("Resources"))
        .collect();
    assert_eq!(
        paths,
        [
            "Resources/audio_separated/v.wav",
            "Resources/audio_separated/r.wav"
        ]
    );
    let names: Vec<Option<&str>> = draft
        .materials
        .audios
        .iter()
        .filter(|audio| audio.path.starts_with("Resources"))
        .map(MaterialAudio::name)
        .collect();
    assert_eq!(names, [Some("Talk voice"), Some("Talk rest")]);
    // The clip is silent, and its new clips follow it.
    assert_eq!(find(draft, "a").1.volume, 0.0);
    let linked = draft
        .relationships
        .iter()
        .filter(|item| item.kind == "linkage")
        .flat_map(|item| &item.id_to_id)
        .filter(|pair| pair.owner.as_str() == "a")
        .count();
    assert_eq!(linked, 2);
    session.undo().unwrap();
    assert_eq!(session.draft(), &before);
}

#[test]
fn the_voice_alone_takes_a_free_row() {
    let mut session = open();
    let requests = isolate_requests(
        session.draft(),
        &SegmentId::new("a"),
        &sounds(false),
        &mut fresh(),
    )
    .unwrap();
    // The busy row is not free; a row is made.
    assert!(
        requests
            .iter()
            .any(|request| matches!(request, Request::InsertTrack { .. }))
    );
    session.apply(1, &requests).unwrap();
    assert_eq!(session.draft().materials.audios.len(), 2);
}

#[test]
fn a_clip_on_a_speed_curve_or_not_on_the_timeline_is_refused() {
    let mut session = open();
    assert_eq!(
        isolable(session.draft(), &SegmentId::new("gone")),
        Err(IsolateRefusal("the clip is not on the timeline"))
    );
    session
        .apply(
            1,
            &[Request::SetCurveSpeed {
                segment_id: SegmentId::new("a"),
                speed_id: MaterialId::new("curve"),
                points: vec![SpeedPoint::new(0.0, 1.0), SpeedPoint::new(1.0, 2.0)],
                ease: false,
            }],
        )
        .unwrap();
    let refused = isolate_requests(
        session.draft(),
        &SegmentId::new("a"),
        &sounds(true),
        &mut fresh(),
    );
    assert!(refused.unwrap_err().0.contains("speed curve"));
}

/// The volume keys on `segment`: each one's time and value.
fn keyed(segment: &Segment) -> Vec<(i64, f64)> {
    segment
        .common_keyframes
        .iter()
        .filter(|group| group.property_type == VOLUME_KEY)
        .flat_map(|group| &group.keyframe_list)
        .map(|key| (key.time_offset.0, key.values[0]))
        .collect()
}

#[test]
fn a_clip_with_volume_keys_goes_silent_and_its_voice_takes_the_keys() {
    let mut session = open();
    let key = |offset: i64, volume: f64| Request::KeyValues {
        segment_id: SegmentId::new("a"),
        offset: Micros(offset),
        values: vec![(VOLUME_KEY.to_owned(), volume)],
    };
    session
        .apply(
            1,
            &[
                key(0, 0.25),
                key(1_000_000, 1.5),
                Request::AddKeyframe {
                    segment_id: SegmentId::new("a"),
                    offset: Micros(0),
                    properties: vec!["KFTypeAlpha".to_owned()],
                },
            ],
        )
        .unwrap();
    let before = session.draft().clone();
    let other_keys = find(&before, "a").1.common_keyframes.len() - 1;
    assert!(other_keys > 0);
    let requests = isolate_requests(
        session.draft(),
        &SegmentId::new("a"),
        &sounds(true),
        &mut fresh(),
    )
    .unwrap();
    session.apply(2, &requests).unwrap();
    let draft = session.draft();
    // A volume key would play over the stored 0: none is left on the clip,
    // and the keys that are not its volume stay.
    let source = find(draft, "a").1;
    assert_eq!(source.volume, 0.0);
    assert!(keyed(source).is_empty());
    assert_eq!(source.common_keyframes.len(), other_keys);
    let new: Vec<&Segment> = draft
        .tracks
        .iter()
        .filter(|track| track.kind == TrackType::Audio && track.id.as_str() != "music")
        .flat_map(|track| &track.segments)
        .collect();
    assert_eq!(new.len(), 2);
    for segment in new {
        assert_eq!(keyed(segment), [(0, 0.25), (1_000_000, 1.5)]);
    }
    session.undo().unwrap();
    assert_eq!(session.draft(), &before);
}

#[test]
fn sounds_in_the_project_are_stored_from_its_folder_and_named_by_the_clip() {
    let root = std::env::temp_dir().join(format!("cutlass-isolate-{}", std::process::id()));
    let folder = root.join("Resources").join("audio_separated");
    std::fs::create_dir_all(&folder).unwrap();
    let voice = folder.join("v.wav");
    std::fs::write(&voice, b"v").unwrap();
    let outside = std::env::temp_dir().join(format!("cutlass-rest-{}.wav", std::process::id()));
    std::fs::write(&outside, b"r").unwrap();
    // Clip `a` plays /film.mp4: named by its file, it loses the extension.
    // Inside the project the sound is stored from the project's folder,
    // outside it whole.
    let mut session = open();
    let clip = SegmentId::new("a");
    let sounds = IsolatedSounds::for_clip(
        session.draft(),
        &root,
        &clip,
        Path::new("/film.mp4"),
        &voice,
        Some(&outside),
        Micros(7),
    );
    assert_eq!(sounds.name, "film");
    assert_eq!(sounds.voice, "Resources/audio_separated/v.wav");
    assert_eq!(sounds.rest.as_deref(), outside.to_str());
    assert_eq!(sounds.duration, Micros(7));
    // A sound with a name of its own keeps it whole, dots and all.
    let mut named = MaterialAudio {
        id: MaterialId::new("take"),
        path: "/takes/1.wav".to_owned(),
        duration: Micros(5_000_000),
        ..MaterialAudio::default()
    };
    named.set_name("My talk.v2");
    let mut placed = Segment::new("b", "take", TimeRange::new(4_000_000, 1_000_000));
    placed.source_range = Some(TimeRange::new(0, 1_000_000));
    session
        .apply(
            1,
            &[
                Request::Import {
                    medium: ImportedMedium::Audio(Box::new(named)),
                },
                Request::Place {
                    track_id: TrackId::new("music"),
                    segment: Box::new(placed),
                },
            ],
        )
        .unwrap();
    let renamed = IsolatedSounds::for_clip(
        session.draft(),
        &root,
        &SegmentId::new("b"),
        Path::new("/takes/1.wav"),
        &voice,
        None,
        Micros(7),
    );
    assert_eq!(renamed.name, "My talk.v2");
    assert_eq!(renamed.rest, None);
    std::fs::remove_dir_all(&root).unwrap();
    std::fs::remove_file(&outside).unwrap();
}
