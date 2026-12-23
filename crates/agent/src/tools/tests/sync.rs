//! `sync.start`, `sync.poll`, the angles `draft.query` lists, and the
//! multi-camera skill's own examples.

use cutlass_model::{
    Draft, MaterialAudio, MaterialVideo, Micros, Segment, TimeRange, Track, TrackFlag, TrackType,
};
use cutlass_session::{AngleClip, NewAngle, Request, SegmentId, TrackId};

use super::super::{Invocation, ToolError};
use super::{Gate, Temp, TestRegistry, open_draft};
use crate::sync_tool::{MOST_SYNC_CLIPS, Synced, SyncedClip};

const SECOND: i64 = 1_000_000;

fn clip(id: &str, material: &str, start: i64, seconds: i64) -> Segment {
    let mut clip = Segment::new(
        id,
        material,
        TimeRange::new(start * SECOND, seconds * SECOND),
    );
    clip.source_range = Some(TimeRange::new(0, seconds * SECOND));
    clip
}

/// Camera `a` on the main row for 10 seconds, camera `b` over it for 8,
/// and the recorder `music-1` for 9.
pub(super) fn cameras() -> Draft {
    let mut draft = Draft::empty("D");
    draft.tracks[0].id = TrackId::new("main");
    for id in ["m-a", "m-b"] {
        draft.materials.videos.push(MaterialVideo {
            id: id.into(),
            kind: "video".to_owned(),
            path: format!("/media/{id}.mp4"),
            width: 1920,
            height: 1080,
            duration: Micros(20 * SECOND),
            has_audio: true,
            ..MaterialVideo::default()
        });
    }
    draft.materials.audios.push(MaterialAudio {
        id: "m-music".into(),
        path: "/media/song.m4a".to_owned(),
        duration: Micros(20 * SECOND),
        ..MaterialAudio::default()
    });
    draft.tracks[0].segments = vec![clip("a", "m-a", 0, 10)];
    let mut over = Track::main("over");
    over.flag = TrackFlag::SubVideo;
    over.segments = vec![clip("b", "m-b", 0, 8)];
    draft.tracks.insert(0, over);
    let mut sound = Track::main("sound");
    sound.kind = TrackType::Audio;
    sound.segments = vec![clip("music-1", "m-music", 0, 9)];
    draft.tracks.push(sound);
    draft
}

fn angle(id: &str, name: &str, clip: &str, start: i64, confidence: Option<f64>) -> NewAngle {
    NewAngle {
        id: id.to_owned(),
        name: name.to_owned(),
        clips: vec![AngleClip {
            segment_id: clip.into(),
            start: Micros(start),
        }],
        sync: "sound".to_owned(),
        confidence,
        drift_ppm: None,
    }
}

/// What a host that heard the three clips says.
fn found() -> Synced {
    let clip = |id: &str, start_us, method: &str, confidence, drift_ppm, sure| SyncedClip {
        segment_id: id.into(),
        start_us,
        method: method.to_owned(),
        confidence,
        drift_ppm,
        sure,
        reason: format!("why {id}"),
    };
    Synced {
        reference: "a".into(),
        clips: vec![
            clip("a", 0, "reference", None, None, true),
            clip("b", SECOND, "sound", Some(0.944), Some(12.34), true),
            clip("music-1", 500_000, "created", Some(0.2), None, false),
        ],
        left_out: vec![("photo".into(), "it is a photo".to_owned())],
        angles: vec![
            angle("angle-1", "Camera 1", "a", 0, None),
            angle("angle-2", "Camera 2", "b", SECOND, Some(0.944)),
            angle("angle-3", "Sound 3", "music-1", 500_000, Some(0.2)),
        ],
        sound: Some("angle-3".to_owned()),
        moves: vec![Request::Move {
            segment_id: "b".into(),
            track_id: TrackId::new("over"),
            start: Micros(SECOND),
        }],
        not_moved: vec![("music-1".into(), "its place is a guess".to_owned())],
        trimmed: vec![("b".into(), 250_000)],
    }
}

fn call(registry: &mut TestRegistry, tool: &str, arguments: &str) -> Result<String, String> {
    registry
        .parse(tool, arguments)
        .and_then(|call| registry.invoke(call))
        .map_err(|error| error.to_string())
}

fn started(registry: &mut TestRegistry) {
    let answer = call(registry, "sync.start", r#"{"clips":["a","b","music-1"]}"#).unwrap();
    assert_eq!(
        answer,
        format!(
            "job=sync-1 revision={}",
            registry.draft.session().revision()
        )
    );
}

/// The JSON after `name=` on a line of `answer`.
fn field<T: serde::de::DeserializeOwned>(answer: &str, name: &str) -> T {
    let line = answer
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .unwrap_or_else(|| panic!("no {name}= in {answer}"));
    serde_json::from_str(line).unwrap()
}

#[test]
fn sync_start_reads_two_or_more_clips_and_refuses_the_rest() {
    let temp = Temp::new();
    let mut registry = open_draft(&temp, Gate::refuse(), cameras());
    let parsed = registry
        .parse("sync.start", r#"{"clips":["a","b","a"]}"#)
        .unwrap();
    let Invocation::SyncStart(ask) = parsed else {
        panic!("{parsed:?}");
    };
    // A clip named twice counts once.
    assert_eq!(ask.clips, ["a", "b"].map(SegmentId::new));
    for few in [
        r#"{"clips":[]}"#,
        r#"{"clips":["a"]}"#,
        r#"{"clips":["a","a"]}"#,
    ] {
        let refused = call(&mut registry, "sync.start", few).unwrap_err();
        assert!(refused.contains("two or more clips"), "{few}: {refused}");
    }
    let many: Vec<String> = (0..=MOST_SYNC_CLIPS).map(|n| format!("c{n}")).collect();
    let many = serde_json::json!({ "clips": many }).to_string();
    let refused = call(&mut registry, "sync.start", &many).unwrap_err();
    assert!(
        refused.contains("up to 64 clips at a time, and 65 were given"),
        "{refused}"
    );
    for bad in [
        "",
        "a b",
        "[]",
        r#"{"clips":"a"}"#,
        r#"{"clips":[1,2]}"#,
        r#"{"clip":["a","b"]}"#,
        r#"{"clips":["a","b"],"apply":true}"#,
    ] {
        assert!(
            matches!(
                registry.parse("sync.start", bad),
                Err(ToolError::BadArguments(_))
            ),
            "{bad}"
        );
    }
    assert!(registry.parse("sync.poll", "").is_err());
    let unknown = call(&mut registry, "sync.start", r#"{"clips":["a","gone"]}"#).unwrap_err();
    assert!(
        unknown.contains("sync.start: no clip has the id gone"),
        "{unknown}"
    );
    // None of these reached the host.
    assert!(registry.speech.line_up_asked.is_empty());
}

#[test]
fn a_sync_is_pending_then_says_where_every_clip_starts_and_changes_nothing() {
    let temp = Temp::new();
    let mut registry = open_draft(&temp, Gate::refuse(), cameras());
    let before = registry.draft.session().draft().clone();
    started(&mut registry);
    assert_eq!(registry.speech.line_up_asked.len(), 1);
    assert_eq!(
        call(&mut registry, "sync.poll", "sync-1"),
        Ok("pending".to_owned())
    );
    registry.speech.lined_up = Ok(Some(found()));
    // A host that builds a registry a call hands the jobs on.
    let jobs = registry.take_sync_jobs();
    assert!(call(&mut registry, "sync.poll", "sync-1").is_err());
    registry.set_sync_jobs(jobs);
    let answer = call(&mut registry, "sync.poll", "sync-1").unwrap();
    let lines: Vec<&str> = answer.lines().collect();
    let revision = registry.draft.session().revision();
    assert_eq!(lines[0], format!("revision={revision} reference=a"));
    assert_eq!(
        lines[1..5],
        [
            "clip=a start=0 method=reference sure=yes reason=why a",
            "clip=b start=1000000 method=sound confidence=0.94 drift_ppm=12.3 sure=yes reason=why b",
            "clip=music-1 start=500000 method=created confidence=0.20 sure=guess reason=why music-1",
            "left_out=photo reason=it is a photo",
        ]
    );
    assert_eq!(lines[6], "sound=angle-3");
    assert!(
        lines[8].starts_with("trimmed=b by=250000 reason="),
        "{answer}"
    );
    assert_eq!(lines[9], "not_moved=music-1 reason=its place is a guess");
    // A finished one can be read again.
    assert_eq!(call(&mut registry, "sync.poll", "sync-1").unwrap(), answer);
    assert_eq!(registry.draft.session().draft(), &before);
    assert_eq!(registry.draft.session().revision(), revision);

    // Either answer goes straight into draft.apply.
    let angles: serde_json::Value = field(&answer, "angles");
    let moves: serde_json::Value = field(&answer, "moves");
    let make = serde_json::json!([{
        "op": "create_multicam", "segment_id": "cam-1", "material_id": "cam-1-draft",
        "angles": angles, "sound": "angle-3",
    }]);
    for requests in [moves, make] {
        let input = serde_json::json!({ "expected_revision": revision, "requests": requests,
            "dry_run": true });
        call(&mut registry, "draft.apply", &input.to_string()).unwrap();
    }
}

#[test]
fn a_sync_goes_stale_when_the_draft_moves() {
    let temp = Temp::new();
    for ready in [None, Some(found())] {
        let mut registry = open_draft(&temp, Gate::refuse(), cameras());
        started(&mut registry);
        registry.speech.lined_up = Ok(ready);
        let revision = registry.draft.session().revision();
        let input = serde_json::json!({ "expected_revision": revision, "requests": [
            {"op":"remove","segment_id":"b"}] });
        call(&mut registry, "draft.apply", &input.to_string()).unwrap();
        assert_eq!(
            call(&mut registry, "sync.poll", "sync-1"),
            Ok("stale".to_owned())
        );
        assert_eq!(
            call(&mut registry, "sync.poll", "sync-1"),
            Err("unknown sync job sync-1".to_owned())
        );
    }
}

#[test]
fn a_stopped_sync_and_a_host_that_cannot_are_said() {
    let temp = Temp::new();
    let mut registry = open_draft(&temp, Gate::refuse(), cameras());
    assert!(matches!(
        registry.invoke(Invocation::SyncPoll {
            job_id: "sync-9".to_owned()
        }),
        Err(ToolError::SyncUnknown { job_id }) if job_id == "sync-9"
    ));
    registry.speech.line_up = Err("the file of a.mp4 is missing".to_owned());
    let refused = call(&mut registry, "sync.start", r#"{"clips":["a","b"]}"#).unwrap_err();
    assert!(
        refused.contains("the file of a.mp4 is missing"),
        "{refused}"
    );
    assert!(registry.take_sync_jobs().is_empty());

    registry.speech.line_up = Ok("sync-1".to_owned());
    started(&mut registry);
    registry.speech.lined_up = Err("the sync was stopped".to_owned());
    let stopped = call(&mut registry, "sync.poll", "sync-1").unwrap_err();
    assert!(stopped.contains("the sync was stopped"), "{stopped}");
    // It is over: the id is not kept.
    assert!(registry.take_sync_jobs().is_empty());
}

#[test]
fn a_sync_that_makes_no_multicam_still_gives_the_moves() {
    let temp = Temp::new();
    let mut registry = open_draft(&temp, Gate::refuse(), cameras());
    started(&mut registry);
    registry.speech.lined_up = Ok(Some(Synced {
        angles: Vec::new(),
        sound: None,
        moves: Vec::new(),
        ..found()
    }));
    let answer = call(&mut registry, "sync.poll", "sync-1").unwrap();
    assert!(!answer.contains("angles="), "{answer}");
    assert!(!answer.contains("sound="), "{answer}");
    assert!(answer.contains("\nmoves=[]"), "{answer}");
}

#[test]
fn the_query_lists_the_angles_and_what_each_cut_shows() {
    let temp = Temp::new();
    let mut registry = open_draft(&temp, Gate::refuse(), cameras());
    let plain = call(&mut registry, "draft.query", "track main").unwrap();
    assert!(plain.ends_with(" a@0+10000000"), "{plain}");
    let input = serde_json::json!({ "expected_revision": registry.draft.session().revision(),
        "requests": [
            {"op":"create_multicam","segment_id":"cam","material_id":"cam-draft",
             "angles": found().angles, "sound": "angle-3"},
            {"op":"rename_angle","segment_id":"cam","angle":"angle-2","name":"Guest \"B\"\nangle=x"},
            {"op":"cut_angles","segment_id":"cam","cuts":[
                {"at":2_000_000,"angle":"angle-2","segment_id":"cut-2"},
                {"at":4_000_000,"angle":"angle-1","segment_id":"cut-3"}]},
        ] });
    call(&mut registry, "draft.apply", &input.to_string()).unwrap();

    let track = call(&mut registry, "draft.query", "track main").unwrap();
    assert!(
        track.ends_with(
            " cam@0+2000000[angle=angle-1] cut-2@2000000+2000000[angle=angle-2] \
             cut-3@4000000+6000000[angle=angle-1]"
        ),
        "{track}"
    );
    let range = call(&mut registry, "draft.query", "range 2500000 3000000").unwrap();
    assert!(
        range.ends_with(" cut-2@2000000+2000000:main[angle=angle-2]"),
        "{range}"
    );
    let cut = call(&mut registry, "draft.query", "segment cut-2").unwrap();
    let lines: Vec<&str> = cut.lines().collect();
    assert_eq!(
        lines[1..5],
        [
            "multicam shows=angle-2 sound=angle-3 follow=false angles=3",
            "angle=angle-1 name=\"Camera 1\" has=picture+sound plays=0+10000000 lined_up_by=sound",
            // A name cannot start a line of its own.
            "angle=angle-2 name=\"Guest \\\"B\\\" angle=x\" has=picture+sound \
             plays=1000000+8000000 lined_up_by=sound confidence=0.94",
            "angle=angle-3 name=\"Sound 3\" has=sound plays=500000+9000000 lined_up_by=sound \
             confidence=0.20",
        ]
    );
    // Brief: the draft inside is not written out.
    assert!(cut.contains("\ndrafts="), "{cut}");
    assert!(!cut.contains("/media/"), "{cut}");
    assert!(cut.len() < 1_500, "{} letters: {cut}", cut.len());

    // A camera muted for a recorder is marked, and turned up when asked for.
    let muted = |registry: &mut TestRegistry| {
        let cut = call(registry, "draft.query", "segment cut-2").unwrap();
        cut.contains("has=picture+sound volume=0 plays=0")
    };
    assert!(!muted(&mut registry));
    let track = |registry: &TestRegistry| {
        let draft = registry.draft.session().draft();
        let inside = draft.materials.drafts[0].draft.clone().unwrap();
        let mut rows = inside.tracks.iter();
        let row = rows.position(|row| row.name == "Camera 1").unwrap();
        (inside, row)
    };
    let (mut inside, row) = track(&registry);
    inside.tracks[row].segments[0].volume = 0.0;
    let input = serde_json::json!({ "expected_revision": registry.draft.session().revision(),
        "requests": [{"op":"set_inside","material_id":"cam-draft","inside":inside}] });
    call(&mut registry, "draft.apply", &input.to_string()).unwrap();
    assert!(muted(&mut registry));
    let input = serde_json::json!({ "expected_revision": registry.draft.session().revision(),
        "requests": [{"op":"set_multicam_sound","segment_id":"cam","angle":"angle-1"}] });
    call(&mut registry, "draft.apply", &input.to_string()).unwrap();
    assert!(!muted(&mut registry));

    // Sped up, the times are the timeline's; in reverse they are inside.
    let input = serde_json::json!({ "expected_revision": registry.draft.session().revision(),
        "requests": [
            {"op":"set_multicam_sound","segment_id":"cut-2","follow":true},
            {"op":"set_constant_speed","segment_id":"cut-3","speed":2.0},
            {"op":"set_reverse","segment_id":"cam","reverse":true,"path":""},
        ] });
    call(&mut registry, "draft.apply", &input.to_string()).unwrap();
    let cut = call(&mut registry, "draft.query", "segment cut-2").unwrap();
    assert!(cut.contains("sound=angle-2 follow=true"), "{cut}");
    let sped = call(&mut registry, "draft.query", "segment cut-3").unwrap();
    // It shows 4 seconds in at 4 seconds, so what is inside from 0 to 10
    // seconds plays from 2 to 7.
    assert!(sped.contains(" plays=2000000+5000000 "), "{sped}");
    let back = call(&mut registry, "draft.query", "segment cam").unwrap();
    assert!(back.contains(" inside=0+10000000 "), "{back}");
}

#[test]
fn the_skill_loads_and_its_examples_apply_in_order() {
    let temp = Temp::new();
    let mut registry = open_draft(&temp, Gate::refuse(), cameras());
    let skill = call(&mut registry, "skill.load", "multicam").unwrap();
    assert!(skill.starts_with("title=Multi-camera edit\n"), "{skill}");
    // The one tool call written out is one the parser takes.
    assert!(skill.contains(r#"sync.start {"clips":["a","b","music-1"]}"#));
    started(&mut registry);

    let examples: Vec<&str> = skill
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("{\"op\""))
        .collect();
    let kinds: Vec<String> = examples
        .iter()
        .map(|example| {
            let example: serde_json::Value = serde_json::from_str(example).unwrap();
            example["op"].as_str().unwrap().to_owned()
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "create_multicam",
            "set_angle",
            "cut_angles",
            "set_multicam_sound",
            "flatten_multicam",
        ]
    );
    for example in &examples {
        let revision = registry.draft.session().revision();
        let input = format!("{{\"expected_revision\":{revision},\"requests\":[{example}]}}");
        call(&mut registry, "draft.apply", &input)
            .unwrap_or_else(|error| panic!("{example}: {error}"));
        if example.contains("cut_angles") {
            let track = call(&mut registry, "draft.query", "track main").unwrap();
            for shown in [
                "@0+2000000[angle=angle-1]",
                "@2000000+2000000[angle=angle-2]",
                "@4000000+6000000[angle=angle-1]",
            ] {
                assert!(track.contains(shown), "{track}");
            }
        }
    }
    // The last example left plain clips.
    let track = call(&mut registry, "draft.query", "track main").unwrap();
    assert!(track.contains(" flat-1@0+2000000 "), "{track}");
}
