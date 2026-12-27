//! The sync tools through the window's assistant, on real sound files.

use cutlass_agent::{SyncAsk, Synced, ToolCall};
use cutlass_model::{MaterialAudio, Micros, Segment, SegmentId, TimeRange};
use cutlass_session::Request;
use cutlass_store::Folder;

use crate::shell::Shell;
use crate::shell::multicam::tests::{cameras, opened};
use crate::shell::sync::tests::{room, write_wav};
use crate::shell::tests::{Temp, land_job};

const SECOND: i64 = 1_000_000;

fn call(desktop: &mut Shell, name: &str, arguments: &str) -> Result<String, String> {
    let call = ToolCall {
        id: "t".to_owned(),
        name: name.to_owned(),
        arguments: arguments.to_owned(),
    };
    let run = desktop.run_agent_tool(&call, &[]);
    assert!(run.wants.is_none(), "{:?}", run.wants);
    if run.outcome.is_error {
        Err(run.outcome.content)
    } else {
        Ok(run.outcome.content)
    }
}

fn ask(clips: &[&str]) -> String {
    serde_json::json!({ "clips": clips }).to_string()
}

/// Sync `clips` and give the id the assistant would poll.
fn started(desktop: &mut Shell, clips: &[&str]) -> String {
    let revision = desktop.revision().unwrap();
    let answer = call(desktop, "sync.start", &ask(clips)).unwrap();
    let id = answer
        .strip_prefix("job=")
        .and_then(|rest| rest.strip_suffix(&format!(" revision={revision}")))
        .unwrap_or_else(|| panic!("{answer}"));
    id.to_owned()
}

fn found(desktop: &mut Shell, clips: &[&str]) -> Synced {
    let ask = SyncAsk {
        clips: clips.iter().map(|id| SegmentId::new(*id)).collect(),
    };
    let id = desktop.start_lining_up(&ask).unwrap();
    land_job(desktop);
    desktop.lined_up(&id).unwrap().unwrap()
}

fn start_of(desktop: &Shell, id: &str) -> i64 {
    let draft = desktop.draft().unwrap();
    let (segment, _) = super::locate(draft, &id.into()).unwrap();
    segment.target.start.0
}

#[test]
fn the_assistant_reads_where_each_clip_starts_and_makes_the_clip() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &[]);
    let before = desktop.draft().unwrap().clone();
    let id = started(&mut desktop, &["wide", "close", "mic", "other"]);
    assert_eq!(id, "sync-1");
    // Its thread may be done, but nothing is read before it lands.
    let first = call(&mut desktop, "sync.poll", &id).unwrap();
    land_job(&mut desktop);
    let answer = call(&mut desktop, "sync.poll", &id).unwrap();
    assert!(first == "pending" || first == answer, "{first}");
    assert!(
        desktop.draft().unwrap() == &before,
        "a sync changed the draft"
    );

    let line = |id: &str| {
        answer
            .lines()
            .find(|line| line.starts_with(&format!("clip={id} ")))
            .unwrap_or_else(|| panic!("no {id} in {answer}"))
    };
    let start = |id: &str| -> i64 {
        let (_, rest) = line(id).split_once(" start=").unwrap();
        rest.split(' ').next().unwrap().parse().unwrap()
    };
    for (id, wanted) in [("wide", 0), ("close", 6_200_000), ("mic", 2_000_000)] {
        assert!((start(id) - wanted).abs() <= 10_000, "{answer}");
        assert!(line(id).contains(" sure=yes "), "{answer}");
    }
    assert!(line("wide").contains(" method=reference sure=yes reason=the others were matched"));
    assert!(line("close").contains(" method=sound confidence="));
    assert!(line("close").contains("reason=its sound matches that of wide"));
    assert!(line("other").contains(" sure=guess "), "{answer}");
    assert!(answer.contains("\nsound=angle-"), "{answer}");
    assert!(
        answer.contains("\nnot_moved=other reason=how it sits beside the others is a guess"),
        "{answer}"
    );

    // The angles make the clip as they are, in one undo step.
    let angles = answer
        .lines()
        .find_map(|line| line.strip_prefix("angles="))
        .unwrap();
    let revision = desktop.revision().unwrap();
    call(
        &mut desktop,
        "draft.apply",
        &format!(
            "{{\"expected_revision\":{revision},\"requests\":[{{\"op\":\"create_multicam\",\
             \"segment_id\":\"cam\",\"material_id\":\"cam-draft\",\"angles\":{angles}}}]}}"
        ),
    )
    .unwrap();
    let cam = call(&mut desktop, "draft.query", "segment cam").unwrap();
    assert!(cam.contains(" follow=false angles=4"), "{cam}");
    // The answer was for the draft before.
    assert_eq!(call(&mut desktop, "sync.poll", &id), Ok("stale".to_owned()));
    desktop.undo().unwrap();
    assert!(desktop.draft().unwrap() == &before);
}

#[test]
fn the_moves_line_the_clips_up_on_the_timeline() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &[]);
    let found = found(&mut desktop, &["wide", "close", "mic"]);
    assert_eq!(found.not_moved, []);
    desktop.apply_requests(&found.moves).unwrap();
    // `wide` stays at one second, and the others go to it.
    assert_eq!(start_of(&desktop, "wide"), SECOND);
    assert!((start_of(&desktop, "close") - 7_200_000).abs() <= 10_000);
    assert!((start_of(&desktop, "mic") - 3 * SECOND).abs() <= 10_000);
    desktop.undo().unwrap();
    assert_eq!(start_of(&desktop, "close"), 0);
}

#[test]
fn a_recorder_started_first_is_trimmed_to_the_camera_that_stays() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &[]);
    let of_mic = |desktop: &Shell| {
        let (mic, _) = super::locate(desktop.draft().unwrap(), &"mic".into()).unwrap();
        mic.clone()
    };
    let before = of_mic(&desktop);
    let stays = start_of(&desktop, "close");
    // `close` stays, being the only picture, and `mic` began 4.2 seconds
    // before it, which is before the timeline does.
    let early = found(&mut desktop, &["close", "mic"]);
    assert_eq!(early.not_moved, []);
    let [(id, cut)] = early.trimmed.as_slice() else {
        panic!("{early:?}");
    };
    assert_eq!(id.as_str(), "mic");
    assert!((cut + stays - 4_200_000).abs() <= 10_000, "{early:?}");
    desktop.apply_requests(&early.moves).unwrap();
    assert_eq!(start_of(&desktop, "close"), stays);
    let mic = of_mic(&desktop);
    assert_eq!(mic.target.start, Micros(0));
    assert_eq!(mic.target.duration.0, before.target.duration.0 - cut);
    let source = |clip: &Segment| clip.source_range.as_ref().map_or(0, |s| s.start.0);
    assert_eq!(source(&mic) - source(&before), *cut);
}

#[test]
fn a_clip_that_cannot_go_there_is_named_with_why() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &[]);
    desktop
        .apply(Request::SetReverse {
            segment_id: "mic".into(),
            reverse: true,
            path: String::new(),
        })
        .unwrap();
    let rest = found(&mut desktop, &["wide", "close", "mic"]);
    assert_eq!(rest.clips.len(), 2);
    assert_eq!(rest.left_out.len(), 1);
    assert!(
        rest.left_out[0].1.contains("plays in reverse"),
        "{:?}",
        rest.left_out
    );
    // Not enough left: refused at once, each with why.
    let refused = call(&mut desktop, "sync.start", &ask(&["wide", "mic"])).unwrap_err();
    assert!(
        refused.contains("fewer than two of the clips can be lined up (mic: it plays in reverse"),
        "{refused}"
    );
    assert!(desktop.job().is_none());
}

#[test]
fn recorders_alone_are_lined_up_and_make_no_multicam() {
    let temp = Temp::new();
    cameras(&temp.path);
    let whole = room(11, 24);
    let from = 5 * crate::shell::sync::tests::RATE as usize;
    write_wav(&temp.path.join("late.wav"), &whole[from..from * 2]);
    let mut draft = cutlass_store::open(&temp.path).unwrap().folder.draft;
    draft.materials.audios.push(MaterialAudio {
        id: "late".into(),
        path: "late.wav".to_owned(),
        duration: Micros(5 * SECOND),
        ..MaterialAudio::default()
    });
    let mut clip = Segment::new("late", "late", TimeRange::new(20 * SECOND, 5 * SECOND));
    clip.source_range = Some(TimeRange::new(0, 5 * SECOND));
    draft.tracks.last_mut().unwrap().segments.push(clip);
    Folder::new(draft).save(&temp.path).unwrap();
    let mut desktop = opened(&temp, &[]);
    let found = found(&mut desktop, &["late", "mic"]);
    assert_eq!(found.angles, []);
    assert_eq!(found.sound, None);
    // `mic` began 2 seconds in and `late` 5, so `late` belongs 3 after it.
    let late = found
        .clips
        .iter()
        .find(|clip| clip.segment_id == "late".into());
    assert!((late.unwrap().start_us - 3 * SECOND).abs() <= 10_000);
    desktop.apply_requests(&found.moves).unwrap();
    assert!((start_of(&desktop, "late") - 3 * SECOND).abs() <= 10_000);
}

#[test]
fn a_stopped_busy_or_fileless_sync_is_said() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &[]);
    let id = started(&mut desktop, &["wide", "close"]);
    // One job at a time.
    let busy = call(&mut desktop, "sync.start", &ask(&["wide", "mic"])).unwrap_err();
    assert!(busy.contains("Line up clips is still running"), "{busy}");
    desktop.cancel_job();
    let stopped = call(&mut desktop, "sync.poll", &id).unwrap_err();
    assert!(stopped.contains("the sync was stopped"), "{stopped}");
    let gone = call(&mut desktop, "sync.poll", &id).unwrap_err();
    assert!(gone.contains("unknown sync job"), "{gone}");
    land_job(&mut desktop);

    std::fs::remove_file(temp.path.join("close.wav")).unwrap();
    let missing = call(&mut desktop, "sync.start", &ask(&["wide", "close"])).unwrap_err();
    assert!(
        missing.contains("the file of close is missing"),
        "{missing}"
    );
    assert!(desktop.job().is_none());
    let unknown = call(&mut desktop, "sync.start", &ask(&["wide", "gone"])).unwrap_err();
    assert!(unknown.contains("no clip has the id gone"), "{unknown}");
}

#[test]
fn a_sync_belongs_to_the_project_it_was_asked_in() {
    let (temp, other) = (Temp::new(), Temp::new());
    cameras(&temp.path);
    cameras(&other.path);
    let mut desktop = opened(&temp, &[]);
    let id = started(&mut desktop, &["wide", "close"]);
    land_job(&mut desktop);
    desktop.lined_up(&id).unwrap().unwrap();
    desktop.open_folder(&other.path).unwrap();
    let refused = desktop.lined_up(&id).unwrap_err().to_string();
    assert!(refused.contains("no sync job"), "{refused}");
}
