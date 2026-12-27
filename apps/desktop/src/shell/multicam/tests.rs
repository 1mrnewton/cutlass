//! Multi-camera clips through the calls the window makes.

use std::path::Path;

use cutlass_model::{
    Angle, Draft, MaterialAudio, MaterialVideo, Micros, Segment, SegmentId, TimeRange, Track,
    TrackFlag, TrackType,
};
use cutlass_session::{Request, TrimEdge};
use cutlass_store::Folder;

use super::{AngleView, MulticamView, flatten_words, how_of, multicam_words, roll_words};
use crate::shell::Shell;
use crate::shell::sync::tests::{RATE, room, write_wav, write_wav_at};
use crate::shell::tests::{Temp, land_job, shell};

const SECOND: i64 = 1_000_000;

/// Two cameras and a recorder of one room, and a camera in another room:
/// `wide` runs 24 seconds on the main row, `close` starts 6.2 seconds into
/// it and runs 8, `mic` starts 2 seconds in and runs 20, and `other` heard
/// nothing of it.
pub(crate) fn cameras(dir: &Path) {
    let whole = room(11, 24);
    let part = |from: f32, seconds: u32, loud: f32| -> Vec<f32> {
        let from = (from * RATE as f32) as usize;
        whole[from..from + (seconds * RATE) as usize]
            .iter()
            .map(|sample| sample * loud)
            .collect()
    };
    std::fs::create_dir_all(dir).unwrap();
    write_wav(&dir.join("wide.wav"), &whole);
    write_wav(&dir.join("close.wav"), &part(6.2, 8, 0.4));
    write_wav(&dir.join("mic.wav"), &part(2.0, 20, 0.7));
    write_wav(&dir.join("other.wav"), &room(5, 8));
    let clip = |id: &str, start: i64, seconds: i64| {
        let mut clip = Segment::new(id, id, TimeRange::new(start * SECOND, seconds * SECOND));
        clip.source_range = Some(TimeRange::new(0, seconds * SECOND));
        clip
    };
    let mut draft = Draft::empty("draft");
    draft.config.maintrack_adsorb = false;
    draft.canvas_config.width = 64;
    draft.canvas_config.height = 36;
    for (id, seconds) in [("wide", 24), ("close", 8), ("other", 8)] {
        draft.materials.videos.push(MaterialVideo {
            id: id.into(),
            kind: "video".to_owned(),
            path: format!("{id}.wav"),
            width: 64,
            height: 36,
            duration: Micros(seconds * SECOND),
            ..MaterialVideo::default()
        });
    }
    draft.materials.audios.push(MaterialAudio {
        id: "mic".into(),
        path: "mic.wav".to_owned(),
        duration: Micros(20 * SECOND),
        ..MaterialAudio::default()
    });
    draft.tracks[0].segments = vec![clip("wide", 1, 24)];
    for (row, id, start) in [("over", "close", 0), ("top", "other", 30)] {
        let mut track = Track::main(row);
        track.flag = TrackFlag::SubVideo;
        track.segments = vec![clip(id, start, 8)];
        // The top row is the first.
        draft.tracks.insert(0, track);
    }
    let mut sound = Track::main("sound");
    sound.kind = TrackType::Audio;
    sound.segments = vec![clip("mic", 0, 20)];
    draft.tracks.push(sound);
    Folder::new(draft).save(dir).unwrap();
}

pub(crate) fn opened(temp: &Temp, picked: &[&str]) -> Shell {
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    for id in picked {
        desktop.toggle_selected(SegmentId::new(*id));
    }
    desktop
}

/// The three clips of the room as one multi-camera clip, picked.
pub(crate) fn made(temp: &Temp) -> Shell {
    cameras(&temp.path);
    let mut desktop = opened(temp, &["wide", "close", "mic"]);
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    assert!(desktop.multicam().is_some(), "{}", desktop.notice());
    desktop
}

/// Cut the picked clip `seconds` into the timeline and show the second
/// camera after it. The ids of the two cuts.
pub(crate) fn cut_at(desktop: &mut Shell, seconds: i64) -> (SegmentId, SegmentId) {
    let left = desktop.selected().unwrap().clone();
    let right = SegmentId::new("second-cut");
    desktop
        .apply(Request::SwitchAngle {
            segment_id: left.clone(),
            at: Micros(seconds * SECOND),
            angle: "angle-2".to_owned(),
            right_id: right.clone(),
        })
        .unwrap();
    (left, right)
}

fn view(desktop: &Shell) -> MulticamView {
    desktop.multicam().unwrap()
}

fn angle(desktop: &Shell, at: usize) -> AngleView {
    view(desktop).angles[at].clone()
}

fn span(desktop: &Shell, id: &SegmentId) -> (i64, i64) {
    let (segment, _) = super::locate(desktop.draft().unwrap(), id).unwrap();
    (segment.target.start.0, segment.target.end().0)
}

/// Hears one word in each stretch it is given, half a second in, and keeps
/// how long each was.
#[derive(Default)]
struct OneWord(std::sync::Mutex<Vec<f64>>);

impl cutlass_transcription::Recognizer for OneWord {
    fn sample_rate(&self) -> u32 {
        16_000
    }

    fn recognize(
        &self,
        pcm: &cutlass_transcription::Pcm,
    ) -> Result<Vec<cutlass_transcription::Utterance>, cutlass_transcription::RecognizeError> {
        let mut heard = self.0.lock().unwrap();
        heard.push(pcm.samples.len() as f64 / 16_000.0);
        Ok(vec![cutlass_transcription::Utterance {
            words: vec![cutlass_transcription::RecognizedWord {
                text: format!("word{}", heard.len()),
                start_ms: 500,
                end_ms: 900,
            }],
        }])
    }
}

#[test]
fn a_cut_is_captioned_from_the_sound_kept_under_it() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let sound = view(&desktop).sound.unwrap();
    let recorder = view(&desktop)
        .angles
        .iter()
        .find(|a| a.id == sound)
        .cloned();
    let recorder = recorder.unwrap();
    assert!(!recorder.picture, "the recorder is kept");
    let whole = desktop.selected().unwrap().clone();
    let from = span(&desktop, &whole).0;
    // The first cut ends 4 s after the recorder starts.
    let at = from + recorder.starts.0 + 4 * SECOND;
    let right = SegmentId::new("second-cut");
    desktop
        .apply(Request::SwitchAngle {
            segment_id: whole.clone(),
            at: Micros(at),
            angle: "angle-2".to_owned(),
            right_id: right.clone(),
        })
        .unwrap();
    for (cut, plays, length) in [(&whole, from + recorder.starts.0, 4.0), (&right, at, 16.0)] {
        desktop.select(Some(cut.clone()));
        assert!(desktop.transcribe_enabled());
        let hears = OneWord::default();
        let readers = desktop.readers.clone();
        let file = temp.path.join("mic.wav");
        let before = desktop.draft().unwrap().clone();
        desktop
            .transcribe_with(
                &hears,
                &mut cutlass_speech::MediaSource::new(&readers, &file),
            )
            .unwrap();
        let heard = hears.0.lock().unwrap().clone();
        assert_eq!(heard.len(), 1);
        assert!((heard[0] - length).abs() < 0.01, "{heard:?}");
        let draft = desktop.draft().unwrap();
        let caption = draft
            .relationships
            .iter()
            .flat_map(|relationship| &relationship.id_to_id)
            .find(|pair| pair.owner == *cut)
            .map(|pair| pair.dependent.clone())
            .expect("a caption linked to the cut");
        let (start, _) = span(&desktop, &caption);
        assert!(
            (start - (plays + 500_000)).abs() <= 1_000,
            "{start} {plays}"
        );
        // It can be heard again, and one undo takes it off.
        desktop.select(Some(caption));
        assert!(desktop.rerun_caption_enabled());
        desktop.undo().unwrap();
        assert!(desktop.draft().unwrap() == &before);
    }
}

#[test]
fn picked_cuts_are_heard_in_one_go_and_each_gets_its_captions() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let whole = desktop.selected().unwrap().clone();
    let clip = span(&desktop, &whole);
    let recorder = clip.0 + angle(&desktop, 2).starts.0;
    let at = |second: i64| cutlass_session::AngleCut {
        at: Micros(recorder + second * SECOND),
        angle: "angle-1".to_owned(),
        segment_id: SegmentId::new(format!("cut-at-{second}")),
    };
    desktop
        .apply(Request::CutAngles {
            segment_id: whole.clone(),
            cuts: vec![at(4), at(8), at(12)],
            replace: false,
        })
        .unwrap();
    let cuts = cutlass_session::cut_run(desktop.draft().unwrap(), &whole);
    assert_eq!(cuts.len(), 4);
    desktop.select(None);
    for id in cuts.iter().rev() {
        desktop.toggle_selected(id.clone());
    }
    assert_eq!(desktop.picked_cuts().len(), 4);
    assert!(desktop.transcribe_enabled());
    let heard = desktop.cuts_speech().unwrap().unwrap();
    // The recorder is one unbroken stretch, not one for every cut.
    assert_eq!(heard.sound.parts.len(), 1);
    assert_eq!(heard.sound.parts[0].range.duration.0, 20 * SECOND);
    let word = |second: i64| (recorder + second * SECOND - clip.0) / 1_000;
    let words = cutlass_model::WordColumns {
        text: ["one", "two", "four"].map(str::to_owned).to_vec(),
        start_time: vec![word(1), word(5), word(13)],
        end_time: vec![word(2), word(6), word(14)],
        ..Default::default()
    };
    let before = desktop.draft().unwrap().clone();
    desktop
        .write_cut_captions(&heard, &words, &cutlass_session::HeardBy::default())
        .unwrap();
    assert_eq!(desktop.notice(), "Captioned 4 cuts");
    let pairs = desktop.draft().unwrap().relationships.iter();
    let mut owners: Vec<String> = pairs
        .flat_map(|all| &all.id_to_id)
        .map(|pair| pair.owner.to_string())
        .collect();
    owners.sort();
    let mut wanted = [&cuts[0], &cuts[1], &cuts[3]].map(ToString::to_string);
    wanted.sort();
    assert_eq!(owners, wanted);
    desktop.undo().unwrap();
    assert!(desktop.draft().unwrap() == &before, "one step");
    desktop.still_the_cuts(&heard).unwrap();
    // One cut by itself says what the others need.
    desktop.say_one_cut(&cuts[1]);
    assert_eq!(
        desktop.notice(),
        "Captioned this cut only; pick all the cuts to caption them in one go"
    );
    desktop.select(Some(cuts[1].clone()));
    desktop.set_multicam_sound(None, true).unwrap();
    assert!(desktop.still_the_cuts(&heard).is_err());
    desktop.undo().unwrap();
    desktop.select(Some(cuts[1].clone()));
    assert!(desktop.cuts_speech().unwrap().is_none());
    desktop.toggle_selected(cuts[2].clone());
    lock(&mut desktop, &cuts[1]);
    assert!(desktop.cuts_speech().is_err(), "locked");
}

#[test]
fn a_cut_with_no_sound_under_it_is_not_captioned() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    // The first cut ends before the recorder starts.
    let (left, right) = cut_at(&mut desktop, 2);
    desktop.select(Some(left));
    assert!(!desktop.transcribe_enabled());
    desktop.select(Some(right));
    assert!(desktop.transcribe_enabled());
}

#[test]
fn the_assistant_hears_a_multi_camera_clip() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    cut_at(&mut desktop, 8);
    // Where the speech model is not on this machine it says that instead.
    match desktop.start_hearing(0, 10 * SECOND, "", "") {
        Ok(_) => desktop.cancel_job(),
        Err(error) => assert!(!error.to_string().contains("nothing with sound"), "{error}"),
    }
}

#[test]
fn a_multi_camera_clip_is_brought_to_a_loudness() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let id = desktop.selected().unwrap().clone();
    let loudness = desktop.clip_loudness_now(&id).unwrap();
    assert!((-60.0..0.0).contains(&loudness), "{loudness}");
    // The recorder has not started under this cut.
    let (left, _) = cut_at(&mut desktop, 2);
    let error = desktop.clip_loudness_now(&left).unwrap_err().to_string();
    assert!(error.contains("nothing is heard while it plays"), "{error}");
}

/// `edit` is one undo step: undo puts the draft back as it was, and redo
/// makes the edit again.
fn one_step(desktop: &mut Shell, edit: impl FnOnce(&mut Shell)) {
    let before = desktop.draft().unwrap().clone();
    edit(desktop);
    let after = desktop.draft().unwrap().clone();
    assert!(before != after, "nothing changed");
    desktop.undo().unwrap();
    assert!(desktop.draft().unwrap() == &before, "undo left something");
    desktop.redo().unwrap();
    assert!(desktop.draft().unwrap() == &after, "redo made another edit");
}

/// `edit` changes nothing and is refused, or skipped, with `words`.
fn refused(
    desktop: &mut Shell,
    words: &str,
    edit: impl FnOnce(&mut Shell) -> Result<(), crate::shell::ShellError>,
) {
    let before = desktop.draft().unwrap().clone();
    let error = edit(desktop).unwrap_err().to_string();
    assert_eq!(error, words);
    assert!(desktop.draft().unwrap() == &before);
}

#[test]
fn picked_cameras_and_a_recorder_become_one_clip_lined_up_by_sound() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide"]);
    assert!(!desktop.multicam_enabled());
    refused(
        &mut desktop,
        "pick two or more clips of the same moment, at normal speed and played forwards",
        Shell::start_multicam,
    );
    for id in ["close", "mic"] {
        desktop.toggle_selected(SegmentId::new(id));
        assert!(desktop.multicam_enabled());
    }
    one_step(&mut desktop, |desktop| {
        desktop.start_multicam().unwrap();
        assert_eq!(
            desktop.job().map(|job| job.label),
            Some("Multi-camera".to_owned())
        );
        land_job(desktop);
        assert_eq!(
            desktop.notice(),
            "Made a multi-camera clip with 3 angles; Camera 2 and Sound 3 lined up by sound; \
             Sound 3 is the one heard, and it is silent for the first 2.0 s and the last 2.0 s"
        );
        // The new clip is picked.
        assert!(desktop.multicam().is_some());
    });
    let id = desktop
        .lanes()
        .iter()
        .flat_map(|lane| &lane.clips)
        .find(|clip| clip.multicam)
        .unwrap()
        .id
        .clone();
    desktop.select(Some(id));
    let made = view(&desktop);
    let starts: Vec<i64> = made.angles.iter().map(|angle| angle.starts.0).collect();
    for (start, wanted) in starts.iter().zip([0, 6_200_000, 2_000_000]) {
        assert!((start - wanted).abs() <= 10_000, "{starts:?}");
    }
    assert_eq!(made.shown, "angle-1");
    // The recorder is heard, though a camera is louder.
    assert_eq!(made.sound.as_deref(), Some("angle-3"));
    assert!(!made.follow);
    assert_eq!(made.pictures().count(), 2);
    assert_eq!(made.angles[0].file, "wide.wav");
    assert_eq!(
        made.angles[0].how,
        "By sound; the others were matched to it"
    );
    assert!(made.angles[1].how.starts_with("By sound, "), "{made:?}");
    assert!(made.angles.iter().all(|angle| !angle.guess));
}

#[test]
fn a_camera_nothing_places_is_named_as_a_guess() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide", "close", "other"]);
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    let said = desktop.notice().to_owned();
    assert!(
        said.starts_with(
            "Made a multi-camera clip with 3 angles; Camera 2 lined up by sound; Camera 3 "
        ),
        "{said}"
    );
    assert!(said.contains("guess") || said.contains("by hand"), "{said}");
    let guess = angle(&desktop, 2);
    assert!(guess.guess, "{guess:?}");
}

#[test]
fn clocks_place_cameras_that_heard_nothing_alike() {
    let temp = Temp::new();
    cameras(&temp.path);
    write_wav_at(&temp.path.join("wide.wav"), &room(11, 24), Some(3_600.0));
    write_wav_at(&temp.path.join("other.wav"), &room(5, 8), Some(3_603.0));
    let mut desktop = opened(&temp, &["wide", "other"]);
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    assert_eq!(
        desktop.notice(),
        "Made a multi-camera clip with 2 angles; Camera 2 lined up by timecode"
    );
    let second = angle(&desktop, 1);
    assert!((second.starts.0 - 3 * SECOND).abs() < 1_000, "{second:?}");
    assert!(second.how.starts_with("By timecode, "), "{second:?}");
}

#[test]
fn a_clip_that_cannot_be_an_angle_stays_and_is_named_with_why() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide", "close", "mic"]);
    desktop
        .apply(Request::SetReverse {
            segment_id: "mic".into(),
            reverse: true,
            path: String::new(),
        })
        .unwrap();
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    assert!(
        desktop
            .notice()
            .ends_with("; left out mic.wav (it plays in reverse; turn that off first)"),
        "{}",
        desktop.notice()
    );
    assert_eq!(view(&desktop).angles.len(), 2);
    assert_eq!(span(&desktop, &"mic".into()), (0, 20 * SECOND));
}

#[test]
fn a_file_that_vanished_a_cancel_and_an_edit_leave_the_project_alone() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide", "close", "mic"]);
    let before = desktop.draft().unwrap().clone();

    desktop.start_multicam().unwrap();
    desktop.cancel_job();
    land_job(&mut desktop);
    assert!(desktop.draft().unwrap() == &before);

    // It goes while the job runs, and is gone when it is asked for again.
    let close = temp.path.join("close.wav");
    let kept = std::fs::read(&close).unwrap();
    desktop.start_multicam().unwrap();
    std::fs::remove_file(&close).unwrap();
    land_job(&mut desktop);
    assert_eq!(desktop.notice(), "the file of close.wav is missing");
    assert!(desktop.draft().unwrap() == &before);
    refused(
        &mut desktop,
        "the file of close.wav is missing",
        Shell::start_multicam,
    );
    std::fs::write(&close, kept).unwrap();

    // One of the clips is trimmed while the job runs: that edit stays, and
    // nothing else happens.
    desktop.start_multicam().unwrap();
    desktop
        .apply(Request::Trim {
            segment_id: "wide".into(),
            edge: TrimEdge::End,
            time: Micros(20 * SECOND),
        })
        .unwrap();
    let trimmed = desktop.draft().unwrap().clone();
    land_job(&mut desktop);
    assert_eq!(
        desktop.notice(),
        "the clips changed while they were read; make the multi-camera clip again"
    );
    assert!(desktop.draft().unwrap() == &trimmed);
    assert_ne!(trimmed, before);

    // So is one that was deleted.
    desktop.start_multicam().unwrap();
    desktop
        .apply(Request::Remove {
            segment_id: "mic".into(),
        })
        .unwrap();
    let removed = desktop.draft().unwrap().clone();
    land_job(&mut desktop);
    assert!(desktop.draft().unwrap() == &removed);

    // An edit to something else is no reason to start over.
    desktop.start_multicam().unwrap();
    desktop
        .apply(Request::Remove {
            segment_id: "other".into(),
        })
        .unwrap();
    land_job(&mut desktop);
    assert!(desktop.multicam().is_some(), "{}", desktop.notice());
}

fn lock(desktop: &mut Shell, id: &SegmentId) {
    let row = desktop.track_of(id).unwrap();
    desktop
        .toggle_attribute(row, cutlass_model::TrackAttribute::LOCK)
        .unwrap();
}

#[test]
fn a_locked_row_keeps_its_clips() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide", "close"]);
    lock(&mut desktop, &"close".into());
    let locked = "the track is locked";
    refused(&mut desktop, locked, Shell::start_multicam);
    // Locked while the job runs.
    lock(&mut desktop, &"close".into());
    desktop.start_multicam().unwrap();
    lock(&mut desktop, &"close".into());
    let before = desktop.draft().unwrap().clone();
    land_job(&mut desktop);
    assert_eq!(desktop.notice(), locked);
    assert!(desktop.draft().unwrap() == &before);

    let temp = Temp::new();
    let mut desktop = made(&temp);
    let (left, right) = cut_at(&mut desktop, 10);
    lock(&mut desktop, &left);
    refused(&mut desktop, locked, |desktop| desktop.set_angle("angle-2"));
    refused(&mut desktop, locked, |desktop| {
        desktop.rename_angle("angle-1", "Wide")
    });
    refused(&mut desktop, locked, |desktop| {
        desktop.slide_angle("angle-1", Micros(40_000))
    });
    refused(&mut desktop, locked, |desktop| {
        desktop.set_multicam_sound(None, true)
    });
    refused(&mut desktop, locked, Shell::flatten_multicam);
    refused(&mut desktop, locked, |desktop| {
        drag(desktop, &right, TrimEdge::Start, 12.0, false)
    });
}

#[test]
fn each_edit_of_the_panel_is_one_step_and_reads_back() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    one_step(&mut desktop, |desktop| {
        desktop.set_angle("angle-2").unwrap();
    });
    assert_eq!(view(&desktop).shown, "angle-2");
    let name = |desktop: &Shell| {
        let id = desktop.selected().unwrap().clone();
        let lanes = desktop.lanes();
        let mut clips = lanes.iter().flat_map(|lane| &lane.clips);
        clips.find(|clip| clip.id == id).unwrap().name.clone()
    };
    assert_eq!(name(&desktop), "Camera 2");

    one_step(&mut desktop, |desktop| {
        desktop.rename_angle("angle-2", "Balcony").unwrap();
    });
    assert_eq!(name(&desktop), "Balcony");

    let was = angle(&desktop, 1).starts.0;
    let frame = desktop.frames_long(1);
    one_step(&mut desktop, |desktop| {
        desktop.slide_angle("angle-2", frame).unwrap();
    });
    let slid = angle(&desktop, 1);
    assert_eq!(slid.starts.0, was + frame.0);
    assert_eq!((slid.how.as_str(), slid.guess), ("By hand", false));

    one_step(&mut desktop, |desktop| {
        desktop.set_multicam_sound(Some("angle-1"), false).unwrap();
    });
    assert_eq!(view(&desktop).sound.as_deref(), Some("angle-1"));
    one_step(&mut desktop, |desktop| {
        desktop.set_multicam_sound(None, true).unwrap();
    });
    assert!(view(&desktop).follow);

    // What is already so is no edit.
    let before = desktop.draft().unwrap().clone();
    desktop.set_angle("angle-2").unwrap();
    desktop.rename_angle("angle-2", "Balcony").unwrap();
    desktop.slide_angle("angle-2", Micros(0)).unwrap();
    desktop.set_multicam_sound(None, true).unwrap();
    assert!(desktop.draft().unwrap() == &before);
    desktop.undo().unwrap();
    assert!(!view(&desktop).follow, "a skipped edit made an undo step");
}

#[test]
fn a_camera_whose_file_has_no_sound_cannot_be_heard() {
    let temp = Temp::new();
    let desktop = made(&temp);
    // The second camera's file, in a project that never said it is silent.
    let silent = temp.path.join("silent.mp4");
    crate::shell::proxy::tests::source_movie(&silent);
    let mut project = desktop.draft().unwrap().clone();
    let inside = project.materials.drafts[0].draft.as_mut().unwrap();
    let mut videos = inside.materials.videos.iter_mut();
    let video = videos.find(|video| video.path == "close.wav").unwrap();
    video.path = "silent.mp4".to_owned();
    drop(desktop);
    Folder::new(project).save(&temp.path).unwrap();
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    let cut = desktop.draft().unwrap().tracks.iter();
    let cut = cut
        .flat_map(|row| &row.segments)
        .find(|clip| clip.angle.is_some());
    let cut = cut.unwrap().id.clone();
    desktop.select(Some(cut));
    desktop.seek(Micros(5 * SECOND));
    refused(&mut desktop, "that angle has no sound", |desktop| {
        desktop.set_multicam_sound(Some("angle-2"), false)
    });
    refused(&mut desktop, "that angle has no sound", |desktop| {
        desktop.hear_angle("angle-2")
    });
    // Read as it is taken in, the project says so itself.
    let read = cutlass_probe::probe(&silent).unwrap();
    let Request::Import {
        medium: cutlass_session::ImportedMedium::Video(taken),
    } = desktop.medium_request(read, "silent.mp4".to_owned())
    else {
        panic!("a movie is a video");
    };
    assert!(taken.no_sound);
}

#[test]
fn what_cannot_be_done_says_so_plainly() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    refused(
        &mut desktop,
        "that angle has no picture to show",
        |desktop| desktop.set_angle("angle-3"),
    );
    refused(
        &mut desktop,
        "that angle is no longer in the clip",
        |desktop| desktop.set_angle("gone"),
    );
    refused(
        &mut desktop,
        "that angle is no longer in the clip",
        |desktop| desktop.slide_angle("gone", Micros(1_000)),
    );
    refused(
        &mut desktop,
        "a multi-camera clip is not pre-processed: each cut shows its own angle, \
         so one file cannot stand in for them all",
        Shell::precompile_selected,
    );
    assert!(!desktop.precompile_enabled());
    desktop.select(Some("other".into()));
    refused(&mut desktop, "pick a multi-camera clip", |desktop| {
        desktop.set_angle("angle-1")
    });
    refused(
        &mut desktop,
        "pick a multi-camera clip",
        Shell::flatten_multicam,
    );
}

/// Drag an edge to `seconds` as the window does, with Option held or not.
/// The clips' spans as they are drawn on the way are checked against where
/// they land.
fn drag(
    desktop: &mut Shell,
    id: &SegmentId,
    edge: TrimEdge,
    seconds: f64,
    option: bool,
) -> Result<(), crate::shell::ShellError> {
    desktop.set_drag_keys(cutlass_editor::DragKeys {
        no_snap: true,
        other_edge: option,
        ..cutlass_editor::DragKeys::default()
    });
    let x = seconds * 1.0e6 * desktop.pixel_size();
    desktop.begin_clip_drag(id.clone(), Some(edge), (0.0, 0.0), (0.0, 0.0));
    desktop.preview_edge(id.clone(), edge, x);
    let shown = desktop.pending_trim.as_ref().map(|trim| trim.spans.clone());
    let done = desktop.finish_clip_drag(id.clone(), x, 0.0);
    if done.is_ok() {
        for (id, (start, duration)) in shown.unwrap_or_default() {
            assert_eq!(span(desktop, &id), (start.0, start.0 + duration.0));
        }
    }
    done
}

fn near((start, end): (i64, i64), wanted: (i64, i64)) -> bool {
    // A pointer is a pixel, a few thousandths of a second here.
    (start - wanted.0).abs() < 1_000 && (end - wanted.1).abs() < 1_000
}

#[test]
fn an_edge_between_two_cuts_rolls_and_option_trims_one_side() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let (left, right) = cut_at(&mut desktop, 10);
    let (from, to) = (span(&desktop, &left).0, span(&desktop, &right).1);
    assert_eq!(desktop.shared_edge(&left, TrimEdge::End), Some(true));
    one_step(&mut desktop, |desktop| {
        drag(desktop, &left, TrimEdge::End, 12.0, false).unwrap();
        assert!(near(span(desktop, &left), (from, 12 * SECOND)));
        assert!(near(span(desktop, &right), (12 * SECOND, to)));
    });
    // From the other side, and as far as a frame of the left one.
    drag(&mut desktop, &right, TrimEdge::Start, 0.0, false).unwrap();
    assert_eq!(
        span(&desktop, &left).1 - from,
        cutlass_editor::frame_margin(desktop.draft().unwrap()).0
    );
    assert_eq!(span(&desktop, &right).1, to);
    desktop.undo().unwrap();

    // Let go where it was: no undo step.
    let before = desktop.draft().unwrap().clone();
    let at = span(&desktop, &right).0;
    let scale = desktop.pixel_size();
    desktop.begin_clip_drag(right.clone(), Some(TrimEdge::Start), (0.0, 0.0), (0.0, 0.0));
    desktop
        .finish_clip_drag(right.clone(), at as f64 * scale, 0.0)
        .unwrap();
    assert!(desktop.draft().unwrap() == &before);

    // Option trims the one clip and leaves a gap.
    one_step(&mut desktop, |desktop| {
        drag(desktop, &left, TrimEdge::End, 9.0, true).unwrap();
        assert!(near(span(desktop, &left), (from, 9 * SECOND)));
        assert_eq!(span(desktop, &right), (at, to));
    });
}

#[test]
fn ordinary_clips_trim_and_option_rolls_them() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide"]);
    desktop
        .apply(Request::Split {
            segment_id: "wide".into(),
            at: Micros(10 * SECOND),
            right_id: "rest".into(),
        })
        .unwrap();
    let (left, right) = ("wide".into(), "rest".into());
    assert_eq!(desktop.shared_edge(&left, TrimEdge::End), Some(false));
    assert!(!desktop.edge_rolls(&left, TrimEdge::End));
    drag(&mut desktop, &left, TrimEdge::End, 8.0, false).unwrap();
    assert!(near(span(&desktop, &left), (SECOND, 8 * SECOND)));
    assert_eq!(span(&desktop, &right).0, 10 * SECOND);
    desktop.undo().unwrap();
    one_step(&mut desktop, |desktop| {
        drag(desktop, &left, TrimEdge::End, 8.0, true).unwrap();
        assert!(near(span(desktop, &left), (SECOND, 8 * SECOND)));
        assert!(near(span(desktop, &right), (8 * SECOND, 25 * SECOND)));
    });
    // An edge nothing touches trims either way.
    drag(&mut desktop, &right, TrimEdge::End, 20.0, true).unwrap();
    assert!(near(span(&desktop, &right), (8 * SECOND, 20 * SECOND)));
}

#[test]
fn escape_lets_a_rolled_cut_go_back() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let (left, _) = cut_at(&mut desktop, 10);
    let before = desktop.draft().unwrap().clone();
    let x = 12.0e6 * desktop.pixel_size();
    desktop.begin_clip_drag(left.clone(), Some(TrimEdge::End), (0.0, 0.0), (0.0, 0.0));
    desktop.preview_edge(left.clone(), TrimEdge::End, x);
    assert!(desktop.pending_trim.is_some());
    desktop.escape_clip_drag();
    desktop.preview_edge(left.clone(), TrimEdge::End, x);
    desktop.finish_clip_drag(left, x, 0.0).unwrap();
    assert!(desktop.draft().unwrap() == &before);
}

#[test]
fn flatten_leaves_plain_clips_and_the_kept_sound() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    // The second camera plays from 6.2 to 14.2 seconds into the clip.
    let (_, right) = cut_at(&mut desktop, 10);
    desktop
        .apply(Request::Trim {
            segment_id: right,
            edge: TrimEdge::End,
            time: Micros(14 * SECOND),
        })
        .unwrap();
    let rows = desktop.draft().unwrap().tracks.len();
    one_step(&mut desktop, |desktop| {
        desktop.flatten_multicam().unwrap();
        assert_eq!(desktop.notice(), "Flattened into plain clips");
        assert!(desktop.multicam().is_none());
        // The clip where the picked one was is picked.
        assert_eq!(desktop.selection().len(), 1);
    });
    let draft = desktop.draft().unwrap();
    assert_eq!(draft.tracks.len(), rows + 1);
    let main = draft.tracks.iter().find(|track| track.is_main()).unwrap();
    let played: Vec<&str> = main
        .segments
        .iter()
        .filter_map(
            |clip| match draft.materials.get(clip.material_id.as_str()) {
                Some(cutlass_model::MaterialRef::Video(video)) => Some(video.path.as_str()),
                _ => None,
            },
        )
        .collect();
    assert_eq!(played, ["wide.wav", "close.wav"]);
}

/// Slowed, sped up and played backwards, one cut changes and the others go
/// on sharing the one clip, so its names and sound stay set for them all.
#[test]
fn one_cut_plays_at_another_speed_and_backwards() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let (left, right) = cut_at(&mut desktop, 10);
    desktop.select(Some(right.clone()));
    let (from, to) = span(&desktop, &right);
    one_step(&mut desktop, |desktop| desktop.set_speed(2.0).unwrap());
    assert_eq!(span(&desktop, &right), (from, from + (to - from) / 2));
    assert!(desktop.reverse_enabled() && !desktop.reversed());
    one_step(&mut desktop, |desktop| desktop.toggle_reverse().unwrap());
    assert!(desktop.reversed());
    let draft = desktop.draft().unwrap();
    let clip = |id: &SegmentId| super::locate(draft, id).unwrap().0;
    assert_eq!(clip(&left).material_id, clip(&right).material_id);
    assert_eq!(view(&desktop).shown, "angle-2");
    refused(
        &mut desktop,
        "the clip plays backwards; turn Reverse off first",
        Shell::flatten_multicam,
    );
}

#[test]
fn a_gap_in_an_angle_is_said_with_what_to_do() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    desktop.toggle_magnet().unwrap();
    assert!(desktop.magnet_enabled());
    // The second camera had not started when the clip does.
    desktop.set_angle("angle-2").unwrap();
    let before = desktop.draft().unwrap().clone();
    let said = desktop
        .flatten_multicam()
        .map_err(|error| error.to_string());
    assert_eq!(
        said,
        Err(
            "an angle shows nothing for a moment; trim that part or show another angle there, \
             or turn the main track magnet off"
                .to_owned()
        )
    );
    assert!(desktop.draft().unwrap() == &before);
}

#[test]
fn how_an_angle_was_placed_reads_plainly() {
    let said = |sync: &str, confidence: Option<f64>, drift_ppm: Option<f64>| {
        let angle = Angle {
            sync: sync.to_owned(),
            confidence,
            drift_ppm,
            ..Angle::default()
        };
        how_of(&angle, 600 * SECOND)
    };
    assert_eq!(
        said("sound", Some(0.996), None),
        ("By sound, 99% sure".to_owned(), false)
    );
    assert!(said("sound", Some(0.4), None).1);
    assert_eq!(
        said("sound", Some(0.9), Some(-90.0)).0,
        "By sound, 90% sure; its clock drifts 27 ms by the ends"
    );
    // Not worth saying, or not a number.
    for small in [5.0, f64::NAN, f64::INFINITY] {
        assert_eq!(said("hand", None, Some(small)).0, "By hand");
    }
    assert!(said("created", Some(0.2), None).1);
    assert!(said("start", Some(0.0), None).1);
    assert_eq!(
        said("a word from later", None, None),
        (String::new(), false)
    );
}

#[test]
fn every_refusal_is_short_and_plain() {
    use cutlass_session::{FlattenError as F, MulticamError as M, RollError as R};
    let id = || SegmentId::new("segment-7");
    let words = [
        multicam_words(&M::NoPicture),
        multicam_words(&M::ClipSpeed { clip: id() }),
        multicam_words(&M::SoundFaded {
            clip: "a".into(),
            sound: "b".into(),
        }),
        multicam_words(&M::SoundApart {
            clip: id(),
            sound: id(),
        }),
        roll_words(&R::Apart {
            left: id(),
            right: id(),
        }),
        roll_words(&R::Sound { clip: id() }),
        flatten_words(&F::Nothing),
        flatten_words(&F::NoSoundRow),
        flatten_words(&F::Gap { at: Micros(0) }),
    ];
    for said in words {
        assert!(said.len() < 170, "{said}");
        assert!(!said.contains("segment-7") && !said.ends_with('.'));
    }
}

/// Three clips as the line-up found them: the first by itself, the second
/// by sound with a clock that parts by 45 ms, the third by its file's date.
#[test]
fn drift_and_a_dated_guess_are_said_when_the_clip_is_made() {
    use cutlass_speech::{Drift, LineUp, LinedUp, Method, Take};
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide", "close", "other"]);
    let plan =
        cutlass_editor::multicam_plan(desktop.draft().unwrap(), desktop.selection()).unwrap();
    let picked: Vec<super::Picked> = plan
        .takes
        .iter()
        .map(|take| super::Picked {
            segment: super::locate(desktop.draft().unwrap(), &take.id)
                .unwrap()
                .0
                .clone(),
            source: Take {
                path: desktop.sound_file(&take.path).unwrap(),
                range: take.range.clone(),
            },
            take: take.clone(),
        })
        .collect();
    let lined = |start: i64, method: Method, group: usize, confidence: f32| LinedUp {
        start,
        method,
        against: (method != Method::Reference).then_some(0),
        group,
        confidence,
        drift: None,
        missed: None,
        loudness: Some(-20.0),
        clips: false,
    };
    let up = LineUp {
        reference: 0,
        clips: vec![
            lined(0, Method::Reference, 0, 1.0),
            LinedUp {
                drift: Some(Drift {
                    ppm: -90.0,
                    apart: 45_000,
                }),
                ..lined(2_000_000, Method::Sound, 0, 0.9)
            },
            lined(5_000_000, Method::Created, 1, 0.2),
        ],
    };
    desktop.land_multicam(&picked, None, &up).unwrap();
    assert_eq!(
        desktop.notice(),
        "Made a multi-camera clip with 3 angles; Camera 2 lined up by sound; \
         Camera 3 placed by a guess from the file dates, so check by eye; \
         the clock of Camera 2 drifts 45 ms by the ends"
    );
    let third = angle(&desktop, 2);
    assert_eq!(third.starts, Micros(5_000_000));
    assert!(third.guess);
}

#[test]
fn a_transition_stops_a_rolled_cut_where_it_still_fits() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let (left, right) = cut_at(&mut desktop, 10);
    desktop
        .apply(Request::SetTransition {
            segment_id: left.clone(),
            transition: Box::new(cutlass_model::MaterialTransition {
                id: "blend".into(),
                name: "Dissolve".to_owned(),
                duration: Micros(SECOND),
                is_overlap: true,
                ..cutlass_model::MaterialTransition::default()
            }),
        })
        .unwrap();
    let from = span(&desktop, &left).0;
    one_step(&mut desktop, |desktop| {
        drag(desktop, &right, TrimEdge::Start, 0.0, false).unwrap();
    });
    let kept = span(&desktop, &left).1 - from;
    let frame = cutlass_editor::frame_margin(desktop.draft().unwrap()).0;
    assert!(kept > frame && kept < 2 * SECOND, "{kept}");
}

mod real_edit;

#[test]
fn an_angle_that_was_not_filming_all_through_the_cut_says_so() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    // The clip starts at 1 s or where the first camera did, and runs 24 s;
    // the second camera filmed from 6.2 to 14.2 s of it.
    let (left, right) = cut_at(&mut desktop, 10);
    let filmed = angle(&desktop, 1);
    assert!((filmed.ends.0 - 14_200_000).abs() <= 10_000, "{filmed:?}");
    desktop.select(Some(right.clone()));
    let last = 24.0 - 14.2;
    let missing = angle(&desktop, 1).missing.unwrap();
    assert_eq!(missing.when(), format!("for the last {last:.1} s"));
    assert_eq!(missing.short(), format!("for {last:.1} s"));
    assert!(angle(&desktop, 0).missing.is_none(), "it filmed all of it");

    // Said when it is picked.
    desktop.select(Some(left.clone()));
    desktop.set_notice("");
    desktop.set_angle("angle-2").unwrap();
    assert_eq!(
        desktop.notice(),
        "Camera 2 has no picture for the first 6.2 s of this cut"
    );
    // One that has it all through says nothing.
    desktop.set_notice("");
    desktop.set_angle("angle-1").unwrap();
    assert_eq!(desktop.notice(), "");

    // Played backwards, the end comes first.
    desktop
        .apply(Request::SetReverse {
            segment_id: right.clone(),
            reverse: true,
            path: String::new(),
        })
        .unwrap();
    desktop.select(Some(right.clone()));
    let missing = angle(&desktop, 1).missing.unwrap();
    assert_eq!(missing.when(), format!("for the first {last:.1} s"));

    // Cut where it had stopped, there is none of it.
    desktop.undo().unwrap();
    desktop
        .apply(Request::Trim {
            segment_id: right.clone(),
            edge: TrimEdge::Start,
            time: Micros(20 * SECOND),
        })
        .unwrap();
    desktop.select(Some(right));
    let missing = angle(&desktop, 1).missing.unwrap();
    assert_eq!(missing, super::Missing::Whole);
}

#[test]
fn a_caption_goes_with_the_camera_it_was_heard_from() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide", "close"]);
    if !desktop.linkage_enabled() {
        desktop.toggle_linkage().unwrap();
    }
    desktop
        .apply(Request::AddCaption {
            source_id: "close".into(),
            track_id: "words".into(),
            segment_id: "hello".into(),
            material_id: "m-hello".into(),
            words: cutlass_model::WordColumns {
                text: vec!["hello".to_owned()],
                start_time: vec![0],
                end_time: vec![500],
                ..cutlass_model::WordColumns::default()
            },
            span: Some(Box::new(TimeRange::new(2 * SECOND, SECOND / 2))),
            face: String::new(),
            heard: None,
        })
        .unwrap();
    one_step(&mut desktop, |desktop| {
        desktop.start_multicam().unwrap();
        land_job(desktop);
    });
    let clip = desktop.lanes();
    let mut clips = clip.iter().flat_map(|lane| &lane.clips);
    let clip = clips.find(|clip| clip.multicam).unwrap().id.clone();
    desktop.select(Some(clip.clone()));
    // Two seconds into the second camera, which starts 6.2 s into the clip.
    let wanted = span(&desktop, &clip).0 + angle(&desktop, 1).starts.0 + 2 * SECOND;
    assert_eq!(span(&desktop, &"hello".into()).0, wanted);
    let draft = desktop.draft().unwrap();
    let mut pairs = draft.relationships.iter().flat_map(|all| &all.id_to_id);
    assert!(pairs.any(|pair| pair.owner == clip && pair.dependent.as_str() == "hello"));
}

#[test]
fn a_camera_moved_later_by_a_recorder_that_began_first_is_said() {
    let temp = Temp::new();
    cameras(&temp.path);
    // The camera is at 0, and the recorder began 4.2 s before it.
    let mut desktop = opened(&temp, &["close", "mic"]);
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    let clip = desktop.selected().unwrap().clone();
    assert_eq!(span(&desktop, &clip).0, 0);
    let said = desktop.notice();
    assert!(
        said.ends_with(
            "; Camera 1 plays 4.2 s later than it did, so check titles and music that are not linked to it"
        ),
        "{said}"
    );
}

#[test]
fn a_new_clip_that_is_black_for_part_of_it_says_when() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["close", "mic"]);
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    let said = desktop.notice();
    let black = "; Camera 1 is shown all through, and it has no picture for the first 4.2 s and the last 7.8 s;";
    assert!(said.contains(black), "{said}");
    // Filmed by another camera, that one is named.
    let temp = Temp::new();
    let mut desktop = made(&temp);
    assert!(!desktop.notice().contains("no picture"));
    assert_eq!(desktop.no_picture_words(&view(&desktop)), None);
    desktop.set_angle("angle-2").unwrap();
    let said = desktop.no_picture_words(&view(&desktop)).unwrap();
    assert!(said.contains("Camera 2 is shown"), "{said}");
    assert!(said.ends_with(", so cut to Camera 1 there"), "{said}");
}

/// Open the picked multi-camera clip, make `edits` inside, and go Back.
fn edit_inside(desktop: &mut Shell, edits: &[Request]) -> String {
    desktop.open_compound().unwrap();
    assert!(desktop.notice().contains("Each row here is one angle"));
    desktop.apply_requests(edits).unwrap();
    desktop.set_notice(String::new());
    desktop.close_compound().unwrap();
    desktop.notice().to_owned()
}

#[test]
fn a_camera_dragged_to_a_new_row_inside_stays_an_angle_and_back_says_so() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let (left, right) = cut_at(&mut desktop, 10);
    desktop.select(Some(right.clone()));
    let was = view(&desktop);
    let before = desktop.draft().unwrap().clone();
    let later = Micros(was.angles[1].starts.0 + SECOND);
    let said = edit_inside(
        &mut desktop,
        &[
            Request::InsertTrack {
                track_id: "stray".into(),
                kind: TrackType::Video,
            },
            Request::Move {
                segment_id: "close".into(),
                track_id: "stray".into(),
                start: later,
            },
        ],
    );
    assert_eq!(
        said,
        "The clip moved off its row stays with Camera 2, as each row is an angle"
    );
    let now = view(&desktop);
    assert_eq!(now.shown, was.shown);
    assert_eq!(now.angles.len(), was.angles.len());
    assert_eq!(now.angles[1].file, was.angles[1].file);
    assert_eq!(now.angles[1].starts.0, was.angles[1].starts.0 + SECOND);
    desktop.undo().unwrap();
    assert!(desktop.draft().unwrap() == &before, "one step");
    // Taken out, it goes, and what its cut shows instead is said.
    desktop.select(Some(right));
    let said = edit_inside(
        &mut desktop,
        &[Request::Remove {
            segment_id: "close".into(),
        }],
    );
    assert_eq!(
        said,
        "Camera 2 has no clip left, so it is not an angle any more; the cut that showed it shows Camera 1 now"
    );
    assert_eq!(view(&desktop).angles.len(), 2);
    // The recorder is the sound kept.
    desktop.select(Some(left));
    let said = edit_inside(
        &mut desktop,
        &[Request::Remove {
            segment_id: "mic".into(),
        }],
    );
    assert_eq!(
        said,
        "Sound 3 has no clip left, so it is not an angle any more; Camera 1 is heard now"
    );
}

#[test]
fn an_edit_inside_that_keeps_every_angle_says_nothing() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let said = edit_inside(
        &mut desktop,
        &[Request::SetVolume {
            segment_id: "mic".into(),
            volume: 0.5,
        }],
    );
    assert_eq!(said, "");
}

#[test]
fn a_camera_muted_by_a_sync_is_heard_again_when_it_is_chosen() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide", "close", "mic"]);
    desktop.start_sync(true).unwrap();
    land_job(&mut desktop);
    assert!(desktop.notice().contains("muted"), "{}", desktop.notice());
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    let quiet = |desktop: &Shell| -> Vec<bool> {
        let view = view(desktop);
        view.angles.iter().map(|angle| angle.turned_down).collect()
    };
    assert_eq!(quiet(&desktop), [true, true, false]);
    assert_eq!(view(&desktop).sound.as_deref(), Some("angle-3"));
    assert!(view(&desktop).heard_at_nothing().is_empty());
    let made = desktop.draft().unwrap().clone();
    one_step(&mut desktop, |desktop| {
        desktop.set_multicam_sound(None, true).unwrap();
        assert_eq!(
            desktop.notice(),
            "Turned Camera 1 and Camera 2 back up, as they were muted"
        );
    });
    assert_eq!(quiet(&desktop), [false; 3]);
    desktop.undo().unwrap();
    assert!(desktop.draft().unwrap() == &made);
    desktop.set_multicam_sound(Some("angle-1"), false).unwrap();
    assert_eq!(desktop.notice(), "Turned Camera 1 back up, as it was muted");
    // Heard, not only marked: the clip is as loud as a recording.
    let id = desktop.selected().unwrap().clone();
    assert!(desktop.clip_loudness_now(&id).unwrap() > -60.0);
}

#[test]
fn cameras_all_at_volume_0_are_said_to_be_silent_and_can_be_turned_up() {
    let temp = Temp::new();
    cameras(&temp.path);
    let mut desktop = opened(&temp, &["wide", "close"]);
    for id in ["wide", "close"] {
        desktop
            .apply(Request::SetVolume {
                segment_id: id.into(),
                volume: 0.0,
            })
            .unwrap();
    }
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    let heard = "Camera 1 is the one heard, and its volume is 0, so nothing is";
    assert!(desktop.notice().contains(heard), "{}", desktop.notice());
    assert_eq!(view(&desktop).heard_at_nothing(), ["Camera 1"]);
    // Asking for the same angle again is not nothing to do.
    desktop.set_multicam_sound(None, false).unwrap();
    assert!(view(&desktop).heard_at_nothing().is_empty());
}

#[test]
fn a_cut_changed_since_keeps_all_the_cuts_and_is_named() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let (left, right) = cut_at(&mut desktop, 10);
    desktop
        .apply(Request::SetVolume {
            segment_id: right.clone(),
            volume: 0.5,
        })
        .unwrap();
    let words = "the clips on the two sides of the cut at 10.0 s differ in speed, volume or look; make them the same first";
    for id in [&left, &right] {
        desktop.select(Some(id.clone()));
        refused(&mut desktop, words, Shell::remove_cuts);
    }
    desktop
        .apply(Request::SetVolume {
            segment_id: right,
            volume: 1.0,
        })
        .unwrap();
    desktop.select(Some(left));
    one_step(&mut desktop, |desktop| desktop.remove_cuts().unwrap());
    refused(
        &mut desktop,
        "this clip has no cuts to take out",
        Shell::remove_cuts,
    );
}

#[test]
fn a_clip_made_of_clips_is_not_replaced_and_says_what_is() {
    let temp = Temp::new();
    let mut desktop = made(&temp);
    let file = temp.path.join("other.wav");
    refused(
        &mut desktop,
        "a multi-camera clip has no file of its own; open it, right-click a camera's clip and choose Replace clip",
        |desktop| desktop.start_replace(&file),
    );
    assert!(desktop.job().is_none());
    // Inside it a camera's clip has one.
    desktop.open_compound().unwrap();
    desktop.select(Some("close".into()));
    desktop.ensure_replaceable().unwrap();
    desktop.close_compound().unwrap();
    desktop.select(Some("other".into()));
    desktop.ensure_replaceable().unwrap();
    desktop.create_compound().unwrap();
    assert!(desktop.compound_selected());
    refused(
        &mut desktop,
        "a compound clip has no file of its own; open it, right-click a clip in it and choose Replace clip",
        |desktop| desktop.start_replace(&file),
    );
}

#[test]
fn a_new_clip_is_not_heard_from_a_camera_whose_file_has_no_sound() {
    let temp = Temp::new();
    cameras(&temp.path);
    crate::shell::proxy::tests::source_movie(&temp.path.join("silent.mp4"));
    let mut project = opened(&temp, &[]).draft().unwrap().clone();
    let mut videos = project.materials.videos.iter_mut();
    let wide = videos.find(|video| video.id.as_str() == "wide").unwrap();
    wide.path = "silent.mp4".to_owned();
    Folder::new(project).save(&temp.path).unwrap();
    let mut desktop = opened(&temp, &["wide", "close"]);
    desktop.start_multicam().unwrap();
    land_job(&mut desktop);
    let view = view(&desktop);
    assert_eq!(view.sound.as_deref(), Some("angle-2"), "{view:?}");
    assert!(!view.angles[0].sounds && view.angles[1].sounds);
}
