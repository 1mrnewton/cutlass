use cutlass_model::{
    Draft, MaterialAudio, MaterialVideo, Micros, Segment, TimeRange, Track, VideoStable,
};
use cutlass_motion::{Move, Path as CameraPath};
use cutlass_settings::Settings;

use super::*;

/// A project with a movie clip `v`, a photo clip `p` and a sound `a`.
fn open(name: &str, movie: Option<&[u8]>) -> (Shell, PathBuf) {
    let temp = std::env::temp_dir().join(format!("cutlass-stable-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut draft = Draft::empty("draft");
    draft.fps = 10.0;
    draft.duration = Micros(2_000_000);
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        width: 320,
        height: 180,
        duration: Micros(2_000_000),
        path: "walk.mp4".into(),
        ..MaterialVideo::default()
    });
    draft.materials.videos.push(MaterialVideo {
        id: "still".into(),
        kind: "photo".into(),
        path: "walk.mp4".into(),
        ..MaterialVideo::default()
    });
    draft.materials.audios.push(MaterialAudio {
        id: "tone".into(),
        ..MaterialAudio::default()
    });
    draft.tracks[0]
        .segments
        .push(Segment::new("v", "m", TimeRange::new(0, 2_000_000)));
    let mut overlay = Track::main("overlay");
    overlay.kind = cutlass_model::TrackType::Video;
    overlay
        .segments
        .push(Segment::new("p", "still", TimeRange::new(0, 1_000_000)));
    draft.tracks.push(overlay);
    let mut sound = Track::main("sound");
    sound.kind = cutlass_model::TrackType::Audio;
    sound
        .segments
        .push(Segment::new("a", "tone", TimeRange::new(0, 1_000_000)));
    draft.tracks.push(sound);
    cutlass_store::Folder::new(draft).save(&temp).unwrap();
    if let Some(bytes) = movie {
        std::fs::write(temp.join("walk.mp4"), bytes).unwrap();
    }
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    (shell, temp)
}

fn land(shell: &mut Shell) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while shell.poll_job() && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Keep a measured path for the movie, as a finished job would.
fn measured(shell: &Shell, temp: &Path) {
    let ask = stable_ask(shell.draft().unwrap(), Some(temp), &"v".into()).unwrap();
    let path = CameraPath {
        width: 320,
        height: 180,
        rate: ask.rate,
        moves: vec![
            Move {
                dx: 2.0,
                confidence: 1.0,
                ..Move::STILL
            };
            19
        ],
    };
    cutlass_store::save_camera_path(temp, &stable_key(&ask), &path).unwrap();
}

#[test]
fn a_measured_clip_takes_its_level_at_once_and_undo_returns() {
    let (mut shell, temp) = open("measured", Some(b"a movie"));
    measured(&shell, &temp);
    shell.select(Some("v".into()));
    assert_eq!(shell.stable_level(), 0);
    shell.set_stable(VideoStable::RECOMMENDED).unwrap();
    assert!(shell.job().is_none(), "nothing to measure");
    assert_eq!(shell.stable_level(), 2);
    shell.set_stable(VideoStable::MOST_STABLE).unwrap();
    assert_eq!(shell.stable_level(), 3);
    shell.set_stable(0).unwrap();
    assert_eq!(shell.stable_level(), 0);
    shell.undo().unwrap();
    assert_eq!(shell.stable_level(), 3);
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn an_unmeasured_clip_is_measured_as_a_job_and_a_failure_is_told() {
    let (mut shell, temp) = open("unmeasured", Some(b"not a movie at all"));
    shell.select(Some("v".into()));
    shell.set_stable(VideoStable::RECOMMENDED).unwrap();
    assert_eq!(shell.stable_level(), 2, "the level is stored straight away");
    let job = shell.job().unwrap();
    assert_eq!(job.label, STABILIZE_JOB);
    assert!(shell.stable_progress().is_some());
    // A second clip waits for the first job.
    assert!(shell.set_stable(VideoStable::MINIMUM_CUT).is_err());
    land(&mut shell);
    assert!(shell.job().is_none());
    assert!(shell.stable_progress().is_none());
    assert!(
        shell.notice().contains("could not be steadied"),
        "{}",
        shell.notice()
    );
    assert_eq!(shell.stable_level(), 2);
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_photo_a_sound_nothing_selected_or_a_missing_file_is_refused() {
    let (mut shell, temp) = open("refused", None);
    assert!(shell.set_stable(2).is_err(), "nothing selected");
    for id in ["p", "a"] {
        shell.select(Some(id.into()));
        assert!(shell.set_stable(2).is_err(), "{id}");
    }
    shell.select(Some("v".into()));
    let revision = shell.revision();
    assert!(
        shell.set_stable(2).is_err(),
        "the movie is not in the folder"
    );
    assert_eq!(shell.revision(), revision);
    assert!(shell.job().is_none());
    let _ = std::fs::remove_dir_all(&temp);
}

/// Steady clip `v` as the assistant does: the request alone.
fn asked(shell: &mut Shell) {
    shell
        .apply(Request::SetStable {
            segment_id: "v".into(),
            level: VideoStable::RECOMMENDED,
        })
        .unwrap();
}

#[test]
fn a_clip_steadied_by_a_request_or_at_a_new_frame_rate_is_measured() {
    let (mut shell, temp) = open("asked", Some(b"a movie"));
    measured(&shell, &temp);
    asked(&mut shell);
    assert!(!shell.poll_job(), "measured already");
    shell
        .apply(Request::SetFrameRate {
            fps: 25.0,
            drop_frame: false,
        })
        .unwrap();
    assert!(shell.poll_job(), "its path is for 10 frames a second");
    assert_eq!(shell.job().unwrap().label, STABILIZE_JOB);
    // It is no movie, so the job fails, is told once and not tried again.
    land(&mut shell);
    assert!(shell.notice().contains("could not be steadied"));
    assert!(!shell.poll_job());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_stopped_measure_waits_for_the_next_edit() {
    let (mut shell, temp) = open("stopped", Some(b"a movie"));
    asked(&mut shell);
    assert!(shell.poll_job());
    shell.cancel_job();
    land(&mut shell);
    assert!(!shell.poll_job(), "it was stopped by hand");
    let whole = TimeRange::new(0, 2_000_000);
    let (wanted, _) = shell.wanted(shell.draft().unwrap(), &[&whole], &[]);
    assert_eq!(wanted.len(), 1, "an export still makes it");
    asked_again(&mut shell);
    assert!(shell.poll_job());
    land(&mut shell);
    let _ = std::fs::remove_dir_all(&temp);
}

fn asked_again(shell: &mut Shell) {
    shell
        .apply(Request::SetStable {
            segment_id: "v".into(),
            level: VideoStable::MOST_STABLE,
        })
        .unwrap();
}

#[test]
fn a_clip_that_failed_stays_told_while_the_next_clip_is_measured() {
    let temp = std::env::temp_dir().join(format!("cutlass-stable-two-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut draft = Draft::empty("draft");
    draft.fps = 10.0;
    draft.duration = Micros(4_000_000);
    for (name, start) in [("first", 0), ("second", 2_000_000)] {
        draft.materials.videos.push(MaterialVideo {
            id: name.into(),
            kind: "video".into(),
            width: 320,
            height: 180,
            duration: Micros(2_000_000),
            path: format!("{name}.mp4").into(),
            stable: Some(VideoStable {
                level: VideoStable::RECOMMENDED,
                ..VideoStable::default()
            }),
            ..MaterialVideo::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new(name, name, TimeRange::new(start, 2_000_000)));
    }
    cutlass_store::Folder::new(draft).save(&temp).unwrap();
    // Both files are there and neither is a movie, so both jobs fail.
    for name in ["first", "second"] {
        std::fs::write(temp.join(format!("{name}.mp4")), b"not a movie at all").unwrap();
    }
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    // Nobody asks: the app looks for what the project lacks, one clip
    // after another, as it does for a project just opened.
    let mut most = 0;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let mut quiet = 0;
    while quiet < 5 && std::time::Instant::now() < until {
        if shell.poll_job() {
            quiet = 0;
            std::thread::sleep(std::time::Duration::from_millis(1));
        } else {
            quiet += 1;
        }
        most = most.max(shell.failed_jobs().count());
    }
    assert!(shell.job().is_none());
    let told: Vec<(String, String)> = shell
        .failed_jobs()
        .map(|(label, reason)| (label.to_owned(), reason.to_owned()))
        .collect();
    assert_eq!(told.len(), 2, "one for each clip: {told:?}");
    assert_eq!(most, 2);
    for (label, reason) in &told {
        assert_eq!(label, STABILIZE_JOB);
        assert!(reason.contains("could not be steadied"), "{reason}");
    }
    // Neither is tried again, so nothing else would have said so.
    assert!(!shell.poll_job());
    // The user's own try at one is another try, and clears them.
    shell.select(Some("first".into()));
    shell.set_stable(0).unwrap();
    shell.matte_failed.clear();
    shell.set_stable(VideoStable::RECOMMENDED).unwrap();
    assert_eq!(
        shell.job().map(|job| job.label),
        Some(STABILIZE_JOB.to_owned())
    );
    assert_eq!(shell.failed_jobs().count(), 0);
    land(&mut shell);
    let _ = std::fs::remove_dir_all(&temp);
}
