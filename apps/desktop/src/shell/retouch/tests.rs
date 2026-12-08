use std::path::PathBuf;

use cutlass_model::{Draft, MaterialVideo, Micros, Segment, TimeRange, Track};
use cutlass_motion::{Seen, link_faces};
use cutlass_settings::Settings;
use cutlass_store::{ClipFaces, load_faces, save_faces};

use super::*;

/// A project with a movie clip `v` and a photo clip `p`, the movie's file
/// holding `movie` when there is one.
fn open(name: &str, movie: Option<&[u8]>) -> (Shell, PathBuf) {
    let temp = std::env::temp_dir().join(format!("cutlass-retouch-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut draft = Draft::empty("draft");
    draft.fps = 10.0;
    draft.duration = Micros(2_000_000);
    for (id, kind) in [("m", "video"), ("still", "photo")] {
        draft.materials.videos.push(MaterialVideo {
            id: id.into(),
            kind: kind.into(),
            width: 320,
            height: 180,
            duration: Micros(2_000_000),
            path: "walk.mp4".into(),
            ..MaterialVideo::default()
        });
    }
    let mut clip = Segment::new("v", "m", TimeRange::new(0, 2_000_000));
    clip.source_range = Some(TimeRange::new(0, 2_000_000));
    draft.tracks[0].segments.push(clip);
    let mut overlay = Track::main("overlay");
    overlay.kind = cutlass_model::TrackType::Video;
    overlay
        .segments
        .push(Segment::new("p", "still", TimeRange::new(0, 1_000_000)));
    draft.tracks.push(overlay);
    cutlass_store::Folder::new(draft).save(&temp).unwrap();
    if let Some(bytes) = movie {
        std::fs::write(temp.join("walk.mp4"), bytes).unwrap();
    }
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    (shell, temp)
}

/// Keep clip `v`'s faces, one in every sample, as a finished job would.
fn keep_faces(shell: &Shell, temp: &Path) {
    keep_faces_of(shell, temp, "v", 20);
}

/// Keep clip `id`'s faces, one in each of `samples`.
fn keep_faces_of(shell: &Shell, temp: &Path, id: &str, samples: usize) {
    let ask = faces_ask(shell.draft().unwrap(), Some(temp), &id.into()).unwrap();
    let seen = Seen {
        x0: 0.3,
        y0: 0.2,
        x1: 0.6,
        y1: 0.8,
        score: 0.9,
        points: [(0.4, 0.4), (0.5, 0.4), (0.45, 0.5), (0.4, 0.6), (0.5, 0.6)],
    };
    let faces = ClipFaces {
        width: 320,
        height: 180,
        track: link_faces(&vec![vec![seen]; samples]),
    };
    save_faces(temp, &ask.key(), &faces).unwrap();
}

fn land(shell: &mut Shell) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while shell.poll_job() && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[test]
fn a_clip_with_its_faces_takes_each_slider_at_once_and_undo_returns() {
    let (mut shell, temp) = open("found", Some(b"a movie"));
    keep_faces(&shell, &temp);
    shell.select(Some("v".into()));
    assert!(shell.skin().unwrap().is_identity());
    shell.set_skin(SkinKey::Smooth, 0.6).unwrap();
    assert!(shell.job().is_none(), "nothing to find");
    shell.set_skin(SkinKey::DarkCircles, 0.3).unwrap();
    let skin = shell.skin().unwrap();
    assert_eq!(skin.get(SkinKey::Smooth), 0.6);
    assert_eq!(skin.get(SkinKey::DarkCircles), 0.3);
    shell.set_skin(SkinKey::Smooth, 0.0).unwrap();
    assert_eq!(shell.skin().unwrap().get(SkinKey::Smooth), 0.0);
    shell.undo().unwrap();
    assert_eq!(shell.skin().unwrap().get(SkinKey::Smooth), 0.6);
    assert!(shell.retouch_progress().is_none());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_keyed_slider_is_keyed_where_the_playhead_is() {
    let (mut shell, temp) = open("keyed", Some(b"a movie"));
    keep_faces(&shell, &temp);
    shell.select(Some("v".into()));
    shell.set_skin(SkinKey::Even, 0.2).unwrap();
    shell
        .toggle_setting_key(KeyedSetting::Skin(SkinKey::Even))
        .unwrap();
    shell.seek(Micros(1_500_000));
    shell.set_skin(SkinKey::Even, 1.0).unwrap();
    assert_eq!(shell.skin().unwrap().get(SkinKey::Even), 1.0);
    shell.seek(Micros(750_000));
    let between = shell.skin().unwrap().get(SkinKey::Even);
    assert!(between > 0.2 && between < 1.0, "{between}");
    let keys = shell
        .setting_keys(KeyedSetting::Skin(SkinKey::Even))
        .unwrap();
    assert!(keys.before(Micros(750_000)).is_some() && keys.after(Micros(750_000)).is_some());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn nothing_selected_a_missing_file_or_a_wrong_value_is_refused() {
    let (mut shell, temp) = open("refused", None);
    assert!(shell.set_skin(SkinKey::Clear, 0.5).is_err());
    shell.select(Some("v".into()));
    assert!(
        shell.set_skin(SkinKey::Clear, 0.5).is_err(),
        "no file to read"
    );
    std::fs::write(temp.join("walk.mp4"), b"a movie").unwrap();
    keep_faces(&shell, &temp);
    for value in [-0.1, 1.2, f64::NAN] {
        assert!(shell.set_skin(SkinKey::Clear, value).is_err(), "{value}");
    }
    assert!(shell.skin().unwrap().is_identity());
    let _ = std::fs::remove_dir_all(&temp);
}

/// Set Smooth on clip `v` as the assistant and `cutlass mcp` do: a
/// request, not the inspector.
fn smooth_by_request(shell: &mut Shell, value: f64) {
    shell
        .apply(Request::SetSkin {
            segment_id: "v".into(),
            material_id: format!("skin-{value}").into(),
            key: "skin_smooth".into(),
            value,
        })
        .unwrap();
}

#[test]
fn a_slider_set_by_a_request_has_its_faces_found_by_the_next_poll_once() {
    let (mut shell, temp) = open("sweep", Some(b"a movie"));
    smooth_by_request(&mut shell, 0.6);
    assert!(shell.job().is_none(), "a request starts no job itself");
    let started = shell.poll_job();
    assert_eq!(
        started,
        face_detector_here(),
        "the faces are found when the detector is here"
    );
    if started {
        assert!(shell.retouch_progress().is_some());
        // The movie is not one, so the job fails.
        land(&mut shell);
    }
    assert!(shell.job().is_none());
    // A search that failed, or could not start, waits for the user.
    smooth_by_request(&mut shell, 0.8);
    assert!(!shell.poll_job(), "a failed search is not tried again");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_clip_whose_faces_are_kept_or_with_no_slider_is_not_searched() {
    let (mut shell, temp) = open("kept", Some(b"a movie"));
    assert!(!shell.poll_job(), "no slider, no search");
    keep_faces(&shell, &temp);
    smooth_by_request(&mut shell, 0.5);
    assert!(!shell.poll_job(), "the faces are kept");
    let _ = std::fs::remove_dir_all(&temp);
}

/// A second of a real movie with a face, its faces found by the job with
/// the face detector: the face is followed through every sample, and the
/// touch-up changes the frame there.
#[test]
#[ignore = "runs the face detector on a real 4K movie"]
fn the_job_finds_a_real_face_and_the_frame_is_touched_up_there() {
    let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/9489379-uhd_4096_2160_25fps.mp4");
    if !movie.is_file() || !face_detector_here() {
        eprintln!("skipped: the movie or the face detector is missing");
        return;
    }
    let temp = std::env::temp_dir().join(format!("cutlass-retouch-real-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
    cutlass_store::Folder::new(draft.clone())
        .save(&temp)
        .unwrap();
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    shell.select(Some("movie".into()));
    let started = std::time::Instant::now();
    shell.set_skin(SkinKey::Smooth, 1.0).unwrap();
    assert!(shell.retouch_progress().is_some());
    land(&mut shell);
    eprintln!("faces found in {:.1?}", started.elapsed());
    assert!(shell.job().is_none());
    let ask = faces_ask(shell.draft().unwrap(), Some(&temp), &"movie".into()).unwrap();
    let faces = load_faces(&temp, &ask.key()).unwrap();
    assert_eq!(faces.track.samples.len(), 10);
    let found = faces.track.samples.iter().filter(|s| !s.is_empty()).count();
    eprintln!(
        "a face in {found} of 10 samples: {:?}",
        faces.track.samples[0]
    );
    assert!(found >= 8, "{found}");
    let readers = crate::readers::installed_readers();
    let frame = |draft: &Draft| {
        cutlass_eval::frame_in(
            &cutlass_eval::Snapshot::new(draft),
            Micros(500_000),
            &mut cutlass_renderer_software::SoftwareDevice::new(),
            &readers,
            &mut cutlass_eval::OpenClips::new(),
            0,
            Some(&temp),
        )
        .unwrap()
        .rgba
    };
    let plain = frame(&draft);
    let touched = frame(shell.draft().unwrap());
    let changed = plain
        .chunks(4)
        .zip(touched.chunks(4))
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("{changed} pixels touched up");
    // CUTLASS_RETOUCH_DUMP names a folder to keep both frames in, to look
    // at.
    if let Some(dir) = std::env::var_os("CUTLASS_RETOUCH_DUMP") {
        for (name, rgba) in [("plain", &plain), ("touched", &touched)] {
            image::RgbaImage::from_raw(1920, 1080, rgba.clone())
                .unwrap()
                .save(PathBuf::from(&dir).join(format!("{name}.png")))
                .unwrap();
        }
    }
    assert!(changed > 2_000, "{changed}");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_photo_takes_the_skin_sliders_as_a_movie_does() {
    let (mut shell, temp) = open("photo", Some(b"a picture"));
    // Its one picture is one sample, whatever the clip's length.
    let ask = faces_ask(shell.draft().unwrap(), Some(&temp), &"p".into()).unwrap();
    assert!(ask.still);
    keep_faces_of(&shell, &temp, "p", 1);
    shell.select(Some("p".into()));
    assert!(shell.skin().unwrap().is_identity());
    shell.set_skin(SkinKey::Smooth, 0.5).unwrap();
    assert!(shell.job().is_none(), "the faces are kept: no search");
    assert_eq!(shell.skin().unwrap().get(SkinKey::Smooth), 0.5);
    shell.undo().unwrap();
    assert!(shell.skin().unwrap().is_identity());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_clip_searched_with_no_face_in_it_says_so() {
    let (mut shell, temp) = open("faceless", Some(b"a movie"));
    assert_eq!(shell.faces_found(), None, "nothing is selected");
    shell.select(Some("v".into()));
    assert_eq!(shell.faces_found(), Some(FacesFound::NotLooked));
    let ask = faces_ask(shell.draft().unwrap(), Some(&temp), &"v".into()).unwrap();
    let none = ClipFaces {
        width: 320,
        height: 180,
        track: link_faces(&vec![Vec::new(); 20]),
    };
    save_faces(&temp, &ask.key(), &none).unwrap();
    assert_eq!(shell.faces_found(), Some(FacesFound::NoFace));
    // The search is kept, so a slider starts no other.
    shell.set_skin(SkinKey::Smooth, 0.5).unwrap();
    assert!(shell.job().is_none());
    assert!(!shell.poll_job());
    keep_faces(&shell, &temp);
    assert_eq!(shell.faces_found(), Some(FacesFound::Faces));
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn opening_the_page_finds_the_clips_faces_once_before_any_slider() {
    let (mut shell, temp) = open("opened", Some(b"a movie"));
    shell.open_retouch();
    assert!(shell.job().is_none(), "nothing selected, nothing to find");
    shell.select(Some("v".into()));
    shell.open_retouch();
    let started = shell.job().is_some();
    assert_eq!(
        started,
        face_detector_here(),
        "the faces are found when the detector is here"
    );
    assert!(shell.skin().unwrap().is_identity(), "no slider was moved");
    if started {
        assert!(shell.retouch_progress().is_some());
        // The movie is not one, so the job fails; a stopped job ends the
        // same way.
        land(&mut shell);
        shell.open_retouch();
        assert!(shell.job().is_none(), "the page asks once while it shows");
        shell.leave_retouch();
        shell.open_retouch();
        assert!(shell.job().is_none(), "a failed search is not tried again");
    }
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn opening_the_page_on_a_clip_whose_faces_are_kept_starts_nothing() {
    let (mut shell, temp) = open("opened-kept", Some(b"a movie"));
    keep_faces(&shell, &temp);
    shell.select(Some("v".into()));
    shell.open_retouch();
    assert!(shell.job().is_none());
    let _ = std::fs::remove_dir_all(&temp);
}
