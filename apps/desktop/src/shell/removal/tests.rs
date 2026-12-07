use cutlass_effects::{DEFAULT_GROW, PickClick};
use cutlass_model::{Draft, MaterialVideo, Segment, TimeRange};
use cutlass_settings::Settings;
use cutlass_store::removed_file;

use super::*;

/// A project with a movie clip `v` on a 1920 by 1080 canvas, its file
/// holding a few bytes.
fn open(name: &str) -> (Shell, PathBuf) {
    let temp = std::env::temp_dir().join(format!("cutlass-removal-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut draft = Draft::empty("draft");
    draft.fps = 10.0;
    draft.duration = Micros(2_000_000);
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        width: 1920,
        height: 1080,
        duration: Micros(2_000_000),
        path: "walk.mp4".into(),
        ..MaterialVideo::default()
    });
    let mut clip = Segment::new("v", "m", TimeRange::new(0, 2_000_000));
    clip.source_range = Some(TimeRange::new(0, 2_000_000));
    draft.tracks[0].segments.push(clip);
    cutlass_store::Folder::new(draft).save(&temp).unwrap();
    std::fs::write(temp.join("walk.mp4"), b"a movie").unwrap();
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    shell.select(Some("v".into()));
    (shell, temp)
}

/// Keep clip `v`'s filled video as `removal` would have it made, as a
/// finished job would.
fn keep_removed(shell: &Shell, temp: &Path, removal: &Removal) {
    let ask = removal_ask_with(
        shell.draft().unwrap(),
        Some(temp),
        &"v".into(),
        removal.clone(),
    )
    .unwrap();
    let file = removed_file(temp, &ask.key(), &ask.range).unwrap();
    std::fs::write(file, b"a filled movie").unwrap();
}

fn picked(frame: i64, x: f64) -> Removal {
    Removal {
        picks: vec![Pick {
            frame: Micros(frame),
            clicks: vec![PickClick {
                x,
                y: 0.5,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        ..Removal::default()
    }
}

#[test]
fn strokes_painted_from_ai_remove_become_its_pick_not_remove_bgs() {
    let (mut shell, temp) = open("paint");
    shell.seek(Micros(500_000));
    shell.start_removal_painting().unwrap();
    assert_eq!(shell.pick_for(), PickFor::Removal);
    shell.paint_at(480.0, 540.0).unwrap();
    shell.paint_at(960.0, 540.0).unwrap();
    shell.end_stroke();
    let painting = shell.painting().unwrap().clone();
    let expected = Removal {
        picks: vec![Pick {
            frame: Micros(500_000),
            clicks: Vec::new(),
            brushes: painting.brushes,
        }],
        ..Removal::default()
    };
    keep_removed(&shell, &temp, &expected);
    shell.apply_painting().unwrap();
    assert_eq!(shell.removal(), Some(expected));
    assert_eq!(shell.matting(), None);
    assert!(shell.removed_made());
    assert!(shell.job().is_none(), "its filled video was there");

    // Remove BG's brush sends picks back to Remove BG.
    shell.start_painting().unwrap();
    assert_eq!(shell.pick_for(), PickFor::Matting);
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn grow_picks_and_clear_are_each_one_undo_step() {
    let (mut shell, temp) = open("edit");
    let first = picked(500_000, 0.25);
    keep_removed(&shell, &temp, &first);
    shell
        .put_removal("v".into(), Some(first.clone()), Vec::new())
        .unwrap();
    assert_eq!(shell.removal(), Some(first.clone()));

    let grown = Removal {
        grow: 0.75,
        ..first.clone()
    };
    keep_removed(&shell, &temp, &grown);
    shell.set_removal_grow(0.75).unwrap();
    assert_eq!(shell.removal(), Some(grown.clone()));
    assert!(shell.removed_made());

    let mut two = grown.clone();
    two.picks.push(picked(1_500_000, 0.5).picks.remove(0));
    keep_removed(&shell, &temp, &two);
    shell
        .add_removal_pick("v".into(), two.picks[1].clone(), Vec::new())
        .unwrap();
    assert_eq!(shell.removal(), Some(two.clone()));
    let rows = shell.removal_picks_listed();
    assert_eq!(
        rows.iter().map(|row| row.at).collect::<Vec<_>>(),
        vec![Some(Micros(500_000)), Some(Micros(1_500_000))]
    );

    shell.remove_removal_pick(Micros(1_500_000)).unwrap();
    assert_eq!(shell.removal(), Some(grown.clone()));
    shell.undo().unwrap();
    assert_eq!(shell.removal(), Some(two));
    shell.clear_removal().unwrap();
    assert_eq!(shell.removal(), None);
    shell.undo().unwrap();
    assert!(shell.removal().is_some());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn without_the_models_a_filled_video_that_is_needed_stores_nothing() {
    let (mut shell, temp) = open("no-model");
    if remove_models_here() {
        // This machine has the models: the job starts instead.
        let _ = std::fs::remove_dir_all(&temp);
        return;
    }
    let before = shell.draft().unwrap().clone();
    assert!(
        shell
            .put_removal("v".into(), Some(picked(500_000, 0.5)), Vec::new())
            .is_err()
    );
    assert_eq!(shell.draft().unwrap(), &before);
    // Both models are Apache-2.0, so the question names that licence
    // whichever of them is missing.
    assert!(remove_model_question().contains("Apache-2.0"));
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn opening_a_project_takes_out_the_filled_videos_no_clip_draws_from() {
    let (mut shell, temp) = open("prune");
    let temp: &Path = &temp;
    let now = picked(500_000, 0.5);
    keep_removed(&shell, temp, &now);
    shell
        .put_removal("v".into(), Some(now), Vec::new())
        .unwrap();
    keep_removed(&shell, temp, &picked(500_000, 0.75));
    let folder = temp.join("Resources/video_removed");
    let count = || std::fs::read_dir(&folder).unwrap().count();
    assert_eq!(count(), 2);
    shell.save().unwrap();
    drop(shell);
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(temp).unwrap();
    shell.select(Some("v".into()));
    assert_eq!(
        count(),
        1,
        "only the filled video the clip draws from stays"
    );
    assert!(shell.removed_made());
    let _ = std::fs::remove_dir_all(temp);
}

#[test]
fn the_fill_model_downloads_from_its_pinned_file() {
    assert_eq!(INPAINT_DOWNLOAD.file, cutlass_vision::INPAINT_SOURCE);
    assert!(
        INPAINT_DOWNLOAD
            .url
            .ends_with(cutlass_vision::INPAINT_SOURCE)
    );
    assert!(!INPAINT_DOWNLOAD.url.contains(char::is_whitespace));
    assert_eq!(INPAINT_DOWNLOAD.folder, INPAINT_FOLDER);
    assert_eq!(INPAINT_DOWNLOAD.sha256.len(), 64);
    assert_eq!(DEFAULT_GROW, Removal::default().grow);
}

/// The whole of AI remove on a real clip: three clicks on a dancer against
/// a green wall are followed through a second of it by SAM 2.1 tiny, each
/// frame is filled by LaMa, and the preview shows wall where she was.
/// Slow, so run by hand with `--ignored`; set `CUTLASS_REMOVE_OUT` to a
/// folder to keep the frames before and after.
#[test]
#[ignore = "reads a real clip and runs the real models"]
fn ai_remove_takes_a_dancer_out_of_a_real_clip() {
    let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let clip = local.join("6905095-hd_1920_1080_25fps.mp4");
    if !clip.is_file() || !remove_models_here() {
        return;
    }
    let temp = std::env::temp_dir().join(format!("cutlass-remove-real-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut draft = Draft::empty("draft");
    draft.fps = 25.0;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        width: 1920,
        height: 1080,
        duration: Micros(76_926_667),
        path: "dancer.mp4".into(),
        ..MaterialVideo::default()
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(2_000_000, 1_000_000));
    draft.tracks[0].segments.push(segment);
    cutlass_store::Folder::new(draft).save(&temp).unwrap();
    std::fs::copy(&clip, temp.join("dancer.mp4")).unwrap();
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    shell.select(Some("v".into()));
    shell.seek(Micros(0));
    let keep = |picture: &crate::shell::Picture, name: &str| {
        if let Some(out) = std::env::var_os("CUTLASS_REMOVE_OUT") {
            image::RgbaImage::from_raw(picture.width, picture.height, picture.rgba.clone())
                .unwrap()
                .save(PathBuf::from(out).join(name))
                .unwrap();
        }
    };
    let before = shell.preview_bytes().unwrap();
    keep(&before, "remove-before.png");
    // Face, torso and shorts on the frame at 2 s of the file.
    let points = [(0.444, 0.333), (0.417, 0.556), (0.417, 0.796)];
    let pick = Pick {
        frame: Micros(2_000_000),
        clicks: points
            .iter()
            .map(|&(x, y)| PickClick { x, y, keep: true })
            .collect(),
        brushes: Vec::new(),
    };
    shell
        .add_removal_pick("v".into(), pick, Vec::new())
        .unwrap();
    assert!(shell.remove_progress().is_some(), "a pick starts the job");
    let start = std::time::Instant::now();
    while shell.poll_job() && start.elapsed().as_secs() < 1800 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let took = start.elapsed();
    assert!(shell.removed_made(), "{:?}", shell.notice());
    shell.seek(Micros(0));
    let after = shell.preview_bytes().unwrap();
    keep(&after, "remove-after.png");
    for at in [400_000, 600_000, 800_000] {
        shell.seek(Micros(at));
        keep(
            &shell.preview_bytes().unwrap(),
            &format!("remove-after-{at}.png"),
        );
    }
    let (w, h) = (after.width as usize, after.height as usize);
    let pixel = |picture: &crate::shell::Picture, (x, y): (f64, f64)| {
        let at = ((y * h as f64) as usize * w + (x * w as f64) as usize) * 4;
        [
            i32::from(picture.rgba[at]),
            i32::from(picture.rgba[at + 1]),
            i32::from(picture.rgba[at + 2]),
        ]
    };
    let green = |[r, g, b]: [i32; 3]| g > r + 15 && g > b + 15;
    // A corner of the wall, untouched, stays as it was.
    let corner = (0.05, 0.1);
    let (a, b) = (pixel(&before, corner), pixel(&after, corner));
    assert!((0..3).all(|c| (a[c] - b[c]).abs() < 12), "{a:?} {b:?}");
    for point in points {
        let (was, now) = (pixel(&before, point), pixel(&after, point));
        eprintln!("{point:?}: {was:?} -> {now:?}");
        assert!(!green(was), "she was there: {was:?}");
        assert!(green(now), "wall where she was: {now:?}");
    }
    eprintln!("the AI remove job took {took:.2?}");
    let _ = std::fs::remove_dir_all(&temp);
}
