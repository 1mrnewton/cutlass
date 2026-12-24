use std::path::PathBuf;

use cutlass_effects::StrokeStyle;
use cutlass_model::{Draft, MaterialVideo, Micros, Segment, TimeRange, Track};
use cutlass_settings::Settings;
use cutlass_store::matte_file;

use super::*;

/// A project with a movie clip `v` and a photo clip `p` on a 1920 by 1080
/// canvas, the movie's file holding a few bytes.
fn open(name: &str) -> (Shell, PathBuf) {
    let temp = std::env::temp_dir().join(format!("cutlass-matting-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut draft = Draft::empty("draft");
    draft.fps = 10.0;
    draft.duration = Micros(2_000_000);
    for (id, kind) in [("m", "video"), ("still", "photo")] {
        draft.materials.videos.push(MaterialVideo {
            id: id.into(),
            kind: kind.into(),
            width: 1920,
            height: 1080,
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
    std::fs::write(temp.join("walk.mp4"), b"a movie").unwrap();
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    (shell, temp)
}

/// Keep clip `v`'s matte as `matting` would have it made, as a finished
/// job would.
fn keep_matte(shell: &Shell, temp: &Path, matting: &Matting) {
    let ask = matte_ask_with(
        shell.draft().unwrap(),
        Some(temp),
        &"v".into(),
        matting.clone(),
    )
    .unwrap();
    let file = matte_file(temp, &ask.key(), &ask.range).unwrap();
    std::fs::write(file, b"a matte movie").unwrap();
}

#[test]
fn auto_removal_with_its_matte_takes_its_edge_and_outline_at_once_and_undo_returns() {
    let (mut shell, temp) = open("auto");
    keep_matte(&shell, &temp, &Matting::auto());
    shell.select(Some("v".into()));
    assert_eq!(shell.matting(), None);
    assert!(!shell.matte_made());
    shell.set_auto_removal(true).unwrap();
    assert!(shell.job().is_none(), "nothing to make");
    assert_eq!(shell.matting(), Some(Matting::auto()));
    assert!(shell.matte_made());
    shell.set_matting_edge(0.4, 0.2).unwrap();
    shell
        .set_matting_stroke(Some(Stroke::new(StrokeStyle::Glow)))
        .unwrap();
    let edged = shell.matting().unwrap();
    assert_eq!((edged.feather, edged.clean_up), (0.4, 0.2));
    assert_eq!(edged.stroke.unwrap().style, StrokeStyle::Glow);
    assert!(
        shell.job().is_none(),
        "the edge and outline need no new matte"
    );
    shell.set_auto_removal(false).unwrap();
    assert_eq!(shell.matting(), None);
    shell.undo().unwrap();
    assert_eq!(
        shell.matting().unwrap().stroke.unwrap().style,
        StrokeStyle::Glow
    );
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn nothing_selected_or_an_edge_with_no_removal_is_refused_and_a_photo_is_taken() {
    let (mut shell, temp) = open("refused");
    shell.select(Some("p".into()));
    assert_eq!(shell.matting_segment().ok(), Some("p".into()));
    shell.select(None);
    assert!(shell.set_auto_removal(true).is_err());
    shell.select(Some("v".into()));
    assert!(shell.set_matting_edge(0.5, 0.0).is_err());
    assert!(shell.set_matting_stroke(None).is_err());
    assert_eq!(shell.matting(), None);
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn without_the_model_a_matte_that_is_needed_stores_nothing() {
    let (mut shell, temp) = open("no-model");
    shell.select(Some("v".into()));
    if auto_model_here() {
        // This machine has the model: the job starts instead.
        let _ = std::fs::remove_dir_all(&temp);
        return;
    }
    let before = shell.draft().unwrap().clone();
    assert!(shell.set_auto_removal(true).is_err());
    assert_eq!(shell.draft().unwrap(), &before);
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn painted_strokes_become_one_pick_on_the_painted_frame() {
    let (mut shell, temp) = open("paint");
    shell.select(Some("v".into()));
    shell.seek(Micros(500_000));
    shell.start_painting().unwrap();
    shell.set_brush_size(0.0);
    // Across the canvas's middle, on a clip that fills it.
    shell.paint_at(480.0, 540.0).unwrap();
    shell.paint_at(960.0, 540.0).unwrap();
    shell.paint_at(960.0, 540.0).unwrap();
    shell.end_stroke();
    shell.set_brush(true, false);
    shell.paint_at(100.0, 100.0).unwrap();
    shell.end_stroke();
    let painting = shell.painting().unwrap();
    assert_eq!(painting.brushes.len(), 2);
    assert_eq!(painting.brushes[0].points, vec![[0.25, 0.5], [0.5, 0.5]]);
    assert!(painting.brushes[0].keep && !painting.brushes[0].smart);
    assert!(!painting.brushes[1].keep && painting.brushes[1].smart);
    assert!((painting.brushes[0].radius - BRUSH_SMALLEST).abs() < 1e-12);
    // The preview's copy, in canvas pixels: the frame fills the canvas
    // pixel for pixel, so the brush is its share of 1080.
    assert_eq!(painting.trails.len(), 2);
    assert_eq!(
        painting.trails[0].points,
        vec![(480.0, 540.0), (960.0, 540.0)]
    );
    assert!((painting.trails[0].radius - BRUSH_SMALLEST * 1080.0).abs() < 1e-6);
    assert!(!painting.trails[1].keep);
    let reach = shell.brush_on_canvas(960.0, 540.0).unwrap();
    assert!((reach - BRUSH_SMALLEST * 1080.0).abs() < 1e-6, "{reach}");
    shell.undo_stroke();
    assert_eq!(shell.painting().unwrap().brushes.len(), 1);
    assert_eq!(shell.painting().unwrap().trails.len(), 1);

    let expected = Matting {
        mode: MattingMode::Custom,
        picks: vec![Pick {
            frame: shell.painting().unwrap().source,
            clicks: Vec::new(),
            brushes: shell.painting().unwrap().brushes.clone(),
        }],
        ..Matting::default()
    };
    keep_matte(&shell, &temp, &expected);
    shell.apply_painting().unwrap();
    assert!(shell.painting().is_none());
    assert_eq!(shell.matting(), Some(expected));
    assert!(shell.job().is_none(), "its matte was there");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn painting_nothing_applies_nothing() {
    let (mut shell, temp) = open("paint-nothing");
    shell.select(Some("v".into()));
    shell.start_painting().unwrap();
    shell.apply_painting().unwrap();
    assert!(shell.painting().is_none());
    assert_eq!(shell.matting(), None);
    assert!(shell.paint_at(1.0, 1.0).is_err(), "not painting");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn picks_merge_by_frame_in_time_order() {
    let at = |frame: i64, x: f64| Pick {
        frame: Micros(frame),
        clicks: vec![PickClick {
            x,
            y: 0.5,
            keep: true,
        }],
        brushes: Vec::new(),
    };
    let mut picks = Vec::new();
    merge_pick(&mut picks, at(300, 0.1));
    merge_pick(&mut picks, at(100, 0.2));
    merge_pick(&mut picks, at(300, 0.3));
    let frames: Vec<i64> = picks.iter().map(|pick| pick.frame.0).collect();
    assert_eq!(frames, vec![100, 300]);
    assert_eq!(picks[1].clicks.len(), 2);
}

#[test]
fn a_clip_point_is_a_unit_point_of_its_frame() {
    assert_eq!(unit_of_clip((-1.0, 1.0)), (0.0, 0.0));
    assert_eq!(unit_of_clip((1.0, -1.0)), (1.0, 1.0));
    assert_eq!(unit_of_clip((0.0, 0.0)), (0.5, 0.5));
    assert_eq!(unit_of_clip((3.0, -3.0)), (1.0, 1.0));
}

#[test]
fn auto_removal_names_its_mattes_by_the_model_that_makes_them() {
    // A matte is found by the model's name, so eval's name for Auto
    // removal's model has to be the one the loaded model gives, at the
    // side it is loaded at.
    assert_eq!(
        cutlass_eval::MATTE_AUTO_MODEL,
        format!("birefnet-lite-{}", cutlass_vision::MATTING_SIDE)
    );
    assert_eq!(AUTO_WEIGHTS, cutlass_vision::MATTING_WEIGHTS);
    assert_eq!(
        cutlass_eval::MATTE_FOLLOW_MODEL,
        cutlass_vision::FOLLOW_MODEL
    );
    assert_eq!(FOLLOW_WEIGHTS, cutlass_vision::FOLLOW_WEIGHTS);
}

#[test]
fn a_missing_model_is_refused_with_a_reason() {
    let empty = std::env::temp_dir().join(format!("cutlass-no-matter-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&empty);
    let Err(reason) = load_matter(&empty, cutlass_vision::Compute::Cpu) else {
        panic!("an empty folder has no model");
    };
    assert!(!reason.is_empty());
    let Err(reason) = load_follower(&empty, cutlass_vision::Compute::Cpu) else {
        panic!("an empty folder has no follower");
    };
    assert!(!reason.is_empty());
    let _ = std::fs::remove_dir_all(&empty);
}

/// The whole of Auto removal on a real clip, as the window does it: the
/// switch starts the job with BiRefNet_lite, the job lands its matte, and
/// the preview shows the children with the room gone, then with an edge
/// and an outline. Slow, so run by hand with `--ignored`; set
/// `CUTLASS_MATTE_OUT` to a folder to keep the frames.
#[test]
#[ignore = "reads a real clip and runs the real model"]
fn auto_removal_cuts_a_real_clip_in_the_preview() {
    let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let clip = local.join("7150172-hd_720_1280_50fps.mp4");
    if !clip.is_file() || !auto_model_here() {
        return;
    }
    let temp = std::env::temp_dir().join(format!("cutlass-matting-real-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut draft = Draft::empty("draft");
    draft.fps = 25.0;
    (draft.canvas_config.width, draft.canvas_config.height) = (720, 1280);
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        width: 720,
        height: 1280,
        duration: Micros(7_820_000),
        path: "party.mp4".into(),
        ..MaterialVideo::default()
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(2_000_000, 1_000_000));
    draft.tracks[0].segments.push(segment);
    cutlass_store::Folder::new(draft).save(&temp).unwrap();
    std::fs::copy(&clip, temp.join("party.mp4")).unwrap();
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    shell.select(Some("v".into()));
    shell.seek(Micros(500_000));
    let grey = |picture: &crate::shell::Picture, x: u32, y: u32| {
        let at = ((y * picture.width + x) * 4) as usize;
        let px = &picture.rgba[at..at + 4];
        (u32::from(px[0]) + u32::from(px[1]) + u32::from(px[2])) / 3
    };
    let keep = |picture: &crate::shell::Picture, name: &str| {
        if let Some(out) = std::env::var_os("CUTLASS_MATTE_OUT") {
            image::RgbaImage::from_raw(picture.width, picture.height, picture.rgba.clone())
                .unwrap()
                .save(PathBuf::from(out).join(name))
                .unwrap();
        }
    };
    // The wall above the children, and the front girl's face.
    let (wall, face) = ((360, 60), (315, 645));
    let before = shell.preview_bytes().unwrap();
    keep(&before, "preview-before.png");
    assert!(grey(&before, wall.0, wall.1) > 150, "the wall is light");

    shell.set_auto_removal(true).unwrap();
    assert!(
        shell.matte_progress().is_some(),
        "the switch starts the job"
    );
    let start = std::time::Instant::now();
    while shell.poll_job() && start.elapsed().as_secs() < 600 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let took = start.elapsed();
    assert!(shell.matte_made(), "{:?}", shell.notice());
    let cut = shell.preview_bytes().unwrap();
    keep(&cut, "preview-cut.png");
    assert!(grey(&cut, wall.0, wall.1) < 20, "the wall is gone");
    assert!(
        grey(&cut, face.0, face.1).abs_diff(grey(&before, face.0, face.1)) < 12,
        "the face stays"
    );

    shell.set_matting_edge(0.3, 0.2).unwrap();
    shell
        .set_matting_stroke(Some(Stroke::new(StrokeStyle::Paper)))
        .unwrap();
    assert!(
        shell.job().is_none(),
        "the edge and outline need no new matte"
    );
    let outlined = shell.preview_bytes().unwrap();
    keep(&outlined, "preview-outlined.png");
    assert_ne!(outlined.rgba, cut.rgba);
    eprintln!("the matte job took {took:.2?}");

    // A wider trim: the new stretch has no matte, so one is made by itself
    // and the frame past the old end is cut too.
    shell
        .apply(Request::Trim {
            segment_id: "v".into(),
            edge: cutlass_session::TrimEdge::End,
            time: Micros(1_500_000),
        })
        .unwrap();
    assert!(!shell.matte_made());
    let start = std::time::Instant::now();
    while shell.poll_job() && start.elapsed().as_secs() < 600 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(shell.matte_made(), "{:?}", shell.notice());
    shell.seek(Micros(1_300_000));
    let later = shell.preview_bytes().unwrap();
    keep(&later, "preview-after-trim.png");
    assert!(
        grey(&later, wall.0, wall.1) < 20,
        "the wall is gone past the old end"
    );

    // The export cuts it the same: an H.264 movie of the whole clip, read
    // back with Cutlass's own decoders.
    let movie = temp.join("cut.mp4");
    shell
        .export(crate::shell::ExportRequest {
            path: movie.clone(),
            short_side: 720,
            ..crate::shell::ExportRequest::default()
        })
        .unwrap();
    let start = std::time::Instant::now();
    while shell.poll_job() && start.elapsed().as_secs() < 600 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(movie.is_file(), "{:?}", shell.notice());
    let readers = crate::readers::installed_readers();
    let mut media = readers.open(&movie).unwrap();
    for (at, name) in [(500_000, "export-0.5s.png"), (1_300_000, "export-1.3s.png")] {
        let held = media
            .decode_at(Micros(at), &TimeRange::new(0, 1_500_000))
            .unwrap();
        let Ok(cutlass_picture::Picture::Cpu(picture)) =
            cutlass_engine::decoded_picture(&held.frame)
        else {
            panic!("an exported picture in memory");
        };
        let frame = crate::shell::Picture {
            width: picture.width(),
            height: picture.height(),
            rgba: picture.rgba().to_vec(),
        };
        keep(&frame, name);
        assert_eq!((frame.width, frame.height), (720, 1280));
        assert!(
            grey(&frame, wall.0, wall.1) < 20,
            "the export drops the wall at {at}"
        );
        assert!(
            grey(&frame, face.0, face.1) > 60,
            "the export keeps her at {at}"
        );
    }
    let _ = std::fs::remove_dir_all(&temp);
}

/// The whole of Custom removal on a real clip: three clicks on a dancer
/// against a green wall on the clip's first frame are followed through a
/// second of it by SAM 2.1 tiny, and the preview half a second on shows
/// her with the wall gone. Slow, so run by hand with `--ignored`; set
/// `CUTLASS_MATTE_OUT` to a folder to keep the frames.
#[test]
#[ignore = "reads a real clip and runs the real model"]
fn custom_removal_follows_real_clicks_through_a_clip() {
    let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let clip = local.join("6905095-hd_1920_1080_25fps.mp4");
    if !clip.is_file() || !follow_model_here() {
        return;
    }
    let temp = std::env::temp_dir().join(format!("cutlass-follow-real-{}", std::process::id()));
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
    shell.seek(Micros(500_000));
    let keep = |picture: &crate::shell::Picture, name: &str| {
        if let Some(out) = std::env::var_os("CUTLASS_MATTE_OUT") {
            image::RgbaImage::from_raw(picture.width, picture.height, picture.rgba.clone())
                .unwrap()
                .save(PathBuf::from(out).join(name))
                .unwrap();
        }
    };
    // Face, torso and shorts on the frame at 2 s of the file.
    let click = |x: f64, y: f64| PickClick { x, y, keep: true };
    let pick = Pick {
        frame: Micros(2_000_000),
        clicks: vec![
            click(0.444, 0.333),
            click(0.417, 0.556),
            click(0.417, 0.796),
        ],
        brushes: Vec::new(),
    };
    shell.add_pick("v".into(), pick, Vec::new()).unwrap();
    assert!(shell.matte_progress().is_some(), "a pick starts the job");
    let start = std::time::Instant::now();
    while shell.poll_job() && start.elapsed().as_secs() < 900 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let took = start.elapsed();
    assert!(shell.matte_made(), "{:?}", shell.notice());
    let cut = shell.preview_bytes().unwrap();
    keep(&cut, "follow-cut.png");
    let (w, h) = (cut.width as usize, cut.height as usize);
    let opaque = |x: usize, y: usize| cut.rgba[(y * w + x) * 4 + 3] > 128;
    let kept = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .filter(|&(x, y)| opaque(x, y))
        .count();
    let left = (0..h)
        .flat_map(|y| (0..w / 4).map(move |x| (x, y)))
        .filter(|&(x, y)| opaque(x, y))
        .count();
    let share = kept as f64 / (w * h) as f64;
    // She fills a slice of the frame's middle; the wall left of her is gone.
    assert!((0.03..0.3).contains(&share), "{share}");
    assert!(left < w * h / 400, "{left} kept left of her");
    eprintln!("the follow job took {took:.2?}, {share:.3} of the frame kept");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_wider_trim_makes_the_matte_again_once() {
    let (mut shell, temp) = open("sweep");
    shell.select(Some("v".into()));
    let trim = |shell: &mut Shell, end: i64| {
        shell
            .apply(Request::Trim {
                segment_id: "v".into(),
                edge: cutlass_session::TrimEdge::End,
                time: Micros(end),
            })
            .unwrap();
    };
    trim(&mut shell, 1_000_000);
    keep_matte(&shell, &temp, &Matting::auto());
    if !auto_model_here() {
        let _ = std::fs::remove_dir_all(&temp);
        return;
    }
    shell.set_auto_removal(true).unwrap();
    assert!(shell.job().is_none(), "its matte was there");
    assert!(!shell.poll_job(), "nothing is missing");
    // Wider than the matte: the job starts on the next poll, by itself.
    trim(&mut shell, 2_000_000);
    assert!(!shell.matte_made());
    assert!(shell.poll_job(), "the missing matte is being made");
    assert!(shell.matte_progress().is_some());
    // The movie here is a few bytes, so the job fails, and is not tried
    // again on the next edit.
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while shell.poll_job() && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(shell.job().is_none());
    shell.set_matting_edge(0.5, 0.0).unwrap();
    assert!(!shell.poll_job(), "a failed matte waits for the user");
    shell.make_matte().unwrap();
    assert!(shell.matte_progress().is_some(), "Make matte tries again");
    while shell.poll_job() && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let _ = std::fs::remove_dir_all(&temp);
}

/// A downloaded BiRefNet_lite file is the weights Auto removal loads, kept
/// where it landed, and an earlier version's converted file goes. Uses the
/// copy in `local-files`; run by hand.
#[test]
#[ignore = "copies and loads the real 178 MB weights"]
fn downloaded_weights_are_loaded_as_published() {
    let published = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/models/matting/hf/model.safetensors");
    if !published.is_file() {
        return;
    }
    let folder = std::env::temp_dir().join(format!("cutlass-install-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    let download = folder.join(AUTO_DOWNLOAD.file);
    std::fs::copy(&published, &download).unwrap();
    std::fs::write(folder.join("birefnet_lite.bpk"), b"old").unwrap();
    install_weights(&download, &folder, false).unwrap();
    assert!(download.exists(), "the download is the weights");
    assert!(
        !folder.join("birefnet_lite.bpk").exists(),
        "the old file goes"
    );
    assert!(load_matter(&folder, cutlass_vision::Compute::Cpu).is_ok());
    let _ = std::fs::remove_dir_all(&folder);
}

#[test]
fn bad_weights_are_refused_and_kept_for_a_look() {
    let folder = std::env::temp_dir().join(format!("cutlass-bad-install-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    let download = folder.join(FOLLOW_DOWNLOAD.file);
    std::fs::write(&download, b"not weights").unwrap();
    assert!(install_weights(&download, &folder, true).is_err());
    assert!(!folder.join(FOLLOW_WEIGHTS).exists());
    assert!(download.exists(), "a refused download is left to look at");
    let _ = std::fs::remove_dir_all(&folder);
}

#[test]
fn picks_are_listed_where_the_timeline_shows_them_and_one_can_be_taken_out() {
    let (mut shell, temp) = open("picks");
    shell.select(Some("v".into()));
    let pick = |frame: i64, clicks: usize| Pick {
        frame: Micros(frame),
        clicks: vec![
            PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            };
            clicks
        ],
        brushes: Vec::new(),
    };
    let both = Matting {
        mode: MattingMode::Custom,
        picks: vec![pick(500_000, 2), pick(1_500_000, 1)],
        ..Matting::default()
    };
    let later = Matting {
        picks: vec![pick(1_500_000, 1)],
        ..both.clone()
    };
    // Both mattes are kept already, so no model is needed.
    keep_matte(&shell, &temp, &both);
    keep_matte(&shell, &temp, &later);
    shell.put_matting("v".into(), Some(both.clone())).unwrap();
    assert_eq!(
        shell.picks_listed(),
        vec![
            PickRow {
                frame: Micros(500_000),
                at: Some(Micros(500_000)),
                clicks: 2,
                strokes: 0,
            },
            PickRow {
                frame: Micros(1_500_000),
                at: Some(Micros(1_500_000)),
                clicks: 1,
                strokes: 0,
            },
        ]
    );

    shell.remove_pick(Micros(500_000)).unwrap();
    assert_eq!(shell.matting(), Some(later));
    assert!(shell.remove_pick(Micros(500_000)).is_err(), "already gone");
    shell.remove_pick(Micros(1_500_000)).unwrap();
    assert_eq!(shell.matting(), None, "no pick left: Custom removal is off");
    assert!(shell.picks_listed().is_empty());
    shell.undo().unwrap();
    shell.undo().unwrap();
    assert_eq!(shell.matting(), Some(both), "each removal is one undo step");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn opening_a_project_takes_out_the_mattes_no_clip_draws_with() {
    let (mut shell, temp) = open("prune");
    let temp: &Path = &temp;
    shell.select(Some("v".into()));
    let auto = Matting::auto();
    keep_matte(&shell, temp, &auto);
    shell.put_matting("v".into(), Some(auto)).unwrap();
    // A matte from picks the clip no longer has, and one a job left half
    // written.
    let old = Matting {
        mode: MattingMode::Custom,
        picks: vec![Pick {
            frame: Micros(500_000),
            clicks: vec![PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        ..Matting::default()
    };
    keep_matte(&shell, temp, &old);
    let folder = temp.join("Resources/video_matte");
    std::fs::write(folder.join("half.part"), b"half").unwrap();
    let count = || std::fs::read_dir(&folder).unwrap().count();
    assert_eq!(count(), 3);
    shell.save().unwrap();
    // Opened again, as the next launch would.
    let reopen = |shell: Shell| {
        drop(shell);
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(temp).unwrap();
        shell.select(Some("v".into()));
        shell
    };
    let shell = reopen(shell);
    assert_eq!(count(), 1, "only the matte the clip draws with stays");
    assert!(shell.matte_made());

    // With the clip's file gone, every matte stays until it is back.
    keep_matte(&shell, temp, &old);
    std::fs::rename(temp.join("walk.mp4"), temp.join("away.mp4")).unwrap();
    let shell = reopen(shell);
    assert_eq!(count(), 2);
    drop(shell);
    let _ = std::fs::remove_dir_all(temp);
}

#[test]
fn a_body_effect_asks_for_its_clips_subject_and_keeps_that_matte() {
    let (mut shell, temp) = open("body");
    let temp: &Path = &temp;
    shell.select(Some("v".into()));
    let card = format!("{}recipe/neon-outline", cutlass_editor::EFFECT_CARD_PREFIX);
    shell.add_effect(&card).unwrap();
    let effect = shell.selected().unwrap().clone();
    // No Remove BG on the clip, yet its subject's matte is wanted: the one
    // Auto removal would make.
    let wanted = shell.missing_matte(temp);
    if auto_model_here() {
        let (ask, body) = wanted.expect("the subject's matte is wanted");
        assert!(body, "its job is named for the person, not Remove BG");
        let auto = matte_ask_with(
            shell.draft().unwrap(),
            Some(temp),
            &"v".into(),
            Matting::auto(),
        )
        .unwrap();
        assert_eq!(ask.key(), auto.key());
    } else {
        assert!(wanted.is_none(), "no model, no job");
    }
    keep_matte(&shell, temp, &Matting::auto());
    assert!(shell.missing_matte(temp).is_none());
    shell.save().unwrap();
    let folder = temp.join("Resources/video_matte");
    let count = || std::fs::read_dir(&folder).unwrap().count();
    let reopen = |shell: Shell| {
        drop(shell);
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(temp).unwrap();
        shell
    };
    let mut shell = reopen(shell);
    assert_eq!(count(), 1, "the subject's matte stays");
    // With the effect gone, nothing draws with it.
    shell.select(Some(effect));
    shell.delete_target().unwrap();
    shell.save().unwrap();
    let shell = reopen(shell);
    assert_eq!(count(), 0);
    drop(shell);
    let _ = std::fs::remove_dir_all(temp);
}

/// A project whose only clip is a compound holding a photo with Remove BG,
/// on a small canvas.
fn open_grouped(name: &str) -> (Shell, PathBuf) {
    open_grouped_with(name, |inner| {
        inner
            .materials
            .common_mask
            .push(cutlass_model::RawMaterial {
                id: "r".into(),
                kind: cutlass_effects::MATTING.into(),
                fields: Matting::auto().to_fields(),
            });
        inner.tracks[0].segments[0]
            .extra_material_refs
            .push("r".into());
    })
}

/// A project whose only clip, `g`, is a compound holding a photo `p`, with
/// what `edit` does to the compound's own draft.
pub(in crate::shell) fn open_grouped_with(
    name: &str,
    edit: impl FnOnce(&mut Draft),
) -> (Shell, PathBuf) {
    let temp = std::env::temp_dir().join(format!("cutlass-grouped-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut inner = Draft::empty("inner");
    inner.fps = 10.0;
    inner.canvas_config.width = 16;
    inner.canvas_config.height = 16;
    inner.duration = Micros(300_000);
    inner.materials.videos.push(MaterialVideo {
        id: "still".into(),
        kind: "photo".into(),
        width: 16,
        height: 16,
        duration: Micros(300_000),
        path: "pattern.png".into(),
        ..MaterialVideo::default()
    });
    let mut photo = Segment::new("p", "still", TimeRange::new(0, 300_000));
    photo.source_range = Some(TimeRange::new(0, 300_000));
    inner.tracks[0].segments.push(photo);
    edit(&mut inner);
    let mut draft = Draft::empty("draft");
    draft.fps = 10.0;
    draft.canvas_config = inner.canvas_config.clone();
    draft.duration = Micros(300_000);
    let mut group = Segment::new("g", "inside", TimeRange::new(0, 300_000));
    group.source_range = Some(TimeRange::new(0, 300_000));
    draft.tracks[0].segments.push(group);
    draft.materials.drafts.push(cutlass_model::MaterialDraft {
        id: "inside".into(),
        draft: Some(Box::new(inner)),
        ..cutlass_model::MaterialDraft::default()
    });
    cutlass_store::Folder::new(draft).save(&temp).unwrap();
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png"),
        temp.join("pattern.png"),
    )
    .unwrap();
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    (shell, temp)
}

/// The matte the grouped photo wants.
fn grouped_ask(shell: &Shell, temp: &Path) -> MatteAsk {
    let mut missing = missing_mattes(shell.draft().unwrap(), temp, None);
    assert_eq!(missing.len(), 1);
    missing.remove(0).ask
}

#[test]
fn a_clip_only_inside_a_group_gets_its_matte_looked_for() {
    let (mut shell, temp) = open_grouped("sweep");
    let ask = grouped_ask(&shell, &temp);
    if auto_model_here() {
        assert_eq!(shell.missing_matte(&temp), Some((ask.clone(), false)));
    } else {
        assert!(shell.missing_matte(&temp).is_none(), "no model, no job");
    }
    // One that could not be made is not tried again.
    shell.hold_matte(&ask);
    assert!(shell.missing_matte(&temp).is_none());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn an_export_or_a_look_that_shows_a_grouped_clip_uncut_names_it() {
    let (mut shell, temp) = open_grouped("named");
    let ask = grouped_ask(&shell, &temp);
    // While its matte can still be made, a look says to wait and a PNG,
    // written at once, is refused.
    let png = |shell: &mut Shell, name: &str| {
        shell.export(crate::shell::ExportRequest {
            path: temp.join(name),
            short_side: 480,
            codec: cutlass_decode::CodecId::Png,
            ..crate::shell::ExportRequest::default()
        })
    };
    if auto_model_here() {
        let looked = shell.look(None, None).unwrap();
        assert!(looked.missing.contains("still in p"), "{}", looked.missing);
        assert!(looked.missing.contains("still being made"));
        let refused = png(&mut shell, "early.png").unwrap_err().to_string();
        assert!(refused.contains("still being removed"), "{refused}");
        assert!(!temp.join("early.png").exists());
    }
    shell.hold_matte(&ask);
    png(&mut shell, "out.png").unwrap();
    assert!(!shell.export_unmade().is_empty());
    let wrote = shell.export_wrote(&temp.join("out.png"));
    assert!(wrote.contains("the background is still in p"), "{wrote}");
    let still = temp.join("still.png");
    shell.export_still(&still).unwrap();
    crate::shell::tests::land_job(&mut shell);
    assert!(still.is_file());
    assert!(
        shell.notice().contains("the background is still in p"),
        "{}",
        shell.notice()
    );

    // With its matte made, nothing is named.
    std::fs::copy(
        temp.join("pattern.png"),
        matte_file(&temp, &ask.key(), &ask.range).unwrap(),
    )
    .unwrap();
    png(&mut shell, "cut.png").unwrap();
    assert!(shell.export_unmade().is_empty());
    assert_eq!(shell.look(None, None).unwrap().missing, "");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_held_slider_looks_for_missing_mattes_only_once_it_is_let_go() {
    let (mut shell, temp) = open("held");
    shell.poll_job();
    let before = shell.matte_swept;
    assert_eq!(before, shell.revision(), "looked for as the project opened");
    shell.select(Some("v".into()));
    shell.hold_edits(true);
    for opacity in [0.9, 0.8, 0.7] {
        shell.set_opacity(opacity).unwrap();
        shell.poll_job();
        assert_ne!(shell.revision(), before);
        assert_eq!(shell.matte_swept, before, "at {opacity}");
    }
    shell.hold_edits(false);
    shell.poll_job();
    assert_eq!(shell.matte_swept, shell.revision());
    let _ = std::fs::remove_dir_all(&temp);
}
