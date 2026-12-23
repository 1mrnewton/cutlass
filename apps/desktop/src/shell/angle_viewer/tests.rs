use std::path::Path;
use std::time::{Duration, Instant};

use cutlass_model::{
    Angle, MaterialAudio, MaterialDraft, MaterialVideo, Multicam, Segment, TimeRange, Track,
    TrackAttribute, TrackType,
};
use cutlass_store::Folder;

use super::*;
use crate::shell::sync::tests::{RATE, write_wav};
use crate::shell::tests::{Temp, shell};

const S: i64 = 1_000_000;
const LENGTH: i64 = 10 * S;

/// The colour of camera `camera`'s photo.
fn colour(camera: usize) -> [u8; 4] {
    const PARTS: [u8; 3] = [40, 140, 240];
    [PARTS[camera % 3], PARTS[camera / 3 % 3], 90, 255]
}

fn clip(id: &str, material: &str, length: i64) -> Segment {
    let mut clip = Segment::new(id, material, TimeRange::new(0, length));
    clip.source_range = Some(TimeRange::new(0, length));
    clip
}

/// A project of one clip, `cut`, of `count` cameras and two recorders,
/// `mic-0` and `mic-1`, ten seconds long. Each camera is a photo of its own
/// colour; the first is heard.
pub(crate) fn project(dir: &Path, count: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = 320;
    inside.canvas_config.height = 180;
    inside.duration = Micros(LENGTH);
    inside.tracks.clear();
    let mut angles = Vec::new();
    for camera in 0..count {
        let id = format!("cam-{camera}");
        let path = dir.join(format!("{id}.png"));
        image::RgbaImage::from_pixel(32, 18, image::Rgba(colour(camera)))
            .save(&path)
            .unwrap();
        let mut video = MaterialVideo::new(id.clone());
        video.kind = "photo".to_owned();
        video.path = path.display().to_string();
        video.duration = Micros(LENGTH);
        inside.materials.videos.push(video);
        let mut row = Track::main(id.as_str());
        row.segments.push(clip(&format!("in-{id}"), &id, LENGTH));
        inside.tracks.push(row);
        angles.push(Angle {
            name: format!("Camera {}", camera + 1),
            track: id.as_str().into(),
            id,
            ..Angle::default()
        });
    }
    for mic in 0..2 {
        let id = format!("mic-{mic}");
        let quiet = vec![0.0; RATE as usize / 4];
        write_wav(&dir.join(format!("{id}.wav")), &quiet);
        inside.materials.audios.push(MaterialAudio {
            id: id.as_str().into(),
            path: format!("{id}.wav"),
            duration: Micros(LENGTH),
            ..MaterialAudio::default()
        });
        let mut row = Track::main(id.as_str());
        row.kind = TrackType::Audio;
        row.segments.push(clip(&format!("in-{id}"), &id, LENGTH));
        inside.tracks.push(row);
        angles.push(Angle {
            name: format!("Recorder {}", mic + 1),
            track: id.as_str().into(),
            id,
            ..Angle::default()
        });
    }
    let mut material = MaterialDraft::compound("cams".into(), "Interview", inside);
    material.multicam = Some(Multicam {
        angles,
        ..Multicam::default()
    });
    let mut draft = Draft::empty("outer");
    draft.config.maintrack_adsorb = false;
    draft.canvas_config.width = 320;
    draft.canvas_config.height = 180;
    draft.materials.drafts.push(material);
    let mut cut = clip("cut", "cams", LENGTH);
    cut.angle = Some("cam-0".to_owned());
    draft.tracks[0].segments.push(cut);
    draft.duration = Micros(LENGTH);
    Folder::new(draft).save(dir).unwrap();
}

/// [`project`] open, with the viewer.
pub(crate) fn viewing(temp: &Temp, count: usize) -> Shell {
    project(&temp.path, count);
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    desktop.toggle_angle_viewer().unwrap();
    assert!(desktop.angle_viewer_showing());
    desktop
}

/// Which reading of the files the wall on show is drawn from.
pub(crate) fn drawn_files(desktop: &Shell) -> u64 {
    desktop.angles.page.as_ref().unwrap().scene.files
}

/// Where each cut starts and the angle it shows.
pub(crate) fn cuts(desktop: &Shell) -> Vec<(i64, String)> {
    desktop.draft().unwrap().tracks[0]
        .segments
        .iter()
        .map(|cut| (cut.target.start.0, cut.angle.clone().unwrap_or_default()))
        .collect()
}

fn list(cuts: &[(i64, &str)]) -> Vec<(i64, String)> {
    cuts.iter()
        .map(|(start, angle)| (*start, (*angle).to_owned()))
        .collect()
}

fn shows(desktop: &mut Shell) -> (String, String) {
    let wall = desktop.angle_wall().unwrap();
    let named = |wanted: &dyn Fn(&AngleCell) -> bool| {
        let ids: Vec<&str> = wall
            .cells
            .iter()
            .filter(|cell| wanted(cell))
            .map(|cell| cell.id.as_str())
            .collect();
        ids.join(" ")
    };
    (named(&|cell| cell.live), named(&|cell| cell.heard))
}

#[test]
fn a_switch_cuts_on_the_frame_under_the_playhead() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 4);
    desktop.select(Some("cut".into()));
    // At the clip's first frame there is nothing to cut off.
    desktop.show_angle_key(3).unwrap();
    assert_eq!(cuts(&desktop), list(&[(0, "cam-2")]));
    // 30 frames a second: 4.01 s is in the frame that starts at 4 s.
    desktop.seek(Micros(4_010_000));
    desktop.show_angle("cam-1").unwrap();
    assert_eq!(cuts(&desktop), list(&[(0, "cam-2"), (4 * S, "cam-1")]));
    assert_eq!(shows(&mut desktop).0, "cam-1");
    // The picked cut is still the one on screen.
    assert_eq!(desktop.multicam().unwrap().shown, "cam-1");
    // The angle there is not switched to again.
    let revision = desktop.session.as_ref().unwrap().revision();
    desktop.show_angle_key(2).unwrap();
    assert_eq!(desktop.session.as_ref().unwrap().revision(), revision);
    // On the last moment of the timeline it cuts the last frame.
    desktop.seek(Micros(LENGTH));
    desktop.show_angle_key(4).unwrap();
    let last = cuts(&desktop).pop().unwrap();
    assert_eq!(last.1, "cam-3");
    assert!((LENGTH - 33_334..LENGTH).contains(&last.0), "{last:?}");
    // Each one made while paused is undone by itself.
    for left in [2, 1, 1] {
        desktop.undo().unwrap();
        assert_eq!(cuts(&desktop).len(), left);
    }
    assert_eq!(cuts(&desktop), list(&[(0, "cam-0")]));
}

/// Press `key` a second further on.
fn next(desktop: &mut Shell, key: usize) {
    desktop.advance(S);
    desktop.show_angle_key(key).unwrap();
}

#[test]
fn the_switches_of_one_take_are_one_undo_step() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 4);
    let before = desktop.draft().unwrap().clone();
    desktop.play();
    for key in [2, 3, 1, 4] {
        next(&mut desktop, key);
    }
    assert!(desktop.playing());
    let after = desktop.draft().unwrap().clone();
    assert_eq!(
        cuts(&desktop),
        list(&[
            (0, "cam-0"),
            (S, "cam-1"),
            (2 * S, "cam-2"),
            (3 * S, "cam-0"),
            (4 * S, "cam-3"),
        ])
    );
    desktop.undo().unwrap();
    assert!(desktop.draft().unwrap() == &before, "the whole take");
    desktop.redo().unwrap();
    assert!(desktop.draft().unwrap() == &after);
}

#[test]
fn a_pause_a_seek_or_another_edit_ends_the_take() {
    type Between = fn(&mut Shell);
    let between: [(&str, usize, Between); 7] = [
        ("nothing", 1, |_| {}),
        ("a pause", 2, |desktop| {
            desktop.pause();
            desktop.play();
        }),
        ("a seek", 2, |desktop| {
            desktop.seek(Micros(5 * S));
            assert!(desktop.playing());
        }),
        // The other edit is a step of its own.
        ("another edit", 3, |desktop| {
            desktop.hear_angle("mic-1").unwrap();
        }),
        ("an undone edit", 2, |desktop| {
            desktop.hear_angle("mic-1").unwrap();
            desktop.undo().unwrap();
        }),
        ("a new start", 2, |desktop| {
            desktop.settings.playback.loop_playback = true;
            desktop.advance(LENGTH - S / 2);
            assert!(desktop.playing() && desktop.playhead().0 < S);
        }),
        ("the end", 2, |desktop| {
            desktop.settings.playback.loop_playback = false;
            desktop.advance(LENGTH);
            assert!(!desktop.playing());
            desktop.play();
        }),
    ];
    for (name, steps, between) in between {
        let temp = Temp::new();
        let mut desktop = viewing(&temp, 4);
        let before = desktop.draft().unwrap().clone();
        desktop.play();
        next(&mut desktop, 2);
        between(&mut desktop);
        next(&mut desktop, 3);
        let mut undone = 0;
        while desktop.draft().unwrap() != &before {
            desktop.undo().unwrap();
            undone += 1;
            assert!(undone <= steps, "{name} left more than {steps} steps");
        }
        assert_eq!(undone, steps, "after {name}");
    }
}

#[test]
fn the_keys_do_nothing_while_the_viewer_is_closed() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 4);
    desktop.toggle_angle_viewer().unwrap();
    let before = desktop.draft().unwrap().clone();
    desktop.set_shortcut("angle_viewer", "alt+v");
    let mut said = || desktop.run_action("angle_2").unwrap_err().to_string();
    let keys = if cfg!(target_os = "macos") {
        "Opt+V"
    } else {
        "Alt+V"
    };
    assert_eq!(
        said(),
        format!("open the angle viewer ({keys}) to show an angle by its number")
    );
    assert!(desktop.draft().unwrap() == &before);
    assert!(desktop.angle_wall().is_none());
    desktop.run_action("angle_viewer").unwrap();
    desktop.run_action("angle_2").unwrap();
    assert_eq!(cuts(&desktop), list(&[(0, "cam-1")]));
    desktop.select(Some("cut".into()));
    desktop.flatten_multicam().unwrap();
    let error = desktop.run_action("angle_2").unwrap_err().to_string();
    assert_eq!(error, "angle 2 is not available", "which a key keeps quiet");
    desktop.undo().unwrap();
    // No fifth camera, and what is not a number of one.
    for action in [
        "angle_5",
        "angle_0",
        "angle_x",
        "angle_99999999999999999999",
    ] {
        let error = desktop.run_action(action).unwrap_err().to_string();
        assert!(error.contains("not available"), "{action}: {error}");
    }
}

#[test]
fn a_locked_row_or_a_playhead_elsewhere_is_refused() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 3);
    let cut = desktop.draft().unwrap().tracks[0].id.clone();
    desktop
        .toggle_attribute(cut.clone(), TrackAttribute::LOCK)
        .unwrap();
    let before = desktop.draft().unwrap().clone();
    for edit in [Shell::show_angle, Shell::hear_angle] {
        let error = edit(&mut desktop, "mic-1").unwrap_err();
        assert_eq!(error.to_string(), "the track is locked");
    }
    assert!(desktop.draft().unwrap() == &before);
    desktop.toggle_attribute(cut, TrackAttribute::LOCK).unwrap();

    // The clip starts at 5 s now, and the playhead is before it.
    desktop
        .apply(Request::Trim {
            segment_id: "cut".into(),
            edge: cutlass_session::TrimEdge::Start,
            time: Micros(5 * S),
        })
        .unwrap();
    desktop.seek(Micros(S));
    assert!(desktop.angle_wall().is_none(), "nothing to follow");
    desktop.select(Some("cut".into()));
    let wall = desktop.angle_wall().unwrap();
    assert!(!wall.playing && wall.cells[0].live);
    let words = "move the playhead onto the multi-camera clip";
    assert_eq!(desktop.show_angle("cam-1").unwrap_err().to_string(), words);
    assert_eq!(desktop.hear_angle("mic-1").unwrap_err().to_string(), words);
    // A recorder has no picture, and an angle that is gone is said to be.
    desktop.seek(Micros(6 * S));
    let error = desktop.show_angle("mic-0").unwrap_err();
    assert_eq!(error.to_string(), "that angle has no picture to show");
    let error = desktop.show_angle("gone").unwrap_err();
    assert_eq!(error.to_string(), "that angle is no longer in the clip");
}

#[test]
fn the_heard_angle_is_chosen_on_its_own() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 3);
    assert_eq!(shows(&mut desktop), ("cam-0".into(), "mic-0".into()));
    desktop.hear_angle("mic-1").unwrap();
    assert_eq!(shows(&mut desktop), ("cam-0".into(), "mic-1".into()));
    let revision = desktop.session.as_ref().unwrap().revision();
    desktop.hear_angle("mic-1").unwrap();
    assert_eq!(desktop.session.as_ref().unwrap().revision(), revision);
    let error = desktop.hear_angle("cam-1").unwrap_err();
    assert_eq!(error.to_string(), "that angle has no sound");
    desktop.show_angle_key(2).unwrap();
    assert_eq!(shows(&mut desktop), ("cam-1".into(), "mic-1".into()));
    desktop.undo().unwrap();
    desktop.undo().unwrap();
    assert_eq!(shows(&mut desktop), ("cam-0".into(), "mic-0".into()));
}

#[test]
fn past_nine_angles_there_are_pages_and_the_keys_are_the_pages_own() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 10);
    let wall = desktop.angle_wall().unwrap();
    assert_eq!((wall.page, wall.pages, wall.cells.len()), (0, 2, 9));
    desktop.set_angle_page(1);
    let wall = desktop.angle_wall().unwrap();
    // The tenth camera and the two recorders.
    assert_eq!((wall.page, wall.cells.len()), (1, 3));
    assert_eq!(wall.cells[0].key, Some(1));
    assert_eq!((wall.cells[1].key, wall.cells[1].running), (None, false));
    desktop.show_angle_key(1).unwrap();
    assert_eq!(cuts(&desktop), list(&[(0, "cam-9")]));
    // It stays on the page picked, and past the last one is the last one.
    assert_eq!(desktop.angle_wall().unwrap().page, 1);
    desktop.set_angle_page(77);
    assert_eq!(desktop.angle_wall().unwrap().page, 1);
    // Opened again, it is on the live angle's page.
    desktop.toggle_angle_viewer().unwrap();
    desktop.toggle_angle_viewer().unwrap();
    assert_eq!(desktop.angle_wall().unwrap().page, 1);
}

#[test]
fn a_switch_keeps_the_wall_and_a_slide_or_new_files_make_another() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 4);
    let scene = |desktop: &mut Shell| {
        desktop.angle_wall().unwrap();
        Arc::clone(&desktop.angles.page.as_ref().unwrap().scene)
    };
    let first = scene(&mut desktop);
    desktop.seek(Micros(3 * S));
    desktop.show_angle_key(2).unwrap();
    desktop.hear_angle("mic-1").unwrap();
    assert!(Arc::ptr_eq(&first, &scene(&mut desktop)), "files stay open");
    desktop.select(Some("cut".into()));
    desktop.rename_angle("cam-0", "Wide").unwrap();
    assert_eq!(desktop.angle_wall().unwrap().cells[0].name, "Wide");
    let named = scene(&mut desktop);
    desktop.slide_angle("cam-1", Micros(S)).unwrap();
    let slid = scene(&mut desktop);
    assert!(!Arc::ptr_eq(&named, &slid));
    desktop.redraw_preview();
    let again = scene(&mut desktop);
    assert!(!Arc::ptr_eq(&slid, &again) && slid.files != again.files);
    // The second camera starts a second later than the others now.
    desktop.seek(Micros(0));
    let running = |desktop: &mut Shell| {
        let wall = desktop.angle_wall().unwrap();
        wall.cells
            .iter()
            .map(|cell| cell.running)
            .collect::<Vec<_>>()
    };
    assert_eq!(running(&mut desktop)[..2], [true, false]);
    desktop.seek(Micros(2 * S));
    assert_eq!(running(&mut desktop)[..2], [true, true]);
}

#[test]
fn it_gives_its_room_back_when_there_is_nothing_to_show() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 2);
    desktop.select(Some("cut".into()));
    desktop.flatten_multicam().unwrap();
    assert!(!desktop.angle_viewer_showing() && desktop.angle_wall().is_none());
    desktop.undo().unwrap();
    assert!(desktop.angle_viewer_showing(), "it was left open");
    let other = Temp::new();
    crate::shell::multicam::tests::cameras(&other.path);
    desktop.open_folder(&other.path).unwrap();
    let error = desktop.toggle_angle_viewer().unwrap_err();
    assert_eq!(
        error.to_string(),
        "there is no multi-camera clip on the timeline"
    );
    desktop.open_folder(&temp.path).unwrap();
    assert!(
        !desktop.angle_viewer_showing(),
        "a project opens without it"
    );
}

pub(crate) fn gpu() -> Option<eframe::egui_wgpu::RenderState> {
    let instance =
        eframe::wgpu::Instance::new(eframe::wgpu::InstanceDescriptor::new_without_display_handle());
    let state = pollster::block_on(eframe::egui_wgpu::RenderState::create(
        &eframe::egui_wgpu::WgpuConfiguration::default(),
        &instance,
        None,
        eframe::egui_wgpu::RendererOptions::default(),
    ));
    if state.is_err() {
        eprintln!("skipped: no GPU");
    }
    state.ok()
}

/// Draw the window's frames until the viewer has nothing more to wait for.
fn settle(desktop: &mut Shell) -> AngleWallView {
    let end = Instant::now() + Duration::from_secs(60);
    loop {
        desktop.preview_texture().unwrap();
        let wall = desktop.angle_wall().unwrap();
        if !desktop.angle_viewer_pending() {
            return wall;
        }
        assert!(Instant::now() < end, "the wall never came");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// The colour in the middle of cell `place`.
fn middle(desktop: &Shell, wall: &AngleWallView, place: usize) -> [u8; 4] {
    let (rgba, width) = desktop.gpu.as_ref().unwrap().read_wall().unwrap();
    let width = width as usize;
    let height = rgba.len() / 4 / width;
    let x = (2 * (place % wall.columns) + 1) * width / (2 * wall.columns);
    let y = (2 * (place / wall.columns) + 1) * height / (2 * wall.rows);
    let at = (y * width + x) * 4;
    rgba[at..at + 4].try_into().unwrap()
}

#[test]
fn every_camera_is_on_the_wall_and_playing_never_waits_for_it() {
    let Some(state) = gpu() else {
        return;
    };
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 10);
    desktop.attach_gpu(&state);
    let near = |a: [u8; 4], b: [u8; 4]| a.iter().zip(&b).all(|(a, b)| a.abs_diff(*b) <= 2);
    let wall = settle(&mut desktop);
    assert!(wall.texture.is_some());
    for place in 0..9 {
        let seen = middle(&desktop, &wall, place);
        assert!(near(seen, colour(place)), "{place}: {seen:?}");
    }
    // Another page has another picture, and until it is there, none: not
    // the first camera's under the tenth's name.
    desktop.set_angle_page(1);
    assert_eq!(desktop.angle_wall().unwrap().texture, None);
    let wall = settle(&mut desktop);
    assert!(near(middle(&desktop, &wall, 0), colour(9)));

    // The first page again, live. Its files open while the program plays.
    desktop.set_angle_page(0);
    desktop.play();
    for _ in 0..30 {
        desktop.advance(16_000);
        let started = Instant::now();
        desktop.angle_wall().unwrap();
        assert!(started.elapsed() < Duration::from_secs(2), "it waited");
    }
    desktop.show_angle_key(5).unwrap();
    desktop.pause();
    let wall = settle(&mut desktop);
    assert!(wall.cells[4].live);
    for place in 0..9 {
        assert!(near(middle(&desktop, &wall, place), colour(place)));
    }
    // Closed, it lets the thread and the canvas go.
    desktop.toggle_angle_viewer().unwrap();
    assert!(desktop.angles.frames.is_none());
    assert!(desktop.gpu.as_ref().unwrap().read_wall().is_none());
}
