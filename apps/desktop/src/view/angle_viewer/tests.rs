use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

use super::*;
use crate::shell::angle_viewer::tests::{cuts, project, viewing};
use crate::shell::tests::{Temp, shell};
use crate::view::tests::text_pos;
use crate::view::{Shelf, ViewState};

type Window<'a> = Harness<'a, (Shell, ViewState)>;

/// The window around `shell`. With `CUTLASS_RENDER_DIR` set, a real
/// renderer paints it, with the program and the wall on the same device.
fn window<'a>(mut shell: Shell, size: Vec2) -> Window<'a> {
    let mut view = ViewState::new();
    view.library_shelf = Shelf::Filters;
    let mut builder = Harness::builder().with_size(size);
    if std::env::var_os("CUTLASS_RENDER_DIR").is_some()
        && let Some(state) = crate::shell::angle_viewer::tests::gpu()
    {
        shell.attach_gpu(&state);
        builder = builder.allow_missing_glyphs().renderer(
            egui_kittest::wgpu::WgpuTestRenderer::from_render_state(state),
        );
    }
    let mut harness = builder.build_ui_state(
        |ui, (shell, view): &mut (Shell, ViewState)| crate::view::show(shell, ui, view, None),
        (shell, view),
    );
    harness.run_steps(3);
    harness
}

fn keep(harness: &mut Window<'_>, name: &str) {
    if let Some(dir) = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from) {
        let mut turns = 0;
        while harness.state().0.angle_viewer_pending() {
            harness.run_steps(1);
            std::thread::sleep(std::time::Duration::from_millis(3));
            turns += 1;
            assert!(turns < 5_000, "the wall never came");
        }
        harness.run_steps(2);
        std::fs::create_dir_all(&dir).unwrap();
        let picture = harness.render().unwrap();
        picture.save(dir.join(format!("{name}.png"))).unwrap();
    }
}

fn cell(harness: &Window<'_>, label: &str) -> Rect {
    harness.get_by_role_and_label(Role::Button, label).rect()
}

fn button(harness: &mut Window<'_>, at: Pos2, pressed: bool, alt: bool) {
    let modifiers = egui::Modifiers {
        alt,
        ..egui::Modifiers::default()
    };
    let event = egui::Event::PointerButton {
        pos: at,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers,
    };
    harness.event_modifiers(event, modifiers);
    harness.run_steps(1);
}

fn press(harness: &mut Window<'_>, at: Pos2, alt: bool) {
    harness.hover_at(at);
    harness.run_steps(2);
    button(harness, at, true, alt);
    button(harness, at, false, alt);
    harness.run_steps(2);
}

fn angles(harness: &Window<'_>) -> Vec<(i64, String)> {
    cuts(&harness.state().0)
}

const SIZE: Vec2 = Vec2::new(1440.0, 900.0);

#[test]
fn a_press_on_a_cell_switches_there_and_then() {
    let temp = Temp::new();
    let mut harness = window(viewing(&temp, 4), SIZE);
    keep(&mut harness, "angle-viewer");
    // Left of the program, three and three with the recorders.
    let spots = [1, 2, 3, 4].map(|n| cell(&harness, &format!("Angle {n}, Camera {n}")));
    assert!(spots[0].right() < spots[1].left() && spots[0].bottom() < spots[3].top());
    let program = harness.state().1.preview_frame;
    assert!(spots[2].right() < program.left());
    assert!((spots[0].width() / spots[0].height() - 16.0 / 9.0).abs() < 0.1);

    harness.state_mut().0.play();
    harness.state_mut().0.advance(2_000_000);
    let at = spots[2].center();
    harness.hover_at(at);
    harness.run_steps(2);
    button(&mut harness, at, true, false);
    let cut = vec![(0, "cam-0".to_owned()), (2_000_000, "cam-2".to_owned())];
    assert_eq!(angles(&harness), cut, "on the press");
    // Held down while it plays on, and let go: that is no second switch.
    harness.state_mut().0.advance(1_000_000);
    harness.run_steps(1);
    button(&mut harness, at, false, false);
    harness.run_steps(2);
    assert_eq!(angles(&harness), cut);

    // A screen reader's click has no pointer.
    harness.state_mut().0.pause();
    harness
        .get_by_role_and_label(Role::Button, "Angle 2, Camera 2")
        .click();
    harness.run_steps(2);
    assert_eq!(angles(&harness).len(), 3);
    assert_eq!(angles(&harness)[2], (3_000_000, "cam-1".to_owned()));
}

#[test]
fn alt_and_click_choose_the_sound_and_leave_the_picture() {
    let temp = Temp::new();
    let mut harness = window(viewing(&temp, 3), SIZE);
    let before = angles(&harness);
    cell(&harness, "Recorder 1, sound only, heard");
    let at = cell(&harness, "Recorder 2, sound only").center();
    press(&mut harness, at, true);
    cell(&harness, "Recorder 2, sound only, heard");
    assert_eq!(angles(&harness), before);
    // Without it, a recorder has nothing to show, and that is said.
    press(&mut harness, at, false);
    assert_eq!(angles(&harness), before);
    assert_eq!(
        harness.state().0.notice(),
        "that angle has no picture to show"
    );
    keep(&mut harness, "angle-viewer-sound");
}

#[test]
fn digits_switch_but_not_while_a_name_is_typed_or_the_viewer_is_closed() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 4);
    desktop.select(Some("cut".into()));
    let mut harness = window(desktop, Vec2::new(1440.0, 1000.0));
    let type_two = |harness: &mut Window<'_>| {
        harness.event(egui::Event::Text("2".to_owned()));
        harness.key_press(egui::Key::Num2);
        harness.run_steps(3);
    };
    let field = harness
        .get_by_role_and_label(Role::TextInput, "Name of angle 1")
        .rect()
        .center();
    press(&mut harness, field, false);
    harness.key_press(egui::Key::End);
    harness.run_steps(1);
    let before = angles(&harness);
    type_two(&mut harness);
    assert_eq!(angles(&harness), before, "typed into the name");
    harness.key_press(egui::Key::Enter);
    harness.run_steps(3);
    let named = harness.state().0.multicam().unwrap().angles[0].name.clone();
    assert_eq!(named, "Camera 12");

    type_two(&mut harness);
    assert_eq!(angles(&harness), [(0, "cam-1".to_owned())]);
    // The user's own keys.
    harness.state_mut().0.set_shortcut("angle_3", "f3");
    harness.key_press(egui::Key::F3);
    harness.run_steps(3);
    assert_eq!(angles(&harness), [(0, "cam-2".to_owned())]);
    harness.get_by_label("Close angle viewer").click();
    harness.run_steps(3);
    type_two(&mut harness);
    assert_eq!(angles(&harness), [(0, "cam-2".to_owned())]);
    let said = harness.state().0.notice();
    assert!(said.starts_with("open the angle viewer ("), "{said}");
}

#[test]
fn it_opens_from_the_inspector_the_transport_and_the_clip_menu() {
    let temp = Temp::new();
    project(&temp.path, 2);
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    desktop.select(Some("cut".into()));
    let mut harness = window(desktop, SIZE);
    let open = |harness: &Window<'_>| harness.state().0.angle_viewer_showing();
    let wide = harness.state().1.preview_frame.width();
    harness.get_by_label("Open angle viewer").click();
    harness.run_steps(3);
    assert!(open(&harness));
    let half = harness.state().1.preview_frame.width();
    assert!((half - (wide - BESIDE) / 2.0).abs() < 1.0, "{half} {wide}");
    harness.get_by_label("Close the angle viewer").click();
    harness.run_steps(3);
    assert!(!open(&harness));
    assert_eq!(harness.state().1.preview_frame.width(), wide);
    harness.get_by_label("Open the angle viewer").click();
    harness.run_steps(3);
    assert!(open(&harness));
    harness.state_mut().0.open_clip_menu(500.0, 20.0);
    harness.run_steps(3);
    let row = text_pos(harness.output(), "Angle viewer").unwrap() + Vec2::new(4.0, 4.0);
    press(&mut harness, row, false);
    assert!(!open(&harness), "the same row closes it");
}

#[test]
fn it_pages_says_why_a_cell_is_empty_and_fits_a_small_window() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 10);
    desktop.select(Some("cut".into()));
    desktop
        .slide_angle("cam-1", cutlass_model::Micros(1_000_000))
        .unwrap();
    desktop
        .rename_angle(
            "cam-3",
            "The long name of the camera at the back of the hall",
        )
        .unwrap();
    desktop.seek(cutlass_model::Micros(0));
    let mut harness = window(desktop, SIZE);
    assert!(text_pos(harness.output(), "No picture").is_some());
    assert!(text_pos(harness.output(), "Angles 1 of 2").is_some());
    keep(&mut harness, "angle-viewer-nine");
    harness.get_by_label("More angles").click();
    harness.run_steps(3);
    assert!(text_pos(harness.output(), "Angles 2 of 2").is_some());
    assert!(text_pos(harness.output(), "Sound only").is_some());
    cell(&harness, "Angle 1, Camera 10");
    keep(&mut harness, "angle-viewer-page-two");
    harness.get_by_label("Previous angles").click();
    harness.run_steps(3);

    let small = Vec2::new(tokens::MIN_WINDOW_WIDTH, tokens::MIN_WINDOW_HEIGHT);
    harness.set_size(small);
    harness.run_steps(3);
    keep(&mut harness, "angle-viewer-small");
    let spots: Vec<Rect> = (1..=9)
        .map(|key| {
            let node = harness.get_by(|node| {
                node.label()
                    .is_some_and(|label| label.starts_with(&format!("Angle {key}, ")))
            });
            node.rect()
        })
        .collect();
    let program = harness.state().1.preview_frame;
    for (key, spot) in spots.iter().enumerate() {
        assert!(
            spot.width() > 20.0 && spot.right() < program.left(),
            "{key} {spot:?}"
        );
        let others = spots.iter().enumerate().filter(|(other, _)| *other != key);
        for (_, other) in others {
            assert!(!spot.shrink(0.5).intersects(*other));
        }
    }
}

#[test]
fn off_the_clip_it_says_what_to_do_and_full_screen_has_it_too() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 4);
    desktop
        .apply(cutlass_session::Request::Trim {
            segment_id: "cut".into(),
            edge: cutlass_session::TrimEdge::Start,
            time: cutlass_model::Micros(5_000_000),
        })
        .unwrap();
    desktop.seek(cutlass_model::Micros(0));
    let mut harness = window(desktop, SIZE);
    let half = harness.state().1.preview_frame.width();
    let words = "Move the playhead onto a multi-camera clip";
    assert!(text_pos(harness.output(), words).is_some());
    keep(&mut harness, "angle-viewer-none");
    harness.state_mut().0.seek(cutlass_model::Micros(7_000_000));
    harness.state_mut().1.preview_full = true;
    harness.run_steps(3);
    let first = cell(&harness, "Angle 1, Camera 1");
    let program = harness.state().1.preview_frame;
    assert!(first.right() < program.left() && program.width() > half);
    keep(&mut harness, "angle-viewer-full");
    harness.key_press(egui::Key::Num3);
    harness.run_steps(3);
    assert_eq!(angles(&harness)[1], (7_000_000, "cam-2".to_owned()));
}

#[test]
fn a_camera_whose_file_is_gone_or_broken_says_so_in_its_cell_and_the_panel() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 4);
    std::fs::remove_file(temp.path.join("cam-1.png")).unwrap();
    std::fs::write(temp.path.join("cam-2.png"), b"not a picture at all").unwrap();
    desktop.select(Some("cut".into()));
    desktop.set_notice("");
    let mut harness = window(desktop, Vec2::new(1440.0, 1100.0));
    let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while harness.state().0.angle_files_pending() {
        assert!(std::time::Instant::now() < end, "never read");
        std::thread::sleep(std::time::Duration::from_millis(3));
        harness.run_steps(1);
    }
    harness.run_steps(2);
    cell(&harness, "Angle 1, Camera 1");
    cell(&harness, "Angle 3, Camera 3, file unreadable");
    let gone = cell(&harness, "Angle 2, Camera 2, file missing").center();
    for words in ["File missing", "File unreadable"] {
        assert!(text_pos(harness.output(), words).is_some(), "{words}");
    }
    let help = "The file of Camera 2 is missing. Open the multi-camera clip, right-click that camera's clip and choose Link to media";
    assert!(text_pos(harness.output(), help).is_some(), "in the panel");
    keep(&mut harness, "angle-viewer-files");
    press(&mut harness, gone, false);
    assert_eq!(angles(&harness), [(0, "cam-1".to_owned())]);
    assert_eq!(harness.state().0.notice(), help);
}
