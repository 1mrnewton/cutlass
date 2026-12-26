//! The window in a language that runs right to left: the panels are turned
//! over, the timeline and the preview are not, and everything is clicked
//! where it is drawn.
//!
//! These tests are a program of their own because the language is the whole
//! process's. They take turns for the same reason. With `CUTLASS_RENDER_DIR`
//! set they keep pictures to look at.

#![cfg(test)]

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use cutlass::direction;
use cutlass::menu;
use cutlass::shell::Shell;
use cutlass::ui_fonts::WindowFonts;
use cutlass::view::{ViewState, show};
use cutlass_i18n::{Language, set_current, t};
use cutlass_model::{Draft, MaterialText, Micros, Segment, SegmentId, TimeRange, Track, TrackType};
use cutlass_settings::Settings;
use egui::accesskit::Role;
use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, Shape, Vec2, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};

const SCREEN: Vec2 = vec2(1500.0, 800.0);

static TURN: Mutex<()> = Mutex::new(());

/// The process's language, for one test at a time.
struct Turn(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Turn {
    fn new() -> Self {
        let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        speak("en");
        Self(turn)
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        speak("en");
    }
}

fn speak(tag: &str) {
    set_current(Language::from_tag(tag).unwrap());
}

struct Window {
    shell: Shell,
    view: ViewState,
    fonts: WindowFonts,
    folder: PathBuf,
}

impl Drop for Window {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

fn draft() -> Draft {
    let mut draft = Draft::empty("draft");
    draft.config.maintrack_adsorb = false;
    draft.canvas_config.width = 1920;
    draft.canvas_config.height = 1080;
    for (id, start, long) in [("first", 0, 3_000_000), ("second", 3_000_000, 2_000_000)] {
        let segment = Segment::new(id, "color", TimeRange::new(start, long));
        draft.tracks[0].segments.push(segment);
    }
    let mut title = MaterialText::new("title");
    title.content = "Hello".to_owned();
    draft.materials.texts.push(title);
    let mut text = Track::main("text");
    text.kind = TrackType::Text;
    let words = Segment::new("words", "title", TimeRange::new(0, 4_000_000));
    text.segments.push(words);
    draft.tracks.push(text);
    // A picture of half the canvas's size, in the middle of it.
    draft.duration = Micros(5_000_000);
    draft.materials.videos.push(cutlass_model::MaterialVideo {
        id: "over".into(),
        width: 1920,
        height: 1080,
        duration: Micros(2_000_000),
        path: "missing.mp4".into(),
        ..cutlass_model::MaterialVideo::default()
    });
    let range = TimeRange::new(0, 2_000_000);
    let mut over = Segment::new("over", "over", range.clone());
    over.source_range = Some(range);
    over.clip.scale = cutlass_model::Point::new(0.5, 0.5);
    over.uniform_scale.value = 0.5;
    let mut overlay = Track::main("overlay");
    overlay.flag = cutlass_model::TrackFlag::SubVideo;
    overlay.segments.push(over);
    draft.tracks.insert(0, overlay);
    draft
}

fn clip<'a>(harness: &'a Harness<'_, Window>, id: &str) -> &'a Segment {
    let draft = harness.state().shell.draft().unwrap();
    (draft.tracks.iter().flat_map(|track| &track.segments))
        .find(|segment| segment.id.as_str() == id)
        .unwrap()
}

/// The window with a project open, in the language `tag`.
fn window(tag: &str) -> Harness<'static, Window> {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    speak(tag);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let folder =
        std::env::temp_dir().join(format!("cutlass-mirror-{}-{count}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let project = folder.join("project");
    std::fs::create_dir_all(&project).unwrap();
    cutlass_store::Folder::new(draft()).save(&project).unwrap();
    let settings = Settings::default();
    let file = folder.join("settings.json");
    let generation = cutlass_settings::save(&file, 0, &settings).unwrap();
    let (decoders, encoders) = cutlass::register_codecs();
    let mut shell = Shell::new(decoders, encoders, settings);
    shell.keep_settings_file(file, generation);
    shell.open_folder(&project).unwrap();
    // A narrow inspector, so that the preview is not in the window's middle.
    shell.drag_inspector(90.0, SCREEN.x);
    let builder = Harness::builder().with_size(SCREEN);
    let builder = if pictures().is_some() {
        builder.with_pixels_per_point(2.0).wgpu()
    } else {
        builder
    };
    let mut harness = builder.build_ui_state(
        |ui, window: &mut Window| {
            window.fonts.follow(window.shell.window_faces(), ui.ctx());
            show(&mut window.shell, ui, &mut window.view, None);
        },
        Window {
            shell,
            view: ViewState::new(),
            fonts: WindowFonts::default(),
            folder,
        },
    );
    harness.run_steps(6);
    harness
}

fn pictures() -> Option<PathBuf> {
    std::env::var_os("CUTLASS_RENDER_DIR").map(PathBuf::from)
}

fn picture<S>(harness: &mut Harness<'_, S>, name: &str) {
    if let Some(folder) = pictures() {
        std::fs::create_dir_all(&folder).unwrap();
        let image = harness.render().unwrap();
        image.save(folder.join(format!("{name}.png"))).unwrap();
    }
}

fn shapes<S>(harness: &Harness<'_, S>) -> Vec<Shape> {
    fn add(shape: &Shape, into: &mut Vec<Shape>) {
        match shape {
            Shape::Vec(shapes) => shapes.iter().for_each(|shape| add(shape, into)),
            shape => into.push(shape.clone()),
        }
    }
    let mut found = Vec::new();
    for clipped in &harness.output().shapes {
        add(&clipped.shape, &mut found);
    }
    found
}

/// Where each text that reads `words` is drawn.
fn all_of<S>(harness: &Harness<'_, S>, words: &str) -> Vec<Rect> {
    shapes(harness)
        .iter()
        .filter_map(|shape| match shape {
            Shape::Text(text) if text.galley.text() == words => Some(text.visual_bounding_rect()),
            _ => None,
        })
        .collect()
}

/// Where the last text that reads `words` is drawn, for it is on top.
fn text<S>(harness: &Harness<'_, S>, words: &str) -> Rect {
    *all_of(harness, words)
        .last()
        .unwrap_or_else(|| panic!("{words} is not drawn"))
}

fn button(at: Pos2, button: PointerButton, pressed: bool) -> Event {
    Event::PointerButton {
        pos: at,
        button,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

fn step<S>(harness: &mut Harness<'_, S>, event: Event) {
    harness.event(event);
    harness.step();
}

fn click_with<S>(harness: &mut Harness<'_, S>, at: Pos2, with: PointerButton) {
    step(harness, Event::PointerMoved(at));
    step(harness, button(at, with, true));
    step(harness, button(at, with, false));
    harness.run_steps(3);
}

fn click<S>(harness: &mut Harness<'_, S>, at: Pos2) {
    click_with(harness, at, PointerButton::Primary);
}

/// Press at the first of `path`, go along the others and let go at the last.
fn drag<S>(harness: &mut Harness<'_, S>, path: &[Pos2]) {
    step(harness, Event::PointerMoved(path[0]));
    step(harness, button(path[0], PointerButton::Primary, true));
    for at in path {
        step(harness, Event::PointerMoved(*at));
    }
    let last = path[path.len() - 1];
    step(harness, button(last, PointerButton::Primary, false));
    harness.run_steps(3);
}

fn wheel(harness: &mut Harness<'_, Window>, delta: Vec2, modifiers: Modifiers) {
    step(
        harness,
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Trackpad,
            modifiers,
        },
    );
    harness.run_steps(20);
}

/// What the timeline and the preview do, to hold two windows against each
/// other.
fn state(harness: &Harness<'_, Window>) -> (Micros, Micros, Vec<SegmentId>, Draft) {
    let shell = &harness.state().shell;
    (
        shell.playhead(),
        shell.view_origin(),
        shell.selection().to_vec(),
        shell.draft().unwrap().clone(),
    )
}

/// Every clip but for the name a new one is given.
fn places(draft: &Draft) -> Vec<(TrackType, Vec<Segment>)> {
    let clips = |track: &Track| {
        let mut clips = track.segments.clone();
        for clip in &mut clips {
            clip.id = SegmentId::new("");
            clip.material_id = "".into();
            clip.extra_material_refs.clear();
        }
        clips
    };
    (draft.tracks.iter())
        .map(|track| (track.kind.clone(), clips(track)))
        .collect()
}

/// Do `act` in an English and an Arabic window, and see that both come out
/// the same. It is told how much further right the preview is drawn.
fn alike(act: impl Fn(&mut Harness<'_, Window>, f32)) -> Harness<'static, Window> {
    let mut english = window("en");
    let play = |harness: &Harness<'_, Window>| {
        let quality = harness.get_by_role_and_label(Role::Button, t!("viewer-quality"));
        quality.rect()
    };
    let was = play(&english);
    act(&mut english, 0.0);
    let expected = state(&english);
    drop(english);
    let mut arabic = window("ar");
    let is = play(&arabic);
    assert_eq!(was.size(), is.size());
    let by = is.left() - was.left();
    assert!(by.abs() > 30.0, "{by}");
    act(&mut arabic, by);
    let found = state(&arabic);
    assert_eq!(found.0, expected.0, "the playhead");
    assert_eq!(found.1, expected.1, "the timeline's start");
    assert_eq!(found.2, expected.2, "the selection");
    assert_eq!(places(&found.3), places(&expected.3), "the clips");
    arabic
}

#[derive(Default)]
struct Controls {
    clicked: usize,
    ticked: bool,
    choice: usize,
    amount: f64,
    words: String,
}

/// A few controls that know nothing of the window's direction.
fn controls(tag: &str) -> Harness<'static, Controls> {
    speak(tag);
    let mut harness = Harness::builder()
        .with_size(vec2(600.0, 400.0))
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, state: &mut Controls| {
                direction::install(ui.ctx());
                if ui.button("Press").clicked() {
                    state.clicked += 1;
                }
                ui.checkbox(&mut state.ticked, "Tick");
                egui::ComboBox::from_id_salt("choice")
                    .selected_text(["One", "Two", "Three"][state.choice])
                    .show_ui(ui, |ui| {
                        for (index, name) in ["One", "Two", "Three"].into_iter().enumerate() {
                            ui.selectable_value(&mut state.choice, index, name);
                        }
                    });
                ui.add(egui::Slider::new(&mut state.amount, 0.0..=100.0).show_value(false));
                let letters = direction::Letters::body(ui, egui::Color32::WHITE);
                direction::edit(ui, &mut state.words, &letters, |words| {
                    egui::TextEdit::singleline(words).desired_width(200.0)
                });
            },
            Controls::default(),
        );
    harness.run_steps(3);
    harness
}

#[test]
fn a_control_is_worked_where_it_is_drawn() {
    let _turn = Turn::new();
    let mut harness = controls("ar");
    let press = text(&harness, "Press");
    assert!(press.left() > 500.0, "{press:?} is not at the right");
    click(&mut harness, press.center());
    assert_eq!(harness.state().clicked, 1);
    // Where English has it there is nothing.
    click(
        &mut harness,
        pos2(600.0 - press.center().x, press.center().y),
    );
    assert_eq!(harness.state().clicked, 1);

    // The box stands to the right of its words.
    let tick = text(&harness, "Tick");
    click(&mut harness, tick.center());
    assert!(harness.state().ticked);
    click(&mut harness, pos2(tick.right() + 10.0, tick.center().y));
    assert!(!harness.state().ticked);

    let combo = text(&harness, "One");
    click(&mut harness, combo.center());
    let three = text(&harness, "Three");
    assert!(three.left() > 450.0, "{three:?} is not under its box");
    click(&mut harness, three.center());
    assert_eq!(harness.state().choice, 2);

    // A slider fills from the right.
    let slider = harness.get_by_role(Role::Slider).rect();
    assert!(slider.right() > 580.0, "{slider:?}");
    let at = |part: f32| pos2(slider.right() - slider.width() * part, slider.center().y);
    click(&mut harness, at(0.25));
    let quarter = harness.state().amount;
    assert!((15.0..35.0).contains(&quarter), "{quarter}");
    drag(&mut harness, &[at(0.25), at(0.5), at(0.95)]);
    assert!(harness.state().amount > 85.0, "{}", harness.state().amount);

    // What is typed begins at the right, and the input method is told so.
    let field = harness.get_by_role(Role::TextInput).rect();
    assert!(field.right() > 580.0, "{field:?}");
    click(&mut harness, field.center());
    step(&mut harness, Event::Text("abc".to_owned()));
    harness.run_steps(2);
    assert_eq!(harness.state().words, "abc");
    let typed = text(&harness, "abc");
    assert!(
        field.right() - typed.right() < 9.0,
        "{typed:?} in {field:?}"
    );
    let ime = harness.output().platform_output.ime.expect("a field is on");
    assert!(
        field.expand(2.0).contains_rect(ime.rect),
        "{ime:?} in {field:?}"
    );
    let caret = ime.cursor_rect.center().x;
    assert!((caret - typed.right()).abs() < 4.0, "{ime:?}, {typed:?}");
    // The caret goes between the letters clicked, which stand as typed.
    click(&mut harness, pos2(typed.left() + 1.0, typed.center().y));
    step(&mut harness, Event::Text("x".to_owned()));
    assert_eq!(harness.state().words, "xabc");
}

#[test]
fn a_reader_is_told_where_things_are_drawn() {
    let _turn = Turn::new();
    let mut harness = window("ar");
    let check = |harness: &Harness<'_, Window>| {
        let mut held = 0;
        for shape in shapes(harness) {
            let Shape::Text(text) = shape else { continue };
            let words = text.galley.text();
            let drawn = text.visual_bounding_rect();
            let named: Vec<_> = harness
                .query_all_by_label(words)
                .filter(|node| {
                    let role = node.accesskit_node().role();
                    matches!(role, Role::Button | Role::RadioButton)
                })
                .map(|node| node.rect())
                .collect();
            // A control with a picture alone may have the same name, as a
            // text lane's and the library's Text tab do.
            if !named.is_empty() && all_of(harness, words).len() == 1 {
                assert!(
                    named
                        .iter()
                        .any(|told| told.expand(3.0).contains(drawn.center())),
                    "{words} is drawn at {drawn:?} and told to be at {named:?}"
                );
                held += 1;
            }
        }
        held
    };
    assert!(check(&harness) >= 3, "{}", check(&harness));
    harness.key_press_modifiers(Modifiers::COMMAND, Key::Comma);
    harness.run_steps(4);
    assert!(check(&harness) >= 3, "{}", check(&harness));
}

/// Where the ruler is, by the time written at its start.
fn ruler(harness: &Harness<'_, Window>) -> Pos2 {
    ["00:00:00", "00:00"]
        .iter()
        .flat_map(|words| all_of(harness, words))
        .filter(|rect| rect.top() > 400.0)
        .min_by(|a, b| a.left().total_cmp(&b.left()))
        .expect("the ruler")
        .center()
}

#[test]
fn clicks_and_drags_on_the_timeline_do_what_they_do_in_english() {
    let _turn = Turn::new();
    let window = alike(|harness, _| {
        let start = ruler(harness);
        click(harness, start + vec2(150.0, 0.0));
        let here = harness.state().shell.playhead();
        assert!(here > Micros(0));
        drag(
            harness,
            &[
                start + vec2(150.0, 0.0),
                start + vec2(170.0, 0.0),
                start + vec2(230.0, 0.0),
            ],
        );
        assert!(harness.state().shell.playhead() > here);
        // A click takes a clip, a drag moves it to a later time.
        let at = text(harness, "second").center();
        click(harness, at);
        assert_eq!(
            harness.state().shell.selection(),
            [SegmentId::new("second")]
        );
        drag(harness, &[at, at + vec2(12.0, 0.0), at + vec2(60.0, 0.0)]);
        let moved = clip(harness, "second");
        assert!(moved.target.start > Micros(3_000_000));
    });
    drop(window);
}

#[test]
fn a_drag_that_leaves_the_timeline_goes_on() {
    let _turn = Turn::new();
    alike(|harness, _| {
        let start = ruler(harness) + vec2(40.0, 0.0);
        // Up over the panels, which are turned over there.
        let up = start - vec2(0.0, 300.0);
        drag(
            harness,
            &[
                start,
                start + vec2(20.0, 0.0),
                up + vec2(60.0, 0.0),
                up + vec2(120.0, 0.0),
            ],
        );
        let end = harness.state().shell.playhead();
        assert!(end > Micros(0));
        // And back again, with the pointer nowhere near the window's edge.
        drag(
            harness,
            &[start, up + vec2(50.0, 0.0), start + vec2(80.0, 0.0)],
        );
        assert!(harness.state().shell.playhead() < end);
    });
}

#[test]
fn the_preview_and_its_buttons_do_what_they_do_in_english() {
    let _turn = Turn::new();
    let mut window = alike(|harness, by| {
        // The picture is over the play button, which has no name to find.
        let play = shapes(harness)
            .iter()
            .find_map(|shape| match shape {
                Shape::Circle(circle) if circle.radius == 18.0 => Some(circle.center),
                _ => None,
            })
            .expect("the play button");
        let middle = pos2(play.x, 200.0);
        drag(
            harness,
            &[middle, middle + vec2(10.0, 0.0), middle + vec2(60.0, 20.0)],
        );
        picture(
            harness,
            if by == 0.0 {
                "preview-en"
            } else {
                "preview-ar"
            },
        );
        assert_eq!(harness.state().shell.selection(), [SegmentId::new("over")]);
        let place = clip(harness, "over").clip.transform.x;
        assert!(place > 0.0, "{place}");
        // The button in the middle of the bar plays.
        click(harness, play);
        assert!(harness.state().shell.playing());
        click(harness, play);
        assert!(!harness.state().shell.playing());
        harness.state_mut().shell.seek(Micros(0));
    });
    // The quality menu opens beside its button and takes its own clicks.
    let quality = window
        .get_by_role_and_label(Role::Button, t!("viewer-quality"))
        .rect();
    click(&mut window, quality.center());
    picture(&mut window, "quality-ar");
    let low = window
        .get_by_role_and_label(Role::RadioButton, t!("viewer-quality-low"))
        .rect();
    assert!((low.center().x - quality.center().x).abs() < 300.0);
    click(&mut window, low.center());
    let settings = window.state().shell.settings();
    assert_eq!(
        settings.playback.preview_quality,
        cutlass_settings::PreviewQuality::Low
    );
}

#[test]
fn the_wheel_moves_the_timeline_as_in_english() {
    let _turn = Turn::new();
    let window = alike(|harness, _| {
        for _ in 0..4 {
            harness.state_mut().shell.zoom_in().unwrap();
        }
        harness.run_steps(2);
        let over = ruler(harness) + vec2(300.0, 60.0);
        step(harness, Event::PointerMoved(over));
        let origin = |harness: &Harness<'_, Window>| harness.state().shell.view_origin();
        let first = origin(harness);
        wheel(harness, vec2(-90.0, 0.0), Modifiers::NONE);
        let second = origin(harness);
        assert!(second > first, "{second:?} after {first:?}");
        wheel(harness, vec2(30.0, 0.0), Modifiers::NONE);
        let third = origin(harness);
        assert!(third < second);
        wheel(harness, vec2(0.0, -60.0), Modifiers::SHIFT);
        assert!(origin(harness) > third);
    });
    drop(window);
}

#[test]
fn a_menu_over_the_timeline_opens_to_the_left_and_takes_its_own_clicks() {
    let _turn = Turn::new();
    let mut harness = window("ar");
    let before = state(&harness);
    let clip = text(&harness, "second").center();
    click_with(&mut harness, clip, PointerButton::Secondary);
    picture(&mut harness, "menu-ar");
    let row = text(&harness, t!("action-delete"));
    assert!(
        row.right() < clip.x + 4.0,
        "{row:?} is not left of {clip:?}"
    );
    // A row with more rows opens them on the left too.
    let entries = menu::clip_entries_for(&TrackType::Video, true, true);
    let parent = entries.iter().find_map(|entry| match entry {
        menu::Entry::Item(item) if !item.children.is_empty() => Some(item),
        _ => None,
    });
    if let Some(parent) = parent
        && let Some(at) = all_of(&harness, parent.label.text()).last().copied()
    {
        step(&mut harness, Event::PointerMoved(at.center()));
        harness.run_steps(4);
        picture(&mut harness, "submenu-ar");
        let child = parent.children.iter().find_map(|entry| match entry {
            menu::Entry::Item(item) => Some(item.label.text()),
            _ => None,
        });
        let child = text(&harness, child.expect("a row"));
        assert!(child.right() < at.right(), "{child:?} beside {at:?}");
    }
    assert_eq!(state(&harness).0, before.0, "the ruler was not touched");
    // The row under the pointer is the one that acts, not the clip below.
    click(&mut harness, row.center());
    let draft = harness.state().shell.draft().unwrap().clone();
    let main = (draft.tracks.iter()).find(|track| track.flag != cutlass_model::TrackFlag::SubVideo);
    let left: Vec<&str> = (main.unwrap().segments.iter())
        .map(|segment| segment.id.as_str())
        .collect();
    assert_eq!(left, ["first"]);
    assert!(
        all_of(&harness, t!("action-delete")).is_empty(),
        "it is shut"
    );

    // A press beside a menu shuts it, whichever part that is in.
    for away in [pos2(1000.0, 300.0), pos2(1200.0, 700.0)] {
        let clip = text(&harness, "first").center();
        click_with(&mut harness, clip, PointerButton::Secondary);
        assert!(!all_of(&harness, t!("action-delete")).is_empty());
        click(&mut harness, away);
        assert!(all_of(&harness, t!("action-delete")).is_empty(), "{away:?}");
    }
}

#[test]
fn a_dialog_over_the_timeline_takes_its_own_clicks() {
    let _turn = Turn::new();
    let mut harness = window("ar");
    harness.key_press_modifiers(Modifiers::COMMAND, Key::Comma);
    harness.run_steps(4);
    let before = state(&harness);
    picture(&mut harness, "settings-ar");
    let ruler = ruler(&harness);
    // What the dialog has below the ruler lies over the lanes.
    let over: Vec<Rect> = harness
        .get_all_by_role(Role::CheckBox)
        .map(|node| node.rect())
        .chain(
            harness
                .query_all_by_role(Role::Switch)
                .map(|node| node.rect()),
        )
        .filter(|rect| rect.top() > ruler.y && rect.bottom() < 700.0)
        .collect();
    let was = harness.state().shell.settings().clone();
    let at = over.first().expect("a control over the lanes").center();
    click(&mut harness, at);
    assert_ne!(*harness.state().shell.settings(), was, "nothing at {at:?}");
    click(&mut harness, at);
    assert_eq!(*harness.state().shell.settings(), was);
    // Neither what the dialog has nor the dim about it lets a click through.
    click(&mut harness, ruler + vec2(200.0, 0.0));
    let after = state(&harness);
    assert_eq!((after.0, after.1, after.2), (before.0, before.1, before.2));
}

#[test]
fn a_change_of_direction_is_whole_at_once_both_ways() {
    let _turn = Turn::new();
    let mut harness = window("en");
    let english = (shapes(&harness), harness.output().shapes.len());
    let assistant = |harness: &Harness<'_, Window>| {
        harness
            .get_by_role_and_label(Role::Button, t!("settings-tab-assistant"))
            .rect()
    };
    let right = assistant(&harness).center();
    for _ in 0..2 {
        speak("ar");
        harness.step();
        let left = assistant(&harness).center();
        assert!(
            left.x < 400.0 && right.x > SCREEN.x - 400.0,
            "{left:?}, {right:?}"
        );
        assert!(text(&harness, t!("settings-tab-assistant")).contains(left));
        speak("en");
        harness.step();
        assert_eq!(assistant(&harness).center(), right);
        assert!(text(&harness, t!("settings-tab-assistant")).contains(right));
    }
    harness.run_steps(4);
    assert_eq!(harness.output().shapes.len(), english.1);
    assert!(
        shapes(&harness) == english.0,
        "the English window is as it was"
    );
    // With the pointer at rest, what comes under it is what is clicked.
    step(
        &mut harness,
        Event::PointerMoved(pos2(SCREEN.x - right.x, right.y)),
    );
    speak("ar");
    harness.run_steps(3);
    let here = assistant(&harness).center();
    step(&mut harness, button(here, PointerButton::Primary, true));
    step(&mut harness, button(here, PointerButton::Primary, false));
    harness.run_steps(3);
    assert!(
        !all_of(&harness, t!("assistant-send")).is_empty(),
        "the assistant opened"
    );
    picture(&mut harness, "assistant-ar");
}

#[test]
fn the_window_is_turned_over_but_not_its_timeline() {
    let _turn = Turn::new();
    let mut english = window("en");
    picture(&mut english, "window-en");
    let export = t!("common-export");
    let mut arabic = window("ar");
    picture(&mut arabic, "window-ar");
    // The library is at the right, the export button at the left, and the
    // clips and the ruler where they always are.
    for words in ["first", "second", "Hello"] {
        assert_eq!(all_of(&english, words), all_of(&arabic, words), "{words}");
    }
    assert_eq!(ruler(&english), ruler(&arabic));
    let (was, is) = (text(&english, export), text(&arabic, t!("common-export")));
    assert!(
        was.left() > SCREEN.x - 280.0 && is.right() < 280.0,
        "{was:?}, {is:?}"
    );
}

#[test]
fn a_card_carried_to_the_timeline_lands_under_the_pointer() {
    let _turn = Turn::new();
    alike(|harness, by| {
        let card = all_of(harness, "missing.mp4")
            .into_iter()
            .min_by(|a, b| a.top().total_cmp(&b.top()))
            .expect("the card")
            .center()
            - vec2(0.0, 40.0);
        let lane = text(harness, "second").center() + vec2(80.0, -55.0);
        step(harness, Event::PointerMoved(card));
        step(harness, button(card, PointerButton::Primary, true));
        for part in 1..=6_u8 {
            step(
                harness,
                Event::PointerMoved(card.lerp(lane, f32::from(part) / 6.0)),
            );
        }
        harness.run_steps(2);
        picture(
            harness,
            if by == 0.0 {
                "carried-en"
            } else {
                "carried-ar"
            },
        );
        step(harness, button(lane, PointerButton::Primary, false));
        harness.run_steps(3);
        let draft = harness.state().shell.draft().unwrap();
        let clips: usize = draft.tracks.iter().map(|track| track.segments.len()).sum();
        assert_eq!(clips, 5, "it was not dropped");
    });
}

fn press(harness: &mut Harness<'_, Window>, words: &str) {
    let at = text(harness, words).center();
    click(harness, at);
}

/// The other pages of the window, for the eye: with no pictures wanted this
/// only sees that each opens where it is drawn.
#[test]
fn the_other_pages_open_where_they_are_drawn() {
    let _turn = Turn::new();
    let mut harness = window("ar");
    harness.set_size(vec2(1500.0, 1300.0));
    harness.run_steps(4);
    let at = text(&harness, "missing.mp4").center() + vec2(60.0, 20.0);
    click(&mut harness, at);
    assert_eq!(harness.state().shell.selection(), [SegmentId::new("over")]);
    let (speed, adjust) = (t!("inspector-tab-speed"), t!("inspector-tab-adjust"));
    for (tab, page, name) in [
        (speed, Some(t!("inspector-speed-page-curve")), "speed"),
        (adjust, Some(t!("inspector-page-curves")), "curves"),
        (adjust, Some(t!("inspector-page-wheels")), "wheels"),
        (t!("inspector-tab-animation"), None, "animation"),
        (t!("inspector-tab-audio"), None, "audio"),
    ] {
        press(&mut harness, tab);
        if let Some(page) = page {
            press(&mut harness, page);
        }
        picture(&mut harness, &format!("inspector-{name}-ar"));
    }
    for (shelf, name) in [
        (t!("library-text"), "Text"),
        (t!("library-shapes"), "Shapes"),
        (t!("library-stickers"), "Stickers"),
    ] {
        press(&mut harness, shelf);
        picture(&mut harness, &format!("shelf-{name}-ar"));
    }
    press(&mut harness, t!("cover-box"));
    picture(&mut harness, "cover-ar");
    harness.key_press(Key::Escape);
    harness.run_steps(4);
    press(&mut harness, t!("common-export"));
    picture(&mut harness, "export-ar");
}
