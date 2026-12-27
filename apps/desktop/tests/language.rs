//! The window's language, end to end: the picker in Settings, the assistant,
//! the menus and the settings file.
//!
//! These tests are a program of their own because the language is the whole
//! process's, and the window's other tests find their widgets by the English
//! words. They take turns for the same reason.

#![cfg(test)]

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use cutlass::language::{Follower, system};
use cutlass::menu;
use cutlass::menubar::MENUS;
use cutlass::shell::Shell;
use cutlass::ui_fonts::{WindowFonts, draws, label};
use cutlass::view::{ViewState, show};
use cutlass_i18n::{Language, current, languages, set_current};
use cutlass_settings::Settings;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

static TURN: Mutex<()> = Mutex::new(());

/// A project and a settings file of its own, and the window's turn.
struct Bench {
    folder: PathBuf,
    _turn: MutexGuard<'static, ()>,
}

impl Bench {
    fn new(name: &str) -> Self {
        let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        set_current(language("en"));
        let folder =
            std::env::temp_dir().join(format!("cutlass-language-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(folder.join("project")).unwrap();
        cutlass_store::Folder::new(cutlass_model::Draft::empty("draft"))
            .save(&folder.join("project"))
            .unwrap();
        Self {
            folder,
            _turn: turn,
        }
    }

    fn file(&self) -> PathBuf {
        self.folder.join("settings.json")
    }

    fn saved(&self) -> String {
        cutlass_settings::load(&self.file())
            .unwrap()
            .settings
            .language
    }

    /// The window as `DesktopWindow` draws it: the language first, then
    /// everything else.
    fn window(&self, setting: &str) -> Harness<'static, Window> {
        let settings = Settings {
            language: setting.to_owned(),
            ..Settings::default()
        };
        cutlass_settings::save(&self.file(), 0, &settings).unwrap();
        self.restarted()
    }

    /// The window as it starts, with the settings its file holds.
    fn restarted(&self) -> Harness<'static, Window> {
        let kept = cutlass_settings::load(&self.file()).unwrap();
        let (settings, generation) = (kept.settings, kept.generation);
        let (decoders, encoders) = cutlass::register_codecs();
        let mut shell = Shell::new(decoders, encoders, settings);
        shell.keep_settings_file(self.file(), generation);
        shell.open_folder(&self.folder.join("project")).unwrap();
        // A character no font draws stops the test.
        let builder = Harness::builder().with_size(egui::vec2(1280.0, 800.0));
        let builder = if pictures().is_some() {
            builder.wgpu()
        } else {
            builder
        };
        let mut harness = builder.build_ui_state(
            |ui, window: &mut Window| {
                let setting = &window.shell.settings().language;
                window
                    .changes
                    .extend(window.follower.follow(setting, ui.ctx()));
                window.fonts.follow(window.shell.window_faces(), ui.ctx());
                show(&mut window.shell, ui, &mut window.view, None);
                if let Some(entries) = window.menu {
                    menu::show(
                        ui.ctx(),
                        egui::Id::unique("right-click"),
                        egui::pos2(300.0, 20.0),
                        entries,
                        &|_| true,
                    );
                }
            },
            Window {
                shell,
                view: ViewState::new(),
                follower: Follower::default(),
                fonts: WindowFonts::default(),
                changes: Vec::new(),
                menu: None,
            },
        );
        harness.run_steps(4);
        harness
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        set_current(language("en"));
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

struct Window {
    shell: Shell,
    view: ViewState,
    follower: Follower,
    fonts: WindowFonts,
    /// What the menu bar would be told.
    changes: Vec<Language>,
    /// A right-click menu to draw over the window.
    menu: Option<&'static [menu::Entry<'static>]>,
}

fn language(tag: &str) -> Language {
    Language::from_tag(tag).unwrap()
}

/// A language that is not the one this machine is set to.
fn another() -> Language {
    let tag = if system() == language("de") {
        "ja"
    } else {
        "de"
    };
    language(tag)
}

fn pictures() -> Option<PathBuf> {
    std::env::var_os("CUTLASS_RENDER_DIR").map(PathBuf::from)
}

fn picture(harness: &mut Harness<'_, Window>, name: &str) {
    if let Some(folder) = pictures() {
        std::fs::create_dir_all(&folder).unwrap();
        let image = harness.render().unwrap();
        image.save(folder.join(format!("{name}.png"))).unwrap();
    }
}

fn open_settings(harness: &mut Harness<'_, Window>) {
    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Comma);
    harness.run_steps(4);
}

/// The list of languages, as a screen reader finds it.
fn list<'a>(harness: &'a Harness<'_, Window>) -> egui_kittest::Node<'a> {
    let name = cutlass_i18n::t!("settings-language");
    harness.get_by_role_and_label(egui::accesskit::Role::ComboBox, name)
}

/// What the list shows while it is closed.
fn shown(harness: &Harness<'_, Window>) -> String {
    list(harness).value().unwrap()
}

/// Choose `name` in the open list.
fn choose(harness: &mut Harness<'_, Window>, name: &str) {
    harness
        .get_by_role_and_label(egui::accesskit::Role::RadioButton, name)
        .click();
    harness.run_steps(4);
}

/// Change the language as the assistant does, with its `settings.set`.
fn set_by_assistant(
    harness: &mut Harness<'_, Window>,
    bench: &Bench,
    tag: impl Into<serde_json::Value>,
) -> cutlass_agent::ToolOutcome {
    let generation = cutlass_settings::load(&bench.file()).unwrap().generation;
    let call = cutlass_agent::ToolCall {
        id: "s".to_owned(),
        name: "settings.set".to_owned(),
        arguments: serde_json::json!({
            "expected_generation": generation,
            "changes": { "language": tag.into() },
        })
        .to_string(),
    };
    harness.state_mut().shell.run_agent_tool(&call, &[]).outcome
}

fn follow_the_system() -> String {
    cutlass_i18n::t!("settings-language-system", language = system().name())
}

#[test]
fn a_language_picked_in_settings_shows_at_once_and_is_saved_and_the_system_comes_back() {
    let bench = Bench::new("picker");
    let mut harness = bench.window("");
    assert_eq!(current(), system(), "an empty setting follows the system");
    open_settings(&mut harness);
    picture(&mut harness, "language-general");
    harness.state_mut().changes.clear();

    let other = another();
    assert_eq!(shown(&harness), follow_the_system());
    // Every language is offered, by its own name.
    list(&harness).click();
    harness.run_steps(4);
    for known in languages() {
        let name = label(*known, harness.state().shell.window_faces());
        harness.get_by_role_and_label(egui::accesskit::Role::RadioButton, &name);
    }
    picture(&mut harness, "language-list");
    choose(&mut harness, other.name());
    assert_eq!(current(), other);
    assert_eq!(harness.state().changes, [other], "told once");
    assert_eq!(harness.state().shell.settings().language, other.tag());
    assert_eq!(bench.saved(), other.tag());
    picture(&mut harness, "language-chosen");

    // The list now shows the language's name, and the way back.
    assert_eq!(shown(&harness), other.name());
    list(&harness).click();
    harness.run_steps(4);
    choose(&mut harness, &follow_the_system());
    assert_eq!(current(), system());
    assert_eq!(harness.state().changes, [other, system()]);
    assert_eq!(bench.saved(), "");
    assert_eq!(shown(&harness), follow_the_system());
}

#[test]
fn a_saved_language_is_the_windows_from_its_first_frame() {
    let bench = Bench::new("saved");
    let other = another();
    let harness = bench.window(other.tag());
    assert_eq!(current(), other);
    assert_eq!(harness.state().changes, [other]);
}

/// One person's week with it: the system's language, one picked in Settings,
/// one the assistant sets, and the app closed and opened after each.
#[test]
fn each_way_of_changing_the_language_is_kept_over_a_restart() {
    let bench = Bench::new("restart");
    let shown_in = |harness: &Harness<'_, Window>| {
        // The File menu's title is on the screen in the window's language.
        let file = cutlass_i18n::t!("menu-file");
        assert!(painted(harness).iter().any(|(text, _)| text == file));
        (current(), file)
    };
    // As a new process starts: in English, until the window says otherwise.
    let restart = |harness: Harness<'static, Window>| {
        drop(harness);
        set_current(language("en"));
        bench.restarted()
    };
    let mut harness = restart(bench.window(""));
    let first = shown_in(&harness);
    assert_eq!(first.0, system());

    let picked = another();
    open_settings(&mut harness);
    list(&harness).click();
    harness.run_steps(4);
    choose(&mut harness, picked.name());
    let before = shown_in(&harness);
    assert_eq!(before.0, picked);
    assert_ne!(before.1, first.1);
    let mut harness = restart(harness);
    assert_eq!(shown_in(&harness), before);

    // One this computer has the letters for: a Linux without fonts for
    // Japanese or Arabic still draws French.
    let asked = ["ja", "ar", "fr"]
        .into_iter()
        .find(|tag| {
            let faces = harness.state().shell.window_faces();
            ![picked, system()].contains(&language(tag)) && draws(language(tag), faces)
        })
        .unwrap_or("es");
    let done = set_by_assistant(&mut harness, &bench, asked);
    assert!(!done.is_error, "{}", done.content);
    harness.run_steps(4);
    let before = shown_in(&harness);
    assert_eq!(before.0, language(asked));
    let mut harness = restart(harness);
    assert_eq!(shown_in(&harness), before);
    open_settings(&mut harness);
    assert_eq!(shown(&harness), language(asked).name());

    // Null gives it back to the system.
    let done = set_by_assistant(&mut harness, &bench, serde_json::Value::Null);
    assert!(!done.is_error, "{}", done.content);
    let harness = restart(harness);
    assert_eq!(shown_in(&harness), first);
    assert_eq!(bench.saved(), "");
}

#[test]
fn a_language_this_version_lacks_follows_the_system_and_stays_in_the_file() {
    let bench = Bench::new("unknown");
    let mut harness = bench.window("xx-Future");
    assert_eq!(current(), system());
    open_settings(&mut harness);
    assert_eq!(shown(&harness), follow_the_system());
    // Something else changed in Settings writes the file and keeps it.
    harness.get_by_label("Loop at the end").click();
    harness.run_steps(4);
    let saved = cutlass_settings::load(&bench.file()).unwrap().settings;
    assert!(saved.playback.loop_playback);
    assert_eq!(saved.language, "xx-Future");
}

#[test]
fn the_assistants_change_shows_in_the_open_window_on_its_next_frame() {
    let bench = Bench::new("assistant");
    let mut harness = bench.window("");
    let other = another();
    let refused = set_by_assistant(&mut harness, &bench, "xx");
    assert!(refused.is_error);
    harness.step();
    assert_eq!(current(), system());

    let done = set_by_assistant(&mut harness, &bench, other.tag());
    assert!(!done.is_error, "{}", done.content);
    assert_eq!(current(), system(), "not in the middle of a frame");
    harness.step();
    assert_eq!(current(), other);
    assert_eq!(bench.saved(), other.tag());
}

#[test]
fn following_tells_of_a_change_once_and_asks_for_a_frame() {
    let _bench = Bench::new("follower");
    let ctx = egui::Context::default();
    let mut follower = Follower::default();
    let other = another();
    assert!(!follower.follows(other.tag()));
    assert_eq!(follower.follow(other.tag(), &ctx), Some(other));
    assert!(ctx.has_requested_repaint());
    assert!(follower.follows(other.tag()));
    assert_eq!(follower.follow(other.tag(), &ctx), None);
    // A setting that changes and means the same language says nothing.
    let same = other.tag().to_uppercase();
    assert!(!follower.follows(&same));
    assert_eq!(follower.follow(&same, &ctx), None);
    assert!(follower.follows(&same));
}

/// Every piece of text drawn, with where it is.
fn painted(harness: &Harness<'_, Window>) -> Vec<(String, egui::Rect)> {
    fn words(shape: &egui::Shape, into: &mut Vec<(String, egui::Rect)>) {
        match shape {
            egui::Shape::Text(text) => {
                into.push((text.galley.text().to_owned(), text.visual_bounding_rect()));
            }
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| words(shape, into)),
            _ => {}
        }
    }
    let mut found = Vec::new();
    for clipped in &harness.output().shapes {
        words(&clipped.shape, &mut found);
    }
    found
}

fn bracketed(words: &str) -> bool {
    words.starts_with('[') && words.ends_with(']')
}

/// Whether `words` name a key, as a row draws its shortcut.
fn is_key(words: &str) -> bool {
    ["Ctrl", "Alt"].contains(&words)
        || cutlass_settings::ACTIONS.iter().any(|(action, _)| {
            let keys = cutlass_settings::default_keys(action).unwrap_or("");
            menu::shortcut_for(keys).trim_start_matches(['⌃', '⌥', '⇧', '⌘']) == words
        })
}

/// Open the window's own menus one after another, and give for each its title
/// and the texts it brought.
fn window_menus(harness: &mut Harness<'_, Window>) -> Vec<(String, Vec<String>)> {
    let mut menus = Vec::new();
    for menu in MENUS {
        let title = menu.title.text().to_owned();
        let before: Vec<String> = painted(harness).into_iter().map(|(text, _)| text).collect();
        assert!(before.contains(&title), "no {title} menu in {before:?}");
        // The bar is at the top; a word may be used elsewhere too.
        let press = |harness: &mut Harness<'_, Window>| {
            harness
                .get_all_by_label(&title)
                .min_by(|a, b| a.rect().top().total_cmp(&b.rect().top()))
                .expect("the menu's button")
                .click();
            harness.run_steps(4);
        };
        press(harness);
        let mut rows: Vec<String> = painted(harness).into_iter().map(|(text, _)| text).collect();
        for text in &before {
            if let Some(at) = rows.iter().position(|row| row == text) {
                rows.remove(at);
            }
        }
        assert!(!rows.is_empty(), "{title} opened nothing");
        picture(harness, &format!("menu-{}-{}", menu.id, current().tag()));
        press(harness);
        menus.push((title, rows));
    }
    menus
}

#[test]
fn the_windows_menus_follow_the_language_there_and_back_twice() {
    let bench = Bench::new("menus");
    let mut harness = bench.window("en");
    let english = window_menus(&mut harness);
    let titles: Vec<&str> = english.iter().map(|(title, _)| title.as_str()).collect();
    assert_eq!(
        titles,
        ["File", "Edit", "Clip", "Timeline", "Playback", "Help"]
    );
    let file = &english[0].1;
    for row in ["Open…", "Settings…", "Save", "Import…", "Import captions…"] {
        assert!(file.iter().any(|text| text == row), "no {row} in {file:?}");
    }
    let english_words: Vec<&str> = english
        .iter()
        .flat_map(|(title, rows)| std::iter::once(title).chain(rows))
        .map(String::as_str)
        .filter(|words| !is_key(words))
        .collect();
    assert!(english_words.len() > 40, "{english_words:?}");

    for _ in 0..2 {
        let set = |harness: &mut Harness<'_, Window>, tag: &str| {
            harness
                .state_mut()
                .shell
                .update_settings(|settings| settings.language = tag.to_owned());
            harness.run_steps(4);
            assert_eq!(current(), language(tag));
        };
        set(&mut harness, "en-XA");
        let stretched = window_menus(&mut harness);
        for ((title, rows), (was, before)) in stretched.iter().zip(&english) {
            assert!(bracketed(title), "{was} still says {title}");
            assert_eq!(rows.len(), before.len(), "{was}");
            for row in rows {
                assert!(bracketed(row) || is_key(row), "{row} in {was}");
                assert!(!english_words.contains(&row.as_str()), "{row} in {was}");
            }
        }
        set(&mut harness, "en");
        assert_eq!(window_menus(&mut harness), english);
    }
}

/// The menus in the real words of every language, drawn in the faces this
/// computer has: a character none of them holds stops the test. A language
/// it has no font for is skipped, and the test says so. With
/// `CUTLASS_RENDER_DIR` set the pictures are kept to look at.
#[test]
fn the_menus_are_drawn_whole_in_every_language_this_computer_can_draw() {
    use cutlass_model::TrackType;

    let bench = Bench::new("every-language");
    let mut harness = bench.window("en");
    // Room for the longest menu, so that none of its rows is scrolled away.
    harness.set_size(egui::vec2(1280.0, 1000.0));
    harness.run_steps(2);
    let english = window_menus(&mut harness);
    let window = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 1000.0));
    for language in languages() {
        let tag = language.tag();
        if !draws(*language, harness.state().shell.window_faces()) {
            eprintln!("skipped {tag}: no font here draws it");
            continue;
        }
        harness
            .state_mut()
            .shell
            .update_settings(|settings| settings.language = tag.to_owned());
        harness.run_steps(4);
        assert_eq!(current(), *language);
        for ((title, rows), (was, before)) in window_menus(&mut harness).iter().zip(&english) {
            assert_eq!(
                rows.len(),
                before.len(),
                "{was}, {title} in {tag}: {rows:?}"
            );
        }
        let entries = menu::clip_entries_for(&TrackType::Video, true, true);
        harness.state_mut().menu = Some(entries);
        harness.run_steps(2);
        picture(&mut harness, &format!("right-click-{tag}"));
        let shown = painted(&harness);
        for entry in entries {
            let menu::Entry::Item(item) = entry else {
                continue;
            };
            let words = item.label.text();
            assert!(
                shown
                    .iter()
                    .any(|(text, rect)| text == words && window.contains_rect(*rect)),
                "{words} is not whole in {tag}"
            );
        }
        harness.state_mut().menu = None;
        harness.run_steps(2);
    }
}

/// The right-click menus as the window draws them, stretched. With
/// `CUTLASS_RENDER_DIR` set the pictures are kept to look at.
#[test]
fn a_right_click_menu_over_the_window_is_drawn_in_its_language() {
    use cutlass_model::TrackType;

    let bench = Bench::new("right-click");
    let mut harness = bench.window("en-XA");
    // Room for the longest menu, so that none of its rows is scrolled away.
    harness.set_size(egui::vec2(1280.0, 1000.0));
    harness.run_steps(2);
    let before: Vec<String> = painted(&harness)
        .into_iter()
        .map(|(text, _)| text)
        .collect();
    for (name, entries) in [
        ("video", menu::clip_entries(&TrackType::Video)),
        (
            "compound",
            menu::clip_entries_for(&TrackType::Video, true, true),
        ),
        ("audio", menu::clip_entries(&TrackType::Audio)),
        ("text", menu::clip_entries(&TrackType::Text)),
        ("track", menu::TRACK_HEAD),
        ("library", menu::LIBRARY_CARD),
        ("library-empty", menu::LIBRARY_EMPTY),
    ] {
        harness.state_mut().menu = Some(entries);
        harness.run_steps(2);
        // A row with a submenu, opened under the pointer.
        let parent = entries.iter().rev().find_map(|entry| match entry {
            menu::Entry::Item(item) if !item.children.is_empty() => Some(item),
            _ => None,
        });
        if let Some(parent) = parent {
            let (_, rect) = painted(&harness)
                .into_iter()
                .find(|(text, _)| text == parent.label.text())
                .expect("the row");
            harness.hover_at(rect.center());
            harness.run_steps(4);
        }
        picture(&mut harness, &format!("right-click-{name}"));
        let shown = painted(&harness);
        let children = parent.map_or(&[][..], |parent| parent.children);
        for entry in entries.iter().chain(children) {
            let menu::Entry::Item(item) = entry else {
                continue;
            };
            let words = item.label.text();
            assert!(bracketed(words), "{words}");
            assert!(
                shown.iter().any(|(text, _)| text == words),
                "{name} lacks {words}"
            );
        }
        for (text, _) in &shown {
            assert!(
                bracketed(text) || is_key(text) || before.contains(text),
                "{text} in {name}"
            );
        }
        harness.state_mut().menu = None;
        harness.run_steps(2);
    }
}

/// A row's characters from left to right, as egui drew them or as the order
/// they are read in has them. A word that runs right to left is one mark:
/// its letters have other shapes and numbers of them.
fn outline(characters: impl Iterator<Item = char>) -> String {
    let mut outline = String::new();
    for character in characters {
        let word = cutlass_text::is_right_to_left(character)
            || (cutlass_text::is_attached(character) && outline.ends_with('W'));
        if !word {
            outline.push(character);
        } else if !outline.ends_with('W') {
            outline.push('W');
        }
    }
    outline
}

/// Check that each text the window shows with Arabic letters in it is read in
/// order, and give how many there were. With pictures wanted, the texts and
/// their places are kept beside `name`'s, to set them again elsewhere.
fn read_in_order(harness: &mut Harness<'_, Window>, name: &str) -> usize {
    fn texts<'s>(shape: &'s egui::Shape, into: &mut Vec<&'s egui::epaint::TextShape>) {
        match shape {
            egui::Shape::Text(text) => into.push(text),
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| texts(shape, into)),
            _ => {}
        }
    }
    picture(harness, name);
    let mut found = Vec::new();
    for clipped in &harness.output().shapes {
        texts(&clipped.shape, &mut found);
    }
    found.retain(|text| cutlass_text::has_right_to_left(text.galley.text()));
    let mut places = String::new();
    for text in &found {
        let galley = &text.galley;
        let words = galley.text();
        let rect = text.visual_bounding_rect();
        places.push_str(&format!(
            "{} {} {} {} {} {}\n",
            rect.left(),
            rect.top(),
            rect.width(),
            rect.height(),
            galley.rows.len(),
            words.replace('\n', " ")
        ));
        if galley.rows.len() != 1 || galley.elided {
            continue;
        }
        let characters: Vec<char> = words.chars().collect();
        let order = cutlass_text::line_order(words, Some(1));
        let read = outline(order.into_iter().map(|(index, level)| {
            let character = characters[index];
            if level % 2 == 1 {
                cutlass_text::mirrored(character)
            } else {
                character
            }
        }));
        let glyphs = &galley.rows[0].glyphs;
        assert_eq!(
            outline(glyphs.iter().map(|glyph| glyph.chr)),
            read,
            "{words}"
        );
    }
    if let Some(folder) = pictures() {
        std::fs::write(folder.join(format!("{name}.txt")), places).unwrap();
    }
    found.len()
}

fn wheel(harness: &mut Harness<'_, Window>, by: f32) {
    harness.event(egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, by),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
        modifiers: egui::Modifiers::NONE,
    });
    harness.run_steps(20);
}

/// The Arabic window with the fonts this computer has; without one for
/// Arabic there is nothing to look at, and the test says so.
#[test]
fn every_arabic_text_of_the_menus_and_settings_is_read_in_order() {
    let arabic = language("ar");
    let bench = Bench::new("right-to-left");
    let mut harness = bench.window("ar");
    if !draws(arabic, harness.state().shell.window_faces()) {
        eprintln!("skipped: no font here draws Arabic");
        return;
    }
    // Fine enough to see each letter and dot, and tall enough for a page.
    harness.set_pixels_per_point(2.0);
    harness.run_steps(2);
    harness.set_size(egui::vec2(1280.0, 1800.0));
    harness.run_steps(4);
    assert!(read_in_order(&mut harness, "order-window") >= MENUS.len());
    for menu in MENUS {
        let press = |harness: &mut Harness<'_, Window>| {
            harness
                .get_all_by_label(menu.title.text())
                .min_by(|a, b| a.rect().top().total_cmp(&b.rect().top()))
                .expect("the menu's button")
                .click();
            harness.run_steps(4);
        };
        press(&mut harness);
        assert!(read_in_order(&mut harness, &format!("order-menu-{}", menu.id)) > MENUS.len());
        press(&mut harness);
    }
    open_settings(&mut harness);
    for (page, title) in [
        ("general", cutlass_i18n::t!("settings-tab-general")),
        ("assistant", cutlass_i18n::t!("settings-tab-assistant")),
        ("shortcuts", cutlass_i18n::t!("settings-tab-shortcuts")),
    ] {
        harness
            .get_all_by_label(title)
            .next()
            .expect("the page's tab")
            .click();
        harness.run_steps(4);
        harness.hover_at(egui::pos2(800.0, 1150.0));
        // To the end of the page, a part at a time.
        let mut before = Vec::new();
        for part in 1.. {
            harness.run_steps(4);
            let mut shown = painted(&harness);
            // An empty text is nowhere.
            shown.retain(|(text, _)| !text.is_empty());
            if shown == before {
                assert!(part > 2, "the {page} page did not scroll");
                break;
            }
            before = shown;
            let name = format!("order-settings-{page}-{part}");
            assert!(read_in_order(&mut harness, &name) > 10);
            wheel(&mut harness, -500.0);
        }
        // The tabs are at the top of it.
        wheel(&mut harness, 9_000.0);
    }
}

/// The spoken language's row is there for a model that hears several.
#[test]
fn the_speech_part_writes_its_size_and_names_its_list_in_the_language() {
    let bench = Bench::new("speech");
    let mut harness = bench.window("de");
    harness.set_size(egui::vec2(1280.0, 1800.0));
    harness.run_steps(2);
    open_settings(&mut harness);
    let whisper = cutlass_speech::model::WHISPER;
    harness
        .get_by_role_and_label(egui::accesskit::Role::RadioButton, whisper.short)
        .click();
    harness.run_steps(4);
    let size = format!("{:.1} GB", whisper.bytes() as f64 / 1e9).replace('.', ",");
    let note = painted(&harness)
        .into_iter()
        .find(|(text, _)| text.contains(whisper.license) && text.contains(&size));
    assert!(note.is_some(), "no {size}");
    // Each of these finds one list and no more.
    list(&harness);
    let spoken = cutlass_i18n::t!("settings-speech-language");
    harness.get_by_role_and_label(egui::accesskit::Role::ComboBox, spoken);
    picture(&mut harness, "language-speech");
}

/// What a frame of the English window costs, for `/usr/bin/time -l`: run it
/// with `CUTLASS_FRAMES` at two counts and take the difference.
#[test]
#[ignore = "a measurement"]
fn frames_of_the_english_window() {
    let count = std::env::var("CUTLASS_FRAMES").map_or(100, |count| count.parse().unwrap());
    let bench = Bench::new("frames");
    let mut harness = bench.window("en");
    open_settings(&mut harness);
    eprintln!(
        "{} texts, {} shapes",
        painted(&harness).len(),
        harness.output().shapes.len()
    );
    harness.run_steps(count);
}
