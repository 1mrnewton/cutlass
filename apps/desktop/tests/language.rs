//! The window's language, end to end: the picker in Settings, the assistant,
//! and the settings file.
//!
//! These tests are a program of their own because the language is the whole
//! process's, and the window's other tests find their widgets by the English
//! words. They take turns for the same reason.

#![cfg(test)]

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use cutlass::language::{Follower, system};
use cutlass::shell::Shell;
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
        let generation = cutlass_settings::save(&self.file(), 0, &settings).unwrap();
        let (decoders, encoders) = cutlass::register_codecs();
        let mut shell = Shell::new(decoders, encoders, settings);
        shell.keep_settings_file(self.file(), generation);
        shell.open_folder(&self.folder.join("project")).unwrap();
        let builder = Harness::builder()
            .with_size(egui::vec2(1280.0, 800.0))
            // Every language is listed in its own script, and what the
            // window's fonts lack is a box here.
            .allow_missing_glyphs();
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
                show(&mut window.shell, ui, &mut window.view, None);
            },
            Window {
                shell,
                view: ViewState::new(),
                follower: Follower::default(),
                changes: Vec::new(),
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
    /// What the menu bar and the fonts would be told.
    changes: Vec<Language>,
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
        harness.get_by_role_and_label(egui::accesskit::Role::RadioButton, known.name());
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
    let generation = cutlass_settings::load(&bench.file()).unwrap().generation;
    let set = |harness: &mut Harness<'_, Window>, generation: u64, tag: &str| {
        let call = cutlass_agent::ToolCall {
            id: "s".to_owned(),
            name: "settings.set".to_owned(),
            arguments: serde_json::json!({
                "expected_generation": generation,
                "changes": { "language": tag },
            })
            .to_string(),
        };
        harness.state_mut().shell.run_agent_tool(&call, &[]).outcome
    };
    let refused = set(&mut harness, generation, "xx");
    assert!(refused.is_error);
    harness.step();
    assert_eq!(current(), system());

    let done = set(&mut harness, generation, other.tag());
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
