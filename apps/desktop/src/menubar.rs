//! The menu bar: every command the window has, in menus. On macOS it is
//! the system's own menu bar; the window's menus run the same commands.
//!
//! An item's id is either a shortcut action from the settings, run by
//! [`crate::shell::Shell::run_action`], or one of the window commands
//! below, which open a dialog or a page.

use crate::menu::Label;

// The shortcut actions' names, which the settings list too: the action's id with
// hyphens for its underscores.
cutlass_i18n::keys!("action-");

/// One item: its id and the name the menu shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub id: &'static str,
    pub label: Label<'static>,
}

/// One menu: its id, its title and its items, `None` for a separator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Menu {
    pub id: &'static str,
    pub title: Label<'static>,
    pub items: &'static [Option<Item>],
}

const fn item(id: &'static str, label: Label<'static>) -> Option<Item> {
    Some(Item { id, label })
}

/// Commands the window runs itself, apart from the shortcut actions.
pub const OPEN: &str = "open";
pub const SAVE: &str = "save";
pub const SAVE_TEMPLATE: &str = "save_template";
pub const IMPORT: &str = "import";
pub const IMPORT_CAPTIONS: &str = "import_captions";
pub const EXPORT: &str = "export";
pub const PROJECTS: &str = "projects";
pub const SETTINGS: &str = "settings";
pub const LICENSES: &str = "licenses";
pub const EXPORT_LOG: &str = "export_log";
pub const CHECK_UPDATES: &str = "check_updates";
pub const CLEAR_HISTORY: &str = "clear_history";

/// Quit in the macOS app menu while an export runs.
#[cfg(target_os = "macos")]
const QUIT: &str = "quit";

/// The menus, in order. The app menu of macOS (About, Hide, Quit) comes
/// before them there.
pub const MENUS: &[Menu] = &[
    Menu {
        id: "file",
        title: Label::Id("menu-file"),
        items: &[
            item(OPEN, Label::Id("menu-open")),
            item(PROJECTS, Label::Id("menu-projects")),
            None,
            item(SAVE, Label::Id("menu-save")),
            item(SAVE_TEMPLATE, Label::Id("menu-save-as-template")),
            item(IMPORT, Label::Id("menu-import")),
            item(IMPORT_CAPTIONS, Label::Id("menu-import-captions")),
            item(EXPORT, Label::Id("menu-export")),
            None,
            item(SETTINGS, Label::Id("menu-settings")),
        ],
    },
    Menu {
        id: "edit",
        title: Label::Id("menu-edit"),
        items: &[
            item("select_tool", Label::Id("action-select-tool")),
            item("blade_tool", Label::Id("action-blade-tool")),
            None,
            item("undo", Label::Id("action-undo")),
            item("redo", Label::Id("action-redo")),
            item(CLEAR_HISTORY, Label::Id("menu-clear-undo-history")),
            None,
            item("cut", Label::Id("action-cut")),
            item("copy", Label::Id("action-copy")),
            item("paste", Label::Id("action-paste")),
            item("delete", Label::Id("action-delete")),
            item("ripple_delete", Label::Id("action-ripple-delete")),
            item("select_all", Label::Id("action-select-all")),
        ],
    },
    Menu {
        id: "clip",
        title: Label::Id("menu-clip"),
        items: &[
            item("split", Label::Id("action-split")),
            item("delete_left", Label::Id("action-delete-left")),
            item("delete_right", Label::Id("action-delete-right")),
            None,
            item("extract_audio", Label::Id("action-extract-audio")),
            item("deactivate", Label::Id("menu-toggle-clip")),
            item("compound", Label::Id("action-compound")),
            item("group", Label::Id("action-group")),
            item("ungroup", Label::Id("action-ungroup")),
            None,
            item("copy_attributes", Label::Id("action-copy-attributes")),
            item("paste_attributes", Label::Id("action-paste-attributes")),
            None,
            item("curve_editor", Label::Id("action-curve-editor")),
            item("speed_curves", Label::Id("action-speed-curves")),
        ],
    },
    Menu {
        id: "timeline",
        title: Label::Id("menu-timeline"),
        items: &[
            item("zoom_in", Label::Id("menu-zoom-in")),
            item("zoom_out", Label::Id("menu-zoom-out")),
            item("zoom_fit", Label::Id("menu-zoom-fit")),
        ],
    },
    Menu {
        id: "playback",
        title: Label::Id("menu-playback"),
        items: &[
            item("play", Label::Id("action-play")),
            item("frame_back", Label::Id("action-frame-back")),
            item("frame_forward", Label::Id("action-frame-forward")),
            None,
            item("shuttle_back", Label::Id("action-shuttle-back")),
            item("shuttle_stop", Label::Id("action-shuttle-stop")),
            item("shuttle_forward", Label::Id("action-shuttle-forward")),
            None,
            item("mark_in", Label::Id("action-mark-in")),
            item("mark_out", Label::Id("action-mark-out")),
            item("clear_marks", Label::Id("action-clear-marks")),
            None,
            item("angle_viewer", Label::Id("action-angle-viewer")),
            item("angle_1", Label::Id("action-angle-1")),
            item("angle_2", Label::Id("action-angle-2")),
            item("angle_3", Label::Id("action-angle-3")),
            item("angle_4", Label::Id("action-angle-4")),
            item("angle_5", Label::Id("action-angle-5")),
            item("angle_6", Label::Id("action-angle-6")),
            item("angle_7", Label::Id("action-angle-7")),
            item("angle_8", Label::Id("action-angle-8")),
            item("angle_9", Label::Id("action-angle-9")),
        ],
    },
    Menu {
        id: "help",
        title: Label::Id("menu-help"),
        items: &[
            item(CHECK_UPDATES, Label::Id("menu-check-for-updates")),
            None,
            item(LICENSES, Label::Id("menu-licenses")),
            item(EXPORT_LOG, Label::Id("menu-export-log")),
        ],
    },
];

/// The menu `id`.
#[must_use]
pub fn menu(id: &str) -> Option<&'static Menu> {
    MENUS.iter().find(|menu| menu.id == id)
}

/// Every item, menu by menu.
pub fn items() -> impl Iterator<Item = &'static Item> {
    MENUS.iter().flat_map(|menu| menu.items.iter().flatten())
}

/// Whether `id` is a command the window runs itself.
#[must_use]
pub fn is_window_command(id: &str) -> bool {
    [
        OPEN,
        SAVE,
        SAVE_TEMPLATE,
        IMPORT,
        IMPORT_CAPTIONS,
        EXPORT,
        PROJECTS,
        SETTINGS,
        LICENSES,
        EXPORT_LOG,
        CHECK_UPDATES,
        CLEAR_HISTORY,
    ]
    .contains(&id)
}

/// A key binding from the settings, such as `primary+shift+s`, as the menu
/// bar writes its keys: `cmd+shift+s`. The settings' `delete` is the
/// Backspace key, and only the number pad's plus is written `+` there.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn accelerator(chord: &str) -> String {
    chord
        .split('+')
        .map(|part| match part {
            "primary" => "cmd",
            "delete" => "backspace",
            "plus" => "numadd",
            other => other,
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// Something in the menu bar that has a name.
#[cfg(target_os = "macos")]
enum Named {
    Menu(muda::Submenu),
    Row(muda::MenuItem),
    /// A row the system runs, such as Hide.
    System(muda::PredefinedMenuItem),
}

/// `label` as the menu bar takes it, where a lone `&` would mark a key.
#[cfg(target_os = "macos")]
fn title(label: Label<'static>) -> String {
    label.text().replace('&', "&&")
}

/// The system's own row `make` builds, called `label` and kept in `names`.
#[cfg(target_os = "macos")]
fn system(
    names: &mut Vec<(Label<'static>, Named)>,
    label: Label<'static>,
    make: impl FnOnce(Option<&str>) -> muda::PredefinedMenuItem,
) -> muda::PredefinedMenuItem {
    let row = make(Some(&title(label)));
    names.push((label, Named::System(row.clone())));
    row
}

/// Whether every menu of [`MENUS`] shows its keys and leaves the presses to
/// the window. The menus are found by the titles they show now.
#[cfg(target_os = "macos")]
fn keys_left_to_the_window() -> bool {
    let titles: Vec<&str> = MENUS.iter().map(|menu| menu.title.text()).collect();
    let changed = cutlass_platform_apple::menu_keys_shown_only(&titles);
    if changed != titles.len() {
        cutlass_logger::warn!(
            "the menu bar shows no keys: {changed} of {} menus leave keys to the window",
            titles.len()
        );
    }
    changed == titles.len()
}

/// The system menu bar on macOS, built from [`MENUS`]. A chosen item is
/// waiting in [`Native::take`].
#[cfg(target_os = "macos")]
pub struct Native {
    _menu: muda::Menu,
    chosen: std::sync::mpsc::Receiver<String>,
    /// Each action's item, with the keys it shows now.
    items: Vec<(&'static str, muda::MenuItem, String)>,
    /// All that has a name, for [`Native::rename`].
    names: Vec<(Label<'static>, Named)>,
    /// The app menu, whose last item quits.
    app: muda::Submenu,
    /// The system's Quit, which ends the app at once.
    quits: muda::PredefinedMenuItem,
    /// The Quit in its place while quitting would lose something.
    asks: muda::MenuItem,
    /// `asks` is the one in the menu.
    asking: bool,
    /// `asks` was chosen.
    quit: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The menus show keys only once AppKit leaves key presses to the
    /// window; until then an item with keys would take them.
    keys_shown: bool,
}

#[cfg(target_os = "macos")]
impl Native {
    /// Build the menu bar and put it up. `wake` asks for a frame when an
    /// item is chosen.
    pub fn install(wake: impl Fn() + Send + Sync + 'static) -> Option<Self> {
        use muda::{AboutMetadata, Menu as Bar, MenuItem, PredefinedMenuItem, Submenu};

        let bar = Bar::new();
        let mut names = Vec::new();
        // i18n: not shown: the app's name is the same in every language.
        let app = Submenu::new("Cutlass", true);
        let about = AboutMetadata {
            // i18n: not shown: the app's name is the same in every language.
            name: Some("Cutlass".to_owned()),
            version: Some(env!("CARGO_PKG_VERSION").to_owned()),
            ..AboutMetadata::default()
        };
        let settings = Label::Id("menu-settings");
        let settings_row = MenuItem::with_id(SETTINGS, title(settings), true, None);
        names.push((settings, Named::Row(settings_row.clone())));
        // Two rows of one name, of which the menu holds one at a time.
        let quit_label = Label::Id("menu-app-quit");
        let quits = system(&mut names, quit_label, PredefinedMenuItem::quit);
        let asks = MenuItem::with_id(QUIT, title(quit_label), true, "cmd+q".parse().ok());
        names.push((quit_label, Named::Row(asks.clone())));
        app.append_items(&[
            &system(&mut names, Label::Id("menu-app-about"), |text| {
                PredefinedMenuItem::about(text, Some(about))
            }),
            &PredefinedMenuItem::separator(),
            &settings_row,
            &PredefinedMenuItem::separator(),
            &system(
                &mut names,
                Label::Id("menu-app-services"),
                PredefinedMenuItem::services,
            ),
            &PredefinedMenuItem::separator(),
            &system(
                &mut names,
                Label::Id("menu-app-hide"),
                PredefinedMenuItem::hide,
            ),
            &system(
                &mut names,
                Label::Id("menu-app-hide-others"),
                PredefinedMenuItem::hide_others,
            ),
            &system(
                &mut names,
                Label::Id("menu-app-show-all"),
                PredefinedMenuItem::show_all,
            ),
            &PredefinedMenuItem::separator(),
            &quits,
        ])
        .ok()?;
        bar.append(&app).ok()?;
        let mut items = Vec::new();
        for menu in MENUS {
            let submenu = Submenu::new(title(menu.title), true);
            names.push((menu.title, Named::Menu(submenu.clone())));
            for entry in menu.items {
                let added = match entry {
                    Some(item) => {
                        let row = MenuItem::with_id(item.id, title(item.label), true, None);
                        let added = submenu.append(&row);
                        names.push((item.label, Named::Row(row.clone())));
                        items.push((item.id, row, String::new()));
                        added
                    }
                    None => submenu.append(&PredefinedMenuItem::separator()),
                };
                added.ok()?;
            }
            bar.append(&submenu).ok()?;
        }
        let window_title = Label::Id("menu-window");
        let window = Submenu::new(title(window_title), true);
        names.push((window_title, Named::Menu(window.clone())));
        window
            .append_items(&[
                &system(
                    &mut names,
                    Label::Id("menu-window-minimize"),
                    PredefinedMenuItem::minimize,
                ),
                &system(
                    &mut names,
                    Label::Id("menu-window-full-screen"),
                    PredefinedMenuItem::fullscreen,
                ),
            ])
            .ok()?;
        bar.append(&window).ok()?;
        window.set_as_windows_menu_for_nsapp();
        bar.init_for_nsapp();
        let (sender, chosen) = std::sync::mpsc::channel();
        let quit = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let chose_quit = std::sync::Arc::clone(&quit);
        muda::MenuEvent::set_event_handler(Some(move |event: muda::MenuEvent| {
            if event.id().0 == QUIT {
                chose_quit.store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                let _ = sender.send(event.id().0.clone());
            }
            wake();
        }));
        Some(Self {
            _menu: bar,
            chosen,
            items,
            names,
            app,
            quits,
            asks,
            asking: false,
            quit,
            keys_shown: keys_left_to_the_window(),
        })
    }

    /// Show every name in the window's language as it is now. The menus and
    /// their items stay the same ones, so ids, keys and what is greyed do too.
    pub fn rename(&mut self) {
        for (label, named) in &self.names {
            let words = title(*label);
            match named {
                Named::Menu(menu) => menu.set_text(words),
                Named::Row(row) => row.set_text(words),
                Named::System(row) => row.set_text(words),
            }
        }
        self.keys_shown = keys_left_to_the_window();
    }

    /// Whether the menus show their items' keys.
    #[must_use]
    pub fn shows_keys(&self) -> bool {
        self.keys_shown
    }

    /// With `ask`, Quit in the app menu is told to the window, by
    /// [`Self::quit_chosen`], for it to ask first; without, it is the
    /// system's own, which ends the app at once. Quit in the Dock always is.
    pub fn ask_before_quit(&mut self, ask: bool) {
        if ask == self.asking {
            return;
        }
        self.asking = ask;
        let (goes, comes): (&dyn muda::IsMenuItem, &dyn muda::IsMenuItem) = if ask {
            (&self.quits, &self.asks)
        } else {
            (&self.asks, &self.quits)
        };
        if let Err(error) = self.app.append(comes).and_then(|()| self.app.remove(goes)) {
            cutlass_logger::warn!("the Quit menu item: {error}");
        }
    }

    /// Whether the Quit that asks was chosen since the last call.
    pub fn quit_chosen(&self) -> bool {
        self.quit.swap(false, std::sync::atomic::Ordering::Relaxed)
    }

    /// Show each item's keys from `keys_for`, the settings' bindings. Only
    /// an item whose keys changed is touched, so this runs every frame.
    pub fn show_keys<'a>(&mut self, keys_for: impl Fn(&str) -> &'a str) {
        if !self.keys_shown {
            return;
        }
        for (id, row, shown) in &mut self.items {
            let keys = keys_for(id);
            if keys == shown.as_str() {
                continue;
            }
            let parsed = if keys.is_empty() {
                Ok(None)
            } else {
                accelerator(keys)
                    .parse::<muda::accelerator::Accelerator>()
                    .map(Some)
            };
            match parsed.map(|accelerator| row.set_accelerator(accelerator)) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => cutlass_logger::warn!("menu keys for {id}: {error}"),
                Err(error) => cutlass_logger::warn!("menu keys {keys} for {id}: {error}"),
            }
            keys.clone_into(shown);
        }
    }

    /// The items chosen since the last call, oldest first.
    pub fn take(&self) -> Vec<String> {
        self.chosen.try_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_binding_reads_as_menu_bar_keys() {
        assert_eq!(accelerator("primary+shift+s"), "cmd+shift+s");
        assert_eq!(accelerator("shift+delete"), "shift+backspace");
        assert_eq!(accelerator("alt+g"), "alt+g");
        assert_eq!(accelerator("space"), "space");
        for (action, _) in cutlass_settings::ACTIONS {
            let keys = cutlass_settings::default_keys(action).unwrap_or("");
            #[cfg(target_os = "macos")]
            assert!(
                accelerator(keys)
                    .parse::<muda::accelerator::Accelerator>()
                    .is_ok(),
                "{action}: {keys}"
            );
            assert!(!accelerator(keys).contains("primary"), "{action}");
        }
    }

    #[test]
    fn every_command_is_in_a_menu_once() {
        let ids: Vec<&str> = items().map(|item| item.id).collect();
        let mut unique = ids.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), ids.len(), "no item twice");
        for (action, _) in cutlass_settings::ACTIONS {
            // The second redo key is the same command as Redo.
            if *action == "redo_y" {
                continue;
            }
            assert!(ids.contains(action), "{action} has no menu item");
        }
        for id in &ids {
            assert!(
                is_window_command(id)
                    || cutlass_settings::ACTIONS
                        .iter()
                        .any(|(action, _)| action == id),
                "{id} runs nothing"
            );
        }
    }

    /// Each shortcut action is named once, by its message. The settings keep
    /// the English names for the phones, and the two must not part.
    #[test]
    fn every_action_has_a_message_that_says_in_english_what_the_settings_do() {
        for (action, english) in cutlass_settings::ACTIONS {
            let id = format!("action-{}", action.replace('_', "-"));
            assert_eq!(cutlass_i18n::text(&id), *english);
        }
        for item in items() {
            if let Label::Id(id) = item.label
                && let Some(action) = id.strip_prefix("action-")
            {
                assert_eq!(
                    action,
                    item.id.replace('_', "-"),
                    "named for another command"
                );
            }
        }
    }

    /// An id English lacks would show its own words, without the brackets.
    #[test]
    fn every_title_and_item_is_a_message() {
        let stretched = cutlass_i18n::Language::from_tag("en-XA").expect("a debug build has it");
        for shown in MENUS
            .iter()
            .map(|menu| menu.title)
            .chain(items().map(|item| item.label))
        {
            assert!(matches!(shown, Label::Id(_)), "{shown:?}");
            assert!(!shown.text().starts_with('['), "{shown:?}");
            let words = cutlass_i18n::within(stretched, || shown.text());
            assert!(
                words.starts_with('[') && words.ends_with(']'),
                "{shown:?} shows {words}"
            );
        }
    }

    #[test]
    fn a_menu_is_found_by_its_id() {
        for wanted in MENUS {
            assert_eq!(menu(wanted.id), Some(wanted));
        }
        assert_eq!(menu("Edit"), None, "not by its title");
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn a_lone_ampersand_is_not_taken_for_a_key() {
        assert_eq!(title(Label::Text("Cut & paste")), "Cut && paste");
        assert_eq!(title(Label::Id("menu-open")), "Open…");
    }
}
