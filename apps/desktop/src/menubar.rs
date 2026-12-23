//! The menu bar: every command the window has, in menus. On macOS it is
//! the system's own menu bar; the window's menus run the same commands.
//!
//! An item's id is either a shortcut action from the settings, run by
//! [`crate::shell::Shell::run_action`], or one of the window commands
//! below, which open a dialog or a page.

/// One item: its id and the name the menu shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub id: &'static str,
    pub label: &'static str,
}

/// One menu: its title and items, `None` for a separator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Menu {
    pub title: &'static str,
    pub items: &'static [Option<Item>],
}

const fn item(id: &'static str, label: &'static str) -> Option<Item> {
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
        title: "File",
        items: &[
            item(OPEN, "Open…"),
            item(PROJECTS, "Projects"),
            None,
            item(SAVE, "Save"),
            item(SAVE_TEMPLATE, "Save as template…"),
            item(IMPORT, "Import…"),
            item(IMPORT_CAPTIONS, "Import captions…"),
            item(EXPORT, "Export…"),
            None,
            item(SETTINGS, "Settings…"),
        ],
    },
    Menu {
        title: "Edit",
        items: &[
            item("select_tool", "Select tool"),
            item("blade_tool", "Split tool"),
            None,
            item("undo", "Undo"),
            item("redo", "Redo"),
            item(CLEAR_HISTORY, "Clear undo history…"),
            None,
            item("cut", "Cut"),
            item("copy", "Copy"),
            item("paste", "Paste"),
            item("delete", "Delete"),
            item("ripple_delete", "Ripple delete"),
            item("select_all", "Select all"),
        ],
    },
    Menu {
        title: "Clip",
        items: &[
            item("split", "Split at the playhead"),
            item("delete_left", "Delete left of the playhead"),
            item("delete_right", "Delete right of the playhead"),
            None,
            item("extract_audio", "Extract audio"),
            item("deactivate", "Turn the clip off or on"),
            item("compound", "Create compound clip"),
            item("group", "Group"),
            item("ungroup", "Ungroup"),
            None,
            item("copy_attributes", "Copy attributes"),
            item("paste_attributes", "Paste attributes"),
            None,
            item("speed_curves", "Show variable speed animation"),
        ],
    },
    Menu {
        title: "Timeline",
        items: &[
            item("zoom_in", "Zoom in"),
            item("zoom_out", "Zoom out"),
            item("zoom_fit", "Zoom to fit"),
        ],
    },
    Menu {
        title: "Playback",
        items: &[
            item("play", "Play or pause"),
            item("frame_back", "Back one frame"),
            item("frame_forward", "Forward one frame"),
            None,
            item("shuttle_back", "Shuttle back"),
            item("shuttle_stop", "Shuttle stop"),
            item("shuttle_forward", "Shuttle forward"),
            None,
            item("mark_in", "Mark in"),
            item("mark_out", "Mark out"),
            item("clear_marks", "Clear marks"),
        ],
    },
    Menu {
        title: "Help",
        items: &[
            item(CHECK_UPDATES, "Check for updates…"),
            None,
            item(LICENSES, "Licenses"),
            item(EXPORT_LOG, "Export log…"),
        ],
    },
];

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

/// The system menu bar on macOS, built from [`MENUS`]. A chosen item is
/// waiting in [`Native::take`].
#[cfg(target_os = "macos")]
pub struct Native {
    _menu: muda::Menu,
    chosen: std::sync::mpsc::Receiver<String>,
    /// Each action's item, with the keys it shows now.
    items: Vec<(&'static str, muda::MenuItem, String)>,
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
        let app = Submenu::new("Cutlass", true);
        let about = AboutMetadata {
            name: Some("Cutlass".to_owned()),
            version: Some(env!("CARGO_PKG_VERSION").to_owned()),
            ..AboutMetadata::default()
        };
        let quits = PredefinedMenuItem::quit(None);
        let asks = MenuItem::with_id(QUIT, "Quit Cutlass", true, "cmd+q".parse().ok());
        app.append_items(&[
            &PredefinedMenuItem::about(None, Some(about)),
            &PredefinedMenuItem::separator(),
            &MenuItem::with_id(SETTINGS, "Settings…", true, None),
            &PredefinedMenuItem::separator(),
            &PredefinedMenuItem::services(None),
            &PredefinedMenuItem::separator(),
            &PredefinedMenuItem::hide(None),
            &PredefinedMenuItem::hide_others(None),
            &PredefinedMenuItem::show_all(None),
            &PredefinedMenuItem::separator(),
            &quits,
        ])
        .ok()?;
        bar.append(&app).ok()?;
        let mut items = Vec::new();
        for menu in MENUS {
            let submenu = Submenu::new(menu.title, true);
            for entry in menu.items {
                let added = match entry {
                    Some(item) => {
                        let row = MenuItem::with_id(item.id, item.label, true, None);
                        let added = submenu.append(&row);
                        items.push((item.id, row, String::new()));
                        added
                    }
                    None => submenu.append(&PredefinedMenuItem::separator()),
                };
                added.ok()?;
            }
            bar.append(&submenu).ok()?;
        }
        let window = Submenu::new("Window", true);
        window
            .append_items(&[
                &PredefinedMenuItem::minimize(None),
                &PredefinedMenuItem::fullscreen(None),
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
        let titles: Vec<&str> = MENUS.iter().map(|menu| menu.title).collect();
        let changed = cutlass_platform_apple::menu_keys_shown_only(&titles);
        let keys_shown = changed == titles.len();
        if !keys_shown {
            cutlass_logger::warn!(
                "the menu bar shows no keys: {changed} of {} menus leave keys to the window",
                titles.len()
            );
        }
        Some(Self {
            _menu: bar,
            chosen,
            items,
            app,
            quits,
            asks,
            asking: false,
            quit,
            keys_shown,
        })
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
}
