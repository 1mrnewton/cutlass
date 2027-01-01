//! Key bindings.
//!
//! A shortcut change is not a draft undo step. The binding is an action
//! name and the keys that run it. A field this record does not name stays
//! on the binding.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Settings;

/// Every action a shortcut can run, with its name in the settings window,
/// in the order the window lists them.
pub const ACTIONS: &[(&str, &str)] = &[
    ("play", "Play or pause"),
    ("frame_back", "Back one frame"),
    ("frame_forward", "Forward one frame"),
    ("shuttle_back", "Shuttle back"),
    ("shuttle_stop", "Shuttle stop"),
    ("shuttle_forward", "Shuttle forward"),
    ("mark_in", "Mark in"),
    ("mark_out", "Mark out"),
    ("clear_marks", "Clear marks"),
    ("select_tool", "Select tool"),
    ("blade_tool", "Split tool"),
    ("undo", "Undo"),
    ("redo", "Redo"),
    ("redo_y", "Redo (second key)"),
    ("split", "Split at the playhead"),
    ("delete", "Delete"),
    ("ripple_delete", "Ripple delete"),
    ("delete_left", "Delete left of the playhead"),
    ("delete_right", "Delete right of the playhead"),
    ("copy", "Copy"),
    ("cut", "Cut"),
    ("paste", "Paste"),
    ("curve_editor", "Edit curves"),
    ("select_all", "Select all"),
    ("extract_audio", "Extract audio"),
    ("deactivate", "Turn a clip off or on"),
    ("compound", "Create compound clip"),
    ("group", "Group"),
    ("ungroup", "Ungroup"),
    ("copy_attributes", "Copy attributes"),
    ("paste_attributes", "Paste attributes"),
    ("speed_curves", "Show variable speed animation"),
    ("angle_viewer", "Open or close the angle viewer"),
    ("angle_1", "Show angle 1"),
    ("angle_2", "Show angle 2"),
    ("angle_3", "Show angle 3"),
    ("angle_4", "Show angle 4"),
    ("angle_5", "Show angle 5"),
    ("angle_6", "Show angle 6"),
    ("angle_7", "Show angle 7"),
    ("angle_8", "Show angle 8"),
    ("angle_9", "Show angle 9"),
    ("zoom_in", "Zoom in on the timeline"),
    ("zoom_out", "Zoom out of the timeline"),
    ("zoom_fit", "Fit the timeline"),
    ("settings", "Settings"),
];

/// The keys an action has before the user changes them. Keys are names
/// joined by `+`: `ctrl`, `primary` (Command on a Mac, Control elsewhere),
/// `shift`, `alt`, then the key.
#[must_use]
pub fn default_keys(action: &str) -> Option<&'static str> {
    Some(match action {
        "play" => "space",
        "frame_back" => "left",
        "frame_forward" => "right",
        "shuttle_back" => "j",
        "shuttle_stop" => "k",
        "shuttle_forward" => "l",
        "mark_in" => "i",
        "mark_out" => "o",
        "clear_marks" => "alt+x",
        "select_tool" => "a",
        "blade_tool" => "b",
        "undo" => "primary+z",
        "redo" => "primary+shift+z",
        // Control-Y is the second redo. Away from a Mac, Control is the
        // primary key.
        "redo_y" if cfg!(target_os = "macos") => "ctrl+y",
        "redo_y" => "primary+y",
        "split" => "s",
        "delete" => "delete",
        "ripple_delete" => "shift+delete",
        "delete_left" => "q",
        "delete_right" => "w",
        "copy" => "primary+c",
        "cut" => "primary+x",
        "paste" => "primary+v",
        "select_all" => "primary+a",
        "extract_audio" => "primary+shift+s",
        "deactivate" => "v",
        "compound" => "alt+g",
        "group" => "primary+g",
        "ungroup" => "primary+shift+g",
        "copy_attributes" => "primary+shift+c",
        "paste_attributes" => "primary+shift+v",
        "curve_editor" => "alt+k",
        "speed_curves" => "shift+alt+k",
        "angle_viewer" => "alt+v",
        // These act only while the angle viewer is open.
        "angle_1" => "1",
        "angle_2" => "2",
        "angle_3" => "3",
        "angle_4" => "4",
        "angle_5" => "5",
        "angle_6" => "6",
        "angle_7" => "7",
        "angle_8" => "8",
        "angle_9" => "9",
        "zoom_in" => "primary+plus",
        "zoom_out" => "primary+minus",
        "zoom_fit" => "primary+0",
        "settings" => "primary+comma",
        _ => return None,
    })
}

/// The name of an action in the settings window, or the action itself.
#[must_use]
pub fn action_label(action: &str) -> &str {
    ACTIONS
        .iter()
        .find(|(name, _)| *name == action)
        .map_or(action, |(_, label)| label)
}

/// `keys` as a person reads them: `⇧⌘S` on a Mac, `Ctrl+Shift+S`
/// elsewhere. Empty keys read as an empty string.
#[must_use]
pub fn keys_label(keys: &str, mac: bool) -> String {
    let mut out = String::new();
    let parts: Vec<&str> = keys.split('+').filter(|part| !part.is_empty()).collect();
    let Some((key, modifiers)) = parts.split_last() else {
        return out;
    };
    let order: &[&str] = if mac {
        &["ctrl", "alt", "shift", "primary"]
    } else {
        &["primary", "ctrl", "alt", "shift"]
    };
    for name in order {
        if !modifiers.contains(name) {
            continue;
        }
        let shown = match (*name, mac) {
            ("ctrl", true) => "⌃",
            ("alt", true) => "⌥",
            ("shift", true) => "⇧",
            ("primary", true) => "⌘",
            ("ctrl" | "primary", false) => "Ctrl+",
            ("alt", false) => "Alt+",
            ("shift", false) => "Shift+",
            _ => "",
        };
        out.push_str(shown);
    }
    let key = match *key {
        "space" => "Space".to_owned(),
        "left" => if mac { "←" } else { "Left" }.to_owned(),
        "right" => if mac { "→" } else { "Right" }.to_owned(),
        "up" => if mac { "↑" } else { "Up" }.to_owned(),
        "down" => if mac { "↓" } else { "Down" }.to_owned(),
        "delete" => if mac { "⌫" } else { "Delete" }.to_owned(),
        "comma" => ",".to_owned(),
        "period" => ".".to_owned(),
        "plus" => "+".to_owned(),
        "minus" => "-".to_owned(),
        other => other.to_uppercase(),
    };
    out.push_str(&key);
    out
}

/// `keys` in words, for a line of text such as a notice or a tip:
/// `Cmd+Shift+S` on a Mac, `Ctrl+Shift+S` elsewhere. [`keys_label`] writes
/// a Mac's keys as symbols, which a font may not have; these words any
/// font can write. Empty keys read as an empty string.
#[must_use]
pub fn keys_words(keys: &str, mac: bool) -> String {
    if !mac {
        return keys_label(keys, false);
    }
    let parts: Vec<&str> = keys.split('+').filter(|part| !part.is_empty()).collect();
    let Some((key, modifiers)) = parts.split_last() else {
        return String::new();
    };
    let mut out = String::new();
    for (name, word) in [
        ("primary", "Cmd+"),
        ("ctrl", "Ctrl+"),
        ("alt", "Opt+"),
        ("shift", "Shift+"),
    ] {
        if modifiers.contains(&name) {
            out.push_str(word);
        }
    }
    let key = match *key {
        "space" => "Space".to_owned(),
        "left" => "Left".to_owned(),
        "right" => "Right".to_owned(),
        "up" => "Up".to_owned(),
        "down" => "Down".to_owned(),
        "delete" => "Delete".to_owned(),
        "comma" => ",".to_owned(),
        "period" => ".".to_owned(),
        "plus" => "+".to_owned(),
        "minus" => "-".to_owned(),
        other => other.to_uppercase(),
    };
    out.push_str(&key);
    out
}

impl Settings {
    /// Give every action without a binding its default keys. A binding the
    /// user cleared stays cleared, and a default someone else already holds
    /// is left off.
    pub fn ensure_default_shortcuts(&mut self) {
        // The original Alt+K opened the speed overlay. Keep any other
        // assignment and never take a chord from another action.
        if !self.shortcuts.iter().any(|s| s.action == "curve_editor")
            && let Some(old) = self
                .shortcuts
                .iter_mut()
                .find(|s| s.action == "speed_curves" && s.keys == "alt+k")
        {
            old.action = "curve_editor".to_owned();
        }
        for (action, _) in ACTIONS {
            if self
                .shortcuts
                .iter()
                .any(|shortcut| shortcut.action == *action)
            {
                continue;
            }
            let keys = default_keys(action).unwrap_or_default();
            let taken = self.shortcuts.iter().any(|shortcut| shortcut.keys == keys);
            self.shortcuts.push(Shortcut {
                action: (*action).to_owned(),
                keys: if taken {
                    String::new()
                } else {
                    keys.to_owned()
                },
                ..Shortcut::default()
            });
        }
    }

    /// The action `keys` run, if any.
    #[must_use]
    pub fn action_for(&self, keys: &str) -> Option<&str> {
        if keys.is_empty() {
            return None;
        }
        self.shortcuts
            .iter()
            .find(|shortcut| shortcut.keys == keys)
            .map(|shortcut| shortcut.action.as_str())
    }

    /// The keys that run `action`, empty when none.
    #[must_use]
    pub fn keys_for(&self, action: &str) -> &str {
        self.shortcuts
            .iter()
            .find(|shortcut| shortcut.action == action)
            .map_or("", |shortcut| shortcut.keys.as_str())
    }

    /// Bind `keys` to `action`. Another action that held the same keys
    /// loses them, and its name comes back. Empty keys clear the binding.
    pub fn bind(&mut self, action: &str, keys: &str) -> Option<String> {
        let mut displaced = None;
        if !keys.is_empty() {
            for shortcut in &mut self.shortcuts {
                if shortcut.keys == keys && shortcut.action != action {
                    shortcut.keys.clear();
                    displaced = Some(shortcut.action.clone());
                }
            }
        }
        match self
            .shortcuts
            .iter_mut()
            .find(|shortcut| shortcut.action == action)
        {
            Some(shortcut) => keys.clone_into(&mut shortcut.keys),
            None => self.shortcuts.push(Shortcut {
                action: action.to_owned(),
                keys: keys.to_owned(),
                ..Shortcut::default()
            }),
        }
        displaced
    }

    /// Put every known action back on its default keys. Bindings for
    /// actions this build does not know are kept.
    pub fn reset_shortcuts(&mut self) {
        self.shortcuts
            .retain(|shortcut| !ACTIONS.iter().any(|(action, _)| *action == shortcut.action));
        self.ensure_default_shortcuts();
    }
}

/// One action and the keys that run it.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Shortcut {
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub keys: String,
    /// Keys this record does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

#[cfg(test)]
mod tests {
    use super::{ACTIONS, Shortcut, action_label, default_keys, keys_label};
    use crate::Settings;

    #[test]
    fn every_action_has_a_label_and_distinct_default_keys() {
        let mut seen = Vec::new();
        for (action, label) in ACTIONS {
            assert!(!label.is_empty());
            assert_eq!(action_label(action), *label);
            let keys = default_keys(action).unwrap();
            assert!(!seen.contains(&keys), "{keys} twice");
            seen.push(keys);
        }
        assert_eq!(action_label("future"), "future");
    }

    #[test]
    fn upgrading_the_graph_shortcut_leaves_custom_bindings_alone() {
        let mut settings = Settings::default();
        settings.ensure_default_shortcuts();
        settings
            .shortcuts
            .retain(|s| s.action != "curve_editor" && s.action != "duplicate");
        settings.bind("speed_curves", "alt+k");
        settings.bind("delete", "primary+d");
        let mut custom = settings.clone();
        custom.bind("speed_curves", "alt+j");
        for _ in 0..2 {
            settings.ensure_default_shortcuts();
            custom.ensure_default_shortcuts();
        }
        assert_eq!(settings.action_for("alt+k"), Some("curve_editor"));
        assert_eq!(settings.action_for("shift+alt+k"), Some("speed_curves"));
        assert_eq!(settings.action_for("primary+d"), Some("delete"));
        assert_eq!(custom.action_for("alt+j"), Some("speed_curves"));
    }

    #[test]
    fn defaults_fill_the_gaps_and_keep_what_the_user_set() {
        let mut settings = Settings::default();
        settings.bind("undo", "primary+y");
        settings.bind("split", "");
        settings.ensure_default_shortcuts();
        assert_eq!(settings.keys_for("undo"), "primary+y");
        assert_eq!(settings.keys_for("split"), "");
        assert_eq!(settings.keys_for("play"), "space");
        assert_eq!(settings.action_for("primary+z"), None);
        assert_eq!(settings.action_for(""), None);
        assert_eq!(settings.shortcuts.len(), ACTIONS.len());
        // Off a Mac, the second redo's default is what undo now holds.
        if !cfg!(target_os = "macos") {
            assert_eq!(settings.keys_for("redo_y"), "");
        }
    }

    #[test]
    fn binding_taken_keys_moves_them_and_names_the_loser() {
        let mut settings = Settings::default();
        settings.ensure_default_shortcuts();
        assert_eq!(settings.bind("split", "space").as_deref(), Some("play"));
        assert_eq!(settings.action_for("space"), Some("split"));
        assert_eq!(settings.keys_for("play"), "");
        assert_eq!(settings.bind("split", "space"), None);
        settings.bind("future", "f");
        settings.reset_shortcuts();
        assert_eq!(settings.keys_for("play"), "space");
        assert_eq!(settings.keys_for("split"), "s");
        assert_eq!(settings.keys_for("future"), "f");
    }

    #[test]
    fn keys_read_as_each_system_writes_them() {
        // In words, for a line of text: no symbol a font may lack.
        assert_eq!(super::keys_words("primary+shift+s", true), "Cmd+Shift+S");
        assert_eq!(super::keys_words("ctrl+alt+left", true), "Ctrl+Opt+Left");
        assert_eq!(super::keys_words("shift+delete", true), "Shift+Delete");
        assert_eq!(super::keys_words("space", true), "Space");
        assert_eq!(super::keys_words("", true), "");
        assert_eq!(super::keys_words("primary+shift+s", false), "Ctrl+Shift+S");
        for (action, _) in ACTIONS {
            let keys = default_keys(action).unwrap_or("");
            assert!(super::keys_words(keys, true).is_ascii(), "{action}");
        }
        assert_eq!(keys_label("primary+shift+s", true), "⇧⌘S");
        assert_eq!(keys_label("primary+shift+s", false), "Ctrl+Shift+S");
        assert_eq!(keys_label("alt+x", true), "⌥X");
        assert_eq!(keys_label("ctrl+y", true), "⌃Y");
        assert_eq!(keys_label("space", false), "Space");
        assert_eq!(keys_label("shift+delete", true), "⇧⌫");
        assert_eq!(keys_label("primary+comma", true), "⌘,");
        assert_eq!(keys_label("primary+plus", true), "⌘+");
        assert_eq!(keys_label("primary+minus", false), "Ctrl+-");
        assert_eq!(super::keys_words("primary+plus", true), "Cmd++");
        assert_eq!(keys_label("", true), "");
    }

    #[test]
    fn a_binding_keeps_an_unnamed_field() {
        let shortcut: Shortcut =
            serde_json::from_str(r#"{"action":"split","keys":"s","future_key":true}"#).unwrap();
        assert_eq!(shortcut.action, "split");
        assert_eq!(shortcut.keys, "s");
        assert_eq!(shortcut.rest["future_key"], true);
        let value = serde_json::to_value(&shortcut).unwrap();
        assert_eq!(value["action"], "split");
        assert_eq!(value["keys"], "s");
        assert_eq!(value["future_key"], true);
    }

    #[test]
    fn a_missing_binding_is_empty() {
        let shortcut: Shortcut = serde_json::from_str("{}").unwrap();
        assert_eq!(shortcut, Shortcut::default());
        assert!(shortcut.action.is_empty());
        assert!(shortcut.keys.is_empty());
        assert!(shortcut.rest.is_empty());
    }
}
