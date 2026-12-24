//! A picture clip's Track matte section: the clip it shows inside, how
//! that clip keeps it (its coverage or its brightness), and Invert.

use egui::Ui;

use cutlass_model::{MatteMode, SegmentId};

use crate::shell::Shell;
use crate::{ui, widgets};

use super::inspector::{InspectorState, body, label_row, note, section, send, switch_row};

/// What each way of keeping is called.
const MODES: [(MatteMode, &str); 2] = [(MatteMode::Alpha, "Alpha"), (MatteMode::Luma, "Luma")];

/// The Track matte section. Switched on, the clip takes the first clip it
/// can show inside; that clip is then drawn only as its matte.
pub(super) fn track_matte(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let worn = shell.track_matte();
    let choices = shell.matte_choices();
    let header = section(
        ui,
        state,
        "track-matte",
        "Track matte",
        Some((worn.is_some(), !choices.is_empty() || worn.is_some())),
        false,
    );
    if header.toggled {
        let first = choices.first().map(|(id, _)| id.clone());
        let next = if worn.is_some() { None } else { first };
        send(shell, move |shell| {
            shell.set_matte(next, MatteMode::Alpha, false)
        });
        return;
    }
    if !header.open {
        return;
    }
    let Some((source, mode, invert)) = worn else {
        body(ui, |ui| {
            note(
                ui,
                "Show this clip only inside another clip on the timeline.",
            );
        });
        return;
    };
    let mut wanted: Option<(SegmentId, MatteMode, bool)> = None;
    body(ui, |ui| {
        let named = choices
            .iter()
            .find(|(id, _)| *id == source)
            .map_or(source.as_str(), |(_, name)| name.as_str());
        label_row(ui, "Inside", |ui| {
            let pick = egui::ComboBox::from_id_salt("track-matte-source")
                .selected_text(named)
                .show_ui(ui, |ui| {
                    for (id, name) in &choices {
                        if ui
                            .add(ui::Choice::new(*id == source, name).wide())
                            .clicked()
                        {
                            wanted = Some((id.clone(), mode, invert));
                        }
                    }
                });
            widgets::named_pick(&pick.response, "Inside", named);
        });
        label_row(ui, "Keep by", |ui| {
            let shown = MODES
                .iter()
                .find(|(each, _)| *each == mode)
                .map_or("Alpha", |(_, name)| name);
            let pick = egui::ComboBox::from_id_salt("track-matte-mode")
                .selected_text(shown)
                .show_ui(ui, |ui| {
                    for (each, name) in MODES {
                        if ui.add(ui::Choice::new(each == mode, name).wide()).clicked() {
                            wanted = Some((source.clone(), each, invert));
                        }
                    }
                });
            widgets::named_pick(&pick.response, "Keep by", shown);
        });
        if switch_row(ui, "Invert", invert, true).clicked() {
            wanted = Some((source.clone(), mode, !invert));
        }
    });
    if let Some((next, mode, invert)) = wanted {
        send(shell, move |shell| {
            shell.set_matte(Some(next), mode, invert)
        });
    }
}
