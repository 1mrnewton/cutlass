//! A picture clip's Track matte section: the clip it shows inside, how
//! that clip keeps it (its coverage or its brightness), and Invert.

use egui::Ui;

use cutlass_i18n::t;
use cutlass_model::{MatteMode, SegmentId};

use crate::shell::Shell;
use crate::{ui, widgets};

use super::inspector::{InspectorState, body, label_row, note, section, send, switch_row};

/// What each way of keeping is called.
fn modes() -> [(MatteMode, &'static str); 2] {
    [
        (MatteMode::Alpha, t!("inspector-matte-alpha")),
        (MatteMode::Luma, t!("inspector-matte-luma")),
    ]
}

/// The Track matte section. Switched on, the clip takes the first clip it
/// can show inside; that clip is then drawn only as its matte.
pub(super) fn track_matte(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let worn = shell.track_matte();
    let choices = shell.matte_choices();
    let header = section(
        ui,
        state,
        "track-matte",
        t!("inspector-matte"),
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
            note(ui, t!("inspector-matte-note"));
        });
        return;
    };
    let mut wanted: Option<(SegmentId, MatteMode, bool)> = None;
    body(ui, |ui| {
        let named = choices
            .iter()
            .find(|(id, _)| *id == source)
            .map_or(source.as_str(), |(_, name)| name.as_str());
        label_row(ui, t!("inspector-matte-inside"), |ui| {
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
            widgets::named_pick(&pick.response, t!("inspector-matte-inside"), named);
        });
        label_row(ui, t!("inspector-matte-keep-by"), |ui| {
            let modes = modes();
            let shown = modes
                .iter()
                .find(|(each, _)| *each == mode)
                .map_or(t!("inspector-matte-alpha"), |(_, name)| *name);
            let pick = egui::ComboBox::from_id_salt("track-matte-mode")
                .selected_text(shown)
                .show_ui(ui, |ui| {
                    for (each, name) in modes {
                        if ui.add(ui::Choice::new(each == mode, name).wide()).clicked() {
                            wanted = Some((source.clone(), each, invert));
                        }
                    }
                });
            widgets::named_pick(&pick.response, t!("inspector-matte-keep-by"), shown);
        });
        if switch_row(ui, t!("inspector-matte-invert"), invert, true).clicked() {
            wanted = Some((source.clone(), mode, !invert));
        }
    });
    if let Some((next, mode, invert)) = wanted {
        send(shell, move |shell| {
            shell.set_matte(Some(next), mode, invert)
        });
    }
}
