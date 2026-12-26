//! A video clip's AI remove section on the Basic page: click or paint what
//! to take out on the preview, and the clip is filled where it was, on
//! every frame, by a job.
//!
//! The picks are made with the same tools as Remove BG's Custom removal;
//! the shell sends them here while this section started them.

use cutlass_effects::DEFAULT_GROW;
use cutlass_i18n::t;
use egui::Ui;

use crate::shell::{PickFor, Shell, remove_model_question, remove_models_here};
use crate::ui;

use super::inspector::{InspectorState, ROW_GAP, body, note, row_label, section, send, slider};
use super::remove_bg::{paint_by_hand, pick_rows};

pub(super) fn ai_remove(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let removal = shell.removal();
    let ours = shell.pick_for() == PickFor::Removal;
    let picking = ours && shell.picking().is_some();
    let painting = ours && shell.painting().is_some();
    let on = removal.is_some() || picking || painting;
    let header = section(
        ui,
        state,
        "ai-remove",
        t!("inspector-erase"),
        Some((on, on || shell.pick_enabled())),
        removal
            .as_ref()
            .is_some_and(|removal| removal.grow != DEFAULT_GROW),
    );
    if header.toggled {
        if on {
            shell.stop_picking();
            shell.stop_painting();
            if picking {
                send(shell, Shell::clear_selection);
            }
            if removal.is_some() {
                send(shell, Shell::clear_removal);
            }
        } else {
            state.open.insert("ai-remove".to_owned());
            send(shell, Shell::start_removal_picking);
        }
    }
    if header.reset {
        send(shell, |shell| shell.set_removal_grow(DEFAULT_GROW));
    }
    if !header.open && !state.open.contains("ai-remove") {
        return;
    }
    let models = remove_models_here();
    body(ui, |ui| {
        if picking {
            note(ui, t!("inspector-erase-picking"));
        } else if !shell.vision_model_ready() {
            note(ui, t!("inspector-erase-no-model"));
        }
        if !models {
            download_row(shell, ui);
        }
        if let Some(removal) = &removal {
            let rows = shell.removal_picks_listed();
            pick_rows(shell, ui, &rows, Shell::remove_removal_pick);
            removed_state(shell, ui);
            if let Some(value) = slider(
                ui,
                state,
                "removal-grow",
                t!("inspector-erase-grow"),
                (removal.grow * 100.0).round(),
                0.0..=100.0,
                |v| format!("{v:.0}"),
            ) {
                send(shell, |shell| shell.set_removal_grow(value / 100.0));
            }
        }
        ui.horizontal(|ui| {
            row_label(ui, t!("inspector-erase-select"));
            if picking {
                if ui
                    .add(ui::Button::new(t!("inspector-erase-done")).text_size(12.0))
                    .clicked()
                {
                    if models {
                        send(shell, Shell::follow_picked);
                    } else {
                        shell.stop_picking();
                    }
                }
            } else if ui
                .add_enabled(
                    shell.pick_enabled() && !painting,
                    ui::Button::new(t!("inspector-erase-select-object")).text_size(12.0),
                )
                .on_disabled_hover_text(t!("inspector-erase-select-tip"))
                .clicked()
            {
                send(shell, Shell::start_removal_picking);
            }
            if ui
                .add_enabled(
                    removal.is_some(),
                    ui::Button::new(t!("inspector-erase-clear")).text_size(12.0),
                )
                .clicked()
            {
                send(shell, Shell::clear_removal);
            }
        });
        ui.add_space(ROW_GAP);
        paint_by_hand(shell, ui, state, models, PickFor::Removal);
    });
}

/// How far the filled video is, or why the clip draws as it was.
fn removed_state(shell: &mut Shell, ui: &mut Ui) {
    if let Some(done) = shell.remove_progress() {
        let left = shell.job().and_then(|job| job.left);
        let line = match left {
            Some(left) => t!(
                "inspector-erase-progress-left",
                percent = percent_done(done),
                time = super::spoken_duration(left)
            ),
            None => t!("inspector-erase-progress", percent = percent_done(done)),
        };
        note(ui, &line);
    } else if !shell.removed_made() {
        note(ui, t!("inspector-erase-waiting"));
        ui.horizontal(|ui| {
            row_label(ui, "");
            if ui
                .add(ui::Button::new(t!("inspector-erase-now")).text_size(12.0))
                .clicked()
            {
                send(shell, Shell::make_removed);
            }
        });
        ui.add_space(ROW_GAP);
    }
}

/// How far a job is, `done` from 0 to 1, as a whole number of percent.
fn percent_done(done: f32) -> i64 {
    (f64::from(done) * 100.0).round() as i64
}

/// What the missing models are and a button that downloads them, or how
/// far their download is.
fn download_row(shell: &mut Shell, ui: &mut Ui) {
    if let Some(done) = shell.remove_model_progress() {
        note(
            ui,
            &t!("inspector-erase-downloading", percent = percent_done(done)),
        );
        return;
    }
    note(ui, &remove_model_question());
    ui.horizontal(|ui| {
        row_label(ui, "");
        let free = shell.job().is_none();
        if ui
            .add_enabled(free, ui::Button::new(t!("common-download")).text_size(12.0))
            .on_disabled_hover_text(t!("inspector-erase-wait"))
            .clicked()
        {
            send(shell, Shell::download_remove_models);
        }
    });
    ui.add_space(ROW_GAP);
}
