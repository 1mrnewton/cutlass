//! The voice tools' sections, for a sound clip's Basic tab and a video
//! clip's Audio tab: Reduce noise, Enhance voice with its intensity, and
//! Isolate voice (Separate audio's voice, on a sound clip).
//!
//! The model is downloaded once, when the user agrees: until then a
//! section turned on shows what it needs and a Download button.

use egui::{Align, Layout, RichText, Ui, Vec2};

use crate::shell::Shell;
use crate::ui;

use super::inspector::{
    InspectorState, LATER, ROW_GAP, body, check_box, later_badge, note, row_label, section, send,
    slider,
};

/// The parts Separate audio can pull out of a clip; only the voice yet.
const STEMS: [(&str, bool); 7] = [
    ("Voice", true),
    ("Instruments", false),
    ("Drums", false),
    ("Guitar", false),
    ("Bass", false),
    ("Strings", false),
    ("Others", false),
];

/// The key in the inspector's open set that marks Keep remaining audio off.
const DROP_REST: &str = "voice drop rest";

/// The key the intensity waits under while its slider is held.
const HELD_INTENSITY: &str = "voice intensity held";

/// One of the rows a video clip's Audio tab lists, drawn here when it is a
/// voice tool's: true when it was.
pub(super) fn clean_voice_row(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    label: &str,
) -> bool {
    match label {
        "Enhance voice" => enhance_voice(shell, ui, state),
        "Reduce noise" => reduce_noise(shell, ui, state),
        "Isolate voice" => isolate_voice(shell, ui, state, false),
        _ => return false,
    }
    true
}

/// Reduce noise: on, the clip plays its sound with hum, hiss and the
/// room's noise taken out, once that is made.
pub(super) fn reduce_noise(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let on = shell.reduce_noise_on();
    let header = section(
        ui,
        state,
        "voice-noise",
        "Reduce noise",
        Some((on, true)),
        false,
    );
    if header.toggled && (on || shell.voice_model_ready()) {
        send(shell, move |shell| shell.set_reduce_noise(!on));
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        if !shell.voice_model_ready() {
            download_row(shell, ui);
            return;
        }
        progress_note(shell, ui);
        note(
            ui,
            "Takes out hum, hiss and background noise; the voice stays.",
        );
    });
}

/// Enhance voice: on, noise turned down by up to 30 dB at full intensity,
/// then the voice's rumble cut, its boxy low mids lowered, its presence
/// lifted and its level evened, each by the intensity.
pub(super) fn enhance_voice(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let intensity = shell.enhance_voice();
    let on = intensity.is_some();
    let header = section(
        ui,
        state,
        "voice-enhance",
        "Enhance voice",
        Some((on, true)),
        false,
    );
    if header.toggled && (on || shell.voice_model_ready()) {
        let next = if on {
            None
        } else {
            Some(cutlass_model::CleanVoice::DEFAULT_INTENSITY)
        };
        send(shell, move |shell| shell.set_enhance_voice(next));
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        if !shell.voice_model_ready() {
            download_row(shell, ui);
            return;
        }
        progress_note(shell, ui);
        if let Some(stored) = intensity {
            let moved = slider(
                ui,
                state,
                "voice-intensity",
                "Intensity",
                stored,
                0.0..=cutlass_model::CleanVoice::MAX_INTENSITY,
                |value| format!("{value:.0}"),
            );
            // Each value makes its own sound, so one is made once the
            // slider is let go, not for every step of the drag.
            if let Some(value) = moved {
                state.live.insert(HELD_INTENSITY.to_owned(), value.round());
            }
            if !ui.input(|input| input.pointer.any_down())
                && let Some(value) = state.live.remove(HELD_INTENSITY)
                && (value - stored).abs() >= 0.5
            {
                send(shell, move |shell| shell.set_enhance_voice(Some(value)));
            }
        }
        note(
            ui,
            "Makes speech clearer and fuller: noise turned down, rumble cut, presence \
             lifted and the level evened, more with more intensity.",
        );
    });
}

/// Isolate voice, or on a sound clip Separate audio: the voice, and with
/// Keep remaining audio everything else, onto clips of their own.
pub(super) fn isolate_voice(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    stems: bool,
) {
    let (key, label) = if stems {
        ("voice-separate", "Separate audio")
    } else {
        ("voice-isolate", "Isolate voice")
    };
    // It starts open, as the section it replaces did.
    let seen = format!("{key} seen");
    if !state.open.contains(&seen) {
        state.open.insert(seen);
        state.open.insert(key.to_owned());
    }
    let header = section(ui, state, key, label, None, false);
    if !header.open {
        return;
    }
    body(ui, |ui| {
        note(ui, "Pull the voice out onto its own clip.");
        if let Some(done) = shell.isolate_progress() {
            note(ui, &format!("Isolating {:.0}%", done * 100.0));
            return;
        }
        if stems {
            stem_grid(ui);
        }
        let ready = shell.voice_model_ready();
        let keep = !state.open.contains(DROP_REST);
        let free = ready && shell.job().is_none() && shell.isolate_enabled();
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let button =
                    ui::Button::new(if stems { "Separate" } else { "Isolate" }).text_size(12.0);
                if ui
                    .add_enabled(free, button)
                    .on_disabled_hover_text(
                        "Download the model, wait for the job that is running, or pick a \
                         clip at one speed.",
                    )
                    .clicked()
                {
                    send(shell, move |shell| shell.isolate_voice(keep));
                }
                ui.label(RichText::new("Keep remaining audio").size(12.0));
                if check_box(ui, keep, "Keep remaining audio").clicked() {
                    if keep {
                        state.open.insert(DROP_REST.to_owned());
                    } else {
                        state.open.remove(DROP_REST);
                    }
                }
            });
        });
        ui.add_space(ROW_GAP);
        if !ready {
            download_row(shell, ui);
        }
    });
}

/// The parts to separate, two to a row: the voice, and the rest marked
/// "Later".
fn stem_grid(ui: &mut Ui) {
    let gap = 8.0;
    let width = ((ui.available_width() - gap) / 2.0).max(40.0);
    for pair in STEMS.chunks(2) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (stem, ready) in pair {
                let button = ui::Button::new(*stem)
                    .text_size(12.0)
                    .min_size(Vec2::new(width, 30.0));
                if *ready {
                    ui.add(button.on(true));
                } else {
                    ui.add_enabled(false, button).on_disabled_hover_text(LATER);
                }
            }
        });
        ui.add_space(gap);
    }
    ui.horizontal(|ui| {
        ui.label(RichText::new("Instruments and the rest").size(12.0));
        later_badge(ui);
    });
    ui.add_space(ROW_GAP);
}

/// How far the cleaning is while it runs, or that the clip plays its file
/// until it is done.
fn progress_note(shell: &Shell, ui: &mut Ui) {
    if let Some(done) = shell.voice_progress() {
        note(ui, &format!("Processing {:.0}%", done * 100.0));
    } else if (shell.reduce_noise_on() || shell.enhance_voice().is_some()) && !shell.voice_made() {
        note(ui, "The clip plays as it was until its sound is cleaned.");
    }
}

/// What the voice tools need and a button that downloads it, or how far
/// its download is.
fn download_row(shell: &mut Shell, ui: &mut Ui) {
    if let Some(done) = shell.voice_model_progress() {
        note(ui, &format!("Downloading the model {:.0}%", done * 100.0));
        return;
    }
    note(ui, &shell.voice_model_question());
    ui.horizontal(|ui| {
        row_label(ui, "");
        let free = shell.job().is_none();
        if ui
            .add_enabled(free, ui::Button::new("Download").text_size(12.0))
            .on_disabled_hover_text("Wait for the job that is running.")
            .clicked()
        {
            send(shell, Shell::download_voice_model);
        }
    });
    ui.add_space(ROW_GAP);
}
