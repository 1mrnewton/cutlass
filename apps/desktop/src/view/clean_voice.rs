//! The voice tools' sections, for a sound clip's Basic tab and a video
//! clip's Audio tab: Reduce noise, Enhance voice with its intensity, and
//! Isolate voice (Separate audio's voice, on a sound clip).
//!
//! The model is downloaded once, when the user agrees: until then a
//! section turned on shows what it needs and a Download button.

use egui::{Align, Layout, RichText, Ui, Vec2};

use cutlass_i18n::t;

use crate::shell::Shell;
use crate::ui;

use super::inspector::{
    InspectorState, ROW_GAP, body, check_box, later, later_badge, note, row_label, section, send,
    slider,
};

/// The parts Separate audio can pull out of a clip; only the voice yet.
fn stems() -> [(&'static str, bool); 7] {
    [
        (t!("inspector-voice-stem-voice"), true),
        (t!("inspector-voice-stem-instruments"), false),
        (t!("inspector-voice-stem-drums"), false),
        (t!("inspector-voice-stem-guitar"), false),
        (t!("inspector-voice-stem-bass"), false),
        (t!("inspector-voice-stem-strings"), false),
        (t!("inspector-voice-stem-others"), false),
    ]
}

/// The key in the inspector's open set that marks Keep remaining audio off.
// i18n: not shown: a key in the inspector's state.
const DROP_REST: &str = "voice drop rest";

/// The key the intensity waits under while its slider is held.
// i18n: not shown: a key in the inspector's state.
const HELD_INTENSITY: &str = "voice intensity held";

/// How far a job is, `done` from 0 to 1, as a whole number of percent.
fn percent_done(done: f32) -> i64 {
    (f64::from(done) * 100.0).round() as i64
}

/// Reduce noise: on, the clip plays its sound with hum, hiss and the
/// room's noise taken out, once that is made.
pub(super) fn reduce_noise(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let on = shell.reduce_noise_on();
    let header = section(
        ui,
        state,
        "voice-noise",
        t!("inspector-voice-reduce-noise"),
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
        note(ui, t!("inspector-voice-reduce-noise-note"));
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
        t!("inspector-voice-enhance"),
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
                t!("inspector-intensity"),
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
        note(ui, t!("inspector-voice-enhance-note"));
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
        ("voice-separate", t!("inspector-voice-separate"))
    } else {
        ("voice-isolate", t!("inspector-voice-isolate"))
    };
    // It starts open, as the section it replaces did.
    // i18n: not shown: a key in the inspector's state.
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
        note(ui, t!("inspector-voice-isolate-note"));
        if let Some(done) = shell.isolate_progress() {
            note(
                ui,
                &t!("inspector-voice-isolating", percent = percent_done(done)),
            );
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
                let button = ui::Button::new(if stems {
                    t!("inspector-voice-separate-start")
                } else {
                    t!("inspector-voice-isolate-start")
                })
                .text_size(12.0);
                if ui
                    .add_enabled(free, button)
                    .on_disabled_hover_text(t!("inspector-voice-isolate-unready"))
                    .clicked()
                {
                    send(shell, move |shell| shell.isolate_voice(keep));
                }
                ui.label(RichText::new(t!("inspector-voice-keep-rest")).size(12.0));
                if check_box(ui, keep, t!("inspector-voice-keep-rest")).clicked() {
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
    for pair in stems().chunks(2) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (stem, ready) in pair {
                let button = ui::Button::new(*stem)
                    .text_size(12.0)
                    .min_size(Vec2::new(width, 30.0));
                if *ready {
                    ui.add(button.on(true));
                } else {
                    ui.add_enabled(false, button)
                        .on_disabled_hover_text(later());
                }
            }
        });
        ui.add_space(gap);
    }
    ui.horizontal(|ui| {
        ui.label(RichText::new(t!("inspector-voice-stems-later")).size(12.0));
        later_badge(ui);
    });
    ui.add_space(ROW_GAP);
}

/// How far the cleaning is while it runs, or that the clip plays its file
/// until it is done.
fn progress_note(shell: &Shell, ui: &mut Ui) {
    if let Some(done) = shell.voice_progress() {
        note(
            ui,
            &t!("inspector-processing", percent = percent_done(done)),
        );
    } else if (shell.reduce_noise_on() || shell.enhance_voice().is_some()) && !shell.voice_made() {
        note(ui, t!("inspector-voice-pending"));
    }
}

/// What the voice tools need and a button that downloads it, or how far
/// its download is.
fn download_row(shell: &mut Shell, ui: &mut Ui) {
    if let Some(done) = shell.voice_model_progress() {
        note(
            ui,
            &t!(
                "inspector-voice-model-downloading",
                percent = percent_done(done)
            ),
        );
        return;
    }
    note(ui, &shell.clean_voice_model_question());
    ui.horizontal(|ui| {
        row_label(ui, "");
        let free = shell.job().is_none();
        if ui
            .add_enabled(free, ui::Button::new(t!("common-download")).text_size(12.0))
            .on_disabled_hover_text(t!("inspector-voice-wait"))
            .clicked()
        {
            send(shell, Shell::download_clean_voice_model);
        }
    });
    ui.add_space(ROW_GAP);
}
