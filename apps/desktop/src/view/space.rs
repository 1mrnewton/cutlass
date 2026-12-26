//! A picture, title, sticker or shape's own 3D section: a switch that draws
//! it in 3D (seen by the camera above it, or by the default one standing
//! where the canvas is seen as it is), its Depth toward the viewer, and how
//! far it Tilts back and Turns, the Pivot depth it turns about, and
//! whether to Hide its back when the camera sees it from behind; then its
//! body: a Thickness with an Edge colour for its sides, a Bend that curls
//! it across its width, and a Wave across the canvas (its height, Length
//! and Start) that a row of cards shares as one ribbon. Depth, Tilt,
//! Turn, Bend, Wave and Start each key on their own; with the playhead
//! between two keys of one, a Graphs row eases them.
//!
//! A 3D model is always in 3D and has a body of its own: no switch, no
//! back to hide, no thickness, bend or wave.

use egui::Ui;

use cutlass_i18n::t;

use crate::shell::{ClipSpace, KeyedSetting, Shell};

use super::inspector::{
    InspectorState, body, color_row, ease_rows, section, send, setting_row, slider, switch_row,
};

/// The parts of a clip's 3D pose the Graphs row can ease, and their names
/// on its chips.
fn eased() -> [(KeyedSetting, &'static str); 6] {
    [
        (KeyedSetting::Depth, t!("space-depth")),
        (KeyedSetting::CameraTilt, t!("space-tilt")),
        (KeyedSetting::CameraPan, t!("space-turn")),
        (KeyedSetting::Bend, t!("space-bend")),
        (KeyedSetting::Wave, t!("space-wave")),
        (KeyedSetting::WavePhase, t!("space-wave-start")),
    ]
}

/// How many of [`eased`], from the first, are the pose: all that a 3D
/// model has.
const POSE_PARTS: usize = 3;

/// How far the depth slider reaches either way, in half canvas widths.
const DEPTH_REACH: f64 = 4.0;
/// The lens a clip's own camera starts with, in mm: a strong curl.
const OWN_LENS_START: f64 = 24.0;
/// How deep the thickness slider goes, in half canvas widths.
const THICKNESS_REACH: f64 = 0.25;
/// How long the wave length slider goes, in half canvas widths.
const WAVE_LENGTH_REACH: f64 = 4.0;
/// The sides' colour when none is set.
const EDGE_GREY: &str = "#808080";

pub(super) fn space_section(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(space) = shell.clip_space() else {
        return;
    };
    let model = shell.model_look().is_some();
    let switch = (!model).then_some((space.on, true));
    let header = section(ui, state, "space", t!("space-3d"), switch, true);
    if header.toggled {
        send(shell, |shell| shell.set_clip_in_3d(!space.on));
    }
    if header.reset {
        send(shell, Shell::reset_clip_space);
    }
    if !header.open {
        return;
    }
    let canvas = shell.draft().map_or((0, 0), |draft| {
        (draft.canvas_config.width, draft.canvas_config.height)
    });
    // Depth in canvas pixels toward the viewer, as Position counts.
    let half_width = cutlass_editor::canvas_pixels((1.0, 0.0), canvas).0;
    let degrees = |value: f64| format!("{value:.0}°");
    // Off, the numbers are kept, dimmed, for when it is on again.
    body(ui, |ui| {
        ui.add_enabled_ui(space.on, |ui| {
            let depth = (space.z * half_width).round();
            let reach = DEPTH_REACH * half_width;
            let moved = setting_row(shell, ui, KeyedSetting::Depth, true, |ui| {
                slider(
                    ui,
                    state,
                    "clip-depth",
                    t!("space-depth"),
                    depth,
                    -reach..=reach,
                    |px| format!("{px:.0}"),
                )
            });
            if let Some(px) = moved.filter(|_| half_width > 0.0) {
                send(shell, |shell| shell.set_clip_depth(px / half_width));
            }
            let moved = setting_row(shell, ui, KeyedSetting::CameraTilt, true, |ui| {
                slider(
                    ui,
                    state,
                    "clip-tilt",
                    t!("space-tilt"),
                    space.tilt,
                    -180.0..=180.0,
                    degrees,
                )
            });
            if let Some(value) = moved {
                send(shell, |shell| shell.set_clip_tilt(value));
            }
            let moved = setting_row(shell, ui, KeyedSetting::CameraPan, true, |ui| {
                slider(
                    ui,
                    state,
                    "clip-turn",
                    t!("space-turn"),
                    space.turn,
                    -180.0..=180.0,
                    degrees,
                )
            });
            if let Some(value) = moved {
                send(shell, |shell| shell.set_clip_turn(value));
            }
            // Where it turns about, toward the viewer from the card: behind
            // it, a turn swings the card round that point. Not keyed.
            let pivot = (space.pivot_depth * half_width).round();
            let moved = slider(
                ui,
                state,
                "clip-pivot-depth",
                t!("space-pivot-depth"),
                pivot,
                -reach..=reach,
                |px| format!("{px:.0}"),
            );
            if let Some(px) = moved.filter(|_| half_width > 0.0) {
                send(shell, |shell| shell.set_clip_pivot_depth(px / half_width));
            }
            // Seen from behind: hidden, or its back mirrored.
            if !model && switch_row(ui, t!("space-hide-back"), space.hide_back, true).clicked() {
                send(shell, |shell| shell.set_clip_hide_back(!space.hide_back));
            }
            // Seen by itself, it curls the same wherever it is put.
            let own = space.own_lens > 0.0;
            if switch_row(ui, t!("space-own-camera"), own, true).clicked() {
                let lens = if own { 0.0 } else { OWN_LENS_START };
                send(shell, |shell| shell.set_clip_own_lens(lens));
            }
            if own
                && let Some(lens) = slider(
                    ui,
                    state,
                    "clip-own-lens",
                    t!("space-lens"),
                    space.own_lens.round(),
                    cutlass_model::OWN_LENS.0..=cutlass_model::OWN_LENS.1,
                    |mm| format!("{mm:.0} mm"),
                )
            {
                send(shell, |shell| shell.set_clip_own_lens(lens));
            }
            if model {
                ease_rows(shell, ui, state, &eased()[..POSE_PARTS]);
            } else {
                body_rows(shell, ui, state, &space, half_width);
                ease_rows(shell, ui, state, &eased());
            }
        });
    });
}

/// The card's body: its thickness and sides' colour, its bend, and the
/// canvas wave it rides.
fn body_rows(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    space: &ClipSpace,
    half_width: f64,
) {
    let pixels = |px: f64| format!("{px:.0}");
    let degrees = |value: f64| format!("{value:.0}°");
    let moved = slider(
        ui,
        state,
        "clip-thickness",
        t!("space-thickness"),
        (space.thickness * half_width).round(),
        0.0..=THICKNESS_REACH * half_width,
        pixels,
    );
    let edge = space.edge.map_or_else(
        || EDGE_GREY.to_owned(),
        |[r, g, b]| format!("#{r:02x}{g:02x}{b:02x}"),
    );
    if let Some(px) = moved.filter(|_| half_width > 0.0) {
        send(shell, |shell| {
            shell.set_clip_thickness(px / half_width, &edge)
        });
    }
    if space.thickness > 0.0
        && let Some(next) = color_row(ui, state, "clip-edge", t!("space-edge"), &edge)
    {
        send(shell, |shell| {
            shell.set_clip_thickness(space.thickness, &next)
        });
    }
    let moved = setting_row(shell, ui, KeyedSetting::Bend, true, |ui| {
        slider(
            ui,
            state,
            "clip-bend",
            t!("space-bend"),
            space.bend,
            -360.0..=360.0,
            degrees,
        )
    });
    if let Some(value) = moved {
        send(shell, |shell| shell.set_clip_bend(value));
    }
    let moved = setting_row(shell, ui, KeyedSetting::Wave, true, |ui| {
        slider(
            ui,
            state,
            "clip-wave",
            t!("space-wave"),
            (space.wave * half_width).round(),
            -half_width..=half_width,
            pixels,
        )
    });
    if let Some(px) = moved.filter(|_| half_width > 0.0) {
        send(shell, |shell| shell.set_clip_wave(px / half_width));
    }
    // The wave's length and start only show with a wave to set.
    if space.wave == 0.0 {
        return;
    }
    let length = if space.wave_length > 0.0 {
        space.wave_length
    } else {
        1.0
    };
    let moved = slider(
        ui,
        state,
        "clip-wave-length",
        t!("space-wave-length"),
        (length * half_width).round(),
        (0.1 * half_width).max(1.0)..=WAVE_LENGTH_REACH * half_width,
        pixels,
    );
    if let Some(px) = moved.filter(|_| half_width > 0.0) {
        send(shell, |shell| shell.set_clip_wave_length(px / half_width));
    }
    let moved = setting_row(shell, ui, KeyedSetting::WavePhase, true, |ui| {
        slider(
            ui,
            state,
            "clip-wave-start",
            t!("space-wave-start"),
            space.wave_phase,
            -360.0..=360.0,
            degrees,
        )
    });
    if let Some(value) = moved {
        send(shell, |shell| shell.set_clip_wave_phase(value));
    }
}
