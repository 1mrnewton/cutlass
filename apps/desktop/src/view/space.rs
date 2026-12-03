//! A picture, title, sticker or shape's own 3D section: a switch that draws
//! it in 3D (seen by the camera above it, or by the default one standing
//! where the canvas is seen as it is), its Depth toward the viewer, and how
//! far it Tilts back and Turns, the Pivot depth it turns about, and
//! whether to Hide its back when the camera sees it from behind. Each
//! of the first three keys on its own; with the playhead between two keys
//! of one, a Graphs row eases them.

use egui::Ui;

use crate::shell::{KeyedSetting, Shell};

use super::inspector::{
    InspectorState, body, ease_rows, section, send, setting_row, slider, switch_row,
};

/// The parts of a clip's 3D pose the Graphs row can ease, and their names
/// on its chips.
const EASED: [(KeyedSetting, &str); 3] = [
    (KeyedSetting::Depth, "Depth"),
    (KeyedSetting::CameraTilt, "Tilt"),
    (KeyedSetting::CameraPan, "Turn"),
];

/// How far the depth slider reaches either way, in half canvas widths.
const DEPTH_REACH: f64 = 4.0;

pub(super) fn space_section(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(space) = shell.clip_space() else {
        return;
    };
    let header = section(ui, state, "space", "3D", Some((space.on, true)), true);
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
                    "Depth",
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
                    "Tilt",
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
                    "Turn",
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
                "Pivot depth",
                pivot,
                -reach..=reach,
                |px| format!("{px:.0}"),
            );
            if let Some(px) = moved.filter(|_| half_width > 0.0) {
                send(shell, |shell| shell.set_clip_pivot_depth(px / half_width));
            }
            // Seen from behind: hidden, or its back mirrored.
            if switch_row(ui, "Hide back", space.hide_back, true).clicked() {
                send(shell, |shell| shell.set_clip_hide_back(!space.hide_back));
            }
            ease_rows(shell, ui, state, &EASED);
        });
    });
}
