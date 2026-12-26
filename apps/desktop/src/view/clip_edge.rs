//! Corners and Border under Position & Size: a video, photo or compound
//! clip as a card. Each row keys on its own.

use cutlass_i18n::t;
use cutlass_model::ClipEdgeKey as Key;
use egui::Ui;

use crate::shell::{KeyedSetting, Shell};

use super::inspector::{InspectorState, color_row, send, setting_row, slider};

/// The widest border the slider reaches; the assistant and a script can
/// ask for a wider one.
const BORDER: f64 = 100.0;

/// The rows, or nothing for a clip that takes no corners. The colour shows
/// once there is a border to colour.
pub(super) fn edge_rows(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(edge) = shell.card_edge() else {
        return;
    };
    let most = shell.draft().map_or(1.0, |draft| {
        let canvas = &draft.canvas_config;
        (f64::from(canvas.width.min(canvas.height)) / 2.0)
            .floor()
            .max(1.0)
    });
    let pixels = |value: f64| format!("{value:.0}");
    let corners = setting_row(
        shell,
        ui,
        KeyedSetting::ClipEdge(Key::Corners),
        true,
        |ui| {
            slider(
                ui,
                state,
                "clip-corners",
                t!("inspector-edge-corners"),
                edge.corners.round(),
                0.0..=most,
                pixels,
            )
        },
    );
    if corners.is_some() {
        send(shell, |shell| shell.set_clip_edge(corners, None, None));
    }
    let border = setting_row(
        shell,
        ui,
        KeyedSetting::ClipEdge(Key::BorderWidth),
        true,
        |ui| {
            slider(
                ui,
                state,
                "clip-border",
                t!("inspector-edge-border"),
                edge.border_width.round(),
                0.0..=BORDER,
                pixels,
            )
        },
    );
    if border.is_some() {
        send(shell, |shell| shell.set_clip_edge(None, border, None));
    }
    let keyed = shell.setting_keyed(KeyedSetting::ClipEdge(Key::BorderWidth));
    if edge.border_width <= 0.0 && !keyed {
        return;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let [r, g, b] = edge
        .border_color
        .map(|channel| (channel * 255.0).round().clamp(0.0, 255.0) as u8);
    let stored = format!("#{r:02X}{g:02X}{b:02X}");
    let picked = setting_row(
        shell,
        ui,
        KeyedSetting::ClipEdge(Key::BorderColor),
        true,
        |ui| {
            color_row(
                ui,
                state,
                "clip-border-color",
                t!("inspector-edge-border-color"),
                &stored,
            )
        },
    );
    if let Some(color) = picked {
        send(shell, |shell| shell.set_clip_edge(None, None, Some(&color)));
    }
}
