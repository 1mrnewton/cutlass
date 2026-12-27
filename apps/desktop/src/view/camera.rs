//! A camera's inspector: its Move, its Lens, its Focus (how soft it draws
//! what is off the depth it keeps sharp, and the iris that shapes it), and its own pose, Position
//! (across, up and depth) and Turn (tilt, pan and roll, and Orbit, which
//! turns it round a point ahead instead of its eye). The move plays on
//! top of the pose, so the rows show the camera as it is set, not where the
//! move has taken it. Each number row keys on its own; with the playhead
//! between two keys of one, a Graphs row eases them.

use egui::{ComboBox, Ui};

use cutlass_i18n::t;

use crate::shell::{CameraSettings, KeyedSetting, Shell};
use crate::{ui, widgets};

use super::inspector::{
    InspectorState, body, ease_rows, label_row, pair_row, section, send, setting_row, slider,
    switch_row,
};

/// Sections that start open.
pub(super) const SECTIONS: [&str; 5] = [
    "camera-move",
    "camera-lens",
    "camera-focus",
    "camera-position",
    "camera-turn",
];

/// The camera's keyed parts the Graphs row can ease, and their names on
/// its chips.
fn eased() -> [(KeyedSetting, &'static str); 8] {
    [
        (KeyedSetting::CameraPosition, t!("camera-position")),
        (KeyedSetting::Depth, t!("camera-depth")),
        (KeyedSetting::CameraTilt, t!("camera-tilt")),
        (KeyedSetting::CameraPan, t!("camera-pan")),
        (KeyedSetting::CameraRoll, t!("camera-roll")),
        (KeyedSetting::CameraLens, t!("camera-lens")),
        (KeyedSetting::CameraFocus, t!("camera-focus-depth")),
        (KeyedSetting::CameraBlur, t!("camera-blur")),
    ]
}

/// The lens slider's ends, in mm on a 36 mm frame: a wide 12 to a long 200.
const LENS_RANGE: std::ops::RangeInclusive<f64> = 12.0..=200.0;

/// How far the depth slider reaches either way, in half canvas widths:
/// past the canvas plane, which the default camera stands 2.78 from.
const DEPTH_REACH: f64 = 4.0;

pub(super) fn camera_panel(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(camera) = shell.camera() else {
        return;
    };
    move_section(shell, ui, state, &camera);
    lens_section(shell, ui, state, &camera);
    focus_section(shell, ui, state, &camera);
    position_section(shell, ui, state, &camera);
    turn_section(shell, ui, state, &camera);
    // Easing between the camera's own keys, under its rows.
    body(ui, |ui| ease_rows(shell, ui, state, &eased()));
}

fn move_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    camera: &CameraSettings,
) {
    let header = section(ui, state, "camera-move", t!("camera-move"), None, true);
    if header.reset {
        send(shell, |shell| shell.set_camera_move(None));
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        let current = cutlass_model::camera_preset(&camera.preset);
        let mut picked: Option<Option<&'static str>> = None;
        label_row(ui, t!("camera-move"), |ui| {
            let pick = ComboBox::from_id_salt("camera-move")
                .selected_text(current.map_or(t!("camera-move-none"), |preset| preset.name))
                .show_ui(ui, |ui| {
                    if ui
                        .add(ui::Choice::new(current.is_none(), t!("camera-move-none")).wide())
                        .clicked()
                    {
                        picked = Some(None);
                    }
                    for preset in cutlass_model::CAMERA_PRESETS {
                        let on = current.is_some_and(|current| current.id == preset.id);
                        if ui.add(ui::Choice::new(on, preset.name).wide()).clicked() {
                            picked = Some(Some(preset.id));
                        }
                    }
                });
            widgets::named_pick(
                &pick.response,
                t!("camera-move"),
                current.map_or(t!("camera-move-none"), |preset| preset.name),
            );
        });
        if let Some(preset) = picked.filter(|preset| *preset != current.map(|now| now.id)) {
            send(shell, |shell| shell.set_camera_move(preset));
        }
    });
}

fn lens_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    camera: &CameraSettings,
) {
    let header = section(ui, state, "camera-lens", t!("camera-lens"), None, true);
    if header.reset {
        send(shell, |shell| {
            shell.set_camera_lens(cutlass_model::CAMERA_LENS_MM)
        });
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        let lens = camera.pose.lens;
        let moved = setting_row(shell, ui, KeyedSetting::CameraLens, true, |ui| {
            slider(
                ui,
                state,
                "camera-lens",
                t!("camera-lens"),
                lens,
                LENS_RANGE,
                |mm| format!("{mm:.0} mm"),
            )
        });
        if let Some(mm) = moved {
            send(shell, |shell| shell.set_camera_lens(mm));
        }
    });
}

fn focus_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    camera: &CameraSettings,
) {
    let header = section(ui, state, "camera-focus", t!("camera-focus"), None, true);
    if header.reset {
        send(shell, Shell::reset_camera_focus);
    }
    if !header.open {
        return;
    }
    let canvas = shell.draft().map_or((0, 0), |draft| {
        (draft.canvas_config.width, draft.canvas_config.height)
    });
    let half_width = cutlass_editor::canvas_pixels((1.0, 0.0), canvas).0;
    body(ui, |ui| {
        // Blur first: at 0 everything is sharp, wherever the focus is.
        let blur = (camera.focus.blur * 100.0).round();
        let moved = setting_row(shell, ui, KeyedSetting::CameraBlur, true, |ui| {
            slider(
                ui,
                state,
                "camera-blur",
                t!("camera-blur"),
                blur,
                0.0..=100.0,
                |share| format!("{share:.0}%"),
            )
        });
        if let Some(share) = moved {
            send(shell, |shell| shell.set_camera_blur(share / 100.0));
        }
        // The depth kept sharp, in pixels toward the viewer as a clip's
        // depth shows.
        let depth = (camera.focus.depth * half_width).round();
        let reach = DEPTH_REACH * half_width;
        let moved = setting_row(shell, ui, KeyedSetting::CameraFocus, true, |ui| {
            slider(
                ui,
                state,
                "camera-focus",
                t!("camera-focus-depth"),
                depth,
                -reach..=reach,
                |px| format!("{px:.0}"),
            )
        });
        if let Some(px) = moved.filter(|_| half_width > 0.0) {
            send(shell, |shell| shell.set_camera_focus(px / half_width));
        }
        // The iris: what shape the soft parts take.
        let mut picked: Option<u8> = None;
        label_row(ui, t!("camera-iris"), |ui| {
            let pick = ComboBox::from_id_salt("camera-iris")
                .selected_text(iris_name(camera.blades))
                .show_ui(ui, |ui| {
                    for blades in IRIS_CHOICES {
                        let on = camera.blades == blades;
                        if ui
                            .add(ui::Choice::new(on, iris_name(blades)).wide())
                            .clicked()
                        {
                            picked = Some(blades);
                        }
                    }
                });
            widgets::named_pick(&pick.response, t!("camera-iris"), &iris_name(camera.blades));
        });
        if let Some(blades) = picked.filter(|blades| *blades != camera.blades) {
            send(shell, |shell| shell.set_camera_blades(blades));
        }
    });
}

/// The irises on offer: round, then 3 to 9 blades.
const IRIS_CHOICES: [u8; 8] = [0, 3, 4, 5, 6, 7, 8, 9];

/// An iris's name in its menu.
fn iris_name(blades: u8) -> String {
    if blades == 0 {
        t!("camera-iris-round").to_owned()
    } else {
        t!("camera-iris-blades", blades = i64::from(blades))
    }
}

fn position_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    camera: &CameraSettings,
) {
    let header = section(
        ui,
        state,
        "camera-position",
        t!("camera-position"),
        None,
        true,
    );
    if header.reset {
        send(shell, Shell::reset_camera_position);
    }
    if !header.open {
        return;
    }
    let canvas = shell.draft().map_or((0, 0), |draft| {
        (draft.canvas_config.width, draft.canvas_config.height)
    });
    // Canvas pixels from the default camera, Y down, as clips show theirs;
    // depth in pixels too, positive standing back.
    let half_width = cutlass_editor::canvas_pixels((1.0, 0.0), canvas).0;
    body(ui, |ui| {
        let pose = &camera.pose;
        let (x, y) = cutlass_editor::canvas_pixels((pose.x, pose.y), canvas);
        let (new_x, new_y) = setting_row(shell, ui, KeyedSetting::CameraPosition, true, |ui| {
            pair_row(ui, state, t!("camera-position"), ("X", x), ("Y", y))
        });
        if new_x.is_some() || new_y.is_some() {
            let (stored_x, stored_y) =
                cutlass_editor::stored_position((new_x.unwrap_or(x), new_y.unwrap_or(y)), canvas);
            let stored_x = if new_x.is_some() { stored_x } else { pose.x };
            let stored_y = if new_y.is_some() { stored_y } else { pose.y };
            send(shell, |shell| shell.set_camera_place(stored_x, stored_y));
        }
        let depth = (pose.z * half_width).round();
        let reach = DEPTH_REACH * half_width;
        let moved = setting_row(shell, ui, KeyedSetting::Depth, true, |ui| {
            slider(
                ui,
                state,
                "camera-depth",
                t!("camera-depth"),
                depth,
                -reach..=reach,
                |px| format!("{px:.0}"),
            )
        });
        if let Some(px) = moved.filter(|_| half_width > 0.0) {
            send(shell, |shell| shell.set_camera_depth(px / half_width));
        }
    });
}

fn turn_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    camera: &CameraSettings,
) {
    let header = section(ui, state, "camera-turn", t!("camera-turn"), None, true);
    if header.reset {
        send(shell, Shell::reset_camera_turn);
    }
    if !header.open {
        return;
    }
    let degrees = |value: f64| format!("{value:.0}°");
    body(ui, |ui| {
        let pose = &camera.pose;
        let rows = [
            (
                KeyedSetting::CameraTilt,
                "camera-tilt",
                t!("camera-tilt"),
                pose.tilt,
                90.0,
            ),
            (
                KeyedSetting::CameraPan,
                "camera-pan",
                t!("camera-pan"),
                pose.pan,
                180.0,
            ),
            (
                KeyedSetting::CameraRoll,
                "camera-roll",
                t!("camera-roll"),
                pose.roll,
                180.0,
            ),
        ];
        for (setting, key, label, value, reach) in rows {
            let moved = setting_row(shell, ui, setting, true, |ui| {
                slider(ui, state, key, label, value, -reach..=reach, degrees)
            });
            if let Some(value) = moved {
                send(shell, |shell| match setting {
                    KeyedSetting::CameraTilt => shell.set_camera_tilt(value),
                    KeyedSetting::CameraPan => shell.set_camera_pan(value),
                    _ => shell.set_camera_roll(value),
                });
            }
        }
        // A camera turns about its eye, so a pan slides the scene across;
        // orbiting, it turns round a point ahead of it, at first where the
        // canvas plane is, which stays in the middle of the picture.
        let orbiting = camera.orbit > 0.0;
        if switch_row(ui, t!("camera-orbit"), orbiting, true).clicked() {
            send(shell, |shell| {
                shell.set_camera_orbit(if orbiting {
                    0.0
                } else {
                    cutlass_model::CAMERA_REACH + pose.z
                })
            });
        }
        if orbiting {
            let canvas = shell.draft().map_or((0, 0), |draft| {
                (draft.canvas_config.width, draft.canvas_config.height)
            });
            let half_width = cutlass_editor::canvas_pixels((1.0, 0.0), canvas).0;
            let reach = 2.0 * (DEPTH_REACH + cutlass_model::CAMERA_REACH) * half_width;
            let moved = slider(
                ui,
                state,
                "camera-orbit",
                t!("camera-orbit-distance"),
                (camera.orbit * half_width).round(),
                0.0..=reach,
                |px| format!("{px:.0}"),
            );
            if let Some(px) = moved.filter(|_| half_width > 0.0) {
                send(shell, |shell| shell.set_camera_orbit(px / half_width));
            }
        }
    });
}
