//! Tracking, on the item that follows and on the clip itself.
//!
//! Motion tracking is a text, caption, sticker, shape or overlay video's
//! Tracking tab: None or Motion tracking, then a box on the preview that
//! starts where the item sits and is dragged onto the subject, Scale and
//! Distance (whether the item grows with the subject, and its gap to it),
//! and Start tracking, which follows the box through the video below as a
//! job. Once it follows, the tab says what it follows, Scale and Distance
//! key it again along the same path, a frame can be fixed by drawing the
//! box again, and Stop following takes the motion off in one undo step.
//!
//! Camera tracking is a video clip's Basic section: Face, Body and Hand
//! find one at the playhead with a detector and box it, Custom takes a
//! click or a box; the clip's own picture then moves so the subject holds
//! still, with Fit to canvas, Lock object size and Blur canvas.
//!
//! The Mask page's Track mask has the clip's own mask follow.

use egui::{RichText, Ui};

use cutlass_eval::TrackSpan;
use cutlass_model::{FollowWith, LockWith};
use cutlass_vision::Part;

use crate::shell::Shell;
use crate::{ui, widgets};

use super::inspector::{
    InspectorState, ROW_GAP, body, label_row, later_badge, note, section, send, switch_row,
};

/// The ways to track, by the reference's names.
const DIRECTIONS: [(TrackSpan, &str); 3] = [
    (TrackSpan::Both, "Both"),
    (TrackSpan::After, "Forward"),
    (TrackSpan::Before, "Backward"),
];

/// What the detectors find, by the tiles' names.
const PARTS: [(Part, &str); 3] = [
    (Part::Face, "Face"),
    (Part::Body, "Body"),
    (Part::Hand, "Hand"),
];

/// Where the selected item stands.
#[derive(Clone, Debug, PartialEq)]
enum Stage {
    /// It follows nothing.
    Free,
    /// A track for it is being set up; the box is drawn or not.
    Drawing { boxed: bool, fixing: bool },
    /// It follows the video clip named.
    Following(String),
}

fn stage(shell: &Shell) -> Stage {
    let Some(id) = shell.selected().cloned() else {
        return Stage::Free;
    };
    if let Some(tracking) = shell.tracking()
        && tracking.camera.is_none()
        && (tracking.followers.contains(&id) || tracking.masks.contains(&id))
    {
        return Stage::Drawing {
            boxed: tracking.canvas_box.is_some(),
            fixing: tracking.fixing.is_some(),
        };
    }
    match shell.following() {
        Some(following) => Stage::Following(following.target_name),
        None => Stage::Free,
    }
}

/// The Tracking tab of a text, caption, sticker, shape or overlay video.
pub(super) fn follow_tab(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let stage = stage(shell);
    let live = !matches!(stage, Stage::Free);
    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::Vec2::splat(6.0);
        if super::inspector::none_tile(ui, !live).clicked() && live {
            leave(shell, &stage);
        }
        if super::audio::name_tile(ui, "Motion tracking", live)
            .on_hover_text("Follow what is under the box on the preview")
            .clicked()
            && !live
        {
            send(shell, Shell::start_following);
        }
    });
    ui.add_space(ROW_GAP);
    match stage {
        Stage::Free => {
            let reason = shell.follow_target().err();
            note(
                ui,
                &reason.map_or_else(
                    || {
                        "Pick Motion tracking, then drag the box onto what the item follows."
                            .to_owned()
                    },
                    |error| format!("To track, {error}."),
                ),
            );
        }
        Stage::Drawing { boxed, fixing } => {
            follow_switches(shell, ui);
            drawing(shell, ui, state, boxed, fixing, "item");
        }
        Stage::Following(name) => {
            follow_switches(shell, ui);
            following(shell, ui, &name, "Stop following");
        }
    }
}

/// Scale and Distance: whether the item grows with what it follows, and
/// its gap to it. On an item that follows, a change keys it again.
fn follow_switches(shell: &mut Shell, ui: &mut Ui) {
    let with = shell.follow_with();
    let mut changed = None;
    if switch_row(ui, "Scale", with.scale, true)
        .on_hover_text("The item grows and shrinks with what it follows")
        .clicked()
    {
        changed = Some(FollowWith {
            scale: !with.scale,
            ..with
        });
    }
    if switch_row(ui, "Distance", with.distance, true)
        .on_hover_text("The item's gap to what it follows grows and shrinks with it")
        .clicked()
    {
        changed = Some(FollowWith {
            distance: !with.distance,
            ..with
        });
    }
    if let Some(with) = changed {
        send(shell, move |shell| shell.set_follow_with(with));
    }
}

/// A video clip's Camera tracking section on its Basic page.
pub(super) fn camera_tracking(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let locked = shell.camera_lock().is_some();
    let setting_up = shell.camera_setting_up();
    let progress = shell.camera_progress();
    let on = locked || setting_up || progress.is_some();
    let header = section(
        ui,
        state,
        "camera tracking",
        "Camera tracking",
        Some((on, shell.track_enabled() || on)),
        false,
    );
    if header.toggled {
        if on {
            send(shell, Shell::stop_camera_tracking);
        } else {
            send(shell, Shell::start_camera_tracking);
            state.open.insert("camera tracking".to_owned());
        }
        return;
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        if let Some(done) = progress {
            note(ui, &format!("Tracking {:.0}%", done * 100.0));
        }
        let found = shell
            .tracking()
            .filter(|t| t.camera.is_some())
            .and_then(|t| t.found);
        let custom = setting_up && found.is_none();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(6.0);
            for (part, name) in PARTS {
                let ready = shell.detector_ready(part);
                let tile = ui
                    .add_enabled_ui(ready, |ui| {
                        super::audio::name_tile(ui, name, found == Some(part))
                    })
                    .inner
                    .on_hover_text(format!("Find the {} at the playhead", name.to_lowercase()))
                    .on_disabled_hover_text(format!(
                        "The {} detector is not on this machine",
                        name.to_lowercase()
                    ));
                if tile.clicked() {
                    send(shell, move |shell| {
                        if !shell.camera_setting_up() {
                            shell.start_camera_tracking()?;
                        }
                        shell.find_track_part(part)
                    });
                }
            }
            if super::audio::name_tile(ui, "Custom", custom)
                .on_hover_text("Click the subject or draw a box around it")
                .clicked()
                && !setting_up
            {
                send(shell, Shell::start_camera_tracking);
            }
        });
        ui.add_space(ROW_GAP);
        let with = shell.camera_choices();
        let mut changed = None;
        for (label, tip, value, flipped) in [
            (
                "Fit to canvas",
                "Zoom in just enough that the picture's edges never show",
                with.fit,
                LockWith {
                    fit: !with.fit,
                    ..with
                },
            ),
            (
                "Lock object size",
                "Scale the picture so the subject keeps its size",
                with.keep_size,
                LockWith {
                    keep_size: !with.keep_size,
                    ..with
                },
            ),
            (
                "Blur canvas",
                "Fill what the moving picture uncovers with a blurred copy of it",
                with.blur,
                LockWith {
                    blur: !with.blur,
                    ..with
                },
            ),
        ] {
            if switch_row(ui, label, value, setting_up || locked)
                .on_hover_text(tip)
                .clicked()
            {
                changed = Some(flipped);
            }
        }
        if let Some(with) = changed {
            send(shell, move |shell| shell.set_camera_with(with));
        }
        if setting_up {
            let boxed = shell.tracking().is_some_and(|t| t.canvas_box.is_some());
            note(
                ui,
                if boxed {
                    "Click or drag again to change the box."
                } else if shell.track_subject_enabled() {
                    "Pick Face, Body or Hand, or click the subject on the preview or drag a box around it."
                } else {
                    "Pick Face, Body or Hand, or drag a box around the subject on the preview."
                },
            );
            let current = shell.tracking().map_or(TrackSpan::Both, |t| t.direction);
            if let Some(span) = direction_row(ui, current) {
                shell.set_track_direction(span);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(ui::Button::new("Cancel").text_size(12.0)).clicked() {
                    shell.stop_tracking();
                }
                let start = ui
                    .add_enabled(
                        shell.track_ready(),
                        ui::Button::new("Start").text_size(12.0),
                    )
                    .on_disabled_hover_text("Box the subject on the preview first")
                    .clicked();
                if start {
                    send(shell, Shell::run_tracking);
                }
            });
        } else if locked {
            note(ui, "The picture moves so the subject holds still.");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(ui::Button::new("Track again").text_size(12.0))
                    .on_hover_text("Box the subject again at the playhead")
                    .clicked()
                {
                    send(shell, Shell::start_camera_tracking);
                }
            });
        } else if progress.is_none() {
            note(
                ui,
                &shell.track_enabled_reason().map_or_else(
                    || "Pick what to hold still: a face, a body, a hand, or Custom.".to_owned(),
                    |error| format!("To track, {error}."),
                ),
            );
        }
    });
}

/// The Mask page's Track mask: the clip's own picture is tracked and its
/// mask follows. `colour` is the Adjust tab's mask, which cannot follow.
///
/// A 3D model has no footage to track.
pub(super) fn track_mask(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, colour: bool) {
    if shell.model_look().is_some() {
        return;
    }
    ui.horizontal(|ui| {
        ui.set_min_height(36.0);
        ui.label(RichText::new("Track mask").size(13.0));
        if colour {
            later_badge(ui);
        }
    });
    if colour {
        note(ui, "A colour mask cannot follow a subject yet.");
        return;
    }
    match stage(shell) {
        Stage::Free => {
            let current = state
                .fields
                .get("track direction")
                .and_then(|name| DIRECTIONS.iter().find(|(_, n)| n == name))
                .map_or(TrackSpan::Both, |(span, _)| *span);
            if let Some(span) = direction_row(ui, current) {
                let name = DIRECTIONS
                    .iter()
                    .find(|(s, _)| *s == span)
                    .map_or("Both", |(_, n)| *n);
                state
                    .fields
                    .insert("track direction".into(), name.to_owned());
            }
            if ui
                .add(ui::Button::new("Track").text_size(12.0))
                .on_hover_text("Draw a box around what the mask follows")
                .clicked()
            {
                send(shell, |shell| {
                    shell.start_mask_following()?;
                    shell.set_track_direction(current);
                    Ok(())
                });
            }
        }
        Stage::Drawing { boxed, fixing } => drawing(shell, ui, state, boxed, fixing, "mask"),
        Stage::Following(name) => following(shell, ui, &name, "Stop tracking"),
    }
}

/// A track being set up: what to do on the preview, which way to track,
/// and Start tracking once a box is drawn.
fn drawing(
    shell: &mut Shell,
    ui: &mut Ui,
    _state: &mut InspectorState,
    boxed: bool,
    fixing: bool,
    what: &str,
) {
    let target = shell.tracking_target_name().unwrap_or_default();
    let way = if shell.track_subject_enabled() {
        "Click the subject on the preview, or drag a box around it"
    } else {
        "Drag a box around the subject on the preview"
    };
    let text = match (boxed, fixing) {
        (false, false) => format!("{way}. The {what} keeps its place against it."),
        (false, true) => format!("{way} where it is at the playhead."),
        (true, _) => format!(
            "Drag the box onto the subject in {target}, or its corners to fit it, then Start tracking."
        ),
    };
    note(ui, &text);
    if what == "mask" {
        label_row(ui, "Find", |ui| {
            let found = shell.tracking().and_then(|t| t.found);
            for (part, name) in PARTS {
                let ready = shell.detector_ready(part);
                if ui
                    .add_enabled(
                        ready,
                        ui::Button::new(name)
                            .text_size(12.0)
                            .on(found == Some(part)),
                    )
                    .on_hover_text(format!("Find the {} at the playhead", name.to_lowercase()))
                    .on_disabled_hover_text(format!(
                        "The {} detector is not on this machine",
                        name.to_lowercase()
                    ))
                    .clicked()
                {
                    send(shell, |shell| shell.find_track_part(part));
                }
            }
        });
    }
    if !fixing {
        let current = shell.tracking().map_or(TrackSpan::Both, |t| t.direction);
        if let Some(span) = direction_row(ui, current) {
            shell.set_track_direction(span);
        }
    }
    ui.horizontal(|ui| {
        let start = ui
            .add_enabled(
                boxed && shell.track_ready(),
                ui::Button::new("Start tracking").text_size(12.0),
            )
            .on_disabled_hover_text("Click the subject or draw a box on the preview first")
            .clicked();
        if ui.add(ui::Button::new("Cancel").text_size(12.0)).clicked() {
            shell.stop_tracking();
        }
        if start {
            send(shell, Shell::run_tracking);
        }
    });
}

/// Which way to track from the drawn frame, as a choice row.
fn direction_row(ui: &mut Ui, current: TrackSpan) -> Option<TrackSpan> {
    let name = DIRECTIONS
        .iter()
        .find(|(span, _)| *span == current)
        .map_or("Both", |(_, name)| *name);
    let mut picked = None;
    label_row(ui, "Direction", |ui| {
        let pick = egui::ComboBox::from_id_salt("track direction")
            .width(ui.available_width())
            .selected_text(name)
            .show_ui(ui, |ui| {
                for (span, name) in DIRECTIONS {
                    if ui
                        .add(ui::Choice::new(span == current, name).wide())
                        .clicked()
                    {
                        picked = Some(span);
                    }
                }
            });
        widgets::named_pick(&pick.response, "Direction", name);
    });
    picked
}

/// An item that follows a track: what it follows, Fix frame and stop.
fn following(shell: &mut Shell, ui: &mut Ui, target: &str, stop: &str) {
    note(ui, &format!("Follows {target}."));
    ui.horizontal(|ui| {
        if ui
            .add(ui::Button::new("Fix frame").text_size(12.0))
            .on_hover_text("Draw the box again at the playhead and track from there")
            .clicked()
        {
            send(shell, Shell::start_fixing_following);
        }
        if ui.add(ui::Button::new(stop).text_size(12.0)).clicked() {
            send(shell, Shell::stop_following);
        }
    });
}

/// None on the Tracking tab: stop setting up, or stop following.
fn leave(shell: &mut Shell, stage: &Stage) {
    match stage {
        Stage::Drawing { .. } => shell.stop_tracking(),
        Stage::Following(_) => send(shell, Shell::stop_following),
        Stage::Free => {}
    }
}

/// What a press on the preview takes hold of while a tracking box is set
/// up: the box itself, one of its corners, or nothing, which draws a new
/// box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum BoxGrab {
    /// A new box from the press.
    New((f64, f64)),
    /// The whole box, pressed at this point.
    Move { from: (f64, f64), at: Corners },
    /// The corner opposite the one pressed stays put.
    Corner { fixed: (f64, f64) },
}

/// A box's two opposite corners, in canvas pixels.
pub(super) type Corners = ((f64, f64), (f64, f64));

/// What a press at `point` takes hold of on `held`, with corners reached
/// within `reach` canvas pixels.
pub(super) fn grab_box(held: Option<Corners>, point: (f64, f64), reach: f64) -> BoxGrab {
    let Some((a, b)) = held else {
        return BoxGrab::New(point);
    };
    let low = (a.0.min(b.0), a.1.min(b.1));
    let high = (a.0.max(b.0), a.1.max(b.1));
    let corners = [
        (low, high),
        ((high.0, low.1), (low.0, high.1)),
        (high, low),
        ((low.0, high.1), (high.0, low.1)),
    ];
    let near = corners
        .iter()
        .map(|&(corner, opposite)| ((corner.0 - point.0).hypot(corner.1 - point.1), opposite))
        .filter(|(distance, _)| *distance <= reach)
        .min_by(|x, y| x.0.total_cmp(&y.0));
    if let Some((_, fixed)) = near {
        return BoxGrab::Corner { fixed };
    }
    let inside = (low.0..=high.0).contains(&point.0) && (low.1..=high.1).contains(&point.1);
    if inside {
        BoxGrab::Move {
            from: point,
            at: (low, high),
        }
    } else {
        BoxGrab::New(point)
    }
}

/// The box `grab` makes with the pointer at `point`, kept on a canvas of
/// `canvas` pixels when moved.
pub(super) fn dragged_box(grab: BoxGrab, point: (f64, f64), canvas: (f64, f64)) -> Corners {
    match grab {
        BoxGrab::New(start) => (start, point),
        BoxGrab::Corner { fixed } => (fixed, point),
        BoxGrab::Move {
            from,
            at: (low, high),
        } => {
            let size = (high.0 - low.0, high.1 - low.1);
            let shift = |start: f64, step: f64, length: f64, room: f64| {
                (start + step).clamp(0.0, (room - length).max(0.0))
            };
            let x = shift(low.0, point.0 - from.0, size.0, canvas.0);
            let y = shift(low.1, point.1 - from.1, size.1, canvas.1);
            ((x, y), (x + size.0, y + size.1))
        }
    }
}

#[cfg(test)]
mod box_tests {
    use super::*;

    const HELD: Corners = ((100.0, 100.0), (300.0, 200.0));

    #[test]
    fn a_press_inside_moves_the_box_and_it_stays_on_the_canvas() {
        let grab = grab_box(Some(HELD), (200.0, 150.0), 12.0);
        assert!(matches!(grab, BoxGrab::Move { .. }));
        assert_eq!(
            dragged_box(grab, (250.0, 170.0), (1920.0, 1080.0)),
            ((150.0, 120.0), (350.0, 220.0))
        );
        // Dragged far off the top left, it stops at the edge.
        assert_eq!(
            dragged_box(grab, (-500.0, -500.0), (1920.0, 1080.0)),
            ((0.0, 0.0), (200.0, 100.0))
        );
    }

    #[test]
    fn a_press_at_a_corner_resizes_from_the_opposite_one() {
        let grab = grab_box(Some(HELD), (296.0, 205.0), 12.0);
        assert_eq!(
            grab,
            BoxGrab::Corner {
                fixed: (100.0, 100.0)
            }
        );
        assert_eq!(
            dragged_box(grab, (400.0, 260.0), (1920.0, 1080.0)),
            ((100.0, 100.0), (400.0, 260.0))
        );
        let top_right = grab_box(Some(HELD), (300.0, 100.0), 12.0);
        assert_eq!(
            top_right,
            BoxGrab::Corner {
                fixed: (100.0, 200.0)
            }
        );
    }

    #[test]
    fn a_press_outside_or_with_no_box_draws_a_new_one() {
        assert_eq!(
            grab_box(Some(HELD), (500.0, 500.0), 12.0),
            BoxGrab::New((500.0, 500.0))
        );
        assert_eq!(grab_box(None, (5.0, 6.0), 12.0), BoxGrab::New((5.0, 6.0)));
        assert_eq!(
            dragged_box(BoxGrab::New((5.0, 6.0)), (50.0, 60.0), (1920.0, 1080.0)),
            ((5.0, 6.0), (50.0, 60.0))
        );
    }
}
