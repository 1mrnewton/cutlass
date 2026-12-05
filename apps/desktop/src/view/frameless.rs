//! A compound clip's Frameless section: draw its clips straight onto the
//! canvas through its pose, as a group, instead of as one picture of its
//! own canvas.

use egui::Ui;

use crate::shell::Shell;

use super::inspector::{InspectorState, body, note, section, send};

/// The Frameless section, shown for a compound clip only.
pub(super) fn frameless(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(on) = shell.frameless() else {
        return;
    };
    let header = section(ui, state, "frameless", "Frameless", Some((on, true)), false);
    if header.toggled {
        send(shell, move |shell| shell.set_frameless(!on));
        return;
    }
    if header.open {
        body(ui, |ui| {
            note(
                ui,
                "Draw its clips straight onto the canvas: nothing is cut at its edge, \
                 and in 3D its clips keep their depth and turn with it.",
            );
        });
    }
}
