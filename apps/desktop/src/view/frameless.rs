//! A compound clip's Frameless section: draw its clips straight onto the
//! canvas through its pose, as a group, instead of as one picture of its
//! own canvas.

use cutlass_i18n::t;
use egui::Ui;

use crate::shell::Shell;

use super::inspector::{InspectorState, body, note, section, send};

/// The Frameless section, shown for a compound clip only.
pub(super) fn frameless(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(on) = shell.frameless() else {
        return;
    };
    let header = section(
        ui,
        state,
        "frameless",
        t!("inspector-frameless"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        send(shell, move |shell| shell.set_frameless(!on));
        return;
    }
    if header.open {
        body(ui, |ui| {
            note(ui, t!("inspector-frameless-note"));
        });
    }
}
