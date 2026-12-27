//! The question Sync video and audio asks when a separate recording is
//! among the picked clips: whether the video's own sound is then muted.

use egui::Ui;

use cutlass_i18n::t;

use crate::shell::{Shell, ShellError};
use crate::ui;
use crate::widgets::{self, SheetEnd};

use super::ViewState;

/// Sync the picked clips: at once when they are all videos, and otherwise
/// after [`dialog`] has asked about the video's sound.
pub(super) fn begin(shell: &mut Shell, view: &mut ViewState) -> Result<(), ShellError> {
    if shell.sync_can_mute() {
        view.sync_mute = Some(false);
        return Ok(());
    }
    shell.start_sync(false)
}

/// Sync starts with the choice made; Cancel, Escape and the close dot leave
/// the clips alone.
pub(super) fn dialog(shell: &mut Shell, ui: &mut Ui, view: &mut ViewState) {
    let Some(mut mute) = view.sync_mute else {
        return;
    };
    let ((), end) = widgets::sheet(
        ui,
        t!("inspector-sync-title"),
        420.0,
        t!("inspector-sync-confirm"),
        |ui| {
            ui.label(t!("inspector-sync-about"));
            ui.add_space(12.0);
            ui.add(ui::Check::new(&mut mute, t!("inspector-sync-mute")));
        },
    );
    view.sync_mute = match end {
        SheetEnd::Open => Some(mute),
        SheetEnd::Cancel => None,
        SheetEnd::Confirm => {
            if let Err(error) = shell.start_sync(mute) {
                shell.notice_error(&error);
            }
            None
        }
    };
}

#[cfg(test)]
mod tests {
    use cutlass_model::SegmentId;
    use egui::Vec2;
    use egui_kittest::kittest::Queryable;

    use super::*;
    use crate::shell::sync::tests::{project, volume_of};
    use crate::shell::tests::{Temp, land_job, shell};
    use crate::view::{Shelf, show};

    #[test]
    fn the_dialog_asks_about_the_videos_sound_and_syncs() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("video")));
        desktop.toggle_selected(SegmentId::new("take"));
        let mut view = ViewState::new();
        // The empty media shelf's line has a glyph the test fonts lack.
        view.library_shelf = Shelf::Filters;
        begin(&mut desktop, &mut view).unwrap();
        assert_eq!(view.sync_mute, Some(false));
        assert!(desktop.job().is_none());
        // With `CUTLASS_RENDER_DIR` set the window is painted by the real
        // renderer and the picture kept there.
        let keep = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from);
        let mut builder = egui_kittest::Harness::builder().with_size(Vec2::new(1280.0, 800.0));
        if keep.is_some() {
            builder = builder.allow_missing_glyphs().wgpu();
        }
        let mut harness = builder.build_ui_state(
            |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
            (desktop, view),
        );
        harness.run_steps(2);
        if let Some(dir) = keep {
            std::fs::create_dir_all(&dir).unwrap();
            harness
                .render()
                .unwrap()
                .save(dir.join("sync.png"))
                .unwrap();
        }
        harness.get_by_label("Cancel").click();
        harness.run_steps(2);
        assert_eq!(harness.state().1.sync_mute, None);
        assert_eq!(harness.state().0.notice(), "");

        harness.state_mut().1.sync_mute = Some(false);
        harness.run_steps(2);
        harness.get_by_label("Mute the video's own sound").click();
        harness.run_steps(2);
        assert_eq!(harness.state().1.sync_mute, Some(true));
        harness.get_by_label("Sync").click();
        // One frame takes the press, the next the release.
        harness.run_steps(2);
        assert_eq!(harness.state().1.sync_mute, None);
        if harness.state().0.job().is_some() {
            land_job(&mut harness.state_mut().0);
        }
        assert_eq!(volume_of(&harness.state().0, "video"), 0.0);
        assert_eq!(volume_of(&harness.state().0, "take"), 1.0);
    }
}
