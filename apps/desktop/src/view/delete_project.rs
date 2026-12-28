//! The question Delete on a project's card asks before the project goes to
//! the Trash.

use cutlass_i18n::t;
use egui::{RichText, Ui};

use super::ViewState;
use crate::shell::Shell;
use crate::{tokens, widgets};

/// Ask whether to delete the project the view names, and do it on a yes.
pub(super) fn prompt(shell: &mut Shell, ui: &mut Ui, view: &mut ViewState) {
    let Some(project) = view.deleting_project.clone() else {
        return;
    };
    let name = project.name.as_str();
    let note = if cfg!(target_os = "windows") {
        t!("dialog-delete-project-bin", name = name)
    } else {
        t!("dialog-delete-project-trash", name = name)
    };
    let ((), end) = widgets::sheet(
        ui,
        t!("dialog-delete-project"),
        420.0,
        t!("action-delete"),
        |ui| {
            ui.label(
                RichText::new(note)
                    .size(tokens::TYPE_SIZE + 1.0)
                    .color(tokens::TEXT),
            );
        },
    );
    match end {
        widgets::SheetEnd::Open => {}
        widgets::SheetEnd::Cancel => view.deleting_project = None,
        widgets::SheetEnd::Confirm => {
            view.deleting_project = None;
            match shell.delete_project(&project.path) {
                Ok(()) => shell.set_notice(if cfg!(target_os = "windows") {
                    t!("notice-project-bin", name = name)
                } else {
                    t!("notice-project-trash", name = name)
                }),
                Err(error) => shell.notice_error(&error),
            }
            // Home looks at the folder now, not at its next check.
            view.listed_checked = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use cutlass_settings::Settings;
    use egui::Vec2;
    use egui_kittest::kittest::Queryable as _;

    use super::super::{ViewState, show};
    use crate::shell::Shell;

    /// With `CUTLASS_RENDER_DIR` set the window is painted by the real
    /// renderer and the pictures kept there.
    #[test]
    fn a_right_click_deletes_a_project_only_after_a_yes() {
        let root = std::env::temp_dir().join(format!("cutlass-delete-view-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let old = Shell::create_project(&root).unwrap();
        let kept = Shell::create_project(&root).unwrap();
        cutlass_store::rename_project(&old, "Old test").unwrap();
        cutlass_store::rename_project(&kept, "Holiday").unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let shell = Shell::new(decoders, encoders, Settings::default());
        let mut view = ViewState::new();
        view.projects_root = Some(root.clone());
        let keep = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from);
        let mut builder = egui_kittest::Harness::builder().with_size(Vec2::new(1280.0, 800.0));
        if keep.is_some() {
            builder = builder.allow_missing_glyphs().wgpu();
        }
        let mut harness = builder.build_ui_state(
            |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
            (shell, view),
        );
        let picture = |harness: &mut egui_kittest::Harness<'_, _>, name: &str| {
            if let Some(dir) = &keep {
                std::fs::create_dir_all(dir).unwrap();
                harness.render().unwrap().save(dir.join(name)).unwrap();
            }
        };
        harness.run_steps(3);

        let ask = |harness: &mut egui_kittest::Harness<'_, (Shell, ViewState)>| {
            harness.get_by_label("Old test").click_secondary();
            harness.run_steps(3);
        };
        ask(&mut harness);
        picture(&mut harness, "delete-project-menu.png");
        harness.get_by_label("Delete").click();
        harness.run_steps(3);
        picture(&mut harness, "delete-project-question.png");
        assert!(old.is_dir(), "it is not deleted before the yes");
        harness.get_by_label("Cancel").click();
        harness.run_steps(3);
        assert!(harness.state().1.deleting_project.is_none());
        assert!(old.is_dir());

        ask(&mut harness);
        harness.get_by_label("Delete").click();
        harness.run_steps(3);
        harness.get_by_label("Delete").click();
        harness.run_steps(3);
        picture(&mut harness, "delete-project-done.png");
        assert!(!old.exists(), "{}", harness.state().0.notice());
        assert!(kept.is_dir());
        assert!(harness.state().0.notice().contains("Old test"));
        assert!(harness.query_by_label("Old test").is_none());
        assert!(harness.query_by_label("Holiday").is_some());
        let _ = std::fs::remove_dir_all(&root);
    }
}
