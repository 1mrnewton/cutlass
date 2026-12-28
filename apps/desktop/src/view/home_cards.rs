//! What can be done to a project from its card at home: the "…" that shows
//! while the pointer is on the card, the questions its menu asks, and the
//! Trash tab.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use cutlass_i18n::t;
use cutlass_store::{ListedProject, TrashedProject};
use egui::{Color32, Rect, Response, RichText, Sense, Ui, Vec2};

use super::ViewState;
use crate::shell::{Shell, ShellError};
use crate::widgets::{self, SheetEnd};
use crate::{icons, tokens, ui};

/// How often the Trash tab looks at its folder again.
const TRASH_CHECK: Duration = Duration::from_secs(1);

/// The round "…" button's size, and how far it is from the card's corner.
const MORE_SIZE: f32 = 28.0;
const MORE_INSET: f32 = 8.0;

/// A question about a project, while it is up.
pub(super) enum HomeAsk {
    Rename { path: PathBuf, name: String },
    Trash(ListedProject),
    DeleteForGood(TrashedProject),
    EmptyTrash,
}

/// What the window keeps of the Trash between frames.
#[derive(Default)]
pub(super) struct TrashView {
    listed: Vec<TrashedProject>,
    listed_at: Option<Instant>,
}

impl TrashView {
    /// Read the folder again on the next frame.
    pub(super) fn refresh(&mut self) {
        self.listed_at = None;
    }
}

/// Where deleted projects are kept: beside the projects folder.
fn trash_root(projects: &Path) -> PathBuf {
    // i18n: not shown: the folder's name on the disk.
    projects.with_file_name("Trash")
}

/// The "…" at the top corner of `card`, with a menu that `add` fills. It
/// shows while the pointer is on the card, while the keys are on it, and
/// while its menu is open.
fn more(ui: &Ui, card: &Response, name: &str, add: impl FnOnce(&mut Ui)) {
    let rect = Rect::from_min_size(
        egui::pos2(
            card.rect.right() - MORE_INSET - MORE_SIZE,
            card.rect.top() + MORE_INSET,
        ),
        Vec2::splat(MORE_SIZE),
    );
    let label = t!("home-more", name = name);
    let button = ui
        .interact(rect, card.id.with("more"), Sense::click())
        .on_hover_text(&label);
    widgets::named(&button, &label);
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&button));
    if open || card.contains_pointer() || button.contains_pointer() || button.has_focus() {
        let (fill, ink) = if open || button.hovered() {
            (Color32::WHITE, tokens::PANEL)
        } else {
            (Color32::from_black_alpha(184), Color32::WHITE)
        };
        ui.painter()
            .circle_filled(rect.center(), MORE_SIZE / 2.0, fill);
        let icon = Rect::from_center_size(rect.center(), Vec2::splat(16.0));
        let _ = icons::paint(ui.painter(), icon, "more", ink);
    }
    egui::Popup::menu(&button).show(|ui| {
        ui.set_min_width(140.0);
        add(ui);
    });
}

/// The menu of a project's card.
pub(super) fn project_menu(
    shell: &mut Shell,
    ui: &Ui,
    view: &mut ViewState,
    card: &Response,
    project: &ListedProject,
) {
    more(ui, card, &project.name, |ui| {
        if ui.button(t!("menu-rename")).clicked() {
            view.home_ask = Some(HomeAsk::Rename {
                path: project.path.clone(),
                name: project.name.clone(),
            });
        }
        if ui.button(t!("home-duplicate")).clicked()
            && let Err(error) = shell.duplicate_project(&project.path)
        {
            shell.notice_error(&error);
        }
        if ui.button(crate::shell::reveal_label()).clicked()
            && let Err(error) = crate::shell::reveal(&project.path)
        {
            shell.notice_error(&error);
        }
        ui.separator();
        if ui.button(t!("action-delete")).clicked() {
            view.home_ask = Some(HomeAsk::Trash(project.clone()));
        }
    });
}

/// The Trash tab: the deleted projects, each with a menu to restore it or
/// delete it for good.
pub(super) fn trash_page(shell: &mut Shell, ui: &mut Ui, view: &mut ViewState, projects: &Path) {
    if view
        .trash
        .listed_at
        .is_none_or(|at| at.elapsed() >= TRASH_CHECK)
    {
        view.trash.listed = cutlass_store::list_trash(&trash_root(projects));
        view.trash.listed_at = Some(Instant::now());
    }
    let quiet = |text: &str| {
        RichText::new(text)
            .size(tokens::TYPE_SIZE)
            .color(tokens::MUTED)
    };
    if view.trash.listed.is_empty() {
        ui.label(quiet(t!("home-trash-none")));
        return;
    }
    if ui.add(ui::Button::new(t!("home-trash-empty"))).clicked() {
        view.home_ask = Some(HomeAsk::EmptyTrash);
    }
    ui.add_space(12.0);
    ui.label(quiet(t!("home-trash-note")));
    ui.add_space(16.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(16.0, 16.0);
        for trashed in view.trash.listed.clone() {
            let project = &trashed.project;
            let meta = t!(
                "home-trash-date",
                date = super::modified_label(trashed.deleted)
            );
            let card = super::card(ui, shell, &project.path, &project.name, &meta, &[]);
            more(ui, &card, &project.name, |ui| {
                if ui.button(t!("home-restore")).clicked() {
                    match shell.restore_project(&trashed, projects) {
                        Ok(_) => {
                            shell.set_notice(t!(
                                "notice-project-restored",
                                name = project.name.as_str()
                            ));
                        }
                        Err(error) => shell.notice_error(&error),
                    }
                    look_again(view);
                }
                ui.separator();
                if ui.button(t!("home-delete-for-good")).clicked() {
                    view.home_ask = Some(HomeAsk::DeleteForGood(trashed.clone()));
                }
            });
        }
    });
}

/// Look at the folders on the next frame, not at their next check.
fn look_again(view: &mut ViewState) {
    view.listed_checked = None;
    view.trash.refresh();
}

/// The question that is up, if any, and what its yes does.
pub(super) fn prompt(shell: &mut Shell, ui: &mut Ui, view: &mut ViewState) {
    let Some(mut ask) = view.home_ask.take() else {
        return;
    };
    let end = match &mut ask {
        HomeAsk::Rename { name, .. } => rename_sheet(ui, name),
        HomeAsk::Trash(project) => question(
            ui,
            t!("dialog-delete-project"),
            t!("action-delete"),
            t!("dialog-delete-project-note", name = project.name.as_str()),
        ),
        HomeAsk::DeleteForGood(trashed) => question(
            ui,
            t!("home-delete-for-good"),
            t!("action-delete"),
            t!(
                "dialog-delete-for-good-note",
                name = trashed.project.name.as_str()
            ),
        ),
        HomeAsk::EmptyTrash => question(
            ui,
            t!("home-trash-empty"),
            t!("home-trash-empty"),
            t!("dialog-empty-trash-note", count = view.trash.listed.len()),
        ),
    };
    match end {
        SheetEnd::Open => view.home_ask = Some(ask),
        SheetEnd::Cancel => {}
        SheetEnd::Confirm => {
            let projects = super::projects_root(view);
            if let Err(error) = answer(shell, &ask, &trash_root(&projects)) {
                shell.notice_error(&error);
            }
            look_again(view);
        }
    }
}

/// Do what `ask` asked about.
fn answer(shell: &mut Shell, ask: &HomeAsk, trash: &Path) -> Result<(), ShellError> {
    match ask {
        HomeAsk::Rename { path, name } => shell.rename_project(path, name)?,
        HomeAsk::Trash(project) => {
            shell.trash_project(&project.path, trash)?;
            shell.set_notice(t!("notice-project-trashed", name = project.name.as_str()));
        }
        HomeAsk::DeleteForGood(trashed) => {
            shell.delete_trashed(trashed)?;
            shell.set_notice(t!("notice-deleted", name = trashed.project.name.as_str()));
        }
        HomeAsk::EmptyTrash => {
            cutlass_store::empty_trash(trash).map_err(ShellError::Store)?;
            shell.set_notice(t!("notice-trash-emptied"));
        }
    }
    Ok(())
}

fn question(ui: &mut Ui, title: &str, yes: &str, note: String) -> SheetEnd {
    let ((), end) = widgets::sheet(ui, title, 420.0, yes, |ui| {
        ui.label(
            RichText::new(note)
                .size(tokens::TYPE_SIZE + 1.0)
                .color(tokens::TEXT),
        );
    });
    end
}

fn rename_sheet(ui: &mut Ui, name: &mut String) -> SheetEnd {
    let foot = widgets::SheetFoot {
        confirm: t!("menu-rename"),
        ready: !name.trim().is_empty(),
        question: None,
    };
    let ((), end) = widgets::sheet_with_foot(ui, t!("dialog-rename-project"), 420.0, foot, |ui| {
        widgets::form_row(ui, t!("project-name"), |ui| {
            widgets::text_box(ui, t!("project-name"), name);
        });
    });
    end
}

#[cfg(test)]
mod tests {
    use cutlass_settings::Settings;
    use egui::Vec2;
    use egui_kittest::Harness;
    use egui_kittest::kittest::{NodeT as _, Queryable as _};

    use super::super::{ViewState, show};
    use crate::shell::Shell;

    type Window = Harness<'static, (Shell, ViewState)>;

    /// The projects page over `root`. With `CUTLASS_RENDER_DIR` set the
    /// window is painted by the real renderer and pictures of it kept there.
    fn window(root: &std::path::Path) -> Window {
        let (decoders, encoders) = crate::register_codecs();
        let shell = Shell::new(decoders, encoders, Settings::default());
        let mut view = ViewState::new();
        view.projects_root = Some(root.join("Projects"));
        let mut builder = Harness::builder().with_size(Vec2::new(1280.0, 800.0));
        if std::env::var_os("CUTLASS_RENDER_DIR").is_some() {
            builder = builder
                .with_pixels_per_point(2.0)
                .allow_missing_glyphs()
                .wgpu();
        }
        let mut harness = builder.build_ui_state(
            |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
            (shell, view),
        );
        harness.run_steps(3);
        harness
    }

    fn picture(harness: &mut Window, name: &str) {
        if let Some(dir) = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from) {
            std::fs::create_dir_all(&dir).unwrap();
            // Long enough for a card's picture and a notice to be there.
            for _ in 0..20 {
                harness.run_steps(1);
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            harness.render().unwrap().save(dir.join(name)).unwrap();
        }
    }

    fn press(harness: &mut Window, label: &str) {
        harness.get_by_label(label).click();
        harness.run_steps(3);
    }

    fn shows(harness: &Window, label: &str) -> bool {
        harness.query_by_label(label).is_some()
    }

    #[test]
    fn the_menu_on_a_card_trashes_a_project_and_the_trash_gives_it_back() {
        let root = std::env::temp_dir().join(format!("cutlass-home-cards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let projects = root.join("Projects");
        let old = Shell::create_project(&projects).unwrap();
        let kept = Shell::create_project(&projects).unwrap();
        cutlass_store::rename_project(&old, "Old test").unwrap();
        cutlass_store::rename_project(&kept, "Holiday").unwrap();
        let mut harness = window(&root);

        // A right-click has no menu; the "…" does.
        harness.get_by_label("Old test").click_secondary();
        harness.run_steps(3);
        assert!(!shows(&harness, "Delete"));
        harness.get_by_label("Old test").hover();
        harness.run_steps(3);
        picture(&mut harness, "home-hover.png");
        press(&mut harness, "Options for Old test");
        picture(&mut harness, "home-menu.png");
        assert!(harness.state().0.draft().is_none(), "the project opened");
        press(&mut harness, "Delete");
        picture(&mut harness, "home-delete.png");
        assert!(old.is_dir(), "it is not deleted before the yes");
        press(&mut harness, "Cancel");
        assert!(old.is_dir() && harness.state().1.home_ask.is_none());

        press(&mut harness, "Options for Old test");
        press(&mut harness, "Delete");
        press(&mut harness, "Delete");
        assert!(!old.exists(), "{}", harness.state().0.notice());
        assert!(!shows(&harness, "Old test") && shows(&harness, "Holiday"));

        press(&mut harness, "Trash");
        assert!(shows(&harness, "Old test") && !shows(&harness, "Holiday"));
        harness.get_by_label("Old test").hover();
        harness.run_steps(3);
        press(&mut harness, "Options for Old test");
        picture(&mut harness, "home-trash.png");
        press(&mut harness, "Restore");
        assert!(old.is_dir(), "{}", harness.state().0.notice());
        assert!(!shows(&harness, "Old test"));

        // Deleted again, and this time for good.
        press(&mut harness, "Projects");
        press(&mut harness, "Options for Old test");
        press(&mut harness, "Delete");
        press(&mut harness, "Delete");
        press(&mut harness, "Trash");
        press(&mut harness, "Empty Trash");
        assert!(
            shows(&harness, "Old test"),
            "it is not emptied before the yes"
        );
        press(&mut harness, "Cancel");
        press(&mut harness, "Options for Old test");
        press(&mut harness, "Delete for good");
        press(&mut harness, "Delete");
        assert!(!shows(&harness, "Old test"));
        assert!(cutlass_store::list_trash(&root.join("Trash")).is_empty());
        assert!(!old.exists() && kept.is_dir());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_project_is_renamed_from_its_card() {
        let root = std::env::temp_dir().join(format!("cutlass-home-name-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let project = Shell::create_project(&root.join("Projects")).unwrap();
        let mut harness = window(&root);
        press(&mut harness, "Options for Project");
        press(&mut harness, "Rename");
        let field = harness.get_by_role(egui::accesskit::Role::TextInput);
        assert_eq!(field.accesskit_node().value().as_deref(), Some("Project"));
        field.focus();
        harness.run_steps(2);
        harness
            .get_by_role(egui::accesskit::Role::TextInput)
            .type_text(" by the lake");
        harness.run_steps(2);
        press(&mut harness, "Rename");
        let name = cutlass_store::listed_project(&project).unwrap().name;
        assert!(name.contains("by the lake"), "{name}");
        assert!(shows(&harness, &name));
        let _ = std::fs::remove_dir_all(&root);
    }
}
