//! Complete title presets live in named folders beside the text style shelf.
//! The library lists file names only. A selected title is read once.

use std::path::{Path, PathBuf};
use std::{fs, io};

use cutlass_editor::title_clip::TitleClip;
use cutlass_i18n::t;
use cutlass_model::Micros;
use egui::{Ui, Vec2};

use super::{Shelf, ViewState, segmented};
use crate::shell::{Shell, ShellError};
use crate::{tokens, ui};

#[derive(Default)]
pub(super) struct Library {
    open: bool,
    folder: String,
    name: String,
    saving: Option<TitleClip>,
    files: Vec<(String, String)>,
    selected: Option<Selection>,
}

pub(super) struct Drag {
    pub title: TitleClip,
    pub length: Micros,
    pub name: String,
}

struct Selection {
    file: PathBuf,
    title: TitleClip,
    length: String,
    deleting: bool,
}

fn file_error(error: impl std::fmt::Display) -> ShellError {
    ShellError::Unavailable(t!("refusal-title-file", error = error.to_string()))
}

fn valid(part: &str) -> bool {
    let base = part
        .split('.')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_uppercase();
    !part.is_empty()
        && !part.ends_with('.')
        && !part.starts_with('.')
        && part.trim() == part
        && part.len() <= 120
        && !part.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|'])
        && !part.chars().any(char::is_control)
        && !matches!(base.as_str(), "CON" | "NUL" | "PRN" | "AUX")
        && !(base.len() == 4
            && (base.starts_with("COM") || base.starts_with("LPT"))
            && base.ends_with(|c: char| c.is_ascii_digit()))
}

pub(crate) fn location(root: &Path, folder: &str, name: &str) -> Result<PathBuf, ShellError> {
    if !valid(folder) || !valid(name) {
        return Err(ShellError::Unavailable(t!("refusal-title-name").to_owned()));
    }
    let dir = root.join(folder);
    if let Ok(meta) = dir.symlink_metadata()
        && !meta.is_dir()
    {
        return Err(ShellError::Unavailable(t!("refusal-title-name").to_owned()));
    }
    Ok(dir.join(format!("{name}.json")))
}

pub(crate) fn scan(root: &Path) -> io::Result<Vec<(String, String)>> {
    let mut files = Vec::new();
    if !root.try_exists()? {
        return Ok(files);
    }
    for folder in fs::read_dir(root)? {
        let folder = folder?;
        if !folder.file_type()?.is_dir() {
            continue;
        }
        let Some(group) = folder
            .file_name()
            .to_str()
            .filter(|s| valid(s))
            .map(str::to_owned)
        else {
            continue;
        };
        for item in fs::read_dir(folder.path())? {
            let item = item?;
            if item.file_type()?.is_file()
                && let Some(name) = item
                    .file_name()
                    .to_str()
                    .and_then(|s| s.strip_suffix(".json"))
                    .filter(|s| valid(s))
            {
                files.push((group.clone(), name.to_owned()));
            }
        }
    }
    files.sort();
    Ok(files)
}

pub(crate) fn store(
    root: &Path,
    folder: &str,
    name: &str,
    title: &TitleClip,
) -> Result<(), ShellError> {
    let file = location(root, folder, name)?;
    if file.symlink_metadata().is_ok() {
        return Err(ShellError::Unavailable(
            t!("refusal-title-exists").to_owned(),
        ));
    }
    let bytes = serde_json::to_vec(title).map_err(file_error)?;
    cutlass_editor::write_preset_file(&file, &bytes).map_err(file_error)
}

fn select(file: PathBuf) -> Result<Selection, ShellError> {
    let bytes = fs::read(&file).map_err(file_error)?;
    let title: TitleClip = serde_json::from_slice(&bytes).map_err(file_error)?;
    Ok(Selection {
        file,
        length: seconds(title.duration()),
        title,
        deleting: false,
    })
}

fn seconds(duration: Micros) -> String {
    format!("{:.6}", duration.0 as f64 / 1_000_000.0)
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

fn duration(value: &str) -> Option<Micros> {
    let seconds = value.trim().replace(',', ".").parse::<f64>().ok()?;
    let us = (seconds * 1_000_000.0).round();
    (us.is_finite() && us >= 1.0 && us < i64::MAX as f64).then_some(Micros(us as i64))
}

pub(super) fn start(shell: &mut Shell, view: &mut ViewState) -> Result<(), ShellError> {
    let title = shell.capture_title()?;
    let library = &mut view.titles;
    if library.folder.is_empty() {
        library.folder = t!("library-title-folder").to_owned();
    }
    library.files = shell
        .title_directory()
        .map(scan)
        .transpose()
        .map_err(file_error)?
        .unwrap_or_default();
    let mut number = 1;
    loop {
        let name = t!("name-preset", number = number);
        if !library
            .files
            .iter()
            .any(|(folder, saved)| folder == &library.folder && saved == &name)
        {
            library.name = name;
            break;
        }
        number += 1;
    }
    library.saving = Some(title);
    library.selected = None;
    library.open = true;
    view.library_shelf = Shelf::Text;
    view.library_query.clear();
    Ok(())
}

pub(super) fn show(shell: &mut Shell, ui: &mut Ui, view: &mut ViewState) -> bool {
    let library = &mut view.titles;
    let root = shell.title_directory().map(Path::to_path_buf);
    if let Some(tab) = segmented(
        ui,
        "text-source",
        &[t!("library-titles"), t!("library-my-presets")],
        usize::from(library.open),
    ) {
        library.open = tab == 1;
        library.saving = None;
        library.selected = None;
        if library.open
            && let Some(root) = &root
        {
            library.refresh(root, shell);
        }
    }
    if !library.open {
        return false;
    }
    ui.add_space(10.0);
    let Some(root) = root else {
        super::inspector::note(ui, t!("library-no-titles"));
        return true;
    };
    ui::Scroll::vertical("saved-titles").show(ui, |ui| {
        let result = if library.saving.is_some() {
            library.form(ui, shell, &root)
        } else {
            library.list(ui, shell, &root, &view.library_query)
        };
        if let Err(error) = result {
            shell.notice_error(&error);
        }
    });
    true
}

impl Library {
    pub(super) fn saving(&self) -> bool {
        self.open && self.saving.is_some()
    }

    fn refresh(&mut self, root: &Path, shell: &mut Shell) {
        self.selected = None;
        match scan(root) {
            Ok(files) => self.files = files,
            Err(error) => shell.notice_error(&file_error(error)),
        }
    }

    fn folders(&mut self, ui: &mut Ui, all: bool) {
        ui.horizontal_wrapped(|ui| {
            if all
                && ui
                    .add(ui::Choice::new(
                        self.folder.is_empty(),
                        t!("inspector-look-all"),
                    ))
                    .clicked()
            {
                self.folder.clear();
                self.selected = None;
            }
            let mut previous = None;
            for (folder, _) in &self.files {
                if previous == Some(folder) {
                    continue;
                }
                previous = Some(folder);
                let short = super::middle_ellipsis(
                    ui.ctx(),
                    folder,
                    &egui::FontId::proportional(tokens::CHOICE_TEXT),
                    ui.max_rect().width() - 24.0,
                );
                if ui
                    .add(ui::Choice::new(self.folder == *folder, short).tip(folder))
                    .clicked()
                {
                    self.folder.clone_from(folder);
                    self.selected = None;
                }
            }
        });
    }

    fn form(&mut self, ui: &mut Ui, shell: &mut Shell, root: &Path) -> Result<(), ShellError> {
        ui.label(egui::RichText::new(t!("library-save-title")).strong());
        super::inspector::note(ui, t!("library-keep-title"));
        ui.add_space(8.0);
        for (label, value) in [
            (t!("inspector-name"), &mut self.name),
            (t!("library-preset-folder"), &mut self.folder),
        ] {
            ui.horizontal(|ui| {
                ui.add_sized(
                    [64.0, 26.0],
                    egui::Label::new(label).halign(egui::Align::Min),
                );
                ui::Field::new(value).name(label).char_limit(100).show(ui);
            });
            ui.add_space(4.0);
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .add(ui::Button::primary(t!("library-save-title-button")))
                .clicked()
                && let Some(title) = &self.saving
            {
                store(root, self.folder.trim(), self.name.trim(), title)?;
                self.folder = self.folder.trim().to_owned();
                self.saving = None;
                self.refresh(root, shell);
                self.selected = Some(select(location(root, &self.folder, self.name.trim())?)?);
                shell.set_notice(t!("notice-saved", name = self.name.clone()));
            }
            if ui.add(ui::Button::ghost(t!("common-cancel"))).clicked() {
                self.saving = None;
                self.folder.clear();
            }
            Ok::<(), ShellError>(())
        })
        .inner?;
        if !self.files.is_empty() {
            ui.add_space(6.0);
            self.folders(ui, false);
        }
        Ok(())
    }

    fn list(
        &mut self,
        ui: &mut Ui,
        shell: &mut Shell,
        root: &Path,
        query: &str,
    ) -> Result<(), ShellError> {
        let refresh = ui
            .horizontal(|ui| {
                let refresh = ui
                    .add(ui::Button::icon("reset").tip(t!("library-refresh-presets")))
                    .clicked();
                if !self.files.is_empty() {
                    ui.vertical(|ui| self.folders(ui, true));
                }
                refresh
            })
            .inner;
        if refresh {
            self.refresh(root, shell);
            self.folder.clear();
        }
        if self.files.is_empty() {
            super::inspector::note(ui, t!("library-no-titles"));
            return Ok(());
        }
        ui.add_space(4.0);
        let query = query.trim().to_lowercase();
        let mut any = false;
        for (folder, name) in &self.files {
            if (!self.folder.is_empty() && self.folder != *folder)
                || !(name.to_lowercase().contains(&query) || folder.to_lowercase().contains(&query))
            {
                continue;
            }
            any = true;
            let file = location(root, folder, name)?;
            let active = self.selected.as_ref().is_some_and(|s| s.file == file);
            let label = if self.folder.is_empty() {
                format!("{folder} / {name}")
            } else {
                name.clone()
            };
            let short = super::middle_ellipsis(
                ui.ctx(),
                &label,
                &egui::FontId::proportional(tokens::TYPE_SIZE),
                ui.available_width() - 24.0,
            );
            let card = ui
                .add(
                    ui::Button::new(short)
                        .tip(label)
                        .on(active)
                        .full_width()
                        .min_size(Vec2::new(0.0, 32.0)),
                )
                .interact(egui::Sense::click_and_drag());
            if card.drag_started() {
                let item = if let Some(current) = self.selected.as_ref().filter(|s| s.file == file)
                {
                    current
                } else {
                    &select(file.clone())?
                };
                let length = duration(&item.length).ok_or_else(|| {
                    ShellError::Unavailable(t!("refusal-title-insert").to_owned())
                })?;
                card.dnd_set_drag_payload(Drag {
                    title: item.title.clone(),
                    length,
                    name: name.clone(),
                });
            }
            if card.clicked() {
                self.selected = if active {
                    None
                } else {
                    Some(select(file.clone())?)
                };
            }
            if let Some(item) = self.selected.as_mut().filter(|s| s.file == file) {
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(t!("inspector-duration"));
                    ui::Field::new(&mut item.length)
                        .width(90.0)
                        .unit(t!("library-seconds"))
                        .name(t!("inspector-duration"))
                        .show(ui);
                    if ui
                        .add(ui::Button::icon("reset").tip(t!("inspector-speed-reset")))
                        .clicked()
                    {
                        item.length = seconds(item.title.duration());
                    }
                    ui.label(
                        egui::RichText::new(t!(
                            "library-title-keys",
                            number = item.title.key_count()
                        ))
                        .color(tokens::MUTED),
                    );
                });
                ui.add_space(4.0);
                let length = duration(&item.length);
                let mut remove = false;
                ui.horizontal_wrapped(|ui| -> Result<(), ShellError> {
                    if item.deleting {
                        ui.label(t!("library-delete-title", name = name.clone()));
                        remove = ui.add(ui::Button::new(t!("action-delete"))).clicked();
                        if ui.add(ui::Button::ghost(t!("common-cancel"))).clicked() {
                            item.deleting = false;
                        }
                    } else {
                        if ui
                            .add_enabled(
                                length.is_some(),
                                ui::Button::primary(t!("library-insert-title")).with_icon("plus"),
                            )
                            .clicked()
                            && let Some(length) = length
                        {
                            shell.insert_title(&item.title, length)?;
                        }
                        if ui
                            .add(ui::Button::icon("delete").tip(t!("action-delete")))
                            .clicked()
                        {
                            item.deleting = true;
                        }
                    }
                    Ok(())
                })
                .inner?;
                super::inspector::note(ui, t!("library-title-timing"));
                if ui
                    .add(ui::Button::ghost(t!("common-show-folder")))
                    .clicked()
                {
                    crate::shell::reveal(&file)?;
                }
                if remove {
                    fs::remove_file(&file).map_err(file_error)?;
                    self.refresh(root, shell);
                    self.folder.clear();
                    return Ok(());
                }
                ui.add_space(10.0);
            }
        }
        if !any {
            super::inspector::note(ui, t!("library-none-text"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_file_names_and_durations_are_checked_before_insertion() {
        for rejected in [
            "", "..", ".hidden", "a/b", "a\\b", "nul", "LPT1", "end.", "x:y",
        ] {
            assert!(!valid(rejected), "{rejected}");
        }
        assert!(valid("Opening credits 2"));
        for rejected in ["", "0", "-3", "NaN", "inf", "1e300"] {
            assert!(duration(rejected).is_none());
        }
        assert_eq!(duration("1,25"), Some(Micros(1_250_000)));
        assert_eq!(
            duration(&seconds(Micros(3_456_789))),
            Some(Micros(3_456_789))
        );
    }
}
