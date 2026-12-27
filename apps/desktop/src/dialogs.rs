//! Native file dialogs.
//!
//! The blocking picker runs its own event loop. Opening it from the window
//! event makes the macOS backend try to handle a second event and abort.
//! These dialogs are sheets: the click only starts one, and a later frame
//! reads the path.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use cutlass_i18n::t;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Picker {
    OpenProject,
    Import,
    /// An SRT or LRC file to bring in as captions.
    Captions,
    /// A picture or Lottie file to keep as your own sticker.
    Sticker,
    SaveExport,
    SaveStill,
    SaveLog,
    SkillFolder,
    Lut,
    /// A font file to add, for the selected title.
    Font,
    Replace,
    Link,
    Cover,
    /// A file for a template slot by its place, or for the music with `None`.
    TemplateMedia(Option<usize>),
    /// Where to write a template's package file.
    ExportTemplate,
    /// A template package file to add.
    InstallTemplate,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Finished {
    pub(crate) picker: Picker,
    pub(crate) path: Option<PathBuf>,
}

struct Pending {
    picker: Picker,
    future: Pin<Box<dyn Future<Output = Option<PathBuf>>>>,
}

pub(crate) struct Dialogs {
    pending: Option<Pending>,
}

impl Dialogs {
    pub(crate) fn new() -> Self {
        Self { pending: None }
    }

    pub(crate) fn open_project(&mut self, parent: Option<&eframe::Frame>) {
        let dialog = dialog(parent);
        self.start(Picker::OpenProject, async move {
            dialog
                .pick_folder()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    pub(crate) fn skill_folder(&mut self, parent: Option<&eframe::Frame>) {
        let dialog = dialog(parent);
        self.start(Picker::SkillFolder, async move {
            dialog
                .pick_folder()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    pub(crate) fn lut(&mut self, parent: Option<&eframe::Frame>) {
        // i18n: not shown: the ending of a file's name.
        let endings = ["cube", "CUBE"];
        let dialog = dialog(parent).add_filter(t!("dialog-lut-files"), &endings);
        self.start(Picker::Lut, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    pub(crate) fn font(&mut self, parent: Option<&eframe::Frame>) {
        // i18n: not shown: the endings of files' names.
        let endings = ["ttf", "otf", "ttc", "TTF", "OTF", "TTC"];
        let dialog = dialog(parent).add_filter(t!("dialog-font-files"), &endings);
        self.start(Picker::Font, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    pub(crate) fn replace(&mut self, parent: Option<&eframe::Frame>) {
        let dialog = dialog(parent);
        self.start(Picker::Replace, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    /// Ask where the selected clip's missing file is now.
    pub(crate) fn link(&mut self, parent: Option<&eframe::Frame>) {
        let dialog = dialog(parent);
        self.start(Picker::Link, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    /// A picture to make the project's cover.
    pub(crate) fn cover(&mut self, parent: Option<&eframe::Frame>) {
        let dialog = dialog(parent).add_filter(
            t!("dialog-picture-files"),
            &[
                // i18n: not shown: the endings of files' names.
                "png", "jpg", "jpeg", "webp", "gif", "PNG", "JPG", "JPEG", "WEBP", "GIF",
            ],
        );
        self.start(Picker::Cover, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    /// A photo or video for template slot `index`, or a sound for the
    /// template's music with `None`.
    pub(crate) fn template_media(&mut self, parent: Option<&eframe::Frame>, index: Option<usize>) {
        let dialog = dialog(parent);
        self.start(Picker::TemplateMedia(index), async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    /// Ask where to write a template's package, offering `name`.
    pub(crate) fn export_template(&mut self, parent: Option<&eframe::Frame>, name: &str) {
        let stem = if name.trim().is_empty() {
            t!("dialog-template-name")
        } else {
            name.trim()
        };
        let extension = cutlass_store::BUNDLE_EXTENSION;
        let dialog = dialog(parent)
            .set_file_name(format!("{stem}.{extension}"))
            .add_filter(t!("dialog-template-files"), &[extension]);
        self.start(Picker::ExportTemplate, async move {
            dialog
                .save_file()
                .await
                .map(|file| new_with_extension(file.path(), extension))
        });
    }

    /// Ask for a template package to add.
    pub(crate) fn install_template(&mut self, parent: Option<&eframe::Frame>) {
        let dialog = dialog(parent).add_filter(
            t!("dialog-template-files"),
            &[cutlass_store::BUNDLE_EXTENSION],
        );
        self.start(Picker::InstallTemplate, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    pub(crate) fn import(&mut self, parent: Option<&eframe::Frame>) {
        let dialog = dialog(parent);
        self.start(Picker::Import, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    pub(crate) fn captions(&mut self, parent: Option<&eframe::Frame>) {
        // i18n: not shown: the endings of files' names.
        let endings = ["srt", "lrc", "SRT", "LRC"];
        let dialog = dialog(parent).add_filter(t!("dialog-caption-files"), &endings);
        self.start(Picker::Captions, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    pub(crate) fn sticker(&mut self, parent: Option<&eframe::Frame>) {
        let mut kinds: Vec<String> = cutlass_stickers::OWN_EXTENSIONS
            .iter()
            .map(|kind| (*kind).to_owned())
            .collect();
        kinds.extend(kinds.clone().iter().map(|kind| kind.to_uppercase()));
        let dialog = dialog(parent).add_filter(t!("dialog-sticker-files"), &kinds);
        self.start(Picker::Sticker, async move {
            dialog
                .pick_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    /// Ask where to write the export, offering `name` with `extension`. A
    /// chosen name without the extension gets it.
    pub(crate) fn save_export(
        &mut self,
        parent: Option<&eframe::Frame>,
        name: &str,
        extension: &str,
    ) {
        let stem = if name.trim().is_empty() {
            t!("dialog-export-name")
        } else {
            name.trim()
        };
        let dialog = dialog(parent)
            .set_file_name(format!("{stem}.{extension}"))
            .add_filter(extension.to_uppercase(), &[extension]);
        let extension = extension.to_owned();
        self.start(Picker::SaveExport, async move {
            dialog
                .save_file()
                .await
                .map(|file| with_extension(file.path(), &extension))
        });
    }

    /// Ask where to save a still, as PNG, JPEG or WebP. A name with none
    /// of those endings is saved as PNG.
    pub(crate) fn save_still(&mut self, parent: Option<&eframe::Frame>, name: &str) {
        let stem = if name.trim().is_empty() {
            t!("dialog-still-name")
        } else {
            name.trim()
        };
        let dialog = dialog(parent)
            .set_file_name(format!("{stem}.png"))
            // i18n: not shown: a file format, the same in every language.
            .add_filter("PNG", &["png"])
            // i18n: not shown: a file format, the same in every language.
            .add_filter("JPEG", &["jpg", "jpeg"])
            // i18n: not shown: a file format, the same in every language.
            .add_filter("WebP", &["webp"]);
        self.start(Picker::SaveStill, async move {
            dialog.save_file().await.map(|file| {
                let path = file.path();
                let known = path.extension().is_some_and(|typed| {
                    ["png", "jpg", "jpeg", "webp"]
                        .iter()
                        .any(|known| typed.eq_ignore_ascii_case(known))
                });
                if known {
                    path.to_path_buf()
                } else {
                    new_with_extension(path, "png")
                }
            })
        });
    }

    /// Ask where to write a copy of the log, as text.
    pub(crate) fn save_log(&mut self, parent: Option<&eframe::Frame>) {
        let dialog = dialog(parent)
            .set_file_name(format!("{}.txt", t!("dialog-log-name")))
            .add_filter(t!("dialog-text-files"), &["txt", "log"]);
        self.start(Picker::SaveLog, async move {
            dialog
                .save_file()
                .await
                .map(|file| file.path().to_path_buf())
        });
    }

    pub(crate) fn poll(&mut self, ctx: &egui::Context) -> Option<Finished> {
        let mut pending = self.pending.take()?;
        let waker = std::task::Waker::noop();
        let mut task = Context::from_waker(waker);
        match pending.future.as_mut().poll(&mut task) {
            Poll::Pending => {
                ctx.request_repaint_after(Duration::from_millis(100));
                self.pending = Some(pending);
                None
            }
            Poll::Ready(path) => Some(Finished {
                picker: pending.picker,
                path,
            }),
        }
    }

    fn start(&mut self, picker: Picker, future: impl Future<Output = Option<PathBuf>> + 'static) {
        if self.pending.is_some() {
            return;
        }
        self.pending = Some(Pending {
            picker,
            future: Box::pin(future),
        });
    }

    #[cfg(test)]
    pub(crate) fn finish_for_test(&mut self, picker: Picker, path: Option<PathBuf>) {
        self.start(picker, std::future::ready(path));
    }
}

/// [`with_extension`] for a file written without asking again. The dialog
/// asked about the name as it was typed; when the extension was added here
/// and that file is there already, it stays, and the new one is numbered.
fn new_with_extension(path: &std::path::Path, extension: &str) -> PathBuf {
    let named = with_extension(path, extension);
    if named == path || !cutlass_files::is_taken(&named) {
        return named;
    }
    (2_u32..)
        .map(|number| {
            let mut typed = path.as_os_str().to_owned();
            typed.push(format!(" {number}.{extension}"));
            PathBuf::from(typed)
        })
        .find(|numbered| !cutlass_files::is_taken(numbered))
        .unwrap_or(named)
}

/// `path`, ending in `.extension` whatever case it was typed in.
fn with_extension(path: &std::path::Path, extension: &str) -> PathBuf {
    let has = path
        .extension()
        .is_some_and(|typed| typed.eq_ignore_ascii_case(extension));
    if has {
        path.to_path_buf()
    } else {
        let mut named = path.as_os_str().to_owned();
        named.push(".");
        named.push(extension);
        named.into()
    }
}

/// Ask, as the app ends, whether to try a failed save once more. The
/// window is gone by now, so the system's own box asks.
pub(crate) fn save_again(reason: &str) -> bool {
    let again = t!("dialog-save-again");
    let answer = rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Warning)
        .set_title(t!("dialog-save-failed"))
        .set_description(format!("{}\n\n{reason}", t!("dialog-save-failed-note")))
        .set_buttons(rfd::MessageButtons::OkCancelCustom(
            again.to_owned(),
            t!("dialog-quit-unsaved").to_owned(),
        ))
        .show();
    match answer {
        rfd::MessageDialogResult::Ok => true,
        rfd::MessageDialogResult::Custom(chosen) => chosen == again,
        _ => false,
    }
}

fn dialog(parent: Option<&eframe::Frame>) -> rfd::AsyncFileDialog {
    match parent {
        Some(parent) => rfd::AsyncFileDialog::new().set_parent(parent),
        None => rfd::AsyncFileDialog::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_the_dialog_did_not_ask_about_never_covers_a_file() {
        let dir = std::env::temp_dir().join(format!("cutlass-dialogs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let typed = dir.join("photo");
        assert_eq!(new_with_extension(&typed, "png"), dir.join("photo.png"));
        std::fs::write(dir.join("photo.png"), b"mine").unwrap();
        assert_eq!(new_with_extension(&typed, "png"), dir.join("photo 2.png"));
        std::fs::write(dir.join("photo 2.png"), b"mine").unwrap();
        assert_eq!(new_with_extension(&typed, "png"), dir.join("photo 3.png"));
        // Typed whole, the dialog asked whether to replace it.
        let whole = dir.join("photo.png");
        assert_eq!(new_with_extension(&whole, "png"), whole);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chosen_export_name_gets_its_extension_once() {
        assert_eq!(
            with_extension(std::path::Path::new("/films/cut"), "mp4"),
            PathBuf::from("/films/cut.mp4")
        );
        assert_eq!(
            with_extension(std::path::Path::new("/films/cut.MP4"), "mp4"),
            PathBuf::from("/films/cut.MP4")
        );
        assert_eq!(
            with_extension(std::path::Path::new("/films/cut.v2"), "mp4"),
            PathBuf::from("/films/cut.v2.mp4")
        );
    }

    #[test]
    fn a_ready_picker_returns_its_path_once() {
        let mut dialogs = Dialogs::new();
        let ctx = egui::Context::default();
        dialogs.finish_for_test(Picker::Import, Some(PathBuf::from("clip.png")));
        dialogs.finish_for_test(Picker::OpenProject, Some(PathBuf::from("other")));
        let finished = dialogs.poll(&ctx).expect("ready");
        assert_eq!(finished.picker, Picker::Import);
        assert_eq!(finished.path, Some(PathBuf::from("clip.png")));
        assert!(dialogs.poll(&ctx).is_none());
    }

    #[test]
    fn a_cancelled_picker_returns_no_path() {
        let mut dialogs = Dialogs::new();
        dialogs.finish_for_test(Picker::Import, None);
        let finished = dialogs.poll(&egui::Context::default()).expect("ready");
        assert_eq!(finished.path, None);
    }
}
