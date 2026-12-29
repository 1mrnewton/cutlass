//! The picture on a project's card at home, drawn by
//! [`cutlass_export::write_card`] so a phone shows the same card. A card's
//! picture is drawn again on its own thread whenever the project was saved
//! after it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant, SystemTime};

use super::Shell;

/// The projects home's pictures, drawn one after another on their own
/// thread.
pub(crate) struct ProjectPictures {
    ask: Sender<PathBuf>,
    landed: Receiver<PathBuf>,
    /// Each project asked for, with its draft's time when it was asked, so
    /// a project is drawn once for each save.
    asked: HashMap<PathBuf, SystemTime>,
    /// Those asked for that have not landed yet, in order.
    waiting: Vec<PathBuf>,
}

impl Shell {
    /// The file of `project`'s card picture, when there is one, and whether
    /// a picture is still being drawn. When the project was saved after its
    /// picture was drawn, or it has none, it is drawn again on its own
    /// thread, and the old one is given until the new one lands.
    pub fn project_thumbnail(&mut self, project: &Path) -> (Option<PathBuf>, bool) {
        let file = cutlass_export::card_file(project);
        if self.project_pictures.is_none() {
            self.project_pictures = self.start_project_pictures();
        }
        let Some(thumbnails) = self.project_pictures.as_mut() else {
            return (file.is_file().then_some(file), false);
        };
        while let Ok(landed) = thumbnails.landed.try_recv() {
            thumbnails.waiting.retain(|waiting| *waiting != landed);
        }
        if let Some(saved) = cutlass_store::saved_at(project) {
            let stale = modified(&file).is_none_or(|drawn| drawn < saved);
            if stale
                && thumbnails.asked.get(project) != Some(&saved)
                && thumbnails.ask.send(project.to_path_buf()).is_ok()
            {
                thumbnails.asked.insert(project.to_path_buf(), saved);
                thumbnails.waiting.push(project.to_path_buf());
            }
        }
        (
            file.is_file().then_some(file),
            !thumbnails.waiting.is_empty(),
        )
    }

    /// Wait at most `limit` for `project`'s card picture, if it is being
    /// drawn. Its files are open while it is, and on Windows a folder with
    /// an open file in it cannot be moved.
    pub(super) fn wait_for_project_picture(&mut self, project: &Path, limit: Duration) {
        let Some(thumbnails) = self.project_pictures.as_mut() else {
            return;
        };
        let until = Instant::now() + limit;
        while thumbnails.waiting.iter().any(|waiting| waiting == project) {
            let left = until.saturating_duration_since(Instant::now());
            let Ok(landed) = thumbnails.landed.recv_timeout(left) else {
                return;
            };
            thumbnails.waiting.retain(|waiting| *waiting != landed);
        }
    }

    /// The frames of the template at `template`'s moving preview, in order,
    /// once its card picture has been drawn with them.
    pub fn template_preview(template: &Path) -> Vec<PathBuf> {
        cutlass_export::template_preview(template)
    }

    fn start_project_pictures(&self) -> Option<ProjectPictures> {
        let readers = self.readers.clone();
        let encoders = self.encoders.clone();
        let fonts = Arc::clone(&self.face);
        let gpu = self.gpu.as_ref().map(|preview| {
            let renderer = preview.renderer();
            (renderer.device().clone(), renderer.queue().clone())
        });
        let (ask, asks) = mpsc::channel::<PathBuf>();
        let (send, landed) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("project thumbnails".to_owned())
            .spawn(move || {
                let renderer =
                    gpu.map(|(device, queue)| cutlass_render::Renderer::new(device, queue));
                while let Ok(project) = asks.recv() {
                    let drawn = cutlass_export::write_card(
                        &project,
                        &readers,
                        &encoders,
                        &*fonts,
                        renderer.as_ref(),
                    );
                    if let Err(error) = drawn {
                        cutlass_logger::warn!("project picture for {}: {error}", project.display());
                    }
                    if send.send(project).is_err() {
                        return;
                    }
                }
            });
        if let Err(error) = spawned {
            cutlass_logger::warn!("project pictures did not start: {error}");
            return None;
        }
        Some(ProjectPictures {
            ask,
            landed,
            asked: HashMap::new(),
            waiting: Vec::new(),
        })
    }
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}

#[cfg(test)]
mod tests;
