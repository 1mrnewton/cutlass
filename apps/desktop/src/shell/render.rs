//! Render: draw the selected clips' stretch of the timeline ahead into a
//! movie, so the preview plays that one file there.
//!
//! Preview renders at a small size, Full at the canvas's own. A render
//! stands for the project as it was drawn: an edit leaves it behind, and
//! an undo back to the same project finds it again, as do later runs while
//! the file stays in the cache, which is held to a size. The sound still
//! comes from the timeline, and export never reads a render.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cutlass_model::{Micros, TimeRange};
use cutlass_playback::FrameCache;
use cutlass_session::Session;

use super::render_space::{RENDER_BYTES, touch};
use super::{ExportSpan, Shell, ShellError, export_failure};

/// One render the preview can play.
pub(crate) struct Rendered {
    key: u64,
    range: TimeRange,
    side: u32,
    pub(crate) session: Session,
}

impl Rendered {
    /// Its file is still in the cache.
    fn is_there(&self) -> bool {
        let movies = &self.session.draft().materials.videos;
        movies
            .first()
            .is_some_and(|movie| Path::new(&movie.path).is_file())
    }
}

/// The renders and what playing them needs.
pub(crate) struct Renders {
    folder: PathBuf,
    /// The most the folder keeps, in bytes.
    budget: u64,
    list: Vec<Rendered>,
    /// Pictures of the renders, apart from the timeline's.
    pub(crate) cache: RefCell<FrameCache>,
    /// The key of the draft last asked about: its id, revision and key.
    memo: RefCell<Option<(String, u64, u64)>>,
}

impl Renders {
    pub(crate) fn new(folder: PathBuf) -> Self {
        Self {
            folder,
            // A test that sets no folder of its own must not empty the
            // person's.
            budget: if cfg!(test) { u64::MAX } else { RENDER_BYTES },
            list: Vec::new(),
            cache: RefCell::new(FrameCache::new()),
            memo: RefCell::new(None),
        }
    }

    /// Forget the renders and close the ones open. Their files stay.
    pub(crate) fn forget(&mut self) {
        self.list.clear();
        self.cache.borrow_mut().clear();
        self.memo.borrow_mut().take();
    }

    pub(super) fn budget(&self) -> u64 {
        self.budget
    }

    /// Forget the renders whose files are gone.
    pub(super) fn forget_gone(&mut self) {
        self.list.retain(Rendered::is_there);
    }

    /// The render of the draft keyed `key` the preview plays at `time`.
    pub(crate) fn at(&self, key: u64, time: Micros) -> Option<&Rendered> {
        self.list
            .iter()
            .filter(|render| render.key == key)
            .filter(|render| {
                let start = render.range.start.0;
                (start..start + render.range.duration.0).contains(&time.0)
            })
            .filter(|render| render.is_there())
            .max_by_key(|render| render.side)
    }

    /// The renders kept for a draft with `key`, read from the folder.
    fn found(&self, key: u64, draft: &cutlass_model::Draft) -> Vec<Rendered> {
        let Ok(entries) = std::fs::read_dir(&self.folder) else {
            return Vec::new();
        };
        entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().into_string().ok()?;
                let (found, range, side) = cutlass_export::read_render_name(&name)?;
                (found == key).then(|| {
                    touch(&entry.path());
                    rendered(draft, &entry.path(), key, range, side)
                })
            })
            .collect()
    }
}

fn rendered(
    draft: &cutlass_model::Draft,
    path: &Path,
    key: u64,
    range: TimeRange,
    side: u32,
) -> Rendered {
    Rendered {
        key,
        session: Session::open(cutlass_export::stand_in(draft, path, &range, key)),
        range,
        side,
    }
}

/// Take away a file drawn ahead that is not to be played.
pub(super) fn drop_file(path: &Path) {
    if let Err(error) = std::fs::remove_file(path) {
        cutlass_logger::warn!("{} was not removed: {error}", path.display());
    }
}

impl Shell {
    /// The key of the project as the window shows it now.
    pub(super) fn render_key_now(&self) -> Option<u64> {
        let session = self.session.as_ref()?;
        let draft = session.draft();
        let id = draft.id.to_string();
        let revision = session.revision();
        let mut memo = self.renders.memo.borrow_mut();
        if let Some((seen, at, key)) = memo.as_ref()
            && *seen == id
            && *at == revision
        {
            return Some(*key);
        }
        let key = cutlass_export::render_key(draft);
        *memo = Some((id, revision, key));
        Some(key)
    }

    /// The render the preview plays at `time`, when one stands for the
    /// project as it is and its file is still there. A full render wins.
    pub(crate) fn rendered_at(&self, time: Micros) -> Option<&Rendered> {
        if self.renders.list.is_empty() {
            return None;
        }
        self.renders.at(self.render_key_now()?, time)
    }

    /// Whether one render plays from `from` to `until`, so that nothing of
    /// the timeline itself is drawn there.
    pub(super) fn rendered_through(&self, from: Micros, until: Micros) -> bool {
        self.rendered_at(from).is_some_and(|render| {
            render.range.start.0.saturating_add(render.range.duration.0) >= until.0
        })
    }

    /// The key [`Renders::at`] takes, without asking when there is no render.
    pub(crate) fn render_key_if_any(&self) -> Option<u64> {
        if self.renders.list.is_empty() {
            None
        } else {
            self.render_key_now()
        }
    }

    /// The stretches of the timeline a render stands for now, start and
    /// end, for the ruler.
    #[must_use]
    pub fn rendered_spans(&self) -> Vec<(Micros, Micros)> {
        let Some(key) = self.render_key_if_any() else {
            return Vec::new();
        };
        self.renders
            .list
            .iter()
            .filter(|render| render.key == key)
            .map(|render| {
                let start = render.range.start;
                (start, Micros(start.0 + render.range.duration.0))
            })
            .collect()
    }

    /// Look in the cache for renders of the project as it opened.
    pub(super) fn find_renders(&mut self) {
        self.renders.forget();
        let (Some(key), Some(draft)) = (self.render_key_now(), self.draft()) else {
            return;
        };
        let found = self.renders.found(key, draft);
        self.renders.list = found;
        self.prune_renders();
    }

    /// Render the selected clips' stretch: at a small size for `full`
    /// false, at the canvas's own for true. It runs as a job; a render
    /// already in the cache is taken at once.
    pub fn render_selected(&mut self, full: bool) -> Result<(), ShellError> {
        let draft = self.session_draft()?.clone();
        let range = self.export_range(&draft, ExportSpan::Selected)?;
        let canvas = (draft.canvas_config.width, draft.canvas_config.height);
        let side = cutlass_export::render_side(canvas.0, canvas.1, full);
        let key = self.render_key_now().ok_or(ShellError::NoProject)?;
        let path = self
            .renders
            .folder
            .join(cutlass_export::render_name(key, &range, side));
        if path.is_file() {
            touch(&path);
            self.keep_render(rendered(&draft, &path, key, range, side));
            self.set_notice("Rendered".to_owned());
            return Ok(());
        }
        let request = cutlass_export::render_request(&draft, range.clone(), side);
        cutlass_export::validate(&request).map_err(export_failure)?;
        let size = cutlass_export::output_size(canvas.0, canvas.1, side).map_err(export_failure)?;
        let (width, height) = cutlass_export::coded_size(request.codec, size);
        let params = cutlass_decode::CodecParams::with_format(
            request.codec,
            width,
            height,
            cutlass_decode::PixelFormat::Rgba8,
        );
        if let Err(error) = self.encoders.open(&params) {
            return Err(ShellError::CodecDeclined(error.to_string()));
        }
        let models = self.models_ahead(&draft, &range)?;
        std::fs::create_dir_all(&self.renders.folder)
            .map_err(|error| ShellError::Io(error.to_string()))?;
        let root = self.path.clone();
        let readers = self.readers.clone();
        let encoders = self.encoders.clone();
        let fonts = Arc::clone(&self.face);
        let gpu = self.gpu.as_ref().map(|preview| {
            let renderer = preview.renderer();
            (renderer.device().clone(), renderer.queue().clone())
        });
        self.start_job("Render", move |progress| {
            let renderer = gpu.map(|(device, queue)| cutlass_render::Renderer::new(device, queue));
            progress.stage("Rendering");
            let mut report = |done: u64, total: u64| {
                if total > 0 {
                    progress.fraction(done as f32 / total as f32);
                }
                !progress.cancelled()
            };
            let sources = cutlass_export::MovieSources {
                draft: &draft,
                root: root.as_deref(),
                readers: &readers,
                fonts: &*fonts,
                renderer: renderer.as_ref(),
                encoders: &encoders,
            };
            let written = models.read().and_then(|()| {
                cutlass_export::write_movie(&sources, &request, &path, &mut report)
                    .map_err(|error| export_failure(error.without_kept()))?;
                models.check().inspect_err(|_| drop_file(&path))
            });
            Box::new(move |shell: &mut Shell| {
                written?;
                shell.keep_render(rendered(&draft, &path, key, range, side));
                shell.prune_renders();
                shell.set_notice("Rendered".to_owned());
                Ok(())
            })
        })
    }

    /// Keep `render`, in place of one of the same stretch and size.
    fn keep_render(&mut self, render: Rendered) {
        self.renders.list.retain(|kept| {
            !(kept.key == render.key && kept.range == render.range && kept.side == render.side)
        });
        self.renders.list.push(render);
        self.renders.cache.borrow_mut().clear();
    }

    /// The folder renders and pre-processed clips are kept in.
    pub(crate) fn renders_folder(&self) -> PathBuf {
        self.renders.folder.clone()
    }

    #[cfg(test)]
    pub(crate) fn set_renders_folder(&mut self, folder: PathBuf) {
        self.renders = Renders::new(folder);
        self.precompiled.forget();
    }

    #[cfg(test)]
    pub(super) fn set_renders_budget(&mut self, bytes: u64) {
        self.renders.budget = bytes;
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Micros, SegmentId, TimeRange};

    use crate::shell::tests::{Temp, land_job, movie_project, movie_project_sized, shell};

    /// A preview render of a 16:9 canvas is 853 wide before the codec's
    /// even edges, which the encoder check refused.
    #[test]
    fn a_preview_render_of_a_16_to_9_canvas_lands() {
        let temp = Temp::new();
        movie_project_sized(&temp.path, 64, 36);
        let mut desktop = shell();
        desktop.set_renders_folder(temp.path.join("renders"));
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("two")));
        desktop.render_selected(false).unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Rendered");
        assert_eq!(desktop.rendered_spans().len(), 1);
    }

    /// Every frame of a drag is a new revision, so a key worked out here
    /// writes the whole project as JSON each frame, for nothing.
    #[test]
    fn a_project_with_no_render_is_not_keyed_for_the_ruler() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let mut desktop = shell();
        desktop.set_renders_folder(temp.path.join("renders"));
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("two")));
        desktop.remove_selected().unwrap();
        let keyed = |desktop: &crate::shell::Shell| {
            let revision = desktop.session.as_ref().unwrap().revision();
            let memo = desktop.renders.memo.borrow();
            memo.as_ref().is_some_and(|(_, at, _)| *at == revision)
        };
        assert!(!keyed(&desktop), "nothing has asked yet");
        assert!(desktop.rendered_spans().is_empty());
        assert!(!keyed(&desktop), "the ruler asked with nothing to show");
    }

    #[test]
    fn a_render_plays_in_the_preview_until_an_edit_and_comes_back_on_undo() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let renders = temp.path.join("renders");
        let mut desktop = shell();
        desktop.set_renders_folder(renders.clone());
        desktop.open_folder(&temp.path).unwrap();
        assert!(
            desktop.render_selected(false).is_err(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("two")));
        desktop.render_selected(false).unwrap();
        assert_eq!(
            desktop.job().map(|job| job.label),
            Some("Render".to_owned())
        );
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Rendered");
        let files: Vec<_> = std::fs::read_dir(&renders).unwrap().collect();
        assert_eq!(files.len(), 1);
        let spans = desktop.rendered_spans();
        assert_eq!(spans.len(), 1);
        let (start, end) = spans[0];
        let inside = Micros((start.0 + end.0) / 2);
        assert!(desktop.rendered_at(inside).is_some());
        assert!(desktop.rendered_at(Micros(end.0 + 1)).is_none());
        desktop.seek(inside);
        let shown = desktop.preview_bytes().unwrap();
        // Off the render, the same moment drawn live looks the same.
        let path = desktop
            .rendered_at(inside)
            .unwrap()
            .session
            .draft()
            .materials
            .videos[0]
            .path
            .clone();
        let kept = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(desktop.rendered_at(inside).is_none());
        let live = desktop.preview_bytes().unwrap();
        std::fs::write(&path, kept).unwrap();
        assert_eq!((shown.width, shown.height), (live.width, live.height));
        let apart: u64 = shown
            .rgba
            .iter()
            .zip(&live.rgba)
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        assert!(apart / (live.rgba.len() as u64) < 12, "{apart}");
        assert_ne!(shown.rgba, live.rgba, "the render is a coded movie");

        // An edit leaves it behind; undo finds it again.
        desktop.select(Some(SegmentId::new("two")));
        desktop.remove_selected().unwrap();
        assert!(desktop.rendered_spans().is_empty());
        desktop.undo().unwrap();
        assert_eq!(desktop.rendered_spans().len(), 1);

        // A later run finds it in the cache.
        drop(desktop);
        let mut again = shell();
        again.set_renders_folder(renders);
        again.open_folder(&temp.path).unwrap();
        assert_eq!(again.rendered_spans(), spans);
        again.select(Some(SegmentId::new("two")));
        again.render_selected(false).unwrap();
        assert!(again.job().is_none(), "a kept render is taken at once");
    }

    /// The models under a render were read, and sent to the GPU, for a
    /// picture nobody draws.
    #[test]
    fn nothing_is_read_ahead_where_a_render_plays_until_its_end() {
        let temp = Temp::new();
        let mut desktop = crate::shell::model3d::tests::open(&temp);
        let car = temp.path.join("car.glb").canonicalize().unwrap();
        let asked =
            || cutlass_eval::model_reading(&car) || cutlass_eval::held_model(&car).is_some();
        let movie = temp.path.join("render.mov");
        std::fs::write(&movie, b"a movie").unwrap();
        let key = desktop.render_key_now().unwrap();
        let draft = desktop.draft().unwrap().clone();
        let end = desktop.cut_duration().0;
        let render = |length| super::rendered(&draft, &movie, key, TimeRange::new(0, length), 480);
        desktop.playing = true;
        desktop.keep_render(render(end));
        desktop.preroll();
        assert!(!asked());
        // One that ends sooner is played on from by the timeline.
        desktop.renders.list.clear();
        desktop.keep_render(render(end / 2));
        desktop.preroll();
        assert!(asked());
    }
}
