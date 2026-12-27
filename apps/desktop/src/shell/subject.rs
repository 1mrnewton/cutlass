//! The people a body effect lights, found as each frame is drawn by
//! PP-HumanSeg v2 Lite, with no matte made ahead.
//!
//! [`install`] hands the preview and export a finder once, at start. The
//! app's package carries the model; a copy in the `Models` folder is used
//! first, and a debug build also finds the checkout's `local-files` one. A clip with a body effect and no Remove BG
//! of its own then needs no "Finding the person" job: its subject is found
//! from each picture as it is drawn, in about 8 ms on the GPU. The model
//! loads on a thread of its own: until it is ready the preview draws a body
//! effect plain and draws again, and export waits for it. Without the
//! model, that job makes the subject's matte as before.
//!
//! The model takes over 100 MB, and most projects have no body effect, so
//! it waits to be wanted: by a project found to have one ([`expect`]), or
//! by the first frame that asks for a subject.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

use cutlass_vision::{HumanSeg, Image, Matter};

use super::Shell;

/// The folder in `Models` holding the model.
pub(super) const LIVE_FOLDER: &str = "humanseg";

/// The finder [`install`] handed over.
static INSTALLED: OnceLock<Arc<Finder>> = OnceLock::new();

/// Whether body-effect subjects are found as they are drawn, so none needs
/// a job.
pub(super) fn live() -> bool {
    INSTALLED.get().is_some()
}

/// Start loading the model if it is not yet, as the open project has a body
/// effect: it is then ready by the time the playhead gets there.
pub(super) fn expect() {
    if let Some(finder) = INSTALLED.get() {
        finder.begin();
    }
}

/// Hand the preview and export the finder, when the model is on this
/// machine. Call it once, at start, after the GPU check has started.
pub fn install() {
    let Some(dir) = live_model_dir() else {
        cutlass_logger::warn!("body effects find no one as frames draw: the model is not here");
        return;
    };
    let finder = Arc::new(Finder::new(Box::new(move || load(&dir))));
    if INSTALLED.set(finder.clone()).is_ok() {
        cutlass_eval::set_subject_finder(Some(finder));
    }
}

/// The folder holding the model: the `Models` folder's, the package's, or
/// in a debug build the checkout's `local-files` copy.
pub(super) fn live_model_dir() -> Option<PathBuf> {
    let installed = Shell::home().models().join(LIVE_FOLDER);
    let bundled = super::bundled::bundled_folder(LIVE_FOLDER);
    #[cfg(debug_assertions)]
    let checkout = Some(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/models")
            .join(LIVE_FOLDER),
    );
    #[cfg(not(debug_assertions))]
    let checkout = None;
    [Some(installed), bundled, checkout]
        .into_iter()
        .flatten()
        .find(|dir| HumanSeg::present(dir))
}

/// Finds the people in a frame of this width, height and RGB, as
/// [`cutlass_eval::SubjectFinder::find`] does.
type Find = Box<dyn FnMut(u32, u32, &[u8]) -> Option<Vec<u8>> + Send>;
/// Loads the model; `None` when it would not load.
type Load = Box<dyn FnOnce() -> Option<Find> + Send>;

enum Loaded {
    /// Nothing has wanted it yet.
    Waiting(Load),
    Loading,
    Ready(Find),
    /// It would not load: said once in the log.
    Failed,
}

struct Finder {
    model: Arc<Model>,
}

struct Model {
    loaded: Mutex<Loaded>,
    /// Told when the model has loaded or failed to.
    landed: Condvar,
}

impl Model {
    fn lock(&self) -> MutexGuard<'_, Loaded> {
        self.loaded.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn land(&self, loaded: Loaded) {
        *self.lock() = loaded;
        self.landed.notify_all();
    }
}

impl Finder {
    fn new(load: Load) -> Self {
        Self {
            model: Arc::new(Model {
                loaded: Mutex::new(Loaded::Waiting(load)),
                landed: Condvar::new(),
            }),
        }
    }

    /// Start loading the model on a thread of its own, the first time.
    fn begin(&self) {
        let load = {
            let mut loaded = self.model.lock();
            match std::mem::replace(&mut *loaded, Loaded::Loading) {
                Loaded::Waiting(load) => load,
                begun => {
                    *loaded = begun;
                    return;
                }
            }
        };
        let model = self.model.clone();
        let started = std::thread::Builder::new()
            .name("subject-model".into())
            .spawn(move || model.land(load().map_or(Loaded::Failed, Loaded::Ready)));
        if started.is_err() {
            cutlass_logger::warn!("body effects find no one: the model could not start loading");
            self.model.land(Loaded::Failed);
        }
    }
}

/// Load the model from `dir`, on the GPU once the GPU check allows it, and
/// find the people in one frame so it is warm before a clip is drawn.
fn load(dir: &Path) -> Option<Find> {
    let compute = crate::gpu_trust::compute();
    let started = Instant::now();
    let loaded = HumanSeg::load(dir, compute).and_then(|mut model| {
        let (width, height) = (WARM_SIZE.0, WARM_SIZE.1);
        let rgb = vec![128; width as usize * height as usize * 3];
        model.matte(&Image {
            width,
            height,
            rgb: &rgb,
        })?;
        Ok(model)
    });
    match loaded {
        Ok(mut model) => {
            cutlass_logger::info!(
                "body effects find people as frames draw ({compute:?}, ready in {:?}, from {})",
                started.elapsed(),
                dir.display()
            );
            Some(Box::new(move |width, height, rgb| {
                let matte = model.matte(&Image { width, height, rgb }).ok()?;
                Some(matte.alpha)
            }))
        }
        Err(error) => {
            cutlass_logger::warn!("body effects find no one: {error}");
            None
        }
    }
}

/// The frame the model is first run on: a 16:9 frame as it is read.
const WARM_SIZE: (u32, u32) = (448, 256);

impl cutlass_eval::SubjectFinder for Finder {
    fn find(&self, width: u32, height: u32, rgb: &[u8]) -> Option<Vec<u8>> {
        self.begin();
        let mut loaded = self
            .model
            .landed
            .wait_while(self.model.lock(), |loaded| {
                matches!(loaded, Loaded::Loading)
            })
            .unwrap_or_else(PoisonError::into_inner);
        let Loaded::Ready(find) = &mut *loaded else {
            return None;
        };
        find(width, height, rgb)
    }

    /// The preview asks this for each frame with a body effect, so the
    /// first one starts the load.
    fn ready(&self) -> bool {
        self.begin();
        !matches!(*self.model.lock(), Loaded::Loading)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;

    use cutlass_eval::SubjectFinder;

    use super::*;

    /// A finder whose model says every pixel is a person, how many times it
    /// was loaded, and what lets each load end.
    fn finder(loads: bool) -> (Finder, Arc<AtomicUsize>, mpsc::Sender<()>) {
        let count = Arc::new(AtomicUsize::new(0));
        let (go, wait) = mpsc::channel();
        let counted = count.clone();
        let finder = Finder::new(Box::new(move || {
            counted.fetch_add(1, Ordering::SeqCst);
            let _ = wait.recv();
            let every: Find =
                Box::new(|width, height, _| Some(vec![255; width as usize * height as usize]));
            loads.then_some(every)
        }));
        (finder, count, go)
    }

    #[test]
    fn the_model_loads_once_and_only_when_a_frame_wants_it() {
        let (finder, count, go) = finder(true);
        assert!(matches!(*finder.model.lock(), Loaded::Waiting(_)));
        assert_eq!(count.load(Ordering::SeqCst), 0);
        // The preview is told to draw again, and does not wait.
        assert!(!finder.ready());
        assert!(!finder.ready());
        go.send(()).unwrap();
        // Export waits for the load the preview began.
        assert_eq!(finder.find(2, 1, &[0; 6]), Some(vec![255; 2]));
        assert!(finder.ready());
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn an_export_begins_the_load_itself_and_a_failed_one_is_not_tried_again() {
        let (finder, count, go) = finder(false);
        go.send(()).unwrap();
        assert_eq!(finder.find(1, 1, &[0; 3]), None);
        assert_eq!(finder.find(1, 1, &[0; 3]), None);
        assert!(finder.ready(), "nothing more to wait for");
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }
}
