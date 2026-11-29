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

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Instant;

use cutlass_vision::{HumanSeg, Image, Matter};

use super::Shell;

/// The folder in `Models` holding the model.
pub(super) const LIVE_FOLDER: &str = "humanseg";

/// Whether [`install`] handed the finder over.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Whether body-effect subjects are found as they are drawn, so none needs
/// a job.
pub(super) fn live() -> bool {
    INSTALLED.load(Ordering::Relaxed)
}

/// Hand the preview and export the finder, when the model is on this
/// machine, and start loading it on a thread of its own. Call it once, at
/// start, after the GPU check has started.
pub fn install() {
    let Some(dir) = live_model_dir() else {
        cutlass_logger::warn!("body effects find no one as frames draw: the model is not here");
        return;
    };
    let finder = Arc::new(Finder {
        model: Mutex::new(Loaded::Loading),
        landed: Condvar::new(),
    });
    let loading = finder.clone();
    let started = std::thread::Builder::new()
        .name("subject-model".into())
        .spawn(move || loading.load(&dir));
    if started.is_err() {
        cutlass_logger::warn!("body effects find no one: the model could not start loading");
        return;
    }
    cutlass_eval::set_subject_finder(Some(finder));
    INSTALLED.store(true, Ordering::Relaxed);
}

/// The folder holding the model: the `Models` folder's, the package's, or
/// in a debug build the checkout's `local-files` copy.
fn live_model_dir() -> Option<PathBuf> {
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

enum Loaded {
    Loading,
    Ready(Box<HumanSeg>),
    /// It would not load: said once in the log.
    Failed,
}

struct Finder {
    model: Mutex<Loaded>,
    /// Told when the model has loaded or failed to.
    landed: Condvar,
}

impl Finder {
    /// Load the model from `dir`, on the GPU once the GPU check allows it,
    /// and find the people in one frame so its kernels are built before a
    /// clip is drawn.
    fn load(&self, dir: &Path) {
        let compute = crate::gpu_trust::compute();
        let kernels = Shell::home().cache().join("kernels");
        if let Err(error) = cutlass_vision::keep_kernels_in(&kernels) {
            cutlass_logger::warn!("kernel cache: {error}");
        }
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
        let loaded = match loaded {
            Ok(model) => {
                cutlass_logger::info!(
                    "body effects find people as frames draw ({compute:?}, ready in {:?}, from {})",
                    started.elapsed(),
                    dir.display()
                );
                Loaded::Ready(Box::new(model))
            }
            Err(error) => {
                cutlass_logger::warn!("body effects find no one: {error}");
                Loaded::Failed
            }
        };
        *self.model.lock().unwrap_or_else(PoisonError::into_inner) = loaded;
        self.landed.notify_all();
    }
}

/// The frame the model is first run on: a 16:9 frame as it is read.
const WARM_SIZE: (u32, u32) = (448, 256);

impl cutlass_eval::SubjectFinder for Finder {
    fn find(&self, width: u32, height: u32, rgb: &[u8]) -> Option<Vec<u8>> {
        let mut model = self
            .landed
            .wait_while(
                self.model.lock().unwrap_or_else(PoisonError::into_inner),
                |model| matches!(model, Loaded::Loading),
            )
            .unwrap_or_else(PoisonError::into_inner);
        let Loaded::Ready(model) = &mut *model else {
            return None;
        };
        let matte = model.matte(&Image { width, height, rgb }).ok()?;
        Some(matte.alpha)
    }

    fn ready(&self) -> bool {
        !matches!(
            *self.model.lock().unwrap_or_else(PoisonError::into_inner),
            Loaded::Loading
        )
    }
}
