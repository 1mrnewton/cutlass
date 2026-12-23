//! The GPU the pictures are drawn on: one per process, opened on a thread
//! of its own.
//!
//! Building every pipeline the renderer has is slow on a phone: 26 s on a
//! Galaxy Note10+. The renderer builds each group on first use, and the
//! rest are built here on a thread of their own once the GPU opens.
//!
//! Opened inside a project's first frame, the GPU held the host's thread
//! and every call the interface made waited behind it. So a shell starts it
//! at launch with [`warm_up_gpu`], every project the process opens draws
//! on the same one, and a caller waits for it with [`wait_for_gpu`] on its
//! own thread before it asks the host for a picture.

use std::sync::{Arc, Once, OnceLock};
use std::time::Instant;

use cutlass_render::Renderer;

use crate::error::FfiError;

/// A value built once, on a thread of its own, that callers wait for.
///
/// The first [`Self::start`] or [`Self::wait`] starts the build; later ones
/// change nothing. A failed build is kept, so it is not tried again on every
/// frame.
pub(crate) struct Warm<R: 'static> {
    started: Once,
    value: OnceLock<Result<R, String>>,
    build: fn() -> Result<R, String>,
}

impl<R: Clone + Send + Sync + 'static> Warm<R> {
    pub(crate) const fn new(build: fn() -> Result<R, String>) -> Self {
        Self {
            started: Once::new(),
            value: OnceLock::new(),
            build,
        }
    }

    /// Start the build on its own thread, unless it has started already.
    /// Returns at once.
    pub(crate) fn start(&'static self) {
        self.started.call_once(|| {
            let spawned = std::thread::Builder::new()
                .name("cutlass-gpu".to_owned())
                .spawn(move || {
                    let _unfinished = Unfinished(self);
                    let _ = self.value.set((self.build)());
                });
            if let Err(error) = spawned {
                let _ = self.value.set(Err(error.to_string()));
            }
        });
    }

    /// The built value, starting the build if nothing has, and waiting
    /// for it.
    pub(crate) fn wait(&'static self) -> Result<R, String> {
        self.start();
        self.value.wait().clone()
    }

    /// Whether the build has finished, well or not.
    #[cfg(test)]
    fn is_done(&self) -> bool {
        self.value.get().is_some()
    }
}

/// Fills the value with an error when the build thread ends without one,
/// as a panic in the build does, so no caller waits forever.
struct Unfinished<R: Clone + Send + Sync + 'static>(&'static Warm<R>);

impl<R: Clone + Send + Sync + 'static> Drop for Unfinished<R> {
    fn drop(&mut self) {
        let _ = self
            .0
            .value
            .set(Err("the GPU stopped while it was opening".to_owned()));
    }
}

static GPU: Warm<Arc<Renderer>> = Warm::new(open);

fn open() -> Result<Arc<Renderer>, String> {
    let started = Instant::now();
    let renderer = Renderer::headless().map_err(|error| error.to_string());
    match &renderer {
        Ok(_) => cutlass_logger::info!("the GPU opened in {:.1?}", started.elapsed()),
        Err(error) => cutlass_logger::warn!("the GPU did not open: {error}"),
    }
    let renderer = renderer.map(sampling_surfaces).map(Arc::new)?;
    warm_rest(&renderer);
    Ok(renderer)
}

/// `renderer`, sampling a decoded picture where the decoder left it on an
/// Apple GPU, as the desktop does: a 4K frame is not copied out and uploaded
/// again each time it is drawn.
#[cfg_attr(not(target_vendor = "apple"), allow(clippy::missing_const_for_fn))]
fn sampling_surfaces(#[allow(unused_mut)] mut renderer: Renderer) -> Renderer {
    #[cfg(target_vendor = "apple")]
    renderer.set_surface_import(Arc::new(cutlass_platform_apple::import_surface));
    renderer
}

/// Build the pipeline groups no picture has asked for yet, on a thread of
/// their own, so the first picture builds only what it draws with and an
/// effect used later is ready. Logs what each group took.
fn warm_rest(renderer: &Arc<Renderer>) {
    let renderer = Arc::clone(renderer);
    let spawned = std::thread::Builder::new()
        .name("cutlass-gpu-warm".to_owned())
        .spawn(move || {
            let started = Instant::now();
            renderer.warm();
            let times: Vec<String> = renderer
                .pipeline_times()
                .iter()
                .map(|(name, took)| format!("{name} {took:.1?}"))
                .collect();
            cutlass_logger::info!(
                "every pipeline built {:.1?} after the GPU opened: {}",
                started.elapsed(),
                times.join(", ")
            );
            let off = cutlass_render::pipelines_turned_off();
            if !off.is_empty() {
                cutlass_logger::warn!(
                    "pipelines turned off because their build crashed twice in a row: {}",
                    off.join(", ")
                );
            }
        });
    if let Err(error) = spawned {
        cutlass_logger::warn!("the pipelines were not warmed: {error}");
    }
}

/// On Android, keep marks of pipeline builds in `folder`, so a group whose
/// build killed the process twice in a row (a GPU driver's shader compiler
/// can crash) is left out from then on instead of the app dying at every
/// launch. Call before [`warm_up_gpu`].
///
/// Elsewhere nothing is marked. A mark cannot tell a crash from an app that
/// was swiped away or ended by the system mid-build, and two of those in a
/// row would leave filters, effects or masks out of the preview and every
/// export until the next version. Android's drivers have crashed there; on
/// an iPhone Metal compiles shaders in a process of its own, so a compiler
/// that crashes does not take the app with it.
pub fn guard_gpu_pipelines(folder: &std::path::Path) {
    if cfg!(target_os = "android") {
        cutlass_render::guard_pipelines(folder);
    }
}

/// Start opening this process's GPU on a thread of its own, if it is not
/// open or opening already. Returns at once.
pub fn warm_up_gpu() {
    GPU.start();
}

/// Wait until this process's GPU is open, or has failed to open, starting
/// it if nothing has. Call it on the thread that will wait for a picture,
/// not on a project's host thread, so the host goes on answering meanwhile.
pub fn wait_for_gpu() {
    let _ = GPU.wait();
}

/// This process's renderer, waiting for it to open.
pub(crate) fn renderer() -> Result<Arc<Renderer>, FfiError> {
    GPU.wait().map_err(|reason| FfiError::Frame { reason })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    use super::Warm;

    /// Two launches that end while pipelines are built left marks, and the
    /// groups they name were off until the next version.
    #[cfg(not(target_os = "android"))]
    #[test]
    fn launches_that_ended_while_pipelines_were_built_turn_nothing_off() {
        let folder = std::env::temp_dir().join(format!("cutlass-ended-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for group in ["blurs", "colours", "cuts", "effects", "keep"] {
            let mark = format!("{}\n1\n", env!("CARGO_PKG_VERSION"));
            std::fs::write(folder.join(format!("{group}.building")), mark).unwrap();
        }
        super::guard_gpu_pipelines(&folder);
        let Some(renderer) = cutlass_render::Renderer::for_test().unwrap() else {
            return;
        };
        renderer.warm();
        assert_eq!(cutlass_render::pipelines_turned_off(), Vec::<&str>::new());
        let built: Vec<_> = renderer
            .pipeline_times()
            .iter()
            .map(|time| time.0)
            .collect();
        for group in ["blurs", "colours", "cuts", "effects", "keep"] {
            assert!(built.contains(&group), "{group} was not built");
        }
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn start_returns_before_the_build_ends_and_wait_gets_its_value() {
        static RELEASE: AtomicBool = AtomicBool::new(false);
        static BUILDS: AtomicU32 = AtomicU32::new(0);
        fn build() -> Result<u32, String> {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            while !RELEASE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(7)
        }
        static WARM: Warm<u32> = Warm::new(build);

        let asked = Instant::now();
        WARM.start();
        assert!(asked.elapsed() < Duration::from_secs(1));
        assert!(!WARM.is_done());
        RELEASE.store(true, Ordering::SeqCst);
        assert_eq!(WARM.wait(), Ok(7));
        assert!(WARM.is_done());
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn many_threads_waiting_build_it_once_and_share_it() {
        static BUILDS: AtomicU32 = AtomicU32::new(0);
        fn build() -> Result<Arc<u32>, String> {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            Ok(Arc::new(3))
        }
        static WARM: Warm<Arc<u32>> = Warm::new(build);

        let together = Arc::new(Barrier::new(8));
        let waiters: Vec<_> = (0..8)
            .map(|_| {
                let together = Arc::clone(&together);
                std::thread::spawn(move || {
                    together.wait();
                    WARM.wait().unwrap()
                })
            })
            .collect();
        let values: Vec<Arc<u32>> = waiters.into_iter().map(|w| w.join().unwrap()).collect();
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1);
        assert!(values.iter().all(|value| Arc::ptr_eq(value, &values[0])));
        WARM.start();
        assert_eq!(*WARM.wait().unwrap(), 3);
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_failed_build_reaches_every_caller_and_is_not_tried_again() {
        static BUILDS: AtomicU32 = AtomicU32::new(0);
        fn build() -> Result<u32, String> {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            Err("no adapter".to_owned())
        }
        static WARM: Warm<u32> = Warm::new(build);

        assert_eq!(WARM.wait(), Err("no adapter".to_owned()));
        assert_eq!(WARM.wait(), Err("no adapter".to_owned()));
        WARM.start();
        assert!(WARM.is_done());
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_build_that_panics_is_an_error_and_not_a_wait_forever() {
        fn build() -> Result<u32, String> {
            panic!("the driver fell over");
        }
        static WARM: Warm<u32> = Warm::new(build);

        let error = WARM.wait().unwrap_err();
        assert!(error.contains("stopped"), "{error}");
        assert!(WARM.is_done());
    }
}
