//! The GPU the pictures are drawn on: one per process, opened on a thread
//! of its own.
//!
//! Opening it builds every pipeline the renderer has, which is slow on a
//! phone: 26 s on a Galaxy Note10+, five effect pipelines at about 5 s
//! each. Opened inside a project's first frame, that held the host's thread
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
    renderer.map(Arc::new)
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
