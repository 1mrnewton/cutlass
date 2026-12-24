//! Where the live preview is shown: a view the shell owns, which the
//! renderer draws the canvas onto without reading it back.
//!
//! On Apple the view is backed by a `CAMetalLayer`; on Android it is the
//! `ANativeWindow` behind a `SurfaceView`'s `Surface`. The shell attaches
//! it, says its size in pixels each time it is laid out, and detaches it
//! before the view goes. A wgpu surface on the process's own device draws
//! into it from a present thread of its own (see `ViewScreen`).

use std::sync::Arc;
#[cfg(any(target_vendor = "apple", target_os = "android", test))]
use std::sync::{Condvar, Mutex, PoisonError};

use cutlass_render::{Canvas, RenderError, Renderer};

/// A target the preview shows its pictures on.
pub trait Screen: Send {
    /// The size in pixels the picture is shown at.
    fn size(&self) -> (u32, u32);

    /// The view was laid out at `width` by `height` pixels.
    fn resize(&mut self, width: u32, height: u32);

    /// Draw `canvas` onto the screen, fitted and centred, and show it.
    /// A screen may show it after this returns; a later draw into the same
    /// canvas then shows the later picture, which is the one wanted.
    fn show(&mut self, renderer: &Arc<Renderer>, canvas: &Arc<Canvas>) -> Result<(), RenderError>;

    /// Whether the last picture given to [`Self::show`] never came onto the
    /// view, so the view still shows the one before and wants it again.
    fn missed(&self) -> bool {
        false
    }
}

/// The newest value waiting for a thread that takes them one at a time.
/// A value put while another waits replaces it: only the newest is wanted.
#[cfg(any(target_vendor = "apple", target_os = "android", test))]
pub(crate) struct Latest<T> {
    slot: Mutex<(Option<T>, bool)>,
    ready: Condvar,
}

#[cfg(any(target_vendor = "apple", target_os = "android", test))]
impl<T> Latest<T> {
    pub(crate) const fn new() -> Self {
        Self {
            slot: Mutex::new((None, false)),
            ready: Condvar::new(),
        }
    }

    /// Leave `value` for the taker, in place of any it has not taken.
    /// Returns whether one was replaced.
    pub(crate) fn put(&self, value: T) -> bool {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let replaced = slot.0.replace(value).is_some();
        self.ready.notify_one();
        replaced
    }

    /// The next value, waiting for one; `None` once closed.
    pub(crate) fn take(&self) -> Option<T> {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if slot.1 {
                return None;
            }
            if let Some(value) = slot.0.take() {
                return Some(value);
            }
            slot = self
                .ready
                .wait(slot)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// No more values: the taker's next take returns `None`.
    pub(crate) fn close(&self) {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        slot.1 = true;
        slot.0 = None;
        self.ready.notify_all();
    }
}

#[cfg(any(target_vendor = "apple", target_os = "android"))]
mod view;
#[cfg(target_vendor = "apple")]
pub use view::LayerScreen;
#[cfg(target_os = "android")]
pub use view::WindowScreen;
#[cfg(any(target_vendor = "apple", target_os = "android"))]
pub use view::{View, ViewScreen};

/// A screen for tests: it draws what it is shown into a canvas of its own
/// and keeps the bytes, read back by the test, not by the preview.
#[cfg(test)]
pub(crate) mod kept {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use cutlass_render::{Canvas, RenderError, Renderer};

    use super::Screen;

    pub(crate) struct Kept {
        pub(crate) size: (u32, u32),
        /// Each picture shown, oldest first.
        pub(crate) shown: Arc<Mutex<Vec<Vec<u8>>>>,
        /// Set by a test to say the view lost its last picture.
        pub(crate) missed: Arc<AtomicBool>,
    }

    impl Kept {
        pub(crate) fn new(width: u32, height: u32) -> (Self, Arc<Mutex<Vec<Vec<u8>>>>) {
            let shown = Arc::new(Mutex::new(Vec::new()));
            let screen = Self {
                size: (width, height),
                shown: Arc::clone(&shown),
                missed: Arc::default(),
            };
            (screen, shown)
        }
    }

    impl Screen for Kept {
        fn size(&self) -> (u32, u32) {
            self.size
        }

        fn resize(&mut self, width: u32, height: u32) {
            self.size = (width, height);
        }

        fn show(
            &mut self,
            renderer: &Arc<Renderer>,
            canvas: &Arc<Canvas>,
        ) -> Result<(), RenderError> {
            let target = renderer.canvas(self.size.0, self.size.1)?;
            renderer.show(
                canvas,
                target.view(),
                cutlass_render::CANVAS_FORMAT,
                self.size,
            )?;
            let bytes = renderer.read(&target)?;
            self.shown.lock().unwrap().push(bytes);
            self.missed.store(false, Ordering::SeqCst);
            Ok(())
        }

        fn missed(&self) -> bool {
            self.missed.load(Ordering::SeqCst)
        }
    }
}

#[cfg(test)]
mod latest_tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::Latest;

    #[test]
    fn the_taker_gets_only_the_newest_value() {
        let latest = Latest::new();
        assert!(!latest.put(1));
        assert!(latest.put(2));
        assert!(latest.put(3));
        assert_eq!(latest.take(), Some(3));
    }

    #[test]
    fn a_waiting_taker_wakes_for_a_value_and_ends_when_closed() {
        let latest = Arc::new(Latest::new());
        let taker = Arc::clone(&latest);
        let thread = std::thread::spawn(move || {
            let mut seen = Vec::new();
            while let Some(value) = taker.take() {
                seen.push(value);
            }
            seen
        });
        latest.put(7);
        // Give the taker time to take it before the close.
        let started = std::time::Instant::now();
        while started.elapsed() < Duration::from_secs(5) {
            if latest.slot.lock().unwrap().0.is_none() {
                break;
            }
            std::thread::yield_now();
        }
        latest.close();
        assert_eq!(thread.join().unwrap(), vec![7]);
    }

    #[test]
    fn a_closed_slot_drops_what_was_waiting() {
        let latest = Latest::new();
        latest.put(1);
        latest.close();
        assert_eq!(latest.take(), None);
    }
}
