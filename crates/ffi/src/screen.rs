//! Where the live preview is shown: a view the shell owns, which the
//! renderer draws the canvas onto without reading it back.
//!
//! On Apple the view is backed by a `CAMetalLayer`. The shell attaches it,
//! says its size in pixels each time it is laid out, and detaches it before
//! the view goes. A wgpu surface on the process's own device draws into it.

use std::sync::Arc;
#[cfg(any(target_vendor = "apple", test))]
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
}

/// The newest value waiting for a thread that takes them one at a time.
/// A value put while another waits replaces it: only the newest is wanted.
#[cfg(any(target_vendor = "apple", test))]
pub(crate) struct Latest<T> {
    slot: Mutex<(Option<T>, bool)>,
    ready: Condvar,
}

#[cfg(any(target_vendor = "apple", test))]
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

/// A shell's `CAMetalLayer`, shown on from a thread of its own.
///
/// Taking a drawable waits for the display when every drawable is in use,
/// as it is once play keeps pace with the screen: about a frame each time.
/// That wait used to hold the editor's thread, and every call behind it.
/// Now the editor draws the canvas and leaves it here; the screen's thread
/// waits for the drawable, draws the canvas onto it and presents it. When
/// pictures come faster than the display takes them, the newest is shown.
#[cfg(target_vendor = "apple")]
pub struct LayerScreen {
    size: (u32, u32),
    waiting: Arc<Latest<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// One picture for the screen's thread to show.
#[cfg(target_vendor = "apple")]
struct Job {
    renderer: Arc<Renderer>,
    canvas: Arc<Canvas>,
    size: (u32, u32),
}

#[cfg(target_vendor = "apple")]
use cutlass_render::wgpu;

#[cfg(target_vendor = "apple")]
impl LayerScreen {
    /// The `CAMetalLayer` at `address`, laid out at `width` by `height`
    /// pixels, or `None` when the address is not one. The shell keeps the
    /// layer alive until this returns; it is held from then on.
    #[must_use]
    pub fn retain(address: u64, width: u32, height: u32) -> Option<Self> {
        let layer = cutlass_platform_apple::MetalLayer::retain(address)?;
        let waiting = Arc::new(Latest::new());
        let taken = Arc::clone(&waiting);
        let thread = std::thread::Builder::new()
            .name("cutlass-present".to_owned())
            .spawn(move || {
                crate::serve_the_interface();
                let mut shower = Shower {
                    layer,
                    surface: None,
                    configured: None,
                    failed: None,
                };
                while let Some(job) = taken.take() {
                    shower.show(&job);
                }
            })
            .ok()?;
        Some(Self {
            size: (width, height),
            waiting,
            thread: Some(thread),
        })
    }
}

#[cfg(target_vendor = "apple")]
impl Drop for LayerScreen {
    fn drop(&mut self) {
        // The thread lets the layer go before the shell's view does.
        self.waiting.close();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The screen's thread: the layer, and the surface made on it the first
/// time a picture is shown.
#[cfg(target_vendor = "apple")]
struct Shower {
    layer: cutlass_platform_apple::MetalLayer,
    surface: Option<wgpu::Surface<'static>>,
    /// What the surface was last configured with.
    configured: Option<wgpu::SurfaceConfiguration>,
    /// The last failure written to the log, so a failing view writes once.
    failed: Option<String>,
}

#[cfg(target_vendor = "apple")]
impl Shower {
    fn show(&mut self, job: &Job) {
        match self.try_show(job) {
            Ok(()) => self.failed = None,
            Err(error) => {
                let error = error.to_string();
                if self.failed.as_deref() != Some(error.as_str()) {
                    cutlass_logger::warn!("the preview was not shown: {error}");
                    self.failed = Some(error);
                }
            }
        }
    }

    fn try_show(&mut self, job: &Job) -> Result<(), RenderError> {
        let renderer = &job.renderer;
        let size = job.size;
        let surface = self.ready(renderer, size)?;
        let waited = crate::timing::Timer::start(("screen", "drawable wait"));
        let acquired = surface.get_current_texture();
        drop(waited);
        let texture = match acquired {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            wgpu::CurrentSurfaceTexture::Outdated => {
                // Configured again on the next picture.
                self.configured = None;
                return Err(RenderError::NoDevice("the view changed".to_owned()));
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                // Made again on the next picture.
                self.surface = None;
                self.configured = None;
                return Err(RenderError::NoDevice("the view was lost".to_owned()));
            }
            other => {
                return Err(RenderError::NoDevice(format!(
                    "the view took no picture: {other:?}"
                )));
            }
        };
        let format = texture.texture.format();
        let view = texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        renderer.show(&job.canvas, &view, format, size)?;
        renderer.queue().present(texture);
        Ok(())
    }

    /// The surface, made on the renderer's own instance so its device can
    /// draw into it, and configured for `size`.
    fn ready(
        &mut self,
        renderer: &Renderer,
        size: (u32, u32),
    ) -> Result<&wgpu::Surface<'static>, RenderError> {
        let (Some(instance), Some(adapter)) = (renderer.instance(), renderer.adapter()) else {
            return Err(RenderError::NoDevice(
                "the renderer has no instance to show on".to_owned(),
            ));
        };
        if self.surface.is_none() {
            let surface = self
                .layer
                .surface(instance)
                .map_err(RenderError::NoDevice)?;
            if !adapter.is_surface_supported(&surface) {
                return Err(RenderError::NoDevice(
                    "the GPU cannot draw to this view".to_owned(),
                ));
            }
            self.surface = Some(surface);
            self.configured = None;
        }
        let Some(surface) = self.surface.as_ref() else {
            return Err(RenderError::NoDevice("no surface".to_owned()));
        };
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(RenderError::Size { width, height });
        }
        let limit = renderer.device().limits().max_texture_dimension_2d;
        if width > limit || height > limit {
            return Err(RenderError::Size { width, height });
        }
        let stale = self
            .configured
            .as_ref()
            .is_none_or(|config| (config.width, config.height) != size);
        if stale {
            let config = configuration(&surface.get_capabilities(adapter), size)?;
            surface.configure(renderer.device(), &config);
            self.configured = Some(config);
        }
        Ok(surface)
    }
}

/// How a surface with `caps` is set up to show the canvas at `size`.
///
/// The canvas holds sRGB-encoded bytes, so a plain eight-bit format keeps
/// them as they are; an sRGB format would encode them twice. A layer that
/// is not opaque lets the shell's own background show around the canvas,
/// as the picture it showed before did.
#[cfg(target_vendor = "apple")]
fn configuration(
    caps: &wgpu::SurfaceCapabilities,
    size: (u32, u32),
) -> Result<wgpu::SurfaceConfiguration, RenderError> {
    let format = [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ]
    .into_iter()
    .find(|format| caps.formats.contains(format))
    .or_else(|| caps.formats.first().copied())
    .ok_or_else(|| RenderError::NoDevice("the view takes no format".to_owned()))?;
    let alpha_mode = [
        wgpu::CompositeAlphaMode::PostMultiplied,
        wgpu::CompositeAlphaMode::PreMultiplied,
    ]
    .into_iter()
    .find(|mode| caps.alpha_modes.contains(mode))
    .unwrap_or(wgpu::CompositeAlphaMode::Auto);
    Ok(wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        color_space: wgpu::SurfaceColorSpace::Auto,
        width: size.0,
        height: size.1,
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode,
        view_formats: Vec::new(),
    })
}

#[cfg(target_vendor = "apple")]
impl Screen for LayerScreen {
    fn size(&self) -> (u32, u32) {
        self.size
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.size = (width, height);
    }

    fn show(&mut self, renderer: &Arc<Renderer>, canvas: &Arc<Canvas>) -> Result<(), RenderError> {
        let (width, height) = self.size;
        if width == 0 || height == 0 {
            return Err(RenderError::Size { width, height });
        }
        self.waiting.put(Job {
            renderer: Arc::clone(renderer),
            canvas: Arc::clone(canvas),
            size: self.size,
        });
        Ok(())
    }
}

/// A screen for tests: it draws what it is shown into a canvas of its own
/// and keeps the bytes, read back by the test, not by the preview.
#[cfg(test)]
pub(crate) mod kept {
    use std::sync::{Arc, Mutex};

    use cutlass_render::{Canvas, RenderError, Renderer};

    use super::Screen;

    pub(crate) struct Kept {
        pub(crate) size: (u32, u32),
        /// Each picture shown, oldest first.
        pub(crate) shown: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    impl Kept {
        pub(crate) fn new(width: u32, height: u32) -> (Self, Arc<Mutex<Vec<Vec<u8>>>>) {
            let shown = Arc::new(Mutex::new(Vec::new()));
            let screen = Self {
                size: (width, height),
                shown: Arc::clone(&shown),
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
            Ok(())
        }
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use cutlass_render::wgpu;

    use super::configuration;

    fn caps(formats: &[wgpu::TextureFormat]) -> wgpu::SurfaceCapabilities {
        wgpu::SurfaceCapabilities {
            formats: formats.to_vec(),
            present_modes: vec![wgpu::PresentMode::Fifo],
            alpha_modes: vec![
                wgpu::CompositeAlphaMode::Opaque,
                wgpu::CompositeAlphaMode::PostMultiplied,
            ],
            ..wgpu::SurfaceCapabilities::default()
        }
    }

    #[test]
    fn a_layer_takes_the_canvas_bytes_as_they_are_and_lets_its_background_show() {
        let config = configuration(
            &caps(&[
                wgpu::TextureFormat::Bgra8UnormSrgb,
                wgpu::TextureFormat::Bgra8Unorm,
            ]),
            (390, 219),
        )
        .unwrap();
        assert_eq!(config.format, wgpu::TextureFormat::Bgra8Unorm);
        assert_eq!(config.alpha_mode, wgpu::CompositeAlphaMode::PostMultiplied);
        assert_eq!((config.width, config.height), (390, 219));
        assert_eq!(config.present_mode, wgpu::PresentMode::Fifo);
        // A view that takes no format is refused, not configured.
        assert!(configuration(&caps(&[]), (1, 1)).is_err());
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
