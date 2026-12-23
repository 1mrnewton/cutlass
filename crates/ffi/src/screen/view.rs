//! A view the shell owns, shown on from a present thread of its own: a
//! `CAMetalLayer` on Apple, an `ANativeWindow` on Android.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cutlass_render::{Canvas, RenderError, Renderer, wgpu};

use super::{Latest, Screen};

/// A view of the shell's that a wgpu surface can be made on.
pub trait View: Send + 'static {
    /// A surface on `instance` that draws into this view. It is dropped
    /// before the view.
    fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String>;
}

#[cfg(target_vendor = "apple")]
impl View for cutlass_platform_apple::MetalLayer {
    fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String> {
        Self::surface(self, instance)
    }
}

#[cfg(target_os = "android")]
impl View for cutlass_platform_android::NativeWindow {
    fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String> {
        Self::surface(self, instance)
    }
}

/// A shell's view, shown on from a thread of its own.
///
/// Taking a drawable waits for the display when every drawable is in use,
/// as it is once play keeps pace with the screen: about a frame each time.
/// That wait used to hold the editor's thread, and every call behind it.
/// Now the editor draws the canvas and leaves it here; the screen's thread
/// waits for the drawable, draws the canvas onto it and presents it. When
/// pictures come faster than the display takes them, the newest is shown.
pub struct ViewScreen<V: View> {
    size: (u32, u32),
    waiting: Arc<Latest<Job>>,
    /// The last picture taken from `waiting` did not come onto the view.
    missed: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    _view: std::marker::PhantomData<fn() -> V>,
}

/// The preview on a shell's `CAMetalLayer`.
#[cfg(target_vendor = "apple")]
pub type LayerScreen = ViewScreen<cutlass_platform_apple::MetalLayer>;

/// The preview on the `ANativeWindow` behind a shell's `Surface`.
#[cfg(target_os = "android")]
pub type WindowScreen = ViewScreen<cutlass_platform_android::NativeWindow>;

/// One picture for the screen's thread to show.
struct Job {
    renderer: Arc<Renderer>,
    canvas: Arc<Canvas>,
    size: (u32, u32),
}

impl<V: View> ViewScreen<V> {
    /// Show on `view`, laid out at `width` by `height` pixels, from a
    /// thread of its own, which holds the view until this is dropped.
    /// `None` when the thread could not start.
    #[must_use]
    pub fn new(view: V, width: u32, height: u32) -> Option<Self> {
        let waiting = Arc::new(Latest::new());
        let taken = Arc::clone(&waiting);
        let missed = Arc::new(AtomicBool::new(false));
        let misses = Arc::clone(&missed);
        let thread = std::thread::Builder::new()
            .name("cutlass-present".to_owned())
            .spawn(move || {
                crate::serve_the_interface();
                let mut shower = Shower {
                    surface: None,
                    configured: None,
                    failed: None,
                    view,
                };
                while let Some(job) = taken.take() {
                    let shown = shower.show_kept_alive(&job);
                    misses.store(!shown, Ordering::Release);
                }
            })
            .ok()?;
        Some(Self {
            size: (width, height),
            waiting,
            missed,
            thread: Some(thread),
            _view: std::marker::PhantomData,
        })
    }
}

#[cfg(target_vendor = "apple")]
impl ViewScreen<cutlass_platform_apple::MetalLayer> {
    /// The `CAMetalLayer` at `address`, laid out at `width` by `height`
    /// pixels, or `None` when the address is not one. The shell keeps the
    /// layer alive until this returns; it is held from then on.
    #[must_use]
    pub fn retain(address: u64, width: u32, height: u32) -> Option<Self> {
        let layer = cutlass_platform_apple::MetalLayer::retain(address)?;
        Self::new(layer, width, height)
    }
}

#[cfg(target_os = "android")]
impl ViewScreen<cutlass_platform_android::NativeWindow> {
    /// The `ANativeWindow` at `address`, as the shell's
    /// `PreviewWindow.acquire` returned it, laid out at `width` by `height`
    /// pixels, or `None` for a null address. Its reference is this
    /// screen's from now on, let go on drop, whatever this returns.
    #[must_use]
    pub fn adopt(address: u64, width: u32, height: u32) -> Option<Self> {
        let window = cutlass_platform_android::NativeWindow::adopt(address)?;
        Self::new(window, width, height)
    }
}

impl<V: View> Drop for ViewScreen<V> {
    fn drop(&mut self) {
        // The thread lets the view go before the shell's view does: the
        // surface is gone once the join returns.
        self.waiting.close();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The screen's thread: the view, and the surface made on it the first
/// time a picture is shown.
struct Shower<V: View> {
    // Declared before the view, so it is dropped first: the surface never
    // outlives the window it draws into.
    surface: Option<wgpu::Surface<'static>>,
    /// What the surface was last configured with.
    configured: Option<wgpu::SurfaceConfiguration>,
    /// The last failure written to the log, so a failing view writes once.
    failed: Option<String>,
    view: V,
}

impl<V: View> Shower<V> {
    /// Show `job`, and stay alive whatever happens: a panic here would end
    /// the thread, and the view would show nothing new until the shell
    /// made it again. The surface is made again for the next picture.
    /// Returns whether the view took the picture.
    fn show_kept_alive(&mut self, job: &Job) -> bool {
        let shown = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.show(job)));
        if shown.is_err() {
            self.surface = None;
            self.configured = None;
        }
        shown.unwrap_or(false)
    }

    /// Show `job`, trying again when the view was being set up while
    /// another thread drew: the editor's own frames go to the GPU from its
    /// thread while this one sets the surface up for a new size, and
    /// wgpu refuses a set-up that does not find the GPU idle. A picture
    /// given up on is not shown, though the editor thinks it is, so the
    /// view would keep the one before. Returns whether it was shown.
    fn show(&mut self, job: &Job) -> bool {
        let mut tries = 0;
        let outcome = loop {
            tries += 1;
            match self.try_show(job) {
                Err(Missed::Again(_)) if tries < SHOW_TRIES => {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(Missed::Again(error) | Missed::Given(error)) => break Err(error),
                Ok(()) => break Ok(()),
            }
        };
        match outcome {
            Ok(()) => {
                self.failed = None;
                true
            }
            Err(error) => {
                let error = error.to_string();
                if self.failed.as_deref() != Some(error.as_str()) {
                    cutlass_logger::warn!("the preview was not shown: {error}");
                    self.failed = Some(error);
                }
                false
            }
        }
    }

    /// One try at showing `job`. wgpu's errors on this thread are caught
    /// here instead of ending the thread.
    fn try_show(&mut self, job: &Job) -> Result<(), Missed> {
        let scope = job
            .renderer
            .device()
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let shown = self.draw_on_view(job);
        if let Some(error) = ready(scope.pop()).flatten() {
            // Set up again for the next try.
            self.configured = None;
            return Err(Missed::Again(RenderError::NoDevice(error.to_string())));
        }
        shown
    }

    fn draw_on_view(&mut self, job: &Job) -> Result<(), Missed> {
        let renderer = &job.renderer;
        let size = job.size;
        let surface = self.ready(renderer, size).map_err(Missed::Given)?;
        let waited = crate::timing::Timer::start(("screen", "drawable wait"));
        let acquired = surface.get_current_texture();
        drop(waited);
        let texture = match acquired {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            wgpu::CurrentSurfaceTexture::Outdated => {
                // Configured again on the next try.
                self.configured = None;
                return Err(Missed::Again(RenderError::NoDevice(
                    "the view changed".to_owned(),
                )));
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                // Made again on the next try.
                self.surface = None;
                self.configured = None;
                return Err(Missed::Again(RenderError::NoDevice(
                    "the view was lost".to_owned(),
                )));
            }
            other => {
                return Err(Missed::Given(RenderError::NoDevice(format!(
                    "the view took no picture: {other:?}"
                ))));
            }
        };
        let format = texture.texture.format();
        let view = texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        renderer
            .show(&job.canvas, &view, format, size)
            .map_err(Missed::Given)?;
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
            let surface = self.view.surface(instance).map_err(RenderError::NoDevice)?;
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
            renderer.configure(surface, &config);
            self.configured = Some(config);
        }
        Ok(surface)
    }
}

/// Tries at one picture before it is given up on.
const SHOW_TRIES: u32 = 4;

/// Why a try did not show the picture.
enum Missed {
    /// The view was changing or busy: the next try may show it.
    Again(RenderError),
    /// Trying again would fail the same way.
    Given(RenderError),
}

/// The value of `future` if it has one now. wgpu's own backend answers a
/// popped error scope at once, so nothing waits.
fn ready<T>(future: impl Future<Output = T>) -> Option<T> {
    let future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match future.poll(&mut context) {
        std::task::Poll::Ready(value) => Some(value),
        std::task::Poll::Pending => None,
    }
}

/// How a surface with `caps` is set up to show the canvas at `size`.
///
/// The canvas holds sRGB-encoded bytes, so a plain eight-bit format keeps
/// them as they are; an sRGB format would encode them twice. A layer that
/// is not opaque lets the shell's own background show around the canvas,
/// as the picture it showed before did.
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

impl<V: View> Screen for ViewScreen<V> {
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

    fn missed(&self) -> bool {
        self.missed.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    use cutlass_render::{Renderer, wgpu};

    use super::{View, ViewScreen, configuration};
    use crate::screen::Screen;

    /// A view whose first surface panics and whose later ones are refused,
    /// counting each time one is asked for.
    struct Faulty(Arc<AtomicU32>);

    impl View for Faulty {
        fn surface(&self, _: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("the view broke");
            }
            Err("no window in a test".to_owned())
        }
    }

    fn asked_until(count: &AtomicU32, at_least: u32) -> u32 {
        let started = Instant::now();
        while count.load(Ordering::SeqCst) < at_least && started.elapsed() < Duration::from_secs(10)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        count.load(Ordering::SeqCst)
    }

    #[test]
    fn a_picture_that_fails_to_show_does_not_stop_the_next_one() {
        let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
            eprintln!("skipped: no GPU");
            return;
        };
        let renderer = Arc::new(renderer);
        let canvas = Arc::new(renderer.canvas(4, 4).unwrap());
        let asked = Arc::new(AtomicU32::new(0));
        let mut screen = ViewScreen::new(Faulty(Arc::clone(&asked)), 4, 4).unwrap();

        // The first picture panics on the screen's thread.
        assert!(!screen.missed());
        screen.show(&renderer, &canvas).unwrap();
        assert_eq!(asked_until(&asked, 1), 1);
        // The preview hears that it did not come onto the view.
        let started = Instant::now();
        while !screen.missed() && started.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(screen.missed());
        // The thread is still there for the next picture, and makes the
        // surface again for it.
        screen.show(&renderer, &canvas).unwrap();
        assert!(
            asked_until(&asked, 2) >= 2,
            "the screen's thread ended with the panic"
        );
        drop(screen);
    }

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
