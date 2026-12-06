//! A view the shell owns, shown on from a present thread of its own: a
//! `CAMetalLayer` on Apple, an `ANativeWindow` on Android.

use std::sync::Arc;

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
                    shower.show(&job);
                }
            })
            .ok()?;
        Some(Self {
            size: (width, height),
            waiting,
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
                .view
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
}


#[cfg(test)]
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

