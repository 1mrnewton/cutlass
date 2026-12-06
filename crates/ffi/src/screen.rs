//! Where the live preview is shown: a view the shell owns, which the
//! renderer draws the canvas onto without reading it back.
//!
//! On Apple the view is backed by a `CAMetalLayer`. The shell attaches it,
//! says its size in pixels each time it is laid out, and detaches it before
//! the view goes. A wgpu surface on the process's own device draws into it.

use cutlass_render::{Canvas, RenderError, Renderer};

/// A target the preview shows its pictures on.
pub trait Screen: Send {
    /// The size in pixels the picture is shown at.
    fn size(&self) -> (u32, u32);

    /// The view was laid out at `width` by `height` pixels.
    fn resize(&mut self, width: u32, height: u32);

    /// Draw `canvas` onto the screen, fitted and centred, and show it.
    fn show(&mut self, renderer: &Renderer, canvas: &Canvas) -> Result<(), RenderError>;
}

/// A shell's `CAMetalLayer`, and the surface made on it the first time a
/// picture is shown, once the GPU is open.
#[cfg(target_vendor = "apple")]
pub struct LayerScreen {
    layer: cutlass_platform_apple::MetalLayer,
    size: (u32, u32),
    surface: Option<wgpu::Surface<'static>>,
    /// What the surface was last configured with.
    configured: Option<wgpu::SurfaceConfiguration>,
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
        Some(Self {
            layer: cutlass_platform_apple::MetalLayer::retain(address)?,
            size: (width, height),
            surface: None,
            configured: None,
        })
    }

    /// The surface, made on the renderer's own instance so its device can
    /// draw into it, and configured for the size laid out.
    fn ready(&mut self, renderer: &Renderer) -> Result<&wgpu::Surface<'static>, RenderError> {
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
        let (width, height) = self.size;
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
            .is_none_or(|config| (config.width, config.height) != self.size);
        if stale {
            let config = configuration(&surface.get_capabilities(adapter), self.size)?;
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

    fn show(&mut self, renderer: &Renderer, canvas: &Canvas) -> Result<(), RenderError> {
        let size = self.size;
        let surface = self.ready(renderer)?;
        let texture = match surface.get_current_texture() {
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
        renderer.show(canvas, &view, format, size)?;
        renderer.queue().present(texture);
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

        fn show(&mut self, renderer: &Renderer, canvas: &Canvas) -> Result<(), RenderError> {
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
