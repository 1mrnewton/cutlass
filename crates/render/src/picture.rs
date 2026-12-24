//! A picture kept on the GPU: uploaded once and drawn as often as asked,
//! so a picture that never changes, such as a picker tile's scene, is not
//! copied up again with every frame.

use crate::{Batch, RenderError, Renderer, Rgba};

/// Premultiplied RGBA kept in a texture of its own, made by
/// [`Renderer::picture`]. It belongs to the renderer that made it.
pub struct Picture {
    pub(crate) view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl Picture {
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Picture({}x{})", self.width, self.height)
    }
}

/// A picture a layer draws: bytes uploaded for this frame, or one kept on
/// the GPU.
#[derive(Clone, Copy, Debug)]
pub enum Pixels<'a> {
    Bytes(Rgba<'a>),
    Kept(&'a Picture),
}

impl Pixels<'_> {
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        match self {
            Self::Bytes(rgba) => (rgba.width, rgba.height),
            Self::Kept(picture) => picture.size(),
        }
    }
}

impl<'a> From<Rgba<'a>> for Pixels<'a> {
    fn from(rgba: Rgba<'a>) -> Self {
        Self::Bytes(rgba)
    }
}

impl<'a> From<&'a Picture> for Pixels<'a> {
    fn from(picture: &'a Picture) -> Self {
        Self::Kept(picture)
    }
}

impl Renderer {
    /// `rgba` uploaded once into a texture of its own, to draw with
    /// [`crate::Layer::Picture`] or as a side of a transition.
    ///
    /// # Errors
    /// When the size is zero or past the GPU's limit, or the bytes do not
    /// fill it.
    pub fn picture(&self, rgba: &Rgba<'_>) -> Result<Picture, RenderError> {
        let (width, height) = (rgba.width, rgba.height);
        crate::layer::check(&self.device, width, height, rgba.bytes.len(), 4)?;
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cutlass-render picture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        crate::layer::write(&self.queue, &texture, width, height, rgba.bytes, 4);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Picture {
            view,
            width,
            height,
        })
    }

    /// Run `draw` with a batch whose draws all go to the GPU together when
    /// it returns: one list of commands and one submit for many small
    /// canvases, such as a picker's tiles. Each canvas draws as
    /// [`Renderer::draw`] would.
    ///
    /// # Errors
    /// What `draw` returns. Draws made before an error still reach the GPU.
    pub fn batch<T>(
        &self,
        draw: impl FnOnce(&mut Batch<'_>) -> Result<T, RenderError>,
    ) -> Result<T, RenderError> {
        let _frame = self.frame();
        self.watched(|| {
            let mut batch = Batch {
                renderer: self,
                encoder: self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("cutlass-render batch"),
                    }),
            };
            let drawn = draw(&mut batch);
            self.submit(batch.encoder.finish());
            self.pool.recycle();
            drawn
        })
    }
}
