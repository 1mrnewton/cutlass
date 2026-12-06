//! The canvas texture layers are drawn into.

use crate::{CANVAS_FORMAT, RenderError};

/// An RGBA texture the size of the draft canvas.
///
/// It can be drawn into, sampled by another pass such as egui, and read back.
pub struct Canvas {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    /// The buffer the last read copied into. Every read maps and unmaps it
    /// before it returns, so the next read can use it again.
    readback: std::sync::Mutex<Option<wgpu::Buffer>>,
}

impl Canvas {
    pub(crate) fn new(device: &wgpu::Device, width: u32, height: u32) -> Result<Self, RenderError> {
        let limit = device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > limit || height > limit {
            return Err(RenderError::Size { width, height });
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cutlass-render canvas"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: CANVAS_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            texture,
            view,
            width,
            height,
            readback: std::sync::Mutex::new(None),
        })
    }

    #[must_use]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    #[must_use]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(crate) fn read(
        &self,
        device: &wgpu::Device,
        submit: &dyn Fn(wgpu::CommandBuffer),
    ) -> Result<Vec<u8>, RenderError> {
        let row = self.width as usize * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
        let padded = row.div_ceil(align) * align;
        let rows = self.height as usize;
        let mut kept = self
            .readback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let buffer = kept
            .get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cutlass-render readback"),
                    size: (padded * rows) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })
            .clone();
        drop(kept);
        let read = self.copy_out(device, submit, &buffer, padded);
        if read.is_err() {
            // A failed read may leave the buffer mapped; the next read
            // starts with a new one.
            *self
                .readback
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
        read
    }

    fn copy_out(
        &self,
        device: &wgpu::Device,
        submit: &dyn Fn(wgpu::CommandBuffer),
        buffer: &wgpu::Buffer,
        padded: usize,
    ) -> Result<Vec<u8>, RenderError> {
        let row = self.width as usize * 4;
        let rows = self.height as usize;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cutlass-render readback"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded as u32),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        submit(encoder.finish());
        let slice = buffer.slice(..);
        let (send, receive) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| RenderError::Readback(error.to_string()))?;
        receive
            .recv()
            .map_err(|error| RenderError::Readback(error.to_string()))?
            .map_err(|error| RenderError::Readback(error.to_string()))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| RenderError::Readback(error.to_string()))?;
        let mut bytes = Vec::with_capacity(row * rows);
        for line in mapped.chunks(padded).take(rows) {
            bytes.extend_from_slice(&line[..row]);
        }
        drop(mapped);
        buffer.unmap();
        Ok(bytes)
    }
}
