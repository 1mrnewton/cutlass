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
    /// What the last read as NV12 drew into and copied through, kept for
    /// the next as the buffer above is. Held for the whole of a read.
    nv12: std::sync::Mutex<Option<crate::nv12::Target>>,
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
            nv12: std::sync::Mutex::new(None),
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

    /// The canvas's pixels as straight-row RGBA in `bytes`, whose memory
    /// is used again when it holds a picture of this size.
    pub(crate) fn read_into(
        &self,
        device: &wgpu::Device,
        submit: &dyn Fn(wgpu::CommandBuffer),
        bytes: &mut Vec<u8>,
    ) -> Result<(), RenderError> {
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
        let read = self.copy_out(device, submit, &buffer, padded, bytes);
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

    /// The canvas as NV12 in `bytes`, as
    /// [`crate::Renderer::read_nv12_into`] gives it.
    pub(crate) fn read_nv12_into(
        &self,
        device: &wgpu::Device,
        pass: &crate::nv12::Nv12,
        submit: &dyn Fn(wgpu::CommandBuffer),
        bytes: &mut Vec<u8>,
    ) -> Result<(), RenderError> {
        let mut kept = self
            .nv12
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if kept.is_none() {
            let size = (self.width, self.height);
            *kept = Some(crate::nv12::Target::new(device, pass, &self.view, size)?);
        }
        let read = kept.as_ref().map_or_else(
            || Err(RenderError::Readback("nothing to read into".to_owned())),
            |target| target.read(device, pass, submit, bytes),
        );
        if read.is_err() {
            // A failed read may leave the buffer mapped; the next read
            // starts with a new one.
            *kept = None;
        }
        read
    }

    fn copy_out(
        &self,
        device: &wgpu::Device,
        submit: &dyn Fn(wgpu::CommandBuffer),
        buffer: &wgpu::Buffer,
        padded: usize,
        bytes: &mut Vec<u8>,
    ) -> Result<(), RenderError> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cutlass-render readback"),
        });
        self.copy_into(&mut encoder, buffer, padded);
        submit(encoder.finish());
        let mapped = map(device, &[buffer])?;
        mapped.into_iter().next().map_or_else(
            || Err(RenderError::Readback("nothing mapped".to_owned())),
            |result| result.map(|()| self.take(buffer, padded, bytes)),
        )
    }

    /// The row length a read of this canvas copies, padded as wgpu needs.
    fn padded_row(&self) -> usize {
        padded(self.width as usize * 4)
    }

    /// Record a copy of the whole canvas into `buffer`, `padded` a row.
    fn copy_into(&self, encoder: &mut wgpu::CommandEncoder, buffer: &wgpu::Buffer, padded: usize) {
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
    }

    /// The canvas's rows out of `buffer`, mapped, which is unmapped after,
    /// in place of what `bytes` held. Its memory is kept when it is large
    /// enough: a block the size of a picture is new pages from the system
    /// each time it is taken, and filling those costs more than the copy.
    fn take(&self, buffer: &wgpu::Buffer, padded: usize, bytes: &mut Vec<u8>) {
        let row = self.width as usize * 4;
        rows_out(buffer, padded, row, self.height as usize, bytes);
    }
}

/// A row of `row` bytes as long as wgpu copies it into a buffer.
pub(crate) fn padded(row: usize) -> usize {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    row.div_ceil(align) * align
}

/// `rows` rows of `row` bytes out of `buffer`, mapped, where each is
/// `padded` long, in place of what `bytes` held. Their memory is kept
/// when it is large enough. The buffer is unmapped after.
pub(crate) fn rows_out(
    buffer: &wgpu::Buffer,
    padded: usize,
    row: usize,
    rows: usize,
    bytes: &mut Vec<u8>,
) {
    let slice = buffer.slice(..);
    bytes.clear();
    bytes.reserve_exact(row * rows);
    if let Ok(mapped) = slice.get_mapped_range() {
        match mapped.get(..row * rows) {
            // Rows with no padding lie end to end.
            Some(whole) if padded == row => bytes.extend_from_slice(whole),
            _ => {
                for line in mapped.chunks(padded).take(rows) {
                    bytes.extend_from_slice(&line[..row]);
                }
            }
        }
    }
    buffer.unmap();
}

/// Map every one of `buffers` for reading, after one wait for the GPU.
pub(crate) fn map(
    device: &wgpu::Device,
    buffers: &[&wgpu::Buffer],
) -> Result<Vec<Result<(), RenderError>>, RenderError> {
    let receivers: Vec<_> = buffers
        .iter()
        .map(|buffer| {
            let (send, receive) = std::sync::mpsc::channel();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = send.send(result);
                });
            receive
        })
        .collect();
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| RenderError::Readback(error.to_string()))?;
    Ok(receivers
        .into_iter()
        .map(|receive| {
            receive
                .recv()
                .map_err(|error| RenderError::Readback(error.to_string()))?
                .map_err(|error| RenderError::Readback(error.to_string()))
        })
        .collect())
}

/// Every one of `canvases` as straight-row RGBA, copied in one pass and read
/// after one wait for the GPU: reading many small canvases one by one waits
/// once each, which on some phones costs more than drawing them.
pub(crate) fn read_all(
    device: &wgpu::Device,
    submit: &dyn Fn(wgpu::CommandBuffer),
    canvases: &[&Canvas],
) -> Result<Vec<Vec<u8>>, RenderError> {
    if canvases.is_empty() {
        return Ok(Vec::new());
    }
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("cutlass-render readback"),
    });
    let mut buffers = Vec::with_capacity(canvases.len());
    for canvas in canvases {
        let padded = canvas.padded_row();
        let buffer = canvas
            .readback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cutlass-render readback"),
                    size: (padded * canvas.height as usize) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })
            .clone();
        canvas.copy_into(&mut encoder, &buffer, padded);
        buffers.push((buffer, padded));
    }
    submit(encoder.finish());
    let refs: Vec<&wgpu::Buffer> = buffers.iter().map(|(buffer, _)| buffer).collect();
    let mapped = map(device, &refs)?;
    let mut out = Vec::with_capacity(canvases.len());
    for ((canvas, (buffer, padded)), result) in canvases.iter().zip(&buffers).zip(mapped) {
        if let Err(error) = result {
            // A failed read may leave the buffer mapped; the next read
            // starts with a new one.
            *canvas
                .readback
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            return Err(error);
        }
        let mut bytes = Vec::new();
        canvas.take(buffer, *padded, &mut bytes);
        out.push(bytes);
    }
    Ok(out)
}
