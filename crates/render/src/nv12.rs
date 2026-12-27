//! The canvas read back as NV12, the picture a video encoder takes.
//!
//! An export's pictures go from the canvas to an encoder, and a hardware
//! encoder takes NV12: a byte of luma a pixel and two of chroma for every
//! four pixels. Read back as RGBA and converted on the CPU, a 3840 by 2160
//! picture is 33 MB to copy off the GPU and then to read through once
//! more. Converted on the GPU by this pass it is 12 MB, and what is read
//! back is the encoder's picture.

use crate::RenderError;
use crate::target::{map, padded, rows_out};

const SHADER: &str = include_str!("../shaders/nv12.wgsl");

/// Four bytes a pixel, held as whole numbers: the pass writes the bytes it
/// worked out and the GPU rounds nothing on the way. Four, so the pass
/// draws a quarter as many pixels as the picture has bytes.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Uint;

/// The bytes of the NV12 picture in each pixel the pass draws.
const BYTES_A_PIXEL: u32 = 4;

/// The pass that draws a canvas as NV12.
pub(crate) struct Nv12 {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
}

impl Nv12 {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render nv12"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render nv12"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cutlass-render nv12"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cutlass-render nv12"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, layout }
    }
}

/// The size of the picture a `width` by `height` canvas is drawn into as
/// NV12: a quarter as wide, four bytes to a pixel, and half as tall again.
/// A width that is not a multiple of four is rounded up, and the two bytes
/// past the end of each row are not read. `None` for a canvas with an odd
/// edge, which NV12 has no chroma for, and for one that tall is past what
/// the device's textures hold.
pub(crate) fn drawn_size(device: &wgpu::Device, width: u32, height: u32) -> Option<(u32, u32)> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return None;
    }
    let rows = height.checked_add(height / 2)?;
    let limit = device.limits().max_texture_dimension_2d;
    (width <= limit && rows <= limit).then_some((width.div_ceil(BYTES_A_PIXEL), rows))
}

/// What a canvas keeps to be read as NV12 picture after picture: the
/// picture the pass draws, the canvas bound for the pass, and the buffer
/// the picture is read back through.
pub(crate) struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    /// The pixels across the picture the pass draws.
    drawn: u32,
    /// The bytes of a row of the NV12 picture: the canvas's width.
    row: usize,
    rows: u32,
}

impl Target {
    /// For the canvas seen through `canvas`, of `size`.
    pub(crate) fn new(
        device: &wgpu::Device,
        pass: &Nv12,
        canvas: &wgpu::TextureView,
        size: (u32, u32),
    ) -> Result<Self, RenderError> {
        let (drawn, rows) = drawn_size(device, size.0, size.1).ok_or(RenderError::Size {
            width: size.0,
            height: size.1,
        })?;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cutlass-render nv12"),
            size: wgpu::Extent3d {
                width: drawn,
                height: rows,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cutlass-render nv12"),
            layout: &pass.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(canvas),
            }],
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cutlass-render nv12 readback"),
            size: (padded((drawn * BYTES_A_PIXEL) as usize) * rows as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Self {
            texture,
            view,
            group,
            buffer,
            drawn,
            row: size.0 as usize,
            rows,
        })
    }

    /// Draw the canvas as NV12 and read it into `bytes`, in place of what
    /// that held: the pass and the copy go to the GPU as one piece of work
    /// and are waited for once.
    pub(crate) fn read(
        &self,
        device: &wgpu::Device,
        pass: &Nv12,
        submit: &dyn Fn(wgpu::CommandBuffer),
        bytes: &mut Vec<u8>,
    ) -> Result<(), RenderError> {
        // A row as the GPU copies it, which is two bytes longer than the
        // picture's where the width is not a multiple of four.
        let copied = padded((self.drawn * BYTES_A_PIXEL) as usize);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cutlass-render nv12"),
        });
        {
            let mut drawn = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cutlass-render nv12"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            drawn.set_pipeline(&pass.pipeline);
            drawn.set_bind_group(0, &self.group, &[]);
            drawn.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(copied as u32),
                    rows_per_image: Some(self.rows),
                },
            },
            wgpu::Extent3d {
                width: self.drawn,
                height: self.rows,
                depth_or_array_layers: 1,
            },
        );
        submit(encoder.finish());
        let mapped = map(device, &[&self.buffer])?;
        mapped.into_iter().next().map_or_else(
            || Err(RenderError::Readback("nothing mapped".to_owned())),
            |result| {
                result.map(|()| rows_out(&self.buffer, copied, self.row, self.rows as usize, bytes))
            },
        )
    }
}
