//! The cross pass of a recipe transition: with each picture already run
//! through its own steps, pick pixel by pixel which shows, by a wipe, a
//! shape opening from a point, a fade, brightness, or one laid over the
//! other. An `edge` lays a coloured band along the swapping line. The later
//! kinds move or light both pictures as they swap: a corner turning, a
//! whip, a window flash, smoke and a burnt cut.

use crate::drawn::{MATTES, NOISE};
use crate::pool::Bind;
use cutlass_effects::Crossing;

use crate::CANVAS_FORMAT;

const SHADER: &str = include_str!("../shaders/cross.wgsl");
const MOVES: &str = include_str!("../shaders/cross_moves.wgsl");

/// Bytes in the uniform block.
const PARAMS: u64 = 64;

pub(crate) struct Cross {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pool: std::sync::Arc<crate::pool::Pool>,
}

impl Cross {
    pub(crate) fn new(device: &wgpu::Device, pool: std::sync::Arc<crate::pool::Pool>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render cross"),
            source: wgpu::ShaderSource::Wgsl(format!("{SHADER}{NOISE}{MATTES}{MOVES}").into()),
        });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render cross"),
            entries: &[
                texture(0),
                texture(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(PARAMS),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        // Past its edge a picture is seen mirrored, as an effect sees it.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cutlass-render cross"),
            address_mode_u: wgpu::AddressMode::MirrorRepeat,
            address_mode_v: wgpu::AddressMode::MirrorRepeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cutlass-render cross"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cutlass-render cross"),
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
                    format: CANVAS_FORMAT,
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
        Self {
            pipeline,
            layout,
            sampler,
            pool,
        }
    }

    /// Write `crossing`'s swap of `outgoing` and `incoming`, both `size`,
    /// into `out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        outgoing: &wgpu::TextureView,
        incoming: &wgpu::TextureView,
        out: &wgpu::TextureView,
        crossing: &Crossing,
        size: (u32, u32),
    ) {
        let mut values = [0.0f32; 16];
        // In the order of `CROSS`: four to a vec4, the colour and close
        // third; the seed and roughness ride after the size.
        values[..12].copy_from_slice(&crossing.cross[..12]);
        values[14] = crossing.cross[12];
        values[15] = crossing.cross[13];
        #[allow(clippy::cast_precision_loss)]
        {
            values[12] = size.0 as f32;
            values[13] = size.1 as f32;
        }
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let buffer =
            self.pool
                .uniform(device, queue, "cutlass-render cross params", PARAMS, &bytes);
        let group = self.pool.group(
            device,
            "cutlass-render cross",
            &self.layout,
            &[
                (0, Bind::View(outgoing)),
                (1, Bind::View(incoming)),
                (2, Bind::Buffer(&buffer)),
                (3, Bind::Sampler(&self.sampler)),
            ],
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cutlass-render cross"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: out,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}
