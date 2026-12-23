//! The Retouch passes: a picture's faces touched up, as
//! `cutlass_effects::Retouch::apply` does it on the CPU. Two box passes
//! write the means the last pass reads into two float textures each, then
//! the last pass works each pixel inside a face. The arithmetic is
//! `cutlass_effects`'s WGSL.

use cutlass_effects::{RETOUCH_UNIFORM_BYTES, RETOUCH_WGSL, Retouch};

use crate::CANVAS_FORMAT;
use crate::pool::Bind;

const SHADER: &str = include_str!("../shaders/retouch.wgsl");

/// The means between passes, unrounded, as the CPU keeps them.
const MEANS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

pub(crate) struct Retouches {
    across: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    pool: std::sync::Arc<crate::pool::Pool>,
}

impl Retouches {
    pub(crate) fn new(device: &wgpu::Device, pool: std::sync::Arc<crate::pool::Pool>) -> Self {
        let source = format!("{RETOUCH_WGSL}\n{SHADER}");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render retouch"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render retouch"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(RETOUCH_UNIFORM_BYTES as u64),
                    },
                    count: None,
                },
                texture(1),
                texture(2),
                texture(3),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cutlass-render retouch"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, formats: &[wgpu::TextureFormat]| {
            let targets: Vec<Option<wgpu::ColorTargetState>> = formats
                .iter()
                .map(|&format| {
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })
                })
                .collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("cutlass-render retouch"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &targets,
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            across: pipeline("fs_across", &[MEANS_FORMAT, MEANS_FORMAT]),
            down: pipeline("fs_down", &[MEANS_FORMAT, MEANS_FORMAT]),
            finish: pipeline("fs_finish", &[CANVAS_FORMAT]),
            layout,
            pool,
        }
    }

    /// `from`, `size`, with `retouch`'s faces touched up, into `to`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::TextureView,
        to: &wgpu::TextureView,
        size: (u32, u32),
        retouch: &Retouch,
    ) {
        let uniform = retouch.uniform(size);
        let buffer = self.pool.uniform(
            device,
            queue,
            "cutlass-render retouch params",
            RETOUCH_UNIFORM_BYTES as u64,
            &uniform,
        );
        let means = |label| {
            self.pool
                .texture(
                    device,
                    label,
                    crate::pool::TextureKey {
                        size,
                        format: MEANS_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        samples: 1,
                    },
                )
                .1
        };
        let across = [
            means("cutlass-render retouch across"),
            means("cutlass-render retouch across"),
        ];
        let down = [
            means("cutlass-render retouch down"),
            means("cutlass-render retouch down"),
        ];
        let mut step = |pipeline: &wgpu::RenderPipeline,
                        reads: [&wgpu::TextureView; 2],
                        writes: &[&wgpu::TextureView]| {
            let group = self.pool.group(
                device,
                "cutlass-render retouch",
                &self.layout,
                &[
                    (0, Bind::Buffer(&buffer)),
                    (1, Bind::View(from)),
                    (2, Bind::View(reads[0])),
                    (3, Bind::View(reads[1])),
                ],
            );
            let attachments: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> = writes
                .iter()
                .map(|view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })
                })
                .collect();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cutlass-render retouch"),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        };
        // The first pass binds the second pass's textures as its unread
        // inputs: a texture may not be read and written in one pass.
        step(
            &self.across,
            [&down[0], &down[1]],
            &[&across[0], &across[1]],
        );
        step(&self.down, [&across[0], &across[1]], &[&down[0], &down[1]]);
        step(&self.finish, [&down[0], &down[1]], &[to]);
    }
}

#[cfg(test)]
mod tests;
