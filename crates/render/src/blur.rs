//! A canvas-sized box blur, as the CPU backdrop draws it.
//!
//! Rows are blurred, then columns. Each output is the window of `2r + 1`
//! samples around it, an edge sample repeated past the edge, summed and
//! divided with the remainder dropped, on all four channels. One invocation
//! walks one row or column with a running sum, so the cost does not grow
//! with the radius. Sums of whole byte values stay exact in `f32`.

use crate::CANVAS_FORMAT;
use crate::pool::Bind;

const SHADER: &str = include_str!("../shaders/blur.wgsl");

pub(crate) struct Blurs {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    pool: std::sync::Arc<crate::pool::Pool>,
}

impl Blurs {
    pub(crate) fn new(device: &wgpu::Device, pool: std::sync::Arc<crate::pool::Pool>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render blur"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render blur"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: CANVAS_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cutlass-render blur"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cutlass-render blur"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            pipeline,
            layout,
            pool,
        }
    }

    /// Blur `first` in place by `radius`, rows then columns, through
    /// `second`. Both are canvas-sized storage textures.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        first: &wgpu::TextureView,
        second: &wgpu::TextureView,
        size: (u32, u32),
        radius: u32,
    ) {
        if radius == 0 {
            return;
        }
        let pass = |encoder: &mut wgpu::CommandEncoder,
                    source: &wgpu::TextureView,
                    target: &wgpu::TextureView,
                    rows: bool| {
            let mut bytes = Vec::with_capacity(16);
            for value in [radius, u32::from(rows), size.0, size.1] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            let buffer = self
                .pool
                .uniform(device, queue, "cutlass-render blur params", 16, &bytes);
            let group = self.pool.group(
                device,
                "cutlass-render blur",
                &self.layout,
                &[
                    (0, Bind::View(source)),
                    (1, Bind::View(target)),
                    (2, Bind::Buffer(&buffer)),
                ],
            );
            let lines = if rows { size.1 } else { size.0 };
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cutlass-render blur"),
                timestamp_writes: None,
            });
            compute.set_pipeline(&self.pipeline);
            compute.set_bind_group(0, &group, &[]);
            compute.dispatch_workgroups(lines.div_ceil(64), 1, 1);
        };
        pass(encoder, first, second, true);
        pass(encoder, second, first, false);
    }
}

/// A canvas-sized texture the layer pipeline draws into and the blur reads
/// and writes.
pub(crate) fn scratch(
    pool: &crate::pool::Pool,
    device: &wgpu::Device,
    size: (u32, u32),
) -> wgpu::TextureView {
    pool.texture(
        device,
        "cutlass-render blur scratch",
        crate::pool::TextureKey {
            size,
            format: CANVAS_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING,
        },
    )
    .1
}
