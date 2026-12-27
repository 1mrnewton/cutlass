//! A canvas-sized box blur, as the CPU backdrop draws it.
//!
//! Rows are blurred, then columns. Each output is the window of `2r + 1`
//! samples around it, an edge sample repeated past the edge, summed and
//! divided with the remainder dropped, on all four channels. One invocation
//! walks one row or column with a running sum, so the cost does not grow
//! with the radius. Sums of whole byte values stay exact in `f32`.

use crate::CANVAS_FORMAT;
use crate::pool::Bind;

/// Rows' running sums of whole byte values, all four channels.
const SUMS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;

const SHADER: &str = include_str!("../shaders/blur.wgsl");
const DEFOCUS: &str = include_str!("../shaders/defocus.wgsl");
const DEFOCUS_SUMS: &str = include_str!("../shaders/defocus_sums.wgsl");
const MOVE_BLUR: &str = include_str!("../shaders/move_blur.wgsl");
/// The move blur pass's uniform: each step's map, three rows of sixteen
/// bytes, then the size and the most taps.
const MOVE_BLUR_PARAMS: u64 = 16 * (3 * (cutlass_eval::MOVE_BLUR_STEPS as u64 + 1) + 1);
/// The defocus pass's uniform: the field, the size, the iris and its nine
/// edges, sixteen bytes each.
const DEFOCUS_PARAMS: u64 = 16 * (3 + 9);

pub(crate) struct Blurs {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// The disc that softens a clip off the camera's focus, as wide at
    /// each pixel as its field says, and the rows' running sums it reads.
    defocus: wgpu::ComputePipeline,
    defocus_layout: wgpu::BindGroupLayout,
    defocus_sums: wgpu::ComputePipeline,
    defocus_sums_layout: wgpu::BindGroupLayout,
    /// The smear of a clip's move blur along each point's path.
    move_blur: wgpu::ComputePipeline,
    move_blur_layout: wgpu::BindGroupLayout,
    pool: std::sync::Arc<crate::pool::Pool>,
}

impl Blurs {
    pub(crate) fn new(device: &wgpu::Device, pool: std::sync::Arc<crate::pool::Pool>) -> Self {
        let (pipeline, layout) = compute(
            device,
            "cutlass-render blur",
            SHADER,
            16,
            CANVAS_FORMAT,
            false,
        );
        let (defocus, defocus_layout) = compute(
            device,
            "cutlass-render defocus",
            DEFOCUS,
            DEFOCUS_PARAMS,
            CANVAS_FORMAT,
            true,
        );
        let (defocus_sums, defocus_sums_layout) = compute(
            device,
            "cutlass-render defocus sums",
            DEFOCUS_SUMS,
            32,
            SUMS_FORMAT,
            false,
        );
        let (move_blur, move_blur_layout) = compute(
            device,
            "cutlass-render move blur",
            MOVE_BLUR,
            MOVE_BLUR_PARAMS,
            CANVAS_FORMAT,
            false,
        );
        Self {
            pipeline,
            layout,
            defocus,
            defocus_layout,
            defocus_sums,
            defocus_sums_layout,
            move_blur,
            move_blur_layout,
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

    /// Draw `first` into `second` softened as a clip off the camera's
    /// focus is: each pixel the mean of a disc as wide as `field` says
    /// there, summed from each row's running sums. Both are `size`
    /// storage textures; `field` is for that size.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn defocus(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        first: &wgpu::TextureView,
        second: &wgpu::TextureView,
        size: (u32, u32),
        field: cutlass_eval::DefocusField,
    ) {
        let mut bytes = Vec::with_capacity(DEFOCUS_PARAMS as usize);
        for value in [field.base, field.across, field.down, field.most] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in [size.0, size.1, 0, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        // The iris, as the CPU path shapes it: its edge count (0 round)
        // and apothem, then each edge's normal.
        let iris = cutlass_eval::Iris::of(field.blades);
        let (count, apothem, edges) = iris.map_or((0, 0, [[0; 2]; 9]), |iris| {
            (i32::from(iris.count), iris.apothem, iris.edges)
        });
        for value in [count, apothem, 0, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for [s, c] in edges {
            for value in [s, c, 0, 0] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let buffer = self.pool.uniform(
            device,
            queue,
            "cutlass-render defocus params",
            DEFOCUS_PARAMS,
            &bytes,
        );
        // Entry i of a row sums its first i pixels, so one wider.
        let (_, sums) = self.pool.texture(
            device,
            "cutlass-render defocus sums",
            crate::pool::TextureKey {
                size: (size.0 + 1, size.1),
                format: SUMS_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                samples: 1,
            },
        );
        let group = self.pool.group(
            device,
            "cutlass-render defocus sums",
            &self.defocus_sums_layout,
            &[
                (0, Bind::View(first)),
                (1, Bind::View(&sums)),
                (2, Bind::Buffer(&buffer)),
            ],
        );
        {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cutlass-render defocus sums"),
                timestamp_writes: None,
            });
            compute.set_pipeline(&self.defocus_sums);
            compute.set_bind_group(0, &group, &[]);
            compute.dispatch_workgroups(size.1.div_ceil(64), 1, 1);
        }
        let group = self.pool.group(
            device,
            "cutlass-render defocus",
            &self.defocus_layout,
            &[
                (0, Bind::View(first)),
                (1, Bind::View(second)),
                (2, Bind::Buffer(&buffer)),
                (3, Bind::View(&sums)),
            ],
        );
        {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cutlass-render defocus"),
                timestamp_writes: None,
            });
            compute.set_pipeline(&self.defocus);
            compute.set_bind_group(0, &group, &[]);
            compute.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
        }
    }
}

impl Blurs {
    /// Draw the first of `views` into the second smeared by a clip's move
    /// blur: each pixel the mean of the taps along its path through
    /// `field`'s steps, as the CPU path draws it. Both are `size` storage
    /// textures; `field` is for that size.
    pub(crate) fn move_blur(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        views: (&wgpu::TextureView, &wgpu::TextureView),
        size: (u32, u32),
        field: &cutlass_eval::MoveBlurField,
    ) {
        let mut bytes = Vec::with_capacity(MOVE_BLUR_PARAMS as usize);
        for map in &field.maps {
            for row in map.chunks(3) {
                for value in row.iter().chain(&[0.0]) {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        for value in [size.0, size.1, cutlass_eval::MOVE_BLUR_TAPS, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let buffer = self.pool.uniform(
            device,
            queue,
            "cutlass-render move blur params",
            MOVE_BLUR_PARAMS,
            &bytes,
        );
        let group = self.pool.group(
            device,
            "cutlass-render move blur",
            &self.move_blur_layout,
            &[
                (0, Bind::View(views.0)),
                (1, Bind::View(views.1)),
                (2, Bind::Buffer(&buffer)),
            ],
        );
        let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cutlass-render move blur"),
            timestamp_writes: None,
        });
        compute.set_pipeline(&self.move_blur);
        compute.set_bind_group(0, &group, &[]);
        compute.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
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
            samples: 1,
        },
    )
    .1
}

/// A compute pipeline reading one texture, writing another and taking a
/// `uniform`-byte uniform, and its layout.
fn compute(
    device: &wgpu::Device,
    label: &'static str,
    shader: &str,
    uniform: u64,
    output: wgpu::TextureFormat,
    reads_sums: bool,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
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
                    format: output,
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
                    min_binding_size: wgpu::BufferSize::new(uniform),
                },
                count: None,
            },
            // Rows' running sums, for the defocus disc.
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ][..if reads_sums { 4 } else { 3 }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    (pipeline, layout)
}
