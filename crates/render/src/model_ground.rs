//! The soft shadow a model lays on the ground under it.
//!
//! The ground is a level plane of the model's own space at its feet, so it
//! tips and turns with the clip. The model as it is posed is drawn from
//! straight below onto a small square, keeping how high its lowest surface
//! is over each texel. One pass spreads that: what touches the ground lays a
//! dark, close shadow and what is higher a wider, fainter one, as under an
//! overcast sky. The square then lies on the ground in the model's own pass,
//! behind what stands in front of it.
//!
//! The square has the same few texels at any size of the canvas, so a small
//! preview and a large export have one shadow. It falls straight down
//! whatever light the clip has.

use cutlass_eval::{ModelFrame, ModelView};
use cutlass_glb::Bounds;

use crate::model::{
    DEPTH_FORMAT, LIGHT_FORMAT, floats, module, over_all, pipeline_layout, texture_entry, turned,
    vertex_layout,
};
use crate::pool::{Bind, Pool, TextureKey};

const SHADER: &str = include_str!("../shaders/model_ground.wgsl");

/// The square's side in texels.
const SIDE: u32 = 80;

/// Shares of the model's size at rest: how far the shadow of what touches
/// the ground spreads, the farthest any does, and the room left round the
/// model for it.
const CLOSE: f64 = 0.045;
const FARTHEST: f64 = 0.5;
/// How much farther it spreads for each unit of height.
const GROWS: f64 = 0.5;
/// How far the wide part spreads: this share of the size, and more for a
/// tall model.
const WIDE: f64 = 0.14;
const WIDE_GROWS: f64 = 0.16;
/// How much the wide part counts, and how dark the darkest is.
const WIDE_COUNTS: f64 = 0.6;
const DARKEST: f64 = 0.5;
/// How fast height thins it: at this many sizes up, half is left.
const HALF_LEFT: f64 = 0.8;
/// The least a shadow spreads, in texels: less would show them.
const LEAST: f64 = 1.5;

/// Where a frame's shadow lies and how its square sees the model.
pub(crate) struct Lie {
    /// Takes a point of the model to the square, as `vs_under` reads it.
    pub(crate) under: ModelView,
    /// The square's corners in the camera's frame, along its rows.
    corners: [[f64; 3]; 4],
    /// From a height in the model's box, 0 to 1, to texels over the ground.
    height: [f64; 2],
    soft: [f64; 8],
}

impl Lie {
    /// `None` for a frame with no shadow, one whose ground is seen from
    /// below, and a model with no size.
    pub(crate) fn of(frame: &ModelFrame) -> Option<Self> {
        let level = frame.ground?;
        let size = |bounds: &Bounds| {
            [0, 1, 2].map(|axis| f64::from(bounds.max[axis]) - f64::from(bounds.min[axis]))
        };
        let [wide, tall, deep] = size(&frame.model.bounds);
        // A thin tall model has a shadow to match its height, not its feet.
        let unit = wide.max(deep).max(tall * 0.3);
        let bounds = &frame.pose.bounds;
        let [posed_wide, posed_tall, posed_deep] = size(bounds);
        let side = posed_wide.max(posed_deep) + 2.0 * FARTHEST * unit;
        if !(unit > 0.0 && side.is_finite() && side > 0.0) {
            return None;
        }
        let low = [0, 1, 2].map(|axis| f64::from(bounds.min[axis]));
        let start = [
            low[0] + (posed_wide - side) / 2.0,
            low[2] + (posed_deep - side) / 2.0,
        ];

        let view = &frame.view;
        // The camera is over the ground when the ground's upward side faces
        // it: from below there is nothing for a shadow to lie on.
        let (turn, _) = turned(&view.to_camera);
        let up = turn.map(|row| row[1]);
        let corners = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
            .map(|[u, v]| view.sees([start[0] + u * side, level, start[1] + v * side]));
        let toward = -(0..3).map(|row| up[row] * corners[0][row]).sum::<f64>();
        if !(toward > 0.0 && corners.iter().flatten().all(|part| part.is_finite())) {
            return None;
        }

        let tall = posed_tall.max(side * 1e-3);
        let texel = side / f64::from(SIDE);
        let over = (low[1] + posed_tall - level).max(0.0);
        let farthest = FARTHEST * unit;
        let texels = |length: f64| (length.min(farthest) / texel).max(LEAST);
        Some(Self {
            under: ModelView {
                to_camera: [
                    [2.0 / side, 0.0, 0.0, -2.0 * start[0] / side - 1.0],
                    [0.0, 0.0, -2.0 / side, 2.0 * start[1] / side + 1.0],
                    [0.0, 1.0 / tall, 0.0, -low[1] / tall],
                ],
                ..*view
            },
            corners,
            height: [tall / texel, (low[1] - level) / texel],
            soft: [
                texels(CLOSE * unit),
                GROWS,
                texels(farthest),
                texels(WIDE * unit + WIDE_GROWS * over),
                texel / (HALF_LEFT * unit),
                WIDE_COUNTS,
                DARKEST,
                0.0,
            ],
        })
    }

    /// How far ahead of the camera each corner is.
    pub(crate) fn ahead(&self) -> [f64; 4] {
        self.corners.map(|corner| -corner[2])
    }

    /// The shader's `View` for `vs_under`, `size` bytes of it.
    pub(crate) fn view_bytes(&self, size: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(size);
        floats(&mut bytes, self.height);
        bytes.resize(size, 0);
        bytes
    }

    /// The corners as `model.wgsl`'s `vs` would place them.
    fn corner_bytes(&self, view: &ModelView, near: f64) -> Vec<u8> {
        let (width, height) = (f64::from(view.canvas.0), f64::from(view.canvas.1));
        let mut bytes = Vec::with_capacity(4 * 16);
        for [x, y, z] in self.corners {
            let ahead = -z;
            floats(
                &mut bytes,
                [
                    2.0 * (view.focal * x + view.shift[0] * ahead) / width,
                    2.0 * (view.focal * y + view.shift[1] * ahead) / height,
                    near,
                    ahead,
                ],
            );
        }
        bytes
    }
}

/// The pipelines that draw a model's shadow.
pub(crate) struct Ground {
    /// The model from below: solid parts, cut-outs, and see-through ones.
    pub(crate) under: [wgpu::RenderPipeline; 3],
    soften: wgpu::RenderPipeline,
    laid: wgpu::RenderPipeline,
    soft_layout: wgpu::BindGroupLayout,
    laid_layout: wgpu::BindGroupLayout,
    smooth: wgpu::Sampler,
    samples: u32,
}

/// A shadow ready to lie in the model's pass.
pub(crate) struct Laid(wgpu::BindGroup);

impl Ground {
    /// `shader` is `model.wgsl`, and `layouts` its frame's and its
    /// material's.
    pub(crate) fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        layouts: [&wgpu::BindGroupLayout; 2],
        samples: u32,
    ) -> Self {
        let label = "cutlass-render model ground";
        let uniform = |binding, size, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let soft_layout = layout(&[
            uniform(0, 32, wgpu::ShaderStages::FRAGMENT),
            texture_entry(1, false),
        ]);
        let laid_layout = layout(&[
            uniform(2, 64, wgpu::ShaderStages::VERTEX),
            texture_entry(3, true),
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ]);
        let ground = module(device, label, SHADER);
        let vertices = [Some(vertex_layout())];
        let pipeline = |layout: &wgpu::PipelineLayout,
                        (module, vertex, fragment): (&wgpu::ShaderModule, &str, &str),
                        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                        see_through: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vertex),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fragment),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: LIGHT_FORMAT,
                        blend: see_through
                            .then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: if buffers.is_empty() {
                        wgpu::PrimitiveTopology::TriangleStrip
                    } else {
                        wgpu::PrimitiveTopology::TriangleList
                    },
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(!see_through),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..wgpu::MultisampleState::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let [frame, material] = layouts;
        let model = pipeline_layout(device, label, &[Some(frame), Some(material)]);
        let under = [
            ("fs_under_solid", false),
            ("fs_under_mask", false),
            ("fs_under_blend", true),
        ]
        .map(|(entry, thin)| pipeline(&model, (shader, "vs_under", entry), &vertices, thin));
        let soften = over_all(
            device,
            label,
            &ground,
            "fs_soft",
            &pipeline_layout(device, label, &[Some(&soft_layout)]),
            LIGHT_FORMAT,
        );
        let laid = pipeline(
            &pipeline_layout(device, label, &[Some(&laid_layout)]),
            (&ground, "vs_ground", "fs_ground"),
            &[],
            true,
        );
        let smooth = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        Self {
            under,
            soften,
            laid,
            soft_layout,
            laid_layout,
            smooth,
            samples,
        }
    }

    /// Draw `lie`'s shadow: `parts` draws the model from below in a pass of
    /// its own, and what comes back lies in the pass of `frame`, whose
    /// nearest depth is `near`.
    pub(crate) fn shade(
        &self,
        (device, queue, pool): (&wgpu::Device, &wgpu::Queue, &Pool),
        encoder: &mut wgpu::CommandEncoder,
        lie: &Lie,
        (frame, near): (&ModelFrame, f64),
        parts: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) -> Laid {
        let label = "cutlass-render model ground";
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let passing = attachment | wgpu::TextureUsages::TRANSIENT_ATTACHMENT;
        let key = |format, usage, samples| TextureKey {
            size: (SIDE, SIDE),
            format,
            usage,
            samples,
        };
        let read = key(
            LIGHT_FORMAT,
            attachment | wgpu::TextureUsages::TEXTURE_BINDING,
            1,
        );
        let samples = pool.attachment(device, label, key(LIGHT_FORMAT, passing, self.samples));
        let depth = pool.attachment(device, label, key(DEPTH_FORMAT, passing, self.samples));
        // Dead once the model's own pass has read the shade.
        let under = pool.passing(device, "cutlass-render model ground under", read);
        let shade = pool.passing(device, "cutlass-render model ground shade", read);
        crate::model::ready_to_resolve(encoder, &under);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &samples,
                    depth_slice: None,
                    resolve_target: Some(&under),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            parts(&mut pass);
        }
        let mut bytes = Vec::with_capacity(32);
        floats(&mut bytes, lie.soft);
        let soft = pool.uniform(device, queue, label, 32, &bytes);
        let reads = pool.group(
            device,
            label,
            &self.soft_layout,
            &[(0, Bind::Buffer(&soft)), (1, Bind::View(&under))],
        );
        crate::model::fill(encoder, label, &self.soften, Some(&reads), &shade);
        let corners = lie.corner_bytes(&frame.view, near);
        let corners = pool.uniform(device, queue, label, 64, &corners);
        Laid(pool.group(
            device,
            label,
            &self.laid_layout,
            &[
                (2, Bind::Buffer(&corners)),
                (3, Bind::View(&shade)),
                (4, Bind::Sampler(&self.smooth)),
            ],
        ))
    }

    /// Lay the shadow in the model's pass, after what hides it.
    pub(crate) fn lay(&self, pass: &mut wgpu::RenderPass<'_>, laid: &Laid) {
        pass.set_pipeline(&self.laid);
        pass.set_bind_group(0, &laid.0, &[]);
        pass.draw(0..4, 0..1);
    }
}
