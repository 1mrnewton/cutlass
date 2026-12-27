//! The mesh pass: a 3D model as its clip's camera sees it.
//!
//! The model's vertices, triangles and textures are uploaded once and kept
//! (see [`crate::model_store`]). A frame draws them onto a picture the size
//! of its target, with a depth buffer and four samples a pixel: solid parts
//! and cut-outs in any order, then see-through ones from the farthest to the
//! nearest. All of it is in linear light, which `Rgba16Float` holds; one
//! last pass codes the picture as the canvas holds pictures.
//!
//! Depth runs backwards, 1 at the near plane to 0 without end, which spreads
//! floating point's precision evenly over the distance. What crosses the
//! camera's plane is cut at the near plane by the GPU.
//!
//! An animation moves whole parts by their nodes. What it bends, by joints
//! and morph targets, the vertex shader bends; see [`crate::model_bend`].
//!
//! The light on a surface is all from the room the model stands in; see
//! [`crate::model_room`].
//!
//! A clip can ask for a soft shadow on the ground; see
//! [`crate::model_ground`].
//!
//! There is no CPU twin. A device that cannot draw this way says so with
//! [`RenderError::Model`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cutlass_eval::{ModelFrame, ModelView};
use cutlass_glb::{
    AlphaMode, Filter, Image, Material, Model, Primitive, Sampler, TextureUse, Wrap,
};
use wgpu::util::DeviceExt as _;

use crate::model_bend::{Moving, Shown, Still};
use crate::model_ground::{Ground, Lie};
use crate::model_room::Rooms;
use crate::model_store::{Kept, Part};
use crate::pool::{Bind, Pool, TextureKey};
use crate::{CANVAS_FORMAT, RenderError, layer};

const SHADER: &str = include_str!("../shaders/model.wgsl");
const FINAL: &str = include_str!("../shaders/model_final.wgsl");
const MIPS: &str = include_str!("../shaders/model_mips.wgsl");

pub(crate) const LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Colours, and plain numbers.
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DATA_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SAMPLES: u32 = 4;

/// Bytes of a vertex: a place in floats, a normal in shorts, two sets of
/// texture coordinates in floats, and a colour and a tangent in shorts.
const VERTEX: u64 = 12 + 8 + 16 + 8 + 8;
/// The most bytes of a texture handed to the GPU in one piece.
const PIECE: usize = 8 << 20;
/// Bytes in the shader's `View`, `Part` and `Look`.
const VIEW: u64 = 8 * 16;
const PART: u64 = 10 * 16;
const LOOK: u64 = 13 * 16;

/// What a texture's texels mean, which decides how smaller copies of it are
/// made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Holds {
    Color,
    Data,
    Normals,
}

impl Holds {
    const ALL: [Self; 3] = [Self::Color, Self::Data, Self::Normals];

    fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::Color => COLOR_FORMAT,
            Self::Data | Self::Normals => DATA_FORMAT,
        }
    }

    fn entry(self) -> &'static str {
        match self {
            Self::Color => "fs_color",
            Self::Data => "fs_data",
            Self::Normals => "fs_normals",
        }
    }
}

/// A material's textures in the order the shader has them.
fn slots(material: &Material) -> [(Option<TextureUse>, Holds, f32); 5] {
    [
        (material.base_color_texture, Holds::Color, 1.0),
        (material.metallic_roughness_texture, Holds::Data, 1.0),
        (
            material.normal_texture,
            Holds::Normals,
            material.normal_scale,
        ),
        (
            material.occlusion_texture,
            Holds::Data,
            material.occlusion_strength,
        ),
        (material.emissive_texture, Holds::Color, 1.0),
    ]
}

/// Which triangles are left out: those facing away, those facing the
/// viewer, or none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hide {
    None,
    /// The clockwise ones.
    Back,
    Front,
}

/// One way of drawing a part's surface, for each [`Hide`].
struct Surface([wgpu::RenderPipeline; 3]);

impl Surface {
    fn hiding(&self, hide: Hide) -> &wgpu::RenderPipeline {
        let [none, back, front] = &self.0;
        match hide {
            Hide::None => none,
            Hide::Back => back,
            Hide::Front => front,
        }
    }
}

pub(crate) struct Meshes {
    solid: Surface,
    masked: Surface,
    blended: Surface,
    last: wgpu::RenderPipeline,
    /// One for each of [`Holds::ALL`].
    mips: [wgpu::RenderPipeline; 3],
    pub(crate) rooms: Rooms,
    ground: Ground,
    frame_layout: wgpu::BindGroupLayout,
    material_layout: wgpu::BindGroupLayout,
    /// One texture: what the last pass and the smaller copies read.
    picture_layout: wgpu::BindGroupLayout,
    samples: u32,
    pool: Arc<Pool>,
}

/// One part as this frame draws it.
struct Drawn<'a> {
    part: &'a Part,
    material: &'a Material,
    /// Its middle's distance ahead of the camera.
    ahead: f64,
    mirrored: bool,
    /// Its record in the shader's uniforms.
    record: Vec<u8>,
}

/// Runs `make` and says what the device refused in it, instead of stopping
/// the program as wgpu does with an error no one looks for.
pub(crate) fn watched<T>(device: &wgpu::Device, make: impl FnOnce() -> T) -> Result<T, String> {
    let scopes = [
        wgpu::ErrorFilter::Internal,
        wgpu::ErrorFilter::OutOfMemory,
        wgpu::ErrorFilter::Validation,
    ]
    .map(|filter| device.push_error_scope(filter));
    let made = make();
    let mut refused = None;
    for scope in scopes.into_iter().rev() {
        let error = pollster::block_on(scope.pop());
        refused = refused.or(error);
    }
    match refused {
        Some(wgpu::Error::OutOfMemory { .. }) => {
            Err("the GPU has not enough memory for it".to_owned())
        }
        Some(error) => Err(error.to_string()),
        None => Ok(made),
    }
}

pub(crate) fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// How a vertex of `VERTEX` bytes is read.
pub(crate) fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Snorm16x4,
        2 => Float32x4,
        3 => Unorm16x4,
        4 => Snorm16x4
    ];
    wgpu::VertexBufferLayout {
        array_stride: VERTEX,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    }
}

pub(crate) fn module(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

pub(crate) fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: layouts,
        immediate_size: 0,
    })
}

/// A pass over a whole picture: `entry` of `module`.
pub(crate) fn over_all(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry: &str,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(format.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Ready `target` for a pass that resolves its samples into it. Direct3D 12
/// wants a new picture cleared or copied to before anything else is done with
/// it, and a resolve is neither: a Radeon then reads it back as empty, however
/// often it is resolved into. Other systems have no such rule.
pub(crate) fn ready_to_resolve(encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
    if !cfg!(target_os = "windows") {
        return;
    }
    drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("cutlass-render ready to resolve"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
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
    }));
}

/// Clear `target` and run `pipeline` over all of it.
pub(crate) fn fill(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::RenderPipeline,
    reads: Option<&wgpu::BindGroup>,
    target: &wgpu::TextureView,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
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
    pass.set_pipeline(pipeline);
    if let Some(reads) = reads {
        pass.set_bind_group(0, reads, &[]);
    }
    pass.draw(0..3, 0..1);
}

impl Meshes {
    /// The pass on `device`, or why the device cannot run it: a shader or a
    /// picture format, at four samples, that it does not take.
    pub(crate) fn new(device: &wgpu::Device, pool: Arc<Pool>) -> Result<Self, String> {
        Self::sampled(device, pool, SAMPLES)
    }

    fn sampled(device: &wgpu::Device, pool: Arc<Pool>, samples: u32) -> Result<Self, String> {
        watched(device, || {
            let meshes = Self::build(device, pool, samples);
            // A pipeline can be taken where its pictures are not.
            for key in meshes.pictures((4, 4)) {
                let _ = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("cutlass-render model trial"),
                    size: wgpu::Extent3d {
                        width: 4,
                        height: 4,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: key.samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: key.format,
                    usage: key.usage,
                    view_formats: &[],
                });
            }
            meshes
        })
        .map_err(|reason| format!("this GPU cannot draw 3D models ({reason})"))
    }

    /// The pictures a frame of `size` draws in: the light at each sample,
    /// the depth at each sample, and the light at each pixel. The first two
    /// are never read, so a GPU that draws in tiles need not store them.
    fn pictures(&self, size: (u32, u32)) -> [TextureKey; 3] {
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let passing = attachment | wgpu::TextureUsages::TRANSIENT_ATTACHMENT;
        let picture = |format, usage, samples| TextureKey {
            size,
            format,
            usage,
            samples,
        };
        [
            picture(LIGHT_FORMAT, passing, self.samples),
            picture(DEPTH_FORMAT, passing, self.samples),
            picture(
                LIGHT_FORMAT,
                attachment | wgpu::TextureUsages::TEXTURE_BINDING,
                1,
            ),
        ]
    }

    fn build(device: &wgpu::Device, pool: Arc<Pool>, samples: u32) -> Self {
        let uniform = |binding, size, moves| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: moves,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        // What bends the vertices: the model's lists, and the frame's.
        let numbers = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render model frame"),
            entries: &[
                uniform(0, VIEW, false),
                uniform(1, PART, true),
                numbers(2),
                numbers(3),
            ],
        });
        // The look, then each texture and its sampler.
        let mut looks = vec![uniform(0, LOOK, false)];
        for slot in 0..5 {
            looks.push(texture_entry(slot * 2 + 1, true));
            looks.push(wgpu::BindGroupLayoutEntry {
                binding: slot * 2 + 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render model material"),
            entries: &looks,
        });
        let picture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render model picture"),
            entries: &[texture_entry(0, false)],
        });
        let rooms = Rooms::new(device);
        let shader = module(device, "cutlass-render model", SHADER);
        let layout = pipeline_layout(
            device,
            "cutlass-render model",
            &[
                Some(&frame_layout),
                Some(&material_layout),
                Some(&rooms.layout),
            ],
        );
        let surface = |entry: &str, see_through: bool| {
            let blend = see_through.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
            let pipeline = |hide: Option<wgpu::Face>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("cutlass-render model"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[Some(vertex_layout())],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: LIGHT_FORMAT,
                            blend,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: hide,
                        ..wgpu::PrimitiveState::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(!see_through),
                        // Nearer is larger; of two at one depth the later
                        // one shows, as a decal over a wall means to.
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
            Surface([
                pipeline(None),
                pipeline(Some(wgpu::Face::Back)),
                pipeline(Some(wgpu::Face::Front)),
            ])
        };
        let (solid, masked, blended) = (
            surface("fs_solid", false),
            surface("fs_mask", false),
            surface("fs_blend", true),
        );
        let ground = Ground::new(device, &shader, [&frame_layout, &material_layout], samples);
        let reads = pipeline_layout(
            device,
            "cutlass-render model picture",
            &[Some(&picture_layout)],
        );
        let last = over_all(
            device,
            "cutlass-render model final",
            &module(device, "cutlass-render model final", FINAL),
            "fs",
            &reads,
            CANVAS_FORMAT,
        );
        let halve = module(device, "cutlass-render model mips", MIPS);
        let mips = Holds::ALL.map(|holds| {
            over_all(
                device,
                "cutlass-render model mips",
                &halve,
                holds.entry(),
                &reads,
                holds.format(),
            )
        });
        Self {
            solid,
            masked,
            blended,
            last,
            mips,
            rooms,
            ground,
            frame_layout,
            material_layout,
            picture_layout,
            samples,
            pool,
        }
    }

    /// Put `model` on the GPU, on any thread. The commands that make its
    /// textures' smaller copies are left in [`Kept::copies`] for the first
    /// frame that draws it, which sends them by themselves: were they part
    /// of the frame, one that fails would leave a kept model without them.
    pub(crate) fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &Model,
    ) -> Result<Kept, RenderError> {
        watched(device, || self.kept(device, queue, model)).map_err(RenderError::Model)?
    }

    fn kept(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &Model,
    ) -> Result<Kept, RenderError> {
        let Packed {
            vertices,
            indices,
            meshes,
            still,
        } = packed(model, device.limits().max_buffer_size)?;
        let mut bytes = (vertices.len() + indices.len()) as u64;
        let buffer = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let vertices = buffer(
            "cutlass-render model vertices",
            &vertices,
            wgpu::BufferUsages::VERTEX,
        );
        let indices = buffer(
            "cutlass-render model indices",
            &indices,
            wgpu::BufferUsages::INDEX,
        );

        let (still, size) = still.texture(device, queue)?;
        bytes += size;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cutlass-render model textures"),
        });
        let mut picture = |width, height, rgba: &[u8], holds| {
            let (view, size) =
                self.texture(device, queue, &mut encoder, (width, height), rgba, holds)?;
            bytes += size;
            Ok::<_, RenderError>(view)
        };
        let white = picture(1, 1, &[255; 4], Holds::Data)?;
        // One picture can be a colour in one place and numbers in another.
        let mut images: HashMap<(usize, Holds), wgpu::TextureView> = HashMap::new();
        let mut samplers: Vec<(Sampler, wgpu::Sampler)> = Vec::new();
        let mut materials = Vec::with_capacity(model.materials.len());
        for material in &model.materials {
            let mut held = Vec::with_capacity(5);
            for (used, holds, _) in slots(material) {
                let texture = used.and_then(|used| model.textures.get(used.texture));
                let wanted = texture.map(|texture| texture.sampler).unwrap_or_default();
                let sampler = match samplers.iter().find(|(made, _)| *made == wanted) {
                    Some((_, sampler)) => sampler.clone(),
                    None => {
                        let sampler = sampler(device, wanted);
                        samplers.push((wanted, sampler.clone()));
                        sampler
                    }
                };
                let view = match texture {
                    None => white.clone(),
                    Some(texture) => match images.get(&(texture.image, holds)) {
                        Some(view) => view.clone(),
                        None => {
                            let Some(image) = model.images.get(texture.image) else {
                                return Err(RenderError::Model(
                                    "a texture has no picture".to_owned(),
                                ));
                            };
                            let rgba = texels(image, holds);
                            let view = picture(image.width, image.height, &rgba, holds)?;
                            images.insert((texture.image, holds), view.clone());
                            view
                        }
                    },
                };
                held.push((view, sampler));
            }
            let look = buffer(
                "cutlass-render model look",
                &look_bytes(material),
                wgpu::BufferUsages::UNIFORM,
            );
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: look.as_entire_binding(),
            }];
            for (slot, (view, sampler)) in (0..).zip(&held) {
                entries.push(wgpu::BindGroupEntry {
                    binding: slot * 2 + 1,
                    resource: wgpu::BindingResource::TextureView(view),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: slot * 2 + 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                });
            }
            materials.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cutlass-render model material"),
                layout: &self.material_layout,
                entries: &entries,
            }));
        }
        bytes += LOOK * materials.len() as u64;
        Ok(Kept {
            vertices,
            indices,
            meshes,
            still,
            materials,
            bytes,
            copies: Mutex::new(Some(encoder.finish())),
        })
    }

    /// A picture with every smaller copy of it, and its bytes.
    fn texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (width, height): (u32, u32),
        rgba: &[u8],
        holds: Holds,
    ) -> Result<(wgpu::TextureView, u64), RenderError> {
        let [color, data, normals] = &self.mips;
        let mips = match holds {
            Holds::Color => color,
            Holds::Data => data,
            Holds::Normals => normals,
        };
        layer::check(device, width, height, rgba.len(), 4)?;
        let levels = width.max(height).ilog2() + 1;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cutlass-render model texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: holds.format(),
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        // The queue is locked while a piece is copied, and another thread may
        // have a frame to send.
        let row = width as usize * 4;
        let rows = (PIECE / row).max(1);
        for (top, piece) in (0..height).step_by(rows).zip(rgba.chunks(row * rows)) {
            let tall = (piece.len() / row) as u32;
            layer::write_rows(queue, &texture, top, (width, tall), piece, 4);
        }
        let level = |base_mip_level| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level,
                mip_level_count: Some(1),
                ..wgpu::TextureViewDescriptor::default()
            })
        };
        let mut bytes = 0;
        for smaller in 0..levels {
            let side = |full: u32| u64::from((full >> smaller).max(1));
            bytes += side(width) * side(height) * 4;
            if smaller == 0 {
                continue;
            }
            let reads = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cutlass-render model mips"),
                layout: &self.picture_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&level(smaller - 1)),
                }],
            });
            fill(
                encoder,
                "cutlass-render model mips",
                mips,
                Some(&reads),
                &level(smaller),
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok((view, bytes))
    }

    /// Clear `target`, `size` pixels large and all of the frame's canvas,
    /// and draw the model into it from what is `kept` of it, in the `room`
    /// its light names, from [`Rooms::of`].
    pub(crate) fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &ModelFrame,
        (kept, room): (&Kept, &wgpu::BindGroup),
        (target, size): (&wgpu::TextureView, (u32, u32)),
    ) -> Result<(), RenderError> {
        let mut moving = Moving::default();
        let lie = Lie::of(frame);
        let near = near_plane(frame, lie.as_ref());
        let lie = lie.zip(near);
        let mut under: [Vec<Drawn<'_>>; 3] = Default::default();
        let (view, [solid, masked, blended]) = match near {
            Some(near) => {
                moving = Moving::of(&frame.pose);
                let seen = arranged(frame, &frame.view, kept, &mut moving)?;
                if let Some((lie, _)) = &lie {
                    under = arranged(frame, &lie.under, kept, &mut moving)?;
                    // Of two see-through ones the lower goes over the higher.
                    under[2].reverse();
                }
                (view_bytes(frame, near), seen)
            }
            None => (vec![0; VIEW as usize], Default::default()),
        };

        // Every part's record in one buffer, each a whole step apart.
        let step = PART.next_multiple_of(u64::from(
            device.limits().min_uniform_buffer_offset_alignment.max(1),
        ));
        let seen = solid.len() + masked.len() + blended.len();
        let count = seen + under.iter().map(Vec::len).sum::<usize>();
        let mut records = Vec::with_capacity(count.max(1) * step as usize);
        let all = solid.iter().chain(&masked).chain(&blended);
        for part in all.chain(under.iter().flatten()) {
            records.extend_from_slice(&part.record);
            records.resize(records.len().next_multiple_of(step as usize), 0);
        }
        records.resize(records.len().max(step as usize), 0);
        let limit = device.limits().max_buffer_size.min(u64::from(u32::MAX));
        if records.len() as u64 > limit {
            return Err(RenderError::Model("it has too many parts".to_owned()));
        }
        let pool = &self.pool;
        let view = pool.uniform(device, queue, "cutlass-render model view", VIEW, &view);
        let parts = pool.uniform(
            device,
            queue,
            "cutlass-render model parts",
            records.len() as u64,
            &records,
        );
        let moving = moving.texture(pool, device, queue)?;
        let window = wgpu::BufferSize::new(PART).unwrap_or(wgpu::BufferSize::MIN);
        let sharing = |view: &wgpu::Buffer| {
            pool.group(
                device,
                "cutlass-render model frame",
                &self.frame_layout,
                &[
                    (0, Bind::Buffer(view)),
                    (1, Bind::Window(&parts, window)),
                    (2, Bind::View(&kept.still)),
                    (3, Bind::View(moving.as_ref().unwrap_or(&kept.still))),
                ],
            )
        };
        let shared = sharing(&view);
        let shadow = lie.map(|(lie, near)| {
            let view = pool.uniform(
                device,
                queue,
                "cutlass-render model view",
                VIEW,
                &lie.view_bytes(VIEW as usize),
            );
            let shared = sharing(&view);
            let place = (device, queue, pool.as_ref());
            self.ground
                .shade(place, encoder, &lie, (frame, near), |pass| {
                    pass.set_vertex_buffer(0, kept.vertices.slice(..));
                    pass.set_index_buffer(kept.indices.slice(..), wgpu::IndexFormat::Uint32);
                    // Their records come after those of the parts seen.
                    let mut at = seen as u32 * step as u32;
                    for (pipeline, parts) in self.ground.under.iter().zip(&under) {
                        pass.set_pipeline(pipeline);
                        for drawn in parts {
                            pass.set_bind_group(0, &shared, &[at]);
                            at += step as u32;
                            let part = drawn.part;
                            let Some(material) = kept.materials.get(part.material) else {
                                continue;
                            };
                            pass.set_bind_group(1, material, &[]);
                            let corners = part.first..part.first + part.count;
                            pass.draw_indexed(corners, part.base, 0..1);
                        }
                    }
                })
        });

        let [samples, depth, light] = self.pictures(size);
        let samples = pool.attachment(device, "cutlass-render model samples", samples);
        let depth = pool.attachment(device, "cutlass-render model depth", depth);
        // Only the last pass below reads it, so every model shares one.
        let light = pool.passing(device, "cutlass-render model light", light);
        ready_to_resolve(encoder, &light);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cutlass-render model"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &samples,
                    depth_slice: None,
                    resolve_target: Some(&light),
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
            pass.set_vertex_buffer(0, kept.vertices.slice(..));
            pass.set_bind_group(2, room, &[]);
            pass.set_index_buffer(kept.indices.slice(..), wgpu::IndexFormat::Uint32);
            let mut at = 0_u32;
            let mut paint = |pass: &mut wgpu::RenderPass<'_>,
                             surface: &Surface,
                             parts: &[Drawn<'_>],
                             see_through: bool| {
                for drawn in parts {
                    pass.set_bind_group(0, &shared, &[at]);
                    at += step as u32;
                    let part = drawn.part;
                    let Some(material) = kept.materials.get(part.material) else {
                        continue;
                    };
                    pass.set_bind_group(1, material, &[]);
                    for hide in drawn.passes(see_through) {
                        pass.set_pipeline(surface.hiding(*hide));
                        pass.draw_indexed(part.first..part.first + part.count, part.base, 0..1);
                    }
                }
            };
            paint(&mut pass, &self.solid, &solid, false);
            paint(&mut pass, &self.masked, &masked, false);
            // Glass over the ground shows the shadow through it.
            if let Some(shadow) = &shadow {
                self.ground.lay(&mut pass, shadow);
            }
            paint(&mut pass, &self.blended, &blended, true);
        }
        let reads = pool.group(
            device,
            "cutlass-render model picture",
            &self.picture_layout,
            &[(0, Bind::View(&light))],
        );
        fill(
            encoder,
            "cutlass-render model final",
            &self.last,
            Some(&reads),
            target,
        );
        Ok(())
    }
}

impl Drawn<'_> {
    /// What to hide in each of the part's passes. A see-through part with
    /// two sides shows its far one first, through the near one.
    fn passes(&self, see_through: bool) -> &'static [Hide] {
        match (self.material.double_sided, see_through, self.mirrored) {
            (true, false, _) => &[Hide::None],
            (true, true, false) => &[Hide::Front, Hide::Back],
            (true, true, true) => &[Hide::Back, Hide::Front],
            (false, _, false) => &[Hide::Back],
            // Mirrored, a front runs clockwise.
            (false, _, true) => &[Hide::Front],
        }
    }
}

/// The distance ahead of the camera that nothing nearer is drawn at, for the
/// model and its shadow, if it has one. `None` when all of the model is
/// behind the camera.
fn near_plane(frame: &ModelFrame, shadow: Option<&Lie>) -> Option<f64> {
    let (min, max) = (frame.pose.bounds.min, frame.pose.bounds.max);
    let (mut nearest, mut farthest) = (f64::INFINITY, 0.0_f64);
    for corner in 0..8 {
        let point = [0, 1, 2].map(|axis| {
            let side = if corner >> axis & 1 == 0 { min } else { max };
            f64::from(side[axis])
        });
        let ahead = -frame.view.sees(point)[2];
        if !ahead.is_finite() {
            return None;
        }
        nearest = nearest.min(ahead);
        farthest = farthest.max(ahead);
    }
    if farthest > 0.0 {
        for ahead in shadow.into_iter().flat_map(Lie::ahead) {
            nearest = nearest.min(ahead);
            farthest = farthest.max(ahead);
        }
    }
    // Well short of the box, which depth without a far end can afford.
    let near = (nearest / 2.0).max(farthest * 1e-4);
    (near > 0.0).then_some(near)
}

pub(crate) fn floats(bytes: &mut Vec<u8>, values: impl IntoIterator<Item = f64>) {
    for value in values {
        bytes.extend_from_slice(&(value as f32).to_le_bytes());
    }
}

/// The shader's `View`.
fn view_bytes(frame: &ModelFrame, near: f64) -> Vec<u8> {
    let ModelView {
        turn,
        focal,
        shift,
        canvas,
        ..
    } = frame.view;
    let (width, height) = (f64::from(canvas.0), f64::from(canvas.1));
    let mut bytes = Vec::with_capacity(VIEW as usize);
    floats(
        &mut bytes,
        [
            2.0 * focal / width,
            2.0 * focal / height,
            2.0 * shift[0] / width,
            2.0 * shift[1] / height,
            near,
            f64::from(frame.light.room.shine),
            0.0,
            0.0,
        ],
    );
    // From the camera's frame back to the canvas's space, then the room's.
    for rows in [frame.light.room_rows(), frame.light.key_rows()] {
        for row in rows {
            let [x, y, z] = turn.map(|to| to[0] * row[0] + to[1] * row[1] + to[2] * row[2]);
            floats(&mut bytes, [x, y, z, 0.0]);
        }
    }
    bytes
}

/// The parts this frame draws as `view` sees them: solid, cut out, and see-through, the last
/// from the farthest to the nearest. What bends them goes to `moving`,
/// which has the pose's joints.
fn arranged<'a>(
    frame: &'a ModelFrame,
    view: &ModelView,
    kept: &'a Kept,
    moving: &mut Moving,
) -> Result<[Vec<Drawn<'a>>; 3], RenderError> {
    let model = &frame.model;
    let pose = &frame.pose;
    let mut lists: [Vec<Drawn<'a>>; 3] = Default::default();
    // What joints move is in the model's space already.
    let whole = Placed::new(view, &IDENTITY);
    for (at, &node) in model.draws.iter().enumerate() {
        let (Some(from), Some(place)) = (model.nodes.get(node), frame.pose.nodes.get(node)) else {
            continue;
        };
        let Some(parts) = from.mesh.and_then(|mesh| kept.meshes.get(mesh)) else {
            continue;
        };
        let used = pose.draws.get(at);
        let weights = used.and_then(|draw| pose.weights.get(draw.weights.clone()));
        let weights = weights.unwrap_or(&[]);
        let shown = if weights.is_empty() {
            Shown::default()
        } else {
            moving.shown(weights)?
        };
        let joints = used
            .and_then(|draw| Some((draw.joints.start, pose.joints.get(draw.joints.clone())?)))
            .filter(|(_, joints)| !joints.is_empty());
        let own = Placed::new(view, place);
        for part in parts {
            let (placed, start, joints) = match joints {
                Some((start, joints)) if part.bend.has_joints() => {
                    let mirrored = whole.mirrored != part.bend.turned_over(joints);
                    (
                        Placed { mirrored, ..whole },
                        Some(Moving::joint(start)?),
                        Some(joints),
                    )
                }
                _ => (own, None, None),
            };
            let Some(material) = model.materials.get(part.material) else {
                continue;
            };
            let [x, y, z] = part.bend.middle(part.middle, weights, joints);
            let [_, _, row] = placed.rows;
            let ahead = -(row[0] * x + row[1] * y + row[2] * z + row[3]);
            let bends = part.bend.record(part.base as u32, start, shown);
            let Some(record) = placed.record(part, bends) else {
                continue;
            };
            let list = match material.alpha {
                AlphaMode::Opaque => 0,
                AlphaMode::Mask(_) => 1,
                AlphaMode::Blend => 2,
            };
            lists[list].push(Drawn {
                part,
                material,
                ahead,
                mirrored: placed.mirrored,
                record,
            });
        }
    }
    lists[2].sort_by(|a, b| b.ahead.total_cmp(&a.ahead));
    Ok(lists)
}

const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// How the vertices of a part get to the camera's frame.
#[derive(Clone, Copy)]
struct Placed {
    rows: [[f64; 4]; 3],
    turn: [[f64; 3]; 3],
    mirrored: bool,
}

impl Placed {
    fn new(view: &ModelView, node: &[f32; 16]) -> Self {
        let rows = placed(view, node);
        let (turn, mirrored) = turned(&rows);
        Self {
            rows,
            turn,
            mirrored,
        }
    }

    /// The shader's `Part`. `None` for one with a number too large for it.
    fn record(&self, part: &Part, bends: [[u32; 4]; 3]) -> Option<Vec<u8>> {
        let mut bytes = Vec::with_capacity(PART as usize);
        floats(&mut bytes, self.rows.iter().flatten().copied());
        let finite = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|value| f32::from_le_bytes(*value).is_finite());
        if !finite {
            return None;
        }
        floats(
            &mut bytes,
            self.turn
                .iter()
                .flat_map(|row| [row[0], row[1], row[2], 0.0]),
        );
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let [first, second] = part.uvs;
        floats(
            &mut bytes,
            [flag(first), flag(second), flag(self.mirrored), 0.0],
        );
        let bends = bends.into_iter().flatten();
        bytes.extend(bends.flat_map(u32::to_le_bytes));
        Some(bytes)
    }
}

/// Rows that take a point in a node's space to the camera's frame; `node` is
/// in columns.
fn placed(view: &ModelView, node: &[f32; 16]) -> [[f64; 4]; 3] {
    let node = node.map(f64::from);
    view.to_camera.map(|row| {
        [0, 1, 2, 3].map(|column| {
            let at = column * 4;
            let own = if column == 3 { row[3] } else { 0.0 };
            row[0] * node[at] + row[1] * node[at + 1] + row[2] * node[at + 2] + own
        })
    })
}

/// Rows that turn a normal as `place` turns the surface it stands on, and
/// whether `place` mirrors the surface.
pub(crate) fn turned(place: &[[f64; 4]; 3]) -> ([[f64; 3]; 3], bool) {
    let [a, b, c] = place.map(|row| [row[0], row[1], row[2]]);
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    // The inverse turned over, times the determinant, which is there also
    // when the surface is pressed flat.
    let rows = [cross(b, c), cross(c, a), cross(a, b)];
    let mirrored = a[0] * rows[0][0] + a[1] * rows[0][1] + a[2] * rows[0][2] < 0.0;
    let largest = rows
        .iter()
        .flatten()
        .fold(0.0_f64, |most, part| most.max(part.abs()));
    let size = if mirrored { -1.0 } else { 1.0 } / largest.max(f64::MIN_POSITIVE);
    (rows.map(|row| row.map(|part| part * size)), mirrored)
}

/// The shader's `Look`.
fn look_bytes(material: &Material) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(LOOK as usize);
    floats(&mut bytes, material.base_color.map(f64::from));
    let [r, g, b] = material.emissive.map(f64::from);
    floats(
        &mut bytes,
        [r, g, b, if material.unlit { 1.0 } else { 0.0 }],
    );
    let cutoff = match material.alpha {
        AlphaMode::Mask(cutoff) => cutoff,
        AlphaMode::Opaque | AlphaMode::Blend => 0.0,
    };
    floats(
        &mut bytes,
        [
            f64::from(material.metallic),
            f64::from(material.roughness),
            f64::from(cutoff),
            0.0,
        ],
    );
    for (used, _, strength) in slots(material) {
        let [mut x, mut y] = texture_rows(used.as_ref());
        x[3] = used.map_or(-1.0, |used| used.uv as f64);
        y[3] = f64::from(strength);
        floats(&mut bytes, x.into_iter().chain(y));
    }
    bytes
}

/// The texels of `image` as the GPU gets them. A file may keep anything in
/// the alpha of a normal map; ours says how even the slopes are.
fn texels(image: &Image, holds: Holds) -> Cow<'_, [u8]> {
    let mut texels = Cow::Borrowed(&image.rgba[..]);
    let even = |rgba: &[u8]| rgba.as_chunks::<4>().0.iter().all(|texel| texel[3] == 255);
    if holds == Holds::Normals && !even(&texels) {
        for texel in texels.to_mut().as_chunks_mut::<4>().0 {
            texel[3] = 255;
        }
    }
    texels
}

/// Rows of the map a material puts on its texture coordinates.
fn texture_rows(used: Option<&TextureUse>) -> [[f64; 4]; 2] {
    let Some(used) = used else {
        return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
    };
    let [origin, across, down] =
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(|uv| used.transform.apply(uv).map(f64::from));
    [0, 1].map(|row| {
        [
            across[row] - origin[row],
            down[row] - origin[row],
            origin[row],
            0.0,
        ]
    })
}

/// The largest buffer a 3D model within the reader's default limits is
/// given, in bytes: what the device a window opens has to take, or a file
/// that was brought in could not be drawn there.
#[must_use]
pub fn largest_model_buffer() -> u64 {
    let most = cutlass_glb::limits::Limits::default();
    let (points, corners) = (most.vertices as u64, most.triangles as u64 * 3);
    (points * VERTEX).max(corners * 4)
}

/// A model's vertices, triangles and what bends them as the shader reads
/// them, end to end, and where each part of each mesh is in them.
struct Packed {
    vertices: Vec<u8>,
    indices: Vec<u8>,
    meshes: Vec<Vec<Part>>,
    still: Still,
}

/// `model` for a device whose buffers hold `most` bytes at the most. One
/// too large is refused before any of it is packed.
fn packed(model: &Model, most: u64) -> Result<Packed, RenderError> {
    let all = || model.meshes.iter().flat_map(|mesh| &mesh.primitives);
    let points: usize = all().map(|primitive| primitive.positions.len()).sum();
    let corners: usize = all().map(|primitive| primitive.indices.len()).sum();
    let too_many = |_| RenderError::Model("it has too many points".to_owned());
    // The draw calls count in these.
    let (_, _) = (
        i32::try_from(points).map_err(too_many)?,
        u32::try_from(corners).map_err(too_many)?,
    );
    for size in [points as u64 * VERTEX, corners as u64 * 4] {
        if size > most {
            return Err(RenderError::Model(format!(
                "it has {} MB of points or triangles, and this GPU takes {} MB",
                size >> 20,
                most >> 20
            )));
        }
    }
    let mut vertices = Vec::with_capacity(points * VERTEX as usize);
    let mut indices = Vec::with_capacity(corners * 4);
    let (mut base, mut first) = (0, 0);
    let mut meshes = Vec::with_capacity(model.meshes.len());
    let mut still = Still::default();
    for mesh in &model.meshes {
        let mut parts = Vec::with_capacity(mesh.primitives.len());
        for primitive in &mesh.primitives {
            put_vertices(&mut vertices, primitive);
            indices.extend(
                primitive
                    .indices
                    .iter()
                    .flat_map(|index| index.to_le_bytes()),
            );
            let count = primitive.indices.len() as u32;
            parts.push(Part {
                material: primitive.material,
                first,
                count,
                base,
                middle: middle(&primitive.positions),
                uvs: [0, 1].map(|set: usize| primitive.uvs[set].is_some()),
                bend: still.add(primitive)?,
            });
            first += count;
            base += primitive.positions.len() as i32;
        }
        meshes.push(parts);
    }
    Ok(Packed {
        vertices,
        indices,
        meshes,
        still,
    })
}

fn put_vertices(bytes: &mut Vec<u8>, primitive: &Primitive) {
    let signed = |value: f32| (value.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    let share = |value: f32| (value.clamp(0.0, 1.0) * 65535.0).round() as u16;
    for (at, position) in primitive.positions.iter().enumerate() {
        for value in position {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let [x, y, z] = primitive.normals.get(at).copied().unwrap_or([0.0; 3]);
        for value in [x, y, z, 0.0] {
            bytes.extend_from_slice(&signed(value).to_le_bytes());
        }
        for set in &primitive.uvs {
            let uv = set.as_ref().and_then(|set| set.get(at));
            for value in uv.copied().unwrap_or([0.0; 2]) {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let color = primitive.colors.as_ref().and_then(|colors| colors.get(at));
        for value in color.copied().unwrap_or([1.0; 4]) {
            bytes.extend_from_slice(&share(value).to_le_bytes());
        }
        let tangent = primitive
            .tangents
            .as_ref()
            .and_then(|tangents| tangents.get(at));
        for value in tangent.copied().unwrap_or([0.0; 4]) {
            bytes.extend_from_slice(&signed(value).to_le_bytes());
        }
    }
}

/// The middle of the box around `points`.
fn middle(points: &[[f32; 3]]) -> [f32; 3] {
    let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for point in points {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    // Halves first: the two together can be too large to hold.
    [0, 1, 2].map(|axis| min[axis] / 2.0 + max[axis] / 2.0)
}

fn sampler(device: &wgpu::Device, wanted: Sampler) -> wgpu::Sampler {
    let filter = |filter| match filter {
        Filter::Nearest => wgpu::FilterMode::Nearest,
        Filter::Linear => wgpu::FilterMode::Linear,
    };
    let wrap = |wrap| match wrap {
        Wrap::Repeat => wgpu::AddressMode::Repeat,
        Wrap::Mirror => wgpu::AddressMode::MirrorRepeat,
        Wrap::Clamp => wgpu::AddressMode::ClampToEdge,
    };
    let smooth = [Some(wanted.mag), Some(wanted.min), wanted.mip]
        .iter()
        .all(|filter| *filter == Some(Filter::Linear));
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("cutlass-render model"),
        address_mode_u: wrap(wanted.wrap_u),
        address_mode_v: wrap(wanted.wrap_v),
        mag_filter: filter(wanted.mag),
        min_filter: filter(wanted.min),
        mipmap_filter: match wanted.mip {
            Some(Filter::Linear) => wgpu::MipmapFilterMode::Linear,
            Some(Filter::Nearest) | None => wgpu::MipmapFilterMode::Nearest,
        },
        // Under a half, so that only the full picture is read, and over 0,
        // so that it still tells smaller from larger.
        lod_max_clamp: if wanted.mip.is_some() { 32.0 } else { 0.25 },
        // A floor seen along its length stays sharp.
        anisotropy_clamp: if smooth { 8 } else { 1 },
        ..wgpu::SamplerDescriptor::default()
    })
}

#[cfg(test)]
mod light_tests;
#[cfg(test)]
mod motion_tests;
#[cfg(test)]
mod tests;
