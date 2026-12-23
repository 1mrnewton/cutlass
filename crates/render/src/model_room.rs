//! The rooms 3D models stand in, as cube maps the mesh pass reads.
//!
//! A room is a few numbers (see [`cutlass_eval::ModelRoom`]). The first frame
//! that lights a model with it draws it into a cube map, and gathers from
//! that what mirrors of every roughness and matt surfaces get from each side.
//! The main light has maps of its own, so that turning or raising it is a
//! turn of the direction looked up, and nothing is drawn again.

use std::sync::{Mutex, PoisonError};

use cutlass_eval::{ModelPanel, ModelRoom};
use wgpu::util::DeviceExt as _;

use crate::RenderError;
use crate::model::{LIGHT_FORMAT, fill, floats, module, over_all, pipeline_layout, watched};

const ROOM: &str = include_str!("../shaders/model_room.wgsl");
const SHARE: &str = include_str!("../shaders/model_share.wgsl");

/// Texels along a face of the room as it is first drawn, `FULL` in the
/// shader, and of its sharpest mirror.
const EDGE: u32 = 256;
/// Levels of the mirrored room, from sharp to as rough as surfaces get;
/// `LAST` in the shader is the last.
const LEVELS: u32 = 6;
/// Texels along a face of what matt surfaces get, which has no detail.
const GLOW_EDGE: u32 = 16;
/// Texels along the table of what surfaces send back, `SIDE` in its shader.
const SHARE_EDGE: u32 = 64;
/// Vectors in the shader's `Panel` and before the panels in its `Room`.
const PANELS: usize = ModelRoom::MOST_FILLS + 1;
const ROOM_BYTES: u64 = (3 + 4 * PANELS as u64) * 16;
/// Rooms kept at once: every preset, and some to spare.
const MOST: usize = 6;

const CUBE: wgpu::TextureViewDimension = wgpu::TextureViewDimension::Cube;

pub(crate) struct Rooms {
    /// What the mesh pass reads of a room.
    pub(crate) layout: wgpu::BindGroupLayout,
    from_layout: wgpu::BindGroupLayout,
    room: wgpu::RenderPipeline,
    smaller: wgpu::RenderPipeline,
    shine: wgpu::RenderPipeline,
    glow: wgpu::RenderPipeline,
    share: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    kept: Mutex<Kept>,
}

#[derive(Default)]
struct Kept {
    /// The same for every room.
    shares: Option<wgpu::TextureView>,
    /// The one used last is last.
    rooms: Vec<(ModelRoom, wgpu::BindGroup)>,
    made: u64,
}

/// A cube map being drawn.
struct Cube(wgpu::Texture);

impl Cube {
    fn new(device: &wgpu::Device, edge: u32, levels: u32) -> Self {
        Self(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cutlass-render model room"),
            size: wgpu::Extent3d {
                width: edge,
                height: edge,
                depth_or_array_layers: 6,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: LIGHT_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        }))
    }

    fn whole(&self) -> wgpu::TextureView {
        self.0.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(CUBE),
            ..wgpu::TextureViewDescriptor::default()
        })
    }

    fn level(&self, level: u32) -> wgpu::TextureView {
        self.0.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(CUBE),
            base_mip_level: level,
            mip_level_count: Some(1),
            ..wgpu::TextureViewDescriptor::default()
        })
    }

    /// Draws all six faces of one level.
    fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        level: u32,
        pipeline: &wgpu::RenderPipeline,
        reads: &wgpu::BindGroup,
    ) {
        for face in 0..6 {
            let target = self.0.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                base_array_layer: face,
                array_layer_count: Some(1),
                ..wgpu::TextureViewDescriptor::default()
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cutlass-render model room"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, reads, &[]);
            // The shader tells the face and the level by these.
            pass.draw(face * 3..face * 3 + 3, level..level + 1);
        }
    }
}

fn read_entry(
    binding: u32,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

impl Rooms {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let flat = wgpu::TextureViewDimension::D2;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render model room"),
            entries: &[
                read_entry(0, CUBE),
                read_entry(1, CUBE),
                read_entry(2, CUBE),
                read_entry(3, CUBE),
                read_entry(4, flat),
                sampler_entry(5),
            ],
        });
        let from_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render model room source"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(ROOM_BYTES),
                    },
                    count: None,
                },
                read_entry(1, CUBE),
                sampler_entry(2),
            ],
        });
        let label = "cutlass-render model room";
        let shader = module(device, label, ROOM);
        let reads = pipeline_layout(device, label, &[Some(&from_layout)]);
        let pass = |entry| over_all(device, label, &shader, entry, &reads, LIGHT_FORMAT);
        let label = "cutlass-render model share";
        let share = over_all(
            device,
            label,
            &module(device, label, SHARE),
            "fs",
            &pipeline_layout(device, label, &[]),
            LIGHT_FORMAT,
        );
        Self {
            room: pass("fs_room"),
            smaller: pass("fs_smaller"),
            shine: pass("fs_shine"),
            glow: pass("fs_glow"),
            share,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..wgpu::SamplerDescriptor::default()
            }),
            layout,
            from_layout,
            kept: Mutex::default(),
        }
    }

    /// What the mesh pass reads of `room`. The first time, it is drawn: the
    /// commands go to the GPU at once through `submit`, so that a frame that
    /// fails leaves no empty room behind.
    pub(crate) fn of(
        &self,
        device: &wgpu::Device,
        submit: &dyn Fn(wgpu::CommandBuffer),
        room: &ModelRoom,
    ) -> Result<wgpu::BindGroup, RenderError> {
        // A panic while the lock was held leaves whole entries.
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = kept.rooms.iter().position(|(made, _)| made == room) {
            let entry = kept.rooms.remove(at);
            let group = entry.1.clone();
            kept.rooms.push(entry);
            return Ok(group);
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cutlass-render model room"),
        });
        let had = kept.shares.clone();
        let (group, shares) = watched(device, || {
            let shares = had.unwrap_or_else(|| self.shares(device, &mut encoder));
            // The main light is kept straight ahead, with nothing round it.
            let ahead = ModelPanel {
                round: 0.0,
                up: 0.0,
                ..room.key
            };
            let [(shine, glow), (key_shine, key_glow)] = [
                room_bytes([room.sky, room.horizon, room.floor], room.fills),
                room_bytes([[0.0; 3]; 3], &[ahead]),
            ]
            .map(|bytes| self.gathered(device, &mut encoder, &bytes));
            let view = |binding, view| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            };
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cutlass-render model room"),
                layout: &self.layout,
                entries: &[
                    view(0, &shine),
                    view(1, &key_shine),
                    view(2, &glow),
                    view(3, &key_glow),
                    view(4, &shares),
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            (group, shares)
        })
        .map_err(RenderError::Model)?;
        submit(encoder.finish());
        kept.shares = Some(shares);
        kept.made += 1;
        if kept.rooms.len() >= MOST {
            kept.rooms.remove(0);
        }
        kept.rooms.push((*room, group.clone()));
        Ok(group)
    }

    /// Rooms drawn so far.
    #[cfg(test)]
    pub(crate) fn made(&self) -> u64 {
        self.kept
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .made
    }

    /// The table of what surfaces send back.
    fn shares(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu::TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cutlass-render model share"),
            size: wgpu::Extent3d {
                width: SHARE_EDGE,
                height: SHARE_EDGE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: LIGHT_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        fill(
            encoder,
            "cutlass-render model share",
            &self.share,
            None,
            &view,
        );
        view
    }

    /// What mirrors and matt surfaces get from the room `bytes` describe.
    fn gathered(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bytes: &[u8],
    ) -> (wgpu::TextureView, wgpu::TextureView) {
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cutlass-render model room"),
            contents: bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let reads = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cutlass-render model room source"),
                layout: &self.from_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            })
        };
        let levels = EDGE.ilog2() + 1;
        let (room, shine) = (
            Cube::new(device, EDGE, levels),
            Cube::new(device, EDGE, LEVELS),
        );
        let glow = Cube::new(device, GLOW_EDGE, 1);
        // The room itself reads no picture; one it does not draw stands in.
        room.draw(encoder, 0, &self.room, &reads(&glow.whole()));
        for level in 1..levels {
            room.draw(
                encoder,
                level,
                &self.smaller,
                &reads(&room.level(level - 1)),
            );
        }
        let from = reads(&room.whole());
        for level in 0..LEVELS {
            shine.draw(encoder, level, &self.shine, &from);
        }
        glow.draw(encoder, 0, &self.glow, &from);
        (shine.whole(), glow.whole())
    }
}

/// The shader's `Room`, with the first [`PANELS`] of `panels`.
fn room_bytes(around: [[f32; 3]; 3], panels: &[ModelPanel]) -> Vec<u8> {
    let panels = &panels[..panels.len().min(PANELS)];
    let mut bytes = Vec::with_capacity(ROOM_BYTES as usize);
    let count = panels.len() as f64;
    for ([r, g, b], last) in around.into_iter().zip([count, 0.0, 0.0]) {
        floats(&mut bytes, [f64::from(r), f64::from(g), f64::from(b), last]);
    }
    for panel in panels {
        let (sin, cos) = f64::from(panel.round).to_radians().sin_cos();
        let (rise, level) = f64::from(panel.up).to_radians().sin_cos();
        // Half a side on a plane one step ahead, which none reaches round.
        let [across, down] = panel
            .half
            .map(|half| f64::from(half).clamp(0.0, 80.0).to_radians().tan());
        let [r, g, b] = panel.light.map(f64::from);
        let share = |value: f32| f64::from(value.clamp(0.0, 1.0));
        let rows = [
            [cos, 0.0, -sin, across],
            [-sin * rise, level, -cos * rise, down],
            [sin * level, rise, cos * level, share(panel.fade)],
            [r, g, b, share(panel.corners)],
        ];
        floats(&mut bytes, rows.into_iter().flatten());
    }
    bytes.resize(ROOM_BYTES as usize, 0);
    bytes
}
