//! What bends a 3D model: the joints that pull at each vertex and what each
//! morph target adds to it, and where a pose has put the joints and how much
//! of each target it shows.
//!
//! The vertex shader reads both from textures, texel by texel, which every
//! device can do; many have no room for storage buffers there. The first
//! texture is made once with the model's other buffers. The second holds
//! only what a pose changes and is written for every frame, so an animation
//! costs its joints and targets and never its vertices.
//!
//! Both are lists of texels of four numbers, one row after another. In the
//! first, a part with joints has a texel for each four of a vertex: two
//! joints to a number, then two weights to a number. A part with morph
//! targets has, for each target and in it for each vertex, one texel with
//! what is added to the place, one for the normal if any target has one, and
//! one for the tangent. In the second, each joint has the three rows of its
//! matrix, and each list of targets a target and its weight, two pairs to a
//! texel.

use cutlass_glb::{Pose, Primitive};

use crate::pool::{Pool, TextureKey};
use crate::{RenderError, layer};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;
/// Numbers in a texel, and its bytes.
const NUMBERS: usize = 4;
const TEXEL: u32 = 16;
/// Texels in a row: of what is kept, as long as a device lets it be, and of
/// what a frame writes.
const KEPT_ROW: u32 = 4096;
const FRAME_ROW: u32 = 1024;
/// The most bytes handed to the GPU in one piece.
const PIECE: usize = 64 << 20;

/// Where one part's own lists are in [`Still`].
#[derive(Clone, Debug, Default)]
pub(crate) struct Bend {
    joints_at: u32,
    /// Texels a vertex has there: 0 for a part no joint moves.
    sets: u32,
    morphs_at: u32,
    /// Texels a vertex has in each target: 0 for a part with none.
    each: u32,
    vertices: u32,
    /// `None` when nothing bends it.
    middle: Option<Box<Middle>>,
}

/// How the middle of a part moves with a pose.
#[derive(Clone, Debug, Default)]
struct Middle {
    /// For each joint, the mean over the vertices of their places times its
    /// weight on them, and of that weight.
    pulls: Vec<(u16, [f64; 4])>,
    /// What each target adds to a vertex, on average.
    steps: Vec<[f64; 3]>,
}

impl Middle {
    fn of(primitive: &Primitive) -> Self {
        let count = primitive.positions.len().max(1) as f64;
        let mut pulls: Vec<(u16, [f64; 4])> = Vec::new();
        if let Some(influences) = &primitive.influences {
            let most = influences.joints.iter().max().copied().unwrap_or(0);
            let mut sums = vec![[0.0; 4]; usize::from(most) + 1];
            for (vertex, place) in primitive.positions.iter().enumerate() {
                for (joint, weight) in influences.of(vertex) {
                    let weight = f64::from(weight) / count;
                    let [x, y, z] = place.map(|side| f64::from(side) * weight);
                    let sum = &mut sums[usize::from(joint)];
                    for (slot, by) in sum.iter_mut().zip([x, y, z, weight]) {
                        *slot += by;
                    }
                }
            }
            pulls = (0..).zip(sums).filter(|(_, sum)| sum[3] > 0.0).collect();
        }
        let mean = |list: &Vec<[f32; 3]>| {
            list.iter().fold([0.0; 3], |sum: [f64; 3], add| {
                [0, 1, 2].map(|side| sum[side] + f64::from(add[side]) / count)
            })
        };
        let targets = primitive.morphs.iter();
        let steps = targets
            .map(|morph| morph.positions.as_ref().map_or([0.0; 3], mean))
            .collect();
        Self { pulls, steps }
    }
}

impl Bend {
    pub(crate) fn has_joints(&self) -> bool {
        self.sets > 0
    }

    /// Where the middle of the part, `rest` in the file, is with `weights`
    /// of its targets shown: in its node's space, or in the model's when
    /// `joints` move it.
    pub(crate) fn middle(
        &self,
        rest: [f32; 3],
        weights: &[f32],
        joints: Option<&[[f32; 16]]>,
    ) -> [f64; 3] {
        let rest = rest.map(f64::from);
        let Some(middle) = &self.middle else {
            return rest;
        };
        let mut moved = [0.0; 3];
        for (step, weight) in middle.steps.iter().zip(weights) {
            moved = [0, 1, 2].map(|side| moved[side] + step[side] * f64::from(*weight));
        }
        let Some(joints) = joints else {
            return [0, 1, 2].map(|side| rest[side] + moved[side]);
        };
        let mut sum = [0.0; 3];
        for (joint, [x, y, z, share]) in &middle.pulls {
            let Some(matrix) = joints.get(usize::from(*joint)) else {
                continue;
            };
            let at = [
                x + moved[0] * share,
                y + moved[1] * share,
                z + moved[2] * share,
                *share,
            ];
            for (row, slot) in sum.iter_mut().enumerate() {
                *slot += (0..4)
                    .map(|column| f64::from(matrix[column * 4 + row]) * at[column])
                    .sum::<f64>();
            }
        }
        sum
    }

    /// Whether `joints` turn the part inside out: whether those that do have
    /// the most weight on it. A part is drawn with one side hidden, so one
    /// that some joints mirror and others do not is drawn as most of it is.
    pub(crate) fn turned_over(&self, joints: &[[f32; 16]]) -> bool {
        let pulls = self.middle.iter().flat_map(|middle| &middle.pulls);
        let side: f64 = pulls
            .filter_map(|(joint, [_, _, _, share])| {
                let m = joints.get(usize::from(*joint))?.map(f64::from);
                let volume = m[0] * (m[5] * m[10] - m[9] * m[6])
                    - m[4] * (m[1] * m[10] - m[9] * m[2])
                    + m[8] * (m[1] * m[6] - m[5] * m[2]);
                Some(if volume < 0.0 { -share } else { *share })
            })
            .sum();
        side < 0.0
    }

    /// The last three rows of the shader's `Part` for a part whose vertices
    /// start at `base`: `joints` is where the joints that move it start in
    /// [`Moving`], and `shown` which of its targets show.
    pub(crate) fn record(&self, base: u32, joints: Option<u32>, shown: Shown) -> [[u32; 4]; 3] {
        let sets = joints.map_or(0, |_| self.sets);
        let count = if self.each == 0 { 0 } else { shown.count };
        [
            [self.joints_at, sets, joints.unwrap_or(0), base],
            [self.morphs_at, self.each, self.vertices, count],
            [shown.at, 0, 0, 0],
        ]
    }
}

fn too_much() -> RenderError {
    RenderError::Model("it has more joints and morph targets than this GPU takes".to_owned())
}

/// The texel the next list starts at.
fn next(numbers: &[u32]) -> Result<u32, RenderError> {
    u32::try_from(numbers.len() / NUMBERS).map_err(|_| too_much())
}

/// The lists that stay as they are, put together part by part.
#[derive(Debug, Default)]
pub(crate) struct Still(Vec<u32>);

impl Still {
    /// Adds what bends `primitive`.
    pub(crate) fn add(&mut self, primitive: &Primitive) -> Result<Bend, RenderError> {
        let numbers = &mut self.0;
        let vertices = primitive.positions.len();
        let mut bend = Bend {
            vertices: u32::try_from(vertices).map_err(|_| too_much())?,
            ..Bend::default()
        };
        if let Some(influences) = &primitive.influences {
            bend.joints_at = next(numbers)?;
            bend.sets = (influences.each / 4) as u32;
            let (joints, _) = influences.joints.as_chunks::<4>();
            let (weights, _) = influences.weights.as_chunks::<4>();
            let share = |weight: f32| (weight.clamp(0.0, 1.0) * 65535.0).round() as u32;
            numbers.reserve(joints.len() * NUMBERS);
            for (joints, weights) in joints.iter().zip(weights) {
                let ([a, b, c, d], [e, f, g, h]) = (joints.map(u32::from), weights.map(share));
                numbers.extend([a | b << 16, c | d << 16, e | f << 16, g | h << 16]);
            }
        }
        let morphs = &primitive.morphs;
        if !morphs.is_empty() {
            let any = |list: fn(&cutlass_glb::Morph) -> bool| morphs.iter().any(list);
            let each = if any(|morph| morph.tangents.is_some()) {
                3
            } else if any(|morph| morph.normals.is_some()) {
                2
            } else {
                1
            };
            bend.morphs_at = next(numbers)?;
            bend.each = each;
            numbers.reserve(morphs.len() * vertices * each as usize * NUMBERS);
            for morph in morphs {
                for vertex in 0..vertices {
                    let lists = [&morph.positions, &morph.normals, &morph.tangents];
                    for list in lists.into_iter().take(each as usize) {
                        let add = list.as_ref().and_then(|list| list.get(vertex));
                        let [x, y, z] = add.copied().unwrap_or([0.0; 3]).map(f32::to_bits);
                        numbers.extend([x, y, z, 0]);
                    }
                }
            }
        }
        if bend.sets > 0 || bend.each > 0 {
            bend.middle = Some(Box::new(Middle::of(primitive)));
        }
        Ok(bend)
    }

    /// The texture of it all, and its bytes. There is one, of a single
    /// texel, for a model nothing bends too.
    pub(crate) fn texture(
        mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(wgpu::TextureView, u64), RenderError> {
        self.0.resize(self.0.len().max(NUMBERS), 0);
        let most = device.limits().max_texture_dimension_2d;
        let texels = next(&self.0)?;
        let width = texels.min(KEPT_ROW).min(most);
        let height = texels.div_ceil(width);
        if height > most {
            return Err(too_much());
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cutlass-render model joints and morphs"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        write(queue, &texture, width, &self.0);
        let bytes = u64::from(width) * u64::from(height) * u64::from(TEXEL);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok((view, bytes))
    }
}

/// The targets of one draw that show, in [`Moving`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Shown {
    at: u32,
    count: u32,
}

/// The lists one frame's pose makes.
#[derive(Debug, Default)]
pub(crate) struct Moving(Vec<u32>);

impl Moving {
    /// Starts with every joint of `pose`, when the model has any.
    pub(crate) fn of(pose: &Pose) -> Self {
        let rows = pose.joints.iter().flat_map(|matrix| {
            (0..3).flat_map(move |row| (0..4).map(move |column| matrix[column * 4 + row].to_bits()))
        });
        Self(rows.collect())
    }

    /// Where the joint numbered `joint` in the pose is.
    pub(crate) fn joint(joint: usize) -> Result<u32, RenderError> {
        u32::try_from(joint.saturating_mul(3)).map_err(|_| too_much())
    }

    /// Adds the targets `weights` shows any of.
    pub(crate) fn shown(&mut self, weights: &[f32]) -> Result<Shown, RenderError> {
        let at = next(&self.0)?;
        let mut count = 0;
        for (target, weight) in (0_u32..).zip(weights) {
            if *weight != 0.0 {
                self.0.extend([target, weight.to_bits()]);
                count += 1;
            }
        }
        self.0.resize(self.0.len().next_multiple_of(NUMBERS), 0);
        Ok(Shown { at, count })
    }

    /// The texture of it all, from the frame's pool. `None` when nothing is
    /// bent.
    pub(crate) fn texture(
        &self,
        pool: &Pool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Option<wgpu::TextureView>, RenderError> {
        if self.0.is_empty() {
            return Ok(None);
        }
        // In steps, so that a target coming or going keeps the texture.
        let rows = next(&self.0)?.div_ceil(FRAME_ROW).next_power_of_two();
        if rows > device.limits().max_texture_dimension_2d {
            return Err(too_much());
        }
        let (texture, view) = pool.texture(
            device,
            "cutlass-render model pose",
            TextureKey {
                size: (FRAME_ROW, rows),
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                samples: 1,
            },
        );
        write(queue, &texture, FRAME_ROW, &self.0);
        Ok(Some(view))
    }
}

/// Fills `texture`, `width` texels wide, from its first row with `numbers`,
/// in pieces no larger than [`PIECE`].
fn write(queue: &wgpu::Queue, texture: &wgpu::Texture, width: u32, numbers: &[u32]) {
    let row = width as usize * NUMBERS;
    let rows = (PIECE / (row * 4)).max(1);
    let mut top = 0;
    for piece in numbers.chunks(row * rows) {
        let mut bytes = Vec::with_capacity(piece.len().next_multiple_of(row) * 4);
        bytes.extend(piece.iter().flat_map(|number| number.to_le_bytes()));
        bytes.resize(bytes.len().next_multiple_of(row * 4), 0);
        let height = (bytes.len() / (row * 4)) as u32;
        layer::write_rows(queue, texture, top, (width, height), &bytes, TEXEL);
        top += height;
    }
}
