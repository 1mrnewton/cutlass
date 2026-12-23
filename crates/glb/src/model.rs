//! What a file becomes: plain data, checked, with every index inside the
//! list it points into.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::limits::Limits;
use crate::reach::{self, Reach};
use crate::{GlbError, load, math};

/// One 3D model. Nothing in it changes after it is read.
///
/// Axes are the format's: x right, y up, z toward the viewer; the model's
/// front faces +z. Lengths are in the file's own units.
#[derive(Clone, Debug)]
pub struct Model {
    id: u64,
    /// Every node of the file, each after its parent.
    pub nodes: Vec<Node>,
    /// The nodes of the scene that show a mesh, in the file's order.
    pub draws: Vec<usize>,
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub images: Vec<Image>,
    pub skins: Vec<Skin>,
    /// Every animation of the file, in its order, those that move nothing
    /// too.
    pub animations: Vec<Animation>,
    /// The box around the model as it stands with no animation playing.
    pub bounds: Bounds,
    /// One for each mesh, for the box around a pose.
    pub(crate) reach: Vec<Reach>,
}

/// What reading a file gathers before the model is numbered.
pub(crate) struct Parts {
    pub(crate) nodes: Vec<Node>,
    pub(crate) draws: Vec<usize>,
    pub(crate) meshes: Vec<Mesh>,
    pub(crate) materials: Vec<Material>,
    pub(crate) textures: Vec<Texture>,
    pub(crate) images: Vec<Image>,
    pub(crate) skins: Vec<Skin>,
    pub(crate) animations: Vec<Animation>,
}

impl Model {
    /// Reads a GLB file within the default [`Limits`].
    ///
    /// # Errors
    ///
    /// The file is damaged, past a limit, or needs something this crate
    /// does not read.
    pub fn parse(bytes: &[u8]) -> Result<Self, GlbError> {
        Self::parse_within(bytes, &Limits::default())
    }

    /// Reads a GLB file within `limits`.
    ///
    /// # Errors
    ///
    /// As [`Model::parse`].
    pub fn parse_within(bytes: &[u8], limits: &Limits) -> Result<Self, GlbError> {
        load::load(bytes, limits)
    }

    pub(crate) fn new(parts: Parts, bounds: Bounds) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            reach: reach::measure(&parts.meshes),
            nodes: parts.nodes,
            draws: parts.draws,
            meshes: parts.meshes,
            materials: parts.materials,
            textures: parts.textures,
            images: parts.images,
            skins: parts.skins,
            animations: parts.animations,
            bounds,
        }
    }

    /// A number no other model read in this process has. What is made from
    /// a model, such as its GPU buffers, is kept under it.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// About how much memory the model takes: its pictures and its meshes,
    /// which are nearly all of it.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let pictures = self.images.iter().map(|image| image.rgba.len());
        let meshes = self.meshes.iter().flat_map(|mesh| &mesh.primitives);
        pictures.sum::<usize>() + meshes.map(Primitive::bytes).sum::<usize>()
    }

    /// The width and height of the model's picture: as wide as the model is
    /// across or deep, whichever is more, so that turning it round keeps it
    /// inside, and as tall as it is. The longer side is 1000.
    #[must_use]
    pub fn picture_size(&self) -> (u32, u32) {
        let side =
            |axis: usize| f64::from(self.bounds.max[axis]) - f64::from(self.bounds.min[axis]);
        let across = side(0).max(side(2)).max(f64::MIN_POSITIVE);
        let up = side(1).max(f64::MIN_POSITIVE);
        let longest = across.max(up);
        let edge = |side: f64| ((side / longest * 1000.0).round() as u32).clamp(1, 1000);
        (edge(across), edge(up))
    }

    /// Triangles in one picture of the model.
    #[must_use]
    pub fn triangles_drawn(&self) -> usize {
        self.draws
            .iter()
            .filter_map(|node| self.meshes.get(self.nodes.get(*node)?.mesh?))
            .flat_map(|mesh| &mesh.primitives)
            .map(|primitive| primitive.indices.len() / 3)
            .sum()
    }
}

impl Primitive {
    fn bytes(&self) -> usize {
        let moved = |list: &Option<Vec<[f32; 3]>>| list.as_ref().map_or(0, |list| list.len() * 12);
        let morphs = self
            .morphs
            .iter()
            .map(|morph| moved(&morph.positions) + moved(&morph.normals) + moved(&morph.tangents));
        let wide = |list: &Option<Vec<[f32; 4]>>| list.as_ref().map_or(0, |list| list.len() * 16);
        let uvs = self.uvs.iter().flatten().map(|set| set.len() * 8);
        let joints = self.influences.as_ref();
        self.positions.len() * 12
            + self.normals.len() * 12
            + wide(&self.tangents)
            + wide(&self.colors)
            + uvs.sum::<usize>()
            + joints.map_or(0, |list| list.joints.len() * 2 + list.weights.len() * 4)
            + self.indices.len() * 4
            + morphs.sum::<usize>()
    }
}

/// A box with its sides along the axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// One place in the scene.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// Always before this node in [`Model::nodes`].
    pub parent: Option<usize>,
    pub local: Local,
    pub mesh: Option<usize>,
    /// With a skin the mesh follows the joints, not this node.
    pub skin: Option<usize>,
    /// How much of each morph target shows; as many as the mesh has.
    pub weights: Vec<f32>,
}

/// Where a node is, measured from its parent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Local {
    /// The kind an animation can move.
    Parts {
        translation: [f32; 3],
        /// x, y, z, w; not always of length one.
        rotation: [f32; 4],
        scale: [f32; 3],
    },
    /// Four columns; the last row is 0, 0, 0, 1.
    Matrix([f32; 16]),
}

impl Local {
    /// The four columns of the matrix that takes this node's space to its
    /// parent's.
    #[must_use]
    pub fn matrix(&self) -> [f32; 16] {
        match *self {
            Self::Parts {
                translation,
                rotation,
                scale,
            } => math::compose(translation, rotation, scale),
            Self::Matrix(matrix) => matrix,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    /// At least one. All have the same number of morph targets.
    pub primitives: Vec<Primitive>,
}

/// Triangles of one material. Every list that is there is as long as
/// `positions`.
#[derive(Clone, Debug, PartialEq)]
pub struct Primitive {
    pub material: usize,
    pub positions: Vec<[f32; 3]>,
    /// Of length one. Worked out from the faces when the file has none.
    pub normals: Vec<[f32; 3]>,
    /// Of length one, with the side of the bitangent, 1 or -1, last. There
    /// exactly when the material has a normal map this primitive has
    /// coordinates for; worked out when the file has none.
    pub tangents: Option<Vec<[f32; 4]>>,
    /// A material may name a set that is not there; that texture then has
    /// no place on this primitive.
    pub uvs: [Option<Vec<[f32; 2]>>; 2],
    /// Linear light, straight alpha.
    pub colors: Option<Vec<[f32; 4]>>,
    pub influences: Option<Influences>,
    /// Three for each triangle, counter-clockwise seen from the front.
    pub indices: Vec<u32>,
    pub morphs: Vec<Morph>,
}

/// The joints that move each vertex.
#[derive(Clone, Debug, PartialEq)]
pub struct Influences {
    /// How many each vertex has in the two lists: 8 when one of them has a
    /// use for more than 4, else 4.
    pub each: usize,
    /// Indices into the skin's joints; 0 where the weight is 0.
    pub joints: Vec<u16>,
    /// None negative, those of a vertex adding up to one.
    pub weights: Vec<f32>,
}

impl Influences {
    /// The joints that move `vertex`, and how much each does.
    pub fn of(&self, vertex: usize) -> impl Iterator<Item = (u16, f32)> + '_ {
        let from = vertex.saturating_mul(self.each);
        let own = from..from.saturating_add(self.each);
        let joints = self.joints.get(own.clone()).unwrap_or(&[]);
        let weights = self.weights.get(own).unwrap_or(&[]);
        joints
            .iter()
            .copied()
            .zip(weights.iter().copied())
            .filter(|(_, weight)| *weight > 0.0)
    }
}

/// What one morph target adds to each vertex at full weight. A list that
/// is not there adds nothing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Morph {
    pub positions: Option<Vec<[f32; 3]>>,
    pub normals: Option<Vec<[f32; 3]>>,
    /// Only what the file holds: when the tangents were worked out, they
    /// are not worked out again for each target.
    pub tangents: Option<Vec<[f32; 3]>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Skin {
    /// Nodes.
    pub joints: Vec<usize>,
    /// One for each joint: from the mesh to the joint, in columns.
    pub inverse_binds: Vec<[f32; 16]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlphaMode {
    Opaque,
    /// Seen where alpha is at least the cutoff.
    Mask(f32),
    Blend,
}

/// How a surface looks. Factors are linear and multiply their texture.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub base_color: [f32; 4],
    /// sRGB, with straight alpha.
    pub base_color_texture: Option<TextureUse>,
    pub metallic: f32,
    pub roughness: f32,
    /// Roughness in green, metalness in blue; linear.
    pub metallic_roughness_texture: Option<TextureUse>,
    pub normal_texture: Option<TextureUse>,
    pub normal_scale: f32,
    /// Red; linear.
    pub occlusion_texture: Option<TextureUse>,
    pub occlusion_strength: f32,
    /// The strength extension multiplied in, so it may be past one.
    pub emissive: [f32; 3],
    /// sRGB.
    pub emissive_texture: Option<TextureUse>,
    pub alpha: AlphaMode,
    pub double_sided: bool,
    /// The base colour as it is, with no light on it.
    pub unlit: bool,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            base_color: [1.0; 4],
            base_color_texture: None,
            metallic: 1.0,
            roughness: 1.0,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            occlusion_texture: None,
            occlusion_strength: 1.0,
            emissive: [0.0; 3],
            emissive_texture: None,
            alpha: AlphaMode::Opaque,
            double_sided: false,
            unlit: false,
        }
    }
}

/// A texture as one material uses it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextureUse {
    pub texture: usize,
    /// Which of [`Primitive::uvs`].
    pub uv: usize,
    pub transform: UvTransform,
}

/// Scale, then turn, then move, on texture coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvTransform {
    pub offset: [f32; 2],
    /// Radians, counter-clockwise as seen on the picture.
    pub rotation: f32,
    pub scale: [f32; 2],
}

impl Default for UvTransform {
    fn default() -> Self {
        Self {
            offset: [0.0; 2],
            rotation: 0.0,
            scale: [1.0; 2],
        }
    }
}

impl UvTransform {
    /// Where `uv` lands. The turn is the one the extension's words, its
    /// worked example and the Khronos renderer agree on; the shader snippet
    /// in its text turns the other way.
    #[must_use]
    pub fn apply(&self, uv: [f32; 2]) -> [f32; 2] {
        let (sin, cos) = self.rotation.sin_cos();
        let [u, v] = [uv[0] * self.scale[0], uv[1] * self.scale[1]];
        [
            cos * u + sin * v + self.offset[0],
            cos * v - sin * u + self.offset[1],
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texture {
    pub image: usize,
    pub sampler: Sampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    Repeat,
    Mirror,
    Clamp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampler {
    pub mag: Filter,
    pub min: Filter,
    /// Between the smaller copies of the picture; `None` uses only the
    /// full one.
    pub mip: Option<Filter>,
    pub wrap_u: Wrap,
    pub wrap_v: Wrap,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Some(Filter::Linear),
            wrap_u: Wrap::Repeat,
            wrap_v: Wrap::Repeat,
        }
    }
}

/// Straight 8-bit RGBA, top row first, as stored: a colour picture is still
/// sRGB.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Animation {
    /// What the file calls it; may be empty.
    pub name: String,
    /// The time of its last key, in seconds.
    pub seconds: f32,
    pub tracks: Vec<Track>,
    pub channels: Vec<Channel>,
}

impl Animation {
    /// What a person sees it called, when it is number `index` of its file:
    /// the file's own name, or "Animation 2" for a second one with none. Two
    /// of a file's may be called the same.
    #[must_use]
    pub fn label(&self, index: usize) -> String {
        match self.name.trim() {
            "" => format!("Animation {}", index.saturating_add(1)),
            name => name.to_owned(),
        }
    }
}

/// What one track moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Channel {
    pub node: usize,
    pub target: Target,
    /// Which of [`Animation::tracks`].
    pub track: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    Translation,
    Rotation,
    Scale,
    Weights,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Step,
    Linear,
    /// Each key holds three values: the slope coming in, the value, and
    /// the slope going out.
    Cubic,
}

/// Values over time.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// Seconds, at least one, never falling.
    pub times: Vec<f32>,
    /// `width` numbers a value; one value a key, or three when cubic.
    pub values: Vec<f32>,
    pub width: usize,
    pub interpolation: Interpolation,
}
