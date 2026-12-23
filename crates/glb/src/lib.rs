//! 3D models: a GLB file (glTF 2.0 in one file) read into plain data.
//!
//! [`Model::parse`] reads the file and refuses one past the [`limits`], one
//! that is damaged, and one that needs something this crate does not read;
//! [`GlbError`] says which, in words for the person who added the file. The
//! file is untrusted: every offset, step and count is checked before
//! anything is allocated for it.
//!
//! Read: triangles (lists, strips and fans), indexed or not; positions,
//! normals, tangents, two sets of texture coordinates, vertex colours, up
//! to eight joints a vertex (the strongest four are kept), morph targets;
//! numbers stored as floats, bytes or shorts, normalized or not; sparse
//! accessors; the node tree; skins; animations (step, linear and cubic) as
//! data; metallic-roughness materials with their five textures, alpha
//! modes, double sides; PNG, JPEG and WebP textures; `data:` addresses; and
//! the extensions `EXT_texture_webp`, `KHR_mesh_quantization`,
//! `KHR_texture_transform`, `KHR_materials_unlit` and
//! `KHR_materials_emissive_strength`.
//!
//! Worked out when the file has none: flat normals, and tangents for a
//! normal map.
//!
//! [`Model::pose`] says where everything stands at a moment of an animation.
//!
//! [`pack`] puts a `.gltf` and the files beside it into one GLB file.
//!
//! Skipped: points and lines, cameras, lights, and any other extension the
//! file says it can do without. Refused by name: compressed geometry (Draco
//! and meshopt) and Basis textures with no plain copy beside them, any other
//! extension the file requires, glTF 1.0, a GLB file with parts in other
//! files, and a `.gltf` that names a file outside its own folder.

#![forbid(unsafe_code)]

mod accessor;
mod animation;
mod document;
mod error;
mod image;
mod json;
pub mod limits;
mod load;
mod material;
mod math;
mod mesh;
mod model;
mod nodes;
mod pack;
mod pose;
mod reach;
mod side;
mod tangent;
#[cfg(feature = "test-support")]
pub mod testing;
mod track;

pub use error::{Compression, GlbError};
pub use model::{
    AlphaMode, Animation, Bounds, Channel, Filter, Image, Influences, Interpolation, Local,
    Material, Mesh, Model, Morph, Node, Primitive, Sampler, Skin, Target, Texture, TextureUse,
    Track, UvTransform, Wrap,
};
pub use pack::{pack, pack_text, pack_within};
pub use pose::{Play, Pose, PosedDraw};
