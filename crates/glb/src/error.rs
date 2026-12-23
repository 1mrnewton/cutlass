//! Why a model could not be read, in words for the person who added it.

use std::fmt;

use crate::limits::Cap;

/// How a file's geometry is packed when it is packed in a way this crate
/// does not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// `KHR_draco_mesh_compression`.
    Draco,
    /// `EXT_meshopt_compression`, or the same scheme under its `KHR` name.
    Meshopt,
}

/// Why a file could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlbError {
    /// The bytes do not start as a GLB file does.
    NotGlb,
    /// The scene description inside the file is not JSON.
    Json(String),
    /// The file breaks the format: what is wrong.
    Damaged(&'static str),
    /// A JSON field holds something the format does not allow there.
    Field(&'static str),
    /// The file is past a cap in [`crate::limits`]; the most allowed.
    Limit(Cap, u64),
    /// The file is glTF 1.0.
    OldVersion,
    /// The file asks for a glTF version newer than 2.
    NewVersion,
    /// The geometry is only there compressed.
    Compressed(Compression),
    /// A texture is only there as Basis Universal (KTX2).
    BasisTextures,
    /// The file cannot be shown without an extension this crate does not
    /// read. The name is cut to printable characters.
    Extension(String),
    /// Part of a GLB file's model is in another file.
    SideFile,
    /// A `.gltf` names a file outside its own folder, or an address on the
    /// web. The address, cut to printable characters.
    Outside(String),
    /// A file a `.gltf` names is not there. As the `.gltf` calls it.
    Missing(String),
    /// A file, or one a `.gltf` names, could not be read: its name and why.
    Unreadable(String, String),
    /// A texture this crate could not decode: why.
    Texture(String),
    /// No triangles are in the scene, or none has any size.
    Nothing,
}

impl fmt::Display for GlbError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotGlb => formatter.write_str("this is not a GLB file"),
            Self::Json(reason) => {
                write!(formatter, "this model is damaged: its JSON says {reason}")
            }
            Self::Damaged(what) => write!(formatter, "this model is damaged: {what}"),
            Self::Field(name) => {
                write!(
                    formatter,
                    "this model is damaged: its {name:?} is not valid"
                )
            }
            Self::Limit(cap, most) => cap.explain(*most, formatter),
            Self::OldVersion => {
                formatter.write_str("this model is glTF 1.0; export it again as glTF 2.0")
            }
            Self::NewVersion => formatter
                .write_str("this model needs a newer glTF than 2.0; export it again as glTF 2.0"),
            Self::Compressed(_) => formatter.write_str(
                "this model uses compressed geometry; export it again without compression",
            ),
            Self::BasisTextures => formatter.write_str(
                "this model uses Basis textures; export it again with PNG or JPEG textures",
            ),
            Self::Extension(name) => write!(
                formatter,
                "this model needs {name}, which Cutlass does not read; export it again without it"
            ),
            Self::SideFile => formatter.write_str(
                "this model keeps part of itself in another file; export it again as one GLB file",
            ),
            Self::Outside(name) => write!(
                formatter,
                "this model asks for {name:?}, which is outside its own folder; \
                 export it again as one GLB file"
            ),
            Self::Missing(name) => write!(
                formatter,
                "this model needs {name:?}, which is missing; put it back beside the model, \
                 or export the model again as one GLB file"
            ),
            Self::Unreadable(name, reason) => {
                write!(formatter, "{name:?} cannot be read: {reason}")
            }
            Self::Texture(reason) => {
                write!(
                    formatter,
                    "a texture in this model cannot be read: {reason}"
                )
            }
            Self::Nothing => {
                formatter.write_str("this model has nothing to draw: it holds no surfaces")
            }
        }
    }
}

impl std::error::Error for GlbError {}
