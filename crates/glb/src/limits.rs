//! Resource limits for untrusted model files.
//!
//! A file past a limit is refused with [`GlbError::Limit`]. Nothing is cut
//! short quietly; the one thing changed is a texture wider or taller than
//! [`Limits::image_edge_kept`], which is halved until it fits.
//!
//! [`Limits::default`] is what [`crate::Model::parse`] uses.
//! [`crate::Model::parse_within`] takes others.

use std::fmt;

use crate::GlbError;

/// How much of each thing one model may hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// The file, in bytes.
    pub file_bytes: usize,
    /// The scene description, in bytes.
    pub json_bytes: usize,
    /// Values in the scene description. A parsed value takes many times the
    /// room of its text, so the length alone does not bound the memory.
    pub json_values: usize,
    /// Objects in the scene description, the dearest value to hold.
    pub json_objects: usize,
    /// Triangles drawn, a mesh counted once for each node that shows it.
    pub triangles: usize,
    /// Vertices held, a mesh counted once. A file with no normals has three
    /// for each triangle.
    pub vertices: usize,
    /// Primitives drawn, a mesh counted once for each node that shows it.
    pub draws: usize,
    /// Images the materials use.
    pub images: usize,
    /// The width and height of an image that is read.
    pub image_edge_read: u32,
    /// The width and height of an image that is kept.
    pub image_edge_kept: u32,
    /// All kept images together, four bytes a pixel.
    pub image_bytes: usize,
    /// Nodes in the file.
    pub nodes: usize,
    /// Nodes from a root down to a leaf, both counted.
    pub depth: usize,
    /// Joints in one skin.
    pub joints: usize,
    /// Joints of all skinned nodes drawn.
    pub joints_drawn: usize,
    /// Morph targets of one mesh.
    pub morph_targets: usize,
    /// Vertices of all morph targets together, each mesh counted once.
    pub morph_vertices: usize,
    /// Animations in the file.
    pub animations: usize,
    /// The length of an animation, in seconds.
    pub animation_seconds: f32,
    /// Keys of all animations together. A key of morph weights counts once
    /// for each weight.
    pub keys: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            file_bytes: 256 << 20,
            json_bytes: 32 << 20,
            json_values: 2_000_000,
            json_objects: 250_000,
            triangles: 2_000_000,
            vertices: 6_000_000,
            draws: 50_000,
            images: 128,
            image_edge_read: 8_192,
            image_edge_kept: 4_096,
            image_bytes: 512 << 20,
            nodes: 20_000,
            depth: 128,
            joints: 1_024,
            joints_drawn: 65_536,
            morph_targets: 64,
            morph_vertices: 8_000_000,
            animations: 256,
            animation_seconds: 600.0,
            keys: 2_000_000,
        }
    }
}

/// The limit a file is past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cap {
    FileBytes,
    JsonBytes,
    JsonValues,
    Triangles,
    Vertices,
    Draws,
    Images,
    ImageEdge,
    ImageBytes,
    Nodes,
    Depth,
    Joints,
    JointsDrawn,
    MorphTargets,
    MorphVertices,
    Animations,
    AnimationSeconds,
    Keys,
}

impl Cap {
    /// `count` when it is no more than `most`, else the refusal.
    pub(crate) fn hold(self, count: usize, most: usize) -> Result<usize, GlbError> {
        if count <= most {
            Ok(count)
        } else {
            Err(GlbError::Limit(self, most as u64))
        }
    }

    /// Adds `more` to `total` when the sum is no more than `most`.
    pub(crate) fn spend(self, total: &mut usize, more: usize, most: usize) -> Result<(), GlbError> {
        *total = self.hold(total.saturating_add(more), most)?;
        Ok(())
    }

    pub(crate) fn explain(self, most: u64, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = match self {
            Self::FileBytes => {
                return write!(
                    formatter,
                    "this model's file is too large; the most is {}",
                    Bytes(most)
                );
            }
            Self::JsonBytes => {
                return write!(
                    formatter,
                    "this model's scene description is too large; the most is {}",
                    Bytes(most)
                );
            }
            Self::ImageEdge => {
                return write!(
                    formatter,
                    "a texture in this model is too large; the most is {} pixels a side",
                    Grouped(most)
                );
            }
            Self::ImageBytes => {
                return write!(
                    formatter,
                    "this model's textures are too large together; the most is {}",
                    Bytes(most)
                );
            }
            Self::AnimationSeconds => {
                return write!(
                    formatter,
                    "an animation in this model is too long; the most is {} seconds",
                    Grouped(most)
                );
            }
            Self::JsonValues => "values in its scene description",
            Self::Triangles => "triangles",
            Self::Vertices => "vertices",
            Self::Draws => "parts",
            Self::Images => "textures",
            Self::Nodes => "nodes",
            Self::Depth => "nodes inside each other",
            Self::Joints => "joints in a skin",
            Self::JointsDrawn => "joints",
            Self::MorphTargets => "morph targets in a mesh",
            Self::MorphVertices => "vertices in its morph targets",
            Self::Animations => "animations",
            Self::Keys => "animation keys",
        };
        write!(
            formatter,
            "this model has too many {what}; the most is {}",
            Grouped(most)
        )
    }
}

/// A number with its thousands apart: `2,000,000`.
struct Grouped(u64);

impl fmt::Display for Grouped {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = self.0.to_string();
        for (at, digit) in digits.chars().enumerate() {
            if at > 0 && (digits.len() - at).is_multiple_of(3) {
                formatter.write_str(",")?;
            }
            write!(formatter, "{digit}")?;
        }
        Ok(())
    }
}

/// A size in megabytes, or in bytes below one.
struct Bytes(u64);

impl fmt::Display for Bytes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 >= 1 << 20 {
            write!(formatter, "{} MB", Grouped(self.0 >> 20))
        } else {
            write!(formatter, "{} bytes", Grouped(self.0))
        }
    }
}
