//! 3D models: which files hold one, and what a clip of one starts as.

use std::path::Path;

use cutlass_glb::{GlbError, Model};

use crate::{ProbeError, Probed, ProbedAnimation, read_prefix, read_window};

/// The shortest a model's clip is placed at, in microseconds.
const SHORTEST: i64 = 3_000_000;

/// How much of a text file is searched for the marks of a glTF scene. Only
/// for a file whose name does not say what it is.
const SCENE_BYTES: usize = 32 << 20;

/// How a file holds a 3D model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFile {
    /// All of it in one GLB file.
    Glb,
    /// A `.gltf` scene description, which may name files beside it.
    Gltf,
}

/// How the file at `path` holds a 3D model, by its first bytes or else its
/// name, or `None` for one that does not or cannot be read. The model itself
/// is not read, so it can still be damaged.
#[must_use]
pub fn model_file(path: &Path) -> Option<ModelFile> {
    kind(path, &read_prefix(path, 4_096).ok()?)
}

fn kind(path: &Path, header: &[u8]) -> Option<ModelFile> {
    if header.starts_with(b"glTF") {
        return Some(ModelFile::Glb);
    }
    if named(path, "gltf") || scene(path, header) {
        return Some(ModelFile::Gltf);
    }
    named(path, "glb").then_some(ModelFile::Glb)
}

/// Whether the file is a glTF scene description under another name.
fn scene(path: &Path, header: &[u8]) -> bool {
    let text = header.strip_prefix(b"\xef\xbb\xbf").unwrap_or(header);
    if text.trim_ascii_start().first() != Some(&b'{') {
        return false;
    }
    let Ok(text) = read_window(path, 0, SCENE_BYTES) else {
        return false;
    };
    let has = |mark: &[u8]| text.windows(mark.len()).any(|part| part == mark);
    has(b"\"asset\"") && has(b"\"accessors\"") && has(b"\"meshes\"")
}

fn named(path: &Path, extension: &str) -> bool {
    path.extension()
        .is_some_and(|found| found.eq_ignore_ascii_case(extension))
}

pub(crate) fn model(path: &Path, header: &[u8]) -> Result<Option<Probed>, ProbeError> {
    let Some(kind) = kind(path, header) else {
        return Ok(None);
    };
    let refused = |error: GlbError| ProbeError::new(error.to_string());
    if kind == ModelFile::Glb && !header.starts_with(b"glTF") {
        return Err(refused(GlbError::NotGlb));
    }
    // It gives a file that is one already back as it is.
    let bytes = cutlass_glb::pack(path).map_err(refused)?;
    let model = Model::parse(&bytes).map_err(refused)?;
    Ok(Some(describe_model(&model)))
}

/// What [`crate::probe`] says of the file `model` was read from, for a
/// caller that needs the model too and so reads the file itself.
#[must_use]
pub fn describe_model(model: &Model) -> Probed {
    let (width, height) = model.picture_size();
    let edge = |side: u32| i32::try_from(side).unwrap_or(1);
    Probed::Model {
        width: edge(width),
        height: edge(height),
        duration: placed_length(model),
        animations: model
            .animations
            .iter()
            .enumerate()
            .map(|(index, animation)| ProbedAnimation {
                name: animation.label(index),
                duration: micros(animation.seconds),
            })
            .collect(),
    }
}

/// The length a clip of `model` is placed at: its longest animation, whole
/// and repeated until it lasts [`SHORTEST`], which is also the length of a
/// model that does not move.
fn placed_length(model: &Model) -> i64 {
    let longest = model
        .animations
        .iter()
        .map(|animation| micros(animation.seconds))
        .max()
        .unwrap_or(0);
    if longest <= 0 {
        return SHORTEST;
    }
    let rounds = (SHORTEST + longest - 1) / longest;
    longest.saturating_mul(rounds.max(1))
}

fn micros(seconds: f32) -> i64 {
    (f64::from(seconds) * 1_000_000.0).round() as i64
}

/// The name of a 3D file kind that is not read, by the file's extension.
pub(crate) fn other_kind(path: &Path) -> Option<&'static str> {
    [
        ("fbx", "FBX"),
        ("obj", "OBJ"),
        ("usdz", "USDZ"),
        ("usd", "USD"),
        ("usda", "USD"),
        ("usdc", "USD"),
        ("stl", "STL"),
        ("dae", "Collada"),
        ("blend", "Blender"),
    ]
    .into_iter()
    .find(|(extension, _)| named(path, extension))
    .map(|(_, name)| name)
}
