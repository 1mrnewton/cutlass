//! Files brought into a project from outside it, on the job that reads
//! them: any medium, and a 3D model, which is always one GLB file there.

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cutlass_agent::KeptModel;
use cutlass_glb::Model;
use cutlass_probe::{ModelFile, Probed, describe_model, model_file, probe};

use super::{CopyGuard, ShellError, copy_reporting, place_in_project, resource_file};
use crate::jobs::Progress;

/// Read the file at `source` and give it a place in `project`: what it is,
/// the path the project stores for it, and the copy made, which is removed
/// unless the caller keeps it.
///
/// A `.gltf` is packed with the files it names into one GLB file among the
/// project's resources, also when files are linked rather than copied: its
/// parts are easily moved away from each other. So is a GLB file by another
/// name, since a project knows a model by its name.
pub(super) fn bring_in(
    project: &Path,
    source: &Path,
    progress: Option<&Progress>,
    link: bool,
) -> Result<(Probed, String, CopyGuard), ShellError> {
    let name = source.file_name().unwrap_or(source.as_os_str());
    let stage = |doing: &str| {
        if let Some(progress) = progress {
            progress.stage(&format!("{doing} {}", name.to_string_lossy()));
        }
    };
    stage("Reading");
    match model_file(source) {
        Some(ModelFile::Gltf) => {
            let bytes =
                cutlass_glb::pack(source).map_err(|error| ShellError::Probe(error.to_string()))?;
            stage("Packing");
            let (stored, copy) = one_file(project, source, |path| write(path, &bytes, progress))?;
            drop(bytes);
            let packed = project.join(&stored);
            let (probed, model) = read_glb(&packed)?;
            lend(project, &packed, &stored, model);
            Ok((probed, stored, copy))
        }
        Some(ModelFile::Glb) if !named_glb(source) => {
            let (probed, model) = read_glb(source)?;
            stage("Copying");
            let (stored, copy) = one_file(project, source, |path| match progress {
                Some(progress) => copy_reporting(source, path, progress),
                None => std::fs::copy(source, path)
                    .map(drop)
                    .map_err(|error| ShellError::Io(error.to_string())),
            })?;
            lend(project, source, &stored, model);
            Ok((probed, stored, copy))
        }
        Some(ModelFile::Glb) => {
            let (probed, model) = read_glb(source)?;
            stage("Copying");
            let (stored, copied) = place_in_project(project, source, progress, link)?;
            lend(project, source, &stored, model);
            Ok((probed, stored, CopyGuard(copied)))
        }
        None => {
            let probed = read(source)?;
            stage("Copying");
            let (stored, copied) = place_in_project(project, source, progress, link)?;
            Ok((probed, stored, CopyGuard(copied)))
        }
    }
}

fn read(path: &Path) -> Result<Probed, ShellError> {
    probe(path).map_err(|error| ShellError::Probe(error.to_string()))
}

/// What is in the GLB file at `path`, and the model, which the store that
/// the preview and the library picture ask has now too.
fn read_glb(path: &Path) -> Result<(Probed, Option<Arc<Model>>), ShellError> {
    // The store knows a file by its full name.
    let whole = path.canonicalize();
    match whole.map(|path| cutlass_eval::read_model(&path)) {
        Ok(Ok(model)) => Ok((describe_model(&model), Some(model))),
        // The probe has the words for what is wrong with it.
        _ => Ok((read(path)?, None)),
    }
}

/// Hold `model`, read from `source`, until its library picture and the
/// preview ask for it by the file `stored` names in `project`.
fn lend(project: &Path, source: &Path, stored: &str, model: Option<Arc<Model>>) {
    let files = (source.canonicalize(), project.join(stored).canonicalize());
    if let (Some(model), (Ok(source), Ok(stored))) = (model, files) {
        cutlass_eval::lend_model(project, &source, &stored, model);
    }
}

/// Whether a project takes the file at `path` for a 3D model.
pub(super) fn named_glb(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
}

/// Whether the file at `path` calls itself a `.gltf`.
pub(super) fn named_gltf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gltf"))
}

/// The files the model at `source` is made of besides itself, none for any
/// other medium. They are read from the disk's own names, as
/// [`is_one_of`] compares them.
pub(super) fn parts(source: &Path) -> Vec<PathBuf> {
    if !named_gltf(source) {
        return Vec::new();
    }
    cutlass_glb::side_files(source)
        .iter()
        .filter_map(|file| file.canonicalize().ok())
        .collect()
}

/// Whether the file at `path` is one of `parts`.
pub(super) fn is_one_of(parts: &[PathBuf], path: &Path) -> bool {
    !parts.is_empty() && path.canonicalize().is_ok_and(|path| parts.contains(&path))
}

/// Put the 3D model at `source` in `project` as one `.glb` file, for the
/// assistant. One already there that is the same is taken as it is: a call
/// sent again names the same file. With `dry_run` nothing is written, and
/// the answer is the name it would have.
pub(crate) fn keep_model(
    project: &Path,
    source: &Path,
    dry_run: bool,
) -> Result<KeptModel, ShellError> {
    let bytes = cutlass_glb::pack(source).map_err(|error| ShellError::Probe(error.to_string()))?;
    let name = glb_name(source);
    if let Some(path) = already_there(project, &name, &bytes) {
        return Ok(KeptModel { path, new: false });
    }
    if dry_run {
        let free = super::unique_file(&project.join("Resources"), &name)?;
        let free = free.file_name().unwrap_or(&name).to_string_lossy();
        return Ok(KeptModel {
            path: format!("Resources/{free}"),
            new: false,
        });
    }
    let (path, mut copy) = one_file(project, source, |path| write(path, &bytes, None))?;
    copy.keep();
    Ok(KeptModel { path, new: true })
}

/// A file among `project`'s resources that holds just `bytes`, under `name`
/// or `name` with a number after it, as the project stores it.
fn already_there(project: &Path, name: &OsStr, bytes: &[u8]) -> Option<String> {
    let stem = Path::new(name).file_stem()?.to_str()?;
    let mut found: Vec<String> = std::fs::read_dir(project.join("Resources"))
        .ok()?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let named = entry.file_name().into_string().ok()?;
            let number = named.strip_prefix(stem)?.strip_suffix(".glb")?;
            let ours = number.is_empty()
                || number
                    .strip_prefix('-')?
                    .bytes()
                    .all(|digit| digit.is_ascii_digit());
            let long = entry.metadata().ok()?.len() == bytes.len() as u64;
            (ours && long && std::fs::read(entry.path()).ok()? == bytes).then_some(named)
        })
        .collect();
    found.sort_unstable();
    found.first().map(|named| format!("Resources/{named}"))
}

/// What the model at `source` is called as one file.
fn glb_name(source: &Path) -> OsString {
    let mut name = source.file_stem().unwrap_or(OsStr::new("model")).to_owned();
    name.push(".glb");
    name
}

/// The model at `source` made by `fill` as a `.glb` of its name among
/// `project`'s resources. Nothing is left there when `fill` fails.
fn one_file(
    project: &Path,
    source: &Path,
    fill: impl FnOnce(&Path) -> Result<(), ShellError>,
) -> Result<(String, CopyGuard), ShellError> {
    let (stored, path) = resource_file(project, &glb_name(source))?;
    let copy = CopyGuard(Some(path.clone()));
    fill(&path)?;
    Ok((stored, copy))
}

fn write(path: &Path, bytes: &[u8], progress: Option<&Progress>) -> Result<(), ShellError> {
    const PIECE: usize = 4 << 20;
    let io = |error: std::io::Error| ShellError::Io(error.to_string());
    let mut file = cutlass_files::create_new(path).map_err(io)?;
    let mut done = 0;
    for piece in bytes.chunks(PIECE) {
        if progress.is_some_and(Progress::cancelled) {
            return Err(ShellError::Unavailable("the import was stopped".to_owned()));
        }
        file.write_all(piece).map_err(io)?;
        done += piece.len();
        if let Some(progress) = progress {
            progress.fraction(done as f32 / bytes.len() as f32);
        }
    }
    file.sync_all().map_err(io)
}

#[cfg(test)]
mod tests;
