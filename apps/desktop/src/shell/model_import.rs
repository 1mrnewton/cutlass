//! Files brought into a project from outside it, on the job that reads
//! them: any medium, and a 3D model, which is always one GLB file there.

use std::ffi::OsStr;
use std::io::Write;
use std::path::Path;

use cutlass_probe::{ModelFile, Probed, model_file, probe};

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
    let read = |path: &Path| probe(path).map_err(|error| ShellError::Probe(error.to_string()));
    match model_file(source) {
        Some(ModelFile::Gltf) => {
            let bytes =
                cutlass_glb::pack(source).map_err(|error| ShellError::Probe(error.to_string()))?;
            stage("Packing");
            let (stored, copy) = one_file(project, source, |path| write(path, &bytes, progress))?;
            drop(bytes);
            let probed = read(&project.join(&stored))?;
            Ok((probed, stored, copy))
        }
        Some(ModelFile::Glb) if !named_glb(source) => {
            let probed = read(source)?;
            stage("Copying");
            let (stored, copy) = one_file(project, source, |path| match progress {
                Some(progress) => copy_reporting(source, path, progress),
                None => std::fs::copy(source, path)
                    .map(drop)
                    .map_err(|error| ShellError::Io(error.to_string())),
            })?;
            Ok((probed, stored, copy))
        }
        Some(ModelFile::Glb) | None => {
            let probed = read(source)?;
            stage("Copying");
            let (stored, copied) = place_in_project(project, source, progress, link)?;
            Ok((probed, stored, CopyGuard(copied)))
        }
    }
}

/// Whether a project takes the file at `path` for a 3D model.
pub(super) fn named_glb(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
}

/// The model at `source` made by `fill` as a `.glb` of its name among
/// `project`'s resources. Nothing is left there when `fill` fails.
fn one_file(
    project: &Path,
    source: &Path,
    fill: impl FnOnce(&Path) -> Result<(), ShellError>,
) -> Result<(String, CopyGuard), ShellError> {
    let mut name = source.file_stem().unwrap_or(OsStr::new("model")).to_owned();
    name.push(".glb");
    let (stored, path) = resource_file(project, &name)?;
    let copy = CopyGuard(Some(path.clone()));
    fill(&path)?;
    Ok((stored, copy))
}

fn write(path: &Path, bytes: &[u8], progress: Option<&Progress>) -> Result<(), ShellError> {
    const PIECE: usize = 4 << 20;
    let io = |error: std::io::Error| ShellError::Io(error.to_string());
    let mut file = std::fs::File::create(path).map_err(io)?;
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
