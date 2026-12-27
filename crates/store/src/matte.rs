//! Matte videos for Remove BG, kept in the project's `Resources/video_matte`
//! folder.
//!
//! A matte video holds how much of each pixel of one stretch of one source
//! file is the subject, as a grey picture a frame (white kept, black
//! removed), made once by a slow model and kept with the project so export
//! and other machines find it. Its name works as a depth video's does: a
//! hash of the file as it is on disk, the model, the rate and, for Custom
//! removal, the picks, then the stretch. So trimming a clip keeps its matte,
//! and a changed source or a new pick finds none.

use std::path::{Path, PathBuf};

use cutlass_model::TimeRange;

use crate::StoreError;
use crate::enhance::{copy_file, find_copy, source_stems};
use crate::folder::{RESOURCES_DIR, io_error, stay_inside};

const MATTE_DIR: &str = "video_matte";

/// What a matte video was made from and how.
#[derive(Clone, Debug, PartialEq)]
pub struct MatteKey {
    /// The source file, as the shell opened it.
    pub source: PathBuf,
    /// The model that found the subject, so a better model makes new ones.
    pub model: String,
    /// Pictures per second in the matte video, 0 for one with a picture
    /// for each of its file's own frames.
    pub rate: f64,
    /// What Custom removal's picks are worth, empty for Auto removal.
    pub picks: String,
}

impl MatteKey {
    fn stems(&self, project: &Path) -> Result<Vec<String>, StoreError> {
        let mut bytes = b"matte\0".to_vec();
        bytes.extend_from_slice(self.model.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(&self.rate.to_bits().to_le_bytes());
        bytes.push(0);
        bytes.extend_from_slice(self.picks.as_bytes());
        source_stems(project, &self.source, &bytes)
    }
}

/// Where the matte video of `range` made as `key` says goes, in the project
/// at `project`. The folder is made; the file is not.
pub fn matte_file(
    project: &Path,
    key: &MatteKey,
    range: &TimeRange,
) -> Result<PathBuf, StoreError> {
    copy_file(project, &key.stems(project)?, MATTE_DIR, range)
}

/// The shortest matte video made as `key` says whose stretch covers
/// `range`, and that stretch, or `None` when there is none or the source
/// cannot be read.
#[must_use]
pub fn find_matte(
    project: &Path,
    key: &MatteKey,
    range: &TimeRange,
) -> Option<(PathBuf, TimeRange)> {
    find_copy(project, &key.stems(project).ok()?, MATTE_DIR, range)
}

/// Remove every matte video in the project at `project` but those in
/// `keep`, and any a job left half written; how many went. Mattes are made
/// again when needed, so a project does not keep one for every trim and
/// pick it has had.
pub fn remove_mattes_but(project: &Path, keep: &[PathBuf]) -> Result<usize, StoreError> {
    remove_made_but(project, MATTE_DIR, keep)
}

/// Copy the finished matte videos of the project or template at `from`
/// into the project at `to`, leaving any already there, and return the
/// copies. A matte is named for its file's path inside the project, its
/// size and its last change, so it cuts that file again in `to` when the
/// file went there under the same path with its time kept
/// ([`keep_time`]). One that fits no file there is never read, and goes
/// with the next [`remove_mattes_but`]. A link is not followed.
pub(crate) fn carry_mattes(from: &Path, to: &Path) -> Result<Vec<PathBuf>, StoreError> {
    carry_made(from, to, MATTE_DIR)
}

/// [`carry_mattes`] for the videos in `made`, a folder of the resources
/// whose files are named as mattes are.
///
/// A video is found by its name alone, so one must never stand under its
/// name half copied: each is copied under a `.part` name, which nothing
/// reads and the next sweep removes, and renamed when it is whole. When
/// one cannot be copied, the copies made so far are removed with it.
pub(crate) fn carry_made(from: &Path, to: &Path, made: &str) -> Result<Vec<PathBuf>, StoreError> {
    carry_made_as(from, to, made, "mp4")
}

/// [`carry_made`] for the files of `made` with the extension `extension`:
/// what else is kept for a clip's file under a name made as a matte's is.
pub(crate) fn carry_made_as(
    from: &Path,
    to: &Path,
    made: &str,
    extension: &str,
) -> Result<Vec<PathBuf>, StoreError> {
    let source = from.join(RESOURCES_DIR).join(made);
    let entries = match std::fs::read_dir(&source) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(io_error(&source, error)),
    };
    let to = to.canonicalize().map_err(|error| io_error(to, error))?;
    let folder = to.join(RESOURCES_DIR).join(made);
    let mut copied = Vec::new();
    for entry in entries.take(MAX_CARRIED).flatten() {
        let path = entry.path();
        let finished = path.extension().and_then(|ext| ext.to_str()) == Some(extension);
        if !finished || !entry.file_type().is_ok_and(|kind| kind.is_file()) {
            continue;
        }
        let copy = folder.join(entry.file_name());
        if copy.exists() {
            continue;
        }
        if let Err(error) = copy_whole(&to, &folder, &path, &copy) {
            for copy in copied {
                let _ = std::fs::remove_file(copy);
            }
            return Err(error);
        }
        copied.push(copy);
    }
    Ok(copied)
}

/// Copy `from` to `copy` in `folder` of the project at `project`, so that
/// `copy` is there whole or not at all.
fn copy_whole(project: &Path, folder: &Path, from: &Path, copy: &Path) -> Result<(), StoreError> {
    std::fs::create_dir_all(folder).map_err(|error| io_error(folder, error))?;
    stay_inside(project, folder)?;
    let mut name = copy.as_os_str().to_owned();
    name.push(".part");
    let part = PathBuf::from(name);
    let whole = std::fs::copy(from, &part)
        .map_err(|error| io_error(&part, error))
        .and_then(|_| std::fs::rename(&part, copy).map_err(|error| io_error(copy, error)));
    if whole.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    whole
}

/// The most videos of one folder a template brings into a project.
const MAX_CARRIED: usize = 4096;

/// Give the copy at `to` the last change time of `from`, where the system
/// lets it. Files made from a source (mattes, cleaned sounds) are named
/// for its size and that time, so a copy that keeps both keeps them.
pub(crate) fn keep_time(from: &Path, to: &Path) {
    let Ok(changed) = std::fs::metadata(from).and_then(|meta| meta.modified()) else {
        return;
    };
    if let Ok(file) = std::fs::OpenOptions::new().write(true).open(to) {
        let _ = file.set_modified(changed);
    }
}

/// Remove every video in `folder` of the project's resources but those in
/// `keep`, and any a job left half written; how many went.
pub(crate) fn remove_made_but(
    project: &Path,
    folder: &str,
    keep: &[PathBuf],
) -> Result<usize, StoreError> {
    let project = project
        .canonicalize()
        .map_err(|error| io_error(project, error))?;
    let folder = project.join(RESOURCES_DIR).join(folder);
    let entries = match std::fs::read_dir(&folder) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(io_error(&folder, error)),
    };
    stay_inside(&project, &folder)?;
    let keep: Vec<PathBuf> = keep
        .iter()
        .filter_map(|path| path.canonicalize().ok())
        .collect();
    let mut removed = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        let made = matches!(
            path.extension().and_then(|ext| ext.to_str()),
            Some("mp4" | "part")
        );
        if !made || !path.is_file() || stay_inside(&project, &path).is_err() {
            continue;
        }
        if keep.contains(&path) {
            continue;
        }
        std::fs::remove_file(&path).map_err(|error| io_error(&path, error))?;
        removed += 1;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests;
