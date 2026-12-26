//! Where Auto reframe found each clip's subject, kept in the project's
//! `Resources/video_reframe` folder.
//!
//! Finding the subject reads the clip's whole file with a model, so it is
//! done once and kept with the project; the window is planned from it at
//! draw time, so another shape or setting needs no new search. A file is
//! named by the source as it is on disk (path, size, last change), the
//! model and the rate, so a changed source finds none. A source inside the
//! project is named by its path from the project's folder, as copies are
//! (`enhance.rs`); files named by the whole path are still read.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use cutlass_model::TimeRange;
use cutlass_motion::Subject;
use serde::{Deserialize, Serialize};

use crate::StoreError;
use crate::enhance::source_stems;
use crate::folder::{RESOURCES_DIR, io_error, stay_inside, write_bytes};

const REFRAME_DIR: &str = "video_reframe";

/// The version of the file this build writes and reads.
const VERSION: u32 = 1;

/// The largest file read back.
const MAX_BYTES: u64 = 64 * 1024 * 1024;

/// The most samples a kept file may hold: over two days at 5 a second.
const MAX_SUBJECTS: usize = 1_000_000;

/// What was searched: a stretch of one file at a rate, with a model.
#[derive(Clone, Debug, PartialEq)]
pub struct ReframeKey {
    /// The source file, as the shell opened it.
    pub source: PathBuf,
    /// The stretch searched, in the file's own time.
    pub range: TimeRange,
    /// The model that found the subject, so a better one searches again.
    pub model: String,
    /// Samples a second.
    pub rate: f64,
}

/// Where the subject was in each sample of a clip, and the size of the
/// upright frames it was found in.
#[derive(Clone, Debug, PartialEq)]
pub struct SubjectPath {
    pub width: u32,
    pub height: u32,
    pub subjects: Vec<Subject>,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    version: u32,
    width: u32,
    height: u32,
    /// Each sample as `[x, y, weight]`.
    subjects: Vec<[f64; 3]>,
}

impl ReframeKey {
    /// The files this key's path may be kept in, the one a new path is
    /// written to first.
    fn files(&self, project: &Path) -> Result<Vec<PathBuf>, StoreError> {
        let mut bytes = b"reframe\0".to_vec();
        bytes.extend_from_slice(&self.range.start.0.to_le_bytes());
        bytes.extend_from_slice(&self.range.duration.0.to_le_bytes());
        bytes.extend_from_slice(self.model.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(&self.rate.to_bits().to_le_bytes());
        let folder = project.join(RESOURCES_DIR).join(REFRAME_DIR);
        Ok(source_stems(project, &self.source, &bytes)?
            .into_iter()
            .map(|stem| folder.join(format!("{stem}.json")))
            .collect())
    }
}

/// Keep `path`, found as `key` says, in the project at `project`. A sample
/// that is not a number is kept as nothing found.
pub fn save_subject_path(
    project: &Path,
    key: &ReframeKey,
    path: &SubjectPath,
) -> Result<(), StoreError> {
    let project = project
        .canonicalize()
        .map_err(|error| io_error(project, error))?;
    let file = key
        .files(&project)?
        .into_iter()
        .next()
        .ok_or_else(|| io_error(&project, std::io::ErrorKind::NotFound.into()))?;
    let subjects = path
        .subjects
        .iter()
        .map(|s| {
            let row = [s.x, s.y, s.weight];
            if row.iter().all(|v| v.is_finite()) {
                row
            } else {
                [0.5, 0.5, 0.0]
            }
        })
        .collect();
    let stored = Stored {
        version: VERSION,
        width: path.width,
        height: path.height,
        subjects,
    };
    let bytes = serde_json::to_vec(&stored).map_err(|error| StoreError::Json {
        path: file.clone(),
        message: error.to_string(),
    })?;
    write_bytes(&project, &file, &bytes)
}

/// Whether the project at `project` keeps a file for `key`, unread: enough
/// for a look after every edit, where reading a long clip's path is not.
#[must_use]
pub fn has_subject_path(project: &Path, key: &ReframeKey) -> bool {
    project
        .canonicalize()
        .ok()
        .and_then(|project| key.files(&project).ok())
        .is_some_and(|files| files.iter().any(|file| file.is_file()))
}

/// The path kept for `key` in the project at `project`, or `None` when
/// there is none, the source changed since, or the file is not one this
/// build reads.
#[must_use]
pub fn load_subject_path(project: &Path, key: &ReframeKey) -> Option<SubjectPath> {
    let project = project.canonicalize().ok()?;
    key.files(&project)
        .ok()?
        .iter()
        .find_map(|file| load_from(&project, file))
}

/// Copy the subject paths of the project or template at `from` into the
/// project at `to`, as mattes are copied (`matte.rs`), and return the
/// copies.
pub(crate) fn carry_subject_paths(from: &Path, to: &Path) -> Result<Vec<PathBuf>, StoreError> {
    crate::matte::carry_made_as(from, to, REFRAME_DIR, "json")
}

/// The path kept in `file`, as [`load_subject_path`] reads it.
fn load_from(project: &Path, file: &Path) -> Option<SubjectPath> {
    stay_inside(project, file).ok()?;
    let mut bytes = Vec::new();
    File::open(file)
        .ok()?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_BYTES {
        return None;
    }
    let stored: Stored = serde_json::from_slice(&bytes).ok()?;
    if stored.version != VERSION
        || stored.width == 0
        || stored.height == 0
        || stored.subjects.is_empty()
        || stored.subjects.len() > MAX_SUBJECTS
    {
        return None;
    }
    Some(SubjectPath {
        width: stored.width,
        height: stored.height,
        subjects: stored
            .subjects
            .iter()
            .map(|&[x, y, weight]| Subject { x, y, weight })
            .collect(),
    })
}

#[cfg(test)]
mod tests;
