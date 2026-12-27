//! The faces Retouch found in each clip, kept in the project's
//! `Resources/video_faces` folder.
//!
//! Finding them reads the clip's whole file with a detector, so it is done
//! once and kept with the project; the touch-ups are placed by them at
//! draw time, so another setting, a trim or a split needs no new search. A
//! file is named as Auto reframe's are (`reframe.rs`): by the source as it
//! is on disk, the model and the rate, so a changed source finds none.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use cutlass_model::TimeRange;
use cutlass_motion::{Face, FaceTrack, MAX_FACES, Seen};
use serde::{Deserialize, Serialize};

use crate::StoreError;
use crate::enhance::source_stems;
use crate::folder::{RESOURCES_DIR, io_error, stay_inside, write_bytes};

const FACES_DIR: &str = "video_faces";

/// The version of the file this build writes and reads.
const VERSION: u32 = 1;

/// The largest file read back.
const MAX_BYTES: u64 = 256 * 1024 * 1024;

/// The most samples a kept file may hold: over a day at 10 a second.
const MAX_SAMPLES: usize = 1_000_000;

/// What was searched: a stretch of one file at a rate, with a model.
#[derive(Clone, Debug, PartialEq)]
pub struct FacesKey {
    /// The source file, as the shell opened it.
    pub source: PathBuf,
    /// The stretch searched, in the file's own time.
    pub range: TimeRange,
    /// The model that found the faces, so a better one searches again.
    pub model: String,
    /// Samples a second.
    pub rate: f64,
}

/// The faces in each sample of a clip, followed through it, and the size
/// of the upright frames they were found in. Places are shares of the
/// frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipFaces {
    pub width: u32,
    pub height: u32,
    pub track: FaceTrack,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    version: u32,
    width: u32,
    height: u32,
    /// Each sample's faces, each as its id, its box (left, top, right,
    /// bottom), its score, then its five points across and down.
    samples: Vec<Vec<[f32; 16]>>,
}

impl FacesKey {
    /// The files this key's faces may be kept in, the one new faces are
    /// written to first.
    fn files(&self, project: &Path) -> Result<Vec<PathBuf>, StoreError> {
        let mut bytes = b"faces\0".to_vec();
        bytes.extend_from_slice(&self.range.start.0.to_le_bytes());
        bytes.extend_from_slice(&self.range.duration.0.to_le_bytes());
        bytes.extend_from_slice(self.model.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(&self.rate.to_bits().to_le_bytes());
        let folder = project.join(RESOURCES_DIR).join(FACES_DIR);
        Ok(source_stems(project, &self.source, &bytes)?
            .into_iter()
            .map(|stem| folder.join(format!("{stem}.json")))
            .collect())
    }
}

fn row(face: &Face) -> [f32; 16] {
    let s = face.seen;
    #[allow(clippy::cast_precision_loss)]
    let mut row = [
        face.id as f32,
        s.x0,
        s.y0,
        s.x1,
        s.y1,
        s.score,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    for (n, (x, y)) in s.points.iter().enumerate() {
        row[6 + 2 * n] = *x;
        row[7 + 2 * n] = *y;
    }
    row
}

/// A kept row as a face, or `None` when a value is not a share of the
/// frame or the id is not a whole number.
fn face(row: &[f32; 16]) -> Option<Face> {
    let id = row[0];
    if !(id.is_finite() && id >= 0.0 && id.fract() == 0.0 && id < 16_777_216.0) {
        return None;
    }
    let mut points = [(0.0, 0.0); 5];
    for (n, point) in points.iter_mut().enumerate() {
        *point = (row[6 + 2 * n], row[7 + 2 * n]);
    }
    let seen = Seen {
        x0: row[1],
        y0: row[2],
        x1: row[3],
        y1: row[4],
        score: row[5],
        points,
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    seen.is_sound().then_some(Face {
        id: id as u32,
        seen,
    })
}

/// Keep `faces`, found as `key` says, in the project at `project`. A face
/// with a value that is not a share of the frame is left out.
pub fn save_faces(project: &Path, key: &FacesKey, faces: &ClipFaces) -> Result<(), StoreError> {
    let project = project
        .canonicalize()
        .map_err(|error| io_error(project, error))?;
    let file = key
        .files(&project)?
        .into_iter()
        .next()
        .ok_or_else(|| io_error(&project, std::io::ErrorKind::NotFound.into()))?;
    let samples = faces
        .track
        .samples
        .iter()
        .map(|sample| {
            sample
                .iter()
                .filter(|face| face.seen.is_sound())
                .take(MAX_FACES)
                .map(row)
                .collect()
        })
        .collect();
    let stored = Stored {
        version: VERSION,
        width: faces.width,
        height: faces.height,
        samples,
    };
    let bytes = serde_json::to_vec(&stored).map_err(|error| StoreError::Json {
        path: file.clone(),
        message: error.to_string(),
    })?;
    write_bytes(&project, &file, &bytes)
}

/// The faces kept for `key` in the project at `project`, or `None` when
/// there are none, the source changed since, or the file is not one this
/// build reads. A sample with more than [`MAX_FACES`] faces, or a face
/// with a value out of the frame, makes the whole file unread.
#[must_use]
pub fn load_faces(project: &Path, key: &FacesKey) -> Option<ClipFaces> {
    let project = project.canonicalize().ok()?;
    key.files(&project)
        .ok()?
        .iter()
        .find_map(|file| load_from(&project, file))
}

/// Copy the faces kept in the project or template at `from` into the
/// project at `to`, as mattes are copied (`matte.rs`), and return the
/// copies.
pub(crate) fn carry_faces(from: &Path, to: &Path) -> Result<Vec<PathBuf>, StoreError> {
    crate::matte::carry_made_as(from, to, FACES_DIR, "json")
}

/// The faces kept in `file`, as [`load_faces`] reads them.
fn load_from(project: &Path, file: &Path) -> Option<ClipFaces> {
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
        || stored.samples.is_empty()
        || stored.samples.len() > MAX_SAMPLES
    {
        return None;
    }
    let mut samples = Vec::with_capacity(stored.samples.len());
    for sample in &stored.samples {
        if sample.len() > MAX_FACES {
            return None;
        }
        samples.push(sample.iter().map(face).collect::<Option<Vec<Face>>>()?);
    }
    Some(ClipFaces {
        width: stored.width,
        height: stored.height,
        track: FaceTrack { samples },
    })
}

#[cfg(test)]
mod tests;
