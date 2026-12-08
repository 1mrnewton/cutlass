//! Retouch's face search: read a clip's whole file a few times a second,
//! find the faces in each sample with their eyes, nose and mouth, and
//! follow them through the clip. A photo is one sample: its one picture.
//!
//! YuNet finds each face's box and five points; `cutlass_motion::link_faces`
//! links them from sample to sample, fills short misses, drops one-sample
//! false finds and smooths each face's path. The job needs no session and
//! writes no draft; [`keep_faces`] is the job every shell runs, which
//! keeps what it finds in the project with `cutlass_store::save_faces`.

use cutlass_eval::{EnhanceError, EnhanceFrames, FacesAsk, ReaderFactory};
use cutlass_motion::{MAX_FACES, Seen, link_faces};
use cutlass_store::{ClipFaces, save_faces};

use crate::enhance_job::rgb_of;
use crate::{Detector, EnhanceJobError, FaceFound, Image};

/// Find the faces in each of `ask`'s samples with `detector`, the face
/// detector, and follow them through the clip. `progress` hears the share
/// done after each sample, and stops the job by answering `false`.
pub fn find_faces(
    readers: &ReaderFactory,
    detector: &Detector,
    ask: &FacesAsk,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<ClipFaces, EnhanceJobError> {
    let opened = if ask.still {
        EnhanceFrames::open_picture(readers, &ask.frames())
    } else {
        EnhanceFrames::open(readers, &ask.frames())
    };
    let mut frames = opened.map_err(|error| {
        EnhanceJobError::Clip(match error {
            EnhanceError::Clip { reason } => EnhanceError::Clip {
                reason: reason.replace("enhanced", "retouched"),
            },
            other => other,
        })
    })?;
    if frames.is_empty() {
        return Err(EnhanceJobError::Clip(EnhanceError::Clip {
            reason: "the clip has no frames to retouch".into(),
        }));
    }
    let count = frames.len();
    let mut size = (0, 0);
    let mut seen = Vec::with_capacity(count);
    for k in 0..count {
        let picture = frames.frame(k).map_err(EnhanceJobError::Clip)?;
        if k == 0 {
            size = (picture.width(), picture.height());
        }
        let rgb = rgb_of(picture.rgba());
        let image = Image {
            width: picture.width(),
            height: picture.height(),
            rgb: &rgb,
        };
        let found = detector
            .faces_with_points(&image)
            .map_err(EnhanceJobError::Vision)?;
        seen.push(shares(&found, (image.width, image.height)));
        #[allow(clippy::cast_precision_loss)]
        let done = (k + 1) as f32 / count as f32;
        if !progress(done) {
            return Err(EnhanceJobError::Stopped);
        }
    }
    Ok(ClipFaces {
        width: size.0,
        height: size.1,
        track: link_faces(&seen),
    })
}

/// Find `ask`'s faces as [`find_faces`] does and keep them in project
/// `root`, where the preview and export read them. A search that finds no
/// face is kept too, so it is not made again and a shell can say so.
///
/// # Errors
///
/// As [`find_faces`], or [`EnhanceJobError::Clip`] when the faces could
/// not be kept.
pub fn keep_faces(
    readers: &ReaderFactory,
    detector: &Detector,
    ask: &FacesAsk,
    root: &std::path::Path,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<ClipFaces, EnhanceJobError> {
    let faces = find_faces(readers, detector, ask, progress)?;
    save_faces(root, &ask.key(), &faces).map_err(|error| {
        EnhanceJobError::Clip(EnhanceError::Frame {
            reason: format!("the faces found were not kept: {error}"),
        })
    })?;
    Ok(faces)
}

/// The faces `found` in a `size` frame as shares of it, the first
/// [`MAX_FACES`] (the detector gives the surest first).
#[must_use]
pub fn shares(found: &[FaceFound], size: (u32, u32)) -> Vec<Seen> {
    if size.0 == 0 || size.1 == 0 {
        return Vec::new();
    }
    #[allow(clippy::cast_precision_loss)]
    let (w, h) = (size.0 as f32, size.1 as f32);
    found
        .iter()
        .take(MAX_FACES)
        .map(|face| Seen {
            x0: face.found.x0 / w,
            y0: face.found.y0 / h,
            x1: face.found.x1 / w,
            y1: face.found.y1 / h,
            score: face.found.score,
            points: face.points.map(|(x, y)| (x / w, y / h)),
        })
        .collect()
}

#[cfg(test)]
mod tests;
