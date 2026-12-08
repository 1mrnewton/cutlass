//! Retouch, as eval sees it: what a clip's face search reads, and the
//! faces and sliders that touch up the clip at each frame.
//!
//! [`faces_ask`] names the search: the clip's whole file at [`FACES_RATE`]
//! samples a second, so a trim or split reuses it. A photo shows one
//! picture however long its clip, so its search is that one picture. The job finds the faces
//! in each sample with their eyes, nose and mouth, follows them through
//! the clip and keeps them where `cutlass_store::save_faces` says. At draw
//! time the kept faces are read once per clip and moved between samples
//! by `cutlass_motion::FaceTrack::at`. A clip with every skin slider at
//! zero reads nothing; one whose faces are not found yet, or that has
//! none, is drawn as it is.

use std::path::Path;
use std::sync::Arc;

use cutlass_effects::{Retouch, RetouchFace, segment_skin, segment_skin_at};
use cutlass_engine::{map_timeline, placement_of};
use cutlass_model::{Draft, MaterialRef, Micros, SKIN_KEYS, Segment, SegmentId, TimeRange};
use cutlass_store::{ClipFaces, FacesKey, load_faces};

use crate::enhance::{EnhanceAsk, EnhanceError};
use crate::media::OpenClips;
use crate::stable::{StableError, stable_ask};

/// The model and reading the faces are found with. Faces found another
/// way are not used.
pub const FACES_MODEL: &str = "yunet-2023mar-points-1";

/// Samples a second the faces are looked for at.
pub const FACES_RATE: f64 = 10.0;

/// What a clip's face search reads: its whole file at a rate.
#[derive(Clone, Debug, PartialEq)]
pub struct FacesAsk {
    pub source: std::path::PathBuf,
    /// The whole file, in its own time.
    pub range: TimeRange,
    pub rate: f64,
    /// The file is a photo: one picture, searched once.
    pub still: bool,
}

impl FacesAsk {
    /// The name its faces are kept under.
    #[must_use]
    pub fn key(&self) -> FacesKey {
        FacesKey {
            source: self.source.clone(),
            range: self.range.clone(),
            model: FACES_MODEL.into(),
            rate: self.rate,
        }
    }

    /// The same samples as [`crate::EnhanceFrames`] reads them, upright.
    #[must_use]
    pub fn frames(&self) -> EnhanceAsk {
        EnhanceAsk {
            source: self.source.clone(),
            range: self.range.clone(),
            rate: self.rate,
            level: 0,
            denoise: 0,
            deflicker: 0,
            interpolate: 0,
            motion_blur: None,
            keyed_blur: Vec::new(),
        }
    }
}

/// What finding the faces in clip `segment_id` searches. A relative file
/// stays inside `root`. A photo is searched once: its one picture, as one
/// sample.
pub fn faces_ask(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
) -> Result<FacesAsk, EnhanceError> {
    let still = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
        .is_some_and(|segment| {
            matches!(
                draft.materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Video(video)) if video.is_still()
            )
        });
    let file = stable_ask(draft, root, segment_id).map_err(|error| match error {
        StableError::Clip { reason } => EnhanceError::Clip {
            reason: reason
                .replace("steadied", "retouched")
                .replace("to steady", "to retouch"),
        },
        other => EnhanceError::Frame {
            reason: other.to_string(),
        },
    })?;
    // A photo's clip may be any length; its one picture is one sample.
    #[allow(clippy::cast_possible_truncation)]
    let range = if still {
        TimeRange::new(0, (1e6 / FACES_RATE).ceil() as i64)
    } else {
        file.range
    };
    Ok(FacesAsk {
        source: file.source,
        range,
        rate: FACES_RATE,
        still,
    })
}

/// Whether `segment` sets a skin slider, or keys one, so its faces are
/// wanted.
#[must_use]
pub fn wants_faces(draft: &Draft, segment: &Segment) -> bool {
    !segment_skin(draft, segment).is_identity()
        || segment
            .common_keyframes
            .iter()
            .any(|group| SKIN_KEYS.contains(&group.property_type.as_str()))
}

/// A clip's kept faces and what they were found for. `None` is a clip
/// whose faces are not found yet.
pub(crate) struct Faced {
    ask: FacesAsk,
    faces: Option<ClipFaces>,
}

impl Faced {
    /// The faces at `source`, a time in the file, as shares of the
    /// upright frame.
    fn at(&self, source: Micros) -> Vec<RetouchFace> {
        let Some(faces) = &self.faces else {
            return Vec::new();
        };
        #[allow(clippy::cast_precision_loss)]
        let place = (source.0 - self.ask.range.start.0) as f64 * self.ask.rate / 1_000_000.0;
        faces
            .track
            .at(place)
            .into_iter()
            .map(|at| {
                let seen = at.face.seen;
                RetouchFace {
                    x0: seen.x0,
                    y0: seen.y0,
                    x1: seen.x1,
                    y1: seen.y1,
                    points: seen.points,
                    weight: at.weight,
                }
            })
            .collect()
    }
}

/// The touch-ups over `segment` at timeline `time`: its sliders as keyed
/// there and its faces there, in shares of its upright picture. `None`
/// when every slider is at zero, the faces are not found yet, or none is
/// there: the clip is then drawn as it is, at no cost.
pub(crate) fn retouch_at(
    clips: &mut OpenClips,
    draft: &Draft,
    segment: &Segment,
    time: Micros,
) -> Option<Retouch> {
    if !wants_faces(draft, segment) {
        return None;
    }
    let skin = segment_skin_at(draft, segment, time);
    if skin.is_identity() {
        return None;
    }
    let root = clips.root()?.to_path_buf();
    let ask = faces_ask(draft, Some(&root), &segment.id).ok()?;
    let kept = clips
        .faces()
        .get(&segment.id)
        .filter(|kept| kept.ask == ask)
        .cloned();
    let kept = match kept {
        Some(kept) => kept,
        None => {
            let faces = load_faces(&root, &ask.key());
            let kept = Arc::new(Faced { ask, faces });
            clips.faces().insert(segment.id.clone(), kept.clone());
            kept
        }
    };
    let source = map_timeline(&placement_of(draft, segment).ok()?, time).ok()?;
    let retouch = Retouch {
        skin,
        faces: kept.at(source),
    };
    (!retouch.is_identity()).then_some(retouch)
}

#[cfg(test)]
mod tests;
