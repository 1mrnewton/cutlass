//! Retouch, as eval sees it: what a clip's face search reads, and the
//! faces and sliders that touch up the clip at each frame.
//!
//! [`faces_ask`] names the search: the clip's whole file at [`faces_rate`]
//! samples a second, so a trim or split reuses it. A photo shows one
//! picture however long its clip, so its search is that one picture.
//! Faces kept at another of [`FACES_RATES`], by a computer for a project
//! now on a phone or the other way, are used as they are
//! ([`kept_faces`]): the samples are a place in the file, whatever their
//! rate. [`missing_faces`] names the searches a project lacks, for a
//! shell to run when it is idle. The job finds the faces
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
use crate::nested::{Missing, drawn_clips, missing};
use crate::stable::{StableError, stable_ask};

/// The model and reading the faces are found with. Faces found another
/// way are not used.
pub const FACES_MODEL: &str = "yunet-2023mar-points-1";

/// Samples a second the faces are looked for at.
pub const FACES_RATE: f64 = 10.0;

/// Samples a second for a long file on a phone.
pub const FACES_RATE_LONG: f64 = 5.0;

/// A file longer than this is long: half a minute.
pub const FACES_LONG: Micros = Micros(30_000_000);

/// Every rate faces are kept at, so those found at one are read where
/// another would be asked for.
pub const FACES_RATES: [f64; 2] = [FACES_RATE, FACES_RATE_LONG];

/// Samples a second a file `length` long is searched at. The search costs
/// the same for each sample, a seek, a decode and the detector: on an M5
/// Pro 23 ms a 720p sample, 43 ms a 1080p one and 80 ms a 4K one
/// (`face_search_cost` in `cutlass_vision`), so a second of 1080p video
/// takes 0.44 s at 10 samples a second and half that at 5. A computer
/// always reads [`FACES_RATE`]. A phone, a few times slower, reads it for
/// a file up to [`FACES_LONG`], where the wait stays short, and
/// [`FACES_RATE_LONG`] for a longer one: a face moves little in a fifth
/// of a second, and the faces between samples are placed on the straight
/// line between them either way.
#[must_use]
pub fn faces_rate(phone: bool, length: Micros) -> f64 {
    if phone && length.0 > FACES_LONG.0 {
        FACES_RATE_LONG
    } else {
        FACES_RATE
    }
}

/// Whether this build is a phone's.
const PHONE: bool = cfg!(any(target_os = "ios", target_os = "android"));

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
        self.key_at(self.rate)
    }

    /// The name faces found at `rate` are kept under.
    fn key_at(&self, rate: f64) -> FacesKey {
        FacesKey {
            source: self.source.clone(),
            range: self.range.clone(),
            model: FACES_MODEL.into(),
            rate,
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
    let (range, rate) = if still {
        (
            TimeRange::new(0, (1e6 / FACES_RATE).ceil() as i64),
            FACES_RATE,
        )
    } else {
        let rate = faces_rate(PHONE, file.range.duration);
        (file.range, rate)
    };
    Ok(FacesAsk {
        source: file.source,
        range,
        rate,
        still,
    })
}

/// The faces project `root` keeps for `ask`, and the rate they were found
/// at: `ask`'s own first, then the other [`FACES_RATES`]. `None` when the
/// search has not been made.
#[must_use]
pub fn kept_faces(root: &Path, ask: &FacesAsk) -> Option<(f64, ClipFaces)> {
    std::iter::once(ask.rate)
        .chain(FACES_RATES.into_iter().filter(|rate| *rate != ask.rate))
        .find_map(|rate| load_faces(root, &ask.key_at(rate)).map(|faces| (rate, faces)))
}

/// What a clip's face search came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacesFound {
    /// The search has not been made, or its file is gone.
    NotLooked,
    /// The search found no face anywhere in the file: the sliders have
    /// nothing to touch up.
    NoFace,
    /// A face is in at least part of the file.
    Faces,
}

/// What project `root` keeps of `ask`'s search.
#[must_use]
pub fn faces_found(root: &Path, ask: &FacesAsk) -> FacesFound {
    match kept_faces(root, ask) {
        None => FacesFound::NotLooked,
        Some((_, faces)) if faces.track.is_empty() => FacesFound::NoFace,
        Some(_) => FacesFound::Faces,
    }
}

/// The searches the retouched clips of `draft` and of its compound clips
/// need that project `root` lacks: what a shell runs when nothing else is,
/// so a slider set by the assistant, over `cutlass mcp` or on another
/// machine gets its faces. With `range` only those a frame there shows. A
/// clip whose file cannot be read is passed over.
#[must_use]
pub fn missing_faces(
    draft: &Draft,
    root: &Path,
    range: Option<&TimeRange>,
) -> Vec<Missing<FacesAsk>> {
    missing(drawn_clips(draft, range), |draft, segment| {
        if !wants_faces(draft, segment) {
            return None;
        }
        let ask = faces_ask(draft, Some(root), &segment.id).ok()?;
        (ask.source.is_file() && kept_faces(root, &ask).is_none()).then_some(ask)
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
    /// The faces, and the samples a second they were found at.
    faces: Option<(f64, ClipFaces)>,
}

impl Faced {
    /// The faces at `source`, a time in the file, as shares of the
    /// upright frame.
    fn at(&self, source: Micros) -> Vec<RetouchFace> {
        let Some((rate, faces)) = &self.faces else {
            return Vec::new();
        };
        #[allow(clippy::cast_precision_loss)]
        let place = (source.0 - self.ask.range.start.0) as f64 * rate / 1_000_000.0;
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
            let faces = kept_faces(&root, &ask);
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
