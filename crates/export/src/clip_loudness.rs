//! One clip's loudness, measured as Normalize loudness needs it: the clip
//! alone, through the same mix and meter the movie export masters with.

use std::fmt;
use std::path::Path;

use cutlass_eval::ReaderFactory;
use cutlass_model::{Draft, MaterialRef, Normalize, SegmentId, TrackAttribute};

use crate::{AudioExport, ExportError, MOVIE_SOUND, measure_mix};

/// Why a clip's loudness was not read.
#[derive(Debug, PartialEq)]
pub enum ClipLoudnessError {
    /// No clip of the draft's own tracks has that id.
    NoClip,
    /// The clip is too short or too quiet to read, or has no sound.
    NoLoudness,
    /// The clip's sound could not be mixed.
    Mix(ExportError),
}

impl fmt::Display for ClipLoudnessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoClip => formatter.write_str("no clip on the timeline has that id"),
            Self::NoLoudness => formatter.write_str(
                "the clip is too short or too quiet to measure, or has no sound of its own",
            ),
            Self::Mix(error) => write!(formatter, "the clip's sound could not be read: {error}"),
        }
    }
}

impl std::error::Error for ClipLoudnessError {}

/// The integrated loudness, in LUFS, of clip `segment_id` of `draft`'s own
/// tracks as a Normalize brings it to a target: the clip alone, with its
/// voice, speed and filled side, at volume 1 with no volume keys, no fades
/// and no normalize gain, on a track that is not muted. Measured as
/// ITU-R BS.1770 by the meter the movie export masters with. Each file is
/// read through `readers`, relative to `root`. The draft is not written.
///
/// # Errors
///
/// [`ClipLoudnessError`] when there is no such clip, it has no loudness to
/// read, or its sound cannot be mixed.
pub fn clip_loudness(
    draft: &Draft,
    segment_id: &SegmentId,
    readers: &ReaderFactory,
    root: Option<&Path>,
) -> Result<f64, ClipLoudnessError> {
    let Some((track, segment)) = draft.tracks.iter().find_map(|track| {
        track
            .segments
            .iter()
            .find(|segment| &segment.id == segment_id)
            .map(|segment| (track, segment))
    }) else {
        return Err(ClipLoudnessError::NoClip);
    };
    let mut alone = draft.clone();
    let mut track = track.clone();
    let mut segment = segment.clone();
    let range = segment.target.clone();
    segment.volume = 1.0;
    segment.normalize = None;
    segment.common_keyframes.retain(|group| {
        group.property_type != cutlass_model::VOLUME_KEY && group.property_type != "volume"
    });
    segment
        .extra_material_refs
        .retain(|id| !matches!(draft.materials.get(id.as_str()), Some(MaterialRef::Fade(_))));
    track.attribute =
        TrackAttribute(track.attribute.0 & !(TrackAttribute::MUTE | TrackAttribute::MUTE_BY_SOLO));
    track.segments = vec![segment];
    alone.tracks = vec![track];
    let sound = AudioExport {
        ceiling: None,
        loudness: None,
        ..MOVIE_SOUND
    };
    let measured =
        measure_mix(&alone, range, sound, readers, root).map_err(ClipLoudnessError::Mix)?;
    measured
        .levels
        .integrated
        .filter(|loudness| loudness.is_finite())
        .ok_or(ClipLoudnessError::NoLoudness)
}

/// The gain, in dB, that brings a clip measured at `loudness` LUFS to
/// `target`, held inside what a clip may store.
#[must_use]
pub fn normalize_gain(loudness: f64, target: f64) -> f64 {
    (target - loudness).clamp(-Normalize::MAX_GAIN_DB, Normalize::MAX_GAIN_DB)
}

#[cfg(test)]
mod tests {
    use super::{ClipLoudnessError, normalize_gain};

    #[test]
    fn the_gain_meets_the_target_and_stops_at_what_a_clip_stores() {
        assert_eq!(normalize_gain(-20.0, -14.0), 6.0);
        assert_eq!(normalize_gain(-8.0, -14.0), -6.0);
        assert_eq!(normalize_gain(-70.0, -14.0), 30.0);
        assert_eq!(normalize_gain(10.0, -23.0), -30.0);
    }

    #[test]
    fn a_missing_clip_is_named() {
        let draft = cutlass_model::Draft::empty("D");
        let readers = cutlass_eval::ReaderFactory::new();
        assert_eq!(
            super::clip_loudness(&draft, &"nope".into(), &readers, None),
            Err(ClipLoudnessError::NoClip)
        );
    }
}
