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
                "the clip is too short or too quiet to measure, or nothing is heard while it plays",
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

/// What measuring several clips for a Normalize found.
#[derive(Debug, PartialEq)]
pub struct ClipsLoudness {
    /// Each clip that could be measured, and its loudness in LUFS.
    pub measured: Vec<(SegmentId, f64)>,
    /// Why the last clip that could not be measured could not.
    pub failed: Option<ClipLoudnessError>,
}

impl ClipsLoudness {
    /// What each measured clip stores to play at `target` LUFS.
    #[must_use]
    pub fn normalized(&self, target: f64) -> Vec<(SegmentId, Normalize)> {
        self.measured
            .iter()
            .map(|(segment_id, loudness)| {
                let gain = normalize_gain(*loudness, target);
                (segment_id.clone(), Normalize::new(target, gain))
            })
            .collect()
    }
}

/// Measure each of `clips` alone, as [`clip_loudness`] does, in order.
/// `progress` hears the share done before each clip, 0 to 1, and stops the
/// measuring by answering false: `None` then. Slow: it reads every clip's
/// sound, so run it off the interface's thread.
pub fn clips_loudness(
    draft: &Draft,
    clips: &[SegmentId],
    readers: &ReaderFactory,
    root: Option<&Path>,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Option<ClipsLoudness> {
    let total = clips.len().max(1) as f32;
    let mut found = ClipsLoudness {
        measured: Vec::with_capacity(clips.len()),
        failed: None,
    };
    for (done, segment_id) in clips.iter().enumerate() {
        if !progress(done as f32 / total) {
            return None;
        }
        match clip_loudness(draft, segment_id, readers, root) {
            Ok(loudness) => found.measured.push((segment_id.clone(), loudness)),
            Err(error) => found.failed = Some(error),
        }
    }
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::{ClipLoudnessError, ClipsLoudness, clips_loudness, normalize_gain};
    use cutlass_model::{Normalize, SegmentId};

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

    #[test]
    fn several_clips_are_measured_in_order_until_told_to_stop() {
        let draft = cutlass_model::Draft::empty("D");
        let readers = cutlass_eval::ReaderFactory::new();
        let clips = [SegmentId::new("a"), SegmentId::new("b")];
        let mut heard = Vec::new();
        let found = clips_loudness(&draft, &clips, &readers, None, &mut |done| {
            heard.push(done);
            true
        })
        .unwrap();
        assert_eq!(heard, [0.0, 0.5]);
        assert!(found.measured.is_empty());
        assert_eq!(found.failed, Some(ClipLoudnessError::NoClip));
        // Stopped before the second clip, nothing is handed back.
        let mut asked = 0;
        let stopped = clips_loudness(&draft, &clips, &readers, None, &mut |_| {
            asked += 1;
            asked < 2
        });
        assert_eq!(stopped, None);
        assert_eq!(asked, 2);
    }

    #[test]
    fn each_measured_clip_stores_the_gain_to_the_target() {
        let found = ClipsLoudness {
            measured: vec![(SegmentId::new("a"), -20.0), (SegmentId::new("b"), -70.0)],
            failed: None,
        };
        assert_eq!(
            found.normalized(-14.0),
            [
                (SegmentId::new("a"), Normalize::new(-14.0, 6.0)),
                (SegmentId::new("b"), Normalize::new(-14.0, 30.0)),
            ]
        );
    }
}
