//! The Audio panel's own sound rows for the selected clips: Normalize
//! loudness, Fill channel and the Voice changer.
//!
//! Normalize measures each clip alone as a job, with the meter the movie
//! export masters with, and stores the gain that brings it to the target
//! on the clip, every clip as one undo step. Fill channel and the voice
//! are stored at once. Each goes through the session's own request, so
//! the assistant and the phones change the same thing.

use cutlass_export::{ClipLoudnessError, clip_loudness, normalize_gain};
use cutlass_model::{
    Draft, FillChannel, MaterialRef, Normalize, SegmentId, TrackAttribute, TrackType, VoiceChange,
};
use cutlass_session::Request;

use super::{Shell, ShellError};

/// The Normalize job's label.
pub(crate) const NORMALIZE_JOB: &str = "Normalize loudness";

/// The selected clip's sound settings, as the Audio panel shows them.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipSound {
    pub normalize: Option<Normalize>,
    pub fill: Option<FillChannel>,
    pub voice: Option<VoiceChange>,
    /// Whether a voice can go on it: a compound clip's voice is changed on
    /// the clips inside it.
    pub takes_voice: bool,
}

/// Whether clip `segment_id` of `draft` can hold a sound and is on a lane
/// that is not locked, and whether it is a compound.
fn sound_clip(draft: &Draft, segment_id: &SegmentId) -> Option<bool> {
    draft.tracks.iter().find_map(|track| {
        let segment = track
            .segments
            .iter()
            .find(|segment| &segment.id == segment_id)?;
        let sounds = matches!(
            track.kind,
            TrackType::Audio | TrackType::Video | TrackType::Mixed
        );
        let locked = track.attribute.contains(TrackAttribute::LOCK);
        let compound = matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Draft(_))
        );
        (sounds && !locked).then_some(compound)
    })
}

impl Shell {
    /// The selected clip's sound settings, or `None` when no clip that
    /// can hold a sound is selected.
    #[must_use]
    pub fn clip_sound(&self) -> Option<ClipSound> {
        let draft = self.draft()?;
        let segment_id = self.selected()?;
        let compound = sound_clip(draft, segment_id)?;
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == segment_id)?;
        Some(ClipSound {
            normalize: segment.normalize.clone(),
            fill: segment.fill_channel,
            voice: segment.voice.clone(),
            takes_voice: !compound,
        })
    }

    /// The selected clips that can hold a sound, the last selected first
    /// when it can. A clip on a locked lane is left out.
    fn sound_selection(&self) -> Result<Vec<SegmentId>, ShellError> {
        let draft = self.session_draft()?;
        let mut clips: Vec<SegmentId> = self
            .selection()
            .iter()
            .rev()
            .filter(|id| sound_clip(draft, id).is_some())
            .cloned()
            .collect();
        clips.dedup();
        if clips.is_empty() {
            return Err(ShellError::Unavailable(
                "pick a clip with sound on a lane that is not locked".to_owned(),
            ));
        }
        Ok(clips)
    }

    /// Whether the Normalize job is measuring now.
    #[must_use]
    pub fn normalizing(&self) -> bool {
        self.job().is_some_and(|job| job.label == NORMALIZE_JOB)
    }

    /// Bring the selected clips to `target` LUFS: each is measured alone
    /// as a job, and the gains land as one undo step. A clip too quiet or
    /// too short to measure is left as it is; when none can be measured
    /// the job says why.
    pub fn normalize_selected(&mut self, target: f64) -> Result<(), ShellError> {
        let (low, high) = Normalize::TARGET_RANGE;
        if !(low..=high).contains(&target) {
            return Err(ShellError::Unavailable(format!(
                "a loudness target is from {low} to {high} LUFS"
            )));
        }
        let clips = self.sound_selection()?;
        let draft = self.session_draft()?.clone();
        let readers = self.readers.clone();
        let root = self.path.clone();
        self.start_job(NORMALIZE_JOB, move |progress| {
            let total = clips.len();
            progress.stage("Measuring");
            let mut measured = Vec::with_capacity(total);
            let mut failed = None;
            for (done, segment_id) in clips.iter().enumerate() {
                if progress.cancelled() {
                    return Box::new(|_: &mut Shell| Ok(()));
                }
                progress.fraction(done as f32 / total.max(1) as f32);
                match clip_loudness(&draft, segment_id, &readers, root.as_deref()) {
                    Ok(loudness) => measured.push((segment_id.clone(), loudness)),
                    Err(error) => failed = Some(error),
                }
            }
            Box::new(move |shell: &mut Shell| shell.land_normalize(&measured, target, failed))
        })
    }

    /// Store the gain each measured clip takes to `target`, as one undo
    /// step. A clip that went meanwhile is left out.
    fn land_normalize(
        &mut self,
        measured: &[(SegmentId, f64)],
        target: f64,
        failed: Option<ClipLoudnessError>,
    ) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let requests: Vec<Request> = measured
            .iter()
            .filter(|(segment_id, _)| sound_clip(draft, segment_id).is_some())
            .map(|(segment_id, loudness)| Request::SetNormalize {
                segment_id: segment_id.clone(),
                normalize: Some(Normalize::new(target, normalize_gain(*loudness, target))),
            })
            .collect();
        if requests.is_empty() {
            return Err(ShellError::Unavailable(match failed {
                Some(error) => format!("Normalize loudness: {error}"),
                None => "Normalize loudness: the clips went while they were measured".to_owned(),
            }));
        }
        self.apply_requests(&requests)
    }

    /// Take the normalize gain off the selected clips, as one undo step.
    pub fn clear_normalize(&mut self) -> Result<(), ShellError> {
        let requests: Vec<Request> = self
            .sound_selection()?
            .into_iter()
            .map(|segment_id| Request::SetNormalize {
                segment_id,
                normalize: None,
            })
            .collect();
        self.apply_requests(&requests)
    }

    /// Measure clip `segment_id` now, on this thread, as Normalize does,
    /// and store nothing: its loudness in LUFS.
    pub fn clip_loudness_now(&self, segment_id: &SegmentId) -> Result<f64, ShellError> {
        let draft = self.session_draft()?;
        clip_loudness(draft, segment_id, &self.readers, self.path.as_deref())
            .map_err(|error| ShellError::Unavailable(error.to_string()))
    }

    /// Play `side` of the selected clips in both ears, or each side where
    /// it is with `None`, as one undo step.
    pub fn set_fill_channel(&mut self, side: Option<FillChannel>) -> Result<(), ShellError> {
        let requests: Vec<Request> = self
            .sound_selection()?
            .into_iter()
            .map(|segment_id| Request::SetFillChannel { segment_id, side })
            .collect();
        self.apply_requests(&requests)
    }

    /// Change the voice of the selected clips, or with `everywhere` of
    /// every clip with sound on the timeline, to `voice`, or back to the
    /// original with `None`, as one undo step. Compound clips and locked
    /// lanes are left out.
    pub fn set_voice(
        &mut self,
        voice: Option<VoiceChange>,
        everywhere: bool,
    ) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let clips: Vec<SegmentId> = if everywhere {
            draft
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .map(|segment| segment.id.clone())
                .filter(|id| sound_clip(draft, id) == Some(false))
                .collect()
        } else {
            self.sound_selection()?
                .into_iter()
                .filter(|id| sound_clip(draft, id) == Some(false))
                .collect()
        };
        if clips.is_empty() {
            return Err(ShellError::Unavailable(
                "a voice goes on a clip with its own sound, not a compound".to_owned(),
            ));
        }
        let requests: Vec<Request> = clips
            .into_iter()
            .map(|segment_id| Request::SetVoice {
                segment_id,
                voice: voice.clone(),
            })
            .collect();
        self.apply_requests(&requests)
    }
}

#[cfg(test)]
mod tests;
