//! The Audio panel's own sound rows for the selected clips: Normalize
//! loudness, Fill channel and the Voice changer.
//!
//! Normalize measures each clip alone as a job, with the meter the movie
//! export masters with, and stores the gain that brings it to the target
//! on the clip, every clip as one undo step. Fill channel and the voice
//! are stored at once. Each goes through the session's own request, so
//! the assistant and the phones change the same thing.

use cutlass_editor::{NO_SOUND_CLIP, clip_sound, normalize_requests, sound_clip, voice_clips};
use cutlass_export::{ClipsLoudness, clip_loudness, clips_loudness};
use cutlass_model::{FillChannel, Normalize, SegmentId, VoiceChange};
use cutlass_session::Request;

use super::{Shell, ShellError};

pub use cutlass_editor::ClipSound;

/// The Normalize job's label.
pub(crate) const NORMALIZE_JOB: &str = "Normalize loudness";

impl Shell {
    /// The selected clip's sound settings, or `None` when no clip that
    /// can hold a sound is selected.
    #[must_use]
    pub fn clip_sound(&self) -> Option<ClipSound> {
        clip_sound(self.draft()?, self.selected()?)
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
            return Err(ShellError::Unavailable(NO_SOUND_CLIP.to_owned()));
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
            progress.stage("Measuring");
            let found = clips_loudness(&draft, &clips, &readers, root.as_deref(), &mut |done| {
                progress.fraction(done);
                !progress.cancelled()
            });
            match found {
                Some(found) => {
                    Box::new(move |shell: &mut Shell| shell.land_normalize(found, target))
                }
                None => Box::new(|_: &mut Shell| Ok(())),
            }
        })
    }

    /// Store the gain each measured clip takes to `target`, as one undo
    /// step. A clip that went meanwhile is left out.
    fn land_normalize(&mut self, found: ClipsLoudness, target: f64) -> Result<(), ShellError> {
        let requests = normalize_requests(self.session_draft()?, &found.normalized(target));
        if requests.is_empty() {
            return Err(ShellError::Unavailable(match found.failed {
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
        let clips = if everywhere {
            voice_clips(draft)
        } else {
            self.sound_selection()?
        };
        let requests = cutlass_editor::voice_requests(draft, &clips, voice.as_ref())
            .map_err(|why| ShellError::Unavailable(why.to_owned()))?;
        self.apply_requests(&requests)
    }
}

#[cfg(test)]
mod tests;
