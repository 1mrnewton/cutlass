//! A clip's own sound tools on a phone: Normalize loudness, Fill channel
//! and the Voice changer, the desktop's Audio panel rows.
//!
//! Which clips take each is the editor's rule ([`cutlass_editor::sound_clip`])
//! and each change is the session's own request, one undo step. Normalize
//! measures the clip first, which reads its whole sound: the host hands
//! back a [`PhoneNormalizeJob`], the job runs on any thread with progress
//! and a way to stop, and [`PhoneHost::land_normalize`] stores the gain. A
//! stopped or failed job changes nothing in the draft. The voices need no
//! model.

use std::path::PathBuf;

use cutlass_ai::Job;
use cutlass_editor::{ClipSound, NO_SOUND_CLIP, clip_sound, normalize_requests, voice_requests};
use cutlass_engine::ReaderFactory;
use cutlass_export::{ClipsLoudness, clips_loudness};
use cutlass_model::{Draft, FillChannel, Normalize, VoiceChange};
use cutlass_session::{Request, SegmentId};

use crate::{FfiError, PhoneHost};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

/// The measuring a Normalize waits for: run it off the editor's thread
/// with [`Self::run`], then land it with [`PhoneHost::land_normalize`].
pub struct PhoneNormalizeJob {
    segment_id: SegmentId,
    target: f64,
    draft: Draft,
    root: PathBuf,
    readers: ReaderFactory,
    found: Option<ClipsLoudness>,
}

impl PhoneNormalizeJob {
    /// Measure the clip alone, as the movie export's meter hears it. Slow:
    /// it reads the clip's whole sound. `job` hears the step and stops it.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with "stopped" when `job` asked.
    pub fn run(&mut self, job: &dyn Job) -> Result<(), FfiError> {
        job.stage("Measuring");
        let clips = [self.segment_id.clone()];
        let found = clips_loudness(
            &self.draft,
            &clips,
            &self.readers,
            Some(&self.root),
            &mut |done| {
                job.fraction(done);
                !job.cancelled()
            },
        );
        if job.cancelled() {
            return Err(refused("stopped"));
        }
        self.found = Some(found.ok_or_else(|| refused("stopped"))?);
        job.fraction(1.0);
        Ok(())
    }
}

impl PhoneHost {
    /// Clip `segment_id`'s sound settings; `None` for a clip that holds no
    /// sound or is on a locked lane.
    #[must_use]
    pub fn clip_sound(&self, segment_id: &SegmentId) -> Option<ClipSound> {
        clip_sound(self.draft(), segment_id)
    }

    fn sound_clip(&self, segment_id: &SegmentId) -> Result<ClipSound, FfiError> {
        self.clip_sound(segment_id)
            .ok_or_else(|| refused(NO_SOUND_CLIP))
    }

    /// The job measuring clip `segment_id` to bring it to `target` LUFS.
    /// The draft is left as it is until the job lands.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a target out of range, or a clip that
    /// holds no sound or is locked.
    pub fn normalizing(
        &self,
        segment_id: &SegmentId,
        target: f64,
    ) -> Result<PhoneNormalizeJob, FfiError> {
        let (low, high) = Normalize::TARGET_RANGE;
        if !(low..=high).contains(&target) {
            return Err(refused(format!(
                "a loudness target is from {low} to {high} LUFS"
            )));
        }
        self.sound_clip(segment_id)?;
        Ok(PhoneNormalizeJob {
            segment_id: segment_id.clone(),
            target,
            draft: self.draft().clone(),
            root: self.root().to_path_buf(),
            readers: self.preview.readers().clone(),
            found: None,
        })
    }

    /// Store the gain `job` measured, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the job did not run, the clip went while
    /// it was measured, or it is too short or quiet to measure; the draft
    /// is unchanged.
    pub fn land_normalize(&mut self, job: &PhoneNormalizeJob) -> Result<(), FfiError> {
        let Some(found) = &job.found else {
            return Err(refused("Normalize loudness: the clip was not measured"));
        };
        let requests = normalize_requests(self.draft(), &found.normalized(job.target));
        if requests.is_empty() {
            return Err(refused(match &found.failed {
                Some(error) => format!("Normalize loudness: {error}"),
                None => "Normalize loudness: the clip went while it was measured".to_owned(),
            }));
        }
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Take the normalize gain off clip `segment_id`, one undo step; none
    /// on it is no step.
    pub fn clear_normalize(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        if self.sound_clip(segment_id)?.normalize.is_none() {
            return Ok(());
        }
        self.apply(
            self.revision(),
            &[Request::SetNormalize {
                segment_id: segment_id.clone(),
                normalize: None,
            }],
        )?;
        Ok(())
    }

    /// Play `side` of clip `segment_id` in both ears, or each side where
    /// it is with `None`: one undo step, and the same side is no step.
    pub fn set_fill_channel(
        &mut self,
        segment_id: &SegmentId,
        side: Option<FillChannel>,
    ) -> Result<(), FfiError> {
        if self.sound_clip(segment_id)?.fill == side {
            return Ok(());
        }
        self.apply(
            self.revision(),
            &[Request::SetFillChannel {
                segment_id: segment_id.clone(),
                side,
            }],
        )?;
        Ok(())
    }

    /// Change clip `segment_id`'s voice to `voice`, or back to its own
    /// with `None`: one undo step, and the same voice is no step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a compound clip, whose voice is changed
    /// on the clips inside it, a clip that holds no sound, or an amount
    /// out of 0 to 1.
    pub fn set_voice(
        &mut self,
        segment_id: &SegmentId,
        voice: Option<VoiceChange>,
    ) -> Result<(), FfiError> {
        let requests = voice_requests(
            self.draft(),
            std::slice::from_ref(segment_id),
            voice.as_ref(),
        )
        .map_err(refused)?;
        if self.sound_clip(segment_id)?.voice == voice {
            return Ok(());
        }
        self.apply(self.revision(), &requests)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::tests::{Roots, Temp, fixture, still, tone};

    /// Hears a job, and stops it when told to.
    #[derive(Default)]
    struct Watch {
        stop: bool,
        heard: Cell<usize>,
    }

    impl Job for Watch {
        fn stage(&self, _: &str) {}

        fn fraction(&self, _: f32) {
            self.heard.set(self.heard.get() + 1);
        }

        fn cancelled(&self) -> bool {
            self.stop
        }
    }

    fn sound_project(temp: &Temp) -> (PhoneHost, SegmentId) {
        let roots = Roots::new(temp);
        let mut host = roots.create();
        let file = temp.path.join("tone.wav");
        tone(&file, 3);
        let material = host.import(&file).unwrap();
        let clip = host.append(&material).unwrap();
        (host, clip)
    }

    #[test]
    fn normalize_measures_as_a_job_and_lands_the_gain_in_one_undo_step() {
        let temp = Temp::new();
        let (mut host, clip) = sound_project(&temp);
        assert_eq!(host.clip_sound(&clip).unwrap().normalize, None);
        let revision = host.revision();
        let mut job = host.normalizing(&clip, -23.0).unwrap();
        // Landed before it ran, a job changes nothing.
        assert!(host.land_normalize(&job).is_err());
        let watch = Watch::default();
        job.run(&watch).unwrap();
        assert!(watch.heard.get() >= 2);
        assert_eq!(host.revision(), revision, "measuring leaves the draft");
        host.land_normalize(&job).unwrap();
        let stored = host.clip_sound(&clip).unwrap().normalize.unwrap();
        assert_eq!(stored.target, -23.0);
        // The tone is loud; it is turned down to the target.
        assert!(stored.gain_db < -5.0, "{}", stored.gain_db);
        let own = host
            .measure_mix(crate::PhoneMastering {
                ceiling: None,
                loudness: None,
            })
            .unwrap()
            .levels
            .integrated
            .unwrap();
        assert!((own + 23.0).abs() < 0.5, "{own}");
        host.clear_normalize(&clip).unwrap();
        assert_eq!(host.clip_sound(&clip).unwrap().normalize, None);
        let cleared = host.revision();
        host.clear_normalize(&clip).unwrap();
        assert_eq!(host.revision(), cleared, "none to clear is no step");
        host.undo().unwrap();
        assert_eq!(host.clip_sound(&clip).unwrap().normalize, Some(stored));
        host.undo().unwrap();
        assert_eq!(host.clip_sound(&clip).unwrap().normalize, None);
    }

    #[test]
    fn a_stopped_measuring_and_a_clip_that_went_change_nothing() {
        let temp = Temp::new();
        let (mut host, clip) = sound_project(&temp);
        let revision = host.revision();
        let mut stopped = host.normalizing(&clip, -14.0).unwrap();
        let stop = Watch {
            stop: true,
            ..Watch::default()
        };
        assert_eq!(
            stopped.run(&stop).unwrap_err().to_string(),
            refused("stopped").to_string()
        );
        assert!(host.land_normalize(&stopped).is_err());
        assert_eq!(host.revision(), revision);

        let mut job = host.normalizing(&clip, -14.0).unwrap();
        job.run(&Watch::default()).unwrap();
        host.remove(&clip).unwrap();
        let gone = host.revision();
        let error = host.land_normalize(&job).unwrap_err().to_string();
        assert!(error.contains("went while it was measured"), "{error}");
        assert_eq!(host.revision(), gone);
    }

    #[test]
    fn a_target_out_of_range_and_a_clip_with_no_sound_are_refused() {
        let temp = Temp::new();
        let (mut host, clip) = sound_project(&temp);
        for target in [-41.0, -4.0, f64::NAN] {
            assert!(host.normalizing(&clip, target).is_err(), "{target}");
        }
        let gone = SegmentId::new("gone");
        assert_eq!(host.clip_sound(&gone), None);
        assert!(host.normalizing(&gone, -14.0).is_err());
        assert!(host.clear_normalize(&gone).is_err());
        assert!(
            host.set_fill_channel(&gone, Some(FillChannel::Left))
                .is_err()
        );
        assert!(host.set_voice(&gone, None).is_err());
    }

    #[test]
    fn fill_channel_and_a_voice_are_one_step_each_and_the_same_again_is_none() {
        let temp = Temp::new();
        let (mut host, clip) = sound_project(&temp);
        host.set_fill_channel(&clip, Some(FillChannel::Right))
            .unwrap();
        let voice = VoiceChange::new("robot", 0.6);
        host.set_voice(&clip, Some(voice.clone())).unwrap();
        let sound = host.clip_sound(&clip).unwrap();
        assert_eq!(sound.fill, Some(FillChannel::Right));
        assert_eq!(sound.voice, Some(voice.clone()));
        assert!(sound.takes_voice);
        let revision = host.revision();
        host.set_fill_channel(&clip, Some(FillChannel::Right))
            .unwrap();
        host.set_voice(&clip, Some(voice.clone())).unwrap();
        assert_eq!(host.revision(), revision);
        // An amount out of range is refused, and the voice stays.
        assert!(
            host.set_voice(&clip, Some(VoiceChange::new("robot", 1.5)))
                .is_err()
        );
        assert_eq!(host.clip_sound(&clip).unwrap().voice, Some(voice));
        host.set_voice(&clip, None).unwrap();
        host.set_fill_channel(&clip, None).unwrap();
        let sound = host.clip_sound(&clip).unwrap();
        assert_eq!((sound.fill, sound.voice), (None, None));
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(
            host.clip_sound(&clip).unwrap().fill,
            Some(FillChannel::Right)
        );
    }

    #[test]
    fn a_photo_holds_the_settings_a_picture_row_takes() {
        // A picture row holds a sound, so a photo on it reads as the
        // desktop reads it; measuring it finds no loudness and says so.
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        assert!(host.clip_sound(&clip).is_some());
        let mut job = host.normalizing(&clip, -14.0).unwrap();
        job.run(&Watch::default()).unwrap();
        let revision = host.revision();
        let error = host.land_normalize(&job).unwrap_err().to_string();
        assert!(error.starts_with("Normalize loudness: "), "{error}");
        assert_eq!(host.revision(), revision);
    }
}
