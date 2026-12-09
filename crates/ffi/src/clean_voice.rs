//! The voice tools on a phone: Reduce noise, Enhance voice and Isolate
//! voice, with DeepFilterNet3 on the phone as on the desktop.
//!
//! Each is split as the other AI tools are, so the editor is never held
//! while the model runs: the host reads what the clip needs on the
//! editor's thread and, when the project lacks the sound, hands back a
//! [`PhoneVoiceJob`]; the job runs on any thread with progress and a way
//! to stop; [`PhoneHost::land_voice`] then stores the setting, or puts the
//! isolated voice on a clip of its own, one undo step. A stopped or failed
//! job changes nothing in the draft. What a job makes and how is
//! `cutlass_ai`'s, and where the new clips go is `cutlass_editor`'s, the
//! same as the desktop's, with its limits: a clip of up to an hour, and
//! for Isolate voice one that plays at one speed.
//!
//! A cleaned sound goes missing without its setting changing: the clip is
//! trimmed longer, or the setting was made on another device. The app
//! sweeps for those as the desktop does, with [`PhoneHost::sweeping_voices`]
//! after an edit, and an export refuses to go out while one is missing, so
//! the app sweeps once more before it, this time for the sounds an earlier
//! sweep failed at or was stopped on too.
//!
//! The model is not in the app. It downloads into the Cutlass folder's
//! `Models` the first time a tool needs it, after the app asks, and runs
//! on the CPU.

use std::path::{Path, PathBuf};

use cutlass_ai::clean_voice::{
    Isolated, due_sounds, failure_key, fits, isolate, make_sounds, missing_sounds,
};
use cutlass_ai::{AiModel, Job, JobError};
use cutlass_editor::{FreshIds, IsolatedSounds, isolable, isolate_requests};
use cutlass_engine::ReaderFactory;
use cutlass_eval::{VoiceAsk, VoiceClean, isolate_ask, voice_ask};
use cutlass_model::CleanVoice;
use cutlass_session::{Request, SegmentId};

use crate::{FfiError, PhoneHost, clip};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

/// A clip's voice tools on a phone.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneCleanVoice {
    /// Reduce noise is on.
    pub reduce_noise: bool,
    /// Enhance voice's intensity, 0 to 100; `None` when it is off.
    pub enhance: Option<f64>,
    /// A tool is on and the clip plays its cleaned sound. False with a
    /// tool on, the clip plays its file until the sound is made again:
    /// the clip was trimmed, or the setting came from another device.
    pub made: bool,
    /// Why the clip's voice cannot go on a clip of its own; empty when it
    /// can.
    pub isolate_refusal: String,
}

/// What a job makes.
enum Work {
    /// The cleaned sound a setting asks for.
    Clean(VoiceAsk),
    /// The voice, and with `keep_rest` everything else, as sounds of
    /// their own.
    Isolate {
        ask: VoiceAsk,
        keep_rest: bool,
        made: Option<Isolated>,
    },
}

/// A slow voice job a clip's change waits for: run it off the editor's
/// thread with [`Self::run`], then land it with [`PhoneHost::land_voice`].
pub struct PhoneVoiceJob {
    segment_id: SegmentId,
    work: Work,
    /// The setting stored once the sound is made.
    land: Vec<Request>,
    root: PathBuf,
    readers: ReaderFactory,
}

impl PhoneVoiceJob {
    /// The model the job loads, for the app to download first.
    #[must_use]
    pub const fn model(&self) -> AiModel {
        AiModel::Voice
    }

    /// Run the job with the model in the `Models` folder `models`. Slow:
    /// run it off the editor's thread. `job` hears the stages and the
    /// share done, and stops it.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why, or "stopped" when `job` asked.
    pub fn run(&mut self, models: &Path, job: &dyn Job) -> Result<(), FfiError> {
        let dirs = |model: AiModel| model.dir(models);
        let ran = match &mut self.work {
            Work::Clean(ask) => make_sounds(
                &self.readers,
                &dirs,
                std::slice::from_ref(ask),
                &self.root,
                job,
            ),
            Work::Isolate {
                ask,
                keep_rest,
                made,
            } => isolate(&self.readers, &dirs, ask, *keep_rest, &self.root, job).map(|isolated| {
                *made = Some(isolated);
            }),
        };
        ran.map_err(|error| match error {
            JobError::Stopped => refused("stopped"),
            JobError::Failed(reason) => refused(reason),
        })
    }
}

/// Said by an export while a clip's cleaned sound is missing.
pub const UNCLEANED: &str = "a clip's sound is still to be cleaned";

/// The cleaned sounds the clips ask for that the project lacks, made on
/// one job: run it off the editor's thread with [`Self::run`]. Nothing
/// lands after it; the clips play each sound once it is in the project.
pub struct PhoneSweepJob {
    asks: Vec<VoiceAsk>,
    root: PathBuf,
    readers: ReaderFactory,
}

impl PhoneSweepJob {
    /// How many sounds the job makes.
    #[must_use]
    pub fn sounds(&self) -> usize {
        self.asks.len()
    }

    /// Make the sounds with the model in the `Models` folder `models`.
    /// Slow: run it off the editor's thread. `job` hears the stages and
    /// the share done, and stops it. The sounds made before a stop or a
    /// failure are kept.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why, or "stopped" when `job` asked;
    /// tell [`PhoneHost::hold_voices`], so the next sweep leaves them.
    pub fn run(&self, models: &Path, job: &dyn Job) -> Result<(), FfiError> {
        let dirs = |model: AiModel| model.dir(models);
        make_sounds(&self.readers, &dirs, &self.asks, &self.root, job).map_err(
            |error| match error {
                JobError::Stopped => refused("stopped"),
                JobError::Failed(reason) => {
                    refused(format!("the clip's sound could not be cleaned: {reason}"))
                }
            },
        )
    }
}

impl PhoneHost {
    /// The job making every cleaned sound the clips ask for that the
    /// project lacks; `None` when it lacks none. A sweep after an edit
    /// leaves the sounds an earlier one failed at or was stopped on;
    /// `for_export` asks for those again, and first closes any compound
    /// open for editing, as the export does. A clip of more than an hour
    /// is left to play its file, as on the desktop.
    ///
    /// # Errors
    ///
    /// A compound that cannot be closed, `for_export`.
    pub fn sweeping_voices(&mut self, for_export: bool) -> Result<Option<PhoneSweepJob>, FfiError> {
        if for_export {
            self.close_all_compounds()?;
        }
        let none = std::collections::HashSet::new();
        let held = if for_export { &none } else { &self.voices_held };
        let asks: Vec<VoiceAsk> = due_sounds(self.draft(), self.root(), held)
            .into_iter()
            .filter(|ask| fits(ask).is_ok())
            .collect();
        if asks.is_empty() {
            return Ok(None);
        }
        Ok(Some(PhoneSweepJob {
            asks,
            root: self.root().to_path_buf(),
            readers: self.preview.readers().clone(),
        }))
    }

    /// Remember that `job` failed or was stopped: the sweeps after an edit
    /// leave what it did not make, so one bad file is not tried after
    /// every edit. An export, and the clip's own Clean again, still try.
    pub fn hold_voices(&mut self, job: &PhoneSweepJob) {
        let root = self.root().to_path_buf();
        self.voices_held.extend(
            job.asks
                .iter()
                .filter(|ask| !ask.made(&root))
                .map(failure_key),
        );
    }

    /// Refuse an export while a clip with Reduce noise or Enhance voice on
    /// would play its file uncleaned.
    pub(crate) fn refuse_uncleaned(&self) -> Result<(), FfiError> {
        let missing = missing_sounds(self.draft(), self.root())
            .iter()
            .any(|ask| fits(ask).is_ok());
        if missing {
            return Err(refused(UNCLEANED));
        }
        Ok(())
    }

    /// Clip `segment_id`'s voice tools; `None` for a clip with no sound of
    /// its own to clean: a photo, text, a compound, or a video whose sound
    /// is a clip of its own.
    #[must_use]
    pub fn clean_voice_of(&self, segment_id: &SegmentId) -> Option<PhoneCleanVoice> {
        let draft = self.draft();
        let root = self.root();
        let (segment, _) = clip::locate(draft, segment_id)?;
        isolate_ask(draft, Some(root), segment_id, VoiceClean::Voice).ok()?;
        let voice = segment.clean_voice.as_ref();
        Some(PhoneCleanVoice {
            reduce_noise: voice.is_some_and(|voice| voice.reduce_noise),
            enhance: voice.and_then(CleanVoice::intensity),
            made: voice_ask(draft, Some(root), segment_id).is_ok_and(|ask| ask.made(root)),
            isolate_refusal: isolable(draft, segment_id)
                .err()
                .map(|why| why.to_string())
                .unwrap_or_default(),
        })
    }

    /// Turn Reduce noise on or off for clip `segment_id`, and Enhance
    /// voice on at `enhance` (0 to 100) or off with `None`. When the
    /// project lacks the cleaned sound the clip then plays, the draft is
    /// left as it is and the job making it is returned; else the setting
    /// is stored now, one undo step, and the same setting with its sound
    /// made is no step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is locked, has no sound of
    /// its own or no file, plays more than an hour of it, or an intensity
    /// out of range.
    pub fn cleaning_voice(
        &mut self,
        segment_id: &SegmentId,
        reduce_noise: bool,
        enhance: Option<f64>,
    ) -> Result<Option<PhoneVoiceJob>, FfiError> {
        let (segment, _) = clip::unlocked(self.draft(), segment_id)?;
        if enhance.is_some_and(|value| !(0.0..=CleanVoice::MAX_INTENSITY).contains(&value)) {
            return Err(cutlass_session::EditError::CleanVoiceIntensity.into());
        }
        let now = segment.clean_voice.clone().unwrap_or_default();
        let same = now.reduce_noise == reduce_noise && now.enhance == enhance;
        let request = Request::SetCleanVoice {
            segment_id: segment_id.clone(),
            reduce_noise,
            enhance,
        };
        let wanted = VoiceClean::of(&CleanVoice {
            reduce_noise,
            enhance,
            ..CleanVoice::default()
        });
        let Some(clean) = wanted else {
            // Both off: the clip plays its file again.
            if !same {
                self.apply(self.revision(), &[request])?;
            }
            return Ok(None);
        };
        let root = self.root().to_path_buf();
        let ask = isolate_ask(self.draft(), Some(&root), segment_id, clean)
            .map_err(|error| refused(error.to_string()))?;
        if ask.made(&root) {
            if !same {
                self.apply(self.revision(), &[request])?;
            }
            return Ok(None);
        }
        fits(&ask).map_err(refused)?;
        Ok(Some(PhoneVoiceJob {
            segment_id: segment_id.clone(),
            work: Work::Clean(ask),
            land: if same { Vec::new() } else { vec![request] },
            root,
            readers: self.preview.readers().clone(),
        }))
    }

    /// The job pulling clip `segment_id`'s voice out, with `keep_rest`
    /// everything else too. Landed, each goes on a clip of its own under
    /// the clip, and the clip goes silent.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is locked, has no sound of
    /// its own or no file, plays on a speed curve, or plays more than an
    /// hour of its file.
    pub fn isolating_voice(
        &self,
        segment_id: &SegmentId,
        keep_rest: bool,
    ) -> Result<PhoneVoiceJob, FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        let root = self.root().to_path_buf();
        let ask = isolate_ask(self.draft(), Some(&root), segment_id, VoiceClean::Voice)
            .map_err(|error| refused(error.to_string()))?;
        isolable(self.draft(), segment_id).map_err(|why| refused(why.to_string()))?;
        fits(&ask).map_err(refused)?;
        Ok(PhoneVoiceJob {
            segment_id: segment_id.clone(),
            work: Work::Isolate {
                ask,
                keep_rest,
                made: None,
            },
            land: Vec::new(),
            root,
            readers: self.preview.readers().clone(),
        })
    }

    /// Store what `job` was run for, one undo step: the setting whose
    /// sound it made, or the isolated voice, and the rest when kept, on
    /// clips of their own under the clip, which goes silent.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the job did not run, or the clip went or
    /// changed while it ran; the draft is unchanged.
    pub fn land_voice(&mut self, job: &PhoneVoiceJob) -> Result<(), FfiError> {
        let draft = self.draft();
        let now = |clean: VoiceClean| isolate_ask(draft, Some(&job.root), &job.segment_id, clean);
        match &job.work {
            Work::Clean(ask) => {
                if now(ask.clean).ok().as_ref() != Some(ask) {
                    return Err(refused("the clip changed while its sound was cleaned"));
                }
                if !job.land.is_empty() {
                    self.apply(self.revision(), &job.land)?;
                }
            }
            Work::Isolate { ask, made, .. } => {
                let Some(isolated) = made else {
                    return Err(refused("the voice was not isolated"));
                };
                if now(VoiceClean::Voice).ok().as_ref() != Some(ask) {
                    return Err(refused("the clip changed while its voice was isolated"));
                }
                let sounds = IsolatedSounds::for_clip(
                    draft,
                    &job.root,
                    &job.segment_id,
                    &ask.source,
                    &isolated.voice,
                    isolated.rest.as_deref(),
                    ask.range.duration,
                );
                let mut ids = FreshIds::new(draft, 0);
                let requests = isolate_requests(draft, &job.segment_id, &sounds, &mut |prefix| {
                    ids.make(prefix)
                })
                .map_err(|why| refused(why.to_string()))?;
                self.apply(self.revision(), &requests)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
