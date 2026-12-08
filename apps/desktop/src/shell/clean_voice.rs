//! Reduce noise, Enhance voice and Isolate voice on the selected clip's
//! sound, with DeepFilterNet3 on this machine.
//!
//! Reduce noise and Enhance voice store the setting on the clip in one
//! undo step and make the clip's cleaned sound as a job when the project
//! lacks it. The sound goes into the project's `Resources/audio_voice`,
//! and the preview and export play the clip from it as soon as the job
//! lands; turning both off plays the file again. Isolate voice makes the
//! voice, and with Keep remaining audio the rest, into
//! `Resources/audio_separated` as a job, then puts each on a clip of its
//! own under the clip, which goes silent, in one undo step.
//!
//! A setting made some other way, by the assistant, over `cutlass mcp` or
//! on another machine, has its sound made by [`Shell::sweep_voices`] once
//! no job runs. The model is downloaded once, when the user agrees.

use std::path::{Path, PathBuf};

use cutlass_ai::clean_voice::{Isolated, isolate, make_sounds, missing_sound, missing_sounds};
use cutlass_ai::{AiModel, Device};
use cutlass_editor::{IsolatedSounds, isolable, isolate_requests};
use cutlass_eval::{VoiceAsk, VoiceClean, isolate_ask};
use cutlass_model::{CleanVoice, MaterialRef, SegmentId};
use cutlass_session::Request;

use super::enhance::ai_model_dir;
use super::speech_model::fetch_model;
use super::{Landing, Shell, ShellError, placed};

/// The jobs' labels, which the inspector looks for to show their progress.
pub(crate) const VOICE_JOB: &str = "Clean voice";
pub(crate) const ISOLATE_JOB: &str = "Isolate voice";
pub(crate) const VOICE_MODEL_JOB: &str = "Voice model";

/// Whether the voice model is on this machine.
#[must_use]
pub(crate) fn voice_model_here() -> bool {
    AiModel::Voice.ready(&voice_models_root())
}

/// The folder [`AiModel::ready`] and [`AiModel::dir`] read the voice
/// model's folder in: `Models`, or a debug build's checkout copy.
fn voice_models_root() -> PathBuf {
    ai_model_dir(AiModel::Voice)
        .parent()
        .map_or_else(|| Shell::home().models(), Path::to_path_buf)
}

/// The key a sound whose job failed is remembered by, so a sweep does not
/// start it again.
fn failure_key(ask: &VoiceAsk) -> String {
    format!("voice {:?} {:?}", ask.key(), ask.range)
}

/// `path` as a material stores it: inside the project `root`, from the
/// project's folder, so the project moves with its sounds.
fn stored_path(root: &Path, path: &Path) -> String {
    let inside = root
        .canonicalize()
        .ok()
        .zip(path.canonicalize().ok())
        .and_then(|(root, path)| {
            path.strip_prefix(&root).ok().map(|inside| {
                inside
                    .components()
                    .map(|part| part.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/")
            })
        });
    inside.unwrap_or_else(|| path.to_string_lossy().into_owned())
}

impl Shell {
    /// The selected clip, when it has a sound of its own to clean: a sound
    /// clip, or a video clip whose sound is still on it.
    fn voice_segment(&self) -> Result<SegmentId, ShellError> {
        let segment_id = self
            .selected()
            .cloned()
            .ok_or_else(|| ShellError::Unavailable("nothing is selected".to_owned()))?;
        let draft = self.session_draft()?;
        let (segment, _) = placed(draft, &segment_id)
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        let sound = match draft.materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Audio(_)) => true,
            Some(MaterialRef::Video(video)) => !video.is_still() && !video.has_sound_separated,
            _ => false,
        };
        if !sound {
            return Err(ShellError::Unavailable(
                "the clip has no sound of its own".to_owned(),
            ));
        }
        Ok(segment_id)
    }

    /// The selected clip's voice settings, when it has any.
    fn selected_voice(&self) -> Option<&CleanVoice> {
        let draft = self.draft()?;
        let segment_id = self.selected()?;
        placed(draft, segment_id).and_then(|(segment, _)| segment.clean_voice.as_ref())
    }

    /// Whether Reduce noise is on for the selected clip.
    #[must_use]
    pub fn reduce_noise_on(&self) -> bool {
        self.selected_voice()
            .is_some_and(|voice| voice.reduce_noise)
    }

    /// Enhance voice's intensity on the selected clip, 0 to 100, or `None`
    /// when it is off.
    #[must_use]
    pub fn enhance_voice(&self) -> Option<f64> {
        self.selected_voice().and_then(CleanVoice::intensity)
    }

    /// Turn Reduce noise on or off for the selected clip, in one undo step,
    /// and make its cleaned sound as a job when the project lacks it.
    pub fn set_reduce_noise(&mut self, on: bool) -> Result<(), ShellError> {
        let enhance = self.enhance_voice();
        self.set_voice_cleaning(on, enhance)
    }

    /// Enhance voice at `intensity` (0 to 100), or off with `None`, for the
    /// selected clip, as [`Self::set_reduce_noise`] does.
    pub fn set_enhance_voice(&mut self, intensity: Option<f64>) -> Result<(), ShellError> {
        let noise = self.reduce_noise_on();
        self.set_voice_cleaning(noise, intensity)
    }

    fn set_voice_cleaning(
        &mut self,
        reduce_noise: bool,
        enhance: Option<f64>,
    ) -> Result<(), ShellError> {
        self.set_voice_in(reduce_noise, enhance, voice_models_root())
    }

    /// [`Self::set_voice`] with the model under `models`.
    fn set_voice_in(
        &mut self,
        reduce_noise: bool,
        enhance: Option<f64>,
        models: PathBuf,
    ) -> Result<(), ShellError> {
        let segment_id = self.voice_segment()?;
        self.refuse_locked(&segment_id)?;
        let turning_on = (reduce_noise && !self.reduce_noise_on())
            || enhance.is_some_and(|value| Some(value) != self.enhance_voice());
        if turning_on && !AiModel::Voice.ready(&models) {
            return Err(ShellError::Unavailable(format!(
                "the {} model is not on this machine",
                AiModel::Voice.tools()
            )));
        }
        self.apply(Request::SetCleanVoice {
            segment_id: segment_id.clone(),
            reduce_noise,
            enhance,
        })?;
        if let Err(error) = self.make_voice(&segment_id, models) {
            // The setting stays; the clip plays its file until the sweep
            // makes the sound.
            cutlass_logger::warn!("{VOICE_JOB}: {error}");
        }
        Ok(())
    }

    /// Start the job making clip `segment_id`'s cleaned sound, unless the
    /// project has it, or a job runs, when the sweep makes it later.
    fn make_voice(&mut self, segment_id: &SegmentId, models: PathBuf) -> Result<(), ShellError> {
        let root = self.path.clone().ok_or(ShellError::NoProject)?;
        let draft = self.session_draft()?;
        if draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == segment_id)
            .is_none_or(|segment| !segment.clean_voice.as_ref().is_some_and(CleanVoice::any))
        {
            return Ok(());
        }
        let Some(ask) = missing_sound(draft, &root, segment_id).map_err(ShellError::Unavailable)?
        else {
            return Ok(());
        };
        if self.job.is_some() {
            return Ok(());
        }
        self.start_voices(root, vec![ask], models)
    }

    /// Make each of `asks`' sounds on one job, with the model under
    /// `models`.
    fn start_voices(
        &mut self,
        root: PathBuf,
        asks: Vec<VoiceAsk>,
        models: PathBuf,
    ) -> Result<(), ShellError> {
        let readers = self.readers.clone();
        let tried: Vec<String> = asks.iter().map(failure_key).collect();
        self.start_job(VOICE_JOB, move |progress| {
            let dirs = |model: AiModel| model.dir(&models);
            let made = make_sounds(&readers, &dirs, &asks, &root, progress);
            let landing: Landing = Box::new(move |shell: &mut Shell| match made {
                Ok(()) | Err(cutlass_ai::JobError::Stopped) => Ok(()),
                Err(cutlass_ai::JobError::Failed(reason)) => {
                    shell.matte_failed.extend(tried);
                    Err(ShellError::Unavailable(format!(
                        "the clip's sound could not be cleaned: {reason}"
                    )))
                }
            });
            landing
        })
    }

    /// Start, on one job, every cleaned sound the clips ask for that the
    /// project lacks, as [`Self::sweep_mattes`] does for mattes, which it
    /// is called from. A sound whose job failed is not tried again.
    pub(super) fn sweep_voices(&mut self, root: &Path) {
        if !voice_model_here() {
            return;
        }
        let Some(draft) = self.draft() else {
            return;
        };
        let asks: Vec<VoiceAsk> = missing_sounds(draft, root)
            .into_iter()
            .filter(|ask| !self.matte_failed.contains(&failure_key(ask)))
            .collect();
        if asks.is_empty() {
            return;
        }
        let tried: Vec<String> = asks.iter().map(failure_key).collect();
        if let Err(error) = self.start_voices(root.to_path_buf(), asks, voice_models_root()) {
            self.matte_failed.extend(tried);
            cutlass_logger::warn!("{VOICE_JOB}: {error}");
        }
    }

    /// How far the cleaning job is, 0 to 1, while one runs.
    #[must_use]
    pub fn voice_progress(&self) -> Option<f32> {
        self.voice_job_fraction(VOICE_JOB)
    }

    /// Whether the selected clip plays its cleaned sound: a tool is on and
    /// the sound is in the project.
    #[must_use]
    pub fn voice_made(&self) -> bool {
        let (Some(root), Some(draft), Some(segment_id)) =
            (self.path.as_deref(), self.draft(), self.selected())
        else {
            return false;
        };
        cutlass_eval::voice_ask(draft, Some(root), segment_id).is_ok_and(|ask| ask.made(root))
    }

    /// Whether the selected clip's voice can be isolated.
    #[must_use]
    pub fn isolate_enabled(&self) -> bool {
        self.voice_segment().is_ok_and(|segment_id| {
            self.draft()
                .is_some_and(|draft| isolable(draft, &segment_id).is_ok())
        })
    }

    /// Pull the selected clip's voice out onto a clip of its own, with
    /// `keep_rest` the rest onto another, as a job. When it lands the new
    /// clips go under the clip and the clip goes silent, in one undo step.
    pub fn isolate_voice(&mut self, keep_rest: bool) -> Result<(), ShellError> {
        self.isolate_voice_with(keep_rest, voice_models_root())
    }

    fn isolate_voice_with(&mut self, keep_rest: bool, models: PathBuf) -> Result<(), ShellError> {
        let segment_id = self.voice_segment()?;
        self.refuse_locked(&segment_id)?;
        let root = self
            .path
            .clone()
            .ok_or_else(|| ShellError::Unavailable("save the project first".to_owned()))?;
        let draft = self.session_draft()?;
        isolable(draft, &segment_id).map_err(|why| ShellError::Unavailable(why.to_string()))?;
        let ask = isolate_ask(draft, Some(&root), &segment_id, VoiceClean::Voice)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        if !AiModel::Voice.ready(&models) {
            return Err(ShellError::Unavailable(format!(
                "the {} model is not on this machine",
                AiModel::Voice.tools()
            )));
        }
        let readers = self.readers.clone();
        self.start_job(ISOLATE_JOB, move |progress| {
            let dirs = |model: AiModel| model.dir(&models);
            let made = isolate(&readers, &dirs, &ask, keep_rest, &root, progress);
            let landing: Landing = Box::new(move |shell: &mut Shell| match made {
                Ok(isolated) => shell.land_isolated(&segment_id, &ask, &root, &isolated),
                Err(cutlass_ai::JobError::Stopped) => Ok(()),
                Err(cutlass_ai::JobError::Failed(reason)) => Err(ShellError::Unavailable(format!(
                    "the voice could not be isolated: {reason}"
                ))),
            });
            landing
        })
    }

    /// Put what Isolate voice made on clips under `segment_id`, unless the
    /// clip changed while the job ran.
    fn land_isolated(
        &mut self,
        segment_id: &SegmentId,
        ask: &VoiceAsk,
        root: &Path,
        isolated: &Isolated,
    ) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let now = isolate_ask(draft, Some(root), segment_id, VoiceClean::Voice).ok();
        if now.as_ref() != Some(ask) {
            return Err(ShellError::Unavailable(
                "the clip changed while its voice was isolated".to_owned(),
            ));
        }
        // A clip named by its file is named by it without its extension.
        let name = placed(draft, segment_id)
            .map(|(segment, _)| {
                let name = super::clip_name(draft, segment);
                let file = Path::new(&ask.source).file_name();
                match Path::new(&name).file_stem() {
                    Some(stem) if file == Some(std::ffi::OsStr::new(&name)) => {
                        stem.to_string_lossy().into_owned()
                    }
                    _ => name,
                }
            })
            .unwrap_or_default();
        let sounds = IsolatedSounds {
            name,
            voice: stored_path(root, &isolated.voice),
            rest: isolated.rest.as_deref().map(|rest| stored_path(root, rest)),
            duration: ask.range.duration,
        };
        let draft = self.session_draft()?.clone();
        let requests = isolate_requests(&draft, segment_id, &sounds, &mut |prefix| {
            self.fresh(prefix)
        })
        .map_err(|why| ShellError::Unavailable(why.to_string()))?;
        self.apply_requests(&requests)
    }

    /// How far the Isolate voice job is, 0 to 1, while one runs.
    #[must_use]
    pub fn isolate_progress(&self) -> Option<f32> {
        self.voice_job_fraction(ISOLATE_JOB)
    }

    /// What to ask before the voice model downloads.
    #[must_use]
    pub fn clean_voice_model_question(&self) -> String {
        AiModel::Voice.question(Device::Desktop)
    }

    /// Whether the voice model is on this machine.
    #[must_use]
    pub fn voice_model_ready(&self) -> bool {
        voice_model_here()
    }

    /// How far the voice model's download is, 0 to 1, while one runs.
    #[must_use]
    pub fn voice_model_progress(&self) -> Option<f32> {
        self.voice_job_fraction(VOICE_MODEL_JOB)
    }

    /// Download the voice model into `Models` as a job. Ask the user first
    /// ([`Self::clean_voice_model_question`]).
    pub fn download_clean_voice_model(&mut self) -> Result<(), ShellError> {
        if voice_model_here() {
            return Ok(());
        }
        let models = Shell::home().models();
        self.start_job(VOICE_MODEL_JOB, move |progress| {
            progress.stage("Downloading the model");
            let download = AiModel::Voice.download();
            let result = fetch_model(&download, &models, progress).and_then(|archive| {
                progress.stage("Preparing the model");
                cutlass_ai::models::prepare_voice(&archive, &AiModel::Voice.dir(&models))
            });
            Box::new(move |shell: &mut Shell| match result {
                Ok(()) => {
                    shell.set_notice("The voice model is ready");
                    // A clip that waited for it gets its sound.
                    shell.matte_swept = None;
                    Ok(())
                }
                Err(message) => Err(ShellError::Unavailable(format!(
                    "the voice model did not download: {message}"
                ))),
            })
        })
    }

    /// The running job's fraction, 0 to 1, when its label is `label`.
    fn voice_job_fraction(&self, label: &str) -> Option<f32> {
        self.job()
            .filter(|job| job.label == label)
            .map(|job| job.fraction.unwrap_or(0.0))
    }
}

#[cfg(test)]
mod tests;
