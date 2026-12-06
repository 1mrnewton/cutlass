//! The AI tools on a phone: Enhance quality, Reduce image noise, Remove
//! flicker, Optical flow, Relight, Auto reframe and Auto beats.
//!
//! Each is split as Stabilize is, so the editor is never held while a model
//! runs: the host reads what the clip needs on the editor's thread and, when
//! the project lacks it, hands back a [`PhoneAiJob`]; the job runs on any
//! thread with progress and a way to stop; [`PhoneHost::land_ai`] then
//! stores the setting, one undo step. A stopped or failed job changes
//! nothing in the draft. What a job makes and how is `cutlass_ai`'s, the
//! same as the desktop's.
//!
//! The models download into the Cutlass folder's `Models` as the desktop
//! keeps them. They run on the GPU once it has passed the vision check on
//! this phone ([`cutlass_ai::phone_compute`]), and on the CPU elsewhere.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use cutlass_ai::copies::{ClipLevels, clip_levels, is_movie, missing_copies};
use cutlass_ai::depth::{has_depth, has_subject};
use cutlass_ai::{AiModel, Job, JobError};
use cutlass_engine::ReaderFactory;
use cutlass_eval::{EnhanceAsk, ReframeAsk, RelightAsk, reframe_ask, relight_ask};
use cutlass_model::{Algorithm, MaterialId, MaterialRef, Reframe, Relight};
use cutlass_session::{Request, SegmentId};
use cutlass_storage::Home;
use cutlass_transcription::HeardClip;
use cutlass_vision::Compute;

use crate::{FfiError, PhoneHost, clip};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

/// The phone and its system version, as the app names them, which key
/// the GPU check's answer.
static DEVICE: OnceLock<String> = OnceLock::new();

/// Name this phone and its system version, once at launch, so a new
/// system version checks the GPU again. Later calls change nothing.
pub fn set_ai_device(device: &str) {
    let _ = DEVICE.set(device.to_owned());
}

/// Where the AI models run on this phone, running the GPU check the first
/// time on a device (a few seconds): call it from a job.
#[must_use]
pub fn ai_compute(home: &Home) -> Compute {
    let device = DEVICE.get().map_or("phone", String::as_str);
    cutlass_ai::phone_compute(&home.gpu_checks(), device)
}

/// Whether `model` is in the phone's `Models` folder.
#[must_use]
pub fn ai_model_ready(home: &Home, model: AiModel) -> bool {
    model.ready(&home.models())
}

/// Download `model` into the phone's `Models` folder and make it ready.
/// `cancelled` and `fraction` are as [`AiModel::fetch`]'s; a stopped
/// download keeps its pieces for the next one.
///
/// # Errors
///
/// [`FfiError::Refused`] with why it stopped or failed.
pub fn download_ai_model(
    home: &Home,
    model: AiModel,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<(), FfiError> {
    model
        .fetch(&home.models(), cancelled, fraction)
        .map_err(refused)
}

/// The Relight presets as id and name, in the order the desktop lists them.
#[must_use]
pub fn relight_presets() -> Vec<(&'static str, &'static str)> {
    cutlass_effects::RELIGHT_PRESETS
        .iter()
        .map(|preset| (preset.id, preset.name))
        .collect()
}

/// Which of a clip's copy levels a change sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyKind {
    /// Enhance quality: 1 HD, 2 UHD.
    Enhance,
    /// Reduce image noise: 1 Weak, 2 Strong.
    Denoise,
    /// Remove flicker: 1.
    Deflicker,
    /// Optical flow: the frame rate, 30, 50 or 60.
    Interpolate,
}

/// What a job makes.
enum Work {
    Copies(Vec<EnhanceAsk>),
    Depth(RelightAsk),
    Subject(ReframeAsk),
    Beats { clip: HeardClip, file: PathBuf },
}

/// A slow AI job a clip's change waits for: run it off the editor's
/// thread with [`Self::run`], then land it with [`PhoneHost::land_ai`].
pub struct PhoneAiJob {
    segment_id: SegmentId,
    work: Work,
    /// The setting stored once the job is done.
    land: Vec<Request>,
    root: PathBuf,
    readers: ReaderFactory,
    /// The beats found, for Auto beats.
    beats: Vec<i64>,
}

impl PhoneAiJob {
    /// The models the job loads, for the app to download first.
    #[must_use]
    pub fn models(&self) -> Vec<AiModel> {
        match &self.work {
            Work::Copies(asks) => cutlass_ai::copies::copy_models(asks),
            Work::Depth(_) | Work::Subject(_) => vec![AiModel::Depth],
            Work::Beats { .. } => vec![AiModel::Beats],
        }
    }

    /// Run the job with the models in `models` on `compute`. Slow: run it
    /// off the editor's thread. `job` hears the stages and the share done,
    /// and stops it.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why, or "stopped" when `job` asked.
    pub fn run(&mut self, models: &Path, compute: Compute, job: &dyn Job) -> Result<(), FfiError> {
        let dirs = |model: AiModel| model.dir(models);
        let ran = match &self.work {
            Work::Copies(asks) => cutlass_ai::copies::make_copies(
                &self.readers,
                &crate::export::encoders(),
                &dirs,
                compute,
                asks,
                &self.root,
                job,
            ),
            Work::Depth(ask) => cutlass_ai::depth::make_depth(
                &self.readers,
                &crate::export::encoders(),
                &dirs,
                compute,
                ask,
                &self.root,
                job,
            ),
            Work::Subject(ask) => {
                cutlass_ai::depth::make_subject(&self.readers, &dirs, compute, ask, &self.root, job)
            }
            Work::Beats { clip, file } => {
                cutlass_ai::beats::find_beats(&self.readers, file, &dirs, compute, clip, job).map(
                    |beats| {
                        self.beats = beats;
                    },
                )
            }
        };
        // The models are gone; what the GPU kept for them goes too, or the
        // phone may stop the app when the next model, or the CPU, needs it.
        let freed = cutlass_vision::release_gpu_memory();
        if freed > 0 {
            cutlass_logger::info!("freed {} MB the models kept on the GPU", freed >> 20);
        }
        ran.map_err(|error| match error {
            JobError::Stopped => refused("stopped"),
            JobError::Failed(reason) => refused(reason),
        })
    }
}

impl PhoneHost {
    fn ai_root(&self) -> PathBuf {
        self.root().to_path_buf()
    }

    fn movie_clip(&self, segment_id: &SegmentId, refusal: &str) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        if is_movie(self.draft(), segment_id) {
            Ok(())
        } else {
            Err(refused(refusal))
        }
    }

    fn job(&self, segment_id: &SegmentId, work: Work, land: Vec<Request>) -> PhoneAiJob {
        PhoneAiJob {
            segment_id: segment_id.clone(),
            work,
            land,
            root: self.ai_root(),
            readers: self.preview.readers().clone(),
            beats: Vec::new(),
        }
    }

    /// Clip `segment_id`'s Enhance quality, Reduce image noise, Remove
    /// flicker and Optical flow levels; `None` when it is not a movie.
    #[must_use]
    pub fn copy_levels(&self, segment_id: &SegmentId) -> Option<ClipLevels> {
        is_movie(self.draft(), segment_id).then(|| clip_levels(self.draft(), segment_id))
    }

    /// Set clip `segment_id`'s `kind` level to `level`, or turn it off at
    /// 0. When the project lacks the copy the clip's levels then ask for,
    /// the draft is left as it is and the job making it is returned; else
    /// the level is stored now, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is not a movie, is locked or
    /// has no file, or a level the tool does not have.
    pub fn copying(
        &mut self,
        segment_id: &SegmentId,
        kind: CopyKind,
        level: i64,
    ) -> Result<Option<PhoneAiJob>, FfiError> {
        self.movie_clip(segment_id, "only a video clip can be enhanced")?;
        let level = level.max(0);
        let most = match kind {
            CopyKind::Enhance => Algorithm::UHD,
            CopyKind::Denoise => Algorithm::STRONG,
            CopyKind::Deflicker => 1,
            CopyKind::Interpolate => 0,
        };
        let allowed = level == 0
            || match kind {
                CopyKind::Interpolate => Algorithm::FRAME_RATES.contains(&level),
                _ => level <= most,
            };
        if !allowed {
            return Err(refused("that level is not offered"));
        }
        let mut levels = clip_levels(self.draft(), segment_id);
        let segment = segment_id.clone();
        let request = match kind {
            CopyKind::Enhance => {
                levels.enhance = level;
                Request::SetEnhance {
                    segment_id: segment,
                    level,
                }
            }
            CopyKind::Denoise => {
                levels.denoise = level;
                Request::SetDenoise {
                    segment_id: segment,
                    level,
                }
            }
            CopyKind::Deflicker => {
                levels.deflicker = level;
                Request::SetDeflicker {
                    segment_id: segment,
                    level,
                }
            }
            CopyKind::Interpolate => {
                levels.interpolate = level;
                Request::SetInterpolate {
                    segment_id: segment,
                    fps: level,
                }
            }
        };
        let root = self.ai_root();
        let asks = missing_copies(self.draft(), &root, &[(segment_id.clone(), levels)]);
        match asks {
            Ok(asks) if !asks.is_empty() => {
                return Ok(Some(self.job(
                    segment_id,
                    Work::Copies(asks),
                    vec![request],
                )));
            }
            Ok(_) => {}
            // Turning one off never fails: the clip draws its own file.
            Err(reason) if level > 0 => return Err(refused(reason)),
            Err(reason) => cutlass_logger::warn!("the clip's copy is not made: {reason}"),
        }
        self.apply(self.revision(), &[request])?;
        Ok(None)
    }

    /// Clip `segment_id`'s light; `None` when it is not relit.
    #[must_use]
    pub fn relight_of(&self, segment_id: &SegmentId) -> Option<Relight> {
        let (segment, _) = clip::locate(self.draft(), segment_id)?;
        match self.draft().materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Video(video)) => video.relight(),
            _ => None,
        }
    }

    /// Light clip `segment_id` with `preset` at `strength` (0 to 1), the
    /// Custom light taking `color` (`#rrggbb`) from `angle` degrees, or turn
    /// it off with an empty preset. When the project lacks the clip's depth
    /// the job guessing it is returned and the draft waits; else the light
    /// is stored now, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is not a movie, is locked or
    /// has no file, or a preset this build does not know.
    pub fn relighting(
        &mut self,
        segment_id: &SegmentId,
        preset: &str,
        strength: f64,
        color: &str,
        angle: f64,
    ) -> Result<Option<PhoneAiJob>, FfiError> {
        self.movie_clip(segment_id, "only a video clip can be relit")?;
        if !preset.is_empty() && cutlass_effects::relight_preset(preset).is_none() {
            return Err(refused("that light is not offered"));
        }
        let request = Request::SetRelight {
            segment_id: segment_id.clone(),
            preset: preset.to_owned(),
            strength: strength.clamp(0.0, 1.0),
            color: color.to_owned(),
            angle,
        };
        if !preset.is_empty() {
            let root = self.ai_root();
            let ask = relight_ask(self.draft(), Some(&root), segment_id)
                .map_err(|error| refused(error.to_string()))?;
            if !has_depth(&root, &ask) {
                return Ok(Some(self.job(segment_id, Work::Depth(ask), vec![request])));
            }
        }
        self.apply(self.revision(), &[request])?;
        Ok(None)
    }

    /// Clip `segment_id`'s Auto reframe; `None` when it is off.
    #[must_use]
    pub fn reframe_of(&self, segment_id: &SegmentId) -> Option<Reframe> {
        let (segment, _) = clip::locate(self.draft(), segment_id)?;
        match self.draft().materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Video(video)) => video.reframe(),
            _ => None,
        }
    }

    /// Cut clip `segment_id` to `ratio`, one of [`Reframe::RATIOS`], around
    /// its subject with `stability` (1 Flexible, 2 Default, 3 Stable) and
    /// `speed` (1 Fast, 2 Default, 3 Slow), or stop with an empty ratio.
    /// When the project has not found the clip's subject yet the job
    /// finding it is returned and the draft waits; else the setting is
    /// stored now, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is not a movie, is locked or
    /// has no file, or a shape that is not offered.
    pub fn reframing(
        &mut self,
        segment_id: &SegmentId,
        ratio: &str,
        stability: i64,
        speed: i64,
    ) -> Result<Option<PhoneAiJob>, FfiError> {
        self.movie_clip(segment_id, "only a video clip can be reframed")?;
        if !ratio.is_empty() && !Reframe::RATIOS.contains(&ratio) {
            return Err(refused("that shape is not offered"));
        }
        let request = Request::SetReframe {
            segment_id: segment_id.clone(),
            ratio: ratio.to_owned(),
            stability: stability.clamp(1, 3),
            speed: speed.clamp(1, 3),
        };
        if !ratio.is_empty() {
            let root = self.ai_root();
            let ask = reframe_ask(self.draft(), Some(&root), segment_id)
                .map_err(|error| refused(error.to_string()))?;
            if !has_subject(&root, &ask) {
                return Ok(Some(self.job(
                    segment_id,
                    Work::Subject(ask),
                    vec![request],
                )));
            }
        }
        self.apply(self.revision(), &[request])?;
        Ok(None)
    }

    /// The job finding the beats of audio clip `segment_id`, to mark them.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is not on an audio lane, is
    /// locked, has no file, does not play at one speed, or is too short or
    /// long to hear.
    pub fn beat_finding(&self, segment_id: &SegmentId) -> Result<PhoneAiJob, FfiError> {
        let on_audio = clip::locate(self.draft(), segment_id)
            .is_some_and(|(_, track)| cutlass_model::track_holds_beats(&track.kind));
        if !on_audio {
            return Err(refused("a beat belongs on audio"));
        }
        clip::unlocked(self.draft(), segment_id)?;
        let clip = cutlass_transcription::heard_clip(self.draft(), segment_id)
            .map_err(|miss| refused(cutlass_speech::miss_message(miss)))?;
        cutlass_ai::beats::hearable(&clip).map_err(refused)?;
        let file = self.media_file(&clip.path)?;
        Ok(self.job(segment_id, Work::Beats { clip, file }, Vec::new()))
    }

    /// Store what `job` was run for, one undo step: the setting it waited
    /// for, or for Auto beats the beats it found that are not marked yet.
    /// Returns how many beats were marked (0 for the other tools). Refused
    /// when the clip went, or for beats, changed, while the job ran.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why; the draft is unchanged.
    pub fn land_ai(&mut self, job: &PhoneAiJob) -> Result<i64, FfiError> {
        if clip::locate(self.draft(), &job.segment_id).is_none() {
            return Err(refused("the clip went while the job ran"));
        }
        if let Work::Beats { clip, .. } = &job.work {
            let now = cutlass_transcription::heard_clip(self.draft(), &job.segment_id)
                .map_err(|miss| refused(cutlass_speech::miss_message(miss)))?;
            if !cutlass_speech::same_sound(clip, &now) {
                return Err(refused("the clip changed while it was heard"));
            }
            let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
            let material_id = MaterialId::new(ids.make("beats"));
            let requests =
                cutlass_ai::beats::beat_requests(self.draft(), clip, &job.beats, &material_id)
                    .unwrap_or_default();
            if !requests.is_empty() {
                self.apply(self.revision(), &requests)?;
            }
            return Ok(i64::try_from(requests.len()).unwrap_or(i64::MAX));
        }
        if !job.land.is_empty() {
            self.apply(self.revision(), &job.land)?;
        }
        Ok(0)
    }
}

#[cfg(test)]
mod tests;
