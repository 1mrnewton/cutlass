//! The AI tools on a phone: Remove flicker, Auto reframe and Auto beats.
//! Enhance quality, Reduce image noise, Optical flow and Relight stay on the
//! desktop: per frame they are too heavy for a phone (Reduce image noise
//! took 1.6 s a 720p frame on an iPhone 16 Pro Max, eight minutes for ten
//! seconds of video).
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

use cutlass_ai::copies::{clip_levels, is_movie, missing_copies};
use cutlass_ai::depth::has_subject;
use cutlass_ai::{AiModel, Device as AiDevice, Job, JobError};
use cutlass_engine::ReaderFactory;
use cutlass_eval::{EnhanceAsk, ReframeAsk, reframe_ask};
use cutlass_model::{MaterialId, MaterialRef, Reframe};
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

/// This phone's name and system version, as the shell gave them.
pub(crate) fn device_name() -> &'static str {
    DEVICE.get().map_or("phone", String::as_str)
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
    crate::home::measure_free_room();
    model
        .fetch(&home.models(), cancelled, fraction)
        .map_err(refused)
}

/// Said when a clip's copy was made with tools only a computer has.
pub const MADE_ELSEWHERE: &str = "This clip's other enhancements were made on a computer. \
     Change its Remove flicker there.";

/// A clip's Remove flicker on a phone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flicker {
    /// 0 off, 1 on.
    pub level: i64,
    /// The clip has levels set with tools only a computer has (Enhance
    /// quality, Reduce image noise, Optical flow, Motion blur): the phone
    /// keeps them, and the copy made for them, and leaves Remove flicker
    /// as it is.
    pub made_elsewhere: bool,
    /// The copy the clip plays, when it has levels and the copy is in the
    /// project.
    pub copy: Option<PathBuf>,
}

/// What a job makes.
enum Work {
    Copies(Vec<EnhanceAsk>),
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
            Work::Subject(_) => vec![AiModel::Depth],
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
            Work::Subject(ask) => {
                cutlass_ai::depth::make_subject(&self.readers, &dirs, compute, ask, &self.root, job)
            }
            Work::Beats { clip, file } => {
                cutlass_ai::beats::find_beats(&self.readers, file, &dirs, compute, clip, job)
                    .and_then(|beats| {
                        // The model asks before each stretch it reads, so
                        // the shell has not been asked since the last one
                        // was read: a phone that went to the background in
                        // the middle of it says here that the beats are no
                        // good, and none is marked.
                        job.fraction(1.0);
                        if job.cancelled() {
                            return Err(JobError::Stopped);
                        }
                        self.beats = beats;
                        Ok(())
                    })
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

    /// Clip `segment_id`'s Remove flicker; `None` when it is not a movie.
    #[must_use]
    pub fn flicker_of(&self, segment_id: &SegmentId) -> Option<Flicker> {
        if !is_movie(self.draft(), segment_id) {
            return None;
        }
        let levels = clip_levels(self.draft(), segment_id);
        let root = self.ai_root();
        Some(Flicker {
            level: levels.deflicker,
            made_elsewhere: levels.made_elsewhere(AiDevice::Phone),
            copy: cutlass_eval::enhanced_copy(self.draft(), Some(&root), segment_id)
                .map(|(path, _)| path),
        })
    }

    /// Turn Remove flicker on clip `segment_id` on (1) or off (0). When the
    /// project lacks the copy the clip then asks for, the draft is left as
    /// it is and the job making it is returned; else the level is stored
    /// now, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is not a movie, is locked or
    /// has no file, a level other than 0 or 1, or a clip whose other
    /// enhancements were made on a computer ([`Flicker::made_elsewhere`]):
    /// its copy and levels are kept as they are.
    pub fn deflickering(
        &mut self,
        segment_id: &SegmentId,
        level: i64,
    ) -> Result<Option<PhoneAiJob>, FfiError> {
        self.movie_clip(segment_id, "only a video clip can lose its flicker")?;
        if !(0..=1).contains(&level) {
            return Err(refused("that level is not offered"));
        }
        let mut levels = clip_levels(self.draft(), segment_id);
        if levels.made_elsewhere(AiDevice::Phone) {
            return Err(refused(MADE_ELSEWHERE));
        }
        levels.deflicker = level;
        let request = Request::SetDeflicker {
            segment_id: segment_id.clone(),
            level,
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
            // Turning it off never fails: the clip draws its own file.
            Err(reason) if level > 0 => return Err(refused(reason)),
            Err(reason) => cutlass_logger::warn!("the clip's copy is not made: {reason}"),
        }
        self.apply(self.revision(), &[request])?;
        Ok(None)
    }

    /// Stand in for a computer: the job that makes clip `segment_id`'s
    /// copy with Reduce image noise at `denoise`, a level a phone does not
    /// set, and stores it. Only in tests and the phones' test builds, which
    /// check that a phone keeps such a clip's copy.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] as [`Self::deflickering`] refuses, or when
    /// the copy is already in the project.
    #[cfg(any(test, feature = "ai-test-levels"))]
    pub fn denoising_as_a_computer(
        &self,
        segment_id: &SegmentId,
        denoise: i64,
    ) -> Result<PhoneAiJob, FfiError> {
        self.movie_clip(segment_id, "only a video clip can be denoised")?;
        let mut levels = clip_levels(self.draft(), segment_id);
        levels.denoise = denoise;
        let request = Request::SetDenoise {
            segment_id: segment_id.clone(),
            level: denoise,
        };
        let root = self.ai_root();
        let asks = missing_copies(self.draft(), &root, &[(segment_id.clone(), levels)])
            .map_err(refused)?;
        if asks.is_empty() {
            return Err(refused("the copy is in the project already"));
        }
        Ok(self.job(segment_id, Work::Copies(asks), vec![request]))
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
