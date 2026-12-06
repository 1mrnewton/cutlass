//! The AI tools for the phones: their models' downloads, and the tools
//! themselves, each a slow job when the project lacks what the clip needs.
//! A job runs on the caller's thread (call it off the main thread) while the
//! editor answers other calls; it lands its setting in one undo step, and a
//! stopped job changes nothing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cutlass_ffi::{AiModel, CopyKind, PhoneAiJob, SegmentId};

use crate::{Editor, EditorError, open_home};

/// A model the AI tools download.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum AiModelKind {
    /// Enhance quality.
    Enhance,
    /// Reduce image noise.
    Denoise,
    /// Optical flow.
    Interpolate,
    /// Relight and Auto reframe.
    Depth,
    /// Auto beats.
    Beats,
}

impl From<AiModelKind> for AiModel {
    fn from(kind: AiModelKind) -> Self {
        match kind {
            AiModelKind::Enhance => Self::Enhance,
            AiModelKind::Denoise => Self::Denoise,
            AiModelKind::Interpolate => Self::Interpolate,
            AiModelKind::Depth => Self::Depth,
            AiModelKind::Beats => Self::Beats,
        }
    }
}

impl From<AiModel> for AiModelKind {
    fn from(model: AiModel) -> Self {
        match model {
            AiModel::Enhance => Self::Enhance,
            AiModel::Denoise => Self::Denoise,
            AiModel::Interpolate => Self::Interpolate,
            AiModel::Depth => Self::Depth,
            AiModel::Beats => Self::Beats,
        }
    }
}

/// Which of a clip's copy levels a change sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum CopyTool {
    /// Enhance quality: 1 HD, 2 UHD.
    Enhance,
    /// Reduce image noise: 1 Weak, 2 Strong.
    Denoise,
    /// Remove flicker: 1.
    Deflicker,
    /// Optical flow: the frame rate, 30, 50 or 60.
    Interpolate,
}

impl CopyTool {
    const fn kind(self) -> CopyKind {
        match self {
            Self::Enhance => CopyKind::Enhance,
            Self::Denoise => CopyKind::Denoise,
            Self::Deflicker => CopyKind::Deflicker,
            Self::Interpolate => CopyKind::Interpolate,
        }
    }

    /// The model it loads, if any.
    const fn model(self) -> Option<AiModelKind> {
        match self {
            Self::Enhance => Some(AiModelKind::Enhance),
            Self::Denoise => Some(AiModelKind::Denoise),
            Self::Deflicker => None,
            Self::Interpolate => Some(AiModelKind::Interpolate),
        }
    }
}

/// A clip's copy levels, 0 where off.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct CopyLevels {
    pub enhance: i64,
    pub denoise: i64,
    pub deflicker: i64,
    /// The Optical flow frame rate.
    pub interpolate: i64,
}

/// A clip's light.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ClipRelight {
    pub preset: String,
    /// 0 to 1.
    pub strength: f64,
    /// The Custom light's `#rrggbb`, empty for the preset's own.
    pub color: String,
    /// The Custom light's direction in degrees.
    pub angle: f64,
}

/// A clip's Auto reframe.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct ClipReframe {
    pub ratio: String,
    /// 1 Flexible, 2 Default, 3 Stable.
    pub stability: i64,
    /// 1 Fast, 2 Default, 3 Slow.
    pub speed: i64,
}

/// A Relight preset.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct RelightPresetInfo {
    pub id: String,
    pub name: String,
}

/// Hears an AI job or a model's download. `stage` names each step for the
/// user; `fraction` is how much of it is done, 0 to 1, and returning false
/// stops it.
#[uniffi::export(with_foreign)]
pub trait AiProgress: Send + Sync {
    fn stage(&self, text: String);
    fn fraction(&self, done: f32) -> bool;
}

/// [`AiProgress`] as the shared jobs hear their caller.
struct Heard {
    progress: Arc<dyn AiProgress>,
    stopped: AtomicBool,
}

impl cutlass_ffi::AiJobProgress for Heard {
    fn stage(&self, text: &str) {
        self.progress.stage(text.to_owned());
    }

    fn fraction(&self, done: f32) {
        if !self.progress.fraction(done) {
            self.stopped.store(true, Ordering::Relaxed);
        }
    }

    fn cancelled(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }
}

/// Name this phone and its system version, once at launch: the GPU check
/// runs again on a new one.
#[uniffi::export]
pub fn set_ai_device(device: String) {
    cutlass_ffi::set_ai_device(&device);
}

/// The model `model` is in the Cutlass folder at `root`.
#[uniffi::export]
#[must_use]
pub fn ai_model_ready(root: String, model: AiModelKind) -> bool {
    open_home(&root).is_ok_and(|home| cutlass_ffi::ai_model_ready(&home, model.into()))
}

/// What to ask before `model` downloads.
#[uniffi::export]
#[must_use]
pub fn ai_model_question(model: AiModelKind) -> String {
    AiModel::from(model).question()
}

/// The model a copy tool loads, nil for Remove flicker.
#[uniffi::export]
#[must_use]
pub fn copy_tool_model(tool: CopyTool) -> Option<AiModelKind> {
    tool.model()
}

/// Download `model` into the Cutlass folder at `root`. Slow: call it off
/// the main thread. Stopped, it keeps what came in for the next try.
#[uniffi::export]
pub fn download_ai_model(
    root: String,
    model: AiModelKind,
    progress: Arc<dyn AiProgress>,
) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    let stop = AtomicBool::new(false);
    progress.stage("Downloading".to_owned());
    cutlass_ffi::download_ai_model(
        &home,
        model.into(),
        &|| stop.load(Ordering::Relaxed),
        &|done| {
            if !progress.fraction(done) {
                stop.store(true, Ordering::Relaxed);
            }
        },
    )?;
    Ok(())
}

/// The Relight presets, in the order the desktop lists them.
#[uniffi::export]
#[must_use]
pub fn relight_presets() -> Vec<RelightPresetInfo> {
    cutlass_ffi::relight_presets()
        .into_iter()
        .map(|(id, name)| RelightPresetInfo {
            id: id.to_owned(),
            name: name.to_owned(),
        })
        .collect()
}

/// The shapes Auto reframe offers, the project's own first.
#[uniffi::export]
#[must_use]
pub fn reframe_ratios() -> Vec<String> {
    cutlass_ffi::Reframe::RATIOS
        .iter()
        .map(|ratio| (*ratio).to_owned())
        .collect()
}

/// Time `model` in the Cutlass folder at `root` on this phone's GPU or CPU,
/// on a `width` by `height` frame, `runs` times: one line for a bench.
/// Slow: call it off the main thread.
#[uniffi::export]
pub fn ai_bench(
    root: String,
    model: AiModelKind,
    gpu: bool,
    width: u32,
    height: u32,
    runs: u32,
) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    let compute = if gpu {
        match cutlass_ffi::ai_compute(&home) {
            cutlass_ffi::Compute::Gpu => cutlass_ffi::Compute::Gpu,
            cutlass_ffi::Compute::Cpu => {
                return Err(EditorError::Failed {
                    message: "this phone's GPU did not pass the check".to_owned(),
                });
            }
        }
    } else {
        cutlass_ffi::Compute::Cpu
    };
    let models = home.models();
    let dirs = |model: AiModel| model.dir(&models);
    cutlass_ffi::time_ai_model(&dirs, model.into(), compute, (width, height), runs as usize)
        .map(|times| times.to_string())
        .map_err(|message| EditorError::Failed { message })
}

/// Where the AI models run on this phone, "GPU" or "CPU", checking the GPU
/// the first time on a device (a few seconds): call it off the main thread.
#[uniffi::export]
pub fn ai_processor(root: String) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    Ok(match cutlass_ffi::ai_compute(&home) {
        cutlass_ffi::Compute::Gpu => "GPU",
        cutlass_ffi::Compute::Cpu => "CPU",
    }
    .to_owned())
}

impl Editor {
    /// Run `job`, if there is one, then land it: the beats marked.
    fn run_ai(
        &self,
        job: Option<PhoneAiJob>,
        progress: Arc<dyn AiProgress>,
    ) -> Result<i64, EditorError> {
        let Some(mut job) = job else {
            return Ok(0);
        };
        let heard = Heard {
            progress,
            stopped: AtomicBool::new(false),
        };
        if let Some(model) = job
            .models()
            .into_iter()
            .find(|model| !cutlass_ffi::ai_model_ready(&self.home, *model))
        {
            return Err(EditorError::Failed {
                message: format!("the {} model is not on this phone", model.tools()),
            });
        }
        if !job.models().is_empty() {
            heard.progress.stage("Checking the GPU".to_owned());
        }
        let compute = if job.models().is_empty() {
            cutlass_ffi::Compute::Cpu
        } else {
            cutlass_ffi::ai_compute(&self.home)
        };
        job.run(&self.home.models(), compute, &heard)?;
        Ok(self.run(move |host| host.land_ai(&job))??)
    }
}

#[uniffi::export]
impl Editor {
    /// The clip's copy levels; nil when it is not a video clip.
    pub fn copy_levels(&self, clip_id: String) -> Result<Option<CopyLevels>, EditorError> {
        let levels = self.run(move |host| host.copy_levels(&SegmentId::new(clip_id)))?;
        Ok(levels.map(|levels| CopyLevels {
            enhance: levels.enhance,
            denoise: levels.denoise,
            deflicker: levels.deflicker,
            interpolate: levels.interpolate,
        }))
    }

    /// Set the clip's `tool` level, or turn it off at 0: one undo step.
    /// When the project lacks the clip's copy at its new levels, the copy
    /// is made first, which is slow: call it off the main thread.
    pub fn set_copy_level(
        &self,
        clip_id: String,
        tool: CopyTool,
        level: i64,
        progress: Arc<dyn AiProgress>,
    ) -> Result<(), EditorError> {
        let segment = SegmentId::new(clip_id);
        let job = self.run(move |host| host.copying(&segment, tool.kind(), level))??;
        self.run_ai(job, progress).map(drop)
    }

    /// The clip's light; nil when it is not relit.
    pub fn relight_of(&self, clip_id: String) -> Result<Option<ClipRelight>, EditorError> {
        let light = self.run(move |host| host.relight_of(&SegmentId::new(clip_id)))?;
        Ok(light.map(|light| ClipRelight {
            preset: light.preset,
            strength: light.strength,
            color: light.color,
            angle: light.angle,
        }))
    }

    /// Light the clip with `preset` (an id from `relight_presets`) at
    /// `strength`, or turn it off with an empty preset: one undo step. The
    /// clip's depth is guessed first when the project lacks it, which is
    /// slow: call it off the main thread.
    pub fn relight(
        &self,
        clip_id: String,
        preset: String,
        strength: f64,
        color: String,
        angle: f64,
        progress: Arc<dyn AiProgress>,
    ) -> Result<(), EditorError> {
        let segment = SegmentId::new(clip_id);
        let job =
            self.run(move |host| host.relighting(&segment, &preset, strength, &color, angle))??;
        self.run_ai(job, progress).map(drop)
    }

    /// The clip's Auto reframe; nil when it is off.
    pub fn reframe_of(&self, clip_id: String) -> Result<Option<ClipReframe>, EditorError> {
        let reframe = self.run(move |host| host.reframe_of(&SegmentId::new(clip_id)))?;
        Ok(reframe.map(|reframe| ClipReframe {
            ratio: reframe.ratio,
            stability: reframe.stability,
            speed: reframe.speed,
        }))
    }

    /// Cut the clip to `ratio` (from `reframe_ratios`) around its subject,
    /// or stop with an empty ratio: one undo step. The clip's subject is
    /// found first when the project has not yet, which is slow: call it
    /// off the main thread.
    pub fn reframe(
        &self,
        clip_id: String,
        ratio: String,
        stability: i64,
        speed: i64,
        progress: Arc<dyn AiProgress>,
    ) -> Result<(), EditorError> {
        let segment = SegmentId::new(clip_id);
        let job = self.run(move |host| host.reframing(&segment, &ratio, stability, speed))??;
        self.run_ai(job, progress).map(drop)
    }

    /// Whether the clip's beats can be found: an audio clip at one speed,
    /// of a length the model hears.
    pub fn can_auto_beats(&self, clip_id: String) -> Result<bool, EditorError> {
        self.run(move |host| host.beat_finding(&SegmentId::new(clip_id)).is_ok())
    }

    /// Find the audio clip's beats and mark those not marked yet, one undo
    /// step. Slow: call it off the main thread. Returns how many were
    /// marked.
    pub fn auto_beats(
        &self,
        clip_id: String,
        progress: Arc<dyn AiProgress>,
    ) -> Result<i64, EditorError> {
        let segment = SegmentId::new(clip_id);
        let job = self.run(move |host| host.beat_finding(&segment))??;
        self.run_ai(Some(job), progress)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use cutlass_ffi::AiJobProgress as _;

    use super::*;

    #[test]
    fn every_model_crosses_both_ways_and_flicker_needs_none() {
        for model in AiModel::ALL {
            assert_eq!(AiModel::from(AiModelKind::from(model)), model);
        }
        assert_eq!(copy_tool_model(CopyTool::Deflicker), None);
        assert_eq!(
            copy_tool_model(CopyTool::Enhance),
            Some(AiModelKind::Enhance)
        );
        assert!(ai_model_question(AiModelKind::Interpolate).contains("Optical flow"));
        assert!(
            relight_presets()
                .iter()
                .any(|preset| preset.id == "warm_key")
        );
        assert_eq!(
            reframe_ratios().first().map(String::as_str),
            Some("original")
        );
    }

    struct Stops(Mutex<Vec<String>>);

    impl AiProgress for Stops {
        fn stage(&self, text: String) {
            self.0.lock().unwrap().push(text);
        }

        fn fraction(&self, done: f32) -> bool {
            done < 0.5
        }
    }

    #[test]
    fn a_progress_that_answers_false_stops_the_job() {
        let stops = Arc::new(Stops(Mutex::default()));
        let heard = Heard {
            progress: stops.clone(),
            stopped: AtomicBool::new(false),
        };
        heard.stage("Processing");
        heard.fraction(0.2);
        assert!(!heard.cancelled());
        heard.fraction(0.6);
        assert!(heard.cancelled());
        assert_eq!(*stops.0.lock().unwrap(), ["Processing"]);
    }
}
