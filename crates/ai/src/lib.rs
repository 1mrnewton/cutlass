//! The on-device AI tools, shared by the desktop and the phones.
//!
//! Each tool's model runs in `cutlass-vision`, and the asks that say what a
//! clip needs are `cutlass-eval`'s. This crate is what each app would
//! otherwise write again around them: the models' downloads ([`models`]),
//! where a phone runs them ([`trust`]), and the jobs: a clip's copy for
//! Enhance quality, Reduce image noise, Remove flicker and Optical flow
//! ([`copies`]), its depth for Relight and its subject for Auto reframe
//! ([`depth`]), the beats of a sound for Auto beats ([`beats`]), and a
//! clip's cleaned sound for Reduce noise, Enhance voice and Isolate voice
//! ([`clean_voice`]).
//!
//! A job runs off the editor's thread and writes no draft: it reads what
//! its ask names, keeps what it makes in the project, and reports through a
//! [`Job`]. The app lands the setting afterwards, in one undo step.

#![forbid(unsafe_code)]

pub mod beats;
pub mod bench;
pub mod clean_voice;
pub mod copies;
pub mod depth;
pub mod models;
pub mod tools;
pub mod trust;

pub use models::AiModel;
pub use tools::{AiTool, Device};
pub use trust::phone_compute;

/// The stage a job is in, as the apps show it.
pub const LOADING: &str = "Loading the model";
pub const PROCESSING: &str = "Processing";

/// A running job's link to whoever started it.
pub trait Job {
    /// A new step, named for the user.
    fn stage(&self, text: &str);
    /// How much of the job is done, 0 to 1.
    fn fraction(&self, done: f32);
    /// Whether the job was asked to stop.
    fn cancelled(&self) -> bool;
}

/// Why a job ended without its result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobError {
    /// It was asked to stop; nothing was kept.
    Stopped,
    /// It failed, saying why.
    Failed(String),
}

impl std::fmt::Display for JobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stopped => f.write_str("stopped"),
            Self::Failed(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for JobError {}

impl From<cutlass_vision::EnhanceJobError> for JobError {
    fn from(error: cutlass_vision::EnhanceJobError) -> Self {
        match error {
            cutlass_vision::EnhanceJobError::Stopped => Self::Stopped,
            error => Self::Failed(error.to_string()),
        }
    }
}

impl From<cutlass_vision::VisionError> for JobError {
    fn from(error: cutlass_vision::VisionError) -> Self {
        Self::Failed(error.to_string())
    }
}

/// Where a model `model` is loaded from: a folder for each model.
pub type ModelDirs<'a> = &'a dyn Fn(AiModel) -> std::path::PathBuf;

/// `models`' folders, or the first of them missing its weights, as an
/// error naming its tools.
///
/// # Errors
///
/// [`JobError::Failed`] saying which model is not on this device.
pub fn need(dirs: ModelDirs<'_>, models: &[AiModel]) -> Result<(), JobError> {
    match models
        .iter()
        .find(|model| !dirs(**model).join(model.weights()).is_file())
    {
        Some(model) => Err(JobError::Failed(format!(
            "the {} model is not on this device",
            model.tools()
        ))),
        None => Ok(()),
    }
}
