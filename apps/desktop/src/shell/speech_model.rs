//! The speech model on this machine: where it is looked for, and its
//! download into the Cutlass `Models` folder. The model's files, its
//! packing and the clearing of old files are `cutlass-speech`'s, shared
//! with the phones.

use std::path::{Path, PathBuf};

use cutlass_download::ModelFile;
use cutlass_speech::model::{SPEECH, has_model};
use cutlass_transcription::{ModelError, ParakeetUnified};

use super::{Shell, ShellError};
use crate::jobs::Progress;

/// What the user is asked before the download starts.
pub const SPEECH_MODEL_QUESTION: &str = cutlass_speech::model::QUESTION;

/// The folder holding the speech model: the one in `Models`, or in a debug
/// build the checkout's `local-files` copy when `Models` has none.
pub(super) fn speech_model_dir() -> PathBuf {
    let installed = cutlass_speech::model::folder(&Shell::home().models());
    if has_model(&installed) {
        return installed;
    }
    #[cfg(debug_assertions)]
    {
        let checkout = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(SPEECH.folder);
        if has_model(&checkout) {
            return checkout;
        }
    }
    installed
}

/// Whether the speech model is on this machine.
pub(super) fn speech_model_here() -> bool {
    has_model(&speech_model_dir())
}

/// Load the speech model from wherever it is on this machine. Old files
/// are cleared only from Cutlass's own folder, never from `local-files`.
pub(super) fn load_speech_model() -> Result<ParakeetUnified, ModelError> {
    let dir = speech_model_dir();
    let owned = dir == cutlass_speech::model::folder(&Shell::home().models());
    cutlass_speech::model::load(&dir, owned)
}

/// Fetch `model` into `models/<folder>/<file>` as a job's work.
pub(crate) fn fetch_model(
    model: &ModelFile,
    models: &Path,
    progress: &Progress,
) -> Result<PathBuf, String> {
    cutlass_download::fetch_model(model, models, &|| progress.cancelled(), &|fraction| {
        progress.fraction(fraction)
    })
}

impl Shell {
    /// Download the speech model as a job. Ask the user first
    /// ([`SPEECH_MODEL_QUESTION`]).
    pub fn download_speech_model(&mut self) -> Result<(), ShellError> {
        self.wants_speech_model = false;
        if speech_model_here() {
            return Ok(());
        }
        let models = Shell::home().models();
        self.start_job("Download the speech model", move |progress| {
            progress.stage("Downloading the speech model");
            let result = cutlass_speech::model::download(
                &models,
                &|| progress.cancelled(),
                &|fraction| progress.fraction(fraction),
                &|| progress.stage("Preparing the speech model"),
            );
            Box::new(move |shell: &mut Shell| match result {
                Ok(_) => {
                    shell.set_notice("The speech model is ready");
                    Ok(())
                }
                Err(message) => Err(ShellError::Unavailable(format!(
                    "the speech model did not download: {message}"
                ))),
            })
        })
    }

    /// Whether a transcript or hearing found no speech model, so the window
    /// should offer the download.
    #[must_use]
    pub fn wants_speech_model(&self) -> bool {
        self.wants_speech_model
    }

    /// The user said not now.
    pub fn decline_speech_model(&mut self) {
        self.wants_speech_model = false;
    }
}
