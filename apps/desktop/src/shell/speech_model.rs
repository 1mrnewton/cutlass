//! The speech model on this machine: where it is looked for, and its
//! download into the Cutlass `Models` folder. The model's files, its
//! packing and the clearing of old files are `cutlass-speech`'s, shared
//! with the phones.

use std::path::{Path, PathBuf};

use cutlass_download::ModelFile;
use cutlass_speech::model::{Speech, SpeechModel};
use cutlass_transcription::ModelError;

use super::{Shell, ShellError};
use crate::jobs::Progress;

/// The folder holding `model`: the one in `Models`, or in a debug build
/// the checkout's `local-files` copy when `Models` has none.
pub(super) fn speech_model_dir(model: &SpeechModel) -> PathBuf {
    let installed = model.folder(&Shell::home().models());
    if model.present(&installed) {
        return installed;
    }
    #[cfg(debug_assertions)]
    {
        let checkout = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(model.id);
        if model.present(&checkout) {
            return checkout;
        }
    }
    installed
}

/// Whether `model` is on this machine.
pub(super) fn speech_model_here(model: &SpeechModel) -> bool {
    model.present(&speech_model_dir(model))
}

/// Load `model` from wherever it is on this machine. Old files are
/// cleared only from Cutlass's own folder, never from `local-files`.
/// `first_time` is called when this machine readies the model for itself
/// before its first use ([`SpeechModel::load_telling`]).
pub(super) fn load_speech_model(
    model: &SpeechModel,
    first_time: &dyn Fn(),
) -> Result<Speech, ModelError> {
    let dir = speech_model_dir(model);
    let owned = dir == model.folder(&Shell::home().models());
    model.load_telling(&dir, owned, first_time)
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
    /// The speech model the settings choose, and the language it is to
    /// hear: `None` for the model's own choice, and for a language the
    /// model does not hear.
    pub fn speech_choice(&self) -> (&'static SpeechModel, Option<String>) {
        let speech = &self.settings.speech;
        cutlass_speech::model::choice(&speech.model, &speech.language)
    }

    /// The speech model and language asked for by id and code, for one
    /// transcript or hearing: an empty `model` is the settings' model, and
    /// an empty `language` the settings' language for that model, or the
    /// model's own choice when another model is asked for.
    ///
    /// # Errors
    ///
    /// [`ShellError::Unavailable`] for a model id not in the catalogue, or
    /// a language the model does not hear, naming what it takes.
    pub fn speech_ask(
        &self,
        model: &str,
        language: &str,
    ) -> Result<(&'static SpeechModel, Option<String>), ShellError> {
        let (chosen, chosen_language) = self.speech_choice();
        let model = if model.is_empty() {
            chosen
        } else {
            cutlass_speech::model::find(model).ok_or_else(|| {
                let ids: Vec<&str> = cutlass_speech::model::MODELS
                    .iter()
                    .map(|model| model.id)
                    .collect();
                ShellError::Unavailable(format!(
                    "there is no speech model {model}; the models are {}",
                    ids.join(" and ")
                ))
            })?
        };
        if language.is_empty() {
            return Ok((model, chosen_language.filter(|_| model == chosen)));
        }
        if !model.hears(language) {
            return Err(ShellError::Unavailable(format!(
                "{} does not hear the language {language}",
                model.name
            )));
        }
        Ok((model, model.multilingual().then(|| language.to_owned())))
    }

    /// Whether speech model `model` is on this machine, so it needs no
    /// download before it hears.
    #[must_use]
    pub fn speech_model_present(&self, model: &SpeechModel) -> bool {
        speech_model_here(model)
    }

    /// The loaded speech model when it is `model`, taken for a job to use
    /// and give back; `None` when it must load first.
    ///
    /// # Errors
    ///
    /// [`ShellError::Unavailable`] when `model` is not on this machine,
    /// with the download offered.
    pub(super) fn take_speech(
        &mut self,
        model: &'static SpeechModel,
    ) -> Result<Option<Speech>, ShellError> {
        let loaded = self
            .speech
            .borrow_mut()
            .take()
            .filter(|speech| speech.model() == model);
        if loaded.is_none() && !speech_model_here(model) {
            self.wants_speech_model = Some(model);
            return Err(ShellError::Unavailable(format!(
                "the speech model {} is not on this machine",
                model.name
            )));
        }
        Ok(loaded)
    }

    /// The speech model the download offer is for: the one found missing,
    /// else the chosen one.
    fn offered_speech_model(&self) -> &'static SpeechModel {
        self.wants_speech_model
            .unwrap_or_else(|| self.speech_choice().0)
    }

    /// What the user is asked before the offered speech model downloads.
    #[must_use]
    pub fn speech_model_question(&self) -> String {
        self.offered_speech_model().question()
    }

    /// Download the offered speech model as a job. Ask the user first
    /// ([`Self::speech_model_question`]).
    pub fn download_speech_model(&mut self) -> Result<(), ShellError> {
        let model = self.offered_speech_model();
        self.wants_speech_model = None;
        if speech_model_here(model) {
            return Ok(());
        }
        let models = Shell::home().models();
        self.start_job("Download the speech model", move |progress| {
            progress.stage("Downloading the speech model");
            let result = model.download(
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
        self.wants_speech_model.is_some()
    }

    /// The user said not now.
    pub fn decline_speech_model(&mut self) {
        self.wants_speech_model = None;
    }
}
