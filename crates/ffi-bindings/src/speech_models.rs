//! The speech model captions are heard with, chosen on the phone as on the
//! desktop: Parakeet (English) or Whisper (about a hundred languages),
//! each downloaded after its own question, the choice kept in the Cutlass
//! folder's settings file.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cutlass_ffi::{Home, SegmentId};

use crate::{Editor, EditorError, SpeechProgress, SpeechStage, open_home, settings_home};

/// A language a model hears.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct SpeechLanguage {
    pub code: String,
    pub name: String,
}

/// A speech model as the picker shows it.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct SpeechModelCard {
    pub id: String,
    pub name: String,
    pub short: String,
    pub note: String,
    pub license: String,
    pub bytes: u64,
    /// One means it hears only that language.
    pub languages: Vec<SpeechLanguage>,
    /// It is on this phone.
    pub ready: bool,
    /// What to ask before it downloads.
    pub question: String,
    /// What to ask before its faster encoder downloads, when it is here
    /// without it and the user has not turned that down; empty otherwise.
    pub speedup: String,
}

/// The model captions are heard with, and the language: empty for the
/// model to tell.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct SpeechChoice {
    pub model: String,
    pub language: String,
}

/// Every speech model in the Cutlass folder at `root`, the default first.
#[uniffi::export]
#[must_use]
pub fn speech_models(root: String) -> Vec<SpeechModelCard> {
    let Ok(home) = Home::at(root) else {
        return Vec::new();
    };
    cutlass_ffi::speech_models(&home)
        .into_iter()
        .map(|model| SpeechModelCard {
            id: model.id,
            name: model.name,
            short: model.short,
            note: model.note,
            license: model.license,
            bytes: model.bytes,
            languages: model
                .languages
                .into_iter()
                .map(|(code, name)| SpeechLanguage { code, name })
                .collect(),
            ready: model.ready,
            question: model.question,
            speedup: model.speedup,
        })
        .collect()
}

/// The speech model and language the settings in `root` choose.
#[uniffi::export]
#[must_use]
pub fn speech_choice(root: String) -> SpeechChoice {
    let (model, language) = Home::at(root).map_or_else(
        |_| (cutlass_ffi::DEFAULT_SPEECH_MODEL.to_owned(), String::new()),
        |home| cutlass_ffi::speech_choice(&home),
    );
    SpeechChoice { model, language }
}

/// Keep `choice` in the settings in `root`.
#[uniffi::export]
pub fn set_speech_choice(root: String, choice: SpeechChoice) -> Result<(), EditorError> {
    let home = settings_home(&root)?;
    cutlass_ffi::set_speech_choice(&home, &choice.model, &choice.language)?;
    Ok(())
}

/// The user said Not now to speech model `model`'s faster encoder in the
/// Cutlass folder at `root`: it is not offered again.
#[uniffi::export]
pub fn decline_speech_speedup(root: String, model: String) -> Result<(), EditorError> {
    let home = settings_home(&root)?;
    cutlass_ffi::decline_speech_speedup(&home, &model)?;
    Ok(())
}

/// Download speech model `model` into the Cutlass folder at `root`, and
/// prepare it when it is Parakeet. Slow; call it off the main thread.
/// Stopped, it keeps what came in for the next try.
#[uniffi::export]
pub fn download_speech_model_of(
    root: String,
    model: String,
    progress: Arc<dyn SpeechProgress>,
) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    let stop = AtomicBool::new(false);
    progress.stage(SpeechStage::Downloading);
    cutlass_ffi::download_speech_model_of(
        &home,
        &model,
        &|| stop.load(Ordering::Relaxed),
        &|done| {
            if !progress.fraction(done) {
                stop.store(true, Ordering::Relaxed);
            }
        },
        &|| progress.stage(SpeechStage::Preparing),
    )?;
    Ok(())
}

#[uniffi::export]
impl Editor {
    /// Hear clip `clip_id` with speech model `model` in `language` (empty
    /// for the model to tell) and place its words as caption clips, which
    /// record the model and the language heard: one undo step. Slow: call
    /// it off the main thread. The model is let go afterwards.
    pub fn transcribe_with(
        &self,
        clip_id: String,
        model: String,
        language: String,
        progress: Arc<dyn SpeechProgress>,
    ) -> Result<(), EditorError> {
        let segment = SegmentId::new(clip_id);
        let hearing = self.run(move |host| host.hearing(&segment))??;
        progress.stage(SpeechStage::Loading);
        let speech = cutlass_ffi::load_speech(&self.home, &model, &language, &|| {
            progress.stage(SpeechStage::ReadyingOnDevice);
        })?;
        progress.stage(SpeechStage::Listening);
        let words = hearing.hear(&speech);
        let heard = speech.heard_by();
        drop(speech);
        let words = words?;
        self.run(move |host| host.land_caption_by(&hearing, words, &heard))??;
        Ok(())
    }
}
