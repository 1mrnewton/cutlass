//! Captions heard from a clip, on the phone.
//!
//! The work is split in three so the editor is never held while the model
//! listens: [`PhoneHost::hearing`] reads what to hear on the editor's
//! thread, [`PhoneHearing::hear`] listens on any thread, and
//! [`PhoneHost::land_caption`] places the words back on the editor's
//! thread, unless the clip changed meanwhile. The model's download, its
//! packed file and the clearing of the 2.5 GB download are
//! `cutlass-speech`'s, the same as the desktop's.

use std::path::{Path, PathBuf};

use cutlass_engine::ReaderFactory;
use cutlass_model::WordColumns;
use cutlass_session::HeardBy;
use cutlass_session::SegmentId;
use cutlass_speech::MediaSource;
use cutlass_speech::model::{Speech, SpeechModel};
use cutlass_storage::Home;
use cutlass_transcription::{HeardClip, ParakeetUnified, Recognizer};

use crate::{FfiError, PhoneHost, clip, media};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

/// What the user is asked before the speech model downloads.
pub const SPEECH_MODEL_QUESTION: &str = cutlass_speech::model::QUESTION;

/// The speech model is on this phone, downloaded or packed.
#[must_use]
pub fn speech_model_ready(home: &Home) -> bool {
    cutlass_speech::model::has_model(&cutlass_speech::model::folder(&home.models()))
}

/// Download the speech model into the phone's `Models` folder and pack it.
/// `cancelled`, `fraction` and `packing` are as
/// [`cutlass_speech::model::download`]'s; a stopped download keeps its
/// pieces for the next one.
///
/// # Errors
///
/// [`FfiError::Refused`] with why it stopped or failed.
pub fn download_speech_model(
    home: &Home,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
    packing: &dyn Fn(),
) -> Result<(), FfiError> {
    cutlass_speech::model::download(&home.models(), cancelled, fraction, packing).map_err(refused)
}

/// Load the speech model from the phone's `Models` folder, packing it
/// first when only the download is there.
///
/// # Errors
///
/// [`FfiError::Refused`] when it is not on the phone or does not load.
pub fn load_speech_model(home: &Home) -> Result<ParakeetUnified, FfiError> {
    // A load packs Parakeet when only its download is there, and asks
    // first whether the phone has the room.
    crate::home::measure_free_room();
    let dir = cutlass_speech::model::folder(&home.models());
    if !cutlass_speech::model::has_model(&dir) {
        return Err(refused("the speech model is not on this phone"));
    }
    cutlass_speech::model::load(&dir, true)
        .map_err(|_| refused("the speech model could not be loaded"))
}

/// The model captions are heard with until another is chosen.
pub const DEFAULT_SPEECH_MODEL: &str = cutlass_speech::model::PARAKEET.id;

/// A speech model in the catalogue, as the phone's picker shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneSpeechModel {
    pub id: String,
    pub name: String,
    /// Its name where there is little room.
    pub short: String,
    /// What it is good at, in a few words.
    pub note: String,
    pub license: String,
    /// Bytes to download.
    pub bytes: u64,
    /// The languages it hears, by code and name; one means it hears only
    /// that.
    pub languages: Vec<(String, String)>,
    /// It is on this phone, so it needs no download.
    pub ready: bool,
    /// What the user is asked before it downloads.
    pub question: String,
    /// When it is here without its faster encoder and the user has not
    /// turned that down: what to ask before the encoder downloads (the
    /// model's own download brings it). Empty otherwise.
    pub speedup: String,
}

fn model_of(id: &str) -> Result<&'static SpeechModel, FfiError> {
    cutlass_speech::model::find(id).ok_or_else(|| refused(format!("there is no speech model {id}")))
}

/// Every speech model, the default first, and whether each is on the
/// phone.
#[must_use]
pub fn speech_models(home: &Home) -> Vec<PhoneSpeechModel> {
    cutlass_speech::model::MODELS
        .iter()
        .map(|model| PhoneSpeechModel {
            id: model.id.to_owned(),
            name: model.name.to_owned(),
            short: model.short.to_owned(),
            note: model.note.to_owned(),
            license: model.license.to_owned(),
            bytes: model.bytes(),
            languages: model
                .languages
                .iter()
                .map(|(code, name)| ((*code).to_owned(), (*name).to_owned()))
                .collect(),
            ready: model.present(&model.folder(&home.models())),
            question: model.question(),
            speedup: model
                .speedup(&model.folder(&home.models()))
                .map(|bytes| model.speedup_question(bytes))
                .unwrap_or_default(),
        })
        .collect()
}

/// The user turned speech model `id`'s faster encoder down: it is not
/// offered again ([`cutlass_speech::model::SpeechModel::decline_speedup`]).
///
/// # Errors
///
/// [`FfiError::Refused`] for a model id not in the catalogue.
pub fn decline_speech_speedup(home: &Home, id: &str) -> Result<(), FfiError> {
    let model = model_of(id)?;
    model.decline_speedup(&model.folder(&home.models()));
    Ok(())
}

/// The speech model and language captions are heard with, as the
/// settings file in the Cutlass folder names them, the desktop's
/// `speech` settings: the model's id, and the language's code, empty for
/// the model to tell. A choice a model cannot take falls back as on the
/// desktop.
#[must_use]
pub fn speech_choice(home: &Home) -> (String, String) {
    let settings = cutlass_settings::load(&home.settings_file())
        .map(|loaded| loaded.settings)
        .unwrap_or_default();
    let (model, language) =
        cutlass_speech::model::choice(&settings.speech.model, &settings.speech.language);
    (model.id.to_owned(), language.unwrap_or_default())
}

/// Keep `model` and `language` (empty for the model to tell) as the
/// speech choice in the Cutlass folder's settings file. The file's other
/// settings stay.
///
/// # Errors
///
/// [`FfiError::Refused`] for a model not in the catalogue, a language it
/// does not hear, or a settings file that cannot be written.
pub fn set_speech_choice(home: &Home, model: &str, language: &str) -> Result<(), FfiError> {
    let found = model_of(model)?;
    if !language.is_empty() && !found.hears(language) {
        return Err(refused(format!(
            "{} does not hear the language {language}",
            found.name
        )));
    }
    let path = home.settings_file();
    let (generation, mut settings) = match cutlass_settings::load(&path) {
        Ok(loaded) => (loaded.generation, loaded.settings),
        Err(cutlass_settings::SettingsError::Missing { .. }) => {
            (0, cutlass_settings::Settings::default())
        }
        Err(error) => return Err(refused(format!("the settings do not read: {error}"))),
    };
    found.id.clone_into(&mut settings.speech.model);
    language.clone_into(&mut settings.speech.language);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| refused(format!("the settings were not saved: {error}")))?;
    }
    cutlass_settings::save(&path, generation, &settings)
        .map(drop)
        .map_err(|error| refused(format!("the settings were not saved: {error}")))
}

/// Download speech model `id` into the phone's `Models` folder, packed
/// when it is Parakeet; as [`download_speech_model`].
///
/// # Errors
///
/// [`FfiError::Refused`] with why it stopped or failed.
pub fn download_speech_model_of(
    home: &Home,
    id: &str,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
    packing: &dyn Fn(),
) -> Result<(), FfiError> {
    crate::home::measure_free_room();
    model_of(id)?
        .download(&home.models(), cancelled, fraction, packing)
        .map_err(refused)
}

/// Load speech model `id` from the phone's `Models` folder, to hear
/// `language` (empty for the model to tell). `first_time` is called when
/// this phone readies the model for itself before its first use, a wait
/// of 15 to 50 s ([`cutlass_speech::model::SpeechModel::load_telling`]).
///
/// # Errors
///
/// [`FfiError::Refused`] when it is not on the phone or does not load.
pub fn load_speech(
    home: &Home,
    id: &str,
    language: &str,
    first_time: &dyn Fn(),
) -> Result<Speech, FfiError> {
    crate::home::measure_free_room();
    let model = model_of(id)?;
    let dir = model.folder(&home.models());
    if !model.present(&dir) {
        return Err(refused(format!("{} is not on this phone", model.name)));
    }
    let mut speech = model
        .load_telling(&dir, true, first_time)
        .map_err(|_| refused("the speech model could not be loaded"))?;
    speech.set_language(Some(language).filter(|code| !code.is_empty()));
    Ok(speech)
}

/// A clip to hear: its sound file and how it maps onto the timeline.
pub struct PhoneHearing {
    clip: HeardClip,
    file: PathBuf,
    readers: ReaderFactory,
}

impl PhoneHearing {
    /// The words of the clip on the timeline's clock. Slow: run it off the
    /// editor's thread.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why the clip could not be heard.
    pub fn hear(&self, recognizer: &dyn Recognizer) -> Result<WordColumns, FfiError> {
        let mut source = MediaSource::new(&self.readers, &self.file);
        cutlass_speech::hear(recognizer, &mut source, &self.clip)
            .map_err(|error| refused(error.to_string()))
    }

    /// The file the clip's sound is read from.
    #[must_use]
    pub fn file(&self) -> &Path {
        &self.file
    }
}

fn heard_clip(host: &PhoneHost, segment_id: &SegmentId) -> Result<HeardClip, FfiError> {
    cutlass_transcription::heard_clip(host.draft(), segment_id)
        .map_err(|miss| refused(cutlass_speech::miss_message(miss)))
}

impl PhoneHost {
    /// What hearing the clip `segment_id` needs. A locked clip, or one with
    /// no sound to hear, is refused.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why.
    pub fn hearing(&self, segment_id: &SegmentId) -> Result<PhoneHearing, FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        let clip = heard_clip(self, segment_id)?;
        let file = self.media_file(&clip.path)?;
        Ok(PhoneHearing {
            clip,
            file,
            readers: self.preview.readers().clone(),
        })
    }

    /// Place `words`, heard from `hearing`, as caption clips lined up with
    /// it: one undo step. Refused when the clip changed while it was heard.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why; the draft is unchanged.
    pub fn land_caption(
        &mut self,
        hearing: &PhoneHearing,
        words: WordColumns,
    ) -> Result<(), FfiError> {
        // Heard with Parakeet, which hears English only.
        let parakeet = &cutlass_speech::model::PARAKEET;
        let heard = HeardBy {
            model: parakeet.id.to_owned(),
            language: parakeet
                .languages
                .first()
                .map(|(code, _)| (*code).to_owned())
                .unwrap_or_default(),
        };
        self.land_caption_by(hearing, words, &heard)
    }

    /// [`Self::land_caption`] for words `heard` by a model and language
    /// the captions record, so Re-run captions hears with the same.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why; the draft is unchanged.
    pub fn land_caption_by(
        &mut self,
        hearing: &PhoneHearing,
        words: WordColumns,
        heard: &HeardBy,
    ) -> Result<(), FfiError> {
        let now = heard_clip(self, &hearing.clip.source_id)?;
        if !cutlass_speech::same_sound(&hearing.clip, &now) {
            return Err(refused("the clip changed while it was heard"));
        }
        let mut fresh = media::fresh_ids(self.draft());
        // Captions are set in the first face, as a new title is.
        let face = self.faces.name().to_owned();
        let requests = cutlass_transcription::caption_requests(
            self.draft(),
            &now,
            words,
            &face,
            heard,
            &mut fresh,
        )
        .map_err(|miss| refused(cutlass_speech::miss_message(miss)))?;
        self.apply(self.revision(), &requests)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cutlass_session::{Request, TrackAttribute};
    use cutlass_transcription::{Pcm, RecognizeError, RecognizedWord, Utterance};

    use super::*;
    use crate::tests::{Roots, Temp, tone};

    /// Hears the same three words in whatever it is given.
    struct Three;

    impl Recognizer for Three {
        fn sample_rate(&self) -> u32 {
            16_000
        }

        fn recognize(&self, pcm: &Pcm) -> Result<Vec<Utterance>, RecognizeError> {
            assert_eq!(pcm.sample_rate, 16_000);
            let word = |text: &str, start_ms, end_ms| RecognizedWord {
                text: text.to_owned(),
                start_ms,
                end_ms,
            };
            Ok(vec![Utterance {
                words: vec![
                    word("Hello", 100, 400),
                    word("from", 450, 700),
                    word("Accra.", 750, 1_200),
                ],
            }])
        }
    }

    fn sound_clip(host: &mut PhoneHost, temp: &Temp) -> SegmentId {
        let file = temp.path.join("tone.wav");
        tone(&file, 2);
        let material = host.import(&file).unwrap();
        host.append(&material).unwrap()
    }

    fn caption_texts(host: &PhoneHost) -> Vec<String> {
        host.draft()
            .materials
            .texts
            .iter()
            .map(|text| text.content.clone())
            .collect()
    }

    #[test]
    fn heard_words_land_as_captions_in_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = sound_clip(&mut host, &temp);
        let hearing = host.hearing(&clip).unwrap();
        assert!(hearing.file().is_file());
        // Listening needs nothing from the editor.
        let words = std::thread::spawn(move || {
            let words = hearing.hear(&Three).unwrap();
            (hearing, words)
        });
        let (hearing, words) = words.join().unwrap();
        host.land_caption(&hearing, words).unwrap();
        let texts = caption_texts(&host);
        assert_eq!(texts.join(" "), "Hello from Accra.");
        host.undo().unwrap();
        assert!(caption_texts(&host).is_empty());
    }

    #[test]
    fn a_clip_changed_while_it_was_heard_keeps_the_draft() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = sound_clip(&mut host, &temp);
        let hearing = host.hearing(&clip).unwrap();
        let words = hearing.hear(&Three).unwrap();
        host.set_speed(&clip, 2.0).unwrap();
        let revision = host.revision();
        assert!(matches!(
            host.land_caption(&hearing, words.clone()),
            Err(FfiError::Refused { reason }) if reason == "the clip changed while it was heard"
        ));
        assert_eq!(host.revision(), revision);
        // Gone altogether.
        host.remove(&clip).unwrap();
        assert!(host.land_caption(&hearing, words).is_err());
        assert!(caption_texts(&host).is_empty());
    }

    #[test]
    fn a_locked_clip_or_one_with_no_sound_is_not_heard() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = sound_clip(&mut host, &temp);
        let track_id = host
            .draft()
            .tracks
            .iter()
            .find(|track| track.segments.iter().any(|segment| segment.id == clip))
            .map(|track| track.id.clone())
            .unwrap();
        host.apply(
            host.revision(),
            &[Request::SetTrackAttribute {
                track_id,
                bit: TrackAttribute::LOCK,
                on: true,
            }],
        )
        .unwrap();
        assert!(host.hearing(&clip).is_err());
        assert!(host.hearing(&SegmentId::new("nowhere")).is_err());
    }

    #[test]
    fn the_speech_choice_is_kept_in_the_settings_file_beside_its_other_settings() {
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        let parakeet = cutlass_speech::model::PARAKEET.id;
        let whisper = cutlass_speech::model::WHISPER.id;
        assert_eq!(speech_choice(&home), (parakeet.to_owned(), String::new()));
        let models = speech_models(&home);
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, parakeet);
        assert!(models.iter().all(|model| !model.ready));
        assert!(models[1].languages.len() > 1 && models[1].question.contains("GB"));

        // Another setting in the file stays.
        let settings = cutlass_settings::Settings {
            step_cap: 7,
            ..cutlass_settings::Settings::default()
        };
        cutlass_settings::save(&home.settings_file(), 0, &settings).unwrap();
        set_speech_choice(&home, whisper, "fr").unwrap();
        assert_eq!(speech_choice(&home), (whisper.to_owned(), "fr".to_owned()));
        let kept = cutlass_settings::load(&home.settings_file())
            .unwrap()
            .settings;
        assert_eq!(kept.step_cap, 7);
        assert_eq!(kept.speech.model, whisper);

        assert!(set_speech_choice(&home, parakeet, "fr").is_err());
        assert!(set_speech_choice(&home, "a newer model", "").is_err());
        assert_eq!(speech_choice(&home), (whisper.to_owned(), "fr".to_owned()));
        set_speech_choice(&home, parakeet, "").unwrap();
        assert_eq!(speech_choice(&home), (parakeet.to_owned(), String::new()));
        assert!(matches!(
            load_speech(&home, whisper, "", &|| {}),
            Err(FfiError::Refused { reason }) if reason.contains("is not on this phone")
        ));
    }

    #[test]
    fn settings_that_cannot_be_kept_or_read_are_told_in_words() {
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        let whisper = cutlass_speech::model::WHISPER.id;
        let told = || {
            [
                set_speech_choice(&home, whisper, "").unwrap_err(),
                crate::set_voice_choice(&home, "bf_emma", 1.0).unwrap_err(),
            ]
            .map(|error| match error {
                FfiError::Refused { reason } => reason,
                other => panic!("{other:?}"),
            })
        };
        let file = home.settings_file();

        set_speech_choice(&home, whisper, "").unwrap();
        // A save puts a new file in the old one's place, so it is the folder
        // that can refuse it.
        #[cfg(unix)]
        {
            let folder = file.parent().unwrap();
            let writable = std::fs::metadata(folder).unwrap().permissions();
            let mut locked = writable.clone();
            locked.set_readonly(true);
            std::fs::set_permissions(folder, locked).unwrap();
            let told = told();
            std::fs::set_permissions(folder, writable).unwrap();
            let start = format!(
                "the settings were not saved: could not access {}: ",
                file.display()
            );
            for reason in told {
                assert!(reason.starts_with(&start), "{reason}");
            }
        }

        std::fs::write(&file, "{").unwrap();
        let start = format!(
            "the settings do not read: could not read {}: ",
            file.display()
        );
        for reason in told() {
            assert!(reason.starts_with(&start), "{reason}");
        }
    }

    #[test]
    fn captions_record_the_model_and_language_they_were_heard_with() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = sound_clip(&mut host, &temp);
        let hearing = host.hearing(&clip).unwrap();
        let words = hearing.hear(&Three).unwrap();
        let heard = HeardBy {
            model: cutlass_speech::model::WHISPER.id.to_owned(),
            language: "fr".to_owned(),
        };
        host.land_caption_by(&hearing, words, &heard).unwrap();
        let texts = &host.draft().materials.texts;
        assert!(!texts.is_empty());
        for text in texts {
            assert_eq!(text.speech_model, cutlass_speech::model::WHISPER.id);
        }
    }

    #[test]
    fn no_model_on_the_phone_is_said_plainly() {
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        assert!(!speech_model_ready(&home));
        assert!(matches!(
            load_speech_model(&home),
            Err(FfiError::Refused { reason }) if reason == "the speech model is not on this phone"
        ));
    }
}
