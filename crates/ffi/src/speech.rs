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
use cutlass_session::SegmentId;
use cutlass_speech::MediaSource;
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
    let dir = cutlass_speech::model::folder(&home.models());
    if !cutlass_speech::model::has_model(&dir) {
        return Err(refused("the speech model is not on this phone"));
    }
    cutlass_speech::model::load(&dir, true)
        .map_err(|_| refused("the speech model could not be loaded"))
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
        let now = heard_clip(self, &hearing.clip.source_id)?;
        if !cutlass_speech::same_sound(&hearing.clip, &now) {
            return Err(refused("the clip changed while it was heard"));
        }
        let mut fresh = media::fresh_ids(self.draft());
        // Captions are set in the first face, as a new title is.
        let face = self.faces.name().to_owned();
        // The phone hears with Parakeet, which hears English only.
        let parakeet = &cutlass_speech::model::PARAKEET;
        let heard = cutlass_session::HeardBy {
            model: parakeet.id.to_owned(),
            language: parakeet
                .languages
                .first()
                .map(|(code, _)| (*code).to_owned())
                .unwrap_or_default(),
        };
        let requests = cutlass_transcription::caption_requests(
            self.draft(),
            &now,
            words,
            &face,
            &heard,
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
