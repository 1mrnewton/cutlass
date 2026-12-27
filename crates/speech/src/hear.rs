//! A clip heard: its sound read, recognized, and the words put on the
//! timeline's clock.

use cutlass_model::WordColumns;
use cutlass_transcription::{
    HeardClip, HeardMiss, HeardSound, Pcm, PcmSource, PrepareError, RecognizeError, Recognizer,
    columns, fit, words_of_parts, words_on_timeline,
};

/// Why a clip could not be heard, with the words the user sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HearError {
    /// The clip's sound could not be read.
    Sound(PrepareError),
    /// The speech model did not hear it.
    Recognize(RecognizeError),
    /// The words do not fit the clip, or the clip is not one to hear.
    Clip(HeardMiss),
    /// A word's clock is not one the draft can store.
    Clock,
    /// It was asked to stop before the clip was heard.
    Stopped,
}

impl std::fmt::Display for HearError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Sound(PrepareError::Open) => "the clip has no sound to hear",
            Self::Sound(PrepareError::Decode) => "the clip's sound could not be read",
            Self::Sound(_) => "the clip has no sound",
            Self::Recognize(RecognizeError::Model | RecognizeError::Search) => {
                "the speech model could not hear the clip"
            }
            Self::Recognize(RecognizeError::SampleRate { .. } | RecognizeError::WordTime) => {
                "the clip has no sound"
            }
            Self::Clip(miss) => miss_message(*miss),
            Self::Clock => "a word clock does not fit the clip",
            Self::Stopped | Self::Recognize(RecognizeError::Stopped) => {
                "stopped before the clip was heard"
            }
        })
    }
}

impl std::error::Error for HearError {}

impl From<PrepareError> for HearError {
    fn from(error: PrepareError) -> Self {
        match error {
            PrepareError::Stopped => Self::Stopped,
            error => Self::Sound(error),
        }
    }
}

impl From<RecognizeError> for HearError {
    fn from(error: RecognizeError) -> Self {
        match error {
            RecognizeError::Stopped => Self::Stopped,
            error => Self::Recognize(error),
        }
    }
}

/// The words for a [`HeardMiss`].
#[must_use]
pub fn miss_message(miss: HeardMiss) -> &'static str {
    match miss {
        HeardMiss::UnknownSegment => "the clip is not on the timeline",
        HeardMiss::NotHeard => "a transcript belongs on a picture or a sound",
        HeardMiss::NoSound => "the clip has no sound",
        HeardMiss::NothingHeard => "nothing was heard",
        HeardMiss::BadClock => "a word clock does not fit the clip",
        HeardMiss::NoSource => "this caption was not heard from a clip on the timeline",
        HeardMiss::NotCaption => "that clip is not a caption",
    }
}

/// The words of `clip`, read from `source`, on the timeline clock.
///
/// # Errors
///
/// [`HearError`] says why; a clip whose file has no sound in it is
/// [`HearError::Sound`] with [`PrepareError::NoAudio`].
pub fn hear(
    recognizer: &dyn Recognizer,
    source: &mut dyn PcmSource,
    clip: &HeardClip,
) -> Result<WordColumns, HearError> {
    hear_until(recognizer, source, clip, &|| false)
}

/// [`hear`], given up once `stop` answers true. It is asked before each
/// window of the sound is read, and before each is heard: 30 s of it at
/// most.
///
/// # Errors
///
/// As [`hear`], and [`HearError::Stopped`].
pub fn hear_until(
    recognizer: &dyn Recognizer,
    source: &mut dyn PcmSource,
    clip: &HeardClip,
    stop: &dyn Fn() -> bool,
) -> Result<WordColumns, HearError> {
    hear_or_silence(recognizer, source, clip, stop)?.ok_or(HearError::Sound(PrepareError::NoAudio))
}

/// [`hear_until`], with `None` for a clip whose file has no sound in it: that
/// clip was heard, and says nothing. Any other miss is a clip that may
/// have words and could not be heard.
///
/// # Errors
///
/// As [`hear_until`].
pub fn hear_or_silence(
    recognizer: &dyn Recognizer,
    source: &mut dyn PcmSource,
    clip: &HeardClip,
    stop: &dyn Fn() -> bool,
) -> Result<Option<WordColumns>, HearError> {
    let pcm = match source.read_until(&clip.range, stop) {
        Ok(pcm) => pcm,
        Err(PrepareError::NoAudio) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    words_of(recognizer, pcm, clip, stop).map(Some)
}

/// The words in `pcm`, the sound of `clip`, on the timeline clock.
///
/// # Errors
///
/// As [`hear_until`].
pub fn words_of(
    recognizer: &dyn Recognizer,
    pcm: Pcm,
    clip: &HeardClip,
    stop: &dyn Fn() -> bool,
) -> Result<WordColumns, HearError> {
    let pcm = fit(pcm, recognizer.sample_rate()).map_err(HearError::Sound)?;
    let utterances = recognizer.recognize_until(&pcm, stop)?;
    let words = columns(&utterances).map_err(|_| HearError::Clock)?;
    words_on_timeline(words, clip).map_err(HearError::Clip)
}

/// The words of `sound` on its clip's clock, each of its parts read by
/// `read`, which is told which part by its place among them. A part with no
/// sound or no words in it says nothing. It is given up once `stop` answers
/// true, asked before each part and as in [`words_of`].
///
/// # Errors
///
/// As [`hear_until`], when a part could not be heard or none of them has
/// words.
pub fn hear_sound(
    recognizer: &dyn Recognizer,
    sound: &HeardSound,
    read: &mut dyn FnMut(usize, &HeardClip) -> Result<Pcm, PrepareError>,
    stop: &dyn Fn() -> bool,
) -> Result<WordColumns, HearError> {
    let mut heard = Vec::new();
    let mut silent = true;
    for (at, part) in sound.parts.iter().enumerate() {
        if stop() {
            return Err(HearError::Stopped);
        }
        let pcm = match read(at, part) {
            Ok(pcm) => pcm,
            Err(PrepareError::NoAudio) => continue,
            Err(error) => return Err(error.into()),
        };
        silent = false;
        match words_of(recognizer, pcm, part, stop) {
            Ok(words) => heard.push((at, words)),
            Err(HearError::Clip(HeardMiss::NothingHeard)) => {}
            Err(error) => return Err(error),
        }
    }
    if silent {
        return Err(HearError::Sound(PrepareError::NoAudio));
    }
    if heard.is_empty() {
        return Err(HearError::Clip(HeardMiss::NothingHeard));
    }
    Ok(words_of_parts(sound, heard))
}

/// `now` is the clip `before` was heard from and it still plays the same
/// sound for the same length, so the words heard still line up with it.
#[must_use]
pub fn same_sound(before: &HeardClip, now: &HeardClip) -> bool {
    now.range == before.range
        && now.target.duration == before.target.duration
        && now.reverse == before.reverse
        && now.path == before.path
}

/// [`same_sound`] for all a clip plays: a multi-camera clip still hears the
/// same angle, from the same files, at the same moments of the clip.
#[must_use]
pub fn same_sounds(before: &HeardSound, now: &HeardSound) -> bool {
    let into =
        |sound: &HeardSound, part: &HeardClip| part.target.start.0 - sound.clip.target.start.0;
    same_sound(&before.clip, &now.clip)
        && before.parts.len() == now.parts.len()
        && before
            .parts
            .iter()
            .zip(&now.parts)
            .all(|(a, b)| same_sound(a, b) && into(before, a) == into(now, b))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use cutlass_model::{Draft, MaterialAudio, Segment, SegmentId, TimeRange, Track, TrackType};
    use cutlass_transcription::{RecognizedWord, Utterance};

    use super::*;

    /// A sound read, and heard, in five windows each.
    #[derive(Default)]
    struct Windows(AtomicUsize);

    impl PcmSource for Windows {
        fn read(&mut self, range: &TimeRange) -> Result<Pcm, PrepareError> {
            self.read_until(range, &|| false)
        }

        fn read_until(
            &mut self,
            _: &TimeRange,
            stop: &dyn Fn() -> bool,
        ) -> Result<Pcm, PrepareError> {
            for _ in 0..5 {
                if stop() {
                    return Err(PrepareError::Stopped);
                }
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            Ok(Pcm {
                sample_rate: 16_000,
                samples: vec![0.0; 16_000],
            })
        }
    }

    impl Recognizer for Windows {
        fn sample_rate(&self) -> u32 {
            16_000
        }

        fn recognize(&self, pcm: &Pcm) -> Result<Vec<Utterance>, RecognizeError> {
            self.recognize_until(pcm, &|| false)
        }

        fn recognize_until(
            &self,
            _: &Pcm,
            stop: &dyn Fn() -> bool,
        ) -> Result<Vec<Utterance>, RecognizeError> {
            for _ in 0..5 {
                if stop() {
                    return Err(RecognizeError::Stopped);
                }
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            Ok(vec![Utterance {
                words: vec![RecognizedWord {
                    text: "hello".to_owned(),
                    start_ms: 0,
                    end_ms: 400,
                }],
            }])
        }
    }

    fn clip() -> HeardClip {
        let mut draft = Draft::empty("draft");
        draft.materials.audios.push(MaterialAudio {
            id: "talk".into(),
            path: "talk.wav".to_owned(),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("sound");
        track.kind = TrackType::Audio;
        track
            .segments
            .push(Segment::new("talk", "talk", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(track);
        cutlass_transcription::heard_clip(&draft, &SegmentId::new("talk")).unwrap()
    }

    #[test]
    fn hearing_stops_while_the_sound_is_read_and_while_it_is_heard() {
        let clip = clip();
        // Windows read and heard before a stop asked for at the `at`th
        // question.
        let stopped = |at: usize| {
            let (model, mut sound) = (Windows::default(), Windows::default());
            let asked = Cell::new(0);
            let heard = hear_until(&model, &mut sound, &clip, &|| {
                asked.set(asked.get() + 1);
                asked.get() > at
            });
            let count = |windows: &Windows| windows.0.load(Ordering::SeqCst);
            (heard.map(|words| words.text), count(&sound), count(&model))
        };
        assert_eq!(stopped(0), (Err(HearError::Stopped), 0, 0));
        assert_eq!(stopped(2), (Err(HearError::Stopped), 2, 0));
        assert_eq!(stopped(8), (Err(HearError::Stopped), 5, 3));
        assert_eq!(stopped(99), (Ok(vec!["hello".to_owned()]), 5, 5));
    }
}
