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
        })
    }
}

impl std::error::Error for HearError {}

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
    hear_or_silence(recognizer, source, clip)?.ok_or(HearError::Sound(PrepareError::NoAudio))
}

/// [`hear`], with `None` for a clip whose file has no sound in it: that
/// clip was heard, and says nothing. Any other miss is a clip that may
/// have words and could not be heard.
///
/// # Errors
///
/// As [`hear`].
pub fn hear_or_silence(
    recognizer: &dyn Recognizer,
    source: &mut dyn PcmSource,
    clip: &HeardClip,
) -> Result<Option<WordColumns>, HearError> {
    let pcm = match source.read(&clip.range) {
        Ok(pcm) => pcm,
        Err(PrepareError::NoAudio) => return Ok(None),
        Err(error) => return Err(HearError::Sound(error)),
    };
    words_of(recognizer, pcm, clip).map(Some)
}

/// The words in `pcm`, the sound of `clip`, on the timeline clock.
///
/// # Errors
///
/// As [`hear`].
pub fn words_of(
    recognizer: &dyn Recognizer,
    pcm: Pcm,
    clip: &HeardClip,
) -> Result<WordColumns, HearError> {
    let pcm = fit(pcm, recognizer.sample_rate()).map_err(HearError::Sound)?;
    let utterances = recognizer.recognize(&pcm).map_err(HearError::Recognize)?;
    let words = columns(&utterances).map_err(|_| HearError::Clock)?;
    words_on_timeline(words, clip).map_err(HearError::Clip)
}

/// The words of `sound` on its clip's clock, each of its parts read by
/// `read`, which is told which part by its place among them. A part with no
/// sound or no words in it says nothing.
///
/// # Errors
///
/// As [`hear`], when a part could not be heard or none of them has words.
pub fn hear_sound(
    recognizer: &dyn Recognizer,
    sound: &HeardSound,
    read: &mut dyn FnMut(usize, &HeardClip) -> Result<Pcm, PrepareError>,
) -> Result<WordColumns, HearError> {
    let mut heard = Vec::new();
    let mut silent = true;
    for (at, part) in sound.parts.iter().enumerate() {
        let pcm = match read(at, part) {
            Ok(pcm) => pcm,
            Err(PrepareError::NoAudio) => continue,
            Err(error) => return Err(HearError::Sound(error)),
        };
        silent = false;
        match words_of(recognizer, pcm, part) {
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
