//! The recognizer and the job that writes words onto the draft.
//!
//! The recognizer sees PCM. It does not open a file. [`PcmSource`] is that
//! boundary: the file reader is the first source, and `container` plus
//! `decode` replace it when they can return PCM for a range.
//!
//! Speech stays local. [`ParakeetUnified`] is that path: log-mel frames, a
//! FastConformer on `cutlass-ml`, then RNN-T. The transcript keeps
//! punctuation and capitals. It runs on the CPU, with the encoder's
//! weights as bytes unless a caller asks for floats ([`Precision`]).
//! [`Parakeet`] is the CTC checkpoint on the same encoder.
//! [`LocalRecognizer`] is the small head the job tests use. The weights are
//! read by this crate's own code: safetensors for those two, and the
//! PyTorch checkpoint inside the `.nemo` archive for the unified model. A remote submit-and-query recognizer is another implementor
//! of [`Recognizer`] and is not built while that switch is off.

#![forbid(unsafe_code)]

mod angles;
mod captions;
mod checkpoint;
mod conformer;
mod conformer_gpu;
mod cuts;
mod features;
mod file;
mod job;
mod lines;
mod model;
mod onset;
mod packed;
mod parakeet;
mod prepare;
mod search;
mod timestamp;
mod unified;
mod whisper;

/// Set in a tagged run, the tests that need the real speech weights fail
/// when the weights are missing instead of skipping.
pub const REQUIRE_SPEECH_MODEL: &str = "CUTLASS_REQUIRE_SPEECH_MODEL";

/// Called by a real-weights test that found `what` missing, before it
/// skips: in a tagged run ([`REQUIRE_SPEECH_MODEL`]) it fails instead.
///
/// # Panics
///
/// When [`REQUIRE_SPEECH_MODEL`] is set.
pub fn weights_missing(what: &str) {
    assert!(
        std::env::var_os(REQUIRE_SPEECH_MODEL).is_none(),
        "{REQUIRE_SPEECH_MODEL} is set and {what} is missing"
    );
}
mod words;

pub use angles::{HeardSound, heard_sound, run_on, words_of_parts};
pub use captions::{
    HeardClip, HeardMiss, caption_requests, caption_row, caption_source, heard_clip, lines_on_clip,
    recaption_requests, rerun_requests, words_on_timeline,
};
pub use cutlass_ml::Precision;
pub use cuts::{HeardCuts, cut_caption_requests, heard_cuts};
pub use file::FileSource;
pub use job::{Job, JobError};
pub use lines::{
    HeardLine, LINE_LETTERS, LINE_PAUSE_MS, LINE_SHORTEST_MS, LINE_WORDS, heard_lines,
};
pub use model::{AcousticModel, AcousticWeights, LocalRecognizer, ModelError};
pub use parakeet::Parakeet;
pub use prepare::{Pcm, PcmSource, PrepareError, fit};
pub use unified::{ParakeetUnified, Stages};
pub use whisper::{
    ENCODED_WINDOW, EncoderDifference, FastEncoder, MEL_WINDOW, Whisper, WhisperStages,
};
pub use words::{RecognizedWord, Utterance, WordError, columns};

/// The speech setting. Remote recognition stays unwired.
pub const SPEECH_LOCAL: &str = "local";

/// PCM in, utterances out. The sample rate is the rate [`fit`] must produce.
pub trait Recognizer: Send + Sync {
    fn sample_rate(&self) -> u32;

    fn recognize(&self, pcm: &Pcm) -> Result<Vec<Utterance>, RecognizeError>;

    /// [`Self::recognize`], given up with [`RecognizeError::Stopped`] once
    /// `stop` answers true. A model that hears a long sound a window at a
    /// time asks before each window; this default asks only at the start.
    ///
    /// # Errors
    ///
    /// As [`Self::recognize`], and [`RecognizeError::Stopped`].
    fn recognize_until(
        &self,
        pcm: &Pcm,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<Utterance>, RecognizeError> {
        if stop() {
            return Err(RecognizeError::Stopped);
        }
        self.recognize(pcm)
    }
}

/// Why recognition did not produce words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecognizeError {
    /// `pcm` is not at the rate this recognizer accepts.
    SampleRate { expected: u32, actual: u32 },
    /// A word clock is negative or runs backwards.
    WordTime,
    /// The acoustic model failed.
    Model,
    /// Token search failed.
    Search,
    /// It was asked to stop before it was done.
    Stopped,
}
