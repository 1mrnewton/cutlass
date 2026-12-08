//! Text to speech on the device: English text into phoneme letters
//! ([`text`]), and those letters into sound by the Kokoro voice model
//! ([`kokoro`]).
//!
//! Everything runs on Cutlass's own engine (`cutlass-ml`) from the files
//! the authors publish; nothing is sent anywhere.

#![forbid(unsafe_code)]

pub mod catalog;
pub mod kokoro;
pub mod make;
pub mod memory;
mod speaker;
pub mod text;
pub mod wav;

use cutlass_ml::MlError;

pub use kokoro::{Kokoro, Noise, RATE, Voice};
pub use make::{FASTEST, SLOWEST, Slot, Stage, Work, make, sample_text, words};
pub use speaker::{Speaker, key};
pub use text::{Accent, Phonemizer, Pieces};

/// Why speech was not made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceError {
    /// The model's files are not what they should be, or the sizes inside
    /// do not agree.
    Model(MlError),
    /// Asked to stop.
    Cancelled,
    /// Nothing to say: no letter Kokoro knows.
    Empty,
    /// More than one pass takes.
    TooLong,
    /// A file could not be read or written.
    Io(String),
}

impl From<MlError> for VoiceError {
    fn from(error: MlError) -> Self {
        Self::Model(error)
    }
}

impl std::fmt::Display for VoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(error) => write!(f, "the voice model could not run ({error:?})"),
            Self::Cancelled => f.write_str("stopped"),
            Self::Empty => f.write_str("there is nothing to say"),
            Self::TooLong => f.write_str("the text is too long for one pass"),
            Self::Io(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for VoiceError {}
