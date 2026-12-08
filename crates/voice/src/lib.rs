//! Text to speech on the device: English text into phoneme letters
//! ([`text`]), and those letters into sound by the Kokoro voice model.
//!
//! Everything runs on Cutlass's own engine (`cutlass-ml`) from the files
//! the authors publish; nothing is sent anywhere.

#![forbid(unsafe_code)]

pub mod text;

pub use text::{Accent, Phonemizer};
