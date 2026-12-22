//! Speech on a device, shared by the desktop and the phones: the speech
//! model's download and its packed file ([`model`]), a clip's sound read
//! through the engine ([`MediaSource`]), and a clip heard into words on
//! the timeline's clock ([`hear`]). [`hear_recording`] hears a clip for
//! lining it up with another by its sound.
//!
//! The recognizer itself is `cutlass-transcription`'s; the caption clips
//! the words become are its `caption_requests`. This crate is the part
//! each app would otherwise write again.

#![forbid(unsafe_code)]

#[cfg(target_vendor = "apple")]
pub mod coreml;
pub mod fast;
mod hear;
mod languages;
pub mod model;
mod sound;
mod sync;

pub use hear::{HearError, hear, hear_or_silence, miss_message, same_sound, words_of};
pub use languages::WHISPER_LANGUAGES;
pub use sound::MediaSource;
pub use sync::hear_recording;
