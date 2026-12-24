//! Turns decoded PCM into samples the mix can add.
//!
//! A surround clip is folded into stereo by [`downmix`]. Each clip is resampled to the mix rate the caller chooses. Speed goes
//! through [`stretch`]: keeping pitch uses overlap-add, and letting the
//! pitch follow the speed is a resample. Both take a whole buffer; a clip
//! mixed a window at a time goes through a [`Stream`], which joins its
//! windows. Fades are per clip: a window of a
//! clip is faded by where it sits in that clip. The limiter runs on the
//! mixed buffer; [`Limiter`] is the true-peak one an export masters with.
//!
//! [`fill_channel`] plays one side of a stereo clip in both ears.
//!
//! [`Voice`] changes a voice with plain signal steps, a window at a time.
//!
//! [`Meter`] measures a mix's loudness and peaks.
//!
//! [`match_sound`] lines two recordings of the same moment up by their sound.
//!
//! [`voice`] takes noise out of speech with DeepFilterNet3 on
//! `cutlass-ml`, for Reduce noise, Enhance voice and Isolate voice.
//!
//! Volume keyframes, mute, and the output device stay in the engine and
//! the player. This crate does not open a file.

#![forbid(unsafe_code)]

mod buffer;
pub mod clean;
mod downmix;
mod fade;
mod fill;
mod limit;
mod meter;
mod resample;
mod stream;
mod stretch;
mod sync;
mod voice;

pub use downmix::{downmix, downmix_into};
pub use fade::{FadeCurve, FadeSpan, fade, fade_window};
pub use fill::{Ear, fill_channel};
pub use limit::{LOSSY_HEADROOM_DB, Limiter, MAX_CEILING_DB, MIN_CEILING_DB, limit, lossy_ceiling};
pub use meter::{Levels, Meter, channel_weight};
pub use resample::resample;
pub use stream::{Reach, Stream, StreamWindow, reach};
pub use stretch::stretch;
pub use sync::{Listener, NoMatch, Recording, Sketch, SoundMatch, SoundScreen, match_sound};
pub use voice::{
    VOICE_CHARACTERS, VOICE_FILTERS, VOICE_LEAD_SECONDS, Voice, VoicePreset, voice_preset,
};

use std::fmt;

/// A PCM buffer this crate will not process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The sample rate was zero.
    Rate,
    /// Playback speed was not finite and greater than zero.
    Speed,
    /// A fade duration, a window's start, or its clip's length was negative,
    /// or the curve number is not 0 through 4.
    Fade,
    /// The output frame count does not fit in a PCM buffer.
    TooLong,
    /// A sample was NaN or infinite.
    NonFinite,
    /// The interleaved length does not match the channel count.
    Layout,
    /// A limiter ceiling or a loudness is not a level this crate takes.
    Level,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Rate => "sample rate is zero",
            Self::Speed => "speed must be finite and positive",
            Self::Fade => "fade duration or curve is not usable",
            Self::TooLong => "audio buffer is too long",
            Self::NonFinite => "non-finite sample",
            Self::Layout => "pcm layout does not match its samples",
            Self::Level => "the ceiling or loudness is out of range",
        };
        formatter.write_str(text)
    }
}

impl std::error::Error for Error {}
