//! MediaCodec decoders and encoders, and the AAudio preview queue.
//!
//! H.264, HEVC, VP9 and AV1 decode, and H.264 and HEVC encode, go through
//! MediaCodec behind [`cutlass_decode::Decoder`] and
//! [`cutlass_encode::Encoder`], the phone's hardware codec first and
//! Android's software codec after it. The phone registers them ahead of the
//! Rust video codecs. AAC decode goes through MediaCodec too, registered
//! after the Rust AAC decoder, for the HE-AAC that one declines. An opener that this phone cannot run returns
//! [`cutlass_decode::CodecError::Unsupported`], and the factory asks the
//! next opener. Off Android every opener declines.
//!
//! [`OutputQueue`] is a shared-mode AAudio stream. Playback calls that safe
//! queue, and a mixer thread streams into it through a [`StreamSink`]. This
//! crate does not mix samples.
//!
//! On Android, [`NativeWindow`] holds the window behind the shell's preview
//! `Surface` and makes the wgpu surface the preview is drawn on.
//!
//! [`total_memory`] is how much memory the phone has.

#![deny(clippy::undocumented_unsafe_blocks)]

mod media;
mod memory;
mod planes;
mod preview;

#[cfg(target_os = "android")]
mod aaudio;
#[cfg(not(target_os = "android"))]
mod off;
#[cfg(target_os = "android")]
mod window;

#[cfg(target_os = "android")]
pub use aaudio::{OutputQueue, StreamSink};
#[cfg(not(target_os = "android"))]
pub use off::{OutputQueue, StreamSink};
#[cfg(target_os = "android")]
pub use window::NativeWindow;

pub use memory::total_memory;
pub use preview::QueueError;

pub use media::{
    register_audio_decoders, register_decoders, register_decoders_with, register_encoders,
    register_encoders_with,
};

#[cfg(target_os = "android")]
pub use media::{VideoDecoder, VideoEncoder, open_decoder_on, open_encoder_on};
