//! Media Foundation and WIC decoders and encoders, and the WASAPI preview
//! queue.
//!
//! H.264, HEVC, and AAC go through Media Foundation, on the GPU first, and
//! JPEG and PNG through the Windows Imaging Component, all behind
//! [`cutlass_decode::Decoder`] and [`cutlass_encode::Encoder`]. The desktop
//! registers them first. An opener that this Windows cannot run returns
//! [`cutlass_decode::CodecError::Unsupported`], and the factory asks the next
//! opener. Off Windows every opener declines.
//!
//! [`OutputQueue`] is a shared-mode WASAPI stream. Playback calls that safe
//! queue, and a mixer thread streams into it through a [`StreamSink`]. This
//! crate does not mix samples.

#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(target_os = "windows")]
mod awake;
#[cfg(target_os = "windows")]
mod console;
mod format;
#[cfg(target_os = "windows")]
mod job;
#[cfg(target_os = "windows")]
mod libraries;
mod limits;
mod mf;
#[cfg(target_os = "windows")]
use cutlass_decode::nal;
mod preview;

#[cfg(not(target_os = "windows"))]
mod off;
#[cfg(target_os = "windows")]
mod wasapi;

#[cfg(target_os = "windows")]
pub use awake::Awake;
pub use mf::{
    register_decoders, register_decoders_with, register_encoders, register_encoders_with,
};

#[cfg(target_os = "windows")]
pub use console::use_parent_console;
#[cfg(target_os = "windows")]
pub use job::end_with_this_process;
#[cfg(target_os = "windows")]
pub use libraries::keep_libraries_to_the_system;
#[cfg(not(target_os = "windows"))]
pub use off::{OutputQueue, StreamSink};
#[cfg(target_os = "windows")]
pub use wasapi::{OutputQueue, StreamSink};

pub use preview::QueueError;
