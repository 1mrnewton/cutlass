//! VideoToolbox, AudioToolbox, and ImageIO behind [`cutlass_decode::Decoder`]
//! and [`cutlass_encode::Encoder`]. The preview output queue is Core Audio.
//! Playback calls that safe queue. This crate does not mix samples.
//! [`MetalLayer`] holds a shell's `CAMetalLayer` and makes the wgpu surface
//! the live preview is shown on. [`CoreMlModel`] runs a converted Core ML
//! model, such as Whisper's encoder, on the compute units a caller names.
//!
//! The desktop registers these openers first. An opener that this framework
//! cannot run returns [`cutlass_decode::CodecError::Unsupported`], and the
//! factory asks the next opener.

#![deny(clippy::undocumented_unsafe_blocks)]

mod apple;
mod limits;
#[cfg(target_vendor = "apple")]
use cutlass_decode::nal;
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
mod reorder;
mod status;

pub use apple::{
    register_decoders, register_decoders_with, register_encoders, register_encoders_with,
    register_surface_decoders_with,
};

#[cfg(target_os = "macos")]
pub use apple::{
    Awake, listen_for_opened_files, menu_keys_shown_only, take_opened_files, wake_on_opened_files,
    window_buttons_at_right,
};
#[cfg(target_vendor = "apple")]
pub use apple::{
    ComputeUnits, CoreMlError, CoreMlModel, MetalLayer, OutputQueue, QueueError, StreamSink,
    decode_file, encode_file, free_room, import_surface, os_version, release_buffer,
    run_at_interface_priority, to_cpu, with_pixel_buffer,
};
