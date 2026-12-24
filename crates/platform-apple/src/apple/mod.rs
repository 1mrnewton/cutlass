//! Apple openers, or a decline when the frameworks are not linked.

#[cfg(not(target_vendor = "apple"))]
mod off;
#[cfg(not(target_vendor = "apple"))]
pub use off::{
    register_decoders, register_decoders_with, register_encoders, register_encoders_with,
    register_surface_decoders_with,
};

#[cfg(target_vendor = "apple")]
#[allow(unsafe_code)]
mod imp;
#[cfg(target_os = "macos")]
pub use imp::{
    Awake, listen_for_opened_files, menu_keys_shown_only, take_opened_files, wake_on_opened_files,
    window_buttons_at_right,
};
#[cfg(target_vendor = "apple")]
pub use imp::{
    ComputeUnits, CoreMlError, CoreMlModel, MetalLayer, OutputQueue, QueueError, StreamSink,
    decode_file, encode_file, free_room, import_surface, os_version, register_decoders,
    register_decoders_with, register_encoders, register_encoders_with,
    register_surface_decoders_with, release_buffer, run_at_interface_priority, to_cpu,
    with_pixel_buffer,
};
