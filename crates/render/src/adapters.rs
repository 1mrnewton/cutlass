//! Graphics adapters held open until the process ends, on Windows.
//!
//! wgpu opens a Direct3D 12 device on every adapter it lists, and closes it
//! when the list is dropped. NVIDIA's driver does not return from closing a
//! device while a pipeline is compiled on another device of the same card:
//! the thread that closes waits for good, with no CPU use. A card has two
//! devices when Windows lists it twice, as it does with a virtual display
//! the card draws for: that display's adapter carries the card's name. So a
//! window closed while [`crate::Renderer::build_ahead`]'s thread was still
//! compiling could stay in the task list after it was gone.
//!
//! Direct3D 12 gives a process one device an adapter, however often the
//! adapter is opened. One hold kept here therefore means no later close is
//! the last one, and the driver's close never runs. The process ends with
//! the devices open, and Windows takes them back.

use std::sync::OnceLock;

static HELD: OnceLock<Vec<wgpu::Adapter>> = OnceLock::new();

/// Hold `adapters` open until the process ends, on Windows, where closing
/// one while a shader compiles can hang. Give it every adapter listed,
/// before anything compiles. The first list given is the one held: a later
/// list names the same devices.
pub fn hold_adapters(adapters: &[wgpu::Adapter]) {
    if cfg!(target_os = "windows") {
        HELD.get_or_init(|| adapters.to_vec());
    }
}

/// Whether [`hold_adapters`] holds a list.
#[must_use]
pub fn adapters_held() -> bool {
    HELD.get().is_some()
}
