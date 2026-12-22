//! The phones' home screen: its glow and how long ago a project was edited.

use crate::Frame;

/// The soft color behind the top of the home screen, from the last project's
/// card picture as `rgba`, `width` by `height` opaque sRGB pixels; a small
/// copy is enough. The answer is a tiny picture to stretch over the screen,
/// or `None` when the picture is too dark or gray to give one.
#[uniffi::export]
#[must_use]
pub fn project_glow(width: u32, height: u32, rgba: Vec<u8>) -> Option<Frame> {
    cutlass_ffi::project_glow(width, height, &rgba).map(|glow| Frame {
        width: glow.width,
        height: glow.height,
        rgba: glow.rgba,
    })
}

/// How long ago a project saved at `modified_ms` was edited, as its card
/// says it at `now_ms`, both milliseconds since 1970.
#[uniffi::export]
#[must_use]
pub fn edited_label(modified_ms: i64, now_ms: i64) -> String {
    cutlass_ffi::edited_label(modified_ms, now_ms)
}
