//! A picture's blend mode and Blend switch for the phones.

use cutlass_ffi::SegmentId;

use crate::{Editor, EditorError};

/// A picture's blend: its mode's index in `blend_modes` and whether its
/// Blend switch is on.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct ClipBlend {
    pub mode: u32,
    pub on: bool,
}

/// The blend modes' names in picker order, Normal first.
#[uniffi::export]
#[must_use]
pub fn blend_modes() -> Vec<String> {
    cutlass_ffi::blend_modes()
}

#[uniffi::export]
impl Editor {
    /// The picture's blend; nil for a clip that takes none.
    pub fn blend(&self, clip_id: String) -> Result<Option<ClipBlend>, EditorError> {
        self.run(move |host| {
            host.blend(&SegmentId::new(clip_id)).map(|blend| ClipBlend {
                mode: u32::try_from(blend.mode).unwrap_or(0),
                on: blend.on,
            })
        })
    }

    /// Mix the picture with the one below by mode `index` of
    /// `blend_modes`; Normal takes the blend off. One undo step.
    pub fn set_blend(&self, clip_id: String, index: u32) -> Result<(), EditorError> {
        self.edit(move |host| host.set_blend(&SegmentId::new(clip_id), index as usize))
    }

    /// Turn the picture's Blend switch on or off; its mode and opacity
    /// stay. One undo step.
    pub fn set_blend_on(&self, clip_id: String, on: bool) -> Result<(), EditorError> {
        self.edit(move |host| host.set_blend_on(&SegmentId::new(clip_id), on))
    }
}
