//! A picture's chroma key for the phones.

use cutlass_ffi::{Micros, SegmentId};

use crate::{Editor, EditorError};

/// A clip's chroma key: the colour as `#rrggbb` and each part 0 to 1.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ClipChroma {
    pub color: String,
    pub strength: f64,
    pub shadow: f64,
    pub feather: f64,
    pub clean_up: f64,
}

#[uniffi::export]
impl Editor {
    /// The clip's chroma key as it plays at `at_us`; nil when it has none.
    pub fn chroma(&self, clip_id: String, at_us: i64) -> Result<Option<ClipChroma>, EditorError> {
        self.run(move |host| {
            host.chroma(&SegmentId::new(clip_id), Micros(at_us))
                .map(|chroma| ClipChroma {
                    color: chroma.color,
                    strength: chroma.strength,
                    shadow: chroma.shadow,
                    feather: chroma.feather,
                    clean_up: chroma.clean_up,
                })
        })
    }

    /// Key `chroma.color` out of the clip with its parts; a changed keyed
    /// part is keyed at `at_us`. An empty colour takes the key off. One
    /// undo step.
    pub fn set_chroma(
        &self,
        clip_id: String,
        at_us: i64,
        chroma: ClipChroma,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_chroma(
                &SegmentId::new(clip_id),
                Micros(at_us),
                &chroma.color,
                [
                    chroma.strength,
                    chroma.shadow,
                    chroma.feather,
                    chroma.clean_up,
                ],
            )
        })
    }
}
