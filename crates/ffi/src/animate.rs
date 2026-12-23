//! The Animations panel: a clip's in and out animation and the presets.

use cutlass_model::{ANIMATION_PRESETS, AnimType};
use cutlass_session::Micros;

/// One side of a clip's animations: the preset's resource id and length.
pub use cutlass_editor::ClipAnimation as PhoneAnimation;
/// A clip's in and out animations and its length, which they share.
pub use cutlass_editor::ClipAnimations as PhoneAnimations;

/// One preset in the panel's grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneAnimationPreset {
    pub name: String,
    /// `true` for the In tab, `false` for Out.
    pub enter: bool,
    pub resource_id: String,
    /// The length a new one starts with.
    pub duration: Micros,
}

/// The presets, in the panel's order after None. A title's letter
/// animations and the loops are left out until the phone panel has them.
#[must_use]
pub fn animation_presets() -> Vec<PhoneAnimationPreset> {
    ANIMATION_PRESETS
        .iter()
        .filter(|preset| matches!(preset.kind, AnimType::In | AnimType::Out))
        .filter(|preset| !preset.motion.is_for_text())
        .map(|preset| PhoneAnimationPreset {
            name: preset.name.to_owned(),
            enter: preset.kind == AnimType::In,
            resource_id: preset.resource_id.to_owned(),
            duration: preset.duration,
        })
        .collect()
}

/// A side of the Animation panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimationSide {
    In,
    Out,
    /// Plays the whole clip, a round at a time; a title's only.
    Loop,
}

impl AnimationSide {
    pub(crate) fn kind(self) -> AnimType {
        match self {
            Self::In => AnimType::In,
            Self::Out => AnimType::Out,
            Self::Loop => AnimType::Loop,
        }
    }
}

/// What `side` offers a clip, in order after None; a `title` also takes
/// the animations that move its letters, and alone takes a loop.
#[must_use]
pub fn animation_choices(side: AnimationSide, title: bool) -> Vec<PhoneAnimationPreset> {
    // Nothing here says whether the clip is in 3D, so the phone is not offered
    // what only such a clip shows.
    cutlass_editor::animation_choices(side.kind(), title, false)
        .into_iter()
        .map(|preset| PhoneAnimationPreset {
            name: preset.name.to_owned(),
            enter: preset.kind == AnimType::In,
            resource_id: preset.resource_id.to_owned(),
            duration: preset.duration,
        })
        .collect()
}
