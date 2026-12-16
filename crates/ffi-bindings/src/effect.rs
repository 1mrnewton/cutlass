//! The effects shelf by category and search, an effect clip's own
//! controls, and the effects of your own saved with "Save as preset", for
//! the phones.

use cutlass_ffi::{Micros, SegmentId};

use crate::{Editor, EditorError, EffectChoice};

/// One of an effect clip's own controls: its value in the recipe's terms,
/// its range, and the value as the slider shows it.
#[derive(Clone, Debug, uniffi::Record)]
pub struct EffectControl {
    pub id: String,
    pub name: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub default: f64,
    pub label: String,
}

/// The effects in `category` (any, when empty) whose name or category every
/// word of `query` starts, in picker order.
#[uniffi::export]
#[must_use]
pub fn effect_choices_in(query: String, category: String) -> Vec<EffectChoice> {
    cutlass_ffi::phone_effects_in(&query, &category)
        .into_iter()
        .map(|effect| EffectChoice {
            id: effect.id,
            name: effect.name,
            category: effect.category,
            mine: effect.mine,
        })
        .collect()
}

/// The effect shelf's categories that hold an effect, in shelf order.
#[uniffi::export]
#[must_use]
pub fn effect_categories() -> Vec<String> {
    cutlass_ffi::phone_effect_categories()
}

#[uniffi::export]
impl Editor {
    /// The effect clip's own controls with their values at `at_us`; nil
    /// for a clip that is not an effect.
    pub fn effect_controls(
        &self,
        clip_id: String,
        at_us: i64,
    ) -> Result<Option<Vec<EffectControl>>, EditorError> {
        self.run(move |host| {
            host.effect_controls(&SegmentId::new(clip_id), Micros(at_us))
                .map(|controls| {
                    controls
                        .into_iter()
                        .map(|control| EffectControl {
                            id: control.id,
                            name: control.name,
                            value: control.value,
                            min: control.min,
                            max: control.max,
                            default: control.default,
                            label: control.label,
                        })
                        .collect()
                })
        })
    }

    /// Set the effect clip's control `control_id` to `value`, keyed at
    /// `at_us` when it is keyed. One undo step.
    pub fn set_effect_control(
        &self,
        clip_id: String,
        at_us: i64,
        control_id: String,
        value: f64,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_effect_control(&SegmentId::new(clip_id), Micros(at_us), &control_id, value)
        })
    }

    /// How many effects "Save as preset" on the effect clip keeps together;
    /// 0 when it is not an effect.
    pub fn effect_preset_size(&self, clip_id: String, at_us: i64) -> Result<u32, EditorError> {
        self.run(move |host| {
            u32::try_from(host.effect_preset_size(&SegmentId::new(clip_id), Micros(at_us)))
                .unwrap_or(u32::MAX)
        })
    }

    /// Keep the effect clip, with the effects it runs with on its clip and
    /// their values at `at_us`, as one effect of your own named `name`,
    /// under Yours for every project. Returns its name.
    pub fn save_effect_preset(
        &self,
        clip_id: String,
        at_us: i64,
        name: String,
    ) -> Result<String, EditorError> {
        self.run(move |host| {
            host.save_effect_preset(&SegmentId::new(clip_id), Micros(at_us), &name)
        })?
        .map_err(EditorError::from)
    }

    /// Take your own effect `effect_id` off the shelf. Projects using it
    /// keep it.
    pub fn forget_effect_preset(&self, effect_id: String) -> Result<(), EditorError> {
        self.run(move |host| host.forget_effect_preset(&effect_id))?
            .map_err(EditorError::from)
    }
}

/// What an effect clip runs over.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum EffectTarget {
    /// Every video under it: the main video and the overlays.
    AllVideos,
    /// The main video alone, so overlays stay over it.
    MainVideo,
    /// One overlay clip alone.
    Clip { clip_id: String },
}

impl EffectTarget {
    fn of(target: cutlass_ffi::EffectTarget) -> Self {
        match target {
            cutlass_ffi::EffectTarget::AllVideos => Self::AllVideos,
            cutlass_ffi::EffectTarget::MainVideo => Self::MainVideo,
            cutlass_ffi::EffectTarget::Clip(clip) => Self::Clip {
                clip_id: clip.as_str().to_owned(),
            },
        }
    }

    fn into_model(self) -> cutlass_ffi::EffectTarget {
        match self {
            Self::AllVideos => cutlass_ffi::EffectTarget::AllVideos,
            Self::MainVideo => cutlass_ffi::EffectTarget::MainVideo,
            Self::Clip { clip_id } => cutlass_ffi::EffectTarget::Clip(SegmentId::new(clip_id)),
        }
    }
}

/// An overlay clip an effect can run over alone.
#[derive(Clone, Debug, uniffi::Record)]
pub struct AimClip {
    pub clip_id: String,
    pub name: String,
}

/// What the Applies to sheet shows: what the effect runs over now, and the
/// overlay clips it could run over instead.
#[derive(Clone, Debug, uniffi::Record)]
pub struct EffectAims {
    pub current: EffectTarget,
    pub clips: Vec<AimClip>,
}

#[uniffi::export]
impl Editor {
    /// What effect clip `effect_id` runs over, and the overlay clips drawn
    /// at `at_us` (and the one it runs over now) it could run over instead.
    pub fn effect_aims(&self, effect_id: String, at_us: i64) -> Result<EffectAims, EditorError> {
        let aims =
            self.run(move |host| host.effect_aims(&SegmentId::new(effect_id), Micros(at_us)))??;
        Ok(EffectAims {
            current: EffectTarget::of(aims.current),
            clips: aims
                .clips
                .into_iter()
                .map(|clip| AimClip {
                    clip_id: clip.segment_id.as_str().to_owned(),
                    name: clip.name,
                })
                .collect(),
        })
    }

    /// Run effect clip `effect_id` over `target`, as one undo step.
    pub fn aim_effect(&self, effect_id: String, target: EffectTarget) -> Result<(), EditorError> {
        self.run(move |host| host.aim_effect(&SegmentId::new(effect_id), &target.into_model()))??;
        Ok(())
    }
}
