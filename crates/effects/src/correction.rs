//! Color correction: a correction for the clip's colour cast and exposure,
//! measured once from its picture, played at an intensity.
//!
//! The measurement is [`crate::auto_adjust`]'s, kept on an effect material
//! of type `color_correction`: the slider values in its params, the
//! intensity as its value. It is added to the Adjust sliders when the clip
//! is drawn, so the sliders themselves stay as the person set them.

use cutlass_model::{Draft, MaterialRef, Segment};
use serde_json::{Map, Value};

use crate::adjust::{Adjust, AdjustKey};

/// The material `type` of a clip's colour correction.
pub const COLOR_CORRECTION: &str = "color_correction";

/// The intensity a new correction starts at.
pub const CORRECTION_START: f64 = 0.8;

/// A clip's colour correction.
#[derive(Clone, Debug, PartialEq)]
pub struct Correction {
    /// The sliders it measured, at full intensity.
    pub adjust: Adjust,
    /// How much of it plays, from 0 to 1.
    pub intensity: f32,
}

impl Correction {
    /// `adjust` with the correction added at its intensity, each slider
    /// held to its range.
    #[must_use]
    pub fn added_to(&self, mut adjust: Adjust) -> Adjust {
        let intensity = self.intensity.clamp(0.0, 1.0);
        for key in AdjustKey::ALL {
            let extra = self.adjust.get(key) * intensity;
            if extra != 0.0 {
                adjust.set(key, adjust.get(key) + extra);
            }
        }
        adjust
    }
}

/// `adjust`'s non-zero sliders as a correction material's params.
#[must_use]
pub fn correction_params(adjust: &Adjust) -> Value {
    let mut params = Map::new();
    for key in AdjustKey::ALL {
        let value = adjust.get(key);
        if value != 0.0 {
            params.insert(key.kind().to_owned(), Value::from(f64::from(value)));
        }
    }
    Value::Object(params)
}

/// The sliders a correction material's params hold; a name that is not a
/// slider is passed over.
#[must_use]
pub fn read_correction(params: &Value) -> Adjust {
    let mut adjust = Adjust::default();
    if let Some(params) = params.as_object() {
        for (name, value) in params {
            if let (Some(key), Some(value)) = (AdjustKey::from_kind(name), value.as_f64()) {
                #[allow(clippy::cast_possible_truncation)]
                adjust.set(key, value as f32);
            }
        }
    }
    adjust
}

/// The colour correction `segment` lists among its extra materials.
#[must_use]
pub fn segment_correction(draft: &Draft, segment: &Segment) -> Option<Correction> {
    segment.extra_material_refs.iter().find_map(|id| {
        let Some(MaterialRef::Effect(effect)) = draft.materials.get(id.as_str()) else {
            return None;
        };
        if effect.kind != COLOR_CORRECTION {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)]
        let intensity = effect.value.unwrap_or(CORRECTION_START) as f32;
        Some(Correction {
            adjust: read_correction(effect.adjust_params.as_ref()?),
            intensity,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_correction_adds_its_sliders_at_its_intensity_and_keeps_them_in_range() {
        let mut measured = Adjust::default();
        measured.set(AdjustKey::Exposure, 0.4);
        measured.set(AdjustKey::Temperature, -0.5);
        let params = correction_params(&measured);
        assert_eq!(read_correction(&params), measured);
        let correction = Correction {
            adjust: measured,
            intensity: 0.5,
        };
        let mut own = Adjust::default();
        own.set(AdjustKey::Exposure, 0.9);
        let played = correction.added_to(own);
        assert!((played.get(AdjustKey::Exposure) - 1.0).abs() < 1e-6);
        assert!((played.get(AdjustKey::Temperature) + 0.25).abs() < 1e-6);
        assert_eq!(played.get(AdjustKey::Contrast), 0.0);
    }
}
