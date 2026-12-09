//! A clip's voice tools, `cutlass_clean_voice` on a segment: Reduce noise and
//! Enhance voice. The app's own; the reference editor does not read it.
//!
//! A clip with either on plays its sound from a cleaned copy of the
//! stretch of its file it uses, made apart from the draft and kept with
//! the project. Until the copy is there the clip plays its own file, and
//! turning both off plays the file again.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_false(value: &bool) -> bool {
    !*value
}

/// `cutlass_clean_voice` on a segment.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CleanVoice {
    /// Reduce noise: hum, hiss and the room's noise taken out.
    #[serde(default, skip_serializing_if = "is_false")]
    pub reduce_noise: bool,
    /// Enhance voice at this intensity, 0 to 100; `None` when it is off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enhance: Option<f64>,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl CleanVoice {
    /// Enhance voice's intensity when it is first turned on.
    pub const DEFAULT_INTENSITY: f64 = 75.0;
    /// The intensity's range.
    pub const MAX_INTENSITY: f64 = 100.0;

    /// Whether either tool is on, so the clip plays a cleaned copy.
    #[must_use]
    pub fn any(&self) -> bool {
        self.reduce_noise || self.enhance.is_some()
    }

    /// Enhance voice's intensity, held to 0 to 100; `None` when it is off
    /// or not a number.
    #[must_use]
    pub fn intensity(&self) -> Option<f64> {
        self.enhance
            .filter(|value| value.is_finite())
            .map(|value| value.clamp(0.0, Self::MAX_INTENSITY))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voice_round_trips_and_keeps_keys_it_does_not_name() {
        let json = serde_json::json!({ "reduce_noise": true, "enhance": 60.0, "later": 2 });
        let voice: CleanVoice = serde_json::from_value(json.clone()).unwrap();
        assert!(voice.reduce_noise && voice.any());
        assert_eq!(voice.intensity(), Some(60.0));
        assert_eq!(serde_json::to_value(&voice).unwrap(), json);
        let off: CleanVoice = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(!off.any());
        assert_eq!(serde_json::to_value(&off).unwrap(), serde_json::json!({}));
    }

    #[test]
    fn an_intensity_out_of_range_is_held_and_not_a_number_is_off() {
        let voice = |enhance| CleanVoice {
            enhance: Some(enhance),
            ..CleanVoice::default()
        };
        assert_eq!(voice(140.0).intensity(), Some(100.0));
        assert_eq!(voice(-3.0).intensity(), Some(0.0));
        assert_eq!(voice(f64::NAN).intensity(), None);
    }
}
