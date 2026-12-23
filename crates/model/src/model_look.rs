//! How a 3D model clip is lit and played.
//!
//! A model clip is a picture clip whose material names a `.glb` file (see
//! [`crate::MaterialVideo::is_model`]). What the clip itself adds rides on
//! the segment, so the same file can stand twice in a film lit two ways.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

/// A light a model can stand in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelLightPreset {
    /// How a clip stores it.
    pub id: &'static str,
    /// What a picker calls it.
    pub name: &'static str,
}

/// The lights a model can stand in, in the order a picker shows them. The
/// first is what a clip that names none, or one this build does not know, is
/// lit by.
pub const MODEL_LIGHTS: [ModelLightPreset; 4] = [
    ModelLightPreset {
        id: "studio",
        name: "Studio",
    },
    ModelLightPreset {
        id: "soft",
        name: "Soft",
    },
    ModelLightPreset {
        id: "hard",
        name: "Hard",
    },
    ModelLightPreset {
        id: "flat",
        name: "Flat",
    },
];
/// The farthest the light turns either way from the preset's own place, in
/// degrees.
pub const MAX_MODEL_LIGHT_ANGLE: f64 = 180.0;
/// The farthest the light is raised or lowered from the preset's own
/// place, in degrees.
pub const MAX_MODEL_LIGHT_HEIGHT: f64 = 90.0;

/// Which of the file's animations a model plays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ModelAnimation {
    /// The file's first, if it has any.
    #[default]
    First,
    /// The file's animation of this number, counted from 0.
    Number(u32),
    /// None: the model stands as the file stores it.
    Still,
}

/// How [`ModelAnimation::Still`] is written.
const STILL: &str = "none";

impl ModelAnimation {
    /// The choice `value` names: a number from 0, or `"none"`. `None` for
    /// anything else.
    #[must_use]
    pub fn from_value(value: &Value) -> Option<Self> {
        match value {
            Value::String(name) if name == STILL => Some(Self::Still),
            Value::Number(number) => number
                .as_u64()
                .and_then(|number| u32::try_from(number).ok())
                .map(Self::Number),
            _ => None,
        }
    }

    // Serde asks for a reference.
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn is_first(&self) -> bool {
        *self == Self::First
    }
}

impl Serialize for ModelAnimation {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::First => serializer.serialize_none(),
            Self::Number(number) => serializer.serialize_u32(*number),
            Self::Still => serializer.serialize_str(STILL),
        }
    }
}

impl<'de> Deserialize<'de> for ModelAnimation {
    /// A choice this build cannot read plays the first, as an animation
    /// the file lacks does: a clip's look never keeps a project shut.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Ok(Self::from_value(&value).unwrap_or_default())
    }
}

/// A 3D model clip's look, as it is stored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelLook {
    /// The light's id, one of [`MODEL_LIGHTS`]. Another one lights the
    /// model as the first does.
    #[serde(default = "studio")]
    pub light: String,
    /// How far the light is turned round the model from the preset's own
    /// place, degrees, -180 to 180.
    #[serde(default)]
    pub light_angle: f64,
    /// How far the light is raised from the preset's own place, degrees,
    /// -90 to 90.
    #[serde(default)]
    pub light_height: f64,
    /// The animation played.
    #[serde(default, skip_serializing_if = "ModelAnimation::is_first")]
    pub animation: ModelAnimation,
    /// The animation starts over when it ends. Off holds its last pose.
    #[serde(default = "yes", rename = "loop")]
    pub repeats: bool,
    /// A shadow on the ground under the model.
    #[serde(default)]
    pub shadow: bool,
    /// Keys this model does not name yet.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

fn studio() -> String {
    MODEL_LIGHTS[0].id.to_owned()
}

const fn yes() -> bool {
    true
}

impl Default for ModelLook {
    fn default() -> Self {
        Self {
            light: studio(),
            light_angle: 0.0,
            light_height: 0.0,
            animation: ModelAnimation::First,
            repeats: true,
            shadow: false,
            rest: Map::new(),
        }
    }
}

/// Whether `look` says nothing, so a clip need not store it.
// Serde asks for a reference.
#[allow(clippy::ref_option)]
pub(crate) fn is_plain(look: &Option<ModelLook>) -> bool {
    look.as_ref()
        .is_none_or(|look| *look == ModelLook::default())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{Segment, TimeRange};

    fn clip(look: Option<ModelLook>) -> Segment {
        Segment {
            model: look,
            ..Segment::new("m", "glb", TimeRange::new(0, 1))
        }
    }

    #[test]
    fn a_default_look_is_not_written() {
        for look in [None, Some(ModelLook::default())] {
            let stored = serde_json::to_value(clip(look)).unwrap();
            assert!(stored.get("cutlass_model").is_none());
        }
        let stored = serde_json::to_value(clip(Some(ModelLook {
            shadow: true,
            ..ModelLook::default()
        })))
        .unwrap();
        assert_eq!(stored["cutlass_model"]["shadow"], json!(true));
    }

    #[test]
    fn a_draft_without_a_model_is_written_as_it_was_read() {
        // As a version before 3D models wrote it.
        let mut draft = crate::Draft::empty("D");
        draft.tracks[0].segments.push(clip(None));
        let old = serde_json::to_string(&draft).unwrap();
        assert!(!old.contains("cutlass_model"));
        let read: crate::Draft = serde_json::from_str(&old).unwrap();
        assert_eq!(read, draft);
        assert_eq!(serde_json::to_string(&read).unwrap(), old);
    }

    #[test]
    fn a_look_reads_back_with_the_keys_this_build_does_not_know() {
        let stored = json!({
            "light": "sunset", "light_angle": -40.0, "light_height": 12.5,
            "animation": 3, "loop": false, "shadow": true, "sparkle": {"much": 2},
        });
        let look: ModelLook = serde_json::from_value(stored.clone()).unwrap();
        assert_eq!(look.animation, ModelAnimation::Number(3));
        assert!(!look.repeats && look.shadow);
        let again = serde_json::to_value(clip(Some(look))).unwrap();
        assert_eq!(again["cutlass_model"], stored);
        // A look that is plain but for such a key is still written.
        let only: ModelLook = serde_json::from_value(json!({"sparkle": 1})).unwrap();
        let again = serde_json::to_value(clip(Some(only))).unwrap();
        assert_eq!(again["cutlass_model"]["sparkle"], json!(1));
    }

    #[test]
    fn an_animation_is_a_number_or_none_and_anything_else_the_first() {
        let read = |value: Value| {
            serde_json::from_value::<ModelLook>(json!({ "animation": value }))
                .unwrap()
                .animation
        };
        assert_eq!(read(json!(0)), ModelAnimation::Number(0));
        assert_eq!(read(json!("none")), ModelAnimation::Still);
        for other in [json!(null), json!(-1), json!("walk"), json!(1e12)] {
            assert_eq!(read(other), ModelAnimation::First);
        }
        assert_eq!(
            serde_json::from_value::<ModelLook>(json!({})).unwrap(),
            ModelLook::default()
        );
    }
}
