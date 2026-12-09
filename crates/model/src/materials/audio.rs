use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::id::MaterialId;
use crate::time::Micros;

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct MaterialAudio {
    #[serde(default)]
    pub id: MaterialId,
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub duration: Micros,
    /// Set when this audio is the picture's detached original sound.
    #[serde(default)]
    pub video_id: MaterialId,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl MaterialAudio {
    /// The key a sound's own name is kept under.
    pub const NAME: &'static str = "name";

    /// The sound's own name, when it has one, such as "Interview voice"
    /// for a voice Isolate voice pulled out; `None` names it by its file.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.rest
            .get(Self::NAME)
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
    }

    /// Give the sound its own name.
    pub fn set_name(&mut self, name: &str) {
        self.rest.insert(Self::NAME.to_owned(), Value::from(name));
    }
}

#[cfg(test)]
mod name_tests {
    use super::*;

    #[test]
    fn a_sound_is_named_once_given_a_name_and_keeps_it_in_its_record() {
        let mut audio = MaterialAudio::default();
        assert_eq!(audio.name(), None);
        audio.set_name("  ");
        assert_eq!(audio.name(), None);
        audio.set_name("Talk voice");
        assert_eq!(audio.name(), Some("Talk voice"));
        let json = serde_json::to_value(&audio).unwrap();
        assert_eq!(json["name"], "Talk voice");
        let back: MaterialAudio = serde_json::from_value(json).unwrap();
        assert_eq!(back.name(), Some("Talk voice"));
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MaterialAudioFade {
    #[serde(default)]
    pub id: MaterialId,
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub fade_type: i32,
    #[serde(default)]
    pub fade_in_duration: Micros,
    #[serde(default)]
    pub fade_out_duration: Micros,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}
