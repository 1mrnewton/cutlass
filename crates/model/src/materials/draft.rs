use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::Crop;
use crate::draft::Draft;
use crate::id::MaterialId;
use crate::multicam::Multicam;
use crate::template_mark::TemplateRules;

/// A compound clip. `draft` is the nested document, when the file inlines it.
/// `combination_type` names AI-music roles. It does not define nesting.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct MaterialDraft {
    #[serde(default)]
    pub id: MaterialId,
    /// `combination` for a compound clip, as the reference editor writes it.
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub formula_id: String,
    #[serde(default)]
    pub combination_id: String,
    #[serde(default)]
    pub combination_type: String,
    #[serde(default)]
    pub precompile_combination: bool,
    #[serde(default)]
    pub draft: Option<Box<Draft>>,
    #[serde(default)]
    pub draft_file_path: String,
    #[serde(default)]
    pub draft_cover_path: String,
    #[serde(default)]
    pub draft_config_path: String,
    /// The clip is a project template: it plays the draft inside as one
    /// closed piece, which is never opened or ungrouped. The slots, texts
    /// and music marked inside are what a person may change. The app's
    /// own: the reference editor does not read it.
    #[serde(default, rename = "cutlass_template", skip_serializing_if = "is_false")]
    pub template: bool,
    /// What the author of a template let a person change beyond its marks.
    #[serde(
        default,
        rename = "cutlass_template_rules",
        skip_serializing_if = "TemplateRules::is_default"
    )]
    pub template_rules: TemplateRules,
    /// The clip is a multi-camera clip: which rows of the draft inside are
    /// its angles, and whose sound is heard. `None` is a plain compound.
    /// The app's own.
    #[serde(
        default,
        rename = "cutlass_multicam",
        deserialize_with = "crate::multicam::readable",
        skip_serializing_if = "Option::is_none"
    )]
    pub multicam: Option<Multicam>,
    /// The quad sampled from the child picture. Zero keeps the whole picture.
    #[serde(default, skip_serializing_if = "crop_is_clear")]
    pub crop: Crop,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// The type word the reference editor writes on a compound clip's draft.
pub const COMBINATION_KIND: &str = "combination";

impl MaterialDraft {
    /// A compound clip's draft as the reference editor writes one: type
    /// `combination`, no AI-music role (`none`), and its own combination id.
    #[must_use]
    pub fn compound(id: MaterialId, name: &str, inside: Draft) -> Self {
        Self {
            combination_id: id.as_str().to_owned(),
            id,
            kind: COMBINATION_KIND.to_owned(),
            name: name.to_owned(),
            combination_type: "none".to_owned(),
            draft: Some(Box::new(inside)),
            ..Self::default()
        }
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_false(value: &bool) -> bool {
    !*value
}

fn crop_is_clear(crop: &Crop) -> bool {
    *crop == Crop::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_compound_draft_is_written_as_the_reference_editor_writes_one() {
        let material = MaterialDraft::compound("nest".into(), "Compound clip", Draft::empty("in"));
        let json = serde_json::to_value(&material).unwrap();
        assert_eq!(json["type"], "combination");
        assert_eq!(json["combination_type"], "none");
        assert_eq!(json["combination_id"], "nest");
        assert!(json.get("cutlass_template").is_none());
        let back: MaterialDraft = serde_json::from_value(json).unwrap();
        assert_eq!(back, material);
        assert!(!back.rest.contains_key("type"));
    }

    #[test]
    fn a_template_flag_is_written_only_when_set_and_reads_back() {
        let mut material = MaterialDraft::default();
        assert!(
            serde_json::to_value(&material)
                .unwrap()
                .get("cutlass_template")
                .is_none()
        );
        material.template = true;
        let stored = serde_json::to_value(&material).unwrap();
        assert_eq!(stored["cutlass_template"], true);
        let read: MaterialDraft = serde_json::from_value(stored).unwrap();
        assert!(read.template && read.rest.get("cutlass_template").is_none());
    }

    #[test]
    fn an_uncropped_compound_omits_the_quad() {
        let material = MaterialDraft::default();
        let json = serde_json::to_value(&material).unwrap();
        assert!(json.get("crop").is_none());
        let parsed: MaterialDraft = serde_json::from_str("{}").unwrap();
        assert_eq!(parsed.crop, Crop::default());

        let mut cropped = MaterialDraft::default();
        cropped.crop.upper_left_x = 0.25;
        let json = serde_json::to_value(&cropped).unwrap();
        assert_eq!(json["crop"]["upper_left_x"], 0.25);
    }
}
