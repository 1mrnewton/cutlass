//! Colour presets: a clip's colour work kept by name with "Save as
//! preset", for every project, in one file in the Cutlass folder.
//!
//! A preset holds the parts as the clip had them (the Adjust sliders,
//! HSL, curves, wheels and LUT). Putting one on clips is one
//! `SetGrade` request, so every shell does it the same way.

use cutlass_model::{Draft, MaterialId, SegmentId};
use cutlass_session::{GradePart, Request, grade_parts};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// One colour preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedGrade {
    pub name: String,
    pub parts: Vec<GradePart>,
}

/// Clip `segment_id`'s colour work as a preset called `name`, or `None`
/// when it has none to keep.
#[must_use]
pub fn saved_grade(draft: &Draft, segment_id: &SegmentId, name: &str) -> Option<SavedGrade> {
    let parts = grade_parts(draft, segment_id);
    (!parts.is_empty()).then(|| SavedGrade {
        name: name.to_owned(),
        parts,
    })
}

/// The request that gives each clip of `to` `grade`'s colour work in place
/// of its own, its copies named by `fresh`.
pub fn grade_request(
    grade: &SavedGrade,
    to: &[SegmentId],
    fresh: &mut dyn FnMut(&str) -> String,
) -> Request {
    let material_ids = (0..grade.parts.len() * to.len())
        .map(|_| MaterialId::new(fresh("grade")))
        .collect();
    Request::SetGrade {
        to: to.to_vec(),
        parts: grade.parts.clone(),
        material_ids,
    }
}

/// The presets in a saved file. A file that does not read, or a preset in
/// it that does not, is left out.
#[must_use]
pub fn read_grades(bytes: &[u8]) -> Vec<SavedGrade> {
    let Ok(Value::Object(file)) = serde_json::from_slice::<Value>(bytes) else {
        return Vec::new();
    };
    let Some(Value::Array(grades)) = file.get("presets") else {
        return Vec::new();
    };
    grades
        .iter()
        .filter_map(|grade| serde_json::from_value(grade.clone()).ok())
        .collect()
}

/// `grades` as a saved file.
#[must_use]
pub fn write_grades(grades: &[SavedGrade]) -> Vec<u8> {
    let file = json!({ "version": 1, "presets": grades });
    serde_json::to_vec_pretty(&file).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Segment, TimeRange};
    use cutlass_session::Session;

    use super::*;

    #[test]
    fn a_preset_keeps_a_clips_colour_and_gives_it_to_another() {
        let mut draft = Draft::empty("d");
        for (id, start) in [("a", 0), ("b", 1_000_000)] {
            draft.tracks[0]
                .segments
                .push(Segment::new(id, "m", TimeRange::new(start, 1_000_000)));
        }
        let mut session = Session::open(draft);
        let revision = session.revision();
        session
            .apply(
                revision,
                &[Request::SetAdjust {
                    segment_id: "a".into(),
                    material_id: MaterialId::new("e"),
                    key: "contrast".to_owned(),
                    value: 0.4,
                }],
            )
            .unwrap();
        let a = SegmentId::new("a");
        assert!(saved_grade(session.draft(), &SegmentId::new("b"), "x").is_none());
        let grade = saved_grade(session.draft(), &a, "Warm").unwrap();
        // Through the file and back.
        let read = read_grades(&write_grades(std::slice::from_ref(&grade)));
        assert_eq!(read, vec![grade.clone()]);
        assert!(read_grades(b"not json").is_empty());
        let mut count = 0;
        let request = grade_request(&read[0], &[SegmentId::new("b")], &mut |prefix| {
            count += 1;
            format!("{prefix}-{count}")
        });
        let revision = session.revision();
        session.apply(revision, &[request]).unwrap();
        let draft = session.draft();
        assert_eq!(grade_parts(draft, &SegmentId::new("b")).len(), 1);
    }
}
