//! Colour presets: a clip's colour work kept by name with "Save as
//! preset", for every project, in one file in the Cutlass folder.
//!
//! A preset holds the parts as the clip had them (the Adjust sliders,
//! HSL, curves, wheels and LUT). Putting one on clips is one
//! `SetGrade` request, so every shell does it the same way.

use std::path::PathBuf;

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

/// The colour presets kept with "Save as preset", oldest first, and the
/// file they are kept in under the Cutlass folder. Every shell keeps them
/// here, so a preset saved on one is on the shelf of every other on that
/// machine.
///
/// It keeps them as the desktop has until now: the file is read once, and
/// each change writes the whole list the shelf holds.
#[derive(Clone, Debug, Default)]
pub struct GradeShelf {
    file: Option<PathBuf>,
    grades: Vec<SavedGrade>,
    /// The file was there and did not read, so `grades` is not what it
    /// holds and must not be written in its place.
    unread: bool,
}

impl GradeShelf {
    /// The presets in `file`, kept there from now on. A file that is not
    /// there yet holds none. One that is there and cannot be read shows
    /// none either, and is read again before anything is written to it.
    #[must_use]
    pub fn open(file: PathBuf) -> Self {
        let read = crate::read_preset_file(&file);
        Self {
            unread: read.is_err(),
            grades: read
                .ok()
                .flatten()
                .map(|bytes| read_grades(&bytes))
                .unwrap_or_default(),
            file: Some(file),
        }
    }

    /// Whether the file was there and could not be read, so the shelf
    /// shows no presets though the file may hold some.
    #[must_use]
    pub fn unread(&self) -> bool {
        self.unread
    }

    /// Before a change: read a file that did not read the last time. `Err`
    /// when it still does not, so that nothing is written over it.
    fn read_again(&mut self) -> Result<(), String> {
        let (true, Some(file)) = (self.unread, &self.file) else {
            return Ok(());
        };
        let bytes = crate::read_preset_file(file).map_err(|error| {
            format!(
                "the presets were not saved: the file they are kept in could not be read: {error}"
            )
        })?;
        self.grades = bytes.map(|bytes| read_grades(&bytes)).unwrap_or_default();
        self.unread = false;
        Ok(())
    }

    /// The presets, oldest first.
    #[must_use]
    pub fn grades(&self) -> &[SavedGrade] {
        &self.grades
    }

    /// Keep the colour work of clip `segment_id`, named after how many
    /// presets there are, and return its name. `Err` names why: the clip
    /// has no colour work, or the file was not written.
    pub fn keep(&mut self, draft: &Draft, segment_id: &SegmentId) -> Result<String, String> {
        self.read_again()?;
        let name = format!("Preset {}", self.grades.len() + 1);
        let grade = saved_grade(draft, segment_id, &name)
            .ok_or_else(|| "the clip has no colour work to keep".to_owned())?;
        self.grades.push(grade);
        // A preset that was not written is not on the shelf either.
        if let Err(error) = self.write() {
            self.grades.pop();
            return Err(error);
        }
        Ok(name)
    }

    /// Forget preset `index`.
    pub fn forget(&mut self, index: usize) -> Result<(), String> {
        self.read_again()?;
        if index >= self.grades.len() {
            return Err("no such preset".to_owned());
        }
        let grade = self.grades.remove(index);
        // One that is still in the file stays on the shelf.
        let written = self.write();
        if written.is_err() {
            self.grades.insert(index, grade);
        }
        written
    }

    fn write(&self) -> Result<(), String> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        crate::write_preset_file(file, &write_grades(&self.grades))
            .map_err(|error| format!("the presets were not saved: {error}"))
    }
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

    /// A draft with two clips: `a`, its contrast at `contrast`, and `b`
    /// with no colour work.
    fn graded(contrast: f64) -> Draft {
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
                    value: contrast,
                }],
            )
            .unwrap();
        session.draft().clone()
    }

    /// An empty folder of this test's own.
    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("cutlass-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    /// The names of the presets `file` holds, oldest first.
    fn names_in(file: &std::path::Path) -> Vec<String> {
        GradeShelf::open(file.to_path_buf())
            .grades()
            .iter()
            .map(|grade| grade.name.clone())
            .collect()
    }

    #[test]
    fn a_shelf_keeps_its_presets_in_its_file() {
        let folder = folder("grade-shelf");
        let file = folder.join("Presets").join("colour.json");
        let draft = graded(0.4);
        let (a, b) = (SegmentId::new("a"), SegmentId::new("b"));
        let mut shelf = GradeShelf::open(file.clone());
        assert!(shelf.grades().is_empty() && !shelf.unread());
        // A clip with no colour work has none to keep, and neither has a
        // clip that is not there. Nothing is written for them.
        let refused = shelf.keep(&draft, &b).unwrap_err();
        assert!(refused.contains("no colour work"), "{refused}");
        assert!(shelf.keep(&draft, &"nope".into()).is_err());
        assert!(!file.exists());

        assert_eq!(shelf.keep(&draft, &a).as_deref(), Ok("Preset 1"));
        let again = GradeShelf::open(file.clone());
        assert_eq!(again.grades(), shelf.grades());
        assert_eq!(again.grades()[0].name, "Preset 1");
        assert_eq!(again.grades()[0].parts, grade_parts(&draft, &a));
        // The file is replaced, never written over, so a full disk cannot
        // cut it short: a second name still has the preset.
        let old = folder.join("old");
        std::fs::hard_link(&file, &old).unwrap();
        shelf.forget(0).unwrap();
        assert_eq!(GradeShelf::open(old).grades().len(), 1);
        assert!(shelf.forget(0).is_err());
        assert!(GradeShelf::open(file.clone()).grades().is_empty());
        // One cut short reads as empty, and the next save keeps it beside.
        std::fs::write(&file, b"{\"presets\": [{").unwrap();
        let mut cut = GradeShelf::open(file.clone());
        cut.keep(&draft, &a).unwrap();
        assert!(file.with_file_name("colour.json.damaged").exists());
        // A shelf with no file keeps its presets while it lasts.
        let mut loose = GradeShelf::default();
        assert_eq!(loose.keep(&draft, &a).as_deref(), Ok("Preset 1"));
        assert_eq!(loose.keep(&draft, &a).as_deref(), Ok("Preset 2"));
        loose.forget(0).unwrap();
        assert_eq!(loose.grades().len(), 1);
        assert_eq!(loose.grades()[0].name, "Preset 2");
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_shelf_whose_file_did_not_read_writes_nothing_over_it() {
        let folder = folder("grade-unread");
        let draft = graded(0.4);
        let a = SegmentId::new("a");
        // Two presets the user has, kept aside while the file does not read.
        let held = folder.join("held.json");
        let mut two = GradeShelf::open(held.clone());
        two.keep(&draft, &a).unwrap();
        two.keep(&draft, &a).unwrap();
        assert!(!two.unread());

        // Something is there under the name that does not read: the shelf
        // shows none, and neither a save nor a delete goes through.
        let file = folder.join("colour.json");
        std::fs::create_dir_all(&file).unwrap();
        let mut shelf = GradeShelf::open(file.clone());
        assert!(shelf.unread() && shelf.grades().is_empty());
        let refused = shelf.keep(&draft, &a).unwrap_err();
        assert!(refused.contains("could not be read"), "{refused}");
        assert!(shelf.forget(0).is_err());
        assert!(file.is_dir() && shelf.grades().is_empty());

        // The fault passes, as a lock or a bad read does: the file is read
        // before the next change, and the new preset joins the two it held.
        std::fs::remove_dir(&file).unwrap();
        std::fs::rename(&held, &file).unwrap();
        assert_eq!(shelf.keep(&draft, &a).as_deref(), Ok("Preset 3"));
        assert!(!shelf.unread());
        assert_eq!(names_in(&file), ["Preset 1", "Preset 2", "Preset 3"]);
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_change_that_was_not_written_is_not_on_the_shelf() {
        let folder = folder("grade-unkept");
        let draft = graded(0.4);
        let a = SegmentId::new("a");
        let file = folder.join("colour.json");
        let mut shelf = GradeShelf::open(file.clone());
        shelf.keep(&draft, &a).unwrap();
        let held = std::fs::read(&file).unwrap();

        // The file reads, and nothing can be written beside it: the name
        // the new file is written under is taken by a folder.
        let taken = folder.join(".colour.json.saving");
        std::fs::create_dir_all(&taken).unwrap();
        let refused = shelf.keep(&draft, &a).unwrap_err();
        assert!(refused.contains("were not saved"), "{refused}");
        assert_eq!(shelf.grades().len(), 1, "a preset not saved is shown");
        assert!(shelf.forget(0).is_err());
        assert_eq!(shelf.grades().len(), 1, "a preset still kept is hidden");
        assert_eq!(std::fs::read(&file).unwrap(), held);

        // The next save is named for what the file holds.
        std::fs::remove_dir(&taken).unwrap();
        assert_eq!(shelf.keep(&draft, &a).as_deref(), Ok("Preset 2"));
        assert_eq!(names_in(&file), ["Preset 1", "Preset 2"]);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn two_shelves_on_one_file_keep_the_presets_of_both() {
        let folder = folder("grade-two-keep");
        // A contrast no short decimal holds, so the file must hand every
        // digit of it back.
        let draft = graded(0.1 + 0.2);
        let a = SegmentId::new("a");
        let file = folder.join("Presets").join("colour.json");
        // Two Cutlass windows, each a program of its own, start on one
        // file that holds nothing yet.
        let mut first = GradeShelf::open(file.clone());
        let mut second = GradeShelf::open(file.clone());
        for _ in 0..3 {
            first.keep(&draft, &a).unwrap();
        }
        assert_eq!(names_in(&file).len(), 3);

        // The other keeps one: it joins the three, under a name none has.
        let name = second.keep(&draft, &a).unwrap();
        let mut names = names_in(&file);
        assert_eq!(
            names.len(),
            4,
            "the presets the other window kept were written over, leaving {names:?}"
        );
        assert_eq!(name, "Preset 4");
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 4, "two presets have one name");
        assert_eq!(second.grades().len(), 4, "the shelf shows what is kept");
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_shelf_forgets_its_one_preset_from_what_the_file_holds_now() {
        let folder = folder("grade-two-forget");
        let draft = graded(0.1 + 0.2);
        let a = SegmentId::new("a");
        let file = folder.join("Presets").join("colour.json");
        let mut first = GradeShelf::open(file.clone());
        first.keep(&draft, &a).unwrap();
        first.keep(&draft, &a).unwrap();
        // A second window starts with the two, and the first keeps a third.
        let mut second = GradeShelf::open(file.clone());
        first.keep(&draft, &a).unwrap();

        // The second forgets its oldest: the third, which it never showed,
        // stays.
        second.forget(0).unwrap();
        assert_eq!(names_in(&file), ["Preset 2", "Preset 3"]);
        assert_eq!(second.grades().len(), 2, "the shelf shows what is kept");

        // The first still shows all three. Its last is the one that goes,
        // though the file holds it one place earlier now, and the preset
        // the second forgot does not come back.
        first.forget(2).unwrap();
        assert_eq!(names_in(&file), ["Preset 2"]);

        // The second still shows the preset the first forgot. It is gone,
        // as was asked, and no other preset goes in its place.
        second.forget(1).unwrap();
        assert_eq!(names_in(&file), ["Preset 2"]);
        assert_eq!(second.grades().len(), 1);

        // The second forgets the last one and keeps two more, the later of
        // another contrast under the name the first still shows. The first
        // forgets the preset it shows: that one is gone, and the new preset
        // of its name is another preset, and stays.
        second.forget(0).unwrap();
        assert_eq!(second.keep(&draft, &a).as_deref(), Ok("Preset 1"));
        assert_eq!(second.keep(&graded(0.25), &a).as_deref(), Ok("Preset 2"));
        assert_eq!(first.grades().len(), 1);
        first.forget(0).unwrap();
        assert_eq!(names_in(&file), ["Preset 1", "Preset 2"]);
        assert_eq!(first.grades().len(), 2, "the shelf shows what is kept");
        let _ = std::fs::remove_dir_all(&folder);
    }
}
