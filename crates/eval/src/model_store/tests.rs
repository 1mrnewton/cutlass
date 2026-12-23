use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_glb::testing::{cube, triangle};
use cutlass_model::{Draft, MaterialVideo, Micros};
use serde_json::json;

use super::{Models, PLACES, Place, READERS, locked, model_problem, store};

/// A folder of a test's own.
pub(crate) struct Folder(pub(crate) PathBuf);

impl Folder {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let at = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("cutlass-eval-model-{}-{at}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    pub(crate) fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn reads(path: &Path) -> usize {
    locked(store()).reads.get(path).copied().unwrap_or(0)
}

/// Keeps every reader busy until it is dropped, as large files would.
pub(crate) fn busy() -> Vec<Place> {
    (0..READERS).map(|_| Place::take()).collect()
}

fn using(paths: &[&Path]) -> Draft {
    let mut draft = Draft::empty("D");
    for path in paths {
        draft.materials.videos.push(MaterialVideo {
            id: path.to_string_lossy().as_ref().into(),
            path: path.to_string_lossy().into_owned(),
            ..MaterialVideo::default()
        });
    }
    draft
}

#[test]
fn a_file_is_read_once_for_every_draft_and_revision_that_uses_it() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &triangle().bytes());
    let other = folder.file("b.glb", &triangle().bytes());
    let (preview, export) = (Models::default(), Models::default());
    let draft = using(&[&path]);
    let first = preview.get(&path, true).expect("read");
    for _ in 0..5 {
        preview.next_revision(None, &draft);
        assert!(Arc::ptr_eq(&first, &preview.get(&path, true).unwrap()));
    }
    assert!(Arc::ptr_eq(&first, &export.get(&path, true).unwrap()));
    assert_eq!(reads(&path), 1);
    // One the draft no longer uses is let go.
    let gone = Arc::downgrade(&preview.get(&other, true).unwrap());
    assert!(gone.upgrade().is_some());
    preview.next_revision(None, &draft);
    assert!(gone.upgrade().is_none());
    // The one it does use goes with the last draft that has it.
    let gone = Arc::downgrade(&first);
    drop(first);
    preview.clear();
    assert!(gone.upgrade().is_some());
    export.clear();
    assert!(gone.upgrade().is_none());
    // And is read again when it is wanted again.
    assert!(preview.get(&path, true).is_some());
    assert_eq!(reads(&path), 2);
}

#[test]
fn a_caller_who_cannot_wait_is_answered_while_the_file_is_read() {
    let folder = Folder::new();
    let path = folder.file("slow.glb", &cube(json!({})).bytes());
    let models = Models::default();
    let draft = using(&[&path]);
    let held = busy();
    assert!(models.get(&path, false).is_none());
    assert!(models.take_waiting());
    assert!(!models.take_waiting(), "said once");
    // An edit meanwhile does not start it over.
    models.next_revision(None, &draft);
    assert!(models.get(&path, false).is_none());
    assert_eq!(reads(&path), 1);
    assert_eq!(model_problem(&path), None);
    drop(held);
    // One who waits gets the same reading.
    let read = models.get(&path, true).expect("read");
    assert!(Arc::ptr_eq(&read, &models.get(&path, false).unwrap()));
    assert!(models.take_waiting());
    assert!(models.get(&path, false).is_some());
    assert!(!models.take_waiting());
    assert_eq!(reads(&path), 1);
}

#[test]
fn a_file_that_does_not_read_is_remembered_until_it_changes() {
    let folder = Folder::new();
    let path = folder.file("broken.glb", b"not a model");
    let models = Models::default();
    let draft = using(&[&path]);
    for _ in 0..3 {
        assert!(models.get(&path, true).is_none());
        models.next_revision(None, &draft);
    }
    assert!(Models::default().get(&path, true).is_none());
    assert_eq!(reads(&path), 1);
    assert_eq!(
        model_problem(&path).as_deref(),
        Some("this is not a GLB file")
    );
    folder.file("broken.glb", &triangle().bytes());
    assert_eq!(model_problem(&path), None);
    models.next_revision(None, &draft);
    assert!(models.get(&path, true).is_some());
    assert_eq!(reads(&path), 2);
}

#[test]
fn a_missing_file_is_looked_for_each_time_and_a_folder_is_none() {
    let folder = Folder::new();
    let models = Models::default();
    let path = folder.0.join("late.glb");
    assert!(models.get(&path, true).is_none());
    assert!(models.get(&path, false).is_none());
    assert!(!models.take_waiting(), "nothing is on its way");
    assert_eq!(model_problem(&path).as_deref(), Some("the file is missing"));
    std::fs::create_dir(&path).unwrap();
    assert!(models.get(&path, true).is_none());
    std::fs::remove_dir(&path).unwrap();
    folder.file("late.glb", &triangle().bytes());
    assert!(models.get(&path, true).is_some());
}

#[test]
fn what_plays_soon_is_read_ahead_of_time_and_no_more() {
    let folder = Folder::new();
    let soon = folder.file("soon.glb", &triangle().bytes());
    let later = folder.file("later.glb", &triangle().bytes());
    let mut draft = using(&[&soon, &later]);
    for (path, start) in [(&soon, 1_000_000), (&later, 9_000_000)] {
        let id = path.to_string_lossy();
        let mut segment = cutlass_model::Segment::new(
            id.as_ref(),
            id.as_ref(),
            cutlass_model::TimeRange::new(start, 1_000_000),
        );
        segment.source_range = Some(cutlass_model::TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
    }
    let models = Models::default();
    models.preroll(None, &draft, Micros(0), Micros(2_000_000));
    assert_eq!((reads(&soon), reads(&later)), (1, 0));
    assert!(!models.take_waiting(), "nobody saw it missing");
    assert!(*locked(&PLACES.taken) <= READERS);
}
