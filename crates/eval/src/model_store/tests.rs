use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_glb::testing::{Glb, cube, triangle};
use cutlass_model::{Draft, MaterialVideo, Micros};
use serde_json::json;

use super::{
    Models, PLACES, Place, READERS, locked, model_motions, model_problem, read_model,
    read_model_motions, store,
};
use crate::ModelMotion;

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

/// The preview says what is wrong with it, and a person puts it right in
/// another app, not with an edit here.
#[test]
fn a_file_put_right_is_read_again_for_a_preview_with_no_edit_made() {
    let folder = Folder::new();
    let path = folder.file("mended.glb", b"not a model");
    let models = Models::default();
    assert!(models.get(&path, true).is_none());
    assert!(models.get(&path, false).is_none());
    assert!(!models.take_waiting(), "known to be broken");
    folder.file("mended.glb", &triangle().bytes());
    // An export goes on as it began.
    assert!(models.get(&path, true).is_none());
    assert_eq!(reads(&path), 1);
    assert!(models.get(&path, false).is_none());
    assert!(models.take_waiting(), "it is on its way");
    assert!(models.get(&path, true).is_some());
    assert!(models.get(&path, false).is_some());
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

#[test]
fn a_long_compound_has_read_only_what_it_is_about_to_play() {
    let folder = Folder::new();
    let paths: Vec<PathBuf> = (0..5)
        .map(|at| folder.file(&format!("{at}.glb"), &triangle().bytes()))
        .collect();
    let named: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let mut inner = using(&named);
    for (at, path) in (0..).zip(&paths) {
        let id = path.to_string_lossy();
        let target = cutlass_model::TimeRange::new(at * 2_000_000, 2_000_000);
        let mut segment = cutlass_model::Segment::new(id.as_ref(), id.as_ref(), target);
        segment.source_range = Some(cutlass_model::TimeRange::new(0, 2_000_000));
        inner.tracks[0].segments.push(segment);
    }
    let mut outer = crate::nested::grouped(inner, "outer");
    let group = &mut outer.tracks[0].segments[0];
    group.target = cutlass_model::TimeRange::new(2_000_000, 10_000_000);
    group.source_range = Some(cutlass_model::TimeRange::new(0, 10_000_000));
    let models = Models::default();
    let asked = Arc::new(AtomicU64::new(0));
    models.set_gate(Some(Arc::new({
        let asked = Arc::clone(&asked);
        move |_| {
            asked.fetch_add(1, Ordering::Relaxed);
            true
        }
    })));
    let read = || paths.iter().map(|path| reads(path)).collect::<Vec<_>>();
    models.preroll(None, &outer, Micros(1_500_000), Micros(2_500_000));
    assert_eq!(read(), [1, 0, 0, 0, 0]);
    models.preroll(None, &outer, Micros(3_500_000), Micros(4_500_000));
    assert_eq!(read(), [1, 1, 0, 0, 0]);
    // The GPU is asked to have those alone, once they are read.
    for path in &paths[..2] {
        read_model(path).unwrap();
    }
    asked.store(0, Ordering::Relaxed);
    models.preroll(None, &outer, Micros(3_500_000), Micros(4_500_000));
    assert_eq!(asked.load(Ordering::Relaxed), 2);
}

#[test]
fn past_what_they_may_take_the_models_shown_longest_ago_go() {
    let folder = Folder::new();
    let paths: Vec<PathBuf> = (0..4)
        .map(|at| folder.file(&format!("{at}.glb"), &triangle().bytes()))
        .collect();
    let one = read_model(&paths[0]).unwrap().bytes();
    let models = Models::default();
    models.hold_at_most(one * 2);
    let holds = |wanted: &[usize]| {
        let wanted: std::collections::HashSet<_> =
            wanted.iter().map(|at| paths[*at].clone()).collect();
        assert_eq!(models.holding(), wanted);
    };
    let frame = |shows: &[usize]| {
        models.next_frame();
        for at in shows {
            assert!(models.get(&paths[*at], true).is_some());
        }
    };
    frame(&[0]);
    frame(&[1]);
    frame(&[2]);
    holds(&[0, 1, 2]);
    // The next frame lets go of the oldest, and what is let go is freed.
    frame(&[2]);
    holds(&[1, 2]);
    assert!(super::held_model(&paths[0]).is_none());
    // One frame may show more than that, and keeps them while it does.
    let before: Vec<usize> = paths.iter().map(|path| reads(path)).collect();
    for _ in 0..5 {
        frame(&[0, 1, 2, 3]);
    }
    holds(&[0, 1, 2, 3]);
    let after: Vec<usize> = paths.iter().map(|path| reads(path)).collect();
    assert_eq!(after, [before[0] + 1, before[1], before[2], before[3] + 1]);
    // One read ahead of time counts, and is not let go before it is shown.
    frame(&[3]);
    frame(&[3]);
    holds(&[2, 3]);
    let mut draft = using(&[&paths[1]]);
    let id = paths[1].to_string_lossy();
    let mut soon = cutlass_model::Segment::new(
        id.as_ref(),
        id.as_ref(),
        cutlass_model::TimeRange::new(0, 1_000_000),
    );
    soon.source_range = Some(cutlass_model::TimeRange::new(0, 1_000_000));
    draft.tracks[0].segments.push(soon);
    models.preroll(None, &draft, Micros(0), Micros(1_000_000));
    read_model(&paths[1]).unwrap();
    frame(&[3]);
    holds(&[1, 3]);
}

#[test]
fn models_read_ahead_and_drawn_from_elsewhere_are_let_go_too() {
    let folder = Folder::new();
    let paths: Vec<PathBuf> = (0..6)
        .map(|at| folder.file(&format!("{at}.glb"), &triangle().bytes()))
        .collect();
    let named: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let mut draft = using(&named);
    for (at, path) in (0..).zip(&paths) {
        let id = path.to_string_lossy();
        let target = cutlass_model::TimeRange::new(at * 1_000_000, 1_000_000);
        let mut segment = cutlass_model::Segment::new(id.as_ref(), id.as_ref(), target);
        segment.source_range = Some(cutlass_model::TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
    }
    let models = Models::default();
    models.hold_at_most(read_model(&paths[0]).unwrap().bytes() * 2);
    // No frame is drawn from these: a render plays, or a pre-processed clip.
    let mut most = 0;
    for tick in 0..55 {
        let now = tick * 100_000;
        models.preroll(None, &draft, Micros(now), Micros(now + 500_000));
        // What the coming half second plays is there, and never let go.
        for time in [now, now + 499_999] {
            if let Some(path) = paths.get((time / 1_000_000) as usize) {
                read_model(path).unwrap();
                assert!(
                    models.holding().contains(path),
                    "{tick}: {}",
                    path.display()
                );
            }
        }
        most = most.max(models.holding().len());
    }
    assert!(most <= 3, "{most} models held at once");
    for path in &paths {
        assert_eq!(reads(path), 1 + usize::from(path == &paths[0]));
    }
}

/// A triangle with an animation of each length, called as it says.
fn moving(list: &[(&str, f32)]) -> Glb {
    let mut glb = triangle();
    for (name, seconds) in list {
        let times = glb.floats(&[[0.0], [*seconds]]);
        let places = glb.floats(&[[0.0; 3], [1.0; 3]]);
        glb.push(
            "animations",
            json!({
                "name": name,
                "samplers": [{"input": times, "output": places}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
            }),
        );
    }
    glb
}

#[test]
fn a_models_animations_are_listed_by_number_name_and_length() {
    let folder = Folder::new();
    let glb = moving(&[("Walk", 1.5), ("", 2.0), ("  ", 0.5), (" Walk", 4.0)]);
    let path = folder.file("fox.glb", &glb.bytes());
    let motions = read_model_motions(&path).unwrap();
    let motion = |index, name: &str, seconds| ModelMotion {
        index,
        name: name.to_owned(),
        seconds,
    };
    assert_eq!(
        motions[..],
        [
            motion(0, "Walk", 1.5),
            motion(1, "Animation 2", 2.0),
            motion(2, "Animation 3", 0.5),
            motion(3, "Walk", 4.0),
        ]
    );
    // Nobody holds the model now, and it is not read again for the list.
    assert_eq!(model_motions(&path).unwrap(), motions);
    assert_eq!(read_model_motions(&path).unwrap(), motions);
    assert_eq!(reads(&path), 1);
    // Another file in its place has its own.
    folder.file("fox.glb", &triangle().bytes());
    assert!(read_model_motions(&path).unwrap().is_empty());
    assert_eq!(reads(&path), 2);
}

#[test]
fn a_model_read_for_one_picture_is_shared_while_held_and_let_go_after() {
    let folder = Folder::new();
    let path = folder.file("car.glb", &triangle().bytes());
    let model = read_model(&path).unwrap();
    assert!(Arc::ptr_eq(&model, &read_model(&path).unwrap()));
    assert_eq!((Arc::strong_count(&model), reads(&path)), (1, 1));
    drop(model);
    read_model(&path).unwrap();
    assert_eq!(reads(&path), 2);
    let broken = folder.file("broken.glb", b"no");
    assert_eq!(read_model(&broken).unwrap_err(), "this is not a GLB file");
    let gone = read_model(&folder.0.join("gone.glb")).unwrap_err();
    assert_eq!(gone, "the file is missing");
}

#[test]
fn a_picker_is_never_kept_waiting_for_a_models_animations() {
    let folder = Folder::new();
    let path = folder.file("slow.glb", &moving(&[("Run", 1.0)]).bytes());
    let held = busy();
    for _ in 0..3 {
        assert_eq!(model_motions(&path), None);
    }
    drop(held);
    let motions = loop {
        match model_motions(&path) {
            Some(motions) => break motions,
            None => std::thread::yield_now(),
        }
    };
    assert_eq!(motions[0].name, "Run");
    assert_eq!(reads(&path), 1);

    let broken = folder.file("broken.glb", b"no");
    assert_eq!(
        read_model_motions(&broken).unwrap_err(),
        "this is not a GLB file"
    );
    assert!(model_motions(&broken).unwrap().is_empty());
    let gone = folder.0.join("gone.glb");
    assert_eq!(
        read_model_motions(&gone).unwrap_err(),
        "the file is missing"
    );
    assert!(model_motions(&gone).unwrap().is_empty());
}

/// A picker that asks just as the file has been read finds its animations:
/// it once looked for them, and asked for the file, as two steps, and the
/// file was read again when its reader ended between the two.
#[test]
fn a_picker_that_asks_as_the_reading_ends_has_the_file_read_once() {
    let folder = Folder::new();
    let bytes = moving(&[("Run", 1.0)]).bytes();
    for index in 0..400 {
        let path = folder.file(&format!("{index}.glb"), &bytes);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| while model_motions(&path).is_none() {});
            }
        });
        assert_eq!(reads(&path), 1, "file {index}");
    }
}
