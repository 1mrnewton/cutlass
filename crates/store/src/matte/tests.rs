use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::{RelightKey, relight_file};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-matte-store-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn project() -> (Temp, MatteKey) {
    let temp = Temp::new();
    let source = temp.0.join("walk.mp4");
    fs::write(&source, b"a movie").unwrap();
    let key = MatteKey {
        source,
        model: "birefnet-lite-1024".into(),
        rate: 30.0,
        picks: String::new(),
    };
    (temp, key)
}

#[test]
fn a_matte_video_serves_any_clip_inside_its_stretch_in_its_own_folder() {
    let (temp, key) = project();
    let held = TimeRange::new(1_000, 4_000);
    let file = matte_file(&temp.0, &key, &held).unwrap();
    fs::write(&file, b"matte").unwrap();
    assert!(file.starts_with(temp.0.canonicalize().unwrap().join("Resources/video_matte")));
    assert_eq!(
        find_matte(&temp.0, &key, &TimeRange::new(2_000, 1_000)),
        Some((file, held.clone()))
    );
    assert_eq!(find_matte(&temp.0, &key, &TimeRange::new(500, 1_000)), None);
    for other in [
        MatteKey {
            model: "other".into(),
            ..key.clone()
        },
        MatteKey {
            rate: 25.0,
            ..key.clone()
        },
        MatteKey {
            picks: "0123456789abcdef".into(),
            ..key.clone()
        },
    ] {
        assert_eq!(find_matte(&temp.0, &other, &held), None);
    }
}

#[test]
fn a_changed_or_missing_source_or_a_bad_stretch_finds_and_makes_nothing() {
    let (temp, key) = project();
    let held = TimeRange::new(0, 4_000);
    fs::write(matte_file(&temp.0, &key, &held).unwrap(), b"matte").unwrap();
    fs::write(&key.source, b"another movie").unwrap();
    assert_eq!(find_matte(&temp.0, &key, &held), None);
    fs::remove_file(&key.source).unwrap();
    assert!(matte_file(&temp.0, &key, &held).is_err());
    assert_eq!(find_matte(&temp.0, &key, &held), None);
    fs::write(&key.source, b"a movie").unwrap();
    assert!(matte_file(&temp.0, &key, &TimeRange::new(-1, 5)).is_err());
    assert!(matte_file(&temp.0, &key, &TimeRange::new(0, 0)).is_err());
}

#[test]
fn a_matte_video_and_a_depth_video_never_share_a_name() {
    let (temp, key) = project();
    let relight = RelightKey {
        source: key.source.clone(),
        model: key.model.clone(),
        rate: key.rate,
    };
    let held = TimeRange::new(0, 4_000);
    let a = matte_file(&temp.0, &key, &held).unwrap();
    let b = relight_file(&temp.0, &relight, &held).unwrap();
    assert_ne!(a.file_name(), b.file_name());
}

#[test]
fn only_the_mattes_kept_and_other_files_stay() {
    let (temp, key) = project();
    let used = matte_file(&temp.0, &key, &TimeRange::new(0, 1_000)).unwrap();
    let old = matte_file(&temp.0, &key, &TimeRange::new(0, 5_000)).unwrap();
    let half = old.with_extension("part");
    let other = used.with_file_name("notes.txt");
    for file in [&used, &old, &half, &other] {
        fs::write(file, b"x").unwrap();
    }
    assert_eq!(
        remove_mattes_but(&temp.0, std::slice::from_ref(&used)).unwrap(),
        2
    );
    assert!(used.is_file() && other.is_file());
    assert!(!old.exists() && !half.exists());
    assert_eq!(
        remove_mattes_but(&temp.0, std::slice::from_ref(&used)).unwrap(),
        0
    );
    let empty = Temp::new();
    assert_eq!(
        remove_mattes_but(&empty.0, &[]).unwrap(),
        0,
        "no folder yet"
    );
}

/// A project with one photo in `Resources`, marked as a template slot,
/// and the matte its Remove BG was cut with.
fn project_with_a_matte(root: &Path) -> (PathBuf, TimeRange) {
    use cutlass_model::{Draft, MaterialVideo, Micros, Segment, SlotTakes, TemplateMark};

    let path = root.join("Cut out");
    fs::create_dir_all(path.join("Resources")).unwrap();
    fs::write(path.join("Resources").join("cat.png"), b"a cat").unwrap();
    let mut draft = Draft::empty("cut-out");
    draft.name = "Cut out".to_owned();
    draft.duration = Micros(2_000_000);
    let mut photo = MaterialVideo::new("v");
    photo.kind = "photo".to_owned();
    photo.path = "Resources/cat.png".to_owned();
    draft.materials.videos.push(photo);
    let mut segment = Segment::new("a", "v", TimeRange::new(0, 2_000_000));
    segment.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
    draft.tracks[0].segments.push(segment);
    crate::Folder::new(draft).save(&path).unwrap();
    let held = TimeRange::new(0, 33_334);
    let matte = matte_file(&path, &key_in(&path), &held).unwrap();
    fs::write(matte, b"matte").unwrap();
    (path, held)
}

/// The key of the matte that cuts `Resources/cat.png` in `project`.
fn key_in(project: &Path) -> MatteKey {
    MatteKey {
        source: project.join("Resources").join("cat.png"),
        model: "birefnet-lite-1024".into(),
        rate: 30.0,
        picks: String::new(),
    }
}

#[test]
fn a_project_made_from_a_template_has_the_mattes_its_clips_are_cut_with() {
    let temp = Temp::new();
    let (project, held) = project_with_a_matte(&temp.0);
    let template =
        crate::save_as_template(&project, &temp.0.join("Templates"), "Cut out", "").unwrap();
    assert!(find_matte(&template, &key_in(&template), &held).is_some());
    let used = crate::use_template(&template, &temp.0.join("Projects")).unwrap();
    let (matte, range) = find_matte(&used, &key_in(&used), &held).expect("the matte came along");
    assert_eq!(range, held);
    assert_eq!(fs::read(matte).unwrap(), b"matte");
    // The photo kept its time, which the matte's name is made from.
    let changed = |project: &Path| {
        fs::metadata(key_in(project).source)
            .unwrap()
            .modified()
            .unwrap()
    };
    assert_eq!(changed(&used), changed(&template));
}

#[test]
fn a_project_made_from_a_template_has_what_ai_remove_filled() {
    use crate::{RemoveKey, find_removed, removed_file};

    let temp = Temp::new();
    let (project, held) = project_with_a_matte(&temp.0);
    let key = |project: &Path| RemoveKey {
        source: key_in(project).source,
        method: "m".into(),
        removal: "picks".into(),
    };
    let fill = removed_file(&project, &key(&project), &held).unwrap();
    fs::write(fill, b"filled").unwrap();
    let template =
        crate::save_as_template(&project, &temp.0.join("Templates"), "Cut out", "").unwrap();
    let used = crate::use_template(&template, &temp.0.join("Projects")).unwrap();
    let (fill, range) = find_removed(&used, &key(&used), &held).expect("the fill came along");
    assert_eq!(range, held);
    assert_eq!(fs::read(fill).unwrap(), b"filled");

    // Put in another project, it is among what a caller takes back out.
    let other = temp.0.join("Other");
    fs::create_dir_all(&other).unwrap();
    let inside = crate::template_inside(&template, &other).unwrap();
    let (fill, _) = find_removed(&other, &key(&other), &held).expect("the fill came along");
    assert!(inside.copied.contains(&fill));
}

#[test]
fn a_template_put_in_a_project_brings_its_mattes_and_takes_them_back_out() {
    let temp = Temp::new();
    let (project, held) = project_with_a_matte(&temp.0);
    let template =
        crate::save_as_template(&project, &temp.0.join("Templates"), "Cut out", "").unwrap();
    let other = temp.0.join("Other");
    fs::create_dir_all(&other).unwrap();
    let inside = crate::template_inside(&template, &other).unwrap();
    let (matte, _) = find_matte(&other, &key_in(&other), &held).expect("the matte came along");
    // A caller that does not place the template removes what was copied.
    assert!(inside.copied.contains(&matte));
    // Put in again, the matte already there is left as it is.
    fs::write(&matte, b"kept").unwrap();
    crate::template_inside(&template, &other).unwrap();
    assert_eq!(fs::read(&matte).unwrap(), b"kept");
}

#[test]
fn carrying_mattes_copies_only_finished_videos_and_follows_no_link() {
    let temp = Temp::new();
    let from = temp.0.join("from");
    let to = temp.0.join("to");
    let mattes = from.join("Resources").join("video_matte");
    fs::create_dir_all(&mattes).unwrap();
    fs::create_dir_all(&to).unwrap();
    fs::write(temp.0.join("private.mp4"), b"private").unwrap();
    fs::write(mattes.join("0123-0-10.mp4"), b"matte").unwrap();
    fs::write(mattes.join("0123-0-20.part"), b"half").unwrap();
    fs::write(mattes.join("notes.txt"), b"notes").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(temp.0.join("private.mp4"), mattes.join("link.mp4")).unwrap();
    let copied = carry_mattes(&from, &to).unwrap();
    let folder = to.canonicalize().unwrap().join("Resources/video_matte");
    assert_eq!(copied, [folder.join("0123-0-10.mp4")]);
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
    // A template with no mattes brings none and makes no folder.
    let bare = temp.0.join("bare");
    fs::create_dir_all(&bare).unwrap();
    assert!(carry_mattes(&to, &bare).is_ok_and(|copied| copied.len() == 1));
    let empty = temp.0.join("empty");
    fs::create_dir_all(&empty).unwrap();
    assert_eq!(
        carry_mattes(&temp.0.join("missing"), &empty).unwrap(),
        Vec::<PathBuf>::new()
    );
    assert!(!empty.join("Resources").exists());
}

#[test]
fn a_matte_left_half_copied_does_not_stand_in_for_the_whole_one() {
    let temp = Temp::new();
    let from = temp.0.join("from");
    let to = temp.0.join("to");
    let mattes = from.join("Resources").join("video_matte");
    let folder = to.join("Resources").join("video_matte");
    fs::create_dir_all(&mattes).unwrap();
    fs::create_dir_all(&folder).unwrap();
    fs::write(mattes.join("0123-0-10.mp4"), b"the whole matte").unwrap();
    // A copy that was cut short, as by a full disk or a kill, is under
    // the name nothing reads.
    fs::write(folder.join("0123-0-10.mp4.part"), b"the wh").unwrap();
    let copied = carry_mattes(&from, &to).unwrap();
    let copy = to
        .canonicalize()
        .unwrap()
        .join("Resources/video_matte/0123-0-10.mp4");
    assert_eq!(copied, std::slice::from_ref(&copy));
    assert_eq!(fs::read(&copy).unwrap(), b"the whole matte");
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 1, "the part stayed");
}

#[cfg(unix)]
#[test]
fn a_carry_that_fails_takes_back_the_mattes_it_copied() {
    use std::os::unix::fs::PermissionsExt;

    let temp = Temp::new();
    let from = temp.0.join("from");
    let to = temp.0.join("to");
    let mattes = from.join("Resources").join("video_matte");
    let folder = to.join("Resources").join("video_matte");
    fs::create_dir_all(&mattes).unwrap();
    fs::create_dir_all(&folder).unwrap();
    // One was in the project before, and is not this carry's to remove.
    fs::write(folder.join("before-0-10.mp4"), b"before").unwrap();
    for n in 0..24 {
        fs::write(mattes.join(format!("{n:04}-0-10.mp4")), b"matte").unwrap();
    }
    // One of them cannot be read, wherever the folder lists it.
    let unread = mattes.join("0011-0-10.mp4");
    fs::set_permissions(&unread, fs::Permissions::from_mode(0o000)).unwrap();
    if fs::read(&unread).is_ok() {
        // Whoever runs this reads anything: nothing fails to copy.
        return;
    }
    let error = carry_mattes(&from, &to).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }), "{error}");
    let left: Vec<_> = fs::read_dir(&folder)
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(left, ["before-0-10.mp4"], "copies of a failed carry stayed");

    // Once it can be read, every matte comes, whole.
    fs::set_permissions(&unread, fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(carry_mattes(&from, &to).unwrap().len(), 24);
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 25);
}
