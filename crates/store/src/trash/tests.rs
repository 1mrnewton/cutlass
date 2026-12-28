use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    BESIDE, NOTE, Note, PROJECT, delete_trashed, empty_trash, keep_beside, list_trash,
    restore_project, trash_project,
};
use crate::{create_project, list_projects, listed_project, rename_project};

/// A projects folder and a trash folder beside it.
struct Home {
    path: PathBuf,
    projects: PathBuf,
    trash: PathBuf,
}

impl Home {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-trash-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        let path = path.canonicalize().unwrap();
        Self {
            projects: path.join("Projects"),
            trash: path.join("Trash"),
            path,
        }
    }

    fn project(&self, name: &str) -> PathBuf {
        let made = create_project(&self.projects).unwrap();
        rename_project(&made, name).unwrap();
        fs::write(made.join("take.wav"), name).unwrap();
        made
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn a_project_goes_to_the_trash_and_back_whole() {
    let home = Home::new();
    let project = home.project("Lake");
    let entry = trash_project(&project, &home.trash).unwrap();
    assert!(!project.exists());
    assert!(list_projects(&home.projects).is_empty());
    let listed = list_trash(&home.trash);
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].project.name, "Lake");
    assert_eq!(listed[0].entry, entry);
    let back = restore_project(&entry, &home.projects).unwrap();
    assert_eq!(back, project);
    assert_eq!(fs::read(back.join("take.wav")).unwrap(), b"Lake");
    assert!(!entry.exists());
    assert!(list_trash(&home.trash).is_empty());
}

#[test]
fn a_restored_project_never_takes_the_place_of_another() {
    let home = Home::new();
    let old = home.project("Old");
    let entry = trash_project(&old, &home.trash).unwrap();
    // The freed folder name is used again.
    let new = home.project("New");
    assert_eq!(new, old);
    let back = restore_project(&entry, &home.projects).unwrap();
    assert_ne!(back, new);
    assert_eq!(fs::read(new.join("take.wav")).unwrap(), b"New");
    assert_eq!(fs::read(back.join("take.wav")).unwrap(), b"Old");
}

#[test]
fn a_project_whose_folder_or_note_is_gone_goes_back_among_the_others() {
    let home = Home::new();
    let elsewhere = home.path.join("Drive");
    let made = create_project(&elsewhere).unwrap();
    let entry = trash_project(&made, &home.trash).unwrap();
    fs::remove_dir(&elsewhere).unwrap();
    let back = restore_project(&entry, &home.projects).unwrap();
    assert!(back.starts_with(&home.projects));

    let entry = trash_project(&home.project("Lake"), &home.trash).unwrap();
    fs::write(entry.join(NOTE), b"{ torn").unwrap();
    assert_eq!(list_trash(&home.trash).len(), 1);
    let back = restore_project(&entry, &home.projects).unwrap();
    assert_eq!(listed_project(&back).unwrap().name, "Lake");
}

#[test]
fn only_projects_in_the_trash_are_deleted_for_good() {
    let home = Home::new();
    let kept = home.project("Kept");
    let first = trash_project(&home.project("First"), &home.trash).unwrap();
    let second = trash_project(&home.project("Second"), &home.trash).unwrap();
    assert_ne!(first, second);
    assert!(delete_trashed(&kept).is_err());
    delete_trashed(&first).unwrap();
    assert!(!first.exists());
    let photos = home.trash.join("Photos");
    fs::create_dir(&photos).unwrap();
    empty_trash(&home.trash).unwrap();
    assert!(list_trash(&home.trash).is_empty());
    assert!(!second.exists());
    assert!(photos.is_dir() && kept.is_dir());
    // A folder that holds no project is not taken either.
    assert!(trash_project(&photos, &home.trash).is_err());
    assert!(photos.is_dir());
}

/// What a project on another drive goes through, where a rename to the
/// trash folder is refused.
#[test]
fn a_project_from_another_drive_is_kept_there() {
    let home = Home::new();
    for restore in [true, false] {
        let project = home.project("Far");
        let entry = home.trash.join("1");
        fs::create_dir_all(&entry).unwrap();
        keep_beside(&project, &entry).unwrap();
        assert!(!project.exists());
        assert!(!entry.join(PROJECT).exists());
        assert!(list_projects(&home.projects).is_empty());
        assert_eq!(list_trash(&home.trash)[0].project.name, "Far");
        if restore {
            assert_eq!(restore_project(&entry, &home.path).unwrap(), project);
            fs::remove_dir_all(&project).unwrap();
        } else {
            delete_trashed(&entry).unwrap();
        }
        assert!(!home.projects.join(BESIDE).exists());
        assert!(!entry.exists());
    }
}

#[test]
fn a_note_that_names_another_folder_does_not_get_it_deleted() {
    let home = Home::new();
    let mine = home.project("Mine");
    let entry = home.trash.join("1");
    fs::create_dir_all(&entry).unwrap();
    Note::write(&entry, &mine, Some(&mine)).unwrap();
    assert!(list_trash(&home.trash).is_empty());
    assert!(delete_trashed(&entry).is_err());
    empty_trash(&home.trash).unwrap();
    assert!(mine.join("take.wav").is_file());
}
