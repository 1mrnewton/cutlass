use std::fs;
use std::path::{Path, PathBuf};

use cutlass_model::Draft;

use super::super::tests::Temp;
use super::super::{Folder, open};
use crate::{RepairNote, StoreError, list_projects, listed_project};

const TIMELINE: &str = "Timelines/D/draft_info.json";

/// A saved project whose cut is named "Film", with every file a save writes.
fn saved(temp: &Temp) -> PathBuf {
    let root = temp.path.join("project");
    let mut draft = Draft::empty("D");
    draft.name = "Film".to_owned();
    let mut folder = Folder::new(draft);
    folder.set_linkage_enabled(true);
    folder.virtual_store = Some(cutlass_model::VirtualStore::default());
    folder
        .sidecars
        .insert("notes.json".to_owned(), serde_json::json!({"a": 1}));
    folder.save(&root).unwrap();
    root
}

fn cut_in_half(path: &Path) -> Vec<u8> {
    let bytes = fs::read(path).unwrap();
    let half = bytes[..bytes.len() / 2].to_vec();
    fs::write(path, &half).unwrap();
    half
}

fn damaged(file: &str) -> RepairNote {
    RepairNote::DamagedFile {
        file: file.to_owned(),
    }
}

#[test]
fn one_damaged_file_leaves_the_project_listed_and_opening() {
    for file in [
        "draft_info.json",
        "project.json",
        "timeline_layout.json",
        "draft_meta_info.json",
        "draft_biz_config.json",
        "draft_virtual_store.json",
        "common_attachment/attachment_id_mapping.json",
        "common_attachment/notes.json",
        TIMELINE,
    ] {
        for empty in [false, true] {
            let temp = Temp::new();
            let root = saved(&temp);
            let path = root.join(file);
            let left = if empty {
                fs::write(&path, b"").unwrap();
                Vec::new()
            } else {
                cut_in_half(&path)
            };
            // Listing reads and changes nothing.
            let listed = list_projects(&temp.path);
            assert_eq!(listed.len(), 1, "{file}");
            assert_eq!(listed[0].name, "Film", "{file}");
            assert_eq!(fs::read(&path).unwrap(), left, "{file}");

            let opened = open(&root).unwrap();
            assert!(opened.report.contains(&damaged(file)), "{file}");
            let mut folder = opened.folder;
            assert_eq!(folder.draft.name, "Film", "{file}");
            assert_eq!(folder.project.main_timeline_id, "D", "{file}");

            // A save makes it whole, and what was left of a file that the
            // save writes over is still there.
            folder.draft.name = "Edited".to_owned();
            folder.save(&root).unwrap();
            let again = open(&root).unwrap();
            assert_eq!(again.folder.draft.name, "Edited", "{file}");
            if file.ends_with("notes.json") {
                assert_eq!(fs::read(&path).unwrap(), left, "a save left it alone");
            } else {
                assert!(!again.report.contains(&damaged(file)), "{file}");
                let kept = root.join(format!("{file}.damaged"));
                assert_eq!(fs::read(kept).unwrap(), left, "{file}");
            }
        }
    }
}

#[test]
fn a_cut_damaged_in_two_places_is_read_from_the_third() {
    let places = ["draft_info.json", TIMELINE, "draft_info.json.bak"];
    for whole in places {
        let temp = Temp::new();
        let root = saved(&temp);
        for file in places.iter().filter(|file| **file != whole) {
            cut_in_half(&root.join(file));
        }
        assert_eq!(open(&root).unwrap().folder.draft.name, "Film", "{whole}");
    }
    // Damaged in all three it is refused, by the file's own error.
    let temp = Temp::new();
    let root = saved(&temp);
    for file in places {
        cut_in_half(&root.join(file));
    }
    assert!(matches!(
        open(&root).unwrap_err(),
        StoreError::Json { path, .. } if path.ends_with("draft_info.json")
    ));
    assert!(listed_project(&root).is_none());
}

#[test]
fn a_project_index_damaged_with_its_backup_is_made_again_from_the_timelines() {
    let temp = Temp::new();
    let root = saved(&temp);
    let mut folder = Folder::read(&root).unwrap();
    let mut other = Draft::empty("B");
    other.name = "Second".to_owned();
    folder.timelines.insert("B".to_owned(), other);
    folder.save(&root).unwrap();
    cut_in_half(&root.join("project.json"));
    cut_in_half(&root.join("project.json.bak"));
    for keep_timeline in [true, false] {
        if !keep_timeline {
            fs::remove_dir_all(root.join("Timelines/D")).unwrap();
        }
        let folder = open(&root).unwrap().folder;
        assert_eq!(folder.project.main_timeline_id, "D");
        let named: Vec<_> = folder
            .project
            .timelines
            .iter()
            .map(|entry| (entry.id.as_str(), entry.name.as_str()))
            .collect();
        assert_eq!(named, [("D", "Film"), ("B", "Second")]);
        assert_eq!(folder.draft.name, "Film");
    }
}

#[test]
fn a_folder_with_no_index_and_a_damaged_top_file_opens_from_its_backup() {
    let temp = Temp::new();
    let root = saved(&temp);
    fs::remove_file(root.join("project.json")).unwrap();
    fs::remove_dir_all(root.join("Timelines")).unwrap();
    cut_in_half(&root.join("draft_info.json"));
    assert_eq!(open(&root).unwrap().folder.draft.name, "Film");
    // The timeline made from it is whole, not a copy of the damaged file.
    assert_eq!(open(&root).unwrap().folder.draft.name, "Film");
    assert!(
        crate::parse_draft(
            &fs::read(root.join(TIMELINE)).unwrap(),
            &root.join(TIMELINE)
        )
        .is_ok()
    );
}

#[test]
fn a_damaged_timeline_that_is_not_the_main_one_is_left_as_it_is() {
    let temp = Temp::new();
    let root = saved(&temp);
    let mut folder = Folder::read(&root).unwrap();
    folder.timelines.insert("B".to_owned(), Draft::empty("B"));
    folder.save(&root).unwrap();
    let file = "Timelines/B/draft_info.json";
    let left = cut_in_half(&root.join(file));
    let opened = open(&root).unwrap();
    assert!(opened.report.contains(&damaged(file)));
    opened.folder.save(&root).unwrap();
    assert_eq!(fs::read(root.join(file)).unwrap(), left);
}

#[test]
fn every_damaged_version_is_kept_once_and_a_copy_of_the_project_has_none() {
    let temp = Temp::new();
    let root = saved(&temp);
    let path = root.join("project.json");
    let kept = |root: &Path| {
        let mut names: Vec<_> = fs::read_dir(root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.contains(".damaged"))
            .collect();
        names.sort();
        names
    };
    for damage in ["first", "first", "second"] {
        fs::write(&path, damage).unwrap();
        open(&root).unwrap();
    }
    assert_eq!(
        kept(&root),
        ["project.json.damaged", "project.json.damaged-2"]
    );
    // However often a file is damaged, only so many are kept.
    for damage in 0..20 {
        fs::write(&path, format!("damage {damage}")).unwrap();
        open(&root).unwrap();
    }
    assert_eq!(kept(&root).len(), 8);
    assert_eq!(
        fs::read(root.join("project.json.damaged")).unwrap(),
        b"first"
    );

    let copy = crate::duplicate_project(&root).unwrap();
    assert!(kept(&copy).is_empty());
    assert_eq!(open(&copy).unwrap().folder.draft.name, "Film copy");
}

/// Every `.damaged` file under `root`, by its path with `/` between.
fn kept_under(root: &Path) -> Vec<String> {
    let mut kept = Vec::new();
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.to_string_lossy().contains(".damaged") {
                let name = path.strip_prefix(root).unwrap().to_string_lossy();
                kept.push(name.replace('\\', "/"));
            }
        }
    }
    kept.sort();
    kept
}

/// A rename reads the folder and saves it without opening it, as the
/// project list of a phone does.
#[test]
fn a_rename_keeps_what_was_left_of_each_damaged_file_it_writes_over() {
    for file in [
        "draft_info.json",
        "project.json",
        "timeline_layout.json",
        "draft_meta_info.json",
        "draft_biz_config.json",
        "draft_virtual_store.json",
        "common_attachment/attachment_id_mapping.json",
        TIMELINE,
    ] {
        let temp = Temp::new();
        let root = saved(&temp);
        let left = cut_in_half(&root.join(file));
        crate::rename_project(&root, "Renamed").unwrap();
        assert_eq!(kept_under(&root), [format!("{file}.damaged")], "{file}");
        let kept = root.join(format!("{file}.damaged"));
        assert_eq!(fs::read(kept).unwrap(), left, "{file}");
        // The save made the file whole, so nothing more is reported or kept.
        let opened = open(&root).unwrap();
        assert_eq!(opened.folder.draft.name, "Renamed", "{file}");
        assert!(!opened.report.contains(&damaged(file)), "{file}");
        crate::rename_project(&root, "Again").unwrap();
        assert_eq!(kept_under(&root).len(), 1, "{file}");
    }
}

#[test]
fn a_rename_leaves_alone_the_damaged_files_a_save_does_not_write() {
    let temp = Temp::new();
    let root = saved(&temp);
    let mut folder = Folder::read(&root).unwrap();
    folder.timelines.insert("B".to_owned(), Draft::empty("B"));
    folder.save(&root).unwrap();
    let files = [
        "Timelines/B/draft_info.json",
        "common_attachment/notes.json",
    ];
    let left = files.map(|file| cut_in_half(&root.join(file)));
    crate::rename_project(&root, "Renamed").unwrap();
    for (file, left) in files.iter().zip(left) {
        assert_eq!(fs::read(root.join(file)).unwrap(), left, "{file}");
    }
    // Still damaged, so the next opening still says so.
    let opened = open(&root).unwrap();
    assert!(opened.report.contains(&damaged(files[1])));
}

/// A folder read past a damaged file keeps only that file as it was read:
/// not the whole file a save has since written, and nothing in another
/// folder it is saved to.
#[test]
fn a_save_keeps_a_damaged_file_once_and_only_where_it_was_read() {
    let temp = Temp::new();
    let root = saved(&temp);
    let left = cut_in_half(&root.join("timeline_layout.json"));
    let folder = Folder::read(&root).unwrap();
    assert!(kept_under(&root).is_empty(), "reading writes nothing");

    let elsewhere = temp.path.join("elsewhere");
    folder.save(&elsewhere).unwrap();
    assert!(kept_under(&elsewhere).is_empty());
    // A whole file of that name in the other folder is not taken for it.
    folder.save(&elsewhere).unwrap();
    assert!(kept_under(&elsewhere).is_empty());

    for _ in 0..3 {
        folder.save(&root).unwrap();
        assert_eq!(kept_under(&root), ["timeline_layout.json.damaged"]);
    }
    assert_eq!(
        fs::read(root.join("timeline_layout.json.damaged")).unwrap(),
        left
    );
    // What was read past is no part of the project.
    assert_eq!(folder, Folder::read(&root).unwrap());
}

#[cfg(unix)]
#[test]
fn a_backup_that_is_a_link_out_of_the_folder_is_not_read() {
    let temp = Temp::new();
    let root = saved(&temp);
    let outside = temp.path.join("outside.json");
    fs::rename(root.join("draft_info.json.bak"), &outside).unwrap();
    std::os::unix::fs::symlink(&outside, root.join("draft_info.json.bak")).unwrap();
    cut_in_half(&root.join("draft_info.json"));
    cut_in_half(&root.join(TIMELINE));
    assert!(open(&root).is_err());
}

#[test]
fn each_damaged_file_is_told_as_what_became_of_it() {
    use super::{DamagedPart, damaged_part};
    for (file, part) in [
        ("draft_info.json", DamagedPart::FromCopy),
        ("project.json", DamagedPart::FromCopy),
        (TIMELINE, DamagedPart::FromCopy),
        ("Timelines/B/draft_info.json", DamagedPart::LeftOut),
        ("timeline_layout.json", DamagedPart::Lost),
        ("draft_meta_info.json", DamagedPart::Lost),
        ("draft_biz_config.json", DamagedPart::Lost),
        ("draft_virtual_store.json", DamagedPart::Lost),
        (
            "common_attachment/attachment_id_mapping.json",
            DamagedPart::Lost,
        ),
        ("common_attachment/notes.json", DamagedPart::LeftOut),
    ] {
        assert_eq!(damaged_part(file, "D"), part, "{file}");
        // What is told as lost is what an opening started empty and kept.
        let temp = Temp::new();
        let root = saved(&temp);
        let mut folder = Folder::read(&root).unwrap();
        folder.timelines.insert("B".to_owned(), Draft::empty("B"));
        folder.save(&root).unwrap();
        let left = cut_in_half(&root.join(file));
        open(&root).unwrap().folder.save(&root).unwrap();
        let after = fs::read(root.join(file)).unwrap();
        assert_eq!(after == left, part == DamagedPart::LeftOut, "{file}");
    }
}
