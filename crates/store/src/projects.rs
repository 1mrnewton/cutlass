//! The projects directory: the launch list, a new empty project, and a
//! project renamed, copied or deleted.
//!
//! Each project is a folder under one root. The desktop and the phones list
//! and create them the same way.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cutlass_model::{Draft, Micros};

use crate::card::read_card;
use crate::folder::DRAFT_FILE;
use crate::{Folder, StoreError};

/// One saved project in the launch list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedProject {
    pub path: PathBuf,
    pub name: String,
    pub duration: Micros,
    pub modified: SystemTime,
    /// The canvas in pixels, for the shape of the project's picture.
    pub width: i32,
    pub height: i32,
    /// It opens as the template it was made from, not on the timeline.
    pub as_template: bool,
}

/// When the project at `path` was last saved: its draft file's time. Other
/// files the app keeps in the folder, such as a card picture, leave it be,
/// where the folder's own time would move.
#[must_use]
pub fn saved_at(path: &Path) -> Option<SystemTime> {
    fs::metadata(path.join(DRAFT_FILE))
        .and_then(|metadata| metadata.modified())
        .ok()
}

/// The card for one project folder, or `None` when it holds no draft.
#[must_use]
pub fn listed_project(path: &Path) -> Option<ListedProject> {
    if !path.is_dir() {
        return None;
    }
    // Asked before the reading: a save that lands between the two leaves an
    // older time on the card, so the next look finds it changed.
    let modified = saved_at(path).unwrap_or(UNIX_EPOCH);
    let (draft, as_template) = read_card(path)?;
    let name = if draft.name.is_empty() {
        path.file_name()?.to_string_lossy().into_owned()
    } else {
        draft.name
    };
    Some(ListedProject {
        path: path.to_path_buf(),
        name,
        duration: draft.duration,
        modified,
        width: draft.canvas_config.width,
        height: draft.canvas_config.height,
        as_template,
    })
}

/// Projects under `root`, newest first. A folder without a readable draft
/// is skipped, and a missing root lists nothing.
#[must_use]
pub fn list_projects(root: &Path) -> Vec<ListedProject> {
    list_projects_again(root, &[])
}

/// [`list_projects`], reading only what was saved since `kept`, an earlier
/// list, was made: a project in it whose draft file has the same time is
/// taken from it as it is.
#[must_use]
pub fn list_projects_again(root: &Path, kept: &[ListedProject]) -> Vec<ListedProject> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let known: HashMap<&Path, &ListedProject> = kept
        .iter()
        .map(|project| (project.path.as_path(), project))
        .collect();
    let mut projects = Vec::new();
    let mut unread = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        match known.get(path.as_path()) {
            Some(project) if saved_at(&path) == Some(project.modified) => {
                projects.push((*project).clone());
            }
            _ => unread.push(path),
        }
    }
    projects.extend(read_all(&unread));
    projects.sort_by(|left, right| {
        right
            .modified
            .cmp(&left.modified)
            .then_with(|| left.name.cmp(&right.name))
            .then_with(|| left.path.cmp(&right.path))
    });
    projects
}

/// The most projects read side by side. Each holds its draft file while it
/// is read, so a few large ones do not fill the memory together.
const READERS: usize = 8;

/// The cards of the folders `paths` that are projects. The window waits for
/// them at its first frame, so several are read at once.
fn read_all(paths: &[PathBuf]) -> Vec<ListedProject> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let readers = cores.min(READERS).min(paths.len());
    if readers < 2 {
        return paths
            .iter()
            .filter_map(|path| listed_project(path))
            .collect();
    }
    let next = AtomicUsize::new(0);
    let read = || {
        let mut found = Vec::new();
        while let Some(path) = paths.get(next.fetch_add(1, Ordering::Relaxed)) {
            found.extend(listed_project(path));
        }
        found
    };
    std::thread::scope(|scope| {
        let others: Vec<_> = (1..readers)
            .filter_map(|_| std::thread::Builder::new().spawn_scoped(scope, read).ok())
            .collect();
        let mut found = read();
        for other in others {
            found.extend(other.join().unwrap_or_default());
        }
        found
    })
}

/// Write a new empty project under `root` and return its folder.
///
/// The first free name of "Project", "Project 2", … is taken. Linkage starts on.
pub fn create_project(root: &Path) -> Result<PathBuf, StoreError> {
    create(root, |_| {})
}

/// [`create_project`] with a canvas of `width` by `height` named `ratio`,
/// such as `9:16`. It is the project's start, not an undo step.
pub fn create_project_sized(
    root: &Path,
    width: i32,
    height: i32,
    ratio: &str,
) -> Result<PathBuf, StoreError> {
    create(root, |draft| {
        draft.canvas_config.width = width;
        draft.canvas_config.height = height;
        draft.canvas_config.ratio = ratio.to_owned();
    })
}

fn create(root: &Path, shape: impl FnOnce(&mut Draft)) -> Result<PathBuf, StoreError> {
    fs::create_dir_all(root).map_err(|error| StoreError::Io {
        path: root.to_path_buf(),
        message: error.to_string(),
    })?;
    let (index, path) = claim_folder(root, |index| {
        if index == 1 {
            "Project".to_owned()
        } else {
            format!("Project {index}")
        }
    })?;
    let made = write_new(&path, index, shape);
    if let Err(error) = made {
        let _ = fs::remove_dir_all(&path);
        return Err(error);
    }
    Ok(path)
}

/// Write the empty project number `index` into its claimed folder `path`,
/// which it is named after.
fn write_new(path: &Path, index: u32, shape: impl FnOnce(&mut Draft)) -> Result<(), StoreError> {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut draft = Draft::empty(format!("project-{index}"));
    draft.name = name;
    let now = unix_millis();
    draft.create_time = now;
    draft.update_time = now;
    shape(&mut draft);
    let mut folder = Folder::new(draft);
    folder.set_linkage_enabled(true);
    folder.save(path)
}

/// Give the project at `path` the name `name`, trimmed. Its folder keeps
/// its own name, so nothing that points into it moves.
pub fn rename_project(path: &Path, name: &str) -> Result<(), StoreError> {
    let name = name.trim();
    if name.is_empty() {
        return Err(StoreError::EmptyName);
    }
    let (mut folder, top_is_old) = Folder::read_loaded(path)?;
    if folder.draft.name == name && !top_is_old {
        return Ok(());
    }
    // The undo history goes on from the renamed draft. Its patches leave
    // the name alone, so an undo keeps the new one.
    let history =
        crate::history::read_history(path, &folder.project.main_timeline_id, &folder.draft).ok();
    folder.draft.name = name.to_owned();
    folder.draft.update_time = unix_millis();
    folder.save_with_history(path, history.as_ref())
}

/// Copy the project at `path` beside it, named "… copy" (then "… copy
/// 2", …) in a new folder, and return the new folder. Its media is copied
/// too: a project keeps its files inside its folder. A name no folder can
/// have, such as one with a date's slashes, stays the copy's name; its
/// folder gets [`folder_stem`].
pub fn duplicate_project(path: &Path) -> Result<PathBuf, StoreError> {
    // Taken before the copy, whose files may not keep their times.
    let (folder, _) = Folder::read_loaded(path)?;
    let root = path.parent().ok_or_else(|| StoreError::Io {
        path: path.to_path_buf(),
        message: "the project has no parent folder".to_owned(),
    })?;
    let name = format!("{} copy", folder.draft.name);
    let stem = folder_stem(&name, "Project copy");
    let (index, copy) = claim_folder(root, |index| numbered(&stem, index))?;
    let name = numbered(&name, index);
    if let Err(error) = copy_tree(path, &copy) {
        let _ = fs::remove_dir_all(&copy);
        return Err(error);
    }
    let mut copied = match Folder::read(&copy) {
        Ok(copied) => copied,
        Err(error) => {
            let _ = fs::remove_dir_all(&copy);
            return Err(error);
        }
    };
    // The project copied from still holds what was left of a damaged file.
    copied.forget_damage();
    copied.draft = folder.draft;
    copied.draft.name = name;
    let now = unix_millis();
    copied.draft.create_time = now;
    copied.draft.update_time = now;
    if let Err(error) = copied.save(&copy) {
        let _ = fs::remove_dir_all(&copy);
        return Err(error);
    }
    Ok(copy)
}

/// `stem` for the first of a name, then "… 2", "… 3", ….
pub(crate) fn numbered(stem: &str, index: u32) -> String {
    if index == 1 {
        stem.to_owned()
    } else {
        format!("{stem} {index}")
    }
}

/// `name` as one folder's name: what a path or a file system reads as more
/// than a letter becomes a dash, and it does not start with a dot, so it
/// cannot lead out of the folder it is made in. `empty` when nothing is
/// left.
pub(crate) fn folder_stem(name: &str, empty: &str) -> String {
    let stem: String = name
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control() {
                '-'
            } else {
                c
            }
        })
        .collect();
    let stem = stem.trim().trim_start_matches('.').trim();
    if stem.is_empty() { empty } else { stem }.to_owned()
}

/// Make the first folder under `root` whose name is free, trying
/// `name(1)`, `name(2)`, …, and return that number with the folder. Making
/// it is what claims it: `create_dir` refuses a name that is taken, so two
/// processes choosing at once never get the same folder, as they could if
/// they only looked first.
pub(crate) fn claim_folder(
    root: &Path,
    name: impl Fn(u32) -> String,
) -> Result<(u32, PathBuf), StoreError> {
    for index in 1..100_000 {
        let path = root.join(name(index));
        match fs::create_dir(&path) {
            Ok(()) => return Ok((index, path)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(StoreError::Io {
                    path,
                    message: error.to_string(),
                });
            }
        }
    }
    Err(StoreError::Io {
        path: root.to_path_buf(),
        message: "no free name for the folder".to_owned(),
    })
}

/// Every file and folder under `from` into `to`, a folder already claimed
/// with [`claim_folder`]. A link is not
/// followed: it would reach outside the project. The hold on the folder
/// stays with it, and so do damaged files kept aside and the undo history:
/// a copy starts fresh, and
/// the edits undone or deleted in the project do not travel with it. Every
/// other file does, played or not: a template leaves those out itself,
/// with [`crate::unplayed`].
pub(crate) fn copy_tree(from: &Path, to: &Path) -> Result<(), StoreError> {
    let io = |path: &Path, error: std::io::Error| StoreError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    };
    for entry in fs::read_dir(from).map_err(|error| io(from, error))? {
        let entry = entry.map_err(|error| io(from, error))?;
        let kind = entry
            .file_type()
            .map_err(|error| io(&entry.path(), error))?;
        if entry.file_name() == crate::hold::LOCK_FILE
            || entry.file_name() == crate::history::HISTORY_FILE
            || entry
                .file_name()
                .to_str()
                .is_some_and(crate::folder::damaged::is_kept)
        {
            continue;
        }
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            fs::create_dir(&target).map_err(|error| io(&target, error))?;
            copy_tree(&entry.path(), &target)?;
        } else if kind.is_file() {
            fs::copy(entry.path(), &target).map_err(|error| io(&target, error))?;
        }
    }
    Ok(())
}

/// Delete the project at `path` and everything in its folder. A folder
/// that holds no project is refused, so nothing else is removed.
pub fn delete_project(path: &Path) -> Result<(), StoreError> {
    if listed_project(path).is_none() {
        return Err(StoreError::MissingDraft {
            path: path.join("draft_info.json"),
        });
    }
    fs::remove_dir_all(path).map_err(|error| StoreError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    })
}

pub(crate) fn unix_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime};

    use super::{
        create_project, delete_project, duplicate_project, list_projects, list_projects_again,
        listed_project, rename_project, saved_at,
    };
    use crate::{Folder, open};

    /// Run `make` on eight threads at the same moment and return what each
    /// made.
    fn at_once(make: impl Fn() -> PathBuf + Sync) -> Vec<PathBuf> {
        let gate = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            let runs: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        gate.wait();
                        make()
                    })
                })
                .collect();
            runs.into_iter().map(|run| run.join().unwrap()).collect()
        })
    }

    #[test]
    fn projects_made_and_copied_at_once_each_get_their_own_folder() {
        let temp = Temp::new();
        let made: Vec<PathBuf> = (0..8)
            .flat_map(|_| at_once(|| create_project(&temp.path).unwrap()))
            .collect();
        let folders: std::collections::BTreeSet<_> = made.iter().collect();
        assert_eq!(folders.len(), 64);
        assert_eq!(list_projects(&temp.path).len(), 64);
        for path in &made {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            assert_eq!(Folder::read(path).unwrap().draft.name, name);
        }
        let copies: std::collections::BTreeSet<_> =
            at_once(|| duplicate_project(&made[0]).unwrap())
                .into_iter()
                .collect();
        assert_eq!(copies.len(), 8);
        assert_eq!(list_projects(&temp.path).len(), 72);
    }

    struct Temp {
        path: PathBuf,
    }

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("cutlass-store-projects-{}-{n}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn a_missing_root_lists_nothing_and_is_not_created() {
        let temp = Temp::new();
        let missing = temp.path.join("missing");
        assert!(list_projects(&missing).is_empty());
        assert!(!missing.exists());
    }

    #[test]
    fn new_projects_take_the_next_free_name_and_are_listed() {
        let temp = Temp::new();
        let root = temp.path.join("Projects");
        let first = create_project(&root).unwrap();
        let second = create_project(&root).unwrap();
        assert!(first.ends_with("Project"));
        assert!(second.ends_with("Project 2"));
        let folder = Folder::read(&second).unwrap();
        assert_eq!(folder.draft.name, "Project 2");
        assert_eq!(folder.draft.id, "project-2".into());
        assert!(folder.draft.create_time > 0);
        let mut names: Vec<_> = list_projects(&root)
            .into_iter()
            .map(|project| project.name)
            .collect();
        names.sort();
        assert_eq!(names, ["Project", "Project 2"]);
    }

    #[test]
    fn a_file_or_a_folder_without_a_draft_is_skipped_and_its_name_is_not_reused() {
        let temp = Temp::new();
        fs::write(temp.path.join("Project"), b"not a folder").unwrap();
        fs::create_dir(temp.path.join("notes")).unwrap();
        fs::create_dir(temp.path.join("Project 2")).unwrap();
        fs::write(temp.path.join("Project 2/draft_info.json"), b"{ not json").unwrap();
        assert!(list_projects(&temp.path).is_empty());
        let made = create_project(&temp.path).unwrap();
        assert!(made.ends_with("Project 3"));
        assert_eq!(list_projects(&temp.path).len(), 1);
    }

    #[test]
    fn a_project_dates_from_its_last_save_not_from_other_files_in_its_folder() {
        let temp = Temp::new();
        let project = create_project(&temp.path).unwrap();
        let saved = saved_at(&project).unwrap();
        assert_eq!(listed_project(&project).unwrap().modified, saved);
        // A card picture written beside the draft, as the app does through
        // a file it renames into place, moves the folder's time only.
        std::thread::sleep(Duration::from_millis(20));
        fs::write(project.join(".picture.jpg.part"), b"picture").unwrap();
        fs::rename(
            project.join(".picture.jpg.part"),
            project.join("picture.jpg"),
        )
        .unwrap();
        assert_ne!(fs::metadata(&project).unwrap().modified().unwrap(), saved);
        assert_eq!(listed_project(&project).unwrap().modified, saved);
        // A save moves it.
        std::thread::sleep(Duration::from_millis(20));
        rename_project(&project, "Renamed").unwrap();
        assert!(listed_project(&project).unwrap().modified > saved);
        assert_eq!(saved_at(&temp.path.join("missing")), None);
    }

    #[test]
    fn the_newest_project_is_listed_first() {
        let temp = Temp::new();
        let older = create_project(&temp.path).unwrap();
        let newer = create_project(&temp.path).unwrap();
        let past = SystemTime::now() - Duration::from_secs(3_600);
        fs::File::open(&older)
            .and_then(|folder| folder.set_modified(past))
            .unwrap();
        let listed = list_projects(&temp.path);
        assert_eq!(listed[0].path, newer);
        assert_eq!(listed[1].path, older);
    }

    /// Home looks once a second, and a list of long projects takes a while
    /// to read: one save reads one project.
    #[test]
    fn listing_again_reads_only_what_was_saved_since() {
        let temp = Temp::new();
        let name = |path: &std::path::Path, name: &str, saved: SystemTime| {
            let mut folder = Folder::read(path).unwrap();
            folder.draft.name = name.to_owned();
            folder.save(path).unwrap();
            fs::File::options()
                .append(true)
                .open(path.join(crate::folder::DRAFT_FILE))
                .and_then(|file| file.set_modified(saved))
                .unwrap();
        };
        let names = |listed: &[crate::ListedProject]| -> Vec<String> {
            listed.iter().map(|project| project.name.clone()).collect()
        };
        let start = SystemTime::now() - Duration::from_secs(3_600);
        let later = start + Duration::from_secs(60);
        let still = create_project(&temp.path).unwrap();
        let saved = create_project(&temp.path).unwrap();
        name(&still, "Still", start);
        name(&saved, "Before", start - Duration::from_secs(1));
        let first = list_projects(&temp.path);
        assert_eq!(names(&first), ["Still", "Before"]);

        // The words change under the same time, which only a reading sees.
        name(&still, "Read again", start);
        name(&saved, "After", later);
        let again = list_projects_again(&temp.path, &first);
        assert_eq!(names(&again), ["After", "Still"]);
        assert_eq!(names(&list_projects(&temp.path)), ["After", "Read again"]);

        // One deleted goes, one made comes, and nothing kept is still nothing.
        delete_project(&still).unwrap();
        let made = create_project(&temp.path).unwrap();
        let third = list_projects_again(&temp.path, &again);
        assert_eq!(third.len(), 2);
        assert!(third.iter().any(|project| project.path == made));
        assert!(list_projects_again(&temp.path.join("gone"), &third).is_empty());
    }

    #[test]
    fn a_rename_or_a_copy_keeps_the_cut_a_crash_left_newer_than_the_top_file() {
        let temp = Temp::new();
        let project = create_project(&temp.path).unwrap();
        let main = Folder::read(&project).unwrap().project.main_timeline_id;
        let cut = project
            .join("Timelines")
            .join(&main)
            .join("draft_info.json");
        // A save that stopped after the timeline's file.
        let half_saved = |name: &str, fps: f64| {
            let mut draft = Folder::read(&project).unwrap().draft;
            draft.name = name.to_owned();
            draft.fps = fps;
            fs::write(&cut, crate::write_draft(&draft).unwrap()).unwrap();
        };
        let name = Folder::read(&project).unwrap().draft.name;
        half_saved(&name, 50.0);
        assert_eq!(Folder::read(&project).unwrap().draft.fps, 30.0);
        let copy = duplicate_project(&project).unwrap();
        assert_eq!(open(&copy).unwrap().folder.draft.fps, 50.0);
        assert_eq!(open(&project).unwrap().folder.draft.fps, 50.0);
        rename_project(&project, "Holiday").unwrap();
        let opened = open(&project).unwrap();
        assert_eq!(opened.folder.draft.fps, 50.0);
        assert_eq!(opened.folder.draft.name, "Holiday");
        assert!(opened.report.is_empty(), "{:?}", opened.report);
        // The name the list still shows is changed even when the newer cut
        // has it already.
        half_saved("Trip", 60.0);
        rename_project(&project, "Trip").unwrap();
        let top = Folder::read(&project).unwrap().draft;
        assert_eq!((top.name.as_str(), top.fps), ("Trip", 60.0));

        // A top file another device wrote later is the one that loads.
        let mut later = top;
        later.fps = 24.0;
        let file = project.join("draft_info.json");
        fs::write(&file, crate::write_draft(&later).unwrap()).unwrap();
        fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(SystemTime::now() + Duration::from_secs(5))
            .unwrap();
        rename_project(&project, "Later").unwrap();
        assert_eq!(open(&project).unwrap().folder.draft.fps, 24.0);
    }

    #[test]
    fn a_project_is_renamed_copied_with_its_media_and_deleted() {
        let temp = Temp::new();
        let first = create_project(&temp.path).unwrap();
        fs::create_dir_all(first.join("Resources")).unwrap();
        fs::write(first.join("Resources/clip.mp4"), b"movie").unwrap();
        fs::write(first.join(".locked"), b"{}").unwrap();

        rename_project(&first, "  Holiday  ").unwrap();
        assert_eq!(Folder::read(&first).unwrap().draft.name, "Holiday");
        assert!(first.ends_with("Project"), "the folder keeps its name");
        assert!(matches!(
            rename_project(&first, "  "),
            Err(crate::StoreError::EmptyName)
        ));

        let copy = duplicate_project(&first).unwrap();
        assert!(copy.ends_with("Holiday copy"));
        assert_eq!(Folder::read(&copy).unwrap().draft.name, "Holiday copy");
        assert_eq!(fs::read(copy.join("Resources/clip.mp4")).unwrap(), b"movie");
        assert!(!copy.join(".locked").exists());
        let again = duplicate_project(&first).unwrap();
        assert!(again.ends_with("Holiday copy 2"));
        assert_eq!(list_projects(&temp.path).len(), 3);

        delete_project(&copy).unwrap();
        assert!(!copy.exists());
        assert_eq!(list_projects(&temp.path).len(), 2);
        // A folder with no project in it is left alone.
        let notes = temp.path.join("notes");
        fs::create_dir(&notes).unwrap();
        assert!(delete_project(&notes).is_err());
        assert!(notes.exists());
    }

    #[test]
    fn a_project_named_like_a_path_is_copied_beside_itself_under_its_own_name() {
        let temp = Temp::new();
        let root = temp.path.join("Projects");
        let first = create_project(&root).unwrap();
        for (name, folder) in [
            ("Mum 60th 12/04", "Mum 60th 12-04 copy"),
            ("../../Escaped", "-..-Escaped copy"),
            ("/tmp/x", "-tmp-x copy"),
            ("a\\b:c", "a-b-c copy"),
        ] {
            rename_project(&first, name).unwrap();
            let copy = duplicate_project(&first).unwrap();
            assert_eq!(copy, root.join(folder));
            assert_eq!(
                Folder::read(&copy).unwrap().draft.name,
                format!("{name} copy")
            );
            let again = duplicate_project(&first).unwrap();
            assert_eq!(again, root.join(format!("{folder} 2")));
            assert_eq!(
                Folder::read(&again).unwrap().draft.name,
                format!("{name} copy 2")
            );
        }
        assert_eq!(list_projects(&root).len(), 9);
        assert_eq!(fs::read_dir(&temp.path).unwrap().count(), 1);
    }

    #[test]
    fn a_listed_project_has_the_shape_of_its_canvas() {
        let root = Temp::new();
        let path = create_project(&root.path).unwrap();
        let mut folder = Folder::read(&path).unwrap();
        folder.draft.canvas_config.width = 1080;
        folder.draft.canvas_config.height = 1920;
        folder.save(&path).unwrap();
        let listed = listed_project(&path).unwrap();
        assert_eq!((listed.width, listed.height), (1080, 1920));
    }
}
