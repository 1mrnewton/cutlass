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
use crate::hold::{Hold, LOCK_FILE, hold};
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
    newest_first(&mut projects);
    projects
}

pub(crate) fn newest_first(projects: &mut [ListedProject]) {
    projects.sort_by(|left, right| {
        right
            .modified
            .cmp(&left.modified)
            .then_with(|| left.name.cmp(&right.name))
            .then_with(|| left.path.cmp(&right.path))
    });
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
///
/// The copy is made aside and takes its place among the projects only once
/// it is whole, so one cut short by the app being ended is never listed as
/// a project; [`clear_stopped_copies`] removes what it left.
pub fn duplicate_project(path: &Path) -> Result<PathBuf, StoreError> {
    // Taken before the copy, whose files may not keep their times.
    let (folder, _) = Folder::read_loaded(path)?;
    let root = path.parent().ok_or_else(|| StoreError::Io {
        path: path.to_path_buf(),
        message: "the project has no parent folder".to_owned(),
    })?;
    let name = format!("{} copy", folder.draft.name);
    let stem = folder_stem(&name, "Project copy");
    clear_stopped_copies(root);
    let aside = Aside::new(root)?;
    let whole = aside.path.join(COPY);
    fs::create_dir(&whole).map_err(|error| io_error(&whole, &error))?;
    copy_tree(path, &whole)?;
    let mut copied = Folder::read(&whole)?;
    // The project copied from still holds what was left of a damaged file.
    copied.forget_damage();
    copied.draft = folder.draft;
    let now = unix_millis();
    copied.draft.create_time = now;
    copied.draft.update_time = now;
    for index in 1..100_000 {
        let copy = root.join(numbered(&stem, index));
        if copy.symlink_metadata().is_ok() {
            continue;
        }
        copied.draft.name = numbered(&name, index);
        copied.save(&whole)?;
        // Making the folder claims the name, as in `claim_folder`.
        match fs::create_dir(&copy) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(io_error(&copy, &error)),
        }
        match move_over_claim(&whole, &copy) {
            Ok(true) => return Ok(copy),
            // Another copy has the name: on to the next.
            Ok(false) => {}
            Err(error) => return Err(io_error(&copy, &error)),
        }
    }
    Err(no_free_name(root))
}

/// Move the finished copy `whole` over `claim`, the empty folder made to
/// claim its name, so the name is never free for another copy to take.
/// `false` when another copy has the name after all, as can happen only
/// where Windows has the claim removed first: `whole` is then still where
/// it was.
pub(crate) fn move_over_claim(whole: &Path, claim: &Path) -> std::io::Result<bool> {
    match fs::rename(whole, claim) {
        Ok(()) => Ok(true),
        #[cfg(windows)]
        Err(error) => move_to_freed(whole, claim, error),
        #[cfg(not(windows))]
        Err(error) => {
            let _ = fs::remove_dir(claim);
            Err(error)
        }
    }
}

/// [`move_over_claim`] where Windows does not move a folder over one that
/// is there, as on a FAT drive, and failed with `error`: the claim is
/// removed first. The name is free for that moment, so another copy may
/// claim it, and this one then goes on to the next name.
#[cfg(windows)]
fn move_to_freed(whole: &Path, claim: &Path, error: std::io::Error) -> std::io::Result<bool> {
    if fs::remove_dir(claim).is_err() {
        // Another copy moved over the claim is told from the claim by the
        // files in it, as Windows may say only that access is denied. A
        // claim that is still there ends the copy: going on would leave
        // one at every name.
        let taken = fs::read_dir(claim).is_ok_and(|mut inside| inside.next().is_some());
        return if taken { Ok(false) } else { Err(error) };
    }
    match fs::rename(whole, claim) {
        Ok(()) => Ok(true),
        // The claim was removed, so what is there now is another copy's.
        Err(_) if claim.symlink_metadata().is_ok() => Ok(false),
        Err(error) => Err(error),
    }
}

/// The folder in the projects folder that copies are made in. It holds no
/// draft of its own, so no list takes it for a project.
const COPYING: &str = ".copying";

/// The copy inside its [`Aside`], beside the lock file.
const COPY: &str = "project";

/// The file in [`COPYING`] locked while a copy's folder is made and held,
/// or found stopped, or removed. The folders' numbers are used again, and a
/// folder is there for a moment before it is held: without this one copy
/// could take another that is starting for a stopped one and remove it.
const TURN: &str = ".turn";

/// Wait for the turn to make or remove a folder in `all`, the [`COPYING`]
/// folder. It ends when the file is dropped, or with the process, and is
/// never kept while a project's files are copied or removed.
fn turn(all: &Path) -> Result<fs::File, StoreError> {
    let path = all.join(TURN);
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|error| io_error(&path, &error))?;
    file.lock().map_err(|error| io_error(&path, &error))?;
    Ok(file)
}

/// A folder of its own under [`COPYING`] for one copy being made, held
/// until it is dropped, which removes it with whatever is still in it. The
/// system lets go of the hold when the process ends, however it ends.
struct Aside {
    path: PathBuf,
    _hold: Hold,
}

impl Aside {
    fn new(root: &Path) -> Result<Self, StoreError> {
        let all = root.join(COPYING);
        fs::create_dir_all(&all).map_err(|error| io_error(&all, &error))?;
        let _turn = turn(&all)?;
        let (_, path) = claim_folder(&all, |index| index.to_string())?;
        match hold(&path) {
            Ok(hold) => Ok(Self { path, _hold: hold }),
            Err(error) => {
                let _ = fs::remove_dir_all(&path);
                Err(error)
            }
        }
    }
}

impl Drop for Aside {
    fn drop(&mut self) {
        remove_aside(&self.path);
    }
}

/// Remove an [`Aside`]'s folder, which the caller holds, the copy first:
/// ended part way, the lock file is still there to know the rest by.
fn remove_aside(path: &Path) {
    let _ = fs::remove_dir_all(path.join(COPY));
    let _turn = path.parent().map(turn);
    let _ = fs::remove_dir_all(path);
}

/// Remove the copies under `root`, a projects folder, that
/// [`duplicate_project`] did not finish: the app was ended, or the device
/// went off, while they were made. One still being made, here or in
/// another process, is held and stays.
pub fn clear_stopped_copies(root: &Path) {
    let all = root.join(COPYING);
    // Never through a link, which could lead anywhere.
    if !all.symlink_metadata().is_ok_and(|kind| kind.is_dir()) {
        return;
    }
    let Ok(entries) = fs::read_dir(&all) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let stopped = {
            let Ok(_turn) = turn(&all) else { return };
            // One without the file is empty.
            path.join(LOCK_FILE).is_file().then(|| hold(&path).ok())
        };
        if let Some(Some(_hold)) = stopped {
            remove_aside(&path);
        }
    }
}

pub(crate) fn io_error(path: &Path, error: &std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    }
}

fn no_free_name(root: &Path) -> StoreError {
    StoreError::Io {
        path: root.to_path_buf(),
        message: "no free name for the folder".to_owned(),
    }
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
    Err(no_free_name(root))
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
        if entry.file_name() == LOCK_FILE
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
            // What is made for a file (a matte, a camera path) is named for
            // the file's size and time, and not every system's copy keeps
            // the time.
            crate::matte::keep_time(&entry.path(), &target);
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
        clear_stopped_copies, create_project, delete_project, duplicate_project, list_projects,
        list_projects_again, listed_project, rename_project, saved_at,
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

    /// Where Windows does not move a folder over one that is there, the
    /// claim is removed before the move and the name is free for a moment:
    /// a copy that loses it there goes on to the next name.
    #[cfg(windows)]
    #[test]
    fn copies_moved_to_names_freed_at_once_each_get_their_own_folder() {
        let temp = Temp::new();
        let refused = || std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        let next = AtomicU64::new(0);
        let copy = || {
            let mark = next.fetch_add(1, Ordering::Relaxed);
            let whole = temp.path.join(format!(".whole {mark}"));
            fs::create_dir(&whole).unwrap();
            fs::write(whole.join("draft_info.json"), mark.to_string()).unwrap();
            (1..1_000)
                .find_map(|index| {
                    let claim = temp.path.join(format!("copy {index}"));
                    fs::create_dir(&claim).ok()?;
                    super::move_to_freed(&whole, &claim, refused())
                        .unwrap()
                        .then_some(claim)
                })
                .unwrap()
        };
        let made: Vec<PathBuf> = (0..8).flat_map(|_| at_once(copy)).collect();
        let marks: std::collections::BTreeSet<_> = made
            .iter()
            .map(|copy| fs::read_to_string(copy.join("draft_info.json")).unwrap())
            .collect();
        assert_eq!(marks.len(), 64, "a copy was moved over another");
        assert_eq!(shown(&temp.path).len(), 64, "a claim was left behind");

        // A name another copy has whole is left to it.
        let whole = temp.path.join(".whole late");
        fs::create_dir(&whole).unwrap();
        assert!(!super::move_to_freed(&whole, &made[0], refused()).unwrap());
        assert!(whole.is_dir());
        assert!(made[0].join("draft_info.json").is_file());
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
        let newer = create_project(&temp.path).unwrap();
        let older = create_project(&temp.path).unwrap();
        // Made last and saved an hour ago: a project is listed by the time
        // of its draft file, not by its folder's or by when it was made.
        let past = SystemTime::now() - Duration::from_secs(3_600);
        fs::File::options()
            .append(true)
            .open(older.join(crate::folder::DRAFT_FILE))
            .and_then(|draft| draft.set_modified(past))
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
    fn a_copied_projects_files_keep_their_times() {
        let temp = Temp::new();
        let first = create_project(&temp.path).unwrap();
        fs::create_dir_all(first.join("Resources")).unwrap();
        let clip = first.join("Resources/clip.mp4");
        fs::write(&clip, b"movie").unwrap();
        // Long enough ago that a copy given the time it was made at shows.
        fs::File::options()
            .write(true)
            .open(&clip)
            .and_then(|file| file.set_modified(SystemTime::now() - Duration::from_secs(3_600)))
            .unwrap();
        let changed = |file: &std::path::Path| fs::metadata(file).unwrap().modified().unwrap();
        let copy = duplicate_project(&first).unwrap();
        assert_eq!(changed(&copy.join("Resources/clip.mp4")), changed(&clip));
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

    /// Every folder in the projects folder `root` that is not hidden.
    fn shown(root: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| !name.starts_with('.'))
            .collect();
        names.sort();
        names
    }

    /// The bodies of the copies being made, or left, in `root`.
    fn aside(root: &std::path::Path) -> usize {
        fs::read_dir(root.join(super::COPYING)).map_or(0, |inside| {
            let folder = |entry: &fs::DirEntry| entry.path().is_dir();
            inside.flatten().filter(folder).count()
        })
    }

    const ENDED_COPY: &str = "CUTLASS_TEST_ENDED_COPY";

    /// Not a test of its own: the process the next test ends.
    #[test]
    #[ignore = "run by a_copy_cut_short_by_the_app_being_ended_leaves_no_project"]
    fn copies_until_it_is_ended() {
        if let Some(project) = std::env::var_os(ENDED_COPY) {
            duplicate_project(&PathBuf::from(project)).unwrap();
        }
    }

    #[test]
    fn a_copy_cut_short_by_the_app_being_ended_leaves_no_project() {
        let temp = Temp::new();
        let first = create_project(&temp.path).unwrap();
        // Enough files that the copy is still going when it is ended.
        let media = first.join("Resources");
        fs::create_dir_all(&media).unwrap();
        for file in 0..2_000 {
            fs::write(media.join(format!("{file}.mp4")), b"movie").unwrap();
        }
        let mut copying = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact"])
            .arg("projects::tests::copies_until_it_is_ended")
            .env(ENDED_COPY, &first)
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let begun = std::time::Instant::now();
        let making = temp.path.join(".copying/1/project/Resources");
        while shown(&temp.path).len() < 2 && !making.exists() {
            assert!(begun.elapsed() < Duration::from_secs(30), "no copy began");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(copying.try_wait().unwrap().is_none(), "the copy was over");
        copying.kill().unwrap();
        copying.wait().unwrap();

        assert_eq!(shown(&temp.path), ["Project"], "half a copy is shown");
        assert_eq!(list_projects(&temp.path).len(), 1);
        assert_eq!(aside(&temp.path), 1, "what it left waits to be cleared");
        clear_stopped_copies(&temp.path);
        assert_eq!(aside(&temp.path), 0);
        // The next copy is whole and has the first name.
        let copy = duplicate_project(&first).unwrap();
        assert!(copy.ends_with("Project copy"));
        let files = fs::read_dir(copy.join("Resources")).unwrap().count();
        assert_eq!(files, 2_000);
        assert_eq!(aside(&temp.path), 0);
    }

    #[test]
    fn only_a_copy_no_one_is_making_is_cleared() {
        let temp = Temp::new();
        let first = create_project(&temp.path).unwrap();
        let going = super::Aside::new(&temp.path).unwrap();
        fs::create_dir(going.path.join(super::COPY)).unwrap();
        // As an ended process leaves it: the lock file, held by no one.
        let left = temp.path.join(".copying/9");
        fs::create_dir_all(left.join("project/Resources")).unwrap();
        fs::write(left.join(".locked"), b"{\"open\":true}").unwrap();
        clear_stopped_copies(&temp.path);
        assert!(!left.exists());
        assert!(going.path.join(super::COPY).is_dir());
        // A copy clears too, and one that is refused leaves nothing.
        fs::create_dir_all(&left).unwrap();
        fs::write(left.join(".locked"), b"{}").unwrap();
        duplicate_project(&first).unwrap();
        assert!(!left.exists());
        drop(going);
        assert_eq!(aside(&temp.path), 0);
        assert_eq!(shown(&temp.path), ["Project", "Project copy"]);
        clear_stopped_copies(&temp.path.join("missing"));
    }

    /// Copies started while others start, end and clear: each keeps the
    /// folder it was given, to itself, until it lets go of it.
    #[test]
    fn a_copy_just_started_is_not_cleared_for_a_stopped_one() {
        let temp = Temp::new();
        let until = std::time::Instant::now() + Duration::from_millis(700);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    while std::time::Instant::now() < until {
                        clear_stopped_copies(&temp.path);
                    }
                });
                scope.spawn(|| {
                    while std::time::Instant::now() < until {
                        let aside = super::Aside::new(&temp.path).unwrap();
                        let whole = aside.path.join(super::COPY);
                        fs::create_dir(&whole).unwrap();
                        std::thread::yield_now();
                        assert!(whole.is_dir());
                    }
                });
            }
        });
        assert_eq!(aside(&temp.path), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_in_place_of_the_copies_is_not_cleared_through() {
        let temp = Temp::new();
        let outside = Temp::new();
        fs::create_dir(outside.path.join("1")).unwrap();
        fs::write(outside.path.join("1/.locked"), b"{}").unwrap();
        std::os::unix::fs::symlink(&outside.path, temp.path.join(".copying")).unwrap();
        clear_stopped_copies(&temp.path);
        assert!(outside.path.join("1/.locked").is_file());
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
