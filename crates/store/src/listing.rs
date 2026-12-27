//! The launch list, read again only where a project changed.
//!
//! A card needs a project's name, length and shape, and reading them parses
//! the whole project. A phone reads the list each time its home screen comes
//! back, with nothing changed but the project just closed, so the cards of
//! the others are kept with the names, sizes and times of the files they
//! were read from.

use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::folder::{ATTACHMENT_DIR, TIMELINES_DIR};
use crate::projects::{ListedProject, listed_project, newest_first};

/// A file saved less than this ago is not trusted to show its next change
/// in its time, which some file systems keep in steps of two seconds.
const SETTLED: Duration = Duration::from_secs(3);

/// A project folder's files as they were: the path in it, the size, and
/// when each was written.
type Stamp = Vec<(PathBuf, u64, SystemTime)>;

/// The list of one projects folder, with what the last read of it found.
#[derive(Debug, Default)]
pub struct ProjectList {
    kept: HashMap<PathBuf, (Stamp, Option<ListedProject>)>,
}

impl ProjectList {
    /// What [`crate::list_projects`] answers for `root` now. Only a folder
    /// whose files changed since the last call, or in the last few seconds,
    /// is read.
    #[must_use]
    pub fn read(&mut self, root: &Path) -> Vec<ListedProject> {
        let mut before = std::mem::take(&mut self.kept);
        let Ok(entries) = fs::read_dir(root) else {
            return Vec::new();
        };
        let mut projects = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            // Taken before the read: a save during it shows the next time.
            let stamp = stamp(&path);
            let project = match before.remove(&path) {
                Some((was, project)) if stamp.as_ref() == Some(&was) => project,
                _ => listed_project(&path),
            };
            projects.extend(project.clone());
            if let Some(stamp) = stamp.filter(settled) {
                self.kept.insert(path, (stamp, project));
            }
        }
        newest_first(&mut projects);
        projects
    }
}

/// Whether every file was written long enough ago to tell a later write by
/// its time.
fn settled(stamp: &Stamp) -> bool {
    let now = SystemTime::now();
    stamp.iter().all(|(_, _, written)| {
        now.duration_since(*written)
            .is_ok_and(|since| since >= SETTLED)
    })
}

/// The files of the project at `project` that reading it looks at, or
/// `None` when they could not all be asked about.
fn stamp(project: &Path) -> Option<Stamp> {
    let mut stamp = Stamp::new();
    mark(project, Path::new(""), &mut stamp)?;
    mark(project, Path::new(ATTACHMENT_DIR), &mut stamp)?;
    for id in names(&project.join(TIMELINES_DIR))? {
        mark(project, &Path::new(TIMELINES_DIR).join(id), &mut stamp)?;
    }
    stamp.sort();
    Some(stamp)
}

/// Add the JSON files directly in `folder` of `project`, their backups
/// among them. A card's picture and the media are no part of the list.
fn mark(project: &Path, folder: &Path, stamp: &mut Stamp) -> Option<()> {
    for name in names(&project.join(folder))? {
        if !name.to_string_lossy().contains(".json") {
            continue;
        }
        let path = folder.join(name);
        let file = fs::metadata(project.join(&path)).ok()?;
        stamp.push((path, file.len(), file.modified().ok()?));
    }
    Some(())
}

/// The names in `folder`; none when there is no such folder.
fn names(folder: &Path) -> Option<Vec<std::ffi::OsString>> {
    match fs::read_dir(folder) {
        Ok(entries) => entries
            .map(|entry| entry.ok().map(|entry| entry.file_name()))
            .collect(),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            Some(Vec::new())
        }
        Err(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime};

    use super::ProjectList;
    use crate::{create_project, delete_project, list_projects, rename_project};

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("cutlass-store-listing-{}-{n}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Date every file under `folder` `ago` before now.
    fn age(folder: &Path, ago: Duration) {
        for entry in fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                age(&path, ago);
            } else {
                date(&path, SystemTime::now() - ago);
            }
        }
    }

    fn date(file: &Path, at: SystemTime) {
        let file = fs::File::options().write(true).open(file).unwrap();
        file.set_modified(at).unwrap();
    }

    /// Write `from` over `to` in `file`, keeping its size and its time.
    fn swap(file: &Path, from: &str, to: &str) {
        assert_eq!(from.len(), to.len());
        let at = fs::metadata(file).unwrap().modified().unwrap();
        let text = fs::read_to_string(file).unwrap();
        assert!(text.contains(from));
        fs::write(file, text.replace(from, to)).unwrap();
        date(file, at);
    }

    #[test]
    fn a_project_that_did_not_change_is_not_read_again() {
        let temp = Temp::new();
        let still = create_project(&temp.0).unwrap();
        let edited = create_project(&temp.0).unwrap();
        rename_project(&still, "Still").unwrap();
        rename_project(&edited, "Before").unwrap();
        age(&temp.0, Duration::from_secs(60));
        let mut list = ProjectList::default();
        assert_eq!(list.read(&temp.0), list_projects(&temp.0));

        // A change its size and time do not show is only seen by a read.
        swap(&still.join("draft_info.json"), "Still", "Other");
        rename_project(&edited, "After").unwrap();
        let names = |list: &mut ProjectList| -> Vec<String> {
            let listed = list.read(&temp.0);
            listed.into_iter().map(|project| project.name).collect()
        };
        assert_eq!(names(&mut list), ["After", "Still"]);
        assert_eq!(names(&mut ProjectList::default()), ["After", "Other"]);
    }

    #[test]
    fn a_change_in_any_file_the_list_reads_is_seen() {
        let temp = Temp::new();
        let first = create_project(&temp.0).unwrap();
        create_project(&temp.0).unwrap();
        fs::create_dir_all(first.join("common_attachment")).unwrap();
        fs::write(first.join("common_attachment/extra.json"), "{}").unwrap();
        let mut list = ProjectList::default();
        let timeline = fs::read_dir(first.join("Timelines"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let files = [
            first.join("draft_info.json"),
            first.join("project.json"),
            first.join("draft_biz_config.json"),
            first.join("common_attachment/extra.json"),
            timeline.join("draft_info.json"),
        ];
        for file in files {
            age(&temp.0, Duration::from_secs(60));
            assert_eq!(list.read(&temp.0), list_projects(&temp.0));
            let whole = fs::read(&file).unwrap();
            fs::write(&file, "{").unwrap();
            assert_eq!(list.read(&temp.0), list_projects(&temp.0), "{file:?}");
            fs::write(&file, whole).unwrap();
            assert_eq!(list.read(&temp.0), list_projects(&temp.0), "{file:?}");
            assert_eq!(list.read(&temp.0).len(), 2);
        }
    }

    #[test]
    fn a_project_saved_just_now_is_read_again_though_its_time_stands_still() {
        let temp = Temp::new();
        let project = create_project(&temp.0).unwrap();
        rename_project(&project, "One").unwrap();
        let mut list = ProjectList::default();
        assert_eq!(list.read(&temp.0)[0].name, "One");
        swap(&project.join("draft_info.json"), "\"One\"", "\"Two\"");
        assert_eq!(list.read(&temp.0)[0].name, "Two");
    }

    #[test]
    fn projects_come_and_go_and_another_folder_has_its_own() {
        let temp = Temp::new();
        let mut list = ProjectList::default();
        let one = temp.0.join("one");
        let two = temp.0.join("two");
        assert!(list.read(&one).is_empty());
        let first = create_project(&one).unwrap();
        create_project(&one).unwrap();
        create_project(&two).unwrap();
        age(&temp.0, Duration::from_secs(60));
        assert_eq!(list.read(&one).len(), 2);
        assert_eq!(list.read(&two), list_projects(&two));
        delete_project(&first).unwrap();
        assert_eq!(list.read(&one), list_projects(&one));
        fs::remove_dir_all(&one).unwrap();
        assert!(list.read(&one).is_empty());
        assert!(list.kept.is_empty(), "a project that is gone is let go");
    }
}
