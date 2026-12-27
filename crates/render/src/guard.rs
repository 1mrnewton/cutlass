//! Remembers a pipeline group whose build killed the process, so the next
//! launches draw without it instead of dying the same way.
//!
//! A GPU driver's shader compiler can crash inside pipeline creation (Mali
//! on a Pixel 6 Pro did), and nothing in the process can catch that. So
//! before a guarded group is built a mark is written for it, and the mark
//! is taken away once the build returns. A mark found at the next launch
//! means that build never returned. One left-over mark is tried again,
//! since the app may only have been closed mid-build; a second one in a row
//! turns the group off until the program's version changes. A frame then
//! draws without what that group adds (a mask, an effect, a transition)
//! instead of the whole app failing to start.
//!
//! With no folder given ([`guard_pipelines`] not called) nothing is
//! guarded: the desktop, the iPhone and tests build every group as before.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Left-over marks in a row after which a group is turned off.
const TURN_OFF_AFTER: u32 = 2;

static FOLDER: OnceLock<PathBuf> = OnceLock::new();
static OFF: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Guard every guarded pipeline group with marks kept in `folder`, made if
/// it is missing. Call once, before the first picture; later calls change
/// nothing.
pub fn guard_pipelines(folder: &Path) {
    if std::fs::create_dir_all(folder).is_ok() {
        let _ = FOLDER.set(folder.to_path_buf());
    }
}

/// The pipeline groups turned off in this process because their build
/// killed it twice in a row.
#[must_use]
pub fn pipelines_turned_off() -> Vec<&'static str> {
    OFF.lock().map(|off| off.clone()).unwrap_or_default()
}

/// What a mark holds: the program's version, and how many launches in a
/// row found it left over.
fn read_mark(path: &Path) -> Option<(String, u32)> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    let version = lines.next()?.to_owned();
    let found = lines.next()?.trim().parse().ok()?;
    Some((version, found))
}

fn write_mark(path: &Path, found: u32) {
    let _ = std::fs::write(path, format!("{}\n{found}\n", env!("CARGO_PKG_VERSION")));
}

/// One guarded build: decided once, before the group is first built.
pub(crate) struct Guard {
    name: &'static str,
}

impl Guard {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self { name }
    }

    fn mark(&self, folder: &Path) -> PathBuf {
        folder.join(format!("{}.building", self.name))
    }

    /// Whether the group may be built. When it may, its mark is written;
    /// call [`Self::built`] once the build returns.
    pub(crate) fn allows(&self) -> bool {
        let Some(folder) = FOLDER.get() else {
            return true;
        };
        self.allows_in(folder)
    }

    fn allows_in(&self, folder: &Path) -> bool {
        let mark = self.mark(folder);
        let found = match read_mark(&mark) {
            Some((version, found)) if version == env!("CARGO_PKG_VERSION") => found + 1,
            // A mark from another version, or one cut short: try again.
            Some(_) => 1,
            None if mark.exists() => 1,
            None => 0,
        };
        if found >= TURN_OFF_AFTER {
            // Keep the mark as it is, so the group stays off.
            if let Ok(mut off) = OFF.lock()
                && !off.contains(&self.name)
            {
                off.push(self.name);
            }
            return false;
        }
        write_mark(&mark, found);
        true
    }

    /// The build returned: take the mark away.
    pub(crate) fn built(&self) {
        if let Some(folder) = FOLDER.get() {
            let _ = std::fs::remove_file(self.mark(folder));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!(
            "cutlass-render-guard-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn a_build_that_returns_leaves_no_mark() {
        let folder = folder("returns");
        let guard = Guard::new("cuts");
        assert!(guard.allows_in(&folder));
        assert!(guard.mark(&folder).exists());
        std::fs::remove_file(guard.mark(&folder)).unwrap();
        assert!(guard.allows_in(&folder));
    }

    #[test]
    fn one_crash_is_tried_again_and_two_in_a_row_turn_the_group_off() {
        let folder = folder("crashes");
        let guard = Guard::new("keep");
        // Launch one: the build starts and the process dies in it.
        assert!(guard.allows_in(&folder));
        // Launch two: tried again, and it dies again.
        assert!(guard.allows_in(&folder));
        // Launch three, and every one after: off.
        assert!(!guard.allows_in(&folder));
        assert!(!guard.allows_in(&folder));
        assert!(pipelines_turned_off().contains(&"keep"));
    }

    #[test]
    fn a_mark_from_another_version_is_tried_again() {
        let folder = folder("version");
        let guard = Guard::new("effects");
        std::fs::write(guard.mark(&folder), "0.0.1\n5\n").unwrap();
        assert!(guard.allows_in(&folder));
        assert_eq!(
            read_mark(&guard.mark(&folder)),
            Some((env!("CARGO_PKG_VERSION").to_owned(), 1))
        );
    }
}
