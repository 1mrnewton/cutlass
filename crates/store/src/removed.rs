//! Filled videos for AI remove, kept in the project's
//! `Resources/video_removed` folder.
//!
//! A filled video is one stretch of one source file with something taken
//! out and filled on every frame, a picture for each of the file's own
//! frames at its time, made once by a slow job and kept with the project
//! so export and other machines find it. Its name works as a matte video's
//! does: a hash of the file as it is on disk, the method and the removal's
//! settings, then the stretch. So trimming a clip keeps it, and a changed
//! source, pick or grow finds none.

use std::path::{Path, PathBuf};

use cutlass_model::TimeRange;

use crate::StoreError;
use crate::enhance::{copy_file, find_copy, source_stems};
use crate::matte::{carry_made, remove_made_but};

const REMOVED_DIR: &str = "video_removed";

/// What a filled video was made from and how.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoveKey {
    /// The source file, as the shell opened it.
    pub source: PathBuf,
    /// The models and method that made it, so a better one makes new ones.
    pub method: String,
    /// What the removal's picks and grow are worth.
    pub removal: String,
}

impl RemoveKey {
    fn stems(&self, project: &Path) -> Result<Vec<String>, StoreError> {
        let mut bytes = b"removed\0".to_vec();
        bytes.extend_from_slice(self.method.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(self.removal.as_bytes());
        source_stems(project, &self.source, &bytes)
    }
}

/// Where the filled video of `range` made as `key` says goes, in the
/// project at `project`. The folder is made; the file is not.
pub fn removed_file(
    project: &Path,
    key: &RemoveKey,
    range: &TimeRange,
) -> Result<PathBuf, StoreError> {
    copy_file(project, &key.stems(project)?, REMOVED_DIR, range)
}

/// The shortest filled video made as `key` says whose stretch covers
/// `range`, and that stretch, or `None` when there is none or the source
/// cannot be read.
#[must_use]
pub fn find_removed(
    project: &Path,
    key: &RemoveKey,
    range: &TimeRange,
) -> Option<(PathBuf, TimeRange)> {
    find_copy(project, &key.stems(project).ok()?, REMOVED_DIR, range)
}

/// Remove every filled video in the project at `project` but those in
/// `keep`, and any a job left half written; how many went.
pub fn remove_removed_but(project: &Path, keep: &[PathBuf]) -> Result<usize, StoreError> {
    remove_made_but(project, REMOVED_DIR, keep)
}

/// Copy the filled videos of the project or template at `from` into the
/// project at `to`, as mattes are copied, and return the copies.
pub(crate) fn carry_removed(from: &Path, to: &Path) -> Result<Vec<PathBuf>, StoreError> {
    carry_made(from, to, REMOVED_DIR)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(source: &Path, removal: &str) -> RemoveKey {
        RemoveKey {
            source: source.to_path_buf(),
            method: "m".into(),
            removal: removal.into(),
        }
    }

    #[test]
    fn a_filled_video_is_found_by_its_source_settings_and_stretch() {
        let dir = std::env::temp_dir().join(format!("cutlass-removed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("clip.mp4");
        std::fs::write(&source, b"frames").unwrap();
        let held = TimeRange::new(1_000, 5_000_000);
        let file = removed_file(&dir, &key(&source, "a"), &held).unwrap();
        assert!(file.to_string_lossy().contains("video_removed"));
        std::fs::write(&file, b"made").unwrap();

        let inside = TimeRange::new(2_000, 1_000_000);
        let (found, stretch) = find_removed(&dir, &key(&source, "a"), &inside).unwrap();
        assert_eq!(
            (found.canonicalize().unwrap(), stretch),
            (file.canonicalize().unwrap(), held)
        );
        assert!(find_removed(&dir, &key(&source, "b"), &inside).is_none());
        assert!(find_removed(&dir, &key(&source, "a"), &TimeRange::new(0, 10)).is_none());

        assert_eq!(
            remove_removed_but(&dir, std::slice::from_ref(&file)).unwrap(),
            0
        );
        assert_eq!(remove_removed_but(&dir, &[]).unwrap(), 1);
        assert!(!file.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
