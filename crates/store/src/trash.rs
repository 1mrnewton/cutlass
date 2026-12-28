//! Cutlass's own Trash: deleted projects, kept until they are restored or
//! deleted for good.
//!
//! Each is in a numbered folder of its own under the trash folder: the
//! project's folder, and a note of where it was and when it went. A project
//! on another drive stays on that drive, in a hidden folder beside where it
//! was, and the note says so: copying its media over could take minutes.
//! The note is written before the project moves, so a delete cut short
//! leaves the project in one of the two places, whole.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::StoreError;
use crate::projects::{
    ListedProject, claim_folder, folder_stem, io_error, listed_project, move_over_claim, numbered,
    unix_millis,
};

/// The project's folder inside its numbered one.
const PROJECT: &str = "project";

/// The note beside it.
const NOTE: &str = "trashed.json";

/// The hidden folder on another drive that a project from there is kept in.
const BESIDE: &str = ".cutlass-trash";

/// One project in the Trash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrashedProject {
    /// Its numbered folder, which names it to [`restore_project`] and
    /// [`delete_trashed`].
    pub entry: PathBuf,
    /// The project as it was listed, at the place it is kept now.
    pub project: ListedProject,
    pub deleted: SystemTime,
}

/// What [`NOTE`] says.
#[derive(Default)]
struct Note {
    from: Option<PathBuf>,
    /// Where the project is, when that is not beside the note.
    kept: Option<PathBuf>,
    deleted: Option<SystemTime>,
}

impl Note {
    /// The note in `entry`. One that cannot be read says nothing, and the
    /// project beside it can still be restored.
    fn read(entry: &Path) -> Self {
        let Some(value) = fs::read(entry.join(NOTE))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        else {
            return Self::default();
        };
        let path = |key: &str| value.get(key).and_then(Value::as_str).map(PathBuf::from);
        Self {
            from: path("from"),
            kept: path("kept").filter(|kept| is_beside(kept)),
            deleted: value
                .get("deleted")
                .and_then(Value::as_u64)
                .map(|millis| UNIX_EPOCH + Duration::from_millis(millis)),
        }
    }

    fn write(entry: &Path, from: &Path, kept: Option<&Path>) -> Result<(), StoreError> {
        let path = entry.join(NOTE);
        // A path that is no text is left out: the project then goes back
        // among the others.
        let note = json!({
            "from": from.to_str(),
            "kept": kept.and_then(Path::to_str),
            "deleted": unix_millis(),
        });
        crate::atomic::write_atomic(&path, note.to_string().as_bytes())
            .map_err(|error| io_error(&path, &error))
    }
}

/// Whether `kept` is a place [`keep_beside`] makes. A note is only a file,
/// so no other folder it names is ever moved or deleted.
fn is_beside(kept: &Path) -> bool {
    kept.is_absolute()
        && kept.ends_with(PROJECT)
        && kept
            .parent()
            .and_then(Path::parent)
            .is_some_and(|beside| beside.ends_with(BESIDE))
}

/// Move the project at `path` with everything in its folder to `trash`, and
/// return its folder there. A folder that holds no project is refused.
pub fn trash_project(path: &Path, trash: &Path) -> Result<PathBuf, StoreError> {
    if listed_project(path).is_none() {
        return Err(StoreError::MissingDraft {
            path: path.join("draft_info.json"),
        });
    }
    // The folder itself, not a link to it, which would break as it moves.
    let from = path
        .canonicalize()
        .map_err(|error| io_error(path, &error))?;
    fs::create_dir_all(trash).map_err(|error| io_error(trash, &error))?;
    let (_, entry) = claim_folder(trash, |index| index.to_string())?;
    let moved = Note::write(&entry, &from, None).and_then(|()| {
        match fs::rename(&from, entry.join(PROJECT)) {
            Err(error) if error.kind() == ErrorKind::CrossesDevices => keep_beside(&from, &entry),
            moved => moved.map_err(|error| io_error(&from, &error)),
        }
    });
    if let Err(error) = moved {
        forget(&entry, None);
        return Err(error);
    }
    Ok(entry)
}

/// Move the project at `from` to a hidden folder beside it, and say so in
/// the note of `entry`.
fn keep_beside(from: &Path, entry: &Path) -> Result<(), StoreError> {
    let beside = from.with_file_name(BESIDE);
    fs::create_dir_all(&beside).map_err(|error| io_error(&beside, &error))?;
    let (_, claimed) = claim_folder(&beside, |index| index.to_string())?;
    let kept = claimed.join(PROJECT);
    // Without its place in the note the project would be lost to the Trash.
    let moved = if kept.to_str().is_none() {
        Err(StoreError::Io {
            path: kept.clone(),
            message: "the folder's name is not text".to_owned(),
        })
    } else {
        Note::write(entry, from, Some(&kept))
            .and_then(|()| fs::rename(from, &kept).map_err(|error| io_error(from, &error)))
    };
    if moved.is_err() {
        let _ = fs::remove_dir(&claimed);
        let _ = fs::remove_dir(&beside);
    }
    moved
}

/// The projects in `trash`, the last deleted first. One kept on a drive
/// that is not connected is left out until it is.
#[must_use]
pub fn list_trash(trash: &Path) -> Vec<TrashedProject> {
    let mut found: Vec<TrashedProject> = entries(trash)
        .into_iter()
        .filter_map(|entry| {
            let note = Note::read(&entry);
            let project = listed_project(&place(&entry, &note))?;
            Some(TrashedProject {
                deleted: note.deleted.unwrap_or(project.modified),
                entry,
                project,
            })
        })
        .collect();
    found.sort_by(|left, right| {
        right
            .deleted
            .cmp(&left.deleted)
            .then_with(|| left.entry.cmp(&right.entry))
    });
    found
}

/// The numbered folders in `trash`. Anything else there is not the Trash's.
fn entries(trash: &Path) -> Vec<PathBuf> {
    fs::read_dir(trash)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path())
        .filter(|path| is_entry(path))
        .collect()
}

fn is_entry(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_digit()))
}

/// Where the project of `entry` is.
fn place(entry: &Path, note: &Note) -> PathBuf {
    note.kept.clone().unwrap_or_else(|| entry.join(PROJECT))
}

/// Move the project of `entry` back to where it was, and return its folder.
/// When another has its name by now, it gets the next free one, "… 2"; when
/// the folder it was in is gone, it goes to `projects`.
pub fn restore_project(entry: &Path, projects: &Path) -> Result<PathBuf, StoreError> {
    let note = Note::read(entry);
    let at = place(entry, &note);
    let Some(project) = listed_project(&at) else {
        return Err(StoreError::MissingDraft {
            path: at.join("draft_info.json"),
        });
    };
    let root = note
        .from
        .as_deref()
        .and_then(Path::parent)
        .filter(|parent| parent.is_dir())
        .unwrap_or(projects);
    fs::create_dir_all(root).map_err(|error| io_error(root, &error))?;
    let stem = note.from.as_deref().and_then(Path::file_name).map_or_else(
        || folder_stem(&project.name, "Project"),
        |name| name.to_string_lossy().into_owned(),
    );
    loop {
        let (_, claim) = claim_folder(root, |index| numbered(&stem, index))?;
        match move_over_claim(&at, &claim) {
            Ok(true) => {
                forget(entry, note.kept.as_deref());
                return Ok(claim);
            }
            // Another project took the name just now: on to the next.
            Ok(false) => {}
            Err(error) => {
                let _ = fs::remove_dir(&claim);
                return Err(io_error(&claim, &error));
            }
        }
    }
}

/// Delete the project of `entry`, a folder of the Trash, for good.
pub fn delete_trashed(entry: &Path) -> Result<(), StoreError> {
    let note = Note::read(entry);
    let at = place(entry, &note);
    if !is_entry(entry) || listed_project(&at).is_none() {
        return Err(StoreError::MissingDraft {
            path: at.join("draft_info.json"),
        });
    }
    fs::remove_dir_all(&at).map_err(|error| io_error(&at, &error))?;
    forget(entry, note.kept.as_deref());
    Ok(())
}

/// Delete every project [`list_trash`] finds in `trash` for good. One that
/// cannot be deleted does not keep the others, and the first reason is
/// returned.
pub fn empty_trash(trash: &Path) -> Result<(), StoreError> {
    let mut failed = None;
    for trashed in list_trash(trash) {
        if let Err(error) = delete_trashed(&trashed.entry) {
            failed.get_or_insert(error);
        }
    }
    failed.map_or(Ok(()), Err)
}

/// Remove what is left of `entry` once its project is gone from it. Only
/// empty folders and the note go, so a project still there stays.
fn forget(entry: &Path, kept: Option<&Path>) {
    if let Some(claimed) = kept.and_then(Path::parent) {
        let _ = fs::remove_dir(claimed);
        if let Some(beside) = claimed.parent() {
            let _ = fs::remove_dir(beside);
        }
    }
    let _ = fs::remove_file(entry.join(NOTE));
    let _ = fs::remove_dir(entry);
}

#[cfg(test)]
mod tests;
