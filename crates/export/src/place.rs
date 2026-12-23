//! Putting a finished file at the place it was asked for.
//!
//! The last step of an export can fail after all the work is done. On
//! Windows a file open in a player cannot be replaced, and writing the new
//! one can take an hour. So a finished file that cannot be put at its place
//! is never deleted: it is kept beside it, and the error names where.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::ExportError;

/// The last number tried for a free name.
const LAST_NUMBER: u32 = 999;

/// Move the finished file at `part` to `destination`, or keep it beside.
pub(crate) fn put_in_place(part: &Path, destination: &Path) -> Result<(), ExportError> {
    fs::rename(part, destination).map_err(|error| {
        keep_finished(
            part,
            destination,
            format!("{} could not be replaced: {error}", destination.display()),
        )
    })
}

/// Keep the finished file at `finished`, which could not be put at `wanted`
/// for the reason `why`, under the first free numbered name beside `wanted`.
/// Where no such name can be had it stays where it is. Answers the error
/// that names the kept file.
#[must_use]
pub fn keep_finished(finished: &Path, wanted: &Path, why: String) -> ExportError {
    if !finished.is_file() {
        return ExportError::File(why);
    }
    let path = move_beside(finished, wanted).unwrap_or_else(|| finished.to_path_buf());
    ExportError::Kept { path, why }
}

fn move_beside(finished: &Path, wanted: &Path) -> Option<PathBuf> {
    let stem = wanted.file_stem()?;
    for number in 2..=LAST_NUMBER {
        let mut name = OsString::from(stem);
        name.push(format!(" {number}"));
        if let Some(extension) = wanted.extension() {
            name.push(".");
            name.push(extension);
        }
        let free = wanted.with_file_name(name);
        // The name is taken by making an empty file there, which fails when
        // there is one, so the move below never lands on someone's file.
        match File::options().write(true).create_new(true).open(&free) {
            Ok(claim) => drop(claim),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(_) => return None,
        }
        // Whatever held its place may hold the finished file itself: a
        // scanner or a sync program reading it. It can still be read, so it
        // is copied, and the first one goes only once the copy is whole.
        if fs::rename(finished, &free).is_ok() || copy_over(finished, &free).is_ok() {
            return Some(free);
        }
        let _ = fs::remove_file(&free);
        return None;
    }
    None
}

fn copy_over(finished: &Path, claimed: &Path) -> std::io::Result<()> {
    fs::copy(finished, claimed)?;
    File::options().write(true).open(claimed)?.sync_all()?;
    let _ = fs::remove_file(finished);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::{keep_finished, put_in_place};
    use crate::ExportError;

    fn folder(name: &str) -> PathBuf {
        let folder =
            std::env::temp_dir().join(format!("cutlass-place-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn a_finished_file_takes_its_place_over_an_old_one() {
        let folder = folder("free");
        let (part, place) = (folder.join(".cut.mp4.part"), folder.join("cut.mp4"));
        fs::write(&part, b"new").unwrap();
        fs::write(&place, b"old").unwrap();
        put_in_place(&part, &place).unwrap();
        assert_eq!(fs::read(&place).unwrap(), b"new");
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        fs::remove_dir_all(&folder).unwrap();
    }

    /// A folder that holds something cannot be replaced by a file on any
    /// system, as a file open in a player cannot on Windows.
    #[test]
    fn a_finished_file_that_cannot_take_its_place_is_kept_under_a_free_name() {
        let folder = folder("held");
        let (part, place) = (folder.join(".cut.mp4.part"), folder.join("cut.mp4"));
        fs::create_dir_all(place.join("held")).unwrap();
        fs::write(folder.join("cut 2.mp4"), b"someone else's").unwrap();
        fs::write(&part, b"new").unwrap();
        let error = put_in_place(&part, &place).unwrap_err();
        let kept = folder.join("cut 3.mp4");
        assert!(
            matches!(&error, ExportError::Kept { path, .. } if *path == kept),
            "{error:?}"
        );
        assert!(error.to_string().contains(&kept.display().to_string()));
        assert_eq!(fs::read(&kept).unwrap(), b"new");
        assert_eq!(
            fs::read(folder.join("cut 2.mp4")).unwrap(),
            b"someone else's"
        );
        assert!(!part.exists());
        // A cache has no use for it.
        let error = error.without_kept();
        assert!(matches!(error, ExportError::File(_)), "{error:?}");
        assert!(!kept.exists());
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_finished_file_that_cannot_be_moved_is_copied_whole() {
        let folder = folder("copied");
        let (finished, claimed) = (folder.join(".cut.mp4.part"), folder.join("cut 2.mp4"));
        fs::write(&finished, b"new").unwrap();
        fs::write(&claimed, b"").unwrap();
        super::copy_over(&finished, &claimed).unwrap();
        assert_eq!(fs::read(&claimed).unwrap(), b"new");
        assert!(!finished.exists());
        // With nothing to copy, the claim is not said to hold it.
        assert!(super::copy_over(&finished, &claimed).is_err());
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_finished_file_with_no_free_name_stays_where_it_is() {
        let folder = folder("stays");
        let finished = folder.join(".cut.mp4.part");
        fs::write(&finished, b"new").unwrap();
        let gone = folder.join("gone").join("cut.mp4");
        let error = keep_finished(&finished, &gone, "no folder".to_owned());
        assert!(
            matches!(&error, ExportError::Kept { path, .. } if *path == finished),
            "{error:?}"
        );
        assert_eq!(fs::read(&finished).unwrap(), b"new");
        fs::remove_file(&finished).unwrap();
        let error = keep_finished(&finished, &gone, "no file".to_owned());
        assert_eq!(error, ExportError::File("no file".to_owned()));
        fs::remove_dir_all(&folder).unwrap();
    }
}
