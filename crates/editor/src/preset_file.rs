//! The file a shelf of the user's own presets is kept in.

use std::io;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The bytes of the preset file at `path`: `None` when no file is there
/// yet, which holds no presets.
///
/// Any other failure to read is an `Err`, and never "no presets": the file
/// may hold every preset the user has, behind a lock, a mode or a fault of
/// the moment, and whoever took it for empty would write over them.
pub fn read_preset_file(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// Put `bytes`, a whole preset file, in place of the one at `path`, its
/// folder made when it is missing.
///
/// It is the only copy, so it is replaced in one step: a full disk or a
/// crash part way leaves the presets that were there. A file there that is
/// no JSON was cut short or damaged, and reads as no presets; it is kept
/// beside as `<name>.damaged`, not written over. A file there that cannot
/// be read is left as it is and the write refused, as nobody knows what it
/// holds.
pub fn write_preset_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // A link is followed, so the file it names is the one replaced.
    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let held = read_preset_file(&target).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("the file there could not be read, so it was left as it is: {error}"),
        )
    })?;
    let damaged = held
        .is_some_and(|held| !held.is_empty() && serde_json::from_slice::<Value>(&held).is_err());
    if damaged {
        std::fs::rename(&target, free_beside(&target)?)?;
    }
    cutlass_store::write_atomic(&target, bytes)
}

/// A name beside `target` for a damaged file that no earlier one has:
/// `<name>.damaged`, then `<name>.damaged-2` and on.
fn free_beside(target: &Path) -> io::Result<PathBuf> {
    let name = target.file_name().unwrap_or_default();
    for count in 1..=999 {
        let mut aside = name.to_os_string();
        aside.push(".damaged");
        if count > 1 {
            aside.push(format!("-{count}"));
        }
        let aside = target.with_file_name(aside);
        if std::fs::symlink_metadata(&aside).is_err() {
            return Ok(aside);
        }
    }
    Err(io::Error::other(
        "too many damaged preset files are kept beside it",
    ))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{read_preset_file, write_preset_file};

    #[test]
    fn presets_are_replaced_whole_and_a_damaged_file_is_kept_beside() {
        let dir = std::env::temp_dir().join(format!("cutlass-presets-{}", std::process::id()));
        let file = dir.join("Presets").join("text.json");
        write_preset_file(&file, b"[1]").unwrap();
        // The old file is never written into, so nothing can cut it short:
        // a second name for it still holds all it held.
        let old = dir.join("old");
        fs::hard_link(&file, &old).unwrap();
        write_preset_file(&file, b"[1,2]").unwrap();
        assert_eq!(fs::read(&old).unwrap(), b"[1]");
        assert_eq!(fs::read(&file).unwrap(), b"[1,2]");

        fs::write(&file, b"[1,2").unwrap();
        write_preset_file(&file, b"[3]").unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"[3]");
        let aside = file.with_file_name("text.json.damaged");
        assert_eq!(fs::read(&aside).unwrap(), b"[1,2");
        assert_eq!(fs::read_dir(dir.join("Presets")).unwrap().count(), 2);

        // A second damaged file does not take the first one's place.
        fs::write(&file, b"{\"looks\": [").unwrap();
        write_preset_file(&file, b"[4]").unwrap();
        assert_eq!(fs::read(&aside).unwrap(), b"[1,2");
        let second = file.with_file_name("text.json.damaged-2");
        assert_eq!(fs::read(second).unwrap(), b"{\"looks\": [");
        assert_eq!(fs::read(&file).unwrap(), b"[4]");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_preset_file_holds_none_and_one_that_does_not_read_is_an_error() {
        let dir = std::env::temp_dir().join(format!("cutlass-preset-read-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(read_preset_file(&dir.join("text.json")).unwrap(), None);
        fs::write(dir.join("text.json"), b"[1]").unwrap();
        assert_eq!(
            read_preset_file(&dir.join("text.json")).unwrap().as_deref(),
            Some(&b"[1]"[..])
        );
        // A folder under the file's name is there and does not read, on
        // every system and for every user.
        fs::create_dir_all(dir.join("colour.json")).unwrap();
        assert!(read_preset_file(&dir.join("colour.json")).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A file only another user may read, in a folder the app can write:
    /// the write in one step would rename a new file over it.
    #[cfg(unix)]
    #[test]
    fn a_preset_file_that_cannot_be_read_is_not_replaced() {
        use std::os::unix::fs::PermissionsExt;
        let dir =
            std::env::temp_dir().join(format!("cutlass-preset-closed-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("text.json");
        fs::write(&file, b"[1,2,3]").unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read(&file).is_ok() {
            // Root reads every file, so the case cannot be made here.
            fs::remove_dir_all(&dir).unwrap();
            return;
        }
        let error = write_preset_file(&file, b"[4]").unwrap_err();
        assert!(error.to_string().contains("left as it is"), "{error}");
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"[1,2,3]");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_preset_file_stays_a_link() {
        let dir = std::env::temp_dir().join(format!("cutlass-preset-link-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("kept.json"), b"[1]").unwrap();
        let link = dir.join("text.json");
        std::os::unix::fs::symlink(dir.join("kept.json"), &link).unwrap();
        write_preset_file(&link, b"[2]").unwrap();
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(fs::read(dir.join("kept.json")).unwrap(), b"[2]");
        fs::remove_dir_all(&dir).unwrap();
    }
}
