//! Writes that a crash cannot leave half done.
//!
//! The bytes go to a temporary file beside the target, are flushed to the
//! disk, and then take the target's name in one rename. A crash leaves the
//! old file or the new one, never a torn one.
//!
//! A project folder can come from someone else with a link already at the
//! temporary name. The file is made new there, so nothing is written
//! through such a link, and [`write_atomic_under`] looks where it landed
//! before a byte goes in, so a folder swapped for a link meanwhile does not
//! take the bytes elsewhere either.

use std::fs;
use std::io::{self, Write};
use std::path::Path;

/// Replace `path` with `bytes` in one step. A write that fails, as on a full
/// disk, leaves the file that was there.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_checked(path, bytes, None)
}

/// [`write_atomic`] for a file under the canonical folder `root`; refused
/// when its folder turns out to be elsewhere.
pub(crate) fn write_atomic_under(root: &Path, path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_checked(path, bytes, Some(root))
}

fn write_checked(path: &Path, bytes: &[u8], root: Option<&Path>) -> io::Result<()> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no file name"))?;
    let temp = path.with_file_name(format!(".{name}.saving"));
    let written = (|| {
        let mut file = cutlass_files::create_fresh(&temp)?;
        if let Some(root) = root
            && !temp.canonicalize()?.starts_with(root)
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the folder leads out of the project",
            ));
        }
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temp, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written?;
    cutlass_files::sync_parent(path);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::write_atomic;
    #[cfg(unix)]
    use super::write_atomic_under;

    #[test]
    fn a_write_replaces_the_file_and_leaves_no_temporary_behind() {
        let dir = std::env::temp_dir().join(format!("cutlass-atomic-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("draft_info.json");
        fs::write(&path, b"old").unwrap();
        write_atomic(&path, b"new").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"new");
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, ["draft_info.json"]);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A link planted at the temporary name, and a folder that leads out of
    /// the one the file belongs to.
    #[cfg(unix)]
    #[test]
    fn a_write_never_goes_through_a_link() {
        use std::os::unix::fs::symlink;
        let dir = std::env::temp_dir().join(format!("cutlass-atomic-link-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("project")).unwrap();
        fs::create_dir_all(dir.join("home")).unwrap();
        let dir = dir.canonicalize().unwrap();
        let (project, home) = (dir.join("project"), dir.join("home"));
        let startup = home.join("startup");
        fs::write(&startup, b"mine").unwrap();
        symlink(&startup, project.join(".draft_info.json.saving")).unwrap();
        write_atomic(&project.join("draft_info.json"), b"theirs").unwrap();
        assert_eq!(fs::read(&startup).unwrap(), b"mine");
        assert_eq!(
            fs::read(project.join("draft_info.json")).unwrap(),
            b"theirs"
        );

        symlink(&home, project.join("Timelines")).unwrap();
        let through = project.join("Timelines").join("startup");
        assert!(write_atomic_under(&project, &through, b"theirs").is_err());
        assert_eq!(fs::read(&startup).unwrap(), b"mine");
        assert_eq!(fs::read_dir(&home).unwrap().count(), 1);
        fs::remove_dir_all(&dir).unwrap();
    }
}
