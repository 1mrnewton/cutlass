//! Files written whole, and never through a link left where they go.
//!
//! A project, a template or an export folder may come from someone else, by
//! an archive, a repository or a shared drive. Such a folder can hold a link
//! under any name Cutlass is known to write, a temporary one too, and
//! opening that name to write goes to whatever file the link points at.
//! [`create_fresh`] and [`create_new`] make the file themselves: the system
//! refuses to make a file where a link is, so what they answer is a new
//! file at that very name.
//!
//! [`replace`] is for the files Cutlass keeps for the user, such as the
//! settings: the bytes go to a new file beside it, reach the disk, and take
//! its name in one rename, so a full disk or a crash leaves the old file.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Times a name is cleared and asked for again before it is given up, when
/// something else keeps putting a file there.
const TRIES: u32 = 8;

/// Whether anything at all is at `path`: a file, a folder, or a link, also
/// one that points at nothing.
#[must_use]
pub fn is_taken(path: &Path) -> bool {
    path.symlink_metadata().is_ok()
}

/// Make the file at `path`, open to read and write. Anything already there,
/// a link that points at nothing included, is refused with
/// [`ErrorKind::AlreadyExists`].
pub fn create_new(path: &Path) -> io::Result<File> {
    options().open(path)
}

/// Make an empty file at `path`, open to read and write, in place of a file
/// or a link left there. A link is taken away, never written through; a
/// folder is refused.
pub fn create_fresh(path: &Path) -> io::Result<File> {
    fresh(path, &options())
}

/// Write `bytes` to a file [`create_fresh`] makes at `path`, on the disk
/// before the call returns.
pub fn write_fresh(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = create_fresh(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Replace the user's own file at `path` with `bytes` in one step, keeping
/// who may read it. On any failure the file is as it was. A link at `path`
/// is followed, as a user may keep such a file elsewhere: use this only in a
/// folder no one else fills.
pub fn replace(path: &Path, bytes: &[u8]) -> io::Result<()> {
    replace_with(path, bytes, false)
}

/// [`replace`] for a file only this user may read. The new file is made that
/// way, so its bytes are never open to others, not even for a moment. On
/// Windows the folder's own rules hold.
pub fn replace_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    replace_with(path, bytes, true)
}

fn replace_with(path: &Path, bytes: &[u8], private: bool) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "no file name"))?;
    // Two processes may write one settings file: each has its own name.
    let mut aside = OsString::from(".");
    aside.push(name);
    aside.push(format!(
        ".{}-{}.saving",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let aside = path.with_file_name(aside);
    let written = (|| {
        let mut options = options();
        #[cfg(unix)]
        if private {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = fresh(&aside, &options)?;
        #[cfg(unix)]
        if !private && let Ok(before) = fs::metadata(&path) {
            let _ = file.set_permissions(before.permissions());
        }
        #[cfg(not(unix))]
        let _ = private;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&aside, &path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&aside);
    }
    written?;
    sync_parent(&path);
    Ok(())
}

/// Flush the folder `path` is in, so a rename there is on the disk, where
/// the system lets a folder be opened. Elsewhere the rename alone stands.
pub fn sync_parent(path: &Path) {
    let parent = match path.parent() {
        Some(parent) if parent.as_os_str().is_empty() => PathBuf::from("."),
        Some(parent) => parent.to_path_buf(),
        None => return,
    };
    if let Ok(folder) = File::open(parent) {
        let _ = folder.sync_all();
    }
}

fn options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create_new(true);
    options
}

fn fresh(path: &Path, options: &OpenOptions) -> io::Result<File> {
    let mut tries = 0;
    loop {
        match fs::remove_file(path) {
            Err(error) if error.kind() != ErrorKind::NotFound => return Err(error),
            _ => {}
        }
        match options.open(path) {
            Err(error) if error.kind() == ErrorKind::AlreadyExists && tries < TRIES => tries += 1,
            opened => return opened,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{ErrorKind, Write};
    use std::path::PathBuf;

    use super::{create_fresh, create_new, is_taken, replace, replace_private};

    fn folder(name: &str) -> PathBuf {
        let folder =
            std::env::temp_dir().join(format!("cutlass-files-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn a_fresh_file_takes_the_place_of_an_old_one_and_a_folder_is_refused() {
        let folder = folder("fresh");
        let path = folder.join("part");
        fs::write(&path, b"a longer old one").unwrap();
        create_fresh(&path).unwrap().write_all(b"new").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"new");
        assert!(create_fresh(&folder).is_err());
        fs::remove_dir_all(&folder).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_taken_away_or_refused_and_never_written_through() {
        let folder = folder("link");
        let outside = folder.join("outside");
        fs::write(&outside, b"mine").unwrap();
        let link = folder.join("part");
        for target in [&outside, &folder.join("nothing")] {
            std::os::unix::fs::symlink(target, &link).unwrap();
            assert!(is_taken(&link));
            let refused = create_new(&link).unwrap_err();
            assert_eq!(refused.kind(), ErrorKind::AlreadyExists);
            create_fresh(&link).unwrap().write_all(b"new").unwrap();
            assert!(!link.is_symlink());
            assert_eq!(fs::read(&link).unwrap(), b"new");
            fs::remove_file(&link).unwrap();
        }
        assert_eq!(fs::read(&outside).unwrap(), b"mine");
        assert!(!folder.join("nothing").exists());
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_replaced_file_is_whole_and_alone() {
        let folder = folder("replace");
        let path = folder.join("settings.json");
        replace(&path, b"one").unwrap();
        replace(&path, b"two").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"two");
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        fs::remove_dir_all(&folder).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_replaced_file_keeps_its_mode_and_the_link_to_it() {
        use std::os::unix::fs::PermissionsExt;
        let folder = folder("mode");
        let kept = folder.join("dotfiles.json");
        fs::write(&kept, b"old").unwrap();
        fs::set_permissions(&kept, fs::Permissions::from_mode(0o640)).unwrap();
        let path = folder.join("settings.json");
        std::os::unix::fs::symlink(&kept, &path).unwrap();
        replace(&path, b"new").unwrap();
        assert!(path.is_symlink());
        assert_eq!(fs::read(&kept).unwrap(), b"new");
        let mode = |path: &PathBuf| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&kept), 0o640);
        replace_private(&kept, b"key").unwrap();
        assert_eq!(mode(&kept), 0o600);
        fs::remove_dir_all(&folder).unwrap();
    }

    /// A folder that takes no new file stands for a full disk: the write
    /// fails before the old file is touched.
    #[cfg(unix)]
    #[test]
    fn a_write_that_fails_leaves_the_old_file() {
        use std::os::unix::fs::PermissionsExt;
        let folder = folder("full");
        let path = folder.join("settings.json");
        fs::write(&path, b"old").unwrap();
        fs::set_permissions(&folder, fs::Permissions::from_mode(0o500)).unwrap();
        let refused = replace(&path, b"new").is_err();
        fs::set_permissions(&folder, fs::Permissions::from_mode(0o700)).unwrap();
        // Root writes anywhere, so there the write simply lands.
        assert_eq!(
            fs::read(&path).unwrap(),
            if refused { b"old" } else { b"new" }
        );
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        fs::remove_dir_all(&folder).unwrap();
    }
}
