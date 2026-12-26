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
use std::path::{Component, Path, PathBuf};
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

/// Replace the file at `path` with `bytes` in one step, in a folder others
/// may fill too: a link at `path` is replaced, not followed. On any failure
/// what was there stays.
pub fn replace_here(path: &Path, bytes: &[u8]) -> io::Result<()> {
    swap(path, |aside| write_fresh(aside, bytes))
}

/// [`replace_here`] with a copy of the file at `source`.
pub fn copy_here(source: &Path, path: &Path) -> io::Result<()> {
    swap(path, |aside| {
        // The copy is made by name, so the name is cleared first and not
        // opened here: some disks copy a large file at once that way.
        clear(aside)?;
        fs::copy(source, aside).map(|_| ())
    })
}

/// Fill a hidden file beside `path` and give it `path`'s name.
fn swap(path: &Path, fill: impl FnOnce(&Path) -> io::Result<()>) -> io::Result<()> {
    if path.file_name().is_none() {
        return Err(io::Error::new(ErrorKind::InvalidInput, "no file name"));
    }
    // Two jobs may write one file at once: each has its own name, and a
    // short one, as `path`'s may be as long as the disk allows.
    let aside = path.with_file_name(format!(".cutlass-{}.saving", unique()));
    let written = fill(&aside).and_then(|()| fs::rename(&aside, path));
    if written.is_err() {
        let _ = fs::remove_file(&aside);
    }
    written
}

/// The folder `relative` under `root`, made when it is not there. One that
/// a link, or a `..`, leads out of `root` is refused, and nothing is made
/// outside.
pub fn folder_inside(root: &Path, relative: &str) -> io::Result<PathBuf> {
    let leaves = || {
        io::Error::new(
            ErrorKind::PermissionDenied,
            format!("{relative} leads out of the folder {}", root.display()),
        )
    };
    fs::create_dir_all(root)?;
    let real = root.canonicalize()?;
    let mut folder = root.to_path_buf();
    for part in Path::new(relative).components() {
        let Component::Normal(name) = part else {
            return Err(leaves());
        };
        folder.push(name);
        match fs::create_dir(&folder) {
            Err(error) if error.kind() != ErrorKind::AlreadyExists => return Err(error),
            _ => {}
        }
        // A link that points at nothing has no real place, and is refused.
        if !folder.canonicalize()?.starts_with(&real) {
            return Err(leaves());
        }
    }
    Ok(folder)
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
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "no file name"))?;
    // Two processes may write one settings file: each has its own name.
    let mut aside = OsString::from(".");
    aside.push(name);
    aside.push(format!(".{}.saving", unique()));
    let aside = path.with_file_name(aside);
    let written = (|| {
        let options = options();
        #[cfg(unix)]
        let options = {
            use std::os::unix::fs::OpenOptionsExt;
            let mut options = options;
            if private {
                options.mode(0o600);
            }
            options
        };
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

/// This process's id and a count: a part of a name no other write has now.
fn unique() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let next = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{}-{next}", std::process::id())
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

/// Take away the file or the link at `path`, if there is one.
fn clear(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

fn fresh(path: &Path, options: &OpenOptions) -> io::Result<File> {
    let mut tries = 0;
    loop {
        clear(path)?;
        match options.open(path) {
            Err(error) if error.kind() == ErrorKind::AlreadyExists && tries < TRIES => tries += 1,
            opened => return opened,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(unix)]
    use std::io::ErrorKind;
    use std::io::Write;
    use std::path::PathBuf;

    #[cfg(unix)]
    use super::{copy_here, create_new, is_taken, replace_private};
    use super::{create_fresh, folder_inside, replace, replace_here};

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

    #[cfg(unix)]
    #[test]
    fn a_file_replaced_in_a_shared_folder_goes_through_no_link() {
        use std::os::unix::fs::symlink;
        let folder = folder("here");
        let outside = folder.join("outside");
        fs::write(&outside, b"mine").unwrap();
        let source = folder.join("source");
        fs::write(&source, b"new").unwrap();
        let path = folder.join("cut.srt");
        for copied in [false, true] {
            let _ = fs::remove_file(&path);
            symlink(&outside, &path).unwrap();
            if copied {
                copy_here(&source, &path).unwrap();
            } else {
                replace_here(&path, b"new").unwrap();
            }
            assert_eq!(fs::read(&outside).unwrap(), b"mine");
            assert_eq!(fs::read(&path).unwrap(), b"new");
            assert_eq!(fs::read_dir(&folder).unwrap().count(), 3);
        }
        fs::remove_dir_all(&folder).unwrap();
    }

    /// Two jobs may put one sticker in the project at once, and a name may be
    /// as long as the disk allows.
    #[test]
    fn a_file_replaced_by_many_at_once_is_always_whole() {
        let folder = folder("many");
        let path = folder.join(format!("{}.png", "n".repeat(250)));
        let bytes = vec![7; 1 << 20];
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..20 {
                        replace_here(&path, &bytes).unwrap();
                        assert_eq!(fs::read(&path).unwrap().len(), bytes.len());
                    }
                });
            }
        });
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_folder_inside_is_made_and_one_that_leads_out_is_refused() {
        let folder = folder("inside");
        let root = folder.join("project");
        fs::create_dir(&root).unwrap();
        assert_eq!(
            folder_inside(&root, "Resources/matte").unwrap(),
            root.join("Resources").join("matte")
        );
        assert!(root.join("Resources/matte").is_dir());
        assert!(folder_inside(&root, "Resources/matte").is_ok());
        assert!(folder_inside(&root, "../else").is_err());
        assert!(!folder.join("else").exists());
        #[cfg(unix)]
        {
            let home = folder.join("home");
            fs::create_dir(&home).unwrap();
            fs::remove_dir_all(root.join("Resources")).unwrap();
            for target in [&home, &folder.join("nothing")] {
                std::os::unix::fs::symlink(target, root.join("Resources")).unwrap();
                assert!(folder_inside(&root, "Resources/matte").is_err());
                fs::remove_file(root.join("Resources")).unwrap();
            }
            assert_eq!(fs::read_dir(&home).unwrap().count(), 0);
            assert!(!is_taken(&folder.join("nothing")));
        }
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
