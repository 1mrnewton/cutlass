//! The exclusive hold on `.locked`.
//!
//! Open reads the folder. This hold is the separate step that keeps a second
//! process out. The file stores the loopback socket address the holder
//! listens on, with the token a caller must send, once the holder opens one
//! ([`Hold::set_address`]); until then the address is null. The exclusive
//! lock is what "held" means.
//! While held the file also says `"open":true`; dropping the hold writes it
//! without, releases the lock and leaves the file in place. A file still
//! saying open when the next hold takes it was left by a process that did
//! not close: an app that crashed.
//!
//! The file also names the holding process, by its id and, when the
//! process said what it is ([`name_holder`]), by that name, so a refusal
//! can say which process has the folder: [`StoreError::Held`] carries it,
//! and [`holder`] reads it.
//!
//! The token is what lets a caller edit the project through the holder,
//! so on Unix the file is this user's alone to read: made that way, and
//! narrowed when an earlier build left it wider. A volume that keeps no
//! permissions, as an exFAT drive does, cannot be narrowed and is left as
//! it is.

#[cfg(not(windows))]
use std::fs::TryLockError;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::StoreError;

pub(crate) const LOCK_FILE: &str = ".locked";
const ABSENT_ADDRESS: &[u8] = b"{\"address\":null}\n";
const OPEN_MARK: &[u8] = b"\"open\":true";
/// What this process is, for a lock file to say beside its id.
static HOLDER_NAME: OnceLock<String> = OnceLock::new();
/// The lock file's mode on Unix: its owner reads and writes it, and no one
/// else reads the token in it.
#[cfg(unix)]
const PRIVATE_MODE: u32 = 0o600;
/// Another process has the file open for writing.
#[cfg(windows)]
const ERROR_SHARING_VIOLATION: i32 = 32;

/// Name this process in every lock file it takes from now on, such as
/// "cutlass mcp" or "the Cutlass window", so a process refused a folder
/// can say what holds it. The first name given stays.
pub fn name_holder(name: &str) {
    let _ = HOLDER_NAME.set(name.to_owned());
}

/// The process a lock file names as its holder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Holder {
    /// The process id, when the file names one. An older build wrote none.
    pub pid: Option<u32>,
    /// What the process said it is, such as "cutlass mcp".
    pub name: Option<String>,
    /// The lock file.
    pub lock: PathBuf,
}

impl std::fmt::Display for Holder {
    /// "cutlass mcp (process 412), lock file /p/.locked", with the parts
    /// the file names.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (&self.name, self.pid) {
            (Some(name), Some(pid)) => write!(formatter, "{name} (process {pid})")?,
            (Some(name), None) => write!(formatter, "{name}")?,
            (None, Some(pid)) => write!(formatter, "another Cutlass (process {pid})")?,
            (None, None) => formatter.write_str("another Cutlass")?,
        }
        write!(formatter, ", lock file {}", self.lock.display())
    }
}

/// A process that currently holds `.locked`.
#[derive(Debug)]
pub struct Hold {
    file: File,
    path: PathBuf,
    unclean: bool,
    /// The socket and token named, once [`Self::set_address`] is called.
    address: Option<(String, String)>,
}

impl Hold {
    /// The lock file. It stays inside the project folder.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Name the loopback socket the holder listens on, and the token a
    /// caller must send, for a second host to find with [`held_address`].
    pub fn set_address(&mut self, address: &str, token: &str) -> Result<(), StoreError> {
        self.address = Some((address.to_owned(), token.to_owned()));
        let line = held_line(self.address.as_ref());
        rewrite(&mut self.file, &line).map_err(|error| StoreError::Io {
            path: self.path.clone(),
            message: error.to_string(),
        })
    }

    /// The last process to hold this folder did not let go of it: it
    /// stopped without closing, and the folder is as its last save left it.
    #[must_use]
    pub fn unclean(&self) -> bool {
        self.unclean
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        let _ = rewrite(&mut self.file, ABSENT_ADDRESS);
        #[cfg(not(windows))]
        let _ = self.file.unlock();
    }
}

fn rewrite(file: &mut File, bytes: &[u8]) -> std::io::Result<()> {
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(bytes)?;
    file.flush()
}

/// The text of a held lock file: the socket and token when named, open,
/// this process's id, and its name when it gave one.
fn held_line(address: Option<&(String, String)>) -> Vec<u8> {
    let mut line = serde_json::Map::new();
    match address {
        Some((address, token)) => {
            line.insert("address".to_owned(), address.as_str().into());
            line.insert("token".to_owned(), token.as_str().into());
        }
        None => {
            line.insert("address".to_owned(), serde_json::Value::Null);
        }
    }
    line.insert("open".to_owned(), true.into());
    line.insert("pid".to_owned(), std::process::id().into());
    if let Some(name) = HOLDER_NAME.get() {
        line.insert("by".to_owned(), name.as_str().into());
    }
    format!("{}\n", serde_json::Value::Object(line)).into_bytes()
}

/// The holder a lock file's `bytes` name; parts it does not name are left
/// out, and bytes that are not its JSON name nothing.
fn holder_in(bytes: &[u8], lock: PathBuf) -> Holder {
    let value: serde_json::Value = serde_json::from_slice(bytes).unwrap_or_default();
    Holder {
        pid: value
            .get("pid")
            .and_then(serde_json::Value::as_u64)
            .and_then(|pid| u32::try_from(pid).ok()),
        name: value
            .get("by")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        lock,
    }
}

/// The process the lock file of the project at `path` names as its holder.
/// It says who held the folder last: whether one still holds it is what
/// [`hold`] finds out.
#[must_use]
pub fn holder(path: &Path) -> Holder {
    let lock = path.join(LOCK_FILE);
    let bytes = std::fs::read(&lock).unwrap_or_default();
    holder_in(&bytes, lock)
}

/// The socket address and token the holder of the project at `path` named,
/// when one holds it and listens.
#[must_use]
pub fn held_address(path: &Path) -> Option<(String, String)> {
    let bytes = std::fs::read(path.join(LOCK_FILE)).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let address = value.get("address")?.as_str()?.to_owned();
    let token = value.get("token")?.as_str()?.to_owned();
    Some((address, token))
}

/// Open the lock file at `path`, or make it; `None` when a link is there.
/// The file is either made new or opened without being made, so a link that
/// points at nothing makes no file where it points. A file with a second name
/// may be the user's own elsewhere, so this name is taken away from it, not
/// written; only a plain file is opened, as reading a pipe would never end.
fn open_lock(path: &Path) -> std::io::Result<Option<File>> {
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(PRIVATE_MODE);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // A Windows lock is mandatory: a second host could not read the
        // address out of a locked `.locked`. Shared for reading and
        // deleting but not writing, the open file keeps every other writer
        // out instead, and the system lets go of it when the process ends,
        // as it does a lock. The folder can still be deleted while held.
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_DELETE: u32 = 4;
        options.share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE);
    }
    // Another process may make or remove the file between the two looks.
    let mut tries = 0;
    loop {
        let here = path.symlink_metadata();
        if here.as_ref().is_ok_and(std::fs::Metadata::is_symlink) {
            return Ok(None);
        }
        if here.as_ref().is_ok_and(|here| !here.is_file()) {
            return Err(std::io::Error::other("it is not a file"));
        }
        let opened = options.create_new(here.is_err()).open(path);
        match opened {
            #[cfg(unix)]
            Ok(file) if here.is_ok() && has_other_names(path) && tries < 8 => {
                // While another process holds it, the file stays, and
                // [`hold`] says who that is.
                if matches!(file.try_lock(), Err(TryLockError::WouldBlock)) {
                    return Ok(Some(file));
                }
                if has_other_names(path) {
                    std::fs::remove_file(path)?;
                }
                tries += 1;
            }
            Err(error)
                if matches!(error.kind(), ErrorKind::AlreadyExists | ErrorKind::NotFound)
                    && tries < 8 =>
            {
                tries += 1;
            }
            Err(error) => return Err(error),
            // A link put there since the look, by someone at work in the folder.
            Ok(file) => return Ok((!path.symlink_metadata()?.is_symlink()).then_some(file)),
        }
    }
}

/// Whether the file at `path` is also somewhere else, under another name.
#[cfg(unix)]
fn has_other_names(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    path.symlink_metadata().is_ok_and(|file| file.nlink() > 1)
}

/// Take `.locked` in `path`. A folder that is already held is refused.
pub fn hold(path: &Path) -> Result<Hold, StoreError> {
    let root = path.canonicalize().map_err(|error| StoreError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    if !root.is_dir() {
        return Err(StoreError::Io {
            path: root,
            message: "the project path is not a folder".to_owned(),
        });
    }
    let lock_path = root.join(LOCK_FILE);
    let mut file = match open_lock(&lock_path) {
        Ok(Some(file)) => file,
        Ok(None) => {
            return Err(StoreError::PathEscapes {
                name: LOCK_FILE.to_owned(),
            });
        }
        #[cfg(windows)]
        Err(error) if error.raw_os_error() == Some(ERROR_SHARING_VIOLATION) => {
            // Shared for reading, the file still says who holds it.
            let holder = holder(&root);
            return Err(StoreError::Held { path: root, holder });
        }
        Err(error) => {
            return Err(StoreError::Io {
                path: lock_path,
                message: error.to_string(),
            });
        }
    };
    let canonical = lock_path.canonicalize().map_err(|error| StoreError::Io {
        path: lock_path.clone(),
        message: error.to_string(),
    })?;
    if !canonical.starts_with(&root) {
        return Err(StoreError::PathEscapes {
            name: LOCK_FILE.to_owned(),
        });
    }
    #[cfg(not(windows))]
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            // The lock keeps writers out, not readers: the file says who.
            let mut bytes = Vec::new();
            let _ = file.read_to_end(&mut bytes);
            let holder = holder_in(&bytes, lock_path);
            return Err(StoreError::Held { path: root, holder });
        }
        Err(TryLockError::Error(error)) => {
            return Err(StoreError::Io {
                path: lock_path,
                message: error.to_string(),
            });
        }
    }
    // A file an earlier build made keeps the mode it was made with. It is
    // narrowed only now, once it is known to be the folder's own file and
    // not a link out of it.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = file.set_permissions(std::fs::Permissions::from_mode(PRIVATE_MODE));
    }
    let mut before = Vec::new();
    // A file that cannot be read is no sign of a crash.
    let _ = file.read_to_end(&mut before);
    let unclean = before
        .windows(OPEN_MARK.len())
        .any(|window| window == OPEN_MARK);
    rewrite(&mut file, &held_line(None)).map_err(|error| StoreError::Io {
        path: lock_path.clone(),
        message: error.to_string(),
    })?;
    Ok(Hold {
        file,
        path: lock_path,
        unclean,
        address: None,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct Temp {
        path: PathBuf,
    }

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("cutlass-store-hold-{}-{n}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// The lock file's JSON.
    fn read_json(path: &Path) -> serde_json::Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn a_second_hold_on_the_same_folder_is_refused() {
        let temp = Temp::new();
        let root = temp.path().join("project");
        fs::create_dir(&root).unwrap();
        let first = hold(&root).unwrap();
        let canonical = root.canonicalize().unwrap();
        assert_eq!(first.path(), canonical.join(".locked"));
        let error = hold(&root).unwrap_err();
        let StoreError::Held {
            path,
            holder: named,
        } = error
        else {
            panic!("held");
        };
        assert_eq!(path, root.canonicalize().unwrap());
        // The refusal names the process that holds it, and its lock file.
        assert_eq!(named.pid, Some(std::process::id()));
        assert_eq!(named.lock, canonical.join(".locked"));
        let message = StoreError::Held {
            path: path.clone(),
            holder: named,
        }
        .to_string();
        assert!(message.contains("already held"), "{message}");
        assert!(
            message.contains(&format!("process {}", std::process::id())),
            "{message}"
        );
        assert!(message.contains(".locked"), "{message}");
        let held = read_json(first.path());
        assert_eq!(held["address"], serde_json::Value::Null);
        assert_eq!(held["open"], true);
        assert_eq!(held["pid"], std::process::id());
        assert!(!first.unclean());
        drop(first);
        assert_eq!(
            fs::read(root.join(".locked")).unwrap(),
            b"{\"address\":null}\n"
        );
        let mut second = hold(&root).unwrap();
        assert!(!second.unclean(), "a hold let go is a clean close");
        assert_eq!(read_json(second.path())["open"], true);
        assert_eq!(held_address(&root), None);
        second.set_address("127.0.0.1:4321", "secret").unwrap();
        assert_eq!(
            held_address(&root),
            Some(("127.0.0.1:4321".to_owned(), "secret".to_owned()))
        );
        // Naming the socket keeps the process named.
        assert_eq!(holder(&root).pid, Some(std::process::id()));
        drop(second);
        assert_eq!(held_address(&root), None, "let go, it names no socket");
        assert_eq!(holder(&root).pid, None, "let go, it names no process");
        let third = hold(&root).unwrap();
        assert!(!third.unclean());
    }

    #[test]
    fn a_holder_is_read_from_what_the_file_names() {
        let lock = PathBuf::from("/p/.locked");
        let named = holder_in(
            br#"{"address":null,"open":true,"pid":412,"by":"cutlass mcp"}"#,
            lock.clone(),
        );
        assert_eq!(named.pid, Some(412));
        assert_eq!(named.name.as_deref(), Some("cutlass mcp"));
        assert_eq!(
            named.to_string(),
            format!("cutlass mcp (process 412), lock file {}", lock.display())
        );
        // An older build named no process; broken bytes name nothing.
        for bytes in [&b"{\"address\":null,\"open\":true}"[..], b"not json", b""] {
            let unnamed = holder_in(bytes, lock.clone());
            assert_eq!((unnamed.pid, unnamed.name.as_deref()), (None, None));
            assert!(
                unnamed
                    .to_string()
                    .starts_with("another Cutlass, lock file")
            );
        }
        // A pid past 32 bits is no pid.
        assert_eq!(holder_in(br#"{"pid":99999999999}"#, lock).pid, None);
    }

    #[cfg(unix)]
    #[test]
    fn the_lock_file_is_its_owners_alone_to_read() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        let temp = Temp::new();
        // A new lock file is made private, whatever the umask leaves.
        let root = temp.path().join("project");
        fs::create_dir(&root).unwrap();
        let mut held = hold(&root).unwrap();
        assert_eq!(mode(held.path()), 0o600);
        held.set_address("127.0.0.1:4321", "secret").unwrap();
        assert_eq!(mode(held.path()), 0o600);
        drop(held);
        assert_eq!(mode(&root.join(".locked")), 0o600);
        // One an earlier build left for everyone to read is narrowed
        // before a token is written into it.
        let older = temp.path().join("older");
        fs::create_dir(&older).unwrap();
        let lock = older.join(".locked");
        fs::write(&lock, b"{\"address\":null}\n").unwrap();
        fs::set_permissions(&lock, fs::Permissions::from_mode(0o644)).unwrap();
        let held = hold(&older).unwrap();
        assert_eq!(mode(&lock), 0o600);
        drop(held);
        // A link out of the folder is refused, and what it points at keeps
        // its mode.
        let outside = temp.path().join("outside");
        fs::create_dir(&outside).unwrap();
        let external = outside.join("held");
        fs::write(&external, b"keep").unwrap();
        fs::set_permissions(&external, fs::Permissions::from_mode(0o644)).unwrap();
        let linked = temp.path().join("linked");
        fs::create_dir(&linked).unwrap();
        std::os::unix::fs::symlink(&external, linked.join(".locked")).unwrap();
        assert!(hold(&linked).is_err());
        assert_eq!(mode(&external), 0o644);
    }

    #[test]
    fn a_hold_that_was_never_let_go_is_an_unclean_close() {
        let temp = Temp::new();
        let root = temp.path().join("project");
        fs::create_dir(&root).unwrap();
        // A process that stopped without closing leaves the lock free and
        // the file still saying open.
        fs::write(
            root.join(".locked"),
            b"{\"address\":null,\"open\":true,\"pid\":1}\n",
        )
        .unwrap();
        let next = hold(&root).unwrap();
        assert!(next.unclean());
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_file_that_leaves_the_folder_is_refused() {
        let temp = Temp::new();
        let root = temp.path().join("project");
        let outside = temp.path().join("outside");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        let external = outside.join("held");
        fs::write(&external, b"keep").unwrap();
        std::os::unix::fs::symlink(&external, root.join(".locked")).unwrap();
        let error = hold(&root).unwrap_err();
        assert!(matches!(error, StoreError::PathEscapes { .. }));
        assert_eq!(fs::read(&external).unwrap(), b"keep");
        // A link at nothing yet makes no file where it points.
        fs::remove_file(root.join(".locked")).unwrap();
        let absent = outside.join("absent");
        std::os::unix::fs::symlink(&absent, root.join(".locked")).unwrap();
        let error = hold(&root).unwrap_err();
        assert!(matches!(error, StoreError::PathEscapes { .. }));
        assert!(!absent.exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_that_is_a_second_name_of_a_file_elsewhere_leaves_it_alone() {
        use std::os::unix::fs::PermissionsExt;
        let temp = Temp::new();
        let root = temp.path().join("project");
        fs::create_dir(&root).unwrap();
        let mine = temp.path().join("mine");
        fs::write(&mine, b"keep").unwrap();
        fs::set_permissions(&mine, fs::Permissions::from_mode(0o644)).unwrap();
        fs::hard_link(&mine, root.join(".locked")).unwrap();
        let held = hold(&root).unwrap();
        assert_eq!(fs::read(&mine).unwrap(), b"keep");
        let mode = fs::metadata(&mine).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o644);
        // A name given to it while it is held, as a backup may, frees nothing.
        fs::hard_link(root.join(".locked"), temp.path().join("backup")).unwrap();
        assert!(matches!(hold(&root), Err(StoreError::Held { .. })));
        drop(held);
        drop(hold(&root).unwrap());
        // Not a file at all.
        fs::remove_file(root.join(".locked")).unwrap();
        fs::create_dir(root.join(".locked")).unwrap();
        assert!(matches!(hold(&root), Err(StoreError::Io { .. })));
    }

    #[test]
    fn a_missing_folder_is_named() {
        let temp = Temp::new();
        let missing = temp.path().join("gone");
        let error = hold(&missing).unwrap_err();
        let StoreError::Io { path, .. } = error else {
            panic!("io");
        };
        assert_eq!(path, missing);
    }
}
