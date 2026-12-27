//! Cutlass's downloadable content: the index at `assets.cutlass.sh` and
//! the sets it names, installed into the Cutlass folder.
//!
//! The index is one file, `index/v1.signed`: an Ed25519 signature in hex on
//! its first line, then the index's JSON. It is taken only when the
//! signature checks against [`PUBLIC_KEY`], so a changed bucket, domain or
//! cache can add nothing. Everything below it is pinned by SHA-256: the
//! index names each set's `set.json` by checksum, and each `set.json` names
//! every file of its set by checksum.
//!
//! The last index that checked is kept in the folder, so the shelf still
//! lists what can be downloaded when the network is away; it is checked
//! again each time it is read. An index published before the kept one never
//! takes its place, so an old one served again can not bring back what was
//! withdrawn since.
//!
//! A set installs into `Sticker sets/<id>/` as its `set.json` and its
//! files. It is fetched aside and moved into place only when every file is
//! in and checked, so a set is either whole or not there. What a set's
//! stickers are is the stickers crate's reading of that `set.json`; this
//! crate reads only its file list.

#![forbid(unsafe_code)]

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use cutlass_download::{Checksum, Transport};
use serde::Deserialize;

/// Where the content lives.
pub const BASE: &str = "https://assets.cutlass.sh";

/// The index's path under [`BASE`].
pub const INDEX_PATH: &str = "index/v1.signed";

/// The index formats this build reads.
pub const INDEX_FORMAT: u32 = 1;

/// The set formats this build reads.
pub const SET_FORMAT: u32 = 1;

/// The key the index is signed with (Ed25519, raw). Its private half is
/// kept off the repository by whoever publishes.
pub const PUBLIC_KEY: [u8; 32] = [
    0xe6, 0xfc, 0x5b, 0x14, 0xaa, 0x54, 0xc5, 0x87, 0x3e, 0x4b, 0x1d, 0x80, 0x08, 0xe8, 0x01, 0x0b,
    0xc3, 0x05, 0x1f, 0xec, 0x81, 0x09, 0x1f, 0xcf, 0x00, 0x34, 0xb3, 0xe8, 0xeb, 0x5f, 0x66, 0x5a,
];

/// The folder under the content folder that sticker sets install into.
pub const STICKER_SETS: &str = "Sticker sets";

/// The largest index taken, in bytes.
const MAX_INDEX_BYTES: usize = 1 << 20;

/// The largest file of a set taken, in bytes.
const MAX_FILE_BYTES: u64 = 64 << 20;

/// What went wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContentError {
    /// The network or the server.
    Fetch(String),
    /// The signature, a checksum or a size did not match.
    Untrusted(String),
    /// A file that does not read as what it should be.
    Bad(String),
    /// The Cutlass folder.
    Io(String),
    /// The user stopped it.
    Stopped,
}

impl fmt::Display for ContentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fetch(message) => write!(formatter, "could not download: {message}"),
            Self::Untrusted(message) => write!(formatter, "refused: {message}"),
            Self::Bad(message) => write!(formatter, "unreadable: {message}"),
            Self::Io(message) => formatter.write_str(message),
            Self::Stopped => formatter.write_str("the download was stopped"),
        }
    }
}

impl std::error::Error for ContentError {}

fn io(path: &Path, error: &std::io::Error) -> ContentError {
    ContentError::Io(format!("{}: {error}", path.display()))
}

/// A file under [`BASE`], pinned by checksum.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct FileRef {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

/// A sticker set the index offers.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct SetEntry {
    pub id: String,
    pub name: String,
    pub version: String,
    pub author: String,
    pub license: String,
    /// How many stickers it holds.
    pub stickers: u32,
    /// All its files together, in bytes.
    pub bytes: u64,
    /// Its `set.json`.
    pub manifest: FileRef,
}

/// What can be downloaded.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Index {
    pub format: u32,
    /// When it was published: an ISO 8601 time in UTC, so the later of two
    /// is the greater text.
    pub published: String,
    pub sticker_sets: Vec<SetEntry>,
}

impl Index {
    /// The sticker set with `id`.
    #[must_use]
    pub fn sticker_set(&self, id: &str) -> Option<&SetEntry> {
        self.sticker_sets.iter().find(|set| set.id == id)
    }
}

/// The part of a `set.json` this crate reads.
#[derive(Clone, Debug, Deserialize)]
struct SetFiles {
    format: u32,
    id: String,
    version: String,
    files: Vec<SetFile>,
}

#[derive(Clone, Debug, Deserialize)]
struct SetFile {
    path: String,
    sha256: String,
    bytes: u64,
}

/// A set in the folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Installed {
    pub id: String,
    pub version: String,
}

/// A sticker set as a shelf shows it: offered by the index, in the folder,
/// or both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OfferedSet {
    pub id: String,
    pub name: String,
    pub author: String,
    pub license: String,
    pub stickers: u32,
    pub bytes: u64,
    /// The version in the folder, when it is there.
    pub installed: Option<String>,
    /// A newer version than the one in the folder is offered.
    pub update: bool,
}

/// Every sticker set `index` offers or `installed` holds: the index's
/// order, then any in the folder it no longer names (or every one in the
/// folder, with no index), known only by id.
#[must_use]
pub fn offered_sets(index: Option<&Index>, installed: &[Installed]) -> Vec<OfferedSet> {
    let version_of = |id: &str| {
        installed
            .iter()
            .find(|set| set.id == id)
            .map(|set| set.version.clone())
    };
    let mut sets: Vec<OfferedSet> = index
        .iter()
        .flat_map(|index| &index.sticker_sets)
        .map(|set| {
            let installed = version_of(&set.id);
            OfferedSet {
                id: set.id.clone(),
                name: set.name.clone(),
                author: set.author.clone(),
                license: set.license.clone(),
                stickers: set.stickers,
                bytes: set.bytes,
                update: installed
                    .as_ref()
                    .is_some_and(|version| *version != set.version),
                installed,
            }
        })
        .collect();
    for set in installed {
        if !sets.iter().any(|offered| offered.id == set.id) {
            sets.push(OfferedSet {
                id: set.id.clone(),
                name: set.id.clone(),
                author: String::new(),
                license: String::new(),
                stickers: 0,
                bytes: 0,
                installed: Some(set.version.clone()),
                update: false,
            });
        }
    }
    sets
}

/// A name that is safe as one path part: letters, digits, `.`, `_` and
/// `-`, not starting with a dot.
fn plain(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphanumeric())
        && chars.all(|char| char.is_ascii_alphanumeric() || matches!(char, '.' | '_' | '-'))
}

fn decode_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(text.get(at..at + 2)?, 16).ok())
        .collect()
}

/// Read a signed index: check its signature against `key`, then read it.
pub fn read_signed(bytes: &[u8], key: &[u8; 32]) -> Result<Index, ContentError> {
    let untrusted = |what: &str| ContentError::Untrusted(format!("the index {what}"));
    let split = bytes
        .iter()
        .position(|&byte| byte == b'\n')
        .ok_or_else(|| untrusted("has no signature line"))?;
    let line = std::str::from_utf8(&bytes[..split]).map_err(|_| untrusted("is not text"))?;
    let signature = decode_hex(line.trim()).ok_or_else(|| untrusted("signature is not hex"))?;
    let json = &bytes[split + 1..];
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, key)
        .verify(json, &signature)
        .map_err(|_| untrusted("signature does not check"))?;
    let index: Index = serde_json::from_slice(json)
        .map_err(|error| ContentError::Bad(format!("the index: {error}")))?;
    if index.format != INDEX_FORMAT {
        return Err(ContentError::Bad(format!(
            "the index is format {}; this build reads {INDEX_FORMAT}",
            index.format
        )));
    }
    for set in &index.sticker_sets {
        if !plain(&set.id) || !plain(&set.version) {
            return Err(ContentError::Bad(format!("set id {:?}", set.id)));
        }
    }
    Ok(index)
}

/// The whole of `url`, at most `limit` bytes.
fn get_all(transport: &dyn Transport, url: &str, limit: u64) -> Result<Vec<u8>, ContentError> {
    let mut bytes = Vec::new();
    let mut over = false;
    transport
        .get(url, None, &mut |chunk| {
            if bytes.len() as u64 + chunk.len() as u64 > limit {
                over = true;
                return false;
            }
            bytes.extend_from_slice(chunk);
            true
        })
        .map_err(ContentError::Fetch)?;
    if over {
        return Err(ContentError::Untrusted(format!(
            "{url} is larger than it should be"
        )));
    }
    Ok(bytes)
}

/// `bytes` are `sha256` and `size` long.
fn check(bytes: &[u8], sha256: &str, size: u64, what: &str) -> Result<(), ContentError> {
    let wanted = Checksum::parse(sha256)
        .map_err(|error| ContentError::Bad(format!("{what}'s checksum: {error}")))?;
    if bytes.len() as u64 != size || Checksum::of(bytes) != wanted {
        return Err(ContentError::Untrusted(format!(
            "{what} does not match its checksum"
        )));
    }
    Ok(())
}

/// Write `bytes` to `path` beside it, then rename, so a reader never sees
/// half a file.
fn write_whole(path: &Path, bytes: &[u8]) -> Result<(), ContentError> {
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder).map_err(|error| io(folder, &error))?;
    }
    let aside = path.with_extension("partial");
    fs::write(&aside, bytes).map_err(|error| io(&aside, &error))?;
    fs::rename(&aside, path).map_err(|error| io(path, &error))
}

/// The content in one Cutlass folder, and where it comes from.
#[derive(Clone, Debug)]
pub struct Library {
    base: String,
    key: [u8; 32],
    root: PathBuf,
}

impl Library {
    /// Content from [`BASE`], kept in `root` (the Cutlass folder's content
    /// folder).
    #[must_use]
    pub fn new(root: PathBuf) -> Self {
        Self::from(BASE, PUBLIC_KEY, root)
    }

    /// Content from `base`, signed with `key`.
    #[must_use]
    pub fn from(base: &str, key: [u8; 32], root: PathBuf) -> Self {
        Self {
            base: base.trim_end_matches('/').to_owned(),
            key,
            root,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}/{path}", self.base)
    }

    fn cached_file(&self) -> PathBuf {
        self.root.join(INDEX_PATH)
    }

    /// Where sticker sets install: one folder per set.
    #[must_use]
    pub fn sticker_sets(&self) -> PathBuf {
        self.root.join(STICKER_SETS)
    }

    /// The last index that checked, checked again; `None` when there is
    /// none yet or it no longer checks.
    #[must_use]
    pub fn cached(&self) -> Option<Index> {
        let bytes = fs::read(self.cached_file()).ok()?;
        read_signed(&bytes, &self.key).ok()
    }

    /// Fetch the index, check it, and keep it. On any failure the kept one
    /// stays as it was. When the kept one was published later than the one
    /// fetched, which a cache that lags or a replayed file gives, the kept
    /// one stays and is the answer.
    pub fn refresh(&self, transport: &dyn Transport) -> Result<Index, ContentError> {
        let bytes = get_all(transport, &self.url(INDEX_PATH), MAX_INDEX_BYTES as u64)?;
        let index = read_signed(&bytes, &self.key)?;
        if let Some(kept) = self.cached()
            && kept.published > index.published
        {
            return Ok(kept);
        }
        write_whole(&self.cached_file(), &bytes)?;
        Ok(index)
    }

    /// The sticker sets in the folder, by id. A folder without a readable
    /// `set.json` is not one.
    #[must_use]
    pub fn installed(&self) -> Vec<Installed> {
        let Ok(entries) = fs::read_dir(self.sticker_sets()) else {
            return Vec::new();
        };
        let mut sets: Vec<Installed> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_str()?.to_owned();
                if !plain(&name) {
                    return None;
                }
                let bytes = fs::read(entry.path().join("set.json")).ok()?;
                let set: SetFiles = serde_json::from_slice(&bytes).ok()?;
                (set.id == name).then_some(Installed {
                    id: set.id,
                    version: set.version,
                })
            })
            .collect();
        sets.sort_by(|a, b| a.id.cmp(&b.id));
        sets
    }

    /// Download `set` and put it in the folder, in place of any older one.
    /// `cancelled` is asked between files; `fraction` hears how much is in,
    /// 0 to 1, by bytes.
    pub fn install_sticker_set(
        &self,
        transport: &dyn Transport,
        set: &SetEntry,
        cancelled: &dyn Fn() -> bool,
        fraction: &dyn Fn(f32),
    ) -> Result<PathBuf, ContentError> {
        if !plain(&set.id) || !plain(&set.version) {
            return Err(ContentError::Bad(format!("set id {:?}", set.id)));
        }
        let manifest_bytes = get_all(transport, &self.url(&set.manifest.path), set.manifest.bytes)?;
        check(
            &manifest_bytes,
            &set.manifest.sha256,
            set.manifest.bytes,
            "the set's list",
        )?;
        let manifest: SetFiles = serde_json::from_slice(&manifest_bytes)
            .map_err(|error| ContentError::Bad(format!("the set's list: {error}")))?;
        if manifest.format != SET_FORMAT {
            return Err(ContentError::Bad(format!(
                "the set is format {}; this build reads {SET_FORMAT}",
                manifest.format
            )));
        }
        if manifest.id != set.id || manifest.version != set.version {
            return Err(ContentError::Untrusted(
                "the set's list names another set".to_owned(),
            ));
        }
        for file in &manifest.files {
            if !plain(&file.path) || file.path == "set.json" || file.bytes > MAX_FILE_BYTES {
                return Err(ContentError::Bad(format!("the set's file {:?}", file.path)));
            }
        }

        let sets = self.sticker_sets();
        let aside = sets.join(format!(".{}-{}.partial", set.id, set.version));
        let _ = fs::remove_dir_all(&aside);
        fs::create_dir_all(&aside).map_err(|error| io(&aside, &error))?;
        let folder = set
            .manifest
            .path
            .rsplit_once('/')
            .map_or("", |(folder, _)| folder);
        let total: u64 = manifest
            .files
            .iter()
            .map(|file| file.bytes)
            .sum::<u64>()
            .max(1);
        let mut done = 0;
        let result = (|| {
            for file in &manifest.files {
                if cancelled() {
                    return Err(ContentError::Stopped);
                }
                let path = if folder.is_empty() {
                    file.path.clone()
                } else {
                    format!("{folder}/{}", file.path)
                };
                let bytes = get_all(transport, &self.url(&path), file.bytes)?;
                check(&bytes, &file.sha256, file.bytes, &file.path)?;
                let target = aside.join(&file.path);
                fs::write(&target, &bytes).map_err(|error| io(&target, &error))?;
                done += file.bytes;
                fraction(done as f32 / total as f32);
            }
            let list = aside.join("set.json");
            fs::write(&list, &manifest_bytes).map_err(|error| io(&list, &error))
        })();
        if let Err(error) = result {
            let _ = fs::remove_dir_all(&aside);
            return Err(error);
        }
        let target = sets.join(&set.id);
        let old = sets.join(format!(".{}.old", set.id));
        let _ = fs::remove_dir_all(&old);
        if target.exists() {
            fs::rename(&target, &old).map_err(|error| io(&target, &error))?;
        }
        fs::rename(&aside, &target).map_err(|error| io(&target, &error))?;
        let _ = fs::remove_dir_all(&old);
        Ok(target)
    }

    /// Take the sticker set `id` out of the folder. Projects keep their own
    /// copies of the stickers they use, so nothing placed is lost.
    pub fn remove_sticker_set(&self, id: &str) -> Result<(), ContentError> {
        if !plain(id) {
            return Err(ContentError::Bad(format!("set id {id:?}")));
        }
        let folder = self.sticker_sets().join(id);
        match fs::remove_dir_all(&folder) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(io(&folder, &error)),
        }
    }
}

#[cfg(test)]
mod tests;
