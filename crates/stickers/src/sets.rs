//! Sticker sets installed in the Cutlass folder: one folder per set, its
//! `set.json` and its files, as the content crate downloads them.
//!
//! [`load_sets`] reads every set in the folder into the catalog, in place of
//! what was read before. Their bytes are read once and kept for the life of
//! the app, as the bundled files were, so a sticker answers its size,
//! poster and length without the disk. A set loaded again (after an
//! install) is read afresh; what an older read handed out stays valid.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Mutex, RwLock};

use serde::Deserialize;

use crate::{Art, Credit, DRAWN, MAX_OWN_BYTES, Sticker};

/// The set format this build reads.
const SET_FORMAT: u32 = 1;

/// The shelf's order for the sets Cutlass publishes; any other set follows,
/// by id.
const ORDER: [&str; 3] = ["cutlass", "noto-emoji-animation", "noto-emoji"];

#[derive(Deserialize)]
struct SetFile {
    format: u32,
    id: String,
    name: String,
    author: String,
    license: String,
    link: String,
    #[serde(default)]
    license_file: Option<String>,
    stickers: Vec<SetSticker>,
}

#[derive(Deserialize)]
struct SetSticker {
    id: String,
    name: String,
    #[serde(default)]
    tags: String,
    kind: String,
    file: String,
    #[serde(default)]
    source: String,
}

#[derive(Default)]
struct Loaded {
    stickers: Vec<&'static Sticker>,
    credits: Vec<&'static Credit>,
}

static LOADED: RwLock<Loaded> = RwLock::new(Loaded {
    stickers: Vec::new(),
    credits: Vec::new(),
});

/// Each animated sticker's play-through, read the first time it is asked.
static SECONDS: Mutex<Option<HashMap<&'static str, Option<f64>>>> = Mutex::new(None);

fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

/// A file of the set: a plain name in its folder, at most
/// [`MAX_OWN_BYTES`] long.
fn read_file(folder: &Path, name: &str) -> Result<Vec<u8>, String> {
    let plain = !name.is_empty()
        && !name.starts_with('.')
        && name
            .chars()
            .all(|char| char.is_ascii_alphanumeric() || matches!(char, '.' | '_' | '-'));
    if !plain {
        return Err(format!("{name:?} is not a file of the set"));
    }
    let path = folder.join(name);
    let length = fs::metadata(&path)
        .map_err(|error| format!("{}: {error}", path.display()))?
        .len();
    if length > MAX_OWN_BYTES {
        return Err(format!("{name} is too large"));
    }
    fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))
}

/// The art of a sticker of `kind` from `bytes`, when its file is that kind.
fn art_of(kind: &str, file: &str, bytes: &'static [u8]) -> Option<Art> {
    let extension = Path::new(file).extension()?.to_str()?.to_ascii_lowercase();
    match (kind, extension.as_str()) {
        ("picture", "png") => Some(Art::Png(bytes)),
        ("animation", "json") => Some(Art::Lottie(bytes)),
        ("animated-picture", "webp") => Some(Art::Webp(bytes)),
        _ => None,
    }
}

/// Read one set's folder. Stickers whose id is `taken` are left out.
fn read_set(
    folder: &Path,
    taken: &mut HashSet<String>,
    problems: &mut Vec<String>,
) -> Option<(String, Vec<&'static Sticker>, Option<&'static Credit>)> {
    let dir = folder.file_name()?.to_str()?.to_owned();
    let text = fs::read(folder.join("set.json")).ok()?;
    let set: SetFile = match serde_json::from_slice(&text) {
        Ok(set) => set,
        Err(error) => {
            problems.push(format!("{dir}: set.json: {error}"));
            return None;
        }
    };
    if set.format != SET_FORMAT || set.id != dir {
        problems.push(format!("{dir}: not a set this build reads"));
        return None;
    }
    let name = leak(set.name);
    let license = leak(set.license);
    let mut stickers = Vec::new();
    for item in set.stickers {
        if !taken.insert(item.id.clone()) {
            problems.push(format!(
                "{dir}: sticker {} is already on the shelf",
                item.id
            ));
            continue;
        }
        let bytes = match read_file(folder, &item.file) {
            Ok(bytes) => Box::leak(bytes.into_boxed_slice()),
            Err(error) => {
                problems.push(format!("{dir}: {error}"));
                continue;
            }
        };
        let Some(art) = art_of(&item.kind, &item.file, bytes) else {
            problems.push(format!("{dir}: {} is not a {}", item.file, item.kind));
            continue;
        };
        let source = if item.source.is_empty() {
            name
        } else {
            leak(item.source)
        };
        stickers.push(&*Box::leak(Box::new(Sticker {
            id: leak(item.id),
            name: leak(item.name),
            tags: leak(item.tags.to_lowercase()),
            set: name,
            source,
            license,
            art,
        })));
    }
    let credit = match set.license_file {
        Some(file) => match read_file(folder, &file).map(String::from_utf8) {
            Ok(Ok(text)) => Some(&*Box::leak(Box::new(Credit {
                set: name,
                author: leak(set.author),
                license,
                link: leak(set.link),
                text: leak(text),
            }))),
            _ => {
                problems.push(format!("{dir}: its license file does not read"));
                None
            }
        },
        None => None,
    };
    Some((set.id, stickers, credit))
}

/// Read every set in `folder` into the catalog, in place of what was read
/// before; a folder that is not there holds none. What did not read is
/// left out and said in the answer, one line each.
pub fn load_sets(folder: &Path) -> Vec<String> {
    let (loaded, problems) = read(folder);
    *LOADED
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = loaded;
    *SECONDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    problems
}

/// The stickers of every set in `folder`, in shelf order, and what did not
/// read; the catalog is left as it is.
#[cfg(test)]
pub(crate) fn read_folder(folder: &Path) -> (Vec<&'static Sticker>, Vec<String>) {
    let (loaded, problems) = read(folder);
    (loaded.stickers, problems)
}

fn read(folder: &Path) -> (Loaded, Vec<String>) {
    let mut problems = Vec::new();
    let mut folders: Vec<_> = fs::read_dir(folder)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| {
                    path.is_dir()
                        && path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .is_some_and(|name| !name.starts_with('.'))
                })
                .collect()
        })
        .unwrap_or_default();
    folders.sort();
    let mut taken: HashSet<String> = DRAWN.iter().map(|sticker| sticker.id.to_owned()).collect();
    let mut sets: Vec<_> = folders
        .iter()
        .filter_map(|path| read_set(path, &mut taken, &mut problems))
        .collect();
    let rank = |id: &str| {
        ORDER
            .iter()
            .position(|known| *known == id)
            .unwrap_or(ORDER.len())
    };
    sets.sort_by(|a, b| rank(&a.0).cmp(&rank(&b.0)).then_with(|| a.0.cmp(&b.0)));
    let mut loaded = Loaded::default();
    for (_, stickers, credit) in sets {
        loaded.stickers.extend(stickers);
        loaded.credits.extend(credit);
    }
    (loaded, problems)
}

/// The stickers read from sets, in shelf order.
pub(crate) fn loaded_stickers() -> Vec<&'static Sticker> {
    LOADED
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .stickers
        .clone()
}

/// The credits of the sets read, in shelf order.
pub(crate) fn loaded_credits() -> Vec<&'static Credit> {
    LOADED
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .credits
        .clone()
}

/// The play-through of the sticker `id`, worked out once and kept.
pub(crate) fn seconds_of(id: &'static str, work: impl FnOnce() -> Option<f64>) -> Option<f64> {
    let mut cache = SECONDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cache = cache.get_or_insert_with(HashMap::new);
    *cache.entry(id).or_insert_with(work)
}
