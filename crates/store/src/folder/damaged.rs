//! Reading a folder in which a file is damaged.
//!
//! Every save leaves the cut in three places: the main timeline's file, the
//! top `draft_info.json` and its `.bak`. The project index has a `.bak` too.
//! A file that does not parse is read from a copy that does, and a file with
//! no copy (the layout, the bins, the id map, the settings) from its empty
//! start, so one bad file does not hide the whole project. A file past a
//! bound of this loader is refused as before: it is not damage.
//!
//! Reading writes nothing. [`super::open`] keeps each damaged file as
//! `<name>.damaged`, and so does every save of a folder that was read past
//! one, before it writes over what was left: a folder read and saved again
//! without being opened, as a rename is, loses nothing either.

use std::collections::BTreeMap;
use std::fs;
use std::hash::{DefaultHasher, Hasher};
use std::path::Path;

use cutlass_model::Draft;
use serde_json::Map;

use super::{
    BIZ_CONFIG_FILE, DRAFT_FILE, ID_MAP_FILE, LAYOUT_FILE, META_FILE, PROJECT_FILE, ProjectIndex,
    TIMELINES_DIR, TimelineEntry, VIRTUAL_STORE_FILE, io_error, read_existing, read_optional,
    read_required, require_component, stay_inside, write_bytes,
};
use crate::StoreError;
use crate::json::{parse_draft, parse_struct};

/// What a kept damaged file's name ends in.
const KEPT: &str = ".damaged";
/// The most damaged versions of one file kept beside it.
const MOST_KEPT: u32 = 8;

/// The files of a folder that did not parse, and what stood in for them.
#[derive(Debug, Default)]
pub(crate) struct Damage {
    /// Each damaged file, by its path in the folder with `/` between.
    pub(crate) files: Vec<String>,
    /// The top file and the main timeline's were not both read as they are,
    /// so there are no two versions to hold against each other.
    pub(super) copies_stand_in: bool,
    /// The same files, as a save knows them again.
    pub(super) unkept: Unkept,
}

/// What a damaged file held when it was read, to know those bytes again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Print {
    length: usize,
    hash: u64,
}

impl Print {
    fn of(bytes: &[u8]) -> Self {
        let mut hasher = DefaultHasher::new();
        hasher.write(bytes);
        Self {
            length: bytes.len(),
            hash: hasher.finish(),
        }
    }
}

/// The damaged files a folder was read past, which its next save keeps
/// before it writes over them. They are no part of what the project is, so
/// two folders are equal whatever each was read past.
#[derive(Clone, Debug, Default)]
pub(crate) struct Unkept(Vec<(String, Print)>);

impl PartialEq for Unkept {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Unkept {
    /// Keep each of these files that still holds under `root` what it held
    /// when it was read. One that a save has since written, that was taken
    /// away, or that is not in this folder at all is passed over.
    pub(super) fn keep(&self, root: &Path) -> Result<(), StoreError> {
        for (file, print) in &self.0 {
            let path = root.join(file);
            if !kept_on_save(&path) || stay_inside(root, &path).is_err() {
                continue;
            }
            if let Some(bytes) = read_optional(&path)?
                && Print::of(&bytes) == *print
            {
                keep_bytes(root, &path, &bytes)?;
            }
        }
        Ok(())
    }
}

/// Whether `path` is a file a save may write over. A save leaves the other
/// files of the attachment folder alone.
fn kept_on_save(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| is_kept(&format!("{name}{KEPT}")))
}

impl Damage {
    /// Record that `file`, which holds `bytes`, did not parse.
    pub(super) fn note(&mut self, file: &str, bytes: &[u8]) {
        self.files.push(file.to_owned());
        self.unkept.0.push((file.to_owned(), Print::of(bytes)));
    }

    pub(super) fn holds(&self, file: &str) -> bool {
        self.files.iter().any(|damaged| damaged == file)
    }
}

/// What became of a damaged file a folder was opened past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DamagedPart {
    /// The cut or the project's index: read from a copy that was whole, or
    /// the index made again from the timelines.
    FromCopy,
    /// A file with no copy (the layout, the bins, the id map, the settings,
    /// the library's folders): that part of the project started empty.
    /// What was left of the file is beside it, ending in `.damaged`.
    Lost,
    /// A timeline that is not the main one, or another attachment file:
    /// left out of the project, and left as it is on disk.
    LeftOut,
}

/// What became of `file`, a damaged file as [`crate::RepairNote::DamagedFile`]
/// names it, in a project whose main timeline is `main_timeline`.
#[must_use]
pub fn damaged_part(file: &str, main_timeline: &str) -> DamagedPart {
    let name = file.rsplit('/').next().unwrap_or(file);
    if file == DRAFT_FILE || file == PROJECT_FILE {
        DamagedPart::FromCopy
    } else if let Some(timeline) = file
        .strip_prefix(TIMELINES_DIR)
        .and_then(|rest| rest.strip_prefix('/'))
        .and_then(|rest| rest.strip_suffix(DRAFT_FILE))
    {
        if timeline.trim_end_matches('/') == main_timeline {
            DamagedPart::FromCopy
        } else {
            DamagedPart::LeftOut
        }
    } else if is_kept(&format!("{name}{KEPT}")) {
        DamagedPart::Lost
    } else {
        DamagedPart::LeftOut
    }
}

/// Whether `error` says a file's bytes are not what was saved. A file past
/// one of the loader's bounds is whole, and refused.
fn is_damage(error: &StoreError) -> bool {
    matches!(error, StoreError::Json { message, .. }
        if !message.starts_with("recursion limit exceeded"))
}

/// Whether a file named `name` is a damaged one [`keep`] put aside.
pub(crate) fn is_kept(name: &str) -> bool {
    let Some((file, tail)) = name.rsplit_once(KEPT) else {
        return false;
    };
    let numbered = tail.is_empty()
        || tail
            .strip_prefix('-')
            .is_some_and(|number| number.parse::<u32>().is_ok());
    numbered
        && [
            DRAFT_FILE,
            PROJECT_FILE,
            LAYOUT_FILE,
            META_FILE,
            ID_MAP_FILE,
            BIZ_CONFIG_FILE,
            VIRTUAL_STORE_FILE,
        ]
        .contains(&file)
}

/// Copy each damaged file beside itself, so that what is left of it is not
/// lost to the next save. A version already kept is not kept twice.
pub(super) fn keep(root: &Path, damage: &Damage) -> Result<(), StoreError> {
    for file in &damage.files {
        let path = root.join(file);
        if kept_on_save(&path) {
            keep_bytes(root, &path, &read_existing(&path)?)?;
        }
    }
    Ok(())
}

/// Write `bytes`, what is left of the damaged file at `path`, beside it,
/// unless that version is already there.
fn keep_bytes(root: &Path, path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return Ok(());
    };
    for number in 1..=MOST_KEPT {
        let kept = path.with_file_name(if number == 1 {
            format!("{name}{KEPT}")
        } else {
            format!("{name}{KEPT}-{number}")
        });
        stay_inside(root, &kept)?;
        match read_optional(&kept)? {
            Some(there) if there == bytes => break,
            Some(_) if number < MOST_KEPT => {}
            _ => {
                write_bytes(root, &kept, bytes)?;
                break;
            }
        }
    }
    Ok(())
}

/// The top draft, the project index and every timeline's draft.
pub(super) struct Cuts {
    pub(super) draft: Draft,
    pub(super) project: ProjectIndex,
    pub(super) timelines: BTreeMap<String, Draft>,
}

/// Read the cuts of the folder, each damaged one from its copy. A folder
/// whose cut is damaged everywhere fails with that file's error.
pub(super) fn read_cuts(root: &Path, damage: &mut Damage) -> Result<Cuts, StoreError> {
    let top_path = root.join(DRAFT_FILE);
    let top_bytes = read_required(&top_path)?;
    let top = parse_draft(&top_bytes, &top_path);
    if let Err(error) = &top
        && is_damage(error)
    {
        damage.note(DRAFT_FILE, &top_bytes);
    }
    drop(top_bytes);
    let index = read_index(root, damage)?;
    let (mut timelines, mut unread) = read_timelines(root, damage)?;
    let named = match &index {
        Index::Read(project) if !project.main_timeline_id.is_empty() => {
            Some(project.main_timeline_id.clone())
        }
        _ => None,
    };
    let draft = match top {
        Ok(draft) => draft,
        Err(error) if is_damage(&error) => {
            damage.copies_stand_in = true;
            let main = match &named {
                Some(id) => timelines.get(id),
                // With no index to name the main one, only one can be it.
                None if timelines.len() == 1 => timelines.values().next(),
                None => None,
            };
            main.cloned().or_else(|| backup_draft(root)).ok_or(error)?
        }
        Err(error) => return Err(error),
    };
    if let Some(id) = &named
        && let Some(error) = unread.remove(id)
    {
        damage.copies_stand_in = true;
        let copy = Some(&draft)
            .filter(|draft| draft.id.as_str() == id)
            .cloned()
            .or_else(|| backup_draft(root).filter(|draft| draft.id.as_str() == id));
        timelines.insert(id.clone(), copy.ok_or(error)?);
    }
    let project = match index {
        Index::Read(project) => project,
        Index::Missing => ProjectIndex {
            main_timeline_id: draft.id.to_string(),
            timelines: vec![entry(&draft)],
            rest: Map::new(),
        },
        Index::Damaged => {
            let id = draft.id.to_string();
            require_component(&id)?;
            if !timelines.contains_key(&id) {
                damage.copies_stand_in = true;
                timelines.insert(id.clone(), draft.clone());
            }
            let others = timelines
                .iter()
                .filter(|(folder, other)| **folder != id && other.id.as_str() == folder.as_str())
                .map(|(_, other)| entry(other));
            ProjectIndex {
                timelines: std::iter::once(entry(&draft)).chain(others).collect(),
                main_timeline_id: id,
                rest: Map::new(),
            }
        }
    };
    Ok(Cuts {
        draft,
        project,
        timelines,
    })
}

fn entry(draft: &Draft) -> TimelineEntry {
    TimelineEntry {
        id: draft.id.to_string(),
        name: draft.name.clone(),
        ..TimelineEntry::default()
    }
}

/// `name`'s `.bak`, when it is there, inside the folder and whole.
fn backup<T>(
    root: &Path,
    name: &str,
    parse: impl Fn(&[u8], &Path) -> Result<T, StoreError>,
) -> Option<T> {
    let path = root.join(format!("{name}.bak"));
    stay_inside(root, &path).ok()?;
    let bytes = read_optional(&path).ok()??;
    parse(&bytes, &path).ok()
}

fn backup_draft(root: &Path) -> Option<Draft> {
    backup(root, DRAFT_FILE, parse_draft)
}

enum Index {
    /// The file, or its `.bak`.
    Read(ProjectIndex),
    Missing,
    Damaged,
}

fn read_index(root: &Path, damage: &mut Damage) -> Result<Index, StoreError> {
    let path = root.join(PROJECT_FILE);
    let Some(bytes) = read_optional(&path)? else {
        return Ok(Index::Missing);
    };
    let project = match parse_struct::<ProjectIndex>(&bytes, &path) {
        Ok(project) => project,
        Err(error) if is_damage(&error) => {
            damage.note(PROJECT_FILE, &bytes);
            match backup(root, PROJECT_FILE, parse_struct::<ProjectIndex>) {
                Some(project) => project,
                None => return Ok(Index::Damaged),
            }
        }
        Err(error) => return Err(error),
    };
    if !project.main_timeline_id.is_empty() {
        require_component(&project.main_timeline_id)?;
    }
    for entry in &project.timelines {
        require_component(&entry.id)?;
    }
    Ok(Index::Read(project))
}

/// The error of each damaged timeline, by its folder's name.
type Unread = BTreeMap<String, StoreError>;

/// Every timeline's draft by its folder's name, and the error of each that
/// is damaged. A damaged one that is not the main timeline is left out: a
/// save leaves its file alone.
fn read_timelines(
    root: &Path,
    damage: &mut Damage,
) -> Result<(BTreeMap<String, Draft>, Unread), StoreError> {
    let dir = root.join(TIMELINES_DIR);
    let mut timelines = BTreeMap::new();
    let mut unread = Unread::new();
    if !dir.exists() {
        return Ok((timelines, unread));
    }
    stay_inside(root, &dir)?;
    for entry in fs::read_dir(&dir).map_err(|error| io_error(&dir, error))? {
        let entry = entry.map_err(|error| io_error(&dir, error))?;
        let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
            return Err(StoreError::PathEscapes {
                name: entry.path().display().to_string(),
            });
        };
        require_component(&id)?;
        let draft_path = entry.path().join(DRAFT_FILE);
        if !draft_path.exists() {
            continue;
        }
        stay_inside(root, &draft_path)?;
        let bytes = read_existing(&draft_path)?;
        match parse_draft(&bytes, &draft_path) {
            Ok(draft) => {
                timelines.insert(id, draft);
            }
            Err(error) if is_damage(&error) => {
                damage.note(&format!("{TIMELINES_DIR}/{id}/{DRAFT_FILE}"), &bytes);
                unread.insert(id, error);
            }
            Err(error) => return Err(error),
        }
    }
    Ok((timelines, unread))
}

/// `file`, a path in the folder with `/` between, or `None` when it is
/// missing or damaged.
pub(super) fn read_side<T>(
    root: &Path,
    file: &str,
    damage: &mut Damage,
    parse: impl Fn(&[u8], &Path) -> Result<T, StoreError>,
) -> Result<Option<T>, StoreError> {
    let path = root.join(file);
    let Some(bytes) = read_optional(&path)? else {
        return Ok(None);
    };
    match parse(&bytes, &path) {
        Ok(value) => Ok(Some(value)),
        Err(error) if is_damage(&error) => {
            damage.note(file, &bytes);
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests;
