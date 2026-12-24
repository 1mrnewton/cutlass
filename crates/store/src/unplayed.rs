//! What a template does not play, left out of it.
//!
//! A project folder holds more than its timeline plays: media that was
//! imported and never placed, media taken off the timeline, and media
//! whose card was deleted from the library, which only hides the card. A
//! template is made to be handed to other people, so none of that goes
//! into it: [`leave_out_unplayed`] takes the compound clips no clip
//! plays, and then the video and sound materials no clip names, out of a
//! template's drafts, with their library rows, and names their files for
//! removal. Deleting a compound clip from the timeline leaves its record,
//! with the clips inside it, in the draft; a sound taken from a video
//! names that video. So it goes on until nothing more is taken out: what
//! only something taken out named is itself named no longer. [`unnamed_resources`] lists what else a
//! shared copy leaves behind: the files in `Resources` no draft names,
//! such as the mattes and cleaned copies made from footage. Those are
//! found by a name made from the footage's size and last change, which an
//! unpacked copy does not keep, so another machine makes them anew.
//! [`shared_only`] does both to a copy about to be packed.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use cutlass_model::Draft;
use serde_json::Value;

use crate::folder::{Folder, RESOURCES_DIR, io_error, stay_inside};
use crate::{StoreError, write_draft};

/// How deep compound clips are followed, as elsewhere a hostile draft is
/// not followed for ever.
const MAX_DEPTH: usize = 64;

/// Take the compound clips, and the video and sound materials, no clip
/// names out of the drafts of the template `folder`, kept at `target`, with their library rows, and
/// return their files inside `target` that nothing kept still plays. The
/// caller removes those once the folder is saved, so a failure before
/// then leaves every file where it was.
///
/// A material is kept when its id is written anywhere else in its own
/// draft: by a clip, or by anything this build does not know that names
/// it, as long as that is not itself taken out. The id of another record,
/// and anything in the draft inside a compound clip, is no use of it.
pub(crate) fn leave_out_unplayed(
    folder: &mut Folder,
    target: &Path,
) -> Result<Vec<PathBuf>, StoreError> {
    let mut gone = Gone::default();
    let main = folder.project.main_timeline_id.clone();
    prune_draft(&mut folder.draft, &mut gone)?;
    // The main timeline is written from the outward draft, not from here.
    for (_, timeline) in folder.timelines.iter_mut().filter(|(id, _)| **id != main) {
        prune_draft(timeline, &mut gone)?;
    }
    let mut kept_paths = HashSet::new();
    let mut kept_ids = HashSet::new();
    kept_media(&folder.draft, 0, &mut kept_ids, &mut kept_paths);
    for (_, timeline) in folder.timelines.iter().filter(|(id, _)| **id != main) {
        kept_media(timeline, 0, &mut kept_ids, &mut kept_paths);
    }
    gone.paths.retain(|path| !kept_paths.contains(path));
    if let Some(store) = folder.virtual_store.as_mut() {
        // A row for what was taken out, and a hidden row for a file no
        // draft holds any more, would still name it.
        store.paths.retain(|row| {
            let path = slashed(&row.path);
            let kept = kept_ids.contains(&row.id) || kept_paths.contains(&path);
            let taken = gone.ids.contains(&row.id) || gone.paths.contains(&path);
            kept || !(taken || row.is_hidden)
        });
        store
            .links
            .retain(|link| !gone.ids.contains(&link.child_id) || kept_ids.contains(&link.child_id));
    }
    let root = target
        .canonicalize()
        .map_err(|error| io_error(target, error))?;
    let mut files = Vec::new();
    for path in &gone.paths {
        if path.is_empty() || Path::new(path).is_absolute() {
            continue;
        }
        let file = root.join(path);
        if file.is_file() && stay_inside(&root, &file).is_ok() {
            files.push(file);
        }
    }
    files.sort();
    Ok(files)
}

/// The ids and file paths of the materials taken out.
#[derive(Default)]
struct Gone {
    ids: HashSet<String>,
    paths: HashSet<String>,
    /// How many materials were taken out.
    taken: usize,
}

/// Take the unnamed compound clips and the unnamed video and sound
/// materials out of `draft` and of the compound clips inside it, until
/// none is left: each pass ends at least one material, so it ends.
fn prune_draft(draft: &mut Draft, gone: &mut Gone) -> Result<(), StoreError> {
    loop {
        let mut whole: Value =
            serde_json::from_slice(&write_draft(draft)?).map_err(|error| StoreError::Json {
                path: PathBuf::from("draft_info.json"),
                message: error.to_string(),
            })?;
        let names = names_of(&mut whole, 0);
        let before = gone.taken;
        prune_named(draft, &names, gone, 0);
        if gone.taken == before {
            return Ok(());
        }
    }
}

/// What one draft names, and what each compound clip in it names inside.
///
/// A clip plays a material of its own draft, so use is counted draft by
/// draft: making a compound clip copies the materials of its clips into
/// the draft inside and leaves the project's own records, with the same
/// ids, where they were. Counted over the whole file those two records
/// would name each other for ever, with no clip left on either.
struct Names {
    /// How often each string is written in this draft, outside the
    /// drafts inside it and outside the id each video, sound and compound
    /// record is known by.
    named: HashMap<String, usize>,
    /// The same for the draft inside each compound record, in order.
    inside: Vec<Option<Names>>,
}

/// The pools of a draft's materials that are pruned.
const POOLS: [&str; 3] = ["videos", "audios", "drafts"];

/// Count what the draft written as `scope` names, taking it apart.
fn names_of(scope: &mut Value, depth: usize) -> Names {
    let mut inside = Vec::new();
    for pool in POOLS {
        let records = scope
            .get_mut("materials")
            .and_then(|materials| materials.get_mut(pool))
            .and_then(Value::as_array_mut);
        for record in records.into_iter().flatten() {
            let child = unown(record, pool == "drafts");
            if pool == "drafts" {
                inside.push(match child {
                    Some(mut child) if depth < MAX_DEPTH => Some(names_of(&mut child, depth + 1)),
                    _ => None,
                });
            }
        }
    }
    let mut named = HashMap::new();
    count_strings(scope, &mut named);
    Names { named, inside }
}

/// Take from a material `record` the id it is known by, which is no use
/// of it, and, of a compound, the draft inside, which is returned.
fn unown(record: &mut Value, compound: bool) -> Option<Value> {
    let record = record.as_object_mut()?;
    record.remove("id");
    if compound {
        record.remove("draft")
    } else {
        None
    }
}

fn prune_named(draft: &mut Draft, names: &Names, gone: &mut Gone, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    let named = &names.named;
    let materials = &mut draft.materials;
    // First the compound clips no clip plays: the clips inside one name
    // media as much as any, and play nothing.
    let mut place = 0;
    let mut inside = Vec::new();
    materials.drafts.retain(|compound| {
        let keep = is_named(compound.id.as_str(), compound, named, true);
        if keep {
            inside.push(names.inside.get(place).and_then(Option::as_ref));
        } else {
            gone.taken += 1;
            gone.ids.insert(compound.id.as_str().to_owned());
            if let Some(inner) = compound.draft.as_deref() {
                kept_media(inner, depth + 1, &mut gone.ids, &mut gone.paths);
            }
        }
        place += 1;
        keep
    });
    materials.videos.retain(|video| {
        let keep = is_named(video.id.as_str(), video, named, false);
        if !keep {
            gone.taken += 1;
            gone.ids.insert(video.id.as_str().to_owned());
            gone.paths.insert(slashed(&video.path));
            if !video.reverse_path.is_empty() {
                gone.paths.insert(slashed(&video.reverse_path));
            }
        }
        keep
    });
    materials.audios.retain(|audio| {
        let keep = is_named(audio.id.as_str(), audio, named, false);
        if !keep {
            gone.taken += 1;
            gone.ids.insert(audio.id.as_str().to_owned());
            gone.paths.insert(slashed(&audio.path));
        }
        keep
    });
    for (compound, names) in materials.drafts.iter_mut().zip(inside) {
        // A draft inside that was not counted is left as it is.
        if let (Some(inner), Some(names)) = (compound.draft.as_deref_mut(), names) {
            prune_named(inner, names, gone, depth + 1);
        }
    }
}

/// Whether `id` is written in its draft outside `material`, its own
/// record, and outside the id of another record of the same name. A
/// material that cannot be read as JSON is kept.
fn is_named<T: serde::Serialize>(
    id: &str,
    material: &T,
    named: &HashMap<String, usize>,
    compound: bool,
) -> bool {
    if id.is_empty() {
        return true;
    }
    let Ok(mut own) = serde_json::to_value(material) else {
        return true;
    };
    unown(&mut own, compound);
    let mut inside = HashMap::new();
    count_strings(&own, &mut inside);
    let all = named.get(id).copied().unwrap_or(0);
    let own = inside.get(id).copied().unwrap_or(0);
    all > own
}

/// Count every string and every key in `value`.
fn count_strings(value: &Value, counts: &mut HashMap<String, usize>) {
    match value {
        Value::String(text) => *counts.entry(text.clone()).or_insert(0) += 1,
        Value::Array(items) => {
            for item in items {
                count_strings(item, counts);
            }
        }
        Value::Object(map) => {
            for (key, item) in map {
                *counts.entry(key.clone()).or_insert(0) += 1;
                count_strings(item, counts);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// The ids and paths of the video and sound materials `draft` holds, at
/// any depth of compound clips.
fn kept_media(draft: &Draft, depth: usize, ids: &mut HashSet<String>, paths: &mut HashSet<String>) {
    if depth > MAX_DEPTH {
        return;
    }
    for video in &draft.materials.videos {
        ids.insert(video.id.as_str().to_owned());
        paths.insert(slashed(&video.path));
        // The file a kept clip plays backward is played too.
        if !video.reverse_path.is_empty() {
            paths.insert(slashed(&video.reverse_path));
        }
    }
    for audio in &draft.materials.audios {
        ids.insert(audio.id.as_str().to_owned());
        paths.insert(slashed(&audio.path));
    }
    // So is a background picture.
    for canvas in &draft.materials.canvases {
        for picture in [&canvas.image, &canvas.album_image] {
            if !picture.is_empty() {
                paths.insert(slashed(picture));
            }
        }
    }
    for compound in &draft.materials.drafts {
        if let Some(inner) = compound.draft.as_deref() {
            kept_media(inner, depth + 1, ids, paths);
        }
    }
}

/// `path` with `/` between its parts, as a draft made on Windows may not
/// have it.
fn slashed(path: &str) -> String {
    path.replace('\\', "/")
}

/// The files under `Resources` of the template at `target` that none of
/// its JSON files names by its path from the template's folder.
pub(crate) fn unnamed_resources(target: &Path) -> Result<Vec<PathBuf>, StoreError> {
    let root = target
        .canonicalize()
        .map_err(|error| io_error(target, error))?;
    let resources = root.join(RESOURCES_DIR);
    if !resources.is_dir() {
        return Ok(Vec::new());
    }
    stay_inside(&root, &resources)?;
    let mut named = Vec::new();
    named_paths(&root, &root, &mut named, 0)?;
    let mut files = Vec::new();
    resource_files(&resources, &mut files, 0)?;
    files.retain(|file| {
        let Ok(inside) = file.strip_prefix(&root) else {
            return false;
        };
        let inside = inside
            .components()
            .map(|part| part.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        !named.iter().any(|text| text.contains(&inside))
    });
    files.sort();
    Ok(files)
}

/// Every string naming something in `Resources`, from the JSON files
/// under `folder` outside `Resources`.
fn named_paths(
    root: &Path,
    folder: &Path,
    named: &mut Vec<String>,
    depth: usize,
) -> Result<(), StoreError> {
    if depth > MAX_DEPTH {
        return Ok(());
    }
    for entry in fs::read_dir(folder).map_err(|error| io_error(folder, error))? {
        let entry = entry.map_err(|error| io_error(folder, error))?;
        let path = entry.path();
        let kind = entry.file_type().map_err(|error| io_error(&path, error))?;
        if kind.is_dir() {
            if folder == root && entry.file_name() == RESOURCES_DIR {
                continue;
            }
            named_paths(root, &path, named, depth + 1)?;
        } else if kind.is_file()
            && path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
        {
            let bytes = fs::read(&path).map_err(|error| io_error(&path, error))?;
            // A file that is not JSON names nothing.
            if let Ok(value) = serde_json::from_slice::<Value>(&bytes) {
                let mut counts = HashMap::new();
                count_strings(&value, &mut counts);
                named.extend(
                    counts
                        .into_keys()
                        .map(|text| slashed(&text))
                        .filter(|text| text.contains(RESOURCES_DIR)),
                );
            }
        }
    }
    Ok(())
}

/// Every regular file under `folder`.
fn resource_files(folder: &Path, files: &mut Vec<PathBuf>, depth: usize) -> Result<(), StoreError> {
    if depth > MAX_DEPTH {
        return Ok(());
    }
    for entry in fs::read_dir(folder).map_err(|error| io_error(folder, error))? {
        let entry = entry.map_err(|error| io_error(folder, error))?;
        let path = entry.path();
        let kind = entry.file_type().map_err(|error| io_error(&path, error))?;
        if kind.is_dir() {
            resource_files(&path, files, depth + 1)?;
        } else if kind.is_file() {
            files.push(path);
        }
    }
    Ok(())
}

/// Leave in the template copy at `target` only what is shared: its drafts
/// without the media they do not play or a place on the author's disk, and
/// of `Resources` only the files they name.
pub(crate) fn shared_only(target: &Path) -> Result<(), StoreError> {
    let mut folder = Folder::read_to_share(target)?;
    let unplayed = leave_out_unplayed(&mut folder, target)?;
    // A template saved before these were left out still names them.
    crate::author_paths::forget_author_paths(&mut folder, &[]);
    folder.save(target)?;
    for file in unplayed {
        fs::remove_file(&file).map_err(|error| io_error(&file, error))?;
    }
    for file in unnamed_resources(target)? {
        fs::remove_file(&file).map_err(|error| io_error(&file, error))?;
    }
    Ok(())
}
