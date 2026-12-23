//! The places on its author's disk a template would name, taken out of it.
//!
//! A project remembers where a cover picked from disk came from, which
//! file a freeze was taken from, which library cards are hidden, and which
//! files have a proxy, each by a path. For a linked file that is an
//! absolute path, with the author's account and folder names in it. The
//! video and sound paths themselves are pointed at the copies a template
//! carries; [`forget_author_paths`] does the rest.

use std::collections::HashSet;

use cutlass_model::{COVER_FILE, Cover, Draft};

use crate::folder::Folder;
use crate::proxies::ProjectProxies;

/// How deep compound clips are followed, as elsewhere a hostile draft is
/// not followed for ever.
const MAX_DEPTH: usize = 64;

/// Point what `folder` says about its files at the copies in `carried`
/// (the path before, the path stored now), and take out every other place
/// on a disk. No picture changes: a cover's is [`COVER_FILE`] in the
/// folder, and a freeze's is its own still.
pub(crate) fn forget_author_paths(folder: &mut Folder, carried: &[(String, String)]) {
    forget_in_draft(&mut folder.draft, carried, 0);
    for timeline in folder.timelines.values_mut() {
        forget_in_draft(timeline, carried, 0);
    }
    if let Some(store) = folder.virtual_store.as_mut() {
        for row in &mut store.paths {
            forget(&mut row.path, carried);
        }
    }
    let before = folder.proxies();
    if before.files.is_empty() {
        return;
    }
    // A choice for a file the template does not hold says nothing but the
    // file's name.
    let mut held = HashSet::new();
    media_of(&folder.draft, &mut held, 0);
    let files = before
        .files
        .iter()
        .filter_map(|(path, on)| {
            let mut path = path.clone();
            forget(&mut path, carried);
            held.contains(&path).then_some((path, *on))
        })
        .collect();
    folder.set_proxies(&ProjectProxies { files, ..before });
}

pub(crate) fn forget_in_draft(draft: &mut Draft, carried: &[(String, String)], depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    if let Some(Cover::Image { path }) = draft.cover.as_mut() {
        COVER_FILE.clone_into(path);
    }
    for video in &mut draft.materials.videos {
        if let Some(freeze) = video.freeze.as_mut() {
            forget(&mut freeze.source_material_path, carried);
            forget(&mut freeze.reverse_material_path, carried);
        }
    }
    for compound in &mut draft.materials.drafts {
        if let Some(inner) = compound.draft.as_deref_mut() {
            forget_in_draft(inner, carried, depth + 1);
        }
    }
}

/// Point `path` at its copy, or empty it when it names a place on a disk
/// that was not carried.
fn forget(path: &mut String, carried: &[(String, String)]) {
    if let Some((_, stored)) = carried.iter().find(|(from, _)| from == path) {
        path.clone_from(stored);
    } else if on_a_disk(path) {
        path.clear();
    }
}

/// Whether `path` is absolute on any system, as a project moves between
/// them: `/…`, `\\server\…` or `C:…`.
pub(crate) fn on_a_disk(path: &str) -> bool {
    path.starts_with(['/', '\\']) || path.as_bytes().get(1) == Some(&b':')
}

fn media_of(draft: &Draft, held: &mut HashSet<String>, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    let materials = &draft.materials;
    held.extend(materials.videos.iter().map(|video| video.path.clone()));
    held.extend(materials.audios.iter().map(|audio| audio.path.clone()));
    for compound in &materials.drafts {
        if let Some(inner) = compound.draft.as_deref() {
            media_of(inner, held, depth + 1);
        }
    }
}
