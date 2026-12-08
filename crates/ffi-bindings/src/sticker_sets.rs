//! Downloadable sticker sets, as the desktop's Stickers shelf offers them:
//! what the signed index offers, Download / Update / Remove, and reading
//! the downloaded sets into the sticker shelf (`start` reads them at
//! launch). Fetching and checking stay in Rust; the phones draw the list
//! and call these off the main thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cutlass_ffi::{Home, Http};

use crate::stable::JobProgress;
use crate::{EditorError, open_home};

/// A sticker set the shelf offers or holds.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct StickerSetCard {
    pub id: String,
    pub name: String,
    /// Empty for a set in the folder the index no longer names.
    pub author: String,
    pub license: String,
    /// How many stickers it holds; 0 when the index does not name it.
    pub stickers: u32,
    /// Its download, in bytes; 0 when the index does not name it.
    pub bytes: u64,
    /// It is on this phone.
    pub installed: bool,
    /// A newer version than the one on this phone is offered.
    pub update: bool,
}

/// Every sticker set the last list that came offers, then any on this
/// phone it no longer names. Reads only the Cutlass folder at `root`.
#[uniffi::export]
#[must_use]
pub fn sticker_set_cards(root: String) -> Vec<StickerSetCard> {
    let Ok(home) = Home::at(root) else {
        return Vec::new();
    };
    cutlass_ffi::offered_sticker_sets(&cutlass_ffi::content_library(&home))
        .into_iter()
        .map(|set| StickerSetCard {
            id: set.id,
            name: set.name,
            author: set.author,
            license: set.license,
            stickers: set.stickers,
            bytes: set.bytes,
            installed: set.installed.is_some(),
            update: set.update,
        })
        .collect()
}

/// Fetch a fresh list of sticker sets from `assets.cutlass.sh`, check its
/// signature and keep it in the Cutlass folder at `root`. Network: call it
/// off the main thread. When it fails (offline) the kept list stays, and
/// [`sticker_set_cards`] still answers from it.
#[uniffi::export]
pub fn refresh_sticker_set_list(root: String) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    cutlass_ffi::refresh_sticker_index(&cutlass_ffi::content_library(&home), &Http::new())?;
    Ok(())
}

/// Download sticker set `id` (or its update) into the Cutlass folder at
/// `root`, every file checked, and put its stickers on the shelf. Slow:
/// call it off the main thread. `progress` hears 0 to 1 and stops it by
/// answering false. True when it landed, false when it was stopped
/// (nothing of it is left then).
#[uniffi::export]
pub fn download_sticker_set(
    root: String,
    id: String,
    progress: Arc<dyn JobProgress>,
) -> Result<bool, EditorError> {
    let home = open_home(&root)?;
    let stop = AtomicBool::new(false);
    let landed = cutlass_ffi::download_sticker_set(
        &cutlass_ffi::content_library(&home),
        &Http::new(),
        &id,
        &|| stop.load(Ordering::Relaxed),
        &|done| {
            if !progress.fraction(done) {
                stop.store(true, Ordering::Relaxed);
            }
        },
    )?;
    Ok(landed)
}

/// Take sticker set `id` off this phone and off the shelf. Projects keep
/// the stickers they placed.
#[uniffi::export]
pub fn remove_sticker_set(root: String, id: String) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    cutlass_ffi::remove_sticker_set(&cutlass_ffi::content_library(&home), &id)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_cutlass_folder_offers_nothing_and_refuses_a_download() {
        let root = std::env::temp_dir().join(format!(
            "cutlass-bindings-sticker-sets-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let root_text = root.display().to_string();
        assert!(sticker_set_cards(root_text.clone()).is_empty());
        struct Never;
        impl JobProgress for Never {
            fn fraction(&self, _done: f32) -> bool {
                true
            }
        }
        // No list has come: refused before the network.
        assert!(
            download_sticker_set(root_text.clone(), "cutlass".to_owned(), Arc::new(Never)).is_err()
        );
        assert!(remove_sticker_set(root_text.clone(), "../Projects".to_owned()).is_err());
        assert!(sticker_set_cards("relative".to_owned()).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
