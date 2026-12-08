//! Downloadable sticker sets on the phone, as on the desktop: what the
//! signed index at `assets.cutlass.sh` offers, the sets downloaded into
//! the Cutlass folder's `Content/Sticker sets/`, and downloading, updating
//! and removing one. Fetching and checking stay in `cutlass-content`; this
//! reads the sets into the sticker catalog again whenever they change, so
//! their stickers are on the shelf and place as the drawn ones do.

use cutlass_content::{ContentError, Library, OfferedSet};
use cutlass_download::Transport;
use cutlass_storage::Home;

use crate::error::FfiError;

/// The content kept in the Cutlass folder at `home`, from `assets.cutlass.sh`.
#[must_use]
pub fn content_library(home: &Home) -> Library {
    Library::new(home.content())
}

/// Read the sticker sets in `library`'s folder into the sticker catalog,
/// in place of what was read before. What did not read is left out and
/// said in the answer, one line each, and logged.
pub fn load_sticker_sets(library: &Library) -> Vec<String> {
    let problems = cutlass_stickers::load_sets(&library.sticker_sets());
    for problem in &problems {
        cutlass_logger::warn!("sticker set left out: {problem}");
    }
    problems
}

/// Every sticker set the last index that checked offers, then any in the
/// folder it does not name. Reads only the folder: no network.
#[must_use]
pub fn offered_sticker_sets(library: &Library) -> Vec<OfferedSet> {
    cutlass_content::offered_sets(library.cached().as_ref(), &library.installed())
}

/// Fetch a fresh index over `transport`, check it and keep it. On any
/// failure the kept one stays, so [`offered_sticker_sets`] still lists it.
///
/// # Errors
///
/// [`FfiError::Refused`] with why it did not come (offline, refused).
pub fn refresh_sticker_index(library: &Library, transport: &dyn Transport) -> Result<(), FfiError> {
    library
        .refresh(transport)
        .map(|_| ())
        .map_err(|error| refused(&error))
}

/// Download sticker set `id`, as the last index that checked offers it,
/// over `transport` and put it in the folder in place of an older one,
/// then read the sets into the catalog again. `cancelled` is asked between
/// files; `fraction` hears 0 to 1. True when it landed, false when it was
/// stopped (nothing is left of it then).
///
/// # Errors
///
/// [`FfiError::Refused`] when no index has come yet, it does not offer
/// `id`, or the download failed or did not check.
pub fn download_sticker_set(
    library: &Library,
    transport: &dyn Transport,
    id: &str,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<bool, FfiError> {
    let Some(index) = library.cached() else {
        return Err(FfiError::Refused {
            reason: "the list of sticker sets has not come yet".to_owned(),
        });
    };
    let Some(set) = index.sticker_set(id) else {
        return Err(FfiError::Refused {
            reason: format!("no sticker set {id} is offered"),
        });
    };
    match library.install_sticker_set(transport, set, cancelled, fraction) {
        Ok(_) => {
            load_sticker_sets(library);
            Ok(true)
        }
        Err(ContentError::Stopped) => Ok(false),
        Err(error) => Err(FfiError::Refused {
            reason: format!("{} did not download: {error}", set.name),
        }),
    }
}

/// Take sticker set `id` out of the folder and off the shelf. Projects
/// keep the stickers they placed.
///
/// # Errors
///
/// [`FfiError::Refused`] for an id that is not a plain name, or a folder
/// that could not be removed.
pub fn remove_sticker_set(library: &Library, id: &str) -> Result<(), FfiError> {
    library
        .remove_sticker_set(id)
        .map_err(|error| refused(&error))?;
    load_sticker_sets(library);
    Ok(())
}

fn refused(error: &ContentError) -> FfiError {
    FfiError::Refused {
        reason: error.to_string(),
    }
}

#[cfg(test)]
mod tests;
