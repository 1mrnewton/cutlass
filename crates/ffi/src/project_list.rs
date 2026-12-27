//! The launch list for a phone, kept between calls.

use std::path::Path;
use std::sync::{LazyLock, Mutex, PoisonError};

use cutlass_store::{ListedProject, ProjectList};

/// The projects under `root`, newest first, as [`cutlass_store::list_projects`]
/// lists them. A phone asks again each time an editor closes, for its home
/// screen and its page of projects, so only a project whose files changed
/// is read. A call waits for one already reading, and then has its answer.
#[must_use]
pub fn list_projects(root: &Path) -> Vec<ListedProject> {
    static KEPT: LazyLock<Mutex<ProjectList>> = LazyLock::new(Mutex::default);
    KEPT.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .read(root)
}
