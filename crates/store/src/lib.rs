//! The project folder on disk.
//!
//! Open is parse, then upgrade, then a report. A folder with no project
//! file becomes one timeline. The top draft replaces the main timeline
//! only when it is newer and the platform is outside the desktop. Repair
//! names problems and does not change the loaded draft. Neither pushes
//! history. The undo stack is the session's; the store keeps the history a
//! session wrote beside its draft, and gives it back while it ends at the
//! draft opened.

#![forbid(unsafe_code)]

mod atomic;
mod author_paths;
mod backup;
mod bundle;
mod card;
mod enhance;
mod faces;
mod folder;
mod history;
mod hold;
mod json;
mod listing;
mod matte;
mod names;
mod projects;
mod proxies;
mod reframe;
mod relight;
mod removed;
mod repair;
mod sound;
mod stable;
mod templates;
mod trash;
mod unplayed;
mod upgrade;

use std::fmt;
use std::path::PathBuf;

pub use atomic::write_atomic;
pub use backup::copy_backup;
pub use bundle::{
    BUNDLE_EXTENSION, BUNDLE_FORMAT_VERSION, BundleInfo, export_template, install_bundle, is_bundle,
};
pub use cutlass_model::Draft;
pub use cutlass_model::Protocol;
pub use enhance::{EnhanceKey, enhanced_file, find_enhanced};
pub use faces::{ClipFaces, FacesKey, load_faces, save_faces};
pub use folder::{
    DamagedPart, DockItem, DraftMeta, Folder, IdMap, IdPair, MaterialBin, Opened, ProjectIndex,
    TimelineEntry, TimelineLayout, damaged_part, open,
};
pub use history::{HISTORY_FILE, NoHistory, read_history};
pub use hold::{Hold, Holder, held_address, hold, holder, name_holder};
pub use json::{JsonLimit, parse_draft, write_draft};
pub use listing::ProjectList;
pub use matte::{MatteKey, find_matte, matte_file, remove_mattes_but};
pub use projects::{
    ListedProject, clear_stopped_copies, create_project, create_project_sized, delete_project,
    duplicate_project, list_projects, list_projects_again, listed_project, rename_project,
    saved_at,
};
pub use proxies::ProjectProxies;
pub use reframe::{
    ReframeKey, SubjectPath, has_subject_path, load_subject_path, save_subject_path,
};
pub use relight::{RelightKey, find_relight, relight_file};
pub use removed::{RemoveKey, find_removed, remove_removed_but, removed_file};
pub use repair::{RepairNote, repair};
pub use sound::{SoundKey, SoundKind, find_sound, sound_file};
pub use stable::{StableKey, has_camera_path, load_camera_path, save_camera_path};
pub use templates::{
    ListedTemplate, TEMPLATE_FILE, TEMPLATE_FORMAT_VERSION, TEMPLATE_PREVIEW_DIR, TemplateInfo,
    TemplateInside, TemplateSave, TemplateSummary, delete_template, list_templates,
    listed_template, plays_only_own_files, save_as_template, save_as_template_with,
    template_inside, use_template,
};
pub use trash::{
    TrashedProject, delete_trashed, empty_trash, list_trash, restore_project, trash_project,
};
pub use upgrade::{BUILD, upgrade};

/// Why a folder could not be read or written.
#[derive(Debug)]
pub enum StoreError {
    /// The bytes are not the JSON this loader accepts.
    Json { path: PathBuf, message: String },
    /// A project file, or one string, array, or object in it, is past the
    /// bound this loader reads. Nothing is built from the file.
    TooLarge { path: PathBuf, limit: JsonLimit },
    /// The draft nests more compound clips in each other than this loader
    /// reads back, so it was not written.
    TooDeep,
    /// `new_version` is empty, so no upgrade task can be ordered.
    EmptyProtocol { draft_id: String },
    /// `new_version` is not a numeric protocol version.
    InvalidProtocol { draft_id: String, found: String },
    /// The file is newer than this build. It is not downgraded into something this build can edit.
    NewerProtocol { draft_id: String, found: String },
    /// `draft_info.json` is not in the folder.
    MissingDraft { path: PathBuf },
    /// A timeline id or a symlink would leave the project folder.
    PathEscapes { name: String },
    /// The main timeline is marked deleted. Its folder is left in place.
    MainTimelineMarkedDeleted { id: String },
    /// The main timeline folder's draft id is not the directory name.
    TimelineIdMismatch { directory: String, draft_id: String },
    /// A backup is a copy of `draft_info.json` or `project.json`, and of no other file.
    BackupRefused { path: PathBuf },
    /// The filesystem refused the read or the write.
    Io { path: PathBuf, message: String },
    /// Another process already holds `.locked` in this folder; `holder`
    /// is the process its lock file names.
    Held { path: PathBuf, holder: Holder },
    /// A project name is empty or only spaces.
    EmptyName,
    /// A project saved as a template marks no clip as a slot.
    NoSlots,
    /// A file the project plays from outside its folder is not there.
    MissingMedia { path: PathBuf },
}

impl fmt::Display for StoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json { path, message } => {
                write!(formatter, "could not read {}: {message}", path.display())
            }
            Self::TooLarge { path, limit } => {
                write!(formatter, "could not read {}: {limit}", path.display())
            }
            Self::TooDeep => formatter.write_str(
                "the project was not saved: compound clips are nested too deep in each other to open again",
            ),
            Self::EmptyProtocol { draft_id } => {
                write!(formatter, "draft {draft_id} has an empty protocol version")
            }
            Self::InvalidProtocol { draft_id, found } => {
                write!(
                    formatter,
                    "draft {draft_id} has protocol version {found}, which is not a version"
                )
            }
            Self::NewerProtocol { draft_id, found } => {
                write!(
                    formatter,
                    "draft {draft_id} has protocol {found}, which is newer than this build ({BUILD})"
                )
            }
            Self::MissingDraft { path } => {
                write!(formatter, "missing draft file {}", path.display())
            }
            Self::PathEscapes { name } => {
                write!(formatter, "path {name} leaves the project folder")
            }
            Self::MainTimelineMarkedDeleted { id } => {
                write!(formatter, "the main timeline {id} cannot be marked deleted")
            }
            Self::TimelineIdMismatch {
                directory,
                draft_id,
            } => {
                write!(
                    formatter,
                    "timeline folder {directory} holds draft {draft_id}"
                )
            }
            Self::BackupRefused { path } => {
                write!(
                    formatter,
                    "a backup copies draft_info.json or project.json, not {}",
                    path.display()
                )
            }
            Self::Io { path, message } => {
                write!(formatter, "could not access {}: {message}", path.display())
            }
            Self::Held { path, holder } => {
                write!(
                    formatter,
                    "the folder {} is already held by {holder}",
                    path.display()
                )
            }
            Self::EmptyName => formatter.write_str("a project needs a name"),
            Self::NoSlots => {
                formatter.write_str("a template needs at least one clip marked as a slot")
            }
            Self::MissingMedia { path } => {
                write!(formatter, "the file {} is missing", path.display())
            }
        }
    }
}

impl std::error::Error for StoreError {}
