//! The project folder.
//!
//! The loaded cut is `Timelines/<main id>/draft_info.json`. The top
//! `draft_info.json` is a byte copy of that file, written on save. A folder
//! with no `project.json` is one timeline: open copies the top file into
//! `Timelines/<id>/` and writes `project.json`. The top file replaces that
//! copy only when it is newer and `last_modified_platform.os` is outside
//! `windows`, `mac`, and `macOS`. Any other difference is reported and the
//! timeline folder is what loads. A path that resolves outside the folder
//! is refused. A damaged file is read from its copy, by [`damaged`].

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

use cutlass_model::{Draft, LinkageSettings};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::StoreError;
use crate::backup::backup_path;
use crate::json::{
    JsonLimit, MAX_FILE_BYTES, parse_draft, parse_struct, parse_value, write_draft, write_value,
};
use crate::repair::{RepairNote, repair};
use crate::upgrade::upgrade;

pub(crate) const DRAFT_FILE: &str = "draft_info.json";
const PROJECT_FILE: &str = "project.json";
const LAYOUT_FILE: &str = "timeline_layout.json";
const META_FILE: &str = "draft_meta_info.json";
pub(crate) const TIMELINES_DIR: &str = "Timelines";
pub(crate) const ATTACHMENT_DIR: &str = "common_attachment";
const ID_MAP_FILE: &str = "attachment_id_mapping.json";
pub(crate) const RESOURCES_DIR: &str = "Resources";
pub(crate) const BIZ_CONFIG_FILE: &str = "draft_biz_config.json";
/// Set for a timeline made from a template once its timeline was opened.
const ON_TIMELINE: &str = "template_on_timeline";
const VIRTUAL_STORE_FILE: &str = "draft_virtual_store.json";
const DESKTOP_OS: &[&str] = &["windows", "mac", "macOS"];

pub(crate) mod damaged;

use damaged::{Damage, read_side};
pub use damaged::{DamagedPart, damaged_part};

fn default_next_index() -> i64 {
    1000
}

/// A folder that has been opened: the files, the upgraded cut, and the report.
#[derive(Clone, Debug, PartialEq)]
pub struct Opened {
    pub folder: Folder,
    pub report: Vec<RepairNote>,
}

/// Parse the folder, upgrade every loaded draft, then report on the main timeline.
pub fn open(path: &Path) -> Result<Opened, StoreError> {
    let (mut folder, damage) = Folder::read_past_damage(path)?;
    let root = canonicalize_root(path)?;
    let mut report = Vec::new();
    damaged::keep(&root, &damage)?;
    if root.join(PROJECT_FILE).is_file() {
        // With a copy standing in there are no two versions to compare.
        if name_main_timeline(&mut folder) && !damage.copies_stand_in {
            reconcile_main_copy(&root, &mut folder, &mut report)?;
        }
    } else {
        // A damaged top file is not copied: what stood in for it is.
        let bytes = if damage.copies_stand_in {
            write_draft(&folder.draft)?
        } else {
            read_required(&root.join(DRAFT_FILE))?
        };
        folder.draft = upgrade(&folder.draft)?;
        promote_single_timeline(&root, &mut folder, &bytes)?;
    }
    report.extend(
        damage
            .files
            .into_iter()
            .map(|file| RepairNote::DamagedFile { file }),
    );
    report.extend(skip_id_mismatches(&mut folder)?);
    load_main_timeline(&mut folder)?;
    upgrade_loaded(&mut folder)?;
    report.extend(repair(&folder.draft));
    Ok(Opened { folder, report })
}

/// The project folder in memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Folder {
    /// The outward cut, `draft_info.json`.
    pub draft: Draft,
    pub project: ProjectIndex,
    pub layout: TimelineLayout,
    pub meta: DraftMeta,
    pub id_map: IdMap,
    /// Unknown keys beside `id_mapping` in the id-map file.
    pub id_map_rest: Map<String, Value>,
    /// Other JSON files in `common_attachment`, by file name.
    pub sidecars: BTreeMap<String, Value>,
    /// `draft_biz_config.json`, when the folder has one. Linkage is not applied.
    pub biz_config: Option<Value>,
    /// `draft_virtual_store.json`: the library's folders. `None` when the
    /// file is absent and nothing has made one, so none is written.
    pub virtual_store: Option<cutlass_model::VirtualStore>,
    /// One draft per timeline folder. The main id is also [`Self::draft`].
    pub timelines: BTreeMap<String, Draft>,
    /// The damaged files this folder was read past, kept by its next save.
    unkept: damaged::Unkept,
}

/// `project.json`: the main timeline id and the timeline list.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct ProjectIndex {
    #[serde(default)]
    pub main_timeline_id: String,
    #[serde(default)]
    pub timelines: Vec<TimelineEntry>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// One timeline entry. A non-main row marked deleted loses its folder on save.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct TimelineEntry {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub is_marked_delete: bool,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// `timeline_layout.json`: which timelines are docked.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct TimelineLayout {
    #[serde(default, rename = "layoutOrientation")]
    pub layout_orientation: i64,
    #[serde(default, rename = "dockItems")]
    pub dock_items: Vec<DockItem>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// One dock in the layout file.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct DockItem {
    #[serde(default, rename = "dockIndex")]
    pub dock_index: i64,
    #[serde(default)]
    pub ratio: String,
    #[serde(default, rename = "timelineIds")]
    pub timeline_ids: Vec<String>,
    #[serde(default, rename = "timelineNames")]
    pub timeline_names: Vec<String>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// `draft_meta_info.json`: metadata and the imported-material bins.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct DraftMeta {
    #[serde(default)]
    pub draft_id: String,
    #[serde(default)]
    pub draft_materials: Vec<MaterialBin>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// One imported-material bin. Item fields stay as JSON.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct MaterialBin {
    #[serde(default, rename = "type")]
    pub kind: i64,
    #[serde(default)]
    pub value: Vec<Value>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// The id map. A new map starts at `next_index` 1000. A stored index is kept.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IdMap {
    #[serde(default)]
    pub mapping: Vec<IdPair>,
    #[serde(default = "default_next_index")]
    pub next_index: i64,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Default for IdMap {
    fn default() -> Self {
        Self {
            mapping: Vec::new(),
            next_index: default_next_index(),
            rest: Map::new(),
        }
    }
}

/// One short id paired with the draft's own id.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct IdPair {
    #[serde(default)]
    pub short_id: String,
    #[serde(default)]
    pub uuid: String,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct IdMapFile {
    id_mapping: IdMap,
    #[serde(flatten, default)]
    rest: Map<String, Value>,
}

impl Folder {
    /// A new project. The outward cut and its timeline folder start as the same draft.
    #[must_use]
    pub fn new(draft: Draft) -> Self {
        let id = draft.id.to_string();
        let mut timelines = BTreeMap::new();
        if component_ok(&id) {
            timelines.insert(id.clone(), draft.clone());
        }
        Self {
            project: ProjectIndex {
                main_timeline_id: id.clone(),
                timelines: vec![TimelineEntry {
                    id: id.clone(),
                    name: draft.name.clone(),
                    is_marked_delete: false,
                    rest: Map::new(),
                }],
                rest: Map::new(),
            },
            layout: TimelineLayout {
                layout_orientation: 0,
                dock_items: vec![DockItem {
                    dock_index: 0,
                    ratio: draft.canvas_config.ratio.clone(),
                    timeline_ids: vec![id.clone()],
                    timeline_names: vec![draft.name.clone()],
                    rest: Map::new(),
                }],
                rest: Map::new(),
            },
            meta: DraftMeta {
                draft_id: id,
                draft_materials: Vec::new(),
                rest: Map::new(),
            },
            id_map: IdMap::default(),
            id_map_rest: Map::new(),
            sidecars: BTreeMap::new(),
            biz_config: None,
            virtual_store: None,
            timelines,
            draft,
            unkept: damaged::Unkept::default(),
        }
    }

    /// Read the folder. Missing sidecars stay empty. `draft_info.json` is
    /// required. A damaged file is read from its copy, or left empty when
    /// it has none, and nothing is written. A save of what was read keeps
    /// what was left of each damaged file before it writes over it.
    pub fn read(path: &Path) -> Result<Self, StoreError> {
        Self::read_past_damage(path).map(|(folder, _)| folder)
    }

    /// [`Self::read`] with the cut [`open`] would load as [`Self::draft`],
    /// and whether that is not the top file's: a crash inside a save can
    /// leave the main timeline's file newer than the top one.
    pub(crate) fn read_loaded(path: &Path) -> Result<(Self, bool), StoreError> {
        let root = canonicalize_root(path)?;
        let (mut folder, damage) = Self::read_past_damage(path)?;
        let main_id = &folder.project.main_timeline_id;
        let Some(timeline) = folder.timelines.get(main_id) else {
            return Ok((folder, false));
        };
        if damage.copies_stand_in
            || timeline.id.as_str() != main_id
            || *timeline == folder.draft
            || top_is_newer(&root, main_id, &folder.draft)?
        {
            return Ok((folder, false));
        }
        folder.draft = timeline.clone();
        Ok((folder, true))
    }

    /// [`Self::read`], with the files that were damaged.
    pub(crate) fn read_past_damage(path: &Path) -> Result<(Self, Damage), StoreError> {
        let root = canonicalize_root(path)?;
        let mut damage = Damage::default();
        let cuts = damaged::read_cuts(&root, &mut damage)?;
        let layout = read_side(&root, LAYOUT_FILE, &mut damage, parse_struct)?;
        let meta = read_side(&root, META_FILE, &mut damage, parse_struct)?;
        let id_file = format!("{ATTACHMENT_DIR}/{ID_MAP_FILE}");
        let (id_map, id_map_rest) =
            read_side(&root, &id_file, &mut damage, parse_struct::<IdMapFile>)?
                .map(|file| (file.id_mapping, file.rest))
                .unwrap_or_default();
        let sidecars = read_sidecars(&root, &mut damage)?;
        let biz_config = read_side(&root, BIZ_CONFIG_FILE, &mut damage, parse_value)?;
        let virtual_store = read_side(&root, VIRTUAL_STORE_FILE, &mut damage, parse_struct)?;
        // Started again and not left absent, so the next save writes them.
        let biz_config = biz_config.or_else(|| {
            damage
                .holds(BIZ_CONFIG_FILE)
                .then(|| Value::Object(Map::new()))
        });
        let virtual_store = virtual_store.or_else(|| {
            damage
                .holds(VIRTUAL_STORE_FILE)
                .then(cutlass_model::VirtualStore::default)
        });
        let folder = Self {
            draft: cuts.draft,
            project: cuts.project,
            layout: layout.unwrap_or_default(),
            meta: meta.unwrap_or_default(),
            id_map,
            id_map_rest,
            sidecars,
            biz_config,
            virtual_store,
            timelines: cuts.timelines,
            unkept: damage.unkept.clone(),
        };
        Ok((folder, damage))
    }

    /// Let the next save keep nothing of the damaged files this was read
    /// past, for a copy whose original still holds them.
    pub(crate) fn forget_damage(&mut self) {
        self.unkept = damaged::Unkept::default();
    }

    /// Read the copy at `target` that is about to be handed to other
    /// people, and take its damaged files out of it: what a damaged file
    /// still says cannot be checked before it is shared.
    pub(crate) fn read_to_share(target: &Path) -> Result<Self, StoreError> {
        let (folder, damage) = Self::read_past_damage(target)?;
        for file in &damage.files {
            let file = target.join(file);
            fs::remove_file(&file).map_err(|error| io_error(&file, error))?;
        }
        Ok(folder)
    }

    /// Record the linkage switch for this draft. Other keys in the file stay.
    pub fn set_linkage_enabled(&mut self, enabled: bool) {
        if let Some(timeline) = self.timeline_settings() {
            timeline.insert("linkage_enabled".to_owned(), Value::Bool(enabled));
        }
    }

    /// Record the linkage switch and the follow and cut kinds for this
    /// draft. Other keys in the file stay.
    pub fn set_linkage(&mut self, settings: LinkageSettings) {
        if let Some(timeline) = self.timeline_settings() {
            timeline.insert("linkage_enabled".to_owned(), Value::Bool(settings.enabled));
            timeline.insert("follow".to_owned(), settings.follow.to_biz());
            timeline.insert("cut".to_owned(), settings.cut.to_biz());
        }
    }

    /// Whether the project opens as the template it was made from: it is one
    /// template clip and nothing else, and [`Self::set_on_timeline`] was
    /// not called for it.
    #[must_use]
    pub fn opens_as_template(&self) -> bool {
        opens_as_template(&self.draft, self.biz_config.as_ref())
    }

    /// Record that the person went on from the template to the timeline, so
    /// the project opens there from now on. Other keys in the file stay.
    pub fn set_on_timeline(&mut self) {
        if let Some(timeline) = self.timeline_settings() {
            timeline.insert(ON_TIMELINE.to_owned(), Value::Bool(true));
        }
    }

    /// This draft's object under `timeline_settings`, made when missing.
    /// `None` when the file holds something other than objects there.
    fn timeline_settings(&mut self) -> Option<&mut Map<String, Value>> {
        let timeline_id = self.draft.id.as_str().to_owned();
        self.biz_config
            .get_or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()?
            .entry("timeline_settings")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()?
            .entry(timeline_id)
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
    }

    /// Write the folder. The top draft file is a byte copy of the main
    /// timeline. An undo history saved beside the main timeline stays as
    /// it is: it is read back only while it ends at the draft on disk.
    pub fn save(&self, path: &Path) -> Result<(), StoreError> {
        self.save_with_history(path, None)
    }

    /// Write the folder as [`Self::save`] does, then `history`, the main
    /// timeline's undo history as the session wrote it, ending at
    /// [`Self::draft`]. The history goes last, so a crash before it is
    /// written leaves the old one, which no longer matches the draft.
    pub fn save_with_history(
        &self,
        path: &Path,
        history: Option<&Value>,
    ) -> Result<(), StoreError> {
        validate(self)?;
        fs::create_dir_all(path).map_err(|error| io_error(path, error))?;
        let root = canonicalize_root(path)?;
        // Before anything is written over what a damaged file still held.
        self.unkept.keep(&root)?;
        let main_id = &self.project.main_timeline_id;
        let bytes = write_draft(&self.draft)?;
        let main_path = root.join(TIMELINES_DIR).join(main_id).join(DRAFT_FILE);
        write_bytes(&root, &main_path, &bytes)?;
        let top = root.join(DRAFT_FILE);
        write_bytes(&root, &top, &bytes)?;
        write_backup(&root, &top, &bytes)?;
        let project_path = root.join(PROJECT_FILE);
        let project = struct_bytes(&project_path, &self.project)?;
        write_changed(&root, &project_path, &project)?;
        write_backup(&root, &project_path, &project)?;
        write_struct(&root, &root.join(LAYOUT_FILE), &self.layout)?;
        write_struct(&root, &root.join(META_FILE), &self.meta)?;
        write_id_map(&root, self)?;
        write_sidecars(&root, self)?;
        if let Some(store) = &self.virtual_store {
            write_struct(&root, &root.join(VIRTUAL_STORE_FILE), store)?;
        }
        if let Some(biz_config) = &self.biz_config {
            let path = root.join(BIZ_CONFIG_FILE);
            write_changed(&root, &path, &write_value(biz_config, &path)?)?;
        }
        for (id, timeline) in &self.timelines {
            if id == main_id || marked_deleted(self, id) {
                continue;
            }
            let draft_path = root.join(TIMELINES_DIR).join(id).join(DRAFT_FILE);
            write_changed(&root, &draft_path, &write_draft(timeline)?)?;
        }
        let resources = root.join(RESOURCES_DIR);
        stay_inside(&root, &resources)?;
        fs::create_dir_all(&resources).map_err(|error| io_error(&resources, error))?;
        // Deleted timelines go only once everything else is safely written.
        for entry in &self.project.timelines {
            if entry.is_marked_delete {
                remove_timeline(&root, &entry.id)?;
            }
        }
        if let Some(history) = history {
            crate::history::write_history(&root, main_id, &self.draft, &bytes, history)?;
        }
        Ok(())
    }
}

fn validate(folder: &Folder) -> Result<(), StoreError> {
    require_component(&folder.project.main_timeline_id)?;
    if folder
        .project
        .timelines
        .iter()
        .any(|entry| entry.is_marked_delete && entry.id == folder.project.main_timeline_id)
    {
        return Err(StoreError::MainTimelineMarkedDeleted {
            id: folder.project.main_timeline_id.clone(),
        });
    }
    for entry in &folder.project.timelines {
        require_component(&entry.id)?;
    }
    for id in folder.timelines.keys() {
        require_component(id)?;
    }
    for name in folder.sidecars.keys() {
        if !component_ok(name) || !name.ends_with(".json") || name == ID_MAP_FILE {
            return Err(StoreError::PathEscapes { name: name.clone() });
        }
    }
    Ok(())
}

fn read_sidecars(root: &Path, damage: &mut Damage) -> Result<BTreeMap<String, Value>, StoreError> {
    let dir = root.join(ATTACHMENT_DIR);
    if !dir.exists() {
        return Ok(BTreeMap::new());
    }
    stay_inside(root, &dir)?;
    let mut sidecars = BTreeMap::new();
    for entry in fs::read_dir(&dir).map_err(|error| io_error(&dir, error))? {
        let entry = entry.map_err(|error| io_error(&dir, error))?;
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            return Err(StoreError::PathEscapes {
                name: entry.path().display().to_string(),
            });
        };
        if name == ID_MAP_FILE || !name.ends_with(".json") || !component_ok(&name) {
            if name == ID_MAP_FILE {
                continue;
            }
            if !component_ok(&name) {
                return Err(StoreError::PathEscapes { name });
            }
            continue;
        }
        let path = entry.path();
        stay_inside(root, &path)?;
        let file = format!("{ATTACHMENT_DIR}/{name}");
        if let Some(value) = read_side(root, &file, damage, parse_value)? {
            sidecars.insert(name, value);
        }
    }
    Ok(sidecars)
}

fn promote_single_timeline(
    root: &Path,
    folder: &mut Folder,
    bytes: &[u8],
) -> Result<(), StoreError> {
    let id = folder.draft.id.to_string();
    require_component(&id)?;
    let timeline_path = root.join(TIMELINES_DIR).join(&id).join(DRAFT_FILE);
    write_bytes(root, &timeline_path, bytes)?;
    folder.project = ProjectIndex {
        main_timeline_id: id.clone(),
        timelines: vec![TimelineEntry {
            id: id.clone(),
            name: folder.draft.name.clone(),
            is_marked_delete: false,
            rest: Map::new(),
        }],
        rest: Map::new(),
    };
    write_struct(root, &root.join(PROJECT_FILE), &folder.project)?;
    folder.timelines.insert(id, folder.draft.clone());
    Ok(())
}

/// Name the main timeline in a project file that is damaged: one that names
/// none, or marks its main one deleted, opened and could then not be saved.
/// The outward cut is the main timeline's copy, so its id says which that is.
/// Nothing is written; the next save writes the file whole. Whether the main
/// timeline has a file of its own to hold against the outward cut.
fn name_main_timeline(folder: &mut Folder) -> bool {
    let id = folder.draft.id.to_string();
    let mut own_file = true;
    let mut listed = true;
    if folder.project.main_timeline_id.is_empty() && component_ok(&id) {
        own_file = match folder.timelines.get(&id) {
            // Another cut is in its folder: nothing says which is the main.
            Some(timeline) if timeline.id.as_str() != id => return true,
            Some(_) => true,
            None => {
                folder.timelines.insert(id.clone(), folder.draft.clone());
                false
            }
        };
        folder.project.main_timeline_id = id;
        listed = false;
    }
    let project = &mut folder.project;
    let main_id = &project.main_timeline_id;
    for entry in &mut project.timelines {
        if &entry.id == main_id {
            entry.is_marked_delete = false;
            listed = true;
        }
    }
    if !listed {
        project.timelines.push(TimelineEntry {
            id: main_id.clone(),
            name: folder.draft.name.clone(),
            ..TimelineEntry::default()
        });
    }
    own_file
}

fn reconcile_main_copy(
    root: &Path,
    folder: &mut Folder,
    report: &mut Vec<RepairNote>,
) -> Result<(), StoreError> {
    let main_id = folder.project.main_timeline_id.clone();
    if main_id.is_empty() {
        return Ok(());
    }
    require_component(&main_id)?;
    let top_path = root.join(DRAFT_FILE);
    let timeline_path = root.join(TIMELINES_DIR).join(&main_id).join(DRAFT_FILE);
    let top_bytes = read_required(&top_path)?;
    let Some(timeline_bytes) = read_optional(&timeline_path)? else {
        return Err(StoreError::MissingDraft {
            path: timeline_path,
        });
    };
    if top_bytes == timeline_bytes {
        return Ok(());
    }
    if top_is_newer(root, &main_id, &folder.draft)? {
        let parsed = parse_draft(&top_bytes, &top_path)?;
        if parsed.id.as_str() != main_id {
            return Err(StoreError::TimelineIdMismatch {
                directory: main_id,
                draft_id: parsed.id.to_string(),
            });
        }
        let upgraded = upgrade(&parsed)?;
        write_bytes(root, &timeline_path, &top_bytes)?;
        folder.timelines.insert(main_id, upgraded);
    } else {
        report.push(RepairNote::OutwardCopyDiffers);
    }
    Ok(())
}

/// Whether the top file, holding `top`, replaces the main timeline's: it
/// was written later, and not by a desktop.
fn top_is_newer(root: &Path, main_id: &str, top: &Draft) -> Result<bool, StoreError> {
    let timeline = root.join(TIMELINES_DIR).join(main_id).join(DRAFT_FILE);
    let newer = modified(&root.join(DRAFT_FILE))? > modified(&timeline)?;
    Ok(newer && outside_desktop(platform_os(top)))
}

fn skip_id_mismatches(folder: &mut Folder) -> Result<Vec<RepairNote>, StoreError> {
    let main_id = folder.project.main_timeline_id.clone();
    let mut notes = Vec::new();
    let mut kept = BTreeMap::new();
    for (id, timeline) in std::mem::take(&mut folder.timelines) {
        if timeline.id.as_str() == id {
            kept.insert(id, timeline);
            continue;
        }
        if id == main_id {
            return Err(StoreError::TimelineIdMismatch {
                directory: id,
                draft_id: timeline.id.to_string(),
            });
        }
        notes.push(RepairNote::TimelineIdMismatch {
            directory: id,
            draft_id: timeline.id.to_string(),
        });
    }
    folder.timelines = kept;
    Ok(notes)
}

fn load_main_timeline(folder: &mut Folder) -> Result<(), StoreError> {
    let main_id = &folder.project.main_timeline_id;
    if main_id.is_empty() {
        return Ok(());
    }
    let Some(timeline) = folder.timelines.get(main_id).cloned() else {
        return Err(StoreError::MissingDraft {
            path: PathBuf::from(TIMELINES_DIR).join(main_id).join(DRAFT_FILE),
        });
    };
    folder.draft = timeline;
    Ok(())
}

fn upgrade_loaded(folder: &mut Folder) -> Result<(), StoreError> {
    let main_id = folder.project.main_timeline_id.clone();
    folder.draft = upgrade(&folder.draft)?;
    let timelines = std::mem::take(&mut folder.timelines);
    let mut upgraded = BTreeMap::new();
    for (id, timeline) in timelines {
        if id == main_id {
            upgraded.insert(id, folder.draft.clone());
        } else {
            upgraded.insert(id, upgrade(&timeline)?);
        }
    }
    folder.timelines = upgraded;
    Ok(())
}

fn platform_os(draft: &Draft) -> Option<&str> {
    draft
        .rest
        .get("last_modified_platform")
        .and_then(|value| value.get("os"))
        .and_then(Value::as_str)
}

fn outside_desktop(os: Option<&str>) -> bool {
    !os.is_some_and(|os| DESKTOP_OS.contains(&os))
}

fn modified(path: &Path) -> Result<SystemTime, StoreError> {
    fs::metadata(path)
        .and_then(|meta| meta.modified())
        .map_err(|error| io_error(path, error))
}

fn marked_deleted(folder: &Folder, id: &str) -> bool {
    folder
        .project
        .timelines
        .iter()
        .any(|entry| entry.id == id && entry.is_marked_delete)
}

fn remove_timeline(root: &Path, id: &str) -> Result<(), StoreError> {
    require_component(id)?;
    let dir = root.join(TIMELINES_DIR).join(id);
    if dir.symlink_metadata().is_err() {
        return Ok(());
    }
    stay_inside(root, &dir)?;
    fs::remove_dir_all(&dir).map_err(|error| io_error(&dir, error))
}

fn struct_bytes<T: Serialize>(path: &Path, value: &T) -> Result<Vec<u8>, StoreError> {
    let json = serde_json::to_value(value).map_err(|error| StoreError::Json {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    write_value(&json, path)
}

fn write_struct<T: Serialize>(root: &Path, path: &Path, value: &T) -> Result<(), StoreError> {
    write_changed(root, path, &struct_bytes(path, value)?)
}

fn write_id_map(root: &Path, folder: &Folder) -> Result<(), StoreError> {
    let path = root.join(ATTACHMENT_DIR).join(ID_MAP_FILE);
    let file = IdMapFile {
        id_mapping: folder.id_map.clone(),
        rest: folder.id_map_rest.clone(),
    };
    write_struct(root, &path, &file)
}

fn write_sidecars(root: &Path, folder: &Folder) -> Result<(), StoreError> {
    for (name, value) in &folder.sidecars {
        let path = root.join(ATTACHMENT_DIR).join(name);
        write_changed(root, &path, &write_value(value, &path)?)?;
    }
    Ok(())
}

/// [`write_bytes`], unless `path` already holds `bytes`: most files beside
/// the draft stay the same from one save to the next, and each write waits
/// for the disk.
fn write_changed(root: &Path, path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    stay_inside(root, path)?;
    let same_length = fs::symlink_metadata(path)
        .is_ok_and(|there| there.is_file() && there.len() == bytes.len() as u64);
    if same_length && fs::read(path).is_ok_and(|there| there == bytes) {
        return Ok(());
    }
    write_bytes(root, path, bytes)
}

/// Write `bytes`, just written to `path`, to its `.bak` too.
fn write_backup(root: &Path, path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    match backup_path(path) {
        Some(backup) => write_changed(root, &backup, bytes),
        None => Ok(()),
    }
}

pub(crate) fn write_bytes(root: &Path, path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    stay_inside(root, path)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| io_error(parent, error))?;
    }
    crate::atomic::write_atomic_under(root, path, bytes).map_err(|error| io_error(path, error))
}

/// A single path component. `.`, `..`, a separator, or a null byte cannot be joined.
/// [`Folder::opens_as_template`] for `draft` with `settings`, its folder's
/// `draft_biz_config.json`.
pub(crate) fn opens_as_template(draft: &Draft, settings: Option<&Value>) -> bool {
    let on_timeline = settings
        .and_then(|biz| {
            biz.get("timeline_settings")?
                .get(draft.id.as_str())?
                .get(ON_TIMELINE)?
                .as_bool()
        })
        .unwrap_or(false);
    let mut clips = draft.tracks.iter().flat_map(|track| &track.segments);
    let (Some(only), None) = (clips.next(), clips.next()) else {
        return false;
    };
    !on_timeline && cutlass_model::template_clip(draft, &only.id).is_some()
}

fn component_ok(name: &str) -> bool {
    component_ok_on(name, cfg!(windows))
}

/// [`component_ok`] on Windows or elsewhere. On Windows `C:name` joined to a
/// folder leaves it for drive C, and `name:stream` is a hidden part of
/// another file, so a colon is refused there. Elsewhere it is a letter like
/// any other, and a project that has one still opens.
fn component_ok_on(name: &str, windows: bool) -> bool {
    if name.is_empty() || name == "." || name == ".." {
        return false;
    }
    !name.contains(['/', '\\', '\0']) && !(windows && name.contains(':'))
}

pub(crate) fn require_component(name: &str) -> Result<(), StoreError> {
    if component_ok(name) {
        Ok(())
    } else {
        Err(StoreError::PathEscapes {
            name: name.to_owned(),
        })
    }
}

pub(crate) fn canonicalize_root(path: &Path) -> Result<PathBuf, StoreError> {
    match path.canonicalize() {
        Ok(root) => Ok(root),
        Err(error) if error.kind() == ErrorKind::NotFound => Err(StoreError::MissingDraft {
            path: path.join(DRAFT_FILE),
        }),
        Err(error) => Err(io_error(path, error)),
    }
}

/// Refuse a path whose existing ancestor, or whose own target, sits outside `root`.
/// `root` is already canonical. A missing tail is allowed only when every existing
/// ancestor is still inside the folder and the lexical path does not climb out.
pub(crate) fn stay_inside(root: &Path, path: &Path) -> Result<(), StoreError> {
    if path
        .components()
        .any(|component| component == Component::ParentDir)
    {
        return Err(StoreError::PathEscapes {
            name: path.display().to_string(),
        });
    }
    let mut ancestor = path.to_path_buf();
    while !ancestor.exists() {
        let Some(parent) = ancestor.parent() else {
            return Err(StoreError::PathEscapes {
                name: path.display().to_string(),
            });
        };
        if parent == ancestor {
            return Err(StoreError::PathEscapes {
                name: path.display().to_string(),
            });
        }
        ancestor = parent.to_path_buf();
    }
    let ancestor = ancestor
        .canonicalize()
        .map_err(|error| io_error(&ancestor, error))?;
    if ancestor.starts_with(root) {
        Ok(())
    } else {
        Err(StoreError::PathEscapes {
            name: path.display().to_string(),
        })
    }
}

/// Read a project file that must be there. A missing one is [`StoreError::MissingDraft`].
fn read_required(path: &Path) -> Result<Vec<u8>, StoreError> {
    read_optional(path)?.ok_or_else(|| StoreError::MissingDraft {
        path: path.to_path_buf(),
    })
}

/// Read a project file, or `None` when there is none.
pub(crate) fn read_optional(path: &Path) -> Result<Option<Vec<u8>>, StoreError> {
    match File::open(path) {
        Ok(file) => read_capped(file, path).map(Some),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(io_error(path, error)),
    }
}

/// Read a project file a directory listing just named, or one that must be there.
pub(crate) fn read_existing(path: &Path) -> Result<Vec<u8>, StoreError> {
    let file = File::open(path).map_err(|error| io_error(path, error))?;
    read_capped(file, path)
}

/// Read an open project file whole, up to [`MAX_FILE_BYTES`].
///
/// The size comes from the open file's metadata, so a larger file is refused
/// before a byte is read. The read itself stops one byte past the bound, so a
/// file that grew since, or one whose metadata gives no size, is refused too.
fn read_capped(file: File, path: &Path) -> Result<Vec<u8>, StoreError> {
    let too_large = || StoreError::TooLarge {
        path: path.to_path_buf(),
        limit: JsonLimit::File,
    };
    let size = file
        .metadata()
        .map_err(|error| io_error(path, error))?
        .len();
    if size > MAX_FILE_BYTES {
        return Err(too_large());
    }
    let mut bytes = Vec::with_capacity(usize::try_from(size).unwrap_or(0));
    file.take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| io_error(path, error))?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(too_large());
    }
    Ok(bytes)
}

pub(crate) fn io_error(path: &Path, error: std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    }
}

#[cfg(test)]
mod hostile;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime};

    use cutlass_model::{Draft, Segment, TimeRange, Track};
    use serde_json::Value;

    use super::{Folder, open};
    use crate::{RepairNote, StoreError};

    pub(super) struct Temp {
        pub(super) path: PathBuf,
    }

    impl Temp {
        pub(super) fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("cutlass-store-folder-{}-{n}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn a_damaged_project_file_opens_to_a_project_that_saves() {
        let deleted =
            r#"{"main_timeline_id":"D","timelines":[{"id":"D","is_marked_delete":true}]}"#;
        for (damaged, keep_timeline) in [("{}", true), ("{}", false), (deleted, true)] {
            let temp = Temp::new();
            let root = temp.path.join("project");
            Folder::new(Draft::empty("D")).save(&root).unwrap();
            fs::write(root.join("project.json"), damaged).unwrap();
            if !keep_timeline {
                fs::remove_dir_all(root.join("Timelines")).unwrap();
            }
            let mut opened = open(&root).unwrap().folder;
            opened.draft.name = "Edited".to_owned();
            opened.save(&root).unwrap();
            let again = open(&root).unwrap().folder;
            assert_eq!(again.draft.name, "Edited", "{damaged}");
            assert_eq!(again.project.main_timeline_id, "D");
            assert_eq!(again.project.timelines.len(), 1);
            assert!(!again.project.timelines[0].is_marked_delete);
        }
    }

    #[test]
    fn a_save_writes_the_draft_and_leaves_the_files_that_did_not_change() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder = Folder::new(Draft::empty("D"));
        folder.set_linkage_enabled(true);
        folder.sidecars.insert("extra.json".to_owned(), Value::Null);
        folder.save(&root).unwrap();
        let drafts = [
            "draft_info.json",
            "draft_info.json.bak",
            "Timelines/D/draft_info.json",
        ];
        let others = [
            "project.json",
            "project.json.bak",
            "timeline_layout.json",
            "draft_meta_info.json",
            "draft_biz_config.json",
            "common_attachment/attachment_id_mapping.json",
            "common_attachment/extra.json",
        ];
        let long_ago = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let saved_again = |folder: &Folder| {
            for file in drafts.iter().chain(&others) {
                let file = fs::File::options().write(true).open(root.join(file));
                file.unwrap().set_modified(long_ago).unwrap();
            }
            folder.save(&root).unwrap();
            let mut written = Vec::new();
            for file in drafts.iter().chain(&others) {
                let there = fs::metadata(root.join(file)).unwrap();
                if there.modified().unwrap() != long_ago {
                    written.push(*file);
                }
            }
            written
        };
        folder.draft.fps = 50.0;
        assert_eq!(saved_again(&folder), drafts);
        let top = fs::read(root.join("draft_info.json")).unwrap();
        for file in drafts {
            assert_eq!(fs::read(root.join(file)).unwrap(), top, "{file}");
        }
        // One that did change is written, and so is one of the same length
        // that another program spoiled.
        folder.layout.layout_orientation = 1;
        let bak = root.join("project.json.bak");
        let length = fs::read(&bak).unwrap().len();
        fs::write(&bak, vec![0; length]).unwrap();
        folder.draft.fps = 60.0;
        let written = saved_again(&folder);
        assert_eq!(written[..3], drafts);
        assert_eq!(written[3..], ["project.json.bak", "timeline_layout.json"]);
        assert_eq!(
            fs::read(&bak).unwrap(),
            fs::read(root.join("project.json")).unwrap()
        );
        assert_eq!(open(&root).unwrap().folder.draft.fps, 60.0);
    }

    #[test]
    fn a_new_folder_has_the_project_files_and_a_draft_backup() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let folder = Folder::new(Draft::empty("D"));
        folder.save(&root).unwrap();
        assert!(root.join("draft_info.json").is_file());
        assert!(root.join("project.json").is_file());
        assert!(root.join("Timelines/D/draft_info.json").is_file());
        assert!(root.join("timeline_layout.json").is_file());
        assert!(root.join("draft_meta_info.json").is_file());
        assert!(
            root.join("common_attachment/attachment_id_mapping.json")
                .is_file()
        );
        assert!(root.join("Resources").is_dir());
        let draft = fs::read(root.join("draft_info.json")).unwrap();
        assert_eq!(fs::read(root.join("draft_info.json.bak")).unwrap(), draft);
        assert_eq!(
            fs::read(root.join("Timelines/D/draft_info.json")).unwrap(),
            draft
        );
        assert!(!root.join("Timelines/D/draft_info.json.bak").exists());
        let project = fs::read(root.join("project.json")).unwrap();
        assert_eq!(fs::read(root.join("project.json.bak")).unwrap(), project);
        let id_map: Value = serde_json::from_slice(
            &fs::read(root.join("common_attachment/attachment_id_mapping.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(id_map["id_mapping"]["next_index"], 1000);
    }

    #[test]
    fn the_library_folders_are_written_only_once_there_are_some_and_read_back() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder = Folder::new(Draft::empty("D"));
        folder.save(&root).unwrap();
        assert!(!root.join("draft_virtual_store.json").exists());
        assert_eq!(Folder::read(&root).unwrap().virtual_store, None);
        let mut store = cutlass_model::VirtualStore::default();
        store
            .folders
            .push(cutlass_model::BinFolder::new("f", "Shots", 1));
        store.links.push(cutlass_model::BinLink {
            child_id: "clip".to_owned(),
            parent_id: "f".to_owned(),
            ..cutlass_model::BinLink::default()
        });
        folder.virtual_store = Some(store.clone());
        folder.save(&root).unwrap();
        assert_eq!(Folder::read(&root).unwrap().virtual_store, Some(store));
    }

    #[test]
    fn an_unknown_nested_field_survives_the_folder() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut draft = Draft::empty("D");
        draft
            .canvas_config
            .rest
            .insert("future_canvas".to_owned(), Value::from(1));
        let mut main = Track::main("main");
        let mut segment = Segment::new("s", "m", TimeRange::new(0, 1));
        segment
            .target
            .rest
            .insert("future_span".to_owned(), Value::from(true));
        segment
            .clip
            .rest
            .insert("future_clip".to_owned(), Value::from(2));
        main.segments.push(segment);
        draft.tracks = vec![main];
        Folder::new(draft).save(&root).unwrap();
        let opened = open(&root).unwrap();
        assert!(opened.report.is_empty());
        assert_eq!(opened.folder.draft.canvas_config.rest["future_canvas"], 1);
        assert_eq!(
            opened.folder.draft.tracks[0].segments[0].target.rest["future_span"],
            true
        );
        assert_eq!(
            opened.folder.draft.tracks[0].segments[0].clip.rest["future_clip"],
            2
        );
        opened.folder.save(&root).unwrap();
        let value: Value =
            serde_json::from_slice(&fs::read(root.join("draft_info.json")).unwrap()).unwrap();
        assert_eq!(value["canvas_config"]["future_canvas"], 1);
        assert_eq!(
            value["tracks"][0]["segments"][0]["target_timerange"]["future_span"],
            true
        );
        assert_eq!(value["tracks"][0]["segments"][0]["clip"]["future_clip"], 2);
    }

    /// Two cameras and a recorder as this build writes them, with keys and
    /// words of a later one.
    fn cameras() -> Draft {
        use cutlass_model::{Angle, MaterialAudio, MaterialDraft, Multicam};
        let mut inside = Draft::empty("inside");
        inside.tracks.clear();
        let mut angles = Vec::new();
        for (name, sync) in [
            ("one", Angle::BY_SOUND),
            ("two", "later-word"),
            ("tape", ""),
        ] {
            inside.materials.audios.push(MaterialAudio {
                id: format!("{name}-file").into(),
                ..MaterialAudio::default()
            });
            let mut row = Track::main(name);
            row.segments.push(Segment::new(
                format!("{name}-clip"),
                format!("{name}-file"),
                TimeRange::new(0, 9),
            ));
            inside.tracks.push(row);
            angles.push(Angle {
                id: format!("a-{name}"),
                name: format!("Camera {name}"),
                track: name.into(),
                sync: sync.to_owned(),
                confidence: (name == "one").then_some(0.875),
                drift_ppm: (name == "one").then_some(-12.5),
                rest: serde_json::from_value(serde_json::json!({"later": [1, name]})).unwrap(),
            });
        }
        let multicam = Multicam {
            angles,
            sound: Some("a-tape".to_owned()),
            follow: true,
            rest: serde_json::from_value(serde_json::json!({"later": {"on": true}})).unwrap(),
        };
        multicam.mute_unheard(&mut inside);
        let mut material = MaterialDraft::compound("cams".into(), "Interview", inside);
        material.multicam = Some(multicam);
        let mut draft = Draft::empty("D");
        draft.materials.drafts.push(material);
        for (index, shows) in [Some("a-one"), Some("a-two"), None].into_iter().enumerate() {
            let start = i64::try_from(index).unwrap() * 3;
            let mut cut = Segment::new(format!("cut-{index}"), "cams", TimeRange::new(start, 3));
            cut.source_range = Some(TimeRange::new(start, 3));
            cut.angle = shows.map(str::to_owned);
            draft.tracks[0].segments.push(cut);
        }
        draft
    }

    #[test]
    fn angles_come_back_whole_from_the_folder() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let draft = cameras();
        Folder::new(draft.clone()).save(&root).unwrap();
        let first = fs::read(root.join("draft_info.json")).unwrap();
        let opened = open(&root).unwrap();
        assert!(opened.report.is_empty());
        let read = &opened.folder.draft;
        assert_eq!(
            read.materials.drafts[0].multicam,
            draft.materials.drafts[0].multicam
        );
        assert_eq!(read.tracks[0].segments, draft.tracks[0].segments);
        let marks = |draft: &Draft| -> Vec<bool> {
            let inside = draft.materials.drafts[0].draft.as_deref().unwrap();
            inside
                .tracks
                .iter()
                .map(|row| row.attribute.is_muted())
                .collect()
        };
        assert_eq!(marks(read), [true, true, false]);
        opened.folder.save(&root).unwrap();
        assert_eq!(fs::read(root.join("draft_info.json")).unwrap(), first);
        let written: Value = serde_json::from_slice(&first).unwrap();
        let cuts = &written["tracks"][0]["segments"];
        assert_eq!(cuts[1]["cutlass_angle"], "a-two");
        assert!(cuts[2].get("cutlass_angle").is_none());
    }

    /// A build that does not know the two keys holds them as unknown ones.
    /// Under other names they are unknown to this build too, so it stands
    /// in for that one.
    #[test]
    fn a_build_that_knows_no_angles_keeps_them_and_hears_one_sound() {
        let rename = |text: String, from: &str, to: &str| {
            text.replace(&format!("{from}_multicam\""), &format!("{to}_multicam\""))
                .replace(&format!("{from}_angle\""), &format!("{to}_angle\""))
        };
        let temp = Temp::new();
        let root = temp.path.join("project");
        let draft = cameras();
        let ours = serde_json::to_string(&draft).unwrap();
        let theirs: Draft =
            serde_json::from_str(&rename(ours.clone(), "cutlass", "unnamed")).unwrap();
        let material = &theirs.materials.drafts[0];
        assert_eq!(material.multicam, None);
        assert!(material.rest.contains_key("unnamed_multicam"));
        assert_eq!(theirs.tracks[0].segments[0].angle, None);
        // As a plain compound every row with no mute mark sounds.
        let inside = material.draft.as_deref().unwrap();
        let heard: Vec<&str> = inside
            .tracks
            .iter()
            .filter(|row| !row.attribute.is_muted())
            .map(|row| row.id.as_str())
            .collect();
        assert_eq!(heard, ["tape"]);
        // Edited and saved there, then opened here.
        let mut folder = Folder::new(theirs);
        folder.draft.tracks[0].segments[2].volume = 0.5;
        folder.save(&root).unwrap();
        let saved = open(&root).unwrap().folder.draft;
        let back: Draft = serde_json::from_str(&rename(
            serde_json::to_string(&saved).unwrap(),
            "unnamed",
            "cutlass",
        ))
        .unwrap();
        assert_eq!(
            back.materials.drafts[0].multicam,
            draft.materials.drafts[0].multicam
        );
        assert_eq!(back.tracks[0].segments[1].angle.as_deref(), Some("a-two"));
    }

    #[test]
    fn bad_angle_values_do_not_stop_a_project_opening() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        Folder::new(cameras()).save(&root).unwrap();
        let path = open(&root).unwrap().folder.project.main_timeline_id;
        let main = root.join("Timelines").join(path).join("draft_info.json");
        let good: Value = serde_json::from_slice(&fs::read(&main).unwrap()).unwrap();
        for bad in [
            serde_json::json!(null),
            serde_json::json!("words"),
            serde_json::json!([1, 2]),
            serde_json::json!({"angles": 4, "sound": [], "follow": "yes"}),
            serde_json::json!({"angles": [3, null]}),
            serde_json::json!({"angles": [{"id": 1, "track": {}, "confidence": "high"}]}),
        ] {
            let mut value = good.clone();
            value["materials"]["drafts"][0]["cutlass_multicam"] = bad.clone();
            value["tracks"][0]["segments"][0]["cutlass_angle"] = serde_json::json!({"a": 1});
            let bytes = serde_json::to_vec(&value).unwrap();
            fs::write(&main, &bytes).unwrap();
            fs::write(root.join("draft_info.json"), &bytes).unwrap();
            let opened = open(&root).unwrap_or_else(|error| panic!("{bad}: {error}"));
            let draft = &opened.folder.draft;
            let cut = &draft.tracks[0].segments[0];
            assert_eq!(cut.angle, None);
            assert!(draft.materials.drafts[0].played(cut).is_some(), "{bad}");
        }
    }

    #[test]
    fn open_is_parse_then_upgrade_then_a_report() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut draft = Draft::empty("D");
        draft.new_version = "75.0.0".to_owned();
        let mut main = Track::main("main");
        main.segments = vec![
            Segment::new("a", "m", TimeRange::new(0, 100)),
            Segment::new("b", "m", TimeRange::new(50, 50)),
        ];
        draft.tracks = vec![main];
        Folder::new(draft).save(&root).unwrap();
        let bytes = fs::read(root.join("draft_info.json")).unwrap();
        let opened = open(&root).unwrap();
        assert_eq!(opened.folder.draft.new_version, "75.0.0");
        assert_eq!(opened.folder.draft.version, 360_000);
        assert_eq!(
            opened.report,
            vec![RepairNote::RangeConflict {
                track_id: "main".into(),
                segment_id: "b".into(),
            }]
        );
        assert_eq!(opened.folder.draft.tracks[0].segments.len(), 2);
        assert_eq!(fs::read(root.join("draft_info.json")).unwrap(), bytes);
    }

    #[test]
    fn a_newer_protocol_is_refused_and_the_file_stays() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut draft = Draft::empty("D");
        draft.new_version = "192.0.0".to_owned();
        Folder::new(draft).save(&root).unwrap();
        let bytes = fs::read(root.join("draft_info.json")).unwrap();
        let error = open(&root).unwrap_err();
        assert!(matches!(
            error,
            StoreError::NewerProtocol { ref found, ref draft_id }
                if found == "192.0.0" && draft_id == "D"
        ));
        assert_eq!(fs::read(root.join("draft_info.json")).unwrap(), bytes);
    }

    /// A project saved by 0.9.1 after an assistant's set_inside holds a
    /// compound clip's inside with no protocol, and it never opened
    /// again. It opens, with the inside read at the project's protocol,
    /// and the next save writes that down.
    #[test]
    fn a_saved_inside_with_no_protocol_opens_and_is_saved_with_the_projects() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut inside = Draft::empty("inside");
        inside.new_version.clear();
        let mut draft = Draft::empty("D");
        draft
            .materials
            .drafts
            .push(cutlass_model::MaterialDraft::compound(
                "nest".into(),
                "Compound clip",
                inside,
            ));
        Folder::new(draft).save(&root).unwrap();
        let text = fs::read_to_string(root.join("draft_info.json")).unwrap();
        assert!(
            text.contains(r#""new_version":"""#),
            "the file names a protocol"
        );
        let opened = open(&root).unwrap();
        let nested = opened.folder.draft.materials.drafts[0]
            .draft
            .as_ref()
            .unwrap();
        assert_eq!(nested.new_version, "189.0.0");
        opened.folder.save(&root).unwrap();
        let text = fs::read_to_string(root.join("draft_info.json")).unwrap();
        assert!(!text.contains(r#""new_version":"""#));
        assert!(open(&root).is_ok());
    }

    #[test]
    fn a_missing_or_truncated_draft_fails_closed() {
        let temp = Temp::new();
        let missing = open(&temp.path.join("absent")).unwrap_err();
        assert!(matches!(missing, StoreError::MissingDraft { .. }));
        let root = temp.path.join("project");
        fs::create_dir_all(&root).unwrap();
        let error = open(&root).unwrap_err();
        assert!(matches!(error, StoreError::MissingDraft { .. }));
        fs::write(root.join("draft_info.json"), b"{").unwrap();
        let error = open(&root).unwrap_err();
        assert!(matches!(error, StoreError::Json { .. }));
        Folder::new(Draft::empty("D")).save(&root).unwrap();
        // The index can be had from its backup, so it does not fail the rest.
        fs::write(root.join("project.json"), b"{").unwrap();
        let opened = open(&root).unwrap();
        assert!(opened.report.contains(&RepairNote::DamagedFile {
            file: "project.json".to_owned(),
        }));
    }

    #[test]
    fn a_timeline_id_that_climbs_out_of_the_folder_is_refused() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder = Folder::new(Draft::empty("D"));
        folder.project.timelines.push(super::TimelineEntry {
            id: "../outside".to_owned(),
            ..super::TimelineEntry::default()
        });
        let error = folder.save(&root).unwrap_err();
        assert!(matches!(
            error,
            StoreError::PathEscapes { ref name } if name == "../outside"
        ));
        assert!(!temp.path.join("outside").exists());
        assert!(!root.join("outside").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_timeline_symlink_outside_the_folder_is_refused() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        Folder::new(Draft::empty("D")).save(&root).unwrap();
        let outside = temp.path.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("draft_info.json"), b"{").unwrap();
        fs::remove_dir_all(root.join("Timelines")).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("Timelines")).unwrap();
        let error = open(&root).unwrap_err();
        assert!(matches!(error, StoreError::PathEscapes { .. }));
    }

    #[test]
    fn a_stored_id_index_and_an_unknown_project_field_survive() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder = Folder::new(Draft::empty("D"));
        folder.id_map.next_index = 1002;
        folder
            .project
            .rest
            .insert("future_project".to_owned(), Value::from(true));
        folder.save(&root).unwrap();
        let opened = open(&root).unwrap();
        assert_eq!(opened.folder.id_map.next_index, 1002);
        assert_eq!(opened.folder.project.rest["future_project"], true);
        assert_eq!(opened.folder.project.timelines[0].name, "");
    }

    #[test]
    fn a_folder_without_project_json_becomes_one_timeline() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        fs::create_dir_all(&root).unwrap();
        let mut draft = Draft::empty("D");
        draft.name = "only".to_owned();
        fs::write(
            root.join("draft_info.json"),
            crate::write_draft(&draft).unwrap(),
        )
        .unwrap();
        let opened = open(&root).unwrap();
        let top = fs::read(root.join("draft_info.json")).unwrap();
        assert_eq!(
            fs::read(root.join("Timelines/D/draft_info.json")).unwrap(),
            top
        );
        let project: Value =
            serde_json::from_slice(&fs::read(root.join("project.json")).unwrap()).unwrap();
        assert_eq!(project["main_timeline_id"], "D");
        assert_eq!(project["timelines"][0]["id"], "D");
        assert_eq!(project["timelines"][0]["name"], "only");
        assert_eq!(project["timelines"][0]["is_marked_delete"], false);
        assert_eq!(opened.folder.draft.name, "only");
    }

    #[test]
    fn a_draft_id_that_climbs_out_is_not_promoted() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        fs::create_dir_all(&root).unwrap();
        let draft = Draft::empty("../outside");
        fs::write(
            root.join("draft_info.json"),
            crate::write_draft(&draft).unwrap(),
        )
        .unwrap();
        let error = open(&root).unwrap_err();
        assert!(matches!(
            error,
            StoreError::PathEscapes { ref name } if name == "../outside"
        ));
        assert!(!temp.path.join("outside").exists());
        assert!(!root.join("outside").exists());
        assert!(!root.join("project.json").exists());
        assert!(!root.join("Timelines").exists());
    }

    #[test]
    fn a_colon_in_a_component_is_refused_on_windows_only() {
        for name in ["C:outside", "C:", "D:..", "main:stream"] {
            assert!(!super::component_ok_on(name, true), "{name}");
            assert!(super::component_ok_on(name, false), "{name}");
        }
        for windows in [true, false] {
            assert!(super::component_ok_on("3F2A-main", windows));
            for name in ["", ".", "..", "a/b", "a\\b", "a\0b"] {
                assert!(!super::component_ok_on(name, windows), "{name:?}");
            }
        }
    }

    /// The names that reach a path when a project is opened: the main
    /// timeline and the others in `project.json`, and the draft's own id
    /// when there is no such file.
    #[test]
    fn opening_reads_no_timeline_outside_the_folder_through_a_drive_name() {
        let temp = Temp::new();
        for (at, main, other, listed) in [
            ("main", "C:outside", "C:outside", true),
            ("other", "D", "C:outside", true),
            ("alone", "C:outside", "", false),
        ] {
            let root = temp.path.join(at);
            fs::create_dir_all(&root).unwrap();
            fs::write(
                root.join("draft_info.json"),
                crate::write_draft(&Draft::empty(main)).unwrap(),
            )
            .unwrap();
            if listed {
                let project = serde_json::json!({
                    "main_timeline_id": main,
                    "timelines": [{ "id": other }],
                });
                fs::write(root.join("project.json"), project.to_string()).unwrap();
            }
            let opened = open(&root);
            let refused = matches!(
                &opened,
                Err(StoreError::PathEscapes { name }) if name == "C:outside"
            );
            assert_eq!(refused, cfg!(windows), "{at}: {opened:?}");
        }
    }

    #[test]
    fn a_newer_outside_desktop_file_replaces_the_main_timeline() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        Folder::new(Draft::empty("D")).save(&root).unwrap();
        let mut phone = Draft::empty("D");
        phone.name = "phone".to_owned();
        phone.rest.insert(
            "last_modified_platform".to_owned(),
            serde_json::json!({"os": "android"}),
        );
        let phone_bytes = crate::write_draft(&phone).unwrap();
        fs::write(root.join("draft_info.json"), &phone_bytes).unwrap();
        set_mtime(&root.join("Timelines/D/draft_info.json"), 1_700_000_000);
        set_mtime(&root.join("draft_info.json"), 1_700_000_100);
        let opened = open(&root).unwrap();
        assert_eq!(opened.folder.draft.name, "phone");
        assert!(!opened.report.contains(&RepairNote::OutwardCopyDiffers));
        assert_eq!(
            fs::read(root.join("Timelines/D/draft_info.json")).unwrap(),
            phone_bytes
        );
    }

    #[test]
    fn a_desktop_difference_loads_the_timeline_folder() {
        for os in ["mac", "windows", "macOS"] {
            let temp = Temp::new();
            let root = temp.path.join("project");
            let mut folder_draft = Draft::empty("D");
            folder_draft.name = "folder".to_owned();
            Folder::new(folder_draft).save(&root).unwrap();
            let timeline_bytes = fs::read(root.join("Timelines/D/draft_info.json")).unwrap();
            let mut top = Draft::empty("D");
            top.name = "top-copy".to_owned();
            top.rest.insert(
                "last_modified_platform".to_owned(),
                serde_json::json!({"os": os}),
            );
            let top_bytes = crate::write_draft(&top).unwrap();
            fs::write(root.join("draft_info.json"), &top_bytes).unwrap();
            set_mtime(&root.join("Timelines/D/draft_info.json"), 1_700_000_000);
            set_mtime(&root.join("draft_info.json"), 1_700_000_100);
            let opened = open(&root).unwrap();
            assert!(opened.report.contains(&RepairNote::OutwardCopyDiffers));
            assert_eq!(opened.folder.draft.name, "folder");
            assert_eq!(
                fs::read(root.join("Timelines/D/draft_info.json")).unwrap(),
                timeline_bytes
            );
            assert_eq!(fs::read(root.join("draft_info.json")).unwrap(), top_bytes);
        }
    }

    #[test]
    fn an_older_outside_desktop_file_does_not_replace_the_timeline() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder_draft = Draft::empty("D");
        folder_draft.name = "folder".to_owned();
        Folder::new(folder_draft).save(&root).unwrap();
        let timeline_bytes = fs::read(root.join("Timelines/D/draft_info.json")).unwrap();
        let mut phone = Draft::empty("D");
        phone.name = "phone".to_owned();
        phone.rest.insert(
            "last_modified_platform".to_owned(),
            serde_json::json!({"os": "android"}),
        );
        let phone_bytes = crate::write_draft(&phone).unwrap();
        fs::write(root.join("draft_info.json"), &phone_bytes).unwrap();
        set_mtime(&root.join("draft_info.json"), 1_700_000_000);
        set_mtime(&root.join("Timelines/D/draft_info.json"), 1_700_000_100);
        let opened = open(&root).unwrap();
        assert!(opened.report.contains(&RepairNote::OutwardCopyDiffers));
        assert_eq!(opened.folder.draft.name, "folder");
        assert_eq!(
            fs::read(root.join("Timelines/D/draft_info.json")).unwrap(),
            timeline_bytes
        );
        assert_eq!(fs::read(root.join("draft_info.json")).unwrap(), phone_bytes);
    }

    #[test]
    fn a_timeline_whose_id_disagrees_with_its_folder_is_skipped() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        Folder::new(Draft::empty("D")).save(&root).unwrap();
        fs::create_dir_all(root.join("Timelines/b")).unwrap();
        let mut other = Draft::empty("not-b");
        other.new_version = "192.0.0".to_owned();
        fs::write(
            root.join("Timelines/b/draft_info.json"),
            crate::write_draft(&other).unwrap(),
        )
        .unwrap();
        let opened = open(&root).unwrap();
        assert!(opened.report.contains(&RepairNote::TimelineIdMismatch {
            directory: "b".to_owned(),
            draft_id: "not-b".to_owned(),
        }));
        assert!(!opened.folder.timelines.contains_key("b"));
        assert!(root.join("Timelines/b/draft_info.json").is_file());
        assert_eq!(opened.folder.draft.id.as_str(), "D");
    }

    #[test]
    fn a_main_timeline_whose_id_disagrees_is_refused() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut top = Draft::empty("D");
        top.rest.insert(
            "last_modified_platform".to_owned(),
            serde_json::json!({"os": "mac"}),
        );
        Folder::new(top).save(&root).unwrap();
        let other = crate::write_draft(&Draft::empty("other")).unwrap();
        fs::write(root.join("Timelines/D/draft_info.json"), &other).unwrap();
        set_mtime(&root.join("Timelines/D/draft_info.json"), 1_700_000_000);
        set_mtime(&root.join("draft_info.json"), 1_700_000_100);
        let error = open(&root).unwrap_err();
        assert!(matches!(
            error,
            StoreError::TimelineIdMismatch { ref directory, ref draft_id }
                if directory == "D" && draft_id == "other"
        ));
        assert_eq!(
            fs::read(root.join("Timelines/D/draft_info.json")).unwrap(),
            other
        );
    }

    #[test]
    fn a_deleted_timeline_folder_is_removed_and_the_main_timeline_cannot_be() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder = Folder::new(Draft::empty("D"));
        folder.timelines.insert("B".to_owned(), Draft::empty("B"));
        folder.project.timelines.push(super::TimelineEntry {
            id: "B".to_owned(),
            name: "b".to_owned(),
            is_marked_delete: false,
            rest: serde_json::Map::new(),
        });
        folder.save(&root).unwrap();
        assert!(root.join("Timelines/B/draft_info.json").is_file());
        folder.project.timelines[1].is_marked_delete = true;
        folder.save(&root).unwrap();
        assert!(!root.join("Timelines/B").exists());
        assert!(root.join("Timelines/D/draft_info.json").is_file());
        folder.project.timelines[0].is_marked_delete = true;
        let error = folder.save(&root).unwrap_err();
        assert!(matches!(
            error,
            StoreError::MainTimelineMarkedDeleted { ref id } if id == "D"
        ));
        assert!(root.join("Timelines/D/draft_info.json").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn a_deleted_mark_does_not_remove_a_folder_outside_the_project() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder = Folder::new(Draft::empty("D"));
        folder.save(&root).unwrap();
        let outside = temp.path.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("keep.txt"), b"keep").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("Timelines/evil")).unwrap();
        folder.project.timelines.push(super::TimelineEntry {
            id: "evil".to_owned(),
            is_marked_delete: true,
            ..super::TimelineEntry::default()
        });
        let error = folder.save(&root).unwrap_err();
        assert!(matches!(error, StoreError::PathEscapes { .. }));
        assert_eq!(fs::read(outside.join("keep.txt")).unwrap(), b"keep");
    }

    #[test]
    fn set_linkage_enabled_keeps_the_other_keys() {
        let mut folder = Folder::new(Draft::empty("D"));
        folder.biz_config = Some(serde_json::json!({
            "timeline_settings": { "D": { "follow": { "audio": false } } },
            "kept": 1
        }));
        folder.set_linkage_enabled(false);
        let biz = folder.biz_config.unwrap();
        assert_eq!(biz["kept"], 1);
        assert_eq!(biz["timeline_settings"]["D"]["follow"]["audio"], false);
        assert_eq!(biz["timeline_settings"]["D"]["linkage_enabled"], false);
    }

    #[test]
    fn set_linkage_writes_the_kinds_and_keeps_the_other_keys() {
        let mut folder = Folder::new(Draft::empty("D"));
        folder.biz_config = Some(serde_json::json!({ "kept": 1 }));
        let mut settings = cutlass_model::LinkageSettings::default();
        settings.follow.audio = false;
        settings.cut.audio = false;
        folder.set_linkage(settings);
        let biz = folder.biz_config.unwrap();
        assert_eq!(biz["kept"], 1);
        assert_eq!(
            cutlass_model::linkage_from_biz(Some(&biz), "D", false),
            settings
        );
    }

    #[test]
    fn draft_biz_config_survives_the_folder() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder = Folder::new(Draft::empty("D"));
        folder.biz_config = Some(serde_json::json!({
            "timeline_settings": { "D": { "linkage_enabled": true } }
        }));
        folder.save(&root).unwrap();
        let opened = open(&root).unwrap();
        assert_eq!(
            opened.folder.biz_config.as_ref().unwrap()["timeline_settings"]["D"]["linkage_enabled"],
            true
        );
        let other = temp.path.join("copy");
        opened.folder.save(&other).unwrap();
        assert_eq!(
            fs::read(other.join("draft_biz_config.json")).unwrap(),
            b"{\"timeline_settings\":{\"D\":{\"linkage_enabled\":true}}}\n"
        );
    }

    #[test]
    fn a_resource_file_and_an_extra_sidecar_stay_put() {
        let temp = Temp::new();
        let root = temp.path.join("project");
        let mut folder = Folder::new(Draft::empty("D"));
        folder
            .sidecars
            .insert("extra.json".to_owned(), serde_json::json!({"kept": true}));
        folder.save(&root).unwrap();
        fs::write(root.join("Resources").join("clip.bin"), b"media").unwrap();
        let opened = open(&root).unwrap();
        assert_eq!(opened.folder.sidecars["extra.json"]["kept"], true);
        opened.folder.save(&root).unwrap();
        assert_eq!(
            fs::read(root.join("Resources").join("clip.bin")).unwrap(),
            b"media"
        );
        assert_eq!(
            fs::read(root.join("common_attachment/extra.json")).unwrap(),
            b"{\"kept\":true}\n"
        );
    }

    fn set_mtime(path: &std::path::Path, secs: u64) {
        let file = fs::File::options().write(true).open(path).unwrap();
        file.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(secs))
            .unwrap();
    }
}
