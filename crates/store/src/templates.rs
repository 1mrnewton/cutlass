//! Project templates: a finished project with some clips marked as slots,
//! saved so it can be used again with other media.
//!
//! A template is a project folder plus `cutlass_template.json`, which
//! names it and files it under a category. The slots, editable texts and
//! music are the marks on the draft's clips, so nothing else has to agree
//! with the timeline. The sample media stays in the folder, so a template
//! previews exactly as it was made. Using one puts it in a project as a
//! single closed clip, with its files copied into the project; the
//! template itself is never changed.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use cutlass_model::{
    Draft, MaterialId, Medium, Micros, SegmentId, TemplateMark, TemplateRules, template_length,
    template_material, template_music, template_places, template_segment, template_slots,
    template_texts,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::card::read_card;
use crate::folder::read_existing;
use crate::json::parse_struct;
use crate::projects::{claim_folder, copy_tree, folder_stem, numbered, unix_millis};
use crate::{Folder, StoreError};

/// The file that makes a project folder a template.
pub const TEMPLATE_FILE: &str = "cutlass_template.json";

/// Bumped only when the template file's meaning changes.
pub const TEMPLATE_FORMAT_VERSION: u32 = 1;

/// What `cutlass_template.json` holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemplateInfo {
    pub format_version: u32,
    pub name: String,
    /// Where the gallery files it, such as "Travel"; empty when unfiled.
    #[serde(default)]
    pub category: String,
    /// What a person may change beyond the marks.
    #[serde(default, skip_serializing_if = "TemplateRules::is_default")]
    pub rules: TemplateRules,
    /// The time its card picture is drawn at.
    #[serde(default, skip_serializing_if = "is_start")]
    pub cover: Micros,
    /// Keys this build does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// Whether `time` is the start, the cover a template gets unless its
/// author picks another.
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_start(time: &Micros) -> bool {
    time.0 == 0
}

/// The folder in a template that holds its card's moving preview: a few
/// frames across it, as `00.jpg`, `01.jpg` and on.
pub const TEMPLATE_PREVIEW_DIR: &str = "preview";

/// One template in the gallery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedTemplate {
    pub path: PathBuf,
    pub name: String,
    pub category: String,
    pub duration: Micros,
    /// How many places a person fills: a group of slots counts once.
    pub slots: usize,
    /// How many clips a person may change, each of a group on its own: the
    /// places a phone's clip picker shows.
    pub clips: usize,
    /// What it asks for, as the card says it.
    pub summary: TemplateSummary,
    pub width: i32,
    pub height: i32,
    /// The time its card picture is drawn at.
    pub cover: Micros,
    /// When the template was saved: its file's time.
    pub modified: SystemTime,
}

/// What a template asks a person for: its places by kind, its editable
/// texts and whether its music may be swapped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TemplateSummary {
    pub videos: usize,
    pub photos: usize,
    pub stickers: usize,
    pub texts: usize,
    pub music: bool,
}

impl TemplateSummary {
    /// What `draft`'s marks ask for. A place that takes a photo or a video
    /// counts as a video unless its sample is a photo.
    #[must_use]
    pub fn of(draft: &Draft) -> Self {
        let mut summary = Self {
            texts: template_texts(draft).len(),
            music: template_music(draft).is_some(),
            ..Self::default()
        };
        for place in template_places(&template_slots(draft)) {
            match (place[0].takes, place[0].sample) {
                (cutlass_model::SlotTakes::Sticker, _) | (_, Medium::Sticker) => {
                    summary.stickers += 1;
                }
                (cutlass_model::SlotTakes::Photo, _)
                | (cutlass_model::SlotTakes::Either, Medium::Photo) => summary.photos += 1,
                _ => summary.videos += 1,
            }
        }
        summary
    }

    /// The kinds it asks for, as words: "video, photo, text, music".
    #[must_use]
    pub fn kinds(&self) -> Vec<&'static str> {
        [
            (self.videos > 0, "video"),
            (self.photos > 0, "photo"),
            (self.stickers > 0, "sticker"),
            (self.texts > 0, "text"),
            (self.music, "music"),
        ]
        .into_iter()
        .filter_map(|(on, word)| on.then_some(word))
        .collect()
    }
}

/// How a project is saved as a template: its name and category, the
/// rules a person using it keeps to, and whether every slot's new media
/// plays its own sound (`None` leaves each slot as marked).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TemplateSave {
    pub name: String,
    pub category: String,
    pub rules: TemplateRules,
    pub sound: Option<bool>,
    /// The time its card picture is drawn at.
    pub cover: Micros,
}

/// Save the project at `project` as a template under `root`, named `name`
/// and filed under `category`, and return the template's folder. As
/// [`save_as_template_with`] with the default rules.
pub fn save_as_template(
    project: &Path,
    root: &Path,
    name: &str,
    category: &str,
) -> Result<PathBuf, StoreError> {
    save_as_template_with(
        project,
        root,
        &TemplateSave {
            name: name.to_owned(),
            category: category.to_owned(),
            ..TemplateSave::default()
        },
    )
}

/// Save the project at `project` as a template under `root` as `save`
/// says, and return the template's folder.
///
/// A project with no slots is refused: there would be nothing to fill. A
/// linked file outside the project, at any depth of compound clips, is
/// copied into the template's `Resources`, so the template carries every
/// file it plays: a clip's file for playing backward and a background
/// picture as much as a video or a sound. So every file a saved template
/// names is one [`plays_only_own_files`] lets it play. It carries no media
/// it does not play: a file that was
/// imported and never placed, taken off the timeline, or deleted from the
/// library is left out with its material and its library row, and nothing
/// says where on the author's disk a file or the cover came from, as a
/// template is made to be handed to other people. On any failure nothing
/// is left under `root`.
pub fn save_as_template_with(
    project: &Path,
    root: &Path,
    save: &TemplateSave,
) -> Result<PathBuf, StoreError> {
    let (name, category) = (save.name.as_str(), save.category.as_str());
    let name = name.trim();
    if name.is_empty() {
        return Err(StoreError::EmptyName);
    }
    let folder = Folder::read(project)?;
    if template_slots(&folder.draft).is_empty() {
        return Err(StoreError::NoSlots);
    }
    fs::create_dir_all(root).map_err(|error| io(root, &error))?;
    let target = new_folder(root, name)?;
    let made = (|| {
        copy_tree(project, &target)?;
        let mut copied = Folder::read_to_share(&target)?;
        // First, so a linked file no clip plays is never copied in.
        let unplayed = crate::unplayed::leave_out_unplayed(&mut copied, &target)?;
        let carried = carry_linked_media(&mut copied, &target)?;
        crate::author_paths::forget_author_paths(&mut copied, &carried);
        // What is saved here is what using, drawing and sharing it ask for.
        if !plays_only_own_files(&copied.draft) {
            return Err(outside(&target));
        }
        if let Some(sound) = save.sound {
            set_slot_sound(&mut copied.draft, sound);
        }
        name.clone_into(&mut copied.draft.name);
        copied.draft.update_time = unix_millis();
        copied.save(&target)?;
        for file in unplayed {
            fs::remove_file(&file).map_err(|error| io(&file, &error))?;
        }
        write_info(
            &target,
            &TemplateInfo {
                format_version: TEMPLATE_FORMAT_VERSION,
                name: name.to_owned(),
                category: category.trim().to_owned(),
                rules: save.rules,
                cover: save.cover,
                rest: Map::new(),
            },
        )
    })();
    if let Err(error) = made {
        let _ = fs::remove_dir_all(&target);
        return Err(error);
    }
    Ok(target)
}

/// The gallery card for the template at `path`, or `None` when the folder
/// holds no template, or its template file is newer than this build.
#[must_use]
pub fn listed_template(path: &Path) -> Option<ListedTemplate> {
    let info = read_info(path).ok()?;
    let (draft, _) = read_card(path)?;
    let modified = fs::metadata(path.join(TEMPLATE_FILE))
        .and_then(|metadata| metadata.modified())
        .unwrap_or(UNIX_EPOCH);
    // What it plays, whether or not the file's length was kept up to date.
    let duration = draft.duration.max(template_length(&draft));
    let slots = template_slots(&draft);
    Some(ListedTemplate {
        path: path.to_path_buf(),
        name: info.name,
        category: info.category,
        duration,
        slots: template_places(&slots).len(),
        clips: slots.len(),
        summary: TemplateSummary::of(&draft),
        width: draft.canvas_config.width,
        height: draft.canvas_config.height,
        cover: info.cover.clamp(Micros(0), duration.max(Micros(0))),
        modified,
    })
}

/// The templates under `root`, newest first. A folder that is not a
/// template is skipped, and a missing root lists nothing.
#[must_use]
pub fn list_templates(root: &Path) -> Vec<ListedTemplate> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    // A name that starts with a dot is a copy being unpacked or packed.
    let mut templates: Vec<ListedTemplate> = entries
        .flatten()
        .filter(|entry| !entry.file_name().to_string_lossy().starts_with('.'))
        .filter_map(|entry| listed_template(&entry.path()))
        .collect();
    templates.sort_by(|left, right| {
        right
            .modified
            .cmp(&left.modified)
            .then_with(|| left.name.cmp(&right.name))
    });
    templates
}

/// A template read for a project: what its clip plays.
#[derive(Clone, Debug, PartialEq)]
pub struct TemplateInside {
    pub name: String,
    pub rules: TemplateRules,
    /// The template's draft, with every file it plays pointing into the
    /// project's `Resources`.
    pub draft: Draft,
    /// The files copied into the project, so a caller that does not place
    /// the template after all can take them back out.
    pub copied: Vec<PathBuf>,
}

/// Read the template at `template` for the project at `project`: copy the
/// files it plays into the project's `Resources` and return its draft
/// pointing at the copies. The template itself is never changed. On any
/// failure the copies made so far are removed.
pub fn template_inside(template: &Path, project: &Path) -> Result<TemplateInside, StoreError> {
    let info = read_info(template)?;
    let mut draft = Folder::read(template)?.draft;
    if !plays_only_own_files(&draft) {
        return Err(outside(template));
    }
    // Where a freeze or a cover came from is a file outside the template too.
    crate::author_paths::forget_in_draft(&mut draft, &[], 0);
    let resources = project.join(crate::folder::RESOURCES_DIR);
    let mut copied: Vec<PathBuf> = Vec::new();
    let carried = (|| {
        let mut carried: Vec<(String, String)> = Vec::new();
        for Named { path, needed } in media_paths(&mut draft) {
            if path.is_empty() {
                continue;
            }
            if let Some((_, stored)) = carried.iter().find(|(from, _)| from == path) {
                path.clone_from(stored);
                continue;
            }
            // The template's draft came from someone else: a file it names
            // is taken only from the template's own folder.
            let source = match own_file(template, path.as_str()) {
                // A background picture that is not there draws nothing.
                Err(StoreError::MissingMedia { .. }) if !needed => {
                    path.clear();
                    continue;
                }
                found => found?,
            };
            let Some(file_name) = source.file_name() else {
                return Err(StoreError::MissingMedia { path: source });
            };
            cutlass_files::folder_inside(project, crate::folder::RESOURCES_DIR)
                .map_err(|error| io(&resources, &error))?;
            let copy = free_file(&resources, &file_name.to_string_lossy());
            fs::copy(&source, &copy).map_err(|error| io(&copy, &error))?;
            // A matte is named for its file's size and time: keep them.
            crate::matte::keep_time(&source, &copy);
            let stored = copy.file_name().map_or_else(String::new, |name| {
                format!(
                    "{}/{}",
                    crate::folder::RESOURCES_DIR,
                    name.to_string_lossy()
                )
            });
            copied.push(copy);
            carried.push((path.clone(), stored.clone()));
            *path = stored;
        }
        // The mattes its Remove BG clips are cut with come too, or the
        // project shows their backgrounds and cannot be exported.
        copied.extend(crate::matte::carry_mattes(template, project)?);
        // So do the videos AI remove filled, or what was taken out of its
        // clips is back in them.
        copied.extend(crate::removed::carry_removed(template, project)?);
        // And what else was made for its clips' files: the camera paths
        // Stabilize steadies by, the subjects Auto reframe follows, the
        // faces Retouch found and the copies Enhance, Remove flicker and
        // the like play. Without them a clip kept as the template has it
        // is drawn plain, with nothing to say so.
        copied.extend(crate::stable::carry_camera_paths(template, project)?);
        copied.extend(crate::reframe::carry_subject_paths(template, project)?);
        copied.extend(crate::faces::carry_faces(template, project)?);
        copied.extend(crate::enhance::carry_copies(template, project)?);
        Ok(())
    })();
    if let Err(error) = carried {
        for file in copied {
            let _ = fs::remove_file(file);
        }
        return Err(error);
    }
    Ok(TemplateInside {
        name: info.name,
        rules: info.rules,
        draft,
        copied,
    })
}

/// Start a new project under `projects` from the template at `template`,
/// and return its folder. The project is named after the template, takes
/// its canvas and frame rate, and holds one thing: the template as a
/// single closed clip at the start of the main row.
pub fn use_template(template: &Path, projects: &Path) -> Result<PathBuf, StoreError> {
    let info = read_info(template)?;
    fs::create_dir_all(projects).map_err(|error| io(projects, &error))?;
    let target = new_folder(projects, &info.name)?;
    let made = (|| {
        let inside = template_inside(template, &target)?;
        let now = unix_millis();
        let mut draft = Draft::empty(format!("project-{now}"));
        draft.name.clone_from(&info.name);
        draft.create_time = now;
        draft.update_time = now;
        draft.fps = inside.draft.fps;
        draft.canvas_config = inside.draft.canvas_config.clone();
        let material = template_material(
            MaterialId::new("template-1"),
            &info.name,
            inside.draft,
            inside.rules,
        );
        let segment = template_segment(SegmentId::new("template-clip-1"), &material, Micros(0))
            .ok_or(StoreError::NoSlots)?;
        draft.duration = segment.target.duration;
        draft.materials.drafts.push(material);
        let row = draft.tracks.first_mut().ok_or(StoreError::NoSlots)?;
        row.segments.push(segment);
        let mut folder = Folder::new(draft);
        folder.set_linkage_enabled(true);
        folder.save(&target)
    })();
    if let Err(error) = made {
        let _ = fs::remove_dir_all(&target);
        return Err(error);
    }
    Ok(target)
}

/// Delete the template at `path`. A folder that is not a template is
/// refused, so nothing else is removed.
pub fn delete_template(path: &Path) -> Result<(), StoreError> {
    read_info(path)?;
    fs::remove_dir_all(path).map_err(|error| io(path, &error))
}

/// Mark every slot of `draft` that takes moving video to play the new
/// media's own sound, or to leave it silent.
fn set_slot_sound(draft: &mut Draft, sound: bool) {
    for segment in draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
    {
        if let Some(TemplateMark::Slot { muted, .. }) = segment.template_mark.as_mut() {
            *muted = !sound;
        }
    }
}

/// Whether `stored` is a path of plain parts: not absolute, with no `..`,
/// drive or server name, so joined to a folder it stays under it.
fn plain_relative(stored: &str) -> bool {
    !stored.contains('\0')
        && Path::new(stored)
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
}

fn outside(template: &Path) -> StoreError {
    StoreError::Io {
        path: template.to_path_buf(),
        message: "the template names a file outside its own folder".to_owned(),
    }
}

/// The file a template's draft names as `stored`, inside the template's
/// folder. A template is someone else's file, so a path that is absolute,
/// climbs out with `..` or leaves through a link is refused: nothing of
/// the user's own is ever read for a template. A file that is not there
/// is missing media.
fn own_file(template: &Path, stored: &str) -> Result<PathBuf, StoreError> {
    if !plain_relative(stored) {
        return Err(outside(template));
    }
    let source = template.join(stored);
    if !source.is_file() {
        return Err(StoreError::MissingMedia { path: source });
    }
    let root = template
        .canonicalize()
        .map_err(|error| io(template, &error))?;
    let real = source.canonicalize().map_err(|error| io(&source, &error))?;
    if real.starts_with(&root) {
        Ok(source)
    } else {
        Err(outside(template))
    }
}

/// Refuse the template at `template` if its draft names a file to play
/// outside its own folder; see [`plays_only_own_files`].
pub(crate) fn names_only_own_files(template: &Path) -> Result<(), StoreError> {
    if plays_only_own_files(&Folder::read(template)?.draft) {
        Ok(())
    } else {
        Err(outside(template))
    }
}

/// Whether every file `draft` plays, at any depth of compound clips, is
/// named by a path that stays in the draft's own folder: its videos and
/// sounds, a clip's file for playing backward, and a background picture.
///
/// A template is someone else's file, and drawing its card opens what it
/// plays, so this is asked before any of it is opened: on Windows only to
/// open `\\server\share\a.mp4` signs the user in to that server. A path that
/// is absolute on any system is refused on all of them. A file that is
/// merely missing is not looked for here.
#[must_use]
pub fn plays_only_own_files(draft: &Draft) -> bool {
    let own = |path: &String| !crate::author_paths::on_a_disk(path) && plain_relative(path);
    let materials = &draft.materials;
    materials
        .videos
        .iter()
        .all(|video| own(&video.path) && own(&video.reverse_path))
        && materials.audios.iter().all(|audio| own(&audio.path))
        && materials
            .canvases
            .iter()
            .all(|canvas| own(&canvas.image) && own(&canvas.album_image))
        && materials
            .drafts
            .iter()
            .filter_map(|compound| compound.draft.as_deref())
            .all(plays_only_own_files)
}

/// A file path a draft plays.
struct Named<'a> {
    path: &'a mut String,
    /// Whether a clip cannot play without the file. A background picture
    /// is not needed: one that is missing draws nothing.
    needed: bool,
}

/// Every file path `draft` plays, at any depth of compound clips: its
/// videos and sounds, a clip's file for playing backward, and a background
/// picture. These are the paths [`plays_only_own_files`] looks at.
fn media_paths(draft: &mut Draft) -> Vec<Named<'_>> {
    let materials = &mut draft.materials;
    let mut paths = Vec::new();
    let mut name = |path, needed| paths.push(Named { path, needed });
    for video in &mut materials.videos {
        name(&mut video.path, true);
        name(&mut video.reverse_path, true);
    }
    for audio in &mut materials.audios {
        name(&mut audio.path, true);
    }
    for canvas in &mut materials.canvases {
        name(&mut canvas.image, false);
        name(&mut canvas.album_image, false);
    }
    for compound in &mut materials.drafts {
        if let Some(inner) = compound.draft.as_deref_mut() {
            paths.extend(media_paths(inner));
        }
    }
    paths
}

fn read_info(path: &Path) -> Result<TemplateInfo, StoreError> {
    let file = path.join(TEMPLATE_FILE);
    let info: TemplateInfo = parse_struct(&read_existing(&file)?, &file)?;
    if info.format_version > TEMPLATE_FORMAT_VERSION {
        return Err(StoreError::Json {
            path: file,
            message: format!(
                "template format {} is newer than this build",
                info.format_version
            ),
        });
    }
    Ok(info)
}

fn write_info(path: &Path, info: &TemplateInfo) -> Result<(), StoreError> {
    let file = path.join(TEMPLATE_FILE);
    let bytes = serde_json::to_vec_pretty(info).map_err(|error| StoreError::Json {
        path: file.clone(),
        message: error.to_string(),
    })?;
    crate::atomic::write_atomic(&file, &bytes).map_err(|error| io(&file, &error))
}

/// Copy every file the draft plays from outside the folder into its
/// `Resources`, and point the material at the copy. Each file's path
/// before and now is returned.
///
/// A file that cannot be carried, because it is missing or its path is
/// another system's or climbs out of the folder, is refused by its name:
/// saved as it is, the template would be one that cannot be used. A
/// background picture that cannot be found, here or in the folder, is
/// forgotten instead, as it draws nothing in the project either.
fn carry_linked_media(
    folder: &mut Folder,
    target: &Path,
) -> Result<Vec<(String, String)>, StoreError> {
    let resources = target.join(crate::folder::RESOURCES_DIR);
    let mut carried: Vec<(String, String)> = Vec::new();
    for Named { path, needed } in media_paths(&mut folder.draft) {
        if path.is_empty() {
            continue;
        }
        if let Some((_, stored)) = carried.iter().find(|(from, _)| from == path) {
            path.clone_from(stored);
            continue;
        }
        let source = PathBuf::from(path.as_str());
        let found = if source.is_absolute() {
            source.is_file()
        } else if crate::author_paths::on_a_disk(path) || !plain_relative(path) {
            false
        } else if needed {
            // A file of the folder's own, there or not as in the project.
            continue;
        } else if target.join(&source).is_file() {
            continue;
        } else {
            false
        };
        if !found {
            if needed {
                return Err(StoreError::MissingMedia { path: source });
            }
            path.clear();
            continue;
        }
        let Some(file_name) = source.file_name() else {
            return Err(StoreError::MissingMedia { path: source });
        };
        fs::create_dir_all(&resources).map_err(|error| io(&resources, &error))?;
        let copy = free_file(&resources, &file_name.to_string_lossy());
        fs::copy(&source, &copy).map_err(|error| io(&copy, &error))?;
        let stored = copy
            .file_name()
            .map(|name| {
                format!(
                    "{}/{}",
                    crate::folder::RESOURCES_DIR,
                    name.to_string_lossy()
                )
            })
            .ok_or_else(|| StoreError::MissingMedia { path: copy.clone() })?;
        carried.push((path.clone(), stored.clone()));
        *path = stored;
    }
    Ok(carried)
}

/// Make the first free folder under `root` for `name`: the name made safe
/// for a folder, then "… 2", "… 3", …. It is empty and the caller's own.
pub(crate) fn new_folder(root: &Path, name: &str) -> Result<PathBuf, StoreError> {
    let name = crate::names::made_portable(name.trim().trim_start_matches('.').trim());
    let stem = folder_stem(&name, "Template");
    claim_folder(root, |index| numbered(&stem, index)).map(|(_, path)| path)
}

/// The first free place in `folder` for a file called `name`, the name made
/// one that every system takes, as a template is passed between them.
fn free_file(folder: &Path, name: &str) -> PathBuf {
    let mut name = crate::names::made_portable(name);
    if name.is_empty() {
        "media".clone_into(&mut name);
    }
    let path = Path::new(&name);
    let stem = path.file_stem().map_or_else(
        || "media".to_owned(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    let extension = path
        .extension()
        .map(|extension| format!(".{}", extension.to_string_lossy()))
        .unwrap_or_default();
    let mut candidate = folder.join(&name);
    let mut index = 2;
    while cutlass_files::is_taken(&candidate) {
        candidate = folder.join(format!("{stem} {index}{extension}"));
        index += 1;
    }
    candidate
}

fn io(path: &Path, error: &std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use cutlass_model::{
        Draft, MaterialVideo, MetaType, Micros, Segment, SlotTakes, TemplateMark, TemplateRules,
        TimeRange, template_clip, template_slots,
    };

    use super::{
        TEMPLATE_FILE, TemplateSave, delete_template, list_templates, listed_template,
        plays_only_own_files, save_as_template, save_as_template_with, template_inside,
        use_template,
    };
    use crate::{Folder, StoreError};

    struct Temp {
        path: PathBuf,
    }

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cutlass-store-templates-{}-{n}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// A project with one video clip in `Resources`, marked as a slot when
    /// `slot` is set, and one clip playing `linked` from outside when given.
    fn project(root: &Path, slot: bool, linked: Option<&Path>) -> PathBuf {
        let path = root.join("Trip");
        fs::create_dir_all(path.join("Resources")).unwrap();
        fs::write(path.join("Resources").join("beach.mp4"), b"sample").unwrap();
        let mut draft = Draft::empty("trip");
        draft.name = "Trip".to_owned();
        draft.duration = Micros(4_000_000);
        let mut video = MaterialVideo::new("v");
        video.kind = MetaType::Video.as_str().to_owned();
        video.path = "Resources/beach.mp4".to_owned();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("a", "v", TimeRange::new(0, 2_000_000));
        if slot {
            segment.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
        }
        draft.tracks[0].segments.push(segment);
        if let Some(linked) = linked {
            let mut outside = MaterialVideo::new("w");
            outside.kind = MetaType::Video.as_str().to_owned();
            outside.path = linked.to_string_lossy().into_owned();
            draft.materials.videos.push(outside);
            draft.tracks[0].segments.push(Segment::new(
                "b",
                "w",
                TimeRange::new(2_000_000, 2_000_000),
            ));
        }
        Folder::new(draft).save(&path).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn a_templates_media_is_not_copied_through_a_link_in_the_project() {
        use std::os::unix::fs::symlink;
        let temp = Temp::new();
        let saved = project(&temp.path, true, None);
        let template =
            save_as_template(&saved, &temp.path.join("templates"), "Trip", "Travel").unwrap();
        let (target, home) = (temp.path.join("target"), temp.path.join("home"));
        fs::create_dir_all(target.join("Resources")).unwrap();
        fs::create_dir(&home).unwrap();
        // A link at nothing yet, at the name the copy would take.
        symlink(home.join("startup"), target.join("Resources/beach.mp4")).unwrap();
        template_inside(&template, &target).unwrap();
        assert_eq!(fs::read_dir(&home).unwrap().count(), 0);
        // The whole folder a link out of the project.
        fs::remove_dir_all(target.join("Resources")).unwrap();
        symlink(&home, target.join("Resources")).unwrap();
        assert!(template_inside(&template, &target).is_err());
        assert_eq!(fs::read_dir(&home).unwrap().count(), 0);
    }

    #[test]
    fn a_project_saves_as_a_template_with_its_media_and_lists() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "  Beach day ", "Travel").unwrap();
        assert_eq!(template, root.join("Beach day"));
        assert!(template.join(TEMPLATE_FILE).is_file());
        assert_eq!(
            fs::read(template.join("Resources").join("beach.mp4")).unwrap(),
            b"sample"
        );
        let listed = list_templates(&root);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Beach day");
        assert_eq!(listed[0].category, "Travel");
        assert_eq!(listed[0].slots, 1);
        assert_eq!(listed[0].duration, Micros(4_000_000));
        // The project itself is left as it was.
        assert_eq!(Folder::read(&project).unwrap().draft.name, "Trip");
        assert!(!project.join(TEMPLATE_FILE).exists());
    }

    /// Every file under `folder`, as its path from it and its bytes.
    #[test]
    fn a_template_carries_nothing_of_a_damaged_file() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        fs::write(
            project.join("common_attachment/notes.json"),
            "/Users/someone",
        )
        .unwrap();
        fs::write(project.join("project.json"), "/Users/someone").unwrap();
        crate::open(&project).unwrap();
        assert!(project.join("project.json.damaged").is_file());
        let template =
            save_as_template(&project, &temp.path.join("Templates"), "Trip", "").unwrap();
        assert!(!holds(&files_under(&template), "/Users/someone"));
        assert_eq!(Folder::read(&template).unwrap().draft.name, "Trip");
    }

    fn files_under(folder: &Path) -> Vec<(String, Vec<u8>)> {
        let mut files = Vec::new();
        let mut folders = vec![folder.to_path_buf()];
        while let Some(next) = folders.pop() {
            for entry in fs::read_dir(&next).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    folders.push(path);
                } else {
                    let name = path.strip_prefix(folder).unwrap().display().to_string();
                    files.push((name, fs::read(&path).unwrap()));
                }
            }
        }
        files.sort();
        files
    }

    fn holds(files: &[(String, Vec<u8>)], needle: &str) -> bool {
        let needle = needle.as_bytes();
        files.iter().any(|(name, bytes)| {
            name.contains(std::str::from_utf8(needle).unwrap())
                || bytes.windows(needle.len()).any(|part| part == needle)
        })
    }

    /// The project of [`project`] with media it does not play: a file
    /// whose library card was deleted, a file imported and never placed,
    /// a sound no clip uses, and a second material for the file it plays.
    fn project_with_unplayed(root: &Path) -> PathBuf {
        use cutlass_model::{BinPath, MaterialAudio, VirtualStore};

        let path = project(root, true, None);
        let resources = path.join("Resources");
        fs::write(resources.join("private-deleted.mp4"), b"DELETED-BYTES").unwrap();
        fs::write(resources.join("never-placed.mp4"), b"NEVER-BYTES").unwrap();
        fs::write(resources.join("unused-sound.m4a"), b"SOUND-BYTES").unwrap();
        let mut folder = Folder::read(&path).unwrap();
        for (id, file) in [
            ("gone", "Resources/private-deleted.mp4"),
            ("never", "Resources/never-placed.mp4"),
            ("twin", "Resources/beach.mp4"),
        ] {
            let mut video = MaterialVideo::new(id);
            video.kind = MetaType::Video.as_str().to_owned();
            video.path = file.to_owned();
            folder.draft.materials.videos.push(video);
        }
        let sound = MaterialAudio {
            id: "hum".into(),
            path: "Resources/unused-sound.m4a".to_owned(),
            ..MaterialAudio::default()
        };
        folder.draft.materials.audios.push(sound);
        // As deleting a card from the library leaves it: a hidden row.
        let mut store = VirtualStore::default();
        store.paths.push(BinPath {
            id: "gone".to_owned(),
            path: "Resources/private-deleted.mp4".to_owned(),
            is_hidden: true,
            ..BinPath::default()
        });
        store.paths.push(BinPath {
            id: "v".to_owned(),
            path: "Resources/beach.mp4".to_owned(),
            ..BinPath::default()
        });
        folder.virtual_store = Some(store);
        folder.save(&path).unwrap();
        path
    }

    /// A project with a linked clip and everything else that remembers
    /// where a file came from: a cover picked from disk, at two depths, a
    /// freeze, hidden library cards and hand-picked proxies.
    fn project_with_paths(root: &Path) -> PathBuf {
        use cutlass_model::{BinPath, COVER_FILE, Cover, FreezeInfo, MaterialDraft, VirtualStore};

        let private = root.join("Family-private");
        fs::create_dir_all(&private).unwrap();
        let linked = private.join("dive.mp4");
        fs::write(&linked, b"linked").unwrap();
        let stored = linked.to_string_lossy().into_owned();
        let picked = private.join("kids-2026.jpg").display().to_string();
        let path = project(root, true, Some(&linked));
        fs::write(path.join(COVER_FILE), b"cover").unwrap();
        let mut folder = Folder::read(&path).unwrap();
        folder.draft.cover = Some(Cover::Image {
            path: picked.clone(),
        });
        folder.draft.materials.videos[0].freeze = Some(FreezeInfo {
            source_material_id: "w".to_owned(),
            source_material_path: stored.clone(),
            reverse_material_path: "C:\\Family-private\\back.mp4".to_owned(),
            ..FreezeInfo::default()
        });
        let mut inner = Draft::empty("inner");
        inner.cover = Some(Cover::Image { path: picked });
        folder.draft.materials.drafts.push(MaterialDraft {
            id: "group".into(),
            draft: Some(Box::new(inner)),
            ..MaterialDraft::default()
        });
        folder.draft.tracks[0].segments.push(Segment::new(
            "g",
            "group",
            TimeRange::new(4_000_000, 1_000_000),
        ));
        let mut store = VirtualStore::default();
        store.paths.push(BinPath {
            id: "w".to_owned(),
            path: stored.clone(),
            is_hidden: true,
            ..BinPath::default()
        });
        folder.virtual_store = Some(store);
        let mut proxies = folder.proxies();
        proxies.side = Some(720);
        proxies.files.insert(stored, true);
        proxies
            .files
            .insert("Resources/beach.mp4".to_owned(), false);
        proxies
            .files
            .insert("/Volumes/Family-private/old.mp4".to_owned(), true);
        folder.set_proxies(&proxies);
        folder.save(&path).unwrap();
        path
    }

    #[test]
    fn a_template_says_nothing_of_where_its_authors_files_were() {
        use cutlass_model::{COVER_FILE, Cover};

        let temp = Temp::new();
        let project = project_with_paths(&temp.path);
        let before = files_under(&project);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Dive", "Travel").unwrap();
        for (file, bytes) in files_under(&template) {
            let text = String::from_utf8_lossy(&bytes);
            assert!(!text.contains("Family-private"), "{file:?}: {text}");
            assert!(!text.contains("kids-2026"), "{file:?}");
        }
        // The cover is still a picture, and each choice follows its file.
        let saved = Folder::read(&template).unwrap();
        assert_eq!(
            saved.draft.cover,
            Some(Cover::Image {
                path: COVER_FILE.to_owned()
            })
        );
        assert_eq!(fs::read(template.join(COVER_FILE)).unwrap(), b"cover");
        let freeze = saved.draft.materials.videos[0].freeze.as_ref().unwrap();
        assert_eq!(freeze.source_material_id, "w");
        assert_eq!(freeze.source_material_path, "Resources/dive.mp4");
        assert_eq!(freeze.reverse_material_path, "");
        let row = &saved.virtual_store.as_ref().unwrap().paths[0];
        assert_eq!(
            (row.path.as_str(), row.is_hidden),
            ("Resources/dive.mp4", true)
        );
        let proxies = saved.proxies();
        assert_eq!(proxies.side, Some(720));
        assert_eq!(
            proxies.files.into_iter().collect::<Vec<_>>(),
            [
                ("Resources/beach.mp4".to_owned(), false),
                ("Resources/dive.mp4".to_owned(), true)
            ]
        );
        // The project itself is as it was.
        assert_eq!(files_under(&project), before);
    }

    #[test]
    fn a_template_saved_with_its_authors_paths_is_shared_without_them() {
        let temp = Temp::new();
        let project = project_with_paths(&temp.path);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Dive", "Travel").unwrap();
        // As an earlier build left it.
        let old = Folder::read(&project).unwrap();
        let mut folder = Folder::read(&template).unwrap();
        folder.draft.cover.clone_from(&old.draft.cover);
        folder.set_proxies(&old.proxies());
        folder.save(&template).unwrap();
        let file = temp.path.join("Dive.cutlassb");
        crate::export_template(&template, &file).unwrap();
        let bytes = fs::read(&file).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains("Family-private"));
        assert!(!text.contains("kids-2026"));
        assert!(crate::install_bundle(&file, &temp.path.join("Elsewhere")).is_ok());
    }

    #[test]
    fn a_template_carries_no_media_it_does_not_play() {
        let temp = Temp::new();
        let project = project_with_unplayed(&temp.path);
        let before = files_under(&project);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Beach day", "Travel").unwrap();

        // What it plays is there, and it still fills as a template.
        assert_eq!(
            fs::read(template.join("Resources/beach.mp4")).unwrap(),
            b"sample"
        );
        let saved = Folder::read(&template).unwrap();
        let ids: Vec<&str> = saved
            .draft
            .materials
            .videos
            .iter()
            .map(|video| video.id.as_str())
            .collect();
        assert_eq!(ids, ["v"]);
        assert!(saved.draft.materials.audios.is_empty());
        assert_eq!(template_slots(&saved.draft).len(), 1);
        let rows: Vec<&str> = saved
            .virtual_store
            .as_ref()
            .unwrap()
            .paths
            .iter()
            .map(|row| row.id.as_str())
            .collect();
        assert_eq!(rows, ["v"]);

        // Nothing of the rest is anywhere in the folder: no file, no
        // bytes, and no name in a draft, a backup or the library.
        let files = files_under(&template);
        for needle in [
            "DELETED-BYTES",
            "NEVER-BYTES",
            "SOUND-BYTES",
            "private-deleted",
            "never-placed",
            "unused-sound",
        ] {
            assert!(!holds(&files, needle), "{needle} is in the template");
        }
        // The project keeps everything it had.
        assert_eq!(files_under(&project), before);
    }

    #[test]
    fn a_linked_file_no_clip_plays_is_not_copied_in_and_may_be_missing() {
        let temp = Temp::new();
        let path = project(&temp.path, true, None);
        let outside = temp.path.join("elsewhere-private.mp4");
        fs::write(&outside, b"OUTSIDE-BYTES").unwrap();
        let mut folder = Folder::read(&path).unwrap();
        for (id, file) in [
            ("far", outside.clone()),
            ("lost", temp.path.join("no-longer-there.mp4")),
        ] {
            let mut video = MaterialVideo::new(id);
            video.path = file.display().to_string();
            folder.draft.materials.videos.push(video);
        }
        folder.save(&path).unwrap();
        let root = temp.path.join("Templates");
        let template = save_as_template(&path, &root, "Linked", "").unwrap();
        let files = files_under(&template);
        assert!(!holds(&files, "OUTSIDE-BYTES"));
        assert!(!holds(&files, "elsewhere-private"));
        assert!(!holds(&files, "no-longer-there"));
        assert!(outside.is_file(), "the file outside is not touched");
    }

    #[test]
    fn media_another_material_or_a_compound_clip_names_stays_in_a_template() {
        use cutlass_model::{MaterialAudio, MaterialDraft};

        let temp = Temp::new();
        let path = project(&temp.path, true, None);
        fs::write(path.join("Resources/talk.m4a"), b"talk").unwrap();
        fs::write(path.join("Resources/inner.mp4"), b"inner").unwrap();
        fs::write(path.join("Resources/inner-unused.mp4"), b"INNER-UNUSED").unwrap();
        let mut folder = Folder::read(&path).unwrap();
        // A sound on the timeline that names the picture it came from,
        // which itself is on no clip.
        fs::write(path.join("Resources/picture.mp4"), b"picture").unwrap();
        let mut picture = MaterialVideo::new("picture");
        picture.path = "Resources/picture.mp4".to_owned();
        folder.draft.materials.videos.push(picture);
        let talk = MaterialAudio {
            id: "talk".into(),
            path: "Resources/talk.m4a".to_owned(),
            video_id: "picture".into(),
            ..MaterialAudio::default()
        };
        folder.draft.materials.audios.push(talk);
        folder.draft.tracks[0].segments.push(Segment::new(
            "talking",
            "talk",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        // A compound clip that plays one of its two files.
        let mut inner = Draft::empty("inner");
        for id in ["in", "in-unused"] {
            let mut video = MaterialVideo::new(id);
            video.path = format!("Resources/inner{}.mp4", id.trim_start_matches("in"));
            inner.materials.videos.push(video);
        }
        inner.tracks[0]
            .segments
            .push(Segment::new("i", "in", TimeRange::new(0, 1_000_000)));
        folder.draft.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(inner)),
            ..MaterialDraft::default()
        });
        folder.draft.tracks[0].segments.push(Segment::new(
            "nested",
            "nest",
            TimeRange::new(3_000_000, 1_000_000),
        ));
        folder.save(&path).unwrap();

        let root = temp.path.join("Templates");
        let template = save_as_template(&path, &root, "Kept", "").unwrap();
        for kept in ["beach.mp4", "talk.m4a", "picture.mp4", "inner.mp4"] {
            assert!(template.join("Resources").join(kept).is_file(), "{kept}");
        }
        assert!(!template.join("Resources/inner-unused.mp4").exists());
        assert!(!holds(&files_under(&template), "INNER-UNUSED"));
        assert!(!holds(&files_under(&template), "inner-unused"));
    }

    /// Put into the draft of the folder at `path` what editing leaves
    /// behind without a clip: a compound clip deleted from the timeline,
    /// whose record stays with the clip inside it, here over a file in
    /// the project and one linked from `outside`; a compound that is
    /// played, holding one that is not; and a video with the sound taken
    /// from it, both clips deleted.
    fn leave_dead_materials(path: &Path, outside: &Path) {
        use cutlass_model::{MaterialAudio, MaterialDraft};

        let resources = path.join("Resources");
        fs::write(resources.join("private-b.mp4"), b"COMPOUND-BYTES").unwrap();
        fs::write(resources.join("private-deep.mp4"), b"DEEP-BYTES").unwrap();
        fs::write(resources.join("private-a.mp4"), b"SOUNDED-BYTES").unwrap();
        fs::write(resources.join("played-inside.mp4"), b"inside").unwrap();
        let compound = |id: &str, clips: &[(&str, String)]| {
            // As making a compound clip writes it: the draft inside has
            // the material's id, which the material holds twice itself.
            let mut inner = Draft::empty(id);
            for (place, (material, file)) in clips.iter().enumerate() {
                let mut video = MaterialVideo::new(*material);
                video.path.clone_from(file);
                inner.materials.videos.push(video);
                inner.tracks[0].segments.push(Segment::new(
                    format!("{id}-{place}"),
                    *material,
                    TimeRange::new(0, 1_000_000),
                ));
            }
            MaterialDraft::compound(id.into(), "Compound clip", inner)
        };
        let mut folder = Folder::read(path).unwrap();
        let draft = &mut folder.draft;
        // The deleted compound: its material stays at both depths.
        let files = [
            ("m-private-b", "Resources/private-b.mp4".to_owned()),
            ("m-outside", outside.display().to_string()),
        ];
        for (id, file) in &files {
            let mut video = MaterialVideo::new(*id);
            video.path.clone_from(file);
            draft.materials.videos.push(video);
        }
        draft.materials.drafts.push(compound("cmp-dead", &files));
        // A played compound that holds a deleted one.
        let mut played = compound(
            "cmp-played",
            &[("m-inside", "Resources/played-inside.mp4".to_owned())],
        );
        played
            .draft
            .as_mut()
            .unwrap()
            .materials
            .drafts
            .push(compound(
                "cmp-deep",
                &[("m-deep", "Resources/private-deep.mp4".to_owned())],
            ));
        draft.materials.drafts.push(played);
        draft.tracks[0].segments.push(Segment::new(
            "nested",
            "cmp-played",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        // A video and the sound taken from it, which names it.
        let mut sounded = MaterialVideo::new("m-private-a");
        sounded.path = "Resources/private-a.mp4".to_owned();
        draft.materials.videos.push(sounded);
        draft.materials.audios.push(MaterialAudio {
            id: "m-private-a-sound".into(),
            path: "Resources/private-a.mp4".to_owned(),
            kind: "video_original_sound".to_owned(),
            video_id: "m-private-a".into(),
            ..MaterialAudio::default()
        });
        folder.save(path).unwrap();
    }

    const DEAD: [&str; 12] = [
        "COMPOUND-BYTES",
        "DEEP-BYTES",
        "SOUNDED-BYTES",
        "OUTSIDE-BYTES",
        "private-b",
        "private-deep",
        "private-a",
        "elsewhere-private",
        "cmp-dead",
        "cmp-deep",
        "m-outside",
        "m-private-a-sound",
    ];

    #[test]
    fn media_only_a_deleted_compound_clip_or_a_deleted_sound_names_is_left_out() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let outside = temp.path.join("elsewhere-private.mp4");
        fs::write(&outside, b"OUTSIDE-BYTES").unwrap();
        leave_dead_materials(&project, &outside);
        let before = files_under(&project);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Beach day", "Travel").unwrap();

        // Nothing of it is in the saved template: no file, no bytes and
        // no name in a draft, a backup or the library.
        let files = files_under(&template);
        for needle in DEAD {
            assert!(!holds(&files, needle), "{needle} is in the template");
        }
        // What is played is there, the compound on the timeline too.
        let saved = Folder::read(&template).unwrap();
        let compounds: Vec<&str> = saved
            .draft
            .materials
            .drafts
            .iter()
            .map(|compound| compound.id.as_str())
            .collect();
        assert_eq!(compounds, ["cmp-played"]);
        assert_eq!(
            fs::read(template.join("Resources/played-inside.mp4")).unwrap(),
            b"inside"
        );
        assert_eq!(
            fs::read(template.join("Resources/beach.mp4")).unwrap(),
            b"sample"
        );
        assert_eq!(template_slots(&saved.draft).len(), 1);
        assert_eq!(files_under(&project), before, "the project is as it was");
        assert!(outside.is_file());

        // Nor is it in the file handed to other people.
        let file = temp.path.join("Beach day.cutlassb");
        crate::export_template(&template, &file).unwrap();
        let bytes = fs::read(&file).unwrap();
        let shared = [("bundle".to_owned(), bytes)];
        for needle in DEAD {
            assert!(!holds(&shared, needle), "{needle} is in the shared file");
        }
        assert!(holds(&shared, "played-inside"));
    }

    /// Put into the project at `path` what deleting clips inside a
    /// compound clip that is still played leaves: making the compound
    /// copies the materials of its clips into the draft inside and keeps
    /// the project's own records under the same ids, and a clip deleted
    /// inside leaves both. Here a video in the project, one linked from
    /// `outside` and a sound, each deleted inside a compound that still
    /// plays another clip, that compound put inside a second one, and two
    /// records of one id that no clip plays.
    fn delete_inside_played_compounds(path: &Path, outside: &Path) {
        use cutlass_model::{MaterialAudio, MaterialDraft};

        let resources = path.join("Resources");
        fs::write(resources.join("kept-a.mp4"), b"KEPT-A").unwrap();
        fs::write(resources.join("private-b.mp4"), b"INSIDE-BYTES").unwrap();
        fs::write(resources.join("private-song.m4a"), b"SONG-BYTES").unwrap();
        fs::write(resources.join("private-twin.mp4"), b"TWIN-BYTES").unwrap();
        let mut folder = Folder::read(path).unwrap();
        let draft = &mut folder.draft;
        let files = [
            ("ma", "Resources/kept-a.mp4".to_owned()),
            ("mb", "Resources/private-b.mp4".to_owned()),
            ("mo", outside.display().to_string()),
        ];
        for (id, file) in &files {
            let mut video = MaterialVideo::new(*id);
            video.path.clone_from(file);
            draft.materials.videos.push(video);
        }
        draft.materials.audios.push(MaterialAudio {
            id: "ms".into(),
            path: "Resources/private-song.m4a".to_owned(),
            ..MaterialAudio::default()
        });
        // As making a compound of the four clips leaves it: the inside is
        // the project's draft with the materials its clips play.
        let mut inside = draft.clone();
        inside.id = "cmp".into();
        inside
            .materials
            .videos
            .retain(|video| video.id.as_str() != "v");
        inside.tracks[0].segments.clear();
        // Three of the clips were deleted inside since; one still plays.
        inside.tracks[0]
            .segments
            .push(Segment::new("clip-a", "ma", TimeRange::new(0, 1_000_000)));
        // The compound was then put inside a second one, which copies it
        // with its materials and leaves the first where it was.
        let mut around = draft.clone();
        around.id = "around".into();
        around
            .materials
            .videos
            .retain(|video| video.id.as_str() != "v");
        around.tracks[0].segments.clear();
        around.tracks[0]
            .segments
            .push(Segment::new("in", "cmp", TimeRange::new(0, 1_000_000)));
        around.materials.drafts.push(MaterialDraft::compound(
            "cmp".into(),
            "Compound clip",
            inside.clone(),
        ));
        draft.materials.drafts.push(MaterialDraft::compound(
            "cmp".into(),
            "Compound clip",
            inside,
        ));
        draft.materials.drafts.push(MaterialDraft::compound(
            "around".into(),
            "Compound clip",
            around,
        ));
        draft.tracks[0].segments.push(Segment::new(
            "nested",
            "around",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        // Two records under one id, as a hand-made or merged draft has.
        for _ in 0..2 {
            let mut twin = MaterialVideo::new("twin");
            twin.path = "Resources/private-twin.mp4".to_owned();
            draft.materials.videos.push(twin);
        }
        folder.save(path).unwrap();
    }

    const DELETED_INSIDE: [&str; 10] = [
        "INSIDE-BYTES",
        "SONG-BYTES",
        "OUTSIDE-BYTES",
        "TWIN-BYTES",
        "private-b",
        "private-song",
        "private-twin",
        "elsewhere-private",
        "\"mb\"",
        "\"ms\"",
    ];

    #[test]
    fn media_whose_clip_was_deleted_inside_a_played_compound_clip_is_left_out() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let outside = temp.path.join("elsewhere-private.mp4");
        fs::write(&outside, b"OUTSIDE-BYTES").unwrap();
        delete_inside_played_compounds(&project, &outside);
        let before = files_under(&project);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Beach day", "Travel").unwrap();

        let files = files_under(&template);
        for needle in DELETED_INSIDE {
            assert!(!holds(&files, needle), "{needle} is in the template");
        }
        // What a clip still plays is there, at both depths, with the
        // compound around it; the stale copy of the compound is not.
        let saved = Folder::read(&template).unwrap();
        let compounds: Vec<&str> = saved
            .draft
            .materials
            .drafts
            .iter()
            .map(|compound| compound.id.as_str())
            .collect();
        assert_eq!(compounds, ["around"]);
        let around = saved.draft.materials.drafts[0].draft.as_deref().unwrap();
        let inner = around.materials.drafts[0].draft.as_deref().unwrap();
        assert_eq!(inner.materials.videos.len(), 1);
        assert_eq!(inner.materials.videos[0].id.as_str(), "ma");
        assert!(around.materials.videos.is_empty());
        assert_eq!(
            fs::read(template.join("Resources/kept-a.mp4")).unwrap(),
            b"KEPT-A"
        );
        assert_eq!(template_slots(&saved.draft).len(), 1);
        assert_eq!(files_under(&project), before, "the project is as it was");
        assert!(outside.is_file());

        // Nor is it in the file handed to other people.
        let file = temp.path.join("Beach day.cutlassb");
        crate::export_template(&template, &file).unwrap();
        let shared = [("bundle".to_owned(), fs::read(&file).unwrap())];
        for needle in DELETED_INSIDE {
            assert!(!holds(&shared, needle), "{needle} is in the shared file");
        }
        assert!(holds(&shared, "KEPT-A"));
    }

    #[test]
    fn a_template_saved_with_a_clip_deleted_inside_a_compound_is_shared_without_it() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Beach day", "Travel").unwrap();
        // As a build that kept such media left the template's folder.
        let carried = template.join("Resources/elsewhere-private.mp4");
        fs::write(&carried, b"OUTSIDE-BYTES").unwrap();
        delete_inside_played_compounds(&template, Path::new("Resources/elsewhere-private.mp4"));
        let before = files_under(&template);
        let file = temp.path.join("Beach day.cutlassb");
        crate::export_template(&template, &file).unwrap();
        let shared = [("bundle".to_owned(), fs::read(&file).unwrap())];
        for needle in DELETED_INSIDE {
            assert!(!holds(&shared, needle), "{needle} is in the shared file");
        }
        assert!(holds(&shared, "KEPT-A"));
        assert_eq!(files_under(&template), before, "the template is as it was");
        assert!(crate::install_bundle(&file, &temp.path.join("Elsewhere")).is_ok());
    }

    #[test]
    fn a_template_saved_with_a_deleted_compound_clip_is_shared_without_it() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Beach day", "Travel").unwrap();
        // As a build that kept such media left the template's folder. The
        // linked file was copied in then.
        let carried = template.join("Resources/elsewhere-private.mp4");
        fs::write(&carried, b"OUTSIDE-BYTES").unwrap();
        leave_dead_materials(&template, Path::new("Resources/elsewhere-private.mp4"));
        let before = files_under(&template);
        let file = temp.path.join("Beach day.cutlassb");
        crate::export_template(&template, &file).unwrap();
        let shared = [("bundle".to_owned(), fs::read(&file).unwrap())];
        for needle in DEAD {
            assert!(!holds(&shared, needle), "{needle} is in the shared file");
        }
        assert!(holds(&shared, "played-inside"));
        assert_eq!(files_under(&template), before, "the template is as it was");
        assert!(crate::install_bundle(&file, &temp.path.join("Elsewhere")).is_ok());
    }

    #[test]
    fn a_project_without_slots_or_a_name_is_refused_and_leaves_nothing() {
        let temp = Temp::new();
        let root = temp.path.join("Templates");
        let plain = project(&temp.path, false, None);
        assert!(matches!(
            save_as_template(&plain, &root, "Plain", ""),
            Err(StoreError::NoSlots)
        ));
        assert!(matches!(
            save_as_template(&plain, &root, "   ", ""),
            Err(StoreError::EmptyName)
        ));
        assert!(list_templates(&root).is_empty());
        assert!(fs::read_dir(&root).map_or(true, |mut entries| entries.next().is_none()));
    }

    #[test]
    fn a_linked_file_is_carried_into_the_template_and_a_missing_one_is_refused() {
        let temp = Temp::new();
        let outside = temp.path.join("elsewhere.mp4");
        fs::write(&outside, b"linked").unwrap();
        let project = project(&temp.path, true, Some(&outside));
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Linked", "").unwrap();
        let draft = Folder::read(&template).unwrap().draft;
        let linked = draft
            .materials
            .videos
            .iter()
            .find(|video| video.id.as_str() == "w")
            .unwrap();
        assert_eq!(linked.path, "Resources/elsewhere.mp4");
        assert_eq!(fs::read(template.join(&linked.path)).unwrap(), b"linked");

        fs::remove_file(&outside).unwrap();
        let refused = save_as_template(&project, &root, "Broken", "");
        assert!(matches!(refused, Err(StoreError::MissingMedia { path }) if path == outside));
        assert!(!root.join("Broken").exists());
    }

    /// A project whose slot clip plays backward from a file of its own
    /// outside the project, as the assistant's `set_reverse` with a path
    /// stores it, over a background picture that is outside too.
    fn project_with_backward_file(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let backward = root.join("elsewhere").join("beach.reversed.mov");
        let backdrop = root.join("elsewhere").join("wall.png");
        fs::create_dir_all(root.join("elsewhere")).unwrap();
        fs::write(&backward, b"backward").unwrap();
        fs::write(&backdrop, b"wall").unwrap();
        let path = project(root, true, None);
        let mut folder = Folder::read(&path).unwrap();
        folder.draft.materials.videos[0].reverse_path = backward.to_string_lossy().into_owned();
        folder.draft.tracks[0].segments[0].reverse = true;
        let canvas = cutlass_model::MaterialCanvas {
            id: "wall".into(),
            image: backdrop.to_string_lossy().into_owned(),
            ..Default::default()
        };
        folder.draft.materials.canvases.push(canvas);
        folder.draft.tracks[0].segments[0]
            .extra_material_refs
            .push("wall".into());
        folder.save(&path).unwrap();
        (path, backward, backdrop)
    }

    #[test]
    fn a_backward_file_and_a_background_are_carried_so_the_template_is_used_and_shared() {
        let temp = Temp::new();
        let (project, backward, backdrop) = project_with_backward_file(&temp.path);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Backward", "").unwrap();
        // The author's files are gone: the template plays its own copies.
        fs::remove_dir_all(temp.path.join("elsewhere")).unwrap();
        let saved = Folder::read(&template).unwrap().draft;
        assert!(plays_only_own_files(&saved));
        let video = &saved.materials.videos[0];
        assert_eq!(video.reverse_path, "Resources/beach.reversed.mov");
        assert_eq!(saved.materials.canvases[0].image, "Resources/wall.png");
        assert_eq!(
            fs::read(template.join(&video.reverse_path)).unwrap(),
            b"backward"
        );
        assert_eq!(
            fs::read(template.join("Resources/wall.png")).unwrap(),
            b"wall"
        );
        assert!(saved.tracks[0].segments[0].reverse);
        let text = files_under(&template);
        for place in [&backward, &backdrop] {
            assert!(
                !holds(&text, &place.to_string_lossy()),
                "{}",
                place.display()
            );
        }

        // Used in a project, the copies come along under the same names.
        let target = temp.path.join("Other");
        fs::create_dir_all(&target).unwrap();
        let inside = template_inside(&template, &target).unwrap();
        let video = &inside.draft.materials.videos[0];
        assert_eq!(video.path, "Resources/beach.mp4");
        assert_eq!(video.reverse_path, "Resources/beach.reversed.mov");
        assert_eq!(
            inside.draft.materials.canvases[0].image,
            "Resources/wall.png"
        );
        assert_eq!(
            fs::read(target.join(&video.reverse_path)).unwrap(),
            b"backward"
        );
        assert_eq!(
            fs::read(target.join("Resources/wall.png")).unwrap(),
            b"wall"
        );
        assert_eq!(inside.copied.len(), 3);
        let used = use_template(&template, &temp.path.join("Projects")).unwrap();
        assert_eq!(
            fs::read(used.join("Resources/beach.reversed.mov")).unwrap(),
            b"backward"
        );

        // Shared and installed, it is used again with every file.
        let bundle = temp.path.join("Backward.cutlasstemplate");
        crate::export_template(&template, &bundle).unwrap();
        let installed = crate::install_bundle(&bundle, &temp.path.join("Theirs")).unwrap();
        let theirs = Folder::read(&installed).unwrap().draft;
        assert_eq!(theirs.materials.videos[0].reverse_path, video.reverse_path);
        assert_eq!(
            fs::read(installed.join("Resources/beach.reversed.mov")).unwrap(),
            b"backward"
        );
        assert_eq!(
            fs::read(installed.join("Resources/wall.png")).unwrap(),
            b"wall"
        );
        use_template(&installed, &temp.path.join("Their projects")).unwrap();
    }

    #[test]
    fn a_file_a_kept_clip_plays_backward_stays_when_unplayed_media_names_it_too() {
        let temp = Temp::new();
        let path = project(&temp.path, true, None);
        fs::write(path.join("Resources").join("back.mov"), b"backward").unwrap();
        let mut folder = Folder::read(&path).unwrap();
        folder.draft.materials.videos[0].reverse_path = "Resources/back.mov".to_owned();
        folder.draft.tracks[0].segments[0].reverse = true;
        // The same file was imported on its own and never placed.
        let mut spare = MaterialVideo::new("spare");
        spare.kind = MetaType::Video.as_str().to_owned();
        spare.path = "Resources/back.mov".to_owned();
        folder.draft.materials.videos.push(spare);
        folder.save(&path).unwrap();
        let template = save_as_template(&path, &temp.path.join("Templates"), "Kept", "").unwrap();
        let saved = Folder::read(&template).unwrap().draft;
        assert_eq!(saved.materials.videos.len(), 1);
        assert_eq!(
            fs::read(template.join(&saved.materials.videos[0].reverse_path)).unwrap(),
            b"backward"
        );
        use_template(&template, &temp.path.join("Projects")).unwrap();
    }

    #[test]
    fn a_backward_file_that_cannot_be_carried_is_refused_and_a_lost_background_forgotten() {
        let temp = Temp::new();
        let (project, backward, backdrop) = project_with_backward_file(&temp.path);
        let root = temp.path.join("Templates");
        // A background that is not there draws nothing in the project, so
        // the template is saved without it, and is used.
        fs::remove_file(&backdrop).unwrap();
        let template = save_as_template(&project, &root, "No wall", "").unwrap();
        let saved = Folder::read(&template).unwrap().draft;
        assert_eq!(saved.materials.canvases[0].image, "");
        assert!(plays_only_own_files(&saved));
        use_template(&template, &temp.path.join("Projects")).unwrap();
        // So is one a template names in its own folder without holding it.
        let mut held = Folder::read(&template).unwrap();
        held.draft.materials.canvases[0].album_image = "Resources/gone.png".to_owned();
        held.save(&template).unwrap();
        let target = temp.path.join("Other");
        fs::create_dir_all(&target).unwrap();
        let inside = template_inside(&template, &target).unwrap();
        assert_eq!(inside.draft.materials.canvases[0].album_image, "");

        // A clip cannot play without its backward file: named and refused,
        // missing or on another system's disk, with nothing left behind.
        fs::remove_file(&backward).unwrap();
        let refused = save_as_template(&project, &root, "Broken", "");
        assert!(matches!(refused, Err(StoreError::MissingMedia { path }) if path == backward));
        assert!(!root.join("Broken").exists());
        for elsewhere in [
            "C:\\clips\\a.reversed.mov",
            "\\\\server\\share\\a.mov",
            "../a.mov",
        ] {
            let mut folder = Folder::read(&project).unwrap();
            folder.draft.materials.videos[0].reverse_path = elsewhere.to_owned();
            folder.save(&project).unwrap();
            let refused = save_as_template(&project, &root, "Broken", "");
            assert!(
                matches!(&refused, Err(StoreError::MissingMedia { path }) if path == Path::new(elsewhere)),
                "{elsewhere}: {refused:?}"
            );
            assert!(!root.join("Broken").exists());
        }
    }

    #[test]
    fn files_inside_a_compound_clip_are_carried_both_ways() {
        let temp = Temp::new();
        let outside = temp.path.join("nested.mp4");
        fs::write(&outside, b"nested").unwrap();
        let path = project(&temp.path, true, None);
        let mut folder = Folder::read(&path).unwrap();
        let mut inner = Draft::empty("inner");
        let mut video = MaterialVideo::new("n");
        video.kind = MetaType::Video.as_str().to_owned();
        video.path = outside.to_string_lossy().into_owned();
        inner.materials.videos.push(video);
        inner.tracks[0]
            .segments
            .push(Segment::new("n1", "n", TimeRange::new(0, 1_000_000)));
        folder
            .draft
            .materials
            .drafts
            .push(cutlass_model::MaterialDraft::compound(
                "compound".into(),
                "Inner",
                inner,
            ));
        folder.draft.tracks[0].segments.push(Segment::new(
            "c",
            "compound",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        folder.save(&path).unwrap();
        let root = temp.path.join("Templates");
        let template = save_as_template(&path, &root, "Nested", "").unwrap();
        fs::remove_file(&outside).unwrap();
        let nested_path = |draft: &Draft| {
            draft.materials.drafts[0]
                .draft
                .as_ref()
                .unwrap()
                .materials
                .videos[0]
                .path
                .clone()
        };
        let saved = Folder::read(&template).unwrap().draft;
        assert_eq!(nested_path(&saved), "Resources/nested.mp4");
        assert_eq!(
            fs::read(template.join("Resources/nested.mp4")).unwrap(),
            b"nested"
        );
        // Read for another project, the nested file is copied there too.
        let other = temp.path.join("Other");
        fs::create_dir_all(&other).unwrap();
        let inside = template_inside(&template, &other).unwrap();
        let stored = nested_path(&inside.draft);
        assert_eq!(fs::read(other.join(&stored)).unwrap(), b"nested");
    }

    #[test]
    fn the_rules_and_what_a_template_asks_for_are_kept() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let rules = TemplateRules {
            flexible: true,
            freezes_follow: false,
            tracks_follow: true,
        };
        let template = save_as_template_with(
            &project,
            &root,
            &TemplateSave {
                name: "Ruled".to_owned(),
                category: String::new(),
                rules,
                sound: Some(false),
                cover: Micros(500_000),
            },
        )
        .unwrap();
        let listed = listed_template(&template).unwrap();
        assert_eq!(listed.cover, Micros(500_000).min(listed.duration));
        assert_eq!(listed.slots, 1);
        assert_eq!(listed.summary.videos, 1);
        assert_eq!(listed.summary.kinds(), ["video"]);
        let inside = template_inside(&template, &temp.path.join("Other")).unwrap();
        assert_eq!(inside.rules, rules);
        assert!(matches!(
            inside.draft.tracks[0].segments[0].template_mark,
            Some(TemplateMark::Slot { muted: true, .. })
        ));
        // A new project from it keeps the rules on its template clip.
        let made = use_template(&template, &temp.path.join("Projects")).unwrap();
        let draft = Folder::read(&made).unwrap().draft;
        assert_eq!(draft.materials.drafts[0].template_rules, rules);
    }

    #[test]
    fn a_name_windows_refuses_is_changed_for_the_folder_and_the_files() {
        let temp = Temp::new();
        for (name, folder) in [("Intro.", "Intro"), ("CON", "CON-"), ("...", "Template")] {
            let made = super::new_folder(&temp.path, name).unwrap();
            assert_eq!(made, temp.path.join(folder));
        }
        for (name, file) in [("What?.mp4", "What-.mp4"), ("NUL.mov", "NUL-.mov")] {
            assert_eq!(super::free_file(&temp.path, name), temp.path.join(file));
        }
        fs::write(temp.path.join("What-.mp4"), b"x").unwrap();
        assert_eq!(
            super::free_file(&temp.path, "What?.mp4"),
            temp.path.join("What- 2.mp4")
        );
    }

    #[test]
    fn a_name_that_names_a_path_stays_inside_the_root() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "../../escape/me", "").unwrap();
        assert_eq!(template.parent(), Some(root.as_path()));
        let again = save_as_template(&project, &root, "../../escape/me", "").unwrap();
        assert_ne!(again, template);
        assert_eq!(again.parent(), Some(root.as_path()));
    }

    #[test]
    fn using_a_template_makes_a_project_with_one_closed_template_clip() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Beach day", "").unwrap();
        let projects = temp.path.join("Projects");
        let first = use_template(&template, &projects).unwrap();
        let second = use_template(&template, &projects).unwrap();
        assert_ne!(first, second);
        for made in [&first, &second] {
            assert!(!made.join(TEMPLATE_FILE).exists());
            let draft = Folder::read(made).unwrap().draft;
            assert_eq!(draft.name, "Beach day");
            let clips: Vec<_> = draft.tracks.iter().flat_map(|t| &t.segments).collect();
            assert_eq!(clips.len(), 1, "only the template clip");
            assert_eq!(clips[0].target, TimeRange::new(0, 2_000_000));
            assert!(draft.materials.videos.is_empty());
            let (material, inside) = template_clip(&draft, &clips[0].id).unwrap();
            assert!(material.template);
            assert_eq!(template_slots(inside).len(), 1);
            assert_eq!(inside.materials.videos[0].path, "Resources/beach.mp4");
            assert!(made.join("Resources").join("beach.mp4").is_file());
        }
        assert!(listed_template(&template).is_some());
    }

    #[test]
    fn a_template_read_for_a_project_copies_its_files_beside_what_is_there() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "Beach day", "").unwrap();
        // The project already has a file of that name: the copy sits beside it.
        let inside = template_inside(&template, &project).unwrap();
        assert_eq!(inside.name, "Beach day");
        assert_eq!(
            inside.draft.materials.videos[0].path,
            "Resources/beach 2.mp4"
        );
        assert_eq!(
            inside.copied,
            [project.join("Resources").join("beach 2.mp4")]
        );
        assert!(inside.copied[0].is_file());
        // A template whose file is gone is refused and leaves nothing.
        fs::remove_file(template.join("Resources").join("beach.mp4")).unwrap();
        let other = temp.path.join("Other");
        fs::create_dir_all(&other).unwrap();
        assert!(matches!(
            template_inside(&template, &other),
            Err(StoreError::MissingMedia { .. })
        ));
        assert!(!other.join("Resources").join("beach.mp4").exists());
    }

    /// What was made for `Resources/beach.mp4` of the project at `project`
    /// and is kept there, in the order [`keep_made`] keeps it: the camera
    /// path Stabilize steadies it by, the subject Auto reframe follows, the
    /// faces Retouch found and the copy Remove flicker plays.
    fn made_in(project: &Path) -> [Option<String>; 4] {
        use crate::{find_enhanced, load_camera_path, load_faces, load_subject_path};

        let keys = made_keys(project);
        [
            load_camera_path(project, &keys.0).map(|path| format!("{path:?}")),
            load_subject_path(project, &keys.1).map(|path| format!("{path:?}")),
            load_faces(project, &keys.2).map(|faces| format!("{faces:?}")),
            find_enhanced(project, &keys.3, &TimeRange::new(0, 4_000_000))
                .map(|(copy, _)| fs::read_to_string(copy).unwrap()),
        ]
    }

    /// What each thing made for `Resources/beach.mp4` of the project at
    /// `project` is kept under.
    fn made_keys(
        project: &Path,
    ) -> (
        crate::StableKey,
        crate::ReframeKey,
        crate::FacesKey,
        crate::EnhanceKey,
    ) {
        let source = project.join("Resources").join("beach.mp4");
        let whole = TimeRange::new(0, 4_000_000);
        (
            crate::StableKey {
                source: source.clone(),
                start: whole.start,
                duration: whole.duration,
                rate: 30.0,
            },
            crate::ReframeKey {
                source: source.clone(),
                range: whole.clone(),
                model: "subject".into(),
                rate: 5.0,
            },
            crate::FacesKey {
                source: source.clone(),
                range: whole,
                model: "faces".into(),
                rate: 10.0,
            },
            crate::EnhanceKey {
                source,
                level: 0,
                denoise: 0,
                deflicker: 2,
                interpolate: 0,
                motion_blur: String::new(),
                model: "flicker".into(),
                rate: 30.0,
            },
        )
    }

    /// Keep in the project at `project` what [`made_in`] reads back.
    fn keep_made(project: &Path) {
        use cutlass_motion::{Face, FaceTrack, Move, Path as CameraPath, Seen, Subject};

        let keys = made_keys(project);
        let camera = CameraPath {
            width: 640,
            height: 360,
            rate: 30.0,
            moves: (0..8)
                .map(|n| Move {
                    dx: f64::from(n) * 0.5,
                    dy: -0.25,
                    turn: 0.001,
                    scale: 1.0,
                    confidence: 0.75,
                })
                .collect(),
        };
        crate::save_camera_path(project, &keys.0, &camera).unwrap();
        let subject = crate::SubjectPath {
            width: 640,
            height: 360,
            subjects: vec![Subject {
                x: 0.25,
                y: 0.5,
                weight: 0.75,
            }],
        };
        crate::save_subject_path(project, &keys.1, &subject).unwrap();
        let seen = Seen {
            x0: 0.25,
            y0: 0.25,
            x1: 0.5,
            y1: 0.75,
            score: 0.875,
            points: [
                (0.3125, 0.375),
                (0.4375, 0.375),
                (0.375, 0.5),
                (0.3125, 0.625),
                (0.4375, 0.625),
            ],
        };
        let faces = crate::ClipFaces {
            width: 640,
            height: 360,
            track: FaceTrack {
                samples: vec![vec![Face { id: 0, seen }]],
            },
        };
        crate::save_faces(project, &keys.2, &faces).unwrap();
        let copy = crate::enhanced_file(project, &keys.3, &TimeRange::new(0, 4_000_000)).unwrap();
        fs::write(copy, b"without flicker").unwrap();
    }

    #[test]
    fn a_project_made_from_a_template_keeps_stabilize_auto_reframe_and_remove_flicker() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        keep_made(&project);
        let made = made_in(&project);
        assert!(made.iter().all(Option::is_some), "kept in the project");
        let template =
            save_as_template(&project, &temp.path.join("Templates"), "Trip", "").unwrap();
        let used = use_template(&template, &temp.path.join("Projects")).unwrap();
        let [camera, subject, faces, copy] = made_in(&used);
        assert_eq!(camera, made[0], "Stabilize's camera path");
        assert_eq!(subject, made[1], "Auto reframe's subject");
        assert_eq!(faces, made[2], "Retouch's faces");
        assert_eq!(copy, made[3], "Remove flicker's copy");

        // Put in a project that is there, they come too, and are among
        // what a caller that does not place the template takes back out.
        let other = temp.path.join("Other");
        fs::create_dir_all(&other).unwrap();
        let inside = template_inside(&template, &other).unwrap();
        assert_eq!(made_in(&other), made);
        let copied: Vec<PathBuf> = inside
            .copied
            .iter()
            .map(|file| file.canonicalize().unwrap())
            .collect();
        let resources = other.canonicalize().unwrap().join("Resources");
        for (file, _) in files_under(&resources) {
            assert!(copied.contains(&resources.join(&file)), "{file}");
        }
    }

    /// The saved template with one more video material, used by no clip,
    /// whose file is `path`: what a template made by someone else can say.
    fn template_naming(temp: &Temp, path: &str) -> PathBuf {
        let project = project(&temp.path, true, None);
        let template =
            save_as_template(&project, &temp.path.join("Templates"), "Beach day", "").unwrap();
        let mut folder = Folder::read(&template).unwrap();
        let mut video = MaterialVideo::new("hidden");
        video.kind = MetaType::Video.as_str().to_owned();
        video.path = path.to_owned();
        folder.draft.materials.videos.push(video);
        folder.save(&template).unwrap();
        template
    }

    #[test]
    fn a_template_cannot_take_a_file_from_outside_its_own_folder() {
        let temp = Temp::new();
        let private = temp.path.join("private");
        fs::create_dir_all(&private).unwrap();
        let diary = private.join("diary.mov");
        fs::write(&diary, b"PRIVATE").unwrap();
        let absolute = diary.to_string_lossy().into_owned();
        // From Templates/Beach day, two steps up is the temporary folder.
        for path in [
            "../../private/diary.mov",
            "Resources/../../../private/diary.mov",
            absolute.as_str(),
        ] {
            let template = template_naming(&temp, path);
            let projects = temp.path.join("Projects");
            let refused = use_template(&template, &projects);
            assert!(
                matches!(&refused, Err(StoreError::Io { message, .. }) if message.contains("outside")),
                "{path}: {refused:?}"
            );
            assert_eq!(
                fs::read_dir(&projects).map_or(0, Iterator::count),
                0,
                "{path}: no project is left"
            );
            // Placed into a project that exists, it is refused too and
            // the project gains no file.
            let project = temp.path.join("Trip");
            let before = files_under(&project);
            assert!(template_inside(&template, &project).is_err(), "{path}");
            assert_eq!(files_under(&project), before, "{path}");
            assert!(
                files_under(&temp.path)
                    .iter()
                    .filter(|(_, bytes)| bytes == b"PRIVATE")
                    .count()
                    == 1,
                "{path}: the private file was copied"
            );
            fs::remove_dir_all(&template).unwrap();
        }
    }

    #[test]
    fn every_file_a_draft_plays_is_looked_at() {
        let server = r"\\203.0.113.9\share\a.mp4";
        let video = |path: &str, reverse: &str| {
            let mut draft = Draft::empty("d");
            let mut video = MaterialVideo::new("v");
            video.path = path.to_owned();
            video.reverse_path = reverse.to_owned();
            draft.materials.videos.push(video);
            draft
        };
        let own = video("Resources/a.mp4", "Resources/b.mp4");
        assert!(plays_only_own_files(&own));
        assert!(!plays_only_own_files(&video(server, "")));
        assert!(!plays_only_own_files(&video("Resources/a.mp4", server)));
        let mut backdrop = own.clone();
        backdrop
            .materials
            .canvases
            .push(cutlass_model::MaterialCanvas {
                image: server.to_owned(),
                ..cutlass_model::MaterialCanvas::default()
            });
        assert!(!plays_only_own_files(&backdrop));
        // Inside a compound clip as well.
        let mut outer = own;
        outer.materials.drafts.push(cutlass_model::MaterialDraft {
            draft: Some(Box::new(backdrop)),
            ..cutlass_model::MaterialDraft::default()
        });
        assert!(!plays_only_own_files(&outer));
    }

    #[test]
    fn a_used_template_forgets_where_its_freezes_came_from() {
        let temp = Temp::new();
        let template = template_naming(&temp, "Resources/beach.mp4");
        let mut folder = Folder::read(&template).unwrap();
        folder.draft.materials.videos[0].freeze = Some(cutlass_model::FreezeInfo {
            source_material_path: r"\\203.0.113.9\share\a.mp4".to_owned(),
            ..cutlass_model::FreezeInfo::default()
        });
        folder.save(&template).unwrap();
        let inside = template_inside(&template, &temp.path.join("Trip")).unwrap();
        let freeze = inside.draft.materials.videos[0].freeze.as_ref().unwrap();
        assert_eq!(freeze.source_material_path, "");
    }

    #[cfg(unix)]
    #[test]
    fn a_template_cannot_take_a_file_through_a_link() {
        let temp = Temp::new();
        let diary = temp.path.join("diary.mov");
        fs::write(&diary, b"PRIVATE").unwrap();
        let template = template_naming(&temp, "Resources/link.mov");
        std::os::unix::fs::symlink(&diary, template.join("Resources").join("link.mov")).unwrap();
        let project = temp.path.join("Trip");
        let before = files_under(&project);
        let refused = template_inside(&template, &project);
        assert!(
            matches!(&refused, Err(StoreError::Io { message, .. }) if message.contains("outside")),
            "{refused:?}"
        );
        assert_eq!(files_under(&project), before);
    }

    #[test]
    fn an_oversized_template_file_is_refused_and_the_template_kept() {
        let temp = Temp::new();
        let root = temp.path.join("templates");
        let project = project(&temp.path, true, None);
        let template = save_as_template(&project, &root, "Beach day", "Travel").unwrap();
        fs::File::create(template.join(TEMPLATE_FILE))
            .unwrap()
            .set_len(crate::json::MAX_FILE_BYTES + 1)
            .unwrap();
        assert!(listed_template(&template).is_none());
        let error = delete_template(&template).unwrap_err();
        assert!(
            matches!(
                error,
                StoreError::TooLarge { limit: crate::JsonLimit::File, ref path }
                    if path.ends_with(TEMPLATE_FILE)
            ),
            "{error}"
        );
        assert!(template.is_dir());
    }

    #[test]
    fn a_folder_that_is_not_a_template_is_not_listed_used_or_deleted() {
        let temp = Temp::new();
        let plain = project(&temp.path, true, None);
        assert!(listed_template(&plain).is_none());
        assert!(use_template(&plain, &temp.path.join("Projects")).is_err());
        assert!(delete_template(&plain).is_err());
        assert!(plain.is_dir());
        assert!(list_templates(&temp.path.join("missing")).is_empty());
    }

    #[test]
    fn a_newer_or_broken_template_file_is_skipped() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "T", "").unwrap();
        fs::write(
            template.join(TEMPLATE_FILE),
            br#"{"format_version": 99, "name": "T"}"#,
        )
        .unwrap();
        assert!(listed_template(&template).is_none());
        fs::write(template.join(TEMPLATE_FILE), b"{not json").unwrap();
        assert!(list_templates(&root).is_empty());
    }

    #[test]
    fn deleting_a_template_removes_its_folder() {
        let temp = Temp::new();
        let project = project(&temp.path, true, None);
        let root = temp.path.join("Templates");
        let template = save_as_template(&project, &root, "T", "").unwrap();
        delete_template(&template).unwrap();
        assert!(!template.exists());
        assert!(project.is_dir());
    }
}
