//! What Clear undo history takes out of a project with its steps.
//!
//! Media is copied into the project's `Resources` folder. A clip that is
//! deleted, or given another file, leaves its material in the draft and its
//! file in the folder, as an undo needs both. Once no step is left to undo,
//! nothing on a phone reaches them any more, so [`without_unplayed`] takes
//! their materials out of the draft, and [`remove_unnamed`] removes, once
//! that is saved, the files nothing in the project folder names.
//!
//! Only a material a phone brought in goes: one marked
//! [`crate::media::PHONE_COPY`], or copied from the phone's photo library.
//! The desktop also copies what it imports into `Resources`, and lists it
//! in its library whether a clip plays it or not; nothing in the draft
//! tells that from a deleted clip's media but the phone's mark, so media
//! without it stays, a phone's from before the mark was written too.
//!
//! A file is only removed when it sits directly in `Resources` and every
//! JSON file of the project was read and does not name it: a draft at any
//! depth, another timeline, its undo history, the library, a backup. The
//! folders inside `Resources` hold what was made from the footage and are
//! left alone. The names of the files removed are not given to new media
//! while the project stays open: the strip's pictures and waveforms are
//! kept by path until then, and would show the removed file's.
//!
//! The pictures kept for the cover, beside the draft, go the same way: each
//! pick keeps its own, as an undo draws it again.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use cutlass_model::VirtualStore;
use cutlass_session::Draft;
use serde_json::Value;

use crate::FfiError;
use crate::cover::COVER_SOURCE;

const RESOURCES: &str = "Resources";

/// How deep folders and compound clips are followed.
const MAX_DEPTH: usize = 64;

fn io(path: &Path, error: impl std::fmt::Display) -> FfiError {
    FfiError::Refused {
        reason: format!("{}: {error}", path.display()),
    }
}

/// `draft` without the video and sound materials a phone copied into the
/// project's `Resources` that nothing in it names, in the compound clips
/// inside it too. One the desktop's `library` shows as placed in a folder
/// stays, as it can be used from there, and so does every one a phone did
/// not bring in, which the desktop lists.
pub(crate) fn without_unplayed(
    draft: &Draft,
    library: Option<&VirtualStore>,
) -> Result<Draft, FfiError> {
    let mut listed = HashSet::new();
    if let Some(library) = library {
        let hidden: HashSet<&str> = library
            .paths
            .iter()
            .filter(|row| row.is_hidden)
            .map(|row| row.id.as_str())
            .collect();
        let rows = library.paths.iter().map(|row| row.id.as_str());
        let links = library.links.iter().map(|link| link.child_id.as_str());
        listed.extend(
            rows.chain(links)
                .filter(|id| !hidden.contains(id))
                .map(str::to_owned),
        );
    }
    let mut kept = draft.clone();
    prune(&mut kept, &listed, 0)?;
    Ok(kept)
}

fn prune(draft: &mut Draft, listed: &HashSet<String>, depth: usize) -> Result<(), FfiError> {
    if depth > MAX_DEPTH {
        return Ok(());
    }
    // This level alone: a compound clip's inside has ids of its own, which
    // may be the same words.
    let mut insides = Vec::new();
    for compound in &mut draft.materials.drafts {
        insides.push(compound.draft.take());
    }
    let level = serde_json::to_value(&*draft);
    for (compound, inside) in draft.materials.drafts.iter_mut().zip(insides) {
        compound.draft = inside;
    }
    let level = level.map_err(|error| FfiError::Refused {
        reason: error.to_string(),
    })?;
    let mut named = HashMap::new();
    count_strings(&level, &mut named);
    let materials = &mut draft.materials;
    materials.videos.retain(|video| {
        !in_resources(&video.path)
            || !(phone_copy(&video.rest) || !video.library_id.is_empty())
            || listed.contains(video.id.as_str())
            || is_named(video.id.as_str(), serde_json::to_value(video), &named)
    });
    materials.audios.retain(|audio| {
        !in_resources(&audio.path)
            || !phone_copy(&audio.rest)
            || listed.contains(audio.id.as_str())
            || is_named(audio.id.as_str(), serde_json::to_value(audio), &named)
    });
    for compound in &mut materials.drafts {
        if let Some(inside) = compound.draft.as_deref_mut() {
            prune(inside, listed, depth + 1)?;
        }
    }
    Ok(())
}

/// Whether a material with these further keys is a phone's copy.
fn phone_copy(rest: &serde_json::Map<String, Value>) -> bool {
    rest.get(crate::media::PHONE_COPY) == Some(&Value::Bool(true))
}

fn in_resources(path: &str) -> bool {
    slashed(path).starts_with("Resources/")
}

/// Whether `id` is written in its draft outside `material`, its own record:
/// by a clip, or by anything this build does not know that names it.
/// A record that did not read as JSON is kept.
fn is_named(id: &str, material: serde_json::Result<Value>, named: &HashMap<String, usize>) -> bool {
    let Ok(own) = material else { return true };
    let mut inside = HashMap::new();
    count_strings(&own, &mut inside);
    let count = |counts: &HashMap<String, usize>| counts.get(id).copied().unwrap_or(0);
    id.is_empty() || count(named) > count(&inside)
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

/// `path` with `/` between its parts.
fn slashed(path: &str) -> String {
    path.replace('\\', "/")
}

/// Remove the files directly in `Resources` of the saved project at `root`,
/// and the pictures kept for its cover, that none of its JSON files names,
/// but the `awaited` ones, which the phone is still writing. Answers the
/// files that went and their bytes. When a JSON file cannot be read nothing
/// is removed.
pub(crate) fn remove_unnamed(
    root: &Path,
    awaited: &HashSet<PathBuf>,
) -> Result<(Vec<PathBuf>, u64), FfiError> {
    let mut files = kept_covers(root)?;
    let resources = root.join(RESOURCES);
    // A link is not followed out of the project.
    if fs::symlink_metadata(&resources).is_ok_and(|meta| meta.is_dir()) {
        for entry in fs::read_dir(&resources).map_err(|error| io(&resources, error))? {
            files.push(entry.map_err(|error| io(&resources, error))?);
        }
    }
    if files.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let mut texts = Vec::new();
    named_in(root, root, &mut texts, 0)?;
    let named: Vec<String> = texts.iter().map(|text| text.to_lowercase()).collect();
    // As the disk spells them, when a draft spells one another way.
    let on_disk: HashSet<PathBuf> = texts
        .iter()
        .filter_map(|text| root.join(text).canonicalize().ok())
        .collect();
    let mut gone = (Vec::new(), 0_u64);
    for entry in files {
        let path = entry.path();
        let meta = entry.metadata().map_err(|error| io(&path, error))?;
        let name = entry.file_name();
        // A name that is not text cannot be looked for.
        let Some(name) = name.to_str() else { continue };
        if !meta.is_file() || name.starts_with('.') || awaited.contains(&path) {
            continue;
        }
        // A cover's picture is named by its whole path.
        let stored = if path.parent() == Some(root) {
            format!("/{name}").to_lowercase()
        } else {
            format!("{RESOURCES}/{name}").to_lowercase()
        };
        if named.iter().any(|text| text.contains(&stored))
            || path
                .canonicalize()
                .is_ok_and(|path| on_disk.contains(&path))
        {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => {
                gone.0.push(path);
                gone.1 = gone.1.saturating_add(meta.len());
            }
            Err(error) => cutlass_logger::warn!("a deleted clip's file stays: {error}"),
        }
    }
    Ok(gone)
}

/// The pictures kept for the cover in the project at `root`.
fn kept_covers(root: &Path) -> Result<Vec<fs::DirEntry>, FfiError> {
    let mut covers = Vec::new();
    for entry in fs::read_dir(root).map_err(|error| io(root, error))? {
        let entry = entry.map_err(|error| io(root, error))?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(COVER_SOURCE))
        {
            covers.push(entry);
        }
    }
    Ok(covers)
}

/// Every string naming something in `Resources` or a cover's picture, from
/// the JSON files and their backups under `folder`, outside `Resources`.
fn named_in(
    root: &Path,
    folder: &Path,
    named: &mut Vec<String>,
    depth: usize,
) -> Result<(), FfiError> {
    if depth > MAX_DEPTH {
        return Err(io(folder, "the folders go too deep"));
    }
    for entry in fs::read_dir(folder).map_err(|error| io(folder, error))? {
        let entry = entry.map_err(|error| io(folder, error))?;
        let path = entry.path();
        let kind = entry.file_type().map_err(|error| io(&path, error))?;
        if kind.is_dir() {
            if folder != root || entry.file_name() != RESOURCES {
                named_in(root, &path, named, depth + 1)?;
            }
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if name.ends_with(".json") || name.ends_with(".json.bak") {
            let bytes = fs::read(&path).map_err(|error| io(&path, error))?;
            let value = serde_json::from_slice(&bytes).map_err(|error| io(&path, error))?;
            let mut counts = HashMap::new();
            count_strings(&value, &mut counts);
            named.extend(
                counts
                    .into_keys()
                    .map(|text| slashed(&text))
                    .filter(|text| {
                        let text = text.to_lowercase();
                        text.contains("resources/") || text.contains(COVER_SOURCE)
                    }),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    use cutlass_session::SegmentId;

    use crate::PhoneHost;
    use crate::tests::{Roots, Temp, fixture, still};

    /// The files directly in the project's `Resources`.
    fn files(host: &PhoneHost) -> BTreeSet<String> {
        fs::read_dir(host.root().join("Resources"))
            .unwrap()
            .map(|entry| entry.unwrap())
            .filter(|entry| !entry.file_type().unwrap().is_dir())
            .map(|entry| entry.file_name().into_string().unwrap())
            .collect()
    }

    /// A photo called `name`, brought in and put at the end.
    fn add(host: &mut PhoneHost, temp: &Temp, name: &str) -> SegmentId {
        let source = temp.path.join(name);
        fs::copy(fixture("pattern.png"), &source).unwrap();
        let id = host.import_probed(&source, still(2_000_000)).unwrap();
        host.append(&id).unwrap()
    }

    fn set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    #[test]
    fn clearing_undo_removes_the_files_of_deleted_and_replaced_clips() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        add(&mut host, &temp, "kept.png");
        let deleted = add(&mut host, &temp, "deleted.png");
        let replaced = add(&mut host, &temp, "replaced.png");
        host.remove(&deleted).unwrap();
        let other = temp.path.join("other.png");
        fs::copy(fixture("pattern.png"), &other).unwrap();
        host.replace_file(&replaced, &other).unwrap();
        host.save().unwrap();
        // An undo still needs every one of them, after a reopen too.
        let all = set(&["deleted.png", "kept.png", "other.png", "replaced.png"]);
        assert_eq!(files(&host), all);
        drop(host);
        let mut host = roots.open();
        assert_eq!(files(&host), all);
        let clips = host.draft().tracks.clone();

        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&["kept.png", "other.png"]));
        assert_eq!(host.draft().tracks, clips);
        assert_eq!(host.can_undo_redo(), (false, false));
        drop(host);
        let host = roots.open();
        assert_eq!(host.draft().tracks, clips);
        assert_eq!(host.draft().materials.videos.len(), 2);
        assert!(host.report().is_empty());
    }

    #[test]
    fn a_file_played_twice_goes_with_its_last_clip() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let first = add(&mut host, &temp, "twice.png");
        let id = host.draft().materials.videos[0].id.as_str().to_owned();
        let second = host.append(&id).unwrap();
        host.remove(&first).unwrap();
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&["twice.png"]));
        host.remove(&second).unwrap();
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&[]));
    }

    #[test]
    fn clearing_inside_a_compound_clip_keeps_what_any_level_plays() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        add(&mut host, &temp, "outside.png");
        let a = add(&mut host, &temp, "inside.png");
        let b = add(&mut host, &temp, "gone.png");
        let compound = host.create_compound(&[a, b]).unwrap();
        host.clear_undo_history().unwrap();
        let all = set(&["gone.png", "inside.png", "outside.png"]);
        assert_eq!(files(&host), all);

        host.open_compound(&compound).unwrap();
        let last = host.draft().tracks[0].segments[1].id.clone();
        host.remove(&last).unwrap();
        host.clear_undo_history().unwrap();
        let left = set(&["inside.png", "outside.png"]);
        assert_eq!(files(&host), left);
        // Back is no step to the compound clip that still played it.
        assert_eq!(host.close_compound().unwrap(), compound);
        assert_eq!(host.can_undo_redo(), (false, false));
        host.open_compound(&compound).unwrap();
        assert_eq!(host.draft().tracks[0].segments.len(), 1);
        host.close_compound().unwrap();
        host.save().unwrap();
        assert_eq!(files(&host), left);
    }

    #[test]
    fn a_file_the_phone_is_still_writing_stays_and_one_left_behind_goes() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        // Written before the app was killed, and never imported.
        fs::write(host.root().join("Resources/killed.mov"), b"half").unwrap();
        let place = host.library_destination("arriving.png").unwrap();
        fs::copy(fixture("pattern.png"), &place).unwrap();
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&["arriving.png"]));
        host.import_in_place(&place, "lib-a").unwrap();
        // Imported and on no clip: nothing on a phone reaches it.
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&[]));
    }

    #[test]
    fn what_the_project_names_elsewhere_and_what_is_not_ours_stays() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = add(&mut host, &temp, "listed.png");
        let id = host.draft().materials.videos[0].id.as_str().to_owned();
        host.remove(&clip).unwrap();
        host.save().unwrap();
        drop(host);
        let root = roots.project().canonicalize().unwrap();
        // The desktop's library shows it, in a folder.
        let mut folder = cutlass_store::open(&root).unwrap().folder;
        folder.virtual_store = Some(cutlass_model::VirtualStore {
            links: vec![cutlass_model::BinLink {
                child_id: id,
                parent_id: "beach".to_owned(),
                ..Default::default()
            }],
            ..Default::default()
        });
        folder.save(&root).unwrap();
        let write = |path: &str| {
            let path = root.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"bytes").unwrap();
        };
        write("Resources/Named.mov");
        write("Resources/video_matte/a.mp4");
        write("elsewhere.mov");
        fs::write(
            root.join("common_attachment/more.json"),
            br#"{"uses":["Resources\\named.MOV"]}"#,
        )
        .unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("elsewhere.mov"), root.join("Resources/link.mov"))
            .unwrap();

        let mut host = roots.open();
        host.clear_undo_history().unwrap();
        let kept = files(&host);
        assert!(kept.contains("listed.png") && kept.contains("Named.mov"));
        assert!(!cfg!(unix) || kept.contains("link.mov"));
        assert!(host.root().join("Resources/video_matte/a.mp4").is_file());
        assert!(Path::new(&root).join("elsewhere.mov").is_file());
    }

    #[test]
    fn media_a_phone_did_not_bring_in_stays_though_nothing_plays_it() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = add(&mut host, &temp, "desktop.png");
        let from_photos = temp.path.join("photos.png");
        fs::copy(fixture("pattern.png"), &from_photos).unwrap();
        host.import_probed_from(&from_photos, still(2_000_000), "lib-b")
            .unwrap();
        add(&mut host, &temp, "played.png");
        host.remove(&clip).unwrap();
        host.save().unwrap();
        drop(host);
        // As the desktop writes what it imports: copied into Resources, in
        // its library with no folder, on no clip, and with no phone's mark.
        // The second is as a phone wrote it before the mark, from Photos.
        let root = roots.project().canonicalize().unwrap();
        let mut folder = cutlass_store::open(&root).unwrap().folder;
        for video in &mut folder.draft.materials.videos {
            assert_eq!(
                video.rest.remove(crate::media::PHONE_COPY),
                Some(serde_json::Value::Bool(true)),
                "a phone's import is not marked"
            );
        }
        let main = folder.project.main_timeline_id.clone();
        if let Some(timeline) = folder.timelines.get_mut(&main) {
            *timeline = folder.draft.clone();
        }
        folder.save(&root).unwrap();

        let mut host = roots.open();
        assert_eq!(host.draft().materials.videos.len(), 3);
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&["desktop.png", "played.png"]));
        let left: Vec<&str> = host
            .draft()
            .materials
            .videos
            .iter()
            .map(|video| video.path.as_str())
            .collect();
        assert_eq!(left, ["Resources/desktop.png", "Resources/played.png"]);
    }

    /// A video four seconds long, as the phone's own probe reports it.
    fn movie() -> crate::Probed {
        crate::Probed::Video {
            meta: cutlass_model::MetaType::Video,
            width: 16,
            height: 16,
            duration: 4_000_000,
            has_audio: false,
        }
    }

    #[test]
    fn speech_made_from_text_goes_with_its_deleted_clip() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        add(&mut host, &temp, "kept.png");
        let title = host
            .add_text("Hello", "", cutlass_session::Micros(0))
            .unwrap();
        let lines = host.speech_lines(&title);
        let made = temp.path.join("said.wav");
        crate::tests::tone(&made, 2);
        assert_eq!(host.land_speech(&lines, &[made]).unwrap(), 1);
        assert_eq!(files(&host), set(&["kept.png", "said.wav"]));
        let sound = host
            .draft()
            .tracks
            .iter()
            .filter(|track| track.kind == cutlass_model::TrackType::Audio)
            .flat_map(|track| &track.segments)
            .map(|segment| segment.id.clone())
            .next()
            .unwrap();
        // While its clip plays it, the sound stays.
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&["kept.png", "said.wav"]));
        host.remove(&sound).unwrap();
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&["kept.png"]));
        assert!(host.draft().materials.audios.is_empty());
        drop(host);
        assert!(roots.open().report().is_empty());
    }

    #[test]
    fn a_freeze_frames_picture_goes_with_its_deleted_still() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let source = temp.path.join("video.png");
        fs::copy(fixture("pattern.png"), &source).unwrap();
        let id = host.import_probed(&source, movie()).unwrap();
        let clip = host.append(&id).unwrap();
        let still = host
            .freeze(&clip, cutlass_session::Micros(2_000_000))
            .unwrap();
        let both = files(&host);
        assert_eq!(both.len(), 2, "{both:?}");
        assert!(both.iter().any(|name| name.starts_with("freeze-")));
        host.clear_undo_history().unwrap();
        assert_eq!(
            files(&host),
            both,
            "a still on the timeline keeps its picture"
        );
        host.remove(&still).unwrap();
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&["video.png"]));
        assert_eq!(host.draft().materials.videos.len(), 1);
    }

    #[test]
    fn the_still_a_template_fill_drew_goes_once_its_clip_is_taken_out() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let source = temp.path.join("sample.png");
        fs::copy(fixture("pattern.png"), &source).unwrap();
        let id = host.import_probed(&source, movie()).unwrap();
        let clip = host.append(&id).unwrap();
        host.freeze(&clip, cutlass_session::Micros(2_000_000))
            .unwrap();
        host.set_template_mark(&clip, crate::PhoneTemplateMark::Slot)
            .unwrap();
        host.save().unwrap();
        drop(host);
        // As a computer or an older phone made the template: no mark on
        // what it holds.
        let root = roots.project().canonicalize().unwrap();
        let mut folder = cutlass_store::open(&root).unwrap().folder;
        for video in &mut folder.draft.materials.videos {
            video.rest.remove(crate::media::PHONE_COPY);
        }
        let main = folder.project.main_timeline_id.clone();
        if let Some(timeline) = folder.timelines.get_mut(&main) {
            *timeline = folder.draft.clone();
        }
        folder.save(&root).unwrap();
        let template = crate::save_as_template(
            &temp.path.join("project"),
            &temp.path.join("templates"),
            "Mine",
            "",
        )
        .unwrap();
        let used = crate::use_template(&template, &temp.path.join("projects")).unwrap();
        let mut host = PhoneHost::open(
            &used,
            &temp.path.join("bundle"),
            &temp.path.join("cache"),
            0,
        )
        .unwrap();
        let clip = SegmentId::new("template-clip-1");
        let sample = files(&host);
        let photo = temp.path.join("mine.jpg");
        fs::copy(fixture("pattern.jpg"), &photo).unwrap();
        let reasons = host.fill_template_places(&clip, &[(0, photo)]).unwrap();
        assert!(reasons.is_empty(), "{reasons:?}");
        let filled: BTreeSet<String> = files(&host).difference(&sample).cloned().collect();
        assert_eq!(
            filled.len(),
            2,
            "the photo and the still drawn from it: {filled:?}"
        );
        let drawn = filled
            .iter()
            .find(|name| name.starts_with("freeze-"))
            .unwrap()
            .clone();
        // The still's clip inside the template is taken out.
        let (_, inside) = cutlass_model::template_clip(host.draft(), &clip).unwrap();
        let still = inside
            .materials
            .videos
            .iter()
            .find(|video| video.path.ends_with(&drawn))
            .unwrap();
        assert_eq!(
            still.rest.get(crate::media::PHONE_COPY),
            Some(&serde_json::Value::Bool(true)),
            "the drawn still is not marked as this phone's"
        );
        let held = inside
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.material_id == still.id)
            .unwrap()
            .id
            .clone();
        host.inside_edit(
            &clip,
            &[cutlass_session::Request::Remove { segment_id: held }],
        )
        .unwrap();
        host.clear_undo_history().unwrap();
        let now = files(&host);
        assert!(!now.contains(&drawn), "{drawn} is played by nothing");
        assert!(now.contains("mine.jpg"), "the place still plays its photo");
    }

    /// A second of sound as `tone` writes it, at a hundredth of its level.
    fn quiet_tone(path: &Path) {
        crate::tests::tone(path, 1);
        let mut bytes = fs::read(path).unwrap();
        for sample in bytes[44..].as_chunks_mut::<2>().0 {
            *sample = (i16::from_le_bytes(*sample) / 100).to_le_bytes();
        }
        fs::write(path, bytes).unwrap();
    }

    /// The levels of `clip`'s waveform, once its file is read.
    fn levels(host: &mut PhoneHost, clip: &SegmentId) -> Vec<f32> {
        let (end, size) = (cutlass_session::Micros(60_000_000), 100.0 / 1e6);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let waves = host.waves(cutlass_session::Micros(0), end, size);
            let wave = waves.into_iter().find(|wave| &wave.id == clip);
            match wave {
                Some(wave) if wave.ready => return wave.levels,
                _ if std::time::Instant::now() > deadline => panic!("no waveform"),
                _ => std::thread::sleep(std::time::Duration::from_millis(20)),
            }
        }
    }

    /// The names of the first picture tile of each clip, once drawn.
    fn tile_keys(host: &mut PhoneHost) -> Vec<String> {
        let (end, size) = (cutlass_session::Micros(60_000_000), 0.000_05);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let films = host.film(cutlass_session::Micros(0), end, size, 40.0);
            if films.iter().all(|film| film.tiles[0].ready) {
                return films
                    .into_iter()
                    .map(|film| film.tiles[0].key.clone())
                    .collect();
            }
            assert!(std::time::Instant::now() < deadline, "no tiles");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    #[test]
    fn new_media_with_a_cleared_files_name_shows_its_own_waveform_and_pictures() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        // Two files of one name, as every video edited in Photos has: a
        // loud sound and a photo, both drawn on the strip, then deleted.
        let loud = temp.path.join("take.wav");
        crate::tests::tone(&loud, 1);
        let sound = host.import(&loud).unwrap();
        let sound = host.append(&sound).unwrap();
        let photo = add(&mut host, &temp, "shot.png");
        let loud_levels = levels(&mut host, &sound);
        assert!(loud_levels.iter().all(|level| *level > 0.5));
        let old_tiles = tile_keys(&mut host);
        host.remove(&sound).unwrap();
        host.remove(&photo).unwrap();
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&[]));

        // Other files of those names come in while the project is open.
        fs::create_dir_all(temp.path.join("later")).unwrap();
        let quiet = temp.path.join("later/take.wav");
        quiet_tone(&quiet);
        let again = host.import(&quiet).unwrap();
        let again = host.append(&again).unwrap();
        let other = temp.path.join("later/shot.png");
        fs::copy(fixture("pattern.png"), &other).unwrap();
        let other = host.import_probed(&other, still(2_000_000)).unwrap();
        host.append(&other).unwrap();
        // Each is drawn from its own file, not from what the strip kept.
        let quiet_levels = levels(&mut host, &again);
        assert!(
            quiet_levels.iter().all(|level| *level < 0.1),
            "the deleted file's waveform is drawn: {quiet_levels:?}"
        );
        let new_tiles = tile_keys(&mut host);
        assert!(
            new_tiles.iter().all(|key| !old_tiles.contains(key)),
            "a deleted file's picture is drawn: {new_tiles:?}"
        );
        // Neither took a name the strip still keeps pictures or sound by.
        assert_eq!(files(&host), set(&["shot 2.png", "take 2.wav"]));
        // A file the phone writes itself is kept off those names too.
        let place = host.library_destination("take.wav").unwrap();
        assert!(
            place.ends_with("Resources/take 3.wav"),
            "{}",
            place.display()
        );

        // Closed and opened again nothing is kept by path, and the names
        // are free.
        host.save().unwrap();
        drop(host);
        let mut host = roots.open();
        let place = host.library_destination("take.wav").unwrap();
        assert!(place.ends_with("Resources/take.wav"), "{}", place.display());
    }

    #[test]
    fn nothing_goes_when_a_file_of_the_project_cannot_be_read() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = add(&mut host, &temp, "deleted.png");
        host.remove(&clip).unwrap();
        fs::create_dir_all(host.root().join("Timelines/other")).unwrap();
        let broken = host.root().join("Timelines/other/draft_info.json");
        fs::write(&broken, b"{ half").unwrap();
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&["deleted.png"]));
        fs::remove_file(broken).unwrap();
        host.clear_undo_history().unwrap();
        assert_eq!(files(&host), set(&[]));
    }
}
