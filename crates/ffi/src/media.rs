//! Import a file the phone picked, and add a library item to the end of its lane.
//!
//! The file is probed by `cutlass-probe`, the same way the desktop probes
//! before import. It is copied into the project's `Resources` folder and the
//! draft stores that relative path.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use cutlass_editor::{AppendLane, append_placement, material_span};
use cutlass_model::{
    MaterialAudio, MaterialId, MaterialVideo, MetaType, Segment, TimeRange, TrackType,
};
use cutlass_probe::Probed;
use cutlass_session::{Draft, ImportedMedium, Micros, Request, SegmentId, TrackId};

use crate::error::FfiError;
use crate::library_pick::ClipPart;

/// Why a phone does not take a 3D model.
const NO_MODELS: &str = "3D models can be added on the desktop";

/// What the file at `path` is, for every way a phone brings one in. A 3D
/// model is refused without being read: one can need more memory than a
/// phone has, and a phone has no controls for it.
pub(crate) fn probe(path: &Path) -> Result<Probed, FfiError> {
    let refused = |reason: String| FfiError::Refused { reason };
    if cutlass_probe::model_file(path).is_some() {
        return Err(refused(NO_MODELS.to_owned()));
    }
    cutlass_probe::probe(path).map_err(|error| refused(error.to_string()))
}

fn duration(probed: &Probed) -> i64 {
    match probed {
        Probed::Video { duration, .. }
        | Probed::Audio { duration }
        | Probed::Model { duration, .. } => *duration,
    }
}

/// The key a phone writes, as `true`, on each material whose file it
/// copied into the project. A phone keeps no library of what was brought
/// in, so once nothing plays such a material nothing there reaches it, and
/// Clear undo history takes it out with its file (see [`crate::leftover`]).
/// The desktop writes no such key: what it brings in is listed in its
/// library whether a clip plays it or not, and stays. Cutlass's own key,
/// kept by the store like any key it does not know.
pub(crate) const PHONE_COPY: &str = "phone_copy";

/// The import request for `probed`, stored at `path` inside the project,
/// marked as a phone's copy ([`PHONE_COPY`]).
pub(crate) fn imported(id: &str, path: String, probed: Probed) -> ImportedMedium {
    let phone_copy = || {
        let mut rest = serde_json::Map::new();
        rest.insert(PHONE_COPY.to_owned(), serde_json::Value::Bool(true));
        rest
    };
    match probed {
        // [`probe`] and [`check`] refuse one before it gets here.
        Probed::Model {
            width,
            height,
            duration,
            ..
        } => ImportedMedium::Video(Box::new(MaterialVideo {
            kind: MaterialVideo::MODEL.to_owned(),
            path,
            duration: Micros(duration),
            width,
            height,
            ..MaterialVideo::new(id)
        })),
        Probed::Video {
            meta,
            width,
            height,
            duration,
            has_audio,
        } => {
            let mut material = MaterialVideo::new(id);
            material.kind = meta.as_str().to_owned();
            material.path = path;
            material.duration = Micros(duration);
            material.width = width;
            material.height = height;
            material.note_sound(has_audio);
            material.rest = phone_copy();
            ImportedMedium::Video(Box::new(material))
        }
        Probed::Audio { duration } => ImportedMedium::Audio(Box::new(MaterialAudio {
            id: MaterialId::new(id),
            kind: MetaType::Music.as_str().to_owned(),
            path,
            duration: Micros(duration),
            rest: phone_copy(),
            ..MaterialAudio::default()
        })),
    }
}

/// Mark as a phone's copy ([`PHONE_COPY`]) every material in `requests`
/// whose file is one of `stored`, paths this phone has just written into
/// the project: the requests of a freeze, of speech made from text and of
/// a template's fill are built by the editor, which the desktop shares and
/// which therefore writes no mark. Without it the still or the sound would
/// stay in the project after its clip was deleted and the history cleared.
pub(crate) fn mark_copies(requests: &mut [Request], stored: &[&str]) {
    let mark = |path: &str, rest: &mut serde_json::Map<String, serde_json::Value>| {
        if stored.contains(&path) {
            rest.insert(PHONE_COPY.to_owned(), serde_json::Value::Bool(true));
        }
    };
    for request in requests {
        match request {
            Request::Import {
                medium: ImportedMedium::Video(video),
            } => mark(&video.path, &mut video.rest),
            Request::Import {
                medium: ImportedMedium::Audio(audio),
            } => mark(&audio.path, &mut audio.rest),
            Request::SetInside { inside, .. } => {
                for video in &mut inside.materials.videos {
                    mark(&video.path, &mut video.rest);
                }
                for audio in &mut inside.materials.audios {
                    mark(&audio.path, &mut audio.rest);
                }
            }
            _ => {}
        }
    }
}

/// `medium` remembering the phone library item it was copied from, last
/// changed there at `modified`, 0 when unknown; a sound, or an empty id, is
/// left as it is.
pub(crate) fn from_library(
    medium: ImportedMedium,
    library_id: &str,
    modified: i64,
) -> ImportedMedium {
    match medium {
        ImportedMedium::Video(mut video) if !library_id.is_empty() => {
            video.library_id = library_id.to_owned();
            video.library_modified = modified;
            ImportedMedium::Video(video)
        }
        other => other,
    }
}

/// Refuse a probe the draft cannot place.
pub(crate) fn check(probed: &Probed) -> Result<(), FfiError> {
    if matches!(probed, Probed::Model { .. }) {
        return Err(FfiError::Refused {
            reason: NO_MODELS.to_owned(),
        });
    }
    if duration(probed) <= 0 {
        return Err(FfiError::Refused {
            reason: "the media has no duration".to_owned(),
        });
    }
    if let Probed::Video { width, height, .. } = probed
        && (*width <= 0 || *height <= 0)
    {
        return Err(FfiError::Refused {
            reason: "the picture has no size".to_owned(),
        });
    }
    Ok(())
}

/// Copy `source` into `root/Resources` under a name not already taken.
/// Returns the stored relative path and the copy. A copy that fails part-way,
/// as on a full phone, is removed. `awaited` is as [`reserve_in`] takes it.
pub(crate) fn copy_in(
    root: &Path,
    source: &Path,
    awaited: &HashSet<PathBuf>,
) -> Result<(String, PathBuf), FfiError> {
    if !source.is_file() {
        return Err(FfiError::Refused {
            reason: format!("{} is not a file", source.display()),
        });
    }
    let name = source
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .ok_or_else(|| FfiError::Refused {
            reason: "the file has no name".to_owned(),
        })?;
    let (stored, destination) = free_slot(root, name, awaited)?;
    whole(&destination, std::fs::copy(source, &destination))?;
    Ok((stored, destination))
}

/// Write `bytes` into `root/Resources` as `name`, or a name beside it not
/// already taken. Returns the stored relative path and the file; one that
/// could not be written whole is removed. `awaited` is as [`reserve_in`]
/// takes it.
pub(crate) fn write_in(
    root: &Path,
    name: &str,
    bytes: &[u8],
    awaited: &HashSet<PathBuf>,
) -> Result<(String, PathBuf), FfiError> {
    let (stored, destination) = reserve_in(root, name, awaited)?;
    // One that is there after all is not ours to remove.
    let mut file = cutlass_files::create_new(&destination).map_err(|error| FfiError::Refused {
        reason: error.to_string(),
    })?;
    whole(&destination, std::io::Write::write_all(&mut file, bytes))?;
    Ok((stored, destination))
}

/// What writing the new file `destination` gave. A write that failed may
/// have left the bytes that fitted, which nothing refers to, so they go.
fn whole<T>(destination: &Path, written: std::io::Result<T>) -> Result<T, FfiError> {
    written.map_err(|error| {
        let _ = std::fs::remove_file(destination);
        FfiError::Refused {
            reason: error.to_string(),
        }
    })
}

/// A path in `root/Resources` for a new file called `name`, or a name
/// beside it not already taken, for the phone to write straight into.
/// Returns the stored relative path and the path; nothing is written.
/// `awaited` are the paths given out before, which are taken though no file
/// may be there yet.
pub(crate) fn reserve_in(
    root: &Path,
    name: &str,
    awaited: &HashSet<PathBuf>,
) -> Result<(String, PathBuf), FfiError> {
    if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
        return Err(FfiError::Refused {
            reason: "the file has no name".to_owned(),
        });
    }
    free_slot(root, name, awaited)
}

/// The stored relative path of `file` when it sits directly in
/// `root/Resources`, so it can be imported without a copy.
pub(crate) fn stored_in(root: &Path, file: &Path) -> Option<String> {
    let resources = root.join("Resources").canonicalize().ok()?;
    let file = file.canonicalize().ok()?;
    if file.parent()? != resources || !file.is_file() {
        return None;
    }
    Some(format!("Resources/{}", file.file_name()?.to_str()?))
}

/// The first of `name`, `stem 2.ext`, `stem 3.ext` and so on not taken in
/// `root/Resources`, which is made if missing, nor `awaited` there.
fn free_slot(
    root: &Path,
    name: &str,
    awaited: &HashSet<PathBuf>,
) -> Result<(String, PathBuf), FfiError> {
    let io = |error: std::io::Error| FfiError::Refused {
        reason: error.to_string(),
    };
    let resources = cutlass_files::folder_inside(root, "Resources").map_err(io)?;
    let (stem, extension) = match name.rsplit_once('.') {
        Some((stem, extension)) if !stem.is_empty() => (stem, Some(extension)),
        _ => (name, None),
    };
    let mut candidate = name.to_owned();
    let mut n = 1_u32;
    let taken = |path: PathBuf| cutlass_files::is_taken(&path) || awaited.contains(&path);
    while taken(resources.join(&candidate)) {
        n = n.saturating_add(1);
        candidate = match extension {
            Some(extension) => format!("{stem} {n}.{extension}"),
            None => format!("{stem} {n}"),
        };
    }
    let destination = resources.join(&candidate);
    Ok((format!("Resources/{candidate}"), destination))
}

/// The requests that add the whole of `material_id` at the end of its lane.
/// With `background`, a picture on main gets the blur or drawn background
/// the others have, as the last request.
pub(crate) fn append_requests(
    draft: &Draft,
    material_id: &str,
    part: Option<ClipPart>,
    background: bool,
) -> Result<(Vec<Request>, SegmentId), FfiError> {
    let (kind, whole) = material_span(draft, material_id).ok_or_else(|| FfiError::Refused {
        reason: "the media is not in the library".to_owned(),
    })?;
    let part = part_within(part, whole);
    let duration = part.length();
    if duration.0 <= 0 {
        return Err(FfiError::Refused {
            reason: "the media has no duration".to_owned(),
        });
    }
    let taken = ids(draft);
    let append = append_placement(draft, kind);
    let mut requests = Vec::new();
    let track_id = match append.lane {
        AppendLane::Track(track_id) => track_id,
        AppendLane::New(kind) => {
            let track_id = TrackId::new(fresh(&taken, "track"));
            requests.push(Request::InsertTrack {
                track_id: track_id.clone(),
                kind,
            });
            track_id
        }
    };
    let segment_id = SegmentId::new(fresh(&taken, "seg"));
    let mut segment = Segment::new(
        segment_id.clone(),
        material_id,
        TimeRange::new(append.start.0, duration.0),
    );
    segment.source_range = Some(TimeRange::new(part.start.0, duration.0));
    let on_main = draft.main_track().is_some_and(|main| main.id == track_id);
    requests.push(Request::Place {
        track_id,
        segment: Box::new(segment),
    });
    requests.extend(cutlass_session::follow_first_picture(draft, material_id));
    if on_main && background {
        requests.extend(crate::canvas::same_background(draft, &segment_id, &taken));
    }
    Ok((requests, segment_id))
}

/// `part` cut to a file `whole` long; the whole file for `None` or for a
/// part that keeps nothing of it.
pub(crate) fn part_within(part: Option<ClipPart>, whole: Micros) -> ClipPart {
    let all = ClipPart {
        start: Micros(0),
        end: whole,
    };
    let Some(part) = part else { return all };
    let end = Micros(part.end.0.min(whole.0));
    let start = Micros(part.start.0.max(0));
    if start.0 >= end.0 {
        all
    } else {
        ClipPart { start, end }
    }
}

/// Make the placed clip `segment_id` in `requests` play its file from
/// `start` on, keeping its length.
pub(crate) fn play_from(requests: &mut [Request], segment_id: &SegmentId, start: Micros) {
    for request in requests {
        if let Request::Place { segment, .. } = request
            && &segment.id == segment_id
            && let Some(source) = &mut segment.source_range
        {
            source.start = start;
        }
    }
}

/// Every track, segment, and material id in the draft.
/// New ids for `draft`: `prefix-1`, `prefix-2` and on, skipping every id
/// it already holds.
pub(crate) fn fresh_ids(draft: &Draft) -> impl FnMut(&str) -> String + use<> {
    let mut taken = ids(draft);
    let mut next = std::collections::HashMap::<String, u64>::new();
    move |prefix: &str| {
        let n = next.entry(prefix.to_owned()).or_insert(1);
        loop {
            let id = format!("{prefix}-{n}");
            *n += 1;
            if taken.insert(id.clone()) {
                return id;
            }
        }
    }
}

pub(crate) fn ids(draft: &Draft) -> HashSet<String> {
    let mut taken = HashSet::new();
    for track in &draft.tracks {
        taken.insert(track.id.as_str().to_owned());
        for segment in &track.segments {
            taken.insert(segment.id.as_str().to_owned());
        }
    }
    for video in &draft.materials.videos {
        taken.insert(video.id.as_str().to_owned());
    }
    for audio in &draft.materials.audios {
        taken.insert(audio.id.as_str().to_owned());
    }
    for text in &draft.materials.texts {
        taken.insert(text.id.as_str().to_owned());
    }
    for effect in &draft.materials.video_effects {
        taken.insert(effect.id.as_str().to_owned());
    }
    for effect in &draft.materials.effects {
        taken.insert(effect.id.as_str().to_owned());
    }
    for canvas in &draft.materials.canvases {
        taken.insert(canvas.id.as_str().to_owned());
    }
    taken
}

/// The first unlocked `kind` row with nothing between `at` and `at +
/// length`, else a new row id, then a new clip id, and every id now taken.
pub(crate) fn room(
    draft: &Draft,
    kind: TrackType,
    at: Micros,
    length: Micros,
) -> (TrackId, SegmentId, HashSet<String>) {
    let mut taken = ids(draft);
    let track_id = cutlass_editor::free_row(draft, kind, at, length)
        .unwrap_or_else(|| TrackId::new(fresh(&taken, "track")));
    taken.insert(track_id.as_str().to_owned());
    let segment_id = SegmentId::new(fresh(&taken, "seg"));
    taken.insert(segment_id.as_str().to_owned());
    (track_id, segment_id, taken)
}

/// A material id `prefix-N` no pool of `draft` holds: [`ids`] misses
/// some pools (the masks', the trackings'), so each is asked as well.
pub(crate) fn fresh_material(draft: &Draft, prefix: &str) -> MaterialId {
    let mut taken = ids(draft);
    loop {
        let id = fresh(&taken, prefix);
        if draft.materials.get(&id).is_none() {
            return MaterialId::new(id);
        }
        taken.insert(id);
    }
}

/// `prefix-N` for the first N not in `taken`.
pub(crate) fn fresh(taken: &HashSet<String>, prefix: &str) -> String {
    (1_u64..)
        .map(|n| format!("{prefix}-{n}"))
        .find(|id| !taken.contains(id))
        .unwrap_or_else(|| format!("{prefix}-0"))
}

#[cfg(test)]
mod tests {
    use super::{Probed, imported};
    #[cfg(unix)]
    use super::{copy_in, write_in};
    use cutlass_model::MetaType;
    use cutlass_session::ImportedMedium;

    fn movie(has_audio: bool) -> Probed {
        Probed::Video {
            meta: MetaType::Video,
            width: 16,
            height: 9,
            duration: 1_000_000,
            has_audio,
        }
    }

    #[cfg(unix)]
    #[test]
    fn nothing_is_written_through_a_link_in_the_project() {
        use std::fs;
        use std::os::unix::fs::symlink;
        let temp = std::env::temp_dir().join(format!("cutlass-ffi-links-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp);
        let (project, home) = (temp.join("project"), temp.join("home"));
        fs::create_dir_all(project.join("Resources")).unwrap();
        fs::create_dir_all(&home).unwrap();
        let photo = temp.join("photo.png");
        fs::write(&photo, b"photo").unwrap();
        // Links at nothing yet, at the names the files would take.
        for name in ["photo.png", "drawn.png"] {
            symlink(home.join(name), project.join("Resources").join(name)).unwrap();
        }
        let none = std::collections::HashSet::new();
        let (_, copy) = copy_in(&project, &photo, &none).unwrap();
        let (_, drawn) = write_in(&project, "drawn.png", b"drawn", &none).unwrap();
        assert_eq!(fs::read(copy).unwrap(), b"photo");
        assert_eq!(fs::read(drawn).unwrap(), b"drawn");
        // The whole folder a link out of the project.
        fs::remove_dir_all(project.join("Resources")).unwrap();
        symlink(&home, project.join("Resources")).unwrap();
        assert!(copy_in(&project, &photo, &none).is_err());
        assert!(write_in(&project, "drawn.png", b"drawn", &none).is_err());
        assert_eq!(fs::read_dir(&home).unwrap().count(), 0);
        fs::remove_dir_all(&temp).unwrap();
    }

    #[test]
    fn an_imported_movie_keeps_whether_it_has_sound() {
        for sound in [true, false] {
            let ImportedMedium::Video(material) =
                imported("m", "Resources/a.mp4".to_owned(), movie(sound))
            else {
                panic!("a movie imports as video");
            };
            assert_eq!((material.has_audio, material.no_sound), (sound, !sound));
        }
    }

    /// Every way in says where a model can be added, whatever the file is
    /// called and whether or not it is whole, and leaves nothing behind.
    #[test]
    fn a_phone_refuses_a_3d_model_and_says_where_one_can_be_added() {
        use crate::tests::{Roots, Temp, fixture};
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let picture = host.import(&fixture("pattern.png")).unwrap();
        host.append(&picture).unwrap();
        let clip = host.draft().tracks[0].segments[0].id.clone();
        let copies = |host: &crate::PhoneHost| {
            std::fs::read_dir(host.root().join("Resources"))
                .unwrap()
                .count()
        };
        let (before, revision) = (copies(&host), host.revision());
        let model = cutlass_glb::testing::triangle();
        for (name, bytes) in [
            ("robot.glb", model.bytes()),
            ("robot.mp4", model.bytes()),
            ("robot.gltf", model.apart().0),
            ("broken.GLB", b"not a model".to_vec()),
        ] {
            let source = temp.path.join(name);
            std::fs::write(&source, &bytes).unwrap();
            let placed = host.library_destination(name).unwrap();
            std::fs::write(&placed, &bytes).unwrap();
            let mut copied = Vec::new();
            let refusals = [
                host.import(&source).err(),
                host.import_from_library(&source, "item").err(),
                host.import_in_place(&placed, "item").err(),
                host.replace_file(&clip, &source).err(),
                host.import_sound_of(&source).err(),
                host.read_into(&clip, &source, &mut copied, &[]).err(),
            ];
            for refusal in refusals {
                let Some(crate::FfiError::Refused { reason }) = refusal else {
                    panic!("{name}: {refusal:?}");
                };
                assert_eq!(reason, "3D models can be added on the desktop", "{name}");
            }
            assert!(copied.is_empty());
            assert_eq!(copies(&host), before, "{name}");
        }
        assert_eq!(host.revision(), revision);
        assert_eq!(host.draft().materials.videos.len(), 1);
        // One that was read some other way is not placed either.
        let probed = Probed::Model {
            width: 1000,
            height: 1000,
            duration: 3_000_000,
            animations: Vec::new(),
        };
        assert!(super::check(&probed).is_err());
    }

    /// Set in the copy of this test that runs with little room for files.
    #[cfg(unix)]
    const CRAMPED: &str = "CUTLASS_TEST_CRAMPED";

    /// Runs itself again where no file may grow past 64 KiB, which stops a
    /// write part-way as a full phone does.
    #[cfg(unix)]
    #[test]
    fn a_file_that_does_not_fit_leaves_nothing_in_the_project() {
        use super::{copy_in, write_in};

        if let Some(root) = std::env::var_os(CRAMPED) {
            let root = std::path::PathBuf::from(root);
            let none = std::collections::HashSet::new();
            // A Mac copies by sharing the file's blocks, which always fits.
            if !cfg!(target_vendor = "apple") {
                assert!(copy_in(&root, &root.join("film.mp4"), &none).is_err());
            }
            assert!(write_in(&root, "freeze.png", &[7; 1 << 20], &none).is_err());
            let left = std::fs::read_dir(root.join("Resources")).unwrap();
            let left: Vec<_> = left.map(|entry| entry.unwrap().file_name()).collect();
            assert!(left.is_empty(), "left behind: {left:?}");
            return;
        }
        let temp = crate::tests::Temp::new();
        std::fs::write(temp.path.join("film.mp4"), vec![7; 1 << 20]).unwrap();
        // With the signal ignored, the write past the limit is an error.
        let run = std::process::Command::new("sh")
            .args(["-c", "trap '' XFSZ; ulimit -f 128; exec \"$0\" \"$@\""])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "--nocapture"])
            .arg("media::tests::a_file_that_does_not_fit_leaves_nothing_in_the_project")
            .env(CRAMPED, &temp.path)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "{said}{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(said.contains("1 passed"), "{said}");
    }
}
