//! Measured camera paths for steadying clips, kept in the project's
//! `Resources/video_stable` folder.
//!
//! Measuring a clip's shake is slow, so it is done once and kept with the
//! project: export and other machines read the same file, and no cache
//! eviction takes it away. A path is named by what was measured: the
//! source file as it was on disk (its size and when it last changed), the
//! source range, and the frames per second. A source inside the project is
//! named by its path from the project's folder, as copies are
//! (`enhance.rs`), so the project keeps its paths when it is duplicated or
//! its folder moves: an iPhone moves an app's folder when the app is
//! updated. Files named by the whole path, as they were before, are still
//! read. Such a file's name no longer finds it once its project has moved
//! or been copied, but the file says where its source was, which ends in
//! the source's place in the project: it is found by that, and given the
//! name it is found by from then on. A file that no longer matches (the
//! source changed, or two keys share a name) reads as missing, so the clip
//! is measured again. So does a file that is not one this build wrote.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use cutlass_model::Micros;
use cutlass_motion::{Move, Path as CameraPath};
use serde::{Deserialize, Serialize};

use crate::StoreError;
use crate::enhance::{path_inside, source_stems};
use crate::folder::{RESOURCES_DIR, io_error, stay_inside, write_bytes};

const STABLE_DIR: &str = "video_stable";

/// The version of the file this build writes and reads.
const VERSION: u32 = 1;

/// The largest file read back: a million frames and room to spare.
const MAX_BYTES: u64 = 96 * 1024 * 1024;

/// The most frames a kept path may hold.
const MAX_MOVES: usize = 1_000_000;

/// How much of a file is read for what it says it holds, which comes before
/// its moves: room for the longest path a system gives a file.
const HEAD_BYTES: u64 = 16 * 1024;

/// The most files looked through for a path its name no longer finds.
const MAX_LOOKED: usize = 1024;

/// What was measured: a stretch of one source file at a frame rate.
#[derive(Clone, Debug, PartialEq)]
pub struct StableKey {
    /// The source file, as the shell opened it.
    pub source: PathBuf,
    /// The source range measured, in the file's own time.
    pub start: Micros,
    pub duration: Micros,
    /// Frames measured per second.
    pub rate: f64,
}

/// The source's identity on disk, and what was measured of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Identity {
    /// Where the source was, in a file kept before its name said where the
    /// source is in the project. Not written since: the name says it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    source: String,
    size: u64,
    /// Milliseconds since 1970 when the file last changed, where the disk
    /// keeps that.
    modified: Option<i64>,
    start: i64,
    duration: i64,
    rate: f64,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    version: u32,
    identity: Identity,
    width: u32,
    height: u32,
    /// Each move as `[dx, dy, turn, scale, confidence]`.
    moves: Vec<[f64; 5]>,
}

/// The start of a [`Stored`] file: what it says it holds, before its moves.
#[derive(Deserialize)]
struct Head {
    version: u32,
    identity: Identity,
}

impl StableKey {
    /// The source as it is on disk now, and what this key measures of it.
    fn identity(&self) -> Result<Identity, StoreError> {
        let meta = fs::metadata(&self.source).map_err(|error| io_error(&self.source, error))?;
        let modified = meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .and_then(|since| i64::try_from(since.as_millis()).ok());
        Ok(Identity {
            source: String::new(),
            size: meta.len(),
            modified,
            start: self.start.0,
            duration: self.duration.0,
            rate: self.rate,
        })
    }

    /// The files this key's path may be kept in under `project`, the one a
    /// new path is written to first (see `source_stems`). The range and
    /// the rate follow the source in the name with nothing before them, so
    /// the name by the whole path is the one every path had before.
    fn files(&self, project: &Path) -> Result<Vec<PathBuf>, StoreError> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&self.start.0.to_le_bytes());
        bytes.extend_from_slice(&self.duration.0.to_le_bytes());
        bytes.extend_from_slice(&self.rate.to_bits().to_le_bytes());
        let folder = project.join(RESOURCES_DIR).join(STABLE_DIR);
        Ok(source_stems(project, &self.source, &bytes)?
            .into_iter()
            .map(|stem| folder.join(format!("{stem}.json")))
            .collect())
    }

    /// Whether a file that says it holds `kept` holds what this key
    /// measures of its source, which is `now` on disk, in the project at
    /// `project`. A file kept before also says where its source was: where
    /// this key's is, or at the same place in the project when the project
    /// has moved or been copied since ([`ends_in`]).
    fn fits(&self, project: &Path, now: &Identity, kept: &Identity) -> bool {
        same_but_place(now, kept)
            && (kept.source.is_empty()
                || kept.source == self.source.to_string_lossy()
                || path_inside(project, &self.source)
                    .is_some_and(|inside| ends_in(&kept.source, &inside)))
    }

    /// Find this key's path in the project at `project` where no name of
    /// `files` does: in a file kept before paths were named by the source's
    /// place in the project, when the project's folder has moved or the
    /// project was copied since. Its name was made from where the project
    /// was then, which nothing says now, so each file's start is read for
    /// what it holds. The file is given the first of `files`, the name it
    /// is found by from then on, and returned; one that cannot be renamed
    /// is returned as it is. `now` is the source on disk.
    fn adopt(&self, project: &Path, files: &[PathBuf], now: &Identity) -> Option<PathBuf> {
        let inside = path_inside(project, &self.source)?;
        let named = files.first()?;
        let folder = project.join(RESOURCES_DIR).join(STABLE_DIR);
        stay_inside(project, &folder).ok()?;
        let kept = fs::read_dir(&folder)
            .ok()?
            .take(MAX_LOOKED)
            .flatten()
            // Never through a link, which could lead out of the project.
            .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
            .map(|entry| entry.path())
            .filter(|file| {
                file.extension()
                    .is_some_and(|extension| extension == "json")
            })
            .find(|file| {
                head_of(file).is_some_and(|head| {
                    head.version == VERSION
                        && same_but_place(now, &head.identity)
                        && ends_in(&head.identity.source, &inside)
                })
            })?;
        Some(if fs::rename(&kept, named).is_ok() {
            named.clone()
        } else {
            kept
        })
    }
}

/// Whether `kept` is `now` but for where the source was.
fn same_but_place(now: &Identity, kept: &Identity) -> bool {
    let rest = Identity {
        source: String::new(),
        ..kept.clone()
    };
    rest == *now
}

/// Whether `was`, where a file kept before says its source was, ends in
/// `inside`, a source's path from its project's folder: the same file of
/// the project, wherever the project's folder was then. Either slash parts
/// the folders, as a file kept on Windows has the other one.
fn ends_in(was: &str, inside: &str) -> bool {
    let slashed = |path: &str| path.replace('\\', "/");
    !inside.is_empty() && slashed(was).ends_with(&format!("/{}", slashed(inside)))
}

/// What the file at `file` says it holds, from its start alone: its moves,
/// which may be many, come after and are not read. `None` for a file that
/// does not start as a kept path does.
fn head_of(file: &Path) -> Option<Head> {
    let mut bytes = Vec::new();
    File::open(file)
        .ok()?
        .take(HEAD_BYTES)
        .read_to_end(&mut bytes)
        .ok()?;
    // What it holds is the first thing closed outside quoted words. With
    // the file closed after it, that much is read as the whole file is.
    let (mut quoted, mut escaped) = (false, false);
    let end = bytes.iter().position(|&byte| {
        if !quoted {
            quoted = byte == b'"';
            return byte == b'}';
        }
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        } else if byte == b'"' {
            quoted = false;
        }
        false
    })?;
    bytes.truncate(end + 1);
    bytes.push(b'}');
    serde_json::from_slice(&bytes).ok()
}

/// Keep `path`, measured as `key` says, in the project at `project`. A
/// move that is not a number is kept as still.
pub fn save_camera_path(
    project: &Path,
    key: &StableKey,
    path: &CameraPath,
) -> Result<(), StoreError> {
    let identity = key.identity()?;
    let project = project
        .canonicalize()
        .map_err(|error| io_error(project, error))?;
    let file = key
        .files(&project)?
        .into_iter()
        .next()
        .ok_or_else(|| io_error(&project, std::io::ErrorKind::NotFound.into()))?;
    let moves = path
        .moves
        .iter()
        .map(|m| {
            let row = [m.dx, m.dy, m.turn, m.scale, f64::from(m.confidence)];
            if row.iter().all(|v| v.is_finite()) {
                row
            } else {
                [0.0, 0.0, 0.0, 1.0, 0.0]
            }
        })
        .collect();
    let stored = Stored {
        version: VERSION,
        identity,
        width: path.width,
        height: path.height,
        moves,
    };
    let bytes = serde_json::to_vec(&stored).map_err(|error| StoreError::Json {
        path: file.clone(),
        message: error.to_string(),
    })?;
    write_bytes(&project, &file, &bytes)
}

/// Whether the project at `project` keeps a file for `key`, its moves
/// unread: enough for a look after every edit, where reading a long clip's
/// path is not. A file kept before under a name that no longer finds it is
/// found by its start and renamed, as [`load_camera_path`] does.
#[must_use]
pub fn has_camera_path(project: &Path, key: &StableKey) -> bool {
    let Ok(project) = project.canonicalize() else {
        return false;
    };
    let Ok(files) = key.files(&project) else {
        return false;
    };
    let named = || files.iter().any(|file| file.is_file());
    named()
        || key
            .identity()
            .is_ok_and(|identity| key.adopt(&project, &files, &identity).is_some())
        // Another look may have renamed the file in between.
        || named()
}

/// The path kept for `key` in the project at `project`, or `None` when
/// there is none, the source changed since, or the file is not one this
/// build reads.
///
/// A path kept before paths were named by the source's place in the
/// project is not found by its name once the project's folder has moved or
/// the project was copied. It is found then by what the file says of its
/// source, and given the name it is found by from then on.
#[must_use]
pub fn load_camera_path(project: &Path, key: &StableKey) -> Option<CameraPath> {
    let identity = key.identity().ok()?;
    let project = project.canonicalize().ok()?;
    let files = key.files(&project).ok()?;
    let named = || {
        files
            .iter()
            .find_map(|file| load_from(&project, file, key, &identity))
    };
    named()
        .or_else(|| {
            let kept = key.adopt(&project, &files, &identity)?;
            load_from(&project, &kept, key, &identity)
        })
        // Another look may have renamed the file in between.
        .or_else(named)
}

/// Copy the camera paths of the project or template at `from` into the
/// project at `to`, as mattes are copied (`matte.rs`), and return the
/// copies. A path is read in `to` when its source went there under the
/// same path from the project's folder with its time kept.
pub(crate) fn carry_camera_paths(from: &Path, to: &Path) -> Result<Vec<PathBuf>, StoreError> {
    crate::matte::carry_made_as(from, to, STABLE_DIR, "json")
}

/// The path kept in `file` for `key`, whose source is `identity` on disk,
/// as [`load_camera_path`] reads it.
fn load_from(
    project: &Path,
    file: &Path,
    key: &StableKey,
    identity: &Identity,
) -> Option<CameraPath> {
    stay_inside(project, file).ok()?;
    let mut bytes = Vec::new();
    File::open(file)
        .ok()?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_BYTES {
        return None;
    }
    let stored: Stored = serde_json::from_slice(&bytes).ok()?;
    if stored.version != VERSION
        || !key.fits(project, identity, &stored.identity)
        || stored.width == 0
        || stored.height == 0
        || stored.moves.len() > MAX_MOVES
    {
        return None;
    }
    let moves = stored
        .moves
        .iter()
        .map(|&[dx, dy, turn, scale, confidence]| Move {
            dx,
            dy,
            turn,
            scale,
            confidence: confidence as f32,
        })
        .collect();
    Some(CameraPath {
        width: stored.width,
        height: stored.height,
        rate: key.rate,
        moves,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "cutlass-stable-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A project folder and a source file beside it.
    fn setup() -> (Temp, PathBuf, StableKey) {
        let temp = Temp::new();
        let project = temp.0.join("project");
        fs::create_dir_all(&project).unwrap();
        let source = temp.0.join("walk.mp4");
        fs::write(&source, b"not really a movie").unwrap();
        let key = StableKey {
            source,
            start: Micros(1_000_000),
            duration: Micros(4_000_000),
            rate: 30.0,
        };
        (temp, project, key)
    }

    fn camera_path() -> CameraPath {
        CameraPath {
            width: 640,
            height: 360,
            rate: 30.0,
            moves: (0..120)
                .map(|i| Move {
                    dx: f64::from(i).sin() * 3.0,
                    dy: -0.25,
                    turn: 0.001 * f64::from(i % 7),
                    scale: 1.0 + 0.0001 * f64::from(i % 3),
                    confidence: 0.9,
                })
                .collect(),
        }
    }

    /// The files kept in the project at `project`.
    fn kept_files(project: &Path) -> Vec<PathBuf> {
        fs::read_dir(project.join(RESOURCES_DIR).join(STABLE_DIR))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect()
    }

    #[test]
    fn a_kept_path_reads_back_the_same() {
        let (_temp, project, key) = setup();
        let path = camera_path();
        save_camera_path(&project, &key, &path).unwrap();
        assert_eq!(load_camera_path(&project, &key), Some(path));
        let folder = project.join(RESOURCES_DIR).join(STABLE_DIR);
        assert_eq!(fs::read_dir(folder).unwrap().count(), 1);
    }

    #[test]
    fn nothing_kept_reads_as_missing() {
        let (_temp, project, key) = setup();
        assert_eq!(load_camera_path(&project, &key), None);
    }

    #[test]
    fn another_range_rate_or_a_changed_source_is_measured_again() {
        let (_temp, project, key) = setup();
        save_camera_path(&project, &key, &camera_path()).unwrap();
        let later = StableKey {
            start: Micros(2_000_000),
            ..key.clone()
        };
        assert_eq!(load_camera_path(&project, &later), None);
        let faster = StableKey {
            rate: 60.0,
            ..key.clone()
        };
        assert_eq!(load_camera_path(&project, &faster), None);
        fs::write(&key.source, b"a longer, different movie").unwrap();
        assert_eq!(load_camera_path(&project, &key), None);
    }

    #[test]
    fn a_missing_source_is_refused_on_save_and_missing_on_load() {
        let (_temp, project, mut key) = setup();
        key.source = key.source.with_file_name("gone.mp4");
        assert!(matches!(
            save_camera_path(&project, &key, &camera_path()),
            Err(StoreError::Io { .. })
        ));
        assert_eq!(load_camera_path(&project, &key), None);
    }

    #[test]
    fn a_damaged_or_foreign_file_reads_as_missing() {
        let (_temp, project, key) = setup();
        save_camera_path(&project, &key, &camera_path()).unwrap();
        let file = kept_files(&project).remove(0);
        let good = fs::read(&file).unwrap();
        for bad in [
            b"{".to_vec(),
            good[..good.len() / 2].to_vec(),
            String::from_utf8(good.clone())
                .unwrap()
                .replace("\"version\":1", "\"version\":2")
                .into_bytes(),
            String::from_utf8(good.clone())
                .unwrap()
                .replace("\"width\":640", "\"width\":0")
                .into_bytes(),
            String::from_utf8(good.clone())
                .unwrap()
                .replace("\"size\":", "\"size\":1")
                .into_bytes(),
        ] {
            fs::write(&file, bad).unwrap();
            assert_eq!(load_camera_path(&project, &key), None);
        }
    }

    #[test]
    fn a_move_that_is_not_a_number_is_kept_as_still() {
        let (_temp, project, key) = setup();
        let mut path = camera_path();
        path.moves[3].dx = f64::NAN;
        path.moves[4].scale = f64::INFINITY;
        save_camera_path(&project, &key, &path).unwrap();
        let back = load_camera_path(&project, &key).unwrap();
        assert_eq!(back.moves[3], Move::STILL);
        assert_eq!(back.moves[4], Move::STILL);
        assert_eq!(back.moves[5], path.moves[5]);
    }

    /// A saved project with a movie in its `Resources`, on one clip that
    /// is a place to fill, so the project saves as a template.
    fn project_with_a_movie() -> (Temp, PathBuf) {
        use cutlass_model::{MaterialVideo, Segment, SlotTakes, TemplateMark, TimeRange};

        let temp = Temp::new();
        let project = temp.0.join("Trip");
        let resources = project.join(RESOURCES_DIR);
        fs::create_dir_all(&resources).unwrap();
        fs::write(resources.join("walk.mp4"), b"not really a movie").unwrap();
        let mut draft = cutlass_model::Draft::empty("trip");
        draft.name = "Trip".to_owned();
        draft.duration = Micros(4_000_000);
        let mut movie = MaterialVideo::new("v");
        movie.path = format!("{RESOURCES_DIR}/walk.mp4");
        draft.materials.videos.push(movie);
        let mut clip = Segment::new("a", "v", TimeRange::new(0, 4_000_000));
        clip.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
        draft.tracks[0].segments.push(clip);
        crate::Folder::new(draft).save(&project).unwrap();
        (temp, project)
    }

    /// Move the project at `project` to another folder, as an iPhone moves
    /// an app's folder when the app is updated, and return where it is.
    fn move_folder(temp: &Temp, project: &Path) -> PathBuf {
        let moved = temp.0.join("moved").join("Trip");
        fs::create_dir_all(temp.0.join("moved")).unwrap();
        fs::rename(project, &moved).unwrap();
        moved
    }

    /// What the movie of the project at `project` is measured as.
    fn key_in(project: &Path) -> StableKey {
        StableKey {
            source: project.join(RESOURCES_DIR).join("walk.mp4"),
            start: Micros(0),
            duration: Micros(4_000_000),
            rate: 30.0,
        }
    }

    #[test]
    fn a_project_keeps_its_camera_paths_when_its_folder_moves() {
        let (temp, project) = project_with_a_movie();
        save_camera_path(&project, &key_in(&project), &camera_path()).unwrap();
        // As an iPhone moves an app's folder when the app is updated.
        let moved = temp.0.join("moved").join("Trip");
        fs::create_dir_all(temp.0.join("moved")).unwrap();
        fs::rename(&project, &moved).unwrap();
        assert!(has_camera_path(&moved, &key_in(&moved)));
        assert_eq!(
            load_camera_path(&moved, &key_in(&moved)),
            Some(camera_path())
        );
    }

    #[test]
    fn a_duplicated_project_keeps_its_camera_paths() {
        let (_temp, project) = project_with_a_movie();
        save_camera_path(&project, &key_in(&project), &camera_path()).unwrap();
        let copy = crate::duplicate_project(&project).unwrap();
        assert!(has_camera_path(&copy, &key_in(&copy)));
        assert_eq!(load_camera_path(&copy, &key_in(&copy)), Some(camera_path()));
        // The project copied from still has its own.
        assert_eq!(
            load_camera_path(&project, &key_in(&project)),
            Some(camera_path())
        );
    }

    /// Keep `path` for `key` in `project` as it was kept before a path was
    /// named by its source's place in the project: in a file named by the
    /// source's whole path, which the file says too. The file is returned.
    fn keep_as_before(project: &Path, key: &StableKey, path: &CameraPath) -> PathBuf {
        keep_as_before_at(project, key, path, &key.source.to_string_lossy())
    }

    /// As [`keep_as_before`], for a source that was at `was` when its path
    /// was kept: in another folder, or on another system.
    fn keep_as_before_at(project: &Path, key: &StableKey, path: &CameraPath, was: &str) -> PathBuf {
        let meta = fs::metadata(&key.source).unwrap();
        let modified = meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .and_then(|since| i64::try_from(since.as_millis()).ok());
        let source = was.to_owned();
        let mut named = source.as_bytes().to_vec();
        named.push(0);
        named.extend_from_slice(&meta.len().to_le_bytes());
        named.extend_from_slice(&modified.unwrap_or(i64::MIN).to_le_bytes());
        named.extend_from_slice(&key.start.0.to_le_bytes());
        named.extend_from_slice(&key.duration.0.to_le_bytes());
        named.extend_from_slice(&key.rate.to_bits().to_le_bytes());
        let hash = named.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        let moves: Vec<[f64; 5]> = path
            .moves
            .iter()
            .map(|m| [m.dx, m.dy, m.turn, m.scale, f64::from(m.confidence)])
            .collect();
        // Written as it was then: what the file holds first, its moves last.
        let words = Stored {
            version: 1,
            identity: Identity {
                source,
                size: meta.len(),
                modified,
                start: key.start.0,
                duration: key.duration.0,
                rate: key.rate,
            },
            width: path.width,
            height: path.height,
            moves,
        };
        let folder = project.join(RESOURCES_DIR).join(STABLE_DIR);
        fs::create_dir_all(&folder).unwrap();
        let file = folder.join(format!("{hash:016x}.json"));
        let bytes = serde_json::to_vec(&words).unwrap();
        assert!(bytes.starts_with(b"{\"version\":1,\"identity\":{\"source\":\""));
        fs::write(&file, bytes).unwrap();
        file
    }

    #[test]
    fn a_path_kept_under_the_whole_path_is_still_read() {
        // A source in the project, and one beside it.
        let (_inside, project) = project_with_a_movie();
        let (_beside, other, beside) = setup();
        for (project, key) in [(project.clone(), key_in(&project)), (other, beside)] {
            assert!(!has_camera_path(&project, &key));
            keep_as_before(&project, &key, &camera_path());
            assert!(has_camera_path(&project, &key));
            assert_eq!(load_camera_path(&project, &key), Some(camera_path()));
        }
    }

    #[test]
    fn a_path_measured_again_is_named_by_its_sources_place_in_the_project() {
        let (_temp, project) = project_with_a_movie();
        let key = key_in(&project);
        let old = keep_as_before(&project, &key, &camera_path());
        let mut again = camera_path();
        again.moves.truncate(60);
        save_camera_path(&project, &key, &again).unwrap();
        let files = kept_files(&project);
        assert_eq!(files.len(), 2, "{files:?}");
        assert_eq!(load_camera_path(&project, &key), Some(again.clone()));
        // The new file does not say where the project is.
        let new = files.into_iter().find(|file| *file != old).unwrap();
        let words = fs::read_to_string(new).unwrap();
        assert!(!words.contains("source"), "{words}");
        assert!(fs::read_to_string(&old).unwrap().contains("source"));

        // A source beside the project keeps the one name it had.
        let (_temp, project, key) = setup();
        let old = keep_as_before(&project, &key, &camera_path());
        save_camera_path(&project, &key, &again).unwrap();
        assert_eq!(kept_files(&project), [old]);
        assert_eq!(load_camera_path(&project, &key), Some(again));
    }

    #[test]
    fn a_path_kept_before_is_found_after_its_projects_folder_moves() {
        let (temp, project) = project_with_a_movie();
        let old = keep_as_before(&project, &key_in(&project), &camera_path());
        let moved = move_folder(&temp, &project);
        let key = key_in(&moved);
        assert!(has_camera_path(&moved, &key));
        assert_eq!(load_camera_path(&moved, &key), Some(camera_path()));
        // It has the name it is found by from now on, and no other.
        let files = kept_files(&moved);
        assert_eq!(files.len(), 1, "{files:?}");
        assert_ne!(files[0].file_name(), old.file_name());
        assert!(has_camera_path(&moved, &key));
        assert_eq!(load_camera_path(&moved, &key), Some(camera_path()));
        // Measured again, the path is kept under that name.
        let mut again = camera_path();
        again.moves.truncate(60);
        save_camera_path(&moved, &key, &again).unwrap();
        assert_eq!(kept_files(&moved), files);
        assert_eq!(load_camera_path(&moved, &key), Some(again));
    }

    #[test]
    fn a_path_kept_before_is_found_in_a_copy_of_its_project() {
        let (_temp, project) = project_with_a_movie();
        let old = keep_as_before(&project, &key_in(&project), &camera_path());
        let copy = crate::duplicate_project(&project).unwrap();
        // Read first here, and looked for first after a move.
        assert_eq!(load_camera_path(&copy, &key_in(&copy)), Some(camera_path()));
        assert!(has_camera_path(&copy, &key_in(&copy)));
        // The project copied from reads its own under the name it has.
        assert_eq!(
            load_camera_path(&project, &key_in(&project)),
            Some(camera_path())
        );
        assert_eq!(kept_files(&project), [old]);
    }

    #[test]
    fn a_path_kept_before_is_found_in_a_project_made_from_a_template() {
        let (temp, project) = project_with_a_movie();
        keep_as_before(&project, &key_in(&project), &camera_path());
        let template =
            crate::save_as_template(&project, &temp.0.join("Templates"), "Trip", "").unwrap();
        let used = crate::use_template(&template, &temp.0.join("Projects")).unwrap();
        assert_eq!(load_camera_path(&used, &key_in(&used)), Some(camera_path()));
    }

    #[test]
    fn a_path_kept_before_for_another_file_is_not_taken_for_this_one() {
        let (temp, project) = project_with_a_movie();
        // A second movie, the same in size and in when it last changed.
        let beside = |key: &StableKey| StableKey {
            source: key.source.with_file_name("run.mp4"),
            ..key.clone()
        };
        let walk = key_in(&project);
        let run = beside(&walk);
        fs::write(&run.source, b"not really a movie").unwrap();
        let changed = fs::metadata(&walk.source).unwrap().modified().unwrap();
        File::options()
            .write(true)
            .open(&run.source)
            .and_then(|file| file.set_modified(changed))
            .unwrap();
        keep_as_before(&project, &run, &camera_path());
        let moved = move_folder(&temp, &project);
        let walk = key_in(&moved);
        assert!(!has_camera_path(&moved, &walk));
        assert_eq!(load_camera_path(&moved, &walk), None);
        assert_eq!(
            load_camera_path(&moved, &beside(&walk)),
            Some(camera_path())
        );
    }

    #[test]
    fn a_path_kept_before_on_another_system_is_found_by_either_slash() {
        // A project's folder copied from a Windows PC, and from a Mac.
        for was in [
            r"C:\Users\me\Videos\Trip\Resources\walk.mp4",
            "/Users/me/Movies/Trip/Resources/walk.mp4",
        ] {
            let (_temp, project) = project_with_a_movie();
            let key = key_in(&project);
            keep_as_before_at(&project, &key, &camera_path(), was);
            assert!(has_camera_path(&project, &key), "{was}");
            assert_eq!(
                load_camera_path(&project, &key),
                Some(camera_path()),
                "{was}"
            );
        }
        // Not a source that was somewhere else in its project, or one whose
        // name only ends in the same letters.
        for was in [
            "/Users/me/Movies/Trip/Resources/old/walk.mp4",
            "/Users/me/Movies/Trip/walk.mp4",
            "/Users/me/Movies/Trip/Resources/sidewalk.mp4",
            r"C:\Users\me\Videos\Trip\MoreResources\walk.mp4",
            "Resources/walk.mp4/",
        ] {
            let (_temp, project) = project_with_a_movie();
            let key = key_in(&project);
            keep_as_before_at(&project, &key, &camera_path(), was);
            assert!(!has_camera_path(&project, &key), "{was}");
            assert_eq!(load_camera_path(&project, &key), None, "{was}");
        }
    }

    #[test]
    fn a_path_kept_before_is_not_found_for_another_range_or_a_changed_source() {
        let (temp, project) = project_with_a_movie();
        let old = keep_as_before(&project, &key_in(&project), &camera_path());
        let moved = move_folder(&temp, &project);
        let key = key_in(&moved);
        let later = StableKey {
            start: Micros(1),
            ..key.clone()
        };
        let faster = StableKey {
            rate: 60.0,
            ..key.clone()
        };
        for other in [later, faster] {
            assert!(!has_camera_path(&moved, &other));
            assert_eq!(load_camera_path(&moved, &other), None);
        }
        fs::write(&key.source, b"a longer, different movie").unwrap();
        assert!(!has_camera_path(&moved, &key));
        assert_eq!(load_camera_path(&moved, &key), None);
        // The file is left as it was, under the name it had.
        let files = kept_files(&moved);
        assert_eq!(files.len(), 1, "{files:?}");
        assert_eq!(files[0].file_name(), old.file_name());
    }

    #[test]
    fn a_damaged_file_kept_before_reads_as_missing_after_a_move() {
        let (temp, project) = project_with_a_movie();
        let old = keep_as_before(&project, &key_in(&project), &camera_path());
        let good = fs::read(&old).unwrap();
        fs::write(&old, &good[..good.len() / 2]).unwrap();
        let moved = move_folder(&temp, &project);
        assert_eq!(load_camera_path(&moved, &key_in(&moved)), None);
        // One that is not a kept path at all is passed over.
        let folder = moved.join(RESOURCES_DIR).join(STABLE_DIR);
        for file in kept_files(&moved) {
            fs::remove_file(file).unwrap();
        }
        fs::write(folder.join("notes.json"), b"{\"version\":1,\"identity\":").unwrap();
        fs::write(folder.join("empty.json"), b"").unwrap();
        assert!(!has_camera_path(&moved, &key_in(&moved)));
        assert_eq!(load_camera_path(&moved, &key_in(&moved)), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_resources_folder_that_leads_outside_is_refused() {
        let (temp, project, key) = setup();
        let outside = temp.0.join("outside");
        fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, project.join(RESOURCES_DIR)).unwrap();
        assert!(matches!(
            save_camera_path(&project, &key, &camera_path()),
            Err(StoreError::PathEscapes { .. })
        ));
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
    }
}
