//! Where a project's media files lie, remembered from one repaint to the
//! next.
//!
//! A file copied into a project is stored as `Resources/<name>`, and
//! resolving that asks the disk for two real paths. A timeline resolves
//! the file of every clip in view on every repaint, twice for a clip with
//! pictures and sound, which with a few hundred clips took most of a frame.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::film::media_file;

/// How long an answer is used before the disk is asked again, so a file
/// deleted or put back beside an open project is seen within seconds.
const KEPT: Duration = Duration::from_secs(2);

/// Finds the file a stored media path names.
pub trait FindMedia {
    fn find(self, stored: Option<&str>) -> Option<PathBuf>;

    /// The same finder for one more file, with this one kept.
    fn again(&mut self) -> impl FindMedia;
}

/// The project's folder, asked of the disk each time.
impl FindMedia for Option<&Path> {
    fn find(self, stored: Option<&str>) -> Option<PathBuf> {
        media_file(self, stored)
    }

    fn again(&mut self) -> impl FindMedia {
        *self
    }
}

/// The files the stored paths of one project name, as [`media_file`] finds
/// them, each kept for a few seconds.
#[derive(Debug, Default)]
pub struct MediaPaths {
    project: PathBuf,
    found: HashMap<String, Found>,
    /// Paths looked for on the disk so far.
    asked: u64,
}

#[derive(Debug)]
struct Found {
    file: Option<PathBuf>,
    until: Instant,
}

/// [`MediaPaths`] for the project they are asked about.
#[derive(Debug)]
pub struct KnownMedia<'a> {
    paths: &'a mut MediaPaths,
    project: Option<&'a Path>,
}

impl MediaPaths {
    /// The files of `project`. Those of another are forgotten.
    pub fn of<'a>(&'a mut self, project: Option<&'a Path>) -> KnownMedia<'a> {
        if let Some(project) = project
            && self.project != project
        {
            self.found.clear();
            project.clone_into(&mut self.project);
        }
        KnownMedia {
            paths: self,
            project,
        }
    }

    /// Ask the disk again for every file that was not there. Whoever puts
    /// a file into the project calls this, so a file that was missing is
    /// found on the next repaint and not seconds later. The files found
    /// stay remembered.
    pub fn forget_missing(&mut self) {
        self.found.retain(|_, found| found.file.is_some());
    }

    /// How many times the disk has been asked where a file is.
    #[must_use]
    pub const fn asked(&self) -> u64 {
        self.asked
    }

    fn find_at(&mut self, stored: &str, now: Instant) -> Option<PathBuf> {
        if let Some(found) = self.found.get(stored)
            && now < found.until
        {
            return found.file.clone();
        }
        let file = media_file(Some(&self.project), Some(stored));
        self.asked = self.asked.wrapping_add(1);
        // The files of one repaint do not all fall due in one later.
        #[allow(clippy::cast_possible_truncation)]
        let spread = KEPT / 64 * (self.asked % 64) as u32;
        self.found.insert(
            stored.to_owned(),
            Found {
                file: file.clone(),
                until: now + KEPT + spread,
            },
        );
        file
    }
}

impl FindMedia for KnownMedia<'_> {
    fn find(self, stored: Option<&str>) -> Option<PathBuf> {
        match (stored, self.project) {
            // An absolute path is itself: the disk is not asked.
            (Some(stored), Some(_)) if !Path::new(stored).is_absolute() => {
                self.paths.find_at(stored, Instant::now())
            }
            (stored, project) => media_file(project, stored),
        }
    }

    fn again(&mut self) -> impl FindMedia {
        KnownMedia {
            paths: &mut *self.paths,
            project: self.project,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use cutlass_engine::{ReaderFactory, Thumbnails, Waveforms};
    use cutlass_model::{MaterialVideo, Micros, Segment, SegmentId, TimeRange};

    use super::{FindMedia as _, KEPT, MediaPaths};
    use crate::{clip_wave, film_cells, media_file};

    /// A project folder of its own, with `Resources/clip.mp4` in it.
    struct Project(PathBuf);

    impl Project {
        fn new(name: &str) -> Self {
            let root =
                std::env::temp_dir().join(format!("cutlass-paths-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(root.join("Resources")).expect("folder");
            std::fs::write(root.join(STORED), b"a movie").expect("file");
            Self(root)
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const STORED: &str = "Resources/clip.mp4";

    #[test]
    fn repaints_of_many_clips_ask_the_disk_for_their_file_once() {
        let project = Project::new("once");
        let root = Some(project.0.as_path());
        let mut draft = crate::color_session(4_000_000, 4_000_000).draft().clone();
        draft.materials.videos.push(MaterialVideo {
            id: "movie".into(),
            path: STORED.to_owned(),
            width: 1920,
            height: 1080,
            duration: Micros(60_000_000),
            ..MaterialVideo::default()
        });
        draft.tracks[0].segments = (0..20)
            .map(|at| {
                let range = TimeRange::new(at * 1_000_000, 1_000_000);
                let mut clip = Segment::new(format!("clip{at}").as_str(), "movie", range.clone());
                clip.source_range = Some(range);
                clip
            })
            .collect();
        let thumbnails = Thumbnails::start(ReaderFactory::default(), || {});
        let waveforms = Waveforms::start(ReaderFactory::default(), || {});
        let mut paths = MediaPaths::default();
        let (width, scale) = (100.0, 0.000_1);
        for _ in 0..5 {
            for at in 0..20 {
                let id = SegmentId::new(format!("clip{at}"));
                let keys = |cells: Vec<crate::FilmCell>| -> Vec<_> {
                    cells.into_iter().map(|cell| cell.key).collect()
                };
                let known = keys(film_cells(
                    &draft,
                    paths.of(root),
                    &thumbnails,
                    &id,
                    width,
                    40.0,
                    0.0..width,
                    scale,
                ));
                let looked = keys(film_cells(
                    &draft,
                    root,
                    &thumbnails,
                    &id,
                    width,
                    40.0,
                    0.0..width,
                    scale,
                ));
                assert!(!known.is_empty());
                assert_eq!(known, looked);
                let mut asks = Vec::new();
                let wave = clip_wave(
                    &draft,
                    paths.of(root),
                    &waveforms,
                    &id,
                    scale,
                    width,
                    0.0..width,
                    &mut asks,
                );
                assert!(wave.is_some());
                assert_eq!(asks, [media_file(root, Some(STORED)).expect("file")]);
            }
        }
        // Once, or once more on a computer that took seconds over this.
        assert!(paths.asked() <= 3, "asked {} times", paths.asked());
    }

    #[test]
    fn a_file_deleted_or_put_back_is_seen_in_seconds() {
        let project = Project::new("gone");
        let mut paths = MediaPaths::default();
        let _ = paths.of(Some(&project.0));
        let start = Instant::now();
        let file = paths.find_at(STORED, start);
        assert_eq!(file, media_file(Some(&project.0), Some(STORED)));
        assert!(file.is_some());
        std::fs::remove_file(project.0.join(STORED)).expect("delete");
        assert_eq!(paths.find_at(STORED, start + KEPT / 2), file);
        let later = start + KEPT * 2 + Duration::from_millis(1);
        assert_eq!(paths.find_at(STORED, later), None);
        std::fs::write(project.0.join(STORED), b"a movie").expect("file");
        let back = later + KEPT * 2 + Duration::from_millis(1);
        assert_eq!(paths.find_at(STORED, back), file);
    }

    /// Link to media copies the file in under the stored name that was
    /// missing: the clip stayed without pictures for seconds after.
    #[test]
    fn a_missing_file_the_app_puts_back_is_found_at_once() {
        let project = Project::new("back");
        const OTHER: &str = "Resources/other.mp4";
        std::fs::write(project.0.join(OTHER), b"another").expect("file");
        std::fs::remove_file(project.0.join(STORED)).expect("delete");
        let mut paths = MediaPaths::default();
        let _ = paths.of(Some(&project.0));
        let now = Instant::now();
        assert_eq!(paths.find_at(STORED, now), None);
        let other = paths.find_at(OTHER, now);
        assert!(other.is_some());
        std::fs::write(project.0.join(STORED), b"a movie").expect("file");
        // Remembered as missing, as on the repaints of a running job.
        assert_eq!(paths.find_at(STORED, now), None);
        let asked = paths.asked();
        paths.forget_missing();
        let found = paths.find_at(STORED, now);
        assert_eq!(found, media_file(Some(&project.0), Some(STORED)));
        assert!(found.is_some());
        // Only what was missing is asked for again.
        assert_eq!(paths.find_at(OTHER, now), other);
        assert_eq!(paths.asked(), asked + 1);
    }

    #[test]
    fn another_project_has_its_own_files_and_a_path_out_of_one_is_refused() {
        let (one, two) = (Project::new("one"), Project::new("two"));
        let mut paths = MediaPaths::default();
        let first = paths.of(Some(&one.0)).find(Some(STORED));
        let second = paths.of(Some(&two.0)).find(Some(STORED));
        assert_eq!(first, media_file(Some(&one.0), Some(STORED)));
        assert_eq!(second, media_file(Some(&two.0), Some(STORED)));
        assert_ne!(first, second);
        for stored in ["../clip.mp4", "Resources/../../clip.mp4", ""] {
            assert_eq!(paths.of(Some(&two.0)).find(Some(stored)), None, "{stored}");
        }
        assert_eq!(paths.of(Some(&two.0)).find(None), None);
        assert_eq!(paths.of(None).find(Some(STORED)), None);
        // An absolute path is itself, there or not, with a project or none.
        let own = one.0.join("elsewhere.mov");
        let stored = own.display().to_string();
        assert_eq!(
            paths.of(Some(&two.0)).find(Some(&stored)),
            Some(own.clone())
        );
        assert_eq!(paths.of(None).find(Some(&stored)), Some(own));
        assert!(Path::new(&stored).is_absolute());
    }
}
