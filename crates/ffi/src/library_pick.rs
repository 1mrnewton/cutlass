//! What the phones' media browser has picked, and in what order.
//!
//! The browser is drawn by each phone, but the picks and their order are
//! kept here so iPhone and Android number them the same way. An item is
//! named by the phone library's own id; this list never reads the library.

use std::collections::{BTreeSet, HashMap, HashSet};

use cutlass_session::Micros;

use crate::PhoneHost;
#[cfg(test)]
use cutlass_session::SegmentId;

/// The browser's picks, in the order they were tapped. That order is the
/// order they go on the timeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LibraryPick {
    ids: Vec<String>,
    /// The most items the screen that opened the browser takes; 0 for no
    /// limit.
    most: usize,
    /// The part of a video to use, set in the previewer, by id. A video
    /// with no entry is used whole.
    parts: HashMap<String, ClipPart>,
}

/// The stretch of a video the browser adds: from `start` up to `end`, in
/// the file's own time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipPart {
    pub start: Micros,
    pub end: Micros,
}

impl ClipPart {
    /// The shortest part the previewer keeps: a tenth of a second.
    pub const SHORTEST: Micros = Micros(100_000);

    /// The part's length.
    #[must_use]
    pub fn length(self) -> Micros {
        Micros(self.end.0 - self.start.0)
    }
}

/// What tapping an item did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibraryTap {
    /// It was added at the end.
    Added,
    /// It was taken out; the ones after it moved up a number.
    Removed,
    /// It took the place of the one pick a single-item screen holds.
    Replaced,
    /// The list is full, so nothing changed.
    Full,
}

impl LibraryPick {
    /// An empty list that holds at most `most` items, or any number for 0.
    #[must_use]
    pub fn new(most: usize) -> Self {
        Self {
            ids: Vec::new(),
            most,
            parts: HashMap::new(),
        }
    }

    /// Add `id` at the end, or take it out when it is already picked.
    ///
    /// A screen that takes one item swaps the pick instead of refusing, so
    /// a second tap on another item reads as "this one instead".
    pub fn tap(&mut self, id: &str) -> LibraryTap {
        if let Some(at) = self.ids.iter().position(|picked| picked == id) {
            self.ids.remove(at);
            return LibraryTap::Removed;
        }
        if self.most == 1 && !self.ids.is_empty() {
            self.ids.clear();
            self.ids.push(id.to_owned());
            return LibraryTap::Replaced;
        }
        if self.most != 0 && self.ids.len() >= self.most {
            return LibraryTap::Full;
        }
        self.ids.push(id.to_owned());
        LibraryTap::Added
    }

    /// The number shown on `id`'s tile, from 1, or `None` when it is not
    /// picked.
    #[must_use]
    pub fn number(&self, id: &str) -> Option<u32> {
        self.ids
            .iter()
            .position(|picked| picked == id)
            .and_then(|at| u32::try_from(at + 1).ok())
    }

    /// The picks in tap order.
    #[must_use]
    pub fn ids(&self) -> &[String] {
        &self.ids
    }

    /// Whether another item can still be added.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.most > 1 && self.ids.len() >= self.most
    }

    /// Drop every pick and every part.
    pub fn clear(&mut self) {
        self.ids.clear();
        self.parts.clear();
    }

    /// Use only `start..end` of the video `id`, whose file is `length`
    /// long. The part is kept inside the file and at least
    /// [`ClipPart::SHORTEST`] long (a start too late moves back to make room);
    /// a part that covers the whole file is dropped, so the video is used
    /// whole. Returns the part kept. The pick itself is not changed.
    pub fn set_part(&mut self, id: &str, start: Micros, end: Micros, length: Micros) -> ClipPart {
        let length = Micros(length.0.max(0));
        let shortest = ClipPart::SHORTEST.0.min(length.0);
        let end = Micros(end.0.clamp(shortest, length.0));
        let start = Micros(start.0.clamp(0, end.0 - shortest));
        let part = ClipPart { start, end };
        if start.0 == 0 && end == length {
            self.parts.remove(id);
        } else {
            self.parts.insert(id.to_owned(), part);
        }
        part
    }

    /// The part of `id` to use, or `None` for the whole file.
    #[must_use]
    pub fn part(&self, id: &str) -> Option<ClipPart> {
        self.parts.get(id).copied()
    }
}

impl PhoneHost {
    /// The phone library ids of the photos and videos the project's clips
    /// play now, sorted, for the media browser's "in project" marks. A
    /// file the project holds but no clip plays is not counted.
    #[must_use]
    pub fn library_ids_in_use(&self) -> Vec<String> {
        let draft = self.draft();
        let played: HashSet<&str> = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .map(|segment| segment.material_id.as_str())
            .collect();
        draft
            .materials
            .videos
            .iter()
            .filter(|video| !video.library_id.is_empty() && played.contains(video.id.as_str()))
            .map(|video| video.library_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
}

/// A video's length on its browser tile: `M:SS` under an hour, `H:MM:SS`
/// from an hour, rounded to the nearest second, and never `0:00` for a clip
/// that has any length.
#[must_use]
pub fn media_length(length: Micros) -> String {
    let rounded = (length.0.max(0) + 500_000) / 1_000_000;
    let whole = if length.0 > 0 { rounded.max(1) } else { 0 };
    let (hours, minutes, seconds) = (whole / 3600, whole / 60 % 60, whole % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_stays_inside_the_file_and_long_enough() {
        let mut pick = LibraryPick::new(0);
        let ten = Micros(10_000_000);
        let part = pick.set_part("a", Micros(2_000_000), Micros(5_000_000), ten);
        assert_eq!(
            part,
            ClipPart {
                start: Micros(2_000_000),
                end: Micros(5_000_000)
            }
        );
        assert_eq!(pick.part("a"), Some(part));
        let part = pick.set_part("a", Micros(-4), Micros(99_000_000), ten);
        assert_eq!(
            part,
            ClipPart {
                start: Micros(0),
                end: ten
            }
        );
        assert_eq!(pick.part("a"), None, "the whole file is no part");
        let part = pick.set_part("a", Micros(9_990_000), Micros(9_995_000), ten);
        assert_eq!(part.length(), ClipPart::SHORTEST);
        assert_eq!(part.end, Micros(9_995_000));
        let part = pick.set_part("a", Micros(9_990_000), Micros(9_990_000), ten);
        assert_eq!(part.length(), ClipPart::SHORTEST);
        assert!(part.end <= ten);
    }

    #[test]
    fn clearing_drops_the_parts() {
        let mut pick = LibraryPick::new(0);
        pick.tap("a");
        pick.set_part("a", Micros(1), Micros(500_000), Micros(1_000_000));
        pick.clear();
        assert_eq!(pick.part("a"), None);
        assert!(pick.ids().is_empty());
    }

    #[test]
    fn a_part_of_a_file_shorter_than_the_shortest_is_the_whole_file() {
        let mut pick = LibraryPick::new(0);
        let part = pick.set_part("a", Micros(10), Micros(20), Micros(50_000));
        assert_eq!(
            part,
            ClipPart {
                start: Micros(0),
                end: Micros(50_000)
            }
        );
        assert_eq!(pick.part("a"), None);
    }

    #[test]
    fn picks_are_numbered_in_tap_order_and_close_up_when_one_goes() {
        let mut pick = LibraryPick::new(0);
        assert_eq!(pick.tap("a"), LibraryTap::Added);
        assert_eq!(pick.tap("b"), LibraryTap::Added);
        assert_eq!(pick.tap("c"), LibraryTap::Added);
        assert_eq!(pick.number("c"), Some(3));
        assert_eq!(pick.tap("a"), LibraryTap::Removed);
        assert_eq!(pick.number("a"), None);
        assert_eq!(pick.number("b"), Some(1));
        assert_eq!(pick.number("c"), Some(2));
        assert_eq!(pick.ids(), ["b", "c"]);
    }

    #[test]
    fn a_full_list_refuses_more_but_still_lets_one_go() {
        let mut pick = LibraryPick::new(2);
        pick.tap("a");
        pick.tap("b");
        assert!(pick.is_full());
        assert_eq!(pick.tap("c"), LibraryTap::Full);
        assert_eq!(pick.ids(), ["a", "b"]);
        assert_eq!(pick.tap("a"), LibraryTap::Removed);
        assert!(!pick.is_full());
    }

    #[test]
    fn a_single_item_screen_swaps_the_pick() {
        let mut pick = LibraryPick::new(1);
        assert_eq!(pick.tap("a"), LibraryTap::Added);
        assert_eq!(pick.tap("b"), LibraryTap::Replaced);
        assert_eq!(pick.ids(), ["b"]);
        assert!(!pick.is_full());
        assert_eq!(pick.tap("b"), LibraryTap::Removed);
        assert!(pick.ids().is_empty());
    }

    #[test]
    fn clearing_empties_the_list() {
        let mut pick = LibraryPick::new(0);
        pick.tap("a");
        pick.clear();
        assert!(pick.ids().is_empty());
    }

    #[test]
    fn a_project_reports_the_library_items_its_clips_play() {
        use crate::tests::{Roots, Temp, fixture, still};

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let photo = fixture("pattern.png");
        let first = host
            .import_probed_from(&photo, still(1_000_000), "lib-b")
            .unwrap();
        let second = host
            .import_probed_from(&photo, still(1_000_000), "lib-a")
            .unwrap();
        let plain = host.import_probed(&photo, still(1_000_000)).unwrap();
        // Only what a clip plays counts.
        assert!(host.library_ids_in_use().is_empty());
        let clip = host.append(&first).unwrap();
        host.append(&second).unwrap();
        host.append(&plain).unwrap();
        assert_eq!(host.library_ids_in_use(), ["lib-a", "lib-b"]);
        // A replaced clip plays the new item instead.
        host.replace_file_from(&clip, &photo, "lib-c").unwrap();
        assert_eq!(host.library_ids_in_use(), ["lib-a", "lib-c"]);
    }

    #[test]
    fn a_library_item_written_into_the_project_is_imported_without_a_copy() {
        use crate::tests::{Roots, Temp, fixture};

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let resources = host.root().join("Resources");
        let place = host.library_destination("pattern.png").unwrap();
        assert_eq!(place, resources.join("pattern.png"));
        assert!(!place.exists());
        std::fs::copy(fixture("pattern.png"), &place).unwrap();
        // A taken name gets the next free one.
        assert_eq!(
            host.library_destination("pattern.png").unwrap(),
            resources.join("pattern 2.png")
        );

        let id = host.import_in_place(&place, "lib-a").unwrap();
        let video = host
            .draft()
            .materials
            .videos
            .iter()
            .find(|v| v.id.as_str() == id)
            .unwrap();
        assert_eq!(video.path, "Resources/pattern.png");
        assert_eq!(video.library_id, "lib-a");
        assert_eq!(std::fs::read_dir(&resources).unwrap().count(), 1);
    }

    #[test]
    fn two_items_of_one_name_written_at_once_get_a_file_each() {
        use crate::tests::{Roots, Temp, fixture};

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let resources = host.root().join("Resources");
        // Both are asked for before either is on disk, as when the first
        // still comes down from iCloud.
        let first = host.library_destination("pattern.png").unwrap();
        let second = host.library_destination("pattern.png").unwrap();
        assert_eq!(first, resources.join("pattern.png"));
        assert_eq!(second, resources.join("pattern 2.png"));
        // Nor does a copy of a file of that name take the first one's place.
        let copied = host.import(&fixture("pattern.png")).unwrap();
        assert!(!first.exists());

        std::fs::copy(fixture("pattern.png"), &second).unwrap();
        std::fs::copy(fixture("pattern.png"), &first).unwrap();
        let first = host.import_in_place(&first, "lib-a").unwrap();
        let second = host.import_in_place(&second, "lib-b").unwrap();
        let stored = |id: &str| {
            let videos = &host.draft().materials.videos;
            let video = videos.iter().find(|video| video.id.as_str() == id);
            video.unwrap().path.clone()
        };
        assert_eq!(stored(&copied), "Resources/pattern 3.png");
        assert_eq!(stored(&first), "Resources/pattern.png");
        assert_eq!(stored(&second), "Resources/pattern 2.png");
        assert_eq!(std::fs::read_dir(&resources).unwrap().count(), 3);
    }

    #[test]
    fn a_file_put_at_a_handed_out_place_replaces_a_clips_media_without_a_copy() {
        use crate::tests::{Roots, Temp, fixture};

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let resources = host.root().join("Resources");
        let files = || {
            let mut names: Vec<_> = std::fs::read_dir(&resources)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        };
        let id = host.import(&fixture("pattern.png")).unwrap();
        let clip = host.append(&id).unwrap();

        let place = host.library_destination("new.jpg").unwrap();
        std::fs::copy(fixture("pattern.jpg"), &place).unwrap();
        host.replace_file(&clip, &place).unwrap();
        assert_eq!(files(), ["new.jpg", "pattern.png"]);
        let plays = |host: &PhoneHost| {
            let id = host.draft().tracks[0].segments[0].material_id.clone();
            let videos = &host.draft().materials.videos;
            videos.iter().find(|v| v.id == id).unwrap().path.clone()
        };
        assert_eq!(plays(&host), "Resources/new.jpg");

        // The place is taken up once: the same path again is a file the
        // project plays, and is copied like any other.
        host.replace_file(&clip, &place).unwrap();
        assert_eq!(files(), ["new 2.jpg", "new.jpg", "pattern.png"]);
        assert_eq!(plays(&host), "Resources/new 2.jpg");

        // A file from elsewhere is copied and left where it was.
        let outside = temp.path.join("out.png");
        std::fs::copy(fixture("pattern.png"), &outside).unwrap();
        host.replace_file(&clip, &outside).unwrap();
        assert!(outside.is_file());
        assert_eq!(plays(&host), "Resources/out.png");
    }

    #[test]
    fn an_in_place_import_refuses_files_elsewhere_and_leaves_them() {
        use crate::tests::{Roots, Temp, fixture};

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let outside = temp.path.join("pattern.png");
        std::fs::copy(fixture("pattern.png"), &outside).unwrap();
        assert!(host.import_in_place(&outside, "lib-a").is_err());
        assert!(outside.is_file());
        assert!(host.draft().materials.videos.is_empty());

        // A file in the folder that is not media is refused and removed.
        let junk = host.library_destination("notes.mp4").unwrap();
        std::fs::write(&junk, b"not a movie").unwrap();
        assert!(host.import_in_place(&junk, "lib-b").is_err());
        assert!(!junk.exists());
        assert!(host.library_destination("../x.mp4").is_err());
    }

    #[test]
    fn a_part_goes_on_the_timeline_trimmed() {
        use crate::tests::{Roots, Temp, fixture};

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_from_library(&fixture("pattern.png"), "lib-a")
            .unwrap();
        let part = ClipPart {
            start: Micros(1_000_000),
            end: Micros(2_500_000),
        };
        let main = host.append_part(&id, Some(part)).unwrap();
        let over = host.add_overlay_part(&id, Micros(0), Some(part)).unwrap();
        // A part past the file's end is cut to the file.
        let long = ClipPart {
            start: Micros(1_000_000),
            end: Micros(i64::MAX / 4),
        };
        let cut = host.append_part(&id, Some(long)).unwrap();
        let whole = cutlass_editor::material_span(host.draft(), &id).unwrap().1;
        let ranges = |clip: &SegmentId| {
            let segment = host
                .draft()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| &segment.id == clip)
                .unwrap();
            let source = segment.source_range.clone().unwrap();
            (segment.target.duration.0, source.start.0, source.duration.0)
        };
        assert_eq!(ranges(&main), (1_500_000, 1_000_000, 1_500_000));
        assert_eq!(ranges(&over), (1_500_000, 1_000_000, 1_500_000));
        let length = whole.0 - 1_000_000;
        assert_eq!(ranges(&cut), (length, 1_000_000, length));
    }

    #[test]
    fn tile_lengths_round_to_the_second_and_never_read_zero() {
        assert_eq!(media_length(Micros(0)), "0:00");
        assert_eq!(media_length(Micros(-5)), "0:00");
        assert_eq!(media_length(Micros(200_000)), "0:01");
        assert_eq!(media_length(Micros(7_400_000)), "0:07");
        assert_eq!(media_length(Micros(7_500_000)), "0:08");
        assert_eq!(media_length(Micros(62_000_000)), "1:02");
        assert_eq!(media_length(Micros(3_723_000_000)), "1:02:03");
    }
}
