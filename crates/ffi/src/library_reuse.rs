//! One file for a photo library item brought into a project again.
//!
//! Using a video twice, for another part of it or on another row, needs
//! its file once: every clip can play the same one. Each time is a material
//! of its own, as a crop or a steadying of one must leave the other alone.

use std::path::PathBuf;

use cutlass_session::ImportedMedium;

use crate::{PhoneHost, media};

impl PhoneHost {
    /// The project's file of the library item `library_id`, last changed in
    /// the library at `modified` (milliseconds since 1970), for
    /// [`Self::import_in_place`] to bring in again with no second copy.
    ///
    /// `None` when the project has no such file, when the item was changed
    /// since it was copied, or when either date is unknown, as for projects
    /// of earlier versions. The phone then writes the item as a new one, and
    /// `modified` is kept with it: asked before the item is written, a date
    /// is never later than what was written.
    pub fn library_file(&mut self, library_id: &str, modified: i64) -> Option<PathBuf> {
        if library_id.is_empty() || modified <= 0 {
            return None;
        }
        self.library_dates.insert(library_id.to_owned(), modified);
        let videos = &self.draft().materials.videos;
        videos
            .iter()
            .filter(|video| video.library_id == library_id && video.library_modified == modified)
            .map(|video| self.root().join(&video.path))
            .find(|file| media::stored_in(self.root(), file).is_some())
    }

    /// Whether a picture or a sound of the open draft is the file stored at
    /// `stored`.
    pub(crate) fn names_file(&self, stored: &str) -> bool {
        let materials = &self.draft().materials;
        materials.videos.iter().any(|video| video.path == stored)
            || materials.audios.iter().any(|audio| audio.path == stored)
    }

    /// [`media::from_library`] with the date the item was last asked about.
    pub(crate) fn library_medium(
        &self,
        medium: ImportedMedium,
        library_id: &str,
    ) -> ImportedMedium {
        let modified = self.library_dates.get(library_id).copied().unwrap_or(0);
        media::from_library(medium, library_id, modified)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::PhoneHost;
    use crate::tests::{Roots, Temp, fixture};

    fn files(host: &PhoneHost) -> usize {
        std::fs::read_dir(host.root().join("Resources"))
            .unwrap()
            .count()
    }

    /// Bring a library item in as the phone does; the file it now plays.
    fn bring(host: &mut PhoneHost, id: &str, modified: i64) -> String {
        let file = host.library_file(id, modified).unwrap_or_else(|| {
            let place = host.library_destination("pattern.png").unwrap();
            std::fs::copy(fixture("pattern.png"), &place).unwrap();
            place
        });
        let material = host.import_in_place(&file, id).unwrap();
        host.append(&material).unwrap();
        let videos = &host.draft().materials.videos;
        let video = videos.iter().find(|v| v.id.as_str() == material).unwrap();
        assert_eq!(video.library_id, id);
        video.path.clone()
    }

    #[test]
    fn a_library_item_used_again_plays_the_file_the_project_has() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        assert_eq!(bring(&mut host, "a", 1_000), "Resources/pattern.png");
        assert_eq!(bring(&mut host, "a", 1_000), "Resources/pattern.png");
        assert_eq!(files(&host), 1);
        // A clip and a material each, so an edit of one leaves the other.
        assert_eq!(host.draft().materials.videos.len(), 2);
        let clips = &host.draft().main_track().unwrap().segments;
        assert_ne!(clips[0].material_id, clips[1].material_id);

        // Another item, and the same one changed in the library since.
        assert_eq!(bring(&mut host, "b", 1_000), "Resources/pattern 2.png");
        assert_eq!(bring(&mut host, "a", 2_000), "Resources/pattern 3.png");
        assert_eq!(bring(&mut host, "a", 2_000), "Resources/pattern 3.png");
        assert_eq!(files(&host), 3);

        // Saved with the project.
        host.save().unwrap();
        drop(host);
        let mut host = roots.open();
        assert_eq!(bring(&mut host, "a", 1_000), "Resources/pattern.png");
        assert_eq!(files(&host), 3);
    }

    #[test]
    fn an_unknown_date_a_missing_file_or_one_elsewhere_is_not_used_again() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        // As a project of an earlier version has it: an id with no date.
        let old = host.library_destination("old.png").unwrap();
        std::fs::copy(fixture("pattern.png"), &old).unwrap();
        host.import_in_place(&old, "old").unwrap();
        assert_eq!(host.library_file("old", 5), None);
        assert_eq!(host.library_file("old", 0), None);
        assert_eq!(host.library_file("", 5), None);

        bring(&mut host, "a", 1_000);
        let file = host.library_file("a", 1_000).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert_eq!(host.library_file("a", 1_000), None);

        // A hostile project names a file outside its folder.
        std::fs::copy(fixture("pattern.png"), temp.path.join("outside.png")).unwrap();
        let mut draft = host.draft().clone();
        for video in &mut draft.materials.videos {
            video.path = temp.path.join("outside.png").display().to_string();
        }
        host.commands.start_over(draft).unwrap();
        assert_eq!(host.library_file("a", 1_000), None);
    }

    #[test]
    fn a_file_the_project_plays_stays_when_bringing_it_in_again_fails() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        bring(&mut host, "a", 1_000);
        let file = host.library_file("a", 1_000).unwrap();
        std::fs::write(&file, b"not a picture").unwrap();
        assert!(host.import_in_place(&file, "a").is_err());
        assert!(Path::new(&file).is_file());
    }
}
