//! Tests that the timeline's memory of where media files lie follows the
//! files Cutlass itself puts into a project.

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cutlass_model::{Draft, MaterialVideo, Segment, SegmentId, TimeRange};
    use cutlass_store::Folder;

    use crate::shell::tests::{Temp, land_job, shell};

    /// Link to media copies the chosen file in under the stored name that
    /// was missing. The repaints before had remembered it as missing, and
    /// the clip and its card stayed without pictures for seconds after
    /// "Linked", or until the mouse moved in an idle window.
    #[test]
    fn a_file_linked_under_the_missing_name_shows_its_pictures_at_once() {
        let temp = Temp::new();
        let project = temp.path.join("project");
        let mut draft = Draft::empty("draft");
        let mut still = MaterialVideo::new("still");
        still.kind = "photo".to_owned();
        still.path = "Resources/pattern.png".to_owned();
        (still.width, still.height) = (16, 16);
        draft.materials.videos.push(still);
        let mut clip = Segment::new("clip", "still", TimeRange::new(0, 1_000_000));
        clip.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(clip);
        Folder::new(draft).save(&project).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();
        desktop.start_thumbnails(|| {});
        // One second across 200 px.
        desktop.pixel_size = 200.0 / 1_000_000.0;
        let clip = SegmentId::new("clip");

        // A repaint with the file missing: no card picture, no filmstrip.
        assert!(desktop.poster("still").is_none());
        assert!(desktop.film(&clip, 200.0, 40.0, 0.0..200.0).is_empty());

        let pattern = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.select(Some(clip.clone()));
        desktop.start_link(&pattern).unwrap();
        // The window repaints while the job runs.
        while desktop.poll_job() {
            let _ = desktop.poster("still");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Linked to pattern.png");
        let stored = &desktop.draft().unwrap().materials.videos[0].path;
        assert_eq!(stored, "Resources/pattern.png", "the same stored name");

        // The repaint the landing asks for.
        assert!(desktop.poster("still").is_some(), "the card has no picture");
        assert!(
            !desktop.film(&clip, 200.0, 40.0, 0.0..200.0).is_empty(),
            "the clip has no filmstrip"
        );
    }
}
