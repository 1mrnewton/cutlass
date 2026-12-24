//! Clips whose file is gone from the project.
//!
//! Such a clip draws nothing and is silent. The preview shows the hole, but
//! a movie would go out black there and be called finished, so an export is
//! refused, naming the clips to replace or delete.

use cutlass_eval::MediaFile;
use cutlass_model::TimeRange;

use crate::{FfiError, PhoneHost};

/// Clips named one by one before the rest are only counted.
const NAMED: usize = 3;

impl PhoneHost {
    /// Refuse an export while a clip it would show or sound, inside a
    /// compound clip or not, has no file to play.
    pub(crate) fn refuse_missing(&self) -> Result<(), FfiError> {
        let shown = TimeRange::new(0, self.draft().duration.0.max(0));
        let missing: Vec<MediaFile> =
            cutlass_eval::media_files(self.draft(), Some(self.root()), Some(&shown))
                .into_iter()
                .filter(MediaFile::is_missing)
                .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let mut named: Vec<String> = missing
            .iter()
            .take(NAMED)
            .map(|file| self.named(file))
            .collect();
        if missing.len() > NAMED {
            named.push(format!("{} more", missing.len() - NAMED));
        }
        let named = named.join(", ");
        let reason = if missing.len() == 1 {
            format!(
                "A clip's file is missing: {named}. Replace or delete the clip, then export again."
            )
        } else {
            format!(
                "The files of {} clips are missing: {named}. Replace or delete the clips, then export again.",
                missing.len()
            )
        };
        Err(FfiError::Refused { reason })
    }

    /// `file`'s name, and where its clip starts unless that is inside a
    /// compound clip.
    fn named(&self, file: &MediaFile) -> String {
        let name = file.path.file_name().unwrap_or_default().to_string_lossy();
        let mut clips = self.draft().tracks.iter().flat_map(|track| &track.segments);
        match clips.find(|segment| segment.id == file.segment_id) {
            Some(segment) => {
                let seconds = segment.target.start.0.max(0) / 1_000_000;
                format!("{name} at {}:{:02}", seconds / 60, seconds % 60)
            }
            None => name.into_owned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use cutlass_session::Micros;

    use crate::tests::{Roots, Temp, fixture};

    #[test]
    fn an_export_names_the_clips_whose_file_is_gone_and_writes_nothing() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let mut clips = Vec::new();
        for _ in 0..5 {
            let id = host.import(&fixture("pattern.png")).unwrap();
            clips.push(host.append(&id).unwrap());
        }
        let resources = host.root().join("Resources");
        let out = temp.path.join("out.mp4");
        std::fs::rename(resources.join("pattern 2.png"), temp.path.join("away.png")).unwrap();
        let refused = host
            .export(&out, 720, &mut |_, _| true)
            .unwrap_err()
            .to_string();
        let start = host.draft().tracks[0].segments[1].target.start.0 / 1_000_000;
        assert_eq!(
            refused,
            format!(
                "A clip's file is missing: pattern 2.png at 0:{start:02}. \
                 Replace or delete the clip, then export again."
            )
        );
        assert!(!out.exists());

        // Many are counted past the third.
        for name in ["pattern.png", "pattern 3.png", "pattern 4.png"] {
            std::fs::remove_file(resources.join(name)).unwrap();
        }
        let refused = host.refuse_missing().unwrap_err().to_string();
        assert!(refused.starts_with("The files of 4 clips are missing: pattern.png at 0:00, "));
        assert!(refused.contains(", 1 more. "), "{refused}");

        // Put back, or its clip deleted, it is not in the way.
        std::fs::rename(temp.path.join("away.png"), resources.join("pattern 2.png")).unwrap();
        for clip in [&clips[0], &clips[2], &clips[3]] {
            host.remove(clip).unwrap();
        }
        host.refuse_missing().unwrap();
        assert!(host.draft().duration > Micros(0));
        host.export(&out, 720, &mut |_, _| true).unwrap();
        assert!(out.is_file());
    }
}
