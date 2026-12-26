//! The project's cover for a phone: the timeline's picture at one time, or
//! a picture from the phone cut to the canvas. The cover file is drawn by
//! the export crate, as on the desktop, before the draft names it, and
//! undo or redo draws it again, so the file always shows the draft's cover.

use std::path::{Path, PathBuf};

use cutlass_model::{COVER_FILE, Cover, Micros};
use cutlass_session::Request;

use crate::{FfiError, PhoneHost};

/// A picture from the phone kept in the project folder under this name and
/// the picture's own extension, so the cover can be drawn again after undo.
const COVER_SOURCE: &str = "cover_source";

/// The project's cover, as a phone shows which one it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhoneCover {
    /// The timeline's picture at this time, in microseconds.
    Frame { time_us: i64 },
    /// A picture from the phone.
    Picture,
}

impl PhoneHost {
    /// The project's cover, when one was picked.
    #[must_use]
    pub fn cover(&self) -> Option<PhoneCover> {
        Some(match self.draft().cover.as_ref()? {
            Cover::Frame { time } => PhoneCover::Frame { time_us: time.0 },
            Cover::Image { .. } => PhoneCover::Picture,
        })
    }

    /// The cover's JPEG in the project folder, when the project has a
    /// cover and the file is there.
    #[must_use]
    pub fn cover_file(&self) -> Option<PathBuf> {
        self.draft().cover.as_ref()?;
        let file = self.root().join(COVER_FILE);
        file.is_file().then_some(file)
    }

    /// Make the timeline's picture at `time` the cover: the picture export
    /// draws, at the canvas size. One undo step.
    pub fn set_cover_frame(&mut self, time: Micros) -> Result<(), FfiError> {
        let end = self.draft().duration.0;
        if end <= 0 {
            return Err(refused("the timeline has no picture to make a cover of"));
        }
        let cover = Cover::Frame {
            time: Micros(time.0.clamp(0, end - 1)),
        };
        self.draw_cover(&cover)?;
        self.apply(self.revision(), &[Request::SetCover { cover: Some(cover) }])?;
        Ok(())
    }

    /// Make the picture at `path` the cover, cut to the canvas's shape from
    /// its middle. The picture is copied into the project first, so the
    /// cover stays when the phone's copy goes. One undo step.
    pub fn set_cover_image(&mut self, path: &Path) -> Result<(), FfiError> {
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("jpg")
            .to_ascii_lowercase();
        let kept = self.root().join(format!("{COVER_SOURCE}.{extension}"));
        if path != kept {
            cutlass_files::copy_here(path, &kept).map_err(|error| refused(&error.to_string()))?;
        }
        let cover = Cover::Image {
            path: kept.display().to_string(),
        };
        self.draw_cover(&cover)?;
        self.apply(self.revision(), &[Request::SetCover { cover: Some(cover) }])?;
        Ok(())
    }

    /// Take the cover away. One undo step.
    pub fn clear_cover(&mut self) -> Result<(), FfiError> {
        let Some(before) = self.draft().cover.clone() else {
            return Ok(());
        };
        self.apply(self.revision(), &[Request::SetCover { cover: None }])?;
        self.follow_cover(Some(before));
        Ok(())
    }

    /// After a change that may have moved the cover away from `before`:
    /// draw the cover file again for the draft's cover, or remove it when
    /// the draft has none. A cover that does not draw is left as it was.
    pub(crate) fn follow_cover(&mut self, before: Option<Cover>) {
        let after = self.draft().cover.clone();
        if after == before {
            return;
        }
        let result = match &after {
            Some(cover) => self.draw_cover(cover),
            None => match std::fs::remove_file(self.root().join(COVER_FILE)) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                    Err(refused(&error.to_string()))
                }
                _ => Ok(()),
            },
        };
        if let Err(error) = result {
            cutlass_logger::warn!("cover file not redrawn: {error}");
        }
    }

    /// Write the cover file for `cover`.
    fn draw_cover(&mut self, cover: &Cover) -> Result<(), FfiError> {
        self.pause();
        let draft = self.draft().clone();
        let readers = self.preview.readers().clone();
        let root = self.root().to_path_buf();
        // Without a GPU the cover is drawn on the CPU, without effect clips.
        let renderer = self.preview.renderer().ok();
        let encoders = crate::export::encoders();
        cutlass_export::write_cover(
            &cutlass_export::MovieSources {
                draft: &draft,
                root: Some(&root),
                readers: &readers,
                fonts: &self.faces,
                renderer,
                encoders: &encoders,
            },
            cover,
            &root.join(COVER_FILE),
        )
        .map_err(|error| refused(&format!("the cover was not drawn: {error}")))
    }
}

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{COVER_FILE, Micros};

    use crate::PhoneCover;
    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn a_frame_cover_is_drawn_stored_and_followed_by_undo_and_redo() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        host.append(&id).unwrap();
        assert_eq!(host.cover(), None);
        host.set_cover_frame(Micros(5_000_000)).unwrap();
        assert_eq!(host.cover(), Some(PhoneCover::Frame { time_us: 1_999_999 }));
        let file = host.root().join(COVER_FILE);
        let bytes = std::fs::read(&file).unwrap();
        assert_eq!(&bytes[..2], &[0xff, 0xd8]);
        assert_eq!(host.cover_file(), Some(file.clone()));

        host.undo().unwrap();
        assert_eq!(host.cover(), None);
        assert!(!file.exists());
        host.redo().unwrap();
        assert!(file.is_file());

        host.clear_cover().unwrap();
        assert_eq!(host.cover(), None);
        assert!(!file.exists());

        host.set_cover_image(&fixture("pattern.png")).unwrap();
        assert_eq!(host.cover(), Some(PhoneCover::Picture));
        assert!(file.is_file());
        assert!(host.root().join("cover_source.png").is_file());
    }
}
