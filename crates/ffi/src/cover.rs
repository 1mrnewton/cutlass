//! The project's cover for a phone: the timeline's picture at one time, or
//! a picture from the phone cut to the canvas. The cover file is drawn by
//! the export crate, as on the desktop, before the draft names it, and
//! undo or redo draws it again, so the file always shows the draft's cover.

use std::path::{Path, PathBuf};

use cutlass_model::{COVER_FILE, Cover, Micros};
use cutlass_session::Request;

use crate::{FfiError, PhoneHost};

/// A picture from the phone kept in the project folder under a name that
/// starts so and has the picture's own extension, so the cover can be drawn
/// again after undo. Each pick has a file of its own; Clear undo history
/// removes the ones no step needs (see [`crate::leftover`]).
pub(crate) const COVER_SOURCE: &str = "cover_source";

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
        let kept = self.free_cover_source(&extension);
        let result = cutlass_files::copy_here(path, &kept)
            .map_err(|error| refused(&error.to_string()))
            .and_then(|()| {
                let cover = Cover::Image {
                    path: kept.display().to_string(),
                };
                self.draw_cover(&cover)?;
                self.apply(self.revision(), &[Request::SetCover { cover: Some(cover) }])
            });
        if let Err(error) = result {
            // No step names the copy.
            let _ = std::fs::remove_file(&kept);
            return Err(error);
        }
        Ok(())
    }

    /// A file in the project for a cover picture that no other pick has, as
    /// an undo step may still name each of them.
    fn free_cover_source(&self, extension: &str) -> PathBuf {
        let mut file = self.root().join(format!("{COVER_SOURCE}.{extension}"));
        let mut count = 2_u64;
        while cutlass_files::is_taken(&file) || self.retired.contains(&file) {
            file = self
                .root()
                .join(format!("{COVER_SOURCE}_{count}.{extension}"));
            count += 1;
        }
        file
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
    use std::path::PathBuf;

    use cutlass_model::{COVER_FILE, Micros};

    use crate::tests::{Roots, Temp, fixture, still};
    use crate::{PhoneCover, PhoneHost};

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
    /// A picture of one color called `name`.
    fn plain(temp: &Temp, name: &str, color: [u8; 4]) -> PathBuf {
        let path = temp.path.join(name);
        let picture = cutlass_engine::Thumb {
            width: 64,
            height: 64,
            rgba: color.repeat(64 * 64),
        };
        std::fs::write(&path, cutlass_export::picture_jpeg(&picture).unwrap()).unwrap();
        path
    }

    /// The names of the cover pictures kept in the project.
    fn kept(host: &PhoneHost) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(host.root())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.starts_with("cover_source"))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn undo_brings_back_the_picture_a_second_one_took_the_place_of() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        host.append(&id).unwrap();
        let red = plain(&temp, "red.jpg", [255, 0, 0, 255]);
        let blue = plain(&temp, "blue.jpg", [0, 0, 255, 255]);
        let file = host.root().join(COVER_FILE);
        let drawn = || std::fs::read(&file).unwrap();

        host.set_cover_image(&red).unwrap();
        let first = drawn();
        host.set_cover_image(&blue).unwrap();
        let second = drawn();
        assert_ne!(first, second);
        host.undo().unwrap();
        assert_eq!(drawn(), first, "undo draws the first picture");
        host.redo().unwrap();
        assert_eq!(drawn(), second, "redo draws the second");

        // A picture, a frame, a picture, and back.
        host.undo().unwrap();
        host.set_cover_frame(Micros(0)).unwrap();
        host.set_cover_image(&blue).unwrap();
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(drawn(), first, "with a frame between them too");
    }

    #[test]
    fn a_picture_that_does_not_open_leaves_the_cover_and_its_copy() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        host.set_cover_image(&plain(&temp, "red.jpg", [255, 0, 0, 255]))
            .unwrap();
        let cover = host.draft().cover.clone();
        let copy = std::fs::read(host.root().join("cover_source.jpg")).unwrap();
        let broken = temp.path.join("broken.jpg");
        std::fs::write(&broken, b"not a picture").unwrap();
        assert!(host.set_cover_image(&broken).is_err());
        assert!(host.set_cover_image(&temp.path.join("none.jpg")).is_err());
        assert_eq!(host.draft().cover, cover);
        assert_eq!(kept(&host), ["cover_source.jpg"]);
        assert_eq!(
            std::fs::read(host.root().join("cover_source.jpg")).unwrap(),
            copy
        );
    }

    #[test]
    fn clearing_undo_keeps_only_the_covers_own_picture() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        for color in [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]] {
            host.set_cover_image(&plain(&temp, "one.jpg", color))
                .unwrap();
        }
        host.undo().unwrap();
        host.save().unwrap();
        assert_eq!(
            kept(&host),
            [
                "cover_source.jpg",
                "cover_source_2.jpg",
                "cover_source_3.jpg"
            ]
        );
        host.clear_undo_history().unwrap();
        assert_eq!(kept(&host), ["cover_source_2.jpg"]);
        host.clear_cover().unwrap();
        host.undo().unwrap();
        assert!(host.cover_file().is_some(), "it still draws");
        host.clear_cover().unwrap();
        host.clear_undo_history().unwrap();
        assert!(kept(&host).is_empty());
    }
}
