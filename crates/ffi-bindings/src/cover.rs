//! The project's cover for the phones: the timeline's picture at one time
//! or a picture from the phone, drawn as the desktop draws it.

use cutlass_ffi::{Micros, PhoneCover};

use crate::{Editor, EditorError};

/// Which cover the project has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum ProjectCover {
    /// The timeline's picture at this time.
    Frame { time_us: i64 },
    /// A picture from the phone.
    Picture,
}

#[uniffi::export]
impl Editor {
    /// The project's cover; nil when none was picked.
    pub fn cover(&self) -> Result<Option<ProjectCover>, EditorError> {
        self.run(|host| {
            host.cover().map(|cover| match cover {
                PhoneCover::Frame { time_us } => ProjectCover::Frame { time_us },
                PhoneCover::Picture => ProjectCover::Picture,
            })
        })
    }

    /// The cover's JPEG file; nil when there is no cover or no file.
    pub fn cover_file(&self) -> Result<Option<String>, EditorError> {
        self.run(|host| host.cover_file().map(|file| file.display().to_string()))
    }

    /// Make the timeline's picture at `time_us` the cover. One undo step.
    pub fn set_cover_frame(&self, time_us: i64) -> Result<(), EditorError> {
        self.edit(move |host| host.set_cover_frame(Micros(time_us)))
    }

    /// Make the picture at `path` the cover, cut to the canvas from its
    /// middle. One undo step.
    pub fn set_cover_image(&self, path: String) -> Result<(), EditorError> {
        self.edit(move |host| host.set_cover_image(std::path::Path::new(&path)))
    }

    /// Take the cover away. One undo step.
    pub fn clear_cover(&self) -> Result<(), EditorError> {
        self.edit(|host| host.clear_cover())
    }
}
