//! The phone media browser's picks, for the phones to hold while it is open.

use std::sync::{Arc, Mutex, PoisonError};

use cutlass_ffi::Micros;

/// What tapping a tile did.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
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

impl From<cutlass_ffi::LibraryTap> for LibraryTap {
    fn from(tap: cutlass_ffi::LibraryTap) -> Self {
        match tap {
            cutlass_ffi::LibraryTap::Added => Self::Added,
            cutlass_ffi::LibraryTap::Removed => Self::Removed,
            cutlass_ffi::LibraryTap::Replaced => Self::Replaced,
            cutlass_ffi::LibraryTap::Full => Self::Full,
        }
    }
}

/// The stretch of a video the browser adds, in the file's own microseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct ClipPart {
    pub start_us: i64,
    pub end_us: i64,
}

impl From<cutlass_ffi::ClipPart> for ClipPart {
    fn from(part: cutlass_ffi::ClipPart) -> Self {
        Self {
            start_us: part.start.0,
            end_us: part.end.0,
        }
    }
}

impl From<ClipPart> for cutlass_ffi::ClipPart {
    fn from(part: ClipPart) -> Self {
        Self {
            start: Micros(part.start_us),
            end: Micros(part.end_us),
        }
    }
}

/// The browser's picks in tap order, named by the phone library's ids.
#[derive(uniffi::Object)]
pub struct LibraryPick {
    pick: Mutex<cutlass_ffi::LibraryPick>,
}

impl LibraryPick {
    fn with<T>(&self, run: impl FnOnce(&mut cutlass_ffi::LibraryPick) -> T) -> T {
        run(&mut self.pick.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[uniffi::export]
impl LibraryPick {
    /// An empty list holding at most `most` items, or any number for 0.
    #[uniffi::constructor]
    #[must_use]
    pub fn new(most: u32) -> Arc<Self> {
        Arc::new(Self {
            pick: Mutex::new(cutlass_ffi::LibraryPick::new(most as usize)),
        })
    }

    /// Add `id` at the end, or take it out when it is picked already.
    pub fn tap(&self, id: String) -> LibraryTap {
        self.with(|pick| pick.tap(&id)).into()
    }

    /// The number on `id`'s tile, from 1, or `None` when it is not picked.
    #[must_use]
    pub fn number(&self, id: String) -> Option<u32> {
        self.with(|pick| pick.number(&id))
    }

    /// The picks in tap order.
    #[must_use]
    pub fn ids(&self) -> Vec<String> {
        self.with(|pick| pick.ids().to_vec())
    }

    /// Whether no more items can be added.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.with(|pick| pick.is_full())
    }

    /// Drop every pick and every part.
    pub fn clear(&self) {
        self.with(cutlass_ffi::LibraryPick::clear);
    }

    /// Use only `start_us..end_us` of the video `id`, whose file is
    /// `length_us` long; kept inside the file and at least a tenth of a
    /// second. Returns the part kept, which is the whole file when it
    /// covers all of it.
    pub fn set_part(&self, id: String, start_us: i64, end_us: i64, length_us: i64) -> ClipPart {
        self.with(|pick| pick.set_part(&id, Micros(start_us), Micros(end_us), Micros(length_us)))
            .into()
    }

    /// The part of `id` to use, or `None` for the whole file.
    #[must_use]
    pub fn part(&self, id: String) -> Option<ClipPart> {
        self.with(|pick| pick.part(&id)).map(Into::into)
    }
}

/// A video's length on its browser tile, such as `0:07` or `1:02:03`.
#[uniffi::export]
#[must_use]
pub fn media_length(length_us: i64) -> String {
    cutlass_ffi::media_length(Micros(length_us))
}
