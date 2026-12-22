//! Photos with their own work done, kept from one frame to the next.
//!
//! A photo is one picture for as long as its clip lasts, so its touch-up,
//! its light and its Remove BG cut give the same picture every frame. That
//! picture is made once, at the photo's own size and upright, and kept
//! here with everything it was made from; the GPU then places it like any
//! photo, so a cut-out photo that moves, turns or fades costs no more than
//! a plain one. The CPU path places the very same picture.
//!
//! One store serves a project's clips and its compounds'. It holds at most
//! [`MAX_KEPT_BYTES`], the pictures not drawn for longest going first, and
//! a picture no frame of the last revision drew goes with that revision.

use std::sync::{Mutex, MutexGuard, PoisonError};

use cutlass_effects::{Lighting, Matting, Retouch};
use cutlass_engine::DecodedFrame;
use cutlass_picture::CpuBytes;

/// The most the kept pictures hold together: ten photos at the size the
/// preview reads them, or two of 12 megapixels at the size an export does.
/// One picture larger than this is still kept, alone.
const MAX_KEPT_BYTES: usize = 128 << 20;

/// The most pictures kept of one photo: the clip as it is drawn, and its
/// subject as a body effect reads it. A light that moves makes a new one
/// each frame, which takes the place of the last.
const MAX_OF_ONE: usize = 2;

/// Everything a worked photo is made from: the photo and what is done to
/// it, in that order. A depth or a matte is the frame its file decoded to.
#[derive(Clone)]
pub(crate) struct Work {
    pub(crate) photo: CpuBytes,
    pub(crate) retouch: Option<Retouch>,
    pub(crate) light: Option<(DecodedFrame, Lighting)>,
    pub(crate) cut: Option<(DecodedFrame, Matting)>,
}

impl Work {
    /// Whether nothing is done to the photo.
    pub(crate) fn is_none(&self) -> bool {
        self.retouch.is_none() && self.light.is_none() && self.cut.is_none()
    }

    /// Whether `other` makes the same picture. The photo must be the very
    /// same bytes, which its clip holds for as long as it is open. A matte
    /// or a depth opened again is compared by what it shows.
    fn is(&self, other: &Self) -> bool {
        self.photo.shares(&other.photo)
            && self.retouch == other.retouch
            && self.light == other.light
            && self.cut == other.cut
    }
}

struct Kept {
    work: Work,
    /// The worked photo, upright.
    made: CpuBytes,
    /// The revision it was last drawn in.
    revision: u64,
}

impl Kept {
    fn bytes(&self) -> usize {
        let frame = |frame: &DecodedFrame| frame.byte_size();
        self.made.rgba().len()
            + self.work.light.as_ref().map_or(0, |(near, _)| frame(near))
            + self.work.cut.as_ref().map_or(0, |(matte, _)| frame(matte))
    }
}

#[derive(Default)]
struct State {
    /// The one drawn last is at the end.
    kept: Vec<Kept>,
    revision: u64,
}

/// The worked photos of one project.
#[derive(Default)]
pub(crate) struct WorkedPhotos {
    state: Mutex<State>,
}

impl WorkedPhotos {
    fn state(&self) -> MutexGuard<'_, State> {
        // Nothing is left half done while the lock is held.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The picture `work` makes: the kept one, or `make`'s, kept from now
    /// on. `None` when `make` cannot make it.
    pub(crate) fn picture(
        &self,
        work: Work,
        make: impl FnOnce() -> Option<CpuBytes>,
    ) -> Option<CpuBytes> {
        {
            let mut state = self.state();
            if let Some(at) = state.kept.iter().position(|kept| kept.work.is(&work)) {
                let mut kept = state.kept.remove(at);
                kept.revision = state.revision;
                let made = kept.made.clone();
                state.kept.push(kept);
                return Some(made);
            }
        }
        let made = make()?;
        let mut state = self.state();
        let revision = state.revision;
        let photo = &work.photo;
        let same = |kept: &Kept| kept.work.photo.shares(photo);
        if state.kept.iter().filter(|kept| same(kept)).count() >= MAX_OF_ONE
            && let Some(oldest) = state.kept.iter().position(same)
        {
            state.kept.remove(oldest);
        }
        state.kept.push(Kept {
            work,
            made: made.clone(),
            revision,
        });
        let mut held: usize = state.kept.iter().map(Kept::bytes).sum();
        while held > MAX_KEPT_BYTES && state.kept.len() > 1 {
            held -= state.kept.remove(0).bytes();
        }
        Some(made)
    }

    /// The project changed: what the revision before this one did not draw
    /// is dropped, as its clips are.
    pub(crate) fn next_revision(&self) {
        let mut state = self.state();
        let ended = state.revision;
        state.kept.retain(|kept| kept.revision == ended);
        state.revision += 1;
    }

    /// Drops every picture.
    pub(crate) fn clear(&self) {
        self.state().kept.clear();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.state().kept.len()
    }
}

#[cfg(test)]
mod tests;
