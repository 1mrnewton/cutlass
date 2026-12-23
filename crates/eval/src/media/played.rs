//! The inside of a multi-camera clip, with the angle a cut shows marked on
//! its rows, kept from one frame to the next.
//!
//! The marks go on a copy of all that is stored inside, which for a long
//! shoot is thousands of allocations. The copy is made once a revision for
//! each angle shown, not once a frame.

use std::borrow::Cow;
use std::ops::Deref;
use std::sync::Arc;

use cutlass_model::{Draft, MaterialDraft, MaterialId, Segment};

use super::OpenClips;

/// The most copies kept: a transition on each of a few rows shows two.
const MOST: usize = 8;

/// The draft a compound clip draws.
pub(crate) enum Played<'a> {
    /// As it is stored.
    Stored(&'a Draft),
    Marked(Arc<Draft>),
}

impl Deref for Played<'_> {
    type Target = Draft;

    fn deref(&self) -> &Draft {
        match self {
            Self::Stored(draft) => draft,
            Self::Marked(draft) => draft,
        }
    }
}

/// The copies made this revision, the oldest first.
#[derive(Default)]
pub(super) struct KeptInsides(Vec<Kept>);

struct Kept {
    material: MaterialId,
    angle: Option<String>,
    inside: Arc<Draft>,
}

impl KeptInsides {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
}

impl OpenClips {
    /// [`cutlass_model::played_inside`] of `segment`, a clip of `material`
    /// in the draft of this revision.
    pub(crate) fn played<'a>(
        &mut self,
        material: &'a MaterialDraft,
        segment: &Segment,
    ) -> Option<Played<'a>> {
        if material.multicam.is_none() {
            return material.draft.as_deref().map(Played::Stored);
        }
        let known = self.played.0.iter().find(|kept| {
            kept.material == material.id && kept.angle.as_deref() == segment.angle.as_deref()
        });
        if let Some(kept) = known {
            return Some(Played::Marked(Arc::clone(&kept.inside)));
        }
        match material.played(segment)? {
            Cow::Borrowed(inside) => Some(Played::Stored(inside)),
            Cow::Owned(inside) => {
                let inside = Arc::new(inside);
                if self.played.0.len() >= MOST {
                    self.played.0.remove(0);
                }
                self.played.0.push(Kept {
                    material: material.id.clone(),
                    angle: segment.angle.clone(),
                    inside: Arc::clone(&inside),
                });
                Some(Played::Marked(inside))
            }
        }
    }
}
