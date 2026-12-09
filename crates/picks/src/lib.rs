//! What the user picks on the preview, for every shell.
//!
//! Remove BG's Custom removal and AI remove are told what to keep or take
//! out by taps and brush strokes on some frames ([`pick`]); a tap selects
//! the object under it on that one frame with MobileSAM, and a track
//! starts from a box drawn, tapped or found by a face, body or hand
//! detector ([`select`], [`track`]). The jobs that follow picks and boxes
//! through a clip are `cutlass_vision`'s and `cutlass_eval`'s; the model
//! files they load, and where they come from, are [`models`].
//!
//! The desktop and the phones both call this, so a tap means the same on
//! each.

#![forbid(unsafe_code)]

pub mod bench;
pub mod jobs;
pub mod models;
pub mod pick;
pub mod select;
pub mod track;

use std::fmt;

use cutlass_model::{Draft, Segment, SegmentId, TrackType};

pub use models::PickModel;

/// Why a pick, a selection or a track was refused, in words for the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused(pub String);

impl Refused {
    #[must_use]
    pub fn new(reason: impl Into<String>) -> Self {
        Self(reason.into())
    }
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// Clip `id` on `draft`'s timeline and the kind of its track.
#[must_use]
pub fn placed<'a>(draft: &'a Draft, id: &SegmentId) -> Option<(&'a Segment, &'a TrackType)> {
    draft.tracks.iter().find_map(|track| {
        track
            .segments
            .iter()
            .find(|segment| &segment.id == id)
            .map(|segment| (segment, &track.kind))
    })
}
