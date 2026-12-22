//! AI remove, as eval sees it: what a clip's filled video is made from,
//! and which filled video draws a clip.
//!
//! [`removal_ask`] names the filled video: the stretch of the clip's file
//! its timeline shows, and the clip's removal. The job follows the picks
//! through that stretch as Custom removal does (the hole), fills each
//! frame, and writes a picture for each of the file's own frames at its
//! time where `cutlass_store::removed_file` says. Once it is there, the
//! clip draws from it in preview and export alike, at any speed and
//! trim; until then it draws its own file. A clip with an enhanced copy
//! draws the copy for now.
//!
//! A photo's fill is one picture, a PNG where the video would be, made
//! from its one frame: it draws the photo wherever the clip is trimmed.

use std::path::{Path, PathBuf};

use cutlass_effects::{Matting, MattingMode, Removal, segment_removal};
use cutlass_model::{Draft, MaterialRef, Micros, SegmentId, TimeRange};
use cutlass_store::{RemoveKey, find_removed};

use crate::enhance::{EnhanceAsk, EnhanceError, clip_stretch};
use crate::matte::MatteAsk;
use crate::nested::{Missing, drawn_clips, missing};

/// How filled videos are made: the follower that finds the hole, the fill
/// model, and Cutlass's own way of borrowing from other frames. A filled
/// video made another way is not used.
pub const REMOVE_METHOD: &str = "sam2.1-hiera-tiny-1024+big-lama+borrow-3";

/// How a photo's fill is made: its hole is what the selection model shows
/// for the picks, as the user saw it while picking, filled by the fill
/// model.
pub const REMOVE_STILL_METHOD: &str = "mobile-sam+big-lama";

/// What a filled video is made from: a stretch of one file and what is
/// taken out of it.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoveAsk {
    /// The clip's file on disk.
    pub source: PathBuf,
    /// The stretch the clip shows, in the file's own time.
    pub range: TimeRange,
    /// The project's frame rate.
    pub rate: f64,
    /// The clip's settings when the job was asked for.
    pub removal: Removal,
    /// The file is a still picture: its fill is one picture, made from
    /// [`Self::range`], its first frame, whatever stretch the clip shows.
    pub still: bool,
}

impl RemoveAsk {
    /// The name its filled video is kept under.
    #[must_use]
    pub fn key(&self) -> RemoveKey {
        RemoveKey {
            source: self.source.clone(),
            method: if self.still {
                REMOVE_STILL_METHOD
            } else {
                REMOVE_METHOD
            }
            .into(),
            removal: self.removal.key(),
        }
    }

    /// The hole as Custom removal would follow it: the picks, read as what
    /// to keep.
    #[must_use]
    pub fn hole(&self) -> MatteAsk {
        MatteAsk {
            source: self.source.clone(),
            range: self.range.clone(),
            rate: self.rate,
            matting: Matting {
                mode: MattingMode::Custom,
                picks: self.removal.picks.clone(),
                ..Matting::default()
            },
            still: self.still,
        }
    }

    /// The same stretch as [`crate::EnhanceFrames`] reads it: the clip's
    /// own frames, upright.
    #[must_use]
    pub fn frames(&self) -> EnhanceAsk {
        self.hole().frames()
    }
}

/// What filling clip `segment_id` reads. Refused when the clip has no
/// removal or nothing is picked yet.
pub fn removal_ask(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
) -> Result<RemoveAsk, EnhanceError> {
    let (_, _, _, segment) = clip_stretch(draft, root, segment_id, "filled")?;
    let removal = segment_removal(draft, segment).ok_or_else(|| EnhanceError::Clip {
        reason: "the clip has no AI remove".into(),
    })?;
    removal_ask_with(draft, root, segment_id, removal)
}

/// What filling clip `segment_id` with `removal` would read, before the
/// clip has it: so a shell can tell whether a new filled video is needed.
pub fn removal_ask_with(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
    removal: Removal,
) -> Result<RemoveAsk, EnhanceError> {
    let (source, range, rate, segment) = clip_stretch(draft, root, segment_id, "filled")?;
    let still = matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Video(video)) if video.is_still()
    );
    // A photo shows one picture however long the clip: one fill draws it
    // wherever it is trimmed, as its matte does.
    #[allow(clippy::cast_possible_truncation)]
    let range = if still {
        TimeRange::new(0, (1e6 / rate).ceil().max(1.0) as i64)
    } else {
        range
    };
    if !removal.ready() {
        return Err(EnhanceError::Clip {
            reason: "AI remove has nothing picked yet".into(),
        });
    }
    Ok(RemoveAsk {
        source,
        range,
        rate,
        removal,
        still,
    })
}

/// The filled videos the clips of `draft` and of its compound clips draw
/// from that the project at `root` lacks. With `range` only those a frame
/// there shows. A clip whose file cannot be read is passed over.
#[must_use]
pub fn missing_removed(
    draft: &Draft,
    root: &Path,
    range: Option<&TimeRange>,
) -> Vec<Missing<RemoveAsk>> {
    missing(drawn_clips(draft, range), |draft, segment| {
        let ask = removal_ask(draft, Some(root), &segment.id).ok()?;
        (ask.source.is_file() && find_removed(root, &ask.key(), &ask.range).is_none())
            .then_some(ask)
    })
}

/// The filled video that draws `segment_id` and where in the file it
/// starts, when the clip has a removal and its video is in the project.
pub(crate) fn removed_copy(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
) -> Option<(PathBuf, Micros)> {
    let root = root?;
    let ask = removal_ask(draft, Some(root), segment_id).ok()?;
    let (path, held) = find_removed(root, &ask.key(), &ask.range)?;
    Some((path, held.start))
}

#[cfg(test)]
mod tests;
