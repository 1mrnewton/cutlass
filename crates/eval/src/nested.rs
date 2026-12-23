//! The clips of a draft and of the compound clips in it, all the way down,
//! and what those clips draw or sound with that a project still lacks.
//!
//! Remove BG, AI remove, the enhanced copies, Relight, Retouch, Stabilize,
//! Auto reframe and the voice tools each play a clip from something a job
//! made, and until it is made the clip plays its own file. A clip inside a
//! compound clip asks for it as any other does, so every finder walks the
//! draft here.

use cutlass_engine::{contributes_sound, track_is_muted};
use cutlass_model::{
    Draft, DraftId, MaterialRef, Segment, SegmentId, TimeRange, TrackAttribute, matte_sources,
};

use crate::nest::{descend, skips_child};

/// A clip of a draft, or of a compound clip in it. A compound clip is not
/// one itself: its clips are.
#[derive(Clone, Copy, Debug)]
pub struct NestedClip<'a> {
    /// The draft whose rows hold the clip, where an ask looks it up.
    pub draft: &'a Draft,
    pub segment: &'a Segment,
    /// It is drawn, or cuts a clip that is: neither it nor a compound clip
    /// it is in is hidden.
    pub drawn: bool,
    /// Its sound is mixed: neither it nor a compound clip it is in is off,
    /// silent or on a muted row.
    pub heard: bool,
}

/// Every clip of `draft`, compound clips gone into all the way down. With
/// `range` only the clips played there: of a compound clip played there,
/// all. A compound played twice lists its clips twice.
#[must_use]
pub fn nested_clips<'a>(draft: &'a Draft, range: Option<&TimeRange>) -> Vec<NestedClip<'a>> {
    let mut clips = Vec::new();
    walk(draft, range, false, (true, true), &[], &mut clips);
    clips
}

/// [`nested_clips`] without the clips in the part of a compound clip that
/// is trimmed off it: of a compound clip played in `range`, the clips in
/// the stretch of it the compound plays anywhere.
pub(crate) fn played_clips<'a>(draft: &'a Draft, range: Option<&TimeRange>) -> Vec<NestedClip<'a>> {
    let mut clips = Vec::new();
    walk(draft, range, true, (true, true), &[], &mut clips);
    clips
}

fn walk<'a>(
    draft: &'a Draft,
    range: Option<&TimeRange>,
    trimmed: bool,
    (drawn, heard): (bool, bool),
    ancestors: &[DraftId],
    clips: &mut Vec<NestedClip<'a>>,
) {
    let sources = matte_sources(draft);
    for track in &draft.tracks {
        let hidden = track.attribute.contains(TrackAttribute::HIDE);
        let muted = track_is_muted(track);
        for segment in &track.segments {
            if range.is_some_and(|range| !segment.target.overlaps(range).unwrap_or(false)) {
                continue;
            }
            let drawn = drawn && ((segment.visible && !hidden) || sources.contains(&segment.id));
            let heard = heard && !muted && contributes_sound(draft, segment);
            let Some(MaterialRef::Draft(material)) =
                draft.materials.get(segment.material_id.as_str())
            else {
                clips.push(NestedClip {
                    draft,
                    segment,
                    drawn,
                    heard,
                });
                continue;
            };
            if let Some(child) = material.draft.as_deref()
                && !skips_child(draft, child, ancestors)
            {
                let chain = descend(ancestors, &draft.id);
                let played = segment.source_range.as_ref().filter(|_| trimmed);
                walk(child, played, trimmed, (drawn, heard), &chain, clips);
            }
        }
    }
}

/// Something a clip plays from that its project does not have.
#[derive(Clone, Debug, PartialEq)]
pub struct Missing<A> {
    /// The clip, which may be inside a compound clip.
    pub segment_id: SegmentId,
    /// What making it reads.
    pub ask: A,
}

/// What `ask` says each of `clips` lacks, each clip once.
pub(crate) fn missing<'a, A: PartialEq>(
    clips: impl IntoIterator<Item = NestedClip<'a>>,
    ask: impl Fn(&'a Draft, &'a Segment) -> Option<A>,
) -> Vec<Missing<A>> {
    let mut missing: Vec<Missing<A>> = Vec::new();
    for clip in clips {
        let Some(ask) = ask(clip.draft, clip.segment) else {
            continue;
        };
        let found = Missing {
            segment_id: clip.segment.id.clone(),
            ask,
        };
        if !missing.contains(&found) {
            missing.push(found);
        }
    }
    missing
}

/// The clips a picture of `draft` in `range` draws, or without a range all
/// of them, hidden ones too: a job looks ahead of what is shown.
pub(crate) fn drawn_clips<'a>(
    draft: &'a Draft,
    range: Option<&TimeRange>,
) -> impl Iterator<Item = NestedClip<'a>> {
    let all = range.is_none();
    nested_clips(draft, range)
        .into_iter()
        .filter(move |clip| all || clip.drawn)
}

/// [`drawn_clips`] for the sound of `range`.
pub(crate) fn heard_clips<'a>(
    draft: &'a Draft,
    range: Option<&TimeRange>,
) -> impl Iterator<Item = NestedClip<'a>> {
    let all = range.is_none();
    nested_clips(draft, range)
        .into_iter()
        .filter(move |clip| all || clip.heard)
}

#[cfg(test)]
pub(crate) use tests::grouped;

#[cfg(test)]
mod tests;
