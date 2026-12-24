//! The clips of a draft and of the compound clips in it, all the way down,
//! and what those clips draw or sound with that a project still lacks.
//!
//! Remove BG, AI remove, the enhanced copies, Relight, Retouch, Stabilize,
//! Auto reframe and the voice tools each play a clip from something a job
//! made, and until it is made the clip plays its own file. A clip inside a
//! compound clip asks for it as any other does, so every finder walks the
//! draft here.

use cutlass_engine::contributes_sound;
use cutlass_model::{
    Draft, DraftId, MaterialRef, Micros, PlayedRows, Segment, SegmentId, TimeRange, matte_sources,
};

use crate::nest::{MAX_WALKED_COMPOUNDS, descend, skips_child, take};

/// A clip of a draft, or of a compound clip in it. A compound clip is not
/// one itself: its clips are.
#[derive(Clone, Copy, Debug)]
pub struct NestedClip<'a> {
    /// The draft whose rows hold the clip, where an ask looks it up.
    pub draft: &'a Draft,
    pub segment: &'a Segment,
    /// It is drawn, or cuts a clip that is: neither it nor a compound clip
    /// it is in is hidden, nor is it on an angle its multi-camera clip does
    /// not show.
    pub drawn: bool,
    /// Its sound is mixed: neither it nor a compound clip it is in is off,
    /// silent or on a muted row, nor is it on an angle its multi-camera
    /// clip does not sound.
    pub heard: bool,
}

/// Every clip of `draft`, compound clips gone into all the way down. With
/// `range` only the clips played there: of a compound clip played there,
/// all. A compound played twice lists its clips twice, and no more of them
/// are gone into than [`MAX_WALKED_COMPOUNDS`].
#[must_use]
pub fn nested_clips<'a>(draft: &'a Draft, range: Option<&TimeRange>) -> Vec<NestedClip<'a>> {
    let mut clips = Vec::new();
    let mut left = MAX_WALKED_COMPOUNDS;
    walk(
        draft,
        &PlayedRows::plain(),
        (range, Inside::All),
        (true, true),
        &[],
        &mut left,
        &mut clips,
    );
    clips
}

/// [`nested_clips`] without the clips in the part of a compound clip that
/// is trimmed off it: of a compound clip played in `range`, the clips in
/// the stretch of it the compound plays anywhere.
pub(crate) fn played_clips<'a>(draft: &'a Draft, range: Option<&TimeRange>) -> Vec<NestedClip<'a>> {
    let mut clips = Vec::new();
    let mut left = MAX_WALKED_COMPOUNDS;
    walk(
        draft,
        &PlayedRows::plain(),
        (range, Inside::Untrimmed),
        (true, true),
        &[],
        &mut left,
        &mut clips,
    );
    clips
}

/// Which clips of a compound clip played in a range are listed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Inside {
    All,
    /// Those in the stretch of it the compound clip plays anywhere.
    Untrimmed,
    /// Those it plays in that range itself.
    Played,
}

/// The part of its own draft the compound clip `segment` of `draft` plays
/// in `range` of the timeline, at its speed and in its direction. `None`
/// when it plays nothing there.
fn played_inside(draft: &Draft, segment: &Segment, range: &TimeRange) -> Option<TimeRange> {
    let map = cutlass_engine::placement_of(draft, segment).ok()?;
    let own = &map.target;
    let first = range.start.0.max(own.start.0);
    let end = |range: &TimeRange| range.start.0.saturating_add(range.duration.0);
    let last = end(range).min(end(own)).checked_sub(1)?;
    if last < first {
        return None;
    }
    let at = |time: i64| Some(cutlass_engine::map_timeline(&map, Micros(time)).ok()?.0);
    // Its time only ever runs one way, so the ends hold the rest between.
    let (one, other) = (at(first)?, at(last)?);
    let (from, to) = (one.min(other), one.max(other));
    Some(TimeRange::new(from, (to - from).saturating_add(1)))
}

fn walk<'a>(
    draft: &'a Draft,
    rows: &PlayedRows<'_>,
    (range, inside): (Option<&TimeRange>, Inside),
    (drawn, heard): (bool, bool),
    ancestors: &[DraftId],
    left: &mut u32,
    clips: &mut Vec<NestedClip<'a>>,
) {
    let sources = matte_sources(draft);
    for track in &draft.tracks {
        let hidden = !rows.drawn(track);
        let muted = !rows.heard(track);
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
                && take(left)
            {
                let chain = descend(ancestors, &draft.id);
                let part = match (inside, range) {
                    (Inside::Played, Some(range)) => {
                        let Some(part) = played_inside(draft, segment, range) else {
                            continue;
                        };
                        Some(part)
                    }
                    (Inside::Untrimmed, _) => segment.source_range.clone(),
                    _ => None,
                };
                let rows = PlayedRows::of(material, segment);
                walk(
                    child,
                    &rows,
                    (part.as_ref(), inside),
                    (drawn, heard),
                    &chain,
                    left,
                    clips,
                );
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

/// The clips a picture of `draft` in `range` draws, a compound clip's only
/// where it plays them in that range: what is about to be needed, and no
/// more of a long compound clip than that.
pub(crate) fn drawn_soon<'a>(
    draft: &'a Draft,
    range: &TimeRange,
) -> impl Iterator<Item = NestedClip<'a>> {
    let mut clips = Vec::new();
    let mut left = MAX_WALKED_COMPOUNDS;
    walk(
        draft,
        &PlayedRows::plain(),
        (Some(range), Inside::Played),
        (true, true),
        &[],
        &mut left,
        &mut clips,
    );
    clips.into_iter().filter(|clip| clip.drawn)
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
