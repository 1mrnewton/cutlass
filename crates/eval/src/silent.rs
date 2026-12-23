//! Whether an edit can be heard.
//!
//! Switching the camera a multi-camera clip shows cuts the clip and changes
//! what is drawn, and with one camera's sound kept all through it changes
//! nothing that is heard. Playback asks here so its sound runs on.

use std::collections::HashSet;

use cutlass_model::{Draft, MaterialRef, Segment, SegmentId, TimeRange, Track};

/// Whether `after` is `before` with nothing changed but the cameras its
/// multi-camera clips show, where they are cut to, and what they are
/// called, so that both sound the same all through.
///
/// `false` means only that this did not find them alike: a change to
/// anything else is not looked into.
#[must_use]
pub fn sounds_same(before: &Draft, after: &Draft) -> bool {
    // Both hold the same rows, or nothing below can match.
    if before.id != after.id || before.tracks.len() != after.tracks.len() {
        return false;
    }
    if !before
        .materials
        .drafts
        .iter()
        .any(|material| material.multicam.is_some())
    {
        return before == after;
    }
    as_heard(before) == as_heard(after)
}

/// `draft` with what is only seen of its multi-camera clips taken out.
fn as_heard(draft: &Draft) -> Draft {
    let mut heard = draft.clone();
    let mut cameras = HashSet::new();
    let mut follow = HashSet::new();
    for material in &mut heard.materials.drafts {
        let Some(multicam) = &mut material.multicam else {
            continue;
        };
        cameras.insert(material.id.clone());
        if multicam.follow {
            follow.insert(material.id.clone());
        }
        for angle in &mut multicam.angles {
            angle.name.clear();
        }
        for row in material
            .draft
            .iter_mut()
            .flat_map(|inside| &mut inside.tracks)
        {
            row.name.clear();
            row.is_default_name = false;
        }
    }
    let linked: HashSet<&str> = draft
        .relationships
        .iter()
        .flat_map(|relationship| &relationship.id_to_id)
        .flat_map(|pair| [pair.owner.as_str(), pair.dependent.as_str()])
        .collect();
    let mut tracks = std::mem::take(&mut heard.tracks);
    for row in &mut tracks {
        if row
            .segments
            .iter()
            .any(|clip| cameras.contains(&clip.material_id))
        {
            for clip in &mut row.segments {
                if cameras.contains(&clip.material_id) && !follow.contains(&clip.material_id) {
                    clip.angle = None;
                }
            }
            join(draft, row, |clip| cameras.contains(&clip.material_id));
            for clip in &mut row.segments {
                // Which of a clip's cuts gave the whole its id is not
                // heard, unless another clip's sound hangs on that id.
                if cameras.contains(&clip.material_id)
                    && sounds_plain(draft, clip)
                    && !linked.contains(clip.id.as_str())
                {
                    clip.id = SegmentId::new("");
                }
            }
        }
    }
    heard.tracks = tracks;
    heard
}

/// Join the cuts of `row` that play on from one another into one clip
/// each, as they were before they were cut.
fn join(draft: &Draft, row: &mut Track, multicam: impl Fn(&Segment) -> bool) {
    let mut joined: Vec<Segment> = Vec::with_capacity(row.segments.len());
    for clip in row.segments.drain(..) {
        if let Some(last) = joined.last_mut()
            && multicam(&clip)
            && plays_on(draft, last, &clip)
            // Cuts too long to add up are not one clip's.
            && let Some(long) = last
                .target
                .duration
                .0
                .checked_add(clip.target.duration.0)
        {
            last.target.duration.0 = long;
            // Each cut plays as much as it lasts: see `sounds_plain`.
            if let Some(source) = &mut last.source_range {
                source.duration.0 = long;
            }
            // The transition out of the last cut leads out of the clip.
            last.extra_material_refs = clip.extra_material_refs;
        } else {
            joined.push(clip);
        }
    }
    row.segments = joined;
}

/// Whether `clip` sounds as its inside does, with nothing of its own that
/// sounds different for a cut: a fade or a voice starts over in each clip,
/// and a speed other than 1 is stretched in each.
fn sounds_plain(draft: &Draft, clip: &Segment) -> bool {
    let one = |speed: f64| speed.to_bits() == 1.0_f64.to_bits();
    clip.source_range
        .as_ref()
        .is_some_and(|source| source.duration == clip.target.duration)
        && one(clip.speed)
        && !clip.reverse
        && clip.common_keyframes.is_empty()
        && clip.keyframe_refs.is_empty()
        && clip
            .extra_material_refs
            .iter()
            .all(|id| match draft.materials.get(id.as_str()) {
                Some(MaterialRef::Speed(speed)) => speed.curve_speed.is_none() && one(speed.speed),
                Some(
                    MaterialRef::Transition(_)
                    | MaterialRef::Canvas(_)
                    | MaterialRef::Animations(_)
                    | MaterialRef::Effect(_)
                    | MaterialRef::VideoEffect(_)
                    | MaterialRef::Hsl(_),
                ) => true,
                _ => false,
            })
}

/// Whether `next` is the rest of `clip`, cut off it, and cannot be told
/// from it by ear.
fn plays_on(draft: &Draft, clip: &Segment, next: &Segment) -> bool {
    let end = |range: &TimeRange| range.start.0.checked_add(range.duration.0);
    let (Some(source), Some(more)) = (&clip.source_range, &next.source_range) else {
        return false;
    };
    if !sounds_plain(draft, clip)
        || !sounds_plain(draft, next)
        || end(&clip.target) != Some(next.target.start.0)
        || end(source) != Some(more.start.0)
    {
        return false;
    }
    let mut rest = next.extra_material_refs.clone();
    rest.retain(|id| {
        !matches!(
            draft.materials.get(id.as_str()),
            Some(MaterialRef::Transition(_))
        )
    });
    let as_cut = Segment {
        id: clip.id.clone(),
        target: clip.target.clone(),
        source_range: clip.source_range.clone(),
        extra_material_refs: rest,
        ..next.clone()
    };
    as_cut == *clip
}

#[cfg(test)]
mod tests;
