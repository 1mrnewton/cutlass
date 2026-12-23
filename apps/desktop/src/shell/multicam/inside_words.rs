//! What the window says when a multi-camera clip is opened, and what going
//! Back changed of its angles.

use std::collections::HashSet;

use cutlass_model::{Draft, MaterialDraft, MaterialId, Multicam, SegmentId, TrackId};

use super::list;

/// Said when a multi-camera clip is opened: its inside looks like any other
/// project, but its rows are the angles.
pub(in crate::shell) const OPENED: &str = "Each row here is one angle. A clip moved to a new row stays with its angle; deleting it takes that angle out of every cut";

fn material<'a>(draft: &'a Draft, id: &MaterialId) -> Option<&'a MaterialDraft> {
    let mut all = draft.materials.drafts.iter();
    all.find(|material| material.id == *id)
}

/// The rows of `inside` that are angles, each with the clips on it.
fn angle_rows<'a>(
    multicam: &'a Multicam,
    inside: &'a Draft,
) -> impl Iterator<Item = (&'a str, &'a TrackId, impl Iterator<Item = &'a SegmentId>)> {
    multicam.rows_played(inside).into_iter().map(|angle| {
        let clips = angle.row.segments.iter().map(|clip| &clip.id);
        (angle.angle.name.as_str(), &angle.row.id, clips)
    })
}

/// What storing the edited `inside` in the multi-camera material `id`
/// changed besides the edits themselves, from the project `before` it to the
/// one `after` it. `None` when nothing, and for any other clip.
pub(in crate::shell) fn back(
    before: &Draft,
    inside: &Draft,
    after: &Draft,
    id: &MaterialId,
) -> Option<String> {
    let (was, now) = (material(before, id)?, material(after, id)?);
    let cameras = was.multicam.as_ref()?;
    let (then, stored) = (was.draft.as_deref()?, now.draft.as_deref()?);
    let mut said = Vec::new();

    let own: HashSet<&SegmentId> = angle_rows(cameras, then)
        .flat_map(|(_, _, clips)| clips)
        .collect();
    let mut returned = Vec::new();
    let mut kept: HashSet<&SegmentId> = HashSet::new();
    if let Some(left) = &now.multicam {
        for (name, row, clips) in angle_rows(left, stored) {
            let edited = inside.tracks.iter().find(|track| track.id == *row);
            // A row the edit opened and the angle took over has the angle's
            // name only now.
            let new = then.tracks.iter().all(|track| track.id != *row);
            let mut moved = new;
            for clip in clips {
                kept.insert(clip);
                let here = edited.is_some_and(|row| row.segments.iter().any(|c| c.id == *clip));
                moved |= own.contains(clip) && !here;
            }
            if moved {
                returned.push(name);
            }
        }
    }
    if !returned.is_empty() {
        said.push(format!(
            "The clip moved off its row stays with {}, as each row is an angle",
            list(&returned)
        ));
    }

    let astray: Vec<String> = stored
        .tracks
        .iter()
        .flat_map(|row| &row.segments)
        .filter(|clip| own.contains(&clip.id) && !kept.contains(&clip.id))
        .map(|clip| crate::shell::clip_name(stored, clip))
        .collect();
    if !astray.is_empty() && now.multicam.is_some() {
        let names: Vec<&str> = astray.iter().map(String::as_str).collect();
        said.push(format!(
            "{} had no room on the row of its angle, so it plays over every cut",
            list(&names)
        ));
    }

    let gone: Vec<&cutlass_model::Angle> = cameras
        .angles
        .iter()
        .filter(|angle| {
            now.multicam
                .as_ref()
                .is_none_or(|left| left.angle(&angle.id).is_none())
        })
        .collect();
    if !gone.is_empty() {
        let names: Vec<&str> = gone.iter().map(|angle| angle.name.as_str()).collect();
        let mut words = if gone.len() == 1 {
            format!(
                "{} has no clip left, so it is not an angle any more",
                names[0]
            )
        } else {
            format!(
                "{} have no clip left, so they are not angles any more",
                list(&names)
            )
        };
        let cuts = before
            .tracks
            .iter()
            .flat_map(|row| &row.segments)
            .filter(|cut| cut.material_id == *id)
            .filter_map(|cut| cameras.shown(then, cut.angle.as_deref()))
            .filter(|shown| gone.iter().any(|angle| angle.id == shown.id))
            .count();
        let left = now.multicam.as_ref();
        let first = left.and_then(|left| left.shown(stored, None));
        if let (true, Some(first)) = (cuts > 0, first) {
            words.push_str(&match cuts {
                1 => format!("; the cut that showed it shows {} now", first.name),
                cuts => format!("; {cuts} cuts show {} instead", first.name),
            });
        }
        let kept = |cameras: &Multicam, inside: &Draft| {
            let kept = cameras.kept_sound(inside)?;
            Some((kept.id.clone(), kept.name.clone()))
        };
        if !cameras.follow
            && let Some((was, _)) = kept(cameras, then)
            && gone.iter().any(|angle| angle.id == was)
        {
            words.push_str(&match left.and_then(|left| kept(left, stored)) {
                Some((_, name)) => format!("; {name} is heard now"),
                None => "; nothing is heard now".to_owned(),
            });
        }
        said.push(words);
    }
    (!said.is_empty()).then(|| said.join(". "))
}
