//! A template whose author lets people add or remove clips: one more place
//! after a slot, or a place taken out, made inside the template clip as one
//! undo step.
//!
//! Time is opened or closed across every row of the draft inside, so a
//! text or sticker over a later clip stays over it. A new place plays the
//! same picture as the slot it follows until it is filled, and takes the
//! same kinds of media.

use cutlass_model::{Draft, Micros, Segment, SegmentId, TemplateMark, TimeRange, template_clip};
use cutlass_model::{template_group_mates, template_places, template_slots};
use cutlass_session::Request;

use crate::template_fill::{FillError, template_inside_requests};

/// Whether the template clip `clip` of `draft` lets people add and remove
/// its clips.
#[must_use]
pub fn template_flexible(draft: &Draft, clip: &SegmentId) -> bool {
    template_clip(draft, clip).is_some_and(|(material, _)| material.template_rules.flexible)
}

/// The requests that add one more place after the slot `after` inside the
/// template clip `clip`, with the id `fresh`: a copy of the slot, waiting
/// to be filled, just after it. Everything that starts at or after its end
/// moves later by its length.
pub fn template_add_place_requests(
    draft: &Draft,
    clip: &SegmentId,
    after: &SegmentId,
    fresh: &str,
) -> Result<Vec<Request>, FillError> {
    let inside = flexible_inside(draft, clip)?;
    let (track_id, slot) = find(inside, after)?;
    let Some(TemplateMark::Slot {
        takes, fit, muted, ..
    }) = slot.template_mark
    else {
        return Err(FillError::NotMarked {
            segment_id: after.clone(),
        });
    };
    let end = slot.target.end().0;
    let length = slot.target.duration.0;
    let mut changes = shifts(inside, end, length, &[]);
    let mut copy = slot.clone();
    copy.id = SegmentId::new(fresh);
    copy.target = TimeRange::new(end, length);
    copy.template_mark = Some(TemplateMark::Slot {
        takes,
        filled: false,
        group: 0,
        fit,
        muted,
        cover: None,
        shape: None,
    });
    changes.push(Request::Place {
        track_id,
        segment: Box::new(copy),
    });
    let mut requests = outer_shifts(draft, clip, length);
    requests.extend(template_inside_requests(draft, clip, &changes)?);
    Ok(requests)
}

/// The requests that take the place of the slot `slot` out of the template
/// clip `clip`: the slot and the slots filled with it, and what starts over
/// them on other rows. Everything after moves earlier by its length. The
/// last place is never taken out.
pub fn template_remove_place_requests(
    draft: &Draft,
    clip: &SegmentId,
    slot: &SegmentId,
) -> Result<Vec<Request>, FillError> {
    let inside = flexible_inside(draft, clip)?;
    let (_, segment) = find(inside, slot)?;
    let slots = template_slots(inside);
    if !slots.iter().any(|one| &one.segment_id == slot) {
        return Err(FillError::NotMarked {
            segment_id: slot.clone(),
        });
    }
    if template_places(&slots).len() <= 1 {
        return Err(FillError::Refused {
            reason: "a template keeps at least one clip".to_owned(),
        });
    }
    let start = segment.target.start.0;
    let end = segment.target.end().0;
    let mut gone: Vec<SegmentId> = vec![slot.clone()];
    gone.extend(template_group_mates(inside, slot));
    // What starts over the slot on another row belongs to it, unless it is
    // a place of its own or the music.
    for track in &inside.tracks {
        for other in &track.segments {
            let over = (start..end).contains(&other.target.start.0);
            let kept = matches!(
                other.template_mark,
                Some(TemplateMark::Slot { .. } | TemplateMark::Music)
            );
            if over && !kept && !gone.contains(&other.id) {
                gone.push(other.id.clone());
            }
        }
    }
    let mut changes: Vec<Request> = gone
        .iter()
        .map(|segment_id| Request::Remove {
            segment_id: segment_id.clone(),
        })
        .collect();
    changes.extend(shifts(inside, end, start - end, &gone));
    let mut requests = template_inside_requests(draft, clip, &changes)?;
    requests.extend(outer_shifts(draft, clip, start - end));
    Ok(requests)
}

/// Moves for the clips after the template clip `clip` on its own row, by
/// what `by` of time inside it is on the timeline, so it has room to grow
/// or leaves no gap when it shrinks. A clip that shows only part of its
/// template does not change length, so nothing moves for it.
fn outer_shifts(draft: &Draft, clip: &SegmentId, by: i64) -> Vec<Request> {
    let Some((track, segment)) = draft.tracks.iter().find_map(|track| {
        track
            .segments
            .iter()
            .find(|segment| &segment.id == clip)
            .map(|segment| (track, segment))
    }) else {
        return Vec::new();
    };
    let whole = template_clip(draft, clip).is_some_and(|(material, _)| {
        let length = material
            .draft
            .as_deref()
            .map_or(0, |inside| cutlass_model::template_length(inside).0);
        segment
            .source_range
            .as_ref()
            .is_none_or(|window| window.start.0 == 0 && window.duration.0 == length)
    });
    if !whole || segment.speed <= 0.0 {
        return Vec::new();
    }
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let shown = (by as f64 / segment.speed).round() as i64;
    let end = segment.target.end().0;
    let mut later: Vec<&Segment> = track
        .segments
        .iter()
        .filter(|other| other.id != *clip && other.target.start.0 >= end)
        .collect();
    later.sort_by_key(|other| other.target.start.0);
    if shown > 0 {
        later.reverse();
    }
    later
        .into_iter()
        .map(|other| Request::Move {
            segment_id: other.id.clone(),
            track_id: track.id.clone(),
            start: Micros(other.target.start.0 + shown),
        })
        .collect()
}

/// The draft inside `clip`, when its author lets people change its clips.
fn flexible_inside<'a>(draft: &'a Draft, clip: &SegmentId) -> Result<&'a Draft, FillError> {
    let (material, inside) = template_clip(draft, clip).ok_or_else(|| FillError::NotMarked {
        segment_id: clip.clone(),
    })?;
    if !material.template_rules.flexible {
        return Err(FillError::Refused {
            reason: "this template keeps its clips as they are".to_owned(),
        });
    }
    Ok(inside)
}

fn find<'a>(
    inside: &'a Draft,
    segment_id: &SegmentId,
) -> Result<(cutlass_model::TrackId, &'a Segment), FillError> {
    inside
        .tracks
        .iter()
        .find_map(|track| {
            track
                .segments
                .iter()
                .find(|segment| &segment.id == segment_id)
                .map(|segment| (track.id.clone(), segment))
        })
        .ok_or_else(|| FillError::NotMarked {
            segment_id: segment_id.clone(),
        })
}

/// Moves for every clip that starts at or after `from`, by `by`, leaving
/// out `skip`. Each row's clips move in the order that never lands one on
/// another: last first when moving later, first first when moving earlier.
fn shifts(inside: &Draft, from: i64, by: i64, skip: &[SegmentId]) -> Vec<Request> {
    let mut moves = Vec::new();
    for track in &inside.tracks {
        let mut later: Vec<&Segment> = track
            .segments
            .iter()
            .filter(|segment| segment.target.start.0 >= from && !skip.contains(&segment.id))
            .collect();
        later.sort_by_key(|segment| segment.target.start.0);
        if by > 0 {
            later.reverse();
        }
        moves.extend(later.into_iter().map(|segment| Request::Move {
            segment_id: segment.id.clone(),
            track_id: track.id.clone(),
            start: Micros(segment.target.start.0 + by),
        }));
    }
    moves
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialId, MaterialText, MaterialVideo, MetaType, Micros, Segment, SegmentId,
        SlotTakes, TemplateMark, TemplateRules, TimeRange, Track, TrackFlag, TrackType,
        template_clip, template_material, template_places, template_slots,
    };
    use cutlass_session::Session;

    use super::*;

    /// A project holding one template clip of three photo slots a second
    /// each, a title over the second and music under all of it.
    fn project(flexible: bool) -> (Draft, SegmentId) {
        let mut inside = Draft::empty("inside");
        let mut photo = MaterialVideo::new("p");
        photo.kind = MetaType::Photo.as_str().to_owned();
        photo.width = 16;
        photo.height = 16;
        photo.duration = Micros(10_000_000);
        inside.materials.videos.push(photo);
        for (index, id) in ["a", "b", "c"].into_iter().enumerate() {
            let start = i64::try_from(index).unwrap() * 1_000_000;
            let mut slot = Segment::new(id, "p", TimeRange::new(start, 1_000_000));
            slot.source_range = Some(TimeRange::new(0, 1_000_000));
            slot.template_mark = Some(TemplateMark::slot(SlotTakes::Photo));
            inside.tracks[0].segments.push(slot);
        }
        inside.materials.texts.push(MaterialText::new("words"));
        let mut title = Segment::new("t", "words", TimeRange::new(1_000_000, 1_000_000));
        title.template_mark = Some(TemplateMark::Text);
        let mut row = Track::main("text");
        row.kind = TrackType::Text;
        row.flag = TrackFlag::None;
        row.segments.push(title);
        inside.tracks.push(row);
        inside.duration = Micros(3_000_000);
        let mut draft = Draft::empty("project");
        let material = template_material(
            MaterialId::new("tpl"),
            "Trip",
            inside,
            TemplateRules {
                flexible,
                ..TemplateRules::default()
            },
        );
        draft.materials.drafts.push(material);
        draft.tracks[0]
            .segments
            .push(Segment::new("clip", "tpl", TimeRange::new(0, 3_000_000)));
        // A colour clip right after it.
        draft
            .materials
            .material_colors
            .push(cutlass_model::MaterialColorConfig {
                id: "color".into(),
                is_color_clip: true,
                ..cutlass_model::MaterialColorConfig::default()
            });
        draft.tracks[0].segments.push(Segment::new(
            "next",
            "color",
            TimeRange::new(3_000_000, 1_000_000),
        ));
        draft.duration = Micros(4_000_000);
        (draft, SegmentId::new("clip"))
    }

    fn apply(draft: &Draft, requests: &[Request]) -> Draft {
        let mut session = Session::open(draft.clone());
        session.apply(session.revision(), requests).unwrap();
        session.draft().clone()
    }

    fn inside(draft: &Draft) -> Draft {
        template_clip(draft, &SegmentId::new("clip"))
            .unwrap()
            .1
            .clone()
    }

    fn start_of(draft: &Draft, id: &str) -> i64 {
        draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == id)
            .unwrap()
            .target
            .start
            .0
    }

    #[test]
    fn a_place_added_after_a_slot_pushes_the_rest_later_and_waits_to_be_filled() {
        let (draft, clip) = project(true);
        assert!(template_flexible(&draft, &clip));
        let requests =
            template_add_place_requests(&draft, &clip, &SegmentId::new("tpl.a"), "a.extra")
                .unwrap();
        let after = apply(&draft, &requests);
        let inside = inside(&after);
        assert_eq!(template_places(&template_slots(&inside)).len(), 4);
        assert_eq!(start_of(&inside, "a.extra"), 1_000_000);
        assert_eq!(start_of(&inside, "tpl.b"), 2_000_000);
        assert_eq!(start_of(&inside, "tpl.c"), 3_000_000);
        // The title over the second clip stays over it.
        assert_eq!(start_of(&inside, "tpl.t"), 2_000_000);
        // The clip plays all of it.
        let outer = &after.tracks[0].segments[0];
        assert_eq!(outer.target.duration, Micros(4_000_000));
        // The clip after it on the timeline moved to make room.
        assert_eq!(start_of(&after, "next"), 4_000_000);
        let added = template_slots(&inside)
            .into_iter()
            .find(|slot| slot.segment_id.as_str() == "a.extra")
            .unwrap();
        assert!(!added.filled);
    }

    #[test]
    fn a_place_taken_out_closes_its_time_and_takes_what_was_over_it() {
        let (draft, clip) = project(true);
        let requests =
            template_remove_place_requests(&draft, &clip, &SegmentId::new("tpl.b")).unwrap();
        let after = apply(&draft, &requests);
        let inside = inside(&after);
        assert_eq!(template_places(&template_slots(&inside)).len(), 2);
        assert_eq!(start_of(&inside, "tpl.c"), 1_000_000);
        // The title over it went with it.
        assert!(
            inside
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .all(|segment| segment.id.as_str() != "tpl.t")
        );
        assert_eq!(
            after.tracks[0].segments[0].target.duration,
            Micros(2_000_000)
        );
        assert_eq!(start_of(&after, "next"), 2_000_000);
        // The last place stays.
        let one = apply(
            &after,
            &template_remove_place_requests(&after, &clip, &SegmentId::new("tpl.a")).unwrap(),
        );
        assert!(matches!(
            template_remove_place_requests(&one, &clip, &SegmentId::new("tpl.c")),
            Err(FillError::Refused { .. })
        ));
    }

    #[test]
    fn a_template_that_keeps_its_clips_refuses_both() {
        let (draft, clip) = project(false);
        assert!(!template_flexible(&draft, &clip));
        assert!(matches!(
            template_add_place_requests(&draft, &clip, &SegmentId::new("tpl.a"), "x"),
            Err(FillError::Refused { .. })
        ));
        assert!(matches!(
            template_remove_place_requests(&draft, &clip, &SegmentId::new("tpl.a")),
            Err(FillError::Refused { .. })
        ));
    }
}
