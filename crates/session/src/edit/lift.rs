//! Lift: a picture clip's copy on its own lane, to carry an object of the
//! shot across a cut.
//!
//! The copy plays the same footage at the same times, framed and posed as
//! the clip is, so where the two overlap it lies exactly on the clip. It
//! may start before the clip and run past it over the footage around it.
//! It leaves behind what belongs to the clip's place on its row: its
//! masks, its transition, its in, out and loop animations, its markers and
//! its beats. A cut-out mask given with the lift is its first mask.

use cutlass_effects::{Mask, MaskArt};
use cutlass_model::{
    Draft, MaterialId, MaterialRef, Micros, SegmentId, TrackId, TrackType, segment_beats,
    segment_time_mark,
};

use super::{EditError, ensure_unlocked, locate};

pub struct Lift<'a> {
    pub segment_id: &'a SegmentId,
    pub lift_id: &'a SegmentId,
    pub track_id: &'a TrackId,
    pub start: Micros,
    pub end: Micros,
    pub mask: Option<&'a Mask>,
    pub art: Option<&'a MaskArt>,
}

pub fn lift(draft: &mut Draft, lift: &Lift<'_>) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, lift.segment_id)?;
    let row = &draft.tracks[track_index];
    if !matches!(row.kind, TrackType::Video) {
        return Err(EditError::NotVideo);
    }
    let segment = &row.segments[segment_index];
    let mut copy = super::trim::reach(draft, segment, lift.start, lift.end)?;
    copy.id = lift.lift_id.clone();
    let materials = &draft.materials;
    let mut left: Vec<MaterialId> = segment_time_mark(materials, segment)
        .into_iter()
        .chain(segment_beats(materials, segment))
        .map(|raw| raw.id.clone())
        .collect();
    left.extend(
        materials
            .common_mask
            .iter()
            .map(|raw| raw.id.clone())
            .filter(|id| segment.extra_material_refs.contains(id)),
    );
    copy.extra_material_refs.retain(|id| {
        !left.contains(id)
            && !matches!(
                materials.get(id.as_str()),
                Some(MaterialRef::Transition(_) | MaterialRef::Animations(_))
            )
    });
    // Its own lane just above the clip's, or the named lane where it has room.
    if !draft.tracks.iter().any(|track| &track.id == lift.track_id) {
        super::track::insert_track_at(draft, lift.track_id, &TrackType::Video, track_index)?;
    }
    let lane = draft
        .tracks
        .iter()
        .find(|track| &track.id == lift.track_id)
        .ok_or_else(|| EditError::missing_track(lift.track_id))?;
    ensure_unlocked(lane.attribute)?;
    if !matches!(lane.kind, TrackType::Video) {
        return Err(EditError::LaneKind);
    }
    super::place::place(draft, lift.track_id, copy)?;
    if let Some(mask) = lift.mask {
        let record = MaterialId::new(format!("{}-mask", lift.lift_id));
        super::mask::set_mask(draft, lift.lift_id, &record, Some(mask), lift.art)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_effects::{Mask, MaskShape, segment_masks};
    use cutlass_model::{Micros, Segment, SegmentId, TimeRange, TrackId, TrackType, put_key};

    use super::{Lift, lift};
    use crate::edit::{EditError, masks::add_mask, test_draft};

    const X: &str = "KFTypePositionX";

    /// Clip `a` of media `v` (10 s long) from 2 s to 4 s on main, playing
    /// its footage from 5 s, moving across over its length, with a mask.
    fn shot() -> cutlass_model::Draft {
        let mut draft = test_draft("D");
        draft.materials.videos[3].duration = Micros(10_000_000);
        let mut a = Segment::new("a", "v", TimeRange::new(2_000_000, 2_000_000));
        a.source_range = Some(TimeRange::new(5_000_000, 2_000_000));
        put_key(&mut a, X, Micros(0), 0.0);
        put_key(&mut a, X, Micros(2_000_000), 1.0);
        draft.tracks[0].segments.push(a);
        add_mask(
            &mut draft,
            &SegmentId::new("a"),
            &"a-mask".into(),
            &Mask::new(MaskShape::Circle),
            None,
            false,
        )
        .unwrap();
        draft
    }

    fn lifted(start: i64, end: i64, mask: Option<&Mask>) -> Lift<'static> {
        let ids: &'static (SegmentId, SegmentId, TrackId) = Box::leak(Box::new((
            SegmentId::new("a"),
            SegmentId::new("up"),
            TrackId::new("carry"),
        )));
        let mask = mask.map(|mask| &*Box::leak(Box::new(*mask)));
        Lift {
            segment_id: &ids.0,
            lift_id: &ids.1,
            track_id: &ids.2,
            start: Micros(start),
            end: Micros(end),
            mask,
            art: None,
        }
    }

    #[test]
    fn a_lift_lies_on_its_shot_and_reaches_before_and_after_it() {
        let mut draft = shot();
        let rect = Mask::new(MaskShape::Rectangle);
        lift(&mut draft, &lifted(1_000_000, 4_500_000, Some(&rect))).unwrap();
        // Its own video lane, just above the shot's row.
        assert_eq!(draft.tracks[0].id.as_str(), "carry");
        assert!(matches!(draft.tracks[0].kind, TrackType::Video));
        assert!(draft.tracks[1].is_main());
        let up = &draft.tracks[0].segments[0];
        assert_eq!(up.target, TimeRange::new(1_000_000, 3_500_000));
        // A second earlier on the timeline is a second earlier in the footage.
        assert_eq!(up.source_range, Some(TimeRange::new(4_000_000, 3_500_000)));
        // The keys stay on the moments they were set on.
        let offsets: Vec<i64> = up
            .common_keyframes
            .iter()
            .find(|group| group.property_type == X)
            .unwrap()
            .keyframe_list
            .iter()
            .map(|key| key.time_offset.0)
            .collect();
        assert_eq!(offsets, [1_000_000, 3_000_000]);
        // The shot's mask stays with the shot; the lift has its cut-out.
        let masks = segment_masks(&draft, up);
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].mask.shape, MaskShape::Rectangle);
        let shot_masks = segment_masks(&draft, &draft.tracks[1].segments[0]);
        assert_eq!(shot_masks[0].mask.shape, MaskShape::Circle);
    }

    #[test]
    fn a_lift_past_its_footage_is_refused_but_a_still_reaches_anywhere() {
        let mut draft = shot();
        let before = draft.clone();
        // 2 s before the shot is 3 s into the footage, but 6 s is before it.
        assert_eq!(
            lift(&mut draft, &lifted(0, 9_000_000, None)),
            Err(EditError::SourceBounds)
        );
        assert_eq!(draft.tracks.len(), before.tracks.len());
        draft.materials.videos[3].kind = cutlass_model::MetaType::Photo.as_str().to_owned();
        lift(&mut draft, &lifted(0, 9_000_000, None)).unwrap();
        let up = &draft.tracks[0].segments[0];
        assert_eq!(up.target, TimeRange::new(0, 9_000_000));
    }
}
