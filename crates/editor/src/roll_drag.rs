//! Dragging the edge two touching clips share: the cut rolls, one clip
//! growing by what the other gives up.

use cutlass_model::{Draft, MaterialRef, Micros, Segment, SegmentId, Track};
use cutlass_session::TrimEdge;

use crate::act::frame_margin;
use crate::gesture::{GestureError, constant_speed, media_window};
use crate::hit::{Pointer, TimelineScale, time_at};
use crate::snap::snap_past;

/// Drag the cut between two touching clips to the pointer.
#[derive(Clone, Debug, PartialEq)]
pub struct RollGesture {
    pub left: SegmentId,
    pub right: SegmentId,
    pub pointer: Pointer,
    pub scale: TimelineScale,
    pub playhead: Micros,
    /// How near a snap reaches, on the timeline. Negative snaps to nothing.
    pub snap_threshold: Micros,
}

/// Where a roll puts the cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollPlan {
    pub at: Micros,
    /// The cut sits on a snap the pointer is not on.
    pub snapped: bool,
}

fn track_of<'a>(draft: &'a Draft, id: &SegmentId) -> Option<(&'a Track, &'a Segment)> {
    draft.tracks.iter().find_map(|track| {
        let segment = track.segments.iter().find(|segment| &segment.id == id)?;
        Some((track, segment))
    })
}

/// The two clips that share the `edge` of clip `id`, the earlier first.
/// `None` when nothing touches it there.
#[must_use]
pub fn touching(draft: &Draft, id: &SegmentId, edge: TrimEdge) -> Option<(SegmentId, SegmentId)> {
    let (track, segment) = track_of(draft, id)?;
    let others = || track.segments.iter().filter(|other| other.id != segment.id);
    Some(match edge {
        TrimEdge::Start => {
            let left = others().find(|other| other.target.end() == segment.target.start)?;
            (left.id.clone(), segment.id.clone())
        }
        TrimEdge::End => {
            let right = others().find(|other| other.target.start == segment.target.end())?;
            (segment.id.clone(), right.id.clone())
        }
    })
}

/// Whether two clips are cuts of one multi-camera clip. A cut that was
/// cropped alone plays a copy of the clip's material and still is one.
#[must_use]
pub fn one_multicam(draft: &Draft, left: &SegmentId, right: &SegmentId) -> bool {
    let material = |id: &SegmentId| {
        let (_, segment) = track_of(draft, id)?;
        match draft.materials.get(segment.material_id.as_str())? {
            MaterialRef::Draft(material) => Some((material, material.multicam.as_ref()?)),
            _ => None,
        }
    };
    let (Some((a, cameras)), Some((b, others))) = (material(left), material(right)) else {
        return false;
    };
    a.id == b.id
        || (!a.combination_id.is_empty()
            && a.combination_id == b.combination_id
            && cameras.angles == others.angles)
}

/// How far the footage of `segment` lets its edges go: the earliest start
/// and the latest end. `None` when nothing here bounds it.
fn reach(draft: &Draft, segment: &Segment) -> Option<(i64, i64)> {
    match draft.materials.get(segment.material_id.as_str()) {
        // A photo shows the same however long it is.
        Some(MaterialRef::Video(video)) if video.is_still() => None,
        Some(MaterialRef::Draft(compound)) => {
            let source = segment.source_range.as_ref()?;
            let speed = constant_speed(draft, segment)?;
            let length = compound
                .draft
                .iter()
                .flat_map(|inside| &inside.tracks)
                .flat_map(|track| &track.segments)
                .map(|clip| clip.target.end().0)
                .max()?;
            // Rounded towards the clip, so the mapped time is never past
            // the inside.
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let room = |micros: i64| (micros.max(0) as f64 / speed).floor() as i64;
            let (mut before, mut after) = (
                room(source.start.0),
                room(length.saturating_sub(source.end().0)),
            );
            if segment.plays_backward(&draft.materials) {
                std::mem::swap(&mut before, &mut after);
            }
            Some((
                segment.target.start.0.saturating_sub(before),
                segment.target.end().0.saturating_add(after),
            ))
        }
        _ => media_window(draft, segment),
    }
}

/// Where the cut goes: to the pointer, or a snap near it, as far as the
/// footage of both clips lets it, with a frame of each left. The edges of
/// the two clips do not pull it back to where it was. A transition that
/// needs more than a frame is the session's to refuse. This does not write
/// the draft.
pub fn roll_gesture(draft: &Draft, gesture: &RollGesture) -> Result<RollPlan, GestureError> {
    let find = |id: &SegmentId| track_of(draft, id).map(|(_, segment)| segment);
    let (Some(left), Some(right)) = (find(&gesture.left), find(&gesture.right)) else {
        return Err(GestureError::UnknownSegment);
    };
    let pointer =
        time_at(gesture.scale.pixel_size, gesture.pointer.x).ok_or(GestureError::BadScale)?;
    let snapped = snap_past(
        draft,
        pointer,
        gesture.playhead,
        gesture.snap_threshold,
        &[&gesture.left, &gesture.right],
    )
    .map(|target| target.time);
    let cut = right.target.start.0;
    let frame = frame_margin(draft).0;
    // A clip already shorter than a frame only grows.
    let mut from = left.target.start.0.saturating_add(frame).min(cut);
    let mut to = right.target.end().0.saturating_sub(frame).max(cut);
    if let Some((earliest, _)) = reach(draft, right) {
        from = from.max(earliest.min(cut));
    }
    if let Some((_, latest)) = reach(draft, left) {
        to = to.min(latest.max(cut));
    }
    let at = Micros(snapped.unwrap_or(pointer).0.clamp(from, to));
    Ok(RollPlan {
        at,
        snapped: snapped == Some(at) && at != pointer,
    })
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Angle, MaterialDraft, MaterialVideo, Multicam, TimeRange};

    use super::*;

    const SECOND: i64 = 1_000_000;

    fn clip(id: &str, material: &str, target: (i64, i64), from: i64) -> Segment {
        let mut segment = Segment::new(
            id,
            material,
            TimeRange::new(target.0 * SECOND, target.1 * SECOND),
        );
        segment.source_range = Some(TimeRange::new(from * SECOND, target.1 * SECOND));
        segment
    }

    /// Two touching cuts of a ten second multi-camera clip, the second
    /// followed by a movie after a gap.
    fn draft() -> Draft {
        let mut draft = Draft::empty("draft");
        draft.materials.videos.push(MaterialVideo {
            id: "movie".into(),
            kind: "video".to_owned(),
            path: "movie.mp4".to_owned(),
            duration: Micros(20 * SECOND),
            ..MaterialVideo::default()
        });
        let mut inside = Draft::empty("inside");
        inside.tracks[0].segments = vec![clip("a", "movie", (0, 10), 0)];
        let mut material = MaterialDraft::compound("cams".into(), "Cams", inside);
        material.multicam = Some(Multicam {
            angles: vec![Angle {
                id: "one".to_owned(),
                ..Angle::default()
            }],
            ..Multicam::default()
        });
        draft.materials.drafts.push(material);
        draft.tracks[0].segments = vec![
            clip("left", "cams", (0, 4), 1),
            clip("right", "cams", (4, 3), 5),
            clip("movie-1", "movie", (8, 2), 3),
            clip("movie-2", "movie", (10, 2), 1),
        ];
        draft
    }

    fn gesture(left: &str, right: &str, seconds: f64) -> RollGesture {
        RollGesture {
            left: left.into(),
            right: right.into(),
            pointer: Pointer {
                x: seconds * 100.0,
                y: 0.0,
            },
            scale: TimelineScale {
                lane_height: 50.0,
                pixel_size: 0.000_1,
                empty_lanes: false,
            },
            playhead: Micros(90 * SECOND),
            snap_threshold: Micros(-1),
        }
    }

    fn at(draft: &Draft, gesture: &RollGesture) -> i64 {
        roll_gesture(draft, gesture).unwrap().at.0
    }

    #[test]
    fn an_edge_names_the_two_clips_that_share_it() {
        let draft = draft();
        let pair = Some(("left".into(), "right".into()));
        assert_eq!(touching(&draft, &"left".into(), TrimEdge::End), pair);
        assert_eq!(touching(&draft, &"right".into(), TrimEdge::Start), pair);
        assert_eq!(touching(&draft, &"left".into(), TrimEdge::Start), None);
        // A gap follows it.
        assert_eq!(touching(&draft, &"right".into(), TrimEdge::End), None);
        assert_eq!(touching(&draft, &"gone".into(), TrimEdge::End), None);
    }

    #[test]
    fn cuts_of_one_clip_are_told_from_others() {
        let mut draft = draft();
        let one = |draft: &Draft, a: &str, b: &str| one_multicam(draft, &a.into(), &b.into());
        assert!(one(&draft, "left", "right"));
        assert!(!one(&draft, "right", "movie-1"));
        assert!(!one(&draft, "movie-1", "movie-2"));
        // A copy made for a crop is still the same clip; another with the
        // same angles is not.
        let mut copy = draft.materials.drafts[0].clone();
        copy.id = "copy".into();
        draft.materials.drafts.push(copy);
        draft.tracks[0].segments[1].material_id = "copy".into();
        let shared = !draft.materials.drafts[0].combination_id.is_empty();
        assert_eq!(one(&draft, "left", "right"), shared);
        draft.materials.drafts[1].combination_id = "other".to_owned();
        assert!(!one(&draft, "left", "right"));
        // Two compounds with no cameras are not.
        draft.tracks[0].segments[1].material_id = "cams".into();
        draft.materials.drafts[0].multicam = None;
        assert!(!one(&draft, "left", "right"));
    }

    #[test]
    fn a_cut_follows_the_pointer_and_leaves_a_frame_of_each_clip() {
        let draft = draft();
        let frame = frame_margin(&draft).0;
        assert_eq!(at(&draft, &gesture("left", "right", 4.5)), 4_500_000);
        assert_eq!(at(&draft, &gesture("left", "right", 0.0)), frame);
        assert_eq!(
            at(&draft, &gesture("left", "right", 60.0)),
            7 * SECOND - frame
        );
        assert_eq!(
            roll_gesture(&draft, &gesture("left", "gone", 4.0)),
            Err(GestureError::UnknownSegment)
        );
        let mut bad = gesture("left", "right", 4.0);
        bad.scale.pixel_size = 0.0;
        assert_eq!(roll_gesture(&draft, &bad), Err(GestureError::BadScale));
    }

    #[test]
    fn a_cut_stops_where_the_footage_does() {
        let mut draft = draft();
        // The second movie clip has one second before what it plays.
        assert_eq!(at(&draft, &gesture("movie-1", "movie-2", 8.2)), 9 * SECOND);
        // The left cut plays from the inside's seventh second, so it has
        // no more than three.
        draft.tracks[0].segments[0] = clip("left", "cams", (2, 2), 7);
        assert_eq!(at(&draft, &gesture("left", "right", 6.5)), 5 * SECOND);
        // At twice the speed that second passes in half a one.
        draft.tracks[0].segments[0].speed = 2.0;
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(5 * SECOND, 4 * SECOND));
        assert_eq!(at(&draft, &gesture("left", "right", 6.5)), 4_500_000);
    }

    #[test]
    fn a_cut_snaps_to_the_playhead_and_not_to_where_it_was() {
        let draft = draft();
        let mut near = gesture("left", "right", 4.05);
        near.snap_threshold = Micros(200_000);
        let plan = roll_gesture(&draft, &near).unwrap();
        assert_eq!((plan.at.0, plan.snapped), (4_050_000, false));
        near.playhead = Micros(4_200_000);
        let plan = roll_gesture(&draft, &near).unwrap();
        assert_eq!((plan.at.0, plan.snapped), (4_200_000, true));
        // A snap past the footage does not count as one.
        near.pointer.x = 695.0;
        near.playhead = Micros(7_100_000);
        assert!(!roll_gesture(&draft, &near).unwrap().snapped);
    }
}
