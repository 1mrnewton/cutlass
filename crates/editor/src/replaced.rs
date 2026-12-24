//! What goes when other media takes a clip's place.
//!
//! Replace keeps a clip's edits. What was picked on the old picture itself
//! does not carry over: AI remove's picks name a spot of that picture, so
//! left on they would take the same spot out of the new one, and on a phone,
//! which fills photos only, a video put there could never be exported.

use cutlass_effects::REMOVAL;
use cutlass_model::{Draft, MaterialId, MaterialRef, SegmentId};
use cutlass_session::Request;

/// The requests to send after the one that gives clip `segment_id` other
/// media, in the same step: its AI remove comes off. None for a clip that
/// has none, or that is not in `draft`.
#[must_use]
pub fn replaced_media_requests(draft: &Draft, segment_id: &SegmentId) -> Vec<Request> {
    let removes = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
        .is_some_and(|segment| {
            segment.extra_material_refs.iter().any(|id| {
                matches!(
                    draft.materials.get(id.as_str()),
                    Some(MaterialRef::Other(raw)) if raw.kind == REMOVAL
                )
            })
        });
    if !removes {
        return Vec::new();
    }
    vec![Request::SetRemoval {
        segment_id: segment_id.clone(),
        material_id: MaterialId::new(""),
        removal: None,
    }]
}

#[cfg(test)]
mod tests {
    use cutlass_effects::{Pick, PickClick, Removal, segment_removal};
    use cutlass_model::{Draft, MaterialId, MaterialVideo, Micros, Segment, SegmentId, TimeRange};
    use cutlass_session::{Request, Session};

    use super::replaced_media_requests;

    fn removal() -> Removal {
        Removal {
            picks: vec![Pick {
                frame: Micros(0),
                clicks: vec![PickClick {
                    x: 0.5,
                    y: 0.5,
                    keep: true,
                }],
                brushes: Vec::new(),
            }],
            ..Removal::default()
        }
    }

    #[test]
    fn a_replaced_clip_loses_its_ai_remove_in_the_same_step_and_no_other_does() {
        let mut draft = Draft::empty("D");
        for id in ["old", "new"] {
            draft.materials.videos.push(MaterialVideo::new(id));
        }
        for (index, id) in ["one", "two", "bare"].into_iter().enumerate() {
            let start = i64::try_from(index).unwrap() * 1_000_000;
            let segment = Segment::new(id, "old", TimeRange::new(start, 1_000_000));
            draft.tracks[0].segments.push(segment);
        }
        let mut session = Session::open(draft);
        let put = |id: &str| Request::SetRemoval {
            segment_id: SegmentId::new(id),
            material_id: MaterialId::new(format!("removal-{id}")),
            removal: Some(removal()),
        };
        session.apply(0, &[put("one"), put("two")]).unwrap();
        let before = session.draft().clone();
        let removes = |draft: &Draft, id: &str| {
            let segment = draft.tracks[0]
                .segments
                .iter()
                .find(|segment| segment.id.as_str() == id)
                .unwrap();
            segment_removal(draft, segment).is_some()
        };

        // Nothing to send for a clip without one, or one that is not there.
        assert!(replaced_media_requests(&before, &SegmentId::new("bare")).is_empty());
        assert!(replaced_media_requests(&before, &SegmentId::new("gone")).is_empty());

        let one = SegmentId::new("one");
        let mut requests = vec![Request::ReplaceMedia {
            segment_id: one.clone(),
            material_id: MaterialId::new("new"),
            keep: cutlass_session::ReplaceKeep::default(),
        }];
        requests.extend(replaced_media_requests(&before, &one));
        session.apply(session.revision(), &requests).unwrap();
        assert!(!removes(session.draft(), "one"));
        assert!(removes(session.draft(), "two"));
        // Its record goes with it, and one undo brings both back.
        assert_eq!(session.draft().materials.common_mask.len(), 1);
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }
}
