//! A compound clip drawn as a group: its clips straight onto the canvas
//! below through its pose, not on its own canvas first.

use cutlass_model::{Draft, MaterialRef, SegmentId};

use super::{EditError, ensure_unlocked, locate};

/// Draw compound clip `segment_id` frameless when `on`, or as one picture
/// of its own canvas when not. Only a compound clip takes it.
pub fn set_frameless(draft: &mut Draft, segment_id: &SegmentId, on: bool) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let segment = &draft.tracks[track_index].segments[segment_index];
    if !matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Draft(_))
    ) {
        return Err(EditError::Frameless);
    }
    draft.tracks[track_index].segments[segment_index].frameless = on;
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Segment, TimeRange, TrackAttribute, TrackId};

    use crate::{EditError, Request, Session};

    fn open() -> Session {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        for (id, start) in [("a", 0), ("b", 1_000_000)] {
            draft.tracks[0].segments.push(Segment::new(
                id,
                "media",
                TimeRange::new(start, 1_000_000),
            ));
        }
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::CreateCompound {
                    segment_ids: vec!["a".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        session
    }

    fn frameless(id: &str, on: bool) -> Request {
        Request::SetFrameless {
            segment_id: id.into(),
            on,
        }
    }

    fn nest(session: &Session) -> &Segment {
        session
            .draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "nest")
            .unwrap()
    }

    #[test]
    fn a_compound_is_made_frameless_and_back_each_one_step() {
        let mut session = open();
        assert!(!nest(&session).frameless);
        session.apply(1, &[frameless("nest", true)]).unwrap();
        assert!(nest(&session).frameless);
        session.apply(2, &[frameless("nest", false)]).unwrap();
        assert!(!nest(&session).frameless);
        session.undo().unwrap();
        assert!(nest(&session).frameless);
        session.undo().unwrap();
        assert!(!nest(&session).frameless);
    }

    #[test]
    fn a_clip_that_is_not_a_compound_is_refused_and_leaves_the_draft() {
        let mut session = open();
        let before = session.draft().clone();
        let error = session.apply(1, &[frameless("b", true)]).unwrap_err();
        assert_eq!(error, EditError::Frameless);
        assert_eq!(session.draft(), &before);
        let error = session.apply(1, &[frameless("gone", true)]).unwrap_err();
        assert_eq!(error, EditError::MissingSegment);
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_compound_on_a_locked_lane_is_refused() {
        let mut session = open();
        let row = session
            .draft()
            .tracks
            .iter()
            .find(|track| track.segments.iter().any(|s| s.id.as_str() == "nest"))
            .unwrap()
            .id
            .clone();
        session
            .apply(
                1,
                &[Request::SetTrackAttribute {
                    track_id: row,
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let locked = session.draft().clone();
        let error = session.apply(2, &[frameless("nest", true)]).unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft(), &locked);
    }

    #[test]
    fn the_request_reads_from_json() {
        let request: Request =
            serde_json::from_str(r#"{"op":"set_frameless","segment_id":"nest","on":true}"#)
                .unwrap();
        assert_eq!(request, frameless("nest", true));
    }
}
