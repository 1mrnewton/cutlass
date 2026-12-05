//! A clip's track matte: another picture clip of the same draft whose
//! picture decides where it shows.

use cutlass_model::{Draft, Matte, MatteMode, SegmentId, TrackType};

use super::{EditError, ensure_unlocked, locate};

/// Whether a clip on a lane of `kind` has a picture of its own.
fn pictured(kind: &TrackType) -> bool {
    matches!(
        kind,
        TrackType::Video
            | TrackType::Mixed
            | TrackType::Sticker
            | TrackType::Text
            | TrackType::Composition
    )
}

/// Take `source` as the matte of `segment_id`, by `mode`, inverted with
/// `invert`; `None` takes the matte off. Both must be picture clips of
/// this draft, and not the same clip.
pub fn set_matte(
    draft: &mut Draft,
    segment_id: &SegmentId,
    source: Option<&SegmentId>,
    mode: MatteMode,
    invert: bool,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    let Some(source) = source else {
        draft.tracks[track_index].segments[segment_index].matte = None;
        return Ok(());
    };
    if !pictured(&track.kind) || source == segment_id {
        return Err(EditError::Matte);
    }
    let (source_track, _) = locate(draft, source).map_err(|_| EditError::Matte)?;
    if !pictured(&draft.tracks[source_track].kind) {
        return Err(EditError::Matte);
    }
    draft.tracks[track_index].segments[segment_index].matte =
        Some(Matte::new(source.clone(), mode, invert));
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        MatteMode, Segment, SegmentId, TimeRange, Track, TrackAttribute, TrackId, TrackType,
    };

    use crate::{EditError, Request, Session};

    fn open() -> Session {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("card", "media", TimeRange::new(0, 1_000_000)));
        let mut shapes = Track::main("shapes");
        shapes.kind = TrackType::Sticker;
        shapes
            .segments
            .push(Segment::new("screen", "pic", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(shapes);
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("music", "song", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        Session::open(draft)
    }

    fn matte(source: Option<&str>, mode: MatteMode, invert: bool) -> Request {
        Request::SetMatte {
            segment_id: "card".into(),
            source_id: source.map(SegmentId::new),
            mode,
            invert,
        }
    }

    #[test]
    fn a_matte_is_stored_changed_and_taken_off_each_one_step() {
        let mut session = open();
        session
            .apply(0, &[matte(Some("screen"), MatteMode::Alpha, false)])
            .unwrap();
        let stored = session.draft().tracks[0].segments[0].matte.clone().unwrap();
        assert_eq!(stored.source, SegmentId::new("screen"));
        assert_eq!(stored.mode, MatteMode::Alpha);
        assert!(!stored.invert);
        session
            .apply(1, &[matte(Some("screen"), MatteMode::Luma, true)])
            .unwrap();
        let stored = session.draft().tracks[0].segments[0].matte.clone().unwrap();
        assert_eq!((stored.mode, stored.invert), (MatteMode::Luma, true));
        session
            .apply(2, &[matte(None, MatteMode::Alpha, false)])
            .unwrap();
        assert!(session.draft().tracks[0].segments[0].matte.is_none());
        session.undo().unwrap();
        assert!(session.draft().tracks[0].segments[0].matte.is_some());
        session.undo().unwrap();
        session.undo().unwrap();
        assert!(session.draft().tracks[0].segments[0].matte.is_none());
    }

    #[test]
    fn a_matte_from_itself_nothing_or_a_sound_is_refused_and_leaves_the_draft() {
        let mut session = open();
        let before = session.draft().clone();
        for source in ["card", "gone", "music"] {
            let error = session
                .apply(0, &[matte(Some(source), MatteMode::Alpha, false)])
                .unwrap_err();
            assert_eq!(error, EditError::Matte, "{source}");
            assert_eq!(session.draft(), &before);
        }
        let error = session
            .apply(
                0,
                &[Request::SetMatte {
                    segment_id: "music".into(),
                    source_id: Some("screen".into()),
                    mode: MatteMode::Alpha,
                    invert: false,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::Matte);
        let error = session
            .apply(
                0,
                &[Request::SetMatte {
                    segment_id: "nobody".into(),
                    source_id: Some("screen".into()),
                    mode: MatteMode::Alpha,
                    invert: false,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::MissingSegment);
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_matte_on_a_locked_lane_is_refused() {
        let mut session = open();
        session
            .apply(
                0,
                &[Request::SetTrackAttribute {
                    track_id: TrackId::new("main"),
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let locked = session.draft().clone();
        let error = session
            .apply(1, &[matte(Some("screen"), MatteMode::Alpha, false)])
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft(), &locked);
    }

    #[test]
    fn deleting_the_source_takes_the_matte_off_in_the_same_step() {
        let mut session = open();
        session
            .apply(0, &[matte(Some("screen"), MatteMode::Alpha, false)])
            .unwrap();
        session
            .apply(
                1,
                &[Request::Remove {
                    segment_id: "screen".into(),
                }],
            )
            .unwrap();
        assert!(session.draft().tracks[0].segments[0].matte.is_none());
        session.undo().unwrap();
        let restored = session.draft().tracks[0].segments[0].matte.clone();
        assert_eq!(restored.unwrap().source, SegmentId::new("screen"));
    }
}
