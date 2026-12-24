use cutlass_model::{Draft, SegmentId};

use super::locate;
use super::{EditError, ensure_unlocked};

/// Store the picture's position. `x` and `y` are fractions of half the canvas.
/// Positive `y` is up. The clip stays where it is on the timeline.
pub fn set_position(
    draft: &mut Draft,
    segment_id: &SegmentId,
    x: f64,
    y: f64,
) -> Result<(), EditError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(EditError::Position);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let clip = &mut draft.tracks[track_index].segments[segment_index].clip;
    clip.transform.x = x;
    clip.transform.y = y;
    Ok(())
}

/// Store the picture's scale. Uniform scale and the width take `scale`.
/// With uniform scale on the height takes it too; with it off the height
/// keeps its share of the width, so a stretched picture stays stretched.
/// The uniform switch stays as it was.
pub fn set_scale(draft: &mut Draft, segment_id: &SegmentId, scale: f64) -> Result<(), EditError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(EditError::Scale);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let segment = &mut draft.tracks[track_index].segments[segment_index];
    let stretch = if segment.uniform_scale.on {
        1.0
    } else {
        stretch_of(segment.clip.scale.x, segment.clip.scale.y)
    };
    segment.uniform_scale.value = scale;
    segment.clip.scale.x = scale;
    segment.clip.scale.y = scale * stretch;
    Ok(())
}

/// How tall a picture is drawn for its width: its height scale over its
/// width scale, 1 when that does not read as a size.
#[must_use]
pub fn stretch_of(x: f64, y: f64) -> f64 {
    let stretch = (y / x).abs();
    if stretch.is_finite() && stretch > 0.0 {
        stretch
    } else {
        1.0
    }
}

/// Turn uniform scale on or off. Off, each axis takes the size uniform
/// scale drew; on, the uniform value and the height take the width, so the
/// picture keeps its width. Asking for the switch it has changes nothing.
pub fn set_uniform_scale(
    draft: &mut Draft,
    segment_id: &SegmentId,
    on: bool,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let segment = &mut draft.tracks[track_index].segments[segment_index];
    if segment.uniform_scale.on == on {
        return Ok(());
    }
    if on {
        let width = segment.clip.scale.x.abs();
        let width = if width.is_finite() && width > 0.0 {
            width
        } else {
            1.0
        };
        segment.uniform_scale.value = width;
        segment.clip.scale.x = width;
        segment.clip.scale.y = width;
    } else {
        let size = segment.uniform_scale.value;
        let size = if size.is_finite() && size > 0.0 {
            size
        } else {
            1.0
        };
        segment.clip.scale.x = size;
        segment.clip.scale.y = size;
    }
    segment.uniform_scale.on = on;
    Ok(())
}

/// Store the picture's width and height scales, each on its own. They are
/// what is drawn with uniform scale off; a negative one flips that axis.
/// The switch stays as it was.
pub fn set_scale_axes(
    draft: &mut Draft,
    segment_id: &SegmentId,
    x: f64,
    y: f64,
) -> Result<(), EditError> {
    if !(x.is_finite() && y.is_finite() && x != 0.0 && y != 0.0) {
        return Err(EditError::Scale);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let segment = &mut draft.tracks[track_index].segments[segment_index];
    segment.clip.scale.x = x;
    segment.clip.scale.y = y;
    Ok(())
}

/// Store the picture's opacity. `1` is solid and `0` is clear.
/// Position, scale, rotation, and flip stay as they were.
pub fn set_opacity(
    draft: &mut Draft,
    segment_id: &SegmentId,
    opacity: f64,
) -> Result<(), EditError> {
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(EditError::Opacity);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    draft.tracks[track_index].segments[segment_index].clip.alpha = opacity;
    Ok(())
}

/// Blur the clip along its own movement, `frames` of travel at each
/// frame; 0 takes it off. A sound, an effect or a filter has no picture
/// to move.
pub fn set_move_blur(
    draft: &mut Draft,
    segment_id: &SegmentId,
    frames: f64,
) -> Result<(), EditError> {
    if !(0.0..=cutlass_model::MAX_MOVE_BLUR).contains(&frames) {
        return Err(EditError::MoveBlur);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    if matches!(
        track.kind,
        cutlass_model::TrackType::Audio
            | cutlass_model::TrackType::Effect
            | cutlass_model::TrackType::Filter
    ) {
        return Err(EditError::MoveBlurTarget);
    }
    draft.tracks[track_index].segments[segment_index].move_blur = frames;
    Ok(())
}

/// Round `segment_id`'s corners and draw a border inside its edge, each
/// part left out staying as it is. Only a clip with a picture of its own
/// box takes one: a video, a photo or a compound clip that has its frame.
pub fn set_clip_edge(
    draft: &mut Draft,
    segment_id: &SegmentId,
    corners: Option<f64>,
    border_width: Option<f64>,
    border_color: Option<&str>,
) -> Result<(), EditError> {
    use cutlass_model::{ClipEdgeKey, MaterialRef, TrackType};
    let nothing = corners.is_none() && border_width.is_none() && border_color.is_none();
    if nothing
        || corners.is_some_and(|value| !ClipEdgeKey::Corners.takes(value))
        || border_width.is_some_and(|value| !ClipEdgeKey::BorderWidth.takes(value))
        || border_color.is_some_and(|hex| cutlass_model::edge_color(hex).is_none())
    {
        return Err(EditError::ClipEdge);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    let segment = &track.segments[segment_index];
    let boxed = matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Video(_) | MaterialRef::Draft(_))
    );
    if track.kind == TrackType::Audio || !boxed || segment.frameless {
        return Err(EditError::ClipEdgeTarget);
    }
    let segment = &mut draft.tracks[track_index].segments[segment_index];
    let mut edge = segment.edge.take().unwrap_or_default();
    if let Some(corners) = corners {
        edge.corners = corners;
    }
    if let Some(width) = border_width {
        edge.border_width = width;
    }
    if let Some(hex) = border_color {
        edge.border_color = hex.to_ascii_lowercase();
    }
    segment.edge = (edge != cutlass_model::ClipEdge::default()).then_some(edge);
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, Segment, TimeRange, TrackAttribute, TrackId};

    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    fn open() -> (Session, TrackId) {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(10, 1_000_000));
        segment.volume = 0.4;
        segment.clip.rotation = 90.0;
        segment.clip.flip.horizontal = true;
        segment.uniform_scale.on = true;
        session_with(draft, segment)
    }

    fn session_with(draft: Draft, segment: Segment) -> (Session, TrackId) {
        let track = draft.tracks[0].id.clone();
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: track.clone(),
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        (session, track)
    }

    #[test]
    fn a_position_moves_the_picture_and_leaves_the_clip_in_place() {
        let (mut session, _) = open();
        session
            .apply(
                1,
                &[Request::SetPosition {
                    segment_id: "a".into(),
                    x: 0.25,
                    y: -0.5,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.clip.transform.x, 0.25);
        assert_eq!(segment.clip.transform.y, -0.5);
        assert_eq!(segment.clip.rotation, 90.0);
        assert!(segment.clip.flip.horizontal);
        assert_eq!(segment.uniform_scale.value, 1.0);
        assert_eq!(segment.volume, 0.4);
        assert_eq!(segment.target, TimeRange::new(0, 1_000_000));
        assert_eq!(segment.source_range, Some(TimeRange::new(10, 1_000_000)));
        session.undo().unwrap();
        assert_eq!(session.draft().tracks[0].segments[0].clip.transform.x, 0.0);
        assert_eq!(session.draft().tracks[0].segments[0].clip.transform.y, 0.0);
    }

    #[test]
    fn a_scale_with_uniform_off_keeps_the_stretch() {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        segment.uniform_scale.on = false;
        segment.clip.scale.x = 1.0;
        segment.clip.scale.y = 2.0;
        let (mut session, _) = session_with(draft, segment);
        session
            .apply(
                1,
                &[Request::SetScale {
                    segment_id: "a".into(),
                    scale: 1.5,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!((segment.clip.scale.x, segment.clip.scale.y), (1.5, 3.0));
        assert!(!segment.uniform_scale.on);
    }

    #[test]
    fn uniform_scale_turns_off_and_on_and_keeps_the_size() {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        segment.uniform_scale.on = true;
        segment.uniform_scale.value = 0.5;
        // Axes left from an earlier stretch are not what uniform drew.
        segment.clip.scale.x = 3.0;
        segment.clip.scale.y = 4.0;
        let (mut session, _) = session_with(draft, segment);
        let switch = |session: &mut Session, revision: u64, on: bool| {
            session
                .apply(
                    revision,
                    &[Request::SetUniformScale {
                        segment_id: "a".into(),
                        on,
                    }],
                )
                .unwrap();
        };
        switch(&mut session, 1, false);
        let segment = &session.draft().tracks[0].segments[0];
        assert!(!segment.uniform_scale.on);
        assert_eq!((segment.clip.scale.x, segment.clip.scale.y), (0.5, 0.5));
        session
            .apply(
                2,
                &[Request::SetScaleAxes {
                    segment_id: "a".into(),
                    x: 0.75,
                    y: 1.25,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!((segment.clip.scale.x, segment.clip.scale.y), (0.75, 1.25));
        assert!(!segment.uniform_scale.on);
        // On again, the width drives both.
        switch(&mut session, 3, true);
        let segment = &session.draft().tracks[0].segments[0];
        assert!(segment.uniform_scale.on);
        assert_eq!(segment.uniform_scale.value, 0.75);
        assert_eq!((segment.clip.scale.x, segment.clip.scale.y), (0.75, 0.75));
        // The switch it has already is no change.
        let before = session.draft().clone();
        switch(&mut session, 4, true);
        assert_eq!(session.draft(), &before);
        // The switch, the axes, the switch back, and the one that changed
        // nothing are four steps.
        for _ in 0..4 {
            session.undo().unwrap();
        }
        let segment = &session.draft().tracks[0].segments[0];
        assert!(segment.uniform_scale.on);
        assert_eq!((segment.clip.scale.x, segment.clip.scale.y), (3.0, 4.0));
    }

    #[test]
    fn a_bad_axis_scale_or_a_locked_lane_leaves_the_draft() {
        let (mut session, track) = open();
        let before = session.draft().clone();
        // A negative axis flips, so only none or a broken one is refused.
        for (x, y) in [
            (0.0, 1.0),
            (1.0, 0.0),
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
        ] {
            let error = session
                .apply(
                    1,
                    &[Request::SetScaleAxes {
                        segment_id: "a".into(),
                        x,
                        y,
                    }],
                )
                .unwrap_err();
            assert_eq!(error, EditError::Scale);
            assert_eq!(session.draft(), &before);
        }
        session
            .apply(
                1,
                &[Request::SetTrackAttribute {
                    track_id: track,
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let locked = session.draft().clone();
        let error = session
            .apply(
                2,
                &[Request::SetUniformScale {
                    segment_id: "a".into(),
                    on: false,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft(), &locked);
    }

    #[test]
    fn a_scale_changes_both_axes_and_keeps_the_uniform_switch() {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        segment.clip.rotation = 90.0;
        segment.uniform_scale.on = false;
        let (mut session, _) = session_with(draft, segment);
        session
            .apply(
                1,
                &[Request::SetScale {
                    segment_id: "a".into(),
                    scale: 1.5,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.clip.scale.x, 1.5);
        assert_eq!(segment.clip.scale.y, 1.5);
        assert!(!segment.uniform_scale.on);
        assert_eq!(segment.uniform_scale.value, 1.5);
        assert_eq!(segment.clip.transform.x, 0.0);
        assert_eq!(segment.clip.rotation, 90.0);
        session.undo().unwrap();
        assert_eq!(session.draft().tracks[0].segments[0].clip.scale.x, 1.0);
        assert!(!session.draft().tracks[0].segments[0].uniform_scale.on);
    }

    #[test]
    fn a_bad_position_or_scale_and_a_locked_lane_leave_the_draft() {
        let (mut session, track) = open();
        let before = session.draft().clone();
        let error = session
            .apply(
                1,
                &[Request::SetPosition {
                    segment_id: "a".into(),
                    x: f64::NAN,
                    y: 0.0,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::Position);
        assert_eq!(session.draft(), &before);
        let error = session
            .apply(
                1,
                &[Request::SetScale {
                    segment_id: "a".into(),
                    scale: 0.0,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::Scale);
        assert_eq!(session.draft(), &before);
        session
            .apply(
                1,
                &[Request::SetTrackAttribute {
                    track_id: track,
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let locked = session.draft().clone();
        let error = session
            .apply(
                2,
                &[Request::SetPosition {
                    segment_id: "a".into(),
                    x: 1.0,
                    y: 1.0,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft(), &locked);
    }

    #[test]
    fn a_clips_edge_is_set_a_part_at_a_time_and_goes_when_it_is_nothing() {
        let mut draft = Draft::empty("D");
        draft
            .materials
            .videos
            .push(cutlass_model::MaterialVideo::new("v"));
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "v", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "b",
            "gone",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        let mut session = Session::open(draft);
        let mut set = |json: serde_json::Value| {
            let request: Request = serde_json::from_value(json).unwrap();
            let applied = session.apply(session.revision(), &[request]);
            applied.map(|_| session.draft().tracks[0].segments[0].edge.clone())
        };
        let op = "set_clip_edge";
        let edge = set(serde_json::json!({"op": op, "segment_id": "a", "corners": 40.0}))
            .unwrap()
            .unwrap();
        assert_eq!((edge.corners, edge.border_width), (40.0, 0.0));
        let edge = set(serde_json::json!({
            "op": op, "segment_id": "a", "border_width": 8.0, "border_color": "#FF0000"
        }))
        .unwrap()
        .unwrap();
        assert_eq!((edge.corners, edge.border_width), (40.0, 8.0));
        assert_eq!(edge.border_color, "#ff0000");
        for bad in [
            serde_json::json!({"op": op, "segment_id": "a"}),
            serde_json::json!({"op": op, "segment_id": "a", "corners": -1.0}),
            serde_json::json!({"op": op, "segment_id": "a", "border_width": 257.0}),
            serde_json::json!({"op": op, "segment_id": "a", "border_color": "red"}),
            serde_json::json!({"op": op, "segment_id": "b", "corners": 1.0}),
        ] {
            assert!(set(bad.clone()).is_err(), "{bad}");
        }
        let none = set(serde_json::json!({
            "op": op, "segment_id": "a", "corners": 0.0, "border_width": 0.0,
            "border_color": "#ffffff"
        }));
        assert_eq!(none.unwrap(), None);
    }

    #[test]
    fn a_move_blur_is_stored_in_range_and_undone_in_one_step() {
        let (mut session, _) = open();
        let blur = |frames: f64| Request::SetMoveBlur {
            segment_id: "a".into(),
            frames,
        };
        session.apply(1, &[blur(1.5)]).unwrap();
        assert_eq!(session.draft().tracks[0].segments[0].move_blur, 1.5);
        for wrong in [-0.5, 4.5, f64::NAN] {
            assert_eq!(
                session.apply(2, &[blur(wrong)]).unwrap_err(),
                EditError::MoveBlur
            );
        }
        assert_eq!(session.draft().tracks[0].segments[0].move_blur, 1.5);
        session.undo().unwrap();
        assert_eq!(session.draft().tracks[0].segments[0].move_blur, 0.0);
    }

    #[test]
    fn an_opacity_dims_the_picture_and_leaves_the_rest() {
        let (mut session, track) = open();
        session
            .apply(
                1,
                &[Request::SetOpacity {
                    segment_id: "a".into(),
                    opacity: 0.5,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.clip.alpha, 0.5);
        assert_eq!(segment.clip.rotation, 90.0);
        assert!(segment.clip.flip.horizontal);
        assert_eq!(segment.uniform_scale.value, 1.0);
        assert_eq!(segment.clip.transform.x, 0.0);
        assert_eq!(segment.volume, 0.4);
        session.undo().unwrap();
        assert_eq!(session.draft().tracks[0].segments[0].clip.alpha, 1.0);

        session
            .apply(
                3,
                &[Request::SetOpacity {
                    segment_id: "a".into(),
                    opacity: 0.0,
                }],
            )
            .unwrap();
        assert_eq!(session.draft().tracks[0].segments[0].clip.alpha, 0.0);
        let clear = session.draft().clone();
        let error = session
            .apply(
                4,
                &[Request::SetOpacity {
                    segment_id: "a".into(),
                    opacity: 1.1,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::Opacity);
        let error = session
            .apply(
                4,
                &[Request::SetOpacity {
                    segment_id: "a".into(),
                    opacity: f64::NAN,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::Opacity);
        assert_eq!(session.draft(), &clear);

        session
            .apply(
                4,
                &[Request::SetTrackAttribute {
                    track_id: track,
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let error = session
            .apply(
                5,
                &[Request::SetOpacity {
                    segment_id: "a".into(),
                    opacity: 1.0,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft().tracks[0].segments[0].clip.alpha, 0.0);
    }
}
