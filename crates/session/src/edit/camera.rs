//! Clips in 3D and the camera that sees them.
//!
//! A clip's space is its depth toward the viewer (in half canvas widths)
//! and its two tilts in degrees: about its horizontal line (positive tips
//! the top away) and its vertical one (positive turns the right edge away).
//! A camera is a clip on a camera row; the same fields are where it stands
//! and looks, its tilt looking up and its turn looking right, and its lens
//! is its material's.

use cutlass_model::{
    CAMERA_TYPE, Draft, MaterialCamera, MaterialId, MaterialRef, Segment, SegmentId, TimeRange,
    TrackId, TrackType,
};

use super::{EditError, ensure_unlocked, locate};

/// Put a camera from `target` on `track_id`, a camera row made at the top
/// when it is missing, its lens `lens` mm on a 36 mm frame. It stands
/// where the default camera does, so until it moves it changes nothing.
pub fn add_camera(
    draft: &mut Draft,
    track_id: &TrackId,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    target: TimeRange,
    lens: f64,
) -> Result<(), EditError> {
    if !lens_reads(lens) {
        return Err(EditError::Lens);
    }
    if material_id.is_empty() || draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::DuplicateMaterial);
    }
    if let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) {
        if track.kind != TrackType::Camera {
            return Err(EditError::TrackKind);
        }
        ensure_unlocked(track.attribute)?;
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Camera)?;
    }
    let mut segment = Segment::new(segment_id.clone(), material_id.clone(), target);
    // Its depth and tilts are keyed with the rest of its pose.
    segment.clip.space.on = true;
    super::place::place(draft, track_id, segment)?;
    draft.materials.cameras.push(MaterialCamera {
        id: material_id.clone(),
        kind: CAMERA_TYPE.to_owned(),
        ..MaterialCamera::default()
    });
    if let Some(camera) = draft.materials.cameras.last_mut() {
        camera.lens = lens;
    }
    Ok(())
}

/// Set the camera clip's lens, in mm on a 36 mm frame.
pub fn set_camera_lens(
    draft: &mut Draft,
    segment_id: &SegmentId,
    lens: f64,
) -> Result<(), EditError> {
    if !lens_reads(lens) {
        return Err(EditError::Lens);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let material_id = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    let Some(camera) = draft
        .materials
        .cameras
        .iter_mut()
        .find(|camera| camera.id == material_id)
    else {
        return Err(EditError::TrackKind);
    };
    camera.lens = lens;
    Ok(())
}

/// Draw the clip in 3D or flat, and store its depth and tilts. Flat, the
/// values are kept for when it is in 3D again. A camera is always in 3D,
/// and a sound has no picture to place.
pub fn set_space(
    draft: &mut Draft,
    segment_id: &SegmentId,
    on: bool,
    z: f64,
    rotation_x: f64,
    rotation_y: f64,
) -> Result<(), EditError> {
    if !(z.is_finite() && rotation_x.is_finite() && rotation_y.is_finite()) {
        return Err(EditError::Space);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    let refused = match track.kind {
        TrackType::Camera => !on,
        TrackType::Audio | TrackType::TextToVideoTextAudio => true,
        _ => false,
    };
    if refused {
        return Err(EditError::TrackKind);
    }
    let segment = &mut draft.tracks[track_index].segments[segment_index];
    if matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Audio(_))
    ) {
        return Err(EditError::TrackKind);
    }
    let space = &mut segment.clip.space;
    space.on = on;
    space.z = z;
    space.rotation_x = rotation_x;
    space.rotation_y = rotation_y;
    Ok(())
}

/// A lens is a finite length above 0 mm.
pub(crate) fn lens_reads(lens: f64) -> bool {
    lens.is_finite() && lens > 0.0
}

#[cfg(test)]
mod tests {
    use cutlass_model::{CAMERA_LENS_KEY, Micros, TrackAttribute, camera_at};

    use super::*;

    fn draft() -> Draft {
        let mut draft = Draft::empty("D");
        draft.tracks.clear();
        draft
    }

    fn add(draft: &mut Draft, segment: &str, start: i64, lens: f64) -> Result<(), EditError> {
        add_camera(
            draft,
            &"cameras".into(),
            &segment.into(),
            &format!("{segment}-camera").into(),
            TimeRange::new(start, 1_000_000),
            lens,
        )
    }

    #[test]
    fn a_camera_goes_on_a_camera_row_at_the_top_and_changes_nothing_yet() {
        let mut draft = draft();
        let mut video = cutlass_model::Track::main("main");
        video.kind = TrackType::Video;
        draft.tracks.push(video);
        add(&mut draft, "cam", 0, 50.0).unwrap();
        assert_eq!(draft.tracks[0].kind, TrackType::Camera);
        assert_eq!(draft.tracks[0].segments[0].id.as_str(), "cam");
        assert_eq!(
            camera_at(&draft, Micros(0)),
            Some(cutlass_model::CameraAt::DEFAULT)
        );
        // A second camera later on the same row.
        add(&mut draft, "cam2", 1_000_000, 24.0).unwrap();
        assert_eq!(draft.tracks[0].segments.len(), 2);
        assert_eq!(
            camera_at(&draft, Micros(1_500_000)).map(|c| c.lens),
            Some(24.0)
        );
    }

    #[test]
    fn a_camera_is_refused_a_bad_lens_or_row() {
        let mut draft = draft();
        assert_eq!(add(&mut draft, "a", 0, 0.0), Err(EditError::Lens));
        assert_eq!(add(&mut draft, "a", 0, f64::NAN), Err(EditError::Lens));
        let mut video = cutlass_model::Track::main("cameras");
        video.kind = TrackType::Video;
        draft.tracks.push(video);
        assert_eq!(add(&mut draft, "a", 0, 35.0), Err(EditError::TrackKind));
        draft.tracks[0].kind = TrackType::Camera;
        draft.tracks[0].attribute.0 |= TrackAttribute::LOCK;
        assert_eq!(add(&mut draft, "a", 0, 35.0), Err(EditError::LockedTrack));
        assert!(draft.materials.cameras.is_empty());
    }

    #[test]
    fn a_cameras_lens_and_place_are_set() {
        let mut draft = draft();
        add(&mut draft, "cam", 0, 50.0).unwrap();
        set_camera_lens(&mut draft, &"cam".into(), 85.0).unwrap();
        set_space(&mut draft, &"cam".into(), true, -0.5, 10.0, -20.0).unwrap();
        let camera = camera_at(&draft, Micros(0)).unwrap();
        assert_eq!(
            (camera.lens, camera.z, camera.tilt, camera.pan),
            (85.0, -0.5, 10.0, -20.0)
        );
        assert_eq!(
            set_camera_lens(&mut draft, &"cam".into(), -1.0),
            Err(EditError::Lens)
        );
        assert_eq!(
            set_space(&mut draft, &"cam".into(), false, 0.0, 0.0, 0.0),
            Err(EditError::TrackKind),
            "a camera stays in 3D"
        );
        // Its lens is keyed as its other settings are.
        assert!(cutlass_model::is_keyable(CAMERA_LENS_KEY));
    }

    #[test]
    fn a_clip_is_set_in_3d_and_back() {
        let mut draft = draft();
        let mut row = cutlass_model::Track::main("main");
        row.kind = TrackType::Video;
        row.segments
            .push(Segment::new("v", "m", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        set_space(&mut draft, &"v".into(), true, 0.25, 30.0, 15.0).unwrap();
        let space = &draft.tracks[0].segments[0].clip.space;
        assert!(space.on);
        assert_eq!(
            (space.z, space.rotation_x, space.rotation_y),
            (0.25, 30.0, 15.0)
        );
        set_space(&mut draft, &"v".into(), false, 0.25, 30.0, 15.0).unwrap();
        assert!(!draft.tracks[0].segments[0].clip.space.on);
        assert_eq!(
            set_space(&mut draft, &"v".into(), true, f64::INFINITY, 0.0, 0.0),
            Err(EditError::Space)
        );
        // A set camera with no camera material is not a camera.
        assert_eq!(
            set_camera_lens(&mut draft, &"v".into(), 35.0),
            Err(EditError::TrackKind)
        );
    }
}
