//! Clips in 3D and the camera that sees them.
//!
//! A clip's space is its depth toward the viewer (in half canvas widths)
//! and its two tilts in degrees: about its horizontal line (positive tips
//! the top away) and its vertical one (positive turns the right edge away).
//! A camera is a clip on a camera row; the same fields are where it stands
//! and looks, its tilt looking up and its turn looking right, and its lens
//! is its material's.

use cutlass_model::{
    CAMERA_REACH, CAMERA_TYPE, Draft, MaterialCamera, MaterialId, MaterialRef, POSITION_KEYS,
    SCALE_KEYS, SPACE_KEYS, Segment, SegmentId, TimeRange, TrackAttribute, TrackId, TrackType,
    camera_preset, has_keys,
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
    preset: Option<&str>,
) -> Result<(), EditError> {
    if !lens_reads(lens) {
        return Err(EditError::Lens);
    }
    let preset = match preset {
        Some(id) => Some(camera_preset(id).ok_or(EditError::CameraPreset)?),
        None => None,
    };
    if material_id.is_empty() || draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    if let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) {
        if track.kind != TrackType::Camera {
            return Err(super::track::wrong_row(&track.kind, &TrackType::Camera));
        }
        ensure_unlocked(track.attribute)?;
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Camera)?;
    }
    let mut segment = Segment::new(segment_id.clone(), material_id.clone(), target.clone());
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
        camera.preset = preset
            .map(|preset| preset.id.to_owned())
            .unwrap_or_default();
    }
    if let Some(preset) = preset
        && spread(draft, &target, preset.overscan)
        && let Some(camera) = draft.materials.cameras.last_mut()
    {
        // The rows it spread are drawn a little softer the farther back
        // they are, the top row, at the canvas plane, sharp.
        camera.blur = SPREAD_BLUR;
    }
    Ok(())
}

/// How soft a camera move put on a flat scene draws the rows it spreads
/// behind the top one.
pub const SPREAD_BLUR: f64 = 0.3;

/// Play the Cutlass camera move `preset` across the camera clip, or none.
pub fn set_camera_preset(
    draft: &mut Draft,
    segment_id: &SegmentId,
    preset: Option<&str>,
) -> Result<(), EditError> {
    let id = match preset {
        Some(id) => camera_preset(id).ok_or(EditError::CameraPreset)?.id,
        None => "",
    };
    let camera = camera_material(draft, segment_id)?;
    camera.preset = id.to_owned();
    Ok(())
}

/// The deepest a scene is spread, and the gap between two rows, in half
/// canvas widths.
const SPREAD_DEPTH: f64 = 1.6;
const SPREAD_STEP: f64 = 0.4;

/// When none of the picture clips shown over `target` is off the canvas
/// plane yet, nor keyed to be, put them in 3D so a camera sees them and
/// spread their rows in depth, the top row at the plane and each lower row farther, and
/// make each as much larger, and its place as much farther out, as its
/// depth makes it look smaller, so the camera at rest sees the picture as
/// it was flat. The farthest row is made `overscan` times larger again.
/// Locked rows are left alone. That holds exactly for a clip turned about
/// its middle; a moved pivot sits a share of the clip's unscaled size from
/// it, so such a clip turns about a point a little off where it was.
/// When some already are, the scene is the author's: its flat clips stay
/// flat, drawn where their rows put them (a backdrop put in 3D at the plane
/// would hide everything set behind it).
/// Whether rows were spread: more than one, all flat.
fn spread(draft: &mut Draft, target: &TimeRange, overscan: f64) -> bool {
    let end = target.start.0.saturating_add(target.duration.0);
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        let picture = matches!(
            track.kind,
            TrackType::Video | TrackType::Mixed | TrackType::Sticker | TrackType::Text
        );
        if !picture
            || track.attribute.contains(TrackAttribute::HIDE)
            || track.attribute.contains(TrackAttribute::LOCK)
        {
            continue;
        }
        for (index, segment) in track.segments.iter().enumerate() {
            let from = segment.target.start.0;
            let to = from.saturating_add(segment.target.duration.0);
            if segment.visible && from < end && target.start.0 < to {
                chosen.push((track_index, index));
            }
        }
    }
    let flat = chosen.iter().all(|&(track, index)| {
        let segment = &draft.tracks[track].segments[index];
        let space = &segment.clip.space;
        (!space.on || (space.z == 0.0 && space.rotation_x == 0.0 && space.rotation_y == 0.0))
            && !has_keys(segment, &SPACE_KEYS)
    });
    // Rows bottom first.
    let mut rows: Vec<usize> = chosen.iter().map(|&(track, _)| track).collect();
    rows.sort_unstable_by(|a, b| b.cmp(a));
    rows.dedup();
    let gaps = rows.len().saturating_sub(1);
    #[allow(clippy::cast_precision_loss)]
    let step = if gaps == 0 {
        0.0
    } else {
        SPREAD_STEP.min(SPREAD_DEPTH / gaps as f64)
    };
    if !flat {
        return false;
    }
    for &(track, index) in &chosen {
        let segment = &mut draft.tracks[track].segments[index];
        segment.clip.space.on = true;
        let rank = rows.iter().position(|&row| row == track).unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let z = -step * (gaps - rank.min(gaps)) as f64;
        let wider = 1.0 - z / CAMERA_REACH;
        let larger = if rank == 0 { wider * overscan } else { wider };
        segment.clip.space.z = z;
        segment.clip.transform.x *= wider;
        segment.clip.transform.y *= wider;
        segment.clip.scale.x *= larger;
        segment.clip.scale.y *= larger;
        segment.uniform_scale.value *= larger;
        for group in &mut segment.common_keyframes {
            let by = if POSITION_KEYS.contains(&group.property_type.as_str()) {
                wider
            } else if SCALE_KEYS.contains(&group.property_type.as_str()) {
                larger
            } else {
                continue;
            };
            for key in &mut group.keyframe_list {
                for value in &mut key.values {
                    *value *= by;
                }
            }
        }
    }
    flat && gaps > 0
}

/// The camera material of the camera clip `segment_id`.
fn camera_material<'a>(
    draft: &'a mut Draft,
    segment_id: &SegmentId,
) -> Result<&'a mut MaterialCamera, EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let material_id = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    draft
        .materials
        .cameras
        .iter_mut()
        .find(|camera| camera.id == material_id)
        .ok_or(EditError::TrackKind)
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
    camera_material(draft, segment_id)?.lens = lens;
    Ok(())
}

/// Set what the camera clip keeps sharp: the depth in the scene, and how
/// soft what is off it is drawn, 0 to 1.
pub fn set_camera_focus(
    draft: &mut Draft,
    segment_id: &SegmentId,
    depth: f64,
    blur: f64,
) -> Result<(), EditError> {
    if !depth.is_finite() || !(0.0..=1.0).contains(&blur) {
        return Err(EditError::Focus);
    }
    let camera = camera_material(draft, segment_id)?;
    camera.focus = depth;
    camera.blur = blur;
    Ok(())
}

/// Set the blades of the camera clip's iris: 0 for round, else 3 to 9.
pub fn set_camera_blades(
    draft: &mut Draft,
    segment_id: &SegmentId,
    blades: u8,
) -> Result<(), EditError> {
    if !cutlass_model::blades_read(blades) {
        return Err(EditError::Blades);
    }
    camera_material(draft, segment_id)?.blades = blades;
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

/// Put the point clip `segment_id` tilts and turns about in 3D `depth`
/// half canvas widths toward the viewer from the card. On a camera it is
/// `depth` along z from the camera before it turns, negative ahead of it,
/// so the camera orbits that point instead of turning about its eye.
pub fn set_pivot_depth(
    draft: &mut Draft,
    segment_id: &SegmentId,
    depth: f64,
) -> Result<(), EditError> {
    if !depth.is_finite() {
        return Err(EditError::Space);
    }
    match camera_material(draft, segment_id) {
        Err(EditError::TrackKind) => {}
        Err(error) => return Err(error),
        Ok(_) => {
            let (track_index, segment_index) = locate(draft, segment_id)?;
            draft.tracks[track_index].segments[segment_index]
                .clip
                .space
                .pivot_z = depth;
            return Ok(());
        }
    }
    space_of(draft, segment_id)?.pivot_z = depth;
    Ok(())
}

/// Leave clip `segment_id` out while the camera sees its back, or not. A
/// camera has no back.
pub fn set_hide_back(
    draft: &mut Draft,
    segment_id: &SegmentId,
    hide: bool,
) -> Result<(), EditError> {
    space_of(draft, segment_id)?.hide_back = hide;
    Ok(())
}

/// See clip `segment_id` through a small camera of its own with a `lens` in
/// mm, square in front of its pivot; 0 is the canvas's camera again. A
/// camera has none.
pub fn set_own_camera(
    draft: &mut Draft,
    segment_id: &SegmentId,
    lens: f64,
) -> Result<(), EditError> {
    let (least, most) = cutlass_model::OWN_LENS;
    if lens != 0.0 && !(least..=most).contains(&lens) {
        return Err(EditError::OwnLens);
    }
    space_of(draft, segment_id)?.own_lens = lens;
    Ok(())
}

/// The thickest a card can be, in half canvas widths at its scale 1.
pub const MAX_THICKNESS: f64 = 1.0;

/// Make clip `segment_id` a slab `thickness` half canvas widths deep at
/// its scale 1, its sides `edge` (`#rrggbb`, or empty for a mid grey). A
/// camera has no body.
pub fn set_thickness(
    draft: &mut Draft,
    segment_id: &SegmentId,
    thickness: f64,
    edge: &str,
) -> Result<(), EditError> {
    if !(thickness.is_finite() && (0.0..=MAX_THICKNESS).contains(&thickness)) {
        return Err(EditError::Solid);
    }
    if !edge.is_empty() && cutlass_effects::parse_hex(edge).is_none() {
        return Err(EditError::EdgeColor);
    }
    let space = space_of(draft, segment_id)?;
    space.thickness = thickness;
    edge.clone_into(&mut space.edge);
    Ok(())
}

/// Curl clip `segment_id` `bend` degrees across its width and push it by
/// the canvas wave `wave` high, `wave_length` long and starting at
/// `wave_phase` degrees: `[bend, wave, wave_length, wave_phase]`. A camera
/// has no body.
pub fn set_bend(
    draft: &mut Draft,
    segment_id: &SegmentId,
    [bend, wave, wave_length, wave_phase]: [f64; 4],
) -> Result<(), EditError> {
    let finite = [bend, wave, wave_length, wave_phase]
        .iter()
        .all(|value| value.is_finite());
    if !finite || wave_length < 0.0 {
        return Err(EditError::Solid);
    }
    let space = space_of(draft, segment_id)?;
    space.bend = bend;
    space.wave = wave;
    space.wave_length = wave_length;
    space.wave_phase = wave_phase;
    Ok(())
}

/// The 3D pose of clip `segment_id`, a picture, title, sticker or shape on
/// an unlocked row: not a camera or a sound.
fn space_of<'a>(
    draft: &'a mut Draft,
    segment_id: &SegmentId,
) -> Result<&'a mut cutlass_model::Space, EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    if matches!(
        track.kind,
        TrackType::Camera | TrackType::Audio | TrackType::TextToVideoTextAudio
    ) {
        return Err(EditError::TrackKind);
    }
    let segment = &draft.tracks[track_index].segments[segment_index];
    if matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Audio(_))
    ) {
        return Err(EditError::TrackKind);
    }
    Ok(&mut draft.tracks[track_index].segments[segment_index].clip.space)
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
            None,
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
        assert_eq!(
            add(&mut draft, "a", 0, 35.0),
            Err(EditError::RowKind {
                row: "video",
                wants: "camera"
            })
        );
        draft.tracks[0].kind = TrackType::Camera;
        draft.tracks[0].attribute.0 |= TrackAttribute::LOCK;
        assert_eq!(add(&mut draft, "a", 0, 35.0), Err(EditError::LockedTrack));
        assert!(draft.materials.cameras.is_empty());
    }

    #[test]
    fn add_keyframe_keys_a_cameras_lens_and_remove_takes_it_away() {
        use crate::edit::keyframe::{add_keyframe, remove_keyframe};
        let mut draft = draft();
        add(&mut draft, "cam", 0, 35.0).unwrap();
        let cam: SegmentId = "cam".into();
        add_keyframe(&mut draft, &cam, Micros(0), &[]).unwrap();
        let lens_keyed = |draft: &Draft| has_keys(&draft.tracks[0].segments[0], &[CAMERA_LENS_KEY]);
        assert!(lens_keyed(&draft));
        // The key holds the lens it was made with.
        set_camera_lens(&mut draft, &cam, 85.0).unwrap();
        assert_eq!(camera_at(&draft, Micros(0)).map(|c| c.lens), Some(35.0));
        remove_keyframe(&mut draft, &cam, Micros(0)).unwrap();
        assert!(!lens_keyed(&draft));
        // Naming only the pose leaves the lens unkeyed.
        add_keyframe(
            &mut draft,
            &cam,
            Micros(0),
            &["KFTypePositionX".to_string()],
        )
        .unwrap();
        assert!(!lens_keyed(&draft));
    }

    #[test]
    fn a_cameras_iris_takes_round_or_three_to_nine_blades() {
        let mut draft = draft();
        add(&mut draft, "cam", 0, 50.0).unwrap();
        let cam: SegmentId = "cam".into();
        set_camera_blades(&mut draft, &cam, 6).unwrap();
        assert_eq!(cutlass_model::blades_at(&draft, Micros(0)), 6);
        for wrong in [1, 2, 10, 255] {
            assert_eq!(
                set_camera_blades(&mut draft, &cam, wrong),
                Err(EditError::Blades)
            );
        }
        assert_eq!(draft.materials.cameras[0].blades, 6);
        set_camera_blades(&mut draft, &cam, 0).unwrap();
        assert_eq!(cutlass_model::blades_at(&draft, Micros(0)), 0);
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
    fn a_cameras_focus_is_set_and_a_bad_one_refused() {
        let mut draft = draft();
        add(&mut draft, "cam", 0, 50.0).unwrap();
        set_camera_focus(&mut draft, &"cam".into(), -0.6, 0.5).unwrap();
        assert_eq!(
            cutlass_model::focus_at(&draft, Micros(0)),
            Some(cutlass_model::CameraFocus {
                depth: -0.6,
                blur: 0.5
            })
        );
        for (depth, blur) in [(f64::NAN, 0.5), (0.0, -0.1), (0.0, 1.5), (0.0, f64::NAN)] {
            assert_eq!(
                set_camera_focus(&mut draft, &"cam".into(), depth, blur),
                Err(EditError::Focus)
            );
        }
        assert!(cutlass_model::is_keyable(cutlass_model::CAMERA_FOCUS_KEY));
        assert!(cutlass_model::is_keyable(cutlass_model::CAMERA_BLUR_KEY));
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

    #[test]
    fn a_clip_turns_about_a_point_behind_it_and_a_camera_orbits_one_ahead() {
        let mut draft = draft();
        let mut row = cutlass_model::Track::main("main");
        row.kind = TrackType::Video;
        row.segments
            .push(Segment::new("v", "m", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        set_pivot_depth(&mut draft, &"v".into(), -0.75).unwrap();
        assert_eq!(draft.tracks[0].segments[0].clip.space.pivot_z, -0.75);
        assert_eq!(
            set_pivot_depth(&mut draft, &"v".into(), f64::NAN),
            Err(EditError::Space)
        );
        // A camera orbits a point ahead of it instead of turning about
        // its eye.
        add(&mut draft, "cam", 0, 50.0).unwrap();
        set_pivot_depth(&mut draft, &"cam".into(), -0.5).unwrap();
        let cam = &draft.tracks[0].segments[0];
        assert_eq!(cam.id, "cam".into());
        assert_eq!(cam.clip.space.pivot_z, -0.5);
        draft.tracks[0].segments[0].clip.space.rotation_y = 90.0;
        let seen = camera_at(&draft, Micros(0)).expect("camera");
        assert!(
            (seen.x + 0.5).abs() < 1e-12 && (seen.z + 0.5).abs() < 1e-12,
            "{seen:?}"
        );
        // On a locked camera row it is refused and the camera kept.
        draft.tracks[0].attribute.0 |= TrackAttribute::LOCK;
        assert_eq!(
            set_pivot_depth(&mut draft, &"cam".into(), -1.0),
            Err(EditError::LockedTrack)
        );
        assert_eq!(draft.tracks[0].segments[0].clip.space.pivot_z, -0.5);
    }

    #[test]
    fn a_clip_hides_its_back_and_shows_it_again_and_a_camera_has_none() {
        let mut draft = draft();
        let mut row = cutlass_model::Track::main("main");
        row.kind = TrackType::Video;
        row.segments
            .push(Segment::new("v", "m", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        set_hide_back(&mut draft, &"v".into(), true).unwrap();
        assert!(draft.tracks[0].segments[0].clip.space.hide_back);
        set_hide_back(&mut draft, &"v".into(), false).unwrap();
        assert!(!draft.tracks[0].segments[0].clip.space.hide_back);
        add(&mut draft, "cam", 0, 50.0).unwrap();
        assert_eq!(
            set_hide_back(&mut draft, &"cam".into(), true),
            Err(EditError::TrackKind)
        );
    }

    #[test]
    fn a_card_takes_a_thickness_an_edge_and_a_bend_and_refuses_what_it_cannot_take() {
        let mut draft = draft();
        let mut row = cutlass_model::Track::main("main");
        row.kind = TrackType::Video;
        row.segments
            .push(Segment::new("v", "m", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        set_thickness(&mut draft, &"v".into(), 0.05, "#204060").unwrap();
        set_bend(&mut draft, &"v".into(), [30.0, 0.1, 0.5, 90.0]).unwrap();
        set_own_camera(&mut draft, &"v".into(), 20.0).unwrap();
        assert_eq!(draft.tracks[0].segments[0].clip.space.lens(), Some(20.0));
        for lens in [5.0, 300.0, f64::NAN] {
            assert_eq!(
                set_own_camera(&mut draft, &"v".into(), lens),
                Err(EditError::OwnLens)
            );
        }
        set_own_camera(&mut draft, &"v".into(), 0.0).unwrap();
        assert_eq!(draft.tracks[0].segments[0].clip.space.lens(), None);
        let space = &draft.tracks[0].segments[0].clip.space;
        assert_eq!(space.thickness, 0.05);
        assert_eq!(space.edge, "#204060");
        assert_eq!(
            [space.bend, space.wave, space.wave_length, space.wave_phase],
            [30.0, 0.1, 0.5, 90.0]
        );
        // Refusals leave the card as it was.
        let before = draft.clone();
        for (thickness, edge, error) in [
            (-0.1, "", EditError::Solid),
            (1.5, "", EditError::Solid),
            (f64::NAN, "", EditError::Solid),
            (0.1, "blue", EditError::EdgeColor),
            (0.1, "#12345", EditError::EdgeColor),
        ] {
            assert_eq!(
                set_thickness(&mut draft, &"v".into(), thickness, edge),
                Err(error)
            );
        }
        for values in [
            [f64::INFINITY, 0.0, 0.0, 0.0],
            [0.0, f64::NAN, 0.0, 0.0],
            [0.0, 0.1, -1.0, 0.0],
        ] {
            assert_eq!(
                set_bend(&mut draft, &"v".into(), values),
                Err(EditError::Solid)
            );
        }
        assert_eq!(draft, before);
        // An empty edge is the default grey; thickness 0 is a flat card.
        set_thickness(&mut draft, &"v".into(), 0.0, "").unwrap();
        assert!(draft.tracks[0].segments[0].clip.space.edge.is_empty());
        // A camera has no body, and a locked row keeps its card.
        add(&mut draft, "cam", 0, 50.0).unwrap();
        assert_eq!(
            set_thickness(&mut draft, &"cam".into(), 0.1, ""),
            Err(EditError::TrackKind)
        );
        assert_eq!(
            set_bend(&mut draft, &"cam".into(), [10.0, 0.0, 0.0, 0.0]),
            Err(EditError::TrackKind)
        );
        let main = draft
            .tracks
            .iter()
            .position(|track| track.id.as_str() == "main")
            .unwrap();
        draft.tracks[main].attribute.0 |= TrackAttribute::LOCK;
        assert_eq!(
            set_bend(&mut draft, &"v".into(), [10.0, 0.0, 0.0, 0.0]),
            Err(EditError::LockedTrack)
        );
        assert_eq!(draft.tracks[main].segments[0].clip.space.bend, 30.0);
    }

    /// Picture rows top first, each with one clip at the place given.
    fn scene(rows: &[(&str, TrackType, f64)]) -> Draft {
        let mut draft = draft();
        for (id, kind, x) in rows {
            let mut row = cutlass_model::Track::main(*id);
            row.kind = kind.clone();
            let mut segment = Segment::new(*id, "m", TimeRange::new(0, 1_000_000));
            segment.clip.transform.x = *x;
            row.segments.push(segment);
            draft.tracks.push(row);
        }
        draft
    }

    fn with_preset(draft: &mut Draft, preset: &str) -> Result<(), EditError> {
        add_camera(
            draft,
            &"cameras".into(),
            &"cam".into(),
            &"cam-camera".into(),
            TimeRange::new(0, 1_000_000),
            50.0,
            Some(preset),
        )
    }

    fn clip_of<'a>(draft: &'a Draft, id: &str) -> &'a Segment {
        draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == id)
            .unwrap()
    }

    #[test]
    fn a_preset_spreads_a_flat_scene_in_depth_as_it_looks() {
        let mut draft = scene(&[
            ("title", TrackType::Text, 0.5),
            ("cutout", TrackType::Sticker, -0.25),
            ("back", TrackType::Video, 0.0),
        ]);
        cutlass_model::put_key(
            draft.tracks[1].segments.first_mut().unwrap(),
            "KFTypeScaleX",
            Micros(0),
            2.0,
        );
        with_preset(&mut draft, "cutlass-camera-orbit-right").unwrap();
        let preset = camera_preset("cutlass-camera-orbit-right").unwrap();
        assert_eq!(draft.materials.cameras[0].preset, preset.id);
        for (id, z, x) in [
            ("title", 0.0, 0.5),
            ("cutout", -0.4, -0.25),
            ("back", -0.8, 0.0),
        ] {
            let segment = clip_of(&draft, id);
            let wider = 1.0 - z / CAMERA_REACH;
            let larger = if id == "back" {
                wider * preset.overscan
            } else {
                wider
            };
            assert!(segment.clip.space.on, "{id}");
            assert_eq!(segment.clip.space.z, z, "{id}");
            assert!((segment.clip.transform.x - x * wider).abs() < 1e-12, "{id}");
            assert!((segment.clip.scale.x - larger).abs() < 1e-12, "{id}");
            assert!((segment.uniform_scale.value - larger).abs() < 1e-12, "{id}");
        }
        // Keys are sized with the clip.
        let cutout = clip_of(&draft, "cutout");
        let (keyed, uniform) = cutlass_model::clip_at(cutout, &[], Micros(0)).unwrap();
        let drawn = if uniform.on {
            uniform.value
        } else {
            keyed.scale.x
        };
        let wider = 1.0 + 0.4 / CAMERA_REACH;
        assert!((drawn - 2.0 * wider).abs() < 1e-12, "{drawn}");
        // The rows behind the title drawn a little soft, the title sharp.
        let camera = &draft.materials.cameras[0];
        assert_eq!((camera.focus, camera.blur), (0.0, SPREAD_BLUR));
    }

    #[test]
    fn a_scene_already_in_depth_is_left_as_it_is() {
        // A title set back by hand over a flat backdrop: put in 3D at the
        // plane, the backdrop would be a wall in front of the title.
        let mut draft = scene(&[("a", TrackType::Text, 0.5), ("b", TrackType::Video, 0.0)]);
        draft.tracks[0].segments[0].clip.space.on = true;
        draft.tracks[0].segments[0].clip.space.z = -0.3;
        with_preset(&mut draft, "cutlass-camera-push-in").unwrap();
        let backdrop = clip_of(&draft, "b");
        assert!(!backdrop.clip.space.on);
        assert_eq!(
            (backdrop.clip.space.z, backdrop.clip.transform.x),
            (0.0, 0.0)
        );
        let a = clip_of(&draft, "a");
        assert_eq!((a.clip.space.z, a.clip.transform.x), (-0.3, 0.5));
        // Its depth was set by hand: all of it stays sharp.
        assert_eq!(draft.materials.cameras[0].blur, 0.0);
    }

    #[test]
    fn locked_and_sound_rows_are_left_and_an_unknown_move_is_refused() {
        let mut draft = scene(&[
            ("a", TrackType::Video, 0.0),
            ("locked", TrackType::Video, 0.0),
            ("sound", TrackType::Audio, 0.0),
        ]);
        draft.tracks[1].attribute.0 |= TrackAttribute::LOCK;
        let before = draft.clone();
        assert_eq!(
            with_preset(&mut draft, "no-such-move"),
            Err(EditError::CameraPreset)
        );
        assert_eq!(draft, before);
        with_preset(&mut draft, "cutlass-camera-push-in").unwrap();
        assert!(clip_of(&draft, "a").clip.space.on);
        assert!(!clip_of(&draft, "locked").clip.space.on);
        assert!(!clip_of(&draft, "sound").clip.space.on);
        // One row is not spread: it stays at the plane, and sharp.
        assert_eq!(clip_of(&draft, "a").clip.space.z, 0.0);
        assert_eq!(draft.materials.cameras[0].blur, 0.0);
    }

    #[test]
    fn a_cameras_move_is_set_and_taken_off() {
        let mut draft = draft();
        add(&mut draft, "cam", 0, 50.0).unwrap();
        set_camera_preset(&mut draft, &"cam".into(), Some("cutlass-camera-dolly-zoom")).unwrap();
        assert!(camera_at(&draft, Micros(999_999)).unwrap().lens > 85.0);
        assert_eq!(
            set_camera_preset(&mut draft, &"cam".into(), Some("zoom")),
            Err(EditError::CameraPreset)
        );
        set_camera_preset(&mut draft, &"cam".into(), None).unwrap();
        assert_eq!(camera_at(&draft, Micros(999_999)).unwrap().lens, 50.0);
    }
}
