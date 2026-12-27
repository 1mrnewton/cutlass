//! The camera that sees the clips in 3D at a time.
//!
//! A camera is a clip on a camera row. Where it stands and where it looks
//! are its clip's pose: its position across and up, in half the canvas on
//! that axis as a clip's is; its depth toward the viewer from where the
//! default camera stands, in half canvas widths as a clip's is; its tilt
//! (positive looks up), its pan (positive looks right) and its roll
//! (positive spins the camera counterclockwise, so the picture turns
//! clockwise), in degrees. Its lens is its material's, and can be keyed.
//! Where camera clips overlap, the one on the top row wins. With none, the
//! default camera sees the canvas plane pixel for pixel.
//!
//! A camera turns about its eye, so a pan slides the whole scene across.
//! Its clip's pivot depth (`space.pivot_z`, in half canvas widths along z
//! from the camera before it turns; negative is ahead of it) moves the
//! point it turns about: at minus [`CAMERA_REACH`] (where the canvas plane
//! is from the default camera) it orbits the canvas middle, keeping it in
//! the middle of the picture while it tilts and pans round it.

use crate::camera_preset::camera_preset;
use crate::keyframe::{clip_at, sample};
use crate::materials::{CAMERA_LENS_MM, MaterialRef};
use crate::time::Micros;
use crate::{Draft, Segment, TrackAttribute, TrackType};

/// The key that zooms a camera's lens, in mm.
pub const CAMERA_LENS_KEY: &str = "KFTypeCameraLens";
/// The key that moves the depth a camera keeps sharp.
pub const CAMERA_FOCUS_KEY: &str = "KFTypeCameraFocus";
/// The key that sets how soft a camera draws what is off its focus.
pub const CAMERA_BLUR_KEY: &str = "KFTypeCameraBlur";

/// What a camera keeps sharp at one time: the depth in the scene, in half
/// canvas widths as a clip's depth is, and how soft what is off it is
/// drawn, 0 (all sharp) to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraFocus {
    pub depth: f64,
    pub blur: f64,
}

/// A camera as it is at one time. See the module notes for units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraAt {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub tilt: f64,
    pub pan: f64,
    pub roll: f64,
    /// In mm on a 36 mm frame.
    pub lens: f64,
}

impl CameraAt {
    /// The default camera: where a camera clip that has not moved stands.
    pub const DEFAULT: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        tilt: 0.0,
        pan: 0.0,
        roll: 0.0,
        lens: CAMERA_LENS_MM,
    };
}

/// The camera clip seeing the canvas at `time`: on the top row of those
/// that are shown, whose clip is visible and covers `time`. A camera whose
/// pose or lens does not read, or whose lens is not above 0, is passed
/// over. `None` when there is none, for the default camera.
#[must_use]
pub fn camera_at(draft: &Draft, time: Micros) -> Option<CameraAt> {
    seeing(draft, time).map(|(_, camera)| camera)
}

/// What the camera seeing the canvas at `time` (see [`camera_at`]) keeps
/// sharp; `None` with no camera, or one whose focus does not read, which
/// draws everything sharp.
#[must_use]
pub fn focus_at(draft: &Draft, time: Micros) -> Option<CameraFocus> {
    let (segment, _) = seeing(draft, time)?;
    focus_of(draft, segment, time)
}

/// What camera `segment` keeps sharp at `time`, its keys read there. The
/// blur is held between 0 and 1.
#[must_use]
pub fn focus_of(draft: &Draft, segment: &Segment, time: Micros) -> Option<CameraFocus> {
    let Some(MaterialRef::Camera(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    let graphs = &draft.keyframe_graph_list;
    let offset = time.0.saturating_sub(segment.target.start.0);
    let read = |key: &str, rest: f64| -> Option<f64> {
        Some(sample(&segment.common_keyframes, graphs, &[key], offset)?.unwrap_or(rest))
    };
    let depth = read(CAMERA_FOCUS_KEY, material.focus)?;
    let blur = read(CAMERA_BLUR_KEY, material.blur)?;
    (depth.is_finite() && blur.is_finite()).then(|| CameraFocus {
        depth,
        blur: blur.clamp(0.0, 1.0),
    })
}

/// The iris blades of the camera seeing the canvas at `time` (see
/// [`camera_at`]): 0 for a round opening, as with no camera, or one whose
/// count is not one a camera can have.
#[must_use]
pub fn blades_at(draft: &Draft, time: Micros) -> u8 {
    let Some((segment, _)) = seeing(draft, time) else {
        return 0;
    };
    match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Camera(material)) if crate::materials::blades_read(material.blades) => {
            material.blades
        }
        _ => 0,
    }
}

/// The camera clip seeing the canvas at `time` (see [`camera_at`]).
#[must_use]
pub fn camera_clip_at(draft: &Draft, time: Micros) -> Option<&crate::SegmentId> {
    seeing(draft, time).map(|(segment, _)| &segment.id)
}

/// The id of the camera row [`lend_camera`] puts on a child draft.
pub const LENT_CAMERA_ROW: &str = "cutlass-lent-camera";

/// `child`, the draft a compound clip shows at `child_time` while its
/// parent is at `time`, seen by the camera seeing the parent then, so the
/// child's clips in 3D keep their depth under it: a copy of the child with
/// a camera row on top holding that camera clip, moved in time so its
/// keys, move and focus read at `child_time` as they do in the parent at
/// `time`, its material, and the parent's easing curves the child lacks.
/// `None` when the child has a camera row of its own, which it keeps
/// seeing through, or no camera clip sees the parent then.
#[must_use]
pub fn lend_camera(
    parent: &Draft,
    time: Micros,
    child: &Draft,
    child_time: Micros,
) -> Option<Draft> {
    if child
        .tracks
        .iter()
        .any(|track| track.kind == TrackType::Camera)
    {
        return None;
    }
    let (segment, _) = seeing(parent, time)?;
    let Some(MaterialRef::Camera(material)) = parent.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    let mut lent = child.clone();
    let mut clip = segment.clone();
    let shift = child_time.0.checked_sub(time.0)?;
    clip.target.start = Micros(clip.target.start.0.checked_add(shift)?);
    let mut row = crate::Track::main(LENT_CAMERA_ROW);
    row.kind = TrackType::Camera;
    row.segments.push(clip);
    lent.tracks.insert(0, row);
    lent.materials
        .cameras
        .retain(|camera| camera.id != material.id);
    lent.materials.cameras.push(material.clone());
    for graph in &parent.keyframe_graph_list {
        if !lent
            .keyframe_graph_list
            .iter()
            .any(|own| own.id == graph.id)
        {
            lent.keyframe_graph_list.push(graph.clone());
        }
    }
    Some(lent)
}

/// The camera clip seeing the canvas at `time`, and where it is.
fn seeing(draft: &Draft, time: Micros) -> Option<(&Segment, CameraAt)> {
    draft
        .tracks
        .iter()
        .filter(|track| {
            track.kind == TrackType::Camera && !track.attribute.contains(TrackAttribute::HIDE)
        })
        .flat_map(|track| &track.segments)
        .filter(|segment| segment.visible && covers(segment, time))
        .find_map(|segment| Some((segment, camera_of(draft, segment, time)?)))
}

/// The camera `segment` is at `time`, which falls inside it: its own pose
/// with its preset's move on top.
#[must_use]
pub fn camera_of(draft: &Draft, segment: &Segment, time: Micros) -> Option<CameraAt> {
    let Some(MaterialRef::Camera(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    let mut camera = camera_pose(draft, segment, time)?;
    let offset = time.0.saturating_sub(segment.target.start.0);
    if let Some(preset) = camera_preset(&material.preset) {
        let length = segment.target.duration.0;
        #[allow(clippy::cast_precision_loss)]
        let share = if length > 0 {
            offset as f64 / length as f64
        } else {
            0.0
        };
        let (wide, high) = (draft.canvas_config.width, draft.canvas_config.height);
        let aspect = if wide > 0 && high > 0 {
            f64::from(wide) / f64::from(high)
        } else {
            1.0
        };
        camera = preset.moved(camera, share, aspect);
    }
    let camera = orbited(camera, segment.clip.space.pivot_z, aspect_of(draft));
    let values = [
        camera.x,
        camera.y,
        camera.z,
        camera.tilt,
        camera.pan,
        camera.roll,
        camera.lens,
    ];
    (values.iter().all(|value| value.is_finite()) && camera.lens > 0.0).then_some(camera)
}

/// The pose camera `segment` is given at `time`, its keys read there,
/// without its preset's move: what the inspector shows and sets.
/// The canvas's width over its height; 1 when it has no size.
fn aspect_of(draft: &Draft) -> f64 {
    let (wide, high) = (draft.canvas_config.width, draft.canvas_config.height);
    if wide > 0 && high > 0 {
        f64::from(wide) / f64::from(high)
    } else {
        1.0
    }
}

/// `camera` turned about a point `pivot` half canvas widths along z from
/// it before it turns (negative is ahead of it) instead of about its eye:
/// where it stands once its tilt and pan have swung it round that point,
/// which it keeps looking at. Its roll turns it about its line of sight,
/// which goes through the point, so it does not move it. `aspect` is the
/// canvas's width over its height, as a camera's y is in half heights.
#[must_use]
pub fn orbited(mut camera: CameraAt, pivot: f64, aspect: f64) -> CameraAt {
    if pivot == 0.0 || !pivot.is_finite() {
        return camera;
    }
    let (sin_t, cos_t) = camera.tilt.to_radians().sin_cos();
    let (sin_p, cos_p) = camera.pan.to_radians().sin_cos();
    // The way the camera's back faces once turned: its pan looks right,
    // its tilt up, so its back turns the other way.
    let back = [-sin_p * cos_t, -sin_t, cos_p * cos_t];
    // It stands `-pivot` back along that way from the point, which is
    // `pivot` along z from where it stands unturned.
    camera.x -= pivot * back[0];
    camera.y -= pivot * back[1] * aspect;
    camera.z += pivot - pivot * back[2];
    camera
}

#[must_use]
pub fn camera_pose(draft: &Draft, segment: &Segment, time: Micros) -> Option<CameraAt> {
    let Some(MaterialRef::Camera(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    let graphs = &draft.keyframe_graph_list;
    let (clip, _) = clip_at(segment, graphs, time)?;
    let offset = time.0.saturating_sub(segment.target.start.0);
    let lens = sample(
        &segment.common_keyframes,
        graphs,
        &[CAMERA_LENS_KEY],
        offset,
    )?
    .unwrap_or(material.lens);
    Some(CameraAt {
        x: clip.transform.x,
        y: clip.transform.y,
        z: clip.space.z,
        tilt: clip.space.rotation_x,
        pan: clip.space.rotation_y,
        roll: clip.rotation,
        lens,
    })
}

fn covers(segment: &Segment, time: Micros) -> bool {
    let start = segment.target.start.0;
    time.0 >= start && time.0.saturating_sub(start) < segment.target.duration.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keyframe::put_key;
    use crate::{CAMERA_REACH, MaterialCamera, TimeRange, Track};

    /// Rows, top first: each a camera row with one camera clip from
    /// `start` for a second, its lens `lens`.
    fn cameras(rows: &[(&str, i64, f64)]) -> Draft {
        let mut draft = Draft::empty("D");
        draft.tracks.clear();
        for (id, start, lens) in rows {
            let mut track = Track::main(*id);
            track.kind = TrackType::Camera;
            let mut segment = Segment::new(*id, *id, TimeRange::new(*start, 1_000_000));
            segment.clip.space.on = true;
            track.segments.push(segment);
            draft.tracks.push(track);
            draft.materials.cameras.push(MaterialCamera {
                id: (*id).into(),
                lens: *lens,
                ..MaterialCamera::default()
            });
        }
        draft
    }

    #[test]
    fn a_camera_starting_at_the_least_time_there_is_sees_nothing_now() {
        let draft = cameras(&[("cam", i64::MIN, 35.0)]);
        assert_eq!(camera_at(&draft, Micros(0)), None);
    }

    #[test]
    fn a_child_draft_borrows_the_camera_seeing_its_parent() {
        let mut parent = cameras(&[("cam", 1_000_000, 35.0)]);
        let segment = &mut parent.tracks[0].segments[0];
        put_key(segment, CAMERA_LENS_KEY, Micros(0), 24.0);
        put_key(segment, CAMERA_LENS_KEY, Micros(1_000_000), 48.0);
        parent.materials.cameras[0].focus = -0.5;
        parent.materials.cameras[0].blur = 0.4;
        parent.materials.cameras[0].blades = 6;
        let child = Draft::empty("child");
        // The parent at 1.25 s shows the child at 0.1 s.
        let lent = lend_camera(&parent, Micros(1_250_000), &child, Micros(100_000)).unwrap();
        assert_eq!(lent.tracks[0].id.as_str(), LENT_CAMERA_ROW);
        assert_eq!(lent.tracks.len(), child.tracks.len() + 1);
        let here = |draft: &Draft, at| {
            (
                camera_at(draft, Micros(at)),
                focus_at(draft, Micros(at)),
                blades_at(draft, Micros(at)),
            )
        };
        assert_eq!(here(&lent, 100_000), here(&parent, 1_250_000));
        assert_eq!(camera_at(&lent, Micros(100_000)).unwrap().lens, 30.0);
        // No camera sees the parent before 1 s; a child with its own
        // camera row keeps it.
        assert_eq!(
            lend_camera(&parent, Micros(500_000), &child, Micros(0)),
            None
        );
        let own = cameras(&[("own", 0, 85.0)]);
        assert_eq!(
            lend_camera(&parent, Micros(1_250_000), &own, Micros(0)),
            None
        );
    }

    #[test]
    fn with_no_camera_clip_there_is_none() {
        assert_eq!(camera_at(&Draft::empty("D"), Micros(0)), None);
        let draft = cameras(&[("a", 1_000_000, 35.0)]);
        assert_eq!(camera_at(&draft, Micros(999_999)), None, "before it");
        assert_eq!(camera_at(&draft, Micros(2_000_000)), None, "after it");
    }

    #[test]
    fn the_camera_on_the_top_row_wins() {
        let draft = cameras(&[("top", 500_000, 35.0), ("under", 0, 85.0)]);
        assert_eq!(camera_at(&draft, Micros(0)).map(|c| c.lens), Some(85.0));
        assert_eq!(
            camera_at(&draft, Micros(600_000)).map(|c| c.lens),
            Some(35.0)
        );
        let mut hidden = draft.clone();
        hidden.tracks[0].attribute.0 |= TrackAttribute::HIDE;
        assert_eq!(
            camera_at(&hidden, Micros(600_000)).map(|c| c.lens),
            Some(85.0)
        );
        let mut off = draft;
        off.tracks[0].segments[0].visible = false;
        assert_eq!(camera_at(&off, Micros(600_000)).map(|c| c.lens), Some(85.0));
    }

    #[test]
    fn a_camera_is_its_clips_keyed_pose_and_lens() {
        let mut draft = cameras(&[("a", 0, 50.0)]);
        let segment = &mut draft.tracks[0].segments[0];
        segment.clip.transform.x = 0.25;
        segment.clip.rotation = 10.0;
        segment.clip.space.rotation_x = 5.0;
        put_key(segment, "KFTypePositionZ", Micros(0), 0.0);
        put_key(segment, "KFTypePositionZ", Micros(1_000), -1.0);
        put_key(segment, ROTATION_PAN, Micros(0), 30.0);
        put_key(segment, CAMERA_LENS_KEY, Micros(0), 24.0);
        put_key(segment, CAMERA_LENS_KEY, Micros(1_000), 48.0);
        let camera = camera_at(&draft, Micros(500)).expect("camera");
        assert_eq!(
            camera,
            CameraAt {
                x: 0.25,
                y: 0.0,
                z: -0.5,
                tilt: 5.0,
                pan: 30.0,
                roll: 10.0,
                lens: 36.0,
            }
        );
    }

    const ROTATION_PAN: &str = crate::keyframe::ROTATION_Y_KEY;

    #[test]
    fn a_camera_with_a_pivot_ahead_orbits_it_and_keeps_it_in_the_middle() {
        let mut draft = cameras(&[("a", 0, 50.0)]);
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let aspect = 1920.0 / 1080.0;
        let segment = &mut draft.tracks[0].segments[0];
        segment.clip.space.rotation_y = 30.0;
        segment.clip.space.rotation_x = -12.0;
        segment.clip.rotation = 20.0;
        // Turned about its eye it stays where it stands.
        let eye = camera_at(&draft, Micros(0)).expect("camera");
        assert_eq!((eye.x, eye.y, eye.z), (0.0, 0.0, 0.0));
        // About the canvas middle it swings round it.
        draft.tracks[0].segments[0].clip.space.pivot_z = -CAMERA_REACH;
        let round = camera_at(&draft, Micros(0)).expect("camera");
        assert_eq!(
            (round.tilt, round.pan, round.roll, round.lens),
            (-12.0, 30.0, 20.0, 50.0)
        );
        // Where it stands, in half widths, and the way it looks.
        let at = [round.x, round.y / aspect, CAMERA_REACH + round.z];
        let (st, ct) = round.tilt.to_radians().sin_cos();
        let (sp, cp) = round.pan.to_radians().sin_cos();
        let ahead = [sp * ct, st, -cp * ct];
        // The canvas middle is straight ahead of it, as far as before.
        let to = [-at[0], -at[1], -at[2]];
        let reach = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt();
        assert!((reach - CAMERA_REACH).abs() < 1e-12, "{reach}");
        for k in 0..3 {
            assert!((to[k] / reach - ahead[k]).abs() < 1e-12, "{to:?} {ahead:?}");
        }
        // Looking right it has gone round to the left of the middle.
        assert!(round.x < 0.0 && round.z < 0.0, "{round:?}");
        // Unturned, a pivot moves nothing.
        let segment = &mut draft.tracks[0].segments[0];
        segment.clip.space.rotation_y = 0.0;
        segment.clip.space.rotation_x = 0.0;
        let still = camera_at(&draft, Micros(0)).expect("camera");
        assert!(still.x.abs() < 1e-12 && still.y.abs() < 1e-12 && still.z.abs() < 1e-12);
        // A pivot that does not read leaves the camera turning about its
        // eye.
        assert_eq!(orbited(eye, f64::NAN, aspect), eye);
    }

    #[test]
    fn the_seeing_camera_keeps_its_keyed_focus_sharp() {
        let mut draft = cameras(&[("top", 500_000, 35.0), ("under", 0, 85.0)]);
        // Sharp everywhere unless the camera says otherwise.
        assert_eq!(
            focus_at(&draft, Micros(0)),
            Some(CameraFocus {
                depth: 0.0,
                blur: 0.0
            })
        );
        assert_eq!(focus_at(&Draft::empty("D"), Micros(0)), None);
        draft.materials.cameras[1].focus = -0.8;
        draft.materials.cameras[1].blur = 0.4;
        assert_eq!(
            focus_at(&draft, Micros(0)),
            Some(CameraFocus {
                depth: -0.8,
                blur: 0.4
            })
        );
        // The top camera's focus, keyed, once it covers the time.
        let top = &mut draft.tracks[0].segments[0];
        put_key(top, CAMERA_FOCUS_KEY, Micros(0), 0.0);
        put_key(top, CAMERA_FOCUS_KEY, Micros(1_000), -1.0);
        put_key(top, CAMERA_BLUR_KEY, Micros(0), 3.0);
        assert_eq!(
            focus_at(&draft, Micros(500_500)),
            Some(CameraFocus {
                depth: -0.5,
                blur: 1.0
            }),
            "the blur held to 1"
        );
        // A camera whose pose does not read is passed over for its focus too.
        draft.tracks[0].segments[0].clip.space.z = f64::NAN;
        assert_eq!(
            focus_at(&draft, Micros(500_500)).map(|f| f.depth),
            Some(-0.8)
        );
    }

    #[test]
    fn a_camera_that_does_not_read_is_passed_over() {
        let mut draft = cameras(&[("bad", 0, 0.0), ("good", 0, 85.0)]);
        assert_eq!(camera_at(&draft, Micros(0)).map(|c| c.lens), Some(85.0));
        draft.materials.cameras[0].lens = 50.0;
        draft.tracks[0].segments[0].clip.space.z = f64::NAN;
        assert_eq!(camera_at(&draft, Micros(0)).map(|c| c.lens), Some(85.0));
        // A camera clip with some other material is not a camera.
        draft.tracks[0].segments[0].clip.space.z = 0.0;
        draft.tracks[0].segments[0].material_id = "none".into();
        assert_eq!(camera_at(&draft, Micros(0)).map(|c| c.lens), Some(85.0));
    }

    #[test]
    fn a_camera_row_round_trips() {
        let draft = cameras(&[("a", 0, 35.0)]);
        let json = serde_json::to_value(&draft).expect("json");
        assert_eq!(json["tracks"][0]["type"], "camera");
        assert_eq!(json["materials"]["cameras"][0]["lens"], 35.0);
        let back: Draft = serde_json::from_value(json).expect("draft");
        assert_eq!(back.tracks[0].kind, TrackType::Camera);
        assert_eq!(camera_at(&back, Micros(0)).map(|c| c.lens), Some(35.0));
        // A draft with no camera writes no camera pool.
        let plain = serde_json::to_value(Draft::empty("D")).expect("json");
        assert!(plain["materials"].get("cameras").is_none());
    }

    #[test]
    fn a_preset_moves_the_camera_across_its_clip() {
        let mut draft = cameras(&[("a", 0, 35.0)]);
        draft.materials.cameras[0].preset = "cutlass-camera-push-in".to_owned();
        draft.tracks[0].segments[0].clip.transform.x = 0.1;
        let at = |draft: &Draft, time: i64| camera_at(draft, Micros(time)).unwrap();
        assert_eq!(
            (at(&draft, 0).x, at(&draft, 0).z),
            (0.1, 0.0),
            "at rest on the clip's pose"
        );
        assert_eq!(at(&draft, 500_000).z, -0.25, "half way through the clip");
        assert_eq!(at(&draft, 999_999).lens, 35.0);
        // A dolly zoom keeps lens over distance as it is.
        draft.materials.cameras[0].preset = "cutlass-camera-dolly-zoom".to_owned();
        let seen = |camera: CameraAt| camera.lens / (CAMERA_REACH + camera.z);
        assert!(at(&draft, 500_000).lens > 35.0);
        assert!((seen(at(&draft, 500_000)) - seen(at(&draft, 0))).abs() < 1e-12);
        // An id this build does not know moves nothing.
        draft.materials.cameras[0].preset = "later-preset".to_owned();
        assert_eq!(at(&draft, 500_000).z, 0.0);
    }

    #[test]
    fn a_cameras_own_pose_leaves_out_its_move() {
        let mut draft = cameras(&[("a", 0, 35.0)]);
        draft.materials.cameras[0].preset = "cutlass-camera-push-in".to_owned();
        draft.tracks[0].segments[0].clip.space.z = 0.2;
        let segment = draft.tracks[0].segments[0].clone();
        let pose = camera_pose(&draft, &segment, Micros(999_999)).unwrap();
        assert_eq!((pose.z, pose.lens), (0.2, 35.0));
        let seen = camera_of(&draft, &segment, Micros(999_999)).unwrap();
        assert!(seen.z < 0.0, "the move pushes in on top");
        // Not a camera: no pose.
        draft.materials.cameras.clear();
        assert!(camera_pose(&draft, &segment, Micros(0)).is_none());
    }
}
