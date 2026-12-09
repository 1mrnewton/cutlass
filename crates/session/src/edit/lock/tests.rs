use cutlass_model::{
    LockWith, MaterialCanvas, MaterialVideo, Micros, Segment, TimeRange, Track, TrackAttribute,
    TrackMode, TrackPath, TrackSample, TrackType, clip_at, key_offsets,
};

use super::*;
use crate::Request;
use crate::edit::apply_request;

/// A 1920 by 1080 canvas with a 1920 by 1080 video clip `v` over two
/// seconds, filling it at scale 1, and a sticker `s` on its own lane.
fn draft() -> Draft {
    let mut draft = Draft::empty("D");
    draft.canvas_config.width = 1920;
    draft.canvas_config.height = 1080;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        width: 1920,
        height: 1080,
        ..MaterialVideo::default()
    });
    draft.tracks[0]
        .segments
        .push(Segment::new("v", "m", TimeRange::new(0, 2_000_000)));
    let mut lane = Track::main("stickers");
    lane.kind = TrackType::Sticker;
    lane.segments
        .push(Segment::new("s", "art", TimeRange::new(0, 2_000_000)));
    draft.tracks.push(lane);
    draft
}

/// A square subject `half` canvas halves across at `middle` (canvas units).
fn square(middle: (f64, f64), half: f64) -> [(f64, f64); 4] {
    let (hx, hy) = (half, half * 960.0 / 540.0);
    [
        (middle.0 - hx, middle.1 + hy),
        (middle.0 + hx, middle.1 + hy),
        (middle.0 + hx, middle.1 - hy),
        (middle.0 - hx, middle.1 - hy),
    ]
}

/// 60 frames at 30 a second, `at(t)` the subject's middle and half side.
fn path(at: impl Fn(f64) -> ((f64, f64), f64)) -> TrackPath {
    TrackPath {
        mode: TrackMode::Object,
        samples: (0..60)
            .map(|i| {
                let (middle, half) = at(f64::from(i));
                TrackSample {
                    time: Micros(i64::from(i) * 1_000_000 / 30),
                    corners: square(middle, half),
                }
            })
            .collect(),
    }
}

/// A subject sliding right from (-0.5, 0) by 0.01 a frame.
fn slide() -> TrackPath {
    path(|t| ((-0.5 + 0.01 * t, 0.0), 0.1))
}

fn frame(t: i64) -> Micros {
    Micros(t * 1_000_000 / 30)
}

fn ask<'a>(
    segment_id: &'a SegmentId,
    lock_id: &'a MaterialId,
    canvas_id: &'a MaterialId,
    path: &'a TrackPath,
    anchor: i64,
    picture: (f64, f64),
    with: LockWith,
) -> LockAsk<'a> {
    LockAsk {
        segment_id,
        lock_id,
        anchor: Micros(anchor),
        path,
        picture,
        with,
        canvas_id,
    }
}

fn lock_with(draft: &mut Draft, path: &TrackPath, with: LockWith) -> Result<(), EditError> {
    let (v, l, c) = ("v".into(), "lock-1".into(), "canvas-1".into());
    lock(draft, &ask(&v, &l, &c, path, 0, (1.0, 1.0), with))
}

const PLAIN: LockWith = LockWith {
    fit: false,
    keep_size: false,
    blur: false,
};

fn clip(draft: &Draft) -> &Segment {
    &draft.tracks[0].segments[0]
}

/// The clip's place and scale across at `time`.
fn pose(draft: &Draft, time: Micros) -> ((f64, f64), f64) {
    let (clip, uniform) = clip_at(clip(draft), &draft.keyframe_graph_list, time).unwrap();
    let scale = if uniform.on {
        uniform.value
    } else {
        clip.scale.x
    };
    ((clip.transform.x, clip.transform.y), scale)
}

/// Where the subject's middle is drawn on the canvas at frame `t` with the
/// clip's pose then, from where it was with the clip at rest.
fn subject_on_canvas(draft: &Draft, path: &TrackPath, t: usize) -> (f64, f64) {
    let c = path.samples[t].corners;
    let middle = (
        c.iter().map(|p| p.0).sum::<f64>() / 4.0,
        c.iter().map(|p| p.1).sum::<f64>() / 4.0,
    );
    let ((x, y), scale) = pose(draft, path.samples[t].time);
    (x + scale * middle.0, y + scale * middle.1)
}

#[test]
fn the_picture_moves_against_the_subject_so_it_holds_still() {
    let mut draft = draft();
    let slide = slide();
    lock_with(&mut draft, &slide, PLAIN).unwrap();
    for t in [0, 17, 42, 59] {
        let at = subject_on_canvas(&draft, &slide, t);
        assert!(
            (at.0 + 0.5).abs() < 0.005 && at.1.abs() < 1e-6,
            "{t}: {at:?}"
        );
    }
    let ((x, _), scale) = pose(&draft, frame(59));
    assert!((x + 0.59).abs() < 0.005, "{x}");
    assert!((scale - 1.0).abs() < 1e-9);
    // A straight slide needs only its ends.
    assert_eq!(key_offsets(clip(&draft)).len(), 2);
    let record = &draft.materials.lock_objects[0];
    assert_eq!(record.kind, LOCK_OBJECT);
    assert_eq!(record.fields["segment_id"], "v");
    assert_eq!(record.fields["adjust_fit"], false);
    assert_eq!(record.fields["path"].as_array().unwrap().len(), 60);
    assert!(clip(&draft).extra_material_refs.contains(&"lock-1".into()));
}

#[test]
fn lock_object_size_scales_the_picture_against_a_growing_subject() {
    let mut draft = draft();
    let grow = path(|t| ((0.2, 0.0), 0.1 * (1.0 + t / 59.0)));
    let with = LockWith {
        keep_size: true,
        ..PLAIN
    };
    lock_with(&mut draft, &grow, with).unwrap();
    let ((x, _), scale) = pose(&draft, frame(59));
    assert!((scale - 0.5).abs() < 0.01, "{scale}");
    assert!((x - 0.1).abs() < 0.005, "{x}");
    let at = subject_on_canvas(&draft, &grow, 59);
    assert!((at.0 - 0.2).abs() < 0.005, "{at:?}");
}

#[test]
fn fit_to_canvas_zooms_once_just_enough_to_hide_every_edge() {
    let mut draft = draft();
    let slide = slide();
    let with = LockWith { fit: true, ..PLAIN };
    lock_with(&mut draft, &slide, with).unwrap();
    let zoom = draft.materials.lock_objects[0].fields["zoom"]
        .as_f64()
        .unwrap();
    // The last frame needs it most: 0.5 + 0.09 z + 1 <= z.
    assert!((zoom - 1.5 / 0.91).abs() < 1e-6, "{zoom}");
    for t in 0..60 {
        let ((x, y), scale) = pose(&draft, frame(t));
        assert!((scale - zoom).abs() < 1e-6);
        assert!(x.abs() + 1.0 <= scale + 1e-3, "edge shows at {t}: {x}");
        assert!(y.abs() + 1.0 <= scale + 1e-3);
        let at = subject_on_canvas(&draft, &slide, t as usize);
        assert!((at.0 + 0.5).abs() < 0.005, "{t}: {at:?}");
    }
}

#[test]
fn fit_does_not_zoom_a_picture_that_already_covers_the_canvas() {
    let mut draft = draft();
    let still = path(|_| ((0.3, 0.1), 0.1));
    let with = LockWith { fit: true, ..PLAIN };
    lock_with(&mut draft, &still, with).unwrap();
    assert_eq!(draft.materials.lock_objects[0].fields["zoom"], 1.0);
    let ((x, y), scale) = pose(&draft, frame(30));
    assert!(x.abs() < 1e-9 && y.abs() < 1e-9 && (scale - 1.0).abs() < 1e-9);
}

#[test]
fn blur_canvas_adds_a_blurred_copy_that_unlock_takes_off_again() {
    let mut draft = draft();
    lock_with(&mut draft, &slide(), LockWith::default()).unwrap();
    let canvas = draft
        .materials
        .canvases
        .iter()
        .find(|c| c.id.as_str() == "canvas-1")
        .expect("a backdrop");
    assert_eq!(canvas.kind, "canvas_blur");
    assert!((canvas.blur - LOCK_BLUR).abs() < 1e-12);
    assert_eq!(draft.materials.lock_objects[0].fields["canvas"], "canvas-1");

    unlock(&mut draft, &"v".into()).unwrap();
    assert!(draft.materials.canvases.is_empty());
    assert!(draft.materials.lock_objects.is_empty());
    assert!(clip(&draft).common_keyframes.is_empty());
    assert!(clip(&draft).extra_material_refs.is_empty());
    let ((x, y), scale) = pose(&draft, frame(59));
    assert!(x.abs() < 1e-12 && y.abs() < 1e-12 && (scale - 1.0).abs() < 1e-12);
}

#[test]
fn a_backdrop_the_clip_already_had_is_left_as_it_was() {
    let mut draft = draft();
    draft.materials.canvases.push(MaterialCanvas {
        id: "own".into(),
        kind: "canvas_color".into(),
        color: "#ff0000".into(),
        ..MaterialCanvas::default()
    });
    draft.tracks[0].segments[0]
        .extra_material_refs
        .push("own".into());
    lock_with(&mut draft, &slide(), LockWith::default()).unwrap();
    assert_eq!(draft.materials.canvases.len(), 1);
    assert_eq!(draft.materials.canvases[0].kind, "canvas_color");
    assert!(
        draft.materials.lock_objects[0]
            .fields
            .get("canvas")
            .is_none()
    );
    unlock(&mut draft, &"v".into()).unwrap();
    assert_eq!(draft.materials.canvases.len(), 1);
    assert!(clip(&draft).extra_material_refs.contains(&"own".into()));
}

#[test]
fn turning_blur_off_on_a_new_plan_takes_the_added_copy_off() {
    let mut draft = draft();
    let slide = slide();
    lock_with(&mut draft, &slide, LockWith::default()).unwrap();
    lock_with(&mut draft, &slide, PLAIN).unwrap();
    assert!(draft.materials.canvases.is_empty());
    assert_eq!(draft.materials.lock_objects.len(), 1);
    // And on again adds it again.
    lock_with(&mut draft, &slide, LockWith::default()).unwrap();
    assert_eq!(draft.materials.canvases.len(), 1);
}

#[test]
fn locking_again_plans_from_the_clips_own_pose_not_the_last_lock() {
    let mut draft = draft();
    let slide = slide();
    lock_with(&mut draft, &slide, PLAIN).unwrap();
    let first = pose(&draft, frame(59));
    lock_with(&mut draft, &slide, PLAIN).unwrap();
    assert_eq!(pose(&draft, frame(59)), first);
    assert_eq!(draft.materials.lock_objects.len(), 1);
    assert_eq!(clip(&draft).extra_material_refs.len(), 1);
}

#[test]
fn unlocked_gives_the_draft_as_a_new_track_measures_it() {
    let mut draft = draft();
    lock_with(&mut draft, &slide(), LockWith::default()).unwrap();
    let measured = unlocked(&draft, &"v".into());
    assert!(measured.tracks[0].segments[0].common_keyframes.is_empty());
    assert!(measured.materials.lock_objects.is_empty());
    assert_eq!(draft.materials.lock_objects.len(), 1);
    let plain = self::draft();
    assert_eq!(unlocked(&plain, &"v".into()), plain);
}

#[test]
fn camera_tracking_and_auto_reframe_replace_each_other() {
    let mut draft = draft();
    crate::edit::enhance::set_reframe(&mut draft, &"v".into(), "9:16", 2, 2).unwrap();
    let reframed = |draft: &Draft| match draft.materials.get("m") {
        Some(MaterialRef::Video(video)) => video.reframe().is_some(),
        _ => panic!("the video"),
    };
    assert!(reframed(&draft));
    lock_with(&mut draft, &slide(), LockWith::default()).unwrap();
    assert!(!reframed(&draft));
    assert_eq!(draft.materials.lock_objects.len(), 1);

    crate::edit::enhance::set_reframe(&mut draft, &"v".into(), "9:16", 2, 2).unwrap();
    assert!(reframed(&draft));
    assert!(draft.materials.lock_objects.is_empty());
    assert!(draft.materials.canvases.is_empty());
    assert!(clip(&draft).common_keyframes.is_empty());
}

#[test]
fn only_an_unlocked_movie_clip_can_be_camera_tracked() {
    let base = draft();
    let slide = slide();
    let (s, l, c) = ("s".into(), "lock-1".into(), "c".into());
    let mut sticker = base.clone();
    let refused = lock(&mut sticker, &ask(&s, &l, &c, &slide, 0, (1.0, 1.0), PLAIN));
    assert_eq!(refused, Err(EditError::NotVideo));
    assert_eq!(sticker, base);

    let mut photo = base.clone();
    photo.materials.videos[0].kind = "photo".into();
    assert_eq!(
        lock_with(&mut photo, &slide, PLAIN),
        Err(EditError::NotVideo)
    );

    let mut locked = base.clone();
    locked.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
    assert!(lock_with(&mut locked, &slide, PLAIN).is_err());
    assert!(locked.materials.lock_objects.is_empty());
}

#[test]
fn a_bad_path_anchor_or_picture_leaves_the_draft_alone() {
    let base = draft();
    let mut draft = base.clone();
    let slide = slide();
    let (v, l, c) = ("v".into(), "lock-1".into(), "c".into());
    let run = |draft: &mut Draft, path: &TrackPath, anchor: i64, picture: (f64, f64)| {
        lock(
            draft,
            &ask(&v, &l, &c, path, anchor, picture, LockWith::default()),
        )
    };
    assert_eq!(
        run(&mut draft, &slide, 5_000_000, (1.0, 1.0)),
        Err(EditError::Track)
    );
    assert_eq!(
        run(&mut draft, &slide, 0, (0.0, 1.0)),
        Err(EditError::Track)
    );
    assert_eq!(
        run(&mut draft, &slide, 0, (f64::NAN, 1.0)),
        Err(EditError::Track)
    );
    let mut long = slide.clone();
    long.samples.last_mut().unwrap().time = Micros(3_000_000);
    assert_eq!(run(&mut draft, &long, 0, (1.0, 1.0)), Err(EditError::Track));
    let mut shuffled = slide.clone();
    shuffled.samples.swap(3, 4);
    assert_eq!(
        run(&mut draft, &shuffled, 0, (1.0, 1.0)),
        Err(EditError::Track)
    );
    assert_eq!(draft, base);
    // A record id another material has.
    draft.materials.lock_objects.push(RawMaterial {
        id: "lock-1".into(),
        kind: "something".into(),
        fields: Map::new(),
    });
    let before = draft.clone();
    assert_eq!(
        run(&mut draft, &slide, 0, (1.0, 1.0)),
        Err(EditError::duplicate_material("lock-1"))
    );
    assert_eq!(draft, before);
}

#[test]
fn unlock_needs_a_lock() {
    let mut draft = draft();
    assert_eq!(unlock(&mut draft, &"v".into()), Err(EditError::Track));
    assert!(unlock(&mut draft, &"nope".into()).is_err());
}

#[test]
fn the_request_reads_with_its_choices_left_out_and_runs_as_one_edit() {
    let text = r#"{"op":"lock_object","segment_id":"v","lock_id":"lock-1","anchor":0,
        "path":{"mode":"object","samples":[
            {"time":0,"corners":[[-0.6,0.2],[-0.4,0.2],[-0.4,-0.2],[-0.6,-0.2]]},
            {"time":33333,"corners":[[-0.5,0.2],[-0.3,0.2],[-0.3,-0.2],[-0.5,-0.2]]}]},
        "picture":[1.0,1.0],"canvas_id":"canvas-1"}"#;
    let request: Request = serde_json::from_str(text).unwrap();
    let Request::LockObject { with, .. } = &request else {
        panic!("{request:?}");
    };
    assert_eq!(*with, LockWith::default());
    let mut draft = draft();
    apply_request(&mut draft, &request).unwrap();
    assert_eq!(draft.materials.lock_objects.len(), 1);
    apply_request(
        &mut draft,
        &Request::Unlock {
            segment_id: "v".into(),
        },
    )
    .unwrap();
    assert!(draft.materials.lock_objects.is_empty());
}

#[test]
fn a_track_request_from_before_scale_and_distance_follows_with_both() {
    let text = r#"{"op":"track","target":"v","followers":["s"],"tracking_id":"t","anchor":0,
        "path":{"mode":"object","samples":[]}}"#;
    let request: Request = serde_json::from_str(text).unwrap();
    let Request::Track { with, .. } = request else {
        panic!("{request:?}");
    };
    assert!(with.scale && with.distance);
}
