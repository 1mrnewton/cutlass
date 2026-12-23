//! A 3D model stands where its clip's card does.

use cutlass_glb::Bounds;
use cutlass_model::{
    CameraAt, Clip, Draft, GroupPose, MaterialCamera, Micros, Point, Segment, TimeRange, Track,
    TrackType, UniformScale,
};

use super::{Card, PictureTransform, cross, gpu_place, model_transform, model_view};
use crate::gpu::ModelView;

const CANVAS: (u32, u32) = (640, 360);
/// Longer than high, and deeper than long.
const BOUNDS: Bounds = Bounds {
    min: [-1.0, 0.0, -2.0],
    max: [3.0, 2.0, 4.0],
};
/// As wide as the canvas and exactly 320 pixels high on it, so the model
/// fits by its width.
const PICTURE: (u32, u32) = (900, 450);

/// A clip, the camera clip over it, and the frameless compound it is in.
#[derive(Clone, Default)]
struct Case {
    clip: Clip,
    camera: Option<CameraAt>,
    group: Option<GroupPose>,
}

/// Tipped, turned and spun, off to one side.
fn posed() -> Clip {
    let mut clip = Clip {
        rotation: 15.0,
        transform: Point::new(0.2, -0.1),
        ..Clip::default()
    };
    clip.space.on = true;
    clip.space.z = 0.3;
    clip.space.rotation_x = 25.0;
    clip.space.rotation_y = -40.0;
    clip
}

fn camera() -> CameraAt {
    CameraAt {
        x: 0.3,
        y: -0.2,
        z: -0.4,
        tilt: 8.0,
        pan: 12.0,
        roll: -20.0,
        lens: 35.0,
    }
}

fn group(in_space: bool) -> GroupPose {
    // Half the size, turned a quarter about its middle, and moved.
    GroupPose {
        linear: [[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5]],
        offset: [60.0, -20.0, 30.0],
        in_space,
    }
}

/// Every way a clip is placed and seen.
fn cases() -> Vec<(&'static str, Case)> {
    let changed = |change: &dyn Fn(&mut Clip)| {
        let mut clip = posed();
        change(&mut clip);
        Case {
            clip,
            ..Case::default()
        }
    };
    let own = |clip: &mut Clip| clip.space.own_lens = 24.0;
    vec![
        ("at rest", Case::default()),
        ("posed", changed(&|_| {})),
        ("flat but posed", changed(&|clip| clip.space.on = false)),
        (
            "about a pivot",
            changed(&|clip| clip.pivot = Point::new(0.8, -0.5)),
        ),
        (
            "round a point behind",
            changed(&|clip| clip.space.pivot_z = -0.6),
        ),
        (
            "sized unevenly",
            changed(&|clip| clip.scale = Point::new(0.5, 1.4)),
        ),
        (
            "flipped across",
            changed(&|clip| clip.flip.horizontal = true),
        ),
        ("flipped down", changed(&|clip| clip.flip.vertical = true)),
        (
            "turned over by its scale",
            changed(&|clip| clip.scale = Point::new(-0.7, -0.7)),
        ),
        ("its own camera", changed(&own)),
        (
            "its own camera, at rest",
            Case {
                clip: {
                    let mut clip = Clip::default();
                    own(&mut clip);
                    clip
                },
                ..Case::default()
            },
        ),
        (
            "the scene's camera",
            Case {
                camera: Some(camera()),
                ..changed(&|_| {})
            },
        ),
        (
            "in a flat compound",
            Case {
                group: Some(group(false)),
                camera: Some(camera()),
                ..changed(&|_| {})
            },
        ),
        (
            "in a compound in 3D",
            Case {
                group: Some(group(true)),
                camera: Some(camera()),
                ..changed(&|_| {})
            },
        ),
        (
            "its own camera in a flat compound",
            Case {
                group: Some(group(false)),
                ..changed(&own)
            },
        ),
        (
            "its own camera in a compound in 3D",
            Case {
                group: Some(group(true)),
                camera: Some(camera()),
                ..changed(&own)
            },
        ),
    ]
}

/// A project with the camera and the compound of `case`.
fn staged(case: &Case) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.group_pose = case.group;
    if let Some(at) = case.camera {
        let mut row = Track::main("cameras");
        row.kind = TrackType::Camera;
        let mut held = Segment::new("cam", "cam", TimeRange::new(0, 1_000_000));
        held.clip.space.on = true;
        held.clip.transform = Point::new(at.x, at.y);
        held.clip.space.z = at.z;
        held.clip.space.rotation_x = at.tilt;
        held.clip.space.rotation_y = at.pan;
        held.clip.rotation = at.roll;
        row.segments.push(held);
        draft.tracks.push(row);
        draft.materials.cameras.push(MaterialCamera {
            id: "cam".into(),
            lens: at.lens,
            ..MaterialCamera::default()
        });
        assert_eq!(cutlass_model::camera_at(&draft, Micros(0)), Some(at));
    }
    draft
}

fn seen(case: &Case) -> (PictureTransform, ModelView) {
    let draft = staged(case);
    let separate = UniformScale {
        on: false,
        ..UniformScale::default()
    };
    let transform =
        model_transform(&draft, Micros(0), &case.clip, &separate, CANVAS).expect("a transform");
    let view = model_view(transform, PICTURE, &BOUNDS, CANVAS).expect("a view");
    (transform, view)
}

/// Pixels of the card to a unit of the model: the card is as wide as the
/// canvas, and the model's longest side across fills most of it.
const UNIT: f64 = 640.0 * 0.8 / 6.0;

fn near(label: &str, a: (f64, f64), b: (f64, f64)) {
    let off = (a.0 - b.0).hypot(a.1 - b.1);
    assert!(off < 1e-6, "{label}: {a:?} against {b:?}");
}

#[test]
fn a_models_points_on_its_card_are_drawn_where_the_card_is() {
    for (label, case) in cases() {
        let (transform, view) = seen(&case);
        let place = gpu_place(transform, PICTURE, CANVAS).expect("a place");
        let forward = place.inverse().expect("an inverse");
        for (x, y) in [(0.0, 0.0), (-2.0, -1.0), (2.0, 1.0), (1.5, -0.5)] {
            // The picture's pixel over that point of the model.
            let scale = f64::from(PICTURE.0) / f64::from(CANVAS.0) * UNIT;
            let (u, v) = (450.0 + x * scale, 225.0 - y * scale);
            near(
                label,
                view.project([1.0 + x, 1.0 + y, 1.0]).expect("ahead"),
                forward.apply(u, v).expect("ahead"),
            );
        }
    }
}

/// The eight corners, in front of the card and behind it, are where
/// [`Card::seen`] draws a card moved that far along its front.
#[test]
fn a_models_corners_are_drawn_where_the_card_sees_them() {
    for (label, case) in cases() {
        let (transform, view) = seen(&case);
        let card = Card::of(
            transform,
            transform.space.expect("a depth"),
            PICTURE,
            CANVAS,
        )
        .expect("a card");
        let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        // Square to the card, sized as the mean of its two sides.
        let front = cross(card.a, card.b);
        let size = (length(card.a) * length(card.b)).sqrt() / length(front);
        for corner in 0..8 {
            let at = [0, 1, 2].map(|axis| {
                f64::from(if corner >> axis & 1 == 0 {
                    BOUNDS.min[axis]
                } else {
                    BOUNDS.max[axis]
                })
            });
            let from_middle = at.map(|value| (value - 1.0) * UNIT);
            let t = [0, 1, 2].map(|row| card.t[row] + front[row] * size * from_middle[2]);
            let camera = card.camera;
            let map = card.seen(camera.turned(card.a), camera.turned(card.b), camera.sees(t));
            let flip = |on: bool| if on { -1.0 } else { 1.0 };
            let half = (320.0, 160.0);
            let x = from_middle[0] * flip(transform.flip_h) - transform.pivot_x * half.0;
            let y = from_middle[1] * flip(transform.flip_v) - transform.pivot_y * half.1;
            near(
                label,
                view.project(at).expect("ahead"),
                map.apply(x, y).expect("ahead"),
            );
        }
    }
}

/// Turned a quarter, with nothing else done to it, what stood out toward
/// the viewer lies to the right on the canvas plane, pixel for pixel.
#[test]
fn a_models_depth_is_as_long_as_its_width() {
    let mut clip = Clip::default();
    clip.space.on = true;
    clip.space.rotation_y = 90.0;
    let (_, view) = seen(&Case {
        clip,
        ..Case::default()
    });
    for depth in [-3.0, 0.0, 2.0] {
        near(
            "a quarter turn",
            view.project([1.0, 1.0, 1.0 + depth]).expect("ahead"),
            (320.0 + depth * UNIT, 180.0),
        );
    }
    // At rest the near side is seen larger than the far one.
    let (_, view) = seen(&Case::default());
    let wide = |z: f32| {
        let at = |x: f64| view.project([x, 1.0, f64::from(z)]).expect("ahead").0;
        at(3.0) - at(-1.0)
    };
    assert!(wide(BOUNDS.max[2]) > wide(BOUNDS.min[2]) + 20.0);
}

#[test]
fn a_high_model_fits_by_its_height_and_a_flat_one_by_what_it_has() {
    let clip = Clip::default();
    let draft = Draft::empty("draft");
    let transform = model_transform(&draft, Micros(0), &clip, &UniformScale::default(), CANVAS)
        .expect("a transform");
    let size = |bounds: Bounds| {
        let view = model_view(transform, (100, 100), &bounds, CANVAS).expect("a view");
        view.to_camera[0][0]
    };
    let boxed = |x: f32, y: f32, z: f32| Bounds {
        min: [0.0; 3],
        max: [x, y, z],
    };
    // A square picture on this canvas is 360 pixels a side.
    let full = 360.0 * 0.8;
    assert!((size(boxed(1.0, 4.0, 1.0)) - full / 4.0).abs() < 1e-9);
    assert!((size(boxed(2.0, 0.0, 0.0)) - full / 2.0).abs() < 1e-9);
    assert!((size(boxed(0.0, 0.0, 5.0)) - full / 5.0).abs() < 1e-9);
    assert!((size(boxed(0.0, 0.0, 0.0)) - 1.0).abs() < 1e-9);
}

#[test]
fn a_model_scaled_to_nothing_or_past_counting_is_not_seen() {
    let draft = Draft::empty("draft");
    let view = |scale: f64, bounds: &Bounds| {
        let clip = Clip {
            scale: Point::new(scale, scale),
            ..Clip::default()
        };
        let separate = UniformScale {
            on: false,
            ..UniformScale::default()
        };
        let transform = model_transform(&draft, Micros(0), &clip, &separate, CANVAS)?;
        model_view(transform, PICTURE, bounds, CANVAS)
    };
    assert!(view(1.0, &BOUNDS).is_some());
    assert!(view(0.0, &BOUNDS).is_none());
    assert!(view(f64::MAX, &BOUNDS).is_none());
    let huge = Bounds {
        min: [f32::NEG_INFINITY; 3],
        max: [f32::INFINITY; 3],
    };
    assert!(view(1.0, &huge).is_none());
}

/// A mask on a model is measured on the canvas, however the model stands
/// and whatever sees it.
#[test]
fn a_models_masks_are_measured_on_the_canvas() {
    for (label, case) in cases() {
        let map = mask_map(&case);
        let at = |x: f64, y: f64| map.apply(x, y).expect("ahead");
        if case.group.is_none() {
            near(label, at(320.0, 180.0), (0.0, 0.0));
            near(label, at(0.0, 0.0), (-1.0, 1.0));
            near(label, at(640.0, 360.0), (1.0, -1.0));
        }
    }
}

/// In a frameless compound it is that compound's canvas, moved, sized and
/// spun as the compound is, and never seen edge on.
#[test]
fn a_models_masks_go_along_with_the_frameless_compound_it_is_in() {
    let mut turned = posed();
    turned.space.rotation_y = 90.0;
    let map = mask_map(&Case {
        clip: turned.clone(),
        group: Some(GroupPose {
            offset: [60.0, -20.0, 0.0],
            ..group(false)
        }),
        ..Case::default()
    });
    let at = |x: f64, y: f64| map.apply(x, y).expect("ahead");
    near("its middle", at(380.0, 200.0), (0.0, 0.0));
    // Half the size and turned a quarter: its right side is up.
    near("its right side", at(380.0, 40.0), (1.0, 0.0));
    near("its upper side", at(290.0, 200.0), (0.0, 1.0));

    // The compound itself turned until its canvas is seen edge on.
    let map = mask_map(&Case {
        clip: turned,
        group: Some(GroupPose {
            linear: [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
            offset: [0.0; 3],
            in_space: true,
        }),
        ..Case::default()
    });
    let at = |x: f64, y: f64| map.apply(x, y).expect("ahead");
    near("edge on, its middle", at(320.0, 180.0), (0.0, 0.0));
    near("edge on, its corner", at(640.0, 0.0), (1.0, 1.0));
}

/// Where a mask on the model of `case` is measured.
fn mask_map(case: &Case) -> crate::media::Projective {
    let mut draft = staged(case);
    draft.materials.videos.push(cutlass_model::MaterialVideo {
        path: "robot.glb".to_owned(),
        width: PICTURE.0 as i32,
        height: PICTURE.1 as i32,
        ..cutlass_model::MaterialVideo::new("robot")
    });
    let mut segment = Segment::new("robot", "robot", TimeRange::new(0, 1_000_000));
    segment.clip = case.clip.clone();
    crate::media::clip_frame(&draft, &segment, Micros(0), CANVAS).expect("a frame")
}
