use cutlass_effects::{MaskArt, MaskShape, segment_masks};
use cutlass_model::{Draft, Segment, ShapePoint, TimeRange};
use cutlass_session::Session;

use super::*;

/// A 200 by 100 clip filling a 200 by 100 canvas: its middle at (100, 50),
/// one clip part 100 pixels across and 50 up.
fn frame() -> ClipFrame {
    ClipFrame::from_canvas((100.0, 50.0), (200.0, 50.0), (100.0, 0.0)).unwrap()
}

fn draft_with(mask: Mask) -> Draft {
    let mut draft = Draft::empty("D");
    draft.canvas_config.width = 200;
    draft.canvas_config.height = 100;
    draft.tracks[0]
        .segments
        .push(Segment::new("a", "m", TimeRange::new(0, 1_000_000)));
    let mut session = Session::open_project(draft);
    apply(
        &mut session,
        vec![Request::AddMask {
            segment_id: "a".into(),
            material_id: "m1".into(),
            mask,
            art: None,
            color: false,
        }],
    );
    session.draft().clone()
}

fn apply(session: &mut Session, requests: Vec<Request>) {
    let revision = session.revision();
    session.apply(revision, &requests).unwrap();
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-3
}

#[test]
fn a_clip_frame_goes_both_ways() {
    let frame = frame();
    assert_eq!(frame.clip(100.0, 50.0), Some((0.0, 0.0)));
    let (u, v) = frame.clip(150.0, 25.0).unwrap();
    assert!(close(u, 0.5) && close(v, 0.5));
    let (x, y) = frame.canvas(0.5, 0.5).unwrap();
    assert!(close(x, 150.0) && close(y, 25.0));
    assert_eq!(
        ClipFrame::from_canvas((0.0, 0.0), (1.0, 1.0), (2.0, 2.0)),
        None
    );
}

/// The same clip seen in 3D: the divisor `0.002 x + 0.8` grows to the
/// right, so the clip looks nearer on the left; left of x = -400 the
/// canvas is past what the camera sees of it.
fn seen() -> ClipFrame {
    let [a, b, c, d, e, f, ..] = frame().0;
    ClipFrame([a, b, c, d, e, f, 0.002, 0.0, 0.8], frame().1)
}

#[test]
fn a_clip_frame_seen_in_3d_goes_both_ways_and_stops_at_the_horizon() {
    let frame = seen();
    for (x, y) in [(0.0, 0.0), (150.0, 25.0), (37.5, 90.0), (-300.0, 10.0)] {
        let (u, v) = frame.clip(x, y).expect("seen");
        let (bx, by) = frame.canvas(u, v).expect("back");
        assert!(close(bx, x) && close(by, y), "{x} {y} came back {bx} {by}");
    }
    // Divided: halfway across the canvas is not halfway across the clip.
    let (u, _) = frame.clip(150.0, 50.0).unwrap();
    assert!(!close(u, 0.5), "{u}");
    // Any multiple is the same map, however small.
    let small = ClipFrame(frame.0.map(|value| value * 1e-5), frame.1);
    let (x, y) = small.canvas(0.25, -0.5).unwrap();
    let (bx, by) = frame.canvas(0.25, -0.5).unwrap();
    assert!(close(x, bx) && close(y, by));
    assert_eq!(frame.clip(-500.0, 50.0), None);
    assert_eq!(frame.clip(-400.0, 50.0), None);
}

#[test]
fn a_finger_past_the_horizon_draws_nothing_there() {
    let mask = Mask::new(MaskShape::Brush);
    let frame = seen();
    let trace = [(10.0, 10.0), (-500.0, 10.0), (40.0, 30.0)];
    let stroke = brush_stroke(&mask, &frame, &trace, 6.0, false).expect("a stroke");
    assert_eq!(stroke.points.len(), 2);
    let pen = |far: f64| {
        let point = |x: f64, y: f64| ShapePoint {
            at: [x, y],
            handle_in: [0.0, 0.0],
            handle_out: [0.0, 0.0],
            round: 0.0,
        };
        pen_art(
            &Mask::new(MaskShape::Pen),
            &frame,
            &[point(20.0, 20.0), point(far, 20.0), point(60.0, 80.0)],
        )
    };
    assert!(pen(120.0).is_some());
    assert_eq!(pen(-500.0), None);
    // A drag that wanders past it leaves the mask as it began.
    let mask = Mask::new(MaskShape::Rectangle);
    let draft = draft_with(mask);
    let drag = MaskGesture::begin(
        &draft,
        &"a".into(),
        (0, false),
        frame,
        Micros(0),
        MaskHandle::Move,
        (100.0, 50.0),
    )
    .expect("a drag");
    assert_eq!(drag.step(-600.0, 50.0), mask);
    assert_ne!(drag.step(120.0, 50.0), mask);
}

#[test]
fn handles_sit_on_the_box_and_a_press_finds_them() {
    let mask = Mask {
        x: 0.2,
        width: 0.3,
        height: 0.4,
        ..Mask::new(MaskShape::Rectangle)
    };
    let frame = frame();
    let handles = mask_handles(&mask, &frame).unwrap();
    assert!(close(handles.middle.0, 120.0) && close(handles.middle.1, 50.0));
    // Top left: x 0.2 - 0.3, y 0.4 up.
    assert!(close(handles.corners[0].0, 90.0) && close(handles.corners[0].1, 30.0));
    assert!(handles.turn.1 < handles.corners[0].1);
    assert!(handles.feather.1 > handles.corners[3].1);
    let pick = |x, y| mask_pick(&mask, &frame, x, y, 6.0);
    assert_eq!(pick(handles.turn.0, handles.turn.1), Some(MaskHandle::Turn));
    assert_eq!(
        pick(handles.feather.0, handles.feather.1),
        Some(MaskHandle::Feather)
    );
    assert_eq!(
        pick(152.0, 71.0),
        Some(MaskHandle::Corner {
            right: true,
            up: false
        })
    );
    assert_eq!(pick(125.0, 45.0), Some(MaskHandle::Move));
    assert_eq!(pick(10.0, 10.0), None);
}

/// A turned box's handles make a box with square corners on a clip that is
/// not square, they sit on the edge the mask cuts, and a corner dragged to
/// where it is leaves the size alone. One measured the old way has its
/// handles on its own skewed edge.
#[test]
fn a_turned_masks_handles_sit_on_its_own_edge() {
    let frame = frame();
    for true_shape in [true, false] {
        let mask = Mask {
            x: 0.1,
            width: 0.3,
            height: 0.4,
            rotation: 30.0,
            true_shape,
            ..Mask::new(MaskShape::Rectangle)
        };
        let handles = mask_handles(&mask, &frame).unwrap();
        let [a, b, c, _] = handles.corners;
        let across = (b.0 - a.0, b.1 - a.1);
        let down = (c.0 - b.0, c.1 - b.1);
        let lean = across.0 * down.0 + across.1 * down.1;
        assert_eq!(lean.abs() < 1e-3, true_shape, "{lean}");
        // Halfway along the top edge, a pixel in is kept and one out not.
        let middle = handles.middle;
        let top = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
        let cover = |part: f64| {
            let (x, y) = (
                middle.0 + (top.0 - middle.0) * part,
                middle.1 + (top.1 - middle.1) * part,
            );
            let (u, v) = frame.clip(x, y).unwrap();
            mask.coverage(u as f32, v as f32, frame.1)
        };
        assert!(cover(0.95) > 0.99 && cover(1.05) < 0.01);
        let draft = draft_with(mask);
        let corner = MaskHandle::Corner {
            right: true,
            up: true,
        };
        let place = (0, false);
        let drag = MaskGesture::begin(&draft, &"a".into(), place, frame, Micros(0), corner, b)
            .unwrap()
            .step(b.0, b.1);
        assert!(close(f64::from(drag.width), 0.3) && close(f64::from(drag.height), 0.4));
        // A finger carried a quarter turn round the middle turns it that.
        let (dx, dy) = (handles.turn.0 - middle.0, handles.turn.1 - middle.1);
        let turned = MaskGesture::begin(
            &draft,
            &"a".into(),
            place,
            frame,
            Micros(0),
            MaskHandle::Turn,
            handles.turn,
        )
        .unwrap()
        .step(middle.0 + dy, middle.1 - dx);
        assert_eq!(close(f64::from(turned.rotation), 120.0), true_shape);
    }
}

#[test]
fn a_drag_moves_sizes_turns_and_softens_the_mask() {
    let mask = Mask {
        width: 0.2,
        height: 0.2,
        ..Mask::new(MaskShape::Circle)
    };
    let draft = draft_with(mask);
    let frame = frame();
    let begin = |handle, at| {
        MaskGesture::begin(
            &draft,
            &"a".into(),
            (0, false),
            frame,
            Micros(0),
            handle,
            at,
        )
        .unwrap()
    };
    let moved = begin(MaskHandle::Move, (100.0, 50.0)).step(130.0, 40.0);
    assert!(close(f64::from(moved.x), 0.3) && close(f64::from(moved.y), 0.2));
    let sized = begin(
        MaskHandle::Corner {
            right: true,
            up: true,
        },
        (120.0, 40.0),
    )
    .step(150.0, 25.0);
    assert!(close(f64::from(sized.width), 0.5) && close(f64::from(sized.height), 0.5));
    // From straight up to straight left is a quarter turn the other way.
    let turned = begin(MaskHandle::Turn, (100.0, 30.0)).step(80.0, 50.0);
    assert!(
        close(f64::from(turned.rotation), 90.0),
        "{}",
        turned.rotation
    );
    let soft = begin(MaskHandle::Feather, (100.0, 70.0)).step(100.0, 80.0);
    assert!(close(f64::from(soft.feather), 0.4), "{}", soft.feather);
    let hard = begin(MaskHandle::Feather, (100.0, 70.0)).step(100.0, 0.0);
    assert_eq!(hard.feather, 0.0);
}

#[test]
fn a_drag_on_an_unkeyed_mask_changes_it_and_on_a_keyed_one_keys_it() {
    let draft = draft_with(Mask::new(MaskShape::Circle));
    let frame = frame();
    let gesture = MaskGesture::begin(
        &draft,
        &"a".into(),
        (0, false),
        frame,
        Micros(500_000),
        MaskHandle::Move,
        (100.0, 50.0),
    )
    .unwrap();
    let moved = gesture.step(110.0, 50.0);
    let requests = gesture.requests(&moved, &"copy".into());
    assert!(matches!(
        &requests[..],
        [Request::EditMask { index: 0, .. }]
    ));
    let mut session = Session::open_project(draft);
    apply(&mut session, requests);
    apply(
        &mut session,
        vec![Request::KeyValues {
            segment_id: "a".into(),
            offset: Micros(0),
            values: vec![(MASK_KEYS[0].to_owned(), 0.0)],
        }],
    );
    let draft = session.draft().clone();
    let gesture = MaskGesture::begin(
        &draft,
        &"a".into(),
        (0, false),
        frame,
        Micros(500_000),
        MaskHandle::Move,
        (100.0, 50.0),
    )
    .unwrap();
    let requests = gesture.requests(&gesture.step(150.0, 50.0), &"copy".into());
    let [Request::KeyValues { offset, values, .. }] = &requests[..] else {
        panic!("{requests:?}");
    };
    assert_eq!(*offset, Micros(500_000));
    assert_eq!(values[0], (MASK_KEYS[0].to_owned(), 0.5));
    assert_eq!(values.len(), MASK_KEYS.len());
    // No mask at that place: no gesture.
    assert!(
        MaskGesture::begin(
            &draft,
            &"a".into(),
            (3, false),
            frame,
            Micros(0),
            MaskHandle::Move,
            (0.0, 0.0)
        )
        .is_none()
    );
}

#[test]
fn a_finger_draws_brush_strokes_and_a_pen_outline_in_the_box() {
    let mask = Mask::new(MaskShape::Brush);
    let frame = frame();
    let trace = [
        (100.0, 50.0),
        (100.5, 50.0),
        (150.0, 50.0),
        (150.0, f64::NAN),
    ];
    let stroke = brush_stroke(&mask, &frame, &trace, 10.0, false).unwrap();
    assert_eq!(stroke.points, vec![[0.0, 0.0], [0.5, 0.0]]);
    assert!((stroke.size - 0.1).abs() < 1e-4, "{}", stroke.size);
    let art = brush_art(None, stroke.clone());
    let art = brush_art(
        Some(&art),
        BrushStroke {
            erase: true,
            ..stroke
        },
    );
    let MaskArt::Brush { strokes } = &art else {
        panic!()
    };
    assert_eq!(strokes.len(), 2);
    assert!(art.is_valid());
    assert_eq!(brush_stroke(&mask, &frame, &[], 10.0, false), None);
    let corner = |x: f64, y: f64| ShapePoint {
        at: [x, y],
        ..ShapePoint::default()
    };
    let pen = Mask::new(MaskShape::Pen);
    let outline = [
        corner(100.0, 0.0),
        corner(200.0, 50.0),
        corner(100.0, 100.0),
    ];
    let MaskArt::Pen { points } = pen_art(&pen, &frame, &outline).unwrap() else {
        panic!()
    };
    assert_eq!(points[0].at, [0.0, 1.0]);
    assert_eq!(points[1].at, [1.0, 0.0]);
    assert_eq!(pen_art(&pen, &frame, &outline[..2]), None);
}

#[test]
fn a_text_box_keeps_the_letters_shape() {
    // Words four times as wide as tall, half a 1920 by 1080 clip across.
    let (width, height) = text_box(4.0, (1920.0, 1080.0), 0.5);
    assert_eq!(width, 0.5);
    // 960 pixels across, 240 tall: 240 of 1080.
    assert!((height - 240.0 / 1080.0).abs() < 1e-5, "{height}");
}

#[test]
fn a_gesture_reads_the_mask_at_its_place() {
    let mut draft = draft_with(Mask::new(MaskShape::Circle));
    let mut session = Session::open_project(draft.clone());
    apply(
        &mut session,
        vec![Request::AddMask {
            segment_id: "a".into(),
            material_id: "m2".into(),
            mask: Mask {
                x: -0.5,
                ..Mask::new(MaskShape::Star)
            },
            art: None,
            color: false,
        }],
    );
    draft = session.draft().clone();
    let gesture = MaskGesture::begin(
        &draft,
        &"a".into(),
        (1, false),
        frame(),
        Micros(0),
        MaskHandle::Move,
        (50.0, 50.0),
    )
    .unwrap();
    assert_eq!(gesture.start().shape, MaskShape::Star);
    let requests = gesture.requests(&gesture.step(60.0, 50.0), &"copy".into());
    apply(&mut session, requests);
    let masks = segment_masks(session.draft(), &session.draft().tracks[0].segments[0]);
    assert!(close(f64::from(masks[1].mask.x), -0.4));
}

#[test]
fn a_keyed_mask_keys_its_numbers_and_stores_what_keys_leave_out() {
    let draft = draft_with(Mask::new(MaskShape::Circle));
    let mut session = Session::open_project(draft);
    apply(
        &mut session,
        vec![Request::KeyValues {
            segment_id: "a".into(),
            offset: Micros(0),
            values: vec![(MASK_KEYS[0].to_owned(), 0.0)],
        }],
    );
    let draft = session.draft().clone();
    let edit = |mask: &Mask| {
        mask_edit_requests(
            &draft,
            &"a".into(),
            (0, false),
            Micros(0),
            mask,
            &"copy".into(),
        )
        .unwrap()
    };
    let moved = Mask {
        x: 0.25,
        ..Mask::new(MaskShape::Circle)
    };
    assert!(matches!(&edit(&moved)[..], [Request::KeyValues { .. }]));
    let flipped = Mask {
        invert: true,
        mode: cutlass_effects::MaskMode::Subtract,
        ..moved
    };
    let requests = edit(&flipped);
    assert!(matches!(
        &requests[..],
        [Request::EditMask { .. }, Request::KeyValues { .. }]
    ));
    apply(&mut session, requests);
    let masks = segment_masks(session.draft(), &session.draft().tracks[0].segments[0]);
    assert!(masks[0].mask.invert);
    assert_eq!(masks[0].mask.mode, cutlass_effects::MaskMode::Subtract);
    assert_eq!(
        mask_edit_requests(
            &draft,
            &"a".into(),
            (4, false),
            Micros(0),
            &moved,
            &"copy".into()
        ),
        None
    );
}
