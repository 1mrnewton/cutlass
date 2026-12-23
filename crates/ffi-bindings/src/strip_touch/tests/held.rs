use super::super::held::HeldPlace;
use super::*;
use crate::Editor;
use crate::tests::{Temp, pattern};

/// A title held and dragged as a phone does it, up to the lift: 90 points
/// right at 60 a second.
fn hold(editor: &Editor, strip: &StripTouch, clip: &str, grab: StripGrab) -> (HeldStart, HeldLook) {
    let begun = strip.begin(clip.to_owned(), grab, 0).unwrap();
    let edge = match grab {
        StripGrab::Move | StripGrab::Reorder => None,
        StripGrab::TrimStart => Some(true),
        StripGrab::TrimEnd => Some(false),
    };
    let snap = editor
        .drag_snap(clip.to_owned(), edge, begun.snap_us)
        .unwrap();
    assert!(
        strip
            .give_snap(begun.look.drag + 1, Arc::clone(&snap), 0)
            .is_none()
    );
    assert!(strip.give_snap(begun.look.drag, snap, 0).is_some());
    let look = strip.drag(90.0, 0.0, 200.0, 0).unwrap();
    assert_eq!(strip.look(0), Some(look.clone()));
    (begun, look)
}

fn of(editor: &Editor, id: &str) -> Clip {
    let lanes = editor.lanes().unwrap();
    let mut clips = lanes.into_iter().flat_map(|lane| lane.clips);
    clips.find(|clip| clip.id == id).unwrap()
}

#[test]
fn a_drop_is_sent_through_the_editor_and_read_back() {
    let temp = Temp::new();
    let editor = temp.open();
    let title = editor.add_text("Hi".to_owned(), String::new(), 0).unwrap();
    let rest = of(&editor, &title);
    let strip = StripTouch::new();
    strip.set_view(390.0, 300.0, 60.0 / 1_000_000.0);
    strip.set_lanes(editor.lanes().unwrap(), None);

    let (begun, look) = hold(&editor, &strip, &title, StripGrab::Move);
    assert_eq!(begun.snap_us, 166_666);
    let HeldPlace::Move { x, y, opens_y } = look.place else {
        panic!("{look:?}")
    };
    assert!((x - 90.0).abs() < 1e-3 && y == 0.0 && opens_y.is_none());
    let Dropped::Move {
        clip_id,
        spot,
        start_us,
        snap_us,
    } = strip.drop_held(90.0, 0.0, 0)
    else {
        panic!()
    };
    assert_eq!((&clip_id, start_us, snap_us), (&title, 1_500_000, 166_666));
    let landed = editor
        .move_clip(clip_id, spot.row, spot.between, start_us, snap_us, 0)
        .unwrap();
    assert_eq!(landed, 1_500_000);
    strip.set_lanes(editor.lanes().unwrap(), None);
    assert!(strip.landed(look.drag) && !strip.landed(look.drag));
    assert_eq!(of(&editor, &title).start_us, 1_500_000);

    let (_, look) = hold(&editor, &strip, &title, StripGrab::TrimEnd);
    let HeldPlace::Trim {
        cut,
        width,
        shown_us,
        push,
        lead,
        edge_us,
    } = look.place
    else {
        panic!("{look:?}")
    };
    let length = rest.duration_us + 1_500_000;
    assert_eq!((cut, push, lead), (0.0, 0.0, 0.0));
    assert_eq!((shown_us, edge_us), (length, 1_500_000 + length));
    assert!((width - length as f64 * 60.0 / 1e6).abs() < 1e-6);
    let Dropped::Trim {
        clip_id,
        start_edge,
        time_us,
        snap_us,
    } = strip.drop_held(90.0, 0.0, 0)
    else {
        panic!()
    };
    assert!(!start_edge);
    let edge = editor
        .trim(clip_id, start_edge, time_us, snap_us, 0)
        .unwrap();
    assert_eq!(edge, edge_us);
    assert_eq!(of(&editor, &title).duration_us, length);
}

#[test]
fn time_slides_until_the_drag_is_cancelled() {
    let temp = Temp::new();
    let editor = temp.open();
    let title = editor.add_text("Hi".to_owned(), String::new(), 0).unwrap();
    let strip = StripTouch::new();
    strip.set_view(390.0, 300.0, 60.0 / 1_000_000.0);
    strip.set_lanes(editor.lanes().unwrap(), None);
    hold(&editor, &strip, &title, StripGrab::TrimStart);
    assert!(strip.drag(90.0, 0.0, 390.0, 0).unwrap().ticking);
    let slid = StripTick {
        seek_us: Some(1_200_000),
        going: true,
    };
    assert_eq!(strip.tick(0.1, 0), slid);
    strip.cancel();
    let still = StripTick {
        seek_us: None,
        going: false,
    };
    assert_eq!(strip.tick(0.1, 0), still);
    assert_eq!(strip.look(0), None);
    assert_eq!(strip.drop_held(90.0, 0.0, 0), Dropped::Nothing);
    assert!(strip.begin("gone".to_owned(), StripGrab::Move, 0).is_none());
}

#[test]
fn a_reorder_goes_through_the_editor_and_back_in_one_undo() {
    let temp = Temp::new();
    let editor = temp.open();
    let ids = [(); 3].map(|()| editor.append(editor.import(pattern()).unwrap()).unwrap());
    let order = || -> Vec<String> {
        let lanes = editor.lanes().unwrap();
        let main = lanes.into_iter().find(|lane| lane.main).unwrap();
        main.clips.into_iter().map(|clip| clip.id).collect()
    };
    assert_eq!(order(), ids);
    let strip = StripTouch::new();
    strip.set_view(390.0, 300.0, 60.0 / 1_000_000.0);
    strip.set_lanes(editor.lanes().unwrap(), None);
    let begun = strip.begin(ids[0].clone(), StripGrab::Reorder, 0).unwrap();
    let look = strip.drag(116.0, 0.0, 389.0, 0).unwrap();
    assert_eq!((look.line_us, look.ticking), (None, false));
    let HeldPlace::Reorder {
        middle,
        first,
        place,
        square,
        step,
    } = look.place
    else {
        panic!("{look:?}")
    };
    // Three squares are 168 wide: they end at the add button's margin.
    assert_eq!((first, middle), (154.0, 296.0));
    assert_eq!((place, square, step), (2, 52.0, 58.0));
    let still = StripTick {
        seek_us: None,
        going: false,
    };
    assert_eq!(strip.tick(0.1, 0), still);
    let Dropped::Reorder { clip_id, place } = strip.drop_held(116.0, 0.0, 0) else {
        panic!()
    };
    assert_eq!((&clip_id, place), (&ids[0], 2));
    editor.reorder(clip_id, place).unwrap();
    strip.set_lanes(editor.lanes().unwrap(), None);
    assert!(strip.landed(begun.look.drag));
    assert_eq!(order(), [&ids[1], &ids[2], &ids[0]].map(Clone::clone));
    editor.undo().unwrap();
    assert_eq!(order(), ids);

    // Not for a clip off main.
    let title = editor.add_text("Hi".to_owned(), String::new(), 0).unwrap();
    strip.set_lanes(editor.lanes().unwrap(), None);
    assert!(strip.begin(title, StripGrab::Reorder, 0).is_none());
}
