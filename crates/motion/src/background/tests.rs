use super::*;
use crate::tests::noise;

const W: u32 = 240;
const H: u32 = 180;

/// The background seen by a camera slid `shift`, with a block of other
/// texture (the object) at `object` that the camera does not explain; and
/// where the object is.
fn view(shift: (f64, f64), object: (usize, usize)) -> (Gray, Vec<bool>) {
    let (w, h) = (W as usize, H as usize);
    let mut data = Vec::with_capacity(w * h);
    let mut hidden = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let inside =
                (object.0..object.0 + 60).contains(&x) && (object.1..object.1 + 90).contains(&y);
            hidden.push(inside);
            data.push(if inside {
                noise(x as f64, y as f64, 9, 5.0)
            } else {
                noise(x as f64 + shift.0, y as f64 + shift.1, 1, 6.0)
            });
        }
    }
    (Gray::new(W, H, data).unwrap(), hidden)
}

fn backdrop(shift: (f64, f64), object: (usize, usize)) -> Backdrop {
    let (gray, hidden) = view(shift, object);
    Backdrop::new(&gray, hidden)
}

/// That `plane` takes the first view's background, where both views show
/// it, to the same place in a view slid `shift` further.
fn assert_slid(plane: &Plane, shift: (f64, f64)) {
    for p in [(100.0, 60.0), (200.0, 100.0), (130.0, 160.0)] {
        let q = plane.apply(p).unwrap();
        assert!(
            (q.0 - (p.0 - shift.0)).abs() < 0.3 && (q.1 - (p.1 - shift.1)).abs() < 0.3,
            "{p:?} went to {q:?}, not slid by {shift:?}"
        );
    }
}

#[test]
fn the_background_is_lined_up_past_an_object_that_moves_otherwise() {
    let from = backdrop((0.0, 0.0), (90, 40));
    let into = backdrop((6.5, -3.25), (100, 50));
    let plane = align(&from, &into, &Plane::SAME).unwrap();
    assert_slid(&plane, (6.5, -3.25));
}

#[test]
fn a_far_move_is_found_from_a_guess() {
    let from = backdrop((0.0, 0.0), (90, 40));
    let into = backdrop((70.0, 24.0), (20, 60));
    let guess = Plane([1.0, 0.0, -66.0, 0.0, 1.0, -20.0, 0.0, 0.0, 1.0]);
    let plane = align(&from, &into, &guess).unwrap();
    assert_slid(&plane, (70.0, 24.0));
}

#[test]
fn a_flat_frame_cannot_be_lined_up() {
    let flat = Gray::new(W, H, vec![128.0; (W * H) as usize]).unwrap();
    let from = Backdrop::new(&flat, Vec::new());
    let into = backdrop((0.0, 0.0), (90, 40));
    assert_eq!(align(&from, &into, &Plane::SAME), None);
    assert_eq!(align(&into, &from, &Plane::SAME), None);
}

#[test]
fn planes_compose_and_invert() {
    let a = Plane([1.1, 0.05, 3.0, -0.02, 0.95, -4.0, 0.0001, 0.0002, 1.0]);
    let b = Plane([0.9, 0.0, 10.0, 0.1, 1.0, 2.0, 0.0, 0.0, 1.0]);
    let p = (37.0, 81.0);
    let one = a.then(&b).apply(p).unwrap();
    let two = b.apply(a.apply(p).unwrap()).unwrap();
    assert!((one.0 - two.0).abs() < 1e-9 && (one.1 - two.1).abs() < 1e-9);
    let back = a.inverse().unwrap().apply(a.apply(p).unwrap()).unwrap();
    assert!((back.0 - p.0).abs() < 1e-9 && (back.1 - p.1).abs() < 1e-9);
    assert_eq!(Plane::SAME.then(&a), a);
}
