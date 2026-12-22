//! The looks: the picture inside itself, a slanting split, a picture that
//! goes in threads, and a film gate.

use cutlass_effects::Block;

use super::tests::{draw, grey, renderer, step};

/// A picture that is a different colour at every place, opaque.
fn ramp(size: (u32, u32)) -> Vec<u8> {
    (0..size.0 * size.1)
        .flat_map(|index| {
            let (x, y) = (index % size.0, index / size.0);
            [(x * 255 / size.0) as u8, (y * 255 / size.1) as u8, 90, 255]
        })
        .collect()
}

fn pixel(bytes: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * width + x) * 4) as usize;
    [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
}

fn worst(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

#[test]
fn echo_frames_sit_inside_the_picture_and_loop_without_a_seam() {
    let Some(renderer) = renderer() else { return };
    let size = (120, 80);
    let scene = ramp(size);
    let echo = |time: f32| {
        let values = [(0, 1.0), (1, time), (2, 3.0), (3, 0.5)];
        draw(&renderer, &scene, size, &[step(Block::EchoFrames, &values)])
    };
    let start = echo(0.0);
    // The frame's edge is the picture; a quarter in, the first copy's own
    // corner starts, dark where the picture round it is not.
    assert_eq!(pixel(&start, 120, 2, 2), pixel(&scene, 120, 2, 2));
    let corner = pixel(&start, 120, 32, 22);
    assert!(corner[0] < 20 && corner[1] < 20, "{corner:?}");
    let round = pixel(&start, 120, 28, 22);
    assert!(round[0] > 50, "{round:?}");
    // Growing: halfway on, that corner has moved out.
    let later = echo(0.5);
    assert!(pixel(&later, 120, 28, 22)[0] < 40);
    // The end of one turn is the start of the next.
    assert!(worst(&start, &echo(0.9999)) <= 3);
    assert_eq!(start, echo(7.0));
}

#[test]
fn echo_frames_of_a_clear_picture_stay_clear() {
    let Some(renderer) = renderer() else { return };
    let size = (40, 30);
    let clear = vec![0_u8; 40 * 30 * 4];
    let got = draw(
        &renderer,
        &clear,
        size,
        &[step(Block::EchoFrames, &[(0, 1.0), (1, 0.4)])],
    );
    assert!(got.iter().all(|byte| *byte == 0));
}

#[test]
fn a_look_at_no_amount_leaves_the_picture() {
    let Some(renderer) = renderer() else { return };
    let size = (48, 32);
    let scene = ramp(size);
    for block in [Block::EchoFrames, Block::SlantSplit, Block::Filament] {
        let got = draw(&renderer, &scene, size, &[step(block, &[])]);
        assert!(worst(&got, &scene) <= 1, "{block:?}");
    }
}

#[test]
fn a_slant_split_keeps_its_band_and_dots_the_rest() {
    let Some(renderer) = renderer() else { return };
    let size = (160, 90);
    let flat = grey(size);
    let split = |set: &[(usize, f32)]| {
        let mut values = vec![(0, 1.0), (3, 0.4), (4, 0.08), (5, 0.04), (8, 16_711_680.0)];
        values.extend_from_slice(set);
        draw(&renderer, &flat, size, &[step(Block::SlantSplit, &values)])
    };
    // Upright: the band is 36 pixels wide in the middle, between two red
    // lines, and grey outside it is lit dots on black.
    let got = split(&[]);
    assert!(pixel(&got, 160, 80, 45)[0].abs_diff(128) <= 1);
    for x in [62, 97] {
        let line = pixel(&got, 160, x, 45);
        assert!(line[0] > 240 && line[1] < 10, "{x}: {line:?}");
    }
    let outside: Vec<u8> = (0..50 * 90)
        .map(|index| pixel(&got, 160, index % 50, index / 50)[1])
        .collect();
    assert!(outside.iter().any(|level| *level < 10), "no black");
    assert!(outside.iter().any(|level| *level > 240), "no dots");
    // The turn adds to the angle: the two make a quarter, a level band.
    let level = split(&[(1, 60.0), (2, 30.0)]);
    assert!(pixel(&level, 160, 8, 45)[0].abs_diff(128) <= 1);
    assert_ne!(pixel(&level, 160, 80, 4)[1], 128);
    // Nothing is drawn where the picture is clear.
    let clear = vec![0_u8; 160 * 90 * 4];
    let got = draw(
        &renderer,
        &clear,
        size,
        &[step(Block::SlantSplit, &[(0, 1.0)])],
    );
    assert!(got.iter().all(|byte| *byte == 0));
}

#[test]
fn a_filament_dissolve_goes_along_its_way_to_threads_then_nothing() {
    let Some(renderer) = renderer() else { return };
    let size = (160, 90);
    let flat = grey(size);
    let gone = |progress: f32, set: &[(usize, f32)]| {
        let mut values = vec![(0, progress)];
        values.extend_from_slice(set);
        draw(&renderer, &flat, size, &[step(Block::Filament, &values)])
    };
    let cover = |bytes: &[u8], columns: std::ops::Range<u32>| {
        let count = f64::from(columns.len() as u32 * 90);
        columns
            .flat_map(|x| (0..90).map(move |y| (x, y)))
            .map(|(x, y)| f64::from(pixel(bytes, 160, x, y)[3]))
            .sum::<f64>()
            / count
    };
    // Halfway, the side the front came from is mostly clear, with threads
    // in it, and the far side is still the picture.
    let half = gone(0.4, &[]);
    let (near, far) = (cover(&half, 0..30), cover(&half, 130..160));
    assert!((3.0..140.0).contains(&near), "{near}");
    assert!(far > 250.0, "{far}");
    // Turned about, it comes from the other side.
    let back = gone(0.4, &[(2, 180.0)]);
    assert!(cover(&back, 130..160) < 140.0 && cover(&back, 0..30) > 250.0);
    // At the end nothing is left, clear and not black; reversed, all is.
    assert!(gone(1.0, &[]).iter().all(|byte| *byte == 0));
    assert!(worst(&gone(1.0, &[(1, 1.0)]), &flat) <= 1);
    assert!(gone(0.0, &[(1, 1.0)]).iter().all(|byte| *byte == 0));
    // The same moment and seed draw the same threads; another seed not.
    assert_eq!(half, gone(0.4, &[]));
    assert_ne!(half, gone(0.4, &[(6, 2.0)]));
}

#[test]
fn a_drift_map_is_no_bigger_on_a_bigger_picture() {
    for (size, shrink) in [
        ((288, 192), 1),
        ((1080, 1920), 2),
        ((1920, 1080), 2),
        ((3840, 2160), 4),
    ] {
        let plan = super::plan(&step(Block::Filament, &[(0, 0.5)]), size);
        assert_eq!(plan.work, [shrink], "{size:?}");
        assert_eq!(plan.draws.len(), 2);
    }
}

#[test]
fn a_film_gate_frames_the_picture_in_black_film_and_opens() {
    let Some(renderer) = renderer() else { return };
    // Tall and wide frames have the same gate.
    for size in [(160, 90), (90, 160)] {
        let flat = grey(size);
        let gate = |set: &[(usize, f32)]| {
            let mut values = vec![(1, 0.0), (2, 0.0), (3, 0.0)];
            values.extend_from_slice(set);
            draw(&renderer, &flat, size, &[step(Block::FilmGate, &values)])
        };
        let picture = |bytes: &[u8]| {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[1] > 60)
                .count() as f64
                / f64::from(size.0 * size.1)
        };
        let (shut, wide) = (gate(&[(0, 0.0)]), gate(&[]));
        assert!((0.28..0.40).contains(&picture(&shut)), "{}", picture(&shut));
        assert!((0.80..0.93).contains(&picture(&wide)), "{}", picture(&wide));
        // The film is black, not clear.
        assert_eq!(pixel(&shut, size.0, 2, 2), [0, 0, 0, 255]);
        // The leak is at the left, and burns hold a twelfth of a second.
        let lit = gate(&[(0, 0.0), (2, 1.0)]);
        assert!(pixel(&lit, size.0, 1, size.1 / 2)[0] > 60);
        assert_eq!(pixel(&lit, size.0, size.0 - 2, size.1 / 2)[0], 0);
        let burnt = |time: f32| gate(&[(1, 0.6), (4, time)]);
        assert_ne!(burnt(1.0), wide);
        assert_eq!(burnt(1.0), burnt(1.03));
        assert_ne!(burnt(1.0), burnt(1.1));
    }
    // Nothing is drawn where there is no picture.
    let clear = vec![0; 160 * 90 * 4];
    let steps = [step(Block::FilmGate, &[(1, 1.0)])];
    assert!(
        draw(&renderer, &clear, (160, 90), &steps)
            .iter()
            .all(|byte| *byte == 0)
    );
}
