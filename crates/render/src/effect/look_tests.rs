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
    for block in [Block::EchoFrames] {
        let got = draw(&renderer, &scene, size, &[step(block, &[])]);
        assert!(worst(&got, &scene) <= 1, "{block:?}");
    }
    let flat = grey(size);
    let got = draw(&renderer, &flat, size, &[step(Block::EchoFrames, &[])]);
    assert!(worst(&got, &flat) <= 1);
}
