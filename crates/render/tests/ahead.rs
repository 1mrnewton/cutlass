//! Draws that must not wait for a shader.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use cutlass_effects::TransitionKind;
use cutlass_render::{Canvas, Pixels, Renderer, Rgba, draw_transition_card};

const SIZE: (u32, u32) = (48, 32);

fn plain(colour: [u8; 4]) -> Vec<u8> {
    colour.repeat((SIZE.0 * SIZE.1) as usize)
}

/// The built-in transitions and every recipe.
fn kinds() -> Vec<TransitionKind> {
    let recipes = u16::try_from(cutlass_effects::bundled_transitions().len()).unwrap();
    TransitionKind::ALL
        .into_iter()
        .chain((0..recipes).map(TransitionKind::Recipe))
        .collect()
}

fn draw(renderer: &Renderer, canvas: &Canvas, kind: TransitionKind) -> Vec<u8> {
    let (red, blue) = (plain([200, 30, 30, 255]), plain([30, 30, 200, 255]));
    let side = |bytes| {
        Pixels::Bytes(Rgba {
            width: SIZE.0,
            height: SIZE.1,
            bytes,
        })
    };
    renderer
        .batch(|batch| draw_transition_card(batch, canvas, kind, side(&red), side(&blue), 0.4))
        .unwrap();
    renderer.read(canvas).unwrap()
}

/// Every transition is left plain at first and asked for, and once built is
/// drawn as a renderer that waits draws it.
#[test]
fn a_transition_not_built_yet_is_asked_for_and_then_drawn_the_same() {
    let Some(waits) = Renderer::for_test().unwrap() else {
        return;
    };
    let now = Arc::new(Renderer::for_test().unwrap().unwrap());
    now.build_ahead();
    let (canvas, other) = (
        waits.canvas(SIZE.0, SIZE.1).unwrap(),
        now.canvas(SIZE.0, SIZE.1).unwrap(),
    );
    // As the window does: it draws nothing until a plain picture can be.
    let until = Instant::now() + Duration::from_secs(60);
    while !now.can_draw_now() {
        assert!(Instant::now() < until, "a plain picture is never built");
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut left_out = 0;
    let (mut longest, mut waited) = (Duration::ZERO, Duration::ZERO);
    for kind in kinds() {
        let until = Instant::now() + Duration::from_secs(60);
        let drawn = loop {
            let started = Instant::now();
            let (drawn, missing) = now.draw_now(|| draw(&now, &other, kind));
            longest = longest.max(started.elapsed());
            if !missing {
                break drawn;
            }
            left_out += 1;
            assert!(Instant::now() < until, "{kind:?} is never built");
            std::thread::sleep(Duration::from_millis(2));
        };
        let started = Instant::now();
        assert_eq!(drawn, draw(&waits, &canvas, kind), "{kind:?}");
        waited = waited.max(started.elapsed());
    }
    eprintln!("longest draw: {longest:?} without waiting, {waited:?} waiting");
    assert!(left_out > 0, "nothing was left out, so nothing was tested");
}

/// A draw through the same renderer that may wait, such as an export's,
/// leaves nothing out.
#[test]
fn a_draw_that_may_wait_leaves_nothing_out() {
    let Some(waits) = Renderer::for_test().unwrap() else {
        return;
    };
    let ahead = Arc::new(Renderer::for_test().unwrap().unwrap());
    ahead.build_ahead();
    let (canvas, other) = (
        waits.canvas(SIZE.0, SIZE.1).unwrap(),
        ahead.canvas(SIZE.0, SIZE.1).unwrap(),
    );
    for kind in kinds().into_iter().rev().take(8) {
        assert_eq!(
            draw(&ahead, &other, kind),
            draw(&waits, &canvas, kind),
            "{kind:?}"
        );
    }
}
