//! No bundled effect or transition flashes more than three times in a
//! second, which can trigger seizures in photosensitive viewers. Counted as
//! WCAG 2.3.1 does, on the pictures the GPU draws: a flash is two opposing
//! swings of a tenth or more in relative luminance, the darker side under
//! 0.8, over a quarter of the frame. The effects crate counts the effects
//! that change the whole frame's light by their values alone; here are the
//! ones whose light moves inside a shader, and every transition.

#![cfg(test)]

use std::collections::BTreeMap;

use cutlass_effects::{Block, Recipe, TransitionKind, bundled};
use cutlass_model::Micros;
use cutlass_render::{Layer, Pixels, Placement, Renderer, Rgba};

const SIZE: (u32, u32) = (64, 48);
/// The frame is judged in square spots this wide, so grain, which WCAG
/// leaves out, evens out within one.
const SPOT: u32 = 8;
const SPOTS: usize = (SIZE.0 / SPOT * (SIZE.1 / SPOT)) as usize;
const FPS: i64 = 60;
/// Three flashes, as swings.
const MOST: usize = 6;

const BLACK: [u8; 4] = [0, 0, 0, 255];
const GREY: [u8; 4] = [128, 128, 128, 255];
const LIGHT: [u8; 4] = [200, 200, 200, 255];
const WHITE: [u8; 4] = [255; 4];
const RED: [u8; 4] = [220, 30, 30, 255];
const YELLOW: [u8; 4] = [230, 200, 40, 255];

/// The blocks that draw or sweep their own light, whatever their values do.
const OWN_LIGHT: &[Block] = &[
    Block::Blocks,
    Block::Burn,
    Block::Emitter,
    Block::FilmEnd,
    Block::FilmGate,
    Block::Flare,
    Block::Flicker,
    Block::Glow,
    Block::Leak,
    Block::LightLeak,
    Block::LightPanels,
    Block::Rays,
    Block::ScanOut,
    Block::Spotlight,
    Block::StreakTear,
    Block::StripFocus,
    Block::Tape,
];

fn solid(colour: [u8; 4]) -> Vec<u8> {
    colour.repeat((SIZE.0 * SIZE.1) as usize)
}

fn rgba(bytes: &[u8]) -> Rgba<'_> {
    Rgba {
        width: SIZE.0,
        height: SIZE.1,
        bytes,
    }
}

/// The relative luminance of each spot of a drawn frame.
fn spots(bytes: &[u8], linear: &[f32; 256]) -> [f32; SPOTS] {
    let mut spots = [0.0; SPOTS];
    for (i, pixel) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i as u32 % SIZE.0, i as u32 / SIZE.0);
        let [r, g, b] = [pixel[0], pixel[1], pixel[2]].map(|c| linear[usize::from(c)]);
        spots[(y / SPOT * (SIZE.0 / SPOT) + x / SPOT) as usize] +=
            (0.2126 * r + 0.7152 * g + 0.0722 * b) / (SPOT * SPOT) as f32;
    }
    spots
}

fn linear() -> [f32; 256] {
    std::array::from_fn(|byte| {
        let c = byte as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
}

/// The frames at which `light` has swung a tenth or more the other way.
fn swings(light: impl Iterator<Item = f32>) -> Vec<usize> {
    let mut found = Vec::new();
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    let mut rising = None;
    for (at, now) in light.enumerate() {
        if rising != Some(true) {
            low = low.min(now);
        }
        if rising != Some(false) {
            high = high.max(now);
        }
        if rising != Some(true) && now - low >= 0.1 && low < 0.8 {
            (rising, high) = (Some(true), now);
            found.push(at);
        } else if rising != Some(false) && high - now >= 0.1 && now < 0.8 {
            (rising, low) = (Some(false), now);
            found.push(at);
        }
    }
    found
}

/// The most swings a quarter of the frame makes in any `window` frames.
fn most(frames: &[[f32; SPOTS]], window: usize) -> usize {
    // The count a quarter of the spots reach.
    let quarter = |mut counts: Vec<usize>| {
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts[SPOTS / 4 - 1]
    };
    let found: Vec<Vec<usize>> = (0..SPOTS)
        .map(|spot| swings(frames.iter().map(|frame| frame[spot])))
        .collect();
    // Most effects make too few in all of the frames to look any closer.
    let all = quarter(found.iter().map(Vec::len).collect());
    if all <= MOST {
        return all;
    }
    (0..frames.len())
        .map(|start| {
            let within = |at: &&usize| (start..start + window).contains(*at);
            quarter(
                found
                    .iter()
                    .map(|at| at.iter().filter(within).count())
                    .collect(),
            )
        })
        .max()
        .unwrap_or(0)
}

/// Which of the items a test looks at: every `of`th from the `at`th.
#[derive(Clone, Copy)]
struct Part {
    at: usize,
    of: usize,
}

/// A test for each part of what `$check` goes over. nextest runs each in a
/// process of its own, so they run side by side with one GPU device to a
/// process: with eight in one, Mesa's software GPU once crashed in CI.
macro_rules! in_parts {
    ($check:path: $($test:ident = $at:literal),+ $(,)?) => {
        const PARTS: usize = [$($at),+].len();
        $(
            #[test]
            fn $test() {
                $check(super::Part { at: $at, of: PARTS });
            }
        )+
    };
}

/// `check` over this part of `items`; what it says of each.
fn over<T>(items: &[T], part: Part, check: impl Fn(&Renderer, &T) -> Vec<String>) -> Vec<String> {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return Vec::new();
    };
    items
        .iter()
        .skip(part.at)
        .step_by(part.of)
        .flat_map(|item| check(&renderer, item))
        .collect()
}

mod no_effect_with_its_own_light_flashes_more_than_three_times_a_second {
    in_parts!(super::effects:
        part_1 = 0, part_2 = 1, part_3 = 2, part_4 = 3,
        part_5 = 4, part_6 = 5, part_7 = 6, part_8 = 7,
    );
}

fn effects(part: Part) {
    let recipes: Vec<&Recipe> = bundled()
        .iter()
        .filter(|recipe| {
            recipe
                .passes
                .iter()
                .any(|pass| OWN_LIGHT.contains(&pass.block))
        })
        .collect();
    assert!(recipes.len() > 40, "{}", recipes.len());
    let linear = linear();
    let failed = over(&recipes, part, |renderer, recipe| {
        let canvas = renderer.canvas(SIZE.0, SIZE.1).expect("canvas");
        let speed = recipe.controls.iter().find(|control| control.speed);
        let mut speeds = speed.map_or(vec![1.0], |c| vec![c.min, c.default, c.max]);
        speeds.dedup();
        let mut failed = Vec::new();
        for value in speeds {
            let controls: BTreeMap<String, f32> =
                speed.map(|c| (c.id.clone(), value)).into_iter().collect();
            for colour in [BLACK, LIGHT, RED] {
                let picture = solid(colour);
                let frames: Vec<_> = (0..FPS * 3 / 2)
                    .map(|frame| {
                        let steps = recipe.steps_with(Micros(frame * 1_000_000 / FPS), &controls);
                        let layers = [
                            Layer::Rgba(rgba(&picture), Placement::canvas(SIZE.0, SIZE.1)),
                            Layer::Effect(&steps, None),
                        ];
                        renderer.draw(&canvas, &layers).expect("draw");
                        spots(&renderer.read(&canvas).expect("read"), &linear)
                    })
                    .collect();
                let most = most(&frames, FPS as usize);
                if most > MOST {
                    failed.push(format!(
                        "{} at speed {value} over {colour:?}: {most} swings",
                        recipe.id
                    ));
                }
            }
        }
        failed
    });
    assert!(failed.is_empty(), "{failed:#?}");
}

mod no_transition_flashes_more_than_three_times {
    in_parts!(super::transitions:
        part_1 = 0, part_2 = 1, part_3 = 2, part_4 = 3,
        part_5 = 4, part_6 = 5, part_7 = 6, part_8 = 7,
    );
}

/// A whole transition may last less than a second, so all of it counts.
fn transitions(part: Part) {
    let linear = linear();
    let failed = over(&TransitionKind::every(), part, |renderer, kind| {
        let canvas = renderer.canvas(SIZE.0, SIZE.1).expect("canvas");
        let mut failed = Vec::new();
        for (from, to) in [(GREY, GREY), (BLACK, WHITE), (RED, RED), (YELLOW, YELLOW)] {
            let (outgoing, incoming) = (solid(from), solid(to));
            let frames: Vec<_> = (0..=48)
                .map(|frame| {
                    let layer = Layer::Transition {
                        kind: *kind,
                        t: frame as f32 / 48.0,
                        outgoing: Pixels::Bytes(rgba(&outgoing)),
                        incoming: Pixels::Bytes(rgba(&incoming)),
                    };
                    renderer.draw(&canvas, &[layer]).expect("draw");
                    spots(&renderer.read(&canvas).expect("read"), &linear)
                })
                .collect();
            let most = most(&frames, frames.len());
            if most > MOST {
                failed.push(format!(
                    "{} from {from:?} to {to:?}: {most} swings",
                    kind.key()
                ));
            }
        }
        failed
    });
    assert!(failed.is_empty(), "{failed:#?}");
}
