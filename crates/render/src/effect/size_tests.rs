//! Bundled effects and transitions drawn on a picture and on the same
//! picture with twice the pixels each way.
//!
//! A larger export draws a frame at the output's size only when none of
//! its steps is worked in pixels ([`Step::works_in_pixels`]), and at the
//! canvas's size with its pixels repeated when one is. These hold that
//! judgement to what the shaders draw.

use cutlass_effects::{Step, TransitionKind, bundled};

use super::tests::{draw, renderer};
use crate::{Layer, Pixels, Renderer, Rgba};

const SMALL: (u32, u32) = (640, 360);
const LARGE: (u32, u32) = (1280, 720);

/// What the two sizes of one picture may be apart, as the mean difference
/// of their values out of 255, when the work on it is sized in shares of
/// the frame: edges a pixel soft, and lines and dots near a pixel wide at
/// the small size. Measured 24 Dec 2026: no bundled effect or transition
/// judged free of pixel work is past 5.7 (scan lines, 4.8 in a
/// transition), and none judged to work in pixels is under 6.0 while its
/// grain or outline shows.
const ALIKE: f64 = 6.0;

/// A soft picture `size` pixels: slow waves of each colour, the same
/// picture at every size.
fn waves(size: (u32, u32), turned: bool) -> Vec<u8> {
    (0..size.0 * size.1)
        .flat_map(|at| {
            let mut x = (f64::from(at % size.0) + 0.5) / f64::from(size.0);
            let mut y = (f64::from(at / size.0) + 0.5) / f64::from(size.1);
            if turned {
                (x, y) = (y * 1.7, x * 0.6);
            }
            let wave = |along: f64| {
                let light = 128.0 + 100.0 * along.sin();
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let byte = light as u8;
                byte
            };
            [wave(x * 64.0), wave(y * 45.0), wave((x + y) * 40.0), 255]
        })
        .collect()
}

/// The pictures every draw here is of: the scene small and large, and a
/// second scene for a transition to come to.
struct Scenes {
    small: Vec<u8>,
    large: Vec<u8>,
    next_small: Vec<u8>,
    next_large: Vec<u8>,
}

impl Scenes {
    fn new() -> Self {
        Self {
            small: waves(SMALL, false),
            large: waves(LARGE, false),
            next_small: waves(SMALL, true),
            next_large: waves(LARGE, true),
        }
    }
}

/// The mean difference between a [`SMALL`] picture and a [`LARGE`] one
/// averaged down to it, two by two.
fn apart(small: &[u8], large: &[u8]) -> f64 {
    let wide = LARGE.0 as usize * 4;
    assert_eq!(small.len() * 4, large.len());
    let mut sum = 0_u64;
    const ROW: usize = SMALL.0 as usize * 4;
    for (y, row) in small.as_chunks::<ROW>().0.iter().enumerate() {
        let (upper, lower) = large[y * 2 * wide..(y * 2 + 2) * wide].split_at(wide);
        for (x, value) in row.iter().enumerate() {
            let at = x / 4 * 8 + x % 4;
            let four = u32::from(upper[at])
                + u32::from(upper[at + 4])
                + u32::from(lower[at])
                + u32::from(lower[at + 4]);
            sum += u64::from(u32::from(*value).abs_diff((four + 2) / 4));
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = sum as f64 / small.len() as f64;
    mean
}

/// How far `steps` over the small scene are from the same steps over the
/// large one.
fn steps_apart(renderer: &Renderer, scenes: &Scenes, steps: &[Step]) -> f64 {
    let small = draw(renderer, &scenes.small, SMALL, steps);
    let large = draw(renderer, &scenes.large, LARGE, steps);
    apart(&small, &large)
}

/// How far `kind` at `t` between the small scenes is from the same
/// between the large ones.
fn transition_apart(renderer: &Renderer, scenes: &Scenes, kind: TransitionKind, t: f32) -> f64 {
    let drawn = |size: (u32, u32), first: &[u8], second: &[u8]| {
        let side = |bytes| Rgba {
            width: size.0,
            height: size.1,
            bytes,
        };
        let canvas = renderer.canvas(size.0, size.1).expect("canvas");
        renderer
            .draw(
                &canvas,
                &[Layer::Transition {
                    kind,
                    t,
                    outgoing: Pixels::from(side(first)),
                    incoming: Pixels::from(side(second)),
                }],
            )
            .expect("draw");
        renderer.read(&canvas).expect("read")
    };
    apart(
        &drawn(SMALL, &scenes.small, &scenes.next_small),
        &drawn(LARGE, &scenes.large, &scenes.next_large),
    )
}

#[test]
fn bundled_effects_free_of_pixel_work_look_alike_at_twice_the_size() {
    let Some(renderer) = renderer() else { return };
    let scenes = Scenes::new();
    let (mut free, mut unlike) = (0, Vec::new());
    for recipe in bundled() {
        let steps = recipe.steps_at(recipe.poster_time());
        // A body effect draws nothing without a subject, and a frame
        // under one is never drawn larger.
        if steps.iter().any(Step::reads_subject) {
            continue;
        }
        let pixels = steps.iter().any(Step::works_in_pixels);
        let apart = steps_apart(&renderer, &scenes, &steps);
        if !pixels {
            free += 1;
            if apart > ALIKE {
                unlike.push(format!("{} {apart:.2}", recipe.id));
            }
        }
        // The measure tells the two apart: a grain a pixel, outlines a
        // pixel around and a reveal grain by grain are far from alike.
        if ["static", "sketch", "dissolve"].contains(&recipe.id.as_str()) {
            assert!(pixels, "{} counts pixels", recipe.id);
            assert!(
                apart > ALIKE * 4.0,
                "{} is only {apart:.2} apart",
                recipe.id
            );
        }
    }
    assert!(unlike.is_empty(), "judged free of pixel work: {unlike:?}");
    // Most of the shelf is free: an export larger than the canvas shows
    // more detail under them.
    assert!(free * 10 > bundled().len() * 8, "{free} are free");
}

#[test]
fn transitions_free_of_pixel_work_look_alike_at_twice_the_size() {
    let Some(renderer) = renderer() else { return };
    let scenes = Scenes::new();
    let (mut free, mut unlike) = (0, Vec::new());
    let every = TransitionKind::every();
    for kind in &every {
        let mut pixels = false;
        for t in [0.25, 0.5, 0.75] {
            let at_work = kind
                .recipe()
                .is_some_and(|recipe| recipe.at(t).works_in_pixels());
            pixels |= at_work;
            let apart = transition_apart(&renderer, &scenes, *kind, t);
            if !at_work && apart > ALIKE {
                unlike.push(format!("{} at {t} {apart:.2}", kind.key()));
            }
            if kind.key() == "grain-dissolve" {
                assert!(at_work, "a swap grain by grain counts pixels");
                assert!(apart > ALIKE * 3.0, "it is only {apart:.2} apart");
            }
        }
        free += usize::from(!pixels);
    }
    assert!(unlike.is_empty(), "judged free of pixel work: {unlike:?}");
    assert!(free * 10 > every.len() * 9, "{free} are free");
}

/// A transition's first and last moments are its clips as they are, so a
/// larger export does not lose their detail there: no bundled transition
/// counts pixels before its swap starts or once it is over.
#[test]
fn no_transition_counts_pixels_at_its_ends() {
    for kind in TransitionKind::every() {
        let Some(recipe) = kind.recipe() else {
            continue;
        };
        for t in [0.0, 1.0] {
            assert!(!recipe.at(t).works_in_pixels(), "{} at {t}", kind.key());
        }
    }
}
