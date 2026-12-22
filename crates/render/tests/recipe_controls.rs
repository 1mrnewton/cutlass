//! What the controls of the bundled effects do to a picture, drawn on the
//! GPU: each at rest leaves the effect as it was, and turned does the one
//! thing it is named for.

#![cfg(test)]

use std::collections::BTreeMap;

use cutlass_effects::{Recipe, bundled_recipe};
use cutlass_model::Micros;
use cutlass_render::{Layer, Placement, Renderer, Rgba};

const SIZE: (u32, u32) = (160, 120);

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

fn recipe(id: &str) -> &'static Recipe {
    bundled_recipe(&format!("recipe/{id}")).expect("bundled")
}

fn set(values: &[(&str, f32)]) -> BTreeMap<String, f32> {
    values
        .iter()
        .map(|(id, value)| ((*id).to_owned(), *value))
        .collect()
}

fn solid(color: [u8; 4]) -> Vec<u8> {
    color.repeat((SIZE.0 * SIZE.1) as usize)
}

/// `picture`, `SIZE` large, under the effect `id` at `at` microseconds.
fn draw(
    renderer: &Renderer,
    picture: &[u8],
    id: &str,
    at: i64,
    controls: &[(&str, f32)],
) -> Vec<u8> {
    let steps = recipe(id).steps_with(Micros(at), &set(controls));
    let (width, height) = SIZE;
    let canvas = renderer.canvas(width, height).expect("canvas");
    let picture = Rgba {
        width,
        height,
        bytes: picture,
    };
    renderer
        .draw(
            &canvas,
            &[
                Layer::Rgba(picture, Placement::canvas(width, height)),
                Layer::Effect(&steps, None),
            ],
        )
        .expect("draw");
    renderer.read(&canvas).expect("read")
}

fn at(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * SIZE.0 + x) * 4) as usize;
    [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
}

/// How many pixels are brighter than black.
fn marks(bytes: &[u8]) -> usize {
    bytes
        .chunks(4)
        .filter(|pixel| pixel[..3].iter().any(|byte| *byte > 16))
        .count()
}

#[test]
fn scratched_film_draws_only_the_kinds_of_mark_left_on() {
    let Some(renderer) = renderer() else { return };
    let black = solid([0, 0, 0, 255]);
    let total = |controls: &[(&str, f32)]| -> usize {
        (0..12)
            .map(|frame| {
                marks(&draw(
                    &renderer,
                    &black,
                    "scratched-film",
                    frame * 90_000,
                    controls,
                ))
            })
            .sum()
    };
    let kinds = ["specks", "hairs", "scratches", "lines"];
    let none: Vec<(&str, f32)> = kinds.iter().map(|kind| (*kind, 0.0)).collect();
    assert_eq!(total(&none), 0, "every kind off is a clean film");
    let all = total(&[]);
    for kind in kinds {
        let only: Vec<(&str, f32)> = kinds
            .iter()
            .map(|other| (*other, if *other == kind { 1.0 } else { 0.0 }))
            .collect();
        let alone = total(&only);
        assert!(alone > 0 && alone < all, "{kind}: {alone} of {all}");
    }
    // Dust held for six frames is the same picture on the next one; the
    // lines down the reel shiver all the same.
    let next = |hold: f32| {
        let of = |time: i64| {
            draw(
                &renderer,
                &black,
                "scratched-film",
                time,
                &[("hold", hold), ("lines", 0.0)],
            )
        };
        of(5_000) == of(45_000)
    };
    assert!(next(6.0) && !next(1.0));
}

#[test]
fn motion_blur_smears_along_its_angle() {
    let Some(renderer) = renderer() else { return };
    // Upright stripes, eight pixels each.
    let stripes: Vec<u8> = (0..SIZE.0 * SIZE.1)
        .flat_map(|i| {
            [if i % SIZE.0 / 8 % 2 == 0 { 255 } else { 0 }; 3]
                .into_iter()
                .chain([255])
        })
        .collect();
    let across = draw(&renderer, &stripes, "motion-blur", 0, &[]);
    assert_eq!(
        across,
        draw(&renderer, &stripes, "motion-blur", 0, &[("angle", 0.0)])
    );
    let along = draw(&renderer, &stripes, "motion-blur", 0, &[("angle", 90.0)]);
    let (x, y) = (SIZE.0 / 2 + 4, SIZE.1 / 2);
    assert_eq!(at(&along, x, y), at(&stripes, x, y), "along the stripes");
    let smeared = at(&across, x, y)[0];
    assert!((60..245).contains(&smeared), "across them: {smeared}");
}

/// The flash that greyed the whole frame is off, and the light keeps to
/// its corners; a project from before plays as it did.
#[test]
fn film_burn_leaves_black_black_away_from_its_light() {
    let Some(renderer) = renderer() else { return };
    let black = solid([0, 0, 0, 255]);
    for at_time in [150_000, 320_000, 500_000, 900_000] {
        let burnt = draw(&renderer, &black, "film-burn", at_time, &[]);
        for (x, y) in [(20, 100), (4, 116), (12, 80)] {
            let pixel = at(&burnt, x, y);
            assert!(
                pixel[..3].iter().all(|byte| *byte < 32),
                "at {at_time}, {x} {y}: {pixel:?}"
            );
        }
        let light = at(&burnt, SIZE.0 * 85 / 100, SIZE.1 * 70 / 100);
        assert!(light[0] > 50 && light[0] > light[2] * 2, "{light:?}");
    }
    let old = recipe("film-burn")
        .controls
        .iter()
        .filter_map(|control| Some((control.id.as_str(), control.unset?)))
        .collect::<Vec<_>>();
    assert_eq!(old, [("size", 1.0), ("flash", 1.0)]);
    let before = draw(&renderer, &black, "film-burn", 320_000, &old);
    assert!(at(&before, 4, 116)[2] > 100, "the old flash is kept");
}
