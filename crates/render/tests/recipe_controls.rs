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
            [if (i % SIZE.0 / 8).is_multiple_of(2) {
                255
            } else {
                0
            }; 3]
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

/// A road-like picture: fine upright and level stripes over the whole
/// frame, so any smear shows.
fn grid() -> Vec<u8> {
    (0..SIZE.0 * SIZE.1)
        .flat_map(|i| {
            let on = (i % SIZE.0 / 3 + i / SIZE.0 / 3).is_multiple_of(2);
            [if on { 230 } else { 30 }; 3].into_iter().chain([255])
        })
        .collect()
}

#[test]
fn edge_rush_keeps_the_middle_sharp_and_pulls_colours_apart_at_the_edge() {
    let Some(renderer) = renderer() else { return };
    let grid = grid();
    let rush = draw(&renderer, &grid, "edge-rush", 0, &[]);
    let moved = |bytes: &[u8], x: u32, y: u32| {
        (0..3)
            .map(|c| at(bytes, x, y)[c].abs_diff(at(&grid, x, y)[c]))
            .max()
    };
    // Within the clear circle nothing moves; at the corners all does.
    for (x, y) in [(80, 60), (90, 60), (80, 48), (70, 66)] {
        assert!(moved(&rush, x, y) <= Some(1), "{x} {y}");
    }
    assert!(moved(&rush, 4, 5) > Some(30));
    // With the fringe off every pixel is still grey; with it on, not.
    let coloured = |bytes: &[u8]| {
        bytes
            .chunks(4)
            .filter(|pixel| pixel[0].abs_diff(pixel[2]) > 12)
            .count()
    };
    let plain = draw(&renderer, &grid, "edge-rush", 0, &[("fringe", 0.0)]);
    assert!(coloured(&rush) > 500 && coloured(&plain) == 0);
    // Zoom Blur smears up to the middle until its own clear centre is set.
    let zoom = draw(&renderer, &grid, "zoom-blur", 0, &[]);
    let clear = draw(&renderer, &grid, "zoom-blur", 0, &[("clear", 0.3)]);
    assert!(moved(&zoom, 100, 60) > Some(20) && moved(&clear, 100, 60) <= Some(1));
}

#[test]
fn focus_drop_opens_smeared_and_settles_on_the_picture() {
    let Some(renderer) = renderer() else { return };
    let grid = grid();
    let apart = |time: i64| -> u32 {
        draw(&renderer, &grid, "focus-drop", time, &[])
            .iter()
            .zip(&grid)
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .sum()
    };
    assert!(apart(0) > 1_000_000, "{}", apart(0));
    assert!(apart(300_000) < 40_000 && apart(2_000_000) < 40_000);
}

/// At 30 frames a second each of its three looks is one frame long.
#[test]
fn negative_stutter_shows_three_looks_a_frame_each_then_the_picture() {
    let Some(renderer) = renderer() else { return };
    let red = solid([220, 40, 20, 255]);
    let of = |frame: i64| {
        let shot = draw(
            &renderer,
            &red,
            "negative-stutter",
            frame * 1_000_000 / 30,
            &[],
        );
        at(&shot, 80, 60)
    };
    let grey = |pixel: [u8; 4]| pixel[0].abs_diff(pixel[2]) < 4;
    let (first, second, third) = (of(0), of(1), of(2));
    assert!(first[2] > first[0] + 100, "a colour negative: {first:?}");
    assert!(grey(second) && second[0] > 140, "a grey one: {second:?}");
    assert!(grey(third) && third[0] < 140, "then grey: {third:?}");
    for frame in 3..30 {
        assert!(at(&red, 0, 0)[0].abs_diff(of(frame)[0]) <= 1, "{frame}");
    }
    assert_eq!(of(30), first, "again each second");
}

#[test]
fn color_flash_tints_with_one_colour_at_a_time() {
    let Some(renderer) = renderer() else { return };
    let grey = solid([128, 128, 128, 255]);
    let colours = [
        ("colour1", 16_711_680.0),
        ("colour2", 65_280.0),
        ("colour3", 255.0),
        ("colour4", 0.0),
    ];
    for frame in 0..24 {
        // The middle of each twelfth of a second.
        let time = i64::from(frame) * 1_000_000 / 12 + 41_000;
        let pixel = at(
            &draw(&renderer, &grey, "color-flash", time, &colours),
            80,
            60,
        );
        for (c, value) in pixel[..3].iter().enumerate() {
            let lit = c as i32 == frame % 4;
            assert_eq!(*value > 128, lit, "{frame}: {pixel:?}");
        }
        let off = [&colours[..], &[("strength", 0.0)]].concat();
        assert_eq!(draw(&renderer, &grey, "color-flash", time, &off), grey);
    }
}

/// Keep Brights takes the light off what is bright already and leaves what
/// it does to the dark.
#[test]
fn a_leak_can_hold_back_where_the_picture_is_bright() {
    let Some(renderer) = renderer() else { return };
    // Near white over the top half, near black below.
    let sky: Vec<u8> = (0..SIZE.0 * SIZE.1)
        .flat_map(|i| {
            let tone = if i / SIZE.0 < SIZE.1 / 2 { 210 } else { 20 };
            [tone, tone, tone, 255]
        })
        .collect();
    for id in [
        "light-leak",
        "rose-leak",
        "amber-leak",
        "blue-leak",
        "dual-leak",
        "film-leak",
        "leak-wash",
        "film-burn",
    ] {
        let added = |spare: f32| {
            let lit = draw(&renderer, &sky, id, 400_000, &[("spare", spare)]);
            let half = lit.len() / 2;
            let sum = |range: std::ops::Range<usize>| -> u32 {
                lit[range.clone()]
                    .iter()
                    .zip(&sky[range])
                    .map(|(a, b)| u32::from(a.saturating_sub(*b)))
                    .sum()
            };
            (sum(0..half), sum(half..lit.len()))
        };
        let (bright, dark) = added(0.0);
        let (spared, still) = added(1.0);
        assert!(bright > 0 && dark > 0, "{id} lights both halves");
        assert!(spared * 2 < bright, "{id}: {spared} of {bright}");
        assert!(still * 10 > dark * 8, "{id}: {still} of {dark}");
    }
}
