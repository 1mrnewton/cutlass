//! The blocks that switch, tear, burn or light a picture: spectral zoom,
//! light panels, strip focus, scan out, quarters, streak tear, film end.

use cutlass_effects::{Block, Step, bundled_recipe};
use cutlass_model::Micros;

use super::tests::{draw, mean, renderer, step};
use super::{GAUSS, Picture, plan};

const NEW: [Block; 7] = [
    Block::SpectralZoom,
    Block::LightPanels,
    Block::StripFocus,
    Block::ScanOut,
    Block::Quarters,
    Block::StreakTear,
    Block::FilmEnd,
];

/// Each new recipe's id and a moment it is well under way.
const RECIPES: [(&str, f64); 7] = [
    ("spectral-zoom", 0.3),
    ("light-panels", 0.2),
    ("strip-focus", 0.55),
    ("scan-out", 0.5),
    ("quarters", 0.3),
    ("streak-tear", 0.33),
    ("film-end", 0.27),
];

fn recipe_steps(id: &str, seconds: f64) -> Vec<Step> {
    bundled_recipe(&format!("recipe/{id}"))
        .expect("bundled")
        .steps_at(Micros((seconds * 1e6) as i64))
}

/// A coloured picture with shapes the size of the frame's share, the same
/// at every size.
fn scene(size: (u32, u32)) -> Vec<u8> {
    let (w, h) = size;
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let (u, v) = ((x * 8 / w) % 2, (y * 6 / h) % 2);
            if u == v {
                [200, 90, 40, 255]
            } else {
                [30, 60, 120, 255]
            }
        })
        .collect()
}

fn at(bytes: &[u8], size: (u32, u32), u: f64, v: f64) -> [u8; 4] {
    let x = ((u * f64::from(size.0)) as usize).min(size.0 as usize - 1);
    let y = ((v * f64::from(size.1)) as usize).min(size.1 as usize - 1);
    let from = (y * size.0 as usize + x) * 4;
    [
        bytes[from],
        bytes[from + 1],
        bytes[from + 2],
        bytes[from + 3],
    ]
}

/// The mean of each of 12 by 8 areas of a picture, all four channels.
fn coarse(bytes: &[u8], size: (u32, u32)) -> Vec<f64> {
    let mut sums = vec![0.0; 12 * 8 * 4];
    for y in 0..size.1 {
        for x in 0..size.0 {
            let cell = ((y * 8 / size.1) * 12 + x * 12 / size.0) as usize;
            let from = ((y * size.0 + x) * 4) as usize;
            for channel in 0..4 {
                sums[cell * 4 + channel] += f64::from(bytes[from + channel]);
            }
        }
    }
    let each = f64::from(size.0 * size.1) / 96.0;
    sums.into_iter().map(|sum| sum / each).collect()
}

#[test]
fn a_soft_copy_is_a_few_draws_however_wide_and_inside_the_gaussian() {
    for size in [(270, 480), (1080, 1920), (3840, 2160)] {
        for block in NEW {
            let mut most = step(block, &[]);
            for (slot, param) in most.values.iter_mut().zip(block.params()) {
                *slot = param.max;
            }
            // Under way, for the ones that rest at the end of their run.
            if let Some(progress) = block.params().iter().position(|p| p.name == "progress") {
                most.values[progress] = 0.5;
            }
            let plan = plan(&most, size);
            assert!(plan.draws.len() <= 10, "{block:?}: {}", plan.draws.len());
            let full_size = plan
                .draws
                .iter()
                .filter(|draw| draw.write == Picture::Current)
                .count();
            assert_eq!(full_size, 1, "{block:?} draws the whole size once");
            for draw in plan.draws.iter().filter(|draw| draw.kernel == GAUSS) {
                assert!(draw.values[0] * 3.0 <= 24.5, "{block:?}: a cut Gaussian");
            }
        }
    }
}

#[test]
fn each_look_is_the_same_at_every_size_and_every_time_it_is_drawn() {
    let Some(renderer) = renderer() else { return };
    for (small, large) in [((320, 180), (960, 540)), ((180, 320), (540, 960))] {
        for (id, seconds) in RECIPES {
            let steps = recipe_steps(id, seconds);
            let one = draw(&renderer, &scene(small), small, &steps);
            assert_eq!(one, draw(&renderer, &scene(small), small, &steps), "{id}");
            assert!(one != scene(small), "{id} did nothing");
            let two = draw(&renderer, &scene(large), large, &steps);
            let apart: Vec<f64> = coarse(&one, small)
                .iter()
                .zip(coarse(&two, large))
                .map(|(a, b)| (a - b).abs())
                .collect();
            let mean = apart.iter().sum::<f64>() / apart.len() as f64;
            assert!(mean < 5.0, "{id} differs by {mean} between sizes");
        }
    }
}

/// Bound to a clip that covers part of the canvas, a look stays on it.
#[test]
fn nothing_is_drawn_where_the_clip_is_not() {
    let Some(renderer) = renderer() else { return };
    let size = (160, 90);
    let mut half = scene(size);
    for (index, pixel) in half.chunks_mut(4).enumerate() {
        if index % 160 >= 80 {
            pixel.fill(0);
        }
    }
    for block in [
        Block::LightPanels,
        Block::ScanOut,
        Block::Quarters,
        Block::StreakTear,
        Block::FilmEnd,
    ] {
        for progress in [0.3, 0.62, 0.8] {
            let mut look = step(block, &[]);
            for (slot, param) in look.values.iter_mut().zip(block.params()) {
                match param.name {
                    "amount" => *slot = 1.0,
                    "progress" => *slot = progress,
                    "time" => *slot = progress * 2.0,
                    _ => {}
                }
            }
            let got = draw(&renderer, &half, size, &[look]);
            for (index, pixel) in got.chunks(4).enumerate() {
                // Past the smear's own reach of the clip's edge.
                let clear = index % 160 < 125 || pixel == [0, 0, 0, 0];
                assert!(clear, "{block:?} at {progress}: {pixel:?} off the clip");
            }
        }
    }
}

#[test]
fn a_spectral_zoom_parts_light_into_colours_and_never_blows_it_out() {
    let Some(renderer) = renderer() else { return };
    let size = (200, 120);
    let zoom = step(Block::SpectralZoom, &[(0, 0.5)]);
    // A flat colour has nothing to spread.
    let flat = [90, 140, 60, 255].repeat(200 * 120);
    for (a, b) in draw(&renderer, &flat, size, &[zoom]).iter().zip(&flat) {
        assert!(a.abs_diff(*b) <= 2, "a flat picture changed");
    }
    // A white bar on black, right of the middle: red on its near side, blue
    // on its far side, where the samples reach it last.
    let bar: Vec<u8> = (0..120)
        .flat_map(|_| 0..200)
        .flat_map(|x| {
            let level = if (150..160).contains(&x) { 255 } else { 0 };
            [level, level, level, 255]
        })
        .collect();
    let got = draw(&renderer, &bar, size, &[zoom]);
    let near = at(&got, size, 156.0 / 200.0, 0.5);
    let far = at(&got, size, 192.0 / 200.0, 0.5);
    assert!(near[0] > near[2] + 40, "{near:?}");
    assert!(far[2] > far[0] + 40, "{far:?}");
    // With no rainbow it is a plain white smear.
    let plain = step(Block::SpectralZoom, &[(0, 0.5), (1, 0.0)]);
    let grey = at(&draw(&renderer, &bar, size, &[plain]), size, 0.96, 0.5);
    assert!(grey[0].abs_diff(grey[2]) <= 2 && grey[0] > 40, "{grey:?}");
}

#[test]
fn light_panels_come_and_go_and_leave_most_of_the_picture() {
    let Some(renderer) = renderer() else { return };
    let size = (192, 108);
    let picture = scene(size);
    let changed = |time: f32, set: &[(usize, f32)]| {
        let mut values = vec![(0, 1.0), (1, time)];
        values.extend_from_slice(set);
        let got = draw(
            &renderer,
            &picture,
            size,
            &[step(Block::LightPanels, &values)],
        );
        let moved = got
            .chunks(4)
            .zip(picture.chunks(4))
            .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| x.abs_diff(*y) > 8))
            .count();
        (got, moved as f64 / f64::from(size.0 * size.1))
    };
    let shares: Vec<f64> = (0..20).map(|i| changed(i as f32 * 0.17, &[]).1).collect();
    let mean = shares.iter().sum::<f64>() / 20.0;
    assert!((0.05..0.6).contains(&mean), "{shares:?}");
    assert!(changed(0.1, &[]).0 != changed(0.9, &[]).0);
    assert!(
        changed(0.1, &[]).0 != changed(0.1, &[(2, 5.0)]).0,
        "the seed"
    );
    assert!(changed(0.1, &[(3, 0.0)]).1 < 0.001, "no panels, no change");
}

#[test]
fn strips_go_out_of_focus_one_after_another() {
    let Some(renderer) = renderer() else { return };
    let size = (120, 200);
    let picture = scene(size);
    let touched = |progress: f32| {
        let got = draw(
            &renderer,
            &picture,
            size,
            &[step(Block::StripFocus, &[(0, progress)])],
        );
        let bytes = 120 * 40 * 4;
        got.chunks(bytes)
            .zip(picture.chunks(bytes))
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| u64::from(x.abs_diff(*y)))
                    .sum::<u64>()
                    > 2 * bytes as u64
            })
            .collect::<Vec<bool>>()
    };
    assert_eq!(touched(0.06), [true, false, false, false, false]);
    // The one before may still be coming back.
    let middle = touched(0.38);
    assert!(
        !middle[0] && middle[2] && !middle[3] && !middle[4],
        "{middle:?}"
    );
    assert_eq!(touched(0.7), [false, false, false, false, true]);
    assert_eq!(touched(1.0), [false; 5]);
}

#[test]
fn a_scan_out_ends_in_a_ring_then_nothing_or_black() {
    let Some(renderer) = renderer() else { return };
    let size = (160, 160);
    let picture = scene(size);
    let shown = |progress: f32, black: f32| {
        let set = [(0, progress), (1, progress), (6, black)];
        draw(&renderer, &picture, size, &[step(Block::ScanOut, &set)])
    };
    // The thick line across the middle, the picture nearly gone.
    let line = shown(0.55, 1.0);
    let row = |y: usize| mean(&line[y * 160 * 4..(y + 1) * 160 * 4]);
    assert!(row(80) > 100.0, "{}", row(80));
    assert!(row(20) < 40.0, "{}", row(20));
    // The ring: dark inside it, bright on it, dimmer far off.
    let ring = shown(0.78, 1.0);
    let along: Vec<u8> = (80..160).map(|x| ring[(80 * 160 + x) * 4]).collect();
    let peak = (0..80).max_by_key(|i| along[*i]).unwrap_or(0);
    assert!(along[peak] > 230 && along[0] < 30, "{along:?}");
    assert!(
        (5..40).contains(&peak) && along[79] < 120,
        "{peak} {along:?}"
    );
    // It ends clear, so what is under the clip shows; or black.
    assert!(shown(1.0, 0.0).iter().all(|byte| *byte == 0));
    assert!(shown(1.0, 1.0).chunks(4).all(|p| p == [0, 0, 0, 255]));
}

#[test]
fn quarters_come_on_in_order_grey_first_and_the_rest_is_clear() {
    let Some(renderer) = renderer() else { return };
    let size = (80, 80);
    let red = [220, 40, 40, 255].repeat(80 * 80);
    let on = |progress: f32, set: &[(usize, f32)]| {
        let mut values = vec![(0, progress)];
        values.extend_from_slice(set);
        let got = draw(&renderer, &red, size, &[step(Block::Quarters, &values)]);
        // Top left, top right, bottom left, bottom right.
        [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)].map(|(u, v)| at(&got, size, u, v))
    };
    let clear = |pixels: [[u8; 4]; 4]| pixels.map(|p| p == [0, 0, 0, 0]);
    assert_eq!(clear(on(0.0, &[])), [true; 4]);
    // Clockwise from the top right.
    assert_eq!(clear(on(0.1, &[])), [true, false, true, true]);
    assert_eq!(clear(on(0.3, &[])), [true, false, true, false]);
    assert_eq!(clear(on(0.5, &[])), [true, false, false, false]);
    assert_eq!(clear(on(0.6, &[])), [false; 4]);
    // By rows, by columns, and at random the same way each time.
    assert_eq!(clear(on(0.3, &[(3, 1.0)])), [false, false, true, true]);
    assert_eq!(clear(on(0.3, &[(3, 2.0)])), [false, true, false, true]);
    let random = on(0.3, &[(3, 3.0)]);
    assert_eq!(clear(random).iter().filter(|c| **c).count(), 2);
    assert_eq!(random, on(0.3, &[(3, 3.0)]));
    // Grey until all are on, then the picture itself.
    let grey = on(0.6, &[])[0];
    assert!(grey[0] == grey[1] && grey[1] == grey[2] && grey[3] == 255);
    assert!(on(0.6, &[(4, 0.0)])[0][0] > 215);
    assert!(on(0.9, &[]).iter().all(|p| p[0] > 215 && p[1] < 45));
    // Every cell of the finest grid gets its turn.
    let many = draw(
        &renderer,
        &red,
        size,
        &[step(Block::Quarters, &[(0, 0.7), (1, 5.0), (2, 5.0)])],
    );
    assert!(many.chunks(4).all(|p| p[3] == 255), "a cell never came on");
}

#[test]
fn a_streak_tear_smears_then_breaks_into_black_and_white() {
    let Some(renderer) = renderer() else { return };
    let size = (256, 144);
    let picture = scene(size);
    let torn = |progress: f32, time: f32, set: &[(usize, f32)]| {
        let mut values = vec![(0, 1.0), (1, progress), (2, time)];
        values.extend_from_slice(set);
        draw(
            &renderer,
            &picture,
            size,
            &[step(Block::StreakTear, &values)],
        )
    };
    let end = torn(1.0, 0.5, &[]);
    let (mut dark, mut light, mut coloured) = (0, 0, 0);
    for pixel in end.chunks(4) {
        dark += u32::from(pixel[0] < 40);
        light += u32::from(pixel[0] > 200);
        coloured += u32::from(pixel[0].abs_diff(pixel[2]) > 20);
    }
    let all = f64::from(size.0 * size.1);
    assert!((0.25..0.8).contains(&(f64::from(dark) / all)), "{dark}");
    assert!((0.15..0.7).contains(&(f64::from(light) / all)), "{light}");
    assert_eq!(coloured, 0);
    // Still the picture's colours while it smears; paler half way.
    assert!(torn(0.2, 0.5, &[]).chunks(4).any(|p| p[0] > p[2] + 40));
    assert!(mean(&torn(0.58, 0.5, &[])) > mean(&end) + 30.0);
    // New every two frames, and the same within them.
    assert_eq!(end, torn(1.0, 0.53, &[]));
    assert!(end != torn(1.0, 0.61, &[]));
    // Denser is darker.
    assert!(mean(&torn(1.0, 0.5, &[(5, 2.0)])) < mean(&end) - 20.0);
}

#[test]
fn a_film_end_comes_and_goes_red_and_is_near_white_between() {
    let Some(renderer) = renderer() else { return };
    let size = (160, 90);
    let black = [0, 0, 0, 255].repeat(160 * 90);
    let light = |progress: f32, set: &[(usize, f32)]| {
        let mut values = vec![(0, 1.0), (1, progress)];
        values.extend_from_slice(set);
        let got = draw(&renderer, &black, size, &[step(Block::FilmEnd, &values)]);
        [0, 1, 2].map(|channel| {
            let sum: f64 = got.chunks(4).map(|p| f64::from(p[channel])).sum();
            sum / f64::from(size.0 * size.1)
        })
    };
    for (progress, name) in [(0.2, "start"), (0.8, "end")] {
        let [red, green, blue] = light(progress, &[]);
        assert!(red > 25.0 && red > green * 2.5, "{name}: {red} {green}");
        assert!(green >= blue, "{name}");
    }
    let [red, green, blue] = light(0.55, &[]);
    assert!(
        red > 240.0 && green > 200.0 && blue > 100.0,
        "{green} {blue}"
    );
    assert_eq!(light(0.0, &[]), [0.0; 3]);
    assert_eq!(light(1.0, &[]), [0.0; 3]);
    // No warmth is white light.
    let [red, _, blue] = light(0.3, &[(4, 0.0)]);
    assert!((red - blue).abs() < 2.0, "{red} {blue}");
}
