//! The noise blocks: fractal noise, and the blocks that move or cut the
//! picture by it.

use cutlass_effects::{Block, Step};

use super::tests::{draw, grey, mean, renderer, step};

/// Each pixel's red, which a grey picture shares with green and blue.
fn reds(bytes: &[u8]) -> Vec<u8> {
    bytes.chunks(4).map(|pixel| pixel[0]).collect()
}

/// The value `share` of the way up `values` once sorted.
fn percentile(values: &[u8], share: f64) -> u8 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[((sorted.len() - 1) as f64 * share).round() as usize]
}

/// The mean difference between each pixel's red and its right neighbour's:
/// how rough a picture is.
fn roughness(bytes: &[u8], width: usize) -> f64 {
    let red = reds(bytes);
    let mut sum = 0.0;
    let mut count = 0.0;
    for row in red.chunks(width) {
        for pair in row.windows(2) {
            sum += f64::from(pair[0].abs_diff(pair[1]));
            count += 1.0;
        }
    }
    sum / count
}

fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    let total: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(x.abs_diff(*y)))
        .sum();
    total / a.len() as f64
}

/// Fractal noise of `kind`, drawn as itself at full strength.
fn fractal(kind: f32, set: &[(usize, f32)]) -> Step {
    let mut values = vec![(0, 1.0), (1, kind)];
    values.extend_from_slice(set);
    step(Block::Fractal, &values)
}

#[test]
fn fractal_noise_at_no_amount_leaves_the_picture() {
    let Some(renderer) = renderer() else { return };
    let size = (32, 18);
    let flat = grey(size);
    for mode in 0..=5 {
        let got = draw(
            &renderer,
            &flat,
            size,
            &[step(Block::Fractal, &[(0, 0.0), (13, mode as f32)])],
        );
        assert_eq!(got, flat, "mode {mode}");
    }
}

#[test]
fn every_kind_of_fractal_noise_spans_dark_to_light_and_draws_the_same_each_time() {
    let Some(renderer) = renderer() else { return };
    let size = (96, 54);
    let flat = grey(size);
    for kind in 0..=3 {
        let noise = [fractal(kind as f32, &[(2, 0.3)])];
        let got = draw(&renderer, &flat, size, &noise);
        let red = reds(&got);
        let (low, high) = (percentile(&red, 0.1), percentile(&red, 0.9));
        assert!(high - low > 60, "kind {kind}: {low}..{high}");
        assert!(
            (50.0..=205.0).contains(&mean(&got)),
            "kind {kind}: mean {}",
            mean(&got)
        );
        assert!(
            got.chunks(4)
                .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2] && pixel[3] == 255),
            "kind {kind} is not grey"
        );
        assert_eq!(got, draw(&renderer, &flat, size, &noise), "kind {kind}");
    }
}

#[test]
fn fractal_noise_changes_with_its_seed_and_boils_smoothly_with_time() {
    let Some(renderer) = renderer() else { return };
    let size = (64, 36);
    let flat = grey(size);
    let at = |set: &[(usize, f32)]| draw(&renderer, &flat, size, &[fractal(0.0, set)]);
    let first = at(&[]);
    assert!(mean_difference(&first, &at(&[(5, 2.0)])) > 15.0, "seed");
    let later = at(&[(4, 0.02)]);
    let much_later = at(&[(4, 3.0)]);
    let near = mean_difference(&first, &later);
    let far = mean_difference(&first, &much_later);
    assert!(near > 0.0 && near < 4.0, "a moment on: {near}");
    assert!(far > 15.0, "seconds on: {far}");
}

#[test]
fn bigger_fractal_shapes_are_smoother_and_more_detail_is_rougher() {
    let Some(renderer) = renderer() else { return };
    let size = (96, 54);
    let flat = grey(size);
    let rough =
        |set: &[(usize, f32)]| roughness(&draw(&renderer, &flat, size, &[fractal(0.0, set)]), 96);
    let small = rough(&[(2, 0.05)]);
    let big = rough(&[(2, 1.0)]);
    assert!(small > big * 2.0, "small {small}, big {big}");
    let plain = rough(&[(2, 0.5), (3, 1.0)]);
    let detailed = rough(&[(2, 0.5), (3, 8.0)]);
    assert!(detailed > plain * 1.2, "plain {plain}, detailed {detailed}");
}

#[test]
fn fractal_noise_is_the_same_share_of_the_frame_at_any_size() {
    let Some(renderer) = renderer() else { return };
    let noise = [fractal(0.0, &[(2, 0.4)])];
    let small = draw(&renderer, &grey((64, 36)), (64, 36), &noise);
    let big = draw(&renderer, &grey((128, 72)), (128, 72), &noise);
    // Every second pixel of every second row of the big one sits where a
    // small one's pixel is, half a pixel off.
    let mut halved = Vec::with_capacity(small.len());
    for row in big.chunks(128 * 4).step_by(2) {
        for pixel in row.chunks(4).step_by(2) {
            halved.extend_from_slice(pixel);
        }
    }
    let off = mean_difference(&small, &halved);
    assert!(off < 6.0, "{off}");
}

#[test]
fn fractal_noise_screens_multiplies_and_cuts_as_named() {
    let Some(renderer) = renderer() else { return };
    let size = (64, 36);
    let flat = grey(size);
    let with_mode = |mode: f32| draw(&renderer, &flat, size, &[fractal(0.0, &[(13, mode)])]);
    let screened = with_mode(1.0);
    assert!(screened.chunks(4).all(|pixel| pixel[0] >= 127));
    let multiplied = with_mode(2.0);
    assert!(multiplied.chunks(4).all(|pixel| pixel[0] <= 129));
    let added = with_mode(4.0);
    assert!(mean(&added) > mean(&screened));
    // As alpha: holes where the noise is dark, the picture where light.
    let cut = with_mode(5.0);
    let alphas: Vec<u8> = cut.chunks(4).map(|pixel| pixel[3]).collect();
    assert!(percentile(&alphas, 0.1) < 100 && percentile(&alphas, 0.9) > 160);
    // Inverted, the grey turns over.
    let plain = with_mode(0.0);
    let inverted = draw(&renderer, &flat, size, &[fractal(0.0, &[(12, 1.0)])]);
    for (a, b) in reds(&plain).iter().zip(reds(&inverted)) {
        assert!((i32::from(*a) + i32::from(b) - 255).abs() <= 2, "{a} {b}");
    }
}

/// A picture `width` across whose blue climbs from left to right, its red
/// and green held at `red` and `green`.
fn ramp(width: u32, height: u32, red: u8, green: u8) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((width * height * 4) as usize);
    for _ in 0..height {
        for x in 0..width {
            let blue = (x * 255 / (width - 1)) as u8;
            bytes.extend_from_slice(&[red, green, blue, 255]);
        }
    }
    bytes
}

fn blues(bytes: &[u8]) -> Vec<u8> {
    bytes.chunks(4).map(|pixel| pixel[2]).collect()
}

#[test]
fn a_displace_moves_pixels_by_its_noise_and_nothing_at_no_amount() {
    let Some(renderer) = renderer() else { return };
    let size = (64, 36);
    let picture = ramp(size.0, size.1, 128, 128);
    let rest = draw(&renderer, &picture, size, &[step(Block::Displace, &[])]);
    assert_eq!(rest, picture);
    // A flat picture stays flat however its pixels move.
    let flat = grey(size);
    let moved = draw(
        &renderer,
        &flat,
        size,
        &[step(Block::Displace, &[(0, 0.2)])],
    );
    assert!(moved.iter().zip(&flat).all(|(a, b)| a.abs_diff(*b) <= 1));
    // A ramp is pushed about, the same way each time.
    let push = [step(Block::Displace, &[(0, 0.1)])];
    let pushed = draw(&renderer, &picture, size, &push);
    assert!(mean_difference(&blues(&pushed), &blues(&picture)) > 4.0);
    assert_eq!(pushed, draw(&renderer, &picture, size, &push));
    // Pushed only up and down, a picture that changes only across is as
    // it was.
    let down = [step(Block::Displace, &[(0, 0.2), (1, 1.0), (2, 90.0)])];
    let along = draw(&renderer, &picture, size, &down);
    assert!(along.iter().zip(&picture).all(|(a, b)| a.abs_diff(*b) <= 1));
}

#[test]
fn a_displace_by_a_kept_map_pushes_by_its_red_and_green_and_mid_grey_holds() {
    let Some(renderer) = renderer() else { return };
    let size = (64, 32);
    let by_original = |set: &[(usize, f32)]| {
        let mut displace = step(Block::Displace, set);
        displace.with = Some(0);
        displace
    };
    // The picture is its own map: red and green at mid grey move nothing.
    let held = ramp(size.0, size.1, 128, 128);
    let got = draw(&renderer, &held, size, &[by_original(&[(0, 0.2)])]);
    let off = mean_difference(&blues(&got), &blues(&held));
    assert!(off < 2.0, "{off}");
    // Full red pushes every pixel across by the amount, a quarter of the
    // short side: 8 pixels, so each takes the blue 8 to its right, and
    // with no edge the last 8 columns are clear.
    let picture = ramp(size.0, size.1, 255, 128);
    let got = draw(
        &renderer,
        &picture,
        size,
        &[by_original(&[(0, 0.25), (12, 2.0)])],
    );
    for y in [4_usize, 20] {
        for x in [0_usize, 20, 50] {
            let at = (y * 64 + x) * 4;
            let from = (y * 64 + x + 8) * 4 + 2;
            assert!(got[at + 2].abs_diff(picture[from]) <= 6, "x {x} y {y}");
        }
        assert_eq!(got[(y * 64 + 60) * 4 + 3], 0, "past the edge");
    }
    // With the far side shown, the edge wraps round instead.
    let wrapped = draw(
        &renderer,
        &picture,
        size,
        &[by_original(&[(0, 0.25), (12, 1.0)])],
    );
    assert_eq!(wrapped[(4 * 64 + 60) * 4 + 3], 255);
    assert!(wrapped[(4 * 64 + 60) * 4 + 2] < 40);
}

fn alphas(bytes: &[u8]) -> Vec<u8> {
    bytes.chunks(4).map(|pixel| pixel[3]).collect()
}

/// The share of pixels at least half clear.
fn cleared(bytes: &[u8]) -> f64 {
    let alpha = alphas(bytes);
    alpha.iter().filter(|a| **a < 128).count() as f64 / alpha.len() as f64
}

#[test]
fn a_dissolve_eats_more_of_the_picture_as_it_goes_and_all_of_it_at_the_end() {
    let Some(renderer) = renderer() else { return };
    let size = (64, 36);
    let flat = grey(size);
    let at = |progress: f32| {
        draw(
            &renderer,
            &flat,
            size,
            &[step(Block::Dissolve, &[(0, progress)])],
        )
    };
    assert_eq!(at(0.0), flat);
    let mut last = 0.0;
    for progress in [0.2, 0.4, 0.6, 0.8] {
        let share = cleared(&at(progress));
        assert!(share > last, "{progress}: {share} after {last}");
        assert!(share > 0.0 && share < 1.0, "{progress}: {share}");
        last = share;
    }
    assert!(alphas(&at(1.0)).iter().all(|a| *a == 0));
}

#[test]
fn a_dissolve_uncovers_a_kept_picture_and_lights_its_front() {
    let Some(renderer) = renderer() else { return };
    let size = (64, 36);
    let flat = grey(size);
    // Gone over a kept white picture, the white shows where it is gone.
    let white = step(Block::Flash, &[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]);
    let mut saved = white;
    saved.save = Some(1);
    let back = step(Block::Fractal, &[(0, 0.0)]);
    let mut dissolve = step(Block::Dissolve, &[(0, 1.0)]);
    dissolve.with = Some(1);
    let got = draw(&renderer, &flat, size, &[saved, back, dissolve]);
    assert!(
        got.chunks(4)
            .all(|pixel| pixel[0] >= 250 && pixel[3] == 255),
        "{:?}",
        &got[..8]
    );
    // A rim makes what is left brighter than the same front without one.
    let rimless = draw(
        &renderer,
        &flat,
        size,
        &[step(Block::Dissolve, &[(0, 0.5)])],
    );
    let rimmed = draw(
        &renderer,
        &flat,
        size,
        &[step(Block::Dissolve, &[(0, 0.5), (11, 0.15)])],
    );
    // Measured on what is left whole.
    let left = |bytes: &[u8]| {
        let whole: Vec<u8> = bytes
            .chunks(4)
            .filter(|pixel| pixel[3] == 255)
            .flatten()
            .copied()
            .collect();
        mean(&whole)
    };
    assert!(
        left(&rimmed) > left(&rimless) + 3.0,
        "{} {}",
        left(&rimmed),
        left(&rimless)
    );
    assert!(
        rimmed.chunks(4).all(|pixel| pixel[2] <= pixel[0]),
        "the rim is warm"
    );
}

#[test]
fn polar_wraps_the_bottom_edge_into_the_middle_and_rests_at_no_amount() {
    let Some(renderer) = renderer() else { return };
    let size = (48, 48);
    // Blue above, a red band along the bottom.
    let mut picture = Vec::new();
    for y in 0..48 {
        for _ in 0..48 {
            picture.extend_from_slice(if y >= 40 {
                &[255, 0, 0, 255]
            } else {
                &[0, 0, 255, 255]
            });
        }
    }
    assert_eq!(
        draw(&renderer, &picture, size, &[step(Block::Polar, &[])]),
        picture
    );
    let round = draw(
        &renderer,
        &picture,
        size,
        &[step(Block::Polar, &[(0, 1.0)])],
    );
    let middle = (24 * 48 + 24) * 4;
    assert!(
        round[middle] > 200 && round[middle + 2] < 60,
        "{:?}",
        &round[middle..middle + 4]
    );
    let corner = (2 * 48 + 2) * 4;
    assert!(round[corner + 2] > 200, "{:?}", &round[corner..corner + 4]);
    // Unrolled, the round picture's middle spreads along the bottom.
    let flat = draw(
        &renderer,
        &round,
        size,
        &[step(Block::Polar, &[(0, 1.0), (1, 1.0)])],
    );
    let bottom = (46 * 48 + 24) * 4;
    assert!(flat[bottom] > 200, "{:?}", &flat[bottom..bottom + 4]);
}

#[test]
fn an_offset_slides_the_picture_round_and_a_whole_turn_leaves_it() {
    let Some(renderer) = renderer() else { return };
    let size = (64, 8);
    let picture = ramp(size.0, size.1, 0, 0);
    let slid = draw(
        &renderer,
        &picture,
        size,
        &[step(Block::Offset, &[(0, 0.25)])],
    );
    let blue = blues(&slid);
    let was = blues(&picture);
    for x in [0_usize, 10, 16, 40, 63] {
        assert!(blue[x].abs_diff(was[(x + 64 - 16) % 64]) <= 3, "x {x}");
    }
    let round = draw(
        &renderer,
        &picture,
        size,
        &[step(Block::Offset, &[(0, 3.0), (1, -2.0)])],
    );
    assert!(round.iter().zip(&picture).all(|(a, b)| a.abs_diff(*b) <= 1));
}

#[test]
fn mirrored_polar_leaves_no_seam_where_the_sides_meet() {
    let Some(renderer) = renderer() else { return };
    let size = (48, 48);
    // Red on the left half, blue on the right: wrapped round, they meet
    // straight above the middle.
    let mut picture = Vec::new();
    for _ in 0..48 {
        for x in 0..48 {
            picture.extend_from_slice(if x < 24 {
                &[255, 0, 0, 255]
            } else {
                &[0, 0, 255, 255]
            });
        }
    }
    let seam = |mirror: f32| {
        let got = draw(
            &renderer,
            &picture,
            size,
            &[step(Block::Polar, &[(0, 1.0), (6, mirror)])],
        );
        let (left, right) = ((4 * 48 + 22) * 4, (4 * 48 + 25) * 4);
        i32::from(got[left].abs_diff(got[right]))
            + i32::from(got[left + 2].abs_diff(got[right + 2]))
    };
    assert!(seam(0.0) > 300, "{}", seam(0.0));
    assert!(seam(1.0) < 60, "{}", seam(1.0));
}

#[test]
fn a_joined_stack_keeps_more_pictures_than_one_recipe_may() {
    let Some(renderer) = renderer() else { return };
    let size = (32, 18);
    let flat = grey(size);
    // Five pictures kept, past what one recipe may name, each read back:
    // the last blend lays the untouched fifth one over a darkened picture.
    let mut steps = Vec::new();
    for slot in 1..=5_u8 {
        let mut keep = step(Block::Grade, &[]);
        keep.save = Some(slot);
        steps.push(keep);
    }
    steps.push(step(Block::Grade, &[(0, -0.4)]));
    let mut back = step(Block::Blend, &[(0, 4.0), (1, 1.0)]);
    back.with = Some(5);
    steps.push(back);
    let got = draw(&renderer, &flat, size, &steps);
    assert!(got.iter().zip(&flat).all(|(a, b)| a.abs_diff(*b) <= 2));
}
