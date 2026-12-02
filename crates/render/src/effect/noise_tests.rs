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
