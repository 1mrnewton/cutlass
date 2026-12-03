//! The operations between multiplies.

use rayon::prelude::*;

use crate::{MlError, check};

/// `e` to the `x`, without a branch or a call, so a loop of it becomes
/// vector code. The polynomial is the Cephes single-precision one; the
/// answer is within a few units in the last place.
#[must_use]
#[inline]
pub fn exp(x: f32) -> f32 {
    const LN2_HIGH: f32 = 0.693_359_4;
    const LN2_LOW: f32 = -2.121_944_4e-4;
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round();
    let r = n.mul_add(-LN2_HIGH, x);
    let r = n.mul_add(-LN2_LOW, r);
    let mut p = 1.987_569_1e-4f32;
    p = p.mul_add(r, 1.398_199_9e-3);
    p = p.mul_add(r, 8.333_452e-3);
    p = p.mul_add(r, 4.166_579_6e-2);
    p = p.mul_add(r, 1.666_666_5e-1);
    p = p.mul_add(r, 0.5);
    let value = (p * r).mul_add(r, r) + 1.0;
    // `n` is a whole number in -126..=127 after the clamp.
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    value * scale
}

/// `1 / (1 + e^-x)`.
#[must_use]
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// `x / (1 + e^-x)` over every value.
pub fn silu(values: &mut [f32]) {
    values.par_chunks_mut(4096).for_each(|part| {
        for value in part {
            *value /= 1.0 + exp(-*value);
        }
    });
}

/// Each value held between `low` and `high`, as ONNX's `Clip`: below
/// `low` it is `low`, then above `high` it is `high`.
pub fn clip(values: &mut [f32], low: f32, high: f32) {
    for value in values {
        *value = value.max(low).min(high);
    }
}

/// Zero for every negative value.
pub fn relu(values: &mut [f32]) {
    for value in values {
        *value = value.max(0.0);
    }
}

/// The error function, within 1.5e-7 of the true value: Abramowitz and
/// Stegun's 7.1.26, with [`exp`].
#[must_use]
#[inline]
pub fn erf(x: f32) -> f32 {
    let t = 1.0 / 0.327_591_1f32.mul_add(x.abs(), 1.0);
    let mut p = 1.061_405_4f32;
    p = p.mul_add(t, -1.453_152);
    p = p.mul_add(t, 1.421_413_7);
    p = p.mul_add(t, -0.284_496_74);
    p = p.mul_add(t, 0.254_829_6);
    let value = (-p * t).mul_add(exp(-x * x), 1.0);
    value.copysign(x)
}

/// GELU in its exact form, `x · (1 + erf(x / √2)) / 2`, over every value.
pub fn gelu(values: &mut [f32]) {
    let one = |part: &mut [f32]| {
        for value in part {
            let half = *value * 0.5;
            *value = half.mul_add(erf(*value * std::f32::consts::FRAC_1_SQRT_2), half);
        }
    };
    // A row or two costs less than handing it to the threads.
    if values.len() <= 1 << 14 {
        one(values);
    } else {
        values.par_chunks_mut(4096).for_each(one);
    }
}

/// Each row of `width` becomes weights that sum to one.
///
/// # Errors
///
/// [`MlError::Shape`] when `values` is not whole rows.
pub fn softmax_rows(values: &mut [f32], width: usize) -> Result<(), MlError> {
    if width == 0 || !values.len().is_multiple_of(width) {
        return if values.is_empty() {
            Ok(())
        } else {
            Err(MlError::Shape)
        };
    }
    for row in values.chunks_mut(width) {
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for value in row.iter_mut() {
            *value = exp(*value - top);
            sum += *value;
        }
        let scale = sum.recip();
        for value in row.iter_mut() {
            *value *= scale;
        }
    }
    Ok(())
}

/// Layer norm over each row: zero mean, unit variance, then the layer's
/// scale and shift. A row is as wide as `weight`.
///
/// # Errors
///
/// [`MlError::Shape`] when `bias` is not as long as `weight`, or `input`
/// is not whole rows.
pub fn layer_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, MlError> {
    let width = weight.len();
    if bias.len() != width {
        return Err(MlError::Shape);
    }
    if width == 0 {
        return check(input, 0, 0).map(|()| Vec::new());
    }
    check(input, input.len() / width, width)?;
    let mut out = vec![0.0; input.len()];
    let count = width as f32;
    out.par_chunks_mut(width)
        .zip(input.par_chunks(width))
        .for_each(|(out, row)| {
            let mean = row.iter().sum::<f32>() / count;
            let mut spread = 0.0f32;
            for value in row {
                let centred = value - mean;
                spread = centred.mul_add(centred, spread);
            }
            let scale = (spread / count + eps).sqrt().recip();
            for (((out, value), weight), bias) in out.iter_mut().zip(row).zip(weight).zip(bias) {
                *out = ((value - mean) * scale).mul_add(*weight, *bias);
            }
        });
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A small repeatable stream of values between -1 and 1.
    pub(crate) fn noise(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32).mul_add(2.0, -1.0)
    }

    #[test]
    fn the_exponential_is_within_a_few_units_of_the_library_one() {
        let mut x = -87.0f32;
        while x < 88.0 {
            let (got, want) = (exp(x), x.exp());
            assert!(
                ((got - want) / want).abs() < 4.0e-7,
                "{x}: {got} for {want}"
            );
            x += 0.037;
        }
        assert_eq!(exp(0.0), 1.0);
    }

    #[test]
    fn the_exponential_of_a_value_past_either_end_stays_finite() {
        assert!(exp(1.0e9).is_finite());
        assert!(exp(f32::INFINITY).is_finite());
        assert!(exp(-1.0e9) > 0.0);
        assert!(exp(f32::NEG_INFINITY) > 0.0);
    }

    #[test]
    fn the_gates_have_their_shapes() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!(sigmoid(30.0) > 0.999_999);
        assert!(sigmoid(-30.0) < 1e-6);
        let mut values = [-2.0, 0.0, 3.0];
        relu(&mut values);
        assert_eq!(values, [0.0, 0.0, 3.0]);
        let mut values = [0.0, 1.0, -1.0];
        silu(&mut values);
        assert!(values[0].abs() < 1e-7);
        assert!((values[1] - 0.731_058_6).abs() < 1e-6);
        assert!((values[2] + 0.268_941_4).abs() < 1e-6);
    }

    #[test]
    fn erf_and_gelu_match_their_true_values() {
        // erf to 16 places, from the series.
        for (x, want) in [
            (0.0f32, 0.0f64),
            (0.1, 0.112_462_916_018_284_9),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
            (-1.0, -0.842_700_792_949_714_9),
        ] {
            assert!((f64::from(erf(x)) - want).abs() < 3e-7, "erf({x})");
        }
        let mut values = vec![-3.0f32, -1.0, 0.0, 1.0, 3.0];
        gelu(&mut values);
        let want = [
            -0.004_049_694f32,
            -0.158_655_25,
            0.0,
            0.841_344_8,
            2.995_950_3,
        ];
        for (got, want) in values.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} against {want}");
        }
    }

    #[test]
    fn a_softmax_row_sums_to_one_and_keeps_its_order() {
        let mut values = [1.0, 2.0, 3.0, 1000.0, 0.0, -1000.0];
        softmax_rows(&mut values, 3).unwrap();
        for row in values.chunks(3) {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
        assert!(values[0] < values[1] && values[1] < values[2]);
        assert!((values[3] - 1.0).abs() < 1e-6);
        assert_eq!(softmax_rows(&mut [1.0, 2.0, 3.0], 2), Err(MlError::Shape));
        assert_eq!(softmax_rows(&mut [], 0), Ok(()));
    }

    #[test]
    fn layer_norm_centres_scales_and_shifts_each_row() {
        let out = layer_norm(
            &[1.0, 2.0, 3.0, 10.0, 10.0, 10.0],
            &[1.0, 1.0, 2.0],
            &[0.0, 5.0, 0.0],
            0.0,
        )
        .unwrap();
        let deviation = (2.0f32 / 3.0).sqrt();
        assert!((out[0] + 1.0 / deviation).abs() < 1e-5);
        assert!((out[1] - 5.0).abs() < 1e-5);
        assert!((out[2] - 2.0 / deviation).abs() < 1e-5);
        // A flat row with no epsilon divides by zero; the layer's epsilon
        // is what keeps it finite.
        let flat = layer_norm(&[10.0; 3], &[1.0; 3], &[0.0; 3], 1e-5).unwrap();
        assert_eq!(flat, [0.0; 3]);
    }

    #[test]
    fn layer_norm_refuses_a_ragged_input() {
        assert_eq!(
            layer_norm(&[0.0; 5], &[1.0; 3], &[0.0; 3], 1e-5),
            Err(MlError::Shape)
        );
        assert_eq!(
            layer_norm(&[0.0; 6], &[1.0; 3], &[0.0; 2], 1e-5),
            Err(MlError::Shape)
        );
        assert_eq!(layer_norm(&[], &[], &[], 1e-5), Ok(Vec::new()));
    }
}
