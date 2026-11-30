//! The byte multiply: the weight and the input as signed bytes, summed
//! exactly, then scaled back to floats.

use cutlass_simd::ml::{A_BYTES, B_BYTES, GROUP, MR, NR, row8, row8_accelerated, tile8};
use rayon::prelude::*;

use crate::float::add_blocks;

/// Products in one share of a one-row multiply.
const ROW_GRAIN: usize = 1 << 23;
use crate::{MlError, PANELS, SMALL, SPLIT, STEPS, check};

/// What one unit of a row's bytes is worth: its largest value over 127,
/// or one for a row of zeros.
fn scale_of(values: &[f32]) -> f32 {
    let top = values
        .iter()
        .fold(0.0f32, |top, value| top.max(value.abs()));
    if top > 0.0 && top.is_finite() {
        top / 127.0
    } else {
        1.0
    }
}

/// `value` in units of `1 / inverse`, rounded into -127..=127. A value
/// that is not a number becomes zero.
#[inline]
fn to_byte(value: f32, inverse: f32) -> i8 {
    // The cast saturates and sends NaN to zero; the clamp keeps -128 out,
    // which the kernels rely on.
    (value * inverse).round().clamp(-127.0, 127.0) as i8
}

/// A weight as bytes, the way a file keeps it: `outputs` rows of `inputs`
/// signed bytes in -127..=127, and what one unit of each row's bytes is
/// worth. [`Quantized::of`] makes one from floats; a model stores it and
/// [`crate::Linear::from_quantized`] loads it back with no float weight in
/// between.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantized {
    bytes: Vec<i8>,
    scales: Vec<f32>,
    outputs: usize,
    inputs: usize,
}

impl Quantized {
    /// Turns a weight stored as `outputs` rows of `inputs` into bytes.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the weight is not that size.
    pub fn of(weight: &[f32], outputs: usize, inputs: usize) -> Result<Self, MlError> {
        check(weight, outputs, inputs)?;
        let width = inputs.max(1);
        let scales: Vec<f32> = weight.chunks(width).take(outputs).map(scale_of).collect();
        let mut bytes = vec![0i8; weight.len()];
        bytes
            .par_chunks_mut(width)
            .zip(weight.par_chunks(width))
            .zip(&scales)
            .for_each(|((bytes, row), scale)| {
                let inverse = scale.recip();
                for (byte, value) in bytes.iter_mut().zip(row) {
                    *byte = to_byte(*value, inverse);
                }
            });
        Ok(Self {
            bytes,
            scales,
            outputs,
            inputs,
        })
    }

    /// Bytes and scales read from a file.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the sizes do not agree, a byte is -128
    /// (the kernels' sums rely on it never appearing), or a scale is not
    /// a positive finite number.
    pub fn new(
        bytes: Vec<i8>,
        scales: Vec<f32>,
        outputs: usize,
        inputs: usize,
    ) -> Result<Self, MlError> {
        if outputs.checked_mul(inputs) != Some(bytes.len())
            || scales.len() != outputs
            || bytes.contains(&i8::MIN)
            || scales
                .iter()
                .any(|scale| !(scale.is_finite() && *scale > 0.0))
        {
            return Err(MlError::Shape);
        }
        Ok(Self {
            bytes,
            scales,
            outputs,
            inputs,
        })
    }

    /// The bytes: `outputs` rows of `inputs`.
    #[must_use]
    pub fn bytes(&self) -> &[i8] {
        &self.bytes
    }

    /// What one unit of each row's bytes is worth.
    #[must_use]
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// The rows of the weight.
    #[must_use]
    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// The width of a row of the weight.
    #[must_use]
    pub fn inputs(&self) -> usize {
        self.inputs
    }
}

/// A weight in bytes: `k` inputs by `n` outputs, packed in panels of
/// [`NR`] columns, each column with its own scale.
pub(crate) struct ByteMatrix {
    k: usize,
    n: usize,
    /// For each panel, one entry per group of four inner steps; in each,
    /// column `j`'s four bytes are at `j * 4`.
    panels: Vec<[i8; B_BYTES]>,
    /// What one unit of each column's bytes is worth.
    scales: Vec<f32>,
}

impl ByteMatrix {
    /// Packs the transpose of a weight held as bytes.
    pub(crate) fn from_quantized(weight: &Quantized) -> Self {
        let (n, k) = (weight.outputs, weight.inputs);
        let groups = k.div_ceil(GROUP);
        let mut panels = vec![[0i8; B_BYTES]; n.div_ceil(NR) * groups];
        panels
            .par_chunks_mut(groups.max(1))
            .enumerate()
            .for_each(|(panel, entries)| {
                for j in 0..NR.min(n.saturating_sub(panel * NR)) {
                    let column = panel * NR + j;
                    let Some(row) = weight.bytes.get(column * k..(column + 1) * k) else {
                        continue;
                    };
                    for (step, byte) in row.iter().enumerate() {
                        if let Some(entry) = entries.get_mut(step / GROUP) {
                            entry[j * GROUP + step % GROUP] = *byte;
                        }
                    }
                }
            });
        Self {
            k,
            n,
            panels,
            scales: weight.scales.clone(),
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.k
    }

    pub(crate) fn columns(&self) -> usize {
        self.n
    }

    /// The bytes this holds.
    pub(crate) fn held(&self) -> usize {
        size_of_val(self.panels.as_slice()) + size_of_val(self.scales.as_slice())
    }
}

/// An input in bytes, in strips of [`MR`] rows, each row with its own
/// scale.
struct ByteStrips {
    m: usize,
    groups: usize,
    /// For each strip, one entry per group of four inner steps; in each,
    /// row `i`'s four bytes are at `i * 4`.
    strips: Vec<[i8; A_BYTES]>,
    scales: Vec<f32>,
}

impl ByteStrips {
    fn pack(a: &[f32], m: usize, k: usize) -> Self {
        let groups = k.div_ceil(GROUP);
        let scales: Vec<f32> = a.chunks(k.max(1)).take(m).map(scale_of).collect();
        let mut strips = vec![[0i8; A_BYTES]; m.div_ceil(MR) * groups];
        for (strip, entries) in strips.chunks_mut(groups.max(1)).enumerate() {
            for i in 0..MR.min(m.saturating_sub(strip * MR)) {
                let row = strip * MR + i;
                let (Some(source), Some(scale)) = (a.get(row * k..(row + 1) * k), scales.get(row))
                else {
                    continue;
                };
                let inverse = scale.recip();
                for (step, value) in source.iter().enumerate() {
                    if let Some(entry) = entries.get_mut(step / GROUP) {
                        entry[i * GROUP + step % GROUP] = to_byte(*value, inverse);
                    }
                }
            }
        }
        Self {
            m,
            groups,
            strips,
            scales,
        }
    }
}

/// Adds `A ·` (panels `first..last` of `B`) to `c`, which is `a.m` rows of
/// `width` columns: the columns those panels cover.
fn add_panels(
    a: &ByteStrips,
    b: &ByteMatrix,
    first: usize,
    last: usize,
    c: &mut [f32],
    width: usize,
) {
    let groups = a.groups;
    if groups == 0 || width == 0 {
        return;
    }
    let strips = a.m.div_ceil(MR);
    let mut block = first;
    while block < last {
        let block_end = (block + PANELS).min(last);
        let mut step = 0;
        while step < groups {
            // A block of `STEPS` entries is 4 * STEPS inner steps: sums of
            // at most 1,024 * 127 * 127, far inside 32 bits.
            let steps = STEPS.min(groups - step);
            for strip in 0..strips {
                let at = strip * groups + step;
                let Some(a_part) = a.strips.get(at..at + steps) else {
                    continue;
                };
                for panel in block..block_end {
                    let at = panel * groups + step;
                    let Some(b_part) = b.panels.get(at..at + steps) else {
                        continue;
                    };
                    let sums = tile8(a_part, b_part);
                    let column = (panel - first) * NR;
                    let take = NR.min(width.saturating_sub(column));
                    let scales = b.scales.get(panel * NR..).unwrap_or_default();
                    for (i, row) in sums.iter().enumerate() {
                        let line = strip * MR + i;
                        let at = line * width + column;
                        let (Some(out), Some(row_scale)) =
                            (c.get_mut(at..at + take), a.scales.get(line))
                        else {
                            continue;
                        };
                        for ((out, sum), scale) in out.iter_mut().zip(row).zip(scales) {
                            *out = (*sum as f32 * row_scale).mul_add(*scale, *out);
                        }
                    }
                }
            }
            step += steps;
        }
        block = block_end;
    }
}

/// One row in bytes, a group of [`GROUP`] inner steps to an entry, as
/// [`ByteStrips`] makes each of its rows, and the row's scale.
fn row_bytes(a: &[f32], groups: usize) -> (Vec<[i8; GROUP]>, f32) {
    let scale = scale_of(a);
    let inverse = scale.recip();
    let mut row = vec![[0i8; GROUP]; groups];
    for (entry, values) in row.iter_mut().zip(a.chunks(GROUP)) {
        for (byte, value) in entry.iter_mut().zip(values) {
            *byte = to_byte(*value, inverse);
        }
    }
    (row, scale)
}

/// Adds one row (in bytes, with its scale) times `panels`, each `groups`
/// entries of [`NR`] columns, to `c`, the columns they cover. The sums
/// are made in the same blocks of [`STEPS`] as [`add_panels`] makes them,
/// so the answer is the same to the bit as the row's in a batch.
fn add_row_panels(
    row: &[[i8; GROUP]],
    row_scale: f32,
    panels: &[[i8; B_BYTES]],
    groups: usize,
    scales: &[f32],
    c: &mut [f32],
) {
    for ((panel, out), scales) in panels
        .chunks(groups.max(1))
        .zip(c.chunks_mut(NR))
        .zip(scales.chunks(NR))
    {
        for (a, b) in row.chunks(STEPS).zip(panel.chunks(STEPS)) {
            let sums = row8(a, b);
            for ((out, sum), scale) in out.iter_mut().zip(sums).zip(scales) {
                *out = (sum as f32 * row_scale).mul_add(*scale, *out);
            }
        }
    }
}

/// `c += a · b` across the thread pool, split the way the float product
/// is; the sizes are the caller's to have checked.
pub(crate) fn product_threads(a: &[f32], m: usize, b: &ByteMatrix, c: &mut [f32]) {
    let (k, n) = (b.k, b.n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let threads = rayon::current_num_threads().max(1);
    let panels = n.div_ceil(NR);
    if m == 1 && row8_accelerated() {
        // One row: its own kernel, in shares of about `ROW_GRAIN`
        // products, so a small weight stays on one thread and a large one
        // is spread finely enough that the slower cores take fewer shares.
        let groups = k.div_ceil(GROUP);
        let (row, scale) = row_bytes(a, groups);
        let shares = (k.saturating_mul(n) / ROW_GRAIN).clamp(1, threads * SPLIT);
        if shares == 1 {
            add_row_panels(&row, scale, &b.panels, groups, &b.scales, c);
            return;
        }
        let share = panels.div_ceil(shares).max(1);
        c.par_chunks_mut(share * NR)
            .zip(b.panels.par_chunks(share * groups))
            .zip(b.scales.par_chunks(share * NR))
            .for_each(|((c, panels), scales)| {
                add_row_panels(&row, scale, panels, groups, scales, c);
            });
        return;
    }
    if threads == 1 || m.saturating_mul(k).saturating_mul(n) < SMALL {
        add_panels(&ByteStrips::pack(a, m, k), b, 0, panels, c, n);
        return;
    }
    if m >= 4 * n {
        let rows = m.div_ceil(threads * SPLIT).next_multiple_of(MR);
        c.par_chunks_mut(rows * n)
            .zip(a.par_chunks(rows * k))
            .for_each(|(c, a)| {
                add_panels(&ByteStrips::pack(a, a.len() / k, k), b, 0, panels, c, n);
            });
        return;
    }
    let packed = ByteStrips::pack(a, m, k);
    let share = panels.div_ceil(threads * SPLIT).max(1);
    let blocks: Vec<(usize, usize, Vec<f32>)> = (0..panels.div_ceil(share))
        .into_par_iter()
        .map(|index| {
            let first = index * share;
            let last = (first + share).min(panels);
            let width = (last * NR).min(n) - first * NR;
            let mut block = vec![0.0; m * width];
            add_panels(&packed, b, first, last, &mut block, width);
            (first * NR, width, block)
        })
        .collect();
    add_blocks(c, n, &blocks);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::tests::noise;

    #[test]
    fn a_byte_never_reaches_minus_128() {
        for value in [-1.0e30, -128.4, -127.6, f32::NEG_INFINITY] {
            assert_eq!(to_byte(value, 1.0), -127);
        }
        assert_eq!(to_byte(f32::INFINITY, 1.0), 127);
        assert_eq!(to_byte(f32::NAN, 1.0), 0);
        assert_eq!(to_byte(0.4, 1.0), 0);
        assert_eq!(to_byte(0.6, 1.0), 1);
    }

    #[test]
    fn a_row_of_zeros_or_of_no_numbers_has_a_scale_of_one() {
        assert_eq!(scale_of(&[0.0, 0.0]), 1.0);
        assert_eq!(scale_of(&[]), 1.0);
        assert_eq!(scale_of(&[f32::INFINITY, 1.0]), 1.0);
        assert_eq!(scale_of(&[-254.0, 1.0]), 2.0);
    }

    #[test]
    fn the_byte_product_is_close_to_the_exact_one_at_every_edge() {
        let mut seed = 5;
        for (m, k, n) in [
            (1, 1, 1),
            (7, 3, 11),
            (9, 13, 12),
            (19, 300, 29),
            (120, 17, 25),
            (20_000, 40, 12),
            (16, 600, 500),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| noise(&mut seed)).collect();
            let weight: Vec<f32> = (0..n * k).map(|_| noise(&mut seed)).collect();
            let b = ByteMatrix::from_quantized(&Quantized::of(&weight, n, k).unwrap());
            let mut got = vec![0.25; m * n];
            product_threads(&a, m, &b, &mut got);
            for row in 0..m {
                for col in 0..n {
                    let mut want = 0.25f64;
                    for step in 0..k {
                        want += f64::from(a[row * k + step]) * f64::from(weight[col * k + step]);
                    }
                    // Each factor is off by at most half a unit of 1/127.
                    let slack = 0.01 * (k as f64).sqrt() + 0.01;
                    assert!((f64::from(got[row * n + col]) - want).abs() < slack);
                }
            }
        }
    }

    #[test]
    fn one_row_is_the_same_to_the_bit_as_in_a_batch() {
        let mut seed = 9;
        // Small, past ROW_SMALL with a short last panel, and past one
        // block of STEPS with a short last group.
        for (k, n) in [(5, 7), (300, 500), (1_283, 131)] {
            let a: Vec<f32> = (0..3 * k).map(|_| noise(&mut seed)).collect();
            let weight: Vec<f32> = (0..n * k).map(|_| noise(&mut seed)).collect();
            let b = ByteMatrix::from_quantized(&Quantized::of(&weight, n, k).unwrap());
            let mut batch = vec![0.5; 3 * n];
            add_panels(
                &ByteStrips::pack(&a, 3, k),
                &b,
                0,
                n.div_ceil(NR),
                &mut batch,
                n,
            );
            for row in 0..3 {
                let mut one = vec![0.5; n];
                product_threads(&a[row * k..(row + 1) * k], 1, &b, &mut one);
                assert_eq!(one, batch[row * n..(row + 1) * n], "{k} by {n}, row {row}");
            }
        }
    }

    #[test]
    fn a_value_that_bytes_hold_exactly_comes_back_exactly() {
        // Rows and columns whose largest value is 127 have a scale of one,
        // so whole numbers go through unchanged.
        let a = [127.0, -3.0, 0.0, 5.0, 1.0, 127.0, -127.0, 2.0];
        let weight = [1.0, 2.0, -127.0, 4.0, 127.0, 0.0, 0.0, 1.0];
        let b = ByteMatrix::from_quantized(&Quantized::of(&weight, 2, 4).unwrap());
        let mut got = vec![0.0; 4];
        product_threads(&a, 2, &b, &mut got);
        assert_eq!(got, [141.0, 16_134.0, 16_392.0, 129.0]);
    }

    #[test]
    fn bytes_from_a_file_multiply_exactly_as_the_ones_just_made() {
        let mut seed = 21;
        let (m, k, n) = (9, 37, 29);
        let a: Vec<f32> = (0..m * k).map(|_| noise(&mut seed)).collect();
        let weight: Vec<f32> = (0..n * k).map(|_| noise(&mut seed)).collect();
        let made = Quantized::of(&weight, n, k).unwrap();
        let read = Quantized::new(made.bytes().to_vec(), made.scales().to_vec(), n, k).unwrap();
        assert_eq!(made, read);
        assert_eq!((read.outputs(), read.inputs()), (n, k));
        let mut first = vec![0.0; m * n];
        let mut second = vec![0.0; m * n];
        product_threads(&a, m, &ByteMatrix::from_quantized(&made), &mut first);
        product_threads(&a, m, &ByteMatrix::from_quantized(&read), &mut second);
        assert_eq!(first, second);
    }

    #[test]
    fn bytes_that_a_file_should_not_hold_are_refused() {
        assert!(Quantized::of(&[0.0; 5], 2, 3).is_err());
        let ok = |bytes: Vec<i8>, scales: Vec<f32>| Quantized::new(bytes, scales, 2, 2);
        assert!(ok(vec![1, -127, 127, 0], vec![1.0, 0.5]).is_ok());
        // The wrong count of bytes or of scales.
        assert!(ok(vec![1, 2, 3], vec![1.0, 1.0]).is_err());
        assert!(ok(vec![1, 2, 3, 4], vec![1.0]).is_err());
        // -128, which the kernels' sums have no room for.
        assert!(ok(vec![1, 2, -128, 4], vec![1.0, 1.0]).is_err());
        // A scale that is zero, negative or not a number.
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(ok(vec![1, 2, 3, 4], vec![1.0, scale]).is_err(), "{scale}");
        }
        // Sizes whose product does not fit.
        assert!(Quantized::new(Vec::new(), Vec::new(), usize::MAX, 2).is_err());
    }
}
