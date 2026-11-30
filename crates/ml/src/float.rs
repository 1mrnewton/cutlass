//! The float multiply: packed, blocked, and split across threads.

use cutlass_simd::ml::{MR, NR, tile};
use rayon::prelude::*;

use crate::{MlError, PANELS, SMALL, SPLIT, STEPS, check};

/// The right-hand side of a float product, `k` rows by `n` columns, packed
/// in panels of [`NR`] columns so the kernel reads it front to back.
pub struct Matrix {
    k: usize,
    n: usize,
    /// For each panel, `k` rows of `NR` values; a short last panel is
    /// padded with zeros.
    panels: Vec<[f32; NR]>,
}

impl Matrix {
    /// Packs the matrix whose value at row `row` (of `k`), column `col`
    /// (of `n`) is `at(row, col)`.
    pub fn from_fn(k: usize, n: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let mut panels = vec![[0.0; NR]; n.div_ceil(NR) * k];
        for (panel, rows) in panels.chunks_mut(k.max(1)).enumerate() {
            let first = panel * NR;
            for (row, out) in rows.iter_mut().enumerate() {
                for (j, value) in out.iter_mut().take(n.saturating_sub(first)).enumerate() {
                    *value = at(row, first + j);
                }
            }
        }
        Self { k, n, panels }
    }

    /// Packs the transpose of a weight stored as `n` rows of `k`, the way
    /// a linear layer stores it, so that `x · B` is the layer applied to
    /// `x`.
    pub(crate) fn from_weight(weight: &[f32], n: usize, k: usize) -> Self {
        Self::from_fn(k, n, |row, col| {
            weight.get(col * k + row).copied().unwrap_or_default()
        })
    }

    /// The rows: the width of the left-hand side.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.k
    }

    /// The columns: the width of the answer.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.n
    }

    /// The bytes this holds.
    pub(crate) fn held(&self) -> usize {
        size_of_val(self.panels.as_slice())
    }

    fn panel_count(&self) -> usize {
        self.n.div_ceil(NR)
    }
}

/// The left-hand side, `m` rows by `k` columns, packed in strips of [`MR`]
/// rows.
struct Strips {
    m: usize,
    k: usize,
    /// For each strip, `k` columns of `MR` values; a short last strip is
    /// padded with zeros.
    strips: Vec<[f32; MR]>,
}

impl Strips {
    fn pack(a: &[f32], m: usize, k: usize) -> Self {
        let mut strips = vec![[0.0; MR]; m.div_ceil(MR) * k];
        for (strip, columns) in strips.chunks_mut(k.max(1)).enumerate() {
            for i in 0..MR.min(m.saturating_sub(strip * MR)) {
                let row = strip * MR + i;
                let Some(source) = a.get(row * k..(row + 1) * k) else {
                    continue;
                };
                for (column, value) in columns.iter_mut().zip(source) {
                    column[i] = *value;
                }
            }
        }
        Self { m, k, strips }
    }
}

/// Adds `A ·` (panels `first..last` of `B`) to `c`, which is `a.m` rows of
/// `width` columns: the columns those panels cover.
fn add_panels(a: &Strips, b: &Matrix, first: usize, last: usize, c: &mut [f32], width: usize) {
    let k = a.k;
    if k == 0 || width == 0 {
        return;
    }
    let strips = a.m.div_ceil(MR);
    let mut group = first;
    while group < last {
        let group_end = (group + PANELS).min(last);
        let mut step = 0;
        while step < k {
            let steps = STEPS.min(k - step);
            for strip in 0..strips {
                let at = strip * k + step;
                let Some(a_part) = a.strips.get(at..at + steps) else {
                    continue;
                };
                for panel in group..group_end {
                    let at = panel * k + step;
                    let Some(b_part) = b.panels.get(at..at + steps) else {
                        continue;
                    };
                    let sums = tile(a_part, b_part);
                    let column = (panel - first) * NR;
                    let take = NR.min(width.saturating_sub(column));
                    for (i, row) in sums.iter().enumerate() {
                        let at = (strip * MR + i) * width + column;
                        if let Some(out) = c.get_mut(at..at + take) {
                            for (out, value) in out.iter_mut().zip(row) {
                                *out += value;
                            }
                        }
                    }
                }
            }
            step += steps;
        }
        group = group_end;
    }
}

/// Steps of a single-row product taken side by side. One running sum per
/// column would wait on its own last addition; four sums per column keep
/// the adder busy.
const LANES: usize = 4;

/// `c += a · b` for one row. A tile is eight rows; for one row seven of
/// them would be zeros, so this walks each panel directly: every step
/// adds `a[step]` times the panel's row to that panel's sums.
fn add_row(a: &[f32], b: &Matrix, c: &mut [f32]) {
    add_row_panels(a, &b.panels, b.k, c);
}

/// [`add_row`] over `panels`, each `k` rows of [`NR`], into `c`, the
/// columns they cover.
fn add_row_panels(a: &[f32], panels: &[[f32; NR]], k: usize, c: &mut [f32]) {
    for (panel, out) in panels.chunks(k.max(1)).zip(c.chunks_mut(NR)) {
        let mut sums = [[0.0f32; NR]; LANES];
        let (a_lanes, a_rest) = a.as_chunks::<LANES>();
        let (b_lanes, b_rest) = panel.as_chunks::<LANES>();
        for (a, b) in a_lanes.iter().zip(b_lanes) {
            for ((sums, a), b) in sums.iter_mut().zip(a).zip(b) {
                for (sum, b) in sums.iter_mut().zip(b) {
                    *sum += a * b;
                }
            }
        }
        for (a, b) in a_rest.iter().zip(b_rest) {
            for (sum, b) in sums[0].iter_mut().zip(b) {
                *sum += a * b;
            }
        }
        for (j, out) in out.iter_mut().enumerate() {
            *out += (sums[0][j] + sums[1][j]) + (sums[2][j] + sums[3][j]);
        }
    }
}

/// `c += a · b` on the calling thread. `a` is `m` rows of `b.rows()`; `c`
/// is `m` rows of `b.columns()`.
///
/// # Errors
///
/// [`MlError::Shape`] when `a` or `c` is not that size.
pub fn product(a: &[f32], m: usize, b: &Matrix, c: &mut [f32]) -> Result<(), MlError> {
    check(a, m, b.k)?;
    check(c, m, b.n)?;
    if m == 1 {
        add_row(a, b, c);
        return Ok(());
    }
    add_panels(&Strips::pack(a, m, b.k), b, 0, b.panel_count(), c, b.n);
    Ok(())
}

/// `c += a · b` across the thread pool; the sizes are the caller's to have
/// checked.
pub(crate) fn product_threads(a: &[f32], m: usize, b: &Matrix, c: &mut [f32]) {
    let (k, n) = (b.k, b.n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let threads = rayon::current_num_threads().max(1);
    if m == 1 {
        if threads == 1 || k.saturating_mul(n) < ROW_SMALL {
            add_row(a, b, c);
            return;
        }
        // One row against a large weight: each thread takes its own
        // panels, and so its own columns of `c`. One share per thread:
        // smaller shares (as many rows use) only add hand-offs here.
        let share = b.panel_count().div_ceil(threads).max(1);
        c.par_chunks_mut(share * NR)
            .zip(b.panels.par_chunks(share * k))
            .for_each(|(c, panels)| add_row_panels(a, panels, k, c));
        return;
    }
    if threads == 1 || m.saturating_mul(k).saturating_mul(n) < SMALL {
        add_panels(&Strips::pack(a, m, k), b, 0, b.panel_count(), c, n);
        return;
    }
    if m >= 4 * n {
        // Many rows: each thread takes its own rows.
        let rows = m.div_ceil(threads * SPLIT).next_multiple_of(MR);
        c.par_chunks_mut(rows * n)
            .zip(a.par_chunks(rows * k))
            .for_each(|(c, a)| {
                add_panels(
                    &Strips::pack(a, a.len() / k, k),
                    b,
                    0,
                    b.panel_count(),
                    c,
                    n,
                );
            });
        return;
    }
    // Few rows against a large weight: each thread takes its own columns.
    let packed = Strips::pack(a, m, k);
    let panels = b.panel_count();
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

/// Below this many products a single row stays on one thread: handing
/// out the work costs more than it saves.
const ROW_SMALL: usize = 1 << 17;

/// Adds each block of columns, computed on its own thread, into `c`.
pub(crate) fn add_blocks(c: &mut [f32], n: usize, blocks: &[(usize, usize, Vec<f32>)]) {
    c.par_chunks_mut(n).enumerate().for_each(|(row, out)| {
        for (column, width, block) in blocks {
            let (Some(out), Some(block)) = (
                out.get_mut(*column..column + width),
                block.get(row * width..(row + 1) * width),
            ) else {
                continue;
            };
            for (out, value) in out.iter_mut().zip(block) {
                *out += value;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::tests::noise;

    #[test]
    fn one_row_across_threads_is_the_one_thread_answer_exactly() {
        let mut seed = 23;
        // Past ROW_SMALL, with a short last panel.
        let (k, n) = (700, 901);
        let values: Vec<f32> = (0..k * n).map(|_| noise(&mut seed)).collect();
        let b = Matrix::from_fn(k, n, |row, column| values[row * n + column]);
        let a: Vec<f32> = (0..k).map(|_| noise(&mut seed)).collect();
        let mut alone = vec![0.5; n];
        product(&a, 1, &b, &mut alone).unwrap();
        let mut shared = vec![0.5; n];
        product_threads(&a, 1, &b, &mut shared);
        assert_eq!(alone, shared);
    }

    #[test]
    fn the_product_matches_the_schoolbook_one_at_every_edge() {
        let mut seed = 7;
        for (m, k, n) in [
            (1, 1, 1),
            (7, 3, 11),
            (8, 5, 12),
            (9, 13, 25),
            (40, 300, 29),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| noise(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| noise(&mut seed)).collect();
            let packed = Matrix::from_fn(k, n, |row, col| b[row * n + col]);
            let mut got = vec![0.5; m * n];
            product(&a, m, &packed, &mut got).unwrap();
            let mut threads = vec![0.5; m * n];
            product_threads(&a, m, &packed, &mut threads);
            for row in 0..m {
                for col in 0..n {
                    let mut want = 0.5f64;
                    for step in 0..k {
                        want += f64::from(a[row * k + step]) * f64::from(b[step * n + col]);
                    }
                    assert!((f64::from(got[row * n + col]) - want).abs() < 1e-4);
                    assert!((f64::from(threads[row * n + col]) - want).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn one_row_matches_the_schoolbook_product_at_every_edge() {
        let mut seed = 11;
        for (k, n) in [(1, 1), (3, 11), (4, 12), (5, 13), (640, 1025), (7, 24)] {
            let a: Vec<f32> = (0..k).map(|_| noise(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| noise(&mut seed)).collect();
            let packed = Matrix::from_fn(k, n, |row, col| b[row * n + col]);
            let mut got = vec![0.5; n];
            product(&a, 1, &packed, &mut got).unwrap();
            let mut threads = vec![0.5; n];
            product_threads(&a, 1, &packed, &mut threads);
            assert_eq!(got, threads);
            for col in 0..n {
                let mut want = 0.5f64;
                for step in 0..k {
                    want += f64::from(a[step]) * f64::from(b[step * n + col]);
                }
                assert!((f64::from(got[col]) - want).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn both_ways_of_splitting_give_the_single_thread_answer() {
        let mut seed = 9;
        // Above the size that stays on one thread: once with many rows, once
        // with few rows against wide columns.
        for (m, k, n) in [(20_000, 40, 12), (16, 600, 500)] {
            let a: Vec<f32> = (0..m * k).map(|_| noise(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| noise(&mut seed)).collect();
            let packed = Matrix::from_fn(k, n, |row, col| b[row * n + col]);
            let mut one = vec![0.0; m * n];
            product(&a, m, &packed, &mut one).unwrap();
            let mut many = vec![0.0; m * n];
            product_threads(&a, m, &packed, &mut many);
            for (one, many) in one.iter().zip(&many) {
                assert!((one - many).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn a_wrong_size_is_refused_and_nothing_is_written() {
        let b = Matrix::from_fn(3, 2, |_, _| 1.0);
        let mut c = vec![0.0; 4];
        assert_eq!(product(&[0.0; 5], 2, &b, &mut c), Err(MlError::Shape));
        assert_eq!(
            product(&[0.0; 6], 2, &b, &mut [0.0; 3]),
            Err(MlError::Shape)
        );
        assert_eq!(c, [0.0; 4]);
    }

    #[test]
    fn an_empty_product_is_nothing() {
        let b = Matrix::from_fn(0, 0, |_, _| 1.0);
        product(&[], 0, &b, &mut []).unwrap();
        let b = Matrix::from_fn(4, 3, |_, _| 1.0);
        product(&[], 0, &b, &mut []).unwrap();
    }
}
