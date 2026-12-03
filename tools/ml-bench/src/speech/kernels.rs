//! The spike's CPU kernels: a matrix multiply, and the activations.
//!
//! The multiply is the usual packed, blocked design. `A` is packed into
//! strips of [`MR`] rows and `B` into panels of [`NR`] columns, so the
//! micro-kernel reads both front to back and keeps an `MR` by `NR` tile of
//! the answer in registers. A weight is packed once when it is loaded.
//!
//! The NEON micro-kernel follows the rule of `crates/simd`: it is a safe
//! `#[target_feature]` function over fixed-size arrays, with no pointer and
//! no load or store intrinsic, and it has a scalar twin that does the same
//! operations in the same order, so the two agree to the bit. The one
//! `unsafe` is the call into it, behind a `cfg` that proves NEON is on.
//!
//! The activations are plain loops over a branch-free `exp`, which the
//! compiler turns into vector code; they need no twin.

use rayon::prelude::*;

/// Rows in a tile.
pub const MR: usize = 8;
/// Columns in a tile.
pub const NR: usize = 12;
/// Steps of the inner product taken per block, so a strip of `A` and a
/// panel of `B` for one block both sit in the first-level cache.
const KC: usize = 256;

/// The three sizes the blocking turns on, read once from the environment so
/// a phone can be tuned without a rebuild: `ML_KC`, `ML_NC` and `ML_SPLIT`.
pub(super) struct Tuning {
    pub(super) steps: usize,
    pub(super) panels: usize,
    /// Blocks of work made per thread, so a fast core can take a slow
    /// core's share.
    pub(super) split: usize,
}

pub(super) fn tuning() -> &'static Tuning {
    static TUNING: std::sync::OnceLock<Tuning> = std::sync::OnceLock::new();
    TUNING.get_or_init(|| {
        let read = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|text| text.parse::<usize>().ok())
                .filter(|value| *value > 0)
                .unwrap_or(default)
        };
        Tuning {
            steps: read("ML_KC", KC),
            panels: read("ML_NC", NC_PANELS),
            split: read("ML_SPLIT", 4),
        }
    })
}
/// Panels of `B` worked on together, so the block stays in the second-level
/// cache while every strip of `A` passes over it.
const NC_PANELS: usize = 20;

/// `B` of a product `A · B`, `k` rows by `n` columns, packed in panels.
pub struct PackedB {
    k: usize,
    n: usize,
    /// For each panel, `k` rows of `NR` values; a short last panel is
    /// padded with zeros.
    panels: Vec<[f32; NR]>,
}

impl PackedB {
    /// Packs the matrix whose value at row `row` (of `k`), column `col`
    /// (of `n`) is `at(row, col)`.
    pub fn from_fn(k: usize, n: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let count = n.div_ceil(NR);
        let mut panels = vec![[0.0; NR]; count * k];
        for (panel, rows) in panels.chunks_mut(k.max(1)).enumerate() {
            let first = panel * NR;
            let width = NR.min(n - first);
            for (row, out) in rows.iter_mut().enumerate() {
                for (j, value) in out.iter_mut().take(width).enumerate() {
                    *value = at(row, first + j);
                }
            }
        }
        Self { k, n, panels }
    }

    /// Packs the transpose of a weight stored as `n` rows of `k`, the way a
    /// linear layer stores it, so that `x · B` is the layer applied to `x`.
    pub fn from_weight(weight: &[f32], n: usize, k: usize) -> Self {
        Self::from_fn(k, n, |row, col| {
            weight.get(col * k + row).copied().unwrap_or_default()
        })
    }

    pub fn columns(&self) -> usize {
        self.n
    }

    fn panel_count(&self) -> usize {
        self.n.div_ceil(NR)
    }
}

/// `A` of a product, `m` rows by `k` columns, packed in strips.
struct PackedA {
    m: usize,
    k: usize,
    /// For each strip, `k` columns of `MR` values; a short last strip is
    /// padded with zeros.
    strips: Vec<[f32; MR]>,
}

impl PackedA {
    fn pack(a: &[f32], m: usize, k: usize) -> Self {
        let count = m.div_ceil(MR);
        let mut strips = vec![[0.0; MR]; count * k];
        for (strip, columns) in strips.chunks_mut(k.max(1)).enumerate() {
            for i in 0..MR.min(m - strip * MR) {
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

/// One tile: `MR` rows of `NR`, the sum over the steps of `a[i] * b[j]`.
type Tile = [[f32; NR]; MR];

/// The scalar twin of the micro-kernel: the same fused multiply-adds in the
/// same order.
#[cfg_attr(
    all(target_arch = "aarch64", target_feature = "neon"),
    allow(dead_code)
)]
fn micro_scalar(a: &[[f32; MR]], b: &[[f32; NR]]) -> Tile {
    let mut tile = [[0.0f32; NR]; MR];
    for (a, b) in a.iter().zip(b) {
        for (row, a) in tile.iter_mut().zip(a) {
            for (value, b) in row.iter_mut().zip(b) {
                *value = b.mul_add(*a, *value);
            }
        }
    }
    tile
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    #[cfg(not(target_feature = "aes"))]
    use core::arch::aarch64::vgetq_lane_f32;
    use core::arch::aarch64::{float32x4_t, vdupq_n_f32, vfmaq_laneq_f32};
    #[cfg(not(target_feature = "aes"))]
    use core::arch::aarch64::{vcombine_u64, vcreate_u64, vreinterpretq_f32_u64};
    #[cfg(target_feature = "aes")]
    use core::arch::aarch64::{vreinterpretq_f32_p128, vreinterpretq_p128_f32};

    use super::{MR, NR, Tile};

    /// Four values as four lanes. Where the build has the AES extension, as
    /// every Apple target does, the vector is the array's bytes read as one
    /// 128-bit integer, which compiles to a single load. Elsewhere it is
    /// built from two 64-bit halves.
    #[inline]
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon"))]
    fn lanes(a: [f32; 4]) -> float32x4_t {
        #[cfg(target_feature = "aes")]
        {
            let mut bytes = [0u8; 16];
            for (out, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(a) {
                *out = value.to_le_bytes();
            }
            vreinterpretq_f32_p128(u128::from_le_bytes(bytes))
        }
        #[cfg(not(target_feature = "aes"))]
        {
            let lo = u64::from(a[0].to_bits()) | u64::from(a[1].to_bits()) << 32;
            let hi = u64::from(a[2].to_bits()) | u64::from(a[3].to_bits()) << 32;
            vreinterpretq_f32_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
        }
    }

    #[inline]
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon"))]
    fn values(v: float32x4_t) -> [f32; 4] {
        #[cfg(target_feature = "aes")]
        {
            let bytes = vreinterpretq_p128_f32(v).to_le_bytes();
            let mut out = [0.0; 4];
            for (out, bytes) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *out = f32::from_le_bytes(*bytes);
            }
            out
        }
        #[cfg(not(target_feature = "aes"))]
        {
            [
                vgetq_lane_f32::<0>(v),
                vgetq_lane_f32::<1>(v),
                vgetq_lane_f32::<2>(v),
                vgetq_lane_f32::<3>(v),
            ]
        }
    }

    /// Twenty-four accumulators, three per row of the tile; each step loads
    /// two vectors of `a` and three of `b` and does twenty-four fused
    /// multiply-adds.
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon"))]
    pub(super) fn micro(a: &[[f32; MR]], b: &[[f32; NR]]) -> Tile {
        let zero = vdupq_n_f32(0.0);
        let mut acc = [[zero; 3]; MR];
        for (a, b) in a.iter().zip(b) {
            let [a0, a1, a2, a3, a4, a5, a6, a7] = *a;
            let lo = lanes([a0, a1, a2, a3]);
            let hi = lanes([a4, a5, a6, a7]);
            let [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11] = *b;
            let b = [
                lanes([b0, b1, b2, b3]),
                lanes([b4, b5, b6, b7]),
                lanes([b8, b9, b10, b11]),
            ];
            for part in 0..3 {
                acc[0][part] = vfmaq_laneq_f32::<0>(acc[0][part], b[part], lo);
                acc[1][part] = vfmaq_laneq_f32::<1>(acc[1][part], b[part], lo);
                acc[2][part] = vfmaq_laneq_f32::<2>(acc[2][part], b[part], lo);
                acc[3][part] = vfmaq_laneq_f32::<3>(acc[3][part], b[part], lo);
                acc[4][part] = vfmaq_laneq_f32::<0>(acc[4][part], b[part], hi);
                acc[5][part] = vfmaq_laneq_f32::<1>(acc[5][part], b[part], hi);
                acc[6][part] = vfmaq_laneq_f32::<2>(acc[6][part], b[part], hi);
                acc[7][part] = vfmaq_laneq_f32::<3>(acc[7][part], b[part], hi);
            }
        }
        let mut tile = [[0.0f32; NR]; MR];
        for (row, acc) in tile.iter_mut().zip(acc) {
            for (out, part) in row.as_chunks_mut::<4>().0.iter_mut().zip(acc) {
                *out = values(part);
            }
        }
        tile
    }
}

#[inline]
fn micro(a: &[[f32; MR]], b: &[[f32; NR]]) -> Tile {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: the kernel names NEON, and AES only where the build has
        // it. The `cfg` on this block says the whole build has NEON, so the
        // CPU running this has every feature the kernel names.
        #[allow(unsafe_code)]
        unsafe {
            neon::micro(a, b)
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        micro_scalar(a, b)
    }
}

/// Adds `A ·` (panels `first..last` of `B`) to `c`, which is `a.m` rows of
/// `width` columns: the columns those panels cover.
fn multiply_panels(
    a: &PackedA,
    b: &PackedB,
    first: usize,
    last: usize,
    c: &mut [f32],
    width: usize,
) {
    let k = a.k;
    if k == 0 || width == 0 {
        return;
    }
    let strips = a.m.div_ceil(MR);
    let tuning = tuning();
    let mut group = first;
    while group < last {
        let group_end = (group + tuning.panels).min(last);
        let mut step = 0;
        while step < k {
            let steps = tuning.steps.min(k - step);
            for strip in 0..strips {
                let Some(a_part) = a.strips.get(strip * k + step..strip * k + step + steps) else {
                    continue;
                };
                for panel in group..group_end {
                    let Some(b_part) = b.panels.get(panel * k + step..panel * k + step + steps)
                    else {
                        continue;
                    };
                    let tile = micro(a_part, b_part);
                    let column = (panel - first) * NR;
                    let take = NR.min(width - column);
                    for (i, row) in tile.iter().enumerate() {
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

/// `c += a · b` on this thread. `a` is `m` rows of `k`, `c` is `m` rows of
/// `b.columns()`.
pub fn multiply(a: &[f32], m: usize, k: usize, b: &PackedB, c: &mut [f32]) {
    debug_assert_eq!(k, b.k);
    let packed = PackedA::pack(a, m, k);
    multiply_panels(&packed, b, 0, b.panel_count(), c, b.n);
}

/// `c += a · b` across the thread pool.
///
/// A product with few rows and a large `B`, which is a linear layer over a
/// few hundred frames, is split by columns: each thread takes its own
/// panels of `B`, so the weight is read from memory once in all and not
/// once per thread. A product with many rows is split by rows.
pub fn multiply_par(a: &[f32], m: usize, k: usize, b: &PackedB, c: &mut [f32]) {
    debug_assert_eq!(k, b.k);
    let n = b.n;
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let threads = rayon::current_num_threads().max(1);
    if m >= 4 * n {
        let rows = m.div_ceil(threads).next_multiple_of(MR);
        c.par_chunks_mut(rows * n)
            .zip(a.par_chunks(rows * k))
            .for_each(|(c, a)| multiply(a, a.len() / k, k, b, c));
        return;
    }
    let packed = PackedA::pack(a, m, k);
    let panels = b.panel_count();
    let share = panels.div_ceil(threads * tuning().split).max(1);
    let blocks: Vec<(usize, usize, Vec<f32>)> = (0..panels.div_ceil(share))
        .into_par_iter()
        .map(|index| {
            let first = index * share;
            let last = (first + share).min(panels);
            let width = (last * NR).min(n) - first * NR;
            let mut block = vec![0.0; m * width];
            multiply_panels(&packed, b, first, last, &mut block, width);
            (first * NR, width, block)
        })
        .collect();
    c.par_chunks_mut(n).enumerate().for_each(|(row, out)| {
        for (column, width, block) in &blocks {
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

/// `e` to the `x`, without a branch or a call, so a loop of it becomes
/// vector code. The polynomial is the Cephes single-precision one; the
/// answer is within a few units in the last place.
#[inline]
pub fn exp(x: f32) -> f32 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HIGH: f32 = 0.693_359_4;
    const LN2_LOW: f32 = -2.121_944_4e-4;
    let x = x.clamp(-87.0, 88.0);
    let n = (x * LOG2_E).round();
    let r = n.mul_add(-LN2_HIGH, x);
    let r = n.mul_add(-LN2_LOW, r);
    let mut p = 1.987_569_1e-4f32;
    p = p.mul_add(r, 1.398_199_9e-3);
    p = p.mul_add(r, 8.333_452e-3);
    p = p.mul_add(r, 4.166_579_6e-2);
    p = p.mul_add(r, 1.666_666_5e-1);
    p = p.mul_add(r, 0.5);
    let value = (p * r).mul_add(r, r) + 1.0;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    value * scale
}

/// `x / (1 + e^-x)` over every value.
pub fn silu(values: &mut [f32]) {
    values.par_chunks_mut(4096).for_each(|part| {
        for value in part {
            *value /= 1.0 + exp(-*value);
        }
    });
}

/// Zero for every negative value.
pub fn relu(values: &mut [f32]) {
    values.par_chunks_mut(1 << 16).for_each(|part| {
        for value in part {
            *value = value.max(0.0);
        }
    });
}

/// `1 / (1 + e^-x)`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// Each row becomes weights that sum to one.
pub fn softmax_rows(values: &mut [f32], width: usize) {
    for row in values.chunks_mut(width.max(1)) {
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
}

/// Layer norm over each row of `width`: zero mean, unit variance, then the
/// layer's scale and shift.
pub fn layer_norm(input: &[f32], width: usize, weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; input.len()];
    #[allow(clippy::cast_precision_loss)]
    let count = width as f32;
    out.par_chunks_mut(width.max(1))
        .zip(input.par_chunks(width.max(1)))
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
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small repeatable stream of values between -1 and 1.
    fn noise(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let unit = (*seed >> 40) as f32 / (1u64 << 24) as f32;
        unit.mul_add(2.0, -1.0)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn the_neon_kernel_and_its_scalar_twin_agree_to_the_bit() {
        let mut seed = 7;
        for steps in [0, 1, 5, 256] {
            let a: Vec<[f32; MR]> = (0..steps)
                .map(|_| std::array::from_fn(|_| noise(&mut seed)))
                .collect();
            let b: Vec<[f32; NR]> = (0..steps)
                .map(|_| std::array::from_fn(|_| noise(&mut seed)))
                .collect();
            let fast = micro(&a, &b);
            let twin = micro_scalar(&a, &b);
            for (fast, twin) in fast.iter().flatten().zip(twin.iter().flatten()) {
                assert_eq!(fast.to_bits(), twin.to_bits());
            }
        }
    }

    #[test]
    fn the_multiply_matches_the_schoolbook_one_at_every_edge() {
        let mut seed = 11;
        for (m, k, n) in [
            (1, 1, 1),
            (7, 3, 11),
            (8, 12, 12),
            (19, 300, 29),
            (40, 17, 250),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| noise(&mut seed)).collect();
            let weight: Vec<f32> = (0..n * k).map(|_| noise(&mut seed)).collect();
            let b = PackedB::from_weight(&weight, n, k);
            let mut one = vec![0.5; m * n];
            multiply(&a, m, k, &b, &mut one);
            let mut pool = vec![0.5; m * n];
            multiply_par(&a, m, k, &b, &mut pool);
            for row in 0..m {
                for col in 0..n {
                    let mut want = 0.5f64;
                    for step in 0..k {
                        want += f64::from(a[row * k + step]) * f64::from(weight[col * k + step]);
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let want = want as f32;
                    assert!((one[row * n + col] - want).abs() < 1e-3);
                    assert!((pool[row * n + col] - want).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn the_exponential_is_within_a_few_units_of_the_library_one() {
        let mut x = -80.0f32;
        while x < 80.0 {
            let want = x.exp();
            assert!(((exp(x) - want) / want).abs() < 4e-7, "{x}");
            x += 0.037;
        }
    }

    #[test]
    fn a_softmax_row_sums_to_one() {
        let mut values = vec![1.0, 2.0, 3.0, -4.0, 0.0, 9.0];
        softmax_rows(&mut values, 3);
        assert!((values[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((values[3..].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
