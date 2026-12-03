//! The 8-bit matrix multiply: weights and inputs as signed bytes, summed
//! with the dot-product instruction.
//!
//! A weight is turned to bytes once, when it is loaded: each output column
//! is divided by its own largest value so it fills -127 to 127, and that
//! divisor is kept as the column's scale. An input is turned to bytes on
//! every call, each row by its own largest value. The product of two byte
//! rows is exact in 32-bit integers; the answer is that sum times the row's
//! scale times the column's scale.
//!
//! The layout is the float multiply's, with the inner steps taken four at a
//! time: one `sdot` adds four products to each of four sums, so a tile of
//! 8 by 12 takes 24 instructions for four steps where the float kernel
//! takes 24 for one.
//!
//! The NEON kernel follows the rule of `crates/simd`: a safe
//! `#[target_feature]` function over fixed-size arrays with a scalar twin.
//! Integer sums have one answer, so the two agree exactly. The one `unsafe`
//! is the call into it, after a run-time check that the CPU has the
//! dot-product instructions; a CPU without them runs the twin.

use rayon::prelude::*;

use super::kernels::{MR, NR, tuning};

/// Inner steps one instruction covers.
const GROUP: usize = 4;
/// The bytes of one group for a strip of `A`: `MR` rows of four.
const A_BYTES: usize = MR * GROUP;
/// The bytes of one group for a panel of `B`: `NR` columns of four.
const B_BYTES: usize = NR * GROUP;

/// The largest value of `values` over 127, or one for a row of zeros.
fn scale_of(values: &[f32]) -> f32 {
    let top = values
        .iter()
        .fold(0.0f32, |top, value| top.max(value.abs()));
    if top > 0.0 { top / 127.0 } else { 1.0 }
}

#[inline]
fn to_byte(value: f32, inverse: f32) -> i8 {
    #[allow(clippy::cast_possible_truncation)]
    let byte = (value * inverse).round().clamp(-127.0, 127.0) as i8;
    byte
}

/// `B` of a product `A · B` in bytes, `k` rows by `n` columns, in panels.
pub struct PackedB8 {
    k: usize,
    n: usize,
    /// For each panel, one entry per group of four inner steps; in each,
    /// column `j`'s four bytes are at `j * 4`.
    panels: Vec<[i8; B_BYTES]>,
    /// What one unit of each column's bytes is worth.
    scales: Vec<f32>,
}

impl PackedB8 {
    /// Packs the transpose of a weight stored as `n` rows of `k`, the way a
    /// linear layer stores it.
    pub fn from_weight(weight: &[f32], n: usize, k: usize) -> Self {
        let groups = k.div_ceil(GROUP);
        let scales: Vec<f32> = weight.chunks(k.max(1)).take(n).map(scale_of).collect();
        let mut panels = vec![[0i8; B_BYTES]; n.div_ceil(NR) * groups];
        panels
            .par_chunks_mut(groups.max(1))
            .enumerate()
            .for_each(|(panel, entries)| {
                for j in 0..NR.min(n - panel * NR) {
                    let column = panel * NR + j;
                    let (Some(row), Some(scale)) =
                        (weight.get(column * k..(column + 1) * k), scales.get(column))
                    else {
                        continue;
                    };
                    let inverse = scale.recip();
                    for (step, value) in row.iter().enumerate() {
                        if let Some(entry) = entries.get_mut(step / GROUP) {
                            entry[j * GROUP + step % GROUP] = to_byte(*value, inverse);
                        }
                    }
                }
            });
        Self {
            k,
            n,
            panels,
            scales,
        }
    }

    pub fn columns(&self) -> usize {
        self.n
    }
}

/// `A` of a product in bytes, in strips, with each row's scale.
struct PackedA8 {
    m: usize,
    groups: usize,
    /// For each strip, `groups` entries; in each, row `i`'s four bytes are
    /// at `i * 4`.
    strips: Vec<[i8; A_BYTES]>,
    scales: Vec<f32>,
}

impl PackedA8 {
    fn pack(a: &[f32], m: usize, k: usize) -> Self {
        let groups = k.div_ceil(GROUP);
        let scales: Vec<f32> = a.chunks(k.max(1)).take(m).map(scale_of).collect();
        let mut strips = vec![[0i8; A_BYTES]; m.div_ceil(MR) * groups];
        for (strip, entries) in strips.chunks_mut(groups.max(1)).enumerate() {
            for i in 0..MR.min(m - strip * MR) {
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

/// One tile of exact sums.
type Tile = [[i32; NR]; MR];

/// The scalar twin of the micro-kernel.
fn micro_scalar(a: &[[i8; A_BYTES]], b: &[[i8; B_BYTES]]) -> Tile {
    let mut tile = [[0i32; NR]; MR];
    for (a, b) in a.iter().zip(b) {
        for (row, a) in tile.iter_mut().zip(a.as_chunks::<GROUP>().0) {
            for (sum, b) in row.iter_mut().zip(b.as_chunks::<GROUP>().0) {
                for (a, b) in a.iter().zip(b) {
                    *sum += i32::from(*a) * i32::from(*b);
                }
            }
        }
    }
    tile
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        int8x16_t, int32x4_t, vcombine_u64, vcreate_u64, vdotq_laneq_s32, vdupq_n_s32,
        vgetq_lane_s32, vreinterpretq_s8_u64,
    };

    use super::{A_BYTES, B_BYTES, MR, NR, Tile};

    /// Sixteen bytes as sixteen lanes. The compiler makes this a load.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    fn bytes(a: [i8; 16]) -> int8x16_t {
        let [
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
        ] = a.map(i8::cast_unsigned);
        let lo = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
        let hi = u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]);
        vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    fn values(v: int32x4_t) -> [i32; 4] {
        [
            vgetq_lane_s32::<0>(v),
            vgetq_lane_s32::<1>(v),
            vgetq_lane_s32::<2>(v),
            vgetq_lane_s32::<3>(v),
        ]
    }

    /// Twenty-four sums of four, three per row of the tile; each entry
    /// loads two vectors of `a` and three of `b` and does twenty-four
    /// dot-product instructions.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) fn micro(a: &[[i8; A_BYTES]], b: &[[i8; B_BYTES]]) -> Tile {
        let zero = vdupq_n_s32(0);
        let mut acc = [[zero; 3]; MR];
        for (a, b) in a.iter().zip(b) {
            let ([lo, hi], _) = a.as_chunks::<16>() else {
                continue;
            };
            let ([b0, b1, b2], _) = b.as_chunks::<16>() else {
                continue;
            };
            let (lo, hi) = (bytes(*lo), bytes(*hi));
            let b = [bytes(*b0), bytes(*b1), bytes(*b2)];
            for part in 0..3 {
                acc[0][part] = vdotq_laneq_s32::<0>(acc[0][part], b[part], lo);
                acc[1][part] = vdotq_laneq_s32::<1>(acc[1][part], b[part], lo);
                acc[2][part] = vdotq_laneq_s32::<2>(acc[2][part], b[part], lo);
                acc[3][part] = vdotq_laneq_s32::<3>(acc[3][part], b[part], lo);
                acc[4][part] = vdotq_laneq_s32::<0>(acc[4][part], b[part], hi);
                acc[5][part] = vdotq_laneq_s32::<1>(acc[5][part], b[part], hi);
                acc[6][part] = vdotq_laneq_s32::<2>(acc[6][part], b[part], hi);
                acc[7][part] = vdotq_laneq_s32::<3>(acc[7][part], b[part], hi);
            }
        }
        let mut tile = [[0i32; NR]; MR];
        for (row, acc) in tile.iter_mut().zip(acc) {
            for (out, part) in row.as_chunks_mut::<4>().0.iter_mut().zip(acc) {
                *out = values(part);
            }
        }
        tile
    }
}

/// Whether this CPU has the dot-product instructions.
pub fn has_dot_product() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[inline]
fn micro(a: &[[i8; A_BYTES]], b: &[[i8; B_BYTES]]) -> Tile {
    #[cfg(target_arch = "aarch64")]
    if has_dot_product() {
        // SAFETY: the kernel names NEON and the dot-product extension. NEON
        // is part of every 64-bit ARM target, and the check on the line
        // above read from the CPU that it has the dot-product instructions.
        #[allow(unsafe_code)]
        return unsafe { neon::micro(a, b) };
    }
    micro_scalar(a, b)
}

/// Adds `A ·` (panels `first..last` of `B`) to `c`, which is `a.m` rows of
/// `width` columns: the columns those panels cover.
fn multiply_panels(
    a: &PackedA8,
    b: &PackedB8,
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
    let tuning = tuning();
    let mut block = first;
    while block < last {
        let block_end = (block + tuning.panels).min(last);
        let mut step = 0;
        while step < groups {
            let steps = tuning.steps.min(groups - step);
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
                    let tile = micro(a_part, b_part);
                    let column = (panel - first) * NR;
                    let take = NR.min(width - column);
                    let scales = b.scales.get(panel * NR..).unwrap_or_default();
                    for (i, row) in tile.iter().enumerate() {
                        let line = strip * MR + i;
                        let at = line * width + column;
                        let (Some(out), Some(row_scale)) =
                            (c.get_mut(at..at + take), a.scales.get(line))
                        else {
                            continue;
                        };
                        for ((out, sum), scale) in out.iter_mut().zip(row).zip(scales) {
                            #[allow(clippy::cast_precision_loss)]
                            let sum = *sum as f32;
                            *out = (sum * row_scale).mul_add(*scale, *out);
                        }
                    }
                }
            }
            step += steps;
        }
        block = block_end;
    }
}

/// `c += a · b` across the thread pool, split the way the float multiply
/// is: by columns for a few rows against a large weight, by rows otherwise.
pub fn multiply_par(a: &[f32], m: usize, k: usize, b: &PackedB8, c: &mut [f32]) {
    debug_assert_eq!(k, b.k);
    let n = b.n;
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let threads = rayon::current_num_threads().max(1);
    let panels = n.div_ceil(NR);
    if m >= 4 * n {
        let rows = m.div_ceil(threads * tuning().split).next_multiple_of(MR);
        c.par_chunks_mut(rows * n)
            .zip(a.par_chunks(rows * k))
            .for_each(|(c, a)| {
                let packed = PackedA8::pack(a, a.len() / k, k);
                multiply_panels(&packed, b, 0, panels, c, n);
            });
        return;
    }
    let packed = PackedA8::pack(a, m, k);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let unit = (*seed >> 40) as f32 / (1u64 << 24) as f32;
        unit.mul_add(2.0, -1.0)
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_kernel_and_its_scalar_twin_agree_exactly() {
        if !has_dot_product() {
            return;
        }
        let mut seed = 3;
        let byte = |seed: &mut u64| to_byte(noise(seed), 127.0);
        for steps in [0, 1, 7, 256] {
            let a: Vec<[i8; A_BYTES]> = (0..steps)
                .map(|_| std::array::from_fn(|_| byte(&mut seed)))
                .collect();
            let b: Vec<[i8; B_BYTES]> = (0..steps)
                .map(|_| std::array::from_fn(|_| byte(&mut seed)))
                .collect();
            assert_eq!(micro(&a, &b), micro_scalar(&a, &b));
        }
    }

    #[test]
    fn the_byte_multiply_is_close_to_the_exact_one_at_every_edge() {
        let mut seed = 5;
        for (m, k, n) in [
            (1, 1, 1),
            (7, 3, 11),
            (9, 13, 12),
            (19, 300, 29),
            (120, 17, 25),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| noise(&mut seed)).collect();
            let weight: Vec<f32> = (0..n * k).map(|_| noise(&mut seed)).collect();
            let b = PackedB8::from_weight(&weight, n, k);
            let mut got = vec![0.25; m * n];
            multiply_par(&a, m, k, &b, &mut got);
            for row in 0..m {
                for col in 0..n {
                    let mut want = 0.25f64;
                    for step in 0..k {
                        want += f64::from(a[row * k + step]) * f64::from(weight[col * k + step]);
                    }
                    // Each factor is off by at most half a unit of 1/127.
                    #[allow(clippy::cast_precision_loss)]
                    let slack = 0.01 * (k as f64).sqrt() + 0.01;
                    assert!((f64::from(got[row * n + col]) - want).abs() < slack);
                }
            }
        }
    }
}
