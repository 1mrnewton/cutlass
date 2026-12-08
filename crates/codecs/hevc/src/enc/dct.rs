//! Forward transforms, quantization and the decoder's scaling (clause
//! 8.6.2 to 8.6.4) for 8-bit samples.
//!
//! The forward DCT is the transpose of the inverse matrix of equation
//! 8-317, factored into even and odd halves; the decoder's own inverse
//! (`crate::transform::inverse`) reconstructs, so the encoder predicts
//! from exactly what every decoder makes.

use std::sync::OnceLock;

/// `transMatrix` of equation 8-317, `[k][n]`.
fn matrix() -> &'static [[i32; 32]; 32] {
    static MATRIX: OnceLock<[[i32; 32]; 32]> = OnceLock::new();
    MATRIX.get_or_init(|| {
        // Integer cosines of m·π/64, m in 0..=32 (clause 8.6.4.2).
        const COS: [i32; 33] = [
            64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64, 61, 57, 54, 50, 46,
            43, 38, 36, 31, 25, 22, 18, 13, 9, 4, 0,
        ];
        let mut out = [[0i32; 32]; 32];
        for (k, row) in out.iter_mut().enumerate() {
            for (n, cell) in row.iter_mut().enumerate() {
                if k == 0 {
                    *cell = 64;
                    continue;
                }
                let mut a = ((2 * n + 1) * k) % 128;
                let mut sign = 1;
                if a > 64 {
                    a = 128 - a;
                }
                if a > 32 {
                    a = 64 - a;
                    sign = -1;
                }
                *cell = sign * COS[a];
            }
        }
        out
    })
}

/// The odd outputs of an `N`-point DCT from the differences `o` of its
/// mirrored inputs: `out[2i + 1] = Σ M[(2i + 1)·32/N][k]·o[k]`.
#[inline(always)]
fn odd<const H: usize>(m: &[[i32; 32]; 32], o: &[i32; H], out: &mut [i32]) {
    let step = 16 / H;
    for i in 0..H {
        let row = &m[(2 * i + 1) * step];
        let mut sum = 0;
        for k in 0..H {
            sum += row[k] * o[k];
        }
        out[2 * i + 1] = sum;
    }
}

#[inline(always)]
fn split<const N: usize, const H: usize>(x: &[i32]) -> ([i32; H], [i32; H]) {
    let e = std::array::from_fn(|k| x[k] + x[N - 1 - k]);
    let o = std::array::from_fn(|k| x[k] - x[N - 1 - k]);
    (e, o)
}

fn fwd4(m: &[[i32; 32]; 32], x: &[i32], out: &mut [i32]) {
    let (e, o) = split::<4, 2>(x);
    out[0] = 64 * (e[0] + e[1]);
    out[2] = 64 * (e[0] - e[1]);
    odd::<2>(m, &o, out);
}

fn fwd8(m: &[[i32; 32]; 32], x: &[i32], out: &mut [i32]) {
    let (e, o) = split::<8, 4>(x);
    let mut even = [0i32; 4];
    fwd4(m, &e, &mut even);
    for i in 0..4 {
        out[2 * i] = even[i];
    }
    odd::<4>(m, &o, out);
}

fn fwd16(m: &[[i32; 32]; 32], x: &[i32], out: &mut [i32]) {
    let (e, o) = split::<16, 8>(x);
    let mut even = [0i32; 8];
    fwd8(m, &e, &mut even);
    for i in 0..8 {
        out[2 * i] = even[i];
    }
    odd::<8>(m, &o, out);
}

fn fwd32(m: &[[i32; 32]; 32], x: &[i32], out: &mut [i32]) {
    let (e, o) = split::<32, 16>(x);
    let mut even = [0i32; 16];
    fwd16(m, &e, &mut even);
    for i in 0..16 {
        out[2 * i] = even[i];
    }
    odd::<16>(m, &o, out);
}

/// Forward 2-D DCT of an `n`×`n` residual (rows `n` apart) into
/// coefficients of at most 16 bits.
pub fn forward(res: &[i32], log2: u32, out: &mut [i32]) {
    match log2 {
        2 => forward_n::<4>(res, fwd4, out),
        3 => forward_n::<8>(res, fwd8, out),
        4 => forward_n::<16>(res, fwd16, out),
        _ => forward_n::<32>(res, fwd32, out),
    }
}

type Dct1 = fn(&[[i32; 32]; 32], &[i32], &mut [i32]);

#[inline(always)]
fn forward_n<const N: usize>(res: &[i32], dct: Dct1, out: &mut [i32]) {
    let m = matrix();
    let log2 = N.trailing_zeros();
    let shift1 = log2 - 1;
    let shift2 = log2 + 6;
    let mut tmp = [[0i32; N]; N];
    let mut line = [0i32; N];
    // Rows, then columns.
    let add = 1 << (shift1 - 1);
    for (y, row) in res[..N * N].as_chunks::<N>().0.iter().enumerate() {
        dct(m, row, &mut line);
        for k in 0..N {
            // Transposed: column y of row k.
            tmp[k][y] = (line[k] + add) >> shift1;
        }
    }
    let add = 1 << (shift2 - 1);
    for (k, column) in tmp.iter().enumerate() {
        dct(m, column, &mut line);
        for j in 0..N {
            out[j * N + k] = ((line[j] + add) >> shift2).clamp(-32768, 32767);
        }
    }
}

/// `quantScale` by `qP % 6` (HM), the inverse of `levelScale`.
const QUANT_SCALE: [i64; 6] = [26214, 23302, 20560, 18396, 16384, 14564];
const LEVEL_SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];

/// What quantizing one block gave: the levels and, for each, the error
/// of rounding it down, for sign hiding.
pub struct Quant {
    /// Levels as coded, raster order.
    pub levels: [i32; 32 * 32],
    /// Count of non-zero levels.
    pub nonzero: u32,
}

/// The shift and scale of [`quantize`] at `qp` for blocks of `log2`.
fn quant_bits(qp: i32, log2: u32) -> (i64, u32) {
    let qp = qp.clamp(0, 51) as usize;
    let transform_shift = 15 - 8 - log2 as i32;
    let qbits = 14 + (qp / 6) as i32 + transform_shift;
    (QUANT_SCALE[qp % 6], qbits as u32)
}

/// Whether every level of a block whose residual magnitudes sum to `sad`
/// must quantize to zero: no coefficient can exceed what 90, the largest
/// matrix entry, makes of the whole sum in each pass, with each pass's
/// rounding.
pub fn surely_zero(sad: u64, log2: u32, qp: i32, round: i64) -> bool {
    let (scale, qbits) = quant_bits(qp, log2);
    let n = 1u64 << log2;
    let first = ((90 * sad) >> (log2 - 1)) + n;
    let bound = ((90 * first) >> (log2 + 6)) + 1;
    let add = round << (qbits - 9);
    (bound as i64) * scale + add < 1i64 << qbits
}

/// Quantize `coeffs` with a dead zone: `round` is the fraction of a step,
/// in 1/512, added before truncation (171 rounds intra residuals, 85
/// inter ones).
pub fn quantize(coeffs: &[i32], log2: u32, qp: i32, round: i64, out: &mut Quant) {
    let n = 1usize << log2;
    let (scale, qbits) = quant_bits(qp, log2);
    let add = round << (qbits - 9);
    let mut nonzero = 0;
    for (level, &c) in out.levels[..n * n].iter_mut().zip(&coeffs[..n * n]) {
        let a = i64::from(c.unsigned_abs()) * scale;
        let q = ((a + add) >> qbits).min(32767) as i32;
        nonzero += u32::from(q != 0);
        *level = if c < 0 { -q } else { q };
    }
    out.nonzero = nonzero;
}

/// The scaled coefficients a decoder makes of `levels` (clause 8.6.3,
/// flat scaling), and the largest column and row holding one.
pub fn dequantize(levels: &[i32], log2: u32, qp: i32, out: &mut [i32]) -> (usize, usize) {
    let n = 1usize << log2;
    let qp = qp.clamp(0, 51) as usize;
    let bd_shift = 8 + log2 - 5;
    let factor = (16 * LEVEL_SCALE[qp % 6]) << (qp / 6);
    let add = 1i64 << (bd_shift - 1);
    let (mut max_x, mut max_y) = (0, 0);
    for y in 0..n {
        for x in 0..n {
            let l = levels[y * n + x];
            if l == 0 {
                out[y * n + x] = 0;
                continue;
            }
            let v = ((i64::from(l) * factor + add) >> bd_shift).clamp(-32768, 32767);
            out[y * n + x] = v as i32;
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    (max_x, max_y)
}

/// The residual a decoder reconstructs from `levels`.
pub fn reconstruct(levels: &[i32], log2: u32, qp: i32, residual: &mut [i32]) {
    let n = 1usize << log2;
    let mut scaled = [0i32; 32 * 32];
    let (max_x, max_y) = dequantize(levels, log2, qp, &mut scaled);
    if let Some(flat) =
        crate::transform::inverse(&scaled[..n * n], residual, log2, false, 8, max_x, max_y)
    {
        residual[..n * n].fill(flat);
    }
}

#[cfg(test)]
mod tests {
    use super::{Quant, forward, quantize, reconstruct, surely_zero};

    fn lcg(seed: &mut u64) -> i32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 40) as i32
    }

    /// At QP 4 a step is one sample's worth: the round trip lands within a
    /// couple of levels of every sample.
    #[test]
    fn fine_quantization_round_trips() {
        let mut seed = 3;
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            let res: Vec<i32> = (0..n * n).map(|_| lcg(&mut seed) % 255 - 127).collect();
            let mut coeffs = vec![0i32; n * n];
            forward(&res, log2, &mut coeffs);
            let mut q = Quant {
                levels: [0; 1024],
                nonzero: 0,
            };
            quantize(&coeffs, log2, 4, 256, &mut q);
            let mut back = vec![0i32; n * n];
            reconstruct(&q.levels, log2, 4, &mut back);
            let worst = res
                .iter()
                .zip(&back)
                .map(|(a, b)| (a - b).abs())
                .max()
                .unwrap();
            assert!(worst <= 2, "log2 {log2}: off by {worst}");
        }
    }

    #[test]
    fn a_flat_block_is_dc_only() {
        let res = vec![10i32; 64];
        let mut coeffs = vec![0i32; 64];
        forward(&res, 3, &mut coeffs);
        assert!(coeffs[0] > 0);
        assert!(coeffs[1..].iter().all(|&c| c == 0));
    }

    /// A block the bound calls zero quantizes to zero, whatever its shape.
    #[test]
    fn the_zero_bound_never_drops_a_level() {
        let mut seed = 5u64;
        let mut quant = Quant {
            levels: [0; 1024],
            nonzero: 0,
        };
        let mut hits = 0;
        for round in 0..4000 {
            let log2 = 2 + (round % 4) as u32;
            let n = 1usize << log2;
            let qp = lcg(&mut seed).rem_euclid(52);
            let spread = 1 + lcg(&mut seed).rem_euclid(1 << (round % 9));
            let res: Vec<i32> = (0..n * n)
                .map(|_| {
                    if lcg(&mut seed) % 4 == 0 {
                        lcg(&mut seed) % spread
                    } else {
                        0
                    }
                })
                .collect();
            let sad: u64 = res.iter().map(|v| u64::from(v.unsigned_abs())).sum();
            let r = if round % 2 == 0 { 171 } else { 85 };
            if surely_zero(sad, log2, qp, r) {
                hits += 1;
                let mut coeffs = [0i32; 1024];
                forward(&res, log2, &mut coeffs);
                quantize(&coeffs, log2, qp, r, &mut quant);
                assert_eq!(quant.nonzero, 0, "log2 {log2} qp {qp} sad {sad}");
            }
        }
        assert!(hits > 100, "{hits}");
    }
}
