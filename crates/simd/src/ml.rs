//! The matrix multiply's inner kernels for `cutlass-ml`: one tile of a
//! product, in 32-bit floats and in signed bytes.
//!
//! A packed multiply walks a strip of `A` ([`MR`] rows) and a panel of `B`
//! ([`NR`] columns) front to back and keeps an `MR` by `NR` tile of the
//! answer in registers. These are that step. The packing, the blocking and
//! the threads are safe code in `cutlass-ml`.
//!
//! [`tile`] is the float one: per inner step, one fused multiply-add for
//! each of the 96 values of the tile. Its scalar twin does the same fused
//! operations in the same order, so the two agree to the bit. On aarch64
//! that is 24 instructions of four values. On x86-64 it is 12 of eight
//! values, one per column of the tile, and needs AVX2 and FMA: the CPU is
//! asked first, and one without them runs the twin.
//!
//! [`tile8`] is the byte one. Both sides are signed bytes in -127..=127
//! and the sums are exact 32-bit integers, so there is one right answer
//! and the kernel and its twin agree exactly. On aarch64 it uses the dot
//! product instruction: 24 of them cover four inner steps. That extension
//! is not part of the 64-bit ARM baseline, so [`crate::av1::cpu::dotprod`]
//! is asked first, and a CPU without it runs the twin. On x86-64 it needs
//! AVX2, asked through [`crate::av1::cpu::avx2`]. AVX2 has no signed dot
//! product, so the kernel moves the sign of each byte of `A` onto the
//! byte of `B` it meets and multiplies magnitudes by signed bytes. That
//! is exact only while no byte is -128, which is why the range stops at
//! -127.

use crate::av1::cpu;

/// Rows in a tile.
pub const MR: usize = 8;
/// Columns in a tile.
pub const NR: usize = 12;
/// Inner steps one entry of the byte kernel covers.
pub const GROUP: usize = 4;
/// The bytes of one entry of a byte strip of `A`: row `i`'s four steps are
/// at `i * GROUP`.
pub const A_BYTES: usize = MR * GROUP;
/// The bytes of one entry of a byte panel of `B`: column `j`'s four steps
/// are at `j * GROUP`.
pub const B_BYTES: usize = NR * GROUP;

/// A tile of a float product.
pub type Tile = [[f32; NR]; MR];
/// A tile of a byte product: exact sums.
pub type Tile8 = [[i32; NR]; MR];
/// One row of a byte product: exact sums.
pub type Row8 = [i32; NR];

/// The sum over the steps of `a[step][i] * b[step][j]`, for every row `i`
/// and column `j`. The shorter of `a` and `b` ends the sum.
#[must_use]
#[inline]
pub fn tile(a: &[[f32; MR]], b: &[[f32; NR]]) -> Tile {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: the kernel names NEON, and AES only where the build has
        // it. The `cfg` on this block says the whole build has NEON.
        #[allow(unsafe_code)]
        unsafe {
            neon::tile(a, b)
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(target_arch = "x86_64")]
        if avx2_fma() {
            // SAFETY: `avx2_fma` asked the CPU at run time for AVX2 and
            // FMA, the two features the kernel names.
            #[allow(unsafe_code)]
            return unsafe { avx2::tile(a, b) };
        }
        tile_scalar(a, b)
    }
}

/// Whether the float kernel for x86-64 runs: [`cpu::avx2`], which honours
/// [`cpu::force_scalar`], and FMA, which that check does not cover. The
/// standard library asks the CPU once and keeps the answer.
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_fma() -> bool {
    cpu::avx2() && std::arch::is_x86_feature_detected!("fma")
}

/// The sum over the entries and their four steps of
/// `a[entry][i * 4 + s] * b[entry][j * 4 + s]`, for every row `i` and
/// column `j`. Exact while no sum leaves 32 bits: with bytes in
/// -127..=127 that is more than 130,000 steps.
///
/// No byte may be -128. The AVX2 kernel relies on it: with a -128 on
/// either side it can give a different answer from the twin.
#[must_use]
#[inline]
pub fn tile8(a: &[[i8; A_BYTES]], b: &[[i8; B_BYTES]]) -> Tile8 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if cpu::dotprod() {
        // SAFETY: `cpu::dotprod` is the build's or the CPU's word that
        // NEON and the dot product extension are there, and the kernel
        // names AES only where the build has it too.
        #[allow(unsafe_code)]
        return unsafe { neon::tile8(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if cpu::avx2() {
        // SAFETY: `cpu::avx2` asked the CPU at run time for AVX2, the one
        // feature the kernel names.
        #[allow(unsafe_code)]
        return unsafe { avx2::tile8(a, b) };
    }
    tile8_scalar(a, b)
}

/// The sum over the entries and their four steps of
/// `a[entry][s] * b[entry][j * 4 + s]`, for every column `j`: [`tile8`]
/// for one row, with a quarter of the instructions per entry it gives
/// each row. Exact on the same terms. On aarch64 it uses the dot product
/// instruction, three per entry; elsewhere it is its twin, so a caller
/// asks [`row8_accelerated`] whether it is worth using over [`tile8`].
#[must_use]
#[inline]
pub fn row8(a: &[[i8; GROUP]], b: &[[i8; B_BYTES]]) -> Row8 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if cpu::dotprod() {
        // SAFETY: `cpu::dotprod` is the build's or the CPU's word that
        // NEON and the dot product extension are there, and the kernel
        // names AES only where the build has it too.
        #[allow(unsafe_code)]
        return unsafe { neon::row8(a, b) };
    }
    row8_scalar(a, b)
}

/// Whether [`row8`] runs on vector instructions on this CPU.
#[must_use]
pub fn row8_accelerated() -> bool {
    cfg!(all(target_arch = "aarch64", target_feature = "neon")) && cpu::dotprod()
}

/// The twin of the one-row byte kernel, written from the definition.
fn row8_scalar(a: &[[i8; GROUP]], b: &[[i8; B_BYTES]]) -> Row8 {
    let mut row = [0i32; NR];
    for (a, b) in a.iter().zip(b) {
        for (sum, b) in row.iter_mut().zip(b.as_chunks::<GROUP>().0) {
            for (a, b) in a.iter().zip(b) {
                *sum = sum.wrapping_add(i32::from(*a) * i32::from(*b));
            }
        }
    }
    row
}

/// Whether [`tile8`] runs on vector instructions on this CPU.
#[must_use]
pub fn tile8_accelerated() -> bool {
    cpu::dotprod() || cpu::avx2()
}

/// The twin of the float kernel: the same fused multiply-adds in the same
/// order.
#[cfg_attr(
    all(target_arch = "aarch64", target_feature = "neon"),
    allow(dead_code)
)]
fn tile_scalar(a: &[[f32; MR]], b: &[[f32; NR]]) -> Tile {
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

/// The twin of the byte kernel, written from the definition.
fn tile8_scalar(a: &[[i8; A_BYTES]], b: &[[i8; B_BYTES]]) -> Tile8 {
    let mut tile = [[0i32; NR]; MR];
    for (a, b) in a.iter().zip(b) {
        for (row, a) in tile.iter_mut().zip(a.as_chunks::<GROUP>().0) {
            for (sum, b) in row.iter_mut().zip(b.as_chunks::<GROUP>().0) {
                for (a, b) in a.iter().zip(b) {
                    *sum = sum.wrapping_add(i32::from(*a) * i32::from(*b));
                }
            }
        }
    }
    tile
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use core::arch::aarch64::{
        float32x4_t, int8x16_t, int32x4_t, vaddq_s32, vdotq_laneq_s32, vdotq_s32, vdupq_n_f32,
        vdupq_n_s32, vfmaq_laneq_f32, vreinterpretq_s8_s32,
    };
    #[cfg(not(target_feature = "aes"))]
    use core::arch::aarch64::{
        vcombine_u64, vcreate_u64, vgetq_lane_f32, vgetq_lane_s32, vreinterpretq_f32_u64,
        vreinterpretq_s8_u64,
    };
    #[cfg(target_feature = "aes")]
    use core::arch::aarch64::{
        vreinterpretq_f32_p128, vreinterpretq_p128_f32, vreinterpretq_p128_s32,
        vreinterpretq_s8_p128,
    };

    use super::{A_BYTES, B_BYTES, GROUP, MR, NR, Row8, Tile, Tile8};

    /// Four values as four lanes. Where the build has the AES extension, as
    /// every Apple target does, the vector is the array's bytes read as one
    /// 128-bit integer, which compiles to a single load. Elsewhere it is
    /// built from two 64-bit halves.
    #[inline]
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon"))]
    fn f32x4(a: [f32; 4]) -> float32x4_t {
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
    fn f32s(v: float32x4_t) -> [f32; 4] {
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

    /// Sixteen bytes as sixteen lanes.
    #[inline]
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon"))]
    fn i8x16(a: [i8; 16]) -> int8x16_t {
        let a = a.map(i8::cast_unsigned);
        #[cfg(target_feature = "aes")]
        {
            vreinterpretq_s8_p128(u128::from_le_bytes(a))
        }
        #[cfg(not(target_feature = "aes"))]
        {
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
            ] = a;
            let lo = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
            let hi = u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]);
            vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
        }
    }

    #[inline]
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon"))]
    fn i32s(v: int32x4_t) -> [i32; 4] {
        #[cfg(target_feature = "aes")]
        {
            let bytes = vreinterpretq_p128_s32(v).to_le_bytes();
            let mut out = [0; 4];
            for (out, bytes) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *out = i32::from_le_bytes(*bytes);
            }
            out
        }
        #[cfg(not(target_feature = "aes"))]
        {
            [
                vgetq_lane_s32::<0>(v),
                vgetq_lane_s32::<1>(v),
                vgetq_lane_s32::<2>(v),
                vgetq_lane_s32::<3>(v),
            ]
        }
    }

    /// Twenty-four accumulators, three per row of the tile; each step loads
    /// two vectors of `a` and three of `b` and does twenty-four fused
    /// multiply-adds.
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon"))]
    pub(super) fn tile(a: &[[f32; MR]], b: &[[f32; NR]]) -> Tile {
        let zero = vdupq_n_f32(0.0);
        let mut acc = [[zero; 3]; MR];
        for (a, b) in a.iter().zip(b) {
            let [a0, a1, a2, a3, a4, a5, a6, a7] = *a;
            let lo = f32x4([a0, a1, a2, a3]);
            let hi = f32x4([a4, a5, a6, a7]);
            let [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11] = *b;
            let b = [
                f32x4([b0, b1, b2, b3]),
                f32x4([b4, b5, b6, b7]),
                f32x4([b8, b9, b10, b11]),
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
                *out = f32s(part);
            }
        }
        tile
    }

    /// Twenty-four sums of four, three per row of the tile; each entry
    /// loads two vectors of `a` and three of `b` and does twenty-four
    /// dot product instructions.
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,dotprod,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon,dotprod"))]
    pub(super) fn tile8(a: &[[i8; A_BYTES]], b: &[[i8; B_BYTES]]) -> Tile8 {
        let zero = vdupq_n_s32(0);
        let mut acc = [[zero; 3]; MR];
        for (a, b) in a.iter().zip(b) {
            let ([lo, hi], _) = a.as_chunks::<16>() else {
                continue;
            };
            let ([b0, b1, b2], _) = b.as_chunks::<16>() else {
                continue;
            };
            let (lo, hi) = (i8x16(*lo), i8x16(*hi));
            let b = [i8x16(*b0), i8x16(*b1), i8x16(*b2)];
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
                *out = i32s(part);
            }
        }
        tile
    }

    /// Three sums of four columns, twice over so that two entries are in
    /// flight; each entry spreads its four bytes of `a` over a vector and
    /// does three dot product instructions.
    #[cfg_attr(target_feature = "aes", target_feature(enable = "neon,dotprod,aes"))]
    #[cfg_attr(not(target_feature = "aes"), target_feature(enable = "neon,dotprod"))]
    pub(super) fn row8(a: &[[i8; GROUP]], b: &[[i8; B_BYTES]]) -> Row8 {
        let zero = vdupq_n_s32(0);
        let mut even = [zero; 3];
        let mut odd = [zero; 3];
        let spread = |a: [i8; GROUP]| {
            vreinterpretq_s8_s32(vdupq_n_s32(i32::from_le_bytes(a.map(i8::cast_unsigned))))
        };
        let parts = |b: &[i8; B_BYTES]| {
            let ([b0, b1, b2], _) = b.as_chunks::<16>() else {
                return [vreinterpretq_s8_s32(zero); 3];
            };
            [i8x16(*b0), i8x16(*b1), i8x16(*b2)]
        };
        let steps = a.len().min(b.len());
        let (a_pairs, a_rest) = a.get(..steps).unwrap_or_default().as_chunks::<2>();
        let (b_pairs, b_rest) = b.get(..steps).unwrap_or_default().as_chunks::<2>();
        for ([a0, a1], [b0, b1]) in a_pairs.iter().zip(b_pairs) {
            let (a0, a1) = (spread(*a0), spread(*a1));
            let (b0, b1) = (parts(b0), parts(b1));
            for part in 0..3 {
                even[part] = vdotq_s32(even[part], b0[part], a0);
                odd[part] = vdotq_s32(odd[part], b1[part], a1);
            }
        }
        for (a, b) in a_rest.iter().zip(b_rest) {
            let (a, b) = (spread(*a), parts(b));
            for part in 0..3 {
                even[part] = vdotq_s32(even[part], b[part], a);
            }
        }
        let mut row = [0i32; NR];
        for ((out, even), odd) in row.as_chunks_mut::<4>().0.iter_mut().zip(even).zip(odd) {
            *out = i32s(vaddq_s32(even, odd));
        }
        row
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::{
        __m256, __m256i, _mm256_abs_epi8, _mm256_add_epi32, _mm256_castps_si256,
        _mm256_castsi256_ps, _mm256_fmadd_ps, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_setzero_si256, _mm256_sign_epi8,
    };

    use super::{A_BYTES, B_BYTES, GROUP, MR, NR, Tile, Tile8};
    use crate::av1::cpu::x86::{ld256, st256};

    /// Eight values as eight lanes: the array's bytes as one vector.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn f32x8(a: &[f32; MR]) -> __m256 {
        let mut bytes = [0u8; 32];
        for (out, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(a) {
            *out = value.to_le_bytes();
        }
        _mm256_castsi256_ps(ld256(&bytes))
    }

    /// Thirty-two bytes as thirty-two lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn i8x32(a: &[i8; A_BYTES]) -> __m256i {
        let mut bytes = [0u8; 32];
        for (out, value) in bytes.iter_mut().zip(a) {
            *out = value.cast_unsigned();
        }
        ld256(&bytes)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn f32s(v: __m256) -> [f32; MR] {
        let mut bytes = [0u8; 32];
        st256(&mut bytes, _mm256_castps_si256(v));
        let mut out = [0.0; MR];
        for (out, bytes) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *out = f32::from_le_bytes(*bytes);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn i32s(v: __m256i) -> [i32; MR] {
        let mut bytes = [0u8; 32];
        st256(&mut bytes, v);
        let mut out = [0; MR];
        for (out, bytes) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *out = i32::from_le_bytes(*bytes);
        }
        out
    }

    /// Twelve accumulators, one per column of the tile, each holding that
    /// column's eight rows. Each step loads the eight values of `a` once
    /// and, per column, spreads one value of `b` over a vector and does
    /// one fused multiply-add: fourteen registers in all, so nothing
    /// spills.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn tile(a: &[[f32; MR]], b: &[[f32; NR]]) -> Tile {
        let mut acc = [_mm256_setzero_ps(); NR];
        for (a, b) in a.iter().zip(b) {
            let a = f32x8(a);
            for (acc, b) in acc.iter_mut().zip(b) {
                *acc = _mm256_fmadd_ps(_mm256_set1_ps(*b), a, *acc);
            }
        }
        let mut tile = [[0.0f32; NR]; MR];
        for (j, acc) in acc.into_iter().enumerate() {
            for (row, value) in tile.iter_mut().zip(f32s(acc)) {
                row[j] = value;
            }
        }
        tile
    }

    /// Twelve accumulators, one per column of the tile, each holding that
    /// column's eight rows. Each entry loads the 32 bytes of `a` once and
    /// takes their magnitudes. Per column it spreads the column's four
    /// bytes of `b` over a vector, gives each the sign of the byte of `a`
    /// it meets, multiplies magnitudes by those signed bytes into sums of
    /// two, and widens the pairs to one 32-bit sum of four per row.
    ///
    /// Exact for bytes in -127..=127: a sum of two is at most
    /// 2 * 127 * 127 = 32,258, inside 16 bits, so the multiply never
    /// saturates. A -128 in `b` would keep its sign when it should lose
    /// it, and two in `a` can saturate.
    #[target_feature(enable = "avx2")]
    pub(super) fn tile8(a: &[[i8; A_BYTES]], b: &[[i8; B_BYTES]]) -> Tile8 {
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_si256(); NR];
        for (a, b) in a.iter().zip(b) {
            let a = i8x32(a);
            let size = _mm256_abs_epi8(a);
            for (acc, b) in acc.iter_mut().zip(b.as_chunks::<GROUP>().0) {
                let [b0, b1, b2, b3] = *b;
                let b = i32::from_le_bytes([
                    b0.cast_unsigned(),
                    b1.cast_unsigned(),
                    b2.cast_unsigned(),
                    b3.cast_unsigned(),
                ]);
                let b = _mm256_set1_epi32(b);
                let pairs = _mm256_maddubs_epi16(size, _mm256_sign_epi8(b, a));
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, ones));
            }
        }
        let mut tile = [[0i32; NR]; MR];
        for (j, acc) in acc.into_iter().enumerate() {
            for (row, sum) in tile.iter_mut().zip(i32s(acc)) {
                row[j] = sum;
            }
        }
        tile
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        fn float(&mut self) -> f32 {
            (self.next() % 20_001) as f32 / 10_000.0 - 1.0
        }

        fn byte(&mut self) -> i8 {
            i8::try_from(self.next() % 255).map_or(0, |v| v.wrapping_sub(127))
        }
    }

    #[test]
    fn the_float_kernel_and_its_twin_agree_to_the_bit() {
        let mut noise = Noise(1);
        for steps in [0, 1, 5, 256, 1024] {
            let a: Vec<[f32; MR]> = (0..steps)
                .map(|_| std::array::from_fn(|_| noise.float()))
                .collect();
            let b: Vec<[f32; NR]> = (0..steps)
                .map(|_| std::array::from_fn(|_| noise.float()))
                .collect();
            let (got, want) = (tile(&a, &b), tile_scalar(&a, &b));
            for (got, want) in got.iter().flatten().zip(want.iter().flatten()) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn the_float_kernel_is_the_sum_of_products() {
        let a = [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; 3];
        let b = [std::array::from_fn(|j| j as f32); 3];
        let got = tile(&a, &b);
        for (i, row) in got.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                assert_eq!(*value, 3.0 * (i + 1) as f32 * j as f32);
            }
        }
    }

    #[test]
    fn the_byte_kernel_and_its_twin_agree_exactly() {
        let mut noise = Noise(2);
        for steps in [0, 1, 5, 256, 1024] {
            let a: Vec<[i8; A_BYTES]> = (0..steps)
                .map(|_| std::array::from_fn(|_| noise.byte()))
                .collect();
            let b: Vec<[i8; B_BYTES]> = (0..steps)
                .map(|_| std::array::from_fn(|_| noise.byte()))
                .collect();
            assert_eq!(tile8(&a, &b), tile8_scalar(&a, &b));
        }
    }

    #[test]
    fn the_byte_kernel_holds_the_largest_products() {
        // Every byte at an end of the range, for 4,096 steps: the sums are
        // 4,096 * 127 * 127 with either sign, far inside 32 bits.
        let a = vec![[-127i8; A_BYTES]; 1024];
        let mut b = vec![[127i8; B_BYTES]; 1024];
        for entry in &mut b {
            for value in entry.iter_mut().skip(GROUP) {
                *value = -127;
            }
        }
        let got = tile8(&a, &b);
        for row in got {
            assert_eq!(row[0], -4096 * 127 * 127);
            assert_eq!(row[1], 4096 * 127 * 127);
        }
        assert_eq!(got, tile8_scalar(&a, &b));
    }

    #[test]
    fn the_byte_kernel_holds_both_ends_of_the_range_with_mixed_signs() {
        // Each byte is -127, 0 or 127, mostly the two ends, so every pair
        // of signs meets on both sides, inside one group of four as well.
        let mut noise = Noise(3);
        let mut end = || match noise.next() % 9 {
            0 => 0i8,
            n if n % 2 == 0 => 127,
            _ => -127,
        };
        for steps in [1, 7, 1024] {
            let a: Vec<[i8; A_BYTES]> =
                (0..steps).map(|_| std::array::from_fn(|_| end())).collect();
            let b: Vec<[i8; B_BYTES]> =
                (0..steps).map(|_| std::array::from_fn(|_| end())).collect();
            assert_eq!(tile8(&a, &b), tile8_scalar(&a, &b));
        }
        // The four pairs of signs, each filling a whole tile.
        for (x, y) in [(127i8, 127i8), (127, -127), (-127, 127), (-127, -127)] {
            let a = [[x; A_BYTES]; 5];
            let b = [[y; B_BYTES]; 5];
            let got = tile8(&a, &b);
            assert_eq!(got, tile8_scalar(&a, &b));
            assert_eq!(got[7][11], 20 * i32::from(x) * i32::from(y));
        }
    }

    #[test]
    fn the_row_kernel_and_its_twin_agree_exactly() {
        let mut noise = Noise(4);
        // Even and odd counts, with one side shorter.
        for (a_steps, b_steps) in [(0, 0), (1, 1), (5, 5), (6, 4), (1024, 1024), (7, 9)] {
            let a: Vec<[i8; GROUP]> = (0..a_steps)
                .map(|_| std::array::from_fn(|_| noise.byte()))
                .collect();
            let b: Vec<[i8; B_BYTES]> = (0..b_steps)
                .map(|_| std::array::from_fn(|_| noise.byte()))
                .collect();
            assert_eq!(row8(&a, &b), row8_scalar(&a, &b));
            // The tile kernel's first row with the same row in it.
            let strip: Vec<[i8; A_BYTES]> = a
                .iter()
                .map(|a| std::array::from_fn(|at| a.get(at).copied().unwrap_or(0)))
                .collect();
            assert_eq!(row8(&a, &b), tile8(&strip, &b)[0]);
        }
        let ends = [[-127i8; GROUP]; 1024];
        let top = [[127i8; B_BYTES]; 1024];
        assert_eq!(row8(&ends, &top), [-4096 * 127 * 127; NR]);
    }

    #[test]
    fn a_short_side_ends_the_sum() {
        let a = [[1i8; A_BYTES]; 3];
        let b = [[1i8; B_BYTES]; 2];
        assert_eq!(tile8(&a, &b)[0][0], 8);
        let a = [[1.0f32; MR]; 2];
        let b = [[1.0f32; NR]; 5];
        assert_eq!(tile(&a, &b)[7][11], 2.0);
    }
}
