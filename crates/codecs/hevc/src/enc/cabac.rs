//! CABAC encoding (clause 9.3.4.3 run backwards, as the informative
//! encoder flowcharts of the standard and HM write it) and the bit-cost
//! estimator the mode decisions use. Both take bins through [`Bins`], so
//! the syntax code that writes a block also prices it.

use std::sync::OnceLock;

use crate::cabac::{Contexts, LPS, NEXT};

/// Fractional bits: one bit is `1 << FRAC`.
pub const FRAC: u32 = 15;
pub const ONE_BIT: u64 = 1 << FRAC;

/// Something bins go to: the arithmetic coder or the estimator.
pub trait Bins {
    fn bin(&mut self, ctx: usize, bin: bool);
    fn bypass(&mut self, bin: bool);
    /// The low `n` bits of `value` as bypass bins, most significant first.
    fn bypass_bits(&mut self, value: u32, n: u32);
    fn terminate(&mut self, bin: bool);
    fn contexts(&self) -> &Contexts;
    fn contexts_mut(&mut self) -> &mut Contexts;
}

/// The cost in fractional bits of each bin value by context state
/// (`pStateIdx << 1 | valMps`): `[state][bin]`.
pub fn entropy() -> &'static [[u32; 2]; 128] {
    static TABLE: OnceLock<[[u32; 2]; 128]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out = [[0u32; 2]; 128];
        // pLPS of pStateIdx σ is 0.5·α^σ with α = (0.01875 / 0.5)^(1/63)
        // (clause 9.3.4.3.1, informative).
        let alpha = (0.01875f64 / 0.5).powf(1.0 / 63.0);
        for (s, cell) in out.iter_mut().enumerate() {
            let p_lps = 0.5 * alpha.powi((s >> 1) as i32);
            let mps = s & 1;
            let lps_bits = -p_lps.log2();
            let mps_bits = -(1.0 - p_lps).log2();
            let scale = ONE_BIT as f64;
            cell[mps] = (mps_bits * scale).round() as u32;
            cell[1 - mps] = (lps_bits * scale).round() as u32;
        }
        out
    })
}

/// Counts what bins would cost and moves the contexts as the coder would.
#[derive(Clone)]
pub struct Estimator {
    pub ctx: Contexts,
    pub bits: u64,
    table: &'static [[u32; 2]; 128],
}

impl Estimator {
    pub fn new(ctx: Contexts) -> Self {
        Self {
            ctx,
            bits: 0,
            table: entropy(),
        }
    }
}

impl Bins for Estimator {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: bool) {
        let index = usize::from(ctx as u8);
        let s = self.ctx[index];
        self.bits += u64::from(self.table[usize::from(s & 127)][usize::from(bin)]);
        let lps = (s & 1 != 0) != bin;
        self.ctx[index] = NEXT[usize::from(s) * 2 + usize::from(lps)];
    }

    #[inline(always)]
    fn bypass(&mut self, _bin: bool) {
        self.bits += ONE_BIT;
    }

    #[inline(always)]
    fn bypass_bits(&mut self, _value: u32, n: u32) {
        self.bits += u64::from(n) * ONE_BIT;
    }

    fn terminate(&mut self, bin: bool) {
        // A zero costs almost nothing (range shrinks by 2 of 256 or more);
        // a one ends the slice.
        self.bits += if bin { 7 * ONE_BIT } else { 0 };
    }

    fn contexts(&self) -> &Contexts {
        &self.ctx
    }

    fn contexts_mut(&mut self) -> &mut Contexts {
        &mut self.ctx
    }
}

/// The arithmetic coder.
pub struct Writer {
    pub ctx: Contexts,
    low: u32,
    range: u32,
    bits_left: i32,
    buffered: u32,
    buffered_count: u32,
    out: Vec<u8>,
}

impl Writer {
    pub fn new(ctx: Contexts) -> Self {
        Self {
            ctx,
            low: 0,
            range: 510,
            bits_left: 23,
            buffered: 0xff,
            buffered_count: 0,
            out: Vec::new(),
        }
    }

    /// Bytes written so far, the pending ones not counted.
    pub fn len(&self) -> usize {
        self.out.len()
    }

    #[inline(always)]
    fn test_and_write(&mut self) {
        if self.bits_left < 12 {
            self.write_out();
        }
    }

    fn write_out(&mut self) {
        let lead = self.low >> (24 - self.bits_left);
        self.bits_left += 8;
        self.low &= 0xffff_ffffu32 >> self.bits_left;
        if lead == 0xff {
            self.buffered_count += 1;
        } else if self.buffered_count > 0 {
            let carry = lead >> 8;
            let byte = self.buffered + carry;
            self.buffered = lead & 0xff;
            self.out.push(byte as u8);
            let fill = ((0xff + carry) & 0xff) as u8;
            while self.buffered_count > 1 {
                self.out.push(fill);
                self.buffered_count -= 1;
            }
        } else {
            self.buffered_count = 1;
            self.buffered = lead;
        }
    }

    /// Flush after a terminate bin of 1 (`end_of_slice_segment_flag` or
    /// `end_of_subset_one_bit`), then the stop bit and alignment zeros of
    /// `byte_alignment()` or the slice trailing bits. Returns the bytes;
    /// the coder starts again empty with the same contexts.
    pub fn finish(&mut self) -> Vec<u8> {
        if (self.low >> (32 - self.bits_left)) != 0 {
            self.out.push((self.buffered + 1) as u8);
            while self.buffered_count > 1 {
                self.out.push(0);
                self.buffered_count -= 1;
            }
            self.low -= 1 << (32 - self.bits_left);
        } else {
            if self.buffered_count > 0 {
                self.out.push(self.buffered as u8);
            }
            while self.buffered_count > 1 {
                self.out.push(0xff);
                self.buffered_count -= 1;
            }
        }
        // The remaining `24 - bits_left` bits of `low >> 8`, then a one and
        // zeros to the byte boundary.
        let n = (24 - self.bits_left) as u32;
        let value = u64::from(self.low >> 8);
        let mut acc: u64 = value;
        let mut count = n;
        acc = (acc << 1) | 1;
        count += 1;
        let pad = (8 - count % 8) % 8;
        acc <<= pad;
        count += pad;
        while count > 0 {
            count -= 8;
            self.out.push((acc >> count) as u8);
        }
        let out = std::mem::take(&mut self.out);
        self.low = 0;
        self.range = 510;
        self.bits_left = 23;
        self.buffered = 0xff;
        self.buffered_count = 0;
        out
    }
}

impl Bins for Writer {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: bool) {
        let index = usize::from(ctx as u8);
        let s = self.ctx[index];
        let lps = u32::from(LPS[(((self.range >> 6) & 3) as usize) * 256 + usize::from(s)]);
        self.range -= lps;
        let is_lps = (s & 1 != 0) != bin;
        self.ctx[index] = NEXT[usize::from(s) * 2 + usize::from(is_lps)];
        if is_lps {
            let shift = lps.leading_zeros() - 23;
            self.low = (self.low + self.range) << shift;
            self.range = lps << shift;
            self.bits_left -= shift as i32;
        } else {
            if self.range >= 256 {
                return;
            }
            self.low <<= 1;
            self.range <<= 1;
            self.bits_left -= 1;
        }
        self.test_and_write();
    }

    #[inline(always)]
    fn bypass(&mut self, bin: bool) {
        self.low <<= 1;
        if bin {
            self.low += self.range;
        }
        self.bits_left -= 1;
        self.test_and_write();
    }

    fn bypass_bits(&mut self, mut value: u32, mut n: u32) {
        while n > 8 {
            n -= 8;
            let pattern = value >> n;
            self.low <<= 8;
            self.low += self.range * pattern;
            value -= pattern << n;
            self.bits_left -= 8;
            self.test_and_write();
        }
        self.low <<= n;
        self.low += self.range * (value & ((1u32 << n) - 1));
        self.bits_left -= n as i32;
        self.test_and_write();
    }

    fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.low <<= 7;
            self.range = 2 << 7;
            self.bits_left -= 7;
        } else if self.range >= 256 {
            return;
        } else {
            self.low <<= 1;
            self.range <<= 1;
            self.bits_left -= 1;
        }
        self.test_and_write();
    }

    fn contexts(&self) -> &Contexts {
        &self.ctx
    }

    fn contexts_mut(&mut self) -> &mut Contexts {
        &mut self.ctx
    }
}

#[cfg(test)]
mod tests {
    use super::{Bins, Estimator, ONE_BIT, Writer};
    use crate::cabac::{Cabac, init_contexts};

    /// A small deterministic generator for the tests.
    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 33) as u32
    }

    #[derive(Clone, Copy, Debug)]
    enum Op {
        Bin(usize, bool),
        Bypass(bool),
        Bits(u32, u32),
        Term(bool),
    }

    fn script(seed: u64, len: usize) -> Vec<Op> {
        let mut s = seed;
        let mut ops = Vec::with_capacity(len);
        for _ in 0..len {
            let r = lcg(&mut s);
            let op = match r % 10 {
                0..=5 => {
                    // Skewed bins, so contexts adapt.
                    let ctx = (r >> 8) as usize % 40;
                    let bin = (lcg(&mut s) % 100) < (ctx as u32 * 2 + 5);
                    Op::Bin(ctx, bin)
                }
                6 | 7 => Op::Bypass(r >> 9 & 1 != 0),
                8 => {
                    let n = 1 + (r >> 8) % 16;
                    Op::Bits(lcg(&mut s) & ((1 << n) - 1), n)
                }
                _ => Op::Term(false),
            };
            ops.push(op);
        }
        ops.push(Op::Term(true));
        ops
    }

    #[test]
    fn the_decoder_reads_what_the_writer_wrote() {
        for seed in 0..40u64 {
            let ops = script(seed, 200 + seed as usize * 97);
            let ctx = init_contexts(1, 30);
            let mut w = Writer::new(ctx);
            for &op in &ops {
                match op {
                    Op::Bin(c, b) => w.bin(c, b),
                    Op::Bypass(b) => w.bypass(b),
                    Op::Bits(v, n) => w.bypass_bits(v, n),
                    Op::Term(b) => w.terminate(b),
                }
            }
            let data = w.finish();
            let mut r = Cabac::new(&data, ctx);
            for (i, &op) in ops.iter().enumerate() {
                match op {
                    Op::Bin(c, b) => assert_eq!(r.decide(c), b, "seed {seed} bin {i}"),
                    Op::Bypass(b) => assert_eq!(r.bypass(), b, "seed {seed} bypass {i}"),
                    Op::Bits(v, n) => assert_eq!(r.bypass_bits(n), v, "seed {seed} bits {i}"),
                    Op::Term(b) => assert_eq!(r.terminate(), b, "seed {seed} term {i}"),
                }
            }
            assert!(!r.overrun());
            // The coder leaves the trailing one bit last.
            assert_ne!(*data.last().unwrap(), 0);
            assert_eq!(w.ctx, r.ctx);
        }
    }

    #[test]
    fn the_estimate_tracks_the_coded_size() {
        let ops = script(7, 20_000);
        let ctx = init_contexts(0, 32);
        let mut w = Writer::new(ctx);
        let mut e = Estimator::new(ctx);
        for &op in &ops {
            match op {
                Op::Bin(c, b) => {
                    w.bin(c, b);
                    e.bin(c, b);
                }
                Op::Bypass(b) => {
                    w.bypass(b);
                    e.bypass(b);
                }
                Op::Bits(v, n) => {
                    w.bypass_bits(v, n);
                    e.bypass_bits(v, n);
                }
                Op::Term(b) => {
                    w.terminate(b);
                    e.terminate(b);
                }
            }
        }
        let real = (w.finish().len() * 8) as f64;
        let estimate = e.bits as f64 / ONE_BIT as f64;
        assert!(
            (real - estimate).abs() / real < 0.02,
            "{real} vs {estimate}"
        );
        assert_eq!(w.ctx, e.ctx);
    }
}
