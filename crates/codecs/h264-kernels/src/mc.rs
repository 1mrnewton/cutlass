//! Inter prediction samples, clause 8.4.2.2.
//!
//! A luma half sample is the six-tap filter (1, −5, 20, 20, −5, 1) over six
//! full samples in a line. Along a row the six inputs are six windows of
//! that row, each one sample further right; down a column they are six rows.

pub use crate::mc_block::{BiWeight, Block, ChromaSource, Planes420, Planes420Mut, UniWeight};

/// The rounded average of two predictions of `size` (width, height), whose
/// rows are `size.0` apart, into `dst` with rows `dst_stride` apart.
/// `false` means a block does not fit its slice and nothing was done.
#[inline]
pub fn avg_block(
    dst: &mut [u8],
    dst_stride: usize,
    a: &[u8],
    b: &[u8],
    size: (usize, usize),
) -> bool {
    kernel!(avg_block(dst, dst_stride, a, b, size))
}

/// The block of `size` at `dst`, rows `dst_stride` apart, weighted in
/// place: one prediction under explicit weights. Widths a multiple of 4 up
/// to 16. `false` means nothing was done: another width, a block that does
/// not fit `dst`, or weights outside [`UniWeight`]'s range.
#[inline]
pub fn scale_block(
    dst: &mut [u8],
    dst_stride: usize,
    size: (usize, usize),
    weight: UniWeight,
) -> bool {
    kernel!(scale_block(dst, dst_stride, size, weight))
}

/// The prediction at `dst`, rows `dst_stride` apart, mixed by `weight`
/// with the one in `b`, rows `size.0` apart, in place: the first
/// prediction made straight into the picture. Widths a multiple of 4 up to
/// 16. `false` means nothing was done: another width, a block that does
/// not fit, or weights outside the kernels' range.
#[inline]
pub fn weight_onto(
    dst: &mut [u8],
    dst_stride: usize,
    b: &[u8],
    size: (usize, usize),
    weight: BiWeight,
) -> bool {
    kernel!(weight_onto(dst, dst_stride, b, size, weight))
}

/// Two predictions mixed by `weight`, laid out as for [`avg_block`].
/// `false` also when the weights are outside the kernels' range.
#[inline]
pub fn weight_block(
    dst: &mut [u8],
    dst_stride: usize,
    a: &[u8],
    b: &[u8],
    size: (usize, usize),
    weight: BiWeight,
) -> bool {
    kernel!(weight_block(dst, dst_stride, a, b, size, weight))
}

/// A luma block at quarter-sample offsets `frac` (each 0 to 3), written to
/// `dst`, whose rows are `dst_stride` apart. Covers blocks 8 or 16 wide and
/// at most 16 high; `false` means nothing was done. In each direction with
/// an offset, the source must hold the two samples before the block and
/// the three after it.
#[inline]
pub fn luma_block(dst: &mut [u8], dst_stride: usize, block: Block<'_>, frac: (u8, u8)) -> bool {
    kernel!(luma_block(dst, dst_stride, block, frac))
}

/// Asks for `rows` rows of `plane`, `stride` apart from sample `at`, to be
/// brought into the cache before they are read, as FFmpeg's
/// `prefetch_motion` does for the reference a macroblock further along is
/// likely to read. Rows outside `plane` are left out. Nothing changes that
/// a caller could see.
#[inline]
pub fn prefetch(plane: &[u8], at: usize, stride: usize, rows: usize) {
    kernel!(prefetch(plane, at, stride, rows));
}

/// A chroma block at eighth-sample offsets `frac` (each 0 to 7). Covers
/// blocks 4 or 8 wide; `false` means nothing was done. The source must
/// hold one more sample after the block's last column and row.
#[inline]
pub fn chroma_block(dst: &mut [u8], dst_stride: usize, block: Block<'_>, frac: (u8, u8)) -> bool {
    kernel!(chroma_block(dst, dst_stride, block, frac))
}

/// The rounded average of `a` and `b` into `dst`. `false` means the inputs
/// are shorter than `dst` and nothing was done.
/// A luma block predicted from `first` into `dst` and, when `second` is
/// there, averaged with the block predicted from it, both at their quarter
/// offsets: default bi-prediction, clause 8.4.2.3.1. Both blocks have one
/// size. `false` means nothing was written: a size `luma_block` does not
/// take, or a block whose samples are not all in its source.
#[inline]
pub fn luma_pair(
    dst: &mut [u8],
    dst_stride: usize,
    first: (Block<'_>, (u8, u8)),
    second: Option<(Block<'_>, (u8, u8))>,
) -> bool {
    kernel!(luma_pair(dst, dst_stride, first, second))
}

/// [`chroma_pair`] for both planes at once, as one call: the Cb block
/// into `dst.0` and the Cr block into `dst.1`, rows `dst_stride` apart,
/// each predicted from `first` or, when there is a `second`, the rounded
/// average of the two. `size` is the block's, 4 or 8 wide and an even
/// height up to 8. `false` means nothing was written: another size, or a
/// source without one more sample after the block's last column and row.
#[inline]
pub fn chroma_planes(
    dst: (&mut [u8], &mut [u8]),
    dst_stride: usize,
    size: (usize, usize),
    first: ChromaSource<'_>,
    second: Option<ChromaSource<'_>>,
) -> bool {
    kernel!(chroma_planes(dst, dst_stride, size, first, second))
}

/// A partition of a 4:2:0 picture predicted into `dst`: its luma block of
/// `block` (x, y, width, height) and the chroma blocks at half each, from
/// `first` moved by its vector or the rounded average of that and
/// `second` moved by its own, as [`luma_pair`] and [`chroma_planes`]
/// predict them. Each plane is written only when its block is a size those
/// take and every sample its taps read is inside each reference picture
/// and its planes; whether the luma and the chroma blocks were. One call
/// checks what a pair of those does, from the planes' sizes rather than
/// each block's.
#[inline]
pub fn predict_420(
    dst: &mut Planes420Mut<'_>,
    block: (usize, usize, usize, usize),
    first: (&Planes420<'_>, [i16; 2]),
    second: Option<(&Planes420<'_>, [i16; 2])>,
) -> (bool, bool) {
    kernel!(predict_420(dst, block, first, second))
}

/// [`luma_pair`] for a chroma block at eighth offsets.
#[inline]
pub fn chroma_pair(
    dst: &mut [u8],
    dst_stride: usize,
    first: (Block<'_>, (u8, u8)),
    second: Option<(Block<'_>, (u8, u8))>,
) -> bool {
    kernel!(chroma_pair(dst, dst_stride, first, second))
}

#[inline]
pub fn avg_row(dst: &mut [u8], a: &[u8], b: &[u8]) -> bool {
    kernel!(avg_row(dst, a, b))
}

/// Half samples from six lines of full samples: the filter, rounded and
/// clipped to a sample.
#[inline]
pub fn half16(taps: [&[u8; 16]; 6]) -> [u8; 16] {
    kernel!(half16(taps))
}

/// [`half16`] for eight samples.
#[inline]
pub fn half8(taps: [&[u8; 8]; 6]) -> [u8; 8] {
    kernel!(half8(taps))
}

/// The filter's sum with no rounding, the first pass of a centre sample.
#[inline]
pub fn raw16(taps: [&[u8; 16]; 6]) -> [i16; 16] {
    kernel!(raw16(taps))
}

/// [`raw16`] for eight samples.
#[inline]
pub fn raw8(taps: [&[u8; 8]; 6]) -> [i16; 8] {
    kernel!(raw8(taps))
}

/// Centre samples (the half sample in both directions) from six lines of
/// [`raw16`] sums: the filter again, rounded and clipped.
#[inline]
pub fn centre16(taps: [&[i16; 16]; 6]) -> [u8; 16] {
    kernel!(centre16(taps))
}

/// [`centre16`] for eight samples.
#[inline]
pub fn centre8(taps: [&[i16; 8]; 6]) -> [u8; 8] {
    kernel!(centre8(taps))
}

/// The rounded average of two lines, which is a quarter sample and also a
/// default-weight prediction from two references.
#[inline]
pub fn avg16(a: &[u8; 16], b: &[u8; 16]) -> [u8; 16] {
    kernel!(avg16(a, b))
}

/// [`avg16`] for eight samples.
#[inline]
pub fn avg8(a: &[u8; 8], b: &[u8; 8]) -> [u8; 8] {
    kernel!(avg8(a, b))
}

/// Eight chroma samples, clause 8.4.2.2.2, from the nine samples above and
/// the nine below. `xf` and `yf` are the eighth-sample offsets, 0 to 7.
#[inline]
pub fn chroma8(top: &[u8; 9], bottom: &[u8; 9], xf: u8, yf: u8) -> [u8; 8] {
    kernel!(chroma8(top, bottom, xf, yf))
}

#[cfg(test)]
mod tests {
    use crate::scalar;

    /// Each test below, on every vector version of the kernels this CPU
    /// can run.
    mod on_each_tier {
        tests_on_each_tier!(
            half_samples_match_the_plain_filter,
            half_samples_match_at_the_extremes,
            centre_samples_match_the_plain_filter,
            whole_blocks_match_the_plain_ones,
            blocks_at_the_plane_edges_match_the_plain_ones,
            partitions_match_the_plain_ones,
            pairs_match_the_plain_ones,
            both_chroma_planes_match_the_plain_ones,
            scaled_blocks_match_the_plain_ones,
            weights_onto_a_block_match_the_plain_ones,
            weights_held_to_16_bits_match_the_plain_ones,
            a_block_is_the_row_kernels_applied_to_its_rows,
            mixed_blocks_match_the_plain_ones,
            averages_match_the_plain_ones,
            chroma_samples_match_the_plain_ones,
            chroma_blocks_at_the_plane_edges_match_the_plain_ones,
            blocks_that_do_not_fit_are_refused_untouched,
            rows_too_far_apart_to_count_are_refused_untouched,
            averages_of_every_length_match_the_plain_ones,
        );
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }

        /// Mostly any value, sometimes one of the two ends so sums reach
        /// their limits.
        fn sample(&mut self) -> u8 {
            match self.next() % 8 {
                0 => 0,
                1 => 255,
                _ => self.next() as u8,
            }
        }

        fn line<const N: usize>(&mut self) -> [u8; N] {
            let mut line = [0u8; N];
            for sample in &mut line {
                *sample = self.sample();
            }
            line
        }
    }

    fn refs<T, const N: usize>(lines: &[[T; N]; 6]) -> [&[T; N]; 6] {
        [
            &lines[0], &lines[1], &lines[2], &lines[3], &lines[4], &lines[5],
        ]
    }

    fn half_samples_match_the_plain_filter() {
        let mut rng = Lcg(11);
        for _ in 0..50_000 {
            let wide: [[u8; 16]; 6] = core::array::from_fn(|_| rng.line());
            assert_eq!(super::half16(refs(&wide)), scalar::half16(refs(&wide)));
            assert_eq!(super::raw16(refs(&wide)), scalar::raw16(refs(&wide)));
            let narrow: [[u8; 8]; 6] = core::array::from_fn(|_| rng.line());
            assert_eq!(super::half8(refs(&narrow)), scalar::half8(refs(&narrow)));
            assert_eq!(super::raw8(refs(&narrow)), scalar::raw8(refs(&narrow)));
        }
    }

    fn half_samples_match_at_the_extremes() {
        // Every tap at one end or the other: 64 patterns reach the largest
        // and smallest sums.
        for pattern in 0..64u32 {
            let wide: [[u8; 16]; 6] =
                core::array::from_fn(|tap| [if pattern >> tap & 1 == 1 { 255 } else { 0 }; 16]);
            assert_eq!(super::half16(refs(&wide)), scalar::half16(refs(&wide)));
            assert_eq!(super::raw16(refs(&wide)), scalar::raw16(refs(&wide)));
            let narrow: [[u8; 8]; 6] =
                core::array::from_fn(|tap| [if pattern >> tap & 1 == 1 { 255 } else { 0 }; 8]);
            assert_eq!(super::half8(refs(&narrow)), scalar::half8(refs(&narrow)));
            assert_eq!(super::raw8(refs(&narrow)), scalar::raw8(refs(&narrow)));
        }
    }

    fn centre_samples_match_the_plain_filter() {
        let mut rng = Lcg(12);
        // A first-pass sum lies between −2550 and 10710.
        let sum = |rng: &mut Lcg| match rng.next() % 6 {
            0 => -2550,
            1 => 10710,
            _ => (rng.next() % 13_261) as i16 - 2550,
        };
        for _ in 0..50_000 {
            let wide: [[i16; 16]; 6] =
                core::array::from_fn(|_| core::array::from_fn(|_| sum(&mut rng)));
            assert_eq!(super::centre16(refs(&wide)), scalar::centre16(refs(&wide)));
            let narrow: [[i16; 8]; 6] =
                core::array::from_fn(|_| core::array::from_fn(|_| sum(&mut rng)));
            assert_eq!(
                super::centre8(refs(&narrow)),
                scalar::centre8(refs(&narrow))
            );
        }
        for pattern in 0..64u32 {
            let wide: [[i16; 16]; 6] = core::array::from_fn(|tap| {
                [if pattern >> tap & 1 == 1 {
                    10710
                } else {
                    -2550
                }; 16]
            });
            assert_eq!(super::centre16(refs(&wide)), scalar::centre16(refs(&wide)));
        }
    }

    fn whole_blocks_match_the_plain_ones() {
        let mut rng = Lcg(15);
        let (stride, rows) = (40usize, 40usize);
        let plane: Vec<u8> = (0..stride * rows).map(|_| rng.sample()).collect();
        for round in 0..3_000u32 {
            let w = [8, 16][(round % 2) as usize];
            let h = [4, 8, 16][(round / 2 % 3) as usize];
            let at = (
                2 + (rng.next() % 16) as usize,
                2 + (rng.next() % 16) as usize,
            );
            let block = super::Block {
                src: &plane,
                stride,
                at,
                size: (w, h),
            };
            let frac = ((round / 6 % 4) as u8, (round / 24 % 4) as u8);
            let dst_stride = 20;
            let mut fast = vec![7u8; dst_stride * 16];
            let mut plain = fast.clone();
            assert!(super::luma_block(&mut fast, dst_stride, block, frac));
            assert!(scalar::luma_block(&mut plain, dst_stride, block, frac));
            assert_eq!(fast, plain, "luma {w}x{h} at {at:?} frac {frac:?}");
            // Samples outside the block stay as they were.
            assert!(
                fast.chunks(dst_stride)
                    .all(|row| row[w..] == [7u8; 20][w..])
            );

            let block = super::Block {
                size: (w / 2, h / 2),
                ..block
            };
            let frac = ((round / 6 % 8) as u8, (round / 48 % 8) as u8);
            let mut fast = vec![7u8; dst_stride * 16];
            let mut plain = fast.clone();
            assert!(super::chroma_block(&mut fast, dst_stride, block, frac));
            assert!(scalar::chroma_block(&mut plain, dst_stride, block, frac));
            assert_eq!(fast, plain, "chroma {w}x{h} at {at:?} frac {frac:?}");

            let n = 1 + (rng.next() % 40) as usize;
            let mut fast = vec![0u8; n];
            let mut plain = vec![0u8; n];
            assert!(super::avg_row(&mut fast, &plane[..n], &plane[100..100 + n]));
            assert!(scalar::avg_row(
                &mut plain,
                &plane[..n],
                &plane[100..100 + n]
            ));
            assert_eq!(fast, plain, "average of {n}");
        }
    }

    fn blocks_at_the_plane_edges_match_the_plain_ones() {
        // Every place in a plane with no samples around it. A direction
        // without an offset needs none beyond the block, so a block at the
        // plane's edge is taken whenever its offset reaches no further.
        let mut rng = Lcg(29);
        let (stride, rows) = (36usize, 36usize);
        let plane: Vec<u8> = (0..stride * rows).map(|_| rng.sample()).collect();
        let dst_stride = 16;
        for (w, h) in [(8, 4), (8, 8), (16, 8), (16, 16)] {
            for frac in (0..16u8).map(|i| (i % 4, i / 4)) {
                for y in 0..=rows - h {
                    for x in 0..=stride - w {
                        let block = super::Block {
                            src: &plane,
                            stride,
                            at: (x, y),
                            size: (w, h),
                        };
                        // The clause's two samples before the block in a
                        // direction with an offset, and the routine's last
                        // load: the block's row, or 2w bytes from two
                        // samples left of it, three rows below the block
                        // with a vertical offset. What lies past the
                        // picture's right edge is the caller's to check.
                        let before = |at: usize, offset: u8| offset == 0 || at >= 2;
                        let fits = before(x, frac.0) && before(y, frac.1) && {
                            let last_row = y + h - 1 + if frac.1 == 0 { 0 } else { 3 };
                            let last_read = if frac.0 == 0 { x + w } else { x - 2 + 2 * w };
                            last_row * stride + last_read <= plane.len()
                        };
                        // The plain twin reads without checking first; the
                        // vector versions check, and refuse the block.
                        if !fits && !cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
                            continue;
                        }
                        let mut fast = vec![7u8; dst_stride * 16];
                        let taken = super::luma_block(&mut fast, dst_stride, block, frac);
                        assert_eq!(taken, fits, "luma {w}x{h} at {x},{y} frac {frac:?}");
                        if taken {
                            let mut plain = vec![7u8; dst_stride * 16];
                            assert!(scalar::luma_block(&mut plain, dst_stride, block, frac));
                            assert_eq!(fast, plain, "luma {w}x{h} at {x},{y} frac {frac:?}");
                        }
                    }
                }
            }
        }
    }

    fn partitions_match_the_plain_ones() {
        // Pictures 48×32 in planes with rows 56 apart, the references cut
        // short at a random row as a picture still being decoded is, and
        // blocks of every partition size at every place moved by up to 8
        // samples, so that many reach past the picture or the planes.
        let mut rng = Lcg(41);
        let (stride, size) = (56usize, (48usize, 32usize));
        let luma_len = stride * size.1;
        let chroma_len = stride / 2 * size.1 / 2;
        let mut plane = |len: usize| -> Vec<u8> { (0..len).map(|_| rng.sample()).collect() };
        let refs: Vec<[Vec<u8>; 3]> = (0..2)
            .map(|_| [plane(luma_len), plane(chroma_len), plane(chroma_len)])
            .collect();
        let start = [plane(luma_len), plane(chroma_len), plane(chroma_len)];
        let mut taken = (0, 0);
        for round in 0..40_000u32 {
            let (w, h) =
                [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)][(round % 7) as usize];
            let x = (rng.next() as usize % (size.0 / 4)) * 4;
            let y = (rng.next() as usize % (size.1 / 4)) * 4;
            let mut vector = || {
                let mut part = || (rng.next() % 65) as i16 - 32;
                [part(), part()]
            };
            let motion = [vector(), vector()];
            // Rows of each reference there: all, or cut at a random one.
            let mut cut = || {
                let rows = if rng.next().is_multiple_of(5) {
                    rng.next() as usize % size.1
                } else {
                    size.1
                };
                (rows * stride, rows / 2 * stride / 2)
            };
            let cuts = [cut(), cut()];
            let planes: Vec<super::Planes420<'_>> = refs
                .iter()
                .zip(cuts)
                .map(|(r, (luma, chroma))| {
                    super::Planes420::new(
                        (&r[0][..luma], &r[1][..chroma], &r[2][..chroma]),
                        stride,
                        size,
                    )
                    .unwrap()
                })
                .collect();
            let first = (&planes[0], motion[0]);
            let second = (round % 3 != 0).then_some((&planes[1], motion[1]));
            let mut fast = start.clone();
            let mut plain = start.clone();
            let block = (x, y, w, h);
            let [fy, fu, fv] = &mut fast;
            let mut out = super::Planes420Mut::new((fy, fu, fv), stride, size).unwrap();
            let done = super::predict_420(&mut out, block, first, second);
            let [py, pu, pv] = &mut plain;
            let mut out = super::Planes420Mut::new((py, pu, pv), stride, size).unwrap();
            let want = scalar::predict_420(&mut out, block, first, second);
            assert_eq!(done, want, "{block:?} {motion:?} {cuts:?}");
            assert_eq!(fast, plain, "{block:?} {motion:?} {cuts:?}");
            taken.0 += usize::from(done.0);
            taken.1 += usize::from(done.1);
        }
        // Most blocks are taken, and a good share are not.
        assert!(taken.0 > 5_000 && taken.0 < 35_000, "{taken:?}");
        assert!(taken.1 > 5_000 && taken.1 < 35_000, "{taken:?}");
    }

    fn pairs_match_the_plain_ones() {
        let mut rng = Lcg(18);
        let (stride, rows) = (48usize, 48usize);
        let plane: Vec<u8> = (0..stride * rows).map(|_| rng.sample()).collect();
        let place = |rng: &mut Lcg| {
            (
                2 + (rng.next() % 20) as usize,
                2 + (rng.next() % 20) as usize,
            )
        };
        for round in 0..6_000u32 {
            let w = [8, 16][(round % 2) as usize];
            let h = [4, 8, 16][(round / 2 % 3) as usize];
            let block = |at| super::Block {
                src: &plane,
                stride,
                at,
                size: (w, h),
            };
            let quarter = |rng: &mut Lcg| ((rng.next() % 4) as u8, (rng.next() % 4) as u8);
            let first = (block(place(&mut rng)), quarter(&mut rng));
            let second = (round % 5 != 0).then(|| (block(place(&mut rng)), quarter(&mut rng)));
            let dst_stride = 20;
            let mut fast = vec![7u8; dst_stride * 16];
            let mut plain = fast.clone();
            assert!(super::luma_pair(&mut fast, dst_stride, first, second));
            assert!(scalar::luma_pair(&mut plain, dst_stride, first, second));
            assert_eq!(fast, plain, "luma pair {w}x{h}");
            assert!(
                fast.chunks(dst_stride)
                    .all(|row| row[w..] == [7u8; 20][w..])
            );

            let half = |at| super::Block {
                size: (w / 2, h / 2),
                ..block(at)
            };
            let eighth = |rng: &mut Lcg| ((rng.next() % 8) as u8, (rng.next() % 8) as u8);
            let first = (half(place(&mut rng)), eighth(&mut rng));
            let second = (round % 5 != 0).then(|| (half(place(&mut rng)), eighth(&mut rng)));
            let mut fast = vec![7u8; dst_stride * 16];
            let mut plain = fast.clone();
            assert!(super::chroma_pair(&mut fast, dst_stride, first, second));
            assert!(scalar::chroma_pair(&mut plain, dst_stride, first, second));
            assert_eq!(fast, plain, "chroma pair {}x{}", w / 2, h / 2);
        }
    }

    fn both_chroma_planes_match_the_plain_ones() {
        let mut rng = Lcg(23);
        let (stride, rows) = (40usize, 30usize);
        let cb: Vec<u8> = (0..stride * rows).map(|_| rng.sample()).collect();
        let cr: Vec<u8> = (0..stride * rows).map(|_| rng.sample()).collect();
        let mut written = 0;
        for round in 0..20_000u32 {
            let w = [4, 8][(round % 2) as usize];
            let h = [2, 4, 8, 3][(round / 2 % 4) as usize];
            // Places up to the last one whose reach fits.
            let source = |rng: &mut Lcg| super::ChromaSource {
                cb: &cb,
                cr: &cr,
                stride,
                at: (
                    (rng.next() % 32) as usize,
                    (rng.next() % (rows as u32 - 8)) as usize,
                ),
                frac: ((rng.next() % 8) as u8, (rng.next() % 8) as u8),
            };
            let first = source(&mut rng);
            let second = (round % 3 != 0).then(|| source(&mut rng));
            let dst_stride = 12;
            let fresh = || -> Vec<u8> { (0..dst_stride * 8).map(|i| (i * 7) as u8).collect() };
            let (mut fast_cb, mut fast_cr) = (fresh(), fresh());
            let (mut plain_cb, mut plain_cr) = (fresh(), fresh());
            let fast = super::chroma_planes(
                (&mut fast_cb, &mut fast_cr),
                dst_stride,
                (w, h),
                first,
                second,
            );
            let plain = scalar::chroma_planes(
                (&mut plain_cb, &mut plain_cr),
                dst_stride,
                (w, h),
                first,
                second,
            );
            assert_eq!(fast, plain);
            if !fast {
                // An odd height: nothing written.
                assert_eq!(h, 3);
                assert_eq!((&fast_cb, &fast_cr), (&fresh(), &fresh()));
                continue;
            }
            written += 1;
            assert_eq!(
                (&fast_cb, &fast_cr),
                (&plain_cb, &plain_cr),
                "{w}x{h} {round}"
            );
            // Each plane is what `chroma_pair` makes of it.
            for (cb, made) in [(true, &fast_cb), (false, &fast_cr)] {
                let mut one = fresh();
                let pair = (first.plane(cb, (w, h)), first.frac);
                let other = second.map(|s| (s.plane(cb, (w, h)), s.frac));
                assert!(super::chroma_pair(&mut one, dst_stride, pair, other));
                assert_eq!(&one, made);
            }
        }
        assert!(written > 10_000);
    }

    fn scaled_blocks_match_the_plain_ones() {
        let mut rng = Lcg(19);
        for round in 0..20_000u32 {
            let w = 4 * (1 + (round % 4) as usize);
            let h = 1 + (rng.next() % 16) as usize;
            // The ends of each range, and values between.
            let weight = super::UniWeight {
                weight: [-126, 128, 2, 3, 127][(round / 4 % 5) as usize] - (rng.next() % 3) as i32,
                offset: (rng.next() % 511) as i32 - 255,
                shift: (rng.next() % 8) as i32,
            };
            let stride = 20;
            let mut fast: Vec<u8> = (0..stride * 16).map(|_| rng.sample()).collect();
            let mut plain = fast.clone();
            let before = fast.clone();
            assert!(super::scale_block(&mut fast, stride, (w, h), weight));
            assert!(scalar::scale_block(&mut plain, stride, (w, h), weight));
            assert_eq!(fast, plain, "{w}x{h} {weight:?}");
            assert!(
                fast.chunks(stride)
                    .zip(before.chunks(stride))
                    .all(|(row, old)| row[w..] == old[w..])
            );
        }
    }

    fn weights_onto_a_block_match_the_plain_ones() {
        let mut rng = Lcg(23);
        for round in 0..20_000u32 {
            let w = 4 * (1 + (round % 4) as usize);
            let h = 1 + (rng.next() % 16) as usize;
            let pick = |rng: &mut Lcg| {
                [-255, 256, 1, 2, 64, 255][(rng.next() % 6) as usize] - (rng.next() % 2) as i32
            };
            let weight = super::BiWeight {
                w0: pick(&mut rng),
                w1: pick(&mut rng),
                shift: 1 + (rng.next() % 15) as i32,
                offset: (rng.next() % 511) as i32 - 255,
            };
            let stride = 20;
            let mut fast: Vec<u8> = (0..stride * 16).map(|_| rng.sample()).collect();
            let b: Vec<u8> = (0..w * h).map(|_| rng.sample()).collect();
            let mut plain = fast.clone();
            let before = fast.clone();
            assert!(super::weight_onto(&mut fast, stride, &b, (w, h), weight));
            assert!(scalar::weight_onto(&mut plain, stride, &b, (w, h), weight));
            assert_eq!(fast, plain, "{w}x{h} {weight:?}");
            assert!(
                fast.chunks(stride)
                    .zip(before.chunks(stride))
                    .all(|(row, old)| row[w..] == old[w..])
            );
        }
    }

    fn weights_held_to_16_bits_match_the_plain_ones() {
        // The weights a stream uses: implicit ones, whose sum is 64 at a
        // shift of 6, and explicit ones with small shifts and offsets,
        // which the vector kernels mix in 16 bits.
        let mut rng = Lcg(29);
        for round in 0..40_000u32 {
            let w = 4 * (1 + (round % 4) as usize);
            let h = 1 + (rng.next() % 16) as usize;
            let weight = if round % 2 == 0 {
                let w1 = (rng.next() % 193) as i32 - 64;
                super::BiWeight {
                    w0: 64 - w1,
                    w1,
                    shift: 6,
                    offset: 0,
                }
            } else {
                let shift = 1 + (rng.next() % 8) as i32;
                let limit: i32 = 1 << (shift - 1).min(7);
                super::BiWeight {
                    w0: (rng.next() % (2 * limit + 1) as u32) as i32 - limit,
                    w1: (rng.next() % (2 * limit + 1) as u32) as i32 - limit,
                    shift,
                    offset: (rng.next() % 61) as i32 - 30,
                }
            };
            let stride = 20;
            let a: Vec<u8> = (0..w * h).map(|_| rng.sample()).collect();
            let b: Vec<u8> = (0..w * h).map(|_| rng.sample()).collect();
            let start: Vec<u8> = (0..stride * 16).map(|_| rng.sample()).collect();
            let (mut fast, mut plain) = (start.clone(), start.clone());
            assert!(super::weight_block(
                &mut fast,
                stride,
                &a,
                &b,
                (w, h),
                weight
            ));
            assert!(scalar::weight_block(
                &mut plain,
                stride,
                &a,
                &b,
                (w, h),
                weight
            ));
            assert_eq!(fast, plain, "block {w}x{h} {weight:?}");
            let (mut fast, mut plain) = (start.clone(), start);
            assert!(super::weight_onto(&mut fast, stride, &b, (w, h), weight));
            assert!(scalar::weight_onto(&mut plain, stride, &b, (w, h), weight));
            assert_eq!(fast, plain, "onto {w}x{h} {weight:?}");
        }
    }

    fn a_block_is_the_row_kernels_applied_to_its_rows() {
        // Ties the block functions to the single-row ones the other tests
        // check against the clause's formulas.
        let mut rng = Lcg(16);
        let stride = 32usize;
        let plane: Vec<u8> = (0..stride * 32).map(|_| rng.sample()).collect();
        let block = super::Block {
            src: &plane,
            stride,
            at: (5, 6),
            size: (16, 4),
        };
        let line = |start: usize| -> &[u8; 16] { plane[start..start + 16].try_into().unwrap() };
        let mut out = vec![0u8; 16 * 4];
        assert!(scalar::luma_block(&mut out, 16, block, (2, 0)));
        for row in 0..4 {
            let start = (6 + row) * stride + 5 - 2;
            let taps = core::array::from_fn(|tap| line(start + tap));
            assert_eq!(out[row * 16..row * 16 + 16], scalar::half16(taps));
        }
        assert!(scalar::luma_block(&mut out, 16, block, (0, 2)));
        for row in 0..4 {
            let start = (6 + row - 2) * stride + 5;
            let taps = core::array::from_fn(|tap| line(start + tap * stride));
            assert_eq!(out[row * 16..row * 16 + 16], scalar::half16(taps));
        }
        assert!(scalar::luma_block(&mut out, 16, block, (0, 0)));
        for row in 0..4 {
            assert_eq!(out[row * 16..row * 16 + 16], *line((6 + row) * stride + 5));
        }
    }

    fn mixed_blocks_match_the_plain_ones() {
        let mut rng = Lcg(17);
        for round in 0..30_000u32 {
            let w = [4usize, 8, 12, 16][(round % 4) as usize];
            let h = [4usize, 8, 16][(round / 4 % 3) as usize];
            let a: Vec<u8> = (0..w * h).map(|_| rng.sample()).collect();
            let b: Vec<u8> = (0..w * h).map(|_| rng.sample()).collect();
            let stride = 20;
            let (mut fast, mut plain) = (vec![9u8; stride * 16], vec![9u8; stride * 16]);
            assert!(super::avg_block(&mut fast, stride, &a, &b, (w, h)));
            assert!(scalar::avg_block(&mut plain, stride, &a, &b, (w, h)));
            assert_eq!(fast, plain, "average {w}x{h}");
            // Weights as a stream can give them: implicit ones sum to 64,
            // explicit ones are any pair, with an offset.
            let weight = super::BiWeight {
                w0: (rng.next() % 257) as i32 - 128,
                w1: (rng.next() % 257) as i32 - 128,
                shift: 1 + (rng.next() % 8) as i32,
                offset: (rng.next() % 257) as i32 - 128,
            };
            let (mut fast, mut plain) = (vec![9u8; stride * 16], vec![9u8; stride * 16]);
            assert!(super::weight_block(
                &mut fast,
                stride,
                &a,
                &b,
                (w, h),
                weight
            ));
            assert!(scalar::weight_block(
                &mut plain,
                stride,
                &a,
                &b,
                (w, h),
                weight
            ));
            assert_eq!(fast, plain, "{weight:?} {w}x{h}");
            // And against the clause's formula, written out here.
            let at = (rng.next() as usize) % (w * h);
            let sum = i32::from(a[at]) * weight.w0 + i32::from(b[at]) * weight.w1;
            let want =
                (((sum + (1 << (weight.shift - 1))) >> weight.shift) + weight.offset).clamp(0, 255);
            assert_eq!(i32::from(plain[at / w * stride + at % w]), want);
        }
        let weight = super::BiWeight {
            w0: 1 << 20,
            w1: 0,
            shift: 6,
            offset: 0,
        };
        let mut out = vec![0u8; 16];
        assert!(!super::weight_block(
            &mut out,
            4,
            &[0; 16],
            &[0; 16],
            (4, 4),
            weight
        ));
    }

    fn averages_match_the_plain_ones() {
        let mut rng = Lcg(13);
        for _ in 0..20_000 {
            let (a, b) = (rng.line(), rng.line());
            assert_eq!(super::avg16(&a, &b), scalar::avg16(&a, &b));
            let (a, b) = (rng.line(), rng.line());
            assert_eq!(super::avg8(&a, &b), scalar::avg8(&a, &b));
        }
    }

    fn chroma_samples_match_the_plain_ones() {
        let mut rng = Lcg(14);
        for round in 0..40_000u32 {
            let (top, bottom) = (rng.line(), rng.line());
            let (xf, yf) = ((round % 8) as u8, (round / 8 % 8) as u8);
            assert_eq!(
                super::chroma8(&top, &bottom, xf, yf),
                scalar::chroma8(&top, &bottom, xf, yf),
                "xf {xf} yf {yf}"
            );
        }
    }

    fn chroma_blocks_at_the_plane_edges_match_the_plain_ones() {
        // Every place in a small plane, at every eighth offset and every
        // size a 4:2:0 partition has. The vector versions read nine bytes
        // from the start of each row and of the row after the last, and
        // refuse a block whose rows do not all hold them; the plain twin
        // reads one sample past the block. Where both take the block they
        // make the same samples, and neither writes outside it.
        if !cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
            return;
        }
        let mut rng = Lcg(31);
        let (stride, rows) = (20usize, 14usize);
        let plane: Vec<u8> = (0..stride * rows).map(|_| rng.sample()).collect();
        let dst_stride = 12;
        let mut taken_count = 0;
        for (w, h) in [(4, 2), (4, 4), (4, 8), (8, 4), (8, 8), (8, 2)] {
            for frac in (0..64u8).map(|i| (i % 8, i / 8)) {
                for y in 0..rows {
                    for x in 0..stride {
                        let block = super::Block {
                            src: &plane,
                            stride,
                            at: (x, y),
                            size: (w, h),
                        };
                        let fits = (y + h) * stride + x + 9 <= plane.len();
                        let mut fast = vec![7u8; dst_stride * 8];
                        let taken = super::chroma_block(&mut fast, dst_stride, block, frac);
                        assert_eq!(taken, fits, "chroma {w}x{h} at {x},{y} frac {frac:?}");
                        if !taken {
                            assert_eq!(fast, vec![7u8; dst_stride * 8]);
                            continue;
                        }
                        taken_count += 1;
                        let mut plain = vec![7u8; dst_stride * 8];
                        assert!(scalar::chroma_block(&mut plain, dst_stride, block, frac));
                        assert_eq!(fast, plain, "chroma {w}x{h} at {x},{y} frac {frac:?}");
                    }
                }
            }
        }
        assert!(taken_count > 50_000, "{taken_count}");
    }

    /// A row distance near the largest `usize` put the second row before
    /// the slice, where the sum that checks the last one wrapped to fit.
    fn rows_too_far_apart_to_count_are_refused_untouched() {
        let plane = [200u8; 32 * 24];
        let block = |at, size| super::Block {
            src: &plane,
            stride: 32,
            at,
            size,
        };
        let fresh = [7u8; 64];
        let mut all = fresh;
        let bi = super::BiWeight {
            w0: 32,
            w1: 32,
            shift: 6,
            offset: 0,
        };
        for back in [8usize, 16] {
            let stride = usize::MAX - (back - 1);
            let wide = block((4, 4), (back, 2));
            let dst = &mut all[32..48];
            assert!(!super::avg_block(dst, stride, &plane, &plane, (back, 2)));
            assert!(!super::weight_block(
                dst,
                stride,
                &plane,
                &plane,
                (back, 2),
                bi
            ));
            assert!(!super::luma_block(dst, stride, wide, (0, 0)));
            let narrow = block((4, 4), (8, 2));
            assert!(!super::chroma_block(dst, stride, narrow, (0, 0)));
            assert!(!super::luma_pair(dst, stride, (wide, (0, 0)), None));
            assert!(!super::chroma_pair(dst, stride, (narrow, (0, 0)), None));
        }
        // A source row that far down is not in the source either.
        if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
            let dst = &mut all[..];
            let far = block((40, usize::MAX), (8, 2));
            assert!(!super::luma_block(dst, 32, far, (0, 2)));
            assert!(!super::chroma_block(dst, 32, far, (0, 2)));
        }
        assert_eq!(all, fresh);
    }

    fn blocks_that_do_not_fit_are_refused_untouched() {
        let mut rng = Lcg(37);
        let (stride, rows) = (32usize, 24usize);
        let plane: Vec<u8> = (0..stride * rows).map(|_| rng.sample()).collect();
        let block = |size| super::Block {
            src: &plane,
            stride,
            at: (4, 4),
            size,
        };
        let fresh = vec![9u8; 16 * 16];
        // Sizes no routine takes, offsets past a quarter or an eighth, a
        // destination too short or with rows closer than the block is wide.
        let mut dst = fresh.clone();
        for size in [(0, 8), (12, 8), (16, 17), (32, 16)] {
            assert!(
                !super::luma_block(&mut dst, 16, block(size), (1, 1)),
                "{size:?}"
            );
        }
        if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
            assert!(!super::luma_block(&mut dst, 16, block((8, 0)), (1, 1)));
            assert!(!super::luma_block(&mut dst, 16, block((8, 8)), (4, 0)));
            assert!(!super::luma_block(&mut dst, 16, block((8, 8)), (0, 4)));
            assert!(!super::luma_block(&mut dst, 4, block((8, 8)), (2, 2)));
            assert!(!super::luma_block(
                &mut dst[..100],
                16,
                block((16, 16)),
                (2, 2)
            ));
            assert!(!super::chroma_block(&mut dst, 16, block((8, 8)), (8, 0)));
            assert!(!super::chroma_block(&mut dst, 16, block((8, 8)), (0, 8)));
            assert!(!super::chroma_block(&mut dst, 16, block((8, 3)), (1, 1)));
            assert!(!super::chroma_block(
                &mut dst[..60],
                16,
                block((8, 8)),
                (1, 1)
            ));
        }
        for size in [(0, 4), (4, 0), (6, 4), (16, 8)] {
            assert!(
                !super::chroma_block(&mut dst, 16, block(size), (3, 5)),
                "{size:?}"
            );
        }
        // A pair whose second block is another size, or lies past its
        // source, writes nothing, not even the first prediction.
        let far = super::Block {
            at: (4, rows - 4),
            ..block((8, 8))
        };
        let first = (block((8, 8)), (2, 2));
        assert!(!super::luma_pair(
            &mut dst,
            16,
            first,
            Some((block((16, 8)), (0, 0)))
        ));
        if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
            assert!(!super::luma_pair(&mut dst, 16, first, Some((far, (0, 2)))));
            assert!(!super::chroma_pair(
                &mut dst,
                16,
                first,
                Some((far, (0, 2)))
            ));
        }
        assert_eq!(dst, fresh);
        // Both chroma planes: a source plane too short for the block, or
        // a destination plane too short, and neither plane is written.
        let source = |cr: &'static [u8]| super::ChromaSource {
            cb: &plane,
            cr,
            stride,
            at: (4, 4),
            frac: (3, 5),
        };
        static SHORT: [u8; 40] = [1; 40];
        let (mut cb, mut cr) = (fresh.clone(), fresh.clone());
        assert!(!super::chroma_planes(
            (&mut cb, &mut cr),
            16,
            (8, 8),
            source(&SHORT),
            None
        ));
        let whole = super::ChromaSource {
            cr: &plane,
            ..source(&SHORT)
        };
        assert!(!super::chroma_planes(
            (&mut cb, &mut cr[..50]),
            16,
            (8, 8),
            whole,
            None
        ));
        assert!(!super::chroma_planes(
            (&mut cb, &mut cr),
            16,
            (8, 8),
            whole,
            Some(source(&SHORT))
        ));
        assert_eq!((&cb, &cr), (&fresh, &fresh));
        // Rows shorter than their destination.
        assert!(!super::avg_row(&mut dst[..20], &plane[..19], &plane[..40]));
        assert!(!super::avg_block(
            &mut dst,
            16,
            &plane[..63],
            &plane,
            (8, 8)
        ));
        assert!(!super::avg_block(
            &mut dst[..100],
            16,
            &plane,
            &plane,
            (8, 8)
        ));
        assert_eq!(dst, fresh);
    }

    fn averages_of_every_length_match_the_plain_ones() {
        // Lengths that leave every size of tail after the sixteens.
        let mut rng = Lcg(43);
        let a: Vec<u8> = (0..80).map(|_| rng.sample()).collect();
        let b: Vec<u8> = (0..80).map(|_| rng.sample()).collect();
        for n in 0..=64 {
            let (mut fast, mut plain) = (vec![3u8; n + 2], vec![3u8; n + 2]);
            assert!(super::avg_row(&mut fast[..n], &a, &b));
            assert!(scalar::avg_row(&mut plain[..n], &a, &b));
            assert_eq!(fast, plain, "average of {n}");
        }
        for (w, h) in [
            (1, 3),
            (2, 2),
            (3, 5),
            (5, 4),
            (7, 2),
            (9, 3),
            (13, 2),
            (15, 4),
            (16, 5),
            (4, 3),
            (8, 5),
            (12, 2),
        ] {
            let stride = 18;
            // A vector version may leave a width that is not a multiple of
            // four to its caller; the block is then as it was. One it takes
            // is the plain one's.
            let fresh = vec![3u8; stride * 5];
            let (mut fast, mut plain) = (fresh.clone(), fresh.clone());
            let taken = super::avg_block(&mut fast, stride, &a, &b, (w, h));
            assert!(taken || w % 4 != 0, "average {w}x{h}");
            assert!(scalar::avg_block(&mut plain, stride, &a, &b, (w, h)));
            assert_eq!(
                fast,
                if taken { plain } else { fresh.clone() },
                "average {w}x{h}"
            );
            let weight = super::BiWeight {
                w0: -37,
                w1: 101,
                shift: 6,
                offset: -3,
            };
            let (mut fast, mut plain) = (fresh.clone(), fresh.clone());
            let taken = super::weight_block(&mut fast, stride, &a, &b, (w, h), weight);
            assert!(taken || w % 4 != 0, "weights {w}x{h}");
            assert!(scalar::weight_block(
                &mut plain,
                stride,
                &a,
                &b,
                (w, h),
                weight
            ));
            assert_eq!(fast, if taken { plain } else { fresh }, "weights {w}x{h}");
        }
    }
}
