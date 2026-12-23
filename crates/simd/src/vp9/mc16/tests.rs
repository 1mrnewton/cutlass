use super::super::filters::{ROWS, extremes, row, turned};
use super::{Block, Filter, predict, predict_scalar, predict_with};

#[test]
fn matches_the_scalar_twin() {
    let mut seed = 1u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        seed >> 8
    };
    let stride = 100;
    let mut ran_count = 0;
    let cases = 4000;
    for case in 0..cases {
        let bd = if case % 2 == 0 { 10 } else { 12 };
        let max = (1u16 << bd) - 1;
        // Extremes (alternating 0 and max, all max), then random.
        let src: Vec<u16> = (0..stride * 90)
            .map(|i| match case % 4 {
                0 => [0, max][i % 2],
                1 => [max, 0, 0, max][(i / 3) % 4],
                _ => (rnd() as u16) & max,
            })
            .collect();
        let w = [4, 8, 16, 32, 64][case % 5];
        let h = [4, 8, 16, 32, 64, 2, 1, 3, 5][(rnd() % 9) as usize];
        let pick = |r: u32| (!r.is_multiple_of(5)).then(|| Filter::new(row(r / 5)));
        let fx = pick(rnd());
        let fy = pick(rnd());
        let avg = rnd() % 2 == 0;
        let at = 4 * stride + 4;
        let init: Vec<u16> = (0..64 * 64).map(|_| (rnd() as u16) & max).collect();
        let mut want = init.clone();
        predict_scalar(Block {
            dst: &mut want,
            dst_stride: 64,
            src: &src,
            at,
            src_stride: stride,
            w,
            h,
            fx: fx.as_ref(),
            fy: fy.as_ref(),
            avg,
            max,
        });
        // The AVX2 kernels, and the AVX-VNNI ones where the CPU has them.
        for vnni in [false, true] {
            let mut got = init.clone();
            let ran = predict_with(
                Block {
                    dst: &mut got,
                    dst_stride: 64,
                    src: &src,
                    at,
                    src_stride: stride,
                    w,
                    h,
                    fx: fx.as_ref(),
                    fy: fy.as_ref(),
                    avg,
                    max,
                },
                vnni,
            );
            if !ran {
                continue;
            }
            ran_count += usize::from(!vnni);
            assert_eq!(
                got, want,
                "case {case} w {w} h {h} {fx:?} {fy:?} avg {avg} vnni {vnni}"
            );
        }
    }
    if super::super::avx2() {
        assert_eq!(ran_count, cases);
    }
}

/// A block whose reads would pass the end of `src` is left to the caller.
#[test]
fn refuses_what_does_not_fit() {
    let src = vec![0u16; 64 * 20];
    let mut dst = vec![0u16; 64 * 16];
    let f = Filter::new(ROWS[8]);
    let b = Block {
        dst: &mut dst,
        dst_stride: 64,
        src: &src,
        at: 64 * 10,
        src_stride: 64,
        w: 16,
        h: 16,
        fx: Some(&f),
        fy: Some(&f),
        avg: false,
        max: 1023,
    };
    assert!(!predict(b));
}

/// Every filter row a stream can name, on every pattern of the darkest and
/// the brightest sample, across, down and both.
#[test]
fn every_real_filter_is_exact_on_the_extremes() {
    const STRIDE: usize = 272;

    for max in [1023u16, 4095] {
        let rows = extremes(STRIDE, STRIDE, max);
        let columns = turned(&rows, STRIDE);
        for taps in ROWS {
            let f = Filter::new(taps);
            let f = Some(&f);
            for (name, src, fx, fy) in [
                ("across", &rows, f, None),
                ("down the columns", &columns, None, f),
                ("both", &rows, f, f),
                ("both, on columns", &columns, f, f),
            ] {
                // All 256 patterns: along the columns for a pass down, down
                // the rows for one across.
                let along = name.ends_with("columns");
                for (w, at) in [4, 8, 16, 32, 64].into_iter().flat_map(|w| {
                    (0..if along { 256 / w } else { 4 }).map(move |band| {
                        let at = if along {
                            4 * STRIDE + 4 + band * w
                        } else {
                            (4 + band * 64) * STRIDE + 4
                        };
                        (w, at)
                    })
                }) {
                    let h = if along { 16 } else { 64 };
                    let mut want = vec![7u16; 64 * 64];
                    predict_scalar(Block {
                        dst: &mut want,
                        dst_stride: 64,
                        src,
                        at,
                        src_stride: STRIDE,
                        w,
                        h,
                        fx,
                        fy,
                        avg: false,
                        max,
                    });
                    for vnni in [false, true] {
                        let mut got = vec![7u16; 64 * 64];
                        let ran = predict_with(
                            Block {
                                dst: &mut got,
                                dst_stride: 64,
                                src,
                                at,
                                src_stride: STRIDE,
                                w,
                                h,
                                fx,
                                fy,
                                avg: false,
                                max,
                            },
                            vnni,
                        );
                        assert_eq!(ran, super::super::avx2());
                        if ran {
                            assert_eq!(
                                got, want,
                                "{name} {taps:?} max {max} w {w} at {at} vnni {vnni}"
                            );
                        }
                    }
                }
            }
        }
    }
}
