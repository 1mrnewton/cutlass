use super::super::filters::{ROWS, extremes, row, turned};
use super::{Block, Filter, predict, predict_scalar};

#[test]
fn matches_the_scalar_twin() {
    let mut seed = 1u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        seed >> 8
    };
    let stride = 100;
    let mut ran_count = 0;
    let mut tmp = vec![0u8; super::TMP];
    for case in 0..2000 {
        let src: Vec<u8> = (0..stride * 90)
            .map(|i| {
                if case % 3 == 0 {
                    [0u8, 255][i % 2]
                } else {
                    (rnd() & 255) as u8
                }
            })
            .collect();
        let w = [4, 8, 16, 32, 64][case % 5];
        let h = [4, 8, 16, 32, 64, 2, 1][(rnd() % 7) as usize].min(64);
        let pick = |r: u32| (!r.is_multiple_of(5)).then(|| Filter::new(row(r / 5)));
        let fx = pick(rnd());
        let fy = pick(rnd());
        let avg = rnd() % 2 == 0;
        let at = 4 * stride + 4;
        let init: Vec<u8> = (0..64 * 64).map(|_| (rnd() & 255) as u8).collect();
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
            tmp: &mut tmp,
        });
        let mut got = init.clone();
        let ran = predict(Block {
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
            tmp: &mut tmp,
        });
        if !ran {
            continue;
        }
        ran_count += 1;
        assert_eq!(got, want, "case {case} w {w} h {h} {fx:?} {fy:?} avg {avg}");
    }
    if super::super::avx2() {
        assert_eq!(ran_count, 2000);
    }
}

/// Every filter row a stream can name, on every pattern of the darkest and
/// the brightest sample, across, down and both.
#[test]
fn every_real_filter_is_exact_on_the_extremes() {
    const STRIDE: usize = 272;
    let mut tmp = vec![0u8; super::TMP];
    let rows = extremes(STRIDE, STRIDE, 255u8);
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
                let mut want = vec![7u8; 64 * 64];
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
                    tmp: &mut tmp,
                });
                let mut got = vec![7u8; 64 * 64];
                let ran = predict(Block {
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
                    tmp: &mut tmp,
                });
                // A tap of 128 is not a signed byte: the caller copies.
                assert_eq!(ran, super::super::avx2() && !taps.contains(&128));
                if ran {
                    assert_eq!(got, want, "{name} {taps:?} w {w} at {at}");
                }
            }
        }
    }
}
