//! Strides so large that a row's place wraps past the end of `usize`: each
//! entry must refuse them, as its kernel goes on to form the place with a
//! pointer. In a release build the multiplication does not stop by itself,
//! so `cargo test --release` is the run that would fault.

use super::mc::{self, Filter};
use super::{lf, lf16, mc16, rows_fit, sad8, sad16};

/// Strides whose small multiples wrap to 0 or near it.
const HUGE: [usize; 6] = [
    1 << 63,
    1 << 62,
    1 << 61,
    usize::MAX / 15 + 1,
    usize::MAX / 3 + 1,
    usize::MAX,
];

#[test]
fn rows_that_wrap_do_not_fit() {
    assert!(rows_fit(100, 0, 10, 10, 10));
    assert!(!rows_fit(99, 0, 10, 10, 10));
    assert!(rows_fit(100, 90, usize::MAX, 10, 1));
    assert!(!rows_fit(100, 0, 0, 0, 0));
    assert!(!rows_fit(usize::MAX, usize::MAX, 0, 1, 1));
    for stride in HUGE {
        for rows in 2..=71 {
            assert!(!rows_fit(4096, 0, stride, 4, rows), "{stride} x {rows}");
        }
    }
}

#[test]
fn the_encoders_sums_refuse_strides_that_wrap() {
    let (a, b) = (vec![1u8; 4096], vec![2u8; 4096]);
    let (c, d) = (vec![1u16; 4096], vec![2u16; 4096]);
    for s in HUGE {
        for h in 2..=64 {
            for w in [8, 16, 32, 64] {
                for (sa, sb) in [(s, 64), (64, s)] {
                    assert_eq!(sad8::sad(&a, sa, &b, sb, w, h), None);
                    assert_eq!(sad8::sad4(&a, sa, [&b; 4], sb, w, h), None);
                    assert_eq!(sad8::sse(&a, sa, &b, sb, w, h), None);
                    assert_eq!(sad16::sad(&c, sa, &d, sb, w, h), None);
                    assert_eq!(sad16::sad4(&c, sa, [&d; 4], sb, w, h), None);
                    assert_eq!(sad16::sse(&c, sa, &d, sb, w, h), None);
                }
            }
        }
        for n in [4, 8, 16, 32, 64] {
            assert_eq!(sad8::satd(&a, s, &b, 64, n), None);
            assert_eq!(sad8::satd(&a, 64, &b, s, n), None);
        }
    }
}

#[test]
fn prediction_refuses_strides_that_wrap() {
    let f = Filter::new([-1, 6, -19, 78, 78, -19, 6, -1]);
    let mut tmp = vec![0u8; mc::TMP];
    let src = vec![1u8; 128 * 80];
    let src16 = vec![1u16; 128 * 80];
    for s in HUGE {
        for h in 2..=64 {
            for (dst_stride, src_stride) in [(s, 128), (64, s)] {
                for down in [None, Some(&f)] {
                    let mut dst = vec![9u8; 64 * 64];
                    assert!(!mc::predict(mc::Block {
                        dst: &mut dst,
                        dst_stride,
                        src: &src,
                        at: 128 * 4 + 4,
                        src_stride,
                        w: 8,
                        h,
                        fx: Some(&f),
                        fy: down,
                        avg: false,
                        tmp: &mut tmp,
                    }));
                    let mut dst = vec![9u16; 64 * 64];
                    assert!(!mc16::predict(mc16::Block {
                        dst: &mut dst,
                        dst_stride,
                        src: &src16,
                        at: 128 * 4 + 4,
                        src_stride,
                        w: 8,
                        h,
                        fx: Some(&f),
                        fy: down,
                        avg: false,
                        max: 1023,
                    }));
                }
            }
        }
    }
}

#[test]
fn the_loop_filter_refuses_strides_that_wrap() {
    let thr = lf::Thresh {
        blimit: 40,
        limit: 10,
        hev: 1,
    };
    for stride in HUGE {
        for wd in [lf::Wd::W4, lf::Wd::W16] {
            for vertical in [true, false] {
                assert!(!lf::filter(lf::Edge {
                    buf: &mut [100; 4096],
                    at: 64,
                    stride,
                    vertical,
                    wd: [Some(wd); 2],
                    thr: [thr; 2],
                }));
                assert!(!lf16::filter(lf16::Edge {
                    buf: &mut [400; 4096],
                    at: 64,
                    stride,
                    vertical,
                    wd: [Some(wd); 2],
                    thr: [thr; 2],
                    bd: 10,
                }));
            }
            assert!(!lf::filter32(lf::Edge32 {
                buf: &mut [100; 4096],
                at: 64,
                stride,
                wd: [Some(wd); 4],
                thr: [thr; 4],
            }));
        }
    }
}
