use super::*;

pub(crate) fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32).mul_add(2.0, -1.0)
        })
        .collect()
}

fn close(got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * b.abs().max(1.0),
            "{i}: {a} {b}"
        );
    }
}

/// A convolution as PyTorch defines it, one value at a time, channels last.
pub(crate) fn reference_conv(
    x: &[f32],
    s: Shape,
    spec: ConvSpec,
    weight: &[f32],
    bias: &[f32],
) -> (Vec<f32>, Shape) {
    let (h, w) = spec.output(s.h, s.w).unwrap();
    let out = Shape::new(s.n, h, w, spec.outputs);
    let (kh, kw) = spec.kernel;
    let g = spec.groups;
    let mut values = vec![0.0; out.len().unwrap()];
    for n in 0..s.n {
        if spec.transposed {
            let cout = spec.outputs / g;
            let cin = spec.inputs / g;
            for iy in 0..s.h {
                for ix in 0..s.w {
                    for ic in 0..spec.inputs {
                        let group = ic / cin;
                        let v = x[((n * s.h + iy) * s.w + ix) * s.c + ic];
                        for o in 0..cout {
                            let oc = group * cout + o;
                            for ky in 0..kh {
                                for kx in 0..kw {
                                    let oy = (iy * spec.stride.0 + ky * spec.dilation.0) as isize
                                        - spec.pads[0] as isize;
                                    let ox = (ix * spec.stride.1 + kx * spec.dilation.1) as isize
                                        - spec.pads[1] as isize;
                                    if oy < 0 || ox < 0 || oy as usize >= h || ox as usize >= w {
                                        continue;
                                    }
                                    let wv = weight[((ic * cout + o) * kh + ky) * kw + kx];
                                    values
                                        [((n * h + oy as usize) * w + ox as usize) * out.c + oc] +=
                                        v * wv;
                                }
                            }
                        }
                    }
                }
            }
            for p in 0..h * w {
                for oc in 0..out.c {
                    values[(n * h * w + p) * out.c + oc] += bias[oc];
                }
            }
            continue;
        }
        let cin = spec.inputs / g;
        let cout = spec.outputs / g;
        for y in 0..h {
            for xo in 0..w {
                for oc in 0..spec.outputs {
                    let group = oc / cout;
                    let mut sum = bias[oc];
                    for c in 0..cin {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let sy = (y * spec.stride.0 + ky * spec.dilation.0) as isize
                                    - spec.pads[0] as isize;
                                let sx = (xo * spec.stride.1 + kx * spec.dilation.1) as isize
                                    - spec.pads[1] as isize;
                                if sy < 0 || sx < 0 || sy as usize >= s.h || sx as usize >= s.w {
                                    continue;
                                }
                                let at = ((n * s.h + sy as usize) * s.w + sx as usize) * s.c
                                    + group * cin
                                    + c;
                                sum += x[at] * weight[((oc * cin + c) * kh + ky) * kw + kx];
                            }
                        }
                    }
                    values[((n * h + y) * w + xo) * out.c + oc] = sum;
                }
            }
        }
    }
    (values, out)
}

/// The convolutions every model uses, each shape against the reference.
pub(crate) fn conv_cases() -> Vec<(Shape, ConvSpec)> {
    let mut nonsquare = ConvSpec::square(4, 6, 1, 1, 0);
    nonsquare.kernel = (4, 3);
    nonsquare.stride = (4, 1);
    nonsquare.pads = [0, 1, 0, 1];
    let mut dilated = ConvSpec::square(5, 7, 3, 1, 2);
    dilated.dilation = (2, 2);
    let mut asymmetric = ConvSpec::square(3, 8, 5, 2, 0);
    asymmetric.pads = [1, 1, 2, 2];
    vec![
        (Shape::new(2, 9, 7, 3), ConvSpec::square(3, 5, 3, 1, 1)),
        (Shape::image(9, 11, 3), ConvSpec::square(3, 16, 3, 2, 1)),
        (Shape::image(8, 8, 6), ConvSpec::square(6, 4, 1, 1, 0)),
        (Shape::image(14, 14, 3), ConvSpec::square(3, 8, 14, 14, 0)),
        (
            Shape::image(12, 10, 12),
            ConvSpec::square(12, 9, 3, 1, 1).grouped(3),
        ),
        (
            Shape::image(10, 9, 8),
            ConvSpec::square(8, 8, 3, 1, 1).grouped(8),
        ),
        (
            Shape::image(10, 9, 8),
            ConvSpec::square(8, 8, 5, 2, 2).grouped(8),
        ),
        (
            Shape::image(10, 9, 8),
            ConvSpec::square(8, 8, 7, 1, 3).grouped(8),
        ),
        (Shape::image(16, 5, 4), nonsquare),
        (Shape::image(9, 9, 5), dilated),
        (Shape::image(13, 11, 3), asymmetric),
        (Shape::image(5, 6, 8), ConvSpec::transposed(8, 4, 2, 2, 0)),
        (Shape::image(5, 6, 8), ConvSpec::transposed(8, 4, 4, 4, 0)),
        (Shape::image(5, 6, 8), ConvSpec::transposed(8, 6, 4, 2, 1)),
    ]
}

#[test]
fn convolutions_match_one_value_at_a_time() {
    let mut cpu = Cpu;
    for (i, (shape, spec)) in conv_cases().into_iter().enumerate() {
        let x = noise(shape.len().unwrap(), i as u64);
        let weight = noise(spec.weights(), 100 + i as u64);
        let bias = noise(spec.outputs, 200 + i as u64);
        let conv = cpu
            .conv_weights(spec, &weight, Some(&bias), Post::default())
            .unwrap();
        let input = cpu.tensor(&x, shape).unwrap();
        let got = cpu.conv(&conv, &input, None).unwrap();
        let (want, out) = reference_conv(&x, shape, spec, &weight, &bias);
        assert_eq!(cpu.shape(&got), out, "case {i}");
        close(&cpu.read(&got).unwrap(), &want, 1e-5);
    }
}

#[test]
fn a_convolution_finishes_with_bias_scale_residual_then_activation() {
    let mut cpu = Cpu;
    let spec = ConvSpec::square(2, 3, 1, 1, 0);
    let weight = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let post = Post {
        act: Act::Prelu,
        slopes: Some(vec![0.5, 0.25, 0.1]),
        scale: Some(vec![2.0, 1.0, 1.0]),
    };
    let conv = cpu
        .conv_weights(spec, &weight, Some(&[0.0, 0.0, -10.0]), post)
        .unwrap();
    let x = cpu.tensor(&[1.0, -2.0], Shape::image(1, 1, 2)).unwrap();
    let r = cpu.tensor(&[1.0, 1.0, 1.0], Shape::image(1, 1, 3)).unwrap();
    let got = cpu
        .read(&cpu.clone().conv(&conv, &x, Some(&r)).unwrap())
        .unwrap();
    // (1 * 2 + 1) = 3; (-2 + 1) = -1 → -0.25; (-1 - 10 + 1) = -10 → -1.
    close(&got, &[3.0, -0.25, -1.0], 1e-6);
}

#[test]
fn a_deformable_convolution_with_no_offsets_is_the_convolution() {
    let mut cpu = Cpu;
    let shape = Shape::image(7, 6, 4);
    let spec = ConvSpec::square(4, 5, 3, 1, 1);
    let x = noise(shape.len().unwrap(), 1);
    let weight = noise(spec.weights(), 2);
    let conv = cpu
        .conv_weights(spec, &weight, None, Post::default())
        .unwrap();
    let input = cpu.tensor(&x, shape).unwrap();
    let offsets = cpu
        .tensor(&vec![0.0; 7 * 6 * 18], Shape::image(7, 6, 18))
        .unwrap();
    let ones = cpu
        .tensor(&vec![1.0; 7 * 6 * 9], Shape::image(7, 6, 9))
        .unwrap();
    let got = cpu.deform(&conv, &input, &offsets, &ones).unwrap();
    let (want, _) = reference_conv(&x, shape, spec, &weight, &[0.0; 5]);
    close(&cpu.read(&got).unwrap(), &want, 1e-5);
    // A whole pixel down for every tap is the convolution with its zero
    // row moved from the top to the bottom.
    let mut down = vec![0.0; 7 * 6 * 18];
    for pixel in down.chunks_mut(18) {
        for k in 0..9 {
            pixel[2 * k] = 1.0;
        }
    }
    let offsets = cpu.tensor(&down, Shape::image(7, 6, 18)).unwrap();
    let got = cpu.deform(&conv, &input, &offsets, &ones).unwrap();
    let mut lower = spec;
    lower.pads = [0, 1, 2, 1];
    let (want, _) = reference_conv(&x, shape, lower, &weight, &[0.0; 5]);
    close(&cpu.read(&got).unwrap(), &want, 1e-5);
}

#[test]
fn resizes_sample_where_pytorch_samples() {
    let mut cpu = Cpu;
    let x = cpu.tensor(&[0.0, 4.0], Shape::image(1, 2, 1)).unwrap();
    let read = |cpu: &mut Cpu, mode| {
        let t = cpu.resize(&x, 1, 4, mode).unwrap();
        cpu.read(&t).unwrap()
    };
    close(
        &read(
            &mut cpu,
            Resize::Bilinear {
                align_corners: false,
            },
        ),
        &[0.0, 1.0, 3.0, 4.0],
        1e-6,
    );
    close(
        &read(
            &mut cpu,
            Resize::Bilinear {
                align_corners: true,
            },
        ),
        &[0.0, 4.0 / 3.0, 8.0 / 3.0, 4.0],
        1e-6,
    );
    close(&read(&mut cpu, Resize::Nearest), &[0.0, 0.0, 4.0, 4.0], 0.0);
    // A flat map stays flat, and a map resized to its own size is itself.
    let flat = cpu.tensor(&[2.0; 12], Shape::image(3, 4, 1)).unwrap();
    let t = cpu
        .resize(&flat, 7, 5, Resize::Bicubic { a: -0.75 })
        .unwrap();
    close(&cpu.read(&t).unwrap(), &[2.0; 35], 1e-6);
    let values = noise(12, 3);
    let same = cpu.tensor(&values, Shape::image(3, 4, 1)).unwrap();
    let t = cpu
        .resize(&same, 3, 4, Resize::Bicubic { a: -0.75 })
        .unwrap();
    close(&cpu.read(&t).unwrap(), &values, 1e-6);
    let wide = noise(3 * 4 * 5, 4);
    let a = cpu.tensor(&wide, Shape::image(3, 4, 5)).unwrap();
    let t = cpu
        .resize(
            &a,
            6,
            8,
            Resize::Bilinear {
                align_corners: false,
            },
        )
        .unwrap();
    let (want, _) = crate::resize_bilinear(&wide, crate::Size::new(3, 4, 5), 6, 8).unwrap();
    close(&cpu.read(&t).unwrap(), &want, 1e-6);
}

#[test]
fn a_permute_is_a_pixel_shuffle() {
    let mut cpu = Cpu;
    // PyTorch's pixel shuffle of 2: channel c * 4 + i * 2 + j goes to
    // (2y + i, 2x + j), channel c.
    let s = Shape::image(2, 3, 8);
    let x = noise(s.len().unwrap(), 5);
    let t = cpu.tensor(&x, s).unwrap();
    // Seen as h, w, c, i, j: put as h, i, w, j, c.
    let out = Shape::image(4, 6, 2);
    let got = cpu
        .permute(&t, [1, 2, 3, 2, 2, 2], [0, 1, 4, 2, 5, 3], out)
        .unwrap();
    let got = cpu.read(&got).unwrap();
    for y in 0..4 {
        for xo in 0..6 {
            for c in 0..2 {
                let (i, j) = (y % 2, xo % 2);
                let want = x[((y / 2) * 3 + xo / 2) * 8 + c * 4 + i * 2 + j];
                assert_eq!(got[(y * 6 + xo) * 2 + c], want);
            }
        }
    }
}

#[test]
fn the_small_operations_do_what_they_say() {
    let mut cpu = Cpu;
    let s = Shape::image(2, 3, 2);
    let x = cpu
        .tensor(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            s,
        )
        .unwrap();
    let per = cpu.tensor(&[10.0, 100.0], Shape::image(1, 1, 2)).unwrap();
    let t = cpu.binary(Binary::Mul, &x, &per).unwrap();
    assert_eq!(cpu.read(&t).unwrap()[..4], [10.0, 200.0, 30.0, 400.0]);
    let t = cpu.mean_pool(&x, 1, 1).unwrap();
    close(&cpu.read(&t).unwrap(), &[6.0, 7.0], 1e-6);
    let t = cpu.max_pool(&x, (2, 2), (2, 2), [0; 4]).unwrap();
    assert_eq!(cpu.read(&t).unwrap(), [9.0, 10.0]);
    let t = cpu.pad(&x, [1, 0, 0, 0], Fill::Reflect).unwrap();
    assert_eq!(
        cpu.read(&t).unwrap()[..6],
        [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    );
    let t = cpu.roll(&x, 0, 1).unwrap();
    assert_eq!(cpu.read(&t).unwrap()[..6], [5.0, 6.0, 1.0, 2.0, 3.0, 4.0]);
    let t = cpu.crop(&x, 1, 1, 1, 2).unwrap();
    assert_eq!(cpu.read(&t).unwrap(), [9.0, 10.0, 11.0, 12.0]);
    let one = cpu.channels(&x, 1, 1).unwrap();
    let both = cpu.concat(&[&one, &one]).unwrap();
    assert_eq!(cpu.read(&both).unwrap()[..4], [2.0, 2.0, 4.0, 4.0]);
    let t = cpu.group_norm(&x, 2, 0.0).unwrap();
    let normed = cpu.read(&t).unwrap();
    let mean: f32 = normed.iter().step_by(2).sum::<f32>() / 6.0;
    assert!(mean.abs() < 1e-5);
    // An identity grid with corners aligned reads the map back.
    let mut grid = Vec::new();
    for y in 0..2 {
        for xo in 0..3 {
            grid.extend([xo as f32 - 1.0, y as f32 * 2.0 - 1.0]);
        }
    }
    let g = cpu.tensor(&grid, Shape::image(2, 3, 2)).unwrap();
    let t = cpu.grid_sample(&x, &g, true, Outside::Border).unwrap();
    close(&cpu.read(&t).unwrap(), &cpu.read(&x).unwrap(), 1e-6);
    let cos = cpu.tensor(&[0.0], Shape::image(1, 1, 1)).unwrap();
    let sin = cpu.tensor(&[1.0], Shape::image(1, 1, 1)).unwrap();
    let t = cpu.rotary(&x, &cos, &sin).unwrap();
    assert_eq!(cpu.read(&t).unwrap()[..2], [-2.0, 1.0]);
}

#[test]
fn a_batched_product_matches_one_value_at_a_time() {
    let mut cpu = Cpu;
    let (m, k, n) = (5, 7, 3);
    let a = noise(2 * 3 * m * k, 6);
    let b = noise(2 * 3 * k * n, 7);
    let ta = cpu.tensor(&a, Shape::new(2, 3, m, k)).unwrap();
    for transposed in [false, true] {
        let shape = if transposed {
            Shape::new(2, 3, n, k)
        } else {
            Shape::new(2, 3, k, n)
        };
        let tb = cpu.tensor(&b, shape).unwrap();
        let got = cpu.matmul(&ta, &tb, transposed).unwrap();
        let got = cpu.read(&got).unwrap();
        for batch in 0..6 {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0;
                    for l in 0..k {
                        let bv = if transposed {
                            b[batch * n * k + j * k + l]
                        } else {
                            b[batch * k * n + l * n + j]
                        };
                        sum += a[batch * m * k + i * k + l] * bv;
                    }
                    assert!((got[batch * m * n + i * n + j] - sum).abs() < 1e-5);
                }
            }
        }
    }
}

/// Attention taken a share of the queries at a time, with maps for some
/// heads or images only, is attention taken all at once.
#[test]
fn attention_in_row_parts_is_attention_at_once() {
    let mut b = Cpu;
    let (q_shape, kv_shape) = (Shape::new(2, 3, 23, 8), Shape::new(2, 1, 17, 8));
    let q = b
        .tensor(&noise(q_shape.len().unwrap(), 1), q_shape)
        .unwrap();
    let k = b
        .tensor(&noise(kv_shape.len().unwrap(), 2), kv_shape)
        .unwrap();
    let v = b
        .tensor(&noise(kv_shape.len().unwrap(), 3), kv_shape)
        .unwrap();
    let bias_shape = Shape::new(1, 3, 23, 17);
    let bias = b
        .tensor(&noise(bias_shape.len().unwrap(), 4), bias_shape)
        .unwrap();
    let want = b.attention(&q, &k, &v, &[&bias]).unwrap();
    let want = b.read(&want).unwrap();
    for rows in [1, 5, 22, 23] {
        let got = in_row_parts(&mut b, &q, &[&bias], rows, |b, q, extra| {
            b.attention(q, &k, &v, extra)
        })
        .unwrap();
        assert_eq!(b.shape(&got), q_shape);
        close(&b.read(&got).unwrap(), &want, 1e-6);
    }
    assert_eq!(rows_within(q_shape, kv_shape, 6 * 17 * 5), 5);
    assert_eq!(rows_within(q_shape, kv_shape, 1), 1);
}

#[test]
fn one_a_is_used_for_every_b() {
    let mut cpu = Cpu;
    let (m, k, n) = (4, 6, 5);
    let a = noise(m * k, 8);
    let b = noise(2 * 3 * k * n, 9);
    let ta = cpu.tensor(&a, Shape::new(1, 1, m, k)).unwrap();
    for transposed in [false, true] {
        let shape = if transposed {
            Shape::new(2, 3, n, k)
        } else {
            Shape::new(2, 3, k, n)
        };
        let tb = cpu.tensor(&b, shape).unwrap();
        let got = cpu.matmul(&ta, &tb, transposed).unwrap();
        assert_eq!(cpu.shape(&got), Shape::new(2, 3, m, n));
        let got = cpu.read(&got).unwrap();
        for batch in 0..6 {
            for i in 0..m {
                for j in 0..n {
                    let sum: f32 = (0..k)
                        .map(|l| {
                            let bv = if transposed {
                                b[batch * n * k + j * k + l]
                            } else {
                                b[batch * k * n + l * n + j]
                            };
                            a[i * k + l] * bv
                        })
                        .sum();
                    assert!((got[batch * m * n + i * n + j] - sum).abs() < 1e-5);
                }
            }
        }
    }
}
