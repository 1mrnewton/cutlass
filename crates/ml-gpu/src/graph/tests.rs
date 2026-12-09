//! Each graph operation on the GPU held to the CPU backend's answer.

use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Fill, Outside, Post, Resize, Shape};

use std::sync::Arc;

use super::GpuGraph;
use crate::Gpu;

fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32).mul_add(2.0, -1.0)
        })
        .collect()
}

/// A graph reducing through subgroups where the GPU has them, one whose
/// shaders for subgroups are told to fall back to shared memory, and one
/// reducing through shared memory as a GPU without subgroups does.
const GRAPHS: [fn(Arc<Gpu>) -> GpuGraph; 3] = [
    GpuGraph::new,
    GpuGraph::shared_memory,
    GpuGraph::without_subgroups,
];

fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::open() {
        Ok(gpu) => Some(Arc::new(gpu)),
        Err(error) if std::env::var_os("CUTLASS_REQUIRE_GPU").is_some() => panic!("{error}"),
        Err(error) => {
            eprintln!("skipped: {error}");
            None
        }
    }
}

/// The largest difference, against the largest value wanted.
fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().fold(0.0f32, |t, v| t.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0.0f32, |w, (g, v)| w.max((g - v).abs()))
        / top.max(1e-6)
}

/// How far from the CPU a graph storing its maps in f16 may be, against
/// the largest value wanted: each value is rounded to f16 going in and
/// coming out, at most 2⁻¹¹ (4.9e-4) of itself each time, and a sum over
/// the noise's values carries its inputs' roundings, which mostly cancel.
/// Five such roundings of the largest value.
const HALF_STORED: f32 = 2.5e-3;

/// Runs `f` on the CPU and the GPU and compares what it reads back: on a
/// graph storing f32 within `$within`, then on one storing f16 within
/// that or [`HALF_STORED`], whichever is more, or within `half $half`
/// where it is given.
macro_rules! both {
    ($gpu:expr, $what:expr, $within:expr, half $half:expr, |$b:ident| $body:expr) => {
        both!($gpu, GpuGraph::new, $what, $within, $half, |$b| $body)
    };
    ($gpu:expr, $what:expr, $within:expr, |$b:ident| $body:expr) => {
        both!($gpu, GpuGraph::new, $what, $within, HALF_STORED, |$b| $body)
    };
    ($gpu:expr, $make:path, $what:expr, $within:expr, |$b:ident| $body:expr) => {
        both!($gpu, $make, $what, $within, HALF_STORED, |$b| $body)
    };
    ($gpu:expr, $make:path, $what:expr, $within:expr, $half:expr, |$b:ident| $body:expr) => {{
        let want = {
            let mut cpu = Cpu;
            let $b = &mut cpu;
            let t = $body;
            $b.read(&t).unwrap()
        };
        for half in [false, true] {
            let got = {
                let mut graph = $make(Arc::clone($gpu));
                if half {
                    graph = graph.storing_half();
                }
                let $b = &mut graph;
                let t = $body;
                $b.read(&t).unwrap()
            };
            let off = worst(&got, &want);
            let within = if half {
                f32::max($within, $half)
            } else {
                $within
            };
            assert!(off <= within, "{}, f16 stored {half}: {off}", $what);
        }
    }};
}

fn conv_cases() -> Vec<(ConvSpec, Shape)> {
    let mut grouped = ConvSpec::square(6, 9, 3, 1, 1).grouped(3);
    grouped.pads = [1, 0, 2, 1];
    let mut tall = ConvSpec::square(5, 7, 1, 1, 0);
    tall.kernel = (4, 3);
    tall.stride = (4, 1);
    tall.pads = [0, 1, 0, 1];
    let mut dilated = ConvSpec::square(8, 16, 3, 1, 2);
    dilated.dilation = (2, 2);
    vec![
        (ConvSpec::square(3, 16, 3, 2, 1), Shape::new(2, 17, 15, 3)),
        (ConvSpec::square(64, 64, 3, 1, 1), Shape::new(1, 33, 70, 64)),
        (ConvSpec::square(48, 130, 1, 1, 0), Shape::new(1, 9, 31, 48)),
        (ConvSpec::square(20, 24, 1, 2, 0), Shape::new(1, 9, 31, 20)),
        (grouped, Shape::new(1, 11, 13, 6)),
        (
            ConvSpec::square(32, 32, 3, 1, 1).grouped(32),
            Shape::new(2, 12, 9, 32),
        ),
        (
            ConvSpec::square(16, 16, 5, 2, 2).grouped(16),
            Shape::new(1, 13, 14, 16),
        ),
        (
            ConvSpec::square(8, 8, 7, 1, 3).grouped(8),
            Shape::new(1, 15, 16, 8),
        ),
        // Depthwise with channels not in fours, one at a time.
        (
            ConvSpec::square(6, 6, 3, 2, 1).grouped(6),
            Shape::new(1, 9, 10, 6),
        ),
        (tall, Shape::new(1, 16, 9, 5)),
        (dilated, Shape::new(1, 14, 12, 8)),
        (ConvSpec::square(3, 24, 14, 14, 0), Shape::new(1, 28, 42, 3)),
        (
            ConvSpec::transposed(16, 8, 2, 2, 0),
            Shape::new(1, 7, 9, 16),
        ),
        (
            ConvSpec::transposed(12, 6, 4, 4, 0),
            Shape::new(1, 5, 6, 12),
        ),
        (
            ConvSpec::transposed(10, 4, 4, 2, 1),
            Shape::new(2, 6, 7, 10),
        ),
        // Few rows and long sums, four rows a workgroup: a squeeze and
        // excitation's 1x1 on one pixel, a deep 1x1 and 3x3s on a small map.
        (
            ConvSpec::square(960, 240, 1, 1, 0),
            Shape::new(1, 1, 1, 960),
        ),
        (
            ConvSpec::square(672, 130, 1, 1, 0),
            Shape::new(1, 8, 14, 672),
        ),
        (ConvSpec::square(64, 48, 3, 1, 1), Shape::new(2, 5, 7, 64)),
        (
            ConvSpec::square(128, 96, 3, 2, 1).grouped(2),
            Shape::new(1, 6, 5, 128),
        ),
        // 32 outputs or fewer over many rows, every column an invocation:
        // channels one at a time and four, eight columns, sixteen and 32,
        // a 1x1, a stride, groups, and rows not filling the last
        // workgroup.
        (ConvSpec::square(35, 8, 3, 1, 1), Shape::new(1, 61, 77, 35)),
        (ConvSpec::square(64, 16, 3, 1, 1), Shape::new(2, 40, 51, 64)),
        (
            ConvSpec::square(32, 13, 5, 2, 2),
            Shape::new(1, 130, 129, 32),
        ),
        (ConvSpec::square(24, 3, 1, 1, 0), Shape::new(1, 70, 61, 24)),
        (
            ConvSpec::square(24, 30, 3, 1, 1).grouped(2),
            Shape::new(1, 66, 64, 24),
        ),
        (ConvSpec::square(6, 1, 1, 1, 0), Shape::new(1, 99, 50, 6)),
        (ConvSpec::square(64, 32, 3, 1, 1), Shape::new(1, 40, 30, 64)),
        (ConvSpec::square(10, 20, 3, 1, 1), Shape::new(1, 40, 41, 10)),
        // Few tiles and long sums: four channels a load and one.
        (
            ConvSpec::square(160, 40, 5, 1, 2),
            Shape::new(1, 20, 30, 160),
        ),
        (
            ConvSpec::square(130, 70, 3, 1, 1),
            Shape::new(1, 16, 20, 130),
        ),
        // Few rows with many steps, cut into runs: windows, plain rows,
        // a run of steps that ends part way through a tap, two images.
        (ConvSpec::square(256, 40, 3, 1, 1), Shape::new(1, 9, 7, 256)),
        (
            ConvSpec::square(1536, 64, 1, 1, 0),
            Shape::new(1, 5, 6, 1536),
        ),
        (ConvSpec::square(200, 16, 3, 1, 1), Shape::new(1, 8, 8, 200)),
        (ConvSpec::square(768, 70, 3, 2, 1), Shape::new(2, 7, 9, 768)),
        // At most 4 outputs over many pixels, a value to an invocation.
        (ConvSpec::square(3, 4, 3, 1, 1), Shape::new(1, 130, 128, 3)),
        (ConvSpec::square(9, 1, 3, 1, 1), Shape::new(1, 128, 130, 9)),
        (
            ConvSpec::square(20, 2, 1, 1, 0),
            Shape::new(1, 260, 130, 20),
        ),
        (ConvSpec::square(5, 3, 3, 2, 1), Shape::new(2, 260, 130, 5)),
    ]
}

#[test]
fn convolutions_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let posts = [
        Post::default(),
        Post::act(Act::Relu),
        Post::act(Act::Leaky(0.2)),
        Post::act(Act::Gelu),
        Post::act(Act::HardSwish),
    ];
    for (i, (spec, input)) in conv_cases().into_iter().enumerate() {
        let weight = noise(spec.weights(), 10 + i as u64);
        let bias = noise(spec.outputs, 20 + i as u64);
        let x = noise(input.len().unwrap(), 30 + i as u64);
        let mut post = posts[i % posts.len()].clone();
        if i % 3 == 1 {
            post.scale = Some(noise(spec.outputs, 40 + i as u64));
        }
        if i % 4 == 2 {
            post.act = Act::Prelu;
            post.slopes = Some(noise(spec.outputs, 50 + i as u64));
        }
        let (oh, ow) = spec.output(input.h, input.w).unwrap();
        let out = Shape::new(input.n, oh, ow, spec.outputs);
        let residual = (i % 2 == 0).then(|| noise(out.len().unwrap(), 60 + i as u64));
        both!(&gpu, format!("conv {i} {spec:?}"), 2e-5, |b| {
            let conv = b
                .conv_weights(spec, &weight, Some(&bias), post.clone())
                .unwrap();
            let t = b.tensor(&x, input).unwrap();
            let r = residual.as_ref().map(|r| b.tensor(r, out).unwrap());
            b.conv(&conv, &t, r.as_ref()).unwrap()
        });
        // Half precision: values near one, sums of up to 576 products.
        both!(&gpu, GpuGraph::half, format!("half conv {i}"), 1e-2, |b| {
            let conv = b
                .conv_weights(spec, &weight, Some(&bias), post.clone())
                .unwrap();
            let t = b.tensor(&x, input).unwrap();
            let r = residual.as_ref().map(|r| b.tensor(r, out).unwrap());
            b.conv(&conv, &t, r.as_ref()).unwrap()
        });
    }
}

#[test]
fn a_deformable_convolution_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    // Channels in fours are read as the multiply loads them (and in half
    // precision too), in sixteens with each tap's corners worked out once,
    // six through a strip of laid-out windows. Two images, outputs past one
    // tile of 64, and offsets that reach past the edge.
    for (side, pad, channels, outputs, images) in [
        (3, 1, 12, 20, 1),
        (3, 1, 16, 20, 1),
        (1, 0, 12, 20, 1),
        (7, 3, 12, 20, 1),
        (3, 1, 6, 20, 1),
        (7, 3, 64, 130, 2),
    ] {
        let spec = ConvSpec::square(channels, outputs, side, 1, pad);
        let input = Shape::new(images, 10, 11, channels);
        let taps = side * side;
        let weight = noise(spec.weights(), 1);
        let bias = noise(outputs, 2);
        let x = noise(input.len().unwrap(), 3);
        let offsets: Vec<f32> = noise(images * 10 * 11 * 2 * taps, 4)
            .iter()
            .map(|v| v * 3.0)
            .collect();
        let mask: Vec<f32> = noise(images * 10 * 11 * taps, 5)
            .iter()
            .map(|v| v.abs())
            .collect();
        let post = Post {
            scale: Some(noise(outputs, 6)),
            ..Post::act(Act::Relu)
        };
        let what = format!("deform {side} of {channels} to {outputs}");
        both!(&gpu, what.clone(), 2e-5, |b| {
            let conv = b
                .conv_weights(spec, &weight, Some(&bias), post.clone())
                .unwrap();
            let t = b.tensor(&x, input).unwrap();
            let o = b
                .tensor(&offsets, Shape::new(images, 10, 11, 2 * taps))
                .unwrap();
            let m = b.tensor(&mask, Shape::new(images, 10, 11, taps)).unwrap();
            b.deform(&conv, &t, &o, &m).unwrap()
        });
        both!(&gpu, GpuGraph::half, format!("half {what}"), 1e-2, |b| {
            let conv = b
                .conv_weights(spec, &weight, Some(&bias), post.clone())
                .unwrap();
            let t = b.tensor(&x, input).unwrap();
            let o = b
                .tensor(&offsets, Shape::new(images, 10, 11, 2 * taps))
                .unwrap();
            let m = b.tensor(&mask, Shape::new(images, 10, 11, taps)).unwrap();
            b.deform(&conv, &t, &o, &m).unwrap()
        });
    }
}

#[test]
fn elementwise_operations_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let a_shape = Shape::new(2, 5, 7, 6);
    let a = noise(a_shape.len().unwrap(), 1);
    for (b_shape, op) in [
        (a_shape, Binary::Add),
        (Shape::new(1, 1, 1, 6), Binary::Mul),
        (Shape::new(2, 5, 7, 1), Binary::Sub),
        (Shape::new(1, 5, 1, 6), Binary::Div),
    ] {
        let b_values: Vec<f32> = noise(b_shape.len().unwrap(), 2)
            .iter()
            .map(|v| if op == Binary::Div { v.abs() + 0.5 } else { *v })
            .collect();
        both!(&gpu, format!("{op:?}"), 1e-6, |b| {
            let x = b.tensor(&a, a_shape).unwrap();
            let y = b.tensor(&b_values, b_shape).unwrap();
            b.binary(op, &x, &y).unwrap()
        });
    }
    let big: Vec<f32> = a.iter().map(|v| v * 6.0).collect();
    for act in [
        Act::Relu,
        Act::Clip(0.0, 6.0),
        Act::Leaky(0.1),
        Act::Gelu,
        Act::Sigmoid,
        Act::Silu,
        Act::Tanh,
        Act::HardSwish,
        Act::HardSigmoid(0.2, 0.5),
        Act::Affine(2.0, -1.0),
    ] {
        both!(&gpu, format!("{act:?}"), 2e-6, |b| {
            let x = b.tensor(&big, a_shape).unwrap();
            b.unary(act, &x).unwrap()
        });
    }
}

#[test]
fn norms_and_softmax_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    // Narrow rows share a workgroup, a last one partly filled; 198 rows:
    // several groups of rows and part of one more. Each through subgroups
    // where the GPU has them, and through shared memory.
    for make in GRAPHS {
        for c in [1, 2, 7, 49, 64, 65, 96, 192, 196, 256, 257, 384, 1000] {
            let shape = Shape::new(2, 9, 11, c);
            let x: Vec<f32> = noise(shape.len().unwrap(), 9)
                .iter()
                .map(|v| v * 4.0 + 1.0)
                .collect();
            let w = noise(c, 10);
            let bias = noise(c, 11);
            both!(&gpu, make, format!("softmax {c}"), 1e-5, |b| {
                let t = b.tensor(&x, shape).unwrap();
                b.softmax(&t).unwrap()
            });
            both!(&gpu, make, format!("layer norm {c}"), 1e-5, |b| {
                let t = b.tensor(&x, shape).unwrap();
                let w = b.tensor(&w, Shape::rows(1, c)).unwrap();
                let bias = b.tensor(&bias, Shape::rows(1, c)).unwrap();
                b.layer_norm(&t, &w, &bias, 1e-6).unwrap()
            });
            both!(&gpu, make, format!("l2 {c}"), 1e-6, |b| {
                let t = b.tensor(&x, shape).unwrap();
                b.l2_normalize(&t, 1e-12).unwrap()
            });
        }
    }
    let shape = Shape::new(2, 33, 17, 12);
    let x: Vec<f32> = noise(shape.len().unwrap(), 12)
        .iter()
        .map(|v| v * 3.0 + 2.0)
        .collect();
    for groups in [1, 3, 12] {
        both!(&gpu, format!("group norm {groups}"), 2e-5, |b| {
            let t = b.tensor(&x, shape).unwrap();
            b.group_norm(&t, groups, 1e-5).unwrap()
        });
    }
    // Large maps, their statistics in parts: instance norms of 8, 16 and
    // 48 channels (48 lanes not filling a workgroup), groups of several
    // channels, two images, and values far from zero.
    for (shape, groups) in [
        (Shape::new(1, 150, 97, 8), 8),
        (Shape::new(2, 70, 130, 16), 16),
        (Shape::new(1, 112, 64, 48), 48),
        (Shape::new(1, 120, 90, 32), 4),
        (Shape::new(1, 50, 300, 256), 32),
    ] {
        let x: Vec<f32> = noise(shape.len().unwrap(), 13)
            .iter()
            .map(|v| v * 3.0 + 20.0)
            .collect();
        // In f16 a value about 20 is rounded by up to 2⁻¹¹ of itself, 0.01:
        // after the norm, 0.006 of a spread of 1.7 against the largest
        // value of about 1.7.
        both!(
            &gpu,
            format!("group norm {groups} of {shape:?}"),
            2e-5,
            half 4e-3,
            |b| {
                let t = b.tensor(&x, shape).unwrap();
                b.group_norm(&t, groups, 1e-5).unwrap()
            }
        );
    }
}

#[test]
fn pools_and_resizes_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let shape = Shape::new(2, 13, 10, 5);
    let x = noise(shape.len().unwrap(), 13);
    for (oh, ow) in [(1, 1), (2, 2), (4, 3), (13, 10)] {
        both!(&gpu, format!("mean pool {oh}x{ow}"), 1e-6, |b| {
            let t = b.tensor(&x, shape).unwrap();
            b.mean_pool(&t, oh, ow).unwrap()
        });
    }
    // Regions large enough to be averaged a workgroup each.
    let wide = Shape::new(2, 40, 33, 20);
    let many = noise(wide.len().unwrap(), 14);
    for (oh, ow) in [(1, 1), (2, 3), (3, 1)] {
        both!(&gpu, format!("wide mean pool {oh}x{ow}"), 1e-6, |b| {
            let t = b.tensor(&many, wide).unwrap();
            b.mean_pool(&t, oh, ow).unwrap()
        });
    }
    for (k, s, p) in [
        ((3, 3), (2, 2), [1, 1, 1, 1]),
        ((2, 2), (2, 2), [0; 4]),
        ((5, 1), (1, 1), [2, 0, 2, 0]),
    ] {
        both!(&gpu, format!("max pool {k:?}"), 0.0, |b| {
            let t = b.tensor(&x, shape).unwrap();
            b.max_pool(&t, k, s, p).unwrap()
        });
    }
    // Five channels one at a time, eight four at a time.
    let fours = Shape::new(2, 13, 10, 8);
    let x8 = noise(fours.len().unwrap(), 19);
    for ((h, w), (shape, x)) in [(26, 20), (7, 4), (39, 31), (1, 1)]
        .into_iter()
        .flat_map(|size| [(size, (shape, &x)), (size, (fours, &x8))])
    {
        for mode in [
            Resize::Nearest,
            Resize::Bilinear {
                align_corners: true,
            },
            Resize::Bilinear {
                align_corners: false,
            },
            Resize::Bicubic { a: -0.75 },
        ] {
            both!(
                &gpu,
                format!("resize {shape:?} to {h}x{w} {mode:?}"),
                1e-5,
                |b| {
                    let t = b.tensor(x, shape).unwrap();
                    b.resize(&t, h, w, mode).unwrap()
                }
            );
        }
    }
}

#[test]
fn moves_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let shape = Shape::new(2, 6, 8, 4);
    let x = noise(shape.len().unwrap(), 14);
    let y = noise(2 * 6 * 8 * 3, 15);
    // A pixel shuffle by 2: n, h, w, (c/4, 2, 2) to n, h, 2, w, 2, c/4.
    both!(&gpu, "permute", 0.0, |b| {
        let t = b.tensor(&x, shape).unwrap();
        b.permute(
            &t,
            [12, 8, 1, 2, 2, 1],
            [0, 3, 1, 4, 2, 5],
            Shape::new(2, 12, 16, 1),
        )
        .unwrap()
    });
    // Windows, heads and transposes: runs of whole fours read four at a
    // time, others one at a time, sides of 1 and sides that read on in
    // one run joined.
    let windows = noise(2 * 14 * 21 * 8, 23);
    for (dims, order) in [
        ([2, 7, 2, 7, 3, 8], [0, 2, 4, 1, 3, 5]),
        ([2, 14, 3, 7, 8, 1], [0, 2, 1, 3, 4, 5]),
        ([2, 14, 21, 2, 4, 1], [0, 3, 1, 2, 4, 5]),
        ([2, 14, 21, 8, 1, 1], [0, 3, 1, 2, 4, 5]),
        ([2, 14, 21, 8, 1, 1], [0, 1, 2, 3, 4, 5]),
        ([4, 3, 49, 2, 2, 2], [1, 0, 2, 5, 3, 4]),
    ] {
        both!(&gpu, format!("permute {dims:?} {order:?}"), 0.0, |b| {
            let t = b.tensor(&windows, Shape::new(2, 14, 21, 8)).unwrap();
            b.permute(&t, dims, order, Shape::new(1, 1, 1, windows.len()))
                .unwrap()
        });
    }
    // Swin's windows and back, four floats at a time (heads of 8) and one
    // at a time (heads of 6), and a patch merge whose last side is 1.
    for head in [8, 6] {
        let windows = Shape::new(1, 14, 21, 2 * head);
        let w = noise(windows.len().unwrap(), 16);
        both!(&gpu, format!("windows of {head}"), 0.0, |b| {
            let t = b.tensor(&w, windows).unwrap();
            b.permute(
                &t,
                [2, 7, 3, 7, 2, head],
                [0, 2, 4, 1, 3, 5],
                Shape::new(6, 2, 49, head),
            )
            .unwrap()
        });
        both!(&gpu, format!("windows of {head} back"), 0.0, |b| {
            let t = b.tensor(&w, Shape::new(6, 2, 49, head)).unwrap();
            b.permute(&t, [2, 3, 2, 7, 7, head], [0, 3, 1, 4, 2, 5], windows)
                .unwrap()
        });
    }
    for c in [4, 6] {
        let merged = Shape::new(1, 6, 10, c);
        let m = noise(merged.len().unwrap(), 17);
        both!(&gpu, format!("merge of {c}"), 0.0, |b| {
            let t = b.tensor(&m, merged).unwrap();
            b.permute(
                &t,
                [3, 2, 5, 2, c, 1],
                [0, 2, 3, 1, 4, 5],
                Shape::new(1, 3, 5, 4 * c),
            )
            .unwrap()
        });
    }
    // A joint query, key and value split into heads, each part written
    // straight from the tokens: heads of 8 four floats at a time, and
    // parts of 15 values (not whole fours) one at a time.
    for (tokens, heads, head) in [(7, 3, 8), (5, 1, 3)] {
        let qkv = noise(tokens * 3 * heads * head, 18);
        both!(
            &gpu,
            format!("parts of {heads} heads of {head}"),
            0.0,
            |b| {
                let t = b
                    .tensor(&qkv, Shape::rows(tokens, 3 * heads * head))
                    .unwrap();
                let parts = b
                    .permute_parts(
                        &t,
                        [1, 1, tokens, 3, heads, head],
                        [0, 1, 3, 4, 2, 5],
                        Shape::new(1, heads, tokens, head),
                        3,
                    )
                    .unwrap();
                b.concat(&parts.iter().collect::<Vec<_>>()).unwrap()
            }
        );
    }
    both!(&gpu, "concat", 0.0, |b| {
        let t = b.tensor(&x, shape).unwrap();
        let u = b.tensor(&y, Shape::new(2, 6, 8, 3)).unwrap();
        b.concat(&[&t, &u, &t]).unwrap()
    });
    both!(&gpu, "channels", 0.0, |b| {
        let t = b.tensor(&x, shape).unwrap();
        b.channels(&t, 1, 2).unwrap()
    });
    for fill in [Fill::Zeros, Fill::Reflect, Fill::Edge] {
        both!(&gpu, format!("pad {fill:?}"), 0.0, |b| {
            let t = b.tensor(&x, shape).unwrap();
            b.pad(&t, [2, 1, 3, 5], fill).unwrap()
        });
    }
    both!(&gpu, "crop", 0.0, |b| {
        let t = b.tensor(&x, shape).unwrap();
        b.crop(&t, 1, 2, 4, 5).unwrap()
    });
    for (down, across) in [(3, -2), (-7, 9), (0, 0)] {
        both!(&gpu, format!("roll {down} {across}"), 0.0, |b| {
            let t = b.tensor(&x, shape).unwrap();
            b.roll(&t, down, across).unwrap()
        });
    }
    let grid: Vec<f32> = noise(2 * 5 * 7 * 2, 16).iter().map(|v| v * 1.3).collect();
    for corners in [true, false] {
        for outside in [Outside::Zeros, Outside::Border] {
            both!(&gpu, format!("grid {corners} {outside:?}"), 1e-5, |b| {
                let t = b.tensor(&x, shape).unwrap();
                let g = b.tensor(&grid, Shape::new(2, 5, 7, 2)).unwrap();
                b.grid_sample(&t, &g, corners, outside).unwrap()
            });
        }
    }
    let cos = noise(6 * 2, 17);
    let sin = noise(6 * 2, 18);
    both!(&gpu, "rotary", 1e-6, |b| {
        let t = b.tensor(&x, shape).unwrap();
        let c = b.tensor(&cos, Shape::new(1, 6, 1, 2)).unwrap();
        let s = b.tensor(&sin, Shape::new(1, 6, 1, 2)).unwrap();
        b.rotary(&t, &c, &s).unwrap()
    });
}

#[test]
fn products_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let a_shape = Shape::new(2, 3, 37, 19);
    let a = noise(a_shape.len().unwrap(), 19);
    for (b_shape, transposed) in [
        (Shape::new(2, 3, 19, 23), false),
        (Shape::new(2, 3, 23, 19), true),
        (Shape::new(1, 1, 19, 70), false),
        (Shape::new(1, 3, 70, 19), true),
        (Shape::new(2, 1, 19, 5), false),
    ] {
        let bv = noise(b_shape.len().unwrap(), 20);
        both!(&gpu, format!("matmul {b_shape:?}"), 1e-5, |b| {
            let x = b.tensor(&a, a_shape).unwrap();
            let y = b.tensor(&bv, b_shape).unwrap();
            b.matmul(&x, &y, transposed).unwrap()
        });
    }
}

/// Products of more than 64 rows whose steps come in fours take
/// matmul4.wgsl, `b` either way round: one head of several read in place,
/// batches with `b` shared or not, ragged edges, a `k` of 4 and one in
/// fours past its last 16, and a `k` that is not fours.
#[test]
fn products_four_steps_at_a_time_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    for (a_shape, b_shape, transposed) in [
        (Shape::new(2, 3, 130, 20), Shape::new(2, 3, 20, 67), false),
        (Shape::new(2, 3, 130, 20), Shape::new(2, 3, 67, 20), true),
        (Shape::new(1, 2, 257, 36), Shape::new(1, 1, 36, 130), false),
        (Shape::new(1, 2, 257, 36), Shape::new(1, 1, 130, 36), true),
        (Shape::new(1, 1, 65, 4), Shape::new(1, 1, 3, 4), true),
        (Shape::new(1, 1, 99, 19), Shape::new(1, 1, 70, 19), true),
    ] {
        let a = noise(a_shape.len().unwrap(), 31);
        let bv = noise(b_shape.len().unwrap(), 32);
        both!(
            &gpu,
            format!("matmul {a_shape:?} {b_shape:?} {transposed}"),
            1e-5,
            |b| {
                let x = b.tensor(&a, a_shape).unwrap();
                let y = b.tensor(&bv, b_shape).unwrap();
                b.matmul(&x, &y, transposed).unwrap()
            }
        );
    }
    // A head's columns read in place: every fourth row of a wider map.
    let wide = noise(160 * 48, 33);
    let keys = noise(90 * 12, 34);
    both!(&gpu, "a head in place", 1e-5, |b| {
        let x = b.tensor(&wide, Shape::new(1, 1, 160, 48)).unwrap();
        let x = b.channels(&x, 12, 12).unwrap();
        let y = b.tensor(&keys, Shape::new(1, 1, 90, 12)).unwrap();
        b.matmul(&x, &y, true).unwrap()
    });
    // Long enough to be cut into runs, each run four steps at a time.
    let a = noise(200 * 2048, 35);
    for transposed in [false, true] {
        assert!(super::slices_of(200, 100, 2048).is_some());
        let bv = noise(100 * 2048, 36);
        let b_shape = if transposed {
            Shape::rows(100, 2048)
        } else {
            Shape::rows(2048, 100)
        };
        both!(&gpu, format!("long product {transposed}"), 1e-4, |b| {
            let x = b.tensor(&a, Shape::rows(200, 2048)).unwrap();
            let y = b.tensor(&bv, b_shape).unwrap();
            b.matmul(&x, &y, transposed).unwrap()
        });
    }
}

#[test]
fn a_long_product_with_few_tiles_is_summed_in_runs_as_the_cpu_sums_it() {
    let Some(gpu) = gpu() else { return };
    // Attention's answer for a few tokens over a 64 by 64 image: k long
    // enough to be cut into runs, and one k that cannot be.
    for (m, n, k) in [(56, 128, 4096), (7, 40, 1536), (3, 5, 1001), (60, 70, 768)] {
        assert_eq!(
            super::slices_of(m, n, k).is_some(),
            k != 1001,
            "{m} {n} {k}"
        );
        let a = noise(m * k, 21);
        for transposed in [false, true] {
            let b_shape = if transposed {
                Shape::rows(n, k)
            } else {
                Shape::rows(k, n)
            };
            let bv = noise(b_shape.len().unwrap(), 22);
            both!(
                &gpu,
                format!("long product {m} {n} {k} {transposed}"),
                1e-5,
                |b| {
                    let x = b.tensor(&a, Shape::rows(m, k)).unwrap();
                    let y = b.tensor(&bv, b_shape).unwrap();
                    b.matmul(&x, &y, transposed).unwrap()
                }
            );
        }
    }
}

/// How fast a 64-channel 3x3 convolution runs on a 720p map, the shape of
/// Real-ESRGAN's compact model.
#[test]
#[ignore = "a timing, not a check"]
fn time_a_720p_convolution() {
    let Some(gpu) = gpu() else { return };
    let plain = std::env::var_os("PLAIN").is_some();
    let spec = if plain {
        ConvSpec::square(576, 64, 1, 1, 0)
    } else {
        ConvSpec::square(64, 64, 3, 1, 1)
    };
    let shape = Shape::new(1, 720, 1280, spec.inputs);
    let mut b = if std::env::var_os("HALF").is_some() {
        GpuGraph::half(Arc::clone(&gpu))
    } else {
        GpuGraph::new(Arc::clone(&gpu))
    };
    if std::env::var_os("STORE_HALF").is_some() {
        b = b.storing_half();
    }
    let post = Post {
        act: Act::Prelu,
        slopes: Some(noise(64, 3)),
        scale: None,
    };
    let conv = b
        .conv_weights(spec, &noise(spec.weights(), 1), Some(&noise(64, 2)), post)
        .unwrap();
    let x = b.tensor(&noise(shape.len().unwrap(), 4), shape).unwrap();
    let mut y = x.clone();
    for _ in 0..4 {
        y = b.conv(&conv, &x, None).unwrap();
    }
    b.read(&y).unwrap();
    let runs = 32;
    let start = std::time::Instant::now();
    for _ in 0..runs {
        y = b.conv(&conv, &x, None).unwrap();
    }
    b.read(&y).unwrap();
    let each = start.elapsed().as_secs_f64() / f64::from(runs);
    let flops = 2.0 * 720.0 * 1280.0 * 64.0 * 576.0;
    eprintln!(
        "{}: {:.2} ms a convolution, {:.2} TFLOP/s",
        gpu.name(),
        each * 1e3,
        flops / each / 1e12
    );
}

/// How fast attention's products and softmax run: SAM 2's memory
/// attention (a share of 4096 queries over seven frames' memories and
/// sixteen pointers) and Hiera's global attention (four heads of 96).
#[test]
#[ignore = "a timing, not a check"]
fn time_attention_products() {
    let Some(gpu) = gpu() else { return };
    if let Ok(mali) = std::env::var("CUTLASS_MALI") {
        gpu.mali
            .store(mali == "1", std::sync::atomic::Ordering::Relaxed);
    }
    let mut b = GpuGraph::new(Arc::clone(&gpu));
    if std::env::var_os("STORE_HALF").is_some() {
        b = b.storing_half();
    }
    let only = std::env::var("CUTLASS_PRODUCTS_M").ok();
    for (batch, m, n, k) in [
        (1, 1167, 28_736, 256),
        (4, 2048, 4096, 96),
        // Depth Anything's heads at 518 by 924, and Beat This!'s.
        (6, 2442, 2442, 64),
        (4, 1500, 1500, 32),
    ] {
        if only.as_ref().is_some_and(|o| *o != m.to_string()) {
            continue;
        }
        let q = b
            .tensor(&noise(batch * m * k, 1), Shape::new(1, batch, m, k))
            .unwrap();
        let keys = b
            .tensor(&noise(batch * n * k, 2), Shape::new(1, batch, n, k))
            .unwrap();
        let timed =
            |name: &str,
             b: &mut GpuGraph,
             flops: f64,
             run: &dyn Fn(&mut GpuGraph) -> <GpuGraph as Backend>::Tensor| {
                let mut y = run(b);
                b.read(&y).unwrap();
                let runs = 8;
                let start = std::time::Instant::now();
                for _ in 0..runs {
                    y = run(b);
                }
                b.read(&y).unwrap();
                let each = start.elapsed().as_secs_f64() / f64::from(runs);
                eprintln!(
                    "{name} {batch} x {m} x {n} x {k}: {:.3} ms, {:.2} TFLOP/s",
                    each * 1e3,
                    flops / each / 1e12
                );
            };
        let flops = 2.0 * (batch * m * n * k) as f64;
        timed("q kT", &mut b, flops, &|b| {
            b.matmul(&q, &keys, true).unwrap()
        });
        let keys_t = b
            .tensor(&noise(batch * n * k, 2), Shape::new(1, batch, k, n))
            .unwrap();
        timed("q kT laid out", &mut b, flops, &|b| {
            b.matmul(&q, &keys_t, false).unwrap()
        });
        let scores = b.matmul(&q, &keys, true).unwrap();
        timed("softmax", &mut b, 0.0, &|b| b.softmax(&scores).unwrap());
        timed("attn v", &mut b, flops, &|b| {
            b.matmul(&scores, &keys, false).unwrap()
        });
        // A peaked softmax, as trained attention makes: most weights
        // tiny, many below f32's normal range.
        let sharp = b.unary(Act::Affine(400.0, 0.0), &scores).unwrap();
        let weights = b.softmax(&sharp).unwrap();
        timed("peaked softmax", &mut b, 0.0, &|b| {
            b.softmax(&sharp).unwrap()
        });
        timed("peaked attn v", &mut b, flops, &|b| {
            b.matmul(&weights, &keys, false).unwrap()
        });
    }
}

/// How fast the linear layers of a vision transformer run: 1 by 1
/// convolutions over a few thousand tokens, as TinyViT's.
#[test]
#[ignore = "a timing, not a check"]
fn time_transformer_linears() {
    let Some(gpu) = gpu() else { return };
    // HALF=1 for convolutions summed in half, as BiRefNet runs.
    let mut b = if std::env::var_os("HALF").is_some() {
        GpuGraph::half(Arc::clone(&gpu))
    } else {
        GpuGraph::new(Arc::clone(&gpu))
    };
    if std::env::var_os("STORE_HALF").is_some() {
        b = b.storing_half();
    }
    let only = std::env::var("CUTLASS_LINEARS_ROWS").ok();
    for (rows, inputs, outputs) in [
        // Depth Anything's at 518 by 924.
        (2443, 384, 1536),
        (2443, 1536, 384),
        (2443, 384, 1152),
        (2443, 384, 384),
        // Beat This!'s.
        (1500, 128, 384),
        (1500, 128, 512),
        (1500, 512, 128),
        (17_689, 128, 512),
        (17_689, 512, 128),
        (4096, 320, 1280),
        (4096, 1280, 320),
        (4900, 320, 320),
        // Depth Anything's at 280 and at 518.
        (721, 384, 1152),
        (721, 384, 384),
        (721, 384, 1536),
        (721, 1536, 384),
        (1370, 384, 1536),
        (1370, 1536, 384),
        // BiRefNet's at 768.
        (9216, 96, 384),
        (9216, 384, 96),
        (2304, 192, 768),
        (576, 384, 1536),
        (37249, 96, 96),
        (37249, 96, 288),
    ] {
        if only.as_ref().is_some_and(|r| *r != rows.to_string()) {
            continue;
        }
        let spec = ConvSpec::square(inputs, outputs, 1, 1, 0);
        let conv = b
            .conv_weights(
                spec,
                &noise(spec.weights(), 1),
                Some(&noise(outputs, 2)),
                Post::act(Act::Gelu),
            )
            .unwrap();
        let x = b
            .tensor(&noise(rows * inputs, 4), Shape::rows(rows, inputs))
            .unwrap();
        for linear4 in [false, true] {
            b.linear4 = linear4;
            let mut y = b.conv(&conv, &x, None).unwrap();
            b.read(&y).unwrap();
            let runs = 16;
            let start = std::time::Instant::now();
            for _ in 0..runs {
                y = b.conv(&conv, &x, None).unwrap();
            }
            b.read(&y).unwrap();
            let each = start.elapsed().as_secs_f64() / f64::from(runs);
            let flops = 2.0 * (rows * inputs * outputs) as f64;
            eprintln!(
                "{rows} x {inputs} to {outputs}{}: {:.3} ms, {:.2} TFLOP/s",
                if linear4 { " as linear4" } else { "" },
                each * 1e3,
                flops / each / 1e12
            );
        }
    }
}

/// Hundreds of operations each reading the one before, all recorded into
/// one pass, make what the CPU makes: each waits for the last.
#[test]
fn a_long_chain_of_operations_in_one_pass_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let mut b = GpuGraph::new(Arc::clone(&gpu));
    let shape = Shape::new(1, 6, 5, 4);
    let values = noise(shape.len().unwrap(), 5);
    fn chain<B: Backend>(b: &mut B, values: &[f32], shape: Shape) -> Vec<f32> {
        let x = b.tensor(values, shape).unwrap();
        let mut y = x.clone();
        for step in 0..300 {
            y = match step % 3 {
                0 => b.binary(Binary::Add, &y, &x).unwrap(),
                1 => b.unary(Act::Tanh, &y).unwrap(),
                _ => {
                    let s = b.shape(&y);
                    let r = b.reshape(&y, Shape::new(1, s.h, s.w, s.c)).unwrap();
                    b.roll(&r, 1, 2).unwrap()
                }
            };
        }
        b.read(&y).unwrap()
    }
    let got = chain(&mut b, &values, shape);
    let want = chain(&mut Cpu, &values, shape);
    assert!(worst(&got, &want) < 1e-5, "{}", worst(&got, &want));
    // Stored in f16, each step rounds what it writes, and tanh's slope
    // under 1 keeps the roundings from growing.
    let got = chain(
        &mut GpuGraph::new(Arc::clone(&gpu)).storing_half(),
        &values,
        shape,
    );
    assert!(worst(&got, &want) < HALF_STORED, "{}", worst(&got, &want));
}

/// How long a chain of tiny operations takes a step, recording and all.
#[test]
#[ignore = "a timing, not a check"]
fn time_a_chain_of_tiny_operations() {
    let Some(gpu) = gpu() else { return };
    let mut b = GpuGraph::new(Arc::clone(&gpu));
    let x = b.tensor(&[1.0; 4], Shape::new(1, 1, 1, 4)).unwrap();
    let mut y = b.binary(Binary::Add, &x, &x).unwrap();
    b.read(&y).unwrap();
    let runs = 1000;
    let start = std::time::Instant::now();
    for _ in 0..runs {
        y = b.binary(Binary::Add, &y, &x).unwrap();
    }
    b.read(&y).unwrap();
    let each = start.elapsed().as_secs_f64() / f64::from(runs);
    eprintln!("{}: {:.1} µs a step", gpu.name(), each * 1e6);
}

/// Each cut of attention_tiled.wgsl gives every invocation of its
/// workgroup a part of the scores and of the output, and fits the 16 KiB
/// of shared memory any GPU it opens has.
#[test]
fn tiled_attention_cuts_fit() {
    for tiled in super::TILED {
        let what = format!("{tiled:?}");
        let d4 = tiled.width / 4;
        assert_eq!(tiled.width % 4, 0, "{what}");
        assert_eq!(
            (tiled.rows / tiled.score_rows) * (tiled.keys / tiled.score_keys),
            tiled.threads,
            "{what}"
        );
        assert_eq!(tiled.rows % tiled.score_rows, 0, "{what}");
        assert_eq!(tiled.keys % tiled.score_keys, 0, "{what}");
        assert_eq!(
            (tiled.rows / tiled.out_rows) * (d4 / tiled.out_fours),
            tiled.threads,
            "{what}"
        );
        assert_eq!(tiled.rows % tiled.out_rows, 0, "{what}");
        assert_eq!(d4 % tiled.out_fours, 0, "{what}");
        assert_eq!(tiled.threads % tiled.rows, 0, "{what}");
        // The invocations sharing score rows meet through shuffles in
        // halves, and fit in any subgroup of 8 or more.
        let sharing = tiled.keys / tiled.score_keys;
        assert!(sharing.is_power_of_two() && sharing <= 8, "{what}");
        let bytes = (tiled.rows * tiled.keys + tiled.threads + tiled.rows) * 4;
        assert!(bytes <= 16 * 1024, "{what}: {bytes}");
    }
}

/// Attention in passes, its shares worked out as the values are
/// multiplied, held to the CPU's: keys and values shared or not, maps
/// added, and long key lists cut into runs.
#[test]
fn attention_in_passes_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    // (images, heads, queries, keys, width, values' width, keys and values
    // shared, extras): values narrower than the keys as SAM 2's memory
    // attention reads them.
    let cases = [
        (1, 1, 300, 5000, 256, 256, false, 0),
        (1, 1, 300, 5000, 256, 64, true, 0),
        (2, 3, 70, 44, 24, 24, false, 2),
        (1, 4, 129, 2048, 96, 96, true, 1),
        (2, 2, 33, 1200, 64, 8, false, 0),
    ];
    for (images, heads, m, n, d, dv, shared, extras) in cases {
        let q_shape = Shape::new(images, heads, m, d);
        let kv_shape = if shared {
            Shape::new(1, 1, n, d)
        } else {
            Shape::new(images, heads, n, d)
        };
        let v_shape = Shape { c: dv, ..kv_shape };
        let q: Vec<f32> = noise(q_shape.len().unwrap(), 1)
            .iter()
            .map(|v| v * 0.5)
            .collect();
        let k = noise(kv_shape.len().unwrap(), 2);
        let v = noise(v_shape.len().unwrap(), 3);
        let bias_shape = Shape::new(1, heads, m, n);
        let mask_shape = Shape::new(images, 1, m, n);
        let bias = noise(bias_shape.len().unwrap(), 4);
        let mask: Vec<f32> = noise(mask_shape.len().unwrap(), 5)
            .iter()
            .map(|v| if *v > 0.6 { -100.0 } else { 0.0 })
            .collect();
        let tensors = |b: &mut dyn FnMut(&[f32], Shape)| {
            b(&q, q_shape);
            b(&k, kv_shape);
            b(&v, v_shape);
            b(&bias, bias_shape);
            b(&mask, mask_shape);
        };
        let mut cpu_in = Vec::new();
        tensors(&mut |values, shape| cpu_in.push(Cpu.tensor(values, shape).unwrap()));
        let maps = [&cpu_in[3], &cpu_in[4]];
        let want = Cpu
            .attention(&cpu_in[0], &cpu_in[1], &cpu_in[2], &maps[..extras])
            .unwrap();
        let want = Cpu.read(&want).unwrap();
        for (make, half) in GRAPHS
            .into_iter()
            .flat_map(|make| [(make, false), (make, true)])
        {
            let mut b = make(Arc::clone(&gpu));
            if half {
                b = b.storing_half();
            }
            let mut gpu_in = Vec::new();
            tensors(&mut |values, shape| gpu_in.push(b.tensor(values, shape).unwrap()));
            let maps = [&gpu_in[3], &gpu_in[4]];
            let got = super::attention_in_passes(
                &mut b,
                &gpu_in[0],
                &gpu_in[1],
                &gpu_in[2],
                &maps[..extras],
            )
            .unwrap()
            .unwrap();
            let got = b.read(&got).unwrap();
            let off = worst(&got, &want);
            // In f16 the scores are written out as well, each rounded by
            // up to 2⁻¹¹ of itself: with scores up to about 8, 0.004 of
            // each share.
            let within = if half { 6e-3 } else { 1e-5 };
            assert!(
                off <= within,
                "attention in passes {images}x{heads} {m} by {n}, widths {d} and {dv}, f16 stored {half}: {off}"
            );
        }
    }
}

#[test]
fn attention_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    // (images, heads, queries, keys, width, keys and values shared, extras)
    let cases = [
        (1, 6, 676, 676, 64, false, 0),
        (3, 2, 100, 200, 64, false, 2),
        (2, 3, 49, 49, 32, false, 2),
        (5, 4, 70, 23, 16, false, 1),
        (1, 8, 130, 1, 32, true, 0),
        (2, 2, 33, 40, 24, false, 1),
        // In tiles: rows and keys past whole tiles, keys and values shared.
        (1, 6, 130, 721, 64, false, 0),
        (2, 4, 70, 300, 96, false, 0),
        (2, 3, 33, 40, 96, true, 0),
    ];
    for (images, heads, m, n, d, shared, extras) in cases {
        let q_shape = Shape::new(images, heads, m, d);
        let kv_shape = if shared {
            Shape::new(1, 1, n, d)
        } else {
            Shape::new(images, heads, n, d)
        };
        // Scores up to about 8, as a scaled query gives.
        let q: Vec<f32> = noise(q_shape.len().unwrap(), 1)
            .iter()
            .map(|v| v * 0.5)
            .collect();
        let k = noise(kv_shape.len().unwrap(), 2);
        let v = noise(kv_shape.len().unwrap(), 3);
        // A bias for every head, the same for each image; a mask for every
        // image, the same for each head.
        let bias_shape = Shape::new(1, heads, m, n);
        let mask_shape = Shape::new(images, 1, m, n);
        let bias = noise(bias_shape.len().unwrap(), 4);
        let mask: Vec<f32> = noise(mask_shape.len().unwrap(), 5)
            .iter()
            .map(|v| if *v > 0.6 { -100.0 } else { 0.0 })
            .collect();
        for make in GRAPHS {
            let what = format!("attention {images}x{heads} {m} by {n}, width {d}, extras {extras}");
            both!(&gpu, make, what, 1e-5, |b| {
                let q = b.tensor(&q, q_shape).unwrap();
                let k = b.tensor(&k, kv_shape).unwrap();
                let v = b.tensor(&v, kv_shape).unwrap();
                let bias = b.tensor(&bias, bias_shape).unwrap();
                let mask = b.tensor(&mask, mask_shape).unwrap();
                let maps = [&bias, &mask];
                b.attention(&q, &k, &v, &maps[..extras]).unwrap()
            });
            // The same with each image's heads side by side: written so by the
            // tiles, permuted after the others.
            both!(
                &gpu,
                make,
                format!("merged {images}x{heads} {m} by {n}, width {d}"),
                1e-5,
                |b| {
                    let q = b.tensor(&q, q_shape).unwrap();
                    let k = b.tensor(&k, kv_shape).unwrap();
                    let v = b.tensor(&v, kv_shape).unwrap();
                    let bias = b.tensor(&bias, bias_shape).unwrap();
                    let mask = b.tensor(&mask, mask_shape).unwrap();
                    let maps = [&bias, &mask];
                    let merged = b.attention_merged(&q, &k, &v, &maps[..extras]).unwrap();
                    assert_eq!(b.shape(&merged), Shape::new(images, 1, m, heads * d));
                    merged
                }
            );
        }
    }
}

/// How long attention takes as [`Backend::attention`] runs it, in steps,
/// and in tiles where a tiled shader has the width, each run in turn and
/// its quickest kept: Depth Anything at 518, 364 and 280 (6 heads of 64)
/// and at its larger sides, MobileSAM-like shapes, BiRefNet's first stage
/// at 1024 (3 heads of 32 over 1369 windows of 49, a bias and a mask),
/// Hiera's global attention in SAM 2 (4 heads of 96 over 4096 tokens), and
/// SAM 2's memory attention (one head of 256, 4096 queries, over itself
/// and over seven frames' memories and sixteen pointers).
#[test]
#[ignore = "timing"]
fn time_attention() {
    let Some(gpu) = gpu() else { return };
    // CUTLASS_MALI=1 or 0 runs the products as on a Mali GPU or not.
    if let Ok(mali) = std::env::var("CUTLASS_MALI") {
        gpu.mali
            .store(mali == "1", std::sync::atomic::Ordering::Relaxed);
    }
    // (windows, heads, queries, keys, width, extras)
    let cases = [
        (1, 6, 1369, 1369, 64, 0),
        (1, 6, 676, 676, 64, 0),
        (1, 6, 400, 400, 64, 0),
        (1, 6, 721, 721, 64, 0),
        (1, 6, 1196, 1196, 64, 0),
        (1, 6, 2442, 2442, 64, 0),
        (16, 8, 64, 64, 32, 0),
        (16, 8, 64, 64, 64, 0),
        (1, 8, 256, 256, 64, 0),
        (1, 8, 256, 256, 32, 0),
        (1369, 3, 49, 49, 32, 2),
        (1, 4, 4096, 4096, 96, 0),
        (1024, 1, 64, 64, 96, 0),
        (1024, 2, 16, 64, 96, 0),
        (1024, 2, 16, 16, 96, 0),
        (25, 4, 196, 196, 96, 0),
        (16, 8, 49, 49, 96, 0),
        (1, 1, 4096, 4096, 256, 0),
        (1, 1, 4096, 28_736, 256, 0),
        (1, 1, 64, 4096, 128, 0),
        (1, 1, 4, 16_400, 256, 0),
    ];
    let only = std::env::var("CUTLASS_ATTENTION_WIDTH").ok();
    let only_queries = std::env::var("CUTLASS_ATTENTION_QUERIES").ok();
    let rounds = std::env::var("CUTLASS_ATTENTION_ROUNDS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(11);
    for (windows, heads, queries, keys, width, extras) in cases {
        if only.as_ref().is_some_and(|w| *w != width.to_string())
            || only_queries
                .as_ref()
                .is_some_and(|q| *q != queries.to_string())
        {
            continue;
        }
        let q_shape = Shape::new(windows, heads, queries, width);
        let kv_shape = Shape::new(windows, heads, keys, width);
        let q: Vec<f32> = noise(q_shape.len().unwrap(), 1)
            .iter()
            .map(|v| v * 0.25)
            .collect();
        let kv = noise(kv_shape.len().unwrap(), 2);
        let bias = noise(heads * queries * keys, 3);
        let mask = vec![0.0; windows * queries * keys];
        let mut b = GpuGraph::new(Arc::clone(&gpu));
        let q = b.tensor(&q, q_shape).unwrap();
        let t = b.tensor(&kv, kv_shape).unwrap();
        let bias = b
            .tensor(&bias, Shape::new(1, heads, queries, keys))
            .unwrap();
        let mask = b
            .tensor(&mask, Shape::new(windows, 1, queries, keys))
            .unwrap();
        let maps = [&bias, &mask];
        let tiled = super::tiled_for(width, queries, extras, super::gpu_is_mali(&gpu));
        let one = super::ATTENTION_WIDTHS.iter().position(|&w| w == width);
        let repeats = if queries * keys * width > 1 << 28 {
            3
        } else {
            10
        };
        // In tiles and in passes as a GPU without subgroups runs them.
        let mut plain = GpuGraph::without_subgroups(Arc::clone(&gpu));
        let mut best = [std::time::Duration::MAX; 7];
        for round in 0..rounds {
            for (way, best) in best.iter_mut().enumerate() {
                if ((way == 2 || way == 5) && tiled.is_none())
                    || (way == 3 && one.is_none())
                    || ((way == 4 || way == 6) && !keys.is_multiple_of(4))
                {
                    continue;
                }
                let started = std::time::Instant::now();
                let mut o = q.clone();
                for _ in 0..repeats {
                    let maps = &maps[..extras];
                    o = match (way, tiled, one) {
                        (1, _, _) => super::attention_in_steps(&mut b, &o, &t, &t, maps).unwrap(),
                        (2, Some(at), _) => {
                            super::attention_tiled(&mut b, at, &o, &t, &t, false).unwrap()
                        }
                        (3, _, Some(at)) => {
                            super::attention_one_pass(&mut b, at, &o, &t, &t, maps).unwrap()
                        }
                        (4, _, _) => super::attention_in_passes(&mut b, &o, &t, &t, maps)
                            .unwrap()
                            .unwrap(),
                        (5, Some(at), _) => {
                            super::attention_tiled(&mut plain, at, &o, &t, &t, false).unwrap()
                        }
                        (6, _, _) => super::attention_in_passes(&mut plain, &o, &t, &t, maps)
                            .unwrap()
                            .unwrap(),
                        _ => b.attention(&o, &t, &t, maps).unwrap(),
                    };
                }
                if way >= 5 {
                    plain.read(&o).unwrap();
                } else {
                    b.read(&o).unwrap();
                }
                if round > 0 {
                    *best = (*best).min(started.elapsed() / repeats);
                }
            }
        }
        let shown = |at: usize| {
            if best[at] == std::time::Duration::MAX {
                "-".to_owned()
            } else {
                format!("{:?}", best[at])
            }
        };
        println!(
            "{windows}x{heads} {queries} over {keys} width {width}: as run {}, in steps {}, in tiles {}, in one pass {}, in passes {}, in tiles without subgroups {}, in passes without {}",
            shown(0),
            shown(1),
            shown(2),
            shown(3),
            shown(4),
            shown(5),
            shown(6)
        );
    }
}

/// How long softmaxes and layer norms take through subgroups and through
/// shared memory, the two in turn and each one's quickest kept: Depth
/// Anything's layer norms at 518 (2442 rows of 384), Hiera's (4096 of 96
/// and 1024 of 384), SAM 2's memory (4096 of 256), BiRefNet's windows'
/// softmax (1369 x 3 x 49 rows of 49), and wider rows.
#[test]
#[ignore = "timing"]
fn time_rows() {
    let Some(gpu) = gpu() else { return };
    let subgroups = gpu.device.features().contains(wgpu::Features::SUBGROUP);
    println!("{}, subgroups: {subgroups}", gpu.name());
    // (rows, width, a layer norm or a softmax)
    let cases = [
        (2442, 384, true),
        (4096, 96, true),
        (1024, 384, true),
        (4096, 256, true),
        (1369 * 3 * 49, 49, false),
        (4096, 64, false),
        (1369 * 4, 1024, true),
        (4096, 4096, false),
    ];
    for (rows, width, norm) in cases {
        let shape = Shape::rows(rows, width);
        let x = noise(rows * width, 1);
        let w = noise(width, 2);
        let mut best = [std::time::Duration::MAX; 3];
        let mut graphs = GRAPHS.map(|make| make(Arc::clone(&gpu)));
        let tensors: Vec<_> = graphs
            .iter_mut()
            .map(|b| {
                (
                    b.tensor(&x, shape).unwrap(),
                    b.tensor(&w, Shape::rows(1, width)).unwrap(),
                )
            })
            .collect();
        let repeats = 20;
        for round in 0..11 {
            for (way, (b, (x, w))) in graphs.iter_mut().zip(&tensors).enumerate() {
                let started = std::time::Instant::now();
                let mut o = x.clone();
                for _ in 0..repeats {
                    o = if norm {
                        b.layer_norm(&o, w, w, 1e-6).unwrap()
                    } else {
                        b.softmax(&o).unwrap()
                    };
                }
                b.read(&o).unwrap();
                if round > 0 {
                    best[way] = best[way].min(started.elapsed() / repeats);
                }
            }
        }
        println!(
            "{} of {rows} rows of {width}: subgroups {:?}, falling back {:?}, without {:?}",
            if norm { "layer norm" } else { "softmax" },
            best[0],
            best[1],
            best[2]
        );
    }
}

/// A graph storing f16 holds each value rounded to the nearest f16, odd
/// counts too (its buffers are whole words), reads them back as they are
/// held, and takes no map from a graph storing f32.
#[test]
fn a_graph_storing_half_holds_f16() {
    let Some(gpu) = gpu() else { return };
    let mut b = GpuGraph::new(Arc::clone(&gpu)).storing_half();
    if !b.half_storage() {
        eprintln!("skipped: no f16 on {}", gpu.name());
        return;
    }
    let values = [0.1, -3.0, 65504.0, 1e-8, 70000.0];
    let t = b.tensor(&values, Shape::rows(1, 5)).unwrap();
    let got = b.read(&t).unwrap();
    let want = [0.099_975_586, -3.0, 65504.0, 0.0, f32::INFINITY];
    assert_eq!(got, want);
    let doubled = b.binary(Binary::Add, &t, &t).unwrap();
    assert_eq!(b.read(&doubled).unwrap()[..2], [0.199_951_17, -6.0]);
    // A map in f32 goes into an operation of a graph storing f16, and
    // the other way, turned as it is read.
    let mut full = GpuGraph::new(Arc::clone(&gpu));
    let other = full.tensor(&values, Shape::rows(1, 5)).unwrap();
    let sum = b.binary(Binary::Add, &t, &other).unwrap();
    assert_eq!(b.read(&sum).unwrap()[..2], [0.199_951_17, -6.0]);
    let relu = full.unary(Act::Relu, &t).unwrap();
    assert_eq!(
        full.read(&relu).unwrap()[..3],
        [0.099_975_586, 0.0, 65504.0]
    );
}

/// What a graph storing f16 writes in full precision keeps what f16
/// would round or lose, and goes into the operations after it.
#[test]
fn a_graph_storing_half_writes_f32_where_asked() {
    let Some(gpu) = gpu() else { return };
    let mut b = GpuGraph::new(Arc::clone(&gpu)).storing_half();
    if !b.half_storage() {
        eprintln!("skipped: no f16 on {}", gpu.name());
        return;
    }
    let values = [0.1, -3.0, 65504.0, 1e-8, 70000.0];
    let shape = Shape::rows(1, 5);
    let (precise, doubled) = b.in_full_precision(|b| {
        let t = b.tensor(&values, shape).unwrap();
        let doubled = b.binary(Binary::Add, &t, &t).unwrap();
        (t, doubled)
    });
    assert!(b.half_storage(), "back to f16 after");
    assert_eq!(b.read(&precise).unwrap(), values);
    assert_eq!(
        b.read(&doubled).unwrap(),
        [0.2, -6.0, 131_008.0, 2e-8, 140_000.0]
    );
    // Back in f16, the f32 map is rounded as it is read.
    let rounded = b.unary(Act::Relu, &precise).unwrap();
    assert_eq!(
        b.read(&rounded).unwrap(),
        [0.099_975_586, 0.0, 65504.0, 0.0, f32::INFINITY]
    );
    // Nested, the outer setting comes back.
    b.in_full_precision(|b| {
        assert!(!b.half_storage());
        b.in_full_precision(|b| assert!(!b.half_storage()));
        assert!(!b.half_storage());
    });
    assert!(b.half_storage());
    // A graph storing f32 stays in f32.
    let mut full = GpuGraph::new(Arc::clone(&gpu));
    assert!(full.set_full_precision(false));
    assert!(!full.half_storage());
}

#[test]
fn pooled_sizes_round_up_past_a_step() {
    use super::{POOL_STEP, pooled_size};
    assert_eq!(pooled_size(4), 4);
    assert_eq!(pooled_size(POOL_STEP), POOL_STEP);
    assert_eq!(pooled_size(POOL_STEP + 4), 2 * POOL_STEP);
    assert_eq!(pooled_size(134_139_648), 128 * POOL_STEP);
}

/// Maps a little apart in size, past a pool step, share a buffer: each
/// later one reads only its own values from a buffer left larger, and
/// still dirty, by the one before.
#[test]
fn maps_sharing_a_rounded_buffer_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    for rows in [1031, 1030, 1029] {
        let shape = Shape::new(1, 1, rows, 257);
        let x = noise(shape.len().unwrap(), rows as u64);
        both!(&gpu, format!("softmax of {rows} rows"), 1e-5, |b| {
            let t = b.tensor(&x, shape).unwrap();
            let t = b.unary(Act::Gelu, &t).unwrap();
            b.softmax(&t).unwrap()
        });
    }
}

#[test]
fn a_buffer_given_back_waits_for_the_graphs_still_using_it() {
    let Some(gpu) = gpu() else { return };
    // Two MiB of floats, a whole number of the pool's steps, so the map
    // graph B makes is the size of the one graph A gives back.
    let shape = Shape::rows(1, 1 << 19);
    let ones = vec![1.0; 1 << 19];
    let threes = vec![3.0; 1 << 19];
    let mut a = GpuGraph::new(Arc::clone(&gpu));
    let mut b = GpuGraph::new(Arc::clone(&gpu));
    // A records a read of x and lets x go, its work not yet submitted.
    let x = a.tensor(&ones, shape).unwrap();
    let doubled = a.unary(Act::Affine(2.0, 0.0), &x).unwrap();
    drop(x);
    // B makes a map as large and submits before A does.
    let t = b.tensor(&threes, shape).unwrap();
    let same = b.unary(Act::Affine(1.0, 0.0), &t).unwrap();
    assert!(b.read(&same).unwrap().iter().all(|&v| v == 3.0));
    // A's read of x still finds what x held.
    let got = a.read(&doubled).unwrap();
    assert!(got.iter().all(|&v| v == 2.0), "{:?}", &got[..4]);
}

#[test]
fn a_graph_uses_again_at_once_what_only_its_own_work_holds() {
    let Some(gpu) = gpu() else { return };
    let pool = super::Pool::default();
    let size = 1 << 20;
    let buffer = || {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    let (one, two) = (pool.graph(), pool.graph());
    // Only graph one has work open: it may take its buffer back at once,
    // another graph may not.
    pool.opened(one);
    pool.give(buffer());
    assert!(pool.take(size, two).is_none());
    assert!(pool.take(size, one).is_some());
    // With graph two's work open too, neither may until two submits.
    pool.give(buffer());
    pool.opened(two);
    pool.give(buffer());
    assert!(pool.take(size, one).is_some(), "given before two began");
    assert!(pool.take(size, one).is_none());
    pool.submitted(two);
    assert!(pool.take(size, one).is_some());
    // Once nothing is open, every buffer is kept for anyone.
    pool.submitted(one);
    pool.give(buffer());
    assert!(pool.take(size, two).is_some());
}

#[test]
fn releasing_frees_what_the_pool_keeps_and_not_what_waits() {
    let Some(gpu) = gpu() else { return };
    let pool = super::Pool::default();
    let size = 1 << 20;
    let buffer = || {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    pool.give(buffer());
    pool.give(buffer());
    assert_eq!(pool.release(), 2 * size);
    assert!(pool.take(size, pool.graph()).is_none());
    // A buffer still waiting on open work is not freed, and is kept once
    // that work is submitted.
    let one = pool.graph();
    pool.opened(one);
    pool.give(buffer());
    assert_eq!(pool.release(), 0);
    pool.submitted(one);
    assert!(pool.take(size, pool.graph()).is_some());
    assert_eq!(pool.release(), 0);
}

/// How fast the convolutions of LaMa's generator run on a 312 by 512
/// picture: its 3x3 layers over 512 channels on the 39 by 64 map, one of
/// its 1x1s there, and its first layer and a stride-2 one at full and half
/// size. `HALF` set runs them in half precision.
#[test]
#[ignore = "a timing, not a check"]
fn time_lama_convolutions() {
    let Some(gpu) = gpu() else { return };
    let mut b = if std::env::var_os("HALF").is_some() {
        GpuGraph::half(Arc::clone(&gpu))
    } else {
        GpuGraph::new(Arc::clone(&gpu))
    };
    if std::env::var_os("STORE_HALF").is_some() {
        b = b.storing_half();
    }
    // (name, height, width, spec), the input already padded.
    let layers = [
        (
            "3x3 512 to 128",
            41,
            66,
            ConvSpec::square(512, 128, 3, 1, 0),
        ),
        (
            "3x3 128 to 384",
            41,
            66,
            ConvSpec::square(128, 384, 3, 1, 0),
        ),
        (
            "1x1 384 to 192",
            39,
            64,
            ConvSpec::square(384, 192, 1, 1, 0),
        ),
        ("7x7 4 to 64", 518, 318, ConvSpec::square(4, 64, 7, 1, 0)),
        (
            "3x3/2 64 to 128",
            514,
            314,
            ConvSpec::square(64, 128, 3, 2, 0),
        ),
    ];
    for (name, h, w, spec) in layers {
        let shape = Shape::new(1, h, w, spec.inputs);
        let conv = b
            .conv_weights(
                spec,
                &noise(spec.weights(), 1),
                Some(&noise(spec.outputs, 2)),
                Post::default(),
            )
            .unwrap();
        let x = b.tensor(&noise(shape.len().unwrap(), 4), shape).unwrap();
        let mut y = b.conv(&conv, &x, None).unwrap();
        b.read(&y).unwrap();
        let runs = 64;
        let start = std::time::Instant::now();
        for _ in 0..runs {
            y = b.conv(&conv, &x, None).unwrap();
        }
        b.read(&y).unwrap();
        let each = start.elapsed().as_secs_f64() / f64::from(runs);
        let out = b.shape(&y);
        let flops = 2.0 * (out.pixels() * spec.outputs * spec.weights() / spec.outputs) as f64;
        eprintln!(
            "{name}: {:.3} ms, {:.2} TFLOP/s",
            each * 1e3,
            flops / each / 1e12
        );
    }
}

#[test]
fn one_a_is_used_for_every_b() {
    let Some(gpu) = gpu() else { return };
    let a_shape = Shape::new(1, 1, 40, 78);
    let a = noise(a_shape.len().unwrap(), 21);
    for (b_shape, transposed) in [
        (Shape::new(1, 128, 78, 192), false),
        (Shape::new(2, 3, 33, 78), true),
    ] {
        let bv = noise(b_shape.len().unwrap(), 22);
        both!(&gpu, format!("one a over {b_shape:?}"), 1e-5, |b| {
            let x = b.tensor(&a, a_shape).unwrap();
            let y = b.tensor(&bv, b_shape).unwrap();
            b.matmul(&x, &y, transposed).unwrap()
        });
    }
}

#[test]
fn releasing_frees_the_kept_buffers_and_the_next_run_makes_its_own() {
    let Some(gpu) = gpu() else { return };
    let shape = Shape::rows(1, 1 << 19);
    let ones = vec![1.0; 1 << 19];
    let run = || {
        let mut b = GpuGraph::new(Arc::clone(&gpu));
        let t = b.tensor(&ones, shape).unwrap();
        let doubled = b.unary(Act::Affine(2.0, 0.0), &t).unwrap();
        b.read(&doubled).unwrap()
    };
    assert!(run().iter().all(|&v| v == 2.0));
    assert!(gpu.pool.kept() > 0, "a finished run keeps its buffers");
    let freed = gpu.pool.release();
    assert!(freed > 0);
    assert_eq!(gpu.pool.kept(), 0);
    assert!(run().iter().all(|&v| v == 2.0));
}

/// Linear layers over rows run as on a Mali GPU make what the CPU makes:
/// bias, activation and a residual, rows not a whole four, and maps kept
/// in f32 and in f16.
#[test]
fn linear_layers_as_on_a_mali_gpu_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    for (rows, inputs, outputs) in [(1, 4, 4), (7, 12, 8), (61, 64, 36), (130, 384, 128)] {
        let spec = ConvSpec::square(inputs, outputs, 1, 1, 0);
        let weight = noise(spec.weights(), 1);
        let bias = noise(outputs, 2);
        let x = noise(rows * inputs, 3);
        let residual = noise(rows * outputs, 4);
        fn run<B: Backend>(
            b: &mut B,
            spec: ConvSpec,
            (weight, bias, x, residual): (&[f32], &[f32], &[f32], &[f32]),
        ) -> Vec<f32> {
            let conv = b
                .conv_weights(spec, weight, Some(bias), Post::act(Act::Gelu))
                .unwrap();
            let x = b
                .tensor(x, Shape::rows(x.len() / spec.inputs, spec.inputs))
                .unwrap();
            let r = b
                .tensor(
                    residual,
                    Shape::rows(residual.len() / spec.outputs, spec.outputs),
                )
                .unwrap();
            let y = b.conv(&conv, &x, Some(&r)).unwrap();
            b.read(&y).unwrap()
        }
        let maps = (&weight[..], &bias[..], &x[..], &residual[..]);
        let want = run(&mut Cpu, spec, maps);
        let mut b = GpuGraph::new(Arc::clone(&gpu)).linear4(true);
        let got = run(&mut b, spec, maps);
        assert!(
            worst(&got, &want) < 1e-5,
            "{rows}x{inputs}->{outputs}: {}",
            worst(&got, &want)
        );
        let mut b = GpuGraph::new(Arc::clone(&gpu)).storing_half().linear4(true);
        let got = run(&mut b, spec, maps);
        assert!(
            worst(&got, &want) < HALF_STORED,
            "{rows}x{inputs}->{outputs} in f16: {}",
            worst(&got, &want)
        );
    }
}

/// Products run as on a Mali GPU make what the CPU makes: `b` as it is and
/// transposed, batches, rows not a whole four, maps in f32 and in f16.
#[test]
fn products_as_on_a_mali_gpu_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    gpu.mali.store(true, std::sync::atomic::Ordering::Relaxed);
    for (batch, m, n, k) in [
        (1, 1, 4, 4),
        (3, 7, 8, 12),
        (6, 61, 36, 64),
        (2, 130, 128, 32),
        // Rows not on whole fours, which run as elsewhere.
        (2, 33, 13, 7),
        (3, 66, 61, 64),
        (1, 9, 32, 41),
    ] {
        for transposed in [false, true] {
            let a = noise(batch * m * k, 1);
            let b_values = noise(batch * n * k, 2);
            let b_shape = if transposed {
                Shape::new(1, batch, n, k)
            } else {
                Shape::new(1, batch, k, n)
            };
            fn run<B: Backend>(
                b: &mut B,
                (a, a_shape): (&[f32], Shape),
                (values, shape): (&[f32], Shape),
                transposed: bool,
            ) -> Vec<f32> {
                let a = b.tensor(a, a_shape).unwrap();
                let other = b.tensor(values, shape).unwrap();
                let c = b.matmul(&a, &other, transposed).unwrap();
                b.read(&c).unwrap()
            }
            let a_in = (&a[..], Shape::new(1, batch, m, k));
            let b_in = (&b_values[..], b_shape);
            let want = run(&mut Cpu, a_in, b_in, transposed);
            let got = run(&mut GpuGraph::new(Arc::clone(&gpu)), a_in, b_in, transposed);
            assert!(
                worst(&got, &want) < 1e-5,
                "{batch}x{m}x{n}x{k} {transposed}: {}",
                worst(&got, &want)
            );
            let got = run(
                &mut GpuGraph::new(Arc::clone(&gpu)).storing_half(),
                a_in,
                b_in,
                transposed,
            );
            assert!(
                worst(&got, &want) < HALF_STORED,
                "{batch}x{m}x{n}x{k} {transposed} in f16: {}",
                worst(&got, &want)
            );
        }
    }
}
