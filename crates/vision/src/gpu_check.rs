//! Whether this machine's GPU gives the vision models' answers.
//!
//! A GPU path can be built and still be wrong on one machine: burn's
//! kernels once gave wrong masks on an iPhone, and a phone's Vulkan driver
//! aborted the process (see `tools/ml-bench/README.md`). So before the
//! models use a GPU, [`check_gpu`] runs a small network made of the layers
//! they use (convolutions, a deformable one, attention, norms, resizing,
//! warping by a sampled grid) on
//! the GPU and on the CPU, with the same made-up weights, and compares.
//!
//! A driver that aborts takes the process with it, so a shell runs the
//! check in a process of its own and trusts the GPU only when that process
//! says it passed.

use std::collections::HashMap;
use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, ConvSpec, Cpu, Outside, Post, Resize, Shape};
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::VisionError;
use crate::engine::{Source, model_error};

/// The check's picture: three channels, this many pixels a side.
const SIDE: usize = 32;
/// Channels inside the check's network.
const WIDTH: usize = 8;
/// Tokens a side in its attention.
const TOKENS: usize = 8;
/// Channels of its wide layer: a convolution there sums 576 products, as
/// Enhance quality's do, which is where half floats lose most.
const WIDE: usize = 64;

/// The largest buffer the models ask for, rounded up: BiRefNet and SAM 2
/// at 1024 each ask for 240 MiB. Mesa's software Vulkan (lavapipe) holds
/// 128 MiB.
const LARGEST: usize = 256 << 20;

/// The most a GPU answer in 32-bit floats may differ from the CPU's.
const F32_WORST: f32 = 1e-3;
/// The same in 16-bit floats, which keep about three decimal digits.
const F16_WORST: f32 = 3e-2;

/// What the GPU passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCheck {
    /// Models may run in 16-bit floats on it, for speed. Only on Apple's
    /// GPUs, the Mac's and the iPhone's, which share Metal and its shader
    /// compiler:
    /// on Vulkan (lavapipe) Enhance quality in half floats came out 8 levels
    /// from PyTorch where Metal's are 2, though this check's own network
    /// differed alike on both, so a Vulkan GPU keeps 32-bit floats until
    /// half ones are measured on real cards.
    pub half: bool,
}

/// Run the check network on the GPU and the CPU and compare: `Ok` when
/// the GPU opens and agrees in 32-bit floats. A build with no GPU path is
/// [`VisionError::NoGpu`]; a GPU that disagrees is [`VisionError::Model`].
/// A broken driver can abort the process instead of returning: run this in
/// a process of its own.
pub fn check_gpu() -> Result<GpuCheck, VisionError> {
    if !crate::gpu_available() {
        return Err(VisionError::NoGpu);
    }
    let gpu = Gpu::shared().map_err(|_| VisionError::NoGpu)?;
    holds_largest(&gpu)?;
    let (full, half) = differences(&gpu)?;
    if full > F32_WORST {
        return Err(VisionError::Model {
            message: format!("the GPU's answers differ from the CPU's by up to {full}"),
        });
    }
    Ok(GpuCheck {
        half: cfg!(target_vendor = "apple") && half.is_some_and(|half| half <= F16_WORST),
    })
}

/// Whether the GPU holds a buffer as large as the models' largest, and
/// reads it right: the mean of each of its 4096 parts is 1.
fn holds_largest(gpu: &Arc<Gpu>) -> Result<(), VisionError> {
    let side = 8192;
    let count = LARGEST / size_of::<f32>();
    let failed = |error: String| VisionError::Model {
        message: format!(
            "the GPU cannot hold the models' {} MiB buffers: {error}",
            LARGEST >> 20
        ),
    };
    let b = &mut GpuGraph::new(Arc::clone(gpu));
    let means = b
        .tensor(&vec![1.0_f32; count], Shape::image(side, count / side, 1))
        .and_then(|ones| b.mean_pool(&ones, 64, 64))
        .and_then(|means| b.read(&means))
        .map_err(|error| failed(error.to_string()))?;
    if means.len() != 64 * 64 || means.iter().any(|mean| (mean - 1.0).abs() > 1e-3) {
        return Err(failed("its parts did not read back as they were".into()));
    }
    Ok(())
}

/// How far the GPU's answers are from the CPU's in 32-bit floats, and in
/// 16-bit ones where the GPU has them and they run.
fn differences(gpu: &Arc<Gpu>) -> Result<(f32, Option<f32>), VisionError> {
    let weights = made_up_weights();
    let want = run(&mut Cpu, &weights)?;
    let full = worst(&want, &run(&mut GpuGraph::new(Arc::clone(gpu)), &weights)?)?;
    let mut half = GpuGraph::half(Arc::clone(gpu));
    let half = if half.half_precision() {
        run(&mut half, &weights)
            .and_then(|halved| worst(&want, &halved))
            .ok()
    } else {
        None
    };
    Ok((full, half))
}

/// The largest difference between `a` and `b`, which must be the same
/// length and finite.
fn worst(a: &[f32], b: &[f32]) -> Result<f32, VisionError> {
    if a.len() != b.len() || a.is_empty() {
        return Err(VisionError::Model {
            message: format!("the check gave {} and {} values", a.len(), b.len()),
        });
    }
    let mut worst = 0.0_f32;
    for (x, y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return Err(VisionError::Model {
                message: "the check gave a value that is not a number".into(),
            });
        }
        worst = worst.max((x - y).abs());
    }
    Ok(worst)
}

type Made = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// The check network's layers and their shapes, PyTorch's layout.
const LAYERS: [(&str, [usize; 4]); 12] = [
    ("stem", [WIDTH, 3, 3, 3]),
    ("widen", [WIDE, WIDTH, 3, 3]),
    ("wide", [WIDE, WIDE, 3, 3]),
    ("narrow", [WIDTH, WIDE, 3, 3]),
    ("offset", [18, WIDTH, 3, 3]),
    ("modulator", [9, WIDTH, 3, 3]),
    ("deform", [WIDTH, WIDTH, 3, 3]),
    ("norm", [WIDTH, 1, 1, 1]),
    ("query", [WIDTH, WIDTH, 1, 1]),
    ("key", [WIDTH, WIDTH, 1, 1]),
    ("value", [WIDTH, WIDTH, 1, 1]),
    // A transposed convolution's weight is inputs first.
    ("up", [WIDTH, 4, 2, 2]),
];

/// Every weight a fixed made-up value, the same on any processor.
fn made_up_weights() -> Made {
    let mut seed = 1;
    let mut made = Made::new();
    for (name, shape) in LAYERS {
        let outputs = if name == "up" { shape[1] } else { shape[0] };
        let count = shape.iter().product();
        made.insert(
            format!("{name}.weight"),
            (shape.to_vec(), made_up(&mut seed, count, 0.3)),
        );
        made.insert(
            format!("{name}.bias"),
            (vec![outputs], made_up(&mut seed, outputs, 0.3)),
        );
    }
    made
}

/// `count` values in `-scale..scale` from a small fixed generator, carried
/// on from `seed`.
fn made_up(seed: &mut u32, count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*seed >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// A small network of the layers the models use: convolutions (one 64
/// channels wide), a deformable one, a layer norm, GELU, a resize,
/// attention, a transposed convolution and a warp by a sampled grid.
fn forward<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    picture: &[f32],
) -> Result<Vec<f32>, MlError> {
    let conv = |b: &mut B, name: &str, act: Act, by: f32| -> Result<B::Conv, MlError> {
        let (_, shape) = LAYERS
            .iter()
            .find(|(layer, _)| *layer == name)
            .ok_or(MlError::Shape)?;
        let [to, from, k, _] = *shape;
        let mut weight = weights.get(&format!("{name}.weight"), shape)?.to_vec();
        let mut bias = weights.get(&format!("{name}.bias"), &[to])?.to_vec();
        weight
            .iter_mut()
            .chain(bias.iter_mut())
            .for_each(|v| *v *= by);
        b.conv_weights(
            ConvSpec::square(from, to, k, 1, k / 2),
            &weight,
            Some(&bias),
            Post::act(act),
        )
    };
    let stem = conv(b, "stem", Act::Relu, 1.0)?;
    let widen = conv(b, "widen", Act::Relu, 1.0)?;
    let wide = conv(b, "wide", Act::Relu, 1.0)?;
    let narrow = conv(b, "narrow", Act::Relu, 1.0)?;
    let offset = conv(b, "offset", Act::None, 0.5)?;
    let modulator = conv(b, "modulator", Act::Sigmoid, 1.0)?;
    let deform = conv(b, "deform", Act::None, 1.0)?;
    // The scores' division by the root of the width, in the queries.
    let query = conv(b, "query", Act::None, 1.0 / (WIDTH as f32).sqrt())?;
    let key = conv(b, "key", Act::None, 1.0)?;
    let value = conv(b, "value", Act::None, 1.0)?;
    let up_weight = weights.get("up.weight", &[WIDTH, 4, 2, 2])?;
    let up_bias = weights.get("up.bias", &[4])?;
    let up_spec = ConvSpec {
        transposed: true,
        ..ConvSpec::square(WIDTH, 4, 2, 2, 0)
    };
    let up = b.conv_weights(up_spec, up_weight, Some(up_bias), Post::act(Act::Sigmoid))?;
    let gamma = b.tensor(
        weights.get("norm.weight", &[WIDTH, 1, 1, 1])?,
        Shape::image(1, 1, WIDTH),
    )?;
    let beta = b.tensor(
        weights.get("norm.bias", &[WIDTH])?,
        Shape::image(1, 1, WIDTH),
    )?;

    let x = b.tensor(picture, Shape::image(SIDE, SIDE, 3))?;
    let x = b.conv(&stem, &x, None)?;
    let x = b.conv(&widen, &x, None)?;
    let x = b.conv(&wide, &x, None)?;
    let x = b.conv(&narrow, &x, None)?;
    let offsets = b.conv(&offset, &x, None)?;
    let mask = b.conv(&modulator, &x, None)?;
    let x = b.deform(&deform, &x, &offsets, &mask)?;
    let x = b.layer_norm(&x, &gamma, &beta, 1e-5)?;
    let x = b.unary(Act::Gelu, &x)?;
    let pooled = b.resize(
        &x,
        TOKENS,
        TOKENS,
        Resize::Bilinear {
            align_corners: false,
        },
    )?;
    let q = b.conv(&query, &pooled, None)?;
    let k = b.conv(&key, &pooled, None)?;
    let v = b.conv(&value, &pooled, None)?;
    let rows = Shape::new(1, 1, TOKENS * TOKENS, WIDTH);
    let (q, k, v) = (
        b.reshape(&q, rows)?,
        b.reshape(&k, rows)?,
        b.reshape(&v, rows)?,
    );
    let scores = b.matmul(&q, &k, true)?;
    let scores = b.softmax(&scores)?;
    let mixed = b.matmul(&scores, &v, false)?;
    let grid = b.reshape(&mixed, Shape::image(TOKENS, TOKENS, WIDTH))?;
    let up = b.conv(&up, &grid, None)?;
    // Warp by a grid made from the map itself, -1 to 1.
    let at = b.channels(&up, 0, 2)?;
    let at = b.unary(Act::Affine(2.0, -1.0), &at)?;
    let warped = b.grid_sample(&up, &at, true, Outside::Border)?;
    let out = b.resize(
        &warped,
        SIDE,
        SIDE,
        Resize::Bilinear {
            align_corners: false,
        },
    )?;
    b.read(&out)
}

/// The check network's answer on `b`.
fn run<B: Backend>(b: &mut B, weights: &dyn Source) -> Result<Vec<f32>, VisionError> {
    let mut seed = 7;
    let picture = made_up(&mut seed, 3 * SIDE * SIDE, 1.0);
    forward(b, weights, &picture).map_err(model_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_check_network_gives_the_same_answer_twice_on_the_cpu() {
        let weights = made_up_weights();
        let first = run(&mut Cpu, &weights).unwrap();
        assert_eq!(first.len(), 4 * SIDE * SIDE);
        assert_eq!(worst(&first, &run(&mut Cpu, &weights).unwrap()), Ok(0.0));
        assert!(first.iter().any(|value| (value - first[0]).abs() > 1e-3));
    }

    #[test]
    fn answers_of_other_lengths_or_not_numbers_fail() {
        assert!(worst(&[1.0], &[1.0, 2.0]).is_err());
        assert!(worst(&[], &[]).is_err());
        assert!(worst(&[f32::NAN], &[1.0]).is_err());
        assert_eq!(worst(&[1.0, 2.0], &[1.5, 2.0]), Ok(0.5));
    }

    #[test]
    fn this_machines_gpu_passes() {
        let Ok(gpu) = Gpu::shared() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let (full, half) = differences(&gpu).unwrap();
        eprintln!("GPU apart from the CPU: {full} in f32, {half:?} in f16");
        if gpu.largest() * size_of::<f32>() < LARGEST {
            // A GPU that cannot bind the models' largest buffer, as Mesa's
            // software Vulkan on CI cannot, fails the check: the models run
            // on the CPU there.
            assert!(check_gpu().is_err());
            return;
        }
        let passed = check_gpu().unwrap();
        assert_eq!(passed.half, cfg!(target_os = "macos") && half.is_some());
    }
}
