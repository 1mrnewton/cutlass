//! `speech gpu`: each of the GPU encoder's operations at the shapes 30 s
//! of speech gives it, timed alone, and what it adds up to over the 24
//! blocks. Shows where the GPU's time goes on a device.

use std::fmt::Write as _;
use std::time::Instant;

use cutlass_ml::Quantized;
use cutlass_ml_gpu::{Epilogue, Gpu, Product, Recorder, Strided, Tensor};

use super::Args;
use crate::BenchError;

const TIME: usize = 375;
const HIDDEN: usize = 1024;
const WIDE: usize = 4096;
const HEADS: usize = 8;
const HEAD: usize = 128;
const BLOCKS: f64 = 24.0;

fn failed(error: impl std::fmt::Display) -> BenchError {
    BenchError::Io(error.to_string())
}

fn values(count: usize, seed: &mut u64) -> Vec<f32> {
    (0..count)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32).mul_add(2.0, -1.0)
        })
        .collect()
}

/// Best time of one `op`, from three passes of `runs` copies.
fn time(
    gpu: &Gpu,
    runs: usize,
    out: &Tensor,
    op: &dyn Fn(&mut Recorder<'_>) -> Result<(), cutlass_ml_gpu::GpuError>,
) -> Result<f64, BenchError> {
    // A first pass builds what the driver builds lazily.
    let mut pass = gpu.record();
    op(&mut pass).map_err(failed)?;
    gpu.submit(pass);
    gpu.read(out).map_err(failed)?;
    let mut best = f64::MAX;
    for _ in 0..3 {
        let started = Instant::now();
        let mut pass = gpu.record();
        for _ in 0..runs {
            op(&mut pass).map_err(failed)?;
        }
        gpu.submit(pass);
        gpu.read(out).map_err(failed)?;
        best = best.min(started.elapsed().as_secs_f64() / runs as f64);
    }
    Ok(best)
}

pub(super) fn gpu(args: &Args) -> Result<String, BenchError> {
    let gpu = Gpu::open().map_err(failed)?;
    let runs = args.runs.max(3) * 4;
    let mut seed = 3;
    let mut report = format!("{}\n", gpu.name());
    let mut total = 0.0;
    let mut line = |report: &mut String, name: &str, seconds: f64, flops: f64, per_block: f64| {
        let encode = seconds * per_block * BLOCKS;
        total += encode;
        let _ = writeln!(
            report,
            "{name:<34} {:>8.3} ms  {:>6.0} GFLOP/s  x{per_block} per block = {:>6.1} ms",
            seconds * 1e3,
            flops / seconds / 1e9,
            encode * 1e3
        );
    };
    let span = 2 * TIME - 1;
    for (name, rows, outputs, inputs, per_block) in [
        ("byte multiply up 375x4096x1024", TIME, WIDE, HIDDEN, 2.0),
        ("byte multiply down 375x1024x4096", TIME, HIDDEN, WIDE, 2.0),
        ("byte multiply 375x1024x1024", TIME, HIDDEN, HIDDEN, 5.0),
        ("byte multiply 749x1024x1024", span, HIDDEN, HIDDEN, 1.0),
        ("byte multiply 375x2048x1024", TIME, 2 * HIDDEN, HIDDEN, 1.0),
    ] {
        let stored = Quantized::of(&values(outputs * inputs, &mut seed), outputs, inputs)
            .map_err(|_| BenchError::Io("weight shape".into()))?;
        let layer = gpu.linear(&stored, None).map_err(failed)?;
        let x = gpu
            .upload(&values(rows * inputs, &mut seed))
            .map_err(failed)?;
        let out = gpu.zeros(rows * outputs).map_err(failed)?;
        let seconds = time(&gpu, runs, &out, &|pass| {
            pass.linear(&x, rows, &layer, &out, Epilogue::Store)
        })?;
        line(
            &mut report,
            name,
            seconds,
            2.0 * (rows * outputs * inputs) as f64,
            per_block,
        );
    }
    let heads = Strided {
        offset: 0,
        row: HIDDEN,
        batch: HEAD,
    };
    let q = gpu
        .upload(&values(TIME * HIDDEN, &mut seed))
        .map_err(failed)?;
    let rel = gpu
        .upload(&values(span * HIDDEN, &mut seed))
        .map_err(failed)?;
    let square = Strided {
        offset: 0,
        row: TIME,
        batch: TIME * TIME,
    };
    let scores = gpu.zeros(HEADS * TIME * TIME).map_err(failed)?;
    let placed_at = Strided {
        offset: 0,
        row: span,
        batch: TIME * span,
    };
    let placed = gpu.zeros(HEADS * TIME * span).map_err(failed)?;
    let mixed = gpu.zeros(TIME * HIDDEN).map_err(failed)?;
    let size = |m, n, k| Product {
        m,
        n,
        k,
        batch: HEADS,
    };
    let seconds = time(&gpu, runs, &scores, &|pass| {
        pass.matmul(
            size(TIME, TIME, HEAD),
            (&q, heads),
            (&q, heads),
            true,
            (&scores, square),
        )
    })?;
    line(
        &mut report,
        "scores 8x375x375x128",
        seconds,
        2.0 * (HEADS * TIME * TIME * HEAD) as f64,
        1.0,
    );
    let seconds = time(&gpu, runs, &placed, &|pass| {
        pass.matmul(
            size(TIME, span, HEAD),
            (&q, heads),
            (&rel, heads),
            true,
            (&placed, placed_at),
        )
    })?;
    line(
        &mut report,
        "positions 8x375x749x128",
        seconds,
        2.0 * (HEADS * TIME * span * HEAD) as f64,
        1.0,
    );
    let seconds = time(&gpu, runs, &mixed, &|pass| {
        pass.matmul(
            size(TIME, HEAD, TIME),
            (&scores, square),
            (&q, heads),
            false,
            (&mixed, heads),
        )
    })?;
    line(
        &mut report,
        "weights x values 8x375x128x375",
        seconds,
        2.0 * (HEADS * TIME * TIME * HEAD) as f64,
        1.0,
    );
    let seconds = time(&gpu, runs, &scores, &|pass| {
        pass.relative_softmax(&scores, &placed, HEADS, TIME, 0.088)
    })?;
    line(&mut report, "relative softmax", seconds, 0.0, 1.0);
    let w = gpu.upload(&values(HIDDEN, &mut seed)).map_err(failed)?;
    let normed = gpu.zeros(TIME * HIDDEN).map_err(failed)?;
    let seconds = time(&gpu, runs, &normed, &|pass| {
        pass.layer_norm(&q, &w, &w, &normed, HIDDEN, 1e-5)
    })?;
    line(&mut report, "layer norm", seconds, 0.0, 5.0);
    let doubled = gpu
        .upload(&values(TIME * 2 * HIDDEN, &mut seed))
        .map_err(failed)?;
    let seconds = time(&gpu, runs, &mixed, &|pass| {
        pass.gate(&doubled, &mixed, HIDDEN)
    })?;
    line(&mut report, "gate", seconds, 0.0, 1.0);
    let taps = gpu.upload(&values(9 * HIDDEN, &mut seed)).map_err(failed)?;
    let seconds = time(&gpu, runs, &normed, &|pass| {
        pass.depthwise(&mixed, &taps, &w, &w, &w, &normed)
    })?;
    line(&mut report, "depthwise convolution", seconds, 0.0, 1.0);
    let _ = writeln!(report, "sum over 24 blocks: {:.1} ms", total * 1e3);
    Ok(report)
}
