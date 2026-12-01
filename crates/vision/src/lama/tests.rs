use std::path::{Path, PathBuf};

use cutlass_ml::graph::Cpu;

use super::*;

/// The 2-D real transform as PyTorch's `rfftn(norm="ortho")` defines it,
/// one channel `h` by `w`: (real, imaginary) for each row and each of the
/// first `w / 2 + 1` frequencies.
fn naive(x: &[f32], h: usize, w: usize) -> Vec<(f64, f64)> {
    let half = w / 2 + 1;
    let mut out = Vec::with_capacity(h * half);
    for ky in 0..h {
        for kx in 0..half {
            let (mut re, mut im) = (0.0, 0.0);
            for y in 0..h {
                for xx in 0..w {
                    let a = TAU * ((ky * y) as f64 / h as f64 + (kx * xx) as f64 / w as f64);
                    let v = f64::from(x[y * w + xx]);
                    re += v * a.cos();
                    im -= v * a.sin();
                }
            }
            let norm = ((h * w) as f64).sqrt();
            out.push((re / norm, im / norm));
        }
    }
    out
}

fn values(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|i| (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 500.0 - 1.0)
        .collect()
}

#[test]
fn the_spectrum_is_the_real_fourier_transform_and_comes_back() {
    let b = &mut Cpu;
    for (h, w) in [(4, 6), (5, 7), (8, 8)] {
        let c = 3;
        let x = values(h * w * c, 7);
        let tables = Tables::new(b, h, w).unwrap();
        let t = b.tensor(&x, Shape::new(1, h, w, c)).unwrap();
        let f = tables.spectrum(b, &t).unwrap();
        let half = w / 2 + 1;
        assert_eq!(b.shape(&f), Shape::new(1, h, half, 2 * c));
        let got = b.read(&f).unwrap();
        for channel in 0..c {
            let one: Vec<f32> = (0..h * w).map(|i| x[i * c + channel]).collect();
            for (i, (re, im)) in naive(&one, h, w).into_iter().enumerate() {
                let at = i * 2 * c + channel;
                assert!((f64::from(got[at]) - re).abs() < 1e-4, "{h}x{w} re {i}");
                assert!((f64::from(got[at + c]) - im).abs() < 1e-4, "{h}x{w} im {i}");
            }
        }
        let pic = tables.picture(b, &f).unwrap();
        let back = b.read(&pic).unwrap();
        for (a, z) in x.iter().zip(&back) {
            assert!((a - z).abs() < 1e-4, "{h}x{w} back");
        }
    }
}

#[test]
fn missing_weights_are_refused() {
    let b = &mut Cpu;
    let weights = std::collections::HashMap::<String, (Vec<usize>, Vec<f32>)>::new();
    assert!(Lama::new(b, &weights).is_err());
}

/// The big-lama folder beside the repository, if it was fetched.
pub(crate) fn source() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/lama-src");
    dir.join("big-lama/models/best.ckpt")
        .is_file()
        .then_some(dir)
}

/// Writes the generator's weights from big-lama's checkpoint, read with
/// nothing in it run, to `generator.safetensors` beside it, for the
/// PyTorch reference to load. Run by hand.
#[test]
#[ignore = "reads the 410 MB checkpoint"]
fn write_the_generator_weights() {
    let Some(dir) = source() else { return };
    let weights = cutlass_ml::weights::Weights::read(&dir.join("big-lama/models/best.ckpt"))
        .unwrap()
        .under("state_dict.generator");
    let mut bytes = Vec::new();
    let mut names = Vec::new();
    for name in weights.names() {
        let shape = weights.shape(name).unwrap().to_vec();
        let values = weights.get(name, &shape).unwrap();
        bytes.push(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        names.push((name.to_owned(), shape));
    }
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = names
        .iter()
        .zip(&bytes)
        .map(|((name, shape), data)| {
            (
                name.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), data)
                    .unwrap(),
            )
        })
        .collect();
    let total: usize = names.iter().map(|(_, s)| s.iter().product::<usize>()).sum();
    eprintln!("{} tensors, {total} values", names.len());
    safetensors::tensor::serialize_to_file(views, None, &dir.join("generator.safetensors"))
        .unwrap();
}

/// The PyTorch reference `tools/vision-models/scripts/lama_reference.py`
/// wrote, by name, as floats; and the shape of its input.
fn reference(dir: &Path) -> Option<std::collections::HashMap<String, Vec<f32>>> {
    let file = dir.join("reference.safetensors");
    if !file.is_file() || !dir.join("generator.safetensors").is_file() {
        return None;
    }
    let bytes = std::fs::read(&file).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    Some(
        ["input", "output", "down", "block0"]
            .iter()
            .map(|name| {
                let data = tensors.tensor(name).unwrap().data().to_vec();
                let floats = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                ((*name).to_owned(), floats)
            })
            .collect(),
    )
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Each stage's worst difference from PyTorch on `b`: after the way down,
/// after the first block, and the answer.
fn against_pytorch<B: Backend>(b: &mut B) -> Option<[f32; 3]> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/lama-src");
    let reference = reference(&dir)?;
    let weights = cutlass_ml::weights::Weights::read(&dir.join("generator.safetensors")).unwrap();
    let net = Lama::new(b, &weights).unwrap();
    let (h, w) = (128, 160);
    let x = b
        .tensor(&reference["input"], Shape::image(h, w, 4))
        .unwrap();
    let padded = b.pad(&x, [3, 3, 3, 3], Fill::Reflect).unwrap();
    let mut y = b.conv(&net.first, &padded, None).unwrap();
    for down in &net.downs {
        let padded = b.pad(&y, [1, 1, 1, 1], Fill::Reflect).unwrap();
        y = b.conv(down, &padded, None).unwrap();
    }
    let down = worst(&b.read(&y).unwrap(), &reference["down"]);
    let tables = Tables::new(b, h / 8, w / 8).unwrap();
    let [one, two] = &net.blocks[0];
    let z = one.forward(b, &y, &tables).unwrap();
    let z = two.forward(b, &z, &tables).unwrap();
    let y = b.binary(Binary::Add, &y, &z).unwrap();
    let block = worst(&b.read(&y).unwrap(), &reference["block0"]);
    let out = net.forward(b, &x).unwrap();
    let output = worst(&b.read(&out).unwrap(), &reference["output"]);
    Some([down, block, output])
}

#[test]
fn the_real_weights_make_what_pytorch_makes() {
    if let Some(worst) = against_pytorch(&mut Cpu) {
        eprintln!("cpu: down, block, output {worst:?}");
        assert!(worst[2] < 1e-4, "{worst:?} from PyTorch");
    }
}

#[test]
fn the_real_weights_on_the_gpu_make_what_pytorch_makes() {
    if !crate::made_up::gpu_or_skip() {
        return;
    }
    let gpu = std::sync::Arc::new(cutlass_ml_gpu::Gpu::open().unwrap());
    let mut b = cutlass_ml_gpu::GpuGraph::new(gpu);
    if let Some(worst) = against_pytorch(&mut b) {
        eprintln!("gpu: down, block, output {worst:?}");
        assert!(worst[2] < 1e-4, "{worst:?} from PyTorch");
    }
}

#[test]
fn the_real_weights_in_half_precision_stay_near_pytorch() {
    if !crate::made_up::gpu_or_skip() {
        return;
    }
    let gpu = std::sync::Arc::new(cutlass_ml_gpu::Gpu::open().unwrap());
    let mut b = cutlass_ml_gpu::GpuGraph::half(gpu);
    if !b.half_precision() {
        return;
    }
    if let Some(worst) = against_pytorch(&mut b) {
        eprintln!("gpu half: down, block, output {worst:?}");
        assert!(worst[2] < 0.02, "{worst:?} from PyTorch");
    }
}

/// How long the Fourier unit's two transforms and the block's other small
/// steps take on the GPU, 36 times over as the generator runs them, on the
/// 39 by 64 map of a 312 by 512 picture. Run by hand.
#[test]
#[ignore = "a timing, not a check"]
fn time_the_transforms() {
    if !crate::made_up::gpu_or_skip() {
        return;
    }
    let gpu = std::sync::Arc::new(cutlass_ml_gpu::Gpu::open().unwrap());
    let b = &mut cutlass_ml_gpu::GpuGraph::new(gpu);
    let (h, w) = (64, 39);
    let tables = Tables::new(b, h, w).unwrap();
    let x = b
        .tensor(&values(h * w * SPECTRAL, 3), Shape::new(1, h, w, SPECTRAL))
        .unwrap();
    let wide = b
        .tensor(&values(h * w * DIM, 5), Shape::new(1, h, w, DIM))
        .unwrap();
    let timed =
        |name: &str,
         b: &mut cutlass_ml_gpu::GpuGraph,
         run: &dyn Fn(&mut cutlass_ml_gpu::GpuGraph) -> cutlass_ml_gpu::GpuTensor| {
            let y = run(b);
            b.read(&y).unwrap();
            let start = std::time::Instant::now();
            let mut y = y;
            for _ in 0..36 {
                y = run(b);
            }
            let recorded = start.elapsed();
            b.read(&y).unwrap();
            eprintln!(
                "{name}, 36 times: {:.1?} ({recorded:.1?} recording)",
                start.elapsed()
            );
        };
    timed("spectrum and back", b, &|b| {
        let f = tables.spectrum(b, &x).unwrap();
        tables.picture(b, &f).unwrap()
    });
    timed("pad, split, add, join", b, &|b| {
        let padded = b.pad(&wide, [1, 1, 1, 1], Fill::Reflect).unwrap();
        let global = b.channels(&wide, LOCAL, GLOBAL).unwrap();
        let local = b.channels(&padded, 0, LOCAL).unwrap();
        let _ = b.binary(Binary::Add, &global, &global).unwrap();
        let sum = b.binary(Binary::Add, &wide, &wide).unwrap();
        let _ = local;
        b.concat(&[&sum]).unwrap()
    });
}
