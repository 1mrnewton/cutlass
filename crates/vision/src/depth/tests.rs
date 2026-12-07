use std::path::PathBuf;
use std::time::Instant;

use super::*;
use crate::made_up::{Made, gpu_or_skip, made_up};

const REQUIRE: &str = "CUTLASS_REQUIRE_DEPTH_MODEL";

fn local_models() -> PathBuf {
    crate::matte_frame::real::models("relight")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cutlass-depth-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn image(width: u32, height: u32, rgb: &[u8]) -> Image<'_> {
    Image { width, height, rgb }
}

/// A frame with something in it: a slope of light and a square.
fn frame(width: u32, height: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let inside = x > width / 3 && x < width * 2 / 3 && y > height / 3;
            let shade = (x * 255 / width.max(1)) as u8;
            rgb.extend_from_slice(&if inside {
                [200, 60, 40]
            } else {
                [shade, 120, 255 - shade]
            });
        }
    }
    rgb
}

/// Every weight the model reads, made up.
fn untrained() -> Made {
    made_up(5, |weights| Net::new(&mut Cpu, weights).map(|_| ()))
}

/// The frame and what transformers made of it, from
/// `tools/vision-models/scripts/fetch_depth.sh`.
fn reference() -> Option<(Vec<u8>, Vec<f32>)> {
    let dir = local_models();
    let file = dir.join("reference_frame.safetensors");
    if !dir.join(DEPTH_WEIGHTS).is_file() || !file.is_file() {
        assert!(
            std::env::var_os(REQUIRE).is_none(),
            "{REQUIRE} is set and the depth weights or {} are missing",
            file.display()
        );
        return None;
    }
    let bytes = std::fs::read(&file).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let rgb = tensors.tensor("rgb").unwrap();
    assert_eq!(rgb.shape(), [518, 686, 3]);
    let depth = tensors.tensor("depth").unwrap();
    assert_eq!(depth.shape(), [518, 686]);
    let depth = depth
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Some((rgb.data().to_vec(), depth))
}

/// The worst difference from transformers, as a share of its depth's
/// spread, and the mean.
fn against_transformers(compute: Compute) -> Option<(f32, f32)> {
    let (rgb, expected) = reference()?;
    let model = DepthModel::load(&local_models(), compute).unwrap();
    let got = model.estimate(&image(686, 518, &rgb)).unwrap();
    assert_eq!((got.width, got.height), (686, 518));
    let spread = expected.iter().copied().fold(f32::MIN, f32::max)
        - expected.iter().copied().fold(f32::MAX, f32::min);
    assert!(spread > 1.0, "transformers saw no depth: {spread}");
    let errors: Vec<f32> = got
        .values
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs() / spread)
        .collect();
    let worst = errors.iter().copied().fold(0.0, f32::max);
    let mean = errors.iter().sum::<f32>() / errors.len() as f32;
    Some((worst, mean))
}

fn say(text: &str) {
    let _ = std::io::Write::write_all(&mut std::io::stderr(), format!("{text}\n").as_bytes());
}

#[test]
fn the_cpu_matches_transformers() {
    if let Some((worst, mean)) = against_transformers(Compute::Cpu) {
        say(&format!("depth cpu: worst {worst}, mean {mean}"));
        assert!(worst < 2e-3 && mean < 2e-4, "worst {worst}, mean {mean}");
    }
}

#[test]
fn the_gpu_matches_transformers() {
    if !gpu_or_skip() {
        return;
    }
    if let Some((worst, mean)) = against_transformers(Compute::Gpu) {
        say(&format!("depth gpu: worst {worst}, mean {mean}"));
        assert!(worst < 5e-3 && mean < 5e-4, "worst {worst}, mean {mean}");
    }
}

#[test]
fn the_gpu_makes_what_the_cpu_makes() {
    if !gpu_or_skip() {
        return;
    }
    let weights = untrained();
    let cpu = DepthModel::from(&weights, Compute::Cpu).unwrap();
    let gpu = DepthModel::from(&weights, Compute::Gpu).unwrap();
    // Read at a grid of its own, the positions resampled.
    let rgb = frame(150, 100);
    let a = cpu.estimate_at(&image(150, 100, &rgb), 70).unwrap();
    let b = gpu.estimate_at(&image(150, 100, &rgb), 70).unwrap();
    assert_eq!((a.width, a.height), (112, 70));
    assert_eq!((a.width, a.height), (b.width, b.height));
    let largest = a.values.iter().copied().fold(0.0, f32::max);
    let worst = a
        .values
        .iter()
        .zip(&b.values)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    // The GPU keeps its maps in f16, each value rounded by up to 2⁻¹¹
    // (4.9e-4) of itself each time it is stored: 3.5e-4 here, where
    // keeping them in f32 came within 1e-4.
    assert!(worst < 1e-3 * largest.max(1.0), "{worst} of {largest}");
    // Not a flat answer, which any two backends would agree on.
    let least = a.values.iter().copied().fold(f32::MAX, f32::min);
    assert!(largest - least > 1e-3, "{least} to {largest}");
}

#[test]
fn a_frame_is_read_at_whole_patches_with_its_short_side_at_518() {
    assert_eq!(DepthModel::grid(518, 518), (37, 37));
    assert_eq!(DepthModel::grid(1920, 1080), (66, 37));
    assert_eq!(DepthModel::grid(1080, 1920), (37, 66));
    assert_eq!(DepthModel::grid(100, 50), (74, 37));
    assert_eq!(DepthModel::grid(1, 1), (37, 37));
    assert_eq!(DepthModel::grid_at(1920, 1080, 364), (46, 26));
    assert_eq!(DepthModel::grid_at(1920, 1080, 0), (2, 1));
    let model = DepthModel::untrained(Compute::Cpu).unwrap();
    let rgb = frame(64, 36);
    let map = model.estimate(&image(64, 36, &rgb)).unwrap();
    let (pw, ph) = DepthModel::grid(64, 36);
    assert_eq!((map.width, map.height), (pw * 14, ph * 14));
    assert_eq!(map.values.len(), (map.width * map.height) as usize);
    assert!(map.values.iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn resampling_the_learned_grid_to_its_own_size_keeps_it() {
    let side = 3;
    let from: Vec<f32> = (0..side * side * WIDTH).map(|i| (i % 97) as f32).collect();
    let same = bicubic(&from, side, side, side);
    assert!(from.iter().zip(&same).all(|(a, b)| (a - b).abs() < 1e-4));
    // A flat grid stays flat at any size, its weights summing to one.
    let flat = vec![2.5_f32; side * side * WIDTH];
    assert!(
        bicubic(&flat, side, 7, 5)
            .iter()
            .all(|v| (v - 2.5).abs() < 1e-5)
    );
}

#[test]
fn a_frame_is_scaled_as_the_backend_scales_it_normalized() {
    // Down and up, across a band of threads, with edges on both sides.
    for (width, height, h, w) in [(150, 100, 56, 84), (37, 23, 70, 42)] {
        let rgb = frame(width, height);
        let ours = scaled(&image(width, height, &rgb), h, w);
        let normalized: Vec<f32> = rgb
            .iter()
            .enumerate()
            .map(|(at, byte)| (f32::from(*byte) / 255.0 - MEAN[at % 3]) / SPREAD[at % 3])
            .collect();
        let mut b = Cpu;
        let x = b
            .tensor(
                &normalized,
                Shape::image(height as usize, width as usize, 3),
            )
            .unwrap();
        let theirs = b
            .resize(
                &x,
                h,
                w,
                Resize::Bilinear {
                    align_corners: false,
                },
            )
            .unwrap();
        let theirs = b.read(&theirs).unwrap();
        assert_eq!(ours.len(), theirs.len());
        let worst = ours
            .iter()
            .zip(&theirs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(worst < 1e-5, "{width}x{height} to {w}x{h}: {worst}");
    }
}

#[test]
fn an_empty_wrong_sized_or_huge_frame_is_refused() {
    let model = DepthModel::untrained(Compute::Cpu).unwrap();
    for (w, h, bytes) in [
        (0, 4, 0),
        (4, 4, 47),
        (DEPTH_MAX_SIDE + 1, 1, 3 * (DEPTH_MAX_SIDE as usize + 1)),
    ] {
        let rgb = vec![0_u8; bytes];
        assert!(
            matches!(
                model.estimate(&image(w, h, &rgb)),
                Err(VisionError::Image { .. })
            ),
            "{w}x{h} with {bytes}"
        );
    }
}

#[test]
fn missing_damaged_or_foreign_weights_are_refused() {
    let dir = scratch("refused");
    let Err(VisionError::Weights { path, message }) = DepthModel::load(&dir, Compute::Cpu) else {
        panic!("loaded without weights");
    };
    assert_eq!(path, dir.join(DEPTH_WEIGHTS));
    assert_eq!(message, "missing");
    std::fs::write(dir.join(DEPTH_WEIGHTS), b"not weights").unwrap();
    assert!(matches!(
        DepthModel::load(&dir, Compute::Cpu),
        Err(VisionError::Weights { .. })
    ));
    let mut weights = untrained();
    let name = "neck.reassemble_stage.layers.0.resize.weight";
    weights.get_mut(name).unwrap().0 = vec![48, 48, 2, 2];
    assert!(DepthModel::from(&weights, Compute::Cpu).is_err());
    weights.remove(name);
    assert!(DepthModel::from(&weights, Compute::Cpu).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

fn time_1080p(compute: Compute, side: u32) {
    let model = DepthModel::untrained(compute).unwrap();
    let rgb = frame(1920, 1080);
    let started = Instant::now();
    model.estimate_at(&image(1920, 1080, &rgb), side).unwrap();
    let first = started.elapsed();
    let started = Instant::now();
    let runs = 5;
    for _ in 0..runs {
        model.estimate_at(&image(1920, 1080, &rgb), side).unwrap();
    }
    let each = started.elapsed() / runs;
    let _ = std::io::Write::write_all(
        &mut std::io::stderr(),
        format!(
            "depth 1080p read at {side} on {compute:?}: first {first:?}, then {each:?} a frame\n"
        )
        .as_bytes(),
    );
}

#[test]
#[ignore = "timing; run with --release --ignored --nocapture"]
fn depth_1080p_on_the_gpu() {
    for side in [DEPTH_SIDE, 364, 280] {
        time_1080p(Compute::Gpu, side);
    }
}

#[test]
#[ignore = "timing; run with --release --ignored --nocapture"]
fn depth_1080p_on_the_cpu() {
    time_1080p(Compute::Cpu, 364);
}

/// Where a 1080p frame's time goes on the GPU at `DEPTH_PROFILE_SIDE`
/// (default 280), by kind of operation, each waited for; and the run
/// unwaited, recorded against submitted and finished. `DEPTH_PROFILE_HALF`
/// keeps the maps in f16, as the model runs where the GPU is trusted with
/// half.
#[test]
#[ignore = "a profile on made-up weights; run with --release --ignored --nocapture"]
fn depth_profile_on_the_gpu() {
    use crate::engine::{Half, Place};
    use crate::timed::Timed;
    if !gpu_or_skip() {
        return;
    }
    let side: u32 = std::env::var("DEPTH_PROFILE_SIDE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(280);
    let gpu = cutlass_ml_gpu::Gpu::shared().unwrap();
    let weights = made_up(5, |weights| Net::new(&mut Cpu, weights).map(|_| ()));
    let (pw, ph) = DepthModel::grid_at(1920, 1080, side);
    let (h, w) = (ph as usize * PATCH, pw as usize * PATCH);
    let rgb = frame(1920, 1080);
    let values = scaled(&image(1920, 1080, &rgb), h, w);
    let shape = Shape::image(h, w, 3);
    let half = if std::env::var_os("DEPTH_PROFILE_HALF").is_some() {
        Half::STORE
    } else {
        Half::NONE
    };
    eprintln!(
        "{}, maps in {}",
        gpu.name(),
        if half.store { "f16" } else { "f32" }
    );
    let mut plain = Place::graph(&gpu, half);
    let net = Net::new(&mut plain, &weights).unwrap();
    for _ in 0..4 {
        let before = plain.dispatches();
        let started = Instant::now();
        let x = plain.tensor(&values, shape).unwrap();
        let depth = net.forward(&mut plain, &x).unwrap();
        let recorded = started.elapsed();
        plain.flush();
        let submitted = started.elapsed();
        plain.read(&depth).unwrap();
        eprintln!(
            "{h}x{w}: {} dispatches recorded in {recorded:?}, submitted in {submitted:?}, ran in {:?}",
            plain.dispatches() - before,
            started.elapsed()
        );
    }
    let mut graph = Place::graph(&gpu, half);
    let sync = graph.tensor(&[0.0], Shape::image(1, 1, 1)).unwrap();
    let mut b = Timed {
        b: &mut graph,
        sync,
        spent: Default::default(),
        double: None,
    };
    let net = Net::new(&mut b, &weights).unwrap();
    if std::env::var_os("DOUBLED").is_some() {
        let kinds = [
            "nothing",
            "crop",
            "attention",
            "layer norm",
            "permute",
            "conv 1x1 384->1536",
            "conv 1x1 1536->384",
            "conv 1x1 384->1152",
            "conv 1x1 384->384",
            "conv 3x3",
            "unary",
            "resize",
            "binary",
            "concat",
        ];
        let mut plain = std::time::Duration::ZERO;
        for kind in kinds {
            b.double = Some(kind);
            let mut fastest = std::time::Duration::MAX;
            for _ in 0..6 {
                let started = Instant::now();
                run_on(&mut b, &net, &values, shape).unwrap();
                fastest = fastest.min(started.elapsed());
            }
            if kind == "nothing" {
                plain = fastest;
            }
            eprintln!(
                "{kind}: {:?} more than {plain:?}",
                fastest.saturating_sub(plain)
            );
        }
        return;
    }
    for run in 0..3 {
        b.spent.clear();
        let started = Instant::now();
        run_on(&mut b, &net, &values, shape).unwrap();
        let total = started.elapsed();
        if run < 2 {
            continue;
        }
        let mut rows: Vec<_> = b.spent.iter().collect();
        rows.sort_by_key(|a| std::cmp::Reverse(a.1.1));
        for (kind, (count, spent)) in rows.into_iter().take(30) {
            eprintln!("{spent:>12.3?} {count:>4} {kind}");
        }
        eprintln!("total, each waited for: {total:?}");
    }
}
