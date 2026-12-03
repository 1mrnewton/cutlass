use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::*;

/// A frame whose pixels all differ: a smooth gradient with a pattern.
fn frame(width: u32, height: u32) -> Vec<u8> {
    (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                let v = |k: u32| ((x * (3 + k) + y * (7 - k) + (x * y) % (11 + k)) % 256) as u8;
                [v(0), v(1), v(2)]
            })
        })
        .collect()
}

fn image(width: u32, height: u32, rgb: &[u8]) -> Image<'_> {
    Image { width, height, rgb }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cutlass-enhance-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

type Made = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Weights as PyTorch starts them: each convolution's uniform within one
/// over the root of its inputs, each slope 0.25.
fn untrained() -> Made {
    let mut seed = 1u64;
    let mut uniform = |count: usize, bound: f32| -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32).mul_add(2.0, -1.0) * bound
            })
            .collect()
    };
    let mut weights = Made::new();
    let grown = (SCALE * SCALE) as usize;
    let shapes = std::iter::once((3, FEATURES))
        .chain(std::iter::repeat_n((FEATURES, FEATURES), BODY))
        .chain(std::iter::once((FEATURES, 3 * grown)));
    for (i, (inputs, outputs)) in shapes.enumerate() {
        let bound = 1.0 / ((inputs * 9) as f32).sqrt();
        weights.insert(
            format!("body.{}.weight", 2 * i),
            (
                vec![outputs, inputs, 3, 3],
                uniform(outputs * inputs * 9, bound),
            ),
        );
        weights.insert(
            format!("body.{}.bias", 2 * i),
            (vec![outputs], uniform(outputs, bound)),
        );
        if i <= BODY {
            weights.insert(
                format!("body.{}.weight", 2 * i + 1),
                (vec![outputs], vec![0.25; outputs]),
            );
        }
    }
    weights
}

fn gpu_or_skip() -> bool {
    let has = cutlass_ml_gpu::Gpu::shared().is_ok();
    if !has {
        eprintln!("skipped: no GPU");
    }
    has
}

#[test]
fn a_frame_comes_out_four_times_larger() {
    let enhancer = Enhancer::from(&untrained(), Compute::Cpu).unwrap();
    let rgb = frame(9, 5);
    let out = enhancer.enhance(&image(9, 5, &rgb)).unwrap();
    assert_eq!((out.width, out.height), (36, 20));
    assert_eq!(out.rgb.len(), 36 * 20 * 3);
}

#[test]
fn with_nothing_learned_the_frame_is_grown_by_nearest_neighbour() {
    // The last convolution at zero leaves only the grown frame, which
    // checks the shuffle puts each colour's sixteen copies in its block.
    let mut weights = untrained();
    let last = 2 * (BODY + 1);
    for name in [format!("body.{last}.weight"), format!("body.{last}.bias")] {
        let entry = weights.get_mut(&name).unwrap();
        entry.1.fill(0.0);
    }
    let enhancer = Enhancer::from(&weights, Compute::Cpu).unwrap();
    let (w, h) = (7, 4);
    let rgb = frame(w, h);
    let out = enhancer.enhance(&image(w, h, &rgb)).unwrap();
    for y in 0..h * SCALE {
        for x in 0..w * SCALE {
            let from = (((y / SCALE) * w + x / SCALE) * 3) as usize;
            let to = ((y * w * SCALE + x) * 3) as usize;
            assert_eq!(&out.rgb[to..to + 3], &rgb[from..from + 3], "({x}, {y})");
        }
    }
}

#[test]
fn the_gpu_makes_the_cpu_frame_a_level_or_two_apart_at_most() {
    if !gpu_or_skip() {
        return;
    }
    let weights = untrained();
    let cpu = Enhancer::from(&weights, Compute::Cpu).unwrap();
    let gpu = Enhancer::from(&weights, Compute::Gpu).unwrap();
    let rgb = frame(40, 24);
    let a = cpu.enhance(&image(40, 24, &rgb)).unwrap();
    let b = gpu.enhance(&image(40, 24, &rgb)).unwrap();
    let worst = a.rgb.iter().zip(&b.rgb).map(|(x, y)| x.abs_diff(*y)).max();
    // Half precision on a GPU trusted with it, which a Mac is.
    assert!(worst <= Some(2), "{worst:?}");
}

#[test]
fn tiles_make_the_frame_the_model_makes_in_one_go() {
    let enhancer = Enhancer::from(&untrained(), Compute::Cpu).unwrap();
    let (w, h) = (45, 30);
    let rgb = frame(w, h);
    let source = image(w, h, &rgb);
    let whole = enhancer.enhance_in(&source, 64);
    let tiled = enhancer.enhance_in(&source, 8);
    let worst = whole
        .rgb
        .iter()
        .zip(&tiled.rgb)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    // Sums run in another order in another tile, so a byte may round apart.
    assert!(worst <= 1, "tiles differ by {worst}");
}

impl Enhancer {
    /// `image` read in tiles `tile` pixels wide.
    fn enhance_in(&self, image: &Image<'_>, tile: u32) -> Enhanced {
        let (width, height) = check(image).unwrap();
        let out_w = width * SCALE;
        let mut rgb = vec![0_u8; (out_w * height * SCALE * 3) as usize];
        for top in (0..height).step_by(tile as usize) {
            for left in (0..width).step_by(tile as usize) {
                let own = Rect {
                    left,
                    top,
                    width: tile.min(width - left),
                    height: tile.min(height - top),
                };
                self.tile(image, own, &mut rgb, out_w).unwrap();
            }
        }
        Enhanced {
            width: out_w,
            height: height * SCALE,
            rgb,
        }
    }
}

#[test]
fn a_tile_reads_its_neighbours_reach_and_stops_at_the_edge() {
    let own = Rect {
        left: 512,
        top: 0,
        width: 512,
        height: 512,
    };
    assert_eq!(
        own.grown(REACH, 1280, 720),
        Rect {
            left: 512 - REACH,
            top: 0,
            width: 512 + 2 * REACH,
            height: 512 + REACH,
        }
    );
    let corner = Rect {
        left: 1024,
        top: 512,
        width: 256,
        height: 208,
    };
    assert_eq!(
        corner.grown(REACH, 1280, 720),
        Rect {
            left: 1024 - REACH,
            top: 512 - REACH,
            width: 256 + REACH,
            height: 208 + REACH,
        }
    );
    // Every convolution reads one pixel around, so the reach is one per
    // convolution: the first, the body, and the last.
    let Net::Cpu(net) = Enhancer::from(&untrained(), Compute::Cpu).unwrap().net else {
        panic!("not on the CPU");
    };
    assert_eq!(REACH as usize, net.convs.len());
}

#[test]
fn a_frame_the_model_cannot_take_is_refused_before_any_work() {
    let enhancer = Enhancer::from(&untrained(), Compute::Cpu).unwrap();
    let rgb = frame(4, 4);
    let big = ENHANCE_MAX_SIDE + 1;
    for (width, height, bytes) in [
        (0, 4, &rgb[..0]),
        (4, 0, &rgb[..0]),
        (4, 4, &rgb[..47]),
        (big, 1, &rgb[..]),
        (1, big, &rgb[..]),
        (u32::MAX, u32::MAX, &rgb[..]),
    ] {
        assert!(
            matches!(
                enhancer.enhance(&image(width, height, bytes)),
                Err(VisionError::Image { .. })
            ),
            "{width}x{height} with {} bytes",
            bytes.len()
        );
    }
    assert!(enhancer.enhance(&image(4, 4, &rgb)).is_ok());
}

#[test]
fn missing_damaged_or_foreign_weights_are_an_error_and_not_a_panic() {
    let dir = scratch("bad");
    let Err(VisionError::Weights { path, message }) = Enhancer::load(&dir, Compute::Cpu) else {
        panic!("loaded without weights");
    };
    assert_eq!(path, dir.join(ENHANCE_WEIGHTS));
    assert_eq!(message, "missing");
    std::fs::write(dir.join(ENHANCE_WEIGHTS), b"not a checkpoint").unwrap();
    assert!(matches!(
        Enhancer::load(&dir, Compute::Cpu),
        Err(VisionError::Weights { .. })
    ));
    // A weight of the wrong shape.
    let mut weights = untrained();
    weights.get_mut("body.4.weight").unwrap().0 = vec![64, 64, 1, 9];
    assert!(Enhancer::from(&weights, Compute::Cpu).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bytes_round_and_stay_in_range() {
    assert_eq!(to_byte(0.0), 0);
    assert_eq!(to_byte(1.0), 255);
    assert_eq!(to_byte(0.5), 128);
    assert_eq!(to_byte(-3.0), 0);
    assert_eq!(to_byte(7.0), 255);
    assert_eq!(to_byte(f32::NAN), 0);
    assert_eq!(to_byte(f32::INFINITY), 255);
}

/// How long one 720p frame takes, written to stderr: run with
/// `cargo test -p cutlass-vision --release enhance_720p -- --ignored --nocapture`.
fn time_720p(compute: Compute) {
    let start = Instant::now();
    let enhancer = Enhancer::from(&untrained(), compute).unwrap();
    let (w, h) = (1280, 720);
    let rgb = frame(w, h);
    let source = image(w, h, &rgb);
    enhancer.enhance(&source).unwrap();
    let first = start.elapsed();
    let runs = 5;
    let start = Instant::now();
    for _ in 0..runs {
        enhancer.enhance(&source).unwrap();
    }
    let each = start.elapsed() / runs;
    let _ = std::io::stderr().write_all(
        format!("enhance 720p on {compute:?}: load and first {first:?}, then {each:?} a frame\n")
            .as_bytes(),
    );
}

#[test]
#[ignore = "needs a GPU; a timing run, not a check"]
fn enhance_720p_on_the_gpu() {
    time_720p(Compute::Gpu);
}

#[test]
#[ignore = "a timing run, not a check, and slow on the CPU"]
fn enhance_720p_on_the_cpu() {
    time_720p(Compute::Cpu);
}

/// Set in a tagged run, the tests that need the real weights fail when
/// they are missing instead of skipping.
const REQUIRE: &str = "CUTLASS_REQUIRE_ENHANCE_MODEL";

fn local_models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/enhance")
}

/// The pattern and what PyTorch made of it, written by
/// `tools/vision-models/scripts/fetch_enhance.sh`.
fn reference() -> Option<(Vec<u8>, Vec<u8>)> {
    let dir = local_models();
    let file = dir.join("reference_pattern.safetensors");
    if !dir.join(ENHANCE_WEIGHTS).is_file() || !file.is_file() {
        assert!(
            std::env::var_os(REQUIRE).is_none(),
            "{REQUIRE} is set and the enhance weights or {} are missing",
            file.display()
        );
        return None;
    }
    let bytes = std::fs::read(&file).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let rgb = tensors.tensor("rgb").unwrap();
    assert_eq!(rgb.shape(), [32, 48, 3]);
    let enhanced = tensors.tensor("enhanced").unwrap();
    assert_eq!(enhanced.shape(), [128, 192, 3]);
    Some((rgb.data().to_vec(), enhanced.data().to_vec()))
}

fn worst_against_pytorch(compute: Compute) -> Option<u8> {
    let (rgb, want) = reference()?;
    assert_eq!(rgb, frame(48, 32), "the script drew another pattern");
    let enhancer = Enhancer::load(&local_models(), compute).unwrap();
    let got = enhancer.enhance(&image(48, 32, &rgb)).unwrap();
    assert_eq!((got.width, got.height), (192, 128));
    got.rgb.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max()
}

#[test]
fn the_real_weights_make_what_pytorch_makes() {
    if let Some(worst) = worst_against_pytorch(Compute::Cpu) {
        assert!(worst <= 1, "{worst} levels from PyTorch");
    }
}

#[test]
fn the_real_weights_in_half_precision_stay_close_to_pytorch() {
    if !gpu_or_skip() {
        return;
    }
    if let Some(worst) = worst_against_pytorch(Compute::Gpu) {
        assert!(worst <= 2, "{worst} levels from PyTorch");
    }
}

impl Enhancer {
    /// The model with made-up weights: the same work as the real one, for
    /// timing and for tests that only check shapes and tiles.
    pub(crate) fn untrained(compute: Compute) -> Result<Self, VisionError> {
        Self::from(&untrained(), compute)
    }
}
