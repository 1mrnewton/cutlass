use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::*;

/// A pattern every pixel of which differs, moved `shift` pixels across.
fn frame(width: u32, height: u32, shift: u32) -> Vec<u8> {
    (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                let x = x + shift;
                let v = |c: u32| ((x * (3 + c) + y * (7 - c) + (x * y) % (11 + c)) % 256) as u8;
                [v(0), v(1), v(2)]
            })
        })
        .collect()
}

fn image(width: u32, height: u32, rgb: &[u8]) -> Image<'_> {
    Image { width, height, rgb }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cutlass-rife-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn worst(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap()
}

/// A frame and its features, warped together.
const BOTH: usize = 3 + FEATURES;

type Made = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Weights as PyTorch starts them: uniform within one over the root of
/// each convolution's inputs, and each learned residual weight 1.
fn untrained() -> Made {
    let mut seed = 3u64;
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
    let mut add = |name: String, shape: Vec<usize>, fan_in: usize, bias: usize| {
        let bound = 1.0 / (fan_in as f32).sqrt();
        let count = shape.iter().product();
        weights.insert(format!("{name}.weight"), (shape, uniform(count, bound)));
        weights.insert(format!("{name}.bias"), (vec![bias], uniform(bias, bound)));
    };
    add("encode.cnn0".into(), vec![16, 3, 3, 3], 27, 16);
    add("encode.cnn1".into(), vec![16, 16, 3, 3], 144, 16);
    add("encode.cnn2".into(), vec![16, 16, 3, 3], 144, 16);
    add(
        "encode.cnn3".into(),
        vec![16, FEATURES, 4, 4],
        FEATURES * 16,
        FEATURES,
    );
    for (i, (inputs, width)) in BLOCKS.into_iter().enumerate() {
        let half = width / 2;
        add(
            format!("block{i}.conv0.0.0"),
            vec![half, inputs, 3, 3],
            inputs * 9,
            half,
        );
        add(
            format!("block{i}.conv0.1.0"),
            vec![width, half, 3, 3],
            half * 9,
            width,
        );
        for j in 0..8 {
            add(
                format!("block{i}.convblock.{j}.conv"),
                vec![width, width, 3, 3],
                width * 9,
                width,
            );
        }
        add(
            format!("block{i}.lastconv.0"),
            vec![width, 4 * OUT, 4, 4],
            4 * OUT * 16,
            4 * OUT,
        );
    }
    for (i, (_, width)) in BLOCKS.into_iter().enumerate() {
        for j in 0..8 {
            weights.insert(
                format!("block{i}.convblock.{j}.beta"),
                (vec![1, width, 1, 1], vec![1.0; width]),
            );
        }
    }
    weights
}

impl Interpolator {
    /// The model with made-up weights: the same work as the real one, for
    /// timing and for tests that only check shapes.
    pub(crate) fn untrained(compute: Compute) -> Result<Self, VisionError> {
        Self::from(&untrained(), compute)
    }
}

fn gpu_or_skip() -> bool {
    let has = Gpu::shared().is_ok();
    if !has {
        eprintln!("skipped: no GPU");
    }
    has
}

/// A made-up warp: `input` (channels last) moved by `flow` in pixels.
fn warp<B: Backend>(
    b: &mut B,
    input: &[f32],
    c: usize,
    flow: &[f32],
    w: usize,
    h: usize,
) -> Vec<f32> {
    let grid = Grid::new(b, w, h).unwrap();
    let x = b.tensor(input, Shape::image(h, w, c)).unwrap();
    let flow = b.tensor(flow, Shape::image(h, w, 4)).unwrap();
    let (g0, _) = grid.at(b, &flow).unwrap();
    let out = b.grid_sample(&x, &g0, true, Outside::Border).unwrap();
    b.read(&out).unwrap()
}

#[test]
fn a_frame_between_two_comes_out_at_their_size() {
    let model = Interpolator::untrained(Compute::Cpu).unwrap();
    let (w, h) = (70, 45);
    let (a, b) = (frame(w, h, 0), frame(w, h, 2));
    let a = model.prepare(&image(w, h, &a)).unwrap();
    let b = model.prepare(&image(w, h, &b)).unwrap();
    assert_eq!(a.size(), (70, 45));
    assert_eq!(a.padded, (128, 64));
    for at in [0.0, 0.25, 1.0] {
        assert_eq!(
            model.between(&a, &b, at).unwrap().len(),
            (w * h * 3) as usize
        );
    }
}

#[test]
fn a_warp_reads_the_pixel_the_flow_points_to_and_holds_the_edge() {
    let (w, h) = (6, 4);
    let input: Vec<f32> = (0..w * h).map(|v| v as f32).collect();
    let same = warp(&mut Cpu, &input, 1, &vec![0.0; 4 * w * h], w, h);
    for (i, v) in same.iter().enumerate() {
        assert!((v - i as f32).abs() < 1e-4, "{i}: {v}");
    }
    // One pixel right and half a pixel down: each pixel reads its right
    // neighbour, half way to the row below, and the last column and row
    // hold the edge.
    let flow: Vec<f32> = (0..w * h).flat_map(|_| [1.0, 0.5, 0.0, 0.0]).collect();
    let moved = warp(&mut Cpu, &input, 1, &flow, w, h);
    for y in 0..h {
        for x in 0..w {
            let sx = (x + 1).min(w - 1) as f32;
            let sy = (y as f32 + 0.5).min((h - 1) as f32);
            let want = sy * w as f32 + sx;
            let got = moved[y * w + x];
            assert!((got - want).abs() < 1e-3, "({x}, {y}): {got}, not {want}");
        }
    }
}

#[test]
fn the_input_maps_take_each_channel_from_where_rife_has_it() {
    let first = first_inputs();
    assert_eq!(first.len(), 15);
    let later = later_inputs();
    assert_eq!(later.len(), 2 * BOTH + 1 + OUT + 4);
    // Every channel RIFE reads is read once.
    for (map, count) in [(&first, 15), (&later, 28)] {
        let mut read: Vec<usize> = map.iter().flatten().copied().collect();
        read.sort_unstable();
        assert_eq!(read, (0..count).collect::<Vec<_>>());
    }
    // Frame 1's features come after frame 0 and its features.
    assert_eq!(first[BOTH..BOTH + 3], [Some(3), Some(4), Some(5)]);
}

#[test]
fn a_moment_outside_the_pair_or_frames_of_two_sizes_are_refused() {
    let model = Interpolator::untrained(Compute::Cpu).unwrap();
    let small = frame(8, 8, 0);
    let wide = frame(16, 8, 0);
    let a = model.prepare(&image(8, 8, &small)).unwrap();
    let b = model.prepare(&image(16, 8, &wide)).unwrap();
    assert!(model.between(&a, &b, 0.5).is_err());
    for at in [-0.1, 1.1, f32::NAN] {
        assert!(model.between(&a, &a, at).is_err(), "{at}");
    }
}

#[test]
fn a_frame_the_model_cannot_take_is_refused_before_any_work() {
    let model = Interpolator::untrained(Compute::Cpu).unwrap();
    let rgb = frame(4, 4, 0);
    let big = INTERPOLATE_MAX_SIDE + 1;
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
                model.prepare(&image(width, height, bytes)),
                Err(VisionError::Image { .. })
            ),
            "{width}x{height} with {} bytes",
            bytes.len()
        );
    }
    assert!(model.prepare(&image(4, 4, &rgb)).is_ok());
}

#[test]
fn a_warp_on_the_gpu_reads_what_it_reads_on_the_cpu() {
    if !gpu_or_skip() {
        return;
    }
    let (w, h) = (96, 64);
    let input: Vec<f32> = (0..BOTH * w * h)
        .map(|i| ((i * 37 % 101) as f32) / 101.0)
        .collect();
    let flow: Vec<f32> = (0..4 * w * h)
        .map(|i| ((i * 13 % 29) as f32) - 14.0)
        .collect();
    let a = warp(&mut Cpu, &input, BOTH, &flow, w, h);
    let b = warp(
        &mut GpuGraph::new(Gpu::shared().unwrap()),
        &input,
        BOTH,
        &flow,
        w,
        h,
    );
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-4, "{worst}");
}

#[test]
fn the_gpu_makes_the_frames_the_cpu_makes() {
    if !gpu_or_skip() {
        return;
    }
    let cpu = Interpolator::untrained(Compute::Cpu).unwrap();
    let gpu = Interpolator::untrained(Compute::Gpu).unwrap();
    let (w, h) = (100, 70);
    let (a, b) = (frame(w, h, 0), frame(w, h, 3));
    let run = |model: &Interpolator| {
        let a = model.prepare(&image(w, h, &a)).unwrap();
        let b = model.prepare(&image(w, h, &b)).unwrap();
        model.between(&a, &b, 0.3).unwrap()
    };
    let (want, got) = (run(&cpu), run(&gpu));
    assert!(worst(&want, &got) <= 1, "{}", worst(&want, &got));
    // Frames prepared on one processor are refused by the other.
    let prepared = cpu.prepare(&image(w, h, &a)).unwrap();
    assert!(gpu.between(&prepared, &prepared, 0.5).is_err());
}

#[test]
fn missing_or_damaged_weights_are_an_error_and_not_a_panic() {
    let dir = scratch("bad");
    let Err(VisionError::Weights { path, message }) = Interpolator::load(&dir, Compute::Cpu) else {
        panic!("loaded without weights");
    };
    assert_eq!(path, dir.join(INTERPOLATE_WEIGHTS));
    assert_eq!(message, "missing");
    std::fs::write(dir.join(INTERPOLATE_WEIGHTS), b"not a pickle").unwrap();
    assert!(matches!(
        Interpolator::load(&dir, Compute::Cpu),
        Err(VisionError::Weights { .. })
    ));
    let mut short = untrained();
    short.remove("block4.lastconv.0.bias");
    assert!(Interpolator::from(&short, Compute::Cpu).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// How long one 720p in-between frame takes, and preparing a frame, written
/// to stderr: run with
/// `cargo test -p cutlass-vision --release interpolate_720p -- --ignored --nocapture`.
fn time_720p(compute: Compute) {
    let model = Interpolator::untrained(compute).unwrap();
    let (w, h) = (1280, 720);
    let (a, b) = (frame(w, h, 0), frame(w, h, 4));
    let start = Instant::now();
    let pa = model.prepare(&image(w, h, &a)).unwrap();
    let pb = model.prepare(&image(w, h, &b)).unwrap();
    model.between(&pa, &pb, 0.5).unwrap();
    let first = start.elapsed();
    let runs = 4;
    let start = Instant::now();
    for _ in 0..runs {
        model.prepare(&image(w, h, &b)).unwrap();
    }
    let prepare = start.elapsed() / runs;
    let start = Instant::now();
    for k in 0..runs {
        model.between(&pa, &pb, (k + 1) as f32 / 5.0).unwrap();
    }
    let each = start.elapsed() / runs;
    let _ = std::io::stderr().write_all(
        format!(
            "interpolate 720p on {compute:?}: first {first:?}, then {prepare:?} to prepare a frame and {each:?} a frame between\n"
        )
        .as_bytes(),
    );
}

#[test]
#[ignore = "needs a GPU; a timing run, not a check"]
fn interpolate_720p_on_the_gpu() {
    time_720p(Compute::Gpu);
}

#[test]
#[ignore = "a timing run, not a check, and slow on the CPU"]
fn interpolate_720p_on_the_cpu() {
    time_720p(Compute::Cpu);
}

/// Set in a tagged run, the tests that need the real weights fail when
/// they are missing instead of skipping.
const REQUIRE: &str = "CUTLASS_REQUIRE_INTERPOLATE_MODEL";

fn local_models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/interpolate")
}

/// Two frames, and what RIFE made between them under PyTorch at a quarter
/// and a half, written by `tools/vision-models/scripts/fetch_interpolate.sh`.
struct Reference {
    width: u32,
    height: u32,
    a: Vec<u8>,
    b: Vec<u8>,
    quarter: Vec<u8>,
    half: Vec<u8>,
}

fn reference() -> Option<Reference> {
    let dir = local_models();
    let file = dir.join("reference_pair.safetensors");
    if !dir.join(INTERPOLATE_WEIGHTS).is_file() || !file.is_file() {
        assert!(
            std::env::var_os(REQUIRE).is_none(),
            "{REQUIRE} is set and the interpolate weights or {} are missing",
            file.display()
        );
        return None;
    }
    let bytes = std::fs::read(&file).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let a = tensors.tensor("a").unwrap();
    let &[height, width, 3] = a.shape() else {
        panic!("a is {:?}", a.shape());
    };
    let take = |name: &str| {
        let tensor = tensors.tensor(name).unwrap();
        assert_eq!(tensor.shape(), a.shape(), "{name}");
        tensor.data().to_vec()
    };
    Some(Reference {
        width: width as u32,
        height: height as u32,
        a: take("a"),
        b: take("b"),
        quarter: take("quarter"),
        half: take("half"),
    })
}

fn worst_against_pytorch(compute: Compute) -> Option<u8> {
    let reference = reference()?;
    let (w, h) = (reference.width, reference.height);
    let model = Interpolator::load(&local_models(), compute).unwrap();
    let a = model.prepare(&image(w, h, &reference.a)).unwrap();
    let b = model.prepare(&image(w, h, &reference.b)).unwrap();
    let quarter = model.between(&a, &b, 0.25).unwrap();
    let half = model.between(&a, &b, 0.5).unwrap();
    // The model does move things: the middle frame is neither end.
    assert!(worst(&half, &reference.a) > 8 && worst(&half, &reference.b) > 8);
    Some(worst(&quarter, &reference.quarter).max(worst(&half, &reference.half)))
}

#[test]
fn the_real_weights_make_what_pytorch_makes() {
    if let Some(worst) = worst_against_pytorch(Compute::Cpu) {
        assert!(worst <= 1, "{worst} levels from PyTorch");
    }
}

#[test]
fn the_real_weights_on_the_gpu_make_what_pytorch_makes() {
    if !gpu_or_skip() {
        return;
    }
    if let Some(worst) = worst_against_pytorch(Compute::Gpu) {
        assert!(worst <= 1, "{worst} levels from PyTorch");
    }
}

#[test]
fn the_real_weights_leave_a_still_frame_still() {
    let Some(_) = reference() else {
        return;
    };
    let model = Interpolator::load(&local_models(), Compute::Cpu).unwrap();
    let rgb = frame(96, 64, 0);
    let a = model.prepare(&image(96, 64, &rgb)).unwrap();
    let still = model.between(&a, &a, 0.5).unwrap();
    // RIFE itself, as PyTorch runs it, finds a little motion in a pattern
    // that repeats every few pixels; on average it stays put.
    let moved: u64 = still
        .iter()
        .zip(&rgb)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    let mean = moved as f64 / rgb.len() as f64;
    assert!(mean < 0.25, "a still frame moved by {mean} on average");
}

/// A zip holding `files` stored (not deflated), as the reader needs it.
fn stored_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut zip = Vec::new();
    let mut central = Vec::new();
    for (name, data) in files {
        let at = u32::try_from(zip.len()).unwrap();
        let size = u32::try_from(data.len()).unwrap();
        let name_len = u16::try_from(name.len()).unwrap();
        zip.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        zip.extend_from_slice(&[0; 4]);
        zip.extend_from_slice(&size.to_le_bytes());
        zip.extend_from_slice(&size.to_le_bytes());
        zip.extend_from_slice(&name_len.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(name.as_bytes());
        zip.extend_from_slice(data);
        central.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02, 20, 0, 20, 0, 0, 0, 0, 0]);
        central.extend_from_slice(&[0; 8]);
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&[0; 12]);
        central.extend_from_slice(&at.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let start = u32::try_from(zip.len()).unwrap();
    let length = u32::try_from(central.len()).unwrap();
    let count = u16::try_from(files.len()).unwrap();
    zip.extend_from_slice(&central);
    zip.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
    zip.extend_from_slice(&count.to_le_bytes());
    zip.extend_from_slice(&count.to_le_bytes());
    zip.extend_from_slice(&length.to_le_bytes());
    zip.extend_from_slice(&start.to_le_bytes());
    zip.extend_from_slice(&0_u16.to_le_bytes());
    zip
}

#[test]
fn an_archive_without_usable_weights_is_refused_and_leaves_nothing() {
    let dir = scratch("archive-bad");
    let zip = dir.join(INTERPOLATE_ARCHIVE);
    std::fs::write(&zip, b"not a zip").unwrap();
    assert!(matches!(
        prepare_interpolate(&zip, &dir),
        Err(VisionError::Weights { .. })
    ));
    std::fs::write(&zip, stored_zip(&[(ARCHIVED, b"not a pickle")])).unwrap();
    assert!(prepare_interpolate(&zip, &dir).is_err());
    std::fs::write(&zip, stored_zip(&[("elsewhere/flownet.pkl", b"x")])).unwrap();
    assert!(prepare_interpolate(&zip, &dir).is_err());
    assert!(!dir.join(INTERPOLATE_WEIGHTS).exists());
    assert!(!dir.join(format!("{INTERPOLATE_WEIGHTS}.part")).exists());
    // A refused archive stays, so the download is not lost to a bug here.
    assert!(zip.is_file());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_published_archive_gives_the_published_weights() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/models/interpolate")
        .join(INTERPOLATE_WEIGHTS);
    let Ok(weights) = std::fs::read(&source) else {
        return;
    };
    let dir = scratch("archive");
    let zip = dir.join(INTERPOLATE_ARCHIVE);
    std::fs::write(
        &zip,
        stored_zip(&[("RIFEv4.26_0921/", b""), (ARCHIVED, &weights)]),
    )
    .unwrap();
    prepare_interpolate(&zip, &dir).unwrap();
    assert_eq!(
        std::fs::read(dir.join(INTERPOLATE_WEIGHTS)).unwrap(),
        weights
    );
    assert!(!zip.exists());
    assert!(Interpolator::load(&dir, Compute::Cpu).is_ok());
    std::fs::remove_dir_all(&dir).unwrap();
}
