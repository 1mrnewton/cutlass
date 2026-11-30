use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

use super::*;
use crate::MATTE_MAX_SIDE;
use crate::matte_frame::real;

const REQUIRE: &str = "CUTLASS_REQUIRE_MATTING_MODEL";

fn local_models() -> PathBuf {
    real::models("matting")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cutlass-matting-{name}-{}", std::process::id()));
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

fn gpu_or_skip() -> bool {
    let has = Gpu::shared().is_ok();
    if !has {
        real::say("skipped: no GPU");
    }
    has
}

type Made = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Zeros of any shape, keeping every name and shape the model asks for.
struct Names {
    asked: RefCell<Vec<(String, Vec<usize>)>>,
    zeros: Vec<f32>,
}

impl Source for Names {
    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError> {
        self.asked
            .borrow_mut()
            .push((name.to_owned(), shape.to_vec()));
        self.zeros
            .get(..shape.iter().product::<usize>())
            .ok_or(MlError::Shape)
    }
}

fn uniform(seed: &mut u64, count: usize, low: f32, high: f32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            low + (high - low) * ((*seed >> 40) as f32 / (1u64 << 24) as f32)
        })
        .collect()
}

/// Every weight the model reads, made up as PyTorch starts them: each
/// convolution and linear layer uniform within one over the root of its
/// inputs, norms near one, batch norms that have seen some data.
fn made_up() -> &'static Made {
    static MADE: OnceLock<Made> = OnceLock::new();
    MADE.get_or_init(|| {
        let names = Names {
            asked: RefCell::new(Vec::new()),
            zeros: vec![0.0; 3_000_000],
        };
        Net::new(&mut Cpu, &names).unwrap();
        let mut seed = 11u64;
        let mut made = Made::new();
        for (name, shape) in names.asked.into_inner() {
            let count = shape.iter().product();
            let (low, high) = if name.ends_with("running_var") {
                (0.5, 1.5)
            } else if name.ends_with("relative_position_bias_table") {
                (-0.5, 0.5)
            } else if shape.len() == 1 && name.ends_with(".weight") {
                (0.8, 1.2)
            } else if shape.len() == 1 {
                (-0.1, 0.1)
            } else {
                let bound = 1.0 / (shape[1..].iter().product::<usize>() as f32).sqrt();
                (-bound, bound)
            };
            made.insert(name, (shape, uniform(&mut seed, count, low, high)));
        }
        made
    })
}

/// The model's kept share for a frame of `side`, run on `b`.
fn kept_on<B: Backend>(b: &mut B, side: usize) -> Vec<f32> {
    let net = Net::new(b, made_up()).unwrap();
    let rgb = frame(side as u32, side as u32);
    let values = matte_frame::pixels(
        &image(side as u32, side as u32, &rgb),
        (side as u32, side as u32),
        MEAN,
        SPREAD,
    )
    .unwrap();
    run_on(
        b,
        &net,
        &mut Masks::new(),
        &values,
        Shape::image(side, side, 3),
    )
    .unwrap()
}

#[test]
fn the_model_asks_for_every_published_weight_it_runs_on() {
    let made = made_up();
    // Swin-T's blocks, norms and merges, and the decoder; what only
    // training reads (the side outputs) is never asked for.
    assert!(made.contains_key("bb.layers.2.blocks.5.attn.relative_position_bias_table"));
    assert!(made.contains_key("decoder.decoder_block1.dec_att.aspp_deforms.2.bn.running_var"));
    assert!(made.contains_key("decoder.gdt_convs_attn_2.0.weight"));
    assert!(!made.keys().any(|name| name.contains("conv_ms_spvn")));
    assert!(!made.keys().any(|name| name.contains("gdt_convs_pred")));
    let count: usize = made.values().map(|(_, values)| values.len()).sum();
    assert!((44_000_000..45_000_000).contains(&count), "{count}");
}

#[test]
fn the_gpu_makes_what_the_cpu_makes() {
    if !gpu_or_skip() {
        return;
    }
    let gpu = Gpu::shared().unwrap();
    let cpu = kept_on(&mut Cpu, 128);
    for half in [false, true] {
        let got = kept_on(&mut Place::graph(&gpu, half), 128);
        assert_eq!(got.len(), cpu.len());
        let worst = got
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        // Half precision keeps its tiles in f16 and sums in f32.
        let bound = if half { 1e-3 } else { 1e-5 };
        real::say(&format!("made-up weights, half {half}: worst {worst}"));
        assert!(worst < bound, "half {half}: worst {worst}");
    }
}

#[test]
fn a_side_off_the_steps_is_refused() {
    for side in [0, 255, 300, 4096] {
        assert!(
            Matting::from(made_up(), Compute::Cpu, side).is_err(),
            "{side}"
        );
    }
}

#[test]
fn a_matte_comes_back_at_the_frame_size() {
    let mut model = Matting::from(made_up(), Compute::Cpu, 256).unwrap();
    assert_eq!(model.id(), "birefnet-lite-256");
    assert_eq!(model.side(), 256);
    let rgb = frame(90, 50);
    let matte = model.matte(&image(90, 50, &rgb)).unwrap();
    assert_eq!((matte.width, matte.height), (90, 50));
    assert_eq!(matte.alpha.len(), 90 * 50);
    // The masks made for the first frame serve the second.
    assert_eq!(model.matte(&image(90, 50, &rgb)).unwrap(), matte);
}

#[test]
fn an_empty_wrong_sized_or_huge_frame_is_refused() {
    let mut model = Matting::from(made_up(), Compute::Cpu, 256).unwrap();
    for (w, h, bytes) in [
        (0, 4, 0),
        (4, 4, 47),
        (MATTE_MAX_SIDE + 1, 1, 3 * (MATTE_MAX_SIDE as usize + 1)),
    ] {
        let rgb = vec![0_u8; bytes];
        assert!(
            matches!(
                model.matte(&image(w, h, &rgb)),
                Err(VisionError::Image { .. })
            ),
            "{w}x{h} with {bytes}"
        );
    }
}

#[test]
fn missing_damaged_or_wrong_weights_are_refused() {
    let dir = scratch("bad");
    let Err(VisionError::Weights { path, message }) = Matting::load(&dir, Compute::Cpu) else {
        panic!("loaded without weights");
    };
    assert_eq!(path, dir.join(MATTING_WEIGHTS));
    assert_eq!(message, "missing");
    std::fs::write(dir.join(MATTING_WEIGHTS), b"not weights").unwrap();
    assert!(matches!(
        Matting::load(&dir, Compute::Cpu),
        Err(VisionError::Weights { .. })
    ));
    // A weight of the wrong shape, and one that is not there.
    let mut weights = made_up().clone();
    weights.get_mut("decoder.ipt_blk3.conv1.weight").unwrap().0 = vec![64, 192, 1, 9];
    assert!(Matting::from(&weights, Compute::Cpu, 256).is_err());
    let mut weights = made_up().clone();
    weights.remove("bb.layers.1.blocks.1.norm2.bias");
    assert!(Matting::from(&weights, Compute::Cpu, 256).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_window_mask_keeps_shifted_neighbours_apart() {
    // A 14 by 14 grid is four windows; only the last row and column of
    // windows hold tokens that wrapped round in the shift.
    let mask = shift_mask(14, 14);
    assert_eq!(mask.len(), 4 * AREA * AREA);
    assert!(mask[..AREA * AREA].iter().all(|v| *v == 0.0));
    let last = &mask[3 * AREA * AREA..];
    // Token 0 (top left) and token 48 (bottom right) of the last window
    // come from different corners of the frame.
    assert_eq!(last[48], MASKED);
    assert_eq!(last[0], 0.0);
    let index = relative_index();
    assert_eq!(index.len(), AREA * AREA);
    assert_eq!(index[0], 84);
    assert_eq!(index[48], 0);
    assert_eq!(index[48 * AREA], 168);
}

#[test]
fn the_frame_is_cut_into_tiles_channel_then_row_then_column() {
    let b = &mut Cpu;
    let values: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let x = b.tensor(&values, Shape::image(4, 4, 1)).unwrap();
    let cut = tiles(b, &x, 2).unwrap();
    assert_eq!(b.shape(&cut), Shape::image(2, 2, 4));
    // Pixel by pixel, the four tiles' values side by side.
    assert_eq!(
        b.read(&cut).unwrap(),
        [
            0.0, 2.0, 8.0, 10.0, 1.0, 3.0, 9.0, 11.0, 4.0, 6.0, 12.0, 14.0, 5.0, 7.0, 13.0, 15.0
        ]
    );
    assert!(tiles(b, &x, 3).is_err());
}

/// A made-up convolution of `spec`.
fn raw(seed: &mut u64, spec: ConvSpec) -> Raw {
    Raw {
        spec,
        weight: uniform(seed, spec.weights(), -0.5, 0.5),
        bias: uniform(seed, spec.outputs, -0.5, 0.5),
    }
}

fn worst(b: &mut Cpu, x: &CpuTensor, y: &CpuTensor) -> f32 {
    assert_eq!(b.shape(x), b.shape(y));
    let (x, y) = (b.read(x).unwrap(), b.read(y).unwrap());
    x.iter()
        .zip(&y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

use cutlass_ml::graph::CpuTensor;

#[test]
fn a_convolution_of_parts_adds_up_to_the_convolution_of_them_joined() {
    let b = &mut Cpu;
    let mut seed = 3;
    let whole = raw(&mut seed, ConvSpec::square(7, 5, 3, 1, 1));
    let a = b
        .tensor(
            &uniform(&mut seed, 6 * 4 * 4, -1.0, 1.0),
            Shape::image(6, 4, 4),
        )
        .unwrap();
    let c = b
        .tensor(
            &uniform(&mut seed, 6 * 4 * 3, -1.0, 1.0),
            Shape::image(6, 4, 3),
        )
        .unwrap();
    let joined = b.concat(&[&a, &c]).unwrap();
    let conv = whole.build(b, Act::Relu, true).unwrap();
    let want = b.conv(&conv, &joined, None).unwrap();
    let parts = Parts::new(b, &whole, &[4, 3], Act::Relu).unwrap();
    let got = parts.forward(b, &[&a, &c], None).unwrap();
    assert!(worst(b, &want, &got) < 1e-5);
    assert!(whole.inputs(&[4, 4]).is_err());
}

#[test]
fn a_1x1_convolution_after_another_is_one_convolution() {
    let b = &mut Cpu;
    let mut seed = 5;
    let first = raw(&mut seed, ConvSpec::square(4, 6, 3, 1, 1));
    let then = raw(&mut seed, ConvSpec::square(6, 2, 1, 1, 0));
    let x = b
        .tensor(
            &uniform(&mut seed, 5 * 5 * 4, -1.0, 1.0),
            Shape::image(5, 5, 4),
        )
        .unwrap();
    let a = first.build(b, Act::None, true).unwrap();
    let c = then.build(b, Act::Sigmoid, true).unwrap();
    let y = b.conv(&a, &x, None).unwrap();
    let want = b.conv(&c, &y, None).unwrap();
    let both = then
        .after(&first)
        .unwrap()
        .build(b, Act::Sigmoid, true)
        .unwrap();
    let got = b.conv(&both, &x, None).unwrap();
    assert!(worst(b, &want, &got) < 1e-5);
    assert!(first.after(&then).is_err());
}

#[test]
fn the_last_convolution_by_taps_is_the_last_convolution() {
    // The frame's 3x3 to 64 channels, a 3x3 to one: made as a 3x3 to the
    // second's nine taps and a 3x3 adding them up, edges included.
    let b = &mut Cpu;
    let mut seed = 21;
    let first = raw(&mut seed, ConvSpec::square(3, 8, 3, 1, 1));
    let last = raw(&mut seed, ConvSpec::square(8, 1, 3, 1, 1));
    let x = b
        .tensor(
            &uniform(&mut seed, 6 * 7 * 3, -1.0, 1.0),
            Shape::image(6, 7, 3),
        )
        .unwrap();
    let residual = b
        .tensor(&uniform(&mut seed, 6 * 7, -1.0, 1.0), Shape::image(6, 7, 1))
        .unwrap();
    let a = first.build(b, Act::None, true).unwrap();
    let c = last.build(b, Act::Sigmoid, true).unwrap();
    let y = b.conv(&a, &x, None).unwrap();
    let want = b.conv(&c, &y, Some(&residual)).unwrap();
    let [taps, gather] = taps_apart(&last).unwrap();
    let taps = taps
        .after(&first)
        .unwrap()
        .build(b, Act::None, true)
        .unwrap();
    let gather = gather.build(b, Act::Sigmoid, true).unwrap();
    let y = b.conv(&taps, &x, None).unwrap();
    let got = b.conv(&gather, &y, Some(&residual)).unwrap();
    assert!(worst(b, &want, &got) < 1e-5);
    assert!(taps_apart(&first).is_err());
}

#[test]
fn the_mean_of_squares_means_is_the_mean() {
    let b = &mut Cpu;
    let mut seed = 17;
    for (h, w) in [(32, 48), (8, 8), (20, 16)] {
        let x = b
            .tensor(
                &uniform(&mut seed, h * w * 5, -1.0, 1.0),
                Shape::image(h, w, 5),
            )
            .unwrap();
        let want = b.mean_pool(&x, 1, 1).unwrap();
        let got = mean(b, &x).unwrap();
        assert!(worst(b, &want, &got) < 1e-6, "{h}x{w}");
    }
}

#[test]
fn a_folded_batch_norm_is_the_batch_norm() {
    let b = &mut Cpu;
    let mut seed = 9;
    let conv = raw(&mut seed, ConvSpec::square(3, 4, 3, 1, 1));
    let mut norms = Made::new();
    for (what, low, high) in [
        ("weight", 0.5, 1.5),
        ("bias", -0.5, 0.5),
        ("running_mean", -0.5, 0.5),
        ("running_var", 0.2, 2.0),
    ] {
        norms.insert(
            format!("bn.{what}"),
            (vec![4], uniform(&mut seed, 4, low, high)),
        );
    }
    let x = b
        .tensor(
            &uniform(&mut seed, 4 * 4 * 3, -1.0, 1.0),
            Shape::image(4, 4, 3),
        )
        .unwrap();
    let plain = conv.build(b, Act::None, true).unwrap();
    let y = b.conv(&plain, &x, None).unwrap();
    let y = b.read(&y).unwrap();
    let part = |what: &str| &norms[&format!("bn.{what}")].1;
    let want: Vec<f32> = y
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let c = i % 4;
            let normed = (v - part("running_mean")[c]) / (part("running_var")[c] + EPS).sqrt();
            (normed * part("weight")[c] + part("bias")[c]).max(0.0)
        })
        .collect();
    let folded = conv
        .norm(&norms, "bn")
        .unwrap()
        .build(b, Act::Relu, true)
        .unwrap();
    let got = b.conv(&folded, &x, None).unwrap();
    let got = b.read(&got).unwrap();
    let worst = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(worst < 1e-5, "{worst}");
}

#[test]
fn a_lateral_convolution_of_the_half_reading_before_its_resize_is_the_same() {
    // BiRefNet joins a level's full reading with its half reading resized
    // up, convolves them, and adds the step above resized up. The half
    // reading's part is convolved on the small map and resized with the
    // step above instead.
    let b = &mut Cpu;
    let mut made = Made::new();
    let mut seed = 13;
    made.insert(
        "decoder.lateral_block4.conv.weight".into(),
        (vec![8, 8, 1, 1], uniform(&mut seed, 64, -0.5, 0.5)),
    );
    made.insert(
        "decoder.lateral_block4.conv.bias".into(),
        (vec![8], uniform(&mut seed, 8, -0.5, 0.5)),
    );
    let lateral = Lateral::new(b, &made, 4, 8).unwrap();
    let mut map = |h, w, c| {
        b.tensor(
            &uniform(&mut seed, h * w * c, -1.0, 1.0),
            Shape::image(h, w, c),
        )
        .unwrap()
    };
    let (full, half, above) = (map(8, 8, 4), map(4, 4, 4), map(4, 4, 8));
    let got = lateral.forward(b, &full, &half, &above).unwrap();
    let raw = Raw::read(
        &made,
        "decoder.lateral_block4.conv",
        ConvSpec::square(8, 8, 1, 1, 0),
        true,
    )
    .unwrap();
    let conv = raw.build(b, Act::None, true).unwrap();
    let grown = b.resize(&half, 8, 8, CORNERS).unwrap();
    let level = b.concat(&[&full, &grown]).unwrap();
    let above = b.resize(&above, 8, 8, CORNERS).unwrap();
    let want = b.conv(&conv, &level, Some(&above)).unwrap();
    assert!(worst(b, &want, &got) < 1e-5);
}

/// The frame drawn at `side` and what PyTorch made of it, from
/// `tools/vision-models/scripts/fetch_matting.sh`.
fn reference(side: u32) -> Option<(Vec<u8>, Vec<f32>)> {
    let dir = local_models();
    let file = dir.join("reference_frame.safetensors");
    if !dir.join(MATTING_WEIGHTS).is_file() || !file.is_file() {
        assert!(
            std::env::var_os(REQUIRE).is_none(),
            "{REQUIRE} is set and the matting weights or {} are missing",
            file.display()
        );
        return None;
    }
    let bytes = std::fs::read(&file).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let side = side as usize;
    let rgb = tensors.tensor(&format!("rgb_{side}")).unwrap();
    assert_eq!(rgb.shape(), [side, side, 3]);
    let matte = tensors.tensor(&format!("matte_{side}")).unwrap();
    assert_eq!(matte.shape(), [side, side]);
    let matte = matte
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Some((rgb.data().to_vec(), matte))
}

/// The worst and the mean difference from PyTorch's share kept, and the
/// share of pixels on the other side of one half.
fn against_pytorch(compute: Compute, side: u32) -> Option<(f32, f32, f32)> {
    let (rgb, expected) = reference(side)?;
    let mut model = Matting::load_at(&local_models(), compute, side).unwrap();
    let got = model.kept(&image(side, side, &rgb)).unwrap();
    assert_eq!(got.len(), expected.len());
    let kept = expected.iter().filter(|v| **v > 0.5).count();
    assert!(
        kept > expected.len() / 10,
        "PyTorch kept too little: {kept}"
    );
    let errors: Vec<f32> = got
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let worst = errors.iter().copied().fold(0.0, f32::max);
    let mean = errors.iter().sum::<f32>() / errors.len() as f32;
    let flipped = got
        .iter()
        .zip(&expected)
        .filter(|(a, b)| (**a > 0.5) != (**b > 0.5))
        .count() as f32
        / got.len() as f32;
    real::say(&format!(
        "birefnet {side} on {compute:?}: worst {worst}, mean {mean}, flipped {flipped}"
    ));
    Some((worst, mean, flipped))
}

#[test]
fn the_cpu_matches_pytorch() {
    if let Some((worst, mean, _)) = against_pytorch(Compute::Cpu, 512) {
        assert!(worst < 1e-3 && mean < 1e-5, "worst {worst}, mean {mean}");
    }
}

#[test]
fn the_gpu_matches_pytorch() {
    if !gpu_or_skip() {
        return;
    }
    // The GPU's convolutions run in half precision: a few edge pixels move
    // by a few hundredths, and almost none change side.
    for side in [512, 1024] {
        if let Some((worst, mean, flipped)) = against_pytorch(Compute::Gpu, side) {
            assert!(
                worst < 0.2 && mean < 1e-4 && flipped < 1e-4,
                "{side}: worst {worst}, mean {mean}, flipped {flipped}"
            );
        }
    }
}

fn time_real_frames(compute: Compute, sides: &[u32]) {
    for side in sides {
        let started = Instant::now();
        let Ok(mut model) = Matting::load_at(&local_models(), compute, *side) else {
            return;
        };
        let loaded = started.elapsed();
        for frame in real::frames() {
            let image = image(frame.width, frame.height, &frame.rgb);
            let matte = model.matte(&image).unwrap();
            real::say(&format!(
                "birefnet at {side} on {compute:?}: load {loaded:?}, load and first frame {:?}",
                started.elapsed()
            ));
            let runs = 3;
            let started = Instant::now();
            for _ in 0..runs {
                model.matte(&image).unwrap();
            }
            let each = started.elapsed() / runs;
            real::say(&format!(
                "birefnet {} {}x{} read at {side} on {compute:?}: {each:?} a frame",
                frame.name, frame.width, frame.height
            ));
            real::save(&frame.name, model.id(), &matte);
        }
    }
}

#[test]
#[ignore = "timing on real frames; run with --release --ignored --nocapture"]
fn matting_real_frames_on_the_gpu() {
    time_real_frames(Compute::Gpu, &[1024, 768]);
}

#[test]
#[ignore = "timing on real frames; run with --release --ignored --nocapture"]
fn matting_real_frames_on_the_cpu() {
    time_real_frames(Compute::Cpu, &[1024, 768]);
}

/// A backend that waits for each operation and adds its time to its
/// kind's, to find where a run goes; or, with `double`, runs one kind of
/// operation twice without waiting, so a whole run's extra time is that
/// kind's share (`DOUBLED=1`), free of the waits' own cost.
struct Timed<'a, B: Backend> {
    b: &'a mut B,
    sync: B::Tensor,
    spent: std::collections::BTreeMap<String, (u32, std::time::Duration)>,
    /// Unsynced, running each operation whose kind starts with this twice.
    double: Option<&'static str>,
}

impl<B: Backend> Timed<'_, B> {
    fn time<T>(&mut self, kind: String, op: impl Fn(&mut B) -> T) -> T {
        if let Some(double) = self.double {
            if kind.starts_with(double) {
                let _ = op(self.b);
            }
            return op(self.b);
        }
        let started = Instant::now();
        let out = op(self.b);
        self.b.read(&self.sync).unwrap();
        let entry = self.spent.entry(kind).or_default();
        entry.0 += 1;
        entry.1 += started.elapsed();
        out
    }
}

impl<B: Backend> Backend for Timed<'_, B> {
    type Tensor = B::Tensor;
    type Conv = (B::Conv, ConvSpec);

    fn shape(&self, t: &Self::Tensor) -> Shape {
        self.b.shape(t)
    }
    fn tensor(&mut self, values: &[f32], shape: Shape) -> Result<Self::Tensor, MlError> {
        self.time("tensor".into(), |b| b.tensor(values, shape))
    }
    fn read(&mut self, t: &Self::Tensor) -> Result<Vec<f32>, MlError> {
        self.time("read".into(), |b| b.read(t))
    }
    fn reshape(&mut self, t: &Self::Tensor, shape: Shape) -> Result<Self::Tensor, MlError> {
        self.b.reshape(t, shape)
    }
    fn conv_weights(
        &mut self,
        spec: ConvSpec,
        weight: &[f32],
        bias: Option<&[f32]>,
        post: Post,
    ) -> Result<Self::Conv, MlError> {
        Ok((self.b.conv_weights(spec, weight, bias, post)?, spec))
    }
    fn conv(
        &mut self,
        conv: &Self::Conv,
        x: &Self::Tensor,
        residual: Option<&Self::Tensor>,
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(x);
        let c = conv.1;
        let kind = format!(
            "conv {}x{} {}->{} at {}x{}",
            c.kernel.0, c.kernel.1, c.inputs, c.outputs, s.h, s.w
        );
        self.time(kind, |b| b.conv(&conv.0, x, residual))
    }
    fn deform(
        &mut self,
        conv: &Self::Conv,
        x: &Self::Tensor,
        offsets: &Self::Tensor,
        mask: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(x);
        let kind = format!(
            "deform {}x{} at {}x{}",
            conv.1.kernel.0, conv.1.kernel.1, s.h, s.w
        );
        self.time(kind, |b| b.deform(&conv.0, x, offsets, mask))
    }
    fn binary(
        &mut self,
        op: Binary,
        a: &Self::Tensor,
        c: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(a);
        self.time(format!("binary {op:?} {s:?}"), |b| b.binary(op, a, c))
    }
    fn unary(&mut self, act: Act, x: &Self::Tensor) -> Result<Self::Tensor, MlError> {
        self.time("unary".into(), |b| b.unary(act, x))
    }
    fn matmul(
        &mut self,
        a: &Self::Tensor,
        c: &Self::Tensor,
        t: bool,
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(a);
        self.time(format!("matmul {t} {s:?}"), |b| b.matmul(a, c, t))
    }
    fn softmax(&mut self, x: &Self::Tensor) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(x);
        self.time(format!("softmax {s:?}"), |b| b.softmax(x))
    }
    fn attention(
        &mut self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        extra: &[&Self::Tensor],
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(q);
        self.time(format!("attention {s:?}"), |b| b.attention(q, k, v, extra))
    }
    fn layer_norm(
        &mut self,
        x: &Self::Tensor,
        w: &Self::Tensor,
        bias: &Self::Tensor,
        eps: f32,
    ) -> Result<Self::Tensor, MlError> {
        self.time("layer norm".into(), |b| b.layer_norm(x, w, bias, eps))
    }
    fn l2_normalize(&mut self, x: &Self::Tensor, eps: f32) -> Result<Self::Tensor, MlError> {
        self.time("l2".into(), |b| b.l2_normalize(x, eps))
    }
    fn group_norm(
        &mut self,
        x: &Self::Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Self::Tensor, MlError> {
        self.time("group norm".into(), |b| b.group_norm(x, groups, eps))
    }
    fn mean_pool(&mut self, x: &Self::Tensor, h: usize, w: usize) -> Result<Self::Tensor, MlError> {
        self.time("mean pool".into(), |b| b.mean_pool(x, h, w))
    }
    fn max_pool(
        &mut self,
        x: &Self::Tensor,
        k: (usize, usize),
        s: (usize, usize),
        p: [usize; 4],
    ) -> Result<Self::Tensor, MlError> {
        self.time("max pool".into(), |b| b.max_pool(x, k, s, p))
    }
    fn resize(
        &mut self,
        x: &Self::Tensor,
        h: usize,
        w: usize,
        mode: Resize,
    ) -> Result<Self::Tensor, MlError> {
        self.time("resize".into(), |b| b.resize(x, h, w, mode))
    }
    fn permute(
        &mut self,
        x: &Self::Tensor,
        dims: [usize; 6],
        order: [usize; 6],
        shape: Shape,
    ) -> Result<Self::Tensor, MlError> {
        self.time("permute".into(), |b| b.permute(x, dims, order, shape))
    }
    fn concat(&mut self, parts: &[&Self::Tensor]) -> Result<Self::Tensor, MlError> {
        self.time("concat".into(), |b| b.concat(parts))
    }
    fn channels(
        &mut self,
        x: &Self::Tensor,
        first: usize,
        count: usize,
    ) -> Result<Self::Tensor, MlError> {
        self.time("channels".into(), |b| b.channels(x, first, count))
    }
    fn pad(
        &mut self,
        x: &Self::Tensor,
        pads: [usize; 4],
        fill: Fill,
    ) -> Result<Self::Tensor, MlError> {
        self.time("pad".into(), |b| b.pad(x, pads, fill))
    }
    fn crop(
        &mut self,
        x: &Self::Tensor,
        top: usize,
        left: usize,
        h: usize,
        w: usize,
    ) -> Result<Self::Tensor, MlError> {
        self.time("crop".into(), |b| b.crop(x, top, left, h, w))
    }
    fn roll(
        &mut self,
        x: &Self::Tensor,
        down: isize,
        across: isize,
    ) -> Result<Self::Tensor, MlError> {
        self.time("roll".into(), |b| b.roll(x, down, across))
    }
    fn grid_sample(
        &mut self,
        x: &Self::Tensor,
        grid: &Self::Tensor,
        align: bool,
        outside: cutlass_ml::graph::Outside,
    ) -> Result<Self::Tensor, MlError> {
        self.time("grid".into(), |b| b.grid_sample(x, grid, align, outside))
    }
    fn rotary(
        &mut self,
        x: &Self::Tensor,
        cos: &Self::Tensor,
        sin: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError> {
        self.time("rotary".into(), |b| b.rotary(x, cos, sin))
    }
}

#[test]
#[ignore = "a profile of a run on the real weights; run with --release --ignored --nocapture"]
fn matting_profile_on_the_gpu() {
    let path = local_models().join(MATTING_WEIGHTS);
    if !path.is_file() || !gpu_or_skip() {
        return;
    }
    let weights = read_weights(&path, "").unwrap();
    let gpu = Gpu::shared().unwrap();
    let side: usize = std::env::var("MATTING_SIDE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let mut graph = Place::graph(&gpu, true);
    let sync = graph.tensor(&[0.0], Shape::image(1, 1, 1)).unwrap();
    let mut b = Timed {
        b: &mut graph,
        sync,
        spent: Default::default(),
        double: None,
    };
    let net = Net::new(&mut b, &weights).unwrap();
    let rgb = frame(side as u32, side as u32);
    let size = (side as u32, side as u32);
    let values = matte_frame::pixels(&image(size.0, size.1, &rgb), size, MEAN, SPREAD).unwrap();
    let mut masks = Masks::new();
    if std::env::var_os("DOUBLED").is_some() {
        let x = Shape::image(side, side, 3);
        let kinds = [
            "nothing",
            "permute",
            "layer norm",
            "pad",
            "roll",
            "crop",
            "resize",
            "softmax",
            "matmul",
            "binary",
            "mean pool",
            "concat",
            "conv 1x1",
            "conv 3x3",
            "conv 7x7",
            "deform",
        ];
        let mut plain = std::time::Duration::ZERO;
        for kind in kinds {
            b.double = Some(kind);
            let mut fastest = std::time::Duration::MAX;
            for _ in 0..4 {
                let started = Instant::now();
                run_on(&mut b, &net, &mut masks, &values, x).unwrap();
                fastest = fastest.min(started.elapsed());
            }
            if kind == "nothing" {
                plain = fastest;
            }
            real::say(&format!(
                "{kind}: {:?} more than {plain:?}",
                fastest.saturating_sub(plain)
            ));
        }
        return;
    }
    // Unsynced: how long recording takes against the whole run.
    {
        let mut plain = Place::graph(&gpu, true);
        let net = Net::new(&mut plain, &weights).unwrap();
        let mut masks = Masks::new();
        for _ in 0..3 {
            let started = Instant::now();
            let x = plain.tensor(&values, Shape::image(side, side, 3)).unwrap();
            let kept = net.forward(&mut plain, &x, &mut masks).unwrap();
            let recorded = started.elapsed();
            plain.flush();
            let submitted = started.elapsed();
            plain.read(&kept).unwrap();
            real::say(&format!(
                "recorded in {recorded:?}, submitted in {submitted:?}, ran in {:?}",
                started.elapsed()
            ));
        }
    }
    for run in 0..3 {
        b.spent.clear();
        let started = Instant::now();
        run_on(
            &mut b,
            &net,
            &mut masks,
            &values,
            Shape::image(side, side, 3),
        )
        .unwrap();
        let total = started.elapsed();
        if run < 2 {
            continue;
        }
        let mut rows: Vec<_> = b.spent.iter().collect();
        rows.sort_by_key(|a| std::cmp::Reverse(a.1.1));
        for (kind, (count, spent)) in rows {
            real::say(&format!("{spent:>12.3?} {count:>4} {kind}"));
        }
        real::say(&format!("total {total:?}"));
    }
}
