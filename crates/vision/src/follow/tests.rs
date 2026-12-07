use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::time::Instant;

use safetensors::SafeTensors;

use super::*;
use crate::matte_frame::real;
use crate::{Click, MATTE_MAX_SIDE};

const REQUIRE: &str = "CUTLASS_REQUIRE_FOLLOW_MODEL";

fn local_models() -> PathBuf {
    real::models("follow")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cutlass-follow-{name}-{}", std::process::id()));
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

fn click(x: f32, y: f32, keep: bool) -> Click {
    Click { x, y, keep }
}

fn clicked(clicks: Vec<Click>) -> Prompt {
    Prompt { clicks, mask: None }
}

/// The frames, prompts and answers of `tools/vision-models/scripts/fetch_follow.sh`.
struct Reference {
    bytes: Vec<u8>,
}

impl Reference {
    fn load() -> Option<Self> {
        let dir = local_models();
        let file = dir.join("reference_frames.safetensors");
        if !dir.join(FOLLOW_WEIGHTS).is_file() || !file.is_file() {
            assert!(
                std::env::var_os(REQUIRE).is_none(),
                "{REQUIRE} is set and the follow weights or {} are missing",
                file.display()
            );
            return None;
        }
        Some(Self {
            bytes: std::fs::read(&file).unwrap(),
        })
    }

    fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).unwrap()
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        self.tensors().tensor(name).unwrap().data().to_vec()
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        self.bytes(name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    fn clicks(&self, run: &str) -> Prompt {
        let clicks = self
            .floats(&format!("clicks_{run}"))
            .as_chunks::<3>()
            .0
            .iter()
            .map(|[x, y, keep]| click(*x, *y, *keep > 0.5))
            .collect();
        clicked(clicks)
    }
}

/// How far a run's logits are from transformers', frame by frame: the
/// worst and the mean difference, the share of pixels on the other side of
/// 0, and the difference in the object score.
fn against_transformers(
    compute: Compute,
    reference: &Reference,
    run: &str,
    prompt: &Prompt,
    frames: usize,
) -> Vec<(f32, f32, f32, f32)> {
    let mut model = FollowModel::load(&local_models(), compute).unwrap();
    let side = FOLLOW_SIDE;
    (0..frames)
        .map(|i| {
            let rgb = reference.bytes(&format!("rgb_{i}"));
            let step = model
                .advance(&image(side, side, &rgb), (i == 0).then_some(prompt))
                .unwrap();
            let got = step.logits;
            let want = reference.floats(&format!("{run}_logits_{i}"));
            assert_eq!(got.len(), want.len());
            let kept = want.iter().filter(|v| **v > 0.0).count();
            assert!(kept > want.len() / 100, "transformers kept {kept}");
            let errors: Vec<f32> = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).collect();
            let worst = errors.iter().copied().fold(0.0, f32::max);
            let mean = errors.iter().sum::<f32>() / errors.len() as f32;
            let flipped = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| (**a > 0.0) != (**b > 0.0))
                .count() as f32
                / got.len() as f32;
            let score = reference.floats(&format!("{run}_score_{i}"));
            let object = (step.object - score.first().copied().unwrap()).abs();
            real::say(&format!(
                "sam2 {run} frame {i} on {compute:?}: worst {worst}, mean {mean}, \
                 flipped {flipped}, object score off by {object}"
            ));
            (worst, mean, flipped, object)
        })
        .collect()
}

/// Checks the runs named in `runs` against transformers.
fn check_runs(compute: Compute, runs: &[&str]) {
    let Some(reference) = Reference::load() else {
        return;
    };
    let painted = Prompt {
        clicks: Vec::new(),
        mask: Matte::new(FOLLOW_SIDE, FOLLOW_SIDE, reference.bytes("mask")),
    };
    let wanted = runs;
    let runs = [
        ("a", reference.clicks("a"), 3),
        ("b", painted, 2),
        ("c", reference.clicks("c"), 1),
    ];
    for (run, prompt, frames) in runs.into_iter().filter(|(run, ..)| wanted.contains(run)) {
        for (i, (worst, mean, flipped, object)) in
            against_transformers(compute, &reference, run, &prompt, frames)
                .into_iter()
                .enumerate()
        {
            assert!(
                worst < 0.02 && mean < 1e-3 && flipped < 1e-4 && object < 1e-3,
                "{run} frame {i}: worst {worst}, mean {mean}, flipped {flipped}, object {object}"
            );
        }
    }
}

#[test]
fn the_cpu_follows_as_transformers_does() {
    check_runs(Compute::Cpu, &["a", "b", "c"]);
}

#[test]
#[ignore = "needs a GPU"]
fn the_gpu_follows_as_transformers_does() {
    // Trusted as the editor trusts a GPU that passed the check.
    crate::trust_gpu(crate::check_gpu().ok());
    check_runs(Compute::Gpu, &["a", "b", "c"]);
}

#[test]
fn the_image_features_match_transformers() {
    let Some(reference) = Reference::load() else {
        return;
    };
    let model = FollowModel::load(&local_models(), Compute::Cpu).unwrap();
    let Net::Cpu(sam) = &model.net else {
        panic!("not on the CPU");
    };
    let rgb = reference.bytes("rgb_0");
    let side = FOLLOW_SIDE;
    let pixels = pixels(&image(side, side, &rgb), side).unwrap();
    let features = sam.features(&mut Cpu, &pixels).unwrap();
    // The decoder's levels as they are read: the neck's after the
    // decoder's narrowing convolutions.
    for (name, level) in [
        ("s0", &features.s0),
        ("s1", &features.s1),
        ("top", &features.top),
    ] {
        let got = Cpu.read(level).unwrap();
        let want = reference.floats(&format!("{name}_0"));
        assert_eq!(got.len(), want.len());
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        real::say(&format!("sam2 features {name}: worst {worst}"));
        assert!(worst < 1e-2, "{name}: worst {worst}");
    }
}

#[test]
fn bfloat16_rounds_to_the_nearest_ties_to_even() {
    assert_eq!(bfloat16(1.0), 1.0);
    // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: ties go to the even 1.
    assert_eq!(bfloat16(1.0 + 1.0 / 256.0), 1.0);
    assert_eq!(bfloat16(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
    assert_eq!(bfloat16(-2.5), -2.5);
    assert!(bfloat16(f32::NAN).is_nan());
}

#[test]
fn resampling_shrinks_by_averaging_and_keeps_a_flat_plane() {
    let values: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let small = resample(&values, (4, 4), (1, 1));
    assert!((small[0] - 7.5).abs() < 1e-5);
    let flat = resample(&[3.0; 6 * 4], (6, 4), (13, 9));
    assert!(flat.iter().all(|v| (v - 3.0).abs() < 1e-5));
    let same = resample(&values, (4, 4), (4, 4));
    assert!(same.iter().zip(&values).all(|(a, b)| (a - b).abs() < 1e-5));
}

#[test]
fn bicubic_keeps_a_flat_plane_and_its_samples() {
    let flat = bicubic(&[2.0; 2 * 3 * 3], 2, 3, 8);
    assert_eq!(flat.len(), 8 * 8 * 2);
    assert!(flat.iter().all(|v| (v - 2.0).abs() < 1e-5));
    let values: Vec<f32> = (0..9).map(|v| v as f32).collect();
    let same = bicubic(&values, 1, 3, 3);
    assert!(same.iter().zip(&values).all(|(a, b)| (a - b).abs() < 1e-5));
}

#[test]
fn the_blocks_fall_into_their_stages() {
    assert_eq!(stage_ends(), [0, 2, 9, 11]);
    assert_eq!(stage_of(0), (0, true));
    assert_eq!(stage_of(1), (1, true));
    assert_eq!(stage_of(2), (1, false));
    assert_eq!(stage_of(3), (2, true));
    assert_eq!(stage_of(10), (3, true));
    assert_eq!(stage_of(11), (3, false));
}

#[test]
fn windows_come_apart_and_back_together() {
    let b = &mut Cpu;
    let values: Vec<f32> = (0..2 * 5 * 3).map(|v| v as f32).collect();
    let x = b.tensor(&values, Shape::image(5, 3, 2)).unwrap();
    let (cut, grid) = windows(b, &x, 2).unwrap();
    assert_eq!(grid, (3, 2));
    assert_eq!(b.shape(&cut), Shape::new(6, 2, 2, 2));
    // The first window is the top left two by two.
    assert_eq!(
        &b.read(&cut).unwrap()[..8],
        &[0.0, 1.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0]
    );
    let back = unwindows(b, &cut, grid, (5, 3)).unwrap();
    assert_eq!(b.read(&back).unwrap(), values);
}

#[test]
fn the_position_tables_have_their_shapes_and_first_values() {
    let sines = sine_grid(4, 2);
    assert_eq!(sines.len(), 2 * 2 * 8);
    // The first token: y and x both one step of two, scaled to 2 pi; each
    // frequency serves a sine and a cosine.
    let at = 1.0 / 2.0 * 2.0 * std::f32::consts::PI;
    assert!((sines[0] - at.sin()).abs() < 1e-5);
    assert!((sines[1] - at.cos()).abs() < 1e-5);
    assert!((sines[2] - (at / 100.0).sin()).abs() < 1e-5);
    assert!((sines[4] - at.sin()).abs() < 1e-5);
    let pointers = pointer_sines(&[0, 15]);
    assert_eq!(pointers.len(), 2 * HIDDEN);
    assert_eq!(pointers[0], 0.0);
    assert_eq!(pointers[HIDDEN / 2], 1.0);
    assert!((pointers[HIDDEN] - 1.0_f32.sin()).abs() < 1e-6);
    let (cos, sin) = rotary(64);
    let pairs = HIDDEN / 2;
    assert_eq!((cos.len(), sin.len()), (64 * 64 * pairs, 64 * 64 * pairs));
    // The second token is one column along: its first pairs turn by 1,
    // the pairs that turn with the row not at all.
    assert!((cos[pairs] - 1.0_f32.cos()).abs() < 1e-6);
    assert!((sin[pairs] - 1.0_f32.sin()).abs() < 1e-6);
    assert_eq!(sin[pairs + pairs / 2], 0.0);
}

#[test]
fn a_run_needs_a_prompt_first_and_again_after_a_reset() {
    let mut model = made_up(Compute::Cpu);
    assert_eq!(model.id(), FOLLOW_MODEL);
    let rgb = frame(48, 32);
    let frame = image(48, 32, &rgb);
    assert!(matches!(
        model.step(&frame, None),
        Err(VisionError::Clicks { .. })
    ));
    let prompt = clicked(vec![click(24.0, 20.0, true)]);
    let matte = model.step(&frame, Some(&prompt)).unwrap();
    assert_eq!((matte.width, matte.height), (48, 32));
    assert_eq!(matte.alpha.len(), 48 * 32);
    for _ in 0..2 {
        let matte = model.step(&frame, None).unwrap();
        assert_eq!((matte.width, matte.height), (48, 32));
    }
    model.reset();
    assert!(matches!(
        model.step(&frame, None),
        Err(VisionError::Clicks { .. })
    ));
}

#[test]
fn a_painted_mask_alone_or_under_clicks_starts_a_run() {
    let mut model = made_up(Compute::Cpu);
    let rgb = frame(40, 30);
    let frame = image(40, 30, &rgb);
    let alpha: Vec<u8> = (0..40 * 30)
        .map(|i| if i % 40 > 20 { 255 } else { 0 })
        .collect();
    let painted = Prompt {
        clicks: Vec::new(),
        mask: Matte::new(40, 30, alpha.clone()),
    };
    // A painted mask is taken as the frame's answer.
    let matte = model.step(&frame, Some(&painted)).unwrap();
    assert!(
        matte.alpha[0] < 5 && matte.alpha[39] > 250,
        "{:?}",
        &matte.alpha[..40]
    );
    let both = Prompt {
        clicks: vec![click(30.0, 15.0, true), click(5.0, 5.0, false)],
        mask: Matte::new(40, 30, alpha),
    };
    assert!(model.step(&frame, Some(&both)).is_ok());
    assert!(model.step(&frame, None).is_ok());
}

#[test]
fn a_bad_frame_or_prompt_is_refused() {
    let mut model = made_up(Compute::Cpu);
    let prompt = clicked(vec![click(1.0, 1.0, true)]);
    for (w, h, bytes) in [
        (0, 4, 0),
        (4, 4, 47),
        (MATTE_MAX_SIDE + 1, 1, 3 * (MATTE_MAX_SIDE as usize + 1)),
    ] {
        let rgb = vec![0_u8; bytes];
        assert!(
            matches!(
                model.step(&image(w, h, &rgb), Some(&prompt)),
                Err(VisionError::Image { .. })
            ),
            "{w}x{h} with {bytes}"
        );
    }
    let rgb = frame(16, 16);
    let frame = image(16, 16, &rgb);
    for bad in [
        Prompt::default(),
        clicked(vec![click(17.0, 1.0, true)]),
        Prompt {
            clicks: Vec::new(),
            mask: Matte::new(8, 8, vec![255; 64]),
        },
    ] {
        assert!(
            matches!(
                model.step(&frame, Some(&bad)),
                Err(VisionError::Clicks { .. })
            ),
            "{bad:?}"
        );
    }
    // Nothing refused was remembered.
    assert!(model.step(&frame, None).is_err());
}

#[test]
fn missing_or_damaged_weights_are_refused() {
    let dir = scratch("refused");
    let Err(VisionError::Weights { path, message }) = FollowModel::load(&dir, Compute::Cpu) else {
        panic!("loaded without weights");
    };
    assert_eq!(
        (path, message.as_str()),
        (dir.join(FOLLOW_WEIGHTS), "missing")
    );
    std::fs::write(dir.join(FOLLOW_WEIGHTS), b"not weights").unwrap();
    assert!(matches!(
        FollowModel::load(&dir, Compute::Cpu),
        Err(VisionError::Weights { .. })
    ));
    assert!(check_follow_weights(&dir.join(FOLLOW_WEIGHTS)).is_err());
    assert!(check_follow_weights(&dir.join("none.safetensors")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_frame_side_off_the_grid_is_refused() {
    for side in [0, 100] {
        assert!(matches!(
            FollowModel::from(&MadeUp::new(), Compute::Cpu, side),
            Err(VisionError::Model { .. })
        ));
    }
}

/// Made-up weights: every name reads a run of a long made-up list, from
/// a place its name picks, small values either way.
struct MadeUp {
    values: Vec<f32>,
}

impl MadeUp {
    fn new() -> Self {
        let mut seed = 5u64;
        let values = (0..1 << 22)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.16
            })
            .collect();
        Self { values }
    }
}

impl Source for MadeUp {
    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError> {
        let len: usize = shape.iter().product();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        name.hash(&mut hasher);
        let at = (hasher.finish() as usize) % (self.values.len() - len);
        Ok(&self.values[at..at + len])
    }
}

/// The model on made-up weights, reading frames at 256 a side.
fn made_up(compute: Compute) -> FollowModel {
    FollowModel::from(&MadeUp::new(), compute, 256).unwrap()
}

fn worst(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let off = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    let size = a.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
    (off, size)
}

/// The GPU's answers, memories and pointers are the CPU's, on made-up
/// weights: a clicked frame, frames followed until the memory holds
/// several, then a painted mask and clicks over one.
#[test]
fn the_gpu_follows_as_the_cpu_does_on_made_up_weights() {
    if Gpu::shared().is_err() {
        eprintln!("skipped: no GPU");
        return;
    }
    let mut cpu = made_up(Compute::Cpu);
    let mut gpu = made_up(Compute::Gpu);
    let (w, h) = (64, 48);
    let rgb = frame(w, h);
    let frame = image(w, h, &rgb);
    let alpha: Vec<u8> = (0..w * h)
        .map(|i| if i % w > 30 { 255 } else { 0 })
        .collect();
    let painted = Prompt {
        clicks: Vec::new(),
        mask: Matte::new(w, h, alpha.clone()),
    };
    let both = Prompt {
        clicks: vec![click(40.0, 30.0, true), click(5.0, 5.0, false)],
        mask: Matte::new(w, h, alpha),
    };
    let clicks = clicked(vec![click(40.0, 30.0, true)]);
    let prompts = [
        Some(&clicks),
        None,
        None,
        None,
        Some(&painted),
        None,
        Some(&both),
        None,
    ];
    for (i, prompt) in prompts.into_iter().enumerate() {
        let a = cpu.advance(&frame, prompt).unwrap();
        let b = gpu.advance(&frame, prompt).unwrap();
        let (off, size) = worst(&a.logits, &b.logits);
        assert!(
            off < 1e-3 * size.max(1.0),
            "frame {i}: logits off by {off} of {size}"
        );
        assert!(
            (a.object - b.object).abs() < 1e-3 * a.object.abs().max(1.0),
            "frame {i}: object {} and {}",
            a.object,
            b.object
        );
        let (a, b) = match prompt {
            Some(_) => (cpu.prompted.last(), gpu.prompted.last()),
            None => (cpu.followed.back(), gpu.followed.back()),
        };
        let (a, b) = (a.unwrap(), b.unwrap());
        let (off, size) = worst(&a.features, &b.features);
        assert!(size > 0.01, "frame {i}: memory at most {size}");
        // A bfloat16 step apart at most.
        assert!(
            off < 1e-2 * size.max(1.0),
            "frame {i}: memory off by {off} of {size}"
        );
        let (off, size) = worst(&a.pointer, &b.pointer);
        assert!(
            off < 1e-3 * size.max(1.0),
            "frame {i}: pointer off by {off} of {size}"
        );
    }
}

/// Where to click on each real frame: a share of its width and height.
fn real_click(name: &str) -> (f32, f32) {
    match name {
        "dock" => (0.515, 0.55),
        "party" => (0.3, 0.5),
        _ => (0.47, 0.7),
    }
}

/// Times a prompted frame, then frames followed until the memory is full,
/// each real frame standing in for a still clip.
fn time_real_frames(compute: Compute) {
    let loading = Instant::now();
    let Ok(mut model) = FollowModel::load(&local_models(), compute) else {
        return;
    };
    let mut cold = true;
    for frame in real::frames() {
        let image = image(frame.width, frame.height, &frame.rgb);
        let (fx, fy) = real_click(&frame.name);
        let prompt = clicked(vec![click(
            fx * frame.width as f32,
            fy * frame.height as f32,
            true,
        )]);
        if cold {
            cold = false;
            model.step(&image, Some(&prompt)).unwrap();
            real::say(&format!(
                "sam2 on {compute:?}: load and first frame {:?}",
                loading.elapsed()
            ));
        }
        // One run to warm up.
        model.reset();
        model.step(&image, Some(&prompt)).unwrap();
        model.step(&image, None).unwrap();
        model.reset();
        let started = Instant::now();
        let first = model.step(&image, Some(&prompt)).unwrap();
        let prompted = started.elapsed();
        let mut followed = Vec::new();
        let mut last = first.clone();
        for _ in 0..POINTERS {
            let started = Instant::now();
            last = model.step(&image, None).unwrap();
            followed.push(started.elapsed());
        }
        let full = followed[MEMORIES..].iter().sum::<std::time::Duration>()
            / (followed.len() - MEMORIES) as u32;
        real::say(&format!(
            "sam2 {} {}x{} on {compute:?}: prompted {prompted:?}, first followed {:?}, \
             followed with a full memory {full:?}; kept {:.3} then {:.3}",
            frame.name,
            frame.width,
            frame.height,
            followed[0],
            first.coverage(),
            last.coverage()
        ));
        real::save(&frame.name, &format!("{FOLLOW_MODEL}-prompted"), &first);
        real::save(&frame.name, &format!("{FOLLOW_MODEL}-followed"), &last);
    }
}

#[test]
#[ignore = "timing on real frames; run with --release --ignored --nocapture"]
fn follow_real_frames_on_the_gpu() {
    time_real_frames(Compute::Gpu);
}

#[test]
#[ignore = "timing on real frames; run with --release --ignored --nocapture"]
fn follow_real_frames_on_the_cpu() {
    time_real_frames(Compute::Cpu);
}

/// Follows a clip: the frames in `CUTLASS_MATTE_FRAMES` in name order, the
/// first clicked where `CUTLASS_FOLLOW_CLICK` says (`x,y` shares of the
/// frame, several split by `;`, the middle if unset), each matte saved
/// beside its frame.
#[test]
#[ignore = "a real clip; run with --release --ignored --nocapture"]
fn follow_a_real_clip_on_the_gpu() {
    let Ok(mut model) = FollowModel::load(&local_models(), Compute::Gpu) else {
        return;
    };
    let spots: Vec<(f32, f32)> = std::env::var("CUTLASS_FOLLOW_CLICK")
        .unwrap_or_else(|_| "0.5,0.5".into())
        .split(';')
        .filter_map(|spot| {
            let (x, y) = spot.split_once(',')?;
            Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
        })
        .collect();
    for (i, frame) in real::frames().iter().enumerate() {
        let image = image(frame.width, frame.height, &frame.rgb);
        let (w, h) = (frame.width as f32, frame.height as f32);
        let prompt = clicked(
            spots
                .iter()
                .map(|(fx, fy)| click(fx * w, fy * h, true))
                .collect(),
        );
        let started = Instant::now();
        let matte = model.step(&image, (i == 0).then_some(&prompt)).unwrap();
        real::say(&format!(
            "sam2 clip {} kept {:.3} in {:?}",
            frame.name,
            matte.coverage(),
            started.elapsed()
        ));
        real::save(&frame.name, FOLLOW_MODEL, &matte);
    }
}

/// One value of `t`, read: everything recorded before it is done.
fn sync(b: &mut GpuGraph, t: &<GpuGraph as Backend>::Tensor) {
    let len = b.shape(t).len().unwrap();
    let flat = b.reshape(t, Shape::new(1, 1, 1, len)).unwrap();
    let one = b.channels(&flat, 0, 1).unwrap();
    b.read(&one).unwrap();
}

/// How long each part of a frame takes on the GPU with the real weights:
/// the image encoder, the memory attention over a full memory, the
/// decoder and the memory encoder.
#[test]
#[ignore = "a profile on the real weights; run with --release --ignored --nocapture"]
fn follow_profile_on_the_gpu() {
    // `CUTLASS_FOLLOW_AT` (`side/recent`) profiles a quicker setting.
    let (side, recent) = std::env::var("CUTLASS_FOLLOW_AT")
        .ok()
        .and_then(|at| {
            let (side, recent) = at.split_once('/')?;
            Some((side.parse().ok()?, recent.parse().ok()?))
        })
        .unwrap_or((FOLLOW_SIDE, MEMORIES - 1));
    let Ok(mut model) = FollowModel::load_sized(&local_models(), Compute::Gpu, side, recent, false)
    else {
        return;
    };
    // A frame as a phone's video gives it: the step scales it in and the
    // answer back out.
    let rgb = frame(720, 1280);
    let shot = image(720, 1280, &rgb);
    let prompt = clicked(vec![click(360.0, 640.0, true)]);
    model.step(&shot, Some(&prompt)).unwrap();
    for _ in 0..POINTERS {
        model.step(&shot, None).unwrap();
    }
    let mut steps = Vec::new();
    let mut advances = Vec::new();
    for _ in 0..5 {
        let started = Instant::now();
        model.step(&shot, None).unwrap();
        steps.push(started.elapsed());
        let started = Instant::now();
        model.advance(&shot, None).unwrap();
        advances.push(started.elapsed());
    }
    real::say(&format!(
        "sam2 at {side}/{recent} on a 720x1280 frame: a step {:?} (its answer scaled to the \
         frame), the model alone {:?}",
        steps.iter().sum::<std::time::Duration>() / 5,
        advances.iter().sum::<std::time::Duration>() / 5
    ));
    let side = side as usize;
    let still_rgb = frame(side as u32, side as u32);
    let still = image(side as u32, side as u32, &still_rgb);
    let remembered = model.gather(model.next);
    let Net::Gpu { gpu, half, sam } = &mut model.net else {
        return;
    };
    let pixels = pixels(&still, side as u32).unwrap();
    let mut b = Place::graph(gpu, *half);
    let tokens = (side / TOKEN) * (side / TOKEN);
    let rows = MEMORIES * tokens + POINTERS * 4;
    let gathered = Gathered {
        keys: (0..rows * MEM)
            .map(|i| ((i % 97) as f32 - 48.0) / 50.0)
            .collect(),
        values: (0..rows * MEM)
            .map(|i| ((i % 89) as f32 - 44.0) / 50.0)
            .collect(),
        frames: MEMORIES,
        pointers: POINTERS * 4,
    };
    for round in 0..3 {
        // The encoder block by block.
        let x = b.tensor(&pixels, Shape::image(side, side, 4)).unwrap();
        let started = Instant::now();
        let encoder = &sam.encoder;
        let mut x = b.conv(&encoder.patch, &x, Some(&encoder.place)).unwrap();
        sync(&mut b, &x);
        let mut blocks = vec![format!("patch {:?}", started.elapsed())];
        for block in &encoder.blocks {
            let started = Instant::now();
            x = block.forward(&mut b, &x).unwrap();
            sync(&mut b, &x);
            blocks.push(format!("{:.1}", started.elapsed().as_secs_f64() * 1e3));
        }
        real::say(&format!("sam2 blocks, round {round}: {}", blocks.join(" ")));
        let started = Instant::now();
        let features = sam.features(&mut b, &pixels).unwrap();
        sync(&mut b, &features.top);
        let encoder = started.elapsed();
        let started = Instant::now();
        let memory = sam.recalled(&mut b, &gathered).unwrap();
        let image = sam
            .memory_attention
            .forward(&mut b, &features.top, &memory)
            .unwrap();
        sync(&mut b, &image);
        let attention = started.elapsed();
        let started = Instant::now();
        let memory = sam.recalled(&mut b, &remembered).unwrap();
        let image = sam
            .memory_attention
            .forward(&mut b, &features.top, &memory)
            .unwrap();
        sync(&mut b, &image);
        real::say(&format!(
            "sam2 memory attention over {} remembered rows: {:?}",
            remembered.keys.len() / MEM,
            started.elapsed()
        ));
        let started = Instant::now();
        let decoded = sam
            .decode(&mut b, &features, &image, &[], None, true)
            .unwrap();
        let decoder = started.elapsed();
        let started = Instant::now();
        let mask = b
            .tensor(&vec![0.0; side * side], Shape::image(side, side, 1))
            .unwrap();
        let (memory, _) = sam
            .remember(&mut b, &features.top, &mask, &decoded)
            .unwrap();
        let remember = started.elapsed();
        b.flush();
        real::say(&format!(
            "sam2 parts, round {round}: encoder {encoder:?}, memory attention {attention:?}, \
             decoder {decoder:?}, memory encoder {remember:?} ({} values)",
            memory.len()
        ));
    }
}

/// Follows the clip in `CUTLASS_MATTE_FRAMES` (its first frame clicked
/// where `CUTLASS_FOLLOW_CLICK` says, `x,y` shares, the middle if unset) at the trained side, then at each side and memory in
/// `CUTLASS_FOLLOW_TRIES` (`side/recent`, split by `,`), saying how each
/// agrees with the trained run frame by frame and how long a frame takes.
#[test]
#[ignore = "a real clip; run with --release --ignored --nocapture"]
fn quicker_follows_against_the_trained_one() {
    let frames = real::frames();
    if frames.is_empty() {
        return;
    }
    let weights = read_weights(&local_models().join(FOLLOW_WEIGHTS), "").unwrap();
    let spot: (f32, f32) = std::env::var("CUTLASS_FOLLOW_CLICK")
        .ok()
        .and_then(|spot| {
            let (x, y) = spot.split_once(',')?;
            Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
        })
        .unwrap_or((0.5, 0.5));
    let run = |side: usize, recent: usize, half: Half| {
        let mut model = FollowModel::from_half(&weights, Compute::Gpu, side, half).unwrap();
        model.set_recent(recent);
        let mut mattes = Vec::new();
        let mut times = Vec::new();
        for (i, frame) in frames.iter().enumerate() {
            let image = image(frame.width, frame.height, &frame.rgb);
            let (w, h) = (frame.width as f32, frame.height as f32);
            let prompt = clicked(vec![click(spot.0 * w, spot.1 * h, true)]);
            let started = Instant::now();
            let matte = model.step(&image, (i == 0).then_some(&prompt)).unwrap();
            times.push(started.elapsed().as_secs_f64() * 1e3);
            mattes.push(matte);
        }
        let steady = &times[MEMORIES.min(times.len() - 1)..];
        (mattes, steady.iter().sum::<f64>() / steady.len() as f64)
    };
    let (trained, ms) = run(FOLLOW_SIDE as usize, MEMORIES - 1, Half::NONE);
    real::say(&format!("follow 1024/6: {ms:.1} ms a frame"));
    let iou = |a: &Matte, b: &Matte| {
        let (mut both, mut either) = (0_u64, 0_u64);
        for (x, y) in a.alpha.iter().zip(&b.alpha) {
            let (x, y) = (*x >= 128, *y >= 128);
            both += u64::from(x && y);
            either += u64::from(x || y);
        }
        if either == 0 {
            1.0
        } else {
            both as f64 / either as f64
        }
    };
    let tries = std::env::var("CUTLASS_FOLLOW_TRIES").unwrap_or_else(|_| "512/6".into());
    for spec in tries.split(',') {
        // `side/recent`, or `side/recent/half` with half `m` (multiplies),
        // `s` (stores) or `a` (all) in 16-bit floats.
        let mut parts = spec.split('/');
        let (Some(side), Some(recent)) = (parts.next(), parts.next()) else {
            continue;
        };
        let half = match parts.next().map(str::trim) {
            Some("m") => Half::MULTIPLY,
            Some("s") => Half::STORE,
            Some("a") => Half::ALL,
            _ => Half::NONE,
        };
        let (side, recent) = (side.trim().parse().unwrap(), recent.trim().parse().unwrap());
        let (mattes, ms) = run(side, recent, half);
        let ious: Vec<f64> = trained
            .iter()
            .zip(&mattes)
            .map(|(a, b)| iou(a, b))
            .collect();
        let mean = ious.iter().sum::<f64>() / ious.len() as f64;
        let worst = ious.iter().copied().fold(1.0, f64::min);
        let last = ious.last().copied().unwrap_or(1.0);
        real::say(&format!(
            "follow {spec}: {ms:.1} ms a frame; against 1024/6 IoU mean {mean:.3}, \
             worst {worst:.3}, last {last:.3}"
        ));
        if let Some(matte) = mattes.last() {
            real::save("last", &format!("follow-{side}-{recent}"), matte);
        }
    }
    if let Some(matte) = trained.last() {
        real::save("last", "follow-1024-6", matte);
    }
}
