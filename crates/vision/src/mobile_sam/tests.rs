use std::hash::{Hash, Hasher};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use safetensors::SafeTensors;

use super::*;

#[test]
fn one_click_takes_the_best_candidate_and_several_take_the_first_mask() {
    assert_eq!(pick(&[0.99, 0.2, 0.9, 0.5], 1), 2);
    assert_eq!(pick(&[0.1, 0.8, 0.8, 0.5], 1), 1);
    assert_eq!(pick(&[0.1, 0.8, 0.9, 0.95], 2), 0);
}

#[test]
fn the_bias_table_numbers_offsets_as_tiny_vit_does() {
    let (table, count) = offsets(7);
    assert_eq!(count, 49);
    assert_eq!(table.len(), 49 * 49);
    // From (0, 0): offsets in the order first seen, row by row.
    assert_eq!(&table[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
    // From (0, 1) to (0, 0) is the same offset as from (0, 0) to (0, 1).
    assert_eq!(table[49], 1);
    let (_, count) = offsets(14);
    assert_eq!(count, 196);
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cutlass-vision-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn missing_weights_name_the_file() {
    let dir = scratch("missing");
    let Err(VisionError::Weights { path, message }) = MobileSam::load(&dir, Compute::Cpu) else {
        panic!("loaded without weights");
    };
    assert_eq!(path, dir.join(MOBILE_SAM_WEIGHTS));
    assert_eq!(message, "missing");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_bad_weights_file_is_an_error_and_not_a_panic() {
    let dir = scratch("bad");
    std::fs::write(dir.join(MOBILE_SAM_WEIGHTS), b"not a checkpoint").unwrap();
    assert!(matches!(
        MobileSam::load(&dir, Compute::Cpu),
        Err(VisionError::Weights { .. })
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Made-up weights: every name reads a run of a long made-up list, from
/// a place its name picks, small values either way, or for a batch
/// norm's variance from a half to one and a half.
struct MadeUp {
    signed: Vec<f32>,
    positive: Vec<f32>,
}

impl MadeUp {
    fn new() -> Self {
        let mut seed = 3u64;
        let mut uniform = |count: usize, low: f32, high: f32| -> Vec<f32> {
            (0..count)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    low + (high - low) * ((seed >> 40) as f32 / (1u64 << 24) as f32)
                })
                .collect()
        };
        Self {
            signed: uniform(1 << 21, -0.08, 0.08),
            positive: uniform(1 << 21, 0.5, 1.5),
        }
    }
}

impl Source for MadeUp {
    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError> {
        let len: usize = shape.iter().product();
        let pool = if name.ends_with("running_var") {
            &self.positive
        } else {
            &self.signed
        };
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        name.hash(&mut hasher);
        let at = (hasher.finish() as usize) % (pool.len() - len);
        Ok(&pool[at..at + len])
    }
}

fn gpu_or_skip() -> bool {
    let has = Gpu::shared().is_ok();
    if !has {
        eprintln!("skipped: no GPU");
    }
    has
}

/// A frame whose pixels all differ.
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

impl MobileSam {
    /// The last frame's embeddings, channels last.
    fn embeddings(&self) -> Vec<f32> {
        match &self.net {
            Net::Cpu(sam) => Cpu.read(&sam.frame.as_ref().unwrap().embeddings),
            Net::Gpu { gpu, sam } => {
                Place::graph(gpu, Half::NONE).read(&sam.frame.as_ref().unwrap().embeddings)
            }
        }
        .unwrap()
    }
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

#[test]
fn the_gpu_matches_the_cpu_on_made_up_weights() {
    if !gpu_or_skip() {
        return;
    }
    let weights = MadeUp::new();
    let mut cpu = MobileSam::from(&weights, Compute::Cpu).unwrap();
    let mut gpu = MobileSam::from(&weights, Compute::Gpu).unwrap();
    let (w, h) = (80, 60);
    let rgb = frame(w, h);
    let image = Image {
        width: w,
        height: h,
        rgb: &rgb,
    };
    cpu.encode(&image).unwrap();
    gpu.encode(&image).unwrap();
    let (off, size) = worst(&cpu.embeddings(), &gpu.embeddings());
    assert!(size > 0.1, "embeddings at most {size}");
    assert!(
        off < 1e-3 * size.max(1.0),
        "embeddings off by {off} of {size}"
    );
    for points in [
        vec![[300.0, 200.0, 1.0]],
        vec![[300.0, 200.0, 1.0], [700.0, 500.0, 0.0]],
    ] {
        let (a_scores, a_logits) = cpu.low_res(&points).unwrap();
        let (b_scores, b_logits) = gpu.low_res(&points).unwrap();
        let (off, size) = worst(&a_scores, &b_scores);
        assert!(off < 1e-3 * size.max(1.0), "scores off by {off} of {size}");
        let (off, size) = worst(&a_logits, &b_logits);
        assert!(size > 0.01, "logits at most {size}");
        assert!(off < 1e-3 * size.max(1.0), "logits off by {off} of {size}");
    }
}

#[test]
fn made_up_weights_select_at_the_frame_size() {
    let mut sam = MobileSam::from(&MadeUp::new(), Compute::Cpu).unwrap();
    assert_eq!(
        sam.select(&[Click {
            x: 1.0,
            y: 1.0,
            keep: true
        }])
        .err(),
        Some(VisionError::NoFrame)
    );
    let rgb = frame(30, 50);
    sam.encode(&Image {
        width: 30,
        height: 50,
        rgb: &rgb,
    })
    .unwrap();
    let mask = sam
        .select(&[Click {
            x: 10.0,
            y: 20.0,
            keep: true,
        }])
        .unwrap();
    assert_eq!((mask.width, mask.height), (30, 50));
    assert_eq!(mask.alpha.len(), 30 * 50);
}

/// Set in a tagged run, the tests that need the real weights fail when
/// they are missing instead of skipping.
const REQUIRE: &str = "CUTLASS_REQUIRE_VISION_MODEL";

fn local_models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/vision")
}

/// What onnxruntime produced for one frame and one click, from
/// `tools/ml-bench/scripts/reference.py`.
struct Reference {
    resized: Resized,
    click: [f32; 2],
    /// `256 x 64 x 64`, channels first.
    embeddings: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
}

fn reference(name: &str) -> Option<Reference> {
    let dir = local_models();
    let file = dir.join(format!("reference_{name}.safetensors"));
    if !dir.join(MOBILE_SAM_WEIGHTS).is_file() || !file.is_file() {
        assert!(
            std::env::var_os(REQUIRE).is_none(),
            "{REQUIRE} is set and {MOBILE_SAM_WEIGHTS} or {} are missing",
            file.display()
        );
        return None;
    }
    let bytes = std::fs::read(&file).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let values = |key: &str| -> (Vec<f32>, Vec<usize>) {
        let view = tensors.tensor(key).unwrap();
        let values = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        (values, view.shape().to_vec())
    };
    let (hwc, shape) = values("resized");
    let (coords, _) = values("point_coords");
    Some(Reference {
        resized: Resized {
            hwc,
            width: u32::try_from(shape[1]).unwrap(),
            height: u32::try_from(shape[0]).unwrap(),
            scale: 1.0,
        },
        click: [coords[0], coords[1]],
        embeddings: values("embeddings").0,
        scores: values("iou").0,
        logits: values("low_res_masks").0,
    })
}

fn iou(a: &[f32], b: &[f32]) -> f64 {
    let (mut both, mut either) = (0_u32, 0_u32);
    for (x, y) in a.iter().zip(b) {
        both += u32::from(*x > 0.0 && *y > 0.0);
        either += u32::from(*x > 0.0 || *y > 0.0);
    }
    if either == 0 {
        1.0
    } else {
        f64::from(both) / f64::from(either)
    }
}

/// The reference frame as bytes.
fn bytes(resized: &Resized) -> Vec<u8> {
    resized
        .hwc
        .iter()
        .map(|v| crate::enhance::to_byte(v / 255.0))
        .collect()
}

/// The masks match onnxruntime's, and a click through the public API
/// selects part of the frame at the frame's size.
fn matches_onnxruntime(compute: Compute) {
    for name in ["landscape", "portrait"] {
        let Some(reference) = reference(name) else {
            return;
        };
        let mut sam = MobileSam::load(&local_models(), compute).unwrap();
        let size = (reference.resized.width, reference.resized.height);
        sam.encode_resized(&reference.resized, size).unwrap();

        // Ours are channels last; the reference's channels first.
        let ours = sam.embeddings();
        let cells = GRID * GRID;
        let drift = reference
            .embeddings
            .iter()
            .enumerate()
            .map(|(i, b)| (ours[(i % cells) * DIM + i / cells] - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(drift < 1e-3, "{name}: embeddings drift {drift}");

        let [x, y] = reference.click;
        let (scores, logits) = sam.low_res(&[[x, y, 1.0]]).unwrap();
        let len = LOW_RES * LOW_RES;
        for (candidate, (score, expected)) in
            scores.iter().zip(&reference.scores).enumerate().skip(1)
        {
            let range = candidate * len..(candidate + 1) * len;
            let overlap = iou(&logits[range.clone()], &reference.logits[range]);
            assert!(
                overlap > 0.99,
                "{name}: mask {candidate} overlaps {overlap}"
            );
            let off = (score - expected).abs();
            assert!(off < 1e-3, "{name}: score {candidate} is off by {off}");
            eprintln!(
                "{name} on {compute:?}: embeddings drift {drift}, mask {candidate} overlaps \
                 {overlap}, score off by {off}"
            );
        }

        let rgb = bytes(&reference.resized);
        let image = Image {
            width: size.0,
            height: size.1,
            rgb: &rgb,
        };
        sam.encode(&image).unwrap();
        let mask = sam.select(&[Click { x, y, keep: true }]).unwrap();
        assert_eq!((mask.width, mask.height), size);
        let selected = mask.selected();
        assert!(
            selected > 0 && selected < mask.alpha.len(),
            "{name}: {selected}"
        );
        assert!(mask.score > 0.5, "{name}: score {}", mask.score);
    }
}

#[test]
fn the_cpu_matches_onnxruntime() {
    matches_onnxruntime(Compute::Cpu);
}

#[test]
fn the_gpu_matches_onnxruntime() {
    if !gpu_or_skip() {
        return;
    }
    matches_onnxruntime(Compute::Gpu);
}

/// Times loading and a first frame, then a frame and a click once warm,
/// on the landscape reference, written to stderr.
fn time_select(compute: Compute) {
    let Some(reference) = reference("landscape") else {
        return;
    };
    let size = (reference.resized.width, reference.resized.height);
    let rgb = bytes(&reference.resized);
    let image = Image {
        width: size.0,
        height: size.1,
        rgb: &rgb,
    };
    let [x, y] = reference.click;
    let clicks = [Click { x, y, keep: true }];
    let started = Instant::now();
    let mut sam = MobileSam::load(&local_models(), compute).unwrap();
    sam.encode(&image).unwrap();
    sam.select(&clicks).unwrap();
    let first = started.elapsed();
    // A select reads its answer back, so each run ends with the work done.
    let runs = 5;
    let started = Instant::now();
    for _ in 0..runs {
        sam.encode(&image).unwrap();
        sam.select(&clicks).unwrap();
    }
    let frame = started.elapsed() / runs;
    let started = Instant::now();
    for _ in 0..runs {
        sam.select(&clicks).unwrap();
    }
    let select = started.elapsed() / runs;
    let _ = std::io::stderr().write_all(
        format!(
            "mobile sam on {compute:?}: load and first {first:?}, then a frame and a click \
             {frame:?}, a click alone {select:?}\n"
        )
        .as_bytes(),
    );
}

#[test]
#[ignore = "needs a GPU; a timing run, not a check"]
fn select_timing_on_the_gpu() {
    time_select(Compute::Gpu);
}

#[test]
#[ignore = "a timing run, not a check"]
fn select_timing_on_the_cpu() {
    time_select(Compute::Cpu);
}

#[test]
fn a_box_alone_selects_and_a_flat_box_or_no_prompt_is_refused() {
    let mut sam = MobileSam::from(&MadeUp::new(), Compute::Cpu).unwrap();
    let rgb = frame(30, 50);
    sam.encode(&Image {
        width: 30,
        height: 50,
        rgb: &rgb,
    })
    .unwrap();
    let mask = sam.select_in(&[], Some([4.0, 6.0, 20.0, 40.0])).unwrap();
    assert_eq!((mask.width, mask.height), (30, 50));
    assert!(matches!(
        sam.select_in(&[], Some([4.0, 6.0, 4.0, 40.0])),
        Err(VisionError::Clicks { .. })
    ));
    assert!(matches!(
        sam.select_in(&[], None),
        Err(VisionError::Clicks { .. })
    ));
}

/// With the real weights, a box around a bright square on grey takes the
/// square and little else.
#[test]
fn a_box_around_a_square_takes_the_square() {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    let installed = home.join("Library/Application Support/Cutlass/Models/mobile-sam");
    let dir = [local_models(), installed]
        .into_iter()
        .find(|dir| dir.join(MOBILE_SAM_WEIGHTS).is_file());
    let Some(dir) = dir else {
        assert!(
            std::env::var_os(REQUIRE).is_none(),
            "MobileSAM weights missing"
        );
        eprintln!("skipped: no MobileSAM weights");
        return;
    };
    let mut sam = MobileSam::load(&dir, Compute::Cpu).unwrap();
    let (w, h) = (200_u32, 160_u32);
    let mut rgb = vec![90_u8; (w * h * 3) as usize];
    for y in 50..110 {
        for x in 60..140 {
            let at = ((y * w + x) * 3) as usize;
            rgb[at..at + 3].copy_from_slice(&[240, 60, 30]);
        }
    }
    sam.encode(&Image {
        width: w,
        height: h,
        rgb: &rgb,
    })
    .unwrap();
    let mask = sam
        .select_in(&[], Some([55.0, 45.0, 145.0, 115.0]))
        .unwrap();
    let (mut inside, mut outside) = (0_u32, 0_u32);
    for y in 0..h {
        for x in 0..w {
            if mask.alpha[(y * w + x) as usize] > 127 {
                if (60..140).contains(&x) && (50..110).contains(&y) {
                    inside += 1;
                } else {
                    outside += 1;
                }
            }
        }
    }
    assert!(inside > 80 * 60 * 9 / 10, "{inside} of the square");
    assert!(outside < 80 * 60 / 10, "{outside} outside it");
}
