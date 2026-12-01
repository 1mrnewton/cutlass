use std::path::PathBuf;

use super::*;
use crate::made_up::gpu_or_skip;

/// Set in a tagged run, the tests that need the real weights fail when
/// they are missing instead of skipping.
const REQUIRE: &str = "CUTLASS_REQUIRE_INPAINT_MODEL";

fn local_models() -> PathBuf {
    crate::matte_frame::real::models("inpaint")
}

/// MI-GAN's input and its answer under PyTorch, written by
/// `tools/vision-models/scripts/fetch_inpaint.sh`.
struct Reference {
    rgb: Vec<u8>,
    mask: Vec<u8>,
    input: Vec<f32>,
    output: Vec<f32>,
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn reference() -> Option<Reference> {
    let dir = local_models();
    let file = dir.join("reference.safetensors");
    if !dir.join(INPAINT_WEIGHTS).is_file() || !file.is_file() {
        assert!(
            std::env::var_os(REQUIRE).is_none(),
            "{REQUIRE} is set and the inpaint weights or {} are missing",
            file.display()
        );
        return None;
    }
    let bytes = std::fs::read(&file).unwrap();
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let take = |name: &str| tensors.tensor(name).unwrap().data().to_vec();
    Some(Reference {
        rgb: take("rgb"),
        mask: take("mask"),
        input: floats(&take("input")),
        output: floats(&take("output")),
    })
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn worst_against_pytorch(compute: Compute) -> Option<f32> {
    let reference = reference()?;
    let model = Inpainter::load(&local_models(), compute).unwrap();
    let output = model.run(&reference.input).unwrap();
    Some(worst(&output, &reference.output))
}

#[test]
fn the_real_weights_make_what_pytorch_makes() {
    if let Some(worst) = worst_against_pytorch(Compute::Cpu) {
        assert!(worst < 1e-4, "{worst} from PyTorch");
    }
}

#[test]
fn the_real_weights_on_the_gpu_make_what_pytorch_makes() {
    if !gpu_or_skip() {
        return;
    }
    if let Some(worst) = worst_against_pytorch(Compute::Gpu) {
        assert!(worst < 1e-4, "{worst} from PyTorch");
    }
}

#[test]
fn the_input_is_made_as_the_pipeline_makes_it() {
    let Some(reference) = reference() else {
        return;
    };
    // A 512 square with the hole well inside is its own crop, unscaled.
    let hole: Vec<u8> = reference.mask.iter().map(|m| 255 - m).collect();
    let n = INPAINT_SIDE;
    let crop = crop_around(&hole, n, n).unwrap();
    assert_eq!(
        crop,
        Crop {
            left: 0,
            top: 0,
            side_w: n,
            side_h: n
        }
    );
    let image = Image {
        width: n as u32,
        height: n as u32,
        rgb: &reference.rgb,
    };
    let input = model_input(&image, &hole, n, crop);
    assert!(worst(&input, &reference.input) < 1e-6);
}

#[test]
fn a_fill_changes_only_the_hole_and_its_edge() {
    let Some(reference) = reference() else {
        return;
    };
    let model = Inpainter::load(&local_models(), Compute::Cpu).unwrap();
    let (w, h) = (700_usize, 600_usize);
    let rgb: Vec<u8> = (0..w * h)
        .flat_map(|at| {
            let (x, y) = (at % w, at / w);
            [(x / 8 % 2 * 200) as u8, 90, (y / 8 % 2 * 200) as u8]
        })
        .collect();
    let mut hole = vec![0u8; w * h];
    for y in 300..360 {
        for x in 500..580 {
            hole[y * w + x] = 255;
        }
    }
    let mut marked = rgb.clone();
    for (at, value) in hole.iter().enumerate() {
        if *value > 0 {
            marked[at * 3..at * 3 + 3].copy_from_slice(&[255, 0, 255]);
        }
    }
    let image = Image {
        width: w as u32,
        height: h as u32,
        rgb: &marked,
    };
    let filled = model.fill(&image, &hole).unwrap();
    // Far from the hole nothing moves; inside it the magenta is gone.
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) * 3;
            let near = (497..583).contains(&x) && (297..363).contains(&y);
            if !near {
                assert_eq!(&filled[at..at + 3], &marked[at..at + 3], "{x},{y}");
            }
        }
    }
    let at = (330 * w + 540) * 3;
    assert_ne!(&filled[at..at + 3], &[255, 0, 255]);
    let _ = reference;
}

#[test]
fn no_hole_leaves_the_picture() {
    let Some(_) = reference() else {
        return;
    };
    let model = Inpainter::load(&local_models(), Compute::Cpu).unwrap();
    let rgb = vec![7u8; 30 * 20 * 3];
    let image = Image {
        width: 30,
        height: 20,
        rgb: &rgb,
    };
    assert_eq!(model.fill(&image, &[0; 600]).unwrap(), rgb);
}

#[test]
fn the_crop_stays_inside_the_picture() {
    let (w, h) = (1920, 1080);
    let mut hole = vec![0u8; w * h];
    hole[5 * w + 1910] = 255;
    let crop = crop_around(&hole, w, h).unwrap();
    assert_eq!(
        crop,
        Crop {
            left: w - 512,
            top: 0,
            side_w: 512,
            side_h: 512
        }
    );
    let mut wide = vec![0u8; w * h];
    for x in 100..1800 {
        wide[500 * w + x] = 200;
    }
    let crop = crop_around(&wide, w, h).unwrap();
    assert_eq!((crop.side_w, crop.side_h), (w, h));
    assert_eq!((crop.left, crop.top), (0, 0));
    assert!(crop_around(&vec![127u8; w * h], w, h).is_none());
}
