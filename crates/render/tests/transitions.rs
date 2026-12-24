//! A transition between two clips draws the same frame on the GPU path as
//! on the CPU, with each side drawn there from its layers.

#![cfg(test)]

use cutlass_effects::{Mask, MaskShape, TransitionKind};
use cutlass_eval::{FrameLayers, GpuSource, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{
    Draft, MaterialColorConfig, MaterialDraft, MaterialTransition, RawMaterial, Segment, TimeRange,
};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 40;
/// Where the two clips meet.
const CUT: i64 = 1_000_000;

fn colour_clip(draft: &mut Draft, id: &str, colour: &str) {
    draft.materials.material_colors.push(MaterialColorConfig {
        id: id.into(),
        is_color_clip: true,
        solid_color: colour.to_owned(),
        ..MaterialColorConfig::default()
    });
}

/// An orange clip, shrunk and turned, then a blue one cut to a circle, on
/// a grey canvas, joined by `kind` over the cut.
fn scene(kind: TransitionKind) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#808080".to_owned());
    colour_clip(&mut draft, "orange", "0xFFE08A2C");
    colour_clip(&mut draft, "blue", "0xFF2A5FB0");
    draft.materials.common_mask.push(RawMaterial {
        id: "round".into(),
        kind: cutlass_effects::MASK.to_owned(),
        fields: Mask::new(MaskShape::Circle).to_fields(),
    });
    draft.materials.transitions.push(MaterialTransition {
        id: "join".into(),
        effect_id: kind.effect_id(),
        duration: Micros(400_000),
        is_overlap: true,
        ..MaterialTransition::default()
    });
    let mut first = Segment::new("first", "orange", TimeRange::new(0, CUT));
    first.clip.scale = cutlass_model::Point::new(0.8, 0.7);
    first.clip.rotation = 12.0;
    first.extra_material_refs.push("join".into());
    let mut second = Segment::new("second", "blue", TimeRange::new(CUT, CUT));
    second.extra_material_refs.push("round".into());
    draft.tracks[0].segments.extend([first, second]);
    draft
}

/// The frame on both paths and the layers the GPU drew.
fn both(renderer: &Renderer, draft: &Draft, time: i64) -> (Vec<u8>, Vec<u8>, FrameLayers) {
    let media = ReaderFactory::new();
    let snapshot = Snapshot::new(draft);
    let (mut device, mut clips) = (SoftwareDevice::new(), OpenClips::new());
    let time = Micros(time);
    let cpu = cutlass_eval::frame(&snapshot, time, &mut device, &media, &mut clips, 0)
        .expect("cpu frame");
    let layers = cutlass_eval::layers_in(&snapshot, time, &mut device, &media, &mut clips, 0, None)
        .expect("layers");
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("canvas");
    renderer.draw_frame(&canvas, &layers).expect("draw");
    (renderer.read(&canvas).expect("read"), cpu.rgba, layers)
}

fn mixes(layers: &FrameLayers) -> usize {
    layers
        .layers
        .iter()
        .filter(|layer| matches!(layer.source, GpuSource::Transition { .. }))
        .count()
}

/// Nearly every pixel within two of the CPU's.
fn agree(label: &str, gpu: &[u8], cpu: &[u8]) {
    assert_eq!(gpu.len(), cpu.len(), "{label}");
    let off = gpu
        .chunks(4)
        .zip(cpu.chunks(4))
        .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 2))
        .count();
    assert!(off * 100 <= gpu.len() / 4, "{label}: {off} pixels differ");
}

fn kinds() -> [TransitionKind; 5] {
    [
        TransitionKind::Dissolve,
        TransitionKind::WipeLeft,
        TransitionKind::DipToWhite,
        TransitionKind::SlideLeft,
        TransitionKind::Blur,
    ]
}

#[test]
fn a_transition_matches_on_the_gpu_on_either_side_of_the_cut() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    for kind in kinds() {
        let draft = scene(kind);
        let hard = {
            let mut draft = draft.clone();
            draft.materials.transitions.clear();
            draft
        };
        for time in [CUT - 60_000, CUT + 60_000] {
            let label = format!("{kind:?} at {time}");
            let (gpu, cpu, layers) = both(&renderer, &draft, time);
            assert_eq!(mixes(&layers), 1, "{label}: {:?}", layers.layers);
            assert_ne!(cpu, both(&renderer, &hard, time).1, "{label} shows");
            agree(&label, &gpu, &cpu);
        }
    }
}

#[test]
fn a_graded_clip_in_a_transition_matches_on_the_gpu_and_keeps_its_grade_to_itself() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    let brightness = cutlass_effects::AdjustKey::Brightness.keyframe();
    for kind in kinds() {
        for graded in [0, 1] {
            let mut draft = scene(kind);
            let segment = &mut draft.tracks[0].segments[graded];
            let start = segment.target.start;
            cutlass_model::put_key(segment, brightness, start, -1.0);
            for time in [CUT - 60_000, CUT + 60_000] {
                let label = format!("{kind:?}, clip {graded} graded, at {time}");
                let (gpu, cpu, layers) = both(&renderer, &draft, time);
                assert_eq!(mixes(&layers), 1, "{label}: {:?}", layers.layers);
                // The grade is a pass on its own side, never over the mix.
                assert!(
                    !layers
                        .layers
                        .iter()
                        .any(|layer| matches!(layer.source, GpuSource::Colour { .. })),
                    "{label}: {:?}",
                    layers.layers
                );
                agree(&label, &gpu, &cpu);
            }
        }
    }
    // A dissolve is the same picture just before and just after the cut,
    // where the clip that covers the time changes: nothing jumps there.
    for graded in [0, 1] {
        let mut draft = scene(TransitionKind::Dissolve);
        let segment = &mut draft.tracks[0].segments[graded];
        let start = segment.target.start;
        cutlass_model::put_key(segment, brightness, start, -1.0);
        let before = both(&renderer, &draft, CUT - 1).0;
        let after = both(&renderer, &draft, CUT).0;
        let step = before
            .iter()
            .zip(&after)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            step <= 3,
            "clip {graded} graded: a step of {step} at the cut"
        );
    }
}

#[test]
fn a_transition_between_compounds_matches_on_the_gpu() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    // Each clip in a compound of its own, the second cropped by a quad the
    // GPU does not place, so its side is the CPU's picture.
    for crop in [false, true] {
        let mut draft = scene(TransitionKind::Dissolve);
        for (place, id) in [(0, "one"), (1, "two")] {
            let mut child = Draft::empty(id);
            child.canvas_config = draft.canvas_config.clone();
            colour_clip(&mut child, "fill", ["0xFFE08A2C", "0xFF2A5FB0"][place]);
            let mut fill = Segment::new("fill", "fill", TimeRange::new(0, CUT));
            fill.clip.scale = cutlass_model::Point::new(0.6, 0.6);
            child.tracks[0].segments.push(fill);
            let mut material = MaterialDraft {
                id: id.into(),
                draft: Some(Box::new(child)),
                ..MaterialDraft::default()
            };
            if crop {
                material.crop = cutlass_model::Crop {
                    upper_left_x: 0.1,
                    upper_left_y: 0.0,
                    upper_right_x: 1.0,
                    upper_right_y: 0.2,
                    lower_left_x: 0.0,
                    lower_left_y: 1.0,
                    lower_right_x: 0.8,
                    lower_right_y: 0.9,
                };
            }
            draft.materials.drafts.push(material);
            let segment = &mut draft.tracks[0].segments[place];
            segment.material_id = id.into();
            segment.source_range = Some(TimeRange::new(0, CUT));
        }
        for time in [CUT - 60_000, CUT + 60_000] {
            let label = format!("compounds, crop {crop}, at {time}");
            let (gpu, cpu, layers) = both(&renderer, &draft, time);
            assert_eq!(mixes(&layers), 1, "{label}: {:?}", layers.layers);
            agree(&label, &gpu, &cpu);
        }
    }
}

#[test]
fn a_transition_at_another_size_is_laid_out_the_same() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    let draft = scene(TransitionKind::WipeLeft);
    let (full, _, layers) = both(&renderer, &draft, CUT);
    let canvas = renderer.canvas(WIDTH / 2, HEIGHT / 2).expect("canvas");
    renderer.draw_frame_scaled(&canvas, &layers).expect("draw");
    let half = renderer.read(&canvas).expect("read");
    let at = |rgba: &[u8], width: u32, x: u32, y: u32| {
        let at = ((y * width + x) * 4) as usize;
        [rgba[at], rgba[at + 1], rgba[at + 2]]
    };
    let canvas = renderer.canvas(WIDTH * 2, HEIGHT * 2).expect("canvas");
    renderer.draw_frame_scaled(&canvas, &layers).expect("draw");
    let double = renderer.read(&canvas).expect("read");
    // Inside each clip and on the canvas, away from every edge.
    for (x, y) in [(16, 20), (40, 20), (2, 2), (60, 36)] {
        let (a, b) = (at(&full, WIDTH, x, y), at(&half, WIDTH / 2, x / 2, y / 2));
        assert!(
            a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 3),
            "({x}, {y}): {a:?} whole, {b:?} at half"
        );
        let b = at(&double, WIDTH * 2, x * 2, y * 2);
        assert!(
            a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 3),
            "({x}, {y}): {a:?} whole, {b:?} at twice the size"
        );
    }
}
