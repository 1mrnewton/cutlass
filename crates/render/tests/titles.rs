//! Titles scaled far up draw the same frame on the GPU path as on the
//! CPU: only the part on the canvas is drawn, and each path places it.

#![cfg(test)]

use cutlass_eval::{Fonts, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{
    BloomParams, Draft, MaterialEffect, MaterialId, MaterialShape, MaterialText, Matte, MatteMode,
    Segment, ShapeKind, TimeRange, Track, TrackType,
};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;

const WIDTH: u32 = 192;
const HEIGHT: u32 = 128;
const FONT: &[u8] = include_bytes!("../../font/fixtures/sample.ttf");

struct OneFont;

impl Fonts for OneFont {
    fn face(&self, path: &str) -> Option<&[u8]> {
        (path == "sample.ttf").then_some(FONT)
    }
}

/// "AB" of 14 pixels, scaled 50 times, on a grey canvas.
fn zoomed() -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#808080".to_owned());
    let mut text = MaterialText::new("words");
    text.content = "AB".to_owned();
    text.font_size = 14.0;
    text.font_path = "sample.ttf".to_owned();
    text.text_color = "#FFFFFF".to_owned();
    draft.materials.texts.push(text);
    let mut row = Track::main("titles");
    row.kind = TrackType::Text;
    let mut segment = Segment::new("title", "words", TimeRange::new(0, 1_000_000));
    segment.uniform_scale.value = 50.0;
    row.segments.push(segment);
    draft.tracks.insert(0, row);
    draft
}

/// The frame on both paths, the GPU's, then the CPU's, and that each byte
/// of one is near the other's.
fn same(renderer: &Renderer, label: &str, draft: &Draft) -> Vec<u8> {
    let media = ReaderFactory::new();
    let snapshot = Snapshot::with_fonts(draft, &OneFont);
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let cpu = cutlass_eval::frame(&snapshot, Micros(0), &mut device, &media, &mut clips, 0)
        .expect("cpu frame")
        .rgba;
    let layers = cutlass_eval::layers_in(
        &snapshot,
        Micros(0),
        &mut device,
        &media,
        &mut clips,
        0,
        None,
    )
    .expect("layers");
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("canvas");
    renderer.draw_frame(&canvas, &layers).expect("draw");
    let gpu = renderer.read(&canvas).expect("read");
    assert_eq!(gpu.len(), cpu.len(), "{label}");
    for (index, (a, b)) in gpu.iter().zip(&cpu).enumerate() {
        assert!(
            a.abs_diff(*b) <= 3,
            "{label}: byte {index} (pixel {}, {}) is {a} on the GPU and {b} on the CPU",
            (index / 4) as u32 % WIDTH,
            (index / 4) as u32 / WIDTH,
        );
    }
    cpu
}

/// Pixels neither the canvas's grey nor the letters' white.
fn between(rgba: &[u8]) -> usize {
    rgba.chunks(4)
        .filter(|pixel| (140..243).contains(&pixel[1]))
        .count()
}

#[test]
fn a_title_scaled_far_up_draws_the_same_on_both_paths() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    let plain = same(&renderer, "plain", &zoomed());
    let white = plain.chunks(4).filter(|pixel| pixel[1] > 250).count();
    assert!(white > 1_000, "{white} white");
    // Stretched from an eighth of the size, the edge was six pixels wide.
    let soft = between(&plain);
    assert!(soft < 700, "{soft} soft pixels");

    let mut draft = zoomed();
    let clip = &mut draft.tracks[0].segments[0].clip;
    clip.rotation = 25.0;
    clip.transform.x = 0.6;
    clip.flip.horizontal = true;
    clip.alpha = 0.7;
    same(&renderer, "turned", &draft);

    let mut draft = zoomed();
    let clip = &mut draft.tracks[0].segments[0].clip;
    clip.space.on = true;
    clip.space.rotation_y = 20.0;
    clip.space.z = 0.4;
    let tilted = same(&renderer, "tilted", &draft);
    assert!(between(&tilted) < 900, "{}", between(&tilted));

    let mut draft = zoomed();
    let text = &mut draft.materials.texts[0];
    text.has_shadow = true;
    text.shadow_color = "#0000FF".to_owned();
    text.shadow_alpha = 1.0;
    text.shadow_distance = 1.0;
    text.shadow_angle = -45.0;
    text.shadow_smoothing = 0.1;
    let shaded = same(&renderer, "shadow", &draft);
    assert!(
        shaded
            .chunks(4)
            .any(|pixel| pixel[2] > 180 && pixel[0] < 80),
        "no shadow"
    );

    let mut draft = zoomed();
    let bloom = BloomParams {
        color: "#00FF00".to_owned(),
        strength: 1.0,
        range: 0.2,
        ..BloomParams::default()
    };
    draft
        .materials
        .effects
        .push(MaterialEffect::glow("glow", &bloom));
    draft.tracks[0].segments[0]
        .extra_material_refs
        .push(MaterialId::new("glow"));
    let lit = same(&renderer, "glow", &draft);
    assert!(
        lit.chunks(4).any(|pixel| pixel[1] > 200 && pixel[0] < 100),
        "no glow"
    );
}

#[test]
fn a_title_scaled_far_up_cuts_the_clip_it_is_the_matte_of() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    let mut draft = zoomed();
    let mut shape = MaterialShape::preset("shape".into(), ShapeKind::Rectangle, 400.0, 300.0);
    shape.color = "#FFFFFF".to_owned();
    draft.materials.shapes.push(shape);
    let mut row = Track::main("shapes");
    row.kind = TrackType::Sticker;
    let mut segment = Segment::new("clip", "shape", TimeRange::new(0, 1_000_000));
    segment.matte = Some(Matte::new("title", MatteMode::Alpha, false));
    row.segments.push(segment);
    draft.tracks.insert(0, row);
    let cut = same(&renderer, "matte", &draft);
    // White where the letters are: the same frame as the white title's.
    let title = same(&renderer, "plain", &zoomed());
    let off = cut
        .iter()
        .zip(&title)
        .filter(|(a, b)| a.abs_diff(**b) > 3)
        .count();
    assert_eq!(off, 0, "{off} bytes apart");
}
