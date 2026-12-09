//! Shapes draw the same frame on the GPU path as on the CPU: one larger
//! than the canvas, and one smeared by its move blur.

#![cfg(test)]

use cutlass_eval::{Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{Draft, MaterialShape, Segment, ShapeKind, TimeRange, Track, TrackType};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;

const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

/// A grey canvas with an orange `kind` shape `size` canvas pixels on a
/// sticker row.
fn with_shape(kind: ShapeKind, size: (f64, f64)) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#808080".to_owned());
    let mut shape = MaterialShape::preset("shape".into(), kind, size.0, size.1);
    shape.color = "#e08a2c".to_owned();
    draft.materials.shapes.push(shape);
    let mut row = Track::main("shapes");
    row.kind = TrackType::Sticker;
    row.segments
        .push(Segment::new("clip", "shape", TimeRange::new(0, 1_000_000)));
    draft.tracks.insert(0, row);
    draft
}

/// The frame on both paths: the GPU's, then the CPU's.
fn both(renderer: &Renderer, draft: &Draft, time: i64) -> (Vec<u8>, Vec<u8>) {
    let media = ReaderFactory::new();
    let snapshot = Snapshot::new(draft);
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let cpu = cutlass_eval::frame(&snapshot, Micros(time), &mut device, &media, &mut clips, 0)
        .expect("cpu frame");
    let layers = cutlass_eval::layers_in(
        &snapshot,
        Micros(time),
        &mut device,
        &media,
        &mut clips,
        0,
        None,
    )
    .expect("layers");
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("canvas");
    renderer.draw_frame(&canvas, &layers).expect("draw");
    (renderer.read(&canvas).expect("read"), cpu.rgba)
}

/// Every byte within two of the CPU's and nearly all within one.
fn agree(label: &str, gpu: &[u8], cpu: &[u8]) {
    assert_eq!(gpu.len(), cpu.len(), "{label}");
    let mut near = 0;
    for (index, (a, b)) in gpu.iter().zip(cpu).enumerate() {
        let off = a.abs_diff(*b);
        assert!(
            off <= 2,
            "{label}: byte {index} (pixel {}, {}) is {a} on the GPU and {b} on the CPU",
            (index / 4) as u32 % WIDTH,
            (index / 4) as u32 / WIDTH,
        );
        near += usize::from(off <= 1);
    }
    assert!(
        near * 100 >= gpu.len() * 98,
        "{label}: {near} bytes within one"
    );
}

/// How many pixels of column `x` are the shape's orange.
fn orange_rows(rgba: &[u8], x: u32) -> usize {
    (0..HEIGHT)
        .filter(|y| {
            let at = ((y * WIDTH + x) * 4) as usize;
            rgba[at] > 200 && rgba[at + 2] < 80
        })
        .count()
}

#[test]
fn a_shape_larger_than_the_canvas_draws_the_same_and_at_its_own_size() {
    let Some(renderer) = renderer() else {
        return;
    };
    // 160 by 40 on a 96 by 64 canvas, and moved off the middle: cut by the
    // canvas, not shrunk to fit.
    let mut draft = with_shape(ShapeKind::Rectangle, (160.0, 40.0));
    draft.tracks[0].segments[0].clip.transform.x = 0.3;
    let (gpu, cpu) = both(&renderer, &draft, 0);
    agree("wide", &gpu, &cpu);
    assert_eq!(orange_rows(&cpu, 48), 40);
    // A circle taller than the canvas, turned and scaled.
    let mut draft = with_shape(ShapeKind::Circle, (90.0, 120.0));
    draft.tracks[0].segments[0].clip.rotation = 20.0;
    draft.tracks[0].segments[0].uniform_scale.value = 1.2;
    let (gpu, cpu) = both(&renderer, &draft, 0);
    agree("tall", &gpu, &cpu);
}

#[test]
fn a_shapes_move_blur_smears_it_the_same_on_both_paths() {
    let Some(renderer) = renderer() else {
        return;
    };
    // A 20 pixel square crossing the canvas in half a second, turning a
    // quarter and growing as it goes, at 30 frames a second.
    let mut draft = with_shape(ShapeKind::Rectangle, (20.0, 20.0));
    draft.fps = 30.0;
    let clip = &mut draft.tracks[0].segments[0];
    clip.move_blur = 2.0;
    cutlass_model::put_key(clip, "KFTypePositionX", Micros(0), -0.6);
    cutlass_model::put_key(clip, "KFTypePositionX", Micros(500_000), 0.6);
    let sharp = {
        let mut still = draft.clone();
        still.tracks[0].segments[0].move_blur = 0.0;
        both(&renderer, &still, 250_000).1
    };
    let (gpu, cpu) = both(&renderer, &draft, 250_000);
    agree("sliding", &gpu, &cpu);
    assert_ne!(cpu, sharp, "smeared");
    // Smeared across, not up and down: the rows above and below it stay
    // grey, and the line through its middle reaches past its sides.
    let row = |rgba: &[u8], y: u32| (0..WIDTH).filter(|&x| orange_at(rgba, x, y)).count();
    assert_eq!(row(&cpu, 20), 0);
    assert_eq!(row(&cpu, 43), 0);
    assert!(
        row(&cpu, 32) < row(&sharp, 32),
        "the smear thins the solid orange"
    );
    let clip = &mut draft.tracks[0].segments[0];
    cutlass_model::put_key(clip, "KFTypeRotation", Micros(0), 0.0);
    cutlass_model::put_key(clip, "KFTypeRotation", Micros(500_000), 90.0);
    cutlass_model::put_key(clip, "KFTypeScaleX", Micros(0), 1.0);
    cutlass_model::put_key(clip, "KFTypeScaleX", Micros(500_000), 1.5);
    cutlass_model::put_key(clip, "KFTypeScaleY", Micros(0), 1.0);
    cutlass_model::put_key(clip, "KFTypeScaleY", Micros(500_000), 1.5);
    let (gpu, cpu) = both(&renderer, &draft, 250_000);
    agree("turning and growing", &gpu, &cpu);
    // Shown at half size, the smear is as long across the smaller canvas.
    let layers = cutlass_eval::layers_in(
        &Snapshot::new(&draft),
        Micros(250_000),
        &mut SoftwareDevice::new(),
        &ReaderFactory::new(),
        &mut OpenClips::new(),
        0,
        None,
    )
    .expect("layers");
    let small = renderer.canvas(WIDTH / 2, HEIGHT / 2).expect("canvas");
    renderer.draw_frame_scaled(&small, &layers).expect("draw");
    let half = renderer.read(&small).expect("read");
    let middle = |rgba: &[u8], width: u32, y: u32| {
        (0..width)
            .filter(|&x| rgba[((y * width + x) * 4 + 3) as usize] > 0 && !grey(rgba, width, x, y))
            .count()
    };
    let full = middle(&cpu, WIDTH, HEIGHT / 2);
    let shrunk = middle(&half, WIDTH / 2, HEIGHT / 4);
    assert!(shrunk.abs_diff(full / 2) <= 2, "{full} {shrunk}");
}

/// Whether pixel `(x, y)` of a canvas `WIDTH` wide is the shape's orange.
fn orange_at(rgba: &[u8], x: u32, y: u32) -> bool {
    let at = ((y * WIDTH + x) * 4) as usize;
    rgba[at] > 200 && rgba[at + 2] < 80
}

/// Whether pixel `(x, y)` of a canvas `width` wide is the background's grey.
fn grey(rgba: &[u8], width: u32, x: u32, y: u32) -> bool {
    let at = ((y * width + x) * 4) as usize;
    (0..3).all(|channel| rgba[at + channel].abs_diff(128) <= 2)
}

#[test]
fn strips_that_move_together_are_smeared_as_one_on_both_paths() {
    let Some(renderer) = renderer() else {
        return;
    };
    // Two orange strips, one atop the other, meeting at row 32 and keyed
    // down together with a move blur: smeared as one, no seam between.
    let mut draft = with_shape(ShapeKind::Rectangle, (96.0, 32.0));
    draft.fps = 30.0;
    let mut lower = draft.tracks[0].clone();
    lower.id = "lower".into();
    lower.segments[0].id = "lower".into();
    draft.tracks.insert(1, lower);
    for (index, y) in [(0, 0.5), (1, -0.5)] {
        let clip = &mut draft.tracks[index].segments[0];
        clip.move_blur = 2.0;
        cutlass_model::put_key(clip, "KFTypePositionY", Micros(0), y);
        cutlass_model::put_key(clip, "KFTypePositionY", Micros(1_000_000), y - 1.0);
    }
    // At 0.125 s they have fallen 4 pixels, so they still meet on a
    // pixel's edge.
    let (gpu, cpu) = both(&renderer, &draft, 125_000);
    agree("together", &gpu, &cpu);
    // Every row the strips cover all the way down the middle column is
    // the full orange: the rows where they meet are not darker.
    let covered: Vec<u32> = (0..HEIGHT).filter(|&y| orange_at(&cpu, 48, y)).collect();
    let (first, last) = (covered[0], covered[covered.len() - 1]);
    assert_eq!(covered.len() as u32, last - first + 1, "{covered:?}");
    assert!(last - first > 40, "{covered:?}");
    // Past the smeared ends, every row is the strips' own orange.
    let at = |y: u32| {
        let index = ((y * WIDTH + 48) * 4) as usize;
        cpu[index..index + 4].to_vec()
    };
    let solid = at(HEIGHT / 2);
    for y in first + 6..=last - 6 {
        assert_eq!(at(y), solid, "row {y}");
    }
}
