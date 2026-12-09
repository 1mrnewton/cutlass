use cutlass_effects::{Retouch, RetouchFace, Skin, SkinKey};
use cutlass_gpu::Placement;

use crate::{Layer, RenderError, Renderer, Rgba};

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

/// A little fixed noise, -1 to 1.
fn noise(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    (h >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
}

/// A face's box and points in pixels: box, then eyes, nose and mouth.
struct Drawn {
    bounds: [f32; 4],
    points: [(f32, f32); 5],
}

/// A face upright at `(x, y)`, `w` wide, its eyes tilted by `tilt` pixels.
fn drawn(x: f32, y: f32, w: f32, tilt: f32) -> Drawn {
    let h = w * 1.2;
    let (cx, cy) = (x + w / 2.0, y + h / 2.0);
    Drawn {
        bounds: [x, y, x + w, y + h],
        points: [
            (cx - 0.2 * w, cy - 0.21 * h - tilt),
            (cx + 0.2 * w, cy - 0.21 * h + tilt),
            (cx, cy),
            (cx - 0.15 * w, cy + 0.17 * h),
            (cx + 0.15 * w, cy + 0.17 * h),
        ],
    }
}

/// Noisy skin inside each face's oval with dark eyes and a few spots, on a
/// noisy blue ground; some background pixels half clear.
fn picture(size: (u32, u32), faces: &[Drawn]) -> Vec<u8> {
    let (width, height) = size;
    (0..width * height)
        .flat_map(|index| {
            let (x, y) = (index % width, index / width);
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let grain = noise(x, y);
            let mut rgb = [0.30 + 0.05 * grain, 0.35 + 0.05 * grain, 0.50];
            let mut alpha = if (x + 2 * y) % 11 == 0 { 0.5 } else { 1.0 };
            for face in faces {
                let [x0, y0, x1, y1] = face.bounds;
                let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
                let u = (px - cx) / ((x1 - x0) / 2.0);
                let v = (py - cy) / ((y1 - y0) / 2.0);
                if u * u + v * v >= 1.0 {
                    continue;
                }
                alpha = 1.0;
                let wobble = 0.06 * grain + 0.04 * ((px * 0.7).sin() * (py * 0.5).cos());
                rgb = [0.80 + wobble, 0.58 + wobble, 0.47 + wobble];
                let near = |(ex, ey): (f32, f32), r: f32| (px - ex).hypot(py - ey) < r;
                let gap = face.points[1].0 - face.points[0].0;
                if near(face.points[0], 0.12 * gap) || near(face.points[1], 0.12 * gap) {
                    rgb = [0.15, 0.10, 0.08];
                }
                let spot = (face.points[3].0 - 0.1 * gap, face.points[2].1);
                if near(spot, 0.04 * gap) {
                    rgb = [0.55, 0.32, 0.25];
                }
            }
            let byte = |c: f32| ((c.clamp(0.0, 1.0) * alpha) * 255.0).round() as u8;
            [
                byte(rgb[0]),
                byte(rgb[1]),
                byte(rgb[2]),
                (alpha * 255.0).round() as u8,
            ]
        })
        .collect()
}

fn retouch(size: (u32, u32), faces: &[Drawn], skin: Skin) -> Retouch {
    let (w, h) = (size.0 as f32, size.1 as f32);
    Retouch {
        skin,
        faces: faces
            .iter()
            .enumerate()
            .map(|(k, face)| RetouchFace {
                x0: face.bounds[0] / w,
                y0: face.bounds[1] / h,
                x1: face.bounds[2] / w,
                y1: face.bounds[3] / h,
                points: face.points.map(|(x, y)| (x / w, y / h)),
                weight: if k == 1 { 0.6 } else { 1.0 },
            })
            .collect(),
    }
}

fn every(value: f32) -> Skin {
    let mut skin = Skin::default();
    for key in SkinKey::ALL {
        skin.set(key, value);
    }
    skin
}

fn draw(
    renderer: &Renderer,
    size: (u32, u32),
    bytes: &[u8],
    retouch: &Retouch,
) -> Result<Vec<u8>, RenderError> {
    let canvas = renderer.canvas(size.0, size.1)?;
    let rgba = Rgba {
        width: size.0,
        height: size.1,
        bytes,
    };
    renderer.draw(
        &canvas,
        &[
            Layer::Rgba(rgba, Placement::canvas(size.0, size.1)),
            Layer::Retouch(retouch),
        ],
    )?;
    renderer.read(&canvas)
}

/// Every byte within two of the CPU's and nearly all within one.
fn agree(label: &str, got: &[u8], expected: &[u8]) {
    assert_eq!(got.len(), expected.len(), "{label}");
    let mut near = 0;
    for (index, (a, b)) in got.iter().zip(expected).enumerate() {
        let off = a.abs_diff(*b);
        assert!(off <= 2, "{label}: byte {index} is {a}, the CPU has {b}");
        near += usize::from(off <= 1);
    }
    assert!(near * 100 >= got.len() * 98, "{label}: {near} within one");
}

fn check(renderer: &Renderer, label: &str, size: (u32, u32), faces: &[Drawn], skin: Skin) {
    let bytes = picture(size, faces);
    let touch = retouch(size, faces, skin);
    let got = draw(renderer, size, &bytes, &touch).expect("draw");
    let mut expected = bytes.clone();
    touch.apply(&mut expected, size.0, size.1);
    assert_ne!(expected, bytes, "{label} touches it up");
    agree(label, &got, &expected);
}

#[test]
fn each_slider_touches_up_as_the_cpu_does() {
    let Some(renderer) = renderer() else { return };
    let size = (160, 150);
    let faces = [drawn(30.0, 20.0, 90.0, 0.0)];
    for key in SkinKey::ALL {
        let mut skin = Skin::default();
        skin.set(key, 0.8);
        check(&renderer, key.kind(), size, &faces, skin);
    }
}

#[test]
fn every_slider_on_two_faces_one_tilted_and_fading_agrees() {
    let Some(renderer) = renderer() else { return };
    let size = (220, 130);
    let faces = [drawn(10.0, 10.0, 80.0, 0.0), drawn(120.0, 25.0, 70.0, 9.0)];
    check(&renderer, "two faces", size, &faces, every(0.7));
    check(&renderer, "full", size, &faces, every(1.0));
}

#[test]
fn outside_the_faces_the_picture_is_kept_to_the_byte() {
    let Some(renderer) = renderer() else { return };
    let size = (200, 160);
    let faces = [drawn(60.0, 30.0, 70.0, 0.0)];
    let bytes = picture(size, &faces);
    let got = draw(&renderer, size, &bytes, &retouch(size, &faces, every(1.0))).expect("draw");
    // Left of the face's reach, the plain picture as drawn without a
    // retouch.
    let plain = draw(&renderer, size, &bytes, &Retouch::default()).expect("plain");
    for y in 0..size.1 {
        for x in 0..30 {
            let at = ((y * size.0 + x) * 4) as usize;
            assert_eq!(got[at..at + 4], plain[at..at + 4], "({x}, {y})");
        }
    }
    assert_ne!(got, plain, "the face is touched up");
}

/// The three passes over a 1080p frame with one large face, a bound well
/// above what this Mac takes so a slow regression shows.
#[test]
fn a_1080p_frame_costs_a_bounded_time() {
    let Some(renderer) = renderer() else { return };
    let size = (1920, 1080);
    let faces = [drawn(700.0, 200.0, 520.0, 12.0)];
    let bytes = picture(size, &faces);
    let touch = retouch(size, &faces, every(0.8));
    let canvas = renderer.canvas(size.0, size.1).expect("canvas");
    let rgba = Rgba {
        width: size.0,
        height: size.1,
        bytes: &bytes,
    };
    let layers = [
        Layer::Rgba(rgba, Placement::canvas(size.0, size.1)),
        Layer::Retouch(&touch),
    ];
    let plain = [Layer::Rgba(rgba, Placement::canvas(size.0, size.1))];
    // Warm both, then time each, reading back so the GPU has finished.
    let time = |layers: &[Layer<'_>]| {
        renderer.draw(&canvas, layers).expect("draw");
        renderer.read(&canvas).expect("read");
        let start = std::time::Instant::now();
        for _ in 0..5 {
            renderer.draw(&canvas, layers).expect("draw");
            renderer.read(&canvas).expect("read");
        }
        start.elapsed() / 5
    };
    let with = time(&layers);
    let without = time(&plain);
    eprintln!("1080p frame: {without:?} plain, {with:?} with one face retouched");
    // A GPU that runs on the CPU, as Mesa's lavapipe on CI does, is timed
    // but not held to a frame's budget.
    let on_cpu = renderer
        .adapter()
        .is_some_and(|adapter| adapter.get_info().device_type == wgpu::DeviceType::Cpu);
    if on_cpu {
        return;
    }
    assert!(
        with.saturating_sub(without) < std::time::Duration::from_millis(60),
        "retouch took {with:?} against {without:?}"
    );
}
