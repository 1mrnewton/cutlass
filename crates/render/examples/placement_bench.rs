//! Time how a layer is read as it is placed: at its size, shrunk to fit a
//! smaller canvas, and seen at an angle, on this machine's GPU.
//!
//! Each case draws the same picture [`REPEAT`] times in one frame, waits for
//! the GPU, and takes the median of many frames. The numbers are wall time,
//! for comparing one build against another on the same device, not as
//! absolute figures. Each frame also uploads the picture, which is the same
//! for every build.
//!
//! ```sh
//! cargo run -p cutlass-render --release --example placement_bench
//! ```

#![allow(clippy::print_stdout)]

use std::error::Error;
use std::time::{Duration, Instant};

use cutlass_render::{Affine, Layer, Placement, Planes, Projective, Renderer};

type Failure = Box<dyn Error>;

/// A label, the picture's planes and size, the canvas size, and the map.
type Case<'a> = (&'a str, &'a [u8], (u32, u32), (u32, u32), Projective);

/// Frames drawn and thrown away before timing.
const WARM: usize = 5;
/// Frames timed per case.
const FRAMES: usize = 40;
/// Times the layer is drawn in one frame.
const REPEAT: usize = 8;

fn main() -> Result<(), Failure> {
    let renderer = Renderer::headless()?;
    let uhd = yuv(3840, 2160);
    let hd = yuv(1920, 1080);
    println!("median of {FRAMES} frames, {REPEAT} layers each");
    println!("{:<34} {:>10}", "case", "frame ms");
    let cases: [Case<'_>; 5] = [
        (
            "1080p at its size",
            &hd,
            (1920, 1080),
            (1920, 1080),
            Affine::IDENTITY.into(),
        ),
        (
            "2160p fit to 1080p (2x smaller)",
            &uhd,
            (3840, 2160),
            (1920, 1080),
            Affine([2.0, 0.0, 0.0, 0.0, 2.0, 0.0]).into(),
        ),
        (
            "2160p fit to 640x360 (6x smaller)",
            &uhd,
            (3840, 2160),
            (640, 360),
            Affine([6.0, 0.0, 0.0, 0.0, 6.0, 0.0]).into(),
        ),
        (
            "1080p turned 60 degrees",
            &hd,
            (1920, 1080),
            (1920, 1080),
            turned(1920.0, 0.0),
        ),
        (
            "2160p turned 60 degrees to 1080p",
            &uhd,
            (3840, 2160),
            (1920, 1080),
            turned(3840.0, 0.0).for_canvas_scale((0.5, 0.5)),
        ),
    ];
    for (label, bytes, picture, canvas_size, map) in cases {
        let canvas = renderer.canvas(canvas_size.0, canvas_size.1)?;
        let planes = Planes::packed(picture.0, picture.1, bytes)?;
        let placement = Placement {
            to_picture: map,
            picture,
            to_oriented: Affine::IDENTITY,
            oriented: picture,
            to_texture: Affine::IDENTITY,
            opacity: 1.0,
        };
        let layers: Vec<Layer<'_>> = (0..REPEAT).map(|_| Layer::Yuv(planes, placement)).collect();
        let median = time(&renderer, &canvas, &layers)?;
        println!("{label:<34} {:>10.2}", millis(median));
    }
    Ok(())
}

/// A picture `side` wide turned 60 degrees about its middle column, seen
/// from as far away as it is wide, its middle row at canvas row `y`.
fn turned(side: f64, y: f64) -> Projective {
    let (cos, sin, f, cx) = (0.5_f64, 3.0_f64.sqrt() / 2.0, side, side / 2.0);
    Projective([
        f - cx * sin,
        0.0,
        cx * f * cos + cx * cx * sin - cx * f,
        0.0,
        f * cos,
        -y * f * cos,
        -sin,
        0.0,
        f * cos + cx * sin,
    ])
}

fn time(
    renderer: &Renderer,
    canvas: &cutlass_render::Canvas,
    layers: &[Layer<'_>],
) -> Result<Duration, Failure> {
    let mut times = Vec::with_capacity(FRAMES);
    for frame in 0..WARM + FRAMES {
        let start = Instant::now();
        renderer.draw(canvas, layers)?;
        renderer
            .device()
            .poll(wgpu::PollType::wait_indefinitely())?;
        if frame >= WARM {
            times.push(start.elapsed());
        }
    }
    times.sort_unstable();
    Ok(times[times.len() / 2])
}

/// 4:2:0 planes with fine detail: a one-pixel checkerboard in Y over
/// smooth chroma.
fn yuv(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((width * height * 3 / 2) as usize);
    for y in 0..height {
        for x in 0..width {
            bytes.push(if (x + y).is_multiple_of(2) { 220 } else { 30 });
        }
    }
    for plane in 0..2 {
        for y in 0..height / 2 {
            for x in 0..width / 2 {
                let value = if plane == 0 {
                    x * 255 / width
                } else {
                    y * 255 / height
                };
                bytes.push(64 + (value / 2) as u8);
            }
        }
    }
    bytes
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}
