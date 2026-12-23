//! Time how a 3D model is read and drawn on this machine's GPU: reading the
//! file, the first frame, which uploads it, and the frames after.
//!
//! ```sh
//! cargo run -p cutlass-render --release --example model_bench
//! /usr/bin/time -l target/release/examples/model_bench 1000000 3840x2160 worn
//! cargo run -p cutlass-render --release --example model_bench -- fox.glb 1920x1080
//! ```
//!
//! With no arguments it draws balls of 10 thousand, 100 thousand and 1
//! million triangles at 1080p and 4K, each of every kind. In any order:
//! triangles of a ball, a picture's size, a kind, or a `.glb` file to draw
//! instead of a ball. The kinds are:
//!
//! - `plain`;
//! - `worn`: a colour and a bump picture, 2048 texels wide;
//! - `flat`: `worn` with no normals in the file, so that every triangle has
//!   three vertices of its own;
//! - `bent`: on 32 joints that move;
//! - `shade`: plain, with a shadow on the ground;
//! - `parts`: not a ball but as many cubes as the triangles make, each drawn
//!   by itself, up to the most parts a file may have.
//!
//! For memory, run one case at a time under `/usr/bin/time -l` and read its
//! peak.
//!
//! A frame is timed until the GPU has finished it. The numbers are wall time
//! on this machine as busy as it is, so the fastest frame is given beside
//! the median.

#![allow(clippy::print_stdout)]

use std::error::Error;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cutlass_eval::{FrameLayers, GpuLayer, GpuSource, Micros, model_layer};
use cutlass_glb::testing::{Glb, png};
use cutlass_glb::{Model, Play};
use cutlass_model::{Draft, ModelLook, Segment, TimeRange};
use cutlass_picture::CpuBytes;
use cutlass_render::{Placement, Renderer};
use serde_json::json;

type Failure = Box<dyn Error>;

/// Frames timed after the first.
const FRAMES: usize = 40;
const JOINTS: usize = 32;
const TEXELS: u32 = 2_048;
const KINDS: [&str; 6] = ["plain", "worn", "flat", "bent", "shade", "parts"];
/// The most nodes and parts a file may have.
const NODES: usize = 20_000;
const PARTS: usize = 50_000;
/// `UNSIGNED_BYTE` in the format's numbering.
const BYTES: u32 = 5_121;

fn main() -> Result<(), Failure> {
    let (mut triangles, mut sizes, mut kinds) = (Vec::new(), Vec::new(), Vec::new());
    let mut files = Vec::new();
    for arg in std::env::args().skip(1) {
        if let Some(kind) = KINDS.iter().find(|kind| **kind == arg) {
            kinds.push(*kind);
        } else if arg.to_ascii_lowercase().ends_with(".glb") {
            files.push(arg);
        } else if let Some((width, height)) = arg.split_once('x') {
            sizes.push((width.parse::<u32>()?, height.parse::<u32>()?));
        } else {
            triangles.push(arg.parse::<usize>()?);
        }
    }
    if triangles.is_empty() && files.is_empty() {
        triangles = vec![10_000, 100_000, 1_000_000];
    }
    if sizes.is_empty() {
        sizes = vec![(1_920, 1_080), (3_840, 2_160)];
    }
    if kinds.is_empty() {
        kinds = KINDS.to_vec();
    }
    println!(
        "{:<22} {:>9} {:>9} {:>7} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "model",
        "triangles",
        "canvas",
        "file MB",
        "read ms",
        "first ms",
        "median",
        "fastest",
        "GPU MB"
    );
    for file in files {
        let bytes = std::fs::read(&file)?;
        let name = file.rsplit('/').next().unwrap_or(&file);
        run(name, &bytes, &sizes, false)?;
    }
    for triangles in triangles {
        for kind in &kinds {
            let bytes = match *kind {
                "parts" => cubes(triangles),
                kind => ball(triangles, kind)?,
            };
            run(kind, &bytes, &sizes, *kind == "shade")?;
        }
    }
    Ok(())
}

/// Reads `bytes` and draws them at each size, a line for each. The renderer
/// is a new one each time, so a first frame is one with nothing uploaded.
fn run(name: &str, bytes: &[u8], sizes: &[(u32, u32)], shadow: bool) -> Result<(), Failure> {
    for (width, height) in sizes {
        let start = Instant::now();
        let model = Arc::new(Model::parse(bytes)?);
        let read = start.elapsed();
        let renderer = Renderer::headless()?;
        // The pipelines and the room are made once in a run of the app, not
        // for each model.
        let warm = Arc::new(Model::parse(&cutlass_glb::testing::triangle().bytes())?);
        frame(&renderer, &warm, (*width, *height), 0.0, shadow)?;
        let first = frame(&renderer, &model, (*width, *height), 0.0, shadow)?;
        let mut times = Vec::with_capacity(FRAMES);
        for at in 1..=FRAMES {
            let seconds = at as f64 / 30.0;
            times.push(frame(
                &renderer,
                &model,
                (*width, *height),
                seconds,
                shadow,
            )?);
        }
        times.sort_unstable();
        println!(
            "{name:<22} {:>9} {:>9} {:>7.1} {:>8.1} {:>8.1} {:>8.2} {:>8.2} {:>7}",
            model.triangles_drawn(),
            format!("{width}x{height}"),
            bytes.len() as f64 / 1_048_576.0,
            millis(read),
            millis(first),
            millis(times[times.len() / 2]),
            millis(times[0]),
            renderer.model_bytes() >> 20,
        );
    }
    Ok(())
}

/// How long one frame takes, until the GPU has finished it: `model` over a
/// grey ground, turning, `seconds` into its animation.
fn frame(
    renderer: &Renderer,
    model: &Arc<Model>,
    (width, height): (u32, u32),
    seconds: f64,
    shadow: bool,
) -> Result<Duration, Failure> {
    let draft = Draft::empty("bench");
    let mut segment = Segment::new("clip", "model", TimeRange::new(0, 1_000_000));
    segment.clip.space.on = true;
    segment.clip.space.rotation_x = -15.0;
    segment.clip.space.rotation_y = seconds * 45.0;
    segment.model = Some(ModelLook {
        shadow,
        ..ModelLook::default()
    });
    let canvas = renderer.canvas(width, height)?;
    let ground = [216, 216, 220, 255].repeat(width as usize * height as usize);
    let mut layers = vec![GpuLayer {
        source: GpuSource::Rgba(CpuBytes::new(width, height, ground)?),
        placement: Placement::canvas(width, height),
        backdrop: None,
    }];
    let start = Instant::now();
    layers.extend(model_layer(
        &draft,
        &segment,
        Micros(0),
        (width, height),
        model.picture_size(),
        Arc::clone(model),
        model.pose(seconds, Play::First, true),
    ));
    let frame = FrameLayers {
        width,
        height,
        layers,
    };
    renderer.draw_frame(&canvas, &frame)?;
    renderer
        .device()
        .poll(wgpu::PollType::wait_indefinitely())?;
    Ok(start.elapsed())
}

/// A bumpy ball of close to `triangles` triangles.
fn ball(triangles: usize, kind: &str) -> Result<Vec<u8>, Failure> {
    let rows = ((triangles as f64 / 4.0).sqrt().round() as usize).max(3);
    let columns = rows * 2;
    let (mut places, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
    for row in 0..=rows {
        for column in 0..=columns {
            let (down, round) = (row as f32 / rows as f32, column as f32 / columns as f32);
            let (sin, cos) = (down * PI).sin_cos();
            let (z, x) = (round * TAU).sin_cos();
            let out = 1.0 + 0.04 * (round * TAU * 9.0).sin() * sin;
            places.push([x * sin * out, cos * out, z * sin * out]);
            normals.push([x * sin, cos, z * sin]);
            uvs.push([round, down]);
        }
    }
    let line = columns as u32 + 1;
    let corners: Vec<u32> = (0..rows as u32)
        .flat_map(|row| (0..columns as u32).map(move |column| row * line + column))
        .flat_map(|at| [at, at + 1, at + line, at + 1, at + line + 1, at + line])
        .collect();

    let mut glb = Glb::new();
    let mut look = json!({"baseColorFactor": [0.7, 0.25, 0.15, 1.0],
        "metallicFactor": 0.2, "roughnessFactor": 0.45});
    let mut bumps = json!(null);
    if matches!(kind, "worn" | "flat") {
        let colour = glb.texture(&png(TEXELS, TEXELS, &paint(false))?);
        let relief = glb.texture(&png(TEXELS, TEXELS, &paint(true))?);
        look["baseColorTexture"] = json!({"index": colour});
        bumps = json!({"index": relief});
    }
    let mut material = json!({"pbrMetallicRoughness": look});
    if !bumps.is_null() {
        material["normalTexture"] = bumps;
    }
    let material = glb.push("materials", material);
    let mut attributes = json!({"POSITION": glb.floats(&places), "TEXCOORD_0": glb.floats(&uvs)});
    if kind != "flat" {
        attributes["NORMAL"] = json!(glb.floats(&normals));
    }
    if kind == "bent" {
        // Each row between the two joints nearest to it.
        let (mut joints, mut weights) = (Vec::new(), Vec::new());
        for row in 0..=rows {
            let at = row as f32 / rows as f32 * (JOINTS - 1) as f32;
            let low = (at as usize).min(JOINTS - 2);
            let share = at - low as f32;
            for _ in 0..=columns {
                joints.extend([low as u8, low as u8 + 1, 0, 0]);
                weights.push([1.0 - share, share, 0.0, 0.0]);
            }
        }
        attributes["JOINTS_0"] = json!(glb.accessor(BYTES, "VEC4", places.len(), &joints));
        attributes["WEIGHTS_0"] = json!(glb.floats(&weights));
    }
    let indices = glb.indices(&corners);
    let mesh = glb.mesh(json!([{"attributes": attributes, "indices": indices,
        "material": material}]));
    if kind == "bent" {
        let joints: Vec<usize> = (0..JOINTS).map(|_| glb.root(json!({}))).collect();
        let skin = glb.push("skins", json!({"joints": joints}));
        glb.root(json!({"mesh": mesh, "skin": skin}));
        let times = glb.floats(&[[0.0], [1.0], [2.0]]);
        let mut channels = Vec::new();
        let mut samplers = Vec::new();
        for (at, joint) in joints.iter().enumerate() {
            let sway = 0.15 * (at as f32 * 0.4).sin();
            let moves = glb.floats(&[[-sway, 0.0, 0.0], [sway, 0.0, 0.0], [-sway, 0.0, 0.0]]);
            samplers.push(json!({"input": times, "output": moves}));
            channels.push(json!({"sampler": at, "target": {"node": joint, "path": "translation"}}));
        }
        glb.push(
            "animations",
            json!({"name": "Sway", "samplers": samplers, "channels": channels}),
        );
    } else {
        glb.root(json!({"mesh": mesh}));
    }
    Ok(glb.bytes())
}

/// A block of cubes, each a part of its own on a node that turns, close to
/// `triangles` in all.
fn cubes(triangles: usize) -> Vec<u8> {
    let parts = (triangles / 12).clamp(1, PARTS);
    let each = parts.div_ceil(NODES);
    let nodes = parts / each;
    let mut glb = cutlass_glb::testing::cube(json!({"pbrMetallicRoughness":
        {"baseColorFactor": [0.7, 0.25, 0.15, 1.0], "metallicFactor": 0.2}}));
    let cube = glb.json["meshes"][0]["primitives"][0].clone();
    glb.json["meshes"][0]["primitives"] = json!(vec![cube; each]);
    glb.json["nodes"] = json!([]);
    glb.json["scenes"][0]["nodes"] = json!([]);
    let side = (nodes as f64).cbrt().ceil() as usize;
    let times = glb.floats(&[[0.0], [2.0]]);
    let turns = glb.floats(&[[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]);
    let mut channels = Vec::with_capacity(nodes);
    for at in 0..nodes {
        let place = [at % side, at / side % side, at / side / side].map(|along| along * 3);
        let node = glb.root(json!({"mesh": 0, "translation": place}));
        channels.push(json!({"sampler": 0, "target": {"node": node, "path": "rotation"}}));
    }
    glb.push(
        "animations",
        json!({"name": "Turn", "samplers": [{"input": times, "output": turns}],
            "channels": channels}),
    );
    glb.bytes()
}

/// Rusty speckle, or fine bumps when it is `relief`, which a PNG cannot pack away to nothing.
fn paint(relief: bool) -> Vec<u8> {
    let mut seed = 0x9e37_79b9_u32;
    let mut texels = Vec::with_capacity(TEXELS as usize * TEXELS as usize * 4);
    for _ in 0..TEXELS * TEXELS {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let [one, two, three, _] = seed.to_le_bytes().map(|byte| byte / 8);
        texels.extend(if relief {
            [112 + one, 112 + two, 240, 255]
        } else {
            [180 + one, 120 + two, 90 + three, 255]
        });
    }
    texels
}

fn millis(time: Duration) -> f64 {
    time.as_secs_f64() * 1_000.0
}
