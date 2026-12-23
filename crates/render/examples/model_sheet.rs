//! Draw a GLB file as clips of a project show it, a picture for each turn, so
//! a change to how models look can be judged by eye.
//!
//! ```sh
//! cargo run -p cutlass-render --release --example model_sheet -- fox.glb sheet.png
//! cargo run -p cutlass-render --release --example model_sheet -- fox.glb sheet.png 640x360 0.5 20,-30 0,90
//! ```
//!
//! After the two files, in any order: the size of one picture, the moment of
//! the model's first animation in seconds, and the turns, each a tilt and a
//! turn in degrees. The model lies over a plain grey.

#![allow(clippy::print_stdout)]

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use cutlass_encode::{CodecId, CodecParams, CpuFrame, Encoder, FrameInput, FrameTime, PixelFormat};
use cutlass_eval::{FrameLayers, GpuLayer, GpuSource, Micros, model_layer};
use cutlass_glb::{Model, Play};
use cutlass_model::{Draft, Segment, TimeRange};
use cutlass_picture::CpuBytes;
use cutlass_render::{Placement, Renderer};

type Failure = Box<dyn Error>;

const GREY: [u8; 4] = [216, 216, 220, 255];

fn main() -> Result<(), Failure> {
    let mut args = std::env::args().skip(1);
    let mut file = || {
        args.next()
            .map(PathBuf::from)
            .ok_or("usage: model_sheet <in.glb> <out.png> [WxH] [seconds] [tilt,turn ...]")
    };
    let (from, to) = (file()?, file()?);
    let (mut size, mut seconds, mut turns) = ((640_u32, 480_u32), 0.0, Vec::new());
    for arg in args {
        if let Some((width, height)) = arg.split_once('x') {
            size = (width.parse()?, height.parse()?);
        } else if let Some((tilt, turn)) = arg.split_once(',') {
            turns.push((tilt.parse::<f64>()?, turn.parse::<f64>()?));
        } else {
            seconds = arg.parse()?;
        }
    }
    if turns.is_empty() {
        turns = vec![(0.0, 0.0), (-15.0, 35.0), (-15.0, 180.0)];
    }
    let model = Arc::new(Model::parse(&std::fs::read(from)?)?);
    let (min, max) = (model.bounds.min, model.bounds.max);
    let across = (max[0] - min[0])
        .max(max[2] - min[2])
        .max(f32::MIN_POSITIVE);
    let up = (max[1] - min[1]).max(f32::MIN_POSITIVE);
    let longest = across.max(up);
    let edge = |side: f32| ((side / longest * 1000.0).round() as u32).max(1);
    let picture = (edge(across), edge(up));

    let renderer = Renderer::headless()?;
    let (width, height) = size;
    let mut rows = Vec::new();
    for (tilt, turn) in &turns {
        let draft = Draft::empty("sheet");
        let mut segment = Segment::new("clip", "model", TimeRange::new(0, 1_000_000));
        segment.clip.space.on = true;
        segment.clip.space.rotation_x = *tilt;
        segment.clip.space.rotation_y = *turn;
        let pose = model.pose(seconds, Play::First, true);
        let ground = CpuBytes::new(width, height, GREY.repeat((width * height) as usize))?;
        let mut layers = vec![GpuLayer {
            source: GpuSource::Rgba(ground),
            placement: Placement::canvas(width, height),
            backdrop: None,
        }];
        layers.extend(model_layer(
            &draft,
            &segment,
            Micros(0),
            size,
            picture,
            Arc::clone(&model),
            pose,
        ));
        let canvas = renderer.canvas(width, height)?;
        let frame = FrameLayers {
            width,
            height,
            layers,
        };
        renderer.draw_frame(&canvas, &frame)?;
        rows.push(renderer.read(&canvas)?);
    }
    // Side by side.
    let line = width as usize * 4;
    let sheet: Vec<u8> = (0..height as usize)
        .flat_map(|y| rows.iter().flat_map(move |row| &row[y * line..][..line]))
        .copied()
        .collect();
    std::fs::write(&to, png(width * rows.len() as u32, height, sheet)?)?;
    println!(
        "{} triangles, {} MB on the GPU, written to {}",
        model.triangles_drawn(),
        renderer.model_bytes() >> 20,
        to.display()
    );
    Ok(())
}

fn png(width: u32, height: u32, rgba: Vec<u8>) -> Result<Vec<u8>, Failure> {
    let mut encoder =
        cutlass_png::PngEncoder::open(&CodecParams::video(CodecId::Png, width, height))?;
    let time = FrameTime::new(0, 1, 1)?;
    let frame = CpuFrame::new(width, height, PixelFormat::Rgba8, rgba, time)?;
    let packets = encoder.push_frame(&FrameInput::Cpu(frame))?;
    Ok(packets.into_iter().flat_map(|packet| packet.data).collect())
}
