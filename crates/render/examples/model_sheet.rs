//! Draw a GLB file as clips of a project show it, a picture for each turn, so
//! a change to how models look can be judged by eye.
//!
//! ```sh
//! cargo run -p cutlass-render --release --example model_sheet -- fox.glb sheet.png
//! cargo run -p cutlass-render --release --example model_sheet -- fox.glb sheet.png 640x360 0.5 20,-30 0,90
//! ```
//!
//! After the two files, in any order: the size of one picture; the moment of
//! the model's animation in seconds, or `times=` with several, a row for
//! each; `play=` with the animation's number or `none`; the turns, each a
//! tilt and a turn in degrees; `size=` with the clip's scale; `light=` with presets, or `all`, a row for each; `dial=` with
//! the light's angle and height; `shadow` for one on the ground; and `ground=` with `grey`, `white`, `black`
//! or a file of raw RGBA bytes the size of one picture.

#![allow(clippy::print_stdout)]

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use cutlass_encode::{CodecId, CodecParams, CpuFrame, Encoder, FrameInput, FrameTime, PixelFormat};
use cutlass_eval::{FrameLayers, GpuLayer, GpuSource, Micros, model_layer};
use cutlass_glb::{Model, Play};
use cutlass_model::{Draft, MODEL_LIGHTS, ModelLook, Segment, TimeRange};
use cutlass_picture::CpuBytes;
use cutlass_render::{Placement, Renderer};

type Failure = Box<dyn Error>;

const GREY: [u8; 4] = [216, 216, 220, 255];

fn main() -> Result<(), Failure> {
    let mut args = std::env::args().skip(1);
    let mut file = || {
        args.next()
            .map(PathBuf::from)
            .ok_or("usage: model_sheet <in.glb> <out.png> [WxH] [seconds] [times=] [play=] [tilt,turn ...] [size=] [light=] [dial=] [shadow] [ground=]")
    };
    let (from, to) = (file()?, file()?);
    let (mut size, mut times, mut turns) = ((640_u32, 480_u32), vec![0.0], Vec::new());
    let (mut play, mut scale) = (Play::First, 1.0);
    let mut lights = vec![MODEL_LIGHTS[0].id.to_owned()];
    let (mut dial, mut ground) = ((0.0, 0.0), "grey".to_owned());
    let mut shadow = false;
    for arg in args {
        if arg == "shadow" {
            shadow = true;
            continue;
        }
        if let Some(names) = arg.strip_prefix("light=") {
            lights = match names {
                "all" => MODEL_LIGHTS.map(|light| light.id.to_owned()).to_vec(),
                names => names.split(',').map(str::to_owned).collect(),
            };
        } else if let Some(list) = arg.strip_prefix("times=") {
            times = list.split(',').map(str::parse).collect::<Result<_, _>>()?;
        } else if let Some(by) = arg.strip_prefix("size=") {
            scale = by.parse()?;
        } else if let Some(name) = arg.strip_prefix("play=") {
            play = match name {
                "none" => Play::Still,
                number => Play::Number(number.parse()?),
            };
        } else if let Some(to) = arg.strip_prefix("dial=") {
            let (angle, height) = to.split_once(',').ok_or("dial=angle,height")?;
            dial = (angle.parse()?, height.parse()?);
        } else if let Some(name) = arg.strip_prefix("ground=") {
            name.clone_into(&mut ground);
        } else if let Some((width, height)) = arg.split_once('x') {
            size = (width.parse()?, height.parse()?);
        } else if let Some((tilt, turn)) = arg.split_once(',') {
            turns.push((tilt.parse::<f64>()?, turn.parse::<f64>()?));
        } else {
            times = vec![arg.parse()?];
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
    let plain = |colour: [u8; 4]| colour.repeat((width * height) as usize);
    let ground = match ground.as_str() {
        "grey" => plain(GREY),
        "white" => plain([255; 4]),
        "black" => plain([0, 0, 0, 255]),
        file => std::fs::read(file)?,
    };
    let mut pictures = Vec::new();
    let rows = lights
        .iter()
        .flat_map(|light| times.iter().map(move |seconds| (light, *seconds)));
    let all = rows.flat_map(|row| turns.iter().map(move |turn| (row, turn)));
    for ((light, seconds), (tilt, turn)) in all {
        let draft = Draft::empty("sheet");
        let mut segment = Segment::new("clip", "model", TimeRange::new(0, 1_000_000));
        segment.clip.space.on = true;
        segment.uniform_scale.on = true;
        segment.uniform_scale.value = scale;
        segment.clip.space.rotation_x = *tilt;
        segment.clip.space.rotation_y = *turn;
        segment.model = Some(ModelLook {
            light: light.clone(),
            light_angle: dial.0,
            light_height: dial.1,
            shadow,
            ..ModelLook::default()
        });
        let pose = model.pose(seconds, play, true);
        let ground = CpuBytes::new(width, height, ground.clone())?;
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
        let start = std::time::Instant::now();
        let frame = FrameLayers {
            width,
            height,
            layers,
        };
        renderer.draw_frame(&canvas, &frame)?;
        pictures.push(renderer.read(&canvas)?);
        println!(
            "{light} {seconds} s {tilt},{turn}: {:.1?} drawn and read",
            start.elapsed()
        );
    }
    // The turns side by side, a row for each light and moment.
    let line = width as usize * 4;
    let sheet: Vec<u8> = pictures
        .chunks(turns.len())
        .flat_map(|row| {
            (0..height as usize).flat_map(move |y| {
                row.iter()
                    .flat_map(move |picture| &picture[y * line..][..line])
            })
        })
        .copied()
        .collect();
    let size = (
        width * turns.len() as u32,
        height * (lights.len() * times.len()) as u32,
    );
    std::fs::write(&to, png(size.0, size.1, sheet)?)?;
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
