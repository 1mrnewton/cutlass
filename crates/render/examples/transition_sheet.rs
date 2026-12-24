//! Draw a contact sheet of transitions: a row for each, from its first
//! moment to its last, so one can be judged by eye.
//!
//! ```sh
//! cargo run -p cutlass-render --example transition_sheet -- sheet.png corner-turn flash
//! cargo run -p cutlass-render --example transition_sheet -- sheet.png 960x540 a.rgba b.rgba corner-turn
//! ```
//!
//! With a size, the two pictures after it are read as raw RGBA of that
//! size and stand in for the preview scenes. A name ending in `.json` is a
//! transition file, so one can be judged before it is bundled.

#![allow(clippy::print_stdout)]

use std::error::Error;

use cutlass_effects::{TransitionKind, TransitionRecipe, preview_scene, transition_scenes};
use cutlass_encode::{CodecId, CodecParams, CpuFrame, Encoder, FrameInput, FrameTime, PixelFormat};
use cutlass_render::{Layer, Renderer, Rgba};

type Failure = Box<dyn Error>;

/// The moments each row shows.
const MOMENTS: [f32; 9] = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];

fn main() -> Result<(), Failure> {
    let mut args = std::env::args().skip(1).peekable();
    let out = args
        .next()
        .ok_or("usage: transition_sheet <out.png> [WxH a.rgba b.rgba] <id or file.json> ...")?;
    let size = args.peek().and_then(|text| {
        let (w, h) = text.split_once('x')?;
        Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))
    });
    let own = if let Some((w, h)) = size {
        args.next();
        let a = std::fs::read(args.next().ok_or("a first picture")?)?;
        let b = std::fs::read(args.next().ok_or("a second picture")?)?;
        Some((w, h, a, b))
    } else {
        None
    };
    let renderer = Renderer::headless()?;
    let mut rows = Vec::new();
    for id in args {
        let kind = TransitionKind::every()
            .into_iter()
            .find(|kind| kind.key() == id);
        let recipe = if id.ends_with(".json") {
            TransitionRecipe::read(&std::fs::read(&id)?)?
        } else {
            kind.and_then(TransitionKind::recipe)
                .cloned()
                .ok_or_else(|| format!("no transition recipe {id}"))?
        };
        let (w, h, from, to) = if let Some((w, h, a, b)) = &own {
            (*w, *h, a.as_slice(), b.as_slice())
        } else {
            let (from, to) = kind.map_or(("portrait", "beach"), transition_scenes);
            let from = preview_scene(from).ok_or("no such scene")?;
            let to = preview_scene(to).ok_or("no such scene")?;
            (
                from.width,
                from.height,
                from.rgba.as_slice(),
                to.rgba.as_slice(),
            )
        };
        let canvas = renderer.canvas(w, h)?;
        let picture = |bytes| Rgba {
            width: w,
            height: h,
            bytes,
        };
        let mut row = Vec::new();
        for t in MOMENTS {
            let crossing = recipe.at(t);
            renderer.draw(
                &canvas,
                &[Layer::Crossing {
                    crossing: &crossing,
                    outgoing: picture(from),
                    incoming: picture(to),
                }],
            )?;
            row.push(renderer.read(&canvas)?);
        }
        rows.push((w, h, row));
        println!("{id}");
    }
    let (w, h) = rows
        .first()
        .map(|(w, h, _)| (*w, *h))
        .ok_or("name a transition")?;
    let columns = u32::try_from(MOMENTS.len())?;
    let width = w * columns;
    let height = h * u32::try_from(rows.len())?;
    let mut sheet = Vec::with_capacity((width * height * 4) as usize);
    for (_, _, row) in &rows {
        for y in 0..h {
            for picture in row {
                let from = (y * w * 4) as usize;
                sheet.extend_from_slice(&picture[from..from + (w * 4) as usize]);
            }
        }
    }
    let mut encoder =
        cutlass_png::PngEncoder::open(&CodecParams::video(CodecId::Png, width, height))?;
    let time = FrameTime::new(0, 1, 1)?;
    let frame = CpuFrame::new(width, height, PixelFormat::Rgba8, sheet, time)?;
    let packets = encoder.push_frame(&FrameInput::Cpu(frame))?;
    let bytes: Vec<u8> = packets.into_iter().flat_map(|packet| packet.data).collect();
    std::fs::write(&out, bytes)?;
    println!("{width}x{height}: {out}");
    Ok(())
}
