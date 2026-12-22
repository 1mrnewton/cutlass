//! Draw a contact sheet of effect recipes: each recipe is a pair, its
//! preview scene as it is and then through the recipe at its poster
//! moment, so a change to a block can be judged by eye before and after.
//!
//! With no ids, the sheet holds every bundled recipe that uses one of the
//! blocks named in [`DEFAULT_BLOCKS`].
//!
//! ```sh
//! cargo run -p cutlass-render --release --example effect_sheet -- sheet.png
//! cargo run -p cutlass-render --release --example effect_sheet -- sheet.png glow soft-glow
//! cargo run -p cutlass-render --release --example effect_sheet -- sheet.png draft.json
//! ```
//!
//! `glow@0.8` draws a recipe 0.8 seconds in instead of at its poster, so a
//! row of moments shows how it moves, and `--tall` cuts each scene to an
//! upright 9:16 first.
//!
//! A name ending in `.json` is a recipe file read and checked as the app
//! reads one, so a recipe can be judged before it is bundled.

#![allow(clippy::print_stdout)]

use std::error::Error;
use std::path::PathBuf;

use cutlass_effects::{Block, PreviewScene, Recipe, bundled, preview_scene};
use cutlass_encode::{CodecId, CodecParams, CpuFrame, Encoder, FrameInput, FrameTime, PixelFormat};
use cutlass_model::Micros;
use cutlass_render::{Layer, Placement, Renderer, Rgba};

type Failure = Box<dyn Error>;

/// The blocks whose recipes the sheet holds when none are named.
const DEFAULT_BLOCKS: &[Block] = &[
    Block::Blur,
    Block::Glow,
    Block::Focus,
    Block::ZoomBlur,
    Block::MotionBlur,
];

/// Pixels between pictures.
const GAP: u32 = 4;
/// Recipes to a row of the sheet, each as a pair of pictures.
const PAIRS: usize = 3;

fn main() -> Result<(), Failure> {
    let mut args = std::env::args().skip(1);
    let out = args
        .next()
        .map(PathBuf::from)
        .ok_or("usage: effect_sheet <out.png> [recipe id ...]")?;
    let mut ids: Vec<String> = args.collect();
    let named = ids.len();
    ids.retain(|id| id != "--tall");
    let tall = ids.len() < named;
    // The moment asked for beside each name, in seconds.
    let mut moments: Vec<Option<f64>> = Vec::with_capacity(ids.len());
    for id in &mut ids {
        let split = id
            .split_once('@')
            .map(|(name, at)| (name.to_owned(), at.parse()));
        moments.push(match split {
            Some((name, at)) => {
                *id = name;
                Some(at?)
            }
            None => None,
        });
    }
    let recipes: Vec<Recipe> = if ids.is_empty() {
        bundled()
            .iter()
            .filter(|recipe| {
                recipe
                    .passes
                    .iter()
                    .any(|pass| DEFAULT_BLOCKS.contains(&pass.block))
            })
            .cloned()
            .collect()
    } else {
        ids.iter()
            .map(|id| -> Result<Recipe, Failure> {
                if id.ends_with(".json") {
                    return Ok(Recipe::read(&std::fs::read(id)?)?);
                }
                bundled()
                    .iter()
                    .find(|recipe| recipe.id == *id)
                    .cloned()
                    .ok_or_else(|| format!("no bundled recipe {id}").into())
            })
            .collect::<Result<_, _>>()?
    };
    let renderer = Renderer::headless()?;
    let mut rows = Vec::with_capacity(recipes.len());
    for (index, recipe) in recipes.iter().enumerate() {
        let scene = preview_scene(recipe.preview_scene()).ok_or("a recipe names no scene")?;
        let (width, height, bytes) = if tall {
            upright(scene)
        } else {
            (scene.width, scene.height, scene.rgba.clone())
        };
        let canvas = renderer.canvas(width, height)?;
        let time = moments.get(index).copied().flatten().map_or_else(
            || recipe.poster_time(),
            |at| Micros((at * 1_000_000.0) as i64),
        );
        let steps = recipe.steps_at(time);
        let picture = Rgba {
            width,
            height,
            bytes: &bytes,
        };
        renderer.draw(
            &canvas,
            &[
                Layer::Rgba(picture, Placement::canvas(width, height)),
                Layer::Effect(&steps, None),
            ],
        )?;
        rows.push((width, height, bytes, renderer.read(&canvas)?));
        println!("{}", recipe.id);
    }
    // Every pair takes the largest scene's cell, PAIRS to a row.
    let cell_w = rows.iter().map(|(w, ..)| w * 2 + GAP).max().unwrap_or(1) + GAP * 2;
    let cell_h = rows.iter().map(|(_, h, ..)| *h).max().unwrap_or(1) + GAP;
    let lines = u32::try_from(rows.len().div_ceil(PAIRS))?;
    let width = cell_w * u32::try_from(PAIRS.min(rows.len().max(1)))?;
    let height = (cell_h * lines).max(1);
    let mut sheet = vec![32u8; (width * height * 4) as usize];
    for (index, (w, h, before, after)) in rows.iter().enumerate() {
        let column = u32::try_from(index % PAIRS)?;
        let line = u32::try_from(index / PAIRS)?;
        let (left, top) = (column * cell_w, line * cell_h);
        for (x, picture) in [(left, before), (left + w + GAP, after)] {
            for y in 0..*h {
                let from = (y * w * 4) as usize;
                let to = (((top + y) * width + x) * 4) as usize;
                sheet[to..to + (w * 4) as usize]
                    .copy_from_slice(&picture[from..from + (w * 4) as usize]);
            }
        }
    }
    std::fs::write(&out, png(width, height, sheet)?)?;
    println!(
        "{} recipes, {width}x{height}: {}",
        rows.len(),
        out.display()
    );
    Ok(())
}

/// The middle of `scene` cut to 9:16.
fn upright(scene: &PreviewScene) -> (u32, u32, Vec<u8>) {
    let width = (scene.height * 9 / 16).clamp(1, scene.width);
    let left = (scene.width - width) / 2;
    let bytes = (0..scene.height)
        .flat_map(|y| {
            let from = ((y * scene.width + left) * 4) as usize;
            scene.rgba[from..from + (width * 4) as usize]
                .iter()
                .copied()
        })
        .collect();
    (width, scene.height, bytes)
}

fn png(width: u32, height: u32, rgba: Vec<u8>) -> Result<Vec<u8>, Failure> {
    let mut encoder =
        cutlass_png::PngEncoder::open(&CodecParams::video(CodecId::Png, width, height))?;
    let time = FrameTime::new(0, 1, 1)?;
    let frame = CpuFrame::new(width, height, PixelFormat::Rgba8, rgba, time)?;
    let packets = encoder.push_frame(&FrameInput::Cpu(frame))?;
    Ok(packets.into_iter().flat_map(|packet| packet.data).collect())
}
