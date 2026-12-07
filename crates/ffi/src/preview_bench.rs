//! A bench of drawing effect cards live on this device's GPU, in place of
//! the preview videos the phone picker loops: what the first still of every
//! effect costs, what a still costs once the GPU is warm, and what keeping a
//! grid of tiles playing at the preview rate costs. Each picture is read
//! back, as a phone tile showing it would need.

use std::fmt::Write as _;
use std::time::Instant;

use cutlass_effects::{PREVIEW_RATE, Recipe, bundled, preview_scene, preview_subject};
use cutlass_model::Micros;
use cutlass_render::{CardScene, Renderer, draw_effect_card, middle_square};

/// A phone tile's side, as the preview videos are written.
const SIDE: u32 = 192;
/// Seconds each grid plays for.
const PLAY_SECONDS: u32 = 3;
/// How many tiles play at once in each grid run.
const GRIDS: [usize; 5] = [1, 4, 8, 12, 20];

struct Tile<'a> {
    recipe: &'a Recipe,
    rgba: Vec<u8>,
    subject: Option<Vec<u8>>,
}

impl Tile<'_> {
    fn scene(&self) -> CardScene<'_> {
        CardScene {
            width: SIDE,
            height: SIDE,
            rgba: &self.rgba,
            subject: self.subject.as_deref(),
        }
    }
}

fn tiles() -> Vec<Tile<'static>> {
    bundled()
        .iter()
        .filter_map(|recipe| {
            let name = recipe.preview_scene();
            let scene = preview_scene(name)?;
            let rgba = middle_square(scene.width, scene.height, &scene.rgba, SIDE)?;
            let subject = match preview_subject(name) {
                Some(subject) if recipe.reads_subject() => {
                    Some(middle_square(scene.width, scene.height, subject, SIDE)?)
                }
                _ => None,
            };
            Some(Tile {
                recipe,
                rgba,
                subject,
            })
        })
        .collect()
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// The value `fraction` of the way up `sorted`.
fn at(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn spread(label: &str, times: &[f64], out: &mut String) {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    let total: f64 = sorted.iter().sum();
    let _ = writeln!(
        out,
        "PREVIEWBENCH {label}: n {} total {total:.0} ms, median {:.2} ms, p95 {:.2} ms, max {:.2} ms",
        sorted.len(),
        at(&sorted, 0.5),
        at(&sorted, 0.95),
        at(&sorted, 1.0),
    );
}

/// Draw every bundled effect's card on this device's GPU and play grids of
/// them, and say what it cost, one `PREVIEWBENCH` line each. It draws on the
/// calling thread and waits for the GPU, so call it off the main thread.
#[must_use]
pub fn bench_live_previews() -> String {
    let mut out = String::new();
    let opened = Instant::now();
    let renderer = match crate::gpu::renderer() {
        Ok(renderer) => renderer,
        Err(error) => return format!("PREVIEWBENCH no GPU: {error}"),
    };
    let _ = writeln!(out, "PREVIEWBENCH gpu open: {:.0} ms", ms(opened));
    let prepared = Instant::now();
    let tiles = tiles();
    let _ = writeln!(
        out,
        "PREVIEWBENCH scenes: {} of {} effects, {SIDE}x{SIDE}, cut in {:.0} ms",
        tiles.len(),
        bundled().len(),
        ms(prepared)
    );
    if let Err(error) = run(&renderer, &tiles, &mut out) {
        let _ = writeln!(out, "PREVIEWBENCH failed: {error}");
    }
    out
}

fn run(renderer: &Renderer, tiles: &[Tile<'_>], out: &mut String) -> Result<(), String> {
    let canvas = renderer
        .canvas(SIDE, SIDE)
        .map_err(|error| error.to_string())?;
    let still = |tile: &Tile<'_>| -> Result<(f64, f64), String> {
        let started = Instant::now();
        draw_effect_card(
            renderer,
            &canvas,
            tile.recipe,
            tile.scene(),
            tile.recipe.poster_time(),
        )
        .map_err(|error| format!("{}: {error}", tile.recipe.id))?;
        let drawn = ms(started);
        renderer
            .read(&canvas)
            .map_err(|error| format!("{}: {error}", tile.recipe.id))?;
        Ok((drawn, ms(started)))
    };

    // The first still of each effect builds its blocks' pipelines.
    let cold_started = Instant::now();
    let mut cold = Vec::with_capacity(tiles.len());
    for tile in tiles {
        cold.push(still(tile)?.1);
    }
    let _ = writeln!(
        out,
        "PREVIEWBENCH first stills, every effect: {:.0} ms",
        ms(cold_started)
    );
    spread("first still each", &cold, out);

    let mut warm = Vec::with_capacity(tiles.len());
    let mut submit = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let (drawn, whole) = still(tile)?;
        submit.push(drawn);
        warm.push(whole);
    }
    spread("warm still (draw + read)", &warm, out);
    spread("warm still, draw call alone", &submit, out);

    let mut order: Vec<usize> = (0..tiles.len()).collect();
    order.sort_by(|a, b| warm[*b].total_cmp(&warm[*a]));
    let slowest: Vec<String> = order
        .iter()
        .take(8)
        .map(|index| format!("{} {:.2}", tiles[*index].recipe.id, warm[*index]))
        .collect();
    let _ = writeln!(
        out,
        "PREVIEWBENCH slowest stills (ms): {}",
        slowest.join(", ")
    );

    // A grid playing: each tick draws every tile at the next step, as tiles
    // on screen would at the preview rate.
    let canvases = (0..GRIDS[GRIDS.len() - 1])
        .map(|_| renderer.canvas(SIDE, SIDE))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    let ticks = PREVIEW_RATE * PLAY_SECONDS;
    let tick_budget = 1000.0 / f64::from(PREVIEW_RATE);
    for (label, picked) in [
        ("shelf order", (0..tiles.len()).collect::<Vec<_>>()),
        ("slowest first", order.clone()),
    ] {
        for count in GRIDS {
            let grid: Vec<&Tile<'_>> = picked.iter().take(count).map(|i| &tiles[*i]).collect();
            let mut per_tick = Vec::with_capacity(ticks as usize);
            let mut draw_part = Vec::with_capacity(ticks as usize);
            for tick in 0..ticks {
                let time = Micros(i64::from(tick) * 1_000_000 / i64::from(PREVIEW_RATE));
                let started = Instant::now();
                for (tile, canvas) in grid.iter().zip(&canvases) {
                    draw_effect_card(renderer, canvas, tile.recipe, tile.scene(), time)
                        .map_err(|error| error.to_string())?;
                }
                draw_part.push(ms(started));
                let shown: Vec<_> = canvases.iter().take(grid.len()).collect();
                renderer
                    .read_all(&shown)
                    .map_err(|error| error.to_string())?;
                per_tick.push(ms(started));
            }
            let mean = per_tick.iter().sum::<f64>() / per_tick.len() as f64;
            let mut sorted = per_tick.clone();
            sorted.sort_by(f64::total_cmp);
            let _ = writeln!(
                out,
                "PREVIEWBENCH grid {count:>2} tiles, {label}: tick mean {mean:.2} ms (drawing {:.2}), p95 {:.2} ms, busy {:.1}% of each {tick_budget:.0} ms step",
                draw_part.iter().sum::<f64>() / draw_part.len() as f64,
                at(&sorted, 0.95),
                mean / tick_budget * 100.0,
            );
        }
    }
    Ok(())
}
