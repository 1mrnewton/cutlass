//! A bench of drawing effect cards live on this device's GPU, as the phone
//! picker's tiles do: what the first still of every
//! effect costs, what a still costs once the GPU is warm, and what keeping a
//! grid of tiles playing at the preview rate costs. Each picture is read
//! back, as a phone tile showing it would need.

use std::fmt::Write as _;
use std::time::Instant;

use cutlass_effects::{PREVIEW_RATE, Recipe, bundled, preview_scene, preview_subject};
use cutlass_model::Micros;
use cutlass_render::{
    Canvas, CardScene, Picture, Pixels, Renderer, Rgba, draw_effect_card, middle_square,
};

/// A phone tile's side, as `draw_tiles` draws it.
const SIDE: u32 = 192;
/// Seconds each grid plays for.
const PLAY_SECONDS: u32 = 3;
/// How many tiles play at once in each grid run.
const GRIDS: [usize; 5] = [1, 4, 8, 12, 20];

struct Tile<'a> {
    recipe: &'a Recipe,
    picture: Picture,
    subject: Option<Picture>,
}

impl Tile<'_> {
    fn scene(&self) -> CardScene<'_> {
        CardScene {
            picture: Pixels::Kept(&self.picture),
            subject: self.subject.as_ref().map(Pixels::Kept),
        }
    }
}

/// Every bundled effect's scene cut to a tile and kept on the GPU, as the
/// phone's tiles keep theirs.
fn tiles(renderer: &Renderer) -> Vec<Tile<'static>> {
    let keep = |bytes: &[u8]| {
        renderer
            .picture(&Rgba {
                width: SIDE,
                height: SIDE,
                bytes,
            })
            .ok()
    };
    bundled()
        .iter()
        .filter_map(|recipe| {
            let name = recipe.preview_scene();
            let scene = preview_scene(name)?;
            let picture = keep(&middle_square(
                scene.width,
                scene.height,
                &scene.rgba,
                SIDE,
            )?)?;
            let subject = match preview_subject(name) {
                Some(subject) if recipe.reads_subject() => Some(keep(&middle_square(
                    scene.width,
                    scene.height,
                    subject,
                    SIDE,
                )?)?),
                _ => None,
            };
            Some(Tile {
                recipe,
                picture,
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
    let tiles = tiles(&renderer);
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
        renderer
            .batch(|batch| {
                draw_effect_card(
                    batch,
                    &canvas,
                    tile.recipe,
                    tile.scene(),
                    tile.recipe.poster_time(),
                )
            })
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
    let tick_budget = 1000.0 / f64::from(PREVIEW_RATE);
    let report = |out: &mut String, what: String, played: Played| {
        let _ = writeln!(
            out,
            "PREVIEWBENCH {what}: tick mean {:.2} ms (drawing {:.2}), p95 {:.2} ms, busy {:.1}% of each {tick_budget:.0} ms step",
            played.mean,
            played.drawing,
            played.p95,
            played.mean / tick_budget * 100.0,
        );
    };
    // How many tiles go to the GPU in one list of commands: one by one,
    // a few, or all at once.
    let shelf: Vec<&Tile<'_>> = tiles.iter().take(12).collect();
    for chunk in [1, 2, 4, 12] {
        let played = play(renderer, &shelf, &canvases, chunk)?;
        report(out, format!("12 tiles in batches of {chunk:>2}"), played);
    }
    for (label, picked) in [
        ("shelf order", (0..tiles.len()).collect::<Vec<_>>()),
        ("slowest first", order.clone()),
    ] {
        for count in GRIDS {
            let grid: Vec<&Tile<'_>> = picked.iter().take(count).map(|i| &tiles[*i]).collect();
            let played = play(renderer, &grid, &canvases, crate::tile::CHUNK)?;
            report(out, format!("grid {count:>2} tiles, {label}"), played);
        }
    }
    Ok(())
}

/// What playing a grid cost a tick, in milliseconds.
struct Played {
    mean: f64,
    drawing: f64,
    p95: f64,
}

/// Play `grid` for [`PLAY_SECONDS`] at the preview rate, `chunk` tiles to
/// a batch, reading every tile back each tick.
fn play(
    renderer: &Renderer,
    grid: &[&Tile<'_>],
    canvases: &[Canvas],
    chunk: usize,
) -> Result<Played, String> {
    let ticks = PREVIEW_RATE * PLAY_SECONDS;
    let mut per_tick = Vec::with_capacity(ticks as usize);
    let mut drawing = 0.0;
    for tick in 0..ticks {
        let time = Micros(i64::from(tick) * 1_000_000 / i64::from(PREVIEW_RATE));
        let started = Instant::now();
        for (tiles, canvases) in grid.chunks(chunk).zip(canvases.chunks(chunk)) {
            renderer
                .batch(|batch| {
                    for (tile, canvas) in tiles.iter().zip(canvases) {
                        draw_effect_card(batch, canvas, tile.recipe, tile.scene(), time)?;
                    }
                    Ok(())
                })
                .map_err(|error| error.to_string())?;
        }
        drawing += ms(started);
        let shown: Vec<_> = canvases.iter().take(grid.len()).collect();
        renderer
            .read_all(&shown)
            .map_err(|error| error.to_string())?;
        per_tick.push(ms(started));
    }
    let mut sorted = per_tick.clone();
    sorted.sort_by(f64::total_cmp);
    Ok(Played {
        mean: per_tick.iter().sum::<f64>() / per_tick.len() as f64,
        drawing: drawing / f64::from(ticks),
        p95: at(&sorted, 0.95),
    })
}
