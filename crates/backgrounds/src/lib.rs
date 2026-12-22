//! Canvas backgrounds drawn from numbers alone, as still pictures.
//!
//! Each background is one recipe, a [`CanvasPattern`]: which pattern draws
//! it, up to six colours, a few settings and a seed. Every pixel's colour
//! comes from its place and those numbers, so a recipe draws the same
//! picture at any size, with no image files. The presets the picker shows
//! are recipes too, read from `presets.json`.
//!
//! Patterns, by kind: 0 gradient, 1 pools of colour, 2 stripes, 3 gingham
//! and plaid, 4 argyle, 5 rays, 6 wave scales, 7 dots (polka, confetti,
//! bokeh, night sky), 8 paper, 9 scattered shapes, 10 foil, 11 blocks,
//! 12 halftone, 13 motifs (shapes, small drawings and characters set out by
//! a layout), 14 sky, 15 grid paper, 16 string lights.
//!
//! The drawing follows the lab's GPU shader step for step, with one sample
//! a pixel: shape edges are smoothed by their distance, not by drawing a
//! pixel several times. The random placement hashes a point, and one bit of
//! rounding in that point gives a different number, so the points are
//! rounded the way the GPU rounded them (fused multiply-adds, the constants
//! joined to the seed first); the presets then lay out as the lab drew them.

#![forbid(unsafe_code)]

mod color;
mod ctx;
mod lights;
mod math;
mod motifs;
mod patterns;
mod sdf;

use std::sync::OnceLock;

use cutlass_model::CanvasPattern;
use serde::Deserialize;

use crate::ctx::Ctx;
use crate::math::{Vec2, Vec3, clamp, hash21, v2};

/// One entry in the picker.
#[derive(Clone, Debug, PartialEq)]
pub struct Preset {
    pub name: String,
    pub group: String,
    pub pattern: CanvasPattern,
}

/// A preset as `presets.json` writes it.
#[derive(Deserialize)]
struct PresetEntry {
    name: String,
    group: String,
    kind: u32,
    colors: Vec<String>,
    a: [f64; 4],
    b: [f64; 2],
    grain: f64,
    seed: f64,
}

fn parse_presets(json: &str) -> Vec<Preset> {
    let Ok(entries) = serde_json::from_str::<Vec<PresetEntry>>(json) else {
        return Vec::new();
    };
    entries
        .into_iter()
        .map(|e| Preset {
            pattern: CanvasPattern {
                name: e.name.clone(),
                kind: e.kind,
                colors: e.colors,
                a: e.a,
                b: e.b,
                grain: e.grain,
                seed: e.seed,
                ..CanvasPattern::default()
            },
            name: e.name,
            group: e.group,
        })
        .collect()
}

/// Every preset, in picker order. Parsed once from presets.json.
pub fn presets() -> &'static [Preset] {
    static PRESETS: OnceLock<Vec<Preset>> = OnceLock::new();
    PRESETS.get_or_init(|| parse_presets(include_str!("../presets.json")))
}

fn shade(u: &Ctx, p: Vec2) -> Vec3 {
    match u.kind {
        0 => patterns::gradient(u, p),
        1 => patterns::mesh(u, p),
        2 => patterns::stripes(u, p),
        3 => patterns::plaid(u, p),
        4 => patterns::argyle(u, p),
        5 => patterns::rays(u, p),
        6 => patterns::scales(u, p),
        7 => patterns::dots(u, p),
        8 => patterns::paper(u, p),
        9 => patterns::shapes(u, p),
        10 => patterns::foil(u, p),
        11 => patterns::blocks(u, p),
        12 => patterns::halftone(u, p),
        13 => motifs::motifs(u, p),
        14 => patterns::sky(u, p),
        15 => patterns::grid(u, p),
        16 => lights::lights(u, p),
        _ => u.col(0),
    }
}

/// A 0..1 channel as a byte, rounded to nearest.
fn byte(v: f32) -> u8 {
    (clamp(v, 0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Fills one band of rows, starting at row `y0`.
fn draw_rows(u: &Ctx, y0: usize, width: usize, rows: &mut [u8]) {
    let res = v2(u.width, u.height);
    for (dy, row) in rows.chunks_exact_mut(width * 4).enumerate() {
        let y = (y0 + dy) as f32 + 0.5;
        for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let pos = v2(x as f32 + 0.5, y);
            let mut p = (pos - res * 0.5) / res.y;
            p.y = -p.y;
            let mut c = shade(u, p);
            c = c + (hash21(pos + u.seed) - 0.5) * u.b[3];
            *px = [byte(c.x), byte(c.y), byte(c.z), 255];
        }
    }
}

/// Rows a thread draws at a time; bands are dealt out in turn, so a
/// pattern busier at the top does not leave one thread with all the work.
const BAND_ROWS: usize = 8;

/// Draws `pattern` as opaque RGBA8 rows, `width * height * 4` bytes. A zero
/// size gives an empty Vec. Unknown kinds draw colour 0 (or black with no colours).
pub fn draw(pattern: &CanvasPattern, width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let Some(len) = w.checked_mul(h).and_then(|n| n.checked_mul(4)) else {
        return Vec::new();
    };
    if len == 0 {
        return Vec::new();
    }
    let u = Ctx::new(pattern, width, height);
    let mut out = vec![0u8; len];
    let band = w * 4 * BAND_ROWS;
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(h.div_ceil(BAND_ROWS));
    let mut lanes: Vec<Vec<(usize, &mut [u8])>> = (0..threads).map(|_| Vec::new()).collect();
    for (i, rows) in out.chunks_mut(band).enumerate() {
        if let Some(lane) = lanes.get_mut(i % threads.max(1)) {
            lane.push((i * BAND_ROWS, rows));
        }
    }
    if threads <= 1 {
        for (y0, rows) in lanes.into_iter().flatten() {
            draw_rows(&u, y0, w, rows);
        }
        return out;
    }
    std::thread::scope(|scope| {
        for lane in lanes {
            let u = &u;
            scope.spawn(move || {
                for (y0, rows) in lane {
                    draw_rows(u, y0, w, rows);
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests;
