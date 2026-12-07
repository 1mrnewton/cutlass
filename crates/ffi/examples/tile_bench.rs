//! Time the phone picker's tile drawing on this machine: twelve effect
//! tiles drawn and read back again and again, as a picker's clock asks.
//! Run it under a profiler to see where a tile's draw goes.
//!
//! cargo run -p cutlass-ffi --release --example tile_bench -- [ticks] [tiles]

#![allow(clippy::print_stdout)]

use std::time::Instant;

use cutlass_ffi::{Micros, draw_tiles, warm_tiles};

fn main() {
    let mut args = std::env::args().skip(1);
    let ticks: i64 = args.next().and_then(|a| a.parse().ok()).unwrap_or(600);
    let count: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(12);
    warm_tiles();
    let ids: Vec<String> = cutlass_effects::bundled()
        .iter()
        .take(count)
        .map(|recipe| recipe.effect_id())
        .collect();
    let started = Instant::now();
    for tick in 0..ticks {
        let tiles = draw_tiles(&ids, Micros(tick * 83_333));
        assert!(tiles.iter().all(|tile| !tile.is_empty()));
    }
    let each = started.elapsed().as_secs_f64() * 1000.0 / ticks as f64;
    println!(
        "{count} tiles: {each:.2} ms a tick, {:.3} ms a tile",
        each / count as f64
    );
}
