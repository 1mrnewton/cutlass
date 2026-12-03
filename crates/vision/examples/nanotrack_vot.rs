//! Runs [`BoxTracker`] (NanoTrack V3 on cutlass-ml) over a VOT dataset and
//! writes a box a frame, `x,y,w,h,score`, for `cutlass-motion`'s `vot` example to score with
//! `--boxes`, as `scripts/nanotrack_reference.py` does for onnxruntime.
//!
//! ```sh
//! cargo run -p cutlass-vision --release --example nanotrack_vot -- \
//!     ../local-files/models/track ~/dev/cutlass/track-bench/vot2018 OUT [--only a,b]
//! cargo run -p cutlass-motion --release --example vot -- \
//!     ~/dev/cutlass/track-bench/vot2018 --boxes OUT
//! ```
//!
//! Each sequence starts on the upright box around its first annotation.
//! Sequences run side by side, each on one thread.

#![allow(clippy::print_stdout)]

use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cutlass_jpeg::{ColorModel, Tables, decode_image};
use cutlass_vision::{BoxTracker, Boxed, Frame, NanoTrack};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [models, data, out, rest @ ..] = args.as_slice() else {
        return Err("usage: nanotrack_vot MODELS DATA OUT [--only a,b]".into());
    };
    let only: Vec<&str> = match rest {
        [flag, list] if flag == "--only" => list.split(',').collect(),
        [] => Vec::new(),
        _ => return Err("unknown arguments".into()),
    };
    let (data, out) = (PathBuf::from(data), PathBuf::from(out));
    std::fs::create_dir_all(&out)?;
    let net = Arc::new(NanoTrack::load(Path::new(models))?);
    let names: Vec<String> = std::fs::read_to_string(data.join("list.txt"))?
        .split_whitespace()
        .filter(|name| only.is_empty() || only.contains(name))
        .map(str::to_owned)
        .collect();

    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    let totals = Mutex::new((Duration::ZERO, 0usize));
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(names.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(name) = names.get(index) else { break };
                    match run(&net, &data.join(name), &out.join(format!("{name}.txt"))) {
                        Ok((spent, frames)) => {
                            if let Ok(mut totals) = totals.lock() {
                                totals.0 += spent;
                                totals.1 += frames;
                            }
                        }
                        Err(error) => {
                            if let Ok(mut failures) = failures.lock() {
                                failures.push(format!("{name}: {error}"));
                            }
                        }
                    }
                }
            });
        }
    });
    let failures = failures.into_inner().map_err(|_| "a worker panicked")?;
    if !failures.is_empty() {
        return Err(failures.join("\n").into());
    }
    let (spent, frames) = totals.into_inner().map_err(|_| "a worker panicked")?;
    println!(
        "{} sequences, {frames} frames, {:.2} ms a frame (tracking only, {workers} sequences at once)",
        names.len(),
        spent.as_secs_f64() * 1000.0 / frames.max(1) as f64
    );
    Ok(())
}

fn rgb(path: &Path) -> Result<(Vec<u8>, usize, usize), Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let image = decode_image(&bytes, &mut Tables::new())
        .map_err(|e| format!("{}: {e:?}", path.display()))?
        .image;
    let mut pixels = image
        .to_rgb()
        .map_err(|e| format!("{}: {e:?}", path.display()))?;
    if image.color == ColorModel::Gray {
        pixels = pixels.iter().flat_map(|&v| [v, v, v]).collect();
    }
    Ok((pixels, image.width as usize, image.height as usize))
}

/// The upright box around a ground-truth line's polygon or box.
fn upright(line: &str) -> Option<Boxed> {
    let values: Vec<f64> = line
        .split([',', ' ', '\t'])
        .filter(|v| !v.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()
        .ok()?;
    if let &[x, y, width, height] = values.as_slice() {
        return Some(Boxed {
            x,
            y,
            width,
            height,
        });
    }
    let xs = values.iter().step_by(2);
    let ys = values.iter().skip(1).step_by(2);
    let (l, r) = xs.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, r), &v| {
        (l.min(v), r.max(v))
    });
    let (t, b) = ys.fold((f64::INFINITY, f64::NEG_INFINITY), |(t, b), &v| {
        (t.min(v), b.max(v))
    });
    Some(Boxed {
        x: l,
        y: t,
        width: r - l,
        height: b - t,
    })
}

fn run(
    net: &Arc<NanoTrack>,
    folder: &Path,
    out: &Path,
) -> Result<(Duration, usize), Box<dyn Error>> {
    let truth = std::fs::read_to_string(folder.join("groundtruth.txt"))?;
    let first = truth
        .lines()
        .next()
        .and_then(upright)
        .ok_or("no first box")?;
    let mut frames: Vec<PathBuf> = std::fs::read_dir(folder.join("color"))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "jpg"))
        .collect();
    frames.sort();
    frames.truncate(truth.lines().count());

    let mut lines = String::new();
    let mut spent = Duration::ZERO;
    let (pixels, width, height) = rgb(&frames[0])?;
    let frame = Frame {
        width,
        height,
        rgb: &pixels,
    };
    let clock = Instant::now();
    let mut tracker = BoxTracker::start(Arc::clone(net), &frame, first)?;
    spent += clock.elapsed();
    let write = |lines: &mut String, b: Boxed, score: f64| {
        let _ = writeln!(
            lines,
            "{:.3},{:.3},{:.3},{:.3},{score:.4}",
            b.x, b.y, b.width, b.height
        );
    };
    write(&mut lines, first, 1.0);
    for path in &frames[1..] {
        let (pixels, width, height) = rgb(path)?;
        let frame = Frame {
            width,
            height,
            rgb: &pixels,
        };
        let clock = Instant::now();
        let (found, score) = tracker.step(&frame)?;
        spent += clock.elapsed();
        write(&mut lines, found, score);
    }
    std::fs::write(out, lines)?;
    Ok((spent, frames.len()))
}
