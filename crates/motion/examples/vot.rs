//! Score the tracker on a VOT challenge dataset, to see where it fails and
//! to compare a changed tracker against today's.
//!
//! Fetch the frames first (they stay outside the repository):
//!
//! ```sh
//! python3 scripts/vot_fetch.py ~/dev/cutlass/track-bench/vot2018
//! cargo run -p cutlass-motion --release --example vot -- ~/dev/cutlass/track-bench/vot2018
//! cargo run -p cutlass-motion --release --example vot -- DIR --mode plane --only bolt1,ball2
//! cargo run -p cutlass-motion --release --example vot -- DIR --save today.tsv
//! cargo run -p cutlass-motion --release --example vot -- DIR --against today.tsv
//! cargo run -p cutlass-motion --release --example vot -- DIR --only book --trace
//! cargo run -p cutlass-motion --release --example vot -- DIR --still
//! cargo run -p cutlass-motion --release --example vot -- DIR --boxes OUT
//! cargo run -p cutlass-motion --release --example vot -- DIR --guide OUT
//! ```
//!
//! Each sequence is tracked once, forward from its first frame, started on
//! the first frame's annotated polygon and never restarted: a target lost is
//! lost for the rest of the sequence, as it is for someone tracking a clip.
//! Each frame scores the overlap (area of intersection over area of union)
//! of the upright box around the tracked corners and the upright box around
//! the annotated polygon, in the frame's pixels, as one-pass benchmarks
//! (OTB, GOT-10k, LaSOT) score; a hidden or lost frame scores 0. VOT 2016–19
//! polygons are boxes fitted at a turn that jitters from frame to frame (the
//! sheep's turns 45° then 10° while it stands still), so overlapping them
//! as drawn caps a perfect track near 0.66; `--turned` scores them that way
//! anyway. Frames without an annotation are left out. `--still` scores a
//! box that never moves from the first frame, the floor any tracker should
//! beat. `--boxes OUT` scores another tracker's answers instead, read
//! from `OUT/<sequence>.txt`, one `x,y,w,h` line per frame in frame pixels
//! (as `scripts/nanotrack_reference.py` writes them). `--guide OUT` runs
//! the point tracker steered by such boxes, with a confidence as a fifth
//! value (as the vision crate's `nanotrack_vot` example writes them).
//!
//! Per sequence: the mean overlap, the share of frames over half overlap,
//! the first frame the overlap reaches 0 (the target was dropped), and the
//! frames reported hidden and lost. Over all: the mean of those, the
//! success area (the share of frames over each overlap from 0 to 1, in
//! twenty-one steps, averaged), and the mean overlap on frames tagged with
//! each of VOT's attributes. Frames are decoded by `cutlass-jpeg` and
//! turned grey and small exactly as tracking in the app does.

#![allow(clippy::print_stdout)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cutlass_jpeg::{ColorModel, Tables, decode_image};
use cutlass_motion::{Gray, Guide, Guided, Mode, Quad, Step, Tracker};

/// VOT's per-frame attribute files, in the order the summary lists them.
const ATTRIBUTES: [&str; 5] = [
    "occlusion",
    "camera_motion",
    "motion_change",
    "size_change",
    "illum_change",
];

/// Overlap thresholds the success area averages over.
const STEPS: usize = 21;

type Polygon = Vec<(f64, f64)>;

struct Options {
    root: PathBuf,
    mode: Mode,
    only: Vec<String>,
    save: Option<PathBuf>,
    against: Option<PathBuf>,
    trace: bool,
    turned: bool,
    still: bool,
    boxes: Option<PathBuf>,
    guide: Option<PathBuf>,
}

/// One sequence's frames and annotation.
struct Sequence {
    name: String,
    frames: Vec<PathBuf>,
    truth: Vec<Option<Polygon>>,
    tags: BTreeMap<&'static str, Vec<bool>>,
}

/// What tracking one sequence gave.
struct Scored {
    name: String,
    /// The overlap on each annotated frame after the first, with its frame
    /// number.
    overlaps: Vec<(usize, f64)>,
    /// Why tracking could not start, when it could not.
    refused: Option<String>,
    first_drop: Option<usize>,
    hidden: usize,
    lost: usize,
    tracking: Duration,
    tags: BTreeMap<&'static str, Vec<bool>>,
    /// Each frame's step, overlap and middles, for `--trace`.
    trace: String,
}

impl Scored {
    fn mean(&self) -> f64 {
        mean(self.overlaps.iter().map(|&(_, o)| o))
    }

    fn over_half(&self) -> f64 {
        mean(
            self.overlaps
                .iter()
                .map(|&(_, o)| f64::from(u8::from(o > 0.5))),
        )
    }

    fn frames(&self) -> usize {
        self.overlaps.len() + 1
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = parse(std::env::args().skip(1))?;
    let mut names = sequence_names(&options.root)?;
    if !options.only.is_empty() {
        names.retain(|name| options.only.contains(name));
    }
    if names.is_empty() {
        return Err("no sequences to score".into());
    }

    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(name) = names.get(index) else { break };
                    let scored = load(&options.root, name)
                        .and_then(|sequence| score(&sequence, &options))
                        .map_err(|error| error.to_string());
                    if let Ok(mut results) = results.lock() {
                        results.push((index, name.clone(), scored));
                    }
                }
            });
        }
    });
    let mut results = results.into_inner().map_err(|_| "a worker panicked")?;
    results.sort_by_key(|(index, ..)| *index);
    let mut scored = Vec::new();
    for (_, name, result) in results {
        scored.push(result.map_err(|error| format!("{name}: {error}"))?);
    }

    let before = match &options.against {
        Some(path) => read_saved(path)?,
        None => BTreeMap::new(),
    };
    if options.trace {
        for s in &scored {
            println!("{}\n{}", s.name, s.trace);
        }
    }
    print!("{}", report(&scored, &before, options.mode));
    if let Some(path) = &options.save {
        std::fs::write(path, saved(&scored))?;
        println!("\nSaved to {}", path.display());
    }
    Ok(())
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options, Box<dyn Error>> {
    let mut root = None;
    let mut mode = Mode::Object;
    let mut only = Vec::new();
    let mut save = None;
    let mut against = None;
    let mut trace = false;
    let mut turned = false;
    let mut still = false;
    let mut boxes = None;
    let mut guide = None;
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--mode" => {
                mode = match value()?.as_str() {
                    "object" => Mode::Object,
                    "plane" => Mode::Plane,
                    other => return Err(format!("--mode is object or plane, not {other}").into()),
                }
            }
            "--only" => only = value()?.split(',').map(str::to_owned).collect(),
            "--save" => save = Some(PathBuf::from(value()?)),
            "--against" => against = Some(PathBuf::from(value()?)),
            "--trace" => trace = true,
            "--turned" => turned = true,
            "--still" => still = true,
            "--boxes" => boxes = Some(PathBuf::from(value()?)),
            "--guide" => guide = Some(PathBuf::from(value()?)),
            _ if root.is_none() && !arg.starts_with("--") => root = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    Ok(Options {
        root: root.ok_or("give the dataset folder")?,
        mode,
        only,
        save,
        against,
        trace,
        turned,
        still,
        boxes,
        guide,
    })
}

/// The sequences in `list.txt`, or every folder with a `groundtruth.txt`.
fn sequence_names(root: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    if let Ok(list) = std::fs::read_to_string(root.join("list.txt")) {
        return Ok(list
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect());
    }
    let mut names = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let path = entry?.path();
        if path.join("groundtruth.txt").is_file()
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
        {
            names.push(name.to_owned());
        }
    }
    names.sort();
    Ok(names)
}

fn load(root: &Path, name: &str) -> Result<Sequence, Box<dyn Error>> {
    let folder = root.join(name);
    let truth: Vec<Option<Polygon>> = std::fs::read_to_string(folder.join("groundtruth.txt"))?
        .lines()
        .map(polygon)
        .collect();
    let mut frames: Vec<PathBuf> = std::fs::read_dir(folder.join("color"))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg"))
        })
        .collect();
    frames.sort();
    if frames.len() < truth.len() {
        return Err(format!("{} frames for {} annotations", frames.len(), truth.len()).into());
    }
    frames.truncate(truth.len());
    let mut tags = BTreeMap::new();
    for attribute in ATTRIBUTES {
        if let Ok(text) = std::fs::read_to_string(folder.join(format!("{attribute}.tag"))) {
            tags.insert(attribute, text.lines().map(|l| l.trim() == "1").collect());
        }
    }
    Ok(Sequence {
        name: name.to_owned(),
        frames,
        truth,
        tags,
    })
}

/// A ground-truth line: a polygon `x1,y1,x2,y2,...` or a box `x,y,w,h`.
fn polygon(line: &str) -> Option<Polygon> {
    let values: Vec<f64> = line
        .split([',', ' ', '\t'])
        .filter(|v| !v.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()
        .ok()?;
    if values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let shape: Polygon = match values.as_slice() {
        &[x, y, w, h] | &[x, y, w, h, _] => vec![(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        v if v.len() >= 6 && v.len() % 2 == 0 => {
            v.as_chunks::<2>().0.iter().map(|&[x, y]| (x, y)).collect()
        }
        _ => return None,
    };
    (area(&shape) > 0.0).then_some(shape)
}

fn gray(path: &Path) -> Result<(Gray, u32, u32), Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let image = decode_image(&bytes, &mut Tables::new())
        .map_err(|e| format!("{}: {e:?}", path.display()))?
        .image;
    let mut rgb = image
        .to_rgb()
        .map_err(|e| format!("{}: {e:?}", path.display()))?;
    if image.color == ColorModel::Gray {
        rgb = rgb.iter().flat_map(|&v| [v, v, v]).collect();
    }
    Ok((
        Gray::from_rgb(image.width, image.height, &rgb)?,
        image.width,
        image.height,
    ))
}

fn score(sequence: &Sequence, options: &Options) -> Result<Scored, Box<dyn Error>> {
    if let Some(folder) = &options.boxes {
        return score_boxes(sequence, folder, options.turned);
    }
    let (mode, turned) = (options.mode, options.turned);
    let mut scored = Scored {
        name: sequence.name.clone(),
        overlaps: Vec::new(),
        refused: None,
        first_drop: None,
        hidden: 0,
        lost: 0,
        tracking: Duration::ZERO,
        tags: sequence.tags.clone(),
        trace: String::new(),
    };
    let Some(Some(start)) = sequence.truth.first() else {
        scored.refused = Some("the first frame has no annotation".into());
        return Ok(scored);
    };
    let (first, width, height) = gray(&sequence.frames[0])?;
    let (w, h) = (f64::from(width), f64::from(height));
    let target = Quad(four_corners(start).map(|(x, y)| (x / w, y / h)));
    let clock = Instant::now();
    let guides = match &options.guide {
        Some(folder) => Some(read_guides(folder, &sequence.name, w, h)?),
        None => None,
    };
    let started = if guides.is_some() {
        Guided::start(&first, target, mode).map(Either::Guided)
    } else {
        Tracker::start(&first, target, mode).map(Either::Points)
    };
    let mut tracker = match started {
        Ok(tracker) => tracker,
        Err(error) => {
            scored.refused = Some(error.to_string());
            // Every annotated frame after the first scores 0.
            scored.overlaps = (1..sequence.truth.len())
                .filter(|&k| sequence.truth[k].is_some())
                .map(|k| (k, 0.0))
                .collect();
            scored.first_drop = scored.overlaps.first().map(|&(k, _)| k);
            return Ok(scored);
        }
    };
    scored.tracking += clock.elapsed();

    for (k, (path, truth)) in sequence
        .frames
        .iter()
        .zip(&sequence.truth)
        .enumerate()
        .skip(1)
    {
        let (frame, ..) = gray(path)?;
        let clock = Instant::now();
        let step = if options.still {
            Step::Tracked {
                quad: target,
                confidence: 1.0,
            }
        } else {
            match &mut tracker {
                Either::Points(points) => points.step(&frame)?,
                Either::Guided(guided) => {
                    let guide = guides.as_ref().and_then(|g| g.get(k).copied().flatten());
                    guided.step(&frame, guide)?
                }
            }
        };
        scored.tracking += clock.elapsed();
        let tracked = match step {
            Step::Tracked { quad, .. } => Some(quad.0.map(|(x, y)| (x * w, y * h)).to_vec()),
            Step::Hidden => {
                scored.hidden += 1;
                None
            }
            Step::Lost => {
                scored.lost += 1;
                None
            }
        };
        let Some(truth) = truth else { continue };
        let overlap = tracked.as_deref().map_or(0.0, |quad| {
            if turned {
                overlap(quad, truth)
            } else {
                overlap(&upright(quad), &upright(truth))
            }
        });
        if overlap <= 0.0 && scored.first_drop.is_none() {
            scored.first_drop = Some(k);
        }
        let _ = writeln!(
            scored.trace,
            "{k:>5} {:<8} {overlap:.3}  tracked {}  truth {}",
            match step {
                Step::Tracked { confidence, .. } => format!("{confidence:.2}"),
                Step::Hidden => "hidden".into(),
                Step::Lost => "lost".into(),
            },
            tracked.as_deref().map_or("-".into(), middle),
            middle(truth)
        );
        scored.overlaps.push((k, overlap));
    }
    Ok(scored)
}

/// The upright box around a shape.
fn upright(shape: &[(f64, f64)]) -> Polygon {
    let (l, t, r, b) = bounds(shape);
    vec![(l, t), (r, t), (r, b), (l, b)]
}

fn bounds(shape: &[(f64, f64)]) -> (f64, f64, f64, f64) {
    shape.iter().fold(
        (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ),
        |(l, t, r, b), &(x, y)| (l.min(x), t.min(y), r.max(x), b.max(y)),
    )
}

enum Either {
    Points(Tracker),
    Guided(Guided),
}

/// A box tracker's answers, `x,y,w,h,score` a frame in pixels, as guides in
/// unit coordinates of a `w` by `h` frame.
fn read_guides(
    folder: &Path,
    name: &str,
    w: f64,
    h: f64,
) -> Result<Vec<Option<Guide>>, Box<dyn Error>> {
    let path = folder.join(format!("{name}.txt"));
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(text
        .lines()
        .map(|line| {
            let v: Vec<f64> = line
                .split(',')
                .filter_map(|v| v.trim().parse().ok())
                .collect();
            let &[x, y, bw, bh, score] = v.as_slice() else {
                return None;
            };
            Some(Guide {
                left: x / w,
                top: y / h,
                right: (x + bw) / w,
                bottom: (y + bh) / h,
                confidence: score as f32,
            })
        })
        .collect())
}

/// Scores boxes another tracker saved, one `x,y,w,h` line per frame.
fn score_boxes(sequence: &Sequence, folder: &Path, turned: bool) -> Result<Scored, Box<dyn Error>> {
    let path = folder.join(format!("{}.txt", sequence.name));
    let answers: Vec<Option<Polygon>> = std::fs::read_to_string(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .lines()
        .map(polygon)
        .collect();
    let mut scored = Scored {
        name: sequence.name.clone(),
        overlaps: Vec::new(),
        refused: None,
        first_drop: None,
        hidden: 0,
        lost: 0,
        tracking: Duration::ZERO,
        tags: sequence.tags.clone(),
        trace: String::new(),
    };
    for (k, truth) in sequence.truth.iter().enumerate().skip(1) {
        let answer = answers.get(k).cloned().flatten();
        if answer.is_none() {
            scored.hidden += 1;
        }
        let Some(truth) = truth else { continue };
        let overlap = answer.as_deref().map_or(0.0, |quad| {
            if turned {
                overlap(quad, truth)
            } else {
                overlap(&upright(quad), &upright(truth))
            }
        });
        if overlap <= 0.0 && scored.first_drop.is_none() {
            scored.first_drop = Some(k);
        }
        let _ = writeln!(
            scored.trace,
            "{k:>5} {overlap:.3}  answer {}  truth {}",
            answer.as_deref().map_or("-".into(), middle),
            middle(truth)
        );
        scored.overlaps.push((k, overlap));
    }
    Ok(scored)
}

/// Four corners for the tracker: the polygon itself when it has four,
/// otherwise its bounding box.
fn four_corners(shape: &[(f64, f64)]) -> [(f64, f64); 4] {
    if let &[a, b, c, d] = shape {
        return [a, b, c, d];
    }
    let (l, t, r, b) = bounds(shape);
    [(l, t), (r, t), (r, b), (l, b)]
}

fn middle(shape: &[(f64, f64)]) -> String {
    let n = shape.len() as f64;
    let (x, y) = shape
        .iter()
        .fold((0.0, 0.0), |(x, y), p| (x + p.0, y + p.1));
    format!("({:.0}, {:.0})", x / n, y / n)
}

fn signed_area(shape: &[(f64, f64)]) -> f64 {
    let n = shape.len();
    (0..n)
        .map(|i| {
            let (a, b) = (shape[i], shape[(i + 1) % n]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum::<f64>()
        / 2.0
}

fn area(shape: &[(f64, f64)]) -> f64 {
    signed_area(shape).abs()
}

/// The same shape turning counter-clockwise (in y-up terms; any one
/// fixed turn works for clipping).
fn counter_clockwise(shape: &[(f64, f64)]) -> Polygon {
    let mut shape = shape.to_vec();
    if signed_area(&shape) < 0.0 {
        shape.reverse();
    }
    shape
}

/// Intersection over union of two convex polygons, by clipping one with
/// the other's edges (Sutherland–Hodgman).
fn overlap(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let (a, b) = (counter_clockwise(a), counter_clockwise(b));
    let mut inside = a.clone();
    for i in 0..b.len() {
        if inside.is_empty() {
            break;
        }
        let (p, q) = (b[i], b[(i + 1) % b.len()]);
        let side = |v: (f64, f64)| (q.0 - p.0) * (v.1 - p.1) - (q.1 - p.1) * (v.0 - p.0);
        let mut kept = Vec::with_capacity(inside.len() + 1);
        for j in 0..inside.len() {
            let (u, v) = (inside[j], inside[(j + 1) % inside.len()]);
            let (su, sv) = (side(u), side(v));
            if su >= 0.0 {
                kept.push(u);
            }
            if (su >= 0.0) != (sv >= 0.0) {
                let t = su / (su - sv);
                kept.push((u.0 + t * (v.0 - u.0), u.1 + t * (v.1 - u.1)));
            }
        }
        inside = kept;
    }
    let common = if inside.len() >= 3 {
        area(&inside)
    } else {
        0.0
    };
    let union = area(&a) + area(&b) - common;
    if union > 0.0 { common / union } else { 0.0 }
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    if n == 0 { 0.0 } else { sum / n as f64 }
}

fn report(scored: &[Scored], before: &BTreeMap<String, f64>, mode: Mode) -> String {
    let mut out = String::new();
    let compare = !before.is_empty();
    let _ = writeln!(
        out,
        "{:<14} {:>6} {:>7} {:>7} {:>9} {:>6} {:>6}{}",
        "sequence",
        "frames",
        "overlap",
        ">0.5",
        "dropped",
        "hidden",
        "lost",
        if compare { "   before" } else { "" }
    );
    let mut sorted: Vec<&Scored> = scored.iter().collect();
    sorted.sort_by(|a, b| a.mean().total_cmp(&b.mean()));
    for s in &sorted {
        let dropped = match (&s.refused, s.first_drop) {
            (Some(_), _) => "refused".to_owned(),
            (None, Some(k)) => format!("@{k}"),
            (None, None) => "-".to_owned(),
        };
        let _ = write!(
            out,
            "{:<14} {:>6} {:>7.3} {:>6.0}% {:>9} {:>6} {:>6}",
            s.name,
            s.frames(),
            s.mean(),
            s.over_half() * 100.0,
            dropped,
            s.hidden,
            s.lost
        );
        if let Some(old) = before.get(&s.name) {
            let _ = write!(out, "   {old:.3} ({:+.3})", s.mean() - old);
        }
        let _ = writeln!(out);
    }

    let all: Vec<f64> = scored
        .iter()
        .flat_map(|s| s.overlaps.iter().map(|&(_, o)| o))
        .collect();
    let success = mean((0..STEPS).map(|i| {
        let threshold = i as f64 / (STEPS - 1) as f64;
        mean(all.iter().map(|&o| f64::from(u8::from(o > threshold))))
    }));
    let frames: usize = scored.iter().map(Scored::frames).sum();
    let tracking: Duration = scored.iter().map(|s| s.tracking).sum();
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{} sequences, {frames} frames, {:?} mode",
        scored.len(),
        mode
    );
    let _ = writeln!(
        out,
        "mean overlap per sequence  {:.3}",
        mean(scored.iter().map(Scored::mean))
    );
    let _ = writeln!(
        out,
        "mean overlap per frame     {:.3}",
        mean(all.iter().copied())
    );
    let _ = writeln!(out, "success area               {success:.3}");
    let _ = writeln!(
        out,
        "dropped the target         {} of {} ({} refused at the start)",
        scored.iter().filter(|s| s.first_drop.is_some()).count(),
        scored.len(),
        scored.iter().filter(|s| s.refused.is_some()).count()
    );
    if compare {
        let matched: Vec<f64> = scored
            .iter()
            .filter_map(|s| before.get(&s.name).map(|old| s.mean() - old))
            .collect();
        let _ = writeln!(
            out,
            "change against saved       {:+.3} mean, {} better, {} worse",
            mean(matched.iter().copied()),
            matched.iter().filter(|&&d| d > 0.005).count(),
            matched.iter().filter(|&&d| d < -0.005).count()
        );
    }
    let _ = writeln!(
        out,
        "tracker time               {:.2} ms a frame (decoding not counted, {} at once)",
        tracking.as_secs_f64() * 1000.0 / frames.max(1) as f64,
        std::thread::available_parallelism().map_or(1, usize::from)
    );
    let _ = writeln!(out, "\nmean overlap on frames tagged");
    for attribute in ATTRIBUTES {
        let (mut on, mut off) = (Vec::new(), Vec::new());
        for s in scored {
            let Some(tags) = s.tags.get(attribute) else {
                continue;
            };
            for &(k, o) in &s.overlaps {
                if tags.get(k).copied().unwrap_or(false) {
                    on.push(o);
                } else {
                    off.push(o);
                }
            }
        }
        let _ = writeln!(
            out,
            "  {attribute:<14} {:.3} on {:>6} frames   (untagged {:.3})",
            mean(on.iter().copied()),
            on.len(),
            mean(off.iter().copied())
        );
    }
    for s in scored.iter().filter(|s| s.refused.is_some()) {
        let _ = writeln!(
            out,
            "refused {}: {}",
            s.name,
            s.refused.as_deref().unwrap_or("")
        );
    }
    out
}

/// `name<TAB>mean overlap<TAB>first drop` per line, for `--against`.
fn saved(scored: &[Scored]) -> String {
    let mut out = String::from("sequence\toverlap\tdropped\n");
    for s in scored {
        let dropped = s.first_drop.map_or(String::new(), |k| k.to_string());
        let _ = writeln!(out, "{}\t{:.6}\t{dropped}", s.name, s.mean());
    }
    out
}

fn read_saved(path: &Path) -> Result<BTreeMap<String, f64>, Box<dyn Error>> {
    let mut before = BTreeMap::new();
    for line in std::fs::read_to_string(path)?.lines().skip(1) {
        let mut fields = line.split('\t');
        if let (Some(name), Some(overlap)) = (fields.next(), fields.next()) {
            before.insert(name.to_owned(), overlap.parse()?);
        }
    }
    Ok(before)
}

#[cfg(test)]
mod tests {
    use super::{overlap, polygon};

    fn square(x: f64, y: f64, side: f64) -> Vec<(f64, f64)> {
        vec![(x, y), (x + side, y), (x + side, y + side), (x, y + side)]
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn overlap_is_intersection_over_union() {
        let a = square(0.0, 0.0, 2.0);
        assert!(near(overlap(&a, &a), 1.0));
        // Half of each covers half of the other: 2 / (4 + 4 - 2).
        assert!(near(overlap(&a, &square(1.0, 0.0, 2.0)), 1.0 / 3.0));
        assert!(near(overlap(&a, &square(5.0, 5.0, 2.0)), 0.0));
        // Turning one round does not change the answer.
        let mut back = square(1.0, 0.0, 2.0);
        back.reverse();
        assert!(near(overlap(&a, &back), 1.0 / 3.0));
        // A diamond inside a square, corners on its edge midpoints: area 2 of 4.
        let diamond = vec![(1.0, 0.0), (2.0, 1.0), (1.0, 2.0), (0.0, 1.0)];
        assert!(near(overlap(&a, &diamond), 0.5));
    }

    #[test]
    fn ground_truth_reads_polygons_and_boxes() {
        assert_eq!(
            polygon("1,2,3,4"),
            Some(vec![(1.0, 2.0), (4.0, 2.0), (4.0, 6.0), (1.0, 6.0)])
        );
        assert_eq!(polygon("0,0,4,0,4,4,0,4").map(|p| p.len()), Some(4));
        assert_eq!(polygon("nan,nan,nan,nan"), None);
        assert_eq!(polygon("0,0,0,0"), None);
    }
}
