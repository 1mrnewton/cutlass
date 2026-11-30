//! The speech spike: one pass of the Parakeet encoder on Cutlass's own
//! kernels, in 32-bit floats (`ours`) and with 8-bit weights (`ours8`), on
//! the same weights and the same input.
//!
//! ```text
//! ml-bench speech prepare --ckpt PATH [--models DIR]
//! ml-bench speech bench [--engine ours|ours8|ours,ours8] [--runs N]
//!     [--seconds N] [--layers N] [--threads N] [--models DIR] [--out DIR]
//! ```
//!
//! `prepare` reads the encoder's tensors out of the NeMo checkpoint (the
//! `model_weights.ckpt` inside the `.nemo` archive, which is a plain tar)
//! and writes them to
//! `<models>/parakeet-encoder.safetensors`.
//!
//! `bench` feeds every engine the same made-up mel frames, shaped like the
//! normalized ones the real front end makes: the model's weights are real,
//! the audio is not. The first engine's output is the reference the others
//! are compared with: by default the float engine, against which the 8-bit
//! one is measured.
//!
//! The comparisons against candle and burn that the README reports were
//! made with reference encoders on those engines, which were removed with
//! the engines.

#[cfg(target_vendor = "apple")]
mod gpu;
mod kernels;
mod kernels8;
mod ours;
#[cfg(target_vendor = "apple")]
mod stages;
#[cfg(target_os = "macos")]
mod words;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::{BenchError, compare, stats};

pub(crate) const HIDDEN: usize = 1024;
pub(crate) const HEADS: usize = 8;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const INTERMEDIATE: usize = 4096;
pub(crate) const LAYERS: usize = 24;
pub(crate) const SUB_CHANNELS: usize = 256;
pub(crate) const MELS: usize = 128;
pub(crate) const INPUT_SCALE: f32 = 32.0;
pub(crate) const NORM_EPS: f32 = 1.0e-5;
/// Mel frames in a second of audio.
const FRAMES_PER_SECOND: usize = 100;
const WEIGHTS: &str = "parakeet-encoder.safetensors";

const USAGE: &str = "usage: ml-bench speech prepare --ckpt PATH [--models DIR]\n       \
ml-bench speech bench [--engine ours|ours8|ours,ours8] [--runs N] [--seconds N] \
[--layers N] [--threads N] [--models DIR] [--out DIR]\n       \
ml-bench speech words --audio FILE --nemo DIR [--start SECONDS] [--seconds N] \
[--engine NAME,NAME...] (macOS only; names are cutlass, cutlass8, ours, ours8)\n       \
ml-bench speech pack|load --nemo DIR [--engine cutlass|cutlass8] (macOS only)\n       \
ml-bench speech stages --audio FILE --nemo DIR [--seconds N] [--runs N] \
[--engine cutlass8|cutlassgpu|phone] (Apple only)\n       \
ml-bench speech gpu [--runs N] (Apple only)\n\
--engine takes one name, several joined by commas, or `phone` for cutlass8,cutlassgpu.";

/// One engine holding the encoder's weights.
pub(crate) trait Encoder {
    fn name(&self) -> &'static str;

    /// Mel frames in, `frames / 8` rows of [`HIDDEN`] out.
    fn encode(&mut self, mel: &[f32], frames: usize) -> Result<Vec<f32>, BenchError>;
}

/// The encoder's tensors in the prepared file. Each is read from the file
/// when asked for, so only the layers in use are ever in memory: a phone
/// cannot hold the whole 2.4 GB twice.
pub(crate) struct Weights {
    path: PathBuf,
    /// Where the tensors' bytes start in the file.
    data: u64,
    /// Each 32-bit float tensor's shape and its first and last byte.
    tensors: HashMap<String, (Vec<usize>, usize, usize)>,
    /// Whether the engine reading these should keep its weights as bytes.
    bytes: bool,
}

impl Weights {
    fn open(path: &Path) -> Result<Self, BenchError> {
        use std::io::Read;
        let io = |error: std::io::Error| {
            BenchError::Io(format!(
                "{}: {error} (run `ml-bench speech prepare` first)",
                path.display()
            ))
        };
        let mut file = std::fs::File::open(path).map_err(io)?;
        let mut length = [0u8; 8];
        file.read_exact(&mut length).map_err(io)?;
        let header = usize::try_from(u64::from_le_bytes(length))
            .ok()
            .filter(|header| *header < 64 * 1024 * 1024)
            .ok_or_else(|| BenchError::Shape("the weights file has no header".into()))?;
        let mut bytes = vec![0u8; header];
        file.read_exact(&mut bytes).map_err(io)?;
        // The header is JSON: a name to its type, shape and byte range. The
        // crate's own reader wants the whole file in memory.
        let json: Value = serde_json::from_slice(&bytes)
            .map_err(|error| BenchError::Shape(format!("the weights file: {error}")))?;
        let mut tensors = HashMap::new();
        for (name, entry) in json.as_object().into_iter().flatten() {
            if entry.get("dtype").and_then(Value::as_str) != Some("F32") {
                continue;
            }
            let numbers = |key: &str| -> Vec<usize> {
                entry
                    .get(key)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|value| value.as_u64().and_then(|n| usize::try_from(n).ok()))
                    .collect()
            };
            if let [start, end] = numbers("data_offsets")[..] {
                tensors.insert(name.clone(), (numbers("shape"), start, end));
            }
        }
        Ok(Self {
            path: path.to_owned(),
            data: 8 + header as u64,
            tensors,
            bytes: false,
        })
    }

    fn in_bytes(mut self) -> Self {
        self.bytes = true;
        self
    }

    pub(crate) fn bytes(&self) -> bool {
        self.bytes
    }

    /// The values of `name`, which must have this shape.
    pub(crate) fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, BenchError> {
        use std::io::{Read, Seek, SeekFrom};
        let (found, start, end) = self
            .tensors
            .get(name)
            .ok_or_else(|| BenchError::Shape(format!("the weights have no {name}")))?;
        if found != shape {
            return Err(BenchError::Shape(format!("{name} has the wrong shape")));
        }
        let (start, end) = (*start, *end);
        let io = |error: std::io::Error| BenchError::Io(format!("{name}: {error}"));
        let mut file = std::fs::File::open(&self.path).map_err(io)?;
        file.seek(SeekFrom::Start(self.data + start as u64))
            .map_err(io)?;
        let mut bytes = vec![0u8; end.saturating_sub(start)];
        file.read_exact(&mut bytes).map_err(io)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect())
    }
}

/// The relative positions for `time` frames: one row per distance from
/// `time - 1` down to `1 - time`, each a sine and a cosine per frequency.
pub(crate) fn positions(time: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity((2 * time - 1) * HIDDEN);
    #[allow(clippy::cast_precision_loss)]
    let inv_freq: Vec<f32> = (0..HIDDEN / 2)
        .map(|index| 10_000f32.powf(-((2 * index) as f32 / HIDDEN as f32)))
        .collect();
    #[allow(clippy::cast_possible_wrap)]
    let (first, last) = (time as i64 - 1, -(time as i64));
    let mut id = first;
    while id > last {
        #[allow(clippy::cast_precision_loss)]
        let id_value = id as f32;
        for freq in &inv_freq {
            let angle = id_value * freq;
            out.push(angle.sin());
            out.push(angle.cos());
        }
        id -= 1;
    }
    out
}

/// Made-up mel frames: each bin drifts slowly around zero with a spread
/// near one, as normalized log-mel frames do. The same on every machine.
fn made_up_mel(frames: usize) -> Vec<f32> {
    let mut seed = 0x5EED_u64;
    let mut noise = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let unit = (seed >> 40) as f32 / (1u64 << 24) as f32;
        unit.mul_add(2.0, -1.0)
    };
    let mut state = [0.0f32; MELS];
    let mut mel = Vec::with_capacity(frames * MELS);
    for _ in 0..frames {
        for value in &mut state {
            *value = value.mul_add(0.9, noise() * 0.75);
            mel.push(*value);
        }
    }
    mel
}

struct Args {
    engines: Vec<String>,
    runs: usize,
    seconds: usize,
    layers: usize,
    threads: Option<usize>,
    models: PathBuf,
    out: PathBuf,
    ckpt: Option<PathBuf>,
    /// For `words`: the recording, where to start in it, and the folder
    /// holding the model archive.
    audio: Option<PathBuf>,
    start: usize,
    nemo: PathBuf,
}

fn parse(raw: impl IntoIterator<Item = String>) -> Result<(String, Args), BenchError> {
    let usage = |what: &str| BenchError::Usage(format!("{what}\n{USAGE}"));
    let mut it = raw.into_iter();
    let command = it.next().ok_or_else(|| usage("speech needs a command"))?;
    let mut args = Args {
        engines: vec!["ours".into(), "ours8".into()],
        runs: 5,
        seconds: 30,
        layers: LAYERS,
        threads: None,
        models: PathBuf::from("models"),
        out: PathBuf::from("out"),
        ckpt: None,
        audio: None,
        start: 0,
        nemo: PathBuf::from("models"),
    };
    let count = |text: String| {
        text.parse::<usize>()
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| usage(&format!("{text} is not a count above zero")))
    };
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .ok_or_else(|| usage(&format!("{flag} needs a value")))
        };
        match flag.as_str() {
            "--engine" => {
                let text = value()?;
                args.engines = Vec::new();
                for name in text.split(',') {
                    match name {
                        "phone" => args
                            .engines
                            .extend(["cutlass8".into(), "cutlassgpu".into()]),
                        "ours" | "ours8" | "cutlass" | "cutlass8" | "cutlassgpu" => {
                            args.engines.push(name.into());
                        }
                        other => return Err(usage(&format!("unknown engine {other}"))),
                    }
                }
            }
            "--runs" => args.runs = count(value()?)?,
            "--seconds" => args.seconds = count(value()?)?,
            "--layers" => args.layers = count(value()?)?.min(LAYERS),
            "--threads" => args.threads = Some(count(value()?)?),
            "--models" => args.models = PathBuf::from(value()?),
            "--out" => args.out = PathBuf::from(value()?),
            "--ckpt" => args.ckpt = Some(PathBuf::from(value()?)),
            "--audio" => args.audio = Some(PathBuf::from(value()?)),
            "--nemo" => args.nemo = PathBuf::from(value()?),
            "--start" => {
                let text = value()?;
                args.start = text
                    .parse()
                    .map_err(|_| usage(&format!("{text} is not a count of seconds")))?;
            }
            other => return Err(usage(&format!("unknown flag {other}"))),
        }
    }
    Ok((command, args))
}

/// Runs `ml-bench speech ...` and returns the report.
pub fn run(raw: impl IntoIterator<Item = String>) -> Result<String, BenchError> {
    let (command, args) = parse(raw)?;
    match command.as_str() {
        "prepare" => prepare(&args),
        "bench" => bench(&args),
        #[cfg(target_vendor = "apple")]
        "gpu" => gpu::gpu(&args),
        #[cfg(target_vendor = "apple")]
        "stages" => {
            threads(&args)?;
            stages::stages(&args)
        }
        #[cfg(target_os = "macos")]
        "pack" | "load" => words::load_time(&args, command == "pack"),
        #[cfg(target_os = "macos")]
        "words" => {
            threads(&args)?;
            words::words(&args)
        }
        other => Err(BenchError::Usage(format!(
            "unknown speech command {other}\n{USAGE}"
        ))),
    }
}

fn prepare(args: &Args) -> Result<String, BenchError> {
    let ckpt = args
        .ckpt
        .as_deref()
        .ok_or_else(|| BenchError::Usage(format!("prepare needs --ckpt\n{USAGE}")))?;
    // Every float tensor, widened to 32 bits; integer ones such as a batch
    // norm's `num_batches_tracked` are left out by the reader.
    let weights = cutlass_ml::weights::Weights::read(ckpt)
        .map_err(|error| BenchError::Io(format!("{}: {error}", ckpt.display())))?;
    let mut kept = Vec::new();
    for name in weights.names().filter(|name| name.starts_with("encoder.")) {
        let shape = weights
            .shape(name)
            .ok_or_else(|| BenchError::Shape(format!("{name} has no shape")))?;
        let values = weights
            .get(name, shape)
            .map_err(|error| BenchError::Shape(format!("{name}: {error}")))?;
        kept.push((name, Floats { shape, values }));
    }
    std::fs::create_dir_all(&args.models)
        .map_err(|error| BenchError::Io(format!("{}: {error}", args.models.display())))?;
    let path = args.models.join(WEIGHTS);
    let count = kept.len();
    safetensors::serialize_to_file(kept, None, &path)
        .map_err(|error| BenchError::Io(format!("{}: {error}", path.display())))?;
    Ok(format!("wrote {count} tensors to {}", path.display()))
}

/// One tensor of the checkpoint as the safetensors writer wants it. Its
/// bytes are made one tensor at a time as the file is written, so the
/// whole encoder is never in memory twice.
struct Floats<'a> {
    shape: &'a [usize],
    values: &'a [f32],
}

impl safetensors::View for Floats<'_> {
    fn dtype(&self) -> safetensors::Dtype {
        safetensors::Dtype::F32
    }

    fn shape(&self) -> &[usize] {
        self.shape
    }

    fn data(&self) -> std::borrow::Cow<'_, [u8]> {
        self.values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>()
            .into()
    }

    fn data_len(&self) -> usize {
        size_of_val(self.values)
    }
}

/// Sets the size of rayon's pool, which this spike and the app's
/// recognizer take their threads from.
fn threads(args: &Args) -> Result<(), BenchError> {
    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|error| BenchError::Usage(format!("--threads: {error}")))?;
    }
    Ok(())
}

struct Timed {
    name: &'static str,
    load: Duration,
    first: Duration,
    passes: Vec<Duration>,
    output: Vec<f32>,
}

fn load(name: &str, args: &Args) -> Result<Box<dyn Encoder>, BenchError> {
    let path = args.models.join(WEIGHTS);
    Ok(match name {
        "ours" => Box::new(ours::Ours::load(&Weights::open(&path)?, args.layers)?),
        "ours8" => Box::new(ours::Ours::load(
            &Weights::open(&path)?.in_bytes(),
            args.layers,
        )?),
        other => {
            return Err(BenchError::Usage(format!(
                "this command runs ours or ours8, not {other}\n{USAGE}"
            )));
        }
    })
}

fn time_engine(name: &str, args: &Args, mel: &[f32], frames: usize) -> Result<Timed, BenchError> {
    let started = Instant::now();
    let mut engine = load(name, args)?;
    let load = started.elapsed();
    let started = Instant::now();
    let mut output = engine.encode(mel, frames)?;
    let first = started.elapsed();
    let mut passes = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        let started = Instant::now();
        output = engine.encode(mel, frames)?;
        passes.push(started.elapsed());
    }
    Ok(Timed {
        name: engine.name(),
        load,
        first,
        passes,
        output,
    })
}

fn ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 1_000_000.0).round() / 1000.0
}

fn bench(args: &Args) -> Result<String, BenchError> {
    threads(args)?;
    let frames = args.seconds * FRAMES_PER_SECOND;
    let mel = made_up_mel(frames);
    let mut timed = Vec::new();
    for name in &args.engines {
        timed.push(time_engine(name, args, &mel, frames)?);
    }
    let reference = timed.first().map(|run| (run.name, run.output.clone()));
    let mut engines = Vec::new();
    for run in &timed {
        let summary = stats::summarize(&run.passes).map_or(
            Value::Null,
            |s| json!({ "runs": s.runs, "min_ms": s.min, "median_ms": s.median, "max_ms": s.max }),
        );
        let top = run.output.iter().fold(0.0f32, |top, v| top.max(v.abs()));
        let mut entry = json!({
            "engine": run.name,
            "load_ms": ms(run.load),
            "first_pass_ms": ms(run.first),
            "pass": summary,
            "output_values": run.output.len(),
            "output_max_abs": top,
        });
        if let (Some((name, reference)), Some(obj)) = (&reference, entry.as_object_mut())
            && *name != run.name
        {
            let drift = compare::drift(reference, &run.output);
            obj.insert(
                format!("vs_{name}"),
                json!({ "max_abs": drift.map(|d| d.max), "mean_abs": drift.map(|d| d.mean) }),
            );
        }
        engines.push(entry);
    }
    let report = json!({
        "machine": { "os": std::env::consts::OS, "arch": std::env::consts::ARCH },
        "threads": rayon::current_num_threads(),
        // Whether the 8-bit multiply ran on the dot-product instructions.
        "dot_product": kernels8::has_dot_product(),
        "audio_seconds": args.seconds,
        "mel_frames": frames,
        "layers": args.layers,
        "engines": engines,
    });
    let text = serde_json::to_string_pretty(&report)
        .map_err(|error| BenchError::Io(format!("report: {error}")))?;
    std::fs::create_dir_all(&args.out)
        .map_err(|error| BenchError::Io(format!("{}: {error}", args.out.display())))?;
    let path = args.out.join("speech_report.json");
    std::fs::write(&path, &text)
        .map_err(|error| BenchError::Io(format!("{}: {error}", path.display())))?;
    Ok(text)
}
