//! Runs Whisper on real speech and prints what it heard.
//!
//! ```text
//! whisper MODEL_DIR AUDIO [SECONDS] [bytes|float] [LANGUAGE]
//! ```
//!
//! `MODEL_DIR` holds OpenAI's turbo files as Hugging Face publishes them;
//! `AUDIO` is any file the recognizer reads. Recognizes the first
//! `SECONDS` (default 30) with the layers in bytes (the default) or
//! floats, in `LANGUAGE` or the one it detects. Prints JSON: the load and
//! recognition seconds, then each word with its start and end in
//! milliseconds.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use cutlass_model::TimeRange;
use cutlass_transcription::{FileSource, PcmSource, Precision, Recognizer, Whisper, fit};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: whisper MODEL_DIR AUDIO [SECONDS] [bytes|float] [LANGUAGE]";
    let dir = PathBuf::from(args.next().ok_or(usage)?);
    let audio = PathBuf::from(args.next().ok_or(usage)?);
    let seconds: i64 = args
        .next()
        .map_or(Ok(30), |text| text.parse())
        .map_err(|_| usage)?;
    let precision = match args.next().as_deref() {
        None | Some("bytes") => Precision::Bytes,
        Some("float") => Precision::Float,
        Some(_) => return Err(usage.to_owned()),
    };
    let language = args.next();
    let pcm = FileSource::new(&audio)
        .read(&TimeRange::new(0, seconds * 1_000_000))
        .and_then(|pcm| fit(pcm, 16_000))
        .map_err(|error| format!("{}: {error:?}", audio.display()))?;
    let started = Instant::now();
    let mut model = Whisper::load(&dir, precision).map_err(|error| format!("{error:?}"))?;
    if let Some(code) = &language {
        model = model.with_language(code).ok_or("unknown language")?;
    }
    let load = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let heard = model.recognize(&pcm).map_err(|error| format!("{error:?}"))?;
    let run = started.elapsed().as_secs_f64();
    let words: Vec<serde_json::Value> = heard
        .iter()
        .flat_map(|utterance| &utterance.words)
        .map(|word| serde_json::json!([word.text, word.start_ms, word.end_ms]))
        .collect();
    let report = serde_json::json!({ "load_s": load, "run_s": run, "words": words });
    let mut out = std::io::stdout().lock();
    writeln!(out, "{report}").map_err(|error| error.to_string())
}
