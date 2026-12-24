//! Runs Whisper on real speech and prints what it heard.
//!
//! ```text
//! whisper MODEL_DIR AUDIO [SECONDS] [bytes|float|gpu] [LANGUAGE]
//! ```
//!
//! `MODEL_DIR` holds OpenAI's turbo files as Hugging Face publishes them;
//! `AUDIO` is any file the recognizer reads. Recognizes the first
//! `SECONDS` (default 30) with the layers in bytes (the default) or
//! floats, or the encoder's blocks on the GPU, in `LANGUAGE` or the one it
//! detects. Prints JSON: where the encoder ran, the load and recognition
//! seconds and each stage's, then each word with its start and end in milliseconds.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use cutlass_model::TimeRange;
use cutlass_transcription::{FileSource, PcmSource, Precision, Whisper, WhisperStages, fit};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: whisper MODEL_DIR AUDIO [SECONDS] [bytes|float|gpu] [LANGUAGE]";
    let dir = PathBuf::from(args.next().ok_or(usage)?);
    let audio = PathBuf::from(args.next().ok_or(usage)?);
    let seconds: i64 = args
        .next()
        .map_or(Ok(30), |text| text.parse())
        .map_err(|_| usage)?;
    let engine = args.next();
    let language = args.next();
    let pcm = FileSource::new(&audio)
        .read(&TimeRange::new(0, seconds * 1_000_000))
        .and_then(|pcm| fit(pcm, 16_000))
        .map_err(|error| format!("{}: {error:?}", audio.display()))?;
    let started = Instant::now();
    let mut model = match engine.as_deref() {
        None | Some("bytes") => Whisper::load(&dir, Precision::Bytes),
        Some("float") => Whisper::load(&dir, Precision::Float),
        Some("gpu") => Whisper::on_gpu(&dir),
        Some(_) => return Err(usage.to_owned()),
    }
    .map_err(|error| format!("{error:?}"))?;
    if let Some(code) = &language {
        model = model.with_language(code).ok_or("unknown language")?;
    }
    let load = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut stages = WhisperStages::default();
    let heard = model
        .recognize_timed(&pcm, &mut stages, &|| false)
        .map_err(|error| format!("{error:?}"))?;
    let run = started.elapsed().as_secs_f64();
    let words: Vec<serde_json::Value> = heard
        .iter()
        .flat_map(|utterance| &utterance.words)
        .map(|word| serde_json::json!([word.text, word.start_ms, word.end_ms]))
        .collect();
    let report = serde_json::json!({
        "engine": model.engine(),
        "load_s": load,
        "run_s": run,
        "windows": stages.windows,
        "mel_s": stages.mel.as_secs_f64(),
        "encoder_s": stages.encoder.as_secs_f64(),
        "decoder_s": stages.decoder.as_secs_f64(),
        "words_s": stages.words.as_secs_f64(),
        "words": words,
    });
    let mut out = std::io::stdout().lock();
    writeln!(out, "{report}").map_err(|error| error.to_string())
}
