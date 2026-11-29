//! What an encoder does to the words: real speech through the app's own
//! recognizer, with its encoder replaced by each engine's in turn.
//!
//! The log-mel front end and the RNN-T search are `cutlass-transcription`'s,
//! so the only thing that changes between two rows of the report is the
//! encoder. The first engine is the reference; each other row counts the
//! words that differ from it.

use std::time::Instant;

use cutlass_model::{Micros, TimeRange};
use cutlass_transcription::{
    FileSource, ParakeetUnified, PcmSource, Precision, Recognizer, fit,
};
use serde_json::{Value, json};

use super::{Args, load};
use crate::engine::BenchError;

/// The recognizer's sample rate.
const RATE: u32 = 16_000;

pub(super) fn words(args: &Args) -> Result<String, BenchError> {
    let audio = args
        .audio
        .as_deref()
        .ok_or_else(|| BenchError::Usage("words needs --audio".into()))?;
    let micros = |seconds: usize| {
        i64::try_from(seconds)
            .ok()
            .and_then(|seconds| seconds.checked_mul(1_000_000))
            .map(Micros)
            .ok_or_else(|| BenchError::Usage("a time is too large".into()))
    };
    let range = TimeRange {
        start: micros(args.start)?,
        duration: micros(args.seconds)?,
        ..TimeRange::default()
    };
    let pcm = FileSource::new(audio)
        .read(&range)
        .and_then(|pcm| fit(pcm, RATE))
        .map_err(|error| BenchError::Io(format!("{}: {error:?}", audio.display())))?;
    let recognizer = ParakeetUnified::cpu(&args.nemo)
        .map_err(|error| BenchError::Io(format!("{}: {error:?}", args.nemo.display())))?;

    let mut rows: Vec<Value> = Vec::new();
    let mut reference: Option<Vec<String>> = None;
    for name in &args.engines {
        // `cutlass` and `cutlass8` are the app's own encoder, in floats and
        // in bytes; any other name is one of the bench's engines put in
        // its place.
        let own = match name.as_str() {
            "cutlass" => Some(Precision::Float),
            "cutlass8" => Some(Precision::Bytes),
            _ => None,
        };
        let started;
        let heard = if let Some(precision) = own {
            let own = ParakeetUnified::open(&args.nemo, precision)
                .map_err(|error| BenchError::Io(format!("{}: {error:?}", args.nemo.display())))?;
            started = Instant::now();
            own.recognize(&pcm)
        } else {
            let mut engine = load(name, args)?;
            started = Instant::now();
            let mut failure = None;
            let heard = recognizer.recognize_with_encoder(&pcm, &mut |mel, frames| {
                engine
                    .encode(mel, frames)
                    .map_err(|error| failure = Some(error))
                    .ok()
            });
            if let Some(error) = failure {
                return Err(error);
            }
            heard
        };
        let heard = heard.map_err(|error| BenchError::Shape(format!("{name}: {error:?}")))?;
        let text: Vec<String> = heard
            .iter()
            .flat_map(|utterance| utterance.words.iter().map(|word| word.text.clone()))
            .collect();
        let mut row = json!({
            "engine": name,
            "words": text.len(),
            "seconds": started.elapsed().as_secs_f64(),
        });
        match &reference {
            None => reference = Some(text.clone()),
            Some(reference) => {
                let (changes, examples) = differences(reference, &text);
                row["words_changed"] = json!(changes);
                #[allow(clippy::cast_precision_loss)]
                let share = changes as f64 / reference.len().max(1) as f64;
                row["share_changed"] = json!(share);
                row["examples"] = json!(examples);
            }
        }
        rows.push(row);
        std::fs::create_dir_all(&args.out)
            .and_then(|()| {
                std::fs::write(args.out.join(format!("words_{name}.txt")), text.join(" "))
            })
            .map_err(|error| BenchError::Io(format!("{}: {error}", args.out.display())))?;
    }
    #[allow(clippy::cast_precision_loss)]
    let seconds = pcm.samples.len() as f64 / f64::from(RATE);
    let report = json!({
        "audio": audio.display().to_string(),
        "start_seconds": args.start,
        "audio_seconds": seconds,
        "threads": rayon::current_num_threads(),
        "engines": rows,
    });
    let text =
        serde_json::to_string_pretty(&report).map_err(|error| BenchError::Io(error.to_string()))?;
    std::fs::write(args.out.join("words_report.json"), &text)
        .map_err(|error| BenchError::Io(format!("{}: {error}", args.out.display())))?;
    Ok(text)
}

/// The fewest word insertions, deletions and replacements that turn `a`
/// into `b`, and the first few of them.
fn differences(a: &[String], b: &[String]) -> (usize, Vec<String>) {
    let width = b.len() + 1;
    let mut cost = vec![0usize; (a.len() + 1) * width];
    for (j, cell) in cost.iter_mut().take(width).enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        cost[i * width] = i;
        for j in 1..=b.len() {
            let same = usize::from(a[i - 1] != b[j - 1]);
            cost[i * width + j] = (cost[(i - 1) * width + j - 1] + same)
                .min(cost[(i - 1) * width + j] + 1)
                .min(cost[i * width + j - 1] + 1);
        }
    }
    let total = cost[a.len() * width + b.len()];
    let mut examples = Vec::new();
    let (mut i, mut j) = (a.len(), b.len());
    while i > 0 || j > 0 {
        let here = cost[i * width + j];
        if i > 0 && j > 0 && a[i - 1] == b[j - 1] && here == cost[(i - 1) * width + j - 1] {
            i -= 1;
            j -= 1;
        } else if i > 0 && j > 0 && here == cost[(i - 1) * width + j - 1] + 1 {
            examples.push(format!("{} -> {}", a[i - 1], b[j - 1]));
            i -= 1;
            j -= 1;
        } else if i > 0 && here == cost[(i - 1) * width + j] + 1 {
            examples.push(format!("{} -> (nothing)", a[i - 1]));
            i -= 1;
        } else {
            examples.push(format!("(nothing) -> {}", b[j - 1]));
            j -= 1;
        }
    }
    examples.reverse();
    examples.truncate(40);
    (total, examples)
}
