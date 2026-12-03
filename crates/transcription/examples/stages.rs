//! Times Parakeet unified's stages on real speech, for a phone.
//!
//! ```text
//! stages MODEL_DIR AUDIO [SECONDS] [RUNS] [gpu]
//! ```
//!
//! `MODEL_DIR` holds the packed weights (or the `.nemo`); `AUDIO` is any
//! file the recognizer reads, such as a 16 kHz WAV. One load, then `RUNS`
//! recognitions of the first `SECONDS` (default 30 and 3). Prints JSON:
//! the load, then each run's mel, encoder, decoder and onset seconds, and
//! the words heard in the last run. With `gpu` the encoder's blocks run on
//! the GPU.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use cutlass_model::TimeRange;
use cutlass_transcription::{FileSource, ParakeetUnified, PcmSource, fit};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: stages MODEL_DIR AUDIO [SECONDS] [RUNS] [gpu]";
    let dir = PathBuf::from(args.next().ok_or(usage)?);
    let audio = PathBuf::from(args.next().ok_or(usage)?);
    let number = |text: Option<String>, default: u64| -> Result<u64, String> {
        text.map_or(Ok(default), |text| {
            text.parse().map_err(|_| usage.to_owned())
        })
    };
    let seconds = number(args.next(), 30)?;
    let runs = number(args.next(), 3)?;
    let on_gpu = args.next().as_deref() == Some("gpu");
    let micros = i64::try_from(seconds).map_err(|_| usage)? * 1_000_000;
    let pcm = FileSource::new(&audio)
        .read(&TimeRange::new(0, micros))
        .and_then(|pcm| fit(pcm, 16_000))
        .map_err(|error| format!("{}: {error:?}", audio.display()))?;
    let started = Instant::now();
    let model = if on_gpu {
        ParakeetUnified::on_gpu(&dir)
    } else {
        ParakeetUnified::cpu(&dir)
    }
    .map_err(|error| format!("{error:?}"))?;
    let load = started.elapsed().as_secs_f64();
    let mut rows = Vec::new();
    let mut words = String::new();
    for _ in 0..runs {
        let started = Instant::now();
        let (heard, stages) = model
            .recognize_timed(&pcm)
            .map_err(|error| format!("{error:?}"))?;
        rows.push(format!(
            "{{\"total\": {:.3}, \"mel\": {:.3}, \"encoder\": {:.3}, \"decoder\": {:.3}, \"onsets\": {:.3}}}",
            started.elapsed().as_secs_f64(),
            stages.mel.as_secs_f64(),
            stages.encoder.as_secs_f64(),
            stages.decoder.as_secs_f64(),
            stages.onsets.as_secs_f64(),
        ));
        words = heard
            .iter()
            .flat_map(|utterance| utterance.words.iter().map(|word| word.text.as_str()))
            .collect::<Vec<_>>()
            .join(" ");
    }
    let report = format!(
        "{{\"seconds\": {seconds}, \"engine\": {:?}, \"threads\": {}, \"load\": {load:.3}, \"runs\": [{}], \"words\": {:?}}}\n",
        model.engine(),
        rayon::current_num_threads(),
        rows.join(", "),
        words
    );
    std::io::stdout()
        .write_all(report.as_bytes())
        .map_err(|error| error.to_string())
}
