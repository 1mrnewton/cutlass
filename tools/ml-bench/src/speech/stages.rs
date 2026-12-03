//! `speech stages`: the app's own recognizer on real speech, its encoder on
//! the CPU in bytes or on the GPU, timed by stage. The iPhone runs it from
//! the MLBench app with `ML_BENCH_SPEECH="stages --engine phone ..."`, the
//! packed weights and a 16 kHz WAV copied into `Documents/`.

use std::fmt::Write as _;
use std::time::Instant;

use cutlass_model::TimeRange;
use cutlass_transcription::{FileSource, ParakeetUnified, PcmSource, fit};

use super::Args;
use crate::BenchError;

/// Load once per engine (`cutlass8` the CPU in bytes, `cutlassgpu` the
/// GPU), then recognize the first `--seconds` of `--audio` `--runs` times.
/// The report is JSON, one line per engine, with the words of the last run.
pub(super) fn stages(args: &Args) -> Result<String, BenchError> {
    let failed = |what: &dyn std::fmt::Display, error: &dyn std::fmt::Debug| {
        BenchError::Io(format!("{what}: {error:?}"))
    };
    let audio = args
        .audio
        .as_ref()
        .ok_or_else(|| BenchError::Usage("stages needs --audio".into()))?;
    let micros = i64::try_from(args.seconds)
        .map_err(|_| BenchError::Usage("--seconds is too large".into()))?
        * 1_000_000;
    let pcm = FileSource::new(audio)
        .read(&TimeRange::new(0, micros))
        .and_then(|pcm| fit(pcm, 16_000))
        .map_err(|error| failed(&audio.display(), &error))?;
    let mut report = String::new();
    for engine in &args.engines {
        let started = Instant::now();
        let model = match engine.as_str() {
            "cutlass8" => ParakeetUnified::cpu(&args.nemo),
            "cutlassgpu" => ParakeetUnified::on_gpu(&args.nemo),
            other => {
                return Err(BenchError::Usage(format!(
                    "stages runs cutlass8 or cutlassgpu, not {other}"
                )));
            }
        }
        .map_err(|error| failed(&args.nemo.display(), &error))?;
        let load = started.elapsed().as_secs_f64();
        let mut rows = Vec::new();
        let mut words = String::new();
        for _ in 0..args.runs {
            let started = Instant::now();
            let (heard, stages) = model
                .recognize_timed(&pcm)
                .map_err(|error| failed(&engine, &error))?;
            rows.push(format!(
                "{{\"total\": {:.3}, \"mel\": {:.3}, \"encoder\": {:.3}, \"decoder\": {:.3}}}",
                started.elapsed().as_secs_f64(),
                stages.mel.as_secs_f64(),
                stages.encoder.as_secs_f64(),
                stages.decoder.as_secs_f64(),
            ));
            words = heard
                .iter()
                .flat_map(|utterance| utterance.words.iter().map(|word| word.text.as_str()))
                .collect::<Vec<_>>()
                .join(" ");
        }
        let _ = writeln!(
            report,
            "{{\"engine\": {:?}, \"runs_on\": {:?}, \"seconds\": {}, \"threads\": {}, \"load\": {load:.3}, \"runs\": [{}], \"words\": {words:?}}}",
            engine,
            model.engine(),
            args.seconds,
            rayon::current_num_threads(),
            rows.join(", "),
        );
    }
    Ok(report)
}
