//! Whisper with its encoder on Core ML against our own encoder, on the
//! Mac: how far the rows land, how long each takes, and the words.
//!
//! ```text
//! cargo run --release -p cutlass-speech --example whisper_coreml -- \
//!     MODEL_DIR WAV SECONDS MODE [MLMODELC]
//! ```
//!
//! MODE is `rows` (every encoder's rows against ours in floats on the
//! CPU), or one recognizer, to time it and print its words: `float`, `cpu`, `gpu`,
//! `coreml-ane`, `coreml-gpu`, `coreml-all` or `coreml-cpu`. Run a
//! recognizer under `/usr/bin/time -l` for its peak memory.

#![allow(clippy::print_stdout, clippy::unwrap_used, clippy::expect_used)]

#[cfg(target_vendor = "apple")]
fn main() {
    use std::path::PathBuf;
    use std::time::Instant;

    use cutlass_model::TimeRange;
    use cutlass_platform_apple::ComputeUnits;
    use cutlass_speech::coreml::CoreMlEncoder;
    use cutlass_transcription::{
        EncoderDifference, FastEncoder, FileSource, PcmSource, Precision, Whisper, WhisperStages,
    };

    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("model dir"));
    let wav = PathBuf::from(args.next().expect("wav"));
    let seconds: i64 = args.next().expect("seconds").parse().unwrap();
    let mode = args.next().expect("mode");
    let coreml = args.next().map(PathBuf::from);
    let pcm = FileSource::new(&wav)
        .read(&TimeRange::new(0, seconds * 1_000_000))
        .unwrap();
    let pcm = cutlass_transcription::fit(pcm, 16_000).unwrap();
    let units_of = |name: &str| ComputeUnits::named(name.trim_start_matches("coreml-")).unwrap();
    let path = || coreml.clone().expect("the .mlmodelc");

    if mode == "rows" {
        let windows = Whisper::mel_windows(&pcm.samples, (seconds as usize).div_ceil(30));
        let started = Instant::now();
        let float = Whisper::our_encodings(&dir, Some(Precision::Float), &windows).unwrap();
        println!(
            "ours cpu float: {:.2} s for {} windows",
            started.elapsed().as_secs_f32(),
            windows.len()
        );
        let report = |name: &str, got: &[Vec<f32>]| {
            let worst = float
                .iter()
                .zip(got)
                .map(|(want, have)| EncoderDifference::between(want, have))
                .fold(EncoderDifference::default(), EncoderDifference::max);
            println!(
                "{name:12} against floats: relative {:.4}, worst row 1-cos {:.4}, largest {:.3}",
                worst.relative, worst.worst_row, worst.largest
            );
        };
        for (name, precision) in [("cpu bytes", Some(Precision::Bytes)), ("gpu", None)] {
            let started = Instant::now();
            let rows = Whisper::our_encodings(&dir, precision, &windows).unwrap();
            println!(
                "{name}: {:.2} s with its load",
                started.elapsed().as_secs_f32()
            );
            report(name, &rows);
        }
        for units in ["ane", "gpu", "all", "cpu"] {
            let started = Instant::now();
            let encoder =
                CoreMlEncoder::load(&path(), ComputeUnits::named(units).unwrap()).unwrap();
            let loaded = started.elapsed().as_secs_f32();
            let started = Instant::now();
            let rows: Vec<Vec<f32>> = windows.iter().map(|w| encoder.encode(w).unwrap()).collect();
            let first = started.elapsed().as_secs_f32();
            let started = Instant::now();
            for window in &windows {
                encoder.encode(window).unwrap();
            }
            let again = started.elapsed().as_secs_f32() / windows.len() as f32;
            println!(
                "coreml-{units}: load {loaded:.2} s, first pass {first:.3} s, then {again:.3} s a window"
            );
            report(&format!("coreml-{units}"), &rows);
            let check = Whisper::check_fast_encoder(&dir, &encoder, &windows).unwrap();
            println!("coreml-{units} against our check encoder: {check:?}");
            let probe = Whisper::mel_windows(&Whisper::probe_samples(), 1);
            let check = Whisper::check_fast_encoder(&dir, &encoder, &probe).unwrap();
            println!("coreml-{units} against our check encoder on the probe: {check:?}");
        }
        return;
    }

    let started = Instant::now();
    let model = match mode.as_str() {
        "cpu" => Whisper::load(&dir, Precision::Bytes).unwrap(),
        "float" => Whisper::load(&dir, Precision::Float).unwrap(),
        "gpu" => Whisper::on_gpu(&dir).unwrap(),
        coreml => Whisper::with_fast_encoder(
            &dir,
            Box::new(CoreMlEncoder::load(&path(), units_of(coreml)).unwrap()),
        )
        .unwrap(),
    };
    let load = started.elapsed().as_secs_f32();
    let mut stages = WhisperStages::default();
    let started = Instant::now();
    let heard = model.recognize_timed(&pcm, &mut stages, &|| false).unwrap();
    let total = started.elapsed().as_secs_f32();
    let words: Vec<_> = heard.iter().flat_map(|u| u.words.iter()).collect();
    println!(
        "{mode} ({}): load {load:.2} s, {seconds} s heard in {total:.2} s: mel {:.2}, encoder {:.2} ({} windows, {:.3} a window), decoder {:.2}, words {:.2}; {} words",
        model.engine(),
        stages.mel.as_secs_f32(),
        stages.encoder.as_secs_f32(),
        stages.windows,
        stages.encoder.as_secs_f32() / stages.windows.max(1) as f32,
        stages.decoder.as_secs_f32(),
        stages.words.as_secs_f32(),
        words.len(),
    );
    for word in words {
        println!("WORD {} {} {}", word.start_ms, word.end_ms, word.text);
    }
}

#[cfg(not(target_vendor = "apple"))]
fn main() {}
