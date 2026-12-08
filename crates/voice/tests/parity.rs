//! Kokoro on Cutlass's engine against the official implementation.
//!
//! `tests/reference/` holds what hexgrad's `kokoro` (commit dfb907a, the
//! weights at Hugging Face revision f3ff357, torch 2.9.1 on the CPU) gave
//! for a fixed phoneme input and voice, with its two random sources (the
//! harmonic source's starting phases and noise) set to zero: the token
//! lengths, the pitch and loudness curves, and the samples. How it was
//! made is in `tests/reference/README.md`. The test needs the model
//! beside the repository in `local-files/kokoro-82m`, and passes saying
//! so without it.

use std::path::{Path, PathBuf};
use std::time::Instant;

use cutlass_voice::{Kokoro, Noise, Voice};

fn folder() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/kokoro-82m");
    dir.join("kokoro-v1_0.pth").is_file().then_some(dir)
}

fn reference(name: &str) -> std::io::Result<(serde_json::Value, Vec<f32>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference");
    let meta = serde_json::from_slice(&std::fs::read(dir.join(format!("{name}.json")))?)?;
    let bytes = std::fs::read(dir.join(format!("{name}.f32")))?;
    let samples = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok((meta, samples))
}

#[test]
fn the_sound_matches_the_official_model() {
    let Some(dir) = folder() else {
        return;
    };
    let started = Instant::now();
    let model = Kokoro::load(&dir.join("kokoro-v1_0.pth")).unwrap();
    let loaded = started.elapsed();
    let (meta, want) = reference("hello").unwrap();
    let voice = Voice::read(&dir.join(format!("{}.pt", meta["voice"].as_str().unwrap()))).unwrap();
    let phonemes = meta["phonemes"].as_str().unwrap();
    let started = Instant::now();
    let spoken = model
        .speak(
            phonemes,
            &voice,
            meta["speed"].as_f64().unwrap() as f32,
            Noise::Off,
            &|| false,
        )
        .unwrap();
    let took = started.elapsed();
    let durations: Vec<usize> = meta["durations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(spoken.durations, durations, "token lengths");
    for (curve, ours) in [("f0", &spoken.f0), ("n", &spoken.n)] {
        let theirs: Vec<f32> = meta[curve]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(ours.len(), theirs.len(), "{curve} length");
        let worst = ours
            .iter()
            .zip(&theirs)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        println!("{curve}: largest difference {worst:.2e}");
        assert!(worst < 0.05, "{curve}: largest difference {worst}");
    }
    assert_eq!(spoken.samples.len(), want.len());
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = spoken
        .samples
        .iter()
        .zip(&want)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let seconds = want.len() as f64 / 24_000.0;
    println!(
        "load {loaded:?}, {seconds:.2} s of speech in {took:?} (real-time factor {:.3}); \
         largest sample difference {worst:.2e} of a peak of {peak:.3}",
        took.as_secs_f64() / seconds
    );
    // The samples themselves cannot match: in breathy and silent stretches
    // the vocoder's STFT holds bins near zero whose phase is arbitrary, and
    // the network amplifies it. The official code's own two STFT paths
    // (complex and convolutional) differ by 0.69 spectral convergence and
    // 0.26 log magnitude on this input. So the check is on the spectrum, at
    // three window sizes: ours measured 0.07 to 0.08 and 0.15 to 0.16.
    for size in [512, 1024, 2048] {
        let (convergence, log) = spectral(&spoken.samples, &want, size);
        println!("window {size}: spectral convergence {convergence:.3}, log magnitude {log:.3}");
        assert!(
            convergence < 0.15,
            "window {size}: spectral convergence {convergence}"
        );
        assert!(log < 0.25, "window {size}: log magnitude {log}");
    }
}

/// Spectral convergence (the norm of the magnitude difference over the
/// reference's) and the mean absolute log-magnitude difference, over Hann
/// windows of `size` a quarter apart.
fn spectral(ours: &[f32], theirs: &[f32], size: usize) -> (f64, f64) {
    let hop = size / 4;
    let bins = size / 2 + 1;
    let window: Vec<f64> = (0..size)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (size - 1) as f64).cos())
        .collect();
    let (cos, sin): (Vec<f64>, Vec<f64>) = (0..size)
        .map(|i| {
            let a = -2.0 * std::f64::consts::PI * i as f64 / size as f64;
            (a.cos(), a.sin())
        })
        .unzip();
    let magnitudes = |x: &[f32], start: usize| -> Vec<f64> {
        (0..bins)
            .map(|k| {
                let (mut re, mut im) = (0.0, 0.0);
                for i in 0..size {
                    let v = f64::from(x[start + i]) * window[i];
                    let at = (i * k) % size;
                    re += v * cos[at];
                    im += v * sin[at];
                }
                re.hypot(im)
            })
            .collect()
    };
    let (mut difference, mut reference, mut log, mut count) = (0.0, 0.0, 0.0, 0usize);
    let mut start = 0;
    while start + size < theirs.len() {
        let (a, b) = (magnitudes(ours, start), magnitudes(theirs, start));
        for (a, b) in a.iter().zip(&b) {
            difference += (a - b).powi(2);
            reference += b * b;
            log += ((a + 1e-5).ln() - (b + 1e-5).ln()).abs();
            count += 1;
        }
        start += hop;
    }
    ((difference / reference).sqrt(), log / count as f64)
}
