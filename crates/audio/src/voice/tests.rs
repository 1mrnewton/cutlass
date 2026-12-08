//! The port against the author's own implementation.
//!
//! `tests/fixtures/dfn3-reference.f32` is what DeepFilterNet 0.5.6's
//! `df.enhance.enhance` (PyTorch, one thread) made of [`signal`], written
//! by `tools/deepfilternet-reference/reference.py`. The weights are not in
//! the repository: the tests that need them look in
//! `local-files/models/voice` beside it and skip without them, unless
//! [`REQUIRE`] is set.

use std::path::{Path, PathBuf};

use cutlass_ml::weights::Weights;

use super::*;

/// Set in a tagged run, the tests that need the weights fail when they are
/// missing instead of skipping.
const REQUIRE: &str = "CUTLASS_REQUIRE_VOICE_MODEL";

const REFERENCE: &[u8] = include_bytes!("../../tests/fixtures/dfn3-reference.f32");

fn local_models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/voice")
}

/// The weights: the prepared file the app keeps, or the author's
/// checkpoint as it comes out of the zip.
fn weights() -> Option<Weights> {
    let dir = local_models();
    for name in ["deepfilternet3.safetensors", "model_120.ckpt.best"] {
        let path = dir.join(name);
        if path.is_file() {
            return Some(Weights::read(&path).unwrap());
        }
    }
    assert!(
        std::env::var_os(REQUIRE).is_none(),
        "{REQUIRE} is set and there are no DeepFilterNet3 weights in {}",
        dir.display()
    );
    None
}

/// The reference script's input, made in the same order in 64-bit floats:
/// a buzzing vowel that comes and goes, with hiss and a 50 Hz hum.
fn signal() -> Vec<f32> {
    let rate = 48_000.0_f64;
    let mut phase = 0.0_f64;
    let mut state: u64 = 12_345;
    (0..36_000)
        .map(|i| {
            let t = f64::from(i) / rate;
            let f0 = 140.0 + 20.0 * (2.0 * std::f64::consts::PI * 3.0 * t).sin();
            phase += 2.0 * std::f64::consts::PI * f0 / rate;
            let mut voice = 0.0;
            for k in 1..31 {
                let f = f64::from(k) * f0;
                let gain = (-((f - 700.0) / 300.0).powi(2)).exp()
                    + 0.6 * (-((f - 1200.0) / 400.0).powi(2)).exp()
                    + 0.3 * (-((f - 2600.0) / 500.0).powi(2)).exp()
                    + 0.05;
                voice += gain / f64::from(k) * (f64::from(k) * phase).sin();
            }
            let envelope = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * 2.5 * t).cos());
            state = (state * 1_664_525 + 1_013_904_223) % (1 << 32);
            let hiss = 0.05 * (state as f64 / 4_294_967_296.0 - 0.5);
            let hum = 0.02 * (2.0 * std::f64::consts::PI * 50.0 * t).sin();
            (0.3 * voice * envelope + hiss + hum) as f32
        })
        .collect()
}

fn reference() -> Vec<f32> {
    REFERENCE
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
}

#[test]
fn the_port_matches_the_authors_output() {
    let Some(weights) = weights() else { return };
    let denoiser = Denoiser::new(&weights).unwrap();
    let ours = denoiser.denoise(&signal(), None, &mut |_| true).unwrap();
    let theirs = reference();
    assert_eq!(ours.len(), theirs.len());
    let worst = ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let error = rms(&ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| a - b)
        .collect::<Vec<_>>());
    // Float sums in another order and another FFT. Measured 9e-8 at worst
    // and 1.2e-8 RMS on a sound of 0.059 RMS.
    assert!(worst < 1e-5, "worst sample {worst}");
    assert!(error < 1e-6, "rms error {error}");
}

#[test]
fn chunks_carry_their_state_and_give_the_same_sound() {
    let Some(weights) = weights() else { return };
    let denoiser = Denoiser::new(&weights).unwrap();
    let input = signal();
    let whole = denoiser
        .denoise_in(&input, None, 10_000, &mut |_| true)
        .unwrap();
    let chunked = denoiser.denoise_in(&input, None, 7, &mut |_| true).unwrap();
    let worst = whole
        .iter()
        .zip(&chunked)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-5, "{worst}");
}

#[test]
fn the_noise_goes_and_a_limit_keeps_some() {
    let Some(weights) = weights() else { return };
    let denoiser = Denoiser::new(&weights).unwrap();
    // Hiss and hum alone, where the vowel is silent (around 0.4 s).
    let input = signal();
    let quiet = 19_000..20_000;
    let full = denoiser.denoise(&input, None, &mut |_| true).unwrap();
    let limited = denoiser.denoise(&input, Some(6.0), &mut |_| true).unwrap();
    let (heard, cut, kept) = (
        rms(&input[quiet.clone()]),
        rms(&full[quiet.clone()]),
        rms(&limited[quiet]),
    );
    assert!(cut < heard / 10.0, "{cut} of {heard}");
    // At most 6 dB down: about half of the noise stays.
    assert!(kept > heard * 0.45, "{kept} of {heard}");
}

#[test]
fn stopping_ends_the_run_and_silence_is_empty() {
    let Some(weights) = weights() else { return };
    let denoiser = Denoiser::new(&weights).unwrap();
    assert_eq!(
        denoiser.denoise(&signal(), None, &mut |_| false),
        Err(VoiceError::Stopped)
    );
    assert!(
        denoiser
            .denoise(&[], None, &mut |_| true)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn the_rest_and_the_voice_add_back_to_the_sound() {
    let Some(weights) = weights() else { return };
    let denoiser = Denoiser::new(&weights).unwrap();
    // Stereo at 44.1 kHz: each channel on its own, back at its rate.
    let mono = signal();
    let stereo: Vec<f32> = mono[..22_050].iter().flat_map(|x| [*x, x * 0.5]).collect();
    let voice = clean(&denoiser, &stereo, 2, 44_100, Clean::Voice, &mut |_| true).unwrap();
    let rest = clean(&denoiser, &stereo, 2, 44_100, Clean::Rest, &mut |_| true).unwrap();
    assert_eq!(voice.len(), stereo.len());
    // The resampler there and back loses a little at the top and the ends.
    let middle = 2_000..stereo.len() - 2_000;
    let worst = middle
        .map(|i| (voice[i] + rest[i] - stereo[i]).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst < 0.02, "{worst}");
}

#[test]
fn a_sound_that_is_not_whole_frames_or_not_finite_is_refused() {
    let Some(weights) = weights() else { return };
    let denoiser = Denoiser::new(&weights).unwrap();
    let refused = |samples: &[f32], channels, rate| {
        clean(
            &denoiser,
            samples,
            channels,
            rate,
            Clean::ReduceNoise,
            &mut |_| true,
        )
        .unwrap_err()
    };
    assert!(matches!(
        refused(&[0.0; 3], 2, 48_000),
        VoiceError::Sound(_)
    ));
    assert!(matches!(
        refused(&[0.0; 4], 0, 48_000),
        VoiceError::Sound(_)
    ));
    assert!(matches!(refused(&[0.0; 4], 2, 0), VoiceError::Sound(_)));
    assert!(matches!(
        refused(&[f32::NAN; 4], 2, 48_000),
        VoiceError::Sound(_)
    ));
}

#[test]
fn weights_of_another_model_are_refused() {
    assert_eq!(
        Denoiser::new(&Weights::default()).err(),
        Some(VoiceError::Weights)
    );
}

#[test]
fn the_checkpoint_prepares_to_weights_that_load_and_clean_alike() {
    let checkpoint = local_models().join("model_120.ckpt.best");
    if !checkpoint.is_file() {
        assert!(std::env::var_os(REQUIRE).is_none(), "{REQUIRE} is set");
        return;
    }
    let prepared = Denoiser::prepare(&std::fs::read(&checkpoint).unwrap()).unwrap();
    let dir = std::env::temp_dir().join(format!("cutlass-voice-prepare-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(VOICE_WEIGHTS), &prepared).unwrap();
    let loaded = Denoiser::load(&dir).unwrap();
    let direct = Denoiser::new(&Weights::read(&checkpoint).unwrap()).unwrap();
    let input: Vec<f32> = signal().into_iter().take(9_600).collect();
    let mut go = |_| true;
    assert_eq!(
        loaded.denoise(&input, None, &mut go).unwrap(),
        direct.denoise(&input, None, &mut go).unwrap()
    );
    std::fs::remove_dir_all(&dir).unwrap();
    // Not a checkpoint; a folder with none.
    assert_eq!(
        Denoiser::prepare(b"not a model").err(),
        Some(VoiceError::Weights)
    );
    assert_eq!(Denoiser::load(&dir).err(), Some(VoiceError::Weights));
}

#[test]
fn the_tools_set_their_limit_and_polish() {
    assert_eq!(Clean::ReduceNoise.limit_db(), None);
    assert_eq!(
        Clean::EnhanceVoice { intensity: 75.0 }.limit_db(),
        Some(22.5)
    );
    assert_eq!(Clean::EnhanceVoice { intensity: 75.0 }.polish(), 0.75);
    assert_eq!(Clean::Both { intensity: 150.0 }.polish(), 1.0);
    assert_eq!(Clean::Both { intensity: 50.0 }.limit_db(), None);
    assert_eq!(Clean::Voice.polish(), 0.0);
}

#[test]
#[ignore = "a timing run: a minute of sound, in a release build"]
fn a_minute_of_sound_cleans_well_under_real_time() {
    let Some(weights) = weights() else { return };
    let denoiser = Denoiser::new(&weights).unwrap();
    let mut minute = Vec::with_capacity(48_000 * 60);
    while minute.len() < 48_000 * 60 {
        minute.extend(signal());
    }
    minute.truncate(48_000 * 60);
    let started = std::time::Instant::now();
    let out = denoiser.denoise(&minute, None, &mut |_| true).unwrap();
    let took = started.elapsed();
    assert_eq!(out.len(), minute.len());
    // 3.5 s on an M5 Pro (8 Dec 2026); twice real time would be broken.
    assert!(took.as_secs_f32() < 30.0, "a minute took {took:?}");
}
