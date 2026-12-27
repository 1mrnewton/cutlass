//! Whisper's log-mel front, as OpenAI's `log_mel_spectrogram` makes it:
//! a centred 400-point STFT with a periodic Hann window and reflected
//! edges, every 160 samples, its power through 128 Slaney mel filters,
//! then `log10`, floored 8 below the clip's loudest value and scaled to
//! `(x + 4) / 4`. The clip is padded with 30 s of silence first, as
//! OpenAI's `transcribe` does, so its last window is whole.

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

/// Samples a second.
pub(crate) const RATE: usize = 16_000;
/// Samples between frames.
pub(crate) const HOP: usize = 160;
/// Points in a frame's transform.
const POINTS: usize = 400;
/// Frequency bins kept: `POINTS / 2 + 1`.
const BINS: usize = POINTS / 2 + 1;
/// Mel filters.
pub(crate) const MELS: usize = 128;
/// Frames in the encoder's window: 30 s.
pub(crate) const WINDOW: usize = 3_000;

/// The log-mel frames of a clip and how many of them hold the clip.
pub(crate) struct Mel {
    /// `frames` rows of [`MELS`] values.
    pub(crate) values: Vec<f32>,
    /// Rows that hold the clip itself.
    pub(crate) content: usize,
}

impl Mel {
    /// The [`WINDOW`] frames from `start`, each [`MELS`] values: `size`
    /// of them read, zeros after, as OpenAI's `pad_or_trim` pads.
    pub(crate) fn window(&self, start: usize, size: usize) -> Vec<f32> {
        let mut out = vec![0.0; WINDOW * MELS];
        let from = (start * MELS).min(self.values.len());
        let to = ((start + size.min(WINDOW)) * MELS).min(self.values.len());
        if let (Some(part), Some(out)) = (self.values.get(from..to), out.get_mut(..to - from)) {
            out.copy_from_slice(part);
        }
        out
    }
}

fn window() -> &'static [f32] {
    static WINDOW: OnceLock<Vec<f32>> = OnceLock::new();
    WINDOW.get_or_init(|| {
        (0..POINTS)
            .map(|at| {
                let turn = std::f64::consts::TAU * at as f64 / POINTS as f64;
                (0.5 - 0.5 * turn.cos()) as f32
            })
            .collect()
    })
}

/// One mel filter: its first bin and its weights from there.
struct Filter {
    first: usize,
    weights: Vec<f32>,
}

fn hz_to_mel(hz: f64) -> f64 {
    const STEP: f64 = 200.0 / 3.0;
    const LOG_START: f64 = 1_000.0;
    let log_step = 6.4f64.ln() / 27.0;
    if hz >= LOG_START {
        LOG_START / STEP + (hz / LOG_START).ln() / log_step
    } else {
        hz / STEP
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    const STEP: f64 = 200.0 / 3.0;
    const LOG_START: f64 = 1_000.0;
    let log_step = 6.4f64.ln() / 27.0;
    let start = LOG_START / STEP;
    if mel >= start {
        LOG_START * (log_step * (mel - start)).exp()
    } else {
        mel * STEP
    }
}

/// librosa's `filters.mel(sr=16000, n_fft=400, n_mels=128)`: Slaney's mel
/// scale and area-normalised triangles, which OpenAI stores.
fn filters() -> &'static [Filter] {
    static FILTERS: OnceLock<Vec<Filter>> = OnceLock::new();
    FILTERS.get_or_init(|| {
        let top = hz_to_mel(RATE as f64 / 2.0);
        let edges: Vec<f64> = (0..MELS + 2)
            .map(|at| mel_to_hz(top * at as f64 / (MELS + 1) as f64))
            .collect();
        edges
            .windows(3)
            .map(|edge| {
                let (left, centre, right) = (edge[0], edge[1], edge[2]);
                let norm = 2.0 / (right - left);
                let weights: Vec<(usize, f32)> = (0..BINS)
                    .filter_map(|bin| {
                        let hz = bin as f64 * RATE as f64 / POINTS as f64;
                        let lower = (hz - left) / (centre - left);
                        let upper = (right - hz) / (right - centre);
                        let weight = lower.min(upper).max(0.0) * norm;
                        (weight > 0.0).then_some((bin, weight as f32))
                    })
                    .collect();
                let first = weights.first().map_or(0, |(bin, _)| *bin);
                Filter {
                    first,
                    weights: weights.into_iter().map(|(_, weight)| weight).collect(),
                }
            })
            .collect()
    })
}

/// The power of frame `frame` of `samples`, centred on sample
/// `frame * HOP`, with the edges reflected.
fn power(
    samples: &[f32],
    frame: usize,
    fft: &Arc<dyn Fft<f32>>,
    buffer: &mut [Complex<f32>],
    out: &mut [f32; BINS],
) {
    let last = samples.len().saturating_sub(1) as isize;
    let origin = (frame * HOP) as isize - (POINTS / 2) as isize;
    for ((at, bin), weight) in buffer.iter_mut().enumerate().zip(window()) {
        let mut at = origin + at as isize;
        if at < 0 {
            at = -at;
        }
        if at > last {
            at = 2 * last - at;
        }
        let sample = usize::try_from(at)
            .ok()
            .and_then(|at| samples.get(at))
            .copied()
            .unwrap_or_default();
        *bin = Complex::new(sample * weight, 0.0);
    }
    fft.process(buffer);
    for (out, bin) in out.iter_mut().zip(buffer.iter()) {
        *out = bin.norm_sqr();
    }
}

/// The log-mel frames of 16 kHz `samples`.
pub(crate) fn log_mel(samples: &[f32]) -> Mel {
    let mut padded = samples.to_vec();
    padded.resize(samples.len() + WINDOW * HOP, 0.0);
    // torch.stft's centred frames, less the last one.
    let frames = padded.len() / HOP;
    let fft = FftPlanner::new().plan_fft_forward(POINTS);
    let bank = filters();
    let mut values = vec![0.0f32; frames * MELS];
    values.par_chunks_mut(MELS).enumerate().for_each_init(
        || (vec![Complex::new(0.0, 0.0); POINTS], [0.0f32; BINS]),
        |(buffer, spectrum), (frame, out)| {
            power(&padded, frame, &fft, buffer, spectrum);
            for (out, filter) in out.iter_mut().zip(bank) {
                let sum = spectrum
                    .get(filter.first..)
                    .unwrap_or_default()
                    .iter()
                    .zip(&filter.weights)
                    .fold(0.0f32, |sum, (power, weight)| power.mul_add(*weight, sum));
                *out = sum.max(1e-10).log10();
            }
        },
    );
    let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = top - 8.0;
    values
        .par_iter_mut()
        .for_each(|value| *value = (value.max(floor) + 4.0) / 4.0);
    Mel {
        values,
        content: samples.len() / HOP,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The filters whisper.cpp keeps in its model file, which its converter
    /// copied from OpenAI's `mel_filters.npz`.
    #[test]
    fn the_filters_are_openais() {
        // The home folder as this run finds it: Windows sets no `HOME` for
        // the build to read.
        let path = std::env::home_dir()
            .unwrap_or_default()
            .join("models/whisper/ggml-large-v3-turbo.bin");
        let Ok(bytes) = std::fs::read(&path) else {
            crate::weights_missing("the whisper.cpp model");
            return;
        };
        let word = |at: usize| {
            let mut four = [0; 4];
            four.copy_from_slice(&bytes[at..at + 4]);
            four
        };
        assert_eq!(i32::from_le_bytes(word(48)), MELS as i32);
        assert_eq!(i32::from_le_bytes(word(52)), BINS as i32);
        let mut worst = 0.0f32;
        for (mel, filter) in filters().iter().enumerate() {
            for bin in 0..BINS {
                let want = f32::from_le_bytes(word(56 + 4 * (mel * BINS + bin)));
                let got = bin
                    .checked_sub(filter.first)
                    .and_then(|at| filter.weights.get(at))
                    .copied()
                    .unwrap_or_default();
                worst = worst.max((got - want).abs());
            }
        }
        assert!(worst < 1e-8, "off by {worst}");
    }

    #[test]
    fn a_second_has_a_hundred_frames_and_thirty_seconds_more() {
        let tone: Vec<f32> = (0..RATE)
            .map(|at| (std::f32::consts::TAU * 1_000.0 * at as f32 / RATE as f32).sin())
            .collect();
        let mel = log_mel(&tone);
        assert_eq!(mel.content, 100);
        let frames = 100 + WINDOW;
        assert_eq!(mel.values.len(), frames * MELS);
        // The loudest value is 4 / 4 + log10 of the peak: 1000 Hz sits in
        // the filters around 1 kHz, and the silence is 8 below the peak.
        let row = &mel.values[50 * MELS..51 * MELS];
        let loudest =
            row.iter().enumerate().fold(
                (0, f32::MIN),
                |best, (at, v)| if *v > best.1 { (at, *v) } else { best },
            );
        let centre = mel_to_hz(hz_to_mel(8_000.0) * (loudest.0 + 1) as f64 / (MELS + 1) as f64);
        assert!((centre - 1_000.0).abs() < 60.0, "peak at {centre} Hz");
        let quiet = mel.values[(frames - 1) * MELS];
        assert!(
            (loudest.1 - quiet - 2.0).abs() < 1e-5,
            "{} and {quiet}",
            loudest.1
        );
    }
}
