//! DeepFilterNet's short-time spectrum and the features its network reads,
//! written from the author's `libDF` (v0.5.6, `src/lib.rs` and
//! `src/transforms.rs`): a 960-point transform every 480 samples at 48 kHz
//! under a Vorbis window, 32 bands on the ERB scale, and two running
//! normalisations.

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

/// The rate the network hears.
pub const RATE: u32 = 48_000;
/// Transform size.
pub const FFT: usize = 960;
/// Samples between frames.
pub const HOP: usize = 480;
/// Bins in a frame.
pub const BINS: usize = FFT / 2 + 1;
/// ERB bands.
pub const BANDS: usize = 32;
/// The low bins the deep filter rewrites.
pub const DF_BINS: usize = 96;
/// The fewest bins in a band.
const MIN_BAND: usize = 2;
/// How much of the running means a new frame leaves: `exp(-hop / rate / 1 s)`
/// rounded to two places, as `df.utils.get_norm_alpha` rounds it.
const ALPHA: f32 = 0.99;
/// Where the band means start, the first band to the last.
const MEAN_START: [f32; 2] = [-60.0, -90.0];
/// Where the bin magnitudes start, the first bin to the last.
const UNIT_START: [f32; 2] = [0.001, 0.0001];

/// A complex bin.
pub type Bin = Complex<f32>;

fn freq_to_erb(hz: f32) -> f32 {
    9.265 * (hz / (24.7 * 9.265)).ln_1p()
}

fn erb_to_freq(erb: f32) -> f32 {
    24.7 * 9.265 * ((erb / 9.265).exp() - 1.0)
}

/// How many bins each band holds, lowest first: `libDF::erb_fb`.
#[must_use]
pub fn band_widths() -> [usize; BANDS] {
    let nyquist = (RATE / 2) as f32;
    let bin_width = RATE as f32 / FFT as f32;
    let low = freq_to_erb(0.0);
    let step = (freq_to_erb(nyquist) - low) / BANDS as f32;
    let mut widths = [0_usize; BANDS];
    let (mut previous, mut over) = (0_i64, 0_i64);
    for (index, width) in widths.iter_mut().enumerate() {
        let edge = erb_to_freq(low + (index + 1) as f32 * step);
        let bin = (edge / bin_width).round() as i64;
        let mut count = bin - previous - over;
        if count < MIN_BAND as i64 {
            over = MIN_BAND as i64 - count;
            count = MIN_BAND as i64;
        } else {
            over = 0;
        }
        *width = usize::try_from(count).unwrap_or(MIN_BAND);
        previous = bin;
    }
    widths[BANDS - 1] += 1;
    let total: usize = widths.iter().sum();
    widths[BANDS - 1] = widths[BANDS - 1].saturating_sub(total.saturating_sub(BINS));
    widths
}

/// The band of each bin.
#[must_use]
pub fn bin_bands() -> [usize; BINS] {
    let mut bands = [BANDS - 1; BINS];
    let mut bin = 0;
    for (band, width) in band_widths().into_iter().enumerate() {
        for slot in bands.iter_mut().skip(bin).take(width) {
            *slot = band;
        }
        bin += width;
    }
    bands
}

fn linspace<const N: usize>([first, last]: [f32; 2]) -> [f32; N] {
    let step = (last - first) / (N - 1) as f32;
    std::array::from_fn(|index| first + index as f32 * step)
}

/// The analysis and synthesis transforms and their overlap.
pub struct Stft {
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    window: [f32; FFT],
    /// The last half window of input.
    heard: [f32; FFT - HOP],
    /// The second half of the last frame put back, to add to the next.
    tail: [f32; FFT - HOP],
    scratch: Vec<Bin>,
    buffer: Vec<Bin>,
}

impl Default for Stft {
    fn default() -> Self {
        Self::new()
    }
}

impl Stft {
    #[must_use]
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(FFT);
        let inverse = planner.plan_fft_inverse(FFT);
        let scratch_len = forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len());
        let half = (FFT / 2) as f64;
        let window = std::array::from_fn(|index| {
            let sin = (0.5 * std::f64::consts::PI * (index as f64 + 0.5) / half).sin();
            (0.5 * std::f64::consts::PI * sin * sin).sin() as f32
        });
        Self {
            forward,
            inverse,
            window,
            heard: [0.0; FFT - HOP],
            tail: [0.0; FFT - HOP],
            scratch: vec![Bin::default(); scratch_len],
            buffer: vec![Bin::default(); FFT],
        }
    }

    /// The spectrum of the window that ends with `input`, [`HOP`] new
    /// samples, scaled as `libDF` scales its analysis.
    pub fn analyse(&mut self, input: &[f32; HOP], out: &mut [Bin; BINS]) {
        let (first, second) = self.window.split_at(FFT - HOP);
        for ((slot, sample), weight) in self.buffer.iter_mut().zip(&self.heard).zip(first) {
            *slot = Bin::new(sample * weight, 0.0);
        }
        for ((slot, sample), weight) in self.buffer[FFT - HOP..].iter_mut().zip(input).zip(second) {
            *slot = Bin::new(sample * weight, 0.0);
        }
        self.heard.rotate_left(HOP);
        let keep = self.heard.len() - HOP;
        self.heard[keep..].copy_from_slice(input);
        self.forward
            .process_with_scratch(&mut self.buffer, &mut self.scratch);
        let norm = (2 * HOP) as f32 / (FFT * FFT) as f32;
        for (slot, bin) in out.iter_mut().zip(&self.buffer) {
            *slot = bin * norm;
        }
    }

    /// [`HOP`] samples of sound back from `spectrum`, overlapped with the
    /// frame before. The imaginary parts at 0 Hz and at the top are not
    /// heard, as a real inverse transform ignores them.
    pub fn synthesise(&mut self, spectrum: &[Bin; BINS], out: &mut [f32; HOP]) {
        self.buffer[0] = Bin::new(spectrum[0].re, 0.0);
        self.buffer[BINS - 1] = Bin::new(spectrum[BINS - 1].re, 0.0);
        for bin in 1..BINS - 1 {
            self.buffer[bin] = spectrum[bin];
            self.buffer[FFT - bin] = spectrum[bin].conj();
        }
        self.inverse
            .process_with_scratch(&mut self.buffer, &mut self.scratch);
        let (first, second) = self.buffer.split_at(HOP);
        for (((slot, bin), weight), tail) in
            out.iter_mut().zip(first).zip(&self.window).zip(&self.tail)
        {
            *slot = bin.re * weight + tail;
        }
        for ((slot, bin), weight) in self.tail.iter_mut().zip(second).zip(&self.window[HOP..]) {
            *slot = bin.re * weight;
        }
    }
}

/// The two running normalisations the features go through.
pub struct Features {
    means: [f32; BANDS],
    units: [f32; DF_BINS],
    widths: [usize; BANDS],
}

impl Default for Features {
    fn default() -> Self {
        Self::new()
    }
}

impl Features {
    #[must_use]
    pub fn new() -> Self {
        Self {
            means: linspace(MEAN_START),
            units: linspace(UNIT_START),
            widths: band_widths(),
        }
    }

    /// The band energies in decibels less their running mean, over 40, and
    /// the low bins over the root of their running magnitude, as the real
    /// parts then the imaginary parts.
    pub fn push(&mut self, spectrum: &[Bin; BINS], bands: &mut [f32], low: &mut [f32]) {
        let mut bin = 0;
        for ((slot, mean), width) in bands.iter_mut().zip(&mut self.means).zip(self.widths) {
            let share = 1.0 / width as f32;
            let mut power = 0.0;
            for value in &spectrum[bin..bin + width] {
                power += (value.re * value.re + value.im * value.im) * share;
            }
            bin += width;
            let decibels = (power + 1e-10).log10() * 10.0;
            *mean = decibels * (1.0 - ALPHA) + *mean * ALPHA;
            *slot = (decibels - *mean) / 40.0;
        }
        let (real, imaginary) = low.split_at_mut(DF_BINS);
        for (index, unit) in self.units.iter_mut().enumerate() {
            let value = spectrum[index];
            *unit = value.norm() * (1.0 - ALPHA) + *unit * ALPHA;
            let root = unit.sqrt();
            real[index] = value.re / root;
            imaginary[index] = value.im / root;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bands_cover_every_bin_and_widen_upwards() {
        let widths = band_widths();
        assert_eq!(widths.iter().sum::<usize>(), BINS);
        assert!(widths.iter().all(|width| *width >= MIN_BAND));
        assert!(widths[BANDS - 1] > widths[0]);
        // libDF's own table for 48 kHz, 960 points, 32 bands.
        assert_eq!(
            widths,
            [
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24,
                28, 31, 37, 42, 50, 56, 67
            ]
        );
        assert_eq!(bin_bands()[0], 0);
        assert_eq!(bin_bands()[BINS - 1], BANDS - 1);
    }

    #[test]
    fn analysis_then_synthesis_gives_the_sound_back_one_hop_late() {
        let mut stft = Stft::new();
        let input: Vec<f32> = (0..HOP * 12)
            .map(|index| ((index * 7919) % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        let mut output = Vec::new();
        let mut spectrum = [Bin::default(); BINS];
        let mut frame = [0.0; HOP];
        for chunk in input.as_chunks::<HOP>().0 {
            stft.analyse(chunk, &mut spectrum);
            stft.synthesise(&spectrum, &mut frame);
            output.extend_from_slice(&frame);
        }
        for (index, sample) in input[..input.len() - HOP].iter().enumerate() {
            assert!((output[index + HOP] - sample).abs() < 1e-5, "{index}");
        }
    }
}
