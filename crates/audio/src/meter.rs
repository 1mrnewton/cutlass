//! Loudness and peaks of a mix, measured as ITU-R BS.1770-4 and EBU R128
//! (Tech 3341 and 3342) describe.
//!
//! Each channel is K-weighted (a high shelf, then a high-pass), squared and
//! summed in 100 ms steps. Four steps make a 400 ms momentary block and 30 a
//! 3 s short-term one. Integrated loudness gates the momentary blocks at
//! -70 LUFS and then 10 LU under their mean; the loudness range takes the
//! short-term values gated at -70 LUFS and 20 LU under their mean, from the
//! 10th to the 95th percentile. The true peak is read from the signal
//! oversampled four times (twice from 96 kHz), as BS.1770-4 Annex 2 asks.

use std::collections::VecDeque;

use cutlass_codec::access::Channel;

use crate::Error;

/// What a [`Meter`] measured. Loudness is in LUFS, the range in LU and
/// peaks as linear sample values, where 1.0 is full scale. A loudness is
/// `None` when nothing long or loud enough was measured: integrated and
/// momentary loudness need 400 ms, the short-term values and range 3 s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    pub integrated: Option<f64>,
    pub range: Option<f64>,
    pub momentary_max: Option<f64>,
    pub short_term_max: Option<f64>,
    pub sample_peak: f64,
    pub true_peak: f64,
    /// Samples, counted per channel, past full scale.
    pub over: u64,
    /// Seconds measured.
    pub seconds: f64,
}

/// The weight BS.1770-4 gives a channel's energy: none for the LFE, 1.41
/// (+1.5 dB) for the surrounds beside and behind, 1 for the rest.
#[must_use]
pub fn channel_weight(channel: Channel) -> f64 {
    match channel {
        Channel::Lfe => 0.0,
        Channel::BackLeft | Channel::BackRight | Channel::SideLeft | Channel::SideRight => 1.41,
        _ => 1.0,
    }
}

/// The loudness offset of BS.1770: a 997 Hz full-scale sine in one front
/// channel reads -3.01 LUFS.
const OFFSET: f64 = -0.691;
const ABSOLUTE_GATE: f64 = -70.0;
/// Taps on each side of an oversampled point.
pub(crate) const HALF_TAPS: usize = 6;

/// Measures interleaved PCM pushed to it in any size of pieces.
pub struct Meter {
    weights: Vec<f64>,
    filters: Vec<KWeight>,
    step: usize,
    in_step: usize,
    step_energy: f64,
    steps: VecDeque<f64>,
    blocks: Vec<f64>,
    short: Vec<f64>,
    momentary_max: f64,
    short_max: f64,
    sample_peak: f64,
    over: u64,
    frames: u64,
    rate: u32,
    oversampler: Oversampler,
}

impl Meter {
    /// A meter for PCM at `rate` with one weight per channel, in the
    /// buffer's order (see [`channel_weight`]).
    ///
    /// # Errors
    ///
    /// [`Error::Rate`] for a rate under 10 Hz, and [`Error::Layout`] for no
    /// channels.
    pub fn new(rate: u32, weights: &[f64]) -> Result<Self, Error> {
        if rate < 10 {
            return Err(Error::Rate);
        }
        if weights.is_empty() {
            return Err(Error::Layout);
        }
        let step = usize::try_from(rate.div_ceil(10)).map_err(|_| Error::Rate)?;
        Ok(Self {
            weights: weights.to_vec(),
            filters: vec![KWeight::new(f64::from(rate)); weights.len()],
            step,
            in_step: 0,
            step_energy: 0.0,
            steps: VecDeque::with_capacity(30),
            blocks: Vec::new(),
            short: Vec::new(),
            momentary_max: 0.0,
            short_max: 0.0,
            sample_peak: 0.0,
            over: 0,
            frames: 0,
            rate,
            oversampler: Oversampler::new(rate, weights.len()),
        })
    }

    /// Measure the next frames of `samples`, interleaved.
    ///
    /// # Errors
    ///
    /// [`Error::Layout`] when the length is not a whole number of frames,
    /// and [`Error::NonFinite`] for a sample that is not a finite number;
    /// nothing of that piece is measured.
    pub fn push(&mut self, samples: &[f32]) -> Result<(), Error> {
        let channels = self.weights.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(Error::Layout);
        }
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(Error::NonFinite);
        }
        for frame in samples.chunks_exact(channels) {
            let mut energy = 0.0;
            for (channel, &sample) in frame.iter().enumerate() {
                let value = f64::from(sample);
                let size = value.abs();
                self.sample_peak = self.sample_peak.max(size);
                if size > 1.0 {
                    self.over += 1;
                }
                let weighted = self.filters[channel].run(value);
                energy += self.weights[channel] * weighted * weighted;
                self.oversampler.push(channel, value);
            }
            self.step_energy += energy;
            self.in_step += 1;
            self.frames += 1;
            if self.in_step == self.step {
                self.end_step();
            }
        }
        Ok(())
    }

    fn end_step(&mut self) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "a step is a few thousand samples"
        )]
        let mean = self.step_energy / self.step as f64;
        self.step_energy = 0.0;
        self.in_step = 0;
        if self.steps.len() == 30 {
            self.steps.pop_front();
        }
        self.steps.push_back(mean);
        if self.steps.len() >= 4 {
            let block = self.steps.iter().rev().take(4).sum::<f64>() / 4.0;
            self.blocks.push(block);
            self.momentary_max = self.momentary_max.max(block);
        }
        if self.steps.len() == 30 {
            let short = self.steps.iter().sum::<f64>() / 30.0;
            self.short.push(short);
            self.short_max = self.short_max.max(short);
        }
    }

    /// What was measured so far.
    #[must_use]
    pub fn levels(&self) -> Levels {
        Levels {
            integrated: integrated(&self.blocks),
            range: range(&self.short),
            momentary_max: (!self.blocks.is_empty()).then(|| lufs(self.momentary_max)),
            short_term_max: (!self.short.is_empty()).then(|| lufs(self.short_max)),
            sample_peak: self.sample_peak,
            true_peak: self.oversampler.peak.max(self.sample_peak),
            over: self.over,
            #[expect(clippy::cast_precision_loss, reason = "seconds for a reading")]
            seconds: self.frames as f64 / f64::from(self.rate),
        }
    }
}

/// Loudness of a mean weighted energy.
fn lufs(energy: f64) -> f64 {
    if energy <= 0.0 {
        f64::NEG_INFINITY
    } else {
        OFFSET + 10.0 * energy.log10()
    }
}

/// The energy a loudness has.
fn energy(lufs: f64) -> f64 {
    10f64.powf((lufs - OFFSET) / 10.0)
}

/// Mean of the energies at or above `gate`, or `None` when none are.
fn gated_mean(values: &[f64], gate: f64) -> Option<f64> {
    let (sum, count) = values
        .iter()
        .filter(|&&value| value >= gate)
        .fold((0.0, 0u32), |(sum, count), value| (sum + value, count + 1));
    (count > 0).then(|| sum / f64::from(count))
}

fn integrated(blocks: &[f64]) -> Option<f64> {
    let absolute = energy(ABSOLUTE_GATE);
    let relative = gated_mean(blocks, absolute)? * 0.1;
    gated_mean(blocks, absolute.max(relative)).map(lufs)
}

fn range(short: &[f64]) -> Option<f64> {
    let absolute = energy(ABSOLUTE_GATE);
    let relative = gated_mean(short, absolute)? * 0.01;
    let gate = absolute.max(relative);
    let mut kept: Vec<f64> = short
        .iter()
        .filter(|&&value| value >= gate)
        .map(|&value| lufs(value))
        .collect();
    kept.sort_by(f64::total_cmp);
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a percentile's index among the kept values"
    )]
    let at = |part: f64| kept[((kept.len() - 1) as f64 * part).round() as usize];
    Some(at(0.95) - at(0.10))
}

/// The two-stage K-weighting filter, its coefficients derived for the
/// sample rate from BS.1770's 48 kHz ones (the derivation libebur128 uses).
#[derive(Clone)]
struct KWeight {
    shelf: Biquad,
    high_pass: Biquad,
}

impl KWeight {
    fn new(rate: f64) -> Self {
        let pi = std::f64::consts::PI;
        let (f0, gain, q) = (
            1_681.974_450_955_533,
            3.999_843_853_973_347,
            0.707_175_236_955_419_6,
        );
        let k = (pi * f0 / rate).tan();
        let vh = 10f64.powf(gain / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0 = 1.0 + k / q + k * k;
        let shelf = Biquad::new(
            [
                (vh + vb * k / q + k * k) / a0,
                2.0 * (k * k - vh) / a0,
                (vh - vb * k / q + k * k) / a0,
            ],
            [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        );
        let (f0, q) = (38.135_470_876_024_44, 0.500_327_037_323_877_3);
        let k = (pi * f0 / rate).tan();
        let a0 = 1.0 + k / q + k * k;
        let high_pass = Biquad::new(
            [1.0, -2.0, 1.0],
            [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        );
        Self { shelf, high_pass }
    }

    fn run(&mut self, value: f64) -> f64 {
        self.high_pass.run(self.shelf.run(value))
    }
}

/// A direct form II biquad.
#[derive(Clone)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 2]) -> Self {
        Self { b, a, z: [0.0; 2] }
    }

    fn run(&mut self, value: f64) -> f64 {
        let w = value - self.a[0] * self.z[0] - self.a[1] * self.z[1];
        let out = self.b[0] * w + self.b[1] * self.z[0] + self.b[2] * self.z[1];
        self.z = [w, self.z[0]];
        out
    }
}

/// Reads the signal between its samples: each channel's last samples
/// through a Hann-windowed sinc, at a few points between two samples.
struct Oversampler {
    /// Per point after the sample, the taps over the last `2 * HALF_TAPS`
    /// samples, oldest first; each row's taps sum to 1.
    taps: Vec<[f64; 2 * HALF_TAPS]>,
    history: Vec<[f64; 2 * HALF_TAPS]>,
    peak: f64,
}

/// The taps that read a signal between its samples, as BS.1770-4 Annex 2
/// asks for a true peak: one row per point between two samples (three
/// below 96 kHz, one below 192 kHz, none above), each a Hann-windowed
/// sinc over the last `2 * HALF_TAPS` samples, oldest first, whose taps
/// sum to 1. A row read after sample `n` lands between samples
/// `n - HALF_TAPS` and `n - HALF_TAPS + 1`.
pub(crate) fn interpolation_taps(rate: u32) -> Vec<[f64; 2 * HALF_TAPS]> {
    let points: u32 = match rate {
        0..96_000 => 4,
        96_000..192_000 => 2,
        _ => 1,
    };
    let pi = std::f64::consts::PI;
    let half = f64::from(u32::try_from(HALF_TAPS).unwrap_or(6));
    (1..points)
        .map(|point| {
            // The point sits `fraction` past the sample HALF_TAPS back.
            let fraction = f64::from(point) / f64::from(points);
            let mut row = [0.0; 2 * HALF_TAPS];
            let mut index = 0.0;
            for tap in &mut row {
                let offset = fraction + half - 1.0 - index;
                let sinc = (pi * offset).sin() / (pi * offset);
                let window = 0.5 * (1.0 + (pi * offset / half).cos());
                *tap = sinc * window;
                index += 1.0;
            }
            let sum: f64 = row.iter().sum();
            row.map(|tap| tap / sum)
        })
        .collect()
}

impl Oversampler {
    fn new(rate: u32, channels: usize) -> Self {
        let taps = interpolation_taps(rate);
        Self {
            taps,
            history: vec![[0.0; 2 * HALF_TAPS]; channels],
            peak: 0.0,
        }
    }

    fn push(&mut self, channel: usize, value: f64) {
        let history = &mut self.history[channel];
        history.copy_within(1.., 0);
        history[2 * HALF_TAPS - 1] = value;
        for row in &self.taps {
            let point: f64 = row
                .iter()
                .zip(history.iter())
                .map(|(tap, sample)| tap * sample)
                .sum();
            self.peak = self.peak.max(point.abs());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Meter, channel_weight};
    use cutlass_codec::access::Channel;

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "test signals"
    )]
    fn sine(rate: u32, hz: f64, amplitude: f64, seconds: f64, phase: f64) -> Vec<f32> {
        let count = (f64::from(rate) * seconds) as usize;
        (0..count)
            .map(|index| {
                let time = index as f64 / f64::from(rate);
                (amplitude * (2.0 * std::f64::consts::PI * hz * time + phase).sin()) as f32
            })
            .collect()
    }

    fn stereo(mono: &[f32]) -> Vec<f32> {
        mono.iter().flat_map(|&sample| [sample, sample]).collect()
    }

    fn at(db: f64) -> f64 {
        10f64.powf(db / 20.0)
    }

    #[test]
    fn a_full_scale_997_hz_sine_in_one_channel_reads_minus_3_lufs() {
        // BS.1770-4, 2.1: a 0 dB FS 997 Hz sine in the left, front channel
        // reads -3.01 LKFS.
        for rate in [44_100, 48_000] {
            let left = sine(rate, 997.0, 1.0, 5.0, 0.0);
            let samples: Vec<f32> = left.iter().flat_map(|&sample| [sample, 0.0]).collect();
            let mut meter = Meter::new(rate, &[1.0, 1.0]).unwrap();
            meter.push(&samples).unwrap();
            let levels = meter.levels();
            let integrated = levels.integrated.unwrap();
            assert!((integrated + 3.01).abs() < 0.02, "{rate}: {integrated}");
            assert!(levels.range.unwrap() < 0.1);
        }
    }

    #[test]
    fn tech_3341_case_one_reads_minus_23_lufs_in_stereo() {
        // EBU Tech 3341 test 1: a 1 kHz sine at -23 dBFS in both channels
        // for 20 s reads -23.0 LUFS momentary, short-term and integrated.
        let mut meter = Meter::new(48_000, &[1.0, 1.0]).unwrap();
        meter
            .push(&stereo(&sine(48_000, 1000.0, at(-23.0), 20.0, 0.0)))
            .unwrap();
        let levels = meter.levels();
        for value in [
            levels.integrated.unwrap(),
            levels.momentary_max.unwrap(),
            levels.short_term_max.unwrap(),
        ] {
            assert!((value + 23.0).abs() < 0.1, "{value}");
        }
    }

    #[test]
    fn the_gates_drop_silence_and_quiet_parts() {
        // EBU Tech 3341 test 3's shape: 10 s at -36 dBFS, 60 s of silence,
        // 10 s at -23: the relative gate leaves only the loud part.
        let mut meter = Meter::new(48_000, &[1.0, 1.0]).unwrap();
        meter
            .push(&stereo(&sine(48_000, 1000.0, at(-36.0), 10.0, 0.0)))
            .unwrap();
        meter.push(&vec![0.0; 48_000 * 2 * 60]).unwrap();
        meter
            .push(&stereo(&sine(48_000, 1000.0, at(-23.0), 10.0, 0.0)))
            .unwrap();
        let integrated = meter.levels().integrated.unwrap();
        assert!((integrated + 23.0).abs() < 0.1, "{integrated}");
    }

    #[test]
    fn the_range_spans_a_step_between_two_loudnesses() {
        // EBU Tech 3342 test 1: 20 s at -20 dBFS then 20 s at -30 reads
        // 10 LU.
        let mut meter = Meter::new(48_000, &[1.0, 1.0]).unwrap();
        for db in [-20.0, -30.0] {
            meter
                .push(&stereo(&sine(48_000, 1000.0, at(db), 20.0, 0.0)))
                .unwrap();
        }
        let range = meter.levels().range.unwrap();
        assert!((range - 10.0).abs() < 0.1, "{range}");
    }

    #[test]
    fn the_true_peak_finds_the_top_between_samples() {
        // A sine at a quarter of the rate, sampled 45 degrees off its top,
        // never has a sample above 0.707; its peak is 1.
        let samples = sine(48_000, 12_000.0, 1.0, 1.0, std::f64::consts::FRAC_PI_4);
        let mut meter = Meter::new(48_000, &[1.0]).unwrap();
        meter.push(&samples).unwrap();
        let levels = meter.levels();
        assert!((levels.sample_peak - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.001);
        assert!(
            (levels.true_peak - 1.0).abs() < 0.03,
            "{}",
            levels.true_peak
        );
        assert_eq!(levels.over, 0);
    }

    #[test]
    fn samples_past_full_scale_are_counted() {
        let mut meter = Meter::new(48_000, &[1.0, 1.0]).unwrap();
        meter.push(&[0.5, 1.5, -1.2, 0.9, 1.0, -1.0]).unwrap();
        let levels = meter.levels();
        assert_eq!(levels.over, 2);
        assert!((levels.sample_peak - 1.5).abs() < 1e-9);
        assert_eq!(levels.integrated, None);
    }

    #[test]
    fn broken_pieces_are_refused_and_silence_reads_as_nothing() {
        let mut meter = Meter::new(48_000, &[1.0, 1.0]).unwrap();
        assert!(meter.push(&[0.0, 0.0, 0.0]).is_err());
        assert!(meter.push(&[f32::NAN, 0.0]).is_err());
        meter.push(&vec![0.0; 48_000]).unwrap();
        let levels = meter.levels();
        assert_eq!(levels.integrated, None);
        assert_eq!(levels.momentary_max, Some(f64::NEG_INFINITY));
        assert!(Meter::new(0, &[1.0]).is_err());
        assert!(Meter::new(48_000, &[]).is_err());
    }

    #[test]
    fn the_lfe_is_left_out_and_surrounds_weigh_more() {
        assert!(channel_weight(Channel::Lfe).abs() < f64::EPSILON);
        assert!((channel_weight(Channel::SideLeft) - 1.41).abs() < f64::EPSILON);
        assert!((channel_weight(Channel::FrontCenter) - 1.0).abs() < f64::EPSILON);
    }
}
