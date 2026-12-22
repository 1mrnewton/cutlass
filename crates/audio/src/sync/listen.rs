//! A recording reduced to what matching needs: one channel at
//! [`RATE`] samples a second.
//!
//! The sound comes in pieces of any size at any rate. It passes two
//! Kaiser-windowed low-pass filters: a short one that drops most of the
//! samples, then a sharp one that lands on [`RATE`] exactly. Nothing above
//! the new Nyquist folds back, and the place of every sample is worked out
//! in whole numbers, so an hour in, the clock has not slipped.

/// Samples a second kept of a recording. Speech and most music have what
/// tells one moment from another below 2 kHz.
pub(super) const RATE: u32 = 4_000;
/// The longest recording that is matched, in seconds: twelve hours.
const LONGEST_SECONDS: u64 = 12 * 60 * 60;
/// Rates outside these are not sound this can use.
const LEAST_RATE: u32 = 1_000;
const MOST_RATE: u32 = 768_000;
/// Kaiser beta for 60 dB of stop band.
const BETA: f64 = 5.65;
/// Positions between two input samples a filter is worked out for, at most.
const MOST_PHASES: u64 = 512;
/// Input a filter is done with is dropped once there is this much of it.
const DROP: usize = 1 << 16;

/// Takes a recording's mono samples in order, in pieces of any size.
#[derive(Clone, Debug)]
pub struct Listener {
    rate: u32,
    seen: u64,
    too_long: bool,
    /// Drops most samples of a high rate. `None` for a low one.
    first: Option<Stage>,
    second: Stage,
    kept: Kept,
    /// The highest frequency that comes through whole.
    top: f32,
}

/// What a [`Listener`] heard, ready for [`match_sound`](super::match_sound).
#[derive(Clone, Debug)]
pub struct Recording {
    /// Samples at [`RATE`]. What is past the last of them is silence.
    pub(super) samples: Vec<f32>,
    /// The recording's length in samples, silence at its end included.
    pub(super) length: usize,
    pub(super) top: f32,
    pub(super) too_long: bool,
}

/// Samples out of the last filter, with silence held back as a count until
/// something follows it, so silence at the end takes no memory.
#[derive(Clone, Debug, Default)]
struct Kept {
    samples: Vec<f32>,
    silence: u64,
}

impl Kept {
    fn push(&mut self, samples: &[f32]) {
        let sound = samples
            .iter()
            .rposition(|sample| *sample != 0.0)
            .map_or(0, |last| last + 1);
        let (samples, silent) = samples.split_at(sound);
        if samples.is_empty() {
            self.silence = self.silence.saturating_add(silent.len() as u64);
            return;
        }
        // Both are bounded by the longest recording taken.
        let silence = usize::try_from(self.silence).unwrap_or(0);
        self.samples.resize(self.samples.len() + silence, 0.0);
        self.silence = silent.len() as u64;
        self.samples.extend_from_slice(samples);
    }
}

impl Listener {
    /// A listener for mono sound at `rate` samples a second. `None` for a
    /// rate that is not one sound is recorded at.
    #[must_use]
    pub fn new(rate: u32) -> Option<Self> {
        if !(LEAST_RATE..=MOST_RATE).contains(&rate) {
            return None;
        }
        let drop = (rate / (2 * RATE)).max(1);
        let between = f64::from(rate) / f64::from(drop);
        let keep = f64::from(RATE) / 2.0;
        // The first filter only has to keep what would fold onto the part
        // the second one keeps.
        let first = (drop > 1).then(|| {
            Stage::new(
                u64::from(drop),
                1,
                between / 2.0 / f64::from(rate),
                (between - 2.0 * keep) / f64::from(rate),
            )
        });
        let edge = keep.min(between / 2.0);
        let second = Stage::new(
            u64::from(rate),
            u64::from(RATE) * u64::from(drop),
            edge / between,
            edge * 0.1 / between,
        );
        Some(Self {
            rate,
            seen: 0,
            too_long: false,
            first,
            second,
            kept: Kept::default(),
            top: (edge * 0.95) as f32,
        })
    }

    /// The rate the samples are at.
    #[must_use]
    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// Count `samples` more. False once the recording is too long to match;
    /// nothing more is kept of it then.
    fn count(&mut self, samples: u64) -> bool {
        self.seen = self.seen.saturating_add(samples);
        if self.seen > LONGEST_SECONDS * u64::from(self.rate) {
            self.too_long = true;
            self.kept = Kept::default();
        }
        !self.too_long
    }

    /// Take the next `samples`. A sample that is not a number counts as
    /// silence.
    pub fn push(&mut self, samples: &[f32]) {
        if !self.count(samples.len() as u64) {
            return;
        }
        let mut out = Vec::new();
        if let Some(first) = &mut self.first {
            let mut between = Vec::new();
            first.push(samples, &mut between);
            self.second.push(&between, &mut out);
        } else {
            self.second.push(samples, &mut out);
        }
        self.kept.push(&out);
    }

    /// Skip `samples` of sound that could not be read, as silence, so what
    /// follows stays at its own time. A skip costs the same whatever its
    /// length.
    pub fn skip(&mut self, samples: u64) {
        if self.count(samples) {
            self.silence(samples);
        }
    }

    fn silence(&mut self, samples: u64) {
        let mut out = Vec::new();
        let zeros = if let Some(first) = &mut self.first {
            let mut between = Vec::new();
            let zeros = first.skip(samples, &mut between);
            self.second.push(&between, &mut out);
            self.second.skip(zeros, &mut out)
        } else {
            self.second.skip(samples, &mut out)
        };
        self.kept.push(&out);
        self.kept.silence = self.kept.silence.saturating_add(zeros);
    }

    /// Everything heard.
    #[must_use]
    pub fn finish(mut self) -> Recording {
        let rate = u64::from(self.rate);
        if !self.too_long {
            // Push what the filters still hold out of them.
            self.silence(rate);
        }
        let seen = self.seen.min(LONGEST_SECONDS * rate);
        let length = (seen * u64::from(RATE) + rate / 2) / rate;
        let length = usize::try_from(length).unwrap_or(usize::MAX);
        let mut samples = self.kept.samples;
        samples.truncate(length);
        Recording {
            samples,
            length,
            top: self.top,
            too_long: self.too_long,
        }
    }
}

/// One low-pass filter that also changes the rate: output `n` is the input
/// around position `n * step / per`.
#[derive(Clone, Debug)]
struct Stage {
    step: u64,
    per: u64,
    /// Input samples on each side of an output.
    half: u64,
    phases: u64,
    /// `2 * half` weights for each phase.
    weights: Vec<f32>,
    next: u64,
    /// The place of the first sample in `held`, counted with the `half`
    /// zeros the input starts after.
    base: u64,
    held: Vec<f32>,
}

impl Stage {
    /// `cutoff` and `width`, the band it falls away over, are in cycles for
    /// each input sample.
    fn new(step: u64, per: u64, cutoff: f64, width: f64) -> Self {
        let taps = 52.0 / (2.285 * std::f64::consts::TAU * width.max(1.0e-4));
        let half = (taps / 2.0).ceil().max(4.0) as u64;
        let phases = (per / shared(step, per)).min(MOST_PHASES);
        let mut weights = Vec::with_capacity((phases * half * 2) as usize);
        for phase in 0..phases {
            let from = weights.len();
            let ahead = phase as f64 / phases as f64;
            for tap in 0..2 * half {
                let at = tap as f64 - (half as f64 - 1.0) - ahead;
                weights.push((sinc(2.0 * cutoff * at) * kaiser(at / half as f64)) as f32);
            }
            let sum: f32 = weights[from..].iter().sum();
            for weight in &mut weights[from..] {
                *weight /= sum;
            }
        }
        Self {
            step,
            per,
            half,
            phases,
            weights,
            next: 0,
            base: 0,
            held: vec![0.0; half as usize],
        }
    }

    /// Where output `index` starts reading, and its phase.
    fn place(&self, index: u64) -> (u64, u64) {
        let at = index * self.step;
        let (whole, rest) = (at / self.per, at % self.per);
        let phase = (rest * self.phases + self.per / 2) / self.per;
        if phase == self.phases {
            (whole + 2, 0)
        } else {
            (whole + 1, phase)
        }
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.held.extend(
            input
                .iter()
                .map(|sample| if sample.is_finite() { *sample } else { 0.0 }),
        );
        let taps = 2 * self.half as usize;
        loop {
            let (start, phase) = self.place(self.next);
            let from = start.saturating_sub(self.base) as usize;
            let Some(span) = self.held.get(from..from + taps) else {
                if from >= DROP {
                    let done = from.min(self.held.len());
                    self.held.drain(..done);
                    self.base += done as u64;
                }
                return;
            };
            let at = phase as usize * taps;
            out.push(weigh(span, &self.weights[at..at + taps]));
            self.next += 1;
        }
    }

    /// Take `samples` of silence: writes what still sounds into `out`, and
    /// returns how many outputs of silence come after that.
    fn skip(&mut self, samples: u64, out: &mut Vec<f32>) -> u64 {
        let window = 2 * self.half + 2;
        let written = samples.min(window);
        self.push(&vec![0.0; written as usize], out);
        let rest = samples - written;
        if rest == 0 {
            return 0;
        }
        // Everything an output still to come reads is silent now.
        let end = self.base + self.held.len() as u64 + rest;
        let ready = ((end - 1 - 2 * self.half) * self.per).div_ceil(self.step);
        let zeros = ready.saturating_sub(self.next);
        self.next += zeros;
        self.base = end - window;
        self.held.clear();
        self.held.resize(window as usize, 0.0);
        zeros
    }
}

fn shared(a: u64, b: u64) -> u64 {
    if b == 0 { a.max(1) } else { shared(b, a % b) }
}

/// The sum of products, eight at a time so the compiler uses vectors.
fn weigh(samples: &[f32], weights: &[f32]) -> f32 {
    let mut sums = [0.0_f32; 8];
    let (samples, last) = samples.as_chunks::<8>();
    let (weights, last_weights) = weights.as_chunks::<8>();
    for (samples, weights) in samples.iter().zip(weights) {
        for lane in 0..8 {
            sums[lane] += samples[lane] * weights[lane];
        }
    }
    let rest: f32 = last.iter().zip(last_weights).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1.0e-12 {
        1.0
    } else {
        (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI)
    }
}

/// The window at `x`, from -1 to 1 over the filter.
fn kaiser(x: f64) -> f64 {
    let inside = (1.0 - x * x).max(0.0).sqrt();
    crate::resample::bessel_i0(BETA * inside) / crate::resample::bessel_i0(BETA)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(samples: &[f32], rate: u32, piece: usize) -> Recording {
        let mut listener = Listener::new(rate).unwrap();
        for piece in samples.chunks(piece) {
            listener.push(piece);
        }
        listener.finish()
    }

    fn tone(hz: f64, rate: u32, seconds: f64) -> Vec<f32> {
        (0..(seconds * f64::from(rate)) as usize)
            .map(|n| (std::f64::consts::TAU * hz * n as f64 / f64::from(rate)).sin() as f32)
            .collect()
    }

    #[test]
    fn a_tone_keeps_its_place_at_every_rate_and_what_is_above_does_not_fold_back() {
        for rate in [4_000, 8_000, 11_025, 16_000, 22_050, 44_100, 47_999, 96_000] {
            let low = heard(&tone(440.0, rate, 3.0), rate, 1_777);
            assert_eq!(low.samples.len(), 12_000, "{rate}");
            let want = tone(440.0, RATE, 3.0);
            for n in 400..11_600 {
                let off = (low.samples[n] - want[n]).abs();
                assert!(off < 0.01, "{rate}: sample {n} is off by {off}");
            }
            // 2.3 kHz would come back as 1.7 kHz.
            if rate > 4_600 {
                let high = heard(&tone(2_300.0, rate, 3.0), rate, 1_777);
                let most = high.samples[400..11_600]
                    .iter()
                    .fold(0.0_f32, |most, sample| most.max(sample.abs()));
                assert!(most < 0.005, "{rate}: {most} came through");
            }
        }
    }

    #[test]
    fn the_size_of_the_pieces_changes_nothing() {
        let sound = tone(300.0, 44_100, 4.0);
        let whole = heard(&sound, 44_100, sound.len());
        assert_eq!(whole.samples, heard(&sound, 44_100, 7).samples);
        assert_eq!(whole.samples, heard(&sound, 44_100, 100_000).samples);
    }

    #[test]
    fn a_skip_is_the_same_as_that_much_silence() {
        for rate in [3_000, 8_000, 44_100, 48_000] {
            for gap in [1_usize, 50, 777, 5_000, 200_003] {
                let sound = tone(300.0, rate, 1.3);
                let mut skipped = Listener::new(rate).unwrap();
                skipped.push(&sound);
                skipped.skip(gap as u64);
                skipped.push(&sound);
                let mut silent = Listener::new(rate).unwrap();
                silent.push(&sound);
                silent.push(&vec![0.0; gap]);
                silent.push(&sound);
                let (skipped, silent) = (skipped.finish(), silent.finish());
                assert_eq!(skipped.length, silent.length);
                assert_eq!(skipped.samples, silent.samples, "{rate}, {gap}");
            }
        }
    }

    #[test]
    fn rates_that_are_not_sound_and_endless_recordings_are_refused_without_memory() {
        for rate in [0, 1, 999, 768_001, u32::MAX] {
            assert!(Listener::new(rate).is_none(), "{rate}");
        }
        let mut endless = Listener::new(48_000).unwrap();
        endless.push(&[0.5; 100]);
        endless.skip(u64::MAX);
        endless.push(&[0.5; 100]);
        endless.skip(u64::MAX);
        let endless = endless.finish();
        assert!(endless.too_long);
        assert!(endless.samples.is_empty());

        // Eleven silent hours at the end are counted, not stored.
        let mut long = Listener::new(48_000).unwrap();
        long.push(&[0.5; 48_000]);
        long.skip(11 * 60 * 60 * 48_000);
        let long = long.finish();
        assert!(!long.too_long);
        assert_eq!(long.length, (11 * 60 * 60 + 1) * 4_000);
        assert!(long.samples.len() < 5_000, "{}", long.samples.len());
    }

    #[test]
    fn samples_that_are_not_numbers_are_silence() {
        let mut sound = tone(300.0, 48_000, 1.0);
        for n in (0..sound.len()).step_by(97) {
            sound[n] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][n % 3];
        }
        let heard = heard(&sound, 48_000, 1_000);
        assert!(heard.samples.iter().all(|sample| sample.is_finite()));
        assert!(heard.samples.iter().any(|sample| sample.abs() > 0.5));
    }
}
