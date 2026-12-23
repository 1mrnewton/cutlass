//! Enhance voice's polish after the noise is out: Cutlass's own filters
//! and compressor, no model.
//!
//! In order: a high-pass at 80 Hz (rumble and handling noise), a dip
//! around 300 Hz (the boxy sound of a small room or a close microphone),
//! a lift around 3.5 kHz (presence, where consonants sit), then a gentle
//! compressor that evens loud and quiet words. Each is scaled by the
//! strength, 0 to 1, and the sound's loudness (its RMS) is put back as it
//! was, with the peaks kept under full scale.
//!
//! The compressor needs the whole channel's loudness before it starts, and
//! the gain at the end the loudness it leaves: the caller goes through the
//! channel once for each, a piece at a time.

/// The dip around 300 Hz at full strength, in decibels.
const MUD_DB: f32 = -3.0;
/// The lift around 3.5 kHz at full strength, in decibels.
const PRESENCE_DB: f32 = 4.0;
/// Where the compressor starts, below the sound's own RMS, in decibels.
const THRESHOLD_BELOW_RMS_DB: f32 = 6.0;
/// The compressor's ratio at full strength.
const RATIO: f32 = 3.0;
/// The highest peak the polish leaves.
const PEAK: f32 = 0.98;

/// A second-order filter, Robert Bristow-Johnson's cookbook forms.
#[derive(Clone, Copy)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    x: [f32; 2],
    y: [f32; 2],
}

impl Biquad {
    fn from(b: [f64; 3], a: [f64; 3]) -> Self {
        let norm = 1.0 / a[0];
        Self {
            b: b.map(|value| (value * norm) as f32),
            a: [(a[1] * norm) as f32, (a[2] * norm) as f32],
            x: [0.0; 2],
            y: [0.0; 2],
        }
    }

    fn high_pass(rate: f64, hz: f64, q: f64) -> Self {
        let w = std::f64::consts::TAU * hz / rate;
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * q);
        Self::from(
            [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    fn peak(rate: f64, hz: f64, q: f64, db: f64) -> Self {
        let gain = 10_f64.powf(db / 40.0);
        let w = std::f64::consts::TAU * hz / rate;
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * q);
        Self::from(
            [1.0 + alpha * gain, -2.0 * cos, 1.0 - alpha * gain],
            [1.0 + alpha / gain, -2.0 * cos, 1.0 - alpha / gain],
        )
    }

    fn run(&mut self, samples: &mut [f32]) {
        for sample in samples {
            let x = *sample;
            let y = self.b[0] * x + self.b[1] * self.x[0] + self.b[2] * self.x[1]
                - self.a[0] * self.y[0]
                - self.a[1] * self.y[1];
            self.x = [x, self.x[0]];
            self.y = [y, self.y[0]];
            *sample = y;
        }
    }
}

/// How loud one channel is, heard a piece at a time.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Loudness {
    sum: f64,
    count: usize,
    peak: f32,
}

impl Loudness {
    pub(super) fn add(&mut self, sample: f32) {
        self.sum += f64::from(sample) * f64::from(sample);
        self.count += 1;
        self.peak = self.peak.max(sample.abs());
    }

    fn rms(&self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        (self.sum / self.count as f64).sqrt() as f32
    }

    /// The gains, one after the other, that give a polished channel of this
    /// loudness the RMS it had `before`, then hold its peaks under [`PEAK`].
    pub(super) fn back_to(&self, before: &Self) -> [f32; 2] {
        let after = self.rms();
        let level = if after > 1e-9 {
            before.rms() / after
        } else {
            1.0
        };
        let peak = self.peak * level;
        [level, if peak > PEAK { PEAK / peak } else { 1.0 }]
    }
}

/// One channel's filters and compressor, run a piece at a time. The
/// loudness is put back after, with [`Loudness::back_to`].
pub(super) struct Polish {
    filters: [Biquad; 3],
    compressor: Compressor,
}

impl Polish {
    /// For a channel at `rate`, as loud as `before`, at a strength from 0
    /// to 1. `None` for no strength and for silence, which stay as they
    /// are.
    pub(super) fn new(rate: u32, strength: f32, before: &Loudness) -> Option<Self> {
        let strength = strength.clamp(0.0, 1.0);
        let level = before.rms();
        if strength <= 0.0 || rate == 0 || level <= 1e-9 {
            return None;
        }
        let rate = f64::from(rate);
        let s = f64::from(strength);
        Some(Self {
            filters: [
                Biquad::high_pass(rate, 80.0, std::f64::consts::FRAC_1_SQRT_2),
                Biquad::peak(rate, 300.0, 1.0, f64::from(MUD_DB) * s),
                Biquad::peak(rate, 3_500.0, 0.8, f64::from(PRESENCE_DB) * s),
            ],
            compressor: Compressor::new(rate, strength, level),
        })
    }

    pub(super) fn run(&mut self, samples: &mut [f32]) {
        for filter in &mut self.filters {
            filter.run(samples);
        }
        self.compressor.run(samples);
    }
}

/// A feed-forward compressor on a smoothed level: 5 ms to rise, 120 ms to
/// fall, starting [`THRESHOLD_BELOW_RMS_DB`] under the sound's RMS, at a
/// ratio from 1 to [`RATIO`] by strength.
struct Compressor {
    ratio: f32,
    threshold: f32,
    rise: f32,
    fall: f32,
    envelope: f32,
}

impl Compressor {
    fn new(rate: f64, strength: f32, level: f32) -> Self {
        Self {
            ratio: 1.0 + (RATIO - 1.0) * strength,
            threshold: 20.0 * level.log10() - THRESHOLD_BELOW_RMS_DB,
            rise: (-1.0 / (0.005 * rate)).exp() as f32,
            fall: (-1.0 / (0.120 * rate)).exp() as f32,
            envelope: 0.0,
        }
    }

    fn run(&mut self, samples: &mut [f32]) {
        for sample in samples {
            let magnitude = sample.abs();
            let coefficient = if magnitude > self.envelope {
                self.rise
            } else {
                self.fall
            };
            self.envelope = magnitude + coefficient * (self.envelope - magnitude);
            let db = 20.0 * self.envelope.max(1e-9).log10();
            let over = db - self.threshold;
            if over > 0.0 {
                let cut = over - over / self.ratio;
                *sample *= 10_f32.powf(-cut / 20.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loudness(samples: &[f32]) -> Loudness {
        let mut loudness = Loudness::default();
        samples.iter().for_each(|sample| loudness.add(*sample));
        loudness
    }

    fn rms(samples: &[f32]) -> f32 {
        loudness(samples).rms()
    }

    /// The whole channel polished, in pieces of `size`.
    fn polished(samples: &mut [f32], strength: f32, size: usize) {
        let before = loudness(samples);
        let Some(mut polish) = Polish::new(48_000, strength, &before) else {
            return;
        };
        for piece in samples.chunks_mut(size) {
            polish.run(piece);
        }
        let gains = loudness(samples).back_to(&before);
        for sample in samples {
            *sample = *sample * gains[0] * gains[1];
        }
    }

    fn voice_polish(samples: &mut [f32], strength: f32) {
        polished(samples, strength, usize::MAX);
    }

    #[test]
    fn pieces_carry_the_filters_and_the_level() {
        let mut whole = tone(300.0, 0.5, 0.05);
        whole.extend(tone(3_000.0, 0.5, 0.9));
        let mut pieces = whole.clone();
        polished(&mut whole, 0.7, usize::MAX);
        polished(&mut pieces, 0.7, 333);
        assert!(whole == pieces);
    }

    fn tone(hz: f32, seconds: f32, amplitude: f32) -> Vec<f32> {
        let rate = 48_000.0;
        (0..(rate * seconds) as usize)
            .map(|i| amplitude * (std::f32::consts::TAU * hz * i as f32 / rate).sin())
            .collect()
    }

    #[test]
    fn strength_zero_and_silence_are_left_alone() {
        let mut sound = tone(440.0, 0.2, 0.3);
        let before = sound.clone();
        voice_polish(&mut sound, 0.0);
        assert_eq!(sound, before);
        let mut silence = vec![0.0; 4_800];
        voice_polish(&mut silence, 1.0);
        assert!(silence.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn rumble_drops_against_presence_and_loudness_stays() {
        let rumble = tone(40.0, 1.0, 0.3);
        let presence = tone(3_500.0, 1.0, 0.3);
        let mut sound: Vec<f32> = rumble.iter().zip(&presence).map(|(a, b)| a + b).collect();
        let before = rms(&sound);
        voice_polish(&mut sound, 1.0);
        assert!((20.0 * (rms(&sound) / before).log10()).abs() < 0.1);
        // What is left of each, by correlating with it over the last half.
        let half = sound.len() / 2;
        let share = |reference: &[f32]| {
            let dot: f32 = sound[half..]
                .iter()
                .zip(&reference[half..])
                .map(|(a, b)| a * b)
                .sum();
            dot / reference[half..].iter().map(|x| x * x).sum::<f32>()
        };
        assert!(
            share(&rumble) < 0.4 * share(&presence),
            "{} {}",
            share(&rumble),
            share(&presence)
        );
    }

    #[test]
    fn loud_and_quiet_words_come_closer() {
        let mut sound = tone(300.0, 0.5, 0.05);
        sound.extend(tone(300.0, 0.5, 0.5));
        voice_polish(&mut sound, 1.0);
        let (quiet, loud) = sound.split_at(sound.len() / 2);
        let spread = 20.0 * (rms(&loud[4_800..]) / rms(&quiet[4_800..])).log10();
        assert!(spread < 15.0, "{spread} dB apart, 20 before");
        assert!(sound.iter().all(|x| x.abs() <= PEAK + 1e-6));
    }
}
