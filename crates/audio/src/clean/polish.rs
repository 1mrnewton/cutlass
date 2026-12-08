//! Enhance voice's polish after the noise is out: Cutlass's own filters
//! and compressor, no model.
//!
//! In order: a high-pass at 80 Hz (rumble and handling noise), a dip
//! around 300 Hz (the boxy sound of a small room or a close microphone),
//! a lift around 3.5 kHz (presence, where consonants sit), then a gentle
//! compressor that evens loud and quiet words. Each is scaled by the
//! strength, 0 to 1, and the sound's loudness (its RMS) is put back as it
//! was, with the peaks kept under full scale.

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

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
    (sum / samples.len() as f64).sqrt() as f32
}

/// One channel at `rate` polished at `strength`, 0 to 1. 0 leaves it as
/// it is; so does silence.
pub fn voice_polish(samples: &mut [f32], rate: u32, strength: f32) {
    let strength = strength.clamp(0.0, 1.0);
    let before = rms(samples);
    if strength <= 0.0 || rate == 0 || before <= 1e-9 {
        return;
    }
    let rate = f64::from(rate);
    let s = f64::from(strength);
    for mut filter in [
        Biquad::high_pass(rate, 80.0, std::f64::consts::FRAC_1_SQRT_2),
        Biquad::peak(rate, 300.0, 1.0, f64::from(MUD_DB) * s),
        Biquad::peak(rate, 3_500.0, 0.8, f64::from(PRESENCE_DB) * s),
    ] {
        filter.run(samples);
    }
    compress(samples, rate, strength, before);
    // The loudness it had, then the peaks under full scale.
    let after = rms(samples);
    if after > 1e-9 {
        let gain = before / after;
        for sample in samples.iter_mut() {
            *sample *= gain;
        }
    }
    let peak = samples.iter().fold(0.0_f32, |peak, x| peak.max(x.abs()));
    if peak > PEAK {
        let gain = PEAK / peak;
        for sample in samples.iter_mut() {
            *sample *= gain;
        }
    }
}

/// A feed-forward compressor on a smoothed level: 5 ms to rise, 120 ms to
/// fall, starting [`THRESHOLD_BELOW_RMS_DB`] under the sound's RMS, at a
/// ratio from 1 to [`RATIO`] by strength.
fn compress(samples: &mut [f32], rate: f64, strength: f32, level: f32) {
    let ratio = 1.0 + (RATIO - 1.0) * strength;
    let threshold = 20.0 * level.log10() - THRESHOLD_BELOW_RMS_DB;
    let rise = (-1.0 / (0.005 * rate)).exp() as f32;
    let fall = (-1.0 / (0.120 * rate)).exp() as f32;
    let mut envelope = 0.0_f32;
    for sample in samples {
        let magnitude = sample.abs();
        let coefficient = if magnitude > envelope { rise } else { fall };
        envelope = magnitude + coefficient * (envelope - magnitude);
        let db = 20.0 * envelope.max(1e-9).log10();
        let over = db - threshold;
        if over > 0.0 {
            let cut = over - over / ratio;
            *sample *= 10_f32.powf(-cut / 20.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        voice_polish(&mut sound, 48_000, 0.0);
        assert_eq!(sound, before);
        let mut silence = vec![0.0; 4_800];
        voice_polish(&mut silence, 48_000, 1.0);
        assert!(silence.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn rumble_drops_against_presence_and_loudness_stays() {
        let rumble = tone(40.0, 1.0, 0.3);
        let presence = tone(3_500.0, 1.0, 0.3);
        let mut sound: Vec<f32> = rumble.iter().zip(&presence).map(|(a, b)| a + b).collect();
        let before = rms(&sound);
        voice_polish(&mut sound, 48_000, 1.0);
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
        voice_polish(&mut sound, 48_000, 1.0);
        let (quiet, loud) = sound.split_at(sound.len() / 2);
        let spread = 20.0 * (rms(&loud[4_800..]) / rms(&quiet[4_800..])).log10();
        assert!(spread < 15.0, "{spread} dB apart, 20 before");
        assert!(sound.iter().all(|x| x.abs() <= PEAK + 1e-6));
    }
}
