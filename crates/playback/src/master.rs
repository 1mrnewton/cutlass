//! The preview's sound mastered as the movie export masters it.
//!
//! The movie export brings the mix to the project's loudness target with
//! one gain and then holds it under the project's ceiling with the
//! true-peak limiter, set the lossy headroom lower because the movie's
//! sound is AAC. Playback does the same to the stream it plays, so a hot
//! mix is heard as the movie carries it. The gain is the shell's: it is
//! measured over the whole mix, which a stream a window at a time cannot
//! know.

use cutlass_audio::Limiter;
use cutlass_model::Draft;

use crate::apple::RATE;

/// How playback masters one program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayMastering {
    /// The loudness gain, in dB; 0 with no target.
    pub gain_db: f64,
    /// The ceiling, in dBTP, the limiter runs at, or `None` with the
    /// limiter off.
    pub ceiling: Option<f32>,
}

impl PlayMastering {
    /// The mastering of `draft`'s movie export: its ceiling the lossy
    /// headroom lower, and `gain_db` when it has a loudness target.
    #[must_use]
    pub fn of(draft: &Draft, gain_db: f64) -> Self {
        let mastering = &draft.mastering;
        Self {
            gain_db: if mastering.loudness.is_some() {
                gain_db
            } else {
                0.0
            },
            ceiling: mastering.ceiling.map(cutlass_audio::lossy_ceiling),
        }
    }

    /// No gain and no limiter: the mix as it sums.
    pub const NONE: Self = Self {
        gain_db: 0.0,
        ceiling: None,
    };
}

/// A stream of interleaved stereo `f32` mastered as it is pushed. The
/// limiter lags by its latency, so what comes out of a push is that many
/// frames behind what went in; [`Self::finish`] lets out the rest.
pub(crate) struct Mastered {
    gain: f32,
    limiter: Option<Limiter>,
}

impl Mastered {
    pub(crate) fn new(mastering: PlayMastering) -> Self {
        #[expect(clippy::cast_possible_truncation, reason = "a gain of f32 samples")]
        let gain = 10f64.powf(mastering.gain_db / 20.0) as f32;
        let limiter = mastering
            .ceiling
            .and_then(|ceiling| Limiter::new(RATE, 2, ceiling).ok());
        Self { gain, limiter }
    }

    /// The mastered bytes ready once `bytes`, the next frames of the
    /// stream as little-endian stereo `f32`, are in.
    pub(crate) fn run(&mut self, bytes: &[u8]) -> Vec<u8> {
        let mut samples = floats(bytes);
        if (self.gain - 1.0).abs() >= f32::EPSILON {
            for sample in &mut samples {
                *sample *= self.gain;
            }
        }
        let Some(limiter) = self.limiter.as_mut() else {
            return to_bytes(&samples);
        };
        // A sample that is not a number is silence to the limiter, as the
        // device would make of it.
        for sample in &mut samples {
            if !sample.is_finite() {
                *sample = 0.0;
            }
        }
        let mut out = Vec::with_capacity(samples.len());
        if limiter.push(&samples, &mut out).is_err() {
            return to_bytes(&samples);
        }
        to_bytes(&out)
    }

    /// The frames the limiter still holds.
    pub(crate) fn finish(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(limiter) = self.limiter.as_mut() {
            limiter.finish(&mut out);
        }
        to_bytes(&out)
    }

    /// `bytes` mastered on their own, the same length: a slice with no
    /// stream around it, as a scrub plays.
    pub(crate) fn slice(mastering: PlayMastering, bytes: &[u8]) -> Vec<u8> {
        let mut mastered = Self::new(mastering);
        let mut out = mastered.run(bytes);
        out.extend(mastered.finish());
        out
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn to_bytes(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, Mastering};

    use super::{Mastered, PlayMastering, floats, to_bytes};

    #[test]
    fn playback_takes_the_movie_exports_ceiling_and_the_target_gain() {
        let mut draft = Draft::empty("d");
        // The default: the limiter at -1 dBTP, 1.5 dB lower for AAC, and
        // no target, so no gain whatever was measured.
        assert_eq!(
            PlayMastering::of(&draft, 4.0),
            PlayMastering {
                gain_db: 0.0,
                ceiling: Some(-2.5)
            }
        );
        draft.mastering = Mastering {
            ceiling: None,
            loudness: Some(-14.0),
            ..Mastering::default()
        };
        assert_eq!(
            PlayMastering::of(&draft, 4.0),
            PlayMastering {
                gain_db: 4.0,
                ceiling: None
            }
        );
    }

    #[test]
    fn a_slice_is_mastered_to_its_own_length_under_the_ceiling() {
        // A stereo tone twice full scale.
        let hot: Vec<f32> = (0..4_800)
            .flat_map(|index| {
                let time = f64::from(index) / 48_000.0;
                #[expect(clippy::cast_possible_truncation, reason = "a test tone")]
                let sample = (2.0 * (2.0 * std::f64::consts::PI * 440.0 * time).sin()) as f32;
                [sample, sample]
            })
            .collect();
        let mastering = PlayMastering {
            gain_db: 0.0,
            ceiling: Some(-3.0),
        };
        let out = floats(&Mastered::slice(mastering, &to_bytes(&hot)));
        assert_eq!(out.len(), hot.len());
        let ceiling = 10f32.powf(-3.0 / 20.0);
        assert!(out.iter().all(|sample| sample.abs() <= ceiling));
        // Under the ceiling, and with no gain, it is the mix untouched.
        let quiet: Vec<f32> = hot.iter().map(|sample| sample / 8.0).collect();
        assert_eq!(
            floats(&Mastered::slice(mastering, &to_bytes(&quiet))),
            quiet
        );
        assert_eq!(
            floats(&Mastered::slice(PlayMastering::NONE, &to_bytes(&hot))),
            hot
        );
    }
}
