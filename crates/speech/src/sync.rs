//! A clip's sound heard for matching it with another recording's, and
//! several clips of one moment put on one clock ([`line_up`]).

mod line_up;

use cutlass_audio::{Listener, NoMatch, Recording};
use cutlass_model::TimeRange;
use cutlass_transcription::{PcmSource, PrepareError};

pub use line_up::{Drift, LineUp, LineUpMiss, LineUpStage, LinedUp, Method, Take, line_up};

/// The sound read at a time: half a minute, so a long file is never held
/// whole.
const PIECE: i64 = 30_000_000;

/// Hear `range` of a file for [`cutlass_audio::match_sound`]. A stretch that
/// cannot be read is silence, so the rest keeps its time. `None` when none
/// of it can be read, or `cancelled` says to stop, which is asked before
/// each half minute.
pub fn hear_recording(
    source: &mut dyn PcmSource,
    range: &TimeRange,
    cancelled: &dyn Fn() -> bool,
) -> Option<Recording> {
    hear(source, range, cancelled, &mut |_| {})
        .ok()
        .map(|heard| heard.recording)
}

/// A clip's sound, and how good a recording it is.
struct Heard {
    recording: Recording,
    level: Level,
}

/// Why sound did not say where a clip belongs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoundMiss {
    /// The file could not be opened or its sound could not be decoded.
    Unreadable,
    /// There is none, or it does not match.
    Match(NoMatch),
}

impl std::fmt::Display for SoundMiss {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreadable => formatter.write_str("its sound could not be read"),
            Self::Match(why) => why.fmt(formatter),
        }
    }
}

/// As [`hear_recording`], saying why there is nothing, and calling `done`
/// with the microseconds read so far.
fn hear(
    source: &mut dyn PcmSource,
    range: &TimeRange,
    cancelled: &dyn Fn() -> bool,
    done: &mut dyn FnMut(i64),
) -> Result<Heard, SoundMiss> {
    let end = range.start.0.saturating_add(range.duration.0);
    let mut heard: Option<(Listener, Level)> = None;
    // Sound that could not be read before any could: its length is owed
    // as silence once the rate is known.
    let mut owed = 0_i64;
    let mut at = range.start.0;
    while at < end {
        if cancelled() {
            return Err(SoundMiss::Match(NoMatch::Cancelled));
        }
        let length = PIECE.min(end - at);
        match source.read(&TimeRange::new(at, length)) {
            Ok(pcm) => {
                let rate = pcm.sample_rate;
                if heard
                    .as_ref()
                    .is_none_or(|(listener, _)| listener.rate() != rate)
                {
                    if heard.is_some() {
                        // One file is one rate; this is not its sound.
                        return Err(SoundMiss::Unreadable);
                    }
                    let mut made = Listener::new(rate).ok_or(SoundMiss::Unreadable)?;
                    made.skip(samples_in(owed, rate));
                    heard = Some((made, Level::new(rate)));
                }
                if let Some((listener, level)) = heard.as_mut() {
                    listener.push(&pcm.samples);
                    level.push(&pcm.samples);
                    // A piece that came back short still took its time.
                    let wanted = samples_in(length, rate);
                    listener.skip(wanted.saturating_sub(pcm.samples.len() as u64));
                }
            }
            // No later piece of a file with no sound has any.
            Err(PrepareError::NoAudio) if heard.is_none() => {
                return Err(SoundMiss::Match(NoMatch::NoSound));
            }
            Err(_) => match heard.as_mut() {
                Some((listener, _)) => listener.skip(samples_in(length, listener.rate())),
                None => owed = owed.saturating_add(length),
            },
        }
        at = at.saturating_add(length);
        done(at.saturating_sub(range.start.0));
    }
    let (listener, level) = heard.ok_or(SoundMiss::Unreadable)?;
    Ok(Heard {
        recording: listener.finish(),
        level,
    })
}

/// How loud a recording is, and whether it was recorded too loud.
///
/// Loudness is the mean power of its tenths of a second in decibels under
/// full scale, leaving out silence and then what is 10 dB under the rest,
/// so a take with long pauses is not taken for a quiet one. It is not
/// weighted by frequency, which a choice between microphones does without.
struct Level {
    step: usize,
    power: f64,
    count: usize,
    steps: Vec<f32>,
    /// Samples in a row at full scale, and the times there were [`FLAT`].
    full: u32,
    flat: u32,
}

/// Quieter than this is silence: -70 dB.
const SILENT: f64 = 1.0e-7;
/// A sample this high is at full scale, and this many in a row are a wave
/// with its top cut off.
const FULL: f32 = 0.999;
const FLAT: u32 = 3;
/// Cut waves a recording may have before it is said to clip.
const FEW: u32 = 3;

impl Level {
    fn new(rate: u32) -> Self {
        Self {
            step: (rate / 10).max(1) as usize,
            power: 0.0,
            count: 0,
            steps: Vec::new(),
            full: 0,
            flat: 0,
        }
    }

    fn push(&mut self, samples: &[f32]) {
        for sample in samples {
            if sample.is_finite() {
                self.power += f64::from(*sample) * f64::from(*sample);
            }
            self.count += 1;
            if self.count == self.step {
                self.steps.push((self.power / self.step as f64) as f32);
                (self.power, self.count) = (0.0, 0);
            }
            if sample.abs() >= FULL {
                self.full += 1;
                self.flat = self.flat.saturating_add(u32::from(self.full == FLAT));
            } else {
                self.full = 0;
            }
        }
    }

    /// `None` for silence.
    fn loudness(&self) -> Option<f32> {
        let mean_over = |least: f64| {
            let (sum, count) = self
                .steps
                .iter()
                .map(|step| f64::from(*step))
                .filter(|step| *step > least)
                .fold((0.0, 0_u32), |(sum, count), step| (sum + step, count + 1));
            (count > 0).then(|| sum / f64::from(count))
        };
        let mean = mean_over((mean_over(SILENT)? / 10.0).max(SILENT))?;
        Some((10.0 * mean.log10()) as f32)
    }

    fn clips(&self) -> bool {
        self.flat > FEW
    }
}

/// The samples `micros` of sound take at `rate`.
fn samples_in(micros: i64, rate: u32) -> u64 {
    let micros = u64::try_from(micros).unwrap_or(0);
    micros.saturating_mul(u64::from(rate)) / 1_000_000
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use cutlass_transcription::{Pcm, PrepareError};

    use super::*;

    const RATE: u32 = 8_000;

    /// Two minutes of clicks and hiss, unreadable where `lost` says.
    struct Tape {
        lost: fn(i64) -> bool,
        ends: i64,
        reads: usize,
    }

    impl PcmSource for Tape {
        fn read(&mut self, range: &TimeRange) -> Result<Pcm, PrepareError> {
            self.reads += 1;
            if (self.lost)(range.start.0) || range.start.0 >= self.ends {
                return Err(PrepareError::Decode);
            }
            let to = (range.start.0 + range.duration.0).min(self.ends);
            let samples = (samples_in(range.start.0, RATE)..samples_in(to, RATE))
                .map(|n| {
                    let mixed = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mixed = (mixed ^ (mixed >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    (mixed >> 40) as f32 / (1_u64 << 24) as f32 - 0.5
                })
                .collect();
            Ok(Pcm {
                sample_rate: RATE,
                samples,
            })
        }
    }

    fn tape(lost: fn(i64) -> bool) -> Tape {
        Tape {
            lost,
            ends: 120_000_000,
            reads: 0,
        }
    }

    #[test]
    fn stretches_that_cannot_be_read_keep_their_time() {
        let whole = TimeRange::new(0, 120_000_000);
        let heard = hear_recording(&mut tape(|_| false), &whole, &|| false).unwrap();
        assert_eq!(heard.micros(), 120_000_000);
        // The clip plays from 7 s on, its first half minute is lost, and the
        // file ends before the clip says it does.
        let part = TimeRange::new(7_000_000, 130_000_000);
        let broken = hear_recording(&mut tape(|at| at < 30_000_000), &part, &|| false).unwrap();
        assert_eq!(broken.micros(), 130_000_000);
        let found = cutlass_audio::match_sound(&heard, &broken, &|| false).unwrap();
        assert!((found.lag - 7_000_000).abs() < 500, "{found:?}");
    }

    #[test]
    fn a_file_with_nothing_to_read_and_a_cancel_give_nothing() {
        let whole = TimeRange::new(0, 120_000_000);
        assert!(hear_recording(&mut tape(|_| true), &whole, &|| false).is_none());
        let asked = AtomicUsize::new(0);
        let mut source = tape(|_| false);
        let stop = || asked.fetch_add(1, Ordering::Relaxed) >= 2;
        assert!(hear_recording(&mut source, &whole, &stop).is_none());
        assert_eq!(source.reads, 2);
    }
}
