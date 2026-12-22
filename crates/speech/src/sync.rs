//! A clip's sound heard for matching it with another recording's.

use cutlass_audio::{Listener, Recording};
use cutlass_model::TimeRange;
use cutlass_transcription::PcmSource;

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
    let end = range.start.0.saturating_add(range.duration.0);
    let mut listener: Option<Listener> = None;
    // Sound that could not be read before any could: its length is owed
    // as silence once the rate is known.
    let mut owed = 0_i64;
    let mut at = range.start.0;
    while at < end {
        if cancelled() {
            return None;
        }
        let length = PIECE.min(end - at);
        match source.read(&TimeRange::new(at, length)) {
            Ok(pcm) => {
                let rate = pcm.sample_rate;
                if listener.as_ref().is_none_or(|heard| heard.rate() != rate) {
                    if listener.is_some() {
                        // One file is one rate; this is not its sound.
                        return None;
                    }
                    let mut made = Listener::new(rate)?;
                    made.skip(samples_in(owed, rate));
                    listener = Some(made);
                }
                if let Some(listener) = listener.as_mut() {
                    listener.push(&pcm.samples);
                    // A piece that came back short still took its time.
                    let wanted = samples_in(length, rate);
                    listener.skip(wanted.saturating_sub(pcm.samples.len() as u64));
                }
            }
            Err(_) => match listener.as_mut() {
                Some(listener) => listener.skip(samples_in(length, listener.rate())),
                None => owed = owed.saturating_add(length),
            },
        }
        at = at.saturating_add(length);
    }
    listener.map(Listener::finish)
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
