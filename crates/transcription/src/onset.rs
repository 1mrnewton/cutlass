//! Word starts moved back to where the sound begins.
//!
//! RNN-T gives a word in the frame where the model is sure of it, which is
//! near the word's end, so that frame is a late start: on the Gemini clip
//! "Google" is heard from 120 ms and given at 640 ms. The end is about
//! right. A word starts at the first stretch of sound after the word
//! before it ends, and never later than the frame it was given in.

use crate::words::RecognizedWord;

/// One loudness step, in milliseconds.
const STEP_MS: usize = 10;
/// Sound this far below the loudest step is quiet.
const BELOW_PEAK_DB: f32 = 30.0;
/// Quieter than this is quiet however soft the clip is.
const FLOOR_DB: f32 = -60.0;
/// A start needs this much sound in a row, so a click or a breath after the
/// word before is not taken for the next word.
const RUN_MS: usize = 50;
/// A start moves back at most this far, so a music bed that never goes
/// quiet cannot pull a word far ahead of the voice.
pub(crate) const LEAD_MS: i64 = 800;

/// Move each word's start in `words` (milliseconds from the start of
/// `samples`) back to the sound it begins with.
pub(crate) fn pull_starts(words: &mut [RecognizedWord], samples: &[f32], sample_rate: u32) {
    let loud = loud_steps(samples, sample_rate);
    if loud.is_empty() {
        return;
    }
    let mut floor_ms = 0;
    for word in words.iter_mut() {
        let lowest = floor_ms.max(word.start_ms - LEAD_MS).max(0);
        if let Some(start) = first_run(&loud, lowest, word.start_ms) {
            word.start_ms = start;
        }
        // The next word starts after this one is given, not inside it.
        floor_ms = floor_ms.max(word.end_ms);
    }
}

/// Which 10 ms steps of `samples` have sound.
fn loud_steps(samples: &[f32], sample_rate: u32) -> Vec<bool> {
    let step = (sample_rate as usize * STEP_MS / 1_000).max(1);
    let levels: Vec<f32> = samples
        .chunks(step)
        .map(|chunk| {
            let power =
                chunk.iter().map(|sample| sample * sample).sum::<f32>() / chunk.len() as f32;
            10.0 * (power + 1e-12).log10()
        })
        .collect();
    let peak = levels.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let quiet = (peak - BELOW_PEAK_DB).max(FLOOR_DB);
    levels.into_iter().map(|level| level > quiet).collect()
}

/// The first millisecond in `from..=to` where a run of sound at least
/// [`RUN_MS`] long begins. A run already going at `from` begins there.
fn first_run(loud: &[bool], from: i64, to: i64) -> Option<i64> {
    if to < from {
        return None;
    }
    let step = STEP_MS as i64;
    let first = usize::try_from(from / step).ok()?;
    let last = usize::try_from(to / step)
        .ok()?
        .min(loud.len().checked_sub(1)?);
    let run = RUN_MS / STEP_MS;
    (first..=last)
        .find(|&index| {
            loud.get(index..index + run)
                .is_some_and(|steps| steps.iter().all(|&loud| loud))
        })
        .map(|index| (index as i64 * step).max(from))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;

    fn word(text: &str, start_ms: i64, end_ms: i64) -> RecognizedWord {
        RecognizedWord {
            text: text.to_owned(),
            start_ms,
            end_ms,
        }
    }

    /// Silence with a tone over each `(from_ms, to_ms)`.
    fn sound(total_ms: usize, tones: &[(usize, usize)]) -> Vec<f32> {
        let per_ms = RATE as usize / 1_000;
        let mut samples = vec![0.0; total_ms * per_ms];
        for &(from, to) in tones {
            for (index, sample) in samples[from * per_ms..to * per_ms].iter_mut().enumerate() {
                *sample = 0.5 * (index as f32 * 0.2).sin();
            }
        }
        samples
    }

    #[test]
    fn a_word_given_at_its_end_starts_where_it_is_heard() {
        let samples = sound(2_000, &[(120, 620), (820, 1_240)]);
        let mut words = [word("Google", 640, 800), word("is", 1_360, 1_440)];
        pull_starts(&mut words, &samples, RATE);
        assert_eq!(words[0].start_ms, 120);
        assert_eq!(words[1].start_ms, 820);
        assert_eq!(words[1].end_ms, 1_440);
    }

    #[test]
    fn a_click_after_the_word_before_is_not_a_start() {
        let samples = sound(3_000, &[(100, 600), (2_020, 2_050), (2_300, 2_700)]);
        let mut words = [word("back", 560, 640), word("They", 2_720, 2_800)];
        pull_starts(&mut words, &samples, RATE);
        assert_eq!(words[1].start_ms, 2_300);
    }

    #[test]
    fn a_start_never_moves_later_or_before_the_word_before() {
        let samples = sound(1_000, &[(0, 1_000)]);
        let mut words = [word("they", 300, 380), word("just", 380, 460)];
        pull_starts(&mut words, &samples, RATE);
        assert_eq!(words[0].start_ms, 0);
        assert_eq!(words[1].start_ms, 380);
    }

    #[test]
    fn a_sound_that_never_stops_pulls_a_start_back_at_most_the_lead() {
        let samples = sound(5_000, &[(0, 5_000)]);
        let mut words = [word("late", 3_000, 3_080)];
        pull_starts(&mut words, &samples, RATE);
        assert_eq!(words[0].start_ms, 3_000 - LEAD_MS);
    }

    #[test]
    fn silence_moves_nothing() {
        let samples = sound(1_000, &[]);
        let mut words = [word("hm", 400, 480)];
        pull_starts(&mut words, &samples, RATE);
        assert_eq!(words[0].start_ms, 400);
    }
}
