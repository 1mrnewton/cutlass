//! Auto beats: hear where the beats of an audio clip fall.
//!
//! The clip's sound is read as the player reads it and heard by the beat
//! model. The beats come back as times from the start of the sound the clip
//! plays; [`sources_of`] makes them times in its file, which a beat mark
//! stores. Marking them is the app's, in one undo step.

use std::path::Path;

use cutlass_codec::access::{ChannelLayout, Pcm};
use cutlass_engine::{Media, ReaderFactory};
use cutlass_model::{Draft, MaterialId, Micros, beats_to_mark, segment_beats, user_beats};
use cutlass_session::Request;
use cutlass_transcription::HeardClip;
use cutlass_vision::{BEATS_MAX_SAMPLES, BEATS_MIN_SAMPLES, BEATS_RATE, BeatModel, Compute};

use crate::{AiModel, Job, JobError, LOADING, ModelDirs, need};

/// The stages of the job, as the apps show them.
pub const LISTENING: &str = "Listening to the clip";
pub const FINDING: &str = "Finding the beats";

/// The sound resampled at a time: half a minute, so a long file is never
/// held whole at its own rate.
const PIECE: i64 = 30_000_000;

/// The most sample frames asked of the file in one read: the engine's own
/// limit is 480,000, ten seconds at 48 kHz.
const WINDOW: u32 = 240_000;

/// The share of the job that is reading the file; the rest is the model.
const READING: f32 = 0.2;

/// The samples `micros` of sound take at `rate`.
fn samples_at(micros: i64, rate: u32) -> usize {
    let micros = u64::try_from(micros).unwrap_or(0);
    usize::try_from(micros.saturating_mul(u64::from(rate)) / 1_000_000).unwrap_or(usize::MAX)
}

/// The samples `micros` of sound take at the model's rate.
#[must_use]
pub fn samples_in(micros: i64) -> usize {
    samples_at(micros, BEATS_RATE)
}

/// Whether `clip`'s beats can be found: it plays at one speed, for a length
/// the model hears.
///
/// # Errors
///
/// Why not, for the user.
pub fn hearable(clip: &HeardClip) -> Result<(), &'static str> {
    if !clip.speed_holds {
        return Err("the clip does not play at one speed");
    }
    let samples = samples_in(clip.range.duration.0);
    if samples < BEATS_MIN_SAMPLES {
        return Err("the clip is too short to have beats");
    }
    if samples > BEATS_MAX_SAMPLES {
        return Err("the clip is too long to find its beats");
    }
    Ok(())
}

/// `samples` at `rate`, at the model's rate.
fn at_model_rate(rate: u32, samples: Vec<f32>) -> Option<Vec<f32>> {
    if rate == BEATS_RATE {
        return Some(samples);
    }
    let pcm = Pcm::from_f32(rate, ChannelLayout::mono(), samples).ok()?;
    let fitted = cutlass_audio::resample(&pcm, BEATS_RATE).ok()?;
    fitted.as_f32().map(<[f32]>::to_vec)
}

/// `pcm` as one channel: the mean of each frame's channels.
fn mono(pcm: &Pcm) -> Option<Vec<f32>> {
    let channels = pcm.layout.len();
    let samples = pcm.as_f32()?;
    if channels == 0 {
        return None;
    }
    Some(
        samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect(),
    )
}

/// The stretch of its file `clip` plays, mono at the model's rate.
///
/// The file is read as the player reads it, so a beat is found where it
/// is heard: a decoder's start-up samples are already gone. Sound that
/// cannot be read is silence, so the rest keeps its time. `None` when
/// none of it could be read, or the job was stopped.
pub fn clip_sound(media: &mut Media, clip: &HeardClip, job: &dyn Job) -> Option<Vec<f32>> {
    let rate = media
        .info()
        .streams
        .iter()
        .find_map(|stream| stream.sample_rate.filter(|rate| *rate > 0))?;
    let length = clip.range.duration.0;
    let total = samples_at(length, rate);
    let piece = samples_at(PIECE, rate).max(1);
    let mut sound: Vec<f32> = Vec::with_capacity(samples_in(length));
    // Sound at the file's rate, waiting to be fitted to the model's.
    let mut waiting: Vec<f32> = Vec::with_capacity(piece.min(total));
    let mut heard = false;
    let mut read = 0_usize;
    while read < total {
        if job.cancelled() {
            return None;
        }
        let frames = u32::try_from(total - read).unwrap_or(WINDOW).min(WINDOW);
        // Each read starts on the sample the last one ended on, which the
        // engine continues without a seek.
        let offset = i64::try_from(read as u128 * 1_000_000 / u128::from(rate)).ok()?;
        let start = Micros(clip.range.start.0.saturating_add(offset));
        let window = media
            .audio_from(start, frames)
            .ok()
            .filter(|pcm| pcm.rate == rate)
            .and_then(|pcm| mono(&pcm));
        let end = waiting.len() + frames as usize;
        if let Some(samples) = window {
            heard = true;
            waiting.extend_from_slice(&samples[..samples.len().min(frames as usize)]);
        }
        waiting.resize(end, 0.0);
        read += frames as usize;
        if waiting.len() >= piece || read >= total {
            // Each piece ends on the sample its time ends on, so rounding
            // never adds up along the clip.
            let done = i64::try_from(read as u128 * 1_000_000 / u128::from(rate)).ok()?;
            let end = if read >= total {
                samples_in(length)
            } else {
                samples_in(done)
            };
            if let Some(fitted) = at_model_rate(rate, std::mem::take(&mut waiting)) {
                let room = end.saturating_sub(sound.len());
                sound.extend_from_slice(&fitted[..fitted.len().min(room)]);
            }
            sound.resize(end, 0.0);
        }
        job.fraction(READING * read as f32 / total as f32);
    }
    heard.then_some(sound)
}

/// `beats`, times from the start of the sound `clip` plays, as times in
/// its file. A clip played backwards meets its last beat first.
#[must_use]
pub fn sources_of(clip: &HeardClip, beats: &[i64]) -> Vec<i64> {
    beats
        .iter()
        .filter_map(|beat| {
            let offset = if clip.reverse {
                clip.range.duration.0.saturating_sub(*beat)
            } else {
                *beat
            };
            clip.range.start.0.checked_add(offset)
        })
        .collect()
}

/// The requests that mark `beats`, found in `clip`, on it: one for each
/// beat not marked yet, the first making the clip's beats material
/// `material_id` when it has none. `None` when the clip is no longer in
/// `draft`.
#[must_use]
pub fn beat_requests(
    draft: &Draft,
    clip: &HeardClip,
    beats: &[i64],
    material_id: &MaterialId,
) -> Option<Vec<Request>> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == clip.source_id)?;
    let marked = segment_beats(&draft.materials, segment)
        .map(user_beats)
        .unwrap_or_default();
    let sources = beats_to_mark(segment, &marked, &sources_of(clip, beats));
    Some(
        sources
            .iter()
            .map(|source| Request::AddBeat {
                segment_id: clip.source_id.clone(),
                source: Micros(*source),
                material_id: material_id.clone(),
            })
            .collect(),
    )
}

/// Hear `clip`, whose file is `file`, with the beat model from `dirs` on
/// `compute`: its beats in microseconds from the start of the sound it
/// plays.
///
/// # Errors
///
/// [`JobError::Stopped`] when `job` asked, or why it failed.
pub fn find_beats(
    readers: &ReaderFactory,
    file: &Path,
    dirs: ModelDirs<'_>,
    compute: Compute,
    clip: &HeardClip,
    job: &dyn Job,
) -> Result<Vec<i64>, JobError> {
    need(dirs, &[AiModel::Beats])?;
    job.stage(LISTENING);
    let sound = readers
        .open(file)
        .ok()
        .and_then(|mut media| clip_sound(&mut media, clip, job));
    let Some(sound) = sound else {
        if job.cancelled() {
            return Err(JobError::Stopped);
        }
        return Err(JobError::Failed(
            "the clip's sound could not be read".to_owned(),
        ));
    };
    job.stage(LOADING);
    let model = BeatModel::load(&dirs(AiModel::Beats), compute)?;
    job.stage(FINDING);
    let started = std::time::Instant::now();
    let found = model
        .find(&sound, &mut |done| {
            job.fraction(READING + (1.0 - READING) * done);
            !job.cancelled()
        })?
        .ok_or(JobError::Stopped)?;
    cutlass_logger::info!(
        "{} beats heard in {:.1} s of sound on the {compute:?} in {:.1?}",
        found.beats.len(),
        sound.len() as f64 / f64::from(BEATS_RATE),
        started.elapsed()
    );
    Ok(found.beats)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{SegmentId, TimeRange};

    use super::*;

    fn clip(start: i64, duration: i64, reverse: bool) -> HeardClip {
        HeardClip {
            source_id: SegmentId::new("song"),
            path: "song.wav".to_owned(),
            range: TimeRange::new(start, duration),
            reverse,
            speed_holds: true,
            target: TimeRange::new(0, duration),
        }
    }

    #[test]
    fn beats_become_times_in_the_file_and_a_reversed_clip_meets_its_last_first() {
        let forward = clip(2_000_000, 10_000_000, false);
        assert_eq!(sources_of(&forward, &[0, 500_000]), [2_000_000, 2_500_000]);
        let backward = clip(2_000_000, 10_000_000, true);
        assert_eq!(
            sources_of(&backward, &[0, 500_000]),
            [12_000_000, 11_500_000]
        );
    }

    #[test]
    fn only_a_clip_at_one_speed_and_a_length_the_model_hears_is_heard() {
        assert!(hearable(&clip(0, 10_000_000, false)).is_ok());
        assert_eq!(
            hearable(&clip(0, 10, false)),
            Err("the clip is too short to have beats")
        );
        let mut slowed = clip(0, 10_000_000, false);
        slowed.speed_holds = false;
        assert_eq!(
            hearable(&slowed),
            Err("the clip does not play at one speed")
        );
        let too_long = BEATS_MAX_SAMPLES as i64 / i64::from(BEATS_RATE) * 1_000_000 + 2_000_000;
        assert_eq!(
            hearable(&clip(0, too_long, false)),
            Err("the clip is too long to find its beats")
        );
    }
}
