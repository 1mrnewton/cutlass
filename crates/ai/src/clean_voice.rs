//! Reduce noise, Enhance voice and Isolate voice: a clip's sound cleaned
//! by DeepFilterNet3 ([`cutlass_audio::voice`]) and kept in the project.
//!
//! A clip with Reduce noise or Enhance voice on plays a cleaned sound of
//! the stretch of its file it uses, made here and kept where
//! `cutlass_store::sound_file` says; until it is made, and once both are
//! off, the clip plays its file ([`cutlass_eval::voice_ask`]). Isolate
//! voice makes the voice, and with Keep remaining audio everything else,
//! as sounds of their own that new clips play
//! ([`cutlass_eval::isolate_ask`]).
//!
//! Each sound keeps the file's rate and channels and lines up with it
//! sample for sample, so a clip's trim, speed and direction play it as
//! they play the file. It is a WAV of 32-bit floats, written beside its
//! name and renamed into it whole.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use cutlass_audio::clean::{Clean, Denoiser, VoiceError, clean};
use cutlass_engine::{Media, ReaderFactory};
use cutlass_eval::{VoiceAsk, VoiceClean, voice_ask};
use cutlass_model::{Draft, Micros, SegmentId};
use cutlass_store::{find_sound, sound_file};

use crate::{AiModel, Job, JobError, LOADING, ModelDirs, PROCESSING, need};

/// The stage that reads the clip's file, as the apps show it.
pub const READING: &str = "Reading the clip's sound";

/// The longest stretch a voice tool takes: an hour. The sound is held
/// whole while it is cleaned.
pub const LONGEST: i64 = 3_600_000_000;

/// Said for a stretch longer than [`LONGEST`].
pub const TOO_LONG: &str = "the voice tools take a clip of up to an hour";

/// Whether `ask`'s stretch is short enough to clean, so a shell can say
/// so before a job starts.
///
/// # Errors
///
/// [`TOO_LONG`] for more than [`LONGEST`].
pub fn fits(ask: &VoiceAsk) -> Result<(), &'static str> {
    if ask.range.duration.0 > LONGEST {
        return Err(TOO_LONG);
    }
    Ok(())
}

/// The most sample frames asked of the file in one read.
const WINDOW: u32 = 240_000;

/// The share of the job that is reading the file; cleaning is the rest.
const READ_SHARE: f32 = 0.1;

/// The sounds the clips with Reduce noise or Enhance voice on in `draft`
/// ask for that the project at `root` lacks, each once. A clip whose sound
/// cannot be asked for is left out and logged.
#[must_use]
pub fn missing_sounds(draft: &Draft, root: &Path) -> Vec<VoiceAsk> {
    let mut asks: Vec<VoiceAsk> = Vec::new();
    for segment in draft.tracks.iter().flat_map(|track| &track.segments) {
        if !segment
            .clean_voice
            .as_ref()
            .is_some_and(cutlass_model::CleanVoice::any)
        {
            continue;
        }
        match voice_ask(draft, Some(root), &segment.id) {
            Ok(ask) => {
                if !asks.contains(&ask) && !ask.made(root) {
                    asks.push(ask);
                }
            }
            Err(error) => cutlass_logger::warn!("{}: {error}", segment.id),
        }
    }
    asks
}

/// The name a sound whose job failed is remembered by, so a sweep does not
/// start it again: the sound's key and the stretch of the file.
#[must_use]
pub fn failure_key(ask: &VoiceAsk) -> String {
    format!("voice {:?} {:?}", ask.key(), ask.range)
}

/// What a sweep makes: the [`missing_sounds`] of `draft` whose job has not
/// `failed` ([`failure_key`]). A sound goes missing without its setting
/// changing when the clip is trimmed longer, or the setting was made on
/// another device, by the assistant or over `cutlass mcp`; every shell
/// sweeps so the clip does not go on playing its file uncleaned.
#[must_use]
pub fn due_sounds(draft: &Draft, root: &Path, failed: &HashSet<String>) -> Vec<VoiceAsk> {
    missing_sounds(draft, root)
        .into_iter()
        .filter(|ask| !failed.contains(&failure_key(ask)))
        .collect()
}

/// The sound clip `segment_id` asks for, when the project at `root`
/// lacks it.
///
/// # Errors
///
/// Why it cannot be asked for, for the user.
pub fn missing_sound(
    draft: &Draft,
    root: &Path,
    segment_id: &SegmentId,
) -> Result<Option<VoiceAsk>, String> {
    let ask = voice_ask(draft, Some(root), segment_id).map_err(|error| error.to_string())?;
    Ok((!ask.made(root)).then_some(ask))
}

/// Make each of `asks`' sounds in the project at `root`, with the model
/// from `dirs`, reading the files through `readers`.
///
/// # Errors
///
/// [`JobError::Stopped`] when `job` asked, or why one failed; the sounds
/// made before it are kept.
pub fn make_sounds(
    readers: &ReaderFactory,
    dirs: ModelDirs<'_>,
    asks: &[VoiceAsk],
    root: &Path,
    job: &dyn Job,
) -> Result<(), JobError> {
    if asks.is_empty() {
        return Ok(());
    }
    let denoiser = load(dirs, job)?;
    let share = 1.0 / asks.len() as f32;
    for (index, ask) in asks.iter().enumerate() {
        let part = Part {
            job,
            from: index as f32 * share,
            share,
        };
        let (sound, layout) = read_stretch(readers, ask, &part)?;
        job.stage(PROCESSING);
        let cleaned = run(&denoiser, &sound, layout, how(ask.clean), &part)?;
        write_sound(root, ask, layout, &cleaned)?;
    }
    job.fraction(1.0);
    Ok(())
}

/// What Isolate voice made: the voice, and with Keep remaining audio the
/// rest, each a sound in the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Isolated {
    pub voice: PathBuf,
    pub rest: Option<PathBuf>,
}

/// Pull the voice out of `voice`'s stretch, with `keep_rest` everything
/// else too, into the project at `root`. A sound already made is used as
/// it is.
///
/// # Errors
///
/// [`JobError::Stopped`] when `job` asked, or why it failed.
pub fn isolate(
    readers: &ReaderFactory,
    dirs: ModelDirs<'_>,
    voice: &VoiceAsk,
    keep_rest: bool,
    root: &Path,
    job: &dyn Job,
) -> Result<Isolated, JobError> {
    let rest = keep_rest.then(|| VoiceAsk {
        clean: VoiceClean::Rest,
        ..voice.clone()
    });
    let found = |ask: &VoiceAsk| {
        find_sound(root, ask.clean.kind(), &ask.key(), &ask.range)
            .filter(|(_, range)| range == &ask.range)
            .map(|(path, _)| path)
    };
    if let Some(made) = found(voice)
        && rest.as_ref().is_none_or(|rest| found(rest).is_some())
    {
        return Ok(Isolated {
            voice: made,
            rest: rest.as_ref().and_then(found),
        });
    }
    let denoiser = load(dirs, job)?;
    let part = Part {
        job,
        from: 0.0,
        share: 1.0,
    };
    let (sound, layout) = read_stretch(readers, voice, &part)?;
    job.stage(PROCESSING);
    let cleaned = run(&denoiser, &sound, layout, Clean::Voice, &part)?;
    let voice_path = write_sound(root, voice, layout, &cleaned)?;
    let rest_path = match &rest {
        Some(rest) => {
            let others: Vec<f32> = sound.iter().zip(&cleaned).map(|(a, b)| a - b).collect();
            Some(write_sound(root, rest, layout, &others)?)
        }
        None => None,
    };
    job.fraction(1.0);
    Ok(Isolated {
        voice: voice_path,
        rest: rest_path,
    })
}

/// The voice tool `clean` is, for the model.
fn how(clean: VoiceClean) -> Clean {
    match clean {
        VoiceClean::Clean {
            reduce_noise,
            enhance,
        } => match (reduce_noise, enhance) {
            (true, Some(intensity)) => Clean::Both {
                intensity: f32::from(intensity),
            },
            (false, Some(intensity)) => Clean::EnhanceVoice {
                intensity: f32::from(intensity),
            },
            (_, None) => Clean::ReduceNoise,
        },
        VoiceClean::Voice => Clean::Voice,
        VoiceClean::Rest => Clean::Rest,
    }
}

/// One sound's share of a job of several.
struct Part<'a> {
    job: &'a dyn Job,
    from: f32,
    share: f32,
}

impl Part<'_> {
    fn fraction(&self, done: f32) {
        self.job
            .fraction(self.from + self.share * done.clamp(0.0, 1.0));
    }
}

fn load(dirs: ModelDirs<'_>, job: &dyn Job) -> Result<Denoiser, JobError> {
    need(dirs, &[AiModel::Voice])?;
    job.stage(LOADING);
    Denoiser::load(&dirs(AiModel::Voice)).map_err(|error| JobError::Failed(error.to_string()))
}

/// The sound's rate and channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    rate: u32,
    channels: usize,
}

/// `ask`'s stretch of its file, interleaved at the file's rate and
/// channels, as the player reads it. Sound that cannot be read is
/// silence, so the rest keeps its time.
fn read_stretch(
    readers: &ReaderFactory,
    ask: &VoiceAsk,
    part: &Part<'_>,
) -> Result<(Vec<f32>, Layout), JobError> {
    let failed = |reason: &str| JobError::Failed(reason.to_owned());
    fits(ask).map_err(failed)?;
    part.job.stage(READING);
    let mut media = readers
        .open(&ask.source)
        .map_err(|_| failed("the clip's file could not be opened"))?;
    let rate = media
        .info()
        .streams
        .iter()
        .find_map(|stream| stream.sample_rate.filter(|rate| *rate > 0))
        .ok_or_else(|| failed("the clip's file has no sound"))?;
    let total = frames_in(ask.range.duration.0, rate);
    let mut layout = None;
    let mut sound = Vec::new();
    let mut read = 0_usize;
    while read < total {
        if part.job.cancelled() {
            return Err(JobError::Stopped);
        }
        let frames = u32::try_from(total - read).unwrap_or(WINDOW).min(WINDOW);
        let at = Micros(ask.range.start.0.saturating_add(micros_of(read, rate)));
        let window = window(&mut media, at, frames, rate);
        let channels = match (layout, &window) {
            (Some(Layout { channels, .. }), _) => channels,
            (None, Some((_, channels))) => {
                layout = Some(Layout {
                    rate,
                    channels: *channels,
                });
                sound.resize(read * channels, 0.0);
                *channels
            }
            (None, None) => 0,
        };
        let end = (read + frames as usize) * channels;
        if let Some((samples, got)) = window
            && got == channels
        {
            sound.extend_from_slice(&samples[..samples.len().min(end - sound.len())]);
        }
        sound.resize(end, 0.0);
        read += frames as usize;
        part.fraction(READ_SHARE * read as f32 / total as f32);
    }
    let layout = layout.ok_or_else(|| failed("the clip's sound could not be read"))?;
    sound.resize(total * layout.channels, 0.0);
    Ok((sound, layout))
}

/// One read of the file: its samples, interleaved, and its channels.
fn window(media: &mut Media, at: Micros, frames: u32, rate: u32) -> Option<(Vec<f32>, usize)> {
    let pcm = media.audio_from(at, frames).ok()?;
    let channels = pcm.layout.len();
    if pcm.rate != rate || channels == 0 {
        return None;
    }
    let samples = match pcm.as_f32() {
        Some(samples) => samples.to_vec(),
        None => pcm
            .as_i16()?
            .iter()
            .map(|sample| f32::from(*sample) / 32_768.0)
            .collect(),
    };
    Some((samples, channels))
}

fn run(
    denoiser: &Denoiser,
    sound: &[f32],
    layout: Layout,
    how: Clean,
    part: &Part<'_>,
) -> Result<Vec<f32>, JobError> {
    let started = std::time::Instant::now();
    let cleaned = clean(
        denoiser,
        sound,
        layout.channels,
        layout.rate,
        how,
        &mut |done| {
            part.fraction(READ_SHARE + (1.0 - READ_SHARE) * done);
            !part.job.cancelled()
        },
    )
    .map_err(|error| match error {
        VoiceError::Stopped => JobError::Stopped,
        error => JobError::Failed(error.to_string()),
    })?;
    cutlass_logger::info!(
        "{how:?}: {:.1} s of {} channel sound cleaned in {:.1?}",
        sound.len() as f64 / layout.channels.max(1) as f64 / f64::from(layout.rate),
        layout.channels,
        started.elapsed()
    );
    Ok(cleaned)
}

/// Write `samples` as `ask`'s sound in the project at `root`: beside its
/// name first, then renamed, so a sound is there whole or not at all.
fn write_sound(
    root: &Path,
    ask: &VoiceAsk,
    layout: Layout,
    samples: &[f32],
) -> Result<PathBuf, JobError> {
    let failed = |error: &dyn std::fmt::Display| JobError::Failed(error.to_string());
    let path = sound_file(root, ask.clean.kind(), &ask.key(), &ask.range)
        .map_err(|error| failed(&error))?;
    let part = path.with_extension("wav.part");
    let written = std::fs::File::create(&part)
        .map(std::io::BufWriter::new)
        .and_then(|mut file| {
            write_float_wav(&mut file, layout.rate, layout.channels, samples)?;
            file.into_inner()
                .map_err(std::io::IntoInnerError::into_error)?
                .sync_all()
        })
        .and_then(|()| std::fs::rename(&part, &path));
    if let Err(error) = written {
        let _ = std::fs::remove_file(&part);
        return Err(failed(&error));
    }
    Ok(path)
}

/// A WAV of 32-bit floats (format 3, with its `fact` chunk).
fn write_float_wav(
    out: &mut dyn Write,
    rate: u32,
    channels: usize,
    samples: &[f32],
) -> std::io::Result<()> {
    let too_big = || std::io::Error::other("the sound is too long for a WAV");
    let channels_u16 = u16::try_from(channels).map_err(|_| too_big())?;
    let block = channels_u16.checked_mul(4).ok_or_else(too_big)?;
    let data = u32::try_from(samples.len())
        .ok()
        .and_then(|count| count.checked_mul(4))
        .filter(|data| *data <= u32::MAX - 50)
        .ok_or_else(too_big)?;
    let frames = u32::try_from(samples.len() / channels.max(1)).map_err(|_| too_big())?;
    let mut head = Vec::with_capacity(58);
    head.extend_from_slice(b"RIFF");
    head.extend_from_slice(&(50 + data).to_le_bytes());
    head.extend_from_slice(b"WAVEfmt ");
    head.extend_from_slice(&18_u32.to_le_bytes());
    head.extend_from_slice(&3_u16.to_le_bytes());
    head.extend_from_slice(&channels_u16.to_le_bytes());
    head.extend_from_slice(&rate.to_le_bytes());
    head.extend_from_slice(&rate.saturating_mul(u32::from(block)).to_le_bytes());
    head.extend_from_slice(&block.to_le_bytes());
    head.extend_from_slice(&32_u16.to_le_bytes());
    head.extend_from_slice(&0_u16.to_le_bytes());
    head.extend_from_slice(b"fact");
    head.extend_from_slice(&4_u32.to_le_bytes());
    head.extend_from_slice(&frames.to_le_bytes());
    head.extend_from_slice(b"data");
    head.extend_from_slice(&data.to_le_bytes());
    out.write_all(&head)?;
    for sample in samples {
        out.write_all(&sample.to_le_bytes())?;
    }
    Ok(())
}

/// The sample frames `micros` of sound take at `rate`.
fn frames_in(micros: i64, rate: u32) -> usize {
    let micros = u64::try_from(micros).unwrap_or(0);
    usize::try_from(micros.saturating_mul(u64::from(rate)) / 1_000_000).unwrap_or(usize::MAX)
}

/// The time `frames` take at `rate`, in microseconds.
fn micros_of(frames: usize, rate: u32) -> i64 {
    i64::try_from(frames as u128 * 1_000_000 / u128::from(rate.max(1))).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests;
