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
//! name and renamed into it whole. The file is read, cleaned and written a
//! piece at a time, so a long clip takes no more memory than a short one;
//! Enhance voice keeps the voice in a file beside it meanwhile. Each job
//! writes files of its own name there and holds a lock on them, so two
//! jobs making the same sound, one stopped as the next starts, do not
//! remove or write each other's, and the files of a job that died are
//! removed by the next job for a sound in that folder.

use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_audio::clean::{Clean, Denoiser, Shape, Through, VoiceError, clean_through};
use cutlass_engine::{Media, ReaderFactory};
use cutlass_eval::{Missing, VoiceAsk, VoiceClean, missing_voices, voice_ask};
use cutlass_model::{Draft, Micros, SegmentId};
use cutlass_store::{find_sound, sound_file};

use crate::{AiModel, Job, JobError, LOADING, ModelDirs, PROCESSING, need};

/// The stage that reads the clip's file, as the apps show it.
pub const READING: &str = "Reading the clip's sound";

/// The longest stretch a voice tool takes: an hour.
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

/// The sounds the clips with Reduce noise or Enhance voice on in `draft`,
/// and in its compound clips, ask for that the project at `root` lacks,
/// each once. A clip whose sound cannot be asked for is left out and
/// logged.
#[must_use]
pub fn missing_sounds(draft: &Draft, root: &Path) -> Vec<VoiceAsk> {
    let mut asks: Vec<VoiceAsk> = Vec::new();
    for Missing { ask, .. } in missing_voices(draft, root, None) {
        if !asks.contains(&ask) {
            asks.push(ask);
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
        run(&denoiser, readers, ask, how(ask.clean), None, root, &part)?;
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
    let (voice_path, rest_path) = run(
        &denoiser,
        readers,
        voice,
        Clean::Voice,
        rest.as_ref(),
        root,
        &part,
    )?;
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

/// The share of the job that is reading the file; cleaning is the rest.
const READ_SHARE: f32 = 0.1;

impl From<VoiceError> for JobError {
    fn from(error: VoiceError) -> Self {
        match error {
            VoiceError::Stopped => Self::Stopped,
            error => Self::Failed(error.to_string()),
        }
    }
}

fn failed(error: &dyn std::fmt::Display) -> JobError {
    JobError::Failed(error.to_string())
}

/// An ask's stretch of its file, read a window at a time at the file's rate
/// and channels, as the player reads it. Sound that cannot be read is
/// silence, so the rest keeps its time.
struct Stretch {
    media: Media,
    start: Micros,
    shape: Shape,
    /// The frames read so far.
    read: usize,
    /// The first window that could be read, which told the channels, and
    /// the frame it starts at.
    first: Option<(usize, Vec<f32>)>,
}

impl Stretch {
    fn open(readers: &ReaderFactory, ask: &VoiceAsk, part: &Part<'_>) -> Result<Self, JobError> {
        fits(ask).map_err(|error| failed(&error))?;
        part.job.stage(READING);
        let mut media = readers
            .open(&ask.source)
            .map_err(|_| failed(&"the clip's file could not be opened"))?;
        let rate = media
            .info()
            .streams
            .iter()
            .find_map(|stream| stream.sample_rate.filter(|rate| *rate > 0))
            .ok_or_else(|| failed(&"the clip's file has no sound"))?;
        let frames = frames_in(ask.range.duration.0, rate);
        let start = ask.range.start;
        let mut at = 0;
        while at < frames {
            if part.job.cancelled() {
                return Err(JobError::Stopped);
            }
            let next = next_window(at, frames);
            if let Some((samples, channels)) =
                window(&mut media, time_at(start, at, rate), next, rate)
            {
                return Ok(Self {
                    media,
                    start,
                    shape: Shape {
                        rate,
                        channels,
                        frames,
                    },
                    read: 0,
                    first: Some((at, samples)),
                });
            }
            at += next as usize;
        }
        Err(failed(&"the clip's sound could not be read"))
    }

    /// Add the next window to `into`; nothing once the stretch has ended.
    fn next(&mut self, into: &mut Vec<f32>) {
        let Shape {
            rate,
            channels,
            frames,
        } = self.shape;
        let next = next_window(self.read, frames);
        let end = into.len() + next as usize * channels;
        let samples = match self.first.take() {
            // The windows before it could not be read.
            Some((at, samples)) if self.read < at => {
                self.first = Some((at, samples));
                None
            }
            Some((_, samples)) => Some(samples),
            None => window(
                &mut self.media,
                time_at(self.start, self.read, rate),
                next,
                rate,
            )
            .filter(|(_, got)| *got == channels)
            .map(|(samples, _)| samples),
        };
        into.extend(samples.unwrap_or_default());
        into.resize(end, 0.0);
        self.read += next as usize;
    }
}

/// The sample frames to read next at `read` of `frames`.
fn next_window(read: usize, frames: usize) -> u32 {
    u32::try_from(frames - read).unwrap_or(WINDOW).min(WINDOW)
}

/// The file's time of a stretch's frame `read`.
fn time_at(start: Micros, read: usize, rate: u32) -> Micros {
    Micros(start.0.saturating_add(micros_of(read, rate)))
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

/// Clean `ask`'s stretch as `how` says into its sound in the project at
/// `root`, and with `rest` everything the cleaning took out into that one.
/// The files written.
fn run(
    denoiser: &Denoiser,
    readers: &ReaderFactory,
    ask: &VoiceAsk,
    how: Clean,
    rest: Option<&VoiceAsk>,
    root: &Path,
    part: &Part<'_>,
) -> Result<(PathBuf, Option<PathBuf>), JobError> {
    let stretch = Stretch::open(readers, ask, part)?;
    let shape = stretch.shape;
    part.job.stage(PROCESSING);
    let started = std::time::Instant::now();
    let sound = SoundFile::create(root, ask, shape)?;
    let mut work = Work {
        stretch,
        aside: None,
        aside_at: sound.path.clone(),
        sound,
        rest: rest
            .map(|rest| SoundFile::create(root, rest, shape))
            .transpose()?,
        source: VecDeque::new(),
        cleaned: 0.0,
        part,
    };
    clean_through(denoiser, shape, how, &mut work)?;
    cutlass_logger::info!(
        "{how:?}: {:.1} s of {} channel sound cleaned in {:.1?}",
        shape.frames as f64 / f64::from(shape.rate),
        shape.channels,
        started.elapsed()
    );
    let Work { sound, rest, .. } = work;
    Ok((sound.finish()?, rest.map(SoundFile::finish).transpose()?))
}

/// A sound on its way from the clip's file to its own.
struct Work<'a> {
    stretch: Stretch,
    sound: SoundFile,
    /// What the cleaning takes out, for Keep remaining audio, and the file's
    /// samples whose cleaned ones are not out yet.
    rest: Option<SoundFile>,
    source: VecDeque<f32>,
    /// The voice, kept while Enhance voice hears how loud it is.
    aside: Option<Aside>,
    /// The sound the voice is put aside beside.
    aside_at: PathBuf,
    /// The share of the cleaning that is done.
    cleaned: f32,
    part: &'a Part<'a>,
}

impl Work<'_> {
    /// Say how far the job is, and answer whether to go on.
    fn heard(&self) -> bool {
        let read = self.stretch.read as f32 / self.stretch.shape.frames.max(1) as f32;
        self.part
            .fraction(READ_SHARE * read + (1.0 - READ_SHARE) * self.cleaned);
        !self.part.job.cancelled()
    }
}

impl Through for Work<'_> {
    type Error = JobError;

    fn read(&mut self, into: &mut Vec<f32>) -> Result<(), JobError> {
        if self.part.job.cancelled() {
            return Err(JobError::Stopped);
        }
        self.stretch.next(into);
        if !self.heard() {
            return Err(JobError::Stopped);
        }
        if self.rest.is_some() {
            self.source.extend(into.iter());
        }
        Ok(())
    }

    fn write(&mut self, cleaned: &[f32]) -> Result<(), JobError> {
        self.sound.write(cleaned)?;
        if let Some(rest) = &mut self.rest {
            let count = cleaned.len().min(self.source.len());
            let others: Vec<f32> = self
                .source
                .drain(..count)
                .zip(cleaned)
                .map(|(sound, voice)| sound - voice)
                .collect();
            rest.write(&others)?;
        }
        Ok(())
    }

    fn put_aside(&mut self, voice: &[f32]) -> Result<(), JobError> {
        let aside = match &mut self.aside {
            Some(aside) => aside,
            none => none.insert(Aside::create(&self.aside_at)?),
        };
        aside.write(voice)
    }

    fn back_to_start(&mut self) -> Result<(), JobError> {
        self.aside.as_mut().map_or(Ok(()), Aside::back_to_start)
    }

    fn take_back(&mut self, into: &mut Vec<f32>) -> Result<(), JobError> {
        let most = WINDOW as usize * self.stretch.shape.channels;
        self.aside
            .as_mut()
            .map_or(Ok(()), |aside| aside.read(most, into))
    }

    fn done(&mut self, share: f32) -> bool {
        self.cleaned = share;
        self.heard()
    }
}

/// What the name of a sound being written ends in, after the sound's name
/// and its job's.
const PART: &str = "part";

/// The same for the voice Enhance voice puts aside.
const VOICE: &str = "voice";

/// A file of one job's own, removed when it is dropped unless it is
/// renamed first.
///
/// Its name is the sound's with the process and a count after it, so no
/// other job, here or in another process, makes, writes or removes a file
/// of that name: a job stopped while the next one for the same sound has
/// started removes only its own. The job holds a lock on it until then,
/// which is how [`sweep`] tells it from one a dead job left.
struct Scratch {
    path: PathBuf,
    /// Taken before the file is removed: Windows keeps an open one.
    file: Option<File>,
}

impl Scratch {
    /// A new file beside `sound` whose name ends in `kind`.
    fn create(sound: &Path, kind: &str) -> Result<Self, JobError> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = sound
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| failed(&"the sound has no name"))?;
        loop {
            let count = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                sound.with_file_name(format!("{name}.{}-{count}.{kind}", std::process::id()));
            match File::options()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => {
                    // Where a file cannot be locked, none is swept.
                    let _ = file.try_lock();
                    return Ok(Self {
                        path,
                        file: Some(file),
                    });
                }
                // A process of the same number left it: take the next.
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(failed(&error)),
            }
        }
    }

    fn file(&mut self) -> std::io::Result<&mut File> {
        self.file
            .as_mut()
            .ok_or_else(|| std::io::ErrorKind::NotFound.into())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        self.file = None;
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Remove the files in `sound`'s folder that jobs no longer running left,
/// for this sound or any other: an app closed in the middle of a long clip
/// leaves up to the sound's size twice, and a sound whose setting or clip
/// has since changed is never asked for by that name again. A job still
/// running, in any process, holds a lock on its own; one that has made its
/// file and not yet locked it has written nothing, so an empty file stays.
fn sweep(sound: &Path) {
    let Some(entries) = sound.parent().and_then(|folder| folder.read_dir().ok()) else {
        return;
    };
    for entry in entries.flatten() {
        let found = entry.file_name();
        let Some(found) = found.to_str() else {
            continue;
        };
        // `<sound>.wav.part` as it was first named, or
        // `<sound>.wav.<job>.part`, and the same for a voice.
        let Some((sound, kind)) = found.rsplit_once('.') else {
            continue;
        };
        if (kind != PART && kind != VOICE) || !format!("{sound}.").contains(".wav.") {
            continue;
        }
        let path = entry.path();
        let left = File::options().write(true).open(&path).is_ok_and(|file| {
            file.metadata().is_ok_and(|data| data.len() > 0) && file.try_lock().is_ok()
        });
        if left {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Write `samples` to `file` as 32-bit floats.
fn write_floats(file: &mut File, samples: &[f32]) -> std::io::Result<()> {
    let mut out = BufWriter::with_capacity(1 << 16, file);
    for sample in samples {
        out.write_all(&sample.to_le_bytes())?;
    }
    out.flush()
}

/// Samples put aside in a file, to be read again from the start.
struct Aside {
    scratch: Scratch,
    samples: usize,
    read: usize,
}

impl Aside {
    /// A file for the voice of the sound at `sound`.
    fn create(sound: &Path) -> Result<Self, JobError> {
        Ok(Self {
            scratch: Scratch::create(sound, VOICE)?,
            samples: 0,
            read: 0,
        })
    }

    fn write(&mut self, samples: &[f32]) -> Result<(), JobError> {
        self.samples += samples.len();
        self.scratch
            .file()
            .and_then(|file| write_floats(file, samples))
            .map_err(|error| failed(&error))
    }

    fn back_to_start(&mut self) -> Result<(), JobError> {
        self.read = 0;
        self.scratch
            .file()
            .and_then(|file| file.seek(SeekFrom::Start(0)))
            .map_err(|error| failed(&error))?;
        Ok(())
    }

    /// Add the next samples to `into`, `most` of them at the most.
    fn read(&mut self, most: usize, into: &mut Vec<f32>) -> Result<(), JobError> {
        let count = most.min(self.samples - self.read);
        let mut bytes = vec![0; count * 4];
        self.scratch
            .file()
            .and_then(|file| file.read_exact(&mut bytes))
            .map_err(|error| failed(&error))?;
        into.extend(bytes.as_chunks().0.iter().copied().map(f32::from_le_bytes));
        self.read += count;
        Ok(())
    }
}

/// A sound being written into the project: beside its name first, then
/// renamed, so a sound is there whole or not at all.
struct SoundFile {
    path: PathBuf,
    scratch: Scratch,
}

impl SoundFile {
    /// `ask`'s sound in the project at `root`.
    fn create(root: &Path, ask: &VoiceAsk, shape: Shape) -> Result<Self, JobError> {
        let path = sound_file(root, ask.clean.kind(), &ask.key(), &ask.range)
            .map_err(|error| failed(&error))?;
        sweep(&path);
        let mut scratch = Scratch::create(&path, PART)?;
        wav_head(shape)
            .and_then(|head| scratch.file()?.write_all(&head))
            .map_err(|error| failed(&error))?;
        Ok(Self { path, scratch })
    }

    fn write(&mut self, samples: &[f32]) -> Result<(), JobError> {
        self.scratch
            .file()
            .and_then(|file| write_floats(file, samples))
            .map_err(|error| failed(&error))
    }

    fn finish(mut self) -> Result<PathBuf, JobError> {
        self.scratch
            .file()
            .and_then(|file| file.sync_all())
            .map_err(|error| failed(&error))?;
        self.scratch.file = None;
        std::fs::rename(&self.scratch.path, &self.path).map_err(|error| failed(&error))?;
        Ok(self.path.clone())
    }
}

/// What goes before the samples of a WAV of 32-bit floats (format 3, with
/// its `fact` chunk).
fn wav_head(shape: Shape) -> std::io::Result<Vec<u8>> {
    let too_big = || std::io::Error::other("the sound is too long for a WAV");
    let rate = shape.rate;
    let channels_u16 = u16::try_from(shape.channels).map_err(|_| too_big())?;
    let block = channels_u16.checked_mul(4).ok_or_else(too_big)?;
    let frames = u32::try_from(shape.frames).map_err(|_| too_big())?;
    let data = frames
        .checked_mul(u32::from(block))
        .filter(|data| *data <= u32::MAX - 50)
        .ok_or_else(too_big)?;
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
    Ok(head)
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
