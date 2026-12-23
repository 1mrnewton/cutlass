//! A clip's sound for the jobs that listen to it: captions, hearing a
//! stretch, and the desktop's Sync.
//!
//! The file is read as the player reads it, through the engine. A sample
//! asked for at a time is the sample heard at that time: a decoder's
//! start-up samples are gone and a file's edit list is followed, so a word
//! or a match is found where it plays.

use std::path::{Path, PathBuf};

use cutlass_engine::{EngineError, Media, ReaderFactory};
use cutlass_model::{Micros, TimeRange};
use cutlass_transcription::{Pcm, PcmSource, PrepareError};

/// The most sample frames asked of the file in one read: the engine's own
/// limit is 480,000, ten seconds at 48 kHz.
const WINDOW: u32 = 240_000;

/// A [`PcmSource`] that reads one media file through the engine.
pub struct MediaSource {
    readers: ReaderFactory,
    path: PathBuf,
    /// The open file, kept between reads so a read that starts where the
    /// last one ended goes on without a seek.
    media: Option<Media>,
}

impl MediaSource {
    /// Reads `path` through `readers`, the engine's own.
    #[must_use]
    pub fn new(readers: &ReaderFactory, path: impl Into<PathBuf>) -> Self {
        Self {
            readers: readers.clone(),
            path: path.into(),
            media: None,
        }
    }
}

impl PcmSource for MediaSource {
    fn read(&mut self, range: &TimeRange) -> Result<Pcm, PrepareError> {
        self.read_until(range, &|| false)
    }

    fn read_until(
        &mut self,
        range: &TimeRange,
        stop: &dyn Fn() -> bool,
    ) -> Result<Pcm, PrepareError> {
        if range.duration.0 <= 0 || range.start.0 < 0 {
            return Err(PrepareError::Range);
        }
        let end = range
            .start
            .0
            .checked_add(range.duration.0)
            .ok_or(PrepareError::Range)?;
        let mut media = match self.media.take() {
            Some(media) => media,
            None => open(&self.readers, &self.path)?,
        };
        let pcm = read_range(&mut media, range.start.0, end, stop)?;
        // A file that failed is opened again by the next read.
        self.media = Some(media);
        Ok(pcm)
    }
}

fn open(readers: &ReaderFactory, path: &Path) -> Result<Media, PrepareError> {
    readers.open(path).map_err(|error| match error {
        EngineError::MissingFile { .. } | EngineError::Io { .. } => PrepareError::Open,
        // A file with nothing in it to play, such as a text file.
        EngineError::NotMedia => PrepareError::NoAudio,
        _ => PrepareError::Decode,
    })
}

/// The sample nearest `micros` at `rate`, which is the one the engine
/// starts a read on.
fn sample_in(micros: i64, rate: u32) -> u64 {
    let micros = u64::try_from(micros).unwrap_or(0);
    let sample = (u128::from(micros) * u128::from(rate) + 500_000) / 1_000_000;
    u64::try_from(sample).unwrap_or(u64::MAX)
}

/// The time sample `sample` starts at `rate`, rounded up so it names that
/// sample and not the one before it.
fn micros_of(sample: u64, rate: u32) -> Result<i64, PrepareError> {
    let micros = (u128::from(sample) * 1_000_000).div_ceil(u128::from(rate.max(1)));
    i64::try_from(micros).map_err(|_| PrepareError::TooLong)
}

/// The sound of `media` from `start` to `end`, in microseconds, as one
/// channel at the rate the file decodes to. Sound that ends before `end`
/// comes back short. `stop` is asked before each window.
fn read_range(
    media: &mut Media,
    start: i64,
    end: i64,
    stop: &dyn Fn() -> bool,
) -> Result<Pcm, PrepareError> {
    let has_sound = media
        .info()
        .streams
        .iter()
        .any(|stream| stream.sample_rate.is_some());
    // The rate the decoder runs at, known once it has answered: it can
    // differ from the rate the file states, as HE-AAC's does.
    let mut rate = 0_u32;
    let mut first = 0_u64;
    let mut total = u64::from(WINDOW);
    let mut read = 0_u64;
    let mut samples: Vec<f32> = Vec::new();
    while read < total {
        if stop() {
            return Err(PrepareError::Stopped);
        }
        let frames = u32::try_from(total - read).unwrap_or(WINDOW).min(WINDOW);
        // Each read starts on the sample the last one ended on, which the
        // engine continues without a seek.
        let at = if rate == 0 {
            start
        } else {
            micros_of(first + read, rate)?
        };
        let window = match media.audio_from(Micros(at), frames) {
            Ok(window) => window,
            // No sound stream, or one no decoder here opens.
            Err(EngineError::NotMedia) if has_sound => return Err(PrepareError::Decode),
            Err(EngineError::NotMedia) => return Err(PrepareError::NoAudio),
            // Nothing decodes from here on: the sound has ended.
            Err(EngineError::NotReady) => break,
            Err(_) => return Err(PrepareError::Decode),
        };
        if window.rate == 0 {
            return Err(PrepareError::SampleRate);
        }
        let channels = window.layout.len();
        let Some(heard) = window.as_f32().filter(|_| channels > 0) else {
            return Err(PrepareError::Decode);
        };
        if rate == 0 {
            rate = window.rate;
            first = sample_in(start, rate);
            total = sample_in(end, rate).saturating_sub(first);
            samples.reserve(usize::try_from(total).unwrap_or(0));
        } else if rate != window.rate {
            return Err(PrepareError::Decode);
        }
        let got = heard.len() / channels;
        samples.extend(
            heard
                .chunks_exact(channels)
                .map(|frame| frame.iter().sum::<f32>() / channels as f32),
        );
        // The first read is asked for before the rate, and so the length,
        // is known.
        samples.truncate(usize::try_from(total).unwrap_or(usize::MAX));
        read = read.saturating_add(got as u64);
        if got < frames as usize {
            break;
        }
    }
    if samples.is_empty() {
        // The range starts past the end of the sound.
        return Err(PrepareError::Range);
    }
    Ok(Pcm {
        sample_rate: rate,
        samples,
    })
}
