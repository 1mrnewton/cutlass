//! Speech enhancement: DeepFilterNet3 (Hendrik Schröter, MIT or
//! Apache-2.0) on Cutlass's own engine, and what the voice tools build on
//! it.
//!
//! [`Denoiser::denoise`] is the author's `df.enhance.enhance` for one
//! channel at 48 kHz: the sound's spectrum is masked band by band above
//! 1.4 kHz and filtered over five frames below it, as the network says,
//! and comes back the same length and lined up with what went in. An
//! attenuation limit mixes some of the sound as it was back in, so noise
//! is turned down by at most that much.
//!
//! [`clean`] is the voice tools' sound, any rate and any channels, and
//! [`clean_through`] the same for a sound too long to hold, a piece at a
//! time:
//!
//! - [`Clean::ReduceNoise`]: the network at full strength. Hum, hiss and
//!   the room's noise go; the voice stays.
//! - [`Clean::EnhanceVoice`]: noise turned down by at most `intensity`
//!   × 0.3 dB (30 dB at 100), then a polish: rumble below 80 Hz
//!   cut, the boxy low mids around 300 Hz lowered, presence around
//!   3.5 kHz lifted, and the level evened by a gentle compressor, each by
//!   `intensity`, the loudness kept as it was.
//! - [`Clean::Voice`]: only the voice, for Isolate voice.
//! - [`Clean::Rest`]: the sound less the voice, for Keep remaining audio.

mod frames;
mod net;
mod polish;

#[cfg(test)]
mod tests;

use std::fmt;

use cutlass_ml::MlError;
use cutlass_ml::weights::Weights;

use frames::{BANDS, BINS, Bin, DF_BINS, FFT, Features, HOP, Stft, bin_bands};
use net::{Network, ORDER};
use polish::{Loudness, Polish};

use crate::resample::Resampler;

pub use frames::RATE;

/// The file the app keeps the model in: the author's checkpoint's tensors,
/// as safetensors.
pub const VOICE_WEIGHTS: &str = "deepfilternet3.safetensors";

/// The author's release archive, as it downloads.
pub const VOICE_ARCHIVE: &str = "DeepFilterNet3.zip";

/// The checkpoint inside [`VOICE_ARCHIVE`].
pub const VOICE_ARCHIVED: &str = "DeepFilterNet3/checkpoints/model_120.ckpt.best";

/// The most [`VOICE_ARCHIVED`] may unpack to; it is 8.7 MB.
pub const VOICE_ARCHIVED_LIMIT: usize = 64 << 20;

/// Frames the network runs on at once: ten seconds, so a long sound's
/// maps stay small.
const CHUNK: usize = 1_000;
/// Frames the features run ahead of the frame they answer for.
const LOOKAHEAD: usize = 2;

/// Why a sound was not cleaned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceError {
    /// The model's weights are not DeepFilterNet3's.
    Weights,
    /// The sound is not a buffer this crate takes.
    Sound(crate::Error),
    /// It was asked to stop.
    Stopped,
}

impl fmt::Display for VoiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Weights => f.write_str("the voice model's weights do not read"),
            Self::Sound(error) => write!(f, "the sound could not be cleaned: {error}"),
            Self::Stopped => f.write_str("stopped"),
        }
    }
}

impl std::error::Error for VoiceError {}

impl From<MlError> for VoiceError {
    fn from(_: MlError) -> Self {
        Self::Weights
    }
}

impl From<crate::Error> for VoiceError {
    fn from(error: crate::Error) -> Self {
        Self::Sound(error)
    }
}

/// What a voice tool makes of a sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Clean {
    /// Reduce noise: the network at full strength.
    ReduceNoise,
    /// Enhance voice at an intensity from 0 to 100.
    EnhanceVoice { intensity: f32 },
    /// Reduce noise and Enhance voice together: all the noise out, then
    /// the voice polished at `intensity`.
    Both { intensity: f32 },
    /// Only the voice.
    Voice,
    /// Everything but the voice.
    Rest,
}

impl Clean {
    /// The most the noise is turned down, in decibels; `None` for no limit.
    #[must_use]
    pub fn limit_db(self) -> Option<f32> {
        match self {
            Self::EnhanceVoice { intensity } => Some(intensity.clamp(0.0, 100.0) * 0.3),
            Self::ReduceNoise | Self::Both { .. } | Self::Voice | Self::Rest => None,
        }
    }

    /// How strongly the voice is polished, 0 to 1, after the noise.
    #[must_use]
    pub fn polish(self) -> f32 {
        match self {
            Self::EnhanceVoice { intensity } | Self::Both { intensity } => {
                intensity.clamp(0.0, 100.0) / 100.0
            }
            Self::ReduceNoise | Self::Voice | Self::Rest => 0.0,
        }
    }
}

/// DeepFilterNet3, ready to run.
pub struct Denoiser {
    network: Network,
    bands: [usize; BINS],
}

impl Denoiser {
    /// The model from its tensors, as the author's checkpoint names them.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Weights`] when one is missing or another shape.
    pub fn new(weights: &Weights) -> Result<Self, VoiceError> {
        Ok(Self {
            network: Network::load(weights)?,
            bands: bin_bands(),
        })
    }

    /// The model in the folder `dir`, from [`VOICE_WEIGHTS`].
    ///
    /// # Errors
    ///
    /// [`VoiceError::Weights`] when the file is not there or not the
    /// model.
    pub fn load(dir: &std::path::Path) -> Result<Self, VoiceError> {
        Self::new(&Weights::read(&dir.join(VOICE_WEIGHTS))?)
    }

    /// The author's checkpoint, `checkpoint` (a PyTorch file), as the
    /// [`VOICE_WEIGHTS`] file's bytes, once it is known to build the model.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Weights`] when it does not read or is not the model.
    pub fn prepare(checkpoint: &[u8]) -> Result<Vec<u8>, VoiceError> {
        let weights = Weights::pytorch(checkpoint)?;
        Self::new(&weights)?;
        Ok(weights.to_safetensors())
    }

    /// One channel at 48 kHz with the noise taken out, as long as it was:
    /// `df.enhance.enhance` with its padding. `limit_db` keeps the noise
    /// down by at most that much; `None` takes all of it. `done` hears the
    /// share finished and answers whether to go on.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Stopped`] when `done` said no, or
    /// [`VoiceError::Weights`] when the network refused a shape.
    pub fn denoise(
        &self,
        samples: &[f32],
        limit_db: Option<f32>,
        done: &mut dyn FnMut(f32) -> bool,
    ) -> Result<Vec<f32>, VoiceError> {
        self.denoise_in(samples, limit_db, CHUNK, done)
    }

    fn denoise_in(
        &self,
        samples: &[f32],
        limit_db: Option<f32>,
        chunk: usize,
        done: &mut dyn FnMut(f32) -> bool,
    ) -> Result<Vec<f32>, VoiceError> {
        let mut out = Vec::with_capacity(samples.len());
        let mut pass = Denoising::new(self, samples.len(), limit_db, chunk);
        pass.push(self, samples, &mut out, done)?;
        Ok(out)
    }

    /// Frame `t`: every bin masked by its band's gain, then the low bins
    /// replaced by the deep filter over the frames around `t` as they
    /// were.
    fn enhance_frame(
        &self,
        spectra: &[[Bin; BINS]],
        first: usize,
        t: usize,
        frames: usize,
        answer: &net::Output,
        row: usize,
    ) -> [Bin; BINS] {
        let noisy = &spectra[t - first];
        let gains = &answer.gains[row * BANDS..(row + 1) * BANDS];
        let mut out = [Bin::default(); BINS];
        for (bin, slot) in out.iter_mut().enumerate() {
            *slot = noisy[bin] * gains[self.bands[bin]];
        }
        let taps = &answer.taps[row * DF_BINS * ORDER * 2..(row + 1) * DF_BINS * ORDER * 2];
        for (bin, slot) in out.iter_mut().enumerate().take(DF_BINS) {
            let mut sum = Bin::default();
            for tap in 0..ORDER {
                // Tap 0 is two frames back, tap 4 two ahead.
                let Some(frame) = (t + tap)
                    .checked_sub(ORDER - 1 - LOOKAHEAD)
                    .filter(|frame| *frame < frames)
                else {
                    continue;
                };
                let at = (bin * ORDER + tap) * 2;
                let coef = Bin::new(taps[at], taps[at + 1]);
                sum += spectra[frame - first][bin] * coef;
            }
            *slot = sum;
        }
        out
    }
}

/// One channel at 48 kHz on its way through the network, a piece at a time.
/// It holds the sound of one chunk and the frames the next looks back on.
struct Denoising {
    /// The channel's samples in all.
    samples: usize,
    /// Its frames, with the author's padding: one transform of silence, so
    /// the last of the sound comes out. The first half transform is dropped.
    frames: usize,
    chunk: usize,
    /// How much of the sound as it was stays, for a limit.
    keep: f32,
    stft: Stft,
    features: Features,
    state: net::State,
    /// Samples taken, and the last of them, not yet in a frame.
    taken: usize,
    waiting: Vec<f32>,
    /// Every frame's spectrum and features from frame `first` on, made as
    /// they are needed and dropped once no frame looks back on them.
    spectra: Vec<[Bin; BINS]>,
    bands: Vec<f32>,
    low: Vec<f32>,
    first: usize,
    made: usize,
    /// The frames the network has answered for.
    start: usize,
}

impl Denoising {
    fn new(denoiser: &Denoiser, samples: usize, limit_db: Option<f32>, chunk: usize) -> Self {
        Self {
            samples,
            frames: if samples == 0 {
                0
            } else {
                (samples + FFT) / HOP
            },
            chunk: chunk.max(1),
            keep: limit_db
                .filter(|limit| limit.abs() > 0.0)
                .map_or(0.0, |limit| 10_f32.powf(-limit.abs() / 20.0)),
            stft: Stft::new(),
            features: Features::new(),
            state: denoiser.network.state(),
            taken: 0,
            waiting: Vec::new(),
            spectra: Vec::new(),
            bands: Vec::new(),
            low: Vec::new(),
            first: 0,
            made: 0,
            start: 0,
        }
    }

    /// The share of the channel that is through.
    fn share(&self) -> f32 {
        self.start as f32 / self.frames.max(1) as f32
    }

    /// Take the channel's next `samples` and add to `out` the sound of
    /// every chunk they finish. `done` hears [`Self::share`] after each.
    fn push(
        &mut self,
        denoiser: &Denoiser,
        samples: &[f32],
        out: &mut Vec<f32>,
        done: &mut dyn FnMut(f32) -> bool,
    ) -> Result<(), VoiceError> {
        self.taken += samples.len();
        self.waiting.extend_from_slice(samples);
        while self.start < self.frames {
            let end = (self.start + self.chunk).min(self.frames);
            // Frames up to `end + LOOKAHEAD` exist before this chunk runs.
            if !self.analyse((end + LOOKAHEAD).min(self.frames)) {
                break;
            }
            self.answer(denoiser, end, out)?;
            if !done(self.share()) {
                return Err(VoiceError::Stopped);
            }
        }
        Ok(())
    }

    /// Make the spectra and features of every frame before `until`, or as
    /// many as the samples taken reach. Whether all are made.
    fn analyse(&mut self, until: usize) -> bool {
        let mut used = 0;
        let mut input = [0.0_f32; HOP];
        while self.made < until {
            if self.taken < self.samples && self.waiting.len() < used + HOP {
                break;
            }
            for (index, slot) in input.iter_mut().enumerate() {
                *slot = self.waiting.get(used + index).copied().unwrap_or(0.0);
            }
            used = (used + HOP).min(self.waiting.len());
            let mut spectrum = [Bin::default(); BINS];
            self.stft.analyse(&input, &mut spectrum);
            let mut b = [0.0; BANDS];
            let mut l = [0.0; 2 * DF_BINS];
            self.features.push(&spectrum, &mut b, &mut l);
            self.spectra.push(spectrum);
            self.bands.extend_from_slice(&b);
            self.low.extend_from_slice(&l);
            self.made += 1;
        }
        self.waiting.drain(..used);
        self.made >= until
    }

    /// Run the network over the frames from `start` to `end` and add their
    /// sound to `out`.
    fn answer(
        &mut self,
        denoiser: &Denoiser,
        end: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), VoiceError> {
        // The network answers for frame t from the features of t + 2;
        // past the end they are zero.
        let rows = end - self.start;
        let mut b_in = vec![0.0; rows * BANDS];
        let mut l_in = vec![0.0; rows * 2 * DF_BINS];
        for row in 0..rows {
            let frame = self.start + row + LOOKAHEAD;
            if frame < self.frames {
                let at = frame - self.first;
                b_in[row * BANDS..(row + 1) * BANDS]
                    .copy_from_slice(&self.bands[at * BANDS..(at + 1) * BANDS]);
                l_in[row * 2 * DF_BINS..(row + 1) * 2 * DF_BINS]
                    .copy_from_slice(&self.low[at * 2 * DF_BINS..(at + 1) * 2 * DF_BINS]);
            }
        }
        let answer = denoiser
            .network
            .forward(&mut self.state, &b_in, &l_in, rows)?;
        let delay = FFT - HOP;
        let mut sound = [0.0_f32; HOP];
        for row in 0..rows {
            let t = self.start + row;
            let mut enhanced =
                denoiser.enhance_frame(&self.spectra, self.first, t, self.frames, &answer, row);
            if self.keep > 0.0 {
                let noisy = &self.spectra[t - self.first];
                for (bin, noisy) in enhanced.iter_mut().zip(noisy) {
                    *bin = noisy * self.keep + *bin * (1.0 - self.keep);
                }
            }
            self.stft.synthesise(&enhanced, &mut sound);
            // Only the channel's own samples, `delay` late, are its sound.
            let from = delay.saturating_sub(t * HOP).min(HOP);
            let to = (delay + self.samples).saturating_sub(t * HOP).min(HOP);
            out.extend_from_slice(sound.get(from..to).unwrap_or_default());
        }
        // Keep the frames the next chunk's filter looks back on.
        let drop = end
            .saturating_sub(ORDER - 1 - LOOKAHEAD)
            .saturating_sub(self.first);
        self.spectra.drain(..drop);
        self.bands.drain(..drop * BANDS);
        self.low.drain(..drop * 2 * DF_BINS);
        self.first += drop;
        self.start = end;
        Ok(())
    }
}

/// The size of a sound: its rate, its channels, and its frames in all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rate: u32,
    pub channels: usize,
    pub frames: usize,
}

/// Where [`clean_through`] reads a sound and writes what it makes of it, a
/// piece at a time. Every piece is whole interleaved frames.
pub trait Through {
    type Error: From<VoiceError>;

    /// Add the sound's next piece to `into`, of any length. Adding nothing
    /// says the sound ended early; the rest of it is silence.
    ///
    /// # Errors
    ///
    /// Why it could not be read.
    fn read(&mut self, into: &mut Vec<f32>) -> Result<(), Self::Error>;

    /// Take the cleaned sound's next piece, at the sound's own rate.
    ///
    /// # Errors
    ///
    /// Why it could not be written.
    fn write(&mut self, cleaned: &[f32]) -> Result<(), Self::Error>;

    /// Put `voice` after what was put aside before, to be read again: a
    /// polish needs the whole voice's loudness before it starts. Only
    /// [`Clean::EnhanceVoice`] and [`Clean::Both`] ask for this.
    ///
    /// # Errors
    ///
    /// Why it could not be kept.
    fn put_aside(&mut self, voice: &[f32]) -> Result<(), Self::Error>;

    /// Go back to the start of what was put aside.
    ///
    /// # Errors
    ///
    /// Why it could not.
    fn back_to_start(&mut self) -> Result<(), Self::Error>;

    /// Add the next piece of what was put aside to `into`.
    ///
    /// # Errors
    ///
    /// Why it could not be read.
    fn take_back(&mut self, into: &mut Vec<f32>) -> Result<(), Self::Error>;

    /// Hears the share finished and answers whether to go on.
    fn done(&mut self, share: f32) -> bool;
}

/// The share of an enhanced sound's work that is the network; the rest goes
/// through the voice twice more, to measure the polish and to make it.
const NETWORK_SHARE: f32 = 0.9;

/// One channel of [`clean_through`].
struct Lane {
    up: Resampler,
    denoising: Denoising,
    /// The channel at 48 kHz whose voice is not out yet, for
    /// [`Clean::Rest`].
    heard: Vec<f32>,
    /// What the last piece made, at 48 kHz.
    voice: Vec<f32>,
    before: Loudness,
    down: Resampler,
    /// What the last piece made, at the sound's rate.
    back: Vec<f32>,
}

/// A sound of `shape` cleaned as `how` says, read from `through` and written
/// back to it at the same rate, channels and length. Each channel is cleaned
/// on its own at 48 kHz. No more than about ten seconds of the sound is held
/// at once, however long it is.
///
/// # Errors
///
/// [`VoiceError::Stopped`] when `through` said no, [`VoiceError::Sound`]
/// for no channels, no rate or a sample that is not finite, or what
/// `through` answered.
pub fn clean_through<T: Through>(
    denoiser: &Denoiser,
    shape: Shape,
    how: Clean,
    through: &mut T,
) -> Result<(), T::Error> {
    let Shape {
        rate,
        channels,
        frames,
    } = shape;
    let refused = |error| T::Error::from(VoiceError::Sound(error));
    if channels == 0 {
        return Err(refused(crate::Error::Layout));
    }
    let strength = how.polish();
    let mut lanes = Vec::with_capacity(channels);
    for _ in 0..channels {
        let up = Resampler::new(rate, RATE, frames).map_err(refused)?;
        let heard = up.len();
        lanes.push(Lane {
            denoising: Denoising::new(denoiser, heard, how.limit_db(), CHUNK),
            down: Resampler::new(RATE, rate, heard).map_err(refused)?,
            up,
            heard: Vec::new(),
            voice: Vec::new(),
            before: Loudness::default(),
            back: Vec::new(),
        });
    }
    let network = if strength > 0.0 { NETWORK_SHARE } else { 1.0 };
    let mut written = 0;
    let mut taken = 0;
    let mut piece = Vec::new();
    let mut out = Vec::new();
    while taken < frames {
        piece.clear();
        through.read(&mut piece)?;
        if !piece.len().is_multiple_of(channels) {
            return Err(refused(crate::Error::Layout));
        }
        if piece.is_empty() {
            piece.resize((frames - taken).min(CHUNK * HOP) * channels, 0.0);
        }
        piece.truncate((frames - taken) * channels);
        if piece.iter().any(|sample| !sample.is_finite()) {
            return Err(refused(crate::Error::NonFinite));
        }
        taken += piece.len() / channels;
        hear(denoiser, &mut lanes, &piece, how, &mut |share| {
            through.done(network * share)
        })?;
        if strength > 0.0 {
            out.clear();
            for lane in &mut lanes {
                lane.voice.iter().for_each(|x| lane.before.add(*x));
            }
            interleave(&lanes, |lane| &lane.voice, &mut out);
            through.put_aside(&out)?;
        } else {
            written += give_back(&mut lanes, frames - written, &mut out, through)?;
        }
    }
    if strength > 0.0 {
        written = polish_through(&mut lanes, shape, strength, through)?;
    }
    // A rate there and back can land a sample off; the copy keeps the
    // source's length so it lines up sample for sample.
    if written < frames {
        through.write(&vec![0.0; (frames - written) * channels])?;
    }
    Ok(())
}

/// Put `piece` through each lane's network, leaving the voice, or the rest,
/// that comes out in [`Lane::voice`]. `done` hears the share of all lanes.
fn hear(
    denoiser: &Denoiser,
    lanes: &mut [Lane],
    piece: &[f32],
    how: Clean,
    done: &mut dyn FnMut(f32) -> bool,
) -> Result<(), VoiceError> {
    let channels = lanes.len();
    let mut shares: f32 = lanes.iter().map(|lane| lane.denoising.share()).sum();
    let mut mono = Vec::with_capacity(piece.len() / channels);
    let mut heard = Vec::new();
    for (channel, lane) in lanes.iter_mut().enumerate() {
        mono.clear();
        mono.extend(piece.iter().skip(channel).step_by(channels));
        heard.clear();
        lane.up.push(&mono, &mut heard)?;
        lane.voice.clear();
        shares -= lane.denoising.share();
        lane.denoising
            .push(denoiser, &heard, &mut lane.voice, &mut |share| {
                done((shares + share) / channels as f32)
            })?;
        shares += lane.denoising.share();
        if how == Clean::Rest {
            lane.heard.extend_from_slice(&heard);
            for (voice, heard) in lane.voice.iter_mut().zip(&lane.heard) {
                *voice = heard - *voice;
            }
            lane.heard.drain(..lane.voice.len());
        }
    }
    Ok(())
}

/// Bring each [`Lane::voice`] back to the sound's rate and write it, `most`
/// frames at the most. How many were written.
fn give_back<T: Through>(
    lanes: &mut [Lane],
    most: usize,
    out: &mut Vec<f32>,
    through: &mut T,
) -> Result<usize, T::Error> {
    for lane in lanes.iter_mut() {
        lane.back.clear();
        lane.down
            .push(&lane.voice, &mut lane.back)
            .map_err(VoiceError::Sound)?;
        lane.back.truncate(most);
    }
    out.clear();
    interleave(lanes, |lane| &lane.back, out);
    if !out.is_empty() {
        through.write(out)?;
    }
    Ok(out.len() / lanes.len().max(1))
}

/// Polish the voice put aside and write it: once through to hear how loud
/// the polish leaves it, and once to write it as loud as it was. How many
/// frames were written.
fn polish_through<T: Through>(
    lanes: &mut [Lane],
    shape: Shape,
    strength: f32,
    through: &mut T,
) -> Result<usize, T::Error> {
    let channels = shape.channels;
    let voices = lanes.first().map_or(0, |lane| lane.up.len());
    let mut after = vec![Loudness::default(); channels];
    let mut written = 0;
    let mut piece = Vec::new();
    let mut out = Vec::new();
    for writes in [false, true] {
        through.back_to_start()?;
        let mut polishes: Vec<_> = lanes
            .iter()
            .map(|lane| Polish::new(RATE, strength, &lane.before))
            .collect();
        let mut read = 0;
        while read < voices {
            piece.clear();
            through.take_back(&mut piece)?;
            if piece.is_empty() || !piece.len().is_multiple_of(channels) {
                return Err(VoiceError::Sound(crate::Error::Layout).into());
            }
            read += piece.len() / channels;
            for (channel, lane) in lanes.iter_mut().enumerate() {
                lane.voice.clear();
                lane.voice
                    .extend(piece.iter().skip(channel).step_by(channels));
                let Some(polish) = &mut polishes[channel] else {
                    continue;
                };
                polish.run(&mut lane.voice);
                if writes {
                    let [level, peak] = after[channel].back_to(&lane.before);
                    for sample in &mut lane.voice {
                        *sample = *sample * level * peak;
                    }
                } else {
                    lane.voice.iter().for_each(|x| after[channel].add(*x));
                }
            }
            if writes {
                written += give_back(lanes, shape.frames - written, &mut out, through)?;
            }
            let passes = f32::from(u8::from(writes)) + read as f32 / voices as f32;
            if !through.done(NETWORK_SHARE + (1.0 - NETWORK_SHARE) * passes / 2.0) {
                return Err(VoiceError::Stopped.into());
            }
        }
    }
    Ok(written)
}

/// Each lane's `samples`, all as long, one after the other frame by frame.
fn interleave(lanes: &[Lane], samples: impl Fn(&Lane) -> &Vec<f32>, out: &mut Vec<f32>) {
    let frames = lanes.first().map_or(0, |lane| samples(lane).len());
    out.reserve(frames * lanes.len());
    for frame in 0..frames {
        out.extend(
            lanes
                .iter()
                .map(|lane| samples(lane).get(frame).copied().unwrap_or(0.0)),
        );
    }
}

/// `samples`, `channels` interleaved at `rate`, cleaned as `how` says, at
/// the same rate and channels and as long as they were: [`clean_through`]
/// for a sound short enough to hold.
///
/// # Errors
///
/// [`VoiceError::Stopped`] when `done` said no, [`VoiceError::Sound`]
/// for no channels, no rate, a length that is not whole frames or a
/// sample that is not finite.
pub fn clean(
    denoiser: &Denoiser,
    samples: &[f32],
    channels: usize,
    rate: u32,
    how: Clean,
    done: &mut dyn FnMut(f32) -> bool,
) -> Result<Vec<f32>, VoiceError> {
    if channels == 0 || !samples.len().is_multiple_of(channels) {
        return Err(VoiceError::Sound(crate::Error::Layout));
    }
    let shape = Shape {
        rate,
        channels,
        frames: samples.len() / channels,
    };
    let mut held = Held {
        samples,
        cleaned: Vec::with_capacity(samples.len()),
        aside: Vec::new(),
        done,
    };
    clean_through(denoiser, shape, how, &mut held)?;
    Ok(held.cleaned)
}

/// A sound held whole, for [`clean`].
struct Held<'a> {
    samples: &'a [f32],
    cleaned: Vec<f32>,
    aside: Vec<f32>,
    done: &'a mut dyn FnMut(f32) -> bool,
}

impl Through for Held<'_> {
    type Error = VoiceError;

    fn read(&mut self, into: &mut Vec<f32>) -> Result<(), VoiceError> {
        into.extend_from_slice(std::mem::take(&mut self.samples));
        Ok(())
    }

    fn write(&mut self, cleaned: &[f32]) -> Result<(), VoiceError> {
        self.cleaned.extend_from_slice(cleaned);
        Ok(())
    }

    fn put_aside(&mut self, voice: &[f32]) -> Result<(), VoiceError> {
        self.aside.extend_from_slice(voice);
        Ok(())
    }

    fn back_to_start(&mut self) -> Result<(), VoiceError> {
        Ok(())
    }

    fn take_back(&mut self, into: &mut Vec<f32>) -> Result<(), VoiceError> {
        into.extend_from_slice(&self.aside);
        Ok(())
    }

    fn done(&mut self, share: f32) -> bool {
        (self.done)(share)
    }
}
