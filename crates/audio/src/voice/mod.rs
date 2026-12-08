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
//! [`clean`] is the voice tools' sound, any rate and any channels:
//!
//! - [`Clean::ReduceNoise`]: the network at full strength. Hum, hiss and
//!   the room's noise go; the voice stays.
//! - [`Clean::EnhanceVoice`]: noise turned down by at most `intensity`
//!   × 0.3 dB (30 dB at 100), then [`voice_polish`]: rumble below 80 Hz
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

use cutlass_codec::access::{ChannelLayout, Pcm};
use cutlass_ml::MlError;
use cutlass_ml::weights::Weights;

use frames::{BANDS, BINS, Bin, DF_BINS, FFT, Features, HOP, Stft, bin_bands};
use net::{Network, ORDER};

pub use frames::RATE;
pub use polish::voice_polish;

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
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        // The author pads the sound with one transform of silence, so the
        // last of it comes out, then drops the first half transform.
        let frames = (samples.len() + FFT) / HOP;
        let keep = limit_db
            .filter(|limit| limit.abs() > 0.0)
            .map_or(0.0, |limit| 10_f32.powf(-limit.abs() / 20.0));
        let mut stft = Stft::new();
        let mut features = Features::new();
        let mut state = self.network.state();
        // Every frame's spectrum and features, made as they are needed and
        // dropped once no frame looks back on them.
        let mut spectra: Vec<[Bin; BINS]> = Vec::new();
        let mut bands: Vec<f32> = Vec::new();
        let mut low: Vec<f32> = Vec::new();
        let mut first = 0_usize;
        let mut made = 0_usize;
        let mut out = Vec::with_capacity(frames * HOP);
        let mut input = [0.0_f32; HOP];
        let mut sound = [0.0_f32; HOP];
        let chunk = chunk.max(1);
        let mut start = 0;
        while start < frames {
            let end = (start + chunk).min(frames);
            // Frames up to `end + LOOKAHEAD` exist before this chunk runs.
            while made < (end + LOOKAHEAD).min(frames) {
                for (index, slot) in input.iter_mut().enumerate() {
                    *slot = samples.get(made * HOP + index).copied().unwrap_or(0.0);
                }
                let mut spectrum = [Bin::default(); BINS];
                stft.analyse(&input, &mut spectrum);
                let mut b = [0.0; BANDS];
                let mut l = [0.0; 2 * DF_BINS];
                features.push(&spectrum, &mut b, &mut l);
                spectra.push(spectrum);
                bands.extend_from_slice(&b);
                low.extend_from_slice(&l);
                made += 1;
            }
            // The network answers for frame t from the features of t + 2;
            // past the end they are zero.
            let rows = end - start;
            let mut b_in = vec![0.0; rows * BANDS];
            let mut l_in = vec![0.0; rows * 2 * DF_BINS];
            for row in 0..rows {
                let frame = start + row + LOOKAHEAD;
                if frame < frames {
                    let at = frame - first;
                    b_in[row * BANDS..(row + 1) * BANDS]
                        .copy_from_slice(&bands[at * BANDS..(at + 1) * BANDS]);
                    l_in[row * 2 * DF_BINS..(row + 1) * 2 * DF_BINS]
                        .copy_from_slice(&low[at * 2 * DF_BINS..(at + 1) * 2 * DF_BINS]);
                }
            }
            let answer = self.network.forward(&mut state, &b_in, &l_in, rows)?;
            for row in 0..rows {
                let t = start + row;
                let mut enhanced = self.enhance_frame(&spectra, first, t, frames, &answer, row);
                if keep > 0.0 {
                    let noisy = &spectra[t - first];
                    for (bin, noisy) in enhanced.iter_mut().zip(noisy) {
                        *bin = noisy * keep + *bin * (1.0 - keep);
                    }
                }
                stft.synthesise(&enhanced, &mut sound);
                out.extend_from_slice(&sound);
            }
            // Keep the frames the next chunk's filter looks back on.
            let drop = end
                .saturating_sub(ORDER - 1 - LOOKAHEAD)
                .saturating_sub(first);
            spectra.drain(..drop);
            bands.drain(..drop * BANDS);
            low.drain(..drop * 2 * DF_BINS);
            first += drop;
            start = end;
            if !done(start as f32 / frames as f32) {
                return Err(VoiceError::Stopped);
            }
        }
        let delay = FFT - HOP;
        Ok(out
            .get(delay..delay + samples.len())
            .map(<[f32]>::to_vec)
            .unwrap_or_default())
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

/// `samples`, `channels` interleaved at `rate`, cleaned as `how` says, at
/// the same rate and channels and as long as they were. Each channel is
/// cleaned on its own at 48 kHz.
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
    if rate == 0 {
        return Err(VoiceError::Sound(crate::Error::Rate));
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(VoiceError::Sound(crate::Error::NonFinite));
    }
    let frames = samples.len() / channels;
    let mut cleaned = vec![0.0; samples.len()];
    let share = 1.0 / channels as f32;
    for channel in 0..channels {
        let mono: Vec<f32> = samples
            .iter()
            .skip(channel)
            .step_by(channels)
            .copied()
            .collect();
        let heard = mono_at(&mono, rate, RATE)?;
        let mut voice = denoiser.denoise(&heard, how.limit_db(), &mut |part| {
            done((channel as f32 + part) * share)
        })?;
        if how == Clean::Rest {
            for (voice, heard) in voice.iter_mut().zip(&heard) {
                *voice = heard - *voice;
            }
        }
        let strength = how.polish();
        if strength > 0.0 {
            voice_polish(&mut voice, RATE, strength);
        }
        let mut back = mono_at(&voice, RATE, rate)?;
        // A rate there and back can land a sample off; the copy keeps the
        // source's length so it lines up sample for sample.
        back.resize(frames, 0.0);
        for (index, sample) in back.iter().enumerate() {
            cleaned[index * channels + channel] = *sample;
        }
    }
    Ok(cleaned)
}

/// One channel from `from` to `to`.
fn mono_at(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>, VoiceError> {
    if from == to {
        return Ok(samples.to_vec());
    }
    let pcm = Pcm::from_f32(from, ChannelLayout::mono(), samples.to_vec())
        .map_err(|_| VoiceError::Sound(crate::Error::TooLong))?;
    let out = crate::resample(&pcm, to)?;
    out.as_f32()
        .map(<[f32]>::to_vec)
        .ok_or(VoiceError::Sound(crate::Error::Layout))
}
