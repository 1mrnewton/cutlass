//! Kokoro's decoder: the frames, pitch and loudness into a waveform at 24
//! kHz, through StyleTTS 2's decoder blocks and an iSTFTNet generator (a
//! harmonic source made from the pitch, two upsampling stages with
//! Snake-activated residual blocks, and an inverse short-time Fourier
//! transform of 20 points every 5 samples).

use std::f32::consts::PI;

use cutlass_ml::MlError;
use cutlass_ml::weights::Weights;
use rayon::prelude::*;

use super::ops::{AdaIn, Conv1d, ConvTranspose1d, Seq, leaky};
use super::predictor::AdainBlock;
use crate::VoiceError;

/// Samples a second.
pub const RATE: u32 = 24_000;
const FFT: usize = 20;
const BINS: usize = FFT / 2 + 1;
const HOP: usize = 5;
/// Generator samples per decoder frame: upsampled 10 and 6 times, then
/// one hop per step.
const PER_FRAME: usize = 10 * 6 * HOP;
const HARMONICS: usize = 9;
const SINE_AMP: f32 = 0.1;
const NOISE_STD: f32 = 0.003;
const VOICED: f32 = 10.0;

/// What noise the harmonic source adds. Kokoro adds Gaussian noise (and
/// a random starting phase that its own downsampling then drops); the
/// reference that tests are held to has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise {
    /// None: the same input gives the reference's output.
    Off,
    /// Gaussian, from this seed: the same input gives the same output.
    Seeded(u64),
}

/// StyleTTS 2's `AdaINResBlock1`: three pairs of dilated convolutions,
/// each after a styled instance norm and a Snake activation.
struct SnakeBlock {
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
    adain1: Vec<AdaIn>,
    adain2: Vec<AdaIn>,
    alpha1: Vec<Vec<f32>>,
    alpha2: Vec<Vec<f32>>,
}

impl SnakeBlock {
    fn load(
        weights: &Weights,
        name: &str,
        channels: usize,
        taps: usize,
        style: usize,
    ) -> Result<Self, MlError> {
        let mut block = Self {
            convs1: Vec::new(),
            convs2: Vec::new(),
            adain1: Vec::new(),
            adain2: Vec::new(),
            alpha1: Vec::new(),
            alpha2: Vec::new(),
        };
        for (i, dilation) in [1, 3, 5].into_iter().enumerate() {
            let pad = (taps * dilation - dilation) / 2;
            block.convs1.push(Conv1d::load(
                weights,
                &format!("{name}.convs1.{i}"),
                channels,
                channels,
                taps,
                1,
                pad,
                dilation,
                true,
            )?);
            block.convs2.push(Conv1d::load(
                weights,
                &format!("{name}.convs2.{i}"),
                channels,
                channels,
                taps,
                1,
                (taps - 1) / 2,
                1,
                true,
            )?);
            block.adain1.push(AdaIn::load(
                weights,
                &format!("{name}.adain1.{i}"),
                style,
                channels,
            )?);
            block.adain2.push(AdaIn::load(
                weights,
                &format!("{name}.adain2.{i}"),
                style,
                channels,
            )?);
            block.alpha1.push(
                weights
                    .get(&format!("{name}.alpha1.{i}"), &[1, channels, 1])?
                    .to_vec(),
            );
            block.alpha2.push(
                weights
                    .get(&format!("{name}.alpha2.{i}"), &[1, channels, 1])?
                    .to_vec(),
            );
        }
        Ok(block)
    }

    fn forward(&self, x: &Seq, s: &[f32]) -> Result<Seq, MlError> {
        let mut x = x.clone();
        for i in 0..3 {
            let mut t = self.adain1[i].forward(&x, s)?;
            snake(&mut t, &self.alpha1[i]);
            let mut t = self.convs1[i].forward(&t)?;
            t = self.adain2[i].forward(&t, s)?;
            snake(&mut t, &self.alpha2[i]);
            let t = self.convs2[i].forward(&t)?;
            x.add(&t)?;
        }
        Ok(x)
    }
}

/// `x + sin(a x)² / a` with `a` per channel.
fn snake(x: &mut Seq, alpha: &[f32]) {
    let c = x.c;
    x.data.par_chunks_mut(c).for_each(|row| {
        for (v, a) in row.iter_mut().zip(alpha) {
            let s = (a * *v).sin();
            *v += s * s / a;
        }
    });
}

/// The decoder and its generator.
pub struct Decoder {
    f0_conv: Conv1d,
    n_conv: Conv1d,
    encode: AdainBlock,
    decode: Vec<AdainBlock>,
    asr_res: Conv1d,
    /// The harmonics' merge: a weight each, then a bias.
    source: [f32; HARMONICS + 1],
    noise_convs: Vec<Conv1d>,
    noise_res: Vec<SnakeBlock>,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<SnakeBlock>,
    post: Conv1d,
    window: [f32; FFT],
}

impl Decoder {
    /// From Kokoro's `decoder` weights: frames of `hidden` (512), a style
    /// of `style` (128).
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn load(weights: &Weights, hidden: usize, style: usize) -> Result<Self, MlError> {
        let wide = 1024 + 2 + 64;
        let decode = (0..4)
            .map(|i| {
                let out = if i == 3 { 512 } else { 1024 };
                AdainBlock::load(weights, &format!("decode.{i}"), wide, out, style, i == 3)
            })
            .collect::<Result<_, _>>()?;
        let g = |name: &str| format!("generator.{name}");
        let mut resblocks = Vec::new();
        for (stage, channels) in [256, 128].into_iter().enumerate() {
            for (j, taps) in [3, 7, 11].into_iter().enumerate() {
                resblocks.push(SnakeBlock::load(
                    weights,
                    &g(&format!("resblocks.{}", stage * 3 + j)),
                    channels,
                    taps,
                    style,
                )?);
            }
        }
        let mut source = [0.0; HARMONICS + 1];
        source[..HARMONICS]
            .copy_from_slice(weights.get(&g("m_source.l_linear.weight"), &[1, HARMONICS])?);
        source[HARMONICS] = weights.get(&g("m_source.l_linear.bias"), &[1])?[0];
        let mut window = [0.0; FFT];
        for (n, w) in window.iter_mut().enumerate() {
            // A periodic Hann window, as torch.hann_window makes it.
            *w = 0.5 - 0.5 * (2.0 * PI * n as f32 / FFT as f32).cos();
        }
        Ok(Self {
            f0_conv: Conv1d::load(weights, "F0_conv", 1, 1, 3, 2, 1, 1, true)?,
            n_conv: Conv1d::load(weights, "N_conv", 1, 1, 3, 2, 1, 1, true)?,
            encode: AdainBlock::load(weights, "encode", hidden + 2, 1024, style, false)?,
            decode,
            asr_res: Conv1d::load(weights, "asr_res.0", hidden, 64, 1, 1, 0, 1, true)?,
            source,
            noise_convs: vec![
                Conv1d::load(
                    weights,
                    &g("noise_convs.0"),
                    FFT + 2,
                    256,
                    12,
                    6,
                    3,
                    1,
                    true,
                )?,
                Conv1d::load(weights, &g("noise_convs.1"), FFT + 2, 128, 1, 1, 0, 1, true)?,
            ],
            noise_res: vec![
                SnakeBlock::load(weights, &g("noise_res.0"), 256, 7, style)?,
                SnakeBlock::load(weights, &g("noise_res.1"), 128, 11, style)?,
            ],
            ups: vec![
                ConvTranspose1d::load(weights, &g("ups.0"), 512, 256, 20, 10, 5)?,
                ConvTranspose1d::load(weights, &g("ups.1"), 256, 128, 12, 6, 3)?,
            ],
            resblocks,
            post: Conv1d::load(weights, &g("conv_post"), 128, FFT + 2, 7, 1, 3, 1, true)?,
            window,
        })
    }

    /// The waveform from the frames `asr` (one row of 512 a frame), the
    /// pitch `f0` and loudness `n` (two values a frame), and the style
    /// `s`: [`PER_FRAME`] samples for each pitch value, at [`RATE`].
    ///
    /// # Errors
    ///
    /// [`VoiceError::Cancelled`] when `cancelled` says so between stages;
    /// [`VoiceError::Model`] when the sizes do not agree.
    pub fn forward(
        &self,
        asr: &Seq,
        f0: &[f32],
        n: &[f32],
        s: &[f32],
        noise: Noise,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, VoiceError> {
        if f0.len() != 2 * asr.t || n.len() != f0.len() || asr.t == 0 {
            return Err(MlError::Shape.into());
        }
        let f0_down = self.f0_conv.forward(&Seq::new(f0.len(), 1, f0.to_vec())?)?;
        let n_down = self.n_conv.forward(&Seq::new(n.len(), 1, n.to_vec())?)?;
        let mut x = self
            .encode
            .forward(&Seq::concat(&[asr, &f0_down, &n_down])?, s)?;
        let asr_res = self.asr_res.forward(asr)?;
        let mut joined = true;
        for block in &self.decode {
            if joined {
                x = Seq::concat(&[&x, &asr_res, &f0_down, &n_down])?;
            }
            x = block.forward(&x, s)?;
            if block.upsamples() {
                joined = false;
            }
        }
        if cancelled() {
            return Err(VoiceError::Cancelled);
        }
        self.generate(x, s, f0, noise, cancelled)
    }

    fn generate(
        &self,
        mut x: Seq,
        s: &[f32],
        f0: &[f32],
        noise: Noise,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, VoiceError> {
        let harmonic = self.harmonic(f0, noise);
        let har = self.stft(&harmonic)?;
        for stage in 0..2 {
            x.map(leaky(0.1));
            let source = self.noise_convs[stage].forward(&har)?;
            let source = self.noise_res[stage].forward(&source, s)?;
            x = self.ups[stage].forward(&x)?;
            if stage == 1 {
                // Reflection pad of one step at the start.
                let mut padded = x.row(1).to_vec();
                padded.extend_from_slice(&x.data);
                x = Seq::new(x.t + 1, x.c, padded)?;
            }
            x.add(&source)?;
            let mut sum: Option<Seq> = None;
            for j in 0..3 {
                let out = self.resblocks[stage * 3 + j].forward(&x, s)?;
                match &mut sum {
                    Some(sum) => sum.add(&out)?,
                    None => sum = Some(out),
                }
                if cancelled() {
                    return Err(VoiceError::Cancelled);
                }
            }
            x = sum.ok_or(MlError::Shape)?;
            x.map(|v| v / 3.0);
        }
        x.map(leaky(0.01));
        let x = self.post.forward(&x)?;
        Ok(self.istft(&x))
    }

    /// The harmonic source: nine sines at the pitch and its overtones,
    /// zero where the pitch is too low to be voiced, plus noise, merged
    /// by a linear layer and tanh. One sample per [`RATE`].
    fn harmonic(&self, f0: &[f32], noise: Noise) -> Vec<f32> {
        let frames = f0.len();
        let samples = frames * PER_FRAME;
        let scale = PER_FRAME as f32;
        let inverse = 1.0 / scale;
        // The phase advance per sample of each harmonic in each frame,
        // summed over frames: Kokoro downsamples the per-sample advance
        // to one value a frame (linearly, which on a step curve gives the
        // frame's own value), sums it, scales it by the frame's samples,
        // and upsamples it linearly back.
        let mut phases = vec![0.0f32; frames * HARMONICS];
        let mut sum = [0.0f32; HARMONICS];
        for (i, &f) in f0.iter().enumerate() {
            for (h, total) in sum.iter_mut().enumerate() {
                let step = (f * (h + 1) as f32 / RATE as f32).rem_euclid(1.0);
                *total += step;
                phases[i * HARMONICS + h] = *total * 2.0 * PI * scale;
            }
        }
        let mut random = match noise {
            Noise::Off => None,
            Noise::Seeded(seed) => Some(Gaussian::new(seed)),
        };
        let mut out = vec![0.0; samples];
        let mut merged = [0.0f32; HARMONICS];
        for (j, sample) in out.iter_mut().enumerate() {
            // Linear interpolation, half-sample centres, edges held.
            let at = ((j as f32 + 0.5) * inverse - 0.5).max(0.0);
            let low = (at as usize).min(frames - 1);
            let high = (low + 1).min(frames - 1);
            let frac = at - low as f32;
            let voiced = f0[j / PER_FRAME] > VOICED;
            let amp = if voiced { NOISE_STD } else { SINE_AMP / 3.0 };
            for (h, m) in merged.iter_mut().enumerate() {
                let a = phases[low * HARMONICS + h];
                let b = phases[high * HARMONICS + h];
                let phase = a * (1.0 - frac) + b * frac;
                let sine = if voiced { phase.sin() * SINE_AMP } else { 0.0 };
                let n = random.as_mut().map_or(0.0, Gaussian::next);
                *m = amp.mul_add(n, sine);
            }
            let mut total = self.source[HARMONICS];
            for (m, w) in merged.iter().zip(&self.source) {
                total = m.mul_add(*w, total);
            }
            *sample = total.tanh();
        }
        out
    }

    /// The short-time transform of the source: 20 points every 5 samples,
    /// centred with reflected edges, as magnitudes then phases (22
    /// channels a step).
    fn stft(&self, x: &[f32]) -> Result<Seq, MlError> {
        let pad = FFT / 2;
        let len = x.len();
        if len <= pad {
            return Err(MlError::Shape);
        }
        let at = |i: isize| -> f32 {
            let n = len as isize;
            let j = if i < 0 {
                -i
            } else if i >= n {
                2 * (n - 1) - i
            } else {
                i
            };
            x[j as usize]
        };
        let frames = len / HOP + 1;
        let (cos, sin) = twiddles();
        let mut data = vec![0.0; frames * (FFT + 2)];
        data.par_chunks_mut(FFT + 2)
            .enumerate()
            .for_each(|(f, out)| {
                let start = (f * HOP) as isize - pad as isize;
                let mut frame = [0.0f32; FFT];
                for (n, v) in frame.iter_mut().enumerate() {
                    *v = at(start + n as isize) * self.window[n];
                }
                for k in 0..BINS {
                    let (mut re, mut im) = (0.0f32, 0.0f32);
                    for (n, v) in frame.iter().enumerate() {
                        let i = (k * n) % FFT;
                        re += v * cos[i];
                        im -= v * sin[i];
                    }
                    out[k] = re.hypot(im);
                    out[BINS + k] = im.atan2(re);
                }
            });
        Seq::new(frames, FFT + 2, data)
    }

    /// The inverse transform of the generator's output: magnitudes
    /// `exp(x)` and phases `sin(x)`, overlapped and added with the
    /// window, divided by the window's summed square, the centring
    /// padding cut off.
    fn istft(&self, x: &Seq) -> Vec<f32> {
        let frames = x.t;
        let (cos, sin) = twiddles();
        let length = HOP * (frames - 1);
        let mut sum = vec![0.0f32; length + FFT];
        let mut envelope = vec![0.0f32; length + FFT];
        let pieces: Vec<[f32; FFT]> = (0..frames)
            .into_par_iter()
            .map(|f| {
                let row = x.row(f);
                let mut re = [0.0f32; BINS];
                let mut im = [0.0f32; BINS];
                for k in 0..BINS {
                    let magnitude = row[k].exp();
                    let phase = row[BINS + k].sin();
                    re[k] = magnitude * phase.cos();
                    im[k] = magnitude * phase.sin();
                }
                let mut out = [0.0f32; FFT];
                for (n, v) in out.iter_mut().enumerate() {
                    // A real inverse: the first and last bins' imaginary
                    // parts are not used.
                    let mut total = re[0] + re[BINS - 1] * if n % 2 == 0 { 1.0 } else { -1.0 };
                    for k in 1..BINS - 1 {
                        let i = (k * n) % FFT;
                        total += 2.0 * (re[k] * cos[i] - im[k] * sin[i]);
                    }
                    *v = total / FFT as f32 * self.window[n];
                }
                out
            })
            .collect();
        for (f, piece) in pieces.iter().enumerate() {
            for (n, v) in piece.iter().enumerate() {
                sum[f * HOP + n] += v;
                envelope[f * HOP + n] += self.window[n] * self.window[n];
            }
        }
        let pad = FFT / 2;
        (pad..pad + length)
            .map(|i| {
                if envelope[i] > 1e-11 {
                    sum[i] / envelope[i]
                } else {
                    sum[i]
                }
            })
            .collect()
    }
}

/// `cos` and `sin` of `2π i / 20` for each `i`.
fn twiddles() -> ([f32; FFT], [f32; FFT]) {
    let mut cos = [0.0; FFT];
    let mut sin = [0.0; FFT];
    for i in 0..FFT {
        let angle = 2.0 * PI * i as f32 / FFT as f32;
        cos[i] = angle.cos();
        sin[i] = angle.sin();
    }
    (cos, sin)
}

/// Normal values from a seed: xorshift and Box-Muller.
struct Gaussian {
    state: u64,
    spare: Option<f32>,
}

impl Gaussian {
    fn new(seed: u64) -> Self {
        Self {
            state: seed | 1,
            spare: None,
        }
    }

    fn uniform(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }

    fn next(&mut self) -> f32 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        let (u, v) = (self.uniform(), self.uniform());
        let radius = (-2.0 * u.ln()).sqrt();
        let angle = 2.0 * PI * v;
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_values_have_the_right_spread() {
        let mut g = Gaussian::new(7);
        let values: Vec<f32> = (0..20_000).map(|_| g.next()).collect();
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32;
        assert!(mean.abs() < 0.03, "{mean}");
        assert!((var - 1.0).abs() < 0.05, "{var}");
        let mut again = Gaussian::new(7);
        assert_eq!(again.next(), values[0]);
    }
}
