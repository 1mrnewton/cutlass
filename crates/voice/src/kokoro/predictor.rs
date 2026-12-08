//! The text side of Kokoro: the phoneme encoder that feeds the decoder,
//! and the predictor of each phoneme's length and of the pitch (F0) and
//! loudness (N) curves, as in StyleTTS 2.

use cutlass_ml::weights::Weights;
use cutlass_ml::{Linear, MlError};

use super::ops::{AdaIn, Conv1d, Lstm, Seq, Spread, ada_layer_norm, leaky, linear};

/// StyleTTS 2's `AdainResBlk1d`: two convolutions, each after a styled
/// instance norm and a leaky ReLU, added to the input (made as wide, and
/// twice as long when it upsamples) and scaled by 1/√2.
pub struct AdainBlock {
    norm1: AdaIn,
    norm2: AdaIn,
    conv1: Conv1d,
    conv2: Conv1d,
    shortcut: Option<Conv1d>,
    pool: Option<Spread>,
}

impl AdainBlock {
    /// `name`'s weights, `inputs` to `outputs` channels, twice as long
    /// when `upsample`.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn load(
        weights: &Weights,
        name: &str,
        inputs: usize,
        outputs: usize,
        style: usize,
        upsample: bool,
    ) -> Result<Self, MlError> {
        let at = |part: &str| format!("{name}.{part}");
        Ok(Self {
            norm1: AdaIn::load(weights, &at("norm1"), style, inputs)?,
            norm2: AdaIn::load(weights, &at("norm2"), style, outputs)?,
            conv1: Conv1d::load(weights, &at("conv1"), inputs, outputs, 3, 1, 1, 1, true)?,
            conv2: Conv1d::load(weights, &at("conv2"), outputs, outputs, 3, 1, 1, 1, true)?,
            shortcut: if inputs == outputs {
                None
            } else {
                Some(Conv1d::load(
                    weights,
                    &at("conv1x1"),
                    inputs,
                    outputs,
                    1,
                    1,
                    0,
                    1,
                    false,
                )?)
            },
            pool: if upsample {
                Some(Spread::load(weights, &at("pool"), inputs)?)
            } else {
                None
            },
        })
    }

    /// Whether it makes its input twice as long.
    #[must_use]
    pub fn upsamples(&self) -> bool {
        self.pool.is_some()
    }

    /// The block on `x` with style `s`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `x` or `s` is the wrong size.
    pub fn forward(&self, x: &Seq, s: &[f32]) -> Result<Seq, MlError> {
        let mut r = self.norm1.forward(x, s)?;
        r.map(leaky(0.2));
        if let Some(pool) = &self.pool {
            r = pool.forward(&r)?;
        }
        let mut r = self.conv1.forward(&r)?;
        r = self.norm2.forward(&r, s)?;
        r.map(leaky(0.2));
        let mut r = self.conv2.forward(&r)?;
        let shortcut = if self.pool.is_some() {
            x.twice()
        } else {
            x.clone()
        };
        let shortcut = match &self.shortcut {
            Some(conv) => conv.forward(&shortcut)?,
            None => shortcut,
        };
        r.add(&shortcut)?;
        let scale = std::f32::consts::FRAC_1_SQRT_2;
        r.map(|v| v * scale);
        Ok(r)
    }
}

/// The phoneme encoder that feeds the decoder: an embedding, three
/// convolutions with layer norm and leaky ReLU, and a bidirectional LSTM.
pub struct TextEncoder {
    embedding: Vec<f32>,
    width: usize,
    convs: Vec<(Conv1d, Vec<f32>, Vec<f32>)>,
    lstm: Lstm,
}

impl TextEncoder {
    /// From Kokoro's `text_encoder` weights.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn load(weights: &Weights, tokens: usize, width: usize) -> Result<Self, MlError> {
        let convs = (0..3)
            .map(|i| {
                Ok((
                    Conv1d::load(
                        weights,
                        &format!("cnn.{i}.0"),
                        width,
                        width,
                        5,
                        1,
                        2,
                        1,
                        true,
                    )?,
                    weights.get(&format!("cnn.{i}.1.gamma"), &[width])?.to_vec(),
                    weights.get(&format!("cnn.{i}.1.beta"), &[width])?.to_vec(),
                ))
            })
            .collect::<Result<_, MlError>>()?;
        Ok(Self {
            embedding: weights.get("embedding.weight", &[tokens, width])?.to_vec(),
            width,
            convs,
            lstm: Lstm::load(weights, "lstm", width, width / 2)?,
        })
    }

    /// One row of `width` per id.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] for an id past the vocabulary.
    pub fn forward(&self, ids: &[usize]) -> Result<Seq, MlError> {
        let w = self.width;
        let mut data = Vec::with_capacity(ids.len() * w);
        for &id in ids {
            data.extend_from_slice(
                self.embedding
                    .get(id * w..(id + 1) * w)
                    .ok_or(MlError::Shape)?,
            );
        }
        let mut x = Seq::new(ids.len(), w, data)?;
        for (conv, gamma, beta) in &self.convs {
            x = conv.forward(&x)?;
            x = Seq::new(x.t, w, cutlass_ml::layer_norm(&x.data, gamma, beta, 1e-5)?)?;
            x.map(leaky(0.2));
        }
        self.lstm.forward(&x)
    }
}

/// The predictor: the style-conditioned encoder, each phoneme's length,
/// and the pitch and loudness curves over the frames.
pub struct Predictor {
    lstms: Vec<(Lstm, Linear)>,
    lstm: Lstm,
    duration: Linear,
    shared: Lstm,
    f0: Vec<AdainBlock>,
    n: Vec<AdainBlock>,
    f0_proj: Conv1d,
    n_proj: Conv1d,
    style: usize,
}

/// The longest a phoneme is predicted to last, in frames.
pub const MAX_DURATION: usize = 50;

impl Predictor {
    /// From Kokoro's `predictor` weights, for `hidden` wide rows and a
    /// style of `style`.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn load(weights: &Weights, hidden: usize, style: usize) -> Result<Self, MlError> {
        let wide = hidden + style;
        let half = hidden / 2;
        let lstms = (0..3)
            .map(|i| {
                Ok((
                    Lstm::load(
                        weights,
                        &format!("text_encoder.lstms.{}", 2 * i),
                        wide,
                        half,
                    )?,
                    linear(
                        weights,
                        &format!("text_encoder.lstms.{}.fc", 2 * i + 1),
                        2 * hidden,
                        style,
                    )?,
                ))
            })
            .collect::<Result<_, MlError>>()?;
        let blocks = |name: &str| -> Result<Vec<AdainBlock>, MlError> {
            Ok(vec![
                AdainBlock::load(weights, &format!("{name}.0"), hidden, hidden, style, false)?,
                AdainBlock::load(weights, &format!("{name}.1"), hidden, half, style, true)?,
                AdainBlock::load(weights, &format!("{name}.2"), half, half, style, false)?,
            ])
        };
        Ok(Self {
            lstms,
            lstm: Lstm::load(weights, "lstm", wide, half)?,
            duration: linear(weights, "duration_proj.linear_layer", MAX_DURATION, hidden)?,
            shared: Lstm::load(weights, "shared", wide, half)?,
            f0: blocks("F0")?,
            n: blocks("N")?,
            f0_proj: Conv1d::load(weights, "F0_proj", half, 1, 1, 1, 0, 1, true)?,
            n_proj: Conv1d::load(weights, "N_proj", half, 1, 1, 1, 0, 1, true)?,
            style,
        })
    }

    /// The style-conditioned encoding of the language model's rows `d`:
    /// rows of `hidden + style`, the style repeated on each.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when a size does not agree.
    pub fn encode(&self, d: &Seq, s: &[f32]) -> Result<Seq, MlError> {
        if s.len() != self.style {
            return Err(MlError::Shape);
        }
        let styles = Seq::new(d.t, self.style, s.repeat(d.t))?;
        let mut x = Seq::concat(&[d, &styles])?;
        for (lstm, fc) in &self.lstms {
            let h = lstm.forward(&x)?;
            let h = ada_layer_norm(&h, fc, s)?;
            x = Seq::concat(&[&h, &styles])?;
        }
        Ok(x)
    }

    /// Each phoneme's length in frames from the encoding `d`, at `speed`
    /// (2 is twice as fast): the sum of the sigmoids of its 50 outputs,
    /// rounded half to even as PyTorch rounds, at least one.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when a size does not agree.
    pub fn durations(&self, d: &Seq, speed: f32) -> Result<Vec<usize>, MlError> {
        let x = self.lstm.forward(d)?;
        let logits = self.duration.forward(&x.data, x.t)?;
        Ok(logits
            .chunks(MAX_DURATION)
            .map(|row| {
                let sum: f32 = row.iter().map(|v| cutlass_ml::sigmoid(*v)).sum();
                ((sum / speed).round_ties_even() as usize).max(1)
            })
            .collect())
    }

    /// The pitch and loudness curves, two values a frame, from the
    /// encoding spread over the frames.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when a size does not agree.
    pub fn curves(&self, en: &Seq, s: &[f32]) -> Result<(Vec<f32>, Vec<f32>), MlError> {
        let x = self.shared.forward(en)?;
        let mut f0 = x.clone();
        for block in &self.f0 {
            f0 = block.forward(&f0, s)?;
        }
        let mut n = x;
        for block in &self.n {
            n = block.forward(&n, s)?;
        }
        Ok((
            self.f0_proj.forward(&f0)?.data,
            self.n_proj.forward(&n)?.data,
        ))
    }
}
