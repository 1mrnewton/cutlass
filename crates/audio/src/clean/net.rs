//! DeepFilterNet3's network on `cutlass-ml`, written from the author's
//! `DeepFilterNet/df/deepfilternet3.py` and `df/modules.py` (v0.5.6) with
//! the shipped `config.ini`: 64 channels, an embedding of 512, GRUs of
//! 256, groups of 16 (32 into the embedding, 8 into the filter's GRU), a
//! deep filter of order 5 over the 96 lowest bins looking two frames ahead.
//!
//! Every map is kept a frame at a time, bins then channels, so a 1×1
//! convolution is one product over all of a chunk's rows. The convolutions
//! that look back in time keep the frames they need from the last chunk,
//! and the GRUs keep their state, so a long sound runs in chunks and comes
//! out as it would in one piece. Batch norms are folded into the weights
//! when they load.

use cutlass_ml::weights::Weights;
use cutlass_ml::{Linear, MlError, Precision};

use super::frames::{BANDS, DF_BINS};

/// Channels in every convolution.
const CH: usize = 64;
/// The embedding: 64 channels over the 8 bands left after two halvings.
const EMB: usize = CH * BANDS / 4;
/// The GRUs' width.
const HIDDEN: usize = 256;
/// Deep filter taps: two frames back, this one, two ahead.
pub const ORDER: usize = 5;
/// The filter's outputs per bin: real and imaginary per tap.
const DF_OUT: usize = ORDER * 2;
/// Frames the first convolutions look back.
const INPUT_PAST: usize = 2;
/// Frames the filter pathway's convolution looks back.
const PATH_PAST: usize = 4;
/// Batch norm's epsilon.
const EPS: f32 = 1e-5;

/// A folded batch norm: a scale and a shift per channel.
struct Norm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl Norm {
    fn load(w: &Weights, name: &str, channels: usize) -> Result<Self, MlError> {
        let gamma = w.get(&format!("{name}.weight"), &[channels])?;
        let beta = w.get(&format!("{name}.bias"), &[channels])?;
        let mean = w.get(&format!("{name}.running_mean"), &[channels])?;
        let var = w.get(&format!("{name}.running_var"), &[channels])?;
        let scale: Vec<f32> = gamma
            .iter()
            .zip(var)
            .map(|(gamma, var)| gamma / (var + EPS).sqrt())
            .collect();
        let shift = beta
            .iter()
            .zip(mean)
            .zip(&scale)
            .map(|((beta, mean), scale)| beta - mean * scale)
            .collect();
        Ok(Self { scale, shift })
    }
}

/// A 1×1 convolution with its batch norm folded in, as one product.
struct Pointwise {
    linear: Linear,
    outputs: usize,
}

impl Pointwise {
    fn load(
        w: &Weights,
        conv: &str,
        norm: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, MlError> {
        let weight = w.get(&format!("{conv}.weight"), &[outputs, inputs, 1, 1])?;
        let norm = Norm::load(w, norm, outputs)?;
        let mut folded = weight.to_vec();
        for (row, scale) in folded.chunks_exact_mut(inputs).zip(&norm.scale) {
            for value in row {
                *value *= scale;
            }
        }
        Ok(Self {
            linear: Linear::new(&folded, Some(norm.shift), outputs, inputs, Precision::Float)?,
            outputs,
        })
    }

    fn forward(&self, x: &[f32], rows: usize) -> Result<Vec<f32>, MlError> {
        let mut out = self.linear.forward(x, rows)?;
        relu(&mut out);
        debug_assert_eq!(out.len(), rows * self.outputs);
        Ok(out)
    }
}

/// A 1×1 depthwise convolution and its norm: a scale and a shift per
/// channel, then ReLU.
struct Scale {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl Scale {
    fn load(w: &Weights, name: &str) -> Result<Self, MlError> {
        let weight = w.get(&format!("{name}.0.weight"), &[CH, 1, 1, 1])?;
        let norm = Norm::load(w, &format!("{name}.1"), CH)?;
        Ok(Self {
            scale: weight.iter().zip(&norm.scale).map(|(w, s)| w * s).collect(),
            shift: norm.shift,
        })
    }

    /// `x` scaled, plus `add`, as the decoder sums a pathway and the layer
    /// below.
    fn forward_plus(&self, x: &[f32], add: &[f32]) -> Result<Vec<f32>, MlError> {
        if x.len() != add.len() || !x.len().is_multiple_of(CH) {
            return Err(MlError::Shape);
        }
        let mut out = Vec::with_capacity(x.len());
        for (pixel, added) in x.as_chunks::<CH>().0.iter().zip(add.as_chunks::<CH>().0) {
            for c in 0..CH {
                out.push((pixel[c] * self.scale[c] + self.shift[c]).max(0.0) + added[c]);
            }
        }
        Ok(out)
    }
}

/// A depthwise convolution three bins wide (padded one each side), then a
/// pointwise one with its norm and ReLU: the encoder's and decoder's
/// separable layers.
struct Separable {
    depth: Vec<f32>,
    stride: usize,
    point: Pointwise,
}

impl Separable {
    fn load(w: &Weights, name: &str, stride: usize) -> Result<Self, MlError> {
        Ok(Self {
            depth: w.get(&format!("{name}.0.weight"), &[CH, 1, 1, 3])?.to_vec(),
            stride,
            point: Pointwise::load(w, &format!("{name}.1"), &format!("{name}.2"), CH, CH)?,
        })
    }

    fn forward(&self, x: &[f32], rows: usize, bins: usize) -> Result<(Vec<f32>, usize), MlError> {
        if x.len() != rows * bins * CH {
            return Err(MlError::Shape);
        }
        let out_bins = (bins - 1) / self.stride + 1;
        let mut depth = vec![0.0; rows * out_bins * CH];
        for t in 0..rows {
            let row = &x[t * bins * CH..(t + 1) * bins * CH];
            for o in 0..out_bins {
                let out = &mut depth[(t * out_bins + o) * CH..(t * out_bins + o + 1) * CH];
                for k in 0..3 {
                    let Some(bin) = (o * self.stride + k)
                        .checked_sub(1)
                        .filter(|bin| *bin < bins)
                    else {
                        continue;
                    };
                    let input = &row[bin * CH..(bin + 1) * CH];
                    for c in 0..CH {
                        out[c] += self.depth[c * 3 + k] * input[c];
                    }
                }
            }
        }
        Ok((self.point.forward(&depth, rows * out_bins)?, out_bins))
    }
}

/// The decoder's transposed depthwise convolution that doubles the bins
/// (kernel 3, stride 2, padding 1, output padding 1), then a pointwise
/// one with its norm and ReLU.
struct Upsample {
    depth: Vec<f32>,
    point: Pointwise,
}

impl Upsample {
    fn load(w: &Weights, name: &str) -> Result<Self, MlError> {
        Ok(Self {
            depth: w.get(&format!("{name}.0.weight"), &[CH, 1, 1, 3])?.to_vec(),
            point: Pointwise::load(w, &format!("{name}.1"), &format!("{name}.2"), CH, CH)?,
        })
    }

    fn forward(&self, x: &[f32], rows: usize, bins: usize) -> Result<Vec<f32>, MlError> {
        if x.len() != rows * bins * CH {
            return Err(MlError::Shape);
        }
        let out_bins = bins * 2;
        let mut depth = vec![0.0; rows * out_bins * CH];
        for t in 0..rows {
            let row = &x[t * bins * CH..(t + 1) * bins * CH];
            for i in 0..bins {
                let input = &row[i * CH..(i + 1) * CH];
                // Input bin i lands on 2i - 1 + k.
                for k in 0..3 {
                    let Some(o) = (2 * i + k).checked_sub(1).filter(|o| *o < out_bins) else {
                        continue;
                    };
                    let out = &mut depth[(t * out_bins + o) * CH..(t * out_bins + o + 1) * CH];
                    for c in 0..CH {
                        out[c] += self.depth[c * 3 + k] * input[c];
                    }
                }
            }
        }
        self.point.forward(&depth, rows * out_bins)
    }
}

/// `x · W` in groups: each group's slice of the row times its own block,
/// `[groups, inputs / groups, outputs / groups]` as the checkpoint keeps it.
struct Grouped {
    weight: Vec<f32>,
    groups: usize,
    inputs: usize,
    outputs: usize,
}

impl Grouped {
    fn load(
        w: &Weights,
        name: &str,
        inputs: usize,
        outputs: usize,
        groups: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            weight: w
                .get(name, &[groups, inputs / groups, outputs / groups])?
                .to_vec(),
            groups,
            inputs,
            outputs,
        })
    }

    fn forward(&self, x: &[f32], rows: usize) -> Result<Vec<f32>, MlError> {
        if x.len() != rows * self.inputs {
            return Err(MlError::Shape);
        }
        let (gi, go) = (self.inputs / self.groups, self.outputs / self.groups);
        let mut out = vec![0.0; rows * self.outputs];
        for (row, out) in x
            .chunks_exact(self.inputs)
            .zip(out.chunks_exact_mut(self.outputs))
        {
            for g in 0..self.groups {
                let block = &self.weight[g * gi * go..(g + 1) * gi * go];
                let out = &mut out[g * go..(g + 1) * go];
                for (value, weights) in row[g * gi..(g + 1) * gi].iter().zip(block.chunks_exact(go))
                {
                    for (slot, weight) in out.iter_mut().zip(weights) {
                        *slot += value * weight;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// One GRU layer, PyTorch's gate order: reset, update, new.
struct Gru {
    input: Linear,
    hidden: Linear,
}

impl Gru {
    fn load(w: &Weights, name: &str, layer: usize) -> Result<Self, MlError> {
        let get = |what: &str, shape: &[usize]| w.get(&format!("{name}.{what}_l{layer}"), shape);
        Ok(Self {
            input: Linear::new(
                get("weight_ih", &[3 * HIDDEN, HIDDEN])?,
                Some(get("bias_ih", &[3 * HIDDEN])?.to_vec()),
                3 * HIDDEN,
                HIDDEN,
                Precision::Float,
            )?,
            hidden: Linear::new(
                get("weight_hh", &[3 * HIDDEN, HIDDEN])?,
                Some(get("bias_hh", &[3 * HIDDEN])?.to_vec()),
                3 * HIDDEN,
                HIDDEN,
                Precision::Float,
            )?,
        })
    }

    /// The layer over `rows` steps of `x` from `state`, which it leaves at
    /// the last step.
    fn forward(&self, x: &[f32], rows: usize, state: &mut [f32]) -> Result<Vec<f32>, MlError> {
        let gates = self.input.forward(x, rows)?;
        let mut out = Vec::with_capacity(rows * HIDDEN);
        for step in gates.as_chunks::<{ 3 * HIDDEN }>().0 {
            let held = self.hidden.forward(state, 1)?;
            for j in 0..HIDDEN {
                let reset = sigmoid(step[j] + held[j]);
                let update = sigmoid(step[HIDDEN + j] + held[HIDDEN + j]);
                let new = (step[2 * HIDDEN + j] + reset * held[2 * HIDDEN + j]).tanh();
                state[j] = (1.0 - update) * new + update * state[j];
            }
            out.extend_from_slice(state);
        }
        Ok(out)
    }
}

/// `SqueezedGRU_S`: a grouped linear in with ReLU, the GRU layers, and an
/// optional grouped linear out with ReLU.
struct Squeezed {
    into: Grouped,
    layers: Vec<Gru>,
    out: Option<Grouped>,
}

impl Squeezed {
    fn load(
        w: &Weights,
        name: &str,
        layers: usize,
        groups: usize,
        out: Option<usize>,
    ) -> Result<Self, MlError> {
        Ok(Self {
            into: Grouped::load(
                w,
                &format!("{name}.linear_in.0.weight"),
                EMB,
                HIDDEN,
                groups,
            )?,
            layers: (0..layers)
                .map(|layer| Gru::load(w, &format!("{name}.gru"), layer))
                .collect::<Result<_, _>>()?,
            out: out
                .map(|outputs| {
                    Grouped::load(
                        w,
                        &format!("{name}.linear_out.0.weight"),
                        HIDDEN,
                        outputs,
                        groups,
                    )
                })
                .transpose()?,
        })
    }

    fn forward(
        &self,
        x: &[f32],
        rows: usize,
        states: &mut [Vec<f32>],
    ) -> Result<Vec<f32>, MlError> {
        let mut h = self.into.forward(x, rows)?;
        relu(&mut h);
        for (layer, state) in self.layers.iter().zip(states.iter_mut()) {
            h = layer.forward(&h, rows, state)?;
        }
        if let Some(out) = &self.out {
            h = out.forward(&h, rows)?;
            relu(&mut h);
        }
        Ok(h)
    }
}

/// What carries from one chunk to the next: the inputs and the filter
/// pathway's map the time convolutions look back on, and each GRU's state.
pub struct State {
    bands: Vec<f32>,
    low: Vec<f32>,
    path: Vec<f32>,
    encoder: Vec<Vec<f32>>,
    erb: Vec<Vec<f32>>,
    filter: Vec<Vec<f32>>,
}

impl State {
    fn new() -> Self {
        Self {
            bands: vec![0.0; INPUT_PAST * BANDS],
            low: vec![0.0; INPUT_PAST * 2 * DF_BINS],
            path: vec![0.0; PATH_PAST * DF_BINS * CH],
            encoder: vec![vec![0.0; HIDDEN]],
            erb: vec![vec![0.0; HIDDEN]; 2],
            filter: vec![vec![0.0; HIDDEN]; 2],
        }
    }
}

/// What the network says for a chunk: a gain per band and frame, and the
/// deep filter's taps per low bin and frame (`[bin][tap][real, imaginary]`).
pub struct Output {
    pub gains: Vec<f32>,
    pub taps: Vec<f32>,
}

/// DeepFilterNet3, loaded.
pub struct Network {
    erb_conv0: Vec<f32>,
    erb_conv0_shift: Vec<f32>,
    erb_conv1: Separable,
    erb_conv2: Separable,
    erb_conv3: Separable,
    df_conv0: Vec<f32>,
    df_conv0_point: Pointwise,
    df_conv1: Separable,
    df_fc_emb: Grouped,
    enc_gru: Squeezed,
    dec_gru: Squeezed,
    conv3p: Scale,
    convt3: Separable,
    conv2p: Scale,
    convt2: Upsample,
    conv1p: Scale,
    convt1: Upsample,
    conv0p: Scale,
    conv0_out: Vec<f32>,
    conv0_out_shift: f32,
    df_convp: Vec<f32>,
    df_convp_point: Pointwise,
    df_gru: Squeezed,
    df_skip: Grouped,
    df_out: Grouped,
}

impl Network {
    /// The network from the checkpoint's tensors, named as the author's
    /// `model_120.ckpt.best` names them.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a tensor is missing or has another shape.
    pub fn load(w: &Weights) -> Result<Self, MlError> {
        let erb0 = w.get("enc.erb_conv0.1.weight", &[CH, 1, 3, 3])?;
        let erb0_norm = Norm::load(w, "enc.erb_conv0.2", CH)?;
        let erb_conv0 = erb0
            .as_chunks::<9>()
            .0
            .iter()
            .zip(&erb0_norm.scale)
            .flat_map(|(taps, scale)| taps.iter().map(move |tap| tap * scale))
            .collect();
        let out0 = w.get("erb_dec.conv0_out.0.weight", &[1, CH, 1, 3])?;
        let out0_norm = Norm::load(w, "erb_dec.conv0_out.1", 1)?;
        Ok(Self {
            erb_conv0,
            erb_conv0_shift: erb0_norm.shift,
            erb_conv1: Separable::load(w, "enc.erb_conv1", 2)?,
            erb_conv2: Separable::load(w, "enc.erb_conv2", 2)?,
            erb_conv3: Separable::load(w, "enc.erb_conv3", 1)?,
            df_conv0: w.get("enc.df_conv0.1.weight", &[CH, 1, 3, 3])?.to_vec(),
            df_conv0_point: Pointwise::load(w, "enc.df_conv0.2", "enc.df_conv0.3", CH, CH)?,
            df_conv1: Separable::load(w, "enc.df_conv1", 2)?,
            df_fc_emb: Grouped::load(w, "enc.df_fc_emb.0.weight", CH * DF_BINS / 2, EMB, 32)?,
            enc_gru: Squeezed::load(w, "enc.emb_gru", 1, 16, Some(EMB))?,
            dec_gru: Squeezed::load(w, "erb_dec.emb_gru", 2, 16, Some(EMB))?,
            conv3p: Scale::load(w, "erb_dec.conv3p")?,
            convt3: Separable::load(w, "erb_dec.convt3", 1)?,
            conv2p: Scale::load(w, "erb_dec.conv2p")?,
            convt2: Upsample::load(w, "erb_dec.convt2")?,
            conv1p: Scale::load(w, "erb_dec.conv1p")?,
            convt1: Upsample::load(w, "erb_dec.convt1")?,
            conv0p: Scale::load(w, "erb_dec.conv0p")?,
            conv0_out: out0.iter().map(|tap| tap * out0_norm.scale[0]).collect(),
            conv0_out_shift: out0_norm.shift[0],
            df_convp: w
                .get("df_dec.df_convp.1.weight", &[DF_OUT, CH / 2, 5, 1])?
                .to_vec(),
            df_convp_point: Pointwise::load(
                w,
                "df_dec.df_convp.2",
                "df_dec.df_convp.3",
                DF_OUT,
                DF_OUT,
            )?,
            df_gru: Squeezed::load(w, "df_dec.df_gru", 2, 8, None)?,
            df_skip: Grouped::load(w, "df_dec.df_skip.weight", EMB, HIDDEN, 16)?,
            df_out: Grouped::load(w, "df_dec.df_out.0.weight", HIDDEN, DF_BINS * DF_OUT, 16)?,
        })
    }

    /// A fresh state, for the start of a sound.
    #[must_use]
    pub fn state(&self) -> State {
        State::new()
    }

    /// The network over `rows` frames of features: `bands` holds
    /// [`BANDS`] per frame and `low` the real then imaginary parts of the
    /// [`DF_BINS`] low bins per frame, each already the frame two ahead of
    /// the one it answers for.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the inputs are not `rows` frames.
    pub fn forward(
        &self,
        state: &mut State,
        bands: &[f32],
        low: &[f32],
        rows: usize,
    ) -> Result<Output, MlError> {
        if bands.len() != rows * BANDS || low.len() != rows * 2 * DF_BINS {
            return Err(MlError::Shape);
        }
        if rows == 0 {
            return Ok(Output {
                gains: Vec::new(),
                taps: Vec::new(),
            });
        }
        // Encoder.
        let bands_in = with_past(&mut state.bands, bands, BANDS);
        let e0 = self.input_conv(&bands_in, rows);
        let (e1, _) = self.erb_conv1.forward(&e0, rows, BANDS)?;
        let (e2, _) = self.erb_conv2.forward(&e1, rows, BANDS / 2)?;
        let (e3, _) = self.erb_conv3.forward(&e2, rows, BANDS / 4)?;
        let low_in = with_past(&mut state.low, low, 2 * DF_BINS);
        let c0 = self.low_conv(&low_in, rows)?;
        let (c1, _) = self.df_conv1.forward(&c0, rows, DF_BINS)?;
        let mut cemb = self.df_fc_emb.forward(&c1, rows)?;
        relu(&mut cemb);
        let emb: Vec<f32> = e3.iter().zip(&cemb).map(|(a, b)| a + b).collect();
        let emb = self.enc_gru.forward(&emb, rows, &mut state.encoder)?;

        // ERB decoder: a gain per band.
        let d = self.dec_gru.forward(&emb, rows, &mut state.erb)?;
        let (d3, _) = self
            .convt3
            .forward(&self.conv3p.forward_plus(&e3, &d)?, rows, BANDS / 4)?;
        let d2 = self
            .convt2
            .forward(&self.conv2p.forward_plus(&e2, &d3)?, rows, BANDS / 4)?;
        let d1 = self
            .convt1
            .forward(&self.conv1p.forward_plus(&e1, &d2)?, rows, BANDS / 2)?;
        let gains = self.output_conv(&self.conv0p.forward_plus(&e0, &d1)?, rows);

        // Deep filter decoder: taps per low bin.
        let mut c = self.df_gru.forward(&emb, rows, &mut state.filter)?;
        let skip = self.df_skip.forward(&emb, rows)?;
        for (value, skip) in c.iter_mut().zip(&skip) {
            *value += skip;
        }
        let path_in = with_past(&mut state.path, &c0, DF_BINS * CH);
        let path = self.path_conv(&path_in, rows)?;
        let mut taps = self.df_out.forward(&c, rows)?;
        for (tap, path) in taps.iter_mut().zip(&path) {
            *tap = tap.tanh() + path;
        }
        Ok(Output { gains, taps })
    }

    /// `erb_conv0`: three frames by three bands, one channel in, with its
    /// norm folded in and ReLU. `x` starts with the two frames before.
    fn input_conv(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = vec![0.0; rows * BANDS * CH];
        for t in 0..rows {
            for f in 0..BANDS {
                let pixel = &mut out[(t * BANDS + f) * CH..(t * BANDS + f + 1) * CH];
                pixel.copy_from_slice(&self.erb_conv0_shift);
                for dt in 0..3 {
                    for df in 0..3 {
                        let Some(band) = (f + df).checked_sub(1).filter(|band| *band < BANDS)
                        else {
                            continue;
                        };
                        let value = x[(t + dt) * BANDS + band];
                        for (c, slot) in pixel.iter_mut().enumerate() {
                            *slot += self.erb_conv0[c * 9 + dt * 3 + df] * value;
                        }
                    }
                }
                relu(pixel);
            }
        }
        out
    }

    /// `df_conv0`: three frames by three bins, the real part into the
    /// first 32 channels and the imaginary into the rest, then its
    /// pointwise layer. `x` starts with the two frames before.
    fn low_conv(&self, x: &[f32], rows: usize) -> Result<Vec<f32>, MlError> {
        let mut depth = vec![0.0; rows * DF_BINS * CH];
        for t in 0..rows {
            for f in 0..DF_BINS {
                let pixel = &mut depth[(t * DF_BINS + f) * CH..(t * DF_BINS + f + 1) * CH];
                for dt in 0..3 {
                    let frame = &x[(t + dt) * 2 * DF_BINS..(t + dt + 1) * 2 * DF_BINS];
                    for df in 0..3 {
                        let Some(bin) = (f + df).checked_sub(1).filter(|bin| *bin < DF_BINS) else {
                            continue;
                        };
                        let (real, imaginary) = (frame[bin], frame[DF_BINS + bin]);
                        for (c, slot) in pixel.iter_mut().enumerate() {
                            let value = if c < CH / 2 { real } else { imaginary };
                            *slot += self.df_conv0[c * 9 + dt * 3 + df] * value;
                        }
                    }
                }
            }
        }
        self.df_conv0_point.forward(&depth, rows * DF_BINS)
    }

    /// `conv0_out`: 64 channels into one gain per band, three bands wide,
    /// with its norm and a sigmoid.
    fn output_conv(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = vec![0.0; rows * BANDS];
        for t in 0..rows {
            for f in 0..BANDS {
                let mut sum = self.conv0_out_shift;
                for k in 0..3 {
                    let Some(band) = (f + k).checked_sub(1).filter(|band| *band < BANDS) else {
                        continue;
                    };
                    let pixel = &x[(t * BANDS + band) * CH..(t * BANDS + band + 1) * CH];
                    for (c, value) in pixel.iter().enumerate() {
                        sum += self.conv0_out[c * 3 + k] * value;
                    }
                }
                out[t * BANDS + f] = sigmoid(sum);
            }
        }
        out
    }

    /// `df_convp`: five frames of the encoder's low map, in two groups of
    /// 32 channels to five outputs each, then its pointwise layer. `x`
    /// starts with the four frames before.
    fn path_conv(&self, x: &[f32], rows: usize) -> Result<Vec<f32>, MlError> {
        let half = CH / 2;
        let mut depth = vec![0.0; rows * DF_BINS * DF_OUT];
        for t in 0..rows {
            for f in 0..DF_BINS {
                let out = &mut depth[(t * DF_BINS + f) * DF_OUT..(t * DF_BINS + f + 1) * DF_OUT];
                for (o, slot) in out.iter_mut().enumerate() {
                    let group = o / ORDER;
                    let mut sum = 0.0;
                    for dt in 0..5 {
                        let pixel =
                            &x[((t + dt) * DF_BINS + f) * CH..((t + dt) * DF_BINS + f + 1) * CH];
                        for i in 0..half {
                            sum += self.df_convp[(o * half + i) * 5 + dt] * pixel[group * half + i];
                        }
                    }
                    *slot = sum;
                }
            }
        }
        self.df_convp_point.forward(&depth, rows * DF_BINS)
    }
}

/// `past` then `x`, and `past` left as the last frames of that, each frame
/// `width` values.
fn with_past(past: &mut [f32], x: &[f32], width: usize) -> Vec<f32> {
    let mut joined = Vec::with_capacity(past.len() + x.len());
    joined.extend_from_slice(past);
    joined.extend_from_slice(x);
    let keep = past.len();
    past.copy_from_slice(&joined[joined.len() - keep..]);
    debug_assert_eq!(keep % width, 0);
    joined
}

fn relu(x: &mut [f32]) {
    for value in x {
        *value = value.max(0.0);
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
