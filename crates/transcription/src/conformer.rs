//! The FastConformer encoder of both Parakeet checkpoints, on `cutlass-ml`.
//!
//! The two files hold the same network under different tensor names and
//! with a different count of mel bins; a [`Layout`] says which. Log-mel
//! frames go in as rows of the layout's mel bins; one row of [`HIDDEN`] comes
//! out for every eight frames. Values are channels-last throughout: a
//! frame's channels sit together, so a 1 by 1 convolution is a linear
//! layer over the rows.
//!
//! Every weight that meets the input through a matrix multiply is a
//! [`Linear`] at the [`Precision`] the caller chose: the feed-forward and
//! attention layers, the two pointwise convolutions of each block, and the
//! subsampling's pointwise convolutions and output layer. The products
//! between two inputs inside attention, the depthwise convolutions and the
//! first convolution are always 32-bit floats.

use cutlass_ml::{
    Linear, Matrix, Precision, Quantized, exp, layer_norm, product, relu, sigmoid, silu,
};
use rayon::prelude::*;

use crate::ModelError;

pub(crate) const HIDDEN: usize = 1024;
pub(crate) const HEADS: usize = 8;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const INTERMEDIATE: usize = 4096;
pub(crate) const LAYERS: usize = 24;
const SUB_CHANNELS: usize = 256;
const INPUT_SCALE: f32 = 32.0;
pub(crate) const NORM_EPS: f32 = 1.0e-5;
/// Steps of a block's convolution along time.
pub(crate) const TAPS: usize = 9;

/// How one checkpoint lays the encoder out: its mel bins and its tensor
/// names.
pub(crate) struct Layout {
    pub(crate) mels: usize,
    /// The subsampling's layers, numbered 0, 2, 3, 5 and 6 under this name.
    subsampling: &'static str,
    subsampling_out: &'static str,
    pub(crate) query: &'static str,
    pub(crate) key: &'static str,
    pub(crate) value: &'static str,
    pub(crate) output: &'static str,
    pub(crate) relative: &'static str,
    pub(crate) bias_u: &'static str,
    pub(crate) bias_v: &'static str,
    batch_norm: &'static str,
}

/// NeMo's names, as in the unified checkpoint: 128 mel bins.
pub(crate) const NEMO: Layout = Layout {
    mels: 128,
    subsampling: "encoder.pre_encode.conv",
    subsampling_out: "encoder.pre_encode.out",
    query: "linear_q",
    key: "linear_k",
    value: "linear_v",
    output: "linear_out",
    relative: "linear_pos",
    bias_u: "pos_bias_u",
    bias_v: "pos_bias_v",
    batch_norm: "batch_norm",
};

/// The names of the CTC checkpoint's safetensors file: 80 mel bins.
pub(crate) const CTC: Layout = Layout {
    mels: 80,
    subsampling: "encoder.subsampling.layers",
    subsampling_out: "encoder.subsampling.linear",
    query: "q_proj",
    key: "k_proj",
    value: "v_proj",
    output: "o_proj",
    relative: "relative_k_proj",
    bias_u: "bias_u",
    bias_v: "bias_v",
    batch_norm: "norm",
};

/// Where the encoder's tensors come from.
pub(crate) trait Tensors {
    /// The 32-bit float values of `name`, which must have this shape.
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError>;

    /// The weight `name` of this shape in bytes, its first side the
    /// outputs, when the source keeps it that way; `None` when it holds
    /// floats, which [`Tensors::get`] reads.
    fn quantized(&self, _name: &str, _shape: &[usize]) -> Result<Option<Quantized>, ModelError> {
        Ok(None)
    }
}

fn shape<T>(result: Result<T, cutlass_ml::MlError>) -> Result<T, ModelError> {
    result.map_err(|_| ModelError::Shape)
}

fn linear(
    weights: &dyn Tensors,
    name: &str,
    dims: &[usize],
    bias: bool,
    precision: Precision,
) -> Result<Linear, ModelError> {
    let (Some(outputs), Some(inputs)) = (dims.first(), dims.get(1)) else {
        return Err(ModelError::Shape);
    };
    let weight = format!("{name}.weight");
    let stored = match precision {
        Precision::Bytes => weights.quantized(&weight, dims)?,
        Precision::Float => None,
    };
    let float = match stored {
        Some(_) => None,
        None => Some(weights.get(&weight, dims)?),
    };
    let bias = if bias {
        Some(weights.get(&format!("{name}.bias"), &[*outputs])?)
    } else {
        None
    };
    match (stored, float) {
        (Some(stored), _) => shape(Linear::from_quantized(&stored, bias)),
        (None, Some(float)) => shape(Linear::new(&float, bias, *outputs, *inputs, precision)),
        (None, None) => Err(ModelError::Weights),
    }
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(weights: &dyn Tensors, name: &str) -> Result<Self, ModelError> {
        Ok(Self {
            weight: weights.get(&format!("{name}.weight"), &[HIDDEN])?,
            bias: weights.get(&format!("{name}.bias"), &[HIDDEN])?,
        })
    }

    fn forward(&self, input: &[f32]) -> Result<Vec<f32>, ModelError> {
        shape(layer_norm(input, &self.weight, &self.bias, NORM_EPS))
    }
}

struct FeedForward {
    norm: Norm,
    up: Linear,
    down: Linear,
}

struct Attention {
    norm: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    relative: Linear,
    output: Linear,
    bias_u: Vec<f32>,
    bias_v: Vec<f32>,
}

struct Convolution {
    norm: Norm,
    expand: Linear,
    /// The depthwise filter: `taps[j]` holds every channel's weight for
    /// step `j` along time.
    taps: Vec<Vec<f32>>,
    bias: Vec<f32>,
    /// Batch norm folded to a scale and a shift per channel.
    scale: Vec<f32>,
    shift: Vec<f32>,
    project: Linear,
}

struct Block {
    feed_forward1: FeedForward,
    attention: Attention,
    convolution: Convolution,
    feed_forward2: FeedForward,
    norm_out: Norm,
}

/// A 3 by 3 convolution with one filter per channel, stride two, padding
/// one. `taps[dy * 3 + dx]` holds every channel's weight for that step.
struct Depthwise2d {
    taps: Vec<Vec<f32>>,
    bias: Vec<f32>,
}

struct Subsampling {
    first: Depthwise2d,
    depthwise1: Depthwise2d,
    pointwise1: Linear,
    depthwise2: Depthwise2d,
    pointwise2: Linear,
    linear: Linear,
}

/// The encoder's front: the subsampling that turns eight mel frames into
/// one row of [`HIDDEN`]. It is small, so it runs on the CPU for both
/// engines.
pub(crate) struct Front {
    mels: usize,
    subsampling: Subsampling,
}

/// The encoder.
pub(crate) struct Conformer {
    front: Front,
    blocks: Vec<Block>,
}

/// Rearranges a weight of `channels` filters, each `taps` long, into one
/// row per tap.
pub(crate) fn by_tap(weight: &[f32], channels: usize, taps: usize) -> Vec<Vec<f32>> {
    (0..taps)
        .map(|tap| {
            (0..channels)
                .map(|channel| {
                    weight
                        .get(channel * taps + tap)
                        .copied()
                        .unwrap_or_default()
                })
                .collect()
        })
        .collect()
}

impl Depthwise2d {
    fn load(weights: &dyn Tensors, name: &str) -> Result<Self, ModelError> {
        let weight = weights.get(&format!("{name}.weight"), &[SUB_CHANNELS, 1, 3, 3])?;
        Ok(Self {
            taps: by_tap(&weight, SUB_CHANNELS, 9),
            bias: weights.get(&format!("{name}.bias"), &[SUB_CHANNELS])?,
        })
    }

    /// Over `height` by `width` positions of `channels` values: one for the
    /// first layer, which spreads its single input over every output
    /// channel, and [`SUB_CHANNELS`] after it. Answers the new height and
    /// width.
    fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
        channels: usize,
        clamp: bool,
    ) -> (Vec<f32>, usize, usize) {
        let out_height = height.div_ceil(2);
        let out_width = width.div_ceil(2);
        let mut out = vec![0.0; out_height * out_width * SUB_CHANNELS];
        out.par_chunks_mut((out_width * SUB_CHANNELS).max(1))
            .enumerate()
            .for_each(|(y, row)| {
                for (x, cell) in row.chunks_mut(SUB_CHANNELS).enumerate() {
                    cell.copy_from_slice(&self.bias);
                    for dy in 0..3 {
                        let Some(in_y) = (2 * y + dy).checked_sub(1).filter(|v| *v < height) else {
                            continue;
                        };
                        for dx in 0..3 {
                            let Some(in_x) = (2 * x + dx).checked_sub(1).filter(|v| *v < width)
                            else {
                                continue;
                            };
                            let Some(taps) = self.taps.get(dy * 3 + dx) else {
                                continue;
                            };
                            let at = (in_y * width + in_x) * channels;
                            if channels == 1 {
                                let sample = input.get(at).copied().unwrap_or_default();
                                for (out, tap) in cell.iter_mut().zip(taps) {
                                    *out = tap.mul_add(sample, *out);
                                }
                            } else if let Some(source) = input.get(at..at + channels) {
                                for ((out, tap), value) in cell.iter_mut().zip(taps).zip(source) {
                                    *out = tap.mul_add(*value, *out);
                                }
                            }
                        }
                    }
                    if clamp {
                        relu(cell);
                    }
                }
            });
        (out, out_height, out_width)
    }
}

impl Front {
    pub(crate) fn load(
        weights: &dyn Tensors,
        layout: &Layout,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let layer = |index: usize| format!("{}.{index}", layout.subsampling);
        let point = |index: usize| {
            linear(
                weights,
                &layer(index),
                &[SUB_CHANNELS, SUB_CHANNELS, 1, 1],
                true,
                precision,
            )
        };
        let flat = SUB_CHANNELS * layout.mels.div_ceil(8);
        let subsampling = Subsampling {
            first: Depthwise2d::load(weights, &layer(0))?,
            depthwise1: Depthwise2d::load(weights, &layer(2))?,
            pointwise1: point(3)?,
            depthwise2: Depthwise2d::load(weights, &layer(5))?,
            pointwise2: point(6)?,
            linear: linear(
                weights,
                layout.subsampling_out,
                &[HIDDEN, flat],
                true,
                precision,
            )?,
        };
        Ok(Self {
            mels: layout.mels,
            subsampling,
        })
    }

    /// `frames` rows of the mel bins in; the rows of [`HIDDEN`] the blocks
    /// take, and their count, which is never zero.
    pub(crate) fn subsample(
        &self,
        mel: &[f32],
        frames: usize,
    ) -> Result<(Vec<f32>, usize), ModelError> {
        if frames.checked_mul(self.mels) != Some(mel.len()) {
            return Err(ModelError::Shape);
        }
        let (hidden, time) = self.subsample_rows(mel, frames)?;
        if time == 0 {
            return Err(ModelError::Shape);
        }
        Ok((hidden, time))
    }

    fn subsample_rows(&self, mel: &[f32], frames: usize) -> Result<(Vec<f32>, usize), ModelError> {
        let layer = &self.subsampling;
        let (hidden, height, width) = layer.first.forward(mel, frames, self.mels, 1, true);
        let (hidden, height, width) =
            layer
                .depthwise1
                .forward(&hidden, height, width, SUB_CHANNELS, false);
        let mut hidden = shape(layer.pointwise1.forward(&hidden, height * width))?;
        relu(&mut hidden);
        let (hidden, height, width) =
            layer
                .depthwise2
                .forward(&hidden, height, width, SUB_CHANNELS, false);
        let mut hidden = shape(layer.pointwise2.forward(&hidden, height * width))?;
        relu(&mut hidden);
        // The linear layer's columns are channel-major, frequency-minor.
        let mut flat = vec![0.0; hidden.len()];
        flat.par_chunks_mut((width * SUB_CHANNELS).max(1))
            .zip(hidden.par_chunks((width * SUB_CHANNELS).max(1)))
            .for_each(|(flat, row)| {
                for (frequency, cell) in row.chunks(SUB_CHANNELS).enumerate() {
                    for (channel, value) in cell.iter().enumerate() {
                        if let Some(out) = flat.get_mut(channel * width + frequency) {
                            *out = *value;
                        }
                    }
                }
            });
        let mut hidden = shape(layer.linear.forward(&flat, height))?;
        for value in &mut hidden {
            *value *= INPUT_SCALE;
        }
        Ok((hidden, height))
    }
}

impl Conformer {
    pub(crate) fn load(
        weights: &dyn Tensors,
        layout: &Layout,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let front = Front::load(weights, layout, precision)?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            blocks.push(load_block(
                weights,
                &format!("encoder.layers.{index}"),
                layout,
                precision,
            )?);
        }
        Ok(Self { front, blocks })
    }

    /// `frames` rows of the layout's mel bins in; the rows of [`HIDDEN`]
    /// out, and their count.
    pub(crate) fn encode(
        &self,
        mel: &[f32],
        frames: usize,
    ) -> Result<(Vec<f32>, usize), ModelError> {
        let (mut hidden, time) = self.front.subsample(mel, frames)?;
        let positions = positions(time);
        for block in &self.blocks {
            block.forward(&mut hidden, time, &positions)?;
        }
        Ok((hidden, time))
    }
}

/// A block's batch norm folded to a scale and a shift per channel.
pub(crate) fn folded_norm(
    weights: &dyn Tensors,
    prefix: &str,
    layout: &Layout,
) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    let norm = format!("{prefix}.conv.{}", layout.batch_norm);
    let mean = weights.get(&format!("{norm}.running_mean"), &[HIDDEN])?;
    let variance = weights.get(&format!("{norm}.running_var"), &[HIDDEN])?;
    let gain = weights.get(&format!("{norm}.weight"), &[HIDDEN])?;
    let offset = weights.get(&format!("{norm}.bias"), &[HIDDEN])?;
    let scale: Vec<f32> = variance
        .iter()
        .zip(&gain)
        .map(|(variance, gain)| gain / (variance + NORM_EPS).sqrt())
        .collect();
    let shift: Vec<f32> = mean
        .iter()
        .zip(&scale)
        .zip(&offset)
        .map(|((mean, scale), offset)| offset - mean * scale)
        .collect();
    Ok((scale, shift))
}

fn load_block(
    weights: &dyn Tensors,
    prefix: &str,
    layout: &Layout,
    precision: Precision,
) -> Result<Block, ModelError> {
    let square = |name: &str, bias: bool| {
        linear(
            weights,
            &format!("{prefix}.{name}"),
            &[HIDDEN, HIDDEN],
            bias,
            precision,
        )
    };
    let feed_forward = |name: &str| -> Result<FeedForward, ModelError> {
        Ok(FeedForward {
            norm: Norm::load(weights, &format!("{prefix}.norm_{name}"))?,
            up: linear(
                weights,
                &format!("{prefix}.{name}.linear1"),
                &[INTERMEDIATE, HIDDEN],
                true,
                precision,
            )?,
            down: linear(
                weights,
                &format!("{prefix}.{name}.linear2"),
                &[HIDDEN, INTERMEDIATE],
                true,
                precision,
            )?,
        })
    };
    let depthwise = weights.get(
        &format!("{prefix}.conv.depthwise_conv.weight"),
        &[HIDDEN, 1, TAPS],
    )?;
    let (scale, shift) = folded_norm(weights, prefix, layout)?;
    Ok(Block {
        feed_forward1: feed_forward("feed_forward1")?,
        attention: Attention {
            norm: Norm::load(weights, &format!("{prefix}.norm_self_att"))?,
            query: square(&format!("self_attn.{}", layout.query), true)?,
            key: square(&format!("self_attn.{}", layout.key), true)?,
            value: square(&format!("self_attn.{}", layout.value), true)?,
            relative: square(&format!("self_attn.{}", layout.relative), false)?,
            output: square(&format!("self_attn.{}", layout.output), true)?,
            bias_u: weights.get(
                &format!("{prefix}.self_attn.{}", layout.bias_u),
                &[HEADS, HEAD_DIM],
            )?,
            bias_v: weights.get(
                &format!("{prefix}.self_attn.{}", layout.bias_v),
                &[HEADS, HEAD_DIM],
            )?,
        },
        convolution: Convolution {
            norm: Norm::load(weights, &format!("{prefix}.norm_conv"))?,
            expand: linear(
                weights,
                &format!("{prefix}.conv.pointwise_conv1"),
                &[HIDDEN * 2, HIDDEN, 1],
                true,
                precision,
            )?,
            taps: by_tap(&depthwise, HIDDEN, TAPS),
            bias: weights.get(&format!("{prefix}.conv.depthwise_conv.bias"), &[HIDDEN])?,
            scale,
            shift,
            project: linear(
                weights,
                &format!("{prefix}.conv.pointwise_conv2"),
                &[HIDDEN, HIDDEN, 1],
                true,
                precision,
            )?,
        },
        feed_forward2: feed_forward("feed_forward2")?,
        norm_out: Norm::load(weights, &format!("{prefix}.norm_out"))?,
    })
}

/// The relative positions for `time` frames: one row per distance from
/// `time - 1` down to `1 - time`, each a sine and a cosine per frequency.
pub(crate) fn positions(time: usize) -> Vec<f32> {
    let span = (2 * time).saturating_sub(1);
    let mut out = Vec::with_capacity(span * HIDDEN);
    let inv_freq: Vec<f32> = (0..HIDDEN / 2)
        .map(|index| 10_000f32.powf(-((2 * index) as f32 / HIDDEN as f32)))
        .collect();
    for place in 0..span {
        // Counted down from `time - 1`; the difference is exact in a float.
        let id = time as f32 - 1.0 - place as f32;
        for freq in &inv_freq {
            let angle = id * freq;
            out.push(angle.sin());
            out.push(angle.cos());
        }
    }
    out
}

/// `hidden += delta * scale`.
fn add_scaled(hidden: &mut [f32], delta: &[f32], scale: f32) {
    hidden
        .par_chunks_mut(HIDDEN)
        .zip(delta.par_chunks(HIDDEN))
        .for_each(|(hidden, delta)| {
            for (hidden, delta) in hidden.iter_mut().zip(delta) {
                *hidden = delta.mul_add(scale, *hidden);
            }
        });
}

impl FeedForward {
    fn forward(&self, hidden: &[f32], time: usize) -> Result<Vec<f32>, ModelError> {
        let normed = self.norm.forward(hidden)?;
        let mut wide = shape(self.up.forward(&normed, time))?;
        silu(&mut wide);
        shape(self.down.forward(&wide, time))
    }
}

impl Attention {
    fn forward(
        &self,
        hidden: &[f32],
        time: usize,
        positions: &[f32],
    ) -> Result<Vec<f32>, ModelError> {
        let normed = self.norm.forward(hidden)?;
        let query = shape(self.query.forward(&normed, time))?;
        let key = shape(self.key.forward(&normed, time))?;
        let value = shape(self.value.forward(&normed, time))?;
        let span = 2 * time - 1;
        let relative = shape(self.relative.forward(positions, span))?;
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let heads: Vec<Vec<f32>> = (0..HEADS)
            .into_par_iter()
            .map(|head| {
                let column = head * HEAD_DIM;
                let biased = |bias: &[f32]| -> Vec<f32> {
                    let bias = bias.get(column..column + HEAD_DIM).unwrap_or_default();
                    let mut out = Vec::with_capacity(time * HEAD_DIM);
                    for row in query.chunks(HIDDEN) {
                        let part = row.get(column..column + HEAD_DIM).unwrap_or_default();
                        out.extend(part.iter().zip(bias).map(|(q, b)| q + b));
                    }
                    out
                };
                let at = |source: &[f32], row: usize, step: usize| {
                    source
                        .get(row * HIDDEN + column + step)
                        .copied()
                        .unwrap_or_default()
                };
                // Content: each frame's query against every frame's key.
                let keys = Matrix::from_fn(HEAD_DIM, time, |step, frame| at(&key, frame, step));
                let mut scores = vec![0.0; time * time];
                product(&biased(&self.bias_u), time, &keys, &mut scores)?;
                // Position: each frame's query against every distance.
                let distances =
                    Matrix::from_fn(HEAD_DIM, span, |step, place| at(&relative, place, step));
                let mut placed = vec![0.0; time * span];
                product(&biased(&self.bias_v), time, &distances, &mut placed)?;
                // The relative shift: frame `i` looking at frame `j` reads
                // distance `time - 1 - i + j`.
                for (i, row) in scores.chunks_mut(time).enumerate() {
                    let first = i * span + time - 1 - i;
                    let shifted = placed.get(first..first + time).unwrap_or_default();
                    for (score, shifted) in row.iter_mut().zip(shifted) {
                        *score = (*score + shifted) * scale;
                    }
                }
                cutlass_ml::softmax_rows(&mut scores, time)?;
                let values = Matrix::from_fn(time, HEAD_DIM, |frame, step| at(&value, frame, step));
                let mut mixed = vec![0.0; time * HEAD_DIM];
                product(&scores, time, &values, &mut mixed)?;
                Ok(mixed)
            })
            .collect::<Result<_, cutlass_ml::MlError>>()
            .map_err(|_| ModelError::Shape)?;
        let mut merged = vec![0.0; time * HIDDEN];
        for (head, mixed) in heads.iter().enumerate() {
            for (row, part) in merged.chunks_mut(HIDDEN).zip(mixed.chunks(HEAD_DIM)) {
                if let Some(out) = row.get_mut(head * HEAD_DIM..(head + 1) * HEAD_DIM) {
                    out.copy_from_slice(part);
                }
            }
        }
        shape(self.output.forward(&merged, time))
    }
}

impl Convolution {
    fn forward(&self, hidden: &[f32], time: usize) -> Result<Vec<f32>, ModelError> {
        let normed = self.norm.forward(hidden)?;
        let wide = shape(self.expand.forward(&normed, time))?;
        // The gate: the first half of the channels times the sigmoid of the
        // second half.
        let mut gated = vec![0.0; time * HIDDEN];
        gated
            .par_chunks_mut(HIDDEN)
            .zip(wide.par_chunks(HIDDEN * 2))
            .for_each(|(out, row)| {
                let (left, right) = row.split_at(HIDDEN);
                for ((out, left), right) in out.iter_mut().zip(left).zip(right) {
                    *out = left * sigmoid(*right);
                }
            });
        let reach = self.taps.len() / 2;
        let mut mixed = vec![0.0; time * HIDDEN];
        mixed
            .par_chunks_mut(HIDDEN)
            .enumerate()
            .for_each(|(frame, out)| {
                out.copy_from_slice(&self.bias);
                for (step, tap) in self.taps.iter().enumerate() {
                    let Some(source) = (frame + step).checked_sub(reach).filter(|v| *v < time)
                    else {
                        continue;
                    };
                    let source = gated
                        .get(source * HIDDEN..(source + 1) * HIDDEN)
                        .unwrap_or_default();
                    for ((out, tap), value) in out.iter_mut().zip(tap).zip(source) {
                        *out = tap.mul_add(*value, *out);
                    }
                }
                // The folded batch norm, then SiLU.
                for ((out, scale), shift) in out.iter_mut().zip(&self.scale).zip(&self.shift) {
                    let normed = out.mul_add(*scale, *shift);
                    *out = normed / (1.0 + exp(-normed));
                }
            });
        shape(self.project.forward(&mixed, time))
    }
}

impl Block {
    fn forward(
        &self,
        hidden: &mut Vec<f32>,
        time: usize,
        positions: &[f32],
    ) -> Result<(), ModelError> {
        let delta = self.feed_forward1.forward(hidden, time)?;
        add_scaled(hidden, &delta, 0.5);
        let delta = self.attention.forward(hidden, time, positions)?;
        add_scaled(hidden, &delta, 1.0);
        let delta = self.convolution.forward(hidden, time)?;
        add_scaled(hidden, &delta, 1.0);
        let delta = self.feed_forward2.forward(hidden, time)?;
        add_scaled(hidden, &delta, 0.5);
        *hidden = self.norm_out.forward(hidden)?;
        Ok(())
    }
}
