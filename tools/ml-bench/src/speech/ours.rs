//! The Parakeet encoder on the spike's own kernels.
//!
//! The same graph as `crates/transcription/src/parakeet.rs`: three
//! stride-two convolutions that turn 128 mel bins at 10 ms into 1024 values
//! at 80 ms, then 24 FastConformer blocks. Values are kept with the channel
//! last, so a 1-by-1 convolution is a matrix multiply over rows.

use rayon::prelude::*;

use super::kernels::{self, PackedB};
use super::kernels8::{self, PackedB8};
use super::{
    Encoder, HEAD_DIM, HEADS, HIDDEN, INPUT_SCALE, INTERMEDIATE, MELS, NORM_EPS, SUB_CHANNELS,
    Weights,
};
use crate::BenchError;

/// A layer's weight, packed as 32-bit floats or as bytes.
enum Packed {
    Float(PackedB),
    Byte(PackedB8),
}

struct Linear {
    weight: Packed,
    bias: Option<Vec<f32>>,
}

impl Linear {
    fn load(
        weights: &Weights,
        name: &str,
        out: usize,
        input: usize,
        shape: &[usize],
        bias: bool,
    ) -> Result<Self, BenchError> {
        let weight = weights.get(&format!("{name}.weight"), shape)?;
        let bias = if bias {
            Some(weights.get(&format!("{name}.bias"), &[out])?)
        } else {
            None
        };
        let weight = if weights.bytes() {
            Packed::Byte(PackedB8::from_weight(&weight, out, input))
        } else {
            Packed::Float(PackedB::from_weight(&weight, out, input))
        };
        Ok(Self { weight, bias })
    }

    /// The layer over `rows` rows of `input`.
    fn forward(&self, input: &[f32], rows: usize) -> Vec<f32> {
        let width = match &self.weight {
            Packed::Float(weight) => weight.columns(),
            Packed::Byte(weight) => weight.columns(),
        };
        let columns = input.len().checked_div(rows).unwrap_or_default();
        let mut out = match &self.bias {
            Some(bias) => bias.repeat(rows),
            None => vec![0.0; rows * width],
        };
        match &self.weight {
            Packed::Float(weight) => kernels::multiply_par(input, rows, columns, weight, &mut out),
            Packed::Byte(weight) => kernels8::multiply_par(input, rows, columns, weight, &mut out),
        }
        out
    }
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(weights: &Weights, name: &str) -> Result<Self, BenchError> {
        Ok(Self {
            weight: weights.get(&format!("{name}.weight"), &[HIDDEN])?,
            bias: weights.get(&format!("{name}.bias"), &[HIDDEN])?,
        })
    }

    fn forward(&self, input: &[f32]) -> Vec<f32> {
        kernels::layer_norm(input, HIDDEN, &self.weight, &self.bias, NORM_EPS)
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

/// A convolution along time with one filter per channel. `taps[j]` holds
/// every channel's weight for step `j`.
struct Depthwise {
    taps: Vec<Vec<f32>>,
    bias: Vec<f32>,
}

struct Convolution {
    norm: Norm,
    expand: Linear,
    depthwise: Depthwise,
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

/// A 3-by-3 convolution with one filter per channel. `taps[dy * 3 + dx]`
/// holds every channel's weight for that step.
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

pub struct Ours {
    name: &'static str,
    subsampling: Subsampling,
    blocks: Vec<Block>,
}

/// Rearranges a weight of `channels` filters, each `taps` long, into one
/// row per tap.
fn by_tap(weight: &[f32], channels: usize, taps: usize) -> Vec<Vec<f32>> {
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
    fn load(weights: &Weights, name: &str) -> Result<Self, BenchError> {
        let weight = weights.get(&format!("{name}.weight"), &[SUB_CHANNELS, 1, 3, 3])?;
        Ok(Self {
            taps: by_tap(&weight, SUB_CHANNELS, 9),
            bias: weights.get(&format!("{name}.bias"), &[SUB_CHANNELS])?,
        })
    }

    /// Stride two, padding one, over `height` by `width` positions of
    /// `channels` values (one for the first layer, which spreads its single
    /// input over every output channel). Answers the new height and width.
    fn forward(
        &self,
        input: &[f32],
        height: usize,
        width: usize,
        channels: usize,
        relu: bool,
    ) -> (Vec<f32>, usize, usize) {
        let out_height = height.div_ceil(2);
        let out_width = width.div_ceil(2);
        let mut out = vec![0.0; out_height * out_width * SUB_CHANNELS];
        out.par_chunks_mut(out_width * SUB_CHANNELS)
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
                    if relu {
                        for value in cell.iter_mut() {
                            *value = value.max(0.0);
                        }
                    }
                }
            });
        (out, out_height, out_width)
    }
}

impl Ours {
    pub fn load(weights: &Weights, layers: usize) -> Result<Self, BenchError> {
        let point = |name: &str| {
            Linear::load(
                weights,
                name,
                SUB_CHANNELS,
                SUB_CHANNELS,
                &[SUB_CHANNELS, SUB_CHANNELS, 1, 1],
                true,
            )
        };
        let flat = SUB_CHANNELS * (MELS / 8);
        let subsampling = Subsampling {
            first: Depthwise2d::load(weights, "encoder.pre_encode.conv.0")?,
            depthwise1: Depthwise2d::load(weights, "encoder.pre_encode.conv.2")?,
            pointwise1: point("encoder.pre_encode.conv.3")?,
            depthwise2: Depthwise2d::load(weights, "encoder.pre_encode.conv.5")?,
            pointwise2: point("encoder.pre_encode.conv.6")?,
            linear: Linear::load(
                weights,
                "encoder.pre_encode.out",
                HIDDEN,
                flat,
                &[HIDDEN, flat],
                true,
            )?,
        };
        let mut blocks = Vec::with_capacity(layers);
        for index in 0..layers {
            blocks.push(load_block(weights, &format!("encoder.layers.{index}"))?);
        }
        Ok(Self {
            name: if weights.bytes() { "ours8" } else { "ours" },
            subsampling,
            blocks,
        })
    }

    fn subsample(&self, mel: &[f32], frames: usize) -> (Vec<f32>, usize) {
        let layer = &self.subsampling;
        let (hidden, height, width) = layer.first.forward(mel, frames, MELS, 1, true);
        let (hidden, height, width) =
            layer
                .depthwise1
                .forward(&hidden, height, width, SUB_CHANNELS, false);
        let mut hidden = layer.pointwise1.forward(&hidden, height * width);
        kernels::relu(&mut hidden);
        let (hidden, height, width) =
            layer
                .depthwise2
                .forward(&hidden, height, width, SUB_CHANNELS, false);
        let mut hidden = layer.pointwise2.forward(&hidden, height * width);
        kernels::relu(&mut hidden);
        // The linear layer's columns are channel-major, frequency-minor.
        let mut flat = vec![0.0; hidden.len()];
        flat.par_chunks_mut(width * SUB_CHANNELS)
            .zip(hidden.par_chunks(width * SUB_CHANNELS))
            .for_each(|(flat, row)| {
                for (frequency, cell) in row.chunks(SUB_CHANNELS).enumerate() {
                    for (channel, value) in cell.iter().enumerate() {
                        if let Some(out) = flat.get_mut(channel * width + frequency) {
                            *out = *value;
                        }
                    }
                }
            });
        let mut hidden = layer.linear.forward(&flat, height);
        for value in &mut hidden {
            *value *= INPUT_SCALE;
        }
        (hidden, height)
    }
}

impl Encoder for Ours {
    fn name(&self) -> &'static str {
        self.name
    }

    fn encode(&mut self, mel: &[f32], frames: usize) -> Result<Vec<f32>, BenchError> {
        let (mut hidden, time) = self.subsample(mel, frames);
        if time == 0 {
            return Err(BenchError::Shape("the audio is too short".into()));
        }
        let positions = super::positions(time);
        for block in &self.blocks {
            block.forward(&mut hidden, time, &positions);
        }
        Ok(hidden)
    }
}

fn load_block(weights: &Weights, prefix: &str) -> Result<Block, BenchError> {
    let square = |name: &str, bias: bool| {
        Linear::load(
            weights,
            &format!("{prefix}.{name}"),
            HIDDEN,
            HIDDEN,
            &[HIDDEN, HIDDEN],
            bias,
        )
    };
    let feed_forward = |name: &str| -> Result<FeedForward, BenchError> {
        Ok(FeedForward {
            norm: Norm::load(weights, &format!("{prefix}.norm_{name}"))?,
            up: Linear::load(
                weights,
                &format!("{prefix}.{name}.linear1"),
                INTERMEDIATE,
                HIDDEN,
                &[INTERMEDIATE, HIDDEN],
                true,
            )?,
            down: Linear::load(
                weights,
                &format!("{prefix}.{name}.linear2"),
                HIDDEN,
                INTERMEDIATE,
                &[HIDDEN, INTERMEDIATE],
                true,
            )?,
        })
    };
    let depthwise = weights.get(
        &format!("{prefix}.conv.depthwise_conv.weight"),
        &[HIDDEN, 1, 9],
    )?;
    let norm = format!("{prefix}.conv.batch_norm");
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
    Ok(Block {
        feed_forward1: feed_forward("feed_forward1")?,
        attention: Attention {
            norm: Norm::load(weights, &format!("{prefix}.norm_self_att"))?,
            query: square("self_attn.linear_q", true)?,
            key: square("self_attn.linear_k", true)?,
            value: square("self_attn.linear_v", true)?,
            relative: square("self_attn.linear_pos", false)?,
            output: square("self_attn.linear_out", true)?,
            bias_u: weights.get(
                &format!("{prefix}.self_attn.pos_bias_u"),
                &[HEADS, HEAD_DIM],
            )?,
            bias_v: weights.get(
                &format!("{prefix}.self_attn.pos_bias_v"),
                &[HEADS, HEAD_DIM],
            )?,
        },
        convolution: Convolution {
            norm: Norm::load(weights, &format!("{prefix}.norm_conv"))?,
            expand: Linear::load(
                weights,
                &format!("{prefix}.conv.pointwise_conv1"),
                HIDDEN * 2,
                HIDDEN,
                &[HIDDEN * 2, HIDDEN, 1],
                true,
            )?,
            depthwise: Depthwise {
                taps: by_tap(&depthwise, HIDDEN, 9),
                bias: weights.get(&format!("{prefix}.conv.depthwise_conv.bias"), &[HIDDEN])?,
            },
            scale,
            shift,
            project: Linear::load(
                weights,
                &format!("{prefix}.conv.pointwise_conv2"),
                HIDDEN,
                HIDDEN,
                &[HIDDEN, HIDDEN, 1],
                true,
            )?,
        },
        feed_forward2: feed_forward("feed_forward2")?,
        norm_out: Norm::load(weights, &format!("{prefix}.norm_out"))?,
    })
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
    fn forward(&self, hidden: &[f32], time: usize) -> Vec<f32> {
        let normed = self.norm.forward(hidden);
        let mut wide = self.up.forward(&normed, time);
        kernels::silu(&mut wide);
        self.down.forward(&wide, time)
    }
}

impl Attention {
    fn forward(&self, hidden: &[f32], time: usize, positions: &[f32]) -> Vec<f32> {
        let normed = self.norm.forward(hidden);
        let query = self.query.forward(&normed, time);
        let key = self.key.forward(&normed, time);
        let value = self.value.forward(&normed, time);
        let span = 2 * time - 1;
        let relative = self.relative.forward(positions, span);
        #[allow(clippy::cast_precision_loss)]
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
                let keys = PackedB::from_fn(HEAD_DIM, time, |step, frame| at(&key, frame, step));
                let mut scores = vec![0.0; time * time];
                kernels::multiply(&biased(&self.bias_u), time, HEAD_DIM, &keys, &mut scores);
                // Position: each frame's query against every distance.
                let distances =
                    PackedB::from_fn(HEAD_DIM, span, |step, place| at(&relative, place, step));
                let mut placed = vec![0.0; time * span];
                kernels::multiply(
                    &biased(&self.bias_v),
                    time,
                    HEAD_DIM,
                    &distances,
                    &mut placed,
                );
                // The relative shift: frame `i` looking at frame `j` reads
                // distance `time - 1 - i + j`.
                for (i, row) in scores.chunks_mut(time).enumerate() {
                    let first = i * span + time - 1 - i;
                    let shifted = placed.get(first..first + time).unwrap_or_default();
                    for (score, shifted) in row.iter_mut().zip(shifted) {
                        *score = (*score + shifted) * scale;
                    }
                }
                kernels::softmax_rows(&mut scores, time);
                let values =
                    PackedB::from_fn(time, HEAD_DIM, |frame, step| at(&value, frame, step));
                let mut mixed = vec![0.0; time * HEAD_DIM];
                kernels::multiply(&scores, time, time, &values, &mut mixed);
                mixed
            })
            .collect();
        let mut merged = vec![0.0; time * HIDDEN];
        for (head, mixed) in heads.iter().enumerate() {
            for (row, part) in merged.chunks_mut(HIDDEN).zip(mixed.chunks(HEAD_DIM)) {
                if let Some(out) = row.get_mut(head * HEAD_DIM..(head + 1) * HEAD_DIM) {
                    out.copy_from_slice(part);
                }
            }
        }
        self.output.forward(&merged, time)
    }
}

impl Convolution {
    fn forward(&self, hidden: &[f32], time: usize) -> Vec<f32> {
        let normed = self.norm.forward(hidden);
        let wide = self.expand.forward(&normed, time);
        // The gate: the first half of the channels times the sigmoid of the
        // second half.
        let mut gated = vec![0.0; time * HIDDEN];
        gated
            .par_chunks_mut(HIDDEN)
            .zip(wide.par_chunks(HIDDEN * 2))
            .for_each(|(out, row)| {
                let (left, right) = row.split_at(HIDDEN);
                for ((out, left), right) in out.iter_mut().zip(left).zip(right) {
                    *out = left * kernels::sigmoid(*right);
                }
            });
        let taps = &self.depthwise.taps;
        let reach = taps.len() / 2;
        let mut mixed = vec![0.0; time * HIDDEN];
        mixed
            .par_chunks_mut(HIDDEN)
            .enumerate()
            .for_each(|(frame, out)| {
                out.copy_from_slice(&self.depthwise.bias);
                for (step, tap) in taps.iter().enumerate() {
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
                for ((out, scale), shift) in out.iter_mut().zip(&self.scale).zip(&self.shift) {
                    let normed = out.mul_add(*scale, *shift);
                    *out = normed / (1.0 + kernels::exp(-normed));
                }
            });
        self.project.forward(&mixed, time)
    }
}

impl Block {
    fn forward(&self, hidden: &mut Vec<f32>, time: usize, positions: &[f32]) {
        let delta = self.feed_forward1.forward(hidden, time);
        add_scaled(hidden, &delta, 0.5);
        let delta = self.attention.forward(hidden, time, positions);
        add_scaled(hidden, &delta, 1.0);
        let delta = self.convolution.forward(hidden, time);
        add_scaled(hidden, &delta, 1.0);
        let delta = self.feed_forward2.forward(hidden, time);
        add_scaled(hidden, &delta, 0.5);
        *hidden = self.norm_out.forward(hidden);
    }
}
