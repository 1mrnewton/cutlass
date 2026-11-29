//! The Parakeet encoder on candle: the code Cutlass runs today, copied from
//! `crates/transcription/src/parakeet.rs` and `unified.rs` so this bench
//! stays its own workspace. Only the weight loading differs: it reads the
//! encoder's tensors from the safetensors file `speech prepare` writes.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{D, DType, Device, Tensor};
use candle_nn::{
    BatchNorm, Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, LayerNorm, Linear, Module, ModuleT,
};

use super::{Encoder, HEAD_DIM, HEADS, HIDDEN, INTERMEDIATE, MELS, SUB_CHANNELS};
use crate::BenchError;

const INPUT_SCALE: f64 = 32.0;
const NORM_EPS: f64 = 1.0e-5;

struct Subsampling {
    conv: Conv2d,
    depthwise1: Conv2d,
    pointwise1: Conv2d,
    depthwise2: Conv2d,
    pointwise2: Conv2d,
    linear: Linear,
}

struct FeedForward {
    up: Linear,
    down: Linear,
}

struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    relative: Linear,
    bias_u: Tensor,
    bias_v: Tensor,
}

struct Convolution {
    expand: Conv1d,
    depthwise: Conv1d,
    norm: BatchNorm,
    project: Conv1d,
}

struct Block {
    feed_forward1: FeedForward,
    feed_forward2: FeedForward,
    attention: Attention,
    convolution: Convolution,
    norm_feed_forward1: LayerNorm,
    norm_attention: LayerNorm,
    norm_convolution: LayerNorm,
    norm_feed_forward2: LayerNorm,
    norm_out: LayerNorm,
}

pub struct CandleEncoder {
    device: Device,
    subsampling: Subsampling,
    inv_freq: Tensor,
    blocks: Vec<Block>,
}

fn device_error(error: candle_core::Error) -> BenchError {
    BenchError::Candle(error)
}

struct Loader {
    tensors: HashMap<String, Tensor>,
}

impl Loader {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor, BenchError> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| BenchError::Shape(format!("the weights have no {name}")))?;
        if tensor.dtype() != DType::F32 || tensor.dims() != shape {
            return Err(BenchError::Shape(format!("{name} has the wrong shape")));
        }
        Ok(tensor.clone())
    }

    fn linear(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
        bias: bool,
    ) -> Result<Linear, BenchError> {
        let weight = self.tensor(&format!("{name}.weight"), &[rows, columns])?;
        let bias = if bias {
            Some(self.tensor(&format!("{name}.bias"), &[rows])?)
        } else {
            None
        };
        Ok(Linear::new(weight, bias))
    }

    fn layer_norm(&self, name: &str) -> Result<LayerNorm, BenchError> {
        let weight = self.tensor(&format!("{name}.weight"), &[HIDDEN])?;
        let bias = self.tensor(&format!("{name}.bias"), &[HIDDEN])?;
        Ok(LayerNorm::new(weight, bias, NORM_EPS))
    }

    fn conv1d(
        &self,
        name: &str,
        out: usize,
        input: usize,
        kernel: usize,
        padding: usize,
        groups: usize,
    ) -> Result<Conv1d, BenchError> {
        let weight = self.tensor(&format!("{name}.weight"), &[out, input, kernel])?;
        let bias = self.tensor(&format!("{name}.bias"), &[out])?;
        let config = Conv1dConfig {
            padding,
            stride: 1,
            dilation: 1,
            groups,
            cudnn_fwd_algo: None,
        };
        Ok(Conv1d::new(weight, Some(bias), config))
    }

    fn conv2d(
        &self,
        name: &str,
        input: usize,
        kernel: usize,
        padding: usize,
        stride: usize,
        groups: usize,
    ) -> Result<Conv2d, BenchError> {
        let weight = self.tensor(
            &format!("{name}.weight"),
            &[SUB_CHANNELS, input, kernel, kernel],
        )?;
        let bias = self.tensor(&format!("{name}.bias"), &[SUB_CHANNELS])?;
        let config = Conv2dConfig {
            padding,
            stride,
            dilation: 1,
            groups,
            cudnn_fwd_algo: None,
        };
        Ok(Conv2d::new(weight, Some(bias), config))
    }

    fn feed_forward(&self, prefix: &str) -> Result<FeedForward, BenchError> {
        Ok(FeedForward {
            up: self.linear(&format!("{prefix}.linear1"), INTERMEDIATE, HIDDEN, true)?,
            down: self.linear(&format!("{prefix}.linear2"), HIDDEN, INTERMEDIATE, true)?,
        })
    }

    fn block(&self, prefix: &str) -> Result<Block, BenchError> {
        let attention = format!("{prefix}.self_attn");
        let conv = format!("{prefix}.conv");
        let norm = format!("{conv}.batch_norm");
        Ok(Block {
            feed_forward1: self.feed_forward(&format!("{prefix}.feed_forward1"))?,
            feed_forward2: self.feed_forward(&format!("{prefix}.feed_forward2"))?,
            attention: Attention {
                query: self.linear(&format!("{attention}.linear_q"), HIDDEN, HIDDEN, true)?,
                key: self.linear(&format!("{attention}.linear_k"), HIDDEN, HIDDEN, true)?,
                value: self.linear(&format!("{attention}.linear_v"), HIDDEN, HIDDEN, true)?,
                output: self.linear(&format!("{attention}.linear_out"), HIDDEN, HIDDEN, true)?,
                relative: self.linear(&format!("{attention}.linear_pos"), HIDDEN, HIDDEN, false)?,
                bias_u: self.tensor(&format!("{attention}.pos_bias_u"), &[HEADS, HEAD_DIM])?,
                bias_v: self.tensor(&format!("{attention}.pos_bias_v"), &[HEADS, HEAD_DIM])?,
            },
            convolution: Convolution {
                expand: self.conv1d(
                    &format!("{conv}.pointwise_conv1"),
                    HIDDEN * 2,
                    HIDDEN,
                    1,
                    0,
                    1,
                )?,
                depthwise: self.conv1d(
                    &format!("{conv}.depthwise_conv"),
                    HIDDEN,
                    1,
                    9,
                    4,
                    HIDDEN,
                )?,
                norm: BatchNorm::new(
                    HIDDEN,
                    self.tensor(&format!("{norm}.running_mean"), &[HIDDEN])?,
                    self.tensor(&format!("{norm}.running_var"), &[HIDDEN])?,
                    self.tensor(&format!("{norm}.weight"), &[HIDDEN])?,
                    self.tensor(&format!("{norm}.bias"), &[HIDDEN])?,
                    NORM_EPS,
                )
                .map_err(device_error)?,
                project: self.conv1d(
                    &format!("{conv}.pointwise_conv2"),
                    HIDDEN,
                    HIDDEN,
                    1,
                    0,
                    1,
                )?,
            },
            norm_feed_forward1: self.layer_norm(&format!("{prefix}.norm_feed_forward1"))?,
            norm_attention: self.layer_norm(&format!("{prefix}.norm_self_att"))?,
            norm_convolution: self.layer_norm(&format!("{prefix}.norm_conv"))?,
            norm_feed_forward2: self.layer_norm(&format!("{prefix}.norm_feed_forward2"))?,
            norm_out: self.layer_norm(&format!("{prefix}.norm_out"))?,
        })
    }
}

impl CandleEncoder {
    pub fn load(path: &Path, layers: usize) -> Result<Self, BenchError> {
        let device = Device::Cpu;
        let tensors = candle_core::safetensors::load(path, &device).map_err(device_error)?;
        let loader = Loader { tensors };
        let subsampling = Subsampling {
            conv: loader.conv2d("encoder.pre_encode.conv.0", 1, 3, 1, 2, 1)?,
            depthwise1: loader.conv2d("encoder.pre_encode.conv.2", 1, 3, 1, 2, SUB_CHANNELS)?,
            pointwise1: loader.conv2d("encoder.pre_encode.conv.3", SUB_CHANNELS, 1, 0, 1, 1)?,
            depthwise2: loader.conv2d("encoder.pre_encode.conv.5", 1, 3, 1, 2, SUB_CHANNELS)?,
            pointwise2: loader.conv2d("encoder.pre_encode.conv.6", SUB_CHANNELS, 1, 0, 1, 1)?,
            linear: loader.linear(
                "encoder.pre_encode.out",
                HIDDEN,
                SUB_CHANNELS * (MELS / 8),
                true,
            )?,
        };
        let mut blocks = Vec::with_capacity(layers);
        for index in 0..layers {
            blocks.push(loader.block(&format!("encoder.layers.{index}"))?);
        }
        let mut values = Vec::with_capacity(HIDDEN / 2);
        for index in 0..HIDDEN / 2 {
            #[allow(clippy::cast_precision_loss)]
            let exponent = (2 * index) as f32 / HIDDEN as f32;
            values.push(10_000f32.powf(-exponent));
        }
        let inv_freq = Tensor::from_vec(values, HIDDEN / 2, &device).map_err(device_error)?;
        Ok(Self {
            device,
            subsampling,
            inv_freq,
            blocks,
        })
    }
}

impl Encoder for CandleEncoder {
    fn name(&self) -> &'static str {
        "candle"
    }

    fn encode(&mut self, mel: &[f32], frames: usize) -> Result<Vec<f32>, BenchError> {
        let mel = Tensor::from_slice(mel, (1, frames, MELS), &self.device).map_err(device_error)?;
        let mut hidden = subsample(&self.subsampling, &mel).map_err(device_error)?;
        let time = hidden.dim(1).map_err(device_error)?;
        if time == 0 {
            return Err(BenchError::Shape("the audio is too short".into()));
        }
        let positions = positions(&self.inv_freq, time).map_err(device_error)?;
        for block in &self.blocks {
            hidden = block_forward(block, &hidden, &positions).map_err(device_error)?;
        }
        hidden
            .flatten_all()
            .and_then(|hidden| hidden.to_vec1::<f32>())
            .map_err(device_error)
    }
}

type Answer = Result<Tensor, candle_core::Error>;

fn subsample(layer: &Subsampling, mel: &Tensor) -> Answer {
    let mut hidden = mel.unsqueeze(1)?;
    hidden = layer.conv.forward(&hidden)?.relu()?;
    hidden = layer.depthwise1.forward(&hidden)?;
    hidden = layer.pointwise1.forward(&hidden)?.relu()?;
    hidden = layer.depthwise2.forward(&hidden)?;
    hidden = layer.pointwise2.forward(&hidden)?.relu()?;
    let time = hidden.dim(2)?;
    let freq = hidden.dim(3)?;
    let hidden = hidden
        .transpose(1, 2)?
        .reshape((1, time, freq * SUB_CHANNELS))?;
    layer.linear.forward(&hidden)?.affine(INPUT_SCALE, 0.0)
}

fn block_forward(block: &Block, hidden: &Tensor, positions: &Tensor) -> Answer {
    let ff1 = feed_forward(&block.feed_forward1, &block.norm_feed_forward1, hidden)?;
    let hidden = scaled_add(hidden, &ff1, 0.5)?;
    let normed = block.norm_attention.forward(&hidden)?;
    let attended = attend(&block.attention, &normed, positions)?;
    let hidden = scaled_add(&hidden, &attended, 1.0)?;
    let normed = block.norm_convolution.forward(&hidden)?;
    let convolved = convolve(&block.convolution, &normed)?;
    let hidden = scaled_add(&hidden, &convolved, 1.0)?;
    let ff2 = feed_forward(&block.feed_forward2, &block.norm_feed_forward2, &hidden)?;
    let hidden = scaled_add(&hidden, &ff2, 0.5)?;
    block.norm_out.forward(&hidden)
}

fn feed_forward(layer: &FeedForward, norm: &LayerNorm, hidden: &Tensor) -> Answer {
    let hidden = norm.forward(hidden)?;
    let hidden = layer.up.forward(&hidden)?.silu()?;
    layer.down.forward(&hidden)
}

fn scaled_add(residual: &Tensor, delta: &Tensor, scale: f64) -> Answer {
    residual.broadcast_add(&delta.affine(scale, 0.0)?)
}

fn attend(layer: &Attention, hidden: &Tensor, positions: &Tensor) -> Answer {
    let (batch, time, _) = hidden.dims3()?;
    let query = split_heads(&layer.query.forward(hidden)?)?;
    let key = split_heads(&layer.key.forward(hidden)?)?;
    let value = split_heads(&layer.value.forward(hidden)?)?;
    let bias_u = layer.bias_u.reshape((1, HEADS, 1, HEAD_DIM))?;
    let bias_v = layer.bias_v.reshape((1, HEADS, 1, HEAD_DIM))?;
    let query_u = query.broadcast_add(&bias_u)?;
    let query_v = query.broadcast_add(&bias_v)?;
    let relative = layer
        .relative
        .forward(positions)?
        .reshape((batch, (), HEADS, HEAD_DIM))?
        .permute((0, 2, 3, 1))?;
    let shift = rel_shift(&query_v.matmul(&relative)?)?.narrow(3, 0, time)?;
    #[allow(clippy::cast_precision_loss)]
    let scale = (HEAD_DIM as f64).sqrt().recip();
    let shift = shift.affine(scale, 0.0)?;
    let content = query_u.matmul(&key.transpose(2, 3)?)?.affine(scale, 0.0)?;
    let scores = content.broadcast_add(&shift)?;
    let weights = candle_nn::ops::softmax(&scores, D::Minus1)?;
    let mixed = weights
        .matmul(&value)?
        .transpose(1, 2)?
        .reshape((batch, time, HIDDEN))?;
    layer.output.forward(&mixed)
}

fn split_heads(states: &Tensor) -> Answer {
    let (batch, time, _) = states.dims3()?;
    states
        .reshape((batch, time, HEADS, HEAD_DIM))?
        .transpose(1, 2)
}

/// Shaw relative shift. Pad one column, then drop the wrapped row.
fn rel_shift(scores: &Tensor) -> Answer {
    let (batch, heads, queries, positions) = scores.dims4()?;
    let zero = Tensor::zeros((batch, heads, queries, 1), scores.dtype(), scores.device())?;
    Tensor::cat(&[&zero, scores], 3)?
        .reshape((batch, heads, positions + 1, queries))?
        .narrow(2, 1, positions)?
        .reshape((batch, heads, queries, positions))
}

fn convolve(layer: &Convolution, hidden: &Tensor) -> Answer {
    let hidden = hidden.transpose(1, 2)?;
    let hidden = layer.expand.forward(&hidden)?;
    let half = hidden.dim(1)? / 2;
    let gate = candle_nn::ops::sigmoid(&hidden.narrow(1, half, half)?)?;
    let hidden = hidden.narrow(1, 0, half)?.broadcast_mul(&gate)?;
    let hidden = layer.depthwise.forward(&hidden)?;
    let hidden = layer.norm.forward_t(&hidden, false)?.silu()?;
    layer.project.forward(&hidden)?.transpose(1, 2)
}

fn positions(inv_freq: &Tensor, time: usize) -> Answer {
    let mut ids = Vec::with_capacity(time * 2 - 1);
    #[allow(clippy::cast_possible_wrap)]
    let mut id = time as i64 - 1;
    #[allow(clippy::cast_possible_wrap)]
    let end = -(time as i64);
    while id > end {
        #[allow(clippy::cast_precision_loss)]
        ids.push(id as f32);
        id -= 1;
    }
    let ids = Tensor::from_vec(ids, (time * 2 - 1, 1), inv_freq.device())?;
    let freqs = ids.broadcast_mul(&inv_freq.reshape((1, HIDDEN / 2))?)?;
    let sin = freqs.sin()?.unsqueeze(2)?;
    let cos = freqs.cos()?.unsqueeze(2)?;
    Tensor::cat(&[&sin, &cos], 2)?.reshape((1, time * 2 - 1, HIDDEN))
}
