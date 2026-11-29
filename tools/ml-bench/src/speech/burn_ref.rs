//! The Parakeet encoder on burn's CPU backend (`flex`): the same graph as
//! the candle one, written with burn's tensor operations.

use burn::tensor::activation::{relu, sigmoid, silu, softmax};
use burn::tensor::module::{conv1d, conv2d, linear};
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Tensor, TensorData};

use super::{
    Encoder, HEAD_DIM, HEADS, HIDDEN, INPUT_SCALE, INTERMEDIATE, MELS, NORM_EPS, SUB_CHANNELS,
    Weights,
};
use crate::BenchError;

/// A linear layer; burn keeps the weight as inputs by outputs.
struct Linear {
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
}

impl Linear {
    fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        linear(input, self.weight.clone(), self.bias.clone())
    }
}

struct Norm {
    weight: Tensor<3>,
    bias: Tensor<3>,
}

impl Norm {
    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let (variance, mean) = input.clone().var_mean_bias(2);
        (input - mean) / (variance + NORM_EPS).sqrt() * self.weight.clone() + self.bias.clone()
    }
}

struct Conv2 {
    weight: Tensor<4>,
    bias: Tensor<1>,
    options: ConvOptions<2>,
}

impl Conv2 {
    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        conv2d(
            input,
            self.weight.clone(),
            Some(self.bias.clone()),
            self.options.clone(),
        )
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
    bias_u: Tensor<4>,
    bias_v: Tensor<4>,
}

struct Convolution {
    norm: Norm,
    expand: Linear,
    depthwise: Tensor<3>,
    depthwise_bias: Tensor<1>,
    /// Batch norm folded to a scale and a shift per channel.
    scale: Tensor<3>,
    shift: Tensor<3>,
    project: Linear,
}

struct Block {
    feed_forward1: FeedForward,
    attention: Attention,
    convolution: Convolution,
    feed_forward2: FeedForward,
    norm_out: Norm,
}

pub struct BurnEncoder {
    device: Device,
    conv: Conv2,
    depthwise1: Conv2,
    pointwise1: Conv2,
    depthwise2: Conv2,
    pointwise2: Conv2,
    linear: Linear,
    blocks: Vec<Block>,
}

struct Loader<'a> {
    weights: &'a Weights,
    device: Device,
}

impl Loader<'_> {
    fn tensor<const D: usize>(
        &self,
        name: &str,
        shape: [usize; D],
    ) -> Result<Tensor<D>, BenchError> {
        let values = self.weights.get(name, &shape)?;
        Ok(Tensor::from_data(
            TensorData::new(values, shape),
            &self.device,
        ))
    }

    /// A weight stored as outputs by inputs (with any trailing ones in
    /// `shape`), turned the way burn's linear wants it.
    fn linear(
        &self,
        name: &str,
        out: usize,
        input: usize,
        shape: &[usize],
        bias: bool,
    ) -> Result<Linear, BenchError> {
        let values = self.weights.get(&format!("{name}.weight"), shape)?;
        let mut turned = vec![0.0; values.len()];
        for (row, source) in values.chunks(input).enumerate() {
            for (column, value) in source.iter().enumerate() {
                if let Some(slot) = turned.get_mut(column * out + row) {
                    *slot = *value;
                }
            }
        }
        let bias = if bias {
            Some(self.tensor(&format!("{name}.bias"), [out])?)
        } else {
            None
        };
        Ok(Linear {
            weight: Tensor::from_data(TensorData::new(turned, [input, out]), &self.device),
            bias,
        })
    }

    fn norm(&self, name: &str) -> Result<Norm, BenchError> {
        Ok(Norm {
            weight: self
                .tensor(&format!("{name}.weight"), [HIDDEN])?
                .reshape([1, 1, HIDDEN]),
            bias: self
                .tensor(&format!("{name}.bias"), [HIDDEN])?
                .reshape([1, 1, HIDDEN]),
        })
    }

    fn conv2(
        &self,
        name: &str,
        input: usize,
        kernel: usize,
        stride: usize,
        groups: usize,
    ) -> Result<Conv2, BenchError> {
        Ok(Conv2 {
            weight: self.tensor(
                &format!("{name}.weight"),
                [SUB_CHANNELS, input, kernel, kernel],
            )?,
            bias: self.tensor(&format!("{name}.bias"), [SUB_CHANNELS])?,
            options: ConvOptions::new([stride; 2], [kernel / 2; 2], [1; 2], groups),
        })
    }

    fn feed_forward(&self, prefix: &str, name: &str) -> Result<FeedForward, BenchError> {
        Ok(FeedForward {
            norm: self.norm(&format!("{prefix}.norm_{name}"))?,
            up: self.linear(
                &format!("{prefix}.{name}.linear1"),
                INTERMEDIATE,
                HIDDEN,
                &[INTERMEDIATE, HIDDEN],
                true,
            )?,
            down: self.linear(
                &format!("{prefix}.{name}.linear2"),
                HIDDEN,
                INTERMEDIATE,
                &[HIDDEN, INTERMEDIATE],
                true,
            )?,
        })
    }

    fn block(&self, prefix: &str) -> Result<Block, BenchError> {
        let square = |name: &str, bias: bool| {
            self.linear(
                &format!("{prefix}.self_attn.{name}"),
                HIDDEN,
                HIDDEN,
                &[HIDDEN, HIDDEN],
                bias,
            )
        };
        let norm = format!("{prefix}.conv.batch_norm");
        let mean = self
            .weights
            .get(&format!("{norm}.running_mean"), &[HIDDEN])?;
        let variance = self
            .weights
            .get(&format!("{norm}.running_var"), &[HIDDEN])?;
        let gain = self.weights.get(&format!("{norm}.weight"), &[HIDDEN])?;
        let offset = self.weights.get(&format!("{norm}.bias"), &[HIDDEN])?;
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
        let per_channel = |values: Vec<f32>| {
            Tensor::from_data(TensorData::new(values, [1, HIDDEN, 1]), &self.device)
        };
        Ok(Block {
            feed_forward1: self.feed_forward(prefix, "feed_forward1")?,
            attention: Attention {
                norm: self.norm(&format!("{prefix}.norm_self_att"))?,
                query: square("linear_q", true)?,
                key: square("linear_k", true)?,
                value: square("linear_v", true)?,
                relative: square("linear_pos", false)?,
                output: square("linear_out", true)?,
                bias_u: self
                    .tensor(&format!("{prefix}.self_attn.pos_bias_u"), [HEADS, HEAD_DIM])?
                    .reshape([1, HEADS, 1, HEAD_DIM]),
                bias_v: self
                    .tensor(&format!("{prefix}.self_attn.pos_bias_v"), [HEADS, HEAD_DIM])?
                    .reshape([1, HEADS, 1, HEAD_DIM]),
            },
            convolution: Convolution {
                norm: self.norm(&format!("{prefix}.norm_conv"))?,
                expand: self.linear(
                    &format!("{prefix}.conv.pointwise_conv1"),
                    HIDDEN * 2,
                    HIDDEN,
                    &[HIDDEN * 2, HIDDEN, 1],
                    true,
                )?,
                depthwise: self.tensor(
                    &format!("{prefix}.conv.depthwise_conv.weight"),
                    [HIDDEN, 1, 9],
                )?,
                depthwise_bias: self
                    .tensor(&format!("{prefix}.conv.depthwise_conv.bias"), [HIDDEN])?,
                scale: per_channel(scale),
                shift: per_channel(shift),
                project: self.linear(
                    &format!("{prefix}.conv.pointwise_conv2"),
                    HIDDEN,
                    HIDDEN,
                    &[HIDDEN, HIDDEN, 1],
                    true,
                )?,
            },
            feed_forward2: self.feed_forward(prefix, "feed_forward2")?,
            norm_out: self.norm(&format!("{prefix}.norm_out"))?,
        })
    }
}

impl BurnEncoder {
    pub fn load(weights: &Weights, layers: usize) -> Result<Self, BenchError> {
        let device = Device::flex();
        let loader = Loader {
            weights,
            device: device.clone(),
        };
        let flat = SUB_CHANNELS * (MELS / 8);
        let mut blocks = Vec::with_capacity(layers);
        for index in 0..layers {
            blocks.push(loader.block(&format!("encoder.layers.{index}"))?);
        }
        Ok(Self {
            conv: loader.conv2("encoder.pre_encode.conv.0", 1, 3, 2, 1)?,
            depthwise1: loader.conv2("encoder.pre_encode.conv.2", 1, 3, 2, SUB_CHANNELS)?,
            pointwise1: loader.conv2("encoder.pre_encode.conv.3", SUB_CHANNELS, 1, 1, 1)?,
            depthwise2: loader.conv2("encoder.pre_encode.conv.5", 1, 3, 2, SUB_CHANNELS)?,
            pointwise2: loader.conv2("encoder.pre_encode.conv.6", SUB_CHANNELS, 1, 1, 1)?,
            linear: loader.linear(
                "encoder.pre_encode.out",
                HIDDEN,
                flat,
                &[HIDDEN, flat],
                true,
            )?,
            blocks,
            device,
        })
    }
}

impl Encoder for BurnEncoder {
    fn name(&self) -> &'static str {
        "burn"
    }

    fn encode(&mut self, mel: &[f32], frames: usize) -> Result<Vec<f32>, BenchError> {
        let mel = Tensor::<4>::from_data(
            TensorData::new(mel.to_vec(), [1, 1, frames, MELS]),
            &self.device,
        );
        let hidden = relu(self.conv.forward(mel));
        let hidden = relu(self.pointwise1.forward(self.depthwise1.forward(hidden)));
        let hidden = relu(self.pointwise2.forward(self.depthwise2.forward(hidden)));
        let [_, _, time, freq] = hidden.dims();
        if time == 0 {
            return Err(BenchError::Shape("the audio is too short".into()));
        }
        let hidden = hidden
            .swap_dims(1, 2)
            .reshape([1, time, freq * SUB_CHANNELS]);
        let mut hidden = self.linear.forward(hidden).mul_scalar(INPUT_SCALE);
        let span = 2 * time - 1;
        let positions = Tensor::<3>::from_data(
            TensorData::new(super::positions(time), [1, span, HIDDEN]),
            &self.device,
        );
        for block in &self.blocks {
            hidden = block.forward(hidden, time, &positions);
        }
        hidden
            .try_into_data()
            .map_err(|error| BenchError::Shape(format!("burn: {error:?}")))?
            .try_to_vec::<f32>()
            .map_err(|error| BenchError::Shape(format!("burn: {error:?}")))
    }
}

impl FeedForward {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.down
            .forward(silu(self.up.forward(self.norm.forward(hidden))))
    }
}

impl Attention {
    fn forward(&self, hidden: Tensor<3>, time: usize, positions: &Tensor<3>) -> Tensor<3> {
        let span = 2 * time - 1;
        let normed = self.norm.forward(hidden);
        let heads = |states: Tensor<3>| states.reshape([1, time, HEADS, HEAD_DIM]).swap_dims(1, 2);
        let query = heads(self.query.forward(normed.clone()));
        let key = heads(self.key.forward(normed.clone()));
        let value = heads(self.value.forward(normed));
        let relative = self
            .relative
            .forward(positions.clone())
            .reshape([1, span, HEADS, HEAD_DIM])
            .permute([0, 2, 3, 1]);
        let placed = (query.clone() + self.bias_v.clone()).matmul(relative);
        // Shaw relative shift: pad one column, then drop the wrapped row.
        let zero = Tensor::<4>::zeros([1, HEADS, time, 1], &placed.device());
        let shifted = Tensor::cat(vec![zero, placed], 3)
            .reshape([1, HEADS, span + 1, time])
            .narrow(2, 1, span)
            .reshape([1, HEADS, time, span])
            .narrow(3, 0, time);
        #[allow(clippy::cast_precision_loss)]
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let content = (query + self.bias_u.clone()).matmul(key.swap_dims(2, 3));
        let weights = softmax((content + shifted).mul_scalar(scale), 3);
        let mixed = weights
            .matmul(value)
            .swap_dims(1, 2)
            .reshape([1, time, HIDDEN]);
        self.output.forward(mixed)
    }
}

impl Convolution {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let wide = self.expand.forward(self.norm.forward(hidden));
        let gate = sigmoid(wide.clone().narrow(2, HIDDEN, HIDDEN));
        let gated = (wide.narrow(2, 0, HIDDEN) * gate).swap_dims(1, 2);
        let mixed = conv1d(
            gated,
            self.depthwise.clone(),
            Some(self.depthwise_bias.clone()),
            ConvOptions::new([1], [4], [1], HIDDEN),
        );
        let normed = silu(mixed * self.scale.clone() + self.shift.clone());
        self.project.forward(normed.swap_dims(1, 2))
    }
}

impl Block {
    fn forward(&self, hidden: Tensor<3>, time: usize, positions: &Tensor<3>) -> Tensor<3> {
        let hidden = hidden.clone() + self.feed_forward1.forward(hidden).mul_scalar(0.5);
        let hidden = hidden.clone() + self.attention.forward(hidden, time, positions);
        let hidden = hidden.clone() + self.convolution.forward(hidden);
        let hidden = hidden.clone() + self.feed_forward2.forward(hidden).mul_scalar(0.5);
        self.norm_out.forward(hidden)
    }
}
