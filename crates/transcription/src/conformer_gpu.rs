//! The FastConformer encoder's 24 blocks on the GPU, through
//! `cutlass-ml-gpu`.
//!
//! The subsampling in front of them is small and stays on the CPU (the
//! same [`Front`] the CPU encoder uses); its rows go up once, every block
//! runs in one submission with the values kept on the GPU, and the last
//! block's rows come back once. The weights that meet the input through a
//! matrix multiply are in bytes with a scale per output, read from the
//! packed file as they are stored, or turned to bytes from the archive's
//! floats; everything else is in floats. The inputs stay in floats, so the
//! only rounding is the weights'.

use cutlass_ml::{Precision, Quantized};
use cutlass_ml_gpu::{Epilogue, Gpu, Linear, Product, Strided, Tensor};

use crate::ModelError;
use crate::conformer::{
    Front, HEAD_DIM, HEADS, HIDDEN, INTERMEDIATE, LAYERS, Layout, NORM_EPS, TAPS, Tensors, by_tap,
    folded_norm, positions,
};

fn gpu<T>(result: Result<T, cutlass_ml_gpu::GpuError>) -> Result<T, ModelError> {
    result.map_err(|error| match error {
        cutlass_ml_gpu::GpuError::Shape => ModelError::Shape,
        cutlass_ml_gpu::GpuError::NoDevice(_) | cutlass_ml_gpu::GpuError::Lost(_) => {
            ModelError::Gpu
        }
    })
}

/// A weight as bytes: as the source keeps it, or turned to bytes.
fn quantized(weights: &dyn Tensors, name: &str, dims: &[usize]) -> Result<Quantized, ModelError> {
    let weight = format!("{name}.weight");
    if let Some(stored) = weights.quantized(&weight, dims)? {
        return Ok(stored);
    }
    let (Some(outputs), Some(inputs)) = (dims.first(), dims.get(1)) else {
        return Err(ModelError::Shape);
    };
    let floats = weights.get(&weight, dims)?;
    Quantized::of(&floats, *outputs, *inputs).map_err(|_| ModelError::Shape)
}

fn linear(
    device: &Gpu,
    weights: &dyn Tensors,
    name: &str,
    dims: &[usize],
    bias: bool,
) -> Result<Linear, ModelError> {
    let stored = quantized(weights, name, dims)?;
    let bias = if bias {
        Some(weights.get(&format!("{name}.bias"), &[stored.outputs()])?)
    } else {
        None
    };
    gpu(device.linear(&stored, bias.as_deref()))
}

fn floats(device: &Gpu, values: &[f32]) -> Result<Tensor, ModelError> {
    gpu(device.upload(values))
}

struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn load(device: &Gpu, weights: &dyn Tensors, name: &str) -> Result<Self, ModelError> {
        Ok(Self {
            weight: floats(device, &weights.get(&format!("{name}.weight"), &[HIDDEN])?)?,
            bias: floats(device, &weights.get(&format!("{name}.bias"), &[HIDDEN])?)?,
        })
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
    bias_u: Tensor,
    bias_v: Tensor,
}

struct Convolution {
    norm: Norm,
    expand: Linear,
    /// Step `s`'s weight for channel `c` at `s * HIDDEN + c`.
    taps: Tensor,
    bias: Tensor,
    scale: Tensor,
    shift: Tensor,
    project: Linear,
}

struct Block {
    feed_forward1: FeedForward,
    attention: Attention,
    convolution: Convolution,
    feed_forward2: FeedForward,
    norm_out: Norm,
}

/// The encoder with its blocks on the GPU.
pub(crate) struct GpuConformer {
    device: Gpu,
    front: Front,
    blocks: Vec<Block>,
}

/// The values one pass works in, for `time` rows.
struct Work {
    hidden: Tensor,
    spare: Tensor,
    normed: Tensor,
    wide: Tensor,
    doubled: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    query_u: Tensor,
    query_v: Tensor,
    positions: Tensor,
    relative: Tensor,
    scores: Tensor,
    placed: Tensor,
    mixed: Tensor,
    gated: Tensor,
}

impl Work {
    fn new(device: &Gpu, rows: &[f32], time: usize) -> Result<Self, ModelError> {
        let span = 2 * time - 1;
        let zeros = |len: usize| gpu(device.zeros(len));
        Ok(Self {
            hidden: floats(device, rows)?,
            spare: zeros(time * HIDDEN)?,
            normed: zeros(time * HIDDEN)?,
            wide: zeros(time * INTERMEDIATE)?,
            doubled: zeros(time * 2 * HIDDEN)?,
            query: zeros(time * HIDDEN)?,
            key: zeros(time * HIDDEN)?,
            value: zeros(time * HIDDEN)?,
            query_u: zeros(time * HIDDEN)?,
            query_v: zeros(time * HIDDEN)?,
            positions: floats(device, &positions(time))?,
            relative: zeros(span * HIDDEN)?,
            scores: zeros(HEADS * time * time)?,
            placed: zeros(HEADS * time * span)?,
            mixed: zeros(time * HIDDEN)?,
            gated: zeros(time * HIDDEN)?,
        })
    }
}

impl GpuConformer {
    /// The encoder on `device`. The front loads at `precision` (it is on
    /// the CPU); the blocks' multiplies are always in bytes.
    pub(crate) fn load(
        device: Gpu,
        weights: &dyn Tensors,
        layout: &Layout,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let front = Front::load(weights, layout, precision)?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            blocks.push(load_block(
                &device,
                weights,
                &format!("encoder.layers.{index}"),
                layout,
            )?);
        }
        Ok(Self {
            device,
            front,
            blocks,
        })
    }

    /// The GPU's name, for a log.
    pub(crate) fn device_name(&self) -> &str {
        self.device.name()
    }

    /// `frames` rows of the layout's mel bins in; the rows of [`HIDDEN`]
    /// out, and their count.
    pub(crate) fn encode(
        &self,
        mel: &[f32],
        frames: usize,
    ) -> Result<(Vec<f32>, usize), ModelError> {
        let (rows, time) = self.front.subsample(mel, frames)?;
        let mut work = Work::new(&self.device, &rows, time)?;
        let mut pass = self.device.record();
        for block in &self.blocks {
            block.record(&mut pass, &mut work, time)?;
        }
        self.device.submit(pass);
        let hidden = gpu(self.device.read(&work.hidden))?;
        Ok((hidden, time))
    }
}

fn load_block(
    device: &Gpu,
    weights: &dyn Tensors,
    prefix: &str,
    layout: &Layout,
) -> Result<Block, ModelError> {
    let square = |name: &str, bias: bool| {
        linear(
            device,
            weights,
            &format!("{prefix}.self_attn.{name}"),
            &[HIDDEN, HIDDEN],
            bias,
        )
    };
    let feed_forward = |name: &str| -> Result<FeedForward, ModelError> {
        Ok(FeedForward {
            norm: Norm::load(device, weights, &format!("{prefix}.norm_{name}"))?,
            up: linear(
                device,
                weights,
                &format!("{prefix}.{name}.linear1"),
                &[INTERMEDIATE, HIDDEN],
                true,
            )?,
            down: linear(
                device,
                weights,
                &format!("{prefix}.{name}.linear2"),
                &[HIDDEN, INTERMEDIATE],
                true,
            )?,
        })
    };
    let depthwise = weights.get(
        &format!("{prefix}.conv.depthwise_conv.weight"),
        &[HIDDEN, 1, TAPS],
    )?;
    let taps: Vec<f32> = by_tap(&depthwise, HIDDEN, TAPS).concat();
    let (scale, shift) = folded_norm(weights, prefix, layout)?;
    let bias = |name: &str| -> Result<Tensor, ModelError> {
        floats(
            device,
            &weights.get(&format!("{prefix}.self_attn.{name}"), &[HEADS, HEAD_DIM])?,
        )
    };
    Ok(Block {
        feed_forward1: feed_forward("feed_forward1")?,
        attention: Attention {
            norm: Norm::load(device, weights, &format!("{prefix}.norm_self_att"))?,
            query: square(layout.query, true)?,
            key: square(layout.key, true)?,
            value: square(layout.value, true)?,
            relative: square(layout.relative, false)?,
            output: square(layout.output, true)?,
            bias_u: bias(layout.bias_u)?,
            bias_v: bias(layout.bias_v)?,
        },
        convolution: Convolution {
            norm: Norm::load(device, weights, &format!("{prefix}.norm_conv"))?,
            expand: linear(
                device,
                weights,
                &format!("{prefix}.conv.pointwise_conv1"),
                &[HIDDEN * 2, HIDDEN, 1],
                true,
            )?,
            taps: floats(device, &taps)?,
            bias: floats(
                device,
                &weights.get(&format!("{prefix}.conv.depthwise_conv.bias"), &[HIDDEN])?,
            )?,
            scale: floats(device, &scale)?,
            shift: floats(device, &shift)?,
            project: linear(
                device,
                weights,
                &format!("{prefix}.conv.pointwise_conv2"),
                &[HIDDEN, HIDDEN, 1],
                true,
            )?,
        },
        feed_forward2: feed_forward("feed_forward2")?,
        norm_out: Norm::load(device, weights, &format!("{prefix}.norm_out"))?,
    })
}

type Pass<'a> = cutlass_ml_gpu::Recorder<'a>;

fn norm(pass: &mut Pass<'_>, norm: &Norm, input: &Tensor, out: &Tensor) -> Result<(), ModelError> {
    gpu(pass.layer_norm(input, &norm.weight, &norm.bias, out, HIDDEN, NORM_EPS))
}

impl FeedForward {
    /// `hidden += forward(hidden) / 2`.
    fn record(&self, pass: &mut Pass<'_>, work: &Work, time: usize) -> Result<(), ModelError> {
        norm(pass, &self.norm, &work.hidden, &work.normed)?;
        gpu(pass.linear(&work.normed, time, &self.up, &work.wide, Epilogue::Silu))?;
        gpu(pass.linear(
            &work.wide,
            time,
            &self.down,
            &work.hidden,
            Epilogue::Add(0.5),
        ))
    }
}

impl Attention {
    fn record(&self, pass: &mut Pass<'_>, work: &Work, time: usize) -> Result<(), ModelError> {
        let span = 2 * time - 1;
        norm(pass, &self.norm, &work.hidden, &work.normed)?;
        for (layer, out) in [
            (&self.query, &work.query),
            (&self.key, &work.key),
            (&self.value, &work.value),
        ] {
            gpu(pass.linear(&work.normed, time, layer, out, Epilogue::Store))?;
        }
        gpu(pass.linear(
            &work.positions,
            span,
            &self.relative,
            &work.relative,
            Epilogue::Store,
        ))?;
        gpu(pass.biased(
            &work.query,
            &self.bias_u,
            &self.bias_v,
            &work.query_u,
            &work.query_v,
        ))?;
        // Each head's columns, read in place from the rows of every head.
        let heads = Strided {
            offset: 0,
            row: HIDDEN,
            batch: HEAD_DIM,
        };
        let square = Strided {
            offset: 0,
            row: time,
            batch: time * time,
        };
        // Content: each frame's query against every frame's key.
        gpu(pass.matmul(
            Product {
                m: time,
                n: time,
                k: HEAD_DIM,
                batch: HEADS,
            },
            (&work.query_u, heads),
            (&work.key, heads),
            true,
            (&work.scores, square),
        ))?;
        // Position: each frame's query against every distance.
        gpu(pass.matmul(
            Product {
                m: time,
                n: span,
                k: HEAD_DIM,
                batch: HEADS,
            },
            (&work.query_v, heads),
            (&work.relative, heads),
            true,
            (
                &work.placed,
                Strided {
                    offset: 0,
                    row: span,
                    batch: time * span,
                },
            ),
        ))?;
        let scale = (HEAD_DIM as f32).sqrt().recip();
        gpu(pass.relative_softmax(&work.scores, &work.placed, HEADS, time, scale))?;
        // The weights over the values, each head into its own columns.
        gpu(pass.matmul(
            Product {
                m: time,
                n: HEAD_DIM,
                k: time,
                batch: HEADS,
            },
            (&work.scores, square),
            (&work.value, heads),
            false,
            (&work.mixed, heads),
        ))?;
        gpu(pass.linear(
            &work.mixed,
            time,
            &self.output,
            &work.hidden,
            Epilogue::Add(1.0),
        ))
    }
}

impl Convolution {
    fn record(&self, pass: &mut Pass<'_>, work: &Work, time: usize) -> Result<(), ModelError> {
        norm(pass, &self.norm, &work.hidden, &work.normed)?;
        gpu(pass.linear(
            &work.normed,
            time,
            &self.expand,
            &work.doubled,
            Epilogue::Store,
        ))?;
        gpu(pass.gate(&work.doubled, &work.gated, HIDDEN))?;
        gpu(pass.depthwise(
            &work.gated,
            &self.taps,
            &self.bias,
            &self.scale,
            &self.shift,
            &work.mixed,
        ))?;
        gpu(pass.linear(
            &work.mixed,
            time,
            &self.project,
            &work.hidden,
            Epilogue::Add(1.0),
        ))
    }
}

impl Block {
    fn record(&self, pass: &mut Pass<'_>, work: &mut Work, time: usize) -> Result<(), ModelError> {
        self.feed_forward1.record(pass, work, time)?;
        self.attention.record(pass, work, time)?;
        self.convolution.record(pass, work, time)?;
        self.feed_forward2.record(pass, work, time)?;
        norm(pass, &self.norm_out, &work.hidden, &work.spare)?;
        std::mem::swap(&mut work.hidden, &mut work.spare);
        Ok(())
    }
}
