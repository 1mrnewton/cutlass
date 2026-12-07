//! Whisper's encoder: two convolutions with GELU, which halve 3,000 mel
//! frames to 1,500, learned positions, 32 pre-norm blocks of attention and
//! feed-forward, and a last norm. The convolutions run on `cutlass-ml`;
//! the blocks there too, or on the GPU ([`GpuEncoder`]). Or the whole
//! encoder runs on a platform's fast path ([`FastEncoder`], Core ML on
//! Apple's devices) once its output has been checked against ours.

use cutlass_ml::{Linear, Precision};

use super::audio::{MELS, WINDOW};
use super::encoder_gpu::GpuEncoder;
use super::layers::{FeedForward, HEADS, HeadMemory, Norm, WIDTH, add, attend_all, linear, shape};
use super::weights::SafeFile;
use crate::ModelError;
use crate::conformer::Tensors;

/// Frames out of the encoder: one every 20 ms.
pub(crate) const FRAMES: usize = WINDOW / 2;
/// Blocks in large-v3 and its turbo.
pub(crate) const BLOCKS: usize = 32;
/// A convolution's taps.
const TAPS: usize = 3;

struct Attention {
    norm: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
}

impl Attention {
    pub(crate) fn load(
        weights: &SafeFile,
        name: &str,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            norm: Norm::load(weights, &format!("{name}_layer_norm"))?,
            query: linear(
                weights,
                &format!("{name}.q_proj"),
                WIDTH,
                WIDTH,
                true,
                precision,
            )?,
            key: linear(
                weights,
                &format!("{name}.k_proj"),
                WIDTH,
                WIDTH,
                false,
                precision,
            )?,
            value: linear(
                weights,
                &format!("{name}.v_proj"),
                WIDTH,
                WIDTH,
                true,
                precision,
            )?,
            out: linear(
                weights,
                &format!("{name}.out_proj"),
                WIDTH,
                WIDTH,
                true,
                precision,
            )?,
        })
    }

    fn add(&self, hidden: &mut [f32], rows: usize) -> Result<(), ModelError> {
        let normed = self.norm.forward(hidden)?;
        let query = shape(self.query.forward(&normed, rows))?;
        let key = shape(self.key.forward(&normed, rows))?;
        let value = shape(self.value.forward(&normed, rows))?;
        let memory: Vec<HeadMemory> = (0..HEADS)
            .map(|head| HeadMemory::pack(&key, &value, rows, head))
            .collect();
        let (_, merged) = attend_all(&query, rows, &memory, None, false)?;
        let delta = shape(self.out.forward(&merged, rows))?;
        add(hidden, &delta);
        Ok(())
    }
}

struct Block {
    attention: Attention,
    feed_forward: FeedForward,
}

/// The convolutions and the positions.
struct Front {
    /// The first convolution as a layer over three frames of mels.
    conv1: Linear,
    /// The second over three frames of the first's output, every other
    /// frame.
    conv2: Linear,
    positions: Vec<f32>,
}

enum Blocks {
    Cpu { blocks: Vec<Block>, norm: Norm },
    Gpu(Box<GpuEncoder>),
}

/// Our own encoder: the front, then the blocks on the CPU or the GPU.
pub(crate) struct Ours {
    front: Front,
    blocks: Blocks,
}

/// A whole encoder run outside our engine, such as a Core ML model: a
/// window of [`WINDOW`] mel frames of [`MELS`] values each, frame by frame
/// as the log-mel front lays them out, in; [`FRAMES`] rows of [`WIDTH`]
/// out, the rows our encoder gives.
pub trait FastEncoder: Send + Sync {
    /// Where it runs, for a log, such as `coreml-ane`.
    fn name(&self) -> &str;

    /// The encoding of one window.
    ///
    /// # Errors
    ///
    /// [`ModelError::Fast`] when it did not run, [`ModelError::Shape`]
    /// when its output is not [`FRAMES`] rows of [`WIDTH`].
    fn encode(&self, mel: &[f32]) -> Result<Vec<f32>, ModelError>;
}

/// The values one window of mels holds: what [`FastEncoder::encode`]
/// takes.
pub const MEL_WINDOW: usize = WINDOW * MELS;
/// The values one window's encoding holds: what [`FastEncoder::encode`]
/// returns.
pub const ENCODED_WINDOW: usize = FRAMES * WIDTH;

pub(crate) enum Encoder {
    Ours(Box<Ours>),
    Fast(Box<dyn FastEncoder>),
}

/// A convolution's weight `[outputs, inputs, TAPS]` as a layer over
/// `TAPS` input rows side by side: `[outputs, TAPS * inputs]`.
fn convolution(
    weights: &SafeFile,
    name: &str,
    inputs: usize,
    precision: Precision,
) -> Result<Linear, ModelError> {
    let stored = weights.get(&format!("{name}.weight"), &[WIDTH, inputs, TAPS])?;
    let bias = weights.get(&format!("{name}.bias"), &[WIDTH])?;
    let mut weight = vec![0.0; stored.len()];
    for (out, row) in weight
        .chunks_mut(TAPS * inputs)
        .zip(stored.chunks(inputs * TAPS))
    {
        for (channel, taps) in row.chunks(TAPS).enumerate() {
            for (tap, value) in taps.iter().enumerate() {
                if let Some(out) = out.get_mut(tap * inputs + channel) {
                    *out = *value;
                }
            }
        }
    }
    shape(Linear::new(
        &weight,
        Some(bias),
        WIDTH,
        TAPS * inputs,
        precision,
    ))
}

/// `rows` rows of `TAPS` input rows of `width` side by side: output row
/// `t` holds input rows `stride * t - 1` to `stride * t + 1`, zeros past
/// either end.
fn taps(input: &[f32], width: usize, rows: usize, stride: usize) -> Vec<f32> {
    let count = input.len() / width;
    let mut out = vec![0.0; rows * TAPS * width];
    for (row, out) in out.chunks_mut(TAPS * width).enumerate() {
        for (tap, out) in out.chunks_mut(width).enumerate() {
            let Some(source) = (row * stride + tap).checked_sub(1).filter(|at| *at < count) else {
                continue;
            };
            if let Some(source) = input.get(source * width..(source + 1) * width) {
                out.copy_from_slice(source);
            }
        }
    }
    out
}

impl Front {
    fn load(weights: &SafeFile, precision: Precision) -> Result<Self, ModelError> {
        Ok(Self {
            conv1: convolution(weights, "model.encoder.conv1", MELS, precision)?,
            conv2: convolution(weights, "model.encoder.conv2", WIDTH, precision)?,
            positions: weights.get("model.encoder.embed_positions.weight", &[FRAMES, WIDTH])?,
        })
    }

    fn forward(&self, mel: &[f32]) -> Result<Vec<f32>, ModelError> {
        let mut first = shape(self.conv1.forward(&taps(mel, MELS, WINDOW, 1), WINDOW))?;
        cutlass_ml::gelu(&mut first);
        let mut hidden = shape(self.conv2.forward(&taps(&first, WIDTH, FRAMES, 2), FRAMES))?;
        cutlass_ml::gelu(&mut hidden);
        add(&mut hidden, &self.positions);
        Ok(hidden)
    }
}

impl Ours {
    pub(crate) fn load(weights: &SafeFile, precision: Precision) -> Result<Self, ModelError> {
        let blocks = (0..BLOCKS)
            .map(|at| {
                let name = format!("model.encoder.layers.{at}");
                Ok(Block {
                    attention: Attention::load(weights, &format!("{name}.self_attn"), precision)?,
                    feed_forward: FeedForward::load(weights, &name, precision)?,
                })
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(Self {
            front: Front::load(weights, precision)?,
            blocks: Blocks::Cpu {
                blocks,
                norm: Norm::load(weights, "model.encoder.layer_norm")?,
            },
        })
    }

    /// The convolutions on the CPU in bytes, the blocks on `device`.
    pub(crate) fn on_gpu(
        weights: &SafeFile,
        device: cutlass_ml_gpu::Gpu,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            front: Front::load(weights, Precision::Bytes)?,
            blocks: Blocks::Gpu(Box::new(GpuEncoder::load(device, weights)?)),
        })
    }

    /// Where the blocks run: `cpu`, or the GPU's name.
    pub(crate) fn engine(&self) -> &str {
        match &self.blocks {
            Blocks::Cpu { .. } => "cpu",
            Blocks::Gpu(encoder) => encoder.device_name(),
        }
    }

    /// The encoding of a window of [`WINDOW`] mel frames: [`FRAMES`] rows
    /// of [`WIDTH`].
    pub(crate) fn encode(&self, mel: &[f32]) -> Result<Vec<f32>, ModelError> {
        let mut hidden = self.front.forward(mel)?;
        match &self.blocks {
            Blocks::Cpu { blocks, norm } => {
                for block in blocks {
                    block.attention.add(&mut hidden, FRAMES)?;
                    block.feed_forward.add(&mut hidden, FRAMES)?;
                }
                norm.forward(&hidden)
            }
            Blocks::Gpu(encoder) => encoder.encode(&hidden),
        }
    }
}

impl Encoder {
    /// Where it runs: `cpu`, the GPU's name, or the fast path's name.
    pub(crate) fn engine(&self) -> &str {
        match self {
            Self::Ours(ours) => ours.engine(),
            Self::Fast(fast) => fast.name(),
        }
    }

    /// The encoding of a window of [`WINDOW`] mel frames: [`FRAMES`] rows
    /// of [`WIDTH`].
    pub(crate) fn encode(&self, mel: &[f32]) -> Result<Vec<f32>, ModelError> {
        if mel.len() != MEL_WINDOW {
            return Err(ModelError::Shape);
        }
        let encoded = match self {
            Self::Ours(ours) => ours.encode(mel)?,
            Self::Fast(fast) => fast.encode(mel)?,
        };
        if encoded.len() != ENCODED_WINDOW || !encoded.iter().all(|value| value.is_finite()) {
            return Err(ModelError::Shape);
        }
        Ok(encoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_taps_reach_one_row_either_side() {
        let input: Vec<f32> = (1..=4).map(|v| v as f32).collect();
        assert_eq!(
            taps(&input, 1, 4, 1),
            vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 3.0, 4.0, 0.0]
        );
        assert_eq!(taps(&input, 1, 2, 2), vec![0.0, 1.0, 2.0, 2.0, 3.0, 4.0]);
    }
}
