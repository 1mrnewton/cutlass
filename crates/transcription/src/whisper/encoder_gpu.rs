//! Whisper's 32 encoder blocks on the GPU, through `cutlass-ml-gpu`.
//!
//! The two convolutions in front stay on the CPU ([`Front`]); their rows
//! go up once, every block runs in one submission with the values kept on
//! the GPU, and the last norm's rows come back once. The weights that meet
//! the input through a multiply are in bytes with a scale per output, as
//! the CPU's byte layers hold them; the norms are in floats.
//!
//! The attention scores of all 20 heads take 180 MB; where one tensor
//! cannot hold that, the heads go through in groups that fit.

use cutlass_ml_gpu::{Epilogue, Gpu, Linear, Product, Recorder, Strided, Tensor};

use super::encoder::{BLOCKS, FRAMES};
use super::layers::{HEAD, HEADS, WIDE, WIDTH};
use super::weights::SafeFile;
use crate::ModelError;
use crate::conformer::Tensors;

fn gpu<T>(result: Result<T, cutlass_ml_gpu::GpuError>) -> Result<T, ModelError> {
    result.map_err(|error| match error {
        cutlass_ml_gpu::GpuError::Shape => ModelError::Shape,
        _ => ModelError::Gpu,
    })
}

fn linear(
    device: &Gpu,
    weights: &SafeFile,
    name: &str,
    outputs: usize,
    inputs: usize,
    bias: bool,
) -> Result<Linear, ModelError> {
    let stored = weights.bytes(&format!("{name}.weight"), outputs, inputs)?;
    let bias = if bias {
        Some(weights.get(&format!("{name}.bias"), &[outputs])?)
    } else {
        None
    };
    gpu(device.linear(&stored, bias.as_deref()))
}

struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn load(device: &Gpu, weights: &SafeFile, name: &str) -> Result<Self, ModelError> {
        Ok(Self {
            weight: gpu(device.upload(&weights.get(&format!("{name}.weight"), &[WIDTH])?))?,
            bias: gpu(device.upload(&weights.get(&format!("{name}.bias"), &[WIDTH])?))?,
        })
    }

    fn record(
        &self,
        pass: &mut Recorder<'_>,
        input: &Tensor,
        out: &Tensor,
    ) -> Result<(), ModelError> {
        gpu(pass.layer_norm(input, &self.weight, &self.bias, out, WIDTH, 1e-5))
    }
}

struct Block {
    attention_norm: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
    feed_norm: Norm,
    up: Linear,
    down: Linear,
}

/// The tensors a window's pass works in.
struct Work {
    hidden: Tensor,
    normed: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    /// A group of heads' squares of scores.
    scores: Tensor,
    mixed: Tensor,
    wide: Tensor,
}

pub(crate) struct GpuEncoder {
    device: Gpu,
    blocks: Vec<Block>,
    norm: Norm,
    /// Heads whose scores go through together.
    group: usize,
    /// The tensors of the last window, kept for the next: every one is
    /// written before it is read, and making them again for each window
    /// took about as much memory again while the old ones were let go.
    work: std::sync::Mutex<Option<Work>>,
}

impl GpuEncoder {
    pub(crate) fn load(device: Gpu, weights: &SafeFile) -> Result<Self, ModelError> {
        let blocks = (0..BLOCKS)
            .map(|at| {
                let name = format!("model.encoder.layers.{at}");
                let attention = |part: &str, bias: bool| {
                    linear(
                        &device,
                        weights,
                        &format!("{name}.self_attn.{part}"),
                        WIDTH,
                        WIDTH,
                        bias,
                    )
                };
                Ok(Block {
                    attention_norm: Norm::load(
                        &device,
                        weights,
                        &format!("{name}.self_attn_layer_norm"),
                    )?,
                    query: attention("q_proj", true)?,
                    key: attention("k_proj", false)?,
                    value: attention("v_proj", true)?,
                    out: attention("out_proj", true)?,
                    feed_norm: Norm::load(&device, weights, &format!("{name}.final_layer_norm"))?,
                    up: linear(&device, weights, &format!("{name}.fc1"), WIDE, WIDTH, true)?,
                    down: linear(&device, weights, &format!("{name}.fc2"), WIDTH, WIDE, true)?,
                })
            })
            .collect::<Result<_, ModelError>>()?;
        let norm = Norm::load(&device, weights, "model.encoder.layer_norm")?;
        let square = FRAMES * FRAMES;
        let group = (1..=HEADS)
            .rev()
            .find(|group| HEADS.is_multiple_of(*group) && group * square <= device.largest())
            .ok_or(ModelError::Gpu)?;
        Ok(Self {
            device,
            blocks,
            norm,
            group,
            work: std::sync::Mutex::new(None),
        })
    }

    /// The GPU's name, for a log.
    pub(crate) fn device_name(&self) -> &str {
        self.device.name()
    }

    /// The front's [`FRAMES`] rows of [`WIDTH`] through every block and
    /// the last norm.
    pub(crate) fn encode(&self, front: &[f32]) -> Result<Vec<f32>, ModelError> {
        let mut kept = self.work.lock().map_err(|_| ModelError::Gpu)?;
        let work = match kept.take() {
            Some(work) => work,
            None => {
                let zeros = |len: usize| gpu(self.device.zeros(len));
                let rows = FRAMES * WIDTH;
                Work {
                    hidden: zeros(rows)?,
                    normed: zeros(rows)?,
                    query: zeros(rows)?,
                    key: zeros(rows)?,
                    value: zeros(rows)?,
                    scores: zeros(self.group * FRAMES * FRAMES)?,
                    mixed: zeros(rows)?,
                    wide: zeros(FRAMES * WIDE)?,
                }
            }
        };
        gpu(self.device.write(&work.hidden, front))?;
        let mut pass = self.device.record();
        for block in &self.blocks {
            self.record(&mut pass, block, &work)?;
        }
        self.norm.record(&mut pass, &work.hidden, &work.normed)?;
        self.device.submit(pass);
        let encoded = gpu(self.device.read(&work.normed));
        *kept = Some(work);
        encoded
    }

    fn record(
        &self,
        pass: &mut Recorder<'_>,
        block: &Block,
        work: &Work,
    ) -> Result<(), ModelError> {
        block
            .attention_norm
            .record(pass, &work.hidden, &work.normed)?;
        for (layer, out) in [
            (&block.query, &work.query),
            (&block.key, &work.key),
            (&block.value, &work.value),
        ] {
            gpu(pass.linear(&work.normed, FRAMES, layer, out, Epilogue::Store))?;
        }
        let square = Strided {
            offset: 0,
            row: FRAMES,
            batch: FRAMES * FRAMES,
        };
        for first in (0..HEADS).step_by(self.group) {
            // Each head's columns, read in place from the rows of every
            // head.
            let heads = Strided {
                offset: first * HEAD,
                row: WIDTH,
                batch: HEAD,
            };
            gpu(pass.matmul(
                Product {
                    m: FRAMES,
                    n: FRAMES,
                    k: HEAD,
                    batch: self.group,
                },
                (&work.query, heads),
                (&work.key, heads),
                true,
                (&work.scores, square),
            ))?;
            let scale = (HEAD as f32).sqrt().recip();
            gpu(pass.softmax(&work.scores, self.group, FRAMES, scale))?;
            gpu(pass.matmul(
                Product {
                    m: FRAMES,
                    n: HEAD,
                    k: FRAMES,
                    batch: self.group,
                },
                (&work.scores, square),
                (&work.value, heads),
                false,
                (&work.mixed, heads),
            ))?;
        }
        gpu(pass.linear(
            &work.mixed,
            FRAMES,
            &block.out,
            &work.hidden,
            Epilogue::Add(1.0),
        ))?;
        block.feed_norm.record(pass, &work.hidden, &work.normed)?;
        gpu(pass.linear(&work.normed, FRAMES, &block.up, &work.wide, Epilogue::Gelu))?;
        gpu(pass.linear(
            &work.wide,
            FRAMES,
            &block.down,
            &work.hidden,
            Epilogue::Add(1.0),
        ))
    }
}
