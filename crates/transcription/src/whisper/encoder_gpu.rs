//! Whisper's 32 encoder blocks on the GPU, through `cutlass-ml-gpu`.
//!
//! The two convolutions in front stay on the CPU ([`Front`]); their rows
//! go up once, the blocks run in [`PARTS`] submissions with the values
//! kept on the GPU, and the last norm's rows come back once. Each part
//! sets a mark when it has run to its end, and a window whose parts did
//! not all is encoded again, once: on an iPhone a window took 3.7 s on
//! the GPU, and Metal ends a command buffer that runs too long
//! (`MTLCommandBufferError.Code.timeout`), which wgpu reports as done, so
//! the rows came back unfinished and the decoder heard no speech in them. The weights that meet
//! the input through a multiply are in bytes with a scale per output, as
//! the CPU's byte layers hold them; the norms are in floats.
//!
//! The attention scores of all 20 heads take 180 MB; where one tensor
//! cannot hold that, the heads go through in groups that fit.

use cutlass_ml_gpu::{Epilogue, Gpu, Linear, Marks, Product, Recorder, Strided, Tensor};

use super::encoder::{BLOCKS, FRAMES};
use super::layers::{HEAD, HEADS, WIDE, WIDTH};
use super::weights::SafeFile;
use crate::ModelError;
use crate::conformer::Tensors;

/// Submissions a window's blocks go in, [`BLOCKS`] / 8 blocks in each:
/// about half a second each on an iPhone 16 Pro Max.
const PARTS: usize = 8;

/// Times a window is encoded before its error is given.
const TRIES: usize = 2;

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
    /// One for each of a window's [`PARTS`].
    marks: Marks,
    /// For tests: the blocks a pass records before it stops, as a pass the
    /// system ends part way through does.
    #[cfg(test)]
    cut_after: std::sync::atomic::AtomicUsize,
    /// For tests: the passes left to end at `cut_after`.
    #[cfg(test)]
    cuts: std::sync::atomic::AtomicUsize,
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
        let marks = gpu(device.marks(PARTS))?;
        Ok(Self {
            device,
            blocks,
            norm,
            group,
            marks,
            work: std::sync::Mutex::new(None),
            #[cfg(test)]
            cut_after: std::sync::atomic::AtomicUsize::new(usize::MAX),
            #[cfg(test)]
            cuts: std::sync::atomic::AtomicUsize::new(0),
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
        let mut encoded = Err(ModelError::Gpu);
        for _ in 0..TRIES {
            encoded = self.pass(front, &work);
            if encoded.is_ok() {
                break;
            }
            cutlass_logger::warn!(
                "Whisper's encoder on {}: a window's GPU work did not run to its end",
                self.device_name()
            );
        }
        *kept = Some(work);
        encoded
    }

    /// One window through the blocks in [`PARTS`] submissions, each
    /// marked, and the rows if every part ran to its end.
    fn pass(&self, front: &[f32], work: &Work) -> Result<Vec<f32>, ModelError> {
        gpu(self.device.write(&work.hidden, front))?;
        self.device.clear_marks(&self.marks);
        let size = BLOCKS.div_ceil(PARTS);
        for (part, blocks) in self.blocks.chunks(size).enumerate() {
            let mut pass = self.device.record();
            let mut whole = true;
            for (at, block) in blocks.iter().enumerate() {
                if self.ends_at(part * size + at) {
                    whole = false;
                    break;
                }
                self.record(&mut pass, block, work)?;
            }
            if !whole {
                // Ended part way, as the system ends a command buffer: the
                // rest of the part does not run and sets no mark.
                self.device.submit(pass);
                continue;
            }
            if part + 1 == PARTS {
                self.norm.record(&mut pass, &work.hidden, &work.normed)?;
            }
            gpu(self.device.submit_marked(pass, &self.marks, part))?;
        }
        let encoded = gpu(self.device.read(&work.normed))?;
        if !gpu(self.device.marked(&self.marks))? {
            return Err(ModelError::Gpu);
        }
        Ok(encoded)
    }

    /// Whether a test ends the pass before block `block`.
    #[cfg(test)]
    fn ends_at(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering;
        self.cut_after.load(Ordering::Relaxed) == block
            && self
                .cuts
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
    }

    #[cfg(not(test))]
    #[expect(clippy::unused_self, reason = "the test's version reads self")]
    const fn ends_at(&self, _: usize) -> bool {
        false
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

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::Ordering;

    use super::*;

    fn rows(seed: u32) -> Vec<f32> {
        (0..FRAMES * WIDTH)
            .map(|at| {
                let at = u32::try_from(at).unwrap_or(0).wrapping_mul(2_654_435_761) ^ seed;
                (at % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    /// A pass the GPU did not run to its end, as when the system ends a
    /// command buffer that ran too long, gives no rows: before, the rows
    /// left from the window before came back as this window's, and the
    /// decoder heard no speech in them.
    #[test]
    fn a_pass_the_gpu_did_not_finish_gives_no_rows() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/whisper-large-v3-turbo/model.safetensors");
        if !file.is_file() {
            crate::weights_missing("the Whisper weights");
            return;
        }
        let device = match Gpu::open() {
            Ok(device) => device,
            Err(error) if std::env::var_os("CUTLASS_REQUIRE_GPU").is_none() => {
                eprintln!("skipped: {error}");
                return;
            }
            Err(error) => panic!("{error}"),
        };
        let weights = SafeFile::open(&file).unwrap();
        let encoder = GpuEncoder::load(device, &weights).unwrap();
        let whole = encoder.encode(&rows(1)).unwrap();
        assert!(whole.iter().all(|value| value.is_finite()));
        encoder.cut_after.store(3, Ordering::Relaxed);
        encoder.cuts.store(usize::MAX, Ordering::Relaxed);
        assert!(
            encoder.encode(&rows(2)).is_err(),
            "a pass cut short gave rows"
        );
        // Cut short once: the window is encoded again, whole.
        encoder.cuts.store(1, Ordering::Relaxed);
        let again = encoder.encode(&rows(1)).unwrap();
        assert_eq!(encoder.cuts.load(Ordering::Relaxed), 0);
        assert_eq!(again, whole, "a whole pass after one cut short");
    }
}
