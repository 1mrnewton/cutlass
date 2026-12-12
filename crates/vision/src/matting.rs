//! Matting anything: BiRefNet_lite on cutlass-ml, which takes the
//! background off a frame whatever stands in front of it.
//!
//! A Swin-T transformer reads the frame twice, at its size and at half, and
//! the two readings are joined at each of its four levels. A decoder climbs
//! back from the deepest level, each step looking again at the frame's own
//! pixels, cut into as many tiles as that step has pixels, and sharpening
//! itself with an attention map of its edges. Deformable convolutions let
//! each step look around for the shape. About 44 million weights, MIT,
//! read from `model.safetensors` as its authors publish it.
//!
//! Loading folds each batch norm into the convolution before it, the
//! attention's scale into its queries, and the deformable convolutions'
//! doubled modulators into their weights. Where the model joins maps along
//! their channels and then convolves them, each part is convolved on its
//! own and the sums added as they are stored, so the joined map is never
//! made; where a resize comes before a 1x1 convolution, the convolution
//! runs first, on the smaller map.
//!
//! On the GPU the convolutions run in half precision, as burn ran them,
//! and the maps are kept in f16 between operations; attention, softmax
//! and the norms work in f32. Storing in f16 takes a frame read at 1024
//! from 173.9 to 171.1 ms on an M5 Pro, and at 768 from 107.6 to 104.0,
//! with the worst point against PyTorch 9.7e-3 in place of 7.2e-3.
//!
//! The model was trained on squares: the frame is scaled to a square of
//! [`MATTING_SIDE`] whatever its shape, and the matte scaled back.

use std::path::Path;
use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Fill, Post, Resize, Shape};
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error, read_weights};
use crate::matte_frame;
use crate::{Image, Matte, Matter, VisionError};

/// The weights, in the folder passed to [`Matting::load`]: the
/// `model.safetensors` BiRefNet_lite's authors publish.
pub const MATTING_WEIGHTS: &str = "birefnet_lite.safetensors";

/// The side of the square the model reads a frame at, as it was trained.
pub const MATTING_SIDE: u32 = 1024;

/// The model and the size it reads at, as [`Matter::id`] gives it at
/// [`MATTING_SIDE`].
pub const MATTING_MODEL: &str = "birefnet-lite-1024";

/// A side the model can read at is a whole number of these: the backbone
/// halves the frame five times, once more for the half-size reading.
pub const MATTING_MULTIPLE: u32 = 64;

/// ImageNet's mean and spread, which the model was trained on.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];
/// Swin-T: the first width, the blocks and heads of each stage, the window.
const EMBED: usize = 96;
const DEPTHS: [usize; 4] = [2, 2, 6, 2];
const HEADS: [usize; 4] = [3, 6, 12, 24];
const WINDOW: usize = 7;
const SHIFT: usize = WINDOW / 2;
/// The tokens of a window.
const AREA: usize = WINDOW * WINDOW;
/// The decoder's channels at each level, deepest first: each Swin level's
/// width, twice over for the two readings.
const CHANNELS: [usize; 4] = [1536, 768, 384, 192];
/// The decoder blocks' own width, and the deformable branches'.
const INTER: usize = 64;
const BRANCH: usize = 256;
/// The deformable branches' kernels, after the 1x1 one.
const KERNELS: [usize; 3] = [1, 3, 7];
/// The edge attention's width.
const GRADIENT: usize = 16;
/// What masks a token out of another window's attention.
const MASKED: f32 = -100.0;
/// PyTorch's epsilon for batch and layer norms.
const EPS: f32 = 1e-5;
/// How BiRefNet resizes between its levels: corners on corners.
const CORNERS: Resize = Resize::Bilinear {
    align_corners: true,
};

/// A convolution's weight and bias as PyTorch keeps them, before a
/// backend packs them.
#[derive(Clone)]
struct Raw {
    spec: ConvSpec,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Raw {
    /// The convolution `name` of `spec`, with its bias when `biased`.
    fn read(w: &dyn Source, name: &str, spec: ConvSpec, biased: bool) -> Result<Self, MlError> {
        let (kh, kw) = spec.kernel;
        let shape = [spec.outputs, spec.inputs / spec.groups, kh, kw];
        let weight = w.get(&format!("{name}.weight"), &shape)?.to_vec();
        Self::with_bias(w, name, spec, weight, biased)
    }

    /// The linear layer `name`, as a 1x1 convolution over channels.
    fn linear(
        w: &dyn Source,
        name: &str,
        inputs: usize,
        outputs: usize,
        biased: bool,
    ) -> Result<Self, MlError> {
        let weight = w
            .get(&format!("{name}.weight"), &[outputs, inputs])?
            .to_vec();
        let spec = ConvSpec::square(inputs, outputs, 1, 1, 0);
        Self::with_bias(w, name, spec, weight, biased)
    }

    fn with_bias(
        w: &dyn Source,
        name: &str,
        spec: ConvSpec,
        weight: Vec<f32>,
        biased: bool,
    ) -> Result<Self, MlError> {
        let bias = if biased {
            w.get(&format!("{name}.bias"), &[spec.outputs])?.to_vec()
        } else {
            vec![0.0; spec.outputs]
        };
        Ok(Self { spec, weight, bias })
    }

    /// The same with the batch norm `name` after it folded in.
    fn norm(mut self, w: &dyn Source, name: &str) -> Result<Self, MlError> {
        let c = self.spec.outputs;
        let part = |what: &str| w.get(&format!("{name}.{what}"), &[c]);
        let (gamma, beta) = (part("weight")?, part("bias")?);
        let (mean, var) = (part("running_mean")?, part("running_var")?);
        let each = self.weight.len() / c.max(1);
        let filters = self.weight.chunks_mut(each.max(1));
        let norms = gamma.iter().zip(beta).zip(mean.iter().zip(var));
        for ((filter, bias), ((gamma, beta), (mean, var))) in filters.zip(&mut self.bias).zip(norms)
        {
            let scale = gamma / (var + EPS).sqrt();
            filter.iter_mut().for_each(|v| *v *= scale);
            *bias = (*bias - mean) * scale + beta;
        }
        Ok(self)
    }

    /// The weights (not the bias) times `factor`.
    fn weights_times(mut self, factor: f32) -> Self {
        self.weight.iter_mut().for_each(|v| *v *= factor);
        self
    }

    /// The weights and the bias times `factor`.
    fn times(mut self, factor: f32) -> Self {
        self.bias.iter_mut().for_each(|v| *v *= factor);
        self.weights_times(factor)
    }

    /// Its outputs cut into `count` equal convolutions, in order.
    fn outputs(&self, count: usize) -> Result<Vec<Self>, MlError> {
        let c = self.spec.outputs;
        if count == 0 || !c.is_multiple_of(count) {
            return Err(MlError::Shape);
        }
        let each = c / count;
        let per = self.weight.len() / c;
        Ok(self
            .weight
            .chunks(each * per)
            .zip(self.bias.chunks(each))
            .map(|(weight, bias)| Self {
                spec: ConvSpec {
                    outputs: each,
                    ..self.spec
                },
                weight: weight.to_vec(),
                bias: bias.to_vec(),
            })
            .collect())
    }

    /// Its inputs cut into runs of `sizes` channels: a convolution of each
    /// run, the bias on the last alone, so their sums add up to it.
    fn inputs(&self, sizes: &[usize]) -> Result<Vec<Self>, MlError> {
        let spec = self.spec;
        if spec.groups != 1 || sizes.iter().sum::<usize>() != spec.inputs {
            return Err(MlError::Shape);
        }
        let taps = spec.kernel.0 * spec.kernel.1;
        let mut first = 0;
        let mut parts = Vec::with_capacity(sizes.len());
        for (i, size) in sizes.iter().enumerate() {
            let mut weight = Vec::with_capacity(spec.outputs * size * taps);
            for filter in self.weight.chunks(spec.inputs * taps) {
                weight.extend_from_slice(
                    filter
                        .get(first * taps..(first + size) * taps)
                        .ok_or(MlError::Shape)?,
                );
            }
            let last = i + 1 == sizes.len();
            parts.push(Self {
                spec: ConvSpec {
                    inputs: *size,
                    ..spec
                },
                weight,
                bias: if last {
                    self.bias.clone()
                } else {
                    vec![0.0; spec.outputs]
                },
            });
            first += size;
        }
        Ok(parts)
    }

    /// `self` after the 1x1 convolution `first`: one convolution of
    /// `first`'s window making `self`'s outputs.
    fn after(&self, first: &Self) -> Result<Self, MlError> {
        let (a, b) = (first.spec, self.spec);
        if b.kernel != (1, 1) || a.outputs != b.inputs || a.groups != 1 || b.groups != 1 {
            return Err(MlError::Shape);
        }
        let per = first.weight.len() / a.outputs.max(1);
        let mut weight = vec![0.0; b.outputs * per];
        let mut bias = self.bias.clone();
        for ((out, sum), row) in weight
            .chunks_mut(per.max(1))
            .zip(&mut bias)
            .zip(self.weight.chunks(b.inputs.max(1)))
        {
            for ((factor, filter), inner) in row
                .iter()
                .zip(first.weight.chunks(per.max(1)))
                .zip(&first.bias)
            {
                out.iter_mut()
                    .zip(filter)
                    .for_each(|(o, v)| *o += factor * v);
                *sum += factor * inner;
            }
        }
        Ok(Self {
            spec: ConvSpec {
                outputs: b.outputs,
                ..a
            },
            weight,
            bias,
        })
    }

    /// Packed for `b`, its bias added when `biased`, then `act`.
    fn build<B: Backend>(&self, b: &mut B, act: Act, biased: bool) -> Result<B::Conv, MlError> {
        let bias = biased.then_some(self.bias.as_slice());
        b.conv_weights(self.spec, &self.weight, bias, Post::act(act))
    }
}

/// A layer norm's weight and bias on a backend.
struct Norm<B: Backend> {
    weight: B::Tensor,
    bias: B::Tensor,
}

impl<B: Backend> Norm<B> {
    fn new(b: &mut B, w: &dyn Source, name: &str, c: usize) -> Result<Self, MlError> {
        let shape = Shape::new(1, 1, 1, c);
        Ok(Self {
            weight: b.tensor(w.get(&format!("{name}.weight"), &[c])?, shape)?,
            bias: b.tensor(w.get(&format!("{name}.bias"), &[c])?, shape)?,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        b.layer_norm(x, &self.weight, &self.bias, EPS)
    }
}

/// For each pair of positions in a window, which row of the bias table
/// holds the bias between them.
fn relative_index() -> Vec<usize> {
    let span = 2 * WINDOW - 1;
    let mut index = Vec::with_capacity(AREA * AREA);
    for a in 0..AREA {
        for b in 0..AREA {
            let (ay, ax) = (a / WINDOW, a % WINDOW);
            let (by, bx) = (b / WINDOW, b % WINDOW);
            index.push((ay + WINDOW - 1 - by) * span + (ax + WINDOW - 1 - bx));
        }
    }
    index
}

/// The shifted windows' mask for a padded `hp` by `wp` grid: a token sees
/// only the tokens that were its neighbours before the shift.
/// `[windows, 49, 49]`, 0 or [`MASKED`].
fn shift_mask(hp: usize, wp: usize) -> Vec<f32> {
    let region = |at: usize, side: usize| {
        if at < side - WINDOW {
            0
        } else if at < side - SHIFT {
            1
        } else {
            2
        }
    };
    let (rows, cols) = (hp / WINDOW, wp / WINDOW);
    let mut mask = Vec::with_capacity(rows * cols * AREA * AREA);
    for row in 0..rows {
        for col in 0..cols {
            let label = |i: usize| {
                let (y, x) = (row * WINDOW + i / WINDOW, col * WINDOW + i % WINDOW);
                region(y, hp) * 3 + region(x, wp)
            };
            for a in 0..AREA {
                for b in 0..AREA {
                    mask.push(if label(a) == label(b) { 0.0 } else { MASKED });
                }
            }
        }
    }
    mask
}

/// The shift masks made so far on one backend, by padded grid.
pub(crate) struct Masks<B: Backend> {
    kept: Vec<((usize, usize), B::Tensor)>,
}

impl<B: Backend> Masks<B> {
    fn new() -> Self {
        Self { kept: Vec::new() }
    }

    /// The mask for an `hp` by `wp` grid, `[windows, 1, 49, 49]`.
    fn get(&mut self, b: &mut B, hp: usize, wp: usize) -> Result<B::Tensor, MlError> {
        if let Some((_, mask)) = self.kept.iter().find(|(size, _)| *size == (hp, wp)) {
            return Ok(mask.clone());
        }
        let windows = (hp / WINDOW) * (wp / WINDOW);
        let mask = b.tensor(&shift_mask(hp, wp), Shape::new(windows, 1, AREA, AREA))?;
        self.kept.push(((hp, wp), mask.clone()));
        Ok(mask)
    }
}

/// One Swin block: attention within windows, then a two-layer MLP, each
/// added to what came in.
struct Block<B: Backend> {
    norm1: Norm<B>,
    /// Queries (times the attention's scale), keys and values.
    q: B::Conv,
    k: B::Conv,
    v: B::Conv,
    /// The relative position bias, `[1, heads, 49, 49]`.
    bias: B::Tensor,
    proj: B::Conv,
    norm2: Norm<B>,
    fc1: B::Conv,
    fc2: B::Conv,
    heads: usize,
    shifted: bool,
}

impl<B: Backend> Block<B> {
    fn new(
        b: &mut B,
        w: &dyn Source,
        name: &str,
        dim: usize,
        heads: usize,
        shifted: bool,
    ) -> Result<Self, MlError> {
        let qkv = Raw::linear(w, &format!("{name}.attn.qkv"), dim, 3 * dim, true)?;
        let [q, k, v] = <[Raw; 3]>::try_from(qkv.outputs(3)?).map_err(|_| MlError::Shape)?;
        let scale = ((dim / heads) as f32).powf(-0.5);
        let table = w.get(
            &format!("{name}.attn.relative_position_bias_table"),
            &[(2 * WINDOW - 1) * (2 * WINDOW - 1), heads],
        )?;
        let index = relative_index();
        let mut bias = Vec::with_capacity(heads * AREA * AREA);
        for head in 0..heads {
            for row in &index {
                bias.push(
                    table
                        .get(row * heads + head)
                        .copied()
                        .ok_or(MlError::Shape)?,
                );
            }
        }
        let linear = |b: &mut B, part: &str, inputs, outputs, act| {
            Raw::linear(w, &format!("{name}.{part}"), inputs, outputs, true)?.build(b, act, true)
        };
        Ok(Self {
            norm1: Norm::new(b, w, &format!("{name}.norm1"), dim)?,
            q: q.times(scale).build(b, Act::None, true)?,
            k: k.build(b, Act::None, true)?,
            v: v.build(b, Act::None, true)?,
            bias: b.tensor(&bias, Shape::new(1, heads, AREA, AREA))?,
            proj: linear(b, "attn.proj", dim, dim, Act::None)?,
            norm2: Norm::new(b, w, &format!("{name}.norm2"), dim)?,
            fc1: linear(b, "mlp.fc1", dim, 4 * dim, Act::Gelu)?,
            fc2: linear(b, "mlp.fc2", 4 * dim, dim, Act::None)?,
            heads,
            shifted,
        })
    }

    /// `x`, tokens as a `[1, h, w, dim]` map, through the block.
    fn forward(
        &self,
        b: &mut B,
        x: &B::Tensor,
        masks: &mut Masks<B>,
    ) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let (h, w, dim) = (s.h, s.w, s.c);
        let (hp, wp) = (h.next_multiple_of(WINDOW), w.next_multiple_of(WINDOW));
        let (rows, cols) = (hp / WINDOW, wp / WINDOW);
        let (heads, head) = (self.heads, dim / self.heads);
        let shift = SHIFT as isize;
        let mut y = self.norm1.forward(b, x)?;
        if (hp, wp) != (h, w) {
            y = b.pad(&y, [0, 0, hp - h, wp - w], Fill::Zeros)?;
        }
        if self.shifted {
            y = b.roll(&y, -shift, -shift)?;
        }
        // Each window's tokens by head: `[windows, heads, 49, head]`.
        let windows = Shape::new(rows * cols, heads, AREA, head);
        let split = |b: &mut B, conv: &B::Conv| {
            let t = b.conv(conv, &y, None)?;
            b.permute(
                &t,
                [rows, WINDOW, cols, WINDOW, heads, head],
                [0, 2, 4, 1, 3, 5],
                windows,
            )
        };
        let q = split(b, &self.q)?;
        let k = split(b, &self.k)?;
        let v = split(b, &self.v)?;
        let mixed = if self.shifted {
            let mask = masks.get(b, hp, wp)?;
            b.attention(&q, &k, &v, &[&self.bias, &mask])?
        } else {
            b.attention(&q, &k, &v, &[&self.bias])?
        };
        let mut o = b.permute(
            &mixed,
            [rows, cols, heads, WINDOW, WINDOW, head],
            [0, 3, 1, 4, 2, 5],
            Shape::image(hp, wp, dim),
        )?;
        if self.shifted {
            o = b.roll(&o, shift, shift)?;
        }
        if (hp, wp) != (h, w) {
            o = b.crop(&o, 0, 0, h, w)?;
        }
        let x = b.conv(&self.proj, &o, Some(x))?;
        let y = self.norm2.forward(b, &x)?;
        let y = b.conv(&self.fc1, &y, None)?;
        b.conv(&self.fc2, &y, Some(&x))
    }
}

/// Each 2x2 cell's four tokens side by side, normed and brought to twice
/// the width.
struct Merge<B: Backend> {
    norm: Norm<B>,
    reduction: B::Conv,
}

impl<B: Backend> Merge<B> {
    /// `[1, h, w, dim]` to `[1, h/2, w/2, 2 * dim]`; `h` and `w` are even.
    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let (h, w, dim) = (s.h / 2, s.w / 2, s.c);
        // Top left, bottom left, top right, bottom right.
        let cells = b.permute(
            x,
            [h, 2, w, 2, dim, 1],
            [0, 2, 3, 1, 4, 5],
            Shape::image(h, w, 4 * dim),
        )?;
        let normed = self.norm.forward(b, &cells)?;
        b.conv(&self.reduction, &normed, None)
    }
}

struct Stage<B: Backend> {
    blocks: Vec<Block<B>>,
    /// Its level's norm.
    norm: Norm<B>,
    merge: Option<Merge<B>>,
}

/// Swin-T, as BiRefNet's `bb`.
struct Swin<B: Backend> {
    embed: B::Conv,
    embed_norm: Norm<B>,
    stages: Vec<Stage<B>>,
}

impl<B: Backend> Swin<B> {
    fn new(b: &mut B, w: &dyn Source) -> Result<Self, MlError> {
        let embed = Raw::read(
            w,
            "bb.patch_embed.proj",
            ConvSpec::square(3, EMBED, 4, 4, 0),
            true,
        )?
        .build(b, Act::None, true)?;
        let mut stages = Vec::with_capacity(DEPTHS.len());
        for (level, (depth, heads)) in DEPTHS.into_iter().zip(HEADS).enumerate() {
            let dim = EMBED << level;
            let blocks = (0..depth)
                .map(|i| {
                    let name = format!("bb.layers.{level}.blocks.{i}");
                    Block::new(b, w, &name, dim, heads, i % 2 == 1)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let merge = if level + 1 < DEPTHS.len() {
                let name = format!("bb.layers.{level}.downsample");
                Some(Merge {
                    norm: Norm::new(b, w, &format!("{name}.norm"), 4 * dim)?,
                    reduction: Raw::linear(
                        w,
                        &format!("{name}.reduction"),
                        4 * dim,
                        2 * dim,
                        false,
                    )?
                    .build(b, Act::None, false)?,
                })
            } else {
                None
            };
            stages.push(Stage {
                blocks,
                norm: Norm::new(b, w, &format!("bb.norm{level}"), dim)?,
                merge,
            });
        }
        Ok(Self {
            embed,
            embed_norm: Norm::new(b, w, "bb.patch_embed.norm", EMBED)?,
            stages,
        })
    }

    /// The four levels of `x`, each `[1, h, w, channels]`, a quarter of
    /// the frame's size down to a thirty-second.
    fn forward(
        &self,
        b: &mut B,
        x: &B::Tensor,
        masks: &mut Masks<B>,
    ) -> Result<Vec<B::Tensor>, MlError> {
        let x = b.conv(&self.embed, x, None)?;
        let mut x = self.embed_norm.forward(b, &x)?;
        let mut levels = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            for block in &stage.blocks {
                x = block.forward(b, &x, masks)?;
            }
            levels.push(stage.norm.forward(b, &x)?);
            if let Some(merge) = &stage.merge {
                x = merge.forward(b, &x)?;
            }
        }
        Ok(levels)
    }
}

/// A convolution of maps joined along their channels, made as a
/// convolution of each map with their sums added as they are stored: the
/// joined map is never made.
struct Parts<B: Backend> {
    convs: Vec<B::Conv>,
}

impl<B: Backend> Parts<B> {
    /// `raw` over parts of `sizes` channels, with its bias and `act` once
    /// all are added.
    fn new(b: &mut B, raw: &Raw, sizes: &[usize], act: Act) -> Result<Self, MlError> {
        let parts = raw.inputs(sizes)?;
        let last = parts.len().saturating_sub(1);
        let convs = parts
            .iter()
            .enumerate()
            .map(|(i, part)| {
                if i == last {
                    part.build(b, act, true)
                } else {
                    part.build(b, Act::None, false)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { convs })
    }

    /// The convolution of `parts` joined, plus `residual` before the
    /// activation.
    fn forward(
        &self,
        b: &mut B,
        parts: &[&B::Tensor],
        residual: Option<&B::Tensor>,
    ) -> Result<B::Tensor, MlError> {
        if parts.len() != self.convs.len() {
            return Err(MlError::Shape);
        }
        let mut sum = residual.cloned();
        for (conv, x) in self.convs.iter().zip(parts) {
            sum = Some(b.conv(conv, x, sum.as_ref())?);
        }
        sum.ok_or(MlError::Shape)
    }
}

/// A deformable branch of the pyramid: a convolution whose taps move,
/// each by an offset and weighed by a modulator it reads from its input,
/// then a batch norm (folded in) and a ReLU.
struct Branch<B: Backend> {
    offset: B::Conv,
    /// The modulator's sigmoid; its doubling is in the weights.
    modulator: B::Conv,
    deform: B::Conv,
}

impl<B: Backend> Branch<B> {
    fn new(b: &mut B, w: &dyn Source, name: &str, kernel: usize) -> Result<Self, MlError> {
        let pad = kernel / 2;
        let taps = kernel * kernel;
        let conv = format!("{name}.atrous_conv");
        let spec = |outputs| ConvSpec::square(INTER, outputs, kernel, 1, pad);
        Ok(Self {
            offset: Raw::read(w, &format!("{conv}.offset_conv"), spec(2 * taps), true)?.build(
                b,
                Act::None,
                true,
            )?,
            modulator: Raw::read(w, &format!("{conv}.modulator_conv"), spec(taps), true)?.build(
                b,
                Act::Sigmoid,
                true,
            )?,
            deform: Raw::read(w, &format!("{conv}.regular_conv"), spec(BRANCH), false)?
                .weights_times(2.0)
                .norm(w, &format!("{name}.bn"))?
                .build(b, Act::Relu, true)?,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let offsets = b.conv(&self.offset, x, None)?;
        let mask = b.conv(&self.modulator, x, None)?;
        b.deform(&self.deform, x, &offsets, &mask)
    }
}

/// Atrous spatial pyramid pooling with deformable branches. The 1x1
/// convolution over the five branches joined is a convolution of each,
/// the pooled one's spread over the map as where the others' sums start.
struct Aspp<B: Backend> {
    branches: Vec<Branch<B>>,
    pool: B::Conv,
    /// The joining convolution's part for the pooled branch.
    pooled: B::Conv,
    /// Its parts for the others, the last with the bias and the ReLU.
    joined: Vec<B::Conv>,
}

impl<B: Backend> Aspp<B> {
    fn new(b: &mut B, w: &dyn Source, name: &str) -> Result<Self, MlError> {
        let mut branches = vec![Branch::new(b, w, &format!("{name}.aspp1"), 1)?];
        for (i, kernel) in KERNELS.into_iter().enumerate() {
            branches.push(Branch::new(
                b,
                w,
                &format!("{name}.aspp_deforms.{i}"),
                kernel,
            )?);
        }
        let pool = Raw::read(
            w,
            &format!("{name}.global_avg_pool.1"),
            ConvSpec::square(INTER, BRANCH, 1, 1, 0),
            false,
        )?
        .norm(w, &format!("{name}.global_avg_pool.2"))?
        .build(b, Act::Relu, true)?;
        let parts = branches.len() + 1;
        let conv1 = Raw::read(
            w,
            &format!("{name}.conv1"),
            ConvSpec::square(BRANCH * parts, INTER, 1, 1, 0),
            false,
        )?
        .norm(w, &format!("{name}.bn1"))?;
        // The bias goes with the last branch's part, not the pooled one.
        let mut split = conv1.inputs(&vec![BRANCH; parts])?;
        let pooled = split.pop().ok_or(MlError::Shape)?;
        let last = split.len().saturating_sub(1);
        let joined = split
            .iter()
            .enumerate()
            .map(|(i, part)| {
                if i == last {
                    Raw {
                        bias: conv1.bias.clone(),
                        ..part.clone()
                    }
                    .build(b, Act::Relu, true)
                } else {
                    part.build(b, Act::None, false)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            branches,
            pool,
            pooled: pooled.build(b, Act::None, false)?,
            joined,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let pooled = mean(b, x)?;
        let pooled = b.conv(&self.pool, &pooled, None)?;
        let pooled = b.conv(&self.pooled, &pooled, None)?;
        let mut sum = b.resize(&pooled, s.h, s.w, Resize::Nearest)?;
        for (branch, conv) in self.branches.iter().zip(&self.joined) {
            let part = branch.forward(b, x)?;
            sum = b.conv(conv, &part, Some(&sum))?;
        }
        Ok(sum)
    }
}

/// A decoder block: a 3x3 convolution in (its batch norm and ReLU folded
/// in), the pyramid, and a 3x3 convolution out (its batch norm folded).
struct DecBlock<B: Backend> {
    conv_in: Parts<B>,
    aspp: Aspp<B>,
    conv_out: B::Conv,
}

impl<B: Backend> DecBlock<B> {
    /// Block `name` reading maps of `inputs` channels joined.
    fn new(
        b: &mut B,
        w: &dyn Source,
        name: &str,
        inputs: &[usize],
        outputs: usize,
    ) -> Result<Self, MlError> {
        let total = inputs.iter().sum();
        let conv_in = Raw::read(
            w,
            &format!("{name}.conv_in"),
            ConvSpec::square(total, INTER, 3, 1, 1),
            true,
        )?
        .norm(w, &format!("{name}.bn_in"))?;
        Ok(Self {
            conv_in: Parts::new(b, &conv_in, inputs, Act::Relu)?,
            aspp: Aspp::new(b, w, &format!("{name}.dec_att"))?,
            conv_out: Raw::read(
                w,
                &format!("{name}.conv_out"),
                ConvSpec::square(INTER, outputs, 3, 1, 1),
                true,
            )?
            .norm(w, &format!("{name}.bn_out"))?
            .build(b, Act::None, true)?,
        })
    }

    fn forward(&self, b: &mut B, parts: &[&B::Tensor]) -> Result<B::Tensor, MlError> {
        let x = self.conv_in.forward(b, parts, None)?;
        let x = self.aspp.forward(b, &x)?;
        b.conv(&self.conv_out, &x, None)
    }
}

/// Two 3x3 convolutions over the frame's tiles.
struct Simple<B: Backend> {
    conv1: B::Conv,
    conv_out: B::Conv,
}

fn simple_raw(
    w: &dyn Source,
    n: usize,
    inputs: usize,
    outputs: usize,
) -> Result<[Raw; 2], MlError> {
    let name = format!("decoder.ipt_blk{n}");
    Ok([
        Raw::read(
            w,
            &format!("{name}.conv1"),
            ConvSpec::square(inputs, INTER, 3, 1, 1),
            true,
        )?,
        Raw::read(
            w,
            &format!("{name}.conv_out"),
            ConvSpec::square(INTER, outputs, 3, 1, 1),
            true,
        )?,
    ])
}

impl<B: Backend> Simple<B> {
    fn new(
        b: &mut B,
        w: &dyn Source,
        n: usize,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, MlError> {
        let [conv1, conv_out] = simple_raw(w, n, inputs, outputs)?;
        Ok(Self {
            conv1: conv1.build(b, Act::None, true)?,
            conv_out: conv_out.build(b, Act::None, true)?,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let y = b.conv(&self.conv1, x, None)?;
        b.conv(&self.conv_out, &y, None)
    }
}

/// Where a decoder step's edges are, as a gate on its answer.
struct Gate<B: Backend> {
    /// Its batch norm and ReLU folded in.
    conv: B::Conv,
    /// Its sigmoid fused.
    attn: B::Conv,
}

impl<B: Backend> Gate<B> {
    fn new(b: &mut B, w: &dyn Source, n: usize, inputs: usize) -> Result<Self, MlError> {
        Ok(Self {
            conv: Raw::read(
                w,
                &format!("decoder.gdt_convs_{n}.0"),
                ConvSpec::square(inputs, GRADIENT, 3, 1, 1),
                true,
            )?
            .norm(w, &format!("decoder.gdt_convs_{n}.1"))?
            .build(b, Act::Relu, true)?,
            attn: Raw::read(
                w,
                &format!("decoder.gdt_convs_attn_{n}.0"),
                ConvSpec::square(GRADIENT, 1, 1, 1, 0),
                true,
            )?
            .build(b, Act::Sigmoid, true)?,
        })
    }

    /// `x` gated by where its edges are.
    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let edges = b.conv(&self.conv, x, None)?;
        let gate = b.conv(&self.attn, &edges, None)?;
        b.binary(Binary::Mul, x, &gate)
    }
}

/// A lateral 1x1 convolution of a level, the full reading's half of its
/// channels and the half reading's apart. The half reading's part runs on
/// the half reading's own map, before the resize the level makes of it,
/// which is the size of the step above: the two are resized together.
struct Lateral<B: Backend> {
    full: B::Conv,
    half: B::Conv,
}

impl<B: Backend> Lateral<B> {
    fn new(b: &mut B, w: &dyn Source, n: usize, channels: usize) -> Result<Self, MlError> {
        let raw = Raw::read(
            w,
            &format!("decoder.lateral_block{n}.conv"),
            ConvSpec::square(channels, channels, 1, 1, 0),
            true,
        )?;
        let [full, half] = <[Raw; 2]>::try_from(raw.inputs(&[channels / 2, channels / 2])?)
            .map_err(|_| MlError::Shape)?;
        // The bias goes with the full reading's part, added once.
        let full = Raw {
            bias: raw.bias.clone(),
            ..full
        };
        Ok(Self {
            full: full.build(b, Act::None, true)?,
            half: half.build(b, Act::None, false)?,
        })
    }

    /// The step above's answer `above` resized to `full`'s size and added
    /// to the level's lateral convolution.
    fn forward(
        &self,
        b: &mut B,
        full: &B::Tensor,
        half: &B::Tensor,
        above: &B::Tensor,
    ) -> Result<B::Tensor, MlError> {
        let s = b.shape(full);
        let both = b.conv(&self.half, half, Some(above))?;
        let both = resize(b, &both, s.h, s.w)?;
        b.conv(&self.full, full, Some(&both))
    }
}

/// The mean of each channel of `x`, `[1, 1, 1, c]`. On a map whose sides
/// are whole numbers of 16, the means of its 16 by 16 squares first: their
/// mean is the mean, and the work spreads over many short sums.
fn mean<B: Backend>(b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    if s.h.is_multiple_of(16) && s.w.is_multiple_of(16) && s.h * s.w > 256 {
        let squares = b.mean_pool(x, s.h / 16, s.w / 16)?;
        return b.mean_pool(&squares, 1, 1);
    }
    b.mean_pool(x, 1, 1)
}

/// A 3 by 3 convolution to one channel, `v`, as two: a 1x1 convolution
/// giving each of its nine taps a channel, then a 3x3 one adding each
/// tap's channel from its place, with `v`'s bias.
fn taps_apart(v: &Raw) -> Result<[Raw; 2], MlError> {
    let spec = v.spec;
    if spec.kernel != (3, 3) || spec.outputs != 1 || spec.groups != 1 {
        return Err(MlError::Shape);
    }
    let taps = 9;
    let c = spec.inputs;
    // `v` is `[1, c, 3, 3]`: input channel by tap.
    let mut weight = vec![0.0; taps * c];
    for (at, value) in v.weight.iter().enumerate() {
        let (channel, tap) = (at / taps, at % taps);
        if let Some(slot) = weight.get_mut(tap * c + channel) {
            *slot = *value;
        }
    }
    let split = Raw {
        spec: ConvSpec::square(c, taps, 1, 1, 0),
        weight,
        bias: vec![0.0; taps],
    };
    let mut gather = vec![0.0; taps * taps];
    for tap in 0..taps {
        if let Some(slot) = gather.get_mut(tap * taps + tap) {
            *slot = 1.0;
        }
    }
    let gather = Raw {
        spec: ConvSpec::square(taps, 1, 3, 1, 1),
        weight: gather,
        bias: v.bias.clone(),
    };
    Ok([split, gather])
}

/// `x` resized to `h` by `w`, corners on corners.
fn resize<B: Backend>(b: &mut B, x: &B::Tensor, h: usize, w: usize) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    if (s.h, s.w) == (h, w) {
        return Ok(x.clone());
    }
    b.resize(x, h, w, CORNERS)
}

/// The frame cut into a `grid` by `grid` of tiles laid over each other as
/// channels: channel, then tile row, then tile column.
fn tiles<B: Backend>(b: &mut B, x: &B::Tensor, grid: usize) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    if grid == 1 {
        return Ok(x.clone());
    }
    if grid == 0 || !s.h.is_multiple_of(grid) || !s.w.is_multiple_of(grid) || s.n != 1 {
        return Err(MlError::Shape);
    }
    let (h, w) = (s.h / grid, s.w / grid);
    b.permute(
        x,
        [grid, h, grid, w, s.c, 1],
        [1, 3, 4, 0, 2, 5],
        Shape::image(h, w, s.c * grid * grid),
    )
}

/// BiRefNet_lite, its weights packed for one backend.
pub(crate) struct Net<B: Backend> {
    bb: Swin<B>,
    squeeze: DecBlock<B>,
    /// The frame's tiles at each step, deepest first.
    ipt: [Simple<B>; 4],
    blocks: [DecBlock<B>; 4],
    gates: [Gate<B>; 3],
    laterals: [Lateral<B>; 3],
    /// The last convolution's part for the decoder's answer.
    out_decoder: B::Conv,
    /// The frame's two convolutions and the last convolution's part for
    /// them, as a convolution of the frame giving each of the second's nine
    /// taps a channel...
    out_taps: B::Conv,
    /// ...and their nine channels added, each from its tap, with the bias
    /// and the sigmoid. No 64-channel map of the frame's size is made.
    out_frame: B::Conv,
}

impl<B: Backend> Net<B> {
    /// The model from `w`, named as the published weights name it.
    pub(crate) fn new(b: &mut B, w: &dyn Source) -> Result<Self, MlError> {
        let [c0, c1, c2, c3] = CHANNELS;
        // The deepest level also carries the three above it, brought down.
        let squeeze = DecBlock::new(b, w, "squeeze_module.0", &[c0 + c1 + c2 + c3], c0)?;
        let ipt = [
            Simple::new(b, w, 5, 3 << 10, c0 / 8)?,
            Simple::new(b, w, 4, 3 << 8, c0 / 8)?,
            Simple::new(b, w, 3, 3 << 6, c1 / 8)?,
            Simple::new(b, w, 2, 3 << 4, c2 / 8)?,
        ];
        let block = |b: &mut B, n: usize, inputs: &[usize], outputs: usize| {
            DecBlock::new(b, w, &format!("decoder.decoder_block{n}"), inputs, outputs)
        };
        let blocks = [
            block(b, 4, &[c0, c0 / 8], c1)?,
            block(b, 3, &[c1, c0 / 8], c2)?,
            block(b, 2, &[c2, c1 / 8], c3)?,
            block(b, 1, &[c3, c2 / 8], c3 / 2)?,
        ];
        let gates = [
            Gate::new(b, w, 4, c1)?,
            Gate::new(b, w, 3, c2)?,
            Gate::new(b, w, 2, c3)?,
        ];
        let laterals = [
            Lateral::new(b, w, 4, c1)?,
            Lateral::new(b, w, 3, c2)?,
            Lateral::new(b, w, 2, c3)?,
        ];
        let out = Raw::read(
            w,
            "decoder.conv_out1.0",
            ConvSpec::square(c3 / 2 + c3 / 8, 1, 1, 1, 0),
            true,
        )?;
        let [decoder, frame] =
            <[Raw; 2]>::try_from(out.inputs(&[c3 / 2, c3 / 8])?).map_err(|_| MlError::Shape)?;
        // The decoder's part runs before the resize to the frame's size,
        // with no bias: the frame's part carries it.
        let [first, last] = simple_raw(w, 1, 3, c3 / 8)?;
        let [taps, gather] = taps_apart(&frame.after(&last)?)?;
        Ok(Self {
            bb: Swin::new(b, w)?,
            squeeze,
            ipt,
            blocks,
            gates,
            laterals,
            out_decoder: decoder.build(b, Act::None, false)?,
            out_taps: taps.after(&first)?.build(b, Act::None, true)?,
            out_frame: gather.build(b, Act::Sigmoid, true)?,
        })
    }

    /// The share of each pixel kept, `[1, side, side, 1]`, for a
    /// normalized square frame, channels last, whose side is a whole
    /// number of [`MATTING_MULTIPLE`].
    pub(crate) fn forward(
        &self,
        b: &mut B,
        x: &B::Tensor,
        masks: &mut Masks<B>,
    ) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let full = self.bb.forward(b, x, masks)?;
        let small = b.resize(x, s.h / 2, s.w / 2, CORNERS)?;
        let half = self.bb.forward(b, &small, masks)?;
        let ([f1, f2, f3, f4], [h1, h2, h3, h4]) = (
            <[B::Tensor; 4]>::try_from(full).map_err(|_| MlError::Shape)?,
            <[B::Tensor; 4]>::try_from(half).map_err(|_| MlError::Shape)?,
        );
        let deep = b.shape(&f4);
        // The deepest level and the three above it brought down to it,
        // each level the full reading beside the half one at its size.
        let mut parts = Vec::with_capacity(8);
        for (full, half) in [(&f1, &h1), (&f2, &h2), (&f3, &h3)] {
            let level = b.shape(full);
            let half = resize(b, half, level.h, level.w)?;
            parts.push(resize(b, full, deep.h, deep.w)?);
            parts.push(resize(b, &half, deep.h, deep.w)?);
        }
        parts.push(f4.clone());
        parts.push(resize(b, &h4, deep.h, deep.w)?);
        let joined = b.concat(&parts.iter().collect::<Vec<_>>())?;
        drop(parts);
        let x4 = self.squeeze.forward(b, &[&joined])?;
        drop(joined);

        let [ipt5, ipt4, ipt3, ipt2] = &self.ipt;
        let [block4, block3, block2, block1] = &self.blocks;
        let [gate4, gate3, gate2] = &self.gates;
        let [lateral4, lateral3, lateral2] = &self.laterals;
        let grid = |level: &B::Tensor, b: &mut B| s.h / b.shape(level).h.max(1);

        let g = grid(&f4, b);
        let cut = tiles(b, x, g)?;
        let p = ipt5.forward(b, &cut)?;
        let d = block4.forward(b, &[&x4, &p])?;
        let p4 = gate4.forward(b, &d)?;

        let p3 = lateral4.forward(b, &f3, &h3, &p4)?;
        let g = grid(&f3, b);
        let cut = tiles(b, x, g)?;
        let p = ipt4.forward(b, &cut)?;
        let d = block3.forward(b, &[&p3, &p])?;
        let p3 = gate3.forward(b, &d)?;

        let p2 = lateral3.forward(b, &f2, &h2, &p3)?;
        let g = grid(&f2, b);
        let cut = tiles(b, x, g)?;
        let p = ipt3.forward(b, &cut)?;
        let d = block2.forward(b, &[&p2, &p])?;
        let p2 = gate2.forward(b, &d)?;

        let p1 = lateral2.forward(b, &f1, &h1, &p2)?;
        let g = grid(&f1, b);
        let cut = tiles(b, x, g)?;
        let p = ipt2.forward(b, &cut)?;
        let p1 = block1.forward(b, &[&p1, &p])?;

        let answer = b.conv(&self.out_decoder, &p1, None)?;
        let answer = resize(b, &answer, s.h, s.w)?;
        let taps = b.conv(&self.out_taps, x, None)?;
        b.conv(&self.out_frame, &taps, Some(&answer))
    }
}

/// The model built for one processor, with the masks it has made there.
enum Built {
    Cpu {
        net: Box<Net<Cpu>>,
        masks: Masks<Cpu>,
    },
    Gpu {
        gpu: Arc<Gpu>,
        half: Half,
        net: Box<Net<GpuGraph>>,
        masks: Masks<GpuGraph>,
    },
}

/// BiRefNet_lite, loaded on one processor.
pub struct Matting {
    built: Built,
    side: u32,
    id: String,
}

impl Matting {
    /// Loads [`MATTING_WEIGHTS`] from the folder `weights`, to read frames
    /// at [`MATTING_SIDE`].
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        Self::load_at(weights, compute, MATTING_SIDE)
    }

    /// [`Self::load`] reading at `side`, a whole number of
    /// [`MATTING_MULTIPLE`] from 256 to 2048: less detail in less time.
    pub fn load_at(weights: &Path, compute: Compute, side: u32) -> Result<Self, VisionError> {
        check_side(side)?;
        let path = weights.join(MATTING_WEIGHTS);
        let refused = |message: String| VisionError::Weights {
            path: path.clone(),
            message,
        };
        if !path.is_file() {
            return Err(refused("missing".into()));
        }
        let file = read_weights(&path, "").map_err(|error| refused(error.to_string()))?;
        Self::from(&file, compute, side).map_err(|error| match error {
            VisionError::Model { message } => refused(message),
            other => other,
        })
    }

    /// The model from weights by name, built for `compute`, reading at
    /// `side`.
    pub(crate) fn from(
        weights: &dyn Source,
        compute: Compute,
        side: u32,
    ) -> Result<Self, VisionError> {
        check_side(side)?;
        let built = match Place::of(compute, Half::ALL)? {
            Place::Cpu => Built::Cpu {
                net: Box::new(Net::new(&mut Cpu, weights).map_err(model_error)?),
                masks: Masks::new(),
            },
            Place::Gpu { gpu, half } => {
                let mut b = Place::graph(&gpu, half);
                let net = Net::new(&mut b, weights).map_err(model_error)?;
                b.flush();
                Built::Gpu {
                    gpu,
                    half,
                    net: Box::new(net),
                    masks: Masks::new(),
                }
            }
        };
        Ok(Self {
            built,
            side,
            id: format!("birefnet-lite-{side}"),
        })
    }

    /// The square side frames are read at.
    #[must_use]
    pub fn side(&self) -> u32 {
        self.side
    }

    /// The share of each pixel kept, `side` by `side`, for `image`.
    #[cfg(test)]
    fn kept(&mut self, image: &Image<'_>) -> Result<Vec<f32>, VisionError> {
        self.kept_at(image, None)
    }

    /// What [`Self::kept`] gives, scaled to `size` (height, width) on the
    /// model's processor before it is read, when there is a size.
    fn kept_at(
        &mut self,
        image: &Image<'_>,
        size: Option<(usize, usize)>,
    ) -> Result<Vec<f32>, VisionError> {
        matte_frame::check(image)?;
        let side = self.side as usize;
        let values = matte_frame::pixels(image, (self.side, self.side), MEAN, SPREAD)?;
        let shape = Shape::image(side, side, 3);
        match &mut self.built {
            Built::Cpu { net, masks } => run_at(&mut Cpu, net, masks, &values, shape, size),
            Built::Gpu {
                gpu,
                half,
                net,
                masks,
            } => run_at(
                &mut Place::graph(gpu, *half),
                net,
                masks,
                &values,
                shape,
                size,
            ),
        }
        .map_err(model_error)
    }
}

/// Where a run of the model reading at `side` goes on this machine's GPU,
/// as lines of text: the run unwaited (recording, submitting, the whole),
/// then how much longer the whole run takes when each kind of operation
/// runs twice, which is that kind's share without the cost of waiting for
/// each operation. On a made-up frame; the model's weights from `dir`.
///
/// # Errors
///
/// Why the weights or the GPU could not be used.
pub fn profile(dir: &Path, side: u32) -> Result<String, VisionError> {
    use std::fmt::Write as _;
    use std::time::{Duration, Instant};
    check_side(side)?;
    let weights =
        read_weights(&dir.join(MATTING_WEIGHTS), "").map_err(|error| VisionError::Model {
            message: error.to_string(),
        })?;
    let gpu = Gpu::shared().map_err(|error| VisionError::Model {
        message: error.to_string(),
    })?;
    let n = side as usize;
    let rgb: Vec<u8> = (0..n * n * 3).map(|i| ((i * 37) % 251) as u8).collect();
    let image = Image {
        width: side,
        height: side,
        rgb: &rgb,
    };
    let values = matte_frame::pixels(&image, (side, side), MEAN, SPREAD)?;
    let shape = Shape::image(n, n, 3);
    let mut out = String::new();
    {
        let mut plain = Place::graph(&gpu, Half::ALL);
        let net = Net::new(&mut plain, &weights).map_err(model_error)?;
        let mut masks = Masks::new();
        for run in 0..4 {
            let started = Instant::now();
            let x = plain.tensor(&values, shape).map_err(model_error)?;
            let before = plain.dispatches();
            let kept = net
                .forward(&mut plain, &x, &mut masks)
                .map_err(model_error)?;
            let recorded = started.elapsed();
            let dispatches = plain.dispatches() - before;
            plain.flush();
            let submitted = started.elapsed();
            plain.read(&kept).map_err(model_error)?;
            if run > 0 {
                let _ = writeln!(
                    out,
                    "{side}: {dispatches} dispatches recorded in {recorded:.1?}, submitted in {submitted:.1?}, ran in {:.1?}",
                    started.elapsed()
                );
            }
        }
    }
    let mut graph = Place::graph(&gpu, Half::ALL);
    let sync = graph
        .tensor(&[0.0], Shape::image(1, 1, 1))
        .map_err(model_error)?;
    let mut b = crate::timed::Timed {
        b: &mut graph,
        sync,
        spent: Default::default(),
        double: None,
    };
    let net = Net::new(&mut b, &weights).map_err(model_error)?;
    let mut masks = Masks::new();
    let kinds = [
        "nothing",
        "permute",
        "layer norm",
        "pad",
        "roll",
        "crop",
        "resize",
        "softmax",
        "matmul",
        "attention",
        "binary",
        "mean pool",
        "concat",
        "conv 1x1",
        "conv 3x3",
        "conv 7x7",
        "deform",
    ];
    let mut plain = Duration::ZERO;
    for kind in kinds {
        b.double = Some(kind);
        let mut fastest = Duration::MAX;
        for _ in 0..4 {
            let started = Instant::now();
            run_on(&mut b, &net, &mut masks, &values, shape).map_err(model_error)?;
            fastest = fastest.min(started.elapsed());
        }
        if kind == "nothing" {
            plain = fastest;
            let _ = writeln!(
                out,
                "{side}: fastest whole run {plain:.1?}; each kind run twice adds:"
            );
        } else {
            let _ = writeln!(
                out,
                "{side}:   {kind}: {:.1?}",
                fastest.saturating_sub(plain)
            );
        }
    }
    Ok(out)
}

fn run_on<B: Backend>(
    b: &mut B,
    net: &Net<B>,
    masks: &mut Masks<B>,
    values: &[f32],
    shape: Shape,
) -> Result<Vec<f32>, MlError> {
    run_at(b, net, masks, values, shape, None)
}

/// [`run_on`], the share kept scaled to `size` (height, width) bilinearly
/// with half-pixel centres, as PyTorch's `interpolate(...,
/// align_corners=False)`, before it is read: the frame's size, on the GPU
/// in place of the CPU.
fn run_at<B: Backend>(
    b: &mut B,
    net: &Net<B>,
    masks: &mut Masks<B>,
    values: &[f32],
    shape: Shape,
    size: Option<(usize, usize)>,
) -> Result<Vec<f32>, MlError> {
    let x = b.tensor(values, shape)?;
    let mut kept = net.forward(b, &x, masks)?;
    let s = b.shape(&kept);
    if let Some((h, w)) = size
        && (s.h, s.w) != (h, w)
    {
        let bilinear = Resize::Bilinear {
            align_corners: false,
        };
        kept = b.resize(&kept, h, w, bilinear)?;
    }
    b.read(&kept)
}

fn check_side(side: u32) -> Result<(), VisionError> {
    if !side.is_multiple_of(MATTING_MULTIPLE) || !(256..=2048).contains(&side) {
        return Err(VisionError::Model {
            message: format!(
                "BiRefNet reads squares of 256 to 2048 pixels in steps of {MATTING_MULTIPLE}, not {side}"
            ),
        });
    }
    Ok(())
}

impl Matter for Matting {
    fn id(&self) -> &str {
        &self.id
    }

    fn matte(&mut self, image: &Image<'_>) -> Result<Matte, VisionError> {
        let size = (image.height as usize, image.width as usize);
        let kept = self.kept_at(image, Some(size))?;
        crate::matte_net::matte(&kept, image.width, image.height)
    }
}

#[cfg(test)]
mod tests;
