//! Following what the user picked through a clip: SAM 2.1 hiera tiny on
//! cutlass-ml, Custom removal's [`Follower`].
//!
//! A Hiera transformer reads each frame, squeezed to a square of
//! [`FOLLOW_SIDE`], into features at three sizes. On a frame the user
//! prompted, clicks become tokens and a painted mask a map, and a two-way
//! transformer between them and the features answers with a mask. On every
//! other frame the features first look back, through four layers of
//! attention, at what the model remembers: the masks it made on the
//! prompted frames and on the six frames before this one, each squeezed by a
//! memory encoder to 64 channels, and a pointer token for the object from
//! each of up to sixteen frames. Then the same decoder answers with no
//! prompt. About 39 million weights, Apache-2.0.
//!
//! One object is followed at a time. The model remembers the frames it was
//! given in order, so each run starts with [`Follower::reset`] and a
//! prompted frame, and frames come one after another as the clip plays.
//!
//! The matte is the model's own soft answer: the sigmoid of its mask
//! logits, scaled from 256 a side to the frame's size.
//!
//! The weights are read from `model.safetensors` as transformers publishes
//! it. Each attention's scale is folded into its query weights, the neck's
//! two finest convolutions into the decoder's convolutions that read them,
//! and the decoder's image positions into its projections as the model
//! loads. Everything runs in 32-bit floats, on the CPU or the GPU; what is
//! remembered of each frame is kept on the CPU, rounded to bfloat16 as the
//! model keeps it.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Fill, Post, Resize, Shape};
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error, read_weights};
use crate::matte_frame;
use crate::{Follower, Image, Matte, Prompt, VisionError};

/// The weights, in the folder passed to [`FollowModel::load`]: the
/// `model.safetensors` transformers publishes, under this name.
pub const FOLLOW_WEIGHTS: &str = "sam2.1_hiera_tiny.safetensors";

/// The side of the square the model reads every frame at.
pub const FOLLOW_SIDE: u32 = 1024;

/// The model and the size it reads at, as [`Follower::id`] gives it.
pub const FOLLOW_MODEL: &str = "sam2.1-hiera-tiny-1024";

/// ImageNet's mean and spread, which the model was trained on.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];
/// Hiera-T: each stage's width, blocks, heads and window, and the blocks
/// that look at the whole frame instead of a window.
const DIMS: [usize; 4] = [96, 192, 384, 768];
const BLOCKS: [usize; 4] = [1, 2, 7, 2];
const HEADS: [usize; 4] = [1, 2, 4, 8];
const WINDOWS: [usize; 4] = [8, 4, 14, 7];
const GLOBAL: [usize; 3] = [5, 7, 9];
/// The window position embedding's own size, scaled to the first stage.
const BACKGROUND: usize = 7;
/// The width of the features, prompts and decoder.
const HIDDEN: usize = 256;
/// The width of a memory.
const MEM: usize = 64;
/// The deepest level has a token for each this many pixels a side, and
/// the decoder's masks a pixel for each this many.
const TOKEN: usize = 16;
const PIXEL: usize = 4;
/// Masks remembered: the prompted frames, and this many frames less one
/// before the current one.
const MEMORIES: usize = 7;
/// Object pointers looked back over, the current frame's place included.
const POINTERS: usize = 16;
/// What a mask is set to where the model sees no object.
const NO_OBJECT: f32 = -1024.0;
/// A single mask is kept when its area hardly moves as its edge moves by
/// this much, by this share; otherwise the best of the three others.
const STABILITY_DELTA: f32 = 0.05;
const STABILITY: f32 = 0.98;
/// Mask logits for a mask the user gave, and the memory's view of a mask.
const MASK_SCALE: f32 = 20.0;
const MASK_BIAS: f32 = -10.0;
/// The decoder's attention heads, and its four masks.
const DECODER_HEADS: usize = 8;
const MASKS: usize = 4;
/// The layer norms' epsilon: Hiera's and the channel norms', and the
/// transformers'.
const NORM_EPS: f32 = 1e-6;
const LN_EPS: f32 = 1e-5;

/// A square window stepping by `stride`, padded as SAM 2's convolutions
/// are: half the window, or nothing when the steps tile the input.
fn square(inputs: usize, outputs: usize, kernel: usize, stride: usize) -> ConvSpec {
    let pad = if stride == kernel { 0 } else { kernel / 2 };
    ConvSpec::square(inputs, outputs, kernel, stride, pad)
}

/// A convolution as PyTorch stores it, with its bias.
fn conv<B: Backend>(
    b: &mut B,
    w: &dyn Source,
    name: &str,
    spec: ConvSpec,
    post: Post,
) -> Result<B::Conv, MlError> {
    let (k0, k1) = spec.kernel;
    let shape = if spec.transposed {
        [spec.inputs, spec.outputs / spec.groups, k0, k1]
    } else {
        [spec.outputs, spec.inputs / spec.groups, k0, k1]
    };
    let weight = w.get(&format!("{name}.weight"), &shape)?;
    let bias = w.get(&format!("{name}.bias"), &[spec.outputs])?;
    b.conv_weights(spec, weight, Some(bias), post)
}

/// A linear layer as a 1 by 1 convolution.
fn linear<B: Backend>(
    b: &mut B,
    w: &dyn Source,
    name: &str,
    (inputs, outputs): (usize, usize),
    act: Act,
) -> Result<B::Conv, MlError> {
    let weight = w.get(&format!("{name}.weight"), &[outputs, inputs])?;
    let bias = w.get(&format!("{name}.bias"), &[outputs])?;
    let spec = ConvSpec::square(inputs, outputs, 1, 1, 0);
    b.conv_weights(spec, weight, Some(bias), Post::act(act))
}

/// SAM 2's MLP of `layers` linear layers (`proj_in`, `layers.*`,
/// `proj_out`), a ReLU between each, `last` after the last.
fn mlp<B: Backend>(
    b: &mut B,
    w: &dyn Source,
    name: &str,
    (inputs, hidden, outputs): (usize, usize, usize),
    layers: usize,
    last: Act,
) -> Result<Vec<B::Conv>, MlError> {
    let mut convs = vec![linear(
        b,
        w,
        &format!("{name}.proj_in"),
        (inputs, hidden),
        Act::Relu,
    )?];
    for layer in 0..layers.saturating_sub(2) {
        let name = format!("{name}.layers.{layer}");
        convs.push(linear(b, w, &name, (hidden, hidden), Act::Relu)?);
    }
    convs.push(linear(
        b,
        w,
        &format!("{name}.proj_out"),
        (hidden, outputs),
        last,
    )?);
    Ok(convs)
}

/// `convs` one after another.
fn chain<B: Backend>(b: &mut B, convs: &[B::Conv], x: &B::Tensor) -> Result<B::Tensor, MlError> {
    let mut x = x.clone();
    for conv in convs {
        x = b.conv(conv, &x, None)?;
    }
    Ok(x)
}

/// A layer norm's weight and bias.
struct Norm<B: Backend> {
    weight: B::Tensor,
    bias: B::Tensor,
    eps: f32,
}

impl<B: Backend> Norm<B> {
    fn new(b: &mut B, w: &dyn Source, name: &str, c: usize, eps: f32) -> Result<Self, MlError> {
        let weight = w.get(&format!("{name}.weight"), &[c])?;
        let bias = w.get(&format!("{name}.bias"), &[c])?;
        Ok(Self {
            weight: b.tensor(weight, Shape::new(1, 1, 1, c))?,
            bias: b.tensor(bias, Shape::new(1, 1, 1, c))?,
            eps,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        b.layer_norm(x, &self.weight, &self.bias, self.eps)
    }
}

/// `x`, `n` groups of `rows` tokens with `heads` heads side by side, as
/// `n` groups of `heads` maps of `rows` tokens.
fn split<B: Backend>(b: &mut B, x: &B::Tensor, heads: usize) -> Result<B::Tensor, MlError> {
    if heads == 1 {
        return Ok(x.clone());
    }
    let s = b.shape(x);
    let width = s.c / heads;
    b.permute(
        x,
        [s.n, s.w, heads, width, 1, 1],
        [0, 2, 1, 3, 4, 5],
        Shape::new(s.n, heads, s.w, width),
    )
}

/// The inverse of [`split`].
fn join<B: Backend>(b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    if s.h == 1 {
        return Ok(x.clone());
    }
    b.permute(
        x,
        [s.n, s.h, s.w, s.c, 1, 1],
        [0, 2, 1, 3, 4, 5],
        Shape::new(s.n, 1, s.w, s.h * s.c),
    )
}

/// Attention of `q` (`n x 1 x queries x c`, the scale already in it) to
/// `k` and `v` (`n x 1 x keys x c`), `heads` heads side by side in the
/// channels.
fn attention<B: Backend>(
    b: &mut B,
    q: &B::Tensor,
    k: &B::Tensor,
    v: &B::Tensor,
    heads: usize,
) -> Result<B::Tensor, MlError> {
    let q = split(b, q, heads)?;
    let k = split(b, k, heads)?;
    let v = split(b, v, heads)?;
    let out = b.attention(&q, &k, &v, &[])?;
    join(b, &out)
}

/// Which stage block `index` is in, and whether it starts the stage.
fn stage_of(index: usize) -> (usize, bool) {
    let mut start = 0;
    for (stage, blocks) in BLOCKS.iter().enumerate() {
        if index < start + blocks {
            return (stage, index == start);
        }
        start += blocks;
    }
    (BLOCKS.len() - 1, false)
}

/// The last block of each stage, whose output the neck reads.
fn stage_ends() -> [usize; 4] {
    let mut ends = [0; 4];
    let mut sum = 0;
    for (end, blocks) in ends.iter_mut().zip(BLOCKS) {
        sum += blocks;
        *end = sum - 1;
    }
    ends
}

/// `x` (`1 x h x w x c`) padded with zeros at the bottom and right to
/// whole windows of `size`, as `windows x size x size x c`, and how many
/// windows down and across.
fn windows<B: Backend>(
    b: &mut B,
    x: &B::Tensor,
    size: usize,
) -> Result<(B::Tensor, (usize, usize)), MlError> {
    let s = b.shape(x);
    let (ph, pw) = (s.h.next_multiple_of(size), s.w.next_multiple_of(size));
    let padded = if (ph, pw) == (s.h, s.w) {
        x.clone()
    } else {
        b.pad(x, [0, 0, ph - s.h, pw - s.w], Fill::Zeros)?
    };
    let (nh, nw) = (ph / size, pw / size);
    let windows = b.permute(
        &padded,
        [nh, size, nw, size, s.c, 1],
        [0, 2, 1, 3, 4, 5],
        Shape::new(nh * nw, size, size, s.c),
    )?;
    Ok((windows, (nh, nw)))
}

/// Windows (`count x size x size x c`, `nh` down and `nw` across) put
/// back together, cut to `h` by `w`.
fn unwindows<B: Backend>(
    b: &mut B,
    x: &B::Tensor,
    (nh, nw): (usize, usize),
    (h, w): (usize, usize),
) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    let image = b.permute(
        x,
        [nh, nw, s.h, s.w, s.c, 1],
        [0, 2, 1, 3, 4, 5],
        Shape::new(1, nh * s.h, nw * s.w, s.c),
    )?;
    if (nh * s.h, nw * s.w) == (h, w) {
        Ok(image)
    } else {
        b.crop(&image, 0, 0, h, w)
    }
}

/// One of Hiera's blocks: attention within windows (or over the whole
/// map), its queries pooled by two where a stage starts, then an MLP.
struct HieraBlock<B: Backend> {
    dim: usize,
    heads: usize,
    /// The window's side, 0 for the whole map.
    window: usize,
    pooled: bool,
    norm1: Norm<B>,
    /// The queries (times the attention's scale), keys and values.
    qkv: [B::Conv; 3],
    proj: B::Conv,
    /// Widens the residual where a stage starts.
    widen: Option<B::Conv>,
    norm2: Norm<B>,
    fc1: B::Conv,
    fc2: B::Conv,
}

impl<B: Backend> HieraBlock<B> {
    fn new(b: &mut B, w: &dyn Source, index: usize) -> Result<Self, MlError> {
        let (stage, first) = stage_of(index);
        let dim = DIMS[stage];
        let pooled = stage > 0 && first;
        let input = if pooled { DIMS[stage - 1] } else { dim };
        let window = if GLOBAL.contains(&index) {
            0
        } else if pooled {
            WINDOWS[stage - 1]
        } else {
            WINDOWS[stage]
        };
        let heads = HEADS[stage];
        let name = format!("vision_encoder.backbone.blocks.{index}");
        // The rows are the queries, keys and values, each its heads in turn.
        let weight = w.get(&format!("{name}.attn.qkv.weight"), &[3 * dim, input])?;
        let bias = w.get(&format!("{name}.attn.qkv.bias"), &[3 * dim])?;
        let scale = 1.0 / ((dim / heads) as f32).sqrt();
        let spec = ConvSpec::square(input, dim, 1, 1, 0);
        let mut part = |which: usize, factor: f32| {
            let rows = which * dim..(which + 1) * dim;
            let ws: Vec<f32> = weight[rows.start * input..rows.end * input]
                .iter()
                .map(|v| v * factor)
                .collect();
            let bs: Vec<f32> = bias[rows].iter().map(|v| v * factor).collect();
            b.conv_weights(spec, &ws, Some(&bs), Post::default())
        };
        let qkv = [part(0, scale)?, part(1, 1.0)?, part(2, 1.0)?];
        let widen = if input == dim {
            None
        } else {
            Some(linear(
                b,
                w,
                &format!("{name}.proj"),
                (input, dim),
                Act::None,
            )?)
        };
        Ok(Self {
            dim,
            heads,
            window,
            pooled,
            norm1: Norm::new(b, w, &format!("{name}.layer_norm1"), input, NORM_EPS)?,
            qkv,
            proj: linear(b, w, &format!("{name}.attn.proj"), (dim, dim), Act::None)?,
            widen,
            norm2: Norm::new(b, w, &format!("{name}.layer_norm2"), dim, NORM_EPS)?,
            fc1: linear(
                b,
                w,
                &format!("{name}.mlp.proj_in"),
                (dim, 4 * dim),
                Act::Gelu,
            )?,
            fc2: linear(
                b,
                w,
                &format!("{name}.mlp.proj_out"),
                (4 * dim, dim),
                Act::None,
            )?,
        })
    }

    /// The queries, keys and values of `x` (maps channels last), the
    /// queries pooled by two where the stage starts, each as groups of
    /// tokens.
    fn project(&self, b: &mut B, x: &B::Tensor) -> Result<[B::Tensor; 3], MlError> {
        let [q, k, v] = &self.qkv;
        let mut q = b.conv(q, x, None)?;
        if self.pooled {
            q = b.max_pool(&q, (2, 2), (2, 2), [0; 4])?;
        }
        let k = b.conv(k, x, None)?;
        let v = b.conv(v, x, None)?;
        let tokens = |b: &mut B, t: &B::Tensor| {
            let s = b.shape(t);
            b.reshape(t, Shape::new(s.n, 1, s.h * s.w, s.c))
        };
        Ok([tokens(b, &q)?, tokens(b, &k)?, tokens(b, &v)?])
    }

    /// `x` is `1 x h x w x c`.
    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let normed = self.norm1.forward(b, x)?;
        let residual = match &self.widen {
            Some(widen) => {
                let wide = b.conv(widen, &normed, None)?;
                b.max_pool(&wide, (2, 2), (2, 2), [0; 4])?
            }
            None => x.clone(),
        };
        let (oh, ow) = if self.pooled {
            (s.h / 2, s.w / 2)
        } else {
            (s.h, s.w)
        };
        let attended = if self.window == 0 {
            let [q, k, v] = self.project(b, &normed)?;
            let out = attention(b, &q, &k, &v, self.heads)?;
            b.reshape(&out, Shape::image(oh, ow, self.dim))?
        } else {
            let (cut, grid) = windows(b, &normed, self.window)?;
            let count = grid.0 * grid.1;
            let [q, k, v] = self.project(b, &cut)?;
            let out = attention(b, &q, &k, &v, self.heads)?;
            let side = if self.pooled {
                self.window / 2
            } else {
                self.window
            };
            let out = b.reshape(&out, Shape::new(count, side, side, self.dim))?;
            unwindows(b, &out, grid, (oh, ow))?
        };
        // The projection reads each token alone, so it runs after the
        // windows are put back, with the residual added.
        let x = b.conv(&self.proj, &attended, Some(&residual))?;
        let normed = self.norm2.forward(b, &x)?;
        let hidden = b.conv(&self.fc1, &normed, None)?;
        b.conv(&self.fc2, &hidden, Some(&x))
    }
}

/// What the image encoder makes of a frame, channels last: the decoder's
/// two finer levels, already narrowed, and the deepest level as it is.
struct Features<B: Backend> {
    s0: B::Tensor,
    s1: B::Tensor,
    top: B::Tensor,
}

/// Hiera-T and SAM 2's neck.
struct Encoder<B: Backend> {
    /// The patch embedding, reading a fourth channel of zeros so a GPU
    /// reads a pixel's channels four at a time.
    patch: B::Conv,
    /// `1 x side / 4 x side / 4 x 96`: the position embedding.
    place: B::Tensor,
    blocks: Vec<HieraBlock<B>>,
    /// The neck's convolutions of the two deepest stages.
    deep: [B::Conv; 2],
    /// The neck's convolutions of the two finest stages, each folded into
    /// the decoder's convolution that narrows it.
    s0: B::Conv,
    s1: B::Conv,
}

impl<B: Backend> Encoder<B> {
    fn new(b: &mut B, w: &dyn Source, side: usize) -> Result<Self, MlError> {
        let e = "vision_encoder";
        let weight = w.get(
            &format!("{e}.backbone.patch_embed.projection.weight"),
            &[DIMS[0], 3, 7, 7],
        )?;
        let bias = w.get(
            &format!("{e}.backbone.patch_embed.projection.bias"),
            &[DIMS[0]],
        )?;
        let mut padded = Vec::with_capacity(DIMS[0] * 4 * 49);
        for out in weight.as_chunks::<{ 3 * 49 }>().0 {
            padded.extend_from_slice(out);
            padded.extend_from_slice(&[0.0; 49]);
        }
        let patch = b.conv_weights(
            ConvSpec::square(4, DIMS[0], 7, 4, 3),
            &padded,
            Some(bias),
            Post::default(),
        )?;
        let place = hiera_place(w, side / PIXEL)?;
        let place = b.tensor(&place, Shape::image(side / PIXEL, side / PIXEL, DIMS[0]))?;
        let blocks = (0..BLOCKS.iter().sum())
            .map(|index| HieraBlock::new(b, w, index))
            .collect::<Result<Vec<_>, _>>()?;
        let neck = |level: usize| format!("{e}.neck.convs.{}", DIMS.len() - 1 - level);
        let deep = [
            conv(
                b,
                w,
                &neck(3),
                square(DIMS[3], HIDDEN, 1, 1),
                Post::default(),
            )?,
            conv(
                b,
                w,
                &neck(2),
                square(DIMS[2], HIDDEN, 1, 1),
                Post::default(),
            )?,
        ];
        let s0 = narrowed(
            b,
            w,
            (&neck(0), DIMS[0]),
            ("mask_decoder.conv_s0", HIDDEN / 8),
        )?;
        let s1 = narrowed(
            b,
            w,
            (&neck(1), DIMS[1]),
            ("mask_decoder.conv_s1", HIDDEN / 4),
        )?;
        Ok(Self {
            patch,
            place,
            blocks,
            deep,
            s0,
            s1,
        })
    }

    /// `frame` is `1 x side x side x 4`, normalized.
    fn forward(&self, b: &mut B, frame: &B::Tensor) -> Result<Features<B>, MlError> {
        let mut x = b.conv(&self.patch, frame, Some(&self.place))?;
        let ends = stage_ends();
        let mut stages = Vec::with_capacity(ends.len());
        for (index, block) in self.blocks.iter().enumerate() {
            x = block.forward(b, &x)?;
            if ends.contains(&index) {
                stages.push(x.clone());
            }
        }
        let [s0, s1, s2, s3] = stages.as_slice() else {
            return Err(MlError::Shape);
        };
        let deepest = b.conv(&self.deep[0], s3, None)?;
        let s = b.shape(&deepest);
        let up = b.resize(&deepest, 2 * s.h, 2 * s.w, Resize::Nearest)?;
        Ok(Features {
            s0: b.conv(&self.s0, s0, None)?,
            s1: b.conv(&self.s1, s1, None)?,
            top: b.conv(&self.deep[1], s2, Some(&up))?,
        })
    }
}

/// A neck convolution (`inputs` to 256) and the 1 by 1 convolution after
/// it (256 to `outputs`) as one.
fn narrowed<B: Backend>(
    b: &mut B,
    w: &dyn Source,
    (neck, inputs): (&str, usize),
    (head, outputs): (&str, usize),
) -> Result<B::Conv, MlError> {
    let wn = w.get(&format!("{neck}.weight"), &[HIDDEN, inputs, 1, 1])?;
    let bn = w.get(&format!("{neck}.bias"), &[HIDDEN])?;
    let wh = w.get(&format!("{head}.weight"), &[outputs, HIDDEN, 1, 1])?;
    let bh = w.get(&format!("{head}.bias"), &[outputs])?;
    let mut weight = vec![0.0; outputs * inputs];
    let mut bias = vec![0.0; outputs];
    for o in 0..outputs {
        let row = &wh[o * HIDDEN..(o + 1) * HIDDEN];
        for i in 0..inputs {
            let sum: f64 = row
                .iter()
                .enumerate()
                .map(|(h, a)| f64::from(*a) * f64::from(wn[h * inputs + i]))
                .sum();
            weight[o * inputs + i] = sum as f32;
        }
        let sum: f64 = row
            .iter()
            .zip(bn)
            .map(|(a, c)| f64::from(*a) * f64::from(*c))
            .sum();
        bias[o] = (sum + f64::from(bh[o])) as f32;
    }
    b.conv_weights(
        ConvSpec::square(inputs, outputs, 1, 1, 0),
        &weight,
        Some(&bias),
        Post::default(),
    )
}

/// Hiera's position embedding at `side` a side, channels last: the
/// background resized bicubically, and the window's tiled over it.
fn hiera_place(w: &dyn Source, side: usize) -> Result<Vec<f32>, MlError> {
    let channels = DIMS[0];
    let size = WINDOWS[0];
    let background = w.get(
        "vision_encoder.backbone.pos_embed",
        &[1, channels, BACKGROUND, BACKGROUND],
    )?;
    let window = w.get(
        "vision_encoder.backbone.pos_embed_window",
        &[1, channels, size, size],
    )?;
    let mut place = bicubic(background, channels, BACKGROUND, side);
    for (i, cell) in place.iter_mut().enumerate() {
        let (c, x, y) = (i % channels, (i / channels) % side, i / channels / side);
        *cell += window[(c * size + y % size) * size + x % size];
    }
    Ok(place)
}

/// Random Fourier features of a point in the unit square, `HIDDEN` wide.
fn fourier(gaussian: &[f32], x: f32, y: f32, out: &mut Vec<f32>) {
    let (x, y) = (2.0 * x - 1.0, 2.0 * y - 1.0);
    let half = HIDDEN / 2;
    let angles: Vec<f32> = (0..half)
        .map(|j| (x * gaussian[j] + y * gaussian[half + j]) * (2.0 * std::f32::consts::PI))
        .collect();
    out.extend(angles.iter().map(|a| a.sin()));
    out.extend(angles.iter().map(|a| a.cos()));
}

/// Which side of a decoder attention is the few tokens.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Small {
    Queries,
    Keys,
}

/// The decoder's attention, its inner width `256 / rate` split over eight
/// heads.
///
/// The heads are never split apart: the side that is a few tokens is
/// repeated once for each head, each copy kept to its head's channels by
/// a mask, so one product serves every head and no image-sized map is
/// moved. With the queries few, each head's answer is read by the output
/// projection from its own copy; with the keys few, each head's values
/// land in its own channels.
struct Attention<B: Backend> {
    q: B::Conv,
    k: B::Conv,
    v: B::Conv,
    out: B::Conv,
    small: Small,
    heads: usize,
    inner: usize,
    /// `1 x heads x 1 x inner`: 1 on each head's own channels.
    mask: B::Tensor,
    /// The image's positions through the image side's projection, added
    /// to it there. None where neither side reads the positions.
    pe: Option<B::Tensor>,
}

impl<B: Backend> Attention<B> {
    fn new(
        b: &mut B,
        w: &dyn Source,
        name: &str,
        (rate, small): (usize, Small),
        image_pe: Option<&B::Tensor>,
    ) -> Result<Self, MlError> {
        let heads = DECODER_HEADS;
        let inner = HIDDEN / rate;
        let width = inner / heads;
        let spec = ConvSpec::square(HIDDEN, inner, 1, 1, 0);
        let scale = 1.0 / (width as f32).sqrt();
        let mut convs = Vec::with_capacity(3);
        let mut pe = None;
        for (what, factor) in [("q_proj", scale), ("k_proj", 1.0), ("v_proj", 1.0)] {
            let weight: Vec<f32> = w
                .get(&format!("{name}.{what}.weight"), &[inner, HIDDEN])?
                .iter()
                .map(|v| v * factor)
                .collect();
            let bias: Vec<f32> = w
                .get(&format!("{name}.{what}.bias"), &[inner])?
                .iter()
                .map(|v| v * factor)
                .collect();
            let image_side = match small {
                Small::Queries => what == "k_proj",
                Small::Keys => what == "q_proj",
            };
            if let (true, Some(image_pe)) = (image_side, image_pe) {
                let plain = b.conv_weights(spec, &weight, None, Post::default())?;
                pe = Some(b.conv(&plain, image_pe, None)?);
            }
            convs.push(b.conv_weights(spec, &weight, Some(&bias), Post::default())?);
        }
        let (Some(v), Some(k), Some(q)) = (convs.pop(), convs.pop(), convs.pop()) else {
            return Err(MlError::Shape);
        };
        let weight = w.get(&format!("{name}.o_proj.weight"), &[HIDDEN, inner])?;
        let bias = w.get(&format!("{name}.o_proj.bias"), &[HIDDEN])?;
        let out = match small {
            Small::Keys => b.conv_weights(
                ConvSpec::square(inner, HIDDEN, 1, 1, 0),
                weight,
                Some(bias),
                Post::default(),
            )?,
            Small::Queries => {
                // Input `h * inner + c` is head h's answer on channel c,
                // which counts only on head h's own channels.
                let mut spread = vec![0.0; HIDDEN * heads * inner];
                for o in 0..HIDDEN {
                    for c in 0..inner {
                        spread[(o * heads + c / width) * inner + c] = weight[o * inner + c];
                    }
                }
                b.conv_weights(
                    ConvSpec::square(heads * inner, HIDDEN, 1, 1, 0),
                    &spread,
                    Some(bias),
                    Post::default(),
                )?
            }
        };
        let mask: Vec<f32> = (0..heads * inner)
            .map(|i| f32::from(u8::from(i % inner / width == i / inner)))
            .collect();
        Ok(Self {
            q,
            k,
            v,
            out,
            small,
            heads,
            inner,
            mask: b.tensor(&mask, Shape::new(1, heads, 1, inner))?,
            pe,
        })
    }

    /// `x`'s rows repeated once for each head, each kept to its head's
    /// channels.
    fn spread(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let rows = b.shape(x).w;
        let spread = b.binary(Binary::Mul, x, &self.mask)?;
        b.reshape(&spread, Shape::rows(self.heads * rows, self.inner))
    }

    /// `q` attending to `k`, reading `v`, plus `residual`; each a map of
    /// tokens (`1 x 1 x rows x 256`).
    fn forward(
        &self,
        b: &mut B,
        (q, k, v): (&B::Tensor, &B::Tensor, &B::Tensor),
        residual: Option<&B::Tensor>,
    ) -> Result<B::Tensor, MlError> {
        let (queries, keys) = (b.shape(q).w, b.shape(k).w);
        let image_pe = self.pe.as_ref();
        match self.small {
            Small::Queries => {
                let q = b.conv(&self.q, q, None)?;
                let q = self.spread(b, &q)?;
                let k = b.conv(&self.k, k, image_pe)?;
                let v = b.conv(&self.v, v, None)?;
                let out = b.attention(&q, &k, &v, &[])?;
                // Each query's answers from every head side by side.
                let out = b.permute(
                    &out,
                    [self.heads, queries, self.inner, 1, 1, 1],
                    [1, 0, 2, 3, 4, 5],
                    Shape::rows(queries, self.heads * self.inner),
                )?;
                b.conv(&self.out, &out, residual)
            }
            Small::Keys => {
                let q = b.conv(&self.q, q, image_pe)?;
                let k = b.conv(&self.k, k, None)?;
                let k = self.spread(b, &k)?;
                let v = b.conv(&self.v, v, None)?;
                let v = self.spread(b, &v)?;
                // Each query's logits, head by head, a softmax each.
                let logits = b.matmul(&q, &k, true)?;
                let logits = b.reshape(&logits, Shape::rows(queries * self.heads, keys))?;
                let attn = b.softmax(&logits)?;
                let attn = b.reshape(&attn, Shape::rows(queries, self.heads * keys))?;
                let out = b.matmul(&attn, &v, false)?;
                b.conv(&self.out, &out, residual)
            }
        }
    }
}

/// One layer of the decoder's two-way transformer.
struct TwoWay<B: Backend> {
    self_attn: Attention<B>,
    norm1: Norm<B>,
    to_image: Attention<B>,
    norm2: Norm<B>,
    mlp: Vec<B::Conv>,
    norm3: Norm<B>,
    norm4: Norm<B>,
    to_token: Attention<B>,
    /// The first layer's self-attention reads no positions and adds
    /// nothing back.
    first: bool,
}

impl<B: Backend> TwoWay<B> {
    fn new(
        b: &mut B,
        w: &dyn Source,
        name: &str,
        first: bool,
        image_pe: &B::Tensor,
    ) -> Result<Self, MlError> {
        let norm =
            |b: &mut B, k: usize| Norm::new(b, w, &format!("{name}.layer_norm{k}"), HIDDEN, LN_EPS);
        Ok(Self {
            self_attn: Attention::new(b, w, &format!("{name}.self_attn"), (1, Small::Keys), None)?,
            norm1: norm(b, 1)?,
            to_image: Attention::new(
                b,
                w,
                &format!("{name}.cross_attn_token_to_image"),
                (2, Small::Queries),
                Some(image_pe),
            )?,
            norm2: norm(b, 2)?,
            mlp: mlp(
                b,
                w,
                &format!("{name}.mlp"),
                (HIDDEN, 2048, HIDDEN),
                2,
                Act::None,
            )?,
            norm3: norm(b, 3)?,
            norm4: norm(b, 4)?,
            to_token: Attention::new(
                b,
                w,
                &format!("{name}.cross_attn_image_to_token"),
                (2, Small::Keys),
                Some(image_pe),
            )?,
            first,
        })
    }

    /// The tokens and the image after this layer. The image's positions
    /// are added inside the attentions that read them.
    fn forward(
        &self,
        b: &mut B,
        (queries, keys): (B::Tensor, B::Tensor),
        query_pe: &B::Tensor,
    ) -> Result<(B::Tensor, B::Tensor), MlError> {
        let queries = if self.first {
            self.self_attn
                .forward(b, (&queries, &queries, &queries), None)?
        } else {
            let q = b.binary(Binary::Add, &queries, query_pe)?;
            self.self_attn
                .forward(b, (&q, &q, &queries), Some(&queries))?
        };
        let queries = self.norm1.forward(b, &queries)?;
        let q = b.binary(Binary::Add, &queries, query_pe)?;
        let queries = self
            .to_image
            .forward(b, (&q, &keys, &keys), Some(&queries))?;
        let queries = self.norm2.forward(b, &queries)?;
        let [lin1, lin2] = self.mlp.as_slice() else {
            return Err(MlError::Shape);
        };
        let hidden = b.conv(lin1, &queries, None)?;
        let queries = b.conv(lin2, &hidden, Some(&queries))?;
        let queries = self.norm3.forward(b, &queries)?;
        let q = b.binary(Binary::Add, &queries, query_pe)?;
        let keys = self
            .to_token
            .forward(b, (&keys, &q, &queries), Some(&keys))?;
        let keys = self.norm4.forward(b, &keys)?;
        Ok((queries, keys))
    }
}

/// A point the decoder reads, in the model's square, with its label: 1
/// keep, 0 take out, -1 none.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Point {
    x: f32,
    y: f32,
    label: i32,
}

/// What turns clicks into tokens: the prompt encoder's points.
struct Points {
    /// Random Fourier features, 2 by 128.
    gaussian: Vec<f32>,
    /// The learned embedding of each label, and of no point.
    embed: Vec<f32>,
    not_a_point: Vec<f32>,
}

impl Points {
    fn new(w: &dyn Source) -> Result<Self, MlError> {
        let p = "prompt_encoder";
        Ok(Self {
            gaussian: w
                .get(
                    &format!("{p}.shared_embedding.positional_embedding"),
                    &[2, HIDDEN / 2],
                )?
                .to_vec(),
            embed: w
                .get(&format!("{p}.point_embed.weight"), &[4, HIDDEN])?
                .to_vec(),
            not_a_point: w
                .get(&format!("{p}.not_a_point_embed.weight"), &[1, HIDDEN])?
                .to_vec(),
        })
    }

    /// The tokens of `points` in a `side` square, after the point that
    /// ends every list.
    fn tokens(&self, points: &[Point], side: usize, out: &mut Vec<f32>) {
        let none = Point {
            x: 0.0,
            y: 0.0,
            label: -1,
        };
        let mut all = points.to_vec();
        if all.is_empty() {
            all.push(none);
        }
        all.push(none);
        let side = side as f32;
        for point in all {
            let Ok(label) = usize::try_from(point.label) else {
                out.extend_from_slice(&self.not_a_point);
                continue;
            };
            let start = out.len();
            fourier(
                &self.gaussian,
                (point.x + 0.5) / side,
                (point.y + 0.5) / side,
                out,
            );
            let own = self
                .embed
                .as_chunks::<HIDDEN>()
                .0
                .get(label)
                .map_or(&[][..], |own| &own[..]);
            for (value, add) in out[start..].iter_mut().zip(own) {
                *value += add;
            }
        }
    }
}

/// SAM 2's mask decoder, with the prompt encoder's parts it reads.
struct Decoder<B: Backend> {
    points: Points,
    /// The object score token, the iou token and the four mask tokens.
    tokens: Vec<f32>,
    /// What a frame with no mask prompt adds to every cell.
    no_mask: B::Tensor,
    /// A mask prompt's embedding: two strided convolutions, each with a
    /// norm and a GELU, then a 1 by 1.
    mask_embed: [(B::Conv, Option<Norm<B>>); 3],
    layers: [TwoWay<B>; 2],
    last: Attention<B>,
    last_norm: Norm<B>,
    up1: B::Conv,
    up_norm: Norm<B>,
    up2: B::Conv,
    /// The four hypernetworks side by side, as grouped convolutions.
    hyper: [B::Conv; 3],
    iou: Vec<B::Conv>,
    object: Vec<B::Conv>,
}

impl<B: Backend> Decoder<B> {
    fn new(b: &mut B, w: &dyn Source, grid: usize) -> Result<Self, MlError> {
        let d = "mask_decoder";
        let mut tokens = w
            .get(&format!("{d}.obj_score_token.weight"), &[1, HIDDEN])?
            .to_vec();
        tokens.extend_from_slice(w.get(&format!("{d}.iou_token.weight"), &[1, HIDDEN])?);
        tokens.extend_from_slice(w.get(&format!("{d}.mask_tokens.weight"), &[MASKS, HIDDEN])?);
        let no_mask = w.get("prompt_encoder.no_mask_embed.weight", &[1, HIDDEN])?;
        let no_mask = b.tensor(no_mask, Shape::new(1, 1, 1, HIDDEN))?;
        let m = "prompt_encoder.mask_embed";
        let mask_embed = [
            (
                conv(
                    b,
                    w,
                    &format!("{m}.conv1"),
                    square(1, 4, 2, 2),
                    Post::default(),
                )?,
                Some(Norm::new(b, w, &format!("{m}.layer_norm1"), 4, NORM_EPS)?),
            ),
            (
                conv(
                    b,
                    w,
                    &format!("{m}.conv2"),
                    square(4, 16, 2, 2),
                    Post::default(),
                )?,
                Some(Norm::new(b, w, &format!("{m}.layer_norm2"), 16, NORM_EPS)?),
            ),
            (
                conv(
                    b,
                    w,
                    &format!("{m}.conv3"),
                    square(16, HIDDEN, 1, 1),
                    Post::default(),
                )?,
                None,
            ),
        ];
        // The grid's positions, read only through the projections.
        let gaussian = w.get(
            "shared_image_embedding.positional_embedding",
            &[2, HIDDEN / 2],
        )?;
        let mut grid_pe = Vec::with_capacity(grid * grid * HIDDEN);
        for y in 0..grid {
            for x in 0..grid {
                let at = |i: usize| (i as f32 + 0.5) / grid as f32;
                fourier(gaussian, at(x), at(y), &mut grid_pe);
            }
        }
        let image_pe = b.tensor(&grid_pe, Shape::rows(grid * grid, HIDDEN))?;
        let t = format!("{d}.transformer");
        let layers = [
            TwoWay::new(b, w, &format!("{t}.layers.0"), true, &image_pe)?,
            TwoWay::new(b, w, &format!("{t}.layers.1"), false, &image_pe)?,
        ];
        let last = Attention::new(
            b,
            w,
            &format!("{t}.final_attn_token_to_image"),
            (2, Small::Queries),
            Some(&image_pe),
        )?;
        let up1 = conv(
            b,
            w,
            &format!("{d}.upscale_conv1"),
            ConvSpec::transposed(HIDDEN, HIDDEN / 4, 2, 2, 0),
            Post::default(),
        )?;
        let up_norm = Norm::new(
            b,
            w,
            &format!("{d}.upscale_layer_norm"),
            HIDDEN / 4,
            NORM_EPS,
        )?;
        let up2 = conv(
            b,
            w,
            &format!("{d}.upscale_conv2"),
            ConvSpec::transposed(HIDDEN / 4, HIDDEN / 8, 2, 2, 0),
            Post::act(Act::Gelu),
        )?;
        let widths = [
            ("proj_in", HIDDEN, Act::Relu),
            ("layers.0", HIDDEN, Act::Relu),
            ("proj_out", HIDDEN / 8, Act::None),
        ];
        let mut hyper = Vec::with_capacity(3);
        for (layer, outputs, act) in widths {
            let mut weight = Vec::with_capacity(MASKS * HIDDEN * outputs);
            let mut bias = Vec::with_capacity(MASKS * outputs);
            for token in 0..MASKS {
                let name = format!("{d}.output_hypernetworks_mlps.{token}.{layer}");
                weight.extend_from_slice(w.get(&format!("{name}.weight"), &[outputs, HIDDEN])?);
                bias.extend_from_slice(w.get(&format!("{name}.bias"), &[outputs])?);
            }
            let spec = ConvSpec::square(MASKS * HIDDEN, MASKS * outputs, 1, 1, 0).grouped(MASKS);
            hyper.push(b.conv_weights(spec, &weight, Some(&bias), Post::act(act))?);
        }
        let hyper = <[B::Conv; 3]>::try_from(hyper).map_err(|_| MlError::Shape)?;
        Ok(Self {
            points: Points::new(w)?,
            tokens,
            no_mask,
            mask_embed,
            layers,
            last,
            last_norm: Norm::new(b, w, &format!("{t}.layer_norm_final_attn"), HIDDEN, LN_EPS)?,
            up1,
            up_norm,
            up2,
            hyper,
            iou: mlp(
                b,
                w,
                &format!("{d}.iou_prediction_head"),
                (HIDDEN, HIDDEN, MASKS),
                3,
                Act::Sigmoid,
            )?,
            object: mlp(
                b,
                w,
                &format!("{d}.pred_obj_score_head"),
                (HIDDEN, HIDDEN, 1),
                3,
                Act::None,
            )?,
        })
    }

    /// The embedding of a mask prompt, `1 x 4g x 4g x 1` logits, as
    /// `1 x g x g x 256`.
    fn embed_mask(&self, b: &mut B, mask: &B::Tensor) -> Result<B::Tensor, MlError> {
        let mut x = mask.clone();
        for (conv, norm) in &self.mask_embed {
            x = b.conv(conv, &x, None)?;
            if let Some(norm) = norm {
                x = norm.forward(b, &x)?;
                x = b.unary(Act::Gelu, &x)?;
            }
        }
        Ok(x)
    }

    /// The four scores, the object score and the four masks of logits
    /// side by side, and the tokens after the transformer: for `points`
    /// on `image` (`1 x g x g x 256`), plus `dense`, a mask prompt's
    /// embedding, or no mask's.
    fn forward(
        &self,
        b: &mut B,
        (image, dense): (&B::Tensor, Option<&B::Tensor>),
        points: (&[Point], usize),
        features: &Features<B>,
    ) -> Result<(B::Tensor, B::Tensor), MlError> {
        let mut tokens = self.tokens.clone();
        self.points.tokens(points.0, points.1, &mut tokens);
        let count = tokens.len() / HIDDEN;
        let tokens = b.tensor(&tokens, Shape::rows(count, HIDDEN))?;
        let s = b.shape(image);
        let flat = b.reshape(image, Shape::rows(s.h * s.w, HIDDEN))?;
        let image = match dense {
            Some(dense) => {
                let dense = b.reshape(dense, Shape::rows(s.h * s.w, HIDDEN))?;
                b.binary(Binary::Add, &flat, &dense)?
            }
            None => b.binary(Binary::Add, &flat, &self.no_mask)?,
        };
        let (mut queries, mut keys) = (tokens.clone(), image);
        for layer in &self.layers {
            (queries, keys) = layer.forward(b, (queries, keys), &tokens)?;
        }
        let q = b.binary(Binary::Add, &queries, &tokens)?;
        let queries = self.last.forward(b, (&q, &keys, &keys), Some(&queries))?;
        let queries = self.last_norm.forward(b, &queries)?;

        let image = b.reshape(&keys, Shape::image(s.h, s.w, HIDDEN))?;
        let up = b.conv(&self.up1, &image, Some(&features.s1))?;
        let up = self.up_norm.forward(b, &up)?;
        let up = b.unary(Act::Gelu, &up)?;
        let up = b.conv(&self.up2, &up, Some(&features.s0))?;
        let su = b.shape(&up);
        let side = su.h * su.w;
        let up = b.reshape(&up, Shape::rows(side, HIDDEN / 8))?;

        let masks = b.crop(&queries, 0, 2, 1, MASKS)?;
        let hyper = b.reshape(&masks, Shape::new(1, 1, 1, MASKS * HIDDEN))?;
        let hyper = chain(b, &self.hyper, &hyper)?;
        let hyper = b.reshape(&hyper, Shape::rows(MASKS, HIDDEN / 8))?;
        let masks = b.matmul(&hyper, &up, true)?;
        let masks = b.reshape(&masks, Shape::new(1, 1, 1, MASKS * side))?;

        let iou = b.crop(&queries, 0, 1, 1, 1)?;
        let iou = chain(b, &self.iou, &iou)?;
        let object = b.crop(&queries, 0, 0, 1, 1)?;
        let object = chain(b, &self.object, &object)?;
        Ok((b.concat(&[&iou, &object, &masks])?, queries))
    }
}

/// One of the memory attention's layers: self-attention and attention to
/// the memories, each a single head turned by rotary positions, then an
/// MLP.
struct MemoryLayer<B: Backend> {
    norm1: Norm<B>,
    /// Queries (times the scale), keys, values and the output, of the
    /// self-attention.
    own: [B::Conv; 4],
    norm2: Norm<B>,
    /// Queries, keys and the output of the attention to the memories, the
    /// output reading the memories' shares themselves: the values are not
    /// turned, so `o(v(Σ shares · m)) = (o · v)(Σ shares · m)` plus `o`
    /// of `v`'s bias plus `o`'s, as the shares sum to one. The second
    /// product then runs over 64 values a key in place of 256.
    cross: [B::Conv; 3],
    norm3: Norm<B>,
    lin1: B::Conv,
    lin2: B::Conv,
}

impl<B: Backend> MemoryLayer<B> {
    fn new(b: &mut B, w: &dyn Source, name: &str) -> Result<Self, MlError> {
        let attn = |b: &mut B, name: &str, kv: usize| -> Result<[B::Conv; 4], MlError> {
            // One head of 256: the scale is a sixteenth, exact.
            let scale = 1.0 / (HIDDEN as f32).sqrt();
            let weight: Vec<f32> = w
                .get(&format!("{name}.q_proj.weight"), &[HIDDEN, HIDDEN])?
                .iter()
                .map(|v| v * scale)
                .collect();
            let bias: Vec<f32> = w
                .get(&format!("{name}.q_proj.bias"), &[HIDDEN])?
                .iter()
                .map(|v| v * scale)
                .collect();
            let q = b.conv_weights(
                ConvSpec::square(HIDDEN, HIDDEN, 1, 1, 0),
                &weight,
                Some(&bias),
                Post::default(),
            )?;
            Ok([
                q,
                linear(b, w, &format!("{name}.k_proj"), (kv, HIDDEN), Act::None)?,
                linear(b, w, &format!("{name}.v_proj"), (kv, HIDDEN), Act::None)?,
                linear(b, w, &format!("{name}.o_proj"), (HIDDEN, HIDDEN), Act::None)?,
            ])
        };
        let norm =
            |b: &mut B, k: usize| Norm::new(b, w, &format!("{name}.layer_norm{k}"), HIDDEN, LN_EPS);
        let cross = format!("{name}.cross_attn_image");
        let [q, k, _, _] = attn(b, &cross, MEM)?;
        let out = values_out(b, w, &cross)?;
        Ok(Self {
            norm1: norm(b, 1)?,
            own: attn(b, &format!("{name}.self_attn"), HIDDEN)?,
            norm2: norm(b, 2)?,
            cross: [q, k, out],
            norm3: norm(b, 3)?,
            lin1: linear(b, w, &format!("{name}.linear1"), (HIDDEN, 2048), Act::Relu)?,
            lin2: linear(b, w, &format!("{name}.linear2"), (2048, HIDDEN), Act::None)?,
        })
    }
}

/// The attention `name`'s value projection (64 to 256) and output
/// projection (256 to 256) as one linear, 64 to 256: `o · v`, and `o`
/// of `v`'s bias plus `o`'s bias, summed in f64.
fn values_out<B: Backend>(b: &mut B, w: &dyn Source, name: &str) -> Result<B::Conv, MlError> {
    let v = w.get(&format!("{name}.v_proj.weight"), &[HIDDEN, MEM])?;
    let v_bias = w.get(&format!("{name}.v_proj.bias"), &[HIDDEN])?;
    let o = w.get(&format!("{name}.o_proj.weight"), &[HIDDEN, HIDDEN])?;
    let o_bias = w.get(&format!("{name}.o_proj.bias"), &[HIDDEN])?;
    let mut weight = Vec::with_capacity(HIDDEN * MEM);
    let mut bias = Vec::with_capacity(HIDDEN);
    for (o_row, own_bias) in o.as_chunks::<HIDDEN>().0.iter().zip(o_bias) {
        for i in 0..MEM {
            let sum: f64 = o_row
                .iter()
                .zip(v.as_chunks::<MEM>().0)
                .map(|(a, v_row)| f64::from(*a) * f64::from(v_row[i]))
                .sum();
            weight.push(sum as f32);
        }
        let sum: f64 = o_row
            .iter()
            .zip(v_bias)
            .map(|(a, c)| f64::from(*a) * f64::from(*c))
            .sum();
        bias.push((sum + f64::from(*own_bias)) as f32);
    }
    b.conv_weights(
        ConvSpec::square(MEM, HIDDEN, 1, 1, 0),
        &weight,
        Some(&bias),
        Post::default(),
    )
}

/// The memories as one attention reads them: keys and values, each
/// `1 x 1 x rows x 64`, and the rotary angles of the keys' rows.
struct Recalled<B: Backend> {
    keys: B::Tensor,
    values: B::Tensor,
    cos: B::Tensor,
    sin: B::Tensor,
}

/// The memory attention: four layers, then a norm.
struct MemoryAttention<B: Backend> {
    layers: Vec<MemoryLayer<B>>,
    norm: Norm<B>,
    /// `1 x 1 x tokens x 256`: the deepest features' sine positions, a
    /// tenth of them, as they are added.
    places: B::Tensor,
    /// `1 x 1 x tokens x 128`: the rotary angles of each token.
    cos: B::Tensor,
    sin: B::Tensor,
}

impl<B: Backend> MemoryAttention<B> {
    fn new(b: &mut B, w: &dyn Source, grid: usize, turns: &Turns) -> Result<Self, MlError> {
        let layers = (0..4)
            .map(|i| MemoryLayer::new(b, w, &format!("memory_attention.layers.{i}")))
            .collect::<Result<Vec<_>, _>>()?;
        let tokens = grid * grid;
        let places: Vec<f32> = sine_grid(HIDDEN / 2, grid)
            .into_iter()
            .map(|v| v * 0.1)
            .collect();
        Ok(Self {
            layers,
            norm: Norm::new(b, w, "memory_attention.layer_norm", HIDDEN, LN_EPS)?,
            places: b.tensor(&places, Shape::rows(tokens, HIDDEN))?,
            cos: b.tensor(&turns.cos, Shape::rows(tokens, HIDDEN / 2))?,
            sin: b.tensor(&turns.sin, Shape::rows(tokens, HIDDEN / 2))?,
        })
    }

    /// The deepest features (`1 x g x g x 256`) looking back at `memory`.
    fn forward(
        &self,
        b: &mut B,
        top: &B::Tensor,
        memory: &Recalled<B>,
    ) -> Result<B::Tensor, MlError> {
        let s = b.shape(top);
        let flat = b.reshape(top, Shape::rows(s.h * s.w, HIDDEN))?;
        let mut x = b.binary(Binary::Add, &flat, &self.places)?;
        for layer in &self.layers {
            let normed = layer.norm1.forward(b, &x)?;
            let [q, k, v, o] = &layer.own;
            let qs = b.conv(q, &normed, None)?;
            let qs = b.rotary(&qs, &self.cos, &self.sin)?;
            let ks = b.conv(k, &normed, None)?;
            let ks = b.rotary(&ks, &self.cos, &self.sin)?;
            let vs = b.conv(v, &normed, None)?;
            let out = attention(b, &qs, &ks, &vs, 1)?;
            x = b.conv(o, &out, Some(&x))?;

            let normed = layer.norm2.forward(b, &x)?;
            let [q, k, o] = &layer.cross;
            let qs = b.conv(q, &normed, None)?;
            let qs = b.rotary(&qs, &self.cos, &self.sin)?;
            let ks = b.conv(k, &memory.keys, None)?;
            let ks = b.rotary(&ks, &memory.cos, &memory.sin)?;
            let out = attention(b, &qs, &ks, &memory.values, 1)?;
            x = b.conv(o, &out, Some(&x))?;

            let normed = layer.norm3.forward(b, &x)?;
            let hidden = b.conv(&layer.lin1, &normed, None)?;
            x = b.conv(&layer.lin2, &hidden, Some(&x))?;
        }
        let x = self.norm.forward(b, &x)?;
        b.reshape(&x, s)
    }
}

/// A block of the memory fuser: a depthwise 7 by 7, a norm, and an MLP
/// whose answer is scaled channel by channel and added back.
struct Fuse<B: Backend> {
    depthwise: B::Conv,
    norm: Norm<B>,
    pw1: B::Conv,
    pw2: B::Conv,
}

/// The memory encoder: a frame's mask squeezed to the features' grid,
/// added to them, fused, and narrowed to 64 channels.
struct MemoryEncoder<B: Backend> {
    down: Vec<(B::Conv, Norm<B>)>,
    down_last: B::Conv,
    features: B::Conv,
    fuser: Vec<Fuse<B>>,
    out: B::Conv,
}

impl<B: Backend> MemoryEncoder<B> {
    fn new(b: &mut B, w: &dyn Source) -> Result<Self, MlError> {
        let e = "memory_encoder";
        let mut down = Vec::with_capacity(4);
        for (i, (inputs, outputs)) in [(1, 4), (4, 16), (16, 64), (64, HIDDEN)]
            .into_iter()
            .enumerate()
        {
            let name = format!("{e}.mask_downsampler.layers.{i}");
            down.push((
                conv(
                    b,
                    w,
                    &format!("{name}.conv"),
                    square(inputs, outputs, 3, 2),
                    Post::default(),
                )?,
                Norm::new(b, w, &format!("{name}.layer_norm"), outputs, NORM_EPS)?,
            ));
        }
        let mut fuser = Vec::with_capacity(2);
        for i in 0..2 {
            let name = format!("{e}.memory_fuser.layers.{i}");
            let scale = w.get(&format!("{name}.scale"), &[HIDDEN])?.to_vec();
            let weight = w.get(&format!("{name}.pointwise_conv2.weight"), &[HIDDEN, 1024])?;
            let bias = w.get(&format!("{name}.pointwise_conv2.bias"), &[HIDDEN])?;
            fuser.push(Fuse {
                depthwise: conv(
                    b,
                    w,
                    &format!("{name}.depthwise_conv"),
                    square(HIDDEN, HIDDEN, 7, 1).grouped(HIDDEN),
                    Post::default(),
                )?,
                norm: Norm::new(b, w, &format!("{name}.layer_norm"), HIDDEN, NORM_EPS)?,
                pw1: linear(
                    b,
                    w,
                    &format!("{name}.pointwise_conv1"),
                    (HIDDEN, 1024),
                    Act::Gelu,
                )?,
                pw2: b.conv_weights(
                    ConvSpec::square(1024, HIDDEN, 1, 1, 0),
                    weight,
                    Some(bias),
                    Post {
                        scale: Some(scale),
                        ..Post::default()
                    },
                )?,
            });
        }
        let one = |inputs, outputs| square(inputs, outputs, 1, 1);
        Ok(Self {
            down,
            down_last: conv(
                b,
                w,
                &format!("{e}.mask_downsampler.final_conv"),
                one(HIDDEN, HIDDEN),
                Post::default(),
            )?,
            features: conv(
                b,
                w,
                &format!("{e}.feature_projection"),
                one(HIDDEN, HIDDEN),
                Post::default(),
            )?,
            fuser,
            out: conv(
                b,
                w,
                &format!("{e}.projection"),
                one(HIDDEN, MEM),
                Post::default(),
            )?,
        })
    }

    /// What is remembered of a frame (`1 x g x g x 64`), from its deepest
    /// features and `mask` (`1 x side x side x 1`, as the memory reads a
    /// mask).
    fn forward(&self, b: &mut B, top: &B::Tensor, mask: &B::Tensor) -> Result<B::Tensor, MlError> {
        let mut m = mask.clone();
        for (conv, norm) in &self.down {
            m = b.conv(conv, &m, None)?;
            m = norm.forward(b, &m)?;
            m = b.unary(Act::Gelu, &m)?;
        }
        let m = b.conv(&self.down_last, &m, None)?;
        let mut x = b.conv(&self.features, top, Some(&m))?;
        for fuse in &self.fuser {
            let h = b.conv(&fuse.depthwise, &x, None)?;
            let h = fuse.norm.forward(b, &h)?;
            let h = b.conv(&fuse.pw1, &h, None)?;
            x = b.conv(&fuse.pw2, &h, Some(&x))?;
        }
        b.conv(&self.out, &x, None)
    }
}

/// The rotary angles of each token of the deepest level, one for each
/// pair of channels.
struct Turns {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// What the memory reads on the CPU: the weights that place memories and
/// pointers, and what stands in for an object the model does not see.
struct Placing {
    /// `MEMORIES x 64`: how long ago a memory was made.
    temporal: Vec<f32>,
    /// `tokens x 64`: a memory's sine positions.
    sines: Vec<f32>,
    /// Added to the memory of a frame with no object.
    occlusion: Vec<f32>,
    /// The pointer of a frame with no object.
    no_object: Vec<f32>,
    /// The projection of a pointer's age, `64 x 256`, and its bias.
    age: (Vec<f32>, Vec<f32>),
    turns: Turns,
}

/// The rotary angles of the memories' keys, cos and sin, for a count of
/// frames and of pointer rows.
type Turned<B> = (
    (usize, usize),
    <B as Backend>::Tensor,
    <B as Backend>::Tensor,
);

/// One frame's decoded answer.
struct Decoded<B: Backend> {
    /// `(side / 4)²` logits.
    low: Vec<f32>,
    /// The object pointer, when the decoder saw the object.
    pointer: Option<B::Tensor>,
    /// Above 0 when the object is in the frame.
    object: f32,
}

/// What one frame asks of the model.
enum Ask {
    /// Clicks in the model's square, over a painted mask's logits at a
    /// quarter of it.
    Clicks {
        points: Vec<Point>,
        painted: Option<Vec<f32>>,
    },
    /// A painted mask alone, 0 or 1 at the model's square.
    Painted(Vec<f32>),
    /// No prompt: the memories, as [`FollowModel::gather`] lays them out.
    Follow(Gathered),
}

/// The memories one frame looks back at, laid out on the CPU: every
/// remembered frame's tokens, then the pointers', each `rows x 64`.
struct Gathered {
    keys: Vec<f32>,
    values: Vec<f32>,
    frames: usize,
    pointers: usize,
}

/// What a frame leaves: its answer, and what is remembered of it.
struct Done {
    low: Vec<f32>,
    object: f32,
    memory: Vec<f32>,
    pointer: Vec<f32>,
}

/// SAM 2.1, its parts packed for one backend.
struct Sam2<B: Backend> {
    side: usize,
    encoder: Encoder<B>,
    decoder: Decoder<B>,
    memory_attention: MemoryAttention<B>,
    memory_encoder: MemoryEncoder<B>,
    /// `1 x 1 x 1 x 256`: added to a prompted frame's features.
    no_memory: B::Tensor,
    pointer: Vec<B::Conv>,
    mask_downsample: B::Conv,
    placing: Placing,
    /// The rotary angles of the memories' keys for the last count of
    /// frames and pointer rows.
    turned: Option<Turned<B>>,
}

impl<B: Backend> Sam2<B> {
    fn new(b: &mut B, w: &dyn Source, side: usize) -> Result<Self, MlError> {
        let grid = side / TOKEN;
        let (cos, sin) = rotary(grid);
        let turns = Turns { cos, sin };
        let age = (
            w.get(
                "temporal_positional_encoding_projection_layer.weight",
                &[MEM, HIDDEN],
            )?
            .to_vec(),
            w.get("temporal_positional_encoding_projection_layer.bias", &[MEM])?
                .to_vec(),
        );
        let memory_attention = MemoryAttention::new(b, w, grid, &turns)?;
        let placing = Placing {
            temporal: w
                .get(
                    "memory_temporal_positional_encoding",
                    &[MEMORIES, 1, 1, MEM],
                )?
                .to_vec(),
            sines: sine_grid(MEM / 2, grid),
            occlusion: w
                .get("occlusion_spatial_embedding_parameter", &[1, MEM])?
                .to_vec(),
            no_object: w.get("no_object_pointer", &[1, HIDDEN])?.to_vec(),
            age,
            turns,
        };
        let no_memory = w.get("no_memory_embedding", &[1, 1, HIDDEN])?;
        Ok(Self {
            side,
            encoder: Encoder::new(b, w, side)?,
            decoder: Decoder::new(b, w, grid)?,
            memory_attention,
            memory_encoder: MemoryEncoder::new(b, w)?,
            no_memory: b.tensor(no_memory, Shape::new(1, 1, 1, HIDDEN))?,
            pointer: mlp(
                b,
                w,
                "object_pointer_proj",
                (HIDDEN, HIDDEN, HIDDEN),
                3,
                Act::None,
            )?,
            mask_downsample: conv(b, w, "mask_downsample", square(1, 1, 4, 4), Post::default())?,
            placing,
            turned: None,
        })
    }

    /// The side of the decoder's masks.
    fn low_side(&self) -> usize {
        self.side / PIXEL
    }

    /// The image features of `pixels`, `side x side x 4` normalized.
    fn features(&self, b: &mut B, pixels: &[f32]) -> Result<Features<B>, MlError> {
        let x = b.tensor(pixels, Shape::image(self.side, self.side, 4))?;
        self.encoder.forward(b, &x)
    }

    /// One frame: its features, the answer to `ask`, and what is
    /// remembered of it.
    fn frame(&mut self, b: &mut B, pixels: &[f32], ask: &Ask) -> Result<Done, MlError> {
        let features = self.features(b, pixels)?;
        let (side, low_side) = (self.side, self.low_side());
        let (decoded, mask) = match ask {
            Ask::Painted(painted) => {
                let mask = b.tensor(painted, Shape::image(side, side, 1))?;
                let down = b.conv(&self.mask_downsample, &mask, None)?;
                let decoded = self.decode(b, &features, &features.top, &[], Some(&down), true)?;
                // The painted mask is the answer: the decoder only gives
                // its pointer.
                let seen = painted.iter().any(|m| *m > 0.0);
                let logits: Vec<f32> = painted.iter().map(|m| m * MASK_SCALE + MASK_BIAS).collect();
                let low = resample(&logits, (side, side), (low_side, low_side));
                let mask = b.tensor(&logits, Shape::image(side, side, 1))?;
                let decoded = Decoded {
                    low,
                    pointer: decoded.pointer.filter(|_| seen),
                    object: if seen {
                        MASK_SCALE + MASK_BIAS
                    } else {
                        MASK_BIAS
                    },
                };
                (decoded, mask)
            }
            Ask::Clicks { points, painted } => {
                let dense = match painted {
                    Some(logits) => Some(b.tensor(logits, Shape::image(low_side, low_side, 1))?),
                    None => None,
                };
                let image = b.binary(Binary::Add, &features.top, &self.no_memory)?;
                let multimask = points.len() <= 1;
                let decoded =
                    self.decode(b, &features, &image, points, dense.as_ref(), multimask)?;
                // A prompted frame is remembered by where its mask is kept.
                let high = self.high(b, &decoded.low)?;
                let high = b.read(&high)?;
                let kept: Vec<f32> = high
                    .iter()
                    .map(|v| {
                        if *v > 0.0 {
                            MASK_SCALE + MASK_BIAS
                        } else {
                            MASK_BIAS
                        }
                    })
                    .collect();
                let mask = b.tensor(&kept, Shape::image(side, side, 1))?;
                (decoded, mask)
            }
            Ask::Follow(gathered) => {
                let memory = self.recalled(b, gathered)?;
                let image = self.memory_attention.forward(b, &features.top, &memory)?;
                let decoded = self.decode(b, &features, &image, &[], None, true)?;
                // Any other frame by how sure the model is of its mask.
                let high = self.high(b, &decoded.low)?;
                let high = b.unary(Act::Sigmoid, &high)?;
                let mask = b.unary(Act::Affine(MASK_SCALE, MASK_BIAS), &high)?;
                (decoded, mask)
            }
        };
        let (memory, pointer) = self.remember(b, &features.top, &mask, &decoded)?;
        Ok(Done {
            low: decoded.low,
            object: decoded.object,
            memory,
            pointer,
        })
    }

    /// `low` logits scaled to the model's square.
    fn high(&self, b: &mut B, low: &[f32]) -> Result<B::Tensor, MlError> {
        let side = self.low_side();
        let low = b.tensor(low, Shape::image(side, side, 1))?;
        b.resize(
            &low,
            self.side,
            self.side,
            Resize::Bilinear {
                align_corners: false,
            },
        )
    }

    /// The decoder's answer for `points` and a mask prompt (`1 x 4g x 4g
    /// x 1` logits) over `image`, the deepest features as the decoder
    /// reads them: one mask chosen, and the pointer of its token.
    fn decode(
        &self,
        b: &mut B,
        features: &Features<B>,
        image: &B::Tensor,
        points: &[Point],
        mask: Option<&B::Tensor>,
        multimask: bool,
    ) -> Result<Decoded<B>, MlError> {
        let dense = match mask {
            Some(mask) => Some(self.decoder.embed_mask(b, mask)?),
            None => None,
        };
        let (out, queries) =
            self.decoder
                .forward(b, (image, dense.as_ref()), (points, self.side), features)?;
        let values = b.read(&out)?;
        let n = self.low_side() * self.low_side();
        if values.len() != MASKS + 1 + MASKS * n {
            return Err(MlError::Shape);
        }
        let (scores, rest) = values.split_at(MASKS);
        let object = rest[0];
        let masks = &rest[1..];
        let pick = if multimask {
            best(scores, 1)
        } else {
            let single = &masks[..n];
            let inside = single.iter().filter(|v| **v > STABILITY_DELTA).count() as f32;
            let around = single.iter().filter(|v| **v > -STABILITY_DELTA).count() as f32;
            let stability = if around > 0.0 { inside / around } else { 1.0 };
            if stability >= STABILITY {
                0
            } else {
                best(scores, 1)
            }
        };
        let token = if multimask { pick } else { 0 };
        let seen = object > 0.0;
        let low = if seen {
            masks[pick * n..(pick + 1) * n].to_vec()
        } else {
            vec![NO_OBJECT; n]
        };
        let pointer = if seen {
            let row = b.crop(&queries, 0, 2 + token, 1, 1)?;
            Some(chain(b, &self.pointer, &row)?)
        } else {
            None
        };
        Ok(Decoded {
            low,
            pointer,
            object,
        })
    }

    /// The memories of `gathered` on the backend, with the rotary angles
    /// of their keys: each frame's tokens turned as the frame's, the
    /// pointers' not at all.
    fn recalled(&mut self, b: &mut B, gathered: &Gathered) -> Result<Recalled<B>, MlError> {
        let rows = gathered.keys.len() / MEM;
        let key = (gathered.frames, gathered.pointers);
        let (cos, sin) = match &self.turned {
            Some((have, cos, sin)) if *have == key => (cos.clone(), sin.clone()),
            _ => {
                let turns = &self.placing.turns;
                let half = HIDDEN / 2;
                let mut cos = Vec::with_capacity(rows * half);
                let mut sin = Vec::with_capacity(rows * half);
                for _ in 0..gathered.frames {
                    cos.extend_from_slice(&turns.cos);
                    sin.extend_from_slice(&turns.sin);
                }
                cos.resize(rows * half, 1.0);
                sin.resize(rows * half, 0.0);
                let cos = b.tensor(&cos, Shape::rows(rows, half))?;
                let sin = b.tensor(&sin, Shape::rows(rows, half))?;
                self.turned = Some((key, cos.clone(), sin.clone()));
                (cos, sin)
            }
        };
        Ok(Recalled {
            keys: b.tensor(&gathered.keys, Shape::rows(rows, MEM))?,
            values: b.tensor(&gathered.values, Shape::rows(rows, MEM))?,
            cos,
            sin,
        })
    }

    /// What is remembered of a frame: its memory, `tokens x 64` rounded
    /// to bfloat16 as the model keeps it, and its pointer.
    fn remember(
        &self,
        b: &mut B,
        top: &B::Tensor,
        mask: &B::Tensor,
        decoded: &Decoded<B>,
    ) -> Result<(Vec<f32>, Vec<f32>), MlError> {
        let memory = self.memory_encoder.forward(b, top, mask)?;
        let len = b.shape(&memory).len()?;
        let flat = b.reshape(&memory, Shape::new(1, 1, 1, len))?;
        let mut values = match &decoded.pointer {
            Some(pointer) => {
                let pointer = b.reshape(pointer, Shape::new(1, 1, 1, HIDDEN))?;
                let both = b.concat(&[&flat, &pointer])?;
                b.read(&both)?
            }
            None => b.read(&flat)?,
        };
        let pointer = if decoded.pointer.is_some() {
            if values.len() != len + HIDDEN {
                return Err(MlError::Shape);
            }
            values.split_off(len)
        } else {
            self.placing.no_object.clone()
        };
        if decoded.object <= 0.0 {
            for token in values.as_chunks_mut::<MEM>().0 {
                for (value, add) in token.iter_mut().zip(&self.placing.occlusion) {
                    *value += add;
                }
            }
        }
        let memory = values.into_iter().map(bfloat16).collect();
        Ok((memory, pointer))
    }
}

/// The index of the largest of `scores` from `from` on, the first of equals.
fn best(scores: &[f32], from: usize) -> usize {
    let mut best = from;
    for (i, score) in scores.iter().enumerate().skip(from) {
        if scores.get(best).is_some_and(|b| score > b) {
            best = i;
        }
    }
    best
}

/// `value` rounded to the nearest bfloat16, ties to even.
fn bfloat16(value: f32) -> f32 {
    if value.is_nan() {
        return value;
    }
    let bits = value.to_bits();
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(rounding) & 0xFFFF_0000)
}

/// `values`, a `from` (width, height) plane, resized to `to` as PyTorch's
/// bilinear `interpolate` does with `antialias=True`: a triangle as wide as
/// the step between output pixels when shrinking.
fn resample(values: &[f32], from: (usize, usize), to: (usize, usize)) -> Vec<f32> {
    let rows = weights(from.0, to.0);
    let columns = weights(from.1, to.1);
    let mut across = vec![0.0_f32; from.1 * to.0];
    for (y, row) in values.chunks_exact(from.0).enumerate() {
        for (x, (start, taps)) in rows.iter().enumerate() {
            let sum: f32 = taps
                .iter()
                .zip(row.iter().skip(*start))
                .map(|(w, v)| w * v)
                .sum();
            if let Some(out) = across.get_mut(y * to.0 + x) {
                *out = sum;
            }
        }
    }
    let mut out = vec![0.0_f32; to.0 * to.1];
    for (y, (start, taps)) in columns.iter().enumerate() {
        for x in 0..to.0 {
            let sum: f32 = taps
                .iter()
                .enumerate()
                .map(|(i, w)| w * across.get((start + i) * to.0 + x).copied().unwrap_or(0.0))
                .sum();
            if let Some(cell) = out.get_mut(y * to.0 + x) {
                *cell = sum;
            }
        }
    }
    out
}

/// For each of `to` outputs along a side of `from`, its first input and the
/// weights from there on.
fn weights(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = from as f64 / to as f64;
    let support = scale.max(1.0);
    let step = 1.0 / support;
    (0..to)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let start = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as i64).min(from as i64) as usize;
            let taps: Vec<f64> = (start..end)
                .map(|j| (1.0 - ((j as f64 - center + 0.5) * step).abs()).max(0.0))
                .collect();
            let total: f64 = taps.iter().sum();
            let taps = taps
                .iter()
                .map(|w| if total > 0.0 { (w / total) as f32 } else { 0.0 })
                .collect();
            (start, taps)
        })
        .collect()
}

/// `[side * side, 2 * feats]` sine position embedding of a `side` square,
/// rows then columns, as SAM 2's: each half the `feats` channels of y then
/// of x, sine and cosine in turn.
fn sine_grid(feats: usize, side: usize) -> Vec<f32> {
    let scale = 2.0 * std::f32::consts::PI;
    let last = side as f32 + 1e-6;
    let dim: Vec<f32> = (0..feats)
        .map(|i| 10000_f32.powf((2 * (i / 2)) as f32 / feats as f32))
        .collect();
    let mut out = Vec::with_capacity(side * side * 2 * feats);
    for y in 0..side {
        for x in 0..side {
            for along in [y, x] {
                let at = (along + 1) as f32 / last * scale;
                for (i, d) in dim.iter().enumerate() {
                    let angle = at / d;
                    out.push(if i % 2 == 0 { angle.sin() } else { angle.cos() });
                }
            }
        }
    }
    out
}

/// The sine embedding of how far back each object pointer is, `HIDDEN`
/// wide: sines of the first half's frequencies, then cosines.
fn pointer_sines(offsets: &[usize]) -> Vec<f32> {
    let half = HIDDEN / 2;
    let most = (POINTERS - 1) as f32;
    let dim: Vec<f32> = (0..half)
        .map(|i| 10000_f32.powf((2 * (i / 2)) as f32 / half as f32))
        .collect();
    let mut out = Vec::with_capacity(offsets.len() * HIDDEN);
    for offset in offsets {
        let at = *offset as f32 / most;
        out.extend(dim.iter().map(|d| (at / d).sin()));
        out.extend(dim.iter().map(|d| (at / d).cos()));
    }
    out
}

/// The rotary embedding's angles for each token of the deepest level, one
/// for each pair of channels: the first half of the pairs turn with the
/// column, the second with the row.
fn rotary(grid: usize) -> (Vec<f32>, Vec<f32>) {
    let half = HIDDEN / 2;
    let inverse: Vec<f32> = (0..half / 2)
        .map(|i| 1.0 / 10000_f32.powf((2 * i) as f32 / half as f32))
        .collect();
    let mut cos = Vec::with_capacity(grid * grid * half);
    let mut sin = Vec::with_capacity(grid * grid * half);
    for row in 0..grid {
        for column in 0..grid {
            for along in [column, row] {
                for frequency in &inverse {
                    let angle = along as f32 * frequency;
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
        }
    }
    (cos, sin)
}

/// PyTorch's bicubic weights for a tap `t` past the sample before it.
fn cubic(t: f32) -> [f32; 4] {
    let a = -0.75_f32;
    let near = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

/// `[c, from, from]` planes resized bicubically to `[to, to, c]`, as
/// PyTorch's `interpolate(mode="bicubic")` with half-pixel centres.
fn bicubic(values: &[f32], channels: usize, from: usize, to: usize) -> Vec<f32> {
    let scale = from as f32 / to as f32;
    let taps: Vec<([usize; 4], [f32; 4])> = (0..to)
        .map(|i| {
            let source = scale * (i as f32 + 0.5) - 0.5;
            let floor = source.floor();
            let index = |k: i64| (floor as i64 + k).clamp(0, from as i64 - 1) as usize;
            (
                [index(-1), index(0), index(1), index(2)],
                cubic(source - floor),
            )
        })
        .collect();
    let mut out = vec![0.0_f32; to * to * channels];
    for (c, plane) in values.chunks_exact(from * from).enumerate().take(channels) {
        let at = |y: usize, x: usize| plane.get(y * from + x).copied().unwrap_or(0.0);
        for (y, (rows, wy)) in taps.iter().enumerate() {
            for (x, (columns, wx)) in taps.iter().enumerate() {
                let mut sum = 0.0;
                for (row, weight) in rows.iter().zip(wy) {
                    let across: f32 = columns
                        .iter()
                        .zip(wx)
                        .map(|(column, w)| w * at(*row, *column))
                        .sum();
                    sum += weight * across;
                }
                if let Some(cell) = out.get_mut((y * to + x) * channels + c) {
                    *cell = sum;
                }
            }
        }
    }
    out
}

/// `image` scaled to a `side` square and normalized, channels last with
/// a fourth channel of zeros.
fn pixels(image: &Image<'_>, side: u32) -> Result<Vec<f32>, VisionError> {
    let scaled;
    let rgb = if (image.width, image.height) == (side, side) {
        image.rgb
    } else {
        matte_frame::check(image)?;
        scaled = crate::matte_net::triangle(image, side as usize, side as usize);
        &scaled
    };
    let mut out = Vec::with_capacity(rgb.len() / 3 * 4);
    for pixel in rgb.as_chunks::<3>().0 {
        for (c, byte) in pixel.iter().enumerate() {
            out.push((f32::from(*byte) / 255.0 - MEAN[c]) / SPREAD[c]);
        }
        out.push(0.0);
    }
    Ok(out)
}

/// `low` logits (`side` a side) scaled to `width` by `height`, through
/// the sigmoid: how much of each pixel is kept.
fn kept<B: Backend>(
    b: &mut B,
    low: &[f32],
    side: usize,
    (width, height): (usize, usize),
) -> Result<Vec<f32>, MlError> {
    let low = b.tensor(low, Shape::image(side, side, 1))?;
    let scaled = if (width, height) == (side, side) {
        low
    } else {
        b.resize(
            &low,
            height,
            width,
            Resize::Bilinear {
                align_corners: false,
            },
        )?
    };
    let kept = b.unary(Act::Sigmoid, &scaled)?;
    b.read(&kept)
}

/// What the model keeps of one frame.
struct Memory {
    /// The frame's place in the run.
    index: usize,
    /// `tokens x 64`, bfloat16 values.
    features: Vec<f32>,
    /// `HIDDEN`.
    pointer: Vec<f32>,
}

/// One frame's answer, as logits.
pub(crate) struct Step {
    /// `(side / 4)²` logits.
    pub(crate) logits: Vec<f32>,
    /// Above 0 when the object is in the frame.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the reference test reads it")
    )]
    pub(crate) object: f32,
}

/// The model built for one processor.
enum Net {
    Cpu(Box<Sam2<Cpu>>),
    Gpu {
        gpu: Arc<Gpu>,
        /// What it runs in 16-bit floats.
        half: Half,
        sam: Box<Sam2<GpuGraph>>,
    },
}

/// SAM 2.1 hiera tiny, loaded on one processor, with its memory of the
/// run.
pub struct FollowModel {
    net: Net,
    /// The side of the square frames are read at.
    side: usize,
    /// The prompted frames, in order.
    prompted: Vec<Memory>,
    /// The latest frames followed without a prompt, oldest first.
    followed: VecDeque<Memory>,
    /// The next frame's place in the run.
    next: usize,
    /// How many frames before this one it looks back at: [`MEMORIES`] - 1
    /// as trained, fewer for a quicker run.
    recent: usize,
}

impl FollowModel {
    /// Loads [`FOLLOW_WEIGHTS`] from the folder `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        Self::load_file(&weights.join(FOLLOW_WEIGHTS), compute)
    }

    /// Loads [`FOLLOW_WEIGHTS`] from the folder `weights`, reading frames
    /// at `side` (a whole number of 64; [`FOLLOW_SIDE`] as trained) and
    /// looking back at `recent` frames (6 as trained): a smaller side and
    /// fewer frames follow quicker, for a phone. `half` runs it in 16-bit
    /// floats on a GPU trusted with them: on a real clip its mattes kept
    /// those of 32-bit floats at the same IoU against the trained setting
    /// (to three places), and a frame took 13% less on a Mac.
    pub fn load_sized(
        weights: &Path,
        compute: Compute,
        side: u32,
        recent: usize,
        half: bool,
    ) -> Result<Self, VisionError> {
        let path = weights.join(FOLLOW_WEIGHTS);
        let refused = |message: String| VisionError::Weights {
            path: path.clone(),
            message,
        };
        if !path.is_file() {
            return Err(refused("missing".into()));
        }
        let file = read_weights(&path, "").map_err(|error| refused(error.to_string()))?;
        let half = if half { Half::ALL } else { Half::NONE };
        let mut model = Self::from_half(&file, compute, side as usize, half)?;
        model.set_recent(recent);
        Ok(model)
    }

    /// The model from the weights file `path`.
    fn load_file(path: &Path, compute: Compute) -> Result<Self, VisionError> {
        let refused = |message: String| VisionError::Weights {
            path: path.to_path_buf(),
            message,
        };
        if !path.is_file() {
            return Err(refused("missing".into()));
        }
        let file = read_weights(path, "").map_err(|error| refused(error.to_string()))?;
        Self::from(&file, compute, FOLLOW_SIDE as usize).map_err(|error| match error {
            VisionError::Model { message } => refused(message),
            other => other,
        })
    }

    /// The model from weights by name, built for `compute`, reading frames
    /// at `side`, a whole number of 64 pixels: [`FOLLOW_SIDE`] as trained,
    /// or smaller for quick tests.
    pub(crate) fn from(
        weights: &dyn Source,
        compute: Compute,
        side: usize,
    ) -> Result<Self, VisionError> {
        Self::from_half(weights, compute, side, Half::NONE)
    }

    /// [`Self::from`], running what `half` says in 16-bit floats on a GPU
    /// trusted with them.
    pub(crate) fn from_half(
        weights: &dyn Source,
        compute: Compute,
        side: usize,
        half: Half,
    ) -> Result<Self, VisionError> {
        if side == 0 || !side.is_multiple_of(64) {
            return Err(VisionError::Model {
                message: format!("a side of {side}, not a whole number of 64"),
            });
        }
        let net = match Place::of(compute, half)? {
            Place::Cpu => Net::Cpu(Box::new(
                Sam2::new(&mut Cpu, weights, side).map_err(model_error)?,
            )),
            Place::Gpu { gpu, half } => {
                let mut b = Place::graph(&gpu, half);
                let sam = Sam2::new(&mut b, weights, side).map_err(model_error)?;
                // The positions' projections are worked out as it loads.
                b.flush();
                Net::Gpu {
                    gpu,
                    half,
                    sam: Box::new(sam),
                }
            }
        };
        Ok(Self {
            net,
            side,
            prompted: Vec::new(),
            followed: VecDeque::new(),
            next: 0,
            recent: MEMORIES - 1,
        })
    }

    /// Looks back at only `recent` frames before each one (at least one,
    /// at most [`MEMORIES`] - 1).
    pub(crate) fn set_recent(&mut self, recent: usize) {
        self.recent = recent.clamp(1, MEMORIES - 1);
    }

    fn placing(&self) -> &Placing {
        match &self.net {
            Net::Cpu(sam) => &sam.placing,
            Net::Gpu { sam, .. } => &sam.placing,
        }
    }

    /// The next frame's logits, and what it leaves in the memory.
    pub(crate) fn advance(
        &mut self,
        image: &Image<'_>,
        prompt: Option<&Prompt>,
    ) -> Result<Step, VisionError> {
        let (width, height) = matte_frame::check(image)?;
        match prompt {
            Some(prompt) => prompt.check(width, height)?,
            None if self.prompted.is_empty() => {
                return Err(VisionError::Clicks {
                    reason: "the first frame of a run needs clicks or a painted mask",
                });
            }
            None => {}
        }
        let index = self.next;
        let ask = match prompt {
            Some(prompt) => self.prompted_ask(prompt, width, height)?,
            None => Ask::Follow(self.gather(index)),
        };
        let pixels = pixels(image, self.side as u32)?;
        let done = match &mut self.net {
            Net::Cpu(sam) => sam.frame(&mut Cpu, &pixels, &ask),
            Net::Gpu { gpu, half, sam } => {
                let mut b = Place::graph(gpu, *half);
                let done = sam.frame(&mut b, &pixels, &ask);
                b.flush();
                done
            }
        }
        .map_err(model_error)?;
        let memory = Memory {
            index,
            features: done.memory,
            pointer: done.pointer,
        };
        if prompt.is_some() {
            self.prompted.push(memory);
        } else {
            self.followed.push_back(memory);
            while self.followed.len() > POINTERS - 1 {
                self.followed.pop_front();
            }
        }
        self.next += 1;
        Ok(Step {
            logits: done.low,
            object: done.object,
        })
    }

    /// What a prompted frame asks: a painted mask taken as it is, or
    /// clicks, over the painted mask when there is one.
    fn prompted_ask(&self, prompt: &Prompt, width: u32, height: u32) -> Result<Ask, VisionError> {
        let side = self.side;
        let painted = prompt.mask.as_ref().map(|mask| {
            let share: Vec<f32> = mask.alpha.iter().map(|a| f32::from(*a) / 255.0).collect();
            let share = if (mask.width as usize, mask.height as usize) == (side, side) {
                share
            } else {
                resample(
                    &share,
                    (mask.width as usize, mask.height as usize),
                    (side, side),
                )
            };
            share
                .into_iter()
                .map(|v| if v >= 0.5 { 1.0 } else { 0.0 })
                .collect::<Vec<f32>>()
        });
        if prompt.clicks.is_empty() {
            let painted = painted.ok_or(VisionError::Clicks { reason: "none" })?;
            return Ok(Ask::Painted(painted));
        }
        let (sx, sy) = (side as f32 / width as f32, side as f32 / height as f32);
        let points = prompt
            .clicks
            .iter()
            .map(|click| Point {
                x: click.x * sx,
                y: click.y * sy,
                label: i32::from(click.keep),
            })
            .collect();
        // Clicks over a painted mask: the mask goes in as the decoder's
        // mask input, as logits of the user's certainty.
        let low = side / PIXEL;
        let painted = painted.map(|painted| {
            let logits: Vec<f32> = painted.iter().map(|m| m * MASK_SCALE + MASK_BIAS).collect();
            resample(&logits, (side, side), (low, low))
        });
        Ok(Ask::Clicks { points, painted })
    }

    /// The memories frame `index` looks back at: every prompted frame, as
    /// if it were just now, then the frames just before this one, furthest
    /// first; and the pointers of the prompted frames and of the frames up
    /// to [`POINTERS`] back, each split into four tokens.
    fn gather(&self, index: usize) -> Gathered {
        let placing = self.placing();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        let mut frames = 0;
        let mut add = |memory: &Memory, back: usize| {
            let temporal = &placing.temporal[back * MEM..(back + 1) * MEM];
            values.extend_from_slice(&memory.features);
            for (token, sines) in memory
                .features
                .as_chunks::<MEM>()
                .0
                .iter()
                .zip(placing.sines.as_chunks::<MEM>().0)
            {
                keys.extend(
                    token
                        .iter()
                        .zip(sines)
                        .zip(temporal)
                        .map(|((v, s), t)| v + (s + t)),
                );
            }
            frames += 1;
        };
        for memory in &self.prompted {
            add(memory, MEMORIES - 1);
        }
        for back in (1..=self.recent).rev() {
            if let Some(memory) = self.followed.iter().find(|m| m.index + back == index) {
                add(memory, back - 1);
            }
        }
        let mut offsets = Vec::new();
        let mut pointers = Vec::new();
        for memory in self.prompted.iter().filter(|m| m.index <= index) {
            offsets.push(index - memory.index);
            pointers.push(&memory.pointer);
        }
        for back in 1..POINTERS.min(index + 1) {
            if let Some(memory) = self.followed.iter().find(|m| m.index + back == index) {
                offsets.push(back);
                pointers.push(&memory.pointer);
            }
        }
        let sines = pointer_sines(&offsets);
        let (weight, bias) = &placing.age;
        for (pointer, sine) in pointers.iter().zip(sines.as_chunks::<HIDDEN>().0) {
            let place: Vec<f32> = weight
                .as_chunks::<HIDDEN>()
                .0
                .iter()
                .zip(bias)
                .map(|(row, b)| row.iter().zip(sine).map(|(w, s)| w * s).sum::<f32>() + b)
                .collect();
            values.extend_from_slice(pointer);
            for token in pointer.as_chunks::<MEM>().0 {
                keys.extend(token.iter().zip(&place).map(|(v, p)| v + p));
            }
        }
        Gathered {
            keys,
            values,
            frames,
            pointers: pointers.len() * (HIDDEN / MEM),
        }
    }

    /// `logits` scaled to a `width` by `height` matte.
    fn matte(&self, logits: &[f32], width: u32, height: u32) -> Result<Matte, VisionError> {
        let side = self.side / PIXEL;
        let size = (width as usize, height as usize);
        let kept = match &self.net {
            Net::Cpu(_) => kept(&mut Cpu, logits, side, size),
            Net::Gpu { gpu, .. } => kept(&mut Place::graph(gpu, Half::NONE), logits, side, size),
        }
        .map_err(model_error)?;
        let alpha = kept
            .into_iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8)
            .collect();
        Matte::new(width, height, alpha).ok_or_else(|| VisionError::Model {
            message: "a matte of another size than the frame".into(),
        })
    }
}

impl Follower for FollowModel {
    fn id(&self) -> &str {
        FOLLOW_MODEL
    }

    fn reset(&mut self) {
        self.prompted.clear();
        self.followed.clear();
        self.next = 0;
    }

    fn step(&mut self, image: &Image<'_>, prompt: Option<&Prompt>) -> Result<Matte, VisionError> {
        let step = self.advance(image, prompt)?;
        self.matte(&step.logits, image.width, image.height)
    }
}

/// Whether `path` holds SAM 2.1 hiera tiny's weights as transformers
/// publishes them: every weight the model reads, each its shape.
pub fn check_follow_weights(path: &Path) -> Result<(), VisionError> {
    FollowModel::load_file(path, Compute::Cpu).map(drop)
}

#[cfg(test)]
mod tests;
