//! MobileSAM on cutlass-ml: click-to-select.
//!
//! The encoder (TinyViT) reads a frame resized to 1024 on its longest
//! side, padded to a 1024 square, and returns 256 channels on a 64 by 64
//! grid. The decoder (SAM's) turns those and the clicks into four
//! low-resolution masks: the first for several clicks, and three
//! candidates for one click.
//!
//! The weights are read from `mobile_sam.pt` as MobileSAM publishes it.
//! Each batch norm is folded into its convolution, the attention scale
//! into the query weights, and each window attention's bias table is
//! spread into its full square as the model loads. Both parts run in
//! 32-bit floats, on the CPU or the GPU.

use std::path::Path;
use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Fill, Post, Shape};
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};
use crate::frame::{self, MODEL_SIDE, Resized};
use crate::mask::{self, LOW_RES, Mask};
use crate::{Click, Image, Selector, VisionError, check_clicks};

/// The weights, in the folder passed to [`MobileSam::load`]: the
/// checkpoint as MobileSAM publishes it.
pub const MOBILE_SAM_WEIGHTS: &str = "mobile_sam.pt";

/// The decoder's masks: one for several clicks, then three for one click.
const CANDIDATES: usize = 4;
/// The side of the encoder's grid.
const GRID: usize = 64;
/// The channels of the encoder's output and the decoder's tokens.
const DIM: usize = 256;
/// SAM's pixel mean and spread, on 0 to 255.
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];
/// Batch norm's and layer norm's epsilon, and `LayerNorm2d`'s.
const BN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;
const LN2D_EPS: f32 = 1e-6;
/// The channels of each attention head, in both parts.
const HEAD: usize = 32;

/// A convolution then a batch norm (`Conv2d_BN`), folded into one.
fn conv_bn<B: Backend>(
    b: &mut B,
    w: &dyn Source,
    name: &str,
    spec: ConvSpec,
    act: Act,
) -> Result<B::Conv, MlError> {
    let (weight, bias) = folded(w, name, spec)?;
    b.conv_weights(spec, &weight, Some(&bias), Post::act(act))
}

/// The weight and bias of a `Conv2d_BN`, the batch norm folded in.
fn folded(w: &dyn Source, name: &str, spec: ConvSpec) -> Result<(Vec<f32>, Vec<f32>), MlError> {
    let (out, taps) = (spec.outputs, spec.kernel.0 * spec.kernel.1);
    let shape = [out, spec.inputs / spec.groups, spec.kernel.0, spec.kernel.1];
    let weight = w.get(&format!("{name}.c.weight"), &shape)?;
    let gamma = w.get(&format!("{name}.bn.weight"), &[out])?;
    let beta = w.get(&format!("{name}.bn.bias"), &[out])?;
    let mean = w.get(&format!("{name}.bn.running_mean"), &[out])?;
    let var = w.get(&format!("{name}.bn.running_var"), &[out])?;
    let per = spec.inputs / spec.groups * taps;
    let mut folded = weight.to_vec();
    let mut bias = vec![0.0; out];
    for o in 0..out {
        let factor = gamma[o] / (var[o] + BN_EPS).sqrt();
        for value in &mut folded[o * per..(o + 1) * per] {
            *value *= factor;
        }
        bias[o] = beta[o] - mean[o] * factor;
    }
    Ok((folded, bias))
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

/// `x`, `rows` tokens of `heads` heads side by side, as `heads` maps of
/// `rows` tokens each.
fn split_heads<B: Backend>(
    b: &mut B,
    x: &B::Tensor,
    batch: usize,
    heads: usize,
) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    let (rows, width) = (s.w, s.c / heads);
    b.permute(
        x,
        [batch, rows, heads, width, 1, 1],
        [0, 2, 1, 3, 4, 5],
        Shape::new(batch, heads, rows, width),
    )
}

/// The inverse of [`split_heads`].
fn join_heads<B: Backend>(b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    b.permute(
        x,
        [s.n, s.h, s.w, s.c, 1, 1],
        [0, 2, 1, 3, 4, 5],
        Shape::new(s.n, 1, s.w, s.h * s.c),
    )
}

/// TinyViT's inverted bottleneck (`MBConv`), or its patch merging when
/// `merge`: a 1 by 1 convolution, a depthwise 3 by 3, a 1 by 1.
struct Bottleneck<B: Backend> {
    convs: [B::Conv; 3],
    residual: bool,
}

impl<B: Backend> Bottleneck<B> {
    fn mbconv(b: &mut B, w: &dyn Source, name: &str, dim: usize) -> Result<Self, MlError> {
        let hidden = dim * 4;
        Ok(Self {
            convs: [
                conv_bn(
                    b,
                    w,
                    &format!("{name}.conv1"),
                    ConvSpec::square(dim, hidden, 1, 1, 0),
                    Act::Gelu,
                )?,
                conv_bn(
                    b,
                    w,
                    &format!("{name}.conv2"),
                    ConvSpec::square(hidden, hidden, 3, 1, 1).grouped(hidden),
                    Act::Gelu,
                )?,
                conv_bn(
                    b,
                    w,
                    &format!("{name}.conv3"),
                    ConvSpec::square(hidden, dim, 1, 1, 0),
                    Act::Gelu,
                )?,
            ],
            residual: true,
        })
    }

    fn merge(
        b: &mut B,
        w: &dyn Source,
        name: &str,
        dim: usize,
        out: usize,
        stride: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            convs: [
                conv_bn(
                    b,
                    w,
                    &format!("{name}.conv1"),
                    ConvSpec::square(dim, out, 1, 1, 0),
                    Act::Gelu,
                )?,
                conv_bn(
                    b,
                    w,
                    &format!("{name}.conv2"),
                    ConvSpec::square(out, out, 3, stride, 1).grouped(out),
                    Act::Gelu,
                )?,
                conv_bn(
                    b,
                    w,
                    &format!("{name}.conv3"),
                    ConvSpec::square(out, out, 1, 1, 0),
                    Act::None,
                )?,
            ],
            residual: false,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let [first, second, third] = &self.convs;
        let y = b.conv(first, x, None)?;
        let y = b.conv(second, &y, None)?;
        b.conv(third, &y, self.residual.then_some(x))
    }
}

/// One TinyViT block: attention within windows, a depthwise 3 by 3, and
/// an MLP, on a map channels last.
struct Block<B: Backend> {
    dim: usize,
    heads: usize,
    window: usize,
    norm: Norm<B>,
    /// The queries (times the attention's scale), keys and values.
    qkv: [B::Conv; 3],
    /// The learned bias of each head between each two places in a
    /// window, `1 x heads x n x n`.
    bias: B::Tensor,
    proj: B::Conv,
    local: B::Conv,
    mlp_norm: Norm<B>,
    fc1: B::Conv,
    fc2: B::Conv,
}

impl<B: Backend> Block<B> {
    fn new(
        b: &mut B,
        w: &dyn Source,
        name: &str,
        dim: usize,
        window: usize,
    ) -> Result<Self, MlError> {
        let heads = dim / HEAD;
        // Each head's rows are its query, key and value one after another;
        // here each of the three becomes its own convolution.
        let weight = w.get(&format!("{name}.attn.qkv.weight"), &[3 * dim, dim])?;
        let bias = w.get(&format!("{name}.attn.qkv.bias"), &[3 * dim])?;
        let scale = 1.0 / (HEAD as f32).sqrt();
        let mut part = |which: usize, factor: f32| {
            let (mut ws, mut bs) = (Vec::with_capacity(dim * dim), Vec::with_capacity(dim));
            for head in 0..heads {
                let first = head * 3 * HEAD + which * HEAD;
                for row in first..first + HEAD {
                    ws.extend(
                        weight[row * dim..(row + 1) * dim]
                            .iter()
                            .map(|v| v * factor),
                    );
                    bs.push(bias[row] * factor);
                }
            }
            let spec = ConvSpec::square(dim, dim, 1, 1, 0);
            b.conv_weights(spec, &ws, Some(&bs), Post::default())
        };
        let qkv = [part(0, scale)?, part(1, 1.0)?, part(2, 1.0)?];
        let n = window * window;
        let (table, offsets) = offsets(window);
        let biases = w.get(&format!("{name}.attn.attention_biases"), &[heads, offsets])?;
        let mut full = Vec::with_capacity(heads * n * n);
        for head in 0..heads {
            full.extend(table.iter().map(|at| biases[head * offsets + at]));
        }
        let hidden = dim * 4;
        Ok(Self {
            dim,
            heads,
            window,
            norm: Norm::new(b, w, &format!("{name}.attn.norm"), dim, LN_EPS)?,
            qkv,
            bias: b.tensor(&full, Shape::new(1, heads, n, n))?,
            proj: linear(b, w, &format!("{name}.attn.proj"), (dim, dim), Act::None)?,
            local: conv_bn(
                b,
                w,
                &format!("{name}.local_conv"),
                ConvSpec::square(dim, dim, 3, 1, 1).grouped(dim),
                Act::None,
            )?,
            mlp_norm: Norm::new(b, w, &format!("{name}.mlp.norm"), dim, LN_EPS)?,
            fc1: linear(b, w, &format!("{name}.mlp.fc1"), (dim, hidden), Act::Gelu)?,
            fc2: linear(b, w, &format!("{name}.mlp.fc2"), (hidden, dim), Act::None)?,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let (ws, c) = (self.window, self.dim);
        // Padded with zeros at the bottom and right to whole windows; the
        // padding takes part in the attention, as in TinyViT.
        let (ph, pw) = (s.h.next_multiple_of(ws), s.w.next_multiple_of(ws));
        let padded = if (ph, pw) == (s.h, s.w) {
            x.clone()
        } else {
            b.pad(x, [0, 0, ph - s.h, pw - s.w], Fill::Zeros)?
        };
        let (nh, nw) = (ph / ws, pw / ws);
        let (count, n) = (nh * nw, ws * ws);
        let windows = b.permute(
            &padded,
            [nh, ws, nw, ws, c, 1],
            [0, 2, 1, 3, 4, 5],
            Shape::new(count, 1, n, c),
        )?;
        let normed = self.norm.forward(b, &windows)?;
        let [q, k, v] = &self.qkv;
        let mut heads = Vec::with_capacity(3);
        for conv in [q, k, v] {
            let projected = b.conv(conv, &normed, None)?;
            heads.push(split_heads(b, &projected, count, self.heads)?);
        }
        let [q, k, v] = heads.as_slice() else {
            return Err(MlError::Shape);
        };
        let out = b.attention(q, k, v, &[&self.bias])?;
        let joined = join_heads(b, &out)?;
        // The residual added in the windows' order; the padding's is
        // dropped with the padding.
        let projected = b.conv(&self.proj, &joined, Some(&windows))?;
        let image = b.permute(
            &projected,
            [nh, nw, ws, ws, c, 1],
            [0, 2, 1, 3, 4, 5],
            Shape::new(1, ph, pw, c),
        )?;
        let x = if (ph, pw) == (s.h, s.w) {
            image
        } else {
            b.crop(&image, 0, 0, s.h, s.w)?
        };
        let x = b.conv(&self.local, &x, None)?;
        let normed = self.mlp_norm.forward(b, &x)?;
        let hidden = b.conv(&self.fc1, &normed, None)?;
        b.conv(&self.fc2, &hidden, Some(&x))
    }
}

/// For a `window` square, each pair of places' index into a head's bias
/// table, as TinyViT numbers the offsets, and how many offsets there are.
fn offsets(window: usize) -> (Vec<usize>, usize) {
    let points: Vec<(usize, usize)> = (0..window)
        .flat_map(|y| (0..window).map(move |x| (y, x)))
        .collect();
    let mut seen: Vec<(usize, usize)> = Vec::new();
    let mut table = Vec::with_capacity(points.len() * points.len());
    for a in &points {
        for p in &points {
            let offset = (a.0.abs_diff(p.0), a.1.abs_diff(p.1));
            let at = seen.iter().position(|o| *o == offset).unwrap_or_else(|| {
                seen.push(offset);
                seen.len() - 1
            });
            table.push(at);
        }
    }
    (table, seen.len())
}

/// One of TinyViT's layers after the first: its blocks, then the merge,
/// if any.
type Layer<B> = (Vec<Block<B>>, Option<Bottleneck<B>>);

/// TinyViT-5M as MobileSAM configures it, and SAM's neck.
struct Encoder<B: Backend> {
    stem: [B::Conv; 2],
    mbconvs: Vec<Bottleneck<B>>,
    /// The layers after the first.
    layers: Vec<Layer<B>>,
    merge0: Bottleneck<B>,
    neck: [(B::Conv, Norm<B>); 2],
}

impl<B: Backend> Encoder<B> {
    fn new(b: &mut B, w: &dyn Source) -> Result<Self, MlError> {
        let e = "image_encoder";
        // The image comes with a fourth channel of zeros, which a zero
        // weight reads, so the GPU reads a pixel's channels four at once.
        let (rgb, bias) = folded(
            w,
            &format!("{e}.patch_embed.seq.0"),
            ConvSpec::square(3, 32, 3, 2, 1),
        )?;
        let mut weight = vec![0.0; 32 * 4 * 9];
        for (o, filter) in rgb.chunks(3 * 9).enumerate() {
            weight[o * 4 * 9..(o * 4 + 3) * 9].copy_from_slice(filter);
        }
        let stem = [
            b.conv_weights(
                ConvSpec::square(4, 32, 3, 2, 1),
                &weight,
                Some(&bias),
                Post::act(Act::Gelu),
            )?,
            conv_bn(
                b,
                w,
                &format!("{e}.patch_embed.seq.2"),
                ConvSpec::square(32, 64, 3, 2, 1),
                Act::None,
            )?,
        ];
        let mbconvs = (0..2)
            .map(|i| Bottleneck::mbconv(b, w, &format!("{e}.layers.0.blocks.{i}"), 64))
            .collect::<Result<_, _>>()?;
        let merge0 = Bottleneck::merge(b, w, &format!("{e}.layers.0.downsample"), 64, 128, 2)?;
        // Each layer's width, depth and window, and where it merges to.
        let plan = [
            (128, 2, 7, Some((160, 2))),
            (160, 6, 14, Some((320, 1))),
            (320, 2, 7, None),
        ];
        let mut layers = Vec::new();
        for (i, (dim, depth, window, merge)) in plan.into_iter().enumerate() {
            let at = format!("{e}.layers.{}", i + 1);
            let blocks = (0..depth)
                .map(|k| Block::new(b, w, &format!("{at}.blocks.{k}"), dim, window))
                .collect::<Result<_, _>>()?;
            let merge = merge
                .map(|(out, stride)| {
                    Bottleneck::merge(b, w, &format!("{at}.downsample"), dim, out, stride)
                })
                .transpose()?;
            layers.push((blocks, merge));
        }
        let neck_conv = |b: &mut B, at: usize, spec: ConvSpec| {
            let weight = w.get(
                &format!("{e}.neck.{at}.weight"),
                &[spec.outputs, spec.inputs, spec.kernel.0, spec.kernel.1],
            )?;
            b.conv_weights(spec, weight, None, Post::default())
        };
        let neck = [
            (
                neck_conv(b, 0, ConvSpec::square(320, DIM, 1, 1, 0))?,
                Norm::new(b, w, &format!("{e}.neck.1"), DIM, LN2D_EPS)?,
            ),
            (
                neck_conv(b, 2, ConvSpec::square(DIM, DIM, 3, 1, 1))?,
                Norm::new(b, w, &format!("{e}.neck.3"), DIM, LN2D_EPS)?,
            ),
        ];
        Ok(Self {
            stem,
            mbconvs,
            layers,
            merge0,
            neck,
        })
    }

    /// The image normalised and padded to 1024 square, channels last, to
    /// its 64 by 64 by 256 embeddings.
    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let [first, second] = &self.stem;
        let x = b.conv(first, x, None)?;
        let mut x = b.conv(second, &x, None)?;
        for mbconv in &self.mbconvs {
            x = mbconv.forward(b, &x)?;
        }
        x = self.merge0.forward(b, &x)?;
        for (blocks, merge) in &self.layers {
            for block in blocks {
                x = block.forward(b, &x)?;
            }
            if let Some(merge) = merge {
                x = merge.forward(b, &x)?;
            }
        }
        for (conv, norm) in &self.neck {
            x = b.conv(conv, &x, None)?;
            x = norm.forward(b, &x)?;
        }
        Ok(x)
    }
}

/// Which side of an attention is the few tokens.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Small {
    Queries,
    Keys,
}

/// SAM's attention, its inner width `256 / rate` split over eight heads.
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
    /// to it there: the keys' with the queries few, the queries' with the
    /// keys few. None where neither side reads the positions.
    pe: Option<B::Tensor>,
}

impl<B: Backend> Attention<B> {
    fn new(
        b: &mut B,
        w: &dyn Source,
        name: &str,
        (rate, small): (usize, Small),
        dense_pe: Option<&B::Tensor>,
    ) -> Result<Self, MlError> {
        let heads = 8;
        let inner = DIM / rate;
        let width = inner / heads;
        let read = |what: &str, factor: f32| -> Result<(Vec<f32>, Vec<f32>), MlError> {
            let weight = w.get(&format!("{name}.{what}.weight"), &[inner, DIM])?;
            let bias = w.get(&format!("{name}.{what}.bias"), &[inner])?;
            Ok((
                weight.iter().map(|v| v * factor).collect(),
                bias.iter().map(|v| v * factor).collect(),
            ))
        };
        let spec = ConvSpec::square(DIM, inner, 1, 1, 0);
        let mut convs = Vec::with_capacity(3);
        let mut pe = None;
        let scale = 1.0 / (width as f32).sqrt();
        for (what, factor) in [("q_proj", scale), ("k_proj", 1.0), ("v_proj", 1.0)] {
            let (weight, bias) = read(what, factor)?;
            let image_side = match small {
                Small::Queries => what == "k_proj",
                Small::Keys => what == "q_proj",
            };
            if let (true, Some(dense_pe)) = (image_side, dense_pe) {
                let plain = b.conv_weights(spec, &weight, None, Post::default())?;
                pe = Some(b.conv(&plain, dense_pe, None)?);
            }
            convs.push(b.conv_weights(spec, &weight, Some(&bias), Post::default())?);
        }
        let (Some(v), Some(k), Some(q)) = (convs.pop(), convs.pop(), convs.pop()) else {
            return Err(MlError::Shape);
        };
        let weight = w.get(&format!("{name}.out_proj.weight"), &[DIM, inner])?;
        let bias = w.get(&format!("{name}.out_proj.bias"), &[DIM])?;
        let out = match small {
            Small::Keys => b.conv_weights(
                ConvSpec::square(inner, DIM, 1, 1, 0),
                weight,
                Some(bias),
                Post::default(),
            )?,
            Small::Queries => {
                // Input `h * inner + c` is head h's answer on channel c,
                // which counts only on head h's own channels.
                let mut spread = vec![0.0; DIM * heads * inner];
                for o in 0..DIM {
                    for c in 0..inner {
                        spread[(o * heads + c / width) * inner + c] = weight[o * inner + c];
                    }
                }
                b.conv_weights(
                    ConvSpec::square(heads * inner, DIM, 1, 1, 0),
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

/// One layer of SAM's two-way transformer.
struct TwoWay<B: Backend> {
    self_attn: Attention<B>,
    norm1: Norm<B>,
    to_image: Attention<B>,
    norm2: Norm<B>,
    lin1: B::Conv,
    lin2: B::Conv,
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
        dense_pe: &B::Tensor,
    ) -> Result<Self, MlError> {
        let norm = |b: &mut B, k: usize| Norm::new(b, w, &format!("{name}.norm{k}"), DIM, LN_EPS);
        Ok(Self {
            self_attn: Attention::new(b, w, &format!("{name}.self_attn"), (1, Small::Keys), None)?,
            norm1: norm(b, 1)?,
            to_image: Attention::new(
                b,
                w,
                &format!("{name}.cross_attn_token_to_image"),
                (2, Small::Queries),
                Some(dense_pe),
            )?,
            norm2: norm(b, 2)?,
            lin1: linear(b, w, &format!("{name}.mlp.lin1"), (DIM, 2048), Act::Relu)?,
            lin2: linear(b, w, &format!("{name}.mlp.lin2"), (2048, DIM), Act::None)?,
            norm3: norm(b, 3)?,
            norm4: norm(b, 4)?,
            to_token: Attention::new(
                b,
                w,
                &format!("{name}.cross_attn_image_to_token"),
                (2, Small::Keys),
                Some(dense_pe),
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
        let hidden = b.conv(&self.lin1, &queries, None)?;
        let queries = b.conv(&self.lin2, &hidden, Some(&queries))?;
        let queries = self.norm3.forward(b, &queries)?;
        let q = b.binary(Binary::Add, &queries, query_pe)?;
        let keys = self
            .to_token
            .forward(b, (&keys, &q, &queries), Some(&keys))?;
        let keys = self.norm4.forward(b, &keys)?;
        Ok((queries, keys))
    }
}

/// What turns clicks into tokens: SAM's prompt encoder for points.
struct Prompt {
    /// Random Fourier features, 2 by 128.
    gaussian: Vec<f32>,
    /// The learned embedding of a removing and a keeping click, then of a
    /// box's top-left and bottom-right corners.
    points: [Vec<f32>; 4],
    not_a_point: Vec<f32>,
}

impl Prompt {
    fn new(w: &dyn Source) -> Result<Self, MlError> {
        let p = "prompt_encoder";
        let point = |k: usize| -> Result<Vec<f32>, MlError> {
            Ok(
                w.get(&format!("{p}.point_embeddings.{k}.weight"), &[1, DIM])?
                    .to_vec(),
            )
        };
        Ok(Self {
            gaussian: w
                .get(
                    &format!("{p}.pe_layer.positional_encoding_gaussian_matrix"),
                    &[2, DIM / 2],
                )?
                .to_vec(),
            points: [point(0)?, point(1)?, point(2)?, point(3)?],
            not_a_point: w
                .get(&format!("{p}.not_a_point_embed.weight"), &[1, DIM])?
                .to_vec(),
        })
    }

    /// The position of a point at `x`, `y` from 0 to 1.
    fn encode(&self, x: f32, y: f32, out: &mut Vec<f32>) {
        let (x, y) = (2.0 * x - 1.0, 2.0 * y - 1.0);
        let half = DIM / 2;
        let angles: Vec<f32> = (0..half)
            .map(|j| {
                let along = x * self.gaussian[j] + y * self.gaussian[half + j];
                2.0 * std::f32::consts::PI * along
            })
            .collect();
        out.extend(angles.iter().map(|a| a.sin()));
        out.extend(angles.iter().map(|a| a.cos()));
    }

    /// The positions of every cell of the encoder's grid, row by row.
    fn grid(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(GRID * GRID * DIM);
        for y in 0..GRID {
            for x in 0..GRID {
                let at = |i: usize| (i as f32 + 0.5) / GRID as f32;
                self.encode(at(x), at(y), &mut out);
            }
        }
        out
    }

    /// The tokens of points in the 1024 square, each `x`, `y` and 1 to
    /// keep, 0 to remove, 2 and 3 for a box's top-left and bottom-right
    /// corners, or -1 for SAM's padding point.
    fn tokens(&self, points: &[[f32; 3]], out: &mut Vec<f32>) {
        let side = MODEL_SIDE as f32;
        for [x, y, label] in points {
            let start = out.len();
            if *label < 0.0 {
                out.extend_from_slice(&self.not_a_point);
                continue;
            }
            self.encode((x + 0.5) / side, (y + 0.5) / side, out);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let own = &self.points[(label.round() as usize).min(3)];
            for (value, add) in out[start..].iter_mut().zip(own) {
                *value += add;
            }
        }
    }
}

/// SAM's mask decoder, with the prompt encoder's parts it reads.
struct Decoder<B: Backend> {
    prompt: Prompt,
    /// The iou token then the four mask tokens.
    tokens: Vec<f32>,
    /// What a frame with no mask prompt adds to every cell.
    no_mask: B::Tensor,
    layers: [TwoWay<B>; 2],
    last: Attention<B>,
    last_norm: Norm<B>,
    up1: B::Conv,
    up_norm: Norm<B>,
    up2: B::Conv,
    /// The four hypernetworks side by side, as grouped convolutions.
    hyper: [B::Conv; 3],
    iou: [B::Conv; 3],
}

impl<B: Backend> Decoder<B> {
    fn new(b: &mut B, w: &dyn Source) -> Result<Self, MlError> {
        let d = "mask_decoder";
        let prompt = Prompt::new(w)?;
        let mut tokens = w.get(&format!("{d}.iou_token.weight"), &[1, DIM])?.to_vec();
        tokens.extend_from_slice(w.get(&format!("{d}.mask_tokens.weight"), &[CANDIDATES, DIM])?);
        let no_mask = w.get("prompt_encoder.no_mask_embed.weight", &[1, DIM])?;
        let no_mask = b.tensor(no_mask, Shape::new(1, 1, 1, DIM))?;
        // The grid's positions, read only through the projections.
        let dense_pe = b.tensor(&prompt.grid(), Shape::new(1, 1, GRID * GRID, DIM))?;
        let t = format!("{d}.transformer");
        let layers = [
            TwoWay::new(b, w, &format!("{t}.layers.0"), true, &dense_pe)?,
            TwoWay::new(b, w, &format!("{t}.layers.1"), false, &dense_pe)?,
        ];
        let last = Attention::new(
            b,
            w,
            &format!("{t}.final_attn_token_to_image"),
            (2, Small::Queries),
            Some(&dense_pe),
        )?;
        let up = |b: &mut B, at: usize, inputs: usize, outputs: usize, act: Act| {
            let name = format!("{d}.output_upscaling.{at}");
            let weight = w.get(&format!("{name}.weight"), &[inputs, outputs, 2, 2])?;
            let bias = w.get(&format!("{name}.bias"), &[outputs])?;
            b.conv_weights(
                ConvSpec::transposed(inputs, outputs, 2, 2, 0),
                weight,
                Some(bias),
                Post::act(act),
            )
        };
        let up1 = up(b, 0, DIM, 64, Act::None)?;
        let up_norm = Norm::new(b, w, &format!("{d}.output_upscaling.1"), 64, LN2D_EPS)?;
        let up2 = up(b, 3, 64, 32, Act::Gelu)?;
        let widths = [
            (DIM, DIM, Act::Relu),
            (DIM, DIM, Act::Relu),
            (DIM, 32, Act::None),
        ];
        let mut hyper = Vec::with_capacity(3);
        for (layer, (inputs, outputs, act)) in widths.into_iter().enumerate() {
            let mut weight = Vec::with_capacity(CANDIDATES * inputs * outputs);
            let mut bias = Vec::with_capacity(CANDIDATES * outputs);
            for token in 0..CANDIDATES {
                let name = format!("{d}.output_hypernetworks_mlps.{token}.layers.{layer}");
                weight.extend_from_slice(w.get(&format!("{name}.weight"), &[outputs, inputs])?);
                bias.extend_from_slice(w.get(&format!("{name}.bias"), &[outputs])?);
            }
            let spec = ConvSpec::square(CANDIDATES * inputs, CANDIDATES * outputs, 1, 1, 0)
                .grouped(CANDIDATES);
            hyper.push(b.conv_weights(spec, &weight, Some(&bias), Post::act(act))?);
        }
        let iou_widths = [(DIM, Act::Relu), (DIM, Act::Relu), (CANDIDATES, Act::None)];
        let mut iou = Vec::with_capacity(3);
        for (layer, (outputs, act)) in iou_widths.into_iter().enumerate() {
            let name = format!("{d}.iou_prediction_head.layers.{layer}");
            iou.push(linear(b, w, &name, (DIM, outputs), act)?);
        }
        let three = |v: Vec<B::Conv>| <[B::Conv; 3]>::try_from(v).map_err(|_| MlError::Shape);
        Ok(Self {
            prompt,
            tokens,
            no_mask,
            layers,
            last,
            last_norm: Norm::new(b, w, &format!("{t}.norm_final_attn"), DIM, LN_EPS)?,
            up1,
            up_norm,
            up2,
            hyper: three(hyper)?,
            iou: three(iou)?,
        })
    }

    /// The four scores then the four masks of 256 by 256 logits, for
    /// `points` on `embeddings` (`1 x 64 x 64 x 256`).
    fn forward(
        &self,
        b: &mut B,
        embeddings: &B::Tensor,
        points: &[[f32; 3]],
    ) -> Result<B::Tensor, MlError> {
        let mut tokens = self.tokens.clone();
        self.prompt.tokens(points, &mut tokens);
        let count = tokens.len() / DIM;
        let tokens = b.tensor(&tokens, Shape::new(1, 1, count, DIM))?;
        let image = b.reshape(embeddings, Shape::new(1, 1, GRID * GRID, DIM))?;
        let image = b.binary(Binary::Add, &image, &self.no_mask)?;
        let (mut queries, mut keys) = (tokens.clone(), image);
        for layer in &self.layers {
            (queries, keys) = layer.forward(b, (queries, keys), &tokens)?;
        }
        let q = b.binary(Binary::Add, &queries, &tokens)?;
        let queries = self.last.forward(b, (&q, &keys, &keys), Some(&queries))?;
        let queries = self.last_norm.forward(b, &queries)?;

        let image = b.reshape(&keys, Shape::new(1, GRID, GRID, DIM))?;
        let up = b.conv(&self.up1, &image, None)?;
        let up = self.up_norm.forward(b, &up)?;
        let up = b.unary(Act::Gelu, &up)?;
        let up = b.conv(&self.up2, &up, None)?;
        let side = LOW_RES * LOW_RES;
        let up = b.reshape(&up, Shape::new(1, 1, side, 32))?;

        let masks = b.crop(&queries, 0, 1, 1, CANDIDATES)?;
        let mut hyper = b.reshape(&masks, Shape::new(1, 1, 1, CANDIDATES * DIM))?;
        for conv in &self.hyper {
            hyper = b.conv(conv, &hyper, None)?;
        }
        let hyper = b.reshape(&hyper, Shape::new(1, 1, CANDIDATES, 32))?;
        let masks = b.matmul(&hyper, &up, true)?;
        let masks = b.reshape(&masks, Shape::new(1, 1, 1, CANDIDATES * side))?;

        let mut iou = b.crop(&queries, 0, 0, 1, 1)?;
        for conv in &self.iou {
            iou = b.conv(conv, &iou, None)?;
        }
        b.concat(&[&iou, &masks])
    }
}

/// MobileSAM, its parts packed for one backend, and the last frame read.
struct Sam<B: Backend> {
    encoder: Encoder<B>,
    decoder: Decoder<B>,
    frame: Option<Encoded<B>>,
}

/// The last frame the encoder read.
struct Encoded<B: Backend> {
    /// `1 x 64 x 64 x 256`, channels last.
    embeddings: B::Tensor,
    source: (u32, u32),
    resized: (u32, u32),
    scale: f32,
}

impl<B: Backend> Sam<B> {
    fn new(b: &mut B, w: &dyn Source) -> Result<Self, MlError> {
        Ok(Self {
            encoder: Encoder::new(b, w)?,
            decoder: Decoder::new(b, w)?,
            frame: None,
        })
    }

    fn encode(&mut self, b: &mut B, resized: &Resized, source: (u32, u32)) -> Result<(), MlError> {
        self.frame = None;
        let side = MODEL_SIDE as usize;
        let (w, h) = (resized.width as usize, resized.height as usize);
        if w > side || h > side || resized.hwc.len() != w * h * 3 {
            return Err(MlError::Shape);
        }
        // Normalised, then padded with zeros at the bottom and right,
        // and a fourth channel of zeros (see the stem).
        let mut values = vec![0.0; side * side * 4];
        for (y, row) in resized.hwc.chunks(w * 3).enumerate() {
            let to = &mut values[y * side * 4..(y * side + w) * 4];
            for (pixel, rgb) in to.chunks_mut(4).zip(row.chunks(3)) {
                for (i, (out, value)) in pixel.iter_mut().zip(rgb).enumerate() {
                    *out = (value - MEAN[i]) / STD[i];
                }
            }
        }
        let x = b.tensor(&values, Shape::image(side, side, 4))?;
        let embeddings = self.encoder.forward(b, &x)?;
        if b.shape(&embeddings) != Shape::image(GRID, GRID, DIM) {
            return Err(MlError::Shape);
        }
        self.frame = Some(Encoded {
            embeddings,
            source,
            resized: (resized.width, resized.height),
            scale: resized.scale,
        });
        Ok(())
    }

    /// The decoder's four scores and four masks of logits for points in
    /// the resized frame. Each point is `x`, `y`, and 1 to keep or 0 to
    /// remove.
    fn low_res(&self, b: &mut B, points: &[[f32; 3]]) -> Result<(Vec<f32>, Vec<f32>), MlError> {
        let frame = self.frame.as_ref().ok_or(MlError::Shape)?;
        // SAM's padding point closes a prompt that has no box.
        let boxed = points.iter().any(|point| point[2] > 1.5);
        let pad = (!boxed).then_some([0.0, 0.0, -1.0]);
        let prompt: Vec<[f32; 3]> = points.iter().copied().chain(pad).collect();
        let out = self.decoder.forward(b, &frame.embeddings, &prompt)?;
        let mut values = b.read(&out)?;
        if values.len() != CANDIDATES * (1 + LOW_RES * LOW_RES) {
            return Err(MlError::Shape);
        }
        let logits = values.split_off(CANDIDATES);
        Ok((values, logits))
    }
}

/// How the encoded frame was fitted: its size, its size resized, and
/// the scale between them.
type Fitted = ((u32, u32), (u32, u32), f32);

/// The model built for one processor.
enum Net {
    Cpu(Box<Sam<Cpu>>),
    Gpu {
        gpu: Arc<Gpu>,
        sam: Box<Sam<GpuGraph>>,
    },
}

/// MobileSAM, loaded on one processor.
pub struct MobileSam {
    net: Net,
}

impl MobileSam {
    /// Loads [`MOBILE_SAM_WEIGHTS`] from `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(MOBILE_SAM_WEIGHTS);
        let refused = |message: String| VisionError::Weights {
            path: path.clone(),
            message,
        };
        if !path.is_file() {
            return Err(refused("missing".into()));
        }
        let file =
            crate::engine::read_weights(&path, "").map_err(|error| refused(error.to_string()))?;
        Self::from(&file, compute).map_err(|error| match error {
            VisionError::Model { message } => refused(message),
            other => other,
        })
    }

    /// The model from weights by name, built for `compute`.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        let net = match Place::of(compute, Half::NONE)? {
            Place::Cpu => Net::Cpu(Box::new(Sam::new(&mut Cpu, weights).map_err(model_error)?)),
            Place::Gpu { gpu, .. } => {
                let mut b = Place::graph(&gpu, Half::NONE);
                let sam = Sam::new(&mut b, weights).map_err(model_error)?;
                // The positions' projections are worked out as it loads.
                b.flush();
                Net::Gpu {
                    gpu,
                    sam: Box::new(sam),
                }
            }
        };
        Ok(Self { net })
    }

    /// Runs the encoder on a frame [`frame::resize`] already checked.
    fn encode_resized(&mut self, resized: &Resized, source: (u32, u32)) -> Result<(), VisionError> {
        match &mut self.net {
            Net::Cpu(sam) => sam.encode(&mut Cpu, resized, source),
            Net::Gpu { gpu, sam } => {
                let mut b = Place::graph(gpu, Half::NONE);
                let done = sam.encode(&mut b, resized, source);
                b.flush();
                done
            }
        }
        .map_err(model_error)
    }

    fn frame_size(&self) -> Option<Fitted> {
        match &self.net {
            Net::Cpu(sam) => sam.frame.as_ref().map(|f| (f.source, f.resized, f.scale)),
            Net::Gpu { sam, .. } => sam.frame.as_ref().map(|f| (f.source, f.resized, f.scale)),
        }
    }

    /// The decoder's four scores and four masks of logits.
    fn low_res(&self, points: &[[f32; 3]]) -> Result<(Vec<f32>, Vec<f32>), VisionError> {
        match &self.net {
            Net::Cpu(sam) => sam.low_res(&mut Cpu, points),
            Net::Gpu { gpu, sam } => sam.low_res(&mut Place::graph(gpu, Half::NONE), points),
        }
        .map_err(model_error)
    }
}

impl Selector for MobileSam {
    fn encode(&mut self, image: &Image<'_>) -> Result<(), VisionError> {
        let resized = frame::resize(image)?;
        self.encode_resized(&resized, (image.width, image.height))
    }

    fn select(&self, clicks: &[Click]) -> Result<Mask, VisionError> {
        self.select_in(clicks, None)
    }
}

impl MobileSam {
    /// The mask for `clicks` and, when given, the box `area` (left, top,
    /// right, bottom in the frame's pixels) around the object, in the last
    /// encoded frame. A box alone is enough; with a box, SAM's single mask
    /// is taken, as with several clicks.
    ///
    /// # Errors
    ///
    /// [`VisionError::Clicks`] when there is neither a click nor a box, or
    /// a point is off the frame; [`VisionError::NoFrame`] before a frame.
    pub fn select_in(&self, clicks: &[Click], area: Option<[f32; 4]>) -> Result<Mask, VisionError> {
        let (source, resized, scale) = self.frame_size().ok_or(VisionError::NoFrame)?;
        if area.is_none() || !clicks.is_empty() {
            check_clicks(clicks, source.0, source.1)?;
        }
        let mut points: Vec<[f32; 3]> = clicks
            .iter()
            .map(|c| {
                let label = if c.keep { 1.0 } else { 0.0 };
                [c.x * scale, c.y * scale, label]
            })
            .collect();
        if let Some([left, top, right, bottom]) = area {
            #[allow(clippy::cast_precision_loss)]
            let (w, h) = (source.0 as f32, source.1 as f32);
            let corners = [
                left.min(right),
                top.min(bottom),
                left.max(right),
                top.max(bottom),
            ];
            if !corners.iter().all(|v| v.is_finite())
                || corners[2] - corners[0] < 1.0
                || corners[3] - corners[1] < 1.0
            {
                return Err(VisionError::Clicks {
                    reason: "a box needs two corners apart",
                });
            }
            let fit = |v: f32, side: f32| v.clamp(0.0, side) * scale;
            points.push([fit(corners[0], w), fit(corners[1], h), 2.0]);
            points.push([fit(corners[2], w), fit(corners[3], h), 3.0]);
        }
        let (scores, logits) = self.low_res(&points)?;
        let pick = pick(&scores, clicks.len() + if area.is_some() { 2 } else { 0 });
        let len = LOW_RES * LOW_RES;
        let (Some(score), Some(chosen)) =
            (scores.get(pick), logits.get(pick * len..(pick + 1) * len))
        else {
            return Err(VisionError::Model {
                message: "the chosen mask is missing".into(),
            });
        };
        mask::upscale(chosen, resized, source, *score)
    }
}

/// SAM's own rule: one click is ambiguous, so the best of the three
/// candidates wins; several clicks use the single mask made for them.
fn pick(scores: &[f32], clicks: usize) -> usize {
    if clicks > 1 {
        return 0;
    }
    let mut best = 1;
    for (index, score) in scores.iter().enumerate().skip(1) {
        if scores.get(best).is_some_and(|top| score > top) {
            best = index;
        }
    }
    best
}

#[cfg(test)]
mod tests;
