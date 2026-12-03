//! Portrait matting: MODNet on cutlass-ml, which takes the background off
//! a frame with people in it.
//!
//! A MobileNetV2 reads the frame. A low-resolution branch finds the people
//! from its deepest layer, a high-resolution branch finds their edges from
//! its first layers and the frame itself, and a fusion branch joins the two
//! into a soft matte at the size the frame was read. About 6.5 million
//! weights, Apache-2.0. It was trained on portraits: it is made for people,
//! and leaves most other subjects out.
//!
//! The weights are read straight from the ONNX file MODNet is published
//! as. Its backbone has every batch norm folded into the convolution
//! before it already; a branch layer's batch norm covers half its
//! channels (instance norm the other half), so it is folded into a
//! convolution of its own for those channels as the weights load.
//!
//! The frame is read with its short side [`PORTRAIT_SIDE`], each side a
//! whole number of 32 pixels, as the model was trained.

use std::collections::HashMap;
use std::path::Path;

use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Post, Shape};
use cutlass_ml::{MlError, Onnx};
use cutlass_ml_gpu::GpuGraph;

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};
use crate::matte_net::{self, resize};
use crate::{Image, Matte, Matter, VisionError, matte_frame};

/// The weights, in the folder passed to [`Portrait::load`]: the ONNX file
/// MODNet is published as, unchanged.
pub const PORTRAIT_WEIGHTS: &str = "modnet.onnx";

/// The short side the model reads a frame at, in pixels.
pub const PORTRAIT_SIDE: u32 = 512;

/// The model and the size it reads at, as [`Matter::id`] gives it.
pub const PORTRAIT_MODEL: &str = "modnet-512";

/// Each side of the frame as read is a whole number of these, the
/// backbone's deepest stride.
const MULTIPLE: u32 = 32;
/// The longest side a frame is read at, so a long thin frame stays cheap.
const LONGEST: u32 = 4 * PORTRAIT_SIDE;
/// The frame is scaled from 0..1 to -1..1.
const MEAN: [f32; 3] = [0.5; 3];
const SPREAD: [f32; 3] = [0.5; 3];
/// PyTorch's batch and instance norm epsilon.
const EPS: f32 = 1e-5;
/// MobileNetV2's blocks: expansion, channels, repeats, first stride.
const BLOCKS: [(usize, usize, usize, usize); 7] = [
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
];
/// The stem's channels.
const STEM: usize = 32;
/// The backbone's last layer, and the squeeze in front of it.
const DEEPEST: usize = 1280;
const SQUEEZE: usize = 4;
/// ReLU6, MobileNetV2's activation.
const RELU6: Act = Act::Clip(0.0, 6.0);
/// The names the ONNX file's branch weights start with.
const BRANCHES: [&str; 3] = ["lr_branch.", "hr_branch.", "f_branch."];

/// A square convolution with half its side as padding.
fn spec(inputs: usize, outputs: usize, side: usize, stride: usize) -> ConvSpec {
    ConvSpec::square(inputs, outputs, side, stride, side / 2)
}

/// The backbone's convolutions in the order the network runs them, each
/// with its name: the stem, each block's expansion (but the first's),
/// depthwise and projection, and the last 1x1.
fn backbone() -> Vec<(String, ConvSpec)> {
    let mut convs = vec![("backbone.stem".to_owned(), spec(3, STEM, 3, 2))];
    let mut channels = STEM;
    let mut block = 0;
    for (expansion, output, repeats, first) in BLOCKS {
        for repeat in 0..repeats {
            let hidden = channels * expansion;
            let stride = if repeat == 0 { first } else { 1 };
            let name = format!("backbone.blocks.{block}");
            if expansion != 1 {
                convs.push((format!("{name}.expand"), spec(channels, hidden, 1, 1)));
            }
            convs.push((
                format!("{name}.depthwise"),
                spec(hidden, hidden, 3, stride).grouped(hidden),
            ));
            convs.push((format!("{name}.project"), spec(hidden, output, 1, 1)));
            channels = output;
            block += 1;
        }
    }
    convs.push(("backbone.last".to_owned(), spec(channels, DEEPEST, 1, 1)));
    convs
}

/// MODNet's ONNX file as weights by name. The branches keep the names
/// PyTorch gave them; the backbone's lost theirs when its batch norms
/// were folded, so each convolution is named by its place in the graph,
/// and its window, stride and groups are checked there. The excitation's
/// two linears are stored for `x · W` and turned to PyTorch's `W`.
struct Published {
    onnx: Onnx,
    /// A backbone weight's name to the file's.
    renamed: HashMap<String, String>,
    turned: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Published {
    fn read(bytes: &[u8]) -> Result<Self, MlError> {
        let onnx = Onnx::parse(bytes)?;
        let convs: Vec<_> = onnx
            .ops("Conv")
            .filter(|node| {
                node.inputs
                    .get(1)
                    .is_some_and(|weight| !BRANCHES.iter().any(|b| weight.starts_with(b)))
            })
            .collect();
        let expected = backbone();
        if convs.len() != expected.len() {
            return Err(MlError::File);
        }
        let mut renamed = HashMap::new();
        for (node, (name, spec)) in convs.iter().zip(&expected) {
            let (kh, kw) = spec.kernel;
            let (sh, sw) = spec.stride;
            let pads = spec.pads.map(|p| p as i64);
            let fits = node.ints_or("kernel_shape", &[]) == [kh as i64, kw as i64]
                && node.ints_or("strides", &[1, 1]) == [sh as i64, sw as i64]
                && node.ints_or("pads", &[0; 4]) == pads
                && node.ints_or("dilations", &[1, 1]) == [1, 1]
                && node.ints_or("group", &[1]) == [spec.groups as i64];
            let (Some(weight), Some(bias), true) = (node.inputs.get(1), node.inputs.get(2), fits)
            else {
                return Err(MlError::File);
            };
            renamed.insert(format!("{name}.weight"), weight.clone());
            renamed.insert(format!("{name}.bias"), bias.clone());
        }
        let matmuls: Vec<_> = onnx.ops("MatMul").collect();
        let [fc1, fc2] = matmuls.as_slice() else {
            return Err(MlError::File);
        };
        let squeezed = DEEPEST / SQUEEZE;
        let mut turned = HashMap::new();
        for (name, node, inputs, outputs) in [
            ("se.fc1.weight", fc1, DEEPEST, squeezed),
            ("se.fc2.weight", fc2, squeezed, DEEPEST),
        ] {
            let stored = node.inputs.get(1).ok_or(MlError::File)?;
            let w = onnx.weight(stored, &[inputs, outputs])?;
            let t = (0..outputs * inputs)
                .map(|at| w[(at % inputs) * outputs + at / inputs])
                .collect();
            turned.insert(name.to_owned(), (vec![outputs, inputs], t));
        }
        Ok(Self {
            onnx,
            renamed,
            turned,
        })
    }
}

impl Source for Published {
    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError> {
        if let Some((have, values)) = self.turned.get(name) {
            return if have == shape {
                Ok(values)
            } else {
                Err(MlError::Shape)
            };
        }
        let stored = self.renamed.get(name).map_or(name, String::as_str);
        self.onnx.weight(stored, shape)
    }
}

/// A branch layer: a convolution, then half its channels batch-normed and
/// half instance-normed, then ReLU. The batch norm is folded into a
/// convolution making the first half; the second half is its own. Where
/// PyTorch joins maps along their channels to feed a layer, the layer
/// reads each map apart instead, with the part of the weights for its
/// channels, adding the sums as each is stored: the frame's three
/// channels joined to a map would leave its pixels' channels a count not
/// read four at a time.
struct ConvNorm<B: Backend> {
    /// For each map read, the convolutions making the batch-normed half
    /// and the instance-normed half; the first map's add the bias.
    parts: Vec<(B::Conv, B::Conv)>,
    /// The instance-normed channels.
    instanced: usize,
}

impl<B: Backend> ConvNorm<B> {
    /// The layer the file names `name` (`name.layers.0` the convolution,
    /// `name.layers.1.bnorm` the batch norm), reading maps of `maps`
    /// channels.
    fn new(
        b: &mut B,
        weights: &dyn Source,
        name: &str,
        maps: &[usize],
        spec: ConvSpec,
    ) -> Result<Self, MlError> {
        let (inputs, outputs) = (spec.inputs, spec.outputs);
        if maps.iter().sum::<usize>() != inputs {
            return Err(MlError::Shape);
        }
        let (kh, kw) = spec.kernel;
        let weight = weights.get(
            &format!("{name}.layers.0.weight"),
            &[outputs, inputs, kh, kw],
        )?;
        let bias = weights.get(&format!("{name}.layers.0.bias"), &[outputs])?;
        let half = outputs / 2;
        let instanced = outputs - half;
        let norm = |part: &str| weights.get(&format!("{name}.layers.1.bnorm.{part}"), &[half]);
        let (gamma, beta) = (norm("weight")?, norm("bias")?);
        let (mean, var) = (norm("running_mean")?, norm("running_var")?);
        // The batch-normed outputs scaled, the instance-normed kept.
        let scale: Vec<f32> = (0..outputs)
            .map(|o| {
                gamma
                    .get(o)
                    .zip(var.get(o))
                    .map_or(1.0, |(g, v)| g / (v + EPS).sqrt())
            })
            .collect();
        let shift: Vec<f32> = (0..half)
            .map(|o| (bias[o] - mean[o]).mul_add(scale[o], beta[o]))
            .collect();
        let taps = kh * kw;
        let mut parts = Vec::with_capacity(maps.len());
        let mut from = 0;
        for (index, &channels) in maps.iter().enumerate() {
            // Outputs `range`, this map's channels, every tap.
            let scale = &scale;
            let cut = |range: std::ops::Range<usize>| -> Vec<f32> {
                range
                    .flat_map(|o| {
                        let at = (o * inputs + from) * taps;
                        weight[at..at + channels * taps]
                            .iter()
                            .map(move |w| w * scale[o])
                    })
                    .collect()
            };
            let first = index == 0;
            let part = ConvSpec {
                inputs: channels,
                ..spec
            };
            let batch = b.conv_weights(
                ConvSpec {
                    outputs: half,
                    ..part
                },
                &cut(0..half),
                first.then_some(shift.as_slice()),
                Post::act(if first { Act::Relu } else { Act::None }),
            )?;
            let instance = b.conv_weights(
                ConvSpec {
                    outputs: instanced,
                    ..part
                },
                &cut(half..outputs),
                if first { bias.get(half..) } else { None },
                Post::default(),
            )?;
            parts.push((batch, instance));
            from += channels;
        }
        Ok(Self { parts, instanced })
    }

    /// The layer over `maps`, of the channels it was made for.
    fn forward(&self, b: &mut B, maps: &[&B::Tensor]) -> Result<B::Tensor, MlError> {
        if maps.len() != self.parts.len() {
            return Err(MlError::Shape);
        }
        // The first map's sums last, so its bias and ReLU end the sum.
        let (mut batched, mut instanced) = (None, None);
        for ((batch, instance), x) in self.parts.iter().zip(maps).rev() {
            batched = Some(b.conv(batch, x, batched.as_ref())?);
            instanced = Some(b.conv(instance, x, instanced.as_ref())?);
        }
        let (Some(batched), Some(instanced)) = (batched, instanced) else {
            return Err(MlError::Shape);
        };
        let instanced = b.group_norm(&instanced, self.instanced, EPS)?;
        let instanced = b.unary(Act::Relu, &instanced)?;
        b.concat(&[&batched, &instanced])
    }
}

/// An inverted residual block, the input added back when the shape is
/// kept.
struct Block<B: Backend> {
    expand: Option<B::Conv>,
    depthwise: B::Conv,
    project: B::Conv,
    residual: bool,
}

/// MODNet, the branches named as the ONNX file names them.
struct Net<B: Backend> {
    stem: B::Conv,
    blocks: Vec<Block<B>>,
    last: B::Conv,
    /// Squeeze and excitation over the deepest layer: two bias-free
    /// linears, as 1x1 convolutions.
    squeeze: B::Conv,
    excite: B::Conv,
    lr16x: ConvNorm<B>,
    lr8x: ConvNorm<B>,
    tohr_enc2x: ConvNorm<B>,
    conv_enc2x: ConvNorm<B>,
    tohr_enc4x: ConvNorm<B>,
    conv_enc4x: ConvNorm<B>,
    hr4x: Vec<ConvNorm<B>>,
    hr2x: Vec<ConvNorm<B>>,
    lr4x: ConvNorm<B>,
    f2x: ConvNorm<B>,
    f: ConvNorm<B>,
    out: B::Conv,
}

impl<B: Backend> Net<B> {
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        let mut convs = backbone().into_iter();
        let mut next = |b: &mut B, act: Act| -> Result<B::Conv, MlError> {
            let (name, spec) = convs.next().ok_or(MlError::Shape)?;
            let (kh, kw) = spec.kernel;
            let weight = weights.get(
                &format!("{name}.weight"),
                &[spec.outputs, spec.inputs / spec.groups, kh, kw],
            )?;
            let bias = weights.get(&format!("{name}.bias"), &[spec.outputs])?;
            b.conv_weights(spec, weight, Some(bias), Post::act(act))
        };
        let stem = next(b, RELU6)?;
        let mut blocks = Vec::new();
        let mut channels = STEM;
        for (expansion, output, repeats, first) in BLOCKS {
            for repeat in 0..repeats {
                let expand = if expansion == 1 {
                    None
                } else {
                    Some(next(b, RELU6)?)
                };
                let depthwise = next(b, RELU6)?;
                let project = next(b, Act::None)?;
                blocks.push(Block {
                    expand,
                    depthwise,
                    project,
                    residual: repeat > 0 || (first == 1 && channels == output),
                });
                channels = output;
            }
        }
        let last = next(b, RELU6)?;
        let squeezed = DEEPEST / SQUEEZE;
        let linear = |b: &mut B, name: &str, inputs, outputs, act| {
            let weight = weights.get(name, &[outputs, inputs])?;
            b.conv_weights(spec(inputs, outputs, 1, 1), weight, None, Post::act(act))
        };
        let squeeze = linear(b, "se.fc1.weight", DEEPEST, squeezed, Act::Relu)?;
        let excite = linear(b, "se.fc2.weight", squeezed, DEEPEST, Act::Sigmoid)?;
        let layer = |b: &mut B, name: &str, maps: &[usize], outputs, side| {
            let inputs = maps.iter().sum();
            ConvNorm::new(b, weights, name, maps, spec(inputs, outputs, side, 1))
        };
        let lr16x = layer(b, "lr_branch.conv_lr16x", &[DEEPEST], 96, 5)?;
        let lr8x = layer(b, "lr_branch.conv_lr8x", &[96], 32, 5)?;
        let tohr_enc2x = layer(b, "hr_branch.tohr_enc2x", &[16], 32, 1)?;
        let conv_enc2x = ConvNorm::new(
            b,
            weights,
            "hr_branch.conv_enc2x",
            &[3, 32],
            spec(3 + 32, 32, 3, 2),
        )?;
        let tohr_enc4x = layer(b, "hr_branch.tohr_enc4x", &[24], 32, 1)?;
        let conv_enc4x = layer(b, "hr_branch.conv_enc4x", &[32, 32], 64, 3)?;
        let hr4x = [(&[64, 32, 3][..], 64), (&[64], 64), (&[64], 32)]
            .into_iter()
            .enumerate()
            .map(|(i, (maps, outputs))| {
                layer(b, &format!("hr_branch.conv_hr4x.{i}"), maps, outputs, 3)
            })
            .collect::<Result<_, _>>()?;
        let hr2x = [(&[32, 32][..], 64), (&[64], 32), (&[32], 32), (&[32], 32)]
            .into_iter()
            .enumerate()
            .map(|(i, (maps, outputs))| {
                layer(b, &format!("hr_branch.conv_hr2x.{i}"), maps, outputs, 3)
            })
            .collect::<Result<_, _>>()?;
        let lr4x = layer(b, "f_branch.conv_lr4x", &[32], 32, 5)?;
        let f2x = layer(b, "f_branch.conv_f2x", &[32, 32], 32, 3)?;
        let f = layer(b, "f_branch.conv_f.0", &[32, 3], 16, 3)?;
        let out = b.conv_weights(
            spec(16, 1, 1, 1),
            weights.get("f_branch.conv_f.1.layers.0.weight", &[1, 16, 1, 1])?,
            Some(weights.get("f_branch.conv_f.1.layers.0.bias", &[1])?),
            Post::act(Act::Sigmoid),
        )?;
        Ok(Self {
            stem,
            blocks,
            last,
            squeeze,
            excite,
            lr16x,
            lr8x,
            tohr_enc2x,
            conv_enc2x,
            tohr_enc4x,
            conv_enc4x,
            hr4x,
            hr2x,
            lr4x,
            f2x,
            f,
            out,
        })
    }

    /// `x` through blocks `skip` to `skip + take`.
    fn blocks(
        &self,
        b: &mut B,
        mut x: B::Tensor,
        skip: usize,
        take: usize,
    ) -> Result<B::Tensor, MlError> {
        for block in self.blocks.iter().skip(skip).take(take) {
            let hidden = match &block.expand {
                Some(expand) => b.conv(expand, &x, None)?,
                None => x.clone(),
            };
            let hidden = b.conv(&block.depthwise, &hidden, None)?;
            x = b.conv(&block.project, &hidden, block.residual.then_some(&x))?;
        }
        Ok(x)
    }

    /// The share of each pixel kept, one channel at the frame's size, for
    /// a normalized frame whose sides are whole multiples of 32.
    fn forward(&self, b: &mut B, img: &B::Tensor) -> Result<B::Tensor, MlError> {
        let size = b.shape(img);
        let (h, w) = (size.h, size.w);
        let up = |b: &mut B, x: &B::Tensor| {
            let s = b.shape(x);
            resize(b, x, 2 * s.h, 2 * s.w)
        };
        // The first block's answer is at half the frame's size, the third's
        // at a quarter; both feed the high-resolution branch.
        let stem = b.conv(&self.stem, img, None)?;
        let enc2x = self.blocks(b, stem, 0, 1)?;
        let enc4x = self.blocks(b, enc2x.clone(), 1, 2)?;
        let x = self.blocks(b, enc4x.clone(), 3, usize::MAX)?;
        let enc32x = b.conv(&self.last, &x, None)?;
        let pooled = b.mean_pool(&enc32x, 1, 1)?;
        let squeezed = b.conv(&self.squeeze, &pooled, None)?;
        let gate = b.conv(&self.excite, &squeezed, None)?;
        let enc32x = b.binary(Binary::Mul, &enc32x, &gate)?;

        let x = up(b, &enc32x)?;
        let lr16x = self.lr16x.forward(b, &[&x])?;
        let x = up(b, &lr16x)?;
        let lr8x = self.lr8x.forward(b, &[&x])?;

        // Maps PyTorch joins along their channels are read apart.
        let img2x = resize(b, img, h / 2, w / 2)?;
        let img4x = resize(b, img, h / 4, w / 4)?;
        let enc2x = self.tohr_enc2x.forward(b, &[&enc2x])?;
        let hr4x = self.conv_enc2x.forward(b, &[&img2x, &enc2x])?;
        let enc4x = self.tohr_enc4x.forward(b, &[&enc4x])?;
        let hr4x = self.conv_enc4x.forward(b, &[&hr4x, &enc4x])?;
        let lr4x = up(b, &lr8x)?;
        let mut hr4x = hr4x;
        for (i, layer) in self.hr4x.iter().enumerate() {
            hr4x = if i == 0 {
                layer.forward(b, &[&hr4x, &lr4x, &img4x])?
            } else {
                layer.forward(b, &[&hr4x])?
            };
        }
        let mut hr2x = up(b, &hr4x)?;
        for (i, layer) in self.hr2x.iter().enumerate() {
            hr2x = if i == 0 {
                layer.forward(b, &[&hr2x, &enc2x])?
            } else {
                layer.forward(b, &[&hr2x])?
            };
        }

        let x = self.lr4x.forward(b, &[&lr4x])?;
        let lr2x = up(b, &x)?;
        let f2x = self.f2x.forward(b, &[&lr2x, &hr2x])?;
        let x = up(b, &f2x)?;
        let f = self.f.forward(b, &[&x, img])?;
        b.conv(&self.out, &f, None)
    }
}

/// The model built for one processor.
enum Built {
    Cpu(Box<Net<Cpu>>),
    Gpu {
        place: Place,
        net: Box<Net<GpuGraph>>,
    },
}

/// MODNet, loaded on one processor.
pub struct Portrait {
    net: Built,
}

impl Portrait {
    /// Loads [`PORTRAIT_WEIGHTS`] from the folder `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(PORTRAIT_WEIGHTS);
        let refused = |message: String| VisionError::Weights {
            path: path.clone(),
            message,
        };
        if !path.is_file() {
            return Err(refused("missing".into()));
        }
        let bytes = std::fs::read(&path).map_err(|error| refused(error.to_string()))?;
        let file = Published::read(&bytes).map_err(|error| refused(error.to_string()))?;
        Self::from(&file, compute).map_err(|error| match error {
            VisionError::Model { message } => refused(message),
            other => other,
        })
    }

    /// The model from weights by name, built for `compute`, in full
    /// precision.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        let net = match Place::of(compute, Half::NONE)? {
            Place::Cpu => Built::Cpu(Box::new(Net::new(&mut Cpu, weights).map_err(model_error)?)),
            Place::Gpu { gpu, half } => {
                let mut b = Place::graph(&gpu, half);
                let net = Box::new(Net::new(&mut b, weights).map_err(model_error)?);
                Built::Gpu {
                    place: Place::Gpu { gpu, half },
                    net,
                }
            }
        };
        Ok(Self { net })
    }

    /// The size a `width` by `height` frame is read at.
    #[must_use]
    pub fn read_size(width: u32, height: u32) -> (u32, u32) {
        matte_frame::read_size(width, height, PORTRAIT_SIDE, MULTIPLE, LONGEST)
    }

    /// The share of each pixel of `image` kept, scaled from the size read
    /// to `out` (width, height).
    fn kept(&self, image: &Image<'_>, out: Option<(u32, u32)>) -> Result<Vec<f32>, VisionError> {
        let (width, height) = matte_frame::check(image)?;
        let size = Self::read_size(width, height);
        let values = matte_net::input(image, size, MEAN, SPREAD)?;
        let shape = matte_net::frame_shape(size.0, size.1);
        let out = out.unwrap_or(size);
        match &self.net {
            Built::Cpu(net) => run_on(&mut Cpu, net, &values, shape, out),
            Built::Gpu {
                place: Place::Gpu { gpu, half },
                net,
            } => run_on(&mut Place::graph(gpu, *half), net, &values, shape, out),
            Built::Gpu { .. } => Err(MlError::Device),
        }
        .map_err(model_error)
    }
}

fn run_on<B: Backend>(
    b: &mut B,
    net: &Net<B>,
    values: &[f32],
    shape: Shape,
    out: (u32, u32),
) -> Result<Vec<f32>, MlError> {
    let x = b.tensor(values, shape)?;
    let kept = net.forward(b, &x)?;
    let kept = resize(b, &kept, out.1 as usize, out.0 as usize)?;
    b.read(&kept)
}

impl Matter for Portrait {
    fn id(&self) -> &str {
        PORTRAIT_MODEL
    }

    fn matte(&mut self, image: &Image<'_>) -> Result<Matte, VisionError> {
        let kept = self.kept(image, Some((image.width, image.height)))?;
        matte_net::matte(&kept, image.width, image.height)
    }
}

#[cfg(test)]
mod tests;
