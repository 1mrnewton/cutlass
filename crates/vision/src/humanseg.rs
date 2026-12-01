//! Person segmentation fast enough to run on every frame: PaddleSeg's
//! PP-HumanSeg v2 Lite on cutlass-ml.
//!
//! A MobileNetV3 reads the frame. A context module pools its deepest layer
//! at three grid sizes; four fusion steps carry that back up through the
//! shallower layers, each added to the one below it; the last step joins
//! all four at a quarter of the frame's size, and a small head says, for
//! each pixel, how likely it is to be a person. About three million
//! weights, Apache-2.0. It finds whole people, near or far, and gives a
//! soft edge rather than hair-fine matting: it is for effects that follow
//! a person as a clip plays, not for taking a background off.
//!
//! Every batch norm is folded into the convolution before it as the
//! weights load, and the head's two classes into one margin, so each
//! layer is one convolution with its activation, residual or gate.
//!
//! The frame is read with its short side [`HUMANSEG_SIDE`], each side a
//! whole number of 32 pixels.

use std::path::Path;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Post, Shape};
use cutlass_ml_gpu::GpuGraph;

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};
use crate::matte_net::{self, resize};
use crate::{Image, Matte, Matter, VisionError, matte_frame};

/// The weights, in the folder passed to [`HumanSeg::load`]: PaddleSeg's
/// training checkpoint as `tools/vision-models/scripts/humanseg_weights.py`
/// lays it out, each array as Paddle saved it under PyTorch's names.
pub const HUMANSEG_WEIGHTS: &str = "pphumanseg-lite.safetensors";

/// Who made a model the app ships, for the licenses screen.
#[derive(Clone, Copy, Debug)]
pub struct ModelCredit {
    pub name: &'static str,
    pub author: &'static str,
    /// The license's name.
    pub license: &'static str,
    /// Where the model is from.
    pub link: &'static str,
    /// The notice and the license, word for word, as the packages put it
    /// beside the weights.
    pub text: &'static str,
}

/// PP-HumanSeg v2 Lite, which the packages carry for the body effects.
pub const HUMANSEG_CREDIT: ModelCredit = ModelCredit {
    name: "PP-HumanSeg v2 Lite",
    author: "the PaddlePaddle Authors",
    license: "Apache License 2.0",
    link: "https://github.com/PaddlePaddle/PaddleSeg",
    text: include_str!("humanseg/LICENSE.txt"),
};

/// The short side the model reads a frame at, in pixels.
pub const HUMANSEG_SIDE: u32 = 256;

/// The model and the size it reads at, as [`Matter::id`] gives it.
pub const HUMANSEG_MODEL: &str = "pphumanseg-lite-256";

/// Each side of the frame as read is a whole number of these, the
/// backbone's deepest stride.
const MULTIPLE: u32 = 32;
/// The longest side a frame is read at, so a long thin frame stays cheap.
const LONGEST: u32 = 4 * HUMANSEG_SIDE;
/// The frame is scaled from 0..1 to -1..1.
const MEAN: [f32; 3] = [0.5; 3];
const SPREAD: [f32; 3] = [0.5; 3];
/// Paddle's batch norm epsilon.
const EPS: f32 = 1e-5;

/// MobileNetV3 large's blocks: kernel, expanded channels, channels out,
/// squeeze and excitation, activation, stride.
const BLOCKS: [(usize, usize, usize, bool, Act, usize); 15] = [
    (3, 16, 16, false, Act::Relu, 1),
    (3, 64, 24, false, Act::Relu, 2),
    (3, 72, 24, false, Act::Relu, 1),
    (5, 72, 40, true, Act::Relu, 2),
    (5, 120, 40, true, Act::Relu, 1),
    (5, 120, 40, true, Act::Relu, 1),
    (3, 240, 80, false, Act::HardSwish, 2),
    (3, 200, 80, false, Act::HardSwish, 1),
    (3, 184, 80, false, Act::HardSwish, 1),
    (3, 184, 80, false, Act::HardSwish, 1),
    (3, 480, 112, true, Act::HardSwish, 1),
    (3, 672, 112, true, Act::HardSwish, 1),
    (5, 672, 160, true, Act::HardSwish, 2),
    (5, 960, 160, true, Act::HardSwish, 1),
    (5, 960, 160, true, Act::HardSwish, 1),
];
/// The blocks whose answers the head reads: strides 4, 8, 16 and 32.
const TAPS: [usize; 4] = [2, 5, 11, 14];
/// What each fusion step makes, shallowest first.
const FUSED: [usize; 4] = [32, 64, 96, 128];
/// The grid sizes the context module pools the deepest layer to.
const BINS: [usize; 3] = [1, 2, 4];
/// The context module's channels.
const CONTEXT: usize = 128;
/// The segmentation head's middle channels.
const HEAD: usize = 16;
/// The stem's channels.
const STEM: usize = 16;

/// A convolution named `name` (`name.conv` with an optional bias, then
/// the batch norm `name.bn`), the norm folded into its weights.
fn conv_bn<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    name: &str,
    spec: ConvSpec,
    bias: bool,
    act: Act,
) -> Result<B::Conv, MlError> {
    let per_group = spec.inputs / spec.groups;
    let (kh, kw) = spec.kernel;
    let out = spec.outputs;
    let weight = weights.get(&format!("{name}.conv.weight"), &[out, per_group, kh, kw])?;
    let own_bias = if bias {
        Some(weights.get(&format!("{name}.conv.bias"), &[out])?)
    } else {
        None
    };
    let norm = |part: &str| weights.get(&format!("{name}.bn.{part}"), &[out]);
    let (gamma, beta) = (norm("weight")?, norm("bias")?);
    let (mean, var) = (norm("running_mean")?, norm("running_var")?);
    let scale: Vec<f32> = gamma
        .iter()
        .zip(var)
        .map(|(g, v)| g / (v + EPS).sqrt())
        .collect();
    let taps = weight.len() / out;
    let folded: Vec<f32> = weight
        .iter()
        .enumerate()
        .map(|(at, w)| w * scale[at / taps])
        .collect();
    let shift: Vec<f32> = (0..out)
        .map(|o| {
            let before = own_bias.map_or(0.0, |bias| bias[o]);
            (before - mean[o]).mul_add(scale[o], beta[o])
        })
        .collect();
    b.conv_weights(spec, &folded, Some(&shift), Post::act(act))
}

/// A square convolution with half its side as padding.
fn spec(inputs: usize, outputs: usize, side: usize, stride: usize) -> ConvSpec {
    ConvSpec::square(inputs, outputs, side, stride, side / 2)
}

/// One MobileNetV3 block: expand, depthwise, excite, project, and the
/// input added back when the shape is kept.
struct Unit<B: Backend> {
    expand: B::Conv,
    depthwise: B::Conv,
    /// Squeeze and excitation: a 1x1 with ReLU, then one gated by Paddle's
    /// hard sigmoid (slope 0.2, not PyTorch's 1/6).
    excite: Option<(B::Conv, B::Conv)>,
    project: B::Conv,
    residual: bool,
}

/// A depthwise 3x3 with its batch norm, then a 1x1 with its batch norm and
/// ReLU.
struct Separable<B: Backend> {
    depthwise: B::Conv,
    pointwise: B::Conv,
}

impl<B: Backend> Separable<B> {
    fn new(
        b: &mut B,
        weights: &dyn Source,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            depthwise: conv_bn(
                b,
                weights,
                &format!("{name}.depthwise"),
                spec(inputs, inputs, 3, 1).grouped(inputs),
                false,
                Act::None,
            )?,
            pointwise: conv_bn(
                b,
                weights,
                &format!("{name}.pointwise"),
                spec(inputs, outputs, 1, 1),
                true,
                Act::Relu,
            )?,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let y = b.conv(&self.depthwise, x, None)?;
        b.conv(&self.pointwise, &y, None)
    }
}

/// One fusion step: the shallower layer, convolved to the deeper step's
/// channels, plus the deeper step scaled up to its size.
struct Fuse<B: Backend> {
    low: Separable<B>,
    out: Separable<B>,
}

/// PP-HumanSeg v2 Lite, named as
/// `tools/vision-models/scripts/humanseg_weights.py` names its weights.
struct Net<B: Backend> {
    stem: B::Conv,
    units: Vec<Unit<B>>,
    /// The context module: a 1x1 with ReLU for each of [`BINS`].
    stages: Vec<B::Conv>,
    context: Separable<B>,
    arms: Vec<Fuse<B>>,
    fuse: Vec<Separable<B>>,
    last: Separable<B>,
    out: Separable<B>,
    /// The person class's logit less the background's, which is all a
    /// two-way softmax's second share needs.
    margin: B::Conv,
}

impl<B: Backend> Net<B> {
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        let stem = conv_bn(
            b,
            weights,
            "backbone.conv",
            spec(3, STEM, 3, 2),
            false,
            Act::HardSwish,
        )?;
        let mut channels = STEM;
        let mut units = Vec::with_capacity(BLOCKS.len());
        for (i, &(kernel, expanded, output, excite, act, stride)) in BLOCKS.iter().enumerate() {
            let name = format!("backbone.blocks.{i}");
            let excite = if excite {
                let squeezed = expanded / 4;
                let gate = |b: &mut B, at: &str, inputs, outputs, act| {
                    let weight = weights.get(
                        &format!("{name}.mid_se.{at}.weight"),
                        &[outputs, inputs, 1, 1],
                    )?;
                    let bias = weights.get(&format!("{name}.mid_se.{at}.bias"), &[outputs])?;
                    b.conv_weights(
                        spec(inputs, outputs, 1, 1),
                        weight,
                        Some(bias),
                        Post::act(act),
                    )
                };
                Some((
                    gate(b, "conv1", expanded, squeezed, Act::Relu)?,
                    gate(b, "conv2", squeezed, expanded, Act::HardSigmoid(0.2, 0.5))?,
                ))
            } else {
                None
            };
            units.push(Unit {
                expand: conv_bn(
                    b,
                    weights,
                    &format!("{name}.expand_conv"),
                    spec(channels, expanded, 1, 1),
                    false,
                    act,
                )?,
                depthwise: conv_bn(
                    b,
                    weights,
                    &format!("{name}.bottleneck_conv"),
                    spec(expanded, expanded, kernel, stride).grouped(expanded),
                    false,
                    act,
                )?,
                excite,
                project: conv_bn(
                    b,
                    weights,
                    &format!("{name}.linear_conv"),
                    spec(expanded, output, 1, 1),
                    false,
                    Act::None,
                )?,
                residual: stride == 1 && channels == output,
            });
            channels = output;
        }
        let tapped = TAPS.map(|tap| BLOCKS[tap].2);
        let stages = (0..BINS.len())
            .map(|i| {
                conv_bn(
                    b,
                    weights,
                    &format!("head.cm.stages.{i}"),
                    spec(tapped[3], CONTEXT, 1, 1),
                    true,
                    Act::Relu,
                )
            })
            .collect::<Result<_, _>>()?;
        let context = Separable::new(b, weights, "head.cm.conv_out", CONTEXT, CONTEXT)?;
        let mut arms = Vec::with_capacity(TAPS.len());
        for (i, (low, fused)) in tapped.iter().zip(FUSED).enumerate() {
            let deeper = FUSED.get(i + 1).copied().unwrap_or(CONTEXT);
            let name = format!("head.arm_list.{i}");
            arms.push(Fuse {
                low: Separable::new(b, weights, &format!("{name}.conv_x"), *low, deeper)?,
                out: Separable::new(b, weights, &format!("{name}.conv_out"), deeper, fused)?,
            });
        }
        let fuse = FUSED[1..]
            .iter()
            .enumerate()
            .map(|(i, from)| {
                Separable::new(b, weights, &format!("head.fuse_convs.{i}"), *from, FUSED[0])
            })
            .collect::<Result<_, _>>()?;
        let last = Separable::new(
            b,
            weights,
            "head.last_conv",
            FUSED.len() * FUSED[0],
            FUSED[0],
        )?;
        let out = Separable::new(b, weights, "out.conv", FUSED[0], HEAD)?;
        let classes = weights.get("out.conv_out.weight", &[2, HEAD, 1, 1])?;
        let difference: Vec<f32> = (0..HEAD).map(|i| classes[HEAD + i] - classes[i]).collect();
        let margin = b.conv_weights(spec(HEAD, 1, 1, 1), &difference, None, Post::default())?;
        Ok(Self {
            stem,
            units,
            stages,
            context,
            arms,
            fuse,
            last,
            out,
            margin,
        })
    }

    /// The share of each pixel that is a person, one channel at the frame's
    /// size, for a normalized frame whose sides are whole multiples of 32.
    fn forward(&self, b: &mut B, img: &B::Tensor) -> Result<B::Tensor, MlError> {
        let size = b.shape(img);
        let mut x = b.conv(&self.stem, img, None)?;
        let mut taps = Vec::with_capacity(TAPS.len());
        for (index, unit) in self.units.iter().enumerate() {
            let mut y = b.conv(&unit.expand, &x, None)?;
            y = b.conv(&unit.depthwise, &y, None)?;
            if let Some((squeeze, gate)) = &unit.excite {
                let pooled = b.mean_pool(&y, 1, 1)?;
                let squeezed = b.conv(squeeze, &pooled, None)?;
                let gated = b.conv(gate, &squeezed, None)?;
                y = b.binary(Binary::Mul, &y, &gated)?;
            }
            x = b.conv(&unit.project, &y, unit.residual.then_some(&x))?;
            if TAPS.contains(&index) {
                taps.push(x.clone());
            }
        }

        let deepest = taps.last().ok_or(MlError::Shape)?;
        let d = b.shape(deepest);
        // Each pooled grid back at the deepest layer's size, summed; the
        // 1x1 grid is one value a channel, spread over the map as it adds.
        let mut sum: Option<B::Tensor> = None;
        let mut whole = None;
        for (stage, bin) in self.stages.iter().zip(BINS) {
            let pooled = b.mean_pool(deepest, bin, bin)?;
            let pooled = b.conv(stage, &pooled, None)?;
            if bin == 1 {
                whole = Some(pooled);
                continue;
            }
            let up = resize(b, &pooled, d.h, d.w)?;
            sum = Some(match sum {
                Some(sum) => b.binary(Binary::Add, &sum, &up)?,
                None => up,
            });
        }
        let pooled = match (sum, whole) {
            (Some(sum), Some(whole)) => b.binary(Binary::Add, &sum, &whole)?,
            (Some(only), None) => only,
            _ => return Err(MlError::Shape),
        };
        let mut high = self.context.forward(b, &pooled)?;
        let mut fused = Vec::with_capacity(TAPS.len());
        for (fuse, low) in self.arms.iter().zip(&taps).rev() {
            let low = fuse.low.forward(b, low)?;
            let l = b.shape(&low);
            let up = resize(b, &high, l.h, l.w)?;
            let joined = b.binary(Binary::Add, &up, &low)?;
            high = fuse.out.forward(b, &joined)?;
            fused.push(high.clone());
        }
        fused.reverse();
        let finest = fused.first().ok_or(MlError::Shape)?;
        let f = b.shape(finest);
        let mut joined = vec![finest.clone()];
        for (conv, deeper) in self.fuse.iter().zip(&fused[1..]) {
            let made = conv.forward(b, deeper)?;
            joined.push(resize(b, &made, f.h, f.w)?);
        }
        let parts: Vec<&B::Tensor> = joined.iter().collect();
        let features = b.concat(&parts)?;
        let features = self.last.forward(b, &features)?;
        let features = self.out.forward(b, &features)?;
        let margin = b.conv(&self.margin, &features, None)?;
        // Scaling is linear, so the margin is scaled up alone.
        let margin = resize(b, &margin, size.h, size.w)?;
        b.unary(Act::Sigmoid, &margin)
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

/// PP-HumanSeg v2 Lite, loaded on one processor.
pub struct HumanSeg {
    net: Built,
}

impl HumanSeg {
    /// Loads [`HUMANSEG_WEIGHTS`] from the folder `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(HUMANSEG_WEIGHTS);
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

    /// Whether the folder `weights` holds the model.
    #[must_use]
    pub fn present(weights: &Path) -> bool {
        weights.join(HUMANSEG_WEIGHTS).is_file()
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
        matte_frame::read_size(width, height, HUMANSEG_SIDE, MULTIPLE, LONGEST)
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

impl Matter for HumanSeg {
    fn id(&self) -> &str {
        HUMANSEG_MODEL
    }

    fn matte(&mut self, image: &Image<'_>) -> Result<Matte, VisionError> {
        let kept = self.kept(image, Some((image.width, image.height)))?;
        matte_net::matte(&kept, image.width, image.height)
    }
}

#[cfg(test)]
mod tests;
