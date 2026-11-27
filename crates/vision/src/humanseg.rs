//! Person segmentation fast enough to run on every frame: PaddleSeg's
//! PP-HumanSeg v2 Lite on burn.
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
//! The frame is read with its short side [`HUMANSEG_SIDE`], each side a
//! whole number of 32 pixels.

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, PaddingConfig2d};
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::module::adaptive_avg_pool2d;
use burn::tensor::{Device, Tensor};
use burn_store::{BurnpackStore, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore};

use crate::device::{self, Compute};
use crate::matte_frame::{self, resize};
use crate::mobile_sam::load_weights;
use crate::{Image, Matte, Matter, VisionError};

/// The weights, in the folder passed to [`HumanSeg::load`].
pub const HUMANSEG_WEIGHTS: &str = "pphumanseg-lite.bpk";

/// The same weights as `tools/vision-models/scripts/humanseg_weights.py`
/// writes them, which [`HumanSeg::load`] reads when the folder has no
/// [`HUMANSEG_WEIGHTS`]: the app's packages carry this, made with nothing
/// but Python as they are packaged.
pub const HUMANSEG_PUBLISHED: &str = "pphumanseg-lite.safetensors";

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

/// How a backbone block's convolutions are followed.
#[derive(Clone, Copy)]
enum Act {
    Relu,
    Hardswish,
}

/// MobileNetV3 large's blocks: kernel, expanded channels, channels out,
/// squeeze and excitation, activation, stride.
const BLOCKS: [(usize, usize, usize, bool, Act, usize); 15] = [
    (3, 16, 16, false, Act::Relu, 1),
    (3, 64, 24, false, Act::Relu, 2),
    (3, 72, 24, false, Act::Relu, 1),
    (5, 72, 40, true, Act::Relu, 2),
    (5, 120, 40, true, Act::Relu, 1),
    (5, 120, 40, true, Act::Relu, 1),
    (3, 240, 80, false, Act::Hardswish, 2),
    (3, 200, 80, false, Act::Hardswish, 1),
    (3, 184, 80, false, Act::Hardswish, 1),
    (3, 184, 80, false, Act::Hardswish, 1),
    (3, 480, 112, true, Act::Hardswish, 1),
    (3, 672, 112, true, Act::Hardswish, 1),
    (5, 672, 160, true, Act::Hardswish, 2),
    (5, 960, 160, true, Act::Hardswish, 1),
    (5, 960, 160, true, Act::Hardswish, 1),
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

/// A convolution and its batch norm.
#[derive(Module, Debug)]
struct ConvBn {
    conv: Conv2d,
    bn: BatchNorm,
}

/// Squeeze and excitation inside a backbone block.
#[derive(Module, Debug)]
struct Excite {
    conv1: Conv2d,
    conv2: Conv2d,
}

/// One MobileNetV3 block: expand, depthwise, excite, project.
#[derive(Module, Debug)]
struct Unit {
    expand_conv: ConvBn,
    bottleneck_conv: ConvBn,
    mid_se: Option<Excite>,
    linear_conv: ConvBn,
}

#[derive(Module, Debug)]
struct Backbone {
    conv: ConvBn,
    blocks: Vec<Unit>,
}

/// A depthwise 3x3 convolution and batch norm, then a pointwise one with
/// a batch norm and ReLU.
#[derive(Module, Debug)]
struct Separable {
    depthwise: ConvBn,
    pointwise: ConvBn,
}

#[derive(Module, Debug)]
struct Context {
    stages: Vec<ConvBn>,
    conv_out: Separable,
}

/// One fusion step: the shallower layer, convolved to the deeper step's
/// channels, plus the deeper step scaled up to its size.
#[derive(Module, Debug)]
struct Fuse {
    conv_x: Separable,
    conv_out: Separable,
}

#[derive(Module, Debug)]
struct Head {
    cm: Context,
    arm_list: Vec<Fuse>,
    fuse_convs: Vec<Separable>,
    last_conv: Separable,
}

#[derive(Module, Debug)]
struct Out {
    conv: Separable,
    conv_out: Conv2d,
}

/// PP-HumanSeg v2 Lite, named as
/// `tools/vision-models/scripts/humanseg_weights.py` names its weights.
#[derive(Module, Debug)]
struct Net {
    backbone: Backbone,
    head: Head,
    out: Out,
}

fn conv(
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
    bias: bool,
    device: &Device,
) -> Conv2d {
    let pad = kernel / 2;
    Conv2dConfig::new([input, output], [kernel, kernel])
        .with_stride([stride, stride])
        .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
        .with_groups(groups)
        .with_bias(bias)
        .init(device)
}

fn conv_bn(
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
    bias: bool,
    device: &Device,
) -> ConvBn {
    ConvBn {
        conv: conv(input, output, kernel, stride, groups, bias, device),
        bn: BatchNormConfig::new(output).init(device),
    }
}

fn separable(input: usize, output: usize, device: &Device) -> Separable {
    Separable {
        depthwise: conv_bn(input, input, 3, 1, input, false, device),
        pointwise: conv_bn(input, output, 1, 1, 1, true, device),
    }
}

impl Net {
    fn new(device: &Device) -> Self {
        let mut channels = 16;
        let blocks = BLOCKS
            .iter()
            .map(|&(kernel, expanded, output, excite, _, stride)| {
                let unit = Unit {
                    expand_conv: conv_bn(channels, expanded, 1, 1, 1, false, device),
                    bottleneck_conv: conv_bn(
                        expanded, expanded, kernel, stride, expanded, false, device,
                    ),
                    mid_se: excite.then(|| Excite {
                        conv1: conv(expanded, expanded / 4, 1, 1, 1, true, device),
                        conv2: conv(expanded / 4, expanded, 1, 1, 1, true, device),
                    }),
                    linear_conv: conv_bn(expanded, output, 1, 1, 1, false, device),
                };
                channels = output;
                unit
            })
            .collect();
        let tapped = TAPS.map(|tap| BLOCKS[tap].2);
        let arm_list = (0..TAPS.len())
            .map(|i| {
                let deeper = FUSED.get(i + 1).copied().unwrap_or(CONTEXT);
                Fuse {
                    conv_x: separable(tapped[i], deeper, device),
                    conv_out: separable(deeper, FUSED[i], device),
                }
            })
            .collect();
        Self {
            backbone: Backbone {
                conv: conv_bn(3, 16, 3, 2, 1, false, device),
                blocks,
            },
            head: Head {
                cm: Context {
                    stages: BINS
                        .iter()
                        .map(|_| conv_bn(tapped[3], CONTEXT, 1, 1, 1, true, device))
                        .collect(),
                    conv_out: separable(CONTEXT, CONTEXT, device),
                },
                arm_list,
                fuse_convs: FUSED[1..]
                    .iter()
                    .map(|&from| separable(from, FUSED[0], device))
                    .collect(),
                last_conv: separable(FUSED.len() * FUSED[0], FUSED[0], device),
            },
            out: Out {
                conv: separable(FUSED[0], HEAD, device),
                conv_out: conv(HEAD, 2, 1, 1, 1, false, device),
            },
        }
    }
}

/// MobileNetV3's hard swish, `x * relu6(x + 3) / 6`.
fn hardswish(x: Tensor<4>) -> Tensor<4> {
    x.clone() * (x + 3.0).clamp(0.0, 6.0) / 6.0
}

impl ConvBn {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.bn.forward(self.conv.forward(x))
    }
}

impl Separable {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        relu(self.pointwise.forward(self.depthwise.forward(x)))
    }
}

impl Excite {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let squeezed = x.clone().mean_dim(2).mean_dim(3);
        let weights = self.conv2.forward(relu(self.conv1.forward(squeezed)));
        // Paddle's hard sigmoid with its slope 0.2, not PyTorch's 1/6.
        x * (weights * 0.2 + 0.5).clamp(0.0, 1.0)
    }
}

impl Unit {
    fn forward(&self, x: Tensor<4>, act: Act) -> Tensor<4> {
        let act = |x| match act {
            Act::Relu => relu(x),
            Act::Hardswish => hardswish(x),
        };
        let mut y = act(self.expand_conv.forward(x.clone()));
        y = act(self.bottleneck_conv.forward(y));
        if let Some(excite) = &self.mid_se {
            y = excite.forward(y);
        }
        let y = self.linear_conv.forward(y);
        if x.dims() == y.dims() { x + y } else { y }
    }
}

/// `x` at the height and width of `like`.
fn up_to(x: Tensor<4>, like: &Tensor<4>) -> Tensor<4> {
    let [_, _, h, w] = like.dims();
    resize(x, [h, w])
}

impl Net {
    /// The share of each pixel that is a person, `[1, 1, h, w]`, for a
    /// normalized frame whose sides are whole multiples of 32.
    fn forward(&self, img: Tensor<4>) -> Tensor<4> {
        let [_, _, h, w] = img.dims();
        let mut x = hardswish(self.backbone.conv.forward(img));
        let mut taps = Vec::with_capacity(TAPS.len());
        for (index, (unit, block)) in self.backbone.blocks.iter().zip(BLOCKS).enumerate() {
            x = unit.forward(x, block.4);
            if TAPS.contains(&index) {
                taps.push(x.clone());
            }
        }

        let head = &self.head;
        let deepest = &taps[TAPS.len() - 1];
        let [batch, _, dh, dw] = deepest.dims();
        let pooled = head.cm.stages.iter().zip(BINS).fold(
            Tensor::zeros([batch, CONTEXT, dh, dw], &deepest.device()),
            |sum, (stage, bin)| {
                let pooled = adaptive_avg_pool2d(deepest.clone(), [bin, bin]);
                sum + up_to(relu(stage.forward(pooled)), deepest)
            },
        );
        let mut high = head.cm.conv_out.forward(pooled);
        let mut fused = Vec::with_capacity(TAPS.len());
        for (fuse, low) in head.arm_list.iter().zip(&taps).rev() {
            let low = fuse.conv_x.forward(low.clone());
            high = fuse.conv_out.forward(up_to(high, &low) + low);
            fused.push(high.clone());
        }
        fused.reverse();
        let finest = &fused[0];
        let mut joined = vec![finest.clone()];
        for (conv, deeper) in head.fuse_convs.iter().zip(&fused[1..]) {
            joined.push(up_to(conv.forward(deeper.clone()), finest));
        }
        let features = head.last_conv.forward(Tensor::cat(joined, 1));

        let logits = self.out.conv_out.forward(self.out.conv.forward(features));
        let [batch, _, fh, fw] = logits.dims();
        // A two-way softmax's second share is the sigmoid of the margin,
        // and scaling is linear, so the margin is scaled up alone.
        let margin = logits.clone().slice([0..batch, 1..2, 0..fh, 0..fw])
            - logits.slice([0..batch, 0..1, 0..fh, 0..fw]);
        sigmoid(resize(margin, [h, w]))
    }
}

/// PP-HumanSeg v2 Lite, loaded on one device.
pub struct HumanSeg {
    device: Device,
    model: Net,
}

impl HumanSeg {
    /// Loads [`HUMANSEG_WEIGHTS`] from the folder `weights`, or when it is
    /// not there, [`HUMANSEG_PUBLISHED`].
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let device = device::device(compute)?;
        let burnpack = weights.join(HUMANSEG_WEIGHTS);
        let model = if burnpack.is_file() || !weights.join(HUMANSEG_PUBLISHED).is_file() {
            let mut model = Net::new(&device);
            load_weights(&mut model, &burnpack)?;
            model
        } else {
            published(&weights.join(HUMANSEG_PUBLISHED), &device)?
        };
        Ok(Self { device, model })
    }

    /// Whether the folder `weights` holds the model in either form.
    #[must_use]
    pub fn present(weights: &Path) -> bool {
        weights.join(HUMANSEG_WEIGHTS).is_file() || weights.join(HUMANSEG_PUBLISHED).is_file()
    }

    /// The model with random weights: the same work as the real one, for
    /// timing and for tests that only check shapes.
    #[cfg(test)]
    pub(crate) fn untrained(compute: Compute) -> Result<Self, VisionError> {
        let device = device::device(compute)?;
        let model = Net::new(&device);
        Ok(Self { device, model })
    }

    /// The size a `width` by `height` frame is read at.
    #[must_use]
    pub fn read_size(width: u32, height: u32) -> (u32, u32) {
        matte_frame::read_size(width, height, HUMANSEG_SIDE, MULTIPLE, LONGEST)
    }

    /// The share of each pixel kept, `[1, 1, h, w]` at the size read.
    fn kept(&self, image: &Image<'_>) -> Result<Tensor<4>, VisionError> {
        let (width, height) = matte_frame::check(image)?;
        let size = Self::read_size(width, height);
        let frame = matte_frame::input(image, size, MEAN, SPREAD, &self.device)?;
        Ok(self.model.forward(frame))
    }
}

impl Matter for HumanSeg {
    fn id(&self) -> &str {
        HUMANSEG_MODEL
    }

    fn matte(&mut self, image: &Image<'_>) -> Result<Matte, VisionError> {
        let kept = self.kept(image)?;
        matte_frame::to_matte(kept, image.width, image.height)
    }
}

/// Reads the safetensors `tools/vision-models/scripts/humanseg_weights.py`
/// makes from PaddleSeg's checkpoint, and writes it to `to` as `.bpk` for
/// [`HumanSeg::load`]. Run once, offline.
pub fn convert_humanseg(from: &Path, to: &Path) -> Result<(), VisionError> {
    let model = published(from, &Device::flex())?;
    let mut out = BurnpackStore::from_file(to).overwrite(true);
    model
        .save_into(&mut out)
        .map_err(|error| VisionError::Weights {
            path: to.to_path_buf(),
            message: error.to_string(),
        })
}

/// The model with the weights `humanseg_weights.py` wrote to `from`, every
/// one of them used and none missing.
fn published(from: &Path, device: &Device) -> Result<Net, VisionError> {
    let refused = |message: String| VisionError::Weights {
        path: from.to_path_buf(),
        message,
    };
    if !from.is_file() {
        return Err(refused("missing".into()));
    }
    let mut model = Net::new(device);
    let mut store = SafetensorsStore::from_file(from)
        .with_from_adapter(PyTorchToBurnAdapter)
        .allow_partial(true);
    let applied = model
        .load_from(&mut store)
        .map_err(|error| refused(error.to_string()))?;
    if !applied.errors.is_empty() || !applied.missing.is_empty() || !applied.unused.is_empty() {
        return Err(refused(format!(
            "{:?} failed, {:?} are missing and {:?} unused",
            applied.errors, applied.missing, applied.unused
        )));
    }
    Ok(model)
}

#[cfg(test)]
mod tests;
