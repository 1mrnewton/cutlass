//! Depth for Relight: Depth Anything V2 Small on cutlass-ml, which guesses
//! how near each pixel of a frame is.
//!
//! A DINOv2 vision transformer (ViT-S/14, twelve layers) reads the frame in
//! 14 pixel patches. A DPT head joins four of its layers back into a
//! picture at the frame's size. The answer is relative inverse depth:
//! larger is nearer, with no unit, so each frame is scaled by its own
//! spread before it is kept. About 25 million weights. The small model is
//! Apache-2.0; the larger ones are not, and are not used.
//!
//! The weights are read from the checkpoint as published for
//! `transformers`, under its own names. Each layer's two scales are
//! folded into the linear before them, and attention's into its query.
//!
//! The frame is scaled so its short side is [`DEPTH_SIDE`] and both sides
//! are whole patches. The model works in full precision: depth is turned
//! into the direction each surface faces, which reads small differences
//! between neighbours. On the GPU it keeps its maps between operations
//! in f16 all the same: against transformers the worst point moves from
//! 3.2e-5 of the depth's spread to 2.4e-3 (the mean to 1.8e-4), under
//! the 1/255 the relight job keeps depth in, and a frame read at 518
//! goes from 87.7 to 81.9 ms on an M5 Pro.

use std::path::Path;
use std::sync::Mutex;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Fill, Post, Resize, Shape};
use cutlass_ml_gpu::GpuGraph;

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};
use crate::{Image, VisionError};

/// The weights, in the folder passed to [`DepthModel::load`]: the
/// `model.safetensors` Depth Anything V2 Small is published as for
/// `transformers`, unchanged.
pub const DEPTH_WEIGHTS: &str = "depth_anything_v2_small.safetensors";

/// The short side the model reads a frame at, in pixels.
pub const DEPTH_SIDE: u32 = 518;

/// The longest side a frame may have.
pub const DEPTH_MAX_SIDE: u32 = 8192;

/// The model's patch, in pixels.
const PATCH: usize = 14;
/// The transformer's width, heads and layers.
const WIDTH: usize = 384;
const HEADS: usize = 6;
const LAYERS: usize = 12;
/// The patches a side the position embeddings were learned for (518 / 14).
const LEARNED: usize = 37;
/// The layers the head reads, counted from 1.
const TAPPED: [usize; 4] = [3, 6, 9, 12];
/// Each tapped layer's channels in the head.
const NECK: [usize; 4] = [48, 96, 192, 384];
/// The width the head joins the layers at.
const FUSION: usize = 64;
/// The head's middle channels.
const HEAD: usize = 32;
/// The transformer's layer norm epsilon.
const EPS: f32 = 1e-6;
/// ImageNet's mean and spread, which the model was trained on.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];
/// Bilinear, corners on corners, as the head scales its maps.
const CORNERS: Resize = Resize::Bilinear {
    align_corners: true,
};

/// A square convolution with half its side as padding.
fn spec(inputs: usize, outputs: usize, side: usize, stride: usize) -> ConvSpec {
    ConvSpec::square(inputs, outputs, side, stride, side / 2)
}

/// The convolution `name`, its bias if it has one.
fn conv<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    name: &str,
    spec: ConvSpec,
    bias: bool,
    act: Act,
) -> Result<B::Conv, MlError> {
    let (kh, kw) = spec.kernel;
    let shape = if spec.transposed {
        [spec.inputs, spec.outputs / spec.groups, kh, kw]
    } else {
        [spec.outputs, spec.inputs / spec.groups, kh, kw]
    };
    let weight = weights.get(&format!("{name}.weight"), &shape)?;
    let bias = if bias {
        Some(weights.get(&format!("{name}.bias"), &[spec.outputs])?)
    } else {
        None
    };
    b.conv_weights(spec, weight, bias, Post::act(act))
}

/// The linear `name` as a 1x1 convolution over rows of tokens, each
/// output (weight row and bias) times `scale` when given.
fn linear<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    name: &str,
    (inputs, outputs): (usize, usize),
    scale: Option<&[f32]>,
    act: Act,
) -> Result<B::Conv, MlError> {
    let weight = weights.get(&format!("{name}.weight"), &[outputs, inputs])?;
    let bias = weights.get(&format!("{name}.bias"), &[outputs])?;
    let times = |o: usize| scale.and_then(|s| s.get(o)).copied().unwrap_or(1.0);
    let weight: Vec<f32> = weight
        .iter()
        .enumerate()
        .map(|(at, w)| w * times(at / inputs))
        .collect();
    let bias: Vec<f32> = bias.iter().enumerate().map(|(o, v)| v * times(o)).collect();
    b.conv_weights(
        spec(inputs, outputs, 1, 1),
        &weight,
        Some(&bias),
        Post::act(act),
    )
}

/// A layer norm's weight and bias, one value a channel each.
struct Norm<B: Backend> {
    weight: B::Tensor,
    bias: B::Tensor,
}

impl<B: Backend> Norm<B> {
    fn new(b: &mut B, weights: &dyn Source, name: &str) -> Result<Self, MlError> {
        let mut part = |part: &str| {
            let values = weights.get(&format!("{name}.{part}"), &[WIDTH])?;
            b.tensor(values, Shape::rows(1, WIDTH))
        };
        Ok(Self {
            weight: part("weight")?,
            bias: part("bias")?,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        b.layer_norm(x, &self.weight, &self.bias, EPS)
    }
}

/// One transformer layer: attention, then the MLP, each added back
/// scaled by its layer scale.
struct Layer<B: Backend> {
    norm1: Norm<B>,
    /// Query (scaled by one over the root of a head's width), key and
    /// value, one after another.
    qkv: B::Conv,
    /// Attention's output, times the first layer scale.
    dense: B::Conv,
    norm2: Norm<B>,
    fc1: B::Conv,
    /// The MLP's output, times the second layer scale.
    fc2: B::Conv,
}

impl<B: Backend> Layer<B> {
    fn new(b: &mut B, weights: &dyn Source, name: &str) -> Result<Self, MlError> {
        let width = |part: &str| weights.get(&format!("{name}.{part}"), &[WIDTH]);
        let attention = format!("{name}.attention.attention");
        let mut qkv_weight = Vec::with_capacity(3 * WIDTH * WIDTH);
        let mut qkv_bias = Vec::with_capacity(3 * WIDTH);
        let root = ((WIDTH / HEADS) as f32).sqrt();
        for (part, times) in [("query", 1.0 / root), ("key", 1.0), ("value", 1.0)] {
            let weight = weights.get(&format!("{attention}.{part}.weight"), &[WIDTH, WIDTH])?;
            let bias = weights.get(&format!("{attention}.{part}.bias"), &[WIDTH])?;
            qkv_weight.extend(weight.iter().map(|w| w * times));
            qkv_bias.extend(bias.iter().map(|v| v * times));
        }
        let qkv = b.conv_weights(
            spec(WIDTH, 3 * WIDTH, 1, 1),
            &qkv_weight,
            Some(&qkv_bias),
            Post::default(),
        )?;
        let dense = linear(
            b,
            weights,
            &format!("{name}.attention.output.dense"),
            (WIDTH, WIDTH),
            Some(width("layer_scale1.lambda1")?),
            Act::None,
        )?;
        let fc1 = linear(
            b,
            weights,
            &format!("{name}.mlp.fc1"),
            (WIDTH, 4 * WIDTH),
            None,
            Act::Gelu,
        )?;
        let fc2 = linear(
            b,
            weights,
            &format!("{name}.mlp.fc2"),
            (4 * WIDTH, WIDTH),
            Some(width("layer_scale2.lambda1")?),
            Act::None,
        )?;
        Ok(Self {
            norm1: Norm::new(b, weights, &format!("{name}.norm1"))?,
            qkv,
            dense,
            norm2: Norm::new(b, weights, &format!("{name}.norm2"))?,
            fc1,
            fc2,
        })
    }

    /// `x`, rows of tokens, through the layer.
    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let tokens = b.shape(x).w;
        let head = WIDTH / HEADS;
        let normed = self.norm1.forward(b, x)?;
        let qkv = b.conv(&self.qkv, &normed, None)?;
        // Each token's query, key and value of each head, to every head's
        // query, key and value of each token.
        let parts = b.permute_parts(
            &qkv,
            [1, 1, tokens, 3, HEADS, head],
            [0, 1, 3, 4, 2, 5],
            Shape::new(1, HEADS, tokens, head),
            3,
        )?;
        let [q, k, v] = parts.as_slice() else {
            return Err(MlError::Shape);
        };
        let mixed = b.attention_merged(q, k, v, &[])?;
        let x = b.conv(&self.dense, &mixed, Some(x))?;
        let normed = self.norm2.forward(b, &x)?;
        let fed = b.conv(&self.fc1, &normed, None)?;
        b.conv(&self.fc2, &fed, Some(&x))
    }
}

/// One tapped layer brought to its own size: 4 times the patches, 2
/// times, as is, or half; then to the head's width.
struct Reassemble<B: Backend> {
    projection: B::Conv,
    resize: Option<B::Conv>,
    conv: B::Conv,
}

/// Two 3x3 convolutions, each after a ReLU, added back to the input.
struct Residual<B: Backend> {
    convolution1: B::Conv,
    convolution2: B::Conv,
}

impl<B: Backend> Residual<B> {
    fn new(b: &mut B, weights: &dyn Source, name: &str) -> Result<Self, MlError> {
        let layer = |b: &mut B, part: &str, act| {
            conv(
                b,
                weights,
                &format!("{name}.{part}"),
                spec(FUSION, FUSION, 3, 1),
                true,
                act,
            )
        };
        Ok(Self {
            // The second's ReLU is the first's activation.
            convolution1: layer(b, "convolution1", Act::Relu)?,
            convolution2: layer(b, "convolution2", Act::None)?,
        })
    }

    /// The block over `x`, with `also` added to its answer.
    fn forward(
        &self,
        b: &mut B,
        x: &B::Tensor,
        also: Option<&B::Tensor>,
    ) -> Result<B::Tensor, MlError> {
        let relu = b.unary(Act::Relu, x)?;
        let y = b.conv(&self.convolution1, &relu, None)?;
        let back = match also {
            Some(also) => b.binary(Binary::Add, x, also)?,
            None => x.clone(),
        };
        b.conv(&self.convolution2, &y, Some(&back))
    }
}

/// One fusion step: the deeper step plus this layer, then scaled up.
struct Fusion<B: Backend> {
    projection: B::Conv,
    residual_layer1: Residual<B>,
    residual_layer2: Residual<B>,
}

/// Depth Anything V2, named as its published weights name it.
struct Net<B: Backend> {
    patch: B::Conv,
    /// The class token, and the position embeddings as learned: the class
    /// token's first, then the 37 by 37 grid's.
    class: Vec<f32>,
    positions: Vec<f32>,
    layers: Vec<Layer<B>>,
    layernorm: Norm<B>,
    reassemble: Vec<Reassemble<B>>,
    fusion: Vec<Fusion<B>>,
    conv1: B::Conv,
    conv2: B::Conv,
    conv3: B::Conv,
    /// The tokens added to the patches for the last grid read: the class
    /// token's row, then the positions resampled for the grid.
    added: Mutex<Option<Added<B::Tensor>>>,
}

/// A grid (patches down, across) with the class token's row and the
/// positions resampled for it.
type Added<T> = ((usize, usize), T, T);

impl<B: Backend> Net<B> {
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        let embeddings = "backbone.embeddings";
        let patch = conv(
            b,
            weights,
            &format!("{embeddings}.patch_embeddings.projection"),
            ConvSpec::square(3, WIDTH, PATCH, PATCH, 0),
            true,
            Act::None,
        )?;
        let class = weights
            .get(&format!("{embeddings}.cls_token"), &[1, 1, WIDTH])?
            .to_vec();
        let positions = weights
            .get(
                &format!("{embeddings}.position_embeddings"),
                &[1, LEARNED * LEARNED + 1, WIDTH],
            )?
            .to_vec();
        let layers = (0..LAYERS)
            .map(|i| Layer::new(b, weights, &format!("backbone.encoder.layer.{i}")))
            .collect::<Result<_, _>>()?;
        let layernorm = Norm::new(b, weights, "backbone.layernorm")?;
        let mut reassemble = Vec::with_capacity(NECK.len());
        for (index, &channels) in NECK.iter().enumerate() {
            let name = format!("neck.reassemble_stage.layers.{index}");
            let projection = conv(
                b,
                weights,
                &format!("{name}.projection"),
                spec(WIDTH, channels, 1, 1),
                true,
                Act::None,
            )?;
            let resize = match index {
                0 | 1 => {
                    let factor = 4 >> index;
                    let up = ConvSpec::transposed(channels, channels, factor, factor, 0);
                    Some(conv(
                        b,
                        weights,
                        &format!("{name}.resize"),
                        up,
                        true,
                        Act::None,
                    )?)
                }
                3 => {
                    let down = spec(channels, channels, 3, 2);
                    Some(conv(
                        b,
                        weights,
                        &format!("{name}.resize"),
                        down,
                        true,
                        Act::None,
                    )?)
                }
                _ => None,
            };
            let to_fusion = conv(
                b,
                weights,
                &format!("neck.convs.{index}"),
                spec(channels, FUSION, 3, 1),
                false,
                Act::None,
            )?;
            reassemble.push(Reassemble {
                projection,
                resize,
                conv: to_fusion,
            });
        }
        let fusion = (0..NECK.len())
            .map(|i| {
                let name = format!("neck.fusion_stage.layers.{i}");
                Ok(Fusion {
                    projection: conv(
                        b,
                        weights,
                        &format!("{name}.projection"),
                        spec(FUSION, FUSION, 1, 1),
                        true,
                        Act::None,
                    )?,
                    residual_layer1: Residual::new(b, weights, &format!("{name}.residual_layer1"))?,
                    residual_layer2: Residual::new(b, weights, &format!("{name}.residual_layer2"))?,
                })
            })
            .collect::<Result<_, MlError>>()?;
        let conv1 = conv(
            b,
            weights,
            "head.conv1",
            spec(FUSION, HEAD, 3, 1),
            true,
            Act::None,
        )?;
        let conv2 = conv(
            b,
            weights,
            "head.conv2",
            spec(HEAD, HEAD, 3, 1),
            true,
            Act::Relu,
        )?;
        let conv3 = conv(
            b,
            weights,
            "head.conv3",
            spec(HEAD, 1, 1, 1),
            true,
            Act::Relu,
        )?;
        Ok(Self {
            patch,
            class,
            positions,
            layers,
            layernorm,
            reassemble,
            fusion,
            conv1,
            conv2,
            conv3,
            added: Mutex::new(None),
        })
    }

    /// The class token's row (the class token plus its position, every
    /// other row zero) and the patches' positions, for a `ph` by `pw`
    /// grid.
    fn added(&self, b: &mut B, ph: usize, pw: usize) -> Result<(B::Tensor, B::Tensor), MlError> {
        let mut kept = self.added.lock().map_err(|_| MlError::Device)?;
        if let Some((grid, row, grown)) = kept.as_ref()
            && *grid == (ph, pw)
        {
            return Ok((row.clone(), grown.clone()));
        }
        let (first, learned) = self.positions.split_at(WIDTH);
        let grown = if (ph, pw) == (LEARNED, LEARNED) {
            learned.to_vec()
        } else {
            bicubic(learned, LEARNED, ph, pw)
        };
        let tokens = ph * pw + 1;
        let mut row = vec![0.0; tokens * WIDTH];
        for ((to, class), position) in row.iter_mut().zip(&self.class).zip(first) {
            *to = class + position;
        }
        let row = b.tensor(&row, Shape::rows(tokens, WIDTH))?;
        let grown = b.tensor(&grown, Shape::image(ph, pw, WIDTH))?;
        *kept = Some(((ph, pw), row.clone(), grown.clone()));
        Ok((row, grown))
    }

    /// Relative inverse depth, one channel at `frame`'s size, for a
    /// normalized frame whose sides are whole patches.
    fn forward(&self, b: &mut B, frame: &B::Tensor) -> Result<B::Tensor, MlError> {
        let size = b.shape(frame);
        let (ph, pw) = (size.h / PATCH, size.w / PATCH);
        let (row, grown) = self.added(b, ph, pw)?;
        // The patches with their positions, the class token's row before
        // them.
        let patches = b.conv(&self.patch, frame, Some(&grown))?;
        let patches = b.reshape(&patches, Shape::rows(ph * pw, WIDTH))?;
        let padded = b.pad(&patches, [0, 1, 0, 0], Fill::Zeros)?;
        let mut x = b.binary(Binary::Add, &padded, &row)?;
        let mut tapped = Vec::with_capacity(TAPPED.len());
        for (index, layer) in self.layers.iter().enumerate() {
            x = layer.forward(b, &x)?;
            if TAPPED.contains(&(index + 1)) {
                let normed = self.layernorm.forward(b, &x)?;
                let grid = b.crop(&normed, 0, 1, 1, ph * pw)?;
                tapped.push(b.reshape(&grid, Shape::image(ph, pw, WIDTH))?);
            }
        }
        let mut features = Vec::with_capacity(tapped.len());
        for (grid, reassemble) in tapped.iter().zip(&self.reassemble) {
            let mut map = b.conv(&reassemble.projection, grid, None)?;
            if let Some(resize) = &reassemble.resize {
                map = b.conv(resize, &map, None)?;
            }
            features.push(b.conv(&reassemble.conv, &map, None)?);
        }
        // Deepest first, each step brought to the next one's size.
        let mut fused: Option<B::Tensor> = None;
        for (step, fusion) in self.fusion.iter().enumerate() {
            let index = features.len() - 1 - step;
            let feature = &features[index];
            let x = match &fused {
                None => feature.clone(),
                Some(fused) => fusion.residual_layer1.forward(b, feature, Some(fused))?,
            };
            let x = fusion.residual_layer2.forward(b, &x, None)?;
            let s = b.shape(&x);
            let (h, w) = match index.checked_sub(1).and_then(|next| features.get(next)) {
                Some(next) => {
                    let n = b.shape(next);
                    (n.h, n.w)
                }
                None => (2 * s.h, 2 * s.w),
            };
            let x = resize(b, &x, h, w, CORNERS)?;
            fused = Some(b.conv(&fusion.projection, &x, None)?);
        }
        let fused = fused.ok_or(MlError::Shape)?;
        let y = b.conv(&self.conv1, &fused, None)?;
        let y = resize(b, &y, size.h, size.w, CORNERS)?;
        let y = b.conv(&self.conv2, &y, None)?;
        b.conv(&self.conv3, &y, None)
    }
}

/// `x` at `h` by `w`, as it is when it is that size already.
fn resize<B: Backend>(
    b: &mut B,
    x: &B::Tensor,
    h: usize,
    w: usize,
    mode: Resize,
) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    if (s.h, s.w) == (h, w) {
        return Ok(x.clone());
    }
    b.resize(x, h, w, mode)
}

/// Cubic convolution with A = -0.75, as PyTorch's bicubic weighs.
fn cubic(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let near = |x: f64| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f64| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

/// Bicubic resampling of `from` (`side` by `side` rows of `WIDTH`) to `h`
/// by `w`, corners not aligned and the edge held, as PyTorch's
/// `interpolate(size=..., mode="bicubic", align_corners=False)` does.
fn bicubic(from: &[f32], side: usize, h: usize, w: usize) -> Vec<f32> {
    let taps = |out: usize, i: usize| -> ([usize; 4], [f64; 4]) {
        let scale = side as f64 / out as f64;
        let x = (i as f64 + 0.5) * scale - 0.5;
        let base = x.floor();
        let weights = cubic(x - base);
        let at = |k: i64| (base as i64 + k).clamp(0, side as i64 - 1) as usize;
        ([at(-1), at(0), at(1), at(2)], weights)
    };
    let rows: Vec<_> = (0..h).map(|y| taps(h, y)).collect();
    let cols: Vec<_> = (0..w).map(|x| taps(w, x)).collect();
    let mut out = vec![0.0_f32; h * w * WIDTH];
    for (y, (ry, wy)) in rows.iter().enumerate() {
        for (x, (cx, wx)) in cols.iter().enumerate() {
            let cell = &mut out[(y * w + x) * WIDTH..(y * w + x + 1) * WIDTH];
            for (a, row) in ry.iter().enumerate() {
                for (b, col) in cx.iter().enumerate() {
                    let weight = (wy[a] * wx[b]) as f32;
                    let src = &from[(row * side + col) * WIDTH..(row * side + col + 1) * WIDTH];
                    for (sum, value) in cell.iter_mut().zip(src) {
                        *sum += weight * value;
                    }
                }
            }
        }
    }
    out
}

/// One frame's depth: relative inverse depth, larger nearer, at the size
/// the model read the frame.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthMap {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
}

/// The model built for one processor.
enum Built {
    Cpu(Box<Net<Cpu>>),
    Gpu {
        place: Place,
        net: Box<Net<GpuGraph>>,
    },
}

/// The depth model, loaded on one processor.
pub struct DepthModel {
    net: Built,
}

impl DepthModel {
    /// Loads [`DEPTH_WEIGHTS`] from the folder `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(DEPTH_WEIGHTS);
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

    /// The model from weights by name, built for `compute`, working in
    /// full precision on maps stored in half.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        let net = match Place::of(compute, Half::STORE)? {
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

    /// The model with made-up weights: the same work as the real one, for
    /// timing and for tests that only check shapes.
    #[cfg(test)]
    pub(crate) fn untrained(compute: Compute) -> Result<Self, VisionError> {
        let weights = crate::made_up::made_up(5, |weights| Net::new(&mut Cpu, weights).map(|_| ()));
        Self::from(&weights, compute)
    }

    /// The patch grid a `width` by `height` frame is read at: its short
    /// side [`DEPTH_SIDE`], each side a whole number of patches.
    #[must_use]
    pub fn grid(width: u32, height: u32) -> (u32, u32) {
        Self::grid_at(width, height, DEPTH_SIDE)
    }

    /// [`Self::grid`] with the short side `side` pixels, at least a patch.
    #[must_use]
    pub fn grid_at(width: u32, height: u32, side: u32) -> (u32, u32) {
        let short = width.min(height).max(1);
        let scale = f64::from(side.max(PATCH as u32)) / f64::from(short);
        let patches = |side: u32| ((f64::from(side) * scale / PATCH as f64).round() as u32).max(1);
        (patches(width), patches(height))
    }

    /// The depth of `image`, read with its short side [`DEPTH_SIDE`].
    pub fn estimate(&self, image: &Image<'_>) -> Result<DepthMap, VisionError> {
        self.estimate_at(image, DEPTH_SIDE)
    }

    /// The depth of `image`, read with its short side `side` pixels: less
    /// detail, in less time, about as the square of the side.
    pub fn estimate_at(&self, image: &Image<'_>, side: u32) -> Result<DepthMap, VisionError> {
        let (width, height) = check(image)?;
        let (pw, ph) = Self::grid_at(width, height, side);
        let (pw, ph) = (pw as usize, ph as usize);
        let read = (ph * PATCH, pw * PATCH);
        let values = scaled(image, read.0, read.1);
        let shape = Shape::image(read.0, read.1, 3);
        let values = match &self.net {
            Built::Cpu(net) => run_on(&mut Cpu, net, &values, shape),
            Built::Gpu {
                place: Place::Gpu { gpu, half },
                net,
            } => run_on(&mut Place::graph(gpu, *half), net, &values, shape),
            Built::Gpu { .. } => Err(MlError::Device),
        }
        .map_err(model_error)?;
        Ok(DepthMap {
            width: read.1 as u32,
            height: read.0 as u32,
            values,
        })
    }
}

/// The frame `values` (normalized, `shape`) through `net`.
fn run_on<B: Backend>(
    b: &mut B,
    net: &Net<B>,
    values: &[f32],
    shape: Shape,
) -> Result<Vec<f32>, MlError> {
    let frame = b.tensor(values, shape)?;
    let depth = net.forward(b, &frame)?;
    b.read(&depth)
}

/// `image` scaled to `h` by `w` bilinearly with half-pixel centres, as
/// PyTorch scales a frame without antialiasing (its corners stay its
/// corners), then normalized, spread over the threads. Scaling the bytes
/// before normalizing gives the same values, as both are linear, and
/// leaves a tenth as much to normalize and send to the device.
fn scaled(image: &Image<'_>, h: usize, w: usize) -> Vec<f32> {
    let (in_w, in_h) = (image.width as usize, image.height as usize);
    // Each output's two inputs and the second's share.
    let taps = |from: usize, to: usize| -> Vec<(usize, usize, f32)> {
        let scale = from as f32 / to as f32;
        (0..to)
            .map(|out| {
                let x = ((out as f32 + 0.5) * scale - 0.5).max(0.0);
                // Not negative, and below `from` after the min.
                let first = (x as usize).min(from - 1);
                (first, (first + 1).min(from - 1), x - first as f32)
            })
            .collect()
    };
    let (rows, cols) = (taps(in_h, h), taps(in_w, w));
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .clamp(1, h.max(1));
    let band = h.div_ceil(threads).max(1);
    let mut out = vec![0.0_f32; h * w * 3];
    let byte = |at: usize| f32::from(image.rgb.get(at).copied().unwrap_or(0));
    std::thread::scope(|scope| {
        for (index, part) in out.chunks_mut(band * w * 3).enumerate() {
            let (rows, cols, byte) = (&rows, &cols, &byte);
            scope.spawn(move || {
                for (y, row) in part.chunks_mut(w * 3).enumerate() {
                    let Some(&(top, bottom, down)) = rows.get(index * band + y) else {
                        continue;
                    };
                    for (pixel, &(left, right, across)) in row.chunks_mut(3).zip(cols) {
                        for (c, value) in pixel.iter_mut().enumerate() {
                            let at = |y: usize, x: usize| byte((y * in_w + x) * 3 + c);
                            let upper = at(top, left) + across * (at(top, right) - at(top, left));
                            let lower =
                                at(bottom, left) + across * (at(bottom, right) - at(bottom, left));
                            let mixed = upper + down * (lower - upper);
                            *value = (mixed / 255.0 - MEAN[c]) / SPREAD[c];
                        }
                    }
                }
            });
        }
    });
    out
}

fn check(image: &Image<'_>) -> Result<(u32, u32), VisionError> {
    let (width, height) = (image.width, image.height);
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3));
    if width == 0
        || height == 0
        || width > DEPTH_MAX_SIDE
        || height > DEPTH_MAX_SIDE
        || expected != Some(image.rgb.len())
    {
        return Err(VisionError::Image {
            width,
            height,
            bytes: image.rgb.len(),
        });
    }
    Ok((width, height))
}

#[cfg(test)]
mod tests;
