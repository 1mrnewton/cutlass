//! Filling a hole in a picture: MI-GAN 512 (Places2) on cutlass-ml, AI
//! remove's fill.
//!
//! MI-GAN (Picsart AI Research, ICCV 2023; code and weights MIT) is a
//! small U-shaped generator of plain convolutions. An encoder reads a 512
//! square, the picture with the hole blanked and the mask beside it, down
//! to 4 a side, keeping a feature map at every size; a synthesis network
//! builds the picture back up, adding each size's features and a fixed
//! noise map, and sums a picture made at every size. Each convolution is a
//! depthwise 3x3 then a 1x1; sizes change through a fixed 4x4 blur (down
//! with a stride of two, up after putting zeros between the pixels). About
//! 7 million weights, read from `migan_512_places2.pt` as the authors
//! publish it.
//!
//! The activation is a leaky ReLU times √2, held within ±256. The √2 is
//! folded into each convolution's scale (a leaky ReLU of `√2 x` is √2 times
//! the leaky ReLU of `x`), and the hold is a clip after it.
//!
//! [`Inpainter::fill`] is MI-GAN's own pipeline around the network: a
//! square crop around the hole, scaled to 512, filled, scaled back and
//! blended in through the mask, grown by a pixel and softened.

use std::path::Path;
use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Fill, Post, Shape};
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::device::Compute;
use crate::engine::{Place, Source, model_error};
use crate::{Image, VisionError};

/// The weights file in the model's folder.
pub const INPAINT_WEIGHTS: &str = "migan_512_places2.pt";

/// The side of the square the network reads and writes.
pub const INPAINT_SIDE: usize = 512;

/// The largest side of a picture [`Inpainter::fill`] takes.
pub const INPAINT_MAX_SIDE: u32 = 8192;

/// Pixels kept around the hole on every side of the crop, as MI-GAN's
/// pipeline does.
const MARGIN: usize = 128;

const SLOPE: f32 = 0.2;
const GAIN: f32 = std::f32::consts::SQRT_2;
const HOLD: f32 = 256.0;

/// The channels at a side of `res`.
const fn channels(res: usize) -> usize {
    let c = 32768 / res;
    if c < 512 { c } else { 512 }
}

/// The sides from 512 down to 4.
fn sides() -> Vec<usize> {
    let mut sides = Vec::new();
    let mut side = INPAINT_SIDE;
    while side >= 4 {
        sides.push(side);
        side /= 2;
    }
    sides
}

/// The leaky ReLU times √2, after a convolution whose scale holds the √2.
fn gained(outputs: usize) -> Post {
    Post {
        act: Act::Leaky(SLOPE),
        scale: Some(vec![GAIN; outputs]),
        slopes: None,
    }
}

/// The hold within ±256 that ends every activation.
fn hold<B: Backend>(b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
    b.unary(Act::Clip(-HOLD, HOLD), x)
}

/// A fixed 4x4 blur on each channel, as its weight is stored.
fn blur<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    name: &str,
    c: usize,
    spec: ConvSpec,
) -> Result<B::Conv, MlError> {
    let weight = weights.get(&format!("{name}.filter.weight"), &[c, 1, 4, 4])?;
    b.conv_weights(spec.grouped(c), weight, None, Post::default())
}

/// The up blur: zeros between the pixels, then a 4x4 blur padded two
/// before and one after, as MI-GAN's `Upsample2d` does.
struct Up<B: Backend> {
    filter: B::Conv,
}

impl<B: Backend> Up<B> {
    fn new(b: &mut B, weights: &dyn Source, name: &str, c: usize) -> Result<Self, MlError> {
        let spec = ConvSpec {
            // Top, left, bottom, right: PyTorch's `pad(x, (2, 1, 2, 1))`.
            pads: [2, 2, 1, 1],
            ..ConvSpec::square(c, c, 4, 1, 0)
        };
        Ok(Self {
            filter: blur(b, weights, name, c, spec)?,
        })
    }

    /// `x` twice the size: each pixel at the top left of a 2x2 of zeros,
    /// then blurred.
    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let pixels = b.reshape(x, Shape::new(s.pixels(), 1, 1, s.c))?;
        let spread = b.pad(&pixels, [0, 0, 1, 1], Fill::Zeros)?;
        let big = Shape::new(s.n, s.h * 2, s.w * 2, s.c);
        let spaced = b.permute(
            &spread,
            [s.n * s.h, s.w, 2, 2, s.c, 1],
            [0, 2, 1, 3, 4, 5],
            big,
        )?;
        b.conv(&self.filter, &spaced, None)
    }
}

/// MI-GAN's `SeparableConv2d`: a depthwise 3x3, the activation, the down
/// blur if any, a 1x1, the up blur if any, the noise if any, and the
/// activation again.
struct Sep<B: Backend> {
    depthwise: B::Conv,
    down: Option<B::Conv>,
    pointwise: B::Conv,
    up: Option<Up<B>>,
    /// The noise map times its strength and √2, one channel.
    noise: Option<B::Tensor>,
}

impl<B: Backend> Sep<B> {
    fn new(
        b: &mut B,
        weights: &dyn Source,
        name: &str,
        (from, to): (usize, usize),
        down: bool,
        up_to: Option<usize>,
        noise_at: Option<usize>,
    ) -> Result<Self, MlError> {
        let weight = weights.get(&format!("{name}.conv1.weight"), &[from, 1, 3, 3])?;
        let bias = weights.get(&format!("{name}.conv1.bias"), &[from])?;
        let depthwise = b.conv_weights(
            ConvSpec::square(from, from, 3, 1, 1).grouped(from),
            weight,
            Some(bias),
            gained(from),
        )?;
        let down = if down {
            Some(blur(
                b,
                weights,
                &format!("{name}.downsample"),
                from,
                ConvSpec::square(from, from, 4, 2, 1),
            )?)
        } else {
            None
        };
        let up = match up_to {
            Some(_) => Some(Up::new(b, weights, &format!("{name}.upsample"), to)?),
            None => None,
        };
        let noise = match noise_at {
            Some(res) => {
                let map = weights.get(&format!("{name}.noise_const"), &[res, res])?;
                let strength = weights
                    .get(&format!("{name}.noise_strength"), &[])?
                    .first()
                    .copied()
                    .ok_or(MlError::File)?;
                let scaled: Vec<f32> = map.iter().map(|v| v * strength * GAIN).collect();
                Some(b.tensor(&scaled, Shape::image(res, res, 1))?)
            }
            None => None,
        };
        // The 1x1 ends with the activation when nothing comes between.
        let straight = up.is_none() && noise.is_none();
        let post = if straight {
            gained(to)
        } else {
            Post {
                scale: Some(vec![GAIN; to]),
                ..Post::default()
            }
        };
        let weight = weights.get(&format!("{name}.conv2.weight"), &[to, from, 1, 1])?;
        let pointwise = b.conv_weights(ConvSpec::square(from, to, 1, 1, 0), weight, None, post)?;
        Ok(Self {
            depthwise,
            down,
            pointwise,
            up,
            noise,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let x = b.conv(&self.depthwise, x, None)?;
        let mut x = hold(b, &x)?;
        if let Some(down) = &self.down {
            x = b.conv(down, &x, None)?;
        }
        x = b.conv(&self.pointwise, &x, None)?;
        if self.up.is_none() && self.noise.is_none() {
            return hold(b, &x);
        }
        if let Some(up) = &self.up {
            x = up.forward(b, &x)?;
        }
        if let Some(noise) = &self.noise {
            x = b.binary(Binary::Add, &x, noise)?;
        }
        let x = b.unary(Act::Leaky(SLOPE), &x)?;
        hold(b, &x)
    }
}

/// A 1x1 with a bias.
fn one_by_one<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    name: &str,
    (from, to): (usize, usize),
    post: Post,
) -> Result<B::Conv, MlError> {
    let weight = weights.get(&format!("{name}.weight"), &[to, from, 1, 1])?;
    let bias = weights.get(&format!("{name}.bias"), &[to])?;
    b.conv_weights(
        ConvSpec::square(from, to, 1, 1, 0),
        weight,
        Some(bias),
        post,
    )
}

/// MI-GAN's generator.
struct Migan<B: Backend> {
    from_rgb: B::Conv,
    /// Each encoder block's two convolutions, 512 down to 4.
    encoder: Vec<(Sep<B>, Sep<B>)>,
    /// The 4 a side synthesis block's two convolutions and its picture.
    first: (Sep<B>, Sep<B>, B::Conv),
    /// The later synthesis blocks, 8 up to 512.
    blocks: Vec<Block<B>>,
}

/// A synthesis block past the first: its two convolutions, its picture,
/// and the up blur of the picture so far.
struct Block<B: Backend> {
    conv1: Sep<B>,
    conv2: Sep<B>,
    to_rgb: B::Conv,
    up: Up<B>,
}

impl<B: Backend> Migan<B> {
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        let sides = sides();
        let top = channels(INPAINT_SIDE);
        let from_rgb = one_by_one(b, weights, "encoder.b512.fromrgb", (4, top), gained(top))?;
        let mut encoder = Vec::new();
        for (i, &res) in sides.iter().enumerate() {
            let name = format!("encoder.b{res}");
            let c = channels(res);
            let last = res == 4;
            let next = if last { c } else { channels(sides[i + 1]) };
            encoder.push((
                Sep::new(
                    b,
                    weights,
                    &format!("{name}.conv1"),
                    (c, c),
                    false,
                    None,
                    None,
                )?,
                Sep::new(
                    b,
                    weights,
                    &format!("{name}.conv2"),
                    (c, next),
                    !last,
                    None,
                    None,
                )?,
            ));
        }
        let c4 = channels(4);
        let first = (
            Sep::new(
                b,
                weights,
                "synthesis.b4.conv1",
                (c4, c4),
                false,
                None,
                None,
            )?,
            Sep::new(
                b,
                weights,
                "synthesis.b4.conv2",
                (c4, c4),
                false,
                None,
                None,
            )?,
            one_by_one(b, weights, "synthesis.b4.torgb", (c4, 3), Post::default())?,
        );
        let mut blocks = Vec::new();
        for res in sides.iter().rev().skip(1).copied() {
            let name = format!("synthesis.b{res}");
            let (from, to) = (channels(res / 2), channels(res));
            blocks.push(Block {
                conv1: Sep::new(
                    b,
                    weights,
                    &format!("{name}.conv1"),
                    (from, to),
                    false,
                    Some(res),
                    Some(res),
                )?,
                conv2: Sep::new(
                    b,
                    weights,
                    &format!("{name}.conv2"),
                    (to, to),
                    false,
                    None,
                    Some(res),
                )?,
                to_rgb: one_by_one(
                    b,
                    weights,
                    &format!("{name}.torgb"),
                    (to, 3),
                    Post::default(),
                )?,
                up: Up::new(b, weights, &format!("{name}.upsample"), 3)?,
            });
        }
        Ok(Self {
            from_rgb,
            encoder,
            first,
            blocks,
        })
    }

    /// The picture, -1 to 1, from the input of 4 channels.
    fn forward(&self, b: &mut B, input: &B::Tensor) -> Result<B::Tensor, MlError> {
        let x = b.conv(&self.from_rgb, input, None)?;
        let mut x = hold(b, &x)?;
        let mut feats = Vec::with_capacity(self.encoder.len());
        for (conv1, conv2) in &self.encoder {
            let feat = conv1.forward(b, &x)?;
            x = conv2.forward(b, &feat)?;
            feats.push(feat);
        }
        let mut feats = feats.into_iter().rev();
        let (conv1, conv2, to_rgb) = &self.first;
        let feat = feats.next().ok_or(MlError::Shape)?;
        let y = conv1.forward(b, &x)?;
        let y = b.binary(Binary::Add, &y, &feat)?;
        let mut x = conv2.forward(b, &y)?;
        let mut img = b.conv(to_rgb, &x, None)?;
        for (block, feat) in self.blocks.iter().zip(feats) {
            let y = block.conv1.forward(b, &x)?;
            let y = b.binary(Binary::Add, &y, &feat)?;
            x = block.conv2.forward(b, &y)?;
            let grown = block.up.forward(b, &img)?;
            img = b.conv(&block.to_rgb, &x, Some(&grown))?;
        }
        Ok(img)
    }
}

enum Net {
    Cpu(Box<Migan<Cpu>>),
    Gpu {
        gpu: Arc<Gpu>,
        net: Box<Migan<GpuGraph>>,
    },
}

/// The fill model, loaded on one processor.
pub struct Inpainter {
    net: Net,
}

impl Inpainter {
    /// Loads [`INPAINT_WEIGHTS`] from `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(INPAINT_WEIGHTS);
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

    /// The model from weights by name, built for `compute`, in full
    /// precision.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        let net = match Place::of(compute, false)? {
            Place::Cpu => Net::Cpu(Box::new(
                Migan::new(&mut Cpu, weights).map_err(model_error)?,
            )),
            Place::Gpu { gpu, .. } => {
                let mut b = GpuGraph::new(Arc::clone(&gpu));
                let net = Migan::new(&mut b, weights).map_err(model_error)?;
                b.flush();
                Net::Gpu {
                    gpu,
                    net: Box::new(net),
                }
            }
        };
        Ok(Self { net })
    }

    /// The network on one input of [`INPAINT_SIDE`] square by 4 channels,
    /// channels last: the picture, 512 square by 3, -1 to 1.
    pub(crate) fn run(&self, input: &[f32]) -> Result<Vec<f32>, MlError> {
        let shape = Shape::image(INPAINT_SIDE, INPAINT_SIDE, 4);
        match &self.net {
            Net::Cpu(net) => {
                let b = &mut Cpu;
                let x = b.tensor(input, shape)?;
                let y = net.forward(b, &x)?;
                b.read(&y)
            }
            Net::Gpu { gpu, net } => {
                let b = &mut GpuGraph::new(Arc::clone(gpu));
                let x = b.tensor(input, shape)?;
                let y = net.forward(b, &x)?;
                b.read(&y)
            }
        }
    }

    /// `image` with its hole filled. `hole` has a byte for each pixel; at
    /// 128 or more the pixel is part of the hole. A picture with no hole
    /// comes back as it is.
    pub fn fill(&self, image: &Image<'_>, hole: &[u8]) -> Result<Vec<u8>, VisionError> {
        let (width, height) = check(image)?;
        let (w, h) = (width as usize, height as usize);
        if hole.len() != w * h {
            return Err(VisionError::Model {
                message: format!("a hole of {} bytes for {w}x{h}", hole.len()),
            });
        }
        let Some(crop) = crop_around(hole, w, h) else {
            return Ok(image.rgb.to_vec());
        };
        let input = model_input(image, hole, w, crop);
        let output = self.run(&input).map_err(model_error)?;
        let filled = scaled_back(&output, crop.side_w, crop.side_h);
        let mut rgb = image.rgb.to_vec();
        blend(&mut rgb, &filled, hole, w, crop);
        Ok(rgb)
    }
}

/// The part of the picture the network sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Crop {
    pub left: usize,
    pub top: usize,
    pub side_w: usize,
    pub side_h: usize,
}

/// MI-GAN's crop: a square around the hole's box, its larger side plus
/// [`MARGIN`] on each side and at least [`INPAINT_SIDE`], moved inside the
/// picture and cut where the picture is smaller. `None` without a hole.
pub(crate) fn crop_around(hole: &[u8], w: usize, h: usize) -> Option<Crop> {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for (at, value) in hole.iter().enumerate() {
        if *value >= 128 {
            let (x, y) = (at % w, at / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    if x1 == 0 {
        return None;
    }
    let side = (x1 - x0).max(y1 - y0) + 2 * MARGIN;
    let side = side.max(INPAINT_SIDE);
    let place = |low: usize, high: usize, length: usize| {
        let size = side.min(length);
        let centre = (low + high) / 2;
        let start = centre.saturating_sub(size / 2).min(length - size);
        (start, size)
    };
    let (left, side_w) = place(x0, x1, w);
    let (top, side_h) = place(y0, y1, h);
    Some(Crop {
        left,
        top,
        side_w,
        side_h,
    })
}

/// The crop scaled to the network's square: the mask (1 kept, 0 the hole)
/// less a half, then the picture from -1 to 1 times the mask.
fn model_input(image: &Image<'_>, hole: &[u8], w: usize, crop: Crop) -> Vec<f32> {
    let n = INPAINT_SIDE;
    let mut part = Vec::with_capacity(crop.side_w * crop.side_h * 3);
    for y in crop.top..crop.top + crop.side_h {
        let row = (y * w + crop.left) * 3;
        part.extend_from_slice(&image.rgb[row..row + crop.side_w * 3]);
    }
    let scaled = crate::matte_net::triangle(
        &Image {
            width: crop.side_w as u32,
            height: crop.side_h as u32,
            rgb: &part,
        },
        n,
        n,
    );
    let mut input = vec![0.0_f32; n * n * 4];
    for (at, pixel) in input.chunks_mut(4).enumerate() {
        let (x, y) = (at % n, at / n);
        // Nearest, as the pipeline scales its mask.
        let sx = crop.left + (x * crop.side_w) / n;
        let sy = crop.top + (y * crop.side_h) / n;
        let known = if hole[sy * w + sx] >= 128 { 0.0 } else { 1.0 };
        pixel[0] = known - 0.5;
        for c in 0..3 {
            let byte = scaled[at * 3 + c];
            pixel[1 + c] = (f32::from(byte) * 2.0 / 255.0 - 1.0) * known;
        }
    }
    input
}

/// The network's picture as bytes at the crop's size.
fn scaled_back(output: &[f32], side_w: usize, side_h: usize) -> Vec<u8> {
    let n = INPAINT_SIDE;
    let bytes: Vec<u8> = output
        .iter()
        .map(|v| ((v * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0).round() as u8)
        .collect();
    if side_w == n && side_h == n {
        return bytes;
    }
    crate::matte_net::triangle(
        &Image {
            width: n as u32,
            height: n as u32,
            rgb: &bytes,
        },
        side_w,
        side_h,
    )
}

/// The filled crop blended into `rgb` through the kept mask grown by a
/// pixel (a 3x3 maximum) and softened by a 5x5 Gaussian of sigma 1, as
/// MI-GAN's pipeline blends it.
fn blend(rgb: &mut [u8], filled: &[u8], hole: &[u8], w: usize, crop: Crop) {
    let (cw, ch) = (crop.side_w, crop.side_h);
    let kept_at = |x: usize, y: usize| -> f32 {
        if hole[(crop.top + y) * w + crop.left + x] >= 128 {
            0.0
        } else {
            1.0
        }
    };
    // The 3x3 maximum, zeros past the crop's edges as PyTorch pads.
    let mut grown = vec![0.0_f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let mut most = 0.0_f32;
            for dy in y.saturating_sub(1)..=(y + 1).min(ch - 1) {
                for dx in x.saturating_sub(1)..=(x + 1).min(cw - 1) {
                    most = most.max(kept_at(dx, dy));
                }
            }
            grown[y * cw + x] = most;
        }
    }
    let g: Vec<f32> = (0..5)
        .map(|i| {
            let d = i as f32 - 2.0;
            (-(d / 2.0) * (d / 2.0)).exp()
        })
        .collect();
    let sum: f32 = g.iter().sum();
    let g: Vec<f32> = g.iter().map(|v| v / sum).collect();
    // Mirrored past the edges, as the pipeline's reflect pad.
    let mirror = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let mut i = i;
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * (n - 1) - i;
        }
        i.clamp(0, n - 1) as usize
    };
    let mut across = vec![0.0_f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            across[y * cw + x] = (0..5)
                .map(|k| g[k] * grown[y * cw + mirror(x as isize + k as isize - 2, cw)])
                .sum();
        }
    }
    for y in 0..ch {
        for x in 0..cw {
            let kept: f32 = (0..5)
                .map(|k| g[k] * across[mirror(y as isize + k as isize - 2, ch) * cw + x])
                .sum();
            let at = ((crop.top + y) * w + crop.left + x) * 3;
            let from = (y * cw + x) * 3;
            for c in 0..3 {
                let a = f32::from(rgb[at + c]);
                let b = f32::from(filled[from + c]);
                rgb[at + c] = (a * kept + b * (1.0 - kept)).clamp(0.0, 255.0).round() as u8;
            }
        }
    }
}

/// Refuses a picture the model cannot take, before any work.
fn check(image: &Image<'_>) -> Result<(u32, u32), VisionError> {
    let (width, height) = (image.width, image.height);
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3));
    if width == 0
        || height == 0
        || width > INPAINT_MAX_SIDE
        || height > INPAINT_MAX_SIDE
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
