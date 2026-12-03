//! Enhance quality: Real-ESRGAN's compact model (SRVGG) on cutlass-ml.
//!
//! The model makes a frame four times larger and repairs blur, noise and
//! compression on the way. It is 34 plain 3 by 3 convolutions with a
//! learned slope (PReLU) after all but the last, then a pixel shuffle,
//! added to the frame grown by nearest neighbour. About 1.2 million
//! weights, read from the checkpoint as Real-ESRGAN publishes it.
//!
//! On the GPU the model runs in half precision, as burn ran it, which on
//! an Apple GPU is about one and a half times as fast; a byte comes out
//! the same or a level or two apart. Its maps stay in f32 between the
//! convolutions: kept in f16 a 720p frame took 442 ms in place of 432 (the
//! middle of five runs on an M5 Pro).
//!
//! A frame is read in tiles so memory stays flat at any size. Each tile
//! carries [`REACH`] pixels of its neighbours, as far as one output pixel
//! sees, so the tiled frame is the frame the model would make in one go.

use std::path::Path;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Post, Resize, Shape};
use cutlass_ml_gpu::GpuGraph;

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};
use crate::{Image, VisionError};

/// The weights, in the folder passed to [`Enhancer::load`]: the
/// checkpoint as Real-ESRGAN publishes it.
pub const ENHANCE_WEIGHTS: &str = "realesr-general-x4v3.pth";

/// How many times larger each side comes out.
pub const SCALE: u32 = 4;

/// The longest side a frame to enhance may have. A 4K frame comes out 16K.
pub const ENHANCE_MAX_SIDE: u32 = 4096;

const FEATURES: usize = 64;
/// The convolutions between the first and the last.
const BODY: usize = 32;
/// How far an output pixel sees, in input pixels: one per convolution.
pub(crate) const REACH: u32 = BODY as u32 + 2;
/// The width and height of a tile's own part. Its neighbours' [`REACH`]
/// comes on top. A 720p frame is one tile, which on the GPU is about a
/// tenth quicker than two; a map of it in 64 channels is 236 MB.
pub(crate) const TILE: (u32, u32) = (1280, 1024);

/// SRVGG compact, as Real-ESRGAN's `SRVGGNetCompact` with 64 features, 32
/// body convolutions and PReLU, its convolutions packed for one backend.
struct Srvgg<B: Backend> {
    convs: Vec<B::Conv>,
}

impl<B: Backend> Srvgg<B> {
    /// The model from `weights`, named as the checkpoint's `params` names
    /// them: `body.N` with the convolutions at even N, the slopes at odd.
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        let grown = (SCALE * SCALE) as usize;
        let mut convs = Vec::with_capacity(BODY + 2);
        let shapes = std::iter::once((3, FEATURES))
            .chain(std::iter::repeat_n((FEATURES, FEATURES), BODY))
            .chain(std::iter::once((FEATURES, 3 * grown)));
        for (i, (inputs, outputs)) in shapes.enumerate() {
            let at = 2 * i;
            let weight = weights.get(&format!("body.{at}.weight"), &[outputs, inputs, 3, 3])?;
            let bias = weights.get(&format!("body.{at}.bias"), &[outputs])?;
            let post = if i <= BODY {
                Post {
                    act: Act::Prelu,
                    slopes: Some(
                        weights
                            .get(&format!("body.{}.weight", at + 1), &[outputs])?
                            .to_vec(),
                    ),
                    scale: None,
                }
            } else {
                Post::default()
            };
            let spec = ConvSpec::square(inputs, outputs, 3, 1, 1);
            convs.push(b.conv_weights(spec, weight, Some(bias), post)?);
        }
        Ok(Self { convs })
    }

    /// RGB from 0 to 1, channels last, to the frame four times larger.
    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let mut out = x.clone();
        for conv in &self.convs {
            out = b.conv(conv, &out, None)?;
        }
        // Each colour's sixteen values spread into its 4 by 4 block.
        let r = SCALE as usize;
        let big = Shape::new(s.n, s.h * r, s.w * r, 3);
        let shuffled = b.permute(&out, [s.n * s.h, s.w, 3, r, r, 1], [0, 3, 1, 4, 2, 5], big)?;
        let grown = b.resize(x, s.h * r, s.w * r, Resize::Nearest)?;
        b.binary(Binary::Add, &shuffled, &grown)
    }
}

/// The model built for one processor.
enum Net {
    Cpu(Srvgg<Cpu>),
    Gpu { place: Place, net: Srvgg<GpuGraph> },
}

/// RGB pixels four times larger each way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Enhanced {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// The enhance model, loaded on one processor.
pub struct Enhancer {
    net: Net,
}

impl Enhancer {
    /// Loads [`ENHANCE_WEIGHTS`] from `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(ENHANCE_WEIGHTS);
        let refused = |message: String| VisionError::Weights {
            path: path.clone(),
            message,
        };
        if !path.is_file() {
            return Err(refused("missing".into()));
        }
        let file = crate::engine::read_weights(&path, "params")
            .map_err(|error| refused(error.to_string()))?;
        Self::from(&file, compute).map_err(|error| match error {
            VisionError::Model { message } => refused(message),
            other => other,
        })
    }

    /// The model from weights by name, built for `compute`.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        let net = match Place::of(compute, Half::MULTIPLY)? {
            Place::Cpu => Net::Cpu(Srvgg::new(&mut Cpu, weights).map_err(model_error)?),
            Place::Gpu { gpu, half } => {
                let mut b = Place::graph(&gpu, half);
                let net = Srvgg::new(&mut b, weights).map_err(model_error)?;
                Net::Gpu {
                    place: Place::Gpu { gpu, half },
                    net,
                }
            }
        };
        Ok(Self { net })
    }

    /// `image` four times larger each way.
    pub fn enhance(&self, image: &Image<'_>) -> Result<Enhanced, VisionError> {
        let (width, height) = check(image)?;
        let (out_w, out_h) = (width * SCALE, height * SCALE);
        let mut rgb = vec![0_u8; out_w as usize * out_h as usize * 3];
        for top in (0..height).step_by(TILE.1 as usize) {
            for left in (0..width).step_by(TILE.0 as usize) {
                let own = Rect {
                    left,
                    top,
                    width: TILE.0.min(width - left),
                    height: TILE.1.min(height - top),
                };
                self.tile(image, own, &mut rgb, out_w)?;
            }
        }
        Ok(Enhanced {
            width: out_w,
            height: out_h,
            rgb,
        })
    }

    /// The model run on `read`'s pixels, channels last, read back.
    fn run(&self, values: &[f32], read: Rect) -> Result<Vec<f32>, MlError> {
        let shape = Shape::image(read.height as usize, read.width as usize, 3);
        match &self.net {
            Net::Cpu(net) => run_on(&mut Cpu, net, values, shape),
            Net::Gpu {
                place: Place::Gpu { gpu, half },
                net,
            } => run_on(&mut Place::graph(gpu, *half), net, values, shape),
            Net::Gpu { .. } => Err(MlError::Device),
        }
    }

    /// Runs the model on `own` and its neighbours' reach, and writes the
    /// output of `own` alone into `out`, a frame `out_w` wide.
    fn tile(
        &self,
        image: &Image<'_>,
        own: Rect,
        out: &mut [u8],
        out_w: u32,
    ) -> Result<(), VisionError> {
        let read = own.grown(REACH, image.width, image.height);
        let values = self.run(&pixels(image, read), read).map_err(model_error)?;
        let read_w = (read.width * SCALE) as usize;
        let (skip_x, skip_y) = ((own.left - read.left) * SCALE, (own.top - read.top) * SCALE);
        for y in 0..own.height * SCALE {
            let from_row = ((skip_y + y) as usize * read_w + skip_x as usize) * 3;
            let to_row =
                ((own.top * SCALE + y) as usize * out_w as usize + (own.left * SCALE) as usize) * 3;
            let count = (own.width * SCALE) as usize * 3;
            let (Some(from), Some(to)) = (
                values.get(from_row..from_row + count),
                out.get_mut(to_row..to_row + count),
            ) else {
                return Err(VisionError::Model {
                    message: "the enhancer returned too few pixels".into(),
                });
            };
            for (byte, value) in to.iter_mut().zip(from) {
                *byte = to_byte(*value);
            }
        }
        Ok(())
    }
}

fn run_on<B: Backend>(
    b: &mut B,
    net: &Srvgg<B>,
    values: &[f32],
    shape: Shape,
) -> Result<Vec<f32>, MlError> {
    let x = b.tensor(values, shape)?;
    let y = net.forward(b, &x)?;
    b.read(&y)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rect {
    pub(crate) left: u32,
    pub(crate) top: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

impl Rect {
    /// `self` with `by` more on each side, inside a `width` by `height` frame.
    pub(crate) fn grown(self, by: u32, width: u32, height: u32) -> Self {
        let left = self.left.saturating_sub(by);
        let top = self.top.saturating_sub(by);
        let right = (self.left + self.width + by).min(width);
        let bottom = (self.top + self.height + by).min(height);
        Self {
            left,
            top,
            width: right - left,
            height: bottom - top,
        }
    }
}

/// Refuses a frame the model cannot take, before any work.
fn check(image: &Image<'_>) -> Result<(u32, u32), VisionError> {
    let (width, height) = (image.width, image.height);
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3));
    if width == 0
        || height == 0
        || width > ENHANCE_MAX_SIDE
        || height > ENHANCE_MAX_SIDE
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

/// The pixels of `rect` from 0 to 1, channels last.
fn pixels(image: &Image<'_>, rect: Rect) -> Vec<f32> {
    let mut values = Vec::with_capacity(rect.width as usize * rect.height as usize * 3);
    for y in 0..rect.height as usize {
        let row = ((rect.top as usize + y) * image.width as usize + rect.left as usize) * 3;
        let bytes = image
            .rgb
            .get(row..row + rect.width as usize * 3)
            .unwrap_or(&[]);
        values.extend(bytes.iter().map(|byte| f32::from(*byte) / 255.0));
    }
    values.resize(rect.width as usize * rect.height as usize * 3, 0.0);
    values
}

pub(crate) fn to_byte(value: f32) -> u8 {
    if value.is_nan() {
        return 0;
    }
    // In range after the clamp, so the cast keeps the value.
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests;
