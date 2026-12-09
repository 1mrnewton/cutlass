//! Optical flow: RIFE (v4.26) on cutlass-ml, which makes the frames
//! between two frames of a clip.
//!
//! RIFE guesses how each pixel moved from one frame to the next (the
//! flow), coarse to fine in five steps, and warps both frames to the moment
//! asked for. A mask then picks, pixel by pixel, which warped frame to
//! trust. A small encoder adds four channels of features to each frame
//! first. About 4.5 million weights, read from `flownet.pkl` as RIFE
//! publishes it.
//!
//! A frame is [`prepare`](Interpolator::prepare)d once: padded to the
//! model's grid and encoded. Any number of in-between frames come from two
//! prepared frames, and each frame serves the pair before it and the pair
//! after, so a slowed clip encodes each frame once.
//!
//! A frame and its features are warped together, by one sample. The
//! steps read their inputs in the order this code joins them, and the
//! flow's scale for each step is folded into its weights; both are moved
//! into the weights as they load, so the model does what RIFE does with
//! fewer copies.
//!
//! The model runs in full precision on the GPU too. In half, a few pixels
//! at moving edges came out tens of levels from PyTorch under burn: a flow
//! summed over five steps, and a sampling position near the edge of a
//! 1280 pixel frame, need more than half precision holds.

use std::path::Path;
use std::sync::{Arc, Mutex};

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Outside, Post, Resize, Shape};
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};
use crate::enhance::to_byte;
use crate::{Image, VisionError};

/// The weights, in the folder passed to [`Interpolator::load`]: RIFE's
/// `flownet.pkl` for v4.26, as published.
pub const INTERPOLATE_WEIGHTS: &str = "flownet_v4.26.pkl";

/// The archive RIFE's author publishes v4.26 in, which holds
/// [`INTERPOLATE_WEIGHTS`] as `flownet.pkl`; [`prepare_interpolate`] takes
/// it out.
pub const INTERPOLATE_ARCHIVE: &str = "RIFEv4.26_0921.zip";

/// The weights' place in [`INTERPOLATE_ARCHIVE`], and the most they may
/// unpack to (they are 24.6 MB).
const ARCHIVED: &str = "RIFEv4.26_0921/flownet.pkl";
const ARCHIVED_LIMIT: usize = 64 << 20;

/// Take [`INTERPOLATE_WEIGHTS`] out of the archive at `zip` into `folder`,
/// once the model builds from them on the CPU, and remove the archive. A
/// file the model cannot use is refused here, not at the first frame.
///
/// # Errors
///
/// [`VisionError::Weights`] naming the archive when it holds no readable
/// weights, or they could not be written.
pub fn prepare_interpolate(zip: &Path, folder: &Path) -> Result<(), VisionError> {
    let refused = |message: &str| VisionError::Weights {
        path: zip.to_path_buf(),
        message: message.to_owned(),
    };
    let bytes = std::fs::read(zip).map_err(|error| refused(&error.to_string()))?;
    let weights = crate::inpaint::zip_entry(&bytes, ARCHIVED, ARCHIVED_LIMIT)
        .ok_or_else(|| refused("no readable weights inside"))?;
    drop(bytes);
    let part = folder.join(format!("{INTERPOLATE_WEIGHTS}.part"));
    std::fs::write(&part, &weights).map_err(|error| refused(&error.to_string()))?;
    drop(weights);
    let built = crate::engine::read_weights(&part, "module")
        .map_err(|error| error.to_string())
        .and_then(|file| {
            Interpolator::from(&file, Compute::Cpu)
                .map(drop)
                .map_err(|error| error.to_string())
        });
    if let Err(message) = built {
        let _ = std::fs::remove_file(&part);
        return Err(refused(&message));
    }
    std::fs::rename(&part, folder.join(INTERPOLATE_WEIGHTS))
        .map_err(|error| refused(&error.to_string()))?;
    let _ = std::fs::remove_file(zip);
    Ok(())
}

/// The longest side a frame may have.
pub const INTERPOLATE_MAX_SIDE: u32 = 4096;

/// Sides are padded to a multiple of this: the coarsest step works at a
/// sixty-fourth of the frame.
const GRID: u32 = 64;

/// The slope of every leaky ReLU.
const SLOPE: f32 = 0.2;

/// How much smaller each step sees the frame, coarse to fine.
const SCALES: [usize; 5] = [16, 8, 4, 2, 1];

/// Each step's input channels as RIFE has them, and its width.
const BLOCKS: [(usize, usize); 5] = [(15, 192), (28, 128), (28, 96), (28, 64), (28, 32)];

/// Feature channels the encoder adds to a frame.
const FEATURES: usize = 4;
/// What a step makes: the flow both ways (4), the mask (1), features (8).
const OUT: usize = 13;

/// Where each input channel of a step, as this code joins them, is in
/// RIFE's order; `None` for one RIFE does not read. The first step reads
/// frame 0 and its features, frame 1 and its features, and the moment;
/// RIFE reads the two frames, then the two sets of features.
fn first_inputs() -> Vec<Option<usize>> {
    (0..3)
        .chain(6..10)
        .chain(3..6)
        .chain(10..15)
        .map(Some)
        .collect()
}

/// A later step reads both warped frames with their features, the
/// moment, all the step before made (whose own flow RIFE does not read)
/// and the flow summed so far, which RIFE reads last.
fn later_inputs() -> Vec<Option<usize>> {
    let mut map = first_inputs();
    map.extend([None; 4]);
    map.extend((15..28).map(Some));
    map
}

/// One step of the flow, RIFE's `IFBlock`.
struct Block<B: Backend> {
    down0: B::Conv,
    down1: B::Conv,
    /// RIFE's `ResConv`: a convolution times a learned weight per channel,
    /// plus its input, then the leaky ReLU, all as it stores.
    res: Vec<B::Conv>,
    up: B::Conv,
    scale: usize,
}

impl<B: Backend> Block<B> {
    fn new(
        b: &mut B,
        weights: &dyn Source,
        index: usize,
        (inputs, width): (usize, usize),
        scale: usize,
    ) -> Result<Self, MlError> {
        let name = format!("block{index}");
        let leaky = || Post::act(Act::Leaky(SLOPE));
        // The flow comes in at full size and goes down with the rest, so
        // its division by the scale moves into the weights reading it.
        let map = if index == 0 {
            first_inputs()
        } else {
            later_inputs()
        };
        let half = width / 2;
        let weight = weights.get(&format!("{name}.conv0.0.0.weight"), &[half, inputs, 3, 3])?;
        let mut down0 = vec![0.0_f32; half * map.len() * 9];
        for o in 0..half {
            for (new, old) in map.iter().enumerate() {
                let Some(old) = *old else { continue };
                let factor = if index > 0 && old >= 24 {
                    1.0 / scale as f32
                } else {
                    1.0
                };
                for tap in 0..9 {
                    let from = weight.get((o * inputs + old) * 9 + tap).copied();
                    let to = down0.get_mut((o * map.len() + new) * 9 + tap);
                    if let (Some(from), Some(to)) = (from, to) {
                        *to = from * factor;
                    }
                }
            }
        }
        let bias = weights.get(&format!("{name}.conv0.0.0.bias"), &[half])?;
        let spec = ConvSpec::square(map.len(), half, 3, 2, 1);
        let down0 = b.conv_weights(spec, &down0, Some(bias), leaky())?;
        let down1 = conv(
            b,
            weights,
            &format!("{name}.conv0.1.0"),
            half,
            width,
            2,
            leaky(),
        )?;
        let mut res = Vec::with_capacity(8);
        for j in 0..8 {
            let at = format!("{name}.convblock.{j}");
            let beta = weights.get(&format!("{at}.beta"), &[1, width, 1, 1])?;
            let post = Post {
                act: Act::Leaky(SLOPE),
                slopes: None,
                scale: Some(beta.to_vec()),
            };
            res.push(conv(
                b,
                weights,
                &format!("{at}.conv"),
                width,
                width,
                1,
                post,
            )?);
        }
        // The flow leaves the step times its scale: its sixteen channels
        // before the shuffle are scaled as they are made.
        let grown = 4 * OUT;
        let mut weight = weights
            .get(&format!("{name}.lastconv.0.weight"), &[width, grown, 4, 4])?
            .to_vec();
        let mut bias = weights
            .get(&format!("{name}.lastconv.0.bias"), &[grown])?
            .to_vec();
        for (at, value) in weight.iter_mut().enumerate() {
            if (at / 16) % grown < 16 {
                *value *= scale as f32;
            }
        }
        bias.iter_mut().take(16).for_each(|v| *v *= scale as f32);
        let up = b.conv_weights(
            transposed(width, grown),
            &weight,
            Some(&bias),
            Post::default(),
        )?;
        Ok(Self {
            down0,
            down1,
            res,
            up,
            scale,
        })
    }

    /// `x` at the full padded size, read `scale` times smaller, to the
    /// flow, mask and features at the full size.
    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let x = if self.scale > 1 {
            let mode = Resize::Bilinear {
                align_corners: false,
            };
            b.resize(x, s.h / self.scale, s.w / self.scale, mode)?
        } else {
            x.clone()
        };
        let x = b.conv(&self.down0, &x, None)?;
        let mut feat = b.conv(&self.down1, &x, None)?;
        for res in &self.res {
            feat = b.conv(res, &feat, Some(&feat))?;
        }
        let out = b.conv(&self.up, &feat, None)?;
        let out = shuffle(b, &out)?;
        if self.scale > 1 {
            let mode = Resize::Bilinear {
                align_corners: false,
            };
            b.resize(&out, s.h, s.w, mode)
        } else {
            Ok(out)
        }
    }
}

fn conv<B: Backend>(
    b: &mut B,
    weights: &dyn Source,
    name: &str,
    from: usize,
    to: usize,
    stride: usize,
    post: Post,
) -> Result<B::Conv, MlError> {
    let weight = weights.get(&format!("{name}.weight"), &[to, from, 3, 3])?;
    let bias = weights.get(&format!("{name}.bias"), &[to])?;
    b.conv_weights(
        ConvSpec::square(from, to, 3, stride, 1),
        weight,
        Some(bias),
        post,
    )
}

/// PyTorch's `ConvTranspose2d(from, to, 4, stride=2, padding=1)`.
fn transposed(from: usize, to: usize) -> ConvSpec {
    ConvSpec {
        transposed: true,
        ..ConvSpec::square(from, to, 4, 2, 1)
    }
}

/// PyTorch's pixel shuffle by two, channels last.
fn shuffle<B: Backend>(b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    let c = s.c / 4;
    let big = Shape::new(s.n, s.h * 2, s.w * 2, c);
    b.permute(x, [s.n * s.h, s.w, c, 2, 2, 1], [0, 3, 1, 4, 2, 5], big)
}

/// The frame encoder, RIFE's `Head`. It clamps the frame to 0 to 1
/// first, which a frame read from bytes already is.
struct Head<B: Backend> {
    convs: [B::Conv; 3],
    up: B::Conv,
}

impl<B: Backend> Head<B> {
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        let leaky = || Post::act(Act::Leaky(SLOPE));
        let convs = [
            conv(b, weights, "encode.cnn0", 3, 16, 2, leaky())?,
            conv(b, weights, "encode.cnn1", 16, 16, 1, leaky())?,
            conv(b, weights, "encode.cnn2", 16, 16, 1, leaky())?,
        ];
        let weight = weights.get("encode.cnn3.weight", &[16, FEATURES, 4, 4])?;
        let bias = weights.get("encode.cnn3.bias", &[FEATURES])?;
        let up = b.conv_weights(
            transposed(16, FEATURES),
            weight,
            Some(bias),
            Post::default(),
        )?;
        Ok(Self { convs, up })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let mut x = x.clone();
        for conv in &self.convs {
            x = b.conv(conv, &x, None)?;
        }
        b.conv(&self.up, &x, None)
    }
}

/// RIFE v4.26's `IFNet` and its encoder.
struct Rife<B: Backend> {
    encode: Head<B>,
    blocks: Vec<Block<B>>,
}

impl<B: Backend> Rife<B> {
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        let mut blocks = Vec::with_capacity(BLOCKS.len());
        for (index, (block, scale)) in BLOCKS.into_iter().zip(SCALES).enumerate() {
            blocks.push(Block::new(b, weights, index, block, scale)?);
        }
        Ok(Self {
            encode: Head::new(b, weights)?,
            blocks,
        })
    }

    /// `rgb` (padded, channels last) and the same with its features.
    fn prepare(&self, b: &mut B, rgb: &[f32], ph: usize, pw: usize) -> Result<Frame<B>, MlError> {
        let image = b.tensor(rgb, Shape::image(ph, pw, 3))?;
        let features = self.encode.forward(b, &image)?;
        let both = b.concat(&[&image, &features])?;
        Ok(Frame { image, both })
    }

    /// The frame `at` of the way from `a` to `b`, padded, channels last.
    fn between(
        &self,
        b: &mut B,
        a: &Frame<B>,
        z: &Frame<B>,
        at: f32,
        grid: &Grid<B>,
    ) -> Result<B::Tensor, MlError> {
        let s = b.shape(&a.image);
        let time = b.tensor(&vec![at; s.h * s.w], Shape::image(s.h, s.w, 1))?;
        let mut flow: Option<B::Tensor> = None;
        let mut out: Option<B::Tensor> = None;
        for block in &self.blocks {
            let x = match (&flow, &out) {
                (Some(flow), Some(out)) => {
                    let (g0, g1) = grid.at(b, flow)?;
                    let w0 = b.grid_sample(&a.both, &g0, true, Outside::Border)?;
                    let w1 = b.grid_sample(&z.both, &g1, true, Outside::Border)?;
                    b.concat(&[&w0, &w1, &time, out, flow])?
                }
                _ => b.concat(&[&a.both, &z.both, &time])?,
            };
            let made = block.forward(b, &x)?;
            let step = b.channels(&made, 0, 4)?;
            flow = Some(match flow {
                Some(flow) => b.binary(Binary::Add, &flow, &step)?,
                None => step,
            });
            out = Some(made);
        }
        let (Some(flow), Some(out)) = (flow, out) else {
            return Err(MlError::Shape);
        };
        let (g0, g1) = grid.at(b, &flow)?;
        let w0 = b.grid_sample(&a.image, &g0, true, Outside::Border)?;
        let w1 = b.grid_sample(&z.image, &g1, true, Outside::Border)?;
        let mask = b.channels(&out, 4, 1)?;
        let mask = b.unary(Act::Sigmoid, &mask)?;
        let apart = b.binary(Binary::Sub, &w0, &w1)?;
        let apart = b.binary(Binary::Mul, &apart, &mask)?;
        b.binary(Binary::Add, &w1, &apart)
    }
}

/// A prepared frame on one backend: the frame, and it with its features.
struct Frame<B: Backend> {
    image: B::Tensor,
    both: B::Tensor,
}

/// Each padded pixel's place from -1 to 1, twice (one for each frame's
/// flow), and what turns a flow in pixels into the same units.
struct Grid<B: Backend> {
    places: B::Tensor,
    per_pixel: B::Tensor,
}

impl<B: Backend> Grid<B> {
    /// PyTorch's `linspace(-1, 1)` across and down.
    fn new(b: &mut B, pw: usize, ph: usize) -> Result<Self, MlError> {
        let at = |i: usize, n: usize| {
            if n < 2 {
                0.0
            } else {
                -1.0 + 2.0 * i as f32 / (n - 1) as f32
            }
        };
        let mut places = Vec::with_capacity(4 * pw * ph);
        for y in 0..ph {
            for x in 0..pw {
                let (gx, gy) = (at(x, pw), at(y, ph));
                places.extend([gx, gy, gx, gy]);
            }
        }
        let across = 1.0 / ((pw as f32 - 1.0) / 2.0).max(1.0);
        let down = 1.0 / ((ph as f32 - 1.0) / 2.0).max(1.0);
        Ok(Self {
            places: b.tensor(&places, Shape::image(ph, pw, 4))?,
            per_pixel: b.tensor(&[across, down, across, down], Shape::image(1, 1, 4))?,
        })
    }

    /// Where each pixel of the two frames reads, moved by `flow`.
    fn at(&self, b: &mut B, flow: &B::Tensor) -> Result<(B::Tensor, B::Tensor), MlError> {
        let moved = b.binary(Binary::Mul, flow, &self.per_pixel)?;
        let at = b.binary(Binary::Add, &self.places, &moved)?;
        Ok((b.channels(&at, 0, 2)?, b.channels(&at, 2, 2)?))
    }
}

/// The last grid made, for frames of the size it was made for.
type GridCache<B> = Mutex<Option<((usize, usize), Arc<Grid<B>>)>>;

/// The model built for one processor, and the last grid it made.
enum Net {
    Cpu(Rife<Cpu>, GridCache<Cpu>),
    Gpu {
        gpu: Arc<Gpu>,
        net: Rife<GpuGraph>,
        grid: GridCache<GpuGraph>,
    },
}

/// A prepared frame where it was made.
enum Held {
    Cpu(Frame<Cpu>),
    Gpu(Frame<GpuGraph>),
}

/// One frame ready for the model: padded, with its features.
pub struct Prepared {
    width: u32,
    height: u32,
    padded: (usize, usize),
    held: Held,
}

impl Prepared {
    /// The frame's own size.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// The optical flow model, loaded on one processor.
pub struct Interpolator {
    net: Net,
}

impl Interpolator {
    /// Loads [`INTERPOLATE_WEIGHTS`] from `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(INTERPOLATE_WEIGHTS);
        let refused = |message: String| VisionError::Weights {
            path: path.clone(),
            message,
        };
        if !path.is_file() {
            return Err(refused("missing".into()));
        }
        let file = crate::engine::read_weights(&path, "module")
            .map_err(|error| refused(error.to_string()))?;
        Self::from(&file, compute).map_err(|error| match error {
            VisionError::Model { message } => refused(message),
            other => other,
        })
    }

    /// The model from weights by name, built for `compute`, in full
    /// precision.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        let net = match Place::of(compute, Half::NONE)? {
            Place::Cpu => Net::Cpu(
                Rife::new(&mut Cpu, weights).map_err(model_error)?,
                Mutex::new(None),
            ),
            Place::Gpu { gpu, .. } => {
                let mut b = GpuGraph::new(Arc::clone(&gpu));
                let net = Rife::new(&mut b, weights).map_err(model_error)?;
                Net::Gpu {
                    gpu,
                    net,
                    grid: Mutex::new(None),
                }
            }
        };
        Ok(Self { net })
    }

    /// `image` padded with black to the model's grid and encoded.
    pub fn prepare(&self, image: &Image<'_>) -> Result<Prepared, VisionError> {
        let (width, height) = check(image)?;
        let (pw, ph) = (
            width.next_multiple_of(GRID) as usize,
            height.next_multiple_of(GRID) as usize,
        );
        let mut rgb = vec![0.0_f32; pw * ph * 3];
        let row = width as usize * 3;
        for y in 0..height as usize {
            let (Some(from), Some(to)) = (
                image.rgb.get(y * row..(y + 1) * row),
                rgb.get_mut(y * pw * 3..y * pw * 3 + row),
            ) else {
                continue;
            };
            for (value, byte) in to.iter_mut().zip(from) {
                *value = f32::from(*byte) / 255.0;
            }
        }
        let held = match &self.net {
            Net::Cpu(net, _) => {
                Held::Cpu(net.prepare(&mut Cpu, &rgb, ph, pw).map_err(model_error)?)
            }
            Net::Gpu { gpu, net, .. } => {
                let mut b = GpuGraph::new(Arc::clone(gpu));
                let frame = net.prepare(&mut b, &rgb, ph, pw);
                // Recorded work is only run when submitted.
                b.flush();
                Held::Gpu(frame.map_err(model_error)?)
            }
        };
        Ok(Prepared {
            width,
            height,
            padded: (pw, ph),
            held,
        })
    }

    /// The frame `at` of the way from `a` to `b`, 0 to 1, as RGB.
    pub fn between(&self, a: &Prepared, b: &Prepared, at: f32) -> Result<Vec<u8>, VisionError> {
        if a.size() != b.size() {
            return Err(VisionError::Model {
                message: format!(
                    "frames of {}x{} and {}x{} cannot be blended",
                    a.width, a.height, b.width, b.height
                ),
            });
        }
        if !(0.0..=1.0).contains(&at) {
            return Err(VisionError::Model {
                message: format!("{at} is not a moment between two frames"),
            });
        }
        let values = self.run(a, b, at).map_err(model_error)?;
        let pw = a.padded.0;
        let row = a.width as usize * 3;
        let mut rgb = Vec::with_capacity(row * a.height as usize);
        for y in 0..a.height as usize {
            let from = values.get(y * pw * 3..y * pw * 3 + row).unwrap_or(&[]);
            rgb.extend(from.iter().map(|value| to_byte(*value)));
        }
        rgb.resize(row * a.height as usize, 0);
        Ok(rgb)
    }

    fn run(&self, a: &Prepared, z: &Prepared, at: f32) -> Result<Vec<f32>, MlError> {
        let (pw, ph) = a.padded;
        match (&self.net, &a.held, &z.held) {
            (Net::Cpu(net, cache), Held::Cpu(a), Held::Cpu(z)) => {
                let b = &mut Cpu;
                let grid = cached(cache, (pw, ph), || Grid::new(b, pw, ph))?;
                let out = net.between(b, a, z, at, &grid)?;
                b.read(&out)
            }
            (Net::Gpu { gpu, net, grid }, Held::Gpu(a), Held::Gpu(z)) => {
                let b = &mut GpuGraph::new(Arc::clone(gpu));
                let grid = cached(grid, (pw, ph), || {
                    let made = Grid::new(b, pw, ph);
                    b.flush();
                    made
                })?;
                let out = net.between(b, a, z, at, &grid)?;
                b.read(&out)
            }
            // Frames prepared by another interpolator on another processor.
            _ => Err(MlError::Device),
        }
    }
}

/// The grid for `size`, made once while frames keep that size.
fn cached<B: Backend>(
    cache: &GridCache<B>,
    size: (usize, usize),
    make: impl FnOnce() -> Result<Grid<B>, MlError>,
) -> Result<Arc<Grid<B>>, MlError> {
    let mut cache = cache.lock().map_err(|_| MlError::Device)?;
    if let Some((made, grid)) = cache.as_ref()
        && *made == size
    {
        return Ok(Arc::clone(grid));
    }
    let grid = Arc::new(make()?);
    *cache = Some((size, Arc::clone(&grid)));
    Ok(grid)
}

/// Refuses a frame the model cannot take, before any work.
fn check(image: &Image<'_>) -> Result<(u32, u32), VisionError> {
    let (width, height) = (image.width, image.height);
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3));
    if width == 0
        || height == 0
        || width > INTERPOLATE_MAX_SIDE
        || height > INTERPOLATE_MAX_SIDE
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
