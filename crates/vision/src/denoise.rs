//! Reduce image noise: FastDVDnet on cutlass-ml.
//!
//! FastDVDnet denoises a frame from it and the two frames each side of it,
//! so the noise it takes out does not flicker from frame to frame. It is
//! two of the same small U-Net, one after the other: the first cleans each
//! run of three frames, and the second cleans three of those results into
//! the frame. Both are also told how strong the noise is, as a level the
//! caller picks. About 2.5 million weights.
//!
//! The first stage of one frame is the first stage of the next, moved on
//! by one, so a [`DenoiseStream`] keeps the last three and runs each stage
//! once a frame, half the work of running the model fresh.
//!
//! The original model normalises after each convolution (batch norm).
//! Loading folds those into the convolutions, which leaves plain
//! convolutions that run in half precision on the GPU, as burn ran them,
//! on maps kept in f16 between them: 205 ms a 720p frame on an M5 Pro in
//! place of 211 with the maps in f32.
//!
//! A frame is read in tiles so memory stays flat at any size. Each stage
//! carries [`REACH`] pixels of its neighbours, so the tiled frame is the
//! frame the model would make in one go.

use std::collections::VecDeque;
use std::path::Path;

use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Cpu, Post, Shape};
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};
use crate::enhance::{Rect, to_byte};
use crate::{Image, VisionError};

/// The weights, in the folder passed to [`Denoiser::load`]: the
/// checkpoint as FastDVDnet publishes it.
pub const DENOISE_WEIGHTS: &str = "model_clipped_noise.pth";

/// The longest side a frame to denoise may have.
pub const DENOISE_MAX_SIDE: u32 = 4096;

/// The noise levels the model learned, as the spread of the noise in 8-bit
/// steps. A level outside them is refused.
pub const MIN_NOISE: f32 = 5.0;
pub const MAX_NOISE: f32 = 55.0;

/// How far an output pixel of one stage sees, in input pixels, rounded up
/// to a multiple of four so tiles keep the model's grid.
pub(crate) const REACH: u32 = 48;
/// The side of a tile's own part. A 1080p frame is one tile.
pub(crate) const TILE: u32 = 2048;
/// Sides go in multiples of this through the model's two halvings.
const GRID: u32 = 4;

/// Frames on each side of the one denoised.
const SIDE_FRAMES: usize = 2;
/// The decoded frames kept: the five a frame is made from.
const HELD: usize = 2 * SIDE_FRAMES + 1;

/// One convolution of a stage and the batch norm folded into it.
struct Layer {
    /// Where PyTorch keeps it, inside `temp1` or `temp2`.
    path: &'static str,
    from: usize,
    to: usize,
    stride: usize,
    groups: usize,
    /// The batch norm after it. A layer with one is followed by a ReLU.
    norm: Option<&'static str>,
}

const fn layer(
    path: &'static str,
    from: usize,
    to: usize,
    stride: usize,
    groups: usize,
    norm: Option<&'static str>,
) -> Layer {
    Layer {
        path,
        from,
        to,
        stride,
        groups,
        norm,
    }
}

/// The convolutions of one stage, in the order it runs them.
const LAYERS: [Layer; 16] = [
    // Three frames, each with the noise level beside it, read apart.
    layer("inc.convblock.0", 12, 90, 1, 3, Some("inc.convblock.1")),
    layer("inc.convblock.3", 90, 32, 1, 1, Some("inc.convblock.4")),
    layer(
        "downc0.convblock.0",
        32,
        64,
        2,
        1,
        Some("downc0.convblock.1"),
    ),
    layer(
        "downc0.convblock.3.convblock.0",
        64,
        64,
        1,
        1,
        Some("downc0.convblock.3.convblock.1"),
    ),
    layer(
        "downc0.convblock.3.convblock.3",
        64,
        64,
        1,
        1,
        Some("downc0.convblock.3.convblock.4"),
    ),
    layer(
        "downc1.convblock.0",
        64,
        128,
        2,
        1,
        Some("downc1.convblock.1"),
    ),
    layer(
        "downc1.convblock.3.convblock.0",
        128,
        128,
        1,
        1,
        Some("downc1.convblock.3.convblock.1"),
    ),
    layer(
        "downc1.convblock.3.convblock.3",
        128,
        128,
        1,
        1,
        Some("downc1.convblock.3.convblock.4"),
    ),
    layer(
        "upc2.convblock.0.convblock.0",
        128,
        128,
        1,
        1,
        Some("upc2.convblock.0.convblock.1"),
    ),
    layer(
        "upc2.convblock.0.convblock.3",
        128,
        128,
        1,
        1,
        Some("upc2.convblock.0.convblock.4"),
    ),
    layer("upc2.convblock.1", 128, 256, 1, 1, None),
    layer(
        "upc1.convblock.0.convblock.0",
        64,
        64,
        1,
        1,
        Some("upc1.convblock.0.convblock.1"),
    ),
    layer(
        "upc1.convblock.0.convblock.3",
        64,
        64,
        1,
        1,
        Some("upc1.convblock.0.convblock.4"),
    ),
    layer("upc1.convblock.1", 64, 128, 1, 1, None),
    layer("outc.convblock.0", 32, 32, 1, 1, Some("outc.convblock.1")),
    layer("outc.convblock.3", 32, 3, 1, 1, None),
];

/// One stage: FastDVDnet's `DenBlock`, its batch norms folded into the
/// convolutions and its last subtraction into the last one.
struct Stage<B: Backend> {
    convs: Vec<B::Conv>,
}

impl<B: Backend> Stage<B> {
    /// Stage `name` (`temp1` or `temp2`) from `weights`.
    fn new(b: &mut B, weights: &dyn Source, name: &str) -> Result<Self, MlError> {
        let mut convs = Vec::with_capacity(LAYERS.len());
        for (i, layer) in LAYERS.iter().enumerate() {
            let shape = [layer.to, layer.from / layer.groups, 3, 3];
            let mut weight = get(weights, &format!("{name}.{}.weight", layer.path), &shape)?;
            let mut bias = vec![0.0_f32; layer.to];
            if let Some(norm) = layer.norm {
                let part = |what: &str| get(weights, &format!("{name}.{norm}.{what}"), &[layer.to]);
                let (gamma, beta) = (part("weight")?, part("bias")?);
                let (mean, var) = (part("running_mean")?, part("running_var")?);
                let each = weight.len() / layer.to;
                for (out, (weights, bias)) in weight.chunks_mut(each).zip(&mut bias).enumerate() {
                    let at = |values: &[f32], or: f32| values.get(out).copied().unwrap_or(or);
                    // PyTorch's batch norm epsilon.
                    let scale = at(&gamma, 1.0) / (at(&var, 1.0) + 1e-5).sqrt();
                    weights.iter_mut().for_each(|w| *w *= scale);
                    *bias = at(&beta, 0.0) - at(&mean, 0.0) * scale;
                }
            }
            // The stage ends in `middle - x`: the last convolution makes
            // `-x` and adds the middle frame as it stores.
            if i + 1 == LAYERS.len() {
                weight.iter_mut().for_each(|w| *w = -*w);
                bias.iter_mut().for_each(|v| *v = -*v);
            }
            let act = if layer.norm.is_some() {
                Act::Relu
            } else {
                Act::None
            };
            let spec =
                ConvSpec::square(layer.from, layer.to, 3, layer.stride, 1).grouped(layer.groups);
            convs.push(b.conv_weights(spec, &weight, Some(&bias), Post::act(act))?);
        }
        Ok(Self { convs })
    }

    /// Three `h` by `w` RGB frames and the noise level as a one-channel
    /// map, to the middle frame cleaned. `h` and `w` are multiples of
    /// [`GRID`].
    fn forward(
        &self,
        b: &mut B,
        frames: [&B::Tensor; 3],
        noise: &B::Tensor,
    ) -> Result<B::Tensor, MlError> {
        let [first, middle, last] = frames;
        let c = |b: &mut B, i: usize, x: &B::Tensor, residual: Option<&B::Tensor>| {
            let conv = self.convs.get(i).ok_or(MlError::Shape)?;
            b.conv(conv, x, residual)
        };
        let x = b.concat(&[first, noise, middle, noise, last, noise])?;
        let x = c(b, 0, &x, None)?;
        let x0 = c(b, 1, &x, None)?;
        let x = c(b, 2, &x0, None)?;
        let x = c(b, 3, &x, None)?;
        let x1 = c(b, 4, &x, None)?;
        let x = c(b, 5, &x1, None)?;
        let x = c(b, 6, &x, None)?;
        let x = c(b, 7, &x, None)?;
        let x = c(b, 8, &x, None)?;
        let x = c(b, 9, &x, None)?;
        let x = c(b, 10, &x, None)?;
        let x2 = shuffle(b, &x)?;
        let x = b.binary(Binary::Add, &x1, &x2)?;
        let x = c(b, 11, &x, None)?;
        let x = c(b, 12, &x, None)?;
        let x = c(b, 13, &x, None)?;
        let x1 = shuffle(b, &x)?;
        let x = b.binary(Binary::Add, &x0, &x1)?;
        let x = c(b, 14, &x, None)?;
        c(b, 15, &x, Some(middle))
    }
}

/// PyTorch's pixel shuffle by two, channels last: channel `4c + 2i + j`
/// of a pixel goes to channel `c` of the pixel `i` down and `j` across in
/// its 2 by 2 block.
fn shuffle<B: Backend>(b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    let c = s.c / 4;
    let big = Shape::new(s.n, s.h * 2, s.w * 2, c);
    b.permute(x, [s.n * s.h, s.w, c, 2, 2, 1], [0, 3, 1, 4, 2, 5], big)
}

/// `name` as the checkpoint names it: saved from a multi-GPU run, names
/// may start with `module.`.
fn get(weights: &dyn Source, name: &str, shape: &[usize]) -> Result<Vec<f32>, MlError> {
    weights
        .get(&format!("module.{name}"), shape)
        .or_else(|_| weights.get(name, shape))
        .map(<[f32]>::to_vec)
}

/// FastDVDnet: `temp1` and `temp2`, as PyTorch names them.
struct FastDvd<B: Backend> {
    temp1: Stage<B>,
    temp2: Stage<B>,
}

impl<B: Backend> FastDvd<B> {
    fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        Ok(Self {
            temp1: Stage::new(b, weights, "temp1")?,
            temp2: Stage::new(b, weights, "temp2")?,
        })
    }
}

/// The model built for one processor.
enum Net {
    Cpu(FastDvd<Cpu>),
    Gpu {
        gpu: Arc<Gpu>,
        half: Half,
        net: FastDvd<GpuGraph>,
    },
}

/// The denoise model, loaded on one processor.
pub struct Denoiser {
    net: Net,
    tile: u32,
}

impl Denoiser {
    /// Loads [`DENOISE_WEIGHTS`] from `weights`.
    pub fn load(weights: &Path, compute: Compute) -> Result<Self, VisionError> {
        let path = weights.join(DENOISE_WEIGHTS);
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

    /// The model from weights by name, built for `compute`: half
    /// precision on a GPU trusted with it, as burn ran it.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        Self::built(weights, Place::of(compute, Half::ALL)?)
    }

    fn built(weights: &dyn Source, place: Place) -> Result<Self, VisionError> {
        let net = match place {
            Place::Cpu => Net::Cpu(FastDvd::new(&mut Cpu, weights).map_err(model_error)?),
            Place::Gpu { gpu, half } => {
                let mut b = Place::graph(&gpu, half);
                let net = FastDvd::new(&mut b, weights).map_err(model_error)?;
                Net::Gpu { gpu, half, net }
            }
        };
        Ok(Self { net, tile: TILE })
    }

    /// Denoises a clip of `frames` frames, each `width` by `height`, at
    /// `noise`: from [`MIN_NOISE`] to [`MAX_NOISE`], the spread of the
    /// noise to take out in 8-bit steps.
    pub fn stream(
        &self,
        frames: usize,
        width: u32,
        height: u32,
        noise: f32,
    ) -> Result<DenoiseStream<'_>, VisionError> {
        if width == 0 || height == 0 || width > DENOISE_MAX_SIDE || height > DENOISE_MAX_SIDE {
            return Err(VisionError::Image {
                width,
                height,
                bytes: 0,
            });
        }
        if !(MIN_NOISE..=MAX_NOISE).contains(&noise) {
            return Err(VisionError::Model {
                message: format!(
                    "a noise level of {noise} is outside the {MIN_NOISE} to {MAX_NOISE} the model learned"
                ),
            });
        }
        if frames == 0 {
            return Err(VisionError::Model {
                message: "a clip with no frames has nothing to denoise".into(),
            });
        }
        let mut tiles = Vec::new();
        for top in (0..height).step_by(self.tile as usize) {
            for left in (0..width).step_by(self.tile as usize) {
                let own = Rect {
                    left,
                    top,
                    width: self.tile.min(width - left),
                    height: self.tile.min(height - top),
                };
                tiles.push(Tile::new(own, width, height));
            }
        }
        let runner = match &self.net {
            Net::Cpu(net) => Runner::Cpu(Run::new(Cpu, net, tiles.len())),
            Net::Gpu { gpu, half, net } => {
                Runner::Gpu(Run::new(Place::graph(gpu, *half), net, tiles.len()))
            }
        };
        Ok(DenoiseStream {
            frames,
            width,
            height,
            noise: noise / 255.0,
            next: 0,
            tiles,
            runner,
            held: VecDeque::with_capacity(HELD + 1),
        })
    }
}

/// The model on one backend and the first stage each tile keeps: of the
/// last three runs of frames, the ones the next frame is made from.
struct Run<'a, B: Backend> {
    b: B,
    net: &'a FastDvd<B>,
    first: Vec<VecDeque<B::Tensor>>,
}

impl<'a, B: Backend> Run<'a, B> {
    fn new(b: B, net: &'a FastDvd<B>, tiles: usize) -> Self {
        Self {
            b,
            net,
            first: (0..tiles).map(|_| VecDeque::with_capacity(4)).collect(),
        }
    }

    /// The first stage on `trio` in tile `at`, kept.
    fn first_stage(
        &mut self,
        at: usize,
        tile: &Tile,
        trio: &[Image<'_>; 3],
        noise: f32,
    ) -> Result<(), MlError> {
        let (w, h) = (tile.padded.0 as usize, tile.padded.1 as usize);
        let shape = Shape::image(h, w, 3);
        let b = &mut self.b;
        let [x, y, z] = [&trio[0], &trio[1], &trio[2]]
            .map(|image| b.tensor(&padded(image, tile.read, tile.padded), shape));
        let level = b.tensor(&vec![noise; w * h], Shape::image(h, w, 1))?;
        let cleaned = self.net.temp1.forward(b, [&x?, &y?, &z?], &level)?;
        let kept = self.first.get_mut(at).ok_or(MlError::Shape)?;
        kept.push_back(cleaned);
        if kept.len() > 3 {
            kept.pop_front();
        }
        Ok(())
    }

    /// The second stage on tile `at`'s last three first stages, read back
    /// channels last over its `keep`.
    fn second_stage(&mut self, at: usize, tile: &Tile, noise: f32) -> Result<Vec<f32>, MlError> {
        let keep = tile.keep;
        let (w, h) = (keep.width as usize, keep.height as usize);
        let b = &mut self.b;
        let kept = self.first.get(at).ok_or(MlError::Shape)?;
        let mut runs = kept
            .iter()
            .map(|run| b.crop(run, keep.top as usize, keep.left as usize, h, w));
        let (Some(x), Some(y), Some(z)) = (runs.next(), runs.next(), runs.next()) else {
            return Err(MlError::Shape);
        };
        let (x, y, z) = (x?, y?, z?);
        let level = b.tensor(&vec![noise; w * h], Shape::image(h, w, 1))?;
        let out = self.net.temp2.forward(b, [&x, &y, &z], &level)?;
        if b.shape(&out) != Shape::image(h, w, 3) {
            return Err(MlError::Shape);
        }
        b.read(&out)
    }
}

/// The stream's model, on the processor it was built for.
enum Runner<'a> {
    Cpu(Run<'a, Cpu>),
    Gpu(Run<'a, GpuGraph>),
}

/// Where one tile reads and keeps.
struct Tile {
    /// What it writes.
    own: Rect,
    /// What the first stage reads: `own` and twice the reach around it,
    /// inside the frame.
    read: Rect,
    /// `read` grown to the model's grid at the frame's right and bottom,
    /// by reflection, as FastDVDnet pads a frame.
    padded: (u32, u32),
    /// What the second stage reads, inside `padded`: `own` and the reach
    /// around it.
    keep: Rect,
}

impl Tile {
    fn new(own: Rect, width: u32, height: u32) -> Self {
        let read = own.grown(2 * REACH, width, height);
        let padded = (
            read.width.next_multiple_of(GRID),
            read.height.next_multiple_of(GRID),
        );
        // A side at the frame's edge keeps all it has, padding too; a side
        // inside the frame keeps the reach around `own`, which the first
        // stage got right since it read twice that.
        let keep_side = |own_start: u32, own_len: u32, read_start: u32, frame: u32, padded: u32| {
            let start = (own_start - read_start).saturating_sub(REACH);
            let end = if read_start + padded >= frame {
                padded
            } else {
                own_start + own_len + REACH - read_start
            };
            (start, end - start)
        };
        let (left, kept_w) = keep_side(own.left, own.width, read.left, width, padded.0);
        let (top, kept_h) = keep_side(own.top, own.height, read.top, height, padded.1);
        Self {
            own,
            read,
            padded,
            keep: Rect {
                left,
                top,
                width: kept_w,
                height: kept_h,
            },
        }
    }
}

/// A clip being denoised, frame by frame in order.
pub struct DenoiseStream<'a> {
    frames: usize,
    width: u32,
    height: u32,
    /// From 0 to 1, as the model reads it.
    noise: f32,
    next: usize,
    tiles: Vec<Tile>,
    runner: Runner<'a>,
    /// Decoded frames by their place in the clip, RGB.
    held: VecDeque<(usize, Vec<u8>)>,
}

impl DenoiseStream<'_> {
    /// How many frames the clip has.
    #[must_use]
    pub fn len(&self) -> usize {
        self.frames
    }

    /// Whether it has none; never, as a stream is refused without frames.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames == 0
    }

    /// The next frame denoised, as RGB, or `None` after the last. `source`
    /// gives frame `k` of the clip as RGB; it is asked for each frame about
    /// once, in order, with a few asked again near the clip's ends.
    pub fn next(
        &mut self,
        source: &mut dyn FnMut(usize) -> Result<Vec<u8>, VisionError>,
    ) -> Result<Option<Vec<u8>>, VisionError> {
        let t = self.next;
        if t >= self.frames {
            return Ok(None);
        }
        // Output `t` is made from the first stage of runs `t`, `t + 1` and
        // `t + 2`; the first frame makes all three, the others one.
        let runs = if t == 0 { 0..3 } else { t + 2..t + 3 };
        for run in runs {
            self.first_stage(run, source)?;
        }
        let mut out = vec![0_u8; self.width as usize * self.height as usize * 3];
        for (at, tile) in self.tiles.iter().enumerate() {
            let values = match &mut self.runner {
                Runner::Cpu(run) => run.second_stage(at, tile, self.noise),
                Runner::Gpu(run) => run.second_stage(at, tile, self.noise),
            }
            .map_err(model_error)?;
            write_own(tile, &values, &mut out, self.width);
        }
        self.next += 1;
        Ok(Some(out))
    }

    /// Frame `k` of the window the clip is read through: the clip with two
    /// frames mirrored onto each end, as FastDVDnet reads it.
    fn window(&self, k: usize) -> usize {
        let last = self.frames.saturating_sub(1);
        let at = k.abs_diff(SIDE_FRAMES);
        let at = if k >= SIDE_FRAMES && at > last {
            (2 * last).saturating_sub(at)
        } else {
            at
        };
        at.min(last)
    }

    /// Runs the first stage on window frames `run` to `run + 2` in each tile.
    fn first_stage(
        &mut self,
        run: usize,
        source: &mut dyn FnMut(usize) -> Result<Vec<u8>, VisionError>,
    ) -> Result<(), VisionError> {
        let wanted = [self.window(run), self.window(run + 1), self.window(run + 2)];
        let bytes = self.width as usize * self.height as usize * 3;
        for index in wanted {
            if self.held.iter().any(|(k, _)| *k == index) {
                continue;
            }
            let rgb = source(index)?;
            if rgb.len() != bytes {
                return Err(VisionError::Image {
                    width: self.width,
                    height: self.height,
                    bytes: rgb.len(),
                });
            }
            self.held.push_back((index, rgb));
            while self.held.len() > HELD {
                let Some(old) = self.held.iter().position(|(k, _)| !wanted.contains(k)) else {
                    break;
                };
                self.held.remove(old);
            }
        }
        let frame = |index: usize| {
            self.held
                .iter()
                .find(|(k, _)| *k == index)
                .map(|(_, rgb)| Image {
                    width: self.width,
                    height: self.height,
                    rgb,
                })
                .ok_or_else(|| VisionError::Model {
                    message: format!("frame {index} was not held"),
                })
        };
        let [a, b, c] = wanted;
        let trio = [frame(a)?, frame(b)?, frame(c)?];
        for (at, tile) in self.tiles.iter().enumerate() {
            match &mut self.runner {
                Runner::Cpu(run) => run.first_stage(at, tile, &trio, self.noise),
                Runner::Gpu(run) => run.first_stage(at, tile, &trio, self.noise),
            }
            .map_err(model_error)?;
        }
        Ok(())
    }
}

/// Writes the `own` part of a tile's second stage, `values` channels last
/// over its `keep`, into `out`, a frame `out_w` wide.
fn write_own(tile: &Tile, values: &[f32], out: &mut [u8], out_w: u32) {
    let keep = tile.keep;
    let skip_x = (tile.own.left - tile.read.left - keep.left) as usize;
    let skip_y = (tile.own.top - tile.read.top - keep.top) as usize;
    let count = tile.own.width as usize * 3;
    for y in 0..tile.own.height as usize {
        let from_row = ((skip_y + y) * keep.width as usize + skip_x) * 3;
        let to_row = ((tile.own.top as usize + y) * out_w as usize + tile.own.left as usize) * 3;
        if let (Some(from), Some(to)) = (
            values.get(from_row..from_row + count),
            out.get_mut(to_row..to_row + count),
        ) {
            for (byte, value) in to.iter_mut().zip(from) {
                *byte = to_byte(*value);
            }
        }
    }
}

/// The pixels of `rect` from 0 to 1, channels last, grown to `padded` by
/// mirroring the frame's last rows and columns, as PyTorch's reflect pad.
fn padded(image: &Image<'_>, rect: Rect, padded: (u32, u32)) -> Vec<f32> {
    let (pw, ph) = (padded.0 as usize, padded.1 as usize);
    let (w, h) = (image.width as usize, image.height as usize);
    let mirror = |at: usize, len: usize| {
        if at < len {
            at
        } else {
            (2 * (len - 1)).saturating_sub(at)
        }
    };
    let mut values = Vec::with_capacity(pw * ph * 3);
    for y in 0..ph {
        let sy = mirror(rect.top as usize + y, h);
        for x in 0..pw {
            let sx = mirror(rect.left as usize + x, w);
            for channel in 0..3 {
                let byte = image
                    .rgb
                    .get((sy * w + sx) * 3 + channel)
                    .copied()
                    .unwrap_or(0);
                values.push(f32::from(byte) / 255.0);
            }
        }
    }
    values
}

#[cfg(test)]
mod tests;
