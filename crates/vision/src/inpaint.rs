//! Filling a hole in a picture: LaMa (big-lama, Samsung AI Center;
//! code and weights Apache-2.0) on cutlass-ml, AI remove's fill.
//!
//! The network is in [`crate::lama`]. Around it, [`Inpainter::fill`]:
//! a crop around the hole (its box plus [`MARGIN`] a side, at least
//! [`INPAINT_SIDE`], cut to the picture), scaled so its longer side is at
//! most [`INPAINT_SIDE`] and each side a multiple of eight, the picture
//! zeroed in the hole beside the hole itself; the answer scaled back and
//! blended in through the mask, grown by a pixel and softened.
//!
//! The authors publish the weights inside `big-lama.zip`, a training
//! checkpoint with the discriminator and more. [`prepare_inpaint`] reads
//! the generator out of it, with nothing in the checkpoint run, and keeps
//! only that as [`INPAINT_WEIGHTS`].

use std::path::Path;
use std::sync::Arc;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Backend, Cpu, Shape};
use cutlass_ml::weights::Weights;
use cutlass_ml_gpu::{Gpu, GpuGraph};

use crate::device::Compute;
use crate::engine::{Half, Place, Source, model_error};
use crate::lama::{LAMA_MULTIPLE, Lama};
use crate::{Image, VisionError};

/// The weights file in the model's folder: LaMa's generator alone.
pub const INPAINT_WEIGHTS: &str = "big_lama.safetensors";

/// What the authors publish, which [`prepare_inpaint`] reads.
pub const INPAINT_SOURCE: &str = "big-lama.zip";

/// The checkpoint inside [`INPAINT_SOURCE`].
const CHECKPOINT: &str = "big-lama/models/best.ckpt";

/// The most a crop's longer side is scaled to for the network.
pub const INPAINT_SIDE: usize = 512;

/// The largest side of a picture [`Inpainter::fill`] takes.
pub const INPAINT_MAX_SIDE: u32 = 8192;

/// Pixels kept around the hole on every side of the crop.
const MARGIN: usize = 128;

/// The largest file [`prepare_inpaint`] inflates: the checkpoint is 410 MB.
const CHECKPOINT_LIMIT: usize = 1 << 30;

enum Net {
    Cpu(Box<Lama<Cpu>>),
    Gpu {
        gpu: Arc<Gpu>,
        /// Whether its convolutions sum in half precision.
        half: Half,
        net: Box<Lama<GpuGraph>>,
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

    /// The model from weights by name, built for `compute`: on the GPU its
    /// convolutions sum in half precision where the GPU is trusted with it,
    /// about a third of a colour step off on big-lama's test picture.
    pub(crate) fn from(weights: &dyn Source, compute: Compute) -> Result<Self, VisionError> {
        let net = match Place::of(compute, Half::MULTIPLY)? {
            Place::Cpu => Net::Cpu(Box::new(Lama::new(&mut Cpu, weights).map_err(model_error)?)),
            Place::Gpu { gpu, half } => {
                let mut b = Place::graph(&gpu, half);
                let net = Lama::new(&mut b, weights).map_err(model_error)?;
                b.flush();
                Net::Gpu {
                    gpu,
                    half,
                    net: Box::new(net),
                }
            }
        };
        Ok(Self { net })
    }

    /// The network on one input `h` by `w` by 4, channels last (each side
    /// a multiple of eight): `h` by `w` by 3, 0 to 1.
    pub(crate) fn run(&self, input: &[f32], h: usize, w: usize) -> Result<Vec<f32>, MlError> {
        let shape = Shape::image(h, w, 4);
        match &self.net {
            Net::Cpu(net) => {
                let b = &mut Cpu;
                let x = b.tensor(input, shape)?;
                let y = net.forward(b, &x)?;
                b.read(&y)
            }
            Net::Gpu { gpu, half, net } => {
                let b = &mut Place::graph(gpu, *half);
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
        let (nw, nh) = network_size(crop);
        let input = model_input(image, hole, w, crop, (nw, nh));
        let output = self.run(&input, nh, nw).map_err(model_error)?;
        let filled = scaled_back(&output, (nw, nh), crop);
        let mut rgb = image.rgb.to_vec();
        blend(&mut rgb, &filled, hole, w, crop);
        Ok(rgb)
    }
}

/// Reads LaMa's generator out of `zip` (the authors' [`INPAINT_SOURCE`]),
/// with nothing in its checkpoint run, and writes it as
/// [`INPAINT_WEIGHTS`] in `folder`; then removes `zip`.
pub fn prepare_inpaint(zip: &Path, folder: &Path) -> Result<(), VisionError> {
    let refused = |message: &str| VisionError::Weights {
        path: zip.to_path_buf(),
        message: message.to_owned(),
    };
    let bytes = std::fs::read(zip).map_err(|error| refused(&error.to_string()))?;
    let checkpoint = zip_entry(&bytes, CHECKPOINT, CHECKPOINT_LIMIT)
        .ok_or_else(|| refused("no readable checkpoint inside"))?;
    drop(bytes);
    let weights = Weights::parse(&checkpoint)
        .map_err(|error| refused(&error.to_string()))?
        .under("state_dict.generator");
    drop(checkpoint);
    // Built once on the CPU, so a file the network cannot use is refused
    // here and not at the first fill.
    Lama::new(&mut Cpu, &weights).map_err(|error| refused(&error.to_string()))?;
    let out = folder.join(INPAINT_WEIGHTS);
    let part = folder.join(format!("{INPAINT_WEIGHTS}.part"));
    std::fs::write(&part, weights.to_safetensors()).map_err(|error| refused(&error.to_string()))?;
    std::fs::rename(&part, &out).map_err(|error| refused(&error.to_string()))?;
    let _ = std::fs::remove_file(zip);
    Ok(())
}

/// The entry `name` of the zip in `bytes`, stored or deflated, at most
/// `limit` bytes: found through the central directory.
pub(crate) fn zip_entry(bytes: &[u8], name: &str, limit: usize) -> Option<Vec<u8>> {
    let u16_at = |at: usize| -> Option<usize> {
        Some(usize::from(u16::from_le_bytes(
            bytes.get(at..at + 2)?.try_into().ok()?,
        )))
    };
    let u32_at = |at: usize| -> Option<usize> {
        usize::try_from(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?)).ok()
    };
    // The end of the central directory: 22 bytes and a comment of at most
    // 64 KiB, at the end.
    let earliest = bytes.len().saturating_sub(22 + 0xffff);
    let end = (earliest..=bytes.len().checked_sub(22)?)
        .rev()
        .find(|at| bytes[*at..*at + 4] == [0x50, 0x4b, 0x05, 0x06])?;
    let (count, mut at) = (u16_at(end + 10)?, u32_at(end + 16)?);
    for _ in 0..count {
        if bytes.get(at..at + 4)? != [0x50, 0x4b, 0x01, 0x02] {
            return None;
        }
        let method = u16_at(at + 10)?;
        let (packed, size) = (u32_at(at + 20)?, u32_at(at + 24)?);
        let (name_len, extra, comment) = (u16_at(at + 28)?, u16_at(at + 30)?, u16_at(at + 32)?);
        let local = u32_at(at + 42)?;
        let entry = bytes.get(at + 46..at + 46 + name_len)?;
        if entry == name.as_bytes() {
            if size > limit || bytes.get(local..local + 4)? != [0x50, 0x4b, 0x03, 0x04] {
                return None;
            }
            let data = local + 30 + u16_at(local + 26)? + u16_at(local + 28)?;
            let data = bytes.get(data..data.checked_add(packed)?)?;
            let out = match method {
                0 => data.to_vec(),
                8 => cutlass_png::inflate_raw(data, size)?,
                _ => return None,
            };
            return (out.len() == size).then_some(out);
        }
        at += 46 + name_len + extra + comment;
    }
    None
}

/// The network's width and height for `crop`: its longer side at most
/// [`INPAINT_SIDE`], each side a multiple of [`LAMA_MULTIPLE`].
fn network_size(crop: Crop) -> (usize, usize) {
    let longer = crop.side_w.max(crop.side_h);
    let scale = (INPAINT_SIDE as f64 / longer as f64).min(1.0);
    let side = |v: usize| {
        let scaled = (v as f64 * scale / LAMA_MULTIPLE as f64).round() as usize;
        scaled.max(1) * LAMA_MULTIPLE
    };
    (side(crop.side_w), side(crop.side_h))
}

/// The crop scaled to `nw` by `nh` for the network: the picture 0 to 1,
/// zeroed in the hole, then the hole (1 in it).
fn model_input(
    image: &Image<'_>,
    hole: &[u8],
    w: usize,
    crop: Crop,
    (nw, nh): (usize, usize),
) -> Vec<f32> {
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
        nw,
        nh,
    );
    let mut input = vec![0.0_f32; nw * nh * 4];
    for (at, pixel) in input.chunks_mut(4).enumerate() {
        let (x, y) = (at % nw, at / nw);
        // Nearest for the hole, so it stays a hole.
        let sx = crop.left + (x * crop.side_w) / nw;
        let sy = crop.top + (y * crop.side_h) / nh;
        let gone = hole[sy * w + sx] >= 128;
        if !gone {
            for c in 0..3 {
                pixel[c] = f32::from(scaled[at * 3 + c]) / 255.0;
            }
        }
        pixel[3] = if gone { 1.0 } else { 0.0 };
    }
    input
}

/// The network's picture (0 to 1, `nw` by `nh`) as bytes at the crop's
/// size.
fn scaled_back(output: &[f32], (nw, nh): (usize, usize), crop: Crop) -> Vec<u8> {
    let bytes: Vec<u8> = output
        .iter()
        .map(|v| (v * 255.0).clamp(0.0, 255.0).round() as u8)
        .collect();
    if (nw, nh) == (crop.side_w, crop.side_h) {
        return bytes;
    }
    crate::matte_net::triangle(
        &Image {
            width: nw as u32,
            height: nh as u32,
            rgb: &bytes,
        },
        crop.side_w,
        crop.side_h,
    )
}

/// The part of the picture the network sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Crop {
    pub left: usize,
    pub top: usize,
    pub side_w: usize,
    pub side_h: usize,
}

/// The crop: a square around the hole's box, its larger side plus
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

/// The filled crop blended into `rgb` through the kept mask grown by a
/// pixel (a 3x3 maximum) and softened by a 5x5 Gaussian of sigma 1, so
/// the fill's edge does not show.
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
