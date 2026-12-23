//! HEIC photos: HEVC tiles decoded and joined into one upright picture.
//!
//! The packet is the whole file. [`cutlass_still::heif::read`] finds the
//! primary picture: one HEVC picture, or a grid of them, as a phone writes
//! a photo (a 12 megapixel photo is 48 tiles of 512 by 512). Each tile is
//! decoded on its own by the Rust HEVC decoder, the tiles are joined into
//! one Y′CbCr picture cut to the grid's output size, that picture is made
//! into RGB with the matrix and range the file names, and the file's crop,
//! turn and mirror are applied in its order.
//!
//! The RGB is not colour managed: the samples keep the file's primaries and
//! transfer, as a JPEG's do, and the ICC profile rides along on the image.
//! Alpha planes, depth maps and HDR gain maps are other items; they are not
//! read, so a photo shows as its standard dynamic range picture.

#![forbid(unsafe_code)]

use std::sync::Mutex;

use cutlass_decode::VideoDecoder;
use cutlass_decode::orient::{Orientation, upright};
use cutlass_decode::{
    BitDepth, CodecError, CodecId, CodecParams, ColorMatrix, ColorRange, ColorType, DecodeFactory,
    Decoder, Output, Packet, PixelFormat, StillImage, StillOutput,
};
use cutlass_hevc::HevcDecoder;
use cutlass_still::heif::{HeifImage, Nclx, Transform};

/// The most pixels of a photo, as for the other still pictures: each one
/// costs some ten bytes while the photo is made.
const MAX_PIXELS: u64 = 67_108_864;

/// The most samples of all tiles together, before they are cut to the
/// photo: half as many again as its own, for the tiles its edges cut.
const MAX_TILE_SAMPLES: u64 = MAX_PIXELS / 2 * 3;

#[cfg(test)]
mod tests;

/// Register this crate as the HEIC photo decoder.
pub fn register_decoders(factory: &mut DecodeFactory) {
    factory.register(CodecId::Heic, open_decoder);
}

fn open_decoder(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(HeicDecoder::open(params)?))
}

/// HEIC photo decoder. One packet, the whole file, is one picture.
pub struct HeicDecoder;

impl HeicDecoder {
    pub fn open(params: &CodecParams) -> Result<Self, CodecError> {
        if params.codec != CodecId::Heic {
            return Err(CodecError::Unsupported { what: "heic" });
        }
        Ok(Self)
    }
}

impl Decoder for HeicDecoder {
    fn codec(&self) -> CodecId {
        CodecId::Heic
    }

    fn push(&mut self, _packet: &Packet) -> Result<Vec<Output>, CodecError> {
        Err(CodecError::InvalidApi {
            what: "heic produces a picture",
        })
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}

    fn decode_picture(&mut self, packet: &Packet) -> Result<Vec<StillOutput>, CodecError> {
        if packet.data.is_empty() {
            return Err(CodecError::InvalidApi {
                what: "empty packet",
            });
        }
        let image = decode_heic(&packet.data)?;
        Ok(vec![StillOutput {
            image,
            pts: packet.pts,
            duration: packet.duration,
            timescale: packet.timescale,
        }])
    }
}

/// Decode the primary picture of the HEIC `file`, upright, as RGB.
pub fn decode_heic(file: &[u8]) -> Result<StillImage, CodecError> {
    let layout = cutlass_still::heif::read(file).map_err(|_| CodecError::Malformed {
        at_bit: 0,
        what: "heif layout",
    })?;
    if u64::from(layout.coded_width) * u64::from(layout.coded_height) > MAX_PIXELS {
        return Err(CodecError::Limit {
            what: "heif picture size",
        });
    }
    let tiles = decode_tiles(file, &layout)?;
    let joined = join(&layout, &tiles)?;
    drop(tiles);
    let (mut width, mut height, depth, mut samples) = to_rgb(&joined, layout.color)?;
    drop(joined);
    for transform in &layout.transforms {
        (width, height, samples) = apply(*transform, width, height, samples)?;
    }
    if (width, height) != (layout.width, layout.height) {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "heif picture size",
        });
    }
    let mut image = StillImage::from_samples(width, height, ColorType::Rgb, depth, samples);
    if !layout.icc.is_empty() {
        // An image's profile has a name, as a PNG `iCCP` does; HEIF names none.
        image.icc_name = b"ICC Profile".to_vec();
        image.icc_profile = layout.icc;
    }
    image.checked().map_err(|_| CodecError::Malformed {
        at_bit: 0,
        what: "picture",
    })
}

/// One decoded tile: its planes packed one after another, Y then Cb then
/// Cr, one byte a sample at 8 bits and two little-endian bytes deeper.
#[derive(Clone)]
struct Tile {
    width: u32,
    height: u32,
    format: PixelFormat,
    bytes: Vec<u8>,
    range: ColorRange,
    matrix: ColorMatrix,
}

/// Every tile decoded, in the layout's order. Tiles are shared out over
/// the machine's cores, one single-threaded decoder each. They are all
/// kept until they are joined, and many may name the same bytes of the
/// file, so each may only be as large as its share of
/// [`MAX_TILE_SAMPLES`]: a larger one is refused from its headers.
fn decode_tiles(file: &[u8], layout: &HeifImage) -> Result<Vec<Tile>, CodecError> {
    let count = layout.tiles.len();
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, count.max(1));
    let next = Mutex::new(0_usize);
    let done: Mutex<Vec<Option<Tile>>> = Mutex::new(vec![None; count]);
    let failed: Mutex<Option<CodecError>> = Mutex::new(None);
    let work = || {
        let result = (|| -> Result<(), CodecError> {
            let mut params = CodecParams::video(CodecId::Hevc, 0, 0);
            params.extra.clone_from(&layout.config);
            let mut decoder = HevcDecoder::open_with_threads(&params, 1)?;
            decoder.set_packet_limit(MAX_TILE_SAMPLES / count.max(1) as u64);
            loop {
                let index = {
                    let mut next = next.lock().map_err(|_| CodecError::Cancelled)?;
                    if *next >= count || failed.lock().map_or(true, |failed| failed.is_some()) {
                        return Ok(());
                    }
                    *next += 1;
                    *next - 1
                };
                let frame = decode_tile(&mut decoder, file, layout, index)?;
                let mut done = done.lock().map_err(|_| CodecError::Cancelled)?;
                if let Some(slot) = done.get_mut(index) {
                    *slot = Some(frame);
                }
            }
        })();
        if let Err(error) = result
            && let Ok(mut failed) = failed.lock()
        {
            failed.get_or_insert(error);
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..workers {
            scope.spawn(work);
        }
        work();
    });
    if let Some(error) = failed.into_inner().map_err(|_| CodecError::Cancelled)? {
        return Err(error);
    }
    done.into_inner()
        .map_err(|_| CodecError::Cancelled)?
        .into_iter()
        .map(|frame| {
            frame.ok_or(CodecError::Malformed {
                at_bit: 0,
                what: "heif tile gave no picture",
            })
        })
        .collect()
}

fn decode_tile(
    decoder: &mut HevcDecoder,
    file: &[u8],
    layout: &HeifImage,
    index: usize,
) -> Result<Tile, CodecError> {
    let bytes = layout.tile(file, index).ok_or(CodecError::Truncated {
        at_bit: 0,
        what: "heif tile",
    })?;
    VideoDecoder::reset(decoder);
    let mut out = decoder.push_pictures(&Packet::video(bytes, 0, 1, 1, true))?;
    if out.is_empty() {
        out = decoder.drain_pictures()?;
    }
    let picture = out
        .into_iter()
        .next()
        .ok_or(CodecError::Malformed {
            at_bit: 0,
            what: "heif tile gave no picture",
        })?
        .picture;
    let info = picture.info();
    let bytes = picture.into_cpu().ok_or(CodecError::Unsupported {
        what: "heif tile on a device",
    })?;
    Ok(Tile {
        width: info.width,
        height: info.height,
        format: info.pixel,
        bytes,
        range: info.range,
        matrix: info.matrix,
    })
}

/// Bits per sample and chroma subsampling across and down of a decoded
/// picture. Monochrome has no chroma planes.
struct Shape {
    bits: u32,
    across: u32,
    down: u32,
    mono: bool,
}

fn shape(format: PixelFormat) -> Result<Shape, CodecError> {
    let (bits, across, down, mono) = match format {
        PixelFormat::Yuv420p => (8, 2, 2, false),
        PixelFormat::Yuv422p => (8, 2, 1, false),
        PixelFormat::Yuv440p => (8, 1, 2, false),
        PixelFormat::Yuv444p => (8, 1, 1, false),
        PixelFormat::Yuv420p10 => (10, 2, 2, false),
        PixelFormat::Yuv422p10 => (10, 2, 1, false),
        PixelFormat::Yuv440p10 => (10, 1, 2, false),
        PixelFormat::Yuv444p10 => (10, 1, 1, false),
        PixelFormat::Yuv420p12 => (12, 2, 2, false),
        PixelFormat::Yuv422p12 => (12, 2, 1, false),
        PixelFormat::Yuv440p12 => (12, 1, 2, false),
        PixelFormat::Yuv444p12 => (12, 1, 1, false),
        PixelFormat::Gray8 => (8, 1, 1, true),
        PixelFormat::Gray10 => (10, 1, 1, true),
        _ => {
            return Err(CodecError::Unsupported {
                what: "heif tile pixel format",
            });
        }
    };
    Ok(Shape {
        bits,
        across,
        down,
        mono,
    })
}

/// The tiles joined into one Y′CbCr picture of the layout's coded size.
struct Joined {
    width: u32,
    height: u32,
    bits: u32,
    across: u32,
    down: u32,
    /// Luma, then the two chroma planes (empty for monochrome), one `u16`
    /// a sample.
    planes: [Vec<u16>; 3],
    /// Width of each chroma row.
    chroma_width: u32,
    range: ColorRange,
    matrix: ColorMatrix,
}

fn join(layout: &HeifImage, tiles: &[Tile]) -> Result<Joined, CodecError> {
    let first = tiles.first().ok_or(CodecError::Malformed {
        at_bit: 0,
        what: "heif has no tiles",
    })?;
    let Shape {
        bits,
        across,
        down,
        mono,
    } = shape(first.format)?;
    let (tile_width, tile_height) = (first.width, first.height);
    if u64::from(tile_width) * u64::from(layout.columns) < u64::from(layout.coded_width)
        || u64::from(tile_height) * u64::from(layout.rows) < u64::from(layout.coded_height)
    {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "heif tiles do not cover the picture",
        });
    }
    let (width, height) = (layout.coded_width, layout.coded_height);
    let chroma_width = width.div_ceil(across);
    let chroma_height = height.div_ceil(down);
    let luma_len = len(width, height)?;
    let chroma_len = if mono {
        0
    } else {
        len(chroma_width, chroma_height)?
    };
    let mut planes = [
        vec![0_u16; luma_len],
        vec![0_u16; chroma_len],
        vec![0_u16; chroma_len],
    ];
    let bytes = if bits > 8 { 2 } else { 1 };
    for (index, tile) in tiles.iter().enumerate() {
        if tile.format != first.format || (tile.width, tile.height) != (tile_width, tile_height) {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "heif tiles differ",
            });
        }
        let index = u32::try_from(index).map_err(|_| CodecError::Limit { what: "heif tiles" })?;
        let left = (index % layout.columns) * tile_width;
        let top = (index / layout.columns) * tile_height;
        let tile_chroma = (tile_width.div_ceil(across), tile_height.div_ceil(down));
        let sizes = [(tile_width, tile_height), tile_chroma, tile_chroma];
        let count = if mono { 1 } else { 3 };
        let mut offset = 0_usize;
        for (which, plane) in planes.iter_mut().enumerate().take(count) {
            let (source_width, source_height) = sizes[which];
            let (scale_x, scale_y, row_width, rows) = if which == 0 {
                (1, 1, width, height)
            } else {
                (across, down, chroma_width, chroma_height)
            };
            let source_stride = usize::try_from(source_width).unwrap_or(usize::MAX) * bytes;
            let source_start = offset;
            offset += source_stride * usize::try_from(source_height).unwrap_or(usize::MAX);
            let x0 = left / scale_x;
            let y0 = top / scale_y;
            let copy_width = source_width.min(row_width.saturating_sub(x0));
            let copy_rows = source_height.min(rows.saturating_sub(y0));
            for row in 0..copy_rows {
                let from =
                    source_start + usize::try_from(row).unwrap_or(usize::MAX) * source_stride;
                let to =
                    usize::try_from(u64::from(y0 + row) * u64::from(row_width) + u64::from(x0))
                        .unwrap_or(usize::MAX);
                let wanted = usize::try_from(copy_width).unwrap_or(usize::MAX);
                let source_row =
                    tile.bytes
                        .get(from..from + wanted * bytes)
                        .ok_or(CodecError::Truncated {
                            at_bit: 0,
                            what: "heif tile plane",
                        })?;
                let target = plane
                    .get_mut(to..to + wanted)
                    .ok_or(CodecError::Limit { what: "heif plane" })?;
                if bytes == 1 {
                    for (out, &sample) in target.iter_mut().zip(source_row) {
                        *out = u16::from(sample);
                    }
                } else {
                    for (out, pair) in target.iter_mut().zip(source_row.as_chunks::<2>().0) {
                        *out = u16::from_le_bytes(*pair);
                    }
                }
            }
        }
    }
    Ok(Joined {
        width,
        height,
        bits,
        across,
        down,
        planes,
        chroma_width,
        range: first.range,
        matrix: first.matrix,
    })
}

fn len(width: u32, height: u32) -> Result<usize, CodecError> {
    usize::try_from(u64::from(width) * u64::from(height))
        .map_err(|_| CodecError::Limit { what: "heif plane" })
}

/// Luma and blue and red weights of a Y′CbCr matrix, or `None` for the
/// identity matrix (G, B, R stored as Y, Cb, Cr).
fn weights(matrix: ColorMatrix, nclx: Option<Nclx>) -> Option<(f32, f32)> {
    let code = nclx.map(|nclx| nclx.matrix);
    match code {
        Some(0) => None,
        Some(1) => Some((0.2126, 0.0722)),
        Some(9 | 10) => Some((0.2627, 0.0593)),
        Some(5 | 6) => Some((0.299, 0.114)),
        _ => match matrix {
            ColorMatrix::Identity => None,
            ColorMatrix::Bt709 => Some((0.2126, 0.0722)),
            ColorMatrix::Bt2020 => Some((0.2627, 0.0593)),
            // BT.601 is what a HEIF reader assumes when nothing else is
            // named, and the closest for the rest.
            _ => Some((0.299, 0.114)),
        },
    }
}

/// The joined picture as packed RGB: 8-bit samples for an 8-bit picture,
/// 16-bit for a deeper one.
fn to_rgb(
    joined: &Joined,
    nclx: Option<Nclx>,
) -> Result<(u32, u32, BitDepth, Vec<u16>), CodecError> {
    let full = match nclx {
        Some(nclx) => nclx.full_range,
        None => joined.range == ColorRange::Full,
    };
    let weights = weights(joined.matrix, nclx);
    let most = ((1_u32 << joined.bits) - 1) as f32;
    let middle = (1_u32 << (joined.bits - 1)) as f32;
    let scale = (1_u32 << (joined.bits - 8)) as f32;
    let (luma_floor, luma_span, chroma_span) = if full {
        (0.0, most, most)
    } else {
        (16.0 * scale, 219.0 * scale, 224.0 * scale)
    };
    let (depth, out_most) = if joined.bits > 8 {
        (BitDepth::Sixteen, 65_535.0_f32)
    } else {
        (BitDepth::Eight, 255.0_f32)
    };
    let width = usize::try_from(joined.width).unwrap_or(usize::MAX);
    let height = usize::try_from(joined.height).unwrap_or(usize::MAX);
    let chroma_width = usize::try_from(joined.chroma_width).unwrap_or(usize::MAX);
    let mono = joined.planes[1].is_empty();
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(len(joined.width, joined.height)?.saturating_mul(3))
        .map_err(|_| CodecError::Limit { what: "heif size" })?;
    let across = usize::try_from(joined.across).unwrap_or(1);
    let down = usize::try_from(joined.down).unwrap_or(1);
    let chroma_rows = height.div_ceil(down);
    // Chroma sits on the even luma columns (co-sited across, the HEVC
    // default) and half way between luma rows down: bilinear between the
    // two nearest chroma samples each way.
    let column_taps: Vec<(usize, usize, f32)> = (0..width)
        .map(|x| taps(x, across, chroma_width, false))
        .collect();
    for y in 0..height {
        let (row_a, row_b, row_t) = taps(y, down, chroma_rows, true);
        let luma = &joined.planes[0][y * width..(y + 1) * width];
        for (x, &sample) in luma.iter().enumerate() {
            let y_value = (f32::from(sample) - luma_floor) / luma_span;
            let rgb_value = if mono {
                [y_value; 3]
            } else {
                let (col_a, col_b, col_t) = column_taps[x];
                let chroma = |plane: &[u16]| -> f32 {
                    let at = |row: usize, col: usize| f32::from(plane[row * chroma_width + col]);
                    let top = at(row_a, col_a) * (1.0 - col_t) + at(row_a, col_b) * col_t;
                    let bottom = at(row_b, col_a) * (1.0 - col_t) + at(row_b, col_b) * col_t;
                    let value = top * (1.0 - row_t) + bottom * row_t;
                    (value - middle) / chroma_span
                };
                let blue = chroma(&joined.planes[1]);
                let red = chroma(&joined.planes[2]);
                match weights {
                    None => [red + 0.5, y_value, blue + 0.5],
                    Some((kr, kb)) => {
                        let kg = 1.0 - kr - kb;
                        let r = y_value + 2.0 * (1.0 - kr) * red;
                        let b = y_value + 2.0 * (1.0 - kb) * blue;
                        let g = (y_value - kr * r - kb * b) / kg;
                        [r, g, b]
                    }
                }
            };
            for value in rgb_value {
                // Clamped to 0..=out_most, so the cast keeps the value.
                rgb.push((value * out_most).round().clamp(0.0, out_most) as u16);
            }
        }
    }
    Ok((joined.width, joined.height, depth, rgb))
}

/// The two chroma samples output sample `at` lies between, and how far
/// toward the second it is. `centred` sites chroma half way between luma
/// samples; otherwise it sits on every `step`th luma sample.
fn taps(at: usize, step: usize, count: usize, centred: bool) -> (usize, usize, f32) {
    let last = count.saturating_sub(1);
    if step <= 1 {
        let at = at.min(last);
        return (at, at, 0.0);
    }
    let step_f = step as f32;
    let position = if centred {
        (at as f32 + 0.5) / step_f - 0.5
    } else {
        at as f32 / step_f
    };
    if position <= 0.0 {
        return (0, 0, 0.0);
    }
    let low = position.floor();
    // Non-negative and below `count`, so the casts keep the value.
    let first = (low as usize).min(last);
    let second = (first + 1).min(last);
    (first, second, position - low)
}

/// One transform applied to packed RGB.
fn apply(
    transform: Transform,
    width: u32,
    height: u32,
    samples: Vec<u16>,
) -> Result<(u32, u32, Vec<u16>), CodecError> {
    let orientation = match transform {
        Transform::Crop {
            left,
            top,
            width: kept_width,
            height: kept_height,
        } => {
            if left + kept_width > width || top + kept_height > height {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "heif crop",
                });
            }
            let row = usize::try_from(width).unwrap_or(usize::MAX) * 3;
            let mut kept = Vec::with_capacity(len(kept_width, kept_height)? * 3);
            for y in top..top + kept_height {
                let start = usize::try_from(y).unwrap_or(usize::MAX) * row
                    + usize::try_from(left).unwrap_or(usize::MAX) * 3;
                let end = start + usize::try_from(kept_width).unwrap_or(usize::MAX) * 3;
                kept.extend_from_slice(samples.get(start..end).ok_or(CodecError::Malformed {
                    at_bit: 0,
                    what: "heif crop",
                })?);
            }
            return Ok((kept_width, kept_height, kept));
        }
        // Anticlockwise quarter turns, as EXIF orientations.
        Transform::Rotate { quarters: 1 } => 8,
        Transform::Rotate { quarters: 2 } => 3,
        Transform::Rotate { quarters: 3 } => 6,
        Transform::Rotate { .. } => return Ok((width, height, samples)),
        Transform::Mirror {
            top_to_bottom: false,
        } => 2,
        Transform::Mirror {
            top_to_bottom: true,
        } => 4,
    };
    upright(
        Orientation::from_tag(orientation),
        width,
        height,
        3,
        &samples,
    )
}
