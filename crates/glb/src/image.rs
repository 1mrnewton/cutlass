//! Textures: PNG, JPEG and WebP through our own decoders, to straight 8-bit
//! RGBA. Every size is read from the file's header and held against the
//! limits before anything is decoded.

use cutlass_decode::{
    BitDepth, CodecError, CodecId, CodecParams, ColorType, Decoder, Packet, StillImage,
    Transparency,
};

use crate::document::{Document, data_uri};
use crate::limits::{Cap, Limits};
use crate::material::Wanted;
use crate::{GlbError, Image, json};

const PNG: &str = "image/png";
const JPEG: &str = "image/jpeg";
const WEBP: &str = "image/webp";
const KTX2: &str = "image/ktx2";

enum Kind {
    Png,
    Jpeg,
    Webp,
}

/// Decodes every image the materials asked for.
pub(crate) fn read(
    document: &Document<'_>,
    wanted: &[Wanted],
    limits: &Limits,
) -> Result<Vec<Image>, GlbError> {
    let mut found = Vec::with_capacity(wanted.len());
    let mut total = 0;
    for want in wanted {
        let bytes = bytes(document, want.image)?;
        let (kind, width, height) = header(&bytes)?;
        if width.max(height) > limits.image_edge_read {
            return Err(GlbError::Limit(
                Cap::ImageEdge,
                u64::from(limits.image_edge_read),
            ));
        }
        let (kept_width, kept_height) = kept(width, height, limits.image_edge_kept);
        let size = (kept_width as usize)
            .saturating_mul(kept_height as usize)
            .saturating_mul(4);
        Cap::ImageBytes.spend(&mut total, size, limits.image_bytes)?;
        found.push(Found {
            bytes,
            kind,
            texels: u64::from(width) * u64::from(height),
            color: want.color,
        });
    }
    let most = u64::from(limits.image_edge_read).pow(2);
    let mut images = Vec::with_capacity(found.len());
    let mut rest = found.as_slice();
    while !rest.is_empty() {
        let (now, later) = rest.split_at(together(rest, most));
        images.extend(side_by_side(now, limits)?);
        rest = later;
    }
    Ok(images)
}

/// A picture still to be decoded.
struct Found<'a> {
    bytes: std::borrow::Cow<'a, [u8]>,
    kind: Kind,
    /// What its header says it holds.
    texels: u64,
    /// Whether it is a colour, not a measure such as a slope.
    color: bool,
}

/// How many pictures are decoded at once.
const AT_ONCE: usize = 4;

/// How many of the first `found` are decoded together: up to [`AT_ONCE`],
/// and no more texels than `most`, what the largest picture alone may have,
/// so that decoding them together needs no more room than that one does.
fn together(found: &[Found<'_>], most: u64) -> usize {
    let mut texels = 0_u64;
    found
        .iter()
        .take(AT_ONCE)
        .take_while(|image| {
            texels = texels.saturating_add(image.texels);
            texels <= most
        })
        .count()
        .max(1)
}

/// Decodes `found`, each on a thread of its own but the first. Of several
/// that fail, the first says why.
fn side_by_side(found: &[Found<'_>], limits: &Limits) -> Result<Vec<Image>, GlbError> {
    let Some((first, others)) = found.split_first() else {
        return Ok(Vec::new());
    };
    std::thread::scope(|scope| {
        let others: Vec<_> = others
            .iter()
            .map(|image| {
                let work = std::thread::Builder::new()
                    .name("glb texture".to_owned())
                    .spawn_scoped(scope, || finish(image, limits));
                (image, work)
            })
            .collect();
        let mut images = vec![finish(first, limits)?];
        for (image, work) in others {
            images.push(match work {
                Ok(work) => work
                    .join()
                    .unwrap_or_else(|_| Err(GlbError::Texture("it is damaged".to_owned())))?,
                // The machine gives no more threads: this one does it.
                Err(_) => finish(image, limits)?,
            });
        }
        Ok(images)
    })
}

/// The picture decoded, and halved until it is one that is kept.
fn finish(found: &Found<'_>, limits: &Limits) -> Result<Image, GlbError> {
    let mut image = decode(&found.bytes, &found.kind)?;
    // The header was read by a second pair of eyes; the decoder's word is
    // held to the same limit.
    if image.width.max(image.height) > limits.image_edge_read {
        return Err(GlbError::Limit(
            Cap::ImageEdge,
            u64::from(limits.image_edge_read),
        ));
    }
    while image.width.max(image.height) > limits.image_edge_kept.max(1) {
        image = halve(&image, found.color);
    }
    Ok(image)
}

fn bytes<'a>(
    document: &'a Document<'_>,
    index: usize,
) -> Result<std::borrow::Cow<'a, [u8]>, GlbError> {
    let item = document.item("images", index)?;
    if let Some(uri) = json::text(item, "uri")? {
        return data_uri(uri)?.map(Into::into).ok_or(GlbError::SideFile);
    }
    let view = json::whole(item, "bufferView")?.ok_or(GlbError::Field("images"))?;
    document.view(view).map(|(bytes, _)| bytes.into())
}

/// The media type of a picture by its first bytes.
pub(crate) fn mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(PNG)
    } else if bytes.starts_with(b"\xff\xd8") {
        Some(JPEG)
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Some(WEBP)
    } else {
        bytes.starts_with(b"\xabKTX 20\xbb").then_some(KTX2)
    }
}

/// The kind of picture by its first bytes, whatever the file calls it, and
/// its width and height.
fn header(bytes: &[u8]) -> Result<(Kind, u32, u32), GlbError> {
    let cut = || GlbError::Texture("it is cut short".to_owned());
    match mime(bytes) {
        Some(PNG) => {
            let size = bytes.get(16..24).ok_or_else(cut)?;
            let (width, height) = size.split_at(4);
            let read = |part: &[u8]| {
                part.iter()
                    .fold(0_u32, |sum, byte| sum << 8 | u32::from(*byte))
            };
            Ok((Kind::Png, read(width), read(height)))
        }
        Some(JPEG) => {
            let info = cutlass_jpeg::read_jpeg_info(bytes).map_err(texture)?;
            Ok((Kind::Jpeg, info.width, info.height))
        }
        Some(WEBP) => {
            let (width, height) = webp_size(bytes).ok_or_else(cut)?;
            Ok((Kind::Webp, width, height))
        }
        Some(KTX2) => Err(GlbError::BasisTextures),
        _ => Err(GlbError::Texture(
            "it is not a PNG, JPEG or WebP picture".to_owned(),
        )),
    }
}

/// The size the first chunk of a WebP file names (RFC 9649).
fn webp_size(bytes: &[u8]) -> Option<(u32, u32)> {
    let body = bytes.get(20..)?;
    let short = |at: usize| {
        let pair = body.get(at..)?.first_chunk::<2>()?;
        Some(u32::from(u16::from_le_bytes(*pair)))
    };
    let three = |at: usize| Some(short(at)? | u32::from(*body.get(at + 2)?) << 16);
    match bytes.get(12..16)? {
        b"VP8 " => Some((short(6)? & 0x3fff, short(8)? & 0x3fff)),
        b"VP8L" => {
            let bits = u32::from_le_bytes(*body.get(1..)?.first_chunk::<4>()?);
            Some(((bits & 0x3fff) + 1, (bits >> 14 & 0x3fff) + 1))
        }
        b"VP8X" => Some((three(4)? + 1, three(7)? + 1)),
        _ => None,
    }
}

fn texture(error: CodecError) -> GlbError {
    GlbError::Texture(error.to_string())
}

fn decode(bytes: &[u8], kind: &Kind) -> Result<Image, GlbError> {
    let open = |codec| CodecParams::video(codec, 0, 0);
    let still = match kind {
        Kind::Jpeg => {
            // Straight from its planes: a still would hold two bytes a
            // sample, and would be turned by a camera's tag, which the
            // coordinates in the model know nothing of.
            let image = cutlass_jpeg::decode_image(bytes, &mut cutlass_jpeg::Tables::new())
                .map_err(texture)?
                .image;
            let mut rgba = Vec::new();
            image.to_rgba(&mut rgba).map_err(texture)?;
            return Ok(Image {
                width: image.width,
                height: image.height,
                rgba,
            });
        }
        Kind::Png => still(
            cutlass_png::PngDecoder::open(&open(CodecId::Png)).map_err(texture)?,
            bytes,
        ),
        Kind::Webp => still(
            cutlass_webp::WebpDecoder::open(&open(CodecId::Webp)).map_err(texture)?,
            bytes,
        ),
    }?;
    let rgba = rgba(&still).ok_or_else(|| GlbError::Texture("it is damaged".to_owned()))?;
    Ok(Image {
        width: still.width,
        height: still.height,
        rgba,
    })
}

fn still(mut decoder: impl Decoder, bytes: &[u8]) -> Result<StillImage, GlbError> {
    decoder
        .decode_picture(&Packet::video(bytes.to_vec(), 0, 0, 0, true))
        .map_err(texture)?
        .into_iter()
        .next()
        .map(|picture| picture.image)
        .ok_or_else(|| GlbError::Texture("it holds no picture".to_owned()))
}

/// Any kind of still as 8-bit RGBA. Colour profiles and gamma are ignored,
/// as the format asks.
fn rgba(still: &StillImage) -> Option<Vec<u8>> {
    let channels = still.color.channels();
    let most = u32::from(still.depth.max_sample());
    let level = |sample: u16| ((u32::from(sample) * 255 + most / 2) / most) as u8;
    let mut out = Vec::with_capacity(still.samples.len() / channels * 4);
    if still.color == ColorType::Indexed {
        let alphas: &[u8] = match &still.transparency {
            Transparency::PaletteAlpha(alphas) => alphas,
            _ => &[],
        };
        for sample in &still.samples {
            let at = usize::from(*sample);
            let color = still.palette.get(at)?;
            let alpha = alphas.get(at).copied().unwrap_or(255);
            out.extend([color.red, color.green, color.blue, alpha]);
        }
    } else if still.color == ColorType::Rgba && still.depth == BitDepth::Eight {
        out.extend(still.samples.iter().map(|sample| *sample as u8));
    } else {
        let clear: &[u16] = match &still.transparency {
            Transparency::ColorKey(key) => key,
            _ => &[],
        };
        for pixel in still.samples.chunks_exact(channels) {
            let alpha = if pixel == clear { 0 } else { 255 };
            out.extend(match *pixel {
                [grey] => [level(grey), level(grey), level(grey), alpha],
                [grey, alpha] => [level(grey), level(grey), level(grey), level(alpha)],
                [red, green, blue] => [level(red), level(green), level(blue), alpha],
                [red, green, blue, alpha] => [level(red), level(green), level(blue), level(alpha)],
                _ => return None,
            });
        }
    }
    let size = (still.width as usize).checked_mul(still.height as usize)?;
    (out.len() == size.checked_mul(4)?).then_some(out)
}

/// The size after halving until no side is past `most`.
fn kept(mut width: u32, mut height: u32, most: u32) -> (u32, u32) {
    while width.max(height) > most.max(1) {
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    (width, height)
}

/// The three source texels under one of the halves along a side `from`
/// long, and how much of each. An odd side has three, an even one two.
fn under(at: usize, from: usize) -> [(usize, f32); 3] {
    let to = (from / 2).max(1);
    let last = from - 1;
    if from == 1 {
        return [(0, 1.0), (0, 0.0), (0, 0.0)];
    }
    if from.is_multiple_of(2) {
        return [(at * 2, 0.5), (at * 2 + 1, 0.5), (last, 0.0)];
    }
    let whole = from as f32;
    [
        (at * 2, (to - at) as f32 / whole),
        (at * 2 + 1, to as f32 / whole),
        ((at * 2 + 2).min(last), (at + 1) as f32 / whole),
    ]
}

/// The picture at half its width and height. Colour is averaged as light
/// and by its alpha, so edges neither darken nor pick up what is unseen.
fn halve(image: &Image, color: bool) -> Image {
    let light: Vec<f32> = (0..=255_u8)
        .map(|value| {
            let value = f32::from(value) / 255.0;
            if color { to_light(value) } else { value }
        })
        .collect();
    let (from_width, from_height) = (image.width as usize, image.height as usize);
    let (width, height) = kept(image.width, image.height, image.width.max(image.height) - 1);
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height as usize {
        let rows = under(y, from_height);
        for x in 0..width as usize {
            let mut sum = [0.0_f32; 4];
            let mut plain = [0.0_f32; 3];
            for (column, across) in under(x, from_width) {
                for (row, down) in rows {
                    let share = across * down;
                    if share == 0.0 {
                        continue;
                    }
                    let start = (row * from_width + column) * 4;
                    let texel = &image.rgba[start..start + 4];
                    let alpha = f32::from(texel[3]) / 255.0;
                    for at in 0..3 {
                        let part = light[usize::from(texel[at])] * share;
                        plain[at] += part;
                        sum[at] += part * alpha;
                    }
                    sum[3] += alpha * share;
                }
            }
            for at in 0..3 {
                // Only colour has alpha that says how much of it is seen.
                let value = if color && sum[3] > 0.0 {
                    sum[at] / sum[3]
                } else {
                    plain[at]
                };
                rgba.push(byte(if color { from_light(value) } else { value }));
            }
            rgba.push(byte(sum[3]));
        }
    }
    Image {
        width,
        height,
        rgba,
    }
}

fn byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// The sRGB curve (IEC 61966-2-1), from the stored value to light.
fn to_light(value: f32) -> f32 {
    if value <= 0.040_45 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn from_light(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use cutlass_decode::Rgb8;

    use super::*;

    fn still(color: ColorType, depth: BitDepth, samples: &[u16]) -> StillImage {
        let width = (samples.len() / color.channels()) as u32;
        StillImage::from_samples(width, 1, color, depth, samples.to_vec())
    }

    #[test]
    fn every_kind_of_still_becomes_rgba() {
        let grey = still(ColorType::Gray, BitDepth::Two, &[0, 1, 3]);
        assert_eq!(
            rgba(&grey).unwrap(),
            [0, 0, 0, 255, 85, 85, 85, 255, 255, 255, 255, 255]
        );
        let deep = still(ColorType::GrayAlpha, BitDepth::Sixteen, &[65_535, 32_896]);
        assert_eq!(rgba(&deep).unwrap(), [255, 255, 255, 128]);
        let mut keyed = still(ColorType::Rgb, BitDepth::Eight, &[1, 2, 3, 4, 5, 6]);
        keyed.transparency = Transparency::ColorKey(vec![4, 5, 6]);
        assert_eq!(rgba(&keyed).unwrap(), [1, 2, 3, 255, 4, 5, 6, 0]);
        let mut indexed = still(ColorType::Indexed, BitDepth::One, &[1, 0]);
        indexed.palette = [(9, 8, 7), (6, 5, 4)]
            .map(|(red, green, blue)| Rgb8 { red, green, blue })
            .to_vec();
        indexed.transparency = Transparency::PaletteAlpha(vec![10]);
        assert_eq!(rgba(&indexed).unwrap(), [6, 5, 4, 255, 9, 8, 7, 10]);
    }

    /// What decoding side by side is given: a picture `width` wide and one
    /// high, of its own shade.
    fn found(width: u32, shade: u8) -> Found<'static> {
        let texels = [shade, shade, shade, 255].repeat(width as usize);
        Found {
            bytes: crate::testing::png(width, 1, &texels).unwrap().into(),
            kind: Kind::Png,
            texels: u64::from(width),
            color: true,
        }
    }

    #[test]
    fn pictures_decoded_together_keep_their_order_and_fit_in_the_room_of_one() {
        let all: Vec<_> = (1..=6).map(|at| found(at, at as u8 * 10)).collect();
        assert_eq!(together(&all, 1_000), AT_ONCE);
        assert_eq!(together(&all, 5), 2, "1 and 2 fit in 5, 3 more do not");
        assert_eq!(together(&all, 0), 1, "one is always decoded");
        assert_eq!(together(&all[5..], 1_000), 1);

        let images = side_by_side(&all, &Limits::default()).unwrap();
        for (at, image) in (1_u8..).zip(&images) {
            assert_eq!((image.width, image.height), (u32::from(at), 1));
            assert_eq!(image.rgba[..4], [at * 10, at * 10, at * 10, 255]);
        }
        assert_eq!(images.len(), 6);
    }

    #[test]
    fn the_first_picture_that_fails_says_why() {
        let broken = |bytes: &'static [u8]| Found {
            bytes: bytes.into(),
            kind: Kind::Png,
            texels: 1,
            color: true,
        };
        let png = [found(1, 0), broken(b"no"), broken(b""), found(2, 0)];
        let why = side_by_side(&png, &Limits::default()).unwrap_err();
        assert_eq!(
            why,
            side_by_side(&png[1..2], &Limits::default()).unwrap_err()
        );
    }

    #[test]
    fn halving_averages_colour_as_light_and_data_as_numbers() {
        let image = Image {
            width: 2,
            height: 1,
            rgba: vec![0, 0, 0, 255, 255, 255, 255, 255],
        };
        assert_eq!(halve(&image, false).rgba, [128, 128, 128, 255]);
        // Half the light is 188 in sRGB.
        assert_eq!(halve(&image, true).rgba, [188, 188, 188, 255]);
    }

    #[test]
    fn halving_leaves_out_the_colour_of_what_is_clear() {
        let image = Image {
            width: 2,
            height: 1,
            rgba: vec![200, 100, 50, 255, 0, 255, 0, 0],
        };
        assert_eq!(halve(&image, true).rgba, [200, 100, 50, 128]);
        assert_eq!(halve(&image, false).rgba, [100, 178, 25, 128]);
    }

    #[test]
    fn an_odd_side_counts_every_texel_the_same() {
        for from in [3, 5, 9] {
            let mut shares = vec![0.0; from];
            for at in 0..from / 2 {
                let parts = under(at, from);
                let sum: f32 = parts.iter().map(|(_, share)| share).sum();
                assert!((sum - 1.0).abs() < 1e-6);
                for (texel, share) in parts {
                    shares[texel] += share;
                }
            }
            let even = (from / 2) as f32 / from as f32;
            assert!(shares.iter().all(|share| (share - even).abs() < 1e-6));
        }
        assert_eq!(kept(9, 1, 4), (4, 1));
        assert_eq!(kept(8, 8, 8), (8, 8));
    }
}
