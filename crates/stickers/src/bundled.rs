//! Stickers shipped as their own files: a PNG picture, a Lottie animation
//! or an animated WebP picture. This reads them for the shelf: their size,
//! their length, and a small straight RGBA poster.

use cutlass_decode::{BitDepth, CodecId, CodecParams, ColorType, Decoder, Packet, StillImage};
use cutlass_lottie::Animation;

/// The picture's width and height, from its header.
pub(crate) fn png_size(png: &[u8]) -> Result<(u32, u32), String> {
    if png.len() < 24 || &png[..8] != b"\x89PNG\r\n\x1a\n" || &png[12..16] != b"IHDR" {
        return Err("the sticker is not a PNG".to_owned());
    }
    let read = |at: usize| u32::from_be_bytes([png[at], png[at + 1], png[at + 2], png[at + 3]]);
    Ok((read(16), read(20)))
}

/// The picture as straight 8-bit RGBA. The bundled pictures are all 8-bit
/// RGBA; any other layout is refused.
pub(crate) fn png_rgba(png: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut decoder = cutlass_png::PngDecoder::open(&CodecParams::video(CodecId::Png, 0, 0))
        .map_err(|error| error.to_string())?;
    let pictures = decoder
        .decode_picture(&Packet::video(png.to_vec(), 0, 0, 0, true))
        .map_err(|error| error.to_string())?;
    let Some(picture) = pictures.into_iter().next() else {
        return Err("the PNG held no picture".to_owned());
    };
    straight_rgba(picture.image)
}

/// A decoded picture's samples as straight 8-bit RGBA. The bundled
/// pictures are all 8-bit RGBA; any other layout is refused.
fn straight_rgba(image: StillImage) -> Result<(u32, u32, Vec<u8>), String> {
    if image.color != ColorType::Rgba || image.depth != BitDepth::Eight {
        return Err("the sticker is not an 8-bit RGBA picture".to_owned());
    }
    let expected = image.width as usize * image.height as usize * 4;
    if image.samples.len() != expected {
        return Err("the picture's samples do not fill it".to_owned());
    }
    let rgba = image
        .samples
        .iter()
        .map(|sample| u8::try_from(*sample).unwrap_or(u8::MAX))
        .collect();
    Ok((image.width, image.height, rgba))
}

/// A square straight RGBA picture `from` pixels wide, `side` pixels wide.
/// Each pixel averages the ones under it, weighted by alpha so the clear
/// edge does not darken the color.
pub(crate) fn resample(rgba: &[u8], from: u32, side: u32) -> Vec<u8> {
    let mut out = vec![0_u8; side as usize * side as usize * 4];
    if from == 0 || side == 0 {
        return out;
    }
    let span = |index: u32| {
        let start = (u64::from(index) * u64::from(from) / u64::from(side)) as u32;
        let end = (u64::from(index + 1) * u64::from(from) / u64::from(side)) as u32;
        (start, end.max(start + 1).min(from))
    };
    for y in 0..side {
        let (top, bottom) = span(y);
        for x in 0..side {
            let (left, right) = span(x);
            let mut sum = [0_u64; 4];
            let mut count = 0_u64;
            for sy in top..bottom {
                for sx in left..right {
                    let at = (sy as usize * from as usize + sx as usize) * 4;
                    let Some(pixel) = rgba.get(at..at + 4) else {
                        continue;
                    };
                    let alpha = u64::from(pixel[3]);
                    for channel in 0..3 {
                        sum[channel] += u64::from(pixel[channel]) * alpha;
                    }
                    sum[3] += alpha;
                    count += 1;
                }
            }
            let at = (y as usize * side as usize + x as usize) * 4;
            if count == 0 || sum[3] == 0 {
                continue;
            }
            for channel in 0..3 {
                out[at + channel] = ((sum[channel] + sum[3] / 2) / sum[3]).min(255) as u8;
            }
            out[at + 3] = ((sum[3] + count / 2) / count).min(255) as u8;
        }
    }
    out
}

/// One RIFF chunk: its fourcc and payload.
type Chunk<'a> = ([u8; 4], &'a [u8]);

/// The chunks of a WebP file after its `RIFF`/`WEBP` header.
fn webp_chunks(webp: &[u8]) -> Result<Vec<Chunk<'_>>, String> {
    if webp.len() < 12 || &webp[..4] != b"RIFF" || &webp[8..12] != b"WEBP" {
        return Err("the sticker is not a WebP".to_owned());
    }
    let mut chunks = Vec::new();
    let mut at = 12;
    while at + 8 <= webp.len() {
        let fourcc = [webp[at], webp[at + 1], webp[at + 2], webp[at + 3]];
        let size = u32::from_le_bytes([webp[at + 4], webp[at + 5], webp[at + 6], webp[at + 7]]);
        let start = at + 8;
        let end = start
            .checked_add(size as usize)
            .filter(|end| *end <= webp.len())
            .ok_or_else(|| "a WebP chunk runs past the file".to_owned())?;
        chunks.push((fourcc, &webp[start..end]));
        // Chunks are padded to an even length.
        at = end + (size as usize & 1);
    }
    Ok(chunks)
}

fn u24(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
}

/// The canvas of an animated WebP, from its `VP8X` chunk.
pub(crate) fn webp_size(webp: &[u8]) -> Result<(u32, u32), String> {
    let chunks = webp_chunks(webp)?;
    let (_, header) = chunks
        .iter()
        .find(|(fourcc, payload)| fourcc == b"VP8X" && payload.len() >= 10)
        .ok_or_else(|| "the WebP has no canvas header".to_owned())?;
    Ok((u24(&header[4..7]) + 1, u24(&header[7..10]) + 1))
}

/// One play-through of an animated WebP: its frames' durations summed, a
/// frame stored as 0 counting 100 ms as players and the decoder treat it.
pub(crate) fn webp_seconds(webp: &[u8]) -> Result<f64, String> {
    let milliseconds: u64 = webp_chunks(webp)?
        .iter()
        .filter(|(fourcc, payload)| fourcc == b"ANMF" && payload.len() >= 16)
        .map(|(_, frame)| match u24(&frame[12..15]) {
            0 => 100,
            duration => u64::from(duration),
        })
        .sum();
    if milliseconds == 0 {
        return Err("the WebP is not an animation".to_owned());
    }
    Ok(milliseconds as f64 / 1000.0)
}

/// The first frame of an animated WebP as straight 8-bit RGBA.
pub(crate) fn webp_first_rgba(webp: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut decoder = cutlass_webp::WebpDecoder::open(&CodecParams::video(CodecId::Webp, 0, 0))
        .map_err(|error| error.to_string())?;
    let pictures = decoder
        .decode_picture(&Packet::video(webp.to_vec(), 0, 0, 0, true))
        .map_err(|error| error.to_string())?;
    let Some(picture) = pictures.into_iter().next() else {
        return Err("the WebP held no picture".to_owned());
    };
    straight_rgba(picture.image)
}

pub(crate) fn animation(json: &[u8]) -> Result<Animation, String> {
    Animation::parse(json).map_err(|error| error.to_string())
}

/// The frame the file marks `rest`, its still pose, else the first frame,
/// drawn `side` pixels square, straight RGBA.
pub(crate) fn lottie_poster(json: &[u8], side: u32) -> Result<Vec<u8>, String> {
    let animation = animation(json)?;
    let frame = rest_frame(json)
        .filter(|frame| (animation.in_point()..animation.out_point()).contains(frame))
        .unwrap_or(animation.in_point());
    frame_rgba(&animation, frame, side)
}

/// The first marker named `rest`, as Noto Animated Emoji marks its still
/// pose.
fn rest_frame(json: &[u8]) -> Option<f64> {
    let root: serde_json::Value = serde_json::from_slice(json).ok()?;
    root.get("markers")?
        .as_array()?
        .iter()
        .find(|marker| marker.get("cm").and_then(serde_json::Value::as_str) == Some("rest"))?
        .get("tm")?
        .as_f64()
}

/// Frame `frame` drawn `side` pixels square, straight RGBA.
pub(crate) fn frame_rgba(animation: &Animation, frame: f64, side: u32) -> Result<Vec<u8>, String> {
    let scene = animation
        .scene(frame, side, side)
        .map_err(|error| error.to_string())?;
    let mut rgba = cutlass_lottie::rasterize(&scene);
    for pixel in rgba.as_chunks_mut::<4>().0 {
        let alpha = u32::from(pixel[3]);
        if alpha == 0 {
            continue;
        }
        for channel in &mut pixel[..3] {
            *channel = ((u32::from(*channel) * 255 + alpha / 2) / alpha).min(255) as u8;
        }
    }
    Ok(rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_needs_a_png_header() {
        assert!(png_size(b"not a picture at all, not at all").is_err());
        assert!(png_size(&[]).is_err());
        assert!(png_rgba(b"\x89PNG\r\n\x1a\n").is_err());
    }

    #[test]
    fn resampling_averages_by_alpha_and_keeps_clear_clear() {
        // Two by two: red opaque, clear black, clear black, red opaque.
        let rgba = [
            255, 0, 0, 255, 0, 0, 0, 0, //
            0, 0, 0, 0, 255, 0, 0, 255,
        ];
        assert_eq!(resample(&rgba, 2, 1), [255, 0, 0, 128]);
        assert_eq!(resample(&rgba, 2, 2), rgba);
        assert_eq!(resample(&[0; 16], 2, 1), [0; 4]);
        // Upscaling repeats the nearest pixel.
        assert_eq!(
            &resample(&rgba, 2, 4)[..8],
            [255, 0, 0, 255, 255, 0, 0, 255]
        );
    }

    #[test]
    fn the_poster_is_the_rest_frame_else_the_first() {
        assert_eq!(
            rest_frame(br#"{"markers":[{"tm":4,"cm":"go"},{"tm":7,"cm":"rest"}]}"#),
            Some(7.0)
        );
        assert_eq!(rest_frame(br#"{"markers":[]}"#), None);
        assert_eq!(rest_frame(b"[1]"), None);
        // A square that moves right: marked at frame 15, the poster is
        // frame 15; unmarked, it is the first frame.
        let square = include_str!("../../lottie/tests/fixtures/square.json");
        let marked = square.replacen('{', r#"{"markers":[{"tm":15,"cm":"rest","dr":0}],"#, 1);
        let animation = animation(square.as_bytes()).unwrap();
        let first = frame_rgba(&animation, animation.in_point(), 16).unwrap();
        let rest = frame_rgba(&animation, 15.0, 16).unwrap();
        assert_ne!(first, rest);
        assert_eq!(lottie_poster(marked.as_bytes(), 16).unwrap(), rest);
        assert_eq!(lottie_poster(square.as_bytes(), 16).unwrap(), first);
        // A mark past the end is not used.
        let late = square.replacen('{', r#"{"markers":[{"tm":99,"cm":"rest","dr":0}],"#, 1);
        assert_eq!(lottie_poster(late.as_bytes(), 16).unwrap(), first);
    }

    #[test]
    fn a_webp_needs_its_header_and_frames() {
        assert!(webp_size(b"not a picture").is_err());
        assert!(webp_seconds(b"RIFF\x04\0\0\0WEBP").is_err());
        // A chunk that claims more than the file holds.
        assert!(webp_chunks(b"RIFF\x10\0\0\0WEBPVP8X\xff\0\0\0").is_err());
        // A canvas of 512 by 256 and two frames, 40 ms and one stored as 0.
        let mut file = b"RIFF\0\0\0\0WEBP".to_vec();
        file.extend(b"VP8X\x0a\0\0\0\x12\0\0\0\xff\x01\0\xff\0\0");
        for duration in [40_u8, 0] {
            file.extend(b"ANMF\x10\0\0\0");
            file.extend([0; 12]);
            file.extend([duration, 0, 0, 0]);
        }
        assert_eq!(webp_size(&file), Ok((512, 256)));
        assert_eq!(webp_seconds(&file), Ok(0.14));
    }

    #[test]
    fn a_broken_animation_is_an_error() {
        assert!(lottie_poster(b"{}", 8).is_err());
        assert!(lottie_poster(b"not json", 8).is_err());
    }
}
