//! The project's cover file: the timeline's picture at one time, or a
//! picture from disk cut to the canvas's shape from its middle, written as
//! a JPEG. Every screen draws it here, so a cover picked on a phone and on
//! the desktop is the same file.

use std::fs;
use std::path::Path;

use cutlass_engine::Thumb;
use cutlass_eval::ReaderFactory;
use cutlass_model::{Cover, Micros};

use crate::ExportError;
use crate::movie::{MovieSources, part_path};
use crate::still::{JPEG_QUALITY, StillFormat, jpeg, write_still, write_synced};

/// The most rows a cover from disk keeps. A taller picture is shrunk.
pub const COVER_ROWS: u32 = 1080;

/// Write `cover` to `destination` as a JPEG: the picture a movie export
/// draws at its time, at the canvas size, or its picture from disk cut to
/// the canvas. Like a still, it is written under a hidden part name and
/// moved into place once whole.
pub fn write_cover(
    sources: &MovieSources<'_>,
    cover: &Cover,
    destination: &Path,
) -> Result<(), ExportError> {
    match cover {
        Cover::Frame { time } => write_still(sources, *time, StillFormat::Jpeg, destination)
            .map(|_| ())
            .map_err(ExportError::without_kept),
        Cover::Image { path } => {
            let canvas = canvas_of(sources)?;
            let picture = cover_image(sources.readers, Path::new(path), canvas, COVER_ROWS)?;
            let bytes = picture_jpeg(&picture)?;
            let part = part_path(destination).ok_or(ExportError::Path)?;
            let written = write_synced(&part, &bytes).and_then(|()| fs::rename(&part, destination));
            if let Err(error) = written {
                let _ = fs::remove_file(&part);
                return Err(ExportError::Io(error.to_string()));
            }
            Ok(())
        }
    }
}

/// The picture at `path`, laid on black, cut to the shape of `canvas`
/// (width, height) from its middle, and at most `rows` rows: what a cover
/// from disk shows. Opaque.
pub fn cover_image(
    readers: &ReaderFactory,
    path: &Path,
    canvas: (u32, u32),
    rows: u32,
) -> Result<Thumb, ExportError> {
    let picture = cutlass_engine::frames_of(readers, path, &[Micros(0)], rows)
        .map_err(|error| ExportError::Picture(format!("the picture did not open: {error}")))?
        .into_iter()
        .next()
        .ok_or_else(|| ExportError::Picture("the picture did not open".to_owned()))?;
    cut_to(&picture, canvas).ok_or_else(|| ExportError::Picture("the picture is empty".to_owned()))
}

/// `picture`, opaque or laid on black, as the bytes of a JPEG file at the
/// quality a cover is written at.
pub fn picture_jpeg(picture: &Thumb) -> Result<Vec<u8>, ExportError> {
    jpeg(picture.width, picture.height, &picture.rgba, JPEG_QUALITY)
}

fn canvas_of(sources: &MovieSources<'_>) -> Result<(u32, u32), ExportError> {
    let config = &sources.draft.canvas_config;
    let width = u32::try_from(config.width).unwrap_or(0);
    let height = u32::try_from(config.height).unwrap_or(0);
    if width == 0 || height == 0 {
        return Err(ExportError::Canvas);
    }
    Ok((width, height))
}

/// The middle of `picture` in the shape of `canvas`, opaque. The samples
/// are premultiplied, so on black each keeps its color.
fn cut_to(picture: &Thumb, (canvas_w, canvas_h): (u32, u32)) -> Option<Thumb> {
    let (width, height) = (picture.width, picture.height);
    if width == 0 || height == 0 || canvas_w == 0 || canvas_h == 0 {
        return None;
    }
    // Keep the whole height when the picture is wider than the canvas,
    // else the whole width.
    let (keep_w, keep_h) =
        if u64::from(width) * u64::from(canvas_h) >= u64::from(height) * u64::from(canvas_w) {
            let keep_w = u64::from(height) * u64::from(canvas_w) / u64::from(canvas_h);
            (u32::try_from(keep_w).ok()?.max(1), height)
        } else {
            let keep_h = u64::from(width) * u64::from(canvas_h) / u64::from(canvas_w);
            (width, u32::try_from(keep_h).ok()?.max(1))
        };
    let left = (width - keep_w) / 2;
    let top = (height - keep_h) / 2;
    let stride = width as usize * 4;
    let mut rgba = Vec::with_capacity(keep_w as usize * keep_h as usize * 4);
    for row in top..top + keep_h {
        let start = row as usize * stride + left as usize * 4;
        for pixel in picture
            .rgba
            .get(start..start + keep_w as usize * 4)?
            .as_chunks::<4>()
            .0
        {
            rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
        }
    }
    Some(Thumb {
        width: keep_w,
        height: keep_h,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_keeps_the_middle_in_the_canvas_shape() {
        // 4 by 2, columns 0 to 3 numbered in red, half transparent.
        let rgba: Vec<u8> = (0..2)
            .flat_map(|_| (0..4).flat_map(|x| [x * 10, 0, 0, 128]))
            .collect();
        let picture = Thumb {
            width: 4,
            height: 2,
            rgba,
        };
        // Square: the middle two columns, opaque, colour kept.
        let square = cut_to(&picture, (100, 100)).unwrap();
        assert_eq!((square.width, square.height), (2, 2));
        assert_eq!(&square.rgba[..8], &[10, 0, 0, 255, 20, 0, 0, 255]);
        // Taller than the picture's shape: the whole width, fewer rows.
        let tall = cut_to(&picture, (4, 1)).unwrap();
        assert_eq!((tall.width, tall.height), (4, 1));
        assert!(cut_to(&picture, (0, 1)).is_none());
    }
}
