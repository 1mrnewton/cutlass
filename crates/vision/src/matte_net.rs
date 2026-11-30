//! A frame going into a Remove BG model on cutlass-ml, and its matte
//! coming back: the frame scaled with a triangle filter and normalized
//! channel by channel, channels last; the share kept scaled back to the
//! frame's size with half-pixel centres and kept as bytes.

use cutlass_ml::MlError;
use cutlass_ml::graph::{Backend, Resize, Shape};

use crate::{Image, Matte, VisionError};

/// `image` scaled to `size` (width, height) and normalized channel by
/// channel, channels last.
pub(crate) fn input(
    image: &Image<'_>,
    size: (u32, u32),
    mean: [f32; 3],
    spread: [f32; 3],
) -> Result<Vec<f32>, VisionError> {
    let (width, height) = size;
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|pixels| pixels.checked_mul(3));
    if width == 0 || height == 0 || expected != Some(image.rgb.len()) {
        return Err(VisionError::Image {
            width: image.width,
            height: image.height,
            bytes: image.rgb.len(),
        });
    }
    let normal = |byte: u8, c: usize| (f32::from(byte) / 255.0 - mean[c]) / spread[c];
    if (width, height) == (image.width, image.height) {
        return Ok(image
            .rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| [0, 1, 2].map(|c| normal(pixel[c], c)))
            .collect());
    }
    Ok(triangle_with(
        image,
        width as usize,
        height as usize,
        normal,
    ))
}

/// Where each of `to` outputs reads from `from` inputs, and how much of
/// each, as the image crate's triangle filter weighs them: the first input
/// and the weights, which sum to one.
fn taps(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let ratio = from as f32 / to as f32;
    let stretch = ratio.max(1.0);
    let support = stretch;
    (0..to)
        .map(|out| {
            let centre = (out as f32 + 0.5) * ratio;
            // In range after the clamp, so the casts keep the value.
            let first = ((centre - support).floor() as i64).clamp(0, from as i64 - 1);
            let last = ((centre + support).ceil() as i64).clamp(first + 1, from as i64);
            let centre = centre - 0.5;
            let mut weights: Vec<f32> = (first..last)
                .map(|i| {
                    let x = (i as f32 - centre) / stretch;
                    if x.abs() < 1.0 { 1.0 - x.abs() } else { 0.0 }
                })
                .collect();
            let sum: f32 = weights.iter().sum();
            for weight in &mut weights {
                *weight /= sum;
            }
            (first as usize, weights)
        })
        .collect()
}

/// `image` scaled to `width` by `height` with a triangle filter, every
/// byte as `image::imageops::resize` with `FilterType::Triangle` makes it
/// (rows, then columns, each sum in its order), spread over the threads.
pub(crate) fn triangle(image: &Image<'_>, width: usize, height: usize) -> Vec<u8> {
    triangle_with(image, width, height, |byte, _| byte)
}

/// [`triangle`] with each byte made a value by `each` (given the byte and
/// its channel) on the same threads.
fn triangle_with<T: Copy + Default + Send>(
    image: &Image<'_>,
    width: usize,
    height: usize,
    each: impl Fn(u8, usize) -> T + Sync,
) -> Vec<T> {
    let (in_w, in_h) = (image.width as usize, image.height as usize);
    let rows = taps(in_h, height);
    let cols = taps(in_w, width);
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(height)
        .max(1);
    let band = height.div_ceil(threads);
    let mut out = vec![T::default(); width * height * 3];
    std::thread::scope(|scope| {
        for (index, part) in out.chunks_mut(band * width * 3).enumerate() {
            let (rows, cols, each) = (&rows, &cols, &each);
            scope.spawn(move || {
                // One row of the frame scaled down its columns, then across.
                let mut tall = vec![0.0_f32; in_w * 3];
                for (y, row) in part.chunks_mut(width * 3).enumerate() {
                    let Some((first, weights)) = rows.get(index * band + y) else {
                        continue;
                    };
                    for (x, sums) in tall.chunks_mut(3).enumerate() {
                        let mut t = [0.0_f32; 3];
                        for (i, weight) in weights.iter().enumerate() {
                            let at = ((first + i) * in_w + x) * 3;
                            for (c, sum) in t.iter_mut().enumerate() {
                                let byte = image.rgb.get(at + c).copied().unwrap_or(0);
                                *sum += f32::from(byte) * weight;
                            }
                        }
                        sums.copy_from_slice(&t);
                    }
                    for (pixel, (first, weights)) in row.chunks_mut(3).zip(cols) {
                        let mut t = [0.0_f32; 3];
                        for (i, weight) in weights.iter().enumerate() {
                            let at = (first + i) * 3;
                            for (c, sum) in t.iter_mut().enumerate() {
                                *sum += tall.get(at + c).copied().unwrap_or(0.0) * weight;
                            }
                        }
                        for (c, (value, sum)) in pixel.iter_mut().zip(t).enumerate() {
                            // In range after the clamp, so the cast keeps it.
                            *value = each(sum.clamp(0.0, 255.0).round() as u8, c);
                        }
                    }
                }
            });
        }
    });
    out
}

/// `x` bilinearly at `h` by `w` with half-pixel centres, as PyTorch's
/// `interpolate(..., align_corners=False)`; itself at its own size.
pub(crate) fn resize<B: Backend>(
    b: &mut B,
    x: &B::Tensor,
    h: usize,
    w: usize,
) -> Result<B::Tensor, MlError> {
    let s = b.shape(x);
    if (s.h, s.w) == (h, w) {
        return Ok(x.clone());
    }
    b.resize(
        x,
        h,
        w,
        Resize::Bilinear {
            align_corners: false,
        },
    )
}

/// A share kept, 0 to 1, for each pixel of a `width` by `height` frame, as
/// a matte.
pub(crate) fn matte(kept: &[f32], width: u32, height: u32) -> Result<Matte, VisionError> {
    let alpha = kept.iter().map(|value| to_byte(*value)).collect();
    Matte::new(width, height, alpha).ok_or_else(|| VisionError::Model {
        message: "a matte of another size than the frame".into(),
    })
}

/// A share kept, 0 to 1, as a byte.
fn to_byte(value: f32) -> u8 {
    if value.is_nan() {
        return 0;
    }
    // In range after the clamp, so the cast keeps the value.
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// One frame of `height` by `width` with three channels.
pub(crate) fn frame_shape(width: u32, height: u32) -> Shape {
    Shape::image(height as usize, width as usize, 3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_normalized_and_a_share_comes_back_as_bytes() {
        let rgb = [0, 255, 51, 255, 0, 51];
        let image = Image {
            width: 2,
            height: 1,
            rgb: &rgb,
        };
        let got = input(&image, (2, 1), [0.5; 3], [0.5; 3]).unwrap();
        let want = [-1.0, 1.0, -0.6, 1.0, -1.0, -0.6];
        assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6));
        let matte = matte(&[0.0, 0.25, 1.0, 7.0, -1.0, f32::NAN], 3, 2).unwrap();
        assert_eq!(matte.alpha, [0, 64, 255, 255, 0, 0]);
        assert!(matches!(
            super::matte(&[0.0; 5], 3, 2),
            Err(VisionError::Model { .. })
        ));
    }

    #[test]
    fn a_frame_is_scaled_to_the_byte_as_the_image_crate_scales_it() {
        use image::imageops::{self, FilterType};
        use image::{ImageBuffer, Rgb};
        for (w, h, to_w, to_h) in [
            (1280, 720, 448, 256),
            (97, 61, 512, 320),
            (64, 64, 63, 65),
            (5, 3, 1, 1),
            (1, 1, 4, 2),
        ] {
            let rgb: Vec<u8> = (0..w * h * 3)
                .map(|i| ((i * 37 + i / 7 * 11) % 256) as u8)
                .collect();
            let source: ImageBuffer<Rgb<u8>, &[u8]> =
                ImageBuffer::from_raw(w as u32, h as u32, &rgb[..]).unwrap();
            let want = imageops::resize(&source, to_w as u32, to_h as u32, FilterType::Triangle)
                .into_raw();
            let image = Image {
                width: w as u32,
                height: h as u32,
                rgb: &rgb,
            };
            assert_eq!(
                triangle(&image, to_w, to_h),
                want,
                "{w}x{h} to {to_w}x{to_h}"
            );
        }
    }
}
