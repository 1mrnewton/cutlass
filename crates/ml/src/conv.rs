//! Convolutions and the picture operations around them, on feature maps
//! kept channels last: `height * width * channels` values, a pixel's
//! channels side by side, so a pixel is a row of a [`Linear`]'s input.
//!
//! A [`Conv2d`] is made from a weight stored as ONNX and PyTorch store it,
//! `outputs * (inputs / groups) * kernel height * kernel width`. Two kinds
//! run:
//!
//! - **Dense** (one group): each output pixel's window is laid out as one
//!   row, taps then channels, and a [`Linear`] multiplies the rows. A 1×1
//!   window with a stride of 1 and no padding is the input as it is.
//! - **Depthwise** (a group per channel, one output each): each channel
//!   is filtered alone, a row of output pixels at a time across threads,
//!   with the channels as the inner loop so it runs in vector registers.

use rayon::prelude::*;

use crate::{Linear, MlError, Precision, check};

/// A feature map's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub height: usize,
    pub width: usize,
    pub channels: usize,
}

impl Size {
    #[must_use]
    pub const fn new(height: usize, width: usize, channels: usize) -> Self {
        Self {
            height,
            width,
            channels,
        }
    }

    /// Its count of values, or [`MlError::Shape`] past `usize`.
    fn values(self) -> Result<usize, MlError> {
        self.height
            .checked_mul(self.width)
            .and_then(|pixels| pixels.checked_mul(self.channels))
            .ok_or(MlError::Shape)
    }

    fn check(self, values: &[f32]) -> Result<(), MlError> {
        if values.len() == self.values()? {
            Ok(())
        } else {
            Err(MlError::Shape)
        }
    }
}

/// How a convolution walks its input: the window's size, its step, and
/// the zeros added at the top, left, bottom and right, as ONNX's `pads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub height: usize,
    pub width: usize,
    pub stride: usize,
    pub pads: [usize; 4],
}

impl Window {
    /// A square `side` window stepping by `stride`, with `pad` zeros on
    /// every side.
    #[must_use]
    pub const fn square(side: usize, stride: usize, pad: usize) -> Self {
        Self {
            height: side,
            width: side,
            stride,
            pads: [pad; 4],
        }
    }

    /// The output's height and width for an input of `height` by `width`.
    fn output(self, height: usize, width: usize) -> Result<(usize, usize), MlError> {
        let [top, left, bottom, right] = self.pads;
        let side = |input: usize, before: usize, after: usize, window: usize| {
            (input + before + after)
                .checked_sub(window)
                .filter(|_| self.stride > 0)
                .map(|reach| reach / self.stride + 1)
                .ok_or(MlError::Shape)
        };
        Ok((
            side(height, top, bottom, self.height)?,
            side(width, left, right, self.width)?,
        ))
    }
}

enum Kind {
    Dense(Linear),
    /// Weights by tap then channel, and a bias per channel.
    Depthwise {
        taps: Vec<f32>,
        bias: Vec<f32>,
    },
}

/// A 2D convolution with its weights.
pub struct Conv2d {
    kind: Kind,
    window: Window,
    inputs: usize,
    outputs: usize,
}

impl Conv2d {
    /// A convolution from `outputs * (inputs / groups) * window` weights.
    /// `groups` is 1, or `inputs` with as many outputs (depthwise).
    /// `precision` is the dense multiply's; a depthwise filter runs in
    /// floats.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the weight or bias is not that size, or the
    /// groups are another kind.
    pub fn new(
        weight: &[f32],
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
        groups: usize,
        window: Window,
        precision: Precision,
    ) -> Result<Self, MlError> {
        let taps = window.height * window.width;
        if bias.as_ref().is_some_and(|bias| bias.len() != outputs) || taps == 0 {
            return Err(MlError::Shape);
        }
        let kind = if groups == 1 {
            check(weight, outputs, inputs * taps)?;
            // Stored by channel then tap; a row here is taps then channels.
            let mut packed = vec![0.0; weight.len()];
            for (out, stored) in packed
                .chunks_mut(inputs * taps)
                .zip(weight.chunks(inputs * taps))
            {
                for (channel, filter) in stored.chunks(taps).enumerate() {
                    for (tap, value) in filter.iter().enumerate() {
                        out[tap * inputs + channel] = *value;
                    }
                }
            }
            Kind::Dense(Linear::new(
                &packed,
                bias,
                outputs,
                inputs * taps,
                precision,
            )?)
        } else if groups == inputs && outputs == inputs {
            check(weight, outputs, taps)?;
            let mut packed = vec![0.0; weight.len()];
            for (channel, filter) in weight.chunks(taps).enumerate() {
                for (tap, value) in filter.iter().enumerate() {
                    packed[tap * inputs + channel] = *value;
                }
            }
            Kind::Depthwise {
                taps: packed,
                bias: bias.unwrap_or_else(|| vec![0.0; outputs]),
            }
        } else {
            return Err(MlError::Shape);
        };
        Ok(Self {
            kind,
            window,
            inputs,
            outputs,
        })
    }

    /// Output channels.
    #[must_use]
    pub const fn outputs(&self) -> usize {
        self.outputs
    }

    /// The output's size for an input of `size`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `size` has another count of channels or is
    /// smaller than the window.
    pub fn output(&self, size: Size) -> Result<Size, MlError> {
        if size.channels != self.inputs {
            return Err(MlError::Shape);
        }
        let (height, width) = self.window.output(size.height, size.width)?;
        Ok(Size::new(height, width, self.outputs))
    }

    /// The convolution of `input`, a map of `size`, and the output's size.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `input` is not `size`, or `size` does not
    /// suit the convolution.
    pub fn forward(&self, input: &[f32], size: Size) -> Result<(Vec<f32>, Size), MlError> {
        size.check(input)?;
        let out = self.output(size)?;
        let pixels = out.height * out.width;
        let values = match &self.kind {
            Kind::Dense(linear) => {
                let plain = self.window.height == 1
                    && self.window.width == 1
                    && self.window.stride == 1
                    && self.window.pads == [0; 4];
                if plain {
                    linear.forward(input, pixels)?
                } else {
                    linear.forward(&self.windows(input, size, out), pixels)?
                }
            }
            Kind::Depthwise { taps, bias } => self.depthwise(input, size, out, taps, bias),
        };
        Ok((values, out))
    }

    /// Each output pixel's window as a row: taps then channels, zeros
    /// where the window passes the input's edge.
    fn windows(&self, input: &[f32], size: Size, out: Size) -> Vec<f32> {
        let Window {
            height,
            width,
            stride,
            pads: [top, left, ..],
        } = self.window;
        let channels = size.channels;
        let row = height * width * channels;
        let mut rows = vec![0.0; out.height * out.width * row];
        rows.par_chunks_mut(out.width * row)
            .enumerate()
            .for_each(|(y, line)| {
                for (x, window) in line.chunks_mut(row).enumerate() {
                    for ky in 0..height {
                        let Some(sy) = (y * stride + ky)
                            .checked_sub(top)
                            .filter(|sy| *sy < size.height)
                        else {
                            continue;
                        };
                        for kx in 0..width {
                            let Some(sx) = (x * stride + kx)
                                .checked_sub(left)
                                .filter(|sx| *sx < size.width)
                            else {
                                continue;
                            };
                            let from = (sy * size.width + sx) * channels;
                            let to = (ky * width + kx) * channels;
                            window[to..to + channels]
                                .copy_from_slice(&input[from..from + channels]);
                        }
                    }
                }
            });
        rows
    }

    fn depthwise(
        &self,
        input: &[f32],
        size: Size,
        out: Size,
        taps: &[f32],
        bias: &[f32],
    ) -> Vec<f32> {
        let Window {
            height,
            width,
            stride,
            pads: [top, left, ..],
        } = self.window;
        let channels = size.channels;
        let mut values = vec![0.0; out.height * out.width * channels];
        values
            .par_chunks_mut(out.width * channels)
            .enumerate()
            .for_each(|(y, line)| {
                for (x, pixel) in line.chunks_mut(channels).enumerate() {
                    pixel.copy_from_slice(bias);
                    for ky in 0..height {
                        let Some(sy) = (y * stride + ky)
                            .checked_sub(top)
                            .filter(|sy| *sy < size.height)
                        else {
                            continue;
                        };
                        for kx in 0..width {
                            let Some(sx) = (x * stride + kx)
                                .checked_sub(left)
                                .filter(|sx| *sx < size.width)
                            else {
                                continue;
                            };
                            let from = (sy * size.width + sx) * channels;
                            let tap = (ky * width + kx) * channels;
                            for ((sum, value), weight) in pixel
                                .iter_mut()
                                .zip(&input[from..from + channels])
                                .zip(&taps[tap..tap + channels])
                            {
                                *sum += value * weight;
                            }
                        }
                    }
                }
            });
        values
    }
}

/// The largest value in each `window` of `input`, a map of `size`, and the
/// output's size. Padding is never the largest.
///
/// # Errors
///
/// [`MlError::Shape`] when `input` is not `size`, or `size` is smaller
/// than the window.
pub fn max_pool(input: &[f32], size: Size, window: Window) -> Result<(Vec<f32>, Size), MlError> {
    size.check(input)?;
    let (height, width) = window.output(size.height, size.width)?;
    let out = Size::new(height, width, size.channels);
    let channels = size.channels;
    let [top, left, ..] = window.pads;
    let mut values = vec![f32::NEG_INFINITY; out.values()?];
    values
        .par_chunks_mut(width * channels)
        .enumerate()
        .for_each(|(y, line)| {
            for (x, pixel) in line.chunks_mut(channels).enumerate() {
                for ky in 0..window.height {
                    let Some(sy) = (y * window.stride + ky)
                        .checked_sub(top)
                        .filter(|sy| *sy < size.height)
                    else {
                        continue;
                    };
                    for kx in 0..window.width {
                        let Some(sx) = (x * window.stride + kx)
                            .checked_sub(left)
                            .filter(|sx| *sx < size.width)
                        else {
                            continue;
                        };
                        let from = (sy * size.width + sx) * channels;
                        for (best, value) in pixel.iter_mut().zip(&input[from..from + channels]) {
                            *best = best.max(*value);
                        }
                    }
                }
            }
        });
    Ok((values, out))
}

/// `input`, a map of `size`, made `factor` times taller and wider by
/// repeating each pixel, as ONNX's `Resize` in `nearest` mode with
/// `asymmetric` coordinates and `floor` rounding does for a whole factor.
///
/// # Errors
///
/// [`MlError::Shape`] when `input` is not `size` or `factor` is 0.
pub fn upsample(input: &[f32], size: Size, factor: usize) -> Result<(Vec<f32>, Size), MlError> {
    size.check(input)?;
    if factor == 0 {
        return Err(MlError::Shape);
    }
    let out = Size::new(size.height * factor, size.width * factor, size.channels);
    let channels = size.channels;
    let mut values = vec![0.0; out.values()?];
    values
        .par_chunks_mut(out.width * channels)
        .enumerate()
        .for_each(|(y, line)| {
            let source = &input[(y / factor) * size.width * channels..][..size.width * channels];
            for (x, pixel) in line.chunks_mut(channels).enumerate() {
                let from = (x / factor) * channels;
                pixel.copy_from_slice(&source[from..from + channels]);
            }
        });
    Ok((values, out))
}

/// `input`, a map of `size`, through a parametric ReLU: a value below zero
/// is multiplied by its channel's `slopes` entry, as ONNX's `PRelu` with a
/// slope per channel.
///
/// # Errors
///
/// [`MlError::Shape`] when `input` is not `size` or there is not one slope
/// per channel.
pub fn prelu(input: &mut [f32], size: Size, slopes: &[f32]) -> Result<(), MlError> {
    size.check(input)?;
    if slopes.len() != size.channels || size.channels == 0 {
        return Err(MlError::Shape);
    }
    input
        .par_chunks_mut(size.width.max(1) * size.channels)
        .for_each(|line| {
            for pixel in line.chunks_mut(size.channels) {
                for (value, slope) in pixel.iter_mut().zip(slopes) {
                    if *value < 0.0 {
                        *value *= slope;
                    }
                }
            }
        });
    Ok(())
}

/// Where each output index along one side reads: the two source indices
/// and the second one's weight, for ONNX's `half_pixel` coordinates.
fn bilinear_taps(input: usize, output: usize) -> Vec<(usize, usize, f32)> {
    let scale = output as f32 / input as f32;
    let last = input - 1;
    (0..output)
        .map(|d| {
            let s = ((d as f32 + 0.5) / scale - 0.5).clamp(0.0, last as f32);
            // Not negative and in range after the clamp.
            let low = (s.floor() as usize).min(last);
            let high = (low + 1).min(last);
            (low, high, s - low as f32)
        })
        .collect()
}

/// `input`, a map of `size`, resized to `height` by `width` by blending
/// its four nearest pixels, as ONNX's `Resize` in `linear` mode with
/// `half_pixel` coordinates does: a source coordinate is
/// `(out + 0.5) / scale - 0.5`, held inside the map.
///
/// # Errors
///
/// [`MlError::Shape`] when `input` is not `size` or either size is empty.
pub fn resize_bilinear(
    input: &[f32],
    size: Size,
    height: usize,
    width: usize,
) -> Result<(Vec<f32>, Size), MlError> {
    size.check(input)?;
    if size.height == 0 || size.width == 0 || height == 0 || width == 0 {
        return Err(MlError::Shape);
    }
    let out = Size::new(height, width, size.channels);
    let channels = size.channels;
    let rows = bilinear_taps(size.height, height);
    let columns = bilinear_taps(size.width, width);
    let line = size.width * channels;
    let mut values = vec![0.0; out.values()?];
    values
        .par_chunks_mut(width * channels.max(1))
        .zip(&rows)
        .for_each(|(target, &(top, bottom, down))| {
            let (top, bottom) = (
                &input[top * line..][..line],
                &input[bottom * line..][..line],
            );
            for (pixel, &(left, right, across)) in target.chunks_mut(channels).zip(&columns) {
                let (l, r) = (left * channels, right * channels);
                for (c, value) in pixel.iter_mut().enumerate() {
                    let upper = top[l + c] + (top[r + c] - top[l + c]) * across;
                    let lower = bottom[l + c] + (bottom[r + c] - bottom[l + c]) * across;
                    *value = upper + (lower - upper) * down;
                }
            }
        });
    Ok((values, out))
}

/// `input`, a map of `size`, with each pixel's channels spread over a
/// `block` by `block` square of pixels, as ONNX's `DepthToSpace` in its
/// `DCR` mode does: the output's channel `c` at row offset `i` and column
/// offset `j` in a square is the input's channel
/// `(i * block + j) * channels / block² + c`. Kept channels last, each
/// input pixel's channels are the square's pixels in rows, side by side.
///
/// # Errors
///
/// [`MlError::Shape`] when `input` is not `size`, `block` is 0, or the
/// channels do not divide by `block²`.
pub fn depth_to_space(
    input: &[f32],
    size: Size,
    block: usize,
) -> Result<(Vec<f32>, Size), MlError> {
    size.check(input)?;
    let square = block.checked_mul(block).ok_or(MlError::Shape)?;
    if block == 0 || size.channels == 0 || !size.channels.is_multiple_of(square) {
        return Err(MlError::Shape);
    }
    let channels = size.channels / square;
    let out = Size::new(size.height * block, size.width * block, channels);
    let mut values = vec![0.0; out.values()?];
    values
        .par_chunks_mut(out.width * channels)
        .enumerate()
        .for_each(|(y, line)| {
            let (row, i) = (y / block, y % block);
            for (x, pixel) in line.chunks_mut(channels).enumerate() {
                let (column, j) = (x / block, x % block);
                let from = (row * size.width + column) * size.channels + (i * block + j) * channels;
                pixel.copy_from_slice(&input[from..from + channels]);
            }
        });
    Ok((values, out))
}

/// `input`, a map of `size`, with zero pixels added at the top, left,
/// bottom and right, as ONNX's `Pad` in its `constant` mode does to the
/// height and width.
///
/// # Errors
///
/// [`MlError::Shape`] when `input` is not `size`.
pub fn pad(input: &[f32], size: Size, pads: [usize; 4]) -> Result<(Vec<f32>, Size), MlError> {
    size.check(input)?;
    let [top, left, bottom, right] = pads;
    let out = Size::new(
        size.height + top + bottom,
        size.width + left + right,
        size.channels,
    );
    let mut values = vec![0.0; out.values()?];
    let line = size.width * size.channels;
    if line > 0 {
        for (y, source) in input.chunks(line).enumerate() {
            let to = ((y + top) * out.width + left) * size.channels;
            values[to..to + line].copy_from_slice(source);
        }
    }
    Ok((values, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain convolution of a channels-first input with an ONNX weight,
    /// one value at a time, channels last out.
    fn reference(
        input: &[f32],
        size: Size,
        weight: &[f32],
        bias: &[f32],
        outputs: usize,
        groups: usize,
        window: Window,
    ) -> (Vec<f32>, Size) {
        let (height, width) = window.output(size.height, size.width).unwrap();
        let per_group = size.channels / groups;
        let outs_per_group = outputs / groups;
        let mut out = vec![0.0; height * width * outputs];
        for o in 0..outputs {
            let group = o / outs_per_group;
            for y in 0..height {
                for x in 0..width {
                    let mut sum = bias[o];
                    for c in 0..per_group {
                        let channel = group * per_group + c;
                        for ky in 0..window.height {
                            for kx in 0..window.width {
                                let sy =
                                    (y * window.stride + ky) as isize - window.pads[0] as isize;
                                let sx =
                                    (x * window.stride + kx) as isize - window.pads[1] as isize;
                                if sy < 0
                                    || sx < 0
                                    || sy as usize >= size.height
                                    || sx as usize >= size.width
                                {
                                    continue;
                                }
                                let at = (sy as usize * size.width + sx as usize) * size.channels
                                    + channel;
                                let w = weight[((o * per_group + c) * window.height + ky)
                                    * window.width
                                    + kx];
                                sum += input[at] * w;
                            }
                        }
                    }
                    out[(y * width + x) * outputs + o] = sum;
                }
            }
        }
        (out, Size::new(height, width, outputs))
    }

    fn values(count: usize, seed: f32) -> Vec<f32> {
        (0..count)
            .map(|i| ((i as f32 * 0.37 + seed).sin() * 1.3).round() / 4.0)
            .collect()
    }

    #[test]
    fn a_dense_convolution_matches_one_value_at_a_time() {
        let size = Size::new(9, 7, 3);
        let input = values(9 * 7 * 3, 0.5);
        for window in [
            Window::square(3, 2, 1),
            Window::square(3, 1, 1),
            Window::square(1, 1, 0),
            Window {
                height: 2,
                width: 3,
                stride: 2,
                pads: [0, 1, 1, 0],
            },
        ] {
            let taps = window.height * window.width;
            let weight = values(5 * 3 * taps, 1.5);
            let bias = values(5, 2.5);
            let conv = Conv2d::new(
                &weight,
                Some(bias.clone()),
                3,
                5,
                1,
                window,
                Precision::Float,
            )
            .unwrap();
            let (got, out) = conv.forward(&input, size).unwrap();
            let (want, want_size) = reference(&input, size, &weight, &bias, 5, 1, window);
            assert_eq!(out, want_size);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-5, "{window:?}: {a} {b}");
            }
        }
    }

    #[test]
    fn a_depthwise_convolution_matches_one_value_at_a_time() {
        let size = Size::new(6, 8, 4);
        let input = values(6 * 8 * 4, 0.1);
        for window in [Window::square(3, 1, 1), Window::square(5, 2, 2)] {
            let taps = window.height * window.width;
            let weight = values(4 * taps, 0.7);
            let bias = values(4, 0.9);
            let conv = Conv2d::new(
                &weight,
                Some(bias.clone()),
                4,
                4,
                4,
                window,
                Precision::Float,
            )
            .unwrap();
            let (got, out) = conv.forward(&input, size).unwrap();
            let (want, want_size) = reference(&input, size, &weight, &bias, 4, 4, window);
            assert_eq!(out, want_size);
            assert_eq!(got, want);
        }
        assert!(
            Conv2d::new(
                &[0.0; 18],
                None,
                4,
                2,
                2,
                Window::square(3, 1, 1),
                Precision::Float
            )
            .is_err(),
            "groups of two are not a kind that runs"
        );
    }

    #[test]
    fn prelu_scales_only_what_is_below_zero_by_its_channel() {
        let size = Size::new(1, 2, 2);
        let mut values = [-2.0, -2.0, 3.0, -4.0];
        prelu(&mut values, size, &[0.5, 0.25]).unwrap();
        assert_eq!(values, [-1.0, -0.5, 3.0, -1.0]);
        assert!(prelu(&mut values, size, &[0.5]).is_err());
    }

    /// ONNX's linear `half_pixel` resize, one value at a time.
    fn bilinear_reference(input: &[f32], size: Size, height: usize, width: usize) -> Vec<f32> {
        let at = |y: usize, x: usize, c: usize| input[(y * size.width + x) * size.channels + c];
        let source = |d: usize, from: usize, to: usize| {
            let s = ((d as f32 + 0.5) * from as f32 / to as f32 - 0.5).max(0.0);
            let low = (s.floor() as usize).min(from - 1);
            (low, (low + 1).min(from - 1), (s - low as f32).min(1.0))
        };
        let mut out = Vec::new();
        for y in 0..height {
            let (y0, y1, dy) = source(y, size.height, height);
            for x in 0..width {
                let (x0, x1, dx) = source(x, size.width, width);
                for c in 0..size.channels {
                    let top = at(y0, x0, c) * (1.0 - dx) + at(y0, x1, c) * dx;
                    let bottom = at(y1, x0, c) * (1.0 - dx) + at(y1, x1, c) * dx;
                    out.push(top * (1.0 - dy) + bottom * dy);
                }
            }
        }
        out
    }

    #[test]
    fn a_bilinear_resize_matches_one_value_at_a_time() {
        let size = Size::new(3, 4, 2);
        let input = values(3 * 4 * 2, 0.3);
        for (height, width) in [(6, 8), (5, 9), (3, 4)] {
            let (got, out) = resize_bilinear(&input, size, height, width).unwrap();
            assert_eq!(out, Size::new(height, width, 2));
            let want = bilinear_reference(&input, size, height, width);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-6, "{height}x{width}: {a} {b}");
            }
        }
        // Doubling: the first output pixel is the first input pixel, the
        // second is three quarters of the first and a quarter of the next.
        let (got, _) = resize_bilinear(&[0.0, 4.0], Size::new(1, 2, 1), 1, 4).unwrap();
        assert_eq!(got, [0.0, 1.0, 3.0, 4.0]);
    }

    #[test]
    fn depth_to_space_spreads_channels_in_dcr_order() {
        // Two by one pixels of eight channels: two output channels over a
        // two by two square each.
        let size = Size::new(1, 2, 8);
        let input: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let (got, out) = depth_to_space(&input, size, 2).unwrap();
        assert_eq!(out, Size::new(2, 4, 2));
        // ONNX: reshape to [b, b, C/b², H, W], move to [C/b², H, b, W, b].
        let mut want = vec![0.0; 16];
        for y in 0..2 {
            for x in 0..4 {
                for c in 0..2 {
                    let (i, j) = (y % 2, x % 2);
                    let source = (x / 2) * 8 + (i * 2 + j) * 2 + c;
                    want[(y * 4 + x) * 2 + c] = input[source];
                }
            }
        }
        assert_eq!(got, want);
        assert!(depth_to_space(&input, size, 3).is_err());
    }

    #[test]
    fn padding_puts_zeros_around_the_map() {
        let (got, out) = pad(&[1.0, 2.0, 3.0, 4.0], Size::new(1, 2, 2), [1, 0, 0, 1]).unwrap();
        assert_eq!(out, Size::new(2, 3, 2));
        assert_eq!(
            got,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0]
        );
    }

    #[test]
    fn pooling_and_upsampling_keep_the_channels_apart() {
        let size = Size::new(2, 4, 2);
        // Channel 0 counts up; channel 1 counts down.
        let input: Vec<f32> = (0..8).flat_map(|i| [i as f32, -(i as f32)]).collect();
        let (pooled, out) = max_pool(&input, size, Window::square(2, 2, 0)).unwrap();
        assert_eq!(out, Size::new(1, 2, 2));
        assert_eq!(pooled, [5.0, 0.0, 7.0, -2.0]);
        let (up, out) = upsample(&pooled, out, 2).unwrap();
        assert_eq!(out, Size::new(2, 4, 2));
        assert_eq!(
            up,
            [
                5.0, 0.0, 5.0, 0.0, 7.0, -2.0, 7.0, -2.0, 5.0, 0.0, 5.0, 0.0, 7.0, -2.0, 7.0, -2.0
            ]
        );
        assert!(max_pool(&input[1..], size, Window::square(2, 2, 0)).is_err());
    }
}
