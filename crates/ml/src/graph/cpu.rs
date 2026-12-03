//! [`Backend`] on the CPU: maps are `Vec<f32>`s behind an `Arc`, and the
//! work is split across rayon's threads.
//!
//! A convolution lays each output pixel's window out as a row, taps then
//! channels, a strip of rows at a time so the rows stay small, and
//! multiplies the strip by the packed weight; a depthwise one is a loop
//! over the window. A transposed one multiplies each input pixel by the
//! weight and gathers each output pixel's taps from those products.

use std::sync::Arc;

use rayon::prelude::*;

use super::{Act, Backend, Binary, ConvSpec, Fill, Outside, Post, Resize, Shape};
use crate::float::product_threads;
use crate::{Matrix, MlError, softmax_rows};

/// Output pixels laid out at once by a convolution, so a strip of rows
/// stays a few tens of megabytes.
const STRIP: usize = 8192;

/// The CPU backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cpu;

/// A map on the CPU.
#[derive(Clone, Debug)]
pub struct CpuTensor {
    shape: Shape,
    values: Arc<Vec<f32>>,
}

impl CpuTensor {
    fn new(shape: Shape, values: Vec<f32>) -> Result<Self, MlError> {
        if shape.len()? != values.len() {
            return Err(MlError::Shape);
        }
        Ok(Self {
            shape,
            values: Arc::new(values),
        })
    }

    /// Its values.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

enum Kind {
    /// A packed weight per group, `taps * inputs` rows by outputs.
    Dense(Vec<Matrix>),
    /// Weights by tap then channel.
    Depthwise(Vec<f32>),
    /// `inputs` rows by `taps * outputs`.
    Transposed(Matrix),
}

/// A convolution's weights on the CPU.
pub struct CpuConv {
    spec: ConvSpec,
    kind: Kind,
    bias: Vec<f32>,
    post: Post,
}

impl CpuConv {
    /// Bias, scale, residual, then the activation, on `out`'s channels.
    fn finish(&self, out: &mut [f32], residual: Option<&[f32]>) {
        let c = self.spec.outputs;
        let slopes = self.post.slopes.as_deref();
        let scale = self.post.scale.as_deref();
        let act = self.post.act;
        let bias = &self.bias;
        out.par_chunks_mut(c * 64)
            .enumerate()
            .for_each(|(chunk, values)| {
                let base = chunk * c * 64;
                for (i, value) in values.iter_mut().enumerate() {
                    let channel = i % c;
                    let mut v = *value + bias[channel];
                    if let Some(scale) = scale {
                        v *= scale[channel];
                    }
                    if let Some(residual) = residual {
                        v += residual[base + i];
                    }
                    *value = act.apply(v, slopes.map_or(0.0, |s| s[channel]));
                }
            });
    }
}

fn taps(spec: ConvSpec) -> usize {
    spec.kernel.0 * spec.kernel.1
}

impl Cpu {
    fn dense(&self, conv: &CpuConv, packed: &[Matrix], x: &CpuTensor, out: Shape) -> Vec<f32> {
        let spec = conv.spec;
        let s = x.shape;
        let groups = spec.groups;
        let cin = spec.inputs / groups;
        let cout = spec.outputs / groups;
        let row = taps(spec) * cin;
        let pixels = out.pixels();
        let plain = spec.kernel == (1, 1) && spec.stride == (1, 1) && spec.pads == [0; 4];
        let mut values = vec![0.0; pixels * spec.outputs];
        let mut strip = Vec::new();
        let mut sums = Vec::new();
        for first in (0..pixels).step_by(STRIP) {
            let count = STRIP.min(pixels - first);
            for (group, matrix) in packed.iter().enumerate() {
                let rows: &[f32] = if plain && groups == 1 {
                    &x.values[first * cin..(first + count) * cin]
                } else {
                    strip.clear();
                    strip.resize(count * row, 0.0);
                    let place = Place {
                        s,
                        spec,
                        out,
                        channel: group * cin,
                        count: cin,
                        first,
                    };
                    windows(&x.values, place, &mut strip);
                    &strip
                };
                if groups == 1 {
                    product_threads(
                        rows,
                        count,
                        matrix,
                        &mut values[first * cout..(first + count) * cout],
                    );
                } else {
                    sums.clear();
                    sums.resize(count * cout, 0.0);
                    product_threads(rows, count, matrix, &mut sums);
                    for (pixel, sum) in sums.chunks(cout).enumerate() {
                        let at = (first + pixel) * spec.outputs + group * cout;
                        values[at..at + cout].copy_from_slice(sum);
                    }
                }
            }
        }
        values
    }

    fn depthwise(spec: ConvSpec, taps_by_channel: &[f32], x: &CpuTensor, out: Shape) -> Vec<f32> {
        let s = x.shape;
        let c = s.c;
        let (kh, kw) = spec.kernel;
        let (sh, sw) = spec.stride;
        let (dh, dw) = spec.dilation;
        let [top, left, ..] = spec.pads;
        let mut values = vec![0.0; out.len().unwrap_or(0)];
        values
            .par_chunks_mut(out.w * c)
            .enumerate()
            .for_each(|(line, row)| {
                let (n, y) = (line / out.h, line % out.h);
                for (x_out, pixel) in row.chunks_mut(c).enumerate() {
                    for ky in 0..kh {
                        let Some(sy) = (y * sh + ky * dh).checked_sub(top).filter(|v| *v < s.h)
                        else {
                            continue;
                        };
                        for kx in 0..kw {
                            let Some(sx) = (x_out * sw + kx * dw)
                                .checked_sub(left)
                                .filter(|v| *v < s.w)
                            else {
                                continue;
                            };
                            let from = ((n * s.h + sy) * s.w + sx) * c;
                            let tap = (ky * kw + kx) * c;
                            for ((sum, value), weight) in pixel
                                .iter_mut()
                                .zip(&x.values[from..from + c])
                                .zip(&taps_by_channel[tap..tap + c])
                            {
                                *sum += value * weight;
                            }
                        }
                    }
                }
            });
        values
    }

    fn transposed(spec: ConvSpec, matrix: &Matrix, x: &CpuTensor, out: Shape) -> Vec<f32> {
        let s = x.shape;
        let (kh, kw) = spec.kernel;
        let (sh, sw) = spec.stride;
        let (dh, dw) = spec.dilation;
        let [top, left, ..] = spec.pads;
        let cout = spec.outputs;
        let width = kh * kw * cout;
        let mut cols = vec![0.0; s.pixels() * width];
        product_threads(&x.values, s.pixels(), matrix, &mut cols);
        let mut values = vec![0.0; out.len().unwrap_or(0)];
        values
            .par_chunks_mut(out.w * cout)
            .enumerate()
            .for_each(|(line, row)| {
                let (n, oy) = (line / out.h, line % out.h);
                for (ox, pixel) in row.chunks_mut(cout).enumerate() {
                    for ky in 0..kh {
                        let Some(reach) = (oy + top).checked_sub(ky * dh) else {
                            continue;
                        };
                        if reach % sh != 0 || reach / sh >= s.h {
                            continue;
                        }
                        let iy = reach / sh;
                        for kx in 0..kw {
                            let Some(reach) = (ox + left).checked_sub(kx * dw) else {
                                continue;
                            };
                            if reach % sw != 0 || reach / sw >= s.w {
                                continue;
                            }
                            let ix = reach / sw;
                            let from = ((n * s.h + iy) * s.w + ix) * width + (ky * kw + kx) * cout;
                            for (sum, value) in pixel.iter_mut().zip(&cols[from..from + cout]) {
                                *sum += value;
                            }
                        }
                    }
                }
            });
        values
    }
}

/// Which windows [`windows`] lays out: output pixels `first..` of `out`,
/// over channels `channel..channel + count` of an `s` map.
#[derive(Clone, Copy)]
struct Place {
    s: Shape,
    spec: ConvSpec,
    out: Shape,
    channel: usize,
    count: usize,
    first: usize,
}

/// Each of [`Place`]'s pixels' windows as a row: taps then channels,
/// zeros past the edge.
fn windows(x: &[f32], place: Place, strip: &mut [f32]) {
    let Place {
        s,
        spec,
        out,
        channel,
        count,
        first,
    } = place;
    let (kh, kw) = spec.kernel;
    let (sh, sw) = spec.stride;
    let (dh, dw) = spec.dilation;
    let [top, left, ..] = spec.pads;
    let row = kh * kw * count;
    strip
        .par_chunks_mut(row)
        .enumerate()
        .for_each(|(i, window)| {
            let pixel = first + i;
            let n = pixel / (out.h * out.w);
            let y = pixel / out.w % out.h;
            let x_out = pixel % out.w;
            for ky in 0..kh {
                let Some(sy) = (y * sh + ky * dh).checked_sub(top).filter(|v| *v < s.h) else {
                    continue;
                };
                for kx in 0..kw {
                    let Some(sx) = (x_out * sw + kx * dw)
                        .checked_sub(left)
                        .filter(|v| *v < s.w)
                    else {
                        continue;
                    };
                    let from = ((n * s.h + sy) * s.w + sx) * s.c + channel;
                    let to = (ky * kw + kx) * count;
                    window[to..to + count].copy_from_slice(&x[from..from + count]);
                }
            }
        });
}

/// The sides of `a` and `b` spread over each other, as
/// [`Backend::binary`] spreads them.
///
/// # Errors
///
/// [`MlError::Shape`] when a side is neither equal nor 1 in one of them.
pub fn spread(a: Shape, b: Shape) -> Result<Shape, MlError> {
    let mut out = [0; 4];
    for (i, (x, y)) in a.dims().into_iter().zip(b.dims()).enumerate() {
        out[i] = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(MlError::Shape);
        };
    }
    Ok(Shape::new(out[0], out[1], out[2], out[3]))
}

/// The place in a map of `from` of the value at `at` in a map of `to`
/// that it is spread over.
fn spread_index(at: usize, to: Shape, from: Shape) -> usize {
    let c = at % to.c;
    let w = at / to.c % to.w;
    let h = at / (to.c * to.w) % to.h;
    let n = at / (to.c * to.w * to.h);
    let pick = |i: usize, side: usize| if side == 1 { 0 } else { i };
    ((pick(n, from.n) * from.h + pick(h, from.h)) * from.w + pick(w, from.w)) * from.c
        + pick(c, from.c)
}

/// Bilinear sample of channel run `c` at `(y, x)` in image `n`, zero past
/// the edge (the corners outside count 0).
fn bilinear_zero(x: &[f32], s: Shape, n: usize, y: f32, xf: f32, out: &mut [f32], weight: f32) {
    let y0 = y.floor();
    let x0 = xf.floor();
    let (ly, lx) = (y - y0, xf - x0);
    for (dy, wy) in [(0.0, 1.0 - ly), (1.0, ly)] {
        for (dx, wx) in [(0.0, 1.0 - lx), (1.0, lx)] {
            let (yy, xx) = (y0 + dy, x0 + dx);
            if yy < 0.0 || xx < 0.0 || yy >= s.h as f32 || xx >= s.w as f32 {
                continue;
            }
            let at = ((n * s.h + yy as usize) * s.w + xx as usize) * s.c;
            let k = wy * wx * weight;
            for (o, v) in out.iter_mut().zip(&x[at..at + s.c]) {
                *o += k * v;
            }
        }
    }
}

/// The two source indices and the second's weight for each of `size`
/// outputs read from `input`.
fn linear_taps(input: usize, size: usize, align_corners: bool) -> Vec<(usize, usize, f32)> {
    let last = input.saturating_sub(1);
    (0..size)
        .map(|d| {
            let s = if align_corners {
                if size > 1 {
                    d as f32 * last as f32 / (size - 1) as f32
                } else {
                    0.0
                }
            } else {
                ((d as f32 + 0.5) * input as f32 / size as f32 - 0.5).max(0.0)
            };
            let low = (s.floor() as usize).min(last);
            let high = (low + 1).min(last);
            (low, high, s - low as f32)
        })
        .collect()
}

/// Four source indices and weights for each of `size` outputs, cubic.
fn cubic_taps(input: usize, size: usize, a: f32) -> Vec<([usize; 4], [f32; 4])> {
    let last = input.saturating_sub(1) as isize;
    let cubic = |t: f32| -> [f32; 4] {
        let near = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        let far = |x: f32| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
        [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
    };
    (0..size)
        .map(|d| {
            let s = (d as f32 + 0.5) * input as f32 / size as f32 - 0.5;
            let base = s.floor();
            let t = s - base;
            let base = base as isize;
            let at = |k: isize| (base + k).clamp(0, last) as usize;
            ([at(-1), at(0), at(1), at(2)], cubic(t))
        })
        .collect()
}

impl Backend for Cpu {
    type Tensor = CpuTensor;
    type Conv = CpuConv;

    fn shape(&self, t: &CpuTensor) -> Shape {
        t.shape
    }

    fn tensor(&mut self, values: &[f32], shape: Shape) -> Result<CpuTensor, MlError> {
        CpuTensor::new(shape, values.to_vec())
    }

    fn read(&mut self, t: &CpuTensor) -> Result<Vec<f32>, MlError> {
        Ok(t.values.to_vec())
    }

    fn reshape(&mut self, t: &CpuTensor, shape: Shape) -> Result<CpuTensor, MlError> {
        if shape.len()? != t.values.len() {
            return Err(MlError::Shape);
        }
        Ok(CpuTensor {
            shape,
            values: Arc::clone(&t.values),
        })
    }

    fn conv_weights(
        &mut self,
        spec: ConvSpec,
        weight: &[f32],
        bias: Option<&[f32]>,
        post: Post,
    ) -> Result<CpuConv, MlError> {
        spec.check(weight, bias, &post)?;
        let taps = taps(spec);
        let groups = spec.groups;
        let kind = if spec.transposed {
            if groups != 1 {
                return Err(MlError::Shape);
            }
            let cout = spec.outputs;
            // Stored inputs * outputs * taps; a row here is an input's
            // taps then outputs.
            Kind::Transposed(Matrix::from_fn(spec.inputs, taps * cout, |ic, col| {
                let (tap, oc) = (col / cout, col % cout);
                weight[(ic * cout + oc) * taps + tap]
            }))
        } else if groups == spec.inputs && groups == spec.outputs && groups > 1 {
            let c = spec.inputs;
            let mut packed = vec![0.0; weight.len()];
            for (channel, filter) in weight.chunks(taps).enumerate() {
                for (tap, value) in filter.iter().enumerate() {
                    packed[tap * c + channel] = *value;
                }
            }
            Kind::Depthwise(packed)
        } else {
            let cin = spec.inputs / groups;
            let cout = spec.outputs / groups;
            Kind::Dense(
                (0..groups)
                    .map(|g| {
                        Matrix::from_fn(taps * cin, cout, |row, oc| {
                            let (tap, ic) = (row / cin, row % cin);
                            weight[((g * cout + oc) * cin + ic) * taps + tap]
                        })
                    })
                    .collect(),
            )
        };
        Ok(CpuConv {
            spec,
            kind,
            bias: bias.map_or_else(|| vec![0.0; spec.outputs], <[f32]>::to_vec),
            post,
        })
    }

    fn conv(
        &mut self,
        conv: &CpuConv,
        x: &CpuTensor,
        residual: Option<&CpuTensor>,
    ) -> Result<CpuTensor, MlError> {
        let spec = conv.spec;
        if x.shape.c != spec.inputs {
            return Err(MlError::Shape);
        }
        let (h, w) = spec.output(x.shape.h, x.shape.w)?;
        let out = Shape::new(x.shape.n, h, w, spec.outputs);
        if residual.is_some_and(|r| r.shape != out) {
            return Err(MlError::Shape);
        }
        let mut values = match &conv.kind {
            Kind::Dense(packed) => self.dense(conv, packed, x, out),
            Kind::Depthwise(taps) => Self::depthwise(spec, taps, x, out),
            Kind::Transposed(matrix) => Self::transposed(spec, matrix, x, out),
        };
        conv.finish(&mut values, residual.map(|r| r.values.as_slice()));
        CpuTensor::new(out, values)
    }

    fn deform(
        &mut self,
        conv: &CpuConv,
        x: &CpuTensor,
        offsets: &CpuTensor,
        mask: &CpuTensor,
    ) -> Result<CpuTensor, MlError> {
        let spec = conv.spec;
        let Kind::Dense(packed) = &conv.kind else {
            return Err(MlError::Shape);
        };
        let [matrix] = packed.as_slice() else {
            return Err(MlError::Shape);
        };
        let s = x.shape;
        let (h, w) = spec.output(s.h, s.w)?;
        let out = Shape::new(s.n, h, w, spec.outputs);
        let taps = taps(spec);
        if s.c != spec.inputs
            || offsets.shape != Shape::new(s.n, h, w, 2 * taps)
            || mask.shape != Shape::new(s.n, h, w, taps)
        {
            return Err(MlError::Shape);
        }
        let (kh, kw) = spec.kernel;
        let (sh, sw) = spec.stride;
        let (dh, dw) = spec.dilation;
        let [top, left, ..] = spec.pads;
        let row = taps * s.c;
        let pixels = out.pixels();
        let mut values = vec![0.0; pixels * spec.outputs];
        let mut strip = Vec::new();
        for first in (0..pixels).step_by(STRIP) {
            let count = STRIP.min(pixels - first);
            strip.clear();
            strip.resize(count * row, 0.0);
            strip
                .par_chunks_mut(row)
                .enumerate()
                .for_each(|(i, window)| {
                    let pixel = first + i;
                    let n = pixel / (h * w);
                    let (y, xo) = (pixel / w % h, pixel % w);
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let k = ky * kw + kx;
                            let dy = offsets.values[pixel * 2 * taps + 2 * k];
                            let dx = offsets.values[pixel * 2 * taps + 2 * k + 1];
                            let m = mask.values[pixel * taps + k];
                            let sy = (y * sh + ky * dh) as f32 - top as f32 + dy;
                            let sx = (xo * sw + kx * dw) as f32 - left as f32 + dx;
                            if sy <= -1.0 || sx <= -1.0 || sy >= s.h as f32 || sx >= s.w as f32 {
                                continue;
                            }
                            bilinear_zero(
                                &x.values,
                                s,
                                n,
                                sy,
                                sx,
                                &mut window[k * s.c..(k + 1) * s.c],
                                m,
                            );
                        }
                    }
                });
            product_threads(
                &strip,
                count,
                matrix,
                &mut values[first * spec.outputs..(first + count) * spec.outputs],
            );
        }
        conv.finish(&mut values, None);
        CpuTensor::new(out, values)
    }

    fn binary(&mut self, op: Binary, a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor, MlError> {
        let out = spread(a.shape, b.shape)?;
        let len = out.len()?;
        let mut values = vec![0.0; len];
        if a.shape == out && b.shape == out {
            values
                .par_iter_mut()
                .zip(a.values.par_iter().zip(b.values.par_iter()))
                .for_each(|(o, (x, y))| *o = op.apply(*x, *y));
        } else {
            values.par_iter_mut().enumerate().for_each(|(i, o)| {
                *o = op.apply(
                    a.values[spread_index(i, out, a.shape)],
                    b.values[spread_index(i, out, b.shape)],
                );
            });
        }
        CpuTensor::new(out, values)
    }

    fn unary(&mut self, act: Act, x: &CpuTensor) -> Result<CpuTensor, MlError> {
        if act == Act::Prelu {
            return Err(MlError::Shape);
        }
        let values = x.values.par_iter().map(|v| act.apply(*v, 0.0)).collect();
        CpuTensor::new(x.shape, values)
    }

    fn matmul(
        &mut self,
        a: &CpuTensor,
        b: &CpuTensor,
        b_transposed: bool,
    ) -> Result<CpuTensor, MlError> {
        let (sa, sb) = (a.shape, b.shape);
        let (m, k) = (sa.w, sa.c);
        let (kb, n) = if b_transposed {
            (sb.c, sb.w)
        } else {
            (sb.w, sb.c)
        };
        if k != kb {
            return Err(MlError::Shape);
        }
        // One `a` for each of `b`'s.
        if sa.n * sa.h == 1 && sb.n * sb.h > 1 {
            let out = Shape::new(sb.n, sb.h, m, n);
            let mut values = vec![0.0; out.len()?];
            if m * n * k > 0 {
                values
                    .par_chunks_mut(m * n)
                    .enumerate()
                    .try_for_each(|(batch, c)| {
                        let base = batch * sb.w * sb.c;
                        let matrix = Matrix::from_fn(k, n, |row, col| {
                            if b_transposed {
                                b.values[base + col * k + row]
                            } else {
                                b.values[base + row * n + col]
                            }
                        });
                        crate::product(&a.values[..m * k], m, &matrix, c)
                    })?;
            }
            return CpuTensor::new(out, values);
        }
        if !(sb.n == sa.n || sb.n == 1) || !(sb.h == sa.h || sb.h == 1) {
            return Err(MlError::Shape);
        }
        let out = Shape::new(sa.n, sa.h, m, n);
        let mut values = vec![0.0; out.len()?];
        let batches = sa.n * sa.h;
        let b_index = |batch: usize| {
            let (bn, bh) = (batch / sa.h, batch % sa.h);
            let bn = if sb.n == 1 { 0 } else { bn };
            let bh = if sb.h == 1 { 0 } else { bh };
            bn * sb.h + bh
        };
        let pack = |batch: usize| {
            let base = b_index(batch) * sb.w * sb.c;
            Matrix::from_fn(k, n, |row, col| {
                if b_transposed {
                    b.values[base + col * k + row]
                } else {
                    b.values[base + row * n + col]
                }
            })
        };
        if m * n * k == 0 {
            return CpuTensor::new(out, values);
        }
        if batches == 1 || sb.n * sb.h == 1 {
            let shared = (sb.n * sb.h == 1).then(|| pack(0));
            for batch in 0..batches {
                let own;
                let matrix = if let Some(shared) = &shared {
                    shared
                } else {
                    own = pack(batch);
                    &own
                };
                product_threads(
                    &a.values[batch * m * k..(batch + 1) * m * k],
                    m,
                    matrix,
                    &mut values[batch * m * n..(batch + 1) * m * n],
                );
            }
        } else {
            values
                .par_chunks_mut(m * n)
                .enumerate()
                .try_for_each(|(batch, c)| {
                    crate::product(
                        &a.values[batch * m * k..(batch + 1) * m * k],
                        m,
                        &pack(batch),
                        c,
                    )
                })?;
        }
        CpuTensor::new(out, values)
    }

    fn softmax(&mut self, x: &CpuTensor) -> Result<CpuTensor, MlError> {
        let mut values = x.values.to_vec();
        if x.shape.c > 0 {
            values
                .par_chunks_mut(x.shape.c * 64)
                .try_for_each(|chunk| softmax_rows(chunk, x.shape.c))?;
        }
        CpuTensor::new(x.shape, values)
    }

    fn layer_norm(
        &mut self,
        x: &CpuTensor,
        weight: &CpuTensor,
        bias: &CpuTensor,
        eps: f32,
    ) -> Result<CpuTensor, MlError> {
        if weight.values.len() != x.shape.c || bias.values.len() != x.shape.c {
            return Err(MlError::Shape);
        }
        CpuTensor::new(
            x.shape,
            crate::layer_norm(&x.values, &weight.values, &bias.values, eps)?,
        )
    }

    fn l2_normalize(&mut self, x: &CpuTensor, eps: f32) -> Result<CpuTensor, MlError> {
        let c = x.shape.c.max(1);
        let mut values = x.values.to_vec();
        values.par_chunks_mut(c).for_each(|row| {
            let length = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
            for v in row {
                *v /= length;
            }
        });
        CpuTensor::new(x.shape, values)
    }

    fn group_norm(&mut self, x: &CpuTensor, groups: usize, eps: f32) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        if groups == 0 || !s.c.is_multiple_of(groups) {
            return Err(MlError::Shape);
        }
        let per = s.c / groups;
        let plane = s.h * s.w;
        let mut values = x.values.to_vec();
        let stats: Vec<(f32, f32)> = (0..s.n * groups)
            .into_par_iter()
            .map(|i| {
                let (n, g) = (i / groups, i % groups);
                let mut sum = 0.0f64;
                let mut squares = 0.0f64;
                for p in 0..plane {
                    let at = (n * plane + p) * s.c + g * per;
                    for v in &x.values[at..at + per] {
                        sum += f64::from(*v);
                        squares += f64::from(*v) * f64::from(*v);
                    }
                }
                let count = (plane * per) as f64;
                let mean = sum / count;
                let var = (squares / count - mean * mean).max(0.0);
                (mean as f32, (var as f32 + eps).sqrt().recip())
            })
            .collect();
        values
            .par_chunks_mut(s.c.max(1))
            .enumerate()
            .for_each(|(pixel, row)| {
                let n = pixel / plane.max(1);
                for (channel, v) in row.iter_mut().enumerate() {
                    let (mean, scale) = stats[n * groups + channel / per];
                    *v = (*v - mean) * scale;
                }
            });
        CpuTensor::new(s, values)
    }

    fn mean_pool(
        &mut self,
        x: &CpuTensor,
        out_h: usize,
        out_w: usize,
    ) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        if out_h == 0 || out_w == 0 || s.h == 0 || s.w == 0 {
            return Err(MlError::Shape);
        }
        let out = Shape::new(s.n, out_h, out_w, s.c);
        let mut values = vec![0.0; out.len()?];
        values
            .par_chunks_mut(s.c.max(1))
            .enumerate()
            .for_each(|(pixel, row)| {
                let n = pixel / (out_h * out_w);
                let (y, xo) = (pixel / out_w % out_h, pixel % out_w);
                let (y0, y1) = (y * s.h / out_h, ((y + 1) * s.h).div_ceil(out_h));
                let (x0, x1) = (xo * s.w / out_w, ((xo + 1) * s.w).div_ceil(out_w));
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let at = ((n * s.h + sy) * s.w + sx) * s.c;
                        for (o, v) in row.iter_mut().zip(&x.values[at..at + s.c]) {
                            *o += v;
                        }
                    }
                }
                let count = ((y1 - y0) * (x1 - x0)) as f32;
                for o in row {
                    *o /= count;
                }
            });
        CpuTensor::new(out, values)
    }

    fn max_pool(
        &mut self,
        x: &CpuTensor,
        kernel: (usize, usize),
        stride: (usize, usize),
        pads: [usize; 4],
    ) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        let spec = ConvSpec {
            kernel,
            stride,
            pads,
            ..ConvSpec::square(s.c, s.c, 1, 1, 0)
        };
        let (h, w) = spec.output(s.h, s.w)?;
        let out = Shape::new(s.n, h, w, s.c);
        let mut values = vec![f32::NEG_INFINITY; out.len()?];
        values
            .par_chunks_mut(s.c.max(1))
            .enumerate()
            .for_each(|(pixel, row)| {
                let n = pixel / (h * w);
                let (y, xo) = (pixel / w % h, pixel % w);
                for ky in 0..kernel.0 {
                    let Some(sy) = (y * stride.0 + ky)
                        .checked_sub(pads[0])
                        .filter(|v| *v < s.h)
                    else {
                        continue;
                    };
                    for kx in 0..kernel.1 {
                        let Some(sx) = (xo * stride.1 + kx)
                            .checked_sub(pads[1])
                            .filter(|v| *v < s.w)
                        else {
                            continue;
                        };
                        let at = ((n * s.h + sy) * s.w + sx) * s.c;
                        for (o, v) in row.iter_mut().zip(&x.values[at..at + s.c]) {
                            *o = o.max(*v);
                        }
                    }
                }
            });
        CpuTensor::new(out, values)
    }

    fn resize(
        &mut self,
        x: &CpuTensor,
        h: usize,
        w: usize,
        mode: Resize,
    ) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        if h == 0 || w == 0 || s.h == 0 || s.w == 0 {
            return Err(MlError::Shape);
        }
        let out = Shape::new(s.n, h, w, s.c);
        let c = s.c;
        let mut values = vec![0.0; out.len()?];
        let at = |n: usize, y: usize, xx: usize| ((n * s.h + y) * s.w + xx) * c;
        match mode {
            Resize::Nearest => {
                values
                    .par_chunks_mut(c.max(1))
                    .enumerate()
                    .for_each(|(pixel, row)| {
                        let n = pixel / (h * w);
                        let (y, xo) = (pixel / w % h, pixel % w);
                        let sy =
                            ((y as f32 * (s.h as f32 / h as f32)).floor() as usize).min(s.h - 1);
                        let sx =
                            ((xo as f32 * (s.w as f32 / w as f32)).floor() as usize).min(s.w - 1);
                        let from = at(n, sy, sx);
                        row.copy_from_slice(&x.values[from..from + c]);
                    });
            }
            Resize::Bilinear { align_corners } => {
                let rows = linear_taps(s.h, h, align_corners);
                let cols = linear_taps(s.w, w, align_corners);
                values
                    .par_chunks_mut(c.max(1))
                    .enumerate()
                    .for_each(|(pixel, row)| {
                        let n = pixel / (h * w);
                        let (y0, y1, ly) = rows[pixel / w % h];
                        let (x0, x1, lx) = cols[pixel % w];
                        let (a, b, cc, d) =
                            (at(n, y0, x0), at(n, y0, x1), at(n, y1, x0), at(n, y1, x1));
                        for (i, o) in row.iter_mut().enumerate() {
                            let top = x.values[a + i] + (x.values[b + i] - x.values[a + i]) * lx;
                            let bottom =
                                x.values[cc + i] + (x.values[d + i] - x.values[cc + i]) * lx;
                            *o = top + (bottom - top) * ly;
                        }
                    });
            }
            Resize::Bicubic { a } => {
                let rows = cubic_taps(s.h, h, a);
                let cols = cubic_taps(s.w, w, a);
                values
                    .par_chunks_mut(c.max(1))
                    .enumerate()
                    .for_each(|(pixel, row)| {
                        let n = pixel / (h * w);
                        let (ys, wy) = rows[pixel / w % h];
                        let (xs, wx) = cols[pixel % w];
                        for (j, sy) in ys.iter().enumerate() {
                            for (i, sx) in xs.iter().enumerate() {
                                let k = wy[j] * wx[i];
                                let from = at(n, *sy, *sx);
                                for (o, v) in row.iter_mut().zip(&x.values[from..from + c]) {
                                    *o += k * v;
                                }
                            }
                        }
                    });
            }
        }
        CpuTensor::new(out, values)
    }

    fn permute(
        &mut self,
        x: &CpuTensor,
        dims: [usize; 6],
        order: [usize; 6],
        shape: Shape,
    ) -> Result<CpuTensor, MlError> {
        let len = x.values.len();
        let mut seen = [false; 6];
        for o in order {
            if o >= 6 || seen[o] {
                return Err(MlError::Shape);
            }
            seen[o] = true;
        }
        if dims.iter().try_fold(1usize, |a, d| a.checked_mul(*d)) != Some(len)
            || shape.len()? != len
        {
            return Err(MlError::Shape);
        }
        let mut strides = [1usize; 6];
        for i in (0..5).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        let out_dims = order.map(|o| dims[o]);
        let out_strides = order.map(|o| strides[o]);
        let mut values = vec![0.0; len];
        values.par_iter_mut().enumerate().for_each(|(i, v)| {
            let mut rest = i;
            let mut from = 0;
            for side in (0..6).rev() {
                from += rest % out_dims[side] * out_strides[side];
                rest /= out_dims[side];
            }
            *v = x.values[from];
        });
        CpuTensor::new(shape, values)
    }

    fn concat(&mut self, parts: &[&CpuTensor]) -> Result<CpuTensor, MlError> {
        let Some(first) = parts.first() else {
            return Err(MlError::Shape);
        };
        let s = first.shape;
        if parts
            .iter()
            .any(|p| (p.shape.n, p.shape.h, p.shape.w) != (s.n, s.h, s.w))
        {
            return Err(MlError::Shape);
        }
        let c: usize = parts.iter().map(|p| p.shape.c).sum();
        let out = Shape::new(s.n, s.h, s.w, c);
        let mut values = vec![0.0; out.len()?];
        if c > 0 {
            values
                .par_chunks_mut(c)
                .enumerate()
                .for_each(|(pixel, row)| {
                    let mut at = 0;
                    for p in parts {
                        let pc = p.shape.c;
                        row[at..at + pc].copy_from_slice(&p.values[pixel * pc..(pixel + 1) * pc]);
                        at += pc;
                    }
                });
        }
        CpuTensor::new(out, values)
    }

    fn channels(
        &mut self,
        x: &CpuTensor,
        first: usize,
        count: usize,
    ) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        if first + count > s.c {
            return Err(MlError::Shape);
        }
        let out = Shape::new(s.n, s.h, s.w, count);
        let mut values = vec![0.0; out.len()?];
        if count > 0 {
            values
                .par_chunks_mut(count)
                .enumerate()
                .for_each(|(pixel, row)| {
                    let at = pixel * s.c + first;
                    row.copy_from_slice(&x.values[at..at + count]);
                });
        }
        CpuTensor::new(out, values)
    }

    fn pad(&mut self, x: &CpuTensor, pads: [usize; 4], fill: Fill) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        let [top, left, bottom, right] = pads;
        if fill == Fill::Reflect && (top >= s.h || bottom >= s.h || left >= s.w || right >= s.w) {
            return Err(MlError::Shape);
        }
        if fill != Fill::Zeros && (s.h == 0 || s.w == 0) {
            return Err(MlError::Shape);
        }
        let out = Shape::new(s.n, s.h + top + bottom, s.w + left + right, s.c);
        let source = |i: usize, before: usize, side: usize| -> Option<usize> {
            let i = i as isize - before as isize;
            let last = side as isize - 1;
            match fill {
                Fill::Zeros => (0..=last).contains(&i).then_some(i as usize),
                Fill::Edge => Some(i.clamp(0, last) as usize),
                Fill::Reflect => {
                    let r = if i < 0 {
                        -i
                    } else if i > last {
                        2 * last - i
                    } else {
                        i
                    };
                    Some(r as usize)
                }
            }
        };
        let mut values = vec![0.0; out.len()?];
        values
            .par_chunks_mut(s.c.max(1))
            .enumerate()
            .for_each(|(pixel, row)| {
                let n = pixel / (out.h * out.w);
                let (y, xo) = (pixel / out.w % out.h, pixel % out.w);
                if let (Some(sy), Some(sx)) = (source(y, top, s.h), source(xo, left, s.w)) {
                    let at = ((n * s.h + sy) * s.w + sx) * s.c;
                    row.copy_from_slice(&x.values[at..at + s.c]);
                }
            });
        CpuTensor::new(out, values)
    }

    fn crop(
        &mut self,
        x: &CpuTensor,
        top: usize,
        left: usize,
        h: usize,
        w: usize,
    ) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        if top + h > s.h || left + w > s.w {
            return Err(MlError::Shape);
        }
        let out = Shape::new(s.n, h, w, s.c);
        let mut values = vec![0.0; out.len()?];
        if s.c > 0 && w > 0 {
            values
                .par_chunks_mut(w * s.c)
                .enumerate()
                .for_each(|(line, row)| {
                    let (n, y) = (line / h, line % h);
                    let at = ((n * s.h + top + y) * s.w + left) * s.c;
                    row.copy_from_slice(&x.values[at..at + w * s.c]);
                });
        }
        CpuTensor::new(out, values)
    }

    fn roll(&mut self, x: &CpuTensor, down: isize, across: isize) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        if s.h == 0 || s.w == 0 {
            return Ok(x.clone());
        }
        let (h, w) = (s.h as isize, s.w as isize);
        let mut values = vec![0.0; x.values.len()];
        values
            .par_chunks_mut(s.c.max(1))
            .enumerate()
            .for_each(|(pixel, row)| {
                let n = pixel / (s.h * s.w);
                let (y, xo) = ((pixel / s.w % s.h) as isize, (pixel % s.w) as isize);
                let sy = (y - down).rem_euclid(h) as usize;
                let sx = (xo - across).rem_euclid(w) as usize;
                let at = ((n * s.h + sy) * s.w + sx) * s.c;
                row.copy_from_slice(&x.values[at..at + s.c]);
            });
        CpuTensor::new(s, values)
    }

    fn grid_sample(
        &mut self,
        x: &CpuTensor,
        grid: &CpuTensor,
        align_corners: bool,
        outside: Outside,
    ) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        let g = grid.shape;
        if g.c != 2 || g.n != s.n || s.h == 0 || s.w == 0 {
            return Err(MlError::Shape);
        }
        let out = Shape::new(s.n, g.h, g.w, s.c);
        let mut values = vec![0.0; out.len()?];
        let unnormal = |v: f32, side: usize| {
            if align_corners {
                (v + 1.0) / 2.0 * (side as f32 - 1.0)
            } else {
                ((v + 1.0) * side as f32 - 1.0) / 2.0
            }
        };
        values
            .par_chunks_mut(s.c.max(1))
            .enumerate()
            .for_each(|(pixel, row)| {
                let n = pixel / (g.h * g.w);
                let mut sx = unnormal(grid.values[pixel * 2], s.w);
                let mut sy = unnormal(grid.values[pixel * 2 + 1], s.h);
                if outside == Outside::Border {
                    sx = sx.clamp(0.0, s.w as f32 - 1.0);
                    sy = sy.clamp(0.0, s.h as f32 - 1.0);
                }
                bilinear_zero(&x.values, s, n, sy, sx, row, 1.0);
            });
        CpuTensor::new(out, values)
    }

    fn rotary(
        &mut self,
        x: &CpuTensor,
        cos: &CpuTensor,
        sin: &CpuTensor,
    ) -> Result<CpuTensor, MlError> {
        let s = x.shape;
        if !s.c.is_multiple_of(2) || cos.shape != sin.shape {
            return Err(MlError::Shape);
        }
        let half = Shape::new(s.n, s.h, s.w, s.c / 2);
        if spread(half, cos.shape)? != half {
            return Err(MlError::Shape);
        }
        let mut values = x.values.to_vec();
        values.par_chunks_mut(2).enumerate().for_each(|(pair, v)| {
            let at = spread_index(pair, half, cos.shape);
            let (c, sn) = (cos.values[at], sin.values[at]);
            let (a, b) = (v[0], v[1]);
            v[0] = a * c - b * sn;
            v[1] = b * c + a * sn;
        });
        CpuTensor::new(s, values)
    }
}
