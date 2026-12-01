//! LaMa's generator (big-lama, Samsung AI Center; code and weights
//! Apache-2.0) on cutlass-ml: the network AI remove fills a hole with.
//!
//! It reads the picture with the hole blanked (0 to 1) and the hole beside
//! it (1 in the hole), and answers the picture filled, 0 to 1. A 7x7
//! convolution and three stride-2 3x3s go down to an eighth of the size
//! with 512 channels; eighteen residual blocks work there; three
//! transposed convolutions come back up and a 7x7 makes the colours, with
//! a sigmoid. Every convolution pads by reflecting the edge, and every
//! batch norm is folded into the convolution before it. About 51 million
//! weights.
//!
//! Each block is two fast Fourier convolutions. Their 512 channels are
//! split: 128 local, 384 global. The local output is a 3x3 over all 512;
//! the global output is a 3x3 over the local channels plus a spectral
//! transform of the global ones: a 1x1 down to 192, then a Fourier unit
//! (the map's 2-D real Fourier transform, a 1x1 over its real and
//! imaginary parts as channels, and the transform back), added back and
//! taken up to 384 by a 1x1. The Fourier unit is why the model sees the
//! whole picture at once: a pattern on one side of the hole carries to
//! the other.
//!
//! The transforms are matrix products with tables of cosines and sines,
//! the way the DFT is written out, so they run on any backend: along the
//! width a real transform (to `w / 2 + 1` frequencies), along the height a
//! complex one, each scaled by one over the root of its length, as
//! PyTorch's `norm="ortho"`. Back, the half spectrum counts twice except
//! its first and (for an even width) its last frequency.

use std::f64::consts::TAU;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Fill, Post, Shape};

use crate::engine::Source;

/// The channels in a block: local, then global.
const DIM: usize = 512;
const LOCAL: usize = 128;
const GLOBAL: usize = DIM - LOCAL;
/// The spectral transform's inner channels.
const SPECTRAL: usize = GLOBAL / 2;
/// The residual blocks.
const BLOCKS: usize = 18;
/// Batch norm's epsilon.
const EPS: f32 = 1e-5;
/// How much the network shrinks a side: what a side must divide by.
pub(crate) const LAMA_MULTIPLE: usize = 8;

/// A batch norm's `scale` and `shift` per channel, from its weight, bias
/// and running mean and variance.
fn norm(weights: &dyn Source, name: &str, c: usize) -> Result<(Vec<f32>, Vec<f32>), MlError> {
    let gamma = weights.get(&format!("{name}.weight"), &[c])?;
    let beta = weights.get(&format!("{name}.bias"), &[c])?;
    let mean = weights.get(&format!("{name}.running_mean"), &[c])?;
    let var = weights.get(&format!("{name}.running_var"), &[c])?;
    let scale: Vec<f32> = (0..c).map(|i| gamma[i] / (var[i] + EPS).sqrt()).collect();
    let shift = (0..c).map(|i| beta[i] - mean[i] * scale[i]).collect();
    Ok((scale, shift))
}

/// `weight` (outputs first) with each output's values times its `scale`.
fn scaled(weight: &[f32], scale: &[f32]) -> Vec<f32> {
    let each = weight.len() / scale.len().max(1);
    weight
        .iter()
        .enumerate()
        .map(|(i, v)| v * scale[i / each])
        .collect()
}

/// A convolution with no bias of its own, its batch norm folded in.
fn conv_norm<B: Backend>(
    b: &mut B,
    spec: ConvSpec,
    weight: &[f32],
    (scale, shift): &(Vec<f32>, Vec<f32>),
    act: Act,
) -> Result<B::Conv, MlError> {
    b.conv_weights(spec, &scaled(weight, scale), Some(shift), Post::act(act))
}

/// A 1x1's weight.
fn pointwise(
    weights: &dyn Source,
    name: &str,
    inputs: usize,
    outputs: usize,
) -> Result<Vec<f32>, MlError> {
    Ok(weights
        .get(&format!("{name}.weight"), &[outputs, inputs, 1, 1])?
        .to_vec())
}

/// The cosine and sine tables of one Fourier unit's size, as backend
/// matrices. Each transform is two products and nothing else: along the
/// height with the map seen as `h` rows of `w c` values, then along the
/// width with each row's `w` by `c` matrix times one table, channels last
/// throughout. A spectrum's channels are every real part, then every
/// imaginary one.
struct Tables<B: Backend> {
    h: usize,
    w: usize,
    /// `2 h` by `h`: for each height frequency its cosines, then its
    /// sines.
    forward_h: B::Tensor,
    /// `2 (w/2 + 1)` by `2 w`: for each width frequency its real part,
    /// then its imaginary, from the height step's two parts of a row.
    forward_w: B::Tensor,
    /// `2 w` by `2 (w/2 + 1)`: a row's spectrum back to the two parts of
    /// a complex row.
    back_w: B::Tensor,
    /// `h` by `2 h`: the real part of the complex rows summed back.
    back_h: B::Tensor,
}

impl<B: Backend> Tables<B> {
    fn new(b: &mut B, h: usize, w: usize) -> Result<Self, MlError> {
        let half = w / 2 + 1;
        let (rh, rw) = (1.0 / (h as f64).sqrt(), 1.0 / (w as f64).sqrt());
        let angle = |k: usize, x: usize, n: usize| TAU * ((k * x) % n) as f64 / n as f64;
        // Along the height: A = Σ x e^(-iθ) = cos part - i sin part.
        let mut forward_h = vec![0.0_f32; 2 * h * h];
        for k in 0..h {
            for y in 0..h {
                let a = angle(k, y, h);
                forward_h[(2 * k) * h + y] = (a.cos() * rh) as f32;
                forward_h[(2 * k + 1) * h + y] = (a.sin() * rh) as f32;
            }
        }
        // Along the width: X = Σ (Ac - i As)(cos φ - i sin φ)
        //   = Σ (Ac cos φ - As sin φ) - i Σ (Ac sin φ + As cos φ).
        let mut forward_w = vec![0.0_f32; 2 * half * 2 * w];
        for k in 0..half {
            for x in 0..w {
                let a = angle(k, x, w);
                let (c, s) = ((a.cos() * rw) as f32, (a.sin() * rw) as f32);
                let (re, im) = (2 * k * 2 * w, (2 * k + 1) * 2 * w);
                forward_w[re + x] = c;
                forward_w[re + w + x] = -s;
                forward_w[im + x] = -s;
                forward_w[im + w + x] = -c;
            }
        }
        // Back along the width, each frequency but the first (and the
        // last of an even width) counted twice for the half not kept:
        // P = Σ t (Gr + i Gi)(cos φ + i sin φ).
        let mut back_w = vec![0.0_f32; 2 * w * 2 * half];
        for x in 0..w {
            for k in 0..half {
                let twice = if k == 0 || (w.is_multiple_of(2) && k == w / 2) {
                    1.0
                } else {
                    2.0
                };
                let a = angle(k, x, w);
                let (c, s) = ((a.cos() * rw * twice) as f32, (a.sin() * rw * twice) as f32);
                let (re, im) = (x * 2 * half, (w + x) * 2 * half);
                back_w[re + 2 * k] = c;
                back_w[re + 2 * k + 1] = -s;
                back_w[im + 2 * k] = s;
                back_w[im + 2 * k + 1] = c;
            }
        }
        // Back along the height, the real part: Σ (Pr cos θ - Pi sin θ).
        let mut back_h = vec![0.0_f32; h * 2 * h];
        for y in 0..h {
            for k in 0..h {
                let a = angle(k, y, h);
                back_h[y * 2 * h + 2 * k] = (a.cos() * rh) as f32;
                back_h[y * 2 * h + 2 * k + 1] = (-a.sin() * rh) as f32;
            }
        }
        Ok(Self {
            h,
            w,
            forward_h: b.tensor(&forward_h, Shape::new(1, 1, 2 * h, h))?,
            forward_w: b.tensor(&forward_w, Shape::new(1, 1, 2 * half, 2 * w))?,
            back_w: b.tensor(&back_w, Shape::new(1, 1, 2 * w, 2 * half))?,
            back_h: b.tensor(&back_h, Shape::new(1, 1, h, 2 * h))?,
        })
    }

    /// `x` (`n` by `h` by `w` by `c`) in frequencies: `n` by `h` by
    /// `w/2 + 1` by `2 c`, every channel's real part, then every
    /// imaginary part.
    fn spectrum(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        let (h, w, c, n) = (self.h, self.w, s.c, s.n);
        if (s.h, s.w) != (h, w) {
            return Err(MlError::Shape);
        }
        let half = w / 2 + 1;
        let columns = b.reshape(x, Shape::new(n, 1, h, w * c))?;
        let along = b.matmul(&self.forward_h, &columns, false)?;
        let rows = b.reshape(&along, Shape::new(n, h, 2 * w, c))?;
        let both = b.matmul(&self.forward_w, &rows, false)?;
        b.reshape(&both, Shape::new(n, h, half, 2 * c))
    }

    /// [`Tables::spectrum`] undone: `n` by `h` by `w` by `c`.
    fn picture(&self, b: &mut B, f: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(f);
        let (h, w, c, n) = (self.h, self.w, s.c / 2, s.n);
        let half = w / 2 + 1;
        if (s.h, s.w, s.c) != (h, half, 2 * c) {
            return Err(MlError::Shape);
        }
        let rows = b.reshape(f, Shape::new(n, h, 2 * half, c))?;
        let along = b.matmul(&self.back_w, &rows, false)?;
        let columns = b.reshape(&along, Shape::new(n, 1, 2 * h, w * c))?;
        let back = b.matmul(&self.back_h, &columns, false)?;
        b.reshape(&back, Shape::new(n, h, w, c))
    }
}

/// The Fourier unit's 1x1 (outputs first) and norm with PyTorch's
/// channels, each channel's real part then its imaginary, moved to every
/// real part then every imaginary part, as [`Tables`] lays a spectrum out.
fn blocked(
    weight: &[f32],
    (scale, shift): &(Vec<f32>, Vec<f32>),
    c: usize,
) -> (Vec<f32>, (Vec<f32>, Vec<f32>)) {
    let from = |j: usize| (j % c) * 2 + j / c;
    let both = 2 * c;
    let weight = (0..both * both)
        .map(|at| weight[from(at / both) * both + from(at % both)])
        .collect();
    let scale = (0..both).map(|j| scale[from(j)]).collect();
    let shift = (0..both).map(|j| shift[from(j)]).collect();
    (weight, (scale, shift))
}

/// One fast Fourier convolution with its norms and ReLUs, on 512
/// channels.
struct Ffc<B: Backend> {
    /// 3x3 over all channels to the local ones.
    local: B::Conv,
    /// 3x3 over the local channels to the global ones, the spectral
    /// transform added before its ReLU.
    to_global: B::Conv,
    /// The spectral transform: 1x1 down, the Fourier unit's 1x1, 1x1 up
    /// (times the global norm's scale).
    down: B::Conv,
    unit: B::Conv,
    up: B::Conv,
}

impl<B: Backend> Ffc<B> {
    fn new(b: &mut B, weights: &dyn Source, name: &str) -> Result<Self, MlError> {
        let ffc = format!("{name}.ffc");
        let l2l = weights.get(&format!("{ffc}.convl2l.weight"), &[LOCAL, LOCAL, 3, 3])?;
        let g2l = weights.get(&format!("{ffc}.convg2l.weight"), &[LOCAL, GLOBAL, 3, 3])?;
        let mut local = Vec::with_capacity(LOCAL * DIM * 9);
        for o in 0..LOCAL {
            local.extend_from_slice(&l2l[o * LOCAL * 9..(o + 1) * LOCAL * 9]);
            local.extend_from_slice(&g2l[o * GLOBAL * 9..(o + 1) * GLOBAL * 9]);
        }
        let bn_l = norm(weights, &format!("{name}.bn_l"), LOCAL)?;
        let bn_g = norm(weights, &format!("{name}.bn_g"), GLOBAL)?;
        let l2g = weights.get(&format!("{ffc}.convl2g.weight"), &[GLOBAL, LOCAL, 3, 3])?;
        let g2g = format!("{ffc}.convg2g");
        let down = pointwise(weights, &format!("{g2g}.conv1.0"), GLOBAL, SPECTRAL)?;
        let down_bn = norm(weights, &format!("{g2g}.conv1.1"), SPECTRAL)?;
        let unit = pointwise(
            weights,
            &format!("{g2g}.fu.conv_layer"),
            2 * SPECTRAL,
            2 * SPECTRAL,
        )?;
        let unit_bn = norm(weights, &format!("{g2g}.fu.bn"), 2 * SPECTRAL)?;
        let (unit, unit_bn) = blocked(&unit, &unit_bn, SPECTRAL);
        let up = pointwise(weights, &format!("{g2g}.conv2"), SPECTRAL, GLOBAL)?;
        Ok(Self {
            local: conv_norm(
                b,
                ConvSpec::square(DIM, LOCAL, 3, 1, 0),
                &local,
                &bn_l,
                Act::Relu,
            )?,
            to_global: conv_norm(
                b,
                ConvSpec::square(LOCAL, GLOBAL, 3, 1, 0),
                l2g,
                &bn_g,
                Act::Relu,
            )?,
            down: conv_norm(
                b,
                ConvSpec::square(GLOBAL, SPECTRAL, 1, 1, 0),
                &down,
                &down_bn,
                Act::Relu,
            )?,
            unit: conv_norm(
                b,
                ConvSpec::square(2 * SPECTRAL, 2 * SPECTRAL, 1, 1, 0),
                &unit,
                &unit_bn,
                Act::Relu,
            )?,
            up: b.conv_weights(
                ConvSpec::square(SPECTRAL, GLOBAL, 1, 1, 0),
                &scaled(&up, &bn_g.0),
                None,
                Post::default(),
            )?,
        })
    }

    fn forward(&self, b: &mut B, x: &B::Tensor, tables: &Tables<B>) -> Result<B::Tensor, MlError> {
        let padded = b.pad(x, [1, 1, 1, 1], Fill::Reflect)?;
        let out_l = b.conv(&self.local, &padded, None)?;
        let global = b.channels(x, LOCAL, GLOBAL)?;
        let down = b.conv(&self.down, &global, None)?;
        let spectrum = tables.spectrum(b, &down)?;
        let spectrum = b.conv(&self.unit, &spectrum, None)?;
        let unit = tables.picture(b, &spectrum)?;
        let sum = b.binary(Binary::Add, &down, &unit)?;
        let spectral = b.conv(&self.up, &sum, None)?;
        let local_in = b.channels(&padded, 0, LOCAL)?;
        let out_g = b.conv(&self.to_global, &local_in, Some(&spectral))?;
        b.concat(&[&out_l, &out_g])
    }
}

/// LaMa's generator, built on one backend.
pub(crate) struct Lama<B: Backend> {
    first: B::Conv,
    downs: [B::Conv; 3],
    blocks: Vec<[Ffc<B>; 2]>,
    ups: [B::Conv; 3],
    last: B::Conv,
}

impl<B: Backend> Lama<B> {
    /// The generator from `weights` named as in big-lama's checkpoint
    /// under `generator.model.`.
    pub(crate) fn new(b: &mut B, weights: &dyn Source) -> Result<Self, MlError> {
        let at = |i: usize| format!("model.{i}");
        let first = conv_norm(
            b,
            ConvSpec::square(4, 64, 7, 1, 0),
            weights.get(&format!("{}.ffc.convl2l.weight", at(1)), &[64, 4, 7, 7])?,
            &norm(weights, &format!("{}.bn_l", at(1)), 64)?,
            Act::Relu,
        )?;
        let mut downs = Vec::with_capacity(3);
        for (i, (inputs, outputs)) in [(64, 128), (128, 256)].into_iter().enumerate() {
            downs.push(conv_norm(
                b,
                ConvSpec::square(inputs, outputs, 3, 2, 0),
                weights.get(
                    &format!("{}.ffc.convl2l.weight", at(2 + i)),
                    &[outputs, inputs, 3, 3],
                )?,
                &norm(weights, &format!("{}.bn_l", at(2 + i)), outputs)?,
                Act::Relu,
            )?);
        }
        // The last way down makes the local and global channels at once.
        let l = weights.get(
            &format!("{}.ffc.convl2l.weight", at(4)),
            &[LOCAL, 256, 3, 3],
        )?;
        let g = weights.get(
            &format!("{}.ffc.convl2g.weight", at(4)),
            &[GLOBAL, 256, 3, 3],
        )?;
        let (bn_l, bn_g) = (
            norm(weights, &format!("{}.bn_l", at(4)), LOCAL)?,
            norm(weights, &format!("{}.bn_g", at(4)), GLOBAL)?,
        );
        let both: Vec<f32> = l.iter().chain(g).copied().collect();
        let scale: Vec<f32> = bn_l.0.iter().chain(&bn_g.0).copied().collect();
        let shift: Vec<f32> = bn_l.1.iter().chain(&bn_g.1).copied().collect();
        downs.push(conv_norm(
            b,
            ConvSpec::square(256, DIM, 3, 2, 0),
            &both,
            &(scale, shift),
            Act::Relu,
        )?);
        let mut blocks = Vec::with_capacity(BLOCKS);
        for i in 0..BLOCKS {
            let name = at(5 + i);
            blocks.push([
                Ffc::new(b, weights, &format!("{name}.conv1"))?,
                Ffc::new(b, weights, &format!("{name}.conv2"))?,
            ]);
        }
        // The way up, after the concat at 23: transposed 3x3s by two, each
        // with a bias and a batch norm.
        let mut ups = Vec::with_capacity(3);
        for (i, (inputs, outputs)) in [(512, 256), (256, 128), (128, 64)].into_iter().enumerate() {
            let conv = 24 + 3 * i;
            let weight = weights.get(&format!("{}.weight", at(conv)), &[inputs, outputs, 3, 3])?;
            let bias = weights.get(&format!("{}.bias", at(conv)), &[outputs])?;
            let (scale, shift) = norm(weights, &at(conv + 1), outputs)?;
            // A transposed weight is inputs first: scale along its outputs.
            let folded: Vec<f32> = weight
                .iter()
                .enumerate()
                .map(|(j, v)| v * scale[(j / 9) % outputs])
                .collect();
            let shift: Vec<f32> = (0..outputs)
                .map(|o| bias[o] * scale[o] + shift[o])
                .collect();
            let spec = ConvSpec {
                // PyTorch's padding 1 with an output padding of 1: one cut
                // from the top and left only.
                pads: [1, 1, 0, 0],
                ..ConvSpec::transposed(inputs, outputs, 3, 2, 0)
            };
            ups.push(b.conv_weights(spec, &folded, Some(&shift), Post::act(Act::Relu))?);
        }
        let last = b.conv_weights(
            ConvSpec::square(64, 3, 7, 1, 0),
            weights.get(&format!("{}.weight", at(34)), &[3, 64, 7, 7])?,
            Some(weights.get(&format!("{}.bias", at(34)), &[3])?),
            Post::act(Act::Sigmoid),
        )?;
        let into = |v: Vec<B::Conv>| -> Result<[B::Conv; 3], MlError> {
            v.try_into().map_err(|_| MlError::Shape)
        };
        Ok(Self {
            first,
            downs: into(downs)?,
            blocks,
            ups: into(ups)?,
            last,
        })
    }

    /// The filled picture for `x`: `n` by `h` by `w` by 4 (the picture
    /// with the hole zeroed, 0 to 1, then the hole), each side a multiple
    /// of [`LAMA_MULTIPLE`]. Answers `n` by `h` by `w` by 3, 0 to 1.
    pub(crate) fn forward(&self, b: &mut B, x: &B::Tensor) -> Result<B::Tensor, MlError> {
        let s = b.shape(x);
        if s.c != 4
            || !s.h.is_multiple_of(LAMA_MULTIPLE)
            || !s.w.is_multiple_of(LAMA_MULTIPLE)
            || s.h == 0
            || s.w == 0
        {
            return Err(MlError::Shape);
        }
        let padded = b.pad(x, [3, 3, 3, 3], Fill::Reflect)?;
        let mut y = b.conv(&self.first, &padded, None)?;
        for down in &self.downs {
            let padded = b.pad(&y, [1, 1, 1, 1], Fill::Reflect)?;
            y = b.conv(down, &padded, None)?;
        }
        let tables = Tables::new(b, s.h / LAMA_MULTIPLE, s.w / LAMA_MULTIPLE)?;
        for [one, two] in &self.blocks {
            let z = one.forward(b, &y, &tables)?;
            let z = two.forward(b, &z, &tables)?;
            y = b.binary(Binary::Add, &y, &z)?;
        }
        for up in &self.ups {
            y = b.conv(up, &y, None)?;
        }
        let padded = b.pad(&y, [3, 3, 3, 3], Fill::Reflect)?;
        b.conv(&self.last, &padded, None)
    }
}

#[cfg(test)]
mod tests;
