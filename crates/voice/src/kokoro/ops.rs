//! The layers Kokoro is made of, on sequences kept time-major: `t` rows of
//! `c` channels, so a time step's channels sit side by side and a layer
//! over every step is one matrix product on `cutlass-ml`.

use cutlass_ml::weights::Weights;
use cutlass_ml::{Linear, MlError, Precision};
use rayon::prelude::*;

/// Output rows a convolution lays out at once, so its rows stay a few
/// tens of megabytes on a long clip.
const STRIP: usize = 4096;

/// A sequence: `t` steps of `c` channels.
#[derive(Clone, Debug, PartialEq)]
pub struct Seq {
    pub t: usize,
    pub c: usize,
    pub data: Vec<f32>,
}

impl Seq {
    /// `data` as `t` steps of `c`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when it is not that long.
    pub fn new(t: usize, c: usize, data: Vec<f32>) -> Result<Self, MlError> {
        if t.checked_mul(c) != Some(data.len()) {
            return Err(MlError::Shape);
        }
        Ok(Self { t, c, data })
    }

    /// Zeros.
    #[must_use]
    pub fn zeros(t: usize, c: usize) -> Self {
        Self {
            t,
            c,
            data: vec![0.0; t * c],
        }
    }

    /// Step `i`'s channels.
    #[must_use]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.c..(i + 1) * self.c]
    }

    /// Sequences of the same length side by side along the channels.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when their lengths differ.
    pub fn concat(parts: &[&Self]) -> Result<Self, MlError> {
        let t = parts.first().map_or(0, |p| p.t);
        if parts.iter().any(|p| p.t != t) {
            return Err(MlError::Shape);
        }
        let c = parts.iter().map(|p| p.c).sum();
        let mut data = Vec::with_capacity(t * c);
        for i in 0..t {
            for part in parts {
                data.extend_from_slice(part.row(i));
            }
        }
        Ok(Self { t, c, data })
    }

    /// Channels `first..first + count`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] past its channels.
    pub fn channels(&self, first: usize, count: usize) -> Result<Self, MlError> {
        if first + count > self.c {
            return Err(MlError::Shape);
        }
        let mut data = Vec::with_capacity(self.t * count);
        for i in 0..self.t {
            data.extend_from_slice(&self.row(i)[first..first + count]);
        }
        Ok(Self {
            t: self.t,
            c: count,
            data,
        })
    }

    /// Each step repeated twice, as PyTorch's nearest upsampling by two.
    #[must_use]
    pub fn twice(&self) -> Self {
        let mut data = Vec::with_capacity(self.data.len() * 2);
        for i in 0..self.t {
            data.extend_from_slice(self.row(i));
            data.extend_from_slice(self.row(i));
        }
        Self {
            t: self.t * 2,
            c: self.c,
            data,
        }
    }

    /// `f` on every value.
    pub fn map(&mut self, f: impl Fn(f32) -> f32 + Sync) {
        self.data.par_iter_mut().for_each(|v| *v = f(*v));
    }

    /// `other` added, value by value.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the shapes differ.
    pub fn add(&mut self, other: &Self) -> Result<(), MlError> {
        if (self.t, self.c) != (other.t, other.c) {
            return Err(MlError::Shape);
        }
        self.data
            .par_iter_mut()
            .zip(&other.data)
            .for_each(|(a, b)| *a += b);
        Ok(())
    }
}

/// PyTorch's leaky ReLU.
pub fn leaky(slope: f32) -> impl Fn(f32) -> f32 + Sync {
    move |x| if x < 0.0 { x * slope } else { x }
}

/// The weight of a weight-normed layer, `g * v / |v|`, the norm taken
/// over everything but the first side; or the plain `weight` when there
/// is no `weight_v`.
///
/// # Errors
///
/// [`MlError::File`] when neither form is there with `shape`.
pub fn normed(weights: &Weights, name: &str, shape: &[usize]) -> Result<Vec<f32>, MlError> {
    let Ok(v) = weights.get(&format!("{name}.weight_v"), shape) else {
        return weights
            .get(&format!("{name}.weight"), shape)
            .map(<[f32]>::to_vec);
    };
    let g = weights.get(
        &format!("{name}.weight_g"),
        &[shape[0], 1, 1][..shape.len()],
    )?;
    let each = v.len() / shape[0];
    let mut out = Vec::with_capacity(v.len());
    for (row, g) in v.chunks(each).zip(g) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        out.extend(row.iter().map(|x| x * g / norm));
    }
    Ok(out)
}

/// A linear layer `name.weight` (`outputs` by `inputs`) with its bias.
///
/// # Errors
///
/// [`MlError::File`] when either is missing or the wrong shape.
pub fn linear(
    weights: &Weights,
    name: &str,
    outputs: usize,
    inputs: usize,
) -> Result<Linear, MlError> {
    Linear::new(
        weights.get(&format!("{name}.weight"), &[outputs, inputs])?,
        Some(weights.get(&format!("{name}.bias"), &[outputs])?.to_vec()),
        outputs,
        inputs,
        Precision::Float,
    )
}

/// A one-dimensional convolution.
pub struct Conv1d {
    inputs: usize,
    taps: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    /// Rows of `taps * inputs` (tap, then channel) to the outputs.
    layer: Linear,
}

impl Conv1d {
    /// `name`'s weights, weight-normed or not, with `bias` when it has
    /// one.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        weights: &Weights,
        name: &str,
        inputs: usize,
        outputs: usize,
        taps: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        bias: bool,
    ) -> Result<Self, MlError> {
        let w = normed(weights, name, &[outputs, inputs, taps])?;
        let bias = if bias {
            Some(weights.get(&format!("{name}.bias"), &[outputs])?.to_vec())
        } else {
            None
        };
        Self::new(&w, bias, inputs, outputs, taps, stride, pad, dilation)
    }

    /// From a weight stored as PyTorch stores it, `outputs * inputs *
    /// taps`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the sizes do not agree.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weight: &[f32],
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
        taps: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
    ) -> Result<Self, MlError> {
        if weight.len() != outputs * inputs * taps || stride == 0 || taps == 0 {
            return Err(MlError::Shape);
        }
        let row = taps * inputs;
        let mut packed = vec![0.0; outputs * row];
        for oc in 0..outputs {
            for ic in 0..inputs {
                for tap in 0..taps {
                    packed[oc * row + tap * inputs + ic] = weight[(oc * inputs + ic) * taps + tap];
                }
            }
        }
        Ok(Self {
            inputs,
            taps,
            stride,
            pad,
            dilation,
            layer: Linear::new(&packed, bias, outputs, row, Precision::Float)?,
        })
    }

    /// The convolution over `x`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `x` has other channels or is too short.
    pub fn forward(&self, x: &Seq) -> Result<Seq, MlError> {
        if x.c != self.inputs {
            return Err(MlError::Shape);
        }
        let reach = self.dilation * (self.taps - 1) + 1;
        let padded = x.t + 2 * self.pad;
        if padded < reach {
            return Err(MlError::Shape);
        }
        let t = (padded - reach) / self.stride + 1;
        let outputs = self.layer.outputs();
        let row = self.taps * self.inputs;
        let plain = self.taps == 1 && self.stride == 1 && self.pad == 0;
        if plain {
            return Seq::new(t, outputs, self.layer.forward(&x.data, t)?);
        }
        let mut data = Vec::with_capacity(t * outputs);
        let mut strip = Vec::new();
        for first in (0..t).step_by(STRIP) {
            let count = STRIP.min(t - first);
            strip.clear();
            strip.resize(count * row, 0.0);
            strip.par_chunks_mut(row).enumerate().for_each(|(i, out)| {
                let o = first + i;
                for tap in 0..self.taps {
                    let at = (o * self.stride + tap * self.dilation).checked_sub(self.pad);
                    if let Some(src) = at.filter(|src| *src < x.t) {
                        out[tap * self.inputs..(tap + 1) * self.inputs].copy_from_slice(x.row(src));
                    }
                }
            });
            data.extend(self.layer.forward(&strip, count)?);
        }
        Seq::new(t, outputs, data)
    }
}

/// A one-dimensional transposed convolution, one group.
pub struct ConvTranspose1d {
    outputs: usize,
    taps: usize,
    stride: usize,
    pad: usize,
    /// The inputs to `taps * outputs` (tap, then channel).
    layer: Linear,
    bias: Vec<f32>,
}

impl ConvTranspose1d {
    /// `name`'s weight-normed weight, stored `inputs * outputs * taps`,
    /// and its bias.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn load(
        weights: &Weights,
        name: &str,
        inputs: usize,
        outputs: usize,
        taps: usize,
        stride: usize,
        pad: usize,
    ) -> Result<Self, MlError> {
        let w = normed(weights, name, &[inputs, outputs, taps])?;
        let bias = weights.get(&format!("{name}.bias"), &[outputs])?.to_vec();
        let wide = taps * outputs;
        let mut packed = vec![0.0; wide * inputs];
        for ic in 0..inputs {
            for oc in 0..outputs {
                for tap in 0..taps {
                    packed[(tap * outputs + oc) * inputs + ic] =
                        w[(ic * outputs + oc) * taps + tap];
                }
            }
        }
        Ok(Self {
            outputs,
            taps,
            stride,
            pad,
            layer: Linear::new(&packed, None, wide, inputs, Precision::Float)?,
            bias,
        })
    }

    /// The transposed convolution over `x`: `(t - 1) * stride - 2 * pad +
    /// taps` steps.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `x` has other channels or is empty.
    pub fn forward(&self, x: &Seq) -> Result<Seq, MlError> {
        if x.t == 0 {
            return Err(MlError::Shape);
        }
        let products = self.layer.forward(&x.data, x.t)?;
        let full = (x.t - 1) * self.stride + self.taps;
        let t = full.checked_sub(2 * self.pad).ok_or(MlError::Shape)?;
        let c = self.outputs;
        let wide = self.taps * c;
        let mut data = self.bias.repeat(t);
        // Each output step gathers the inputs whose window covers it.
        data.par_chunks_mut(c).enumerate().for_each(|(o, out)| {
            let at = o + self.pad;
            let last = at / self.stride;
            let first = (at + 1).saturating_sub(self.taps).div_ceil(self.stride);
            for i in first..=last.min(x.t - 1) {
                let tap = at - i * self.stride;
                let from = &products[i * wide + tap * c..i * wide + (tap + 1) * c];
                for (o, v) in out.iter_mut().zip(from) {
                    *o += v;
                }
            }
        });
        Seq::new(t, c, data)
    }
}

/// A transposed convolution with one group per channel, window 3, stride
/// 2, padding 1 and one more step at the end: twice as long.
pub struct Spread {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Spread {
    /// `name`'s weight-normed weight (`channels * 1 * 3`) and bias.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when either is missing or the wrong shape.
    pub fn load(weights: &Weights, name: &str, channels: usize) -> Result<Self, MlError> {
        Ok(Self {
            weight: normed(weights, name, &[channels, 1, 3])?,
            bias: weights.get(&format!("{name}.bias"), &[channels])?.to_vec(),
        })
    }

    /// `x` twice as long.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `x` has other channels.
    pub fn forward(&self, x: &Seq) -> Result<Seq, MlError> {
        let c = self.bias.len();
        if x.c != c {
            return Err(MlError::Shape);
        }
        let t = x.t * 2;
        let mut data = self.bias.repeat(t);
        for i in 0..x.t {
            for tap in 0..3 {
                let Some(o) = (i * 2 + tap).checked_sub(1).filter(|o| *o < t) else {
                    continue;
                };
                for ch in 0..c {
                    data[o * c + ch] += x.data[i * c + ch] * self.weight[ch * 3 + tap];
                }
            }
        }
        Seq::new(t, c, data)
    }
}

/// A bidirectional one-layer LSTM, PyTorch's gate order (input, forget,
/// cell, output).
pub struct Lstm {
    hidden: usize,
    /// Input to the gates of both directions, both biases folded in.
    forward_in: Linear,
    backward_in: Linear,
    /// The recurrent weights turned: `hidden` rows of `4 * hidden`.
    forward_hh: Vec<f32>,
    backward_hh: Vec<f32>,
}

impl Lstm {
    /// `name`'s weights for `inputs` wide steps and `hidden` units each way.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn load(
        weights: &Weights,
        name: &str,
        inputs: usize,
        hidden: usize,
    ) -> Result<Self, MlError> {
        let gates = 4 * hidden;
        let side = |suffix: &str| -> Result<(Linear, Vec<f32>), MlError> {
            let w_ih = weights.get(&format!("{name}.weight_ih_l0{suffix}"), &[gates, inputs])?;
            let w_hh = weights.get(&format!("{name}.weight_hh_l0{suffix}"), &[gates, hidden])?;
            let b_ih = weights.get(&format!("{name}.bias_ih_l0{suffix}"), &[gates])?;
            let b_hh = weights.get(&format!("{name}.bias_hh_l0{suffix}"), &[gates])?;
            let bias = b_ih.iter().zip(b_hh).map(|(a, b)| a + b).collect();
            let layer = Linear::new(w_ih, Some(bias), gates, inputs, Precision::Float)?;
            let mut turned = vec![0.0; hidden * gates];
            for g in 0..gates {
                for h in 0..hidden {
                    turned[h * gates + g] = w_hh[g * hidden + h];
                }
            }
            Ok((layer, turned))
        };
        let (forward_in, forward_hh) = side("")?;
        let (backward_in, backward_hh) = side("_reverse")?;
        Ok(Self {
            hidden,
            forward_in,
            backward_in,
            forward_hh,
            backward_hh,
        })
    }

    /// Both directions over `x`, side by side: `2 * hidden` channels.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `x` has other channels.
    pub fn forward(&self, x: &Seq) -> Result<Seq, MlError> {
        let (forward, backward) = rayon::join(
            || self.direction(x, &self.forward_in, &self.forward_hh, false),
            || self.direction(x, &self.backward_in, &self.backward_hh, true),
        );
        Seq::concat(&[&forward?, &backward?])
    }

    fn direction(
        &self,
        x: &Seq,
        input: &Linear,
        turned: &[f32],
        reverse: bool,
    ) -> Result<Seq, MlError> {
        let h_len = self.hidden;
        let gates = 4 * h_len;
        let projected = input.forward(&x.data, x.t)?;
        let mut out = Seq::zeros(x.t, h_len);
        let mut h = vec![0.0f32; h_len];
        let mut c = vec![0.0; h_len];
        let mut sums = vec![0.0; gates];
        for step in 0..x.t {
            let i = if reverse { x.t - 1 - step } else { step };
            sums.copy_from_slice(&projected[i * gates..(i + 1) * gates]);
            for (k, &hk) in h.iter().enumerate() {
                if hk == 0.0 {
                    continue;
                }
                for (sum, w) in sums.iter_mut().zip(&turned[k * gates..(k + 1) * gates]) {
                    *sum = hk.mul_add(*w, *sum);
                }
            }
            for j in 0..h_len {
                let input_gate = cutlass_ml::sigmoid(sums[j]);
                let forget = cutlass_ml::sigmoid(sums[h_len + j]);
                let cell = sums[2 * h_len + j].tanh();
                let output = cutlass_ml::sigmoid(sums[3 * h_len + j]);
                c[j] = forget.mul_add(c[j], input_gate * cell);
                h[j] = output * c[j].tanh();
            }
            out.data[i * h_len..(i + 1) * h_len].copy_from_slice(&h);
        }
        Ok(out)
    }
}

/// Instance norm over time per channel (no scale of its own), then the
/// style's `1 + gamma` and `beta`: StyleTTS 2's `AdaIN1d`.
pub struct AdaIn {
    fc: Linear,
    channels: usize,
}

impl AdaIn {
    /// `name.fc`, from a style of `style` values to `2 * channels`.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when it is missing or the wrong shape.
    pub fn load(
        weights: &Weights,
        name: &str,
        style: usize,
        channels: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            fc: linear(weights, &format!("{name}.fc"), 2 * channels, style)?,
            channels,
        })
    }

    /// `x` normed and styled by `s`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `x` or `s` is the wrong size.
    pub fn forward(&self, x: &Seq, s: &[f32]) -> Result<Seq, MlError> {
        let c = self.channels;
        if x.c != c || x.t == 0 {
            return Err(MlError::Shape);
        }
        let h = self.fc.forward(s, 1)?;
        let (gamma, beta) = h.split_at(c);
        let t = x.t as f32;
        let mut mean = vec![0.0f32; c];
        for i in 0..x.t {
            for (m, v) in mean.iter_mut().zip(x.row(i)) {
                *m += v;
            }
        }
        mean.iter_mut().for_each(|m| *m /= t);
        let mut var = vec![0.0f32; c];
        for i in 0..x.t {
            for ((s, v), m) in var.iter_mut().zip(x.row(i)).zip(&mean) {
                let d = v - m;
                *s = d.mul_add(d, *s);
            }
        }
        let scale: Vec<f32> = var
            .iter()
            .zip(gamma)
            .map(|(v, g)| (1.0 + g) / (v / t + 1e-5).sqrt())
            .collect();
        let mut out = x.clone();
        out.data.par_chunks_mut(c).for_each(|row| {
            for (((v, m), s), b) in row.iter_mut().zip(&mean).zip(&scale).zip(beta) {
                *v = (*v - m).mul_add(*s, *b);
            }
        });
        Ok(out)
    }
}

/// Layer norm over each step's channels (no scale of its own), then the
/// style's `1 + gamma` and `beta`: StyleTTS 2's `AdaLayerNorm`.
pub fn ada_layer_norm(x: &Seq, fc: &Linear, s: &[f32]) -> Result<Seq, MlError> {
    let c = x.c;
    let h = fc.forward(s, 1)?;
    if h.len() != 2 * c {
        return Err(MlError::Shape);
    }
    let (gamma, beta) = h.split_at(c);
    let ones = vec![1.0; c];
    let zeros = vec![0.0; c];
    let mut out = Seq::new(
        x.t,
        c,
        cutlass_ml::layer_norm(&x.data, &ones, &zeros, 1e-5)?,
    )?;
    out.data.par_chunks_mut(c).for_each(|row| {
        for ((v, g), b) in row.iter_mut().zip(gamma).zip(beta) {
            *v = v.mul_add(1.0 + g, *b);
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A convolution written the plain way, as PyTorch defines it.
    fn plain_conv(
        x: &Seq,
        w: &[f32],
        outputs: usize,
        taps: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
    ) -> Seq {
        let reach = dilation * (taps - 1) + 1;
        let t = (x.t + 2 * pad - reach) / stride + 1;
        let mut out = Seq::zeros(t, outputs);
        for o in 0..t {
            for oc in 0..outputs {
                let mut sum = 0.0;
                for tap in 0..taps {
                    let at = (o * stride + tap * dilation) as isize - pad as isize;
                    if at < 0 || at as usize >= x.t {
                        continue;
                    }
                    for ic in 0..x.c {
                        sum += x.data[at as usize * x.c + ic] * w[(oc * x.c + ic) * taps + tap];
                    }
                }
                out.data[o * outputs + oc] = sum;
            }
        }
        out
    }

    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 500.0 - 1.0)
            .collect()
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-4, "{x} against {y}");
        }
    }

    #[test]
    fn a_convolution_matches_the_plain_sum() {
        let x = Seq::new(9, 3, values(27, 1)).unwrap();
        for (taps, stride, pad, dilation) in [
            (3, 1, 1, 1),
            (3, 1, 3, 3),
            (12, 6, 3, 1),
            (1, 1, 0, 1),
            (3, 2, 1, 1),
        ] {
            let w = values(4 * 3 * taps, 7);
            let conv = Conv1d::new(&w, None, 3, 4, taps, stride, pad, dilation).unwrap();
            let got = conv.forward(&x).unwrap();
            let want = plain_conv(&x, &w, 4, taps, stride, pad, dilation);
            assert_eq!((got.t, got.c), (want.t, want.c));
            close(&got.data, &want.data);
        }
        assert!(Conv1d::new(&[0.0; 5], None, 3, 4, 3, 1, 1, 1).is_err());
        let conv = Conv1d::new(&values(36, 2), None, 3, 4, 3, 1, 0, 1).unwrap();
        assert_eq!(conv.forward(&Seq::zeros(2, 3)), Err(MlError::Shape));
        assert_eq!(conv.forward(&Seq::zeros(5, 2)), Err(MlError::Shape));
    }

    #[test]
    fn an_lstm_step_follows_the_gate_order() {
        // One unit each way, one input: the gates by hand.
        let x = Seq::new(2, 1, vec![1.0, -1.0]).unwrap();
        let sig = cutlass_ml::sigmoid;
        // Input weights per gate (i, f, g, o), no recurrence, no bias.
        let w = [0.5f32, -0.5, 1.0, 2.0];
        let lstm = Lstm {
            hidden: 1,
            forward_in: Linear::new(&w, None, 4, 1, Precision::Float).unwrap(),
            backward_in: Linear::new(&w, None, 4, 1, Precision::Float).unwrap(),
            forward_hh: vec![0.0; 4],
            backward_hh: vec![0.0; 4],
        };
        let out = lstm.forward(&x).unwrap();
        let step = |x: f32, c: f32| {
            let c = sig(w[1] * x) * c + sig(w[0] * x) * (w[2] * x).tanh();
            (sig(w[3] * x) * c.tanh(), c)
        };
        let (h0, c0) = step(1.0, 0.0);
        let (h1, _) = step(-1.0, c0);
        // Backward reads the second step first.
        let (b1, d1) = step(-1.0, 0.0);
        let (b0, _) = step(1.0, d1);
        close(&out.data, &[h0, b0, h1, b1]);
    }

    #[test]
    fn a_transposed_convolution_spreads_each_input_over_its_window() {
        // Inputs 2, outputs 3, window 4, stride 2, padding 1.
        let (inputs, outputs, taps, stride, pad) = (2, 3, 4, 2, 1);
        let w = values(inputs * outputs * taps, 3);
        let bias = values(outputs, 5);
        let file = weights_file(&[
            ("up.weight", vec![inputs, outputs, taps], w.clone()),
            ("up.bias", vec![outputs], bias.clone()),
        ]);
        let weights = Weights::safetensors(&file).unwrap();
        let up = ConvTranspose1d::load(&weights, "up", inputs, outputs, taps, stride, pad).unwrap();
        let x = Seq::new(5, inputs, values(10, 9)).unwrap();
        let got = up.forward(&x).unwrap();
        let t = (x.t - 1) * stride + taps - 2 * pad;
        let mut want = vec![0.0; t * outputs];
        for o in 0..t {
            want[o * outputs..(o + 1) * outputs].copy_from_slice(&bias);
        }
        for i in 0..x.t {
            for tap in 0..taps {
                let Some(o) = (i * stride + tap).checked_sub(pad).filter(|o| *o < t) else {
                    continue;
                };
                for oc in 0..outputs {
                    for ic in 0..inputs {
                        want[o * outputs + oc] +=
                            x.data[i * inputs + ic] * w[(ic * outputs + oc) * taps + tap];
                    }
                }
            }
        }
        assert_eq!(got.t, t);
        close(&got.data, &want);
    }

    #[test]
    fn weight_norm_scales_each_row_to_its_gain() {
        let file = weights_file(&[
            ("c.weight_v", vec![2, 1, 2], vec![3.0, 4.0, 0.0, 2.0]),
            ("c.weight_g", vec![2, 1, 1], vec![10.0, 1.0]),
        ]);
        let weights = Weights::safetensors(&file).unwrap();
        close(
            &normed(&weights, "c", &[2, 1, 2]).unwrap(),
            &[6.0, 8.0, 0.0, 1.0],
        );
        assert_eq!(normed(&weights, "d", &[2, 1, 2]), Err(MlError::File));
    }

    #[test]
    fn spreading_doubles_the_length() {
        let file = weights_file(&[
            ("p.weight", vec![1, 1, 3], vec![1.0, 10.0, 100.0]),
            ("p.bias", vec![1], vec![0.5]),
        ]);
        let spread = Spread::load(&Weights::safetensors(&file).unwrap(), "p", 1).unwrap();
        let out = spread
            .forward(&Seq::new(2, 1, vec![1.0, 2.0]).unwrap())
            .unwrap();
        // Input i lands at 2i - 1 + tap.
        close(&out.data, &[10.5, 100.5 + 2.0, 20.5, 200.5]);
    }

    /// A safetensors file of `tensors`, for weights in a test.
    pub(crate) fn weights_file(tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut data = Vec::new();
        for (i, (name, shape, values)) in tensors.iter().enumerate() {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
                data.len()
            ));
        }
        header.push('}');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header.bytes());
        out.extend(data);
        out
    }
}
