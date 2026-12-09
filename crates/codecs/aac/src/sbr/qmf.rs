//! The 32-band analysis and 64-band synthesis QMF banks of ISO/IEC
//! 14496-3:2009, 4.6.18.4.
//!
//! Analysis, for each slot of 32 new samples:
//! `W(k) = sum_n u(n) * 2 * exp(i*pi/64*(k+0.5)*(2n-0.5))`, `k < 32`, where
//! `u` folds the windowed history `x(n) * c(2n)`.
//! Synthesis, for each slot of 64 bands:
//! `v(n) = sum_k Re(X(k) * exp(i*pi/128*(k+0.5)*(2n-255))) / 64`, `n < 128`,
//! then 64 samples from the windowed history of `v`.
//!
//! Both sums are computed as written, from cosine and sine tables made once.

use std::sync::OnceLock;

use super::tables::QMF_WINDOW;

/// A complex QMF sample: real, imaginary.
pub(crate) type Cpx = [f32; 2];

struct Kernels {
    /// `2 * cos` and `2 * sin` of the analysis exponent, `[k][n]`.
    ana_cos: Vec<[f32; 64]>,
    ana_sin: Vec<[f32; 64]>,
    /// `cos / 64` and `sin / 64` of the synthesis exponent, `[n][k]`.
    syn_cos: Vec<[f32; 64]>,
    syn_sin: Vec<[f32; 64]>,
}

fn kernels() -> &'static Kernels {
    static CELL: OnceLock<Kernels> = OnceLock::new();
    CELL.get_or_init(|| {
        let pi = std::f64::consts::PI;
        let mut ana_cos = vec![[0.0f32; 64]; 32];
        let mut ana_sin = vec![[0.0f32; 64]; 32];
        for k in 0..32 {
            for n in 0..64 {
                let angle = pi / 64.0 * (k as f64 + 0.5) * (2.0 * n as f64 - 0.5);
                ana_cos[k][n] = (2.0 * angle.cos()) as f32;
                ana_sin[k][n] = (2.0 * angle.sin()) as f32;
            }
        }
        let mut syn_cos = vec![[0.0f32; 64]; 128];
        let mut syn_sin = vec![[0.0f32; 64]; 128];
        for n in 0..128 {
            for k in 0..64 {
                let angle = pi / 128.0 * (k as f64 + 0.5) * (2.0 * n as f64 - 255.0);
                syn_cos[n][k] = (angle.cos() / 64.0) as f32;
                syn_sin[n][k] = (angle.sin() / 64.0) as f32;
            }
        }
        Kernels {
            ana_cos,
            ana_sin,
            syn_cos,
            syn_sin,
        }
    })
}

/// The analysis bank's history: 320 samples, newest first.
#[derive(Clone)]
pub(crate) struct Analysis {
    x: Vec<f32>,
}

impl Analysis {
    pub fn new() -> Self {
        Self { x: vec![0.0; 320] }
    }

    /// Splits 32 new samples (oldest first) into 32 complex bands.
    pub fn slot(&mut self, input: &[f32], out: &mut [Cpx; 32]) {
        self.x.copy_within(0..288, 32);
        for (n, sample) in input.iter().take(32).enumerate() {
            self.x[31 - n] = *sample;
        }
        let mut u = [0.0f32; 64];
        for (n, slot) in u.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for j in 0..5 {
                let at = n + 64 * j;
                sum += self.x[at] * QMF_WINDOW[2 * at];
            }
            *slot = sum;
        }
        let kernels = kernels();
        for (k, band) in out.iter_mut().enumerate() {
            let cos = &kernels.ana_cos[k];
            let sin = &kernels.ana_sin[k];
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for n in 0..64 {
                re += u[n] * cos[n];
                im += u[n] * sin[n];
            }
            *band = [re, im];
        }
    }
}

/// The synthesis bank's history `v`: 1280 values, newest first.
#[derive(Clone)]
pub(crate) struct Synthesis {
    v: Vec<f32>,
}

impl Synthesis {
    pub fn new() -> Self {
        Self { v: vec![0.0; 1280] }
    }

    /// Joins 64 complex bands into 64 output samples, oldest first.
    pub fn slot(&mut self, bands: &[Cpx; 64], out: &mut [f32]) {
        self.v.copy_within(0..1152, 128);
        let kernels = kernels();
        for n in 0..128 {
            let cos = &kernels.syn_cos[n];
            let sin = &kernels.syn_sin[n];
            let mut sum = 0.0f32;
            for k in 0..64 {
                sum += bands[k][0] * cos[k] - bands[k][1] * sin[k];
            }
            self.v[n] = sum;
        }
        for (k, sample) in out.iter_mut().take(64).enumerate() {
            let mut sum = 0.0f32;
            for n in 0..5 {
                sum += self.v[256 * n + k] * QMF_WINDOW[128 * n + k];
                sum += self.v[256 * n + 192 + k] * QMF_WINDOW[128 * n + 64 + k];
            }
            *sample = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Analysis, Cpx, Synthesis};

    /// A low tone through analysis and then synthesis with the upper 32
    /// bands empty comes back at twice the rate with its own amplitude: the
    /// pair is the upsampler that SBR is built on.
    #[test]
    fn analysis_then_synthesis_upsamples_a_tone() {
        let mut analysis = Analysis::new();
        let mut synthesis = Synthesis::new();
        let rate = 22_050.0f64;
        let freq = 1_000.0f64;
        let mut output = Vec::new();
        let mut bands: [Cpx; 32] = [[0.0; 2]; 32];
        for slot in 0..200 {
            let input: Vec<f32> = (0..32)
                .map(|n| {
                    let t = (slot * 32 + n) as f64 / rate;
                    (0.5 * (2.0 * std::f64::consts::PI * freq * t).sin()) as f32
                })
                .collect();
            analysis.slot(&input, &mut bands);
            let mut full: [Cpx; 64] = [[0.0; 2]; 64];
            full[..32].copy_from_slice(&bands);
            let mut out = [0.0f32; 64];
            synthesis.slot(&full, &mut out);
            output.extend_from_slice(&out);
        }
        // Compare against the tone at 44.1 kHz, after the bank's delay.
        let tail = &output[4_000..12_000];
        let peak = tail.iter().fold(0.0f32, |acc, s| acc.max(s.abs()));
        assert!((peak - 0.5).abs() < 0.01, "peak {peak}");
        let best = (0..200)
            .map(|delay| {
                let mut err = 0.0f64;
                let mut sig = 0.0f64;
                for (i, sample) in tail.iter().enumerate() {
                    let t = (4_000 + i) as f64 - delay as f64;
                    let want = 0.5 * (2.0 * std::f64::consts::PI * freq * t / (2.0 * rate)).sin();
                    err += (f64::from(*sample) - want).powi(2);
                    sig += want * want;
                }
                10.0 * (sig / err.max(1e-30)).log10()
            })
            .fold(f64::MIN, f64::max);
        assert!(best > 60.0, "snr {best}");
    }
}
