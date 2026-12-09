//! Parametric stereo, ISO/IEC 14496-3:2009 subpart 8, clause 8.6.4: two
//! channels from a mono core, in the QMF domain of SBR.
//!
//! The mono bands are split further by the hybrid filters (8.6.4.3), a
//! decorrelated copy is made with all-pass filters and transient ducking
//! (8.6.4.5), and the two are mixed per parameter band by the intensity,
//! coherence and phase parameters of the bitstream (8.6.4.6), with the
//! mixing matrices interpolated across each envelope. Both the 20 and the
//! 34 band configurations and the phase parameters are implemented.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};
use std::sync::OnceLock;

use cutlass_decode::CodecError;

use super::qmf::Cpx;
use super::{BookId, OUT_SLOTS, read_value};
use crate::bits::BitReader;

const SLOTS: usize = 32;
const MAX_ENV: usize = 5;
const MAX_PAR: usize = 34;
const MAX_IPD: usize = 17;
const MAX_DELAY: usize = 14;
const AP_LINKS: usize = 3;
const AP_DELAY: usize = 5;

/// Parameter bands, phase bands, hybrid bands, decay start, all-pass bands
/// and the first band with a one-slot delay, for 20 and 34 bands.
const PAR_BANDS: [usize; 2] = [20, 34];
const IPD_BANDS: [usize; 2] = [11, 17];
const BANDS: [usize; 2] = [71, 91];
const DECAY_CUTOFF: [i32; 2] = [10, 32];
const ALLPASS_BANDS: [usize; 2] = [30, 50];
const SHORT_DELAY_BAND: [usize; 2] = [42, 62];

/// Parameter band of each hybrid band, tables 8.48 and 8.49.
const K_TO_I_20: [u8; 71] = [
    1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14, 15, 15, 15, 16, 16, 16, 16, 17, 17,
    17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
];
const K_TO_I_34: [u8; 91] = [
    0, 1, 2, 3, 4, 5, 6, 6, 7, 2, 1, 0, 10, 10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 9, 14, 11, 12, 13,
    14, 15, 16, 13, 16, 17, 18, 19, 20, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 27, 28,
    28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31, 31, 32, 32, 32, 32, 33, 33, 33, 33, 33, 33, 33, 33,
    33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33,
];

/// Prototype filters of the hybrid analysis, 8.6.4.3: seven taps each, the
/// last one the centre of a symmetric 13-tap filter.
const G0_Q8: [f64; 7] = [
    0.00746082949812,
    0.02270420949825,
    0.04546865930473,
    0.07266113929591,
    0.09885108575264,
    0.11793710567217,
    0.125,
];
const G0_Q12: [f64; 7] = [
    0.04081179924692,
    0.03812810994926,
    0.05144908135699,
    0.06399831151592,
    0.07428313801106,
    0.08100347892914,
    0.08333333333333,
];
const G1_Q8: [f64; 7] = [
    0.01565675600122,
    0.03752716391991,
    0.05417891378782,
    0.08417044116767,
    0.10307344158036,
    0.12222452249753,
    0.125,
];
const G2_Q4: [f64; 7] = [
    -0.05908211155639,
    -0.04871498374946,
    0.0,
    0.07778723915851,
    0.16486303567403,
    0.23279856662996,
    0.25,
];
/// The real two-band filter of the 20-band configuration.
const G1_Q2: [f32; 7] = [
    0.0,
    0.018_994_875,
    0.0,
    -0.072_931_39,
    0.0,
    0.305_966_3,
    0.5,
];

/// Intensity differences in dB, table 8.25: the default and the fine grid.
const IID_DB: [f64; 15] = [
    -25.0, -18.0, -14.0, -10.0, -7.0, -4.0, -2.0, 0.0, 2.0, 4.0, 7.0, 10.0, 14.0, 18.0, 25.0,
];
const IID_FINE_DB: [f64; 31] = [
    -50.0, -45.0, -40.0, -35.0, -30.0, -25.0, -22.0, -19.0, -16.0, -13.0, -10.0, -8.0, -6.0, -4.0,
    -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 19.0, 22.0, 25.0, 30.0, 35.0, 40.0, 45.0,
    50.0,
];
/// Coherence values, table 8.26.
const ICC_RHO: [f64; 8] = [1.0, 0.937, 0.84118, 0.60092, 0.36764, 0.0, -0.589, -1.0];

/// Centre frequencies of the hybrid bands below the plain QMF bands, for
/// the fractional delays of 8.6.4.5.2: in eighths and twenty-fourths.
const F_CENTER_20: [i8; 10] = [-3, -1, 1, 3, 5, 7, 10, 14, 18, 22];
const F_CENTER_34: [i8; 32] = [
    2, 6, 10, 14, 18, 22, 26, 30, 34, -10, -6, -2, 51, 57, 15, 21, 27, 33, 39, 45, 54, 66, 78, 42,
    102, 66, 78, 90, 102, 114, 126, 90,
];
const FRACTIONAL_DELAY_LINKS: [f64; 3] = [0.43, 0.75, 0.347];
const FRACTIONAL_DELAY_GAIN: f64 = 0.39;
const ALLPASS_COEFS: [f32; 3] = [0.651_439_06, 0.564_718_1, 0.489_541_66];

struct Luts {
    /// Mixing matrices for each intensity index (15 default then 31 fine)
    /// and coherence index: mixing procedure A (rotation) and B.
    ha: Vec<[[f32; 4]; 8]>,
    hb: Vec<[[f32; 4]; 8]>,
    pd_re: Vec<f32>,
    pd_im: Vec<f32>,
    f20_0_8: Vec<[Cpx; 13]>,
    f34_0_12: Vec<[Cpx; 13]>,
    f34_1_8: Vec<[Cpx; 13]>,
    f34_2_4: Vec<[Cpx; 13]>,
    /// The all-pass fractional delays per band and link, and the delay of
    /// the decorrelator's input, for 20 and 34 bands.
    q_fract: [Vec<[Cpx; 3]>; 2],
    phi_fract: [Vec<Cpx>; 2],
}

fn luts() -> &'static Luts {
    static CELL: OnceLock<Luts> = OnceLock::new();
    CELL.get_or_init(|| {
        let mut ha = Vec::with_capacity(46);
        let mut hb = Vec::with_capacity(46);
        for db in IID_DB.iter().chain(IID_FINE_DB.iter()) {
            let c = 10f64.powf(db / 20.0);
            let c1 = SQRT_2 / (1.0 + c * c).sqrt();
            let c2 = c * c1;
            let mut a = [[0.0f32; 4]; 8];
            let mut b = [[0.0f32; 4]; 8];
            for (icc, rho) in ICC_RHO.iter().enumerate() {
                let alpha = 0.5 * rho.acos();
                let beta = alpha * (c1 - c2) * FRAC_1_SQRT_2;
                a[icc] = [
                    (c2 * (beta + alpha).cos()) as f32,
                    (c1 * (beta - alpha).cos()) as f32,
                    (c2 * (beta + alpha).sin()) as f32,
                    (c1 * (beta - alpha).sin()) as f32,
                ];
                let rho = rho.max(0.05);
                let mut alpha = 0.5 * (2.0 * c * rho).atan2(c * c - 1.0);
                let mu = c + 1.0 / c;
                let mu = (1.0 + (4.0 * rho * rho - 4.0) / (mu * mu)).sqrt();
                let gamma = ((1.0 - mu) / (1.0 + mu)).sqrt().atan();
                if alpha < 0.0 {
                    alpha += PI / 2.0;
                }
                b[icc] = [
                    (SQRT_2 * alpha.cos() * gamma.cos()) as f32,
                    (SQRT_2 * alpha.sin() * gamma.cos()) as f32,
                    (-SQRT_2 * alpha.sin() * gamma.sin()) as f32,
                    (SQRT_2 * alpha.cos() * gamma.sin()) as f32,
                ];
            }
            ha.push(a);
            hb.push(b);
        }
        let angle = |index: usize| index as f64 * PI / 4.0;
        let mut pd_re = vec![0.0f32; 512];
        let mut pd_im = vec![0.0f32; 512];
        for p0 in 0..8 {
            for p1 in 0..8 {
                for p2 in 0..8 {
                    let re = 0.25 * angle(p0).cos() + 0.5 * angle(p1).cos() + angle(p2).cos();
                    let im = 0.25 * angle(p0).sin() + 0.5 * angle(p1).sin() + angle(p2).sin();
                    let mag = re.hypot(im);
                    let at = p0 * 64 + p1 * 8 + p2;
                    pd_re[at] = (re / mag) as f32;
                    pd_im[at] = (im / mag) as f32;
                }
            }
        }
        let filters = |proto: &[f64; 7], bands: usize| -> Vec<[Cpx; 13]> {
            (0..bands)
                .map(|q| {
                    let mut taps = [[0.0f32; 2]; 13];
                    for (n, tap) in taps.iter_mut().enumerate() {
                        let g = proto[if n <= 6 { n } else { 12 - n }];
                        let theta = 2.0 * PI * (q as f64 + 0.5) * (n as f64 - 6.0) / bands as f64;
                        *tap = [(g * theta.cos()) as f32, (-g * theta.sin()) as f32];
                    }
                    taps
                })
                .collect()
        };
        let fract = |centers: &[i8], scale: f64, bands: usize, offset: f64| {
            let mut q = Vec::with_capacity(bands);
            let mut phi = Vec::with_capacity(bands);
            for k in 0..bands {
                let center = match centers.get(k) {
                    Some(value) => f64::from(*value) / scale,
                    None => k as f64 - offset,
                };
                let mut links = [[0.0f32; 2]; 3];
                for (m, link) in links.iter_mut().enumerate() {
                    let theta = -PI * FRACTIONAL_DELAY_LINKS[m] * center;
                    *link = [theta.cos() as f32, theta.sin() as f32];
                }
                q.push(links);
                let theta = -PI * FRACTIONAL_DELAY_GAIN * center;
                phi.push([theta.cos() as f32, theta.sin() as f32]);
            }
            (q, phi)
        };
        let (q20, phi20) = fract(&F_CENTER_20, 8.0, ALLPASS_BANDS[0], 6.5);
        let (q34, phi34) = fract(&F_CENTER_34, 24.0, ALLPASS_BANDS[1], 26.5);
        Luts {
            ha,
            hb,
            pd_re,
            pd_im,
            f20_0_8: filters(&G0_Q8, 8),
            f34_0_12: filters(&G0_Q12, 12),
            f34_1_8: filters(&G1_Q8, 8),
            f34_2_4: filters(&G2_Q4, 4),
            q_fract: [q20, q34],
            phi_fract: [phi20, phi34],
        }
    })
}

/// The parametric stereo decoder of one mono element.
#[derive(Clone)]
pub(crate) struct Ps {
    start: bool,
    enable_iid: bool,
    iid_quant: bool,
    nr_iid_par: usize,
    nr_ipdopd_par: usize,
    enable_icc: bool,
    icc_mode: u32,
    nr_icc_par: usize,
    enable_ext: bool,
    enable_ipdopd: bool,
    num_env: usize,
    num_env_old: usize,
    border: [i32; MAX_ENV + 2],
    iid_par: [[i8; MAX_PAR]; MAX_ENV + 1],
    icc_par: [[i8; MAX_PAR]; MAX_ENV + 1],
    ipd_par: [[i8; MAX_PAR]; MAX_ENV + 1],
    opd_par: [[i8; MAX_PAR]; MAX_ENV + 1],
    is34: bool,
    is34_old: bool,

    /// History of the hybrid analysis: 5 QMF bands, 6 old slots then this
    /// frame's 38.
    in_buf: Vec<[Cpx; 44]>,
    delay: Vec<[Cpx; SLOTS + MAX_DELAY]>,
    ap_delay: Vec<[[Cpx; SLOTS + AP_DELAY]; AP_LINKS]>,
    peak_decay_nrg: [f32; MAX_PAR],
    power_smooth: [f32; MAX_PAR],
    peak_decay_diff_smooth: [f32; MAX_PAR],
    /// The four mixing coefficients, real and imaginary, per envelope
    /// border and parameter band. Border 0 is the previous frame's last.
    h: [[[[f32; MAX_PAR]; MAX_ENV + 1]; 2]; 4],
    opd_hist: [i8; MAX_IPD],
    ipd_hist: [i8; MAX_IPD],
}

impl Ps {
    pub fn new() -> Self {
        Self {
            start: false,
            enable_iid: false,
            iid_quant: false,
            nr_iid_par: 0,
            nr_ipdopd_par: 0,
            enable_icc: false,
            icc_mode: 0,
            nr_icc_par: 0,
            enable_ext: false,
            enable_ipdopd: false,
            num_env: 0,
            num_env_old: 0,
            border: [0; MAX_ENV + 2],
            iid_par: [[0; MAX_PAR]; MAX_ENV + 1],
            icc_par: [[0; MAX_PAR]; MAX_ENV + 1],
            ipd_par: [[0; MAX_PAR]; MAX_ENV + 1],
            opd_par: [[0; MAX_PAR]; MAX_ENV + 1],
            is34: false,
            is34_old: false,
            in_buf: vec![[[0.0; 2]; 44]; 5],
            delay: vec![[[0.0; 2]; SLOTS + MAX_DELAY]; BANDS[1]],
            ap_delay: vec![[[[0.0; 2]; SLOTS + AP_DELAY]; AP_LINKS]; ALLPASS_BANDS[1]],
            peak_decay_nrg: [0.0; MAX_PAR],
            power_smooth: [0.0; MAX_PAR],
            peak_decay_diff_smooth: [0.0; MAX_PAR],
            h: [[[[0.0; MAX_PAR]; MAX_ENV + 1]; 2]; 4],
            opd_hist: [0; MAX_IPD],
            ipd_hist: [0; MAX_IPD],
        }
    }

    pub fn started(&self) -> bool {
        self.start
    }

    /// Reads `ps_data`, table 8.1, from at most `budget` bits.
    pub fn read(&mut self, bits: &mut BitReader<'_>, budget: usize) -> Result<(), CodecError> {
        let begin = bits.position();
        let header = bits.read(1)? == 1;
        if header {
            self.enable_iid = bits.read(1)? == 1;
            if self.enable_iid {
                let mode = bits.read(3)? as usize;
                if mode > 5 {
                    return Err(malformed(bits, "ps iid mode"));
                }
                self.nr_iid_par = [10, 20, 34, 10, 20, 34][mode];
                self.nr_ipdopd_par = [5, 11, 17, 5, 11, 17][mode];
                self.iid_quant = mode > 2;
            }
            self.enable_icc = bits.read(1)? == 1;
            if self.enable_icc {
                let mode = bits.read(3)?;
                if mode > 5 {
                    return Err(malformed(bits, "ps icc mode"));
                }
                self.icc_mode = mode;
                self.nr_icc_par = [10, 20, 34, 10, 20, 34][mode as usize];
            }
            self.enable_ext = bits.read(1)? == 1;
        }
        let frame_class = bits.read(1)? == 1;
        self.num_env_old = self.num_env;
        let index = bits.read(2)? as usize;
        self.num_env = if frame_class {
            [1, 2, 3, 4][index]
        } else {
            [0, 1, 2, 4][index]
        };
        self.border[0] = -1;
        if frame_class {
            for e in 1..=self.num_env {
                self.border[e] = bits.read(5)? as i32;
                if self.border[e] < self.border[e - 1] {
                    return Err(malformed(bits, "ps border"));
                }
            }
        } else {
            let shift = self.num_env.max(1).trailing_zeros();
            for e in 1..=self.num_env {
                self.border[e] = ((e * SLOTS) >> shift) as i32 - 1;
            }
        }
        if self.enable_iid {
            let limit = if self.iid_quant { 15 } else { 7 };
            for e in 0..self.num_env {
                let dt = bits.read(1)? == 1;
                let book = match (dt, self.iid_quant) {
                    (false, false) => BookId::IidDf,
                    (false, true) => BookId::IidDfFine,
                    (true, false) => BookId::IidDt,
                    (true, true) => BookId::IidDtFine,
                };
                let count = self.nr_iid_par;
                read_par(
                    bits,
                    &mut self.iid_par,
                    &ParRead {
                        e,
                        num_env_old: self.num_env_old,
                        count,
                        dt,
                        book,
                        mask: None,
                    },
                )?;
                if self.iid_par[e][..count]
                    .iter()
                    .any(|value| i32::from(*value).abs() > limit)
                {
                    return Err(malformed(bits, "ps iid"));
                }
            }
        } else {
            self.iid_par = [[0; MAX_PAR]; MAX_ENV + 1];
        }
        if self.enable_icc {
            for e in 0..self.num_env {
                let dt = bits.read(1)? == 1;
                let book = if dt { BookId::IccDt } else { BookId::IccDf };
                let count = self.nr_icc_par;
                read_par(
                    bits,
                    &mut self.icc_par,
                    &ParRead {
                        e,
                        num_env_old: self.num_env_old,
                        count,
                        dt,
                        book,
                        mask: None,
                    },
                )?;
                if self.icc_par[e][..count]
                    .iter()
                    .any(|value| !(0..=7).contains(value))
                {
                    return Err(malformed(bits, "ps icc"));
                }
            }
        } else {
            self.icc_par = [[0; MAX_PAR]; MAX_ENV + 1];
        }
        if self.enable_ext {
            let mut count = bits.read(4)? as usize;
            if count == 15 {
                count += bits.read(8)? as usize;
            }
            let mut left = count * 8;
            while left > 7 {
                let id = bits.read(2)?;
                left -= 2;
                if id != 0 {
                    skip(bits, left)?;
                    left = 0;
                    break;
                }
                let before = bits.position();
                self.read_ipdopd(bits)?;
                let used = bits.position() - before;
                if used > left {
                    return Err(malformed(bits, "ps extension"));
                }
                left -= used;
            }
            skip(bits, left)?;
        }
        // A frame whose last envelope ends early gets one more, a copy of
        // the last one, up to the frame's end.
        if self.num_env == 0 || self.border[self.num_env] < SLOTS as i32 - 1 {
            let source = if self.num_env > 0 {
                Some(self.num_env - 1)
            } else {
                self.num_env_old.checked_sub(1)
            };
            if let Some(source) = source
                && source != self.num_env
            {
                let target = self.num_env;
                if self.enable_iid {
                    self.iid_par[target] = self.iid_par[source];
                }
                if self.enable_icc {
                    self.icc_par[target] = self.icc_par[source];
                }
                if self.enable_ipdopd {
                    self.ipd_par[target] = self.ipd_par[source];
                    self.opd_par[target] = self.opd_par[source];
                }
            }
            self.num_env += 1;
            if self.num_env > MAX_ENV {
                return Err(malformed(bits, "ps envelopes"));
            }
            self.border[self.num_env] = SLOTS as i32 - 1;
        }
        self.is34_old = self.is34;
        if self.enable_iid || self.enable_icc {
            self.is34 = (self.enable_iid && self.nr_iid_par == 34)
                || (self.enable_icc && self.nr_icc_par == 34);
        }
        if !self.enable_ipdopd {
            self.ipd_par = [[0; MAX_PAR]; MAX_ENV + 1];
            self.opd_par = [[0; MAX_PAR]; MAX_ENV + 1];
        }
        if header {
            self.start = true;
        }
        if bits.position() - begin > budget {
            return Err(malformed(bits, "ps length"));
        }
        Ok(())
    }

    fn read_ipdopd(&mut self, bits: &mut BitReader<'_>) -> Result<(), CodecError> {
        self.enable_ipdopd = bits.read(1)? == 1;
        if self.enable_ipdopd {
            let count = self.nr_ipdopd_par;
            for e in 0..self.num_env {
                let dt = bits.read(1)? == 1;
                let book = if dt { BookId::IpdDt } else { BookId::IpdDf };
                read_par(
                    bits,
                    &mut self.ipd_par,
                    &ParRead {
                        e,
                        num_env_old: self.num_env_old,
                        count,
                        dt,
                        book,
                        mask: Some(7),
                    },
                )?;
                let dt = bits.read(1)? == 1;
                let book = if dt { BookId::OpdDt } else { BookId::OpdDf };
                read_par(
                    bits,
                    &mut self.opd_par,
                    &ParRead {
                        e,
                        num_env_old: self.num_env_old,
                        count,
                        dt,
                        book,
                        mask: Some(7),
                    },
                )?;
            }
        }
        let _reserved = bits.read(1)?;
        Ok(())
    }

    /// Makes the left and right bands from the mono bands in `left`.
    /// `top` is the first QMF band above the SBR range.
    pub fn apply(
        &mut self,
        left: &mut [[Cpx; 64]],
        right: &mut [[Cpx; 64]],
        top: usize,
    ) -> Result<(), CodecError> {
        if left.len() < OUT_SLOTS || right.len() < OUT_SLOTS {
            return Err(CodecError::InvalidApi { what: "ps slots" });
        }
        if !self.start {
            for (r, l) in right.iter_mut().zip(left.iter()) {
                *r = *l;
            }
            return Ok(());
        }
        let is34 = usize::from(self.is34);
        let top = (top + BANDS[is34]).saturating_sub(64);
        for band in self.delay.iter_mut().take(BANDS[is34]).skip(top) {
            *band = [[0.0; 2]; SLOTS + MAX_DELAY];
        }
        for band in self.ap_delay.iter_mut().take(ALLPASS_BANDS[is34]).skip(top) {
            *band = [[[0.0; 2]; SLOTS + AP_DELAY]; AP_LINKS];
        }
        let mut l_hyb = vec![[[0.0f32; 2]; SLOTS]; BANDS[1]];
        let mut r_hyb = vec![[[0.0f32; 2]; SLOTS]; BANDS[1]];
        self.hybrid_analysis(&mut l_hyb, left);
        self.decorrelate(&mut r_hyb, &l_hyb);
        self.stereo(&mut l_hyb, &mut r_hyb);
        synthesis(left, &l_hyb, self.is34);
        synthesis(right, &r_hyb, self.is34);
        Ok(())
    }

    fn hybrid_analysis(&mut self, out: &mut [[Cpx; SLOTS]], bands: &[[Cpx; 64]]) {
        let luts = luts();
        for (q, history) in self.in_buf.iter_mut().enumerate() {
            for j in 0..38 {
                history[j + 6] = bands[j][q];
            }
        }
        if self.is34 {
            filter_bank(&self.in_buf[0], &luts.f34_0_12, &mut out[0..12]);
            filter_bank(&self.in_buf[1], &luts.f34_1_8, &mut out[12..20]);
            filter_bank(&self.in_buf[2], &luts.f34_2_4, &mut out[20..24]);
            filter_bank(&self.in_buf[3], &luts.f34_2_4, &mut out[24..28]);
            filter_bank(&self.in_buf[4], &luts.f34_2_4, &mut out[28..32]);
            for q in 5..64 {
                for n in 0..SLOTS {
                    out[q + 27][n] = bands[n][q];
                }
            }
        } else {
            let mut temp = vec![[[0.0f32; 2]; SLOTS]; 8];
            filter_bank(&self.in_buf[0], &luts.f20_0_8, &mut temp);
            for n in 0..SLOTS {
                out[0][n] = temp[6][n];
                out[1][n] = temp[7][n];
                out[2][n] = temp[0][n];
                out[3][n] = temp[1][n];
                out[4][n] = add(temp[2][n], temp[5][n]);
                out[5][n] = add(temp[3][n], temp[4][n]);
            }
            two_band(&self.in_buf[1], &mut out[6..8], true);
            two_band(&self.in_buf[2], &mut out[8..10], false);
            for q in 3..64 {
                for n in 0..SLOTS {
                    out[q + 7][n] = bands[n][q];
                }
            }
        }
        for history in &mut self.in_buf {
            history.copy_within(32..38, 0);
        }
    }

    /// 8.6.4.5: transient detection and the all-pass decorrelator.
    fn decorrelate(&mut self, out: &mut [[Cpx; SLOTS]], s: &[[Cpx; SLOTS]]) {
        let is34 = usize::from(self.is34);
        let k_to_i: &[u8] = if self.is34 { &K_TO_I_34 } else { &K_TO_I_20 };
        if self.is34 != self.is34_old {
            self.peak_decay_nrg = [0.0; MAX_PAR];
            self.power_smooth = [0.0; MAX_PAR];
            self.peak_decay_diff_smooth = [0.0; MAX_PAR];
            for band in &mut self.delay {
                *band = [[0.0; 2]; SLOTS + MAX_DELAY];
            }
            for band in &mut self.ap_delay {
                *band = [[[0.0; 2]; SLOTS + AP_DELAY]; AP_LINKS];
            }
        }
        let mut power = [[0.0f32; SLOTS]; MAX_PAR];
        for k in 0..BANDS[is34] {
            let i = usize::from(k_to_i[k]);
            for n in 0..SLOTS {
                let v = s[k][n];
                power[i][n] += v[0] * v[0] + v[1] * v[1];
            }
        }
        let mut transient = [[0.0f32; SLOTS]; MAX_PAR];
        let peak_decay = 0.765_928_3f32;
        for i in 0..PAR_BANDS[is34] {
            for n in 0..SLOTS {
                let decayed = peak_decay * self.peak_decay_nrg[i];
                self.peak_decay_nrg[i] = decayed.max(power[i][n]);
                self.power_smooth[i] += 0.25 * (power[i][n] - self.power_smooth[i]);
                self.peak_decay_diff_smooth[i] +=
                    0.25 * (self.peak_decay_nrg[i] - power[i][n] - self.peak_decay_diff_smooth[i]);
                let denom = 1.5 * self.peak_decay_diff_smooth[i];
                transient[i][n] = if denom > self.power_smooth[i] {
                    self.power_smooth[i] / denom
                } else {
                    1.0
                };
            }
        }
        let luts = luts();
        for k in 0..BANDS[is34] {
            let gains = &transient[usize::from(k_to_i[k])];
            let line = &mut self.delay[k];
            line.copy_within(SLOTS..SLOTS + MAX_DELAY, 0);
            line[MAX_DELAY..].copy_from_slice(&s[k]);
            if k < ALLPASS_BANDS[is34] {
                let slope = (1.0 - 0.05 * (k as i32 - DECAY_CUTOFF[is34]) as f32).clamp(0.0, 1.0);
                let phi = luts.phi_fract[is34][k];
                let q = &luts.q_fract[is34][k];
                let ap = &mut self.ap_delay[k];
                for link in ap.iter_mut() {
                    link.copy_within(SLOTS..SLOTS + AP_DELAY, 0);
                }
                let ag = [
                    ALLPASS_COEFS[0] * slope,
                    ALLPASS_COEFS[1] * slope,
                    ALLPASS_COEFS[2] * slope,
                ];
                for n in 0..SLOTS {
                    let d = line[n + MAX_DELAY - 2];
                    let mut value = mul(d, phi);
                    for m in 0..AP_LINKS {
                        let a = [ag[m] * value[0], ag[m] * value[1]];
                        let linked = mul(ap[m][n + 2 - m], q[m]);
                        let before = value;
                        value = [linked[0] - a[0], linked[1] - a[1]];
                        ap[m][n + AP_DELAY] =
                            [before[0] + ag[m] * value[0], before[1] + ag[m] * value[1]];
                    }
                    out[k][n] = [gains[n] * value[0], gains[n] * value[1]];
                }
            } else {
                let lag = if k < SHORT_DELAY_BAND[is34] {
                    MAX_DELAY
                } else {
                    1
                };
                for n in 0..SLOTS {
                    let d = line[n + MAX_DELAY - lag];
                    out[k][n] = [gains[n] * d[0], gains[n] * d[1]];
                }
            }
        }
    }

    /// 8.6.4.6: the mixing matrices, interpolated across each envelope.
    fn stereo(&mut self, l: &mut [[Cpx; SLOTS]], r: &mut [[Cpx; SLOTS]]) {
        let is34 = usize::from(self.is34);
        let luts = luts();
        let k_to_i: &[u8] = if self.is34 { &K_TO_I_34 } else { &K_TO_I_20 };
        let lut = if self.icc_mode < 3 {
            &luts.ha
        } else {
            &luts.hb
        };
        if self.num_env_old > 0 {
            for coef in &mut self.h {
                for part in coef.iter_mut() {
                    part[0] = part[self.num_env_old];
                }
            }
        }
        let num_env = self.num_env;
        let mut iid = [[0i8; MAX_PAR]; MAX_ENV + 1];
        let mut icc = [[0i8; MAX_PAR]; MAX_ENV + 1];
        let mut ipd = [[0i8; MAX_PAR]; MAX_ENV + 1];
        let mut opd = [[0i8; MAX_PAR]; MAX_ENV + 1];
        for e in 0..num_env {
            iid[e] = remap(&self.iid_par[e], self.nr_iid_par, self.is34, true);
            icc[e] = remap(&self.icc_par[e], self.nr_icc_par, self.is34, true);
            if self.enable_ipdopd {
                ipd[e] = remap(&self.ipd_par[e], self.nr_ipdopd_par, self.is34, false);
                opd[e] = remap(&self.opd_par[e], self.nr_ipdopd_par, self.is34, false);
            }
        }
        if self.is34 && !self.is34_old {
            for coef in &mut self.h {
                for part in coef.iter_mut() {
                    map_20_to_34(&mut part[0]);
                }
            }
            self.ipd_hist = [0; MAX_IPD];
            self.opd_hist = [0; MAX_IPD];
        } else if !self.is34 && self.is34_old {
            for coef in &mut self.h {
                for part in coef.iter_mut() {
                    map_34_to_20(&mut part[0]);
                }
            }
            self.ipd_hist = [0; MAX_IPD];
            self.opd_hist = [0; MAX_IPD];
        }
        let fine = if self.iid_quant { 23 } else { 0 };
        for e in 0..num_env {
            for b in 0..PAR_BANDS[is34] {
                let row = (i32::from(iid[e][b]) + 7 + fine).clamp(0, 45) as usize;
                let col = usize::from(icc[e][b].clamp(0, 7) as u8);
                let mut h = lut[row][col];
                if self.enable_ipdopd && b < IPD_BANDS[is34] {
                    let opd_index =
                        usize::from(self.opd_hist[b] as u8) * 8 + usize::from(opd[e][b] as u8 & 7);
                    let ipd_index =
                        usize::from(self.ipd_hist[b] as u8) * 8 + usize::from(ipd[e][b] as u8 & 7);
                    let (opd_re, opd_im) = (luts.pd_re[opd_index], luts.pd_im[opd_index]);
                    let (ipd_re, ipd_im) = (luts.pd_re[ipd_index], luts.pd_im[ipd_index]);
                    self.opd_hist[b] = (opd_index & 0x3f) as i8;
                    self.ipd_hist[b] = (ipd_index & 0x3f) as i8;
                    let adj_re = opd_re * ipd_re + opd_im * ipd_im;
                    let adj_im = opd_im * ipd_re - opd_re * ipd_im;
                    let imag = [h[0] * opd_im, h[1] * adj_im, h[2] * opd_im, h[3] * adj_im];
                    h = [h[0] * opd_re, h[1] * adj_re, h[2] * opd_re, h[3] * adj_re];
                    for (c, value) in imag.iter().enumerate() {
                        self.h[c][1][e + 1][b] = *value;
                    }
                }
                for (c, value) in h.iter().enumerate() {
                    self.h[c][0][e + 1][b] = *value;
                }
            }
            let start = self.border[e];
            let stop = self.border[e + 1];
            let width = stop - start;
            if width <= 0 {
                continue;
            }
            let step = 1.0 / width as f32;
            for k in 0..BANDS[is34] {
                let b = usize::from(k_to_i[k]);
                let mut h = [[0.0f32; 4]; 2];
                let mut h_step = [[0.0f32; 4]; 2];
                let negate = (self.is34 && (9..=13).contains(&k)) || (!self.is34 && k <= 1);
                for c in 0..4 {
                    h[0][c] = self.h[c][0][e][b];
                    h_step[0][c] = (self.h[c][0][e + 1][b] - h[0][c]) * step;
                    if self.enable_ipdopd {
                        let prev = self.h[c][1][e][b];
                        h[1][c] = if negate { -prev } else { prev };
                        h_step[1][c] = (self.h[c][1][e + 1][b] - h[1][c]) * step;
                    }
                }
                for n in 0..width as usize {
                    let at = (start + 1) as usize + n;
                    if at >= SLOTS {
                        break;
                    }
                    for c in 0..4 {
                        h[0][c] += h_step[0][c];
                        h[1][c] += h_step[1][c];
                    }
                    let lv = l[k][at];
                    let rv = r[k][at];
                    if self.enable_ipdopd {
                        l[k][at] = [
                            h[0][0] * lv[0] + h[0][2] * rv[0] - h[1][0] * lv[1] - h[1][2] * rv[1],
                            h[0][0] * lv[1] + h[0][2] * rv[1] + h[1][0] * lv[0] + h[1][2] * rv[0],
                        ];
                        r[k][at] = [
                            h[0][1] * lv[0] + h[0][3] * rv[0] - h[1][1] * lv[1] - h[1][3] * rv[1],
                            h[0][1] * lv[1] + h[0][3] * rv[1] + h[1][1] * lv[0] + h[1][3] * rv[0],
                        ];
                    } else {
                        l[k][at] = [
                            h[0][0] * lv[0] + h[0][2] * rv[0],
                            h[0][0] * lv[1] + h[0][2] * rv[1],
                        ];
                        r[k][at] = [
                            h[0][1] * lv[0] + h[0][3] * rv[0],
                            h[0][1] * lv[1] + h[0][3] * rv[1],
                        ];
                    }
                }
            }
        }
    }
}

/// Where one envelope's parameters come from: the envelope, the previous
/// frame's envelope count, how many bands, the coding direction and book,
/// and the wrap mask of phase parameters.
struct ParRead {
    e: usize,
    num_env_old: usize,
    count: usize,
    dt: bool,
    book: BookId,
    mask: Option<i32>,
}

fn read_par(
    bits: &mut BitReader<'_>,
    par: &mut [[i8; MAX_PAR]; MAX_ENV + 1],
    how: &ParRead,
) -> Result<(), CodecError> {
    let wrap = |value: i32| how.mask.map_or(value, |m| value & m);
    let e = how.e;
    if how.dt {
        let prev = if e > 0 {
            e - 1
        } else {
            how.num_env_old.saturating_sub(1)
        };
        for b in 0..how.count {
            let value = wrap(i32::from(par[prev][b]) + read_value(bits, how.book)?);
            par[e][b] = clamp_i8(bits, value)?;
        }
    } else {
        let mut value = 0i32;
        for b in 0..how.count {
            value = wrap(value + read_value(bits, how.book)?);
            par[e][b] = clamp_i8(bits, value)?;
        }
    }
    Ok(())
}

fn clamp_i8(bits: &BitReader<'_>, value: i32) -> Result<i8, CodecError> {
    i8::try_from(value).map_err(|_| malformed(bits, "ps parameter"))
}

fn malformed(bits: &BitReader<'_>, what: &'static str) -> CodecError {
    CodecError::Malformed {
        at_bit: bits.position() as u64,
        what,
    }
}

fn skip(bits: &mut BitReader<'_>, mut count: usize) -> Result<(), CodecError> {
    while count > 0 {
        let take = count.min(24);
        let _ = bits.read(take as u32)?;
        count -= take;
    }
    Ok(())
}

fn add(a: Cpx, b: Cpx) -> Cpx {
    [a[0] + b[0], a[1] + b[1]]
}

fn mul(a: Cpx, b: Cpx) -> Cpx {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// Complex 13-tap filters over the history of one QMF band: band `q` of
/// `out` at slot `n` is the sum of `history[n + j] * filters[q][j]`.
fn filter_bank(history: &[Cpx; 44], filters: &[[Cpx; 13]], out: &mut [[Cpx; SLOTS]]) {
    for (taps, band) in filters.iter().zip(out.iter_mut()) {
        for (n, slot) in band.iter_mut().enumerate() {
            let mut sum = [0.0f32; 2];
            for (j, tap) in taps.iter().enumerate() {
                let v = history[n + j];
                sum[0] += v[0] * tap[0] - v[1] * tap[1];
                sum[1] += v[0] * tap[1] + v[1] * tap[0];
            }
            *slot = sum;
        }
    }
}

/// The real two-band split of the 20-band configuration. `reverse` swaps
/// which output takes the sum.
fn two_band(history: &[Cpx; 44], out: &mut [[Cpx; SLOTS]], reverse: bool) {
    for n in 0..SLOTS {
        let x = &history[n..n + 13];
        let centre = [G1_Q2[6] * x[6][0], G1_Q2[6] * x[6][1]];
        let mut side = [0.0f32; 2];
        for j in (0..6).step_by(2) {
            side[0] += G1_Q2[j + 1] * (x[j + 1][0] + x[11 - j][0]);
            side[1] += G1_Q2[j + 1] * (x[j + 1][1] + x[11 - j][1]);
        }
        let sum = [centre[0] + side[0], centre[1] + side[1]];
        let diff = [centre[0] - side[0], centre[1] - side[1]];
        let (first, second) = if reverse { (diff, sum) } else { (sum, diff) };
        out[0][n] = first;
        out[1][n] = second;
    }
}

/// Folds the hybrid bands back into QMF bands.
fn synthesis(out: &mut [[Cpx; 64]], bands: &[[Cpx; SLOTS]], is34: bool) {
    let groups: &[(usize, usize)] = if is34 {
        &[(0, 12), (12, 20), (20, 24), (24, 28), (28, 32)]
    } else {
        &[(0, 6), (6, 8), (8, 10)]
    };
    let first = groups.len();
    let shift = if is34 { 27 } else { 7 };
    for (n, slot) in out.iter_mut().take(SLOTS).enumerate() {
        for (q, &(lo, hi)) in groups.iter().enumerate() {
            let mut sum = [0.0f32; 2];
            for band in &bands[lo..hi] {
                sum = add(sum, band[n]);
            }
            slot[q] = sum;
        }
        for (q, value) in slot.iter_mut().enumerate().skip(first) {
            *value = bands[q + shift][n];
        }
    }
}

/// Maps parameters to the band configuration in use, 8.6.4.6.2. `full`
/// is false for phase parameters, which cover only the lower bands.
fn remap(par: &[i8; MAX_PAR], count: usize, is34: bool, full: bool) -> [i8; MAX_PAR] {
    let mut out = [0i8; MAX_PAR];
    if is34 {
        match count {
            20 | 11 => {
                let p = par;
                let m = &mut out;
                m[0] = p[0];
                m[1] = ((i16::from(p[0]) + i16::from(p[1])) / 2) as i8;
                m[2] = p[1];
                m[3] = p[2];
                m[4] = ((i16::from(p[2]) + i16::from(p[3])) / 2) as i8;
                m[5] = p[3];
                m[6] = p[4];
                m[7] = p[4];
                m[8] = p[5];
                m[9] = p[5];
                m[10] = p[6];
                m[11] = p[7];
                m[12] = p[8];
                m[13] = p[8];
                m[14] = p[9];
                m[15] = p[9];
                m[16] = p[10];
                if full {
                    m[17] = p[11];
                    m[18] = p[12];
                    m[19] = p[13];
                    m[20] = p[14];
                    m[21] = p[14];
                    m[22] = p[15];
                    m[23] = p[15];
                    m[24] = p[16];
                    m[25] = p[16];
                    m[26] = p[17];
                    m[27] = p[17];
                    m[28] = p[18];
                    m[29] = p[18];
                    m[30] = p[18];
                    m[31] = p[18];
                    m[32] = p[19];
                    m[33] = p[19];
                }
            }
            10 | 5 => {
                let map: [usize; 34] = [
                    0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 7, 8, 8,
                    8, 8, 9, 9, 9, 9, 9, 9,
                ];
                let end = if full { 34 } else { 16 };
                for (b, &source) in map.iter().enumerate().take(end) {
                    out[b] = par[source];
                }
            }
            _ => out = *par,
        }
    } else {
        match count {
            34 | 17 => {
                let p = |i: usize| i16::from(par[i]);
                out[0] = ((2 * p(0) + p(1)) / 3) as i8;
                out[1] = ((p(1) + 2 * p(2)) / 3) as i8;
                out[2] = ((2 * p(3) + p(4)) / 3) as i8;
                out[3] = ((p(4) + 2 * p(5)) / 3) as i8;
                out[4] = ((p(6) + p(7)) / 2) as i8;
                out[5] = ((p(8) + p(9)) / 2) as i8;
                out[6] = par[10];
                out[7] = par[11];
                out[8] = ((p(12) + p(13)) / 2) as i8;
                out[9] = ((p(14) + p(15)) / 2) as i8;
                out[10] = par[16];
                if full {
                    out[11] = par[17];
                    out[12] = par[18];
                    out[13] = par[19];
                    out[14] = ((p(20) + p(21)) / 2) as i8;
                    out[15] = ((p(22) + p(23)) / 2) as i8;
                    out[16] = ((p(24) + p(25)) / 2) as i8;
                    out[17] = ((p(26) + p(27)) / 2) as i8;
                    out[18] = ((p(28) + p(29) + p(30) + p(31)) / 4) as i8;
                    out[19] = ((p(32) + p(33)) / 2) as i8;
                }
            }
            10 | 5 => {
                let end = if full { 10 } else { 5 };
                for b in 0..end {
                    out[2 * b] = par[b];
                    out[2 * b + 1] = par[b];
                }
            }
            _ => out = *par,
        }
    }
    out
}

/// Moves stored mixing values from 20 to 34 parameter bands.
fn map_20_to_34(par: &mut [f32; MAX_PAR]) {
    let p = *par;
    let source: [usize; 34] = [
        0, 0, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 8, 8, 9, 9, 10, 11, 12, 13, 14, 14, 15, 15, 16, 16, 17,
        17, 18, 18, 18, 18, 19, 19,
    ];
    for (b, &s) in source.iter().enumerate() {
        par[b] = p[s];
    }
    par[1] = 0.5 * (p[0] + p[1]);
    par[4] = 0.5 * (p[2] + p[3]);
}

/// Moves stored mixing values from 34 to 20 parameter bands.
fn map_34_to_20(par: &mut [f32; MAX_PAR]) {
    let p = *par;
    par[0] = (2.0 * p[0] + p[1]) * 0.333_333_34;
    par[1] = (p[1] + 2.0 * p[2]) * 0.333_333_34;
    par[2] = (2.0 * p[3] + p[4]) * 0.333_333_34;
    par[3] = (p[4] + 2.0 * p[5]) * 0.333_333_34;
    par[4] = 0.5 * (p[6] + p[7]);
    par[5] = 0.5 * (p[8] + p[9]);
    par[6] = p[10];
    par[7] = p[11];
    par[8] = 0.5 * (p[12] + p[13]);
    par[9] = 0.5 * (p[14] + p[15]);
    par[10] = p[16];
    par[11] = p[17];
    par[12] = p[18];
    par[13] = p[19];
    par[14] = 0.5 * (p[20] + p[21]);
    par[15] = 0.5 * (p[22] + p[23]);
    par[16] = 0.5 * (p[24] + p[25]);
    par[17] = 0.5 * (p[26] + p[27]);
    par[18] = 0.25 * (p[28] + p[29] + p[30] + p[31]);
    par[19] = 0.5 * (p[32] + p[33]);
}

#[cfg(test)]
mod tests {
    use super::{K_TO_I_20, K_TO_I_34, luts, map_20_to_34, remap};

    #[test]
    fn mixing_matrices_keep_the_energy_of_full_coherence() {
        // With coherence 1 and no intensity difference both channels get
        // the mono signal at unit power: h11^2 + h21^2 = 1 and the same
        // for the right channel.
        let luts = luts();
        let h = luts.ha[7][0];
        assert!((h[0] * h[0] + h[2] * h[2] - 1.0).abs() < 1e-5);
        assert!((h[1] * h[1] + h[3] * h[3] - 1.0).abs() < 1e-5);
        assert!((h[0] - h[1]).abs() < 1e-6);
    }

    #[test]
    fn hybrid_filters_sum_to_a_delay_of_six() {
        // Each bank's modulated filters add up to the prototype's centre
        // tap times the band count, one, at tap 6 and cancel elsewhere:
        // summing the hybrid bands gives back the QMF band, six slots late.
        let luts = luts();
        for bank in [&luts.f20_0_8, &luts.f34_0_12, &luts.f34_1_8, &luts.f34_2_4] {
            for n in 0..13 {
                let re: f32 = bank.iter().map(|taps| taps[n][0]).sum();
                let im: f32 = bank.iter().map(|taps| taps[n][1]).sum();
                let want = if n == 6 { 1.0 } else { 0.0 };
                assert!(
                    (re - want).abs() < 1e-6 && im.abs() < 1e-6,
                    "{n}: {re} {im}"
                );
            }
        }
    }

    #[test]
    fn band_maps_cover_every_parameter_band() {
        for i in 0..20u8 {
            assert!(K_TO_I_20.contains(&i));
        }
        for i in 0..34u8 {
            assert!(K_TO_I_34.contains(&i));
        }
    }

    #[test]
    fn ten_band_parameters_double_up() {
        let mut par = [0i8; 34];
        for (b, value) in par.iter_mut().enumerate().take(10) {
            *value = b as i8;
        }
        let out = remap(&par, 10, false, true);
        assert_eq!(
            &out[..20],
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9]
        );
        let mut values = [0.0f32; 34];
        for (b, value) in values.iter_mut().enumerate().take(20) {
            *value = b as f32;
        }
        map_20_to_34(&mut values);
        assert_eq!(values[0], 0.0);
        assert_eq!(values[1], 0.5);
        assert_eq!(values[33], 19.0);
    }
}
