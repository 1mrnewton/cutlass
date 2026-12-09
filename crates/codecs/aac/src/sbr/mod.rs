//! Spectral band replication, ISO/IEC 14496-3:2009 subpart 4, clause 4.6.18,
//! with parametric stereo (subpart 8, clause 8.6.4) in `ps`.
//!
//! One [`SbrElement`] follows each single, pair or LFE element of the core.
//! Every frame it splits the core's 1024 samples per channel into 32 QMF
//! bands, rebuilds the bands above the core from the bitstream's envelopes
//! when the stream carries SBR data, and joins 64 bands into 2048 samples at
//! twice the core rate. With no SBR data (an LFE, frames before the first
//! header) it is the plain upsampler the standard calls pure upsampling.
//!
//! Frames are 1024 core samples: 16 time slots of 2 QMF slots each. The
//! 960-sample frame of SBR is refused when the decoder opens.

mod freq;
pub(crate) mod ps;
mod qmf;
mod tables;

use std::sync::OnceLock;

use cutlass_decode::CodecError;

use crate::bits::BitReader;
use crate::huffman::{Tree, build};
use freq::{Spectrum, Tables};
use ps::Ps;
use qmf::{Analysis, Cpx, Synthesis};
use tables::{Book, NOISE};

/// Time slots per frame, and QMF slots per time slot.
const TIME_SLOTS: usize = 16;
const RATE: usize = 2;
/// QMF slots per frame.
const SLOTS: usize = TIME_SLOTS * RATE;
/// How far the HF generator reaches back into the previous frame.
const T_HF_GEN: usize = 8;
/// The offset of the HF adjuster.
const T_HF_ADJ: usize = 2;
/// Slots of X_low kept per frame: the frame plus the generator's reach.
const LOW_SLOTS: usize = SLOTS + T_HF_GEN;
/// Slots of the output bands: the frame plus the six the hybrid filter of
/// parametric stereo looks ahead into the low bands.
pub(crate) const OUT_SLOTS: usize = SLOTS + 6;
/// Core samples per frame.
pub(crate) const CORE_FRAME: usize = 1024;
/// Output samples per frame.
pub(crate) const OUT_FRAME: usize = 2048;
/// Core PCM is scaled to this before analysis; SBR envelopes are energies
/// of 16-bit PCM.
const PCM_SCALE: f32 = 32_768.0;

const EXT_PS: u32 = 2;

/// The SBR element a channel element carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Single,
    Pair,
    /// An LFE never carries SBR data; it is only upsampled.
    Lfe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Header {
    amp_res: bool,
    spectrum: Spectrum,
    limiter_bands: u8,
    limiter_gains: u8,
    interpol_freq: bool,
    smoothing_mode: bool,
}

/// The time grid of one channel's frame, 4.6.18.3.3.
#[derive(Clone, Copy, Debug, Default)]
struct Grid {
    frame_class: u32,
    num_env: usize,
    /// Envelope borders in time slots, `num_env + 1` used.
    t_env: [usize; 6],
    /// Frequency resolution per envelope, from index 1; index 0 is the last
    /// envelope of the previous frame.
    freq_res: [bool; 6],
    num_noise: usize,
    t_q: [usize; 3],
    /// The envelope a transient starts, or -1.
    l_a: i32,
}

/// One channel's SBR state: what the bitstream gives every frame, and the
/// histories the processing keeps.
#[derive(Clone)]
struct Channel {
    grid: Grid,
    amp_res: bool,
    df_env: [bool; 5],
    df_noise: [bool; 2],
    invf: [u8; 5],
    invf_prev: [u8; 5],
    /// Envelope scale factors; row 0 is the previous frame's last envelope.
    env_q: [[i32; 48]; 6],
    noise_q: [[i32; 5]; 3],
    add_harmonic_flag: bool,
    add_harmonic: [bool; 48],
    env: [[f32; 48]; 6],
    noise: [[f32; 5]; 3],

    /// The previous frame's transient envelope and envelope count.
    l_a_prev: i32,
    num_env_prev: usize,
    /// The previous frame's last border, in time slots.
    end_prev: usize,
    analysis: Analysis,
    synthesis: Synthesis,
    /// The last `T_HF_GEN` slots of the previous frame's low bands.
    w_hist: [[Cpx; 32]; T_HF_GEN],
    /// Adjusted high bands of the previous frame past its 32nd slot.
    y_prev: Vec<[Cpx; 64]>,
    bw: [f32; 5],
    /// Gain and noise of the last four slots, oldest first, for smoothing.
    g_hist: [[f32; 48]; 4],
    q_hist: [[f32; 48]; 4],
    index_noise: usize,
    index_sine: usize,
    /// Sinusoids of the previous frame's last envelope, per band.
    sines_prev: [bool; 48],
}

impl Channel {
    fn new() -> Self {
        Self {
            grid: Grid::default(),
            amp_res: false,
            df_env: [false; 5],
            df_noise: [false; 2],
            invf: [0; 5],
            invf_prev: [0; 5],
            env_q: [[0; 48]; 6],
            noise_q: [[0; 5]; 3],
            add_harmonic_flag: false,
            add_harmonic: [false; 48],
            env: [[0.0; 48]; 6],
            noise: [[0.0; 5]; 3],
            l_a_prev: -1,
            num_env_prev: 0,
            end_prev: TIME_SLOTS,
            analysis: Analysis::new(),
            synthesis: Synthesis::new(),
            w_hist: [[[0.0; 2]; 32]; T_HF_GEN],
            y_prev: Vec::new(),
            bw: [0.0; 5],
            g_hist: [[0.0; 48]; 4],
            q_hist: [[0.0; 48]; 4],
            index_noise: 0,
            index_sine: 0,
            sines_prev: [false; 48],
        }
    }
}

/// The SBR decoder of one channel element.
#[derive(Clone)]
pub(crate) struct SbrElement {
    /// The SBR output rate.
    rate: u32,
    kind: Kind,
    header: Option<Header>,
    tables: Option<Tables>,
    /// The tables were rebuilt by this frame's header.
    reset: bool,
    coupling: bool,
    /// This frame carried SBR data to apply.
    fresh: bool,
    /// The SBR range of the previous frame.
    kx_prev: usize,
    m_prev: usize,
    channels: Vec<Channel>,
    /// Parametric stereo, on a single element that may carry it.
    ps: Option<Box<Ps>>,
    /// The right channel's synthesis bank under parametric stereo.
    ps_synthesis: Option<Synthesis>,
}

impl SbrElement {
    /// `rate` is the output rate, twice the core's. `stereo_from_mono` makes
    /// a single element produce two channels through parametric stereo.
    pub fn new(rate: u32, kind: Kind, stereo_from_mono: bool) -> Self {
        let count = if kind == Kind::Pair { 2 } else { 1 };
        let ps = stereo_from_mono && kind == Kind::Single;
        Self {
            rate,
            kind,
            header: None,
            tables: None,
            reset: false,
            coupling: false,
            fresh: false,
            kx_prev: 32,
            m_prev: 0,
            channels: vec![Channel::new(); count],
            ps: ps.then(|| Box::new(Ps::new())),
            ps_synthesis: ps.then(Synthesis::new),
        }
    }

    /// Output channels: the core's, or two for a single element under
    /// parametric stereo.
    pub fn outputs(&self) -> usize {
        if self.ps.is_some() {
            2
        } else {
            self.channels.len()
        }
    }

    /// Whether a parametric stereo header has been read.
    pub fn ps_started(&self) -> bool {
        self.ps.as_ref().is_some_and(|ps| ps.started())
    }

    /// Reads `sbr_extension_data` (table 4.62) from a fill element whose
    /// payload after the extension type is `payload_bits` long.
    pub fn read(
        &mut self,
        bits: &mut BitReader<'_>,
        payload_bits: usize,
        crc: bool,
    ) -> Result<(), CodecError> {
        if self.kind == Kind::Lfe {
            return Err(malformed(bits, "sbr on lfe"));
        }
        let start = bits.position();
        let end = start + payload_bits;
        if crc {
            let _crc = bits.read(10)?;
        }
        if bits.read(1)? == 1 {
            self.read_header(bits)?;
        }
        if self.header.is_some() && self.tables.is_some() {
            self.read_data(bits, end)?;
            self.fresh = true;
        }
        if bits.position() > end {
            return Err(malformed(bits, "sbr length"));
        }
        let rest = end - bits.position();
        skip(bits, rest)?;
        Ok(())
    }

    fn read_header(&mut self, bits: &mut BitReader<'_>) -> Result<(), CodecError> {
        let amp_res = bits.read(1)? == 1;
        let start_freq = bits.read(4)? as u8;
        let stop_freq = bits.read(4)? as u8;
        let xover_band = bits.read(3)? as u8;
        let _reserved = bits.read(2)?;
        let extra_1 = bits.read(1)? == 1;
        let extra_2 = bits.read(1)? == 1;
        let (freq_scale, alter_scale, noise_bands) = if extra_1 {
            (
                bits.read(2)? as u8,
                bits.read(1)? == 1,
                bits.read(2)? as u8,
            )
        } else {
            (2, true, 2)
        };
        let (limiter_bands, limiter_gains, interpol_freq, smoothing_mode) = if extra_2 {
            (
                bits.read(2)? as u8,
                bits.read(2)? as u8,
                bits.read(1)? == 1,
                bits.read(1)? == 1,
            )
        } else {
            (2, 2, true, true)
        };
        let header = Header {
            amp_res,
            spectrum: Spectrum {
                start_freq,
                stop_freq,
                xover_band,
                freq_scale,
                alter_scale,
                noise_bands,
            },
            limiter_bands,
            limiter_gains,
            interpol_freq,
            smoothing_mode,
        };
        let spectrum_changed = self
            .header
            .is_none_or(|old| old.spectrum != header.spectrum)
            || self.tables.is_none();
        if spectrum_changed {
            self.tables = Some(Tables::build(self.rate, &header.spectrum, limiter_bands)?);
            self.reset = true;
            for channel in &mut self.channels {
                channel.index_noise = 0;
            }
        } else if self
            .header
            .is_some_and(|old| old.limiter_bands != header.limiter_bands)
            && let Some(tables) = self.tables.as_mut()
        {
            tables.set_limiter(limiter_bands);
        }
        self.header = Some(header);
        Ok(())
    }

    fn read_data(&mut self, bits: &mut BitReader<'_>, end: usize) -> Result<(), CodecError> {
        let (Some(header), Some(tables)) = (self.header, self.tables.as_ref()) else {
            return Ok(());
        };
        match self.kind {
            Kind::Single => {
                if bits.read(1)? == 1 {
                    let _reserved = bits.read(4)?;
                }
                let channel = &mut self.channels[0];
                read_grid(bits, channel, header.amp_res)?;
                read_dtdf(bits, channel)?;
                read_invf(bits, channel, tables.n_q())?;
                read_envelope(bits, channel, tables, false, false)?;
                read_noise(bits, channel, tables, false, false)?;
                read_harmonics(bits, channel, tables)?;
                self.coupling = false;
            }
            Kind::Pair => {
                if bits.read(1)? == 1 {
                    let _reserved = bits.read(8)?;
                }
                self.coupling = bits.read(1)? == 1;
                let (left, right) = self.channels.split_at_mut(1);
                let (left, right) = (&mut left[0], &mut right[0]);
                if self.coupling {
                    read_grid(bits, left, header.amp_res)?;
                    copy_grid(right, left);
                    read_dtdf(bits, left)?;
                    read_dtdf(bits, right)?;
                    read_invf(bits, left, tables.n_q())?;
                    right.invf_prev = right.invf;
                    right.invf = left.invf;
                    read_envelope(bits, left, tables, false, false)?;
                    read_noise(bits, left, tables, false, false)?;
                    read_envelope(bits, right, tables, true, true)?;
                    read_noise(bits, right, tables, true, true)?;
                } else {
                    read_grid(bits, left, header.amp_res)?;
                    read_grid(bits, right, header.amp_res)?;
                    read_dtdf(bits, left)?;
                    read_dtdf(bits, right)?;
                    read_invf(bits, left, tables.n_q())?;
                    read_invf(bits, right, tables.n_q())?;
                    read_envelope(bits, left, tables, false, false)?;
                    read_envelope(bits, right, tables, false, true)?;
                    read_noise(bits, left, tables, false, false)?;
                    read_noise(bits, right, tables, false, true)?;
                }
                read_harmonics(bits, left, tables)?;
                read_harmonics(bits, right, tables)?;
            }
            Kind::Lfe => return Err(malformed(bits, "sbr on lfe")),
        }
        if bits.read(1)? == 1 {
            let mut size = bits.read(4)? as usize;
            if size == 15 {
                size += bits.read(8)? as usize;
            }
            let mut left = size * 8;
            if bits.position() + left > end {
                return Err(malformed(bits, "sbr extension"));
            }
            while left > 7 {
                let id = bits.read(2)?;
                left -= 2;
                let before = bits.position();
                match (id, self.ps.as_mut()) {
                    (EXT_PS, Some(ps)) => ps.read(bits, left)?,
                    _ => skip(bits, left)?,
                }
                let used = bits.position() - before;
                if used > left {
                    return Err(malformed(bits, "sbr extension"));
                }
                left -= used;
            }
            skip(bits, left)?;
        }
        Ok(())
    }

    /// Turns one frame of core PCM (1024 samples per core channel, full
    /// scale 1.0) into 2048 samples per output channel.
    pub fn process(&mut self, core: &[&[f32]], out: &mut [Vec<f32>]) -> Result<(), CodecError> {
        if core.len() != self.channels.len() || out.len() != self.outputs() {
            return Err(CodecError::InvalidApi {
                what: "sbr channels",
            });
        }
        let active = self.fresh && self.tables.is_some() && self.header.is_some();
        if active {
            self.dequantize();
        }
        let (kx, m) = match (&self.tables, active) {
            (Some(tables), true) => (tables.kx, tables.m),
            _ => (32, 0),
        };
        let kx_prev = self.kx_prev;
        let m_prev = self.m_prev;
        let mut bands: Vec<Vec<[Cpx; 64]>> = Vec::with_capacity(self.channels.len());
        for (index, channel) in self.channels.iter_mut().enumerate() {
            let samples = core[index];
            if samples.len() != CORE_FRAME {
                return Err(CodecError::InvalidApi {
                    what: "sbr frame length",
                });
            }
            let frame = Frame {
                tables: self.tables.as_ref().filter(|_| active),
                header: self.header.filter(|_| active),
                reset: self.reset,
                kx,
                m,
                kx_prev,
                m_prev,
            };
            bands.push(frame.channel(channel, samples)?);
        }
        if let Some(ps) = self.ps.as_mut() {
            let mut right = bands[0].clone();
            ps.apply(&mut bands[0], &mut right, kx + m)?;
            bands.push(right);
        }
        for (index, slots) in bands.iter().enumerate() {
            let synthesis = match (index, self.ps_synthesis.as_mut()) {
                (1, Some(extra)) => extra,
                _ => &mut self.channels[index].synthesis,
            };
            let target = &mut out[index];
            target.clear();
            target.resize(OUT_FRAME, 0.0);
            for (slot, chunk) in slots.iter().take(SLOTS).zip(target.chunks_exact_mut(64)) {
                synthesis.slot(slot, chunk);
                for sample in chunk.iter_mut() {
                    *sample /= PCM_SCALE;
                }
            }
        }
        self.kx_prev = kx;
        self.m_prev = m;
        self.reset = false;
        self.fresh = false;
        Ok(())
    }

    /// Dequantizes this frame's envelopes and noise floors, 4.6.18.3.5.
    fn dequantize(&mut self) {
        let Some(tables) = self.tables.as_ref() else {
            return;
        };
        if self.kind == Kind::Pair && self.coupling {
            let (left, right) = self.channels.split_at_mut(1);
            let (left, right) = (&mut left[0], &mut right[0]);
            let amp = left.amp_res;
            let pan = if amp { 12 } else { 24 };
            for e in 1..=left.grid.num_env {
                let count = tables.bands(left.grid.freq_res[e]).len() - 1;
                for k in 0..count {
                    let (l, r) = (left.env_q[e][k], right.env_q[e][k]);
                    let temp1 = if amp {
                        exp2(l + 7)
                    } else {
                        exp2((l >> 1) + 7) * half_step(l)
                    };
                    let temp2 = if amp {
                        exp2(pan - r)
                    } else {
                        exp2((pan - r) >> 1) * half_step(pan - r)
                    };
                    let temp1 = if temp1 > 1e20 { 1.0 } else { temp1 };
                    let fac = temp1 / (1.0 + temp2);
                    left.env[e][k] = fac;
                    right.env[e][k] = fac * temp2;
                }
            }
            for e in 1..=left.grid.num_noise {
                for k in 0..tables.n_q() {
                    let temp1 = exp2(6 - left.noise_q[e][k] + 1);
                    let temp2 = exp2(12 - right.noise_q[e][k]);
                    let fac = temp1 / (1.0 + temp2);
                    left.noise[e][k] = fac;
                    right.noise[e][k] = fac * temp2;
                }
            }
            return;
        }
        for channel in &mut self.channels {
            for e in 1..=channel.grid.num_env {
                let count = tables.bands(channel.grid.freq_res[e]).len() - 1;
                for k in 0..count {
                    let q = channel.env_q[e][k];
                    let value = if channel.amp_res {
                        exp2(q + 6)
                    } else {
                        exp2((q >> 1) + 6) * half_step(q)
                    };
                    channel.env[e][k] = if value > 1e20 { 1.0 } else { value };
                }
            }
            for e in 1..=channel.grid.num_noise {
                for k in 0..tables.n_q() {
                    channel.noise[e][k] = exp2(6 - channel.noise_q[e][k]);
                }
            }
        }
    }
}

fn exp2(power: i32) -> f32 {
    2.0f32.powi(power)
}

fn half_step(value: i32) -> f32 {
    if value & 1 == 1 {
        std::f32::consts::SQRT_2
    } else {
        1.0
    }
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

/// The trees of every SBR and PS book, built once.
pub(crate) struct Books {
    trees: Vec<Tree>,
}

pub(crate) fn books() -> Result<&'static Books, CodecError> {
    static CELL: OnceLock<Result<Books, CodecError>> = OnceLock::new();
    let built = CELL.get_or_init(|| {
        let mut trees = Vec::new();
        for book in ALL_BOOKS {
            trees.push(build(book.code, book.len)?);
        }
        Ok(Books { trees })
    });
    match built {
        Ok(books) => Ok(books),
        Err(error) => Err(*error),
    }
}

/// Every book, in the order of [`BookId`].
const ALL_BOOKS: [&Book; 20] = [
    &tables::T_ENV_1_5DB,
    &tables::F_ENV_1_5DB,
    &tables::T_ENV_BAL_1_5DB,
    &tables::F_ENV_BAL_1_5DB,
    &tables::T_ENV_3_0DB,
    &tables::F_ENV_3_0DB,
    &tables::T_ENV_BAL_3_0DB,
    &tables::F_ENV_BAL_3_0DB,
    &tables::T_NOISE_3_0DB,
    &tables::T_NOISE_BAL_3_0DB,
    &tables::IID_DF_FINE,
    &tables::IID_DT_FINE,
    &tables::IID_DF,
    &tables::IID_DT,
    &tables::ICC_DF,
    &tables::ICC_DT,
    &tables::IPD_DF,
    &tables::IPD_DT,
    &tables::OPD_DF,
    &tables::OPD_DT,
];

#[derive(Clone, Copy)]
pub(crate) enum BookId {
    TEnv15 = 0,
    FEnv15,
    TEnvBal15,
    FEnvBal15,
    TEnv30,
    FEnv30,
    TEnvBal30,
    FEnvBal30,
    TNoise30,
    TNoiseBal30,
    IidDfFine,
    IidDtFine,
    IidDf,
    IidDt,
    IccDf,
    IccDt,
    IpdDf,
    IpdDt,
    OpdDf,
    OpdDt,
}

/// Reads one value from a book.
pub(crate) fn read_value(bits: &mut BitReader<'_>, id: BookId) -> Result<i32, CodecError> {
    let index = id as usize;
    let symbol = books()?.trees[index].read(bits)?;
    Ok(ALL_BOOKS[index].min + symbol as i32)
}

const FIXFIX: u32 = 0;
const FIXVAR: u32 = 1;
const VARFIX: u32 = 2;

/// `sbr_grid`, table 4.66, with the borders of 4.6.18.3.3.
fn read_grid(
    bits: &mut BitReader<'_>,
    channel: &mut Channel,
    header_amp_res: bool,
) -> Result<(), CodecError> {
    let old = channel.grid;
    let mut grid = Grid {
        l_a: -1,
        ..Grid::default()
    };
    grid.freq_res[0] = old.freq_res[old.num_env];
    let mut amp_res = header_amp_res;
    let class = bits.read(2)?;
    let mut pointer = 0usize;
    let mut trail = TIME_SLOTS;
    match class {
        FIXFIX => {
            let num_env = 1usize << bits.read(2)?;
            if num_env > 4 {
                return Err(malformed(bits, "sbr envelopes"));
            }
            grid.num_env = num_env;
            if num_env == 1 {
                amp_res = false;
            }
            let res = bits.read(1)? == 1;
            let step = (TIME_SLOTS + num_env / 2) / num_env;
            grid.t_env[0] = 0;
            for e in 1..num_env {
                grid.t_env[e] = grid.t_env[e - 1] + step;
            }
            grid.t_env[num_env] = TIME_SLOTS;
            for e in 1..=num_env {
                grid.freq_res[e] = res;
            }
        }
        FIXVAR => {
            trail += bits.read(2)? as usize;
            let rel = bits.read(2)? as usize;
            let num_env = rel + 1;
            grid.num_env = num_env;
            grid.t_env[0] = 0;
            grid.t_env[num_env] = trail;
            for i in 0..rel {
                let step = 2 * bits.read(2)? as usize + 2;
                let next = grid.t_env[num_env - i];
                if step > next {
                    return Err(malformed(bits, "sbr border"));
                }
                grid.t_env[num_env - 1 - i] = next - step;
            }
            pointer = bits.read(pointer_bits(num_env))? as usize;
            for i in 0..num_env {
                grid.freq_res[num_env - i] = bits.read(1)? == 1;
            }
        }
        VARFIX => {
            grid.t_env[0] = bits.read(2)? as usize;
            let rel = bits.read(2)? as usize;
            let num_env = rel + 1;
            grid.num_env = num_env;
            grid.t_env[num_env] = trail;
            for i in 0..rel {
                grid.t_env[i + 1] = grid.t_env[i] + 2 * bits.read(2)? as usize + 2;
            }
            pointer = bits.read(pointer_bits(num_env))? as usize;
            for e in 1..=num_env {
                grid.freq_res[e] = bits.read(1)? == 1;
            }
        }
        _ => {
            grid.t_env[0] = bits.read(2)? as usize;
            trail += bits.read(2)? as usize;
            let lead = bits.read(2)? as usize;
            let rel_trail = bits.read(2)? as usize;
            let num_env = lead + rel_trail + 1;
            if num_env > 5 {
                return Err(malformed(bits, "sbr envelopes"));
            }
            grid.num_env = num_env;
            grid.t_env[num_env] = trail;
            for i in 0..lead {
                grid.t_env[i + 1] = grid.t_env[i] + 2 * bits.read(2)? as usize + 2;
            }
            for i in 0..rel_trail {
                let step = 2 * bits.read(2)? as usize + 2;
                let next = grid.t_env[num_env - i];
                if step > next {
                    return Err(malformed(bits, "sbr border"));
                }
                grid.t_env[num_env - 1 - i] = next - step;
            }
            pointer = bits.read(pointer_bits(num_env))? as usize;
            for e in 1..=num_env {
                grid.freq_res[e] = bits.read(1)? == 1;
            }
        }
    }
    grid.frame_class = class;
    let num_env = grid.num_env;
    if pointer > num_env + 1 {
        return Err(malformed(bits, "sbr pointer"));
    }
    for e in 1..=num_env {
        if grid.t_env[e - 1] >= grid.t_env[e] {
            return Err(malformed(bits, "sbr border"));
        }
    }
    grid.num_noise = if num_env > 1 { 2 } else { 1 };
    grid.t_q[0] = grid.t_env[0];
    grid.t_q[grid.num_noise] = grid.t_env[num_env];
    if grid.num_noise > 1 {
        let index = if class == FIXFIX {
            num_env / 2
        } else if class & 1 == 1 {
            num_env - pointer.saturating_sub(1).max(1)
        } else if pointer == 0 {
            1
        } else if pointer == 1 {
            num_env - 1
        } else {
            pointer - 1
        };
        grid.t_q[1] = grid.t_env[index.min(num_env)];
    }
    if class & 1 == 1 && pointer > 0 {
        grid.l_a = (num_env + 1 - pointer) as i32;
    } else if class == VARFIX && pointer > 1 {
        grid.l_a = (pointer - 1) as i32;
    }
    channel.l_a_prev = old.l_a;
    channel.num_env_prev = old.num_env;
    channel.amp_res = amp_res;
    channel.grid = grid;
    Ok(())
}

/// The right channel of a coupled pair shares the left channel's grid.
fn copy_grid(right: &mut Channel, left: &Channel) {
    let old = right.grid;
    let mut grid = left.grid;
    grid.freq_res[0] = old.freq_res[old.num_env];
    right.l_a_prev = old.l_a;
    right.num_env_prev = old.num_env;
    right.amp_res = left.amp_res;
    right.grid = grid;
}

/// Bits of `bs_pointer`: `ceil(log2(num_env + 1))`.
fn pointer_bits(num_env: usize) -> u32 {
    match num_env {
        0 => 0,
        1 => 1,
        2 | 3 => 2,
        _ => 3,
    }
}

fn read_dtdf(bits: &mut BitReader<'_>, channel: &mut Channel) -> Result<(), CodecError> {
    for e in 0..channel.grid.num_env {
        channel.df_env[e] = bits.read(1)? == 1;
    }
    for n in 0..channel.grid.num_noise {
        channel.df_noise[n] = bits.read(1)? == 1;
    }
    Ok(())
}

fn read_invf(bits: &mut BitReader<'_>, channel: &mut Channel, n_q: usize) -> Result<(), CodecError> {
    channel.invf_prev = channel.invf;
    for mode in channel.invf.iter_mut().take(n_q) {
        *mode = bits.read(2)? as u8;
    }
    Ok(())
}

/// `sbr_envelope`, table 4.69: delta coded in time or frequency.
fn read_envelope(
    bits: &mut BitReader<'_>,
    channel: &mut Channel,
    tables: &Tables,
    balance: bool,
    _second: bool,
) -> Result<(), CodecError> {
    let delta = if balance { 2 } else { 1 };
    let (start_bits, t_book, f_book) = match (balance, channel.amp_res) {
        (true, true) => (5, BookId::TEnvBal30, BookId::FEnvBal30),
        (true, false) => (6, BookId::TEnvBal15, BookId::FEnvBal15),
        (false, true) => (6, BookId::TEnv30, BookId::FEnv30),
        (false, false) => (7, BookId::TEnv15, BookId::FEnv15),
    };
    let odd = tables.n_high() % 2;
    let grid = channel.grid;
    for e in 0..grid.num_env {
        let res = grid.freq_res[e + 1];
        let count = tables.bands(res).len() - 1;
        if channel.df_env[e] {
            let prev_res = grid.freq_res[e];
            for j in 0..count {
                let k = if res == prev_res {
                    j
                } else if res {
                    (j + odd) >> 1
                } else if j == 0 {
                    0
                } else {
                    2 * j - odd
                };
                let value = channel.env_q[e][k] + delta * read_value(bits, t_book)?;
                check_env(bits, value)?;
                channel.env_q[e + 1][j] = value;
            }
        } else {
            let mut value = delta * bits.read(start_bits)? as i32;
            check_env(bits, value)?;
            channel.env_q[e + 1][0] = value;
            for j in 1..count {
                value += delta * read_value(bits, f_book)?;
                check_env(bits, value)?;
                channel.env_q[e + 1][j] = value;
            }
        }
    }
    channel.env_q[0] = channel.env_q[grid.num_env];
    Ok(())
}

fn check_env(bits: &BitReader<'_>, value: i32) -> Result<(), CodecError> {
    if (0..=127).contains(&value) {
        Ok(())
    } else {
        Err(malformed(bits, "sbr envelope"))
    }
}

/// `sbr_noise`, table 4.70.
fn read_noise(
    bits: &mut BitReader<'_>,
    channel: &mut Channel,
    tables: &Tables,
    balance: bool,
    _second: bool,
) -> Result<(), CodecError> {
    let delta = if balance { 2 } else { 1 };
    let (t_book, f_book) = if balance {
        (BookId::TNoiseBal30, BookId::FEnvBal30)
    } else {
        (BookId::TNoise30, BookId::FEnv30)
    };
    let n_q = tables.n_q();
    for n in 0..channel.grid.num_noise {
        if channel.df_noise[n] {
            for j in 0..n_q {
                let value = channel.noise_q[n][j] + delta * read_value(bits, t_book)?;
                check_noise(bits, value)?;
                channel.noise_q[n + 1][j] = value;
            }
        } else {
            let mut value = delta * bits.read(5)? as i32;
            check_noise(bits, value)?;
            channel.noise_q[n + 1][0] = value;
            for j in 1..n_q {
                value += delta * read_value(bits, f_book)?;
                check_noise(bits, value)?;
                channel.noise_q[n + 1][j] = value;
            }
        }
    }
    channel.noise_q[0] = channel.noise_q[channel.grid.num_noise];
    Ok(())
}

fn check_noise(bits: &BitReader<'_>, value: i32) -> Result<(), CodecError> {
    if (0..=30).contains(&value) {
        Ok(())
    } else {
        Err(malformed(bits, "sbr noise floor"))
    }
}

fn read_harmonics(
    bits: &mut BitReader<'_>,
    channel: &mut Channel,
    tables: &Tables,
) -> Result<(), CodecError> {
    channel.add_harmonic_flag = bits.read(1)? == 1;
    if channel.add_harmonic_flag {
        for flag in channel.add_harmonic.iter_mut().take(tables.n_high()) {
            *flag = bits.read(1)? == 1;
        }
    }
    Ok(())
}

/// What one frame of one element needs to process each channel.
struct Frame<'a> {
    tables: Option<&'a Tables>,
    header: Option<Header>,
    reset: bool,
    kx: usize,
    m: usize,
    kx_prev: usize,
    m_prev: usize,
}

/// The limiter's largest gain, table 4.176: -3, 0, +3 dB or off.
const LIMITER_GAINS: [f32; 4] = [0.70795, 1.0, 1.41254, 1.0e10];

/// The smoothing filter of 4.6.18.7.6.
const H_SMOOTH: [f32; 5] = [
    0.333_333_33,
    0.301_502_83,
    0.218_169_5,
    0.115_163_83,
    0.031_830_5,
];

impl Frame<'_> {
    /// One channel: analysis, HF generation and adjustment when SBR data is
    /// present, and the 64 output bands of every slot.
    fn channel(&self, channel: &mut Channel, core: &[f32]) -> Result<Vec<[Cpx; 64]>, CodecError> {
        // Analysis: 32 slots of 32 bands.
        let mut w = vec![[[0.0f32; 2]; 32]; SLOTS];
        let mut scaled = [0.0f32; 32];
        for (slot, bands) in w.iter_mut().enumerate() {
            for (n, value) in scaled.iter_mut().enumerate() {
                *value = core[slot * 32 + n] * PCM_SCALE;
            }
            channel.analysis.slot(&scaled, bands);
        }
        // X_low, [band][slot], LOW_SLOTS slots.
        let mut x_low = vec![[[0.0f32; 2]; LOW_SLOTS]; 32];
        for (k, row) in x_low.iter_mut().enumerate() {
            if k < self.kx_prev {
                for (l, slot) in row.iter_mut().take(T_HF_GEN).enumerate() {
                    *slot = channel.w_hist[l][k];
                }
            }
            if k < self.kx {
                for l in T_HF_GEN..LOW_SLOTS {
                    row[l] = w[l - T_HF_GEN][k];
                }
            }
        }
        // Y: the adjusted high bands, [slot][band], for this frame's
        // envelopes; slots past 32 belong to the next frame.
        let mut y = vec![[[0.0f32; 2]; 64]; LOW_SLOTS];
        let mut end = TIME_SLOTS;
        if let (Some(tables), Some(header)) = (self.tables, self.header) {
            self.generate(channel, tables, header, &x_low, &mut y)?;
            end = channel.grid.t_env[channel.grid.num_env];
        }
        // The output bands.
        let mut out = vec![[[0.0f32; 2]; 64]; OUT_SLOTS];
        let l_temp = (RATE * channel.end_prev).saturating_sub(SLOTS);
        for (l, slot) in out.iter_mut().enumerate() {
            let low_slot = l + T_HF_ADJ;
            if l < l_temp {
                for k in 0..self.kx_prev.min(32) {
                    slot[k] = x_low[k][low_slot];
                }
                if let Some(prev) = channel.y_prev.get(l) {
                    for k in self.kx_prev..(self.kx_prev + self.m_prev).min(64) {
                        slot[k] = prev[k];
                    }
                }
            } else {
                for k in 0..self.kx.min(32) {
                    if low_slot < LOW_SLOTS {
                        slot[k] = x_low[k][low_slot];
                    }
                }
                if l < SLOTS {
                    for k in self.kx..(self.kx + self.m).min(64) {
                        slot[k] = y[l][k];
                    }
                }
            }
        }
        // Keep what the next frame needs.
        for (l, hist) in channel.w_hist.iter_mut().enumerate() {
            *hist = w[SLOTS - T_HF_GEN + l];
        }
        channel.y_prev.clear();
        for slot in y.iter().take(RATE * end).skip(SLOTS) {
            channel.y_prev.push(*slot);
        }
        channel.end_prev = end;
        Ok(out)
    }

    fn generate(
        &self,
        channel: &mut Channel,
        tables: &Tables,
        header: Header,
        x_low: &[[Cpx; LOW_SLOTS]],
        y: &mut [[Cpx; 64]],
    ) -> Result<(), CodecError> {
        let grid = channel.grid;
        let kx = tables.kx;
        let m_count = tables.m;
        // Inverse filtering, 4.6.18.6.2.
        let mut alpha0 = [[0.0f32; 2]; 32];
        let mut alpha1 = [[0.0f32; 2]; 32];
        for k in 0..tables.k0.min(32) {
            (alpha0[k], alpha1[k]) = predict(&x_low[k]);
        }
        // Chirp factors per noise band.
        for i in 0..tables.n_q() {
            let mode = channel.invf[i];
            let prev = channel.invf_prev[i];
            let mut bw = if mode + prev == 1 {
                0.6
            } else {
                [0.0f32, 0.75, 0.9, 0.98][usize::from(mode & 3)]
            };
            bw = if bw < channel.bw[i] {
                0.75 * bw + 0.25 * channel.bw[i]
            } else {
                0.906_25 * bw + 0.093_75 * channel.bw[i]
            };
            channel.bw[i] = if bw < 0.015_625 { 0.0 } else { bw };
        }
        // HF generation, 4.6.18.6.3.
        let mut x_high = vec![[[0.0f32; 2]; LOW_SLOTS]; 64];
        let first = RATE * grid.t_env[0] + T_HF_ADJ;
        let last = (RATE * grid.t_env[grid.num_env] + T_HF_ADJ).min(LOW_SLOTS);
        let mut k = kx;
        for &(start, width) in &tables.patches {
            for x in 0..width {
                let p = start + x;
                let mut g = 0usize;
                while g + 1 < tables.noise.len() && k >= tables.noise[g + 1] {
                    g += 1;
                }
                let bw = channel.bw[g.min(4)];
                let a0 = [alpha0[p][0] * bw, alpha0[p][1] * bw];
                let a1 = [alpha1[p][0] * bw * bw, alpha1[p][1] * bw * bw];
                let src = &x_low[p];
                let dst = &mut x_high[k];
                for l in first.max(2)..last {
                    let (s0, s1, s2) = (src[l], src[l - 1], src[l - 2]);
                    dst[l] = [
                        s0[0] + a0[0] * s1[0] - a0[1] * s1[1] + a1[0] * s2[0] - a1[1] * s2[1],
                        s0[1] + a0[0] * s1[1] + a0[1] * s1[0] + a1[0] * s2[1] + a1[1] * s2[0],
                    ];
                }
                k += 1;
            }
        }
        self.adjust(channel, tables, header, &x_high, y, m_count)
    }

    /// The HF adjuster, 4.6.18.7: maps the envelopes, estimates the
    /// generated energy, computes limited gains, and assembles the bands
    /// with noise and sinusoids.
    fn adjust(
        &self,
        channel: &mut Channel,
        tables: &Tables,
        header: Header,
        x_high: &[[Cpx; LOW_SLOTS]],
        y: &mut [[Cpx; 64]],
        m_count: usize,
    ) -> Result<(), CodecError> {
        let grid = channel.grid;
        let kx = tables.kx;
        let num_env = grid.num_env;
        // l_A of this and the previous frame, as envelope indices.
        let l_a = grid.l_a;
        let l_a_prev: i32 = if channel.l_a_prev == channel.num_env_prev as i32 {
            0
        } else {
            -1
        };
        let mut e_orig = [[0.0f32; 48]; 5];
        let mut q_mapped = [[0.0f32; 48]; 5];
        let mut s_index = [[false; 48]; 6];
        let mut s_mapped = [[false; 48]; 5];
        s_index[0] = channel.sines_prev;
        for e in 0..num_env {
            let table = tables.bands(grid.freq_res[e + 1]);
            for i in 0..table.len() - 1 {
                for m in table[i]..table[i + 1] {
                    e_orig[e][m - kx] = channel.env[e + 1][i];
                }
            }
            let n = usize::from(grid.num_noise > 1 && grid.t_env[e] >= grid.t_q[1]);
            for i in 0..tables.n_q() {
                for m in tables.noise[i]..tables.noise[i + 1] {
                    q_mapped[e][m - kx] = channel.noise[n + 1][i];
                }
            }
            if channel.add_harmonic_flag {
                for i in 0..tables.n_high() {
                    let mid = (tables.high[i] + tables.high[i + 1]) >> 1;
                    let at = mid - kx;
                    s_index[e + 1][at] =
                        channel.add_harmonic[i] && (e as i32 >= l_a || s_index[0][at]);
                }
            }
            for i in 0..table.len() - 1 {
                let present = (table[i]..table[i + 1]).any(|m| s_index[e + 1][m - kx]);
                for m in table[i]..table[i + 1] {
                    s_mapped[e][m - kx] = present;
                }
            }
        }
        channel.sines_prev = s_index[num_env];
        // Energy of the generated bands, 4.6.18.7.3.
        let mut e_curr = [[0.0f32; 48]; 5];
        for e in 0..num_env {
            let lo = RATE * grid.t_env[e] + T_HF_ADJ;
            let hi = (RATE * grid.t_env[e + 1] + T_HF_ADJ).min(LOW_SLOTS);
            if lo >= hi {
                continue;
            }
            let span = (RATE * (grid.t_env[e + 1] - grid.t_env[e])) as f32;
            if header.interpol_freq {
                for m in 0..m_count {
                    e_curr[e][m] = energy(&x_high[m + kx][lo..hi]) / span;
                }
            } else {
                let table = tables.bands(grid.freq_res[e + 1]);
                for p in 0..table.len() - 1 {
                    let mut sum = 0.0f32;
                    for k in table[p]..table[p + 1] {
                        sum += energy(&x_high[k][lo..hi]);
                    }
                    let mean = sum / (span * (table[p + 1] - table[p]) as f32);
                    for k in table[p]..table[p + 1] {
                        e_curr[e][k - kx] = mean;
                    }
                }
            }
        }
        // Gains, 4.6.18.7.4 and .5.
        let mut gain = [[0.0f32; 48]; 5];
        let mut q_m = [[0.0f32; 48]; 5];
        let mut s_m = [[0.0f32; 48]; 5];
        let limit = LIMITER_GAINS[usize::from(header.limiter_gains & 3)];
        for e in 0..num_env {
            let no_noise = e as i32 == l_a || e as i32 == l_a_prev;
            for k in 0..tables.limiter.len() - 1 {
                let lo = tables.limiter[k] - kx;
                let hi = tables.limiter[k + 1] - kx;
                for m in lo..hi {
                    let orig = e_orig[e][m];
                    let noise = q_mapped[e][m];
                    let temp = orig / (1.0 + noise);
                    q_m[e][m] = (temp * noise).sqrt();
                    s_m[e][m] = if s_index[e + 1][m] {
                        temp.sqrt()
                    } else {
                        0.0
                    };
                    let g = if s_mapped[e][m] {
                        (orig * noise / ((1.0 + e_curr[e][m]) * (1.0 + noise))).sqrt()
                    } else {
                        let damp = if no_noise { 1.0 } else { 1.0 + noise };
                        (orig / ((1.0 + e_curr[e][m]) * damp)).sqrt()
                    };
                    gain[e][m] = g + f32::MIN_POSITIVE;
                }
                let orig_sum: f32 = e_orig[e][lo..hi].iter().sum();
                let curr_sum: f32 = e_curr[e][lo..hi].iter().sum();
                let gain_max = (limit
                    * ((f32::EPSILON + orig_sum) / (f32::EPSILON + curr_sum)).sqrt())
                .min(1.0e5);
                for m in lo..hi {
                    let q_max = q_m[e][m] * gain_max / gain[e][m];
                    q_m[e][m] = q_m[e][m].min(q_max);
                    gain[e][m] = gain[e][m].min(gain_max);
                }
                let mut target = 0.0f32;
                let mut actual = 0.0f32;
                for m in lo..hi {
                    target += e_orig[e][m];
                    actual += e_curr[e][m] * gain[e][m] * gain[e][m] + s_m[e][m] * s_m[e][m];
                    if !no_noise && s_m[e][m] == 0.0 {
                        actual += q_m[e][m] * q_m[e][m];
                    }
                }
                let boost = ((f32::EPSILON + target) / (f32::EPSILON + actual))
                    .sqrt()
                    .min(1.584_893_2);
                for m in lo..hi {
                    gain[e][m] *= boost;
                    q_m[e][m] *= boost;
                    s_m[e][m] *= boost;
                }
            }
        }
        // Assembly, 4.6.18.7.6.
        let smooth = !header.smoothing_mode;
        if self.reset {
            channel.g_hist = [gain[0]; 4];
            channel.q_hist = [q_m[0]; 4];
        }
        let start = RATE * grid.t_env[0];
        let stop = RATE * grid.t_env[num_env];
        let total = stop - start;
        // G_temp and Q_temp for the four history slots, then this frame.
        let mut g_temp = Vec::with_capacity(total + 4);
        let mut q_temp = Vec::with_capacity(total + 4);
        g_temp.extend_from_slice(&channel.g_hist);
        q_temp.extend_from_slice(&channel.q_hist);
        let mut env_of = Vec::with_capacity(total);
        for e in 0..num_env {
            for _ in RATE * grid.t_env[e]..RATE * grid.t_env[e + 1] {
                g_temp.push(gain[e]);
                q_temp.push(q_m[e]);
                env_of.push(e);
            }
        }
        let mut index_noise = channel.index_noise;
        let mut index_sine = channel.index_sine;
        for (i, &e) in env_of.iter().enumerate() {
            let l = start + i;
            let transient = e as i32 == l_a || e as i32 == l_a_prev;
            let at = i + 4;
            let mut g_filt = [0.0f32; 48];
            let mut q_filt = [0.0f32; 48];
            if smooth && !transient {
                for m in 0..m_count {
                    let mut g = 0.0f32;
                    let mut q = 0.0f32;
                    for (j, weight) in H_SMOOTH.iter().enumerate() {
                        g += g_temp[at - j][m] * weight;
                        q += q_temp[at - j][m] * weight;
                    }
                    g_filt[m] = g;
                    q_filt[m] = q;
                }
            } else {
                g_filt[..m_count].copy_from_slice(&g_temp[at][..m_count]);
                q_filt[..m_count].copy_from_slice(&q_temp[at][..m_count]);
            }
            let source = l + T_HF_ADJ;
            let out = &mut y[l];
            for m in 0..m_count {
                let k = m + kx;
                let x = x_high[k].get(source).copied().unwrap_or([0.0; 2]);
                let mut value = [x[0] * g_filt[m], x[1] * g_filt[m]];
                let sine = s_m[e][m];
                // Sinusoid phase, table 4.175: 1, j, -1, -j, with the
                // imaginary part's sign alternating with the band.
                let sign = if k % 2 == 1 { -1.0f32 } else { 1.0 };
                let noise_index = (index_noise + m + 1) & 511;
                if sine != 0.0 {
                    match index_sine {
                        0 => value[0] += sine,
                        1 => value[1] += sine * sign,
                        2 => value[0] -= sine,
                        _ => value[1] -= sine * sign,
                    }
                } else if !transient {
                    let n = NOISE[noise_index];
                    value[0] += q_filt[m] * n[0];
                    value[1] += q_filt[m] * n[1];
                }
                out[k] = value;
            }
            index_noise = (index_noise + m_count) & 511;
            index_sine = (index_sine + 1) & 3;
        }
        channel.index_noise = index_noise;
        channel.index_sine = index_sine;
        let keep = g_temp.len();
        for j in 0..4 {
            channel.g_hist[j] = g_temp[keep - 4 + j];
            channel.q_hist[j] = q_temp[keep - 4 + j];
        }
        Ok(())
    }
}

fn energy(slots: &[Cpx]) -> f32 {
    slots.iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum()
}

/// The second order complex linear predictor of one low band,
/// 4.6.18.6.2: returns `alpha0` and `alpha1`.
fn predict(x: &[Cpx; LOW_SLOTS]) -> (Cpx, Cpx) {
    // phi(i, j) = sum over n of x(n - i + T) * conj(x(n - j + T)), n over
    // the frame plus 6 slots, T = T_HF_ADJ.
    let span = SLOTS + 6;
    let phi = |i: usize, j: usize| -> Cpx {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for n in 0..span {
            let a = x[n + T_HF_ADJ - i];
            let b = x[n + T_HF_ADJ - j];
            re += a[0] * b[0] + a[1] * b[1];
            im += a[1] * b[0] - a[0] * b[1];
        }
        [re, im]
    };
    let p01 = phi(0, 1);
    let p02 = phi(0, 2);
    let p11 = phi(1, 1)[0];
    let p12 = phi(1, 2);
    let p22 = phi(2, 2)[0];
    let d = p22 * p11 - (p12[0] * p12[0] + p12[1] * p12[1]) / 1.000_001;
    let alpha1 = if d == 0.0 {
        [0.0, 0.0]
    } else {
        [
            (p01[0] * p12[0] - p01[1] * p12[1] - p02[0] * p11) / d,
            (p01[0] * p12[1] + p01[1] * p12[0] - p02[1] * p11) / d,
        ]
    };
    let alpha0 = if p11 == 0.0 {
        [0.0, 0.0]
    } else {
        [
            -(p01[0] + alpha1[0] * p12[0] + alpha1[1] * p12[1]) / p11,
            -(p01[1] + alpha1[1] * p12[0] - alpha1[0] * p12[1]) / p11,
        ]
    };
    let big = |a: Cpx| a[0] * a[0] + a[1] * a[1] >= 16.0;
    if big(alpha0) || big(alpha1) {
        ([0.0; 2], [0.0; 2])
    } else {
        (alpha0, alpha1)
    }
}

#[cfg(test)]
mod tests;
