//! How a shader turns a Y′CbCr sample into the working RGB the CPU path
//! makes from it.
//!
//! This is data only. The color crate decides the values. A shader
//! repeats them: the sample is expanded from its range and goes through
//! `matrix`; each encoded RGB sample, clamped to 0..1, is then decoded
//! with `source`, multiplied by `adapt` and clamped when there is one, and
//! encoded with `dest`. [`YuvTone::NONE`] is studio swing BT.709 and
//! leaves the sample as the matrix made it.

/// A curve between encoded and linear RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToneCurve {
    /// The Rec.709 OETF and its inverse.
    Rec709,
    /// The BT.2100 HLG OETF and its inverse, without the OOTF.
    Hlg,
    /// SMPTE ST 2084, linear 1 at `nits` cd/m².
    Pq,
}

/// The Y′CbCr matrix a sample goes through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum YuvMatrix {
    #[default]
    Bt709,
    Bt601,
    Bt2020,
}

impl YuvMatrix {
    /// The luma weights of red and blue.
    #[must_use]
    pub fn weights(self) -> (f64, f64) {
        match self {
            Self::Bt709 => (0.2126, 0.0722),
            Self::Bt601 => (0.299, 0.114),
            Self::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// How a planar Y′CbCr picture is stored: how many luma pixels one chroma
/// sample covers each way, and the bits of a sample. Above eight a sample
/// is two bytes, the low one first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YuvLayout {
    /// Chroma has half the columns.
    pub half_width: bool,
    /// Chroma has half the rows.
    pub half_height: bool,
    /// 8, 10 or 12.
    pub bits: u8,
}

impl YuvLayout {
    /// 8-bit 4:2:0.
    pub const YUV420: Self = Self {
        half_width: true,
        half_height: true,
        bits: 8,
    };

    /// The size of each chroma plane of a `width` by `height` picture. An
    /// odd edge keeps a sample for its last column or row.
    #[must_use]
    pub fn chroma(self, width: u32, height: u32) -> (u32, u32) {
        let half = |edge: u32, halved| if halved { edge.div_ceil(2) } else { edge };
        (half(width, self.half_width), half(height, self.half_height))
    }

    /// The bytes of one sample.
    #[must_use]
    pub fn sample_bytes(self) -> u32 {
        if self.bits > 8 { 2 } else { 1 }
    }
}

/// The range and matrix of a Y′CbCr sample, and the per-sample transfer
/// and gamut step after the matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YuvTone {
    /// The matrix the samples are coded with.
    pub matrix: YuvMatrix,
    /// The samples use the whole range of their bits, not studio swing.
    pub full_range: bool,
    pub source: ToneCurve,
    pub dest: ToneCurve,
    /// Linear source RGB to linear destination RGB, row by row.
    pub adapt: Option<[[f64; 3]; 3]>,
    pub nits: f64,
}

impl YuvTone {
    /// Studio swing BT.709, and the sample is left as the matrix made it.
    pub const NONE: Self = Self {
        matrix: YuvMatrix::Bt709,
        full_range: false,
        source: ToneCurve::Rec709,
        dest: ToneCurve::Rec709,
        adapt: None,
        nits: 100.0,
    };

    /// Nothing changes the sample after the matrix.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.adapt.is_none() && self.source == self.dest
    }
}

impl Default for YuvTone {
    fn default() -> Self {
        Self::NONE
    }
}
