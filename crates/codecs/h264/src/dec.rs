//! Access-unit decoder. One `push` is one picture: Annex B or length-prefixed NAL units.

use cutlass_decode::{
    CodecError, CodecId, CodecParams, ColorMatrix, ColorPrimaries, ColorRange, DecodeFactory,
    Decoder, Output, Packet, PictureInfo, PictureOutput, PixelFormat, SampleAspect, SequenceTiming,
    Transfer, VideoDecoder, VideoOutput, Yuv420High, Yuv420p, Yuv420p10, Yuv422High, Yuv422p,
    Yuv444High, Yuv444p,
};

use crate::bits::Bits;
use crate::cabac::Cabac;
use crate::nal::{self, Nal};
use crate::recon::{self, Sample};
use crate::set::{self, Pps, Sps, ZIGZAG4, ZIGZAG8};

#[path = "mb.rs"]
mod mb;
#[path = "progress.rs"]
mod progress;

pub(crate) const CBP_INTRA: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];
pub(crate) const CBP_INTER: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];
/// Coded block pattern when chroma is coded as luma (4:4:4). Table 9-4, the 16-entry column.
pub(crate) const CBP_INTRA_444: [u8; 16] = [15, 0, 7, 11, 13, 14, 3, 5, 10, 12, 1, 2, 4, 8, 6, 9];
pub(crate) const CBP_INTER_444: [u8; 16] = [0, 1, 2, 4, 8, 3, 5, 10, 12, 15, 7, 11, 13, 14, 6, 9];

/// The part of a macroblock that a later picture's direct prediction reads
/// as its co-located macroblock (clause 8.4.1.2): kept on its own so a
/// picture decoded on another thread hands over only this.
#[derive(Clone, Copy)]
pub(crate) struct Colocated {
    intra: bool,
    pcm: bool,
    /// `mb_field_decoding_flag`. The macroblock's samples sit on every other line.
    field_mb: bool,
    ref0: [i8; 4],
    ref1: [i8; 4],
    mv0: [[i16; 2]; 16],
    mv1: [[i16; 2]; 16],
    /// Picture order count of the reference each 8×8 partition used. Kept so a later
    /// temporal-direct picture can find that reference after the buffer moves.
    ref_poc0: [i32; 4],
    ref_poc1: [i32; 4],
    /// Bits 0, 3, 12 and 15, for the corner 4×4 blocks of a picture with
    /// 8×8 inference, set when that block's motion makes colZeroFlag 1 for
    /// a later picture's direct prediction (clause 8.4.1.2.2): the first
    /// list it uses has reference index 0, and a vector within one quarter
    /// sample each way. Worked out once with the macroblock's motion, so a
    /// direct macroblock reads this rather than the motion.
    zero: u16,
}

impl std::ops::Deref for Mb {
    type Target = Colocated;

    #[inline(always)]
    fn deref(&self) -> &Colocated {
        &self.col
    }
}

impl std::ops::DerefMut for Mb {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Colocated {
        &mut self.col
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Mb {
    /// What a later picture's direct prediction reads of this macroblock,
    /// the part handed to other threads. Its fields read as the
    /// macroblock's own.
    col: Colocated,
    slice: u16,
    qp: i8,
    qp_c: i8,
    qp_cr: i8,
    cbp: u8,
    transform8: bool,
    /// Every inter partition is at least 8×8, so an 8×8 transform flag may be present.
    partition8: bool,
    skip: bool,
    /// B_Direct_16x16. The CABAC mb_type context treats this the same as a skip.
    direct16: bool,
    intra16: bool,
    nnz_y: [u8; 16],
    /// Chroma coded-coeff counts. Each plane has 16 slots; 4:2:0 uses the first four.
    nnz_c: [u8; 32],
    mode4: [u8; 16],
    chroma_mode: u8,
    /// 8×8 partitions whose prediction mode is Pred_L0 or BiPred. Direct and skip stay clear
    /// so a reference index stored for motion does not enter the CABAC context.
    uses0: u8,
    /// 8×8 partitions whose prediction mode is Pred_L1 or BiPred.
    uses1: u8,
    /// Decoded-picture-buffer index of each list, or −1 when that list is unused.
    slot0: [i8; 4],
    slot1: [i8; 4],
    /// Size of each 4×4 block's motion vector difference, held to 127:
    /// the CABAC contexts only compare sums of these with 2 and 32, after
    /// halving or doubling across a field and a frame macroblock.
    mvd0: [[u8; 2]; 16],
    mvd1: [[u8; 2]; 16],
    /// 4×4 blocks whose motion vector is already decoded. Same-macroblock predictors ignore the rest.
    ready: u16,
    off_a: i8,
    off_b: i8,
    deblock: u8,
    /// mb_qp_delta that was coded for this macroblock. Zero when the delta is inferred.
    qpd: i8,
    /// coded_block_flag of the Intra_16x16 luma DC block.
    dc_coded: bool,
    /// coded_block_flag of the Cb and Cr DC blocks.
    dc_c: [bool; 2],
    /// Intra_16x16 DC coded_block_flag of Cb and Cr when chroma is coded as luma.
    dc16: [bool; 2],
    /// SI macroblock. Reconstruction is clause 8.6.2, not intra 8.5.
    si: bool,
    /// `mb_alc_flag`. Luma weights come from the neighboring samples.
    alc: bool,
    /// Partition spec used to split an ALC macroblock. Zero when `alc` is clear.
    alc_spec: u32,
}

impl Mb {
    pub(crate) fn new(slice: u16) -> Self {
        Self {
            col: Colocated {
                intra: false,
                pcm: false,
                ref0: [-1; 4],
                ref1: [-1; 4],
                mv0: [[0; 2]; 16],
                mv1: [[0; 2]; 16],
                ref_poc0: [0; 4],
                ref_poc1: [0; 4],
                field_mb: false,
                zero: 0,
            },
            slice,
            qp: 0,
            qp_c: 0,
            qp_cr: 0,
            cbp: 0,
            transform8: false,
            partition8: true,
            skip: false,
            direct16: false,
            intra16: false,
            nnz_y: [0; 16],
            nnz_c: [0; 32],
            mode4: [2; 16],
            chroma_mode: 0,
            uses0: 0,
            uses1: 0,
            slot0: [-1; 4],
            slot1: [-1; 4],
            mvd0: [[0; 2]; 16],
            mvd1: [[0; 2]; 16],
            ready: 0,
            off_a: 0,
            off_b: 0,
            deblock: 0,
            qpd: 0,
            dc_coded: false,
            dc_c: [false; 2],
            dc16: [false; 2],
            si: false,
            alc: false,
            alc_spec: 0,
        }
    }
}

/// A buffer that a clone shares until one side writes to it.
///
/// The decoder copies its picture buffer before each access unit, so one
/// that fails leaves no trace. A stored picture is almost always only read
/// after that, and sharing makes its copy free. The first write through a
/// shared buffer copies it, so a clone still never sees the other's writes.
///
/// A picture being decoded is written to constantly and by one holder, so
/// its planes start out [`Shared::owned`]: plain buffers, with nothing to
/// check on each write. They are [`Shared::freeze`]d into the shared form
/// when the picture is done. Cloning one that is still owned copies it.
///
/// A buffer made by [`Shared::spare`] goes back to the [`Spares`] it came
/// from when its last holder drops it.
#[derive(Clone, Debug)]
pub(crate) struct Shared<T: Send + 'static> {
    hold: Hold<T>,
    home: Option<std::sync::Arc<Spares>>,
}

/// Planes of pictures no longer held, kept for later pictures to be
/// decoded into rather than made and filled anew: every sample of a
/// picture that is kept is written before it is read, and one that fails
/// is dropped, so what a plane held before never shows.
#[derive(Default)]
pub(crate) struct Spares(std::sync::Mutex<Vec<Spare>>);

/// A kept buffer and the bytes it takes.
struct Spare {
    held: Box<dyn std::any::Any + Send>,
    bytes: usize,
}

impl std::fmt::Debug for Spares {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Spares")
    }
}

/// Planes and record sets [`Spares`] keeps at most, a few pictures' worth.
const SPARES_KEPT: usize = 16;
/// Bytes they may take together. Those of 4K pictures take less than half
/// of this; at the largest size a level allows, sixteen planes took twice
/// it.
const SPARES_BYTES: usize = 1 << 28;

impl Spares {
    /// A kept buffer of `len` items, if there is one.
    fn take<T: Send + 'static>(&self, len: usize) -> Option<Vec<T>> {
        let mut held = self.0.lock().ok()?;
        let at = held.iter().rposition(|kept| {
            kept.held
                .downcast_ref::<Vec<T>>()
                .is_some_and(|plane| plane.len() == len)
        })?;
        held.remove(at)
            .held
            .downcast::<Vec<T>>()
            .ok()
            .map(|plane| *plane)
    }

    /// Keeps `plane`, letting go of the ones kept longest to make room:
    /// after a change of size those are what no picture will ask for.
    fn keep<T: Send + 'static>(&self, plane: Vec<T>) {
        let bytes = plane.capacity().saturating_mul(size_of::<T>());
        if bytes > SPARES_BYTES {
            return;
        }
        let Ok(mut held) = self.0.lock() else {
            return;
        };
        held.push(Spare {
            held: Box::new(plane),
            bytes,
        });
        let mut total: usize = held.iter().map(|kept| kept.bytes).sum();
        let mut over = 0;
        while over + 1 < held.len() && (held.len() - over > SPARES_KEPT || total > SPARES_BYTES) {
            total -= held[over].bytes;
            over += 1;
        }
        let gone: Vec<Spare> = held.drain(..over).collect();
        // Their memory goes back once no other thread waits on the lock.
        drop(held);
        drop(gone);
    }
}

#[derive(Clone, Debug)]
enum Hold<T: Send + 'static> {
    Owned(Vec<T>),
    Split(std::sync::Arc<Vec<T>>),
}

impl<T: Send + 'static> Shared<T> {
    /// A buffer with one holder, for the picture being decoded.
    pub(crate) fn owned(held: Vec<T>) -> Self {
        Self {
            hold: Hold::Owned(held),
            home: None,
        }
    }

    /// As [`Self::owned`], `len` items long, for a caller that writes
    /// every item before it reads it: a buffer `home` kept, holding what
    /// was there, or else a new one of `fill`. It goes back to `home` when
    /// it is dropped.
    pub(crate) fn spare(home: &std::sync::Arc<Spares>, len: usize, fill: T) -> Self
    where
        T: Clone,
    {
        let held = home.take(len).unwrap_or_else(|| vec![fill; len]);
        Self {
            hold: Hold::Owned(held),
            home: Some(home.clone()),
        }
    }

    /// Whether nothing else holds the buffer.
    fn sole(&mut self) -> bool {
        match &mut self.hold {
            Hold::Owned(_) => true,
            Hold::Split(held) => std::sync::Arc::get_mut(held).is_some(),
        }
    }

    /// The buffer, when nothing else holds it, leaving this one empty.
    fn take_sole(&mut self) -> Option<Vec<T>> {
        match &mut self.hold {
            Hold::Owned(held) => Some(std::mem::take(held)),
            Hold::Split(held) => std::sync::Arc::get_mut(held).map(std::mem::take),
        }
    }

    /// Whether this is an empty buffer from no store of spares, as
    /// [`Default`] makes, whose drop has nothing to do.
    pub(crate) fn owns_nothing(&self) -> bool {
        self.home.is_none() && self.capacity() == 0
    }

    /// Makes clones from here on share the buffer.
    pub(crate) fn freeze(&mut self) {
        if let Hold::Owned(held) = &mut self.hold {
            self.hold = Hold::Split(std::sync::Arc::new(std::mem::take(held)));
        }
    }
}

impl<T: Send + 'static> Drop for Shared<T> {
    fn drop(&mut self) {
        if let Some(home) = self.home.take()
            && let Some(plane) = self.take_sole()
            && !plane.is_empty()
        {
            home.keep(plane);
        }
    }
}

impl<T: Send + 'static> Default for Shared<T> {
    fn default() -> Self {
        Self::owned(Vec::new())
    }
}

impl<T: Send + 'static> From<Vec<T>> for Shared<T> {
    fn from(held: Vec<T>) -> Self {
        Self {
            hold: Hold::Split(std::sync::Arc::new(held)),
            home: None,
        }
    }
}

impl<T: Send + 'static> std::ops::Deref for Shared<T> {
    type Target = Vec<T>;

    #[inline]
    fn deref(&self) -> &Vec<T> {
        match &self.hold {
            Hold::Owned(held) => held,
            Hold::Split(held) => held,
        }
    }
}

impl<T: Clone + Send + 'static> std::ops::DerefMut for Shared<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Vec<T> {
        match &mut self.hold {
            Hold::Owned(held) => held,
            Hold::Split(held) => std::sync::Arc::make_mut(held),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Frame<S: Sample = u8> {
    y: Shared<S>,
    u: Shared<S>,
    v: Shared<S>,
    mb: Shared<Mb>,
    w: usize,
    h: usize,
    mb_w: usize,
    poc: i32,
    /// Order counts of the top and the bottom field. A frame's own count is
    /// the smaller. Field macroblocks measure distances between fields.
    field_poc: [i32; 2],
    frame_num: u32,
    referenced: bool,
    long_term: bool,
    long_idx: i32,
    output: bool,
    key: bool,
    pts: i64,
    duration: i64,
    timescale: u32,
    crop_x: u32,
    crop_y: u32,
    vis_w: u32,
    vis_h: u32,
    range: ColorRange,
    primaries: ColorPrimaries,
    transfer: Transfer,
    matrix: ColorMatrix,
    sample_aspect: SampleAspect,
    num_units: u32,
    time_scale: u32,
    fixed_rate: bool,
    nonexisting: bool,
    /// Pictures with one stamp hold the same samples: a frame repeated in
    /// place of a lost one keeps the stamp of the frame it repeats.
    stamp: u64,
    /// The picture is three monochrome colour planes. Reconstruction swaps one
    /// plane into `y` and the same plane of every reference.
    separate_plane: bool,
    /// This buffer is one field of a complementary pair.
    field: bool,
    /// Macroblock-adaptive frame. Edges are filtered in pair order.
    mbaff: bool,
    /// `bottom_field_flag`.
    bottom: bool,
    max_ref: usize,
    reorder: usize,
    adaptive: bool,
    mmco: Vec<Mark>,
    max_fn: u32,
    /// Annex H `view_id`. An Annex A picture is the base view, 0.
    view_id: u16,
    /// This picture may be an interview reference. The base view is.
    inter_view: bool,
    /// Depth view component. Texture of the same view and order count is separate.
    depth: bool,
    /// Depth parameter set active for this picture. 0 is the sequence range.
    dps_id: u8,
    /// Display time and film grain. Reconstruction keeps `pts` and the planes.
    shown: Shown,
    /// Scaled-window offsets in luma samples. A picture without that window stores zero.
    svc_left: i32,
    svc_top: i32,
    svc_right: i32,
    svc_bottom: i32,
    /// Luma 4×4 levels, 256 per macroblock, raster inside each block.
    /// Empty unless a stored subset has `seq_tcoeff_level_prediction_flag`.
    levels: Shared<i32>,
    /// Set when another thread decodes, or decoded, this picture: its rows
    /// as they are finished. The planes above are then empty until the
    /// picture is whole and settled here.
    pending: Option<std::sync::Arc<progress::Published<S>>>,
    /// The thread decoding this picture keeps its place here.
    writer: Option<Writer<S>>,
}

/// How far the thread decoding a picture has taken its rows.
#[derive(Clone, Debug, Default)]
struct Writer<S> {
    /// Macroblock rows deblocked.
    deblocked: usize,
    /// Macroblock rows whose samples are published.
    published: usize,
    /// The last line of the last deblocked row, in each plane. The row
    /// below predicts from that line as it was before deblocking, so while
    /// that row is decoded the picture holds the line unfiltered and the
    /// filtered one waits here.
    edge: [Vec<S>; 3],
    /// What the deblocking of the last row worked out about each of its
    /// macroblocks, which the next row's top edges read.
    above: Vec<Option<(u16, bool)>>,
    /// Rows are deblocked once the row below is decoded too, so that row
    /// predicted from the last line as it was: no line is set aside. For
    /// a picture no other thread reads while it is decoded.
    lag: bool,
    /// Macroblock records from the first that are this picture's: unset,
    /// or decoded. The rest may still hold an earlier picture's, and are
    /// unset a row at a time as decoding comes to them, while their cache
    /// lines are about to be written anyway.
    set: usize,
}

/// Output time and the grain blended at emit. `pts` on the frame stays the
/// packet time so a held picture can still be found.
#[derive(Clone, Debug)]
struct Shown {
    pts: i64,
    duration: i64,
    grain: Option<crate::grain::FilmGrain>,
    clock: crate::sei::TimingClock,
}

impl Shown {
    fn plain(pts: i64, duration: i64) -> Self {
        Self {
            pts,
            duration,
            grain: None,
            clock: crate::sei::TimingClock::absent(),
        }
    }

    fn from_sps(pts: i64, duration: i64, sps: &Sps) -> Self {
        Self {
            pts,
            duration,
            grain: None,
            clock: crate::sei::TimingClock {
                pic_struct: sps.pic_struct_present,
                cpb_bits: sps.cpb_delay_bits,
                dpb_bits: sps.dpb_delay_bits,
                offset_bits: sps.time_offset_bits,
                num_units: sps.num_units,
                time_scale: sps.time_scale,
            },
        }
    }
}

impl<S: Sample> Frame<S> {
    /// The picture is finished: from here its copies share its planes.
    fn seal(&mut self) {
        self.y.freeze();
        self.u.freeze();
        self.v.freeze();
        self.mb.freeze();
        self.levels.freeze();
    }

    /// What direct prediction reads of the macroblock at address `addr`.
    /// For a picture another thread is decoding this waits for that
    /// macroblock's row.
    pub(crate) fn mb_at(&self, addr: usize) -> Option<&Colocated> {
        match &self.pending {
            Some(published) => published.col(addr),
            None => self.mb.get(addr).map(|mb| &mb.col),
        }
    }

    /// Asks for [`Self::mb_at`]'s answer for `addr` to be brought into the
    /// cache, when that macroblock is decoded; nothing else changes.
    pub(crate) fn prefetch_col(&self, addr: usize) {
        match &self.pending {
            Some(published) => published.prefetch_col(addr),
            None => cutlass_h264_kernels::prefetch_item(&self.mb, addr),
        }
    }

    /// 1 is 4:2:0, 2 is 4:2:2, 3 is 4:4:4. The plane lengths decide it.
    pub(crate) fn chroma(&self) -> u8 {
        let y = self.w.saturating_mul(self.h);
        if y == 0 {
            return 1;
        }
        let chroma = self.u.len();
        if chroma == y {
            3
        } else if chroma == y / 2 {
            2
        } else {
            1
        }
    }

    pub(crate) fn chroma_stride(&self) -> usize {
        if self.chroma() == 3 {
            self.w
        } else {
            self.w / 2
        }
    }

    pub(crate) fn chroma_height(&self) -> usize {
        if self.chroma() == 1 {
            self.h / 2
        } else {
            self.h
        }
    }

    /// Luma levels, then Cb, then Cr. 4:2:0 stores 64 coefficients per chroma
    /// component after the 256 luma coefficients.
    pub(crate) fn level_stride(&self) -> usize {
        if self.chroma() == 1 { 384 } else { 256 }
    }

    /// Raster luma levels for one 4×4. Empty unless a stored subset asks for
    /// coefficient prediction. `coeffs` is zigzag order.
    pub(crate) fn note_luma4(&mut self, slot: usize, block: usize, coeffs: &[i32]) {
        if block >= 16 {
            return;
        }
        let base = slot
            .saturating_mul(self.level_stride())
            .saturating_add(block * 16);
        if self.levels.len() < base + 16 {
            return;
        }
        for (n, &pos) in ZIGZAG4.iter().enumerate() {
            self.levels[base + pos] = coeffs.get(n).copied().unwrap_or(0);
        }
    }

    /// Raster luma levels for one 8×8. `coeffs` is zigzag order. The four
    /// blocks occupy the same 256 slots as the 4×4 levels.
    pub(crate) fn note_luma8(&mut self, slot: usize, block: usize, coeffs: &[i32]) {
        if block >= 4 {
            return;
        }
        let base = slot
            .saturating_mul(self.level_stride())
            .saturating_add(block * 64);
        if self.levels.len() < base + 64 {
            return;
        }
        for (n, &pos) in ZIGZAG8.iter().enumerate() {
            self.levels[base + pos] = coeffs.get(n).copied().unwrap_or(0);
        }
    }

    /// Raster 4:2:0 chroma levels. `dc` is the four DC levels in block order.
    /// Each `ac` row is the 15 AC levels in scan order, starting at scan index 1.
    pub(crate) fn note_chroma(&mut self, slot: usize, plane: usize, dc: &[i32], ac: &[[i32; 16]]) {
        if self.chroma() != 1 || plane > 1 {
            return;
        }
        let base = slot
            .saturating_mul(self.level_stride())
            .saturating_add(256 + plane * 64);
        if self.levels.len() < base + 64 {
            return;
        }
        for block in 0..4 {
            let at = base + block * 16;
            self.levels[at] = dc.get(block).copied().unwrap_or(0);
            let row = ac.get(block).copied().unwrap_or([0; 16]);
            for (&pos, level) in ZIGZAG4.iter().skip(1).zip(row) {
                self.levels[at + pos] = level;
            }
        }
    }
}

#[derive(Clone)]
struct Sets {
    // Each table is shared between copies until one is written to: the
    // decoder copies its sets for every access unit, and a parameter set
    // arrives far less often than that.
    sps: Shared<Option<Sps>>,
    /// Subset SPS, NAL type 15. A slice extension resolves its id here.
    subset: Shared<Option<Sps>>,
    pps: Shared<Option<Pps>>,
    /// Depth parameter sets, NAL type 16. Index 0 stays empty.
    dps: Shared<Option<set::DepthSet>>,
    /// First slice header of each view component, for 3D header prediction.
    copies: Vec<HeaderCopy>,
}

impl Sets {
    fn new() -> Self {
        Self {
            sps: vec![None; set::MAX_SPS].into(),
            subset: vec![None; set::MAX_SPS].into(),
            pps: vec![None; set::MAX_PPS].into(),
            dps: vec![None; 64].into(),
            copies: Vec::new(),
        }
    }

    fn sequence(&self, id: u8, subset: bool) -> Option<&Sps> {
        let table = if subset { &self.subset } else { &self.sps };
        table.get(usize::from(id)).and_then(|sps| sps.as_ref())
    }
}

fn store_subset(subset: &mut [Option<Sps>], rbsp: &[u8]) -> Result<(), CodecError> {
    match set::parse_subset_sps(rbsp) {
        Ok(sps) => {
            let id = usize::from(sps.id);
            subset[id] = Some(sps);
            Ok(())
        }
        Err(CodecError::Unsupported { what: "subset sps" }) => Ok(()),
        Err(err) => Err(err),
    }
}

#[derive(Clone)]
struct Poc {
    prev_frame_num: u32,
    prev_frame_num_offset: u32,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    have_ref: bool,
    max_long: Option<u8>,
}

impl Poc {
    fn new() -> Self {
        Self {
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            have_ref: false,
            max_long: None,
        }
    }
}

#[derive(Clone)]
enum Store {
    Eight(Vec<Frame<u8>>),
    Nine(Vec<Frame<recon::Depth<9>>>),
    Ten(Vec<Frame<recon::Ten>>),
    Eleven(Vec<Frame<recon::Depth<11>>>),
    Twelve(Vec<Frame<recon::Depth<12>>>),
    Thirteen(Vec<Frame<recon::Depth<13>>>),
    Fourteen(Vec<Frame<recon::Depth<14>>>),
}

impl Store {
    fn depth(&self) -> u8 {
        match self {
            Store::Eight(_) => 8,
            Store::Nine(_) => 9,
            Store::Ten(_) => 10,
            Store::Eleven(_) => 11,
            Store::Twelve(_) => 12,
            Store::Thirteen(_) => 13,
            Store::Fourteen(_) => 14,
        }
    }

    fn release(&mut self, keep: usize) -> Vec<Queued> {
        fn queue<S: Sample>(dpb: &mut Vec<Frame<S>>, keep: usize) -> Vec<Queued> {
            take_output(dpb, keep)
                .into_iter()
                .map(Queued::new)
                .collect()
        }
        match self {
            Store::Eight(dpb) => queue(dpb, keep),
            Store::Nine(dpb) => queue(dpb, keep),
            Store::Ten(dpb) => queue(dpb, keep),
            Store::Eleven(dpb) => queue(dpb, keep),
            Store::Twelve(dpb) => queue(dpb, keep),
            Store::Thirteen(dpb) => queue(dpb, keep),
            Store::Fourteen(dpb) => queue(dpb, keep),
        }
    }
}

macro_rules! decode_depth {
    ($self:ident, $sets:ident, $poc:ident, $packet:ident, $nals:ident, $grain:ident, $variant:ident, $sample:ty) => {{
        let mut dpb = match &$self.dpb {
            Store::$variant(held) => held.clone(),
            _ => Vec::new(),
        };
        settle_finished(&mut dpb);
        let decoded = decode_au::<$sample>(
            &mut $sets,
            &mut $poc,
            &mut dpb,
            &$nals,
            $packet,
            &mut $grain,
            ($self.threads_now(), &$self.spares),
        )?;
        if let Some(frame) = dpb.last() {
            $self.picture_samples = frame.w.saturating_mul(frame.h);
        }
        $self.dpb = Store::$variant(dpb);
        decoded
            .into_iter()
            .map(Queued::new)
            .collect::<Vec<Queued>>()
    }};
}

pub struct H264Decoder {
    length_size: u8,
    sets: Sets,
    dpb: Store,
    poc: Poc,
    drained: bool,
    extra: Vec<u8>,
    grain: crate::sei::GrainHold,
    /// Threads that decode pictures, when asked for.
    pool: Option<Pool>,
    /// The first picture after opening or a reset is decoded on the
    /// calling thread, whatever `pool` holds.
    first_here: bool,
    /// A picture has been decoded since opening or the last reset.
    warm: bool,
    /// Pictures chosen for output, in order, that may still be decoding.
    outbox: std::collections::VecDeque<Queued>,
    /// Pictures that were ready when a call ended in an error. The next
    /// call returns them first.
    stash: Vec<VideoOutput>,
    /// Luma samples in the last picture read, for sizing what may be in
    /// flight.
    picture_samples: usize,
    /// Planes of finished pictures, decoded into again.
    spares: std::sync::Arc<Spares>,
}

pub fn register_decoders(factory: &mut DecodeFactory) {
    factory.register(CodecId::H264, open_registered);
    factory.register_video(CodecId::H264, open_decoder);
}

/// Processor cores a decoder the app opens uses at most. Several clips
/// are open at once on a timeline, each with its own decoder, and past
/// eight cores a picture gains little.
const APP_CORES: usize = 8;

/// The cores a decoder the app opens decodes on: those the machine has,
/// up to [`APP_CORES`].
fn app_cores() -> usize {
    std::thread::available_parallelism().map_or(1, |cores| cores.get().min(APP_CORES))
}

fn open_registered(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(open_access(params, app_cores())?))
}

fn open_access(params: &CodecParams, cores: usize) -> Result<AccessDecoder, CodecError> {
    Ok(AccessDecoder {
        inner: H264Decoder::open(params)?.with_threads_from_the_second_picture(cores),
        packed: Vec::new(),
    })
}

/// The engine's decoder. It returns one packed picture per displayed frame.
struct AccessDecoder {
    inner: H264Decoder,
    /// The packed pictures handed out, newest last, to fill again once
    /// every other holder has let one go.
    packed: Vec<std::sync::Arc<Vec<u8>>>,
}

/// Packed pictures [`AccessDecoder`] keeps a hold on. One that is let go
/// while it is among the last this many handed out is filled again.
const PACKED_KEPT: usize = 4;

fn open_decoder(params: &CodecParams) -> Result<Box<dyn VideoDecoder>, CodecError> {
    Ok(Box::new(
        H264Decoder::open(params)?.with_threads_from_the_second_picture(app_cores()),
    ))
}

impl H264Decoder {
    pub fn open(params: &CodecParams) -> Result<Self, CodecError> {
        if params.codec != CodecId::H264 {
            return Err(CodecError::Unsupported { what: "codec" });
        }
        let mut dec = Self {
            length_size: if params.nal_length_size == 0 {
                0
            } else {
                params.nal_length_size
            },
            sets: Sets::new(),
            dpb: Store::Eight(Vec::new()),
            poc: Poc::new(),
            drained: false,
            extra: params.extra.clone(),
            grain: crate::sei::GrainHold::default(),
            pool: None,
            first_here: false,
            warm: false,
            outbox: std::collections::VecDeque::new(),
            stash: Vec::new(),
            picture_samples: 0,
            spares: std::sync::Arc::default(),
        };
        if !params.extra.is_empty() {
            dec.apply_extra(&params.extra)?;
        }
        Ok(dec)
    }

    /// Decodes pictures on other threads, sized for `threads` processor
    /// cores. A picture starts as soon as its headers are read and waits,
    /// row by row, for the rows of other pictures it predicts from, so
    /// several are in flight at once.
    ///
    /// A picture that is waiting holds a thread but no core, and in a
    /// chain of pictures most are waiting on the one in front. So more
    /// pictures are kept in flight than there are cores, four times as
    /// many, each on its own thread, within a budget of memory for the
    /// pictures themselves.
    ///
    /// The pictures and their order are the same as on one thread. Two
    /// things differ. A picture comes out later than it otherwise would,
    /// by up to the number of pictures in flight, so
    /// [`VideoDecoder::drain`] returns more. And an error in a picture's
    /// data is returned by the call that would have returned that picture,
    /// not by the call that pushed it.
    ///
    /// Interlaced, 4:2:2, 4:4:4, multi-view and scalable pictures are
    /// decoded on the calling thread as before. One thread or none keeps
    /// everything on the calling thread.
    ///
    /// No thread is started until a picture needs one, and a thread that
    /// has had no picture for half a second ends, so a decoder that is
    /// not being fed holds none.
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.pool = (threads > 1).then(|| Pool::new(threads));
        self
    }

    /// As [`Self::with_threads`], for a decoder that may be asked for one
    /// picture and no more, as when a still is taken or a seek lands on
    /// the picture wanted. The first picture after opening, and after each
    /// [`VideoDecoder::reset`], is decoded on the calling thread: it comes
    /// out of the same call as it would on one thread, an error in it is
    /// returned by the call that pushed it, and a decoder that goes no
    /// further starts no thread. The pictures after it go to other
    /// threads. This is how [`register_decoders`] opens the decoder, for
    /// up to eight cores.
    #[must_use]
    pub fn with_threads_from_the_second_picture(mut self, threads: usize) -> Self {
        self = self.with_threads(threads);
        self.first_here = true;
        self
    }

    /// The threads the next picture may be decoded on.
    fn threads_now(&self) -> Option<&Pool> {
        if self.first_here && !self.warm {
            return None;
        }
        self.pool.as_ref()
    }

    /// As [`Self::with_threads`], with each picture decoded to its end on
    /// the calling thread. For testing the row-by-row path without threads.
    #[doc(hidden)]
    #[must_use]
    pub fn with_rows_inline(mut self) -> Self {
        self.pool = Some(Pool::inline());
        self
    }

    /// Moves queued pictures that are ready into `out`, in order. With
    /// `all` it waits for every one. Otherwise it waits for the next one
    /// only while every thread has a picture to decode and one more is
    /// lined up, or while a great many finished pictures are held up
    /// behind it; short of that the caller is better off bringing the
    /// next packet.
    fn take_ready(&mut self, out: &mut Vec<VideoOutput>, all: bool) -> Result<(), CodecError> {
        let (depth, flying, budget) = self
            .pool
            .as_ref()
            .map_or((0, 0, 0), |pool| (pool.depth, pool.flying(), pool.budget));
        // A picture in flight holds its planes, the rows it has published,
        // its macroblocks and its output form: about eight bytes a sample.
        let affordable = budget / self.picture_samples.saturating_mul(8).max(1);
        let depth = depth.min(affordable.max(2));
        let mut flying = flying;
        while let Some(front) = self.outbox.front() {
            let fed = flying > depth || self.outbox.len() > 4 * depth + 8;
            if !all && !fed && !(front.ready)() {
                break;
            }
            if !(front.ready)() {
                // Waiting for it lets at least this one finish.
                flying = flying.saturating_sub(1);
            }
            let Some(queued) = self.outbox.pop_front() else {
                break;
            };
            match (queued.take)() {
                Ok(Some(picture)) => out.push(picture),
                Ok(None) => {}
                Err(error) => {
                    self.stash = std::mem::take(out);
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn apply_extra(&mut self, extra: &[u8]) -> Result<(), CodecError> {
        if extra.first() == Some(&1) {
            let (size, nals) = nal::avcc(extra)?;
            self.length_size = size;
            for nal in nals {
                self.store_param(&nal)?;
            }
        }
        Ok(())
    }

    fn store_param(&mut self, nal: &Nal) -> Result<(), CodecError> {
        match nal.kind {
            7 => {
                let sps = set::parse_sps(&nal.rbsp)?;
                let id = usize::from(sps.id);
                self.sets.sps[id] = Some(sps);
            }
            8 => {
                let pps = set::parse_pps_in(&nal.rbsp, &self.sets.sps, &self.sets.subset)?;
                let id = usize::from(pps.id);
                self.sets.pps[id] = Some(pps);
            }
            15 => store_subset(&mut self.sets.subset, &nal.rbsp)?,
            _ => {}
        }
        Ok(())
    }

    /// The size of each 8-bit picture held as a reference.
    #[cfg(test)]
    pub(crate) fn reference_sizes(&self) -> Vec<(usize, usize)> {
        let Store::Eight(dpb) = &self.dpb else {
            return Vec::new();
        };
        dpb.iter()
            .filter(|frame| frame.referenced)
            .map(|frame| (frame.w, frame.h))
            .collect()
    }

    /// The 8-bit reconstruction for `pts`, including one still held for
    /// reorder, at its coded size before cropping: whole macroblocks, as
    /// later pictures predict from it.
    pub(crate) fn coded_picture_at(&self, pts: i64) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let Store::Eight(dpb) = &self.dpb else {
            return None;
        };
        let frame = dpb
            .iter()
            .rev()
            .find(|frame| frame.pts == pts && !frame.nonexisting)?;
        Some((frame.y.to_vec(), frame.u.to_vec(), frame.v.to_vec()))
    }
}

impl Decoder for AccessDecoder {
    fn codec(&self) -> CodecId {
        CodecId::H264
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        let frames = self.inner.push(packet)?;
        self.outputs(frames)
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        let frames = self.inner.drain()?;
        self.outputs(frames)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

impl AccessDecoder {
    fn outputs(&mut self, frames: Vec<VideoOutput>) -> Result<Vec<Output>, CodecError> {
        frames
            .iter()
            .map(|frame| picture_output(frame, &mut self.packed))
            .collect()
    }
}

/// A buffer of `len` bytes to pack a picture into: one of `packed` that
/// no one else holds, taken out of it, or else a new one. What it holds
/// is for the caller to write over.
fn packed_buffer(packed: &mut Vec<std::sync::Arc<Vec<u8>>>, len: usize) -> std::sync::Arc<Vec<u8>> {
    let free = packed
        .iter_mut()
        .position(|kept| kept.len() == len && std::sync::Arc::get_mut(kept).is_some());
    match free {
        Some(at) => packed.remove(at),
        None => std::sync::Arc::new(vec![0; len]),
    }
}

/// The `matrix_coefficients` code of ISO/IEC 23091-2 for `matrix`. BT.601
/// is written as 6 and BT.2020 as 9, non-constant luminance.
fn matrix_cicp(matrix: ColorMatrix) -> u8 {
    match matrix {
        ColorMatrix::Identity => 0,
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Unspecified => 2,
        ColorMatrix::Fcc => 4,
        ColorMatrix::Bt601 => 6,
        ColorMatrix::Smpte240m => 7,
        ColorMatrix::Ycgco => 8,
        ColorMatrix::Bt2020 => 9,
        ColorMatrix::Smpte2085 => 11,
        ColorMatrix::ChromaDerived => 12,
        ColorMatrix::ChromaDerivedConstant => 13,
        ColorMatrix::Ictcp => 14,
        ColorMatrix::IptC2 => 15,
        ColorMatrix::YcgcoRe => 16,
        ColorMatrix::YcgcoRo => 17,
    }
}

/// The decoded samples of one picture as the engine takes them: the
/// stream's own chroma layout, and above 8 bits its own samples.
struct Native<'a> {
    width: u32,
    height: u32,
    pixel: PixelFormat,
    planes: NativePlanes<'a>,
}

enum NativePlanes<'a> {
    Eight([&'a [u8]; 3]),
    /// Samples written as little-endian pairs after the shift.
    Wide([&'a [u16]; 3], Shift),
}

/// How a deep sample is brought to the depth of the engine's format. The
/// engine has 10- and 12-bit formats, so 9 and 11 bits move up one bit,
/// and 13 and 14 bits move down to 12.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Shift {
    Up(u32),
    Down(u32),
}

/// The engine's format and the shift for samples of `bits` bits, given
/// the layout's formats at 10 and at 12 bits.
pub(crate) fn wide_format(bits: u8, [ten, twelve]: [PixelFormat; 2]) -> (PixelFormat, Shift) {
    let bits = u32::from(bits);
    match bits {
        ..=10 => (ten, Shift::Up(10u32.saturating_sub(bits))),
        11 | 12 => (twelve, Shift::Up(12 - bits)),
        _ => (twelve, Shift::Down(bits - 12)),
    }
}

/// The richest samples `frame` carries: its full-depth 4:2:0, 4:2:2 or
/// 4:4:4 planes when it has them, else the 8-bit 4:2:0 view.
fn native(frame: &VideoOutput) -> Native<'_> {
    use PixelFormat as P;
    let wide = |(width, height): (u32, u32), bits, formats, planes| {
        let (pixel, shift) = wide_format(bits, formats);
        Native {
            width,
            height,
            pixel,
            planes: NativePlanes::Wide(planes, shift),
        }
    };
    let eight = |(width, height): (u32, u32), pixel, planes| Native {
        width,
        height,
        pixel,
        planes: NativePlanes::Eight(planes),
    };
    let ten420 = [P::Yuv420p10, P::Yuv420p12];
    if let Some(p) = &frame.yuv420p10 {
        return wide((p.width(), p.height()), 10, ten420, [p.y(), p.u(), p.v()]);
    }
    if let Some(p) = &frame.yuv420_high {
        let size = (p.width(), p.height());
        return wide(size, p.bit_depth(), ten420, [p.y(), p.u(), p.v()]);
    }
    if let Some(p) = &frame.yuv422_high {
        let size = (p.width(), p.height());
        let formats = [P::Yuv422p10, P::Yuv422p12];
        return wide(size, p.bit_depth(), formats, [p.y(), p.u(), p.v()]);
    }
    if let Some(p) = &frame.yuv444_high {
        let size = (p.width(), p.height());
        let formats = [P::Yuv444p10, P::Yuv444p12];
        return wide(size, p.bit_depth(), formats, [p.y(), p.u(), p.v()]);
    }
    if let Some(p) = &frame.yuv422 {
        return eight((p.width(), p.height()), P::Yuv422p, [p.y(), p.u(), p.v()]);
    }
    if let Some(p) = &frame.yuv444 {
        return eight((p.width(), p.height()), P::Yuv444p, [p.y(), p.u(), p.v()]);
    }
    let p = &frame.picture;
    eight((p.width(), p.height()), P::Yuv420p, [p.y(), p.u(), p.v()])
}

/// `words` into `dst` as little-endian pairs, each moved by `shift`.
fn pack_wide(dst: &mut [u8], words: &[u16], shift: Shift) {
    let pairs = dst.as_chunks_mut::<2>().0;
    match shift {
        Shift::Up(0) => {
            for (pair, &word) in pairs.iter_mut().zip(words) {
                *pair = word.to_le_bytes();
            }
        }
        Shift::Up(up) => {
            for (pair, &word) in pairs.iter_mut().zip(words) {
                *pair = (word << up).to_le_bytes();
            }
        }
        Shift::Down(down) => {
            for (pair, &word) in pairs.iter_mut().zip(words) {
                *pair = (word >> down).to_le_bytes();
            }
        }
    }
}

/// The engine's packed picture: the three planes one after the other, in
/// the stream's chroma layout and, above 8 bits, two little-endian bytes a
/// sample, with the colour description and the sample range the stream's
/// VUI gave.
fn picture_output(
    frame: &VideoOutput,
    packed: &mut Vec<std::sync::Arc<Vec<u8>>>,
) -> Result<Output, CodecError> {
    let native = native(frame);
    let (lens, sample) = match &native.planes {
        NativePlanes::Eight(planes) => (planes.map(<[u8]>::len), 1usize),
        NativePlanes::Wide(planes, _) => (planes.map(<[u16]>::len), 2),
    };
    let len = lens.iter().fold(0usize, |len, plane| {
        len.saturating_add(plane.saturating_mul(sample))
    });
    let mut bytes = packed_buffer(packed, len);
    if let Some(bytes) = std::sync::Arc::get_mut(&mut bytes) {
        let mut rest = bytes.as_mut_slice();
        for (at, plane_len) in lens.into_iter().enumerate() {
            let Some((into, after)) = rest.split_at_mut_checked(plane_len * sample) else {
                break;
            };
            match &native.planes {
                NativePlanes::Eight(planes) => into.copy_from_slice(planes[at]),
                NativePlanes::Wide(planes, shift) => pack_wide(into, planes[at], *shift),
            }
            rest = after;
        }
    }
    let mut info = PictureInfo::new(
        native.width,
        native.height,
        native.pixel,
        frame.primaries,
        frame.transfer,
    );
    info.matrix = frame.matrix;
    info.cicp_matrix = matrix_cicp(frame.matrix);
    info.range = frame.range;
    let picture = PictureOutput::cpu_shared(info, bytes.clone(), frame.pts, frame.timescale)?;
    if packed.len() == PACKED_KEPT {
        packed.remove(0);
    }
    packed.push(bytes);
    Ok(Output::Picture(picture))
}

impl VideoDecoder for H264Decoder {
    fn codec(&self) -> CodecId {
        CodecId::H264
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<VideoOutput>, CodecError> {
        if packet.data.is_empty() {
            return Err(CodecError::InvalidApi {
                what: "empty packet",
            });
        }
        let mut sets = self.sets.clone();
        let mut poc = self.poc.clone();
        let mut grain = self.grain.clone();
        // The unit is split into NAL units once, for both passes over it.
        let nals = colour_planes_in_turn(
            &self.sets,
            nal::access_unit(&packet.data, self.length_size)?,
        )?;
        let slices = nals
            .iter()
            .any(|nal| matches!(nal.kind, 1 | 2 | 5 | 20 | 21));
        let depth = au_depth(&self.sets, &nals, self.dpb.depth())?;
        let prior = if depth == self.dpb.depth() {
            Vec::new()
        } else {
            poc = Poc::new();
            grain = crate::sei::GrainHold::default();
            let mut old = self.dpb.clone();
            old.release(0)
        };
        let queued = match depth {
            8 => decode_depth!(self, sets, poc, packet, nals, grain, Eight, u8),
            9 => decode_depth!(self, sets, poc, packet, nals, grain, Nine, recon::Depth<9>),
            10 => decode_depth!(self, sets, poc, packet, nals, grain, Ten, recon::Ten),
            11 => decode_depth!(
                self,
                sets,
                poc,
                packet,
                nals,
                grain,
                Eleven,
                recon::Depth<11>
            ),
            12 => decode_depth!(
                self,
                sets,
                poc,
                packet,
                nals,
                grain,
                Twelve,
                recon::Depth<12>
            ),
            13 => decode_depth!(
                self,
                sets,
                poc,
                packet,
                nals,
                grain,
                Thirteen,
                recon::Depth<13>
            ),
            14 => decode_depth!(
                self,
                sets,
                poc,
                packet,
                nals,
                grain,
                Fourteen,
                recon::Depth<14>
            ),
            _ => return Err(CodecError::Unsupported { what: "bit depth" }),
        };
        // What an earlier call that failed held back. It stays held until
        // a unit decodes.
        let mut out = std::mem::take(&mut self.stash);
        self.outbox.extend(prior);
        self.outbox.extend(queued);
        self.sets = sets;
        self.poc = poc;
        self.grain = grain;
        self.drained = false;
        self.warm |= slices;
        self.take_ready(&mut out, false)?;
        Ok(out)
    }

    fn drain(&mut self) -> Result<Vec<VideoOutput>, CodecError> {
        if self.drained {
            return Ok(Vec::new());
        }
        let mut out = std::mem::take(&mut self.stash);
        let rest = self.dpb.release(0);
        self.outbox.extend(rest);
        self.take_ready(&mut out, true)?;
        self.drained = true;
        Ok(out)
    }

    fn reset(&mut self) {
        self.outbox.clear();
        self.stash.clear();
        self.dpb = Store::Eight(Vec::new());
        self.poc = Poc::new();
        self.drained = false;
        self.warm = false;
        self.sets = Sets::new();
        self.grain = crate::sei::GrainHold::default();
        if !self.extra.is_empty() {
            let extra = self.extra.clone();
            let _ = self.apply_extra(&extra);
        }
    }
}

/// Puts the slices of a picture coded as separate colour planes in plane
/// order, each plane's slices in the order they came. Clause 7.4.1.2.5
/// lets slices of the three planes interleave; each plane is decoded on its
/// own (clause 8, `separate_colour_plane_flag`), and the decoder finishes
/// one plane before it starts the next. A unit without such a picture is
/// returned as it is.
fn colour_planes_in_turn(sets: &Sets, nals: Vec<Nal>) -> Result<Vec<Nal>, CodecError> {
    let maybe = sets.sps.iter().flatten().any(|sps| sps.separate)
        || nals
            .iter()
            .filter(|nal| nal.kind == 7)
            .any(|nal| set::parse_sps(&nal.rbsp).is_ok_and(|sps| sps.separate));
    if !maybe {
        return Ok(nals);
    }
    let mut sps_of = sets.sps.clone();
    let mut pps_of = sets.pps.clone();
    let mut planes: Vec<(usize, u8)> = Vec::new();
    for (index, nal) in nals.iter().enumerate() {
        match nal.kind {
            7 => {
                let sps = set::parse_sps(&nal.rbsp)?;
                let id = usize::from(sps.id);
                sps_of[id] = Some(sps);
            }
            8 => {
                let pps = set::parse_pps_in(&nal.rbsp, &sps_of, &sets.subset)?;
                let id = usize::from(pps.id);
                pps_of[id] = Some(pps);
            }
            1 | 5 => {
                let mut bits = Bits::new(&nal.rbsp);
                bits.ue()?;
                bits.ue()?;
                let pps_id = bits.ue()?;
                let separate = pps_of
                    .get(pps_id as usize)
                    .and_then(Option::as_ref)
                    .and_then(|pps| sps_of.get(usize::from(pps.sps_id)))
                    .and_then(Option::as_ref)
                    .is_some_and(|sps| sps.separate);
                if !separate {
                    return Ok(nals);
                }
                planes.push((index, u8::try_from(bits.u(2)?).unwrap_or(u8::MAX)));
            }
            _ => {}
        }
    }
    if planes.windows(2).all(|pair| pair[0].1 <= pair[1].1) {
        return Ok(nals);
    }
    let mut order = planes.clone();
    order.sort_by_key(|&(_, plane)| plane);
    let mut out = nals.clone();
    for (&(slot, _), &(from, _)) in planes.iter().zip(&order) {
        out[slot] = nals[from].clone();
    }
    Ok(out)
}

fn au_depth(sets: &Sets, nals: &[Nal], current: u8) -> Result<u8, CodecError> {
    let mut sets = sets.clone();
    for nal in nals {
        match nal.kind {
            7 => {
                let sps = set::parse_sps(&nal.rbsp)?;
                let id = usize::from(sps.id);
                sets.sps[id] = Some(sps);
            }
            8 => {
                let pps = set::parse_pps_in(&nal.rbsp, &sets.sps, &sets.subset)?;
                let id = usize::from(pps.id);
                sets.pps[id] = Some(pps);
            }
            15 => store_subset(&mut sets.subset, &nal.rbsp)?,
            1 | 2 | 5 | 20 | 21 => {
                let class = slice_class(nal);
                if nal.kind == 21 && !matches!(nal.extension, Some(nal::Extension::Mvc(_))) {
                    let ready = sets
                        .subset
                        .iter()
                        .any(|sps| sps.as_ref().is_some_and(|sps| sps.avc_3d));
                    if !ready {
                        continue;
                    }
                }
                if nal.kind == 20
                    && !matches!(
                        layer_of(nal.extension, false, false),
                        Layer::Decode(_) | Layer::View(_)
                    )
                {
                    continue;
                }
                let mut bits = Bits::new(&nal.rbsp);
                let header = read_header(
                    &mut bits,
                    &mut sets,
                    nal.kind == 5 || slice_idr(class),
                    nal.ref_idc != 0,
                    class,
                )?;
                let Some(sps) = sets.sequence(header.sps_id, header.subset) else {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "missing sps",
                    });
                };
                return Ok(sps.bit_depth);
            }
            _ => {}
        }
    }
    Ok(current)
}

fn decode_au<S: Sample>(
    sets: &mut Sets,
    poc: &mut Poc,
    dpb: &mut Vec<Frame<S>>,
    nals: &[Nal],
    packet: &Packet,
    grain: &mut crate::sei::GrainHold,
    (pool, spares): (Option<&Pool>, &std::sync::Arc<Spares>),
) -> Result<Vec<Frame<S>>, CodecError> {
    // A picture goes to another thread only when the unit holds nothing
    // but plain slices; the first slice's headers then have the last word.
    // A picture in more slices than `SLICES_HELD` stays here, where each is
    // decoded, or refused, as it is read.
    let plain = nals
        .iter()
        .all(|nal| !matches!(nal.kind, 2 | 3 | 4 | 14 | 15 | 16 | 20 | 21))
        && nals
            .iter()
            .filter(|nal| matches!(nal.kind, 1 | 5))
            .nth(SLICES_HELD)
            .is_none();
    let mut plan = (pool.is_some() && plain).then(RowPlan::default);
    if plan.is_none() {
        settle(dpb)?;
    }
    let mut picture: Option<Frame<S>> = None;
    let mut prior = Vec::new();
    let mut slice_id = 0u16;
    let mut next_mb = 0usize;
    let mut planes = ColourPlanes { active: 0, seen: 0 };
    let mut held_field: Option<Frame<S>> = None;
    let mut messages = Vec::new();
    let mut idr_pic = false;
    let mut extension_pic = false;
    let mut maps = crate::fmo::Maps::default();
    let mut index = 0usize;
    while index < nals.len() {
        let kind = nals[index].kind;
        match kind {
            7 | 8 | 15 => {
                maps.forget();
                if kind == 7 {
                    let sps = set::parse_sps(&nals[index].rbsp)?;
                    let id = usize::from(sps.id);
                    sets.sps[id] = Some(sps);
                } else if kind == 15 {
                    store_subset(&mut sets.subset, &nals[index].rbsp)?;
                } else {
                    let pps = set::parse_pps_in(&nals[index].rbsp, &sets.sps, &sets.subset)?;
                    let id = usize::from(pps.id);
                    sets.pps[id] = Some(pps);
                }
                index += 1;
            }
            14 => index += 1,
            20 => {
                let started = picture.is_some();
                match layer_of(nals[index].extension, started, extension_pic) {
                    Layer::Decode(svc) => {
                        extension_pic = true;
                        if svc.idr {
                            idr_pic = true;
                        }
                        let built = decode_slice(
                            sets,
                            poc,
                            dpb,
                            SliceCursor {
                                nal: &nals[index],
                                idr: svc.idr,
                                slice_id,
                                packet,
                                intra: None,
                                inter: None,
                            },
                            AuScratch {
                                picture: &mut picture,
                                next_mb: &mut next_mb,
                                prior: &mut prior,
                                planes: &mut planes,
                                held: &mut held_field,
                                layer: None,
                                jobs: &mut None,
                                spares: None,
                                maps: &mut maps,
                            },
                        )?;
                        if built {
                            slice_id = slice_id.saturating_add(1);
                        }
                        index += 1;
                    }
                    Layer::Inter(svc) => {
                        let Some(mut base) = picture.take() else {
                            return Err(CodecError::Unsupported {
                                what: "inter-layer prediction",
                            });
                        };
                        let complete = next_mb == base.mb_w.saturating_mul(base.h / 16);
                        if !complete {
                            return Err(CodecError::Malformed {
                                at_bit: 0,
                                what: "incomplete picture",
                            });
                        }
                        mb::deblock(&mut base);
                        next_mb = 0;
                        extension_pic = true;
                        if svc.idr {
                            idr_pic = true;
                        }
                        let built = decode_slice(
                            sets,
                            poc,
                            dpb,
                            SliceCursor {
                                nal: &nals[index],
                                idr: svc.idr,
                                slice_id,
                                packet,
                                intra: None,
                                inter: None,
                            },
                            AuScratch {
                                picture: &mut picture,
                                next_mb: &mut next_mb,
                                prior: &mut prior,
                                planes: &mut planes,
                                held: &mut held_field,
                                layer: Some(&base),
                                jobs: &mut None,
                                spares: None,
                                maps: &mut maps,
                            },
                        )?;
                        if built {
                            slice_id = slice_id.saturating_add(1);
                        }
                        let keep_base = picture.as_ref().is_some_and(|enhancement| {
                            base.referenced && (base.w != enhancement.w || base.h != enhancement.h)
                        });
                        if keep_base {
                            mark_base(dpb, &mut base, poc);
                            base.output = false;
                            base.seal();
                            dpb.push(base);
                        }
                        index += 1;
                    }
                    Layer::View(mvc) => {
                        extension_pic = true;
                        if mvc.idr {
                            idr_pic = true;
                        }
                        let built = decode_slice(
                            sets,
                            poc,
                            dpb,
                            SliceCursor {
                                nal: &nals[index],
                                idr: mvc.idr,
                                slice_id,
                                packet,
                                intra: None,
                                inter: None,
                            },
                            AuScratch {
                                picture: &mut picture,
                                next_mb: &mut next_mb,
                                prior: &mut prior,
                                planes: &mut planes,
                                held: &mut held_field,
                                layer: None,
                                jobs: &mut None,
                                spares: None,
                                maps: &mut maps,
                            },
                        )?;
                        if built {
                            slice_id = slice_id.saturating_add(1);
                        }
                        index += 1;
                    }
                    Layer::Refuse(what) => {
                        return Err(CodecError::Unsupported { what });
                    }
                    Layer::Skip => index += 1,
                }
            }
            21 => {
                if let Some(nal::Extension::ThreeD(three)) = nals[index].extension {
                    let ready = sets
                        .subset
                        .iter()
                        .any(|sps| sps.as_ref().is_some_and(|sps| sps.avc_3d));
                    if picture.is_none() && !extension_pic && ready {
                        extension_pic = true;
                        if three.idr {
                            idr_pic = true;
                        }
                        let built = decode_slice(
                            sets,
                            poc,
                            dpb,
                            SliceCursor {
                                nal: &nals[index],
                                idr: three.idr,
                                slice_id,
                                packet,
                                intra: None,
                                inter: None,
                            },
                            AuScratch {
                                picture: &mut picture,
                                next_mb: &mut next_mb,
                                prior: &mut prior,
                                planes: &mut planes,
                                held: &mut held_field,
                                layer: None,
                                jobs: &mut None,
                                spares: None,
                                maps: &mut maps,
                            },
                        )?;
                        if built {
                            slice_id = slice_id.saturating_add(1);
                        }
                    } else if picture.is_none() && !extension_pic {
                        return Err(CodecError::Unsupported { what: "3d" });
                    }
                    index += 1;
                } else if let Some(nal::Extension::Mvc(mvc)) = nals[index].extension {
                    if picture.is_none() && !extension_pic {
                        extension_pic = true;
                        if mvc.idr {
                            idr_pic = true;
                        }
                        let built = decode_slice(
                            sets,
                            poc,
                            dpb,
                            SliceCursor {
                                nal: &nals[index],
                                idr: mvc.idr,
                                slice_id,
                                packet,
                                intra: None,
                                inter: None,
                            },
                            AuScratch {
                                picture: &mut picture,
                                next_mb: &mut next_mb,
                                prior: &mut prior,
                                planes: &mut planes,
                                held: &mut held_field,
                                layer: None,
                                jobs: &mut None,
                                spares: None,
                                maps: &mut maps,
                            },
                        )?;
                        if built {
                            slice_id = slice_id.saturating_add(1);
                        }
                    }
                    index += 1;
                } else if picture.is_none() && !extension_pic {
                    return Err(CodecError::Unsupported { what: "3d" });
                } else {
                    index += 1;
                }
            }
            1 | 5 | 2 => {
                let attached = if kind == 2 {
                    following_parts(nals, index)?
                } else {
                    Attached {
                        intra: None,
                        inter: None,
                        skip: 0,
                    }
                };
                let idr = kind == 5;
                if idr {
                    idr_pic = true;
                }
                let built = decode_slice(
                    sets,
                    poc,
                    dpb,
                    SliceCursor {
                        nal: &nals[index],
                        idr,
                        slice_id,
                        packet,
                        intra: attached.intra,
                        inter: attached.inter,
                    },
                    AuScratch {
                        picture: &mut picture,
                        next_mb: &mut next_mb,
                        prior: &mut prior,
                        planes: &mut planes,
                        held: &mut held_field,
                        layer: None,
                        jobs: &mut plan,
                        spares: Some(spares),
                        maps: &mut maps,
                    },
                )?;
                if built {
                    slice_id = slice_id.saturating_add(1);
                }
                index += 1 + attached.skip;
            }
            3 | 4 => {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "partition",
                });
            }
            6 => {
                messages.extend(crate::sei::payloads(&nals[index].rbsp)?);
                index += 1;
            }
            9..=12 => index += 1,
            16 => {
                let depth = set::parse_dps(&nals[index].rbsp)?;
                let id = usize::from(depth.id);
                if let Some(slot) = sets.dps.get_mut(id) {
                    *slot = Some(depth);
                }
                index += 1;
            }
            // A sequence parameter set extension (13) and the slices of
            // an auxiliary picture (19) describe an alpha plane that is
            // not part of the primary picture. The rest are reserved or
            // left to the application. None changes the primary picture.
            _ => index += 1,
        }
    }
    let Some(pic) = picture else {
        return Ok(Vec::new());
    };
    if next_mb != pic.mb_w * (pic.h / 16) {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "incomplete picture",
        });
    }
    let mut pic = pic;
    if held_field.is_some() {
        mb::deblock(&mut pic);
        let Some(other) = held_field.take() else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "field pair",
            });
        };
        let mut pic = weave(other, pic)?;
        present(&mut pic, &messages, grain, idr_pic)?;
        let mut pictures = prior;
        pictures.extend(finish_picture(poc, dpb, pic)?);
        return Ok(pictures);
    }
    if pic.field {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "incomplete picture",
        });
    }
    if let (Some(plan), Some(pool)) = (plan.take(), pool) {
        // The picture leaves for another thread with the references as its
        // slices saw them. What stays here is its description, which is
        // all that marking, ordering and the next pictures' headers need.
        let published = std::sync::Arc::new(progress::Published::new(
            pic.w,
            pic.h,
            pic.mb_w,
            pool.permits(),
            Some(spares.clone()),
        ));
        let mut meta = pic.clone();
        meta.pending = Some(published.clone());
        present(&mut meta, &messages, grain, idr_pic)?;
        pic.pending = Some(published);
        pic.writer = Some(Writer::default());
        let job = PictureJob {
            pic,
            dpb: dpb.clone(),
            slices: plan.slices,
            spares: spares.clone(),
            shown: meta.shown.clone(),
        };
        pool.run(Box::new(move || run_picture(job)));
        let mut pictures = prior;
        pictures.extend(finish_picture(poc, dpb, meta)?);
        return Ok(pictures);
    }
    if pic.separate_plane {
        mb::deblock(&mut pic);
        exchange_refs(&mut pic, dpb, planes.active);
        if planes.seen != 0b111 {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "incomplete picture",
            });
        }
    } else if pic.writer.is_some() {
        mb::finish_rows(&mut pic);
        pic.writer = None;
    } else {
        mb::deblock(&mut pic);
    }
    present(&mut pic, &messages, grain, idr_pic)?;
    let mut pictures = prior;
    pictures.extend(finish_picture(poc, dpb, pic)?);
    Ok(pictures)
}

fn present<S: Sample>(
    pic: &mut Frame<S>,
    messages: &[crate::sei::Payload],
    hold: &mut crate::sei::GrainHold,
    idr: bool,
) -> Result<(), CodecError> {
    if idr {
        hold.clear();
    }
    let mut explicit = false;
    let mut chosen = None;
    for message in messages {
        if message.kind == crate::sei::PICTURE_TIMING {
            let (pts, duration) = crate::sei::picture_timing(
                &message.data,
                &pic.shown.clock,
                pic.pts,
                pic.duration,
                pic.timescale,
            )?;
            pic.shown.pts = pts;
            pic.shown.duration = duration;
        } else if message.kind == crate::sei::FILM_GRAIN {
            match crate::sei::film_grain(&message.data, S::BITS)? {
                crate::sei::GrainChoice::Cancel => {
                    hold.clear();
                    explicit = true;
                    chosen = None;
                }
                crate::sei::GrainChoice::Ignore => {}
                crate::sei::GrainChoice::Apply(grain, period) => {
                    explicit = true;
                    if period == 0 {
                        hold.clear();
                    } else {
                        hold.store(grain.clone(), pic.poc, period);
                    }
                    chosen = Some(grain);
                }
            }
        }
    }
    if !explicit {
        chosen = hold.for_picture(pic.poc);
    }
    pic.shown.grain = chosen;
    Ok(())
}

struct ColourPlanes {
    active: u8,
    seen: u8,
}

fn exchange_plane<S: Sample>(frame: &mut Frame<S>, plane: u8) {
    match plane {
        1 => std::mem::swap(&mut frame.y, &mut frame.u),
        2 => std::mem::swap(&mut frame.y, &mut frame.v),
        _ => {}
    }
}

fn exchange_refs<S: Sample>(picture: &mut Frame<S>, dpb: &mut [Frame<S>], plane: u8) {
    exchange_plane(picture, plane);
    // Only a 4:4:4 picture can be a reference of this one. Any other keeps
    // its planes, so its chroma format still reads as what it is.
    for frame in dpb.iter_mut().filter(|frame| frame.chroma() == 3) {
        exchange_plane(frame, plane);
    }
}

/// A plane of `len` samples, taken from `spares` when there are some and
/// every sample will be `written`; otherwise new, of `fill`.
fn plane<S: Sample>(
    spares: Option<&std::sync::Arc<Spares>>,
    len: usize,
    fill: S,
    written: bool,
) -> Shared<S> {
    match spares {
        Some(home) if written => Shared::spare(home, len, fill),
        _ => Shared::owned(vec![fill; len]),
    }
}

/// The macroblock records of a new picture, a spare set when one is kept.
/// A spare record keeps what its last picture wrote, apart from the two
/// fields read before a macroblock is decoded: its slice, unset so it reads
/// as not yet decoded, and its field flag. Every other field of a record is
/// written by its macroblock before anything reads it. Those two are unset
/// here when `unset`, or else by the caller before anything reads them.
fn records(spares: Option<&std::sync::Arc<Spares>>, len: usize, unset: bool) -> Shared<Mb> {
    let Some(home) = spares else {
        return Shared::owned(vec![Mb::new(u16::MAX); len]);
    };
    let held = match home.take::<Mb>(len) {
        Some(mut kept) => {
            if unset {
                unset_records(&mut kept);
            }
            kept
        }
        None => vec![Mb::new(u16::MAX); len],
    };
    Shared {
        hold: Hold::Owned(held),
        home: Some(home.clone()),
    }
}

/// Makes `records` read as not yet decoded: see [`records`].
pub(crate) fn unset_records(records: &mut [Mb]) {
    for mb in records {
        mb.slice = u16::MAX;
        mb.col.field_mb = false;
    }
}

fn begin_plane<S: Sample>(
    sps: &Sps,
    header: &Header,
    picture: &mut Frame<S>,
    dpb: &mut [Frame<S>],
    next_mb: &mut usize,
    active: &mut u8,
    fresh: bool,
) -> Result<(), CodecError> {
    if !sps.separate {
        return Ok(());
    }
    let plane = header.colour_plane;
    if !fresh && plane != *active {
        let total = picture.mb_w.saturating_mul(picture.h / 16);
        if *next_mb != total || header.first_mb != 0 {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "colour plane",
            });
        }
        mb::deblock(picture);
        exchange_refs(picture, dpb, *active);
        picture.mb.fill(Mb::new(u16::MAX));
        *next_mb = 0;
    }
    if fresh || plane != *active {
        exchange_refs(picture, dpb, plane);
        *active = plane;
    }
    Ok(())
}

fn interleave<S: Sample>(
    top: &[S],
    bottom: &[S],
    stride: usize,
    rows: usize,
) -> Result<Vec<S>, CodecError> {
    if stride == 0
        || top.len() < stride.saturating_mul(rows)
        || bottom.len() < stride.saturating_mul(rows)
    {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "field pair",
        });
    }
    let mut out = Vec::with_capacity(stride.saturating_mul(rows.saturating_mul(2)));
    for row in 0..rows {
        let start = row * stride;
        out.extend_from_slice(&top[start..start + stride]);
        out.extend_from_slice(&bottom[start..start + stride]);
    }
    Ok(out)
}

fn weave<S: Sample>(first: Frame<S>, second: Frame<S>) -> Result<Frame<S>, CodecError> {
    let (top, bottom) = if first.bottom {
        (second, first)
    } else {
        (first, second)
    };
    if top.bottom || !bottom.bottom || top.w != bottom.w || top.h != bottom.h || top.h == 0 {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "field pair",
        });
    }
    let (c_stride, c_rows) = match top.chroma() {
        3 => (top.w, top.h),
        2 => (top.w / 2, top.h),
        _ => (top.w / 2, top.h / 2),
    };
    let y = interleave(&top.y, &bottom.y, top.w, top.h)?;
    let u = interleave(&top.u, &bottom.u, c_stride, c_rows)?;
    let v = interleave(&top.v, &bottom.v, c_stride, c_rows)?;
    let h = top.h.saturating_mul(2);
    let poc = top.poc.min(bottom.poc);
    let key = top.key || bottom.key;
    let referenced = top.referenced || bottom.referenced;
    let mut frame = top;
    frame.y = y.into();
    frame.u = u.into();
    frame.v = v.into();
    frame.h = h;
    frame.vis_h = frame.vis_h.saturating_mul(2);
    frame.crop_y = frame.crop_y.saturating_mul(2);
    frame.field = false;
    frame.bottom = false;
    frame.mb = vec![Mb::new(u16::MAX); frame.mb_w.saturating_mul(h / 16)].into();
    frame.poc = poc;
    frame.key = key;
    frame.referenced = referenced;
    Ok(frame)
}

fn finish_picture<S: Sample>(
    _poc: &mut Poc,
    dpb: &mut Vec<Frame<S>>,
    mut pic: Frame<S>,
) -> Result<Vec<Frame<S>>, CodecError> {
    let max_ref = dpb_max(dpb, &pic);
    let mut reset = false;
    if pic.referenced {
        if pic.adaptive {
            reset = apply_mmco(dpb, &mut pic, _poc)?;
        } else {
            mark_ref(dpb, &pic, max_ref);
        }
    }
    let reorder = pic_reorder(&pic);
    // Clause C.4.4: a picture that reset the memory with operation 5 is
    // stored once every picture before it has been output, as after an
    // IDR picture; its order count now starts again from 0.
    let mut out = if reset {
        take_output(dpb, 0)
    } else {
        Vec::new()
    };
    pic.seal();
    dpb.push(pic);
    dpb.retain(|frame| frame.referenced || frame.output);
    out.extend(take_output(dpb, reorder));
    Ok(out)
}

fn dpb_max<S: Sample>(dpb: &[Frame<S>], pic: &Frame<S>) -> usize {
    let _ = dpb;
    pic.max_ref.clamp(1, 16)
}

fn pic_reorder<S: Sample>(pic: &Frame<S>) -> usize {
    pic.reorder
}

fn mark_ref<S: Sample>(dpb: &mut [Frame<S>], pic: &Frame<S>, max_ref: usize) {
    let same = |frame: &&Frame<S>| frame.w == pic.w && frame.h == pic.h;
    let mut short = dpb
        .iter()
        .filter(|frame| frame.referenced && !frame.long_term && same(frame))
        .count();
    let long = dpb
        .iter()
        .filter(|frame| frame.referenced && frame.long_term && same(frame))
        .count();
    short += 1;
    while short + long > max_ref && short > 0 {
        if let Some(pos) = oldest_short(dpb, pic.frame_num, pic.max_fn, (pic.w, pic.h)) {
            dpb[pos].referenced = false;
            short -= 1;
        } else {
            break;
        }
    }
}

/// Marks the references of a base layer for its picture `base`, which
/// joins them only to be predicted from by later base pictures. Commands it
/// brings act on its own layer, and on a copy of the marking state, as the
/// layer above brings its own. Where they do not hold together, as the
/// layer was damaged, the sliding window keeps the count instead.
fn mark_base<S: Sample>(dpb: &mut [Frame<S>], base: &mut Frame<S>, poc: &Poc) {
    if base.adaptive {
        if apply_mmco(dpb, base, &mut poc.clone()).is_ok() {
            return;
        }
        base.long_term = false;
    }
    let max_ref = dpb_max(dpb, base);
    mark_ref(dpb, base, max_ref);
}

/// Drops the references no picture of `size` or of the layer beside it can
/// predict from. A sequence changes size only at an IDR picture, which
/// drops them all; without one, the sliding window counts each size apart,
/// so a file that kept changing size kept every reference it ever made.
/// When there is a subset sequence set, the unit may hold a second picture
/// of another size, a scalable layer or a depth view, so the size decoded
/// last keeps its references too.
fn drop_other_sizes<S: Sample>(dpb: &mut [Frame<S>], size: (usize, usize), layered: bool) {
    let other = |frame: &Frame<S>| frame.referenced && (frame.w, frame.h) != size;
    let beside = dpb
        .iter()
        .rev()
        .find(|frame| layered && other(frame))
        .map(|frame| (frame.w, frame.h));
    for frame in dpb.iter_mut() {
        if other(frame) && Some((frame.w, frame.h)) != beside {
            frame.referenced = false;
        }
    }
}

/// Clause 8.2.5. Adaptive marking replaces the sliding window for this
/// picture. Returns whether operation 5 reset the memory. Only pictures of
/// this one's size are marked and counted: a scalable stream's layers are
/// each marked by their own pictures.
fn apply_mmco<S: Sample>(
    dpb: &mut [Frame<S>],
    pic: &mut Frame<S>,
    poc: &mut Poc,
) -> Result<bool, CodecError> {
    let size = (pic.w, pic.h);
    let own = |frame: &Frame<S>| (frame.w, frame.h) == size;
    let mut current_long = false;
    let mut reset = false;
    for mark in pic.mmco.clone() {
        match mark.op {
            1 | 3 => {
                let target = i32::try_from(pic.frame_num).unwrap_or(0)
                    - i32::try_from(mark.arg).unwrap_or(0)
                    - 1;
                let coded_only = mark.op == 3;
                let Some(pos) =
                    short_at(dpb, target, (pic.frame_num, pic.max_fn), size, coded_only)
                else {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "mmco",
                    });
                };
                if mark.op == 1 {
                    dpb[pos].referenced = false;
                } else {
                    let idx = i32::try_from(mark.arg2).unwrap_or(i32::MAX);
                    assign_long(dpb, pos, idx, poc.max_long)?;
                }
            }
            2 => {
                let idx = i32::try_from(mark.arg).unwrap_or(i32::MAX);
                if let Some(frame) = dpb.iter_mut().find(|frame| {
                    own(frame) && frame.referenced && frame.long_term && frame.long_idx == idx
                }) {
                    frame.referenced = false;
                }
            }
            4 => {
                if mark.arg > 16 {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "mmco",
                    });
                }
                if mark.arg == 0 {
                    poc.max_long = None;
                    for frame in dpb.iter_mut().filter(|frame| own(frame) && frame.long_term) {
                        frame.referenced = false;
                    }
                } else {
                    let max = mark.arg - 1;
                    poc.max_long = Some(u8::try_from(max).unwrap_or(0));
                    for frame in dpb.iter_mut().filter(|frame| own(frame)) {
                        if frame.long_term && frame.long_idx > i32::try_from(max).unwrap_or(0) {
                            frame.referenced = false;
                        }
                    }
                }
            }
            5 => {
                for frame in dpb.iter_mut().filter(|frame| own(frame)) {
                    frame.referenced = false;
                }
                pic.frame_num = 0;
                poc.prev_frame_num = 0;
                poc.prev_frame_num_offset = 0;
                poc.max_long = None;
                reset = true;
            }
            6 => {
                let idx = i32::try_from(mark.arg).unwrap_or(i32::MAX);
                let allowed = poc
                    .max_long
                    .is_some_and(|max| idx >= 0 && idx <= i32::from(max));
                if !allowed {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "mmco",
                    });
                }
                for frame in dpb.iter_mut().filter(|frame| own(frame)) {
                    if frame.long_term && frame.long_idx == idx {
                        frame.referenced = false;
                    }
                }
                pic.long_term = true;
                pic.long_idx = idx;
                current_long = true;
            }
            _ => {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "mmco",
                });
            }
        }
    }
    if !current_long {
        pic.long_term = false;
    }
    pic.mmco.clear();
    let refs = dpb
        .iter()
        .filter(|frame| own(frame) && frame.referenced)
        .count()
        + 1;
    if refs > pic.max_ref {
        return Err(CodecError::Limit {
            what: "reference frames",
        });
    }
    if reset {
        // Clause 8.2.1: the picture's order counts become relative to
        // `tempPicOrderCnt`, and the next picture's are counted from
        // them, with a most significant part of 0.
        let temp = if pic.field && pic.bottom {
            pic.field_poc[1]
        } else if pic.field {
            pic.field_poc[0]
        } else {
            pic.field_poc[0].min(pic.field_poc[1])
        };
        pic.field_poc = pic.field_poc.map(|order| order.saturating_sub(temp));
        pic.poc = pic.poc.saturating_sub(temp);
        poc.prev_poc_msb = 0;
        poc.prev_poc_lsb = if pic.field && pic.bottom {
            0
        } else {
            pic.field_poc[0]
        };
    }
    Ok(reset)
}

fn short_at<S: Sample>(
    dpb: &[Frame<S>],
    pic_num: i32,
    (current, max_fn): (u32, u32),
    size: (usize, usize),
    coded_only: bool,
) -> Option<usize> {
    dpb.iter().enumerate().find_map(|(index, frame)| {
        if frame.referenced
            && !frame.long_term
            && (frame.w, frame.h) == size
            && !(coded_only && frame.nonexisting)
            && wrapped(frame, current, max_fn) == pic_num
        {
            Some(index)
        } else {
            None
        }
    })
}

fn wrapped<S: Sample>(frame: &Frame<S>, current: u32, max_fn: u32) -> i32 {
    let mut number = i32::try_from(frame.frame_num).unwrap_or(0);
    if frame.frame_num > current {
        number -= i32::try_from(max_fn).unwrap_or(0);
    }
    number
}

fn assign_long<S: Sample>(
    dpb: &mut [Frame<S>],
    pos: usize,
    idx: i32,
    max_long: Option<u8>,
) -> Result<(), CodecError> {
    let allowed = max_long.is_some_and(|max| idx >= 0 && idx <= i32::from(max));
    if !allowed {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "mmco",
        });
    }
    let size = (dpb[pos].w, dpb[pos].h);
    for (index, frame) in dpb.iter_mut().enumerate() {
        let own = (frame.w, frame.h) == size;
        if index != pos && own && frame.long_term && frame.long_idx == idx {
            frame.referenced = false;
        }
    }
    dpb[pos].long_term = true;
    dpb[pos].long_idx = idx;
    Ok(())
}

fn oldest_short<S: Sample>(
    dpb: &[Frame<S>],
    current: u32,
    max_fn: u32,
    size: (usize, usize),
) -> Option<usize> {
    let (w, h) = size;
    dpb.iter()
        .enumerate()
        .filter(|(_, frame)| frame.referenced && !frame.long_term && frame.w == w && frame.h == h)
        .min_by_key(|(_, frame)| wrapped(frame, current, max_fn))
        .map(|(index, _)| index)
}

/// Clause 8.2.5.2. Each missing frame_num becomes a non-existing short-term reference
/// and can slide an older reference out. Those pictures are not displayed and are not
/// eligible as inter references.
///
/// A gap the sequence does not allow is a loss of pictures. As FFmpeg does, each
/// missing frame is then a copy of the latest short-term reference, two order counts
/// after it, which the pictures that follow predict from.
fn fill_frame_num_gap<S: Sample>(
    sps: &Sps,
    state: &mut Poc,
    dpb: &mut Vec<Frame<S>>,
    frame_num: u32,
) -> Result<(), CodecError> {
    if !state.have_ref {
        return Ok(());
    }
    let max_fn = 1u32 << sps.log2_max_frame_num;
    if max_fn == 0 {
        return Ok(());
    }
    let mut unused = state.prev_frame_num.wrapping_add(1) % max_fn;
    if frame_num == state.prev_frame_num || frame_num == unused {
        return Ok(());
    }
    let lost = !sps.gaps_allowed;
    let mut repeated = None;
    if lost {
        repeated = latest_short(dpb, sps, state.prev_frame_num).cloned();
    }
    // As FFmpeg does, only the last `max_num_ref_frames` missing frames
    // are made: the earlier ones would slide out unused. A gap can be
    // 65,535 frames long and take nine bytes to ask for.
    let missing = frame_num.wrapping_add(max_fn).wrapping_sub(unused) % max_fn;
    let keep = if lost {
        u32::from(sps.max_num_ref_frames)
    } else {
        u32::from(sps.max_num_ref_frames).clamp(1, 16)
    };
    if missing > keep {
        let first = frame_num.wrapping_add(max_fn).wrapping_sub(keep) % max_fn;
        let before = first.wrapping_add(max_fn).wrapping_sub(1) % max_fn;
        if before < state.prev_frame_num {
            state.prev_frame_num_offset = state.prev_frame_num_offset.wrapping_add(max_fn);
        }
        state.prev_frame_num = before;
        unused = first;
        if !lost {
            // Those earlier ones would have slid every short-term
            // reference out on their way.
            let size = (sps.width as usize, sps.height as usize);
            for frame in dpb.iter_mut() {
                if !frame.long_term && (frame.w, frame.h) == size {
                    frame.referenced = false;
                }
            }
        }
    }
    let mut steps = 0u32;
    while unused != frame_num {
        if steps >= max_fn {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "frame_num gap",
            });
        }
        steps += 1;
        let (poc, offset) = ghost_order(sps, state, unused)?;
        let ghost = match &repeated {
            Some(prev) => copied_frame(sps, prev, unused),
            None => absent_frame(sps, unused, poc),
        };
        if repeated.is_some() {
            repeated = Some(ghost.clone());
        }
        mark_ref(dpb, &ghost, ghost.max_ref);
        state.prev_frame_num = unused;
        state.prev_frame_num_offset = offset;
        dpb.push(ghost);
        dpb.retain(|frame| frame.referenced || frame.output);
        unused = unused.wrapping_add(1) % max_fn;
    }
    Ok(())
}

/// A stamp no picture has had.
pub(crate) fn next_stamp() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The short-term reference decoded last, of the sequence's size, that holds
/// samples: the one whose frame_num is nearest before `current`.
fn latest_short<'a, S: Sample>(
    dpb: &'a [Frame<S>],
    sps: &Sps,
    current: u32,
) -> Option<&'a Frame<S>> {
    let max_fn = 1u32 << sps.log2_max_frame_num;
    dpb.iter()
        .filter(|frame| {
            frame.referenced
                && !frame.long_term
                && !frame.nonexisting
                && frame.w == sps.width as usize
                && frame.h == sps.height as usize
        })
        .max_by_key(|frame| wrapped(frame, current, max_fn))
}

/// A missing frame that repeats `prev`, as a short-term reference that is not shown.
fn copied_frame<S: Sample>(sps: &Sps, prev: &Frame<S>, frame_num: u32) -> Frame<S> {
    let mut frame = prev.clone();
    frame.frame_num = frame_num;
    frame.poc = prev.poc.saturating_add(2);
    frame.field_poc = prev.field_poc.map(|order| order.saturating_add(2));
    frame.referenced = true;
    frame.long_term = false;
    frame.long_idx = -1;
    frame.output = false;
    frame.key = false;
    frame.adaptive = false;
    frame.mmco = Vec::new();
    frame.max_ref = usize::from(sps.max_num_ref_frames).clamp(1, 16);
    frame.max_fn = 1u32 << sps.log2_max_frame_num;
    frame
}

fn ghost_order(sps: &Sps, state: &Poc, frame_num: u32) -> Result<(i32, u32), CodecError> {
    let max_fn = 1u32 << sps.log2_max_frame_num;
    let offset = if frame_num < state.prev_frame_num {
        state.prev_frame_num_offset.wrapping_add(max_fn)
    } else {
        state.prev_frame_num_offset
    };
    let poc = if sps.poc_type == 1 {
        poc_type1(sps, offset, frame_num, true, [0, 0])?
    } else if sps.poc_type == 2 {
        poc_type2(offset, frame_num, true)?
    } else {
        0
    };
    Ok((poc, offset))
}

fn absent_frame<S: Sample>(sps: &Sps, frame_num: u32, poc: i32) -> Frame<S> {
    Frame {
        y: Shared::default(),
        u: Shared::default(),
        v: Shared::default(),
        mb: Shared::default(),
        w: sps.width as usize,
        h: sps.height as usize,
        mb_w: sps.mb_width,
        poc,
        field_poc: [poc; 2],
        frame_num,
        referenced: true,
        long_term: false,
        long_idx: -1,
        output: false,
        key: false,
        pts: 0,
        duration: 0,
        timescale: 0,
        crop_x: 0,
        crop_y: 0,
        vis_w: 0,
        vis_h: 0,
        range: sps.range,
        primaries: sps.primaries,
        transfer: sps.transfer,
        matrix: sps.matrix,
        sample_aspect: sps.sample_aspect,
        num_units: sps.num_units,
        time_scale: sps.time_scale,
        fixed_rate: sps.fixed_frame_rate,
        nonexisting: true,
        stamp: next_stamp(),
        separate_plane: sps.separate,
        field: false,
        mbaff: false,
        bottom: false,
        max_ref: usize::from(sps.max_num_ref_frames).clamp(1, 16),
        reorder: 0,
        adaptive: false,
        mmco: Vec::new(),
        max_fn: 1u32 << sps.log2_max_frame_num,
        view_id: 0,
        inter_view: false,
        depth: false,
        dps_id: 0,
        shown: Shown::plain(0, 0),
        svc_left: 0,
        svc_top: 0,
        svc_right: 0,
        svc_bottom: 0,
        levels: Vec::new().into(),
        pending: None,
        writer: None,
    }
}

/// The pictures whose turn it is to be shown, in order. Each is still to
/// be turned into an output; one decoded on another thread may not be
/// finished yet.
fn take_output<S: Sample>(dpb: &mut Vec<Frame<S>>, keep: usize) -> Vec<Frame<S>> {
    let mut out = Vec::new();
    loop {
        let pending: Vec<usize> = dpb
            .iter()
            .enumerate()
            .filter(|(_, f)| f.output)
            .map(|(i, _)| i)
            .collect();
        if pending.len() <= keep {
            break;
        }
        let pos = pending.into_iter().min_by_key(|&i| dpb[i].poc).unwrap_or(0);
        dpb[pos].output = false;
        if !dpb[pos].nonexisting {
            out.push(dpb[pos].clone());
        }
    }
    dpb.retain(|frame| frame.referenced || frame.output);
    out
}

fn wide_plane<S: Sample>(len: usize) -> Option<Vec<u16>> {
    if S::BITS > 8 {
        Some(Vec::with_capacity(len))
    } else {
        None
    }
}

/// The visible part of a plane `stride` samples wide: `w` by `h` from
/// column `x0` and row `y0`.
#[derive(Clone, Copy)]
struct Window {
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

/// Every row of `window` in `plane`, packed as [`pack_row`] packs one.
/// When the window is as wide as the plane its rows lie end to end, as
/// with a 720×1280 or 1920×1080 picture, and go in one copy rather than
/// a copy each.
fn pack_plane<S: Sample>(
    plane: &[S],
    window: Window,
    eight: &mut Vec<u8>,
    mut wide: Option<&mut Vec<u16>>,
) {
    let Window {
        stride,
        x0,
        y0,
        w,
        h,
    } = window;
    if x0 == 0 && w == stride {
        pack_row(&plane[y0 * stride..(y0 + h) * stride], eight, wide);
        return;
    }
    for row in 0..h {
        let src = (y0 + row) * stride + x0;
        pack_row(&plane[src..src + w], eight, wide.as_deref_mut());
    }
}

fn pack_row<S: Sample>(src: &[S], eight: &mut Vec<u8>, mut wide: Option<&mut Vec<u16>>) {
    // 8-bit pictures have no wide plane; the row is a plain copy, added
    // straight on the end, so the plane is never zeroed first.
    if wide.is_none() {
        eight.extend(src.iter().map(|sample| sample.pack_eight()));
        return;
    }
    for sample in src {
        eight.push(sample.pack_eight());
        if let (Some(plane), Some(value)) = (wide.as_mut(), sample.pack_wide()) {
            plane.push(value);
        }
    }
}

fn wide_output<S: Sample>(
    width: u32,
    height: u32,
    y: Option<Vec<u16>>,
    u: Option<Vec<u16>>,
    v: Option<Vec<u16>>,
) -> (Option<Yuv420p10>, Option<Yuv420High>) {
    let (Some(y), Some(u), Some(v)) = (y, u, v) else {
        return (None, None);
    };
    if S::BITS == 10 {
        (Yuv420p10::try_new(width, height, y, u, v).ok(), None)
    } else {
        (
            None,
            Yuv420High::try_new(S::BITS as u8, width, height, y, u, v).ok(),
        )
    }
}

fn emit<S: Sample>(frame: &Frame<S>) -> Option<VideoOutput> {
    if frame.nonexisting {
        return None;
    }
    // A picture decoded on another thread is shown once it is whole.
    if let Some(published) = &frame.pending {
        let mut whole = frame.clone();
        fill(&mut whole, published.planes().ok()?);
        return emit_whole(&whole);
    }
    emit_whole(frame)
}

/// [`emit`] for a picture nothing here needs any more. When its planes
/// are held nowhere else, are 8-bit 4:2:0, and its visible part is their
/// first rows, those rows are the output as they stand, without a copy,
/// as FFmpeg hands out the very buffer a picture was decoded into.
fn emit_owned<S: Sample>(mut frame: Frame<S>) -> Option<VideoOutput> {
    if frame.pending.is_some() || !in_place(&mut frame) {
        return emit(&frame);
    }
    emit_planes(&mut frame)
}

/// Whether [`emit_planes`] can hand out `frame`'s planes as they stand: no
/// one else holds them, they are 8-bit 4:2:0 with nothing to add, and the
/// visible part is their first rows.
fn in_place<S: Sample>(frame: &mut Frame<S>) -> bool {
    let (w, h) = (frame.vis_w as usize, frame.vis_h as usize);
    S::BITS == 8
        && !frame.nonexisting
        && frame.shown.grain.is_none()
        && frame.chroma() == 1
        && frame.crop_x == 0
        && frame.crop_y == 0
        && w == frame.w
        && w % 2 == 0
        && h <= frame.h
        && frame.y.sole()
        && frame.u.sole()
        && frame.v.sole()
}

/// The output made of `frame`'s own planes, cut to the visible rows, for
/// a frame [`in_place`] passed. Its planes are left empty.
fn emit_planes<S: Sample>(frame: &mut Frame<S>) -> Option<VideoOutput> {
    let (w, h) = (frame.vis_w as usize, frame.vis_h as usize);
    let mut planes = [&mut frame.y, &mut frame.u, &mut frame.v]
        .map(|plane| plane.take_sole().map(S::into_eight));
    let sizes = [w * h, (w / 2) * (h / 2), (w / 2) * (h / 2)];
    let [Some(Ok(y)), Some(Ok(u)), Some(Ok(v))] = &mut planes else {
        return None;
    };
    for (plane, size) in [&mut *y, &mut *u, &mut *v].into_iter().zip(sizes) {
        plane.truncate(size);
    }
    let picture = Yuv420p::try_new(
        frame.vis_w,
        frame.vis_h,
        std::mem::take(y),
        std::mem::take(u),
        std::mem::take(v),
    )
    .ok()?;
    Some(output_420(frame, picture, None, None))
}

/// [`emit`] for a picture whose planes are here.
fn emit_whole<S: Sample>(frame: &Frame<S>) -> Option<VideoOutput> {
    if frame.shown.grain.is_some() {
        let mut copy = frame.clone();
        if let Some(grain) = copy.shown.grain.take() {
            let chroma = copy.chroma();
            let width = copy.w;
            let height = copy.h;
            crate::grain::apply(
                &mut copy.y,
                &mut copy.u,
                &mut copy.v,
                width,
                height,
                chroma,
                &grain,
            );
        }
        return emit_picture(&copy);
    }
    emit_picture(frame)
}

fn emit_picture<S: Sample>(frame: &Frame<S>) -> Option<VideoOutput> {
    match frame.chroma() {
        2 => emit_422(frame),
        3 => emit_444(frame),
        _ => emit_420(frame),
    }
}

fn emit_420<S: Sample>(frame: &Frame<S>) -> Option<VideoOutput> {
    let x0 = frame.crop_x as usize;
    let y0 = frame.crop_y as usize;
    let w = frame.vis_w as usize;
    let h = frame.vis_h as usize;
    let mut y = Vec::with_capacity(w * h);
    let mut u = Vec::with_capacity((w / 2) * (h / 2));
    let mut v = Vec::with_capacity((w / 2) * (h / 2));
    let mut y_wide = wide_plane::<S>(w * h);
    let mut u_wide = wide_plane::<S>((w / 2) * (h / 2));
    let mut v_wide = wide_plane::<S>((w / 2) * (h / 2));
    let luma = Window {
        stride: frame.w,
        x0,
        y0,
        w,
        h,
    };
    pack_plane(&frame.y, luma, &mut y, y_wide.as_mut());
    let chroma = Window {
        stride: frame.w / 2,
        x0: x0 / 2,
        y0: y0 / 2,
        w: w / 2,
        h: h / 2,
    };
    pack_plane(&frame.u, chroma, &mut u, u_wide.as_mut());
    pack_plane(&frame.v, chroma, &mut v, v_wide.as_mut());
    let picture = Yuv420p::try_new(frame.vis_w, frame.vis_h, y, u, v).ok()?;
    let (yuv420p10, yuv420_high) =
        wide_output::<S>(frame.vis_w, frame.vis_h, y_wide, u_wide, v_wide);
    Some(output_420(frame, picture, yuv420p10, yuv420_high))
}

fn output_420<S: Sample>(
    frame: &Frame<S>,
    picture: Yuv420p,
    yuv420p10: Option<Yuv420p10>,
    yuv420_high: Option<Yuv420High>,
) -> VideoOutput {
    VideoOutput {
        picture,
        yuv420p10,
        yuv420_high,
        yuv422: None,
        yuv422_high: None,
        yuv444: None,
        yuv444_high: None,
        pts: frame.shown.pts,
        duration: frame.shown.duration,
        timescale: frame.timescale,
        keyframe: frame.key,
        range: frame.range,
        primaries: frame.primaries,
        transfer: frame.transfer,
        matrix: frame.matrix,
        sample_aspect: frame.sample_aspect,
        timing: SequenceTiming {
            num_units: frame.num_units,
            time_scale: frame.time_scale,
            fixed: frame.fixed_rate,
        },
    }
}

fn emit_422<S: Sample>(frame: &Frame<S>) -> Option<VideoOutput> {
    let packed = pack_visible(frame, 2, 1)?;
    let (yuv422, yuv422_high) = if S::BITS == 8 {
        (
            Yuv422p::try_new(frame.vis_w, frame.vis_h, packed.y, packed.u, packed.v).ok(),
            None,
        )
    } else {
        let (Some(y), Some(u), Some(v)) = (packed.y_wide, packed.u_wide, packed.v_wide) else {
            return None;
        };
        (
            None,
            Yuv422High::try_new(S::BITS as u8, frame.vis_w, frame.vis_h, y, u, v).ok(),
        )
    };
    Some(output_of(
        frame,
        packed.picture,
        yuv422,
        yuv422_high,
        None,
        None,
    ))
}

fn emit_444<S: Sample>(frame: &Frame<S>) -> Option<VideoOutput> {
    let packed = pack_visible(frame, 1, 1)?;
    let (yuv444, yuv444_high) = if S::BITS == 8 {
        (
            Yuv444p::try_new(frame.vis_w, frame.vis_h, packed.y, packed.u, packed.v).ok(),
            None,
        )
    } else {
        let (Some(y), Some(u), Some(v)) = (packed.y_wide, packed.u_wide, packed.v_wide) else {
            return None;
        };
        (
            None,
            Yuv444High::try_new(S::BITS as u8, frame.vis_w, frame.vis_h, y, u, v).ok(),
        )
    };
    Some(output_of(
        frame,
        packed.picture,
        None,
        None,
        yuv444,
        yuv444_high,
    ))
}

struct Packed {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    y_wide: Option<Vec<u16>>,
    u_wide: Option<Vec<u16>>,
    v_wide: Option<Vec<u16>>,
    picture: Yuv420p,
}

fn pack_visible<S: Sample>(frame: &Frame<S>, sub_w: usize, sub_h: usize) -> Option<Packed> {
    let x0 = frame.crop_x as usize;
    let y0 = frame.crop_y as usize;
    let w = frame.vis_w as usize;
    let h = frame.vis_h as usize;
    let cw = w / sub_w;
    let ch = h / sub_h;
    let (y, y_wide) = pack_rect(&frame.y, frame.w, x0, y0, w, h)?;
    let (u, u_wide) = pack_rect(
        &frame.u,
        frame.chroma_stride(),
        x0 / sub_w,
        y0 / sub_h,
        cw,
        ch,
    )?;
    let (v, v_wide) = pack_rect(
        &frame.v,
        frame.chroma_stride(),
        x0 / sub_w,
        y0 / sub_h,
        cw,
        ch,
    )?;
    let view_w = w / 2 * 2;
    let view_h = h / 2 * 2;
    let picture = if view_w >= 2 && view_h >= 2 {
        let cu = view_w / 2;
        let cv = view_h / 2;
        let mut u420 = vec![0u8; cu * cv];
        let mut v420 = vec![0u8; cu * cv];
        for row in 0..cv {
            for col in 0..cu {
                let sx = col * (2 / sub_w);
                let sy = row * (2 / sub_h);
                u420[row * cu + col] = u[sy * cw + sx];
                v420[row * cu + col] = v[sy * cw + sx];
            }
        }
        let mut y420 = vec![0u8; view_w * view_h];
        for row in 0..view_h {
            y420[row * view_w..row * view_w + view_w]
                .copy_from_slice(&y[row * w..row * w + view_w]);
        }
        Yuv420p::try_new(view_w as u32, view_h as u32, y420, u420, v420).ok()?
    } else {
        Yuv420p::try_new(2, 2, vec![0; 4], vec![0; 1], vec![0; 1]).ok()?
    };
    Some(Packed {
        y,
        u,
        v,
        y_wide,
        u_wide,
        v_wide,
        picture,
    })
}

fn pack_rect<S: Sample>(
    plane: &[S],
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) -> Option<(Vec<u8>, Option<Vec<u16>>)> {
    if w == 0 || h == 0 {
        return None;
    }
    let mut eight = Vec::with_capacity(w * h);
    let mut wide = wide_plane::<S>(w * h);
    for row in 0..h {
        let start = (y0 + row).checked_mul(stride)?.checked_add(x0)?;
        let src = plane.get(start..start + w)?;
        pack_row(src, &mut eight, wide.as_mut());
    }
    Some((eight, wide))
}

fn output_of<S: Sample>(
    frame: &Frame<S>,
    picture: Yuv420p,
    yuv422: Option<Yuv422p>,
    yuv422_high: Option<Yuv422High>,
    yuv444: Option<Yuv444p>,
    yuv444_high: Option<Yuv444High>,
) -> VideoOutput {
    VideoOutput {
        picture,
        yuv420p10: None,
        yuv420_high: None,
        yuv422,
        yuv422_high,
        yuv444,
        yuv444_high,
        pts: frame.shown.pts,
        duration: frame.shown.duration,
        timescale: frame.timescale,
        keyframe: frame.key,
        range: frame.range,
        primaries: frame.primaries,
        transfer: frame.transfer,
        matrix: frame.matrix,
        sample_aspect: frame.sample_aspect,
        timing: SequenceTiming {
            num_units: frame.num_units,
            time_scale: frame.time_scale,
            fixed: frame.fixed_rate,
        },
    }
}

pub(crate) struct Slice<'a> {
    /// Borrowed while the slice is decoded where it was read; owned once
    /// it has been handed to another thread.
    sps: std::borrow::Cow<'a, Sps>,
    pps: std::borrow::Cow<'a, Pps>,
    kind: u8,
    poc: i32,
    qp: i32,
    cabac: bool,
    deblock: u8,
    off_a: i32,
    off_b: i32,
    ref0: Vec<usize>,
    ref1: Vec<usize>,
    poc0: Vec<i32>,
    poc1: Vec<i32>,
    long0: Vec<bool>,
    long1: Vec<bool>,
    /// The second weight of each pair of references under implicit
    /// weighting, list 0's index times `poc1.len()` plus list 1's; empty
    /// when the slice does not weight that way.
    implicit: Vec<i16>,
    /// For each list, the decoded-picture-buffer slot and order count of
    /// reference index `i` at `i + 1`, and −1 and 0 for index −1 and any
    /// index past the list: what a macroblock keeps of its references.
    /// One entry for each byte, so an index read as a byte finds one.
    bound: [[(i8, i32); 256]; 2],
    weighted: bool,
    /// For each list, bit `i` set when reference index `i` is weighted by
    /// the default weights, which leave a prediction as it is: every bit
    /// when the slice is not weighted.
    unweighted: [u32; 2],
    luma_denom: i32,
    chroma_denom: i32,
    yw: [[i32; 32]; 2],
    yo: [[i32; 32]; 2],
    cw: [[[i32; 2]; 32]; 2],
    co: [[[i32; 2]; 32]; 2],
    num_ref_l0: usize,
    num_ref_l1: usize,
    spatial_direct: bool,
    /// Macroblock address where this slice starts.
    origin: usize,
    /// Next address in the same slice group. Empty means the next address is one higher.
    group_next: std::sync::Arc<[usize]>,
    /// `sp_for_switch_flag`. SI reconstruction always switches.
    sp_switch: bool,
    /// QSY. Zero when the slice is not SP or SI.
    qs: i32,
    /// Base mode. Intra reference-layer macroblocks are copied. Inter ones
    /// inherit list-0 motion. When `adaptive_base` is set, each macroblock
    /// carries its own flag and this default is unused.
    base_mode: bool,
    /// `adaptive_base_mode_flag`. The macroblock layer reads `base_mode_flag`.
    adaptive_base: bool,
    /// `adaptive_motion_prediction_flag`. Each partition reads `motion_prediction_flag`.
    adaptive_motion: bool,
    /// The reference layer's vector is the motion predictor for every partition.
    motion_pred: bool,
    /// Add the reference layer's residual after this slice's prediction.
    /// When `adaptive_residual` is set, each inter macroblock carries its own flag.
    residual_pred: bool,
    /// `tcoeff_level_prediction_flag`. Residual prediction rescales the reference
    /// layer's 4×4 luma levels at this slice's QP.
    tcoeff: bool,
    /// `adaptive_residual_prediction_flag`. The macroblock layer reads `residual_prediction_flag`.
    adaptive_residual: bool,
    /// Crop used to resample this slice. A sequence crop is copied here.
    scale: set::SvcScale,
    /// `dmvp_flag`. A one-macroblock P picture uses the base view's motion.
    dmvp: bool,
    /// `slice_vsp_flag`. An interview partition copies that picture at the disparity.
    vsp: bool,
    /// `DisparityScale` for this slice. A depth parameter set replaces the sequence pair.
    disparity_scale: Vec<i32>,
    /// `DisparityOffset`, same layout as `disparity_scale`.
    disparity_offset: Vec<i32>,
    /// `NdrInverse`. Identity unless that depth parameter set carries a model.
    ndr: [u8; 256],
    /// Upsampled reference-layer residual. Empty unless the layers differ in size.
    residual_y: Vec<i32>,
    residual_u: Vec<i32>,
    residual_v: Vec<i32>,
    /// A reference picture, which a later picture's direct prediction may
    /// take as co-located: each macroblock's [`Colocated`] `zero` is worked
    /// out. With or without 8×8 inference here, as that later picture's
    /// own set says whether it reads them.
    corner_zero: bool,
}

impl Slice<'_> {
    /// The same slice holding its own parameter sets, so it can leave the
    /// thread that read it.
    fn into_owned(self) -> Slice<'static> {
        Slice {
            sps: std::borrow::Cow::Owned(self.sps.into_owned()),
            pps: std::borrow::Cow::Owned(self.pps.into_owned()),
            kind: self.kind,
            poc: self.poc,
            corner_zero: self.corner_zero,
            qp: self.qp,
            cabac: self.cabac,
            deblock: self.deblock,
            off_a: self.off_a,
            off_b: self.off_b,
            ref0: self.ref0,
            ref1: self.ref1,
            poc0: self.poc0,
            poc1: self.poc1,
            long0: self.long0,
            long1: self.long1,
            implicit: self.implicit,
            bound: self.bound,
            weighted: self.weighted,
            unweighted: self.unweighted,
            luma_denom: self.luma_denom,
            chroma_denom: self.chroma_denom,
            yw: self.yw,
            yo: self.yo,
            cw: self.cw,
            co: self.co,
            num_ref_l0: self.num_ref_l0,
            num_ref_l1: self.num_ref_l1,
            spatial_direct: self.spatial_direct,
            origin: self.origin,
            group_next: self.group_next,
            sp_switch: self.sp_switch,
            qs: self.qs,
            base_mode: self.base_mode,
            adaptive_base: self.adaptive_base,
            adaptive_motion: self.adaptive_motion,
            motion_pred: self.motion_pred,
            residual_pred: self.residual_pred,
            tcoeff: self.tcoeff,
            adaptive_residual: self.adaptive_residual,
            scale: self.scale,
            dmvp: self.dmvp,
            vsp: self.vsp,
            disparity_scale: self.disparity_scale,
            disparity_offset: self.disparity_offset,
            ndr: self.ndr,
            residual_y: self.residual_y,
            residual_u: self.residual_u,
            residual_v: self.residual_v,
        }
    }
}

struct SliceCursor<'a> {
    nal: &'a Nal,
    idr: bool,
    slice_id: u16,
    packet: &'a Packet,
    /// Partition B, category 3, when this NAL is partition A.
    intra: Option<&'a [u8]>,
    /// Partition C, category 4.
    inter: Option<&'a [u8]>,
}

struct AuScratch<'a, S: Sample> {
    picture: &'a mut Option<Frame<S>>,
    next_mb: &'a mut usize,
    prior: &'a mut Vec<Frame<S>>,
    planes: &'a mut ColourPlanes,
    held: &'a mut Option<Frame<S>>,
    /// Reference layer for inter-layer intra prediction.
    layer: Option<&'a Frame<S>>,
    /// Where this picture's slices are kept when it will be decoded on
    /// another thread. `None` decodes each slice here as it is read.
    jobs: &'a mut Option<RowPlan>,
    /// Where a plain picture's planes come from and go back to.
    spares: Option<&'a std::sync::Arc<Spares>>,
    /// The unit's slice group tables.
    maps: &'a mut crate::fmo::Maps,
}

fn decode_slice<S: Sample>(
    sets: &mut Sets,
    poc_state: &mut Poc,
    dpb: &mut Vec<Frame<S>>,
    cursor: SliceCursor<'_>,
    scratch: AuScratch<'_, S>,
) -> Result<bool, CodecError> {
    let SliceCursor {
        nal,
        idr,
        slice_id,
        packet,
        intra,
        inter,
    } = cursor;
    let AuScratch {
        picture,
        next_mb,
        prior,
        planes,
        held,
        layer,
        jobs,
        spares,
        maps,
    } = scratch;
    let mut bits = Bits::new(&nal.rbsp);
    let header = read_header(&mut bits, sets, idr, nal.ref_idc != 0, slice_class(nal))?;
    let (part_intra, part_inter) = if nal.kind == 2 {
        read_partitions(&mut bits, sets, &header, (intra, inter))?
    } else {
        (None, None)
    };
    // A redundant picture repeats one that was already decoded. It is not displayed.
    // Partition ids are checked first, so a mismatched partition is still an error.
    if header.redundant > 0 {
        return Ok(false);
    }
    if picture.is_none() {
        let depth = matches!(slice_class(nal), SliceClass::ThreeD(three) if three.depth);
        remember(sets, &header, depth);
    }
    let Some(sps) = sets.sequence(header.sps_id, header.subset).cloned() else {
        return Err(bits.malformed("missing sps"));
    };
    if sps.bit_depth != S::BITS as u8 {
        return Err(CodecError::Unsupported { what: "bit depth" });
    }
    if jobs.is_some() {
        // Rows are handed over as they finish only for a plain 4:2:0
        // frame decoded in raster order. Anything else is decoded here,
        // with every picture it may read brought here whole first.
        let pps = sets
            .pps
            .get(usize::from(header.pps_id))
            .and_then(|pps| pps.as_ref());
        let rows = !header.field
            && sps.frame_mbs_only
            && sps.chroma == 1
            && !sps.separate
            && pps.is_some_and(|pps| pps.groups.minus1 == 0)
            && sets.subset.iter().all(|subset| subset.is_none())
            && layer.is_none();
        if !rows {
            if picture.is_some() {
                return Err(bits.malformed("picture structure"));
            }
            *jobs = None;
            settle(dpb)?;
        }
    }
    if header.field
        && let Some(existing) = picture.as_ref()
    {
        let pair = existing.field
            && existing.bottom != header.bottom
            && existing.frame_num == header.frame_num;
        if pair {
            let total = existing.mb_w.saturating_mul(existing.h / 16);
            if header.first_mb != 0 || *next_mb != total || held.is_some() {
                return Err(bits.malformed("field pair"));
            }
            let mut done = picture.take().ok_or_else(|| bits.malformed("field pair"))?;
            mb::deblock(&mut done);
            *held = Some(done);
        }
    }
    // Clause 7.4.1: the slices of a picture are all of a reference picture
    // or all of one that is not, which decides what their records keep.
    if picture
        .as_ref()
        .is_some_and(|pic| pic.referenced != header.nal_ref)
    {
        return Err(bits.malformed("nal_ref_idc"));
    }
    // Clauses 7.4.1.2.1 and 7.4.3: the slices of a picture share one
    // sequence parameter set and its frame or field. A set replaced between
    // them may lay the picture out otherwise.
    if picture
        .as_ref()
        .is_some_and(|pic| !same_layout(&sps, &header, pic))
    {
        return Err(bits.malformed("picture layout"));
    }
    if picture.is_none() {
        let (w, h) = if header.depth && sps.reduced_depth {
            let (w, h, ..) = picture_size(&sps, &header);
            (w, h)
        } else {
            (sps.width as usize, sps.height as usize)
        };
        let layered = sets.subset.iter().any(|subset| subset.is_some());
        drop_other_sizes(dpb, (w, h), layered);
    }
    if picture.is_none() && !idr {
        fill_frame_num_gap(&sps, poc_state, dpb, header.frame_num)?;
    }
    let (poc, frame_num_offset) = picture_order(&header, &sps, poc_state, idr)?;
    let field_poc = field_orders(&sps, &header, poc);
    // Clause 8.2.1: a frame's order count is the smaller of its fields'.
    let poc = if header.field {
        poc
    } else {
        field_poc[0].min(field_poc[1])
    };
    let _ = frame_num_offset;
    let fresh = picture.is_none();
    if fresh {
        // An IDR marks every earlier picture unused for reference. The flag
        // drops pictures that were still waiting; otherwise they are returned
        // before this picture. The flag does not hide the IDR itself.
        if idr {
            poc_state.max_long = if header.long_term_ref { Some(0) } else { None };
            for frame in dpb.iter_mut() {
                frame.referenced = false;
                if header.no_output_prior {
                    frame.output = false;
                }
            }
            prior.extend(take_output(dpb, 0));
        }
        let keep_levels = sets.subset.iter().flatten().any(|sps| sps.seq_tcoeff);
        let here = jobs.is_none();
        let mut frame = new_frame(
            &sps,
            &header,
            (poc, idr),
            packet,
            (here, keep_levels),
            spares,
        )?;
        frame.field_poc = field_poc;
        // Decoded here, a large plain 4:2:0 frame is deblocked a row at a
        // time, each once the row below it is decoded, while their samples
        // are still in the cache; not all at once at its end. Its slices
        // follow one another, which is checked below. A smaller one stays
        // in the cache to its end and does better in one pass: 720×1280
        // decoded 1.2% slower a row at a time, 1920×1080 0.7% faster.
        const LARGE: usize = 1_500_000;
        let pps = sets
            .pps
            .get(usize::from(header.pps_id))
            .and_then(|pps| pps.as_ref());
        if here
            && frame.w.saturating_mul(frame.h) >= LARGE
            && !header.field
            && sps.frame_mbs_only
            && sps.chroma == 1
            && !sps.separate
            && pps.is_some_and(|pps| pps.groups.minus1 == 0)
            && sets.subset.iter().all(|subset| subset.is_none())
            && layer.is_none()
        {
            frame.writer = Some(Writer {
                lag: true,
                ..Writer::default()
            });
        } else {
            // Its records are unset here, all at once: see `new_frame`.
            unset_records(&mut frame.mb);
        }
        *picture = Some(frame);
        *next_mb = 0;
        if header.nal_ref {
            poc_state.prev_frame_num = header.frame_num;
            poc_state.prev_frame_num_offset = frame_num_offset;
            poc_state.have_ref = true;
        }
    }
    {
        let Some(pic) = picture.as_mut() else {
            return Err(bits.malformed("picture"));
        };
        begin_plane(&sps, &header, pic, dpb, next_mb, &mut planes.active, fresh)?;
    }
    if sps.separate {
        let bit = 1u8 << header.colour_plane;
        if fresh {
            planes.seen = bit;
        } else {
            planes.seen |= bit;
        }
    }
    let mut slice = make_slice(sets, dpb, &header, poc, maps)?;
    let Some(pic) = picture.as_mut() else {
        return Err(bits.malformed("picture"));
    };
    let total = pic.mb_w.saturating_mul(pic.h / 16);
    if let Some(plan) = jobs.as_mut() {
        // Kept for the thread that will decode the picture. It checks
        // there that the slices follow one another and cover the picture.
        let cabac_init = slice.cabac.then(|| cabac_init(&header));
        plan.slices.push(SliceJob {
            rbsp: nal.rbsp.clone(),
            start_bit: bits.pos(),
            slice: slice.into_owned(),
            slice_id,
            cabac_init,
        });
        *next_mb = total;
        return Ok(true);
    }
    let wrong_start = if slice.group_next.is_empty() {
        slice.origin != *next_mb
    } else {
        slice.origin >= total
    };
    if wrong_start {
        return Err(bits.malformed("first macroblock"));
    }
    let spatial = matches!(sps.svc_spatial, 1 | 2);
    let upsampled = if spatial {
        match layer {
            Some(base) if !base.mb.is_empty() && base.mb.iter().all(|mb| mb.intra) => {
                Some(mb::resample_intra(base, &sps, &slice.scale)?)
            }
            _ => None,
        }
    } else {
        None
    };
    let layer = upsampled.as_ref().or(layer);
    if spatial
        && (slice.residual_pred || slice.adaptive_residual)
        && layer.is_some_and(|base| base.w != pic.w || base.h != pic.h)
    {
        let Some(base) = layer else {
            return Err(bits.malformed("inter-layer prediction"));
        };
        let planes = mb::resample_residual(base, dpb, &slice)?;
        slice.residual_y = planes.y;
        slice.residual_u = planes.u;
        slice.residual_v = planes.v;
    }
    if slice.cabac {
        let _ = (part_intra, part_inter);
        let mut cab = Cabac::start(&mut bits, slice.qp, cabac_init(&header))?;
        mb::decode_mbs(
            pic,
            dpb,
            &slice,
            slice_id,
            next_mb,
            Entropy::Cabac(&mut cab),
            layer,
        )?;
    } else {
        let cavlc = if nal.kind == 2 {
            Cavlc::parts(bits, part_intra, part_inter)
        } else {
            Cavlc::plain(bits)
        };
        mb::decode_mbs(
            pic,
            dpb,
            &slice,
            slice_id,
            next_mb,
            Entropy::Cavlc(cavlc),
            layer,
        )?;
    }
    Ok(true)
}

pub(crate) enum Entropy<'a, 'b> {
    Cavlc(Cavlc<'b>),
    Cabac(&'a mut Cabac<'b>),
}

/// CAVLC slice bits. A data partition keeps category 2 on `header` and the
/// residual on partition B or C.
pub(crate) struct Cavlc<'a> {
    header: Bits<'a>,
    intra: Option<Bits<'a>>,
    inter: Option<Bits<'a>>,
    partitioned: bool,
    used_intra: bool,
    used_inter: bool,
}

impl<'a> Cavlc<'a> {
    fn plain(header: Bits<'a>) -> Self {
        Self {
            header,
            intra: None,
            inter: None,
            partitioned: false,
            used_intra: false,
            used_inter: false,
        }
    }

    fn parts(header: Bits<'a>, intra: Option<Bits<'a>>, inter: Option<Bits<'a>>) -> Self {
        Self {
            header,
            intra,
            inter,
            partitioned: true,
            used_intra: false,
            used_inter: false,
        }
    }

    /// Category 3 when `intra`, otherwise category 4. One partition reads `header`.
    pub(crate) fn residual(&mut self, intra: bool) -> Result<&mut Bits<'a>, CodecError> {
        if !self.partitioned {
            return Ok(&mut self.header);
        }
        let missing = CodecError::Malformed {
            at_bit: 0,
            what: "partition",
        };
        if intra {
            let Some(bits) = self.intra.as_mut() else {
                return Err(missing);
            };
            self.used_intra = true;
            Ok(bits)
        } else {
            let Some(bits) = self.inter.as_mut() else {
                return Err(missing);
            };
            self.used_inter = true;
            Ok(bits)
        }
    }

    pub(crate) fn close(&self) -> Result<(), CodecError> {
        let unused = self.partitioned
            && ((self.intra.is_some() && !self.used_intra)
                || (self.inter.is_some() && !self.used_inter));
        if unused {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "partition",
            });
        }
        Ok(())
    }
}

impl<'a> std::ops::Deref for Cavlc<'a> {
    type Target = Bits<'a>;

    fn deref(&self) -> &Bits<'a> {
        &self.header
    }
}

impl<'a> std::ops::DerefMut for Cavlc<'a> {
    fn deref_mut(&mut self) -> &mut Bits<'a> {
        &mut self.header
    }
}

#[derive(Clone, Copy)]
struct Mod {
    idc: u32,
    arg: u32,
}

/// The most marking commands a slice may bring, as FFmpeg allows. Sixteen
/// references leave no use for more, while a command can be four bits long
/// and each is held at twelve bytes and walks the held pictures.
const MARKS: usize = 66;

#[derive(Clone)]
struct Mark {
    op: u8,
    arg: u32,
    arg2: u32,
}

struct Header {
    first_mb: usize,
    pps_id: u8,
    sps_id: u8,
    kind: u8,
    /// `colour_plane_id` when the SPS sets separate colour planes. Otherwise 0.
    colour_plane: u8,
    /// `field_pic_flag`.
    field: bool,
    /// `bottom_field_flag`.
    bottom: bool,
    frame_num: u32,
    poc_lsb: i32,
    delta_poc: [i32; 2],
    qp: i32,
    deblock: u8,
    off_a: i32,
    off_b: i32,
    cabac_init: u8,
    spatial_direct: bool,
    num_ref_l0: usize,
    num_ref_l1: usize,
    nal_ref: bool,
    redundant: u32,
    no_output_prior: bool,
    long_term_ref: bool,
    adaptive: bool,
    mmco: Vec<Mark>,
    ref_mod_l0: Vec<Mod>,
    ref_mod_l1: Vec<Mod>,
    weights: bool,
    luma_denom: i32,
    chroma_denom: i32,
    yw: [[i32; 32]; 2],
    yo: [[i32; 32]; 2],
    cw: [[[i32; 2]; 32]; 2],
    co: [[[i32; 2]; 32]; 2],
    /// `slice_group_change_cycle` for map types 3, 4, and 5. Otherwise 0.
    group_cycle: u32,
    /// `sp_for_switch_flag`.
    sp_switch: bool,
    /// QSY. Zero when the slice is not SP or SI.
    qs: i32,
    /// The slice uses the subset SPS.
    subset: bool,
    /// `output_flag` of a slice extension. An Annex A slice is displayed.
    output: bool,
    /// Intra reference-layer macroblocks are copied. Inter ones inherit list-0 motion.
    /// When `adaptive_base` is set, each macroblock carries its own flag.
    base_mode: bool,
    /// `adaptive_base_mode_flag`. The macroblock layer reads `base_mode_flag`.
    adaptive_base: bool,
    /// `adaptive_motion_prediction_flag`. Each partition reads `motion_prediction_flag`.
    adaptive_motion: bool,
    /// The reference layer's vector is the motion predictor for every partition.
    motion_pred: bool,
    /// The reference layer's residual is added after prediction.
    /// When `adaptive_residual` is set, each inter macroblock carries its own flag.
    residual_pred: bool,
    /// `tcoeff_level_prediction_flag`.
    tcoeff: bool,
    /// `adaptive_residual_prediction_flag`. The macroblock layer reads `residual_prediction_flag`.
    adaptive_residual: bool,
    /// Annex H `view_id`. Zero for an Annex A picture.
    view_id: u16,
    /// This picture may be an interview reference.
    inter_view: bool,
    /// Interview reference views for list 0, already chosen for anchor or not.
    interview_l0: Vec<u16>,
    /// Interview reference views for list 1.
    interview_l1: Vec<u16>,
    /// `depth_weighted_pred_flag`. Luma weights come from the depth ranges.
    depth_weight: bool,
    /// Depth parameter set used by this picture. 0 is the sequence range.
    dps_id: u8,
    /// `dmvp_flag`. A texture P picture uses the base view's motion.
    dmvp: bool,
    /// `slice_vsp_flag`.
    vsp: bool,
    /// This picture is a depth view component.
    depth: bool,
    /// Crop of this slice. Picture-level scalability copies the sequence crop.
    /// Macroblock-level scalability reads it from the slice header.
    scale: set::SvcScale,
}

enum Layer {
    Decode(nal::SvcHeader),
    /// Inter-layer prediction from the picture this access unit already built.
    Inter(nal::SvcHeader),
    /// Annex H non-base view.
    View(nal::MvcHeader),
    Skip,
    Refuse(&'static str),
}

/// A slice extension is the picture when the access unit has no Annex A slice.
/// Inter-layer prediction replaces that picture when the base is already in
/// the access unit. An MVC non-base view is the picture when it is the only
/// slice. A 3D-AVC header is decoded on its own path. Beside an Annex A
/// slice, MVC and 3D are skipped.
fn layer_of(extension: Option<nal::Extension>, picture: bool, extension_pic: bool) -> Layer {
    match extension {
        Some(nal::Extension::Svc(svc)) if svc.use_ref_base_pic && !picture => {
            Layer::Refuse("reference base picture")
        }
        Some(nal::Extension::Svc(svc))
            if svc.no_inter_layer_pred && !svc.use_ref_base_pic && (!picture || extension_pic) =>
        {
            Layer::Decode(svc)
        }
        Some(nal::Extension::Svc(svc))
            if !svc.no_inter_layer_pred && !svc.use_ref_base_pic && picture && !extension_pic =>
        {
            Layer::Inter(svc)
        }
        Some(nal::Extension::Svc(svc)) if !svc.no_inter_layer_pred && !picture => {
            Layer::Refuse("inter-layer prediction")
        }
        Some(nal::Extension::Mvc(mvc)) if !picture && !extension_pic => Layer::View(mvc),
        _ => Layer::Skip,
    }
}

#[derive(Clone, Copy)]
enum SliceClass {
    Avc,
    Svc(nal::SvcHeader),
    Mvc(nal::MvcHeader),
    /// NAL type 21 with `avc_3d_extension_flag` 0. Annex I depth view.
    Depth(nal::MvcHeader),
    /// NAL type 21 with `avc_3d_extension_flag` 1.
    ThreeD(nal::ThreeDHeader),
}

fn slice_class(nal: &Nal) -> SliceClass {
    match nal.extension {
        Some(nal::Extension::Svc(svc)) => SliceClass::Svc(svc),
        Some(nal::Extension::Mvc(mvc)) if nal.kind == 21 => SliceClass::Depth(mvc),
        Some(nal::Extension::Mvc(mvc)) => SliceClass::Mvc(mvc),
        Some(nal::Extension::ThreeD(three)) => SliceClass::ThreeD(three),
        _ => SliceClass::Avc,
    }
}

fn slice_idr(class: SliceClass) -> bool {
    match class {
        SliceClass::Svc(svc) => svc.idr,
        SliceClass::Mvc(mvc) | SliceClass::Depth(mvc) => mvc.idr,
        SliceClass::ThreeD(three) => three.idr,
        SliceClass::Avc => false,
    }
}

fn read_header(
    bits: &mut Bits<'_>,
    sets: &mut Sets,
    idr: bool,
    nal_ref: bool,
    class: SliceClass,
) -> Result<Header, CodecError> {
    let svc = match class {
        SliceClass::Svc(svc) => Some(svc),
        _ => None,
    };
    let mvc = match class {
        SliceClass::Mvc(mvc) | SliceClass::Depth(mvc) => Some(mvc),
        _ => None,
    };
    let depth = matches!(class, SliceClass::Depth(_));
    let three = match class {
        SliceClass::ThreeD(three) => Some(three),
        _ => None,
    };
    let first_mb = bits.ue()? as usize;
    let slice_type = bits.ue()?;
    let kind = match slice_type % 5 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        _ => 4,
    };
    let pps_id = bits.ue()?;
    if pps_id >= set::MAX_PPS as u32 {
        return Err(bits.malformed("pps id"));
    }
    let Some(pps) = sets.pps[pps_id as usize].clone() else {
        return Err(bits.malformed("missing pps"));
    };
    let Some(sps) = sets.sequence(
        pps.sps_id,
        svc.is_some() || mvc.is_some() || three.is_some(),
    ) else {
        return Err(bits.malformed("missing sps"));
    };
    if let Some(three) = three
        && sps.header_prediction
    {
        return predicted_header(
            bits,
            sets,
            sps,
            &pps,
            three,
            PredictedIds {
                first_mb,
                kind,
                pps_id,
                idr,
                nal_ref,
            },
        );
    }
    let restriction = sps.slice_header_restriction;
    let base_quality = svc.is_none_or(|svc| svc.quality_id == 0);
    let mut colour_plane = 0u8;
    if sps.separate {
        let id = bits.u(2)?;
        if id > 2 {
            return Err(bits.malformed("colour plane"));
        }
        colour_plane = id as u8;
    }
    let frame_num = bits.u(u32::from(sps.log2_max_frame_num))?;
    let mut field = false;
    let mut bottom = false;
    if !sps.frame_mbs_only {
        field = bits.bit()?;
        if field {
            bottom = bits.bit()?;
        }
    }
    if idr {
        let _ = bits.ue()?;
    }
    let mut poc_lsb = 0i32;
    // For order count type 0 the second entry is delta_pic_order_cnt_bottom.
    let mut delta_poc = [0i32; 2];
    if sps.poc_type == 0 {
        poc_lsb = bits.u(u32::from(sps.log2_max_poc_lsb))? as i32;
        if pps.bottom_field_pic_order && !field {
            delta_poc[1] = bits.se()?;
        }
    } else if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
        delta_poc[0] = bits.se()?;
        if pps.bottom_field_pic_order && !field {
            delta_poc[1] = bits.se()?;
        }
    }
    let mut redundant = 0u32;
    if pps.redundant_pic_cnt_present {
        redundant = bits.ue()?;
        if redundant > 127 {
            return Err(bits.malformed("redundant_pic_cnt"));
        }
    }
    let mut spatial_direct = true;
    if kind == 1 {
        spatial_direct = bits.bit()?;
    }
    let mut num_ref_l0 = usize::from(pps.num_ref_idx_l0);
    let mut num_ref_l1 = usize::from(pps.num_ref_idx_l1);
    if !intra_slice(kind) && base_quality {
        if bits.bit()? {
            num_ref_l0 = bits.ue()? as usize + 1;
            if kind == 1 {
                num_ref_l1 = bits.ue()? as usize + 1;
            }
        }
        if num_ref_l0 > 16 || num_ref_l1 > 16 {
            return Err(CodecError::Limit {
                what: "reference index",
            });
        }
    } else if intra_slice(kind) {
        num_ref_l0 = 0;
        num_ref_l1 = 0;
    }
    let (ref_mod_l0, ref_mod_l1) = if !intra_slice(kind) && base_quality {
        (
            read_list_mod(bits)?,
            if kind == 1 {
                read_list_mod(bits)?
            } else {
                Vec::new()
            },
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut weights = false;
    let mut luma_denom = 0;
    let mut chroma_denom = 0;
    let mut yw = [[0i32; 32]; 2];
    let mut yo = [[0i32; 32]; 2];
    let mut cw = [[[0i32; 2]; 32]; 2];
    let mut co = [[[0i32; 2]; 32]; 2];
    if base_quality
        && ((pps.weighted_pred && syntax_kind(kind) == 0)
            || (pps.weighted_bipred == 1 && kind == 1))
    {
        weights = true;
        let luma = bits.ue()?;
        let chroma = bits.ue()?;
        if luma > 7 || chroma > 7 {
            return Err(bits.malformed("weight denom"));
        }
        (luma_denom, chroma_denom) = (luma as i32, chroma as i32);
        let sample_shift = i32::from(sps.bit_depth) - 8;
        read_weights(
            bits,
            0,
            num_ref_l0,
            (luma_denom, chroma_denom),
            sample_shift,
            WeightTables {
                yw: &mut yw,
                yo: &mut yo,
                cw: &mut cw,
                co: &mut co,
            },
        )?;
        if kind == 1 {
            read_weights(
                bits,
                1,
                num_ref_l1,
                (luma_denom, chroma_denom),
                sample_shift,
                WeightTables {
                    yw: &mut yw,
                    yo: &mut yo,
                    cw: &mut cw,
                    co: &mut co,
                },
            )?;
        }
        // Every weight the default one, 2^denom with no offset, weights
        // nothing: one prediction comes out as it is and two as their
        // rounded average, as FFmpeg's `use_weight` left clear has them
        // predicted. Adaptive luma compensation reads the flag apart.
        let plain = |list: usize, count: usize| {
            (0..count.min(32)).all(|i| {
                yw[list][i] == 1 << luma_denom
                    && yo[list][i] == 0
                    && cw[list][i] == [1 << chroma_denom; 2]
                    && co[list][i] == [0; 2]
            })
        };
        if !sps.alc && plain(0, num_ref_l0) && (kind != 1 || plain(1, num_ref_l1)) {
            weights = false;
        }
    }
    let mut no_output_prior = false;
    let mut long_term_ref = false;
    let mut adaptive = false;
    let mut mmco = Vec::new();
    if nal_ref && base_quality {
        if idr {
            no_output_prior = bits.bit()?;
            long_term_ref = bits.bit()?;
        } else if bits.bit()? {
            adaptive = true;
            loop {
                let op = bits.ue()?;
                if op == 0 {
                    break;
                }
                if op > 6 {
                    return Err(bits.malformed("mmco"));
                }
                let mut arg = 0u32;
                let mut arg2 = 0u32;
                if matches!(op, 1..=4) {
                    arg = bits.ue()?;
                }
                if matches!(op, 3 | 6) {
                    arg2 = bits.ue()?;
                }
                if op == 6 {
                    arg = arg2;
                    arg2 = 0;
                }
                if mmco.len() == MARKS {
                    return Err(CodecError::Limit { what: "mmco" });
                }
                mmco.push(Mark {
                    op: u8::try_from(op).unwrap_or(0),
                    arg,
                    arg2,
                });
            }
        }
        if svc.is_some() && !restriction && bits.bit()? {
            return Err(CodecError::Unsupported {
                what: "reference base picture",
            });
        }
    }
    let mut cabac_init = 0u8;
    if pps.cabac && !intra_slice(kind) {
        cabac_init = bits.ue()? as u8;
        if cabac_init > 2 {
            return Err(bits.malformed("cabac_init_idc"));
        }
    }
    let qp = pps.init_qp.saturating_add(bits.se()?);
    let qp_bd = 6 * i32::from(sps.bit_depth.saturating_sub(8));
    if !(-qp_bd..=51).contains(&qp) {
        return Err(bits.malformed("slice qp"));
    }
    let mut sp_switch = false;
    let mut qs = 0i32;
    if matches!(kind, 3 | 4) {
        if kind == 3 {
            sp_switch = bits.bit()?;
        }
        qs = pps.init_qs.saturating_add(bits.se()?);
        if !(0..=51).contains(&qs) {
            return Err(bits.malformed("slice qs"));
        }
    }
    let mut deblock = 0u8;
    let mut off_a = 0i32;
    let mut off_b = 0i32;
    if pps.deblocking_control {
        deblock = bits.ue()? as u8;
        if deblock > 2 {
            return Err(bits.malformed("deblock idc"));
        }
        if deblock != 1 {
            off_a = bits.se()?.saturating_mul(2);
            off_b = bits.se()?.saturating_mul(2);
            if !(-12..=12).contains(&off_a) || !(-12..=12).contains(&off_b) {
                return Err(bits.malformed("deblock offset"));
            }
        }
    }
    let mut group_cycle = 0u32;
    if base_quality && pps.groups.minus1 > 0 && (3..=5).contains(&pps.groups.map_type) {
        let units = crate::fmo::map_units(sps.mb_width, sps.mb_height, sps.frame_mbs_only);
        let width = crate::fmo::cycle_bits(units, pps.groups.rate)?;
        group_cycle = bits.u(width)?;
    }
    let mut view_id = 0u16;
    let mut inter_view = matches!(class, SliceClass::Avc);
    let mut interview_l0 = Vec::new();
    let mut interview_l1 = Vec::new();
    if let Some(mvc) = mvc {
        if depth && !intra_slice(kind) {
            return Err(CodecError::Unsupported { what: "3d" });
        }
        let Some(index) = sps.views.iter().position(|view| *view == mvc.view_id) else {
            return Err(bits.malformed("view id"));
        };
        let depth_view = sps.depth_views.get(index).copied().unwrap_or(false);
        if depth {
            if !depth_view {
                return Err(bits.malformed("view id"));
            }
        } else if index == 0 {
            return Err(bits.malformed("view id"));
        }
        view_id = mvc.view_id;
        inter_view = mvc.inter_view;
        if !depth && let Some(refs) = sps.interview.get(index) {
            interview_l0 = if mvc.anchor {
                refs.anchor_l0.clone()
            } else {
                refs.non_anchor_l0.clone()
            };
            interview_l1 = if mvc.anchor {
                refs.anchor_l1.clone()
            } else {
                refs.non_anchor_l1.clone()
            };
        }
    }
    if let Some(three) = three {
        // A texture slice that is not intra carries DMVP. A depth slice that
        // is not intra carries `depth_weighted_pred_flag` after this header.
        if !sps.avc_3d || (!three.depth && !intra_slice(kind) && kind > 1) {
            return Err(CodecError::Unsupported { what: "3d" });
        }
        let index = usize::from(three.view_idx);
        let Some(id) = sps.views.get(index).copied() else {
            return Err(bits.malformed("view id"));
        };
        let depth_view = sps.depth_views.get(index).copied().unwrap_or(false);
        let texture_view = sps.texture_views.get(index).copied().unwrap_or(false);
        if three.depth {
            if !depth_view {
                return Err(bits.malformed("view id"));
            }
        } else if !texture_view {
            return Err(bits.malformed("view id"));
        }
        view_id = id;
        inter_view = three.inter_view;
        let anchor = three.anchor;
        if let Some(refs) = sps.interview.get(index) {
            let (list0, list1) = if anchor {
                (&refs.anchor_l0, &refs.anchor_l1)
            } else {
                (&refs.non_anchor_l0, &refs.non_anchor_l1)
            };
            interview_l0 = list0.clone();
            interview_l1 = list1.clone();
        }
    }
    let layer = match svc {
        Some(svc) if !svc.no_inter_layer_pred => read_inter_layer(bits, sps, svc)?,
        _ => InterLayer {
            adaptive_base: false,
            base_mode: false,
            adaptive_motion: false,
            motion_pred: false,
            adaptive_residual: false,
            residual_pred: false,
            tcoeff: false,
            scale: sps.svc_scale.clone(),
        },
    };
    if svc.is_some() && !restriction {
        let start = bits.u(4)?;
        let end = bits.u(4)?;
        if start != 0 || end != 15 {
            return Err(CodecError::Unsupported { what: "scan idx" });
        }
    }
    // `depth_weighted_pred_flag` follows the ordinary header on a predicted
    // depth slice. The ranges scale list-0 luma. A texture P or B slice reads
    // `dmvp_flag`, then `slice_vsp_flag` when view synthesis is enabled.
    // Both flags clear stays refused unless adaptive luminance compensation is
    // on, or this is a B slice with run-length skip.
    let mut depth_weight = false;
    let mut dps_id = 0u8;
    let mut dmvp = false;
    let mut vsp = false;
    if three.is_some_and(|header| header.depth) && !intra_slice(kind) {
        depth_weight = bits.bit()?;
        if depth_weight {
            if sps.depth_near.is_empty() {
                return Err(CodecError::Unsupported { what: "3d" });
            }
            if sps.acquisition != 1 {
                let id = bits.ue()?;
                if id > 63 {
                    return Err(bits.malformed("3d"));
                }
                dps_id = id as u8;
            }
            if !matches!(kind, 0 | 3) {
                return Err(CodecError::Unsupported { what: "3d" });
            }
        }
    }
    if three.is_some_and(|header| !header.depth) && kind <= 1 {
        dmvp = bits.bit()?;
        if sps.view_synthesis {
            vsp = bits.bit()?;
        }
        if !dmvp && !vsp && !sps.alc && !(sps.rle && kind == 1) {
            return Err(CodecError::Unsupported { what: "3d" });
        }
        if dmvp && sps.acquisition != 1 {
            let id = bits.ue()?;
            if id > 63 {
                return Err(bits.malformed("3d"));
            }
            dps_id = id as u8;
        }
    }
    let header = Header {
        first_mb,
        pps_id: pps_id as u8,
        sps_id: pps.sps_id,
        kind,
        colour_plane,
        field,
        bottom,
        frame_num,
        poc_lsb,
        delta_poc,
        qp,
        deblock,
        off_a,
        off_b,
        cabac_init,
        spatial_direct,
        num_ref_l0,
        num_ref_l1,
        nal_ref,
        redundant,
        no_output_prior,
        long_term_ref,
        adaptive,
        mmco,
        ref_mod_l0,
        ref_mod_l1,
        weights,
        luma_denom,
        chroma_denom,
        yw,
        yo,
        cw,
        co,
        group_cycle,
        sp_switch,
        qs,
        subset: svc.is_some() || mvc.is_some() || three.is_some(),
        output: svc.is_none_or(|svc| svc.output),
        base_mode: layer.base_mode,
        adaptive_base: layer.adaptive_base,
        adaptive_motion: layer.adaptive_motion,
        motion_pred: layer.motion_pred,
        residual_pred: layer.residual_pred,
        tcoeff: layer.tcoeff,
        adaptive_residual: layer.adaptive_residual,
        view_id,
        inter_view,
        interview_l0,
        interview_l1,
        depth_weight,
        dps_id,
        dmvp,
        vsp,
        depth: three.is_some_and(|header| header.depth),
        scale: layer.scale,
    };
    Ok(header)
}

struct PredictedIds {
    first_mb: usize,
    kind: u8,
    pps_id: u32,
    idr: bool,
    nal_ref: bool,
}

/// Slice-header fields `pre_slice_header_src` copies. `remember` runs for the
/// first slice of a picture, so that slice is the source.
#[derive(Clone)]
struct HeaderCopy {
    view_id: u16,
    depth: bool,
    colour_plane: u8,
    frame_num: u32,
    field: bool,
    bottom: bool,
    poc_lsb: i32,
    delta_poc: [i32; 2],
    redundant: u32,
    spatial_direct: bool,
    cabac_init: u8,
    sp_switch: bool,
    qs: i32,
    deblock: u8,
    off_a: i32,
    off_b: i32,
    group_cycle: u32,
    depth_weight: bool,
    dps_id: u8,
    no_output_prior: bool,
    long_term_ref: bool,
    adaptive: bool,
    mmco: Vec<Mark>,
    /// The source slice carried reference-list syntax. An intra source did not.
    has_ref_lists: bool,
    num_ref_l0: usize,
    num_ref_l1: usize,
    ref_mod_l0: Vec<Mod>,
    ref_mod_l1: Vec<Mod>,
}

fn remember(sets: &mut Sets, header: &Header, depth: bool) {
    let copy = HeaderCopy {
        view_id: header.view_id,
        depth,
        colour_plane: header.colour_plane,
        frame_num: header.frame_num,
        field: header.field,
        bottom: header.bottom,
        poc_lsb: header.poc_lsb,
        delta_poc: header.delta_poc,
        redundant: header.redundant,
        spatial_direct: header.spatial_direct,
        cabac_init: header.cabac_init,
        sp_switch: header.sp_switch,
        qs: header.qs,
        deblock: header.deblock,
        off_a: header.off_a,
        off_b: header.off_b,
        group_cycle: header.group_cycle,
        depth_weight: header.depth_weight,
        dps_id: header.dps_id,
        no_output_prior: header.no_output_prior,
        long_term_ref: header.long_term_ref,
        adaptive: header.adaptive,
        mmco: header.mmco.clone(),
        has_ref_lists: !intra_slice(header.kind),
        num_ref_l0: header.num_ref_l0,
        num_ref_l1: header.num_ref_l1,
        ref_mod_l0: header.ref_mod_l0.clone(),
        ref_mod_l1: header.ref_mod_l1.clone(),
    };
    if let Some(slot) = sets
        .copies
        .iter_mut()
        .find(|item| item.view_id == copy.view_id && item.depth == copy.depth)
    {
        *slot = copy;
    } else {
        sets.copies.push(copy);
    }
}

/// `slice_header_in_3davc_extension` when `slice_header_prediction_flag` is 1.
/// A depth slice copies the texture slice of the same view. A P or B slice also
/// takes `pre_ref_lists_src` 2: an inter source supplies its lists, and an intra
/// source leaves the picture defaults. Sources 1 and 3, a texture inter slice,
/// and a weighted table stay refused.
fn predicted_header(
    bits: &mut Bits<'_>,
    sets: &Sets,
    sps: &Sps,
    pps: &Pps,
    three: nal::ThreeDHeader,
    ids: PredictedIds,
) -> Result<Header, CodecError> {
    if !three.depth || !(intra_slice(ids.kind) || matches!(ids.kind, 0 | 1)) {
        return Err(CodecError::Unsupported { what: "3d" });
    }
    let src = bits.u(2)?;
    if src == 0 {
        return Err(bits.malformed("3d"));
    }
    if src != 2 {
        return Err(CodecError::Unsupported { what: "3d" });
    }
    let index = usize::from(three.view_idx);
    let Some(view_id) = sps.views.get(index).copied() else {
        return Err(bits.malformed("view id"));
    };
    let depth_view = sps.depth_views.get(index).copied().unwrap_or(false);
    if !depth_view {
        return Err(bits.malformed("view id"));
    }
    if matches!(ids.kind, 0 | 1) {
        let lists = bits.u(2)?;
        if lists != 2 {
            return Err(CodecError::Unsupported { what: "3d" });
        }
        let weighted = (pps.weighted_pred && syntax_kind(ids.kind) == 0)
            || (pps.weighted_bipred == 1 && ids.kind == 1);
        if weighted {
            return Err(CodecError::Unsupported { what: "3d" });
        }
    }
    let mut copied_marking = true;
    let mut no_output = false;
    let mut long_term = false;
    if ids.nal_ref {
        let marking = bits.u(2)?;
        if marking == 0 {
            copied_marking = false;
            if ids.idr {
                no_output = bits.bit()?;
                long_term = bits.bit()?;
            } else if bits.bit()? {
                return Err(CodecError::Unsupported { what: "3d" });
            }
        } else if marking != 2 {
            return Err(CodecError::Unsupported { what: "3d" });
        }
    }
    let qp = pps.init_qp.saturating_add(bits.se()?);
    let qp_bd = 6 * i32::from(sps.bit_depth.saturating_sub(8));
    if !(-qp_bd..=51).contains(&qp) {
        return Err(bits.malformed("slice qp"));
    }
    let Some(source) = sets
        .copies
        .iter()
        .find(|item| item.view_id == view_id && !item.depth)
        .cloned()
    else {
        return Err(bits.malformed("3d"));
    };
    let header = Header {
        first_mb: ids.first_mb,
        pps_id: ids.pps_id as u8,
        sps_id: pps.sps_id,
        kind: ids.kind,
        colour_plane: source.colour_plane,
        field: source.field,
        bottom: source.bottom,
        frame_num: source.frame_num,
        poc_lsb: source.poc_lsb,
        delta_poc: source.delta_poc,
        qp,
        deblock: source.deblock,
        off_a: source.off_a,
        off_b: source.off_b,
        cabac_init: source.cabac_init,
        spatial_direct: source.spatial_direct,
        num_ref_l0: if !matches!(ids.kind, 0 | 1) {
            0
        } else if source.has_ref_lists {
            source.num_ref_l0
        } else {
            usize::from(pps.num_ref_idx_l0)
        },
        num_ref_l1: if ids.kind != 1 {
            0
        } else if source.has_ref_lists {
            source.num_ref_l1
        } else {
            usize::from(pps.num_ref_idx_l1)
        },
        nal_ref: ids.nal_ref,
        redundant: source.redundant,
        no_output_prior: if copied_marking {
            source.no_output_prior
        } else {
            no_output
        },
        long_term_ref: if copied_marking {
            source.long_term_ref
        } else {
            long_term
        },
        adaptive: if copied_marking {
            source.adaptive
        } else {
            false
        },
        mmco: if copied_marking {
            source.mmco
        } else {
            Vec::new()
        },
        ref_mod_l0: if matches!(ids.kind, 0 | 1) && source.has_ref_lists {
            source.ref_mod_l0.clone()
        } else {
            Vec::new()
        },
        ref_mod_l1: if ids.kind == 1 && source.has_ref_lists {
            source.ref_mod_l1.clone()
        } else {
            Vec::new()
        },
        weights: false,
        luma_denom: 0,
        chroma_denom: 0,
        yw: [[0; 32]; 2],
        yo: [[0; 32]; 2],
        cw: [[[0; 2]; 32]; 2],
        co: [[[0; 2]; 32]; 2],
        group_cycle: source.group_cycle,
        sp_switch: source.sp_switch,
        qs: source.qs,
        subset: true,
        output: true,
        base_mode: false,
        adaptive_base: false,
        adaptive_motion: false,
        motion_pred: false,
        residual_pred: false,
        tcoeff: false,
        adaptive_residual: false,
        view_id,
        inter_view: three.inter_view,
        interview_l0: Vec::new(),
        interview_l1: Vec::new(),
        depth_weight: source.depth_weight,
        dps_id: source.dps_id,
        dmvp: false,
        vsp: false,
        depth: true,
        scale: sps.svc_scale.clone(),
    };
    Ok(header)
}

struct InterLayer {
    adaptive_base: bool,
    base_mode: bool,
    adaptive_motion: bool,
    motion_pred: bool,
    adaptive_residual: bool,
    residual_pred: bool,
    tcoeff: bool,
    scale: set::SvcScale,
}

/// Slice-header fields that follow the Annex A tail when inter-layer prediction
/// is used. Same-size intra base mode, list-0 motion, and that layer's list-0
/// residual are reconstructed, including both tools on one macroblock and a
/// list-0 index other than 0. A reference macroblock can use list 1, and both
/// lists are averaged. `adaptive_base_mode_flag` selects base mode per
/// macroblock. `adaptive_motion_prediction_flag` selects the reference layer's
/// vector as the motion predictor. `adaptive_residual_prediction_flag` selects
/// residual prediction per macroblock.
/// Picture-level intra resampling is reconstructed. A zero-offset inter base
/// layer scales its motion onto the enhancement, and its residual is resampled
/// with the transform-block residual filter. A non-negative crop insets that
/// window, and motion inside it uses the window size. Residual resampling uses
/// that window. A negative offset shifts it. A crop that differs on the reference
/// picture adds that difference to the scaled vector. Macroblock-level spatial
/// scalability reads the crop from the slice. A sequence coefficient flag
/// rescales a reference-layer 4×4 or 8×8 luma level and a 4:2:0 chroma level.
/// An uncoded enhancement keeps the reference QP. An adaptive flag that is set
/// stays refused. Intra_16×16 levels stay on the sample residual.
fn read_inter_layer(
    bits: &mut Bits<'_>,
    sps: &Sps,
    svc: nal::SvcHeader,
) -> Result<InterLayer, CodecError> {
    if svc.quality_id != 0 || !sps.inter_layer_deblock {
        return Err(CodecError::Unsupported {
            what: "inter-layer prediction",
        });
    }
    let dqid = (u32::from(svc.dependency_id) << 4) + u32::from(svc.quality_id);
    let reference = bits.ue()?;
    if reference >= dqid {
        return Err(bits.malformed("ref_layer_dq_id"));
    }
    if reference != 0 {
        return Err(CodecError::Unsupported {
            what: "inter-layer prediction",
        });
    }
    let idc = bits.ue()?;
    if idc > 6 {
        return Err(bits.malformed("inter-layer deblock"));
    }
    if idc != 1 {
        return Err(CodecError::Unsupported {
            what: "inter-layer prediction",
        });
    }
    // `constrained_intra_resampling_flag`. The slice crop follows it when
    // spatial scalability is signalled per slice, then `slice_skip_flag`.
    if bits.bit()? {
        return Err(CodecError::Unsupported {
            what: "inter-layer prediction",
        });
    }
    let scale = slice_scale(bits, sps)?;
    if bits.bit()? {
        return Err(CodecError::Unsupported {
            what: "inter-layer prediction",
        });
    }
    let adaptive_base = bits.bit()?;
    let default_base = if adaptive_base { false } else { bits.bit()? };
    let (adaptive_motion, default_motion) = if default_base {
        (false, false)
    } else {
        let adaptive_motion = bits.bit()?;
        let default_motion = if adaptive_motion { false } else { bits.bit()? };
        (adaptive_motion, default_motion)
    };
    let adaptive_residual = bits.bit()?;
    let default_residual = if adaptive_residual {
        false
    } else {
        bits.bit()?
    };
    // A slice with neither tool is not inter-layer prediction.
    if !adaptive_base
        && !default_base
        && !adaptive_motion
        && !default_motion
        && !adaptive_residual
        && !default_residual
    {
        return Err(CodecError::Unsupported {
            what: "inter-layer prediction",
        });
    }
    let tcoeff = if sps.adaptive_tcoeff {
        if bits.bit()? {
            return Err(CodecError::Unsupported {
                what: "inter-layer prediction",
            });
        }
        false
    } else {
        sps.seq_tcoeff
    };
    Ok(InterLayer {
        adaptive_base,
        base_mode: default_base,
        adaptive_motion,
        motion_pred: default_motion,
        adaptive_residual,
        residual_pred: default_residual,
        tcoeff,
        scale,
    })
}

/// `scaled_ref_layer_*_offset` when `extended_spatial_scalability_idc` is 2.
/// Otherwise the sequence crop.
fn slice_scale(bits: &mut Bits<'_>, sps: &Sps) -> Result<set::SvcScale, CodecError> {
    if sps.svc_spatial != 2 {
        return Ok(sps.svc_scale.clone());
    }
    let mut scale = sps.svc_scale.clone();
    if sps.chroma > 0 {
        scale.ref_chroma_x = if bits.bit()? { 0 } else { -1 };
        let plus1 = bits.u(2)?;
        if plus1 > 2 {
            return Err(bits.malformed("chroma phase"));
        }
        scale.ref_chroma_y = plus1 as i8 - 1;
    }
    set::read_window(bits, &mut scale)?;
    Ok(scale)
}

fn read_list_mod(bits: &mut Bits<'_>) -> Result<Vec<Mod>, CodecError> {
    let mut mods = Vec::new();
    if !bits.bit()? {
        return Ok(mods);
    }
    loop {
        let idc = bits.ue()?;
        if idc == 3 {
            break;
        }
        if idc > 3 {
            return Err(bits.malformed("ref list modification"));
        }
        let arg = bits.ue()?;
        mods.push(Mod { idc, arg });
        if mods.len() > 32 {
            return Err(CodecError::Limit {
                what: "ref list modification",
            });
        }
    }
    Ok(mods)
}

struct WeightTables<'a> {
    yw: &'a mut [[i32; 32]; 2],
    yo: &'a mut [[i32; 32]; 2],
    cw: &'a mut [[[i32; 2]; 32]; 2],
    co: &'a mut [[[i32; 2]; 32]; 2],
}

fn read_weights(
    bits: &mut Bits<'_>,
    list: usize,
    n: usize,
    denom: (i32, i32),
    sample_shift: i32,
    tables: WeightTables<'_>,
) -> Result<(), CodecError> {
    let (luma_denom, chroma_denom) = denom;
    let WeightTables { yw, yo, cw, co } = tables;
    for i in 0..n {
        yw[list][i] = 1 << luma_denom;
        yo[list][i] = 0;
        cw[list][i] = [1 << chroma_denom, 1 << chroma_denom];
        co[list][i] = [0, 0];
        if bits.bit()? {
            yw[list][i] = weight(bits)?;
            yo[list][i] = weight(bits)? << sample_shift;
        }
        if bits.bit()? {
            for c in 0..2 {
                cw[list][i][c] = weight(bits)?;
                co[list][i][c] = weight(bits)? << sample_shift;
            }
        }
    }
    Ok(())
}

/// A weight or offset of clause 7.4.3.2, which lies in −128..=127.
fn weight(bits: &mut Bits<'_>) -> Result<i32, CodecError> {
    let value = bits.se()?;
    if !(-128..=127).contains(&value) {
        return Err(bits.malformed("weight"));
    }
    Ok(value)
}

fn picture_order(
    header: &Header,
    sps: &Sps,
    state: &mut Poc,
    idr: bool,
) -> Result<(i32, u32), CodecError> {
    let max_fn = 1u32 << sps.log2_max_frame_num;
    let offset = if idr || !state.have_ref {
        0
    } else if header.frame_num < state.prev_frame_num {
        state.prev_frame_num_offset.wrapping_add(max_fn)
    } else {
        state.prev_frame_num_offset
    };
    if idr && header.nal_ref {
        state.prev_poc_msb = 0;
        state.prev_poc_lsb = if sps.poc_type == 0 { header.poc_lsb } else { 0 };
    }
    let poc = if sps.poc_type == 1 {
        poc_type1(
            sps,
            offset,
            header.frame_num,
            header.nal_ref,
            header.delta_poc,
        )?
    } else if sps.poc_type == 2 {
        poc_type2(offset, header.frame_num, header.nal_ref)?
    } else if idr {
        header.poc_lsb
    } else {
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let prev_msb = if state.have_ref {
            state.prev_poc_msb
        } else {
            0
        };
        let prev_lsb = if state.have_ref {
            state.prev_poc_lsb
        } else {
            0
        };
        let msb = if header.poc_lsb < prev_lsb && prev_lsb - header.poc_lsb >= max_lsb / 2 {
            prev_msb.checked_add(max_lsb)
        } else if header.poc_lsb > prev_lsb && header.poc_lsb - prev_lsb > max_lsb / 2 {
            prev_msb.checked_sub(max_lsb)
        } else {
            Some(prev_msb)
        };
        let poc = msb.and_then(|msb| msb.checked_add(header.poc_lsb));
        let (Some(msb), Some(poc)) = (msb, poc) else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "picture order count",
            });
        };
        if header.nal_ref {
            state.prev_poc_msb = msb;
            state.prev_poc_lsb = header.poc_lsb;
        }
        poc
    };
    Ok((poc, offset))
}

/// Clause 8.2.1: the order counts of a frame's top and bottom fields, from
/// the count [`picture_order`] gave. Type 0 gives the top field's and sends
/// the bottom one as a difference; type 1 gives the smaller of the two,
/// which lie a known distance apart; type 2 gives both the same. A field
/// picture has the one count.
fn field_orders(sps: &Sps, header: &Header, poc: i32) -> [i32; 2] {
    if header.field {
        return [poc; 2];
    }
    match sps.poc_type {
        0 => [poc, poc.saturating_add(header.delta_poc[1])],
        1 => {
            let apart = sps.offset_top_bottom.saturating_add(header.delta_poc[1]);
            let top = poc.saturating_sub(apart.min(0));
            [top, top.saturating_add(apart)]
        }
        _ => [poc; 2],
    }
}

/// Clause 8.2.1.2. A frame's order count is the smaller of the two fields.
fn poc_type1(
    sps: &Sps,
    frame_num_offset: u32,
    frame_num: u32,
    nal_ref: bool,
    delta: [i32; 2],
) -> Result<i32, CodecError> {
    let mut abs_frame_num = if sps.offset_for_ref.is_empty() {
        0
    } else {
        i64::from(frame_num_offset) + i64::from(frame_num)
    };
    if !nal_ref && abs_frame_num > 0 {
        abs_frame_num -= 1;
    }
    let mut expected = 0i64;
    if abs_frame_num > 0 {
        let cycle = sps.offset_for_ref.len() as i64;
        let per_cycle: i64 = sps
            .offset_for_ref
            .iter()
            .map(|offset| i64::from(*offset))
            .sum();
        let cycle_count = (abs_frame_num - 1) / cycle;
        let in_cycle = usize::try_from((abs_frame_num - 1) % cycle).unwrap_or(0);
        expected = cycle_count * per_cycle;
        for offset in sps.offset_for_ref.iter().take(in_cycle + 1) {
            expected += i64::from(*offset);
        }
    }
    if !nal_ref {
        expected += i64::from(sps.offset_non_ref);
    }
    let top = expected + i64::from(delta[0]);
    let bottom = top + i64::from(sps.offset_top_bottom) + i64::from(delta[1]);
    i32::try_from(top.min(bottom)).map_err(|_| CodecError::Malformed {
        at_bit: 0,
        what: "picture order count",
    })
}

/// Clause 8.2.1.3. The count follows decoding order, and is refused once it
/// no longer fits, as [`poc_type1`]'s is.
fn poc_type2(frame_num_offset: u32, frame_num: u32, nal_ref: bool) -> Result<i32, CodecError> {
    let twice = 2 * (i64::from(frame_num_offset) + i64::from(frame_num));
    i32::try_from(twice - i64::from(!nal_ref)).map_err(|_| CodecError::Malformed {
        at_bit: 0,
        what: "picture order count",
    })
}

fn new_frame<S: Sample>(
    sps: &Sps,
    header: &Header,
    (poc, idr): (i32, bool),
    packet: &Packet,
    // Whether to make the planes now, and whether to keep luma levels.
    // A picture bound for another thread gets its planes there.
    (planes, keep_levels): (bool, bool),
    spares: Option<&std::sync::Arc<Spares>>,
) -> Result<Frame<S>, CodecError> {
    let (mut vis_w, mut vis_h) = sps.visible()?;
    let field_pic = header.field;
    let reduced = header.depth && sps.reduced_depth;
    if reduced && field_pic {
        return Err(CodecError::Unsupported { what: "3d" });
    }
    let (w, h, mb_w, mb_h) = picture_size(sps, header);
    if field_pic {
        vis_h /= 2;
    }
    if reduced {
        vis_w = u32::try_from(w).unwrap_or(u32::MAX);
        vis_h = u32::try_from(h).unwrap_or(u32::MAX);
    }
    let chroma = match sps.chroma {
        3 => w.saturating_mul(h),
        2 => (w / 2).saturating_mul(h),
        _ => (w / 2).saturating_mul(h / 2),
    };
    let (unit_x, unit_y) = sps.crop_unit();
    let reorder = if sps.max_reorder > 0 {
        // Clause E.2.1: no more than the level's picture memory holds.
        (sps.max_reorder as usize).min(sps.dpb_frames())
    } else if sps.max_num_ref_frames > 1 {
        1
    } else {
        0
    };
    let (luma, chroma, blocks) = if planes {
        (w.saturating_mul(h), chroma, mb_w.saturating_mul(mb_h))
    } else {
        (0, 0, 0)
    };
    Ok(Frame {
        y: plane(spares, luma, S::default(), true),
        u: plane(spares, chroma, S::mid(), sps.chroma != 0),
        v: plane(spares, chroma, S::mid(), sps.chroma != 0),
        mb: records(spares, blocks, false),
        w,
        h,
        mb_w,
        poc,
        field_poc: [poc; 2],
        frame_num: header.frame_num,
        referenced: header.nal_ref,
        long_term: header.long_term_ref,
        long_idx: if header.long_term_ref { 0 } else { -1 },
        output: header.output,
        key: idr || intra_slice(header.kind),
        pts: packet.pts,
        duration: packet.duration,
        timescale: packet.timescale,
        crop_x: if reduced {
            0
        } else {
            sps.crop_left.saturating_mul(unit_x)
        },
        crop_y: if reduced {
            0
        } else if field_pic {
            sps.crop_top.saturating_mul(unit_y) / 2
        } else {
            sps.crop_top.saturating_mul(unit_y)
        },
        vis_w,
        vis_h,
        range: sps.range,
        primaries: sps.primaries,
        transfer: sps.transfer,
        matrix: sps.matrix,
        sample_aspect: sps.sample_aspect,
        num_units: sps.num_units,
        time_scale: sps.time_scale,
        fixed_rate: sps.fixed_frame_rate,
        nonexisting: false,
        stamp: next_stamp(),
        separate_plane: sps.separate,
        field: header.field,
        mbaff: sps.mbaff && !header.field,
        bottom: header.bottom,
        max_ref: usize::from(sps.max_num_ref_frames).clamp(1, 16),
        reorder,
        adaptive: header.adaptive,
        mmco: header.mmco.clone(),
        max_fn: 1u32 << sps.log2_max_frame_num,
        view_id: header.view_id,
        inter_view: header.inter_view,
        depth: header.depth,
        dps_id: header.dps_id,
        shown: Shown::from_sps(packet.pts, packet.duration, sps),
        svc_left: mb::sample_offset(header.scale.left)?,
        svc_top: mb::sample_offset(header.scale.top)?,
        svc_right: mb::sample_offset(header.scale.right)?,
        svc_bottom: mb::sample_offset(header.scale.bottom)?,
        levels: if keep_levels {
            let stride = if sps.chroma == 1 { 384 } else { 256 };
            vec![0; mb_w.saturating_mul(mb_h).saturating_mul(stride)]
        } else {
            Vec::new()
        }
        .into(),
        pending: None,
        writer: None,
    })
}

/// Luma width and height of a picture of `header`, and the same in
/// macroblocks.
fn picture_size(sps: &Sps, header: &Header) -> (usize, usize, usize, usize) {
    if header.depth && sps.reduced_depth {
        let (mb_w, mb_h) = (sps.depth_mb_width, sps.depth_mb_height);
        return (mb_w.saturating_mul(16), mb_h.saturating_mul(16), mb_w, mb_h);
    }
    if header.field {
        let h = (sps.height as usize) / 2;
        return (sps.width as usize, h, sps.mb_width, sps.mb_height / 2);
    }
    let h = sps.height as usize;
    (sps.width as usize, h, sps.mb_width, sps.mb_height)
}

/// Whether a slice of `header` can go on with `picture`: one laid out
/// otherwise, or a frame's slice in a field or the reverse, reads and
/// writes its planes at other places and lengths.
fn same_layout<S: Sample>(sps: &Sps, header: &Header, picture: &Frame<S>) -> bool {
    let (w, h, mb_w, _) = picture_size(sps, header);
    picture.w == w
        && picture.h == h
        && picture.mb_w == mb_w
        && picture.chroma() == sps.chroma
        && picture.separate_plane == sps.separate
        && picture.field == header.field
        && picture.bottom == header.bottom
        && picture.mbaff == (sps.mbaff && !header.field)
}

struct DepthWeights<'a> {
    yw: &'a mut [[i32; 32]; 2],
    yo: &'a mut [[i32; 32]; 2],
    cw: &'a mut [[[i32; 2]; 32]; 2],
    co: &'a mut [[[i32; 2]; 32]; 2],
}

/// J.8.2.2. The current depth range and each list-0 reference range scale luma.
/// Chroma stays an identity so the ordinary weight formula leaves it.
fn depth_luma<S: Sample>(
    sets: &Sets,
    sps: &Sps,
    dpb: &[Frame<S>],
    header: &Header,
    refs: &[usize],
    weights: &mut DepthWeights<'_>,
) -> Result<(), CodecError> {
    let (near, far) = depth_pair(sets, sps, header.dps_id, header.view_id)?;
    for (index, &slot) in refs.iter().enumerate() {
        if index >= 32 {
            return Err(CodecError::Limit { what: "3d" });
        }
        let Some(frame) = dpb.get(slot) else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "3d",
            });
        };
        let (ref_near, ref_far) = depth_pair(sets, sps, frame.dps_id, frame.view_id)?;
        let (weight, offset) = depth_factors(near, far, ref_near, ref_far)?;
        weights.yw[0][index] = weight;
        weights.yo[0][index] = offset;
        weights.cw[0][index] = [1, 1];
        weights.co[0][index] = [0, 0];
    }
    Ok(())
}

fn depth_pair(sets: &Sets, sps: &Sps, dps_id: u8, view: u16) -> Result<(i32, i32), CodecError> {
    let index = sps
        .views
        .iter()
        .zip(sps.depth_views.iter())
        .filter(|(_, depth)| **depth)
        .position(|(id, _)| *id == view)
        .ok_or(CodecError::Malformed {
            at_bit: 0,
            what: "view id",
        })?;
    let (near, far) = if dps_id == 0 {
        (sps.depth_near.as_slice(), sps.depth_far.as_slice())
    } else {
        let Some(stored) = sets.dps.get(usize::from(dps_id)).and_then(Option::as_ref) else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "3d",
            });
        };
        (stored.near.as_slice(), stored.far.as_slice())
    };
    let Some(&z_near) = near.get(index) else {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "3d",
        });
    };
    let Some(&z_far) = far.get(index) else {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "3d",
        });
    };
    Ok((z_near, z_far))
}

/// J.8.2.2.1. Integer division is toward zero, and the result is clipped to the weight range.
fn depth_factors(
    z_near_c: i32,
    z_far_c: i32,
    z_near_r: i32,
    z_far_r: i32,
) -> Result<(i32, i32), CodecError> {
    if z_far_r == 0 {
        return Err(CodecError::Unsupported { what: "3d" });
    }
    let a = w_factor(i64::from(z_far_r) - i64::from(z_near_r), i64::from(z_far_r))?;
    let b = w_factor(i64::from(z_far_c), i64::from(z_far_c) - i64::from(z_near_c))?;
    let c = w_factor(i64::from(z_near_c), i64::from(z_near_r))?;
    let weight = ((a * b * c + (1 << 18)) >> 19).clamp(-127, 128);
    let o_a = ((i64::from(z_near_c) << 8) + (i64::from(z_far_r) >> 1)) / i64::from(z_far_r);
    let o_b = o_factor(
        i64::from(z_far_c) - i64::from(z_far_r),
        i64::from(z_far_c) - i64::from(z_near_c),
    )?;
    let offset = ((o_a * o_b + (1 << 7)) >> 8).clamp(-127, 128);
    Ok((weight as i32, offset as i32))
}

fn w_factor(k: i64, m: i64) -> Result<i64, CodecError> {
    if m == 0 {
        return Err(CodecError::Unsupported { what: "3d" });
    }
    let x = (k + (m >> 1)) / m;
    let sign = if k - x * m < 0 { -1 } else { 1 };
    let mut factor = x << 8;
    factor += (((k - x * m) << 8) + sign * (m >> 1)) / m;
    Ok(factor)
}

fn o_factor(k: i64, m: i64) -> Result<i64, CodecError> {
    if m == 0 {
        return Err(CodecError::Unsupported { what: "3d" });
    }
    let sign0 = if k < 0 { -1 } else { 1 };
    let x = (k + sign0 * (m >> 1)) / m;
    let sign = if k - x * m < 0 { -1 } else { 1 };
    let mut factor = x << 8;
    factor += (((k - x * m) << 8) + sign * (m >> 1)) / m;
    Ok(factor)
}

fn make_slice<'a, S: Sample>(
    sets: &'a Sets,
    dpb: &[Frame<S>],
    header: &Header,
    poc: i32,
    maps: &mut crate::fmo::Maps,
) -> Result<Slice<'a>, CodecError> {
    let Some(sps) = sets.sequence(header.sps_id, header.subset) else {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "missing sps",
        });
    };
    let Some(pps) = sets.pps[usize::from(header.pps_id)].as_ref() else {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "missing pps",
        });
    };
    let max_fn = 1u32 << sps.log2_max_frame_num;
    let (ref0, ref1) = mb::reference_lists(
        dpb,
        header,
        poc,
        max_fn,
        (sps.width as usize, sps.height as usize),
        sps.chroma,
    )?;
    let (poc0, long0) = ref_marks(dpb, &ref0);
    let (poc1, long1) = ref_marks(dpb, &ref1);
    let implicit = if pps.weighted_bipred == 2 && header.kind == 1 {
        mb::implicit_table(poc, (&poc0, &long0), (&poc1, &long1))
    } else {
        Vec::new()
    };
    let bound = [(&ref0, &poc0), (&ref1, &poc1)].map(|(slots, pocs)| {
        std::array::from_fn(|at| {
            let Some(index) = at.checked_sub(1) else {
                return (-1, 0);
            };
            // A frame repeated in place of a lost one is the frame it
            // repeats wherever pictures are compared, as FFmpeg compares
            // buffers: the first in the buffer with the same samples.
            let slot = slots.get(index).map_or(-1, |&slot| {
                let first = dpb.get(slot).map_or(slot, |frame| {
                    dpb.iter()
                        .position(|other| other.stamp == frame.stamp)
                        .unwrap_or(slot)
                });
                i8::try_from(first).unwrap_or(-1)
            });
            (slot, pocs.get(index).copied().unwrap_or(0))
        })
    });
    let origin = if sps.mbaff && !header.field {
        header.first_mb.saturating_mul(2)
    } else {
        header.first_mb
    };
    let group_next = maps.links(
        crate::fmo::MapKey {
            pps_id: header.pps_id,
            subset: header.subset,
            field: header.field,
            cycle: header.group_cycle,
        },
        crate::fmo::Grid {
            mb_w: sps.mb_width,
            frame_mb_h: sps.mb_height,
            frame_only: sps.frame_mbs_only,
            mbaff: sps.mbaff,
            field: header.field,
        },
        &pps.groups,
    )?;
    let mut weighted = header.weights;
    let mut luma_denom = header.luma_denom;
    let mut chroma_denom = header.chroma_denom;
    let mut yw = header.yw;
    let mut yo = header.yo;
    let mut cw = header.cw;
    let mut co = header.co;
    if header.depth_weight {
        depth_luma(
            sets,
            sps,
            dpb,
            header,
            &ref0,
            &mut DepthWeights {
                yw: &mut yw,
                yo: &mut yo,
                cw: &mut cw,
                co: &mut co,
            },
        )?;
        weighted = true;
        luma_denom = 5;
        chroma_denom = 0;
    }
    let disparity = disparity_tables(sets, sps, header)?;
    let mut unweighted = [u32::MAX; 2];
    if weighted {
        for (list, bits) in unweighted.iter_mut().enumerate() {
            *bits = 0;
            for i in 0..32 {
                let plain = yw[list][i] == 1 << luma_denom
                    && yo[list][i] == 0
                    && cw[list][i] == [1 << chroma_denom; 2]
                    && co[list][i] == [0; 2];
                *bits |= u32::from(plain) << i;
            }
        }
    }
    Ok(Slice {
        sps: std::borrow::Cow::Borrowed(sps),
        pps: std::borrow::Cow::Borrowed(pps),
        kind: header.kind,
        poc,
        corner_zero: header.nal_ref,
        qp: header.qp,
        cabac: pps.cabac,
        deblock: header.deblock,
        off_a: header.off_a,
        off_b: header.off_b,
        ref0,
        ref1,
        bound,
        poc0,
        poc1,
        long0,
        long1,
        implicit,
        weighted,
        unweighted,
        luma_denom,
        chroma_denom,
        yw,
        yo,
        cw,
        co,
        num_ref_l0: header.num_ref_l0,
        num_ref_l1: header.num_ref_l1,
        spatial_direct: header.spatial_direct,
        origin,
        group_next,
        sp_switch: header.sp_switch,
        qs: header.qs,
        base_mode: header.base_mode,
        adaptive_base: header.adaptive_base,
        adaptive_motion: header.adaptive_motion,
        motion_pred: header.motion_pred,
        residual_pred: header.residual_pred,
        tcoeff: header.tcoeff,
        adaptive_residual: header.adaptive_residual,
        dmvp: header.dmvp,
        vsp: header.vsp,
        disparity_scale: disparity.scale,
        disparity_offset: disparity.offset,
        ndr: disparity.ndr,
        scale: header.scale.clone(),
        residual_y: Vec::new(),
        residual_u: Vec::new(),
        residual_v: Vec::new(),
    })
}

struct DisparityTables {
    scale: Vec<i32>,
    offset: Vec<i32>,
    ndr: [u8; 256],
}

/// J-40. `dps_id` 0 keeps the sequence pair and the identity inverse.
fn disparity_tables(
    sets: &Sets,
    sps: &Sps,
    header: &Header,
) -> Result<DisparityTables, CodecError> {
    if !header.vsp || header.dps_id == 0 {
        return Ok(DisparityTables {
            scale: sps.disparity_scale.clone(),
            offset: sps.disparity_offset.clone(),
            ndr: set::identity_ndr(),
        });
    }
    let Some(stored) = sets
        .dps
        .get(usize::from(header.dps_id))
        .and_then(Option::as_ref)
    else {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "3d",
        });
    };
    Ok(DisparityTables {
        scale: stored.disparity_scale.clone(),
        offset: stored.disparity_offset.clone(),
        ndr: stored.ndr,
    })
}

fn ref_marks<S: Sample>(dpb: &[Frame<S>], list: &[usize]) -> (Vec<i32>, Vec<bool>) {
    let mut pocs = Vec::with_capacity(list.len());
    let mut longs = Vec::with_capacity(list.len());
    for &index in list {
        let Some(frame) = dpb.get(index) else {
            pocs.push(0);
            longs.push(true);
            continue;
        };
        pocs.push(frame.poc);
        longs.push(frame.long_term);
    }
    (pocs, longs)
}

fn cabac_init(header: &Header) -> usize {
    if intra_slice(header.kind) {
        0
    } else {
        usize::from(header.cabac_init) + 1
    }
}

/// SP uses P syntax. SI uses I syntax. The raw kind stays on the slice for clause 8.6.
pub(crate) fn syntax_kind(kind: u8) -> u8 {
    match kind {
        3 => 0,
        4 => 2,
        other => other,
    }
}

pub(crate) fn intra_slice(kind: u8) -> bool {
    matches!(kind, 2 | 4)
}

fn partition_limit(sps: &Sps, field: bool) -> u32 {
    let height = if field {
        sps.mb_height / 2
    } else {
        sps.mb_height
    };
    let size = sps.mb_width.saturating_mul(height);
    let size = if sps.mbaff && !field { size / 2 } else { size };
    u32::try_from(size).unwrap_or(u32::MAX)
}

struct Attached<'a> {
    intra: Option<&'a [u8]>,
    inter: Option<&'a [u8]>,
    skip: usize,
}

fn following_parts(nals: &[Nal], index: usize) -> Result<Attached<'_>, CodecError> {
    let mut intra = None;
    let mut inter = None;
    let mut skip = 0usize;
    let mut cursor = index + 1;
    while cursor < nals.len() {
        match nals[cursor].kind {
            3 => {
                if intra.is_some() || inter.is_some() {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "partition",
                    });
                }
                intra = Some(nals[cursor].rbsp.as_slice());
            }
            4 => {
                if inter.is_some() {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "partition",
                    });
                }
                inter = Some(nals[cursor].rbsp.as_slice());
            }
            _ => break,
        }
        skip += 1;
        cursor += 1;
        if intra.is_some() && inter.is_some() {
            break;
        }
    }
    Ok(Attached { intra, inter, skip })
}

fn read_partitions<'a>(
    bits: &mut Bits<'_>,
    sets: &Sets,
    header: &Header,
    parts: (Option<&'a [u8]>, Option<&'a [u8]>),
) -> Result<(Option<Bits<'a>>, Option<Bits<'a>>), CodecError> {
    let (cabac, separate, redundant_present, limit) = {
        let Some(pps) = sets.pps[usize::from(header.pps_id)].as_ref() else {
            return Err(bits.malformed("missing pps"));
        };
        let Some(sps) = sets.sequence(header.sps_id, header.subset) else {
            return Err(bits.malformed("missing sps"));
        };
        (
            pps.cabac,
            sps.separate,
            pps.redundant_pic_cnt_present,
            partition_limit(sps, header.field),
        )
    };
    if cabac {
        return Err(bits.malformed("data partition"));
    }
    let slice_id = bits.ue()?;
    if slice_id >= limit {
        return Err(bits.malformed("partition"));
    }
    let intra = parts
        .0
        .map(|rbsp| open_part(rbsp, slice_id, separate, redundant_present, header))
        .transpose()?;
    let inter = parts
        .1
        .map(|rbsp| open_part(rbsp, slice_id, separate, redundant_present, header))
        .transpose()?;
    Ok((intra, inter))
}

fn open_part<'a>(
    rbsp: &'a [u8],
    slice_id: u32,
    separate: bool,
    redundant_present: bool,
    header: &Header,
) -> Result<Bits<'a>, CodecError> {
    let mut bits = Bits::new(rbsp);
    if bits.ue()? != slice_id {
        return Err(bits.malformed("partition"));
    }
    if separate && bits.u(2)? as u8 != header.colour_plane {
        return Err(bits.malformed("partition"));
    }
    if redundant_present && bits.ue()? != header.redundant {
        return Err(bits.malformed("partition"));
    }
    Ok(bits)
}

fn clip_ref(value: i32) -> i16 {
    value.clamp(-32768, 32767) as i16
}

fn blk_x(i: usize) -> usize {
    (i & 1) | ((i >> 1) & 2)
}

fn blk_y(i: usize) -> usize {
    ((i >> 1) & 1) | ((i >> 2) & 2)
}

fn put_block<S: Sample>(
    plane: &mut [S],
    stride: usize,
    x: usize,
    y: usize,
    src: &[S],
    n: usize,
    step: usize,
) {
    if n == 0 {
        return;
    }
    let (at, down) = (y * stride + x, stride * step);
    let stored = match n {
        4 => store_rows::<S, 4>(plane, at, down, src),
        8 => store_rows::<S, 8>(plane, at, down, src),
        16 => store_rows::<S, 16>(plane, at, down, src),
        _ => false,
    };
    if stored {
        return;
    }
    for (row, samples) in src.chunks_exact(n).take(n).enumerate() {
        let at = (y + row * step) * stride + x;
        plane[at..at + n].copy_from_slice(samples);
    }
}

/// The first `N` rows of `N` samples of `src` written over `plane` from
/// `at`, rows `down` apart, by [`Sample::store_fast`].
#[inline(always)]
fn store_rows<S: Sample, const N: usize>(
    plane: &mut [S],
    at: usize,
    down: usize,
    src: &[S],
) -> bool {
    src.as_chunks::<N>()
        .0
        .first_chunk::<N>()
        .is_some_and(|rows| S::store_fast(plane, at, down, rows))
}

/// One slice of a picture, held so any thread can decode it.
struct SliceJob {
    rbsp: Vec<u8>,
    /// Where the slice data starts in `rbsp`, in bits.
    start_bit: usize,
    slice: Slice<'static>,
    slice_id: u16,
    /// The CABAC table choice. `None` is a CAVLC slice.
    cabac_init: Option<usize>,
}

/// The most slices of one picture held for another thread. Each holds its
/// own copy of its data, parameter sets and weights, about 8 KB, while a
/// slice in the file can be 7 bytes: a million of them held gigabytes. A
/// picture 8192 rows high with four slices to a row of macroblocks has
/// twice this many, and real ones a few to a few hundred.
const SLICES_HELD: usize = 1024;

/// The slices of the access unit being read, when its picture will be
/// decoded on another thread.
#[derive(Default)]
struct RowPlan {
    slices: Vec<SliceJob>,
}

/// A picture to decode: its empty planes, the pictures its slices refer to
/// as the decoded picture buffer stood when they were read, and the slices.
struct PictureJob<S: Sample> {
    pic: Frame<S>,
    dpb: Vec<Frame<S>>,
    slices: Vec<SliceJob>,
    spares: std::sync::Arc<Spares>,
    /// When and how the picture is shown, settled after its slices.
    shown: Shown,
}

/// Ends a picture as failed if its thread stops before saying how it went,
/// so nothing waits on it for ever.
struct EndsPicture<S: Sample>(std::sync::Arc<progress::Published<S>>);

impl<S: Sample> Drop for EndsPicture<S> {
    fn drop(&mut self) {
        if !self.0.finished() {
            self.0.finish(Err(CodecError::Malformed {
                at_bit: 0,
                what: "picture",
            }));
        }
    }
}

/// Decodes one picture and publishes it, rows first and then whole.
fn run_picture<S: Sample>(job: PictureJob<S>) {
    let PictureJob {
        mut pic,
        dpb,
        slices,
        spares: job_spares,
        shown,
    } = job;
    let Some(published) = pic.pending.clone() else {
        return;
    };
    let ends = EndsPicture(published);
    // The planes are made here, on the thread that fills them.
    let blocks = pic.mb_w.saturating_mul(pic.h / 16);
    // Only 4:2:0 comes here, so every sample is written.
    let spares = Some(&job_spares);
    let chroma = (pic.w / 2).saturating_mul(pic.h / 2);
    pic.y = plane(spares, pic.w.saturating_mul(pic.h), S::default(), true);
    pic.u = plane(spares, chroma, S::mid(), true);
    pic.v = plane(spares, chroma, S::mid(), true);
    // Unset a row at a time as it is decoded: see `Writer::set`.
    pic.mb = records(spares, blocks, false);
    let result = decode_picture(&mut pic, &dpb, &slices).map(|()| {
        // The picture is put in its output form here too, so the caller
        // only has to pick it up.
        pic.shown = shown;
        pic.seal();
        // A reference is read from here on through the rows it published,
        // all in, as later pictures read it while it was being decoded; so
        // what it was decoded into is needed only for its output. No later
        // picture reads one that is not a reference. Either way, its planes
        // can be the output as they stand.
        let published = !pic.referenced || ends.0.complete();
        let output = if !pic.output {
            None
        } else if published && in_place(&mut pic) {
            emit_planes(&mut pic)
        } else {
            emit_whole(&pic)
        };
        if pic.referenced && published {
            // Nor are they kept when the output did not take them.
            for plane in [&mut pic.y, &mut pic.u, &mut pic.v] {
                *plane = Shared::default();
            }
            pic.mb = Shared::default();
        }
        progress::Planes {
            handed_out: pic.y.is_empty(),
            y: std::mem::take(&mut pic.y),
            u: std::mem::take(&mut pic.u),
            v: std::mem::take(&mut pic.v),
            mb: std::mem::take(&mut pic.mb),
            output: std::sync::Mutex::new(output),
        }
    });
    ends.0.finish(result);
}

fn decode_picture<S: Sample>(
    pic: &mut Frame<S>,
    dpb: &[Frame<S>],
    slices: &[SliceJob],
) -> Result<(), CodecError> {
    let total = pic.mb_w.saturating_mul(pic.h / 16);
    let mut next_mb = 0usize;
    for job in slices {
        if job.slice.origin != next_mb {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "first macroblock",
            });
        }
        let mut bits = Bits::at(&job.rbsp, job.start_bit)?;
        let entropy_slice = &job.slice;
        match job.cabac_init {
            Some(init) => {
                let mut cab = Cabac::start(&mut bits, entropy_slice.qp, init)?;
                mb::decode_mbs(
                    pic,
                    dpb,
                    entropy_slice,
                    job.slice_id,
                    &mut next_mb,
                    Entropy::Cabac(&mut cab),
                    None,
                )?;
            }
            None => mb::decode_mbs(
                pic,
                dpb,
                entropy_slice,
                job.slice_id,
                &mut next_mb,
                Entropy::Cavlc(Cavlc::plain(bits)),
                None,
            )?,
        }
    }
    if next_mb != total {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "incomplete picture",
        });
    }
    mb::finish_rows(pic);
    // A picture that read from one that failed is not to be shown either.
    for job in slices {
        for &index in job.slice.ref0.iter().chain(&job.slice.ref1) {
            let failure = dpb
                .get(index)
                .and_then(|frame| frame.pending.as_ref())
                .and_then(|pending| pending.failure());
            if let Some(error) = failure {
                return Err(error);
            }
        }
    }
    Ok(())
}

/// Gives a picture decoded on another thread its finished planes. One
/// whose planes became its output keeps its link to that output, and to
/// the rows it published, which a later picture reads instead.
fn fill<S: Sample>(frame: &mut Frame<S>, planes: &progress::Planes<S>) {
    if planes.handed_out {
        return;
    }
    frame.y = planes.y.clone();
    frame.u = planes.u.clone();
    frame.v = planes.v.clone();
    frame.mb = planes.mb.clone();
    frame.pending = None;
}

/// Waits for every picture still being decoded and brings each here
/// whole, for code that reads pictures directly.
fn settle<S: Sample>(dpb: &mut [Frame<S>]) -> Result<(), CodecError> {
    for frame in dpb {
        if let Some(published) = frame.pending.clone() {
            let planes = published.planes()?;
            // A reference whose planes went out is copied from its rows.
            if planes.handed_out
                && let (Some([y, u, v]), Some(mb)) = (published.copy_whole(), published.copy_mbs())
            {
                (frame.y, frame.u, frame.v, frame.mb) = (y, u, v, mb);
                frame.pending = None;
            }
            fill(frame, planes);
        }
    }
    Ok(())
}

/// [`settle`] for the pictures that are already finished, without waiting.
fn settle_finished<S: Sample>(dpb: &mut [Frame<S>]) {
    for frame in dpb {
        if let Some(published) = frame.pending.clone()
            && published.finished()
            && let Ok(planes) = published.planes()
        {
            fill(frame, planes);
        }
    }
}

/// A picture waiting its turn to be returned.
struct Queued {
    /// Whether taking it will not wait.
    ready: Box<dyn Fn() -> bool + Send>,
    /// The picture, `None` when it has nothing to show, or the error that
    /// ended its decoding.
    take: Box<dyn FnOnce() -> Result<Option<VideoOutput>, CodecError> + Send>,
}

impl Queued {
    fn new<S: Sample>(frame: Frame<S>) -> Self {
        let pending = frame.pending.clone();
        Self {
            ready: Box::new(move || pending.as_ref().is_none_or(|pending| pending.finished())),
            take: Box::new(move || {
                if let Some(pending) = &frame.pending {
                    // Its thread left the picture ready to hand over.
                    let made = pending
                        .planes()?
                        .output
                        .lock()
                        .ok()
                        .and_then(|mut made| made.take());
                    if made.is_some() {
                        return Ok(made);
                    }
                }
                Ok(emit_owned(frame))
            }),
        }
    }
}

/// Threads there may be for each core asked for. Most pictures in a chain
/// wait on the one in front and use no core while they do.
const IN_FLIGHT_PER_CORE: usize = 4;
/// Pictures in flight for every two cores asked for. More decode no faster
/// on 8 or 18 cores, at 1080p or 4K, and each holds its planes.
const DEPTH_PER_TWO_CORES: usize = 3;
/// Memory the pictures in flight may take together, for each core asked
/// for, which holds their number down for large pictures. On 8 cores, at
/// eight bytes a sample, this lets ten 4K pictures fly; that is as many as
/// help there, but on 18 cores held 4K to 0.89 s against 0.71 s with
/// twenty, as the budget now allows.
const IN_FLIGHT_BYTES_PER_CORE: usize = 1 << 27;

type Task = Box<dyn FnOnce() + Send>;

/// How long a thread waits for a picture before it ends. A decoder that
/// has stopped being fed, as a clip on a timeline that is not playing,
/// then holds no thread.
const IDLE: std::time::Duration = std::time::Duration::from_millis(500);

/// Pictures waiting for a thread, and the threads.
#[derive(Default)]
struct Line {
    tasks: std::collections::VecDeque<Task>,
    /// Threads waiting for a task.
    idle: usize,
    /// Threads running, waiting or about to start.
    alive: usize,
    /// Every thread started, most at one time, for tests and measurement.
    peak: usize,
    /// No more tasks will come.
    closed: bool,
    workers: Vec<std::thread::JoinHandle<()>>,
}

/// What the decoder and its threads share.
struct Crew {
    line: std::sync::Mutex<Line>,
    called: std::sync::Condvar,
    /// One permit per core asked for.
    permits: std::sync::Arc<progress::Permits>,
}

impl Crew {
    /// One thread's life: tasks in the order they were handed over, until
    /// none comes for [`IDLE`] or the line is closed.
    fn work(&self) {
        loop {
            let task = {
                let Ok(mut line) = self.line.lock() else {
                    return;
                };
                loop {
                    if let Some(task) = line.tasks.pop_front() {
                        break task;
                    }
                    if line.closed {
                        line.alive = line.alive.saturating_sub(1);
                        return;
                    }
                    line.idle += 1;
                    let Ok((woken, wait)) = self.called.wait_timeout(line, IDLE) else {
                        return;
                    };
                    line = woken;
                    line.idle = line.idle.saturating_sub(1);
                    if wait.timed_out() && line.tasks.is_empty() {
                        line.alive = line.alive.saturating_sub(1);
                        return;
                    }
                }
            };
            // A task that unwinds has already marked its picture failed;
            // the thread goes on to the next.
            self.permits.take();
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
            self.permits.give();
        }
    }
}

/// The threads that decode pictures. None is started until a picture
/// needs one, and one that has had nothing to do for [`IDLE`] ends.
struct Pool {
    /// `None` runs each task where it is handed over, with nothing to
    /// share.
    crew: Option<std::sync::Arc<Crew>>,
    /// Threads there may be at one time.
    limit: usize,
    /// How many pictures the threads can decode at once.
    depth: usize,
    /// Memory the pictures in flight may take together.
    budget: usize,
    /// Tasks handed over and not yet finished.
    flying: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// Counts a task as finished when it ends, however it ends.
struct Lands(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl Drop for Lands {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

impl Pool {
    /// For `cores` processor cores: that many permits to decode, and up
    /// to a thread for each picture that may be in flight.
    fn new(cores: usize) -> Self {
        let limit = cores.saturating_mul(IN_FLIGHT_PER_CORE).max(1);
        Self {
            crew: Some(std::sync::Arc::new(Crew {
                line: std::sync::Mutex::default(),
                called: std::sync::Condvar::new(),
                permits: std::sync::Arc::new(progress::Permits::new(cores)),
            })),
            limit,
            depth: limit.min(cores.saturating_mul(DEPTH_PER_TWO_CORES).div_ceil(2)),
            budget: cores.saturating_mul(IN_FLIGHT_BYTES_PER_CORE),
            flying: std::sync::Arc::default(),
        }
    }

    fn inline() -> Self {
        Self {
            crew: None,
            limit: 0,
            depth: 0,
            budget: 0,
            flying: std::sync::Arc::default(),
        }
    }

    fn permits(&self) -> Option<std::sync::Arc<progress::Permits>> {
        self.crew.as_ref().map(|crew| crew.permits.clone())
    }

    fn flying(&self) -> usize {
        self.flying.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The most threads there have been at one time.
    #[cfg(test)]
    fn peak(&self) -> usize {
        self.crew
            .as_ref()
            .and_then(|crew| crew.line.lock().ok().map(|line| line.peak))
            .unwrap_or(0)
    }

    /// Threads there are now.
    #[cfg(test)]
    fn alive(&self) -> usize {
        self.crew
            .as_ref()
            .and_then(|crew| crew.line.lock().ok().map(|line| line.alive))
            .unwrap_or(0)
    }

    fn run(&self, task: Task) {
        self.flying
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        let lands = Lands(self.flying.clone());
        let task: Task = Box::new(move || {
            let _lands = lands;
            task();
        });
        let Some(crew) = &self.crew else {
            task();
            return;
        };
        if let Some(unsent) = Self::hand_over(crew, self.limit, task) {
            unsent();
        }
    }

    /// Puts `task` in the line, with a new thread when every one there is
    /// has a task already. Gives the task back when there is no thread
    /// and none could be started.
    fn hand_over(crew: &std::sync::Arc<Crew>, limit: usize, task: Task) -> Option<Task> {
        let Ok(mut line) = crew.line.lock() else {
            return Some(task);
        };
        line.tasks.push_back(task);
        if line.tasks.len() > line.idle && line.alive < limit {
            line.workers.retain(|worker| !worker.is_finished());
            let index = line.alive;
            let theirs = crew.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("h264-{index}"))
                .spawn(move || theirs.work());
            if let Ok(worker) = spawned {
                line.workers.push(worker);
                line.alive += 1;
                line.peak = line.peak.max(line.alive);
            } else if line.alive == 0 {
                return line.tasks.pop_back();
            }
        }
        drop(line);
        crew.called.notify_one();
        None
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let Some(crew) = &self.crew else {
            return;
        };
        // Each thread ends once the line is closed and has no task left.
        let workers = match crew.line.lock() {
            Ok(mut line) => {
                line.closed = true;
                std::mem::take(&mut line.workers)
            }
            Err(_) => Vec::new(),
        };
        crew.called.notify_all();
        for worker in workers {
            let _ = worker.join();
        }
    }
}

/// One bit for each of the first 64 levels of `coeffs` that is not zero.
fn level_set(coeffs: &[i32]) -> u64 {
    let mut set = 0u64;
    for (index, &level) in coeffs.iter().enumerate().take(64) {
        set |= u64::from(level != 0) << index;
    }
    set
}

/// The places of the bits of `set`, lowest first.
fn set_places(mut set: u64) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        if set == 0 {
            return None;
        }
        let index = set.trailing_zeros() as usize;
        set &= set - 1;
        Some(index)
    })
}

fn add_scaled<S: Sample>(
    plane: &mut [S],
    stride: usize,
    origin: (usize, usize, usize),
    coeffs: &[i32],
    quant: (i32, bool),
    weight: &[u8],
    // The block's size, and whether its coefficients are in field order.
    (n, field): (usize, bool),
) {
    let (x, y, step) = origin;
    let (qp, bypass) = quant;
    // A block whose flag said it holds no coefficients adds nothing. The
    // levels are tested without stopping early, which is one pass the
    // compiler can widen; most of a block is zero either way.
    let set = level_set(coeffs);
    if set == 0 {
        return;
    }
    // A lone DC level is one value for the whole block.
    if set == 1 && !bypass && (n == 4 || n == 8) {
        let (Some(&level), Some(&weight)) = (coeffs.first(), weight.first()) else {
            return;
        };
        let dc = if n == 4 {
            recon::scale4(level, qp + S::QP_BD, 0, 0, i32::from(weight))
        } else {
            recon::scale8(level, qp + S::QP_BD, 0, 0, i32::from(weight))
        };
        recon::add_dc(plane, stride, (x, y, step), (dc + 32) >> 6, n);
        return;
    }
    if n == 4 {
        let scan = set::scan4(field);
        let mut block = [0i32; 16];
        if bypass {
            for (i, &pos) in scan.iter().enumerate() {
                block[pos] = coeffs.get(i).copied().unwrap_or(0);
            }
        } else {
            // A zero level scales to zero, and most are zero.
            for i in set_places(set) {
                let (Some(&pos), Some(&level)) = (scan.get(i), coeffs.get(i)) else {
                    break;
                };
                let (ry, rx) = (pos / 4, pos % 4);
                block[ry * 4 + rx] =
                    recon::scale4(level, qp + S::QP_BD, rx, ry, i32::from(weight[ry * 4 + rx]));
            }
            // A lone DC went the short way above.
            recon::add_idct4_full(plane, stride, x, y, &mut block, step);
            return;
        }
        recon::add_block(plane, stride, x, y, &block, 4, step);
    } else {
        let scan = set::scan8(field);
        let mut block = [0i32; 64];
        if bypass {
            for (i, &pos) in scan.iter().enumerate() {
                block[pos] = coeffs.get(i).copied().unwrap_or(0);
            }
        } else {
            for i in set_places(set) {
                let (Some(&pos), Some(&level)) = (scan.get(i), coeffs.get(i)) else {
                    break;
                };
                let (ry, rx) = (pos / 8, pos % 8);
                block[ry * 8 + rx] =
                    recon::scale8(level, qp + S::QP_BD, rx, ry, i32::from(weight[pos]));
            }
            // A lone DC went the short way above.
            recon::add_idct8_full(plane, stride, x, y, &mut block, step);
            return;
        }
        recon::add_block(plane, stride, x, y, &block, 8, step);
    }
}

#[cfg(test)]
mod tests {
    use super::{H264Decoder, register_decoders};
    use crate::H264Encoder;
    use cutlass_decode::{
        CodecError, CodecId, CodecParams, DecodeFactory, Decoder, Output, Packet, PictureSamples,
        PixelFormat, VideoDecoder, Yuv420p,
    };
    use cutlass_encode::{VideoEncoder, VideoInput};
    use std::process::Command;

    #[test]
    fn the_factory_returns_the_same_picture_as_the_video_decoder() {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        params.pixel = PixelFormat::Yuv420p;
        let packet = Packet::video(idr_bytes(), 0, 1, 30, true);
        let mut video = H264Decoder::open(&params).expect("video decoder");
        let mut direct = VideoDecoder::push(&mut video, &packet).expect("direct");
        direct.extend(VideoDecoder::drain(&mut video).expect("direct drain"));
        let mut factory = DecodeFactory::new();
        register_decoders(&mut factory);
        let mut opened = factory.open(&params).expect("registered decoder");
        let mut pictures = Decoder::push(opened.as_mut(), &packet).expect("factory");
        pictures.extend(Decoder::drain(opened.as_mut()).expect("factory drain"));
        let Output::Picture(picture) = pictures.first().expect("picture") else {
            panic!("audio");
        };
        assert_eq!(picture.info().width, 16);
        assert_eq!(picture.info().height, 16);
        assert_eq!(picture.info().pixel, PixelFormat::Yuv420p);
        let PictureSamples::Cpu(bytes) = picture.samples() else {
            panic!("platform buffer");
        };
        let frame = &direct[0];
        let mut packed = Vec::new();
        packed.extend_from_slice(frame.picture.y());
        packed.extend_from_slice(frame.picture.u());
        packed.extend_from_slice(frame.picture.v());
        assert_eq!(bytes, packed.as_slice());
    }

    #[test]
    fn picture_order_type1_follows_the_reference_cycle() {
        let sps = type1_sps(&[2, 4], -1, 1);
        let order = |frame_num, nal_ref, delta| {
            super::poc_type1(&sps, 0, frame_num, nal_ref, delta).expect("poc")
        };
        assert_eq!(order(0, true, [0, 0]), 0);
        assert_eq!(order(1, true, [0, 0]), 2);
        assert_eq!(order(2, true, [0, 0]), 6);
        assert_eq!(order(3, true, [0, 0]), 8);
        assert_eq!(order(1, false, [0, 0]), -1);
        assert_eq!(order(2, false, [3, -8]), -3);
        let wide = type1_sps(&[2_000_000_000], 0, 0);
        assert!(super::poc_type1(&wide, 0, 2, true, [0, 0]).is_err());
    }

    /// `frame_num` wrapping often enough took twice the frame count past
    /// `i32::MAX`, for a picture and for a missing one alike.
    #[test]
    fn picture_order_type2_is_refused_once_it_no_longer_fits() {
        let mut sps = type1_sps(&[], 0, 0);
        sps.poc_type = 2;
        sps.log2_max_frame_num = 16;
        let mut state = super::Poc::new();
        state.have_ref = true;
        state.prev_frame_num = 9;
        let mut order = |offset, frame_num, nal_ref| {
            state.prev_frame_num_offset = offset;
            let mut header = p_header(frame_num, 1, Vec::new());
            header.nal_ref = nal_ref;
            let picture = super::picture_order(&header, &sps, &mut state, false);
            let missing = super::ghost_order(&sps, &state, frame_num);
            (
                picture.ok().map(|(poc, _)| poc),
                missing.ok().map(|(poc, _)| poc),
            )
        };
        assert_eq!(order(0, 10, true), (Some(20), Some(20)));
        assert_eq!(order(0, 10, false), (Some(19), Some(20)));
        let last = (1u32 << 30) - (1 << 16);
        assert_eq!(
            order(last, 65535, true),
            (Some(i32::MAX - 1), Some(i32::MAX - 1))
        );
        // The wrap to 0 adds 2^16: 2^30 frames, one too many when doubled.
        assert_eq!(order(last, 0, true), (None, None));
        assert_eq!(order(last, 0, false), (Some(i32::MAX), None));
    }

    /// Clause 8.2.1: each field of a frame has its own order count. Type 0
    /// sends the bottom field's as a difference from the top's; type 1
    /// places the fields a set distance apart around the smaller count.
    #[test]
    fn a_frame_keeps_the_order_count_of_each_field() {
        let mut header = p_header(1, 1, Vec::new());
        let mut sps = type1_sps(&[2, 4], -1, 1);
        sps.poc_type = 0;
        header.delta_poc = [0, -1];
        assert_eq!(super::field_orders(&sps, &header, 8), [8, 7]);
        header.delta_poc = [0, 3];
        assert_eq!(super::field_orders(&sps, &header, 8), [8, 11]);
        // Type 1: `poc` is already the smaller of the two.
        sps.poc_type = 1;
        header.delta_poc = [0, 0];
        assert_eq!(super::field_orders(&sps, &header, 8), [8, 9]);
        header.delta_poc = [0, -4];
        assert_eq!(super::field_orders(&sps, &header, 8), [11, 8]);
        sps.poc_type = 2;
        assert_eq!(super::field_orders(&sps, &header, 8), [8, 8]);
        // A field picture has the one count.
        sps.poc_type = 0;
        header.field = true;
        header.delta_poc = [0, 5];
        assert_eq!(super::field_orders(&sps, &header, 8), [8, 8]);
    }

    #[test]
    fn frame_num_gap_slides_real_references_out() {
        let mut sps = type1_sps(&[], 0, 0);
        sps.poc_type = 2;
        sps.gaps_allowed = true;
        sps.max_num_ref_frames = 2;
        sps.log2_max_frame_num = 4;
        let mut dpb = vec![held(0), held(1)];
        let mut poc = super::Poc::new();
        poc.prev_frame_num = 1;
        poc.have_ref = true;
        super::fill_frame_num_gap(&sps, &mut poc, &mut dpb, 4).unwrap();
        let live: Vec<_> = dpb
            .iter()
            .filter(|frame| frame.referenced)
            .map(|frame| (frame.frame_num, frame.nonexisting, frame.output))
            .collect();
        assert_eq!(live, vec![(2, true, false), (3, true, false)]);
        assert_eq!(poc.prev_frame_num, 3);
        // Without gaps allowed the missing frames repeat the latest
        // reference, two order counts on each.
        sps.gaps_allowed = false;
        let mut dpb = vec![held(0), held(1)];
        poc.prev_frame_num = 1;
        super::fill_frame_num_gap(&sps, &mut poc, &mut dpb, 4).unwrap();
        let live: Vec<_> = dpb
            .iter()
            .filter(|frame| frame.referenced)
            .map(|frame| (frame.frame_num, frame.nonexisting, frame.output, frame.poc))
            .collect();
        assert_eq!(live, vec![(2, false, false, 3), (3, false, false, 5)]);
        // Of a longer gap, only as many frames as there are references
        // are made, as FFmpeg makes them.
        let mut dpb = vec![held(0), held(1)];
        poc.prev_frame_num = 1;
        super::fill_frame_num_gap(&sps, &mut poc, &mut dpb, 9).unwrap();
        let live: Vec<_> = dpb
            .iter()
            .filter(|frame| frame.referenced)
            .map(|frame| (frame.frame_num, frame.poc))
            .collect();
        assert_eq!(live, vec![(7, 3), (8, 5)]);
        assert_eq!(poc.prev_frame_num, 8);
    }

    /// An allowed gap used to make every missing frame, up to 65,535 for a
    /// picture of nine bytes. What is left must be what making them one at
    /// a time leaves, whatever the counts, wraps and long-term references.
    #[test]
    fn a_long_allowed_gap_makes_only_the_frames_it_keeps() {
        let mut sps = type1_sps(&[2, 4], 0, 1);
        sps.gaps_allowed = true;
        let run = |sps: &super::Sps, long: usize, from: u32, to: u32, stepwise: bool| {
            let max_fn = 1u32 << sps.log2_max_frame_num;
            let mut dpb: Vec<_> = (0..u32::from(sps.max_num_ref_frames))
                .map(|back| {
                    let mut frame = held(from.wrapping_add(max_fn).wrapping_sub(back) % max_fn);
                    frame.max_fn = max_fn;
                    frame
                })
                .collect();
            for (index, frame) in dpb.iter_mut().take(long).enumerate() {
                frame.long_term = true;
                frame.long_idx = index as i32;
            }
            let mut state = super::Poc::new();
            state.have_ref = true;
            state.prev_frame_num = from;
            if stepwise {
                // Each call reaches one frame further, so it makes one.
                let mut next = (from + 1) % max_fn;
                while next != to {
                    next = (next + 1) % max_fn;
                    super::fill_frame_num_gap(sps, &mut state, &mut dpb, next).unwrap();
                }
            } else {
                super::fill_frame_num_gap(sps, &mut state, &mut dpb, to).unwrap();
            }
            let mut left: Vec<_> = dpb
                .iter()
                .filter(|frame| frame.referenced)
                .map(|frame| {
                    (
                        frame.frame_num,
                        frame.long_term,
                        frame.nonexisting,
                        frame.poc,
                    )
                })
                .collect();
            left.sort_unstable();
            (left, state.prev_frame_num, state.prev_frame_num_offset)
        };
        for poc_type in [0, 1, 2] {
            sps.poc_type = poc_type;
            for (log2, refs, long, from, to) in [
                (4, 2, 0, 1, 9),
                (4, 2, 0, 12, 5),
                (4, 1, 0, 3, 2),
                (4, 16, 0, 3, 2),
                (6, 4, 2, 60, 59),
                (6, 4, 4, 10, 40),
                (6, 16, 3, 40, 39),
                (6, 1, 1, 5, 6),
            ] {
                sps.log2_max_frame_num = log2;
                sps.max_num_ref_frames = refs;
                assert_eq!(
                    run(&sps, long, from, to, false),
                    run(&sps, long, from, to, true),
                    "type {poc_type}, 2^{log2}, {refs} references, {long} long, {from} to {to}"
                );
            }
        }
        // Every frame made takes a stamp. The other tests running beside
        // this one take a few; twenty whole gaps would take 1.3 million.
        sps.log2_max_frame_num = 16;
        sps.max_num_ref_frames = 16;
        let before = super::next_stamp();
        for from in 1..=20 {
            let (left, ..) = run(&sps, 0, from, from - 1, false);
            assert_eq!(left.len(), 16);
        }
        assert!(super::next_stamp() - before < 400_000);
    }

    /// The window that slides references out counts one size at a time, so
    /// a sequence set of a new size in front of each run of pictures, with
    /// no IDR picture, kept 16 more for good: 3.5 GB from 293 KB.
    #[test]
    fn references_of_an_earlier_size_go_when_the_size_changes() {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        for (threads, layered) in [(1, false), (4, false), (1, true)] {
            let mut decoder = H264Decoder::open(&params).unwrap().with_threads(threads);
            if layered {
                // A subset set lets a second size stay beside the first.
                decoder
                    .store_param(
                        &crate::nal::access_unit(&crate::annex_g::subset_nal(), 0).unwrap()[0],
                    )
                    .unwrap();
            }
            let mut shown = 0;
            let mut frame_num = 0;
            for high in 1..9 {
                let sets = TinySets {
                    mbs_high: high,
                    ..TinySets::default()
                };
                for at in 0..6 {
                    let data = if at > 0 {
                        tiny_skips(&sets, frame_num, 0, high)
                    } else if high == 1 {
                        tiny_idr(&sets)
                    } else {
                        // An intra picture that is not an IDR picture.
                        let mut data = tiny_sets(&sets);
                        let mut bits = Pack::new();
                        bits.ue(0);
                        bits.ue(7);
                        bits.ue(0);
                        bits.u(4, frame_num);
                        tiny_tail(&mut bits, true, false);
                        for _ in 0..high {
                            bits.ue(3);
                            bits.ue(0);
                            bits.se(0);
                            bits.bit(true);
                        }
                        bits.bit(true);
                        data.extend(crate::nal::annex_b_nal(3, 1, &bits.finish()));
                        data
                    };
                    let packet = Packet::video(data, i64::from(shown), 1, 30, false);
                    decoder.push(&packet).unwrap();
                    shown += 1;
                    frame_num = (frame_num + 1) % 16;
                    let held = decoder.reference_sizes();
                    let now = (16, high as usize * 16);
                    let of_now = held.iter().filter(|&&size| size == now).count();
                    assert_eq!(of_now, (at + 1).min(4), "{held:?}");
                    let most = if layered && high > 1 { 4 } else { 0 };
                    assert_eq!(held.len() - of_now, most, "{held:?}");
                }
            }
        }
    }

    /// A P slice of `run` skipped macroblocks from `first`.
    fn tiny_skips(sets: &TinySets, frame_num: u32, first: u32, run: u32) -> Vec<u8> {
        let mut bits = Pack::new();
        bits.ue(first);
        bits.ue(5);
        bits.ue(0);
        bits.u(4, frame_num);
        bits.bit(false);
        bits.bit(false);
        tiny_tail(&mut bits, true, false);
        bits.ue(run);
        bits.bit(true);
        assert_eq!(sets.order_type, 2);
        crate::nal::annex_b_nal(1, 1, &bits.finish())
    }

    /// With threads, every slice of a packet was copied and held before any
    /// was checked: a million copies of one 7-byte slice held 7.9 GB, and
    /// the call that brought them succeeded.
    #[test]
    fn a_picture_in_very_many_slices_is_not_held_for_another_thread() {
        let sets = TinySets {
            mbs_wide: 64,
            mbs_high: 32,
            ..TinySets::default()
        };
        let packet = |data: Vec<u8>, pts| Packet::video(data, pts, 1, 30, false);
        for threads in [1, 4] {
            let mut decoder = tiny_decoder(&sets).with_threads(threads);
            let copies = tiny_skips(&sets, 1, 0, 1).repeat(super::SLICES_HELD + 1);
            let refused = decoder.push(&packet(copies, 1));
            assert!(
                matches!(
                    refused,
                    Err(CodecError::Malformed {
                        what: "first macroblock",
                        ..
                    })
                ),
                "{threads} threads: {:?}",
                refused.map(|shown| shown.len())
            );
            // A real picture in as many decodes, between ones that do go
            // to the threads.
            let mut shown = Vec::new();
            for frame_num in 1..4 {
                let data = if frame_num == 2 {
                    (0..64 * 32)
                        .flat_map(|first| tiny_skips(&sets, frame_num, first, 1))
                        .collect()
                } else {
                    tiny_skips(&sets, frame_num, 0, 64 * 32)
                };
                shown.extend(decoder.push(&packet(data, i64::from(frame_num))).unwrap());
            }
            shown.extend(decoder.drain().unwrap());
            let order: Vec<i64> = shown.iter().map(|frame| frame.pts).collect();
            assert!(order.ends_with(&[1, 2, 3]), "{order:?}");
            assert!(
                shown
                    .iter()
                    .all(|frame| frame.picture.y().iter().all(|&sample| sample == 128))
            );
        }
    }

    /// Planes of an earlier size stayed in the store for good, which then
    /// had no room for those in use, and it kept sixteen of any size.
    #[test]
    fn spare_planes_make_room_for_the_ones_in_use() {
        let spares = super::Spares::default();
        let held = |spares: &super::Spares| {
            let held = spares.0.lock().unwrap();
            (
                held.len(),
                held.iter().map(|kept| kept.bytes).sum::<usize>(),
            )
        };
        for len in 1..=40usize {
            spares.keep(vec![0u8; len * 10]);
        }
        assert_eq!(held(&spares).0, super::SPARES_KEPT);
        assert!(spares.take::<u8>(240).is_none());
        assert!(spares.take::<u16>(250).is_none());
        for len in 25..=40usize {
            assert!(spares.take::<u8>(len * 10).is_some());
        }
        assert_eq!(held(&spares), (0, 0));
        // Large ones count by their bytes. None of this memory is touched.
        let large = super::SPARES_BYTES / 4;
        for _ in 0..9 {
            spares.keep(vec![0u16; large / 2]);
            assert!(held(&spares).1 <= super::SPARES_BYTES);
        }
        assert_eq!(held(&spares), (4, super::SPARES_BYTES));
        spares.keep(vec![0u8; super::SPARES_BYTES + 1]);
        assert_eq!(held(&spares).0, 4);
    }

    /// A marking command can be four bits long, so one slice of the
    /// largest NAL unit held 16 million of them.
    #[test]
    fn a_slice_brings_no_more_marking_commands_than_references_can_use() {
        let sets = TinySets::default();
        let push = |commands: usize| {
            let mut bits = Pack::new();
            bits.ue(0);
            bits.ue(5);
            bits.ue(0);
            bits.u(4, 1);
            bits.bit(false);
            bits.bit(false);
            bits.bit(true);
            for _ in 0..commands {
                // No picture has a long-term index above this one's limit.
                bits.ue(4);
                bits.ue(1);
            }
            bits.ue(0);
            bits.se(0);
            bits.ue(1);
            bits.ue(sets.mbs_wide * sets.mbs_high);
            bits.bit(true);
            tiny_decoder(&sets).push(&tiny_packet(1, 1, &bits.finish()))
        };
        assert!(push(super::MARKS).is_ok());
        assert!(matches!(
            push(super::MARKS + 1),
            Err(CodecError::Limit { what: "mmco" })
        ));
    }

    #[test]
    fn a_lost_reference_is_concealed_with_the_one_before_it() {
        // The P picture with frame_num 2 is lost and the sequence allows
        // no gaps. FFmpeg repeats the picture before it in its place, so
        // the skipped picture after the loss shows 10, as it does here.
        let sets = TinySets::default();
        let mut decoder = tiny_decoder(&sets);
        let mut shown = decoder.push(&tiny_pcm_p(&sets, 1, 0, 10, false)).unwrap();
        shown.extend(
            decoder
                .push(&tiny_p(&sets, 3, 0, |bits| bits.ue(1)))
                .unwrap(),
        );
        shown.extend(decoder.drain().unwrap());
        let firsts: Vec<u8> = shown.iter().map(|frame| frame.picture.y()[0]).collect();
        assert_eq!(firsts, vec![128, 10, 10]);
    }

    #[test]
    fn pictures_after_a_lost_reference_match_ffmpeg() {
        // Four references, so the pictures after the loss predict from the
        // repeated frame and from the frame it repeats, side by side, and
        // FFmpeg deblocks between the two as between one picture.
        let Some(ff) = ffmpeg_bin() else {
            eprintln!("skipped: no ffmpeg");
            return;
        };
        let dir = std::env::temp_dir().join(format!("cutlass-h264-lost-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (width, height, frames) = (96usize, 80usize, 12usize);
        let whole = dir.join("whole.h264");
        let encoded = Command::new(&ff)
            .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
            .arg(format!("testsrc2=size={width}x{height}:rate=30"))
            .args(["-frames:v", &frames.to_string(), "-c:v", "libx264"])
            .args([
                "-x264-params",
                "bframes=0:ref=4:keyint=30:scenecut=0:threads=1",
            ])
            .args(["-f", "h264"])
            .arg(&whole)
            .status();
        if !encoded.is_ok_and(|status| status.success()) {
            eprintln!("skipped: ffmpeg has no libx264");
            return;
        }
        let units = access_units(&std::fs::read(&whole).unwrap());
        for lost in [vec![3], vec![2, 5, 6]] {
            let kept: Vec<Vec<u8>> = units
                .iter()
                .enumerate()
                .filter(|(index, _)| !lost.contains(index))
                .map(|(_, unit)| unit.clone())
                .collect();
            let damaged = dir.join("damaged.h264");
            let yuv = dir.join("damaged.yuv");
            std::fs::write(&damaged, kept.concat()).unwrap();
            let decoded = Command::new(&ff)
                .args(["-y", "-loglevel", "quiet", "-threads", "1", "-i"])
                .arg(&damaged)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .status()
                .unwrap();
            assert!(decoded.success());
            let reference = std::fs::read(&yuv).unwrap();
            let mut codec = CodecParams::video(CodecId::H264, width as u32, height as u32);
            codec.nal_length_size = 0;
            let mut decoder = H264Decoder::open(&codec).unwrap();
            let mut got = Vec::new();
            for (n, unit) in kept.iter().enumerate() {
                got.extend(
                    decoder
                        .push(&Packet::video(unit.clone(), n as i64, 1, 30, n == 0))
                        .unwrap(),
                );
            }
            got.extend(decoder.drain().unwrap());
            let mut samples = Vec::new();
            for picture in &got {
                samples.extend_from_slice(picture.picture.y());
                samples.extend_from_slice(picture.picture.u());
                samples.extend_from_slice(picture.picture.v());
            }
            assert_eq!(got.len(), kept.len(), "{lost:?}");
            assert!(samples == reference, "{lost:?}: differs from ffmpeg");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_management_commands_change_which_pictures_stay_referenced() {
        let mut dpb = vec![held(0), held(1)];
        let mut current = held(2);
        current.mmco = vec![super::Mark {
            op: 1,
            arg: 0,
            arg2: 0,
        }];
        let mut poc = super::Poc::new();
        super::apply_mmco(&mut dpb, &mut current, &mut poc).unwrap();
        assert!(dpb[0].referenced);
        assert!(!dpb[1].referenced);

        let mut dpb = vec![held(0), held(1)];
        let mut current = held(2);
        current.mmco = vec![
            super::Mark {
                op: 4,
                arg: 1,
                arg2: 0,
            },
            super::Mark {
                op: 3,
                arg: 1,
                arg2: 0,
            },
        ];
        super::apply_mmco(&mut dpb, &mut current, &mut poc).unwrap();
        assert!(dpb[0].long_term && dpb[0].long_idx == 0);
        assert!(dpb[1].referenced && !dpb[1].long_term);

        current.mmco = vec![super::Mark {
            op: 2,
            arg: 0,
            arg2: 0,
        }];
        super::apply_mmco(&mut dpb, &mut current, &mut poc).unwrap();
        assert!(!dpb[0].referenced);

        current.mmco = vec![super::Mark {
            op: 6,
            arg: 0,
            arg2: 0,
        }];
        super::apply_mmco(&mut dpb, &mut current, &mut poc).unwrap();
        assert!(current.long_term && current.long_idx == 0);

        current.mmco = vec![super::Mark {
            op: 5,
            arg: 0,
            arg2: 0,
        }];
        current.field_poc = [7, 5];
        current.poc = 5;
        poc.prev_poc_msb = 64;
        poc.prev_poc_lsb = 7;
        assert!(super::apply_mmco(&mut dpb, &mut current, &mut poc).unwrap());
        assert!(dpb.iter().all(|frame| !frame.referenced));
        assert_eq!(current.frame_num, 0);
        assert_eq!(poc.prev_frame_num, 0);
        assert!(poc.max_long.is_none());
        // Clause 8.2.1: the order counts less `tempPicOrderCnt`, and the
        // next picture counts from the top field's.
        assert_eq!((current.field_poc, current.poc), ([2, 0], 0));
        assert_eq!((poc.prev_poc_msb, poc.prev_poc_lsb), (0, 2));
    }

    #[test]
    fn reordering_repeats_a_short_term_picture_to_fill_the_active_list() {
        let dpb = vec![held(0), held(1)];
        let header = p_header(
            2,
            3,
            vec![
                super::Mod { idc: 0, arg: 0 },
                super::Mod { idc: 0, arg: 15 },
                super::Mod { idc: 0, arg: 0 },
            ],
        );
        let (list0, list1) = super::mb::reference_lists(&dpb, &header, 4, 16, (16, 16), 1).unwrap();
        assert!(list1.is_empty());
        let frames: Vec<u32> = list0.iter().map(|&index| dpb[index].frame_num).collect();
        assert_eq!(frames, vec![1, 1, 0]);
    }

    #[test]
    fn a_reordered_picture_that_is_not_in_the_dpb_is_malformed() {
        let dpb = vec![held(0)];
        let header = p_header(1, 1, vec![super::Mod { idc: 0, arg: 5 }]);
        assert!(super::mb::reference_lists(&dpb, &header, 0, 16, (16, 16), 1).is_err());
    }

    fn p_header(frame_num: u32, num_ref_l0: usize, ref_mod_l0: Vec<super::Mod>) -> super::Header {
        super::Header {
            first_mb: 0,
            pps_id: 0,
            sps_id: 0,
            kind: 0,
            colour_plane: 0,
            field: false,
            bottom: false,
            frame_num,
            poc_lsb: 0,
            delta_poc: [0, 0],
            qp: 26,
            deblock: 0,
            off_a: 0,
            off_b: 0,
            cabac_init: 0,
            spatial_direct: true,
            num_ref_l0,
            num_ref_l1: 0,
            nal_ref: true,
            redundant: 0,
            no_output_prior: false,
            long_term_ref: false,
            adaptive: false,
            mmco: Vec::new(),
            ref_mod_l0,
            ref_mod_l1: Vec::new(),
            weights: false,
            luma_denom: 0,
            chroma_denom: 0,
            yw: [[0; 32]; 2],
            yo: [[0; 32]; 2],
            cw: [[[0; 2]; 32]; 2],
            co: [[[0; 2]; 32]; 2],
            group_cycle: 0,
            sp_switch: false,
            qs: 0,
            subset: false,
            output: true,
            base_mode: false,
            adaptive_base: false,
            adaptive_motion: false,
            motion_pred: false,
            residual_pred: false,
            tcoeff: false,
            adaptive_residual: false,
            view_id: 0,
            inter_view: true,
            interview_l0: Vec::new(),
            interview_l1: Vec::new(),
            depth_weight: false,
            dps_id: 0,
            dmvp: false,
            vsp: false,
            depth: false,
            scale: crate::set::SvcScale::default(),
        }
    }

    fn held(frame_num: u32) -> super::Frame {
        use cutlass_decode::{ColorMatrix, ColorPrimaries, ColorRange, SampleAspect, Transfer};
        super::Frame {
            y: Vec::new().into(),
            u: Vec::new().into(),
            v: Vec::new().into(),
            mb: Vec::new().into(),
            w: 16,
            h: 16,
            mb_w: 1,
            poc: i32::try_from(frame_num).unwrap_or(0),
            field_poc: [i32::try_from(frame_num).unwrap_or(0); 2],
            frame_num,
            referenced: true,
            long_term: false,
            long_idx: -1,
            output: false,
            key: false,
            pts: 0,
            duration: 1,
            timescale: 30,
            crop_x: 0,
            crop_y: 0,
            vis_w: 16,
            vis_h: 16,
            range: ColorRange::Limited,
            primaries: ColorPrimaries::Unspecified,
            transfer: Transfer::Unspecified,
            matrix: ColorMatrix::Unspecified,
            sample_aspect: SampleAspect::UNSPECIFIED,
            num_units: 0,
            time_scale: 0,
            fixed_rate: false,
            nonexisting: false,
            stamp: super::next_stamp(),
            separate_plane: false,
            field: false,
            mbaff: false,
            bottom: false,
            max_ref: 4,
            reorder: 0,
            adaptive: true,
            mmco: Vec::new(),
            max_fn: 16,
            view_id: 0,
            inter_view: true,
            depth: false,
            dps_id: 0,
            shown: super::Shown::plain(0, 1),
            svc_left: 0,
            svc_top: 0,
            svc_right: 0,
            svc_bottom: 0,
            levels: Vec::new().into(),
            pending: None,
            writer: None,
        }
    }

    fn type1_sps(offsets: &[i32], non_ref: i32, top_bottom: i32) -> super::Sps {
        use cutlass_decode::{ColorMatrix, ColorPrimaries, ColorRange, SampleAspect, Transfer};
        super::Sps {
            id: 0,
            level_idc: 0,
            log2_max_frame_num: 4,
            poc_type: 1,
            log2_max_poc_lsb: 0,
            delta_pic_order_always_zero: false,
            offset_non_ref: non_ref,
            offset_top_bottom: top_bottom,
            offset_for_ref: offsets.to_vec(),
            max_num_ref_frames: 1,
            gaps_allowed: false,
            width: 16,
            height: 16,
            crop_left: 0,
            crop_right: 0,
            crop_top: 0,
            crop_bottom: 0,
            direct_8x8_inference: true,
            frame_mbs_only: true,
            mbaff: false,
            mb_width: 1,
            mb_height: 1,
            weight4: [[16; 16]; 6],
            weight8: [[16; 64]; 6],
            scaling_present: false,
            range: ColorRange::Limited,
            primaries: ColorPrimaries::Unspecified,
            transfer: Transfer::Unspecified,
            matrix: ColorMatrix::Unspecified,
            max_reorder: 0,
            bit_depth: 8,
            chroma: 1,
            bypass: false,
            separate: false,
            pic_struct_present: false,
            num_units: 0,
            time_scale: 0,
            fixed_frame_rate: false,
            sample_aspect: SampleAspect::UNSPECIFIED,
            cpb_delay_bits: 0,
            dpb_delay_bits: 0,
            time_offset_bits: 0,
            slice_header_restriction: true,
            inter_layer_deblock: false,
            svc_spatial: 0,
            svc_scale: crate::set::SvcScale::default(),
            seq_tcoeff: false,
            adaptive_tcoeff: false,
            views: Vec::new(),
            depth_views: Vec::new(),
            texture_views: Vec::new(),
            avc_3d: false,
            acquisition: 0,
            depth_near: Vec::new(),
            depth_far: Vec::new(),
            header_prediction: false,
            view_synthesis: false,
            disparity_scale: Vec::new(),
            disparity_offset: Vec::new(),
            reduced_depth: false,
            depth_mb_width: 1,
            depth_mb_height: 1,
            depth_hor_mult: 2,
            depth_ver_mult: 2,
            depth_hor_rsh: 0,
            depth_ver_rsh: 0,
            alc: false,
            rle: false,
            interview: Vec::new(),
        }
    }

    fn same(name: &str, got: &[u8], want: &[u8]) {
        assert_eq!(got.len(), want.len(), "{name} length");
        if let Some(index) = got.iter().zip(want).position(|(a, b)| a != b) {
            panic!(
                "{name}[{index}] = {} want {} (got {:?} want {:?})",
                got[index],
                want[index],
                &got[index..index.saturating_add(8).min(got.len())],
                &want[index..index.saturating_add(8).min(want.len())]
            );
        }
    }

    fn ffmpeg() -> Option<std::path::PathBuf> {
        for candidate in [
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
            "/usr/bin/ffmpeg",
        ] {
            let path = std::path::PathBuf::from(candidate);
            if path.is_file() {
                return Some(path);
            }
        }
        None
    }

    #[test]
    fn decodes_one_independent_intra_picture() {
        let Some(ff) = ffmpeg() else {
            return;
        };
        let dir = std::env::temp_dir();
        let h264 = dir.join("cutlass-h264-intra.h264");
        let yuv = dir.join("cutlass-h264-intra.yuv");
        let encoded = Command::new(&ff)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:size=176x144:rate=30:duration=1",
                "-frames:v",
                "1",
                "-c:v",
                "libx264",
                "-profile:v",
                "baseline",
                "-bf",
                "0",
                "-g",
                "1",
                "-x264-params",
                "cabac=0",
                "-f",
                "h264",
            ])
            .arg(&h264)
            .status();
        let Ok(status) = encoded else {
            return;
        };
        if !status.success() {
            return;
        }
        let decoded = Command::new(&ff)
            .args(["-y", "-i"])
            .arg(&h264)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status();
        let Ok(status) = decoded else {
            return;
        };
        if !status.success() {
            return;
        }
        let bytes = std::fs::read(&h264).expect("annex b");
        let reference = std::fs::read(&yuv).expect("yuv");
        let mut params = CodecParams::video(CodecId::H264, 176, 144);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).expect("open");
        let pictures = decoder
            .push(&Packet::video(bytes, 0, 1, 30, true))
            .expect("decode");
        let Some(picture) = pictures.first() else {
            panic!("no picture");
        };
        assert_eq!(picture.picture.width(), 176);
        assert_eq!(picture.picture.height(), 144);
        let y_len = 176 * 144;
        let c_len = 88 * 72;
        assert_eq!(reference.len(), y_len + c_len * 2);
        same("y", picture.picture.y(), &reference[..y_len]);
        same("u", picture.picture.u(), &reference[y_len..y_len + c_len]);
        same("v", picture.picture.v(), &reference[y_len + c_len..]);
    }

    /// A later IDR must return pictures the reorder buffer was still holding.
    /// x264 leaves `no_output_of_prior_pics_flag` clear, which is the case
    /// that used to drop those pictures.
    #[test]
    fn idr_returns_pictures_still_waiting() {
        let Some(ff) = ffmpeg() else {
            return;
        };
        let dir = std::env::temp_dir().join("cutlass-h264-idr-wait");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let h264 = dir.join("gop.h264");
        let yuv = dir.join("gop.yuv");
        let encoded = Command::new(&ff)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=30:duration=1",
                "-frames:v",
                "8",
                "-c:v",
                "libx264",
                "-profile:v",
                "main",
                "-pix_fmt",
                "yuv420p",
                "-x264-params",
                "cabac=1:bframes=1:keyint=4:min-keyint=4:scenecut=0:weightp=0:8x8dct=0",
                "-f",
                "h264",
            ])
            .arg(&h264)
            .status();
        let Ok(status) = encoded else {
            return;
        };
        if !status.success() {
            return;
        }
        let decoded = Command::new(&ff)
            .args(["-y", "-i"])
            .arg(&h264)
            .args(["-frames:v", "8", "-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuv)
            .status();
        let Ok(status) = decoded else {
            return;
        };
        if !status.success() {
            return;
        }
        let bytes = std::fs::read(&h264).expect("annex b");
        let reference = std::fs::read(&yuv).expect("yuv");
        let mut params = CodecParams::video(CodecId::H264, 64, 64);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).expect("open");
        let mut got = Vec::new();
        for (n, unit) in access_units(&bytes).iter().enumerate() {
            let pictures = decoder
                .push(&Packet::video(unit.clone(), n as i64, 1, 30, n == 0))
                .expect("decode");
            got.extend(pictures);
        }
        got.extend(decoder.drain().expect("drain"));
        let frame = 64 * 64 * 3 / 2;
        assert_eq!(reference.len() / frame, 8, "ffmpeg picture count");
        assert_eq!(
            got.len(),
            reference.len() / frame,
            "dropped a waiting picture"
        );
        for (index, picture) in got.iter().enumerate() {
            let start = index * frame;
            let y_len = 64 * 64;
            let c_len = 32 * 32;
            same("y", picture.picture.y(), &reference[start..start + y_len]);
            same(
                "u",
                picture.picture.u(),
                &reference[start + y_len..start + y_len + c_len],
            );
            same(
                "v",
                picture.picture.v(),
                &reference[start + y_len + c_len..start + frame],
            );
        }
    }

    /// The x264 conformance set: Baseline, Main and High, 1, 4 and 16
    /// references, weighted P off and on, and B-frames with and without a
    /// pyramid. Every picture of each stream matches ffmpeg's decode
    /// exactly, in output order.
    #[test]
    fn x264_streams_across_profiles_references_weights_and_pyramids_match_ffmpeg() {
        let Some(ff) = ffmpeg() else {
            eprintln!("skipped: no ffmpeg");
            return;
        };
        let dir = std::env::temp_dir().join(format!("cutlass-h264-set-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (width, height, frames) = (96usize, 64usize, 14usize);
        let mut cases: Vec<(String, String, &str)> = vec![(
            "baseline".to_owned(),
            "cabac=0:bframes=0:ref=4:keyint=30:scenecut=0".to_owned(),
            "baseline",
        )];
        for (profile, tools) in [("main", "cabac=1:8x8dct=0"), ("high", "cabac=1:8x8dct=1")] {
            for refs in [1, 4, 16] {
                for weightp in [0, 2] {
                    for pyramid in ["none", "normal"] {
                        cases.push((
                            format!("{profile} ref={refs} weightp={weightp} pyramid={pyramid}"),
                            format!(
                                "{tools}:ref={refs}:weightp={weightp}:bframes=3:b-pyramid={pyramid}:keyint=30:scenecut=0"
                            ),
                            profile,
                        ));
                    }
                }
            }
        }
        // CAVLC High with 8x8 transforms, and an interlace-free MBAFF-free
        // stream with many slices.
        cases.push((
            "high cavlc".to_owned(),
            "cabac=0:8x8dct=1:bframes=2:ref=3:keyint=30:scenecut=0".to_owned(),
            "high",
        ));

        cases.push((
            "main slices".to_owned(),
            "cabac=1:slices=4:bframes=2:ref=2:keyint=30:scenecut=0".to_owned(),
            "main",
        ));
        // Constrained intra prediction over noise: intra 8×8 blocks of
        // P and B pictures whose upper-left neighbour is inter, so the
        // corner sample is missing while those above and left are not.
        cases.push((
            "high constrained intra noisy".to_owned(),
            "cabac=1:8x8dct=1:constrained-intra=1:bframes=2:keyint=8:scenecut=0".to_owned(),
            "high",
        ));
        for (index, (name, params, profile)) in cases.iter().enumerate() {
            let noise = if name.contains("noisy") {
                ",noise=alls=80:allf=t"
            } else {
                ""
            };
            let h264 = dir.join(format!("{index}.h264"));
            let yuv = dir.join(format!("{index}.yuv"));
            let encoded = Command::new(&ff)
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
                .arg(format!("testsrc2=size={width}x{height}:rate=30{noise}"))
                .args([
                    "-frames:v",
                    &frames.to_string(),
                    "-c:v",
                    "libx264",
                    "-profile:v",
                ])
                .arg(profile)
                .args(["-pix_fmt", "yuv420p", "-x264-params"])
                .arg(params)
                .args(["-f", "h264"])
                .arg(&h264)
                .status();
            if !encoded.is_ok_and(|status| status.success()) {
                eprintln!("skipped: ffmpeg has no libx264");
                return;
            }
            let decoded = Command::new(&ff)
                .args(["-y", "-loglevel", "error", "-i"])
                .arg(&h264)
                .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
                .arg(&yuv)
                .status()
                .expect("ffmpeg decode");
            assert!(decoded.success(), "{name}: ffmpeg did not decode");
            let bytes = std::fs::read(&h264).expect("annex b");
            let reference = std::fs::read(&yuv).expect("yuv");
            let mut codec = CodecParams::video(CodecId::H264, width as u32, height as u32);
            codec.nal_length_size = 0;
            let mut decoder = H264Decoder::open(&codec).expect("open");
            let mut got = Vec::new();
            for (n, unit) in access_units(&bytes).iter().enumerate() {
                let pictures = decoder
                    .push(&Packet::video(unit.clone(), n as i64, 1, 30, n == 0))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                got.extend(pictures);
            }
            got.extend(decoder.drain().expect("drain"));
            let frame = width * height * 3 / 2;
            assert_eq!(
                reference.len() / frame,
                frames,
                "{name}: ffmpeg picture count"
            );
            assert_eq!(got.len(), frames, "{name}: picture count");
            let (y_len, c_len) = (width * height, width * height / 4);
            for (at, picture) in got.iter().enumerate() {
                let start = at * frame;
                let planes = [
                    ("y", picture.picture.y(), start, y_len),
                    ("u", picture.picture.u(), start + y_len, c_len),
                    ("v", picture.picture.v(), start + y_len + c_len, c_len),
                ];
                for (plane, samples, offset, length) in planes {
                    assert!(
                        samples == &reference[offset..offset + length],
                        "{name}: picture {at} plane {plane} differs from ffmpeg"
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Pictures with motion in every direction, some of it off the edges.
    fn moving_pictures(width: u32, height: u32, count: usize) -> Vec<Packet> {
        keyed_pictures(width, height, count, 0)
    }

    /// [`moving_pictures`] with a key picture every `every` pictures, or
    /// only the first when that is 0.
    fn keyed_pictures(width: u32, height: u32, count: usize, every: usize) -> Vec<Packet> {
        let mut params = CodecParams::video(CodecId::H264, width, height);
        params.nal_length_size = 0;
        params.bitrate = 600_000;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let (w, h) = (width as usize, height as usize);
        let mut packets = Vec::new();
        for index in 0..count {
            let shift = index * 3;
            let luma = |x: usize, y: usize| {
                let (x, y) = (x + shift, y + shift / 2);
                (((x / 8) ^ (y / 8)) * 37 + x * 2 + y) as u8
            };
            let y: Vec<u8> = (0..w * h).map(|i| luma(i % w, i / w)).collect();
            let u: Vec<u8> = (0..w * h / 4)
                .map(|i| luma(i % (w / 2), i / (w / 2)) / 2 + 60)
                .collect();
            let v: Vec<u8> = (0..w * h / 4)
                .map(|i| 200 - luma(i / (w / 2), i % (w / 2)) / 2)
                .collect();
            let input = VideoInput {
                picture: Yuv420p::try_new(width, height, y, u, v).unwrap(),
                pts: index as i64,
                duration: 1,
                timescale: 30,
                force_keyframe: index == 0 || (every > 0 && index % every == 0),
            };
            packets.extend(encoder.push(&input).unwrap());
        }
        packets.extend(encoder.drain().unwrap());
        packets
    }

    type Shown = (i64, Vec<u8>, Vec<u8>, Vec<u8>);

    fn shown(decoder: &mut H264Decoder, packets: &[Packet]) -> Vec<Shown> {
        let mut out = Vec::new();
        for packet in packets {
            out.extend(decoder.push(packet).unwrap());
        }
        out.extend(decoder.drain().unwrap());
        out.into_iter()
            .map(|frame| {
                (
                    frame.pts,
                    frame.picture.y().to_vec(),
                    frame.picture.u().to_vec(),
                    frame.picture.v().to_vec(),
                )
            })
            .collect()
    }

    #[test]
    fn threads_give_the_same_pictures_in_the_same_order() {
        let packets = moving_pictures(176, 144, 40);
        let mut params = CodecParams::video(CodecId::H264, 176, 144);
        params.nal_length_size = 0;
        let want = shown(&mut H264Decoder::open(&params).unwrap(), &packets);
        assert_eq!(want.len(), 40);
        let inline = shown(
            &mut H264Decoder::open(&params).unwrap().with_rows_inline(),
            &packets,
        );
        assert!(inline == want, "rows decoded in turn on one thread differ");
        for threads in [2, 3, 8] {
            for _ in 0..4 {
                let mut decoder = H264Decoder::open(&params).unwrap().with_threads(threads);
                let got = shown(&mut decoder, &packets);
                assert!(got == want, "{threads} threads differ");
            }
        }
    }

    /// The pictures of `outputs` as their time and packed bytes.
    fn packed_of(outputs: Vec<Output>) -> Vec<(i64, Vec<u8>)> {
        outputs
            .into_iter()
            .map(|output| {
                let Output::Picture(picture) = output else {
                    panic!("audio");
                };
                let PictureSamples::Cpu(bytes) = picture.samples() else {
                    panic!("platform buffer");
                };
                (picture.pts(), bytes.to_vec())
            })
            .collect()
    }

    /// `frames` as their time and packed bytes.
    fn packed_shown(frames: &[Shown]) -> Vec<(i64, Vec<u8>)> {
        frames
            .iter()
            .map(|(pts, y, u, v)| (*pts, [y.as_slice(), u, v].concat()))
            .collect()
    }

    fn annex_b_params(width: u32, height: u32) -> CodecParams {
        let mut params = CodecParams::video(CodecId::H264, width, height);
        params.nal_length_size = 0;
        params
    }

    #[test]
    fn the_app_openers_give_the_same_bytes_on_every_thread_count() {
        let (width, height) = (176, 144);
        let packets = keyed_pictures(width, height, 40, 16);
        let params = annex_b_params(width, height);
        let one = shown(&mut H264Decoder::open(&params).unwrap(), &packets);
        assert_eq!(one.len(), 40);
        let want = packed_shown(&one);
        for cores in [1, 2, 3, 4, 5, 6, 7, 8, 16] {
            for _ in 0..3 {
                let mut engine = super::open_access(&params, cores).unwrap();
                let mut got = Vec::new();
                for packet in &packets {
                    got.extend(packed_of(Decoder::push(&mut engine, packet).unwrap()));
                }
                got.extend(packed_of(Decoder::drain(&mut engine).unwrap()));
                assert!(got == want, "the engine decoder on {cores} cores differs");
                assert!(Decoder::drain(&mut engine).unwrap().is_empty());
                let mut video = H264Decoder::open(&params)
                    .unwrap()
                    .with_threads_from_the_second_picture(cores);
                assert!(
                    shown(&mut video, &packets) == one,
                    "the video decoder on {cores} cores differs"
                );
                assert!(video.drain().unwrap().is_empty());
            }
        }
        // What the factory opens, on as many cores as this machine gives.
        let mut factory = DecodeFactory::new();
        register_decoders(&mut factory);
        let mut engine = factory.open(&params).unwrap();
        let mut got = Vec::new();
        for packet in &packets {
            got.extend(packed_of(engine.push(packet).unwrap()));
        }
        got.extend(packed_of(engine.drain().unwrap()));
        assert!(got == want, "the registered decoder differs");
        let mut video = factory.open_video(&params).unwrap();
        let mut frames = Vec::new();
        for packet in &packets {
            frames.extend(video.push(packet).unwrap());
        }
        frames.extend(video.drain().unwrap());
        let got: Vec<(i64, Vec<u8>)> = frames
            .iter()
            .map(|frame| {
                let picture = &frame.picture;
                (frame.pts, [picture.y(), picture.u(), picture.v()].concat())
            })
            .collect();
        assert!(got == want, "the registered video decoder differs");
    }

    #[test]
    fn a_decoder_asked_for_one_picture_starts_no_thread() {
        let packets = keyed_pictures(64, 48, 12, 6);
        let params = annex_b_params(64, 48);
        let want = packed_shown(&shown(&mut H264Decoder::open(&params).unwrap(), &packets));
        let mut engine = super::open_access(&params, 4).unwrap();
        // The first picture alone, then after a seek the key picture at 6.
        for key in [0usize, 6] {
            let mut got = packed_of(Decoder::push(&mut engine, &packets[key]).unwrap());
            got.extend(packed_of(Decoder::drain(&mut engine).unwrap()));
            assert!(got == want[key..=key], "the key picture at {key} differs");
            let pool = engine.inner.pool.as_ref().expect("threads were asked for");
            assert_eq!(pool.peak(), 0, "one picture started a thread");
            Decoder::reset(&mut engine);
        }
        // Going on past the first picture does start them.
        for packet in &packets {
            Decoder::push(&mut engine, packet).unwrap();
        }
        Decoder::drain(&mut engine).unwrap();
        let pool = engine.inner.pool.as_ref().expect("threads were asked for");
        assert!(pool.peak() > 0, "no thread for twelve pictures");
        assert!(pool.peak() <= 4 * super::IN_FLIGHT_PER_CORE);
    }

    /// Which call returned each picture: for every push, and then the
    /// drain, the times of the pictures it gave.
    fn calls(decoder: &mut H264Decoder, packets: &[Packet]) -> Vec<Vec<i64>> {
        let mut out: Vec<Vec<i64>> = packets
            .iter()
            .map(|packet| {
                let frames = decoder.push(packet).unwrap();
                frames.iter().map(|frame| frame.pts).collect()
            })
            .collect();
        let frames = decoder.drain().unwrap();
        out.push(frames.iter().map(|frame| frame.pts).collect());
        out
    }

    #[test]
    fn the_first_picture_comes_out_of_the_call_it_would_on_one_thread() {
        let packets = keyed_pictures(64, 48, 12, 6);
        let params = annex_b_params(64, 48);
        let one = calls(&mut H264Decoder::open(&params).unwrap(), &packets);
        let first = one.iter().position(|call| !call.is_empty()).unwrap();
        let mut decoder = H264Decoder::open(&params)
            .unwrap()
            .with_threads_from_the_second_picture(4);
        for _ in 0..3 {
            let got = calls(&mut decoder, &packets);
            assert_eq!(got[..first], one[..first]);
            assert_eq!(got[first].first(), one[first].first());
            // Later pictures may come later, never sooner or out of order.
            let flat = |calls: &[Vec<i64>]| calls.concat();
            assert_eq!(flat(&got), flat(&one));
            for upto in 0..one.len() {
                assert!(flat(&got[..upto]).len() <= flat(&one[..upto]).len());
            }
            decoder.reset();
        }
        // An error in the first picture is returned by its own push, and
        // the decoder is as it was.
        let mut cut = packets[0].clone();
        cut.data.truncate(cut.data.len() / 2);
        assert!(decoder.push(&cut).is_err());
        assert_eq!(calls(&mut decoder, &packets).concat(), one.concat());
    }

    /// What scrubbing does: seek to the key picture at or before `target`,
    /// reset, and push from there until the picture at `target` comes
    /// out, draining if the packets run out first. The bytes of that
    /// picture.
    fn scrub_to(decoder: &mut dyn Decoder, packets: &[Packet], target: i64) -> Vec<u8> {
        decoder.reset();
        let key = packets
            .iter()
            .rposition(|packet| packet.keyframe && packet.pts <= target)
            .unwrap();
        for packet in &packets[key..] {
            for (pts, bytes) in packed_of(decoder.push(packet).unwrap()) {
                if pts == target {
                    return bytes;
                }
            }
        }
        packed_of(decoder.drain().unwrap())
            .into_iter()
            .find(|(pts, _)| *pts == target)
            .expect("the picture asked for")
            .1
    }

    #[test]
    fn scrubbing_gets_the_picture_asked_for_on_every_thread_count() {
        let packets = keyed_pictures(64, 48, 30, 10);
        let params = annex_b_params(64, 48);
        let want = packed_shown(&shown(&mut H264Decoder::open(&params).unwrap(), &packets));
        for cores in [1, 2, 4, 8] {
            let mut engine = super::open_access(&params, cores).unwrap();
            // Back and forth, onto key pictures, the ones after them, the
            // last of a group and the last of the stream.
            for target in [29i64, 0, 10, 11, 9, 20, 1, 19, 28, 10, 29, 5] {
                let got = scrub_to(&mut engine, &packets, target);
                let (_, picture) = &want[target as usize];
                assert!(&got == picture, "picture {target} on {cores} cores");
            }
            // And straight on from the end of the stream without a reset.
            let mut got = Vec::new();
            for packet in &packets {
                got.extend(packed_of(Decoder::push(&mut engine, packet).unwrap()));
            }
            got.extend(packed_of(Decoder::drain(&mut engine).unwrap()));
            assert!(
                got.ends_with(&want),
                "playing on after a drain, {cores} cores"
            );
        }
    }

    #[test]
    fn threads_end_when_the_decoder_is_left_alone_and_start_again() {
        let packets = moving_pictures(64, 48, 12);
        let params = annex_b_params(64, 48);
        let want = shown(&mut H264Decoder::open(&params).unwrap(), &packets);
        let mut decoder = H264Decoder::open(&params).unwrap().with_threads(4);
        assert!(shown(&mut decoder, &packets) == want);
        let started = decoder.pool.as_ref().unwrap().peak();
        assert!(started > 0);
        let waited = std::time::Instant::now();
        while decoder.pool.as_ref().unwrap().alive() > 0 {
            assert!(
                waited.elapsed() < std::time::Duration::from_secs(20),
                "threads are still there"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        decoder.reset();
        assert!(shown(&mut decoder, &packets) == want);
        assert!(decoder.pool.as_ref().unwrap().alive() > 0);
    }

    #[test]
    fn the_app_opener_reports_a_broken_picture_and_decodes_on_after_a_reset() {
        let good = keyed_pictures(64, 48, 12, 6);
        let params = annex_b_params(64, 48);
        let want = packed_shown(&shown(&mut H264Decoder::open(&params).unwrap(), &good));
        let mut packets = good.clone();
        let cut = packets[4].data.len() / 2;
        packets[4].data.truncate(cut);
        let mut engine = super::open_access(&params, 4).unwrap();
        let mut errors = 0;
        for packet in &packets {
            if Decoder::push(&mut engine, packet).is_err() {
                errors += 1;
            }
        }
        for _ in 0..packets.len() + 2 {
            match Decoder::drain(&mut engine) {
                Ok(_) => break,
                Err(_) => errors += 1,
            }
        }
        assert!(errors > 0, "the broken picture was not reported");
        Decoder::reset(&mut engine);
        let mut got = Vec::new();
        for packet in &good {
            got.extend(packed_of(Decoder::push(&mut engine, packet).unwrap()));
        }
        got.extend(packed_of(Decoder::drain(&mut engine).unwrap()));
        assert!(got == want);
    }

    #[test]
    fn interlaced_and_wide_chroma_stay_on_the_calling_thread_in_the_app_opener() {
        let Some(ff) = ffmpeg_bin() else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("cutlass-h264-here-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // The pixel format, the profile, x264's own options, and whether
        // the pictures go to other threads.
        let cases = [
            ("yuv420p", "high", "interlaced=1:bframes=2", false),
            ("yuv422p", "high422", "bframes=2", false),
            ("yuv444p", "high444", "bframes=2", false),
            ("yuv420p", "high", "bframes=2", true),
            ("yuv420p10le", "high10", "bframes=2", true),
        ];
        let (width, height) = (96u32, 64u32);
        for (index, (pixel, profile, options, threaded)) in cases.into_iter().enumerate() {
            let h264 = dir.join(format!("{index}.h264"));
            let encoded = Command::new(&ff)
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
                .arg(format!("testsrc2=size={width}x{height}:rate=30"))
                .args(["-frames:v", "12", "-c:v", "libx264", "-profile:v", profile])
                .args(["-pix_fmt", pixel, "-x264-params", options, "-f", "h264"])
                .arg(&h264)
                .status();
            if !encoded.is_ok_and(|status| status.success()) {
                continue;
            }
            let name = format!("{pixel} {options}");
            let packets: Vec<Packet> = access_units(&std::fs::read(&h264).unwrap())
                .into_iter()
                .enumerate()
                .map(|(at, unit)| Packet::video(unit, at as i64, 1, 30, at == 0))
                .collect();
            let params = annex_b_params(width, height);
            // The engine's picture on one thread, packed at the stream's
            // own depth and chroma layout.
            let mut alone = super::open_access(&params, 1).unwrap();
            let mut want = Vec::new();
            for packet in &packets {
                want.extend(packed_of(Decoder::push(&mut alone, packet).unwrap()));
            }
            want.extend(packed_of(Decoder::drain(&mut alone).unwrap()));
            assert_eq!(want.len(), 12, "{name}");
            let mut engine = super::open_access(&params, 4).unwrap();
            let mut got = Vec::new();
            for packet in &packets {
                got.extend(packed_of(Decoder::push(&mut engine, packet).unwrap()));
            }
            got.extend(packed_of(Decoder::drain(&mut engine).unwrap()));
            assert!(got == want, "{name} differs from one thread");
            let peak = engine.inner.pool.as_ref().unwrap().peak();
            assert_eq!(peak > 0, threaded, "{name}: {peak} threads");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn large_pictures_deblocked_a_row_behind_match_the_threaded_rows() {
        // Large enough to be deblocked a row at a time on one thread, each
        // row once the one below is decoded; the threaded way sets the
        // last line of each row aside instead. A row filtered too early
        // or too late would show as a difference.
        let (width, height) = (1600, 960);
        let packets = moving_pictures(width, height, 6);
        let mut params = CodecParams::video(CodecId::H264, width, height);
        params.nal_length_size = 0;
        let want = shown(&mut H264Decoder::open(&params).unwrap(), &packets);
        assert_eq!(want.len(), 6);
        let rows = shown(
            &mut H264Decoder::open(&params).unwrap().with_rows_inline(),
            &packets,
        );
        assert!(rows == want, "rows a row behind differ from rows set aside");
    }

    #[test]
    fn a_threaded_decoder_can_be_reset_and_used_again() {
        let packets = moving_pictures(64, 48, 12);
        let mut params = CodecParams::video(CodecId::H264, 64, 48);
        params.nal_length_size = 0;
        let want = shown(&mut H264Decoder::open(&params).unwrap(), &packets);
        let mut decoder = H264Decoder::open(&params).unwrap().with_threads(4);
        // Stop part of the way through, with pictures still in flight.
        for packet in &packets[..7] {
            decoder.push(packet).unwrap();
        }
        decoder.reset();
        assert!(shown(&mut decoder, &packets) == want);
    }

    #[test]
    fn threads_report_a_broken_picture_and_do_not_hang() {
        let mut packets = moving_pictures(64, 48, 12);
        // Cut a later picture's slice data short.
        let cut = packets[5].data.len() / 2;
        packets[5].data.truncate(cut);
        let mut params = CodecParams::video(CodecId::H264, 64, 48);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap().with_threads(4);
        let mut errors = 0;
        let mut pictures = 0;
        for packet in &packets {
            match decoder.push(packet) {
                Ok(out) => pictures += out.len(),
                Err(_) => errors += 1,
            }
        }
        for _ in 0..packets.len() + 2 {
            match decoder.drain() {
                Ok(out) => {
                    pictures += out.len();
                    break;
                }
                Err(_) => errors += 1,
            }
        }
        assert!(errors > 0, "the broken picture was not reported");
        assert!(pictures < packets.len());
    }

    #[test]
    fn one_and_two_byte_lengths_match_annex_b() {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        let packets = encoder
            .push(&VideoInput {
                picture: Yuv420p::solid(16, 16, 40, 80, 160).unwrap(),
                pts: 0,
                duration: 1,
                timescale: 30,
                force_keyframe: true,
            })
            .unwrap();
        let annex = &packets[0].data;
        let mut annex_decoder = H264Decoder::open(&params).unwrap();
        let mut want = annex_decoder
            .push(&Packet::video(annex.clone(), 0, 1, 30, true))
            .unwrap();
        want.extend(annex_decoder.drain().unwrap());
        assert_eq!(want.len(), 1);
        for size in [1u8, 2] {
            let prefixed = length_prefix(annex, size);
            let mut sized = params.clone();
            sized.nal_length_size = size;
            let mut decoder = H264Decoder::open(&sized).unwrap();
            let mut got = decoder
                .push(&Packet::video(prefixed, 0, 1, 30, true))
                .unwrap();
            got.extend(decoder.drain().unwrap());
            assert_eq!(got.len(), 1, "length size {size}");
            assert_eq!(got[0].picture.y(), want[0].picture.y());
            assert_eq!(got[0].picture.u(), want[0].picture.u());
            assert_eq!(got[0].picture.v(), want[0].picture.v());
        }
    }

    fn length_prefix(annex_b: &[u8], length_size: u8) -> Vec<u8> {
        let mut payloads = Vec::new();
        let mut i = 0;
        while i + 3 < annex_b.len() {
            if annex_b[i] == 0 && annex_b[i + 1] == 0 && annex_b[i + 2] == 1 {
                let start = i + 3;
                let mut j = start;
                while j + 3 < annex_b.len()
                    && !(annex_b[j] == 0 && annex_b[j + 1] == 0 && annex_b[j + 2] == 1)
                {
                    j += 1;
                }
                let end = if j + 3 < annex_b.len() {
                    if j > start && annex_b[j - 1] == 0 {
                        j - 1
                    } else {
                        j
                    }
                } else {
                    annex_b.len()
                };
                payloads.push(&annex_b[start..end]);
                i = start;
            } else {
                i += 1;
            }
        }
        let mut out = Vec::new();
        for payload in payloads {
            assert!(
                payload.len() < 1usize << (8 * usize::from(length_size)),
                "nal does not fit in a {length_size}-byte length"
            );
            for shift in (0..length_size).rev() {
                out.push((payload.len() >> (8 * usize::from(shift))) as u8);
            }
            out.extend_from_slice(payload);
        }
        out
    }

    fn access_units(data: &[u8]) -> Vec<Vec<u8>> {
        let mut starts = Vec::new();
        let mut i = 0;
        while i + 3 < data.len() {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                let header = if i > 0 && data[i - 1] == 0 { i - 1 } else { i };
                starts.push((header, i + 3));
                i += 3;
            } else {
                i += 1;
            }
        }
        let mut units = Vec::new();
        let mut current = Vec::new();
        let mut saw_vcl = false;
        for (n, &(header, body)) in starts.iter().enumerate() {
            let end = starts
                .get(n + 1)
                .map(|(next, _)| *next)
                .unwrap_or(data.len());
            let kind = data[body] & 31;
            let vcl = kind == 1 || kind == 5;
            // A slice whose first macroblock is 0 (`ue(v)` 0 is a single 1
            // bit) begins a new picture; later slices join this one.
            let first_slice = data.get(body + 1).is_some_and(|byte| byte & 0x80 != 0);
            if (kind == 9 || (vcl && saw_vcl && first_slice)) && !current.is_empty() {
                units.push(std::mem::take(&mut current));
                saw_vcl = false;
            }
            current.extend_from_slice(&data[header..end]);
            saw_vcl |= vcl;
        }
        if !current.is_empty() {
            units.push(current);
        }
        units
    }

    #[test]
    fn hostile_framing_is_rejected_and_the_decoder_stays_usable() {
        let good = idr_bytes();
        let mut huge = vec![0x00, 0x80, 0x00, 0x01];
        huge.push(0x67);
        let mut cut = good.clone();
        cut.truncate(cut.len() / 2);
        let cases = [
            (4u8, Vec::new()),
            (4, vec![0, 0, 1, 0x80]),
            (4, vec![0, 0, 1, 0x02]),
            // An IDR slice with nothing in it. (A unit of type 13 stood
            // here while that type was refused; it is skipped now, which
            // `a_unit_of_only_skipped_types_shows_nothing_and_changes_nothing`
            // checks.)
            (4, vec![0, 0, 1, 0x05]),
            (4, huge),
            (4, vec![0, 0, 0, 10, 0x67]),
            (0, cut),
            (0, vec![1]),
        ];
        for (length_size, data) in cases {
            rejects_then_decodes(length_size, data, &good);
        }
        let mut broken = CodecParams::video(CodecId::H264, 16, 16);
        broken.extra = vec![1, 0, 0, 0, 0];
        assert!(matches!(
            H264Decoder::open(&broken),
            Err(CodecError::Malformed { what: "avcC", .. })
        ));
    }

    #[test]
    fn hostile_parameter_sets_are_rejected() {
        let good = idr_bytes();
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        let interlaced = decoder
            .push(&Packet::video(
                sps_packet(66, SpsTail::Interlaced),
                0,
                1,
                30,
                false,
            ))
            .unwrap_err();
        assert!(
            matches!(
                interlaced,
                CodecError::Malformed {
                    what: "direct 8x8 inference",
                    ..
                }
            ),
            "{interlaced:?}"
        );
        assert_eq!(luma_of(&mut decoder, &good), reference_luma(&good));
        let cases = [
            (
                sps_packet(100, SpsTail::Deep),
                CodecError::Unsupported { what: "bit depth" },
            ),
            (
                sps_packet(66, SpsTail::Wide),
                CodecError::Limit {
                    what: "picture size",
                },
            ),
            (
                sps_packet(66, SpsTail::Refs),
                CodecError::Limit {
                    what: "reference frames",
                },
            ),
        ];
        for (data, want) in cases {
            let mut params = CodecParams::video(CodecId::H264, 16, 16);
            params.nal_length_size = 0;
            let mut decoder = H264Decoder::open(&params).unwrap();
            let err = decoder
                .push(&Packet::video(data, 0, 1, 30, false))
                .unwrap_err();
            assert_eq!(err, want);
            assert_eq!(luma_of(&mut decoder, &good), reference_luma(&good));
        }
    }

    #[test]
    fn random_packets_fail_closed() {
        let good = idr_bytes();
        let want = reference_luma(&good);
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut state = 0xA5A5_1357u32;
        let mut failures = 0u32;
        for _ in 0..64 {
            let mut decoder = H264Decoder::open(&params).unwrap();
            let len = usize::try_from(next_u32(&mut state) % 48).unwrap_or(1) + 1;
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                data.push(u8::try_from(next_u32(&mut state) & 0xFF).unwrap_or(0));
            }
            if decoder.push(&Packet::video(data, 0, 1, 30, false)).is_err() {
                failures += 1;
            }
            assert_eq!(luma_of(&mut decoder, &good), want);
        }
        assert!(failures > 50, "{failures}");
    }

    #[test]
    fn a_cavlc_reference_index_past_the_list_is_rejected() {
        let sets = TinySets {
            weighted: true,
            ..TinySets::default()
        };
        let mut decoder = tiny_decoder(&sets);
        // Three active references, the first with a weight of its own, and
        // a P_L0_16x16 macroblock that names reference 40.
        let mut bits = tiny_head(&sets, 5, 1, 0);
        bits.bit(true);
        bits.ue(2);
        bits.bit(false);
        bits.ue(0);
        bits.ue(0);
        for index in 0..3 {
            bits.bit(index == 0);
            if index == 0 {
                bits.se(3);
                bits.se(0);
            }
            bits.bit(false);
        }
        tiny_tail(&mut bits, true, false);
        bits.ue(0);
        bits.ue(0);
        bits.ue(40);
        bits.se(0);
        bits.se(0);
        bits.ue(0);
        bits.bit(true);
        let err = decoder
            .push(&tiny_packet(1, 1, &bits.finish()))
            .unwrap_err();
        assert!(
            matches!(
                err,
                CodecError::Malformed {
                    what: "ref idx",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_reference_of_another_chroma_format_is_not_predicted_from() {
        let mut decoder = tiny_decoder(&TinySets::default());
        // The same size in 4:4:4 as three colour planes, with no IDR picture
        // in between, so the 4:2:0 picture is still a reference. Each plane
        // is a slice of one skipped macroblock; the second plane's swaps in
        // the reference's quarter-size chroma for its luma.
        let planes = TinySets {
            profile: 244,
            separate: true,
            ..TinySets::default()
        };
        let mut unit = tiny_sets(&planes);
        for plane in 0..3 {
            let mut bits = Pack::new();
            bits.ue(0);
            bits.ue(5);
            bits.ue(0);
            bits.u(2, plane);
            bits.u(4, 1);
            bits.bit(false);
            bits.bit(false);
            tiny_tail(&mut bits, true, false);
            bits.ue(1);
            bits.bit(true);
            unit.extend(crate::nal::annex_b_nal(1, 1, &bits.finish()));
        }
        let err = decoder
            .push(&Packet::video(unit, 1, 1, 30, false))
            .unwrap_err();
        assert!(
            matches!(
                err,
                CodecError::Malformed {
                    what: "ref idx",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn colour_planes_that_start_with_a_chroma_plane_do_not_predict_from_another_chroma_format() {
        let mut decoder = tiny_decoder(&TinySets::default());
        // As above, with the planes in another order: the first swaps the
        // 4:2:0 reference's chroma into its luma before the lists are made.
        let planes = TinySets {
            profile: 244,
            separate: true,
            ..TinySets::default()
        };
        let mut unit = tiny_sets(&planes);
        for plane in [1, 2, 0] {
            let mut bits = Pack::new();
            bits.ue(0);
            bits.ue(5);
            bits.ue(0);
            bits.u(2, plane);
            bits.u(4, 1);
            bits.bit(false);
            bits.bit(false);
            tiny_tail(&mut bits, true, false);
            bits.ue(1);
            bits.bit(true);
            unit.extend(crate::nal::annex_b_nal(1, 1, &bits.finish()));
        }
        let err = decoder
            .push(&Packet::video(unit, 1, 1, 30, false))
            .unwrap_err();
        assert!(
            matches!(
                err,
                CodecError::Malformed {
                    what: "ref idx",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_sequence_parameter_set_replaced_within_a_picture_is_rejected() {
        let sets = TinySets {
            mbs_wide: 2,
            ..TinySets::default()
        };
        // An IDR slice of flat I_16x16 macroblocks from `first`, of a
        // frame or a top field.
        fn slice(first: u32, mbs: u32, full_chroma: bool, field: bool) -> Vec<u8> {
            let mut bits = Pack::new();
            bits.ue(first);
            bits.ue(7);
            bits.ue(0);
            bits.u(4, 0);
            if field {
                bits.bit(true);
                bits.bit(false);
            }
            bits.ue(0);
            bits.bit(false);
            bits.bit(false);
            bits.se(0);
            bits.ue(1);
            for _ in 0..mbs {
                bits.ue(3);
                if !full_chroma {
                    bits.ue(0);
                }
                bits.se(0);
                // An empty DC block of luma, and of each chroma plane that
                // codes like luma.
                let planes = if full_chroma { 3 } else { 1 };
                for _ in 0..planes {
                    bits.bit(true);
                }
            }
            bits.bit(true);
            crate::nal::annex_b_nal(3, 5, &bits.finish())
        }
        // The second slice goes on in 4:4:4, then as a field of a picture
        // twice as tall, which is as tall as the frame.
        let full = TinySets {
            profile: 244,
            mbs_wide: 2,
            ..TinySets::default()
        };
        let fields = TinySets {
            mbs_wide: 2,
            mbaff: true,
            ..TinySets::default()
        };
        for (replaced, full_chroma, field) in [(full, true, false), (fields, false, true)] {
            let mut params = CodecParams::video(CodecId::H264, 32, 16);
            params.nal_length_size = 0;
            let mut decoder = H264Decoder::open(&params).unwrap();
            let mut unit = tiny_sets(&sets);
            unit.extend(slice(0, 1, false, false));
            unit.extend(tiny_sets(&replaced));
            unit.extend(slice(1, 1, full_chroma, field));
            let err = decoder
                .push(&Packet::video(unit, 0, 1, 30, true))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    CodecError::Malformed {
                        what: "picture layout",
                        ..
                    }
                ),
                "{err:?}"
            );
        }
    }

    #[test]
    fn a_long_run_of_sei_payloads_is_read_in_linear_time() {
        let sets = TinySets {
            refs: 1,
            ..TinySets::default()
        };
        let mut decoder = tiny_decoder(&sets);
        // Empty payloads of type 0, two bytes each, then the stop bit.
        let mut sei = vec![0u8; 2 * 200_000];
        sei.push(0x80);
        let mut unit = crate::nal::annex_b_nal(0, 6, &sei);
        unit.extend(tiny_p(&sets, 1, 0, |bits| bits.ue(1)).data.iter());
        let started = std::time::Instant::now();
        decoder.push(&Packet::video(unit, 1, 1, 30, false)).unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "the unit took {elapsed:?}"
        );
    }

    #[test]
    fn a_reorder_depth_past_the_buffer_does_not_hold_every_picture() {
        // A VUI whose bitstream restriction asks for 1000 reorder frames.
        let sets = TinySets {
            refs: 1,
            vui: Some(|bits| {
                for _ in 0..8 {
                    bits.bit(false);
                }
                bits.bit(true);
                bits.bit(true);
                bits.ue(0);
                bits.ue(0);
                bits.ue(16);
                bits.ue(16);
                bits.ue(1000);
                bits.ue(1000);
            }),
            ..TinySets::default()
        };
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        let mut shown = decoder
            .push(&Packet::video(tiny_idr(&sets), 0, 1, 30, true))
            .unwrap()
            .len();
        let pushed = 41;
        for n in 1..pushed {
            let packet = tiny_p(&sets, n % 16, 0, |bits| bits.ue(1));
            shown += decoder.push(&packet).unwrap().len();
        }
        let held = pushed as usize - shown;
        assert!(held <= 16, "{held} pictures are held for reordering");
        assert_eq!(decoder.drain().unwrap().len(), held);
        // The levels hold five pictures of the largest size, not sixteen.
        for (mbs, waiting) in [((372, 374), 5), ((256, 135), 16)] {
            let mut sps = type1_sps(&[], 0, 0);
            (sps.mb_width, sps.mb_height) = mbs;
            (sps.width, sps.height) = (mbs.0 as u32 * 16, mbs.1 as u32 * 16);
            sps.max_reorder = 16;
            let frame = super::new_frame::<u8>(
                &sps,
                &p_header(1, 1, Vec::new()),
                (0, false),
                &Packet::video(vec![1], 0, 1, 30, false),
                (false, false),
                None,
            )
            .unwrap();
            assert_eq!(frame.reorder, waiting);
        }
    }

    #[test]
    fn motion_vectors_at_both_ends_of_the_range_are_deblocked() {
        let sets = TinySets {
            mbs_wide: 2,
            ..TinySets::default()
        };
        let mut decoder = tiny_decoder(&sets);
        // Two P_L0_16x16 macroblocks: the first vector is 32767 across, and
        // the second, predicted from it, −32768.
        let mut bits = tiny_head(&sets, 5, 1, 0);
        bits.bit(false);
        bits.bit(false);
        tiny_tail(&mut bits, true, true);
        for mvd in [32_767, -65_535] {
            bits.ue(0);
            bits.ue(0);
            bits.se(mvd);
            bits.se(0);
            bits.ue(0);
        }
        bits.bit(true);
        decoder.push(&tiny_packet(1, 1, &bits.finish())).unwrap();
    }

    #[test]
    fn a_motion_vector_difference_at_the_end_of_the_range_is_clipped() {
        let sets = TinySets {
            mbs_wide: 2,
            ..TinySets::default()
        };
        let mut decoder = tiny_decoder(&sets);
        // The second macroblock's predictor is the first one's vector, 4.
        let packet = tiny_p(&sets, 1, 0, |bits| {
            for mvd in [4, i32::MAX] {
                bits.ue(0);
                bits.ue(0);
                bits.se(mvd);
                bits.se(0);
                bits.ue(0);
            }
        });
        decoder.push(&packet).unwrap();
    }

    #[test]
    fn a_macroblock_qp_delta_at_the_end_of_the_range_wraps() {
        let sets = TinySets::default();
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        // The IDR picture's I_16x16 macroblock has `mb_qp_delta` 2^31 − 1.
        let mut bits = tiny_head(&sets, 7, 0, 0);
        bits.bit(false);
        bits.bit(false);
        bits.se(0);
        bits.ue(1);
        bits.ue(3);
        bits.ue(0);
        bits.se(i32::MAX);
        bits.bit(true);
        bits.bit(true);
        let mut unit = tiny_sets(&sets);
        unit.extend(crate::nal::annex_b_nal(3, 5, &bits.finish()));
        decoder.push(&Packet::video(unit, 0, 1, 30, true)).unwrap();
    }

    #[test]
    fn slices_of_one_picture_that_disagree_on_being_a_reference_are_rejected() {
        let sets = TinySets {
            refs: 1,
            mbs_wide: 2,
            ..TinySets::default()
        };
        let mut decoder = tiny_decoder(&sets);
        // One skipped macroblock in each slice. The first slice is of a
        // reference picture and the second says it is not.
        let mut unit = tiny_p(&sets, 1, 0, |bits| bits.ue(1)).data.to_vec();
        let mut bits = Pack::new();
        bits.ue(1);
        bits.ue(5);
        bits.ue(0);
        bits.u(4, 1);
        bits.bit(false);
        bits.bit(false);
        tiny_tail(&mut bits, false, false);
        bits.ue(1);
        bits.bit(true);
        unit.extend(crate::nal::annex_b_nal(0, 1, &bits.finish()));
        let refused = decoder.push(&Packet::video(unit, 1, 1, 30, false));
        // A B picture whose spatial direct prediction reads the second
        // slice's macroblock as one of a reference picture.
        let mut bits = tiny_head(&sets, 6, 2, 0);
        bits.bit(true);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        tiny_tail(&mut bits, false, false);
        bits.ue(2);
        bits.bit(true);
        let _ = decoder.push(&tiny_packet(0, 2, &bits.finish()));
        assert!(
            matches!(
                refused,
                Err(CodecError::Malformed {
                    what: "nal_ref_idc",
                    ..
                })
            ),
            "{refused:?}"
        );
    }

    /// A P picture of one I_PCM macroblock whose samples are all `value`,
    /// with `pic_order_cnt_lsb` `order`. `reset` marks it with
    /// `memory_management_control_operation` 5, else by the sliding window.
    fn tiny_pcm_p(sets: &TinySets, frame_num: u32, order: i32, value: u8, reset: bool) -> Packet {
        let mut bits = tiny_head(sets, 5, frame_num, order);
        bits.bit(false);
        bits.bit(false);
        if reset {
            bits.bit(true);
            bits.ue(5);
            bits.ue(0);
            tiny_tail(&mut bits, false, false);
        } else {
            tiny_tail(&mut bits, true, false);
        }
        bits.ue(0);
        bits.ue(30);
        while bits.n != 0 {
            bits.bit(false);
        }
        for _ in 0..384 {
            bits.u(8, u32::from(value));
        }
        bits.bit(true);
        tiny_packet(1, i64::from(value), &bits.finish())
    }

    #[test]
    fn pictures_after_a_memory_reset_count_their_order_from_it() {
        // Clause 8.2.1: after operation 5 the picture's order count is
        // reduced by itself, to 0, so the picture after it, at count 50,
        // is shown after the one at 100 that reset. FFmpeg shows them in
        // this order too.
        let sets = TinySets {
            order_type: 0,
            ..TinySets::default()
        };
        let mut decoder = tiny_decoder(&sets);
        let packets = [
            tiny_pcm_p(&sets, 1, 100, 10, true),
            tiny_pcm_p(&sets, 1, 50, 20, false),
            tiny_pcm_p(&sets, 2, 60, 30, false),
        ];
        let mut shown = Vec::new();
        for packet in &packets {
            shown.extend(decoder.push(packet).unwrap());
        }
        shown.extend(decoder.drain().unwrap());
        let firsts: Vec<u8> = shown.iter().map(|frame| frame.picture.y()[0]).collect();
        assert_eq!(firsts, vec![128, 10, 20, 30]);
    }

    #[test]
    fn weights_outside_their_range_are_rejected() {
        let sets = TinySets {
            weighted: true,
            ..TinySets::default()
        };
        // A denominator of 2^31, then a luma weight of 2^31 − 1.
        let cases: [(u32, i32, &str); 2] = [(1 << 31, 1, "weight denom"), (0, i32::MAX, "weight")];
        for (denom, weight, what) in cases {
            let mut decoder = tiny_decoder(&sets);
            let mut bits = tiny_head(&sets, 5, 1, 0);
            bits.bit(false);
            bits.bit(false);
            bits.ue(denom);
            bits.ue(0);
            bits.bit(true);
            bits.se(weight);
            bits.se(0);
            bits.bit(false);
            tiny_tail(&mut bits, true, false);
            bits.ue(0);
            bits.ue(0);
            bits.se(0);
            bits.se(0);
            bits.ue(0);
            bits.bit(true);
            let err = decoder
                .push(&tiny_packet(1, 1, &bits.finish()))
                .unwrap_err();
            assert!(
                matches!(err, CodecError::Malformed { what: found, .. } if found == what),
                "{what}: {err:?}"
            );
        }
    }

    #[test]
    fn slice_header_deltas_at_the_end_of_the_range_are_rejected() {
        let sets = TinySets::default();
        // `slice_qp_delta`, `slice_qs_delta` of an SP slice, then
        // `slice_alpha_c0_offset_div2`.
        let cases: [(u32, i32, i32, i32, &str); 3] = [
            (5, i32::MAX, 0, 0, "slice qp"),
            (3, 0, i32::MAX, 0, "slice qs"),
            (5, 0, 0, 1 << 30, "deblock offset"),
        ];
        for (kind, qp, qs, alpha, what) in cases {
            let mut decoder = tiny_decoder(&sets);
            let mut bits = tiny_head(&sets, kind, 1, 0);
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            bits.se(qp);
            if kind == 3 {
                bits.bit(false);
                bits.se(qs);
            }
            bits.ue(0);
            bits.se(alpha);
            bits.se(0);
            bits.ue(1);
            bits.bit(true);
            let err = decoder
                .push(&tiny_packet(1, 1, &bits.finish()))
                .unwrap_err();
            assert!(
                matches!(err, CodecError::Malformed { what: found, .. } if found == what),
                "{what}: {err:?}"
            );
        }
    }

    #[test]
    fn parameter_set_fields_at_the_end_of_the_range_are_rejected() {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        // `log2_max_frame_num_minus4` of 2^32 − 2.
        let mut bits = Pack::new();
        bits.u(8, 66);
        bits.u(8, 0);
        bits.u(8, 30);
        bits.ue(0);
        bits.ue(u32::MAX - 1);
        bits.bit(true);
        let sps = crate::nal::annex_b_nal(3, 7, &bits.finish());
        let mut decoder = H264Decoder::open(&params).unwrap();
        let err = decoder
            .push(&Packet::video(sps, 0, 1, 30, false))
            .unwrap_err();
        assert!(
            matches!(
                err,
                CodecError::Malformed {
                    what: "log2_max_frame_num",
                    ..
                }
            ),
            "{err:?}"
        );
        // `chroma_qp_index_offset` of 2^31 − 1.
        let sets = TinySets {
            chroma_qp_offset: i32::MAX,
            ..TinySets::default()
        };
        let mut decoder = H264Decoder::open(&params).unwrap();
        let err = decoder
            .push(&Packet::video(tiny_idr(&sets), 0, 1, 30, true))
            .unwrap_err();
        assert!(
            matches!(
                err,
                CodecError::Malformed {
                    what: "chroma qp offset",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn b_pictures_between_order_counts_at_both_ends_of_the_range_are_predicted() {
        // Order count type 1 with no cycle: each picture's count is its
        // `delta_pic_order_cnt[0]`. Implicit weights and temporal direct
        // prediction both measure the distances between the counts.
        let sets = TinySets {
            refs: 2,
            order_type: 1,
            bipred: 2,
            ..TinySets::default()
        };
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        let mut unit = tiny_sets(&sets);
        unit.extend(tiny_idr_slice(&sets, -i32::MAX));
        let mut shown = decoder
            .push(&Packet::video(unit, 0, 1, 30, true))
            .unwrap()
            .len();
        shown += decoder
            .push(&tiny_p(&sets, 1, i32::MAX, |bits| bits.ue(1)))
            .unwrap()
            .len();
        // Two B pictures between them, one skipped macroblock each: the
        // first with spatial direct prediction, the second temporal.
        for (spatial, order) in [(true, 0), (false, 1)] {
            let mut bits = tiny_head(&sets, 6, 2, order);
            bits.bit(spatial);
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            tiny_tail(&mut bits, false, false);
            bits.ue(1);
            bits.bit(true);
            let packet = tiny_packet(0, 2 + i64::from(order), &bits.finish());
            shown += decoder.push(&packet).unwrap().len();
        }
        assert_eq!(shown + decoder.drain().unwrap().len(), 4);
    }

    #[test]
    fn a_reference_decoded_without_8x8_inference_is_co_located_like_one_with_it() {
        // The P picture's set has no 8×8 inference and the B picture's has.
        // The B picture's second macroblock, skipped, takes its left
        // neighbour's vector unless the P picture's co-located motion is
        // near zero, which it is: the vector is then zero.
        let decode = |inference: bool| {
            let sets = TinySets {
                refs: 2,
                mbs_wide: 2,
                order_type: 1,
                ..TinySets::default()
            };
            // An IDR picture at QP 51 whose left macroblock is 14 lighter.
            let mut bits = tiny_head(&sets, 7, 0, 0);
            bits.bit(false);
            bits.bit(false);
            bits.se(25);
            bits.ue(1);
            for darker in [false, true] {
                bits.ue(3);
                bits.ue(0);
                bits.se(0);
                // One DC level of ±1.
                bits.u(2, 1);
                bits.bit(darker);
                bits.bit(true);
            }
            bits.bit(true);
            let mut unit = tiny_sets(&sets);
            unit.extend(crate::nal::annex_b_nal(3, 5, &bits.finish()));
            let mut params = CodecParams::video(CodecId::H264, 32, 16);
            params.nal_length_size = 0;
            let mut decoder = H264Decoder::open(&params).unwrap();
            let mut shown = decoder.push(&Packet::video(unit, 0, 1, 30, true)).unwrap();
            let before = TinySets { inference, ..sets };
            let mut unit = tiny_sets(&before);
            unit.extend(tiny_p(&before, 1, 4, |bits| bits.ue(2)).data.iter());
            shown.extend(decoder.push(&Packet::video(unit, 1, 1, 30, false)).unwrap());
            // B_L0_16x16 eight samples to the left, then a skipped one.
            let mut bits = tiny_head(&sets, 6, 2, 2);
            bits.bit(true);
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            tiny_tail(&mut bits, false, false);
            bits.ue(0);
            bits.ue(1);
            bits.se(-32);
            bits.se(0);
            bits.ue(0);
            bits.ue(1);
            bits.bit(true);
            let mut unit = tiny_sets(&sets);
            unit.extend(crate::nal::annex_b_nal(0, 1, &bits.finish()));
            shown.extend(decoder.push(&Packet::video(unit, 2, 1, 30, false)).unwrap());
            shown.extend(decoder.drain().unwrap());
            shown
                .iter()
                .map(|out| out.picture.y().to_vec())
                .collect::<Vec<_>>()
        };
        let pictures = decode(true);
        assert_eq!(pictures.len(), 3);
        // The skipped macroblock copies the reference where it is.
        let row = &pictures[1][..32];
        assert!(row[..16].iter().all(|&y| y == row[0]), "{row:?}");
        assert!(row[16..].iter().all(|&y| y == row[16]), "{row:?}");
        assert_ne!(row[0], row[16], "{row:?}");
        assert_eq!(decode(false), pictures);
    }

    #[test]
    fn an_order_count_that_cycles_past_the_range_is_rejected() {
        // Order count type 0 with 16-bit `pic_order_cnt_lsb`. Going from
        // 32768 back to 0 adds 65536 to the count each time.
        let sets = TinySets {
            refs: 1,
            order_type: 0,
            ..TinySets::default()
        };
        let mut decoder = tiny_decoder(&sets);
        let mut failed = None;
        for n in 1..70_000u32 {
            let lsb = if n % 2 == 1 { 32_768 } else { 0 };
            let packet = tiny_p(&sets, n % 16, lsb, |bits| bits.ue(1));
            if let Err(err) = decoder.push(&packet) {
                failed = Some((n, err));
                break;
            }
        }
        let Some((n, err)) = failed else {
            panic!("the order count never left the range");
        };
        assert!(n > 65_000, "{n}");
        assert!(
            matches!(
                err,
                CodecError::Malformed {
                    what: "picture order count",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_failed_push_keeps_the_pictures_an_earlier_error_held_back() {
        let sets = TinySets::default();
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap().with_rows_inline();
        // Four references keep every picture back until the drain. The third
        // picture's macroblock type is past the table, which is found when
        // its rows are decoded and returned with the pictures before it.
        decoder
            .push(&Packet::video(tiny_idr(&sets), 0, 1, 30, true))
            .unwrap();
        decoder
            .push(&tiny_p(&sets, 1, 0, |bits| bits.ue(1)))
            .unwrap();
        decoder
            .push(&tiny_p(&sets, 2, 0, |bits| {
                bits.ue(0);
                bits.ue(40);
            }))
            .unwrap();
        assert!(decoder.drain().is_err());
        // A unit that fails before it decodes anything, at its slice type.
        let mut bits = tiny_head(&sets, 10, 3, 0);
        bits.bit(true);
        assert!(decoder.push(&tiny_packet(1, 3, &bits.finish())).is_err());
        assert_eq!(decoder.drain().unwrap().len(), 2);
    }

    /// Thirty minutes of deterministic garbage and one-bit flips of a real
    /// access unit. `cargo test -p cutlass-h264 --release --lib -- --ignored
    /// thirty_minute_decoder_campaign --nocapture` records the run.
    #[test]
    #[ignore]
    fn thirty_minute_decoder_campaign() {
        let good = idr_bytes();
        let want = reference_luma(&good);
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        let started = std::time::Instant::now();
        let mut state = 0xC0FF_EE01u32;
        let mut packets = 0u64;
        let mut failures = 0u64;
        while started.elapsed() < std::time::Duration::from_secs(30 * 60) {
            let data = if packets.is_multiple_of(2) {
                let len = usize::try_from(next_u32(&mut state) % 256).unwrap_or(1) + 1;
                let mut raw = Vec::with_capacity(len);
                for _ in 0..len {
                    raw.push(u8::try_from(next_u32(&mut state) & 0xFF).unwrap_or(0));
                }
                raw
            } else {
                let mut raw = good.clone();
                let at = usize::try_from(next_u32(&mut state)).unwrap_or(0) % raw.len();
                let bit = u8::try_from(next_u32(&mut state) % 8).unwrap_or(0);
                raw[at] ^= 1u8 << bit;
                raw
            };
            match decoder.push(&Packet::video(data, 0, 1, 30, false)) {
                Err(_) => failures += 1,
                Ok(frames) => {
                    for frame in &frames {
                        let w = u64::from(frame.picture.width());
                        let h = u64::from(frame.picture.height());
                        let pixels = w.saturating_mul(h);
                        let edge = u64::from(crate::set::max_coded_edge());
                        let mbs = u64::from(crate::set::max_coded_mbs());
                        assert!(w <= edge && h <= edge && pixels <= mbs.saturating_mul(256));
                        assert_eq!(
                            frame.picture.y().len(),
                            usize::try_from(pixels).unwrap_or(0)
                        );
                        let chroma = usize::try_from((w / 2).saturating_mul(h / 2)).unwrap_or(0);
                        assert_eq!(frame.picture.u().len(), chroma);
                        assert_eq!(frame.picture.v().len(), chroma);
                    }
                }
            }
            packets += 1;
            if packets.is_multiple_of(2_000) {
                decoder.reset();
                assert_eq!(luma_of(&mut decoder, &good), want);
            }
        }
        decoder.reset();
        assert_eq!(luma_of(&mut decoder, &good), want);
        eprintln!("h264 decoder campaign packets={packets} failures={failures}");
        assert!(packets > 1_000, "{packets}");
    }

    /// Release High decode of 1280×720. `cargo test -p cutlass-h264 --release
    /// --lib -- --ignored high_720p_decode_meets_the_release_gates --nocapture`
    /// records frames per second and the resident growth.
    #[test]
    #[ignore]
    fn high_720p_decode_meets_the_release_gates() {
        let Some(ffmpeg) = ffmpeg_bin() else {
            eprintln!("720p gate not run: ffmpeg is absent");
            return;
        };
        let dir = std::env::temp_dir().join("cutlass-h264-720p");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("high.h264");
        let made = Command::new(&ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=1280x720:rate=30",
                "-frames:v",
                "30",
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-x264-params",
                "cabac=1:bframes=2",
                "-f",
                "h264",
            ])
            .arg(&path)
            .output()
            .unwrap();
        assert!(made.status.success(), "ffmpeg did not make the 720p stream");
        let bytes = std::fs::read(&path).unwrap();
        let units = access_units(&bytes);
        assert!(units.len() >= 30, "access units {}", units.len());
        let mut params = CodecParams::video(CodecId::H264, 1280, 720);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        let baseline = resident_kib();
        let started = std::time::Instant::now();
        let mut pictures = 0usize;
        let mut peak = baseline;
        for (index, unit) in units.iter().enumerate() {
            let out = decoder
                .push(&Packet::video(
                    unit.clone(),
                    i64::try_from(index).unwrap_or(0),
                    1,
                    30,
                    false,
                ))
                .unwrap();
            pictures += out.len();
            peak = peak.max(resident_kib());
        }
        pictures += decoder.drain().unwrap().len();
        peak = peak.max(resident_kib());
        let elapsed = started.elapsed().as_secs_f64();
        let extra_kib = peak.saturating_sub(baseline);
        eprintln!("720p pictures={pictures} seconds={elapsed:.2} extra_kib={extra_kib}");
        assert_eq!(pictures, 30, "{pictures}");
        assert!(
            elapsed <= 1.0,
            "720p decode {pictures} pictures in {elapsed:.2}s"
        );
        assert!(extra_kib <= 64 * 1024, "720p decode grew {extra_kib} KiB");
    }

    fn rejects_then_decodes(length_size: u8, data: Vec<u8>, good: &[u8]) {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = length_size;
        let mut decoder = H264Decoder::open(&params).unwrap();
        assert!(decoder.push(&Packet::video(data, 0, 1, 30, false)).is_err());
        assert_eq!(luma_of(&mut decoder, good), reference_luma(good));
    }

    fn reference_luma(good: &[u8]) -> Vec<u8> {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        luma_of(&mut decoder, good)
    }

    fn luma_of(decoder: &mut H264Decoder, data: &[u8]) -> Vec<u8> {
        let mut frames = decoder
            .push(&Packet::video(data.to_vec(), 0, 1, 30, true))
            .unwrap();
        frames.extend(decoder.drain().unwrap());
        frames
            .iter()
            .find(|frame| frame.picture.width() == 16)
            .expect("idr")
            .picture
            .y()
            .to_vec()
    }

    /// The encoder's 16×16 sequence parameter set with a VUI that names
    /// the sample range and, with `colour`, the primaries, transfer and
    /// matrix codes. `cut` leaves the set off inside the colour codes.
    fn tagged_sps(full_range: bool, colour: Option<(u32, u32, u32)>, cut: bool) -> Vec<u8> {
        let mut bits = Pack::new();
        bits.u(8, 100);
        bits.u(8, 0);
        bits.u(8, 31);
        bits.ue(0);
        bits.ue(1);
        bits.ue(0);
        bits.ue(0);
        bits.bit(false);
        bits.bit(false);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.ue(2);
        bits.bit(false);
        bits.ue(0);
        bits.ue(0);
        bits.bit(true);
        bits.bit(true);
        bits.bit(false);
        // The VUI: no aspect ratio, no overscan, then the signal type.
        bits.bit(true);
        bits.bit(false);
        bits.bit(false);
        bits.bit(true);
        bits.u(3, 5);
        bits.bit(full_range);
        bits.bit(colour.is_some());
        if let Some((primaries, transfer, matrix)) = colour {
            bits.u(8, primaries);
            bits.u(8, transfer);
            if cut {
                return crate::nal::annex_b_nal(3, 7, &bits.finish());
            }
            bits.u(8, matrix);
        }
        // No chroma location, timing or HRD; the encoder's restrictions.
        for _ in 0..5 {
            bits.bit(false);
        }
        bits.bit(true);
        bits.bit(true);
        bits.ue(0);
        bits.ue(0);
        bits.ue(16);
        bits.ue(16);
        bits.ue(1);
        bits.ue(2);
        bits.bit(true);
        crate::nal::annex_b_nal(3, 7, &bits.finish())
    }

    /// [`idr_bytes`] with its sequence parameter set replaced by `sps`.
    fn idr_with_sps(sps: &[u8]) -> Vec<u8> {
        let mut out = sps.to_vec();
        for nal in crate::nal::access_unit(&idr_bytes(), 0).unwrap() {
            if nal.kind != 7 {
                out.extend(crate::nal::annex_b_nal(nal.ref_idc, nal.kind, &nal.rbsp));
            }
        }
        out
    }

    /// The one picture of `data` from the opener the engine uses.
    fn engine_picture(data: &[u8]) -> cutlass_decode::PictureOutput {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut factory = DecodeFactory::new();
        register_decoders(&mut factory);
        let mut decoder = factory.open(&params).unwrap();
        let mut out = decoder
            .push(&Packet::video(data.to_vec(), 0, 1, 30, true))
            .unwrap();
        out.extend(decoder.drain().unwrap());
        assert_eq!(out.len(), 1);
        match out.remove(0) {
            Output::Picture(picture) => picture,
            Output::Audio(_) => panic!("audio"),
        }
    }

    #[test]
    fn the_engine_picture_names_the_range_and_matrix_of_the_vui() {
        use cutlass_decode::{ColorMatrix, ColorPrimaries, ColorRange, Transfer};
        let plain = engine_picture(&idr_bytes());
        // (full range, codes) and what the picture then says: range,
        // primaries, transfer, matrix and the matrix code.
        let cases = [
            (
                (true, Some((1, 1, 1))),
                ColorRange::Full,
                ColorPrimaries::Bt709,
                Transfer::Bt709,
                (ColorMatrix::Bt709, 1),
            ),
            (
                (false, Some((1, 1, 1))),
                ColorRange::Limited,
                ColorPrimaries::Bt709,
                Transfer::Bt709,
                (ColorMatrix::Bt709, 1),
            ),
            (
                (false, Some((6, 6, 6))),
                ColorRange::Limited,
                ColorPrimaries::Bt601,
                // SMPTE 170M has BT.709's curve, and is given its name.
                Transfer::Bt709,
                (ColorMatrix::Bt601, 6),
            ),
            (
                (true, Some((5, 6, 5))),
                ColorRange::Full,
                ColorPrimaries::Bt601,
                // SMPTE 170M has BT.709's curve, and is given its name.
                Transfer::Bt709,
                (ColorMatrix::Bt601, 6),
            ),
            (
                (false, Some((9, 16, 9))),
                ColorRange::Limited,
                ColorPrimaries::Bt2020,
                Transfer::Pq,
                (ColorMatrix::Bt2020, 9),
            ),
            (
                (true, Some((1, 13, 0))),
                ColorRange::Full,
                ColorPrimaries::Bt709,
                Transfer::Srgb,
                (ColorMatrix::Identity, 0),
            ),
            (
                (true, None),
                ColorRange::Full,
                ColorPrimaries::Unspecified,
                Transfer::Unspecified,
                (ColorMatrix::Unspecified, 2),
            ),
        ];
        for ((full, colour), range, primaries, transfer, (matrix, code)) in cases {
            let data = idr_with_sps(&tagged_sps(full, colour, false));
            let picture = engine_picture(&data);
            let info = picture.info();
            let name = format!("full {full}, codes {colour:?}");
            assert_eq!(info.range, range, "{name}");
            assert_eq!(info.primaries, primaries, "{name}");
            assert_eq!(info.transfer, transfer, "{name}");
            assert_eq!(info.matrix, matrix, "{name}");
            assert_eq!(info.cicp_matrix, code, "{name}");
            assert_eq!(info.cicp_primaries, primaries.cicp(), "{name}");
            assert_eq!(info.cicp_transfer, transfer.cicp(), "{name}");
            // The tags describe the samples; they do not change them.
            assert_eq!(picture.samples(), plain.samples(), "{name}");
            // The video decoder says the same.
            let mut params = CodecParams::video(CodecId::H264, 16, 16);
            params.nal_length_size = 0;
            let mut video = H264Decoder::open(&params).unwrap();
            let mut direct = video.push(&Packet::video(data, 0, 1, 30, true)).unwrap();
            direct.extend(video.drain().unwrap());
            assert_eq!(direct[0].range, range, "{name}");
            assert_eq!(direct[0].matrix, matrix, "{name}");
        }
        // A stream that names nothing is studio swing with no matrix.
        let info = plain.info();
        assert_eq!(info.range, ColorRange::Limited);
        assert_eq!(info.matrix, ColorMatrix::Unspecified);
        assert_eq!(info.cicp_matrix, 2);
    }

    #[test]
    fn a_vui_cut_inside_the_colour_codes_is_rejected() {
        let good = idr_bytes();
        let data = idr_with_sps(&tagged_sps(true, Some((1, 1, 1)), true));
        rejects_then_decodes(0, data, &good);
    }

    #[test]
    fn x264_range_and_matrix_tags_reach_the_engine_picture() {
        use cutlass_decode::{ColorMatrix, ColorRange};
        let Some(ff) = ffmpeg_bin() else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("cutlass-h264-tags-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cases = [
            ("pc", "bt709", ColorRange::Full, ColorMatrix::Bt709, 1),
            ("tv", "bt709", ColorRange::Limited, ColorMatrix::Bt709, 1),
            ("pc", "smpte170m", ColorRange::Full, ColorMatrix::Bt601, 6),
            (
                "tv",
                "smpte170m",
                ColorRange::Limited,
                ColorMatrix::Bt601,
                6,
            ),
        ];
        for (range, space, want_range, want_matrix, code) in cases {
            let h264 = dir.join(format!("{range}-{space}.h264"));
            let encoded = Command::new(&ff)
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
                .arg("testsrc2=size=64x48:rate=30")
                .args(["-frames:v", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
                .args(["-color_range", range, "-colorspace", space])
                .args(["-color_primaries", space, "-color_trc", space])
                .args(["-f", "h264"])
                .arg(&h264)
                .status();
            if !encoded.is_ok_and(|status| status.success()) {
                continue;
            }
            let bytes = std::fs::read(&h264).unwrap();
            let mut params = CodecParams::video(CodecId::H264, 64, 48);
            params.nal_length_size = 0;
            let mut factory = DecodeFactory::new();
            register_decoders(&mut factory);
            let mut decoder = factory.open(&params).unwrap();
            let mut out = Vec::new();
            for (index, unit) in access_units(&bytes).into_iter().enumerate() {
                let packet = Packet::video(unit, index as i64, 1, 30, index == 0);
                out.extend(decoder.push(&packet).unwrap());
            }
            out.extend(decoder.drain().unwrap());
            assert_eq!(out.len(), 6, "{range} {space}");
            for output in out {
                let Output::Picture(picture) = output else {
                    panic!("audio");
                };
                let info = picture.info();
                assert_eq!(info.range, want_range, "{range} {space}");
                assert_eq!(info.matrix, want_matrix, "{range} {space}");
                assert_eq!(info.cicp_matrix, code, "{range} {space}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every picture of `packets` from the engine's decoder on `cores`
    /// cores, each dropped before the next packet is pushed, as the
    /// address of its bytes and a copy of them.
    fn engine_pictures_let_go(
        packets: &[Packet],
        size: (u32, u32),
        cores: usize,
    ) -> Vec<(usize, Vec<u8>)> {
        let mut params = CodecParams::video(CodecId::H264, size.0, size.1);
        params.nal_length_size = 0;
        let mut decoder = super::open_access(&params, cores).unwrap();
        let mut seen = Vec::new();
        let mut note = |outputs: Vec<Output>| {
            for output in outputs {
                let Output::Picture(picture) = output else {
                    panic!("audio");
                };
                let PictureSamples::Cpu(bytes) = picture.samples() else {
                    panic!("platform buffer");
                };
                seen.push((bytes.as_ptr() as usize, bytes.to_vec()));
            }
        };
        for packet in packets {
            note(Decoder::push(&mut decoder, packet).unwrap());
        }
        note(Decoder::drain(&mut decoder).unwrap());
        seen
    }

    /// `frames` as the engine's packed bytes.
    fn packed_planes(frames: &[Shown]) -> Vec<Vec<u8>> {
        frames
            .iter()
            .map(|(_, y, u, v)| [y.as_slice(), u, v].concat())
            .collect()
    }

    #[test]
    fn a_picture_let_go_is_filled_again_and_one_still_held_is_not() {
        let packets = moving_pictures(64, 48, 12);
        let mut params = CodecParams::video(CodecId::H264, 64, 48);
        params.nal_length_size = 0;
        let want = packed_planes(&shown(&mut H264Decoder::open(&params).unwrap(), &packets));
        // Let go at once: the same few buffers come round again, and each
        // time hold the right picture.
        let seen = engine_pictures_let_go(&packets, (64, 48), 1);
        // On several threads a call may return several pictures, so more
        // are out at once; the bytes are the same.
        for (got, want) in engine_pictures_let_go(&packets, (64, 48), 4)
            .iter()
            .zip(&want)
        {
            assert!(&got.1 == want);
        }
        assert_eq!(seen.len(), want.len());
        for ((_, got), want) in seen.iter().zip(&want) {
            assert!(got == want);
        }
        let mut places: Vec<usize> = seen.iter().map(|(place, _)| *place).collect();
        places.sort_unstable();
        places.dedup();
        assert!(
            places.len() <= super::PACKED_KEPT,
            "{} buffers for {} pictures",
            places.len(),
            seen.len()
        );
        // Held to the end: no picture is written over by a later one.
        let mut factory = DecodeFactory::new();
        register_decoders(&mut factory);
        let mut decoder = factory.open(&params).unwrap();
        let mut held = Vec::new();
        for packet in &packets {
            held.extend(decoder.push(packet).unwrap());
        }
        held.extend(decoder.drain().unwrap());
        assert_eq!(held.len(), want.len());
        for (output, want) in held.iter().zip(&want) {
            let Output::Picture(picture) = output else {
                panic!("audio");
            };
            assert!(picture.samples() == PictureSamples::Cpu(want));
        }
    }

    /// `unit` as an Annex B NAL unit: a start code, then the bytes.
    fn annex_b_unit(unit: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 0, 1];
        out.extend_from_slice(unit);
        out
    }

    #[test]
    fn units_the_decoder_does_not_read_are_skipped() {
        let good = idr_bytes();
        let want = reference_luma(&good);
        // An SPS extension, an auxiliary slice, and every reserved or
        // unspecified type, before the picture and after it.
        for kind in [0u8, 13, 17, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] {
            for ref_idc in [0u8, 3] {
                let unit = annex_b_unit(&[ref_idc << 5 | kind, 0x9a, 0x5c, 0xf1, 0x80]);
                let mut before = unit.clone();
                before.extend_from_slice(&good);
                let mut after = good.clone();
                after.extend_from_slice(&unit);
                let mut params = CodecParams::video(CodecId::H264, 16, 16);
                params.nal_length_size = 0;
                for data in [before, after] {
                    let mut decoder = H264Decoder::open(&params).unwrap();
                    assert_eq!(luma_of(&mut decoder, &data), want, "type {kind}");
                }
            }
        }
    }

    #[test]
    fn a_unit_of_only_skipped_types_shows_nothing_and_changes_nothing() {
        let good = idr_bytes();
        let want = reference_luma(&good);
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        let mut alone = annex_b_unit(&[13, 0x80]);
        alone.extend(annex_b_unit(&[19]));
        alone.extend(annex_b_unit(&[0x7f, 0xff, 0xff]));
        let out = decoder
            .push(&Packet::video(alone, 0, 1, 30, false))
            .unwrap();
        assert!(out.is_empty());
        assert_eq!(luma_of(&mut decoder, &good), want);
    }

    fn idr_bytes() -> Vec<u8> {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut encoder = H264Encoder::open(&params).unwrap();
        encoder
            .push(&VideoInput {
                picture: Yuv420p::solid(16, 16, 40, 80, 160).unwrap(),
                pts: 0,
                duration: 1,
                timescale: 30,
                force_keyframe: true,
            })
            .unwrap()
            .into_iter()
            .next()
            .expect("idr")
            .data
    }

    /// Writes `level` as a CAVLC escape, clause 9.2.2.1: the shortest
    /// `level_prefix` of 15 or more that holds it, at `suffix_length`.
    /// `first` is the first level after fewer than three trailing ones.
    fn level_escape(bits: &mut Pack, level: i32, suffix_length: u32, first: bool) {
        let mut code = 2 * level.unsigned_abs() - if level > 0 { 2 } else { 1 };
        if first {
            code -= 2;
        }
        code -= 15 << suffix_length;
        if suffix_length == 0 {
            code -= 15;
        }
        let offset = |prefix: u32| {
            if prefix == 15 {
                0
            } else {
                (1 << (prefix - 3)) - 4096
            }
        };
        let mut prefix = 15;
        while code >= offset(prefix) + (1 << (prefix - 3)) {
            prefix += 1;
        }
        for _ in 0..prefix {
            bits.bit(false);
        }
        bits.bit(true);
        bits.u(prefix - 3, code - offset(prefix));
    }

    /// One 16×16 IDR picture of 10-bit 4:2:0 under `sets`, decoded: an
    /// Intra_16x16 DC-predicted macroblock at QP `qp` with no chroma
    /// residual, whose luma residual `data` writes from its DC levels on.
    fn deep_intra16(sets: &TinySets, qp: i32, luma_ac: bool, data: fn(&mut Pack)) -> Vec<u16> {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        let mut unit = tiny_sets(sets);
        let mut bits = tiny_head(sets, 7, 0, 0);
        bits.bit(false);
        bits.bit(false);
        bits.se(qp - 26);
        bits.ue(1);
        bits.ue(if luma_ac { 15 } else { 3 });
        bits.ue(0);
        bits.se(0);
        data(&mut bits);
        bits.bit(true);
        unit.extend(crate::nal::annex_b_nal(3, 5, &bits.finish()));
        let mut pictures = decoder.push(&Packet::video(unit, 0, 1, 30, true)).unwrap();
        pictures.extend(decoder.drain().unwrap());
        assert_eq!(pictures.len(), 1);
        let Some(ten) = pictures[0].yuv420p10.as_ref() else {
            panic!("no 10-bit samples");
        };
        ten.y().to_vec()
    }

    /// A conforming 10-bit level that needs `level_prefix` 21: under an
    /// Intra Y list of ones at QP′Y 0, the DC level 129 041 transforms to
    /// 129 041 and scales to 20 163, both inside the 10-bit range of
    /// ±2^17. FFmpeg decodes it to 827 throughout the luma.
    #[test]
    fn a_deep_level_with_twenty_one_prefix_zeros_is_read() {
        let sets = TinySets {
            profile: 110,
            depth: 2,
            scaling: Some(|bits| {
                // List 0 is all ones; the rest fall back.
                bits.bit(true);
                bits.se(-7);
                bits.se(-1);
                for _ in 1..8 {
                    bits.bit(false);
                }
            }),
            ..TinySets::default()
        };
        let luma = deep_intra16(&sets, -12, false, |bits| {
            // TotalCoeff 1, TrailingOnes 0; total_zeros 0.
            bits.u(6, 0b000101);
            level_escape(bits, 129_041, 0, true);
            bits.bit(true);
        });
        // dcY = (129 041 × 10 + 32) >> 6 = 20 163; (20 163 + 32) >> 6 = 315.
        assert!(luma.iter().all(|&sample| sample == 512 + 315), "{luma:?}");
    }

    /// The sum of the list's last value and a `delta_scale` near `i32::MAX`
    /// overflowed. The first delta fits, so the second is added to 9.
    #[test]
    fn a_scaling_list_delta_out_of_range_is_malformed() {
        let refused = |scaling: fn(&mut Pack)| {
            let sets = TinySets {
                profile: 100,
                scaling: Some(scaling),
                ..TinySets::default()
            };
            let mut params = CodecParams::video(CodecId::H264, 16, 16);
            params.nal_length_size = 0;
            let pushed = H264Decoder::open(&params).unwrap().push(&Packet::video(
                tiny_idr(&sets),
                0,
                1,
                30,
                true,
            ));
            matches!(
                pushed,
                Err(CodecError::Malformed {
                    what: "scaling list",
                    ..
                })
            )
        };
        assert!(refused(|bits| {
            bits.bit(true);
            bits.se(1);
            bits.se(i32::MAX);
        }));
        assert!(refused(|bits| {
            bits.bit(true);
            bits.se(1);
            bits.se(128);
        }));
        assert!(refused(|bits| {
            bits.bit(true);
            bits.se(-129);
        }));
        // Both ends of the range are read: 9 + 127, then to the 0 that
        // repeats the last value to the end of the list.
        assert!(!refused(|bits| {
            bits.bit(true);
            bits.se(1);
            bits.se(127);
            bits.se(-128);
            bits.se(-8);
            for _ in 1..8 {
                bits.bit(false);
            }
        }));
    }

    /// Levels no conforming stream holds: at QP′Y 63 two AC levels of
    /// 100 000 scale to 1 843 200 000 each, and the transform's first sum
    /// of them is past `i32::MAX`. Scaled coefficients are held to ±2^21,
    /// so the block's top-left corner is far above white and its
    /// bottom-right far below black.
    #[test]
    fn levels_past_the_conformance_range_give_held_samples() {
        let sets = TinySets {
            profile: 110,
            depth: 2,
            ..TinySets::default()
        };
        let luma = deep_intra16(&sets, 51, true, |bits| {
            // No DC levels, and none in AC blocks 0 to 14.
            for _ in 0..16 {
                bits.bit(true);
            }
            // Block 15: TotalCoeff 2, TrailingOnes 0, at scan places 1
            // and 2; total_zeros 0.
            bits.u(8, 0b0000_0111);
            level_escape(bits, 100_000, 0, true);
            level_escape(bits, 100_000, 2, false);
            bits.u(3, 0b111);
        });
        assert_eq!(luma[12 * 16 + 12], 1023);
        assert_eq!(luma[15 * 16 + 15], 0);
        assert!(luma[..12 * 16].iter().all(|&sample| sample == 512));
    }

    enum SpsTail {
        Interlaced,
        Deep,
        Wide,
        Refs,
    }

    fn sps_packet(profile: u32, tail: SpsTail) -> Vec<u8> {
        let mut bits = Pack::new();
        bits.u(8, profile);
        bits.u(8, 0);
        bits.u(8, 30);
        bits.ue(0);
        if profile == 100 {
            bits.ue(1);
            bits.ue(2);
            bits.ue(0);
        } else {
            bits.ue(0);
            bits.ue(0);
            bits.ue(0);
            match tail {
                SpsTail::Refs => bits.ue(17),
                SpsTail::Wide => {
                    bits.ue(1);
                    bits.bit(false);
                    bits.ue(1055);
                    bits.ue(0);
                }
                SpsTail::Interlaced => {
                    bits.ue(1);
                    bits.bit(false);
                    bits.ue(0);
                    bits.ue(0);
                    bits.bit(false);
                    bits.bit(true);
                }
                SpsTail::Deep => {
                    bits.ue(1);
                    bits.bit(false);
                    bits.ue(0);
                    bits.ue(0);
                    bits.bit(false);
                }
            }
        }
        crate::nal::annex_b_nal(3, 7, &bits.finish())
    }

    struct Pack {
        bytes: Vec<u8>,
        acc: u32,
        n: u32,
    }

    impl Pack {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                acc: 0,
                n: 0,
            }
        }

        fn bit(&mut self, one: bool) {
            self.acc = (self.acc << 1) | u32::from(one);
            self.n += 1;
            if self.n == 8 {
                self.bytes.push(u8::try_from(self.acc).unwrap_or(0));
                self.acc = 0;
                self.n = 0;
            }
        }

        fn u(&mut self, n: u32, value: u32) {
            for shift in (0..n).rev() {
                self.bit(((value >> shift) & 1) == 1);
            }
        }

        fn ue(&mut self, value: u32) {
            let code = value.saturating_add(1);
            let width = 31 - code.leading_zeros();
            for _ in 0..width {
                self.bit(false);
            }
            self.u(width + 1, code);
        }

        fn se(&mut self, value: i32) {
            let code = if value > 0 {
                2 * value.unsigned_abs() - 1
            } else {
                2 * value.unsigned_abs()
            };
            self.ue(code);
        }

        fn finish(mut self) -> Vec<u8> {
            if self.n > 0 {
                self.acc <<= 8 - self.n;
                self.bytes.push(u8::try_from(self.acc).unwrap_or(0));
            }
            self.bytes
        }
    }

    /// Parameter sets of a hand-written CAVLC stream: one macroblock unless
    /// `mbs_wide` and `mbs_high` say more, 4-bit frame numbers, and
    /// deblocking under each slice's control.
    struct TinySets {
        /// 66; 100, 110 or 122 for 4:2:0 under a High profile; or 244 for
        /// 4:4:4.
        profile: u32,
        /// `separate_colour_plane_flag` of a 4:4:4 stream.
        separate: bool,
        /// `bit_depth_luma_minus8` and `bit_depth_chroma_minus8` under a
        /// High profile.
        depth: u32,
        /// Writes the scaling lists after `seq_scaling_matrix_present_flag`
        /// under a High profile.
        scaling: Option<fn(&mut Pack)>,
        refs: u32,
        mbs_wide: u32,
        /// Rows of macroblocks, or of pairs when `mbaff`.
        mbs_high: u32,
        /// Macroblock-adaptive frames and field pictures.
        mbaff: bool,
        /// `direct_8x8_inference_flag`.
        inference: bool,
        /// `pic_order_cnt_type`: 0 with a 16-bit `pic_order_cnt_lsb`, 1 with
        /// no cycle, so the count is `delta_pic_order_cnt[0]`, or 2.
        order_type: u32,
        /// `weighted_pred_flag`.
        weighted: bool,
        /// `weighted_bipred_idc`.
        bipred: u32,
        chroma_qp_offset: i32,
        /// Writes a VUI after `vui_parameters_present_flag`.
        vui: Option<fn(&mut Pack)>,
    }

    impl Default for TinySets {
        fn default() -> Self {
            Self {
                profile: 66,
                separate: false,
                depth: 0,
                scaling: None,
                refs: 4,
                mbs_wide: 1,
                mbs_high: 1,
                mbaff: false,
                inference: true,
                order_type: 2,
                weighted: false,
                bipred: 0,
                chroma_qp_offset: 0,
                vui: None,
            }
        }
    }

    fn tiny_sets(sets: &TinySets) -> Vec<u8> {
        let mut bits = Pack::new();
        bits.u(8, sets.profile);
        bits.u(8, 0);
        bits.u(8, 30);
        bits.ue(0);
        if matches!(sets.profile, 100 | 110 | 122 | 244) {
            if sets.profile == 244 {
                bits.ue(3);
                bits.bit(sets.separate);
            } else {
                bits.ue(1);
            }
            bits.ue(sets.depth);
            bits.ue(sets.depth);
            bits.bit(false);
            bits.bit(sets.scaling.is_some());
            if let Some(scaling) = sets.scaling {
                scaling(&mut bits);
            }
        }
        bits.ue(0);
        bits.ue(sets.order_type);
        if sets.order_type == 0 {
            bits.ue(12);
        } else if sets.order_type == 1 {
            bits.bit(false);
            bits.se(0);
            bits.se(0);
            bits.ue(0);
        }
        bits.ue(sets.refs);
        bits.bit(false);
        bits.ue(sets.mbs_wide - 1);
        bits.ue(sets.mbs_high - 1);
        bits.bit(!sets.mbaff);
        if sets.mbaff {
            bits.bit(true);
        }
        bits.bit(sets.inference);
        bits.bit(false);
        bits.bit(sets.vui.is_some());
        if let Some(vui) = sets.vui {
            vui(&mut bits);
        }
        bits.bit(true);
        let mut out = crate::nal::annex_b_nal(3, 7, &bits.finish());
        let mut bits = Pack::new();
        bits.ue(0);
        bits.ue(0);
        bits.bit(false);
        bits.bit(false);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.bit(sets.weighted);
        bits.u(2, sets.bipred);
        bits.se(0);
        bits.se(0);
        bits.se(sets.chroma_qp_offset);
        bits.bit(true);
        bits.bit(false);
        bits.bit(false);
        bits.bit(true);
        out.extend(crate::nal::annex_b_nal(3, 8, &bits.finish()));
        out
    }

    /// A slice header as far as the order count, whose value is `order`:
    /// `kind` is `slice_type`, 7 for the IDR picture, 5 for P and 6 for B.
    fn tiny_head(sets: &TinySets, kind: u32, frame_num: u32, order: i32) -> Pack {
        let mut bits = Pack::new();
        bits.ue(0);
        bits.ue(kind);
        bits.ue(0);
        bits.u(4, frame_num);
        if kind == 7 {
            bits.ue(0);
        }
        match sets.order_type {
            0 => bits.u(16, order.unsigned_abs()),
            1 => bits.se(order),
            _ => {}
        }
        bits
    }

    /// The end of a P or B slice header: sliding-window marking when the
    /// picture is a reference, the slice QP, and deblocking on or off.
    fn tiny_tail(bits: &mut Pack, referenced: bool, deblock: bool) {
        if referenced {
            bits.bit(false);
        }
        bits.se(0);
        if deblock {
            bits.ue(0);
            bits.se(0);
            bits.se(0);
        } else {
            bits.ue(1);
        }
    }

    /// An IDR slice of flat I_16x16 macroblocks.
    fn tiny_idr_slice(sets: &TinySets, order: i32) -> Vec<u8> {
        let mut bits = tiny_head(sets, 7, 0, order);
        bits.bit(false);
        bits.bit(false);
        bits.se(0);
        bits.ue(1);
        for _ in 0..sets.mbs_wide * sets.mbs_high {
            bits.ue(3);
            bits.ue(0);
            bits.se(0);
            bits.bit(true);
        }
        bits.bit(true);
        crate::nal::annex_b_nal(3, 5, &bits.finish())
    }

    /// The sets and [`tiny_idr_slice`].
    fn tiny_idr(sets: &TinySets) -> Vec<u8> {
        let mut out = tiny_sets(sets);
        out.extend(tiny_idr_slice(sets, 0));
        out
    }

    /// A decoder that has decoded [`tiny_idr`].
    fn tiny_decoder(sets: &TinySets) -> H264Decoder {
        let mut params = CodecParams::video(CodecId::H264, 16, 16);
        params.nal_length_size = 0;
        let mut decoder = H264Decoder::open(&params).unwrap();
        decoder
            .push(&Packet::video(tiny_idr(sets), 0, 1, 30, true))
            .unwrap();
        decoder
    }

    /// A reference P picture with the default reference count, no weights
    /// and deblocking off, whose macroblocks `data` writes.
    fn tiny_p(sets: &TinySets, frame_num: u32, order: i32, data: fn(&mut Pack)) -> Packet {
        let mut bits = tiny_head(sets, 5, frame_num, order);
        bits.bit(false);
        bits.bit(false);
        tiny_tail(&mut bits, true, false);
        data(&mut bits);
        bits.bit(true);
        tiny_packet(1, i64::from(frame_num), &bits.finish())
    }

    fn tiny_packet(ref_idc: u8, pts: i64, rbsp: &[u8]) -> Packet {
        Packet::video(crate::nal::annex_b_nal(ref_idc, 1, rbsp), pts, 1, 30, false)
    }

    fn next_u32(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn ffmpeg_bin() -> Option<String> {
        [
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
            "ffmpeg",
        ]
        .into_iter()
        .find(|path| Command::new(path).arg("-version").output().is_ok())
        .map(str::to_string)
    }

    fn resident_kib() -> u64 {
        let out = Command::new("ps")
            .args(["-o", "rss=", "-p"])
            .arg(std::process::id().to_string())
            .output()
            .unwrap();
        assert!(out.status.success(), "ps did not report rss");
        let text = String::from_utf8_lossy(&out.stdout);
        text.split_whitespace()
            .next()
            .and_then(|token| token.parse().ok())
            .expect("rss")
    }
}
