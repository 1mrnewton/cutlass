//! The decoder: parameter sets, picture order counts, reference picture
//! sets and lists (clause 8.3), the decoded picture buffer and output order
//! (clause C.5.2), the jobs that decode pictures, and the engine's decoder
//! interfaces.
//!
//! The caller's thread reads every header, keeps the picture buffer and
//! starts a job for each picture. With more than one thread the jobs run on
//! worker threads, several pictures at once: a picture waits only for the
//! rows of its references it reads, and those references publish their
//! rows as they become final. A picture comes out of a later `push` once
//! its job and every job before it in output order have ended.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};

use cutlass_decode::{
    ChromaSamplePosition, CodecError, CodecId, CodecParams, DecodeFactory, Decoder, ItuT35, Output,
    Packet, PictureInfo, PictureOutput, Transfer, VideoDecoder, VideoOutput, Yuv420High, Yuv420p,
    Yuv420p10, Yuv422High, Yuv422p, Yuv444High, Yuv444p,
};

use crate::frame::{Frame, OutSamples, Spares};
use crate::job::{Job, Leftovers, OutForm, OutRows, SliceData, packed_format};
use crate::nal::{self, Nal};
use crate::picture::{Picture, RefPic, SliceCtx, Work, lock};
use crate::pixel::{AnyRows, Pixel};
use crate::ps::{self, Chroma, Layout, Pps, Sps};
use crate::sei::{Hdr, MAX_T35, PicTiming, Sei};
use crate::slice::{self, SliceHeader, SliceType};

const MAX_SPS: usize = 16;
const MAX_PPS: usize = 64;
/// Most threads a decoder uses.
const MAX_THREADS: usize = 16;
/// Longest edge of the planar pictures in a `VideoOutput`, below the
/// 16,888 samples a stream may have.
const MAX_PLANAR_EDGE: u32 = 16_880;

/// Most bytes of decoded pictures kept: eight of the largest picture
/// in 4:4:4 above 8 bits. Clause A.4.2 allows six pictures of a level's
/// largest size, and more only of smaller ones, up to the same total; one
/// more may wait for output here, and one is being decoded.
const MAX_DPB_BYTES: u64 = 8 * ps::MAX_LUMA_SAMPLES * 6;
/// Most pictures one packet may hold, and most luma samples they may add
/// up to: two of the largest picture. A packet is one access unit, which
/// is one picture; a few in one packet are decoded all the same. All of
/// them hold their buffers at once.
const MAX_PACKET_PICTURES: usize = 64;
const MAX_PACKET_LUMA: u64 = 2 * ps::MAX_LUMA_SAMPLES;
/// Pictures waiting to be handed out past which the failed ones among them
/// are dropped but one: each call reports one failed picture, and a packet
/// may hold many.
const MAX_WAITING: usize = 2 * MAX_THREADS;
/// Bytes of samples past which no more pictures are started at once, and
/// past which the pictures chosen for output are waited for rather than
/// left to pile up behind a slow one. Ten 8K pictures of 10-bit 4:2:0;
/// 4K never gets there.
const MAX_FLIGHT_BYTES: u64 = 1 << 30;

/// Bytes of a decoded picture's samples.
fn picture_bytes(sps: &Sps) -> u64 {
    let luma = u64::from(sps.width) * u64::from(sps.height);
    let chroma = sps.chroma();
    let samples = luma + 2 * (luma >> (chroma.sub_w + chroma.sub_h));
    samples * if sps.bit_depth > 8 { 2 } else { 1 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Marking {
    Unused,
    Short,
    Long,
}

/// What an output picture carries besides its samples.
#[derive(Clone, Debug)]
struct Meta {
    pts: i64,
    duration: i64,
    timescale: u32,
    keyframe: bool,
    sps: Arc<Sps>,
    /// The mastering display, light level and preferred transfer in
    /// effect at this picture.
    hdr: Hdr,
    /// The T.35 messages of this picture's access unit.
    t35: Vec<ItuT35>,
    /// `pic_struct` of this picture's timing message.
    timing: Option<PicTiming>,
}

impl Meta {
    /// The transfer characteristics code in effect: the one an alternative
    /// transfer characteristics message prefers, else the VUI's.
    fn transfer_code(&self) -> u8 {
        self.hdr.transfer.unwrap_or(self.sps.vui.cicp[1])
    }

    fn transfer(&self) -> Transfer {
        match self.hdr.transfer {
            Some(code) => ps::transfer_of(u32::from(code)),
            None => self.sps.vui.transfer,
        }
    }
}

#[derive(Clone)]
struct DpbPic {
    frame: Arc<Frame>,
    poc: i32,
    marking: Marking,
    /// Waiting for output.
    output: bool,
    uid: u64,
    meta: Option<Arc<Meta>>,
}

/// Everything the headers of a push may change. A failed push leaves the
/// last good copy.
#[derive(Clone)]
struct State {
    sps: Vec<Option<Arc<Sps>>>,
    pps: Vec<Option<Arc<Pps>>>,
    dpb: Vec<DpbPic>,
    /// `PicOrderCntVal` of the previous `TemporalId` 0 picture.
    prev_tid0_poc: i32,
    /// An IRAP picture has started a coded video sequence.
    started: bool,
    /// `NoRaslOutputFlag` of the last IRAP picture.
    no_rasl_output: bool,
    /// An end of sequence came before the next picture.
    after_eos: bool,
    next_uid: u64,
    /// The last picture made for a missing reference, by size, chroma
    /// layout and depth, while anything still holds it: the next one of
    /// the same format shares its samples.
    grey: Option<(Format, Weak<Frame>)>,
    /// The layout of the last parameter sets a picture used.
    layout: Option<(Arc<Sps>, Arc<Pps>, Arc<Layout>)>,
    /// What the SEI messages of the coded video sequence have said so far.
    hdr: Hdr,
    /// What the SEI messages of the extradata say, for every sequence
    /// that does not say otherwise.
    extra_hdr: Hdr,
}

/// Width, height, chroma layout and bits per sample of a picture.
type Format = (usize, usize, Chroma, u8);

/// A picture chosen for output, in output order.
type Bumped = (Arc<Frame>, Arc<Meta>);

impl State {
    fn new() -> Self {
        Self {
            sps: vec![None; MAX_SPS],
            pps: vec![None; MAX_PPS],
            dpb: Vec::new(),
            prev_tid0_poc: 0,
            started: false,
            no_rasl_output: true,
            after_eos: false,
            next_uid: 1,
            grey: None,
            layout: None,
            hdr: Hdr::default(),
            extra_hdr: Hdr::default(),
        }
    }

    fn uid(&mut self) -> u64 {
        let uid = self.next_uid;
        self.next_uid += 1;
        uid
    }

    /// The picture that stands for a missing reference at order count
    /// `poc` (clause 8.3.3).
    fn missing(&mut self, format: Format, poc: i32) -> Arc<Frame> {
        let like = self
            .grey
            .as_ref()
            .filter(|(f, _)| *f == format)
            .and_then(|(_, frame)| frame.upgrade());
        let (width, height, chroma, bit_depth) = format;
        let frame = Frame::missing((width, height, chroma), bit_depth, poc, like.as_deref());
        self.grey = Some((format, Arc::downgrade(&frame)));
        frame
    }

    fn store_param(&mut self, nal: &Nal) -> Result<(), CodecError> {
        match nal.kind {
            nal::SPS => {
                let sps = ps::parse_sps(&nal.rbsp)?;
                let id = usize::from(sps.id);
                self.sps[id] = Some(Arc::new(sps));
            }
            nal::PPS => {
                let pps = ps::parse_pps(&nal.rbsp)?;
                let id = usize::from(pps.id);
                self.pps[id] = Some(Arc::new(pps));
            }
            _ => {}
        }
        Ok(())
    }

    fn sets(&self, pps_id: u8) -> Option<(Arc<Sps>, Arc<Pps>)> {
        let pps = self.pps.get(usize::from(pps_id))?.clone()?;
        let sps = self.sps.get(usize::from(pps.sps_id))?.clone()?;
        Some((sps, pps))
    }

    /// The bumping process: output the picture with the smallest order
    /// count while too many wait (clause C.5.2.4, as the reference decoder
    /// counts them).
    fn bump(&mut self, max_output: usize, max_dpb: usize, out: &mut Vec<Bumped>) {
        loop {
            let waiting = self.dpb.iter().filter(|p| p.output).count();
            if waiting == 0 || (waiting <= max_output && self.dpb.len() <= max_dpb) {
                break;
            }
            let Some(index) = self
                .dpb
                .iter()
                .enumerate()
                .filter(|(_, p)| p.output)
                .min_by_key(|(_, p)| p.poc)
                .map(|(i, _)| i)
            else {
                break;
            };
            self.dpb[index].output = false;
            if let Some(meta) = &self.dpb[index].meta {
                out.push((self.dpb[index].frame.clone(), meta.clone()));
            }
            self.dpb
                .retain(|p| p.output || p.marking != Marking::Unused);
        }
    }

    fn flush(&mut self, out: &mut Vec<Bumped>) {
        self.bump(0, usize::MAX, out);
        self.dpb
            .retain(|p| p.output || p.marking != Marking::Unused);
    }
}

/// The picture whose slice segments are being read.
struct Pending {
    pic: Picture,
    sps: Arc<Sps>,
    output: bool,
    /// Whether a later picture may reference this one: not when it is a
    /// sub-layer non-reference picture of the highest sub-layer.
    reference: bool,
    meta: Meta,
    /// The last independent slice segment header, for dependent ones.
    independent: Option<SliceHeader>,
    slice_addr: u32,
    st_before: Vec<RefPic>,
    st_after: Vec<RefPic>,
    lt_curr: Vec<RefPic>,
    uid: u64,
    slices: Vec<SliceData>,
}

/// A picture whose headers are read, to decode.
enum Ready {
    Eight(Job<u8>),
    Deep(Job<u16>),
}

impl Ready {
    fn frame(&self) -> &Arc<Frame> {
        match self {
            Self::Eight(j) => &j.frame,
            Self::Deep(j) => &j.frame,
        }
    }

    /// Bytes of the picture's samples.
    fn bytes(&self) -> u64 {
        match self {
            Self::Eight(j) => picture_bytes(&j.pic.sps),
            Self::Deep(j) => picture_bytes(&j.pic.sps),
        }
    }

    /// Whether the picture's slice segments decode as wavefronts.
    fn wavefront(&self) -> bool {
        match self {
            Self::Eight(j) => j.pic.pps.entropy_sync,
            Self::Deep(j) => j.pic.pps.entropy_sync,
        }
    }
}

/// Buffers of finished jobs for the next ones.
#[derive(Default)]
struct Shared {
    frames: Arc<Spares>,
    pics: Mutex<Vec<Picture>>,
    work8: Mutex<Vec<Work<u8>>>,
    work16: Mutex<Vec<Work<u16>>>,
    /// The packed pictures handed out, to fill again once every other
    /// holder has let one go.
    packed: Mutex<Vec<Arc<Vec<u8>>>>,
}

impl Shared {
    /// A packed picture handed out earlier that no one else holds now.
    fn spare_packed(&self) -> Option<Vec<u8>> {
        let mut packed = lock(&self.packed);
        let free = packed.iter().position(|p| Arc::strong_count(p) == 1)?;
        Arc::try_unwrap(packed.swap_remove(free)).ok()
    }

    /// Keep a packed picture handed out, to fill again later.
    fn keep_packed(&self, picture: &Arc<Vec<u8>>) {
        let mut packed = lock(&self.packed);
        if packed.len() < 2 * MAX_THREADS {
            packed.push(picture.clone());
        }
    }

    fn give8(&self, mut left: Leftovers<u8>) {
        // The slices hold the picture's references: let them go now, not
        // when the picture is filled again, so that a spare picture keeps
        // no reference frame alive.
        left.pic.slices.clear();
        put(&self.pics, left.pic);
        put(&self.work8, left.work);
    }

    fn give16(&self, mut left: Leftovers<u16>) {
        left.pic.slices.clear();
        put(&self.pics, left.pic);
        put(&self.work16, left.work);
    }
}

fn put<T>(spares: &Mutex<Vec<T>>, item: T) {
    let mut s = lock(spares);
    if s.len() < MAX_THREADS + 2 {
        s.push(item);
    }
}

/// Threads the decode jobs run on, kept between pictures. A job goes to an
/// idle thread, or to a new one when none is idle, so jobs that wait for
/// each other never wait for a thread.
#[derive(Default)]
struct Workers {
    queue: Mutex<WorkQueue>,
    ready: Condvar,
}

#[derive(Default)]
struct WorkQueue {
    jobs: VecDeque<Box<dyn FnOnce() + Send>>,
    idle: usize,
    closed: bool,
}

impl Workers {
    fn run(self: &Arc<Self>, job: Box<dyn FnOnce() + Send>) {
        let mut q = lock(&self.queue);
        q.jobs.push_back(job);
        if q.idle >= q.jobs.len() {
            drop(q);
            self.ready.notify_one();
            return;
        }
        drop(q);
        let workers = self.clone();
        let spawned = std::thread::Builder::new()
            .name(String::from("cutlass-hevc"))
            .spawn(move || workers.serve());
        if spawned.is_err() {
            // No thread to run it: run what is queued here.
            while let Some(job) = lock(&self.queue).jobs.pop_front() {
                job();
            }
        }
    }

    fn serve(&self) {
        loop {
            let job = {
                let mut q = lock(&self.queue);
                loop {
                    if let Some(job) = q.jobs.pop_front() {
                        break job;
                    }
                    if q.closed {
                        return;
                    }
                    q.idle += 1;
                    q = self.ready.wait(q).unwrap_or_else(PoisonError::into_inner);
                    q.idle -= 1;
                }
            };
            job();
        }
    }

    fn close(&self) {
        lock(&self.queue).closed = true;
        self.ready.notify_all();
    }
}

/// Native HEVC (H.265) decoder: Main, Main 10 and Main 12, 4:2:0.
///
/// With more than one thread, several pictures decode at once on worker
/// threads, and the CTB rows of a wavefront slice segment on more. The
/// output does not depend on the number of threads.
pub struct HevcDecoder {
    length_size: u8,
    extra: Vec<u8>,
    state: State,
    drained: bool,
    /// Threads the decoder may use (1: each picture on the caller's
    /// thread).
    threads: usize,
    /// Pictures decoding at once and threads for the CTB rows of a
    /// wavefront slice segment, when set by [`Self::set_threads`];
    /// otherwise chosen per picture by [`Self::split`].
    split: Option<(usize, usize)>,
    form: OutForm,
    /// Most luma samples of the pictures of one packet.
    packet_luma: u64,
    /// [`MAX_FLIGHT_BYTES`]; a test lowers it.
    flight_bytes: u64,
    shared: Arc<Shared>,
    workers: Arc<Workers>,
    /// Pictures whose jobs were started, oldest first, until they end,
    /// and the bytes of their samples.
    running: VecDeque<(Arc<Frame>, u64)>,
    /// Pictures chosen for output whose samples are not handed out yet.
    queue: VecDeque<Bumped>,
}

impl HevcDecoder {
    /// A decoder with as many threads as the machine runs at once, at most 16.
    pub fn open(params: &CodecParams) -> Result<Self, CodecError> {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        Self::open_with_threads(params, threads)
    }

    /// A decoder with `threads` threads, at most 16. Zero or one decodes on
    /// the caller.
    pub fn open_with_threads(params: &CodecParams, threads: usize) -> Result<Self, CodecError> {
        if params.codec != CodecId::Hevc {
            return Err(CodecError::Unsupported { what: "codec" });
        }
        let threads = threads.clamp(1, MAX_THREADS);
        let mut dec = Self {
            length_size: params.nal_length_size,
            extra: params.extra.clone(),
            state: State::new(),
            drained: false,
            threads,
            split: None,
            form: OutForm::Planes,
            packet_luma: MAX_PACKET_LUMA,
            flight_bytes: MAX_FLIGHT_BYTES,
            shared: Arc::new(Shared::default()),
            workers: Arc::new(Workers::default()),
            running: VecDeque::new(),
            queue: VecDeque::new(),
        };
        dec.apply_extra()?;
        Ok(dec)
    }

    /// Pictures decoding at once, and threads for the rows of a wavefront
    /// slice segment (each at least 1), in place of the split the decoder
    /// chooses itself.
    pub fn set_threads(&mut self, frames: usize, rows: usize) {
        let (frames, rows) = (frames.clamp(1, MAX_THREADS), rows.clamp(1, MAX_THREADS));
        self.threads = frames;
        self.split = Some((frames, rows));
    }

    /// Refuse a packet whose pictures add up to more than `luma` luma
    /// samples, before their samples are decoded: for a caller that knows
    /// how large a picture it can use, as a HEIC photo's tiles.
    pub fn set_packet_limit(&mut self, luma: u64) {
        self.packet_luma = luma.min(MAX_PACKET_LUMA);
    }

    /// Pictures decoding at once and threads for the rows of a wavefront
    /// slice segment, for a picture with wavefronts (`wavefront`) or
    /// without. With four threads or more a wavefront picture takes two
    /// threads, one row each, and half as many pictures decode at once: a
    /// picture waiting for the rows of its references then holds less of
    /// the machine idle.
    fn split(&self, wavefront: bool) -> (usize, usize) {
        match self.split {
            Some(split) => split,
            // Pictures decode at once up to eight, each on a thread of its
            // own: their data stays on one core, and a picture waits only
            // for the rows of its references it reads. Past eight, the rows
            // of a wavefront picture share the threads.
            None if wavefront && self.threads > 8 => (8, self.threads / 8),
            None => (self.threads, 1),
        }
    }

    fn apply_extra(&mut self) -> Result<(), CodecError> {
        if self.extra.is_empty() {
            return Ok(());
        }
        let nals = if nal::is_hvcc(&self.extra) {
            let (size, nals) = nal::hvcc(&self.extra)?;
            self.length_size = size;
            nals
        } else {
            nal::access_unit(&self.extra, 0)?
        };
        let mut sei = Sei::default();
        for nal in &nals {
            // As for the units of a sample: a parameter set of another
            // layer has its own syntax and is not this decoder's.
            if nal.layer != 0 {
                continue;
            }
            if nal.kind == nal::PREFIX_SEI {
                sei.read(&nal.rbsp, false);
            } else {
                self.state.store_param(nal)?;
            }
        }
        self.state.extra_hdr.update(&sei);
        Ok(())
    }

    /// Read the headers of one access unit: the pictures to decode and
    /// the pictures chosen for output.
    fn parse_unit(
        &self,
        state: &mut State,
        packet: &Packet,
    ) -> Result<(Vec<Ready>, Vec<Bumped>), CodecError> {
        let nals = nal::access_unit(&packet.data, self.length_size)?;
        let mut ready = Vec::new();
        let mut out = Vec::new();
        let mut current: Option<Pending> = None;
        let mut skipping = false;
        let (mut pictures, mut luma) = (0usize, 0u64);
        // The messages before the slices of the next picture.
        let mut sei = Sei::default();
        for nal in nals {
            if nal.layer != 0 {
                continue;
            }
            match nal.kind {
                nal::SPS | nal::PPS => state.store_param(&nal)?,
                nal::PREFIX_SEI => sei.read(&nal.rbsp, false),
                nal::SUFFIX_SEI => {
                    if let Some(pending) = current.as_mut() {
                        let mut after = Sei::default();
                        after.read(&nal.rbsp, true);
                        let room = MAX_T35.saturating_sub(pending.meta.t35.len());
                        pending.meta.t35.extend(after.t35.into_iter().take(room));
                    }
                }
                nal::EOS | nal::EOB => {
                    if let Some(done) = current.take() {
                        ready.push(self.finish(state, done, &mut out));
                    }
                    state.after_eos = true;
                }
                _ if nal.is_slice() => {
                    let first = nal.rbsp.first().is_some_and(|b| b & 0x80 != 0);
                    if first {
                        if let Some(done) = current.take() {
                            ready.push(self.finish(state, done, &mut out));
                        }
                        let header = parse(state, &nal, None)?;
                        let before = std::mem::take(&mut sei);
                        current =
                            self.start_picture(state, &nal, &header, (packet, before), &mut out)?;
                        skipping = current.is_none();
                        if let Some(pending) = current.as_mut() {
                            pictures += 1;
                            luma += (pending.pic.width * pending.pic.height) as u64;
                            if pictures > MAX_PACKET_PICTURES || luma > self.packet_luma {
                                return Err(CodecError::Limit {
                                    what: "pictures in one packet",
                                });
                            }
                            add_slice(pending, Arc::new(nal), header)?;
                        }
                    } else if !skipping && let Some(pending) = current.as_mut() {
                        let header = parse(state, &nal, Some(pending))?;
                        add_slice(pending, Arc::new(nal), header)?;
                    }
                }
                _ => {}
            }
        }
        if let Some(done) = current.take() {
            ready.push(self.finish(state, done, &mut out));
        }
        Ok((ready, out))
    }

    /// Start a picture at its first slice segment: order count, reference
    /// picture set, missing references, and the output of prior pictures.
    /// `None` skips the picture.
    fn start_picture(
        &self,
        state: &mut State,
        nal: &Nal,
        header: &SliceHeader,
        (packet, sei): (&Packet, Sei),
        out: &mut Vec<Bumped>,
    ) -> Result<Option<Pending>, CodecError> {
        let Some((sps, pps)) = state.sets(header.pps_id) else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "slice references a missing parameter set",
            });
        };
        let [left, right, top, bottom] = sps.crop;
        if self.form == OutForm::Planes
            && (sps.width - left - right > MAX_PLANAR_EDGE
                || sps.height - top - bottom > MAX_PLANAR_EDGE)
        {
            return Err(CodecError::Limit {
                what: "picture size",
            });
        }
        let irap = nal.is_irap();
        if irap {
            state.no_rasl_output =
                nal.is_idr() || nal.is_bla() || !state.started || state.after_eos;
            state.started = true;
        } else if !state.started {
            return Ok(None);
        }
        if nal.is_rasl() && state.no_rasl_output {
            return Ok(None);
        }
        let new_sequence = irap && state.no_rasl_output;
        // The HDR description lasts for one coded video sequence.
        if new_sequence {
            state.hdr = Hdr::default();
        }
        state.hdr.update(&sei);
        let flushed_by_eos = state.after_eos;
        state.after_eos = false;

        // Picture order count (clause 8.3.1).
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let lsb = header.poc_lsb as i32;
        let msb = if new_sequence {
            0
        } else {
            let prev_lsb = state.prev_tid0_poc & (max_lsb - 1);
            let prev_msb = state.prev_tid0_poc - prev_lsb;
            let msb = if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb.checked_add(max_lsb)
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb.checked_sub(max_lsb)
            } else {
                Some(prev_msb)
            };
            // The order count has 32 bits (clause 8.3.1).
            let Some(msb) = msb else {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "slice_pic_order_cnt_lsb",
                });
            };
            msb
        };
        let poc = msb + lsb;
        if nal.temporal_id == 0 && !nal.is_rasl() && !nal.is_radl() && !nal.is_sub_layer_non_ref() {
            state.prev_tid0_poc = poc;
        }

        // Output of prior pictures at a new sequence (clause C.5.2.2).
        if new_sequence {
            let discard =
                header.no_output_of_prior_pics || (nal.kind == nal::CRA && flushed_by_eos);
            if discard {
                state.dpb.clear();
            } else {
                for p in &mut state.dpb {
                    p.marking = Marking::Unused;
                }
                state.flush(out);
            }
            state.dpb.clear();
        }

        // Reference picture set (clause 8.3.2).
        let mut keep = vec![Marking::Unused; state.dpb.len()];
        let mut lt_curr = Vec::new();
        for lt in &header.long_term {
            let (value, exact) = if lt.msb {
                let Some(value) = poc.checked_add(lt.poc) else {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "delta_poc_msb_cycle_lt",
                    });
                };
                (value, true)
            } else {
                (lt.poc, false)
            };
            let found = state.dpb.iter().position(|p| {
                p.marking != Marking::Unused
                    && if exact {
                        p.poc == value
                    } else {
                        p.poc & (max_lsb - 1) == value
                    }
            });
            if let Some(i) = found {
                keep[i] = Marking::Long;
            }
            if lt.used {
                lt_curr.push((value, found));
            }
        }
        let mut st_lists = [Vec::new(), Vec::new()];
        let rps = &header.st_rps;
        let deltas = [
            (&rps.negative, &rps.negative_used, 0usize),
            (&rps.positive, &rps.positive_used, 1usize),
        ];
        for (values, used, list) in deltas {
            for (&delta, &used) in values.iter().zip(used.iter()) {
                let Some(target) = poc.checked_add(delta) else {
                    return Err(CodecError::Malformed {
                        at_bit: 0,
                        what: "short_term_ref_pic_set",
                    });
                };
                let found = state.dpb.iter().enumerate().position(|(i, p)| {
                    p.marking == Marking::Short && keep[i] != Marking::Long && p.poc == target
                });
                if let Some(i) = found {
                    keep[i] = Marking::Short;
                }
                if used {
                    st_lists[list].push((target, found));
                }
            }
        }
        for (p, mark) in state.dpb.iter_mut().zip(&keep) {
            p.marking = *mark;
        }
        // Generate what is missing (clause 8.3.3), mid-grey and not output.
        let (width, height) = (sps.width as usize, sps.height as usize);
        let resolve =
            |state: &mut State, wanted: Vec<(i32, Option<usize>)>, long: bool| -> Vec<RefPic> {
                wanted
                    .into_iter()
                    .map(|(value, found)| {
                        let index = found.unwrap_or_else(|| {
                            let uid = state.uid();
                            let format = (width, height, sps.chroma(), sps.bit_depth);
                            let frame = state.missing(format, value);
                            state.dpb.push(DpbPic {
                                frame,
                                poc: value,
                                marking: if long { Marking::Long } else { Marking::Short },
                                output: false,
                                uid,
                                meta: None,
                            });
                            state.dpb.len() - 1
                        });
                        let p = &state.dpb[index];
                        RefPic {
                            frame: p.frame.clone(),
                            poc: p.poc,
                            long_term: long,
                            uid: p.uid,
                        }
                    })
                    .collect()
            };
        let [before, after] = st_lists;
        let st_before = resolve(state, before, false);
        let st_after = resolve(state, after, false);
        let lt_curr = resolve(state, lt_curr, true);
        state
            .dpb
            .retain(|p| p.output || p.marking != Marking::Unused);
        // The pictures kept, this one among them, hold no more bytes than
        // the largest buffer a level allows. Missing references share one
        // picture's samples and do not count.
        let kept = 1 + state.dpb.iter().filter(|p| p.meta.is_some()).count() as u64;
        if kept * picture_bytes(&sps) > MAX_DPB_BYTES {
            return Err(CodecError::Limit {
                what: "decoded picture buffer",
            });
        }

        let layout = match &state.layout {
            Some((s, p, l)) if Arc::ptr_eq(s, &sps) && Arc::ptr_eq(p, &pps) => l.clone(),
            _ => {
                let l = Arc::new(Layout::new(&sps, &pps)?);
                state.layout = Some((sps.clone(), pps.clone(), l.clone()));
                l
            }
        };
        let old = lock(&self.shared.pics).pop();
        // The 4×4 maps are a ring of CTB rows unless tiles reorder them.
        let rows = if pps.entropy_sync {
            self.split(true).1
        } else {
            1
        };
        let mask4 = Picture::map_mask(&sps, (!pps.tiles).then_some(rows));
        let pic = Picture::reuse(old, sps.clone(), pps.clone(), layout, (poc, mask4))?;
        let output = header.pic_output && !(nal.is_rasl() && state.no_rasl_output);
        let uid = state.uid();
        let reference = !(nal.is_sub_layer_non_ref() && nal.temporal_id + 1 >= sps.max_sub_layers);
        Ok(Some(Pending {
            pic,
            sps: sps.clone(),
            output,
            reference,
            meta: Meta {
                pts: packet.pts,
                duration: packet.duration,
                timescale: packet.timescale,
                keyframe: irap,
                hdr: state.hdr.or(state.extra_hdr),
                timing: sei.timing(&sps),
                t35: sei.t35,
                sps,
            },
            independent: None,
            slice_addr: 0,
            st_before,
            st_after,
            lt_curr,
            uid,
            slices: Vec::new(),
        }))
    }

    /// The picture's slice segments are all read: its frame enters the
    /// picture buffer (clause C.5.2.3) and its job is made.
    fn finish(&self, state: &mut State, pending: Pending, out: &mut Vec<Bumped>) -> Ready {
        let Pending {
            pic,
            sps,
            output,
            reference,
            meta,
            uid,
            slices,
            ..
        } = pending;
        let (width, height) = (pic.width, pic.height);
        let poc = pic.poc;
        let log2_ctb = u32::from(pic.layout.log2_ctb);
        let form = output.then_some(self.form);
        let row_threads = self.split(pic.pps.entropy_sync).1;
        let ready = if sps.bit_depth == 8 {
            Ready::Eight(make_job(
                &self.shared,
                &self.shared.work8,
                &self.shared.frames.eight,
                AnyRows::Eight,
                (pic, slices, form, row_threads),
                (width, height, log2_ctb, poc, reference),
            ))
        } else {
            Ready::Deep(make_job(
                &self.shared,
                &self.shared.work16,
                &self.shared.frames.deep,
                AnyRows::Deep,
                (pic, slices, form, row_threads),
                (width, height, log2_ctb, poc, reference),
            ))
        };
        state.dpb.push(DpbPic {
            frame: ready.frame().clone(),
            poc,
            marking: Marking::Short,
            output,
            uid,
            meta: Some(Arc::new(meta)),
        });
        let top = usize::from(sps.max_sub_layers.saturating_sub(1)).min(7);
        let reorder = usize::from(sps.max_num_reorder[top]);
        let max_dpb = usize::from(sps.max_dec_pic_buffering[top]);
        state.bump(reorder, max_dpb, out);
        ready
    }

    /// Start the decode of a picture, on a worker or (one thread) here.
    fn start(&mut self, ready: Ready) {
        let bytes = ready.bytes();
        // Keep at most so many pictures decoding. The next starts as soon
        // as any of them is released: done, or down to its last rows with
        // threads to spare.
        let (frames, rows) = self.split(ready.wavefront());
        // With a picture to each thread, one more thread than that decodes
        // at once, so that a core is not left idle while a thread that
        // waited for rows wakes, and up to half as many pictures again wait
        // ready: a picture that waits for the rows of a reference lets one
        // of them run in its place (see `Frame::run`). Rows of a picture on
        // several threads keep one picture to a thread.
        let slots = if rows == 1 && frames > 1 {
            frames + 1
        } else {
            0
        };
        self.shared.frames.set_slots(slots);
        let frames = if slots > 0 {
            frames + frames / 2
        } else {
            frames
        };
        loop {
            let seen = self.shared.frames.released();
            self.running.retain(|(f, _)| !f.is_released());
            let held: u64 = self.running.iter().map(|(_, bytes)| bytes).sum();
            if self.running.is_empty()
                || (self.running.len() < frames && held + bytes <= self.flight_bytes)
            {
                break;
            }
            self.shared.frames.wait_released(seen);
        }
        let shared = self.shared.clone();
        let frame = ready.frame().clone();
        let job: Box<dyn FnOnce() + Send> = match ready {
            Ready::Eight(job) => Box::new(move || {
                if let Some(left) = guarded(job) {
                    shared.give8(left);
                }
            }),
            Ready::Deep(job) => Box::new(move || {
                if let Some(left) = guarded(job) {
                    shared.give16(left);
                }
            }),
        };
        if self.threads <= 1 {
            job();
        } else {
            self.running.push_back((frame, bytes));
            self.workers.run(job);
        }
    }

    /// Bytes of the pictures chosen for output and not yet handed out.
    fn waiting_bytes(&self) -> u64 {
        self.queue.iter().map(|(_, m)| picture_bytes(&m.sps)).sum()
    }

    /// The pictures chosen for output whose jobs have ended, in output
    /// order; with `wait`, every one. Those past [`MAX_FLIGHT_BYTES`] are
    /// waited for in any case. A failed picture ends the run: it is
    /// reported alone, by this call when nothing came before it.
    fn collect(&mut self, wait: bool) -> Result<Vec<(OutSamples, Arc<Meta>)>, CodecError> {
        let mut out = Vec::new();
        while let Some((frame, _)) = self.queue.front() {
            if !wait && !frame.is_done() && self.waiting_bytes() <= self.flight_bytes {
                break;
            }
            if !out.is_empty() && frame.failed() {
                break;
            }
            let Some((frame, meta)) = self.queue.pop_front() else {
                break;
            };
            let done = frame.take_done();
            done.result?;
            match (done.out, &frame.rows) {
                (Some(OutSamples::Later), AnyRows::Deep(rows)) => {
                    let mut o =
                        OutRows::new(&meta.sps, OutForm::Packed, self.shared.spare_packed());
                    o.take_rows(rows);
                    out.push((o.finish(), meta));
                }
                (Some(OutSamples::Later), AnyRows::Eight(_)) | (None, _) => {}
                (Some(samples), _) => out.push((samples, meta)),
            }
        }
        Ok(out)
    }

    fn push_unit(&mut self, packet: &Packet) -> Result<Vec<(OutSamples, Arc<Meta>)>, CodecError> {
        if packet.data.is_empty() {
            return Err(CodecError::InvalidApi {
                what: "empty packet",
            });
        }
        let mut state = self.state.clone();
        let (ready, bumped) = self.parse_unit(&mut state, packet)?;
        if self.threads <= 1 {
            // One thread: the push fails as a whole, the state unchanged.
            let frames: Vec<Arc<Frame>> = ready.iter().map(|r| r.frame().clone()).collect();
            for r in ready {
                self.start(r);
            }
            for f in &frames {
                if f.failed() {
                    f.take_done().result?;
                }
            }
            self.state = state;
        } else {
            self.state = state;
            for r in ready {
                self.start(r);
            }
        }
        self.queue.extend(bumped);
        if self.queue.len() > MAX_WAITING || self.waiting_bytes() > self.flight_bytes {
            // The first is kept, so that the failure is still reported.
            let mut reported = false;
            self.queue
                .retain(|(frame, _)| !frame.failed() || !std::mem::replace(&mut reported, true));
        }
        self.drained = false;
        self.collect(self.threads <= 1)
    }

    fn drain_all(&mut self) -> Result<Vec<(OutSamples, Arc<Meta>)>, CodecError> {
        if self.drained && self.queue.is_empty() {
            return Ok(Vec::new());
        }
        self.drained = true;
        let mut bumped = Vec::new();
        self.state.flush(&mut bumped);
        self.queue.extend(bumped);
        let out = self.collect(true)?;
        self.running.retain(|(f, _)| !f.is_done());
        Ok(out)
    }

    /// Decode one access unit into the pictures the engine takes: each is
    /// one buffer, luma then Cb then Cr with no gap, cropped by the
    /// conformance window, at the depth of the stream. 8-bit samples are
    /// one byte ([`cutlass_decode::PixelFormat::Yuv420p`]); 10-bit and
    /// 12-bit samples are two bytes, low byte first (`Yuv420p10`,
    /// `Yuv420p12`); 9-bit and 11-bit samples are doubled into those
    /// two. The buffer is shared with the decoder, which fills it again
    /// for a later picture once the caller has let it go.
    ///
    /// [`PictureInfo`] holds the range, primaries, transfer, matrix and
    /// their code points, the chroma position and the timing of the VUI,
    /// and the mastering display and light level of the SEI messages in
    /// effect. An alternative transfer characteristics message replaces
    /// the VUI's transfer and its code point. T.35 messages (HDR10+) are
    /// in [`PictureOutput::t35`].
    ///
    /// The same rules as [`VideoDecoder::push`] hold. A decoder is used
    /// through these two methods or through [`VideoDecoder`], not both:
    /// pictures still waiting in the other form are dropped.
    pub fn push_pictures(&mut self, packet: &Packet) -> Result<Vec<HevcPicture>, CodecError> {
        self.form = OutForm::Packed;
        let out = self.push_unit(packet)?;
        self.packed(out)
    }

    /// The pictures still waiting for output, as [`Self::push_pictures`]
    /// returns them.
    pub fn drain_pictures(&mut self) -> Result<Vec<HevcPicture>, CodecError> {
        let out = self.drain_all()?;
        self.packed(out)
    }

    fn packed(&self, out: Vec<(OutSamples, Arc<Meta>)>) -> Result<Vec<HevcPicture>, CodecError> {
        let mut pictures = Vec::with_capacity(out.len());
        for (samples, meta) in out {
            if let Some(picture) = packed_output(samples, &meta, &self.shared)? {
                pictures.push(picture);
            }
        }
        Ok(pictures)
    }

    fn reset_all(&mut self) {
        self.state = State::new();
        self.drained = false;
        self.queue.clear();
        self.running.clear();
        // The extradata parsed when the decoder opened, so it parses again.
        let _ = self.apply_extra();
    }
}

impl Drop for HevcDecoder {
    fn drop(&mut self) {
        // Jobs still running end on their own; the threads then stop.
        self.workers.close();
    }
}

/// Run a job; a panic inside it still ends the picture, so nothing waits
/// for its rows forever.
fn guarded<P: Pixel>(job: Job<P>) -> Option<Leftovers<P>> {
    let frame = job.frame.clone();
    let left = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let frame = job.frame.clone();
        frame.run(|| job.run())
    }))
    .ok();
    if left.is_none() {
        frame.abandon();
    }
    left
}

#[allow(clippy::type_complexity)]
fn make_job<P: Pixel>(
    shared: &Shared,
    works: &Mutex<Vec<Work<P>>>,
    frame_bufs: &Mutex<Vec<cutlass_simd::shared_rows::PlaneBuf<P>>>,
    wrap: fn(Arc<cutlass_simd::shared_rows::SharedRows<P>>) -> AnyRows,
    (pic, slices, output, row_threads): (Picture, Vec<SliceData>, Option<OutForm>, usize),
    (width, height, log2_ctb, poc, reference): (usize, usize, u32, i32, bool),
) -> Job<P> {
    // A ring of row buffers, unless tiles reorder the CTB rows.
    let slots = if pic.pps.tiles {
        usize::MAX
    } else if pic.pps.entropy_sync {
        row_threads + crate::picture::RING
    } else {
        crate::picture::RING
    };
    let work = {
        let mut works = lock(works);
        let format = (pic.sps.chroma(), pic.sps.bit_depth);
        match works
            .iter()
            .position(|w| w.fits((width, height), log2_ctb, slots, format))
        {
            Some(i) => works.swap_remove(i),
            None => Work::new((width, height), log2_ctb, slots, format),
        }
    };
    let staged = crate::job::staged(reference, output, &pic.sps);
    let bufs = (!staged).then(|| crate::frame::free(frame_bufs)).flatten();
    let (frame, writer, col) = Frame::new(
        (width, height, pic.sps.chroma()),
        poc,
        &shared.frames,
        wrap,
        bufs,
        !staged,
    );
    // The frame of an 8-bit picture that is not cropped holds its planes
    // as the packed picture does: it is the output itself.
    let share = output == Some(OutForm::Packed)
        && if P::bytes(&[]).is_some() {
            pic.sps.crop == [0; 4]
        } else {
            !staged
        };
    let spare = (output == Some(OutForm::Packed) && !share)
        .then(|| shared.spare_packed())
        .flatten();
    let out = output
        .filter(|_| !share)
        .map(|form| OutRows::new(&pic.sps, form, spare));
    Job {
        frame,
        pic,
        work,
        writer,
        col,
        slices,
        out,
        share,
        row_threads,
        reference,
    }
}

/// Read a slice segment header. A segment after the first of its picture
/// (`pending`) is read with the parameter sets the picture started with:
/// a set sent again between its segments counts from the next picture on.
fn parse(state: &State, nal: &Nal, pending: Option<&Pending>) -> Result<SliceHeader, CodecError> {
    let lookup = |id: u8| match pending {
        Some(p) if p.pic.pps.id == id => Some(((*p.pic.sps).clone(), (*p.pic.pps).clone())),
        _ => state.sets(id).map(|(s, p)| ((*s).clone(), (*p).clone())),
    };
    let prev = pending.and_then(|p| p.independent.as_ref());
    slice::parse_header(nal, &lookup, prev).map(|(header, _, _)| header)
}

/// Reference picture lists of one slice (clause 8.3.4).
fn ref_lists(pending: &Pending, header: &SliceHeader) -> Result<[Vec<RefPic>; 2], CodecError> {
    if header.slice_type == SliceType::I {
        return Ok([Vec::new(), Vec::new()]);
    }
    let total = pending.st_before.len() + pending.st_after.len() + pending.lt_curr.len();
    if total == 0 {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "inter slice without references",
        });
    }
    let mut lists = [Vec::new(), Vec::new()];
    let count = if header.slice_type == SliceType::B {
        2
    } else {
        1
    };
    for (list, out) in lists.iter_mut().enumerate().take(count) {
        let wanted = header.num_ref_idx[list];
        let size = wanted.max(total);
        let order: [&Vec<RefPic>; 3] = if list == 0 {
            [&pending.st_before, &pending.st_after, &pending.lt_curr]
        } else {
            [&pending.st_after, &pending.st_before, &pending.lt_curr]
        };
        let mut temp = Vec::with_capacity(size);
        while temp.len() < size {
            for part in order {
                for r in part {
                    if temp.len() < size {
                        temp.push(r.clone());
                    }
                }
            }
        }
        for i in 0..wanted {
            let index = match &header.list_entry[list] {
                Some(entries) => *entries.get(i).ok_or(CodecError::Malformed {
                    at_bit: 0,
                    what: "list_entry",
                })? as usize,
                None => i,
            };
            let Some(r) = temp.get(index) else {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "list_entry",
                });
            };
            out.push(r.clone());
        }
    }
    Ok(lists)
}

/// Record one slice segment of the pending picture.
fn add_slice(pending: &mut Pending, nal: Arc<Nal>, header: SliceHeader) -> Result<(), CodecError> {
    if !header.dependent {
        pending.slice_addr = header.segment_address;
        pending.independent = Some(header.clone());
    } else if pending.independent.is_none() {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "dependent slice without a slice",
        });
    }
    if pending.pic.pps.id != header.pps_id {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "pps changed inside a picture",
        });
    }
    let refs = ref_lists(pending, &header)?;
    let poc = pending.pic.poc;
    let no_backward_pred = refs.iter().flatten().all(|r| r.poc <= poc);
    let qp = pending.pic.pps.init_qp + header.qp_delta;
    let slice_type = header.slice_type;
    // Substream starts, from coded offsets to RBSP offsets in the data.
    let start = header.data_offset;
    let Some(data) = nal.rbsp.get(start..) else {
        return Err(CodecError::Truncated {
            at_bit: 0,
            what: "slice data",
        });
    };
    let raw_start = nal.raw_of(start);
    let mut entries = Vec::with_capacity(header.entry_points.len());
    let mut raw = raw_start;
    let mut before = 0;
    for &offset in &header.entry_points {
        raw = raw.saturating_add(offset as usize);
        let at = nal.rbsp_of(raw, &mut before).saturating_sub(start);
        if at > data.len() {
            return Err(CodecError::Truncated {
                at_bit: 0,
                what: "entry point",
            });
        }
        entries.push(at);
    }
    let segment = header.segment_address as usize;
    if segment >= pending.pic.layout.ctb_count() as usize {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "slice runs past the picture",
        });
    }
    pending.pic.slices.push(SliceCtx {
        header,
        refs,
        slice_addr: pending.slice_addr,
        qp,
        no_backward_pred,
    });
    let index = pending.pic.slices.len() - 1;
    if index >= usize::from(u16::MAX) {
        return Err(CodecError::Limit { what: "slices" });
    }
    pending.slices.push(SliceData {
        nal,
        index,
        start,
        entries,
        qp,
        slice_type,
        segment,
    });
    Ok(())
}

/// The output picture, 8-bit and, above 8 bits, the full samples. A
/// 4:2:2 or 4:4:4 picture keeps its samples in the matching buffer, and
/// `picture` is their 8-bit samples subsampled to 4:2:0, cut to an even
/// size.
fn video_output(samples: OutSamples, meta: &Meta) -> Option<VideoOutput> {
    let sps = &meta.sps;
    let [left, right, top, bottom] = sps.crop.map(|v| v as usize);
    let w = (sps.width as usize).checked_sub(left + right)?;
    let h = (sps.height as usize).checked_sub(top + bottom)?;
    let bits = u32::from(sps.bit_depth);
    let OutSamples::Planes { eight, deep } = samples else {
        return None;
    };
    let chroma = sps.chroma();
    let (mut yuv420p10, mut yuv420_high) = (None, None);
    let (mut yuv422, mut yuv422_high) = (None, None);
    let (mut yuv444, mut yuv444_high) = (None, None);
    let (wu, hu) = (w as u32, h as u32);
    let picture = if chroma.is_422() || chroma.is_444() {
        let picture = subsampled(&eight, (w, h), chroma)?;
        match (bits, deep) {
            (8, _) => {
                let [y, u, v] = eight;
                if chroma.is_422() {
                    yuv422 = Yuv422p::try_new(wu, hu, y, u, v).ok();
                } else {
                    yuv444 = Yuv444p::try_new(wu, hu, y, u, v).ok();
                }
            }
            (_, Some([y, u, v])) => {
                if chroma.is_422() {
                    yuv422_high = Yuv422High::try_new(bits as u8, wu, hu, y, u, v).ok();
                } else {
                    yuv444_high = Yuv444High::try_new(bits as u8, wu, hu, y, u, v).ok();
                }
            }
            (_, None) => {}
        }
        picture
    } else {
        let [y, u, v] = eight;
        let picture = Yuv420p::try_new(wu, hu, y, u, v).ok()?;
        match (bits, deep) {
            (10, Some([y, u, v])) => yuv420p10 = Yuv420p10::try_new(wu, hu, y, u, v).ok(),
            (8, _) | (_, None) => {}
            (_, Some([y, u, v])) => {
                yuv420_high = Yuv420High::try_new(bits as u8, wu, hu, y, u, v).ok();
            }
        }
        picture
    };
    let vui = &sps.vui;
    Some(VideoOutput {
        picture,
        yuv420p10,
        yuv420_high,
        yuv422,
        yuv422_high,
        yuv444,
        yuv444_high,
        pts: meta.pts,
        duration: meta.duration,
        timescale: meta.timescale,
        keyframe: meta.keyframe,
        range: vui.range,
        primaries: vui.primaries,
        transfer: meta.transfer(),
        matrix: vui.matrix,
        sample_aspect: vui.sample_aspect,
        timing: vui.timing(),
    })
}

/// The 8-bit 4:2:0 view of 4:2:2 or 4:4:4 planes of `w`×`h` luma
/// samples: luma and every other chroma sample across (and, for 4:4:4,
/// down), the top-left one of each pair, cut to an even size.
fn subsampled(planes: &[Vec<u8>; 3], (w, h): (usize, usize), chroma: Chroma) -> Option<Yuv420p> {
    let (vw, vh) = (w / 2 * 2, h / 2 * 2);
    if vw == 0 || vh == 0 {
        return Yuv420p::try_new(2, 2, vec![0; 4], vec![128], vec![128]).ok();
    }
    let cw = w >> chroma.sub_w;
    let (step_x, step_y) = (2 >> chroma.sub_w, 2 >> chroma.sub_h);
    let mut y = Vec::with_capacity(vw * vh);
    for row in planes[0].chunks_exact(w.max(1)).take(vh) {
        y.extend_from_slice(row.get(..vw)?);
    }
    let pick = |plane: &[u8]| -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(vw / 2 * (vh / 2));
        for row in 0..vh / 2 {
            let line = plane.get(row * step_y * cw..)?;
            out.extend((0..vw / 2).filter_map(|col| line.get(col * step_x).copied()));
        }
        (out.len() == vw / 2 * (vh / 2)).then_some(out)
    };
    let (u, v) = (pick(&planes[1])?, pick(&planes[2])?);
    Yuv420p::try_new(vw as u32, vh as u32, y, u, v).ok()
}

/// A picture as the engine takes it, with what the stream says about
/// fields, which [`PictureOutput`] has no place for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HevcPicture {
    /// The samples at the stream's own depth and their description: see
    /// [`HevcDecoder::push_pictures`].
    pub picture: PictureOutput,
    /// `pic_struct` and its neighbours from the picture timing SEI message
    /// of this picture, when the stream sends them.
    pub timing: Option<PicTiming>,
}

/// What the stream says about a picture of `width` by `height` samples:
/// range, colour and timing from the VUI, the HDR description from SEI.
fn picture_info(meta: &Meta, width: u32, height: u32) -> PictureInfo {
    let vui = &meta.sps.vui;
    let (pixel, _) = packed_format(meta.sps.bit_depth, meta.sps.chroma());
    let mut info = PictureInfo::new(width, height, pixel, vui.primaries, meta.transfer());
    info.matrix = vui.matrix;
    info.range = vui.range;
    info.chroma_position = match vui.chroma_loc {
        0 => ChromaSamplePosition::Vertical,
        2 => ChromaSamplePosition::Colocated,
        _ => ChromaSamplePosition::Unknown,
    };
    info.cicp_primaries = vui.cicp[0];
    info.cicp_transfer = meta.transfer_code();
    info.cicp_matrix = vui.cicp[2];
    info.num_units_in_display_tick = vui.num_units;
    info.time_scale = vui.time_scale;
    info.content_light = meta.hdr.light;
    info.mastering_display = meta.hdr.mastering;
    info
}

/// The engine's packed picture.
fn packed_output(
    samples: OutSamples,
    meta: &Meta,
    shared: &Shared,
) -> Result<Option<HevcPicture>, CodecError> {
    let bytes = match samples {
        OutSamples::Packed(bytes) => {
            let bytes = Arc::new(bytes);
            shared.keep_packed(&bytes);
            bytes
        }
        OutSamples::Shared(bytes) => bytes,
        OutSamples::Planes { .. } | OutSamples::Later => return Ok(None),
    };
    let sps = &meta.sps;
    let [left, right, top, bottom] = sps.crop.map(|v| v as usize);
    let w = (sps.width as usize).saturating_sub(left + right);
    let h = (sps.height as usize).saturating_sub(top + bottom);
    let picture = PictureOutput::cpu_shared(
        picture_info(meta, w as u32, h as u32),
        bytes,
        meta.pts,
        meta.timescale,
    )?;
    let picture = if meta.t35.is_empty() {
        picture
    } else {
        picture.with_t35(meta.t35.clone())
    };
    Ok(Some(HevcPicture {
        picture,
        timing: meta.timing,
    }))
}

impl VideoDecoder for HevcDecoder {
    fn codec(&self) -> CodecId {
        CodecId::Hevc
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<VideoOutput>, CodecError> {
        self.form = OutForm::Planes;
        let out = self.push_unit(packet)?;
        Ok(out
            .into_iter()
            .filter_map(|(s, m)| video_output(s, &m))
            .collect())
    }

    fn drain(&mut self) -> Result<Vec<VideoOutput>, CodecError> {
        let out = self.drain_all()?;
        Ok(out
            .into_iter()
            .filter_map(|(s, m)| video_output(s, &m))
            .collect())
    }

    fn reset(&mut self) {
        self.reset_all();
    }
}

pub fn register_decoders(factory: &mut DecodeFactory) {
    factory.register(CodecId::Hevc, open_registered);
    factory.register_video(CodecId::Hevc, open_decoder);
}

fn open_decoder(params: &CodecParams) -> Result<Box<dyn VideoDecoder>, CodecError> {
    Ok(Box::new(HevcDecoder::open(params)?))
}

fn open_registered(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    let inner = HevcDecoder::open(params)?;
    Ok(Box::new(AccessDecoder { inner }))
}

/// The engine's decoder. It returns one packed picture per displayed
/// frame, as [`HevcDecoder::push_pictures`] makes it.
struct AccessDecoder {
    inner: HevcDecoder,
}

impl Decoder for AccessDecoder {
    fn codec(&self) -> CodecId {
        CodecId::Hevc
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        let pictures = self.inner.push_pictures(packet)?;
        Ok(pictures
            .into_iter()
            .map(|p| Output::Picture(p.picture))
            .collect())
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        let pictures = self.inner.drain_pictures()?;
        Ok(pictures
            .into_iter()
            .map(|p| Output::Picture(p.picture))
            .collect())
    }

    fn reset(&mut self) {
        self.inner.reset_all();
    }
}

#[allow(dead_code)]
fn _assert_send() {
    fn send<T: Send>() {}
    send::<Job<u8>>();
    send::<Job<u16>>();
}

#[cfg(test)]
mod tests {
    use super::{Chroma, HevcDecoder, MAX_WAITING, State};
    use cutlass_decode::{CodecId, CodecParams, Packet};
    use std::sync::Arc;

    #[test]
    fn missing_references_of_one_format_share_their_samples() {
        let mut state = State::new();
        let format = (64, 48, Chroma::YUV420, 8);
        let a = state.missing(format, -1);
        let b = state.missing(format, -2);
        assert_eq!((a.poc, b.poc), (-1, -2));
        assert!(Arc::ptr_eq(&a.col, &b.col));
        assert_eq!(a.rows_published(), usize::MAX);
        // Another depth has samples of its own, and nothing is kept once
        // no picture holds it.
        let deep = state.missing((64, 48, Chroma::YUV420, 10), -3);
        assert!(!Arc::ptr_eq(&a.col, &deep.col));
        drop((a, b, deep));
        assert!(
            state
                .grey
                .is_some_and(|(_, frame)| frame.upgrade().is_none())
        );
    }

    #[test]
    fn pictures_in_flight_hold_bounded_bytes() {
        // One 8-bit 4:2:0 picture of 64x320, which stands for a large one:
        // each is started and waited for by its bytes, not its number.
        let data = include_bytes!("../tests/fixtures/wavefront-slices.hevc");
        let picture = 64 * 320 * 3 / 2;
        let params = CodecParams::video(CodecId::Hevc, 0, 0);
        for limit in [0, picture, 3 * picture] {
            let mut decoder = HevcDecoder::open_with_threads(&params, 16).unwrap();
            decoder.flight_bytes = limit;
            let mut got = 0;
            for n in 0..60 {
                let packet = Packet::video(data.to_vec(), n, 1, 30, true);
                got += decoder.push_pictures(&packet).unwrap().len();
                assert!(decoder.waiting_bytes() <= limit, "push {n}, limit {limit}");
                let most = (limit / picture).max(1) as usize;
                assert!(
                    decoder.running.len() <= most,
                    "push {n}, limit {limit}: {} running",
                    decoder.running.len()
                );
            }
            got += decoder.drain_pictures().unwrap().len();
            assert_eq!(got, 60);
        }
    }

    #[test]
    fn a_failed_picture_is_reported_however_little_may_wait() {
        let broken = include_bytes!("../tests/fixtures/wavefront-broken-row.hevc");
        let params = CodecParams::video(CodecId::Hevc, 0, 0);
        let mut decoder = HevcDecoder::open_with_threads(&params, 4).unwrap();
        decoder.flight_bytes = 0;
        for n in 0..20 {
            let packet = Packet::video(broken.to_vec(), n, 1, 30, true);
            assert!(decoder.push_pictures(&packet).is_err(), "push {n}");
        }
    }

    #[test]
    fn failed_pictures_do_not_pile_up() {
        // Its headers are good and its slice data is broken.
        let picture = include_bytes!("../tests/fixtures/wavefront-broken-row.hevc");
        let packet = picture.repeat(20);
        let params = CodecParams::video(CodecId::Hevc, 0, 0);
        let mut decoder = HevcDecoder::open_with_threads(&params, 4).unwrap();
        for n in 0..40 {
            let packet = Packet::video(packet.clone(), n, 1, 30, true);
            let _ = decoder.push_pictures(&packet);
            // Those still decoding come on top.
            assert!(decoder.queue.len() <= MAX_WAITING + 20, "push {n}");
        }
    }
}
