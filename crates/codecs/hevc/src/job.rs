//! The decode of one picture: its slice segments, the loop filters run one
//! CTB row behind reconstruction, and the final rows and motion published
//! to the pictures that reference this one as they become final.

use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::{Arc, Mutex};

use cutlass_decode::{CodecError, PixelFormat};
use cutlass_pool::Rows;
use cutlass_simd::shared_rows::{RowsWriter, SharedRows};

use crate::cabac::Cabac;
use crate::ctu::{Cu, SliceDecoder, Wave};
use crate::frame::{Done, Frame, OutSamples};
use crate::nal::Nal;
use crate::picture::{ColMv, Picture, Work};
use crate::pixel::{AnyRows, Pixel};
use crate::ps::{Chroma, Sps};
use crate::slice::SliceType;

/// One slice segment of the picture, ready to decode.
pub struct SliceData {
    pub nal: Arc<Nal>,
    /// Index into the picture's slices.
    pub index: usize,
    /// Where the slice data starts in the RBSP.
    pub start: usize,
    /// Substream starts, from `start`.
    pub entries: Vec<usize>,
    pub qp: i32,
    pub slice_type: SliceType,
    pub segment: usize,
}

/// How the output picture is handed back.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OutForm {
    Packed,
    Planes,
}

/// The format of the packed picture for samples of `bit_depth` bits with
/// chroma laid out as `chroma` (monochrome as 4:2:0, its chroma
/// mid-grey), and how far each sample is shifted up to fill it. 10 and
/// 12 bits are returned as they are. 9 and 11 bits have no format of
/// their own and take the next one, each sample doubled: for studio swing
/// that is the same level exactly (black 32 of 9 bits is black 64 of 10),
/// for full swing white comes out one code low (1022 for 511).
pub fn packed_format(bit_depth: u8, chroma: Chroma) -> (PixelFormat, u32) {
    let [eight, ten, twelve] = if chroma.is_444() {
        [
            PixelFormat::Yuv444p,
            PixelFormat::Yuv444p10,
            PixelFormat::Yuv444p12,
        ]
    } else if chroma.is_422() {
        [
            PixelFormat::Yuv422p,
            PixelFormat::Yuv422p10,
            PixelFormat::Yuv422p12,
        ]
    } else {
        [
            PixelFormat::Yuv420p,
            PixelFormat::Yuv420p10,
            PixelFormat::Yuv420p12,
        ]
    };
    match bit_depth {
        9 => (ten, 1),
        10 => (ten, 0),
        11 => (twelve, 1),
        12 => (twelve, 0),
        _ => (eight, 0),
    }
}

/// Samples as the little-endian byte pairs of a packed picture, each
/// shifted up by `up` bits.
#[inline(always)]
fn pack16(dst: &mut [u8], words: &[u16], up: u32) {
    let pairs = dst.as_chunks_mut::<2>().0;
    if up == 0 {
        // 10 and 12 bits: a plain copy on a little-endian machine.
        for (o, &s) in pairs.iter_mut().zip(words) {
            *o = s.to_le_bytes();
        }
    } else {
        for (o, &s) in pairs.iter_mut().zip(words) {
            *o = (s << up).to_le_bytes();
        }
    }
}

/// Whether a picture of samples above 8 bits is decoded with no samples
/// in its frame: no later picture references it, and its output is the
/// packed picture, uncropped, which its final rows are copied into as
/// they come. The frame's rows are then published empty, in step.
pub fn staged(reference: bool, form: Option<OutForm>, sps: &Sps) -> bool {
    !reference && form == Some(OutForm::Packed) && sps.crop == [0; 4] && sps.bit_depth > 8
}

/// A picture to decode.
pub struct Job<P> {
    pub frame: Arc<Frame>,
    pub pic: Picture,
    pub work: Work<P>,
    pub writer: RowsWriter<P>,
    pub col: RowsWriter<ColMv>,
    pub slices: Vec<SliceData>,
    /// The output, when the picture is output. It is made on the thread
    /// that takes the pictures and frees them: the allocator then hands
    /// the same memory from picture to picture instead of giving it back
    /// to the system and taking it again, page by page.
    pub out: Option<OutRows>,
    /// The picture is output from its frame's own samples, shared
    /// ([`OutSamples::Shared`]) or, deeper, shifted down when it is taken
    /// ([`OutSamples::Later`]), and `out` is `None`.
    pub share: bool,
    /// Threads for the rows of a wavefront slice segment.
    pub row_threads: usize,
    /// Whether a later picture may reference this one. When not, its final
    /// samples need only reach the output.
    pub reference: bool,
}

/// What a finished job gives back for the next pictures.
pub struct Leftovers<P> {
    pub pic: Picture,
    pub work: Work<P>,
}

impl<P: Pixel> Job<P> {
    /// Decode the picture, publish every row, and record the result on the
    /// frame. Returns the buffers to reuse.
    pub fn run(self) -> Leftovers<P> {
        let Self {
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
        } = self;
        // A picture no other references, of 8-bit samples and not cropped,
        // has its final rows written straight to the output.
        let direct = staged(reference, out.as_ref().map(|o| o.form), &pic.sps)
            || (!reference
                && out.is_some()
                && pic.sps.crop == [0; 4]
                && P::of_bytes_mut(&mut []).is_some());
        let pipe = Pipeline::new(&pic, &work, &frame, writer, col, (out, direct));
        let mut result = Ok(());
        for (i, slice) in slices.iter().enumerate() {
            let last = i + 1 == slices.len();
            let before = i.checked_sub(1).map(|b| slices[b].segment);
            if let Err(e) = pipe.pass_missing(before, slice.segment) {
                result = Err(e);
                break;
            }
            if let Err(e) = decode_slice(&pic, &work, &pipe, slice, (row_threads, last)) {
                result = Err(e);
                break;
            }
        }
        let (writer, out) = pipe.finish();
        let out = match &frame.rows {
            AnyRows::Eight(rows) if share => rows.whole().map(OutSamples::Shared),
            AnyRows::Deep(_) if share => Some(OutSamples::Later),
            _ => out.map(OutRows::finish),
        };
        drop(writer);
        frame.finish(Done { result, out });
        Leftovers { pic, work }
    }
}

/// The cropped output samples of a picture, taken a band of rows at a
/// time as its final rows are published, while they are still in cache.
/// Packed output is one buffer of the picture's full size, its three planes
/// one after another, each row written in its place, a sample above 8
/// bits as two bytes, low byte first; it is a buffer of an
/// earlier picture when its holders have let it go (see
/// [`crate::dec::HevcDecoder`]), and every byte of it is written again.
/// Planes grow a band at a time.
pub struct OutRows {
    form: OutForm,
    /// Bits above 8 per sample.
    shift: u32,
    /// Bytes per packed sample: 2 above 8 bits.
    bytes: usize,
    /// Bits a packed sample above 8 bits is shifted up by (see
    /// [`packed_format`]).
    up: u32,
    /// Left column, top row, width and height of each cropped plane.
    crop: [(usize, usize, usize, usize); 3],
    /// Rows of each cropped plane taken.
    next: [usize; 3],
    /// Packed: the three planes in the first buffer. Planes: one each.
    eight: [Vec<u8>; 3],
    deep: Option<[Vec<u16>; 3]>,
}

impl OutRows {
    /// `spare`: a buffer of an earlier packed picture, to fill again.
    pub fn new(sps: &Sps, form: OutForm, spare: Option<Vec<u8>>) -> Self {
        let width = sps.width as usize;
        let height = sps.height as usize;
        let [left, right, top, bottom] = sps.crop.map(|v| v as usize);
        let w = width.saturating_sub(left + right);
        let h = height.saturating_sub(top + bottom);
        let chroma = sps.chroma();
        let (sw, sh) = (chroma.sub_w, chroma.sub_h);
        let crop = [
            (left, top, w, h),
            (left >> sw, top >> sh, w >> sw, h >> sh),
            (left >> sw, top >> sh, w >> sw, h >> sh),
        ];
        let shift = u32::from(sps.bit_depth) - 8;
        let size = |c: usize| crop[c].2 * crop[c].3;
        let bytes = if form == OutForm::Packed && shift > 0 {
            2
        } else {
            1
        };
        let total = (size(0) + size(1) + size(2)) * bytes;
        let eight = match form {
            OutForm::Packed => [
                spare
                    .filter(|b| b.len() == total)
                    .unwrap_or_else(|| vec![0; total]),
                Vec::new(),
                Vec::new(),
            ],
            OutForm::Planes => std::array::from_fn(|c| Vec::with_capacity(size(c))),
        };
        let deep = (form == OutForm::Planes && shift > 0)
            .then(|| std::array::from_fn(|c| Vec::with_capacity(size(c))));
        Self {
            form,
            shift,
            bytes,
            up: packed_format(sps.bit_depth, chroma).1,
            crop,
            next: [0; 3],
            eight,
            deep,
        }
    }

    /// Rows `from..from + n` of plane `c`, to write: in place for packed
    /// output, appended for planes.
    fn rows_mut(&mut self, c: usize, from: usize, n: usize) -> &mut [u8] {
        let w = self.crop[c].2 * self.bytes;
        match self.form {
            OutForm::Packed => {
                let base: usize = self.crop[..c].iter().map(|&(_, _, w, h)| w * h).sum();
                let base = base * self.bytes;
                &mut self.eight[0][base + from * w..base + (from + n) * w]
            }
            OutForm::Planes => {
                let plane = &mut self.eight[c];
                plane.resize((from + n) * w, 0);
                &mut plane[from * w..]
            }
        }
    }

    /// Take the cropped rows published since the last call.
    fn take<P: Pixel>(&mut self, writer: &RowsWriter<P>) {
        self.take_rows(writer.shared());
    }

    /// [`Self::take`] from the rows themselves.
    pub fn take_rows<P: Pixel>(&mut self, shared: &SharedRows<P>) {
        for c in 0..3 {
            let (x0, y0, w, h) = self.crop[c];
            let next = self.next[c];
            if next >= h || w == 0 {
                continue;
            }
            let Some((rows, stride, have)) = shared.rows_from(c, y0 + next) else {
                continue;
            };
            let n = have.saturating_sub(y0 + next).min(h - next);
            let (shift, up, wide) = (self.shift, self.up, self.bytes == 2);
            let dst = self.rows_mut(c, next, n);
            let row = |i: usize| &rows[i * stride + x0..i * stride + x0 + w];
            if x0 == 0
                && w == stride
                && let Some(bytes) = P::bytes(rows.get(..n * w).unwrap_or_default())
                && bytes.len() == dst.len()
            {
                // Uncropped rows lie end to end on both sides: one copy.
                dst.copy_from_slice(bytes);
            } else if P::bytes(&[]).is_some() {
                for (i, out) in dst.chunks_exact_mut(w).enumerate() {
                    if let Some(bytes) = P::bytes(row(i)) {
                        out.copy_from_slice(bytes);
                    }
                }
            } else if wide {
                // Deeper samples of a packed picture, as they are.
                cutlass_simd::wide::wide(
                    #[inline(always)]
                    || {
                        for (i, out) in dst.chunks_exact_mut(2 * w).enumerate() {
                            if let Some(words) = P::words(row(i)) {
                                pack16(out, words, up);
                            }
                        }
                    },
                );
            } else {
                // Deeper samples as the 8-bit plane beside the full ones,
                // which `VideoOutput` defines as each sample shifted
                // down: compiled for AVX2 where the CPU has it.
                cutlass_simd::wide::wide(
                    #[inline(always)]
                    || {
                        for (i, out) in dst.chunks_exact_mut(w).enumerate() {
                            if let Some(words) = P::words(row(i)) {
                                for (o, &s) in out.iter_mut().zip(words) {
                                    *o = (s >> shift) as u8;
                                }
                            }
                        }
                    },
                );
            }
            if let Some(deep) = &mut self.deep {
                for i in 0..n {
                    if let Some(words) = P::words(row(i)) {
                        deep[c].extend_from_slice(words);
                    }
                }
            }
            self.next[c] += n;
        }
    }

    /// The next `lines` rows of each plane, to write in place (the
    /// picture uncropped, its samples 8-bit): the rows a band of final
    /// samples fills.
    fn band_mut<P: Pixel>(&mut self, lines: [usize; 3]) -> Option<[&mut [P]; 3]> {
        let [y, u, v] = self.band_bytes(lines);
        Some([
            P::of_bytes_mut(y)?,
            P::of_bytes_mut(u)?,
            P::of_bytes_mut(v)?,
        ])
    }

    /// [`Self::band_mut`] as bytes, for samples of any depth: two bytes
    /// each in a packed picture above 8 bits.
    fn band_bytes(&mut self, lines: [usize; 3]) -> [&mut [u8]; 3] {
        let (mut crop, next) = (self.crop, self.next);
        for plane in &mut crop {
            plane.2 *= self.bytes;
        }
        let mut taken = [0; 3];
        for c in 0..3 {
            taken[c] = lines[c].min(crop[c].3 - next[c]);
            self.next[c] += taken[c];
            if self.form == OutForm::Planes {
                self.eight[c].resize((next[c] + taken[c]) * crop[c].2, 0);
            }
        }
        let rows = |c: usize| next[c] * crop[c].2..(next[c] + taken[c]) * crop[c].2;
        // Clearing the band first brings its lines into cache without
        // reading them, before the filters store into every sample.
        let [y, u, v] = match self.form {
            OutForm::Packed => {
                let (y, rest) = self.eight[0].split_at_mut(crop[0].2 * crop[0].3);
                let (u, v) = rest.split_at_mut(crop[1].2 * crop[1].3);
                [y, u, v]
            }
            OutForm::Planes => {
                let [y, u, v] = &mut self.eight;
                [&mut y[..], &mut u[..], &mut v[..]]
            }
        };
        let (y, u, v) = (&mut y[rows(0)], &mut u[rows(1)], &mut v[rows(2)]);
        if self.form == OutForm::Packed && self.bytes == 1 {
            for band in [&mut *y, &mut *u, &mut *v] {
                band.fill(0);
            }
        }
        [y, u, v]
    }

    /// The samples; for planes, rows never published are zeros.
    pub fn finish(mut self) -> OutSamples {
        match self.form {
            OutForm::Packed => {
                let [bytes, _, _] = self.eight;
                OutSamples::Packed(bytes)
            }
            OutForm::Planes => {
                for c in 0..3 {
                    let (_, _, w, h) = self.crop[c];
                    self.eight[c].resize(w * h, 0);
                    if let Some(deep) = &mut self.deep {
                        deep[c].resize(w * h, 0);
                    }
                }
                OutSamples::Planes {
                    eight: self.eight,
                    deep: self.deep,
                }
            }
        }
    }
}

/// Decode one slice segment: on this thread, or a worker for each CTB row
/// of a wavefront segment.
fn decode_slice<P: Pixel>(
    pic: &Picture,
    work: &Work<P>,
    pipe: &Pipeline<'_, P>,
    slice: &SliceData,
    (threads, last): (usize, bool),
) -> Result<(), CodecError> {
    let Some(data) = slice.nal.rbsp.get(slice.start..) else {
        return Err(CodecError::Truncated {
            at_bit: 0,
            what: "slice data",
        });
    };
    let job = SliceJob {
        index: slice.index,
        data,
        entries: &slice.entries,
        qp: slice.qp,
        slice_type: slice.slice_type,
    };
    let layout = &pic.layout;
    let ctb_w = layout.ctb_width as usize;
    let segment = slice.segment;
    let first_row = segment / ctb_w;
    let rows = slice.entries.len() + 1;
    let wavefront = threads > 1
        && pic.pps.entropy_sync
        && !pic.pps.tiles
        && segment.is_multiple_of(ctb_w)
        && rows > 1
        && first_row + rows <= layout.ctb_height as usize;
    if !wavefront {
        let result = job
            .decoder(pic, work, pipe, first_row, None, 0, None)
            .decode();
        pipe.nudge(None);
        return result;
    }
    // One worker for each CTB row of the segment. The last decodes every
    // row below too, where the segment may go on without entry points.
    let gates: Vec<Rows> = (0..rows).map(|_| Rows::new(ctb_w as u32)).collect();
    // In the picture's last segment, a worker without a row left frees
    // its thread for the next picture.
    let idle = || {
        if last {
            pipe.frame.release();
        }
    };
    let results = in_parallel(rows, threads, idle, |r| {
        let _done = RowDone(&gates[r], pipe);
        let wave = Wave {
            row: first_row + r,
            above: r.checked_sub(1).map(|above| &gates[above]),
            mine: &gates[r],
            row_only: r + 1 < rows,
        };
        let start = (r > 0).then_some((first_row + r) * ctb_w);
        if !pipe.wait_slot(first_row + r) {
            // The row that failed holds the error.
            return Ok(());
        }
        let result = job
            .decoder(
                pic,
                work,
                pipe,
                first_row + r,
                start,
                r.saturating_sub(1),
                Some(wave),
            )
            .decode();
        if result.is_err() {
            pipe.row_failed();
        }
        pipe.nudge(None);
        result
    });
    results.into_iter().collect()
}

/// Run `count` pieces on up to `threads` threads, this one among them,
/// each thread taking the next piece in order. Results in index order.
/// `idle` runs once, when the first thread finds no piece left.
fn in_parallel<T: Send>(
    count: usize,
    threads: usize,
    idle: impl Fn() + Sync,
    work: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let threads = threads.min(count);
    if threads <= 1 {
        return (0..count).map(&work).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let run = || {
        let mut done = Vec::new();
        loop {
            let index = next.fetch_add(1, SeqCst);
            if index >= count {
                if index == count {
                    idle();
                }
                break;
            }
            done.push((index, work(index)));
        }
        done
    };
    let mut paired = std::thread::scope(|scope| {
        let joins: Vec<_> = (1..threads).map(|_| scope.spawn(run)).collect();
        let mut paired = run();
        for join in joins {
            match join.join() {
                Ok(done) => paired.extend(done),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        paired
    });
    paired.sort_by_key(|(index, _)| *index);
    paired.into_iter().map(|(_, value)| value).collect()
}

/// Marks a row worker's row finished however it stops, so the row below
/// never waits for a worker that has returned, nor a row further down for
/// samples a worker that panicked did not make.
struct RowDone<'a, 'p, P: Pixel>(&'a Rows, &'a Pipeline<'p, P>);

impl<P: Pixel> Drop for RowDone<'_, '_, P> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.1.row_failed();
        }
        self.0.report_through(u32::MAX);
    }
}

/// What every worker of one slice segment starts from.
struct SliceJob<'a> {
    index: usize,
    data: &'a [u8],
    entries: &'a [usize],
    qp: i32,
    slice_type: SliceType,
}

impl<'a> SliceJob<'a> {
    #[allow(clippy::too_many_arguments)]
    fn decoder<'p, P: Pixel>(
        &self,
        pic: &'p Picture,
        work: &'p Work<P>,
        pipe: &'p Pipeline<'p, P>,
        row: usize,
        start_rs: Option<usize>,
        next_entry: usize,
        wave: Option<Wave<'p>>,
    ) -> SliceDecoder<'p, 'p, P>
    where
        'a: 'p,
    {
        let qp = self.qp;
        let row = row.min(work.count.saturating_sub(1));
        SliceDecoder {
            pic,
            work,
            out: work.band(row),
            pipe,
            start_rs,
            wave,
            slice: self.index,
            sps: &pic.sps,
            pps: &pic.pps,
            chroma: pic.sps.chroma(),
            cabac: Cabac::new(self.data, [0; 256]),
            data: self.data,
            entries: self.entries.to_vec(),
            next_entry,
            qp_y: qp,
            qp_pred: qp,
            last_qp: qp,
            first_qg: true,
            qp_delta_coded: false,
            qp_delta: 0,
            cu: Cu::default(),
            coeffs: [0; 32 * 32],
            res: [0; 32 * 32],
            pred: [[0; 64 * 64]; 2],
            ctb_x: 0,
            ctb_y: 0,
            ctb_rs: 0,
            ctb_near: [false; 3],
            merge_2nx2n: false,
            slice_type: self.slice_type,
            mc: crate::mc::Scratch::default(),
            seen_rows: [[0; 16]; 2],
            seen_motion: std::cell::Cell::new(0),
        }
    }
}

/// The loop filters and the publication of one picture, run behind its
/// reconstruction. Every CTB reconstructed is counted; a CTB row whose
/// CTBs are all in has its motion published and is deblocked, and once
/// the row below is deblocked it gets SAO and its final samples are
/// published.
///
/// Reconstruction calls [`Self::ctb_done`] while it holds the lock of its
/// own CTB row, so the filters never wait for the pipeline's lock there:
/// whoever holds it does the work any other thread made ready.
pub struct Pipeline<'p, P> {
    pic: &'p Picture,
    work: &'p Work<P>,
    frame: &'p Frame,
    /// CTBs reconstructed in each CTB row.
    counts: Vec<AtomicU32>,
    dirty: AtomicBool,
    /// A row worker failed: rows below it may never be filtered, so
    /// nothing waits for them, and no row takes the buffer of one.
    failed: AtomicBool,
    state: Mutex<PipeState<P>>,
}

struct PipeState<P> {
    writer: RowsWriter<P>,
    col: RowsWriter<ColMv>,
    /// CTB rows whose motion is published.
    motion: usize,
    /// CTB rows deblocked.
    deblocked: usize,
    /// CTB rows with their final samples published.
    finals: usize,
    /// The output samples taken so far, when the picture is output.
    out: Option<OutRows>,
    /// SAO writes the final rows to `out` instead of the frame, whose rows
    /// no picture reads (they are published all the same, in step).
    direct: bool,
    /// For samples above 8 bits written to `out`: a band of them, copied
    /// from here (the frame then holds no samples).
    stage: [Vec<P>; 3],
}

impl<'p, P: Pixel> Pipeline<'p, P> {
    fn new(
        pic: &'p Picture,
        work: &'p Work<P>,
        frame: &'p Frame,
        writer: RowsWriter<P>,
        col: RowsWriter<ColMv>,
        (out, direct): (Option<OutRows>, bool),
    ) -> Self {
        Self {
            pic,
            work,
            frame,
            counts: (0..work.count).map(|_| AtomicU32::new(0)).collect(),
            dirty: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            state: Mutex::new(PipeState {
                writer,
                col,
                motion: 0,
                deblocked: 0,
                finals: 0,
                out,
                direct,
                stage: Default::default(),
            }),
        }
    }

    fn complete(&self, row: usize) -> bool {
        self.counts
            .get(row)
            .is_some_and(|c| c.load(SeqCst) >= self.pic.layout.ctb_width)
    }

    /// CTB `rs` is reconstructed, by a thread that holds the lock of its
    /// CTB row.
    pub fn ctb_done(&self, rs: usize) {
        let row = rs / self.pic.layout.ctb_width as usize;
        let Some(count) = self.counts.get(row) else {
            return;
        };
        if count.fetch_add(1, SeqCst) + 1 < self.pic.layout.ctb_width {
            return;
        }
        self.nudge(Some(row));
    }

    /// The CTBs between the slice segment that started at `before` and the
    /// one about to start at `segment` that no slice segment brought (one
    /// was lost) will not come: count them, so that the filters pass them
    /// and no row waits for them. Slice segments come in decoding order
    /// (clause 7.4.2.4.5); one that goes back is refused, as the rows it
    /// names are filtered and their buffers in use again. Called between
    /// slice segments, when no thread decodes a row.
    fn pass_missing(&self, before: Option<usize>, segment: usize) -> Result<(), CodecError> {
        let layout = &self.pic.layout;
        let at = |rs: usize| layout.rs_to_ts.get(rs).copied();
        if before.is_some_and(|b| at(segment) <= at(b)) {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "slice segments out of order",
            });
        }
        // Tiles bring the CTBs of a row apart, and each row then has a
        // buffer of its own.
        if self.pic.pps.tiles {
            return Ok(());
        }
        let mut missing = false;
        for rs in before.unwrap_or(0)..segment {
            if self.pic.ctb_slice[rs].load(Relaxed) == u16::MAX {
                self.counts[rs / layout.ctb_width as usize].fetch_add(1, SeqCst);
                missing = true;
            }
        }
        if missing {
            self.nudge(None);
        }
        Ok(())
    }

    /// Wait until the row buffer of CTB row `row` is free: the final
    /// samples of the row that used it last, and of the row below that
    /// one, whose filters read it, are out. With the rows on as many
    /// threads as the ring has room for, they are by the time `row`
    /// starts; this holds the order if a thread is late. The caller holds
    /// no row buffer, so whoever filters is never kept waiting by it.
    ///
    /// False when a row worker failed and the buffer will not come free:
    /// its row still waits for the filters, which would find another row
    /// in it, or block on it for good. `row` must then not be decoded.
    #[must_use]
    pub fn wait_slot(&self, row: usize) -> bool {
        self.nudge(None);
        let slots = self.work.rows.len();
        if slots >= self.work.count || row < slots {
            return true;
        }
        let ctb = 1usize << self.work.log2_ctb;
        // The band of the row below the one that used the buffer last
        // reads it; that band ends `HOLD` lines short of its row.
        let upto = ((row + 2 - slots) * ctb).saturating_sub(crate::filter::HOLD);
        self.frame.wait_rows_or(upto, &self.failed)
    }

    /// A row worker failed: release whoever waits for a row buffer.
    pub fn row_failed(&self) {
        self.failed.store(true, SeqCst);
        self.frame.notify();
    }

    /// Run what is ready, except what touches CTB row `held`, whose lock
    /// the calling thread holds. A thread that lets a row go nudges again.
    pub fn nudge(&self, held: Option<usize>) {
        self.dirty.store(true, SeqCst);
        while let Ok(mut state) = self.state.try_lock() {
            self.dirty.store(false, SeqCst);
            self.advance(&mut state, false, held);
            drop(state);
            if !self.dirty.load(SeqCst) {
                break;
            }
        }
    }

    /// Run what is ready. `end`: reconstruction has stopped, so every row
    /// is filtered whether or not the row below came in.
    fn advance(&self, st: &mut PipeState<P>, end: bool, held: Option<usize>) {
        let touches = |lo: usize, hi: usize| held.is_some_and(|h| h + 1 >= lo && h <= hi);
        let rows = self.work.count;
        let ctb = 1usize << self.work.log2_ctb;
        let mut moved = false;
        while st.motion < rows && (end || self.complete(st.motion)) {
            self.motion_row(st, st.motion);
            st.motion += 1;
            let upto = if st.motion == rows {
                usize::MAX
            } else {
                st.motion * ctb
            };
            st.col.publish(upto);
            moved = true;
        }
        loop {
            let d = st.deblocked;
            // Row `d` is deblocked once it is reconstructed and its motion
            // kept: the row below reads the line above it from the copy
            // saved before the filters (`Samples::above`), never the row
            // itself, so the filters follow reconstruction by one row and
            // find its samples still in cache. The motion goes first
            // because publishing the row frees its place in the 4×4 maps,
            // and a row that came in after the motion loop above has not
            // been kept yet. (`motion` passes only complete rows.)
            if d < st.motion && !touches(d, d) {
                self.pic.deblock_row(self.work, d);
                st.deblocked += 1;
                continue;
            }
            // The final lines of row `f` (see `Picture::sao_row`) follow its
            // deblocking: all but its last few, and those of the row above.
            let f = st.finals;
            if f < rows && st.deblocked > f && !touches(f, f) {
                let (from, upto) = self.pic.sao_lines(self.work, f);
                let lines = upto - from;
                // Packed output takes luma in place and leaves chroma in the
                // frame's buffers.
                let sub_h = self.work.chroma.sub_h;
                let band = [lines, lines >> sub_h, lines >> sub_h];
                let direct = match &mut st.out {
                    Some(out) if st.direct && P::bytes(&[]).is_some() => {
                        out.band_mut::<P>(band).is_some_and(|dst| {
                            self.pic.sao_row(self.work, f, dst);
                            true
                        })
                    }
                    Some(out) if st.direct => {
                        // Deeper samples: the band in 16 bits, then copied
                        // into the packed output as byte pairs (see
                        // `staged`).
                        let width = self.pic.width;
                        let cw = width >> self.work.chroma.sub_w;
                        let sizes = [lines * width, band[1] * cw, band[2] * cw];
                        // SAO writes every sample of the band, and the
                        // buffer stays in cache from band to band: sized,
                        // not cleared.
                        for (s, n) in st.stage.iter_mut().zip(sizes) {
                            s.resize(n, P::default());
                        }
                        let [a, b, c] = &mut st.stage;
                        self.pic
                            .sao_row(self.work, f, [&mut a[..], &mut b[..], &mut c[..]]);
                        let up = out.up;
                        let dst = out.band_bytes(band);
                        cutlass_simd::wide::wide(
                            #[inline(always)]
                            || {
                                for (d, s) in dst.into_iter().zip(&st.stage) {
                                    if let Some(s) = P::words(s) {
                                        pack16(d, s, up);
                                    }
                                }
                            },
                        );
                        true
                    }
                    _ => false,
                };
                if !direct {
                    let mut dst = st.writer.pending_mut(upto);
                    // As for the output: clearing the band first brings its
                    // lines into cache without reading them.
                    for band in &mut dst {
                        band.fill(P::default());
                    }
                    self.pic.sao_row(self.work, f, dst);
                }
                st.finals += 1;
                st.writer
                    .publish(if st.finals == rows { usize::MAX } else { upto });
                if !direct && let Some(out) = &mut st.out {
                    out.take(&st.writer);
                }
                moved = true;
                continue;
            }
            break;
        }
        if moved {
            self.frame.notify();
        }
    }

    /// The motion of CTB row `row` kept for temporal prediction: each
    /// 16×16 block takes the motion of its top-left 4×4.
    fn motion_row(&self, st: &mut PipeState<P>, row: usize) {
        let pic = self.pic;
        let ctb = 1usize << self.work.log2_ctb;
        let y0 = row * ctb;
        let y1 = ((row + 1) * ctb).min(pic.height);
        let upto = if row + 1 == self.work.count {
            usize::MAX
        } else {
            y1
        };
        let [cells, _, _] = st.col.pending_mut(upto);
        let stride = pic.width.div_ceil(16);
        for (i, cell) in cells.iter_mut().enumerate() {
            let (bx, by) = (i % stride, y0 / 16 + i / stride);
            let (x, y) = (bx * 16, by * 16);
            *cell = ColMv::default();
            if y >= y1 {
                continue;
            }
            let field = pic.mv_at(x, y);
            if field.pred == 0 {
                continue;
            }
            let Some(slice) = pic.slice_of(x, y) else {
                continue;
            };
            cell.pred = field.pred;
            for list in 0..2 {
                if !field.uses(list) {
                    continue;
                }
                let Some(r) = usize::try_from(field.ref_idx[list])
                    .ok()
                    .and_then(|i| slice.refs[list].get(i))
                else {
                    continue;
                };
                cell.mv[list] = field.mv[list];
                cell.poc[list] = r.poc;
                cell.long_term[list] = r.long_term;
            }
        }
    }

    /// Filter and publish every row left, once reconstruction has stopped.
    fn finish(self) -> (RowsWriter<P>, Option<OutRows>) {
        let mut st = self
            .state
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let this = Pipeline {
            pic: self.pic,
            work: self.work,
            frame: self.frame,
            counts: self.counts,
            dirty: self.dirty,
            failed: self.failed,
            state: Mutex::new(PipeState {
                writer: RowsWriter::new([0; 3], [0; 3], [0; 3], None),
                col: RowsWriter::new([0; 3], [0; 3], [0; 3], None),
                motion: 0,
                deblocked: 0,
                finals: 0,
                out: None,
                direct: false,
                stage: Default::default(),
            }),
        };
        this.advance(&mut st, true, None);
        st.writer.publish(usize::MAX);
        st.col.publish(usize::MAX);
        this.frame.notify();
        let mut out = st.out.take();
        if let Some(out) = &mut out
            && !st.direct
        {
            out.take(&st.writer);
        }
        (st.writer, out)
    }
}

#[cfg(test)]
mod tests {
    use super::{pack16, packed_format};
    use crate::ps::Chroma;
    use cutlass_decode::PixelFormat;

    #[test]
    fn each_depth_has_a_packed_format() {
        let yuv420 = Chroma::of(1);
        assert_eq!(packed_format(8, yuv420), (PixelFormat::Yuv420p, 0));
        assert_eq!(packed_format(10, yuv420), (PixelFormat::Yuv420p10, 0));
        assert_eq!(packed_format(12, yuv420), (PixelFormat::Yuv420p12, 0));
        // 9 and 11 bits take the next format, doubled.
        assert_eq!(packed_format(9, yuv420), (PixelFormat::Yuv420p10, 1));
        assert_eq!(packed_format(11, yuv420), (PixelFormat::Yuv420p12, 1));
    }

    #[test]
    fn each_chroma_layout_has_its_packed_format() {
        // Monochrome comes out as 4:2:0, its chroma mid-grey.
        assert_eq!(packed_format(8, Chroma::of(0)), (PixelFormat::Yuv420p, 0));
        assert_eq!(packed_format(8, Chroma::of(2)), (PixelFormat::Yuv422p, 0));
        assert_eq!(
            packed_format(10, Chroma::of(2)),
            (PixelFormat::Yuv422p10, 0)
        );
        assert_eq!(
            packed_format(11, Chroma::of(2)),
            (PixelFormat::Yuv422p12, 1)
        );
        assert_eq!(packed_format(8, Chroma::of(3)), (PixelFormat::Yuv444p, 0));
        assert_eq!(packed_format(9, Chroma::of(3)), (PixelFormat::Yuv444p10, 1));
        assert_eq!(
            packed_format(12, Chroma::of(3)),
            (PixelFormat::Yuv444p12, 0)
        );
    }

    #[test]
    fn deep_samples_pack_low_byte_first() {
        let mut dst = [0xee; 8];
        pack16(&mut dst, &[0x0001, 0x03ff, 0x0200, 0x0040], 0);
        assert_eq!(dst, [0x01, 0x00, 0xff, 0x03, 0x00, 0x02, 0x40, 0x00]);
        // 9-bit black, mid-gray and white as 10-bit samples.
        let mut dst = [0; 6];
        pack16(&mut dst, &[32, 256, 470], 1);
        assert_eq!(dst, [64, 0, 0x00, 0x02, 0xac, 0x03]);
        // A shorter side ends the copy: nothing past it is touched.
        let mut dst = [0xee; 5];
        pack16(&mut dst, &[0x0102, 0x0304, 0x0506], 0);
        assert_eq!(dst, [0x02, 0x01, 0x04, 0x03, 0xee]);
    }
}
