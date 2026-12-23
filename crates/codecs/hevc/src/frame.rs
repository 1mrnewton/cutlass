//! A picture other pictures reference: its final samples and the motion
//! kept for temporal prediction, both published row by row while the
//! picture is still being decoded, and what its decode job left.

use std::sync::atomic::Ordering::SeqCst;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex};

use cutlass_decode::CodecError;
use cutlass_simd::shared_rows::{PlaneBuf, RowsWriter, SharedRows};

use crate::picture::{ColMv, lock};
use crate::pixel::{AnyRows, Pixel};
use crate::ps::Chroma;

/// What a finished decode job hands back with its picture.
pub struct Done {
    pub result: Result<(), CodecError>,
    /// The cropped output samples, when the picture is output.
    pub out: Option<OutSamples>,
}

/// The output picture's samples.
pub enum OutSamples {
    /// Luma, then Cb, then Cr, 8 bits each, one buffer.
    Packed(Vec<u8>),
    /// The frame's own samples, 8 bits, packed as above: the picture is
    /// not cropped, so its frame is the output.
    Shared(Arc<Vec<u8>>),
    /// Packed as above, made from the frame's samples, deeper than 8 bits,
    /// once the picture is taken for output: the frame is kept anyway, as
    /// later pictures reference it, so no 8-bit copy waits beside it.
    Later,
    /// Each plane on its own, 8 bits, and above 8 bits the full samples.
    Planes {
        eight: [Vec<u8>; 3],
        deep: Option<[Vec<u16>; 3]>,
    },
}

/// Buffers of finished pictures for the next ones.
#[derive(Default)]
pub struct Spares {
    pub eight: Mutex<Vec<PlaneBuf<u8>>>,
    pub deep: Mutex<Vec<PlaneBuf<u16>>>,
    pub col: Mutex<Vec<PlaneBuf<ColMv>>>,
    /// Frames released so far (see [`Frame::release`]), to wait for any.
    released: Mutex<u64>,
    released_one: Condvar,
    /// Threads decoding now, at most `slots` when that is not 0 (see
    /// [`Frame::run`]).
    running: Mutex<usize>,
    slot_free: Condvar,
    slots: AtomicUsize,
}

/// A buffer of `pool` that no one else holds now, to fill again.
pub fn free<P>(pool: &Mutex<Vec<PlaneBuf<P>>>) -> Option<PlaneBuf<P>> {
    let mut pool = lock(pool);
    let at = pool.iter().position(|b| Arc::strong_count(b) == 1)?;
    Some(pool.swap_remove(at))
}

thread_local! {
    /// Whether this thread holds a slot to decode (see [`Frame::run`]).
    // Already `const`: clippy 1.100 reports this on aarch64 all the same.
    #[allow(clippy::missing_const_for_thread_local)]
    static HOLDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Spares {
    /// At most `slots` threads decode at once (0: no limit).
    pub fn set_slots(&self, slots: usize) {
        self.slots.store(slots, SeqCst);
    }

    /// Take a slot, waiting for one. False when there is no limit.
    fn enter(&self) -> bool {
        let slots = self.slots.load(SeqCst);
        if slots == 0 {
            return false;
        }
        let mut running = lock(&self.running);
        while *running >= slots {
            running = self
                .slot_free
                .wait(running)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *running += 1;
        HOLDS.set(true);
        true
    }

    /// Give back the slot this thread holds.
    fn leave(&self) {
        HOLDS.set(false);
        *lock(&self.running) -= 1;
        self.slot_free.notify_one();
    }

    /// Frames released so far.
    pub fn released(&self) -> u64 {
        *lock(&self.released)
    }

    /// Block until more than `seen` frames have been released.
    pub fn wait_released(&self, seen: u64) {
        let mut released = lock(&self.released);
        while *released == seen {
            released = self
                .released_one
                .wait(released)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// A decoded picture, or one still being decoded, as references see it.
///
/// What the decoding thread writes as the picture goes (the lock and
/// signals, the outcome) lies in other cache lines than what the threads
/// that reference the picture read for every block.
#[repr(C)]
pub struct Frame {
    pub poc: i32,
    pub width: usize,
    pub height: usize,
    /// Final samples, published in luma rows.
    pub rows: AnyRows,
    /// Motion of each 16×16 block (clause 8.5.3.2.8), published in luma rows.
    pub col: Arc<SharedRows<ColMv>>,
    spares: Option<Arc<Spares>>,
    _apart: [Apart; 0],
    gate: Mutex<()>,
    moved: Condvar,
    /// The job stopped without publishing: waiters take what is there.
    abandoned: AtomicBool,
    /// The job needs fewer threads than it was given (see [`Self::release`]).
    released: AtomicBool,
    done: Mutex<Option<Done>>,
    finished: Condvar,
}

/// Starts a new pair of cache lines in a `#[repr(C)]` struct.
#[repr(align(128))]
struct Apart;

impl Frame {
    /// A frame to be decoded: no row published yet. Returns the frame
    /// and the writers of its samples and its motion.
    pub fn new<P: Pixel>(
        (width, height, chroma): (usize, usize, Chroma),
        poc: i32,
        spares: &Arc<Spares>,
        wrap: impl FnOnce(Arc<SharedRows<P>>) -> AnyRows,
        bufs: Option<PlaneBuf<P>>,
        samples: bool,
    ) -> (Arc<Self>, RowsWriter<P>, RowsWriter<ColMv>) {
        let (cw, ch) = (width >> chroma.sub_w, height >> chroma.sub_h);
        // A frame no picture reads holds no samples; its rows are still
        // counted as they are published.
        let widths = if samples { [width, cw, cw] } else { [0; 3] };
        let shifts = [0, chroma.sub_h, chroma.sub_h];
        let writer = RowsWriter::new(widths, [height, ch, ch], shifts, bufs);
        let col_stride = width.div_ceil(16);
        let col_rows = height.div_ceil(16);
        let col_bufs = free(&spares.col);
        let col = RowsWriter::new([col_stride, 0, 0], [col_rows, 0, 0], [4, 0, 0], col_bufs);
        let frame = Arc::new(Self {
            poc,
            width,
            height,
            rows: wrap(writer.shared().clone()),
            col: col.shared().clone(),
            _apart: [],
            gate: Mutex::new(()),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            released: AtomicBool::new(false),
            done: Mutex::new(None),
            finished: Condvar::new(),
            spares: Some(spares.clone()),
        });
        (frame, writer, col)
    }

    /// A picture the stream named and did not send (clause 8.3.3):
    /// mid-grey, with no motion, every row published. `like`: an earlier
    /// one of the same size, chroma layout and depth, whose samples and
    /// motion this one shares, as a stream may name many at once.
    pub fn missing(
        (width, height, chroma): (usize, usize, Chroma),
        bit_depth: u8,
        poc: i32,
        like: Option<&Self>,
    ) -> Arc<Self> {
        let grey = 1i32 << (bit_depth - 1);
        fn grey_rows<P: Pixel>(w: usize, h: usize, chroma: Chroma, v: i32) -> RowsWriter<P> {
            let (cw, ch) = (w >> chroma.sub_w, h >> chroma.sub_h);
            let shifts = [0, chroma.sub_h, chroma.sub_h];
            let mut writer = RowsWriter::new([w, cw, cw], [h, ch, ch], shifts, None);
            for plane in writer.pending_mut(usize::MAX) {
                plane.fill(P::of(v));
            }
            writer.publish(usize::MAX);
            writer
        }
        let (rows, col) = match like {
            Some(like) => {
                let rows = match &like.rows {
                    AnyRows::Eight(rows) => AnyRows::Eight(rows.clone()),
                    AnyRows::Deep(rows) => AnyRows::Deep(rows.clone()),
                };
                (rows, like.col.clone())
            }
            None => {
                let rows = if bit_depth == 8 {
                    AnyRows::Eight(
                        grey_rows::<u8>(width, height, chroma, grey)
                            .shared()
                            .clone(),
                    )
                } else {
                    AnyRows::Deep(
                        grey_rows::<u16>(width, height, chroma, grey)
                            .shared()
                            .clone(),
                    )
                };
                let mut col = RowsWriter::new(
                    [width.div_ceil(16), 0, 0],
                    [height.div_ceil(16), 0, 0],
                    [4, 0, 0],
                    None,
                );
                col.publish(usize::MAX);
                (rows, col.shared().clone())
            }
        };
        Arc::new(Self {
            poc,
            width,
            height,
            rows,
            col,
            _apart: [],
            gate: Mutex::new(()),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            released: AtomicBool::new(false),
            done: Mutex::new(Some(Done {
                result: Ok(()),
                out: None,
            })),
            finished: Condvar::new(),
            spares: None,
        })
    }

    /// Wake the threads waiting for rows of this frame.
    pub fn notify(&self) {
        drop(lock(&self.gate));
        self.moved.notify_all();
    }

    /// Block until luma rows `0..rows` (at most the picture's) are final.
    #[inline]
    pub fn wait_rows(&self, rows: usize) {
        let need = rows.min(self.height);
        if self.rows.published() >= need {
            return;
        }
        let paused = self.pause();
        let mut gate = lock(&self.gate);
        while self.rows.published() < need && !self.abandoned.load(SeqCst) {
            gate = self
                .moved
                .wait(gate)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(gate);
        self.resume(paused);
    }

    /// Block until luma rows `0..rows` are final, or `stop` is set (and
    /// [`Self::notify`] called). Whether the rows are final.
    pub fn wait_rows_or(&self, rows: usize, stop: &AtomicBool) -> bool {
        let need = rows.min(self.height);
        if self.rows.published() >= need {
            return true;
        }
        let mut gate = lock(&self.gate);
        while self.rows.published() < need && !stop.load(SeqCst) && !self.abandoned.load(SeqCst) {
            gate = self
                .moved
                .wait(gate)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        self.rows.published() >= need
    }

    /// Luma rows of samples published so far (`usize::MAX`: all).
    #[inline]
    pub fn rows_published(&self) -> usize {
        self.rows.published()
    }

    /// Luma rows of motion published so far (`usize::MAX`: all).
    #[inline]
    pub fn motion_published(&self) -> usize {
        self.col.published()
    }

    /// Block until the motion of luma rows `0..rows` is final.
    #[inline]
    pub fn wait_motion(&self, rows: usize) {
        let need = rows.min(self.height);
        if self.col.published() >= need {
            return;
        }
        let paused = self.pause();
        let mut gate = lock(&self.gate);
        while self.col.published() < need && !self.abandoned.load(SeqCst) {
            gate = self
                .moved
                .wait(gate)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(gate);
        self.resume(paused);
    }

    /// Decode this frame's picture in a slot of the decoder's (see
    /// [`Spares::set_slots`]): `f` runs once one is free, and gives it
    /// back while it waits for the rows of another picture, so another
    /// picture runs in its place.
    pub fn run<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Leave<'a>(Option<&'a Spares>);
        impl Drop for Leave<'_> {
            fn drop(&mut self) {
                if let Some(spares) = self.0
                    && HOLDS.get()
                {
                    spares.leave();
                }
            }
        }
        let spares = self.spares.as_deref().filter(|s| s.enter());
        let _leave = Leave(spares);
        f()
    }

    /// Give back this thread's slot, if it holds one, before blocking.
    fn pause(&self) -> bool {
        match &self.spares {
            Some(spares) if HOLDS.get() => {
                spares.leave();
                true
            }
            _ => false,
        }
    }

    /// Take a slot again after [`Self::pause`].
    fn resume(&self, paused: bool) {
        if paused && let Some(spares) = &self.spares {
            spares.enter();
        }
    }

    /// The motion of the 16×16 block holding luma (`x`, `y`). Its row must
    /// be published ([`Self::wait_motion`]).
    #[inline]
    pub fn col_at(&self, x: usize, y: usize) -> ColMv {
        self.col
            .rows(0, y >> 4, (y >> 4) + 1)
            .and_then(|(r, _)| r.get(x >> 4).copied())
            .unwrap_or_default()
    }

    /// The decode job ended.
    pub fn finish(&self, done: Done) {
        *lock(&self.done) = Some(done);
        self.finished.notify_all();
        self.release();
    }

    /// The job has work left for fewer threads than it was given, or none:
    /// the decoder may start another picture beside it.
    pub fn release(&self) {
        if !self.released.swap(true, SeqCst)
            && let Some(spares) = &self.spares
        {
            *lock(&spares.released) += 1;
            spares.released_one.notify_all();
        }
    }

    /// Whether [`Self::release`] was called.
    pub fn is_released(&self) -> bool {
        self.released.load(SeqCst)
    }

    /// The job stopped without finishing (it panicked): release every
    /// waiter and record a failure.
    pub fn abandon(&self) {
        self.abandoned.store(true, SeqCst);
        self.notify();
        let mut done = lock(&self.done);
        if done.is_none() {
            *done = Some(Done {
                result: Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "picture decode stopped",
                }),
                out: None,
            });
        }
        drop(done);
        self.finished.notify_all();
        self.release();
    }

    /// Whether the decode job ended with an error.
    pub fn failed(&self) -> bool {
        lock(&self.done).as_ref().is_some_and(|d| d.result.is_err())
    }

    /// Whether the decode job has ended.
    pub fn is_done(&self) -> bool {
        lock(&self.done).is_some()
    }

    /// Block until the decode job ends, and take what it left: the result
    /// stays (as `Ok` for later takers), the output samples move out.
    pub fn take_done(&self) -> Done {
        let mut done = lock(&self.done);
        loop {
            if let Some(d) = done.as_mut() {
                return Done {
                    result: std::mem::replace(&mut d.result, Ok(())),
                    out: d.out.take(),
                };
            }
            done = self
                .finished
                .wait(done)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        let Some(spares) = self.spares.take() else {
            return;
        };
        // The writers are gone once the job has ended: the buffers come
        // back whole.
        let rows = std::mem::replace(
            &mut self.rows,
            AnyRows::Eight(Arc::new(SharedRows::empty())),
        );
        match rows {
            AnyRows::Eight(r) => {
                if let Ok(r) = Arc::try_unwrap(r) {
                    let mut s = lock(&spares.eight);
                    let b = r.into_buffers();
                    // A frame that held no samples has nothing to lend.
                    if s.len() < 24 && !b.is_empty() {
                        s.push(b);
                    }
                }
            }
            AnyRows::Deep(r) => {
                if let Ok(r) = Arc::try_unwrap(r) {
                    let mut s = lock(&spares.deep);
                    let b = r.into_buffers();
                    if s.len() < 24 && !b.is_empty() {
                        s.push(b);
                    }
                }
            }
        }
        let col = std::mem::replace(&mut self.col, Arc::new(SharedRows::empty()));
        if let Ok(c) = Arc::try_unwrap(col) {
            let mut s = lock(&spares.col);
            if s.len() < 24 {
                s.push(c.into_buffers());
            }
        }
    }
}
