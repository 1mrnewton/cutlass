//! Shared-mode AAudio output.
//!
//! The data callback plays the held [`Stream`] on AAudio's thread: a scrub's
//! slice, or the mixer's samples appended back to back, so playing sound is
//! one unbroken stream. It waits for the stream's lock, which is held only
//! for a copy. Past the end of what is held, the buffer is silence.
//! An error callback only sets a flag. Pausing, stopping and closing happen
//! on the thread that owns the queue.
//!
//! A phone should not keep its audio path awake for silence, so playback
//! pauses the stream while nothing plays and starts it again for the next
//! sound.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cutlass_audio_stream::Stream;

use crate::preview::{QueueError, layout};

const OK: i32 = 0;
const DIRECTION_OUTPUT: i32 = 0;
const SHARING_SHARED: i32 = 1;
const FORMAT_FLOAT: i32 = 2;
const CONTINUE: i32 = 0;
const STOP: i32 = 1;
/// `AAUDIO_STREAM_STATE_STOPPED`, from the header's enumerator order.
const STATE_STOPPED: i32 = 10;
/// `AAUDIO_STREAM_STATE_CLOSED`.
const STATE_CLOSED: i32 = 12;
/// `AAUDIO_STREAM_STATE_DISCONNECTED`.
const STATE_DISCONNECTED: i32 = 13;
const STOP_WAIT_NS: i64 = 50_000_000;

#[link(name = "aaudio")]
unsafe extern "C" {
    fn AAudio_createStreamBuilder(builder: *mut *mut c_void) -> i32;
    fn AAudioStreamBuilder_setDirection(builder: *mut c_void, direction: i32);
    fn AAudioStreamBuilder_setSharingMode(builder: *mut c_void, mode: i32);
    fn AAudioStreamBuilder_setSampleRate(builder: *mut c_void, rate: i32);
    fn AAudioStreamBuilder_setChannelCount(builder: *mut c_void, channels: i32);
    fn AAudioStreamBuilder_setFormat(builder: *mut c_void, format: i32);
    fn AAudioStreamBuilder_setDataCallback(
        builder: *mut c_void,
        callback: DataCallback,
        user: *mut c_void,
    );
    fn AAudioStreamBuilder_setErrorCallback(
        builder: *mut c_void,
        callback: ErrorCallback,
        user: *mut c_void,
    );
    fn AAudioStreamBuilder_openStream(builder: *mut c_void, stream: *mut *mut c_void) -> i32;
    fn AAudioStreamBuilder_delete(builder: *mut c_void) -> i32;
    fn AAudioStream_requestStart(stream: *mut c_void) -> i32;
    fn AAudioStream_requestStop(stream: *mut c_void) -> i32;
    fn AAudioStream_requestPause(stream: *mut c_void) -> i32;
    fn AAudioStream_close(stream: *mut c_void) -> i32;
    fn AAudioStream_getState(stream: *mut c_void) -> i32;
    fn AAudioStream_waitForStateChange(
        stream: *mut c_void,
        input: i32,
        next: *mut i32,
        timeout_ns: i64,
    ) -> i32;
    fn AAudioStream_getSampleRate(stream: *mut c_void) -> i32;
    fn AAudioStream_getChannelCount(stream: *mut c_void) -> i32;
    fn AAudioStream_getFormat(stream: *mut c_void) -> i32;
    fn AAudioStream_getFramesPerBurst(stream: *mut c_void) -> i32;
    fn AAudioStream_getBufferSizeInFrames(stream: *mut c_void) -> i32;
}

type DataCallback = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, i32) -> i32;
type ErrorCallback = unsafe extern "C" fn(*mut c_void, *mut c_void, i32);

struct Shared {
    stream: Stream,
    failed: AtomicBool,
    inside: AtomicUsize,
}

/// A shared-mode AAudio output. The callback plays the held stream.
pub struct OutputQueue {
    stream: *mut c_void,
    shared: Arc<Shared>,
    running: AtomicBool,
    /// Frames AAudio takes in one callback.
    burst: u64,
    /// Frames AAudio holds in its own buffer before they are heard.
    latency: u64,
}

/// Appends to a queue's stream from another thread, such as the mixer.
#[derive(Clone)]
pub struct StreamSink {
    shared: Arc<Shared>,
}

impl StreamSink {
    /// Play `sample` after what is held. See [`OutputQueue::append`].
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.shared.stream.append(sample)?)
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.shared.stream.buffered_frames()
    }

    /// Drop every held frame.
    pub fn clear(&self) {
        self.shared.stream.clear();
    }
}

impl OutputQueue {
    /// Open the default shared-mode output at `rate` hertz and `channels`.
    pub fn open(rate: u32, channels: u16) -> Result<Self, QueueError> {
        let frame = layout(rate, channels)?;
        let shared = Arc::new(Shared {
            stream: Stream::new(frame)?,
            failed: AtomicBool::new(false),
            inside: AtomicUsize::new(0),
        });
        let user = Arc::as_ptr(&shared).cast_mut().cast::<c_void>();
        let stream = open_stream(user)?;
        // SAFETY: `stream` is the non-null stream `open_stream` just opened
        // and started; it stays open until Drop.
        let (burst, size) = unsafe {
            (
                AAudioStream_getFramesPerBurst(stream),
                AAudioStream_getBufferSizeInFrames(stream),
            )
        };
        Ok(Self {
            stream,
            shared,
            running: AtomicBool::new(true),
            burst: u64::try_from(burst).unwrap_or(0),
            latency: u64::try_from(size).unwrap_or(0),
        })
    }

    /// Pause the device while nothing plays. Pausing a paused queue does
    /// nothing.
    pub fn pause(&self) {
        if self.stream.is_null() || !self.running.swap(false, Ordering::AcqRel) {
            return;
        }
        // SAFETY: `self.stream` is the non-null stream `open_stream` opened,
        // and it stays open until Drop. `OutputQueue` holds a raw pointer, so
        // it is neither Send nor Sync and only its owner's thread gets here.
        let _ = unsafe { AAudioStream_requestPause(self.stream) };
    }

    /// Start the device again after [`Self::pause`]. A stream that failed,
    /// such as one whose headphones were unplugged, will not start: open a
    /// new queue.
    pub fn resume(&self) -> Result<(), QueueError> {
        if self.stream.is_null() || self.shared.failed.load(Ordering::Acquire) {
            return Err(QueueError::NoDevice);
        }
        if self.running.load(Ordering::Acquire) {
            return Ok(());
        }
        // SAFETY: as in `pause`: the stream is open until Drop, and only the
        // owner's thread calls this.
        if unsafe { AAudioStream_requestStart(self.stream) } != OK {
            return Err(QueueError::NoDevice);
        }
        self.running.store(true, Ordering::Release);
        Ok(())
    }

    /// Whether AAudio closed the stream under the queue, as it does when the
    /// sound moves to other headphones or a speaker. Nothing plays on it any
    /// more: open a new queue.
    #[must_use]
    pub fn lost(&self) -> bool {
        self.shared.failed.load(Ordering::Acquire)
    }

    /// Replace what the callback plays, for a scrub. An empty slice is
    /// silence.
    pub fn set_sample(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.shared.stream.set(sample)?)
    }

    /// Play `sample` after what is held, so a caller that keeps a little
    /// ahead is heard as one unbroken stream.
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.shared.stream.append(sample)?)
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.shared.stream.buffered_frames()
    }

    /// Frames handed to the device since the queue opened, and when that
    /// count last moved: the clock a player follows.
    #[must_use]
    pub fn played_frames(&self) -> (u64, Option<Instant>) {
        self.shared.stream.played_frames()
    }

    /// Frames AAudio takes at once: how far the count jumps.
    #[must_use]
    pub fn buffer_frames(&self) -> u64 {
        self.burst
    }

    /// Frames AAudio holds in its own buffer before they are heard.
    #[must_use]
    pub fn latency_frames(&self) -> u64 {
        self.latency
    }

    /// Drop every held frame. The played count stays.
    pub fn clear(&self) {
        self.shared.stream.clear();
    }

    /// A handle another thread can append through while this queue plays.
    #[must_use]
    pub fn sink(&self) -> StreamSink {
        StreamSink {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Drop for OutputQueue {
    fn drop(&mut self) {
        if self.stream.is_null() {
            return;
        }
        let stopped = shutdown(self.stream);
        self.stream = ptr::null_mut();
        if !stopped || self.shared.inside.load(Ordering::Acquire) != 0 {
            keep_alive(Arc::clone(&self.shared));
        }
    }
}

fn open_stream(user: *mut c_void) -> Result<*mut c_void, QueueError> {
    let mut builder = ptr::null_mut();
    // SAFETY: `builder` is a local the call writes; the result and a null
    // builder are checked below.
    let created = unsafe { AAudio_createStreamBuilder(&mut builder) };
    if created != OK || builder.is_null() {
        return Err(QueueError::NoDevice);
    }
    // SAFETY: `builder` is the live builder created above. The callbacks
    // match AAudio's signatures, and `user` points at the `Shared` that the
    // caller's Arc keeps alive for as long as the stream can call back.
    unsafe {
        AAudioStreamBuilder_setDirection(builder, DIRECTION_OUTPUT);
        AAudioStreamBuilder_setSharingMode(builder, SHARING_SHARED);
        AAudioStreamBuilder_setSampleRate(builder, 48_000);
        AAudioStreamBuilder_setChannelCount(builder, 2);
        AAudioStreamBuilder_setFormat(builder, FORMAT_FLOAT);
        AAudioStreamBuilder_setDataCallback(builder, data_callback, user);
        AAudioStreamBuilder_setErrorCallback(builder, error_callback, user);
    }
    let mut stream = ptr::null_mut();
    // SAFETY: `builder` is live and `stream` is a local the call writes.
    let opened = unsafe { AAudioStreamBuilder_openStream(builder, &mut stream) };
    // SAFETY: `builder` is deleted once and not used after; an opened stream
    // does not depend on its builder.
    unsafe {
        let _ = AAudioStreamBuilder_delete(builder);
    }
    if opened != OK || stream.is_null() {
        return Err(QueueError::NoDevice);
    }
    if !preview_format(stream) {
        shutdown(stream);
        return Err(QueueError::NoDevice);
    }
    // SAFETY: `stream` is the non-null stream opened above and not yet closed.
    if unsafe { AAudioStream_requestStart(stream) } != OK {
        shutdown(stream);
        return Err(QueueError::NoDevice);
    }
    Ok(stream)
}

fn preview_format(stream: *mut c_void) -> bool {
    // SAFETY: the one caller passes the non-null stream it just opened and
    // has not closed.
    unsafe {
        AAudioStream_getSampleRate(stream) == 48_000
            && AAudioStream_getChannelCount(stream) == 2
            && AAudioStream_getFormat(stream) == FORMAT_FLOAT
    }
}

/// Stop, wait until the callback should be finished, then close.
///
/// Returns whether the stream reported a terminal state before the wait ended.
fn shutdown(stream: *mut c_void) -> bool {
    if stream.is_null() {
        return true;
    }
    // SAFETY: callers pass a stream that is open and not used again after
    // this, so it is closed exactly once. `next` is a local the wait writes.
    unsafe {
        let _ = AAudioStream_requestStop(stream);
        let mut state = AAudioStream_getState(stream);
        for _ in 0..4 {
            if terminal(state) {
                let _ = AAudioStream_close(stream);
                return true;
            }
            let mut next = state;
            let result = AAudioStream_waitForStateChange(stream, state, &mut next, STOP_WAIT_NS);
            if result != OK {
                break;
            }
            state = next;
        }
        let stopped = terminal(state);
        let _ = AAudioStream_close(stream);
        stopped
    }
}

fn terminal(state: i32) -> bool {
    state == STATE_STOPPED || state == STATE_CLOSED || state == STATE_DISCONNECTED
}

/// A callback that outlives `close` still has a live stream.
fn keep_alive(shared: Arc<Shared>) {
    static KEPT: Mutex<Vec<Arc<Shared>>> = Mutex::new(Vec::new());
    match KEPT.lock() {
        Ok(mut kept) => kept.push(shared),
        Err(poisoned) => poisoned.into_inner().push(shared),
    }
}

unsafe extern "C" fn data_callback(
    _stream: *mut c_void,
    user: *mut c_void,
    audio: *mut c_void,
    frames: i32,
) -> i32 {
    if user.is_null() || audio.is_null() || frames <= 0 {
        return CONTINUE;
    }
    // SAFETY: `user` is `Arc::as_ptr` of the queue's `Shared`. The queue
    // holds that Arc until the stream is stopped and closed, and Drop leaks
    // a clone when the stop was not confirmed or a callback is inside, so
    // the `Shared` outlives every callback. `Shared` is Sync.
    let shared = unsafe { &*user.cast::<Shared>() };
    shared.inside.fetch_add(1, Ordering::AcqRel);
    let result = write_frames(shared, audio, frames);
    shared.inside.fetch_sub(1, Ordering::AcqRel);
    result
}

fn write_frames(shared: &Shared, audio: *mut c_void, frames: i32) -> i32 {
    let Ok(count) = usize::try_from(frames) else {
        return STOP;
    };
    let Some(bytes) = count.checked_mul(shared.stream.frame_bytes()) else {
        return STOP;
    };
    // SAFETY: AAudio passes a non-null buffer of `frames` frames for this
    // callback. `preview_format` checked the stream is stereo `f32`, 8 bytes
    // a frame, and `layout` makes the stream's frame 8 bytes, so `bytes` is
    // the buffer's length. `out` does not outlive the callback.
    let out = unsafe { std::slice::from_raw_parts_mut(audio.cast::<u8>(), bytes) };
    if shared.failed.load(Ordering::Acquire) {
        out.fill(0);
        return STOP;
    }
    shared.stream.pull(out);
    CONTINUE
}

unsafe extern "C" fn error_callback(_stream: *mut c_void, user: *mut c_void, _error: i32) {
    if user.is_null() {
        return;
    }
    // SAFETY: as in `data_callback`: `user` is the queue's `Shared`, kept
    // alive past the stream's last callback, and `Shared` is Sync.
    let shared = unsafe { &*user.cast::<Shared>() };
    shared.failed.store(true, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "opens the default AAudio output"]
    fn a_queue_opens_on_the_default_device() {
        let queue = OutputQueue::open(48_000, 2).expect("device");
        queue.set_sample(&[0_u8; 8]).expect("sample");
        queue.append(&[0_u8; 8]).expect("append");
        queue.sink().append(&[0_u8; 8]).expect("sink");
        queue.pause();
        queue.pause();
        queue.resume().expect("resume");
        queue.resume().expect("resume again");
        assert!(!queue.lost());
        let user = Arc::as_ptr(&queue.shared).cast_mut().cast::<c_void>();
        // SAFETY: `user` is the queue's `Shared`, which outlives the call.
        unsafe { error_callback(queue.stream, user, -899) };
        assert!(queue.lost());
        assert_eq!(queue.resume(), Err(QueueError::NoDevice));
    }
}
