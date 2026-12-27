//! The preview output queue.
//!
//! The render callback walks the stored samples. Past the end it writes
//! silence, so the device keeps running until [`OutputQueue::rest`]. It does
//! not decode or mix.
//!
//! A slice set with [`OutputQueue::set_sample`] replaces what is held.
//! Samples added with [`OutputQueue::append`] play after what is already
//! held, so a caller that keeps a little ahead hears one unbroken stream.
//! [`OutputQueue::played_frames`] counts the frames handed to the device,
//! which is the clock a player follows.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

use cutlass_audio_stream::{MAX_FRAME_BYTES, MAX_SLICE_BYTES, Stream, StreamError};

use super::sys::{self, AudioQueueBuffer, AudioQueueRef, AudioStreamBasicDescription};
use crate::limits::audio_ok;

const LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
const FLOAT_PACKED: u32 = 1 | 8;
const BUFFERS: usize = 3;
const BUFFER_BYTES: u32 = 4_096;

/// The output queue could not take the sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueError {
    /// Core Audio did not open an output device.
    NoDevice,
    /// The rate or channel count is not a format this queue will open.
    Format,
    /// The sample ended before one frame.
    Truncated,
    /// The sample is larger than this queue will copy.
    Hostile,
}

impl From<StreamError> for QueueError {
    fn from(error: StreamError) -> Self {
        match error {
            StreamError::Format => Self::Format,
            StreamError::Truncated => Self::Truncated,
            StreamError::Hostile => Self::Hostile,
        }
    }
}

/// Appends to a queue's stream from another thread, such as a mixer.
#[derive(Clone)]
pub struct StreamSink {
    stream: Arc<Stream>,
}

impl StreamSink {
    /// Play `sample` after the samples already held. See [`OutputQueue::append`].
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.stream.append(sample)?)
    }

    /// Frames held that the device has not taken yet.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.stream.buffered_frames()
    }

    /// Drop every held frame.
    pub fn clear(&self) {
        self.stream.clear();
    }
}

/// A Core Audio output queue. The callback copies one stored sample.
pub struct OutputQueue {
    /// Null while resting: no device is held then.
    queue: AudioQueueRef,
    stream: Arc<Stream>,
    format: AudioStreamBasicDescription,
}

impl OutputQueue {
    /// Open the default output at `rate` hertz and `channels` of interleaved `f32`.
    pub fn open(rate: u32, channels: u16) -> Result<Self, QueueError> {
        let mut output = Self::open_resting(rate, channels)?;
        output.resume()?;
        Ok(output)
    }

    /// An output that holds no device until [`Self::resume`]. On iOS a
    /// queue that starts takes the sound from other apps, so an editor
    /// starts none before it has something to play.
    pub fn open_resting(rate: u32, channels: u16) -> Result<Self, QueueError> {
        let channels_usize = usize::from(channels);
        if audio_ok(rate, channels_usize).is_err() {
            return Err(QueueError::Format);
        }
        let frame_bytes = channels_usize
            .checked_mul(4)
            .filter(|bytes| *bytes > 0 && *bytes <= MAX_FRAME_BYTES)
            .ok_or(QueueError::Format)?;
        let stream = Arc::new(Stream::new(frame_bytes)?);
        let format = AudioStreamBasicDescription {
            sample_rate: f64::from(rate),
            format_id: LINEAR_PCM,
            format_flags: FLOAT_PACKED,
            bytes_per_packet: u32::try_from(frame_bytes).map_err(|_| QueueError::Format)?,
            frames_per_packet: 1,
            bytes_per_frame: u32::try_from(frame_bytes).map_err(|_| QueueError::Format)?,
            channels: u32::from(channels),
            bits: 32,
            reserved: 0,
        };
        Ok(Self {
            queue: ptr::null_mut(),
            stream,
            format,
        })
    }

    /// Make the queue and fill its buffers with silence. It is not started.
    fn make(&mut self) -> Result<(), QueueError> {
        let mut queue = ptr::null_mut();
        // SAFETY: `self.format` is borrowed for the call and copied. The user
        // pointer is the `Stream` that `self.stream` keeps alive; `rest`,
        // which `Drop` calls, disposes the queue synchronously before that
        // `Arc` drops, so `render` never sees a freed `Stream`. `render`
        // matches `AudioQueueOutputCallback`. A null run loop runs callbacks
        // on Core Audio's own thread, and `Stream` is `Sync`. `queue` is a
        // live out pointer.
        let status = unsafe {
            sys::AudioQueueNewOutput(
                &self.format,
                render,
                Arc::as_ptr(&self.stream).cast_mut().cast(),
                ptr::null_mut(),
                ptr::null(),
                0,
                &mut queue,
            )
        };
        if status != 0 || queue.is_null() {
            return Err(QueueError::NoDevice);
        }
        self.queue = queue;
        self.prime()
    }

    /// Replace the slice the callback walks. An empty slice is silence.
    ///
    /// The cursor returns to the start, so the next callback plays this slice
    /// from its first frame.
    pub fn set_sample(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.stream.set(sample)?)
    }

    /// Play `sample` after the samples already held.
    ///
    /// A stream that would hold more than a second ahead of the device is
    /// refused and left as it was.
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.stream.append(sample)?)
    }

    /// Frames held that the device has not taken yet.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.stream.buffered_frames()
    }

    /// Frames handed to the device since the queue opened, and when that
    /// count last moved. The device takes whole buffers, so a clock that
    /// follows it moves on from that instant by elapsed time.
    #[must_use]
    pub fn played_frames(&self) -> (u64, Option<Instant>) {
        self.stream.played_frames()
    }

    /// Frames in one device buffer: how far the count jumps at once.
    #[must_use]
    pub fn buffer_frames(&self) -> u64 {
        u64::try_from(BUFFER_BYTES as usize / self.stream.frame_bytes()).unwrap_or(0)
    }

    /// Frames the device holds in its own buffers before they are heard.
    #[must_use]
    pub fn latency_frames(&self) -> u64 {
        let frames = BUFFER_BYTES as usize / self.stream.frame_bytes();
        u64::try_from(BUFFERS * frames).unwrap_or(0)
    }

    /// Drop every held frame. The played count stays.
    pub fn clear(&self) {
        self.stream.clear();
    }

    /// Start the device: the first time, after [`Self::rest`], or again.
    /// iOS stops a queue when another app or the system takes the audio, and
    /// it stays silent until started. Starting a running queue does nothing.
    pub fn resume(&mut self) -> Result<(), QueueError> {
        if self.queue.is_null()
            && let Err(error) = self.make()
        {
            self.rest();
            return Err(error);
        }
        // SAFETY: `self.queue` is the live queue `make` made. A null start
        // time means as soon as possible.
        let started = unsafe { sys::AudioQueueStart(self.queue, ptr::null()) };
        if started == 0 {
            Ok(())
        } else {
            Err(QueueError::NoDevice)
        }
    }

    /// Let the device go until [`Self::resume`]. Samples held and the played
    /// count stay. What the device had taken and not yet played is dropped,
    /// so the next sound does not begin with the end of the last.
    pub fn rest(&mut self) {
        if self.queue.is_null() {
            return;
        }
        // SAFETY: `self.queue` is live and non-null, and is nulled after. With
        // `immediate` set, stop and dispose are synchronous, so no `render`
        // call runs after dispose returns and the `Stream` it reads is still
        // held by `self.stream` until then.
        unsafe {
            let _ = sys::AudioQueueStop(self.queue, 1);
            let _ = sys::AudioQueueDispose(self.queue, 1);
        }
        self.queue = ptr::null_mut();
    }

    /// A handle another thread can append through while this queue plays.
    #[must_use]
    pub fn sink(&self) -> StreamSink {
        StreamSink {
            stream: Arc::clone(&self.stream),
        }
    }

    /// Copy one sample the way the callback does.
    pub fn copy_one_sample(
        sample: &[u8],
        frame_bytes: usize,
        buffer: &mut [u8],
    ) -> Result<usize, QueueError> {
        copy_one_sample(sample, frame_bytes, buffer)
    }

    fn prime(&self) -> Result<(), QueueError> {
        for _ in 0..BUFFERS {
            let mut buffer = ptr::null_mut();
            // SAFETY: `self.queue` is live and `buffer` is a live out pointer.
            // The queue owns the buffer it allocates and frees it on dispose.
            let status =
                unsafe { sys::AudioQueueAllocateBuffer(self.queue, BUFFER_BYTES, &mut buffer) };
            if status != 0 || buffer.is_null() {
                return Err(QueueError::NoDevice);
            }
            // SAFETY: `buffer` is the non-null buffer just allocated and not yet
            // enqueued, so this code is its only user. `audio_data` has
            // `audio_data_bytes_capacity` bytes, and at most that many are
            // zeroed. Enqueuing hands it back to the queue; constant-rate PCM
            // needs no packet descriptions.
            unsafe {
                let header = &mut *buffer;
                let silence = header
                    .audio_data_bytes_capacity
                    .min(u32::try_from(self.stream.frame_bytes()).unwrap_or(0));
                if !header.audio_data.is_null() && silence > 0 {
                    ptr::write_bytes(header.audio_data, 0, usize::try_from(silence).unwrap_or(0));
                }
                header.audio_data_byte_size = silence;
                let queued = sys::AudioQueueEnqueueBuffer(self.queue, buffer, 0, ptr::null());
                if queued != 0 {
                    return Err(QueueError::NoDevice);
                }
            }
        }
        Ok(())
    }
}

impl Drop for OutputQueue {
    fn drop(&mut self) {
        self.rest();
    }
}

fn copy_one_sample(
    sample: &[u8],
    frame_bytes: usize,
    buffer: &mut [u8],
) -> Result<usize, QueueError> {
    if frame_bytes == 0 || frame_bytes > MAX_FRAME_BYTES {
        return Err(QueueError::Hostile);
    }
    if sample.len() > MAX_SLICE_BYTES {
        return Err(QueueError::Hostile);
    }
    if buffer.len() < frame_bytes {
        return Err(QueueError::Truncated);
    }
    if !sample.is_empty()
        && (sample.len() < frame_bytes || !sample.len().is_multiple_of(frame_bytes))
    {
        return Err(QueueError::Truncated);
    }
    if sample.is_empty() {
        buffer[..frame_bytes].fill(0);
    } else {
        buffer[..frame_bytes].copy_from_slice(&sample[..frame_bytes]);
    }
    Ok(frame_bytes)
}

unsafe extern "C" fn render(
    user: *mut c_void,
    queue: AudioQueueRef,
    buffer: *mut AudioQueueBuffer,
) {
    if user.is_null() || buffer.is_null() || queue.is_null() {
        return;
    }
    // SAFETY: `user` is the `Arc<Stream>` pointer `open` registered, alive
    // until the queue is disposed (see `Drop`), and `Stream` is `Sync`.
    let stream = unsafe { &*(user.cast::<Stream>()) };
    let mut block = [0_u8; BUFFER_BYTES as usize];
    let copied = stream.pull(&mut block);
    // SAFETY: the queue hands this callback the non-null `buffer` until it is
    // enqueued again, so the header is ours. At most
    // `audio_data_bytes_capacity` bytes go into `audio_data`, and `block` has
    // at least `bytes`. `queue` is the live queue that called.
    unsafe {
        let header = &mut *buffer;
        let capacity = usize::try_from(header.audio_data_bytes_capacity).unwrap_or(0);
        let bytes = copied.min(capacity).min(block.len());
        if !header.audio_data.is_null() && bytes > 0 {
            ptr::copy_nonoverlapping(block.as_ptr(), header.audio_data.cast(), bytes);
        }
        header.audio_data_byte_size = u32::try_from(bytes).unwrap_or(0);
        let _ = sys::AudioQueueEnqueueBuffer(queue, buffer, 0, ptr::null());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_callback_helper_copies_one_sample() {
        let sample = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let mut buffer = [0_u8; 32];
        let copied = copy_one_sample(&sample, 8, &mut buffer).expect("copy");
        assert_eq!(copied, 8);
        assert_eq!(&buffer[..8], &sample[..8]);
        assert_eq!(&buffer[8..], &[0_u8; 24]);
        assert_eq!(
            copy_one_sample(&[1, 2, 3], 8, &mut buffer),
            Err(QueueError::Truncated)
        );
        let hostile = vec![0_u8; MAX_SLICE_BYTES + 1];
        assert_eq!(
            copy_one_sample(&hostile, 8, &mut buffer),
            Err(QueueError::Hostile)
        );
        assert_eq!(
            copy_one_sample(&[], 0, &mut buffer),
            Err(QueueError::Hostile)
        );
    }

    #[test]
    fn a_stream_refusal_keeps_its_reason() {
        assert_eq!(
            QueueError::from(StreamError::Truncated),
            QueueError::Truncated
        );
        assert_eq!(QueueError::from(StreamError::Hostile), QueueError::Hostile);
        assert_eq!(QueueError::from(StreamError::Format), QueueError::Format);
    }

    #[test]
    #[ignore = "opens the default Core Audio output"]
    fn a_queue_opens_on_the_default_device() {
        let queue = OutputQueue::open(48_000, 2).expect("device");
        queue.set_sample(&[0_u8; 8]).expect("sample");
        queue.append(&[0_u8; 8]).expect("append");
        queue.sink().append(&[0_u8; 8]).expect("sink");
        assert_eq!(queue.buffer_frames(), 512);
        assert_eq!(queue.latency_frames(), 1_536);
    }

    #[test]
    fn a_resting_output_still_refuses_a_bad_format() {
        assert!(matches!(
            OutputQueue::open_resting(0, 2),
            Err(QueueError::Format)
        ));
        let mut queue = OutputQueue::open_resting(48_000, 2).expect("no device is asked for");
        queue.append(&[0_u8; 8]).expect("append");
        queue.rest();
        assert_eq!(queue.buffered_frames(), 1);
        assert_eq!(queue.played_frames().0, 0);
    }

    #[test]
    #[ignore = "opens the default Core Audio output"]
    fn a_resting_queue_takes_no_sound_until_it_is_resumed() {
        let wait = || std::thread::sleep(std::time::Duration::from_millis(300));
        let second = vec![0_u8; 48_000 * 8];
        let mut queue = OutputQueue::open_resting(48_000, 2).expect("format");
        queue.append(&second).expect("append");
        wait();
        assert_eq!(queue.played_frames().0, 0, "opened, not started");
        queue.resume().expect("device");
        wait();
        let first = queue.played_frames().0;
        assert!(first > 0, "started");
        queue.rest();
        let resting = queue.played_frames().0;
        wait();
        assert_eq!(queue.played_frames().0, resting, "resting");
        queue.sink().append(&second[..8_000]).expect("sink");
        queue.resume().expect("again");
        wait();
        assert!(queue.played_frames().0 > resting, "started again");
        queue.rest();
        queue.rest();
    }
}
