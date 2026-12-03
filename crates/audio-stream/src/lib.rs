//! The held sound a device callback plays.
//!
//! A [`Stream`] holds interleaved frames and a cursor. The device callback
//! calls [`Stream::pull`], which copies the next frames and writes silence
//! past the end, so the device keeps running. A scrub replaces what is held
//! with [`Stream::set`]. A player that keeps a little ahead adds with
//! [`Stream::append`] and hears one unbroken stream; [`Stream::played_frames`]
//! is the clock it follows.
//!
//! The lock is held only to copy bytes, so the callback waits for at most
//! one copy. Bytes the device has taken are dropped once they are half of
//! what is held, so an append moves little.

#![forbid(unsafe_code)]

use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

/// Largest slice [`Stream::set`] takes.
pub const MAX_SLICE_BYTES: usize = 64 * 1024;

/// The most a stream may hold ahead of the device: a second of eight
/// channels of `f32` at 48 kHz.
pub const MAX_STREAM_BYTES: usize = 2 * 1024 * 1024;

/// Eight channels of `f32`, the largest frame a stream holds.
pub const MAX_FRAME_BYTES: usize = 32;

/// Why a stream refused a sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    /// The frame size is zero or larger than [`MAX_FRAME_BYTES`].
    Format,
    /// The sample is not whole frames.
    Truncated,
    /// The sample is larger than the stream will hold.
    Hostile,
}

struct Held {
    bytes: Vec<u8>,
    cursor: usize,
    /// Frames copied out since the stream was made. Silence is not counted.
    played: u64,
    /// When `played` last moved.
    moved: Option<Instant>,
}

/// Interleaved frames, the cursor the callback advances, and the frames
/// played. Shared between the device callback and the threads that feed it.
pub struct Stream {
    held: Mutex<Held>,
    frame_bytes: usize,
}

impl Stream {
    /// A silent stream of `frame_bytes` frames.
    pub fn new(frame_bytes: usize) -> Result<Self, StreamError> {
        if frame_bytes == 0 || frame_bytes > MAX_FRAME_BYTES {
            return Err(StreamError::Format);
        }
        Ok(Self {
            held: Mutex::new(Held {
                bytes: Vec::new(),
                cursor: 0,
                played: 0,
                moved: None,
            }),
            frame_bytes,
        })
    }

    /// Bytes in one frame.
    #[must_use]
    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    /// Replace what is held with `sample`, played from its first frame. An
    /// empty sample is silence. The played count stays.
    pub fn set(&self, sample: &[u8]) -> Result<(), StreamError> {
        if sample.len() > MAX_SLICE_BYTES {
            return Err(StreamError::Hostile);
        }
        self.whole(sample)?;
        let mut held = self.lock();
        held.bytes.clear();
        held.bytes.extend_from_slice(sample);
        held.cursor = 0;
        Ok(())
    }

    /// Play `sample` after what is held. A stream that would hold more than
    /// [`MAX_STREAM_BYTES`] ahead of the device refuses it and stays as it was.
    pub fn append(&self, sample: &[u8]) -> Result<(), StreamError> {
        self.whole(sample)?;
        let mut held = self.lock();
        let ahead = held.bytes.len().saturating_sub(held.cursor);
        if ahead.saturating_add(sample.len()) > MAX_STREAM_BYTES {
            return Err(StreamError::Hostile);
        }
        if held.cursor > 0 && held.cursor.saturating_mul(2) >= held.bytes.len() {
            let taken = held.cursor.min(held.bytes.len());
            held.bytes.drain(..taken);
            held.cursor = 0;
        }
        held.bytes.extend_from_slice(sample);
        Ok(())
    }

    /// Fill `out` as the device callback does: the next frames, then
    /// silence. Returns the bytes written, whole frames only.
    pub fn pull(&self, out: &mut [u8]) -> usize {
        let frame = self.frame_bytes;
        let mut held = self.lock();
        let Held { bytes, cursor, .. } = &mut *held;
        let before = *cursor;
        let written = pull_frames(bytes, cursor, frame, out);
        let taken = (*cursor - before) / frame;
        if taken > 0 {
            held.played = held
                .played
                .saturating_add(u64::try_from(taken).unwrap_or(u64::MAX));
            held.moved = Some(Instant::now());
        }
        written
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        let held = self.lock();
        held.bytes.len().saturating_sub(held.cursor) / self.frame_bytes
    }

    /// Frames handed to the device since the stream was made, and when that
    /// count last moved.
    #[must_use]
    pub fn played_frames(&self) -> (u64, Option<Instant>) {
        let held = self.lock();
        (held.played, held.moved)
    }

    /// Drop every held frame. The played count stays.
    pub fn clear(&self) {
        let mut held = self.lock();
        held.bytes.clear();
        held.cursor = 0;
    }

    fn whole(&self, sample: &[u8]) -> Result<(), StreamError> {
        if sample.len().is_multiple_of(self.frame_bytes) {
            Ok(())
        } else {
            Err(StreamError::Truncated)
        }
    }

    fn lock(&self) -> MutexGuard<'_, Held> {
        match self.held.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// Copy the next frames from `cursor`. Past the end of `bytes` the rest of
/// `out` is silence and the cursor stays at the end.
fn pull_frames(bytes: &[u8], cursor: &mut usize, frame: usize, out: &mut [u8]) -> usize {
    if frame == 0 || out.len() < frame {
        return 0;
    }
    let room = out.len() - (out.len() % frame);
    let start = (*cursor).min(bytes.len());
    let copy = bytes.len().saturating_sub(start).min(room);
    let copy = copy - (copy % frame);
    out[..copy].copy_from_slice(&bytes[start..start + copy]);
    out[copy..room].fill(0);
    *cursor = start + copy;
    room
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::*;

    fn frames(values: &[u8]) -> Vec<u8> {
        values.iter().flat_map(|&value| [value; 8]).collect()
    }

    #[test]
    fn a_frame_size_outside_one_to_eight_channels_is_refused() {
        assert!(matches!(Stream::new(0), Err(StreamError::Format)));
        assert!(matches!(Stream::new(33), Err(StreamError::Format)));
        assert!(Stream::new(8).is_ok());
    }

    #[test]
    fn appended_samples_play_back_to_back_with_no_gap() {
        let stream = Stream::new(8).expect("stream");
        stream.append(&frames(&[1, 2, 3])).expect("first");
        let mut out = vec![9_u8; 16];
        assert_eq!(stream.pull(&mut out), 16);
        assert_eq!(out, frames(&[1, 2]));
        stream.append(&frames(&[4, 5])).expect("second");
        let mut out = vec![9_u8; 24];
        stream.pull(&mut out);
        assert_eq!(out, frames(&[3, 4, 5]));
        assert_eq!(stream.played_frames().0, 5);
    }

    #[test]
    fn past_the_end_is_silence_that_is_not_counted_as_played() {
        let stream = Stream::new(8).expect("stream");
        stream.append(&frames(&[1])).expect("sample");
        let mut out = vec![9_u8; 24];
        assert_eq!(stream.pull(&mut out), 24);
        assert_eq!(out, frames(&[1, 0, 0]));
        assert_eq!(stream.played_frames().0, 1);
        assert_eq!(stream.buffered_frames(), 0);
        stream.append(&frames(&[2])).expect("late");
        let mut out = vec![9_u8; 8];
        stream.pull(&mut out);
        assert_eq!(out, frames(&[2]));
    }

    #[test]
    fn set_replaces_what_is_held_and_clear_keeps_the_count() {
        let stream = Stream::new(8).expect("stream");
        stream.append(&frames(&[1, 2, 3])).expect("stream");
        let mut out = vec![0_u8; 8];
        stream.pull(&mut out);
        stream.set(&frames(&[7, 8])).expect("scrub");
        assert_eq!(stream.buffered_frames(), 2);
        let mut out = vec![0_u8; 16];
        stream.pull(&mut out);
        assert_eq!(out, frames(&[7, 8]));
        stream.append(&frames(&[4])).expect("more");
        stream.clear();
        assert_eq!(stream.buffered_frames(), 0);
        assert_eq!(stream.played_frames().0, 3);
    }

    #[test]
    fn a_partial_frame_or_too_much_ahead_is_refused_and_nothing_changes() {
        let stream = Stream::new(8).expect("stream");
        assert_eq!(stream.append(&[1, 2, 3]), Err(StreamError::Truncated));
        assert_eq!(stream.set(&[1, 2, 3]), Err(StreamError::Truncated));
        assert_eq!(
            stream.set(&vec![0_u8; MAX_SLICE_BYTES + 8]),
            Err(StreamError::Hostile)
        );
        stream.append(&vec![1_u8; MAX_STREAM_BYTES]).expect("full");
        assert_eq!(stream.append(&frames(&[2])), Err(StreamError::Hostile));
        assert_eq!(stream.buffered_frames(), MAX_STREAM_BYTES / 8);
    }

    #[test]
    fn taken_bytes_are_dropped_so_a_long_stream_never_fills() {
        let stream = Stream::new(8).expect("stream");
        let chunk = vec![5_u8; 4_096];
        let mut out = vec![0_u8; 4_096];
        for _ in 0..2_000 {
            stream.append(&chunk).expect("append");
            stream.pull(&mut out);
        }
        assert_eq!(stream.buffered_frames(), 0);
        assert_eq!(stream.played_frames().0, 2_000 * 4_096 / 8);
    }

    #[test]
    fn a_feeder_thread_and_the_callback_hear_every_frame_in_order() {
        let stream = Arc::new(Stream::new(8).expect("stream"));
        let feeder = Arc::clone(&stream);
        let total: u32 = 20_000;
        let writer = thread::spawn(move || {
            let mut next = 0_u32;
            while next < total {
                let mut chunk = Vec::new();
                for value in next..(next + 100).min(total) {
                    chunk.extend_from_slice(&value.to_le_bytes());
                    chunk.extend_from_slice(&value.to_le_bytes());
                }
                if feeder.append(&chunk).is_ok() {
                    next = (next + 100).min(total);
                }
                thread::yield_now();
            }
        });
        let mut heard = Vec::new();
        let mut out = vec![0_u8; 8 * 64];
        while heard.len() < total as usize {
            let before = stream.played_frames().0;
            stream.pull(&mut out);
            let taken = usize::try_from(stream.played_frames().0 - before).expect("count");
            for frame in out.as_chunks::<8>().0.iter().take(taken) {
                heard.push(u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]));
            }
            thread::yield_now();
        }
        writer.join().expect("writer");
        assert!(heard.iter().copied().eq(0..total));
    }
}
