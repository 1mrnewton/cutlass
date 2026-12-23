//! WASAPI is not available on this host.

use std::mem::size_of_val;
use std::time::Instant;

use cutlass_audio_stream::Stream;

use crate::format::float_stereo;
use crate::preview::{QueueError, layout};

/// A WASAPI output. This host cannot open one.
pub struct OutputQueue {
    stream: Stream,
}

/// Appends to a queue's stream from another thread. This host has none.
#[derive(Clone)]
pub struct StreamSink;

impl StreamSink {
    /// Play `sample` after what is held. This host has no device.
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        let _ = sample;
        Err(QueueError::NoDevice)
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        0
    }

    /// Drop every held frame.
    pub fn clear(&self) {}
}

impl OutputQueue {
    /// Open the default shared-mode output at `rate` hertz and `channels`.
    ///
    /// The preview format is 48 kHz stereo `f32`. This host has no WASAPI
    /// device, so a matching format is still [`QueueError::NoDevice`].
    pub fn open(rate: u32, channels: u16) -> Result<Self, QueueError> {
        let frame = layout(rate, channels)?;
        let format = float_stereo(rate);
        if size_of_val(&format) != 40 {
            return Err(QueueError::Format);
        }
        let _stream = Stream::new(frame)?;
        Err(QueueError::NoDevice)
    }

    /// Replace what the render thread plays.
    pub fn set_sample(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.stream.set(sample)?)
    }

    /// Play `sample` after what is held.
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.stream.append(sample)?)
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.stream.buffered_frames()
    }

    /// Frames handed to the device, and when that count last moved.
    #[must_use]
    pub fn played_frames(&self) -> (u64, Option<Instant>) {
        self.stream.played_frames()
    }

    /// Frames the device takes at once. This host has none.
    #[must_use]
    pub fn buffer_frames(&self) -> u64 {
        0
    }

    /// Frames the device holds before they are heard. This host has none.
    #[must_use]
    pub fn latency_frames(&self) -> u64 {
        0
    }

    /// Drop every held frame.
    pub fn clear(&self) {
        self.stream.clear();
    }

    /// Whether the device still plays. This host has none.
    pub fn resume(&self) -> Result<(), QueueError> {
        Err(QueueError::NoDevice)
    }

    /// A handle another thread can append through. This host has none.
    #[must_use]
    pub fn sink(&self) -> StreamSink {
        StreamSink
    }

    /// Copy the next frames into `out`.
    pub fn fill(&self, out: &mut [u8]) -> usize {
        self.stream.pull(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_refuses_a_bad_format_and_has_no_device_here() {
        assert!(matches!(OutputQueue::open(0, 2), Err(QueueError::Format)));
        assert!(matches!(
            OutputQueue::open(48_000, 1),
            Err(QueueError::Format)
        ));
        assert!(matches!(
            OutputQueue::open(48_000, 2),
            Err(QueueError::NoDevice)
        ));
        assert_eq!(StreamSink.append(&[0_u8; 8]), Err(QueueError::NoDevice));
    }
}
