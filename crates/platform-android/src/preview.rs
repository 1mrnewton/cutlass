//! The preview format and the queue's errors. The held sound itself is
//! [`cutlass_audio_stream::Stream`], shared with the other platforms.

use cutlass_audio_stream::StreamError;

/// The preview queue only opens 48 kHz stereo `f32`.
const PREVIEW_RATE: u32 = 48_000;
const PREVIEW_CHANNELS: u16 = 2;

/// The output queue could not take the sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueError {
    /// The host did not open an output device.
    NoDevice,
    /// The rate or channel count is not the preview format.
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

/// Frame size for the preview format. Any other rate or channel count is refused.
pub(crate) fn layout(rate: u32, channels: u16) -> Result<usize, QueueError> {
    if rate != PREVIEW_RATE || channels != PREVIEW_CHANNELS {
        return Err(QueueError::Format);
    }
    Ok(usize::from(PREVIEW_CHANNELS) * size_of::<f32>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_preview_layout_is_stereo_at_48_khz() {
        assert_eq!(layout(48_000, 2), Ok(8));
        assert_eq!(layout(0, 2), Err(QueueError::Format));
        assert_eq!(layout(44_100, 2), Err(QueueError::Format));
        assert_eq!(layout(48_000, 1), Err(QueueError::Format));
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
}
