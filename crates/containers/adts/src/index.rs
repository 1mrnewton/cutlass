//! Where every ADTS frame is, in about two bytes a frame.
//!
//! A frame's length and its count of raw blocks fit 15 bits, so a frame that
//! follows the one before it needs no position of its own. A row with a full
//! position and time starts every [`ROW_FRAMES`] frames, and after every
//! break in the frames.

use cutlass_container::OpenError;

/// Frames that share one row at most.
const ROW_FRAMES: usize = 64;
/// Rows kept. A file with more has junk between hundreds of thousands of
/// its frames.
const MAX_ROWS: usize = 1 << 20;
/// Bits of a stride that hold the frame length. The two above hold the raw
/// blocks past the first.
const LENGTH_BITS: u32 = 13;
/// Samples in a raw block.
const BLOCK: u64 = 1024;

/// The first of a run of frames with nothing between them.
#[derive(Clone, Copy, Debug)]
struct Row {
    frame: usize,
    position: u64,
    samples: u64,
}

/// One frame of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub position: u64,
    /// Samples before it.
    pub samples: u64,
}

/// A frame a time falls in, and the rows looked at to find it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    pub frame: Frame,
    pub rows: u32,
}

#[derive(Debug, Default)]
pub struct FrameIndex {
    rows: Vec<Row>,
    strides: Vec<u16>,
    /// Byte just past the last frame.
    end: u64,
    samples: u64,
}

impl FrameIndex {
    /// Adds the frame of `length` bytes with `blocks` raw blocks at
    /// `position`, at or past the end of the last one.
    pub fn push(
        &mut self,
        position: u64,
        length: usize,
        blocks: u8,
        max_frames: u32,
    ) -> Result<(), OpenError> {
        let limit = usize::try_from(max_frames).unwrap_or(usize::MAX);
        if self.strides.len() >= limit {
            return Err(too_many(self.strides.len(), limit));
        }
        let stride = u16::try_from(length)
            .ok()
            .filter(|&length| length < 1 << LENGTH_BITS && blocks <= 4)
            .map(|length| length | (u16::from(blocks.saturating_sub(1)) << LENGTH_BITS))
            .ok_or_else(|| too_many(length, 1 << LENGTH_BITS))?;
        let run = self
            .rows
            .last()
            .map_or(ROW_FRAMES, |row| self.strides.len() - row.frame);
        if run >= ROW_FRAMES || position != self.end {
            if self.rows.len() >= MAX_ROWS {
                return Err(too_many(self.rows.len(), MAX_ROWS));
            }
            self.rows.push(Row {
                frame: self.strides.len(),
                position,
                samples: self.samples,
            });
        }
        self.strides.push(stride);
        let (bytes, samples) = unpack(stride);
        self.end = position.saturating_add(bytes);
        self.samples = self.samples.saturating_add(samples);
        Ok(())
    }

    pub fn frames(&self) -> usize {
        self.strides.len()
    }

    /// Samples in every frame.
    pub const fn samples(&self) -> u64 {
        self.samples
    }

    /// Byte just past the last frame.
    pub const fn end(&self) -> u64 {
        self.end
    }

    /// Byte of the first frame.
    pub fn first(&self) -> Option<u64> {
        self.rows.first().map(|row| row.position)
    }

    /// The last frame that starts at or before `samples`.
    pub fn find(&self, samples: u64) -> Option<Found> {
        let mut rows = 0;
        let after = self.rows.partition_point(|row| {
            rows += 1;
            row.samples <= samples
        });
        let row = self.rows.get(after.checked_sub(1)?)?;
        let mut frame = Frame {
            position: row.position,
            samples: row.samples,
        };
        let stop = self
            .rows
            .get(after)
            .map_or(self.strides.len(), |next| next.frame);
        for &stride in self.strides.get(row.frame..stop)?.iter() {
            let (bytes, count) = unpack(stride);
            if frame.samples.saturating_add(count) > samples {
                break;
            }
            frame.position = frame.position.saturating_add(bytes);
            frame.samples = frame.samples.saturating_add(count);
        }
        Some(Found { frame, rows })
    }
}

/// A stride's bytes and samples.
fn unpack(stride: u16) -> (u64, u64) {
    let blocks = u64::from(stride >> LENGTH_BITS) + 1;
    (u64::from(stride & ((1 << LENGTH_BITS) - 1)), blocks * BLOCK)
}

fn too_many(have: usize, limit: usize) -> OpenError {
    OpenError::HostileSize {
        declared: u64::try_from(have).unwrap_or(u64::MAX).saturating_add(1),
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
}

#[cfg(test)]
mod tests {
    use super::{Frame, FrameIndex, MAX_ROWS};
    use cutlass_container::OpenError;

    #[test]
    fn every_time_finds_the_frame_a_plain_list_gives() {
        let mut index = FrameIndex::default();
        let mut list = Vec::new();
        let (mut position, mut samples, mut seed) = (10u64, 0u64, 7u32);
        for _ in 0..1_000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let length = 7 + (seed >> 8) % 8185;
            let blocks = u8::try_from((seed >> 28) % 4 + 1).unwrap();
            // Junk before one frame in sixteen.
            if (seed >> 4).is_multiple_of(16) {
                position += 3;
            }
            index
                .push(position, usize::try_from(length).unwrap(), blocks, 1_000)
                .unwrap();
            list.push(Frame { position, samples });
            position += u64::from(length);
            samples += u64::from(blocks) * 1024;
        }
        assert_eq!(index.frames(), 1_000);
        assert_eq!((index.end(), index.samples()), (position, samples));
        assert_eq!(index.first(), Some(list[0].position));
        for time in (0..samples).step_by(511) {
            let wanted = list.partition_point(|frame| frame.samples <= time) - 1;
            assert_eq!(index.find(time).unwrap().frame, list[wanted], "{time}");
        }
        assert!(matches!(
            index.push(position, 7, 1, 1_000),
            Err(OpenError::HostileSize { limit: 1_000, .. })
        ));
    }

    #[test]
    fn the_index_takes_a_few_bytes_a_frame_and_breaks_are_bounded() {
        let mut index = FrameIndex::default();
        for frame in 0..1_000_000u64 {
            index.push(frame * 7, 7, 1, u32::MAX).unwrap();
        }
        let held = index.strides.len() * size_of::<u16>() + index.rows.len() * 24;
        assert!(held < 2_500_000, "{held}");
        let mut broken = FrameIndex::default();
        let refused =
            (0..2_000_000u64).find(|&frame| broken.push(frame * 8, 7, 1, u32::MAX).is_err());
        assert_eq!(refused, u64::try_from(MAX_ROWS).ok());
        assert!(FrameIndex::default().find(0).is_none());
    }
}
