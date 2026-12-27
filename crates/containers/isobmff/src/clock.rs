//! When a movie says it was recorded: `mvhd`'s creation time and a `tmcd`
//! timecode track (QuickTime File Format, "Timecode Sample Description").
//!
//! The media sample of a timecode track is a 32-bit frame number. The
//! description has a flag that is meant to tell a frame number from packed
//! hours, minutes, seconds and frames; writers leave it clear on frame
//! numbers, so FFmpeg does not go by it and neither does this. The sample is
//! read from the file, so nothing here is checked until it is asked for.

use cutlass_container::Timecode;

use crate::legacy::{Edit, StreamParams, Timescale};

pub(crate) const TIMECODE_ENTRY: [u8; 4] = *b"tmcd";

/// Seconds from the start of 1904, `mvhd`'s zero, to the start of 1970.
const EPOCH: i64 = 2_082_844_800;
/// The end of the year 9999. A creation time after it is not one.
const LAST_SECOND: i64 = 253_402_300_799;
const DAY_SECONDS: i64 = 86_400;
/// Frames in a day of 30-frame seconds that drop two numbers a minute, but
/// for each tenth minute.
const DROP_DAY: i64 = 2_589_408;
/// The description's drop-frame flag.
const DROP: u32 = 1;

/// `mvhd`'s creation time in seconds from the start of 1970. 0 is absent.
///
/// Some devices count from 1970 although the box counts from 1904. That
/// reads as a year before 1970, when there were no such files, so it is
/// taken as what they meant, as FFmpeg takes it.
pub(crate) fn unix_seconds(stored: u64) -> Option<i64> {
    let stored = i64::try_from(stored).ok().filter(|stored| *stored > 0)?;
    let seconds = if stored >= EPOCH {
        stored - EPOCH
    } else {
        stored
    };
    (seconds <= LAST_SECOND).then_some(seconds)
}

/// The place in a track's media that plays at the movie's time zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Origin {
    /// The media time the track's first edit starts at.
    pub media: i64,
    /// How long after the movie's time zero it plays, in the timescale the
    /// origin was asked for in.
    pub lead: i64,
}

pub(crate) fn origin(edits: &[Edit], movie: Timescale, counter: u32) -> Origin {
    let mut empty = 0_u64;
    for edit in edits {
        match edit.media_time {
            Some(media) => {
                let lead = i64::try_from(empty).unwrap_or(i64::MAX);
                return Origin {
                    media,
                    lead: scaled(lead, movie.get(), counter).unwrap_or(0),
                };
            }
            None => empty = empty.saturating_add(edit.segment_duration),
        }
    }
    Origin { media: 0, lead: 0 }
}

/// A timecode track's description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Counter {
    /// The timescale a frame's length is in.
    pub timescale: u32,
    /// The track's own.
    media: u32,
    frame: i64,
    /// Whole frames a second of digits counts, rounded from the rate.
    rate: i64,
    /// Frames a second the stored number counts: half of `rate` in some
    /// files of 50 and more frames a second.
    counted: i64,
    drop: bool,
}

impl Counter {
    /// `None` when the description is cut short or its rate is not one.
    pub(crate) fn of(params: &StreamParams) -> Option<Self> {
        // Six reserved bytes, the data reference, four reserved, then the
        // flags, timescale, frame length and frames a second.
        let entry = &params.extradata;
        let word = |at: usize| {
            let bytes = entry.get(at..at.checked_add(4)?)?;
            Some(u32::from_be_bytes(bytes.try_into().ok()?))
        };
        let flags = word(12)?;
        let timescale = word(16)?;
        let frame = i64::from(word(20)?);
        let counted = i64::from(*entry.get(24)?);
        if timescale == 0 || frame == 0 || counted == 0 {
            return None;
        }
        let ticks = i64::from(timescale);
        let rate = (ticks + frame / 2) / frame;
        if rate == 0 {
            return None;
        }
        // 29 for 29.97 is the rate rounded down, not another count.
        let counted = if counted == ticks / frame {
            rate
        } else {
            counted
        };
        Some(Self {
            timescale,
            media: params.timescale.get(),
            frame,
            rate,
            counted,
            drop: flags & DROP != 0 && rate % 30 == 0,
        })
    }

    /// The timecode at the movie's time zero, from frame `number` stored in
    /// the sample at `dts`. `None` for a number that is not a time of day.
    pub(crate) fn timecode(&self, number: i32, dts: i64, origin: Origin) -> Option<Timecode> {
        let number = i64::from(u32::try_from(number).ok()?);
        let frames = number.checked_mul(self.rate)? / self.counted;
        let day = if self.drop {
            DROP_DAY * (self.rate / 30)
        } else {
            DAY_SECONDS * self.rate
        };
        if frames >= day {
            return None;
        }
        let into = scaled(origin.media.checked_sub(dts)?, self.media, self.timescale)?;
        Some(Timecode {
            ticks: frames
                .checked_mul(self.frame)?
                .checked_add(into)?
                .checked_sub(origin.lead)?,
            day: day.checked_mul(self.frame)?,
            timescale: cutlass_codec::Timescale::new(self.timescale),
        })
    }
}

fn scaled(ticks: i64, from: u32, to: u32) -> Option<i64> {
    if from == 0 {
        return None;
    }
    let product = i128::from(ticks) * i128::from(to);
    i64::try_from(product.div_euclid(i128::from(from))).ok()
}

#[cfg(test)]
mod tests;
