//! What a file says about when it was recorded.

use cutlass_codec::Timescale;

/// The clocks a recorder stamped a file with. Each is absent when the file
/// has none, or has one that cannot be right.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FileClock {
    /// The timecode at the file's time zero.
    pub timecode: Option<Timecode>,
    /// When the file says it was made, in seconds from the start of 1970
    /// UTC. It is only a guess at when the recording started: it counts
    /// whole seconds, some cameras stamp the end of the take, some stamp
    /// their local time, and an app that wrote the file again stamps that.
    pub created: Option<i64>,
}

/// A time of day in the file's own timescale.
///
/// It counts real time, not digits: a 29.97 frame counter that reads
/// `01:00:00:00` without dropping frames is 3,603.6 seconds in. Two devices
/// that share a clock agree at any mix of rates that is all NTSC or all
/// whole. A counter that was never set reads zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timecode {
    /// Ticks since midnight. Below zero when the file starts before it.
    pub ticks: i64,
    /// Ticks from one midnight to the next, where the counter starts over.
    pub day: i64,
    pub timescale: Timescale,
}
