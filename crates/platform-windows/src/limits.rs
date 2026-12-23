//! Bounds for one Media Foundation session.
//!
//! A Media Foundation transform will allocate for whatever size
//! the caller names. These caps reject that size before a framework call.

// The audio caps are here for the AAC transform, which is not wired yet.
#![allow(dead_code)]

use std::time::{Duration, Instant};

use cutlass_decode::CodecError;

/// Longest picture edge this crate will decode or encode.
pub const MAX_EDGE: u32 = 8_192;

/// Most pixels in one picture.
pub const MAX_PIXELS: u64 = 16_777_216;

/// Largest compressed packet this crate will hand to a framework.
pub const MAX_PACKET: usize = 16 * 1024 * 1024;

/// Most audio channels. Matches the shared layout cap.
pub const MAX_CHANNELS: usize = 8;

/// Highest sample rate, in hertz.
pub const MAX_RATE: u32 = 192_000;

/// A picture whose edges and pixel count sit inside the caps.
pub fn picture_ok(width: u32, height: u32) -> Result<(), CodecError> {
    if width == 0 || height == 0 {
        return Err(CodecError::InvalidApi {
            what: "empty picture",
        });
    }
    if width > MAX_EDGE || height > MAX_EDGE {
        return Err(CodecError::Limit {
            what: "picture edge",
        });
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(CodecError::Limit {
            what: "picture pixels",
        })?;
    if pixels > MAX_PIXELS {
        return Err(CodecError::Limit {
            what: "picture pixels",
        });
    }
    Ok(())
}

/// Even edges, for codecs that sample chroma on a 2-pixel grid.
pub fn even_picture(width: u32, height: u32) -> Result<(), CodecError> {
    picture_ok(width, height)?;
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(CodecError::Unsupported {
            what: "odd video size",
        });
    }
    Ok(())
}

/// Widest padding a coded picture carries past what is shown: one HEVC
/// coding tree unit.
const PADDING: u32 = 64;

/// The size to show of a decoded picture `coded` wide and high: what the
/// decoder says is shown, or `before`, the size until now, while the coded
/// picture is that size and no more than padding. A stream may change its
/// size as it plays, so the new one is held to the caps like the first.
pub fn shown_size(
    before: (u32, u32),
    coded: (u32, u32),
    said: Option<(u32, u32)>,
) -> Result<(u32, u32), CodecError> {
    let pads = |before: u32, coded: u32| coded.checked_sub(before).is_some_and(|pad| pad < PADDING);
    let (width, height) = said.unwrap_or(if pads(before.0, coded.0) && pads(before.1, coded.1) {
        before
    } else {
        coded
    });
    let shown = (width.min(coded.0), height.min(coded.1));
    // The last row or column of an odd size is left out of 4:2:0.
    picture_ok(shown.0 & !1, shown.1 & !1)?;
    Ok(shown)
}

/// How long an asynchronous transform has gone without an event, asked each
/// time its queue is found empty.
pub struct Quiet {
    last: Instant,
    spent: Duration,
}

impl Quiet {
    /// The most that one look at the clock adds. Windows' clock goes on
    /// while the PC sleeps
    /// (<https://learn.microsoft.com/en-us/windows/win32/sysinfo/acquiring-high-resolution-time-stamps>),
    /// so a PC that wakes would otherwise find a healthy encoder silent for
    /// hours, and give up on it before it could go on.
    const STEP: Duration = Duration::from_secs(1);

    pub fn since(now: Instant) -> Self {
        Self {
            last: now,
            spent: Duration::ZERO,
        }
    }

    /// The silence up to `now`.
    pub fn until(&mut self, now: Instant) -> Duration {
        self.spent += now.saturating_duration_since(self.last).min(Self::STEP);
        self.last = now;
        self.spent
    }
}

/// A packet small enough to copy into a framework buffer.
pub fn packet_ok(len: usize) -> Result<(), CodecError> {
    if len == 0 {
        return Err(CodecError::InvalidApi {
            what: "empty packet",
        });
    }
    if len > MAX_PACKET {
        return Err(CodecError::Limit {
            what: "packet bytes",
        });
    }
    Ok(())
}

/// Sample rate and channel count AudioToolbox will be asked to open.
pub fn audio_ok(rate: u32, channels: usize) -> Result<(), CodecError> {
    if rate == 0 || channels == 0 {
        return Err(CodecError::InvalidApi {
            what: "audio format",
        });
    }
    if rate > MAX_RATE {
        return Err(CodecError::Limit {
            what: "sample rate",
        });
    }
    if channels > MAX_CHANNELS {
        return Err(CodecError::Limit { what: "channels" });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_inside_the_cap_is_accepted() {
        assert!(picture_ok(1, 1).is_ok());
        assert!(picture_ok(MAX_EDGE, 1).is_ok());
        assert!(even_picture(2, 2).is_ok());
    }

    #[test]
    fn a_stream_that_changes_size_is_shown_at_the_new_one() {
        // The padding of a 1080-row picture stays hidden.
        assert_eq!(
            shown_size((1920, 1080), (1920, 1088), None),
            Ok((1920, 1080))
        );
        // What the decoder says is shown wins.
        assert_eq!(
            shown_size((640, 360), (1920, 1088), Some((1920, 1080))),
            Ok((1920, 1080))
        );
        // Larger, smaller and turned: never the old size cut from the new.
        for coded in [(1280, 720), (320, 180), (360, 640)] {
            assert_eq!(shown_size((640, 360), coded, None), Ok(coded));
        }
        // More than the buffer holds is not shown.
        assert_eq!(
            shown_size((640, 360), (640, 368), Some((4096, 4096))),
            Ok((640, 368))
        );
        for coded in [(0, 0), (1, 1), (MAX_EDGE + 2, 16), (MAX_EDGE, MAX_EDGE)] {
            assert!(shown_size((640, 360), coded, None).is_err(), "{coded:?}");
        }
    }

    #[test]
    fn a_pc_that_slept_does_not_make_an_encoder_look_stalled() {
        let start = Instant::now();
        let mut quiet = Quiet::since(start);
        let mut now = start;
        for _ in 0..500 {
            now += Duration::from_millis(10);
            quiet.until(now);
        }
        assert_eq!(quiet.until(now), Duration::from_secs(5));
        now += Duration::from_secs(8 * 60 * 60);
        assert_eq!(quiet.until(now), Duration::from_secs(6));
        // An encoder that stays silent is still given up on.
        for _ in 0..1500 {
            now += Duration::from_millis(10);
            quiet.until(now);
        }
        assert!(quiet.until(now) > Duration::from_secs(20));
    }

    #[test]
    fn an_empty_edge_is_an_invalid_call() {
        assert_eq!(
            picture_ok(0, 1),
            Err(CodecError::InvalidApi {
                what: "empty picture",
            })
        );
    }

    #[test]
    fn an_edge_past_the_cap_is_a_limit() {
        assert_eq!(
            picture_ok(MAX_EDGE + 1, 1),
            Err(CodecError::Limit {
                what: "picture edge"
            })
        );
    }

    #[test]
    fn too_many_pixels_is_a_limit() {
        let width = MAX_EDGE;
        let height = 4_096u32;
        assert!(u64::from(width) * u64::from(height) > MAX_PIXELS);
        assert_eq!(
            picture_ok(width, height),
            Err(CodecError::Limit {
                what: "picture pixels",
            })
        );
    }

    #[test]
    fn an_odd_video_size_is_unsupported() {
        assert_eq!(
            even_picture(3, 2),
            Err(CodecError::Unsupported {
                what: "odd video size",
            })
        );
    }

    #[test]
    fn an_empty_packet_is_an_invalid_call() {
        assert_eq!(
            packet_ok(0),
            Err(CodecError::InvalidApi {
                what: "empty packet",
            })
        );
    }

    #[test]
    fn a_packet_past_the_cap_is_a_limit() {
        assert_eq!(
            packet_ok(MAX_PACKET + 1),
            Err(CodecError::Limit {
                what: "packet bytes"
            })
        );
        assert!(packet_ok(MAX_PACKET).is_ok());
    }

    #[test]
    fn audio_rejects_a_zero_rate_and_a_rate_past_the_cap() {
        assert_eq!(
            audio_ok(0, 1),
            Err(CodecError::InvalidApi {
                what: "audio format",
            })
        );
        assert_eq!(
            audio_ok(MAX_RATE + 1, 1),
            Err(CodecError::Limit {
                what: "sample rate"
            })
        );
        assert_eq!(
            audio_ok(48_000, MAX_CHANNELS + 1),
            Err(CodecError::Limit { what: "channels" })
        );
        assert!(audio_ok(48_000, MAX_CHANNELS).is_ok());
    }
}
