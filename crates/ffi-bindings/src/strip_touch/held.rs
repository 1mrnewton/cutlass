//! A held clip as the phones read it: small and flat, as it crosses on every
//! finger move.

use super::DropSpot;

/// What a finger took hold of on a clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum StripGrab {
    /// The whole clip, off main.
    Move,
    TrimStart,
    TrimEnd,
}

impl From<StripGrab> for cutlass_ffi::Grab {
    fn from(grab: StripGrab) -> Self {
        match grab {
            StripGrab::Move => Self::Move,
            StripGrab::TrimStart => Self::TrimStart,
            StripGrab::TrimEnd => Self::TrimEnd,
        }
    }
}

/// A drag that has begun.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct HeldStart {
    /// What to ask `Editor.drag_snap` with.
    pub snap_us: i64,
    pub look: HeldLook,
}

/// How the held clip shows now.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct HeldLook {
    /// The drag's number, for `give_snap` and `landed`.
    pub drag: u64,
    /// The time of the line the clip or edge is pulled to.
    pub line_us: Option<i64>,
    /// Time is sliding under the finger: call `tick` each frame.
    pub ticking: bool,
    pub place: HeldPlace,
}

/// Where the held clip shows, in points, or dp, from where it rests.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum HeldPlace {
    Move {
        x: f64,
        y: f64,
        /// The middle of the gap where the drop would open a row, down from
        /// the top of main with the rows as scrolled. Nil when it opens none.
        opens_y: Option<f64>,
    },
    Trim {
        /// How far right the clip's left edge has gone.
        cut: f64,
        width: f64,
        /// The time `width` covers.
        shown_us: i64,
        /// How far right the clips and cuts on main at or after the clip's
        /// resting end go, as main stays packed. 0 off main.
        push: f64,
        /// How far left Cover and Sound go with the first main clip's start:
        /// 0 or less.
        lead: f64,
        /// Where the edge is, for the frames the trim would show.
        edge_us: i64,
    },
}

/// What one frame of sliding time does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct StripTick {
    /// Where to seek. A seek stops at the ends of the timeline.
    pub seek_us: Option<i64>,
    /// Whether to tick again.
    pub going: bool,
}

/// What a lifted finger records.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum Dropped {
    Nothing,
    /// For `Editor.move_clip`.
    Move {
        clip_id: String,
        spot: DropSpot,
        start_us: i64,
        snap_us: i64,
    },
    /// For `Editor.trim`.
    Trim {
        clip_id: String,
        start_edge: bool,
        time_us: i64,
        snap_us: i64,
    },
}

impl From<cutlass_ffi::HeldStart> for HeldStart {
    fn from(start: cutlass_ffi::HeldStart) -> Self {
        Self {
            snap_us: start.snap.0,
            look: start.look.into(),
        }
    }
}

impl From<cutlass_ffi::HeldLook> for HeldLook {
    fn from(look: cutlass_ffi::HeldLook) -> Self {
        Self {
            drag: look.drag,
            line_us: look.line.map(|line| line.0),
            ticking: look.ticking,
            place: match look.place {
                cutlass_ffi::HeldPlace::Move { x, y, opens_y } => HeldPlace::Move { x, y, opens_y },
                cutlass_ffi::HeldPlace::Trim {
                    cut,
                    width,
                    shown,
                    push,
                    lead,
                    edge,
                } => HeldPlace::Trim {
                    cut,
                    width,
                    shown_us: shown.0,
                    push,
                    lead,
                    edge_us: edge.0,
                },
            },
        }
    }
}

impl From<cutlass_ffi::Tick> for StripTick {
    fn from(tick: cutlass_ffi::Tick) -> Self {
        Self {
            seek_us: tick.seek.map(|seek| seek.0),
            going: tick.going,
        }
    }
}

impl From<cutlass_ffi::Dropped> for Dropped {
    fn from(dropped: cutlass_ffi::Dropped) -> Self {
        match dropped {
            cutlass_ffi::Dropped::Nothing => Self::Nothing,
            cutlass_ffi::Dropped::Move {
                clip,
                spot,
                start,
                snap,
            } => Self::Move {
                clip_id: clip.as_str().to_owned(),
                spot: spot.into(),
                start_us: start.0,
                snap_us: snap.0,
            },
            cutlass_ffi::Dropped::Trim {
                clip,
                start_edge,
                time,
                snap,
            } => Self::Trim {
                clip_id: clip.as_str().to_owned(),
                start_edge,
                time_us: time.0,
                snap_us: snap.0,
            },
        }
    }
}
