//! A tracked target's path on the canvas, as the tracking job hands it to
//! the `Track` request.

use serde::{Deserialize, Serialize};

use crate::time::Micros;

/// The record type of a tracking result in `video_trackings`.
pub const VIDEO_TRACKING: &str = "video_tracking";

/// What the target's move may be. The reference editor's `tracker_type`
/// is 0 for an object and 1 for a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackMode {
    /// Move, scale and turn.
    Object,
    /// Four corners that move apart, as a tilting screen's do.
    Plane,
}

impl TrackMode {
    /// The reference editor's `tracker_type`.
    #[must_use]
    pub const fn tracker_type(self) -> i64 {
        match self {
            Self::Object => 0,
            Self::Plane => 1,
        }
    }
}

/// The target's four corners at one timeline time, in canvas transform
/// units: 0 is the middle, 1 is half the canvas, y up.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackSample {
    pub time: Micros,
    pub corners: [(f64, f64); 4],
}

/// A track: the mode it ran in and the target's corners frame by frame, in
/// timeline order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackPath {
    pub mode: TrackMode,
    pub samples: Vec<TrackSample>,
}

/// What a follower takes from the target besides its move: its growth
/// (`scale`, the reference editor's `enable_scale`) and the gap to it
/// growing with it (`distance`, its `enable_relative_distance`). Both are
/// on unless said otherwise, as a record from before they were stored
/// reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FollowWith {
    #[serde(default = "on")]
    pub scale: bool,
    #[serde(default = "on")]
    pub distance: bool,
}

impl Default for FollowWith {
    fn default() -> Self {
        Self {
            scale: true,
            distance: true,
        }
    }
}

const fn on() -> bool {
    true
}

/// The record type of camera tracking: the clip's own picture moves so a
/// subject on it holds still on the canvas (the reference editor's object
/// lock, `lock_object`).
pub const LOCK_OBJECT: &str = "lock_object";

/// Camera tracking's choices: `fit` zooms the picture just enough that its
/// edges never show (Fit to canvas), `keep_size` scales it against the
/// subject so the subject keeps its size (Lock object size), and `blur`
/// fills what the moving picture uncovers with a blurred copy of it (Blur
/// canvas).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockWith {
    #[serde(default)]
    pub fit: bool,
    #[serde(default)]
    pub keep_size: bool,
    #[serde(default = "on")]
    pub blur: bool,
}

impl Default for LockWith {
    /// The reference editor's first choices: only Blur canvas on.
    fn default() -> Self {
        Self {
            fit: false,
            keep_size: false,
            blur: true,
        }
    }
}
