//! Follows a target through frames.
//!
//! The shell decodes each frame, turns it into a small [`Gray`] copy and
//! hands them to a [`Tracker`] one at a time, in reverse to track back.
//! The target is four corners in unit coordinates of the frame (0 to 1,
//! x right, y down). Points inside it are followed with pyramidal
//! Lucas-Kanade and a forward-backward check, then a RANSAC fit finds the
//! target's move: [`Mode::Object`] fits move, scale and turn,
//! [`Mode::Plane`] fits a homography so all four corners follow a tilt.
//! Each step answers the new corners and a confidence, [`Step::Hidden`]
//! while the target is out of sight and looked for again by correlation,
//! or [`Step::Lost`] once it stayed away too long.
//!
//! [`Camera`] measures how the whole picture moved through a clip, for
//! steadying it, and [`plan`] turns that into a steady clip.
//! [`plan_reframe`] places Auto reframe's window over a clip from where its
//! subject was found. [`link_faces`] follows the faces found in a clip's
//! samples, for Retouch.
//!
//! Pure Rust; no model, no file.

mod background;
mod faces;
mod fit;
mod flow;
mod gray;
mod guided;
mod points;
mod quad;
mod reframe;
mod search;
mod stabilize;

use fit::{Model, Random, ransac};
use gray::Pyramid;
use quad::Corners;

pub use background::{Backdrop, Plane, align};
pub use faces::{Face, FaceAt, FaceTrack, MAX_FACES, Seen, link_faces};
pub use gray::{GRAY_SIDE, Gray, MAX_SIDE, shrink};
pub use guided::{AGREE, Guide, Guided, TRUST};
pub use reframe::{Follow, Subject, plan_reframe, window_size};
pub use stabilize::{Camera, Correction, Move, Path, Plan, Strength, plan};

/// What the target's move may be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Move, scale and turn: a face, a person, a ball.
    Object,
    /// Four corners that move apart: a screen, a sign, a number plate.
    Plane,
}

/// Four corners in unit coordinates of the frame (0 to 1, x right, y
/// down), in order around the target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quad(pub [(f64, f64); 4]);

impl Quad {
    /// The box at `x`, `y` (its top left) that is `width` by `height`.
    #[must_use]
    pub fn from_box(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self([
            (x, y),
            (x + width, y),
            (x + width, y + height),
            (x, y + height),
        ])
    }

    /// The middle of the four corners.
    #[must_use]
    pub fn middle(&self) -> (f64, f64) {
        Corners(self.0).middle()
    }

    fn to_pixels(self, width: u32, height: u32) -> Corners {
        let (w, h) = (f64::from(width), f64::from(height));
        Corners(self.0.map(|(x, y)| (x * w, y * h)))
    }

    fn from_pixels(corners: Corners, width: u32, height: u32) -> Self {
        let (w, h) = (f64::from(width), f64::from(height));
        Self(corners.0.map(|(x, y)| (x / w, y / h)))
    }
}

/// What one frame gave.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// The target's corners in this frame, and how sure the fit is, 0 to 1.
    Tracked { quad: Quad, confidence: f32 },
    /// Too few points agree, the target jumped, folded or left the frame.
    /// The tracker looks for it in the next frames.
    Hidden,
    /// The target stayed hidden for [`MAX_HIDDEN`] frames. Every later
    /// step answers this too.
    Lost,
}

/// Why tracking could not start or go on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MotionError {
    /// The frame is empty, too large, or its pixels do not fill it.
    Frame { reason: String },
    /// The target is folded, too small, not a number, or off the frame.
    Target { reason: String },
    /// The target has too little texture to follow.
    Featureless,
    /// A camera path's frame rate or size is not usable.
    Path { reason: String },
}

impl std::fmt::Display for MotionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Frame { reason } => write!(f, "bad frame: {reason}"),
            Self::Target { reason } => write!(f, "bad target: {reason}"),
            Self::Featureless => f.write_str("the target has too little detail to follow"),
            Self::Path { reason } => write!(f, "bad camera path: {reason}"),
        }
    }
}

impl std::error::Error for MotionError {}

/// The smallest target, in grey-copy pixels.
const MIN_AREA: f64 = 100.0;

/// A pair agrees with the fit within this many grey-copy pixels.
const THRESHOLD: f64 = 1.5;

/// The share of followed points that must agree with the fit.
const MIN_AGREEMENT: f64 = 0.3;

/// The share of the points carried into a frame that must agree with the
/// fit. When the target vanishes, a few stray points can still agree on
/// standing still; this keeps them from passing for the target.
const MIN_KEPT: f64 = 0.25;

/// The most the target's area may grow or shrink in one frame.
const MAX_GROWTH: f64 = 1.6;

/// Fresh points are picked when fewer than this share of the first remain.
const RESEED: f64 = 0.6;

/// The most frames a target may stay hidden and still be found again:
/// about two seconds.
pub const MAX_HIDDEN: usize = 60;

/// A frame tracked at least this surely keeps the target's picture.
const KEEP_PICTURE: f32 = 0.6;

/// The fixed seed of RANSAC's picks.
const SEED: u64 = 0x5eed_c0de_cafe_f00d;

/// A followed point: where it is now, and where it was in the first
/// frame. Every fit runs from the first frame to the current one, so small
/// errors in one frame's fit do not add up over the track.
#[derive(Clone, Copy, Debug)]
struct Point {
    at: (f32, f32),
    origin: (f64, f64),
}

/// Follows one target from frame to frame.
pub struct Tracker {
    mode: Mode,
    width: u32,
    height: u32,
    prev: Pyramid,
    /// The target in the first frame, and in the last.
    origin: Corners,
    corners: Corners,
    points: Vec<Point>,
    first: usize,
    random: Random,
    /// The move from the first frame to the last tracked one.
    model: Model,
    /// The target's picture, to find it again when hidden.
    template: Option<search::Template>,
    /// Frames the target has been hidden for.
    hidden: usize,
    lost: bool,
}

impl Tracker {
    /// Starts on `frame` with the target at `target`.
    pub fn start(frame: &Gray, target: Quad, mode: Mode) -> Result<Self, MotionError> {
        let (width, height) = (frame.width(), frame.height());
        let corners = target.to_pixels(width, height);
        if !corners.is_convex() {
            return Err(MotionError::Target {
                reason: "the corners are folded or not numbers".into(),
            });
        }
        if corners.area() < MIN_AREA {
            return Err(MotionError::Target {
                reason: "the target is too small".into(),
            });
        }
        if !inside(corners.middle(), width, height) {
            return Err(MotionError::Target {
                reason: "the target is off the frame".into(),
            });
        }
        let prev = Pyramid::new(frame);
        let points: Vec<Point> = points::pick(prev.base(), &corners, &[], points::MAX_POINTS)
            .into_iter()
            .map(|at| Point {
                at,
                origin: (f64::from(at.0), f64::from(at.1)),
            })
            .collect();
        if points.len() < min_points(mode) {
            return Err(MotionError::Featureless);
        }
        let template = search::capture(&prev, &corners);
        Ok(Self {
            mode,
            width,
            height,
            prev,
            origin: corners,
            corners,
            first: points.len(),
            points,
            random: Random::new(SEED),
            model: Model::identity(mode == Mode::Plane),
            template,
            hidden: 0,
            lost: false,
        })
    }

    /// Follows the target into `next`, the frame after the last one (or
    /// before it, tracking back).
    pub fn step(&mut self, next: &Gray) -> Result<Step, MotionError> {
        if (next.width(), next.height()) != (self.width, self.height) {
            return Err(MotionError::Frame {
                reason: "the frame's size changed".into(),
            });
        }
        if self.lost {
            return Ok(Step::Lost);
        }
        let next = Pyramid::new(next);
        let Some((model, corners, points, confidence)) = self.follow(&next) else {
            let step = self.look_for(&next);
            self.prev = next;
            return Ok(step);
        };
        self.hidden = 0;
        self.model = model;
        self.corners = corners;
        self.points = points;
        if (self.points.len() as f64) < self.first as f64 * RESEED {
            self.reseed(&next);
        }
        if confidence >= KEEP_PICTURE
            && let Some(template) = search::capture(&next, &corners)
        {
            self.template = Some(template);
        }
        self.prev = next;
        Ok(Step::Tracked {
            quad: Quad::from_pixels(corners, self.width, self.height),
            confidence,
        })
    }

    /// Pick fresh points inside the target, placed in the first frame
    /// through the current move.
    fn reseed(&mut self, frame: &Pyramid) {
        let Some(back) = self.model.inverse() else {
            return;
        };
        let taken: Vec<(f32, f32)> = self.points.iter().map(|p| p.at).collect();
        let fresh = points::pick(frame.base(), &self.corners, &taken, points::MAX_POINTS);
        self.points.extend(fresh.into_iter().filter_map(|at| {
            let origin = back.apply((f64::from(at.0), f64::from(at.1)))?;
            Some(Point { at, origin })
        }));
    }

    /// With the target hidden, look for its picture in `frame`. Found, the
    /// track goes on from there; not found for too long, it is lost.
    fn look_for(&mut self, frame: &Pyramid) -> Step {
        self.hidden += 1;
        if self.hidden > MAX_HIDDEN {
            self.lost = true;
            return Step::Lost;
        }
        let Some(((dx, dy), score)) = self
            .template
            .as_ref()
            .and_then(|template| search::find(frame, template))
        else {
            self.points.clear();
            return Step::Hidden;
        };
        let model = self.model.shifted(dx, dy);
        let corners = Corners(self.corners.0.map(|(x, y)| (x + dx, y + dy)));
        if !corners.is_convex() || !inside(corners.middle(), self.width, self.height) {
            return Step::Hidden;
        }
        let (saved_model, saved_corners) = (self.model, self.corners);
        self.model = model;
        self.corners = corners;
        self.points.clear();
        self.reseed(frame);
        if self.points.len() < min_points(self.mode) {
            self.model = saved_model;
            self.corners = saved_corners;
            self.points.clear();
            return Step::Hidden;
        }
        self.hidden = 0;
        Step::Tracked {
            quad: Quad::from_pixels(corners, self.width, self.height),
            confidence: score,
        }
    }

    /// The target's corners in the last frame.
    #[must_use]
    pub fn quad(&self) -> Quad {
        Quad::from_pixels(self.corners, self.width, self.height)
    }

    #[must_use]
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// The move from the first frame, the new corners, the points that
    /// agreed, and the confidence; `None` when the target is lost.
    fn follow(&mut self, next: &Pyramid) -> Option<(Model, Corners, Vec<Point>, f32)> {
        let need = min_points(self.mode);
        let at: Vec<(f32, f32)> = self.points.iter().map(|p| p.at).collect();
        let followed = flow::follow_all(&self.prev, next, &at);
        if followed.len() < need {
            return None;
        }
        let pairs: Vec<fit::Anchored> = followed
            .iter()
            .map(|&(i, q)| (self.points[i].origin, q))
            .collect();
        let fit = ransac(
            &pairs,
            self.mode == Mode::Plane,
            THRESHOLD,
            &mut self.random,
        )?;
        let agreement = fit.count as f64 / pairs.len() as f64;
        let kept = fit.count as f64 / self.points.len().max(1) as f64;
        if fit.count < need || agreement < MIN_AGREEMENT || kept < MIN_KEPT {
            return None;
        }
        let moved = self.origin.0.map(|p| fit.model.apply(p));
        let corners = Corners([moved[0]?, moved[1]?, moved[2]?, moved[3]?]);
        let growth = corners.area() / self.corners.area().max(f64::EPSILON);
        if !corners.is_convex()
            || corners.area() < MIN_AREA
            || !(1.0 / MAX_GROWTH..=MAX_GROWTH).contains(&growth)
            || !inside(corners.middle(), self.width, self.height)
        {
            return None;
        }
        let points: Vec<Point> = pairs
            .iter()
            .zip(&fit.inliers)
            .filter_map(|(&(origin, at), &keep)| keep.then_some(Point { at, origin }))
            .collect();
        let enough = (fit.count as f64 / (self.first as f64 / 2.0).max(need as f64)).min(1.0);
        Some((fit.model, corners, points, (agreement * enough) as f32))
    }
}

/// The fewest points a fit needs to be trusted.
fn min_points(mode: Mode) -> usize {
    match mode {
        Mode::Object => 6,
        Mode::Plane => 10,
    }
}

fn inside(p: (f64, f64), width: u32, height: u32) -> bool {
    p.0 >= 0.0 && p.1 >= 0.0 && p.0 <= f64::from(width) && p.1 <= f64::from(height)
}

#[cfg(test)]
mod tests;
