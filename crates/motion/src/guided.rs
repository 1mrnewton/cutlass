//! The point tracker steered by a second tracker's box.
//!
//! A learned box tracker (NanoTrack, in the vision crate) finds where a
//! target is far more often than points do, through fast moves, blur and
//! being covered, but answers only an upright box. The point tracker keeps
//! the target's own shape: its turn, or a plane's four corners. [`Guided`]
//! runs both: while the points' upright box all but matches the guide's,
//! their corners are kept; when the points lose the target or drift from a
//! guide that is sure, the points start again inside the guide's box, the
//! target's last shape stretched to fit it. With neither, the target is
//! hidden, and lost after [`MAX_HIDDEN`] frames of that.

use crate::gray::Gray;
use crate::quad::Corners;
use crate::{MAX_HIDDEN, Mode, MotionError, Quad, Step, Tracker};

/// How closely the points' upright box must overlap the guide (area of
/// intersection over area of union) for their corners to be kept. On
/// VOT2018 a looser rule let the points creep off the target a few pixels
/// a frame while still overlapping: 0.431 mean overlap at a shared middle,
/// 0.510 at 0.8, 0.514 at 0.9, against the box tracker's own 0.515.
pub const AGREE: f64 = 0.9;

/// How sure the box tracker must be to be followed when the points
/// disagree or are gone, 0 to 1.
pub const TRUST: f32 = 0.3;

/// An upright box another tracker found, in unit coordinates of the frame
/// (0 to 1, x right, y down), and how sure it is, 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guide {
    pub left: f64,
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
    pub confidence: f32,
}

impl Guide {
    fn usable(&self) -> bool {
        self.left.is_finite()
            && self.top.is_finite()
            && self.right > self.left
            && self.bottom > self.top
            && self.confidence >= TRUST
    }
}

/// The upright box around a quad: left, top, right, bottom.
fn bounds(quad: &Quad) -> (f64, f64, f64, f64) {
    quad.0.iter().fold(
        (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ),
        |(l, t, r, b), &(x, y)| (l.min(x), t.min(y), r.max(x), b.max(y)),
    )
}

/// The points' upright box and the guide overlap by [`AGREE`] or more.
fn agrees(quad: &Quad, guide: &Guide) -> bool {
    let (l, t, r, b) = bounds(quad);
    let across = (r.min(guide.right) - l.max(guide.left)).max(0.0);
    let down = (b.min(guide.bottom) - t.max(guide.top)).max(0.0);
    let common = across * down;
    let union =
        (r - l) * (b - t) + (guide.right - guide.left) * (guide.bottom - guide.top) - common;
    union > 0.0 && common / union >= AGREE
}

/// `shape` stretched so its upright box is the guide's.
fn fitted(shape: &Quad, guide: &Guide) -> Quad {
    let (l, t, r, b) = bounds(shape);
    let (sx, sy) = (
        (guide.right - guide.left) / (r - l).max(f64::EPSILON),
        (guide.bottom - guide.top) / (b - t).max(f64::EPSILON),
    );
    Quad(
        shape
            .0
            .map(|(x, y)| (guide.left + (x - l) * sx, guide.top + (y - t) * sy)),
    )
}

/// Follows one target with points, steered by a box tracker's answers.
pub struct Guided {
    mode: Mode,
    /// The point tracker, while it has the target.
    points: Option<Tracker>,
    /// The target's corners when last seen.
    shape: Quad,
    hidden: usize,
    lost: bool,
}

impl Guided {
    /// Starts on `frame` with the target at `target`. A target too small
    /// or too plain for points is still taken: the guide follows it, and
    /// points start once it has detail enough.
    ///
    /// # Errors
    ///
    /// [`MotionError`] when the frame or the corners cannot be used.
    pub fn start(frame: &Gray, target: Quad, mode: Mode) -> Result<Self, MotionError> {
        let corners = Corners(target.0);
        let (mx, my) = corners.middle();
        let placed = corners.is_convex() && (0.0..=1.0).contains(&mx) && (0.0..=1.0).contains(&my);
        let points = match Tracker::start(frame, target, mode) {
            Ok(points) => Some(points),
            // Too small or too plain for points, but a box the guide can take.
            Err(MotionError::Featureless | MotionError::Target { .. }) if placed => None,
            Err(error) => return Err(error),
        };
        Ok(Self {
            mode,
            points,
            shape: target,
            hidden: 0,
            lost: false,
        })
    }

    /// Follows the target into `next`, with the box tracker's answer for
    /// the same frame when there is one.
    ///
    /// # Errors
    ///
    /// [`MotionError::Frame`] when the frame's size changed.
    pub fn step(&mut self, next: &Gray, guide: Option<Guide>) -> Result<Step, MotionError> {
        if self.lost {
            return Ok(Step::Lost);
        }
        let step = match &mut self.points {
            Some(points) => points.step(next)?,
            None => Step::Hidden,
        };
        if step == Step::Lost {
            self.points = None;
        }
        let guide = guide.filter(Guide::usable);
        let answer = match (step, guide) {
            (Step::Tracked { quad, confidence }, guide)
                if guide.is_none_or(|guide| agrees(&quad, &guide)) =>
            {
                Some((quad, confidence))
            }
            (_, Some(guide)) => {
                let quad = fitted(&self.shape, &guide);
                self.points = Tracker::start(next, quad, self.mode).ok();
                Some((quad, guide.confidence))
            }
            (_, None) => None,
        };
        let Some((quad, confidence)) = answer else {
            self.hidden += 1;
            if self.hidden > MAX_HIDDEN {
                self.lost = true;
                return Ok(Step::Lost);
            }
            return Ok(Step::Hidden);
        };
        self.hidden = 0;
        self.shape = quad;
        Ok(Step::Tracked { quad, confidence })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guide(left: f64, top: f64, right: f64, bottom: f64) -> Guide {
        Guide {
            left,
            top,
            right,
            bottom,
            confidence: 0.9,
        }
    }

    #[test]
    fn a_shape_is_stretched_into_the_guide() {
        // A diamond in the unit square, into a box twice as wide.
        let diamond = Quad([(0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)]);
        let quad = fitted(&diamond, &guide(0.0, 0.0, 2.0, 1.0));
        assert_eq!(quad.0, [(1.0, 0.0), (2.0, 0.5), (1.0, 1.0), (0.0, 0.5)]);
    }

    #[test]
    fn boxes_agree_only_when_they_all_but_match() {
        let quad = Quad::from_box(0.1, 0.1, 0.2, 0.2);
        assert!(agrees(&quad, &guide(0.101, 0.1, 0.301, 0.3)));
        // Shifted a tenth of its side: still overlapping 0.82, not enough.
        assert!(!agrees(&quad, &guide(0.12, 0.1, 0.32, 0.3)));
    }

    #[test]
    fn a_sure_guide_takes_over_where_the_points_have_nothing() {
        let flat = Gray::new(64, 64, vec![128.0; 64 * 64]).unwrap();
        let target = Quad::from_box(0.25, 0.25, 0.5, 0.5);
        let mut guided = Guided::start(&flat, target, Mode::Object).unwrap();
        let step = guided.step(&flat, Some(guide(0.3, 0.3, 0.6, 0.6))).unwrap();
        assert_eq!(
            step,
            Step::Tracked {
                quad: Quad::from_box(0.3, 0.3, 0.3, 0.3),
                confidence: 0.9
            }
        );
        // Unsure, with no points: hidden.
        let unsure = Guide {
            confidence: 0.1,
            ..guide(0.3, 0.3, 0.6, 0.6)
        };
        assert_eq!(guided.step(&flat, Some(unsure)).unwrap(), Step::Hidden);
    }
}
