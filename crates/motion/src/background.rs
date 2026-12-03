//! How the background moved between two frames of a clip, even far apart:
//! so the pixels one frame shows behind a moving object can be laid onto
//! another frame where the object hides them.
//!
//! Each frame becomes a [`Backdrop`]: its grey copy, where it may not be
//! read (the object, in grey-copy pixels) and corner points spread over the
//! rest. [`align`] follows those points into the other frame with
//! Lucas-Kanade, from where a guess puts them, keeps those that come back,
//! and fits a homography the background agrees on with RANSAC. A guess
//! from the moves between neighbouring frames lets frames seconds apart
//! line up.

use crate::fit::{self, Model, Random};
use crate::gray::{Gray, Pyramid};
use crate::stabilize::spread;
use crate::{SEED, flow};

/// A point is kept only this many grey-copy pixels clear of the object, so
/// the window followed holds background alone.
const CLEAR: usize = 8;

/// The fewest points that must agree on the move.
const MIN_POINTS: usize = 16;

/// The share of followed points that must agree on the move.
const MIN_AGREEMENT: f64 = 0.4;

/// A point agrees with the move within this many grey-copy pixels.
const THRESHOLD: f64 = 1.0;

/// A homography from one frame's grey-copy pixels to another's, row by
/// row, the last entry 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane(pub [f64; 9]);

impl Plane {
    /// No move.
    pub const SAME: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    /// Where `p` goes, or `None` past the horizon.
    #[must_use]
    pub fn apply(&self, p: (f64, f64)) -> Option<(f64, f64)> {
        Model::Homography(self.0).apply(p)
    }

    /// This move, then `next`.
    #[must_use]
    pub fn then(&self, next: &Self) -> Self {
        let (a, b) = (next.0, self.0);
        let mut out = [0.0; 9];
        for row in 0..3 {
            for col in 0..3 {
                out[row * 3 + col] = (0..3).map(|k| a[row * 3 + k] * b[k * 3 + col]).sum();
            }
        }
        let last = out[8];
        if last.abs() > 1e-12 && last.is_finite() {
            for v in &mut out {
                *v /= last;
            }
        }
        Self(out)
    }

    /// The move back, or `None` when it folds the picture flat.
    #[must_use]
    pub fn inverse(&self) -> Option<Self> {
        match Model::Homography(self.0).inverse()? {
            Model::Homography(h) => Some(Self(h)),
            Model::Similarity { .. } => None,
        }
    }
}

/// A frame ready to be lined up with others.
pub struct Backdrop {
    pyramid: Pyramid,
    hidden: Vec<bool>,
    points: Vec<(f32, f32)>,
}

impl Backdrop {
    /// `gray` with `hidden` (a flag for each of its pixels) where the
    /// background does not show.
    #[must_use]
    pub fn new(gray: &Gray, hidden: Vec<bool>) -> Self {
        let pyramid = Pyramid::new(gray);
        let (w, h) = (gray.width() as usize, gray.height() as usize);
        let hidden = if hidden.len() == w * h {
            hidden
        } else {
            vec![false; w * h]
        };
        let points = spread(pyramid.base())
            .into_iter()
            .filter(|&p| clear(&hidden, w, h, p))
            .collect();
        Self {
            pyramid,
            hidden,
            points,
        }
    }
}

/// Whether nothing hidden lies within [`CLEAR`] of `p`.
fn clear(hidden: &[bool], w: usize, h: usize, p: (f32, f32)) -> bool {
    if !(p.0.is_finite() && p.1.is_finite()) || p.0 < 0.0 || p.1 < 0.0 {
        return false;
    }
    let (x, y) = (p.0.round() as usize, p.1.round() as usize);
    if x >= w || y >= h {
        return false;
    }
    let (x0, x1) = (x.saturating_sub(CLEAR), (x + CLEAR).min(w - 1));
    let (y0, y1) = (y.saturating_sub(CLEAR), (y + CLEAR).min(h - 1));
    (y0..=y1).all(|yy| (x0..=x1).all(|xx| !hidden[yy * w + xx]))
}

/// How the background moved from `from` into `into`, searched from
/// `guess`; `None` when too few points agree (a flat wall, a cut, the
/// object filling the frame).
#[must_use]
pub fn align(from: &Backdrop, into: &Backdrop, guess: &Plane) -> Option<Plane> {
    let base = into.pyramid.base();
    let (w, h) = (base.width, base.height);
    let mut pairs: Vec<fit::Anchored> = Vec::with_capacity(from.points.len());
    for &p in &from.points {
        let Some(g) = guess.apply((f64::from(p.0), f64::from(p.1))) else {
            continue;
        };
        let start = ((g.0 - f64::from(p.0)) as f32, (g.1 - f64::from(p.1)) as f32);
        let Some(q) = flow::follow_from(&from.pyramid, &into.pyramid, p, start) else {
            continue;
        };
        if !clear(&into.hidden, w, h, q) {
            continue;
        }
        let Some(back) = flow::follow_from(&into.pyramid, &from.pyramid, q, (p.0 - q.0, p.1 - q.1))
        else {
            continue;
        };
        if (back.0 - p.0).hypot(back.1 - p.1) > flow::ROUND_TRIP {
            continue;
        }
        pairs.push(((f64::from(p.0), f64::from(p.1)), q));
    }
    if pairs.len() < MIN_POINTS {
        return None;
    }
    let found = fit::ransac(&pairs, true, THRESHOLD, &mut Random::new(SEED))?;
    if found.count < MIN_POINTS || (found.count as f64) < MIN_AGREEMENT * pairs.len() as f64 {
        return None;
    }
    match found.model {
        Model::Homography(m) if m.iter().all(|v| v.is_finite()) => Some(Plane(m)),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
