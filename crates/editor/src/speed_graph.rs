//! The rules of a speed curve's graph, for every shell that draws one: the
//! scale its points sit on, what Custom starts from, and how a point is
//! dragged, added or taken away.
//!
//! A point is `(x, y)`: `x` the share of the clip's time on the timeline,
//! 0 to 1, and `y` the speed there. The first point stays at 0 and the last
//! at 1. The graph draws the way between two points as an S, level at
//! each point, so a point reads as a peak, a dip or a shelf:
//! [`curve_line`]. Playback is not that S: the speed runs straight between
//! points, so the clip's length is its source over the points' average
//! speed.

pub use cutlass_model::MOST_CURVE_POINTS;
use cutlass_model::{SpeedPoint, curve_speed_at};

/// The slowest and fastest a curve point runs.
pub const SLOWEST_CURVE_SPEED: f64 = 0.1;
pub const FASTEST_CURVE_SPEED: f64 = 10.0;
/// What Custom starts from: even speed, with points to drag.
pub const EVEN_CURVE: [(f64, f64); 5] =
    [(0.0, 1.0), (0.25, 1.0), (0.5, 1.0), (0.75, 1.0), (1.0, 1.0)];
/// The closest two points come, as a share of the clip.
const GAP: f64 = 0.01;

/// Where `speed` sits up the graph, 0 at the slowest and 1 at the fastest,
/// on a log scale so 1× is in the middle.
#[must_use]
pub fn curve_height(speed: f64) -> f64 {
    (speed
        .clamp(SLOWEST_CURVE_SPEED, FASTEST_CURVE_SPEED)
        .log10()
        + 1.0)
        / 2.0
}

/// The speed at `height` up the graph, rounded to a tenth.
#[must_use]
pub fn curve_speed_of_height(height: f64) -> f64 {
    let speed = 10_f64.powf(height.clamp(0.0, 1.0) * 2.0 - 1.0);
    ((speed * 10.0).round() / 10.0).clamp(SLOWEST_CURVE_SPEED, FASTEST_CURVE_SPEED)
}

/// How many steps [`curve_line`] takes across the whole graph.
const LINE_STEPS: f64 = 96.0;

/// The line the curve draws, as `(x, height)` pairs from 0 to 1. Between
/// two points it eases from one height to the next, level at both, and it
/// passes every point.
#[must_use]
pub fn curve_line(points: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut sorted: Vec<(f64, f64)> = points
        .iter()
        .map(|&(x, y)| (x.clamp(0.0, 1.0), curve_height(y)))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (Some(&first), Some(&last)) = (sorted.first(), sorted.last()) else {
        return vec![(0.0, 0.5), (1.0, 0.5)];
    };
    let mut line = Vec::new();
    if first.0 > 0.0 {
        line.push((0.0, first.1));
    }
    line.push(first);
    for pair in sorted.windows(2) {
        let ((x0, h0), (x1, h1)) = (pair[0], pair[1]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = ((x1 - x0) * LINE_STEPS).ceil().max(1.0) as usize;
        for step in 1..=steps {
            let t = step as f64 / steps as f64;
            let eased = t * t * (3.0 - 2.0 * t);
            line.push((x0 + (x1 - x0) * t, h0 + (h1 - h0) * eased));
        }
    }
    if last.0 < 1.0 {
        line.push((1.0, last.1));
    }
    line
}

/// Move point `index` to `(x, y)`. The ends keep their `x`; a point between
/// stays between its neighbours; the speed stays on the scale. A point whose
/// neighbours leave it no room (an assistant, another program or a project
/// file may store points closer than a hand can put them) keeps its `x` and
/// takes only the speed. `None` when there is no such point.
#[must_use]
pub fn drag_curve_point(
    points: &[(f64, f64)],
    index: usize,
    x: f64,
    y: f64,
) -> Option<Vec<(f64, f64)>> {
    if index >= points.len() {
        return None;
    }
    let x = if index == 0 {
        0.0
    } else if index + 1 == points.len() {
        1.0
    } else {
        let (low, high) = (points[index - 1].0 + GAP, points[index + 1].0 - GAP);
        // `clamp` panics on an empty range, and passes a `x` that is no
        // number through.
        if low <= high && !x.is_nan() {
            x.clamp(low, high)
        } else {
            points[index].0
        }
    };
    let y = if y.is_nan() { points[index].1 } else { y };
    let mut moved = points.to_vec();
    moved[index] = (x, y.clamp(SLOWEST_CURVE_SPEED, FASTEST_CURVE_SPEED));
    Some(moved)
}

/// Add a point at `x` on the line the curve draws, so the clip plays as
/// before. `None` at an end, on top of a point, or when the curve is full.
#[must_use]
pub fn add_curve_point(points: &[(f64, f64)], x: f64) -> Option<Vec<(f64, f64)>> {
    if points.len() >= MOST_CURVE_POINTS
        || x <= 0.0
        || x >= 1.0
        || points.iter().any(|point| (point.0 - x).abs() < GAP)
    {
        return None;
    }
    let shared: Vec<SpeedPoint> = points.iter().map(|&(x, y)| SpeedPoint::new(x, y)).collect();
    let mut added = points.to_vec();
    added.push((x, curve_speed_at(&shared, x)));
    added.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(added)
}

/// Take point `index` away. `None` for an end, or a curve left with fewer
/// than two points.
#[must_use]
pub fn remove_curve_point(points: &[(f64, f64)], index: usize) -> Option<Vec<(f64, f64)>> {
    if index == 0 || index + 1 >= points.len() {
        return None;
    }
    let mut removed = points.to_vec();
    removed.remove(index);
    Some(removed)
}

/// The point within `reach` of `x` (a share of the clip), if any: the one
/// a finger at the playhead is on.
#[must_use]
pub fn curve_point_near(points: &[(f64, f64)], x: f64, reach: f64) -> Option<usize> {
    points
        .iter()
        .enumerate()
        .filter(|(_, point)| (point.0 - x).abs() <= reach)
        .min_by(|a, b| (a.1.0 - x).abs().total_cmp(&(b.1.0 - x).abs()))
        .map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_times_sits_in_the_middle_and_reads_back() {
        assert!((curve_height(1.0) - 0.5).abs() < 1e-9);
        assert!(curve_height(0.1).abs() < 1e-9);
        assert!((curve_height(100.0) - 1.0).abs() < 1e-9);
        assert!((curve_speed_of_height(curve_height(2.0)) - 2.0).abs() < 1e-9);
        assert_eq!(curve_speed_of_height(-3.0), SLOWEST_CURVE_SPEED);
        assert_eq!(curve_speed_of_height(4.0), FASTEST_CURVE_SPEED);
    }

    #[test]
    fn ends_stay_put_and_middles_stay_between() {
        let even = EVEN_CURVE.to_vec();
        let moved = drag_curve_point(&even, 0, 0.4, 3.0).unwrap();
        assert_eq!(moved[0], (0.0, 3.0));
        let moved = drag_curve_point(&even, 4, 0.2, 50.0).unwrap();
        assert_eq!(moved[4], (1.0, FASTEST_CURVE_SPEED));
        let moved = drag_curve_point(&even, 2, 0.9, 0.01).unwrap();
        assert!((moved[2].0 - 0.74).abs() < 1e-9);
        assert_eq!(moved[2].1, SLOWEST_CURVE_SPEED);
        assert!(drag_curve_point(&even, 5, 0.5, 1.0).is_none());
    }

    #[test]
    fn a_point_with_no_room_keeps_its_place_and_takes_the_speed() {
        // Closer than a hand can put them: stored by another program or a
        // project file.
        let tight = [
            (0.0, 1.0),
            (0.5, 1.0),
            (0.505, 1.0),
            (0.51, 1.0),
            (1.0, 1.0),
        ];
        let moved = drag_curve_point(&tight, 2, 0.9, 3.0).unwrap();
        assert_eq!(moved[2], (0.505, 3.0));
        assert_eq!(drag_curve_point(&tight, 2, -4.0, 0.2).unwrap()[2].0, 0.505);
        // Points out of order, or on top of each other.
        let crossed = [(0.0, 1.0), (0.8, 1.0), (0.5, 1.0), (0.2, 1.0), (1.0, 1.0)];
        assert_eq!(
            drag_curve_point(&crossed, 2, 0.1, 2.0).unwrap()[2],
            (0.5, 2.0)
        );
        let stacked = [(0.0, 1.0), (0.5, 1.0), (0.5, 1.0), (0.5, 1.0), (1.0, 1.0)];
        assert_eq!(
            drag_curve_point(&stacked, 2, 0.7, 2.0).unwrap()[2],
            (0.5, 2.0)
        );
        // Neighbours and a pointer that are no number.
        let broken = [
            (0.0, 1.0),
            (f64::NAN, 1.0),
            (0.5, 1.0),
            (0.6, 1.0),
            (1.0, 1.0),
        ];
        assert_eq!(
            drag_curve_point(&broken, 2, 0.3, 2.0).unwrap()[2],
            (0.5, 2.0)
        );
        let moved = drag_curve_point(&EVEN_CURVE, 2, f64::NAN, f64::NAN).unwrap();
        assert_eq!(moved[2], (0.5, 1.0));
    }

    #[test]
    fn neighbours_pressed_against_a_point_never_stop_the_drag() {
        // By hand on a graph `width` pixels wide: add a point, press both
        // neighbours against it, then drag it. Rounding can put the low
        // edge one step above the high one.
        for width in [240_u32, 280, 320, 375, 1000] {
            for pixel in width / 5..width - width / 5 {
                let x = f64::from(pixel) / f64::from(width);
                let points = [
                    (0.0, 1.0),
                    (x - 0.1, 1.0),
                    (x, 1.0),
                    (x + 0.1, 1.0),
                    (1.0, 1.0),
                ];
                let points = drag_curve_point(&points, 1, 1.0, 1.0).unwrap();
                let points = drag_curve_point(&points, 3, 0.0, 1.0).unwrap();
                let moved = drag_curve_point(&points, 2, x + 0.3, 2.0).unwrap();
                assert!(moved[1].0 < moved[2].0 && moved[2].0 < moved[3].0);
                assert!((moved[2].0 - x).abs() < 1e-9);
                assert!((moved[2].1 - 2.0).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn a_point_adds_on_the_line_and_only_a_middle_one_comes_off() {
        let line = vec![(0.0, 1.0), (1.0, 3.0)];
        let added = add_curve_point(&line, 0.5).unwrap();
        assert_eq!(added.len(), 3);
        assert!((added[1].1 - 2.0).abs() < 1e-9, "{added:?}");
        assert!(add_curve_point(&line, 0.0).is_none());
        assert!(add_curve_point(&line, 1.0).is_none());
        assert!(add_curve_point(&added, 0.505).is_none());
        let full: Vec<(f64, f64)> = (0..MOST_CURVE_POINTS)
            .map(|i| (i as f64 / (MOST_CURVE_POINTS - 1) as f64, 1.0))
            .collect();
        assert!(add_curve_point(&full, 0.05).is_none());

        assert!(remove_curve_point(&added, 0).is_none());
        assert!(remove_curve_point(&added, 2).is_none());
        assert_eq!(remove_curve_point(&added, 1).unwrap(), line);
        assert!(remove_curve_point(&line, 1).is_none());
    }

    #[test]
    fn the_line_passes_every_point_and_eases_level_into_each() {
        let ramp = vec![(0.0, 1.0), (0.3, 1.0), (1.0, 10.0)];
        let line = curve_line(&ramp);
        assert_eq!(line.first().copied(), Some((0.0, 0.5)));
        assert_eq!(line.last().copied(), Some((1.0, 1.0)));
        assert!(
            line.iter()
                .any(|&(x, y)| x == 0.3 && (y - 0.5).abs() < 1e-12)
        );
        assert!(line.windows(2).all(|pair| pair[0].0 < pair[1].0));
        let at = |x: f64| {
            line.iter()
                .min_by(|a, b| (a.0 - x).abs().total_cmp(&(b.0 - x).abs()))
                .unwrap()
                .1
        };
        // Halfway between the points it is halfway up, and it leaves and
        // meets each point level.
        assert!((at(0.65) - 0.75).abs() < 0.01, "{}", at(0.65));
        assert!(at(0.31) - 0.5 < 0.002);
        assert!(1.0 - at(0.99) < 0.002);
    }

    #[test]
    fn the_nearest_point_within_reach_is_found() {
        let even = EVEN_CURVE.to_vec();
        assert_eq!(curve_point_near(&even, 0.26, 0.05), Some(1));
        assert_eq!(curve_point_near(&even, 0.4, 0.05), None);
        assert_eq!(curve_point_near(&even, 1.0, 0.0), Some(4));
    }
}
