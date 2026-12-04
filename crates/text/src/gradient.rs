//! A gradient over a title's letters, in place of the text color.
//!
//! It spans the box the letters stand in at rest. A linear one crosses
//! the box at its angle, clockwise from left to right, each end color just
//! touching the box's farthest corner that way, as a shape's gradient
//! does; a radial one grows from the box's middle out to its corners.
//! Between two stops the color runs straight; before the first and past
//! the last it holds.

use cutlass_model::TextGradient;

use crate::TextError;
use crate::style::Area;

/// How many colors the gradient is kept as, from its start to its end.
const STEPS: u8 = u8::MAX;

/// A gradient ready to color picture pixels.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Gradient {
    /// The color at each of the `STEPS + 1` even places, straight.
    colors: Vec<[u8; 4]>,
    /// Where each step ends, in steps: a place below `edges[i]` takes
    /// `colors[i]`.
    edges: Vec<f32>,
    radial: bool,
    /// Which way a linear gradient runs, as a unit step.
    direction: (f32, f32),
    middle: (f32, f32),
    /// How far from the middle each end lies: along `direction`, or out
    /// to a corner.
    reach: f32,
}

impl Gradient {
    /// `gradient` over `area`, in the glyph records' pixels. `turned`
    /// pictures are drawn across and turned a quarter clockwise after, so
    /// their angle is turned back first. `None` with fewer than two stops.
    pub(crate) fn of(
        gradient: &TextGradient,
        turned: bool,
        area: Area,
    ) -> Result<Option<Self>, TextError> {
        if gradient.stops.len() < 2 {
            return Ok(None);
        }
        let mut stops: Vec<(f64, [f64; 4])> = Vec::with_capacity(gradient.stops.len());
        for stop in &gradient.stops {
            let (rgb, alpha) = crate::source::parse_hex(stop.color.trim())?;
            if !stop.at.is_finite() {
                return Err(TextError::Measure);
            }
            let unit = |byte: u8| f64::from(byte) / 255.0;
            stops.push((
                stop.at.clamp(0.0, 1.0),
                [
                    unit(rgb[0]),
                    unit(rgb[1]),
                    unit(rgb[2]),
                    unit(alpha.unwrap_or(u8::MAX)),
                ],
            ));
        }
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut colors = Vec::with_capacity(usize::from(STEPS) + 1);
        for step in 0..=STEPS {
            let place = f64::from(step) / f64::from(STEPS);
            let color = color_at(&stops, place);
            let mut bytes = [0_u8; 4];
            for (byte, channel) in bytes.iter_mut().zip(color) {
                *byte = crate::source::unit_u8(channel.clamp(0.0, 1.0))?;
            }
            colors.push(bytes);
        }
        let edges = (0..STEPS).map(|step| f32::from(step) + 0.5).collect();
        let middle = (
            (area.left + area.right) / 2.0,
            (area.top + area.bottom) / 2.0,
        );
        let half = (
            ((area.right - area.left) / 2.0).abs(),
            ((area.bottom - area.top) / 2.0).abs(),
        );
        let mut degrees = gradient.angle;
        if turned {
            degrees -= 90.0;
        }
        if !degrees.is_finite() {
            return Err(TextError::Measure);
        }
        let radians = crate::layout::finite_f32(degrees.rem_euclid(360.0).to_radians())?;
        let direction = (radians.cos(), radians.sin());
        let reach = if gradient.radial {
            half.0.hypot(half.1)
        } else {
            direction.0.abs() * half.0 + direction.1.abs() * half.1
        };
        Ok(Some(Self {
            colors,
            edges,
            radial: gradient.radial,
            direction,
            middle,
            reach: reach.max(0.5),
        }))
    }

    /// The straight color at `(x, y)` in the glyph records' pixels.
    pub(crate) fn at(&self, x: f32, y: f32) -> [u8; 4] {
        let (dx, dy) = (x - self.middle.0, y - self.middle.1);
        let place = if self.radial {
            dx.hypot(dy) / self.reach
        } else {
            ((dx * self.direction.0 + dy * self.direction.1) / self.reach + 1.0) / 2.0
        };
        let steps = (place.clamp(0.0, 1.0) * f32::from(STEPS)).max(0.0);
        let index = self.edges.partition_point(|edge| *edge <= steps);
        self.colors
            .get(index)
            .or(self.colors.last())
            .copied()
            .unwrap_or([0; 4])
    }
}

/// The color `stops`, in order, give at `place`.
fn color_at(stops: &[(f64, [f64; 4])], place: f64) -> [f64; 4] {
    let after = stops.partition_point(|(at, _)| *at <= place);
    match (
        after.checked_sub(1).and_then(|at| stops.get(at)),
        stops.get(after),
    ) {
        (Some((from, low)), Some((to, high))) if to > from => {
            let share = (place - from) / (to - from);
            let mut color = [0.0; 4];
            for ((out, low), high) in color.iter_mut().zip(low).zip(high) {
                *out = low + (high - low) * share;
            }
            color
        }
        (Some((_, low)), _) => *low,
        (None, Some((_, high))) => *high,
        (None, None) => [0.0; 4],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_model::GradientStop;

    fn stop(color: &str, at: f64) -> GradientStop {
        GradientStop::new(color, at)
    }

    fn gradient(stops: Vec<GradientStop>, angle: f64, radial: bool) -> TextGradient {
        TextGradient::new(stops, angle, radial)
    }

    const AREA: Area = Area {
        left: 0.0,
        top: 0.0,
        right: 100.0,
        bottom: 50.0,
    };

    #[test]
    fn a_linear_gradient_runs_across_the_box_at_its_angle() {
        let two = gradient(vec![stop("#FF0000", 0.0), stop("#0000FF", 1.0)], 0.0, false);
        let painted = Gradient::of(&two, false, AREA).unwrap().unwrap();
        assert_eq!(painted.at(0.0, 25.0), [255, 0, 0, 255]);
        assert_eq!(painted.at(100.0, 25.0), [0, 0, 255, 255]);
        let middle = painted.at(50.0, 25.0);
        assert!((126..=129).contains(&middle[0]) && (126..=129).contains(&middle[2]));
        // Past the ends it holds.
        assert_eq!(painted.at(-40.0, 0.0), [255, 0, 0, 255]);
        // At 90 degrees it runs down.
        let down = gradient(two.stops.clone(), 90.0, false);
        let painted = Gradient::of(&down, false, AREA).unwrap().unwrap();
        assert_eq!(painted.at(50.0, 0.0), [255, 0, 0, 255]);
        assert_eq!(painted.at(50.0, 50.0), [0, 0, 255, 255]);
        // A picture drawn across and turned runs down once turned: before
        // the turn it runs from right to left.
        let turned = Gradient::of(&down, true, AREA).unwrap().unwrap();
        assert_eq!(turned.at(0.0, 25.0), [255, 0, 0, 255]);
        assert_eq!(turned.at(100.0, 25.0), [0, 0, 255, 255]);
    }

    #[test]
    fn three_stops_out_of_order_and_a_radial_gradient() {
        let three = gradient(
            vec![
                stop("#0000FF", 1.0),
                stop("#FF0000", 0.0),
                stop("#00FF0080", 0.5),
            ],
            0.0,
            false,
        );
        let painted = Gradient::of(&three, false, AREA).unwrap().unwrap();
        // The middle stop, to within a step of the 256 kept.
        let middle = painted.at(50.0, 25.0);
        assert!(
            middle[0] <= 2 && middle[1] >= 253 && middle[2] <= 2,
            "{middle:?}"
        );
        assert!((127..=129).contains(&middle[3]), "{middle:?}");
        assert_eq!(painted.at(100.0, 25.0), [0, 0, 255, 255]);
        let round = gradient(three.stops.clone(), 0.0, true);
        let painted = Gradient::of(&round, false, AREA).unwrap().unwrap();
        assert_eq!(painted.at(50.0, 25.0), [255, 0, 0, 255]);
        assert_eq!(painted.at(0.0, 0.0), [0, 0, 255, 255]);
        // One stop is no gradient; a color that does not read is refused.
        let one = gradient(vec![stop("#FF0000", 0.0)], 0.0, false);
        assert_eq!(Gradient::of(&one, false, AREA).unwrap(), None);
        let bad = gradient(vec![stop("red", 0.0), stop("#0000FF", 1.0)], 0.0, false);
        assert!(Gradient::of(&bad, false, AREA).is_err());
    }
}
