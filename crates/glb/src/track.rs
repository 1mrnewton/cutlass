//! The value of an animation's track at a moment.

use crate::math::slerp;
use crate::{Interpolation, Track};

impl Track {
    /// The values at `seconds`, `width` of them: those of the first key
    /// before it and of the last one after it. `turn` is for quaternions,
    /// which go the short way round.
    pub(crate) fn sample(&self, seconds: f64, turn: bool) -> impl Iterator<Item = f32> {
        // Never past the end: of two keys at one time the later one holds.
        let next = self
            .times
            .partition_point(|time| f64::from(*time) <= seconds);
        let before = next.saturating_sub(1);
        let moving =
            next > 0 && next < self.times.len() && self.interpolation != Interpolation::Step;
        let (span, along) = if moving {
            let start = f64::from(self.times[before]);
            let span = f64::from(self.times[next]) - start;
            (span, (seconds - start) / span)
        } else {
            (0.0, 0.0)
        };
        let from = self.value(before);
        let to = self.value(if moving { next } else { before });
        let turned = match (from, to) {
            (&[a, b, c, d], &[e, f, g, h])
                if turn && along > 0.0 && self.interpolation == Interpolation::Linear =>
            {
                Some(slerp([a, b, c, d], [e, f, g, h], along))
            }
            _ => None,
        };
        // The slopes of a cubic: out of the key before, into the key after.
        let slopes = (moving && self.interpolation == Interpolation::Cubic).then(|| {
            let (out, into) = ((before * 3 + 2) * self.width, next * 3 * self.width);
            (
                &self.values[out..out + self.width],
                &self.values[into..into + self.width],
            )
        });
        (0..self.width).map(move |at| {
            if let Some(turned) = turned {
                return turned[at];
            }
            if along <= 0.0 {
                return from[at];
            }
            let (start, end) = (f64::from(from[at]), f64::from(to[at]));
            let Some((out, into)) = slopes else {
                return (start + (end - start) * along) as f32;
            };
            let (out, into) = (f64::from(out[at]) * span, f64::from(into[at]) * span);
            let (two, three) = (along * along, along * along * along);
            ((2.0 * three - 3.0 * two + 1.0) * start
                + (three - 2.0 * two + along) * out
                + (3.0 * two - 2.0 * three) * end
                + (three - two) * into) as f32
        })
    }

    /// What the key numbered `key` holds, without its slopes.
    fn value(&self, key: usize) -> &[f32] {
        let place = if self.interpolation == Interpolation::Cubic {
            key * 3 + 1
        } else {
            key
        };
        &self.values[place * self.width..(place + 1) * self.width]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(times: &[f32], width: usize, values: &[f32], interpolation: Interpolation) -> Track {
        Track {
            times: times.to_vec(),
            values: values.to_vec(),
            width,
            interpolation,
        }
    }

    fn at(track: &Track, seconds: f64) -> Vec<f32> {
        track.sample(seconds, false).collect()
    }

    #[test]
    fn step_holds_each_key_until_the_next() {
        let track = track(
            &[1.0, 2.0, 4.0],
            1,
            &[10.0, 20.0, 40.0],
            Interpolation::Step,
        );
        for (seconds, value) in [
            (-1.0, 10.0),
            (0.0, 10.0),
            (1.0, 10.0),
            (1.999, 10.0),
            (2.0, 20.0),
            (3.999, 20.0),
            (4.0, 40.0),
            (9.0, 40.0),
        ] {
            assert_eq!(at(&track, seconds), [value], "at {seconds}");
        }
    }

    #[test]
    fn linear_goes_straight_from_key_to_key() {
        let track = track(
            &[1.0, 2.0, 4.0],
            2,
            &[10.0, 0.0, 20.0, -4.0, 40.0, 4.0],
            Interpolation::Linear,
        );
        for (seconds, value) in [
            (0.5, [10.0, 0.0]),
            (1.0, [10.0, 0.0]),
            (1.25, [12.5, -1.0]),
            (2.0, [20.0, -4.0]),
            (3.0, [30.0, 0.0]),
            (4.0, [40.0, 4.0]),
            (5.0, [40.0, 4.0]),
        ] {
            assert_eq!(at(&track, seconds), value, "at {seconds}");
        }
    }

    #[test]
    fn cubic_follows_its_slopes_scaled_by_the_time_between_keys() {
        // Two numbers a value, so that slopes and values must be told
        // apart. In: 7 and 9 (never used); out of the first key 1 and 0;
        // into the second 3 and -2; two seconds apart.
        let track = track(
            &[1.0, 3.0],
            2,
            &[
                7.0, 7.0, 10.0, 0.0, 1.0, 0.0, //
                3.0, -2.0, 20.0, 8.0, 9.0, 9.0,
            ],
            Interpolation::Cubic,
        );
        assert_eq!(at(&track, 0.0), [10.0, 0.0]);
        assert_eq!(at(&track, 1.0), [10.0, 0.0]);
        // Half way: the mean of the values, and an eighth of the span times
        // the difference of the slopes: 15 + 2 * (1 - 3) / 8, and
        // 4 + 2 * (0 + 2) / 8.
        assert_eq!(at(&track, 2.0), [14.5, 4.5]);
        // A quarter: weights 27/32, 9/64, 5/32 and -3/64.
        assert_eq!(at(&track, 1.5), [11.5625, 1.4375]);
        assert_eq!(at(&track, 3.0), [20.0, 8.0]);
        assert_eq!(at(&track, 30.0), [20.0, 8.0]);
    }

    #[test]
    fn a_turn_takes_the_short_way_at_an_even_speed() {
        // From none to 120 degrees about z, the end written the long way
        // round.
        let (sin, cos) = 60.0_f32.to_radians().sin_cos();
        let track = track(
            &[0.0, 3.0],
            4,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -sin, -cos],
            Interpolation::Linear,
        );
        for (seconds, degrees) in [(0.75, 30.0_f32), (1.0, 40.0), (2.25, 90.0)] {
            let (sin, cos) = (degrees / 2.0).to_radians().sin_cos();
            let turn: Vec<f32> = track.sample(seconds, true).collect();
            for (part, expected) in turn.iter().zip([0.0, 0.0, sin, cos]) {
                assert!((part - expected).abs() < 1e-6, "{turn:?} at {seconds}");
            }
        }
    }

    #[test]
    fn one_key_and_two_keys_at_one_time_give_a_value() {
        for interpolation in [Interpolation::Step, Interpolation::Linear] {
            let one = track(&[0.0], 1, &[5.0], interpolation);
            let two = track(&[1.0, 1.0], 1, &[5.0, 6.0], interpolation);
            for seconds in [-1.0, 0.0, 0.5, 9.0] {
                assert_eq!(at(&one, seconds), [5.0]);
            }
            assert_eq!(at(&two, 0.5), [5.0]);
            assert_eq!(at(&two, 1.0), [6.0]);
        }
        let one = track(&[2.0], 1, &[1.0, 5.0, 1.0], Interpolation::Cubic);
        for seconds in [0.0, 2.0, 9.0] {
            assert_eq!(at(&one, seconds), [5.0]);
        }
    }
}
