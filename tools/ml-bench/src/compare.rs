//! How close two runs are.

/// The largest and mean absolute difference between two runs of values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drift {
    pub max: f32,
    pub mean: f32,
}

/// `None` when the lengths differ or there is nothing to compare.
#[must_use]
pub fn drift(a: &[f32], b: &[f32]) -> Option<Drift> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut max = 0.0_f32;
    let mut sum = 0.0_f64;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        max = max.max(d);
        sum += f64::from(d);
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let mean = (sum / a.len() as f64) as f32;
    Some(Drift { max, mean })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_runs_have_no_drift() {
        let d = drift(&[1.0, -2.0], &[1.0, -2.0]);
        assert_eq!(
            d,
            Some(Drift {
                max: 0.0,
                mean: 0.0
            })
        );
    }

    #[test]
    fn drift_reports_the_largest_and_mean_gap() {
        let d = drift(&[0.0, 0.0], &[1.0, -3.0]);
        assert_eq!(
            d,
            Some(Drift {
                max: 3.0,
                mean: 2.0
            })
        );
    }

    #[test]
    fn runs_of_different_length_do_not_compare() {
        assert_eq!(drift(&[0.0], &[0.0, 1.0]), None);
        assert_eq!(drift(&[], &[]), None);
    }
}
