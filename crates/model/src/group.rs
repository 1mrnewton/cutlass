//! A frameless compound drawn as a group: where its clips go on the canvas
//! below while it is drawn.

/// Where a frameless compound puts its clips at one time: a point of its
/// own canvas, in pixels from the middle with y up and z toward the
/// viewer, goes to `linear` times it plus `offset`, in the same units on
/// the canvas it is drawn on. Lent to the compound's child draft while it
/// is drawn (see [`crate::Draft::group_pose`]); never stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupPose {
    /// Rows of the 3 by 3 map.
    pub linear: [[f64; 3]; 3],
    pub offset: [f64; 3],
    /// Whether the compound, or one it is drawn in, is in 3D: then its
    /// flat clips are cards the camera sees, as the compound would be;
    /// otherwise they stay flat on the canvas, as flat clips do.
    pub in_space: bool,
}

impl GroupPose {
    /// Leaves every point where it is.
    pub const IDENTITY: Self = Self {
        linear: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        offset: [0.0; 3],
        in_space: false,
    };

    /// Where `point` goes.
    #[must_use]
    pub fn apply(&self, point: [f64; 3]) -> [f64; 3] {
        let mut out = self.turn(point);
        for (axis, shift) in out.iter_mut().zip(self.offset) {
            *axis += shift;
        }
        out
    }

    /// Where the direction `along` goes: the map without its offset.
    #[must_use]
    pub fn turn(&self, along: [f64; 3]) -> [f64; 3] {
        self.linear
            .map(|row| row[0] * along[0] + row[1] * along[1] + row[2] * along[2])
    }

    /// `inner`, then this: for a group drawn inside another.
    #[must_use]
    pub fn after(&self, inner: &Self) -> Self {
        let column = |index: usize| {
            self.turn([
                inner.linear[0][index],
                inner.linear[1][index],
                inner.linear[2][index],
            ])
        };
        let columns = [column(0), column(1), column(2)];
        Self {
            linear: [0, 1, 2].map(|row| [columns[0][row], columns[1][row], columns[2][row]]),
            offset: self.apply(inner.offset),
            in_space: self.in_space || inner.in_space,
        }
    }

    /// Whether every number is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.linear
            .iter()
            .flatten()
            .chain(&self.offset)
            .all(|value| value.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::GroupPose;

    #[test]
    fn a_pose_moves_points_and_turns_directions() {
        // A quarter turn about z, twice the size, then 10 across.
        let pose = GroupPose {
            linear: [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
            offset: [10.0, 0.0, 0.0],
            in_space: false,
        };
        assert_eq!(pose.apply([1.0, 0.0, 0.0]), [10.0, 2.0, 0.0]);
        assert_eq!(pose.turn([1.0, 0.0, 0.0]), [0.0, 2.0, 0.0]);
        assert_eq!(GroupPose::IDENTITY.apply([3.0, 4.0, 5.0]), [3.0, 4.0, 5.0]);
        assert!(pose.is_finite());
    }

    #[test]
    fn a_pose_after_another_is_the_inner_then_the_outer() {
        let outer = GroupPose {
            linear: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            offset: [5.0, 0.0, 0.0],
            in_space: true,
        };
        let inner = GroupPose {
            linear: [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            offset: [0.0, 1.0, 0.0],
            in_space: false,
        };
        let both = outer.after(&inner);
        for point in [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-4.0, 1.5, 0.0]] {
            assert_eq!(both.apply(point), outer.apply(inner.apply(point)));
        }
        assert!(both.in_space, "in 3D when either is");
    }
}
