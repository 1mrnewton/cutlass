//! Keys held while dragging: Shift keeps a move on one axis, and the
//! primary key (Command on a Mac, Control elsewhere) lets go of every snap
//! for as long as it is held. Option (Alt elsewhere) makes the edge between
//! two touching clips do the other of its two edits: roll or trim.

/// What the keys held during a drag ask of it. Nothing held asks nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DragKeys {
    /// Keep the move on the axis it has gone further along since the press.
    pub lock_axis: bool,
    /// Snap to nothing.
    pub no_snap: bool,
    /// Roll a cut that trims by itself, and trim one that rolls.
    pub other_edge: bool,
}

impl DragKeys {
    /// Whether a move of `(dx, dy)` since the press goes along the
    /// horizontal axis: at least as far across as up or down.
    #[must_use]
    pub fn across(dx: f64, dy: f64) -> bool {
        dx.abs() >= dy.abs()
    }

    /// The move `(dx, dy)` since the press as it is taken: with the axis
    /// locked, only its part along the axis it has gone further along.
    #[must_use]
    pub fn locked(self, dx: f64, dy: f64) -> (f64, f64) {
        if !self.lock_axis {
            return (dx, dy);
        }
        if Self::across(dx, dy) {
            (dx, 0.0)
        } else {
            (0.0, dy)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DragKeys;

    #[test]
    fn nothing_held_takes_the_move_as_it_is() {
        assert_eq!(DragKeys::default().locked(30.0, -12.0), (30.0, -12.0));
    }

    #[test]
    fn a_locked_axis_keeps_the_longer_part_of_the_move() {
        let keys = DragKeys {
            lock_axis: true,
            ..DragKeys::default()
        };
        assert_eq!(keys.locked(30.0, -12.0), (30.0, 0.0));
        assert_eq!(keys.locked(4.0, -12.0), (0.0, -12.0));
        // A move as far each way stays across.
        assert_eq!(keys.locked(5.0, 5.0), (5.0, 0.0));
    }
}
