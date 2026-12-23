//! A main clip held to change its place: main folds into a row of squares,
//! the held one follows the finger, and the others make room where it would
//! land. Held near a side with more squares past it, the row scrolls.

use cutlass_session::Micros;

use super::held::{EDGE_REACH, Held, HeldPlace, Tick, side_pace};
use super::{Grab, StripTouch};
use crate::timeline::{PhoneClip, PhoneLane};

/// The side of a square.
const SQUARE: f64 = 52.0;
/// From one square to the next: a square and the gap of 6 after it.
const STEP: f64 = SQUARE + 6.0;
/// The room the row keeps from the left side and from the add button.
const MARGIN: f64 = 8.0;
/// What the add button takes of the strip's right side.
const ADD_BUTTON: f64 = 60.0;
/// The room the held square keeps from the left side.
const HELD_MARGIN: f64 = 2.0;

/// The row of squares while a finger holds one of them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Squares {
    /// The held clip's place in the order, and how many main holds. Once it
    /// is let go they stay those of the order it was taken from.
    pub(super) start: usize,
    pub(super) count: usize,
    /// The middle of the held square when it was taken.
    pub(super) press: f64,
    /// How far right the row has scrolled since.
    pub(super) shift: f64,
}

impl Squares {
    /// Main folded about the held clip at `start` with its square's middle
    /// at `press`.
    pub(super) fn gather(lane: &PhoneLane, start: usize, press: f64) -> Self {
        Self {
            start,
            count: lane.clips.len(),
            press,
            shift: 0.0,
        }
    }

    /// The left edge of the first square's place, `shift` included.
    fn first(&self) -> f64 {
        self.press + self.shift - self.start as f64 * STEP - SQUARE / 2.0
    }

    /// Where the held clip lands, counted without it, with its square's
    /// middle at `middle`. Halfway to the next place is already there, on
    /// both sides.
    fn place(&self, middle: f64) -> usize {
        let steps = ((middle - self.press - self.shift) / STEP).round() as i64;
        let place = i64::try_from(self.start)
            .unwrap_or(i64::MAX)
            .saturating_add(steps);
        usize::try_from(place)
            .unwrap_or(0)
            .min(self.count.saturating_sub(1))
    }

    /// Scrolled to `shift` on a strip `width` wide, as far as it goes: until
    /// its first square is at the left margin, or its last at the add
    /// button's.
    pub(super) fn scrolled(self, shift: f64, width: f64) -> Self {
        let (least, most) = self.limits(width);
        Self {
            shift: shift.max(least).min(most),
            ..self
        }
    }

    /// The furthest left, 0 or less, and right, 0 or more.
    fn limits(&self, width: f64) -> (f64, f64) {
        let first = self.first() - self.shift;
        let end = first + self.count.saturating_sub(1) as f64 * STEP + SQUARE;
        let least = (width - ADD_BUTTON - MARGIN - end).min(0.0);
        (least, (MARGIN - first).max(0.0))
    }

    /// How fast the row scrolls, right when positive, with the held square's
    /// middle at `middle`: half as fast as time slides under a clip that far
    /// from a side, and 0 when no more squares lie past it.
    fn pace(&self, middle: f64, width: f64) -> f64 {
        let (least, most) = self.limits(width);
        let left = middle - SQUARE / 2.0;
        let right = width - ADD_BUTTON - (middle + SQUARE / 2.0);
        if left < EDGE_REACH {
            if self.shift < most {
                return side_pace(left) / 2.0;
            }
        } else if right < EDGE_REACH && self.shift > least {
            return -side_pace(right) / 2.0;
        }
        0.0
    }
}

/// Where the held square starts for `clip`, the one at `start` of `count`,
/// with time zero at `origin`: the middle of the clip's part inside the strip, slid so the
/// whole row stays clear of the sides and the add button when it fits. A
/// clip out of sight starts from the middle of the strip.
fn shown_middle(
    clip: &PhoneClip,
    start: usize,
    count: usize,
    origin: f64,
    pixel_size: f64,
    width: f64,
) -> f64 {
    let x = |time: i64| origin + time as f64 * pixel_size;
    let left = x(clip.start.0).max(0.0);
    let right = x(clip.start.0.saturating_add(clip.duration.0)).min(width);
    let middle = if right > left {
        f64::midpoint(left, right)
    } else {
        width / 2.0
    };
    let most = width - ADD_BUTTON - MARGIN;
    let row = count as f64 * STEP - (STEP - SQUARE);
    // A row too long for the strip is not slid, so the held square starts
    // where the clip was. Held near a side, the rest scrolls in.
    if row > most - MARGIN {
        return middle.max(MARGIN + SQUARE / 2.0).min(most - SQUARE / 2.0);
    }
    let before = start as f64 * STEP + SQUARE / 2.0;
    middle.min(most - row + before).max(MARGIN + before)
}

impl StripTouch {
    /// Main folded about `clip`, the one at `start` of `lane`.
    pub(super) fn gathered(
        &self,
        lane: &PhoneLane,
        start: usize,
        clip: &PhoneClip,
        playhead: Micros,
    ) -> Squares {
        let zoom = self.view.pixel_size;
        let width = self.view.width;
        let origin = width / 2.0 - playhead.0 as f64 * zoom;
        let press = shown_middle(clip, start, lane.clips.len(), origin, zoom, width);
        Squares::gather(lane, start, press)
    }

    /// The middle of the held square: under the finger, but on screen and
    /// clear of the add button.
    fn held_middle(&self, held: &Held) -> f64 {
        (held.squares.press + held.dx)
            .max(SQUARE / 2.0 + HELD_MARGIN)
            .min(self.view.width - ADD_BUTTON - SQUARE / 2.0)
    }

    pub(super) fn squares_look(&self, held: &Held) -> HeldPlace {
        HeldPlace::Reorder {
            middle: self.held_middle(held),
            first: held.squares.first(),
            place: self.squares_place(held),
            square: SQUARE,
            step: STEP,
        }
    }

    pub(super) fn squares_place(&self, held: &Held) -> usize {
        held.squares.place(self.held_middle(held))
    }

    /// Whether the row scrolls under a finger that stays where it is.
    pub(super) fn squares_scroll(&self, held: &Held) -> bool {
        held.under_finger() && self.squares_pace(held) != 0.0
    }

    fn squares_pace(&self, held: &Held) -> f64 {
        held.squares.pace(self.held_middle(held), self.view.width)
    }

    /// Scroll the squares for `seconds`.
    pub(super) fn tick_squares(&mut self, seconds: f64) -> Tick {
        let width = self.view.width;
        let Some(held) = self.held.as_ref().filter(|held| held.under_finger()) else {
            return Tick::default();
        };
        let shift = held.squares.shift + self.squares_pace(held) * seconds;
        if let Some(held) = self.held.as_mut() {
            held.squares = held.squares.scrolled(shift, width);
        }
        Tick {
            seek: None,
            going: self
                .held
                .as_ref()
                .is_some_and(|held| self.squares_scroll(held)),
        }
    }

    /// The strip's width changed: the row stays in the limits it sets.
    pub(super) fn keep_squares(&mut self) {
        let width = self.view.width;
        if let Some(held) = self
            .held
            .as_mut()
            .filter(|held| held.grab == Grab::Reorder && held.under_finger())
        {
            held.squares = held.squares.scrolled(held.squares.shift, width);
        }
    }
}
