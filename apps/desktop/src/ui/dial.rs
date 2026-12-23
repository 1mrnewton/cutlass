//! A dial: a round face with a needle that points where a light, a turn or
//! any other direction is. Press anywhere on it to point the needle there
//! and keep dragging; the arrow keys move it a degree at a time, or ten
//! with Shift.
//!
//! The caller draws what the direction means round it. Values are whole
//! degrees from where the direction rests, which a tick on the rim marks,
//! and a drag stops there, and on the quarters of the face, when it comes
//! near.

use egui::{Pos2, Response, Sense, Stroke, Ui, Vec2, Widget, vec2};

use crate::tokens;

/// Which directions a dial has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialFace {
    /// All the way round as from above, the viewer at the foot: 0 is toward
    /// the viewer, 90 to the right and −90 to the left, up to 180 either
    /// way.
    Round,
    /// Up and down as from the side: 0 is level, 90 straight up and −90
    /// straight down.
    Rise,
}

/// How near a quarter or its rest, in degrees, a drag stops on it.
const MARK_REACH: f64 = 4.0;

/// `degrees` the short way round.
fn wrapped(degrees: f64) -> f64 {
    let turned = (degrees + 180.0).rem_euclid(360.0) - 180.0;
    // Straight behind is reached going either way; adding zero turns a
    // negative zero into zero.
    turned + 0.0
}

impl DialFace {
    /// How far the needle, and its value, go either way.
    const fn most(self) -> f64 {
        match self {
            Self::Round => 180.0,
            Self::Rise => 90.0,
        }
    }

    /// The least and the most a value goes with its needle resting at
    /// `rest`: all the way round, or to straight down and straight up. Past
    /// those the number would change and the needle stand still.
    pub fn reach(self, rest: f64) -> (f64, f64) {
        let most = self.most();
        match self {
            Self::Round => (-most, most),
            Self::Rise => (
                (-most - rest).clamp(-most, 0.0),
                (most - rest).clamp(0.0, most),
            ),
        }
    }

    /// Which way on the screen the needle points at `degrees`.
    fn points(self, degrees: f64) -> Vec2 {
        let (sin, cos) = degrees.to_radians().sin_cos();
        match self {
            Self::Round => vec2(sin as f32, cos as f32),
            Self::Rise => vec2(cos as f32, -sin as f32),
        }
    }

    /// How far from `rest` the needle turns to point `from` the middle to a
    /// press. `None` on the middle itself.
    fn degrees(self, from: Vec2, rest: f64) -> Option<f64> {
        if from.length() < 2.0 {
            return None;
        }
        let (x, y) = (f64::from(from.x), f64::from(from.y));
        let degrees = match self {
            Self::Round => x.atan2(y),
            // There is nothing behind it to point at.
            Self::Rise => (-y).atan2(x.max(0.0)),
        }
        .to_degrees();
        let quarter = (degrees / 90.0).round() * 90.0;
        let marks = [rest, quarter];
        let near = marks
            .into_iter()
            .find(|mark| wrapped(degrees - mark).abs() <= MARK_REACH);
        let value = near.unwrap_or(degrees) - rest;
        let value = match self {
            Self::Round => wrapped(value),
            Self::Rise => value,
        };
        let (least, most) = self.reach(rest);
        Some(value.round().clamp(least, most) + 0.0)
    }

    /// Where the needle points with `value` degrees off its `rest`.
    fn shown(self, value: f64, rest: f64) -> f64 {
        match self {
            Self::Round => wrapped(value + rest),
            Self::Rise => (value + rest).clamp(-90.0, 90.0),
        }
    }
}

/// A dial for `value`, in degrees from where it rests.
#[must_use = "add the dial with `ui.add`"]
pub struct Dial<'a> {
    value: &'a mut f64,
    face: DialFace,
    rest: f64,
    name: String,
}

impl<'a> Dial<'a> {
    /// How wide and tall it is, in points.
    pub const SIZE: f32 = 56.0;

    pub fn new(value: &'a mut f64, face: DialFace) -> Self {
        Self {
            value,
            face,
            rest: 0.0,
            name: String::new(),
        }
    }

    /// Where on the face the needle points at 0.
    pub fn rest(mut self, degrees: f64) -> Self {
        self.rest = degrees;
        self
    }

    /// What a screen reader calls the dial.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
}

impl Widget for Dial<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        let (rect, mut response) =
            ui.allocate_exact_size(Vec2::splat(Self::SIZE), Sense::click_and_drag());
        let middle = rect.center();
        let (least, most) = self.face.reach(self.rest);
        let mut next = *self.value;
        if response.is_pointer_button_down_on()
            && let Some(pointer) = response.interact_pointer_pos()
            && let Some(degrees) = self.face.degrees(pointer - middle, self.rest)
        {
            next = degrees;
        }
        if response.clicked() || response.drag_started() {
            response.request_focus();
        }
        if response.has_focus() {
            // The arrows are the dial's while it has the keyboard, not the
            // timeline's or the next control's.
            ui.memory_mut(|memory| {
                memory.set_focus_lock_filter(
                    response.id,
                    egui::EventFilter {
                        horizontal_arrows: true,
                        vertical_arrows: true,
                        ..egui::EventFilter::default()
                    },
                );
            });
            next += ui.input_mut(|input| {
                let mut by = 0.0;
                for (key, way) in [
                    (egui::Key::ArrowUp, 1.0),
                    (egui::Key::ArrowRight, 1.0),
                    (egui::Key::ArrowDown, -1.0),
                    (egui::Key::ArrowLeft, -1.0),
                ] {
                    let fine = input.count_and_consume_key(egui::Modifiers::NONE, key);
                    let far = input.count_and_consume_key(egui::Modifiers::SHIFT, key);
                    by += way * (fine as f64 + 10.0 * far as f64);
                }
                by
            });
        }
        let next = next.clamp(least, most);
        if next != *self.value {
            *self.value = next;
            response.mark_changed();
        }

        let (value, enabled) = (*self.value, ui.is_enabled());
        response.widget_info(|| egui::WidgetInfo::slider(enabled, value, &self.name));
        if ui.is_rect_visible(rect) {
            let points = [self.rest, self.face.shown(value, self.rest)];
            paint(ui, middle, Self::SIZE / 2.0, self.face, points, &response);
        }
        response
    }
}

/// The face, with the needle at the second of `points` and its rest at the
/// first.
fn paint(
    ui: &Ui,
    middle: Pos2,
    radius: f32,
    face: DialFace,
    [rest, value]: [f64; 2],
    response: &Response,
) {
    let painter = ui.painter();
    let enabled = ui.is_enabled();
    let lit = enabled && (response.hovered() || response.dragged());
    painter.circle_filled(middle, radius, tokens::FIELD_FILL);
    let edge = if response.has_focus() {
        tokens::FIELD_EDGE_FOCUS
    } else if lit {
        tokens::FIELD_EDGE_HOVER
    } else {
        tokens::FIELD_FILL
    };
    painter.circle_stroke(middle, radius - 0.5, Stroke::new(1.0, edge));
    let most = face.most() as i32;
    for mark in (-most..=most).step_by(45) {
        let way = face.points(f64::from(mark));
        let long = if mark % 90 == 0 { 5.0 } else { 3.0 };
        painter.line_segment(
            [
                middle + way * (radius - 3.0),
                middle + way * (radius - 3.0 - long),
            ],
            Stroke::new(1.0, tokens::FAINT),
        );
    }
    let ink = if !enabled {
        tokens::FAINT
    } else if lit {
        tokens::ACCENT_HOVER
    } else {
        tokens::ACCENT
    };
    let way = face.points(rest);
    painter.line_segment(
        [middle + way * (radius - 7.0), middle + way * (radius - 1.0)],
        Stroke::new(2.0, tokens::MUTED),
    );
    let tip = middle + face.points(value) * (radius - 13.0);
    painter.line_segment([middle, tip], Stroke::new(2.0, ink));
    painter.circle_filled(middle, 2.5, ink);
    painter.circle_filled(tip, 4.0, if enabled { tokens::TEXT } else { tokens::MUTED });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_press_points_the_needle_at_it() {
        let round = |x, y| DialFace::Round.degrees(vec2(x, y), 0.0);
        assert_eq!(round(0.0, 20.0), Some(0.0));
        assert_eq!(round(20.0, 0.0), Some(90.0));
        assert_eq!(round(-20.0, 0.0), Some(-90.0));
        assert_eq!(round(0.0, -20.0).map(f64::abs), Some(180.0));
        // Near a quarter it stops on it, and elsewhere on a whole degree.
        assert_eq!(round(20.0, 1.0), Some(90.0));
        assert_eq!(round(10.0, 24.0), Some(23.0));
        assert_eq!(round(0.5, 0.5), None);
        let rise = |x, y| DialFace::Rise.degrees(vec2(x, y), 0.0);
        assert_eq!(rise(20.0, 0.0), Some(0.0));
        assert_eq!(rise(0.0, -20.0), Some(90.0));
        // Behind the upright it stays up, or down.
        assert_eq!(rise(-20.0, -5.0), Some(90.0));
        assert_eq!(rise(-20.0, 5.0), Some(-90.0));
    }

    #[test]
    fn every_value_within_reach_moves_the_needle() {
        for (face, rest, reach) in [
            (DialFace::Round, -36.0, (-180.0, 180.0)),
            (DialFace::Rise, 0.0, (-90.0, 90.0)),
            (DialFace::Rise, 58.0, (-90.0, 32.0)),
            (DialFace::Rise, -60.0, (-30.0, 90.0)),
            (DialFace::Rise, 90.0, (-90.0, 0.0)),
        ] {
            assert_eq!(face.reach(rest), reach);
        }
        let (least, most) = DialFace::Rise.reach(58.0);
        assert_eq!(DialFace::Rise.shown(most, 58.0), 90.0);
        assert_eq!(DialFace::Rise.shown(most - 1.0, 58.0), 89.0);
        assert_eq!(DialFace::Rise.shown(least, 58.0), -32.0);
    }

    #[test]
    fn a_value_counts_from_where_the_needle_rests() {
        for (face, rest) in [(DialFace::Round, -36.0), (DialFace::Rise, 38.0)] {
            for degrees in [-85.0, -30.0, 0.0, 12.0, 30.0] {
                let way = face.points(face.shown(degrees, rest));
                assert_eq!(face.degrees(way * 25.0, rest), Some(degrees));
            }
        }
        // The short way round, and never past the end.
        let behind = DialFace::Round.points(170.0) * 25.0;
        assert_eq!(DialFace::Round.degrees(behind, -36.0), Some(-154.0));
        let down = DialFace::Rise.points(-88.0) * 25.0;
        assert_eq!(DialFace::Rise.degrees(down, 38.0), Some(-90.0));
        assert_eq!(DialFace::Rise.shown(90.0, 38.0), 90.0);
    }
}
