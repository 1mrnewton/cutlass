//! On and off: a check box with its label, and a switch.
//!
//! Both change the `bool` they are given and mark the response changed, as
//! egui's checkbox does. Hover changes a color, never the size. A switch's
//! knob slides rather than jumps.

use egui::{
    Align2, Color32, CornerRadius, FontId, Response, Sense, Stroke, StrokeKind, Ui, Vec2, Widget,
    pos2, vec2,
};

use crate::{direction, tokens};

/// A check box, with its label clickable too.
///
/// ```ignore
/// ui.add(ui::Check::new(&mut settings.memory, "Remember across conversations"));
/// ```
#[must_use = "add the check box with `ui.add`"]
pub struct Check<'a> {
    on: &'a mut bool,
    label: String,
    name: Option<String>,
    wrap: bool,
}

impl<'a> Check<'a> {
    /// An empty label draws the box alone.
    pub fn new(on: &'a mut bool, label: impl Into<String>) -> Self {
        Self {
            on,
            label: label.into(),
            name: None,
            wrap: false,
        }
    }

    /// What a screen reader calls a box drawn without its label, whose
    /// name is beside it.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Go on in the next line where the label is longer than the room the
    /// layout has, for a box with a row to itself.
    pub fn wrap(mut self) -> Self {
        self.wrap = true;
        self
    }
}

/// A tick through `points` about `center`, the same way round in every
/// language.
pub fn tick(painter: &egui::Painter, center: egui::Pos2, points: [(f32, f32); 3], ink: Stroke) {
    let points: Vec<egui::Pos2> = points.iter().map(|&(x, y)| center + vec2(x, y)).collect();
    let around = egui::Rect::from_center_size(center, Vec2::ZERO);
    direction::upright(painter, around, |painter| painter.line(points, ink));
}

/// A check box's fill, edge and mark colors.
fn check_look(on: bool, enabled: bool, hovered: bool) -> (Color32, Color32, Color32) {
    match (on, enabled) {
        (true, true) => {
            let fill = if hovered {
                tokens::ACCENT_HOVER
            } else {
                tokens::ACCENT
            };
            (fill, fill, tokens::ACCENT_INK)
        }
        (true, false) => (tokens::ACTIVE, tokens::ACTIVE, tokens::FAINT),
        (false, _) => {
            let edge = if enabled && hovered {
                tokens::MUTED
            } else {
                tokens::FAINT
            };
            (Color32::TRANSPARENT, edge, Color32::TRANSPARENT)
        }
    }
}

impl Widget for Check<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        let font = FontId::proportional(tokens::TYPE_SIZE);
        let room = if self.wrap {
            ui.available_width() - tokens::CHECK_SIZE - tokens::TOGGLE_GAP
        } else {
            f32::INFINITY
        };
        let galley = (!self.label.is_empty()).then(|| {
            ui.painter()
                .layout(self.label, font, tokens::TEXT, room.max(0.0))
        });
        let text = galley.as_ref().map_or(Vec2::ZERO, |galley| galley.size());
        let gap = if galley.is_some() {
            tokens::TOGGLE_GAP
        } else {
            0.0
        };
        let size = vec2(
            tokens::CHECK_SIZE + gap + text.x,
            tokens::TOGGLE_ROW.max(text.y),
        );
        let (rect, mut response) = ui.allocate_exact_size(size, Sense::click());
        if response.clicked() {
            *self.on = !*self.on;
            response.mark_changed();
        }
        let label = self.name.clone().unwrap_or_else(|| {
            galley
                .as_ref()
                .map(|galley| galley.text().to_owned())
                .unwrap_or_default()
        });
        let (on, enabled) = (*self.on, ui.is_enabled());
        response
            .widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, enabled, on, &label));
        if ui.is_rect_visible(rect) {
            let enabled = ui.is_enabled();
            let (fill, edge, mark) = check_look(*self.on, enabled, response.hovered());
            let square = egui::Rect::from_min_size(
                pos2(rect.left(), rect.center().y - tokens::CHECK_SIZE / 2.0),
                Vec2::splat(tokens::CHECK_SIZE),
            );
            let painter = ui.painter();
            painter.rect(
                square,
                CornerRadius::same(tokens::CHECK_RADIUS),
                fill,
                Stroke::new(tokens::HAIRLINE, edge),
                StrokeKind::Inside,
            );
            if *self.on {
                let points = [(-4.0, 0.0), (-1.0, 3.0), (4.5, -3.0)];
                tick(painter, square.center(), points, Stroke::new(1.8, mark));
            }
            if let Some(galley) = galley {
                let ink = if enabled { tokens::TEXT } else { tokens::FAINT };
                let at = pos2(
                    square.right() + gap,
                    rect.center().y - galley.size().y / 2.0,
                );
                painter.galley(at, galley, ink);
            }
        }
        response
    }
}

/// A switch: a pill with a knob that slides to the right when on.
///
/// ```ignore
/// ui.add(ui::Switch::new(&mut uniform));
/// ```
#[must_use = "add the switch with `ui.add`"]
pub struct Switch<'a> {
    on: &'a mut bool,
    name: String,
}

impl<'a> Switch<'a> {
    pub fn new(on: &'a mut bool) -> Self {
        Self {
            on,
            name: String::new(),
        }
    }

    /// What a screen reader calls the switch.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
}

/// A switch's track color.
fn switch_track(on: bool, enabled: bool, hovered: bool) -> Color32 {
    match (on, enabled, hovered) {
        (true, true, true) => tokens::ACCENT_HOVER,
        (true, true, false) => tokens::ACCENT,
        (true, false, _) => tokens::ACTIVE,
        (false, true, true) => tokens::SWITCH_TRACK_HOVER,
        (false, _, _) => tokens::SWITCH_TRACK,
    }
}

impl Widget for Switch<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        let size = vec2(tokens::SWITCH_WIDTH, tokens::SWITCH_HEIGHT);
        let (rect, mut response) = ui.allocate_exact_size(size, Sense::click());
        if response.clicked() {
            *self.on = !*self.on;
            response.mark_changed();
        }
        let (on, enabled) = (*self.on, ui.is_enabled());
        response.widget_info(|| {
            egui::WidgetInfo::selected(egui::Role::Switch, enabled, on, &self.name)
        });
        if ui.is_rect_visible(rect) {
            let enabled = ui.is_enabled();
            let along =
                ui.ctx()
                    .animate_bool_with_time(response.id, *self.on, tokens::SWITCH_SLIDE);
            let radius = rect.height() / 2.0;
            let painter = ui.painter();
            painter.rect_filled(
                rect,
                CornerRadius::same(radius as u8),
                switch_track(*self.on, enabled, response.hovered()),
            );
            let knob = radius - tokens::SWITCH_KNOB_INSET;
            let x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), along);
            let ink = match (enabled, *self.on) {
                (true, true) => tokens::ACCENT_INK,
                (true, false) => Color32::WHITE,
                (false, _) => tokens::MUTED,
            };
            painter.circle_filled(pos2(x, rect.center().y), knob, ink);
        }
        response
    }
}

/// A label at the left and a switch at the right of the row.
pub fn switch_row(ui: &mut Ui, label: &str, on: &mut bool) -> Response {
    ui.horizontal(|ui| {
        let ink = if ui.is_enabled() {
            tokens::TEXT
        } else {
            tokens::FAINT
        };
        let (rect, _) = ui.allocate_exact_size(
            vec2(
                (ui.available_width() - tokens::SWITCH_WIDTH - 8.0).max(0.0),
                tokens::TOGGLE_ROW,
            ),
            Sense::hover(),
        );
        ui.painter().text(
            rect.left_center(),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(12.0),
            ink,
        );
        ui.add(Switch::new(on).name(label))
    })
    .inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2, Rect};

    fn click_frames(add: impl Fn(&mut Ui) -> Response) -> (bool, Rect) {
        let ctx = egui::Context::default();
        let changed = std::cell::Cell::new(false);
        let rect = std::cell::Cell::new(Rect::NOTHING);
        let frame = |events: Vec<Event>| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0))),
                    events,
                    ..Default::default()
                },
                |ui| {
                    let response = add(ui);
                    changed.set(changed.get() | response.changed());
                    rect.set(response.rect);
                },
            );
            output.textures_delta.clear();
        };
        frame(vec![]);
        let at = rect.get().right_center() - vec2(3.0, 0.0);
        let press = |pressed| Event::PointerButton {
            pos: at,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        frame(vec![Event::PointerMoved(at)]);
        frame(vec![press(true)]);
        frame(vec![press(false)]);
        (changed.get(), rect.get())
    }

    #[test]
    fn clicking_the_label_flips_the_check_box() {
        let on = std::cell::Cell::new(false);
        let (changed, rect) = click_frames(|ui| {
            let mut value = on.get();
            let response = ui.add(Check::new(&mut value, "Loop at the end"));
            on.set(value);
            response
        });
        assert!(changed && on.get());
        assert!(rect.width() > tokens::CHECK_SIZE + 40.0, "{rect:?}");
    }

    #[test]
    fn a_label_longer_than_the_row_goes_on_below_only_when_asked() {
        let words = "Remember what was said before across every conversation there was";
        let size = |label: &'static str, wrap: bool| {
            let (_, rect) = click_frames(|ui| {
                ui.set_max_width(200.0);
                let mut value = false;
                let check = Check::new(&mut value, label);
                ui.add(if wrap { check.wrap() } else { check })
            });
            rect.size()
        };
        assert!(size(words, false).x > 200.0);
        let wrapped = size(words, true);
        assert!(wrapped.x <= 200.0, "{wrapped:?}");
        assert!(wrapped.y > tokens::TOGGLE_ROW, "{wrapped:?}");
        // One that fits is the same either way.
        assert_eq!(size("Loop", true), size("Loop", false));
    }

    #[test]
    fn a_switch_flips_and_keeps_its_size() {
        let on = std::cell::Cell::new(true);
        let (changed, rect) = click_frames(|ui| {
            let mut value = on.get();
            let response = ui.add(Switch::new(&mut value));
            on.set(value);
            response
        });
        assert!(changed && !on.get());
        assert_eq!(
            rect.size(),
            vec2(tokens::SWITCH_WIDTH, tokens::SWITCH_HEIGHT)
        );
    }

    #[test]
    fn looks_follow_the_state() {
        assert_eq!(check_look(true, true, false).0, tokens::ACCENT);
        assert_eq!(check_look(false, true, true).1, tokens::MUTED);
        assert_eq!(check_look(false, false, true).1, tokens::FAINT);
        assert_eq!(switch_track(false, true, false), tokens::SWITCH_TRACK);
        assert_eq!(switch_track(true, false, false), tokens::ACTIVE);
    }
}
