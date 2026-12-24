//! The control the keyboard is on: the ring that shows it, and where the
//! focus may go.
//!
//! A mouse press never gives a button the focus, so a control that has it
//! got it from Tab, the arrows or a screen reader. A text field shows its
//! caret instead of a ring. Areas that only the pointer works, such as a
//! scroll bar or a panel's edge, sense [`egui::Sense::DRAG`] or
//! [`egui::Sense::CLICK`] without being focusable: Tab would stop there
//! with nothing for a key to press.

use egui::{
    Context, CornerRadius, FocusDirection, Id, Key, Modifiers, Response, Stroke, StrokeKind, Ui,
};

use crate::tokens;

/// The control that has the keyboard, unless it is a text field.
fn control(ctx: &Context) -> Option<Response> {
    let id = ctx.memory(|memory| memory.focused())?;
    if ctx.text_edit_focused() {
        return None;
    }
    ctx.read_response(id)
}

/// Whether a press of `key` with `modifiers` held belongs to the control
/// the keyboard is on, and so is no shortcut: Space presses it, and the bare
/// arrows go to its neighbours. The modifiers are those of the press, as
/// they can be let go again in the frame that pressed the key.
pub fn takes_key(ctx: &Context, key: Key, modifiers: Modifiers) -> bool {
    let Some(control) = control(ctx) else {
        return false;
    };
    match key {
        Key::ArrowLeft | Key::ArrowRight | Key::ArrowUp | Key::ArrowDown => !modifiers.any(),
        Key::Space => control.sense.senses_click(),
        _ => false,
    }
}

/// Draw the ring round the control the keyboard is on, whichever it is. Run
/// once a frame, after everything is drawn.
pub fn paint_ring(ctx: &Context) {
    let Some(control) = control(ctx) else {
        return;
    };
    let shown = control.interact_rect;
    if !shown.is_positive() {
        return;
    }
    let reach = tokens::FOCUS_GAP + tokens::FOCUS_WIDTH;
    // Outside the control, where a ring reads on any fill; inside what is
    // left of it when it is cut off or runs to the window's edge.
    let outside = control.rect.expand(reach);
    let ring = if shown == control.rect && ctx.content_rect().contains_rect(outside) {
        control.rect.expand(tokens::FOCUS_GAP)
    } else {
        shown.shrink(tokens::FOCUS_WIDTH)
    };
    ctx.layer_painter(control.layer_id).rect_stroke(
        ring,
        CornerRadius::same(tokens::RADIUS_MD),
        Stroke::new(tokens::FOCUS_WIDTH, tokens::ACCENT),
        StrokeKind::Outside,
    );
}

/// Whether a widget has been laid out so far in this pass.
fn drawn(ctx: &Context, id: Id) -> bool {
    ctx.viewport(|viewport| viewport.this_pass.widgets.contains(id))
}

/// Take the keyboard off a control drawn before a dialog and give it to the
/// dialog's first, so Tab stays in the dialog and no key presses what lies
/// under it. Run by the dialog before its own controls. A text field under
/// it is left alone, as what was typed is kept once the field is left.
pub fn move_into_dialog(ctx: &Context) {
    let Some(id) = ctx.memory(|memory| memory.focused()) else {
        return;
    };
    // The key that opened the dialog must not press its first control too.
    let pressing =
        ctx.input(|input| input.key_pressed(Key::Space) || input.key_pressed(Key::Enter));
    if pressing || ctx.text_edit_focused() || !drawn(ctx, id) {
        return;
    }
    ctx.memory_mut(|memory| {
        memory.surrender_focus(id);
        memory.move_focus(FocusDirection::Next);
    });
}

/// Keeps the control the keyboard moves to in view in a scrolling region.
pub struct Follow {
    before: Option<Id>,
    drawn_before: bool,
}

impl Follow {
    /// Before the region's content is laid out.
    pub fn start(ctx: &Context) -> Self {
        let before = ctx.memory(|memory| memory.focused());
        Self {
            before,
            drawn_before: before.is_some_and(|id| drawn(ctx, id)),
        }
    }

    /// After it, still inside the region: scroll to a control in it that
    /// the keyboard has just come to. `key` tells the regions apart.
    pub fn finish(self, ui: &Ui, key: Id) {
        let ctx = ui.ctx();
        let key = key.with("focus");
        let now = ctx.memory(|memory| memory.focused());
        let Some(id) = now else {
            if self.before.is_some() {
                ctx.data_mut(|data| data.remove::<Id>(key));
            }
            return;
        };
        let inside = drawn(ctx, id) && (now != self.before || !self.drawn_before);
        if !inside {
            ctx.data_mut(|data| data.remove::<Id>(key));
            return;
        }
        if ctx.data(|data| data.get_temp::<Id>(key)) == Some(id) {
            return;
        }
        ctx.data_mut(|data| data.insert_temp(key, id));
        // A press put it there: it is under the pointer already.
        if ctx.input(|input| input.pointer.any_down() || input.pointer.any_released()) {
            return;
        }
        if let Some(rect) = ctx.read_response(id).map(|control| control.rect) {
            ui.scroll_to_rect(rect.expand(tokens::FOCUS_GAP + tokens::FOCUS_WIDTH), None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui;
    use egui::{Event, Modifiers, Pos2, Rect, Shape, vec2};

    fn key(key: Key, modifiers: Modifiers) -> Event {
        Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    fn tab() -> Vec<Event> {
        vec![key(Key::Tab, Modifiers::NONE)]
    }

    /// One frame of `add` with the ring drawn last; the ring's rect.
    fn frame(ctx: &Context, events: Vec<Event>, add: impl FnMut(&mut Ui)) -> Option<Rect> {
        let mut add = add;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0))),
                events,
                ..Default::default()
            },
            |ui| {
                add(ui);
                paint_ring(ui.ctx());
            },
        );
        output.textures_delta.clear();
        output
            .shapes
            .iter()
            .find_map(|clipped| match &clipped.shape {
                Shape::Rect(rect)
                    if rect.stroke == Stroke::new(tokens::FOCUS_WIDTH, tokens::ACCENT) =>
                {
                    Some(rect.rect)
                }
                _ => None,
            })
    }

    #[test]
    fn each_shared_control_shows_a_ring_when_tab_reaches_it() {
        let ctx = Context::default();
        let rects = std::cell::RefCell::new(Vec::new());
        let add = |ui: &mut Ui| {
            let mut rects = rects.borrow_mut();
            rects.clear();
            ui.add_space(20.0);
            ui.horizontal(|ui| {
                ui.add_space(20.0);
                rects.push(ui.add(ui::Button::primary("Export")).rect);
                rects.push(ui.add(ui::Choice::new(true, "MP4")).rect);
                rects.push(ui.add(ui::Check::new(&mut true, "Audio")).rect);
                rects.push(ui.add(ui::Switch::new(&mut false)).rect);
                rects.push(
                    ui.add(ui::Slider::new(&mut 1.0, 0.0..=2.0).width(60.0))
                        .rect,
                );
            });
        };
        assert_eq!(frame(&ctx, vec![], add), None);
        for index in 0..5 {
            // The focus passes to the control after, which sees it as it
            // is laid out.
            let ring = frame(&ctx, tab(), add);
            let rect = rects.borrow()[index];
            assert_eq!(
                ring,
                Some(rect.expand(tokens::FOCUS_GAP)),
                "control {index}"
            );
        }
    }

    #[test]
    fn a_key_is_the_controls_by_the_modifiers_held_as_it_was_pressed() {
        let ctx = Context::default();
        let add = |ui: &mut Ui| {
            ui.add(ui::Button::new("Undo"));
        };
        frame(&ctx, vec![], add);
        // No control has the keyboard: every key is free.
        assert!(!takes_key(&ctx, Key::Space, Modifiers::NONE));
        assert!(!takes_key(&ctx, Key::ArrowRight, Modifiers::NONE));
        assert!(frame(&ctx, tab(), add).is_some(), "Undo has the keyboard");
        // Shift and an arrow pressed and let go within one frame: nothing
        // is held when the frame is read, and the arrow is still no bare one.
        frame(
            &ctx,
            vec![
                key(Key::ArrowRight, Modifiers::SHIFT),
                Event::Key {
                    key: Key::ArrowRight,
                    physical_key: None,
                    pressed: false,
                    repeat: false,
                    modifiers: Modifiers::SHIFT,
                },
                Event::ModifiersChanged(Modifiers::NONE),
            ],
            add,
        );
        assert!(!takes_key(&ctx, Key::ArrowRight, Modifiers::SHIFT));
        assert!(takes_key(&ctx, Key::ArrowRight, Modifiers::NONE));
        assert!(takes_key(&ctx, Key::ArrowUp, Modifiers::NONE));
        assert!(takes_key(&ctx, Key::Space, Modifiers::NONE));
        assert!(!takes_key(&ctx, Key::S, Modifiers::NONE));
    }

    #[test]
    fn a_click_or_a_text_field_shows_no_ring_and_a_field_is_one_stop() {
        let ctx = Context::default();
        let at = std::cell::Cell::new(Pos2::ZERO);
        let mut text = "1".to_owned();
        let mut add = |ui: &mut Ui| {
            at.set(ui.add(ui::Button::new("Undo")).rect.center());
            ui::Field::new(&mut text)
                .unit("X")
                .scrub()
                .width(80.0)
                .show(ui);
            ui.add(ui::Button::new("Redo"));
        };
        frame(&ctx, vec![], &mut add);
        let press = |pressed| Event::PointerButton {
            pos: at.get(),
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        assert_eq!(
            frame(
                &ctx,
                vec![Event::PointerMoved(at.get()), press(true)],
                &mut add
            ),
            None
        );
        assert_eq!(frame(&ctx, vec![press(false)], &mut add), None);
        assert!(frame(&ctx, tab(), &mut add).is_some(), "Undo");
        assert_eq!(frame(&ctx, tab(), &mut add), None);
        assert!(ctx.text_edit_focused(), "the text itself, not its box");
        assert!(frame(&ctx, tab(), &mut add).is_some(), "Redo");
    }

    #[test]
    fn a_control_tabbed_to_scrolls_into_view() {
        let ctx = Context::default();
        let last = std::cell::Cell::new(Rect::NOTHING);
        let add = |ui: &mut Ui| {
            ui.spacing_mut().item_spacing.y = 8.0;
            ui::Scroll::vertical("rows")
                .max_height(200.0)
                .show(ui, |ui| {
                    for row in 0..20 {
                        last.set(ui.add(ui::Button::new(format!("Row {row}"))).rect);
                    }
                });
        };
        frame(&ctx, vec![], add);
        assert!(last.get().top() > 300.0, "{:?}", last.get());
        for _ in 0..20 {
            frame(&ctx, tab(), add);
        }
        for _ in 0..60 {
            frame(&ctx, vec![], add);
        }
        assert!(last.get().bottom() <= 200.0, "{:?}", last.get());
        // Scrolling away by hand is not undone.
        frame(
            &ctx,
            vec![
                Event::PointerMoved(Pos2::new(20.0, 100.0)),
                Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: vec2(0.0, 2000.0),
                    phase: egui::TouchPhase::Move,
                    modifiers: Modifiers::NONE,
                    source: egui::MouseWheelSource::Wheel,
                },
            ],
            add,
        );
        for _ in 0..60 {
            frame(&ctx, vec![], add);
        }
        assert!(last.get().top() > 300.0, "{:?}", last.get());
    }
}
