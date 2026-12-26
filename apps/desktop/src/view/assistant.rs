//! The assistant panel: the conversation, each tool call as a step, the
//! command box, and Stop. It takes the inspector's place while open.

use egui::{
    Align, Color32, FontId, Frame, Key, Label, Layout, Margin, Rect, RichText, TextEdit, Ui, Vec2,
};

use cutlass_i18n::t;

use crate::assistant::{Assistant, Entry};
use crate::shell::Shell;
use crate::{tokens, ui};

const FAILED: Color32 = Color32::from_rgb(0xff, 0x7a, 0x70);
const DONE: Color32 = tokens::ACCENT;

/// What the box says before anything is typed.
pub fn hint() -> &'static str {
    t!("assistant-hint")
}

/// How a step stands, which its mark shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepState {
    Running,
    Failed,
    Done,
}

/// The mark before a step, drawn in `rect`: three dots while it runs, a
/// cross when it failed, a check when it is done. It is drawn and not
/// written, as the window's fonts have no check or cross and a glyph they
/// lack shows as an empty box.
fn step_mark(state: StepState, rect: Rect, colour: Color32) -> Vec<egui::Shape> {
    let side = rect.width().min(rect.height());
    let square = Rect::from_center_size(rect.center(), Vec2::splat(side));
    let at = |x: f32, y: f32| square.min + Vec2::new(x * side, y * side);
    let stroke = egui::Stroke::new((side * 0.16).max(1.2), colour);
    match state {
        StepState::Running => [0.2, 0.5, 0.8]
            .into_iter()
            .map(|x| egui::Shape::circle_filled(at(x, 0.5), side * 0.09, colour))
            .collect(),
        StepState::Failed => vec![
            egui::Shape::line_segment([at(0.22, 0.22), at(0.78, 0.78)], stroke),
            egui::Shape::line_segment([at(0.78, 0.22), at(0.22, 0.78)], stroke),
        ],
        StepState::Done => vec![egui::Shape::line(
            vec![at(0.14, 0.54), at(0.4, 0.78), at(0.86, 0.24)],
            stroke,
        )],
    }
}

/// The button that takes the assistant's last turn back.
pub fn undo_turn() -> &'static str {
    t!("assistant-undo-turn")
}

/// The panel in `rect`.
pub fn panel(shell: &mut Shell, ui: &mut Ui, assistant: &mut Assistant, rect: Rect) {
    let inner = rect.shrink(12.0);
    let mut column = ui.new_child(egui::UiBuilder::new().max_rect(inner));
    let ui = &mut column;
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(t!("assistant-title"))
                .size(14.0)
                .strong()
                .color(tokens::TEXT),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add(ui::Button::icon("close"))
                .on_hover_text(t!("assistant-close"))
                .clicked()
            {
                assistant.open = false;
            }
            if ui
                .add_enabled(
                    !assistant.entries.is_empty(),
                    ui::Button::new(t!("assistant-new-chat")).text_size(12.0),
                )
                .clicked()
            {
                assistant.clear();
            }
        });
    });
    // The model the next turn runs on, as the turn itself chooses it.
    let source = crate::assistant::model_source(shell.settings());
    ui.label(RichText::new(source).size(11.0).color(tokens::MUTED));
    ui.add_space(8.0);

    let can_undo_turn = assistant.can_undo_turn(shell);
    let box_height = if can_undo_turn { 92.0 + 30.0 } else { 92.0 };
    let list_height = (ui.available_height() - box_height).max(60.0);
    ui::Scroll::vertical("assistant-entries")
        .max_height(list_height)
        .auto_shrink([false, false])
        .stick_to_bottom(true)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if assistant.entries.is_empty() {
                ui.label(
                    RichText::new(t!("assistant-intro"))
                        .size(12.0)
                        .color(tokens::MUTED),
                );
            }
            let mut decided = None;
            for (index, entry) in assistant.entries.iter().enumerate() {
                if let Some(allow) = entry_row(ui, index, entry) {
                    decided = Some(allow);
                }
                ui.add_space(6.0);
            }
            if let Some(allow) = decided {
                assistant.decide(shell, allow);
            }
            if assistant.busy() && !assistant.asking() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        RichText::new(t!("assistant-working"))
                            .size(12.0)
                            .color(tokens::MUTED),
                    );
                });
            }
        });
    ui.add_space(6.0);
    if can_undo_turn {
        ui.horizontal(|ui| {
            if ui
                .add(ui::Button::new(undo_turn()).text_size(12.0))
                .on_hover_text(t!("assistant-undo-turn-tip"))
                .clicked()
            {
                assistant.undo_turn(shell);
            }
        });
        ui.add_space(6.0);
    }
    command_box(shell, ui, assistant);
}

/// One line of the conversation; an open question's answer, when clicked.
fn entry_row(ui: &mut Ui, index: usize, entry: &Entry) -> Option<bool> {
    let mut decided = None;
    match entry {
        Entry::Ask { question, allowed } => {
            ui::Surface::outline(DONE).show(ui, |ui| {
                ui.set_width(ui.available_width());
                words(ui, RichText::new(question).size(13.0).color(tokens::TEXT));
                ui.add_space(4.0);
                match allowed {
                    None => {
                        ui.horizontal(|ui| {
                            if ui
                                .add(ui::Button::new(t!("assistant-allow")).text_size(12.0))
                                .clicked()
                            {
                                decided = Some(true);
                            }
                            if ui
                                .add(ui::Button::new(t!("assistant-deny")).text_size(12.0))
                                .clicked()
                            {
                                decided = Some(false);
                            }
                        });
                    }
                    Some(true) => {
                        ui.label(
                            RichText::new(t!("assistant-allowed"))
                                .size(11.0)
                                .color(DONE),
                        );
                    }
                    Some(false) => {
                        ui.label(
                            RichText::new(t!("assistant-not-allowed"))
                                .size(11.0)
                                .color(FAILED),
                        );
                    }
                }
            });
        }
        Entry::Asked(text) => {
            ui.with_layout(Layout::top_down(Align::Max), |ui| {
                ui::Surface::raised()
                    .padding(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.set_max_width(ui.available_width() * 0.85);
                        words(ui, RichText::new(text).size(13.0).color(tokens::TEXT));
                    });
            });
        }
        Entry::Said(text) => {
            super::markdown::answer(ui, text, ui.scope_id().with(("assistant-answer", index)));
        }
        Entry::Notice(text) => {
            words(
                ui,
                RichText::new(text)
                    .size(12.0)
                    .italics()
                    .color(tokens::MUTED),
            );
        }
        Entry::Step {
            tool,
            input,
            result,
            failed,
        } => {
            let (state, colour) = match (result, failed) {
                (None, _) => (StepState::Running, tokens::MUTED),
                (Some(_), true) => (StepState::Failed, FAILED),
                (Some(_), false) => (StepState::Done, DONE),
            };
            let title = format!("{tool} {}", short(input, 40));
            // The step's mark takes the place of the header's arrow; a
            // click on the row still opens what was sent and what came
            // back.
            egui::CollapsingHeader::new(RichText::new(title).size(12.0).color(colour))
                .id_salt(("assistant-step", index))
                .default_open(false)
                .icon(move |ui, _openness, response| {
                    let rect = response.rect;
                    crate::direction::upright(ui.painter(), rect, |painter| {
                        painter.extend(step_mark(state, rect, colour));
                    });
                })
                .show(ui, |ui| {
                    if !input.is_empty() {
                        words(
                            ui,
                            RichText::new(short(input, 600))
                                .font(FontId::monospace(11.0))
                                .color(tokens::MUTED),
                        );
                    }
                    if let Some(result) = result {
                        words(
                            ui,
                            RichText::new(short(result, 1200))
                                .font(FontId::monospace(11.0))
                                .color(if *failed { FAILED } else { tokens::TEXT }),
                        );
                    }
                });
        }
    }
    decided
}

/// Words of the conversation. They can be selected and copied, though the
/// rest of the window's labels cannot.
fn words(ui: &mut Ui, text: RichText) {
    crate::direction::island_here(ui, |ui| ui.add(Label::new(text).selectable(true)));
}

fn command_box(shell: &Shell, ui: &mut Ui, assistant: &mut Assistant) {
    ui::Surface::raised()
        .stroke(tokens::LANE_LINE)
        .padding(8)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let letters = crate::direction::Letters {
                lines: true,
                ..crate::direction::Letters::body(ui, tokens::TEXT)
            };
            let response = crate::direction::edit(ui, &mut assistant.draft, &letters, |draft| {
                TextEdit::multiline(draft)
                    .id_salt("assistant-box")
                    .hint_text(hint())
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .frame(Frame::NONE)
            });
            crate::widgets::named_text(&response, t!("assistant-message"), &assistant.draft);
            // Enter sends; Shift+Enter starts a new line.
            let enter = response.has_focus()
                && ui.input(|input| input.key_pressed(Key::Enter) && !input.modifiers.shift);
            if enter {
                let trimmed = assistant.draft.trim_end_matches('\n').to_owned();
                assistant.draft = trimmed;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if assistant.busy() {
                    if ui
                        .add(
                            ui::Button::new(t!("assistant-stop"))
                                .text_size(12.0)
                                .min_size(Vec2::new(56.0, 24.0)),
                        )
                        .clicked()
                    {
                        assistant.stop();
                    }
                } else {
                    let ready = !assistant.draft.trim().is_empty() && shell.draft().is_some();
                    let send = ui
                        .add_enabled(
                            ready,
                            ui::Button::primary(t!("assistant-send"))
                                .text_size(12.0)
                                .min_size(Vec2::new(56.0, 24.0)),
                        )
                        .clicked();
                    if (send || enter) && ready {
                        let notes = shell.assistant_notes();
                        let seen = shell.assistant_view();
                        assistant.send(shell.settings(), &notes, &seen);
                        response.request_focus();
                    }
                }
            });
        });
}

/// `text` on one line, cut to `most` characters.
fn short(text: &str, most: usize) -> String {
    let line = text.replace('\n', " ");
    if line.chars().count() <= most {
        return line;
    }
    let cut: String = line.chars().take(most).collect();
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    use egui::{
        Color32, Context, Event, Modifiers, OutputCommand, Pos2, RawInput, Rect, Shape, Vec2, pos2,
        vec2,
    };

    use super::{StepState, entry_row, step_mark};
    use crate::assistant::Entry;

    #[test]
    fn a_step_mark_is_drawn_inside_its_box_and_each_state_has_its_own() {
        // A box wider than tall: the mark keeps to a square in its middle.
        let rect = Rect::from_min_size(pos2(10.0, 20.0), vec2(18.0, 12.0));
        let colour = Color32::from_rgb(1, 2, 3);
        let running = step_mark(StepState::Running, rect, colour);
        let failed = step_mark(StepState::Failed, rect, colour);
        let done = step_mark(StepState::Done, rect, colour);
        // Three dots, a cross of two strokes, and a check of one.
        assert_eq!(running.len(), 3);
        assert!(
            running
                .iter()
                .all(|shape| matches!(shape, Shape::Circle(_)))
        );
        assert_eq!(failed.len(), 2);
        assert!(
            failed
                .iter()
                .all(|shape| matches!(shape, Shape::LineSegment { .. }))
        );
        assert_eq!(done.len(), 1);
        let Shape::Path(check) = &done[0] else {
            panic!("the check is one line: {:?}", done[0]);
        };
        assert_eq!(check.points.len(), 3);
        assert!(!check.closed);
        // The check's corner is its lowest point, right of its start.
        assert!(check.points[1].y > check.points[0].y && check.points[1].y > check.points[2].y);
        assert!(check.points[0].x < check.points[1].x && check.points[1].x < check.points[2].x);
        for shape in running.iter().chain(&failed).chain(&done) {
            let bounds = shape.visual_bounding_rect();
            assert!(rect.contains_rect(bounds), "{bounds:?} is outside {rect:?}");
            assert!(bounds.width() > 0.0 && bounds.height() > 0.0);
        }
    }

    #[test]
    fn the_windows_fonts_have_no_check_or_cross_to_write() {
        // Why the marks are drawn: written, each of these is an empty box.
        let ctx = Context::default();
        let mut output = ctx.run_ui(RawInput::default(), |_| {});
        output.textures_delta.clear();
        let font = egui::FontId::proportional(12.0);
        for glyph in ['✓', '✕', '✔', '✖'] {
            assert!(
                !ctx.fonts_mut(|fonts| fonts.has_glyph(&font, glyph)),
                "{glyph} can be written now; the mark could be a glyph again"
            );
        }
    }

    /// What one frame of `entries` copies after `events`, and where the
    /// first entry was drawn.
    fn frame(ctx: &Context, entries: &[Entry], events: Vec<Event>) -> (Vec<String>, Rect) {
        let mut first = Rect::NOTHING;
        let mut output = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0))),
                events,
                ..Default::default()
            },
            |ui| {
                // The window turns selection off; the chat turns it back on.
                ui.style_mut().interaction.selectable_labels = false;
                for (index, entry) in entries.iter().enumerate() {
                    let top = ui.cursor().min;
                    let _ = entry_row(ui, index, entry);
                    if index == 0 {
                        first = Rect::from_min_max(top, ui.min_rect().max);
                    }
                }
            },
        );
        output.textures_delta.clear();
        let copied = output
            .platform_output
            .commands
            .into_iter()
            .filter_map(|command| match command {
                OutputCommand::CopyText(text) => Some(text),
                _ => None,
            })
            .collect();
        (copied, first)
    }

    fn press(pos: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Modifiers::default(),
        }
    }

    #[test]
    fn an_answer_can_be_selected_and_copied() {
        let ctx = Context::default();
        let entries = [
            Entry::Said("The playhead is at 1.5 s.".to_owned()),
            Entry::Asked("thanks".to_owned()),
        ];
        let (_, said) = frame(&ctx, &entries, Vec::new());
        let start = Pos2::new(said.left() + 1.0, said.center().y);
        let end = Pos2::new(said.right() - 1.0, said.center().y);
        let (copied, _) = frame(&ctx, &entries, vec![Event::PointerMoved(start)]);
        assert!(copied.is_empty());
        let _ = frame(&ctx, &entries, vec![press(start, true)]);
        let _ = frame(&ctx, &entries, vec![Event::PointerMoved(end)]);
        let _ = frame(&ctx, &entries, vec![press(end, false)]);
        let (copied, _) = frame(&ctx, &entries, vec![Event::Copy]);
        assert_eq!(copied, ["The playhead is at 1.5 s."]);
    }

    #[test]
    fn copying_with_nothing_selected_copies_nothing() {
        let ctx = Context::default();
        let entries = [Entry::Said("Done.".to_owned())];
        let _ = frame(&ctx, &entries, Vec::new());
        let (copied, _) = frame(&ctx, &entries, vec![Event::Copy]);
        assert!(copied.is_empty(), "{copied:?}");
    }
}
