//! The names at the left of a dialog's rows, and the column they share.
//!
//! What follows the names lines up, so their column is as wide as the
//! longest name in the dialog, in whatever language that is. Nothing has to
//! say the names ahead: each row notes how much its own needs, and the
//! column is drawn at what the rows needed in the last pass. A pass that
//! finds it too narrow is laid out again before it is shown.

use egui::{Align2, FontId, Id, Sense, Ui, UiStackInfo, Vec2};

use crate::tokens;

/// The column's width while its names are short, as they are in English.
const LEAST: f32 = 84.0;
/// The most it takes. A longer name goes on in the next line.
const MOST: f32 = 150.0;
/// The least space between a name and the column's end.
const GAP: f32 = 6.0;

// i18n: not shown: the mark a dialog carries for its rows.
const TAG: &str = "row names";

/// One dialog's column.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Column {
    /// The pass `widest` is about.
    pass: u64,
    /// The width drawn in that pass.
    shown: f32,
    /// The most a name of that pass needed.
    widest: f32,
}

/// Marks a dialog, so that the rows in it share a column of their own. Rows
/// outside any dialog keep [`LEAST`].
pub fn names_of(dialog: Id) -> UiStackInfo {
    UiStackInfo::default().with_tag_value(TAG, dialog)
}

/// The column of the dialog `ui` is in, brought to this pass.
fn column(ui: &Ui) -> Option<(Id, Column)> {
    let id = ui
        .stack()
        .iter()
        .find_map(|stack| stack.tags().get_downcast::<Id>(TAG).copied())?
        .with(TAG);
    let pass = ui.ctx().cumulative_pass_nr();
    let column = match ui.data(|data| data.get_temp::<Column>(id)) {
        Some(column) if column.pass == pass => column,
        last => Column {
            pass,
            shown: last.map_or(LEAST, |last| last.widest),
            widest: LEAST,
        },
    };
    Some((id, column))
}

/// How wide the names' column is here, for what lines up with the fields
/// and has no name.
#[must_use]
pub fn names_width(ui: &Ui) -> f32 {
    column(ui).map_or(LEAST, |(_, column)| column.shown)
}

/// The dim name a row starts with, on the middle of the row's first line
/// and as tall as a well of choices.
pub fn row_name(ui: &mut Ui, name: &str) {
    let font = FontId::proportional(12.0);
    let color = tokens::MUTED;
    let whole = ui
        .painter()
        .layout_no_wrap(name.to_owned(), font.clone(), color);
    let needs = (whole.size().x + GAP).ceil().clamp(LEAST, MOST);
    let width = match column(ui) {
        Some((id, mut column)) => {
            column.widest = column.widest.max(needs);
            ui.data_mut(|data| data.insert_temp(id, column));
            if needs > column.shown {
                ui.ctx().request_discard("a longer name in a dialog's rows");
            }
            column.shown
        }
        None => LEAST,
    };
    let galley = if whole.size().x + GAP > width {
        ui.painter()
            .layout(name.to_owned(), font, color, width - GAP)
    } else {
        whole
    };
    let well = tokens::CHOICE_HEIGHT + 2.0 * f32::from(tokens::SEGMENT_PAD);
    let size = Vec2::new(width, well.max(galley.size().y));
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let at = Align2::LEFT_CENTER.anchor_size(rect.left_center(), galley.size());
    ui.painter().galley(at.min, galley, color);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Pos2, Rect, UiBuilder};

    /// Where the field after each name starts and how tall its row is, in a
    /// dialog that shows `names`, once drawn.
    fn rows(ctx: &egui::Context, dialog: &str, names: &[&str]) -> Vec<Rect> {
        let mut fields = Vec::new();
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(600.0, 400.0))),
                ..Default::default()
            },
            |ui| {
                // A pass that is thrown away was not drawn.
                fields.clear();
                let marked = UiBuilder::new().ui_stack_info(names_of(Id::unique(dialog)));
                ui.scope_builder(marked, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::ZERO;
                    for name in names {
                        ui.horizontal(|ui| {
                            row_name(ui, name);
                            let (field, _) =
                                ui.allocate_exact_size(Vec2::new(50.0, 20.0), Sense::hover());
                            fields.push(Rect::from_min_max(
                                Pos2::new(field.left(), ui.min_rect().top()),
                                Pos2::new(field.right(), ui.min_rect().bottom()),
                            ));
                        });
                    }
                    ui.horizontal(|ui| {
                        ui.add_space(names_width(ui));
                        fields.push(ui.allocate_exact_size(Vec2::splat(9.0), Sense::hover()).0);
                    });
                });
            },
        );
        output.textures_delta.clear();
        fields
    }

    #[test]
    fn the_fields_line_up_after_the_longest_name_from_the_first_frame() {
        let ctx = egui::Context::default();
        let lefts =
            |fields: &[Rect]| -> Vec<f32> { fields.iter().map(|field| field.left()).collect() };
        let short = rows(&ctx, "a", &["Key", "Model"]);
        assert_eq!(short.len(), 3);
        let start = short[0].left();
        assert_eq!(lefts(&short), [start; 3]);

        // The long name is last, so the first pass cannot know of it.
        let long = rows(&ctx, "b", &["Key", "Wiedergabequalität"]);
        let wide = long[0].left();
        assert_eq!(lefts(&long), [wide; 3]);
        assert!(wide > start + 10.0 && wide < start - LEAST + MOST, "{wide}");
        // Another dialog keeps a column of its own.
        assert_eq!(lefts(&rows(&ctx, "a", &["Key"])), [start; 2]);
        // Back in short words, the column is back as well.
        rows(&ctx, "b", &["Key", "Model"]);
        assert_eq!(lefts(&rows(&ctx, "b", &["Key", "Model"])), [start; 3]);
    }

    #[test]
    fn a_name_too_long_for_any_column_goes_on_below() {
        let ctx = egui::Context::default();
        let start = rows(&ctx, "a", &["Key"])[0].left();
        let name = "What happens to the playback when the playhead is moved";
        let fields = rows(&ctx, "b", &["Key", name, "Model"]);
        assert_eq!(fields[1].left(), start - LEAST + MOST);
        assert!(fields[1].height() > fields[0].height() + 8.0, "{fields:?}");
        assert!(fields[2].top() >= fields[1].bottom(), "{fields:?}");
    }
}
