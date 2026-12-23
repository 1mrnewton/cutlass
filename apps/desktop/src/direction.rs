//! Text that runs right to left, in the window's own words.
//!
//! egui shapes Arabic and Hebrew letters well but sets the words of a row
//! down from left to right, as they are typed. A clip, a file or a project
//! can have an Arabic name in an English window, so this is always on: as a
//! frame is handed over, each text with such a letter is changed for a copy
//! whose words stand in the order they are read. Any other text is let
//! through untouched, and egui's own galleys, which it shares, are never
//! changed.
//!
//! A text being typed needs more, for egui puts the caret where the letters
//! stood before. [`edit`] shows a text field with the caret, the selection
//! and clicks at the letter seen. The caret still steps in the order typed.

use std::collections::HashMap;
use std::sync::Arc;

use egui::epaint::ClippedShape;
use egui::text::{CCursor, CCursorRange, CharIndex, Galley, LayoutJob};
use egui::{
    Align, Color32, Context, FontId, FullOutput, LayerId, Rect, Response, Shape, Stroke,
    TextBuffer, TextEdit, Ui, Vec2, pos2, vec2,
};

use cutlass_text::has_right_to_left;

mod order;

use order::Use;

/// How many frames an ordered text is kept after it was last drawn. Each
/// window hands over its own frames, a menu's between those of the main one.
const KEPT: u64 = 16;

/// An ordered text: the job it came from, which a galley and its copies
/// share, the way it runs, what it is for and the pixels it is laid out for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    job: usize,
    base: Option<u8>,
    purpose: Use,
    pixels: u32,
}

struct Entry {
    /// Held, so that nothing else can come to have the job's address.
    source: Arc<Galley>,
    ordered: Arc<Galley>,
    used: u64,
}

/// Orders each frame's text. Its state is what it ordered lately.
#[derive(Default)]
pub struct Direction {
    kept: HashMap<Key, Entry>,
    /// The jobs of the ordered texts, not to be ordered again.
    done: HashMap<usize, Key>,
    frame: u64,
    /// Texts met too late to be laid out, with the next pass to do it.
    late: Vec<Arc<Galley>>,
    /// The shapes looked through while the pass was on, and whether any was
    /// a text to order.
    seen: (usize, bool),
}

/// Have `ctx` order its text from here on. Asking again does nothing.
pub fn install(ctx: &Context) {
    if ctx.plugin_opt::<Direction>().is_none() {
        ctx.add_plugin(Direction::default());
    }
}

/// The way every paragraph with such a letter runs: right to left in a
/// window that does, else as its own first letter says.
fn base() -> Option<u8> {
    cutlass_i18n::current().rtl().then_some(1)
}

fn job(galley: &Galley) -> usize {
    Arc::as_ptr(&galley.job) as usize
}

impl Direction {
    fn wants(&self, galley: &Galley) -> bool {
        has_right_to_left(&galley.job.text) && !self.done.contains_key(&job(galley))
    }

    fn key(galley: &Galley, purpose: Use) -> Key {
        Key {
            job: job(galley),
            base: base(),
            purpose,
            pixels: galley.pixels_per_point.to_bits(),
        }
    }

    /// The ordered copy of `source`, laid out now if there is none. This is
    /// for while a pass is on: letters new to it are then drawn with it.
    fn order(&mut self, ctx: &Context, source: &Arc<Galley>, purpose: Use) -> Arc<Galley> {
        let key = Self::key(source, purpose);
        let frame = self.frame;
        if let Some(entry) = self.kept.get_mut(&key) {
            entry.used = frame;
            return entry.ordered.clone();
        }
        let ordered = ctx
            .fonts_mut(|fonts| {
                order::ordered(source, key.base, purpose, &mut |job| fonts.layout_job(job))
            })
            .map_or_else(|| source.clone(), Arc::new);
        self.done.insert(job(&ordered), key);
        self.kept.insert(
            key,
            Entry {
                source: source.clone(),
                ordered: ordered.clone(),
                used: frame,
            },
        );
        ordered
    }

    /// Order a shape's text, if it was laid out in time.
    fn swap(&mut self, shape: &mut Shape) {
        match shape {
            Shape::Text(text) if self.wants(&text.galley) => {
                let key = Self::key(&text.galley, Use::Shown);
                let Some(entry) = self.kept.get_mut(&key) else {
                    self.late.push(text.galley.clone());
                    return;
                };
                entry.used = self.frame;
                text.galley = if Arc::ptr_eq(&entry.source, &text.galley) {
                    entry.ordered.clone()
                } else {
                    selected(&entry.source, &entry.ordered, &text.galley)
                };
            }
            Shape::Vec(shapes) => shapes.iter_mut().for_each(|shape| self.swap(shape)),
            _ => {}
        }
    }

    fn collect(&self, shape: &Shape, found: &mut Vec<Arc<Galley>>) {
        match shape {
            Shape::Text(text) if self.wants(&text.galley) => found.push(text.galley.clone()),
            Shape::Vec(shapes) => shapes.iter().for_each(|shape| self.collect(shape, found)),
            _ => {}
        }
    }

    /// Let go of what has not been drawn for a while.
    fn drop_unused(&mut self) {
        let frame = self.frame;
        let before = self.kept.len();
        self.kept.retain(|_, entry| frame - entry.used <= KEPT);
        if self.kept.len() != before {
            let kept = &self.kept;
            self.done.retain(|_, key| kept.contains_key(key));
        }
    }
}

impl egui::Plugin for Direction {
    fn debug_name(&self) -> &'static str {
        "direction"
    }

    /// Lay out what the pass drew, while its fonts can still be added to.
    fn on_end_pass(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let mut layers: Vec<LayerId> = ctx.memory(|memory| memory.layer_ids().collect());
        if !layers.contains(&LayerId::background()) {
            layers.push(LayerId::background());
        }
        let mut found = std::mem::take(&mut self.late);
        let shapes = ctx.graphics(|graphics| {
            let lists = layers.iter().filter_map(|layer| graphics.get(*layer));
            lists
                .map(|list| {
                    let entries = list.all_entries();
                    let count = entries.len();
                    entries.for_each(|entry| self.collect(&entry.shape, &mut found));
                    count
                })
                .sum()
        });
        self.seen = (shapes, !found.is_empty());
        for galley in found {
            let _ = self.order(&ctx, &galley, Use::Shown);
        }
    }

    fn output_hook(&mut self, ctx: &Context, output: &mut FullOutput) {
        self.frame += 1;
        self.drop_unused();
        let (shapes, found) = std::mem::take(&mut self.seen);
        if !found && shapes == output.shapes.len() {
            return;
        }
        for ClippedShape { shape, .. } in &mut output.shapes {
            self.swap(shape);
        }
        if !self.late.is_empty() {
            // Drawn by the pass that follows, before anyone sees this one, or
            // by the next frame when this one has no pass left.
            ctx.request_repaint();
            let reasons = &mut output.platform_output.request_discard_reasons;
            // i18n: not shown: why egui does the frame again, for its debug view.
            reasons.push(egui::RepaintCause::new_reason("text to put in order"));
        }
    }
}

/// `ordered` with the selection that `drawn`, a copy of `source`, was given:
/// egui adds it to the mesh of each row, behind the letters. It stands where
/// egui has it, in the order typed.
fn selected(source: &Galley, ordered: &Arc<Galley>, drawn: &Galley) -> Arc<Galley> {
    let mut with = Galley::clone(ordered);
    for ((row, source), drawn) in with.rows.iter_mut().zip(&source.rows).zip(&drawn.rows) {
        let had = source.row.visuals.mesh.vertices.len();
        let Some(added) = drawn.row.visuals.mesh.vertices.get(had..) else {
            continue;
        };
        let [first, _, _, last] = added else { continue };
        let moved = source.pos.x - row.pos.x;
        let behind = Rect::from_two_pos(first.pos, last.pos).translate(vec2(moved, 0.0));
        let color = first.color;
        let visuals = &mut Arc::make_mut(&mut row.row).visuals;
        let indices = visuals.mesh.indices.len();
        visuals.mesh.add_colored_rect(behind, color);
        if let Some(letters) = visuals.mesh.indices.get_mut(visuals.glyph_index_start..) {
            letters.rotate_right(letters.len().min(6));
        }
        debug_assert_eq!(visuals.mesh.indices.len(), indices + 6);
        visuals.mesh_bounds |= behind;
    }
    order::measure(&mut with);
    Arc::new(with)
}

/// How a text field's letters are drawn.
#[derive(Clone, Debug)]
pub struct Letters {
    pub font: FontId,
    pub ink: Color32,
    /// Whether the field takes several lines.
    pub lines: bool,
    /// Whether dots stand for them.
    pub hidden: bool,
}

impl Letters {
    /// One line of a field that is given no font.
    #[must_use]
    pub fn body(ui: &Ui, ink: Color32) -> Self {
        Self {
            font: egui::TextStyle::Body.resolve(ui.style()),
            ink,
            lines: false,
            hidden: false,
        }
    }
}

/// What a field showed last, so the caret stays lit while it moves.
#[derive(Clone, Copy)]
struct Caret {
    range: CCursorRange,
    since: f64,
}

/// Show the text field that `field` builds for `text`, with the caret and
/// clicks at the letters as they are seen when the text has a letter that
/// runs right to left. `letters` are what the field is built with.
pub fn edit(
    ui: &mut Ui,
    text: &mut String,
    letters: &Letters,
    field: impl for<'t> FnOnce(&'t mut String) -> TextEdit<'t>,
) -> Response {
    if letters.hidden || !has_right_to_left(text) {
        return ui.add(field(text));
    }
    install(ui.ctx());
    let line = ui.fonts_mut(|fonts| fonts.row_height(&letters.font));
    let height = line + ui.spacing().extra_text_line_spacing;
    let mut layouter = |ui: &Ui, text: &dyn TextBuffer, width: f32| {
        let (font, text) = (letters.font.clone(), text.as_str().to_owned());
        // As egui lays out a field's text itself.
        let mut job = if letters.lines {
            LayoutJob::simple(text, font, letters.ink, width)
        } else {
            LayoutJob::simple_singleline(text, font, letters.ink)
        };
        job.halign = Align::LEFT;
        job.keep_trailing_whitespace = true;
        for section in &mut job.sections {
            section.format.line_height = Some(height);
        }
        let galley = ui.fonts_mut(|fonts| fonts.layout_job(job));
        if !has_right_to_left(galley.text()) {
            return galley;
        }
        let ctx = ui.ctx();
        ctx.with_plugin(|direction: &mut Direction| direction.order(ctx, &galley, Use::Edited))
            .unwrap_or(galley)
    };
    // egui's own caret and selection are left out, and drawn below.
    let behind = ui.painter().add(Shape::Noop);
    let shown = ui.visuals().clone();
    let hidden = ui.visuals_mut();
    hidden.selection.bg_fill = Color32::TRANSPARENT;
    hidden.selection.stroke.color = letters.ink;
    hidden.text_cursor.stroke = Stroke::NONE;
    let mut output = field(text).layouter(&mut layouter).show(ui);
    *ui.visuals_mut() = shown;

    let response = output.response.response.clone();
    let galley = output.galley.clone();
    let kept = response.id.with("right to left caret");
    let had: Option<Caret> = ui.data(|data| data.get_temp(kept));
    let mut moved = false;
    if let Some(pointer) = response.interact_pointer_pos() {
        let at = cursor_at(&galley, pointer - output.galley_pos);
        let dragged = ui.is_being_dragged(response.id);
        moved = output
            .state
            .cursor
            .pointer_interaction(ui, &response, at, &galley, dragged);
    } else if letters.lines
        && response.has_focus()
        && let Some(range) = had.and_then(|had| stepped(ui, &galley, had.range))
    {
        output.state.cursor.set_char_range(Some(range));
        moved = true;
    }
    if moved {
        output.state.clone().store(ui.ctx(), response.id);
    }

    let range = output.state.cursor.range(&galley);
    let Some(range) = range.filter(|_| response.has_focus()) else {
        ui.data_mut(|data| data.remove::<Caret>(kept));
        return response;
    };
    let now = ui.input(|input| input.time);
    let since = match had {
        Some(had) if had.range == range && !response.changed() && !moved => had.since,
        _ => now,
    };
    ui.data_mut(|data| data.insert_temp(kept, Caret { range, since }));
    let painter = ui.painter_at(output.text_clip_rect.expand(1.0));
    let offset = output.galley_pos.to_vec2();
    let marked = selection(&galley, &range)
        .into_iter()
        .map(|rect| Shape::rect_filled(rect.translate(offset), 0.0, ui.visuals().selection.bg_fill))
        .collect();
    painter.set(behind, Shape::Vec(marked));
    if ui.input(|input| input.focused) {
        let mut caret = galley.pos_from_cursor(range.primary).translate(offset);
        caret.max.y = caret.max.y.max(caret.min.y + line);
        let lit = now - since;
        egui::text_selection::visuals::paint_text_cursor(ui, &painter, caret.expand(1.5), lit);
    }
    response
}

/// The caret after an arrow up or down pressed this frame, from where it was
/// seen before; `None` for any other key, and off the first and last row,
/// where egui has its own way.
fn stepped(ui: &Ui, galley: &Galley, from: CCursorRange) -> Option<CCursorRange> {
    let (up, modifiers) = ui.input(|input| {
        input.events.iter().rev().find_map(|event| match event {
            egui::Event::Key {
                key: key @ (egui::Key::ArrowUp | egui::Key::ArrowDown),
                pressed: true,
                modifiers,
                ..
            } => Some((*key == egui::Key::ArrowUp, *modifiers)),
            _ => None,
        })
    })?;
    if modifiers.command || modifiers.alt || modifiers.ctrl {
        return None;
    }
    let row = galley.layout_from_cursor(from.primary).row;
    let row = if up { row.checked_sub(1)? } else { row + 1 };
    let to = galley.rows.get(row)?;
    let x = galley.pos_from_cursor(from.primary).center().x;
    let y = to.rect_without_leading_space().center().y;
    let primary = cursor_at(galley, vec2(x, y));
    Some(CCursorRange {
        primary,
        secondary: if modifiers.shift {
            from.secondary
        } else {
            primary
        },
        h_pos: None,
    })
}

/// The place in the text nearest to `at` in an ordered text's galley: on
/// the side of a letter that was pointed to, whichever way it runs.
fn cursor_at(galley: &Galley, at: Vec2) -> CCursor {
    let mut start = 0;
    let mut nearest = (f32::INFINITY, CCursor::default());
    for row in &galley.rows {
        let (top, bottom) = (row.min_y(), row.max_y());
        let off = (top - at.y).max(at.y - bottom).max(0.0);
        if off < nearest.0 {
            let column = column_at(row, at.x - row.pos.x);
            nearest = (
                off,
                CCursor {
                    index: CharIndex(start + column),
                    // The end of one row is the start of the next.
                    prefer_next_row: column == 0,
                },
            );
        }
        start += row.char_count_including_newline().0;
    }
    nearest.1
}

fn column_at(row: &egui::epaint::text::Row, x: f32) -> usize {
    let mut nearest = (f32::INFINITY, 0);
    for (index, glyph) in row.glyphs.iter().enumerate() {
        let (start, end) = (glyph.pos.x, glyph.pos.x + glyph.advance_width);
        if start == end {
            continue;
        }
        let off = (start.min(end) - x).max(x - start.max(end)).max(0.0);
        if off < nearest.0 {
            let before = (x - start).abs() <= (x - end).abs();
            // Past a letter's marks, which have no width of their own.
            let marks = row.glyphs[index + 1..]
                .iter()
                .take_while(|glyph| glyph.advance_width == 0.0);
            let after = index + 1 + marks.count();
            nearest = (off, if before { index } else { after });
        }
    }
    nearest.1
}

/// What of an ordered text's galley is selected: a box for each stretch of
/// letters that stand together.
fn selection(galley: &Galley, range: &CCursorRange) -> Vec<Rect> {
    let chosen = range.as_sorted_char_range();
    let mut boxes: Vec<Rect> = Vec::new();
    let mut start = 0;
    for row in &galley.rows {
        let place = |x: f32| x + row.pos.x;
        let first = boxes.len();
        let end = start + row.glyphs.len();
        let mut add = |from: f32, to: f32| {
            let (left, right) = (place(from.min(to)), place(from.max(to)));
            let letter = Rect::from_min_max(pos2(left, row.min_y()), pos2(right, row.max_y()));
            match boxes[first..].last_mut() {
                Some(last) if touches(last, &letter) => *last |= letter,
                _ => boxes.push(letter),
            }
        };
        for (index, glyph) in row.glyphs.iter().enumerate() {
            if chosen.contains(&CharIndex(start + index)) && glyph.advance_width != 0.0 {
                add(glyph.pos.x, glyph.pos.x + glyph.advance_width);
            }
        }
        if row.ends_with_newline && chosen.contains(&CharIndex(end)) {
            // The new line, after the last letter.
            let back = row
                .glyphs
                .last()
                .is_some_and(|last| last.advance_width < 0.0);
            let width = row.size.y * if back { -0.5 } else { 0.5 };
            add(row.size.x, row.size.x + width);
        }
        start += row.char_count_including_newline().0;
    }
    boxes
}

fn touches(one: &Rect, other: &Rect) -> bool {
    one.left() <= other.right() + 0.1 && other.left() <= one.right() + 0.1
}

#[cfg(test)]
mod tests;
