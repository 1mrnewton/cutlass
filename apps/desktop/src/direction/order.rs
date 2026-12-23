//! Puts the words of a laid out text in the order they are read.
//!
//! egui breaks a text into rows and shapes each word well, but sets the
//! words of a row down in the order they are typed. Here each row is laid
//! out again with its words in the order they are seen, by egui itself, so
//! letters, gaps and places are its own. The rows stay as they were broken.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Weak};

use cutlass_text::{is_attached, is_right_to_left, line_orders, mirrored};
use egui::epaint::text::{Glyph, PlacedRow, Row};
use egui::text::{ByteIndex, Galley, LayoutJob, LayoutSection, TextWrapping};
use egui::{Align, Rect, emath::GuiRounding as _};

/// What the ordered text is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Use {
    /// To be drawn.
    Shown,
    /// To be typed in: each row then lists one glyph for each character, in
    /// the order typed. A glyph's place is the caret's before its character
    /// and its advance is how far the caret then goes, to the left in a word
    /// that runs that way.
    Edited,
}

/// The fonts of the window, as far as they are needed here.
pub(super) type Layouter<'f> = &'f mut dyn FnMut(LayoutJob) -> Arc<Galley>;

/// The rows of the texts that are kept. A letter typed changes a row or two,
/// so the text it makes takes the rest from the text before it. All of them
/// are of one state of the window's fonts.
#[derive(Default)]
pub(super) struct Rows(HashMap<RowKey, KnownRow>);

/// All that a row's looks depend on.
#[derive(PartialEq, Hash)]
struct RowKey {
    /// What egui is given for it.
    job: LayoutJob,
    /// For [`Use::Edited`], its characters in the order typed, and in the
    /// order seen the place of each among them with its level.
    typed: Option<(Vec<char>, Vec<(usize, u8)>)>,
}

// A job with a number that is not one equals nothing: its row is made anew.
impl Eq for RowKey {}

struct KnownRow {
    /// The texts with this row hold it.
    row: Weak<Row>,
    extent: Extent,
}

/// How far a row reaches, as egui laid it out.
#[derive(Clone, Copy)]
struct Extent {
    width: f32,
    /// See [`visible`].
    shown: (f32, f32),
}

impl Rows {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    /// Forget them all: the fonts are others now, or in other places.
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    /// Forget those that no text has any more.
    pub(super) fn drop_unused(&mut self) {
        self.0.retain(|_, known| known.row.strong_count() > 0);
    }

    fn get(&self, key: &RowKey) -> Option<(Arc<Row>, Extent)> {
        let known = self.0.get(key)?;
        Some((known.row.upgrade()?, known.extent))
    }
}

/// One row's worth of characters that egui shapes on their own.
#[derive(Debug, PartialEq)]
struct Piece {
    /// The characters by their place in the paragraph, as they are handed to
    /// egui: a word in the order typed, anything else as it is seen.
    characters: Vec<usize>,
    text: String,
    section: usize,
    /// A word that runs right to left; egui turns it round itself.
    word: bool,
    /// Whether nothing may join it: its face could shape it with a word.
    alone: bool,
}

/// A paragraph of a text: its characters and the section each is in.
struct Paragraph {
    characters: Vec<char>,
    sections: Vec<usize>,
}

/// `source` with each row's words in the order they are read, or `None`
/// when its rows cannot be matched with its text. `base` is the way every
/// paragraph runs, 0 left to right and 1 right to left; `None` lets each
/// one's first letter say. `source` itself is left as it is. A row that is in
/// `known` is taken from there, and any other is added.
pub(super) fn ordered(
    source: &Galley,
    base: Option<u8>,
    purpose: Use,
    known: &mut Rows,
    layout: Layouter<'_>,
) -> Option<Galley> {
    let job = &source.job;
    if purpose == Use::Edited && source.elided {
        return None;
    }
    let mut rows: Vec<PlacedRow> = Vec::with_capacity(source.rows.len());
    let mut edge = source.rect;
    if purpose == Use::Edited && job.wrap.max_width.is_finite() {
        // A paragraph typed right to left starts at the field's edge, not at
        // the end of its longest row, which moves with each letter.
        edge.max.x = edge.max.x.max(job.wrap.max_width);
    }
    let paragraphs = paragraphs(job);
    let mut from = 0;
    for paragraph in &paragraphs {
        if from == source.rows.len() {
            // The rest was left out.
            break;
        }
        let to = source.rows[from..]
            .iter()
            .position(|row| row.ends_with_newline)
            .map_or(source.rows.len(), |last| from + last + 1);
        let cut = source.elided && to == source.rows.len();
        let own = source.rows.get(from..to)?;
        order_paragraph(
            source,
            paragraph,
            own,
            from == 0,
            cut,
            base,
            edge,
            purpose,
            known,
            layout,
            &mut rows,
        )?;
        from = to;
    }
    if rows.len() != source.rows.len() {
        return None;
    }
    let mut ordered = source.clone();
    // A job of its own tells the ordered text from the one it came from.
    ordered.job = Arc::new(LayoutJob::clone(job));
    ordered.rows = rows;
    ordered.rect = edge;
    measure(&mut ordered);
    Some(ordered)
}

/// Add up what a galley says of its rows' meshes.
pub(super) fn measure(galley: &mut Galley) {
    galley.mesh_bounds = Rect::NOTHING;
    galley.num_vertices = 0;
    galley.num_indices = 0;
    for placed in &galley.rows {
        let visuals = &placed.row.visuals;
        galley.mesh_bounds |= visuals.mesh_bounds.translate(placed.pos.to_vec2());
        galley.num_vertices += visuals.mesh.vertices.len();
        galley.num_indices += visuals.mesh.indices.len();
    }
}

/// The paragraphs of a job, split where egui splits them.
fn paragraphs(job: &LayoutJob) -> Vec<Paragraph> {
    let new = || Paragraph {
        characters: Vec::new(),
        sections: Vec::new(),
    };
    let mut paragraphs = vec![new()];
    let mut section = 0;
    for (byte, character) in job.text.char_indices() {
        while section + 1 < job.sections.len()
            && job.sections[section].byte_range.end <= ByteIndex(byte)
        {
            section += 1;
        }
        if character == '\n' && job.break_on_newline {
            paragraphs.push(new());
        } else if let Some(paragraph) = paragraphs.last_mut() {
            paragraph.characters.push(character);
            paragraph.sections.push(section);
        }
    }
    paragraphs
}

/// Order the rows `own` of one paragraph and add them to `rows`.
#[allow(clippy::too_many_arguments)]
fn order_paragraph(
    source: &Galley,
    paragraph: &Paragraph,
    own: &[PlacedRow],
    first: bool,
    cut: bool,
    base: Option<u8>,
    edge: Rect,
    purpose: Use,
    known: &mut Rows,
    layout: Layouter<'_>,
    rows: &mut Vec<PlacedRow>,
) -> Option<()> {
    let job = &*source.job;
    let overflow = if cut {
        job.wrap.overflow_character
    } else {
        None
    };
    let mut glyphs: Vec<&[Glyph]> = own.iter().map(|row| row.row.glyphs.as_slice()).collect();
    if overflow.is_some()
        && let Some(last) = glyphs.last_mut()
    {
        *last = last.split_last().map_or(*last, |(_, kept)| kept);
    }
    let mut lines = Lines {
        job,
        paragraph,
        ranges: broken(&paragraph.characters, &glyphs, cut)?,
        overflow,
        base,
        first,
    };
    let runs_left = match base {
        Some(base) => base & 1 == 1,
        None => lines.first_letter_runs_left(),
    };
    if cut {
        lines.cut_to_fit(layout);
    }
    let orders = lines.orders();
    let last = own.len().saturating_sub(1);
    for (index, placed) in own.iter().enumerate() {
        let order = orders.get(index)?;
        let turned = runs_left || order.iter().any(|(_, level)| level % 2 == 1);
        if placed.row.glyphs.is_empty() || !(turned || (cut && index == last)) {
            rows.push(placed.clone());
            continue;
        }
        let pieces = lines.pieces(order);
        let key = RowKey {
            job: lines.job_of_row(index, &pieces)?,
            typed: match purpose {
                Use::Shown => None,
                Use::Edited => Some(lines.typed(index, order)?),
            },
        };
        let (row, extent) = match known.get(&key) {
            Some(found) => found,
            None => {
                let mut row = one_row(key.job.clone(), layout)?;
                let extent = Extent {
                    width: row.size.x,
                    shown: visible(&row),
                };
                if purpose == Use::Edited {
                    let carets = lines.carets(index, order, &row, &pieces, layout)?;
                    let end = carets.last().map(|last| last.pos.x + last.advance_width);
                    let row = Arc::make_mut(&mut row);
                    row.glyphs = carets;
                    // Where the caret stands after the row's last character.
                    row.size.x = end.unwrap_or(row.size.x);
                }
                let kept = KnownRow {
                    row: Arc::downgrade(&row),
                    extent,
                };
                known.0.insert(key, kept);
                (row, extent)
            }
        };
        let mut pos = placed.pos;
        match job.halign {
            // A row of a field that never breaks starts where the field does.
            Align::LEFT if purpose == Use::Edited && !job.wrap.max_width.is_finite() => {}
            Align::LEFT if runs_left && edge.right().is_finite() => {
                pos.x = edge.right() - extent.width;
            }
            Align::LEFT => {}
            Align::Center => pos.x = -(extent.shown.0 + extent.shown.1) / 2.0,
            Align::RIGHT => pos.x = -extent.shown.1,
        }
        pos.x = pos.x.round_to_pixels(source.pixels_per_point);
        rows.push(PlacedRow {
            pos,
            row,
            ends_with_newline: placed.ends_with_newline,
        });
    }
    Some(())
}

/// The row egui makes of `job`, or `None` when it makes more of it.
fn one_row(job: LayoutJob, layout: Layouter<'_>) -> Option<Arc<Row>> {
    match layout(job).rows.as_slice() {
        [row] => Some(row.row.clone()),
        _ => None,
    }
}

/// From where to where a row shows anything: the spaces at its ends left out.
fn visible(row: &Row) -> (f32, f32) {
    let shown = || row.glyphs.iter().filter(|glyph| !glyph.chr.is_whitespace());
    let left = shown().map(|glyph| glyph.pos.x).reduce(f32::min);
    let right = shown()
        .map(|glyph| glyph.pos.x + glyph.advance_width)
        .reduce(f32::max);
    (left.unwrap_or(0.0), right.unwrap_or(row.size.x))
}

/// The characters each row of a paragraph holds. `None` when the glyphs are
/// not those of the characters.
///
/// A word that runs right to left has more glyphs than letters, so rows are
/// matched by the spaces they hold; what stands between two is counted only
/// when a row ends inside it. A paragraph that was `cut` has its last row end
/// with the word it was cut in.
fn broken(characters: &[char], rows: &[&[Glyph]], cut: bool) -> Option<Vec<Range<usize>>> {
    let glyphs: Vec<&Glyph> = rows.iter().copied().flatten().collect();
    let mut ends: Vec<usize> = Vec::with_capacity(rows.len());
    let mut bounds = rows.iter().scan(0, |end, row| {
        *end += row.len();
        Some(*end)
    });
    let mut bound = bounds.next();
    let word_end = |from: usize| {
        characters[from..]
            .iter()
            .position(|character| character.is_whitespace())
            .map_or(characters.len(), |length| from + length)
    };
    let (mut glyph, mut character) = (0, 0);
    loop {
        let glyph_end = glyphs[glyph..]
            .iter()
            .position(|glyph| glyph.chr.is_whitespace())
            .map_or(glyphs.len(), |length| glyph + length);
        let character_end = word_end(character);
        while let Some(at) = bound.filter(|&at| at <= glyph_end && ends.len() + 1 < rows.len()) {
            ends.push(if at <= glyph {
                character
            } else if at == glyph_end {
                character_end
            } else {
                character
                    + split(
                        &characters[character..character_end],
                        &glyphs[glyph..glyph_end],
                        at - glyph,
                    )
            });
            bound = bounds.next();
        }
        glyph = glyph_end;
        character = character_end;
        if glyph == glyphs.len() {
            break;
        }
        if character == characters.len() {
            return None;
        }
        glyph += 1;
        character += 1;
    }
    if !cut && character != characters.len() {
        return None;
    }
    ends.push(character);
    if ends.len() != rows.len() {
        return None;
    }
    let mut from = 0;
    Some(
        ends.into_iter()
            .map(|end| {
                let end = end.max(from);
                std::mem::replace(&mut from, end)..end
            })
            .collect(),
    )
}

/// How many of the characters of one word are before its glyph `at`.
fn split(characters: &[char], glyphs: &[&Glyph], at: usize) -> usize {
    let same =
        |character: &char, glyph: &Glyph| *character == glyph.chr && !is_right_to_left(*character);
    let before = characters
        .iter()
        .zip(glyphs)
        .take_while(|(character, glyph)| same(character, glyph))
        .count();
    if at <= before {
        return at;
    }
    let after = characters
        .iter()
        .rev()
        .zip(glyphs.iter().rev())
        .take_while(|(character, glyph)| same(character, glyph))
        .count();
    if glyphs.len() - at <= after {
        return characters.len() - (glyphs.len() - at);
    }
    // Inside a word that is turned round: as many letters as fill as much of
    // its width.
    let width = |glyphs: &[&Glyph]| glyphs.iter().map(|glyph| glyph.advance_width).sum::<f32>();
    let part = width(&glyphs[..at]) / width(glyphs).max(f32::EPSILON);
    let mut index = (part.clamp(0.0, 1.0) * characters.len() as f32).round() as usize;
    while characters.get(index).copied().is_some_and(is_attached) {
        index += 1;
    }
    index.min(characters.len())
}

/// A paragraph with the characters of each of its rows.
struct Lines<'g> {
    job: &'g LayoutJob,
    paragraph: &'g Paragraph,
    ranges: Vec<Range<usize>>,
    /// What stands for the rest of a paragraph that was cut.
    overflow: Option<char>,
    base: Option<u8>,
    /// Whether it is the text's first paragraph.
    first: bool,
}

impl Lines<'_> {
    fn first_letter_runs_left(&self) -> bool {
        let text: String = self.paragraph.characters.iter().collect();
        // A space takes the way the paragraph runs.
        let last = self.paragraph.characters.len();
        let space = last..last + 1;
        line_orders(&(text + " "), None, std::slice::from_ref(&space))
            .first()
            .and_then(|line| line.first())
            .is_some_and(|(_, level)| level % 2 == 1)
    }

    /// The characters of each row from left to right, with their levels. The
    /// sign that text was left out comes after the last character.
    fn orders(&self) -> Vec<Vec<(usize, u8)>> {
        let end = self.ranges.last().map_or(0, |range| range.end);
        let mut ranges = self.ranges.clone();
        let mut text: String = if self.overflow.is_some() {
            self.paragraph.characters[..end].iter().collect()
        } else {
            self.paragraph.characters.iter().collect()
        };
        if let (Some(sign), Some(last)) = (self.overflow, ranges.last_mut()) {
            text.push(sign);
            last.end += 1;
        }
        line_orders(&text, self.base, &ranges)
    }

    /// Give the last row as many characters as fit with the sign after them.
    /// egui took them off the end of its own order, which in a word that runs
    /// right to left is its beginning.
    fn cut_to_fit(&mut self, layout: Layouter<'_>) {
        let Some(row) = self.ranges.last().cloned() else {
            return;
        };
        let index = self.ranges.len() - 1;
        let limit = self.job.wrap.max_width + 0.5;
        let mut fits = |lines: &mut Self, end: usize| {
            lines.ranges[index].end = end;
            let Some(order) = lines.orders().pop() else {
                return false;
            };
            let pieces = lines.pieces(&order);
            lines
                .lay_out(index, &pieces, layout)
                .is_some_and(|row| row.size.x <= limit)
        };
        if fits(self, row.end) {
            return;
        }
        // The places a letter can end, without its marks being left behind.
        let places: Vec<usize> = row
            .clone()
            .filter(|&place| !is_attached(self.paragraph.characters[place]))
            .collect();
        let (mut low, mut high) = (0, places.len());
        while low + 1 < high {
            let middle = usize::midpoint(low, high);
            if fits(self, places[middle]) {
                low = middle;
            } else {
                high = middle;
            }
        }
        self.ranges[index].end = places.get(low).copied().unwrap_or(row.start);
    }

    fn character(&self, index: usize) -> (char, usize) {
        let paragraph = self.paragraph;
        match paragraph.characters.get(index) {
            Some(character) if self.overflow.is_none() || index < self.end() => {
                (*character, paragraph.sections[index])
            }
            _ => (
                self.overflow.unwrap_or('\u{FFFD}'),
                paragraph.sections[..index.min(paragraph.sections.len())]
                    .last()
                    .or(paragraph.sections.first())
                    .copied()
                    .unwrap_or(0),
            ),
        }
    }

    fn end(&self) -> usize {
        self.ranges.last().map_or(0, |range| range.end)
    }

    /// What egui is handed for a row, from left to right.
    fn pieces(&self, order: &[(usize, u8)]) -> Vec<Piece> {
        let mut pieces: Vec<Piece> = Vec::new();
        let mut rest = order;
        while let [(index, level), after @ ..] = rest {
            if level % 2 == 0 {
                self.add(&mut pieces, *index, false);
                rest = after;
                continue;
            }
            // A stretch that runs right to left, taken in the order typed.
            let mut length = 1;
            while rest
                .get(length)
                .is_some_and(|(next, level)| level % 2 == 1 && next + length == *index)
            {
                length += 1;
            }
            let stretch: Vec<usize> = (index + 1 - length..=*index).collect();
            let mut groups: Vec<&[usize]> = Vec::new();
            let mut left = stretch.as_slice();
            while let [first, following @ ..] = left {
                let (character, section) = self.character(*first);
                let word = is_right_to_left(character);
                let joined = following
                    .iter()
                    .take_while(|&&next| {
                        let (next, own) = self.character(next);
                        own == section && (is_attached(next) || (word && is_right_to_left(next)))
                    })
                    .count();
                let (group, others) = left.split_at(joined + 1);
                groups.push(group);
                left = others;
            }
            for group in groups.into_iter().rev() {
                match group {
                    [first, ..] if is_right_to_left(self.character(*first).0) => {
                        pieces.push(Piece {
                            characters: group.to_vec(),
                            text: group.iter().map(|&index| self.character(index).0).collect(),
                            section: self.character(*first).1,
                            word: true,
                            alone: true,
                        });
                    }
                    _ => {
                        for &index in group {
                            self.add(&mut pieces, index, true);
                        }
                    }
                }
            }
            rest = &rest[length..];
        }
        pieces
    }

    /// Add a character that is no part of a word that runs right to left.
    fn add(&self, pieces: &mut Vec<Piece>, index: usize, turned: bool) {
        let (character, section) = self.character(index);
        let shown = if turned {
            mirrored(character)
        } else {
            character
        };
        let alone = of_their_faces(character);
        if let Some(last) = pieces.last_mut()
            && !last.word
            && last.section == section
            && (is_attached(character) || !(alone || last.alone))
        {
            last.characters.push(index);
            last.text.push(shown);
            return;
        }
        pieces.push(Piece {
            characters: vec![index],
            text: shown.into(),
            section,
            word: false,
            alone,
        });
    }

    /// The characters of the row `index` in the order typed, and `order` with
    /// its places counted among them.
    fn typed(&self, index: usize, order: &[(usize, u8)]) -> Option<(Vec<char>, Vec<(usize, u8)>)> {
        let range = self.ranges.get(index)?.clone();
        let places = order
            .iter()
            .map(|(place, level)| Some((place.checked_sub(range.start)?, *level)))
            .collect::<Option<_>>()?;
        Some((self.paragraph.characters.get(range)?.to_vec(), places))
    }

    /// Have egui lay out `pieces`, in this order, as the row `index`.
    fn lay_out(&self, index: usize, pieces: &[Piece], layout: Layouter<'_>) -> Option<Arc<Row>> {
        one_row(self.job_of_row(index, pieces)?, layout)
    }

    fn job_of_row(&self, index: usize, pieces: &[Piece]) -> Option<LayoutJob> {
        let mut job = self.job_of(pieces);
        if self.first && index == 0 {
            job.first_row_min_height = self.job.first_row_min_height;
        }
        if self.ranges.get(index)?.start == 0
            && let (Some(section), Some(first)) =
                (self.paragraph.sections.first(), job.sections.first_mut())
            && self.first
        {
            first.leading_space = self.job.sections.get(*section)?.leading_space;
        }
        Some(job)
    }

    fn job_of(&self, pieces: &[Piece]) -> LayoutJob {
        let mut text = String::new();
        let sections = pieces
            .iter()
            .filter_map(|piece| {
                let from = ByteIndex(text.len());
                text.push_str(&piece.text);
                Some(LayoutSection {
                    leading_space: 0.0,
                    byte_range: from..ByteIndex(text.len()),
                    format: self.job.sections.get(piece.section)?.format.clone(),
                })
            })
            .collect();
        LayoutJob {
            text,
            sections,
            wrap: TextWrapping::default(),
            break_on_newline: false,
            halign: Align::LEFT,
            justify: false,
            keep_trailing_whitespace: true,
            first_row_min_height: 0.0,
            round_output_to_gui: self.job.round_output_to_gui,
        }
    }

    /// One glyph for each character of the row `index`, as [`Use::Edited`]
    /// has them.
    fn carets(
        &self,
        index: usize,
        order: &[(usize, u8)],
        row: &Row,
        pieces: &[Piece],
        layout: Layouter<'_>,
    ) -> Option<Vec<Glyph>> {
        let range = self.ranges.get(index)?;
        let mut levels = vec![0; range.len()];
        for (character, level) in order {
            *levels.get_mut(character.checked_sub(range.start)?)? = *level;
        }
        let mut carets: Vec<Option<Glyph>> = vec![None; range.len()];
        let mut from = 0;
        for piece in pieces {
            // How many glyphs of the row are the piece's: as many as it has
            // on its own, for egui shapes it on its own.
            let own = layout(self.job_of(std::slice::from_ref(piece)));
            let own = own.rows.first()?.row.clone();
            let glyphs = row.glyphs.get(from..from + own.glyphs.len())?;
            from += own.glyphs.len();
            let widest = (0..glyphs.len())
                .max_by(|&a, &b| glyphs[a].advance_width.total_cmp(&glyphs[b].advance_width))?;
            let start = glyphs[widest].pos.x - own.glyphs[widest].pos.x;
            let cells = cells(piece, &own.glyphs);
            for (character, (left, right)) in piece.characters.iter().zip(cells) {
                let place = character.checked_sub(range.start)?;
                let mut caret = glyphs[widest];
                caret.chr = *self.paragraph.characters.get(*character)?;
                caret.uv_rect = Default::default();
                caret.is_color = false;
                let (from, to) = if levels.get(place)? % 2 == 1 {
                    (right, left)
                } else {
                    (left, right)
                };
                caret.pos.x = start + from;
                caret.advance_width = to - from;
                *carets.get_mut(place)? = Some(caret);
            }
        }
        if from != row.glyphs.len() {
            return None;
        }
        let mut carets: Vec<Glyph> = carets.into_iter().collect::<Option<_>>()?;
        keep_colors(&mut carets, &row.glyphs);
        Some(carets)
    }
}

/// Whether a face for a script that runs right to left could take
/// `character` in with its letters.
fn of_their_faces(character: char) -> bool {
    matches!(
        character,
        '\u{590}'..='\u{8FF}'
            | '\u{FB1D}'..='\u{FDFF}'
            | '\u{FE70}'..='\u{FEFF}'
            | '\u{10800}'..='\u{10FFF}'
            | '\u{1E800}'..='\u{1EFFF}'
    )
}

/// Where each character of a piece stands, left and right, from the glyphs
/// egui gives the piece on its own.
fn cells(piece: &Piece, glyphs: &[Glyph]) -> Vec<(f32, f32)> {
    let found = if piece.word {
        letters(piece, glyphs)
    } else if glyphs.len() == piece.characters.len() {
        let mut left = 0.0;
        Some(
            glyphs
                .iter()
                .map(|glyph| {
                    let right = left + glyph.advance_width;
                    (std::mem::replace(&mut left, right), right)
                })
                .collect(),
        )
    } else {
        None
    };
    found.unwrap_or_else(|| {
        let mut cells = vec![(0.0, 0.0); piece.characters.len()];
        let width = glyphs.iter().map(|glyph| glyph.advance_width).sum();
        share(&piece.text, &mut cells, 0.0, width, piece.word);
        cells
    })
}

/// The cells of a word that runs right to left. Its glyphs come from the
/// left, so from its last letter; those of one letter or of letters drawn as
/// one bear the first of them, and only one of them is wide.
fn letters(piece: &Piece, glyphs: &[Glyph]) -> Option<Vec<(f32, f32)>> {
    let characters: Vec<(usize, char)> = piece.text.char_indices().collect();
    let mut cells = vec![(0.0, 0.0); characters.len()];
    let (mut left, mut end) = (0.0, characters.len());
    for glyph in glyphs {
        if glyph.advance_width <= 0.0 {
            continue;
        }
        let first = characters[..end]
            .iter()
            .rposition(|(_, character)| *character == glyph.chr)?;
        let right = left + glyph.advance_width;
        let to = characters.get(end).map_or(piece.text.len(), |(at, _)| *at);
        let cluster = &piece.text[characters[first].0..to];
        share(cluster, &mut cells[first..end], left, right, true);
        left = right;
        end = first;
    }
    (end == 0).then_some(cells)
}

/// Share the width from `left` to `right` among the characters of `text`;
/// what is written on a letter gets none of it.
fn share(text: &str, cells: &mut [(f32, f32)], left: f32, right: f32, runs_left: bool) {
    let letters = text.chars().filter(|&character| !is_attached(character));
    let each = (right - left) / (letters.count().max(1) as f32);
    let mut done = 0.0;
    for (character, cell) in text.chars().zip(cells) {
        let width = if is_attached(character) { 0.0 } else { each };
        *cell = if runs_left {
            (right - done - width, right - done)
        } else {
            (left + done, left + done + width)
        };
        done += width;
    }
}

/// The tessellator asks the glyphs which vertices keep a color of their own,
/// in the order of the vertices. Say so again on `carets`, where a glyph no
/// longer is the one drawn.
fn keep_colors(carets: &mut [Glyph], drawn: &[Glyph]) {
    let mut changes: Vec<&Glyph> = Vec::new();
    for glyph in drawn.iter().filter(|glyph| !glyph.uv_rect.is_nothing()) {
        if changes
            .last()
            .is_none_or(|last| last.is_color != glyph.is_color)
        {
            changes.push(glyph);
        }
    }
    let fits = changes.len() <= carets.len();
    let mut told = None;
    for (index, caret) in carets.iter_mut().enumerate() {
        told = changes.get(index).copied().or(told);
        let Some(glyph) = told.filter(|_| fits) else {
            continue;
        };
        caret.first_vertex = glyph.first_vertex;
        caret.is_color = glyph.is_color;
        caret.uv_rect = glyph.uv_rect;
    }
}
