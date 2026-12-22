//! A short text's letters as outlines, for a mask cut in the shape of the
//! words. Each paragraph is one line, centred under the one before; a
//! right-to-left paragraph is set from its right. Curves are cut into
//! short straight pieces, as many as each one's bend needs for a mask the
//! size of the screen.

use crate::{TextError, shape::shape};

/// How far a piece may be from its curve, as a part of the longer side of
/// the box round the text: a twentieth of a pixel across 1024 of them.
const FLAT: f32 = 1.0 / 20_480.0;
/// The most that is in ems, for a long text whose box is stretched taller
/// than its letters are.
const FLAT_EMS: f32 = 0.002;
/// How far that is in the pass that finds the box, in ems.
const ROUGH_EMS: f32 = 0.01;
/// The most pieces one curve is cut into.
const MAX_PIECES: u16 = 64;
/// A line's height, in ems.
const LINE: f32 = 1.2;

/// Closed polygons in ems, y up, and the box round them as `[x0, y0, x1,
/// y1]`.
pub type TextOutlines = (Vec<Vec<[f32; 2]>>, [f32; 4]);

/// `text`'s letters in the face in `bytes`: closed polygons in ems, y up,
/// filled by the non-zero rule, and the box round them as `[x0, y0, x1,
/// y1]`. A text with nothing to draw has no polygons and an empty box. One
/// that takes more than `most` points has its curves cut coarser, down to
/// a single piece each.
pub fn text_outlines(bytes: &[u8], text: &str, most: usize) -> Result<TextOutlines, TextError> {
    let font = cutlass_font::read(bytes).map_err(TextError::Font)?;
    let shaped = shape(&font, text)?;
    #[allow(clippy::cast_precision_loss)]
    let em = f32::from(font.units_per_em().max(1));
    let mut contours = Vec::new();
    #[allow(clippy::cast_precision_loss)]
    for (row, paragraph) in shaped.paragraphs.iter().enumerate() {
        let first = contours.len();
        let mut pen = 0_f32;
        let glyphs: Vec<_> = if paragraph.base % 2 == 1 {
            paragraph.glyphs.iter().rev().collect()
        } else {
            paragraph.glyphs.iter().collect()
        };
        for glyph in glyphs {
            let (dx, dy) = (pen + glyph.x_offset as f32, glyph.y_offset as f32);
            let outline = font.outline(glyph.glyph_id).map_err(TextError::Font)?;
            contours.extend(outline.contours.iter().map(|contour| Placed {
                contour: contour.clone(),
                by: (dx, dy),
                shift: [0.0, row as f32 * -LINE],
            }));
            pen += glyph.advance as f32;
        }
        for placed in contours.iter_mut().skip(first) {
            placed.shift[0] = -(pen / em) / 2.0;
        }
    }
    let cut = |flat: f32| -> Vec<Vec<[f32; 2]>> {
        contours
            .iter()
            .map(|placed| flatten(placed, em, flat))
            .filter(|polygon| polygon.len() >= 3)
            .collect()
    };
    let [x0, y0, x1, y1] = bounds(&cut(ROUGH_EMS));
    let mut flat = ((x1 - x0).max(y1 - y0) * FLAT).clamp(1.0e-6, FLAT_EMS);
    let mut polygons = cut(flat);
    while flat < 1.0 && polygons.iter().map(Vec::len).sum::<usize>() > most {
        flat *= 2.0;
        polygons = cut(flat);
    }
    let bounds = bounds(&polygons);
    Ok((polygons, bounds))
}

/// The box round `polygons`; an empty one round none.
fn bounds(polygons: &[Vec<[f32; 2]>]) -> [f32; 4] {
    if polygons.is_empty() {
        return [0.0; 4];
    }
    let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for [x, y] in polygons.iter().flatten() {
        bounds = [
            bounds[0].min(*x),
            bounds[1].min(*y),
            bounds[2].max(*x),
            bounds[3].max(*y),
        ];
    }
    bounds
}

/// A letter's contour where its text puts it: moved `by` font units, then
/// `shift` ems.
struct Placed {
    contour: cutlass_font::Contour,
    by: (f32, f32),
    shift: [f32; 2],
}

/// The pieces a curve is cut into to stay within `flat` of it, when it
/// bends by `bend`: pieces are off by the square of how many there are.
fn pieces(bend: f32, flat: f32) -> u16 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pieces = (bend / flat)
        .sqrt()
        .ceil()
        .clamp(1.0, f32::from(MAX_PIECES)) as u16;
    pieces
}

/// One contour as a polygon in ems, `flat` of them from its curves at most.
fn flatten(placed: &Placed, em: f32, flat: f32) -> Vec<[f32; 2]> {
    let Placed { contour, by, shift } = placed;
    let at = |x: f32, y: f32| [(x + by.0) / em + shift[0], (y + by.1) / em + shift[1]];
    // How far a curve's handle is from the middle of its neighbours, twice.
    let turn = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
        (a.0 - 2.0 * b.0 + c.0).hypot(a.1 - 2.0 * b.1 + c.1) / em
    };
    let mut points = vec![at(contour.x, contour.y)];
    let mut from = (contour.x, contour.y);
    for segment in &contour.segments {
        match *segment {
            cutlass_font::Segment::Line { x, y } => {
                points.push(at(x, y));
                from = (x, y);
            }
            cutlass_font::Segment::Quad { cx, cy, x, y } => {
                let pieces = pieces(turn(from, (cx, cy), (x, y)) / 4.0, flat);
                for step in 1..=pieces {
                    let t = f32::from(step) / f32::from(pieces);
                    let u = 1.0 - t;
                    points.push(at(
                        u * u * from.0 + 2.0 * u * t * cx + t * t * x,
                        u * u * from.1 + 2.0 * u * t * cy + t * t * y,
                    ));
                }
                from = (x, y);
            }
            cutlass_font::Segment::Cubic {
                c1x,
                c1y,
                c2x,
                c2y,
                x,
                y,
            } => {
                let (a, b) = ((c1x, c1y), (c2x, c2y));
                let bend = turn(from, a, b).max(turn(a, b, (x, y)));
                let pieces = pieces(bend * 0.75, flat);
                for step in 1..=pieces {
                    let t = f32::from(step) / f32::from(pieces);
                    let u = 1.0 - t;
                    let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
                    points.push(at(
                        a * from.0 + b * c1x + c * c2x + d * x,
                        a * from.1 + b * c1y + c * c2y + d * y,
                    ));
                }
                from = (x, y);
            }
        }
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;

    const TTF: &[u8] = include_bytes!("../../font/fixtures/sample.ttf");

    /// More points than any text here takes.
    const MOST: usize = 40_000;

    /// How far, in ems, the font's true curves are from the pieces `text`
    /// is cut into, at worst.
    fn miss(bytes: &[u8], polygons: &[Vec<[f32; 2]>], letter: &str) -> f32 {
        let font = cutlass_font::read(bytes).unwrap();
        let shaped = shape(&font, letter).unwrap();
        let glyph = &shaped.paragraphs[0].glyphs[0];
        let em = f32::from(font.units_per_em());
        let middle = glyph.advance as f32 / em / 2.0;
        let mut worst = 0.0_f32;
        for contour in &font.outline(glyph.glyph_id).unwrap().contours {
            let mut from = (contour.x, contour.y);
            for segment in &contour.segments {
                for step in 0..=50_u8 {
                    let t = f32::from(step) / 50.0;
                    let u = 1.0 - t;
                    let (x, y) = match *segment {
                        cutlass_font::Segment::Line { x, y } => {
                            (u * from.0 + t * x, u * from.1 + t * y)
                        }
                        cutlass_font::Segment::Quad { cx, cy, x, y } => (
                            u * u * from.0 + 2.0 * u * t * cx + t * t * x,
                            u * u * from.1 + 2.0 * u * t * cy + t * t * y,
                        ),
                        cutlass_font::Segment::Cubic { .. } => panic!("a TrueType face"),
                    };
                    let (x, y) = (x / em - middle, y / em);
                    let near = polygons
                        .iter()
                        .flat_map(|points| {
                            (0..points.len())
                                .map(|at| (points[at], points[(at + 1) % points.len()]))
                        })
                        .map(|(a, b)| {
                            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                            let along = ((x - a[0]) * dx + (y - a[1]) * dy)
                                / (dx * dx + dy * dy).max(1.0e-12);
                            let along = along.clamp(0.0, 1.0);
                            (x - a[0] - along * dx).hypot(y - a[1] - along * dy)
                        })
                        .fold(f32::MAX, f32::min);
                    worst = worst.max(near);
                }
                from = match *segment {
                    cutlass_font::Segment::Line { x, y }
                    | cutlass_font::Segment::Quad { x, y, .. }
                    | cutlass_font::Segment::Cubic { x, y, .. } => (x, y),
                };
            }
        }
        worst
    }

    #[test]
    fn a_large_letters_curves_are_followed_to_a_part_of_a_pixel() {
        for (_, bytes) in cutlass_fonts::files().filter(|(name, _)| {
            ["Poppins-Black", "AbrilFatface", "Righteous"]
                .iter()
                .any(|face| name.contains(face))
        }) {
            for letter in ["S", "O", "&", "2"] {
                let (polygons, [x0, y0, x1, y1]) = text_outlines(bytes, letter, MOST).unwrap();
                // In pixels, the letter 1024 of them across or up.
                let size = 1_024.0 / (x1 - x0).max(y1 - y0);
                let off = miss(bytes, &polygons, letter) * size;
                assert!(off < 0.1, "{letter}: {off}");
            }
        }
    }

    #[test]
    fn a_text_of_too_many_points_is_cut_coarser_and_not_refused() {
        let count = |(polygons, _): &TextOutlines| polygons.iter().map(Vec::len).sum::<usize>();
        let face = cutlass_fonts::files()
            .find(|(name, _)| name.contains("Poppins-Black"))
            .unwrap()
            .1;
        let fine = text_outlines(face, "S&S", MOST).unwrap();
        let most = count(&fine) / 2;
        let coarse = text_outlines(face, "S&S", most).unwrap();
        assert!(count(&coarse) <= most, "{} of {most}", count(&coarse));
        assert_eq!(coarse.0.len(), fine.0.len());
        // The box stays where it is.
        for (a, b) in coarse.1.iter().zip(fine.1) {
            assert!((a - b).abs() < 0.005, "{:?} {:?}", coarse.1, fine.1);
        }
    }

    #[test]
    fn a_words_letters_are_closed_outlines_round_the_middle() {
        let (polygons, [x0, y0, x1, y1]) = text_outlines(TTF, "AB", MOST).unwrap();
        assert!(!polygons.is_empty());
        assert!(polygons.iter().all(|polygon| polygon.len() >= 3));
        // Centred across, standing on the baseline.
        assert!(x0 < 0.0 && x1 > 0.0, "{x0} {x1}");
        assert!((x0 + x1).abs() < (x1 - x0) * 0.5);
        assert!(y1 > 0.3 && y0 > -0.5, "{y0} {y1}");
        // A second line sits under the first.
        let (_, two) = text_outlines(TTF, "AB\nAB", MOST).unwrap();
        assert!(two[1] < y0 - 0.5);
        let (none, empty) = text_outlines(TTF, "", MOST).unwrap();
        assert!(none.is_empty());
        assert_eq!(empty, [0.0; 4]);
    }
}
