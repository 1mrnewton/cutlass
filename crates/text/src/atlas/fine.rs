//! A glyph's distance field for large letters.
//!
//! It covers the same cell as the usual field, each texel cut into a
//! square of finer ones, so a letter keeps its place and its size exactly
//! and only its edge is truer. The field reaches as far in ems too, so an
//! outline can grow as wide.
//!
//! The cell has up to 256 times the texels and its reach is many
//! texels, so it is measured in squares: the edges that can be nearest
//! anywhere in a square are found from its middle, and its texels are
//! measured against those alone.
//!
//! Contours that cross, as those of faces that vary in weight do, have
//! stretches of edge inside the letter. Drawn near their own size those
//! would show as seams through it, so they are left out of the measure.

use cutlass_font::Outline;

use super::{
    ATLAS_EM, Edge, GlyphImage, GlyphKind, MOST_DETAIL, Point, SPREAD, cross_x, edges_of,
    polylines_within, segment_distance, strokes_of, times,
};
use crate::TextError;

/// The most texels one field holds, at two bytes each.
const MAX_TEXELS: u32 = 2 * 1024 * 1024;
/// How far a curve's handle may lie from its straight piece, in these
/// finer texels, of which a drawn pixel is never fewer than half.
const FLAT: f32 = 0.1;
/// The same for a field of the most detail, whose letters are drawn at any
/// size past it.
const LARGEST_FLAT: f32 = 0.02;
/// Texels along a square.
const SQUARE: usize = 16;
/// How far to each side of an edge the letter is looked for, in texels.
const BESIDE: f32 = 0.01;

/// The cell the usual field is painted on.
pub(super) struct Cell {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) left: f32,
    pub(super) top: f32,
    pub(super) unit: f32,
    /// Texels to the em.
    pub(super) em: f32,
}

/// `outline`'s field on `cell` cut finer: to `detail` times the usual
/// texels to the em, or as near that as [`MAX_TEXELS`] allows.
pub(super) fn paint(outline: &Outline, cell: &Cell, detail: u32) -> Result<GlyphImage, TextError> {
    let texels = |cut: u32| {
        cell.width
            .checked_mul(cut)?
            .checked_mul(cell.height.checked_mul(cut)?)
            .filter(|texels| *texels <= MAX_TEXELS)
    };
    let wanted = ATLAS_EM * times(detail);
    let mut cut = 1;
    while cell.em * times(cut) < wanted && texels(cut * 2).is_some() {
        cut *= 2;
    }
    if cut == 1 {
        return Err(TextError::Limit);
    }
    let (width, height) = (cell.width * cut, cell.height * cut);
    let (unit, spread) = (cell.unit / times(cut), SPREAD * times(cut));
    let flat = if detail < MOST_DETAIL {
        FLAT
    } else {
        LARGEST_FLAT
    };
    let lines = polylines_within(outline, cell.left, cell.top, unit, flat)?;
    let edges = edges_of(&lines);
    let fine = raster(width, height, &bordering(&edges), &edges, spread)?;
    Ok(GlyphImage {
        width,
        height,
        left: cell.left,
        top: cell.top,
        unit,
        pixels_per_em: cell.em * times(cut),
        kind: GlyphKind::Distance,
        spread,
        sdf: Vec::new(),
        fine,
        color: Vec::new(),
        strokes: strokes_of(&lines),
    })
}

/// The stretches of `edges` with the letter on one side only: its border,
/// without what lies inside it where contours cross.
fn bordering(edges: &[Edge]) -> Vec<Edge> {
    let mut border = Vec::with_capacity(edges.len());
    let mut cuts: Vec<f32> = Vec::new();
    for (at, edge) in edges.iter().enumerate() {
        let (dx, dy) = (edge.end.x - edge.start.x, edge.end.y - edge.start.y);
        let length = dx.hypot(dy);
        if length <= 1.0e-4 || !length.is_finite() {
            continue;
        }
        cuts.clear();
        cuts.extend([0.0, 1.0]);
        for (other_at, other) in edges.iter().enumerate() {
            if other_at != at {
                crossings(edge, other, length, &mut cuts);
            }
        }
        cuts.sort_unstable_by(f32::total_cmp);
        let along = |share: f32| Point {
            x: edge.start.x + dx * share,
            y: edge.start.y + dy * share,
        };
        let (aside_x, aside_y) = (-dy / length * BESIDE, dx / length * BESIDE);
        // Pieces that stay are joined again, so an edge that is only
        // crossed at its ends is the edge it was.
        let mut open: Option<(f32, f32)> = None;
        for pair in cuts.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            if (to - from) * length <= 1.0e-4 {
                continue;
            }
            let middle = along((from + to) / 2.0);
            let inside = |side: f32| {
                let point = Point {
                    x: middle.x + aside_x * side,
                    y: middle.y + aside_y * side,
                };
                wound(point, edges)
            };
            if inside(1.0) == inside(-1.0) {
                continue;
            }
            match &mut open {
                Some((_, end)) if (from - *end) * length <= 1.0e-3 => *end = to,
                _ => {
                    if let Some((start, end)) = open {
                        border.push(Edge {
                            start: along(start),
                            end: along(end),
                        });
                    }
                    open = Some((from, to));
                }
            }
        }
        if let Some((start, end)) = open {
            border.push(Edge {
                start: along(start),
                end: along(end),
            });
        }
    }
    border
}

/// Add to `cuts` where `other` meets `edge`, as shares of the way along
/// `edge`, which is `length` long: where they cross, or both ends of
/// `other` where it lies along it.
fn crossings(edge: &Edge, other: &Edge, length: f32, cuts: &mut Vec<f32>) {
    let apart = |a0: f32, a1: f32, b0: f32, b1: f32| {
        a0.max(a1) + BESIDE < b0.min(b1) || b0.max(b1) + BESIDE < a0.min(a1)
    };
    if apart(edge.start.x, edge.end.x, other.start.x, other.end.x)
        || apart(edge.start.y, edge.end.y, other.start.y, other.end.y)
    {
        return;
    }
    let (dx, dy) = (edge.end.x - edge.start.x, edge.end.y - edge.start.y);
    // How far each end of `other` is to the side of `edge`.
    let side =
        |point: Point| ((point.x - edge.start.x) * dy - (point.y - edge.start.y) * dx) / length;
    let share = |point: Point| {
        ((point.x - edge.start.x) * dx + (point.y - edge.start.y) * dy) / (length * length)
    };
    let (first, last) = (side(other.start), side(other.end));
    let mut cut = |at: f32| {
        if at > 0.0 && at < 1.0 {
            cuts.push(at);
        }
    };
    if first.abs() <= BESIDE {
        cut(share(other.start));
    }
    if last.abs() <= BESIDE {
        cut(share(other.end));
    }
    if (first > 0.0) != (last > 0.0) {
        let way = first / (first - last);
        cut(share(Point {
            x: other.start.x + (other.end.x - other.start.x) * way,
            y: other.start.y + (other.end.y - other.start.y) * way,
        }));
    }
}

/// Whether `point` is inside the letter `edges` go round.
fn wound(point: Point, edges: &[Edge]) -> bool {
    edges
        .iter()
        .map(|edge| match turn(edge, point.y) {
            0 => 0,
            turn if point.x < cross_x(edge, point.y) => turn,
            _ => 0,
        })
        .sum::<i32>()
        != 0
}

/// Which way `edge` crosses the level `y`: 1 down, -1 up, 0 not at all.
fn turn(edge: &Edge, y: f32) -> i32 {
    let (y0, y1) = (edge.start.y, edge.end.y);
    i32::from(y0 <= y && y1 > y) - i32::from(y1 <= y && y0 > y)
}

/// The field over `width` by `height` texels: how far each texel's center
/// is from `border`, up to `spread`, and inside or outside `edges`.
fn raster(
    width: u32,
    height: u32,
    border: &[Edge],
    edges: &[Edge],
    spread: f32,
) -> Result<Vec<u16>, TextError> {
    let across = usize::try_from(width).map_err(|_| TextError::Limit)?;
    let down = usize::try_from(height).map_err(|_| TextError::Limit)?;
    let mut field = vec![0_u16; across.checked_mul(down).ok_or(TextError::Limit)?];
    // From a square's edge to its middle, and from there to its corner:
    // no texel's center is farther.
    let middle = center(SQUARE / 2) - 0.5;
    let half = middle.hypot(middle);
    let mut nearest = vec![f32::MAX; across * SQUARE];
    let mut crossed: Vec<(f32, i32)> = Vec::new();
    let mut reached: Vec<&Edge> = Vec::new();
    let mut away: Vec<(f32, &Edge)> = Vec::new();
    let mut close: Vec<Side> = Vec::new();
    for (band, rows) in field.chunks_mut((across * SQUARE).max(1)).enumerate() {
        let top = band * SQUARE;
        let middle_y = center(top) - 0.5 + middle;
        // The edges any texel of the band is within reach of, up or down.
        reached.clear();
        reached.extend(border.iter().filter(|edge| {
            edge.start.y.min(edge.end.y) <= middle_y + half + spread
                && edge.start.y.max(edge.end.y) >= middle_y - half - spread
        }));
        for left in (0..across).step_by(SQUARE) {
            let middle = Point {
                x: center(left) - 0.5 + middle,
                y: middle_y,
            };
            away.clear();
            away.extend(
                reached
                    .iter()
                    .map(|edge| (segment_distance(middle, edge), *edge)),
            );
            let least = away.iter().map(|(far, _)| *far).fold(f32::MAX, f32::min);
            // An edge farther than this from the middle is farther from
            // every texel than the nearest is, or past the field's reach.
            let most = (least + 2.0 * half).min(spread + half) + 0.01;
            close.clear();
            close.extend(
                away.iter()
                    .filter(|(far, _)| *far <= most)
                    .map(|(_, edge)| Side::of(edge)),
            );
            for row in 0..rows.len() / across.max(1) {
                let y = center(top + row);
                let columns = left..(left + SQUARE).min(across);
                for (column, slot) in columns.clone().zip(&mut nearest[row * across..][columns]) {
                    let point = Point {
                        x: center(column),
                        y,
                    };
                    *slot = close
                        .iter()
                        .map(|side| side.squared(point))
                        .fold(f32::MAX, f32::min)
                        .sqrt();
                }
            }
        }
        for (row, texels) in rows.chunks_mut(across.max(1)).enumerate() {
            let y = center(top + row);
            crossed.clear();
            crossed.extend(edges.iter().filter_map(|edge| match turn(edge, y) {
                0 => None,
                turn => Some((cross_x(edge, y), turn)),
            }));
            crossed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            // The turns still to the right of the texel.
            let mut wind: i32 = crossed.iter().map(|(_, turn)| *turn).sum();
            let mut passed = crossed.iter().peekable();
            for (column, (texel, far)) in
                texels.iter_mut().zip(&nearest[row * across..]).enumerate()
            {
                while let Some((_, turn)) = passed.next_if(|(x, _)| *x <= center(column)) {
                    wind -= turn;
                }
                *texel = encode(if wind == 0 { -*far } else { *far }, spread);
            }
        }
    }
    Ok(field)
}

/// An edge made ready to be measured from many places.
struct Side {
    start: Point,
    dx: f32,
    dy: f32,
    /// One over its length squared; 0 for an edge of no length, which is
    /// its start.
    over: f32,
}

impl Side {
    fn of(edge: &Edge) -> Self {
        let (dx, dy) = (edge.end.x - edge.start.x, edge.end.y - edge.start.y);
        let squared = dx * dx + dy * dy;
        Self {
            start: edge.start,
            dx,
            dy,
            over: if squared > f32::EPSILON {
                1.0 / squared
            } else {
                0.0
            },
        }
    }

    /// The square of how far `point` is from it.
    fn squared(&self, point: Point) -> f32 {
        let (x, y) = (point.x - self.start.x, point.y - self.start.y);
        let along = ((x * self.dx + y * self.dy) * self.over).clamp(0.0, 1.0);
        let (x, y) = (x - along * self.dx, y - along * self.dy);
        x * x + y * y
    }
}

/// The middle of the texel at `index`.
fn center(index: usize) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    {
        index as f32 + 0.5
    }
}

/// `inside` texels of distance as the field stores it: nothing at `spread`
/// outside, and all of a `u16` at `spread` inside.
fn encode(inside: f32, spread: f32) -> u16 {
    let share = (0.5 + inside / (spread * 2.0)).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (share * 65_535.0).round() as u16
    }
}

#[cfg(test)]
mod tests {
    use super::{Edge, Point, SPREAD, bordering, encode, raster, segment_distance, wound};
    use crate::atlas::{ATLAS_EM, flatten};

    fn ring(points: &[(f32, f32)]) -> Vec<Edge> {
        let point = |(x, y): (f32, f32)| Point { x, y };
        (0..points.len())
            .map(|at| Edge {
                start: point(points[at]),
                end: point(points[(at + 1) % points.len()]),
            })
            .collect()
    }

    fn square(left: f32, top: f32, side: f32) -> Vec<Edge> {
        let (right, bottom) = (left + side, top + side);
        ring(&[(left, top), (left, bottom), (right, bottom), (right, top)])
    }

    fn length(edges: &[Edge]) -> f32 {
        edges
            .iter()
            .map(|edge| (edge.end.x - edge.start.x).hypot(edge.end.y - edge.start.y))
            .sum()
    }

    /// The field with every texel measured against every edge.
    fn whole(width: u32, height: u32, border: &[Edge], edges: &[Edge], spread: f32) -> Vec<u16> {
        let center = |at: u32| crate::atlas::pixel(at) + 0.5;
        (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| {
                let point = Point {
                    x: center(x),
                    y: center(y),
                };
                let far = border
                    .iter()
                    .map(|edge| segment_distance(point, edge))
                    .fold(f32::MAX, f32::min);
                encode(if wound(point, edges) { far } else { -far }, spread)
            })
            .collect()
    }

    #[test]
    fn only_the_border_of_crossing_contours_is_kept() {
        // Alone, all of it; with its own hole, the hole as well.
        let mut edges = square(10.0, 10.0, 20.0);
        assert!((length(&bordering(&edges)) - 80.0).abs() < 1.0e-3);
        let mut hole = square(15.0, 15.0, 5.0);
        for edge in &mut hole {
            std::mem::swap(&mut edge.start, &mut edge.end);
        }
        edges.extend(hole);
        assert!((length(&bordering(&edges)) - 100.0).abs() < 1.0e-3);
        // Two that cross share a square of ten: the four sides of it are
        // inside. One wholly within another adds nothing.
        let mut crossed = square(0.0, 0.0, 20.0);
        crossed.extend(square(10.0, 10.0, 20.0));
        assert!((length(&bordering(&crossed)) - 120.0).abs() < 0.1);
        let mut within = square(0.0, 0.0, 20.0);
        within.extend(square(5.0, 5.0, 5.0));
        assert!((length(&bordering(&within)) - 80.0).abs() < 0.1);
        // Two that touch along a side are one letter.
        let mut beside = square(0.0, 0.0, 10.0);
        beside.extend(square(10.0, 0.0, 10.0));
        assert!((length(&bordering(&beside)) - 60.0).abs() < 0.1);
        assert!(bordering(&[]).is_empty());
    }

    #[test]
    fn the_field_measured_in_squares_is_the_whole_one() {
        let bytes = include_bytes!("../../../font/fixtures/shaping.ttf");
        let font = cutlass_font::read(bytes).expect("face");
        let unit = f32::from(font.units_per_em()) / ATLAS_EM / 2.0;
        let mut compared = 0;
        for glyph in 0..font.glyph_count() {
            let outline = font.outline(glyph).expect("outline");
            if outline.contours.is_empty() {
                continue;
            }
            let bounds = crate::atlas::bounds(&outline).expect("bounds");
            let spread = SPREAD * 2.0;
            let (left, top) = (bounds.min_x - spread * unit, bounds.max_y + spread * unit);
            let edges = flatten(&outline, left, top, unit).expect("edges");
            let border = bordering(&edges);
            // Sizes that are not whole squares, and that cut the letter.
            for (width, height) in [(130, 141), (47, 16), (1, 90)] {
                let quick = raster(width, height, &border, &edges, spread).expect("field");
                let slow = whole(width, height, &border, &edges, spread);
                // The two round a distance a hair differently.
                assert!(
                    quick.iter().zip(&slow).all(|(a, b)| a.abs_diff(*b) <= 1),
                    "glyph {glyph} at {width} by {height}"
                );
                compared += 1;
            }
        }
        assert!(compared > 30, "{compared}");
        assert_eq!(raster(3, 2, &[], &[], 8.0).expect("field"), [0; 6]);
    }
}
