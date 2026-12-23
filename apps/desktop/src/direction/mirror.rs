//! Moves what egui drew to where a window that reads right to left has it.
//!
//! The window is laid out from left to right whatever its language, and its
//! finished shapes are turned over: a box, a line or an arrow is flipped,
//! while a text or a picture only moves, for turned over it could not be
//! read.

use std::sync::Arc;

use egui::emath::{GuiRounding as _, TSTransform};
use egui::epaint::text::Row;
use egui::epaint::{
    BandShape, ClippedShape, CornerRadius, Mesh, PathShape, RectShape, TextShape, Vertex, WHITE_UV,
};
use egui::text::Galley;
use egui::{CursorIcon, Pos2, Rangef, Rect, ResizeDirection, Shape, TextureId, Vec2, pos2, vec2};

use super::order;

/// Where what was laid out at `x` is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Map {
    /// Turned over: at this less `x`.
    Flip(f32),
    /// Kept the way it is, this much further right.
    Shift(f32),
}

impl Map {
    pub const NONE: Self = Self::Shift(0.0);

    pub fn flips(self) -> bool {
        matches!(self, Self::Flip(_))
    }

    /// The map of a part that keeps its way in what this map turns over.
    pub fn keeping(self, rect: Rect) -> Self {
        match self {
            Self::Flip(sum) => Self::Shift(sum - rect.left() - rect.right()),
            shift @ Self::Shift(_) => shift,
        }
    }

    fn x(self, x: f32) -> f32 {
        match self {
            Self::Flip(sum) => sum - x,
            Self::Shift(by) => x + by,
        }
    }

    pub fn pos(self, at: Pos2) -> Pos2 {
        pos2(self.x(at.x), at.y)
    }

    /// Where what is drawn at `at` was laid out.
    pub fn back(self, at: Pos2) -> Pos2 {
        match self {
            Self::Flip(sum) => pos2(sum - at.x, at.y),
            Self::Shift(by) => pos2(at.x - by, at.y),
        }
    }

    pub fn rect(self, rect: Rect) -> Rect {
        let (left, right) = match self {
            Self::Flip(_) => (self.x(rect.right()), self.x(rect.left())),
            Self::Shift(_) => (self.x(rect.left()), self.x(rect.right())),
        };
        Rect::from_x_y_ranges(left..=right, rect.y_range())
    }

    /// A movement of the pointer, as the part under it sees it.
    pub fn delta(self, delta: Vec2) -> Vec2 {
        if self.flips() {
            vec2(-delta.x, delta.y)
        } else {
            delta
        }
    }

    /// What `transform` becomes for a shape that was moved first.
    fn transform(self, transform: TSTransform) -> TSTransform {
        if transform == TSTransform::IDENTITY {
            return transform;
        }
        let TSTransform {
            scaling,
            translation: Vec2 { x, y },
        } = transform;
        let x = match self {
            Self::Flip(sum) => sum - x - scaling * sum,
            Self::Shift(by) => x + by - scaling * by,
        };
        TSTransform {
            scaling,
            translation: vec2(x, y),
        }
    }

    /// Move a shape and what it is cut to. `outer` is what the part it is in
    /// is cut to and how that is drawn: a part that keeps its way is cut by
    /// what is around it on the other side.
    pub fn clipped(self, clipped: &mut ClippedShape, outer: Option<(Rect, Self)>) {
        self.shape(&mut clipped.shape);
        clipped.transform_after_tessellation = self.transform(clipped.transform_after_tessellation);
        let mut cut = clipped.clip_rect;
        clipped.clip_rect = match outer {
            Some((around, map)) => {
                if cut.left() <= around.left() {
                    cut.min.x = f32::NEG_INFINITY;
                }
                if cut.right() >= around.right() {
                    cut.max.x = f32::INFINITY;
                }
                self.rect(cut).intersect(map.rect(around))
            }
            None => self.rect(cut),
        };
    }

    fn shape(self, shape: &mut Shape) {
        match self {
            Self::Shift(0.0) => {}
            Self::Shift(by) => shift(shape, by),
            Self::Flip(_) => self.flip(shape),
        }
    }

    fn flip(self, shape: &mut Shape) {
        let turn = |at: &mut Pos2| *at = self.pos(*at);
        match shape {
            Shape::Noop => {}
            Shape::Vec(shapes) => shapes.iter_mut().for_each(|shape| self.flip(shape)),
            Shape::Circle(circle) => turn(&mut circle.center),
            Shape::Ellipse(ellipse) => {
                turn(&mut ellipse.center);
                ellipse.angle = -ellipse.angle;
            }
            Shape::LineSegment { points, .. } => points.iter_mut().for_each(turn),
            Shape::Path(path) => self.path(path),
            Shape::Band(band) => self.band(band),
            Shape::Rect(rect) => self.boxed(rect),
            Shape::Text(text) => self.text(text),
            Shape::Mesh(mesh) => self.mesh(Arc::make_mut(mesh)),
            Shape::QuadraticBezier(curve) => curve.points.iter_mut().for_each(turn),
            Shape::CubicBezier(curve) => curve.points.iter_mut().for_each(turn),
            Shape::Callback(callback) => callback.rect = self.rect(callback.rect),
        }
    }

    fn path(self, path: &mut PathShape) {
        // Its points still go round the same way, for the side its edge is
        // drawn on.
        path.points.reverse();
        for point in &mut path.points {
            *point = self.pos(*point);
        }
        if let egui::epaint::ColorMode::UV(color) = &path.stroke.color {
            let color = color.clone();
            path.stroke.color = egui::epaint::ColorMode::UV(Arc::new(move |rect, at| {
                color(self.rect(rect), self.pos(at))
            }));
        }
    }

    fn band(self, band: &mut BandShape) {
        // It is turned about the window's corner, after its points are set.
        let (sin, cos) = band.angle.sin_cos();
        let end = self.x(0.0);
        band.points.reverse();
        for point in &mut band.points {
            point.x = cos * end - point.x;
            let down = sin * end;
            point.y = Rangef::new(point.y.min + down, point.y.max + down);
        }
        band.angle = -band.angle;
    }

    fn boxed(self, shape: &mut RectShape) {
        shape.rect = self.rect(shape.rect);
        let CornerRadius { nw, ne, sw, se } = shape.corner_radius;
        shape.corner_radius = CornerRadius {
            nw: ne,
            ne: nw,
            sw: se,
            se: sw,
        };
        if shape.brush.is_none() {
            shape.angle = -shape.angle;
        }
    }

    fn text(self, text: &mut TextShape) {
        if text.angle != 0.0 {
            let place = text.visual_bounding_rect();
            text.pos.x += self.rect(place).left() - place.left();
            return;
        }
        let place = text.galley.rect;
        text.pos.x = self.x(text.pos.x) - place.left() - place.right();
    }

    fn mesh(self, mesh: &mut Mesh) {
        let plain = |vertex: &Vertex| vertex.uv == WHITE_UV;
        if mesh.texture_id == TextureId::default() && mesh.vertices.iter().all(plain) {
            for vertex in &mut mesh.vertices {
                vertex.pos = self.pos(vertex.pos);
            }
            return;
        }
        let place = mesh.calc_bounds();
        if place.is_finite() {
            mesh.translate(vec2(self.rect(place).left() - place.left(), 0.0));
        }
    }
}

/// The pointer's shape for a part that is turned over.
pub(super) fn cursor(icon: CursorIcon) -> CursorIcon {
    match icon {
        CursorIcon::ResizeEast => CursorIcon::ResizeWest,
        CursorIcon::ResizeWest => CursorIcon::ResizeEast,
        CursorIcon::ResizeNorthEast => CursorIcon::ResizeNorthWest,
        CursorIcon::ResizeNorthWest => CursorIcon::ResizeNorthEast,
        CursorIcon::ResizeSouthEast => CursorIcon::ResizeSouthWest,
        CursorIcon::ResizeSouthWest => CursorIcon::ResizeSouthEast,
        CursorIcon::ResizeNeSw => CursorIcon::ResizeNwSe,
        CursorIcon::ResizeNwSe => CursorIcon::ResizeNeSw,
        icon => icon,
    }
}

/// The edge of the window that is drawn where `edge` was laid out.
pub(super) fn edge(edge: ResizeDirection) -> ResizeDirection {
    match edge {
        ResizeDirection::East => ResizeDirection::West,
        ResizeDirection::West => ResizeDirection::East,
        ResizeDirection::NorthEast => ResizeDirection::NorthWest,
        ResizeDirection::NorthWest => ResizeDirection::NorthEast,
        ResizeDirection::SouthEast => ResizeDirection::SouthWest,
        ResizeDirection::SouthWest => ResizeDirection::SouthEast,
        edge @ (ResizeDirection::North | ResizeDirection::South) => edge,
    }
}

fn shift(shape: &mut Shape, by: f32) {
    match shape {
        Shape::Vec(shapes) => shapes.iter_mut().for_each(|shape| shift(shape, by)),
        // Moved without its letters being looked at.
        Shape::Text(text) => text.pos.x += by,
        shape => shape.translate(vec2(by, 0.0)),
    }
}

/// `galley` with each of its rows at the other side of it, where a row that
/// is shorter than the others leaves room; `None` when none is.
pub(super) fn rows(galley: &Galley) -> Option<Galley> {
    if galley.rows.len() < 2 {
        return None;
    }
    let sum = galley.rect.left() + galley.rect.right();
    let moved: Vec<f32> = galley
        .rows
        .iter()
        .map(|placed| {
            let (left, right) = seen(&placed.row);
            let at = sum - placed.pos.x - right - left;
            at.round_to_pixels(galley.pixels_per_point)
        })
        .collect();
    let mut rows = galley.rows.iter().zip(&moved);
    if rows.all(|(row, at)| (row.pos.x - at).abs() < 0.5) {
        return None;
    }
    let mut turned = galley.clone();
    for (row, at) in turned.rows.iter_mut().zip(moved) {
        row.pos.x = at;
    }
    order::measure(&mut turned);
    Some(turned)
}

/// From where to where a row shows letters: the space it was broken at takes
/// no room at its new end.
fn seen(row: &Row) -> (f32, f32) {
    let left = row.glyphs.first().map_or(0.0, |first| first.pos.x);
    let last = row
        .glyphs
        .iter()
        .rfind(|glyph| !glyph.chr.is_whitespace())
        .or(row.glyphs.first());
    let right = last.map_or(row.size.x, |last| last.pos.x + last.advance_width);
    (left, right)
}
