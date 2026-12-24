use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::id::MaterialId;

/// `shape_type` for an outline of points with in and out handles. The
/// rectangle, circle and polygons are stored this way, so a resize rewrites
/// their points.
pub const SHAPE_CONTOUR: i32 = 4;
/// `shape_type` for an open line, drawn by its stroke.
pub const SHAPE_LINE: i32 = 5;
/// `shape_type` for a line with a filled head at its end.
pub const SHAPE_ARROW: i32 = 6;

/// A new shape's width and height, in canvas pixels.
pub const SHAPE_SIZE: f64 = 320.0;
/// A new shape's fill.
pub const SHAPE_FILL: &str = "#a6a6a6";
/// A stroke's weight when it is first switched on, in canvas pixels.
pub const SHAPE_STROKE_WIDTH: f64 = 4.0;
/// A line's weight when it is placed, in canvas pixels.
pub const SHAPE_LINE_WIDTH: f64 = 8.0;
/// A shadow's distance, angle (degrees) and opacity when it is first
/// switched on.
pub const SHAPE_SHADOW: (f64, f64, f64) = (10.0, 45.0, 0.5);
/// The name of a shape drawn with the pen.
pub const SHAPE_PEN: &str = "Pen";

/// The shapes the library offers. Each is stored as points, so the kind is
/// kept in the material's name, not in `shape_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapeKind {
    Rectangle,
    /// A request may ask for it as `ellipse` too: a new one is round, and
    /// a width and height that differ make it an ellipse.
    #[serde(alias = "ellipse")]
    Circle,
    Triangle,
    Parallelogram,
    Trapezoid,
    Line,
    Arrow,
}

impl ShapeKind {
    pub const ALL: [Self; 7] = [
        Self::Rectangle,
        Self::Circle,
        Self::Triangle,
        Self::Parallelogram,
        Self::Trapezoid,
        Self::Line,
        Self::Arrow,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rectangle => "Rectangle",
            Self::Circle => "Circle",
            Self::Triangle => "Triangle",
            Self::Parallelogram => "Parallelogram",
            Self::Trapezoid => "Trapezoid",
            Self::Line => "Line",
            Self::Arrow => "Arrow",
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// A line or an arrow: open, drawn by its stroke, with no fill.
    #[must_use]
    pub const fn is_line(self) -> bool {
        matches!(self, Self::Line | Self::Arrow)
    }
}

/// The handle length that makes four cubics a circle, as a part of the
/// radius.
const CIRCLE_HANDLE: f64 = 0.552_284_7;

/// One point of an outline: where it is, its in and out handles as offsets
/// from it, and how far its corner is rounded. Canvas pixels from the
/// shape's centre, y up.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct ShapePoint {
    pub at: [f64; 2],
    pub handle_in: [f64; 2],
    pub handle_out: [f64; 2],
    pub round: f64,
}

/// A shape. Roundness, custom points, size, scale, and the in and out tangents
/// are arrays of doubles. A lone JSON number is read as a one-element array.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct MaterialShape {
    #[serde(default)]
    pub id: MaterialId,
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub shape_type: i32,
    #[serde(default, deserialize_with = "crate::serde_util::one_or_many_f64")]
    pub roundness: Vec<f64>,
    #[serde(default, deserialize_with = "crate::serde_util::one_or_many_f64")]
    pub custom_points: Vec<f64>,
    #[serde(default, deserialize_with = "crate::serde_util::one_or_many_f64")]
    pub shape_size: Vec<f64>,
    #[serde(default)]
    pub global_alpha: f64,
    #[serde(default)]
    pub color: String,
    #[serde(default)]
    pub border_line_style: i32,
    #[serde(default)]
    pub border_width: f64,
    #[serde(default)]
    pub border_color: String,
    #[serde(default)]
    pub shadow_color: String,
    #[serde(default)]
    pub shadow_alpha: f64,
    #[serde(default)]
    pub shadow_distance: f64,
    #[serde(default)]
    pub shadow_angle: f64,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub combo_info: Option<Value>,
    #[serde(default, deserialize_with = "crate::serde_util::one_or_many_f64")]
    pub shape_scale: Vec<f64>,
    #[serde(default, deserialize_with = "crate::serde_util::one_or_many_f64")]
    pub custom_points_in: Vec<f64>,
    #[serde(default, deserialize_with = "crate::serde_util::one_or_many_f64")]
    pub custom_points_out: Vec<f64>,
    #[serde(default)]
    pub border_alpha: f64,
    #[serde(default)]
    pub shadow_ambiguity: f64,
    #[serde(default)]
    pub endpoint_left_style: i32,
    #[serde(default)]
    pub endpoint_right_style: i32,
    #[serde(default)]
    pub line_style: i32,
    #[serde(default)]
    pub fill_render_style: Option<Value>,
    #[serde(default)]
    pub constant_material_id: String,
    /// How far the shape's edge fades out, in canvas pixels: its whole
    /// picture is blurred this much, so a soft circle is a glow. 0 is a
    /// hard edge.
    #[serde(default, rename = "cutlass_softness", skip_serializing_if = "is_hard")]
    pub softness: f64,
    /// A fill that runs from `color` to the gradient's own end colour.
    /// None is a flat fill.
    #[serde(
        default,
        rename = "cutlass_fill_gradient",
        skip_serializing_if = "Option::is_none"
    )]
    pub fill_gradient: Option<ShapeGradient>,
    /// How much the shape blurs what is drawn behind it, as frosted glass
    /// does: 0 for none, 1 as the Frosted effect blurs, up to
    /// [`crate::MAX_SHAPE_FROST`]. A line has no inside to frost.
    #[serde(default, rename = "cutlass_frost", skip_serializing_if = "is_hard")]
    pub frost: f64,
    /// The part of the stroke that is drawn. None is all of it.
    #[serde(
        default,
        rename = "cutlass_stroke_trim",
        skip_serializing_if = "Option::is_none"
    )]
    pub trim: Option<ShapeTrim>,
    /// How the stroke's open ends are drawn. None is a flat end at the
    /// line's last point, as [`StrokeCap::Butt`].
    #[serde(
        default,
        rename = "cutlass_stroke_cap",
        skip_serializing_if = "Option::is_none"
    )]
    pub stroke_cap: Option<StrokeCap>,
    /// How the stroke turns a sharp corner. None is a pointed corner, as
    /// [`StrokeJoin::Miter`].
    #[serde(
        default,
        rename = "cutlass_stroke_join",
        skip_serializing_if = "Option::is_none"
    )]
    pub stroke_join: Option<StrokeJoin>,
    /// A soft light round the outside of the shape, drawn under it. None
    /// is no glow.
    #[serde(
        default,
        rename = "cutlass_glow",
        skip_serializing_if = "Option::is_none"
    )]
    pub glow: Option<ShapeGlow>,
    /// The shape as a pane of curved glass: what is behind it bends
    /// through its rounded edge and a light catches its rim. Its fill
    /// tints the glass and its frost blurs it. None is no glass.
    #[serde(
        default,
        rename = "cutlass_glass",
        skip_serializing_if = "Option::is_none"
    )]
    pub glass: Option<ShapeGlass>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// A shape as a pane of curved glass, flat in the middle and rounding
/// down to its outline. Each amount runs 0 to 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShapeGlass {
    /// How far in from the outline the glass curves, as a share of half
    /// the shape's shorter side. Past it the glass is flat.
    #[serde(default = "glass_edge")]
    pub edge: f64,
    /// How strongly the curved edge bends what is behind it: 0 not at
    /// all, 1 as thick glass does.
    #[serde(default = "glass_bend")]
    pub bend: f64,
    /// How bright the light on the rim is.
    #[serde(default = "glass_shine")]
    pub shine: f64,
    /// How far colours part where the edge bends most, as a prism parts
    /// them.
    #[serde(default = "glass_split")]
    pub split: f64,
    /// Where the light comes from, in degrees counterclockwise from the
    /// right: 90 is straight above.
    #[serde(default = "glass_light")]
    pub light: f64,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// A new glass's edge, bend, shine, split and light: a clear pane whose
/// rim bends what is behind it, lit from the upper left.
pub const SHAPE_GLASS: (f64, f64, f64, f64, f64) = (0.35, 0.5, 0.6, 0.15, 135.0);

const fn glass_edge() -> f64 {
    SHAPE_GLASS.0
}
const fn glass_bend() -> f64 {
    SHAPE_GLASS.1
}
const fn glass_shine() -> f64 {
    SHAPE_GLASS.2
}
const fn glass_split() -> f64 {
    SHAPE_GLASS.3
}
const fn glass_light() -> f64 {
    SHAPE_GLASS.4
}

impl Default for ShapeGlass {
    fn default() -> Self {
        let (edge, bend, shine, split, light) = SHAPE_GLASS;
        Self {
            edge,
            bend,
            shine,
            split,
            light,
            rest: Map::new(),
        }
    }
}

/// A glow round a shape: its outline, filled, blurred `radius` canvas
/// pixels in `color` at `opacity`, and kept outside the outline, so a
/// ring's middle stays clear and the shape itself stays sharp.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ShapeGlow {
    /// `#rrggbb`.
    #[serde(default)]
    pub color: String,
    #[serde(default)]
    pub radius: f64,
    #[serde(default)]
    pub opacity: f64,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// How a stroke's open ends are drawn: at a line's two ends, a trimmed
/// stroke's ends, and each dash.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrokeCap {
    /// Flat, at the end point.
    #[default]
    Butt,
    /// A half circle past the end point.
    Round,
    /// A half square past the end point.
    Square,
}

impl StrokeCap {
    pub const ALL: [Self; 3] = [Self::Butt, Self::Round, Self::Square];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Butt => "butt",
            Self::Round => "round",
            Self::Square => "square",
        }
    }
}

/// How a stroke turns a sharp corner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrokeJoin {
    /// Pointed, cut flat when the point would reach too far.
    #[default]
    Miter,
    /// Rounded about the corner.
    Round,
    /// Cut flat across the corner.
    Bevel,
}

impl StrokeJoin {
    pub const ALL: [Self; 3] = [Self::Miter, Self::Round, Self::Bevel];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Miter => "miter",
            Self::Round => "round",
            Self::Bevel => "bevel",
        }
    }
}

/// The part of a shape's stroke that is drawn: from `start` to `end` of
/// the outline's length, each 0 to 1 from the outline's first point, moved
/// along by `offset` lengths (it wraps round). The fill is not cut.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShapeTrim {
    #[serde(default)]
    pub start: f64,
    #[serde(default = "whole_end")]
    pub end: f64,
    #[serde(default)]
    pub offset: f64,
}

const fn whole_end() -> f64 {
    1.0
}

impl ShapeTrim {
    /// All of the stroke.
    pub const WHOLE: Self = Self {
        start: 0.0,
        end: 1.0,
        offset: 0.0,
    };

    /// Whether nothing is cut away, wherever the offset sits.
    #[must_use]
    pub fn is_whole(self) -> bool {
        (self.end.clamp(0.0, 1.0) - self.start.clamp(0.0, 1.0)).abs() >= 1.0
    }
}

impl Default for ShapeTrim {
    fn default() -> Self {
        Self::WHOLE
    }
}

/// How a shape's fill changes across it: from the fill colour to `end`,
/// or through its own `stops` when it has them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ShapeGradient {
    /// Out from the middle rather than across.
    #[serde(default)]
    pub radial: bool,
    /// `#rrggbb` or `#rrggbbaa`, where the gradient ends. Not read when
    /// the gradient has stops.
    #[serde(default)]
    pub end: String,
    /// Which way a linear gradient runs, in degrees clockwise from left to
    /// right, as a shadow's angle turns.
    #[serde(default)]
    pub angle: f64,
    /// The colours the gradient runs through, in order of where they sit,
    /// each with its own alpha. Empty runs from the fill colour to `end`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stops: Vec<GradientStop>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// One colour of a gradient: `#rrggbb` or `#rrggbbaa`, at `at` from 0 at
/// the gradient's start to 1 at its end.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GradientStop {
    #[serde(default)]
    pub at: f64,
    #[serde(default)]
    pub color: String,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl GradientStop {
    /// `color` at `at`.
    #[must_use]
    pub fn new(color: &str, at: f64) -> Self {
        Self {
            at,
            color: color.to_owned(),
            rest: Map::new(),
        }
    }
}

/// The most stops a shape gradient takes.
pub const MAX_GRADIENT_STOPS: usize = 16;

impl ShapeGradient {
    /// The colours the gradient runs through, each with where it sits from
    /// 0 to 1: its stops, else `fill` at 0 and `end` at 1.
    #[must_use]
    pub fn ramp<'a>(&'a self, fill: &'a str) -> Vec<(f64, &'a str)> {
        if self.stops.is_empty() {
            return vec![(0.0, fill), (1.0, self.end.as_str())];
        }
        self.stops
            .iter()
            .map(|stop| (stop.at, stop.color.as_str()))
            .collect()
    }
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_hard(value: &f64) -> bool {
    *value == 0.0
}

impl MaterialShape {
    /// A new `kind` shape, `width` by `height` canvas pixels, filled grey;
    /// a line or an arrow is stroked grey instead.
    #[must_use]
    pub fn preset(id: MaterialId, kind: ShapeKind, width: f64, height: f64) -> Self {
        let (half_w, half_h) = (width / 2.0, height / 2.0);
        let corners: &[[f64; 2]] = match kind {
            ShapeKind::Rectangle => &[[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]],
            ShapeKind::Triangle => &[[0.0, 1.0], [1.0, -1.0], [-1.0, -1.0]],
            ShapeKind::Parallelogram => &[[-0.7, 1.0], [1.0, 1.0], [0.7, -1.0], [-1.0, -1.0]],
            ShapeKind::Trapezoid => &[[-0.75, 1.0], [0.75, 1.0], [1.0, -1.0], [-1.0, -1.0]],
            ShapeKind::Line | ShapeKind::Arrow => &[[-1.0, 0.0], [1.0, 0.0]],
            ShapeKind::Circle => &[[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]],
        };
        let mut points = Vec::new();
        let mut handle_in = Vec::new();
        let mut handle_out = Vec::new();
        for (index, [x, y]) in corners.iter().enumerate() {
            points.extend([x * half_w, y * half_h]);
            // Clockwise round the circle: each handle runs along the
            // tangent, a fixed part of the radius long.
            let (inward, outward) = if kind == ShapeKind::Circle {
                let k = CIRCLE_HANDLE;
                match index {
                    0 => ([0.0, -k], [0.0, k]),
                    1 => ([-k, 0.0], [k, 0.0]),
                    2 => ([0.0, k], [0.0, -k]),
                    _ => ([k, 0.0], [-k, 0.0]),
                }
            } else {
                ([0.0, 0.0], [0.0, 0.0])
            };
            handle_in.extend([inward[0] * half_w, inward[1] * half_h]);
            handle_out.extend([outward[0] * half_w, outward[1] * half_h]);
        }
        let count = corners.len();
        let line = kind.is_line();
        Self {
            id,
            kind: "shape".to_owned(),
            shape_type: match kind {
                ShapeKind::Line => SHAPE_LINE,
                ShapeKind::Arrow => SHAPE_ARROW,
                _ => SHAPE_CONTOUR,
            },
            roundness: vec![0.0; count],
            custom_points: points,
            custom_points_in: handle_in,
            custom_points_out: handle_out,
            shape_size: vec![width, if line { 0.0 } else { height }],
            shape_scale: vec![1.0, 1.0],
            global_alpha: 1.0,
            color: if line {
                String::new()
            } else {
                SHAPE_FILL.to_owned()
            },
            border_width: if line { SHAPE_LINE_WIDTH } else { 0.0 },
            border_color: SHAPE_FILL.to_owned(),
            border_alpha: 1.0,
            shadow_color: "#000000".to_owned(),
            name: kind.name().to_owned(),
            ..Self::default()
        }
    }

    /// A shape drawn with the pen through `points`, canvas pixels with y
    /// up from any origin. A closed path is filled grey; an open one is a
    /// grey line. Each point keeps its rounding, which rounds a sharp
    /// corner (one with no handles) that has a side either way. The points
    /// are moved so the drawing's bounds are centred on the shape's middle;
    /// the second value is where that middle was.
    #[must_use]
    pub fn drawn(id: MaterialId, points: &[ShapePoint], closed: bool) -> (Self, [f64; 2]) {
        let ([low_x, low_y], [high_x, high_y]) = path_bounds(points, closed);
        let middle = [(low_x + high_x) / 2.0, (low_y + high_y) / 2.0];
        let mut shape = Self {
            id,
            kind: "shape".to_owned(),
            shape_type: if closed { SHAPE_CONTOUR } else { SHAPE_LINE },
            roundness: points.iter().map(|point| point.round).collect(),
            shape_size: vec![high_x - low_x, high_y - low_y],
            shape_scale: vec![1.0, 1.0],
            global_alpha: 1.0,
            color: if closed {
                SHAPE_FILL.to_owned()
            } else {
                String::new()
            },
            border_width: if closed { 0.0 } else { SHAPE_LINE_WIDTH },
            border_color: SHAPE_FILL.to_owned(),
            border_alpha: 1.0,
            shadow_color: "#000000".to_owned(),
            name: SHAPE_PEN.to_owned(),
            ..Self::default()
        };
        for point in points {
            shape
                .custom_points
                .extend([point.at[0] - middle[0], point.at[1] - middle[1]]);
            shape.custom_points_in.extend(point.handle_in);
            shape.custom_points_out.extend(point.handle_out);
        }
        (shape, middle)
    }

    /// The part of the stroke that is drawn; all of it when none is set.
    #[must_use]
    pub fn stroke_trim(&self) -> ShapeTrim {
        self.trim.unwrap_or_default()
    }

    /// Open and drawn by its stroke, with no fill and no corners: a line,
    /// an arrow, or an open pen path.
    #[must_use]
    pub fn is_open(&self) -> bool {
        matches!(self.shape_type, SHAPE_LINE | SHAPE_ARROW)
    }

    /// A straight line or arrow from the library, which has a length and
    /// no height.
    #[must_use]
    pub fn is_straight(&self) -> bool {
        self.shape_kind().is_some_and(ShapeKind::is_line)
    }

    /// Which library shape this is, read from its name.
    #[must_use]
    pub fn shape_kind(&self) -> Option<ShapeKind> {
        ShapeKind::from_name(&self.name)
    }

    /// The outline's points. Missing handles or roundness read as none.
    #[must_use]
    pub fn points(&self) -> Vec<ShapePoint> {
        let pair = |values: &[f64], index: usize| {
            [
                values.get(index * 2).copied().unwrap_or(0.0),
                values.get(index * 2 + 1).copied().unwrap_or(0.0),
            ]
        };
        (0..self.custom_points.len() / 2)
            .map(|index| ShapePoint {
                at: pair(&self.custom_points, index),
                handle_in: pair(&self.custom_points_in, index),
                handle_out: pair(&self.custom_points_out, index),
                round: self.roundness.get(index).copied().unwrap_or(0.0),
            })
            .collect()
    }

    /// The width and height in canvas pixels: the stored size, else the
    /// span of the points.
    #[must_use]
    pub fn size(&self) -> (f64, f64) {
        if let [width, height, ..] = self.shape_size[..] {
            return (width, height);
        }
        let points = self.points();
        let span = |axis: usize| {
            let (low, high) = points
                .iter()
                .fold((0.0_f64, 0.0_f64), |(low, high), point| {
                    (low.min(point.at[axis]), high.max(point.at[axis]))
                });
            high - low
        };
        (span(0), span(1))
    }

    /// Make the shape `width` by `height`: the points and their handles are
    /// stretched to it, and the rounding stays.
    pub fn resize(&mut self, width: f64, height: f64) {
        let (old_w, old_h) = self.size();
        let ratio = |new: f64, old: f64| {
            if old.abs() > f64::EPSILON {
                new / old
            } else {
                1.0
            }
        };
        let (sx, sy) = (ratio(width, old_w), ratio(height, old_h));
        for values in [
            &mut self.custom_points,
            &mut self.custom_points_in,
            &mut self.custom_points_out,
        ] {
            for (index, value) in values.iter_mut().enumerate() {
                *value *= if index % 2 == 0 { sx } else { sy };
            }
        }
        self.shape_size = vec![width, height];
    }
}

/// The lowest and highest x and y the path's curves reach, closed back to
/// its start when `closed`.
fn path_bounds(points: &[ShapePoint], closed: bool) -> ([f64; 2], [f64; 2]) {
    /// Steps along each cubic, enough for bounds within a pixel at any size
    /// a shape takes.
    const STEPS: usize = 32;
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    let mut take = |p: [f64; 2]| {
        for axis in 0..2 {
            low[axis] = low[axis].min(p[axis]);
            high[axis] = high[axis].max(p[axis]);
        }
    };
    for point in points {
        take(point.at);
    }
    let count = points.len();
    let sides = if closed {
        count
    } else {
        count.saturating_sub(1)
    };
    for side in 0..sides {
        let (a, b) = (points[side], points[(side + 1) % count]);
        let add = |p: [f64; 2], d: [f64; 2]| [p[0] + d[0], p[1] + d[1]];
        let (p0, p1, p2, p3) = (a.at, add(a.at, a.handle_out), add(b.at, b.handle_in), b.at);
        for step in 1..STEPS {
            let t = step as f64 / STEPS as f64;
            let u = 1.0 - t;
            let w = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
            take([
                w[0] * p0[0] + w[1] * p1[0] + w[2] * p2[0] + w[3] * p3[0],
                w[0] * p0[1] + w[1] * p1[1] + w[2] * p2[1] + w[3] * p3[1],
            ]);
        }
    }
    if count == 0 {
        return ([0.0; 2], [0.0; 2]);
    }
    (low, high)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contour_fields_are_arrays_and_absence_is_not_a_zero() {
        let absent: MaterialShape = serde_json::from_str("{}").unwrap();
        assert!(absent.roundness.is_empty());
        assert!(absent.shape_size.is_empty());
        assert_ne!(absent.roundness, vec![0.0]);

        let shape: MaterialShape = serde_json::from_str(
            r#"{"id":"sh","roundness":0.25,"custom_points":[0.0,1.0],"shape_size":[10.0,20.0],"shape_scale":1.0,"custom_points_in":[0.0],"custom_points_out":[1.0],"future_shape":true}"#,
        )
        .unwrap();
        assert_eq!(shape.roundness, vec![0.25]);
        assert_eq!(shape.custom_points, vec![0.0, 1.0]);
        assert_eq!(shape.shape_size, vec![10.0, 20.0]);
        assert_eq!(shape.shape_scale, vec![1.0]);
        let json = serde_json::to_value(&shape).unwrap();
        assert_eq!(json["roundness"], serde_json::json!([0.25]));
        assert_eq!(json["future_shape"], true);
    }

    fn json_of(shape: &MaterialShape) -> Value {
        serde_json::to_value(shape).unwrap()
    }

    #[test]
    fn a_stroke_trim_is_kept_only_when_set_and_reads_a_missing_end_as_the_end() {
        let mut line = MaterialShape::preset("ln".into(), ShapeKind::Line, 320.0, 0.0);
        assert_eq!(line.stroke_trim(), ShapeTrim::WHOLE);
        let json = serde_json::to_value(&line).unwrap();
        assert!(json.get("cutlass_stroke_trim").is_none());

        line.trim = Some(ShapeTrim {
            start: 0.0,
            end: 0.4,
            offset: 0.0,
        });
        let json = serde_json::to_value(&line).unwrap();
        assert_eq!(json["cutlass_stroke_trim"]["end"], 0.4);
        let back: MaterialShape = serde_json::from_value(json).unwrap();
        assert_eq!(back, line);
        assert!(!back.stroke_trim().is_whole());

        let partial: MaterialShape =
            serde_json::from_str(r#"{"cutlass_stroke_trim":{"start":0.25}}"#).unwrap();
        assert_eq!(
            partial.stroke_trim(),
            ShapeTrim {
                start: 0.25,
                end: 1.0,
                offset: 0.0
            }
        );
        // Frost is kept only when the shape has some.
        assert!(json_of(&partial).get("cutlass_frost").is_none());
        let frosted = MaterialShape {
            frost: 1.5,
            ..partial.clone()
        };
        assert_eq!(json_of(&frosted)["cutlass_frost"], 1.5);
        // A reversed pair that spans the outline cuts nothing either.
        let reversed = ShapeTrim {
            start: 1.0,
            end: 0.0,
            offset: 0.5,
        };
        assert!(reversed.is_whole());
    }

    #[test]
    fn stroke_ends_and_corners_are_kept_only_when_set_and_read_back() {
        let mut line = MaterialShape::preset("ln".into(), ShapeKind::Line, 320.0, 0.0);
        let json = json_of(&line);
        assert!(json.get("cutlass_stroke_cap").is_none());
        assert!(json.get("cutlass_stroke_join").is_none());
        line.stroke_cap = Some(StrokeCap::Round);
        line.stroke_join = Some(StrokeJoin::Bevel);
        let json = json_of(&line);
        assert_eq!(json["cutlass_stroke_cap"], "round");
        assert_eq!(json["cutlass_stroke_join"], "bevel");
        let back: MaterialShape = serde_json::from_value(json).unwrap();
        assert_eq!(back, line);
        assert!(back.rest.is_empty());
    }

    #[test]
    fn a_gradient_keeps_its_stops_and_an_old_one_runs_fill_to_end() {
        let old: ShapeGradient =
            serde_json::from_str(r##"{"radial":true,"end":"#ffffff","angle":0}"##).unwrap();
        assert!(old.stops.is_empty());
        assert_eq!(
            old.ramp("#000000"),
            vec![(0.0, "#000000"), (1.0, "#ffffff")]
        );
        assert!(serde_json::to_value(&old).unwrap().get("stops").is_none());
        let stops: ShapeGradient = serde_json::from_str(
            r##"{"radial":true,"stops":[{"at":0,"color":"#00000000"},{"at":1,"color":"#000000cc","later":1}],"spread":"pad"}"##,
        )
        .unwrap();
        assert_eq!(stops.end, "");
        assert_eq!(
            stops.ramp("#ff0000"),
            vec![(0.0, "#00000000"), (1.0, "#000000cc")]
        );
        // Fields a later version adds survive a round trip.
        let json = serde_json::to_value(&stops).unwrap();
        assert_eq!(json["spread"], "pad");
        assert_eq!(json["stops"][1]["later"], 1);
        let back: ShapeGradient = serde_json::from_value(json).unwrap();
        assert_eq!(back, stops);
    }

    #[test]
    fn glass_is_kept_only_when_set_and_fills_missing_amounts_with_the_defaults() {
        let mut pane = MaterialShape::preset("pane".into(), ShapeKind::Rectangle, 300.0, 200.0);
        assert!(json_of(&pane).get("cutlass_glass").is_none());
        pane.glass = Some(ShapeGlass {
            bend: 0.9,
            ..ShapeGlass::default()
        });
        let mut json = json_of(&pane);
        assert_eq!(json["cutlass_glass"]["bend"], 0.9);
        assert_eq!(json["cutlass_glass"]["edge"], SHAPE_GLASS.0);
        json["cutlass_glass"]["later"] = serde_json::json!(1);
        let back: MaterialShape = serde_json::from_value(json).unwrap();
        assert_eq!(back.glass.as_ref().unwrap().rest["later"], 1);
        assert_eq!(json_of(&back)["cutlass_glass"]["later"], 1);
        // A glass written with only some amounts reads the rest as new.
        let mut json = json_of(&pane);
        json["cutlass_glass"] = serde_json::json!({"shine": 0.2});
        let back: MaterialShape = serde_json::from_value(json).unwrap();
        let glass = back.glass.unwrap();
        assert!((glass.shine - 0.2).abs() < f64::EPSILON);
        assert_eq!(
            (glass.edge, glass.bend, glass.split, glass.light),
            (SHAPE_GLASS.0, SHAPE_GLASS.1, SHAPE_GLASS.3, SHAPE_GLASS.4)
        );
    }

    #[test]
    fn a_glow_is_kept_only_when_set_and_reads_back_with_later_fields() {
        let mut ring = MaterialShape::preset("ring".into(), ShapeKind::Circle, 200.0, 200.0);
        assert!(json_of(&ring).get("cutlass_glow").is_none());
        ring.glow = Some(ShapeGlow {
            color: "#ffffff".to_owned(),
            radius: 40.0,
            opacity: 0.8,
            ..ShapeGlow::default()
        });
        let mut json = json_of(&ring);
        assert_eq!(json["cutlass_glow"]["radius"], 40.0);
        json["cutlass_glow"]["spread"] = serde_json::json!(0.2);
        let back: MaterialShape = serde_json::from_value(json).unwrap();
        assert_eq!(back.glow.as_ref().unwrap().rest["spread"], 0.2);
        assert_eq!(json_of(&back)["cutlass_glow"]["spread"], 0.2);
    }

    #[test]
    fn a_preset_is_points_and_a_resize_stretches_them() {
        let mut square = MaterialShape::preset("sq".into(), ShapeKind::Rectangle, 320.0, 320.0);
        assert_eq!(square.shape_type, SHAPE_CONTOUR);
        assert_eq!(square.shape_kind(), Some(ShapeKind::Rectangle));
        assert_eq!(square.points()[0].at, [-160.0, 160.0]);
        assert_eq!(square.size(), (320.0, 320.0));
        assert_eq!(square.color, SHAPE_FILL);
        square.resize(640.0, 160.0);
        assert_eq!(square.points()[1].at, [320.0, 80.0]);
        assert_eq!(square.size(), (640.0, 160.0));

        let mut circle = MaterialShape::preset("c".into(), ShapeKind::Circle, 200.0, 200.0);
        assert_eq!(circle.points().len(), 4);
        let handle = circle.points()[0].handle_out[1];
        assert!((handle - 100.0 * CIRCLE_HANDLE).abs() < 1e-9);
        circle.resize(400.0, 200.0);
        assert!((circle.points()[1].handle_out[0] - 200.0 * CIRCLE_HANDLE).abs() < 1e-9);

        let line = MaterialShape::preset("l".into(), ShapeKind::Arrow, 320.0, 320.0);
        assert_eq!(line.shape_type, SHAPE_ARROW);
        assert!(line.color.is_empty());
        assert_eq!(line.border_width, SHAPE_LINE_WIDTH);
        assert_eq!(line.size(), (320.0, 0.0));
        let json = serde_json::to_value(&line).unwrap();
        let back: MaterialShape = serde_json::from_value(json).unwrap();
        assert_eq!(back, line);
    }

    #[test]
    fn a_drawn_path_is_centred_on_its_bounds() {
        let corner = |x: f64, y: f64| ShapePoint {
            at: [x, y],
            ..ShapePoint::default()
        };
        let points = [
            corner(100.0, 100.0),
            corner(300.0, 100.0),
            corner(300.0, 0.0),
        ];
        let (closed, middle) = MaterialShape::drawn("p".into(), &points, true);
        assert_eq!(middle, [200.0, 50.0]);
        assert_eq!(closed.shape_type, SHAPE_CONTOUR);
        assert_eq!(closed.name, SHAPE_PEN);
        assert_eq!(closed.size(), (200.0, 100.0));
        assert_eq!(closed.points()[0].at, [-100.0, 50.0]);
        assert_eq!(closed.color, SHAPE_FILL);
        assert!(!closed.is_open() && !closed.is_straight());

        // A curve bulges past its points, and the bounds take it in.
        let mut bent = points;
        bent[0].handle_out = [0.0, 80.0];
        bent[1].handle_in = [0.0, 80.0];
        let (open, middle) = MaterialShape::drawn("q".into(), &bent, false);
        assert!(open.is_open());
        assert!(open.color.is_empty());
        assert_eq!(open.border_width, SHAPE_LINE_WIDTH);
        let (_, height) = open.size();
        assert!((height - 160.0).abs() < 1.0, "{height}");
        assert!((middle[1] - 80.0).abs() < 1.0);
    }
}
