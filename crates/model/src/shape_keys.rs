//! A shape's settings that key on their own: its size, fill and stroke
//! opacity, stroke width, round corners, shadow, stroke trim and frost. Each is keyed on the
//! segment under a Cutlass name and played onto a copy of the shape.

use crate::keyframe::{KeyframeGraph, hex_color_at, sample};
use crate::materials::{MaterialShape, ShapeTrim};
use crate::segment::Segment;
use crate::time::Micros;

/// The widest and tallest shape, in canvas pixels.
pub const MAX_SHAPE_SIZE: f64 = 8_192.0;
/// The widest stroke, in canvas pixels.
pub const MAX_SHAPE_STROKE: f64 = 256.0;
/// The farthest shadow, in canvas pixels.
pub const MAX_SHAPE_SHADOW_DISTANCE: f64 = 1_024.0;
/// The most a shape frosts what is behind it; 1 is the Frosted effect's
/// own blur.
pub const MAX_SHAPE_FROST: f64 = 3.0;
/// The softest edge, in canvas pixels: a glow as wide as a large canvas.
/// A shape that soft is drawn at a lower density, which its blur hides.
pub const MAX_SHAPE_SOFTNESS: f64 = 2_048.0;

/// The key names. Size keys its width and height, the first two.
pub static SHAPE_STYLE_KEYS: [&str; 13] = [
    "KFTypeShapeWidth",
    "KFTypeShapeHeight",
    "KFTypeShapeFillAlpha",
    "KFTypeShapeStrokeWidth",
    "KFTypeShapeStrokeAlpha",
    "KFTypeShapeCorners",
    "KFTypeShapeShadowDistance",
    "KFTypeShapeShadowAngle",
    "KFTypeShapeShadowAlpha",
    "KFTypeShapeTrimStart",
    "KFTypeShapeTrimEnd",
    "KFTypeShapeTrimOffset",
    "KFTypeShapeFrost",
];

/// A shape's fill colour: red, green and blue from 0 to 1, keyed together
/// as a text's colour is. They are not a [`ShapeStyleKey`], whose names
/// each hold one number. Cutlass names.
pub static SHAPE_FILL_COLOR_KEYS: [&str; 3] = [
    "KFTypeShapeFillColorR",
    "KFTypeShapeFillColorG",
    "KFTypeShapeFillColorB",
];

/// One keyed shape setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShapeStyleKey {
    /// Width and height, in canvas pixels.
    Size,
    FillOpacity,
    StrokeWidth,
    StrokeOpacity,
    /// One radius for every corner.
    Corners,
    ShadowDistance,
    ShadowAngle,
    ShadowOpacity,
    /// Where the drawn part of the stroke starts, 0 to 1 along the outline.
    TrimStart,
    /// Where the drawn part of the stroke ends, 0 to 1 along the outline.
    TrimEnd,
    /// How far the drawn part is moved along, in outline lengths.
    TrimOffset,
    /// How much the shape blurs what is behind it.
    Frost,
}

impl ShapeStyleKey {
    /// Every setting.
    pub const ALL: [Self; 12] = [
        Self::Size,
        Self::FillOpacity,
        Self::StrokeWidth,
        Self::StrokeOpacity,
        Self::Corners,
        Self::ShadowDistance,
        Self::ShadowAngle,
        Self::ShadowOpacity,
        Self::TrimStart,
        Self::TrimEnd,
        Self::TrimOffset,
        Self::Frost,
    ];

    /// The key names the setting is stored under: width then height for
    /// Size, one name for the rest.
    #[must_use]
    pub fn names(self) -> &'static [&'static str] {
        match self {
            Self::Size => &SHAPE_STYLE_KEYS[0..2],
            Self::FillOpacity => &SHAPE_STYLE_KEYS[2..3],
            Self::StrokeWidth => &SHAPE_STYLE_KEYS[3..4],
            Self::StrokeOpacity => &SHAPE_STYLE_KEYS[4..5],
            Self::Corners => &SHAPE_STYLE_KEYS[5..6],
            Self::ShadowDistance => &SHAPE_STYLE_KEYS[6..7],
            Self::ShadowAngle => &SHAPE_STYLE_KEYS[7..8],
            Self::ShadowOpacity => &SHAPE_STYLE_KEYS[8..9],
            Self::TrimStart => &SHAPE_STYLE_KEYS[9..10],
            Self::TrimEnd => &SHAPE_STYLE_KEYS[10..11],
            Self::TrimOffset => &SHAPE_STYLE_KEYS[11..12],
            Self::Frost => &SHAPE_STYLE_KEYS[12..13],
        }
    }

    /// The setting a key name stores, when it is one.
    #[must_use]
    pub fn of(property: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|key| key.names().contains(&property))
    }

    /// Whether `value` is one the setting's edit takes.
    #[must_use]
    pub fn takes(self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        match self {
            // A line keys a height of 0.
            Self::Size => (0.0..=MAX_SHAPE_SIZE).contains(&value),
            Self::FillOpacity
            | Self::StrokeOpacity
            | Self::ShadowOpacity
            | Self::TrimStart
            | Self::TrimEnd => (0.0..=1.0).contains(&value),
            Self::StrokeWidth => (0.0..=MAX_SHAPE_STROKE).contains(&value),
            Self::Corners => (0.0..=MAX_SHAPE_SIZE).contains(&value),
            Self::ShadowDistance => (0.0..=MAX_SHAPE_SHADOW_DISTANCE).contains(&value),
            Self::Frost => (0.0..=MAX_SHAPE_FROST).contains(&value),
            // An angle turns and an offset wraps, so any amount is one.
            Self::ShadowAngle | Self::TrimOffset => true,
        }
    }

    /// What [`Self::takes`] takes, in words, with the unit.
    #[must_use]
    pub fn range(self) -> &'static str {
        match self {
            Self::Size | Self::Corners => "0 to 8192 (canvas pixels)",
            Self::FillOpacity
            | Self::StrokeOpacity
            | Self::ShadowOpacity
            | Self::TrimStart
            | Self::TrimEnd => "0 to 1",
            Self::StrokeWidth => "0 to 256 (canvas pixels)",
            Self::ShadowDistance => "0 to 1024 (canvas pixels)",
            Self::Frost => "0 to 3",
            Self::ShadowAngle | Self::TrimOffset => "any finite number",
        }
    }

    /// The setting's values on `shape`, one for each of its names.
    #[must_use]
    pub fn get(self, shape: &MaterialShape) -> Vec<f64> {
        match self {
            Self::Size => {
                let (width, height) = shape.size();
                vec![width, height]
            }
            Self::FillOpacity => vec![shape.global_alpha],
            Self::StrokeWidth => vec![shape.border_width],
            Self::StrokeOpacity => vec![shape.border_alpha],
            Self::Corners => vec![shape.roundness.first().copied().unwrap_or_default()],
            Self::ShadowDistance => vec![shape.shadow_distance],
            Self::ShadowAngle => vec![shape.shadow_angle],
            Self::ShadowOpacity => vec![shape.shadow_alpha],
            Self::TrimStart => vec![shape.stroke_trim().start],
            Self::TrimEnd => vec![shape.stroke_trim().end],
            Self::TrimOffset => vec![shape.stroke_trim().offset],
            Self::Frost => vec![shape.frost],
        }
    }
}

/// `shape` with each setting `segment` keys set as keyed at timeline
/// `time`; `None` when it keys none. A value past its range is held to it,
/// and a corner rounds no further than half the shorter side.
#[must_use]
pub fn shape_style_at(
    shape: &MaterialShape,
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> Option<MaterialShape> {
    if !segment.common_keyframes.iter().any(|group| {
        let name = group.property_type.as_str();
        SHAPE_STYLE_KEYS.contains(&name) || SHAPE_FILL_COLOR_KEYS.contains(&name)
    }) {
        return None;
    }
    let offset = time.0.saturating_sub(segment.target.start.0);
    let keyed = |name: &str| match sample(&segment.common_keyframes, graphs, &[name], offset) {
        Some(Some(value)) if value.is_finite() => Some(value),
        _ => None,
    };
    let unit = |value: f64| value.clamp(0.0, 1.0);
    let mut out = shape.clone();
    let (width, height) = shape.size();
    let (new_w, new_h) = (keyed(SHAPE_STYLE_KEYS[0]), keyed(SHAPE_STYLE_KEYS[1]));
    if new_w.is_some() || new_h.is_some() {
        let width = new_w.unwrap_or(width).clamp(1.0, MAX_SHAPE_SIZE);
        let height = if shape.is_straight() {
            0.0
        } else {
            new_h.unwrap_or(height).clamp(1.0, MAX_SHAPE_SIZE)
        };
        out.resize(width, height);
    }
    if let Some(mut color) = hex_color_at(segment, graphs, &SHAPE_FILL_COLOR_KEYS, time) {
        // The stored colour's own see-through part, `#rrggbbaa`, stays.
        if let Some(alpha) = shape.color.get(7..9) {
            color.push_str(alpha);
        }
        out.color = color;
    }
    if let Some(value) = keyed(SHAPE_STYLE_KEYS[2]) {
        out.global_alpha = unit(value);
    }
    if let Some(value) = keyed(SHAPE_STYLE_KEYS[3]) {
        out.border_width = value.clamp(0.0, MAX_SHAPE_STROKE);
    }
    if let Some(value) = keyed(SHAPE_STYLE_KEYS[4]) {
        out.border_alpha = unit(value);
    }
    let (width, height) = out.size();
    let most = (width.min(height) / 2.0).max(0.0);
    if let Some(value) = keyed(SHAPE_STYLE_KEYS[5]) {
        let corners = out.custom_points.len() / 2;
        out.roundness = vec![value.clamp(0.0, most); corners];
    }
    if let Some(value) = keyed(SHAPE_STYLE_KEYS[6]) {
        out.shadow_distance = value.clamp(0.0, MAX_SHAPE_SHADOW_DISTANCE);
    }
    if let Some(value) = keyed(SHAPE_STYLE_KEYS[7]) {
        out.shadow_angle = value;
    }
    if let Some(value) = keyed(SHAPE_STYLE_KEYS[8]) {
        out.shadow_alpha = unit(value);
    }
    let (start, end, offset) = (
        keyed(SHAPE_STYLE_KEYS[9]),
        keyed(SHAPE_STYLE_KEYS[10]),
        keyed(SHAPE_STYLE_KEYS[11]),
    );
    if start.is_some() || end.is_some() || offset.is_some() {
        let stored = shape.stroke_trim();
        out.trim = Some(ShapeTrim {
            start: start.map_or(stored.start, unit),
            end: end.map_or(stored.end, unit),
            offset: offset.unwrap_or(stored.offset),
        });
    }
    if let Some(value) = keyed(SHAPE_STYLE_KEYS[12]) {
        out.frost = value.clamp(0.0, MAX_SHAPE_FROST);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keyframe::{is_keyable, put_key};
    use crate::time::TimeRange;

    /// `range` as [`ShapeStyleKey::range`]
    /// words it, checked against `takes`: "lo to hi" takes both ends and
    /// nothing past them, "above lo, up to hi" takes hi but not lo, and
    /// "any finite number" takes large values either way.
    fn says_what_it_takes(range: &str, takes: impl Fn(f64) -> bool) {
        let number =
            |text: &str| -> f64 { text.trim().parse().unwrap_or_else(|_| panic!("{range}")) };
        let past = |value: f64| value.abs().max(1.0) * 1e-6;
        let words = range.split(" (").next().unwrap();
        if words.starts_with("any finite number") {
            assert!(takes(-1e6) && takes(1e6) && !takes(f64::NAN), "{range}");
        } else if let Some(rest) = words.strip_prefix("above ") {
            let (low, high) = rest.split_once(", up to ").unwrap();
            let (low, high) = (number(low), number(high));
            assert!(!takes(low) && takes(low + past(low)), "{range}");
            assert!(takes(high) && !takes(high + past(high)), "{range}");
        } else {
            let (low, high) = words.split_once(" to ").unwrap();
            let (low, high) = (number(low), number(high));
            assert!(takes(low) && !takes(low - past(low)), "{range}");
            assert!(takes(high) && !takes(high + past(high)), "{range}");
        }
    }

    #[test]
    fn each_setting_says_the_range_it_takes() {
        for key in ShapeStyleKey::ALL {
            says_what_it_takes(key.range(), |value| key.takes(value));
        }
    }

    fn square() -> MaterialShape {
        let mut shape = MaterialShape {
            global_alpha: 1.0,
            ..MaterialShape::default()
        };
        shape.custom_points = vec![-50.0, -50.0, 50.0, -50.0, 50.0, 50.0, -50.0, 50.0];
        shape.shape_size = vec![100.0, 100.0];
        shape.roundness = vec![0.0; 4];
        shape
    }

    #[test]
    fn a_keyed_shape_setting_moves_along_the_clip_and_leaves_the_rest() {
        let shape = square();
        let mut segment = Segment::new("s", "m", TimeRange::new(1_000, 2_000));
        assert_eq!(shape_style_at(&shape, &segment, &[], Micros(1_000)), None);
        let fill = ShapeStyleKey::FillOpacity.names()[0];
        put_key(&mut segment, fill, Micros(0), 0.0);
        put_key(&mut segment, fill, Micros(2_000), 1.0);
        let keyed = shape_style_at(&shape, &segment, &[], Micros(2_000)).unwrap();
        assert!((keyed.global_alpha - 0.5).abs() < 1e-9);
        assert_eq!(keyed.size(), shape.size());
        assert_eq!(keyed.border_width, shape.border_width);
        // A width key resizes; corners round no further than half a side.
        put_key(
            &mut segment,
            ShapeStyleKey::Size.names()[0],
            Micros(0),
            40.0,
        );
        put_key(
            &mut segment,
            ShapeStyleKey::Corners.names()[0],
            Micros(0),
            500.0,
        );
        let keyed = shape_style_at(&shape, &segment, &[], Micros(1_000)).unwrap();
        assert_eq!(keyed.size(), (40.0, 100.0));
        assert_eq!(keyed.roundness, vec![20.0; 4]);
    }

    #[test]
    fn a_keyed_fill_colour_runs_from_one_to_the_next_and_keeps_its_alpha() {
        let mut shape = square();
        shape.color = "#10203080".to_owned();
        let mut segment = Segment::new("s", "m", TimeRange::new(0, 1_000));
        let mut key = |at: i64, rgb: [f64; 3]| {
            for (name, value) in SHAPE_FILL_COLOR_KEYS.iter().zip(rgb) {
                assert!(is_keyable(name));
                put_key(&mut segment, name, Micros(at), value);
            }
        };
        key(0, [1.0, 0.0, 0.0]);
        key(1_000, [0.0, 0.0, 1.0]);
        let at = |segment: &Segment, time: i64| {
            shape_style_at(&shape, segment, &[], Micros(time)).map(|shape| shape.color)
        };
        assert_eq!(at(&segment, 0).as_deref(), Some("#ff000080"));
        assert_eq!(at(&segment, 500).as_deref(), Some("#80008080"));
        assert_eq!(at(&segment, 1_000).as_deref(), Some("#0000ff80"));
        // One channel alone is no colour, so the stored one is drawn.
        let mut one = Segment::new("s", "m", TimeRange::new(0, 1_000));
        put_key(&mut one, SHAPE_FILL_COLOR_KEYS[0], Micros(0), 1.0);
        assert_eq!(at(&one, 0).as_deref(), Some("#10203080"));
    }

    #[test]
    fn a_keyed_trim_end_draws_the_stroke_on_and_keeps_the_stored_start() {
        let mut shape = square();
        assert_eq!(shape.stroke_trim(), ShapeTrim::WHOLE);
        shape.trim = Some(ShapeTrim {
            start: 0.1,
            end: 1.0,
            offset: 0.25,
        });
        let mut segment = Segment::new("s", "m", TimeRange::new(0, 2_000));
        let end = ShapeStyleKey::TrimEnd.names()[0];
        put_key(&mut segment, end, Micros(0), 0.0);
        put_key(&mut segment, end, Micros(2_000), 1.0);
        let keyed = shape_style_at(&shape, &segment, &[], Micros(500)).unwrap();
        let trim = keyed.stroke_trim();
        assert!((trim.end - 0.25).abs() < 1e-9);
        assert_eq!((trim.start, trim.offset), (0.1, 0.25));
        // A key past the outline's ends is held to them.
        put_key(&mut segment, end, Micros(2_000), 3.0);
        let keyed = shape_style_at(&shape, &segment, &[], Micros(2_000)).unwrap();
        assert_eq!(keyed.stroke_trim().end, 1.0);
        assert_eq!(ShapeStyleKey::TrimStart.get(&shape), vec![0.1]);
        // Frost keys the same way, held to its most.
        let frost = ShapeStyleKey::Frost.names()[0];
        put_key(&mut segment, frost, Micros(0), 0.0);
        put_key(&mut segment, frost, Micros(2_000), 8.0);
        let keyed = shape_style_at(&shape, &segment, &[], Micros(500)).unwrap();
        assert!((keyed.frost - 2.0).abs() < 1e-9);
        let keyed = shape_style_at(&shape, &segment, &[], Micros(2_000)).unwrap();
        assert_eq!(keyed.frost, MAX_SHAPE_FROST);
        assert!(!ShapeStyleKey::Frost.takes(3.5));
        assert!(!ShapeStyleKey::TrimEnd.takes(1.5));
        assert!(ShapeStyleKey::TrimOffset.takes(-2.5));
    }

    #[test]
    fn every_setting_has_its_own_names_and_range() {
        let mut seen = Vec::new();
        for key in ShapeStyleKey::ALL {
            for name in key.names() {
                assert_eq!(ShapeStyleKey::of(name), Some(key));
                assert!(is_keyable(name), "{name}");
                seen.push(*name);
            }
            assert!(!key.takes(f64::NAN));
            assert_eq!(key.get(&square()).len(), key.names().len());
        }
        assert_eq!(seen, SHAPE_STYLE_KEYS);
        assert!(!ShapeStyleKey::FillOpacity.takes(1.5));
        assert!(!ShapeStyleKey::StrokeWidth.takes(-1.0));
        assert!(ShapeStyleKey::ShadowAngle.takes(-720.0));
    }
}
