//! A picture clip's edge: round corners, and a border just inside it.
//!
//! Both are in canvas pixels as the clip is drawn at scale 1, and size,
//! turn and tilt with it, as a shape's own corners and stroke do, so a card
//! that shrinks shrinks as one thing. The border lies inside the edge, over
//! the picture: the clip never grows past its own box, and a clip that
//! fills the canvas shows all of its border.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::keyframe::{KeyframeGraph, sample};
use crate::segment::Segment;
use crate::shape_keys::{MAX_SHAPE_SIZE, MAX_SHAPE_STROKE};
use crate::time::Micros;

/// The roundest corners a clip takes; past half its shorter side they are
/// held to that.
pub const MAX_CLIP_CORNERS: f64 = MAX_SHAPE_SIZE;
/// The widest border a clip takes.
pub const MAX_CLIP_BORDER: f64 = MAX_SHAPE_STROKE;

/// The key names: corners, border width, and the border colour's red,
/// green and blue.
pub static CLIP_EDGE_KEYS: [&str; 5] = [
    "KFTypeClipCorners",
    "KFTypeClipBorderWidth",
    "KFTypeClipBorderColorR",
    "KFTypeClipBorderColorG",
    "KFTypeClipBorderColorB",
];

/// A clip's edge as it is stored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipEdge {
    /// The corner radius, canvas pixels at scale 1.
    #[serde(default)]
    pub corners: f64,
    /// The border's width, canvas pixels at scale 1, inside the edge.
    #[serde(default)]
    pub border_width: f64,
    /// The border's colour, `#rrggbb`.
    #[serde(default = "white")]
    pub border_color: String,
    /// Keys this model does not name yet.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

fn white() -> String {
    "#ffffff".to_owned()
}

impl Default for ClipEdge {
    fn default() -> Self {
        Self {
            corners: 0.0,
            border_width: 0.0,
            border_color: white(),
            rest: Map::new(),
        }
    }
}

/// One keyed part of a clip's edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClipEdgeKey {
    Corners,
    BorderWidth,
    BorderColor,
}

impl ClipEdgeKey {
    /// Every part.
    pub const ALL: [Self; 3] = [Self::Corners, Self::BorderWidth, Self::BorderColor];

    /// The key names the part is stored under: one, or red, green and blue
    /// for the colour.
    #[must_use]
    pub fn names(self) -> &'static [&'static str] {
        match self {
            Self::Corners => &CLIP_EDGE_KEYS[0..1],
            Self::BorderWidth => &CLIP_EDGE_KEYS[1..2],
            Self::BorderColor => &CLIP_EDGE_KEYS[2..5],
        }
    }

    /// The part a key name stores, when it is one.
    #[must_use]
    pub fn of(property: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|key| key.names().contains(&property))
    }

    fn most(self) -> f64 {
        match self {
            Self::Corners => MAX_CLIP_CORNERS,
            Self::BorderWidth => MAX_CLIP_BORDER,
            Self::BorderColor => 1.0,
        }
    }

    /// Whether `value` is one the part takes.
    #[must_use]
    pub fn takes(self, value: f64) -> bool {
        (0.0..=self.most()).contains(&value)
    }

    /// What [`Self::takes`] takes, in words, with the unit.
    #[must_use]
    pub fn range(self) -> &'static str {
        match self {
            Self::Corners => "0 to 8192 (canvas pixels)",
            Self::BorderWidth => "0 to 256 (canvas pixels)",
            Self::BorderColor => "0 to 1",
        }
    }
}

/// A clip's edge as it is drawn at one time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipEdgeLook {
    pub corners: f64,
    pub border_width: f64,
    /// Red, green and blue, 0 to 1.
    pub border_color: [f64; 3],
}

impl ClipEdgeLook {
    /// Whether it leaves the clip as it is.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.corners <= 0.0 && self.border_width <= 0.0
    }

    /// The values of one part, one for each of its key names.
    #[must_use]
    pub fn get(&self, key: ClipEdgeKey) -> Vec<f64> {
        match key {
            ClipEdgeKey::Corners => vec![self.corners],
            ClipEdgeKey::BorderWidth => vec![self.border_width],
            ClipEdgeKey::BorderColor => self.border_color.to_vec(),
        }
    }
}

/// `#rrggbb` as red, green and blue from 0 to 1.
#[must_use]
pub fn edge_color(hex: &str) -> Option<[f64; 3]> {
    let digits = hex.strip_prefix('#')?;
    if digits.len() != 6 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let value = u32::from_str_radix(digits, 16).ok()?;
    let [_, r, g, b] = value.to_be_bytes();
    Some([r, g, b].map(|channel| f64::from(channel) / 255.0))
}

/// `segment`'s edge at timeline `time`, each part as its keys have it, held
/// to its range. A colour that does not read is white.
#[must_use]
pub fn clip_edge_at(segment: &Segment, graphs: &[KeyframeGraph], time: Micros) -> ClipEdgeLook {
    let stored = segment.edge.clone().unwrap_or_default();
    let offset = time.0.saturating_sub(segment.target.start.0);
    let part = |key: ClipEdgeKey, index: usize, stored: f64| {
        let name = key.names()[index];
        let keyed = match sample(&segment.common_keyframes, graphs, &[name], offset) {
            Some(Some(value)) if value.is_finite() => value,
            _ => stored,
        };
        if keyed.is_finite() {
            keyed.clamp(0.0, key.most())
        } else {
            0.0
        }
    };
    let color = edge_color(&stored.border_color).unwrap_or([1.0; 3]);
    let channel = |index: usize| part(ClipEdgeKey::BorderColor, index, color[index]);
    ClipEdgeLook {
        corners: part(ClipEdgeKey::Corners, 0, stored.corners),
        border_width: part(ClipEdgeKey::BorderWidth, 0, stored.border_width),
        border_color: [channel(0), channel(1), channel(2)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keyframe::{is_keyable, put_key};
    use crate::time::TimeRange;

    fn clip() -> Segment {
        Segment::new("a", "m", TimeRange::new(1_000_000, 2_000_000))
    }

    #[test]
    fn an_edge_is_written_only_when_set_and_keeps_what_it_does_not_know() {
        let mut segment = clip();
        let bare = serde_json::to_value(&segment).unwrap();
        assert!(bare.get("cutlass_edge").is_none());
        let stored = serde_json::json!({
            "corners": 40.0, "border_width": 6.0, "border_color": "#ff8000", "later": [1]
        });
        let mut with = bare.clone();
        with["cutlass_edge"] = stored.clone();
        segment = serde_json::from_value(with).unwrap();
        assert!(segment.rest.get("cutlass_edge").is_none());
        assert_eq!(
            serde_json::to_value(&segment).unwrap()["cutlass_edge"],
            stored
        );
        let look = clip_edge_at(&segment, &[], Micros(1_000_000));
        assert_eq!((look.corners, look.border_width), (40.0, 6.0));
        assert_eq!(look.border_color, [1.0, 128.0 / 255.0, 0.0]);
        assert!(clip_edge_at(&clip(), &[], Micros(1_000_000)).is_none());
    }

    #[test]
    fn each_part_plays_its_keys_held_to_its_range() {
        let mut segment = clip();
        for name in CLIP_EDGE_KEYS {
            assert!(is_keyable(name), "{name}");
        }
        for (name, start, end) in [
            (CLIP_EDGE_KEYS[0], 0.0, 100.0),
            (CLIP_EDGE_KEYS[1], 10.0, 900.0),
            (CLIP_EDGE_KEYS[3], 1.0, 0.0),
        ] {
            put_key(&mut segment, name, Micros(0), start);
            put_key(&mut segment, name, Micros(1_000_000), end);
        }
        let half = clip_edge_at(&segment, &[], Micros(1_500_000));
        assert!((half.corners - 50.0).abs() < 1e-9);
        assert_eq!(half.border_color, [1.0, 0.5, 1.0]);
        let end = clip_edge_at(&segment, &[], Micros(2_000_000));
        assert_eq!(end.border_width, MAX_CLIP_BORDER);
    }

    #[test]
    fn a_colour_is_six_hex_digits() {
        assert_eq!(edge_color("#000000"), Some([0.0; 3]));
        for bad in ["", "ffffff", "#fff", "#gggggg", "#ffffff00", "#+fffff"] {
            assert_eq!(edge_color(bad), None, "{bad}");
        }
    }
}
