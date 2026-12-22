use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// A pair of floats. Scale, translation, and shadow offset all use this shape.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Point {
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Point {
    pub fn new(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            rest: Map::new(),
        }
    }

    /// Both zero and nothing else stored: a pivot at the middle, which is
    /// left out of the stored clip.
    #[must_use]
    pub fn is_origin(&self) -> bool {
        self.x == 0.0 && self.y == 0.0 && self.rest.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Flip {
    #[serde(default)]
    pub horizontal: bool,
    #[serde(default)]
    pub vertical: bool,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// Where a picture drawn in 3D sits in depth and how it is tilted.
///
/// Axes: x right, y up, z toward the viewer. With `on` off the picture is
/// drawn flat on the canvas, as before there was 3D, whatever the other
/// fields hold, so turning 3D off and on again keeps them. With it on the
/// picture is a flat card in space seen through the camera; at `z` 0 and
/// no tilt it lands exactly where it would flat. A space that is off and
/// all zero is not stored.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Space {
    #[serde(default)]
    pub on: bool,
    /// Toward the viewer, in half canvas widths, as `transform.x` moves
    /// right: a card at 1 is half a canvas width nearer than the canvas.
    #[serde(default)]
    pub z: f64,
    /// Degrees about the card's horizontal line through its pivot;
    /// positive tips its top edge away from the viewer.
    #[serde(default)]
    pub rotation_x: f64,
    /// Degrees about the card's vertical line through its pivot; positive
    /// turns its right edge away from the viewer.
    #[serde(default)]
    pub rotation_y: f64,
    /// How far toward the viewer of the card the point it tilts and turns
    /// about lies, in half canvas widths: 0 turns it about its own pivot,
    /// and -1 about a point half a canvas width behind it, so a turn
    /// swings it round that point as a carousel's cards go round its
    /// middle. With no tilt or turn the card stays where `z` puts it.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub pivot_z: f64,
    /// Not drawn while the camera sees its back: a word on the far side of
    /// a drum, or a card turned away, is hidden instead of showing through
    /// mirrored.
    #[serde(default, skip_serializing_if = "is_false")]
    pub hide_back: bool,
    /// How thick the card is, back from its face, in half canvas widths at
    /// the clip's scale 1 (it grows with the clip): above 0 the card is a
    /// slab whose sides show as it turns, its back a face of its own.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub thickness: f64,
    /// The colour of a thick card's sides, and of its back when that is
    /// hidden, as `#rrggbb`; empty is a mid grey.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub edge: String,
    /// Degrees the card curls across its width about its vertical middle
    /// line, as a page rolls: positive takes its sides away from the
    /// viewer, negative toward; 360 rolls it into a tube.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bend: f64,
    /// How far a wave across the canvas pushes the card toward the viewer,
    /// in half canvas widths: each point of the card moves by
    /// `wave × sin(360° × x / wave_length + wave_phase)`, `x` its place
    /// across the canvas from the middle in half widths. The wave belongs
    /// to the canvas, not the card, so a row of cards with the same wave
    /// meets at its edges as one ribbon.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub wave: f64,
    /// The wave's length in half canvas widths; 0 reads as 1.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub wave_length: f64,
    /// Where the wave starts, in degrees; keying it runs the wave along.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub wave_phase: f64,
    /// The lens, in mm, of a small camera of the clip's own that stands
    /// square in front of its pivot and sees nothing else, so its bend and
    /// tilts look the same wherever on the canvas it sits; shorter curls
    /// it more strongly, and the clip keeps its size. 0 is the camera that
    /// sees the canvas.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub own_lens: f64,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// The shortest and the longest lens of a clip's own camera, in mm.
pub const OWN_LENS: (f64, f64) = (10.0, 200.0);

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if passes a reference"
)]
fn is_false(value: &bool) -> bool {
    !*value
}

impl Space {
    /// The lens of the clip's own camera (see [`Self::own_lens`]), held to
    /// what one can have; `None` when the canvas's camera sees it.
    #[must_use]
    pub fn lens(&self) -> Option<f64> {
        (self.own_lens.is_finite() && self.own_lens > 0.0)
            .then(|| self.own_lens.clamp(OWN_LENS.0, OWN_LENS.1))
    }

    /// How far turning about a pivot off the card moves the card's own
    /// pivot, in half canvas widths along x (right), y (up) and z (toward
    /// the viewer): 0 with no tilt or turn, or with `pivot_z` 0.
    #[must_use]
    pub fn swing(&self) -> [f64; 3] {
        if self.pivot_z == 0.0 {
            return [0.0; 3];
        }
        let (sin_x, cos_x) = self.rotation_x.to_radians().sin_cos();
        let (sin_y, cos_y) = self.rotation_y.to_radians().sin_cos();
        // The card sits -pivot_z along z from the point it turns about:
        // tipped about x, then turned about y, as the card itself is.
        let d = self.pivot_z;
        [-d * cos_x * sin_y, -d * sin_x, d - d * cos_x * cos_y]
    }

    /// Whether the card is more than a flat plane: thick, bent or waved.
    #[must_use]
    pub fn is_solid(&self) -> bool {
        self.thickness != 0.0 || self.bend != 0.0 || self.wave != 0.0
    }

    /// The wave's length in half canvas widths: 1 when unset or not a
    /// length.
    #[must_use]
    pub fn wave_span(&self) -> f64 {
        if self.wave_length.is_finite() && self.wave_length > 0.0 {
            self.wave_length
        } else {
            1.0
        }
    }

    /// Off with nothing set: left out of the stored clip.
    #[must_use]
    pub fn is_flat(&self) -> bool {
        !self.on
            && self.z == 0.0
            && self.rotation_x == 0.0
            && self.rotation_y == 0.0
            && self.pivot_z == 0.0
            && !self.hide_back
            && is_zero(&self.own_lens)
            && self.thickness == 0.0
            && self.edge.is_empty()
            && self.bend == 0.0
            && self.wave == 0.0
            && self.wave_length == 0.0
            && self.wave_phase == 0.0
            && self.rest.is_empty()
    }
}

/// The picture placed on the canvas. Identity is scale 1, no rotation, no move, opaque.
///
/// `bounding_box` and any other key this model does not name stay in `rest`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub scale: Point,
    pub rotation: f64,
    pub transform: Point,
    pub flip: Flip,
    pub alpha: f64,
    /// The point of the picture that `rotation` turns it about and `scale`
    /// sizes it about, as a share of its own half size from its middle with
    /// y up: (0, 0) is the middle, (-1, -1) the lower left corner, and a
    /// point past 1 lies outside the picture. `transform` still says where
    /// the picture's middle sits when it is neither turned nor scaled, so
    /// moving the pivot does not move such a picture. A pivot at the middle
    /// is not stored.
    #[serde(default, skip_serializing_if = "Point::is_origin")]
    pub pivot: Point,
    /// Depth and tilt, for a picture drawn in 3D.
    #[serde(default, skip_serializing_if = "Space::is_flat")]
    pub space: Space,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Default for Clip {
    fn default() -> Self {
        Self {
            scale: Point::new(1.0, 1.0),
            rotation: 0.0,
            transform: Point::new(0.0, 0.0),
            flip: Flip::default(),
            alpha: 1.0,
            pivot: Point::default(),
            space: Space::default(),
            rest: Map::new(),
        }
    }
}

/// When `on` is set, one scale value drives both axes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UniformScale {
    pub on: bool,
    pub value: f64,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Default for UniformScale {
    fn default() -> Self {
        Self {
            on: true,
            value: 1.0,
            rest: Map::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_null_clip_is_identity() {
        #[derive(Deserialize)]
        struct Wrap {
            #[serde(default, deserialize_with = "crate::serde_util::null_as_default")]
            clip: Clip,
        }
        let wrap: Wrap = serde_json::from_str(r#"{"clip":null}"#).unwrap();
        assert_eq!(wrap.clip, Clip::default());
        assert_eq!(wrap.clip.alpha, 1.0);
        assert_eq!(wrap.clip.scale, Point::new(1.0, 1.0));
    }

    #[test]
    fn a_clip_keeps_bounding_box() {
        let clip: Clip = serde_json::from_str(
            r#"{"scale":{"x":1.0,"y":2.0},"rotation":0.0,"transform":{"x":0.0,"y":0.0},"flip":{"horizontal":false,"vertical":false},"alpha":1.0,"bounding_box":{"left":1}}"#,
        )
        .unwrap();
        let json = serde_json::to_value(&clip).unwrap();
        assert_eq!(json["bounding_box"]["left"], 1);
        assert_eq!(json["scale"]["y"], 2.0);
    }

    #[test]
    fn a_space_is_stored_only_when_it_is_set() {
        let stored = r#"{"scale":{"x":1.0,"y":1.0},"rotation":0.0,"transform":{"x":0.0,"y":0.0},"flip":{"horizontal":false,"vertical":false},"alpha":1.0}"#;
        // A clip written before there was 3D is flat, and is written back
        // as it was.
        let clip: Clip = serde_json::from_str(stored).unwrap();
        assert!(clip.space.is_flat());
        let json = serde_json::to_value(&clip).unwrap();
        assert!(json.get("space").is_none());
        assert_eq!(json, serde_json::from_str::<Value>(stored).unwrap());
        // A space that is set comes back, with a key this model does not
        // name; one switched off keeps its depth and tilt.
        for on in [true, false] {
            let mut clip = clip.clone();
            clip.space = Space {
                on,
                z: -0.5,
                rotation_x: 12.0,
                rotation_y: -30.0,
                pivot_z: -0.8,
                hide_back: true,
                thickness: 0.05,
                edge: "#203040".into(),
                bend: 40.0,
                wave: 0.1,
                wave_length: 0.75,
                wave_phase: 90.0,
                own_lens: 24.0,
                rest: Map::new(),
            };
            clip.space.rest.insert("later".into(), Value::from(3));
            let json = serde_json::to_value(&clip).unwrap();
            assert_eq!(json["space"]["rotation_y"], -30.0);
            assert_eq!(json["space"]["pivot_z"], -0.8);
            assert_eq!(json["space"]["hide_back"], true);
            assert_eq!(json["space"]["thickness"], 0.05);
            assert_eq!(json["space"]["edge"], "#203040");
            assert_eq!(json["space"]["bend"], 40.0);
            assert_eq!(json["space"]["wave"], 0.1);
            assert_eq!(json["space"]["wave_length"], 0.75);
            assert_eq!(json["space"]["wave_phase"], 90.0);
            assert_eq!(json["space"]["later"], 3);
            let back: Clip = serde_json::from_value(json).unwrap();
            assert_eq!(back, clip);
        }
        // Hostile values read as numbers or refuse; they never panic.
        let bad = r#"{"scale":{"x":1.0,"y":1.0},"rotation":0.0,"transform":{"x":0.0,"y":0.0},"flip":{"horizontal":false,"vertical":false},"alpha":1.0,"space":{"on":"yes"}}"#;
        assert!(serde_json::from_str::<Clip>(bad).is_err());
    }

    #[test]
    fn a_card_turned_about_a_point_behind_it_goes_round_that_point() {
        let near = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12);
        let mut space = Space {
            on: true,
            z: 0.5,
            pivot_z: -0.5,
            ..Space::default()
        };
        // Unturned it stays put.
        assert!(near(space.swing(), [0.0; 3]));
        // A quarter turn (right edge away) takes it to the right of the
        // middle, level with it; a half turn to behind it.
        space.rotation_y = 90.0;
        assert!(near(space.swing(), [0.5, 0.0, -0.5]), "{:?}", space.swing());
        space.rotation_y = 180.0;
        assert!(near(space.swing(), [0.0, 0.0, -1.0]), "{:?}", space.swing());
        // Tipped a quarter, top away, its face comes up: it goes over
        // the point, facing up.
        space.rotation_y = 0.0;
        space.rotation_x = 90.0;
        assert!(near(space.swing(), [0.0, 0.5, -0.5]), "{:?}", space.swing());
        // Turned about its own pivot it does not move.
        space.pivot_z = 0.0;
        assert!(near(space.swing(), [0.0; 3]));
    }

    #[test]
    fn a_pivot_is_stored_only_when_it_is_off_the_middle() {
        let stored = r#"{"scale":{"x":1.0,"y":1.0},"rotation":0.0,"transform":{"x":0.0,"y":0.0},"flip":{"horizontal":false,"vertical":false},"alpha":1.0}"#;
        // A clip written before there was a pivot turns about its middle,
        // and is written back with no pivot.
        let clip: Clip = serde_json::from_str(stored).unwrap();
        assert!(clip.pivot.is_origin());
        let json = serde_json::to_value(&clip).unwrap();
        assert!(json.get("pivot").is_none());
        assert_eq!(json, serde_json::from_str::<Value>(stored).unwrap());
        // A pivot off the middle is kept through the store.
        let mut hinged = clip;
        hinged.pivot = Point::new(-1.0, 0.5);
        let json = serde_json::to_value(&hinged).unwrap();
        assert_eq!(json["pivot"]["x"], -1.0);
        assert_eq!(json["pivot"]["y"], 0.5);
        let back: Clip = serde_json::from_value(json).unwrap();
        assert_eq!(back, hinged);
        assert!(!back.pivot.is_origin());
    }
}
