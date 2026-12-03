use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::id::MaterialId;

/// A camera clip's material `type`.
pub const CAMERA_TYPE: &str = "camera";
/// A new camera's lens, in millimetres on a [`CAMERA_FRAME_MM`] frame: the
/// lens the default camera has, which sees the canvas plane pixel for pixel.
pub const CAMERA_LENS_MM: f64 = 50.0;
/// The width of the frame a camera's lens is measured on, in millimetres.
pub const CAMERA_FRAME_MM: f64 = 36.0;

/// A camera clip's own settings. Where it stands and where it looks are
/// the clip's: its position across and up, its depth and its two tilts,
/// and its spin, all keyed as a clip's are.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialCamera {
    #[serde(default)]
    pub id: MaterialId,
    #[serde(default, rename = "type")]
    pub kind: String,
    /// The lens, in millimetres on a [`CAMERA_FRAME_MM`] frame.
    #[serde(default = "lens_default")]
    pub lens: f64,
    /// The id of the Cutlass camera move played across the clip, on top
    /// of its own pose; empty for none.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub preset: String,
    /// The depth in the scene the camera keeps sharp, in half canvas
    /// widths toward the viewer as a clip's depth is: 0 is the canvas
    /// plane.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub focus: f64,
    /// How soft what is off that depth is drawn, from 0 (all sharp) to 1.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub blur: f64,
    /// The blades of the lens's iris, which give what is off the focus
    /// their shape: 0 for a round opening, else 3 to [`MOST_BLADES`], a
    /// straight-edged one with a corner at the top.
    #[serde(default, skip_serializing_if = "is_round")]
    pub blades: u8,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

fn lens_default() -> f64 {
    CAMERA_LENS_MM
}

/// The most blades an iris has.
pub const MOST_BLADES: u8 = 9;

/// Whether `blades` is an iris a camera can have: 0 (round) or 3 to
/// [`MOST_BLADES`].
#[must_use]
pub const fn blades_read(blades: u8) -> bool {
    blades == 0 || (blades >= 3 && blades <= MOST_BLADES)
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_round(blades: &u8) -> bool {
    *blades == 0
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

impl Default for MaterialCamera {
    fn default() -> Self {
        Self {
            id: MaterialId::default(),
            kind: CAMERA_TYPE.to_owned(),
            lens: CAMERA_LENS_MM,
            preset: String::new(),
            focus: 0.0,
            blur: 0.0,
            blades: 0,
            rest: Map::new(),
        }
    }
}

/// The field of view across a frame, in degrees, of a lens `lens` mm long.
#[must_use]
pub fn field_of_view(lens: f64) -> f64 {
    2.0 * (CAMERA_FRAME_MM / 2.0 / lens).atan().to_degrees()
}

/// The lens, in mm, that sees `degrees` across the frame.
#[must_use]
pub fn lens_for_view(degrees: f64) -> f64 {
    CAMERA_FRAME_MM / 2.0 / (degrees.to_radians() / 2.0).tan()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_camera_reads_its_lens_or_the_default() {
        let read: MaterialCamera =
            serde_json::from_value(serde_json::json!({"id": "c", "type": "camera"}))
                .expect("camera");
        assert_eq!(read.lens, CAMERA_LENS_MM);
        let wide: MaterialCamera = serde_json::from_value(
            serde_json::json!({"id": "c", "type": "camera", "lens": 24.0, "later": 1}),
        )
        .expect("camera");
        assert_eq!(wide.lens, 24.0);
        let back = serde_json::to_value(&wide).expect("json");
        assert_eq!(back["lens"], 24.0);
        assert_eq!(back["later"], 1);
        // All sharp unless it says otherwise, and not written when so.
        assert_eq!((wide.focus, wide.blur), (0.0, 0.0));
        assert!(back.get("focus").is_none() && back.get("blur").is_none());
        let soft: MaterialCamera = serde_json::from_value(
            serde_json::json!({"id": "c", "type": "camera", "focus": -0.4, "blur": 0.3}),
        )
        .expect("camera");
        assert_eq!((soft.focus, soft.blur), (-0.4, 0.3));
    }

    #[test]
    fn a_lens_is_also_a_field_of_view() {
        // A 36 mm frame on an 18 mm lens sees 90 degrees.
        assert!((field_of_view(18.0) - 90.0).abs() < 1e-9);
        assert!((field_of_view(50.0) - 39.597_752_709_049_88).abs() < 1e-9);
        assert!((lens_for_view(field_of_view(35.0)) - 35.0).abs() < 1e-9);
    }
}
