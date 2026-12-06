//! A clip's speed curve and pitch for the phones, and the curve graph's
//! rules so a phone drags its points as the desktop does.

use cutlass_ffi::SegmentId;

use crate::{Editor, EditorError};

/// A point of a speed curve: `x` the share of the clip, 0 to 1, and `y`
/// the speed there.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct CurvePoint {
    pub x: f64,
    pub y: f64,
}

/// A curve the Curve tab offers.
#[derive(Clone, Debug, uniffi::Record)]
pub struct SpeedCurvePreset {
    pub id: String,
    pub label: String,
    pub points: Vec<CurvePoint>,
}

/// How a clip plays its source.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ClipSpeed {
    /// Its constant speed; 1 while it runs on a curve.
    pub speed: f64,
    /// The curve it runs on, empty at a constant speed.
    pub curve: Vec<CurvePoint>,
    /// The preset id the curve is, empty for none or a curve of its own.
    pub preset: String,
    pub change_pitch: bool,
    pub source_us: i64,
    pub length_us: i64,
    /// Only a video takes a curve.
    pub takes_curve: bool,
}

fn out(points: &[(f64, f64)]) -> Vec<CurvePoint> {
    points.iter().map(|&(x, y)| CurvePoint { x, y }).collect()
}

fn into(points: &[CurvePoint]) -> Vec<(f64, f64)> {
    points.iter().map(|point| (point.x, point.y)).collect()
}

/// The Curve tab's presets, in order.
#[uniffi::export]
#[must_use]
pub fn speed_curve_presets() -> Vec<SpeedCurvePreset> {
    cutlass_ffi::speed_presets()
        .into_iter()
        .map(|preset| SpeedCurvePreset {
            id: preset.id,
            label: preset.label,
            points: out(&preset.points),
        })
        .collect()
}

/// What Custom starts from.
#[uniffi::export]
#[must_use]
pub fn even_speed_curve() -> Vec<CurvePoint> {
    out(&cutlass_ffi::EVEN_CURVE)
}

/// Where `speed` sits up the curve graph, 0 to 1, 1× in the middle.
#[uniffi::export]
#[must_use]
pub fn curve_height(speed: f64) -> f64 {
    cutlass_ffi::curve_height(speed)
}

/// The line the curve graph draws: `x` along, and `y` the height up the
/// graph, 0 to 1. It passes every point and bends between them as the log
/// scale bends a straight change of speed.
#[uniffi::export]
#[must_use]
pub fn curve_line(points: Vec<CurvePoint>) -> Vec<CurvePoint> {
    out(&cutlass_ffi::curve_line(&into(&points)))
}

/// The speed at `height` up the curve graph, rounded to a tenth.
#[uniffi::export]
#[must_use]
pub fn curve_speed_of_height(height: f64) -> f64 {
    cutlass_ffi::curve_speed_of_height(height)
}

/// The curve with point `index` moved to `(x, y)`: the ends keep their
/// place, a middle point stays between its neighbours. `None` for no such
/// point.
#[uniffi::export]
#[must_use]
pub fn drag_curve_point(
    points: Vec<CurvePoint>,
    index: u32,
    x: f64,
    y: f64,
) -> Option<Vec<CurvePoint>> {
    cutlass_ffi::drag_curve_point(&into(&points), index as usize, x, y).map(|moved| out(&moved))
}

/// The curve with a point added at `x` on its line. `None` at an end, on a
/// point, or when the curve is full.
#[uniffi::export]
#[must_use]
pub fn add_curve_point(points: Vec<CurvePoint>, x: f64) -> Option<Vec<CurvePoint>> {
    cutlass_ffi::add_curve_point(&into(&points), x).map(|added| out(&added))
}

/// The curve without point `index`. `None` for an end or a curve that
/// would keep fewer than two points.
#[uniffi::export]
#[must_use]
pub fn remove_curve_point(points: Vec<CurvePoint>, index: u32) -> Option<Vec<CurvePoint>> {
    cutlass_ffi::remove_curve_point(&into(&points), index as usize).map(|left| out(&left))
}

/// The point within `reach` of `x`, a share of the clip.
#[uniffi::export]
#[must_use]
pub fn curve_point_near(points: Vec<CurvePoint>, x: f64, reach: f64) -> Option<u32> {
    cutlass_ffi::curve_point_near(&into(&points), x, reach)
        .and_then(|index| u32::try_from(index).ok())
}

#[uniffi::export]
impl Editor {
    /// How the clip plays; `None` for a clip that has no speed.
    pub fn speed(&self, clip_id: String) -> Result<Option<ClipSpeed>, EditorError> {
        let speed = self.run(move |host| host.speed(&SegmentId::new(clip_id)))?;
        Ok(speed.map(|speed| ClipSpeed {
            speed: speed.speed,
            curve: out(&speed.curve),
            preset: speed.preset,
            change_pitch: speed.change_pitch,
            source_us: speed.source.0,
            length_us: speed.length.0,
            takes_curve: speed.takes_curve,
        }))
    }

    /// How long the clip would run on `curve`, or at 1× for an empty one.
    pub fn speed_length(
        &self,
        clip_id: String,
        curve: Vec<CurvePoint>,
    ) -> Result<i64, EditorError> {
        self.run(move |host| host.speed_length(&SegmentId::new(clip_id), &into(&curve)))?
            .map(|length| length.0)
            .map_err(EditorError::from)
    }

    /// Run the clip on `curve`, or at a constant 1× for an empty one. One
    /// undo step.
    pub fn set_speed_curve(
        &self,
        clip_id: String,
        curve: Vec<CurvePoint>,
    ) -> Result<(), EditorError> {
        self.edit(move |host| host.set_speed_curve(&SegmentId::new(clip_id), &into(&curve)))
    }

    /// Run the clip on the preset `id`. One undo step.
    pub fn set_speed_preset(&self, clip_id: String, id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.set_speed_preset(&SegmentId::new(clip_id), &id))
    }

    /// Let the pitch follow the speed, or keep it. One undo step.
    pub fn set_change_pitch(&self, clip_id: String, on: bool) -> Result<(), EditorError> {
        self.edit(move |host| host.set_change_pitch(&SegmentId::new(clip_id), on))
    }
}
