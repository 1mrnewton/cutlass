//! A picture's colour grade for the phones: HSL, curves and wheels.

use cutlass_ffi::{Micros, PhoneWheel, SegmentId};

use crate::{Editor, EditorError};

/// One HSL colour's settings, each -1 to 1.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct HslColor {
    pub hue: f64,
    pub saturation: f64,
    pub lightness: f64,
}

/// A point on a curve, each from 0 to 1.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct CurvePoint {
    pub x: f64,
    pub y: f64,
}

/// One curve: its points, by x, and its height at even steps from 0 to 1
/// as it renders. No points is the straight line.
#[derive(Clone, Debug, uniffi::Record)]
pub struct GradeCurve {
    pub points: Vec<CurvePoint>,
    pub shape: Vec<f64>,
}

/// One colour wheel: the puck in the unit circle and the ring, -1 to 1.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct GradeWheel {
    pub x: f64,
    pub y: f64,
    pub luma: f64,
}

/// A clip's grade: HSL for each colour of `hsl_color_names`, the RGB, red,
/// green and blue curves, and the lift, gamma and gain wheels.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ClipGrade {
    pub hsl: Vec<HslColor>,
    pub curves: Vec<GradeCurve>,
    pub wheels: Vec<GradeWheel>,
}

/// The HSL colours, red first.
#[uniffi::export]
#[must_use]
pub fn hsl_color_names() -> Vec<String> {
    cutlass_ffi::hsl_colors()
}

/// A curve's points and the point a change is about.
#[derive(Clone, Debug, uniffi::Record)]
pub struct CurveEdit {
    pub points: Vec<CurvePoint>,
    pub index: u32,
}

fn pairs(points: &[CurvePoint]) -> Vec<(f64, f64)> {
    points.iter().map(|point| (point.x, point.y)).collect()
}

fn records(points: Vec<(f64, f64)>) -> Vec<CurvePoint> {
    points
        .into_iter()
        .map(|(x, y)| CurvePoint { x, y })
        .collect()
}

/// The shape `points` draw at even steps from 0 to 1, as `GradeCurve`'s:
/// for drawing a curve while a point is dragged.
#[uniffi::export]
#[must_use]
pub fn curve_shape(points: Vec<CurvePoint>) -> Vec<f64> {
    cutlass_ffi::curve_shape(&pairs(&points))
}

/// A stored curve's points as the editor shows them: the straight line's
/// ends when it has fewer than two.
#[uniffi::export]
#[must_use]
pub fn grade_curve_points(points: Vec<CurvePoint>) -> Vec<CurvePoint> {
    records(cutlass_ffi::grade_curve_points(&pairs(&points)))
}

/// `points` with a point at `x`, `y` added in x order, and where it went;
/// nil when the curve is full.
#[uniffi::export]
#[must_use]
pub fn grade_add_point(points: Vec<CurvePoint>, x: f64, y: f64) -> Option<CurveEdit> {
    cutlass_ffi::grade_add_point(&pairs(&points), (x, y)).map(|(points, index)| CurveEdit {
        points: records(points),
        index: u32::try_from(index).unwrap_or(u32::MAX),
    })
}

/// `points` with point `index` moved to `x`, `y`, kept between its
/// neighbours.
#[uniffi::export]
#[must_use]
pub fn grade_move_point(points: Vec<CurvePoint>, index: u32, x: f64, y: f64) -> Vec<CurvePoint> {
    records(cutlass_ffi::grade_move_point(
        &pairs(&points),
        index as usize,
        (x, y),
    ))
}

/// `points` without point `index`, keeping at least two.
#[uniffi::export]
#[must_use]
pub fn grade_remove_point(points: Vec<CurvePoint>, index: u32) -> Vec<CurvePoint> {
    records(cutlass_ffi::grade_remove_point(
        &pairs(&points),
        index as usize,
    ))
}

#[uniffi::export]
impl Editor {
    /// The picture's grade at `at_us`; nil for a clip that takes none.
    pub fn grade(&self, clip_id: String, at_us: i64) -> Result<Option<ClipGrade>, EditorError> {
        self.run(move |host| {
            host.grade(&SegmentId::new(clip_id), Micros(at_us))
                .map(|grade| ClipGrade {
                    hsl: grade
                        .hsl
                        .iter()
                        .map(|&[hue, saturation, lightness]| HslColor {
                            hue,
                            saturation,
                            lightness,
                        })
                        .collect(),
                    curves: grade
                        .curves
                        .into_iter()
                        .map(|curve| GradeCurve {
                            points: curve
                                .points
                                .into_iter()
                                .map(|(x, y)| CurvePoint { x, y })
                                .collect(),
                            shape: curve.shape,
                        })
                        .collect(),
                    wheels: grade
                        .wheels
                        .into_iter()
                        .map(|wheel| GradeWheel {
                            x: wheel.x,
                            y: wheel.y,
                            luma: wheel.luma,
                        })
                        .collect(),
                })
        })
    }

    /// Set HSL colour `color` (0 red to 7 magenta), keyed at `at_us` where
    /// keyed. One undo step.
    pub fn set_hsl(
        &self,
        clip_id: String,
        at_us: i64,
        color: u8,
        value: HslColor,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_hsl(
                &SegmentId::new(clip_id),
                Micros(at_us),
                color,
                [value.hue, value.saturation, value.lightness],
            )
        })
    }

    /// Set curve `channel` (0 RGB, 1 red, 2 green, 3 blue) to `points`;
    /// none is the straight line. One undo step.
    pub fn set_curve(
        &self,
        clip_id: String,
        channel: u8,
        points: Vec<CurvePoint>,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            let points: Vec<(f64, f64)> = points.iter().map(|point| (point.x, point.y)).collect();
            host.set_curve(&SegmentId::new(clip_id), channel, &points)
        })
    }

    /// Set wheel `wheel` (0 lift, 1 gamma, 2 gain), keyed at `at_us` where
    /// keyed. One undo step.
    pub fn set_wheel(
        &self,
        clip_id: String,
        at_us: i64,
        wheel: u8,
        value: GradeWheel,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_wheel(
                &SegmentId::new(clip_id),
                Micros(at_us),
                wheel,
                PhoneWheel {
                    x: value.x,
                    y: value.y,
                    luma: value.luma,
                },
            )
        })
    }
}
