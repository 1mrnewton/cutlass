//! A picture's colour grade for a phone: HSL, curves and wheels read at
//! the playhead and changed one at a time, each change one undo step. The
//! requests and how a keyed setting is keyed are the editor's.

use cutlass_effects::{CurveChannel, HSL_COLORS, Wheel, WheelSetting};
use cutlass_model::MaterialId;
use cutlass_session::{Micros, SegmentId};

use crate::{FfiError, PhoneHost, clip};

/// How many points of a curve's shape [`PhoneHost::grade`] gives.
pub const CURVE_SAMPLES: usize = 65;

/// One wheel: the puck in the unit circle and the ring, -1 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhoneWheel {
    pub x: f64,
    pub y: f64,
    pub luma: f64,
}

/// One curve: its points and the shape they draw.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhoneCurve {
    /// `(x, y)` from 0 to 1, by x. None is the straight line.
    pub points: Vec<(f64, f64)>,
    /// The curve's height at [`CURVE_SAMPLES`] steps from 0 to 1, as it
    /// renders.
    pub shape: Vec<f64>,
}

/// A clip's grade at a moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhoneGrade {
    /// Hue, saturation and lightness, -1 to 1, for each of [`HSL_COLORS`].
    pub hsl: Vec<[f64; 3]>,
    /// RGB, red, green and blue.
    pub curves: Vec<PhoneCurve>,
    /// Lift, gamma and gain.
    pub wheels: Vec<PhoneWheel>,
}

/// The names of the HSL colours, red first.
#[must_use]
pub fn hsl_colors() -> Vec<String> {
    HSL_COLORS.iter().map(|&name| name.to_owned()).collect()
}

fn narrow(points: &[(f64, f64)]) -> Vec<(f32, f32)> {
    points
        .iter()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|&(x, y)| (x as f32, y as f32))
        .collect()
}

fn widen(points: &[(f32, f32)]) -> Vec<(f64, f64)> {
    points
        .iter()
        .map(|&(x, y)| (f64::from(x), f64::from(y)))
        .collect()
}

/// The shape `points` draw, as [`PhoneCurve::shape`]: for drawing a curve
/// while a point is dragged.
#[must_use]
pub fn curve_shape(points: &[(f64, f64)]) -> Vec<f64> {
    shape(&narrow(points))
}

/// A stored curve's points as the editor shows them: the straight line's
/// ends when it has fewer than two.
#[must_use]
pub fn grade_curve_points(stored: &[(f64, f64)]) -> Vec<(f64, f64)> {
    widen(&cutlass_editor::grade_curve_points(&narrow(stored)))
}

/// `points` with `point` added in x order, and where it went; `None` when
/// the curve is full.
#[must_use]
pub fn grade_add_point(
    points: &[(f64, f64)],
    point: (f64, f64),
) -> Option<(Vec<(f64, f64)>, usize)> {
    let mut points = narrow(points);
    let at = cutlass_editor::grade_add_point(&mut points, (point.0 as f32, point.1 as f32))?;
    Some((widen(&points), at))
}

/// `points` with point `at` moved to `point`, kept between its neighbours.
#[must_use]
pub fn grade_move_point(points: &[(f64, f64)], at: usize, point: (f64, f64)) -> Vec<(f64, f64)> {
    let mut points = narrow(points);
    cutlass_editor::grade_move_point(&mut points, at, (point.0 as f32, point.1 as f32));
    widen(&points)
}

/// `points` without point `at`, keeping at least two.
#[must_use]
pub fn grade_remove_point(points: &[(f64, f64)], at: usize) -> Vec<(f64, f64)> {
    let mut points = narrow(points);
    cutlass_editor::grade_remove_point(&mut points, at);
    widen(&points)
}

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

fn shape(points: &[(f32, f32)]) -> Vec<f64> {
    let table = cutlass_effects::curve_table(points);
    (0..CURVE_SAMPLES)
        .map(|step| {
            let at = step * (table.len() - 1) / (CURVE_SAMPLES - 1);
            f64::from(table[at])
        })
        .collect()
}

impl PhoneHost {
    /// Whether `segment_id` takes a grade: a picture on the main or an
    /// overlay row, or an adjustment layer.
    fn graded(&self, segment_id: &SegmentId) -> Result<(), FfiError> {
        if self.adjust_sliders(segment_id).is_none() {
            return Err(refused("only a picture or adjustment layer takes a grade"));
        }
        clip::unlocked(self.draft(), segment_id)?;
        Ok(())
    }

    /// The grade of picture `segment_id` at `time`, each keyed setting as
    /// it plays there; `None` for a clip that takes none.
    #[must_use]
    pub fn grade(&self, segment_id: &SegmentId, time: Micros) -> Option<PhoneGrade> {
        self.adjust_sliders(segment_id)?;
        let grade = cutlass_editor::clip_grade(self.draft(), segment_id, time)?;
        Some(PhoneGrade {
            hsl: grade.hsl.iter().map(|parts| parts.map(f64::from)).collect(),
            curves: CurveChannel::ALL
                .iter()
                .map(|&channel| {
                    let points = grade.curve(channel);
                    PhoneCurve {
                        points: points
                            .iter()
                            .map(|&(x, y)| (f64::from(x), f64::from(y)))
                            .collect(),
                        shape: shape(points),
                    }
                })
                .collect(),
            wheels: Wheel::ALL
                .iter()
                .map(|&wheel| {
                    let setting = grade.wheel(wheel);
                    PhoneWheel {
                        x: f64::from(setting.x),
                        y: f64::from(setting.y),
                        luma: f64::from(setting.luma),
                    }
                })
                .collect(),
        })
    }

    /// Set HSL colour `color` (0 red to 7 magenta) of `segment_id` to hue,
    /// saturation and lightness `values`, keyed at `time` where keyed. One
    /// undo step.
    pub fn set_hsl(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        color: u8,
        values: [f64; 3],
    ) -> Result<(), FfiError> {
        self.graded(segment_id)?;
        if usize::from(color) >= HSL_COLORS.len() {
            return Err(refused("there is no such colour"));
        }
        let values = values.map(|value| value.clamp(-1.0, 1.0));
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let requests = cutlass_editor::hsl_requests(
            self.draft(),
            segment_id,
            time,
            color,
            values,
            MaterialId::new(ids.make("hsl")),
        );
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Set curve `channel` (0 RGB, 1 red, 2 green, 3 blue) of `segment_id`
    /// to `points`, each from 0 to 1; none is the straight line. One undo
    /// step.
    pub fn set_curve(
        &mut self,
        segment_id: &SegmentId,
        channel: u8,
        points: &[(f64, f64)],
    ) -> Result<(), FfiError> {
        self.graded(segment_id)?;
        let channel = *CurveChannel::ALL
            .get(usize::from(channel))
            .ok_or_else(|| refused("there is no such curve"))?;
        let points = narrow(points);
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let request = cutlass_editor::curve_request(
            segment_id,
            channel,
            &points,
            MaterialId::new(ids.make("curves")),
        );
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Set wheel `wheel` (0 lift, 1 gamma, 2 gain) of `segment_id` to
    /// `setting`, the puck held inside its circle, keyed at `time` where
    /// keyed. One undo step.
    pub fn set_wheel(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        wheel: u8,
        setting: PhoneWheel,
    ) -> Result<(), FfiError> {
        self.graded(segment_id)?;
        let wheel = *Wheel::ALL
            .get(usize::from(wheel))
            .ok_or_else(|| refused("there is no such wheel"))?;
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let requests = cutlass_editor::wheel_requests(
            self.draft(),
            segment_id,
            time,
            wheel,
            WheelSetting {
                x: setting.x as f32,
                y: setting.y as f32,
                luma: setting.luma as f32,
            },
            MaterialId::new(ids.make("wheels")),
        );
        self.apply(self.revision(), &requests)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cutlass_session::Micros;

    use super::{CURVE_SAMPLES, PhoneWheel};
    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn a_picture_is_graded_by_hsl_curve_and_wheel_each_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        let grade = host.grade(&clip, Micros(0)).unwrap();
        assert_eq!(grade.hsl.len(), 8);
        assert_eq!(grade.curves.len(), 4);
        assert_eq!(grade.wheels.len(), 3);
        let straight = &grade.curves[0].shape;
        assert_eq!(straight.len(), CURVE_SAMPLES);
        assert!((straight[CURVE_SAMPLES / 2] - 0.5).abs() < 0.02);

        let revision = host.revision();
        host.set_hsl(&clip, Micros(0), 5, [0.2, -0.5, 2.0]).unwrap();
        assert_eq!(host.revision(), revision + 1);
        let hsl = host.grade(&clip, Micros(0)).unwrap().hsl[5];
        assert!((hsl[0] - 0.2).abs() < 1e-4 && (hsl[1] + 0.5).abs() < 1e-4);
        assert!((hsl[2] - 1.0).abs() < 1e-4);
        assert!(host.set_hsl(&clip, Micros(0), 8, [0.0; 3]).is_err());

        host.set_curve(&clip, 0, &[(0.0, 0.0), (0.5, 0.7), (1.0, 1.0)])
            .unwrap();
        let rgb = &host.grade(&clip, Micros(0)).unwrap().curves[0];
        assert_eq!(rgb.points.len(), 3);
        assert!(rgb.shape[CURVE_SAMPLES / 2] > 0.6);
        assert!(host.set_curve(&clip, 4, &[]).is_err());

        host.set_wheel(
            &clip,
            Micros(0),
            2,
            PhoneWheel {
                x: 3.0,
                y: 0.0,
                luma: 0.25,
            },
        )
        .unwrap();
        let gain = host.grade(&clip, Micros(0)).unwrap().wheels[2];
        assert!((gain.x - 1.0).abs() < 1e-4 && (gain.luma - 0.25).abs() < 1e-4);

        host.undo().unwrap();
        assert_eq!(
            host.grade(&clip, Micros(0)).unwrap().wheels[2],
            PhoneWheel::default()
        );
        let title = host.add_text("Hi", "", Micros(0)).unwrap();
        assert!(host.grade(&title, Micros(0)).is_none());
    }
}
