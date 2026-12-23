use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::enums::SpeedMode;
use crate::id::MaterialId;
use crate::time::Micros;

fn one() -> f64 {
    1.0
}

/// Why a constant-speed duration was not produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantSpeedError {
    NonPositiveDuration,
    NonPositiveSpeed,
    Unrepresentable,
    /// Curve mode is mapped by [`curve_target_duration`], not the constant quotient.
    Curve,
    /// Fewer than two points. The constant speed number stays in force.
    TooFewPoints,
}

/// Target duration of a constant speed: the source duration divided by `speed`,
/// rounded to the nearest microsecond. A non-positive duration or speed is refused.
pub fn constant_target_duration(source: Micros, speed: f64) -> Result<Micros, ConstantSpeedError> {
    if source.0 <= 0 {
        return Err(ConstantSpeedError::NonPositiveDuration);
    }
    if !speed.is_finite() || speed <= 0.0 {
        return Err(ConstantSpeedError::NonPositiveSpeed);
    }
    if source.0 > (1_i64 << 53) {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    let target = (source.0 as f64) / speed;
    let target = target.round();
    if !(target.is_finite() && target > 0.0 && target < i64::MAX as f64) {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    Ok(Micros(target as i64))
}

/// Timeline length over source length for a speed curve: one over its
/// mean speed.
///
/// `x` is the share of the clip's time on the timeline, 0 to 1, and `y` the
/// speed there, a straight line in `x` between points. The source a span
/// plays is its time times its mean speed, so the clip's source is its
/// length times the mean of `y` over 0 to 1, and its length is the source
/// over that mean. The projects of the editor this format comes from agree:
/// a 44.9 s clip curved from 1x to 4.76x is stored 15.6 s long, the source
/// over the mean 2.88x at 30 fps, with that mean as its `speed`.
///
/// Ahead of the first point and behind the last, `y` holds. A point outside
/// 0 to 1 stays in the list; only the span inside that interval counts. Two
/// points with the same `x` keep the later `y`. A `y` at or below 0 is
/// refused.
pub fn curve_speed_factor(points: &[SpeedPoint]) -> Result<f64, ConstantSpeedError> {
    let mean = curve_mean_speed(points)?;
    let factor = 1.0 / mean;
    if !factor.is_finite() || factor <= 0.0 {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    Ok(factor)
}

/// The mean of a curve's speed over the clip's time, the source it plays
/// per microsecond of timeline: the `speed` the format stores beside a
/// curve. See [`curve_speed_factor`].
pub fn curve_mean_speed(points: &[SpeedPoint]) -> Result<f64, ConstantSpeedError> {
    let corners = corners(&prepared_points(points)?);
    let mut total = 0.0;
    for pair in corners.windows(2) {
        total += played(pair[0], pair[1], 1.0)?;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    Ok(total)
}

/// The source share a curve has played by `share` of the clip's time, 0
/// at the start and 1 at the end.
pub fn curve_source_share(points: &[SpeedPoint], share: f64) -> Result<f64, ConstantSpeedError> {
    if !share.is_finite() {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    let share = share.clamp(0.0, 1.0);
    let corners = corners(&prepared_points(points)?);
    let mut total = 0.0;
    let mut by = 0.0;
    for pair in corners.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        let whole = played(left, right, 1.0)?;
        total += whole;
        if share >= right.0 {
            by += whole;
        } else if share > left.0 {
            by += played(left, right, (share - left.0) / (right.0 - left.0))?;
        }
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    Ok((by / total).clamp(0.0, 1.0))
}

/// Target duration is the source duration times [`curve_speed_factor`].
pub fn curve_target_duration(
    source: Micros,
    points: &[SpeedPoint],
) -> Result<Micros, ConstantSpeedError> {
    if source.0 <= 0 {
        return Err(ConstantSpeedError::NonPositiveDuration);
    }
    factor_target_duration(source, curve_speed_factor(points)?)
}

/// [`curve_target_duration`] for a curve whose [`curve_speed_factor`] is
/// already known, for a reader with many clips on one curve.
pub fn factor_target_duration(source: Micros, factor: f64) -> Result<Micros, ConstantSpeedError> {
    if source.0 <= 0 {
        return Err(ConstantSpeedError::NonPositiveDuration);
    }
    if source.0 > (1_i64 << 53) {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    let target = (source.0 as f64) * factor;
    let target = target.round();
    if !(target.is_finite() && target > 0.0 && target < i64::MAX as f64) {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    Ok(Micros(target as i64))
}

/// Cut a curve where `share` of its timeline length has played. Returns
/// the share of the source played by then, and the two halves' curves,
/// each stretched back over 0 to 1, so each half plays its own source over
/// its own length. `share` is strictly between 0 and 1.
pub fn split_curve(
    points: &[SpeedPoint],
    share: f64,
) -> Result<(f64, Vec<SpeedPoint>, Vec<SpeedPoint>), ConstantSpeedError> {
    if !(share.is_finite() && share > 0.0 && share < 1.0) {
        return Err(ConstantSpeedError::NonPositiveDuration);
    }
    let corners = corners(&prepared_points(points)?);
    // `x` is the clip's time, so the cut is at `share` itself.
    let x = share;
    let y = curve_speed_at(
        &corners
            .iter()
            .map(|&(cx, cy)| point(cx, cy))
            .collect::<Vec<_>>(),
        x,
    );
    let source = curve_source_share(points, x)?;
    if !(source > 0.0 && source < 1.0) {
        return Err(ConstantSpeedError::NonPositiveDuration);
    }
    let mut before: Vec<SpeedPoint> = corners
        .iter()
        .filter(|corner| corner.0 < x)
        .map(|&(cx, cy)| point(cx / x, cy))
        .collect();
    before.push(point(1.0, y));
    let mut after = vec![point(0.0, y)];
    after.extend(
        corners
            .iter()
            .filter(|corner| corner.0 > x)
            .map(|&(cx, cy)| point((cx - x) / (1.0 - x), cy)),
    );
    Ok((source, before, after))
}

fn point(x: f64, y: f64) -> SpeedPoint {
    SpeedPoint {
        x,
        y,
        rest: Map::new(),
    }
}

/// The curve from 0 to 1 as straight pieces: 0, each point inside, and 1,
/// with the speed held before the first point and after the last.
fn corners(prepared: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let at = |x: f64| -> f64 {
        let (first, last) = (prepared[0], prepared[prepared.len() - 1]);
        if x <= first.0 {
            return first.1;
        }
        if x >= last.0 {
            return last.1;
        }
        prepared
            .windows(2)
            .find(|pair| x <= pair[1].0)
            .map_or(last.1, |pair| {
                interpolate(pair[0].0, pair[0].1, pair[1].0, pair[1].1, x)
            })
    };
    let mut corners = vec![(0.0, at(0.0))];
    corners.extend(
        prepared
            .iter()
            .filter(|point| point.0 > 0.0 && point.0 < 1.0)
            .copied(),
    );
    corners.push((1.0, at(1.0)));
    corners
}

fn prepared_points(points: &[SpeedPoint]) -> Result<Vec<(f64, f64)>, ConstantSpeedError> {
    let mut indexed = Vec::with_capacity(points.len());
    for (index, point) in points.iter().enumerate() {
        if !point.x.is_finite() {
            return Err(ConstantSpeedError::Unrepresentable);
        }
        if !point.y.is_finite() || point.y <= 0.0 {
            return Err(ConstantSpeedError::NonPositiveSpeed);
        }
        indexed.push((index, point.x, point.y));
    }
    indexed.sort_by(|left, right| left.1.total_cmp(&right.1).then(left.0.cmp(&right.0)));
    let mut prepared: Vec<(f64, f64)> = Vec::new();
    for (_, x, y) in indexed {
        if let Some(last) = prepared.last_mut()
            && last.0 == x
        {
            last.1 = y;
            continue;
        }
        prepared.push((x, y));
    }
    if prepared.len() < 2 {
        return Err(ConstantSpeedError::TooFewPoints);
    }
    Ok(prepared)
}

fn interpolate(x0: f64, y0: f64, x1: f64, y1: f64, x: f64) -> f64 {
    let span = x1 - x0;
    if span == 0.0 {
        return y1;
    }
    let t = (x - x0) / span;
    y0 + (y1 - y0) * t
}

/// The source played over the first `along` (0 to 1) of the straight piece
/// from `left` to `right`, in clip-time shares: its width times the mean of
/// the speed over it, a trapezoid.
fn played(left: (f64, f64), right: (f64, f64), along: f64) -> Result<f64, ConstantSpeedError> {
    let ((x0, y0), (x1, y1)) = (left, right);
    if !(y0.is_finite() && y1.is_finite()) || y0 <= 0.0 || y1 <= 0.0 {
        return Err(ConstantSpeedError::NonPositiveSpeed);
    }
    let width = (x1 - x0) * along;
    if width <= 0.0 {
        return Ok(0.0);
    }
    let end = y0 + (y1 - y0) * along;
    let value = width * (y0 + end) / 2.0;
    if !value.is_finite() {
        return Err(ConstantSpeedError::Unrepresentable);
    }
    Ok(value)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeedPoint {
    pub x: f64,
    pub y: f64,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct CurveSpeed {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub source_platform: i32,
    #[serde(default)]
    pub speed_points: Vec<SpeedPoint>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialSpeed {
    #[serde(default)]
    pub id: MaterialId,
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub mode: SpeedMode,
    #[serde(default = "one")]
    pub speed: f64,
    #[serde(default)]
    pub curve_speed: Option<CurveSpeed>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl MaterialSpeed {
    /// Resource-mapping fallback. An absent key stays at 1.
    pub const MAPPING_SPEED: f64 = 0.0;

    pub fn constant_target(&self, source: Micros) -> Result<Micros, ConstantSpeedError> {
        if self.mode == SpeedMode::Curve {
            return Err(ConstantSpeedError::Curve);
        }
        constant_target_duration(source, self.speed)
    }
}

impl Default for MaterialSpeed {
    fn default() -> Self {
        Self {
            id: MaterialId::default(),
            kind: String::new(),
            mode: SpeedMode::Normal,
            speed: 1.0,
            curve_speed: None,
            rest: Map::new(),
        }
    }
}

/// The most points a speed curve holds, as the graph that edits it allows.
pub const MOST_CURVE_POINTS: usize = 10;

/// `points` with points put between each two at different speeds, so the
/// speed eases from one to the other along an S, slow to change at both
/// ends, instead of a straight line. The S is even on the speed graph's
/// log scale: a share `t` of the way from speed `a` to speed `b` runs at
/// `a·(b/a)^((1 − cos πt)/2)`. The points stay joined by straight lines,
/// so the curve plays as any other, and they are at most
/// [`MOST_CURVE_POINTS`], shared out over the changes in order. With no
/// room left, two points at one speed, or a speed that is not above 0,
/// those points come back as they were.
#[must_use]
pub fn eased_curve(points: &[SpeedPoint]) -> Vec<SpeedPoint> {
    let changes = |left: &SpeedPoint, right: &SpeedPoint| {
        let speeds = [left.y, right.y];
        right.x > left.x && speeds.iter().all(|y| y.is_finite() && *y > 0.0) && left.y != right.y
    };
    let changing = points
        .windows(2)
        .filter(|pair| changes(&pair[0], &pair[1]))
        .count();
    let room = MOST_CURVE_POINTS.saturating_sub(points.len());
    if changing == 0 || room == 0 {
        return points.to_vec();
    }
    let (each, more) = (room / changing, room % changing);
    let mut eased = Vec::with_capacity(points.len() + room);
    let mut seen = 0;
    for (index, point) in points.iter().enumerate() {
        eased.push(point.clone());
        let Some(next) = points.get(index + 1) else {
            break;
        };
        if !changes(point, next) {
            continue;
        }
        let inner = each + usize::from(seen < more);
        seen += 1;
        let parts = (inner + 1) as f64;
        for step in 1..=inner {
            let t = step as f64 / parts;
            let s = (1.0 - (std::f64::consts::PI * t).cos()) / 2.0;
            eased.push(SpeedPoint::new(
                point.x + t * (next.x - point.x),
                point.y * (next.y / point.y).powf(s),
            ));
        }
    }
    eased
}

impl SpeedPoint {
    /// A point at `x`, the share of the clip's time, running at `y` times speed.
    #[must_use]
    pub fn new(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            rest: Map::new(),
        }
    }
}

/// A ready-made speed curve. Each is a list of points: `x` the share of the
/// source, `y` the speed there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeedPreset {
    /// Fast, slow, fast, slow: cuts a long shot into beats.
    Montage,
    /// Quick in, a long slow middle, quick out.
    Hero,
    /// Fast, a near stop in the middle, fast again.
    Bullet,
    /// Normal, a sudden burst, normal.
    JumpCut,
    /// Starts fast and settles to normal.
    FlashIn,
    /// Starts normal and ends fast.
    FlashOut,
}

impl SpeedPreset {
    pub const ALL: [Self; 6] = [
        Self::Montage,
        Self::Hero,
        Self::Bullet,
        Self::JumpCut,
        Self::FlashIn,
        Self::FlashOut,
    ];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Montage => "Montage",
            Self::Hero => "Hero",
            Self::Bullet => "Bullet",
            Self::JumpCut => "Jump cut",
            Self::FlashIn => "Flash in",
            Self::FlashOut => "Flash out",
        }
    }

    /// The preset's points, from `x` 0 to 1.
    #[must_use]
    pub fn points(self) -> Vec<SpeedPoint> {
        let pairs: &[(f64, f64)] = match self {
            Self::Montage => &[
                (0.0, 1.0),
                (0.15, 2.5),
                (0.35, 0.6),
                (0.55, 2.5),
                (0.8, 0.6),
                (1.0, 1.0),
            ],
            Self::Hero => &[
                (0.0, 1.0),
                (0.2, 2.0),
                (0.4, 0.4),
                (0.6, 0.4),
                (0.8, 2.0),
                (1.0, 1.0),
            ],
            Self::Bullet => &[
                (0.0, 2.0),
                (0.35, 2.0),
                (0.45, 0.2),
                (0.55, 0.2),
                (0.65, 2.0),
                (1.0, 2.0),
            ],
            Self::JumpCut => &[
                (0.0, 1.0),
                (0.4, 1.0),
                (0.45, 5.0),
                (0.55, 5.0),
                (0.6, 1.0),
                (1.0, 1.0),
            ],
            Self::FlashIn => &[(0.0, 5.0), (0.3, 3.0), (0.5, 1.0), (1.0, 1.0)],
            Self::FlashOut => &[(0.0, 1.0), (0.5, 1.0), (0.7, 3.0), (1.0, 5.0)],
        };
        pairs.iter().map(|&(x, y)| SpeedPoint::new(x, y)).collect()
    }

    /// The preset `points` are, when they are one unchanged.
    #[must_use]
    pub fn of(points: &[SpeedPoint]) -> Option<Self> {
        Self::ALL.into_iter().find(|preset| {
            let own = preset.points();
            own.len() == points.len()
                && own
                    .iter()
                    .zip(points)
                    .all(|(a, b)| (a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6)
        })
    }
}

/// The speed a curve runs at `x`, the share of the clip's time: linear between
/// points and held past either end. One at no points.
#[must_use]
pub fn curve_speed_at(points: &[SpeedPoint], x: f64) -> f64 {
    let Some(first) = points.first() else {
        return 1.0;
    };
    if x <= first.x {
        return first.y;
    }
    for pair in points.windows(2) {
        let (left, right) = (&pair[0], &pair[1]);
        if x <= right.x {
            let width = right.x - left.x;
            if width <= 0.0 {
                return right.y;
            }
            return left.y + (right.y - left.y) * (x - left.x) / width;
        }
    }
    points.last().map_or(1.0, |last| last.y)
}

/// The speed curve `segment` runs on, from its speed material: `None` when
/// it plays at a constant speed or the curve has fewer than two points.
#[must_use]
pub fn segment_speed_curve(
    speeds: &[MaterialSpeed],
    segment: &crate::Segment,
) -> Option<Vec<SpeedPoint>> {
    segment.extra_material_refs.iter().find_map(|material_id| {
        let speed = speeds.iter().find(|speed| &speed.id == material_id)?;
        let points = &speed.curve_speed.as_ref()?.speed_points;
        (speed.mode == SpeedMode::Curve && points.len() >= 2).then(|| points.clone())
    })
}

#[cfg(test)]
mod eased_tests {
    use super::{MOST_CURVE_POINTS, SpeedPoint, eased_curve};

    fn curve(points: &[(f64, f64)]) -> Vec<SpeedPoint> {
        points.iter().map(|&(x, y)| SpeedPoint::new(x, y)).collect()
    }

    #[test]
    fn two_speeds_ease_along_an_s_that_is_slow_to_change_at_both_ends() {
        let eased = eased_curve(&curve(&[(0.0, 1.0), (1.0, 4.0)]));
        assert_eq!(eased.len(), MOST_CURVE_POINTS);
        assert_eq!((eased[0].x, eased[0].y), (0.0, 1.0));
        assert_eq!((eased[9].x, eased[9].y), (1.0, 4.0));
        assert!(
            eased
                .windows(2)
                .all(|pair| pair[1].x > pair[0].x && pair[1].y > pair[0].y)
        );
        // Halfway is halfway on the log scale.
        let middle = eased_curve(&curve(&[(0.0, 1.0), (0.5, 2.0), (1.0, 4.0)]));
        assert!(middle.iter().any(|point| point.x == 0.5 && point.y == 2.0));
        // The S: the first and last steps change the speed least, the
        // middle ones most.
        let step = |i: usize| (eased[i + 1].y / eased[i].y).ln();
        assert!(step(0) < step(4) / 4.0 && step(8) < step(4) / 4.0);
        assert!((step(0) - step(8)).abs() < 1e-9);
    }

    #[test]
    fn the_room_is_shared_out_over_the_changes_and_a_held_speed_stays_straight() {
        let eased = eased_curve(&curve(&[(0.0, 1.0), (0.4, 1.0), (0.7, 3.0), (1.0, 0.5)]));
        assert_eq!(eased.len(), MOST_CURVE_POINTS);
        let inside = |from: f64, to: f64| {
            eased
                .iter()
                .filter(|point| point.x > from && point.x < to)
                .count()
        };
        // Six points for two changes, the first taking the odd one out.
        assert_eq!(
            (inside(0.0, 0.4), inside(0.4, 0.7), inside(0.7, 1.0)),
            (0, 3, 3)
        );
        let falling = eased_curve(&curve(&[(0.0, 3.0), (1.0, 1.0)]));
        assert!(falling.windows(2).all(|pair| pair[1].y < pair[0].y));
    }

    #[test]
    fn a_full_curve_one_speed_or_an_unreadable_speed_comes_back_as_it_was() {
        let full: Vec<SpeedPoint> = (0..MOST_CURVE_POINTS)
            .map(|i| SpeedPoint::new(i as f64 / 9.0, 1.0 + i as f64))
            .collect();
        assert_eq!(eased_curve(&full), full);
        let even = curve(&[(0.0, 2.0), (1.0, 2.0)]);
        assert_eq!(eased_curve(&even), even);
        let stopped = curve(&[(0.0, 0.0), (1.0, 2.0)]);
        assert_eq!(eased_curve(&stopped), stopped);
        assert!(eased_curve(&[]).is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_segment_reads_its_curve_only_in_curve_mode() {
        let point = |x: f64, y: f64| SpeedPoint {
            x,
            y,
            rest: Map::new(),
        };
        let mut segment = crate::Segment::new("s", "m", crate::TimeRange::new(0, 1_000_000));
        segment.extra_material_refs.push(MaterialId::new("speed-1"));
        let mut speed = MaterialSpeed {
            id: MaterialId::new("speed-1"),
            kind: "speed".to_owned(),
            mode: SpeedMode::Curve,
            speed: 1.0,
            curve_speed: Some(CurveSpeed {
                speed_points: vec![point(0.0, 1.0), point(1.0, 2.0)],
                ..CurveSpeed::default()
            }),
            rest: Map::new(),
        };
        let read = segment_speed_curve(std::slice::from_ref(&speed), &segment).unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(read[1].y, 2.0);
        speed.mode = SpeedMode::Normal;
        assert!(segment_speed_curve(std::slice::from_ref(&speed), &segment).is_none());
        speed.mode = SpeedMode::Curve;
        speed.curve_speed.as_mut().unwrap().speed_points.truncate(1);
        assert!(segment_speed_curve(std::slice::from_ref(&speed), &segment).is_none());
        assert!(segment_speed_curve(&[], &segment).is_none());
    }

    #[test]
    fn a_split_curve_keeps_each_halfs_length_and_the_speed_at_the_cut() {
        let point = |x: f64, y: f64| SpeedPoint {
            x,
            y,
            rest: Map::new(),
        };
        let points = [point(0.0, 1.0), point(0.5, 4.0), point(1.0, 0.5)];
        let source = Micros(10_000_000);
        let whole = curve_target_duration(source, &points).unwrap().0 as f64;
        for share in [0.1, 0.3, 0.5, 0.8] {
            let (x, before, after) = split_curve(&points, share).unwrap();
            let left = curve_speed_factor(&before).unwrap() * x * source.0 as f64;
            let right = curve_speed_factor(&after).unwrap() * (1.0 - x) * source.0 as f64;
            assert!((left - share * whole).abs() < 1.0, "{share}: {left}");
            assert!(
                (right - (1.0 - share) * whole).abs() < 1.0,
                "{share}: {right}"
            );
            assert_eq!(before.last().unwrap().y, after[0].y);
        }
        let flat = [point(0.0, 2.0), point(1.0, 2.0)];
        let (x, _, _) = split_curve(&flat, 0.25).unwrap();
        assert!((x - 0.25).abs() < 1e-12);
        assert!(split_curve(&flat, 1.0).is_err());
    }

    #[test]
    fn a_speed_material_defaults_to_constant_one() {
        let speed: MaterialSpeed =
            serde_json::from_str(r#"{"id":"s","type":"speed","mode":0,"curve_speed":null}"#)
                .unwrap();
        assert_eq!(speed.mode, SpeedMode::Normal);
        assert_eq!(speed.speed, 1.0);
        assert_ne!(speed.speed, MaterialSpeed::MAPPING_SPEED);
        assert!(speed.curve_speed.is_none());
        let absent: MaterialSpeed = serde_json::from_str("{}").unwrap();
        assert_eq!(absent.speed, 1.0);
        let curve: MaterialSpeed = serde_json::from_str(
            r#"{"id":"c","type":"speed","mode":1,"speed":1.0,"curve_speed":{"name":"","speed_points":[{"x":0.0,"y":1.0,"z":1},{"x":1.0,"y":1.0}]}}"#,
        )
        .unwrap();
        assert_eq!(curve.mode, SpeedMode::Curve);
        let points = curve.curve_speed.as_ref().unwrap().speed_points.clone();
        assert_eq!(points.len(), 2);
        assert_eq!(points[0].rest["z"], 1);
        assert_eq!(
            curve.constant_target(Micros(1_000_000)),
            Err(ConstantSpeedError::Curve)
        );
    }

    #[test]
    fn a_constant_speed_maps_source_duration_onto_the_target() {
        assert_eq!(
            constant_target_duration(Micros(2_000_000), 2.0),
            Ok(Micros(1_000_000))
        );
        assert_eq!(
            constant_target_duration(Micros(1_000_000), 0.5),
            Ok(Micros(2_000_000))
        );
        assert_eq!(
            constant_target_duration(Micros(1_000_000), 1.5),
            Ok(Micros(666_667))
        );
        assert_eq!(
            MaterialSpeed::default().constant_target(Micros(2_000_000)),
            Ok(Micros(2_000_000))
        );
        assert_eq!(
            constant_target_duration(Micros(0), 1.0),
            Err(ConstantSpeedError::NonPositiveDuration)
        );
        assert_eq!(
            constant_target_duration(Micros(1_000), 0.0),
            Err(ConstantSpeedError::NonPositiveSpeed)
        );
        assert_eq!(
            constant_target_duration(Micros(1_000), f64::NAN),
            Err(ConstantSpeedError::NonPositiveSpeed)
        );
    }

    fn point(x: f64, y: f64) -> SpeedPoint {
        SpeedPoint {
            x,
            y,
            rest: Map::new(),
        }
    }

    #[test]
    fn a_curve_plays_its_mean_speed_over_the_clips_time() {
        let flat = [point(0.0, 1.0), point(1.0, 1.0)];
        assert_eq!(
            curve_target_duration(Micros(2_000_000), &flat),
            Ok(Micros(2_000_000))
        );
        let twice = [point(0.0, 2.0), point(1.0, 2.0)];
        assert_eq!(
            curve_target_duration(Micros(2_000_000), &twice),
            Ok(Micros(1_000_000))
        );
        // A ramp from 1x to 2x averages 1.5x over the clip's time.
        let ramp = [point(0.0, 1.0), point(1.0, 2.0)];
        assert_eq!(
            curve_target_duration(Micros(1_000_000), &ramp),
            Ok(Micros(666_667))
        );
        assert_eq!(curve_mean_speed(&ramp), Ok(1.5));
        let held = [point(0.25, 2.0), point(0.75, 2.0)];
        assert_eq!(
            curve_target_duration(Micros(2_000_000), &held),
            Ok(Micros(1_000_000))
        );
        let later = [point(0.0, 1.0), point(0.0, 4.0), point(1.0, 4.0)];
        assert_eq!(
            curve_target_duration(Micros(1_000_000), &later),
            Ok(Micros(250_000))
        );
        assert_eq!(
            curve_speed_factor(&[point(0.0, 0.0), point(1.0, 1.0)]),
            Err(ConstantSpeedError::NonPositiveSpeed)
        );
        assert_eq!(
            curve_speed_factor(&[point(0.0, 1.0)]),
            Err(ConstantSpeedError::TooFewPoints)
        );
        let crossing = [point(-0.2, 1.0), point(1.2, 3.0)];
        // From 1 2/7x at 0 to 2 5/7x at 1: a mean of 2x.
        assert_eq!(
            curve_target_duration(Micros(1_000_000), &crossing),
            Ok(Micros(500_000))
        );
    }

    #[test]
    fn a_curve_matches_a_project_from_the_editor_the_format_comes_from() {
        // Its "curve test": 44.9 s of source curved from 1x to 4.76x, stored
        // 15.6 s long (the source over the mean, at 30 fps) with that mean
        // as the speed.
        let points = [point(0.0, 1.0), point(1.0, 4.760_742_187_5)];
        assert_eq!(curve_mean_speed(&points), Ok(2.880_371_093_75));
        let length = curve_target_duration(Micros(44_900_000), &points).unwrap();
        assert_eq!((length.0 as f64 / 1e6 * 30.0).round() / 30.0, 15.6);
    }

    #[test]
    fn a_curve_plays_its_source_by_the_area_under_its_speed() {
        let ramp = [point(0.0, 1.0), point(1.0, 3.0)];
        // Half the clip's time at 1x to 2x plays 1.5 of the whole 4 shares.
        assert!((curve_source_share(&ramp, 0.5).unwrap() - 1.5 / 4.0).abs() < 1e-12);
        assert_eq!(curve_source_share(&ramp, 0.0), Ok(0.0));
        assert_eq!(curve_source_share(&ramp, 1.0), Ok(1.0));
        let (source, before, after) = split_curve(&ramp, 0.5).unwrap();
        assert!((source - 1.5 / 4.0).abs() < 1e-12);
        let at = |points: &[SpeedPoint]| points.iter().map(|p| (p.x, p.y)).collect::<Vec<_>>();
        assert_eq!(at(&before), [(0.0, 1.0), (1.0, 2.0)]);
        assert_eq!(at(&after), [(0.0, 2.0), (1.0, 3.0)]);
    }

    #[test]
    fn each_preset_is_a_curve_that_changes_the_length_and_is_known_again() {
        for preset in SpeedPreset::ALL {
            let points = preset.points();
            let factor = curve_speed_factor(&points).unwrap();
            assert!(
                factor > 0.0 && (factor - 1.0).abs() > 0.01,
                "{preset:?} {factor}"
            );
            assert_eq!(SpeedPreset::of(&points), Some(preset));
            assert!((curve_speed_at(&points, 0.0) - points[0].y).abs() < 1e-9);
        }
        // Flash in plays its fast start in less time than a normal one.
        assert!(curve_speed_factor(&SpeedPreset::FlashIn.points()).unwrap() < 1.0);
        let mut moved = SpeedPreset::Hero.points();
        moved[2].y = 0.5;
        assert_eq!(SpeedPreset::of(&moved), None);
        assert!((curve_speed_at(&moved, 0.3) - 1.25).abs() < 1e-9);
        assert!((curve_speed_at(&[], 0.5) - 1.0).abs() < 1e-9);
    }
}
