use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::clip::{Clip, Point, UniformScale};
use crate::enums::KeyframeCurve;
use crate::id::MaterialId;
use crate::segment::Segment;
use crate::time::Micros;

/// One property's keys. `property_type` is stored as written.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct CommonKeyframeGroup {
    #[serde(default)]
    pub property_type: String,
    #[serde(default)]
    pub material_id: MaterialId,
    #[serde(default)]
    pub keyframe_list: Vec<CommonKeyframe>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct CommonKeyframe {
    #[serde(default)]
    pub id: String,
    /// `Line`, `CurveIn`, `CurveOut`, `CurveInOut`, or one of the free curves.
    #[serde(default, rename = "curveType")]
    pub curve_type: String,
    #[serde(default)]
    pub time_offset: Micros,
    #[serde(default)]
    pub values: Vec<f64>,
    #[serde(default)]
    pub string_value: String,
    #[serde(default, rename = "graphID")]
    pub graph_id: String,
    #[serde(default)]
    pub left_control: Point,
    #[serde(default)]
    pub right_control: Point,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// The clip at `time`, with keyframes measured from the segment start.
///
/// A key before the first sample holds that sample. A key after the last
/// holds the last. The same offset keeps the later key. A line, an empty
/// curve, `none`, and an unknown curve are a straight line, and their handles
/// are ignored. Any other curve is a cubic. The earlier key's right handle
/// and the later key's left handle are offsets from those samples. The sample
/// solves that cubic in time, and stops when the time error is under a
/// thousandth of the span. A handle that is not finite refuses the clip. A
/// key whose `graphID` names a graph in `graphs` eases the span that ends
/// at it along that graph instead, whatever its curve; a graph with no
/// points, or points that are not a Bézier chain, is a straight line. A
/// graph id with no graph leaves the curve. `KFTypeScale` drives both axes through uniform
/// scale when that switch is on, and through `clip.scale` when it is off.
/// With uniform scale on and no `KFTypeScale`, `KFTypeScaleX` drives it, as
/// the reference editor keys both axes even then. With it off,
/// `KFTypeScaleX` and `KFTypeScaleY` replace one axis each.
pub fn clip_at(
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> Option<(Clip, UniformScale)> {
    let offset = time.0.saturating_sub(segment.target.start.0);
    let mut clip = segment.clip.clone();
    let mut uniform = segment.uniform_scale.clone();
    let groups = &segment.common_keyframes;
    if let Some(value) = sample(groups, graphs, &["KFTypeAlpha", "alpha"], offset)? {
        clip.alpha = value;
    }
    if let Some(value) = sample(groups, graphs, &["KFTypeRotation", "rotation"], offset)? {
        clip.rotation = value;
    }
    if let Some(value) = sample(groups, graphs, &["KFTypePositionX"], offset)? {
        clip.transform.x = value;
    }
    if let Some(value) = sample(groups, graphs, &["KFTypePositionY"], offset)? {
        clip.transform.y = value;
    }
    if let Some(value) = sample(groups, graphs, &[POSITION_Z_KEY], offset)? {
        clip.space.z = value;
    }
    if let Some(value) = sample(groups, graphs, &[ROTATION_X_KEY], offset)? {
        clip.space.rotation_x = value;
    }
    if let Some(value) = sample(groups, graphs, &[ROTATION_Y_KEY], offset)? {
        clip.space.rotation_y = value;
    }
    if let Some(value) = sample(groups, graphs, &[BEND_KEY], offset)? {
        clip.space.bend = value;
    }
    if let Some(value) = sample(groups, graphs, &[WAVE_KEY], offset)? {
        clip.space.wave = value;
    }
    if let Some(value) = sample(groups, graphs, &[WAVE_PHASE_KEY], offset)? {
        clip.space.wave_phase = value;
    }
    let both = sample(groups, graphs, &["KFTypeScale"], offset)?;
    if uniform.on {
        let value = match both {
            Some(value) => Some(value),
            None => sample(groups, graphs, &["KFTypeScaleX"], offset)?,
        };
        if let Some(value) = value {
            uniform.value = value;
        }
    } else {
        if let Some(value) = both {
            clip.scale.x = value;
            clip.scale.y = value;
        }
        if let Some(value) = sample(groups, graphs, &["KFTypeScaleX"], offset)? {
            clip.scale.x = value;
        }
        if let Some(value) = sample(groups, graphs, &["KFTypeScaleY"], offset)? {
            clip.scale.y = value;
        }
    }
    Some((clip, uniform))
}

#[derive(Clone)]
struct KeySample<'a> {
    time: i64,
    /// The graph easing the span that ends here.
    graph: Option<&'a [GraphPoint]>,
    value: f64,
    order: usize,
    bends: bool,
    left_x: f64,
    left_y: f64,
    right_x: f64,
    right_y: f64,
}

/// The value of the groups named `names` at `offset`, as [`clip_at`] samples
/// it: `None` when a key does not read, `Some(None)` when no group has keys.
pub fn sample(
    groups: &[CommonKeyframeGroup],
    graphs: &[KeyframeGraph],
    names: &[&str],
    offset: i64,
) -> Option<Option<f64>> {
    sample_nth(groups, graphs, names, offset, 0)
}

/// [`sample`] on value `index` of keys that hold several (a pen mask's
/// points); a key with fewer is not read.
#[must_use]
pub fn sample_nth(
    groups: &[CommonKeyframeGroup],
    graphs: &[KeyframeGraph],
    names: &[&str],
    offset: i64,
    index: usize,
) -> Option<Option<f64>> {
    let mut keys = Vec::new();
    for group in groups {
        if !names.contains(&group.property_type.as_str()) {
            continue;
        }
        for key in &group.keyframe_list {
            let Some(value) = key.values.get(index).copied() else {
                continue;
            };
            if !value.is_finite() {
                return None;
            }
            let bends = bends(&key.curve_type);
            if bends
                && !(key.left_control.x.is_finite()
                    && key.left_control.y.is_finite()
                    && key.right_control.x.is_finite()
                    && key.right_control.y.is_finite())
            {
                return None;
            }
            let (left_x, left_y, right_x, right_y) = if bends {
                (
                    key.left_control.x,
                    key.left_control.y,
                    key.right_control.x,
                    key.right_control.y,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            let graph = (!key.graph_id.is_empty())
                .then(|| graphs.iter().find(|graph| graph.id == key.graph_id))
                .flatten()
                .map(|graph| graph.graph_points.as_slice());
            keys.push(KeySample {
                time: key.time_offset.0,
                graph,
                value,
                order: keys.len(),
                bends,
                left_x,
                left_y,
                right_x,
                right_y,
            });
        }
    }
    Some(sample_keys(&mut keys, offset))
}

fn bends(curve_type: &str) -> bool {
    match KeyframeCurve::parse(curve_type) {
        Some(
            KeyframeCurve::CurveOut
            | KeyframeCurve::CurveIn
            | KeyframeCurve::CurveInOut
            | KeyframeCurve::FreeCurveIn
            | KeyframeCurve::FreeCurveOut
            | KeyframeCurve::FreeCurveInOut,
        ) => true,
        Some(KeyframeCurve::Line | KeyframeCurve::None) | None => false,
    }
}

fn sample_keys(keys: &mut [KeySample<'_>], at: i64) -> Option<f64> {
    if keys.is_empty() {
        return None;
    }
    keys.sort_by(|left, right| {
        left.time
            .cmp(&right.time)
            .then(left.order.cmp(&right.order))
    });
    let mut collapsed: Vec<KeySample<'_>> = Vec::new();
    for key in keys.iter().cloned() {
        if let Some(last) = collapsed.last_mut()
            && last.time == key.time
        {
            *last = key;
            continue;
        }
        collapsed.push(key);
    }
    let first = collapsed.first()?;
    if at <= first.time {
        return Some(first.value);
    }
    let last = collapsed.last()?;
    if at >= last.time {
        return Some(last.value);
    }
    for pair in collapsed.windows(2) {
        if at >= pair[0].time && at <= pair[1].time {
            return Some(blend(&pair[0], &pair[1], at));
        }
    }
    Some(last.value)
}

fn blend(left: &KeySample<'_>, right: &KeySample<'_>, at: i64) -> f64 {
    // Two keys can be further apart than a time holds.
    let span = right.time.abs_diff(left.time) as f64;
    if span == 0.0 {
        return right.value;
    }
    let along = at.abs_diff(left.time) as f64 / span;
    let linear = left.value + (right.value - left.value) * along;
    if let Some(points) = right.graph {
        let eased = graph_ease(points, along).unwrap_or(along);
        let value = left.value + (right.value - left.value) * eased;
        return if value.is_finite() { value } else { linear };
    }
    if !left.bends && !right.bends {
        return linear;
    }
    let t = parameter(left.right_x / span, 1.0 + right.left_x / span, along);
    let curved = bezier(
        left.value,
        left.value + left.right_y,
        right.value + right.left_y,
        right.value,
        t,
    );
    if curved.is_finite() { curved } else { linear }
}

/// Cubic parameter whose horizontal bezier equals `along`.
///
/// Eight Newton steps from `along`, then bisection. A step whose time error
/// is under a thousandth of the span is kept. A query on either sample
/// returns that end.
fn parameter(cx1: f64, cx2: f64, along: f64) -> f64 {
    if along < 1e-6 {
        return 0.0;
    }
    if along > 1.0 || (1.0 - along) < 1e-6 {
        return 1.0;
    }
    let mut t = along;
    for _ in 0..8 {
        let x = horizontal(cx1, cx2, t);
        if (x - along).abs() < 1e-3 {
            return t;
        }
        let slope = horizontal_slope(cx1, cx2, t);
        if slope.abs() < 1e-6 {
            break;
        }
        t = (t - (x - along) / slope).clamp(0.0, 1.0);
    }
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..64 {
        if low >= high || (high - low) <= 1e-6 {
            return t.min(1.0);
        }
        let mid = low + (high - low) * 0.5;
        let x = horizontal(cx1, cx2, mid);
        if x < along {
            low = mid;
        } else {
            high = mid;
        }
        if (x - along).abs() < 1e-3 {
            return mid;
        }
    }
    t.min(1.0)
}

fn horizontal(cx1: f64, cx2: f64, t: f64) -> f64 {
    let (cubic, square, linear) = horizontal_terms(cx1, cx2);
    ((cubic * t + square) * t + linear) * t
}

fn horizontal_slope(cx1: f64, cx2: f64, t: f64) -> f64 {
    let (cubic, square, linear) = horizontal_terms(cx1, cx2);
    (3.0 * cubic * t + 2.0 * square) * t + linear
}

fn horizontal_terms(cx1: f64, cx2: f64) -> (f64, f64, f64) {
    (
        3.0 * cx1 - 3.0 * cx2 + 1.0,
        3.0 * cx2 - 6.0 * cx1,
        3.0 * cx1,
    )
}

fn bezier(y0: f64, y1: f64, y2: f64, y3: f64, t: f64) -> f64 {
    let rest = 1.0 - t;
    rest * rest * rest * y0 + 3.0 * rest * rest * t * y1 + 3.0 * rest * t * t * y2 + t * t * t * y3
}

/// An easing curve a key points at through its `graphID`, kept in the
/// draft's `keyframe_graph_list`. See [`crate::graphs`] for the shape.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct KeyframeGraph {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub graph_points: Vec<GraphPoint>,
    #[serde(default)]
    pub resource_id: String,
    #[serde(default)]
    pub resource_name: String,
    #[serde(default)]
    pub source_platform: i64,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// One anchor (`type` 0) or handle (`type` 1) of a graph.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct GraphPoint {
    #[serde(default)]
    pub point: Point,
    #[serde(default, rename = "type")]
    pub kind: i64,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// An editable graph is a chain of cubics with fixed endpoints. Tangents
/// may cross (Cubic Ease) and overshoot vertically (Rebound).
#[must_use]
pub fn editable_graph(points: &[GraphPoint]) -> bool {
    if points.len() < 4 || !(points.len() - 1).is_multiple_of(3) {
        return false;
    }
    let last = points.len() - 1;
    if (points[0].point.x, points[0].point.y) != (0.0, 0.0)
        || (points[last].point.x, points[last].point.y) != (1.0, 1.0)
    {
        return false;
    }
    points.iter().enumerate().all(|(i, p)| {
        let start = i - i % 3;
        p.point.x.is_finite()
            && p.point.y.is_finite()
            && if i % 3 == 0 {
                p.kind == 0 && (i == 0 || p.point.x > points[i - 3].point.x)
            } else {
                p.kind == 1
                    && (points[start].point.x..=points[start + 3].point.x).contains(&p.point.x)
            }
    })
}

impl KeyframeGraph {
    /// The graph `id` holding `preset`'s curve.
    #[must_use]
    pub fn of(id: impl Into<String>, preset: &crate::GraphPreset) -> Self {
        Self {
            id: id.into(),
            graph_points: preset
                .points
                .iter()
                .map(|&(x, y, kind)| GraphPoint {
                    point: Point {
                        x,
                        y,
                        ..Point::default()
                    },
                    kind: i64::from(kind),
                    ..GraphPoint::default()
                })
                .collect(),
            resource_id: preset.resource_id.to_owned(),
            resource_name: preset.name.to_owned(),
            ..Self::default()
        }
    }
}

/// The share of the change at `along`, the share of the span's time, on a
/// chain of cubic Béziers: anchor, handle, handle, anchor, and so on. The
/// piece whose anchors hold `along` is solved in x, by bisection, for its
/// y; a piece with no width is passed over. At or past the last anchor's
/// x the share is that anchor's y, so a chain that ends in a piece with no
/// width (the hold curve's jump) lands on its last value at the key.
/// Points that are not such a chain, or not finite, have none.
pub fn graph_ease(points: &[GraphPoint], along: f64) -> Option<f64> {
    if points.len() < 4 || !(points.len() - 1).is_multiple_of(3) {
        return None;
    }
    let at = |index: usize| (points[index].point.x, points[index].point.y);
    if points
        .iter()
        .any(|point| !(point.point.x.is_finite() && point.point.y.is_finite()))
    {
        return None;
    }
    let last = at(points.len() - 1);
    if along >= last.0 {
        return Some(last.1);
    }
    let pieces = (points.len() - 1) / 3;
    let mut chosen = None;
    for piece in 0..pieces {
        let (start, end) = (at(piece * 3), at(piece * 3 + 3));
        if end.0 <= start.0 {
            continue;
        }
        chosen = Some(piece);
        if along <= end.0 {
            break;
        }
    }
    let piece = chosen?;
    let [p0, p1, p2, p3] = [0, 1, 2, 3].map(|step| at(piece * 3 + step));
    let target = along.clamp(p0.0, p3.0);
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    for _ in 0..48 {
        let mid = (low + high) / 2.0;
        if bezier(p0.0, p1.0, p2.0, p3.0, mid) < target {
            low = mid;
        } else {
            high = mid;
        }
    }
    Some(bezier(p0.1, p1.1, p2.1, p3.1, (low + high) / 2.0))
}

/// The properties a pose key holds, as the reference editor writes them
/// when a preview gesture keys a clip.
pub const POSE_KEYS: [&str; 5] = [
    "KFTypePositionX",
    "KFTypePositionY",
    "KFTypeRotation",
    "KFTypeScaleX",
    "KFTypeScaleY",
];
/// The opacity property.
pub const ALPHA_KEY: &str = "KFTypeAlpha";

/// Each part of the pose that keys on its own: the names [`clip_at`] reads
/// for it, the ones a new key is written under first.
pub const POSITION_KEYS: [&str; 2] = ["KFTypePositionX", "KFTypePositionY"];
/// Size: both axes, and the one name that drives both.
pub const SCALE_KEYS: [&str; 3] = ["KFTypeScaleX", "KFTypeScaleY", "KFTypeScale"];
/// Turn, under its current and its older name.
pub const ROTATION_KEYS: [&str; 2] = ["KFTypeRotation", "rotation"];
/// Opacity, under its current and its older name.
pub const OPACITY_KEYS: [&str; 2] = [ALPHA_KEY, "alpha"];
/// Depth toward the viewer, for a clip drawn in 3D ([`crate::Space::z`]).
/// Ours; the reference editor has no 3D and carries these through.
pub const POSITION_Z_KEY: &str = "KFTypePositionZ";
/// Tilt about the horizontal line ([`crate::Space::rotation_x`]).
pub const ROTATION_X_KEY: &str = "KFTypeRotationX";
/// Turn about the vertical line ([`crate::Space::rotation_y`]).
pub const ROTATION_Y_KEY: &str = "KFTypeRotationY";
/// Each part of a 3D pose that keys on its own.
pub const SPACE_KEYS: [&str; 3] = [POSITION_Z_KEY, ROTATION_X_KEY, ROTATION_Y_KEY];
/// A card's curl across its width ([`crate::Space::bend`]).
pub const BEND_KEY: &str = "KFTypeBend";
/// How far the canvas wave pushes a card ([`crate::Space::wave`]).
pub const WAVE_KEY: &str = "KFTypeWave";
/// Where the canvas wave starts ([`crate::Space::wave_phase`]).
pub const WAVE_PHASE_KEY: &str = "KFTypeWavePhase";
/// Each part of a card's bend and wave that keys on its own.
pub const BEND_KEYS: [&str; 3] = [BEND_KEY, WAVE_KEY, WAVE_PHASE_KEY];

/// Whether `segment` has a key on any of `names`.
#[must_use]
pub fn has_keys(segment: &Segment, names: &[&str]) -> bool {
    segment.common_keyframes.iter().any(|group| {
        names.contains(&group.property_type.as_str()) && !group.keyframe_list.is_empty()
    })
}

/// The clip's volume, as a linear gain.
pub const VOLUME_KEY: &str = "KFTypeVolume";

/// The clip mask's place, size, turn, feather and round corners, in the
/// mask's own units.
pub const MASK_KEYS: [&str; 7] = [
    "KFTypeCommonMaskPositionX",
    "KFTypeCommonMaskPositionY",
    "KFTypeCommonMaskSizeWidth",
    "KFTypeCommonMaskSizeHeight",
    "KFTypeCommonMaskRotation",
    "KFTypeCommonMaskFeather",
    "KFTypeCommonMaskRoundCorner",
];

/// A pen mask's outline: each key holds every anchor's x then y, in the
/// drawing's order, in its box's -1 to 1 units, and the outline passes
/// from one key's to the next point by point. The handles stay with their
/// anchors. Named for its record as [`mask_key`] names the others.
pub const MASK_PEN_KEY: &str = "KFTypeCommonMaskPenPoints";

/// What joins a [`MASK_KEYS`] name to the mask record it keys, for every
/// mask on a clip but the first: `KFTypeCommonMaskFeather@mask-2`. The
/// first mask's keys keep the plain names, as a clip with one mask has
/// always stored them.
pub const MASK_KEY_MARK: char = '@';

/// The key name for [`MASK_KEYS`] `name` on mask record `mask`, or the
/// plain name for the clip's first mask (`None`).
#[must_use]
pub fn mask_key(name: &str, mask: Option<&str>) -> String {
    match mask {
        Some(mask) => format!("{name}{MASK_KEY_MARK}{mask}"),
        None => name.to_owned(),
    }
}

/// The [`MASK_KEYS`] name and the mask record of a mask key, `None` for the
/// record when it is the first mask's plain name; `None` for anything that
/// is not a mask key.
#[must_use]
pub fn mask_key_parts(property: &str) -> Option<(&'static str, Option<&str>)> {
    let (base, mask) = match property.split_once(MASK_KEY_MARK) {
        Some((base, mask)) if !mask.is_empty() => (base, Some(mask)),
        Some(_) => return None,
        None => (property, None),
    };
    let base = MASK_KEYS
        .iter()
        .chain(&[MASK_PEN_KEY])
        .find(|name| **name == base)?;
    Some((base, mask))
}

/// Each part of the mask that keys on its own, a share of [`MASK_KEYS`].
pub const MASK_POSITION_KEYS: [&str; 2] =
    ["KFTypeCommonMaskPositionX", "KFTypeCommonMaskPositionY"];
/// The mask's width and height.
pub const MASK_SIZE_KEYS: [&str; 2] = ["KFTypeCommonMaskSizeWidth", "KFTypeCommonMaskSizeHeight"];
/// The mask's turn.
pub const MASK_ROTATION_KEYS: [&str; 1] = ["KFTypeCommonMaskRotation"];
/// The mask's feather.
pub const MASK_FEATHER_KEYS: [&str; 1] = ["KFTypeCommonMaskFeather"];
/// The mask's round corners.
pub const MASK_ROUND_KEYS: [&str; 1] = ["KFTypeCommonMaskRoundCorner"];

/// Whether `property` is part of the clip's pose: place, size, turn,
/// opacity, or depth and tilt, under any name [`clip_at`] reads.
#[must_use]
pub fn is_pose_key(property: &str) -> bool {
    POSE_KEYS.contains(&property)
        || SPACE_KEYS.contains(&property)
        || BEND_KEYS.contains(&property)
        || matches!(property, ALPHA_KEY | "alpha" | "rotation" | "KFTypeScale")
}

/// A text's letter color: red, green and blue, each from 0 to 1, keyed as
/// three settings. These are Cutlass's own names; the reference editor's
/// are not known.
pub const TEXT_COLOR_KEYS: [&str; 3] = ["KFTypeTextColorR", "KFTypeTextColorG", "KFTypeTextColorB"];

/// The colour Adjust sliders, from -1 to 1 (0 to 1 for Fade, Sharpen and
/// Grain), in the order the inspector shows them. These are Cutlass's own
/// names.
pub static ADJUST_KEYS: [&str; 17] = [
    "KFTypeAdjustExposure",
    "KFTypeAdjustBrightness",
    "KFTypeAdjustContrast",
    "KFTypeAdjustSaturation",
    "KFTypeAdjustBrilliance",
    "KFTypeAdjustHighlights",
    "KFTypeAdjustShadows",
    "KFTypeAdjustWhites",
    "KFTypeAdjustBlacks",
    "KFTypeAdjustTemperature",
    "KFTypeAdjustTint",
    "KFTypeAdjustHue",
    "KFTypeAdjustFade",
    "KFTypeAdjustClarity",
    "KFTypeAdjustSharpen",
    "KFTypeAdjustVignette",
    "KFTypeAdjustGrain",
];

/// The Retouch page's skin sliders, from 0 to 1, in the order the
/// inspector shows them. These are Cutlass's own names.
pub static SKIN_KEYS: [&str; 8] = [
    "KFTypeSkinClear",
    "KFTypeSkinSmooth",
    "KFTypeSkinWhiten",
    "KFTypeSkinBlemishes",
    "KFTypeSkinDewrinkle",
    "KFTypeSkinEven",
    "KFTypeSkinSmileLines",
    "KFTypeSkinDarkCircles",
];

/// A filter's Amount, from 0 to 1. A Cutlass name.
pub static FILTER_STRENGTH_KEYS: [&str; 1] = ["KFTypeFilterStrength"];
/// A LUT's intensity, from 0 to 1. A Cutlass name.
pub static LUT_STRENGTH_KEYS: [&str; 1] = ["KFTypeLutStrength"];
/// A chroma key's intensity, from 0 to 1. A Cutlass name.
pub static CHROMA_STRENGTH_KEYS: [&str; 1] = ["KFTypeChromaIntensity"];
/// A chroma key's shadow, from 0 to 1. A Cutlass name.
pub static CHROMA_SHADOW_KEYS: [&str; 1] = ["KFTypeChromaShadow"];

/// A clip's canvas color, under its letterbox: red, green and blue from 0
/// to 1. Cutlass names.
pub static CANVAS_COLOR_KEYS: [&str; 3] = [
    "KFTypeCanvasColorR",
    "KFTypeCanvasColorG",
    "KFTypeCanvasColorB",
];

/// The color `names` (red, green and blue keys from 0 to 1) holds on
/// `segment` at timeline `time` as `#rrggbb`; `None` unless all three are
/// keyed and read.
#[must_use]
pub fn hex_color_at(
    segment: &Segment,
    graphs: &[KeyframeGraph],
    names: &[&str; 3],
    time: Micros,
) -> Option<String> {
    let offset = time.0.saturating_sub(segment.target.start.0);
    let mut bytes = [0_u8; 3];
    for (byte, name) in bytes.iter_mut().zip(names) {
        let value = sample(&segment.common_keyframes, graphs, &[name], offset)??;
        if !value.is_finite() {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let channel = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        *byte = channel;
    }
    let [r, g, b] = bytes;
    Some(format!("#{r:02x}{g:02x}{b:02x}"))
}

/// Motion blur's Blur, its length from 0 to 1 of a frame's time. A
/// Cutlass name.
pub static MOTION_BLUR_LENGTH_KEYS: [&str; 1] = ["KFTypeMotionBlurLength"];
/// Motion blur's Blend, the share of the sharp frame from 0 to 1. A
/// Cutlass name.
pub static MOTION_BLUR_BLEND_KEYS: [&str; 1] = ["KFTypeMotionBlurBlend"];

/// `blur` with its Blur and Blend as `segment` keys them where the clip
/// shows its file's time `source`, in microseconds, each held to 0 to 1.
/// A time the clip does not show, or a curved speed, keeps them as stored.
#[must_use]
pub fn motion_blur_at(
    blur: &crate::materials::MotionBlur,
    segment: &Segment,
    graphs: &[KeyframeGraph],
    source: i64,
) -> crate::materials::MotionBlur {
    let mut out = blur.clone();
    let Some(at) = crate::materials::beat_timeline_time(segment, source) else {
        return out;
    };
    let offset = at.0.saturating_sub(segment.target.start.0);
    let keyed = |names: &[&str]| match sample(&segment.common_keyframes, graphs, names, offset) {
        Some(Some(value)) if value.is_finite() => Some(value.clamp(0.0, 1.0)),
        _ => None,
    };
    if let Some(length) = keyed(&MOTION_BLUR_LENGTH_KEYS) {
        out.blur = length;
    }
    if let Some(blend) = keyed(&MOTION_BLUR_BLEND_KEYS) {
        out.blend = blend;
    }
    out
}

/// A clip's Relight strength, from 0 to 1. A Cutlass name.
pub static RELIGHT_STRENGTH_KEYS: [&str; 1] = ["KFTypeRelightStrength"];
/// The Custom light's color, red, green and blue from 0 to 1. Cutlass names.
pub static RELIGHT_COLOR_KEYS: [&str; 3] = [
    "KFTypeRelightColorR",
    "KFTypeRelightColorG",
    "KFTypeRelightColorB",
];
/// The Custom light's direction in degrees. A Cutlass name.
pub static RELIGHT_ANGLE_KEYS: [&str; 1] = ["KFTypeRelightAngle"];

/// `relight` with its strength, color and angle as `segment` keys them at
/// timeline `time`: the strength held to 0 to 1, the color as `#rrggbb`.
#[must_use]
pub fn relight_at(
    relight: &crate::materials::Relight,
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> crate::materials::Relight {
    let mut out = relight.clone();
    let offset = time.0.saturating_sub(segment.target.start.0);
    let keyed = |name: &str| match sample(&segment.common_keyframes, graphs, &[name], offset) {
        Some(Some(value)) if value.is_finite() => Some(value),
        _ => None,
    };
    if let Some(strength) = keyed(RELIGHT_STRENGTH_KEYS[0]) {
        out.strength = strength.clamp(0.0, 1.0);
    }
    if let Some(angle) = keyed(RELIGHT_ANGLE_KEYS[0]) {
        out.angle = angle;
    }
    if let Some(color) = hex_color_at(segment, graphs, &RELIGHT_COLOR_KEYS, time) {
        out.color = color;
    }
    out
}

/// HSL's sliders, -1 to 1: for each of its eight colours (red, orange,
/// yellow, green, cyan, blue, purple, magenta) the hue, saturation and
/// lightness, in that order. Cutlass names.
pub static HSL_KEYS: [&str; 24] = [
    "KFTypeHslRedHue",
    "KFTypeHslRedSaturation",
    "KFTypeHslRedLightness",
    "KFTypeHslOrangeHue",
    "KFTypeHslOrangeSaturation",
    "KFTypeHslOrangeLightness",
    "KFTypeHslYellowHue",
    "KFTypeHslYellowSaturation",
    "KFTypeHslYellowLightness",
    "KFTypeHslGreenHue",
    "KFTypeHslGreenSaturation",
    "KFTypeHslGreenLightness",
    "KFTypeHslCyanHue",
    "KFTypeHslCyanSaturation",
    "KFTypeHslCyanLightness",
    "KFTypeHslBlueHue",
    "KFTypeHslBlueSaturation",
    "KFTypeHslBlueLightness",
    "KFTypeHslPurpleHue",
    "KFTypeHslPurpleSaturation",
    "KFTypeHslPurpleLightness",
    "KFTypeHslMagentaHue",
    "KFTypeHslMagentaSaturation",
    "KFTypeHslMagentaLightness",
];

/// The colour wheels' settings, -1 to 1: for lift, gamma and gain the
/// puck's x and y, then the brightness ring. Cutlass names.
pub static WHEEL_KEYS: [&str; 9] = [
    "KFTypeWheelLiftX",
    "KFTypeWheelLiftY",
    "KFTypeWheelLiftLuma",
    "KFTypeWheelGammaX",
    "KFTypeWheelGammaY",
    "KFTypeWheelGammaLuma",
    "KFTypeWheelGainX",
    "KFTypeWheelGainY",
    "KFTypeWheelGainLuma",
];

/// Whether `property` is a keyed share from 0 to 1 of the clip's colour
/// work: a filter's Amount, a LUT's intensity, a chroma key's intensity or
/// shadow.
#[must_use]
pub fn is_unit_colour_key(property: &str) -> bool {
    [
        FILTER_STRENGTH_KEYS[0],
        LUT_STRENGTH_KEYS[0],
        CHROMA_STRENGTH_KEYS[0],
        CHROMA_SHADOW_KEYS[0],
    ]
    .contains(&property)
}

/// What a recipe effect's control keys are named by: this, then the
/// control's id. A Cutlass name.
pub const EFFECT_CONTROL_PREFIX: &str = "KFTypeEffectControl_";

/// The keyframe property recipe control `id` keys under.
#[must_use]
pub fn effect_control_key(id: &str) -> String {
    format!("{EFFECT_CONTROL_PREFIX}{id}")
}

/// The control id `property` keys, when it is a recipe control's key: a
/// non-empty id of at most 64 lowercase letters, digits and underscores.
#[must_use]
pub fn effect_control_id(property: &str) -> Option<&str> {
    let id = property.strip_prefix(EFFECT_CONTROL_PREFIX)?;
    let fits = !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
    fits.then_some(id)
}

/// Whether a key on `property` is played: the pose, the volume, the mask,
/// a text's color, an Adjust or skin slider, or a filter, LUT or chroma key's
/// strength, a recipe effect's control, or a text's or shape's style.
#[must_use]
pub fn is_keyable(property: &str) -> bool {
    is_pose_key(property)
        || matches!(property, VOLUME_KEY | "volume")
        || mask_key_parts(property).is_some()
        || TEXT_COLOR_KEYS.contains(&property)
        || ADJUST_KEYS.contains(&property)
        || SKIN_KEYS.contains(&property)
        || HSL_KEYS.contains(&property)
        || CANVAS_COLOR_KEYS.contains(&property)
        || MOTION_BLUR_LENGTH_KEYS.contains(&property)
        || MOTION_BLUR_BLEND_KEYS.contains(&property)
        || RELIGHT_STRENGTH_KEYS.contains(&property)
        || RELIGHT_COLOR_KEYS.contains(&property)
        || RELIGHT_ANGLE_KEYS.contains(&property)
        || WHEEL_KEYS.contains(&property)
        || is_unit_colour_key(property)
        || effect_control_id(property).is_some()
        || crate::text_keys::TEXT_STYLE_KEYS.contains(&property)
        || crate::typing::TEXT_TYPED_KEYS.contains(&property)
        || crate::text_keys::GLOW_STRENGTH_KEYS.contains(&property)
        || crate::text_keys::GLOW_RANGE_KEYS.contains(&property)
        || crate::shape_keys::SHAPE_STYLE_KEYS.contains(&property)
        || crate::shape_keys::SHAPE_FILL_COLOR_KEYS.contains(&property)
        || crate::clip_edge::CLIP_EDGE_KEYS.contains(&property)
        || property == crate::camera::CAMERA_LENS_KEY
        || property == crate::camera::CAMERA_FOCUS_KEY
        || property == crate::camera::CAMERA_BLUR_KEY
}

/// The keyed letter color of `segment` at timeline `time`, red, green and
/// blue from 0 to 1; `None` when it has no color keys or one does not read.
#[must_use]
pub fn text_color_at(
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> Option<[f64; 3]> {
    let offset = time.0.saturating_sub(segment.target.start.0);
    let mut rgb = [0.0; 3];
    for (channel, name) in rgb.iter_mut().zip(TEXT_COLOR_KEYS) {
        *channel = sample(&segment.common_keyframes, graphs, &[name], offset)??.clamp(0.0, 1.0);
    }
    Some(rgb)
}

/// The offsets from the segment start that hold a key, earliest first, each
/// once.
#[must_use]
pub fn key_offsets(segment: &Segment) -> Vec<Micros> {
    key_offsets_where(segment, |_| true)
}

/// The offsets that hold a key on a property `keep` takes, earliest first,
/// each once.
#[must_use]
pub fn key_offsets_where(segment: &Segment, keep: impl Fn(&str) -> bool) -> Vec<Micros> {
    let mut offsets: Vec<Micros> = segment
        .common_keyframes
        .iter()
        .filter(|group| keep(&group.property_type))
        .flat_map(|group| &group.keyframe_list)
        .map(|key| key.time_offset)
        .collect();
    offsets.sort_unstable_by_key(|offset| offset.0);
    offsets.dedup();
    offsets
}

/// Set `property` to `value` at `offset`: a key there takes it, else a
/// straight key is added in time order. A missing group is added.
pub fn put_key(segment: &mut Segment, property: &str, offset: Micros, value: f64) {
    put_values(segment, property, offset, vec![value]);
}

/// [`put_key`] with several values in one key, such as a pen mask's points.
pub fn put_values(segment: &mut Segment, property: &str, offset: Micros, values: Vec<f64>) {
    let id = format!("{}-{property}-{}", segment.id, offset.0);
    let at = match segment
        .common_keyframes
        .iter()
        .position(|group| group.property_type == property)
    {
        Some(at) => at,
        None => {
            segment.common_keyframes.push(CommonKeyframeGroup {
                property_type: property.to_owned(),
                rest: id_field(&format!("{}-{property}", segment.id)),
                ..CommonKeyframeGroup::default()
            });
            segment.common_keyframes.len() - 1
        }
    };
    let keys = &mut segment.common_keyframes[at].keyframe_list;
    if let Some(key) = keys.iter_mut().find(|key| key.time_offset == offset) {
        key.values = values;
        return;
    }
    let place = keys
        .iter()
        .position(|key| key.time_offset.0 > offset.0)
        .unwrap_or(keys.len());
    keys.insert(
        place,
        CommonKeyframe {
            id,
            curve_type: "Line".to_owned(),
            time_offset: offset,
            values,
            ..CommonKeyframe::default()
        },
    );
}

/// Key the clip's place, size, turn, and opacity as they are at `offset`
/// from the segment start. A clip whose keys do not read is refused.
#[must_use]
pub fn add_keys(segment: &mut Segment, graphs: &[KeyframeGraph], offset: Micros) -> Option<()> {
    add_keys_where(segment, graphs, offset, |_| true)
}

/// [`add_keys`] on the pose names `keep` takes only: the rest of the pose
/// is left as it is, keyed or not.
pub fn add_keys_where(
    segment: &mut Segment,
    graphs: &[KeyframeGraph],
    offset: Micros,
    keep: impl Fn(&str) -> bool,
) -> Option<()> {
    let at = Micros(segment.target.start.0.saturating_add(offset.0));
    let (clip, uniform) = clip_at(segment, graphs, at)?;
    let (scale_x, scale_y) = if uniform.on {
        (uniform.value, uniform.value)
    } else {
        (clip.scale.x, clip.scale.y)
    };
    let values = [
        clip.transform.x,
        clip.transform.y,
        clip.rotation,
        scale_x,
        scale_y,
    ];
    for (property, value) in POSE_KEYS.iter().zip(values) {
        if keep(property) {
            put_key(segment, property, offset, value);
        }
    }
    if keep(ALPHA_KEY) {
        put_key(segment, ALPHA_KEY, offset, clip.alpha);
    }
    // A clip drawn in 3D keys its depth and tilt with the rest of its
    // pose; a flat one does not, so its keys stay the reference editor's.
    if clip.space.on {
        let space = [clip.space.z, clip.space.rotation_x, clip.space.rotation_y];
        for (property, value) in SPACE_KEYS.iter().zip(space) {
            if keep(property) {
                put_key(segment, property, offset, value);
            }
        }
    }
    Some(())
}

/// Remove every key at `offset`. A group left with no keys is dropped.
/// Whether any key was there.
pub fn remove_keys(segment: &mut Segment, offset: Micros) -> bool {
    remove_keys_where(segment, offset, |_| true)
}

/// Remove the keys at `offset` on the properties `keep` takes. A group
/// left with no keys is dropped. Whether any key was there.
pub fn remove_keys_where(
    segment: &mut Segment,
    offset: Micros,
    keep: impl Fn(&str) -> bool,
) -> bool {
    let mut removed = false;
    for group in &mut segment.common_keyframes {
        if !keep(&group.property_type) {
            continue;
        }
        let before = group.keyframe_list.len();
        group.keyframe_list.retain(|key| key.time_offset != offset);
        removed |= group.keyframe_list.len() != before;
    }
    segment
        .common_keyframes
        .retain(|group| !group.keyframe_list.is_empty());
    removed
}

/// Move every key `by` along the clip, as when the clip's start moves
/// `-by` over the same footage. Keys that end up before the start or past
/// the end stay, so the clip between still samples as it did and a trim
/// back out finds them again.
pub fn shift_keys(segment: &mut Segment, by: i64) {
    for key in segment
        .common_keyframes
        .iter_mut()
        .flat_map(|group| &mut group.keyframe_list)
    {
        key.time_offset = Micros(key.time_offset.0.saturating_add(by));
    }
}

fn id_field(id: &str) -> Map<String, Value> {
    let mut rest = Map::new();
    rest.insert("id".to_owned(), Value::String(id.to_owned()));
    rest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_alpha_key_keeps_the_stored_names() {
        let group: CommonKeyframeGroup = serde_json::from_str(
            r#"{"property_type":"alpha","material_id":"m","keyframe_list":[{"time_offset":0,"values":[1.0],"curveType":"Line","graphID":"","left_control":{"x":0,"y":0},"right_control":{"x":0,"y":0}}]}"#,
        )
        .unwrap();
        assert_eq!(group.property_type, "alpha");
        assert_eq!(group.keyframe_list[0].curve_type, "Line");
        assert_eq!(
            KeyframeCurve::parse(&group.keyframe_list[0].curve_type),
            Some(KeyframeCurve::Line)
        );
    }

    fn segment() -> Segment {
        let mut segment = Segment::new("a", "m", crate::TimeRange::new(1_000, 4_000));
        segment.uniform_scale.on = true;
        segment
    }

    #[test]
    fn a_key_holds_the_pose_sampled_between_its_neighbours() {
        let mut segment = segment();
        put_key(&mut segment, "KFTypePositionX", Micros(0), 0.0);
        put_key(&mut segment, "KFTypePositionX", Micros(2_000), 1.0);
        put_key(&mut segment, "KFTypeScaleX", Micros(2_000), 2.0);
        segment.clip.alpha = 0.5;
        add_keys(&mut segment, &[], Micros(1_000)).unwrap();
        assert_eq!(
            key_offsets(&segment),
            [Micros(0), Micros(1_000), Micros(2_000)]
        );
        let value = |property: &str| {
            let group = segment
                .common_keyframes
                .iter()
                .find(|group| group.property_type == property)
                .unwrap();
            let key = group
                .keyframe_list
                .iter()
                .find(|key| key.time_offset == Micros(1_000))
                .unwrap();
            assert_eq!(key.curve_type, "Line");
            key.values[0]
        };
        assert_eq!(value("KFTypePositionX"), 0.5);
        assert_eq!(value("KFTypeScaleX"), 2.0);
        assert_eq!(value("KFTypeScaleY"), 2.0);
        assert_eq!(value(ALPHA_KEY), 0.5);
        let offsets: Vec<i64> = segment.common_keyframes[0]
            .keyframe_list
            .iter()
            .map(|key| key.time_offset.0)
            .collect();
        assert_eq!(offsets, [0, 1_000, 2_000]);
    }

    #[test]
    fn a_key_is_replaced_in_place_and_removing_it_drops_empty_groups() {
        let mut segment = segment();
        put_key(&mut segment, "KFTypeRotation", Micros(500), 10.0);
        put_key(&mut segment, "KFTypeRotation", Micros(500), 20.0);
        put_key(&mut segment, ALPHA_KEY, Micros(900), 1.0);
        assert_eq!(segment.common_keyframes[0].keyframe_list.len(), 1);
        assert_eq!(segment.common_keyframes[0].keyframe_list[0].values, [20.0]);
        assert!(remove_keys(&mut segment, Micros(500)));
        assert!(!remove_keys(&mut segment, Micros(500)));
        assert_eq!(segment.common_keyframes.len(), 1);
        assert_eq!(key_offsets(&segment), [Micros(900)]);
    }

    #[test]
    fn each_pose_part_is_keyed_apart() {
        let mut segment = segment();
        assert!(!has_keys(&segment, &POSITION_KEYS));
        put_key(&mut segment, "KFTypePositionX", Micros(0), 0.5);
        assert!(has_keys(&segment, &POSITION_KEYS));
        assert!(!has_keys(&segment, &SCALE_KEYS));
        assert!(!has_keys(&segment, &ROTATION_KEYS));
        assert!(!has_keys(&segment, &OPACITY_KEYS));
        put_key(&mut segment, "alpha", Micros(0), 0.5);
        assert!(has_keys(&segment, &OPACITY_KEYS));
        // An empty group is not a key.
        remove_keys(&mut segment, Micros(0));
        segment.common_keyframes.push(CommonKeyframeGroup {
            property_type: "KFTypeScale".to_owned(),
            ..CommonKeyframeGroup::default()
        });
        assert!(!has_keys(&segment, &SCALE_KEYS));
        for name in POSITION_KEYS
            .iter()
            .chain(&SCALE_KEYS)
            .chain(&ROTATION_KEYS)
            .chain(&OPACITY_KEYS)
            .chain(&SPACE_KEYS)
        {
            assert!(is_pose_key(name), "{name}");
            assert!(is_keyable(name), "{name}");
        }
    }

    #[test]
    fn the_skin_sliders_are_played_and_named_once_each() {
        for name in SKIN_KEYS {
            assert!(is_keyable(name), "{name}");
            assert!(!is_pose_key(name), "{name}");
        }
        let mut names = SKIN_KEYS.to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), SKIN_KEYS.len());
    }

    #[test]
    fn a_card_keys_its_bend_and_wave_and_keeps_its_thickness() {
        let mut segment = segment();
        segment.clip.space.thickness = 0.04;
        segment.clip.space.wave_length = 0.5;
        put_key(&mut segment, BEND_KEY, Micros(0), 0.0);
        put_key(&mut segment, BEND_KEY, Micros(2_000), 90.0);
        put_key(&mut segment, WAVE_KEY, Micros(0), 0.2);
        put_key(&mut segment, WAVE_PHASE_KEY, Micros(0), 0.0);
        put_key(&mut segment, WAVE_PHASE_KEY, Micros(2_000), 360.0);
        // Halfway: the segment starts at 1 000.
        let (clip, _) = clip_at(&segment, &[], Micros(2_000)).unwrap();
        assert_eq!(clip.space.bend, 45.0);
        assert_eq!(clip.space.wave, 0.2);
        assert_eq!(clip.space.wave_phase, 180.0);
        assert_eq!(clip.space.thickness, 0.04, "unkeyed: the stored value");
        assert_eq!(clip.space.wave_length, 0.5);
        assert!(clip.space.is_solid());
        for name in BEND_KEYS {
            assert!(is_keyable(name), "{name}");
        }
    }

    #[test]
    fn a_clip_in_space_keys_and_samples_its_depth_and_tilt() {
        let mut segment = segment();
        put_key(&mut segment, POSITION_Z_KEY, Micros(0), 0.0);
        put_key(&mut segment, POSITION_Z_KEY, Micros(2_000), -1.0);
        put_key(&mut segment, ROTATION_Y_KEY, Micros(0), 40.0);
        let (clip, _) = clip_at(&segment, &[], Micros(2_000)).unwrap();
        assert_eq!(clip.space.z, -0.5);
        assert_eq!(clip.space.rotation_y, 40.0);
        assert_eq!(clip.space.rotation_x, 0.0, "unkeyed: the stored value");
        // Keying a flat clip's pose leaves depth and tilt unkeyed, so a
        // flat clip's keys stay the reference editor's.
        let mut flat = self::segment();
        add_keys(&mut flat, &[], Micros(500)).unwrap();
        assert!(!has_keys(&flat, &SPACE_KEYS));
        // A clip in space keys them with the rest of its pose, at their
        // sampled values.
        segment.clip.space.on = true;
        segment.clip.space.rotation_x = 15.0;
        add_keys(&mut segment, &[], Micros(1_000)).unwrap();
        let (keyed, _) = clip_at(&segment, &[], Micros(2_000)).unwrap();
        assert_eq!(keyed.space.z, -0.5);
        assert_eq!(keyed.space.rotation_x, 15.0);
        assert!(has_keys(&segment, &[ROTATION_X_KEY]));
        // `keep` holds for these as for the rest.
        let mut kept = self::segment();
        kept.clip.space.on = true;
        add_keys_where(&mut kept, &[], Micros(0), |name| name == ROTATION_Y_KEY).unwrap();
        assert!(has_keys(&kept, &[ROTATION_Y_KEY]));
        assert!(!has_keys(&kept, &[POSITION_Z_KEY, ROTATION_X_KEY]));
        assert!(!has_keys(&kept, &POSITION_KEYS));
    }

    #[test]
    fn the_mask_parts_are_the_mask_keys_in_order() {
        let parts: Vec<&str> = MASK_POSITION_KEYS
            .iter()
            .chain(&MASK_SIZE_KEYS)
            .chain(&MASK_ROTATION_KEYS)
            .chain(&MASK_FEATHER_KEYS)
            .chain(&MASK_ROUND_KEYS)
            .copied()
            .collect();
        assert_eq!(parts, MASK_KEYS);
    }

    #[test]
    fn a_second_mask_keys_under_its_own_name_and_the_first_keeps_the_plain_one() {
        let feather = MASK_KEYS[5];
        assert_eq!(mask_key(feather, None), feather);
        let named = mask_key(feather, Some("mask-2"));
        assert_eq!(named, "KFTypeCommonMaskFeather@mask-2");
        assert_eq!(mask_key_parts(&named), Some((feather, Some("mask-2"))));
        assert_eq!(mask_key_parts(feather), Some((feather, None)));
        assert!(is_keyable(&named));
        // A name that is not a mask key, or names no record, is not one.
        for odd in ["KFTypeCommonMaskFeather@", "KFTypeVolume@mask-2", "Mask@x"] {
            assert_eq!(mask_key_parts(odd), None, "{odd}");
            assert!(!is_keyable(odd), "{odd}");
        }
    }

    #[test]
    fn a_keyed_relight_moves_its_strength_and_color_and_leaves_its_angle() {
        let relight = crate::materials::Relight {
            preset: crate::materials::Relight::CUSTOM.to_owned(),
            strength: 0.5,
            color: "#ffffff".to_owned(),
            angle: 135.0,
        };
        let mut segment = Segment::new("s", "m", crate::time::TimeRange::new(1_000, 2_000));
        assert_eq!(relight_at(&relight, &segment, &[], Micros(1_500)), relight);
        put_key(&mut segment, RELIGHT_STRENGTH_KEYS[0], Micros(0), 0.0);
        put_key(&mut segment, RELIGHT_STRENGTH_KEYS[0], Micros(2_000), 2.0);
        for (name, value) in RELIGHT_COLOR_KEYS.iter().zip([1.0, 0.0, 0.5]) {
            put_key(&mut segment, name, Micros(0), value);
        }
        let keyed = relight_at(&relight, &segment, &[], Micros(1_500));
        assert!((keyed.strength - 0.5).abs() < 1e-9);
        assert_eq!(keyed.color, "#ff0080");
        assert_eq!(keyed.angle, 135.0);
        assert_eq!(
            relight_at(&relight, &segment, &[], Micros(3_000)).strength,
            1.0
        );
        for name in RELIGHT_STRENGTH_KEYS
            .iter()
            .chain(&RELIGHT_COLOR_KEYS)
            .chain(&RELIGHT_ANGLE_KEYS)
        {
            assert!(is_keyable(name), "{name}");
        }
    }

    #[test]
    fn a_keyed_canvas_color_reads_as_hex_once_all_three_are_keyed() {
        let mut segment = Segment::new("s", "m", crate::time::TimeRange::new(0, 1_000));
        let at = |segment: &Segment| hex_color_at(segment, &[], &CANVAS_COLOR_KEYS, Micros(500));
        assert_eq!(at(&segment), None);
        put_key(&mut segment, CANVAS_COLOR_KEYS[0], Micros(0), 0.0);
        put_key(&mut segment, CANVAS_COLOR_KEYS[0], Micros(1_000), 1.0);
        assert_eq!(at(&segment), None);
        put_key(&mut segment, CANVAS_COLOR_KEYS[1], Micros(0), 0.0);
        put_key(&mut segment, CANVAS_COLOR_KEYS[2], Micros(0), 2.0);
        assert_eq!(at(&segment).as_deref(), Some("#8000ff"));
        assert!(CANVAS_COLOR_KEYS.iter().all(|name| is_keyable(name)));
    }

    #[test]
    fn a_keyed_motion_blur_follows_the_clip_shown_from_its_file() {
        let blur = crate::materials::MotionBlur {
            blur: 1.0,
            blend: 0.0,
            direction: 0,
            times: 1,
        };
        // The clip shows its file from 5 s, on the timeline from 1 s.
        let mut segment = Segment::new("s", "m", crate::time::TimeRange::new(1_000_000, 1_000_000));
        segment.source_range = Some(crate::time::TimeRange::new(5_000_000, 1_000_000));
        assert_eq!(motion_blur_at(&blur, &segment, &[], 5_500_000), blur);
        put_key(&mut segment, MOTION_BLUR_LENGTH_KEYS[0], Micros(0), 0.0);
        put_key(
            &mut segment,
            MOTION_BLUR_LENGTH_KEYS[0],
            Micros(1_000_000),
            1.0,
        );
        put_key(&mut segment, MOTION_BLUR_BLEND_KEYS[0], Micros(0), 3.0);
        let half = motion_blur_at(&blur, &segment, &[], 5_500_000);
        assert!((half.blur - 0.5).abs() < 1e-6);
        assert_eq!(half.blend, 1.0);
        // A time the clip does not show keeps the stored settings.
        assert_eq!(motion_blur_at(&blur, &segment, &[], 9_000_000), blur);
        assert!(is_keyable(MOTION_BLUR_LENGTH_KEYS[0]) && is_keyable(MOTION_BLUR_BLEND_KEYS[0]));
    }

    #[test]
    fn every_hsl_and_wheel_key_is_keyable_and_named_once() {
        let mut seen = std::collections::HashSet::new();
        for name in HSL_KEYS.iter().chain(&WHEEL_KEYS) {
            assert!(is_keyable(name), "{name}");
            assert!(seen.insert(*name), "{name}");
        }
        assert!(!is_keyable("KFTypeHslPinkHue"));
    }

    #[test]
    fn an_effect_control_key_names_its_control() {
        let key = effect_control_key("intensity");
        assert_eq!(key, "KFTypeEffectControl_intensity");
        assert_eq!(effect_control_id(&key), Some("intensity"));
        assert!(is_keyable(&key));
        for bad in [
            "KFTypeEffectControl_",
            "KFTypeEffectControl_Big",
            "KFTypeEffectControl_a-b",
            "KFTypeEffectControl_../x",
            "intensity",
        ] {
            assert_eq!(effect_control_id(bad), None, "{bad}");
            assert!(!is_keyable(bad), "{bad}");
        }
        assert!(!is_keyable(&effect_control_key(&"a".repeat(65))));
    }

    #[test]
    fn every_preset_is_a_chain_from_the_first_key_to_the_second() {
        assert_eq!(crate::GRAPH_PRESETS.len(), 27);
        for preset in crate::GRAPH_PRESETS {
            let graph = KeyframeGraph::of("g", preset);
            let points = &graph.graph_points;
            assert!((points.len() - 1).is_multiple_of(3), "{}", preset.name);
            for (index, point) in points.iter().enumerate() {
                assert_eq!(point.kind, i64::from(index % 3 != 0), "{}", preset.name);
            }
            let start = graph_ease(points, 0.0).unwrap();
            let end = graph_ease(points, 1.0).unwrap();
            assert!(
                start.abs() < 1e-6 && (end - 1.0).abs() < 1e-6,
                "{}",
                preset.name
            );
        }
    }

    #[test]
    fn a_hold_graph_keeps_the_earlier_value_until_its_key_then_jumps() {
        let mut segment = segment();
        put_key(&mut segment, "KFTypePositionX", Micros(0), 0.0);
        put_key(&mut segment, "KFTypePositionX", Micros(1_000), 1.0);
        put_key(&mut segment, "KFTypePositionX", Micros(3_000), -1.0);
        let hold = crate::GRAPH_PRESETS
            .iter()
            .find(|preset| preset.name == crate::HOLD)
            .unwrap();
        let graphs = [KeyframeGraph::of("hold", hold)];
        segment.common_keyframes[0].keyframe_list[1].graph_id = "hold".to_owned();
        segment.common_keyframes[0].keyframe_list[2].graph_id = "hold".to_owned();
        // Times are on the timeline; the clip starts at 1000.
        let x = |offset: i64| {
            clip_at(&segment, &graphs, Micros(1_000 + offset))
                .unwrap()
                .0
                .transform
                .x
        };
        assert_eq!(x(0), 0.0);
        assert_eq!(x(500), 0.0);
        assert_eq!(x(999), 0.0);
        // On the key it is the key's value, and it holds to the next.
        assert_eq!(x(1_000), 1.0);
        assert_eq!(x(2_000), 1.0);
        assert_eq!(x(2_999), 1.0);
        assert_eq!(x(3_000), -1.0);
        assert_eq!(x(3_500), -1.0);
        // The hold's chain ends on its last value, so the key lands.
        assert_eq!(graph_ease(&graphs[0].graph_points, 0.999_999), Some(0.0));
        assert_eq!(graph_ease(&graphs[0].graph_points, 1.0), Some(1.0));
    }

    #[test]
    fn keys_as_far_apart_as_times_go_still_blend() {
        let mut segment = segment();
        put_key(&mut segment, "KFTypePositionX", Micros(i64::MIN), 0.0);
        put_key(&mut segment, "KFTypePositionX", Micros(i64::MAX), 1.0);
        let (clip, _) = clip_at(&segment, &[], Micros(2_000)).unwrap();
        assert_eq!(clip.transform.x, 0.5);
    }

    #[test]
    fn a_graph_on_the_later_key_eases_its_span() {
        let mut segment = segment();
        put_key(&mut segment, "KFTypePositionX", Micros(0), 0.0);
        put_key(&mut segment, "KFTypePositionX", Micros(2_000), 1.0);
        let ease_in = crate::GRAPH_PRESETS
            .iter()
            .find(|preset| preset.name == "Ease In")
            .unwrap();
        let graphs = [KeyframeGraph::of("ease", ease_in)];
        let x = |segment: &Segment, graphs: &[KeyframeGraph]| {
            clip_at(segment, graphs, Micros(2_000))
                .unwrap()
                .0
                .transform
                .x
        };
        assert_eq!(x(&segment, &graphs), 0.5);
        segment.common_keyframes[0].keyframe_list[1].graph_id = "ease".to_owned();
        let eased = x(&segment, &graphs);
        assert!(eased > 0.2 && eased < 0.4, "{eased}");
        assert_eq!(x(&segment, &[]), 0.5);
        let straight = [KeyframeGraph {
            id: "ease".to_owned(),
            ..KeyframeGraph::default()
        }];
        assert_eq!(x(&segment, &straight), 0.5);
    }
}
