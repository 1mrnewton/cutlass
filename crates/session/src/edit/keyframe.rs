use cutlass_model::{
    ADJUST_KEYS, CommonKeyframeGroup, Draft, GRAPH_PRESETS, KeyframeGraph, Micros, OPACITY_KEYS,
    POSITION_KEYS, ROTATION_KEYS, SCALE_KEYS, Segment, SegmentId, has_keys, is_keyable,
    is_pose_key,
};

use super::locate;
use super::{EditError, ensure_unlocked, placement, rotate};

/// Replace the segment's keyframe groups and leave every other field.
pub fn set_keyframes(
    draft: &mut Draft,
    segment_id: &SegmentId,
    keyframes: &[CommonKeyframeGroup],
) -> Result<(), EditError> {
    all_finite(keyframes)?;
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    draft.tracks[track_index].segments[segment_index].common_keyframes = keyframes.to_vec();
    Ok(())
}

/// Refuse a key that holds a number JSON cannot: it would be written as
/// null, and the project would not open again.
pub(super) fn all_finite(keyframes: &[CommonKeyframeGroup]) -> Result<(), EditError> {
    for group in keyframes {
        let finite = group.keyframe_list.iter().all(|key| {
            let handles = [&key.left_control, &key.right_control];
            key.values.iter().all(|value| value.is_finite())
                && handles
                    .iter()
                    .all(|point| point.x.is_finite() && point.y.is_finite())
        });
        if !finite {
            return Err(EditError::KeyRange {
                name: group.property_type.clone(),
                range: "a finite number",
            });
        }
    }
    Ok(())
}

/// Where a picture sits, as [`super::placement`] and [`super::rotate`] store it.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub x: f64,
    pub y: f64,
    pub scale: f64,
    pub rotation: f64,
}

/// The parts of a pose a [`key_pose`] changes; a part left out keeps the
/// value the clip plays at that time.
#[derive(Clone, Copy, Debug, Default)]
pub struct PoseChange {
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub scale: Option<f64>,
    pub rotation: Option<f64>,
    /// Key each part given at that time even when it has no keys yet or
    /// keeps its value, rather than storing it on the clip.
    pub key: bool,
}

/// Key the clip's place, size, turn, and opacity at `offset` from its start;
/// a camera's lens too, as part of the shot.
pub fn add_keyframe(
    draft: &mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
    properties: &[String],
) -> Result<(), EditError> {
    let offset = on_clip(draft, segment_id, offset);
    // Only the pose takes these keys; another name is keyed by value.
    let pose = [
        cutlass_model::POSE_KEYS.as_slice(),
        &[cutlass_model::ALPHA_KEY, cutlass_model::CAMERA_LENS_KEY],
    ]
    .concat();
    if let Some(name) = properties
        .iter()
        .find(|name| !pose.contains(&name.as_str()))
    {
        return Err(EditError::KeyName { name: name.clone() });
    }
    let lens = camera_lens(draft, segment_id, offset);
    let graphs = draft.keyframe_graph_list.clone();
    let segment = keyed(draft, segment_id, offset)?;
    let keep =
        |property: &str| properties.is_empty() || properties.iter().any(|name| name == property);
    cutlass_model::add_keys_where(segment, &graphs, offset, keep).ok_or(EditError::KeysUnread)?;
    if let Some(lens) = lens
        && keep(cutlass_model::CAMERA_LENS_KEY)
    {
        cutlass_model::put_key(segment, cutlass_model::CAMERA_LENS_KEY, offset, lens);
    }
    Ok(())
}

/// The lens of camera clip `segment_id` at `offset` from its start, keys
/// read; `None` for any other clip.
fn camera_lens(draft: &Draft, segment_id: &SegmentId, offset: Micros) -> Option<f64> {
    let (track, index) = locate(draft, segment_id).ok()?;
    let segment = &draft.tracks[track].segments[index];
    let Some(cutlass_model::MaterialRef::Camera(_)) =
        draft.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    let at = Micros(segment.target.start.0.saturating_add(offset.0));
    cutlass_model::camera_pose(draft, segment, at).map(|pose| pose.lens)
}

/// A key the Add keyframe button sets on this kind of clip: its pose, and
/// for a camera its lens.
fn is_shot_key(camera: bool) -> impl Fn(&str) -> bool {
    move |property| is_pose_key(property) || (camera && property == cutlass_model::CAMERA_LENS_KEY)
}

/// Remove the pose keys at `offset` from the clip's start.
pub fn remove_keyframe(
    draft: &mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
) -> Result<(), EditError> {
    let offset = on_clip(draft, segment_id, offset);
    let camera = camera_lens(draft, segment_id, offset).is_some();
    let shot = is_shot_key(camera);
    let segment = keyed(draft, segment_id, offset)?;
    let graphs: Vec<String> = segment
        .common_keyframes
        .iter()
        .filter(|group| shot(&group.property_type))
        .flat_map(|group| &group.keyframe_list)
        .filter(|key| key.time_offset == offset && !key.graph_id.is_empty())
        .map(|key| key.graph_id.clone())
        .collect();
    if !cutlass_model::remove_keys_where(segment, offset, shot) {
        return Err(EditError::NoKey);
    }
    prune(draft, &graphs);
    Ok(())
}

/// Ease the span that ends at the key `offset` from the clip's start along
/// the Graphs panel curve `graph`, or make it straight with `None`, on each
/// pose group with a key there and one before it (each group of any kind
/// when no pose group has one). Each group gets its own copy
/// of the curve, as the reference editor stores it.
pub fn set_keyframe_graph(
    draft: &mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
    graph: Option<&str>,
    properties: &[String],
) -> Result<(), EditError> {
    let offset = on_clip(draft, segment_id, offset);
    let preset = match graph {
        Some(name) => Some(
            GRAPH_PRESETS
                .iter()
                .find(|preset| preset.name == name)
                .ok_or_else(|| EditError::Graph {
                    name: name.to_owned(),
                })?,
        ),
        None => None,
    };
    let graph = preset.map(|preset| KeyframeGraph::of("", preset));
    put_graph(draft, segment_id, offset, graph.as_ref(), properties)
}

pub(super) fn set_custom_graph(
    draft: &mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
    points: &[cutlass_model::GraphPoint],
    properties: &[String],
) -> Result<(), EditError> {
    if !cutlass_model::editable_graph(points) {
        return Err(EditError::Graph {
            name: "Custom".to_owned(),
        });
    }
    let graph = KeyframeGraph {
        resource_id: "cutlass-custom".into(),
        resource_name: "Custom".into(),
        graph_points: points.to_vec(),
        ..KeyframeGraph::default()
    };
    let offset = on_clip(draft, segment_id, offset);
    put_graph(draft, segment_id, offset, Some(&graph), properties)
}

fn put_graph(
    draft: &mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
    graph: Option<&KeyframeGraph>,
    properties: &[String],
) -> Result<(), EditError> {
    // A split, a pasted clip from an older build or a moved key may
    // still refer to the id made for this position. Never overwrite it.
    let mut taken: std::collections::HashSet<String> = draft
        .keyframe_graph_list
        .iter()
        .map(|g| g.id.clone())
        .collect();
    let segment = keyed(draft, segment_id, offset)?;
    let owner = segment.id.as_str().to_owned();
    let (mut old, mut new, mut spans) = (Vec::new(), Vec::new(), 0);
    // A group with a key at `offset` and one before it.
    let spans_there = |group: &CommonKeyframeGroup| {
        group
            .keyframe_list
            .iter()
            .any(|key| key.time_offset.0 < offset.0)
            && group
                .keyframe_list
                .iter()
                .any(|key| key.time_offset == offset)
    };
    // Only the named keys are eased; none names every pose key, or every
    // key there when no pose key ends a span there (a mask's or a
    // camera's depth, say).
    let pose_there = segment
        .common_keyframes
        .iter()
        .any(|group| is_pose_key(&group.property_type) && spans_there(group));
    let eases = |property: &str| {
        if properties.is_empty() {
            !pose_there || is_pose_key(property)
        } else {
            properties.iter().any(|name| name == property)
        }
    };
    // A key there with none before it: the clip's first on that setting.
    let first_there = segment.common_keyframes.iter().any(|group| {
        eases(&group.property_type)
            && group
                .keyframe_list
                .iter()
                .any(|key| key.time_offset == offset)
            && !spans_there(group)
    });
    for group in &mut segment.common_keyframes {
        if !eases(&group.property_type) || !spans_there(group) {
            continue;
        }
        let Some(key) = group
            .keyframe_list
            .iter_mut()
            .find(|key| key.time_offset == offset)
        else {
            continue;
        };
        spans += 1;
        if !key.graph_id.is_empty() {
            old.push(std::mem::take(&mut key.graph_id));
        }
        if let Some(template) = graph {
            let base = format!("{owner}-{}-{}-graph", group.property_type, offset.0);
            let mut id = base.clone();
            let mut suffix = 1;
            while !taken.insert(id.clone()) {
                suffix += 1;
                id = format!("{base}-{suffix}");
            }
            key.graph_id.clone_from(&id);
            let mut copy = template.clone();
            copy.id = id;
            new.push(copy);
        }
    }
    if spans == 0 {
        return Err(if first_there {
            EditError::FirstKey { offset }
        } else {
            EditError::NoKey
        });
    }
    draft.keyframe_graph_list.extend(new);
    prune(draft, &old);
    Ok(())
}

/// Take every key on `properties` off the unlocked clip `segment_id`, and
/// those a split or trim left outside it too, as they still shape it. A
/// clip with none is left as it is.
pub(super) fn drop_keys(
    draft: &mut Draft,
    segment_id: &SegmentId,
    properties: &[&str],
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let groups = &mut draft.tracks[track_index].segments[segment_index].common_keyframes;
    let mut graphs = Vec::new();
    groups.retain(|group| {
        let dropped = properties.contains(&group.property_type.as_str());
        if dropped {
            graphs.extend(group.keyframe_list.iter().map(|key| key.graph_id.clone()));
        }
        !dropped
    });
    graphs.retain(|id| !id.is_empty());
    if !graphs.is_empty() {
        prune(draft, &graphs);
    }
    Ok(())
}

/// Drop the graphs `ids` that no key points at any more.
fn prune(draft: &mut Draft, ids: &[String]) {
    let used: Vec<String> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .flat_map(|segment| &segment.common_keyframes)
        .flat_map(|group| &group.keyframe_list)
        .map(|key| key.graph_id.clone())
        .filter(|id| ids.contains(id))
        .collect();
    draft
        .keyframe_graph_list
        .retain(|graph| !ids.contains(&graph.id) || used.contains(&graph.id));
}

/// Change the clip's pose at `offset` from its start to `pose`. Each part
/// that changed (position, scale, rotation) is keyed there when it already
/// has keys, and stored on the clip when it has none. A part that did not
/// change is left alone, so moving a clip never keys or stores its scale.
/// With `change.key` each part given is keyed there all the same.
pub fn key_pose(
    draft: &mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
    change: PoseChange,
) -> Result<(), EditError> {
    let offset = on_clip(draft, segment_id, offset);
    let finite = |part: Option<f64>| part.is_none_or(f64::is_finite);
    if !finite(change.x) || !finite(change.y) {
        return Err(EditError::Position);
    }
    if !finite(change.scale) || change.scale.is_some_and(|scale| scale <= 0.0) {
        return Err(EditError::Scale);
    }
    if !finite(change.rotation) {
        return Err(EditError::Angle);
    }
    let graphs = draft.keyframe_graph_list.clone();
    let segment = keyed(draft, segment_id, offset)?;
    let at = Micros(segment.target.start.0.saturating_add(offset.0));
    let (clip, uniform) =
        cutlass_model::clip_at(segment, &graphs, at).ok_or(EditError::KeysUnread)?;
    let was_scale = if uniform.on {
        uniform.value
    } else {
        clip.scale.x
    };
    let pose = Pose {
        x: change.x.unwrap_or(clip.transform.x),
        y: change.y.unwrap_or(clip.transform.y),
        scale: change.scale.unwrap_or(was_scale.abs()),
        rotation: change.rotation.unwrap_or(clip.rotation),
    };
    let same = |a: f64, b: f64| (a - b).abs() <= 1e-9;
    let moved = !same(clip.transform.x, pose.x) || !same(clip.transform.y, pose.y);
    let sized = !same(was_scale.abs(), pose.scale);
    let turned = !same(
        clip.rotation.rem_euclid(360.0),
        pose.rotation.rem_euclid(360.0),
    );
    let keyed_place = has_keys(segment, &POSITION_KEYS) || change.key;
    let keyed_size = has_keys(segment, &SCALE_KEYS) || change.key;
    let keyed_turn = has_keys(segment, &ROTATION_KEYS) || change.key;
    // Keying, a part given counts as changed even at its value.
    let given = |part: bool| change.key && part;
    let moved = moved || given(change.x.is_some() || change.y.is_some());
    let sized = sized || given(change.scale.is_some());
    let turned = turned || given(change.rotation.is_some());
    if moved && keyed_place {
        put_part(segment, Part::Position, offset, pose);
    }
    if sized && keyed_size {
        // With uniform scale off the height keeps its share of the width.
        let stretch = if uniform.on {
            1.0
        } else {
            placement::stretch_of(clip.scale.x, clip.scale.y)
        };
        put_part(segment, Part::Scale(stretch), offset, pose);
    }
    if turned && keyed_turn {
        put_part(segment, Part::Rotation, offset, pose);
    }
    if moved && !keyed_place {
        placement::set_position(draft, segment_id, pose.x, pose.y)?;
    }
    if sized && !keyed_size {
        placement::set_scale(draft, segment_id, pose.scale)?;
    }
    if turned && !keyed_turn {
        rotate::set_rotation(draft, segment_id, pose.rotation)?;
    }
    Ok(())
}

/// A part of the pose [`key_pose`] keys.
#[derive(Clone, Copy)]
enum Part {
    Position,
    /// The height's share of the width.
    Scale(f64),
    Rotation,
}

/// Key `part` of `pose` at `offset`. Scale keys both axes, and the name
/// that drives both when the clip already keys it.
fn put_part(segment: &mut Segment, part: Part, offset: Micros, pose: Pose) {
    match part {
        Part::Position => {
            cutlass_model::put_key(segment, POSITION_KEYS[0], offset, pose.x);
            cutlass_model::put_key(segment, POSITION_KEYS[1], offset, pose.y);
        }
        Part::Scale(stretch) => {
            cutlass_model::put_key(segment, SCALE_KEYS[0], offset, pose.scale);
            cutlass_model::put_key(segment, SCALE_KEYS[1], offset, pose.scale * stretch);
            if has_keys(segment, &SCALE_KEYS[2..]) {
                cutlass_model::put_key(segment, SCALE_KEYS[2], offset, pose.scale);
            }
        }
        Part::Rotation => {
            cutlass_model::put_key(segment, ROTATION_KEYS[0], offset, pose.rotation);
        }
    }
}

/// Key each of `values` (a property and its value) at `offset` from the
/// clip's start. Only properties a reader plays are taken.
pub fn key_values(
    draft: &mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
    values: &[(String, f64)],
) -> Result<(), EditError> {
    let offset = on_clip(draft, segment_id, offset);
    if values.is_empty() {
        return Err(EditError::KeyName {
            name: String::new(),
        });
    }
    for (property, value) in values {
        // A pen outline is keyed whole, by key_mask_points.
        let pen = cutlass_model::mask_key_parts(property)
            .is_some_and(|(base, _)| base == cutlass_model::MASK_PEN_KEY);
        if !is_keyable(property) || pen {
            return Err(EditError::KeyName {
                name: property.clone(),
            });
        }
        if let Some(range) = refused(property, *value) {
            return Err(EditError::KeyRange {
                name: property.clone(),
                range,
            });
        }
    }
    for (property, value) in values {
        if let Some(control) = cutlass_model::effect_control_id(property) {
            takes_effect_key(draft, segment_id, property, control, *value)?;
        }
    }
    let segment = keyed(draft, segment_id, offset)?;
    for (property, value) in values {
        cutlass_model::put_key(segment, property, offset, *value);
    }
    Ok(())
}

/// The range `property` takes, in words, when `value` is not one it can
/// hold as the edit that stores it takes: a scale above zero, an opacity
/// from 0 to 1, an Adjust slider from -1 to 1, a colour strength from 0
/// to 1, a count of typed characters not below 0, a text or shape style
/// its edit takes, anything else finite. `None` when the value is taken.
fn refused(property: &str, value: f64) -> Option<&'static str> {
    let range = key_range(property);
    (!in_range(property, value)).then_some(range)
}

/// What [`in_range`] takes for `property`, in words.
fn key_range(property: &str) -> &'static str {
    if SCALE_KEYS.contains(&property) {
        return "a number above 0 (1 is the clip's own size); 0 is refused, so squash to a small amount such as 0.01";
    }
    if property == cutlass_model::CAMERA_LENS_KEY {
        return "a length above 0 mm";
    }
    if ADJUST_KEYS.contains(&property)
        || cutlass_model::HSL_KEYS.contains(&property)
        || cutlass_model::WHEEL_KEYS.contains(&property)
    {
        return "-1 to 1";
    }
    if cutlass_model::TEXT_TYPED_KEYS.contains(&property) {
        return "0 and up (whole characters typed)";
    }
    if let Some(key) = cutlass_model::TextStyleKey::of(property) {
        return key.range();
    }
    if let Some(key) = cutlass_model::ShapeStyleKey::of(property) {
        return key.range();
    }
    if let Some(key) = cutlass_model::ClipEdgeKey::of(property) {
        return key.range();
    }
    if OPACITY_KEYS.contains(&property)
        || property == cutlass_model::CAMERA_BLUR_KEY
        || cutlass_model::is_unit_colour_key(property)
        || cutlass_model::GLOW_STRENGTH_KEYS.contains(&property)
        || cutlass_model::RELIGHT_STRENGTH_KEYS.contains(&property)
        || cutlass_model::SKIN_KEYS.contains(&property)
        || cutlass_model::RELIGHT_COLOR_KEYS.contains(&property)
        || cutlass_model::CANVAS_COLOR_KEYS.contains(&property)
        || cutlass_model::SHAPE_FILL_COLOR_KEYS.contains(&property)
        || cutlass_model::MOTION_BLUR_LENGTH_KEYS.contains(&property)
        || cutlass_model::MOTION_BLUR_BLEND_KEYS.contains(&property)
    {
        return "0 to 1";
    }
    if cutlass_model::GLOW_RANGE_KEYS.contains(&property) {
        return "0 to 3";
    }
    "a finite number"
}

/// Whether the clip `segment_id` is a recipe effect whose control
/// `control` (keyed as `property`) takes keys and holds `value`: a speed
/// control is never keyed, and a value past the control's range is
/// refused, as setting it is.
fn takes_effect_key(
    draft: &Draft,
    segment_id: &SegmentId,
    property: &str,
    control: &str,
    value: f64,
) -> Result<(), EditError> {
    let not_keyed = || EditError::KeyName {
        name: property.to_owned(),
    };
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let material = &draft.tracks[track_index].segments[segment_index].material_id;
    let Some(cutlass_model::MaterialRef::VideoEffect(effect)) =
        draft.materials.get(material.as_str())
    else {
        return Err(not_keyed());
    };
    let recipe = cutlass_effects::recipe(&effect.effect_id).ok_or_else(not_keyed)?;
    let Some(found) = recipe.controls.iter().find(|found| found.id == control) else {
        return Err(EditError::UnknownControl {
            effect: effect.effect_id.clone(),
            control: control.to_owned(),
            controls: super::effect::control_names(recipe),
        });
    };
    if !found.keyable() {
        return Err(not_keyed());
    }
    #[allow(clippy::cast_possible_truncation)]
    let narrow = value as f32;
    if narrow < found.min || narrow > found.max {
        return Err(EditError::ControlRange {
            effect: effect.effect_id.clone(),
            control: control.to_owned(),
            range: super::effect::control_range(found),
        });
    }
    Ok(())
}

/// Whether `value` is one `property` can hold; see [`refused`].
fn in_range(property: &str, value: f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    if SCALE_KEYS.contains(&property) || property == cutlass_model::CAMERA_LENS_KEY {
        return value > 0.0;
    }
    if OPACITY_KEYS.contains(&property) || property == cutlass_model::CAMERA_BLUR_KEY {
        return (0.0..=1.0).contains(&value);
    }
    if ADJUST_KEYS.contains(&property)
        || cutlass_model::HSL_KEYS.contains(&property)
        || cutlass_model::WHEEL_KEYS.contains(&property)
    {
        return (-1.0..=1.0).contains(&value);
    }
    if cutlass_model::is_unit_colour_key(property)
        || cutlass_model::GLOW_STRENGTH_KEYS.contains(&property)
        || cutlass_model::RELIGHT_STRENGTH_KEYS.contains(&property)
        || cutlass_model::SKIN_KEYS.contains(&property)
        || cutlass_model::RELIGHT_COLOR_KEYS.contains(&property)
        || cutlass_model::CANVAS_COLOR_KEYS.contains(&property)
        || cutlass_model::SHAPE_FILL_COLOR_KEYS.contains(&property)
        || cutlass_model::MOTION_BLUR_LENGTH_KEYS.contains(&property)
        || cutlass_model::MOTION_BLUR_BLEND_KEYS.contains(&property)
    {
        return (0.0..=1.0).contains(&value);
    }
    if cutlass_model::GLOW_RANGE_KEYS.contains(&property) {
        return (0.0..=cutlass_model::MAX_GLOW_RANGE).contains(&value);
    }
    if cutlass_model::TEXT_TYPED_KEYS.contains(&property) {
        return value >= 0.0;
    }
    if let Some(key) = cutlass_model::TextStyleKey::of(property) {
        return key.takes(value);
    }
    if let Some(key) = cutlass_model::ShapeStyleKey::of(property) {
        return key.takes(value);
    }
    if let Some(key) = cutlass_model::ClipEdgeKey::of(property) {
        return key.takes(value);
    }
    true
}

/// Take the keys on `properties` at `offset` from the clip's start off.
pub fn unkey_values(
    draft: &mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
    properties: &[String],
) -> Result<(), EditError> {
    let offset = on_clip(draft, segment_id, offset);
    if properties.is_empty() {
        return Err(EditError::KeyName {
            name: String::new(),
        });
    }
    if let Some(name) = properties.iter().find(|property| !is_keyable(property)) {
        return Err(EditError::KeyName { name: name.clone() });
    }
    let segment = keyed(draft, segment_id, offset)?;
    let graphs: Vec<String> = segment
        .common_keyframes
        .iter()
        .filter(|group| properties.contains(&group.property_type))
        .flat_map(|group| &group.keyframe_list)
        .filter(|key| key.time_offset == offset && !key.graph_id.is_empty())
        .map(|key| key.graph_id.clone())
        .collect();
    if !cutlass_model::remove_keys_where(segment, offset, |property| {
        properties.iter().any(|wanted| wanted == property)
    }) {
        return Err(EditError::NoKey);
    }
    prune(draft, &graphs);
    Ok(())
}

/// Key the outline of the pen mask at `index` (0 the first) among
/// `segment_id`'s clip masks at `offset` from its start: `points` holds
/// each anchor where it stands then, in the drawing's order and its box's
/// units, one for each point of the drawing. Between keys each anchor
/// moves from one to the next, its handles going with it.
pub fn key_mask_points(
    draft: &mut Draft,
    segment_id: &SegmentId,
    index: usize,
    offset: Micros,
    points: &[[f64; 2]],
) -> Result<(), EditError> {
    let offset = on_clip(draft, segment_id, offset);
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let listed =
        cutlass_effects::segment_masks(draft, &draft.tracks[track_index].segments[segment_index]);
    let listed = listed.get(index).ok_or(EditError::Mask)?;
    let fits = matches!(
        &listed.art,
        Some(cutlass_effects::MaskArt::Pen { points: drawn }) if drawn.len() == points.len()
    );
    let finite = points
        .iter()
        .flatten()
        .all(|value| value.is_finite() && value.abs() <= 4.0);
    if !fits || !finite {
        return Err(EditError::MaskArt);
    }
    let name = cutlass_model::mask_key(cutlass_model::MASK_PEN_KEY, listed.key_record());
    let segment = keyed(draft, segment_id, offset)?;
    cutlass_model::put_values(
        segment,
        &name,
        offset,
        points.iter().flatten().copied().collect(),
    );
    Ok(())
}

/// `offset` as a key on `segment_id` is stored: one that is past the
/// clip's end by less than half a frame is on its end. A caller that
/// counts in frames and rounds to microseconds lands there, and no frame
/// is drawn in between. Any other offset is left as it is.
fn on_clip(draft: &Draft, segment_id: &SegmentId, offset: Micros) -> Micros {
    let Ok((track_index, segment_index)) = locate(draft, segment_id) else {
        return offset;
    };
    let length = draft.tracks[track_index].segments[segment_index]
        .target
        .duration;
    let past = offset.0.saturating_sub(length.0);
    if past > 0 && super::under_half_a_frame(draft, past) {
        length
    } else {
        offset
    }
}

/// The unlocked clip `segment_id`, when `offset` is on it.
fn keyed<'a>(
    draft: &'a mut Draft,
    segment_id: &SegmentId,
    offset: Micros,
) -> Result<&'a mut Segment, EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let segment = &mut draft.tracks[track_index].segments[segment_index];
    if offset.0 < 0 || offset.0 > segment.target.duration.0 {
        return Err(EditError::KeyTime {
            segment: segment.id.clone(),
            offset,
            length: segment.target.duration,
        });
    }
    Ok(segment)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Micros, POSITION_KEYS, ROTATION_KEYS, Segment, TimeRange, has_keys, key_offsets,
    };

    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    fn open() -> Session {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = "main".into();
        let mut session = Session::open(draft);
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        segment.uniform_scale.on = true;
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: "main".into(),
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        session
    }

    fn pose(offset: i64, x: f64) -> Request {
        Request::KeyPose {
            segment_id: "a".into(),
            offset: Micros(offset),
            x: Some(x),
            y: Some(0.0),
            scale: Some(2.0),
            rotation: Some(0.0),
            key: false,
        }
    }

    #[test]
    fn a_keyed_pose_moves_the_clip_between_its_keys_and_undoes() {
        let mut session = open();
        let revision = session
            .apply(
                1,
                &[Request::AddKeyframe {
                    segment_id: "a".into(),
                    offset: Micros(0),
                    properties: Vec::new(),
                }],
            )
            .unwrap();
        let revision = session.apply(revision, &[pose(500_000, 1.0)]).unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(key_offsets(segment), [Micros(0), Micros(500_000)]);
        // A keyed part is keyed, not stored.
        assert_eq!(segment.clip.transform.x, 0.0);
        let (clip, uniform) = cutlass_model::clip_at(segment, &[], Micros(250_000)).unwrap();
        assert_eq!(clip.transform.x, 0.5);
        assert_eq!(uniform.value, 1.5);
        // The turn and opacity did not change, so they get no key there.
        for name in ["KFTypeRotation", "KFTypeAlpha"] {
            let group = segment
                .common_keyframes
                .iter()
                .find(|group| group.property_type == name)
                .unwrap();
            assert_eq!(group.keyframe_list.len(), 1, "{name}");
        }

        session
            .apply(
                revision,
                &[Request::RemoveKeyframe {
                    segment_id: "a".into(),
                    offset: Micros(0),
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(key_offsets(segment), [Micros(500_000)]);
        session.undo().unwrap();
        session.undo().unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(key_offsets(segment), [Micros(0)]);
        assert_eq!(segment.clip.transform.x, 0.0);
    }

    #[test]
    fn a_split_or_a_start_trim_keeps_each_key_on_its_moment() {
        let mut session = open();
        let revision = session
            .apply(
                1,
                &[
                    values(0, &[("KFTypePositionX", 0.0)]),
                    values(800_000, &[("KFTypePositionX", 1.0)]),
                ],
            )
            .unwrap();
        let x_at = |session: &Session, id: &str, time: i64| {
            let segment = session.draft().tracks[0]
                .segments
                .iter()
                .find(|segment| segment.id.as_str() == id)
                .unwrap();
            cutlass_model::clip_at(segment, &[], Micros(time))
                .unwrap()
                .0
                .transform
                .x
        };
        let before = x_at(&session, "a", 600_000);
        let revision = session
            .apply(
                revision,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(400_000),
                    right_id: "b".into(),
                }],
            )
            .unwrap();
        assert_eq!(x_at(&session, "b", 600_000), before);
        assert_eq!(x_at(&session, "a", 200_000), 0.25);
        session
            .apply(
                revision,
                &[Request::Trim {
                    segment_id: "b".into(),
                    edge: crate::request::TrimEdge::Start,
                    time: Micros(500_000),
                }],
            )
            .unwrap();
        // Main packs, so the trimmed clip slides back to the cut; the
        // footage a tenth of a second in is still the old 0.6 s.
        let right = &session.draft().tracks[0].segments[1];
        assert_eq!(key_offsets(right), [Micros(-500_000), Micros(300_000)]);
        let start = right.target.start.0;
        assert_eq!(x_at(&session, "b", start + 100_000), before);
    }

    #[test]
    fn keying_position_leaves_scale_and_the_turn_unkeyed() {
        let mut session = open();
        let revision = session
            .apply(
                1,
                &[
                    values(0, &[("KFTypePositionX", 0.0), ("KFTypePositionY", 0.0)]),
                    values(
                        800_000,
                        &[("KFTypePositionX", 1.0), ("KFTypePositionY", 0.0)],
                    ),
                ],
            )
            .unwrap();
        // A drag that moves the clip and resizes it: the move is keyed, the
        // new size is stored, and the turn is left alone.
        let revision = session
            .apply(
                revision,
                &[Request::KeyPose {
                    segment_id: "a".into(),
                    offset: Micros(400_000),
                    x: Some(-0.5),
                    y: Some(0.25),
                    scale: Some(3.0),
                    rotation: Some(0.0),
                    key: false,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        let names: Vec<&str> = segment
            .common_keyframes
            .iter()
            .map(|group| group.property_type.as_str())
            .collect();
        assert_eq!(names, ["KFTypePositionX", "KFTypePositionY"]);
        assert_eq!(
            key_offsets(segment),
            [Micros(0), Micros(400_000), Micros(800_000)]
        );
        assert_eq!(segment.uniform_scale.value, 3.0);
        assert_eq!(segment.clip.transform.x, 0.0);
        // The scale is the same all along the clip.
        for time in [0, 200_000, 600_000, 1_000_000] {
            let (_, uniform) = cutlass_model::clip_at(segment, &[], Micros(time)).unwrap();
            assert_eq!(uniform.value, 3.0);
        }
        // Resizing alone, the place left out, adds no position key.
        session
            .apply(
                revision,
                &[Request::KeyPose {
                    segment_id: "a".into(),
                    offset: Micros(600_000),
                    x: None,
                    y: None,
                    scale: Some(2.0),
                    rotation: None,
                    key: false,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(key_offsets(segment).len(), 3);
        assert_eq!(segment.uniform_scale.value, 2.0);
    }

    #[test]
    fn a_pose_with_only_its_place_keys_the_place_and_keeps_the_rest() {
        let mut session = open();
        let revision = session
            .apply(
                1,
                &[
                    Request::SetRotation {
                        segment_id: "a".into(),
                        degrees: 30.0,
                    },
                    values(0, &[("KFTypePositionX", 0.0), ("KFTypePositionY", 0.0)]),
                ],
            )
            .unwrap();
        // Written as an assistant writes it: only x.
        let request: Request =
            serde_json::from_str(r#"{"op":"key_pose","segment_id":"a","offset":500000,"x":0.75}"#)
                .unwrap();
        session.apply(revision, &[request]).unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        let (clip, uniform) = cutlass_model::clip_at(segment, &[], Micros(500_000)).unwrap();
        assert_eq!((clip.transform.x, clip.transform.y), (0.75, 0.0));
        assert_eq!(clip.rotation, 30.0);
        assert_eq!(uniform.value, 1.0, "the size is the fixture's, untouched");
        assert_eq!(key_offsets(segment), [Micros(0), Micros(500_000)]);
    }

    #[test]
    fn a_keyed_resize_with_uniform_off_keeps_the_stretch() {
        let mut session = open();
        let revision = session
            .apply(
                1,
                &[
                    Request::SetUniformScale {
                        segment_id: "a".into(),
                        on: false,
                    },
                    values(0, &[("KFTypeScaleX", 1.0), ("KFTypeScaleY", 2.0)]),
                ],
            )
            .unwrap();
        session
            .apply(
                revision,
                &[Request::KeyPose {
                    segment_id: "a".into(),
                    offset: Micros(0),
                    x: Some(0.0),
                    y: Some(0.0),
                    scale: Some(1.5),
                    rotation: Some(0.0),
                    key: false,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        let (clip, uniform) = cutlass_model::clip_at(segment, &[], Micros(0)).unwrap();
        assert!(!uniform.on);
        assert_eq!((clip.scale.x, clip.scale.y), (1.5, 3.0));
    }

    #[test]
    fn a_pose_key_out_of_range_is_refused() {
        let mut session = open();
        for (name, value) in [
            ("KFTypeScaleX", 0.0),
            ("KFTypeScale", -1.0),
            ("KFTypeAlpha", 1.5),
            ("alpha", -0.1),
            ("KFTypeRotation", f64::NAN),
            ("KFTypeAdjustExposure", 1.5),
            ("KFTypeLutStrength", 1.5),
            ("KFTypeChromaShadow", -0.5),
            ("KFTypeTextSize", 0.0),
            ("KFTypeTextStrokeWidth", 1.0),
            ("KFTypeShapeFillAlpha", 2.0),
            ("KFTypeShapeWidth", -1.0),
            ("KFTypeHslRedHue", 1.5),
            ("KFTypeWheelGainLuma", -2.0),
            ("KFTypeTextGlowRange", 3.5),
            ("KFTypeRelightColorG", -0.5),
            ("KFTypeCanvasColorB", 1.5),
            ("KFTypeMotionBlurBlend", -0.1),
            ("KFTypeTextTyped", -1.0),
        ] {
            assert!(
                matches!(
                    session.apply(1, &[values(0, &[(name, value)])]),
                    Err(EditError::KeyRange { name: refused, .. }) if refused == name
                ),
                "{name}"
            );
        }
        assert_eq!(
            session.apply(1, &[pose(0, f64::INFINITY)]),
            Err(EditError::Position)
        );
        assert!(
            session.draft().tracks[0].segments[0]
                .common_keyframes
                .is_empty()
        );
        session
            .apply(
                1,
                &[values(
                    0,
                    &[("KFTypeAlpha", 0.0), ("KFTypeRotation", 720.0)],
                )],
            )
            .unwrap();
    }

    #[test]
    fn a_key_off_the_clip_or_missing_is_refused() {
        let mut session = open();
        assert_eq!(
            session.apply(1, &[pose(1_020_000, 0.0)]),
            Err(EditError::KeyTime {
                segment: "a".into(),
                offset: Micros(1_020_000),
                length: Micros(1_000_000),
            })
        );
        assert_eq!(
            session.apply(
                1,
                &[Request::RemoveKeyframe {
                    segment_id: "a".into(),
                    offset: Micros(0),
                }]
            ),
            Err(EditError::NoKey)
        );
    }

    fn graph(offset: i64, graph: Option<&str>) -> Request {
        Request::SetKeyframeGraph {
            segment_id: "a".into(),
            offset: Micros(offset),
            graph: graph.map(str::to_owned),
            properties: Vec::new(),
        }
    }

    #[test]
    fn a_curve_eases_each_pose_group_and_goes_with_its_key() {
        let mut session = open();
        let revision = session
            .apply(
                1,
                &[Request::AddKeyframe {
                    segment_id: "a".into(),
                    offset: Micros(0),
                    properties: Vec::new(),
                }],
            )
            .unwrap();
        let revision = session.apply(revision, &[pose(500_000, 1.0)]).unwrap();
        assert_eq!(
            session.apply(revision, &[graph(0, Some("Ease In"))]),
            Err(EditError::FirstKey { offset: Micros(0) })
        );
        assert_eq!(
            session.apply(revision, &[graph(500_000, Some("Wobble"))]),
            Err(EditError::Graph {
                name: "Wobble".to_owned()
            })
        );
        let revision = session
            .apply(revision, &[graph(500_000, Some("Ease In"))])
            .unwrap();
        let draft = session.draft();
        // Position and scale changed at the second key; the turn did not.
        assert_eq!(draft.keyframe_graph_list.len(), 4);
        assert!(
            draft
                .keyframe_graph_list
                .iter()
                .all(|graph| graph.resource_name == "Ease In")
        );
        let segment = &draft.tracks[0].segments[0];
        let (clip, _) =
            cutlass_model::clip_at(segment, &draft.keyframe_graph_list, Micros(250_000)).unwrap();
        assert!(clip.transform.x < 0.4, "{}", clip.transform.x);

        let revision = session
            .apply(revision, &[graph(500_000, Some("Ease Out"))])
            .unwrap();
        let names: Vec<&str> = session
            .draft()
            .keyframe_graph_list
            .iter()
            .map(|graph| graph.resource_name.as_str())
            .collect();
        assert_eq!(names, ["Ease Out"; 4]);

        session.apply(revision, &[graph(500_000, None)]).unwrap();
        assert!(session.draft().keyframe_graph_list.is_empty());
        session.undo().unwrap();
        assert_eq!(session.draft().keyframe_graph_list.len(), 4);
        session
            .apply(
                session.revision(),
                &[Request::RemoveKeyframe {
                    segment_id: "a".into(),
                    offset: Micros(500_000),
                }],
            )
            .unwrap();
        assert!(session.draft().keyframe_graph_list.is_empty());
    }

    #[test]
    fn an_add_keyframe_with_names_keys_only_those_pose_parts() {
        let mut session = open();
        let add = |properties: &[&str]| Request::AddKeyframe {
            segment_id: "a".into(),
            offset: Micros(0),
            properties: properties.iter().map(|name| (*name).to_owned()).collect(),
        };
        assert_eq!(
            session.apply(1, &[add(&["KFTypeVolume"])]),
            Err(EditError::KeyName {
                name: "KFTypeVolume".to_owned()
            })
        );
        session
            .apply(1, &[add(&["KFTypePositionX", "KFTypePositionY"])])
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        let keyed: Vec<&str> = segment
            .common_keyframes
            .iter()
            .map(|group| group.property_type.as_str())
            .collect();
        assert_eq!(keyed, ["KFTypePositionX", "KFTypePositionY"]);
    }

    #[test]
    fn a_keying_pose_starts_an_animation_on_a_clip_with_no_keys() {
        let mut session = open();
        // As an assistant writes it: the scale only, twice, keyed.
        let at = |offset: i64, scale: f64| -> Request {
            serde_json::from_str(&format!(
                r#"{{"op":"key_pose","segment_id":"a","offset":{offset},"scale":{scale},"key":true}}"#
            ))
            .unwrap()
        };
        let revision = session.apply(1, &[at(0, 0.5)]).unwrap();
        session.apply(revision, &[at(800_000, 2.0)]).unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(key_offsets(segment), [Micros(0), Micros(800_000)]);
        let scale = |time: i64| {
            let (clip, uniform) = cutlass_model::clip_at(segment, &[], Micros(time)).unwrap();
            if uniform.on {
                uniform.value
            } else {
                clip.scale.x
            }
        };
        assert_eq!((scale(0), scale(800_000)), (0.5, 2.0));
        assert!((scale(400_000) - 1.25).abs() < 1e-9, "{}", scale(400_000));
        // Only the scale is keyed; the place and turn are left alone.
        assert!(!has_keys(segment, &POSITION_KEYS));
        assert!(!has_keys(segment, &ROTATION_KEYS));
        // A part given at the value it already plays is keyed too.
        session
            .apply(
                session.revision(),
                &[serde_json::from_str(
                    r#"{"op":"key_pose","segment_id":"a","offset":400000,"rotation":0.0,"key":true}"#,
                )
                .unwrap()],
            )
            .unwrap();
        assert!(has_keys(
            &session.draft().tracks[0].segments[0],
            &ROTATION_KEYS
        ));
    }

    #[test]
    fn a_curve_with_no_names_eases_a_masks_keys_when_no_pose_key_is_there() {
        let mut session = open();
        let (w, h) = (cutlass_model::MASK_KEYS[2], cutlass_model::MASK_KEYS[3]);
        let revision = session
            .apply(
                1,
                &[
                    values(0, &[(w, 0.1), (h, 0.1)]),
                    values(800_000, &[(w, 1.0), (h, 1.0)]),
                ],
            )
            .unwrap();
        let curve = |offset: i64| Request::SetKeyframeGraph {
            segment_id: "a".into(),
            offset: Micros(offset),
            graph: Some("Cubic Out".to_owned()),
            properties: Vec::new(),
        };
        let revision = session.apply(revision, &[curve(800_000)]).unwrap();
        let eased = |session: &Session| -> Vec<String> {
            session.draft().tracks[0].segments[0]
                .common_keyframes
                .iter()
                .filter(|group| {
                    group
                        .keyframe_list
                        .iter()
                        .any(|key| !key.graph_id.is_empty())
                })
                .map(|group| group.property_type.clone())
                .collect()
        };
        assert_eq!(eased(&session), [w, h]);
        // With a pose key there too, only the pose is eased, as the Graphs
        // panel does.
        let revision = session
            .apply(
                revision,
                &[
                    values(0, &[("KFTypePositionX", 0.0)]),
                    values(400_000, &[("KFTypePositionX", 1.0), (w, 0.5)]),
                ],
            )
            .unwrap();
        session.apply(revision, &[curve(400_000)]).unwrap();
        assert_eq!(eased(&session), [w, h, "KFTypePositionX"]);
        let x = session.draft().tracks[0].segments[0]
            .common_keyframes
            .iter()
            .find(|group| group.property_type == w)
            .unwrap();
        let at_half = x
            .keyframe_list
            .iter()
            .find(|key| key.time_offset == Micros(400_000))
            .unwrap();
        assert!(
            at_half.graph_id.is_empty(),
            "the mask key at 0.4 s is left straight"
        );
    }

    #[test]
    fn a_curve_on_named_keys_eases_only_those() {
        let mut session = open();
        let x = cutlass_model::MASK_KEYS[0];
        let revision = session
            .apply(
                1,
                &[
                    values(
                        0,
                        &[(x, 0.0), ("KFTypeVolume", 1.0), ("KFTypePositionX", 0.0)],
                    ),
                    values(
                        800_000,
                        &[(x, 1.0), ("KFTypeVolume", 0.0), ("KFTypePositionX", 1.0)],
                    ),
                ],
            )
            .unwrap();
        let ease = |properties: &[&str]| Request::SetKeyframeGraph {
            segment_id: "a".into(),
            offset: Micros(800_000),
            graph: Some("Ease In".to_owned()),
            properties: properties.iter().map(|name| (*name).to_owned()).collect(),
        };
        session.apply(revision, &[ease(&[x])]).unwrap();
        let draft = session.draft();
        assert_eq!(draft.keyframe_graph_list.len(), 1);
        let segment = &draft.tracks[0].segments[0];
        let eased: Vec<&str> = segment
            .common_keyframes
            .iter()
            .filter(|group| {
                group
                    .keyframe_list
                    .iter()
                    .any(|key| !key.graph_id.is_empty())
            })
            .map(|group| group.property_type.as_str())
            .collect();
        assert_eq!(eased, [x]);
        // A name with no span there eases nothing.
        assert_eq!(
            session.apply(session.revision(), &[ease(&["KFTypeRotation"])]),
            Err(EditError::NoKey)
        );
    }

    #[test]
    fn a_hold_curve_steps_to_its_key_and_is_stored_as_a_graph() {
        let mut session = open();
        let revision = session.apply(1, &[pose(0, 0.0)]).unwrap();
        let revision = session
            .apply(
                revision,
                &[Request::AddKeyframe {
                    segment_id: "a".into(),
                    offset: Micros(0),
                    properties: Vec::new(),
                }],
            )
            .unwrap();
        let revision = session.apply(revision, &[pose(600_000, 1.0)]).unwrap();
        session
            .apply(revision, &[graph(600_000, Some(cutlass_model::HOLD))])
            .unwrap();
        let x = |draft: &cutlass_model::Draft, at: i64| {
            let segment = &draft.tracks[0].segments[0];
            cutlass_model::clip_at(segment, &draft.keyframe_graph_list, Micros(at))
                .unwrap()
                .0
                .transform
                .x
        };
        let draft = session.draft().clone();
        assert_eq!(x(&draft, 300_000), 0.0);
        assert_eq!(x(&draft, 599_999), 0.0);
        assert_eq!(x(&draft, 600_000), 1.0);
        let stored = draft
            .keyframe_graph_list
            .iter()
            .find(|graph| graph.resource_name == cutlass_model::HOLD)
            .unwrap();
        assert_eq!(stored.resource_id, "cutlass-graph-hold");
        // Written and read back, it still holds.
        let json = serde_json::to_string(&draft).unwrap();
        let back: cutlass_model::Draft = serde_json::from_str(&json).unwrap();
        assert_eq!(x(&back, 599_999), 0.0);
        assert_eq!(x(&back, 600_000), 1.0);
    }

    fn values(offset: i64, values: &[(&str, f64)]) -> Request {
        Request::KeyValues {
            segment_id: "a".into(),
            offset: Micros(offset),
            values: values.iter().map(|(p, v)| ((*p).to_owned(), *v)).collect(),
        }
    }

    #[test]
    fn named_values_are_keyed_and_taken_off_apart_from_the_pose() {
        let mut session = open();
        let x = cutlass_model::MASK_KEYS[0];
        let revision = session
            .apply(
                1,
                &[
                    values(0, &[(x, -0.5), ("KFTypeVolume", 1.0)]),
                    values(800_000, &[(x, 0.5), ("KFTypeVolume", 0.25)]),
                    Request::AddKeyframe {
                        segment_id: "a".into(),
                        offset: Micros(800_000),
                        properties: Vec::new(),
                    },
                ],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        let at = |segment: &Segment, name: &str, offset: i64| {
            cutlass_model::sample(&segment.common_keyframes, &[], &[name], offset)
                .flatten()
                .unwrap()
        };
        assert!((at(segment, x, 400_000) - 0.0).abs() < 1e-9);
        assert!((at(segment, "KFTypeVolume", 400_000) - 0.625).abs() < 1e-9);
        // A key already there takes the new value.
        let revision = session
            .apply(revision, &[values(800_000, &[(x, 0.75)])])
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(at(segment, x, 800_000), 0.75);

        // The pose's ◆ takes only the pose off.
        let revision = session
            .apply(
                revision,
                &[Request::RemoveKeyframe {
                    segment_id: "a".into(),
                    offset: Micros(800_000),
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert!(cutlass_model::key_offsets_where(segment, cutlass_model::is_pose_key).is_empty());
        assert_eq!(key_offsets(segment), [Micros(0), Micros(800_000)]);

        session
            .apply(
                revision,
                &[Request::UnkeyValues {
                    segment_id: "a".into(),
                    offset: Micros(800_000),
                    properties: vec![x.to_owned()],
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(at(segment, x, 800_000), -0.5, "only the first key is left");
        assert_eq!(at(segment, "KFTypeVolume", 800_000), 0.25);
    }

    #[test]
    fn a_value_nothing_plays_or_off_the_clip_is_refused() {
        let mut session = open();
        for (request, error) in [
            (
                values(0, &[("KFTypeBrightness", 0.5)]),
                EditError::KeyName {
                    name: "KFTypeBrightness".to_owned(),
                },
            ),
            (
                values(0, &[("KFTypeVolume", f64::NAN)]),
                EditError::KeyRange {
                    name: "KFTypeVolume".to_owned(),
                    range: "a finite number",
                },
            ),
            (
                values(0, &[]),
                EditError::KeyName {
                    name: String::new(),
                },
            ),
            (
                values(2_000_000, &[("KFTypeVolume", 1.0)]),
                EditError::KeyTime {
                    segment: "a".into(),
                    offset: Micros(2_000_000),
                    length: Micros(1_000_000),
                },
            ),
            (
                Request::UnkeyValues {
                    segment_id: "a".into(),
                    offset: Micros(0),
                    properties: vec!["KFTypeVolume".to_owned()],
                },
                EditError::NoKey,
            ),
        ] {
            assert_eq!(session.apply(1, &[request]), Err(error));
        }
    }

    #[test]
    fn a_skin_slider_takes_keys_from_0_to_1() {
        for key in cutlass_model::SKIN_KEYS {
            assert_eq!(super::refused(key, 0.0), None, "{key}");
            assert_eq!(super::refused(key, 1.0), None, "{key}");
            assert_eq!(super::refused(key, 1.5), Some("0 to 1"), "{key}");
            assert_eq!(super::refused(key, -0.2), Some("0 to 1"), "{key}");
        }
    }

    #[test]
    fn a_pen_outline_takes_keys_whole_and_moves_between_them() {
        let mut session = open();
        let point = |x: f64, y: f64| serde_json::json!({"at": [x, y], "handle_in": [0, 0], "handle_out": [0, 0], "round": 0});
        let pen: Request = serde_json::from_value(serde_json::json!({
            "op": "set_mask", "segment_id": "a", "material_id": "a-pen",
            "mask": {"shape": "pen", "x": 0, "y": 0, "width": 1, "height": 1, "rotation": 0, "feather": 0, "round": 0, "invert": false},
            "art": {"kind": "pen", "points": [point(-0.5, 0.5), point(0.5, 0.5), point(0.0, -0.5)]},
        }))
        .unwrap();
        session.apply(session.revision(), &[pen]).unwrap();
        let key = |offset: i64, dx: f64| Request::KeyMaskPoints {
            segment_id: "a".into(),
            index: 0,
            offset: Micros(offset),
            points: vec![[-0.5 + dx, 0.5], [0.5 + dx, 0.5], [dx, -0.5]],
        };
        session
            .apply(session.revision(), &[key(0, 0.0), key(1_000_000, 0.4)])
            .unwrap();
        let draft = session.draft();
        let segment = &draft.tracks[0].segments[0];
        let listed = &cutlass_effects::segment_masks(draft, segment)[0];
        let halfway = listed
            .art_at(segment, &draft.keyframe_graph_list, Micros(500_000))
            .unwrap();
        let cutlass_effects::MaskArt::Pen { points } = halfway else {
            panic!("a pen drawing")
        };
        assert!((points[1].at[0] - 0.7).abs() < 1e-9, "{:?}", points[1].at);
        assert!((points[2].at[1] + 0.5).abs() < 1e-9);
        // The wrong number of points, or the outline through key_values, is refused.
        let short = Request::KeyMaskPoints {
            segment_id: "a".into(),
            index: 0,
            offset: Micros(0),
            points: vec![[0.0, 0.0]],
        };
        assert_eq!(
            session.apply(session.revision(), &[short]),
            Err(EditError::MaskArt)
        );
        let single = Request::KeyValues {
            segment_id: "a".into(),
            offset: Micros(0),
            values: vec![(cutlass_model::MASK_PEN_KEY.to_owned(), 0.0)],
        };
        assert!(session.apply(session.revision(), &[single]).is_err());
    }
}
