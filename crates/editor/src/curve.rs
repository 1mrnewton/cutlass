//! The graph of one property between two keys. Positions are fractions
//! of the span and of the change, independent of the inspector's size.

use cutlass_model::{Draft, GraphPoint, KeyframeGraph, Micros, SegmentId, editable_graph};

#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub property: String,
    pub start: Micros,
    pub end: Micros,
    pub graph: Option<KeyframeGraph>,
    pub missing: bool,
}

/// Read the original controls, never the samples drawn on a preset tile.
/// Keep separate spans when the two axes have keys at different times.
#[must_use]
pub fn spans(draft: &Draft, id: &SegmentId) -> Vec<Span> {
    let Some(clip) = draft
        .tracks
        .iter()
        .flat_map(|r| &r.segments)
        .find(|c| c.id == *id)
    else {
        return Vec::new();
    };
    // Keep the first definition, just as the evaluator does, and avoid
    // searching the entire graph list again at every key.
    let mut graphs = std::collections::HashMap::new();
    if draft.keyframe_graph_list.len() > 24
        && clip
            .common_keyframes
            .iter()
            .flat_map(|g| &g.keyframe_list)
            .nth(4)
            .is_some()
    {
        for graph in &draft.keyframe_graph_list {
            if !graph.id.is_empty() {
                graphs.entry(graph.id.as_str()).or_insert(graph);
            }
        }
    }
    let mut spans = Vec::new();
    for group in &clip.common_keyframes {
        let mut keys: Vec<_> = group.keyframe_list.iter().collect();
        keys.sort_by_key(|key| key.time_offset.0);
        for pair in keys.windows(2) {
            let (left, right) = (pair[0], pair[1]);
            if left.time_offset.0 < 0
                || right.time_offset.0 > clip.target.duration.0
                || left.time_offset.0 >= right.time_offset.0
            {
                continue;
            }
            let graph = if right.graph_id.is_empty() {
                None
            } else if graphs.is_empty() {
                draft
                    .keyframe_graph_list
                    .iter()
                    .find(|g| g.id == right.graph_id)
            } else {
                graphs.get(right.graph_id.as_str()).copied()
            }
            .cloned();
            spans.push(Span {
                property: group.property_type.clone(),
                start: left.time_offset,
                end: right.time_offset,
                missing: !right.graph_id.is_empty() && graph.is_none(),
                graph,
            });
        }
    }
    spans
}

/// A straight line with two distinct handles to pick up.
#[must_use]
pub fn straight() -> Vec<GraphPoint> {
    (0..=3)
        .map(|i| {
            let mut p = GraphPoint::default();
            p.point.x = f64::from(i) / 3.0;
            p.point.y = p.point.x;
            p.kind = i64::from(i != 0 && i != 3);
            p
        })
        .collect()
}

/// Move one control without changing the time order of the anchors.
/// The two controls of a single cubic can cross in time.
pub fn move_point(points: &mut [GraphPoint], index: usize, x: f64, y: f64) -> bool {
    if index == 0
        || index >= points.len().saturating_sub(1)
        || !x.is_finite()
        || !y.is_finite()
        || !editable_graph(points)
    {
        return false;
    }
    let anchor = index.is_multiple_of(3);
    let lo = if anchor { index - 3 } else { index - index % 3 };
    let hi = if anchor { index + 3 } else { lo + 3 };
    let x = x.clamp(points[lo].point.x, points[hi].point.x);
    if anchor {
        if x <= points[lo].point.x || x >= points[hi].point.x {
            return false;
        }
        // The far handles stay attached to their anchors, but must
        // remain inside the shortened piece when its boundary moves.
        points[lo + 1].point.x = points[lo + 1].point.x.min(x);
        points[hi - 1].point.x = points[hi - 1].point.x.max(x);
        let dx = x - points[index].point.x;
        let dy = y - points[index].point.y;
        for other in [index - 1, index + 1] {
            let (min, max) = if other < index {
                (points[lo].point.x, x)
            } else {
                (x, points[hi].point.x)
            };
            let p = &mut points[other].point;
            p.x = (p.x + dx).clamp(min, max);
            p.y += dy;
        }
    }
    points[index].point.x = x;
    points[index].point.y = y;
    true
}

fn mix(a: &GraphPoint, b: &GraphPoint, t: f64) -> GraphPoint {
    let mut out = GraphPoint {
        kind: 1,
        ..GraphPoint::default()
    };
    out.point.x = a.point.x * (1.0 - t) + b.point.x * t;
    out.point.y = a.point.y * (1.0 - t) + b.point.y * t;
    out
}

/// Split the cubic at time x by de Casteljau subdivision, preserving its shape.
pub fn split(points: &mut Vec<GraphPoint>, x: f64) -> Option<usize> {
    if !editable_graph(points) {
        return None;
    }
    let i = (0..points.len() - 1)
        .step_by(3)
        .find(|&i| points[i].point.x < x && x < points[i + 3].point.x)?;
    let (a, b, c, d) = (&points[i], &points[i + 1], &points[i + 2], &points[i + 3]);
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..48 {
        let t = (low + high) / 2.0;
        let s = 1.0 - t;
        let value = a.point.x * s * s * s
            + 3.0 * b.point.x * s * s * t
            + 3.0 * c.point.x * s * t * t
            + d.point.x * t * t * t;
        if value < x {
            low = t;
        } else {
            high = t;
        }
    }
    let t = (low + high) / 2.0;
    let (ab, bc, cd) = (mix(a, b, t), mix(b, c, t), mix(c, d, t));
    let (left, right) = (mix(&ab, &bc, t), mix(&bc, &cd, t));
    let mut middle = mix(&left, &right, t);
    if middle.point.x <= a.point.x || middle.point.x >= d.point.x {
        return None;
    }
    middle.kind = 0;
    points.splice(i + 1..i + 3, [ab, left, middle, right, cd]);
    Some(i + 3)
}

pub fn remove(points: &mut Vec<GraphPoint>, index: usize) -> bool {
    if index == 0
        || index >= points.len().saturating_sub(1)
        || !index.is_multiple_of(3)
        || !editable_graph(points)
    {
        return false;
    }
    points.drain(index - 1..=index + 1);
    true
}

/// Give the selected anchor horizontal handles, each a third of the
/// distance to its neighbour. An endpoint has only one handle.
pub fn smooth(points: &mut [GraphPoint], active: usize) -> bool {
    if !editable_graph(points) || active >= points.len() {
        return false;
    }
    let anchor = (active + 1) / 3 * 3;
    let (x, y) = (points[anchor].point.x, points[anchor].point.y);
    if anchor > 0 {
        points[anchor - 1].point.x = x + (points[anchor - 3].point.x - x) / 3.0;
        points[anchor - 1].point.y = y;
    }
    if anchor + 3 < points.len() {
        points[anchor + 1].point.x = x + (points[anchor + 3].point.x - x) / 3.0;
        points[anchor + 1].point.y = y;
    }
    true
}

/// Split at the playhead or, at an existing point, in the widest piece.
pub fn add(points: &mut Vec<GraphPoint>, progress: f64) -> Option<usize> {
    if !editable_graph(points) {
        return None;
    }
    let mut widest = 0.0;
    let mut pick = 0.5;
    for pair in points.windows(4).step_by(3) {
        let (a, b) = (pair[0].point.x, pair[3].point.x);
        if a + 0.04 < progress && progress < b - 0.04 {
            pick = progress;
            break;
        }
        if b - a > widest {
            widest = b - a;
            pick = (a + b) * 0.5;
        }
    }
    split(points, pick)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_model::graph_ease;

    #[test]
    fn the_add_and_smooth_buttons_expose_handles_even_on_collapsed_presets() {
        let mut points = straight();
        points[2].point = points[3].point.clone();
        assert!(smooth(&mut points, 2));
        assert!(points[2].point.x < 1.0);
        let i = add(&mut points, 0.0).unwrap();
        assert_eq!(i, 3);
        assert!(smooth(&mut points, i));
        assert_eq!(points[2].point.y, points[4].point.y);
        assert!(points[2].point.x < points[3].point.x && points[3].point.x < points[4].point.x);
        assert!(add(&mut points, 0.5).is_some());
        assert!(editable_graph(&points));
    }

    #[test]
    fn splitting_a_curve_preserves_every_sample_and_only_inner_anchors_move() {
        let mut points = straight();
        assert!(move_point(&mut points, 1, 0.8, 1.2));
        assert!(move_point(&mut points, 2, 0.2, -0.3));
        let original = points.clone();
        assert_eq!(split(&mut points, 0.41), Some(3));
        for i in 0..=100 {
            let x = f64::from(i) / 100.0;
            assert!(
                (graph_ease(&points, x).unwrap() - graph_ease(&original, x).unwrap()).abs() < 1e-10
            );
        }
        assert!(!move_point(&mut points, 0, 0.2, 0.5));
        assert!(!move_point(&mut points, 3, 1.0, 0.5));
        assert!(move_point(&mut points, 3, 0.6, 0.7));
        assert!(editable_graph(&points));
        for x in [0.01, 0.99] {
            assert!(move_point(&mut points, 3, x, 0.7));
            assert!(editable_graph(&points));
        }
        assert!(!remove(&mut points, 6));
        assert!(remove(&mut points, 3));
        assert_eq!(points.len(), 4);
        assert!(editable_graph(&points));
    }
}
