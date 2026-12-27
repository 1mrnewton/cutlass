use cutlass_model::{
    Draft, MaterialRef, MaterialTransition, Micros, Segment, SegmentId, TimeRange,
    beat_timeline_time, blend_window, clip_mark_time, referenced_time_marks, segment_beats,
    segment_time_mark, time_mark_items, user_beats,
};

/// What a drag lined up with. The time is on the timeline, in microseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapKind {
    Playhead,
    SegmentEdge,
    Keyframe,
    Marker,
    Beat,
    TransitionMiddle,
    /// The start of the timeline, or its stored duration.
    TimelineEnd,
}

/// A snap reports a time. It does not move a segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapTarget {
    pub time: Micros,
    pub kind: SnapKind,
}

/// Where a drag looks for what it lines up with.
///
/// A drag that asks once searches the draft. One that asks on every finger
/// move searches a [`SnapTable`](crate::SnapTable) made when it began. Both
/// give the same answers.
pub trait Snapping {
    /// The nearest snap time within `threshold` microseconds, inclusive. A
    /// negative threshold snaps to nothing.
    fn nearest(&self, time: Micros, playhead: Micros, threshold: Micros) -> Option<SnapTarget>;

    /// Snap a moving clip by whichever edge lands nearer a target, as
    /// [`snap_span`] does.
    fn span(
        &self,
        start: Micros,
        duration: Micros,
        playhead: Micros,
        threshold: Micros,
    ) -> Option<(Micros, Micros)> {
        let head = self
            .nearest(start, playhead, threshold)
            .map(|target| (target.time.0.abs_diff(start.0), target.time, target.time));
        let end = Micros(start.0.saturating_add(duration.0));
        let tail = self.nearest(end, playhead, threshold).and_then(|target| {
            let moved = target.time.0.saturating_sub(duration.0);
            (moved >= 0).then_some((target.time.0.abs_diff(end.0), Micros(moved), target.time))
        });
        match (head, tail) {
            (Some(head), Some(tail)) if tail.0 < head.0 => Some((tail.1, tail.2)),
            (Some(head), _) => Some((head.1, head.2)),
            (None, Some(tail)) => Some((tail.1, tail.2)),
            (None, None) => None,
        }
    }
}

/// Snapping that reads the draft again for every question.
pub(crate) struct DraftSnap<'a> {
    pub(crate) draft: &'a Draft,
    /// The clip being dragged, which is no target of its own.
    pub(crate) ignore: Option<&'a SegmentId>,
}

impl Snapping for DraftSnap<'_> {
    fn nearest(&self, time: Micros, playhead: Micros, threshold: Micros) -> Option<SnapTarget> {
        snap(self.draft, time, playhead, threshold, self.ignore)
    }
}

/// The nearest snap time within `threshold` microseconds, inclusive.
///
/// `ignore` is the segment being dragged. Its edges, keyframes, beats, and
/// transition stay out of the search, because they move with that drag.
/// A negative threshold snaps to nothing.
#[must_use]
pub fn snap(
    draft: &Draft,
    time: Micros,
    playhead: Micros,
    threshold: Micros,
    ignore: Option<&SegmentId>,
) -> Option<SnapTarget> {
    snap_past(draft, time, playhead, threshold, ignore.as_slice())
}

/// [`snap`], with every segment of `ignore` out of the search.
pub(crate) fn snap_past(
    draft: &Draft,
    time: Micros,
    playhead: Micros,
    threshold: Micros,
    ignore: &[&SegmentId],
) -> Option<SnapTarget> {
    let limit = u64::try_from(threshold.0).ok()?;
    let mut best = None;
    consider(&mut best, playhead, SnapKind::Playhead, time.0, limit);
    each_target(draft, ignore, &mut |target, kind| {
        consider(&mut best, target, kind, time.0, limit);
    });
    best.map(Best::target)
}

/// Snap a moving clip by whichever edge lands nearer a target.
///
/// `start` is where the clip would start and `duration` its length. Returns
/// the start after the snap and the time the snapped edge sits on, for the
/// snap line. An end snap that would put the start before zero is left out.
#[must_use]
pub fn snap_span(
    draft: &Draft,
    start: Micros,
    duration: Micros,
    playhead: Micros,
    threshold: Micros,
    ignore: Option<&SegmentId>,
) -> Option<(Micros, Micros)> {
    DraftSnap { draft, ignore }.span(start, duration, playhead, threshold)
}

/// Every time a drag can line up with, apart from the playhead, in no order.
///
/// These are the snap rules, for a search of the draft and for a table alike.
pub(crate) fn each_target(
    draft: &Draft,
    ignore: &[&SegmentId],
    note: &mut impl FnMut(Micros, SnapKind),
) {
    for track in &draft.tracks {
        for segment in &track.segments {
            if ignore.contains(&&segment.id) {
                continue;
            }
            collect_segment(draft, segment, note);
        }
    }
    collect_markers(draft, note);
    note(Micros(0), SnapKind::TimelineEnd);
    note(draft.duration, SnapKind::TimelineEnd);
}

/// The middle of a transition window: `window.start + duration / 2`.
///
/// A duration of zero or less is a hard cut and has no middle. `is_overlap`
/// false places the window on the outgoing side. `is_overlap` true gives
/// that side `duration / 2`, rounded toward zero.
#[must_use]
pub fn transition_middle(cut: Micros, transition: &MaterialTransition) -> Option<Micros> {
    let (start, _) = blend_window(cut, transition.duration, transition.is_overlap)?;
    start.0.checked_add(transition.duration.0 / 2).map(Micros)
}

pub(crate) struct Best {
    time: Micros,
    kind: SnapKind,
    distance: u64,
}

impl Best {
    pub(crate) fn target(self) -> SnapTarget {
        SnapTarget {
            time: self.time,
            kind: self.kind,
        }
    }
}

/// Keep `time` when it is within `limit` of `query` and beats `best`: nearer,
/// then the kind that ranks first, then earlier.
pub(crate) fn consider(
    best: &mut Option<Best>,
    time: Micros,
    kind: SnapKind,
    query: i64,
    limit: u64,
) {
    let distance = time.0.abs_diff(query);
    if distance > limit {
        return;
    }
    let replace = match best {
        None => true,
        Some(current) => {
            distance < current.distance
                || (distance == current.distance && kind.rank() < current.kind.rank())
                || (distance == current.distance
                    && kind.rank() == current.kind.rank()
                    && time.0 < current.time.0)
        }
    };
    if replace {
        *best = Some(Best {
            time,
            kind,
            distance,
        });
    }
}

impl SnapKind {
    pub(crate) fn rank(self) -> u8 {
        match self {
            Self::Playhead => 0,
            Self::SegmentEdge => 1,
            Self::Keyframe => 2,
            Self::Marker => 3,
            Self::Beat => 4,
            Self::TransitionMiddle => 5,
            Self::TimelineEnd => 6,
        }
    }
}

fn collect_segment(draft: &Draft, segment: &Segment, note: &mut impl FnMut(Micros, SnapKind)) {
    if let Some(end) = positive_end(&segment.target) {
        note(segment.target.start, SnapKind::SegmentEdge);
        note(Micros(end), SnapKind::SegmentEdge);
        collect_keyframes(segment, note);
        collect_beats(draft, segment, note);
        collect_clip_marks(draft, segment, note);
        collect_transition(draft, segment, Micros(end), note);
    }
}

fn collect_keyframes(segment: &Segment, note: &mut impl FnMut(Micros, SnapKind)) {
    let duration = segment.target.duration.0;
    for group in &segment.common_keyframes {
        for key in &group.keyframe_list {
            if key.time_offset.0 < 0 || key.time_offset.0 >= duration {
                continue;
            }
            if let Some(time) = segment.target.start.0.checked_add(key.time_offset.0) {
                note(Micros(time), SnapKind::Keyframe);
            }
        }
    }
}

fn collect_beats(draft: &Draft, segment: &Segment, note: &mut impl FnMut(Micros, SnapKind)) {
    let Some(raw) = segment_beats(&draft.materials, segment) else {
        return;
    };
    for beat in user_beats(raw) {
        if let Some(time) = beat_timeline_time(segment, beat) {
            note(time, SnapKind::Beat);
        }
    }
}

fn collect_transition(
    draft: &Draft,
    segment: &Segment,
    cut: Micros,
    note: &mut impl FnMut(Micros, SnapKind),
) {
    for id in &segment.extra_material_refs {
        let Some(MaterialRef::Transition(transition)) = draft.materials.get(id.as_str()) else {
            continue;
        };
        if let Some(middle) = transition_middle(cut, transition) {
            note(middle, SnapKind::TransitionMiddle);
        }
    }
}

fn collect_clip_marks(draft: &Draft, segment: &Segment, note: &mut impl FnMut(Micros, SnapKind)) {
    let Some(raw) = segment_time_mark(&draft.materials, segment) else {
        return;
    };
    for item in time_mark_items(raw) {
        if let Some(time) = clip_mark_time(segment, &item) {
            note(time, SnapKind::Marker);
        }
    }
}

fn collect_markers(draft: &Draft, note: &mut impl FnMut(Micros, SnapKind)) {
    let mut note = |time: Micros| note(time, SnapKind::Marker);
    let owned = referenced_time_marks(&draft.materials, &draft.tracks);
    for material in &draft.materials.time_marks {
        if owned.iter().any(|id| id == &material.id) {
            continue;
        }
        for item in time_mark_items(material) {
            note(item.start);
        }
    }
    let Some(root) = draft.rest.get("time_marks") else {
        return;
    };
    if let Some(items) = root.as_array() {
        for item in items {
            if item.get("mark_items").is_some() {
                mark_items(item.get("mark_items"), &mut note);
            } else {
                one_mark(item, &mut note);
            }
        }
        return;
    }
    if root.as_object().is_some() {
        mark_items(root.get("mark_items"), &mut note);
    }
}

fn mark_items(value: Option<&serde_json::Value>, note: &mut impl FnMut(Micros)) {
    let Some(items) = value.and_then(serde_json::Value::as_array) else {
        return;
    };
    for item in items {
        one_mark(item, note);
    }
}

fn one_mark(item: &serde_json::Value, note: &mut impl FnMut(Micros)) {
    let Some(start) = item
        .get("time_range")
        .and_then(|range| range.get("start"))
        .and_then(serde_json::Value::as_i64)
    else {
        return;
    };
    note(Micros(start));
}

fn positive_end(range: &TimeRange) -> Option<i64> {
    if range.duration.0 <= 0 {
        return None;
    }
    range.start.0.checked_add(range.duration.0)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        CommonKeyframe, CommonKeyframeGroup, Draft, MaterialId, MaterialTransition, RawMaterial,
        Segment, SegmentId, TimeRange, TrackId,
    };

    use super::*;

    fn segment(id: &str, start: i64, duration: i64) -> Segment {
        Segment::new(id, "media", TimeRange::new(start, duration))
    }

    fn main_with(segment: Segment) -> Draft {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.duration = segment.target.end();
        draft.tracks[0].segments.push(segment);
        draft
    }

    #[test]
    fn snap_reports_an_edge_and_leaves_the_segment() {
        let draft = main_with(segment("clip", 0, 1_000_000));
        let before = draft.clone();
        let target = snap(
            &draft,
            Micros(1_100_000),
            Micros(9_000_000),
            Micros(200_000),
            None,
        )
        .unwrap();
        assert_eq!(draft, before);
        assert_eq!(target.time, Micros(1_000_000));
        assert_eq!(target.kind, SnapKind::SegmentEdge);
        assert_eq!(draft.tracks[0].segments[0].target.start, Micros(0));
    }

    #[test]
    fn a_time_past_the_threshold_does_not_snap() {
        let draft = main_with(segment("clip", 0, 1_000_000));
        assert!(
            snap(
                &draft,
                Micros(1_500_000),
                Micros(9_000_000),
                Micros(100),
                None,
            )
            .is_none()
        );
        assert!(snap(&draft, Micros(1_000_000), Micros(0), Micros(-1), None,).is_none());
    }

    #[test]
    fn the_playhead_wins_a_tie_with_an_edge() {
        let draft = main_with(segment("clip", 0, 1_000));
        let target = snap(&draft, Micros(1_000), Micros(1_000), Micros(0), None).unwrap();
        assert_eq!(target.kind, SnapKind::Playhead);
        assert_eq!(target.time, Micros(1_000));
    }

    #[test]
    fn an_equal_distance_picks_the_earlier_edge() {
        let draft = main_with(segment("clip", 0, 1_000));
        let target = snap(&draft, Micros(500), Micros(9_000), Micros(500), None).unwrap();
        assert_eq!(target.time, Micros(0));
        assert_eq!(target.kind, SnapKind::SegmentEdge);
    }

    #[test]
    fn the_dragged_segment_is_not_a_target() {
        let mut draft = main_with(segment("kept", 0, 1_000_000));
        draft.tracks[0]
            .segments
            .push(segment("dragged", 3_000_000, 1_000_000));
        draft.duration = Micros(4_000_000);
        let target = snap(
            &draft,
            Micros(1_100_000),
            Micros(9_000_000),
            Micros(200_000),
            Some(&SegmentId::new("dragged")),
        )
        .unwrap();
        assert_eq!(target.time, Micros(1_000_000));
        assert_eq!(target.kind, SnapKind::SegmentEdge);
    }

    #[test]
    fn the_middle_of_a_transition_follows_the_window() {
        let mut on_outgoing = MaterialTransition {
            duration: Micros(1_001),
            ..MaterialTransition::default()
        };
        assert_eq!(
            transition_middle(Micros(5_000), &on_outgoing),
            Some(Micros(4_499))
        );
        on_outgoing.is_overlap = true;
        assert_eq!(
            transition_middle(Micros(5_000), &on_outgoing),
            Some(Micros(5_000))
        );
        on_outgoing.duration = Micros(0);
        assert!(transition_middle(Micros(5_000), &on_outgoing).is_none());
        on_outgoing.duration = Micros(-4);
        assert!(transition_middle(Micros(5_000), &on_outgoing).is_none());

        let transition = MaterialTransition {
            id: MaterialId::new("blend"),
            duration: Micros(1_000),
            ..MaterialTransition::default()
        };
        let mut clip = segment("out", 0, 10_000);
        clip.extra_material_refs.push(transition.id.clone());
        let mut draft = main_with(clip);
        draft.materials.transitions.push(transition);
        let target = snap(&draft, Micros(9_500), Micros(0), Micros(0), None).unwrap();
        assert_eq!(target.time, Micros(9_500));
        assert_eq!(target.kind, SnapKind::TransitionMiddle);
        assert_eq!(draft.tracks[0].segments[0].target.end(), Micros(10_000));
    }

    #[test]
    fn a_keyframe_a_marker_and_a_beat_are_targets() {
        let mut clip = segment("clip", 1_000_000, 1_000_000);
        clip.source_range = Some(TimeRange::new(0, 1_000_000));
        clip.common_keyframes.push(CommonKeyframeGroup {
            keyframe_list: vec![CommonKeyframe {
                time_offset: Micros(400_000),
                ..CommonKeyframe::default()
            }],
            ..CommonKeyframeGroup::default()
        });
        clip.extra_material_refs.push(MaterialId::new("beat"));
        let mut draft = main_with(clip);
        draft.materials.beats.push(RawMaterial {
            id: MaterialId::new("beat"),
            kind: "beats".to_owned(),
            fields: serde_json::from_str(r#"{"user_beats":[200000]}"#).unwrap(),
        });
        draft.materials.time_marks.push(RawMaterial {
            id: MaterialId::new("marks"),
            kind: "time_mark".to_owned(),
            fields: serde_json::from_str(
                r##"{"mark_items":[{"time_range":{"start":250000,"duration":10},"color":"#ffffff","title":"note"}]}"##,
            )
            .unwrap(),
        });

        let key = snap(&draft, Micros(1_400_100), Micros(0), Micros(200), None).unwrap();
        assert_eq!(key.time, Micros(1_400_000));
        assert_eq!(key.kind, SnapKind::Keyframe);

        let mark = snap(&draft, Micros(250_050), Micros(0), Micros(100), None).unwrap();
        assert_eq!(mark.time, Micros(250_000));
        assert_eq!(mark.kind, SnapKind::Marker);

        let beat = snap(&draft, Micros(1_200_000), Micros(0), Micros(0), None).unwrap();
        assert_eq!(beat.time, Micros(1_200_000));
        assert_eq!(beat.kind, SnapKind::Beat);
    }

    #[test]
    fn a_clip_marker_snaps_from_the_clip_start() {
        use cutlass_model::{TimeMarkItem, new_time_mark};

        let mark = new_time_mark(
            MaterialId::new("marks"),
            TimeMarkItem::point(Micros(250_000), "#ffffff"),
        );
        let mut clip = segment("clip", 1_000_000, 1_000_000);
        clip.extra_material_refs.push(mark.id.clone());
        let mut draft = main_with(clip);
        draft.materials.time_marks.push(mark);
        let hit = snap(&draft, Micros(1_250_000), Micros(0), Micros(0), None).unwrap();
        assert_eq!(hit.time, Micros(1_250_000));
        assert_eq!(hit.kind, SnapKind::Marker);
        assert!(snap(&draft, Micros(250_000), Micros(0), Micros(0), None).is_none());
        assert!(
            snap(
                &draft,
                Micros(1_250_000),
                Micros(0),
                Micros(0),
                Some(&SegmentId::new("clip")),
            )
            .is_none()
        );
    }

    #[test]
    fn a_beat_at_double_speed_uses_half_the_source_offset() {
        let mut clip = segment("clip", 1_000_000, 500_000);
        clip.speed = 2.0;
        clip.source_range = Some(TimeRange::new(0, 1_000_000));
        clip.extra_material_refs.push(MaterialId::new("beat"));
        let mut draft = main_with(clip);
        draft.materials.beats.push(RawMaterial {
            id: MaterialId::new("beat"),
            kind: "beats".to_owned(),
            fields: serde_json::from_str(r#"{"user_beats":200000}"#).unwrap(),
        });
        let beat = snap(&draft, Micros(1_100_000), Micros(0), Micros(0), None).unwrap();
        assert_eq!(beat.time, Micros(1_100_000));
        assert_eq!(beat.kind, SnapKind::Beat);
    }

    #[test]
    fn a_moving_clip_snaps_by_its_nearer_edge() {
        let mut draft = Draft::empty("D");
        draft.duration = Micros(10_000_000);
        // The end, at 2.95 s, is 50 ms from the playhead at 3 s; the start is far from all.
        let (start, line) = snap_span(
            &draft,
            Micros(1_950_000),
            Micros(1_000_000),
            Micros(3_000_000),
            Micros(100_000),
            None,
        )
        .unwrap();
        assert_eq!((start, line), (Micros(2_000_000), Micros(3_000_000)));
        // With both edges in reach the nearer wins: the start is 20 ms from zero.
        let (start, line) = snap_span(
            &draft,
            Micros(20_000),
            Micros(2_950_000),
            Micros(3_000_000),
            Micros(100_000),
            None,
        )
        .unwrap();
        assert_eq!((start, line), (Micros(0), Micros(0)));
    }

    #[test]
    fn the_timeline_end_is_a_target() {
        let mut draft = Draft::empty("D");
        draft.duration = Micros(5_000_000);
        let target = snap(&draft, Micros(4_900_000), Micros(0), Micros(200_000), None).unwrap();
        assert_eq!(target.time, Micros(5_000_000));
        assert_eq!(target.kind, SnapKind::TimelineEnd);
    }

    #[test]
    fn the_last_segment_edge_is_still_found() {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        for index in 0..64 {
            draft.tracks[0]
                .segments
                .push(segment(&format!("s-{index}"), index * 20, 10));
        }
        let target = snap(&draft, Micros(1_270), Micros(0), Micros(0), None).unwrap();
        assert_eq!(target.time, Micros(1_270));
        assert_eq!(target.kind, SnapKind::SegmentEdge);
    }
}
