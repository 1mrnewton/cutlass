//! What a drag can line up with, collected once.
//!
//! Finding the targets reads every clip and looks up its materials, which is
//! too slow to repeat on every finger move of a large project. They do not
//! change while a clip is held, so a table keeps them in time order.

use cutlass_model::{Draft, Micros, SegmentId};

use crate::snap::{Best, SnapKind, SnapTarget, Snapping, consider, each_target};

/// The snap targets of a draft as it was when the table was made. The
/// playhead is not in it, because it can move during the drag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapTable {
    /// In time order, one for each time: the kind that ranks first there.
    targets: Vec<SnapTarget>,
}

impl SnapTable {
    /// The targets of `draft`, without those of the dragged clip `ignore`.
    #[must_use]
    pub fn new(draft: &Draft, ignore: Option<&SegmentId>) -> Self {
        let mut targets = Vec::new();
        each_target(draft, ignore.as_slice(), &mut |time, kind| {
            targets.push(SnapTarget { time, kind });
        });
        Self::sorted(targets)
    }

    /// Only clip starts and ends, for dragging the playhead along a ruler.
    #[must_use]
    pub fn clip_edges(times: impl IntoIterator<Item = Micros>) -> Self {
        Self::sorted(
            times
                .into_iter()
                .map(|time| SnapTarget {
                    time,
                    kind: SnapKind::SegmentEdge,
                })
                .collect(),
        )
    }

    fn sorted(mut targets: Vec<SnapTarget>) -> Self {
        targets.sort_unstable_by_key(|target| (target.time, target.kind.rank()));
        targets.dedup_by_key(|target| target.time);
        Self { targets }
    }

    /// A playhead drag must never snap back to its own previous position.
    #[must_use]
    pub fn nearest_fixed(&self, time: Micros, threshold: Micros) -> Option<SnapTarget> {
        let limit = u64::try_from(threshold.0).ok()?;
        let mut best = None;
        let after = self.targets.partition_point(|target| target.time < time);
        let before = after.checked_sub(1);
        for index in before.into_iter().chain([after]) {
            if let Some(target) = self.targets.get(index) {
                consider(&mut best, target.time, target.kind, time.0, limit);
            }
        }
        best.map(Best::target)
    }
}

impl Snapping for SnapTable {
    fn nearest(&self, time: Micros, playhead: Micros, threshold: Micros) -> Option<SnapTarget> {
        let limit = u64::try_from(threshold.0).ok()?;
        let mut best = None;
        consider(&mut best, playhead, SnapKind::Playhead, time.0, limit);
        if let Some(target) = self.nearest_fixed(time, threshold) {
            consider(&mut best, target.time, target.kind, time.0, limit);
        }
        best.map(Best::target)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use cutlass_model::{
        CommonKeyframe, CommonKeyframeGroup, MaterialId, MaterialTransition, RawMaterial, Segment,
        TimeMarkItem, TimeRange, Track, TrackType, new_time_mark,
    };

    use super::*;
    use crate::snap::{snap, snap_span};

    #[test]
    fn the_ruler_uses_the_closest_cut_and_breaks_ties_earlier() {
        let edges = SnapTable::clip_edges([Micros(30), Micros(10), Micros(30)]);
        let at = |x, limit| {
            edges
                .nearest_fixed(Micros(x), Micros(limit))
                .map(|t| t.time)
        };
        assert_eq!(at(20, 10), Some(Micros(10)));
        assert_eq!(at(21, 10), Some(Micros(30)));
        assert_eq!(at(20, 9), None);
        assert_eq!(at(10, -1), None);
        assert_eq!(at(31, 1), Some(Micros(30)));
    }

    /// The same numbers on every run (SplitMix64).
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut mixed = self.0;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            mixed ^ (mixed >> 31)
        }

        /// From `low` up to and with `high`.
        fn between(&mut self, low: i64, high: i64) -> i64 {
            low + i64::try_from(self.roll() % u64::try_from(high - low + 1).unwrap()).unwrap()
        }

        fn once_in(&mut self, times: i64) -> bool {
            self.between(1, times) == 1
        }
    }

    /// The times are small, so many targets meet and many sit as far on one
    /// side of a question as on the other.
    fn clip(draft: &mut Draft, dice: &mut Dice, name: &str) -> Segment {
        // One in ten has no length, which gives no target.
        let duration = if dice.once_in(10) {
            0
        } else {
            dice.between(1, 40)
        };
        let mut clip = Segment::new(
            name,
            "media",
            TimeRange::new(dice.between(-5, 160), duration),
        );
        clip.source_range = Some(TimeRange::new(dice.between(0, 5), 40));
        clip.reverse = dice.once_in(4);
        if dice.once_in(4) {
            clip.speed = 2.0;
        }
        if dice.once_in(2) {
            clip.common_keyframes.push(CommonKeyframeGroup {
                keyframe_list: (0..3)
                    .map(|_| CommonKeyframe {
                        time_offset: Micros(dice.between(-3, 45)),
                        ..CommonKeyframe::default()
                    })
                    .collect(),
                ..CommonKeyframeGroup::default()
            });
        }
        if dice.once_in(2) {
            let id = MaterialId::new(format!("{name}-beats"));
            let beats = [dice.between(-2, 45), dice.between(-2, 45)];
            draft.materials.beats.push(RawMaterial {
                id: id.clone(),
                kind: "beats".to_owned(),
                fields: serde_json::from_str(&format!(r#"{{"user_beats":{beats:?}}}"#)).unwrap(),
            });
            clip.extra_material_refs.push(id);
        }
        if dice.once_in(2) {
            let mark = new_time_mark(
                MaterialId::new(format!("{name}-marks")),
                TimeMarkItem::point(Micros(dice.between(-2, 45)), "#ffffff"),
            );
            clip.extra_material_refs.push(mark.id.clone());
            draft.materials.time_marks.push(mark);
        }
        if dice.once_in(2) {
            let id = MaterialId::new(format!("{name}-blend"));
            draft.materials.transitions.push(MaterialTransition {
                id: id.clone(),
                duration: Micros(dice.between(-1, 20)),
                is_overlap: dice.once_in(2),
                ..MaterialTransition::default()
            });
            clip.extra_material_refs.push(id);
        }
        clip
    }

    fn random_draft(dice: &mut Dice) -> Draft {
        let mut draft = Draft::empty("D");
        draft.duration = Micros(dice.between(0, 220));
        for index in 0..dice.between(0, 3) {
            let mut track = Track::main(format!("more-{index}"));
            track.kind = TrackType::Audio;
            draft.tracks.push(track);
        }
        for row in 0..draft.tracks.len() {
            for index in 0..dice.between(0, 4) {
                let clip = clip(&mut draft, dice, &format!("{row}-{index}"));
                draft.tracks[row].segments.push(clip);
            }
        }
        // Marks on the timeline, in both places a project keeps them.
        for index in 0..dice.between(0, 2) {
            draft.materials.time_marks.push(new_time_mark(
                MaterialId::new(format!("ruler-{index}")),
                TimeMarkItem::point(Micros(dice.between(-5, 220)), "#ffffff"),
            ));
        }
        if dice.once_in(2) {
            let start = dice.between(-5, 220);
            draft.rest.insert(
                "time_marks".to_owned(),
                serde_json::from_str(&format!(
                    r#"{{"mark_items":[{{"time_range":{{"start":{start},"duration":0}}}}]}}"#
                ))
                .unwrap(),
            );
        }
        draft
    }

    #[test]
    fn a_table_answers_as_a_search_of_the_draft_does() {
        let mut dice = Dice(22);
        let mut kinds = BTreeSet::new();
        let (mut ties, mut misses) = (0, 0);
        for _ in 0..120 {
            let draft = random_draft(&mut dice);
            let clips: Vec<SegmentId> = draft
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .map(|segment| segment.id.clone())
                .collect();
            let gone = SegmentId::new("gone");
            for ignore in [None, Some(&gone)]
                .into_iter()
                .chain(clips.iter().map(Some))
            {
                let table = SnapTable::new(&draft, ignore);
                for _ in 0..40 {
                    let time = Micros(dice.between(-20, 240));
                    let playhead = Micros(dice.between(-5, 240));
                    let duration = Micros(dice.between(0, 60));
                    let threshold =
                        Micros([-1, 0, 1, 4, 30, i64::MAX][dice.between(0, 5) as usize]);
                    let found = snap(&draft, time, playhead, threshold, ignore);
                    assert_eq!(
                        table.nearest(time, playhead, threshold),
                        found,
                        "{time:?} {playhead:?} {threshold:?} {ignore:?}"
                    );
                    assert_eq!(
                        table.span(time, duration, playhead, threshold),
                        snap_span(&draft, time, duration, playhead, threshold, ignore),
                        "{time:?} {duration:?} {playhead:?} {threshold:?} {ignore:?}"
                    );
                    let Some(found) = found else {
                        misses += 1;
                        continue;
                    };
                    kinds.insert(found.kind.rank());
                    // The same distance on the other side.
                    let other = Micros(2 * time.0 - found.time.0);
                    if other != found.time
                        && table.targets.iter().any(|target| target.time == other)
                    {
                        ties += 1;
                    }
                }
            }
        }
        // The questions met every kind of target, ties and empty reaches.
        assert_eq!(kinds.len(), 7, "{kinds:?}");
        assert!(ties > 100, "{ties}");
        assert!(misses > 100, "{misses}");
    }

    #[test]
    fn a_tie_goes_to_the_kind_that_ranks_first_and_then_to_the_earlier_time() {
        let mut draft = Draft::empty("D");
        draft.duration = Micros(200);
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(100, 100)));
        let table = SnapTable::new(&draft, None);
        let at = |time, playhead| table.nearest(Micros(time), Micros(playhead), Micros(50));
        // The clip's start and end are as near.
        assert_eq!(
            at(150, 900),
            Some(SnapTarget {
                time: Micros(100),
                kind: SnapKind::SegmentEdge
            })
        );
        // Zero is as near as the clip's start, and ranks after it.
        assert_eq!(at(50, 900).map(|found| found.time), Some(Micros(100)));
        // The end of the clip and of the timeline are one time.
        assert_eq!(
            at(200, 900).map(|found| found.kind),
            Some(SnapKind::SegmentEdge)
        );
        assert_eq!(
            at(200, 200).map(|found| found.kind),
            Some(SnapKind::Playhead)
        );
    }

    #[test]
    fn times_at_the_ends_of_the_number_range_are_answered() {
        let mut draft = Draft::empty("D");
        draft.duration = Micros(i64::MAX);
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(i64::MIN, 10)));
        let table = SnapTable::new(&draft, None);
        for time in [i64::MIN, -1, 0, 1, i64::MAX] {
            for playhead in [i64::MIN, 0, i64::MAX] {
                for threshold in [-1, 0, i64::MAX] {
                    let (time, playhead, threshold) =
                        (Micros(time), Micros(playhead), Micros(threshold));
                    assert_eq!(
                        table.nearest(time, playhead, threshold),
                        snap(&draft, time, playhead, threshold, None)
                    );
                    assert_eq!(
                        table.span(time, Micros(i64::MAX), playhead, threshold),
                        snap_span(&draft, time, Micros(i64::MAX), playhead, threshold, None)
                    );
                }
            }
        }
    }
}
