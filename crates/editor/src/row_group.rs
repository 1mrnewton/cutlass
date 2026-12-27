//! Rows by kind on a phone.
//!
//! With nothing in focus a phone draws main and one row for each kind,
//! the clips of every row of that kind on one line. With a kind in focus
//! it draws main and that kind's own rows, and each other kind as a thin
//! line by main ([`kind_lines`]). Focus follows the selection: a clip
//! brings its kind into focus, a main clip keeps the focus there was, and
//! no selection clears it. Focus is a view of the draft, not part of it,
//! so it is never an undo step.
//!
//! Main is always the first row, pinned under the ruler; only those lines
//! are drawn above it. The other rows follow it by kind: overlays, audio,
//! text and stickers, effects, then any row no group takes, each kind in
//! lane order.

use cutlass_model::{TrackAttribute, TrackType};

/// The kinds of row a phone groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowGroup {
    /// Video rows other than main.
    Overlays,
    Audio,
    TextAndStickers,
    /// Effects, filters, adjustments and cameras.
    Effects,
}

impl RowGroup {
    const fn slot(self) -> usize {
        match self {
            Self::Overlays => 0,
            Self::Audio => 1,
            Self::TextAndStickers => 2,
            Self::Effects => 3,
        }
    }
}

/// The group of a row of `kind`; `None` for main and for a kind no group
/// takes, which keeps a row of its own.
#[must_use]
pub fn row_group(kind: &TrackType, main: bool) -> Option<RowGroup> {
    if main {
        return None;
    }
    Some(match kind {
        TrackType::Video | TrackType::Mixed => RowGroup::Overlays,
        TrackType::Audio | TrackType::TextToVideoTextAudio => RowGroup::Audio,
        TrackType::Text | TrackType::Sticker | TrackType::TextToVideoText => {
            RowGroup::TextAndStickers
        }
        TrackType::Effect
        | TrackType::Filter
        | TrackType::Adjust
        | TrackType::PluginEffect
        | TrackType::Camera => RowGroup::Effects,
        TrackType::None | TrackType::Composition | TrackType::Adcube | TrackType::Other(_) => {
            return None;
        }
    })
}

/// The attribute bits that turn a row of `group` off from its icon: audio
/// is muted; overlays are hidden and muted, as their clips carry sound;
/// text, stickers and effects are hidden. None for main, which has its own
/// sound switch, and for a row no group takes, which has no icon.
#[must_use]
pub fn off_bits(group: Option<RowGroup>) -> &'static [i32] {
    match group {
        Some(RowGroup::Audio) => &[TrackAttribute::MUTE],
        Some(RowGroup::Overlays) => &[TrackAttribute::HIDE, TrackAttribute::MUTE],
        Some(RowGroup::TextAndStickers | RowGroup::Effects) => &[TrackAttribute::HIDE],
        None => &[],
    }
}

/// Whether a row of `group` with `attribute` is off: every bit that turns
/// it off is set.
#[must_use]
pub fn row_off(group: Option<RowGroup>, attribute: TrackAttribute) -> bool {
    let bits = off_bits(group);
    !bits.is_empty() && bits.iter().all(|bit| attribute.contains(*bit))
}

/// A row as a phone draws it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupedRow {
    /// The lanes it draws, by their index in the lane list, top first.
    pub lanes: Vec<usize>,
    /// The group it stands for; `None` for main and a row no group takes.
    pub group: Option<RowGroup>,
    /// More than one lane drawn on one line. A clip on it moves in time
    /// only, on its own lane.
    pub summary: bool,
}

/// What a phone draws for `lanes`, each its group and whether it is main,
/// top first, with `focus` in focus.
///
/// A focus no lane holds draws as no focus. With a focus, main and that
/// group's lanes are drawn, each on its own row. Without one, main and each
/// row no group takes have a row of their own, and each group is one row.
/// Main comes first and the rest by kind ([`row_rank`]), each kind in lane
/// order.
#[must_use]
pub fn grouped_rows(
    lanes: &[(Option<RowGroup>, bool)],
    focus: Option<RowGroup>,
) -> Vec<GroupedRow> {
    let mut rows = rows_in_lane_order(lanes, focus);
    // A stable sort, so each kind keeps its lanes' order.
    rows.sort_by_key(|row| {
        row.lanes
            .first()
            .and_then(|first| lanes.get(*first))
            .map_or(usize::MAX, |(group, main)| row_rank(*group, *main))
    });
    rows
}

/// Where a row of `group` comes among the rows a phone draws: main first,
/// then overlays, audio, text and stickers and effects, then rows no group
/// takes.
#[must_use]
pub const fn row_rank(group: Option<RowGroup>, main: bool) -> usize {
    match (main, group) {
        (true, _) => 0,
        (false, Some(group)) => 1 + group.slot(),
        (false, None) => 5,
    }
}

fn rows_in_lane_order(
    lanes: &[(Option<RowGroup>, bool)],
    focus: Option<RowGroup>,
) -> Vec<GroupedRow> {
    let focus = focus.filter(|group| lanes.iter().any(|(own, _)| *own == Some(*group)));
    if let Some(group) = focus {
        return lanes
            .iter()
            .enumerate()
            .filter(|(_, (own, main))| *main || *own == Some(group))
            .map(|(index, (own, _))| GroupedRow {
                lanes: vec![index],
                group: *own,
                summary: false,
            })
            .collect();
    }
    let mut members: [Vec<usize>; 4] = Default::default();
    for (index, (own, _)) in lanes.iter().enumerate() {
        if let Some(group) = own {
            members[group.slot()].push(index);
        }
    }
    let mut rows = Vec::new();
    for (index, (own, _)) in lanes.iter().enumerate() {
        match own {
            None => rows.push(GroupedRow {
                lanes: vec![index],
                group: None,
                summary: false,
            }),
            Some(group) if members[group.slot()].first() == Some(&index) => {
                let lanes = std::mem::take(&mut members[group.slot()]);
                rows.push(GroupedRow {
                    summary: lanes.len() > 1,
                    lanes,
                    group: Some(*group),
                });
            }
            Some(_) => {}
        }
    }
    rows
}

/// A clip on a row of several lanes: its lane's place on that row, 0 the
/// top, and the time it covers, `start` to `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackClip {
    pub lane: usize,
    pub start: i64,
    pub end: i64,
}

/// How a row of several lanes draws `clips`: their indices, bottom first,
/// each with whether it is stacked.
///
/// A clip that starts later is drawn over one that starts earlier; of two
/// that start together, the lower lane's is drawn over, as the reference
/// editor draws them. A clip is stacked when one drawn before it has the
/// same start and the same end: the row shows the edge of a card behind
/// it. A clip only partly over another, or over a shorter or longer one,
/// is not stacked, as in the reference editor, even when it hides the
/// other completely.
#[must_use]
pub fn stack_clips(clips: &[StackClip]) -> Vec<(usize, bool)> {
    let mut order: Vec<usize> = (0..clips.len()).collect();
    order.sort_by_key(|&index| {
        let clip = clips[index];
        (clip.start, clip.lane)
    });
    order
        .iter()
        .enumerate()
        .map(|(place, &index)| {
            let clip = clips[index];
            // Those that start together are side by side, so a long row is
            // not looked through again for each of its clips.
            let stacked = order[..place]
                .iter()
                .rev()
                .map(|&below| clips[below])
                .take_while(|under| under.start == clip.start)
                .any(|under| under.end == clip.end);
            (index, stacked)
        })
        .collect()
}

/// The focus once the selection is the clip on `selected`, given as its
/// lane's group and whether that lane is main, after `previous`.
///
/// Nothing selected clears it, a main clip keeps it, and any other clip
/// brings its own group into focus.
#[must_use]
pub fn focus_after_select(
    previous: Option<RowGroup>,
    selected: Option<(Option<RowGroup>, bool)>,
) -> Option<RowGroup> {
    match selected {
        None => None,
        Some((_, true)) => previous,
        Some((group, false)) => group,
    }
}

/// A kind drawn as a thin line by main while another kind is in focus,
/// so every kind stays in sight, as in the reference editor: the kinds
/// seen in the picture above main, audio below it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KindLine {
    pub group: RowGroup,
    /// Drawn above main; audio is drawn below it.
    pub above: bool,
    /// The lanes whose clips it marks, in lane order.
    pub lanes: Vec<usize>,
}

/// The kinds drawn as lines for `lanes`, each its group and whether it is
/// main, with `focus` in focus: every group with a lane but the one in
/// focus. None without a focus, or with one no lane holds, as every kind
/// then has its own row. The lines above main come first, top first, in
/// the order of the rows they stand for, then audio's below it.
#[must_use]
pub fn kind_lines(lanes: &[(Option<RowGroup>, bool)], focus: Option<RowGroup>) -> Vec<KindLine> {
    let Some(focus) = focus.filter(|group| lanes.iter().any(|(own, _)| *own == Some(*group)))
    else {
        return Vec::new();
    };
    [
        RowGroup::Overlays,
        RowGroup::TextAndStickers,
        RowGroup::Effects,
        RowGroup::Audio,
    ]
    .into_iter()
    .filter(|group| *group != focus)
    .filter_map(|group| {
        let members: Vec<usize> = lanes
            .iter()
            .enumerate()
            .filter(|(_, (own, main))| !main && *own == Some(group))
            .map(|(index, _)| index)
            .collect();
        (!members.is_empty()).then_some(KindLine {
            group,
            above: group != RowGroup::Audio,
            lanes: members,
        })
    })
    .collect()
}

/// `spans`, each a start and an end, as the fewest spans covering the
/// same time, in time order: ones that overlap or touch become one, and
/// empty ones are left out.
#[must_use]
pub fn merge_spans(spans: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut sorted: Vec<(i64, i64)> = spans
        .iter()
        .copied()
        .filter(|(start, end)| end > start)
        .collect();
    sorted.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::with_capacity(sorted.len());
    for (start, end) in sorted {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(lane: usize, start: i64, end: i64) -> StackClip {
        StackClip { lane, start, end }
    }

    #[test]
    fn a_clip_over_one_of_the_same_span_is_stacked() {
        // The reference layout: kga on the bottom lane runs under kkk and
        // hi, which start together on the two lanes above.
        let clips = [clip(0, 240, 530), clip(1, 240, 530), clip(2, 130, 380)];
        assert_eq!(
            stack_clips(&clips),
            [(2, false), (0, false), (1, true)],
            "kga first, then hi over part of it, and kkk from the lower lane on top"
        );
    }

    #[test]
    fn clips_that_only_touch_are_not_stacked() {
        let clips = [clip(0, 0, 100), clip(1, 100, 200), clip(0, 300, 400)];
        assert_eq!(stack_clips(&clips), [(0, false), (1, false), (2, false)]);
    }

    #[test]
    fn a_clip_hiding_a_shorter_or_longer_one_is_not_stacked() {
        // Each as tried in the reference editor: no edge.
        for under in [(0, 50), (0, 150), (50, 100)] {
            let clips = [clip(0, under.0, under.1), clip(1, 0, 100)];
            let drawn = stack_clips(&clips);
            assert!(
                drawn.iter().all(|(_, stacked)| !stacked),
                "{under:?}: {drawn:?}"
            );
        }
    }

    #[test]
    fn a_clip_is_stacked_over_any_below_that_starts_with_it() {
        // Not only over the one just below it.
        let clips = [clip(0, 0, 50), clip(1, 0, 90), clip(2, 0, 50)];
        assert_eq!(stack_clips(&clips), [(0, false), (1, false), (2, true)]);
    }

    /// Looking through every clip below each one takes over a minute here.
    #[test]
    fn a_long_row_is_stacked_in_one_pass() {
        let clips: Vec<StackClip> = (0..200_000).map(|at| clip(0, at, at + 1)).collect();
        let began = std::time::Instant::now();
        assert!(stack_clips(&clips).iter().all(|(_, stacked)| !stacked));
        assert!(began.elapsed() < std::time::Duration::from_secs(10));
    }

    #[test]
    fn no_clips_draw_nothing() {
        assert!(stack_clips(&[]).is_empty());
    }

    const MAIN: (Option<RowGroup>, bool) = (None, true);
    const OVERLAY: (Option<RowGroup>, bool) = (Some(RowGroup::Overlays), false);
    const AUDIO: (Option<RowGroup>, bool) = (Some(RowGroup::Audio), false);
    const TEXT: (Option<RowGroup>, bool) = (Some(RowGroup::TextAndStickers), false);
    const EFFECT: (Option<RowGroup>, bool) = (Some(RowGroup::Effects), false);
    const LONE: (Option<RowGroup>, bool) = (None, false);

    fn lanes_of(rows: &[GroupedRow]) -> Vec<Vec<usize>> {
        rows.iter().map(|row| row.lanes.clone()).collect()
    }

    #[test]
    fn each_kind_of_row_has_its_group() {
        assert_eq!(row_group(&TrackType::Video, true), None);
        assert_eq!(row_group(&TrackType::Mixed, true), None);
        assert_eq!(
            row_group(&TrackType::Video, false),
            Some(RowGroup::Overlays)
        );
        assert_eq!(
            row_group(&TrackType::Mixed, false),
            Some(RowGroup::Overlays)
        );
        assert_eq!(row_group(&TrackType::Audio, false), Some(RowGroup::Audio));
        assert_eq!(
            row_group(&TrackType::TextToVideoTextAudio, false),
            Some(RowGroup::Audio)
        );
        for kind in [
            TrackType::Text,
            TrackType::Sticker,
            TrackType::TextToVideoText,
        ] {
            assert_eq!(row_group(&kind, false), Some(RowGroup::TextAndStickers));
        }
        for kind in [
            TrackType::Effect,
            TrackType::Filter,
            TrackType::Adjust,
            TrackType::PluginEffect,
            TrackType::Camera,
        ] {
            assert_eq!(row_group(&kind, false), Some(RowGroup::Effects));
        }
        for kind in [
            TrackType::None,
            TrackType::Composition,
            TrackType::Adcube,
            TrackType::Other("new".to_owned()),
        ] {
            assert_eq!(row_group(&kind, false), None);
        }
    }

    #[test]
    fn with_no_focus_each_group_is_one_row_where_its_first_lane_is() {
        let lanes = [TEXT, OVERLAY, MAIN, OVERLAY, AUDIO, TEXT, EFFECT, TEXT];
        let rows = grouped_rows(&lanes, None);
        assert_eq!(
            lanes_of(&rows),
            [vec![2], vec![1, 3], vec![4], vec![0, 5, 7], vec![6]]
        );
        assert_eq!(
            rows.iter().map(|row| row.group).collect::<Vec<_>>(),
            [
                None,
                Some(RowGroup::Overlays),
                Some(RowGroup::Audio),
                Some(RowGroup::TextAndStickers),
                Some(RowGroup::Effects),
            ]
        );
        assert_eq!(
            rows.iter().map(|row| row.summary).collect::<Vec<_>>(),
            [false, true, false, true, false],
            "a group of one lane is drawn as that lane"
        );
    }

    #[test]
    fn a_focus_draws_main_and_that_groups_own_rows() {
        let lanes = [TEXT, OVERLAY, MAIN, OVERLAY, AUDIO, TEXT, LONE];
        let rows = grouped_rows(&lanes, Some(RowGroup::TextAndStickers));
        assert_eq!(lanes_of(&rows), [vec![2], vec![0], vec![5]]);
        assert!(rows.iter().all(|row| !row.summary));
        let rows = grouped_rows(&lanes, Some(RowGroup::Overlays));
        assert_eq!(lanes_of(&rows), [vec![2], vec![1], vec![3]]);
        assert_eq!(rows[0].group, None, "main has no group");
    }

    #[test]
    fn main_is_first_and_nothing_is_above_it() {
        // Lanes above main in the draft still draw below it.
        let lanes = [EFFECT, TEXT, AUDIO, OVERLAY, MAIN];
        for focus in [
            None,
            Some(RowGroup::Overlays),
            Some(RowGroup::Audio),
            Some(RowGroup::TextAndStickers),
            Some(RowGroup::Effects),
        ] {
            let rows = grouped_rows(&lanes, focus);
            assert_eq!(rows[0].lanes, [4], "main is first with {focus:?} in focus");
        }
        assert_eq!(
            lanes_of(&grouped_rows(&lanes, None)),
            [vec![4], vec![3], vec![2], vec![1], vec![0]]
        );
    }

    #[test]
    fn a_row_no_group_takes_shows_only_with_no_focus() {
        let lanes = [MAIN, LONE, AUDIO];
        assert_eq!(
            lanes_of(&grouped_rows(&lanes, None)),
            [vec![0], vec![2], vec![1]]
        );
        assert_eq!(
            lanes_of(&grouped_rows(&lanes, Some(RowGroup::Audio))),
            [vec![0], vec![2]]
        );
    }

    #[test]
    fn a_focus_no_lane_holds_draws_as_no_focus() {
        let lanes = [MAIN, AUDIO, AUDIO];
        assert_eq!(
            grouped_rows(&lanes, Some(RowGroup::Effects)),
            grouped_rows(&lanes, None)
        );
    }

    #[test]
    fn no_lanes_draw_no_rows() {
        assert!(grouped_rows(&[], None).is_empty());
        assert!(grouped_rows(&[], Some(RowGroup::Audio)).is_empty());
    }

    #[test]
    fn every_lane_is_drawn_once_with_no_focus() {
        let lanes = [AUDIO, MAIN, TEXT, OVERLAY, AUDIO, LONE, EFFECT, TEXT];
        let mut drawn: Vec<usize> = grouped_rows(&lanes, None)
            .into_iter()
            .flat_map(|row| row.lanes)
            .collect();
        drawn.sort_unstable();
        assert_eq!(drawn, (0..lanes.len()).collect::<Vec<_>>());
    }

    #[test]
    fn a_long_timeline_is_grouped_in_one_pass() {
        let lanes: Vec<_> = std::iter::once(MAIN)
            .chain(
                [OVERLAY, AUDIO, TEXT, EFFECT]
                    .into_iter()
                    .cycle()
                    .take(20_000),
            )
            .collect();
        let rows = grouped_rows(&lanes, None);
        assert_eq!(rows.len(), 5);
        assert_eq!(
            rows.iter().map(|row| row.lanes.len()).sum::<usize>(),
            lanes.len()
        );
        let focused = grouped_rows(&lanes, Some(RowGroup::Audio));
        assert_eq!(focused.len(), 1 + 5_000);
    }

    #[test]
    fn focus_follows_the_selection() {
        let audio = Some((Some(RowGroup::Audio), false));
        let main = Some((None, true));
        assert_eq!(focus_after_select(None, audio), Some(RowGroup::Audio));
        assert_eq!(
            focus_after_select(Some(RowGroup::Audio), main),
            Some(RowGroup::Audio),
            "a main clip keeps the focus"
        );
        assert_eq!(focus_after_select(None, main), None);
        assert_eq!(focus_after_select(Some(RowGroup::Audio), None), None);
        assert_eq!(
            focus_after_select(Some(RowGroup::Audio), Some((None, false))),
            None,
            "a clip on a row no group takes shows every row"
        );
        assert_eq!(
            focus_after_select(
                Some(RowGroup::Audio),
                Some((Some(RowGroup::Effects), false))
            ),
            Some(RowGroup::Effects)
        );
    }
    #[test]
    fn with_a_kind_in_focus_every_other_kind_is_a_line() {
        let lanes = [
            (None, true),
            (Some(RowGroup::Audio), false),
            (Some(RowGroup::Overlays), false),
            (Some(RowGroup::TextAndStickers), false),
            (Some(RowGroup::Effects), false),
            (Some(RowGroup::TextAndStickers), false),
        ];
        let lines = kind_lines(&lanes, Some(RowGroup::Effects));
        let shown: Vec<_> = lines
            .iter()
            .map(|line| (line.group, line.above, line.lanes.clone()))
            .collect();
        assert_eq!(
            shown,
            [
                (RowGroup::Overlays, true, vec![2]),
                (RowGroup::TextAndStickers, true, vec![3, 5]),
                (RowGroup::Audio, false, vec![1]),
            ]
        );
    }

    #[test]
    fn without_a_focus_or_with_one_no_lane_holds_there_are_no_lines() {
        let lanes = [
            (None, true),
            (Some(RowGroup::Audio), false),
            (Some(RowGroup::Effects), false),
        ];
        assert!(kind_lines(&lanes, None).is_empty());
        assert!(kind_lines(&lanes, Some(RowGroup::Overlays)).is_empty());
    }

    #[test]
    fn spans_that_overlap_or_touch_merge_and_empty_ones_go() {
        assert_eq!(
            merge_spans(&[(50, 80), (0, 10), (10, 20), (60, 70), (30, 30), (90, 85)]),
            [(0, 20), (50, 80)]
        );
        assert!(merge_spans(&[]).is_empty());
    }
    #[test]
    fn a_row_is_off_when_every_bit_its_kind_uses_is_set() {
        let mute = TrackAttribute(TrackAttribute::MUTE);
        let hide = TrackAttribute(TrackAttribute::HIDE);
        let both = TrackAttribute(TrackAttribute::MUTE | TrackAttribute::HIDE);
        assert!(row_off(Some(RowGroup::Audio), mute));
        assert!(!row_off(Some(RowGroup::Audio), hide));
        assert!(row_off(Some(RowGroup::TextAndStickers), hide));
        assert!(row_off(Some(RowGroup::Effects), hide));
        assert!(
            !row_off(Some(RowGroup::Overlays), hide),
            "an overlay still heard is on"
        );
        assert!(row_off(Some(RowGroup::Overlays), both));
        assert!(
            !row_off(None, both),
            "main and rows no group takes have no icon"
        );
    }
}
