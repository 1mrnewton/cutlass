//! The phones' timeline strip: where its rows sit, how far they scroll, and
//! what a finger is over.
//!
//! A phone draws the strip and recognizes the touches; this decides what
//! they mean, so both phones agree. It holds the rows' lanes, the kind in
//! focus, the strip's size, its zoom, its scroll and the clip being held, and
//! nothing that locks, reads a file or waits on the editor, so it answers on
//! the main thread.
//!
//! Points on an iPhone and dp on Android are the same unit here. Heights run
//! down from the top of main, which is pinned there. The rows after main
//! scroll under it, so a scroll is zero or less.

use std::collections::HashMap;

use cutlass_editor::{
    GroupedRow, RowGroup, StackClip, focus_after_select, grouped_rows, kind_lines, merge_spans,
    stack_clips,
};
use cutlass_model::TrackType;
use cutlass_session::{Micros, SegmentId};

use crate::timeline::{PhoneClip, PhoneLane};

mod held;
mod reorder;

pub use held::{Dropped, Grab, HeldLook, HeldPlace, HeldStart, Tick};

const MAIN_HEIGHT: f64 = 56.0;
const ROW_HEIGHT: f64 = 40.0;
/// Under every row, the last one too.
const ROW_GAP: f64 = 8.0;
/// An "+ Add" row, shown under the others.
const ADD_HEIGHT: f64 = 34.0;
/// How far into a row, from its top or bottom, a held clip is between rows.
/// With the gap itself, about half of a row and its gap.
const ROW_EDGE: f64 = 8.0;
/// The zoom a strip opens at: 60 points a second.
const FIRST_PIXEL_SIZE: f64 = 60.0 / 1_000_000.0;

/// A row the strip draws: one lane, or every lane of a group on one line.
#[derive(Clone, Debug, PartialEq)]
pub struct StripRow {
    /// The lanes it draws, by their index in the lane list, top first.
    pub lanes: Vec<usize>,
    /// The group it stands for; `None` for main and a row no group takes.
    pub group: Option<RowGroup>,
    /// More than one lane on one line: a clip on it moves in time only.
    pub summary: bool,
    /// Its top before any scroll.
    pub top: f64,
    pub height: f64,
    /// On a summary row, what to draw in place of a lane: its lanes' clips
    /// in the order to draw them, bottom first. It is locked, muted or off
    /// when all of its lanes are. `None` on a row of one lane, which draws
    /// that lane.
    pub merged: Option<PhoneLane>,
    /// On a summary row, the clips drawn over another of the same start and
    /// end: each shows the edge of a card behind it.
    pub stacked: Vec<SegmentId>,
}

/// A kind drawn as a thin line by main while another kind is in focus.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripLine {
    pub group: RowGroup,
    /// Drawn above main; audio is drawn below it.
    pub above: bool,
    /// The time its clips cover, each a start and an end, in time order, as
    /// few as cover it.
    pub spans: Vec<(Micros, Micros)>,
}

/// An "+ Add" row, shown under the others while no lane holds its kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripAdd {
    /// Its top before any scroll.
    pub top: f64,
    pub height: f64,
}

/// Everything about the rows that a phone draws again when they change.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StripRows {
    /// Top first.
    pub rows: Vec<StripRow>,
    /// Those above main first, top first, then audio's below it.
    pub lines: Vec<StripLine>,
    /// The "+ Add audio" row, when it shows.
    pub add_audio: Option<StripAdd>,
    /// The "+ Add text" row, when it shows, under the one for audio.
    pub add_text: Option<StripAdd>,
    /// The whole height, "+ Add" rows and the gap under the last included.
    pub height: f64,
    /// The scroll, kept in the limits these rows set.
    pub scroll: f64,
}

/// The strip's size on screen, and its zoom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripView {
    pub width: f64,
    /// How much height the rows show in, from the top of main.
    pub shown: f64,
    /// Points a microsecond takes.
    pub pixel_size: f64,
}

/// A row, or the gap above it; the row count is the gap under the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DropSpot {
    pub row: usize,
    pub between: bool,
}

/// A row as it is laid out.
#[derive(Debug)]
struct LaidRow {
    grouped: GroupedRow,
    main: bool,
    top: f64,
    height: f64,
}

/// One open strip.
#[derive(Debug)]
pub struct StripTouch {
    lanes: Vec<PhoneLane>,
    focus: Option<RowGroup>,
    view: StripView,
    scroll: f64,
    rows: Vec<LaidRow>,
    height: f64,
    held: Option<held::Held>,
    /// The number of the last drag to begin.
    last_drag: u64,
}

impl Default for StripTouch {
    fn default() -> Self {
        Self::new()
    }
}

impl StripTouch {
    /// A strip with no lanes, not yet measured.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lanes: Vec::new(),
            focus: None,
            view: StripView {
                width: 0.0,
                shown: 0.0,
                pixel_size: FIRST_PIXEL_SIZE,
            },
            scroll: 0.0,
            rows: Vec::new(),
            height: 0.0,
            held: None,
            last_drag: 0,
        }
    }

    /// The rows for `lanes`, top first as [`crate::phone_lanes`] lists them,
    /// with `focus` in focus. A focus no lane holds draws as none.
    ///
    /// A drag goes on, but not once its clip has gone or its lane is locked.
    /// It loses its snapping when the lanes differ: ask for it again.
    pub fn set_lanes(&mut self, lanes: Vec<PhoneLane>, focus: Option<RowGroup>) -> StripRows {
        let differ = self.held.is_some() && self.lanes != lanes;
        self.lanes = lanes;
        if differ {
            self.lanes_changed();
        }
        self.set_focus(focus)
    }

    /// The rows for the same lanes with `focus` in focus. While a clip is
    /// held to move, and until it is read back, the focus stays as it was.
    pub fn set_focus(&mut self, focus: Option<RowGroup>) -> StripRows {
        if !self.keeps_rows() {
            self.focus = focus;
        }
        self.lay_out()
    }

    /// The focus once `clip` is selected: `None` with no clip or one no lane
    /// holds, kept for a main clip, and the clip's own group otherwise. The
    /// rows stay as they are until [`Self::set_focus`]. While a clip is held
    /// to move, and until it is read back, it is the focus there is.
    #[must_use]
    pub fn focus_after(&self, clip: Option<&SegmentId>) -> Option<RowGroup> {
        if self.keeps_rows() {
            return self.focus;
        }
        let selected = clip
            .and_then(|id| self.lane_of(id))
            .and_then(|own| self.lanes.get(own))
            .map(|lane| (lane.group, lane.main));
        focus_after_select(self.focus, selected)
    }

    /// Take the strip's size and zoom, and answer the scroll kept in the
    /// limits they set. A size below zero is zero. One that is not a finite
    /// number, or a zoom that shows nothing, leaves what was there.
    pub fn set_view(&mut self, width: f64, shown: f64, pixel_size: f64) -> f64 {
        if width.is_finite() {
            self.view.width = width.max(0.0);
        }
        if shown.is_finite() {
            self.view.shown = shown.max(0.0);
        }
        if pixel_size.is_finite() && pixel_size > 0.0 {
            self.view.pixel_size = pixel_size;
        }
        self.keep_squares();
        self.scroll_to(self.scroll)
    }

    /// The size and zoom in use.
    #[must_use]
    pub const fn view(&self) -> StripView {
        self.view
    }

    /// Scroll the rows after main to `y`, and answer where they are: between
    /// starting right under main and the last row at the bottom of the
    /// strip. A `y` that is not a number leaves them.
    pub fn scroll_to(&mut self, y: f64) -> f64 {
        let y = if y.is_nan() { self.scroll } else { y };
        let furthest = (self.view.shown - self.height).min(0.0);
        self.scroll = y.max(furthest).min(0.0);
        self.scroll
    }

    /// Where `clip`, taken from drawn row `from` and dragged down by `dy`,
    /// goes when it is let go: a lane, or a gap between lanes.
    ///
    /// Rows are drawn main first and then by kind, while lanes keep the
    /// desktop's order, so a gap is read by the held clip's kind: under a row
    /// of its kind it is after that row's last lane, else above a row of its
    /// kind it is before that row's first lane. A gap by no row of its kind
    /// is a drop on the row above it. A clip taken from a row of several
    /// moves in time only.
    #[must_use]
    pub fn drop_spot(&self, clip: &SegmentId, from: usize, dy: f64) -> DropSpot {
        self.lane_spot(self.drawn_spot(from, dy), from, clip)
    }

    /// The middle of the drawn gap where a new lane at `lane` (the lanes
    /// above it) for `clip` opens, with the rows scrolled as they are.
    #[must_use]
    pub fn gap_y(&self, clip: &SegmentId, lane: usize) -> f64 {
        self.drawn_gap(clip, lane)
            .checked_sub(1)
            .and_then(|above| self.rows.get(above))
            .map_or(0.0, |above| {
                self.drawn_top(above) + above.height + ROW_GAP / 2.0
            })
    }

    fn lay_out(&mut self) -> StripRows {
        let kinds: Vec<_> = self
            .lanes
            .iter()
            .map(|lane| (lane.group, lane.main))
            .collect();
        let mut top = 0.0;
        self.rows = grouped_rows(&kinds, self.focus)
            .into_iter()
            .map(|grouped| {
                let main = grouped
                    .lanes
                    .first()
                    .and_then(|first| self.lanes.get(*first))
                    .is_some_and(|lane| lane.main);
                let height = if main { MAIN_HEIGHT } else { ROW_HEIGHT };
                let row = LaidRow {
                    grouped,
                    main,
                    top,
                    height,
                };
                top += height + ROW_GAP;
                row
            })
            .collect();

        let focused =
            self.focus.is_some() && self.rows.iter().any(|row| row.grouped.group == self.focus);
        let offers = !focused && self.lanes.iter().any(|lane| !lane.clips.is_empty());
        let mut offer = |kind: TrackType| {
            let shows = offers && !self.lanes.iter().any(|lane| lane.kind == kind);
            shows.then(|| {
                let row = StripAdd {
                    top,
                    height: ADD_HEIGHT,
                };
                top += ADD_HEIGHT + ROW_GAP;
                row
            })
        };
        let add_audio = offer(TrackType::Audio);
        let add_text = offer(TrackType::Text);
        self.height = top;
        self.scroll_to(self.scroll);

        StripRows {
            rows: self.rows.iter().map(|row| self.drawn_row(row)).collect(),
            lines: self.lines(&kinds),
            add_audio,
            add_text,
            height: self.height,
            scroll: self.scroll,
        }
    }

    fn drawn_row(&self, row: &LaidRow) -> StripRow {
        let (merged, stacked) = if row.grouped.summary {
            self.merge(&row.grouped)
        } else {
            (None, Vec::new())
        };
        StripRow {
            lanes: row.grouped.lanes.clone(),
            group: row.grouped.group,
            summary: row.grouped.summary,
            top: row.top,
            height: row.height,
            merged,
            stacked,
        }
    }

    /// The lanes of `row` as one, and the clips stacked on it.
    fn merge(&self, row: &GroupedRow) -> (Option<PhoneLane>, Vec<SegmentId>) {
        let members: Vec<&PhoneLane> = row
            .lanes
            .iter()
            .filter_map(|index| self.lanes.get(*index))
            .collect();
        let Some(first) = members.first() else {
            return (None, Vec::new());
        };
        let (spans, clips): (Vec<StackClip>, Vec<&PhoneClip>) = members
            .iter()
            .enumerate()
            .flat_map(|(place, lane)| {
                lane.clips.iter().map(move |clip| {
                    let (start, end) = span(clip);
                    let spot = StackClip {
                        lane: place,
                        start,
                        end,
                    };
                    (spot, clip)
                })
            })
            .unzip();
        // An id names one clip. Were two to share one, the first is drawn
        // for both, as a phone finds a clip by its id.
        let mut by_id: HashMap<&SegmentId, &PhoneClip> = HashMap::with_capacity(clips.len());
        for clip in &clips {
            by_id.entry(&clip.id).or_insert(clip);
        }
        let mut drawn = Vec::with_capacity(clips.len());
        let mut stacked = Vec::new();
        for (index, covers) in stack_clips(&spans) {
            let Some(clip) = clips.get(index).and_then(|clip| by_id.get(&clip.id)) else {
                continue;
            };
            drawn.push((*clip).clone());
            if covers {
                stacked.push(clip.id.clone());
            }
        }
        let merged = PhoneLane {
            track_id: first.track_id.clone(),
            kind: first.kind.clone(),
            main: false,
            group: row.group,
            locked: members.iter().all(|lane| lane.locked),
            muted: members.iter().all(|lane| lane.muted),
            off: members.iter().all(|lane| lane.off),
            clips: drawn,
        };
        (Some(merged), stacked)
    }

    fn lines(&self, kinds: &[(Option<RowGroup>, bool)]) -> Vec<StripLine> {
        kind_lines(kinds, self.focus)
            .into_iter()
            .map(|line| {
                let spans: Vec<(i64, i64)> = line
                    .lanes
                    .iter()
                    .filter_map(|index| self.lanes.get(*index))
                    .flat_map(|lane| lane.clips.iter().map(span))
                    .collect();
                StripLine {
                    group: line.group,
                    above: line.above,
                    spans: merge_spans(&spans)
                        .into_iter()
                        .map(|(start, end)| (Micros(start), Micros(end)))
                        .collect(),
                }
            })
            .collect()
    }

    fn lane_of(&self, clip: &SegmentId) -> Option<usize> {
        self.lanes
            .iter()
            .position(|lane| lane.clips.iter().any(|own| own.id == *clip))
    }

    /// The top of `row` as it shows: main where it is pinned, the others
    /// scrolled.
    fn drawn_top(&self, row: &LaidRow) -> f64 {
        row.top + if row.main { 0.0 } else { self.scroll }
    }

    /// What the middle of a clip on drawn row `from`, dragged down by `dy`,
    /// is over. Main covers the rows scrolled behind it, and the gap under it
    /// is the gap above the row after it.
    fn drawn_spot(&self, from: usize, dy: f64) -> DropSpot {
        let on = |row| DropSpot {
            row,
            between: false,
        };
        let above = |row| DropSpot { row, between: true };
        let Some(own) = self.rows.get(from) else {
            return on(from);
        };
        let dy = if dy.is_nan() { 0.0 } else { dy };
        let finger = self.drawn_top(own) + own.height / 2.0 + dy;
        let mut below = f64::NEG_INFINITY;
        if let Some((index, main)) = self.rows.iter().enumerate().find(|(_, row)| row.main) {
            let bottom = self.drawn_top(main) + main.height;
            if finger <= bottom - ROW_EDGE {
                return on(index);
            }
            if finger <= bottom + ROW_GAP {
                return above(index + 1);
            }
            below = bottom + ROW_GAP;
        }
        for (index, row) in self.rows.iter().enumerate().filter(|(_, row)| !row.main) {
            let top = self.drawn_top(row);
            let bottom = top + row.height;
            // Hidden behind main.
            if bottom <= below {
                continue;
            }
            if finger < top + ROW_EDGE {
                return above(index);
            }
            if finger <= bottom - ROW_EDGE {
                return on(index);
            }
            if finger <= bottom + ROW_GAP {
                return above(index + 1);
            }
        }
        above(self.rows.len())
    }

    /// The lane, or the gap between lanes, that `drawn` stands for.
    fn lane_spot(&self, drawn: DropSpot, from: usize, clip: &SegmentId) -> DropSpot {
        let own = self.lane_of(clip);
        let in_time_only = self.rows.get(from).is_some_and(|row| row.grouped.summary);
        let mut row = drawn.row;
        if drawn.between
            && !in_time_only
            && let Some(held) = own.and_then(|own| self.lanes.get(own))
        {
            let of_kind = |row: &&LaidRow| !row.main && row.grouped.group == held.group;
            let over = row.checked_sub(1).and_then(|above| self.rows.get(above));
            let after = over
                .filter(of_kind)
                .and_then(|over| over.grouped.lanes.iter().max())
                .map(|last| last + 1);
            let gap = after.or_else(|| {
                let under = self.rows.get(row).filter(of_kind)?;
                under.grouped.lanes.iter().min().copied()
            });
            if let Some(gap) = gap {
                return DropSpot {
                    row: gap,
                    between: true,
                };
            }
            row = row.saturating_sub(1);
        }
        DropSpot {
            row: self.lane_under(row, own, in_time_only),
            between: false,
        }
    }

    /// The lane a clip of lane `own` dropped on drawn row `row` goes to: the
    /// row's own lane, the clip's own when it moves `in_time_only`, or one
    /// past the last lane below the rows.
    fn lane_under(&self, row: usize, own: Option<usize>, in_time_only: bool) -> usize {
        let past = self.lanes.len();
        let is_main = |lane: usize| self.lanes.get(lane).is_some_and(|lane| lane.main);
        if in_time_only {
            return own.unwrap_or(past);
        }
        let Some(lane) = self.rows.get(row).and_then(|row| row.grouped.lanes.first()) else {
            return past;
        };
        // Main is pinned: a clip let go over it stays on its own row.
        if is_main(*lane) && !own.is_some_and(is_main) {
            return own.unwrap_or(past);
        }
        *lane
    }

    /// The drawn gap, counted as [`DropSpot`] counts them, where a new lane
    /// at `lane` for `clip` shows: under the drawn row of its kind whose last
    /// lane is just above it, else above the drawn row that holds it, else
    /// under the rows.
    fn drawn_gap(&self, clip: &SegmentId, lane: usize) -> usize {
        let group = self
            .lane_of(clip)
            .and_then(|own| self.lanes.get(own))
            .and_then(|own| own.group);
        let last = lane.checked_sub(1);
        self.rows
            .iter()
            .position(|row| {
                last.is_some()
                    && !row.main
                    && row.grouped.group == group
                    && row.grouped.lanes.iter().max().copied() == last
            })
            .map(|above| above + 1)
            .or_else(|| {
                self.rows
                    .iter()
                    .position(|row| row.grouped.lanes.contains(&lane))
            })
            .unwrap_or(self.rows.len())
    }
}

/// The time `clip` covers, its start and its end.
fn span(clip: &PhoneClip) -> (i64, i64) {
    let start = clip.start.0;
    (start, start.saturating_add(clip.duration.0.max(0)))
}

#[cfg(test)]
mod tests;
