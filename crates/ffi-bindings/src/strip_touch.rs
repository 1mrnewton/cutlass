//! The timeline strip's rows, scroll and held clip, one object for each
//! open strip.

mod held;

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cutlass_ffi::{Micros, PhoneClip, PhoneLane, SegmentId, TrackId, TrackType};

pub use held::{Dropped, HeldLook, HeldStart, StripGrab, StripTick};

use crate::snap::DragSnap;
use crate::{Clip, Lane, LaneKind, RowGroup, lane_record};

/// A row the strip draws: one lane, or every lane of a group on one line.
/// Heights are points, or dp, down from the top of main.
#[derive(Clone, Debug, uniffi::Record)]
pub struct StripRow {
    /// The lanes it draws, by their index in the lane list, top first.
    pub lanes: Vec<u32>,
    /// The group it stands for; nil for main and a row no group takes.
    pub group: Option<RowGroup>,
    /// More than one lane on one line: a clip on it moves in time only.
    pub summary: bool,
    /// Its top before any scroll. Main does not scroll.
    pub top: f64,
    pub height: f64,
    /// On a summary row, the lane to draw: every clip of its lanes in the
    /// order to draw them, bottom first, and locked, muted or off when all
    /// its lanes are. Nil on a row of one lane: draw that lane.
    pub merged: Option<Lane>,
    /// On a summary row, the clips drawn over another of the same start
    /// and end: each shows the edge of a card behind it.
    pub stacked: Vec<String>,
}

/// An "+ Add" row, shown under the others while no lane holds its kind.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct StripAdd {
    /// Its top before any scroll. It scrolls with the rows.
    pub top: f64,
    pub height: f64,
}

/// A kind drawn as a thin line by main while another kind is in focus.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct TimelineLine {
    pub group: RowGroup,
    /// Drawn above main; audio is drawn below it.
    pub above: bool,
    /// The time its clips cover, in time order, as few spans as cover it.
    pub spans: Vec<LineSpan>,
}

/// Time from `start_us` to `end_us` that a line marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct LineSpan {
    pub start_us: i64,
    pub end_us: i64,
}

/// What the strip draws again when its rows change.
#[derive(Clone, Debug, uniffi::Record)]
pub struct StripRows {
    /// Top first.
    pub rows: Vec<StripRow>,
    /// The kinds drawn as lines by main while another is in focus. Those
    /// above main come first, top first, then audio's below it.
    pub lines: Vec<TimelineLine>,
    /// The "+ Add audio" row, when it shows.
    pub add_audio: Option<StripAdd>,
    /// The "+ Add text" row, when it shows, under the one for audio.
    pub add_text: Option<StripAdd>,
    /// The whole height, "+ Add" rows and the gap under the last included.
    pub height: f64,
    /// The scroll, kept in the limits these rows set: zero or less.
    pub scroll: f64,
}

/// Where a dropped clip goes: a lane, or the gap above it. The lane count is
/// a new lane under the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct DropSpot {
    pub row: u32,
    pub between: bool,
}

/// One open timeline strip. It never waits on the editor, so the main thread
/// asks it on every finger move. Only that thread should use it.
#[derive(uniffi::Object)]
pub struct StripTouch {
    strip: Mutex<cutlass_ffi::StripTouch>,
}

impl StripTouch {
    /// A call that failed part way leaves plain numbers and rows, which the
    /// next one can go on from.
    fn strip(&self) -> MutexGuard<'_, cutlass_ffi::StripTouch> {
        self.strip.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[uniffi::export]
impl StripTouch {
    /// A strip with no lanes, not yet measured.
    #[uniffi::constructor]
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            strip: Mutex::new(cutlass_ffi::StripTouch::new()),
        })
    }

    /// The rows for `lanes` with `focus` in focus, after an edit. A focus no
    /// lane holds draws as none.
    ///
    /// A drag goes on, but not once its clip has gone or its lane is locked:
    /// `look` is then nil. When the lanes differ it loses its snapping, so
    /// ask for that again and give it with the same number.
    pub fn set_lanes(&self, lanes: Vec<Lane>, focus: Option<RowGroup>) -> StripRows {
        let lanes = lanes.into_iter().map(phone_lane).collect();
        strip_rows(self.strip().set_lanes(lanes, focus.map(Into::into)))
    }

    /// The rows for the same lanes with `focus` in focus. While a clip is
    /// held to move, and until it has landed, the focus stays as it was.
    pub fn set_focus(&self, focus: Option<RowGroup>) -> StripRows {
        strip_rows(self.strip().set_focus(focus.map(Into::into)))
    }

    /// The focus once `clip_id` is selected: nil with no clip or one no lane
    /// holds, kept for a main clip, and the clip's own group otherwise. The
    /// rows follow once `set_focus` is given it. While a clip is held to
    /// move, and until it has landed, it is the focus there is.
    pub fn focus_after(&self, clip_id: Option<String>) -> Option<RowGroup> {
        let clip = clip_id.map(SegmentId::new);
        self.strip().focus_after(clip.as_ref()).map(Into::into)
    }

    /// Take the strip's width, the height its rows show in and the points a
    /// microsecond takes. Answers the scroll, kept in its limits.
    pub fn set_view(&self, width: f64, shown: f64, pixel_size: f64) -> f64 {
        self.strip().set_view(width, shown, pixel_size)
    }

    /// Scroll the rows after main to `y`. Answers the scroll, kept in its
    /// limits.
    pub fn scroll_to(&self, y: f64) -> f64 {
        self.strip().scroll_to(y)
    }

    /// A finger took hold of `clip_id` with the playhead at `playhead_us`.
    /// Nil, and nothing is held, when the clip has gone, is locked, or is on
    /// main and would be moved. Otherwise ask `Editor.drag_snap` for its
    /// snapping, off the main thread, and pass that to `give_snap`.
    pub fn begin(&self, clip_id: String, grab: StripGrab, playhead_us: i64) -> Option<HeldStart> {
        self.strip()
            .begin(&SegmentId::new(clip_id), grab.into(), Micros(playhead_us))
            .map(Into::into)
    }

    /// The snapping asked for when drag `drag` began. Nil, and it is not
    /// used, when that drag is over.
    pub fn give_snap(&self, drag: u64, snap: Arc<DragSnap>, playhead_us: i64) -> Option<HeldLook> {
        self.strip()
            .give_snap(drag, Arc::clone(&snap.snap), Micros(playhead_us))
            .map(Into::into)
    }

    /// The finger has gone `dx` right and `dy` down since it took the clip,
    /// and is `x` into the strip. Nil when no clip is held.
    pub fn drag(&self, dx: f64, dy: f64, x: f64, playhead_us: i64) -> Option<HeldLook> {
        self.strip()
            .drag(dx, dy, x, Micros(playhead_us))
            .map(Into::into)
    }

    /// How the held clip shows when the playhead moved and the finger did
    /// not. After `drop_held` it stays as it was left, until `landed`. Nil
    /// when no clip is held.
    pub fn look(&self, playhead_us: i64) -> Option<HeldLook> {
        self.strip().look(Micros(playhead_us)).map(Into::into)
    }

    /// `seconds` have gone by since the last frame of sliding time. Seek to
    /// `seek_us`, then ask `look` with the playhead that leaves.
    pub fn tick(&self, seconds: f64, playhead_us: i64) -> StripTick {
        self.strip().tick(seconds, Micros(playhead_us)).into()
    }

    /// The finger lifted after going `dx` right and `dy` down: what to
    /// record. After anything but `Nothing`, call `landed` once the project
    /// is read back, refused or not.
    pub fn drop_held(&self, dx: f64, dy: f64, playhead_us: i64) -> Dropped {
        self.strip().drop_held(dx, dy, Micros(playhead_us)).into()
    }

    /// The system took the touch away: the clip goes back and nothing is
    /// recorded. A clip already let go still waits for `landed`.
    pub fn cancel(&self) {
        self.strip().cancel();
    }

    /// What drag `drag` recorded was read back, so its clip rests again.
    /// False, and nothing changes, when that drag is not the one waited for.
    ///
    /// The rows were kept while a clip was held to move. After this or
    /// `cancel`, set the focus to what `focus_after` gives.
    pub fn landed(&self, drag: u64) -> bool {
        self.strip().landed(drag)
    }

    /// Where `clip_id`, taken from drawn row `from_row` and dragged down by
    /// `dy`, goes when it is let go.
    ///
    /// For the phones' own drag code, until holding a clip moves here too.
    pub fn drop_spot(&self, clip_id: String, from_row: u32, dy: f64) -> DropSpot {
        let clip = SegmentId::new(clip_id);
        self.strip().drop_spot(&clip, place(from_row), dy).into()
    }

    /// The middle of the gap where a new lane at `lane` for `clip_id` opens,
    /// with the rows scrolled as they are.
    ///
    /// For the phones' own drag code, until holding a clip moves here too.
    pub fn gap_y(&self, clip_id: String, lane: u32) -> f64 {
        self.strip().gap_y(&SegmentId::new(clip_id), place(lane))
    }
}

impl From<cutlass_ffi::DropSpot> for DropSpot {
    fn from(spot: cutlass_ffi::DropSpot) -> Self {
        Self {
            row: count(spot.row),
            between: spot.between,
        }
    }
}

fn place(row: u32) -> usize {
    usize::try_from(row).unwrap_or(usize::MAX)
}

fn count(row: usize) -> u32 {
    u32::try_from(row).unwrap_or(u32::MAX)
}

fn strip_rows(rows: cutlass_ffi::StripRows) -> StripRows {
    StripRows {
        rows: rows
            .rows
            .into_iter()
            .map(|row| StripRow {
                lanes: row.lanes.into_iter().map(count).collect(),
                group: row.group.map(Into::into),
                summary: row.summary,
                top: row.top,
                height: row.height,
                merged: row.merged.map(lane_record),
                stacked: row
                    .stacked
                    .into_iter()
                    .map(|id| id.as_str().to_owned())
                    .collect(),
            })
            .collect(),
        lines: rows
            .lines
            .into_iter()
            .map(|line| TimelineLine {
                group: line.group.into(),
                above: line.above,
                spans: line
                    .spans
                    .into_iter()
                    .map(|(start, end)| LineSpan {
                        start_us: start.0,
                        end_us: end.0,
                    })
                    .collect(),
            })
            .collect(),
        add_audio: rows.add_audio.map(add_row),
        add_text: rows.add_text.map(add_row),
        height: rows.height,
        scroll: rows.scroll,
    }
}

fn add_row(row: cutlass_ffi::StripAdd) -> StripAdd {
    StripAdd {
        top: row.top,
        height: row.height,
    }
}

fn phone_lane(lane: Lane) -> PhoneLane {
    PhoneLane {
        track_id: TrackId::new(lane.id),
        kind: match lane.kind {
            LaneKind::Video => TrackType::Video,
            LaneKind::Audio => TrackType::Audio,
            LaneKind::Text => TrackType::Text,
            LaneKind::Sticker => TrackType::Sticker,
            LaneKind::Effect => TrackType::Effect,
            LaneKind::Filter => TrackType::Filter,
            LaneKind::Adjust => TrackType::Adjust,
            // Read back as `Other`, as any kind without a name here is.
            LaneKind::Other => TrackType::None,
        },
        main: lane.main,
        group: lane.group.map(Into::into),
        locked: lane.locked,
        muted: lane.muted,
        off: lane.off,
        clips: lane.clips.into_iter().map(phone_clip).collect(),
    }
}

fn phone_clip(clip: Clip) -> PhoneClip {
    PhoneClip {
        id: SegmentId::new(clip.id),
        name: clip.name,
        start: Micros(clip.start_us),
        duration: Micros(clip.duration_us),
        volume: clip.volume,
        speed: clip.speed,
        beats: clip.beats_us.into_iter().map(Micros).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod held;

    fn clip(id: &str, start_us: i64, duration_us: i64) -> Clip {
        Clip {
            id: id.to_owned(),
            name: format!("{id}.mov"),
            start_us,
            duration_us,
            volume: 0.5,
            speed: 2.0,
            beats_us: vec![3, 7],
        }
    }

    fn lane(id: &str, kind: LaneKind, group: Option<RowGroup>, clips: Vec<Clip>) -> Lane {
        Lane {
            id: id.to_owned(),
            kind,
            main: group.is_none(),
            group,
            locked: false,
            muted: true,
            off: false,
            clips,
        }
    }

    fn lanes() -> Vec<Lane> {
        let text = Some(RowGroup::TextAndStickers);
        vec![
            lane("t1", LaneKind::Text, text, vec![clip("title", 5, 10)]),
            lane(
                "t2",
                LaneKind::Sticker,
                text,
                vec![clip("star", 5, 10), clip("first", 0, 2)],
            ),
            lane("m", LaneKind::Video, None, vec![clip("film", 0, 100)]),
            lane(
                "a",
                LaneKind::Audio,
                Some(RowGroup::Audio),
                vec![clip("song", 0, 50)],
            ),
        ]
    }

    #[test]
    fn only_a_summary_row_carries_its_lane() {
        let strip = StripTouch::new();
        let rows = strip.set_lanes(lanes(), None);
        let shown: Vec<_> = rows
            .rows
            .iter()
            .map(|row| (row.lanes.clone(), row.summary, row.top, row.height))
            .collect();
        assert_eq!(
            shown,
            [
                (vec![2], false, 0.0, 56.0),
                (vec![3], false, 64.0, 40.0),
                (vec![0, 1], true, 112.0, 40.0),
            ]
        );
        assert!(rows.rows[0].merged.is_none() && rows.rows[1].merged.is_none());
        assert!(rows.rows[0].stacked.is_empty() && rows.rows[1].stacked.is_empty());

        // Everything a phone draws a clip from comes back as it was sent.
        let merged = rows.rows[2].merged.as_ref().unwrap();
        let expected = lane(
            "t1",
            LaneKind::Text,
            Some(RowGroup::TextAndStickers),
            vec![
                clip("first", 0, 2),
                clip("title", 5, 10),
                clip("star", 5, 10),
            ],
        );
        assert_eq!(format!("{merged:?}"), format!("{expected:?}"));
        assert_eq!(rows.rows[2].stacked, ["star"]);
        assert!(rows.add_audio.is_none() && rows.add_text.is_none());
        assert_eq!((rows.height, rows.scroll), (160.0, 0.0));

        let open = strip.set_focus(Some(RowGroup::TextAndStickers));
        assert_eq!(open.rows.len(), 3);
        assert!(open.rows.iter().all(|row| row.merged.is_none()));
        assert_eq!(open.lines.len(), 1);
        assert_eq!(open.lines[0].group, RowGroup::Audio);
        assert!(!open.lines[0].above);
        assert_eq!(
            open.lines[0].spans,
            [LineSpan {
                start_us: 0,
                end_us: 50
            }]
        );
    }

    #[test]
    fn the_rows_follow_the_focus_the_selection_gives() {
        let strip = StripTouch::new();
        strip.set_lanes(lanes(), None);
        let shown = |rows: &StripRows| -> Vec<Vec<u32>> {
            rows.rows.iter().map(|row| row.lanes.clone()).collect()
        };
        let focus = strip.focus_after(Some("star".to_owned()));
        assert_eq!(focus, Some(RowGroup::TextAndStickers));
        assert_eq!(
            shown(&strip.set_focus(None)),
            [vec![2], vec![3], vec![0, 1]]
        );
        assert_eq!(shown(&strip.set_focus(focus)), [[2], [0], [1]]);
        assert_eq!(strip.focus_after(Some("film".to_owned())), focus);
        assert_eq!(strip.focus_after(None), None);
        assert_eq!(strip.focus_after(Some("gone".to_owned())), None);

        // With audio open instead, text's clips are the line above main.
        let audio = strip.set_focus(Some(RowGroup::Audio));
        assert_eq!(audio.lines.len(), 1);
        assert_eq!(audio.lines[0].group, RowGroup::TextAndStickers);
        assert!(audio.lines[0].above);
        let spans: Vec<_> = audio.lines[0]
            .spans
            .iter()
            .map(|span| (span.start_us, span.end_us))
            .collect();
        assert_eq!(spans, [(0, 2), (5, 15)]);
    }

    #[test]
    fn an_add_row_comes_back_with_its_place() {
        let strip = StripTouch::new();
        let mut only = lanes();
        only.truncate(3);
        let rows = strip.set_lanes(only, None);
        let add = StripAdd {
            top: 112.0,
            height: 34.0,
        };
        assert_eq!((rows.add_audio, rows.add_text), (Some(add), None));
        assert_eq!(rows.height, 154.0);
    }

    #[test]
    fn every_kind_of_lane_comes_back_as_itself() {
        for kind in [
            LaneKind::Video,
            LaneKind::Audio,
            LaneKind::Text,
            LaneKind::Sticker,
            LaneKind::Effect,
            LaneKind::Filter,
            LaneKind::Adjust,
            LaneKind::Other,
        ] {
            let sent = lane("l", kind, Some(RowGroup::Effects), Vec::new());
            assert_eq!(lane_record(phone_lane(sent)).kind, kind);
        }
    }

    #[test]
    fn the_strip_scrolls_and_reads_drops() {
        let strip = StripTouch::new();
        let focus = Some(RowGroup::TextAndStickers);
        strip.set_lanes(lanes(), focus);
        assert_eq!(strip.focus_after(Some("film".to_owned())), focus);
        assert_eq!(
            strip.focus_after(Some("song".to_owned())),
            Some(RowGroup::Audio)
        );
        assert_eq!(strip.focus_after(None), None);
        assert_eq!(strip.set_view(390.0, 150.0, 0.001), 0.0);
        assert_eq!(strip.scroll_to(-900.0), -10.0);
        // From the row of "title" to the middle of the one after it, then to
        // the gap between them.
        let to = |dy| strip.drop_spot("title".to_owned(), 1, dy);
        assert_eq!(
            to(48.0),
            DropSpot {
                row: 1,
                between: false
            }
        );
        assert_eq!(
            to(24.0),
            DropSpot {
                row: 1,
                between: true
            }
        );
        assert_eq!(strip.gap_y("title".to_owned(), 1), 98.0);
        assert_eq!(
            strip.drop_spot("title".to_owned(), u32::MAX, 0.0),
            DropSpot {
                row: 4,
                between: false
            }
        );
    }

    #[test]
    fn a_call_that_panicked_does_not_stop_the_strip() {
        let strip = StripTouch::new();
        strip.set_lanes(lanes(), None);
        let held = Arc::clone(&strip);
        let failed = std::thread::spawn(move || {
            let _strip = held.strip();
            panic!("while the strip is held");
        });
        assert!(failed.join().is_err());
        assert!(strip.strip.is_poisoned());
        assert_eq!(strip.set_focus(None).rows.len(), 3);
    }
}
