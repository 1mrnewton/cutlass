//! A clip held off its place: moved, or trimmed by one edge.
//!
//! The phone recognizes the touch, runs the frame timer and owns the
//! playhead. This says where the clip shows, when time slides under it, and
//! what to record when the finger lifts. It writes nothing itself.
//!
//! Every drag has a number, so an answer meant for an earlier one is told
//! apart, of the same clip too.

use std::sync::Arc;

use cutlass_session::{Micros, SegmentId};

use super::{DropSpot, StripTouch};
use crate::timeline::{Drag, DragSnap, Landing, PhoneClip, PhoneLane, SnapLook, Spot};

/// How near a target a held clip or edge is pulled to it.
const SNAP_REACH: f64 = 10.0;
/// How near a side of the strip a finger sets time sliding. Narrow, so a
/// clip dragged a little toward a side on a phone does not.
const EDGE_REACH: f64 = 32.0;
/// How far a finger goes toward a side before time slides there. A clip
/// held where it already sits near a side stays still under the finger.
pub(super) const EDGE_LEAD: f64 = 12.0;
/// How fast time slides at the reach's inner end, in points a second.
const SLOWEST_PACE: f64 = 120.0;
/// How fast at the side itself: 2 to 12 points a frame at 60 a second.
const FASTEST_PACE: f64 = 720.0;
/// The least width a trimmed clip is drawn at.
pub(super) const LEAST_WIDTH: f64 = 4.0;

/// What a finger took hold of on a clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grab {
    /// The whole clip. Not for a clip on main, which is reordered instead.
    Move,
    TrimStart,
    TrimEnd,
}

impl Grab {
    /// The edge as [`crate::PhoneHost::drag_snap`] takes it: `None` for the
    /// whole clip, else whether it is the start.
    #[must_use]
    pub const fn edge(self) -> Option<bool> {
        match self {
            Self::Move => None,
            Self::TrimStart => Some(true),
            Self::TrimEnd => Some(false),
        }
    }
}

/// A drag that has begun.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldStart {
    /// How near a target pulls the clip, as time at the zoom it was taken
    /// at. Ask for the drag's [`DragSnap`] with it. The drop uses it too.
    pub snap: Micros,
    pub look: HeldLook,
}

/// How the held clip shows now.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldLook {
    /// The drag's number.
    pub drag: u64,
    /// The time of the line the clip or edge is pulled to.
    pub line: Option<Micros>,
    /// Time is sliding under the finger: call [`StripTouch::tick`] each
    /// frame until it says otherwise.
    pub ticking: bool,
    pub place: HeldPlace,
}

/// Where the held clip shows, in points from where it rests.
#[derive(Clone, Debug, PartialEq)]
pub enum HeldPlace {
    Move {
        x: f64,
        y: f64,
        /// The middle of the gap where the drop would open a row of its
        /// own, down from the top of main with the rows as scrolled.
        opens_y: Option<f64>,
    },
    Trim {
        /// How far right its left edge has gone.
        cut: f64,
        width: f64,
        /// The time `width` covers.
        shown: Micros,
        /// How far right the clips and cuts on main at or after its resting
        /// end go with a dragged end: main stays packed. 0 off main.
        push: f64,
        /// How far left the first main clip's start is pulled past where
        /// the row begins: 0 or less. Cover and Sound go with it.
        lead: f64,
        /// Where the edge is, for the frames the trim would show.
        edge: Micros,
    },
}

/// What one frame of sliding time does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tick {
    /// Where to seek. It may be outside the timeline, which a seek stops at.
    pub seek: Option<Micros>,
    /// Whether to tick again.
    pub going: bool,
}

/// What a lifted finger records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dropped {
    Nothing,
    /// For [`crate::PhoneHost::move_clip`].
    Move {
        clip: SegmentId,
        spot: DropSpot,
        /// Where the clip starts under the finger, before any snap.
        start: Micros,
        snap: Micros,
    },
    /// For [`crate::PhoneHost::trim`].
    Trim {
        clip: SegmentId,
        /// The start edge, not the end one.
        start_edge: bool,
        /// Where the edge is under the finger, before any snap.
        time: Micros,
        snap: Micros,
    },
}

/// The drag going on, or let go and not yet read back.
#[derive(Debug)]
pub(super) struct Held {
    number: u64,
    clip: SegmentId,
    grab: Grab,
    reach: Micros,
    /// The playhead when it began. Time slid since counts as travel.
    held_at: Micros,
    dx: f64,
    dy: f64,
    /// A finger move has come.
    dragged: bool,
    /// Points a second time slides at: later when positive, 0 when still.
    pub(super) pace: f64,
    snap: Option<Arc<DragSnap>>,
    /// Once let go, where the clip or edge stays until it is read back.
    let_go: Option<Micros>,
}

/// The held clip at rest.
struct Resting<'a> {
    lane: &'a PhoneLane,
    clip: &'a PhoneClip,
    first: bool,
}

/// Where a held clip or edge is.
struct Reached {
    /// Where it rests.
    rest: Micros,
    /// Under the finger.
    asked: Micros,
    /// Once pulled to a target or stopped by the media's end.
    time: Micros,
    line: Option<Micros>,
}

impl StripTouch {
    /// Take hold of `clip` with the playhead at `playhead`. `None`, and any
    /// drag going on stays, when no lane holds the clip, its lane is locked,
    /// or a main clip is to be moved.
    pub fn begin(&mut self, clip: &SegmentId, grab: Grab, playhead: Micros) -> Option<HeldStart> {
        let lane = self
            .lane_of(clip)
            .and_then(|own| self.lanes.get(own))
            .filter(|lane| !lane.locked)?;
        if lane.main && grab == Grab::Move {
            return None;
        }
        let reach = self.micros(SNAP_REACH);
        self.last_drag = self.last_drag.wrapping_add(1);
        self.held = Some(Held {
            number: self.last_drag,
            clip: clip.clone(),
            grab,
            reach,
            held_at: playhead,
            dx: 0.0,
            dy: 0.0,
            dragged: false,
            pace: 0.0,
            snap: None,
            let_go: None,
        });
        let look = self.look(playhead)?;
        Some(HeldStart { snap: reach, look })
    }

    /// The snapping asked for when drag `drag` began. `None`, and nothing
    /// changes, when that drag is over. A second one for the same drag
    /// takes the first one's place.
    pub fn give_snap(
        &mut self,
        drag: u64,
        snap: Arc<DragSnap>,
        playhead: Micros,
    ) -> Option<HeldLook> {
        let held = self.held.as_mut().filter(|held| held.under_finger())?;
        if held.number != drag {
            return None;
        }
        held.snap = Some(snap);
        self.look(playhead)
    }

    /// The finger has gone `dx` right and `dy` down since it took the clip,
    /// and is `x` points into the strip. A number that is not finite is not
    /// taken. `None` when no clip is held.
    pub fn drag(&mut self, dx: f64, dy: f64, x: f64, playhead: Micros) -> Option<HeldLook> {
        let width = self.view.width;
        let held = self.held.as_mut().filter(|held| held.under_finger())?;
        held.travel_to(dx, dy);
        held.dragged = true;
        held.pace = pace(x, held.dx, width);
        self.look(playhead)
    }

    /// How the held clip shows with the playhead at `playhead`: for when
    /// time moved and the finger did not. Once let go, the clip stays where
    /// the finger left it. `None` when no clip is held.
    #[must_use]
    pub fn look(&self, playhead: Micros) -> Option<HeldLook> {
        let held = self.held.as_ref()?;
        self.look_pulled(held, playhead, held.pull(playhead))
    }

    /// [`Self::look`], with `pull` as the drag's snapping.
    pub(super) fn look_pulled(
        &self,
        held: &Held,
        playhead: Micros,
        pull: impl FnOnce(Micros) -> SnapLook,
    ) -> Option<HeldLook> {
        let resting = self.resting(held)?;
        let reached = self.reached(held, resting.clip, playhead, pull);
        Some(HeldLook {
            drag: held.number,
            line: reached.line,
            ticking: held.pace != 0.0,
            place: match held.grab {
                Grab::Move => HeldPlace::Move {
                    x: self.points(reached.rest, reached.time),
                    y: held.dy,
                    opens_y: self.opens_y(held, &reached, playhead),
                },
                Grab::TrimStart | Grab::TrimEnd => self.trimmed(held, &resting, &reached),
            },
        })
    }

    /// `seconds` have gone by since the last frame: where the time sliding
    /// under the finger has got to. The clip's look follows from
    /// [`Self::look`] with the playhead the seek leaves.
    #[must_use]
    pub fn tick(&self, seconds: f64, playhead: Micros) -> Tick {
        let Some(held) = self.held.as_ref().filter(|held| held.pace != 0.0) else {
            return Tick::default();
        };
        let seconds = if seconds.is_finite() {
            seconds.max(0.0)
        } else {
            0.0
        };
        let slid = self.micros(held.pace * seconds);
        Tick {
            seek: Some(Micros(playhead.0.saturating_add(slid.0))),
            going: true,
        }
    }

    /// The finger lifted after going `dx` right and `dy` down: what to
    /// record. The clip shows where it was left, and its rows stay, until
    /// [`Self::landed`]. `Nothing` ends the drag here: no clip is held, or
    /// the finger never moved.
    pub fn drop_held(&mut self, dx: f64, dy: f64, playhead: Micros) -> Dropped {
        let Some(held) = self.held.as_mut().filter(|held| held.under_finger()) else {
            return Dropped::Nothing;
        };
        held.travel_to(dx, dy);
        held.pace = 0.0;
        let dropped = self.let_go(playhead);
        if dropped.is_none() {
            self.held = None;
        }
        dropped.unwrap_or(Dropped::Nothing)
    }

    /// The system took the touch away: the clip goes back and nothing is
    /// recorded. A clip already let go still waits for [`Self::landed`].
    pub fn cancel(&mut self) {
        if self.held.as_ref().is_some_and(Held::under_finger) {
            self.held = None;
        }
    }

    /// What drag `drag` recorded was read back, refused or not, so the clip
    /// rests in its lane again. False, and nothing changes, when that drag
    /// is not the one waited for.
    ///
    /// The rows were kept for the held clip. Once this or [`Self::cancel`]
    /// lets them go, ask [`Self::focus_after`] and [`Self::set_focus`] again.
    pub fn landed(&mut self, drag: u64) -> bool {
        let waited = self
            .held
            .as_ref()
            .is_some_and(|held| held.number == drag && !held.under_finger());
        if waited {
            self.held = None;
        }
        waited
    }

    /// Whether a clip is held to move, or let go and not yet read back: its
    /// rows then stay, so the finger keeps its place.
    pub(super) fn keeps_rows(&self) -> bool {
        self.held
            .as_ref()
            .is_some_and(|held| held.grab == Grab::Move)
    }

    /// The lanes changed under a held clip. Its drag is over when it has
    /// gone or can no longer be edited. Otherwise it goes on without the
    /// snapping, which could pull it to places that have gone.
    pub(super) fn lanes_changed(&mut self) {
        let Some(mut held) = self.held.take() else {
            return;
        };
        if held.under_finger() {
            if self
                .resting(&held)
                .is_none_or(|resting| resting.lane.locked)
            {
                return;
            }
            held.snap = None;
        }
        self.held = Some(held);
    }

    /// Fix the held clip where it is, and say what records it there.
    fn let_go(&mut self, playhead: Micros) -> Option<Dropped> {
        let held = self.held.as_ref().filter(|held| held.dragged)?;
        let resting = self.resting(held)?;
        let reached = self.reached(held, resting.clip, playhead, held.pull(playhead));
        let clip = held.clip.clone();
        let snap = held.reach;
        let dropped = match held.grab.edge() {
            None => Dropped::Move {
                spot: self.held_spot(held),
                clip,
                start: reached.asked,
                snap,
            },
            Some(start_edge) => Dropped::Trim {
                clip,
                start_edge,
                time: reached.asked,
                snap,
            },
        };
        let held = self.held.as_mut()?;
        held.let_go = Some(reached.time);
        held.snap = None;
        Some(dropped)
    }

    fn resting(&self, held: &Held) -> Option<Resting<'_>> {
        self.lanes.iter().find_map(|lane| {
            let index = lane.clips.iter().position(|clip| clip.id == held.clip)?;
            Some(Resting {
                lane,
                clip: lane.clips.get(index)?,
                first: index == 0,
            })
        })
    }

    fn reached(
        &self,
        held: &Held,
        clip: &PhoneClip,
        playhead: Micros,
        pull: impl FnOnce(Micros) -> SnapLook,
    ) -> Reached {
        let rest = match held.grab {
            Grab::Move | Grab::TrimStart => clip.start,
            Grab::TrimEnd => Micros(clip.start.0.saturating_add(clip.duration.0)),
        };
        // Shown at the time itself, not at the finger's fraction of one, so
        // the last look is where the drop goes.
        let at = |asked: Micros, SnapLook { time, line }: SnapLook| Reached {
            rest,
            asked,
            time,
            line,
        };
        if let Some(time) = held.let_go {
            return at(time, SnapLook { time, line: None });
        }
        let travel = held.dx + self.points(held.held_at, playhead);
        let asked = Micros(rest.0.saturating_add(self.micros(travel).0));
        at(asked, pull(asked))
    }

    fn trimmed(&self, held: &Held, resting: &Resting<'_>, reached: &Reached) -> HeldPlace {
        let whole = self.points(Micros(0), resting.clip.duration);
        let start_edge = held.grab == Grab::TrimStart;
        // The length the trim leaves: a start going right takes from it.
        let gone = reached.time.0.saturating_sub(reached.rest.0);
        let length = resting.clip.duration.0.saturating_add(if start_edge {
            gone.saturating_neg()
        } else {
            gone
        });
        let width = self.points(Micros(0), Micros(length)).max(LEAST_WIDTH);
        let shown = self.micros(LEAST_WIDTH).0.max(length);
        let cut = if start_edge { whole - width } else { 0.0 };
        let main = resting.lane.main;
        HeldPlace::Trim {
            cut,
            width,
            shown: Micros(shown),
            push: if main && !start_edge {
                width - whole
            } else {
                0.0
            },
            lead: if main && start_edge && resting.first {
                self.points(reached.rest, reached.time).min(0.0)
            } else {
                0.0
            },
            edge: reached.time,
        }
    }

    /// The row or gap the held clip is over.
    fn held_spot(&self, held: &Held) -> DropSpot {
        let from = self
            .lane_of(&held.clip)
            .and_then(|own| {
                self.rows
                    .iter()
                    .position(|row| row.grouped.lanes.contains(&own))
            })
            .unwrap_or(self.rows.len());
        self.drop_spot(&held.clip, from, held.dy)
    }

    /// Where the line shows for a row the held clip would open. None until
    /// its snapping has come, which answers for the draft, or the finger has
    /// moved, as a clip let go before that records nothing.
    fn opens_y(&self, held: &Held, reached: &Reached, playhead: Micros) -> Option<f64> {
        let snap = held.snap.as_ref().filter(|_| held.dragged)?;
        let over = self.held_spot(held);
        let drag = Drag {
            row: u32::try_from(over.row).ok()?,
            time: reached.asked,
            snap: held.reach,
            playhead,
        };
        let spot = if over.between {
            Spot::Between
        } else {
            Spot::On
        };
        match snap.landing(drag, spot) {
            Ok(Some(Landing { row, opens: true })) => {
                Some(self.gap_y(&held.clip, usize::try_from(row).ok()?))
            }
            _ => None,
        }
    }

    /// Points from `from` to `to` at this zoom.
    fn points(&self, from: Micros, to: Micros) -> f64 {
        to.0.saturating_sub(from.0) as f64 * self.view.pixel_size
    }

    /// The time `points` cover at this zoom, cut towards zero.
    fn micros(&self, points: f64) -> Micros {
        Micros((points / self.view.pixel_size) as i64)
    }
}

impl Held {
    const fn under_finger(&self) -> bool {
        self.let_go.is_none()
    }

    /// Where the drag's snapping puts the clip or edge from where the finger
    /// has it: right there until the snapping comes.
    fn pull(&self, playhead: Micros) -> impl FnOnce(Micros) -> SnapLook + '_ {
        move |asked| {
            self.snap.as_ref().map_or(
                SnapLook {
                    time: asked,
                    line: None,
                },
                |snap| snap.at(asked, playhead),
            )
        }
    }

    fn travel_to(&mut self, dx: f64, dy: f64) {
        if dx.is_finite() {
            self.dx = dx;
        }
        if dy.is_finite() {
            self.dy = dy;
        }
    }
}

/// How fast time slides with the finger at `x` after going `dx`, on a strip
/// `width` wide: later in time near the right side, earlier near the left,
/// and faster the nearer the side.
pub(super) fn pace(x: f64, dx: f64, width: f64) -> f64 {
    let toward = |distance: f64| {
        let inside = (EDGE_REACH - distance.clamp(0.0, EDGE_REACH)) / EDGE_REACH;
        SLOWEST_PACE + (FASTEST_PACE - SLOWEST_PACE) * inside
    };
    if !x.is_finite() {
        return 0.0;
    }
    let right = width - x;
    if right < EDGE_REACH && dx > EDGE_LEAD {
        toward(right)
    } else if x < EDGE_REACH && dx < -EDGE_LEAD {
        -toward(x)
    } else {
        0.0
    }
}
