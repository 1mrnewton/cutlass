//! Dragging the edge two touching clips share. The cuts of one
//! multi-camera clip roll: the cut moves and nothing else does. Ordinary
//! clips trim. Option held (Alt elsewhere) does the other of the two.

use std::collections::HashMap;

use cutlass_editor::{Pointer, RollGesture, RollPlan, one_multicam, roll_gesture, touching};
use cutlass_model::{Micros, SegmentId};
use cutlass_session::{EditError, Request, RollError, TrimEdge};

use super::{PendingTrim, Shell, ShellError, locate};

type Spans = HashMap<SegmentId, (Micros, Micros)>;

impl Shell {
    /// The two clips whose cut a drag of this edge moves now, the earlier
    /// first. `None` when it trims the one clip.
    fn rolling(&self, id: &SegmentId, edge: TrimEdge) -> Option<(SegmentId, SegmentId)> {
        let draft = self.draft()?;
        let (left, right) = touching(draft, id, edge)?;
        let cameras = one_multicam(draft, &left, &right);
        (cameras != self.drag_keys.other_edge).then_some((left, right))
    }

    /// Whether a drag of this edge moves the cut it shares with the next
    /// clip, with the keys held now.
    #[must_use]
    pub fn edge_rolls(&self, id: &SegmentId, edge: TrimEdge) -> bool {
        self.rolling(id, edge).is_some()
    }

    /// Whether this edge is shared by two cuts of one multi-camera clip.
    /// `None` when no clip touches it.
    #[must_use]
    pub fn shared_edge(&self, id: &SegmentId, edge: TrimEdge) -> Option<bool> {
        let draft = self.draft()?;
        let (left, right) = touching(draft, id, edge)?;
        Some(one_multicam(draft, &left, &right))
    }

    /// Where the cut lands with the pointer at `x`, and every clip that
    /// changes with it. A transition that needs more room stops it.
    fn plan_roll(
        &self,
        (left, right): &(SegmentId, SegmentId),
        x: f64,
    ) -> Result<(RollPlan, Spans), ShellError> {
        self.refuse_locked(left)?;
        let gesture = RollGesture {
            left: left.clone(),
            right: right.clone(),
            pointer: Pointer {
                x: self.time_zero_x(x),
                y: 0.0,
            },
            scale: self.scale(),
            playhead: self.playhead,
            snap_threshold: self.snap_threshold(),
        };
        let mut plan = roll_gesture(self.session_draft()?, &gesture)
            .map_err(|_| ShellError::Unavailable("the drag could not be read".to_owned()))?;
        let request = |at: Micros| Request::RollCut {
            left_id: left.clone(),
            right_id: right.clone(),
            at,
        };
        let mut spans = self.spans_after(&request(plan.at));
        if let Err(EditError::Roll(RollError::Transition { limit, .. })) = spans {
            plan = RollPlan {
                at: limit,
                snapped: false,
            };
            spans = self.spans_after(&request(plan.at));
        }
        Ok((plan, spans.map_err(ShellError::Edit)?))
    }

    /// Show the cut under the pointer without writing the draft. False when
    /// the edge trims instead.
    pub(super) fn preview_roll(&mut self, id: &SegmentId, edge: TrimEdge, x: f64) -> bool {
        let Some(pair) = self.rolling(id, edge) else {
            return false;
        };
        self.pending_trim = self
            .plan_roll(&pair, x)
            .ok()
            .map(|(plan, spans)| PendingTrim {
                id: id.clone(),
                edge,
                time: plan.at,
                snapped: plan.snapped,
                spans,
            });
        true
    }

    /// Let go of a dragged edge: the cut rolls there, or the clip trims. A
    /// cut that has not moved is no edit.
    pub(super) fn drop_edge(
        &mut self,
        id: SegmentId,
        edge: TrimEdge,
        x: f64,
    ) -> Result<(), ShellError> {
        let Some(pair) = self.rolling(&id, edge) else {
            return self.trim_edge(id, edge, x);
        };
        let (plan, _) = self.plan_roll(&pair, x)?;
        let (left_id, right_id) = pair;
        let still = self
            .draft()
            .and_then(|draft| locate(draft, &right_id))
            .is_some_and(|(right, _)| right.target.start == plan.at);
        if still {
            return Ok(());
        }
        self.apply(Request::RollCut {
            left_id,
            right_id,
            at: plan.at,
        })?;
        self.reveal_playhead();
        Ok(())
    }
}
