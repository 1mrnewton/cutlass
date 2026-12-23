//! Live snapping for the phones' timeline drags.

use std::sync::Arc;

use cutlass_ffi::{Micros, SegmentId};

use crate::{Editor, EditorError};

/// Where a dragged clip or edge sits, and the snap line it is pulled to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct SnapLook {
    /// A moved clip's start, or a trimmed edge's time.
    pub time_us: i64,
    /// Where to draw the snap line; `None` when nothing is near.
    pub line_us: Option<i64>,
}

/// One drag's snapping, taken when the drag starts. Asking it does not wait
/// on the editor, so a phone asks on every finger move, or gives it to its
/// [`StripTouch`](crate::strip_touch::StripTouch).
#[derive(uniffi::Object)]
pub struct DragSnap {
    pub(crate) snap: Arc<cutlass_ffi::DragSnap>,
}

#[uniffi::export]
impl DragSnap {
    /// Where the clip starts, or the edge sits, with the finger at
    /// `time_us` and the playhead at `playhead_us`.
    #[must_use]
    pub fn at(&self, time_us: i64, playhead_us: i64) -> SnapLook {
        let look = self.snap.at(Micros(time_us), Micros(playhead_us));
        SnapLook {
            time_us: look.time.0,
            line_us: look.line.map(|line| line.0),
        }
    }
}

#[uniffi::export]
impl Editor {
    /// Snapping for a drag of a clip that starts now: moving the whole clip
    /// when `edge` is `None`, else trimming its start (`true`) or end edge.
    /// A target within `snap_us` pulls it.
    pub fn drag_snap(
        &self,
        clip_id: String,
        edge: Option<bool>,
        snap_us: i64,
    ) -> Result<Arc<DragSnap>, EditorError> {
        let snap = self
            .run(move |host| host.drag_snap(&SegmentId::new(clip_id), edge, Micros(snap_us)))?
            .map_err(EditorError::from)?;
        Ok(Arc::new(DragSnap {
            snap: Arc::new(snap),
        }))
    }
}
