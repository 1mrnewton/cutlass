//! Live snapping for the phones' timeline drags.

use std::sync::Arc;

use cutlass_ffi::{Micros, SegmentId};

use crate::{Editor, EditorError};

/// One drag's snapping, taken when the drag starts, for
/// [`StripTouch`](crate::strip_touch::StripTouch) to ask on every finger move
/// without waiting on the editor.
#[derive(uniffi::Object)]
pub struct DragSnap {
    pub(crate) snap: Arc<cutlass_ffi::DragSnap>,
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
