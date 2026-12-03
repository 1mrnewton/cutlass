//! Stabilize for the phones: the level, and steadying, which measures the
//! camera first when the project has not yet.

use std::sync::Arc;

use cutlass_ffi::SegmentId;

use crate::{Editor, EditorError};

/// How far a long job is. `fraction` hears the share done, 0 to 1;
/// returning false stops the job.
#[uniffi::export(with_foreign)]
pub trait JobProgress: Send + Sync {
    fn fraction(&self, done: f32) -> bool;
}

#[uniffi::export]
impl Editor {
    /// The clip's Stabilize level, 0 when it is not steadied; nil when it
    /// is not a video clip.
    pub fn stable_level(&self, clip_id: String) -> Result<Option<i64>, EditorError> {
        self.run(move |host| host.stable_level(&SegmentId::new(clip_id)))
    }

    /// Steady the clip at `level` (1 cuts least, 2 recommended, 3 most
    /// stable), or stop at 0: one undo step. A clip the project has not
    /// measured is measured first, which is slow: call it off the main
    /// thread. The editor answers other calls meanwhile; a stopped job
    /// changes nothing.
    pub fn stabilize(
        &self,
        clip_id: String,
        level: i64,
        progress: Arc<dyn JobProgress>,
    ) -> Result<(), EditorError> {
        let segment = SegmentId::new(clip_id);
        let Some(job) = self.run(move |host| host.steadying(&segment, level))?? else {
            return Ok(());
        };
        job.measure(&mut |done| progress.fraction(done))?;
        self.run(move |host| host.land_steadying(&job))??;
        Ok(())
    }
}
