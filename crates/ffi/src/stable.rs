//! Stabilize on a phone, split as captions are so the editor is never held
//! while the camera is measured: [`PhoneHost::steadying`] reads what to
//! measure on the editor's thread, [`PhoneSteadying::measure`] measures
//! and keeps the path on any thread, and [`PhoneHost::land_steadying`]
//! stores the level. The look and the job are `cutlass_eval`'s, as on the
//! desktop.

use std::path::PathBuf;

use cutlass_engine::ReaderFactory;
use cutlass_eval::{StableAsk, StableError};
use cutlass_session::{Request, SegmentId};

use crate::{FfiError, PhoneHost, clip};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

/// A clip whose camera is to be measured before it is steadied.
pub struct PhoneSteadying {
    segment_id: SegmentId,
    level: i64,
    ask: StableAsk,
    root: PathBuf,
    readers: ReaderFactory,
}

impl PhoneSteadying {
    /// Measure the clip's camera and keep the path in the project. Slow:
    /// run it off the editor's thread. `progress` hears the share done and
    /// stops the job by answering `false`.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why, or "stopped" when `progress` asked.
    pub fn measure(&self, progress: &mut dyn FnMut(f32) -> bool) -> Result<(), FfiError> {
        cutlass_eval::steady_clip(&self.readers, &self.ask, &self.root, progress).map_err(|error| {
            match error {
                StableError::Stopped => refused("stopped"),
                error => refused(format!("the clip could not be steadied: {error}")),
            }
        })
    }
}

impl PhoneHost {
    /// Clip `segment_id`'s Stabilize level, 0 when it is not steadied;
    /// `None` when it is not a video clip.
    #[must_use]
    pub fn stable_level(&self, segment_id: &SegmentId) -> Option<i64> {
        cutlass_editor::stable_level(self.draft(), segment_id)
    }

    /// Steady clip `segment_id` at `level` (1 cuts least, 2 recommended, 3
    /// most stable), or stop at 0. When its camera must be measured first,
    /// the draft is left as it is and the job to run is returned; else the
    /// level is stored now, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is not a video, is locked or
    /// has no file.
    pub fn steadying(
        &mut self,
        segment_id: &SegmentId,
        level: i64,
    ) -> Result<Option<PhoneSteadying>, FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        if self.stable_level(segment_id).is_none() {
            return Err(refused("only a video clip can be steadied"));
        }
        let level = level.clamp(0, cutlass_model::VideoStable::MOST_STABLE);
        if level > 0 {
            let root = self.root().to_path_buf();
            let ask = cutlass_eval::stable_ask(self.draft(), Some(&root), segment_id)
                .map_err(|error| refused(error.to_string()))?;
            if !cutlass_eval::camera_measured(&root, &ask) {
                return Ok(Some(PhoneSteadying {
                    segment_id: segment_id.clone(),
                    level,
                    ask,
                    root,
                    readers: self.preview.readers().clone(),
                }));
            }
        }
        self.store_stable(segment_id, level)?;
        Ok(None)
    }

    /// Store the level of `steadying`, measured: one undo step. Refused
    /// when the clip went meanwhile.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why; the draft is unchanged.
    pub fn land_steadying(&mut self, steadying: &PhoneSteadying) -> Result<(), FfiError> {
        if self.stable_level(&steadying.segment_id).is_none() {
            return Err(refused("the clip went while it was measured"));
        }
        self.store_stable(&steadying.segment_id, steadying.level)
    }

    fn store_stable(&mut self, segment_id: &SegmentId, level: i64) -> Result<(), FfiError> {
        if self.stable_level(segment_id) == Some(level) {
            return Ok(());
        }
        self.apply(
            self.revision(),
            &[Request::SetStable {
                segment_id: segment_id.clone(),
                level,
            }],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn a_photo_is_refused_and_a_video_is_measured_before_it_is_steadied() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let photo = host.append(&id).unwrap();
        assert_eq!(host.stable_level(&photo), None);
        assert!(host.steadying(&photo, 2).is_err());

        let movie = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            return;
        }
        let material = host.import(&movie).unwrap();
        let clip = host.append(&material).unwrap();
        assert_eq!(host.stable_level(&clip), Some(0));
        let job = host.steadying(&clip, 2).unwrap().expect("not measured yet");
        // Stopped at once: nothing is kept and the level waits.
        assert!(job.measure(&mut |_| false).is_err());
        assert_eq!(host.stable_level(&clip), Some(0));
        host.land_steadying(&job).unwrap();
        assert_eq!(host.stable_level(&clip), Some(2));
        host.undo().unwrap();
        assert_eq!(host.stable_level(&clip), Some(0));
        assert!(host.steadying(&clip, 0).unwrap().is_none());
    }
}
