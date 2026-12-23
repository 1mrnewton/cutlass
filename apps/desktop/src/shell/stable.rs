//! Steadying the selected clip: store its level, and measure its camera
//! once as a job when the project keeps no path for it yet. The path is
//! written to the project's `Resources/video_stable` by the job, and the
//! preview draws the clip steadied as soon as it lands. Changing the level
//! of a measured clip plans again without measuring.
//!
//! A clip steadied some other way, by the assistant, over `cutlass mcp` or in
//! a project made on another machine, and one whose path no longer fits, as
//! when the project's frame rate or the file changed, is measured by
//! [`Shell::sweep_cameras`] once no job runs.

use std::path::{Path, PathBuf};

use cutlass_eval::{
    StableAsk, StableError, camera_measured, missing_cameras, stable_ask, stable_key, steady_clip,
};
use cutlass_model::{MaterialRef, SegmentId};
use cutlass_session::Request;

use super::unmade::Maker;
use super::{Landing, Shell, ShellError};
use crate::jobs::Progress;

/// The job's label, which the inspector looks for to show its progress.
pub(crate) const STABILIZE_JOB: &str = "Stabilize";

/// The key a clip whose job failed is remembered by, so a sweep does not
/// start it again.
pub(super) fn failure_key(ask: &StableAsk) -> String {
    format!("camera {:?}", stable_key(ask))
}

impl Maker {
    /// Measure `ask`'s camera into the project.
    pub(super) fn camera(
        &self,
        ask: &StableAsk,
        progress: &Progress,
    ) -> Result<(), Option<String>> {
        progress.stage("Processing");
        steady_clip(&self.readers, ask, &self.root, &mut |done| {
            progress.fraction(done);
            !progress.cancelled()
        })
        .map_err(|error| match error {
            StableError::Stopped => None,
            error => Some(error.to_string()),
        })
    }
}

impl Shell {
    /// Start measuring the first steadied clip the project has no path for,
    /// as [`Self::sweep_mattes`] does for mattes, which it is called from
    /// once nothing else is missing. One that failed is not tried again.
    pub(super) fn sweep_cameras(&mut self, root: &Path) {
        let Some(ask) = self.draft().and_then(|draft| {
            missing_cameras(draft, root, None)
                .into_iter()
                .map(|missing| missing.ask)
                .find(|ask| !self.matte_failed.contains(&failure_key(ask)))
        }) else {
            return;
        };
        let tried = failure_key(&ask);
        if let Err(error) = self.start_camera(root.to_path_buf(), ask) {
            self.matte_failed.insert(tried);
            cutlass_logger::warn!("{STABILIZE_JOB}: {error}");
        }
    }

    /// Measure `ask`'s camera on a job, which redraws the preview when it
    /// lands.
    fn start_camera(&mut self, root: PathBuf, ask: StableAsk) -> Result<(), ShellError> {
        let tried = failure_key(&ask);
        let maker = self.maker(root);
        self.start_job(STABILIZE_JOB, move |progress| {
            let measured = maker.camera(&ask, progress);
            let landing: Landing = Box::new(move |shell: &mut Shell| match measured {
                Ok(()) => {
                    shell.redraw_preview();
                    Ok(())
                }
                Err(None) => Ok(()),
                Err(Some(reason)) => {
                    shell.matte_failed.insert(tried);
                    Err(ShellError::Unavailable(format!(
                        "the clip could not be steadied: {reason}"
                    )))
                }
            });
            landing
        })
    }

    /// The selected clip, when it is a movie that can be steadied.
    fn stable_segment(&self) -> Result<SegmentId, ShellError> {
        let segment_id = self.picture_segment("only a video clip can be steadied")?;
        let draft = self.session_draft()?;
        let movie = super::placed(draft, &segment_id).is_some_and(|(segment, _)| {
            matches!(
                draft.materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Video(video)) if video.kind != "photo"
            )
        });
        if !movie {
            return Err(ShellError::Unavailable(
                "only a video clip can be steadied".to_owned(),
            ));
        }
        Ok(segment_id)
    }

    /// Steady the selected clip at `level` (1 cuts least, 2 recommended,
    /// 3 most stable), or stop steadying it at 0. A clip the project has
    /// not measured yet is measured as a job first; the level is stored
    /// straight away, in one undo step, and the clip shows steadied once
    /// the job lands.
    pub fn set_stable(&mut self, level: i64) -> Result<(), ShellError> {
        let segment_id = self.stable_segment()?;
        self.refuse_locked(&segment_id)?;
        if level > 0 {
            let root = self.path.clone().ok_or_else(|| {
                ShellError::Unavailable("save the project before steadying a clip".to_owned())
            })?;
            let ask = stable_ask(self.session_draft()?, Some(&root), &segment_id)
                .map_err(|error| ShellError::Unavailable(error.to_string()))?;
            if !camera_measured(&root, &ask) {
                self.start_camera(root, ask)?;
            }
        }
        self.apply(Request::SetStable {
            segment_id,
            level: level.max(0),
        })
    }

    /// The selected clip's level, 0 when it is not steadied.
    #[must_use]
    pub fn stable_level(&self) -> i64 {
        self.draft()
            .zip(self.selected())
            .and_then(|(draft, segment_id)| cutlass_editor::stable_level(draft, segment_id))
            .unwrap_or(0)
    }

    /// How far the steadying job is, 0 to 1, while one runs.
    #[must_use]
    pub fn stable_progress(&self) -> Option<f32> {
        self.job()
            .filter(|job| job.label == STABILIZE_JOB)
            .map(|job| job.fraction.unwrap_or(0.0))
    }
}

#[cfg(test)]
mod tests;
