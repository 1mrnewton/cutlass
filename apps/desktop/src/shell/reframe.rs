//! Auto reframe on the selected clip: store its shape and settings, and
//! find where its subject is as a job when the project has no track for
//! its file yet. The track goes into the project's
//! `Resources/video_reframe`, and the preview and export cut the clip
//! around its subject as soon as the job lands. Another shape or setting,
//! a trim or a split reuses the track, since it covers the whole file.

use cutlass_ai::AiModel;
use cutlass_eval::{ReframeAsk, reframe_ask};
use cutlass_model::{Draft, MaterialRef, Micros, Reframe, Segment, SegmentId};
use cutlass_session::Request;
use cutlass_store::load_subject_path;

use super::enhance::ai_model_dir;
use super::{Landing, Shell, ShellError};

/// The job's label, which the inspector looks for to show its progress.
pub(crate) const REFRAME_JOB: &str = "Auto reframe";

impl Shell {
    /// The selected clip, when it is a movie that can be reframed.
    fn reframe_segment(&self) -> Result<SegmentId, ShellError> {
        let refusal = "only a video clip can be reframed";
        let segment_id = self.picture_segment(refusal)?;
        let draft = self.session_draft()?;
        let movie = super::placed(draft, &segment_id).is_some_and(|(segment, _)| {
            matches!(
                draft.materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Video(video)) if video.kind != "photo"
            )
        });
        if !movie {
            return Err(ShellError::Unavailable(refusal.to_owned()));
        }
        Ok(segment_id)
    }

    /// Cut the selected clip to `ratio`, one of [`Reframe::RATIOS`], around
    /// its subject with `stability` (1 Flexible, 2 Default, 3 Stable) and
    /// `speed` (1 Fast, 2 Default, 3 Slow), or stop with an empty ratio. A
    /// clip whose subject the project has not found yet is searched as a
    /// job first; the setting is stored straight away, in one undo step,
    /// and the cut shows once the job lands.
    pub fn set_reframe(
        &mut self,
        ratio: &str,
        stability: i64,
        speed: i64,
    ) -> Result<(), ShellError> {
        let segment_id = self.reframe_segment()?;
        self.refuse_locked(&segment_id)?;
        if !ratio.is_empty() {
            self.find_subject(&segment_id)?;
        }
        self.apply(Request::SetReframe {
            segment_id,
            ratio: ratio.to_owned(),
            stability,
            speed,
        })
    }

    /// Start a job finding clip `segment_id`'s subject when the project
    /// has no track for it.
    fn find_subject(&mut self, segment_id: &SegmentId) -> Result<(), ShellError> {
        let root = self.path.clone().ok_or_else(|| {
            ShellError::Unavailable("save the project before reframing a clip".to_owned())
        })?;
        let draft = self.session_draft()?;
        let ask = reframe_ask(draft, Some(&root), segment_id)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        if self.reframe_progress().is_some() || load_subject_path(&root, &ask.key()).is_some() {
            return Ok(());
        }
        self.start_subjects(root, ask)
    }

    /// Find `ask`'s subject on a job, which keeps the track and redraws the
    /// preview when it lands. The GPU is used when this build has one.
    fn start_subjects(
        &mut self,
        root: std::path::PathBuf,
        ask: ReframeAsk,
    ) -> Result<(), ShellError> {
        if !ai_model_dir(AiModel::Depth)
            .join(AiModel::Depth.weights())
            .is_file()
        {
            return Err(ShellError::Unavailable(format!(
                "the {REFRAME_JOB} model is not on this machine"
            )));
        }
        let readers = self.readers.clone();
        self.start_job(REFRAME_JOB, move |progress| {
            let compute = crate::gpu_trust::compute();
            let found = cutlass_ai::depth::make_subject(
                &readers,
                &ai_model_dir,
                compute,
                &ask,
                &root,
                progress,
            )
            .map_err(|error| match error {
                cutlass_ai::JobError::Stopped => None,
                cutlass_ai::JobError::Failed(reason) => Some(reason),
            });
            let landing: Landing = Box::new(move |shell: &mut Shell| match found {
                Ok(()) => {
                    shell.redraw_preview();
                    Ok(())
                }
                Err(None) => Ok(()),
                Err(Some(reason)) => {
                    cutlass_logger::error!("{REFRAME_JOB}: {reason}");
                    Err(ShellError::Unavailable(format!(
                        "the clip's subject could not be found: {reason}"
                    )))
                }
            });
            landing
        })
    }

    /// What `read` finds in the open draft with clip `segment_id` cropped as
    /// it is drawn at `time`, to its window when it is reframed: where its
    /// masks and cut-out are measured. `None` when the clip is gone.
    pub(super) fn as_drawn<T>(
        &self,
        segment_id: &SegmentId,
        time: Micros,
        read: impl FnOnce(&Draft, &Segment) -> T,
    ) -> Option<T> {
        let (draft, revision) = (self.draft()?, self.revision()?);
        let mut cut = self.cut_draft.borrow_mut();
        let draft = cut.at(draft, revision, self.path.as_deref(), segment_id, time);
        let (segment, _) = super::placed(draft, segment_id)?;
        Some(read(draft, segment))
    }

    /// The selected clip's Auto reframe, `None` when it is off.
    #[must_use]
    pub fn reframe(&self) -> Option<Reframe> {
        let draft = self.draft()?;
        let segment_id = self.selected()?;
        let (segment, _) = super::placed(draft, segment_id)?;
        match draft.materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Video(video)) => video.reframe(),
            _ => None,
        }
    }

    /// How far the Auto reframe job is, 0 to 1, while one runs.
    #[must_use]
    pub fn reframe_progress(&self) -> Option<f32> {
        self.job()
            .filter(|job| job.label == REFRAME_JOB)
            .map(|job| job.fraction.unwrap_or(0.0))
    }
}

#[cfg(test)]
mod tests;
