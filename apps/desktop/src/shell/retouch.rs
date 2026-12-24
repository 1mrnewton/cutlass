//! Retouch on the selected clip: its skin sliders, stored as the adjust
//! sliders are, and the job that finds the faces they touch up. The faces
//! are found once for the clip's whole file with the face detector and kept
//! in the project's `Resources/video_faces`; the preview and export touch
//! up the skin inside them as soon as the job lands. The search starts when
//! the Retouch page opens on the clip, or with its first slider. Another
//! slider, a key, a trim or a split needs no new search.
//!
//! A slider set some other way, by the assistant, over `cutlass mcp` or in
//! a project made on another machine, has its faces found by
//! [`Shell::sweep_faces`] once no job runs. The face detector is YuNet
//! (MIT, 230 KB); without it the sliders are stored and the page offers its
//! download.

use std::path::Path;

use cutlass_effects::{Skin, SkinKey, segment_skin_at};
use cutlass_eval::{FacesAsk, FacesFound, faces_ask, faces_found, kept_faces, missing_faces};
use cutlass_model::{MaterialId, MaterialRef, SegmentId};
use cutlass_picks::models::{FACE_DOWNLOAD, PickModel};
use cutlass_session::Request;
use cutlass_vision::{Detector, Part};

use super::select::{detect_model_dir, load_detector};
use super::speech_model::fetch_model;
use super::unmade::Maker;
use super::{KeyedSetting, Landing, Shell, ShellError};
use crate::jobs::Progress;

/// The job's label, which the Retouch page looks for to show its progress.
pub(crate) const RETOUCH_JOB: &str = "Finding faces";

/// The face detector download's label.
const FACE_MODEL_JOB: &str = "Download the face detector";

/// The key a search whose job failed is remembered by, so a sweep does not
/// start it again.
pub(super) fn failure_key(ask: &FacesAsk) -> String {
    format!("faces {:?}", ask.key())
}

/// Whether the face detector is on this machine.
#[must_use]
pub fn face_detector_here() -> bool {
    detect_model_dir()
        .join(cutlass_vision::FACE_WEIGHTS)
        .is_file()
}

/// What the Retouch page says before the face detector downloads; the
/// button under it is the yes. `None` when it is here.
#[must_use]
pub fn face_model_question() -> Option<String> {
    if face_detector_here() {
        return None;
    }
    cutlass_picks::models::question(
        "Retouch",
        &[PickModel::Detect(Part::Face)],
        &Shell::home().models(),
    )
}

/// The stage of a job that loads the detector.
pub(super) const LOADING_DETECTOR: &str = "Loading the face detector";

impl Maker {
    /// Find `ask`'s faces with `detector` and keep them in the project.
    pub(super) fn faces(
        &self,
        detector: &Detector,
        ask: &FacesAsk,
        progress: &Progress,
    ) -> Result<(), Option<String>> {
        progress.stage("Finding faces");
        let started = std::time::Instant::now();
        cutlass_vision::keep_faces(&self.readers, detector, ask, &self.root, &mut |done| {
            progress.fraction(done);
            !progress.cancelled()
        })
        .map(|faces| {
            cutlass_logger::info!(
                "{RETOUCH_JOB}: {} samples in {:.1?}",
                faces.track.samples.len(),
                started.elapsed()
            );
        })
        .map_err(|error| match error {
            cutlass_vision::EnhanceJobError::Stopped => None,
            other => Some(other.to_string()),
        })
    }
}

impl Shell {
    /// The selected clip, when it is a movie or a photo, which can be
    /// retouched.
    fn retouch_segment(&self) -> Result<SegmentId, ShellError> {
        let refusal = "only a video or photo clip can be retouched";
        let segment_id = self.picture_segment(refusal)?;
        let draft = self.session_draft()?;
        let picture = super::placed(draft, &segment_id).is_some_and(|(segment, _)| {
            matches!(
                draft.materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Video(video)) if !video.is_model()
            )
        });
        if !picture {
            return Err(ShellError::Unavailable(refusal.to_owned()));
        }
        Ok(segment_id)
    }

    /// The selected clip's skin sliders at the playhead, keyed ones as
    /// keyed; `None` when it is not a movie or a photo.
    #[must_use]
    pub fn skin(&self) -> Option<Skin> {
        let draft = self.draft()?;
        let segment_id = self.selected()?;
        let (segment, _) = super::placed(draft, segment_id)?;
        match draft.materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Video(video)) if !video.is_model() => {
                Some(segment_skin_at(draft, segment, self.playhead))
            }
            _ => None,
        }
    }

    /// Set skin slider `key` on the selected clip to `value`, 0 to 1; 0
    /// takes it off. A keyed slider is keyed at the playhead. The clip's
    /// faces are found as a job first when the project has none for it and
    /// the detector is here; the slider is stored straight away, in one
    /// undo step, and shows once the job lands.
    pub fn set_skin(&mut self, key: SkinKey, value: f64) -> Result<(), ShellError> {
        let segment_id = self.retouch_segment()?;
        self.refuse_locked(&segment_id)?;
        if value > 0.0 {
            self.find_faces(&segment_id)?;
        }
        if let Some(keyed) = self.key_setting_here(KeyedSetting::Skin(key), vec![value]) {
            return self.apply(keyed);
        }
        let material_id = MaterialId::new(self.fresh("skin"));
        self.apply(Request::SetSkin {
            segment_id,
            material_id,
            key: key.kind().to_owned(),
            value,
        })
    }

    /// The Retouch page shows the selected clip: find its faces now, as
    /// the phones do, so the sliders act the moment one moves and a clip
    /// with no face says so. Called while the page shows; the search is
    /// started once for a clip, so one the user stopped waits for a slider.
    /// It waits for a running job and for the face detector's download.
    pub fn open_retouch(&mut self) {
        let Some(selected) = self.selected().cloned() else {
            self.retouch_opened = None;
            return;
        };
        if self.retouch_opened.as_ref() == Some(&selected)
            || self.job.is_some()
            || !face_detector_here()
        {
            return;
        }
        self.retouch_opened = Some(selected.clone());
        // A clip that cannot be retouched, or a project not saved yet, has
        // nothing to find; the sliders say why when one is moved.
        if self.retouch_segment().is_ok() {
            let _ = self.find_faces(&selected);
        }
    }

    /// The Retouch page went away: the next time it shows, it looks again.
    pub fn leave_retouch(&mut self) {
        self.retouch_opened = None;
    }

    /// Start a job finding clip `segment_id`'s faces when the project has
    /// none for it, no job runs and the detector is here. A running job
    /// leaves it to the sweep after it.
    fn find_faces(&mut self, segment_id: &SegmentId) -> Result<(), ShellError> {
        let root = self.path.clone().ok_or_else(|| {
            ShellError::Unavailable("save the project before retouching a clip".to_owned())
        })?;
        let draft = self.session_draft()?;
        let ask = faces_ask(draft, Some(&root), segment_id)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        if !face_detector_here()
            || self.job.is_some()
            || kept_faces(&root, &ask).is_some()
            || self.matte_failed.contains(&failure_key(&ask))
        {
            return Ok(());
        }
        self.start_faces(root, ask)
    }

    /// Find `ask`'s faces on a job, which keeps them and redraws the
    /// preview when it lands.
    fn start_faces(&mut self, root: std::path::PathBuf, ask: FacesAsk) -> Result<(), ShellError> {
        if !face_detector_here() {
            return Err(ShellError::Unavailable(
                "the face detector is not on this machine".to_owned(),
            ));
        }
        let at = self
            .detectors
            .iter()
            .position(|detector| detector.part() == Part::Face);
        let loaded = at.map(|at| self.detectors.swap_remove(at));
        let tried = failure_key(&ask);
        let maker = self.maker(root);
        self.start_job(RETOUCH_JOB, move |progress| {
            let detector = match loaded {
                Some(detector) => Ok(detector),
                None => {
                    progress.stage(LOADING_DETECTOR);
                    load_detector(Part::Face)
                }
            };
            let (detector, found) = match detector {
                Ok(detector) => {
                    let found = maker.faces(&detector, &ask, progress);
                    (Some(detector), found)
                }
                Err(error) => (None, Err(Some(error.to_string()))),
            };
            let landing: Landing = Box::new(move |shell: &mut Shell| {
                if let Some(detector) = detector {
                    shell.detectors.push(detector);
                }
                match found {
                    Ok(()) => {
                        shell.redraw_preview();
                        Ok(())
                    }
                    Err(None) => Ok(()),
                    Err(Some(reason)) => {
                        cutlass_logger::error!("{RETOUCH_JOB}: {reason}");
                        shell.matte_failed.insert(tried);
                        Err(ShellError::Unavailable(format!(
                            "the clip's faces could not be found: {reason}"
                        )))
                    }
                }
            });
            landing
        })
    }

    /// Start finding the faces of the first retouched clip the project
    /// lacks them for, as [`Self::sweep_mattes`] does for mattes, which it
    /// is called from once nothing else is missing. A search that could not
    /// be started, or whose job failed, is not tried again.
    pub(super) fn sweep_faces(&mut self, root: &Path) {
        let Some(ask) = self.missing_faces(root) else {
            return;
        };
        let tried = failure_key(&ask);
        if let Err(error) = self.start_faces(root.to_path_buf(), ask) {
            self.matte_failed.insert(tried);
            cutlass_logger::warn!("{RETOUCH_JOB}: {error}");
        }
    }

    /// The first retouched clip's faces the project lacks, when the
    /// detector is here, leaving out those that failed before.
    fn missing_faces(&self, root: &Path) -> Option<FacesAsk> {
        if !face_detector_here() {
            return None;
        }
        missing_faces(self.draft()?, root, None)
            .into_iter()
            .map(|missing| missing.ask)
            .find(|ask| !self.matte_failed.contains(&failure_key(ask)))
    }

    /// What the selected clip's face search came to, for the Retouch page
    /// to say when the clip has no face; `None` when it cannot be
    /// retouched or the project is not saved.
    #[must_use]
    pub fn faces_found(&self) -> Option<FacesFound> {
        let root = self.path.as_deref()?;
        let ask = faces_ask(self.draft()?, Some(root), self.selected()?).ok()?;
        Some(faces_found(root, &ask))
    }

    /// How far the face search is, 0 to 1, while one runs.
    #[must_use]
    pub fn retouch_progress(&self) -> Option<f32> {
        self.job()
            .filter(|job| job.label == RETOUCH_JOB)
            .map(|job| job.fraction.unwrap_or(0.0))
    }

    /// Download the face detector into the `Models` folder as a job. Ask
    /// the user first ([`face_model_question`]). A retouched clip waiting
    /// for it has its faces found once it lands.
    pub fn download_face_model(&mut self) -> Result<(), ShellError> {
        if face_detector_here() {
            return Ok(());
        }
        let root = Shell::home().models();
        self.start_app_job(FACE_MODEL_JOB, move |progress| {
            progress.stage("Downloading the model");
            let result = fetch_model(&FACE_DOWNLOAD, &root, progress).and_then(|published| {
                cutlass_picks::models::install(
                    &FACE_DOWNLOAD,
                    &published,
                    &root.join(FACE_DOWNLOAD.folder),
                )
            });
            Box::new(move |shell: &mut Shell| match result {
                Ok(()) => {
                    shell.set_notice("The face detector is ready");
                    shell.matte_swept = None;
                    Ok(())
                }
                Err(message) => Err(ShellError::Unavailable(format!(
                    "the face detector did not download: {message}"
                ))),
            })
        })
    }

    /// How far the face detector's download is, 0 to 1, while it runs.
    #[must_use]
    pub fn face_model_progress(&self) -> Option<f32> {
        self.job()
            .filter(|job| job.label == FACE_MODEL_JOB)
            .map(|job| job.fraction.unwrap_or(0.0))
    }
}

#[cfg(test)]
mod tests;
