//! AI remove on the selected clip: store what to take out, and make the
//! filled video as a job when the project has none for it yet. The filled
//! video goes into the project's `Resources/video_removed`, and the preview
//! and export draw the clip from it as soon as the job lands.
//!
//! What to remove is picked exactly as Custom removal picks what to keep,
//! by clicks (Select object) or by painting (Paint by hand), with the same
//! tools on the preview; [`PickFor`] says which of the two the picks go to.
//! The job follows the picks through the clip with Custom removal's
//! follower, borrows what other frames show behind the object, and has
//! LaMa invent the rest.

use std::path::{Path, PathBuf};

use cutlass_download::ModelFile;
use cutlass_effects::{Pick, Removal, segment_removal};
use cutlass_eval::{RemoveAsk, removal_ask, removal_ask_with};
use cutlass_model::{MaterialId, Micros, SegmentId};
use cutlass_session::Request;
use cutlass_store::find_removed;
use cutlass_vision::{INPAINT_SOURCE, INPAINT_WEIGHTS, Inpainter, prepare_inpaint, remove_clip};

use super::enhance::model_dir;
use super::matting::{
    FOLLOW_DOWNLOAD, FOLLOW_FOLDER, FOLLOW_WEIGHTS, PickRow, follow_model_here, install_weights,
    load_follower, merge_pick, stopped_or,
};
use super::speech_model::fetch_model;
use super::{Landing, Shell, ShellError};

/// The job's label, which the inspector looks for to show its progress.
pub(crate) const REMOVE_JOB: &str = "AI remove";

/// The model download's label.
const REMOVE_MODEL_JOB: &str = "Download the AI remove models";

/// The folder in `Models` holding the fill model.
pub(super) const INPAINT_FOLDER: &str = "inpaint";

/// big-lama as its authors publish it (Samsung AI Center, Apache-2.0),
/// the zip of the checkpoint from the Hugging Face copy at a pinned
/// commit, checked by its SHA-256. [`prepare_inpaint`] takes the generator
/// out of it into [`INPAINT_WEIGHTS`], and the zip goes.
pub(super) const INPAINT_DOWNLOAD: ModelFile = ModelFile {
    folder: INPAINT_FOLDER,
    file: INPAINT_SOURCE,
    url: "https://huggingface.co/smartywu/big-lama/resolve/\
          05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9/big-lama.zip",
    sha256: "f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6",
    bytes: 381_428_720,
};

/// The fill model Cutlass used before LaMa, taken out once LaMa is ready.
const OLD_INPAINT_WEIGHTS: &str = "migan_512_places2.pt";

/// Which tool the preview's picks and brush strokes go to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PickFor {
    /// Remove BG's Custom removal: what to keep.
    #[default]
    Matting,
    /// AI remove: what to take out.
    Removal,
}

/// Whether the fill model is on this machine.
#[must_use]
pub fn inpaint_model_here() -> bool {
    model_dir(INPAINT_FOLDER, INPAINT_WEIGHTS)
        .join(INPAINT_WEIGHTS)
        .is_file()
}

/// Whether both models AI remove needs are on this machine.
#[must_use]
pub fn remove_models_here() -> bool {
    follow_model_here() && inpaint_model_here()
}

/// What the page says before AI remove's models download; the button
/// under it is the yes.
#[must_use]
pub fn remove_model_question() -> String {
    let mut parts = Vec::new();
    if !follow_model_here() {
        parts.push("SAM 2.1 tiny to follow the object (156 MB, from Hugging Face, Apache-2.0)");
    }
    if !inpaint_model_here() {
        parts.push("LaMa to fill where it was (381 MB, from Hugging Face, Apache-2.0)");
    }
    format!(
        "AI remove needs {}, downloaded into Cutlass's Models folder.",
        parts.join(" and ")
    )
}

/// What a filled video is made from, as one string, to remember a failed
/// job by.
fn failure_key(ask: &RemoveAsk) -> String {
    format!("remove {:?} {:?}", ask.key(), ask.range)
}

/// Add the filled video each clip in `draft` and its compound clips draws
/// from to `keep`. `false` when that cannot be told for some clip.
fn used_removed(draft: &cutlass_model::Draft, root: &Path, keep: &mut Vec<PathBuf>) -> bool {
    for segment in draft.tracks.iter().flat_map(|track| &track.segments) {
        if !segment_removal(draft, segment).is_some_and(|removal| removal.ready()) {
            continue;
        }
        // A file that is gone may not even name a filled video: keep them
        // all.
        let Ok(ask) = removal_ask(draft, Some(root), &segment.id) else {
            return false;
        };
        if !ask.source.is_file() {
            return false;
        }
        if let Some((path, _)) = find_removed(root, &ask.key(), &ask.range) {
            keep.push(path);
        }
    }
    draft
        .materials
        .drafts
        .iter()
        .all(|compound| match &compound.draft {
            Some(inner) => used_removed(inner, root, keep),
            None => compound.draft_file_path.is_empty(),
        })
}

impl Shell {
    /// Which tool the preview's picks and strokes go to.
    #[must_use]
    pub fn pick_for(&self) -> PickFor {
        self.pick_for
    }

    /// The selected clip's AI remove settings, when it has some.
    #[must_use]
    pub fn removal(&self) -> Option<Removal> {
        let draft = self.draft()?;
        let segment_id = self.selected()?;
        let (segment, _) = super::placed(draft, segment_id)?;
        segment_removal(draft, segment)
    }

    /// Whether the selected clip's filled video is in the project.
    #[must_use]
    pub fn removed_made(&self) -> bool {
        let (Some(draft), Some(root), Some(segment_id)) =
            (self.draft(), self.path.as_deref(), self.selected())
        else {
            return false;
        };
        removal_ask(draft, Some(root), segment_id)
            .ok()
            .is_some_and(|ask| find_removed(root, &ask.key(), &ask.range).is_some())
    }

    /// How far the AI remove job is, 0 to 1, while one runs.
    #[must_use]
    pub fn remove_progress(&self) -> Option<f32> {
        self.job()
            .filter(|job| job.label == REMOVE_JOB)
            .map(|job| job.fraction.unwrap_or(0.0))
    }

    /// How far AI remove's model download is, 0 to 1, while one runs.
    #[must_use]
    pub fn remove_model_progress(&self) -> Option<f32> {
        self.job()
            .filter(|job| job.label == REMOVE_MODEL_JOB)
            .map(|job| job.fraction.unwrap_or(0.0))
    }

    /// Start picking what to remove from the selected clip, on the frame
    /// under the playhead.
    pub fn start_removal_picking(&mut self) -> Result<(), ShellError> {
        self.start_picking()?;
        self.pick_for = PickFor::Removal;
        Ok(())
    }

    /// Start painting what to remove on the selected clip's frame under the
    /// playhead.
    pub fn start_removal_painting(&mut self) -> Result<(), ShellError> {
        self.start_painting()?;
        self.pick_for = PickFor::Removal;
        Ok(())
    }

    /// Take AI remove off the selected clip, with its picks.
    pub fn clear_removal(&mut self) -> Result<(), ShellError> {
        let segment_id = self.matting_segment()?;
        self.refuse_locked(&segment_id)?;
        if self.removal().is_none() {
            return Ok(());
        }
        self.put_removal(segment_id, None, Vec::new())
    }

    /// Set how far the selected clip's hole grows, 0 to 1. The filled video
    /// is made again.
    pub fn set_removal_grow(&mut self, grow: f64) -> Result<(), ShellError> {
        let segment_id = self.matting_segment()?;
        self.refuse_locked(&segment_id)?;
        let Some(removal) = self.removal() else {
            return Err(ShellError::Unavailable(
                "pick something to remove first".to_owned(),
            ));
        };
        self.put_removal(
            segment_id,
            Some(Removal {
                grow: grow.clamp(0.0, 1.0),
                ..removal
            }),
            Vec::new(),
        )
    }

    /// The selected clip's AI remove picks in the order they are in the
    /// clip, as [`Self::picks_listed`] lists Custom removal's.
    #[must_use]
    pub fn removal_picks_listed(&self) -> Vec<PickRow> {
        let (Some(draft), Some(segment_id)) = (self.draft(), self.selected()) else {
            return Vec::new();
        };
        let Some((segment, _)) = super::placed(draft, segment_id) else {
            return Vec::new();
        };
        let Some(removal) = segment_removal(draft, segment) else {
            return Vec::new();
        };
        let map = cutlass_engine::placement_of(draft, segment).ok();
        removal
            .picks
            .iter()
            .map(|pick| PickRow {
                frame: pick.frame,
                at: map
                    .as_ref()
                    .and_then(|map| cutlass_engine::timeline_for_source(map, pick.frame)),
                clicks: pick.clicks.len(),
                strokes: pick.brushes.len(),
            })
            .collect()
    }

    /// Take the selected clip's AI remove pick on source frame `frame` out,
    /// as one undo step. With none left, AI remove comes off.
    pub fn remove_removal_pick(&mut self, frame: Micros) -> Result<(), ShellError> {
        let segment_id = self.matting_segment()?;
        self.refuse_locked(&segment_id)?;
        let Some(mut removal) = self.removal() else {
            return Err(ShellError::Unavailable(
                "the clip has no AI remove".to_owned(),
            ));
        };
        let before = removal.picks.len();
        removal.picks.retain(|pick| pick.frame != frame);
        if removal.picks.len() == before {
            return Err(ShellError::Unavailable("no pick on that frame".to_owned()));
        }
        let removal = removal.ready().then_some(removal);
        self.put_removal(segment_id, removal, Vec::new())
    }

    /// Make the selected clip's filled video again when the project lacks
    /// it, as after a wider trim or a job that failed.
    pub fn make_removed(&mut self) -> Result<(), ShellError> {
        let segment_id = self.matting_segment()?;
        if let (Some(draft), Some(root)) = (self.draft(), self.path.as_deref())
            && let Ok(ask) = removal_ask(draft, Some(root), &segment_id)
        {
            self.matte_failed.remove(&failure_key(&ask));
        }
        self.ensure_removed(&segment_id)
    }

    /// Add `pick` to `segment_id`'s AI remove, merged with one on the same
    /// frame, and fill the clip again. `before` goes in the same undo step.
    pub(super) fn add_removal_pick(
        &mut self,
        segment_id: SegmentId,
        pick: Pick,
        before: Vec<Request>,
    ) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let mut removal = super::placed(draft, &segment_id)
            .and_then(|(segment, _)| segment_removal(draft, segment))
            .unwrap_or_default();
        merge_pick(&mut removal.picks, pick);
        if !removal.is_valid() {
            return Err(ShellError::Unavailable(
                "too many picks on this clip".to_owned(),
            ));
        }
        self.put_removal(segment_id, Some(removal), before)
    }

    /// Store `removal` on `segment_id` with `before` as one undo step, then
    /// make its filled video when the project lacks it. When it needs one
    /// and the models are not on this machine, nothing is stored.
    fn put_removal(
        &mut self,
        segment_id: SegmentId,
        removal: Option<Removal>,
        mut before: Vec<Request>,
    ) -> Result<(), ShellError> {
        let make = match &removal {
            Some(removal) if removal.ready() => self.needs_removed(&segment_id, removal)?,
            _ => false,
        };
        let material_id = MaterialId::new(self.fresh("removal"));
        before.push(Request::SetRemoval {
            segment_id: segment_id.clone(),
            material_id,
            removal,
        });
        self.apply_requests(&before)?;
        if make {
            self.ensure_removed(&segment_id)?;
        }
        Ok(())
    }

    /// Whether `segment_id` with `removal` needs a filled video the project
    /// lacks. Refused when it does and the models are not here.
    fn needs_removed(&self, segment_id: &SegmentId, removal: &Removal) -> Result<bool, ShellError> {
        let root = self.path.clone().ok_or_else(|| {
            ShellError::Unavailable("save the project before removing an object".to_owned())
        })?;
        let draft = self.session_draft()?;
        let ask = removal_ask_with(draft, Some(&root), segment_id, removal.clone())
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        if find_removed(&root, &ask.key(), &ask.range).is_some() {
            return Ok(false);
        }
        if !remove_models_here() {
            return Err(ShellError::Unavailable(
                "the AI remove models are not on this machine".to_owned(),
            ));
        }
        Ok(true)
    }

    /// Start a job making `segment_id`'s filled video when the project
    /// lacks it and none is running.
    fn ensure_removed(&mut self, segment_id: &SegmentId) -> Result<(), ShellError> {
        let root = self.path.clone().ok_or_else(|| {
            ShellError::Unavailable("save the project before removing an object".to_owned())
        })?;
        let draft = self.session_draft()?;
        let ask = removal_ask(draft, Some(&root), segment_id)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        if find_removed(&root, &ask.key(), &ask.range).is_some()
            || self.remove_progress().is_some()
            || self.matte_failed.contains(&failure_key(&ask))
        {
            return Ok(());
        }
        if self.job.is_some() {
            // The sweep starts it once the running job lands.
            return Ok(());
        }
        self.start_removal(root, ask)
    }

    /// Download the models AI remove lacks, as one job: the follower is
    /// read through once as Remove BG's download does, and the fill
    /// model's generator is taken out of the authors' zip. Ask the user first ([`remove_model_question`]).
    pub fn download_remove_models(&mut self) -> Result<(), ShellError> {
        let mut models: Vec<&'static ModelFile> = Vec::new();
        if !follow_model_here() {
            models.push(&FOLLOW_DOWNLOAD);
        }
        if !inpaint_model_here() {
            models.push(&INPAINT_DOWNLOAD);
        }
        if models.is_empty() {
            return Ok(());
        }
        let root = Shell::home().models();
        self.start_job(REMOVE_MODEL_JOB, move |progress| {
            let mut result = Ok(());
            for model in models {
                progress.stage("Downloading the model");
                result = fetch_model(model, &root, progress).and_then(|published| {
                    progress.stage("Preparing the model");
                    let folder = root.join(model.folder);
                    if model.folder == FOLLOW_FOLDER {
                        install_weights(&published, &folder, true)
                    } else {
                        prepare_inpaint(&published, &folder).map_err(|error| error.to_string())?;
                        let _ = std::fs::remove_file(folder.join(OLD_INPAINT_WEIGHTS));
                        Ok(())
                    }
                });
                if result.is_err() {
                    break;
                }
            }
            Box::new(move |shell: &mut Shell| match result {
                Ok(()) => {
                    shell.set_notice("The AI remove models are ready");
                    // A clip that waited for them gets filled.
                    shell.matte_swept = None;
                    Ok(())
                }
                Err(message) => Err(ShellError::Unavailable(format!(
                    "the AI remove models did not download: {message}"
                ))),
            })
        })
    }

    /// Start the filled video of the first clip with AI remove the project
    /// lacks one for, as [`Self::sweep_mattes`] does for mattes, which it is
    /// called from once no matte is missing.
    pub(super) fn sweep_removed(&mut self, root: PathBuf) {
        let Some(ask) = self.missing_removed(&root) else {
            return;
        };
        let tried = failure_key(&ask);
        if let Err(error) = self.start_removal(root, ask) {
            self.matte_failed.insert(tried);
            cutlass_logger::warn!("{REMOVE_JOB}: {error}");
        }
    }

    /// The first clip's filled video the project lacks, when the models are
    /// here.
    fn missing_removed(&self, root: &Path) -> Option<RemoveAsk> {
        if !remove_models_here() {
            return None;
        }
        let draft = self.draft()?;
        draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .filter_map(|segment| removal_ask(draft, Some(root), &segment.id).ok())
            .find(|ask| {
                find_removed(root, &ask.key(), &ask.range).is_none()
                    && !self.matte_failed.contains(&failure_key(ask))
            })
    }

    /// Take out the project's filled videos no clip draws from now, as
    /// [`Self::prune_mattes`] does for mattes.
    pub(super) fn prune_removed(&self) {
        let (Some(draft), Some(root)) = (self.draft(), self.path.as_deref()) else {
            return;
        };
        let mut keep = Vec::new();
        if !used_removed(draft, root, &mut keep) {
            return;
        }
        match cutlass_store::remove_removed_but(root, &keep) {
            Ok(0) => {}
            Ok(removed) => cutlass_logger::info!("took out {removed} unused filled videos"),
            Err(error) => cutlass_logger::warn!("unused filled videos stay: {error}"),
        }
    }

    /// Make `ask`'s filled video on a job, which redraws the preview when
    /// it lands. The GPU is used when this build has one.
    fn start_removal(&mut self, root: PathBuf, ask: RemoveAsk) -> Result<(), ShellError> {
        let follow_dir = model_dir(FOLLOW_FOLDER, FOLLOW_WEIGHTS);
        let fill_dir = model_dir(INPAINT_FOLDER, INPAINT_WEIGHTS);
        if !follow_dir.join(FOLLOW_WEIGHTS).is_file() || !fill_dir.join(INPAINT_WEIGHTS).is_file() {
            return Err(ShellError::Unavailable(
                "the AI remove models are not on this machine".to_owned(),
            ));
        }
        let readers = self.readers.clone();
        let encoders = self.encoders.clone();
        let tried = failure_key(&ask);
        self.start_job(REMOVE_JOB, move |progress| {
            progress.stage("Loading the models");
            let compute = crate::gpu_trust::compute();
            let mut tell = |done: f32| {
                progress.fraction(done);
                !progress.cancelled()
            };
            let made = load_follower(&follow_dir, compute)
                .and_then(|follower| {
                    Inpainter::load(&fill_dir, compute)
                        .map(|fill| (follower, fill))
                        .map_err(|error| error.to_string())
                })
                .map_err(Some)
                .and_then(|(mut follower, fill)| {
                    progress.stage("Removing the object");
                    remove_clip(
                        &readers,
                        &encoders,
                        follower.as_mut(),
                        &fill,
                        &ask,
                        &root,
                        &mut tell,
                    )
                    .map(|_| ())
                    .map_err(stopped_or)
                });
            let landing: Landing = Box::new(move |shell: &mut Shell| match made {
                Ok(()) => {
                    shell.redraw_preview();
                    Ok(())
                }
                Err(None) => Ok(()),
                Err(Some(reason)) => {
                    cutlass_logger::error!("{REMOVE_JOB}: {reason}");
                    shell.matte_failed.insert(tried);
                    Err(ShellError::Unavailable(format!(
                        "the object could not be removed: {reason}"
                    )))
                }
            });
            landing
        })
    }
}

#[cfg(test)]
mod tests;
