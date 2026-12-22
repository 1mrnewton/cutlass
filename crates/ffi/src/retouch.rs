//! Retouch's skin sliders on a phone: the eight sliders with their keys,
//! and the search for the faces they touch up.
//!
//! The sliders, their keys and their requests are `cutlass_editor`'s, and
//! the look is drawn by the shared renderer, as on the desktop. The
//! search is split as Stabilize is, so the editor is never held while the
//! detector runs: [`PhoneHost::faces_job`] reads what to search on the
//! editor's thread, [`PhoneFacesJob::run`] searches and keeps the faces in
//! the project on any thread, with progress and a way to stop, and
//! [`PhoneHost::land_faces`] has the preview read them. The search writes
//! no draft, so it is no undo step and a stopped one changes nothing.
//!
//! The face detector is YuNet (MIT, 230 KB). It downloads into the
//! Cutlass folder's `Models` as the desktop keeps it
//! ([`crate::PhonePickFeature::Retouch`]); without it the sliders are
//! stored and the panel offers the download.

use std::path::PathBuf;

use cutlass_editor::{SkinRefusal, SkinSlider, skin_key_toggle, skin_request, skin_reset};
use cutlass_engine::ReaderFactory;
use cutlass_eval::{FacesAsk, FacesFound, faces_ask, faces_found, kept_faces, missing_faces};
use cutlass_model::Micros;
use cutlass_picks::PickModel;
use cutlass_session::SegmentId;
use cutlass_storage::Home;
use cutlass_vision::{Detector, EnhanceJobError, Part};

use crate::{FfiError, PhoneHost, clip, media};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

fn skin_refused(refusal: SkinRefusal) -> FfiError {
    refused(refusal.message())
}

/// Said in place of sliders when a clip was searched and has no face.
pub const NO_FACE: &str = "No face found in this clip";

/// The face detector, as the phone's downloads name it.
const DETECTOR: PickModel = PickModel::Detect(Part::Face);

/// Where a clip's face search stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhoneFaces {
    /// The face detector is not on this phone yet.
    NoDetector,
    /// The clip has not been searched: [`PhoneHost::faces_job`] has a job.
    NotLooked,
    /// The clip was searched and has no face ([`NO_FACE`]).
    NoFace,
    /// A face is in at least part of the clip.
    Faces,
}

/// A clip's Retouch at a moment.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneRetouch {
    /// The eight skin sliders, in the panel's order.
    pub sliders: Vec<SkinSlider>,
    pub faces: PhoneFaces,
}

/// A clip whose faces are to be found: run it off the editor's thread
/// with [`Self::run`], then call [`PhoneHost::land_faces`].
pub struct PhoneFacesJob {
    ask: FacesAsk,
    root: PathBuf,
    /// The detector's folder in `Models`.
    models: PathBuf,
    readers: ReaderFactory,
}

impl PhoneFacesJob {
    /// How many samples a second the search reads: fewer for a long file.
    #[must_use]
    pub fn rate(&self) -> f64 {
        self.ask.rate
    }

    /// Find the clip's faces and keep them in the project. Slow: run it
    /// off the editor's thread. `progress` hears the share done and stops
    /// the job by answering `false`. Returns whether the clip has a face.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why, or "stopped" when `progress` asked.
    pub fn run(&self, progress: &mut dyn FnMut(f32) -> bool) -> Result<bool, FfiError> {
        let detector = Detector::load(&self.models, Part::Face)
            .map_err(|error| refused(format!("the face detector could not be loaded: {error}")))?;
        let started = std::time::Instant::now();
        let faces =
            cutlass_vision::keep_faces(&self.readers, &detector, &self.ask, &self.root, progress)
                .map_err(|error| match error {
                EnhanceJobError::Stopped => refused("stopped"),
                error => refused(format!("the clip's faces could not be found: {error}")),
            })?;
        cutlass_logger::info!(
            "Finding faces: {} samples at {} a second in {:.1?}",
            faces.track.samples.len(),
            self.ask.rate,
            started.elapsed()
        );
        Ok(!faces.track.is_empty())
    }
}

/// Whether the face detector is in the phone's `Models` folder.
#[must_use]
pub fn face_detector_ready(home: &Home) -> bool {
    DETECTOR.ready(&home.models())
}

impl PhoneHost {
    /// Clip `segment_id`'s Retouch at `time`: its skin sliders as they
    /// play there, and where its face search stands. `None` for a clip
    /// that is not a video or a photo.
    #[must_use]
    pub fn retouch_of(
        &self,
        home: &Home,
        segment_id: &SegmentId,
        time: Micros,
    ) -> Option<PhoneRetouch> {
        let sliders = cutlass_editor::skin_sliders(self.draft(), segment_id, time)?;
        let root = self.root();
        let found = faces_ask(self.draft(), Some(root), segment_id)
            .map_or(FacesFound::NotLooked, |ask| faces_found(root, &ask));
        let faces = match found {
            FacesFound::Faces => PhoneFaces::Faces,
            FacesFound::NoFace => PhoneFaces::NoFace,
            FacesFound::NotLooked if face_detector_ready(home) => PhoneFaces::NotLooked,
            FacesFound::NotLooked => PhoneFaces::NoDetector,
        };
        Some(PhoneRetouch { sliders, faces })
    }

    /// Set skin slider `key` (such as `skin_smooth`) of clip `segment_id`
    /// to `value`, 0 to 1; 0 takes it off. A keyed slider is keyed at
    /// `time`. One undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that is locked or not a video or a
    /// photo, an unknown slider, a value out of range, or a keyed slider
    /// with `time` off the clip.
    pub fn set_skin(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        key: &str,
        value: f64,
    ) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        let material_id = media::fresh_material(self.draft(), "skin");
        let request = skin_request(self.draft(), segment_id, time, key, value, material_id)
            .map_err(skin_refused)?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// The slider's keyframe button: take off the key of skin slider `key`
    /// within a frame of `time`, else key the slider there as it plays.
    /// One undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] as [`Self::set_skin`], or with `time` off the
    /// clip.
    pub fn toggle_skin_key(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        key: &str,
    ) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        let request = skin_key_toggle(self.draft(), segment_id, time, key).map_err(skin_refused)?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Take every skin slider off clip `segment_id`, and their keys with
    /// them: one undo step. A clip with none is left as it is.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a locked clip.
    pub fn reset_skin(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        let mut taken = Vec::new();
        let requests = skin_reset(self.draft(), segment_id, &mut || {
            // Each zeroed slider that needs a material of its own gets a
            // name no other in this step has.
            let mut n = taken.len();
            loop {
                let id = media::fresh_material(self.draft(), &format!("skin-off{n}"));
                if !taken.contains(&id) {
                    taken.push(id.clone());
                    return id;
                }
                n += 1;
            }
        });
        if !requests.is_empty() {
            self.apply(self.revision(), &requests)?;
        }
        Ok(())
    }

    /// The job finding the faces of clip `segment_id`, or with `None` of
    /// the first retouched clip the project lacks them for (a slider set
    /// on a computer or by the assistant). `None` when the faces are kept
    /// already, no clip lacks them, or the detector is not on this phone.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a named clip that is not a video or a
    /// photo or has no file.
    pub fn faces_job(
        &self,
        home: &Home,
        segment_id: Option<&SegmentId>,
    ) -> Result<Option<PhoneFacesJob>, FfiError> {
        if !face_detector_ready(home) {
            return Ok(None);
        }
        let root = self.root();
        let ask = match segment_id {
            Some(segment_id) => {
                if cutlass_editor::skin_sliders(self.draft(), segment_id, Micros(0)).is_none() {
                    return Err(skin_refused(SkinRefusal::Clip));
                }
                let ask = faces_ask(self.draft(), Some(root), segment_id)
                    .map_err(|error| refused(error.to_string()))?;
                kept_faces(root, &ask).is_none().then_some(ask)
            }
            None => missing_faces(self.draft(), root, None)
                .into_iter()
                .next()
                .map(|missing| missing.ask),
        };
        Ok(ask.map(|ask| PhoneFacesJob {
            ask,
            root: root.to_path_buf(),
            models: home.models().join(DETECTOR.folder()),
            readers: self.preview.readers().clone(),
        }))
    }

    /// Have the preview read the faces a [`PhoneFacesJob`] kept, so the
    /// next picture is touched up by them.
    pub fn land_faces(&mut self) {
        self.preview.forget_faces();
    }
}

#[cfg(test)]
mod tests;
