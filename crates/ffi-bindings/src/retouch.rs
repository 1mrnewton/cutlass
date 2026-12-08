//! Retouch for the phones: a video or photo clip's eight skin sliders with
//! their keys, a reset, and the search for the faces they touch up. The
//! face detector downloads as the other models do (`PickFeature::Retouch`).

use std::sync::Arc;

use cutlass_ffi::{Micros, PhoneFaces, SegmentId};

use crate::stable::JobProgress;
use crate::{Editor, EditorError};

/// One skin slider at a moment.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct SkinSliderInfo {
    /// What `set_skin` takes, such as `skin_smooth`.
    pub key: String,
    pub label: String,
    /// 0 to 1, as it plays at the moment asked.
    pub value: f64,
    /// The slider has keyframes on this clip.
    pub keyed: bool,
    /// One of them is under the playhead.
    pub key_here: bool,
}

/// Where a clip's face search stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum FaceSearch {
    /// The face detector is not on this phone: offer its download.
    NoDetector,
    /// Not searched yet: `find_faces` searches it.
    NotLooked,
    /// Searched, and the clip has no face: say `no_face_message`.
    NoFace,
    /// A face is in at least part of the clip.
    Faces,
}

/// A clip's Retouch at a moment.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ClipRetouch {
    /// The eight skin sliders, in the panel's order.
    pub sliders: Vec<SkinSliderInfo>,
    pub faces: FaceSearch,
}

/// Said in place of the sliders when a clip has no face.
#[uniffi::export]
#[must_use]
pub fn no_face_message() -> String {
    cutlass_ffi::NO_FACE.to_owned()
}

#[uniffi::export]
impl Editor {
    /// The clip's Retouch at `at_us`; nil for a clip that is not a video
    /// or a photo.
    pub fn retouch(&self, clip_id: String, at_us: i64) -> Result<Option<ClipRetouch>, EditorError> {
        let home = self.home.clone();
        let retouch =
            self.run(move |host| host.retouch_of(&home, &SegmentId::new(clip_id), Micros(at_us)))?;
        Ok(retouch.map(|retouch| ClipRetouch {
            sliders: retouch
                .sliders
                .into_iter()
                .map(|slider| SkinSliderInfo {
                    key: slider.key.kind().to_owned(),
                    label: slider.key.label().to_owned(),
                    value: slider.value,
                    keyed: slider.keyed,
                    key_here: slider.key_here,
                })
                .collect(),
            faces: match retouch.faces {
                PhoneFaces::NoDetector => FaceSearch::NoDetector,
                PhoneFaces::NotLooked => FaceSearch::NotLooked,
                PhoneFaces::NoFace => FaceSearch::NoFace,
                PhoneFaces::Faces => FaceSearch::Faces,
            },
        }))
    }

    /// Set skin slider `key` of the clip to `value`, 0 to 1; a keyed
    /// slider is keyed at `at_us`. One undo step.
    pub fn set_skin(
        &self,
        clip_id: String,
        key: String,
        value: f64,
        at_us: i64,
    ) -> Result<(), EditorError> {
        self.run(move |host| host.set_skin(&SegmentId::new(clip_id), Micros(at_us), &key, value))??;
        Ok(())
    }

    /// The slider's keyframe button: take off skin slider `key`'s keyframe
    /// under `at_us`, else key the slider there. One undo step.
    pub fn toggle_skin_key(
        &self,
        clip_id: String,
        key: String,
        at_us: i64,
    ) -> Result<(), EditorError> {
        self.run(move |host| host.toggle_skin_key(&SegmentId::new(clip_id), Micros(at_us), &key))??;
        Ok(())
    }

    /// Take every skin slider off the clip, with their keyframes: one undo
    /// step.
    pub fn reset_skin(&self, clip_id: String) -> Result<(), EditorError> {
        self.run(move |host| host.reset_skin(&SegmentId::new(clip_id)))??;
        Ok(())
    }

    /// Find the faces of the clip, or with nil of the first retouched clip
    /// the project lacks them for, and have the preview touch them up.
    /// Slow: call it off the main thread; the editor answers other calls
    /// meanwhile, and a stopped search changes nothing. Returns whether a
    /// search ran: false when the faces are kept already, no clip lacks
    /// them, or the face detector is not on this phone.
    pub fn find_faces(
        &self,
        clip_id: Option<String>,
        progress: Arc<dyn JobProgress>,
    ) -> Result<bool, EditorError> {
        let home = self.home.clone();
        let clip = clip_id.map(SegmentId::new);
        let Some(job) = self.run(move |host| host.faces_job(&home, clip.as_ref()))?? else {
            return Ok(false);
        };
        job.run(&mut |done| progress.fraction(done))?;
        self.run(cutlass_ffi::PhoneHost::land_faces)?;
        Ok(true)
    }
}
