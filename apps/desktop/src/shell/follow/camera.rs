//! Camera tracking on the selected video clip: a box is drawn round the
//! subject (or a detector finds a face, body or hand), the subject is
//! followed through the clip as a job, and the clip's own picture is keyed
//! so the subject holds still. The subject is followed through the clip as
//! it plays without camera tracking, so tracking again does not follow the
//! picture's own lock. A choice changed afterwards plans the keys again from
//! the kept path, without tracking again.

use cutlass_eval::{TrackAsk, TrackError, track_clip};
use cutlass_model::{
    Draft, LOCK_OBJECT, LockWith, MaterialId, Micros, RawMaterial, SegmentId, TrackMode, clip_at,
};
use cutlass_session::Request;

use super::super::{Landing, Shell, ShellError};
use super::{Tracking, record_path, with_box_tracker};

/// The label of camera tracking's job.
pub(crate) const CAMERA_JOB: &str = "Camera tracking";

/// A clip's camera tracking as it stands: its choices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CameraLock {
    pub with: LockWith,
}

/// The `lock_object` record clip `id` lists.
fn lock_of<'a>(draft: &'a Draft, id: &SegmentId) -> Option<&'a RawMaterial> {
    let (segment, _) = super::super::placed(draft, id)?;
    draft
        .materials
        .lock_objects
        .iter()
        .find(|raw| raw.kind == LOCK_OBJECT && segment.extra_material_refs.contains(&raw.id))
}

/// The choices a `lock_object` record was planned with.
fn record_lock_with(record: &RawMaterial) -> LockWith {
    let on = |key: &str, absent: bool| {
        record
            .fields
            .get(key)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(absent)
    };
    LockWith {
        fit: on("adjust_fit", false),
        keep_size: on("adjust_size", false),
        blur: on("adjust_blur", true),
    }
}

/// Half clip `id`'s picture across and up on the canvas at a scale of one,
/// in canvas halves, as `draft` draws it at `time`.
fn picture_half(draft: &Draft, id: &SegmentId, time: Micros) -> Option<(f64, f64)> {
    let (segment, _) = super::super::placed(draft, id)?;
    let canvas = (
        u32::try_from(draft.canvas_config.width.max(1)).ok()?,
        u32::try_from(draft.canvas_config.height.max(1)).ok()?,
    );
    // Canvas pixel to the picture's own -1 to 1; its inverse takes a step
    // of one across the picture to a step on the canvas.
    // A clip seen in 3D adds a perspective row; its flat part is the
    // picture's size here.
    let [a, b, _, d, e, _, ..] = cutlass_eval::clip_frame(draft, segment, time, canvas)?;
    let det = a * e - b * d;
    if !(det.is_finite() && det.abs() > f64::EPSILON) {
        return None;
    }
    let across = (e / det, -d / det);
    let up = (-b / det, a / det);
    let (clip, uniform) = clip_at(segment, &draft.keyframe_graph_list, time)?;
    let scale = if uniform.on {
        (uniform.value, uniform.value)
    } else {
        (clip.scale.x, clip.scale.y)
    };
    let half = (
        across.0.hypot(across.1) / (f64::from(canvas.0) / 2.0) / scale.0.abs(),
        up.0.hypot(up.1) / (f64::from(canvas.1) / 2.0) / scale.1.abs(),
    );
    (half.0.is_finite() && half.1.is_finite() && half.0 > 0.0 && half.1 > 0.0).then_some(half)
}

impl Shell {
    /// The selected clip's camera tracking, when it has any.
    pub fn camera_lock(&self) -> Option<CameraLock> {
        let id = self.selected()?;
        let draft = self.session_draft().ok()?;
        lock_of(draft, id).map(|record| CameraLock {
            with: record_lock_with(record),
        })
    }

    /// The choices camera tracking shows for the selected clip: those of
    /// the track being set up, else its lock's, else the first ones.
    pub fn camera_choices(&self) -> LockWith {
        if let Some(with) = self.tracking.as_ref().and_then(|t| t.camera) {
            return with;
        }
        self.camera_lock()
            .map_or_else(LockWith::default, |lock| lock.with)
    }

    /// Whether camera tracking is being set up on the selected clip.
    pub fn camera_setting_up(&self) -> bool {
        self.tracking
            .as_ref()
            .is_some_and(|t| t.camera.is_some() && self.selected() == Some(&t.segment_id))
    }

    /// Start setting up camera tracking on the selected video clip at the
    /// playhead: the subject is boxed next, by hand or by a detector.
    pub fn start_camera_tracking(&mut self) -> Result<(), ShellError> {
        let segment_id = self.track_target()?;
        let with = self.camera_choices();
        self.picking = None;
        self.pen = None;
        self.drawing = false;
        self.tracking = Some(Tracking {
            segment_id,
            time: self.playhead(),
            mode: TrackMode::Object,
            canvas_box: None,
            followers: Vec::new(),
            masks: Vec::new(),
            fixing: None,
            direction: cutlass_eval::TrackSpan::Both,
            found: None,
            with: cutlass_model::FollowWith::default(),
            camera: Some(with),
        });
        Ok(())
    }

    /// Change camera tracking's choices: on a track being set up they wait
    /// for it; on a clip already camera tracked the keys are planned again
    /// from its kept path, in one undo step.
    pub fn set_camera_with(&mut self, with: LockWith) -> Result<(), ShellError> {
        if let Some(tracking) = self.tracking.as_mut()
            && tracking.camera.is_some()
        {
            tracking.camera = Some(with);
            return Ok(());
        }
        let id = self.track_target_any()?;
        let draft = self.session_draft()?;
        let record = lock_of(draft, &id)
            .ok_or_else(|| ShellError::Unavailable("the clip has no camera tracking".to_owned()))?
            .clone();
        let unavailable =
            || ShellError::Unavailable("the clip's camera tracking is unreadable".to_owned());
        let path = record_path(&record).ok_or_else(unavailable)?;
        let anchor = record
            .fields
            .get("anchor")
            .and_then(serde_json::Value::as_i64)
            .map(Micros)
            .ok_or_else(unavailable)?;
        let picture = record
            .fields
            .get("picture")
            .and_then(serde_json::Value::as_array)
            .and_then(|pair| Some((pair.first()?.as_f64()?, pair.get(1)?.as_f64()?)))
            .ok_or_else(unavailable)?;
        let canvas_id = MaterialId::new(self.fresh("canvas"));
        self.apply(Request::LockObject {
            segment_id: id,
            lock_id: record.id,
            anchor,
            path,
            picture,
            with,
            canvas_id,
        })
    }

    /// Stop camera tracking on the selected clip: a track being set up is
    /// dropped, and a clip already tracked lets its picture go, in one undo
    /// step.
    pub fn stop_camera_tracking(&mut self) -> Result<(), ShellError> {
        if self.tracking.as_ref().is_some_and(|t| t.camera.is_some()) {
            self.tracking = None;
            return Ok(());
        }
        let id = self.track_target_any()?;
        self.apply(Request::Unlock { segment_id: id })
    }

    /// How far the camera tracking job is, 0 to 1, while one runs.
    pub fn camera_progress(&self) -> Option<f32> {
        self.job()
            .filter(|job| job.label == CAMERA_JOB)
            .map(|job| job.fraction.unwrap_or(0.0))
    }

    /// The selected movie clip, wherever the playhead is.
    fn track_target_any(&self) -> Result<SegmentId, ShellError> {
        let id = self.picture_segment("camera tracking belongs on a video clip")?;
        self.refuse_locked(&id)?;
        Ok(id)
    }

    /// Follow `ask`'s box through its clip as it plays without camera
    /// tracking, then hold the subject still with `with`, landing as one
    /// `LockObject` request unless the project changed meanwhile.
    pub(super) fn camera_job(&mut self, ask: TrackAsk, with: LockWith) -> Result<(), ShellError> {
        let id = ask.segment_id.clone();
        self.refuse_locked(&id)?;
        let session = self.session.as_ref().ok_or(ShellError::NoProject)?;
        let revision = session.revision();
        let measured = cutlass_session::unlocked(session.draft(), &id);
        let picture = picture_half(&measured, &id, ask.at).ok_or_else(|| {
            ShellError::Unavailable("the clip is not drawn at the playhead".to_owned())
        })?;
        let readers = self.readers.clone();
        let root = self.path.clone();
        let lock_id = MaterialId::new(self.fresh("lock"));
        let canvas_id = MaterialId::new(self.fresh("canvas"));
        self.start_job(CAMERA_JOB, move |progress| {
            progress.stage("Tracking");
            let path = with_box_tracker(|finders| {
                track_clip(
                    &readers,
                    &measured,
                    root.as_deref(),
                    &ask,
                    finders,
                    &mut |done| {
                        progress.fraction(done);
                        !progress.cancelled()
                    },
                )
            });
            let landing: Landing = Box::new(move |shell: &mut Shell| {
                let path = match path {
                    Ok(path) => path,
                    Err(TrackError::Stopped) => return Ok(()),
                    Err(error) => return Err(ShellError::Unavailable(error.to_string())),
                };
                if shell.revision() != Some(revision) {
                    return Err(ShellError::Unavailable(
                        "the project changed while the clip was tracked".to_owned(),
                    ));
                }
                shell.apply(Request::LockObject {
                    segment_id: ask.segment_id,
                    lock_id,
                    anchor: ask.at,
                    path,
                    picture,
                    with,
                    canvas_id,
                })
            });
            landing
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_s_choices_read_back_and_missing_ones_take_the_first_ones() {
        let mut fields = serde_json::Map::new();
        fields.insert("adjust_fit".into(), true.into());
        fields.insert("adjust_size".into(), true.into());
        fields.insert("adjust_blur".into(), false.into());
        let record = RawMaterial {
            id: "l".into(),
            kind: LOCK_OBJECT.into(),
            fields,
        };
        assert_eq!(
            record_lock_with(&record),
            LockWith {
                fit: true,
                keep_size: true,
                blur: false
            }
        );
        let bare = RawMaterial {
            id: "l".into(),
            kind: LOCK_OBJECT.into(),
            fields: serde_json::Map::new(),
        };
        assert_eq!(record_lock_with(&bare), LockWith::default());
    }

    #[test]
    fn the_picture_s_half_size_is_read_at_a_scale_of_one() {
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            id: "m".into(),
            width: 1080,
            height: 1080,
            ..cutlass_model::MaterialVideo::default()
        });
        let mut clip =
            cutlass_model::Segment::new("v", "m", cutlass_model::TimeRange::new(0, 1_000_000));
        clip.uniform_scale.value = 0.5;
        clip.clip.transform.x = 0.3;
        draft.tracks[0].segments.push(clip);
        // A square picture fits the canvas's height: half of it is the
        // whole canvas up and 1080/1920 of it across.
        let (across, up) = picture_half(&draft, &"v".into(), Micros(0)).unwrap();
        assert!((across - 1080.0 / 1920.0).abs() < 1e-9, "{across}");
        assert!((up - 1.0).abs() < 1e-9, "{up}");
        assert!(picture_half(&draft, &"gone".into(), Micros(0)).is_none());
    }
}
