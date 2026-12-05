//! The selected camera: its move, lens, focus and pose, and the edits its
//! inspector makes. Each setter is one undo step; a value that is already
//! keyed is keyed at the playhead instead, as every other inspector row.

use cutlass_model::{
    CameraAt, CameraFocus, MaterialRef, Micros, SegmentId, Space, camera_pose, focus_of,
};
use cutlass_session::Request;

use super::{KeyedSetting, Shell, ShellError};

/// What the camera inspector shows.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraSettings {
    /// The move's preset id, empty for none.
    pub preset: String,
    /// The camera's own pose at the playhead, its keys read there, without
    /// the move played on top: where it stands, in half canvas sizes from
    /// the default camera (depth in half widths), and how it looks, in
    /// degrees.
    pub pose: CameraAt,
    /// What it keeps sharp at the playhead, its keys read there.
    pub focus: CameraFocus,
    /// The blades of its iris: 0 for round, else 3 to 9.
    pub blades: u8,
    /// How far ahead of it, in half canvas widths, the point it turns
    /// about is: 0 turns it about its eye.
    pub orbit: f64,
}

impl Shell {
    /// The selected camera's settings, or `None` when no camera is picked.
    /// With the playhead off the clip, the nearer end is read.
    #[must_use]
    pub fn camera(&self) -> Option<CameraSettings> {
        let segment = self.selected_segment()?;
        let draft = self.draft()?;
        let Some(MaterialRef::Camera(material)) = draft.materials.get(segment.material_id.as_str())
        else {
            return None;
        };
        let start = segment.target.start.0;
        let last = start
            .saturating_add(segment.target.duration.0 - 1)
            .max(start);
        let time = Micros(self.playhead.0.clamp(start, last));
        Some(CameraSettings {
            preset: material.preset.clone(),
            pose: camera_pose(draft, segment, time)?,
            focus: focus_of(draft, segment, time)?,
            blades: material.blades,
            orbit: -segment.clip.space.pivot_z,
        })
    }

    /// Turn the camera round a point `distance` half canvas widths ahead
    /// of it instead of about its eye (0). One undo step.
    pub fn set_camera_orbit(&mut self, distance: f64) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        if !distance.is_finite() || distance < 0.0 {
            return Err(ShellError::Unavailable(
                "an orbit is a distance ahead of the camera".to_owned(),
            ));
        }
        self.apply(Request::SetPivotDepth {
            segment_id,
            depth: -distance,
        })
    }

    /// The selected camera, when it may be edited.
    fn camera_segment(&self) -> Result<SegmentId, ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.camera()
            .ok_or_else(|| ShellError::Unavailable("pick a camera first".to_owned()))?;
        self.refuse_locked(&segment_id)?;
        Ok(segment_id)
    }

    /// Play the Cutlass move `preset` across the camera, or none, growing a
    /// backdrop the new move would show the edges of.
    pub fn set_camera_move(&mut self, preset: Option<&str>) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        self.apply(Request::SetCameraPreset {
            segment_id,
            preset: preset.map(str::to_owned),
        })
    }

    /// The camera's lens, in mm on a 36 mm frame.
    pub fn set_camera_lens(&mut self, lens: f64) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        if let Some(key) = self.key_setting_here(KeyedSetting::CameraLens, vec![lens]) {
            return self.apply(key);
        }
        self.apply(Request::SetCameraLens { segment_id, lens })
    }

    /// The depth the camera keeps sharp, in half canvas widths toward the
    /// viewer as a clip's depth is.
    pub fn set_camera_focus(&mut self, depth: f64) -> Result<(), ShellError> {
        self.set_focus(KeyedSetting::CameraFocus, depth, |focus| {
            focus.depth = depth;
        })
    }

    /// How soft the camera draws what is off its focus, 0 (all sharp) to 1.
    pub fn set_camera_blur(&mut self, blur: f64) -> Result<(), ShellError> {
        self.set_focus(KeyedSetting::CameraBlur, blur, |focus| focus.blur = blur)
    }

    /// Key `setting` as `value` at the playhead when it is keyed, else set
    /// it on the camera's stored focus, the other part kept.
    fn set_focus(
        &mut self,
        setting: KeyedSetting,
        value: f64,
        edit: impl FnOnce(&mut CameraFocus),
    ) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        if let Some(key) = self.key_setting_here(setting, vec![value]) {
            return self.apply(key);
        }
        let mut focus = self.stored_focus().ok_or(ShellError::NoProject)?;
        edit(&mut focus);
        self.apply(Request::SetCameraFocus {
            segment_id,
            depth: focus.depth,
            blur: focus.blur,
        })
    }

    /// The selected camera's focus as stored, under any keys.
    fn stored_focus(&self) -> Option<CameraFocus> {
        let segment = self.selected_segment()?;
        let Some(MaterialRef::Camera(material)) =
            self.draft()?.materials.get(segment.material_id.as_str())
        else {
            return None;
        };
        Some(CameraFocus {
            depth: material.focus,
            blur: material.blur,
        })
    }

    /// Draw everything sharp again, focused on the canvas plane through a
    /// round iris, as one undo step. Keyed parts are keyed back at the playhead.
    pub fn reset_camera_focus(&mut self) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        let mut requests: Vec<Request> = [KeyedSetting::CameraFocus, KeyedSetting::CameraBlur]
            .into_iter()
            .filter_map(|setting| self.key_setting_here(setting, vec![0.0]))
            .collect();
        requests.push(Request::SetCameraFocus {
            segment_id: segment_id.clone(),
            depth: 0.0,
            blur: 0.0,
        });
        requests.push(Request::SetCameraBlades {
            segment_id,
            blades: 0,
        });
        self.apply_requests(&requests)
    }

    /// The blades of the camera's iris, which shape what it draws off its
    /// focus: 0 for round, else 3 to 9.
    pub fn set_camera_blades(&mut self, blades: u8) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        self.apply(Request::SetCameraBlades { segment_id, blades })
    }

    /// Where the camera stands across and up, in half canvas sizes.
    pub fn set_camera_place(&mut self, x: f64, y: f64) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        if let Some(key) = self.key_setting_here(KeyedSetting::CameraPosition, vec![x, y]) {
            return self.apply(key);
        }
        self.apply(Request::SetPosition { segment_id, x, y })
    }

    /// How far the camera spins counterclockwise, in degrees.
    pub fn set_camera_roll(&mut self, degrees: f64) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        if let Some(key) = self.key_setting_here(KeyedSetting::CameraRoll, vec![degrees]) {
            return self.apply(key);
        }
        self.apply(Request::SetRotation {
            segment_id,
            degrees,
        })
    }

    /// How far the camera stands back from where the default camera does,
    /// in half canvas widths: negative is closer in.
    pub fn set_camera_depth(&mut self, z: f64) -> Result<(), ShellError> {
        self.set_camera_space(KeyedSetting::Depth, z, |space| space.z = z)
    }

    /// How far the camera looks up, in degrees.
    pub fn set_camera_tilt(&mut self, degrees: f64) -> Result<(), ShellError> {
        self.set_camera_space(KeyedSetting::CameraTilt, degrees, |space| {
            space.rotation_x = degrees;
        })
    }

    /// How far the camera looks right, in degrees.
    pub fn set_camera_pan(&mut self, degrees: f64) -> Result<(), ShellError> {
        self.set_camera_space(KeyedSetting::CameraPan, degrees, |space| {
            space.rotation_y = degrees;
        })
    }

    /// Key `setting` as `value` at the playhead when it is keyed, else set
    /// it on the camera's stored depth and tilts, the others kept.
    fn set_camera_space(
        &mut self,
        setting: KeyedSetting,
        value: f64,
        edit: impl FnOnce(&mut Space),
    ) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        if let Some(key) = self.key_setting_here(setting, vec![value]) {
            return self.apply(key);
        }
        let mut space = self
            .selected_segment()
            .map(|segment| segment.clip.space.clone())
            .ok_or(ShellError::NoProject)?;
        edit(&mut space);
        self.apply(Request::SetSpace {
            segment_id,
            on: true,
            z: space.z,
            rotation_x: space.rotation_x,
            rotation_y: space.rotation_y,
        })
    }

    /// Put the camera back where the default camera stands, its depth
    /// too, as one undo step. Keyed parts are keyed back at the playhead.
    pub fn reset_camera_position(&mut self) -> Result<(), ShellError> {
        self.reset_camera(&[KeyedSetting::CameraPosition, KeyedSetting::Depth])
    }

    /// Point the camera straight ahead, level, as one undo step. Keyed
    /// parts are keyed back at the playhead.
    pub fn reset_camera_turn(&mut self) -> Result<(), ShellError> {
        self.reset_camera(&[
            KeyedSetting::CameraTilt,
            KeyedSetting::CameraPan,
            KeyedSetting::CameraRoll,
        ])
    }

    /// Zero each of `settings` on the selected camera in one step.
    fn reset_camera(&mut self, settings: &[KeyedSetting]) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        let mut space = self
            .selected_segment()
            .map(|segment| segment.clip.space.clone())
            .ok_or(ShellError::NoProject)?;
        let mut requests = Vec::new();
        for &setting in settings {
            let zeros = vec![
                0.0;
                if setting == KeyedSetting::CameraPosition {
                    2
                } else {
                    1
                }
            ];
            if let Some(key) = self.key_setting_here(setting, zeros) {
                requests.push(key);
                continue;
            }
            match setting {
                KeyedSetting::CameraPosition => requests.push(Request::SetPosition {
                    segment_id: segment_id.clone(),
                    x: 0.0,
                    y: 0.0,
                }),
                KeyedSetting::CameraRoll => requests.push(Request::SetRotation {
                    segment_id: segment_id.clone(),
                    degrees: 0.0,
                }),
                KeyedSetting::Depth => space.z = 0.0,
                KeyedSetting::CameraTilt => space.rotation_x = 0.0,
                KeyedSetting::CameraPan => space.rotation_y = 0.0,
                _ => {}
            }
        }
        requests.push(Request::SetSpace {
            segment_id,
            on: true,
            z: space.z,
            rotation_x: space.rotation_x,
            rotation_y: space.rotation_y,
        });
        self.apply_requests(&requests)
    }

    /// The selected camera's values for `setting`, for a new key.
    pub(super) fn camera_values(&self, setting: KeyedSetting) -> Option<Vec<f64>> {
        let CameraSettings { pose, focus, .. } = self.camera()?;
        Some(match setting {
            KeyedSetting::CameraFocus => vec![focus.depth],
            KeyedSetting::CameraBlur => vec![focus.blur],
            KeyedSetting::CameraPosition => vec![pose.x, pose.y],
            KeyedSetting::Depth => vec![pose.z],
            KeyedSetting::CameraTilt => vec![pose.tilt],
            KeyedSetting::CameraPan => vec![pose.pan],
            KeyedSetting::CameraRoll => vec![pose.roll],
            KeyedSetting::CameraLens => vec![pose.lens],
            _ => return None,
        })
    }
}
