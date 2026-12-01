//! The selected camera: its move, lens and pose, and the edits its
//! inspector makes. Each setter is one undo step; a value that is already
//! keyed is keyed at the playhead instead, as every other inspector row.

use cutlass_model::{CameraAt, MaterialRef, Micros, SegmentId, Space, camera_pose};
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
            segment_id: segment_id.clone(),
            preset: preset.map(str::to_owned),
        })?;
        self.cover_for_camera(&segment_id)
    }

    /// The camera's lens, in mm on a 36 mm frame.
    pub fn set_camera_lens(&mut self, lens: f64) -> Result<(), ShellError> {
        let segment_id = self.camera_segment()?;
        if let Some(key) = self.key_setting_here(KeyedSetting::CameraLens, vec![lens]) {
            return self.apply(key);
        }
        self.apply(Request::SetCameraLens { segment_id, lens })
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
        let pose = self.camera()?.pose;
        Some(match setting {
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
