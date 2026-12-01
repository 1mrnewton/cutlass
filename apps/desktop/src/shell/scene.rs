//! The scene map in the preview: the clips in 3D and the camera seen from
//! above at the playhead, and the drag that moves one of them across and
//! in depth there.

use cutlass_editor::SceneMap;
use cutlass_model::{MaterialRef, SegmentId, clip_at};
use cutlass_session::Request;

use super::{FaceSizes, KeyedSetting, Shell, ShellError};

impl Shell {
    /// The scene from above at the playhead, or `None` when nothing there
    /// is in 3D and no camera clip covers it.
    #[must_use]
    pub fn scene_map(&self) -> Option<SceneMap> {
        let draft = self.draft()?;
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
        };
        cutlass_editor::scene_map(draft, self.playhead, &sizes)
    }

    /// Where clip or camera `segment_id` stands at the playhead by its own
    /// pose, `[x, z]` in half canvas widths: a clip's middle and depth, a
    /// camera's place and depth from the default camera's, its move left
    /// out. `None` for a clip that is not in 3D.
    #[must_use]
    pub fn space_place(&self, segment_id: &SegmentId) -> Option<[f64; 2]> {
        let draft = self.draft()?;
        let (segment, _) = super::locate(draft, segment_id)?;
        if let Some(MaterialRef::Camera(_)) = draft.materials.get(segment.material_id.as_str()) {
            let pose = cutlass_model::camera_pose(draft, segment, self.playhead_on(segment))?;
            return Some([pose.x, pose.z]);
        }
        let (clip, _) = clip_at(
            segment,
            &draft.keyframe_graph_list,
            self.playhead_on(segment),
        )?;
        clip.space.on.then_some([clip.transform.x, clip.space.z])
    }

    /// The playhead, or the nearer end of `segment` when it is off it.
    fn playhead_on(&self, segment: &cutlass_model::Segment) -> cutlass_model::Micros {
        let start = segment.target.start.0;
        let last = start
            .saturating_add(segment.target.duration.0 - 1)
            .max(start);
        cutlass_model::Micros(self.playhead.0.clamp(start, last))
    }

    /// Pick clip or camera `segment_id` and stand it at `x` across and
    /// `z` deep, in half canvas widths, its height kept: one undo step, or
    /// one held edit while a drag goes on. Keyed values are keyed at the
    /// playhead, as the inspector keys them.
    pub fn place_in_space(
        &mut self,
        segment_id: &SegmentId,
        x: f64,
        z: f64,
    ) -> Result<(), ShellError> {
        if self.selected() != Some(segment_id) {
            self.select(Some(segment_id.clone()));
        }
        self.refuse_locked(segment_id)?;
        if !(x.is_finite() && z.is_finite()) {
            return Err(ShellError::Unavailable(
                "that place is off the map".to_owned(),
            ));
        }
        let draft = self.session_draft()?;
        let (segment, _) = super::locate(draft, segment_id).ok_or(ShellError::NoProject)?;
        let space = segment.clip.space.clone();
        let camera = self.camera();
        let place = match &camera {
            Some(camera) => self
                .key_setting_here(KeyedSetting::CameraPosition, vec![x, camera.pose.y])
                .unwrap_or_else(|| Request::SetPosition {
                    segment_id: segment_id.clone(),
                    x,
                    y: camera.pose.y,
                }),
            None => {
                if self.space_place(segment_id).is_none() {
                    return Err(ShellError::Unavailable(
                        "only a clip in 3D stands in the scene".to_owned(),
                    ));
                }
                let base_y = segment.clip.transform.y;
                self.keyed_request(segment_id, |pose| pose.x = x)
                    .unwrap_or_else(|| Request::SetPosition {
                        segment_id: segment_id.clone(),
                        x,
                        y: base_y,
                    })
            }
        };
        let depth = self
            .key_setting_here(KeyedSetting::Depth, vec![z])
            .unwrap_or_else(|| Request::SetSpace {
                segment_id: segment_id.clone(),
                on: true,
                z,
                rotation_x: space.rotation_x,
                rotation_y: space.rotation_y,
            });
        self.apply_requests(&[place, depth])
    }
}
