//! The scene map in the preview: the clips in 3D and the camera seen from
//! above or from the side at the playhead, and the drag that moves one of
//! them across (or up) and in depth there.

use cutlass_editor::{MapView, SceneMap};
use cutlass_model::{MaterialRef, SegmentId, clip_at};
use cutlass_session::Request;

use super::{FaceSizes, KeyedSetting, Shell, ShellError};

impl Shell {
    /// The scene at the playhead seen as `view` says, or `None` when
    /// nothing there is in 3D and no camera clip covers it.
    #[must_use]
    pub fn scene_map(&self, view: MapView) -> Option<SceneMap> {
        let draft = self.draft()?;
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
        };
        cutlass_editor::scene_map(draft, self.playhead, &sizes, view)
    }

    /// Where clip or camera `segment_id` stands at the playhead by its own
    /// pose, `[x, z]` in half canvas widths: a clip's middle and depth, a
    /// camera's place and depth from the default camera's, its move left
    /// out. `None` for a clip that is not in 3D.
    #[must_use]
    pub fn space_place(&self, segment_id: &SegmentId) -> Option<[f64; 2]> {
        self.scene_place(segment_id, MapView::Top)
    }

    /// [`Self::space_place`] as the map `view` draws it: `[x, z]` from
    /// above, `[z, −y]` from the side, all in half canvas widths.
    #[must_use]
    pub fn scene_place(&self, segment_id: &SegmentId, view: MapView) -> Option<[f64; 2]> {
        let [x, y, z] = self.space_pose(segment_id)?;
        let tall = self.canvas_tall()?;
        Some(match view {
            MapView::Top => [x, z],
            MapView::Side => [z, -y * tall],
        })
    }

    /// Clip or camera `segment_id`'s own place at the playhead: across and
    /// up in half canvas sizes, as stored, and depth in half widths.
    fn space_pose(&self, segment_id: &SegmentId) -> Option<[f64; 3]> {
        let draft = self.draft()?;
        let (segment, _) = super::locate(draft, segment_id)?;
        if let Some(MaterialRef::Camera(_)) = draft.materials.get(segment.material_id.as_str()) {
            let pose = cutlass_model::camera_pose(draft, segment, self.playhead_on(segment))?;
            return Some([pose.x, pose.y, pose.z]);
        }
        let (clip, _) = clip_at(
            segment,
            &draft.keyframe_graph_list,
            self.playhead_on(segment),
        )?;
        clip.space
            .on
            .then_some([clip.transform.x, clip.transform.y, clip.space.z])
    }

    /// The canvas's height over its width.
    fn canvas_tall(&self) -> Option<f64> {
        let (width, height) = cutlass_editor::canvas_size(self.draft()?);
        Some(height / width)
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
        self.place_in_scene(segment_id, MapView::Top, [x, z])
    }

    /// Pick clip or camera `segment_id` and stand it at `point` on the map
    /// `view` draws (see [`Self::scene_place`]): from above that is across
    /// and in depth, its height kept; from the side, in depth and up, kept
    /// where it is across. One undo step, or one held edit while a drag
    /// goes on. Keyed values are keyed at the playhead, as the inspector
    /// keys them.
    pub fn place_in_scene(
        &mut self,
        segment_id: &SegmentId,
        view: MapView,
        point: [f64; 2],
    ) -> Result<(), ShellError> {
        if self.selected() != Some(segment_id) {
            self.select(Some(segment_id.clone()));
        }
        self.refuse_locked(segment_id)?;
        if !point.iter().all(|value| value.is_finite()) {
            return Err(ShellError::Unavailable(
                "that place is off the map".to_owned(),
            ));
        }
        let Some([x, y, _]) = self.space_pose(segment_id) else {
            return Err(ShellError::Unavailable(
                "only a clip in 3D stands in the scene".to_owned(),
            ));
        };
        let tall = self.canvas_tall().ok_or(ShellError::NoProject)?;
        let (x, y, z) = match view {
            MapView::Top => (point[0], y, point[1]),
            MapView::Side => (x, -point[1] / tall, point[0]),
        };
        let draft = self.session_draft()?;
        let (segment, _) = super::locate(draft, segment_id).ok_or(ShellError::NoProject)?;
        let space = segment.clip.space.clone();
        let stored = (segment.clip.transform.x, segment.clip.transform.y);
        // Only what the view moves is set; a value it leaves is kept as
        // stored, so an unkeyed edit does not write a keyed one's sample.
        let (set_x, set_y) = match view {
            MapView::Top => (x, stored.1),
            MapView::Side => (stored.0, y),
        };
        let place = if self.camera().is_some() {
            self.key_setting_here(KeyedSetting::CameraPosition, vec![x, y])
                .unwrap_or_else(|| Request::SetPosition {
                    segment_id: segment_id.clone(),
                    x: set_x,
                    y: set_y,
                })
        } else {
            self.keyed_request(segment_id, |pose| {
                pose.x = x;
                pose.y = y;
            })
            .unwrap_or_else(|| Request::SetPosition {
                segment_id: segment_id.clone(),
                x: set_x,
                y: set_y,
            })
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
