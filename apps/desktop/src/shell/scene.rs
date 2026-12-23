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
        let seen = self.seen_draft()?;
        let draft = &*seen;
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
            root: self.path.as_deref(),
        };
        let mut map = cutlass_editor::scene_map(draft, self.playhead, &sizes, view)?;
        // A camera lent from above is shown, but is not a clip here.
        if matches!(seen, std::borrow::Cow::Owned(_)) {
            map.camera.segment_id = None;
        }
        Some(map)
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

/// A picture, title, sticker or shape's own 3D pose: whether it is drawn
/// in 3D, how far toward the viewer it stands (half canvas widths), and
/// how far it tips back about its middle line across and turns about its
/// middle line up (degrees), and how far toward the viewer the point it
/// tilts and turns about lies from it (half canvas widths; negative is
/// behind, so a turn swings it round that point).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipSpace {
    pub on: bool,
    pub z: f64,
    pub tilt: f64,
    pub turn: f64,
    pub pivot_depth: f64,
    /// Left out while the camera sees its back.
    pub hide_back: bool,
    /// The lens in mm of a camera of its own, 0 for the canvas's.
    pub own_lens: f64,
    /// How deep the card is, in half canvas widths at its scale 1.
    pub thickness: f64,
    /// Its sides' colour, or `None` for the default grey.
    pub edge: Option<[u8; 3]>,
    /// Degrees it curls across its width.
    pub bend: f64,
    /// How far the canvas wave pushes it, in half canvas widths.
    pub wave: f64,
    /// The wave's length in half canvas widths, 0 read as 1.
    pub wave_length: f64,
    /// Where the wave starts, in degrees.
    pub wave_phase: f64,
}

impl Shell {
    /// The selected clip's own 3D pose at the playhead, keys read; `None`
    /// for a camera or a clip with no pose to place (sound, an effect).
    #[must_use]
    pub fn clip_space(&self) -> Option<ClipSpace> {
        let draft = self.draft()?;
        let segment = self.selected_segment()?;
        // Something drawn with a place of its own: a picture, a title or
        // caption, a shape, a sticker, a colour or a compound clip.
        match draft.materials.get(segment.material_id.as_str()) {
            Some(
                MaterialRef::Video(_)
                | MaterialRef::Text(_)
                | MaterialRef::Shape(_)
                | MaterialRef::Draft(_)
                | MaterialRef::Color(_)
                | MaterialRef::Other(_),
            ) => {}
            _ => return None,
        }
        let (clip, _) = clip_at(
            segment,
            &draft.keyframe_graph_list,
            self.playhead_on(segment),
        )?;
        Some(ClipSpace {
            // A 3D model stands in the scene whatever its clip says.
            on: clip.space.on || cutlass_eval::shows_model(draft, segment),
            z: clip.space.z,
            tilt: clip.space.rotation_x,
            turn: clip.space.rotation_y,
            pivot_depth: clip.space.pivot_z,
            hide_back: clip.space.hide_back,
            own_lens: clip.space.lens().unwrap_or(0.0),
            thickness: clip.space.thickness,
            edge: edge_rgb(&clip.space.edge),
            bend: clip.space.bend,
            wave: clip.space.wave,
            wave_length: clip.space.wave_length,
            wave_phase: clip.space.wave_phase,
        })
    }

    /// Draw the selected clip in 3D, or flat again, its depth and tilts
    /// kept for when it is put back. One undo step.
    pub fn set_clip_in_3d(&mut self, on: bool) -> Result<(), ShellError> {
        self.edit_clip_space(|space| space.on = on)
    }

    /// How far toward the viewer the selected clip stands, in half canvas
    /// widths; keyed at the playhead when its depth has keys.
    pub fn set_clip_depth(&mut self, z: f64) -> Result<(), ShellError> {
        self.set_clip_space(KeyedSetting::Depth, z, |space| space.z = z)
    }

    /// How far the selected clip tips back about its middle line across,
    /// in degrees; keyed at the playhead when its tilt has keys.
    pub fn set_clip_tilt(&mut self, degrees: f64) -> Result<(), ShellError> {
        self.set_clip_space(KeyedSetting::CameraTilt, degrees, |space| {
            space.rotation_x = degrees;
        })
    }

    /// How far the selected clip turns about its middle line up, in
    /// degrees; keyed at the playhead when its turn has keys.
    pub fn set_clip_turn(&mut self, degrees: f64) -> Result<(), ShellError> {
        self.set_clip_space(KeyedSetting::CameraPan, degrees, |space| {
            space.rotation_y = degrees;
        })
    }

    /// How far toward the viewer of the selected clip the point it tilts
    /// and turns about lies, in half canvas widths: negative puts it behind
    /// the card, so a turn swings the card round it. Not keyed.
    pub fn set_clip_pivot_depth(&mut self, depth: f64) -> Result<(), ShellError> {
        let segment_id = self.clip_space_segment()?;
        if !depth.is_finite() {
            return Err(ShellError::Unavailable("that is not a number".to_owned()));
        }
        self.apply(Request::SetPivotDepth { segment_id, depth })
    }

    /// Leave the selected clip out while the camera sees its back, or draw
    /// its back mirrored again. One undo step.
    pub fn set_clip_hide_back(&mut self, hide: bool) -> Result<(), ShellError> {
        let segment_id = self.clip_space_segment()?;
        self.apply(Request::SetHideBack { segment_id, hide })
    }

    /// See the selected clip through a camera of its own with a `lens` in
    /// mm, or the canvas's again with 0. One undo step.
    pub fn set_clip_own_lens(&mut self, lens: f64) -> Result<(), ShellError> {
        let segment_id = self.clip_space_segment()?;
        self.apply(Request::SetOwnCamera { segment_id, lens })
    }

    /// Make the selected clip a slab `thickness` half canvas widths deep
    /// at its scale 1, its sides `edge` (`#rrggbb`, empty for grey). One
    /// undo step; not keyed.
    pub fn set_clip_thickness(&mut self, thickness: f64, edge: &str) -> Result<(), ShellError> {
        let segment_id = self.clip_space_segment()?;
        self.apply(Request::SetThickness {
            segment_id,
            thickness,
            edge: edge.to_owned(),
        })
    }

    /// Curl the selected clip `degrees` across its width; keyed at the
    /// playhead when its bend has keys.
    pub fn set_clip_bend(&mut self, degrees: f64) -> Result<(), ShellError> {
        self.set_clip_warp(KeyedSetting::Bend, degrees, |space| space.bend = degrees)
    }

    /// How far the canvas wave pushes the selected clip, in half canvas
    /// widths; keyed at the playhead when it has keys.
    pub fn set_clip_wave(&mut self, height: f64) -> Result<(), ShellError> {
        self.set_clip_warp(KeyedSetting::Wave, height, |space| space.wave = height)
    }

    /// Where the canvas wave starts, in degrees; keyed at the playhead
    /// when it has keys.
    pub fn set_clip_wave_phase(&mut self, degrees: f64) -> Result<(), ShellError> {
        self.set_clip_warp(KeyedSetting::WavePhase, degrees, |space| {
            space.wave_phase = degrees;
        })
    }

    /// The canvas wave's length, in half canvas widths. Not keyed.
    pub fn set_clip_wave_length(&mut self, length: f64) -> Result<(), ShellError> {
        let segment_id = self.clip_space_segment()?;
        let mut space = self.stored_space(&segment_id)?;
        space.wave_length = length;
        self.apply(bend_request(segment_id, &space))
    }

    /// Key `setting` as `value` at the playhead when it is keyed, else
    /// set the clip's stored bend and wave with `edit`.
    fn set_clip_warp(
        &mut self,
        setting: KeyedSetting,
        value: f64,
        edit: impl FnOnce(&mut cutlass_model::Space),
    ) -> Result<(), ShellError> {
        let segment_id = self.clip_space_segment()?;
        if !value.is_finite() {
            return Err(ShellError::Unavailable("that is not a number".to_owned()));
        }
        if let Some(key) = self.key_setting_here(setting, vec![value]) {
            return self.apply(key);
        }
        let mut space = self.stored_space(&segment_id)?;
        edit(&mut space);
        self.apply(bend_request(segment_id, &space))
    }

    /// Stand the selected clip back on the canvas plane, facing straight
    /// on and turning about its own pivot, still in 3D: one undo step,
    /// keyed parts keyed back at the playhead.
    pub fn reset_clip_space(&mut self) -> Result<(), ShellError> {
        let segment_id = self.clip_space_segment()?;
        let mut requests = Vec::new();
        let mut space = self.stored_space(&segment_id)?;
        for setting in [
            KeyedSetting::Depth,
            KeyedSetting::CameraTilt,
            KeyedSetting::CameraPan,
        ] {
            if let Some(key) = self.key_setting_here(setting, vec![0.0]) {
                requests.push(key);
                continue;
            }
            match setting {
                KeyedSetting::Depth => space.z = 0.0,
                KeyedSetting::CameraTilt => space.rotation_x = 0.0,
                _ => space.rotation_y = 0.0,
            }
        }
        if space.pivot_z != 0.0 {
            requests.push(Request::SetPivotDepth {
                segment_id: segment_id.clone(),
                depth: 0.0,
            });
        }
        requests.push(space_request(segment_id, &space));
        self.apply_requests(&requests)
    }

    /// Key `setting` as `value` at the playhead when it is keyed, else
    /// set it on the clip's stored pose.
    fn set_clip_space(
        &mut self,
        setting: KeyedSetting,
        value: f64,
        edit: impl FnOnce(&mut cutlass_model::Space),
    ) -> Result<(), ShellError> {
        self.clip_space_segment()?;
        if !value.is_finite() {
            return Err(ShellError::Unavailable("that is not a number".to_owned()));
        }
        if let Some(key) = self.key_setting_here(setting, vec![value]) {
            return self.apply(key);
        }
        self.edit_clip_space(edit)
    }

    /// Change the selected clip's stored 3D pose with `edit`.
    fn edit_clip_space(
        &mut self,
        edit: impl FnOnce(&mut cutlass_model::Space),
    ) -> Result<(), ShellError> {
        let segment_id = self.clip_space_segment()?;
        let mut space = self.stored_space(&segment_id)?;
        edit(&mut space);
        self.apply(space_request(segment_id, &space))
    }

    /// The selected clip, when it has a 3D pose of its own to set.
    fn clip_space_segment(&self) -> Result<SegmentId, ShellError> {
        if self.clip_space().is_none() {
            return Err(ShellError::Unavailable(
                "3D belongs on a picture, title, sticker or shape".to_owned(),
            ));
        }
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        Ok(segment_id)
    }

    /// Clip `segment_id`'s 3D pose as stored, keys aside.
    fn stored_space(&self, segment_id: &SegmentId) -> Result<cutlass_model::Space, ShellError> {
        let draft = self.session_draft()?;
        let (segment, _) = super::locate(draft, segment_id).ok_or(ShellError::NoProject)?;
        Ok(cutlass_model::Space {
            on: segment.clip.space.on || cutlass_eval::shows_model(draft, segment),
            ..segment.clip.space.clone()
        })
    }
}

/// A stored `#rrggbb` edge colour as bytes.
fn edge_rgb(text: &str) -> Option<[u8; 3]> {
    let digits = text.strip_prefix('#')?;
    if digits.len() != 6 || !digits.is_ascii() {
        return None;
    }
    let channel = |at: usize| u8::from_str_radix(digits.get(at..at + 2)?, 16).ok();
    Some([channel(0)?, channel(2)?, channel(4)?])
}

fn bend_request(segment_id: SegmentId, space: &cutlass_model::Space) -> Request {
    Request::SetBend {
        segment_id,
        bend: space.bend,
        wave: space.wave,
        wave_length: space.wave_length,
        wave_phase: space.wave_phase,
    }
}

fn space_request(segment_id: SegmentId, space: &cutlass_model::Space) -> Request {
    Request::SetSpace {
        segment_id,
        on: space.on,
        z: space.z,
        rotation_x: space.rotation_x,
        rotation_y: space.rotation_y,
    }
}
