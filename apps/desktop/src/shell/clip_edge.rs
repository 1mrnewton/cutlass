//! The selected picture clip's round corners and border, in canvas pixels
//! at its own size. A video, photo or compound clip has them; a shape has
//! its own.

use cutlass_model::{ClipEdgeKey as Key, ClipEdgeLook, MaterialRef};
use cutlass_session::Request;

use super::{KeyedSetting, Shell, ShellError};

impl Shell {
    /// The selected clip's corners and border at the playhead, none for a
    /// clip that takes none.
    #[must_use]
    pub fn card_edge(&self) -> Option<ClipEdgeLook> {
        let (draft, segment) = (self.draft()?, self.selected_segment()?);
        let boxed = matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(_) | MaterialRef::Draft(_))
        );
        // A sound pulled out of a video keeps the video's material.
        self.picture_segment("").ok()?;
        (boxed && !segment.frameless && !cutlass_eval::shows_model(draft, segment)).then(|| {
            cutlass_model::clip_edge_at(segment, &draft.keyframe_graph_list, self.playhead)
        })
    }

    /// Set the parts of the selected clip's edge that are given, with a key
    /// at the playhead for one that is keyed. One undo step.
    pub fn set_clip_edge(
        &mut self,
        corners: Option<f64>,
        border_width: Option<f64>,
        border_color: Option<&str>,
    ) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("corners and a border belong on a picture")?;
        self.refuse_locked(&segment_id)?;
        let color = border_color.and_then(cutlass_model::edge_color);
        let mut requests = vec![Request::SetClipEdge {
            segment_id,
            corners,
            border_width,
            border_color: border_color.map(str::to_owned),
        }];
        requests.extend(
            [
                (Key::Corners, corners.map(|value| vec![value])),
                (Key::BorderWidth, border_width.map(|value| vec![value])),
                (Key::BorderColor, color.map(|rgb| rgb.to_vec())),
            ]
            .into_iter()
            .filter_map(|(key, values)| {
                self.key_setting_here(KeyedSetting::ClipEdge(key), values?)
            }),
        );
        self.apply_requests(&requests)
    }
}
