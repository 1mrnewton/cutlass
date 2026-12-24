//! The inspector's edits on the selected clip. The model each shell shares
//! (panels, text look, decibels, letter case) is in `cutlass_editor`. Each
//! edit is one session request, so each is one undo step.

use cutlass_editor::{
    BACKGROUND_ALPHA_START, BACKGROUND_ROUND_START, GLOW_RANGE_START, GLOW_STRENGTH_START,
    OUTLINE_START, RAYS_RANGE_START, RAYS_STRENGTH_START, SHADOW_BLUR_START, SHADOW_DISTANCE_START,
    panel_of, starting,
};
pub use cutlass_editor::{LetterCase, Panel, SILENT_DB, TextLook, gain_of_db, volume_db};
use cutlass_model::{MaterialEffect, MaterialId, MaterialRef, Micros, SegmentId, WordColumns};
use cutlass_session::Request;

use std::path::PathBuf;

use super::{Shell, ShellError};

/// A setting keyed on its own: a key on one never keys another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyedSetting {
    Position,
    Scale,
    Rotation,
    Opacity,
    /// Every mask value at once, as taking the mask off clears them.
    Mask,
    MaskPosition,
    MaskSize,
    MaskRotation,
    MaskFeather,
    MaskRound,
    Volume,
    TextColor,
    /// One colour Adjust slider.
    Adjust(cutlass_effects::AdjustKey),
    /// A filter's Amount.
    FilterStrength,
    LutStrength,
    ChromaStrength,
    ChromaShadow,
    /// A recipe effect's control, by the key name its bundled recipe gives.
    EffectControl(&'static str),
    /// One of a text's style settings.
    TextStyle(cutlass_model::TextStyleKey),
    /// One of a shape's own settings.
    ShapeStyle(cutlass_model::ShapeStyleKey),
    /// A shape's fill colour.
    ShapeFillColor,
    /// A picture clip's corners, border width or border colour.
    ClipEdge(cutlass_model::ClipEdgeKey),
    /// One HSL slider: the colour, 0 red to 7 magenta, and the part, 0
    /// hue, 1 saturation, 2 lightness.
    Hsl(u8, u8),
    /// A colour wheel's puck.
    WheelPuck(cutlass_effects::Wheel),
    /// A colour wheel's brightness ring.
    WheelLuma(cutlass_effects::Wheel),
    /// A title's glow Intensity.
    GlowStrength,
    /// How far a title's glow reaches.
    GlowRange,
    /// A clip's Relight strength.
    RelightStrength,
    /// The Custom light's color.
    RelightColor,
    /// The Custom light's direction.
    RelightAngle,
    /// One of Retouch's skin sliders.
    Skin(cutlass_effects::SkinKey),
    /// A clip's canvas color, under its letterbox.
    CanvasColor,
    /// Motion blur's Blur.
    MotionBlurLength,
    /// Motion blur's Blend.
    MotionBlurBlend,
    /// Where a camera stands across and up.
    CameraPosition,
    /// How far toward the viewer a clip in 3D stands, or how far back a
    /// camera does.
    Depth,
    /// How far a camera looks up.
    CameraTilt,
    /// How far a camera looks right.
    CameraPan,
    /// How far a camera spins.
    CameraRoll,
    /// How far a clip in 3D curls across its width.
    Bend,
    /// How far the canvas wave pushes a clip in 3D.
    Wave,
    /// Where the canvas wave starts.
    WavePhase,
    /// A camera's lens.
    CameraLens,
    /// The depth a camera keeps sharp.
    CameraFocus,
    /// How soft a camera draws what is off its focus.
    CameraBlur,
}

impl KeyedSetting {
    /// The mask's parts, each keyed on its own, with where its values sit
    /// in [`cutlass_model::MASK_KEYS`].
    pub const MASK_PARTS: [(Self, std::ops::Range<usize>); 5] = [
        (Self::MaskPosition, 0..2),
        (Self::MaskSize, 2..4),
        (Self::MaskRotation, 4..5),
        (Self::MaskFeather, 5..6),
        (Self::MaskRound, 6..7),
    ];
}

impl KeyedSetting {
    /// The key names the setting is stored under.
    #[must_use]
    pub fn names(&self) -> &[&'static str] {
        match self {
            Self::Position => &cutlass_model::POSITION_KEYS,
            Self::Scale => &cutlass_model::SCALE_KEYS,
            Self::Rotation => &cutlass_model::ROTATION_KEYS,
            Self::Opacity => &cutlass_model::OPACITY_KEYS,
            Self::Mask => &cutlass_model::MASK_KEYS,
            Self::MaskPosition => &cutlass_model::MASK_POSITION_KEYS,
            Self::MaskSize => &cutlass_model::MASK_SIZE_KEYS,
            Self::MaskRotation => &cutlass_model::MASK_ROTATION_KEYS,
            Self::MaskFeather => &cutlass_model::MASK_FEATHER_KEYS,
            Self::MaskRound => &cutlass_model::MASK_ROUND_KEYS,
            Self::Volume => &[cutlass_model::VOLUME_KEY],
            Self::Adjust(key) => key.keyframes(),
            Self::FilterStrength => &cutlass_model::FILTER_STRENGTH_KEYS,
            Self::LutStrength => &cutlass_model::LUT_STRENGTH_KEYS,
            Self::ChromaStrength => &cutlass_model::CHROMA_STRENGTH_KEYS,
            Self::ChromaShadow => &cutlass_model::CHROMA_SHADOW_KEYS,
            Self::EffectControl(name) => std::slice::from_ref(name),
            Self::TextStyle(key) => key.names(),
            Self::ShapeStyle(key) => key.names(),
            Self::ShapeFillColor => &cutlass_model::SHAPE_FILL_COLOR_KEYS,
            Self::ClipEdge(key) => key.names(),
            Self::Hsl(color, part) => {
                cutlass_effects::hsl_keys(usize::from(*color), usize::from(*part))
            }
            Self::WheelPuck(wheel) => wheel.puck_keys(),
            Self::WheelLuma(wheel) => wheel.luma_keys(),
            Self::GlowStrength => &cutlass_model::GLOW_STRENGTH_KEYS,
            Self::GlowRange => &cutlass_model::GLOW_RANGE_KEYS,
            Self::RelightStrength => &cutlass_model::RELIGHT_STRENGTH_KEYS,
            Self::RelightColor => &cutlass_model::RELIGHT_COLOR_KEYS,
            Self::RelightAngle => &cutlass_model::RELIGHT_ANGLE_KEYS,
            Self::Skin(key) => key.keyframes(),
            Self::CanvasColor => &cutlass_model::CANVAS_COLOR_KEYS,
            Self::MotionBlurLength => &cutlass_model::MOTION_BLUR_LENGTH_KEYS,
            Self::MotionBlurBlend => &cutlass_model::MOTION_BLUR_BLEND_KEYS,
            Self::TextColor => &cutlass_model::TEXT_COLOR_KEYS,
            Self::CameraPosition => &cutlass_model::POSITION_KEYS,
            Self::Depth => &[cutlass_model::POSITION_Z_KEY],
            Self::CameraTilt => &[cutlass_model::ROTATION_X_KEY],
            Self::CameraPan => &[cutlass_model::ROTATION_Y_KEY],
            Self::CameraRoll => &cutlass_model::ROTATION_KEYS,
            Self::Bend => &[cutlass_model::BEND_KEY],
            Self::Wave => &[cutlass_model::WAVE_KEY],
            Self::WavePhase => &[cutlass_model::WAVE_PHASE_KEY],
            Self::CameraLens => &[cutlass_model::CAMERA_LENS_KEY],
            Self::CameraFocus => &[cutlass_model::CAMERA_FOCUS_KEY],
            Self::CameraBlur => &[cutlass_model::CAMERA_BLUR_KEY],
        }
    }
}

impl Shell {
    /// The panel the selected clip opens.
    #[must_use]
    pub fn panel(&self) -> Option<Panel> {
        let draft = self.draft()?;
        let id = self.selected()?;
        draft.tracks.iter().find_map(|track| {
            track
                .segments
                .iter()
                .find(|segment| &segment.id == id)
                .map(|segment| panel_of(draft, track, segment))
        })
    }

    /// The selected title's outline, shadow, box, and glow.
    #[must_use]
    pub fn text_look(&self) -> Option<TextLook> {
        cutlass_editor::text_look_at(self.draft()?, self.selected_segment()?, self.playhead)
    }

    /// The keys for each keyed text style setting in `parts` (the setting
    /// and its new value) whose value changes, at the playhead.
    fn style_keys(&self, parts: &[(cutlass_model::TextStyleKey, f64)]) -> Vec<Request> {
        let (Some(draft), Some(segment)) = (self.draft(), self.selected_segment()) else {
            return Vec::new();
        };
        parts
            .iter()
            .filter(|(key, value)| {
                super::text_style_now(draft, segment, self.playhead, *key)
                    .is_some_and(|now| (now - value).abs() > 1e-9)
            })
            .filter_map(|(key, value)| {
                self.key_setting_here(KeyedSetting::TextStyle(*key), vec![*value])
            })
            .collect()
    }

    /// The selected effect, filter, or adjustment's stored name.
    #[must_use]
    pub fn effect_name(&self) -> Option<String> {
        let draft = self.draft()?;
        let segment = self.selected_segment()?;
        Some(cutlass_editor::effect_title(draft, segment))
    }

    /// The effects that run over the one selected clip alone, for its
    /// menu's Edit effects row. Empty with several clips picked.
    #[must_use]
    pub fn clip_effects(&self) -> Vec<cutlass_editor::ClipEffect> {
        let (Some(draft), [clip]) = (self.draft(), self.selection()) else {
            return Vec::new();
        };
        cutlass_editor::effects_on(draft, clip)
    }

    /// Pick the effect `effect` that runs over the selected clip, so the
    /// inspector shows its settings as it does for any effect clip.
    pub fn edit_clip_effect(&mut self, effect: &SegmentId) -> Result<(), ShellError> {
        if !self
            .clip_effects()
            .iter()
            .any(|on| on.segment_id == *effect)
        {
            return Err(ShellError::Unavailable(
                "that effect is not on the selected clip".to_owned(),
            ));
        }
        self.select(Some(effect.clone()));
        Ok(())
    }

    /// Whether the selected clip is a bundled filter, whose Amount is
    /// played and so can be keyed.
    #[must_use]
    pub fn is_filter(&self) -> bool {
        let (Some(draft), Some(segment)) = (self.draft(), self.selected_segment()) else {
            return false;
        };
        cutlass_effects::segment_look(draft, segment).is_some()
    }

    /// The selected effect, filter, or adjustment's strength from 0 to 1. A
    /// filter with none stored reads as the halfway default.
    #[must_use]
    pub fn effect_strength(&self) -> Option<f64> {
        let draft = self.draft()?;
        let segment = self.selected_segment()?;
        // A filter's keyed Amount shows where the playhead is.
        if self.is_filter()
            && let Some(keyed) = cutlass_effects::keyed_unit(
                segment,
                &draft.keyframe_graph_list,
                &cutlass_model::FILTER_STRENGTH_KEYS,
                self.playhead,
            )
        {
            return Some(f64::from(keyed));
        }
        match draft.materials.get(segment.material_id.as_str())? {
            // A recipe's controls set how strong it is.
            MaterialRef::VideoEffect(effect)
                if cutlass_effects::recipe(&effect.effect_id).is_some() =>
            {
                None
            }
            MaterialRef::VideoEffect(effect) => Some(effect.value),
            MaterialRef::Effect(effect) if effect.kind != MaterialEffect::BLOOM => {
                Some(effect.value.unwrap_or(MaterialEffect::MAPPING_VALUE))
            }
            _ => None,
        }
    }

    /// Store the selected effect, filter, or adjustment's strength. A split
    /// clip's halves get their own once one changes. One undo restores it.
    pub fn set_effect_strength(&mut self, value: f64) -> Result<(), ShellError> {
        let segment_id = self.selected_or_refuse()?;
        self.refuse_locked(&segment_id)?;
        if self.is_filter()
            && let Some(key) = self.key_setting_here(KeyedSetting::FilterStrength, vec![value])
        {
            return self.apply(key);
        }
        let material_id = MaterialId::new(self.fresh("effect"));
        self.apply(Request::SetEffectStrength {
            segment_id,
            material_id,
            value,
        })
    }

    /// The selected recipe effect's own controls, each with the value its
    /// clip holds, or its default. `None` when the selection is not a
    /// recipe effect; empty when the recipe has no controls.
    #[must_use]
    pub fn effect_controls(&self) -> Option<Vec<(cutlass_effects::Control, f32)>> {
        cutlass_editor::effect_controls(self.draft()?, self.selected()?, self.playhead)
    }

    /// Read the effects kept with "Save as preset" from `folder` and save
    /// new ones there from now on. A folder that is not there holds none.
    pub fn keep_effects_folder(&mut self, folder: PathBuf) {
        // A file that is not a recipe of yours is left off the shelf, as a
        // file that is not a sticker is.
        let _refused = cutlass_effects::load_mine(&folder);
        self.effects_folder = Some(folder);
    }

    /// The selected effect and the ones it runs with on its clip, bottom
    /// first, as "Save as preset" keeps them: at the playhead when the
    /// effect covers it, else at its start.
    fn effect_preset_stack(
        &self,
    ) -> Option<
        Vec<(
            &'static cutlass_effects::Recipe,
            std::collections::BTreeMap<String, f32>,
        )>,
    > {
        let draft = self.draft()?;
        let segment = self.selected()?;
        let time = cutlass_editor::effect_preset_time(draft, segment, self.playhead)?;
        let stack = cutlass_eval::effect_stack(draft, segment, time);
        (!stack.is_empty()).then_some(stack)
    }

    /// Whether the selection is an effect that can be kept as a preset.
    #[must_use]
    pub fn can_save_effect_preset(&self) -> bool {
        self.effect_preset_stack().is_some()
    }

    /// How many effects "Save as preset" would keep together.
    #[must_use]
    pub fn effect_preset_size(&self) -> usize {
        self.effect_preset_stack().map_or(0, |stack| stack.len())
    }

    /// Keep the selected effect, with the effects it runs with on its
    /// clip and the values they are set to, as one effect of your own
    /// named `name`, on the effects shelf for every project.
    pub fn save_effect_preset(&mut self, name: &str) -> Result<(), ShellError> {
        let folder = self
            .effects_folder
            .clone()
            .ok_or_else(|| ShellError::Unavailable("there is no presets folder".to_owned()))?;
        let stack = self.effect_preset_stack().ok_or_else(|| {
            ShellError::Unavailable("pick an effect clip to keep as a preset".to_owned())
        })?;
        let recipe = cutlass_effects::merge_stack(name, &stack)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        cutlass_effects::save_mine(&folder, &recipe)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        self.set_notice(format!("Saved {} to Yours in Effects", recipe.name));
        Ok(())
    }

    /// Take your own effect `card_id` off the effects shelf. The projects
    /// it is used in keep it.
    pub fn delete_effect_preset(&mut self, card_id: &str) -> Result<(), ShellError> {
        let folder = self
            .effects_folder
            .clone()
            .ok_or_else(|| ShellError::Unavailable("there is no presets folder".to_owned()))?;
        let effect_id = cutlass_editor::effect_of_card(card_id)
            .filter(|effect_id| cutlass_effects::is_mine(effect_id))
            .ok_or_else(|| ShellError::Unavailable("the card is not your effect".to_owned()))?;
        cutlass_effects::remove_mine(&folder, &effect_id)
            .map_err(|error| ShellError::Unavailable(error.to_string()))
    }

    /// The keyed setting for the selected recipe effect's control `id`,
    /// when it can be keyed.
    #[must_use]
    pub fn effect_control_setting(&self, id: &str) -> Option<KeyedSetting> {
        cutlass_editor::effect_control_key(self.draft()?, self.selected()?, id)
            .map(KeyedSetting::EffectControl)
    }

    /// Store `value` for the selected effect's control `control`. A split
    /// clip's halves get their own once one changes. One undo restores it.
    pub fn set_effect_control(&mut self, control: &str, value: f64) -> Result<(), ShellError> {
        let segment_id = self.selected_or_refuse()?;
        self.refuse_locked(&segment_id)?;
        let material_id = MaterialId::new(self.fresh("effect"));
        let request = self
            .draft()
            .and_then(|draft| {
                cutlass_editor::effect_control_request(
                    draft,
                    &segment_id,
                    self.playhead,
                    control,
                    value,
                    material_id,
                )
            })
            .ok_or_else(|| ShellError::Unavailable("the effect has no such setting".to_owned()))?;
        self.apply(request)
    }

    /// Whether the selected recipe effect runs over its whole clip, when
    /// it has a keyed run that can fit. `None` for an effect that only
    /// holds, waves or drifts, or a clip that is not one.
    #[must_use]
    pub fn effect_fit(&self) -> Option<bool> {
        cutlass_editor::effect_fit(self.draft()?, self.selected()?)
    }

    /// Run the selected effect over its whole clip, or on its own clock.
    /// A split clip's halves get their own once one changes. One undo
    /// restores it.
    pub fn set_effect_fit(&mut self, fit: bool) -> Result<(), ShellError> {
        let segment_id = self.selected_or_refuse()?;
        self.refuse_locked(&segment_id)?;
        let material_id = MaterialId::new(self.fresh("effect"));
        let request = self
            .draft()
            .and_then(|draft| {
                cutlass_editor::effect_fit_request(draft, &segment_id, fit, material_id)
            })
            .ok_or_else(|| {
                ShellError::Unavailable("the effect has no animation to fit".to_owned())
            })?;
        self.apply(request)
    }

    /// Turn the selected picture to `degrees`, clockwise on the preview.
    /// One undo restores the previous turn.
    pub fn set_rotation(&mut self, degrees: f64) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a turn belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        let request = self.keyed_request(&segment_id, |pose| pose.rotation = degrees);
        self.apply(request.unwrap_or(Request::SetRotation {
            segment_id,
            degrees,
        }))
    }

    /// The timeline times of clip `segment_id`'s keys that lie on it.
    #[must_use]
    pub fn clip_key_times(&self, segment_id: &SegmentId) -> Vec<Micros> {
        let Some(draft) = self.draft() else {
            return Vec::new();
        };
        let Some(segment) = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == *segment_id)
        else {
            return Vec::new();
        };
        let start = segment.target.start.0;
        cutlass_model::key_offsets(segment)
            .into_iter()
            .filter(|offset| (0..=segment.target.duration.0).contains(&offset.0))
            .map(|offset| Micros(start.saturating_add(offset.0)))
            .collect()
    }

    /// Move clip `segment_id`'s keys at timeline time `from` to the frame
    /// nearest `to`, kept on the clip. One undo step.
    pub fn move_clip_key(
        &mut self,
        segment_id: &SegmentId,
        from: Micros,
        to: Micros,
    ) -> Result<(), ShellError> {
        self.refuse_locked(segment_id)?;
        let draft = self.session_draft()?;
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == *segment_id)
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        let (start, length) = (segment.target.start.0, segment.target.duration.0);
        let rate = draft
            .frame_rate()
            .unwrap_or(cutlass_model::FrameRate::FPS_30);
        let snapped = rate
            .frame_index(Micros(to.0.max(0)))
            .and_then(|index| {
                let below = rate.frame_start(index)?;
                let above = rate.frame_start(index + 1)?;
                Some(if to.0 - below.0 <= above.0 - to.0 {
                    below
                } else {
                    above
                })
            })
            .unwrap_or(to);
        let from_offset = Micros(from.0 - start);
        // Dragging one of several picked keys moves them all by as much,
        // as far as the first and last of them can go on the clip.
        let together: Vec<Micros> = self
            .selected_keys
            .iter()
            .filter(|(id, _)| id == segment_id)
            .map(|(_, offset)| *offset)
            .collect();
        if together.len() > 1 && together.contains(&from_offset) {
            let first = together.iter().map(|offset| offset.0).min().unwrap_or(0);
            let last = together.iter().map(|offset| offset.0).max().unwrap_or(0);
            let delta =
                (snapped.0 - start - from_offset.0).clamp(-first, (length - last).max(-first));
            if delta == 0 {
                return Ok(());
            }
            let request = cutlass_editor::move_keys(draft, segment_id, &together, delta)
                .ok_or_else(|| ShellError::Unavailable("a key is already there".to_owned()))?;
            self.apply(request)?;
            for (id, offset) in &mut self.selected_keys {
                if id == segment_id {
                    offset.0 += delta;
                }
            }
            return Ok(());
        }
        let offset = Micros((snapped.0 - start).clamp(0, length));
        if offset == from_offset {
            return Ok(());
        }
        let request = cutlass_editor::move_key(draft, segment_id, from_offset, offset)
            .ok_or_else(|| ShellError::Unavailable("a key is already there".to_owned()))?;
        self.apply(request)?;
        // The key that was dragged stays the picked one.
        self.selected_keys = vec![(segment_id.clone(), offset)];
        Ok(())
    }

    /// The key of clip `segment_id` at timeline time `time`, as the clip
    /// and the time from its start, when it has one there.
    fn key_at(&self, segment_id: &SegmentId, time: Micros) -> Option<(SegmentId, Micros)> {
        if !self.clip_key_times(segment_id).contains(&time) {
            return None;
        }
        let start = self
            .draft()?
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == *segment_id)?
            .target
            .start
            .0;
        Some((segment_id.clone(), Micros(time.0 - start)))
    }

    /// Pick the keyframe of clip `segment_id` at timeline time `time`
    /// alone, so Delete takes it and not the clip. A time with no key
    /// picks nothing.
    pub fn select_clip_key(&mut self, segment_id: &SegmentId, time: Micros) {
        self.selected_keys = self.key_at(segment_id, time).into_iter().collect();
    }

    /// Add the keyframe of clip `segment_id` at timeline time `time` to
    /// the picked ones, or take it out when it is one of them: a click
    /// with Shift or Command held.
    pub fn toggle_clip_key(&mut self, segment_id: &SegmentId, time: Micros) {
        let Some(key) = self.key_at(segment_id, time) else {
            return;
        };
        match self.selected_keys.iter().position(|picked| *picked == key) {
            Some(at) => {
                self.selected_keys.remove(at);
            }
            None => self.selected_keys.push(key),
        }
    }

    /// Whether the keyframe of clip `segment_id` at timeline time `time`
    /// is one of the picked ones.
    #[must_use]
    pub fn clip_key_picked(&self, segment_id: &SegmentId, time: Micros) -> bool {
        self.selected_clip_keys()
            .iter()
            .any(|(id, at)| id == segment_id && *at == time)
    }

    /// The picked keyframes, each as its clip and its timeline time, in
    /// the order they were picked. One whose clip is no longer selected,
    /// or that has no key there any more, is left out.
    #[must_use]
    pub fn selected_clip_keys(&self) -> Vec<(SegmentId, Micros)> {
        let Some(draft) = self.draft() else {
            return Vec::new();
        };
        self.selected_keys
            .iter()
            .filter(|(segment_id, _)| self.is_selected(segment_id))
            .filter_map(|(segment_id, offset)| {
                let segment = draft
                    .tracks
                    .iter()
                    .flat_map(|track| &track.segments)
                    .find(|segment| segment.id == *segment_id)?;
                cutlass_model::key_offsets(segment)
                    .contains(offset)
                    .then(|| {
                        (
                            segment_id.clone(),
                            Micros(segment.target.start.0.saturating_add(offset.0)),
                        )
                    })
            })
            .collect()
    }

    /// The keyframe picked last, as its clip and its timeline time.
    #[must_use]
    pub fn selected_clip_key(&self) -> Option<(SegmentId, Micros)> {
        self.selected_clip_keys().pop()
    }

    /// Take the picked keyframes off their clips: every key at each of
    /// those times, whatever it keys. The clips stay. One undo step.
    pub fn remove_selected_key(&mut self) -> Result<(), ShellError> {
        let live = self.selected_clip_keys();
        let nothing = || ShellError::Unavailable("no keyframe is selected".to_owned());
        if live.is_empty() {
            return Err(nothing());
        }
        // The picked keys by clip, as times from each clip's start.
        let mut by_clip: Vec<(SegmentId, Vec<Micros>)> = Vec::new();
        for (segment_id, offset) in &self.selected_keys {
            if !live.iter().any(|(id, _)| id == segment_id) {
                continue;
            }
            match by_clip.iter_mut().find(|(id, _)| id == segment_id) {
                Some((_, offsets)) => offsets.push(*offset),
                None => by_clip.push((segment_id.clone(), vec![*offset])),
            }
        }
        for (segment_id, _) in &by_clip {
            self.refuse_locked(segment_id)?;
        }
        let draft = self.session_draft()?;
        let requests: Vec<_> = by_clip
            .iter()
            .filter_map(|(segment_id, offsets)| {
                cutlass_editor::remove_keys(draft, segment_id, offsets)
            })
            .collect();
        if requests.is_empty() {
            return Err(nothing());
        }
        self.apply_requests(&requests)?;
        self.selected_keys.clear();
        Ok(())
    }

    /// The selected picture or title's keyframes, read at the playhead.
    #[must_use]
    pub fn keys(&self) -> Option<cutlass_editor::ClipKeys> {
        let segment_id = self.selected()?;
        let draft = self.draft()?;
        let sizes = super::FaceSizes {
            draft,
            fonts: &*self.face,
            root: self.path.as_deref(),
        };
        cutlass_editor::clip_keys(draft, segment_id, self.playhead, &sizes)
    }

    /// The selected clip's keys on `setting`, and the one under the
    /// playhead.
    pub fn setting_keys(&self, setting: KeyedSetting) -> Option<cutlass_editor::ClipKeys> {
        let segment_id = self.selected()?;
        let draft = self.draft()?;
        let names = self.setting_names(setting);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        cutlass_editor::value_keys(draft, segment_id, self.playhead, &names)
    }

    /// The key names `setting` is stored under on the selected clip: a
    /// mask setting's are the names of the mask in hand.
    pub(super) fn setting_names(&self, setting: KeyedSetting) -> Vec<String> {
        self.mask_setting_names(setting).unwrap_or_else(|| {
            setting
                .names()
                .iter()
                .map(|&name| name.to_owned())
                .collect()
        })
    }

    /// Whether the selected clip has keys on `setting`.
    pub fn setting_keyed(&self, setting: KeyedSetting) -> bool {
        self.setting_keys(setting)
            .is_some_and(|keys| !keys.times.is_empty())
    }

    /// Remove the selected clip's `setting` key under the playhead, or key
    /// `setting` there as it is now. One undo step.
    pub fn toggle_setting_key(&mut self, setting: KeyedSetting) -> Result<(), ShellError> {
        self.toggle_setting_key_alone(setting)?;
        // Motion blur's copy is made from its keys, so new keys make it
        // again.
        if matches!(
            setting,
            KeyedSetting::MotionBlurLength | KeyedSetting::MotionBlurBlend
        ) {
            self.remake_motion_blur();
        }
        Ok(())
    }

    fn toggle_setting_key_alone(&mut self, setting: KeyedSetting) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        let keys = self.setting_keys(setting).ok_or(ShellError::NoProject)?;
        let offset = keys.offset_at(self.playhead).ok_or_else(|| {
            ShellError::Unavailable("move the playhead onto the clip to key it".to_owned())
        })?;
        if keys.here.is_some() {
            return self.apply(Request::UnkeyValues {
                segment_id,
                offset,
                properties: self.setting_names(setting),
            });
        }
        let values = self.setting_values(setting).ok_or_else(|| {
            ShellError::Unavailable(match setting {
                KeyedSetting::Position
                | KeyedSetting::Scale
                | KeyedSetting::Rotation
                | KeyedSetting::Opacity => "keyframes belong on a picture or title".to_owned(),
                KeyedSetting::Mask
                | KeyedSetting::MaskPosition
                | KeyedSetting::MaskSize
                | KeyedSetting::MaskRotation
                | KeyedSetting::MaskFeather
                | KeyedSetting::MaskRound => "pick a mask shape first".to_owned(),
                KeyedSetting::Volume => "the clip has no sound to key".to_owned(),
                KeyedSetting::Adjust(_) => "adjustments belong on a picture".to_owned(),
                KeyedSetting::FilterStrength => "an Amount key belongs on a filter".to_owned(),
                KeyedSetting::LutStrength => "pick a LUT first".to_owned(),
                KeyedSetting::ChromaStrength | KeyedSetting::ChromaShadow => {
                    "switch Chroma key on first".to_owned()
                }
                KeyedSetting::EffectControl(_) => "this setting cannot be keyed".to_owned(),
                KeyedSetting::TextStyle(_) => "a text style key belongs on text".to_owned(),
                KeyedSetting::ShapeStyle(_) => "a shape key belongs on a shape".to_owned(),
                KeyedSetting::ShapeFillColor => "switch Fill on first".to_owned(),
                KeyedSetting::ClipEdge(_) => {
                    "corners and a border belong on a video, photo or compound clip".to_owned()
                }
                KeyedSetting::GlowStrength | KeyedSetting::GlowRange => {
                    "switch the glow on first".to_owned()
                }
                KeyedSetting::RelightStrength
                | KeyedSetting::RelightColor
                | KeyedSetting::RelightAngle => "pick a light first".to_owned(),
                KeyedSetting::Skin(_) => "skin keys belong on a video or photo clip".to_owned(),
                KeyedSetting::CanvasColor => "switch Canvas on first".to_owned(),
                KeyedSetting::MotionBlurLength | KeyedSetting::MotionBlurBlend => {
                    "switch Motion blur on first".to_owned()
                }
                KeyedSetting::Hsl(..) | KeyedSetting::WheelPuck(_) | KeyedSetting::WheelLuma(_) => {
                    "colour keys belong on a picture".to_owned()
                }
                KeyedSetting::TextColor => "a color key belongs on text".to_owned(),
                KeyedSetting::CameraPosition
                | KeyedSetting::Depth
                | KeyedSetting::CameraTilt
                | KeyedSetting::CameraPan
                | KeyedSetting::CameraRoll
                | KeyedSetting::CameraLens
                | KeyedSetting::CameraFocus
                | KeyedSetting::CameraBlur => "a camera key belongs on a camera".to_owned(),
                KeyedSetting::Bend | KeyedSetting::Wave | KeyedSetting::WavePhase => {
                    "a bend belongs on a picture, title, sticker or shape".to_owned()
                }
            })
        })?;
        self.apply(Request::KeyValues {
            segment_id,
            offset,
            values,
        })
    }

    /// Move the playhead to the selected clip's `setting` key before it,
    /// or after it when `forward`.
    pub fn step_setting_key(&mut self, setting: KeyedSetting, forward: bool) {
        let target = self.setting_keys(setting).and_then(|keys| {
            if forward {
                keys.after(self.playhead)
            } else {
                keys.before(self.playhead)
            }
        });
        if let Some(time) = target {
            self.seek(time);
        }
    }

    /// The selected clip's `setting` as it is at the playhead, as key
    /// values.
    fn setting_values(&self, setting: KeyedSetting) -> Option<Vec<(String, f64)>> {
        let inspection = self.inspection()?;
        let values: Vec<f64> = match setting {
            KeyedSetting::Position
            | KeyedSetting::Scale
            | KeyedSetting::Rotation
            | KeyedSetting::Opacity => {
                // Only a picture or title has a pose to key.
                self.keys()?;
                self.pose_values(setting, &inspection)?
            }
            KeyedSetting::Mask
            | KeyedSetting::MaskPosition
            | KeyedSetting::MaskSize
            | KeyedSetting::MaskRotation
            | KeyedSetting::MaskFeather
            | KeyedSetting::MaskRound => self.mask_setting_values(setting)?,
            KeyedSetting::Volume => vec![inspection.volume],
            KeyedSetting::Adjust(key) => {
                self.adjust_segment().ok()?;
                vec![f64::from(inspection.adjust.get(key))]
            }
            KeyedSetting::FilterStrength => {
                self.is_filter().then_some(())?;
                vec![self.effect_strength()?]
            }
            KeyedSetting::LutStrength => vec![f64::from(inspection.lut?.1)],
            KeyedSetting::ChromaStrength => vec![f64::from(inspection.chroma?.strength)],
            KeyedSetting::ChromaShadow => vec![f64::from(inspection.chroma?.shadow)],
            KeyedSetting::TextStyle(key) => {
                let segment = self.selected_segment()?;
                let draft = self.draft()?;
                let Some(MaterialRef::Text(text)) =
                    draft.materials.get(segment.material_id.as_str())
                else {
                    return None;
                };
                let keyed = super::text_style_now(draft, segment, self.playhead, key);
                vec![keyed.unwrap_or_else(|| key.get(text))]
            }
            KeyedSetting::ShapeStyle(key) => key.get(&self.shape()?),
            KeyedSetting::ShapeFillColor => {
                let color = self.shape()?.color;
                (!color.is_empty()).then_some(())?;
                unit_rgb(&color).to_vec()
            }
            KeyedSetting::ClipEdge(key) => self.card_edge()?.get(key),
            KeyedSetting::RelightStrength => vec![self.relight()?.strength],
            KeyedSetting::RelightColor => {
                super::relight::relight_rgb(&self.relight()?.color).to_vec()
            }
            KeyedSetting::RelightAngle => vec![self.relight()?.angle],
            KeyedSetting::Skin(key) => vec![f64::from(self.skin()?.get(key))],
            KeyedSetting::MotionBlurLength => vec![self.motion_blur()?.blur],
            KeyedSetting::MotionBlurBlend => vec![self.motion_blur()?.blend],
            KeyedSetting::CanvasColor => {
                (!inspection.letterbox.is_empty()).then_some(())?;
                unit_rgb(&inspection.letterbox).to_vec()
            }
            KeyedSetting::GlowStrength | KeyedSetting::GlowRange => {
                let look = self
                    .text_look()
                    .filter(|look| !look.glow_color.is_empty())?;
                vec![if setting == KeyedSetting::GlowStrength {
                    look.glow_strength
                } else {
                    look.glow_range
                }]
            }
            KeyedSetting::Hsl(color, part) => {
                self.adjust_segment().ok()?;
                let values = inspection.grade.hsl.get(usize::from(color))?;
                vec![f64::from(*values.get(usize::from(part))?)]
            }
            KeyedSetting::WheelPuck(wheel) => {
                self.adjust_segment().ok()?;
                let setting = inspection.grade.wheel(wheel);
                vec![f64::from(setting.x), f64::from(setting.y)]
            }
            KeyedSetting::WheelLuma(wheel) => {
                self.adjust_segment().ok()?;
                vec![f64::from(inspection.grade.wheel(wheel).luma)]
            }
            KeyedSetting::EffectControl(name) => {
                let (_, value) = self
                    .effect_controls()?
                    .into_iter()
                    .find(|(control, _)| control.keyable() && control.keyframe == name)?;
                vec![f64::from(value)]
            }
            KeyedSetting::TextColor => {
                if inspection.text_color.is_empty() && self.text_look().is_none() {
                    return None;
                }
                unit_rgb(&inspection.text_color).to_vec()
            }
            // A clip in 3D keys its depth and tilts as a camera does.
            KeyedSetting::Depth if self.camera().is_none() => vec![self.clip_space()?.z],
            KeyedSetting::CameraTilt if self.camera().is_none() => {
                vec![self.clip_space()?.tilt]
            }
            KeyedSetting::CameraPan if self.camera().is_none() => {
                vec![self.clip_space()?.turn]
            }
            KeyedSetting::Bend => vec![self.clip_space()?.bend],
            KeyedSetting::Wave => vec![self.clip_space()?.wave],
            KeyedSetting::WavePhase => vec![self.clip_space()?.wave_phase],
            KeyedSetting::CameraPosition
            | KeyedSetting::Depth
            | KeyedSetting::CameraTilt
            | KeyedSetting::CameraPan
            | KeyedSetting::CameraRoll
            | KeyedSetting::CameraLens
            | KeyedSetting::CameraFocus
            | KeyedSetting::CameraBlur => self.camera_values(setting)?,
        };
        Some(
            self.setting_names(setting)
                .into_iter()
                .zip(values)
                .collect(),
        )
    }

    /// The pose part `setting` as the inspector shows it at the playhead,
    /// one value for each of its key names, in order. Scale keys the name
    /// that drives both axes only when the clip already keys it, since that
    /// name wins over the two axes while uniform scale is on.
    fn pose_values(
        &self,
        setting: KeyedSetting,
        inspection: &super::Inspection,
    ) -> Option<Vec<f64>> {
        Some(match setting {
            KeyedSetting::Position => vec![inspection.transform_x, inspection.transform_y],
            KeyedSetting::Scale => {
                let segment = self.selected_segment()?;
                let mut values = vec![inspection.scale_x, inspection.scale_y];
                if cutlass_model::has_keys(segment, &cutlass_model::SCALE_KEYS[2..]) {
                    values.push(inspection.scale_x);
                }
                values
            }
            KeyedSetting::Rotation => vec![inspection.rotation],
            KeyedSetting::Opacity => vec![inspection.opacity],
            _ => return None,
        })
    }

    /// The request that keys `setting` at the playhead as `values`, when
    /// the selected clip has keys on it and the playhead is on the clip.
    pub(super) fn key_setting_here(
        &self,
        setting: KeyedSetting,
        values: Vec<f64>,
    ) -> Option<Request> {
        // Keys a split or trim left outside the clip play over a stored
        // value as those on it do.
        let keys = self
            .setting_keys(setting)
            .filter(cutlass_editor::ClipKeys::is_keyed)?;
        let offset = keys.offset_at(self.playhead)?;
        Some(Request::KeyValues {
            segment_id: self.selected()?.clone(),
            offset,
            values: self
                .setting_names(setting)
                .into_iter()
                .zip(values)
                .collect(),
        })
    }

    /// Remove the selected clip's key under the playhead, or key its pose
    /// and opacity there. One undo step.
    pub fn toggle_keyframe(&mut self) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("keyframes belong on a picture or title")?;
        self.refuse_locked(&segment_id)?;
        let keys = self.keys().ok_or_else(|| {
            ShellError::Unavailable("keyframes belong on a picture or title".to_owned())
        })?;
        let request = keys.toggle(&segment_id, self.playhead).ok_or_else(|| {
            ShellError::Unavailable("move the playhead onto the clip to key it".to_owned())
        })?;
        self.apply(request)
    }

    /// Move the playhead to the selected clip's key before it, or after it
    /// when `forward`. Nothing moves past the first or last key.
    pub fn step_keyframe(&mut self, forward: bool) {
        let target = self.keys().and_then(|keys| {
            if forward {
                keys.after(self.playhead)
            } else {
                keys.before(self.playhead)
            }
        });
        if let Some(time) = target {
            self.seek(time);
        }
    }

    /// Ease the span of keys the playhead is in along the Graphs curve
    /// `graph`, or make it straight with `None`. One undo step.
    pub fn ease_keyframes(&mut self, graph: Option<String>) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("keyframes belong on a picture or title")?;
        self.refuse_locked(&segment_id)?;
        let request = self
            .keys()
            .and_then(|keys| keys.ease(&segment_id, graph))
            .ok_or_else(|| {
                ShellError::Unavailable(
                    "move the playhead between two keyframes to ease them".to_owned(),
                )
            })?;
        self.apply(request)
    }

    /// Ease the span of `setting`'s keys the playhead is in along the Graphs
    /// curve `graph`, or make it straight with `None`; every other
    /// setting's keys keep their easing. One undo step.
    pub fn ease_setting_keys(
        &mut self,
        setting: KeyedSetting,
        graph: Option<String>,
    ) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        let names = self.setting_names(setting);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let request = self
            .setting_keys(setting)
            .and_then(|keys| keys.ease_only(&segment_id, graph, &names))
            .ok_or_else(|| {
                ShellError::Unavailable(
                    "move the playhead between two keyframes to ease them".to_owned(),
                )
            })?;
        self.apply(request)
    }

    /// Ring the selected title's letters in `color`, `width` ems wide. An
    /// empty color takes the outline off. One undo restores it.
    pub fn set_text_outline(&mut self, color: &str, width: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let width = starting(color, width, OUTLINE_START);
        let mut requests = vec![Request::SetTextOutline {
            segment_id,
            color: color.to_owned(),
            width,
        }];
        requests.extend(self.style_keys(&[(cutlass_model::TextStyleKey::StrokeWidth, width)]));
        self.apply_text_requests(requests)
    }

    /// Cast the selected title's shadow in `color`, `distance` hundredths of
    /// an em away toward `angle` degrees and blurred by `blur`. An empty
    /// color takes it off. One undo restores it.
    pub fn set_text_shadow(
        &mut self,
        color: &str,
        distance: f64,
        angle: f64,
        blur: f64,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let distance = starting(color, distance, SHADOW_DISTANCE_START);
        let blur = starting(color, blur, SHADOW_BLUR_START);
        let mut requests = vec![Request::SetTextShadow {
            segment_id,
            color: color.to_owned(),
            distance,
            angle,
            blur,
        }];
        use cutlass_model::TextStyleKey as Key;
        requests.extend(self.style_keys(&[
            (Key::ShadowDistance, distance),
            (Key::ShadowAngle, angle),
            (Key::ShadowBlur, blur),
        ]));
        self.apply_text_requests(requests)
    }

    /// Make the selected title's shadow `opacity` from 0 to 1, keyed here
    /// when it keys it. One undo restores it.
    pub fn set_text_shadow_opacity(&mut self, opacity: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let mut requests = vec![Request::SetTextShadowOpacity {
            segment_id,
            opacity,
        }];
        requests.extend(self.style_keys(&[(cutlass_model::TextStyleKey::ShadowAlpha, opacity)]));
        self.apply_text_requests(requests)
    }

    /// Lean the selected title's letters `degrees` right of upright, keyed
    /// here when it keys them. One undo restores it.
    pub fn set_text_slant(&mut self, degrees: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let mut requests = vec![Request::SetTextSlant {
            segment_id,
            degrees,
        }];
        requests.extend(self.style_keys(&[(cutlass_model::TextStyleKey::Slant, degrees)]));
        self.apply_text_requests(requests)
    }

    /// Bend the selected title's lines along an arc `degrees` wide, or
    /// draw them straight keeping the degrees; keyed here when it keys
    /// them. One undo restores it.
    pub fn set_text_curve(&mut self, on: bool, degrees: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let mut requests = vec![Request::SetTextCurve {
            segment_id,
            on,
            degrees,
        }];
        requests.extend(self.style_keys(&[(cutlass_model::TextStyleKey::Curve, degrees)]));
        self.apply_text_requests(requests)
    }

    /// The gradient the selected title's letters take in place of its
    /// color; `None` with none, or no title picked.
    #[must_use]
    pub fn text_gradient(&self) -> Option<cutlass_model::TextGradient> {
        let segment_id = self.text_segment().ok()?;
        let draft = self.session_draft().ok()?;
        super::text_material(draft, &segment_id)?
            .fill_gradient
            .clone()
    }

    /// Fill the selected title's letters with a gradient of `stops` at
    /// `angle`, or out from the middle when `radial`; no stops takes it
    /// off. One undo restores it.
    pub fn set_text_gradient(
        &mut self,
        stops: Vec<cutlass_model::GradientStop>,
        angle: f64,
        radial: bool,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetTextGradient {
            segment_id,
            stops,
            angle,
            radial,
        })
    }

    /// How the selected title is typed in; `None` when it is not typed, or
    /// no title is picked.
    #[must_use]
    pub fn text_typing(&self) -> Option<cutlass_model::TextTyping> {
        let segment_id = self.text_segment().ok()?;
        let draft = self.session_draft().ok()?;
        super::text_material(draft, &segment_id)?.typing.clone()
    }

    /// Type the selected title in as `typing` says, its characters evenly
    /// one after another, or take typing off with `None`. One undo
    /// restores it.
    pub fn set_text_typing(
        &mut self,
        typing: Option<&cutlass_model::TextTyping>,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let caret = typing.and_then(|typing| typing.caret.as_ref());
        self.apply(Request::SetTextTyping {
            segment_id,
            on: typing.is_some(),
            rate: typing.map_or(0.0, |typing| typing.rate),
            duration: typing.map_or(0, |typing| typing.duration),
            delay: typing.map_or(0, |typing| typing.delay),
            caret: caret.is_some(),
            caret_color: caret.map(|caret| caret.color.clone()).unwrap_or_default(),
            caret_width: caret.map(|caret| caret.width),
            caret_blink: caret.map_or(0.0, |caret| caret.blink),
        })
    }

    /// Ring the selected title's lines round a whole circle, `radius` ems
    /// from its middle (0 keeps the letters' spacing), or take the ring
    /// off. One undo restores it.
    pub fn set_text_curve_fit(&mut self, fit: bool, radius: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetTextCurveFit {
            segment_id,
            fit,
            radius,
        })
    }

    /// Fill a box behind the selected title in `color` at `alpha`, its
    /// corners rounded by `round`. An empty color takes it off. One undo
    /// restores it.
    pub fn set_text_background(
        &mut self,
        color: &str,
        alpha: f64,
        round: f64,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let alpha = starting(color, alpha, BACKGROUND_ALPHA_START);
        let round = starting(color, round, BACKGROUND_ROUND_START);
        let mut requests = vec![Request::SetTextBackground {
            segment_id,
            color: color.to_owned(),
            alpha,
            round,
        }];
        use cutlass_model::TextStyleKey as Key;
        requests.extend(
            self.style_keys(&[(Key::BackgroundAlpha, alpha), (Key::BackgroundRound, round)]),
        );
        self.apply_text_requests(requests)
    }

    /// Lay the selected title's background out: a box around each line with
    /// `lines`, `width` and `height` ems of room around the letters, moved
    /// `offset_x` ems right and `offset_y` up. Each keyed here when it keys
    /// it. One undo restores it.
    pub fn set_text_background_box(
        &mut self,
        lines: bool,
        width: f64,
        height: f64,
        offset_x: f64,
        offset_y: f64,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let mut requests = vec![Request::SetTextBackgroundBox {
            segment_id,
            lines,
            width,
            height,
            offset_x,
            offset_y,
        }];
        use cutlass_model::TextStyleKey as Key;
        requests.extend(self.style_keys(&[
            (Key::BackgroundWidth, width),
            (Key::BackgroundHeight, height),
            (Key::BackgroundOffsetX, offset_x),
            (Key::BackgroundOffsetY, offset_y),
        ]));
        self.apply_text_requests(requests)
    }

    /// Shape the selected title's background as the bubble keyed `bubble`.
    /// An empty key takes the bubble off with the background it stands
    /// on. One undo restores it.
    pub fn set_text_bubble(&mut self, bubble: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let mut requests = vec![Request::SetTextBubble {
            segment_id: segment_id.clone(),
            bubble: bubble.to_owned(),
        }];
        if bubble.is_empty() {
            requests.push(Request::SetTextBackground {
                segment_id,
                color: String::new(),
                alpha: 1.0,
                round: 0.0,
            });
        }
        self.apply_text_requests(requests)
    }

    /// Give the selected title the look on the Effects page with `id`, or
    /// take every part off with `"none"`. One undo restores it.
    pub fn set_text_effect(&mut self, id: &str) -> Result<(), ShellError> {
        let effect = std::iter::once(&cutlass_editor::NO_TEXT_EFFECT)
            .chain(cutlass_editor::TEXT_EFFECTS)
            .find(|effect| effect.id == id)
            .ok_or_else(|| ShellError::Unavailable(format!("no text effect is called {id}")))?;
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        // With "Apply to all main captions" every caption on the row takes
        // it, each with a glow of its own.
        let clips = self.styled_clips(segment_id);
        let face = self.face.name().to_owned();
        let mut requests = Vec::new();
        for clip in &clips {
            let glow_id = MaterialId::new(self.fresh("glow"));
            requests.extend(cutlass_editor::text_effect_requests(
                effect, clip, glow_id, &face,
            ));
        }
        self.apply_requests(&requests)
    }

    /// The clips a look given to `segment_id` reaches: every caption on
    /// its row with "Apply to all main captions" on, or it alone.
    pub(super) fn styled_clips(&self, segment_id: SegmentId) -> Vec<SegmentId> {
        match self.draft() {
            Some(draft)
                if self.all_captions
                    && cutlass_editor::main_caption_lane(draft, &segment_id).is_some() =>
            {
                cutlass_editor::caption_rows(draft, &segment_id)
                    .into_iter()
                    .map(|row| row.segment_id)
                    .collect()
            }
            _ => vec![segment_id],
        }
    }

    /// Give the selected title the bubble on the Bubble page with `id`:
    /// its shape, box and letters. One undo restores it.
    pub fn set_bubble_look(&mut self, id: &str) -> Result<(), ShellError> {
        let look = cutlass_editor::BUBBLE_LOOKS
            .iter()
            .find(|look| look.id == id)
            .ok_or_else(|| ShellError::Unavailable(format!("no bubble is called {id}")))?;
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let face = self.face.name().to_owned();
        self.apply_text_requests(cutlass_editor::bubble_look_requests(
            look,
            &segment_id,
            &face,
        ))
    }

    /// The picture on the tile for `tile`: a short text styled as it, in
    /// the shell's face. `None` when it does not draw.
    #[must_use]
    pub fn tile_picture(&self, tile: cutlass_editor::CatalogTile<'_>) -> Option<super::Picture> {
        let (session, time) = cutlass_editor::tile_session(tile, self.face.name());
        let mut device = cutlass_renderer_software::SoftwareDevice::new();
        let picture = cutlass_playback::FrameCache::new()
            .frame(
                &session,
                &mut device,
                time,
                self.preview_readers(),
                None,
                &*self.face,
            )
            .ok()?;
        Some(super::Picture {
            width: picture.width,
            height: picture.height,
            rgba: picture.rgba,
        })
    }

    /// Make the selected title glow in `color`. A split clip's halves glow
    /// on their own once one changes. One undo restores it.
    pub fn set_text_glow(
        &mut self,
        color: &str,
        strength: f64,
        range: f64,
    ) -> Result<(), ShellError> {
        let strength = starting(color, strength, GLOW_STRENGTH_START);
        let range = starting(color, range, GLOW_RANGE_START);
        self.glow(color, [strength, range], None, None, None)
    }

    /// Draw the title's glow as rays of light, or soft. Each starts at its
    /// own intensity and range, rays standing straight; a title with no
    /// glow takes a white one.
    pub fn set_text_glow_rays(&mut self, rays: bool) -> Result<(), ShellError> {
        let now = self.text_look().unwrap_or_default();
        if !now.glow_color.is_empty() && now.glow_rays == rays {
            return Ok(());
        }
        let color = if now.glow_color.is_empty() {
            "#FFFFFF"
        } else {
            &now.glow_color
        };
        let amounts = if rays {
            [RAYS_STRENGTH_START, RAYS_RANGE_START]
        } else {
            [GLOW_STRENGTH_START, GLOW_RANGE_START]
        };
        self.glow(color, amounts, Some(rays), Some([0.0, 0.0]), None)
    }

    /// Light the title's thin letters as brightly as heavy ones, or by how
    /// much ink they have.
    pub fn set_text_glow_even(&mut self, even: bool) -> Result<(), ShellError> {
        let now = self.text_look().unwrap_or_default();
        self.glow(
            &now.glow_color,
            [now.glow_strength, now.glow_range],
            None,
            None,
            Some(even),
        )
    }

    /// Lean the title's rays `x` degrees right and `y` up, each at most
    /// [`cutlass_model::MAX_GLOW_LEAN`] either way.
    pub fn set_text_glow_lean(&mut self, x: f64, y: f64) -> Result<(), ShellError> {
        let now = self.text_look().unwrap_or_default();
        self.glow(
            &now.glow_color,
            [now.glow_strength, now.glow_range],
            None,
            Some([x, y]),
            None,
        )
    }

    /// Set the title's glow, keying a keyed Intensity or Range here.
    fn glow(
        &mut self,
        color: &str,
        [strength, range]: [f64; 2],
        rays: Option<bool>,
        lean: Option<[f64; 2]>,
        even: Option<bool>,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let now = self.text_look();
        // Every caption the look reaches takes a glow of its own.
        let mut requests: Vec<Request> = self
            .styled_clips(segment_id)
            .into_iter()
            .map(|clip| Request::SetTextGlow {
                segment_id: clip,
                glow_id: MaterialId::new(self.fresh("glow")),
                color: color.to_owned(),
                strength,
                range,
                rays,
                lean,
                even,
            })
            .collect();
        // A keyed Intensity or Range plays its keys, so a change keys it here.
        for (setting, value, was) in [
            (
                KeyedSetting::GlowStrength,
                strength,
                now.as_ref().map(|look| look.glow_strength),
            ),
            (
                KeyedSetting::GlowRange,
                range,
                now.as_ref().map(|look| look.glow_range),
            ),
        ] {
            if was.is_some_and(|was| (was - value).abs() > 1e-9)
                && let Some(key) = self.key_setting_here(setting, vec![value])
            {
                requests.push(key);
            }
        }
        self.apply_requests(&requests)
    }

    /// The selected title's words without any rich styling.
    #[must_use]
    pub fn text_words(&self) -> Option<String> {
        let draft = self.draft()?;
        let segment = self.selected_segment()?;
        match draft.materials.get(segment.material_id.as_str())? {
            MaterialRef::Text(text) => Some(text.words().unwrap_or_default().into_owned()),
            _ => None,
        }
    }

    /// The faces a title can be set in, by the name the draft stores.
    #[must_use]
    pub fn text_faces(&self) -> Vec<String> {
        self.face.names()
    }

    /// The same faces, each with the name people know it by: its full
    /// name for a face of a collection, its file's name otherwise.
    #[must_use]
    pub fn text_face_labels(&self) -> Vec<(String, String)> {
        self.face.labelled()
    }

    /// Add the font file at `path` to Cutlass's fonts, and set the
    /// selected title in it.
    pub fn add_text_font(&mut self, path: &std::path::Path) -> Result<(), ShellError> {
        let name = self
            .faces
            .add(path, true)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        self.follow_faces();
        if self.text_segment().is_ok() {
            self.set_text_face(&name)?;
        }
        Ok(())
    }

    /// Set the selected title in `face`. The same face is not an undo step.
    pub fn set_text_face(&mut self, face: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        if !self.face.names().iter().any(|name| name == face) {
            return Err(ShellError::Unavailable(
                "that face is not installed".to_owned(),
            ));
        }
        let current = super::text_font(self.session_draft()?, &segment_id);
        if current == face {
            return Ok(());
        }
        self.apply(Request::SetTextFont {
            segment_id,
            face: face.to_owned(),
        })
    }

    /// The axes the selected title's face varies along, each with where
    /// the title has it. None for a face that does not vary.
    #[must_use]
    pub fn text_font_axes(&self) -> Vec<cutlass_playback::FontAxis> {
        let Ok(segment_id) = self.text_segment() else {
            return Vec::new();
        };
        self.session_draft()
            .ok()
            .and_then(|draft| super::text_material(draft, &segment_id))
            .map(|text| self.face.font_axes(text))
            .unwrap_or_default()
    }

    /// Move the selected title's face to `value` along the axis `tag`,
    /// the other axes staying where they are. A value past the axis's
    /// end is the end. The same value is not an undo step.
    pub fn set_text_font_axis(&mut self, tag: [u8; 4], value: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let draft = self.session_draft()?;
        let moved = super::text_material(draft, &segment_id)
            .ok_or(cutlass_playback::AxisError::NoAxes)
            .and_then(|text| self.face.moved_font_axis(text, tag, value))
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        match moved {
            Some(axes) => self.apply(Request::SetTextFontAxes { segment_id, axes }),
            None => Ok(()),
        }
    }

    /// The OpenType features the selected title turns on or off, as
    /// `tnum=1,liga=0`; empty with none, or no title picked.
    #[must_use]
    pub fn text_font_features(&self) -> String {
        let Ok(segment_id) = self.text_segment() else {
            return String::new();
        };
        self.session_draft()
            .ok()
            .and_then(|draft| super::text_material(draft, &segment_id))
            .map(|text| text.font_features.clone())
            .unwrap_or_default()
    }

    /// Turn the selected title's OpenType features on or off, written as
    /// `tnum=1,liga=0`; empty leaves the face's defaults. The same list is
    /// not an undo step.
    pub fn set_text_font_features(&mut self, features: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        if features.trim() == self.text_font_features() {
            return Ok(());
        }
        self.apply(Request::SetTextFontFeatures {
            segment_id,
            features: features.to_owned(),
        })
    }

    /// Give every digit of the selected title the same width, or let each
    /// take its own, keeping the other features it turns on or off.
    pub fn set_text_even_digits(&mut self, on: bool) -> Result<(), ShellError> {
        let mut features = cutlass_model::read_font_features(&self.text_font_features());
        features.retain(|(tag, _)| tag != b"tnum");
        if on {
            features.push((*b"tnum", true));
        }
        self.set_text_font_features(&cutlass_model::write_font_features(&features))
    }

    /// Align the selected title left (0), center (1), or right (2), or stand
    /// it in vertical columns at the top (3), middle (4), or bottom (5). A
    /// title with no line width takes the canvas width, and a column the
    /// canvas height. One undo restores it.
    pub fn set_text_align(&mut self, alignment: i32) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let line_width = f64::from(
            self.draft()
                .map(|draft| {
                    if alignment >= 3 {
                        draft.canvas_config.height
                    } else {
                        draft.canvas_config.width
                    }
                })
                .unwrap_or(0),
        );
        let face = self.face.name().to_owned();
        self.apply(Request::SetTextAlign {
            segment_id,
            alignment,
            face,
            line_width,
        })
    }

    /// Turn bold, italic and underline on or off over the selected text.
    /// One undo step; with "Apply to all main captions" on, every caption on
    /// the row takes it. The pattern the text already has is not a step.
    pub fn set_text_pattern(
        &mut self,
        pattern: cutlass_session::TextPattern,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        if self.inspection().map(|seen| seen.text_pattern) == Some(pattern) {
            return Ok(());
        }
        let face = self.face.name().to_owned();
        self.apply(Request::SetTextPattern {
            segment_id,
            bold: pattern.bold,
            italic: pattern.italic,
            underline: pattern.underline,
            face,
        })
    }

    /// The pattern every letter of the selected title has from `start` up
    /// to `end`, which count characters of its words. `None` with no title
    /// picked.
    #[must_use]
    pub fn text_range_pattern(
        &self,
        start: usize,
        end: usize,
    ) -> Option<cutlass_session::TextPattern> {
        let segment_id = self.text_segment().ok()?;
        let draft = self.session_draft().ok()?;
        cutlass_session::text_range_pattern(draft, &segment_id, (start, end)).ok()
    }

    /// Turn bold, italic or underline on or off for the letters of the
    /// selected title from `start` up to `end`; a part of `change` that is
    /// `None` stays as it is. One undo step. Letters that already have the
    /// pattern asked for are not a step.
    pub fn set_text_range_pattern(
        &mut self,
        start: usize,
        end: usize,
        change: cutlass_model::PatternChange,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        if let Some(now) = self.text_range_pattern(start, end)
            && change.bold.is_none_or(|bold| bold == now.bold)
            && change.italic.is_none_or(|italic| italic == now.italic)
            && change
                .underline
                .is_none_or(|underline| underline == now.underline)
            && start < end
        {
            return Ok(());
        }
        let face = self.face.name().to_owned();
        self.apply(Request::SetTextRangePattern {
            segment_id,
            start,
            end,
            bold: change.bold,
            italic: change.italic,
            underline: change.underline,
            face,
        })
    }

    /// The color every letter of the selected title from `start` up to
    /// `end` is painted, `#RRGGBB`; `None` when they differ, take the
    /// title's own color, or no title is picked.
    #[must_use]
    pub fn text_range_color(&self, start: usize, end: usize) -> Option<String> {
        let segment_id = self.text_segment().ok()?;
        let draft = self.session_draft().ok()?;
        cutlass_session::text_range_color(draft, &segment_id, (start, end))
            .ok()
            .flatten()
    }

    /// Paint the letters of the selected title from `start` up to `end`
    /// `color`, `#RRGGBB`; an empty color gives them back the title's.
    /// One undo step; letters already that color are not a step.
    pub fn set_text_range_color(
        &mut self,
        start: usize,
        end: usize,
        color: &str,
    ) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        if start < end
            && self
                .text_range_color(start, end)
                .is_some_and(|now| now.eq_ignore_ascii_case(color.trim()))
        {
            return Ok(());
        }
        let face = self.face.name().to_owned();
        self.apply(Request::SetTextRangeColor {
            segment_id,
            start,
            end,
            color: color.to_owned(),
            face,
        })
    }

    /// Rewrite the selected title's words in `case`. A rich title keeps its
    /// ranges. A caption rewrites its timed words, each keeping its time, on
    /// every main caption while "Apply to all main captions" is on. Words
    /// already in that case are not an undo step.
    pub fn set_text_case(&mut self, case: LetterCase) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let draft = self.session_draft()?;
        if !cutlass_editor::caption_rows(draft, &segment_id).is_empty() {
            let requests = cutlass_editor::caption_case_requests(
                draft,
                &segment_id,
                case,
                self.all_captions(),
            )
            .map_err(caption_miss)?;
            if requests.is_empty() {
                return Ok(());
            }
            return self.apply_requests(&requests);
        }
        let words = self.text_words().unwrap_or_default();
        let content = case.apply(&words);
        if content == words {
            return Ok(());
        }
        self.apply(Request::SetTextContent {
            segment_id,
            content,
        })
    }

    /// Put the selected picture back in the middle at its fitted size,
    /// upright, as one undo step.
    pub fn reset_placement(&mut self) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a placement belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        self.apply_requests(&[
            Request::SetPosition {
                segment_id: segment_id.clone(),
                x: 0.0,
                y: 0.0,
            },
            Request::SetScale {
                segment_id: segment_id.clone(),
                scale: 1.0,
            },
            Request::SetRotation {
                segment_id,
                degrees: 0.0,
            },
        ])
    }

    /// Put the selected clip's sound back to its recorded level with no
    /// fades, as one undo step.
    pub fn reset_sound(&mut self) -> Result<(), ShellError> {
        let segment_id = self.sound_segment()?;
        self.refuse_locked(&segment_id)?;
        let fade_id = MaterialId::new(self.fresh("fade"));
        self.apply_requests(&[
            Request::SetVolume {
                segment_id: segment_id.clone(),
                volume: 1.0,
            },
            Request::SetFade {
                segment_id,
                fade_id,
                fade_in: Micros(0),
                fade_out: Micros(0),
            },
        ])
    }

    /// Set the selected clip's gain in decibels. [`SILENT_DB`] and below is
    /// silence. One undo restores it.
    pub fn set_volume_db(&mut self, db: f64) -> Result<(), ShellError> {
        self.set_volume(gain_of_db(db))
    }

    /// Draw the selected caption in the style keyed `style`, or plain with
    /// an empty key. One undo restores it.
    pub fn set_caption_style(&mut self, style: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetCaptionStyle {
            segment_id,
            style: style.to_owned(),
        })
    }

    /// Move the selected picture clip up or down among the clips it
    /// overlaps. Needs Free layer on. One undo restores it.
    pub fn arrange(&mut self, step: cutlass_session::Arrange) -> Result<(), ShellError> {
        let segment_id = self.selected_or_refuse()?;
        self.refuse_locked(&segment_id)?;
        if !self.draft().is_some_and(|draft| draft.config.free_layer) {
            return Err(ShellError::Unavailable(
                "turn on Free layer in the project settings to arrange clips".to_owned(),
            ));
        }
        self.apply(Request::Arrange { segment_id, step })
    }

    /// Mark word `index` of the selected caption as a keyword, drawn in
    /// its style's spoken look, or take the mark off. One undo restores it.
    pub fn set_caption_keyword(&mut self, index: usize, on: bool) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetCaptionKeyword {
            segment_id,
            word: index,
            on,
        })
    }

    /// Start each letter of the selected caption's words `millis` after
    /// the one before. One undo restores it.
    pub fn set_caption_stagger(&mut self, millis: i64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetCaptionStagger { segment_id, millis })
    }

    /// Draw the colour the selected caption's style marks words in as
    /// `color`, `#rrggbb`, or as the style's own with an empty one. One
    /// undo restores it.
    pub fn set_caption_accent(&mut self, color: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetCaptionAccent {
            segment_id,
            color: color.to_owned(),
        })
    }

    /// Replace word `index` of the selected caption. The word keeps its
    /// times, and the caption reads the words joined by spaces. One undo
    /// restores the word.
    pub fn set_caption_word(&mut self, index: usize, word: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let word = word.trim();
        if word.is_empty() {
            return Err(ShellError::Unavailable(
                "a word needs at least one letter".to_owned(),
            ));
        }
        let (material_id, words) = self.caption_words(&segment_id)?;
        let Some(slot) = words.text.get(index) else {
            return Err(ShellError::Unavailable(
                "the caption has no such word".to_owned(),
            ));
        };
        if slot == word {
            return Ok(());
        }
        // Words typed apart share the word's time.
        let words = cutlass_editor::retype_word(&words, index, word).ok_or_else(|| {
            ShellError::Unavailable("a line break is not a word to type over".to_owned())
        })?;
        self.apply(Request::SetWords { material_id, words })
    }

    /// Join word `index` of the selected caption with the next, over both
    /// their times. One undo step.
    pub fn join_caption_words(&mut self, index: usize) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let (material_id, words) = self.caption_words(&segment_id)?;
        let words = cutlass_editor::join_words(&words, index).ok_or_else(|| {
            ShellError::Unavailable("there is no next word on the line to join".to_owned())
        })?;
        self.apply(Request::SetWords { material_id, words })
    }

    /// Start a new caption line at word `index`, or join it back to the
    /// line before. One undo step.
    pub fn toggle_caption_break(&mut self, index: usize) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let (material_id, words) = self.caption_words(&segment_id)?;
        let words = cutlass_editor::toggle_line_break(&words, index).ok_or_else(|| {
            ShellError::Unavailable("the first word already starts a line".to_owned())
        })?;
        self.apply(Request::SetWords { material_id, words })
    }

    /// Every caption on the selected caption's lane, in timeline order.
    #[must_use]
    pub fn caption_rows(&self) -> Vec<cutlass_editor::CaptionRow> {
        match (self.draft(), self.selected()) {
            (Some(draft), Some(segment_id)) => cutlass_editor::caption_rows(draft, segment_id),
            _ => Vec::new(),
        }
    }

    /// Make caption `segment_id` say `text`. Its words are rematched, so
    /// the ones that stay keep their times. One undo restores it.
    pub fn set_caption_line(
        &mut self,
        segment_id: &SegmentId,
        text: &str,
    ) -> Result<(), ShellError> {
        self.refuse_locked(segment_id)?;
        let draft = self.session_draft()?;
        let request = cutlass_editor::caption_text_request(draft, segment_id, text.trim())
            .map_err(caption_miss)?;
        match request {
            Some(request) => self.apply(request),
            None => Ok(()),
        }
    }

    /// Add a caption after `segment_id`, looking like it: in the gap after
    /// it, or in the second half of its time. One undo step.
    pub fn add_caption_after(&mut self, segment_id: &SegmentId) -> Result<(), ShellError> {
        self.refuse_locked(segment_id)?;
        let mut ids = Vec::new();
        for prefix in ["caption", "caption"] {
            ids.push(self.fresh(prefix));
        }
        let mut ids = ids.into_iter();
        let draft = self.session_draft()?;
        let requests = cutlass_editor::add_after_requests(draft, segment_id, &mut |prefix| {
            ids.next().unwrap_or_else(|| prefix.to_owned())
        })
        .map_err(caption_miss)?;
        self.apply_requests(&requests)
    }

    /// The selected caption's paragraphs: its pages, or its lines.
    #[must_use]
    pub fn caption_paragraphs(&self) -> Vec<cutlass_editor::Paragraph> {
        match (self.draft(), self.selected()) {
            (Some(draft), Some(segment_id)) => {
                cutlass_editor::caption_paragraphs(draft, segment_id)
            }
            _ => Vec::new(),
        }
    }

    /// Make paragraph `index` of the selected caption say `text`, its own
    /// words rematched so the ones that stay keep their times. One undo
    /// restores it.
    pub fn set_caption_paragraph(&mut self, index: usize, text: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let draft = self.session_draft()?;
        match cutlass_editor::paragraph_request(draft, &segment_id, index, text)
            .map_err(caption_miss)?
        {
            Some(request) => self.apply(request),
            None => Ok(()),
        }
    }

    /// The preset the selected caption was styled with, by its id.
    #[must_use]
    pub fn caption_preset(&self) -> Option<String> {
        match (self.draft(), self.selected()) {
            (Some(draft), Some(segment_id)) => cutlass_editor::caption_preset_of(draft, segment_id),
            _ => None,
        }
    }

    /// Style the selected caption as preset `id`: its style, caption
    /// animation, stagger and look. While "Apply to all main captions" is
    /// on, every caption on its subtitle row takes it. One undo step.
    pub fn set_caption_preset(&mut self, id: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let preset = cutlass_editor::caption_preset(id)
            .ok_or_else(|| ShellError::Unavailable("there is no such caption preset".to_owned()))?;
        let draft = self.session_draft()?;
        if cutlass_editor::caption_rows(draft, &segment_id).is_empty() {
            return Err(caption_miss(cutlass_editor::CaptionListMiss::NotCaption));
        }
        let all = self.all_captions();
        // Every caption the preset reaches takes a glow of its own.
        let reached = if all {
            cutlass_editor::caption_rows(draft, &segment_id).len()
        } else {
            1
        };
        let mut glows: Vec<MaterialId> = (0..reached)
            .map(|_| MaterialId::new(self.fresh("glow")))
            .collect();
        let draft = self.session_draft()?;
        let requests =
            cutlass_editor::caption_preset_requests(draft, &segment_id, preset, all, &mut || {
                glows
                    .pop()
                    .unwrap_or_else(|| MaterialId::new("caption-glow"))
            });
        self.apply_requests(&requests)
    }

    /// Take the selected caption's preset off: the plain style, no
    /// stagger, no caption animation and a new caption's white letters
    /// with no outline, shadow or glow, on every main caption while
    /// "Apply to all main captions" is on. One undo restores it.
    pub fn clear_caption_preset(&mut self) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let draft = self.session_draft()?;
        if cutlass_editor::caption_rows(draft, &segment_id).is_empty() {
            return Err(caption_miss(cutlass_editor::CaptionListMiss::NotCaption));
        }
        let requests =
            cutlass_editor::plain_caption_requests(draft, &segment_id, self.all_captions());
        self.apply_requests(&requests)
    }

    /// Replace `find` with `with`, case ignored, in every caption on the
    /// selected caption's lane. Each changed caption keeps the times of the
    /// words that stay. One undo step; how many were replaced.
    pub fn replace_in_captions(&mut self, find: &str, with: &str) -> Result<usize, ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        if find.trim().is_empty() {
            return Err(ShellError::Unavailable("type the words to find".to_owned()));
        }
        let draft = self.session_draft()?;
        let replaced = cutlass_editor::replace_in_captions(draft, &segment_id, find, with.trim())
            .map_err(|miss| match miss {
            cutlass_editor::CaptionListMiss::Empty => ShellError::Unavailable(
                "that would leave a caption with no words; delete it instead".to_owned(),
            ),
            miss => caption_miss(miss),
        })?;
        if replaced.count == 0 {
            return Err(ShellError::Unavailable("no caption says that".to_owned()));
        }
        if !replaced.requests.is_empty() {
            self.apply_requests(&replaced.requests)?;
        }
        Ok(replaced.count)
    }

    /// Take caption `segment_id` off the timeline. One undo restores it.
    pub fn remove_caption(&mut self, segment_id: &SegmentId) -> Result<(), ShellError> {
        self.refuse_locked(segment_id)?;
        self.apply(cutlass_editor::remove_caption_request(segment_id))
    }

    fn caption_words(
        &self,
        segment_id: &SegmentId,
    ) -> Result<(MaterialId, WordColumns), ShellError> {
        let draft = self.session_draft()?;
        let found = super::placed(draft, segment_id).and_then(|(segment, _)| {
            match draft.materials.get(segment.material_id.as_str())? {
                MaterialRef::Text(text) => Some((text.id.clone(), text.words.clone())),
                _ => None,
            }
        });
        found.ok_or_else(|| ShellError::Unavailable("words belong on a caption".to_owned()))
    }

    fn selected_or_refuse(&self) -> Result<SegmentId, ShellError> {
        self.selected().cloned().ok_or_else(|| {
            if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            }
        })
    }
}

fn caption_miss(miss: cutlass_editor::CaptionListMiss) -> ShellError {
    ShellError::Unavailable(miss.reason().to_owned())
}

/// The red, green and blue of `#rrggbb`, each from 0 to 1, when it reads.
pub(super) fn hex_rgb(color: &str) -> Option<[f64; 3]> {
    let body = color.trim().trim_start_matches('#');
    if body.len() != 6 || !body.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(unit_rgb(body))
}

/// `#RRGGBB` for red, green and blue from 0 to 1.
pub(super) fn rgb_hex(rgb: [f64; 3]) -> String {
    let byte = |unit: f64| {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let byte = (unit.clamp(0.0, 1.0) * 255.0).round() as u8;
        byte
    };
    format!(
        "#{:02X}{:02X}{:02X}",
        byte(rgb[0]),
        byte(rgb[1]),
        byte(rgb[2])
    )
}

/// The red, green and blue of `#rrggbb`, each from 0 to 1; white when it
/// does not read.
pub(super) fn unit_rgb(color: &str) -> [f64; 3] {
    let body = color.trim().trim_start_matches('#');
    let channel = |at: usize| {
        body.get(at..at + 2)
            .and_then(|pair| u8::from_str_radix(pair, 16).ok())
            .map_or(1.0, |byte| f64::from(byte) / 255.0)
    };
    [channel(0), channel(2), channel(4)]
}

/// The mask's values in the order of [`cutlass_model::MASK_KEYS`].
#[must_use]
pub fn mask_values(mask: &cutlass_effects::Mask) -> [f64; 7] {
    [
        mask.x,
        mask.y,
        mask.width,
        mask.height,
        mask.rotation,
        mask.feather,
        mask.round,
    ]
    .map(f64::from)
}

#[cfg(test)]
pub(super) mod tests {
    use cutlass_model::{
        Draft, MaterialAudio, MaterialColorConfig, MaterialEffect, MaterialText, MaterialVideo,
        MaterialVideoEffect, RawMaterial, Segment, SegmentId, TimeRange, Track, TrackAttribute,
        TrackFlag, TrackType,
    };
    use cutlass_store::Folder;

    use super::super::tests::{Temp, shell};
    use super::{Panel, TextLook};
    use crate::shell::Shell;

    fn row(id: &str, kind: TrackType, flag: TrackFlag, segment: &str, material: &str) -> Track {
        let mut track = Track::main(id);
        track.kind = kind;
        track.flag = flag;
        track.segments.push(Segment::new(
            segment,
            material,
            TimeRange::new(1_000_000, 2_000_000),
        ));
        track
    }

    /// One clip of each kind, each on its own row from one to three seconds.
    pub(in crate::shell) fn every_kind(temp: &Temp) -> Shell {
        let mut draft = Draft::empty("draft");
        draft.materials.videos.push(MaterialVideo::new("movie"));
        let mut photo = MaterialVideo::new("photo");
        photo.kind = "photo".to_owned();
        draft.materials.videos.push(photo);
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "color".into(),
            solid_color: "0xFF336699".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.materials.audios.push(MaterialAudio {
            id: "song".into(),
            ..MaterialAudio::default()
        });
        let mut title = MaterialText::new("title");
        title.content = "Title".to_owned();
        draft.materials.texts.push(title);
        let mut caption = MaterialText::new("caption");
        caption.content = "one two".to_owned();
        caption.words.text = vec!["one".to_owned(), "two".to_owned()];
        caption.words.start_time = vec![0, 500];
        caption.words.end_time = vec![400, 900];
        draft.materials.texts.push(caption);
        let mut lyric = MaterialText::new("lyric");
        lyric.content = "la".to_owned();
        draft.materials.texts.push(lyric);
        draft.materials.video_effects.push(MaterialVideoEffect {
            id: "shake".into(),
            name: "Shake".to_owned(),
            effect_id: "recipe/shake".to_owned(),
            value: 1.0,
            ..MaterialVideoEffect::default()
        });
        let mut filter = MaterialEffect::new("warm");
        filter.kind = "filter".to_owned();
        filter.name = "Warm".to_owned();
        draft.materials.effects.push(filter);
        let mut adjust = MaterialEffect::new("bright");
        adjust.kind = "adjust".to_owned();
        draft.materials.effects.push(adjust);
        draft.materials.stickers.push(RawMaterial {
            id: "star".into(),
            kind: "sticker".to_owned(),
            ..RawMaterial::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("main", "movie", TimeRange::new(0, 4_000_000)));
        // File order is the row order, top first: each overlay row goes
        // above the ones before it.
        draft.tracks.insert(
            0,
            row(
                "o1",
                TrackType::Video,
                TrackFlag::SubVideo,
                "overlay",
                "movie",
            ),
        );
        draft.tracks.insert(
            0,
            row(
                "o2",
                TrackType::Video,
                TrackFlag::SubVideo,
                "still",
                "photo",
            ),
        );
        draft.tracks.insert(
            0,
            row(
                "o3",
                TrackType::Video,
                TrackFlag::SubVideo,
                "solid",
                "color",
            ),
        );
        draft
            .tracks
            .push(row("a", TrackType::Audio, TrackFlag::None, "sound", "song"));
        draft
            .tracks
            .push(row("t", TrackType::Text, TrackFlag::None, "words", "title"));
        draft.tracks.push(row(
            "c",
            TrackType::Text,
            TrackFlag::None,
            "subtitle",
            "caption",
        ));
        draft.tracks.push(row(
            "l",
            TrackType::Text,
            TrackFlag::TextLyric,
            "song-line",
            "lyric",
        ));
        draft
            .tracks
            .push(row("e", TrackType::Effect, TrackFlag::None, "fx", "shake"));
        draft
            .tracks
            .push(row("f", TrackType::Filter, TrackFlag::None, "look", "warm"));
        draft.tracks.push(row(
            "j",
            TrackType::Adjust,
            TrackFlag::None,
            "tone",
            "bright",
        ));
        draft.tracks.push(row(
            "s",
            TrackType::Sticker,
            TrackFlag::None,
            "sticker",
            "star",
        ));
        draft.tracks.push(row(
            "x",
            TrackType::Composition,
            TrackFlag::None,
            "odd",
            "nowhere",
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop
    }

    fn pick(desktop: &mut Shell, id: &str) {
        desktop.select(Some(SegmentId::new(id)));
    }

    /// The video clips in drawing order, bottom first.
    fn stack(desktop: &Shell) -> Vec<String> {
        let draft = desktop.draft().unwrap();
        let painted = cutlass_model::PaintLayers::of(draft);
        let mut keys = Vec::new();
        for (track, row) in draft.tracks.iter().enumerate() {
            if !matches!(row.kind, TrackType::Video) {
                continue;
            }
            for (at, segment) in row.segments.iter().enumerate() {
                keys.push((painted.order(track, at), segment.id.to_string()));
            }
        }
        keys.sort();
        keys.into_iter().map(|(_, id)| id).collect()
    }

    #[test]
    fn arrange_needs_free_layer_and_moves_a_clip_in_one_step() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        assert_eq!(stack(&desktop), ["main", "overlay", "still", "solid"]);
        pick(&mut desktop, "overlay");
        assert!(
            desktop.arrange(cutlass_session::Arrange::Front).is_err(),
            "off, the tracks give the order"
        );
        let mut settings = desktop.project_settings().unwrap();
        settings.free_layer = true;
        desktop.save_project_settings(&settings).unwrap();
        desktop.arrange(cutlass_session::Arrange::Front).unwrap();
        assert_eq!(stack(&desktop), ["main", "still", "solid", "overlay"]);
        pick(&mut desktop, "main");
        desktop.arrange(cutlass_session::Arrange::Forward).unwrap();
        assert_eq!(stack(&desktop), ["still", "main", "solid", "overlay"]);
        desktop.undo().unwrap();
        assert_eq!(stack(&desktop), ["main", "still", "solid", "overlay"]);
        settings.free_layer = false;
        desktop.save_project_settings(&settings).unwrap();
        assert_eq!(stack(&desktop), ["main", "overlay", "still", "solid"]);
    }

    fn lock(desktop: &mut Shell, track: &str) {
        let id = desktop
            .draft()
            .unwrap()
            .tracks
            .iter()
            .find(|row| row.id.as_str() == track)
            .unwrap()
            .id
            .clone();
        desktop.toggle_attribute(id, TrackAttribute::LOCK).unwrap();
    }

    #[test]
    fn each_kind_of_clip_opens_its_own_panel() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        assert_eq!(desktop.panel(), None);
        for (id, panel) in [
            ("main", Panel::Main { still: false }),
            ("overlay", Panel::Overlay { still: false }),
            ("still", Panel::Overlay { still: true }),
            ("solid", Panel::Overlay { still: true }),
            ("sound", Panel::Audio),
            ("words", Panel::Text),
            ("subtitle", Panel::Caption),
            ("song-line", Panel::Caption),
            ("fx", Panel::Effect),
            ("look", Panel::Filter),
            ("tone", Panel::Adjust),
            ("sticker", Panel::Sticker),
            ("odd", Panel::Other),
        ] {
            pick(&mut desktop, id);
            assert_eq!(desktop.panel(), Some(panel), "{id}");
        }
        pick(&mut desktop, "fx");
        assert_eq!(desktop.effect_name().as_deref(), Some("Shake"));
        pick(&mut desktop, "look");
        assert_eq!(desktop.effect_name().as_deref(), Some("Warm"));
        pick(&mut desktop, "tone");
        assert_eq!(desktop.effect_name().as_deref(), Some("bright"));
        pick(&mut desktop, "sound");
        assert_eq!(desktop.effect_name().as_deref(), Some("song"));
    }

    #[test]
    fn a_placement_reset_is_one_step_and_a_sound_reset_is_one_step() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "overlay");
        let before = desktop.draft().unwrap().clone();
        desktop.set_position(0.5, 0.25).unwrap();
        desktop.set_scale(2.0).unwrap();
        desktop.set_rotation(45.0).unwrap();
        let moved = desktop.draft().unwrap().clone();
        desktop.reset_placement().unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!((inspection.transform_x, inspection.transform_y), (0.0, 0.0));
        assert_eq!((inspection.scale_x, inspection.rotation), (1.0, 0.0));
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &moved);
        for _ in 0..3 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.draft().unwrap(), &before);

        pick(&mut desktop, "sound");
        desktop.set_volume_db(-6.0).unwrap();
        desktop.set_fade_in(0.5).unwrap();
        let faded = desktop.draft().unwrap().clone();
        desktop.reset_sound().unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.volume, 1.0);
        assert_eq!((inspection.fade_in, inspection.fade_out), (0, 0));
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &faded);

        pick(&mut desktop, "words");
        assert!(desktop.reset_sound().is_err());
        pick(&mut desktop, "sound");
        assert!(desktop.reset_placement().is_err());
        lock(&mut desktop, "o1");
        pick(&mut desktop, "overlay");
        assert_eq!(
            desktop.reset_placement().unwrap_err().to_string(),
            "the track is locked"
        );
    }

    #[test]
    fn volume_reads_and_writes_in_decibels_with_a_silent_floor() {
        assert_eq!(super::volume_db(1.0), 0.0);
        assert!((super::volume_db(0.5) + 6.0206).abs() < 1e-3);
        assert_eq!(super::volume_db(0.0), super::SILENT_DB);
        assert_eq!(super::volume_db(f64::NAN), super::SILENT_DB);
        assert_eq!(super::volume_db(1e-9), super::SILENT_DB);
        assert_eq!(super::gain_of_db(super::SILENT_DB), 0.0);
        assert_eq!(super::gain_of_db(-90.0), 0.0);
        assert!((super::gain_of_db(12.0) - 3.981).abs() < 1e-3);
        for db in [-48.0, -6.0, 0.0, 6.0, 12.0] {
            assert!((super::volume_db(super::gain_of_db(db)) - db).abs() < 1e-9);
        }
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "sound");
        desktop.set_volume_db(super::SILENT_DB).unwrap();
        assert_eq!(desktop.inspection().unwrap().volume, 0.0);
        desktop.set_volume_db(6.0).unwrap();
        assert!((desktop.inspection().unwrap().volume - 1.9953).abs() < 1e-3);
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().volume, 0.0);
    }

    #[test]
    fn a_keyed_volume_is_set_where_the_playhead_is() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "sound");
        assert!(!desktop.setting_keyed(super::KeyedSetting::Volume));
        desktop.seek(cutlass_model::Micros(1_000_000));
        desktop
            .toggle_setting_key(super::KeyedSetting::Volume)
            .unwrap();
        desktop.seek(cutlass_model::Micros(3_000_000));
        // With keys, a change keys the volume at the playhead.
        desktop.set_volume(0.5).unwrap();
        let keys = desktop.setting_keys(super::KeyedSetting::Volume).unwrap();
        assert_eq!(
            keys.times,
            [
                cutlass_model::Micros(1_000_000),
                cutlass_model::Micros(3_000_000)
            ]
        );
        desktop.seek(cutlass_model::Micros(2_000_000));
        assert!((desktop.inspection().unwrap().volume - 0.75).abs() < 1e-9);
        // The pose's keys are apart.
        assert!(desktop.keys().is_none_or(|keys| keys.times.is_empty()));
        desktop.seek(cutlass_model::Micros(3_000_000));
        desktop
            .toggle_setting_key(super::KeyedSetting::Volume)
            .unwrap();
        let keys = desktop.setting_keys(super::KeyedSetting::Volume).unwrap();
        assert_eq!(keys.times, [cutlass_model::Micros(1_000_000)]);
        desktop.step_setting_key(super::KeyedSetting::Volume, false);
        assert_eq!(desktop.playhead(), cutlass_model::Micros(1_000_000));
    }

    #[test]
    fn a_keyed_mask_moves_and_goes_with_its_keys() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "main");
        let circle = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        desktop.set_mask(Some(circle)).unwrap();
        desktop.seek(cutlass_model::Micros(0));
        desktop
            .toggle_setting_key(super::KeyedSetting::Mask)
            .unwrap();
        desktop.seek(cutlass_model::Micros(2_000_000));
        desktop
            .set_mask(Some(cutlass_effects::Mask { x: 0.5, ..circle }))
            .unwrap();
        desktop.seek(cutlass_model::Micros(1_000_000));
        let mask = desktop.inspection().unwrap().mask.unwrap();
        assert!((mask.x - 0.25).abs() < 1e-6, "{mask:?}");
        // One undo step takes the last key off, and the mask is back.
        desktop.undo().unwrap();
        let mask = desktop.inspection().unwrap().mask.unwrap();
        assert!(mask.x.abs() < 1e-6, "{mask:?}");
        desktop.set_mask(None).unwrap();
        assert!(!desktop.setting_keyed(super::KeyedSetting::Mask));
        assert!(desktop.inspection().unwrap().mask.is_none());
    }

    #[test]
    fn each_adjust_slider_keys_on_its_own_and_reset_takes_the_keys_off() {
        use super::KeyedSetting;
        use cutlass_effects::AdjustKey;
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "main");
        let exposure = KeyedSetting::Adjust(AdjustKey::Exposure);
        desktop.seek(cutlass_model::Micros(0));
        desktop.toggle_setting_key(exposure).unwrap();
        desktop.seek(cutlass_model::Micros(2_000_000));
        desktop.set_adjust(AdjustKey::Exposure, 0.5).unwrap();
        // Contrast is not keyed, so it is stored all along the clip.
        desktop.set_adjust(AdjustKey::Contrast, 0.25).unwrap();
        let times = |desktop: &Shell, setting| desktop.setting_keys(setting).unwrap().times;
        assert_eq!(times(&desktop, exposure).len(), 2);
        assert!(times(&desktop, KeyedSetting::Adjust(AdjustKey::Contrast)).is_empty());
        desktop.seek(cutlass_model::Micros(1_000_000));
        let adjust = desktop.inspection().unwrap().adjust;
        assert!((adjust.get(AdjustKey::Exposure) - 0.25).abs() < 1e-6);
        assert!((adjust.get(AdjustKey::Contrast) - 0.25).abs() < 1e-6);
        // Nothing in the pose was keyed.
        assert!(desktop.keys().is_none_or(|keys| keys.times.is_empty()));

        desktop.reset_adjust().unwrap();
        assert!(times(&desktop, exposure).is_empty());
        assert!(desktop.inspection().unwrap().adjust.is_identity());
        desktop.undo().unwrap();
        assert_eq!(times(&desktop, exposure).len(), 2);
    }

    #[test]
    fn a_chroma_key_keys_its_intensity_and_shadow_apart() {
        use super::KeyedSetting;
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "main");
        desktop.set_chroma("#00ff00", 0.5, 0.0).unwrap();
        desktop.seek(cutlass_model::Micros(0));
        desktop
            .toggle_setting_key(KeyedSetting::ChromaStrength)
            .unwrap();
        desktop.seek(cutlass_model::Micros(2_000_000));
        desktop.set_chroma("#00ff00", 1.0, 0.0).unwrap();
        // The shadow is not keyed, so it is stored all along the clip.
        desktop.set_chroma("#00ff00", 1.0, 0.25).unwrap();
        let times = |desktop: &Shell, setting| desktop.setting_keys(setting).unwrap().times;
        assert_eq!(times(&desktop, KeyedSetting::ChromaStrength).len(), 2);
        assert!(times(&desktop, KeyedSetting::ChromaShadow).is_empty());
        desktop.seek(cutlass_model::Micros(1_000_000));
        let chroma = desktop.inspection().unwrap().chroma.unwrap();
        assert!((chroma.strength - 0.75).abs() < 1e-6, "{chroma:?}");
        assert!((chroma.shadow - 0.25).abs() < 1e-6, "{chroma:?}");
        // Taking the key off takes its keys too, in one undo step.
        desktop.set_chroma("", 0.0, 0.0).unwrap();
        assert!(desktop.inspection().unwrap().chroma.is_none());
        assert!(times(&desktop, KeyedSetting::ChromaStrength).is_empty());
        desktop.undo().unwrap();
        assert_eq!(times(&desktop, KeyedSetting::ChromaStrength).len(), 2);
        // A clip that is not a bundled filter has no Amount to key.
        pick(&mut desktop, "fx");
        assert!(!desktop.is_filter());
        assert!(
            desktop
                .toggle_setting_key(KeyedSetting::FilterStrength)
                .is_err()
        );
    }

    #[test]
    fn an_in_effect_fits_its_clip_from_the_inspector_and_undoes() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "fx");
        // Shake only jitters: there is nothing to fit.
        assert_eq!(desktop.effect_fit(), None);
        assert!(desktop.set_effect_fit(true).is_err());
        let mut draft = desktop.draft().unwrap().clone();
        draft.materials.video_effects[0].effect_id = "recipe/blur-in".to_owned();
        let other = Temp::new();
        Folder::new(draft).save(&other.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&other.path).unwrap();
        pick(&mut desktop, "fx");
        assert_eq!(desktop.effect_fit(), Some(false));
        desktop.set_effect_fit(true).unwrap();
        assert_eq!(desktop.effect_fit(), Some(true));
        desktop.undo().unwrap();
        assert_eq!(desktop.effect_fit(), Some(false));
    }

    #[test]
    fn a_recipe_control_keys_on_its_own_and_speed_is_never_keyed() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "fx");
        assert_eq!(desktop.effect_control_setting("speed"), None);
        let intensity = desktop.effect_control_setting("intensity").unwrap();
        desktop.seek(cutlass_model::Micros(1_000_000));
        desktop.toggle_setting_key(intensity).unwrap();
        desktop.seek(cutlass_model::Micros(3_000_000));
        desktop.set_effect_control("intensity", 2.0).unwrap();
        desktop.set_effect_control("speed", 2.0).unwrap();
        assert_eq!(desktop.setting_keys(intensity).unwrap().times.len(), 2);
        desktop.seek(cutlass_model::Micros(2_000_000));
        let value = |desktop: &Shell, id: &str| {
            desktop
                .effect_controls()
                .unwrap()
                .into_iter()
                .find(|(control, _)| control.id == id)
                .unwrap()
                .1
        };
        assert!((value(&desktop, "intensity") - 1.5).abs() < 1e-6);
        // Speed was stored, the same all along the effect.
        assert_eq!(value(&desktop, "speed"), 2.0);
        let draft = desktop.draft().unwrap();
        let fx = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "fx")
            .unwrap();
        let names: Vec<&str> = fx
            .common_keyframes
            .iter()
            .map(|group| group.property_type.as_str())
            .collect();
        assert_eq!(names, ["KFTypeEffectControl_intensity"]);
    }

    #[test]
    fn a_glow_intensity_keys_without_its_range() {
        use super::KeyedSetting;
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        desktop.set_text_glow("#FFFFFF", 0.2, 0.5).unwrap();
        desktop.seek(cutlass_model::Micros(1_000_000));
        desktop
            .toggle_setting_key(KeyedSetting::GlowStrength)
            .unwrap();
        desktop.seek(cutlass_model::Micros(3_000_000));
        desktop.set_text_glow("#FFFFFF", 0.6, 0.5).unwrap();
        // Range has no keys, so it is stored all along the title.
        desktop.set_text_glow("#FFFFFF", 0.6, 0.9).unwrap();
        let times = |desktop: &Shell, setting| desktop.setting_keys(setting).unwrap().times;
        assert_eq!(times(&desktop, KeyedSetting::GlowStrength).len(), 2);
        assert!(times(&desktop, KeyedSetting::GlowRange).is_empty());
        desktop.seek(cutlass_model::Micros(2_000_000));
        let look = desktop.text_look().unwrap();
        assert!((look.glow_strength - 0.4).abs() < 1e-6);
        assert!((look.glow_range - 0.9).abs() < 1e-6);
    }

    #[test]
    fn each_text_style_keys_on_its_own() {
        use super::KeyedSetting;
        use cutlass_model::TextStyleKey as Style;
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        desktop.set_text_size(20.0).unwrap();
        desktop.set_text_shadow("#000000", 10.0, 45.0, 0.5).unwrap();
        let (start, end) = (
            cutlass_model::Micros(1_000_000),
            cutlass_model::Micros(3_000_000),
        );
        desktop.seek(start);
        desktop
            .toggle_setting_key(KeyedSetting::TextStyle(Style::Size))
            .unwrap();
        desktop
            .toggle_setting_key(KeyedSetting::TextStyle(Style::ShadowDistance))
            .unwrap();
        desktop.seek(end);
        desktop.set_text_size(60.0).unwrap();
        desktop.set_text_shadow("#000000", 50.0, 45.0, 0.5).unwrap();
        // Not keyed, so stored all along the title.
        desktop.set_letter_spacing(0.5).unwrap();
        desktop.set_text_shadow("#000000", 50.0, 90.0, 0.5).unwrap();
        let times = |desktop: &Shell, key| {
            desktop
                .setting_keys(KeyedSetting::TextStyle(key))
                .unwrap()
                .times
        };
        assert_eq!(times(&desktop, Style::Size).len(), 2);
        assert_eq!(times(&desktop, Style::ShadowDistance).len(), 2);
        for other in [Style::LetterSpacing, Style::ShadowAngle, Style::ShadowBlur] {
            assert!(times(&desktop, other).is_empty(), "{other:?}");
        }
        desktop.seek(cutlass_model::Micros(2_000_000));
        let inspection = desktop.inspection().unwrap();
        assert!((inspection.text_size - 40.0).abs() < 1e-6);
        assert!((inspection.letter_spacing - 0.5).abs() < 1e-6);
        let look = desktop.text_look().unwrap();
        assert!((look.shadow_distance - 30.0).abs() < 1e-6, "{look:?}");
        assert!((look.shadow_angle - 90.0).abs() < 1e-6, "{look:?}");
    }

    #[test]
    fn each_mask_part_keys_on_its_own() {
        use super::KeyedSetting;
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "main");
        let circle = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        desktop.set_mask(Some(circle)).unwrap();
        desktop.seek(cutlass_model::Micros(0));
        desktop
            .toggle_setting_key(KeyedSetting::MaskFeather)
            .unwrap();
        desktop.seek(cutlass_model::Micros(2_000_000));
        desktop
            .set_mask(Some(cutlass_effects::Mask {
                feather: 1.0,
                ..circle
            }))
            .unwrap();
        let times = |desktop: &Shell, part| desktop.setting_keys(part).unwrap().times;
        assert_eq!(times(&desktop, KeyedSetting::MaskFeather).len(), 2);
        // Moving the mask is stored, not keyed, and the feather keys stay.
        desktop
            .set_mask(Some(cutlass_effects::Mask {
                x: 0.5,
                feather: 1.0,
                ..circle
            }))
            .unwrap();
        for part in [
            KeyedSetting::MaskPosition,
            KeyedSetting::MaskSize,
            KeyedSetting::MaskRotation,
            KeyedSetting::MaskRound,
        ] {
            assert!(times(&desktop, part).is_empty(), "{part:?}");
        }
        assert_eq!(times(&desktop, KeyedSetting::MaskFeather).len(), 2);
        desktop.seek(cutlass_model::Micros(1_000_000));
        let mask = desktop.inspection().unwrap().mask.unwrap();
        assert!((mask.x - 0.5).abs() < 1e-6, "{mask:?}");
        assert!(
            (mask.feather - (circle.feather + 1.0) / 2.0).abs() < 1e-6,
            "{mask:?}"
        );
    }

    #[test]
    fn a_title_pattern_shows_in_the_inspector_and_undoes_in_one_step() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        let off = cutlass_session::TextPattern::default();
        assert_eq!(desktop.inspection().unwrap().text_pattern, off);
        let all = cutlass_session::TextPattern {
            bold: true,
            italic: true,
            underline: true,
        };
        desktop.set_text_pattern(all).unwrap();
        assert_eq!(desktop.inspection().unwrap().text_pattern, all);
        let revision = desktop.revision();
        desktop.set_text_pattern(all).unwrap();
        assert_eq!(desktop.revision(), revision);
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().text_pattern, off);
        pick(&mut desktop, "main");
        assert!(desktop.set_text_pattern(all).is_err());
    }

    #[test]
    fn a_title_face_alignment_and_case_are_one_step_each() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        let sample: &[u8] = include_bytes!("../../../../crates/font/fixtures/sample.ttf");
        desktop.use_faces(vec![("A.ttf", sample.to_vec()), ("B.ttf", sample.to_vec())]);
        assert_eq!(desktop.text_faces(), ["A.ttf", "B.ttf"]);
        pick(&mut desktop, "words");
        let before = desktop.draft().unwrap().clone();
        assert_eq!(desktop.text_words().as_deref(), Some("Title"));

        desktop.set_text_face("B.ttf").unwrap();
        assert_eq!(desktop.inspection().unwrap().font, "B.ttf");
        let revision = desktop.revision();
        desktop.set_text_face("B.ttf").unwrap();
        assert_eq!(desktop.revision(), revision);
        assert_eq!(
            desktop.set_text_face("C.ttf").unwrap_err().to_string(),
            "that face is not installed"
        );

        desktop.set_text_align(2).unwrap();
        assert_eq!(desktop.inspection().unwrap().text_align, 2);
        assert!(desktop.set_text_align(7).is_err());

        desktop.set_text_case(super::LetterCase::Upper).unwrap();
        assert_eq!(desktop.text_words().as_deref(), Some("TITLE"));
        let revision = desktop.revision();
        desktop.set_text_case(super::LetterCase::Upper).unwrap();
        assert_eq!(desktop.revision(), revision);
        desktop.set_text_case(super::LetterCase::Lower).unwrap();
        assert_eq!(desktop.text_words().as_deref(), Some("title"));

        for _ in 0..4 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.draft().unwrap(), &before);
        pick(&mut desktop, "main");
        assert_eq!(desktop.text_words(), None);
        assert!(desktop.set_text_face("A.ttf").is_err());
        assert!(desktop.set_text_case(super::LetterCase::Title).is_err());
    }

    #[test]
    fn title_case_raises_each_word_and_keeps_the_gaps() {
        use super::LetterCase;
        assert_eq!(
            LetterCase::Title.apply("hELLO  wide\nworld"),
            "Hello  Wide\nWorld"
        );
        assert_eq!(LetterCase::Title.apply("one\ttwo"), "One\tTwo");
        assert_eq!(LetterCase::Title.apply(""), "");
        assert_eq!(LetterCase::Upper.apply("straße"), "STRASSE");
        assert_eq!(LetterCase::Lower.apply("ÉCOLE"), "école");
    }

    #[test]
    fn a_picture_or_sticker_turns_through_one_request_and_a_sound_does_not() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        for id in ["main", "overlay", "words", "sticker"] {
            pick(&mut desktop, id);
            desktop.set_rotation(30.0).unwrap();
            assert_eq!(desktop.inspection().unwrap().rotation, 30.0, "{id}");
            desktop.set_position(0.25, -0.5).unwrap();
            desktop.set_opacity(0.5).unwrap();
            desktop.undo().unwrap();
            desktop.undo().unwrap();
            let inspection = desktop.inspection().unwrap();
            assert_eq!(inspection.rotation, 30.0, "{id}");
            assert_eq!(inspection.opacity, 1.0, "{id}");
            desktop.undo().unwrap();
            assert_eq!(desktop.inspection().unwrap().rotation, 0.0, "{id}");
        }
        for id in ["sound", "fx", "look"] {
            pick(&mut desktop, id);
            let before = desktop.draft().unwrap().clone();
            assert_eq!(
                desktop.set_rotation(30.0).unwrap_err().to_string(),
                "a turn belongs on a picture"
            );
            assert_eq!(desktop.draft().unwrap(), &before);
        }
        pick(&mut desktop, "main");
        assert!(desktop.set_rotation(f64::NAN).is_err());
        lock(&mut desktop, "s");
        pick(&mut desktop, "sticker");
        assert_eq!(
            desktop.set_rotation(90.0).unwrap_err().to_string(),
            "the track is locked"
        );
    }

    #[test]
    fn an_effect_or_filter_strength_is_one_step_and_a_title_has_none() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        // A recipe effect's controls set how strong it is.
        pick(&mut desktop, "fx");
        assert_eq!(desktop.effect_strength(), None);
        let before = desktop.draft().unwrap().clone();
        assert!(desktop.set_effect_strength(0.4).is_err());
        assert_eq!(desktop.draft().unwrap(), &before);

        pick(&mut desktop, "look");
        let before = desktop.draft().unwrap().clone();
        desktop.set_effect_strength(0.4).unwrap();
        assert_eq!(desktop.effect_strength(), Some(0.4));
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);

        assert_eq!(desktop.effect_strength(), Some(0.5));
        desktop.set_effect_strength(0.9).unwrap();
        assert_eq!(desktop.effect_strength(), Some(0.9));
        assert_eq!(
            desktop.set_effect_strength(1.5).unwrap_err().to_string(),
            "the strength must be from zero to one"
        );
        assert_eq!(desktop.effect_strength(), Some(0.9));

        pick(&mut desktop, "words");
        assert_eq!(desktop.effect_strength(), None);
        assert_eq!(
            desktop.set_effect_strength(0.5).unwrap_err().to_string(),
            "a strength belongs on an effect, filter, or adjustment"
        );
        lock(&mut desktop, "f");
        pick(&mut desktop, "look");
        assert_eq!(
            desktop.set_effect_strength(0.1).unwrap_err().to_string(),
            "the track is locked"
        );
    }

    #[test]
    fn a_sound_panel_sets_volume_fade_and_speed_one_step_each() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "sound");
        let before = desktop.draft().unwrap().clone();
        desktop.set_volume(0.5).unwrap();
        desktop.set_fade_in(0.25).unwrap();
        desktop.set_fade_out(0.5).unwrap();
        desktop.set_speed(2.0).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.volume, 0.5);
        assert_eq!(
            (inspection.fade_in, inspection.fade_out),
            (250_000, 500_000)
        );
        assert_eq!(inspection.speed, 2.0);
        for _ in 0..4 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.draft().unwrap(), &before);
        pick(&mut desktop, "words");
        assert!(desktop.set_fade_in(1.0).is_err());
    }

    #[test]
    fn a_title_shadow_opacity_is_set_and_kept_while_off() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        desktop
            .set_text_shadow("#000000", 0.0, cutlass_editor::SHADOW_ANGLE, 0.0)
            .unwrap();
        assert_eq!(desktop.text_look().unwrap().shadow_alpha, 0.9);
        desktop.set_text_shadow_opacity(0.4).unwrap();
        assert_eq!(desktop.text_look().unwrap().shadow_alpha, 0.4);
        desktop
            .set_text_shadow("", 8.0, cutlass_editor::SHADOW_ANGLE, 0.3)
            .unwrap();
        desktop
            .set_text_shadow("#000000", 8.0, cutlass_editor::SHADOW_ANGLE, 0.3)
            .unwrap();
        assert_eq!(desktop.text_look().unwrap().shadow_alpha, 0.4);
        assert!(desktop.set_text_shadow_opacity(1.5).is_err());
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert_eq!(desktop.text_look().unwrap().shadow_alpha, 0.9);
    }

    #[test]
    fn a_title_background_is_laid_out_by_line_room_and_offset() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        desktop.set_text_background("#000000", 1.0, 0.0).unwrap();
        desktop
            .set_text_background_box(true, 0.14, 0.14, -0.5, 0.25)
            .unwrap();
        let look = desktop.text_look().unwrap();
        assert!(look.background_lines);
        assert_eq!(
            (look.background_width, look.background_height),
            (0.14, 0.14)
        );
        assert_eq!(
            (look.background_offset_x, look.background_offset_y),
            (-0.5, 0.25)
        );
        assert!(
            desktop
                .set_text_background_box(false, 2.0, 0.1, 0.0, 0.0)
                .is_err()
        );
        desktop.undo().unwrap();
        assert!(!desktop.text_look().unwrap().background_lines);
    }

    #[test]
    fn a_title_slant_is_set_keyed_and_undone() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        let start = desktop.selected_segment().unwrap().target.start;
        desktop.seek(start);
        let before = desktop.draft().unwrap().clone();
        desktop.set_text_slant(-20.0).unwrap();
        assert_eq!(desktop.text_look().unwrap().slant, -20.0);
        assert!(desktop.set_text_slant(60.0).is_err());
        desktop
            .toggle_setting_key(crate::shell::KeyedSetting::TextStyle(
                cutlass_model::TextStyleKey::Slant,
            ))
            .unwrap();
        // A keyed slant takes a key where the playhead is.
        desktop.set_text_slant(10.0).unwrap();
        assert_eq!(desktop.text_look().unwrap().slant, 10.0);
        for _ in 0..3 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    #[test]
    fn a_title_curve_bends_straightens_and_keeps_its_degrees() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        let before = desktop.draft().unwrap().clone();
        desktop.set_text_curve(true, 72.0).unwrap();
        let look = desktop.text_look().unwrap();
        assert!(look.curve_on);
        assert_eq!(look.curve, 72.0);
        desktop.set_text_curve(false, 72.0).unwrap();
        let look = desktop.text_look().unwrap();
        assert!(!look.curve_on);
        assert_eq!(look.curve, 72.0);
        assert!(desktop.set_text_curve(true, 400.0).is_err());
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    #[test]
    fn a_title_glow_streams_as_rays_that_lean_and_goes_back_to_soft() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        let before = desktop.draft().unwrap().clone();

        // Even is kept through a change of range, which goes past 100 %.
        desktop.set_text_glow("#FFFFFF", 0.6, 1.0).unwrap();
        desktop.set_text_glow_even(true).unwrap();
        desktop.set_text_glow("#FFFFFF", 0.6, 2.5).unwrap();
        let look = desktop.text_look().unwrap();
        assert!(look.glow_even && look.glow_range == 2.5);
        desktop.set_text_glow("", 0.0, 0.0).unwrap();

        // Picking rays on a title with no glow gives it a white one.
        desktop.set_text_glow_rays(true).unwrap();
        let look = desktop.text_look().unwrap();
        assert_eq!(look.glow_color, "#FFFFFF");
        assert!(look.glow_rays);
        assert_eq!(look.glow_strength, super::RAYS_STRENGTH_START);
        assert_eq!(look.glow_range, super::RAYS_RANGE_START);

        desktop.set_text_glow_lean(-1.0, 3.0).unwrap();
        desktop.set_text_glow("#FF0000", 0.8, 0.6).unwrap();
        let look = desktop.text_look().unwrap();
        assert_eq!((look.glow_lean_x, look.glow_lean_y), (-1.0, 3.0));
        assert!(look.glow_rays);
        assert_eq!(look.glow_color, "#FF0000");
        assert!(desktop.set_text_glow_lean(50.0, 0.0).is_err());

        // Picking rays again changes nothing; soft takes its own starts and
        // stands the rays straight.
        let draft = desktop.draft().unwrap().clone();
        desktop.set_text_glow_rays(true).unwrap();
        assert_eq!(desktop.draft().unwrap(), &draft);
        desktop.set_text_glow_rays(false).unwrap();
        let look = desktop.text_look().unwrap();
        assert!(!look.glow_rays);
        assert_eq!(look.glow_color, "#FF0000");
        assert_eq!(look.glow_strength, super::GLOW_STRENGTH_START);
        assert_eq!((look.glow_lean_x, look.glow_lean_y), (0.0, 0.0));

        for _ in 0..8 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    #[test]
    fn a_font_file_is_added_and_the_title_is_set_in_it() {
        const SAMPLE: &[u8] = include_bytes!("../../../../crates/font/fixtures/sample.ttf");
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        let fonts = temp.path.join("Fonts");
        desktop.keep_fonts_folder(fonts.clone());
        pick(&mut desktop, "words");
        let bad = temp.path.join("bad.ttf");
        std::fs::write(&bad, b"no font").unwrap();
        let said = desktop.add_text_font(&bad).unwrap_err().to_string();
        assert!(said.contains("not a font"), "{said}");
        assert!(!fonts.exists());
        let mine = temp.path.join("Zz Mine.ttf");
        std::fs::write(&mine, SAMPLE).unwrap();
        desktop.add_text_font(&mine).unwrap();
        assert_eq!(std::fs::read(fonts.join("Zz Mine.ttf")).unwrap(), SAMPLE);
        assert!(
            desktop
                .text_faces()
                .iter()
                .any(|face| face == "Zz Mine.ttf")
        );
        let set = |desktop: &Shell| {
            let draft = desktop.draft().unwrap();
            draft
                .materials
                .texts
                .iter()
                .any(|text| text.font_path == "Zz Mine.ttf")
        };
        assert!(set(&desktop));
        // A window without that font says which it lacks.
        let missing = |desktop: &Shell| {
            desktop
                .missing_fonts_note()
                .is_some_and(|note| note.contains("Zz Mine.ttf"))
        };
        assert!(!missing(&desktop));
        desktop.keep_fonts_folder(temp.path.join("Other"));
        desktop.follow_faces();
        assert!(missing(&desktop));

        // The assistant and MCP add one by its path in the same way.
        desktop.undo().unwrap();
        assert!(!set(&desktop));
        let add = |desktop: &mut Shell, face: &str| {
            let revision = desktop.session().unwrap().revision();
            let call = cutlass_agent::ToolCall {
                id: "1".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: serde_json::json!({
                    "expected_revision": revision,
                    "requests": [{"op": "set_text_font", "segment_id": "words", "face": face}],
                })
                .to_string(),
            };
            desktop.run_agent_tool(&call, &[]).outcome
        };
        let refused = add(&mut desktop, "Zz Mine.ttf");
        assert!(refused.is_error, "{}", refused.content);
        assert!(refused.content.contains("Zz Mine.ttf"));
        let added = add(&mut desktop, &mine.display().to_string());
        assert!(!added.is_error, "{}", added.content);
        assert!(set(&desktop) && !missing(&desktop));
    }

    #[test]
    fn a_title_takes_outline_shadow_box_and_glow_with_starting_amounts() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "words");
        let before = desktop.draft().unwrap().clone();
        assert_eq!(
            desktop.text_look(),
            Some(TextLook {
                background_alpha: 1.0,
                shadow_angle: cutlass_editor::SHADOW_ANGLE,
                ..TextLook::default()
            })
        );

        desktop.set_text_outline("#FF0000", 0.0).unwrap();
        desktop
            .set_text_shadow("#000000", 0.0, cutlass_editor::SHADOW_ANGLE, 0.0)
            .unwrap();
        desktop.set_text_background("#FFFFFF", 0.0, 0.0).unwrap();
        desktop.set_text_glow("#00FF00", 0.0, 0.0).unwrap();
        let look = desktop.text_look().unwrap();
        assert_eq!(look.outline_color, "#FF0000");
        assert_eq!(look.outline_width, super::OUTLINE_START);
        assert_eq!(look.shadow_color, "#000000");
        assert_eq!(look.shadow_distance, super::SHADOW_DISTANCE_START);
        assert_eq!(look.shadow_blur, super::SHADOW_BLUR_START);
        assert_eq!(look.background_color, "#FFFFFF");
        assert_eq!(look.background_alpha, super::BACKGROUND_ALPHA_START);
        assert_eq!(look.background_round, super::BACKGROUND_ROUND_START);
        assert_eq!(look.glow_color, "#00FF00");
        assert_eq!(look.glow_strength, super::GLOW_STRENGTH_START);
        assert_eq!(look.glow_range, super::GLOW_RANGE_START);

        desktop
            .set_text_shadow("#000000", 20.0, -45.0, 0.5)
            .unwrap();
        let text = desktop.draft().unwrap().materials.texts[0].clone();
        assert_eq!(text.shadow_angle, -45.0);
        assert_eq!(text.shadow_distance, 20.0);
        desktop.set_text_outline("", 0.1).unwrap();
        let look = desktop.text_look().unwrap();
        assert_eq!(look.outline_color, "");
        assert_eq!(look.outline_width, 0.1);

        for _ in 0..6 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.draft().unwrap(), &before);

        let refused = desktop.set_text_outline("#FF0000", 1.0);
        assert_eq!(desktop.draft().unwrap(), &before);
        assert!(refused.is_err());
        assert!(desktop.set_text_glow("#00FF00", 2.0, 0.5).is_err());
        assert!(desktop.set_text_background("nope", 1.0, 0.0).is_err());
        assert_eq!(desktop.draft().unwrap(), &before);

        // A bubble shapes a background it brings; None takes both off in
        // one step.
        desktop.set_text_bubble("thought").unwrap();
        let look = desktop.text_look().unwrap();
        assert_eq!(
            (look.bubble.as_str(), look.background_color.as_str()),
            ("thought", "#FFFFFF")
        );
        desktop.set_text_bubble("").unwrap();
        let look = desktop.text_look().unwrap();
        assert_eq!(
            (look.bubble.as_str(), look.background_color.as_str()),
            ("", "")
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.text_look().unwrap().bubble, "thought");
        assert!(desktop.set_text_bubble("cloud").is_err());

        // An effect sets every part in one step and reads back as itself.
        desktop.set_text_effect("pop").unwrap();
        let look = desktop.text_look().unwrap();
        assert_eq!(
            cutlass_editor::text_effect_of(&look).map(|effect| effect.id),
            Some("pop")
        );
        desktop.undo().unwrap();
        assert_ne!(
            cutlass_editor::text_effect_of(&desktop.text_look().unwrap()).map(|effect| effect.id),
            Some("pop")
        );
        assert!(desktop.set_text_effect("sparkle").is_err());

        pick(&mut desktop, "main");
        assert_eq!(desktop.text_look(), None);
        assert_eq!(
            desktop
                .set_text_outline("#FF0000", 0.1)
                .unwrap_err()
                .to_string(),
            "a text style belongs on text"
        );
        lock(&mut desktop, "t");
        pick(&mut desktop, "words");
        assert_eq!(
            desktop
                .set_text_glow("#00FF00", 0.5, 0.5)
                .unwrap_err()
                .to_string(),
            "the track is locked"
        );
    }

    #[test]
    fn the_caption_list_edits_adds_and_deletes_lines_one_step_each() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "subtitle");
        let before = desktop.draft().unwrap().clone();
        let rows = desktop.caption_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].text, "one two");
        let id = rows[0].segment_id.clone();

        desktop.set_caption_line(&id, " one three ").unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.words.text, ["one", "three"]);
        assert_eq!(inspection.words.start_time[0], 0);
        assert_eq!(inspection.words.end_time[1], 900);
        assert!(desktop.set_caption_line(&id, "   ").is_err());

        desktop.add_caption_after(&id).unwrap();
        let rows = desktop.caption_rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].text, cutlass_editor::NEW_CAPTION_TEXT);
        let added = rows[1].segment_id.clone();
        desktop.remove_caption(&added).unwrap();
        assert_eq!(desktop.caption_rows().len(), 1);

        for _ in 0..3 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.draft().unwrap(), &before);

        pick(&mut desktop, "main");
        assert!(desktop.caption_rows().is_empty());
    }

    #[test]
    fn a_caption_paragraph_edit_keeps_its_word_times() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "subtitle");
        let paragraphs = desktop.caption_paragraphs();
        assert_eq!(paragraphs.len(), 1);
        assert_eq!(paragraphs[0].text, "one two");
        desktop.set_caption_paragraph(0, "one too").unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.words.text, ["one", "too"]);
        assert_eq!(inspection.words.start_time, [0, 500]);
        assert!(desktop.set_caption_paragraph(4, "x").is_err());
        desktop.undo().unwrap();
        assert_eq!(desktop.caption_paragraphs()[0].text, "one two");
    }

    /// Two captions on a subtitle row and a title on a plain text row.
    fn subtitle_row(temp: &Temp) -> Shell {
        let mut draft = Draft::empty("D");
        for (id, words) in [("first", "one"), ("second", "two"), ("title", "hi")] {
            let mut text = MaterialText::new(id);
            text.kind = if id == "title" { "text" } else { "subtitle" }.to_owned();
            text.content = words.to_owned();
            text.font_size = 15.0;
            draft.materials.texts.push(text);
        }
        let mut subs = row(
            "subs",
            TrackType::Text,
            TrackFlag::TextSubtitle,
            "first",
            "first",
        );
        subs.segments.push(Segment::new(
            "second",
            "second",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        draft.tracks.push(subs);
        draft
            .tracks
            .push(row("t", TrackType::Text, TrackFlag::None, "title", "title"));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop
    }

    fn sizes(desktop: &Shell) -> Vec<f64> {
        let draft = desktop.draft().unwrap();
        ["first", "second", "title"]
            .iter()
            .map(|id| {
                draft
                    .materials
                    .texts
                    .iter()
                    .find(|text| text.id.as_str() == *id)
                    .unwrap()
                    .font_size
            })
            .collect()
    }

    #[test]
    fn a_main_caption_style_change_reaches_its_row_only_while_apply_to_all_is_on() {
        let temp = Temp::new();
        let mut desktop = subtitle_row(&temp);
        pick(&mut desktop, "first");
        assert!(desktop.all_captions());
        assert!(desktop.on_main_captions());
        desktop.set_text_size(40.0).unwrap();
        assert_eq!(sizes(&desktop), [40.0, 40.0, 15.0]);
        desktop.undo().unwrap();
        assert_eq!(sizes(&desktop), [15.0, 15.0, 15.0]);

        desktop.set_all_captions(false);
        desktop.set_text_size(30.0).unwrap();
        assert_eq!(sizes(&desktop), [30.0, 15.0, 15.0]);

        desktop.set_all_captions(true);
        pick(&mut desktop, "title");
        assert!(!desktop.on_main_captions());
        desktop.set_text_size(20.0).unwrap();
        assert_eq!(sizes(&desktop), [30.0, 15.0, 20.0]);
    }

    #[test]
    fn a_main_caption_parts_and_glow_reach_its_row_while_apply_to_all_is_on() {
        let temp = Temp::new();
        let mut desktop = subtitle_row(&temp);
        pick(&mut desktop, "first");
        let texts = |desktop: &Shell| -> Vec<MaterialText> {
            let draft = desktop.draft().unwrap();
            ["first", "second", "title"]
                .iter()
                .map(|id| {
                    draft
                        .materials
                        .texts
                        .iter()
                        .find(|text| text.id.as_str() == *id)
                        .unwrap()
                        .clone()
                })
                .collect()
        };
        desktop.set_text_outline("#FF0000", 0.05).unwrap();
        desktop.set_text_shadow("#000000", 8.0, -45.0, 0.3).unwrap();
        desktop.set_text_shadow_opacity(0.5).unwrap();
        desktop.set_text_background("#00FF00", 1.0, 0.2).unwrap();
        desktop
            .set_text_background_box(true, 0.2, 0.1, 0.0, 0.0)
            .unwrap();
        desktop.set_text_curve(true, 72.0).unwrap();
        for (at, text) in texts(&desktop).iter().enumerate() {
            let row = at < 2;
            assert_eq!(text.border_color == "#FF0000", row, "{at}");
            assert_eq!(text.has_shadow, row, "{at}");
            assert_eq!(text.shadow_alpha == 0.5, row, "{at}");
            assert_eq!(text.background_color == "#00FF00", row, "{at}");
            assert_eq!(text.background_lines, row, "{at}");
            assert_eq!(text.curve_on, row, "{at}");
        }

        // Each caption on the row glows with a glow of its own.
        desktop.set_text_glow_rays(true).unwrap();
        let draft = desktop.draft().unwrap();
        let glows: Vec<Option<cutlass_model::MaterialId>> = ["first", "second", "title"]
            .iter()
            .map(|id| {
                let segment = draft
                    .tracks
                    .iter()
                    .flat_map(|track| &track.segments)
                    .find(|segment| segment.id.as_str() == *id)
                    .unwrap();
                cutlass_model::segment_bloom(&draft.materials, segment)
                    .map(|effect| effect.id.clone())
            })
            .collect();
        assert!(glows[0].is_some() && glows[1].is_some() && glows[2].is_none());
        assert_ne!(glows[0], glows[1]);

        // Off, a change reaches the picked caption alone.
        desktop.set_all_captions(false);
        desktop.set_text_curve(false, 72.0).unwrap();
        let curved: Vec<bool> = texts(&desktop).iter().map(|text| text.curve_on).collect();
        assert_eq!(curved, [false, true, false]);
    }

    #[test]
    fn a_main_caption_takes_a_pattern_preset_and_bubble_with_its_row() {
        let temp = Temp::new();
        let mut desktop = subtitle_row(&temp);
        pick(&mut desktop, "first");
        let field = |desktop: &Shell, read: fn(&MaterialText) -> String| -> Vec<String> {
            let draft = desktop.draft().unwrap();
            ["first", "second", "title"]
                .iter()
                .map(|id| {
                    read(
                        draft
                            .materials
                            .texts
                            .iter()
                            .find(|text| text.id.as_str() == *id)
                            .unwrap(),
                    )
                })
                .collect()
        };
        desktop
            .set_text_pattern(cutlass_session::TextPattern {
                underline: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            field(&desktop, |text| text.underline.to_string()),
            ["true", "true", "false"]
        );
        let paper = cutlass_editor::TEXT_PRESETS
            .iter()
            .position(|preset| preset.name == "Paper box")
            .unwrap();
        desktop.set_text_preset(paper).unwrap();
        assert_eq!(
            field(&desktop, |text| text.background_color.clone()),
            ["#FFFFFF", "#FFFFFF", ""]
        );
        desktop.set_text_bubble("speech").unwrap();
        assert_eq!(
            field(&desktop, |text| text.bubble.clone()),
            ["speech", "speech", ""]
        );
        desktop.undo().unwrap();
        assert_eq!(field(&desktop, |text| text.bubble.clone()), ["", "", ""]);
    }

    #[test]
    fn a_main_caption_takes_an_effect_and_a_bubble_look_with_its_row() {
        let temp = Temp::new();
        let mut desktop = subtitle_row(&temp);
        pick(&mut desktop, "first");
        // Each clip's look, by its material: the first two are the row's.
        let looks = |desktop: &Shell| -> Vec<TextLook> {
            let draft = desktop.draft().unwrap();
            ["first", "second", "title"]
                .iter()
                .map(|id| {
                    let segment = draft
                        .tracks
                        .iter()
                        .flat_map(|track| &track.segments)
                        .find(|segment| segment.material_id.as_str() == *id)
                        .unwrap();
                    cutlass_editor::text_look(draft, segment).unwrap()
                })
                .collect()
        };
        desktop.set_text_effect("gold-glow").unwrap();
        let worn = looks(&desktop);
        assert_eq!(worn[0].glow_color, "#FFB800");
        assert_eq!(worn[1].glow_color, "#FFB800");
        assert!(worn[2].glow_color.is_empty());
        // Each caption glows with a glow of its own.
        let draft = desktop.draft().unwrap();
        let glows: std::collections::HashSet<_> = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .flat_map(|segment| &segment.extra_material_refs)
            .filter(|id| id.as_str().starts_with("glow"))
            .collect();
        assert_eq!(glows.len(), 2);
        desktop.set_bubble_look("burst-red").unwrap();
        let worn = looks(&desktop);
        for look in &worn[..2] {
            assert_eq!(
                cutlass_editor::bubble_look_of(look).map(|b| b.id),
                Some("burst-red")
            );
        }
        assert!(worn[2].bubble.is_empty());
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert!(
            looks(&desktop)
                .iter()
                .all(|look| look.glow_color.is_empty())
        );
        // With the box off, only the picked caption takes it.
        desktop.set_all_captions(false);
        desktop.set_text_effect("neon-blue").unwrap();
        let worn = looks(&desktop);
        assert_eq!(worn[0].glow_color, "#00C2FF");
        assert!(worn[1].glow_color.is_empty());
    }

    #[test]
    fn each_catalog_tile_draws_its_own_picture() {
        let temp = Temp::new();
        let desktop = subtitle_row(&temp);
        let mut seen = std::collections::HashSet::new();
        let tiles = cutlass_editor::CAPTION_PRESETS
            .iter()
            .take(3)
            .map(cutlass_editor::CatalogTile::Preset)
            .chain(
                cutlass_editor::TEXT_EFFECTS
                    .iter()
                    .take(3)
                    .map(cutlass_editor::CatalogTile::Effect),
            )
            .chain(
                cutlass_editor::BUBBLE_LOOKS
                    .iter()
                    .take(3)
                    .map(cutlass_editor::CatalogTile::Bubble),
            );
        for tile in tiles {
            let picture = desktop.tile_picture(tile).unwrap();
            let side = u32::try_from(cutlass_editor::TILE_SIDE).unwrap();
            assert_eq!((picture.width, picture.height), (side, side));
            assert!(
                picture
                    .rgba
                    .chunks(4)
                    .any(|pixel| pixel[3] > 0 && pixel[..3] != [0, 0, 0]),
                "{tile:?} draws"
            );
            assert!(seen.insert(picture.rgba), "{tile:?} draws its own");
        }
    }

    #[test]
    fn a_caption_case_keeps_each_word_time_and_is_one_step() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "subtitle");
        let before = desktop.draft().unwrap().clone();
        desktop.set_text_case(super::LetterCase::Upper).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.words.text, ["ONE", "TWO"]);
        assert_eq!(inspection.words.start_time, [0, 500]);
        assert_eq!(inspection.words.end_time, [400, 900]);
        assert_eq!(inspection.text.as_deref(), Some("ONE TWO"));
        let revision = desktop.revision();
        desktop.set_text_case(super::LetterCase::Upper).unwrap();
        assert_eq!(desktop.revision(), revision);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    #[test]
    fn a_caption_word_keeps_its_time_and_is_one_step() {
        let temp = Temp::new();
        let mut desktop = every_kind(&temp);
        pick(&mut desktop, "subtitle");
        let before = desktop.draft().unwrap().clone();
        desktop.set_caption_word(1, "  too ").unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.words.text, ["one", "too"]);
        assert_eq!(inspection.words.start_time, [0, 500]);
        assert_eq!(inspection.words.end_time, [400, 900]);
        assert_eq!(inspection.text.as_deref(), Some("one too"));
        let revision = desktop.revision();
        desktop.set_caption_word(1, "too").unwrap();
        assert_eq!(desktop.revision(), revision);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);

        // A word typed as two splits its time; joined again it is one.
        desktop.set_caption_word(1, "to far").unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.words.text, ["one", "to", "far"]);
        assert_eq!(inspection.words.end_time, [400, 660, 900]);
        desktop.join_caption_words(1).unwrap();
        assert_eq!(desktop.inspection().unwrap().words.text, ["one", "to far"]);
        desktop.toggle_caption_break(1).unwrap();
        let broken = desktop.inspection().unwrap();
        assert_eq!(broken.words.text, ["one", "\n", "to far"]);
        assert_eq!(broken.text.as_deref(), Some("one\nto far"));
        assert!(desktop.toggle_caption_break(0).is_err());
        desktop.set_caption_style("karaoke").unwrap();
        assert_eq!(desktop.inspection().unwrap().caption_style, "karaoke");
        assert!(desktop.set_caption_style("loud").is_err());
        desktop.set_caption_keyword(2, true).unwrap();
        desktop.set_caption_stagger(40).unwrap();
        let marked = desktop.inspection().unwrap();
        assert_eq!(marked.caption_keywords, [2]);
        assert_eq!(marked.caption_stagger_ms, 40);
        assert!(desktop.set_caption_keyword(9, true).is_err());
        assert!(desktop.set_caption_stagger(5_000).is_err());
        // An accent is read back as stored, refused when it is no colour,
        // and one undo takes it off.
        assert!(desktop.inspection().unwrap().caption_accent.is_empty());
        // Karaoke marks in yellow, so there is an accent to choose.
        assert_eq!(
            desktop.inspection().unwrap().caption_style_accent,
            "#FFE14A"
        );
        desktop.set_caption_accent("#FF8A3D").unwrap();
        assert_eq!(desktop.inspection().unwrap().caption_accent, "#ff8a3d");
        assert!(desktop.set_caption_accent("orange").is_err());
        assert_eq!(desktop.inspection().unwrap().caption_accent, "#ff8a3d");
        desktop.undo().unwrap();
        assert!(desktop.inspection().unwrap().caption_accent.is_empty());
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        for _ in 0..4 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.draft().unwrap(), &before);

        for (index, word) in [(1, ""), (1, "   "), (2, "three")] {
            assert!(desktop.set_caption_word(index, word).is_err());
            assert_eq!(desktop.draft().unwrap(), &before);
        }
        pick(&mut desktop, "sound");
        assert!(desktop.set_caption_word(0, "x").is_err());
        lock(&mut desktop, "c");
        pick(&mut desktop, "subtitle");
        assert_eq!(
            desktop.set_caption_word(0, "won").unwrap_err().to_string(),
            "the track is locked"
        );
    }

    #[test]
    fn a_caption_preset_styles_the_row_while_apply_to_all_is_on() {
        let temp = Temp::new();
        let mut desktop = subtitle_row(&temp);
        pick(&mut desktop, "first");
        let before = desktop.draft().unwrap().clone();
        desktop.set_caption_preset("cutlass-caption-pop").unwrap();
        assert_eq!(
            desktop.caption_preset().as_deref(),
            Some("cutlass-caption-pop")
        );
        let styles = |desktop: &Shell| -> Vec<String> {
            ["first", "second", "title"]
                .iter()
                .map(|id| {
                    let draft = desktop.draft().unwrap();
                    let text = draft
                        .materials
                        .texts
                        .iter()
                        .find(|t| t.id.as_str() == *id)
                        .unwrap();
                    text.caption_style.clone()
                })
                .collect()
        };
        assert_eq!(styles(&desktop), ["pop", "pop", ""]);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);

        desktop.set_all_captions(false);
        desktop.set_caption_preset("cutlass-caption-neon").unwrap();
        assert_eq!(styles(&desktop), ["neon", "", ""]);

        assert!(desktop.set_caption_preset("nope").is_err());
        pick(&mut desktop, "title");
        assert!(desktop.set_caption_preset("cutlass-caption-pop").is_err());
        assert_eq!(desktop.caption_preset(), None);
    }

    #[test]
    fn find_and_replace_reaches_every_caption_on_the_row_as_one_step() {
        let temp = Temp::new();
        let mut desktop = subtitle_row(&temp);
        pick(&mut desktop, "first");
        let before = desktop.draft().unwrap().clone();
        let lines = |desktop: &Shell| -> Vec<String> {
            desktop
                .caption_rows()
                .into_iter()
                .map(|row| row.text)
                .collect()
        };
        assert_eq!(desktop.replace_in_captions("O", "1").unwrap(), 2);
        assert_eq!(lines(&desktop), ["1ne", "tw1"]);
        let title = desktop
            .draft()
            .unwrap()
            .materials
            .texts
            .iter()
            .find(|t| t.id.as_str() == "title")
            .unwrap()
            .content
            .clone();
        assert_eq!(title, "hi");
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);

        let revision = desktop.revision();
        assert!(desktop.replace_in_captions("zebra", "x").is_err());
        assert!(desktop.replace_in_captions(" ", "x").is_err());
        assert!(desktop.replace_in_captions("one", "").is_err());
        assert_eq!(desktop.revision(), revision);
        pick(&mut desktop, "title");
        assert!(desktop.replace_in_captions("hi", "yo").is_err());
    }
}
