use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::clip::{Clip, UniformScale};
use crate::clip_sound::{FillChannel, Normalize, VoiceChange};
use crate::enums::{SegmentSource, TrackAttribute};
use crate::id::{MaterialId, SegmentId};
use crate::keyframe::CommonKeyframeGroup;
use crate::materials::{MaterialRef, Materials};
use crate::matte::Matte;
use crate::template_mark::TemplateMark;
use crate::time::TimeRange;

fn one() -> f64 {
    1.0
}

fn yes() -> bool {
    true
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_false(value: &bool) -> bool {
    !*value
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

/// The most frames of travel a clip's movement smears it along.
pub const MAX_MOVE_BLUR: f64 = 4.0;

fn default_scene() -> String {
    "default".to_owned()
}

/// How a text or sticker segment follows another layer. Both local drafts stored this object.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct ResponsiveLayout {
    #[serde(default)]
    pub enable: bool,
    #[serde(default)]
    pub target_follow: String,
    #[serde(default)]
    pub size_layout: i32,
    #[serde(default)]
    pub horizontal_pos_layout: i32,
    #[serde(default)]
    pub vertical_pos_layout: i32,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// `hdr_settings` on a segment. `mode` is [`crate::enums::HdrDisplayMode`].
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct HdrSettings {
    #[serde(default)]
    pub mode: i32,
    #[serde(default)]
    pub intensity: f64,
    #[serde(default)]
    pub nits: f64,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// One clip on a track, as `draft_info.json` writes it.
///
/// Video, text, audio, and the other kinds share this record. The kind is the track's
/// type plus the material `type`, not a tag on the segment. Sidecars (speed, animation,
/// canvas, beats) are ids in `extra_material_refs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct Segment {
    pub id: SegmentId,
    pub material_id: MaterialId,
    #[serde(rename = "target_timerange")]
    pub target: TimeRange,
    #[serde(default, rename = "source_timerange")]
    pub source_range: Option<TimeRange>,
    #[serde(default, rename = "render_timerange")]
    pub render: TimeRange,
    #[serde(default)]
    pub desc: String,
    #[serde(default)]
    pub state: i32,
    #[serde(default = "one")]
    pub speed: f64,
    #[serde(default)]
    pub is_loop: bool,
    #[serde(default)]
    pub is_tone_modify: bool,
    #[serde(default)]
    pub reverse: bool,
    #[serde(default)]
    pub intensifies_audio: bool,
    #[serde(default)]
    pub cartoon: bool,
    #[serde(default = "one")]
    pub volume: f64,
    #[serde(default = "one")]
    pub last_nonzero_volume: f64,
    #[serde(default, deserialize_with = "crate::serde_util::null_as_default")]
    pub clip: Clip,
    #[serde(default, deserialize_with = "crate::serde_util::null_as_default")]
    pub uniform_scale: UniformScale,
    #[serde(default)]
    pub extra_material_refs: Vec<MaterialId>,
    #[serde(default)]
    pub render_index: i32,
    #[serde(default)]
    pub keyframe_refs: Vec<String>,
    #[serde(default)]
    pub enable_lut: bool,
    #[serde(default)]
    pub enable_adjust: bool,
    #[serde(default)]
    pub enable_hsl: bool,
    #[serde(default = "yes")]
    pub visible: bool,
    #[serde(default)]
    pub group_id: String,
    #[serde(default)]
    pub enable_color_curves: bool,
    #[serde(default)]
    pub enable_hsl_curves: bool,
    #[serde(default)]
    pub track_render_index: i32,
    #[serde(default)]
    pub hdr_settings: Option<HdrSettings>,
    #[serde(default)]
    pub hdr_vivid_settings: Option<Value>,
    #[serde(default)]
    pub enable_color_wheels: bool,
    #[serde(default)]
    pub track_attribute: TrackAttribute,
    #[serde(default)]
    pub is_placeholder: bool,
    #[serde(default)]
    pub template_id: String,
    #[serde(default)]
    pub enable_smart_color_adjust: bool,
    #[serde(default = "default_scene")]
    pub template_scene: String,
    #[serde(default)]
    pub common_keyframes: Vec<CommonKeyframeGroup>,
    #[serde(default)]
    pub caption_info: Option<Value>,
    #[serde(default, deserialize_with = "crate::serde_util::null_as_default")]
    pub responsive_layout: ResponsiveLayout,
    #[serde(default)]
    pub enable_color_match_adjust: bool,
    #[serde(default)]
    pub enable_color_correct_adjust: bool,
    #[serde(default)]
    pub enable_adjust_mask: bool,
    #[serde(default)]
    pub raw_segment_id: SegmentId,
    #[serde(default)]
    pub lyric_keyframes: Option<Value>,
    #[serde(default)]
    pub enable_video_mask: bool,
    #[serde(default)]
    pub digital_human_template_group_id: String,
    #[serde(default)]
    pub color_correct_alg_result: String,
    #[serde(default)]
    pub source: SegmentSource,
    #[serde(default)]
    pub enable_mask_stroke: bool,
    #[serde(default)]
    pub enable_mask_shadow: bool,
    #[serde(default)]
    pub enable_color_adjust_pro: bool,
    #[serde(default)]
    pub segment_color_tag: String,
    /// The Blend switch is off: the clip is drawn solid and mixed normally,
    /// its opacity and blend mode kept for when it is on again. An in or
    /// out fade still plays. The app's own: the reference editor does not
    /// read it.
    #[serde(
        default,
        rename = "cutlass_blend_off",
        skip_serializing_if = "is_false"
    )]
    pub blend_off: bool,
    /// How much of the clip's own movement smears it: the frames of travel
    /// it is blurred along, 0 for none, up to [`MAX_MOVE_BLUR`]. A clip
    /// that stands still is sharp whatever this is. The app's own.
    #[serde(default, rename = "cutlass_move_blur", skip_serializing_if = "is_zero")]
    pub move_blur: f64,
    /// What the clip is in a project template: a slot, editable text, or
    /// the music. `None` on a clip that is not marked.
    #[serde(
        default,
        rename = "cutlass_template",
        skip_serializing_if = "Option::is_none"
    )]
    pub template_mark: Option<TemplateMark>,
    /// The clip whose picture decides where this one shows: its track
    /// matte. `None` draws the clip whole. The app's own.
    #[serde(
        default,
        rename = "cutlass_matte",
        skip_serializing_if = "Option::is_none"
    )]
    pub matte: Option<Matte>,
    /// The clip's round corners and border, a picture clip's only. `None`
    /// has neither. The app's own.
    #[serde(
        default,
        rename = "cutlass_edge",
        skip_serializing_if = "Option::is_none"
    )]
    pub edge: Option<crate::ClipEdge>,
    /// A compound clip drawn as a group: its clips straight onto the
    /// canvas below through its pose, not on its own canvas first, so
    /// nothing is cut at that canvas's edge and, in 3D, its clips keep
    /// their depth. Off draws it as one picture. The app's own.
    #[serde(
        default,
        rename = "cutlass_frameless",
        skip_serializing_if = "is_false"
    )]
    pub frameless: bool,
    /// The loudness the clip was normalized to and the gain that brings
    /// it there. `None` leaves its sound as recorded. The app's own.
    #[serde(
        default,
        rename = "cutlass_normalize",
        skip_serializing_if = "Option::is_none"
    )]
    pub normalize: Option<Normalize>,
    /// The side of a stereo clip that plays in both ears. `None` plays
    /// each side where it is. The app's own.
    #[serde(
        default,
        rename = "cutlass_fill_channel",
        skip_serializing_if = "Option::is_none"
    )]
    pub fill_channel: Option<FillChannel>,
    /// The voice filter or character the clip's sound is changed by.
    /// `None` is the original voice. The app's own.
    #[serde(
        default,
        rename = "cutlass_voice",
        skip_serializing_if = "Option::is_none"
    )]
    pub voice: Option<VoiceChange>,
    /// Reduce noise and Enhance voice: the clip plays a cleaned copy of
    /// its sound. `None` plays its file. The app's own.
    #[serde(
        default,
        rename = "cutlass_clean_voice",
        skip_serializing_if = "Option::is_none"
    )]
    pub clean_voice: Option<crate::CleanVoice>,
    /// The track the clip was put on, when the magnet lifted it to one it
    /// opened over that, as the clip had no room there. `None` on a clip
    /// that is where it was put. The app's own.
    #[serde(
        default,
        rename = "cutlass_lifted_from",
        skip_serializing_if = "Option::is_none"
    )]
    pub lifted_from: Option<crate::TrackId>,
    /// How a 3D model clip is lit and played. `None` is the plain look,
    /// which is never written. The app's own.
    #[serde(
        default,
        rename = "cutlass_model",
        skip_serializing_if = "crate::model_look::is_plain"
    )]
    pub model: Option<crate::ModelLook>,
    /// The angle a multi-camera clip shows, by its id in the compound's
    /// [`crate::Multicam`]. `None`, or an id it does not have, shows the
    /// first angle with a picture. The app's own.
    #[serde(
        default,
        rename = "cutlass_angle",
        deserialize_with = "crate::multicam::readable",
        skip_serializing_if = "Option::is_none"
    )]
    pub angle: Option<String>,
    /// Keys this model does not name yet. Video-only fields land here.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Segment {
    /// Whether the clip meets its source range last frame first.
    ///
    /// A video with a reversed file of its own plays that file forward.
    #[must_use]
    pub fn plays_backward(&self, materials: &Materials) -> bool {
        if !self.reverse {
            return false;
        }
        match materials.get(self.material_id.as_str()) {
            Some(MaterialRef::Video(video)) => video.reverse_path.is_empty(),
            _ => true,
        }
    }

    pub fn new(
        id: impl Into<SegmentId>,
        material_id: impl Into<MaterialId>,
        target: TimeRange,
    ) -> Self {
        Self {
            id: id.into(),
            material_id: material_id.into(),
            target,
            source_range: None,
            render: TimeRange::default(),
            desc: String::new(),
            state: 0,
            speed: 1.0,
            is_loop: false,
            is_tone_modify: false,
            reverse: false,
            intensifies_audio: false,
            cartoon: false,
            volume: 1.0,
            last_nonzero_volume: 1.0,
            clip: Clip::default(),
            uniform_scale: UniformScale::default(),
            extra_material_refs: Vec::new(),
            render_index: 0,
            keyframe_refs: Vec::new(),
            enable_lut: false,
            enable_adjust: false,
            enable_hsl: false,
            visible: true,
            group_id: String::new(),
            enable_color_curves: false,
            enable_hsl_curves: false,
            track_render_index: 0,
            hdr_settings: None,
            hdr_vivid_settings: None,
            enable_color_wheels: false,
            track_attribute: TrackAttribute::default(),
            is_placeholder: false,
            template_id: String::new(),
            enable_smart_color_adjust: false,
            template_scene: default_scene(),
            common_keyframes: Vec::new(),
            caption_info: None,
            responsive_layout: ResponsiveLayout::default(),
            enable_color_match_adjust: false,
            enable_color_correct_adjust: false,
            enable_adjust_mask: false,
            raw_segment_id: SegmentId::default(),
            lyric_keyframes: None,
            enable_video_mask: false,
            digital_human_template_group_id: String::new(),
            color_correct_alg_result: String::new(),
            source: SegmentSource::Normal,
            enable_mask_stroke: false,
            enable_mask_shadow: false,
            enable_color_adjust_pro: false,
            segment_color_tag: String::new(),
            blend_off: false,
            move_blur: 0.0,
            edge: None,
            template_mark: None,
            matte: None,
            frameless: false,
            normalize: None,
            fill_channel: None,
            voice: None,
            clean_voice: None,
            lifted_from: None,
            model: None,
            angle: None,
            rest: Map::new(),
        }
    }
}

/// `apply_type` on an effect clip that runs over one clip, named by
/// `apply_segment_id`. 0 is the main track and 2 every picture below.
pub const APPLY_ONE_CLIP: i64 = 1;

/// Cutlass's own mark for an effect clip that runs over the main row
/// alone. `apply_type` 0 already means every picture below in the drafts
/// Cutlass has written, so the main row gets a key of its own.
const MAIN_VIDEO_ONLY: &str = "cutlass_main_video_only";

/// What an effect clip runs over.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectTarget {
    /// Every picture below it: the main row, overlays, and anything else
    /// drawn under its row.
    AllVideos,
    /// The main row's clips alone, so overlays stay over it.
    MainVideo,
    /// One clip alone.
    Clip(SegmentId),
}

impl Segment {
    /// The clip an effect clip runs over alone, when it is bound to one.
    #[must_use]
    pub fn bound_clip(&self) -> Option<SegmentId> {
        if self.rest.get("apply_type").and_then(Value::as_i64) != Some(APPLY_ONE_CLIP) {
            return None;
        }
        let id = self.rest.get("apply_segment_id")?.as_str()?;
        (!id.is_empty()).then(|| SegmentId::new(id))
    }

    /// The effect clip runs over the main row's clips alone, drawn just
    /// over them and under every overlay, title and sticker.
    #[must_use]
    pub fn on_main_video(&self) -> bool {
        self.bound_clip().is_none()
            && self.rest.get(MAIN_VIDEO_ONLY).and_then(Value::as_bool) == Some(true)
    }

    /// What the effect clip runs over: every picture below it, the main
    /// row alone, or one clip.
    #[must_use]
    pub fn effect_target(&self) -> EffectTarget {
        match self.bound_clip() {
            Some(clip) => EffectTarget::Clip(clip),
            None if self.on_main_video() => EffectTarget::MainVideo,
            None => EffectTarget::AllVideos,
        }
    }

    /// Run an effect clip over the main row's clips alone.
    pub fn bind_to_main_video(&mut self) {
        self.bind_to(None);
        self.rest
            .insert(MAIN_VIDEO_ONLY.to_owned(), Value::from(true));
    }

    /// Bind an effect clip to `clip`, or with `None` let it run over every
    /// picture below it again.
    pub fn bind_to(&mut self, clip: Option<&SegmentId>) {
        self.rest.remove(MAIN_VIDEO_ONLY);
        match clip {
            Some(clip) => {
                self.rest
                    .insert("apply_type".to_owned(), Value::from(APPLY_ONE_CLIP));
                self.rest.insert(
                    "apply_segment_id".to_owned(),
                    Value::from(clip.as_str().to_owned()),
                );
            }
            None => {
                self.rest.insert("apply_type".to_owned(), Value::from(0));
                self.rest
                    .insert("apply_segment_id".to_owned(), Value::from(String::new()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_spells_the_range_timerange() {
        let segment: Segment = serde_json::from_str(
            r#"{"id":"s","material_id":"m","target_timerange":{"start":0,"duration":5000000},"source_timerange":null,"clip":null,"render_index":14000,"extra_material_refs":["a"],"template_scene":"default","source":"segmentsourcenormal"}"#,
        )
        .unwrap();
        assert_eq!(segment.target, TimeRange::new(0, 5_000_000));
        assert!(segment.source_range.is_none());
        assert_eq!(segment.clip, Clip::default());
        assert_eq!(segment.render_index, 14_000);
        assert_eq!(segment.extra_material_refs, vec![MaterialId::new("a")]);
        assert_eq!(segment.speed, 1.0);
        let json = serde_json::to_value(&segment).unwrap();
        assert!(json.get("target_timerange").is_some());
        assert!(json.get("target_time_range").is_none());
    }

    #[test]
    fn a_move_blur_is_written_only_when_set_and_reads_back() {
        let mut segment = Segment::new("s", "m", TimeRange::new(0, 1));
        let bare = serde_json::to_value(&segment).unwrap();
        assert!(bare.get("cutlass_move_blur").is_none());
        segment.move_blur = 1.5;
        let stored = serde_json::to_value(&segment).unwrap();
        assert_eq!(stored["cutlass_move_blur"], 1.5);
        let read: Segment = serde_json::from_value(stored).unwrap();
        assert_eq!(read.move_blur, 1.5);
        assert!(read.rest.get("cutlass_move_blur").is_none());
    }

    #[test]
    fn a_template_mark_is_written_only_when_set_and_reads_back() {
        let mut segment = Segment::new("s", "m", TimeRange::new(0, 1));
        let bare = serde_json::to_value(&segment).unwrap();
        assert!(bare.get("cutlass_template").is_none());
        segment.template_mark = Some(TemplateMark::slot(crate::SlotTakes::Photo));
        let stored = serde_json::to_value(&segment).unwrap();
        assert_eq!(stored["cutlass_template"]["role"], "slot");
        assert_eq!(stored["cutlass_template"]["takes"], "photo");
        let read: Segment = serde_json::from_value(stored).unwrap();
        assert_eq!(read.template_mark, segment.template_mark);
        assert!(read.rest.get("cutlass_template").is_none());
    }

    #[test]
    fn a_frameless_compound_is_written_only_when_set_and_reads_back() {
        let mut segment = Segment::new("s", "m", TimeRange::new(0, 1));
        let bare = serde_json::to_value(&segment).unwrap();
        assert!(bare.get("cutlass_frameless").is_none());
        segment.frameless = true;
        let stored = serde_json::to_value(&segment).unwrap();
        assert_eq!(stored["cutlass_frameless"], true);
        let read: Segment = serde_json::from_value(stored).unwrap();
        assert!(read.frameless);
        assert!(read.rest.get("cutlass_frameless").is_none());
    }

    #[test]
    fn responsive_layout_keeps_unnamed_keys() {
        let layout: ResponsiveLayout = serde_json::from_str(r#"{"future_layout":1}"#).unwrap();
        assert_eq!(serde_json::to_value(layout).unwrap()["future_layout"], 1);
    }

    #[test]
    fn an_effect_runs_over_the_main_video_until_bound_again() {
        let mut effect = Segment::new("fx", "m", TimeRange::new(0, 1));
        assert_eq!(effect.effect_target(), EffectTarget::AllVideos);
        effect.bind_to_main_video();
        assert!(effect.on_main_video());
        assert_eq!(effect.effect_target(), EffectTarget::MainVideo);
        effect.bind_to(Some(&SegmentId::new("clip")));
        assert_eq!(
            effect.effect_target(),
            EffectTarget::Clip(SegmentId::new("clip"))
        );
        effect.bind_to_main_video();
        assert_eq!(effect.bound_clip(), None);
        effect.bind_to(None);
        assert_eq!(effect.effect_target(), EffectTarget::AllVideos);
    }

    #[test]
    fn an_effect_binds_to_one_clip_and_back() {
        let mut effect = Segment::new("fx", "m", TimeRange::new(0, 1));
        assert_eq!(effect.bound_clip(), None);
        effect.bind_to(Some(&SegmentId::new("clip")));
        assert_eq!(effect.bound_clip(), Some(SegmentId::new("clip")));
        let read: Segment = serde_json::from_value(serde_json::to_value(&effect).unwrap()).unwrap();
        assert_eq!(read.bound_clip(), Some(SegmentId::new("clip")));
        effect.bind_to(None);
        assert_eq!(effect.bound_clip(), None);
    }
}
