use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::id::MaterialId;

mod adjust;
mod audio;
mod beat;
mod camera;
mod caption;
mod color;
mod draft;
mod effect;
mod mark;
mod rich;
mod shape;
mod speed;
mod text;
mod transition;
mod video;
mod words;

pub use adjust::{MaterialHsl, MaterialPictureAdjust};
pub use audio::{MaterialAudio, MaterialAudioFade};
pub use beat::{
    BEAT_NEAR, VisibleBeat, beat_timeline_time, beats_to_mark, new_beats, segment_beats,
    set_user_beats, source_time_at, track_holds_beats, user_beats, visible_beats,
};
pub use camera::{
    CAMERA_FRAME_MM, CAMERA_LENS_MM, CAMERA_TYPE, MOST_BLADES, MaterialCamera, blades_read,
    field_of_view, lens_for_view,
};
pub use caption::{CaptionTemplateInfo, Kept, SubtitleKeywords, TextRange, keywords_in_ranges};
pub use color::{CanvasPattern, MaterialCanvas, MaterialColorConfig};
pub use draft::{COMBINATION_KIND, MaterialDraft};
pub use effect::{
    BloomParams, MAX_GLOW_LEAN, MAX_GLOW_RANGE, MaterialAnimations, MaterialEffect,
    MaterialPluginEffect, MaterialVideoEffect, StickerAnimation, segment_bloom,
};
pub use mark::{
    TimeMarkItem, VisibleMark, clip_mark_time, new_time_mark, referenced_time_marks,
    segment_time_mark, set_time_mark_items, time_mark_items, visible_marks,
};
pub use rich::{
    PatternChange, RichFill, RichFont, RichPaint, RichPattern, RichShadow, RichSolid, RichStroke,
    RichStyle, RichText,
};
pub use shape::{
    GradientStop, MAX_GRADIENT_STOPS, MaterialShape, SHAPE_ARROW, SHAPE_CONTOUR, SHAPE_FILL,
    SHAPE_GLASS, SHAPE_LINE, SHAPE_LINE_WIDTH, SHAPE_PEN, SHAPE_SHADOW, SHAPE_SIZE,
    SHAPE_STROKE_WIDTH, ShapeGlass, ShapeGlow, ShapeGradient, ShapeKind, ShapePoint, ShapeTrim,
    StrokeCap, StrokeJoin,
};
pub use speed::{
    ConstantSpeedError, CurveSpeed, MOST_CURVE_POINTS, MaterialSpeed, SpeedPoint, SpeedPreset,
    constant_target_duration, curve_mean_speed, curve_source_share, curve_speed_at,
    curve_speed_factor, curve_target_duration, eased_curve, factor_target_duration,
    segment_speed_curve, split_curve,
};
pub use text::{
    Bubble, CAPTION_STYLE_KEYS, CARET_WIDTH, MAX_CARET_BLINK, MAX_CARET_WIDTH, MAX_CURVE,
    MAX_CURVE_RADIUS, MAX_FONT_AXES, MAX_FONT_FEATURES, MAX_SLANT, MAX_TEXT_GRADIENT_STOPS,
    MAX_TYPING_RATE, MaterialText, TEXT_BOLD_WIDTH, TEXT_ITALIC_DEGREE, TextCaret, TextGradient,
    TextTyping, read_font_axes, read_font_features, write_font_axes, write_font_features,
};
pub use transition::{MaterialTransition, blend_extents, blend_window};
pub use video::{
    Algorithm, Crop, FreezeInfo, MaterialVideo, MotionBlur, Reframe, Relight, VideoAlgorithm,
    VideoStable,
};
pub use words::WordColumns;

/// A material this model does not name field by field. `id` and `type` are lifted out.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct RawMaterial {
    #[serde(default)]
    pub id: MaterialId,
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(flatten, default)]
    pub fields: Map<String, Value>,
}

/// Every pool written under `materials`. Empty pools are still present in the file.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Materials {
    #[serde(default)]
    pub videos: Vec<MaterialVideo>,
    #[serde(default)]
    pub audios: Vec<MaterialAudio>,
    #[serde(default)]
    pub texts: Vec<MaterialText>,
    #[serde(default)]
    pub speeds: Vec<MaterialSpeed>,
    #[serde(default)]
    pub audio_fades: Vec<MaterialAudioFade>,
    #[serde(default)]
    pub transitions: Vec<MaterialTransition>,
    #[serde(default)]
    pub material_animations: Vec<MaterialAnimations>,
    #[serde(default)]
    pub canvases: Vec<MaterialCanvas>,
    #[serde(default)]
    pub drafts: Vec<MaterialDraft>,
    #[serde(default)]
    pub plugin_effects: Vec<MaterialPluginEffect>,
    #[serde(default)]
    pub flowers: Vec<RawMaterial>,
    #[serde(default)]
    pub tail_leaders: Vec<RawMaterial>,
    #[serde(default)]
    pub images: Vec<RawMaterial>,
    #[serde(default)]
    pub effects: Vec<MaterialEffect>,
    #[serde(default)]
    pub stickers: Vec<RawMaterial>,
    #[serde(default)]
    pub audio_effects: Vec<RawMaterial>,
    #[serde(default)]
    pub beats: Vec<RawMaterial>,
    #[serde(default)]
    pub placeholders: Vec<RawMaterial>,
    #[serde(default)]
    pub placeholder_infos: Vec<RawMaterial>,
    #[serde(default)]
    pub common_mask: Vec<RawMaterial>,
    #[serde(default)]
    pub chromas: Vec<RawMaterial>,
    #[serde(default)]
    pub text_templates: Vec<RawMaterial>,
    #[serde(default)]
    pub realtime_denoises: Vec<RawMaterial>,
    #[serde(default)]
    pub audio_pannings: Vec<RawMaterial>,
    #[serde(default)]
    pub audio_pitch_shifts: Vec<RawMaterial>,
    #[serde(default)]
    pub video_trackings: Vec<RawMaterial>,
    /// Camera tracking records, one per clip whose picture holds a subject
    /// still ([`crate::LOCK_OBJECT`]).
    #[serde(default)]
    pub lock_objects: Vec<RawMaterial>,
    #[serde(default)]
    pub hsl: Vec<MaterialHsl>,
    #[serde(default)]
    pub color_curves: Vec<RawMaterial>,
    #[serde(default)]
    pub hsl_curves: Vec<RawMaterial>,
    #[serde(default)]
    pub primary_color_wheels: Vec<RawMaterial>,
    #[serde(default)]
    pub log_color_wheels: Vec<RawMaterial>,
    #[serde(default)]
    pub video_effects: Vec<MaterialVideoEffect>,
    #[serde(default)]
    pub ai_text_effects: Vec<RawMaterial>,
    #[serde(default)]
    pub ai_generate_holders: Vec<RawMaterial>,
    #[serde(default)]
    pub audio_balances: Vec<RawMaterial>,
    #[serde(default)]
    pub handwrites: Vec<RawMaterial>,
    #[serde(default)]
    pub manual_deformations: Vec<RawMaterial>,
    #[serde(default)]
    pub manual_beautys: Vec<RawMaterial>,
    #[serde(default)]
    pub sound_channel_mappings: Vec<RawMaterial>,
    #[serde(default)]
    pub green_screens: Vec<RawMaterial>,
    #[serde(default)]
    pub shapes: Vec<MaterialShape>,
    #[serde(default)]
    pub material_colors: Vec<MaterialColorConfig>,
    #[serde(default)]
    pub digital_humans: Vec<RawMaterial>,
    #[serde(default)]
    pub digital_human_model_dressing: Vec<RawMaterial>,
    #[serde(default)]
    pub smart_crops: Vec<RawMaterial>,
    #[serde(default)]
    pub ai_translates: Vec<RawMaterial>,
    #[serde(default)]
    pub audio_track_indexes: Vec<RawMaterial>,
    #[serde(default)]
    pub loudnesses: Vec<RawMaterial>,
    #[serde(default)]
    pub vocal_beautifys: Vec<RawMaterial>,
    #[serde(default)]
    pub vocal_separations: Vec<RawMaterial>,
    #[serde(default)]
    pub smart_relights: Vec<RawMaterial>,
    #[serde(default)]
    pub time_marks: Vec<RawMaterial>,
    #[serde(default)]
    pub multi_language_refs: Vec<RawMaterial>,
    #[serde(default)]
    pub video_shadows: Vec<RawMaterial>,
    #[serde(default)]
    pub video_strokes: Vec<RawMaterial>,
    #[serde(default)]
    pub video_radius: Vec<RawMaterial>,
    /// Camera clips' settings, a pool of this editor's own; not written
    /// when there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cameras: Vec<MaterialCamera>,
    /// Pool names this build has not listed.
    #[serde(flatten, default)]
    pub extra_pools: Map<String, Value>,
}

/// A material found by id, in this draft only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaterialRef<'a> {
    Video(&'a MaterialVideo),
    Audio(&'a MaterialAudio),
    Text(&'a MaterialText),
    Speed(&'a MaterialSpeed),
    Fade(&'a MaterialAudioFade),
    Transition(&'a MaterialTransition),
    Animations(&'a MaterialAnimations),
    Canvas(&'a MaterialCanvas),
    Draft(&'a MaterialDraft),
    Plugin(&'a MaterialPluginEffect),
    Effect(&'a MaterialEffect),
    Hsl(&'a MaterialHsl),
    VideoEffect(&'a MaterialVideoEffect),
    Shape(&'a MaterialShape),
    Color(&'a MaterialColorConfig),
    Camera(&'a MaterialCamera),
    Other(&'a RawMaterial),
    /// An item in a pool this model does not list.
    Extra(&'a Value),
}

/// Calls `$then!` with every typed pool field and how `get` wraps its items.
macro_rules! each_pool {
    ($then:ident) => {
        $then!(
                videos, MaterialRef::Video;
                audios, MaterialRef::Audio;
                texts, MaterialRef::Text;
                speeds, MaterialRef::Speed;
                audio_fades, MaterialRef::Fade;
                transitions, MaterialRef::Transition;
                material_animations, MaterialRef::Animations;
                canvases, MaterialRef::Canvas;
                drafts, MaterialRef::Draft;
                plugin_effects, MaterialRef::Plugin;
                flowers, MaterialRef::Other;
                tail_leaders, MaterialRef::Other;
                images, MaterialRef::Other;
                effects, MaterialRef::Effect;
                stickers, MaterialRef::Other;
                audio_effects, MaterialRef::Other;
                beats, MaterialRef::Other;
                placeholders, MaterialRef::Other;
                placeholder_infos, MaterialRef::Other;
                common_mask, MaterialRef::Other;
                chromas, MaterialRef::Other;
                text_templates, MaterialRef::Other;
                realtime_denoises, MaterialRef::Other;
                audio_pannings, MaterialRef::Other;
                audio_pitch_shifts, MaterialRef::Other;
                video_trackings, MaterialRef::Other;
                lock_objects, MaterialRef::Other;
                hsl, MaterialRef::Hsl;
                color_curves, MaterialRef::Other;
                hsl_curves, MaterialRef::Other;
                primary_color_wheels, MaterialRef::Other;
                log_color_wheels, MaterialRef::Other;
                video_effects, MaterialRef::VideoEffect;
                ai_text_effects, MaterialRef::Other;
                ai_generate_holders, MaterialRef::Other;
                audio_balances, MaterialRef::Other;
                handwrites, MaterialRef::Other;
                manual_deformations, MaterialRef::Other;
                manual_beautys, MaterialRef::Other;
                sound_channel_mappings, MaterialRef::Other;
                green_screens, MaterialRef::Other;
                shapes, MaterialRef::Shape;
                material_colors, MaterialRef::Color;
                digital_humans, MaterialRef::Other;
                digital_human_model_dressing, MaterialRef::Other;
                smart_crops, MaterialRef::Other;
                ai_translates, MaterialRef::Other;
                audio_track_indexes, MaterialRef::Other;
                loudnesses, MaterialRef::Other;
                vocal_beautifys, MaterialRef::Other;
                vocal_separations, MaterialRef::Other;
                smart_relights, MaterialRef::Other;
                time_marks, MaterialRef::Other;
                multi_language_refs, MaterialRef::Other;
                video_shadows, MaterialRef::Other;
                video_strokes, MaterialRef::Other;
                video_radius, MaterialRef::Other;
                cameras, MaterialRef::Camera
        )
    };
}

impl Materials {
    /// The material with this id, searching this draft's pools. Child drafts are separate.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<MaterialRef<'_>> {
        if id.is_empty() {
            return None;
        }
        macro_rules! take {
            ($($field:ident, $wrap:path);* $(;)?) => {
                $(
                    if let Some(item) = self.$field.iter().find(|item| item.id.as_str() == id) {
                        return Some($wrap(item));
                    }
                )*
            };
        }
        each_pool!(take);
        for pool in self.extra_pools.values() {
            let Some(items) = pool.as_array() else {
                continue;
            };
            for item in items {
                if item.get("id").and_then(Value::as_str) == Some(id) {
                    return Some(MaterialRef::Extra(item));
                }
            }
        }
        None
    }

    /// What [`Self::get`] finds for every id there is, for a reader that
    /// asks for many: a lookup at a time goes through every material.
    #[must_use]
    pub fn by_id(&self) -> HashMap<&str, MaterialRef<'_>> {
        let mut found = HashMap::new();
        macro_rules! take {
            ($($field:ident, $wrap:path);* $(;)?) => {
                $(
                    for item in &self.$field {
                        found.entry(item.id.as_str()).or_insert($wrap(item));
                    }
                )*
            };
        }
        each_pool!(take);
        for pool in self.extra_pools.values() {
            for item in pool.as_array().into_iter().flatten() {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    found.entry(id).or_insert(MaterialRef::Extra(item));
                }
            }
        }
        found.remove("");
        found
    }

    /// Whether the videos `a` and `b` show the same file: the same id, or
    /// one a clip's own copy of the other.
    #[must_use]
    pub fn same_video(&self, a: &str, b: &str) -> bool {
        if a == b {
            return true;
        }
        let path = |id: &str| {
            self.videos
                .iter()
                .find(|video| video.id.as_str() == id)
                .map(|video| video.path.as_str())
                .filter(|path| !path.is_empty())
        };
        path(a).is_some_and(|left| path(b) == Some(left))
    }

    /// Keep only the materials whose id `keep` answers true for.
    pub fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        macro_rules! keep_in {
            ($($field:ident, $wrap:path);* $(;)?) => {
                $(
                    self.$field.retain(|item| keep(item.id.as_str()));
                )*
            };
        }
        each_pool!(keep_in);
        for pool in self.extra_pools.values_mut() {
            if let Some(items) = pool.as_array_mut() {
                items.retain(|item| item.get("id").and_then(Value::as_str).is_none_or(&keep));
            }
        }
    }

    /// The material `id` alone, in its pool, without copying the others.
    /// Every pool is empty when there is none.
    #[must_use]
    pub fn only(&self, id: &str) -> Self {
        let mut one = Self::default();
        macro_rules! copy_to {
            ($($field:ident, $wrap:path);* $(;)?) => {
                $(
                    let found = self.$field.iter().filter(|item| item.id.as_str() == id);
                    one.$field.extend(found.cloned());
                )*
            };
        }
        each_pool!(copy_to);
        for (name, pool) in &self.extra_pools {
            let found = pool.as_array().map(|items| {
                let named = |item: &&Value| item.get("id").and_then(Value::as_str) == Some(id);
                items.iter().filter(named).cloned().collect::<Vec<_>>()
            });
            if let Some(items) = found.filter(|items| !items.is_empty()) {
                one.extra_pools.insert(name.clone(), Value::Array(items));
            }
        }
        one
    }

    /// Move every material of `other` into these pools, after the ones here.
    pub fn absorb(&mut self, other: Materials) {
        let mut other = other;
        macro_rules! move_in {
            ($($field:ident, $wrap:path);* $(;)?) => {
                $(
                    self.$field.append(&mut other.$field);
                )*
            };
        }
        each_pool!(move_in);
        for (name, pool) in other.extra_pools {
            let Value::Array(mut items) = pool else {
                continue;
            };
            match self
                .extra_pools
                .get_mut(&name)
                .and_then(Value::as_array_mut)
            {
                Some(here) => here.append(&mut items),
                None => {
                    self.extra_pools.insert(name, Value::Array(items));
                }
            }
        }
    }

    /// Take the material `id` out of whichever pool holds it. Whether one did.
    pub fn remove(&mut self, id: &str) -> bool {
        if id.is_empty() {
            return false;
        }
        macro_rules! drop_from {
            ($($field:ident, $wrap:path);* $(;)?) => {
                $(
                    if let Some(index) = self.$field.iter().position(|item| item.id.as_str() == id) {
                        self.$field.remove(index);
                        return true;
                    }
                )*
            };
        }
        each_pool!(drop_from);
        for pool in self.extra_pools.values_mut() {
            let Some(items) = pool.as_array_mut() else {
                continue;
            };
            if let Some(index) = items
                .iter()
                .position(|item| item.get("id").and_then(Value::as_str) == Some(id))
            {
                items.remove(index);
                return true;
            }
        }
        false
    }

    /// Add a copy of the material `id` under `new_id`, in the same pool.
    /// Returns `false` when there is no material `id`, or `new_id` is
    /// empty or taken.
    pub fn copy_as(&mut self, id: &str, new_id: &MaterialId) -> bool {
        if id.is_empty() || new_id.is_empty() || self.get(new_id.as_str()).is_some() {
            return false;
        }
        macro_rules! copy {
            ($($field:ident, $wrap:path);* $(;)?) => {
                $(
                    if let Some(item) = self.$field.iter().find(|item| item.id.as_str() == id) {
                        let mut item = item.clone();
                        item.id = new_id.clone();
                        self.$field.push(item);
                        return true;
                    }
                )*
            };
        }
        each_pool!(copy);
        for pool in self.extra_pools.values_mut() {
            let Some(items) = pool.as_array_mut() else {
                continue;
            };
            if let Some(item) = items
                .iter()
                .find(|item| item.get("id").and_then(Value::as_str) == Some(id))
            {
                let mut item = item.clone();
                if let Some(fields) = item.as_object_mut() {
                    fields.insert("id".to_owned(), Value::String(new_id.as_str().to_owned()));
                }
                items.push(item);
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_lands_in_its_pool_under_the_new_id_and_a_taken_id_is_refused() {
        let mut materials: Materials = serde_json::from_str(
            r#"{"audio_fades":[{"id":"f","fade_in_duration":5}],"future_pool":[{"id":"z","n":1}]}"#,
        )
        .unwrap();
        assert!(materials.copy_as("f", &"g".into()));
        assert!(
            matches!(materials.get("g"), Some(MaterialRef::Fade(fade)) if fade.fade_in_duration.0 == 5)
        );
        assert!(materials.copy_as("z", &"y".into()));
        assert!(matches!(materials.get("y"), Some(MaterialRef::Extra(item)) if item["n"] == 1));
        assert!(!materials.copy_as("f", &"y".into()));
        assert!(!materials.copy_as("missing", &"w".into()));
        assert!(!materials.copy_as("f", &"".into()));
    }

    #[test]
    fn one_material_is_copied_out_alone_with_its_pool() {
        let materials: Materials = serde_json::from_str(
            r#"{"speeds":[{"id":"s","speed":2.0},{"id":"t"}],"chromas":[{"id":"c","n":3}],"future_pool":[{"id":"z","n":1},{"id":"y"},{"n":2}],"future_word":"x"}"#,
        )
        .unwrap();
        let one = materials.only("s");
        assert_eq!(one.speeds, [materials.speeds[0].clone()]);
        assert!(one.chromas.is_empty() && one.extra_pools.is_empty());
        assert_eq!(materials.only("c").chromas[0].fields["n"], 3);
        assert_eq!(
            materials.only("z").extra_pools["future_pool"],
            serde_json::json!([{ "id": "z", "n": 1 }])
        );
        assert_eq!(materials.only("gone"), Materials::default());
    }

    #[test]
    fn every_material_by_id_is_the_one_a_lookup_finds() {
        let materials: Materials = serde_json::from_str(
            r#"{"videos":[{"id":"v"},{"id":""}],"texts":[{"id":"t","content":"first"},{"id":"t","content":"second"},{"id":"v"}],"stickers":[{"id":"s"}],"future_pool":[{"id":"z","n":1},{"id":"t"},{"n":2}],"odd_pool":5}"#,
        )
        .unwrap();
        let by_id = materials.by_id();
        assert_eq!(by_id.len(), 4);
        for id in ["v", "t", "s", "z", "", "none"] {
            assert_eq!(by_id.get(id).copied(), materials.get(id), "{id:?}");
        }
        assert!(matches!(by_id["t"], MaterialRef::Text(text) if text.content == "first"));
    }

    #[test]
    fn lookup_finds_typed_pools_and_keeps_unnamed_keys() {
        let materials: Materials = serde_json::from_str(
            r#"{"texts":[{"id":"t","type":"text","content":"hi","autoAdaptCanvasEnabled":true}],"speeds":[{"id":"s","type":"speed","mode":0,"speed":1.0}],"shapes":[{"id":"sh","roundness":[0.2]}],"effects":[{"id":"ef","value":0.2}],"material_colors":[{"id":"co","solid_color":"white"}],"hsl":[{"id":"h","hue":12}],"video_effects":[{"id":"ve","name":"glow"}]}"#,
        )
        .unwrap();
        assert!(matches!(
            materials.get("t"),
            Some(MaterialRef::Text(text))
                if text.content == "hi" && text.rest["autoAdaptCanvasEnabled"] == true
        ));
        assert!(matches!(materials.get("s"), Some(MaterialRef::Speed(_))));
        assert!(matches!(
            materials.get("sh"),
            Some(MaterialRef::Shape(shape)) if shape.roundness == vec![0.2]
        ));
        assert!(matches!(
            materials.get("ef"),
            Some(MaterialRef::Effect(effect)) if effect.value == Some(0.2)
        ));
        assert!(matches!(materials.get("co"), Some(MaterialRef::Color(_))));
        assert!(matches!(materials.get("h"), Some(MaterialRef::Hsl(_))));
        assert!(matches!(
            materials.get("ve"),
            Some(MaterialRef::VideoEffect(_))
        ));
        assert!(materials.get("").is_none());
    }

    #[test]
    fn lookup_does_not_descend_into_a_child_draft() {
        let materials: Materials = serde_json::from_str(
            r#"{"drafts":[{"id":"nest","draft":{"id":"child","version":1,"materials":{"texts":[{"id":"inner","content":"x"}]}}}]}"#,
        )
        .unwrap();
        assert!(materials.get("inner").is_none());
        assert!(matches!(materials.get("nest"), Some(MaterialRef::Draft(_))));
    }
}
