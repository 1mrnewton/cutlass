//! The draft: tracks, segments, materials, and microseconds.
//!
//! A draft is one document. Time is a signed count of microseconds.
//! Frame rate is a numerator and a denominator. Tracks hold segments.
//! A segment does not own its media: `material_id` and `extra_material_refs`
//! point into [`Materials`].
//!
//! On a video or mixed track, flag 0 is the main track. Any other flag is a
//! sub-video track. Track attribute is a bit field: mute, hide, lock, solo,
//! and muted by solo.

#![forbid(unsafe_code)]

pub mod animation;
mod bin;
mod camera;
mod camera_preset;
mod clean_voice;
mod clip;
mod clip_edge;
mod clip_sound;
mod compound_file;
mod draft;
mod enums;
pub mod graphs;
mod group;
mod id;
mod keyframe;
mod linkage;
mod materials;
mod matte;
mod meta;
mod model_look;
mod multicam;
mod paint;
mod protocol;
mod relationship;
mod search;
mod segment;
mod serde_util;
mod shape_keys;
mod template_mark;
mod text_box;
mod text_keys;
mod time;
mod track;
mod tracking;
mod typing;

pub use animation::{
    ANIMATION_PRESETS, AnimationPreset, Letter, LetterMotion, LetterPose, LetterStep, LoopMotion,
    Motion, animated_at, animation_preset, in_space, letters_at, segment_animations, streak_at,
};
pub use bin::{BinFolder, BinLink, BinPath, VirtualStore};
pub use camera::{
    CAMERA_BLUR_KEY, CAMERA_FOCUS_KEY, CAMERA_LENS_KEY, CameraAt, CameraFocus, LENT_CAMERA_ROW,
    blades_at, camera_at, camera_clip_at, camera_of, camera_pose, focus_at, focus_of, lend_camera,
    orbited,
};
pub use camera_preset::{
    CAMERA_PRESETS, CAMERA_REACH, CameraMotion, CameraMove, CameraPreset, camera_preset,
};
pub use clean_voice::CleanVoice;
pub use clip::{Clip, Flip, OWN_LENS, Point, Space, UniformScale};
pub use clip_edge::{
    CLIP_EDGE_KEYS, ClipEdge, ClipEdgeKey, ClipEdgeLook, MAX_CLIP_BORDER, MAX_CLIP_CORNERS,
    clip_edge_at, edge_color,
};
pub use clip_sound::{FillChannel, Normalize, VoiceChange};
pub use compound_file::{compounds_from_file, compounds_to_file};
pub use draft::{COVER_FILE, CanvasConfig, Cover, Draft, DraftConfig, Mastering, THUMBNAIL_FILE};
pub use enums::{
    AnimType, ApplyType, CanvasRatio, CropRatio, HdrDisplayMode, HdrType, KeyframeCurve,
    RenderIndexMode, SegmentSource, SpeedMode, TrackAttribute, TrackFlag, TrackType,
};
pub use graphs::{GRAPH_PRESETS, GraphPreset, HOLD};
pub use group::GroupPose;
pub use id::{DraftId, MaterialId, SegmentId, TrackId};
pub use keyframe::{
    ADJUST_KEYS, ALPHA_KEY, BEND_KEY, BEND_KEYS, CANVAS_COLOR_KEYS, CHROMA_SHADOW_KEYS,
    CHROMA_STRENGTH_KEYS, CommonKeyframe, CommonKeyframeGroup, EFFECT_CONTROL_PREFIX,
    FILTER_STRENGTH_KEYS, GraphPoint, HSL_KEYS, KeyframeGraph, LUT_STRENGTH_KEYS,
    MASK_FEATHER_KEYS, MASK_KEY_MARK, MASK_KEYS, MASK_PEN_KEY, MASK_POSITION_KEYS,
    MASK_ROTATION_KEYS, MASK_ROUND_KEYS, MASK_SIZE_KEYS, MOTION_BLUR_BLEND_KEYS,
    MOTION_BLUR_LENGTH_KEYS, OPACITY_KEYS, POSE_KEYS, POSITION_KEYS, POSITION_Z_KEY,
    RELIGHT_ANGLE_KEYS, RELIGHT_COLOR_KEYS, RELIGHT_STRENGTH_KEYS, ROTATION_KEYS, ROTATION_X_KEY,
    ROTATION_Y_KEY, SCALE_KEYS, SKIN_KEYS, SPACE_KEYS, TEXT_COLOR_KEYS, VOLUME_KEY, WAVE_KEY,
    WAVE_PHASE_KEY, WHEEL_KEYS, add_keys, add_keys_where, clip_at, editable_graph,
    effect_control_id, effect_control_key, graph_ease, has_keys, hex_color_at, is_keyable,
    is_pose_key, is_unit_colour_key, key_offsets, key_offsets_where, mask_key, mask_key_parts,
    motion_blur_at, put_key, put_values, relight_at, remove_keys, remove_keys_where, sample,
    sample_nth, shift_keys, text_color_at,
};
pub use linkage::{KindSwitches, LinkageSettings, linkage_from_biz};
pub use materials::{
    Algorithm, BEAT_NEAR, BloomParams, Bubble, CAMERA_FRAME_MM, CAMERA_LENS_MM, CAMERA_TYPE,
    CAPTION_STYLE_KEYS, CARET_WIDTH, COMBINATION_KIND, CanvasPattern, CaptionTemplateInfo,
    ConstantSpeedError, Crop, CurveSpeed, FreezeInfo, GradientStop, Kept, MAX_CARET_BLINK,
    MAX_CARET_WIDTH, MAX_CURVE, MAX_CURVE_RADIUS, MAX_FONT_AXES, MAX_FONT_FEATURES, MAX_GLOW_LEAN,
    MAX_GLOW_RANGE, MAX_GRADIENT_STOPS, MAX_SLANT, MAX_TEXT_GRADIENT_STOPS, MAX_TYPING_RATE,
    MOST_BLADES, MOST_CURVE_POINTS, MaterialAnimations, MaterialAudio, MaterialAudioFade,
    MaterialCamera, MaterialCanvas, MaterialColorConfig, MaterialDraft, MaterialEffect,
    MaterialHsl, MaterialPictureAdjust, MaterialPluginEffect, MaterialRef, MaterialShape,
    MaterialSpeed, MaterialText, MaterialTransition, MaterialVideo, MaterialVideoEffect, Materials,
    MotionBlur, PatternChange, RawMaterial, Reframe, Relight, RichFill, RichFont, RichPaint,
    RichPattern, RichShadow, RichSolid, RichStroke, RichStyle, RichText, SHAPE_ARROW,
    SHAPE_CONTOUR, SHAPE_FILL, SHAPE_GLASS, SHAPE_LINE, SHAPE_LINE_WIDTH, SHAPE_PEN, SHAPE_SHADOW,
    SHAPE_SIZE, SHAPE_STROKE_WIDTH, ShapeGlass, ShapeGlow, ShapeGradient, ShapeKind, ShapePoint,
    ShapeTrim, SpeedPoint, SpeedPreset, StickerAnimation, StrokeCap, StrokeJoin, SubtitleKeywords,
    TEXT_BOLD_WIDTH, TEXT_ITALIC_DEGREE, TextCaret, TextGradient, TextRange, TextTyping,
    TimeMarkItem, VideoAlgorithm, VideoStable, VisibleBeat, VisibleMark, WordColumns,
    beat_timeline_time, beats_to_mark, blades_read, blend_extents, blend_window, clip_mark_time,
    constant_target_duration, curve_mean_speed, curve_source_share, curve_speed_at,
    curve_speed_factor, curve_target_duration, eased_curve, factor_target_duration, field_of_view,
    keywords_in_ranges, lens_for_view, new_beats, new_time_mark, read_font_axes,
    read_font_features, referenced_time_marks, segment_beats, segment_bloom, segment_speed_curve,
    segment_time_mark, set_time_mark_items, set_user_beats, source_time_at, split_curve,
    time_mark_items, track_holds_beats, user_beats, visible_beats, visible_marks, write_font_axes,
    write_font_features,
};
pub use matte::{Matte, MatteMode, drop_mattes_from, is_matte_source, matte_of, matte_sources};
pub use meta::MetaType;
pub use model_look::{
    MAX_MODEL_LIGHT_ANGLE, MAX_MODEL_LIGHT_HEIGHT, MODEL_LIGHTS, ModelAnimation, ModelLightPreset,
    ModelLook,
};
pub use multicam::{Angle, AngleRow, Multicam, PlayedRows, played_inside};
pub use paint::{DepthCard, PLANE_SLACK, PaintLayers, PaintOrder, is_free_picture, paint_order};
pub use protocol::{Protocol, ProtocolError};
pub use relationship::{LinkPair, Relationship};
pub use search::{Rank, Search, Words};
pub use segment::{
    APPLY_ONE_CLIP, EffectTarget, HdrSettings, MAX_MOVE_BLUR, ResponsiveLayout, Segment,
};
pub use shape_keys::{
    MAX_SHAPE_FROST, MAX_SHAPE_SHADOW_DISTANCE, MAX_SHAPE_SIZE, MAX_SHAPE_SOFTNESS,
    MAX_SHAPE_STROKE, SHAPE_FILL_COLOR_KEYS, SHAPE_STYLE_KEYS, ShapeStyleKey, shape_style_at,
};
pub use template_mark::{
    Medium, SlotFit, SlotTakes, TemplateMark, TemplateRules, TemplateSlot, template_clip,
    template_group_mates, template_length, template_material, template_music, template_places,
    template_segment, template_slots, template_texts, template_unfilled,
};
pub use text_box::{TextBox, TextInk, text_box, text_fit};
pub use text_keys::{
    GLOW_RANGE_KEYS, GLOW_STRENGTH_KEYS, MAX_TEXT_SIZE, TEXT_STYLE_KEYS, TextStyleKey, glow_at,
    glow_keyed, text_style_at,
};
pub use time::{FrameError, FrameRate, Micros, RangeError, TimeRange, TimecodeLabel};
pub use track::{ClipStarts, Track};
pub use tracking::{
    FollowWith, LOCK_OBJECT, LockWith, TrackMode, TrackPath, TrackSample, VIDEO_TRACKING,
};
pub use typing::{TEXT_TYPED_KEYS, Typed, typed_at};
