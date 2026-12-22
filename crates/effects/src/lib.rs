//! Effect packages and the pictures they sample.
//!
//! One runtime loads a package by the id on the effect material and samples
//! it through [`cutlass_picture::PictureSource`]. Blend modes are packages in
//! [`catalog`], not a shader-host enum. The compositor is not in this crate.
//!
//! [`recipe`] holds effects as data: passes over blocks the GPU runs, with
//! values that move over time.
//!
//! There is no script host and no shader dialect. A checksum proves that
//! published bytes arrived intact. It does not authorize running those bytes.
//! The software stand-in is the picture a test draws. Shaders and the rest of
//! a catalog of about 200 packages are unsupported. The supported rows are
//! listed on [`catalog`].

#![forbid(unsafe_code)]

pub mod adjust;
pub mod blend;
pub mod catalog;
pub mod chain;
pub mod chroma;
#[cfg(test)]
mod control_tests;
pub mod controls;
pub mod correction;
pub mod crossing;
pub mod gpu;
pub mod grade;
pub mod look;
pub mod lut;
pub mod mask;
pub mod matting;
pub mod merge;
pub mod mine;
pub mod package;
pub mod preview;
pub mod recipe;
pub mod relight;
pub mod removal;
pub mod retouch;
pub mod selection;
pub mod source;
pub mod transitions;

pub use adjust::{
    ADJUSTMENT, AUTO_KEYS, Adjust, AdjustKey, PictureStats, adjust_rgba, auto_adjust, keyed_adjust,
    match_adjust, segment_adjust,
};
pub use blend::{BLEND_WGSL, blend_pixel, blend_unit, segment_blend, stored_blend};
pub use catalog::{
    ADD, ANIM_IN, ANIM_LOOP, ANIM_OUT, BlendMode, CONTRAST, CatalogEntry, DIFFERENCE, Distort,
    INVERT, MULTIPLY, PIXELATE, PIXELATE_BLOCK, PackageKind, SCREEN, SOURCE_OVER, TRANSITION_FADE,
    Transition, entries, entry,
};
pub use chain::{MAX_JOINED, StackedEffect, join_effects};
pub use chroma::{CHROMA, Chroma, parse_hex, segment_chroma};
pub use controls::{keyed_controls, store_control, store_new_controls, stored_controls};
pub use correction::{
    COLOR_CORRECTION, CORRECTION_START, Correction, correction_params, read_correction,
    segment_correction,
};
pub use crossing::{
    CROSS, CrossKind, Crossing, DEFAULT_CROSSING_SECONDS, PREVIEW_PAIRS, TRANSITION_CATEGORIES,
    TRANSITION_PREVIEW_LOOP, TransitionRecipe, bundled_transitions, transition_preview_t,
    transition_scenes,
};
pub use gpu::{
    COLOUR_UNIFORM_BYTES, COLOUR_VALUES, COLOUR_WGSL, ColourPass, ColourStage, clarity_radius,
};
pub use grade::{
    COLOR_CURVES, COLOR_WHEELS, Colour, CurveChannel, Grade, HSL, HSL_COLORS, MAX_CURVE_POINTS,
    Wheel, WheelSetting, curve_table, hsl_keys, is_colour_work, keyed_grade, keyed_unit,
    points_json, segment_colour, segment_colour_at, segment_grade, tidy_points, wheel_json,
};
pub use look::{
    FILTER, FILTER_CATEGORIES, LOOK_PREFIX, Look, bundled_look, look_poster, looks, read_look,
    segment_look, segment_look_at,
};
pub use lut::{
    ClipLut, KEPT_SIZE, LUT, Lut, LutError, MAX_CUBE_SIZE, PROTECT_SKIN, segment_lut, skin_weight,
};
pub use mask::{
    ArtPicture, BrushStroke, CANVAS_MASK_FLOATS, COLOR_MASK, CanvasMask, CanvasMasks, DrawnMask,
    ListedMask, MASK, MASK_WGSL, MAX_ART_POINTS, MAX_MASK_TEXT, MAX_STACK, MAX_STROKES, Mask,
    MaskArt, MaskFrame, MaskMode, MaskShape, STACK_FLOATS, STACK_WGSL, apply_drawn, apply_masks,
    art_fits, clip_aspect, clip_halves, drawn_coverage, flat_frame, frame_point, limit_drawn,
    limit_masks, listed_mask, listed_masks, masks_at, scaled_frame, segment_color_mask,
    segment_color_masks, segment_mask, segment_masks, stack_coverage,
};
pub use matting::{
    Brush, MATTING, Matting, MattingMode, Pick, PickClick, Stroke, StrokeStyle, segment_matting,
};
pub use merge::{MINE_CATEGORY, MergeError, merge_stack, mine_id};
pub use mine::{
    MAX_MINE_FILES, MINE_PREFIX, MineError, Refused as MineRefused, carry_recipe, hold_mine,
    is_mine, load_mine, material_recipe, mine, mine_generation, read_mine, recipe, register_draft,
    remove_mine, save_mine,
};
pub use package::{
    Located, MAX_PACKAGE_BYTES, MissingPackages, Package, PackageError, PackageStore,
    animation_package_id, load, load_segment, load_transition, map_storage_error, package_id,
    plugin_package_id, segment_package_id, transition_package_id, video_package_id,
};
pub use preview::{
    DEFAULT_POSTER, DEFAULT_PREVIEW_SCENE, PREVIEW_LOOP, PREVIEW_RATE, PreviewScene,
    SUBJECT_SCENES, preview_scene, preview_scenes, preview_subject, preview_time,
};
pub use recipe::{
    BLEND_PLAIN_MODES, BODY_CATEGORY, Block, CLOCK_VERSION, COPIES_VERSION, Clock, Control,
    ControlUnit, Curve, EASE_VERSION, EFFECT_CATEGORIES, Ease, Jitter, LEFT, LOOKS_VERSION,
    MAX_CONTROLS, MAX_JITTER_RATE, MAX_KEYS, MAX_PASSES, MAX_RECIPE_BYTES, MAX_SAVED, MAX_VALUES,
    NOISE_VERSION, ORIGINAL, PACKED_WHITE, PICTURE_VERSION, Param, Pass, RECIPE_PREFIX,
    RECIPE_VERSION, Recipe, RecipeError, SUBJECT_FRAME, SWITCH_VERSION, Step, Target, Wave,
    bundled, bundled_recipe, gap_ease, steps_read_subject,
};
pub use relight::{
    CUSTOM_COLOR, Light, Lighting, MAX_LIGHTS, RELIGHT_PRESETS, RELIGHT_UNIFORM_BYTES,
    RELIGHT_WGSL, RelightGroup, RelightPreset, lighting, relight_preset, relight_rgba,
    relight_tile, relight_uniform, stretch_axis,
};
pub use removal::{DEFAULT_GROW, GROW_REACH, REMOVAL, Removal, grow_hole, segment_removal};
pub use retouch::{
    MAX_RETOUCH_FACES, RETOUCH_UNIFORM_BYTES, RETOUCH_VALUES, RETOUCH_WGSL, Retouch, RetouchFace,
    Skin, SkinKey, keyed_skin, segment_skin, segment_skin_at,
};
pub use selection::{
    MAX_SELECTION_EDGE, MAX_SELECTION_SIDE, SELECTION, Selection, segment_has_selection,
    segment_selection,
};
pub use source::{
    AnimSpan, EffectSource, PACKAGE_UNIFORM_BYTES, PACKAGE_WGSL, PackagePaint, PackagePass,
    Progress, progress, segment_pass,
};
pub use transitions::{
    BUILT_IN_PREFIX, TRANSITION_WGSL, TransitionKind, blur_radius as transition_blur_radius,
    mix as mix_transition,
};
