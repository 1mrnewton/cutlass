//! Timeline geometry. A gesture becomes one session request.
//!
//! A lane is the row drawn for a track. The draft has no lane record.
//! Zoom is a pixel size. Snap reports a time. This crate does not rewrite tracks.

#![forbid(unsafe_code)]

mod act;
mod angle_wall;
mod animation;
mod append;
mod blend_edit;
mod camera_shelf;
mod caption_list;
mod caption_presets;
mod caption_replace;
mod caption_words;
mod catalog;
mod chroma_edit;
mod clip_link;
mod clip_rules;
mod clip_sound;
mod clipboard;
mod compound_text;
mod controls;
mod drag_keys;
mod effect_controls;
mod effect_shelf;
mod filmstrip;
mod fling;
mod freeze;
mod fresh_ids;
mod gesture;
mod grade_edit;
mod group_move;
mod hit;
mod inside;
mod inspector;
mod isolate;
mod kept_history;
mod keys;
mod lane;
mod library;
mod mask;
mod media_place;
mod multicam;
mod other_names;
mod pen;
mod preset_file;
mod preset_shelf;
mod project_choices;
mod reorder;
mod replaced;
mod ripple;
mod roll_drag;
mod row_group;
mod ruler;
mod saved_grade;
mod saved_look;
mod scene_map;
mod shape_shelf;
mod skin_edit;
mod slip_drag;
mod snap;
mod snap_table;
mod speed_graph;
mod stable_level;
mod stage;
mod stage_space;
mod sticker_place;
mod subtitle_text;
mod subtitles;
mod sync;
mod template_fill;
mod template_freeze;
mod template_places;
mod template_view;
mod text_catalog;
mod text_effect;
mod title;
mod tools;
mod transition_shelf;
mod transport;
mod view_zoom;
mod voiceover;
mod zoom;

pub use act::{can_cut_at, clip_under, delete_side, frame_margin};
pub use angle_wall::{
    AngleWall, FollowedCut, WALL_PAGE, WallCell, angle_wall, followed_cut, has_multicam,
    switch_time, wall_page,
};
pub use animation::{ClipAnimation, ClipAnimations, animation_choices, clip_animations};
pub use append::{Append, AppendLane, append_placement, free_row, material_span};
pub use blend_edit::{blend_request, clip_blend};
pub use camera_shelf::{
    CAMERA_CARD_PREFIX, CameraShots, CameraSketch, camera_cards, camera_covers, camera_of_card,
    camera_peek, camera_peek_share, camera_request, camera_shots, camera_sketch, cover_requests,
};
pub use caption_list::{
    CaptionListMiss, CaptionRow, NEW_CAPTION_GAP, NEW_CAPTION_LENGTH, NEW_CAPTION_TEXT, Paragraph,
    add_after_requests, caption_case_requests, caption_paragraphs, caption_rows,
    caption_text_request, fill_caption_faces, for_every_caption, main_caption_lane,
    paragraph_request, paragraphs, rematched, remove_caption_request, row_at, rows_matching,
    words_over,
};
pub use caption_presets::{
    CAPTION_PRESETS, CaptionPreset, PRESET_CATEGORIES, caption_preset, caption_preset_of,
    caption_preset_requests, plain_caption_requests,
};
pub use caption_replace::{Replaced, replace_ignoring_case, replace_in_captions};
pub use caption_words::{
    LINE_BREAK, breaks_before, cased_words, join_words, retype_word, toggle_line_break,
};
pub use catalog::{catalog_entries, catalog_search, is_bundled};
pub use chroma_edit::{chroma_requests, clip_chroma};
pub use clip_link::{clip_linked, link_requests};
pub use clip_rules::{can_turn, magnet_request};
pub use clip_sound::{
    ClipSound, NO_SOUND_CLIP, NO_VOICE_CLIP, clip_sound, normalize_requests, sound_clip,
    voice_clips, voice_requests,
};
pub use clipboard::{
    ClipboardMiss, CopiedClip, copy_clips, duplicate_requests, paste_requests, rehome,
};
pub use compound_text::{CompoundText, compound_text_request, compound_texts};
pub use controls::{MAX_VOLUME, SPEED_MARKS, speed_at, speed_position, volume_at, volume_position};
pub use drag_keys::DragKeys;
pub use effect_controls::{
    colour_hex, colour_value, control_label, effect_control_key, effect_control_request,
    effect_controls, effect_fit, effect_fit_request, effect_preset_time,
};
pub use effect_shelf::{
    ADJUSTMENT_CARD, ClipEffect, EFFECT_CARD_PREFIX, EFFECT_LENGTH, EffectCard, EffectPlace,
    FILTER_CARD_PREFIX, carries_clip_effects, effect_cards, effect_categories, effect_of_card,
    effect_requests, effect_row_for, effect_target, effect_title, effects_by_clip, effects_on,
    filter_cards, filter_categories, filter_of_card, found_effects, found_filters, rides_on_clip,
};
pub use filmstrip::{FilmTile, MAX_TILES, film_tiles};
pub use fling::{
    FLING_DECAY, FLING_LIMIT, FLING_REST, FLING_START, FlingStep, fling_start, fling_step,
};
pub use freeze::{FreezeImage, freeze_requests};
pub use fresh_ids::{FreshIds, highest_suffix};
pub use gesture::{
    DropGesture, DropOutcome, GestureError, GestureOutcome, MoveGesture, Placement, TrimGesture,
    TrimPlan, drop_gesture, move_gesture, placement, trim_gesture, trim_gesture_with,
};
pub use grade_edit::{
    clip_grade, curve_request, grade_add_point, grade_curve_points, grade_move_point,
    grade_remove_point, hsl_requests, wheel_requests,
};
pub use group_move::{
    ClipMove, MovePlan, NewLane, move_requests, plan_move, plan_move_between,
    plan_move_between_with, plan_move_with,
};
pub use hit::{BadScale, Hit, Pointer, TimelineScale, hit_test};
pub use inside::{try_with_inside, with_inside};
pub use inspector::{
    BACKGROUND_ALPHA_START, BACKGROUND_ROUND_START, CURVE_START, GLOW_RANGE_START,
    GLOW_STRENGTH_START, LetterCase, OUTLINE_START, Panel, RAYS_RANGE_START, RAYS_STRENGTH_START,
    SHADOW_ANGLE, SHADOW_BLUR_START, SHADOW_DISTANCE_START, SILENT_DB, TEXT_PRESETS, TextLook,
    TextPreset, canvas_pixels, gain_of_db, is_caption, panel_of, preset_requests, starting,
    stored_position, text_look, text_look_at, volume_db,
};
pub use isolate::{IsolateRefusal, IsolatedSounds, isolable, isolate_requests};
pub use kept_history::{read_back_history, write_with_history};
pub use keys::{
    ClipKeys, KeyGraph, clip_keys, key_graphs, key_here, move_key, move_keys, remove_key,
    remove_keys, value_keys,
};
pub use lane::{Lane, lane_category, lanes, lanes_for};
pub use library::{
    LIBRARY_TOP, LibraryFile, LibraryShelf, LibrarySort, NEW_FOLDER_NAME, add_folder,
    delete_folder, folder_trail, hide_file, library_cut, library_files, library_folders,
    next_folder_name, parent_of, picked_files, place, rename_folder,
};
pub use mask::{
    ClipFrame, MaskGesture, MaskHandle, MaskHandles, box_point, brush_art, brush_stroke,
    mask_edit_requests, mask_handles, mask_pick, pen_art, text_box,
};
pub use media_place::{MediaPlace, extract_request, media_requests, sound_row};
pub use multicam::{
    AngleTake, MulticamMiss, MulticamPlan, PlacedTake, PlannedAngles, line_up_plan,
    multicam_angles, multicam_plan,
};
pub use other_names::{Shelved, font_rank, shelf_rank};
pub use pen::{
    FREEHAND_TOLERANCE, PEN_DRAG_MIN, PenPath, PenPress, STROKE_COLORS, STROKE_WIDTHS, freehand,
    stroke_requests,
};
pub use preset_file::{read_preset_file, write_preset_file};
pub use project_choices::{
    COLOR_SPACES, PROJECT_RATES, PROJECT_RATIOS, PROJECT_RESOLUTIONS, ProjectSettings,
    color_space_name, is_drop_rate, next_canvas, next_color_space, next_rate, project_canvas,
    project_requests, project_settings, rate_fps, rate_label,
};
pub use reorder::{place_of, reorder_start};
pub use replaced::replaced_media_requests;
pub use ripple::{close_gap, delete_clips, gap_at, ripple_delete};
pub use roll_drag::{RollGesture, RollPlan, one_multicam, roll_gesture, touching};
pub use row_group::{
    GroupedRow, KindLine, RowGroup, StackClip, focus_after_select, grouped_rows, kind_lines,
    merge_spans, off_bits, row_group, row_off, row_rank, stack_clips,
};
pub use ruler::{RulerStep, Tick, clock, ruler_step, ruler_ticks, zoom_ceiling};
pub use saved_grade::{
    GradeShelf, SavedGrade, grade_request, read_grades, saved_grade, write_grades,
};
pub use saved_look::{
    LookShelf, SavedBox, SavedGlow, SavedLook, look_glow_request, look_line_width, look_requests,
    read_looks, saved_look, write_looks,
};
pub use scene_map::{
    MAP_CAMERA_REACH, MapBody, MapCamera, MapCard, MapItem, MapView, SceneMap, scene_map,
};
pub use shape_shelf::{DRAW_CARD, PEN_CARD, SHAPE_CARD_PREFIX, shape_cards, shape_of_card};
pub use skin_edit::{
    SkinRefusal, SkinSlider, skin_key_toggle, skin_request, skin_reset, skin_sliders,
};
pub use slip_drag::{SlipWindow, slip_window};
pub use snap::{SnapKind, SnapTarget, Snapping, snap, snap_span, transition_middle};
pub use snap_table::SnapTable;
pub use speed_graph::{
    EVEN_CURVE, FASTEST_CURVE_SPEED, MOST_CURVE_POINTS, SLOWEST_CURVE_SPEED, add_curve_point,
    curve_height, curve_line, curve_point_near, curve_speed_of_height, drag_curve_point,
    remove_curve_point,
};
pub use stable_level::stable_level;
pub use stage::{
    MAX_SCALE, MIN_SCALE, ModelBody, NoText, Pose, SCALE_REACH, SNAP_REACH, StageAlign, StageBox,
    StageGesture, StageGuides, StageStep, TURN_REACH, TextSizes, canvas_size, clip_pose,
    keyed_pose, pose_requests, stage_align, stage_box, stage_gesture, stage_pick,
};
pub use sticker_place::{
    STICKER_LENGTH, STICKER_SCALE, StickerFile, StickerPlace, sticker_length, sticker_requests,
};
pub use subtitle_text::subtitle_text;
pub use subtitles::{SubtitleFormat, SubtitleMiss, subtitle_request};
pub use sync::{
    SyncMiss, SyncMoves, SyncPlan, camera_sounds, has_recorder, mute_camera_requests, staying_clip,
    sync_plan, sync_requests,
};
pub use template_fill::{
    FillError, SlotFraming, TEMPLATE_CARD_PREFIX, TemplateFill, fits_slot, fits_slot_alone,
    slot_framing, slot_framing_request, slot_sound_requests, template_clip_fill_requests,
    template_clip_requests, template_fill_requests, template_inside_requests,
};
pub use template_freeze::{FreezeFollow, follow_freeze, template_freeze_follows};
pub use template_places::{
    template_add_place_requests, template_flexible, template_remove_place_requests,
};
pub use template_view::{
    SlotView, TemplateClip, TemplateText, template_badge, template_slot_views, template_view,
};
pub use text_catalog::{
    BUBBLE_CATEGORIES, BUBBLE_LOOKS, BubbleLook, CatalogTile, TILE_SIDE, bubble_look_of,
    bubble_look_requests, catalog_shows, tile_session,
};
pub use text_effect::{
    EFFECT_CATEGORIES, NO_TEXT_EFFECT, TEXT_EFFECTS, TextEffect, text_effect_of,
    text_effect_requests,
};
pub use title::{
    TITLE_CARD_PREFIX, TITLE_LENGTH, TITLE_STYLES, TitlePlace, TitleStyle, title_requests,
    title_style,
};
pub use tools::{Bar, Tool, ToolId, clip_bar, tools};
pub use transition_shelf::{
    BarEdge, LaneBlends, MainCut, TRANSITION_CARD_PREFIX, TRANSITION_LONGEST, TRANSITION_SHORTEST,
    TransitionBar, TransitionMiss, TransitionOffer, bar_length, blend_of, drop_cut, fit_transition,
    found_transitions, main_cut, offer_of, transition_bars, transition_categories,
    transition_everywhere, transition_length_request, transition_limits, transition_of_card,
    transition_offers, transition_on_cut, transition_request,
};
pub use transport::{Marks, SHUTTLE_TOP, Shuttle, shuttle_rate};
pub use view_zoom::{
    ACTION_SAFE, PREVIEW_ZOOM_RANGE, PREVIEW_ZOOMS, TITLE_SAFE, clamp_preview_pan, preview_zoom_at,
    preview_zoom_step, safe_box,
};
pub use voiceover::{SpeechLine, SpokenFile, speech_lines, speech_requests, speech_rows};
pub use zoom::{
    Zoom, ZoomBounds, fit_pixel_size, last_accuracy_step, minimum_pixel_size, quarter_lane,
};
