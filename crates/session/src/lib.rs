//! The open cut and its history.
//!
//! One apply is a list of requests and one undo step. A failed request
//! leaves the draft as it was. Magnet is not applied here.

#![forbid(unsafe_code)]

mod draft_diff;
mod edit;
mod history;
mod patch;
mod request;
mod session;

pub use cutlass_model::{
    Draft, LinkageSettings, Micros, SegmentId, TrackAttribute, TrackId, linkage_from_biz,
};
pub use edit::masks::MAX_MASKS;
pub use edit::{
    AngleClip, AngleCut, BOLD_WIDTH, CANVAS_SHAPES, CAPTION_KIND, CanvasShape, ClipAttributes,
    EditError, FlattenError, GradePart, ITALIC_DEGREE, LOCK_BLUR, MAX_ANGLE_CUTS, MAX_ANGLE_NAME,
    MAX_ANGLES, MAX_CAPTION_STAGGER_MS, MAX_FIT_ZOOM, MAX_NESTED, MAX_TIMELINE,
    MAX_TRANSLATED_LINE, MulticamError, NEW_TEXT_SIZE, NewAngle, RollError, SPREAD_BLUR,
    TextPattern, canvas_for, changed_cut, cut_run, follow_first_picture, grade_parts, lane_fits,
    layer_stack, new_lane_index, ratio_request, text_range_color, text_range_pattern, unlocked,
    words_over,
};
pub use history::{SAVED_BYTES, SavedHistory, UNDO_BYTES, UNDO_LIMIT};
pub use request::{
    Arrange, CanvasFit, FitFocus, FocusOn, HeardBy, ImportedMedium, ReplaceKeep, ReplaceScope,
    Request, SubtitleCue, TrackedMask, TranslatedLine, TrimEdge,
};
pub use session::{Session, drop_empty_lanes};
