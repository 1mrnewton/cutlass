//! The Swift and Kotlin surface over `ffi`.
//!
//! One thread owns each open [`cutlass_ffi::PhoneHost`], because its audio
//! output cannot move between threads. That thread runs at the interface's
//! priority. A call sends it a job and waits for the answer, then turns it into plain records. Times are
//! microseconds. A failure is a message for the phone to show; the draft is
//! unchanged.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Sender};
use std::thread::JoinHandle;
use std::time::UNIX_EPOCH;

use cutlass_ffi::{Drag, FfiError, Home, PhoneHost, Spot};
use cutlass_ffi::{Micros, SegmentId};

uniffi::setup_scaffolding!();

mod ai;
mod blend;
mod captions;
mod chroma;
mod compound;
mod cover;
mod effect;
mod grade;
mod home;
mod library_pick;
mod mastering;
mod picks;
mod place;
mod retouch;
mod slip;
mod snap;
mod sound;
mod speech_models;
mod speed;
mod stable;
mod sticker_sets;
mod template;
mod template_make;
mod template_pick;
mod template_result;
mod text_catalog;
mod theme;
mod undo;
mod voice;

/// Why a call left the project as it was.
#[derive(Debug, uniffi::Error)]
#[uniffi(flat_error)]
pub enum EditorError {
    Failed { message: String },
}

impl std::fmt::Display for EditorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Failed { message } => formatter.write_str(message),
        }
    }
}

impl std::error::Error for EditorError {}

impl From<FfiError> for EditorError {
    fn from(error: FfiError) -> Self {
        Self::Failed {
            message: error.to_string(),
        }
    }
}

/// A composited picture, eight-bit RGBA, rows top to bottom.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Where a held clip would land: on row `row` (top is 0), or, when `opens`
/// is set, in a new row opened in the gap above row `row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct MoveLanding {
    pub row: u32,
    pub opens: bool,
}

fn spot(between: bool) -> Spot {
    if between { Spot::Between } else { Spot::On }
}

/// A filmstrip tile's picture with the name [`Editor::film`] gave it.
#[derive(Clone, Debug, uniffi::Record)]
pub struct NamedFrame {
    pub key: String,
    pub frame: Frame,
}

/// One screen frame of play: where the playhead went, whether play goes
/// on, and the picture there.
#[derive(Clone, Debug, uniffi::Record)]
pub struct PlayStep {
    pub time_us: i64,
    /// False once play stopped at the end of the cut.
    pub playing: bool,
    /// None when the picture could not be drawn; play goes on.
    pub frame: Option<Frame>,
}

/// The size a picture shown on the attached preview view was drawn at,
/// in pixels: the canvas fitted inside the view, never larger than either.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct Shown {
    pub width: u32,
    pub height: u32,
}

/// One screen frame of play shown on the attached preview view: where the
/// playhead went, whether play goes on, and the size the picture was drawn
/// at.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct PresentStep {
    pub time_us: i64,
    /// False once play stopped at the end of the cut.
    pub playing: bool,
    /// None when the picture could not be drawn or shown; play goes on.
    pub shown: Option<Shown>,
}

/// One clip on a row.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Clip {
    pub id: String,
    pub name: String,
    pub start_us: i64,
    pub duration_us: i64,
    /// Linear gain: 1 is unity and 0 is silence.
    pub volume: f64,
    /// Constant speed: 2 plays twice as fast.
    pub speed: f64,
    /// Where its beats land on the timeline, earliest first.
    pub beats_us: Vec<i64>,
}

/// What a row holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum LaneKind {
    Video,
    Audio,
    Text,
    Sticker,
    Effect,
    Filter,
    Adjust,
    Other,
}

/// The kinds of row the timeline groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum RowGroup {
    /// Video rows other than main.
    Overlays,
    Audio,
    TextAndStickers,
    /// Effects, filters, adjustments and cameras.
    Effects,
}

impl From<cutlass_ffi::RowGroup> for RowGroup {
    fn from(group: cutlass_ffi::RowGroup) -> Self {
        match group {
            cutlass_ffi::RowGroup::Overlays => Self::Overlays,
            cutlass_ffi::RowGroup::Audio => Self::Audio,
            cutlass_ffi::RowGroup::TextAndStickers => Self::TextAndStickers,
            cutlass_ffi::RowGroup::Effects => Self::Effects,
        }
    }
}

impl From<RowGroup> for cutlass_ffi::RowGroup {
    fn from(group: RowGroup) -> Self {
        match group {
            RowGroup::Overlays => Self::Overlays,
            RowGroup::Audio => Self::Audio,
            RowGroup::TextAndStickers => Self::TextAndStickers,
            RowGroup::Effects => Self::Effects,
        }
    }
}

/// A row the timeline draws: one lane, or every lane of a group on one
/// line.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct TimelineRow {
    /// The lanes it draws, by their index in the lane list, top first.
    pub lanes: Vec<u32>,
    /// The group it stands for; nil for main and a row no group takes.
    pub group: Option<RowGroup>,
    /// More than one lane on one line: a clip on it moves in time only.
    pub summary: bool,
    /// On a summary row, its clips' ids in the order to draw them, bottom
    /// first; empty on a row of one lane, which draws its clips in place.
    pub order: Vec<String>,
    /// On a summary row, the clips drawn over another of the same start
    /// and end: each shows the edge of a card behind it.
    pub stacked: Vec<String>,
}

/// The rows to draw for `lanes`, top first, with `focus` in focus: main
/// and one row per group with none, main and the group's own rows with
/// one. A focus no lane holds draws as none.
#[uniffi::export]
#[must_use]
pub fn timeline_rows(lanes: Vec<Lane>, focus: Option<RowGroup>) -> Vec<TimelineRow> {
    let kinds: Vec<_> = lanes
        .iter()
        .map(|lane| (lane.group.map(Into::into), lane.main))
        .collect();
    cutlass_ffi::grouped_rows(&kinds, focus.map(Into::into))
        .into_iter()
        .map(|row| {
            let (order, stacked) = if row.summary {
                stack_row(&lanes, &row.lanes)
            } else {
                (Vec::new(), Vec::new())
            };
            TimelineRow {
                lanes: row
                    .lanes
                    .into_iter()
                    .map(|index| u32::try_from(index).unwrap_or(u32::MAX))
                    .collect(),
                group: row.group.map(Into::into),
                summary: row.summary,
                order,
                stacked,
            }
        })
        .collect()
}

/// A kind drawn as a thin line by main while another kind is in focus.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct TimelineLine {
    pub group: RowGroup,
    /// Drawn above main; audio is drawn below it.
    pub above: bool,
    /// The time its clips cover, in time order, as few spans as cover it.
    pub spans: Vec<LineSpan>,
}

/// Time from `start_us` to `end_us` that a line marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct LineSpan {
    pub start_us: i64,
    pub end_us: i64,
}

/// The kinds drawn as lines by main for `lanes` with `focus` in focus:
/// every kind with a lane but the one in focus, none without a focus. The
/// lines above main come first, top first, then audio's below it.
#[uniffi::export]
#[must_use]
pub fn timeline_lines(lanes: Vec<Lane>, focus: Option<RowGroup>) -> Vec<TimelineLine> {
    let kinds: Vec<_> = lanes
        .iter()
        .map(|lane| (lane.group.map(Into::into), lane.main))
        .collect();
    cutlass_ffi::kind_lines(&kinds, focus.map(Into::into))
        .into_iter()
        .map(|line| {
            let spans: Vec<(i64, i64)> = line
                .lanes
                .iter()
                .filter_map(|index| lanes.get(*index))
                .flat_map(|lane| lane.clips.iter())
                .map(|clip| {
                    (
                        clip.start_us,
                        clip.start_us.saturating_add(clip.duration_us.max(0)),
                    )
                })
                .collect();
            TimelineLine {
                group: line.group.into(),
                above: line.above,
                spans: cutlass_ffi::merge_spans(&spans)
                    .into_iter()
                    .map(|(start_us, end_us)| LineSpan { start_us, end_us })
                    .collect(),
            }
        })
        .collect()
}

/// The draw order and the stacked clips of the row drawing `rows` of
/// `lanes`, as [`cutlass_ffi::stack_clips`] decides them.
fn stack_row(lanes: &[Lane], rows: &[usize]) -> (Vec<String>, Vec<String>) {
    let clips: Vec<&Clip> = rows
        .iter()
        .filter_map(|index| lanes.get(*index))
        .flat_map(|lane| lane.clips.iter())
        .collect();
    let spans: Vec<cutlass_ffi::StackClip> = rows
        .iter()
        .enumerate()
        .filter_map(|(place, index)| lanes.get(*index).map(|lane| (place, lane)))
        .flat_map(|(place, lane)| {
            lane.clips.iter().map(move |clip| cutlass_ffi::StackClip {
                lane: place,
                start: clip.start_us,
                end: clip.start_us.saturating_add(clip.duration_us.max(0)),
            })
        })
        .collect();
    let mut order = Vec::with_capacity(clips.len());
    let mut stacked = Vec::new();
    for (index, covers) in cutlass_ffi::stack_clips(&spans) {
        if let Some(clip) = clips.get(index) {
            order.push(clip.id.clone());
            if covers {
                stacked.push(clip.id.clone());
            }
        }
    }
    (order, stacked)
}

/// The focus once `clip_id` is selected, after `previous`: nil with no
/// clip, kept for a main clip, and the clip's own group otherwise. A clip
/// no lane holds counts as none.
#[uniffi::export]
#[must_use]
pub fn focus_after_select(
    lanes: Vec<Lane>,
    previous: Option<RowGroup>,
    clip_id: Option<String>,
) -> Option<RowGroup> {
    let selected = clip_id.and_then(|id| {
        lanes
            .iter()
            .find(|lane| lane.clips.iter().any(|clip| clip.id == id))
            .map(|lane| (lane.group.map(Into::into), lane.main))
    });
    cutlass_ffi::focus_after_select(previous.map(Into::into), selected).map(Into::into)
}

/// What the phone redraws after an edit, read in one trip; see
/// [`Editor::snapshot`].
#[derive(Clone, Debug, uniffi::Record)]
pub struct Snapshot {
    /// The rows to draw, top first.
    pub lanes: Vec<Lane>,
    /// The cuts between touching clips on the main row, earliest first.
    pub cuts: Vec<Cut>,
    /// The end of the last clip, in microseconds.
    pub duration_us: i64,
    /// The canvas ratios, Original first.
    pub ratios: Vec<CanvasRatio>,
    /// What fills the canvas around the main pictures.
    pub background: Background,
    /// Whether clips on other rows go with the main clip they sit on.
    pub linkage_enabled: bool,
    /// The cover's JPEG file; nil when there is no cover or no file.
    pub cover_file: Option<String>,
}

/// One timeline row, top first.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Lane {
    pub id: String,
    pub kind: LaneKind,
    pub main: bool,
    /// The kind of row it is grouped with; nil for main and a row no group
    /// takes.
    pub group: Option<RowGroup>,
    pub locked: bool,
    /// Its clips are not heard.
    pub muted: bool,
    /// Turned off from its icon: audio muted, overlays hidden and muted,
    /// text, stickers and effects hidden. Never main.
    pub off: bool,
    pub clips: Vec<Clip>,
}

/// How a selected clip stands, and which clip tools can change it.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ClipState {
    /// A picture that mirrors, turns, crops and fades out of sight.
    pub picture: bool,
    pub mirrored: bool,
    /// Degrees, as stored.
    pub rotation: f64,
    pub can_crop: bool,
    /// The crop ratio kept: empty for the whole frame, one of
    /// [`crop_ratios`], or `custom`.
    pub crop: String,
    /// 1 solid, 0 clear.
    pub opacity: f64,
    /// A picture or a sound, which plays backward and fades.
    pub plays: bool,
    pub reversed: bool,
    pub fade_in_us: i64,
    pub fade_out_us: i64,
    pub can_freeze: bool,
    pub can_extract: bool,
    /// Its sound was extracted to a clip of its own.
    pub extracted: bool,
    pub can_beat: bool,
    /// A beat sits on the clip at the time asked about.
    pub beat_here: bool,
    pub on_main: bool,
    /// A picture on another row, which can move to main.
    pub can_splice: bool,
    /// A photo: on a phone AI remove fills photos only.
    pub can_ai_remove: bool,
    /// A photo: Remove BG's Auto is `PickFeature::AutoRemovalPhoto` there.
    pub is_photo: bool,
}

impl From<cutlass_ffi::PhoneClipState> for ClipState {
    fn from(state: cutlass_ffi::PhoneClipState) -> Self {
        Self {
            picture: state.picture,
            mirrored: state.mirrored,
            rotation: state.rotation,
            can_crop: state.can_crop,
            crop: state.crop,
            opacity: state.opacity,
            plays: state.plays,
            reversed: state.reversed,
            fade_in_us: state.fade_in.0,
            fade_out_us: state.fade_out.0,
            can_freeze: state.can_freeze,
            can_extract: state.can_extract,
            extracted: state.extracted,
            can_beat: state.can_beat,
            beat_here: state.beat_here,
            on_main: state.on_main,
            can_splice: state.can_splice,
            can_ai_remove: state.can_ai_remove,
            is_photo: state.is_photo,
        }
    }
}

/// The ratios the Crop panel offers after the whole frame, as `w:h`.
#[uniffi::export]
#[must_use]
pub fn crop_ratios() -> Vec<String> {
    cutlass_ffi::CROP_RATIOS
        .iter()
        .map(|ratio| (*ratio).to_owned())
        .collect()
}

/// One ruler tick. A major tick carries its label.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Tick {
    pub time_us: i64,
    pub major: bool,
    pub label: Option<String>,
}

/// One filmstrip tile, in points from the clip's left edge. `key` names the
/// picture for [`Editor::thumb`]; `ready` says it is stored.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Tile {
    pub left: f64,
    pub width: f64,
    pub key: String,
    pub ready: bool,
}

/// One clip's sound: a level, 0 to 1, per point from `first`, points from
/// the clip's left edge. `ready` is false while the file is still read.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Wave {
    pub clip_id: String,
    pub first: u32,
    pub levels: Vec<f32>,
    pub under_picture: bool,
    pub muted: bool,
    pub ready: bool,
}

/// The filmstrip tiles of one clip.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Film {
    pub clip_id: String,
    pub tiles: Vec<Tile>,
}

/// A clip's filmstrip as a trim being dragged would leave it.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TrimFilm {
    /// Where the dragged edge would land, held by the media's length.
    pub edge_us: i64,
    /// The tiles, in points from the clip's left edge then.
    pub tiles: Vec<Tile>,
}

/// A finished export.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Exported {
    pub path: String,
    pub frames: u64,
    pub width: u32,
    pub height: u32,
}

/// Hears an export's progress: the pictures done and the pictures in all.
/// Returning false stops it.
#[uniffi::export(with_foreign)]
pub trait ExportProgress: Send + Sync {
    fn progress(&self, done: u64, total: u64) -> bool;
}

/// Wait until the timing lines Rust has handed to the log so far are in
/// it, `at_most_ms` milliseconds at most. A thread of its own writes them,
/// so a call that found a report due comes back before its lines: a
/// benchmark that sums them from the log file asks this after the call and
/// before it reads. False when the time ran out or a report was dropped,
/// and the lines in the file are then not all there were.
///
/// Waits, so never from the main thread.
#[uniffi::export]
#[must_use]
pub fn timing_written(at_most_ms: u32) -> bool {
    cutlass_ffi::timing::written(std::time::Duration::from_millis(u64::from(at_most_ms)))
}

/// The short sides, in pixels, an export may be, smallest first.
#[uniffi::export]
#[must_use]
pub fn export_sides() -> Vec<u32> {
    cutlass_ffi::PHONE_EXPORT_SIDES.to_vec()
}

/// The frame rates an export may be, beside 0 for the project's own.
#[uniffi::export]
#[must_use]
pub fn export_rates() -> Vec<u32> {
    cutlass_ffi::PHONE_EXPORT_RATES.to_vec()
}

/// How many bits a second an export's picture gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum ExportQuality {
    /// Half the recommended: a smaller file.
    Lower,
    /// About what the phone's camera records at that size.
    Recommended,
    /// Double the recommended.
    Higher,
}

/// How an export is made: `short_side` one of [`export_sides`],
/// `frame_rate` one of [`export_rates`] or 0 for the project's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct ExportOptions {
    pub short_side: u32,
    pub frame_rate: u32,
    pub quality: ExportQuality,
}

impl From<ExportOptions> for cutlass_ffi::PhoneExportOptions {
    fn from(options: ExportOptions) -> Self {
        Self {
            short_side: options.short_side,
            frame_rate: options.frame_rate,
            quality: match options.quality {
                ExportQuality::Lower => cutlass_ffi::PhoneQuality::Lower,
                ExportQuality::Recommended => cutlass_ffi::PhoneQuality::Recommended,
                ExportQuality::Higher => cutlass_ffi::PhoneQuality::Higher,
            },
        }
    }
}

/// Write `message` to the app's log as a warning, for something the shell
/// saw go wrong that Rust cannot, such as a preview draw that stalled.
#[uniffi::export]
pub fn log_warning(message: String) {
    cutlass_logger::warn!("{message}");
}

/// The transport clock at `time_us`: whole seconds as `MM:SS`, or
/// `HH:MM:SS` from an hour.
#[uniffi::export]
#[must_use]
pub fn clock(time_us: i64) -> String {
    cutlass_ffi::clock(Micros(time_us))
}

/// Every effect the app can run, in picker order: the ones it ships, then
/// your own.
#[uniffi::export]
#[must_use]
pub fn effect_choices() -> Vec<EffectChoice> {
    effect::effect_choices_in(String::new(), String::new())
}

/// Every transition the app ships, in shelf order.
#[uniffi::export]
#[must_use]
pub fn transition_choices() -> Vec<TransitionChoice> {
    cutlass_ffi::phone_transitions()
        .into_iter()
        .map(|item| TransitionChoice {
            id: item.id,
            name: item.name,
            category: item.category,
        })
        .collect()
}

/// The transition shelf's tabs, in order.
#[uniffi::export]
#[must_use]
pub fn transition_categories() -> Vec<String> {
    cutlass_ffi::phone_transition_categories()
}

/// The filters that ship in the app, in picker order.
#[uniffi::export]
#[must_use]
pub fn filter_choices() -> Vec<FilterChoice> {
    cutlass_ffi::phone_filters()
        .into_iter()
        .map(|filter| FilterChoice {
            id: filter.id,
            name: filter.name,
            category: filter.category,
        })
        .collect()
}

/// The filter `filter_id` over its own preview scene, `width` by `height`,
/// for its picker tile. `None` for a filter the app does not ship.
#[uniffi::export]
#[must_use]
pub fn filter_poster(filter_id: String, width: u32, height: u32) -> Option<Frame> {
    let look = cutlass_ffi::bundled_look(&filter_id)?;
    let (width, height) = (width.clamp(1, 512), height.clamp(1, 512));
    Some(Frame {
        width,
        height,
        rgba: cutlass_ffi::look_poster(look, width, height),
    })
}

/// A sticker the shelf shows. `id` is what `add_sticker` takes.
#[derive(Clone, Debug, uniffi::Record)]
pub struct StickerChoice {
    pub id: String,
    pub name: String,
    /// It plays round as an animation.
    pub animated: bool,
}

/// Every sticker on the shelf, in shelf order: the drawn ones, then
/// those of each downloaded set.
#[uniffi::export]
#[must_use]
pub fn sticker_choices() -> Vec<StickerChoice> {
    sticker_choices_in(String::new(), String::new())
}

/// The stickers of set `set` (every set, when empty) whose name or
/// tags hold `query`, in shelf order.
#[uniffi::export]
#[must_use]
pub fn sticker_choices_in(query: String, set: String) -> Vec<StickerChoice> {
    cutlass_ffi::phone_stickers_in(&query, &set)
        .into_iter()
        .map(|sticker| StickerChoice {
            id: sticker.id,
            name: sticker.name,
            animated: sticker.animated,
        })
        .collect()
}

/// The sets on the shelf (drawn, then downloaded), in shelf order: the shelf's categories.
#[uniffi::export]
#[must_use]
pub fn sticker_sets() -> Vec<String> {
    cutlass_ffi::sticker_sets()
}

/// A sticker of your own on the shelf's Yours. `file_name` is what
/// `add_own_sticker` takes; a picture's tile is drawn from `path`, a
/// Lottie one's from `own_sticker_poster`.
#[derive(Clone, Debug, uniffi::Record)]
pub struct OwnStickerChoice {
    pub file_name: String,
    pub name: String,
    pub path: String,
    pub lottie: bool,
}

/// Sticker `sticker_id` `side` pixels square for its shelf tile; an
/// animation shows its middle frame. `None` for a sticker not shipped.
#[uniffi::export]
#[must_use]
pub fn sticker_poster(sticker_id: String, side: u32) -> Option<Frame> {
    let picture = cutlass_ffi::sticker_poster(&sticker_id, side)?;
    Some(Frame {
        width: picture.width,
        height: picture.height,
        rgba: picture.rgba,
    })
}

/// A shape the shelf shows. `id` is what `add_shape` takes; `name` is the
/// shape's own, such as `Circle`, for the phone to draw its tile.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ShapeChoice {
    pub id: String,
    pub name: String,
}

/// Every shape, in shelf order.
#[uniffi::export]
#[must_use]
pub fn shape_choices() -> Vec<ShapeChoice> {
    cutlass_ffi::phone_shapes()
        .into_iter()
        .map(|shape| ShapeChoice {
            id: shape.id,
            name: shape.name,
        })
        .collect()
}

/// A point on the canvas, in canvas pixels from the top left, y down.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct CanvasPoint {
    pub x: f64,
    pub y: f64,
}

/// One step of a timeline coast: points moved, and the speed after.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct Fling {
    pub distance: f64,
    pub velocity: f64,
}

/// The speed, in points a second, a timeline let go at `velocity` coasts
/// from: zero for a slow swipe.
#[uniffi::export]
#[must_use]
pub fn fling_start(velocity: f64) -> f64 {
    cutlass_ffi::fling_start(velocity)
}

/// A coast at `velocity` points a second moved on by `elapsed` seconds.
/// The speed is zero once at rest.
#[uniffi::export]
#[must_use]
pub fn fling_step(velocity: f64, elapsed: f64) -> Fling {
    let step = cutlass_ffi::fling_step(velocity, elapsed);
    Fling {
        distance: step.distance,
        velocity: step.velocity,
    }
}

/// The gain at volume slider `position`, 0 to 1. Unity is the middle and
/// the right end is ten times.
#[uniffi::export]
#[must_use]
pub fn volume_at(position: f64) -> f64 {
    cutlass_ffi::volume_at(position)
}

/// Where `volume` sits on the volume slider, 0 to 1.
#[uniffi::export]
#[must_use]
pub fn volume_position(volume: f64) -> f64 {
    cutlass_ffi::volume_position(volume)
}

/// The speed at scale `position`, 0 to 1. The marks 0.1, 1, 2, 5, 10 and
/// 100 sit the same distance apart.
#[uniffi::export]
#[must_use]
pub fn speed_at(position: f64) -> f64 {
    cutlass_ffi::speed_at(position)
}

/// The Styles tab's colors, as `#RRGGBB`.
#[uniffi::export]
#[must_use]
pub fn text_colors() -> Vec<String> {
    cutlass_ffi::TEXT_COLORS
        .iter()
        .map(|color| (*color).to_owned())
        .collect()
}

/// The Styles tab's slider ends and the values a part starts at. Sizes are
/// pixels, outlines ems, shadow distances hundredths of an em; the rest are
/// 0 to 1.
#[derive(Clone, Copy, Debug, uniffi::Record)]
pub struct TextStyleRanges {
    pub size_min: f64,
    pub size_max: f64,
    pub outline_max: f64,
    pub outline_start: f64,
    pub shadow_distance_max: f64,
    pub shadow_distance_start: f64,
    pub shadow_blur_start: f64,
    pub background_alpha_start: f64,
    pub background_round_start: f64,
    pub glow_strength_start: f64,
    pub glow_range_start: f64,
    /// Fractions of the size; 0 is the normal gap.
    pub letter_spacing_min: f64,
    pub letter_spacing_max: f64,
    pub line_spacing_min: f64,
    pub line_spacing_max: f64,
}

/// See [`TextStyleRanges`].
#[uniffi::export]
#[must_use]
pub fn text_style_ranges() -> TextStyleRanges {
    let ranges = cutlass_ffi::TEXT_STYLE_RANGES;
    TextStyleRanges {
        size_min: ranges.size.0,
        size_max: ranges.size.1,
        outline_max: ranges.outline_max,
        outline_start: ranges.outline_start,
        shadow_distance_max: ranges.shadow_distance_max,
        shadow_distance_start: ranges.shadow_distance_start,
        shadow_blur_start: ranges.shadow_blur_start,
        background_alpha_start: ranges.background_alpha_start,
        background_round_start: ranges.background_round_start,
        glow_strength_start: ranges.glow_strength_start,
        glow_range_start: ranges.glow_range_start,
        letter_spacing_min: ranges.letter_spacing.0,
        letter_spacing_max: ranges.letter_spacing.1,
        line_spacing_min: ranges.line_spacing.0,
        line_spacing_max: ranges.line_spacing.1,
    }
}

/// The background swatches, as `#RRGGBB`.
#[uniffi::export]
#[must_use]
pub fn background_colors() -> Vec<String> {
    cutlass_ffi::BACKGROUND_COLORS
        .iter()
        .map(|color| (*color).to_owned())
        .collect()
}

/// The background blur strengths, weakest first.
#[uniffi::export]
#[must_use]
pub fn background_blurs() -> Vec<f64> {
    cutlass_ffi::BACKGROUND_BLURS.to_vec()
}

/// What fills the canvas around the main pictures.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum Background {
    /// Clear: black shows.
    None,
    /// The project color, `#RRGGBB`.
    Color { color: String },
    /// Every main picture over a blurred copy of itself.
    Blur { blur: f64 },
    /// Every main picture over the drawn background `name`, one of
    /// [`background_designs`].
    Pattern { name: String },
}

/// A drawn background the picker offers.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct BackgroundDesign {
    /// What [`Background::Pattern`] takes, and the tile's label.
    pub name: String,
    /// The picker section it sits in.
    pub group: String,
}

/// Every drawn background, in picker order.
#[uniffi::export]
#[must_use]
pub fn background_designs() -> Vec<BackgroundDesign> {
    cutlass_ffi::background_designs()
        .into_iter()
        .map(|design| BackgroundDesign {
            name: design.name,
            group: design.group,
        })
        .collect()
}

/// The drawn background `name`, `width` by `height`, for its picker tile.
/// `None` for a name the app does not ship.
#[uniffi::export]
#[must_use]
pub fn background_design_poster(name: String, width: u32, height: u32) -> Option<Frame> {
    let (width, height) = (width.clamp(1, 512), height.clamp(1, 512));
    Some(Frame {
        width,
        height,
        rgba: cutlass_ffi::background_design_poster(&name, width, height)?,
    })
}

impl From<cutlass_ffi::PhoneBackground> for Background {
    fn from(background: cutlass_ffi::PhoneBackground) -> Self {
        match background {
            cutlass_ffi::PhoneBackground::None => Self::None,
            cutlass_ffi::PhoneBackground::Color(color) => Self::Color { color },
            cutlass_ffi::PhoneBackground::Blur(blur) => Self::Blur { blur },
            cutlass_ffi::PhoneBackground::Pattern(name) => Self::Pattern { name },
        }
    }
}

impl From<Background> for cutlass_ffi::PhoneBackground {
    fn from(background: Background) -> Self {
        match background {
            Background::None => Self::None,
            Background::Color { color } => Self::Color(color),
            Background::Blur { blur } => Self::Blur(blur),
            Background::Pattern { name } => Self::Pattern(name),
        }
    }
}

/// Where `speed` sits on the speed scale, 0 to 1.
#[uniffi::export]
#[must_use]
pub fn speed_position(speed: f64) -> f64 {
    cutlass_ffi::speed_position(speed)
}

/// A face text can be set in. `name` is what a clip stores; `label` is for
/// people.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Font {
    pub name: String,
    pub label: String,
}

/// Which of bold, italic and underline every letter of a stretch of a
/// text clip has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct TextPattern {
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
}

/// One axis a text clip's face varies along, for a slider: weight, width
/// and whatever else the face's maker gave it. `tag` names the axis when
/// it is set; `name` is for people.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct FontAxis {
    pub tag: String,
    pub name: String,
    pub min: f64,
    pub default: f64,
    pub max: f64,
    /// Where the clip has its face along the axis.
    pub value: f64,
}

/// A canvas ratio the picker shows. `ratio` is what `set_ratio` takes;
/// `width` and `height` are the frame it gives this project.
#[derive(Clone, Debug, uniffi::Record)]
pub struct CanvasRatio {
    pub ratio: String,
    pub label: String,
    pub width: i32,
    pub height: i32,
    pub chosen: bool,
}

/// A picture clip's box on the canvas, in canvas pixels with y down. The
/// guides say the clip's centre sits on a canvas centre line.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Stage {
    pub canvas_width: f64,
    pub canvas_height: f64,
    pub center_x: f64,
    pub center_y: f64,
    pub width: f64,
    pub height: f64,
    /// Degrees clockwise on screen.
    pub turn: f64,
    pub vertical_guide: bool,
    pub horizontal_guide: bool,
    /// The clip is a title, not a picture.
    pub text: bool,
}

/// A clip's keyframes as timeline times, earliest first, the one under the
/// playhead, and the span between two of them the playhead is in.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Keyframes {
    pub times_us: Vec<i64>,
    /// A keyframe is within a frame of the playhead.
    pub here: bool,
    /// The playhead is in a span between two keyframes, which Graphs eases.
    pub in_span: bool,
    /// The Graphs curve easing that span, or empty for a straight one.
    pub graph: String,
}

impl From<cutlass_ffi::PhoneKeys> for Keyframes {
    fn from(keys: cutlass_ffi::PhoneKeys) -> Self {
        Self {
            times_us: keys.times.iter().map(|time| time.0).collect(),
            here: keys.here.is_some(),
            in_span: keys.span.is_some(),
            graph: keys.graph.unwrap_or_default(),
        }
    }
}

/// A clip's in and out animations, each a preset's resource id and length
/// in microseconds; an empty id is none.
#[derive(uniffi::Record)]
pub struct ClipAnimations {
    pub in_id: String,
    pub in_us: i64,
    pub out_id: String,
    pub out_us: i64,
    /// The loop, which plays the whole clip a round each `loop_us`.
    pub loop_id: String,
    pub loop_us: i64,
    /// The clip's length, which the two share.
    pub length_us: i64,
    /// A title: it takes a loop and the animations that move its letters.
    pub title: bool,
}

impl From<cutlass_ffi::PhoneAnimations> for ClipAnimations {
    fn from(animations: cutlass_ffi::PhoneAnimations) -> Self {
        let side = |side: Option<cutlass_ffi::PhoneAnimation>| {
            side.map_or((String::new(), 0), |side| {
                (side.resource_id, side.duration.0)
            })
        };
        let (in_id, in_us) = side(animations.enter);
        let (out_id, out_us) = side(animations.leave);
        let (loop_id, loop_us) = side(animations.looped);
        Self {
            in_id,
            in_us,
            out_id,
            out_us,
            loop_id,
            loop_us,
            length_us: animations.length.0,
            title: animations.title,
        }
    }
}

/// One animation in the Animations panel.
#[derive(uniffi::Record)]
pub struct AnimationPreset {
    pub name: String,
    /// On the In tab; otherwise on Out.
    pub enter: bool,
    pub id: String,
    /// The length a new one starts with.
    pub duration_us: i64,
}

/// A side of the Animation panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum AnimationSide {
    In,
    Out,
    /// Plays the whole clip, a round at a time; a title's only.
    Loop,
}

impl From<AnimationSide> for cutlass_ffi::AnimationSide {
    fn from(side: AnimationSide) -> Self {
        match side {
            AnimationSide::In => Self::In,
            AnimationSide::Out => Self::Out,
            AnimationSide::Loop => Self::Loop,
        }
    }
}

/// What `side` offers a clip, in order after None; a `title` also takes
/// the animations that move its letters, and alone takes a loop.
#[uniffi::export]
#[must_use]
pub fn animation_choices(side: AnimationSide, title: bool) -> Vec<AnimationPreset> {
    cutlass_ffi::animation_choices(side.into(), title)
        .into_iter()
        .map(|preset| AnimationPreset {
            name: preset.name,
            enter: preset.enter,
            id: preset.resource_id,
            duration_us: preset.duration.0,
        })
        .collect()
}

/// The Animations panel's presets, in its order after None.
#[uniffi::export]
#[must_use]
pub fn animation_presets() -> Vec<AnimationPreset> {
    cutlass_ffi::animation_presets()
        .into_iter()
        .map(|preset| AnimationPreset {
            name: preset.name,
            enter: preset.enter,
            id: preset.resource_id,
            duration_us: preset.duration.0,
        })
        .collect()
}

/// A Graphs curve: its name and its line through the unit square, x the
/// share of time and y the share of the change, y up.
#[derive(Clone, Debug, uniffi::Record)]
pub struct GraphCurve {
    pub name: String,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
}

/// The Graphs panel's curves, in its order after None.
#[uniffi::export]
#[must_use]
pub fn graph_curves() -> Vec<GraphCurve> {
    cutlass_ffi::graphs()
        .into_iter()
        .map(|graph| GraphCurve {
            name: graph.name,
            xs: graph.points.iter().map(|point| point.0).collect(),
            ys: graph.points.iter().map(|point| point.1).collect(),
        })
        .collect()
}

/// One mask of a clip's list, as its keys have it at the time asked for.
/// `shape` is a key from [`mask_shapes`]; `mode` is `add`, `subtract` or
/// `intersect`. The box is in the clip's own frame, -1 to 1 each way with
/// y up; `rotation` is degrees anticlockwise.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ClipMask {
    pub shape: String,
    pub mode: String,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub rotation: f64,
    pub feather: f64,
    pub round: f64,
    pub invert: bool,
    /// Its numbers have keys, so a change keys them at the time shown.
    pub keyed: bool,
    /// What a text mask says.
    pub text: Option<String>,
}

impl From<cutlass_ffi::PhoneMask> for ClipMask {
    fn from(mask: cutlass_ffi::PhoneMask) -> Self {
        Self {
            shape: mask.shape,
            mode: mask.mode,
            x: mask.x,
            y: mask.y,
            width: mask.width,
            height: mask.height,
            rotation: mask.rotation,
            feather: mask.feather,
            round: mask.round,
            invert: mask.invert,
            keyed: mask.keyed,
            text: mask.text,
        }
    }
}

impl From<ClipMask> for cutlass_ffi::PhoneMask {
    fn from(mask: ClipMask) -> Self {
        Self {
            shape: mask.shape,
            mode: mask.mode,
            x: mask.x,
            y: mask.y,
            width: mask.width,
            height: mask.height,
            rotation: mask.rotation,
            feather: mask.feather,
            round: mask.round,
            invert: mask.invert,
            keyed: mask.keyed,
            text: mask.text,
        }
    }
}

/// A mask's handles on the canvas, in canvas pixels with y down. `corners`
/// and `line` are x, y pairs; `line` is empty unless the mask is a line or
/// a mirror. `reach` is how far from a knob a finger still takes it.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct MaskHandles {
    pub canvas_width: f64,
    pub canvas_height: f64,
    pub middle_x: f64,
    pub middle_y: f64,
    pub corners: Vec<f64>,
    pub turn_x: f64,
    pub turn_y: f64,
    pub feather_x: f64,
    pub feather_y: f64,
    pub line: Vec<f64>,
    pub reach: f64,
}

impl From<cutlass_ffi::PhoneMaskHandles> for MaskHandles {
    fn from(handles: cutlass_ffi::PhoneMaskHandles) -> Self {
        Self {
            canvas_width: handles.canvas_width,
            canvas_height: handles.canvas_height,
            middle_x: handles.middle_x,
            middle_y: handles.middle_y,
            corners: handles.corners,
            turn_x: handles.turn_x,
            turn_y: handles.turn_y,
            feather_x: handles.feather_x,
            feather_y: handles.feather_y,
            line: handles.line,
            reach: handles.reach,
        }
    }
}

/// A shape a mask can take: the key `add_mask` takes, and a tile's name.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct MaskShapeChoice {
    pub key: String,
    pub label: String,
}

/// Every mask shape in the order the Mask panel shows them.
#[uniffi::export]
#[must_use]
pub fn mask_shapes() -> Vec<MaskShapeChoice> {
    cutlass_ffi::mask_shapes()
        .into_iter()
        .map(|shape| MaskShapeChoice {
            key: shape.key,
            label: shape.label,
        })
        .collect()
}

impl From<cutlass_ffi::PhoneStage> for Stage {
    fn from(stage: cutlass_ffi::PhoneStage) -> Self {
        Self {
            canvas_width: stage.canvas_width,
            canvas_height: stage.canvas_height,
            center_x: stage.center_x,
            center_y: stage.center_y,
            width: stage.width,
            height: stage.height,
            turn: stage.turn,
            vertical_guide: stage.vertical_guide,
            horizontal_guide: stage.horizontal_guide,
            text: stage.text,
        }
    }
}

/// An effect the picker shows. `id` is what `add_effect` takes, and what
/// `draw_tiles` draws its playing tile from; your own have no tile.
#[derive(Clone, Debug, uniffi::Record)]
pub struct EffectChoice {
    pub id: String,
    pub name: String,
    /// Its shelf category; "Yours" for your own.
    pub category: String,
    /// Saved with "Save as preset"; it can be deleted.
    pub mine: bool,
}

/// A transition the shelf shows. `id` is what `set_transition` takes, and
/// what `draw_tiles` draws its playing tile from.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TransitionChoice {
    pub id: String,
    pub name: String,
    /// The shelf tab it sits under.
    pub category: String,
}

/// A cut between two touching clips on the main row, and its transition.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Cut {
    /// The clip before the cut, which the transition calls take.
    pub outgoing_id: String,
    pub at_us: i64,
    /// The shelf id of its transition; none for a plain cut.
    pub transition: Option<String>,
    /// The transition's name; empty for a plain cut.
    pub name: String,
    /// How long it lasts and the range it can be set to; zero for a
    /// plain cut.
    pub duration_us: i64,
    pub shortest_us: i64,
    pub longest_us: i64,
}

/// A filter the picker shows. `id` is what the filter calls take.
#[derive(Clone, Debug, uniffi::Record)]
pub struct FilterChoice {
    pub id: String,
    pub name: String,
    /// The picker tab it sits under.
    pub category: String,
}

/// One adjust slider and where it stands. `key` is what `set_adjust`
/// takes; `min` is -1, or 0 for a slider that only adds; the top is 1.
#[derive(Clone, Debug, uniffi::Record)]
pub struct AdjustSlider {
    pub key: String,
    pub label: String,
    pub min: f64,
    pub value: f64,
}

/// The filter a clip keeps: its filter layer, the filter, and how strong
/// it is, 0 to 1.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ClipFilter {
    pub layer_id: String,
    pub filter_id: String,
    pub strength: f64,
}

/// What a text clip says, the face it says it in, and how it looks.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TextInfo {
    pub content: String,
    pub face: String,
    pub style: TextStyle,
}

/// How a title looks. A part with an empty color is off. Widths and
/// distances are in ems and hundredths of an em; the rest are 0 to 1.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TextStyle {
    pub size: f64,
    pub color: String,
    pub outline_color: String,
    pub outline_width: f64,
    pub shadow_color: String,
    pub shadow_distance: f64,
    pub shadow_blur: f64,
    pub background_color: String,
    pub background_alpha: f64,
    pub background_round: f64,
    pub glow_color: String,
    pub glow_strength: f64,
    pub glow_range: f64,
    /// Left, center or right (0 to 2), or a vertical column at the top,
    /// middle or bottom (3 to 5).
    pub alignment: i32,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    /// Fractions of the size; 0 is the normal gap.
    pub letter_spacing: f64,
    pub line_spacing: f64,
}

impl From<cutlass_ffi::PhoneTextStyle> for TextStyle {
    fn from(style: cutlass_ffi::PhoneTextStyle) -> Self {
        Self {
            size: style.size,
            color: style.color,
            outline_color: style.outline_color,
            outline_width: style.outline_width,
            shadow_color: style.shadow_color,
            shadow_distance: style.shadow_distance,
            shadow_blur: style.shadow_blur,
            background_color: style.background_color,
            background_alpha: style.background_alpha,
            background_round: style.background_round,
            glow_color: style.glow_color,
            glow_strength: style.glow_strength,
            glow_range: style.glow_range,
            alignment: style.alignment,
            bold: style.bold,
            italic: style.italic,
            underline: style.underline,
            letter_spacing: style.letter_spacing,
            line_spacing: style.line_spacing,
        }
    }
}

/// How a shape looks. Widths, corners and distances are canvas pixels;
/// opacities 0 to 1; colors `#RRGGBB`.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ShapeStyle {
    /// An open line: it has no fill and no corners.
    pub line: bool,
    /// Empty when it has no fill.
    pub fill: String,
    pub fill_opacity: f64,
    /// The outline is off while its width is 0.
    pub stroke: String,
    pub stroke_width: f64,
    pub stroke_opacity: f64,
    /// Solid (0), dashed (1) or dotted (2).
    pub stroke_style: i32,
    pub corners: f64,
    pub corners_max: f64,
    /// The shadow is off while its opacity is 0.
    pub shadow: String,
    pub shadow_opacity: f64,
    pub shadow_distance: f64,
    /// Degrees.
    pub shadow_angle: f64,
}

impl From<cutlass_ffi::PhoneShapeStyle> for ShapeStyle {
    fn from(style: cutlass_ffi::PhoneShapeStyle) -> Self {
        Self {
            line: style.line,
            fill: style.fill,
            fill_opacity: style.fill_opacity,
            stroke: style.stroke,
            stroke_width: style.stroke_width,
            stroke_opacity: style.stroke_opacity,
            stroke_style: style.stroke_style,
            corners: style.corners,
            corners_max: style.corners_max,
            shadow: style.shadow,
            shadow_opacity: style.shadow_opacity,
            shadow_distance: style.shadow_distance,
            shadow_angle: style.shadow_angle,
        }
    }
}

/// One change to a shape's look. See [`ShapeStyle`] for the units.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum ShapeStyleChange {
    /// An empty color takes the fill off.
    Fill {
        color: String,
        opacity: f64,
    },
    /// A width of 0 takes the outline off.
    Stroke {
        color: String,
        width: f64,
        opacity: f64,
        style: i32,
    },
    Corners {
        radius: f64,
    },
    /// An opacity of 0 takes the shadow off.
    Shadow {
        color: String,
        distance: f64,
        angle: f64,
        opacity: f64,
    },
}

impl From<ShapeStyleChange> for cutlass_ffi::ShapeStyleChange {
    fn from(change: ShapeStyleChange) -> Self {
        match change {
            ShapeStyleChange::Fill { color, opacity } => Self::Fill { color, opacity },
            ShapeStyleChange::Stroke {
                color,
                width,
                opacity,
                style,
            } => Self::Stroke {
                color,
                width,
                opacity,
                style,
            },
            ShapeStyleChange::Corners { radius } => Self::Corners(radius),
            ShapeStyleChange::Shadow {
                color,
                distance,
                angle,
                opacity,
            } => Self::Shadow {
                color,
                distance,
                angle,
                opacity,
            },
        }
    }
}

/// The shape panel's slider ends and where a part starts when switched on.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ShapeStyleRanges {
    pub fill_start: String,
    pub stroke_max: f64,
    pub stroke_start: f64,
    pub shadow_distance_max: f64,
    pub shadow_distance_start: f64,
    pub shadow_angle_start: f64,
    pub shadow_opacity_start: f64,
    pub pen_min: f64,
    pub pen_max: f64,
    pub pen_start: f64,
}

/// See [`ShapeStyleRanges`].
#[uniffi::export]
#[must_use]
pub fn shape_style_ranges() -> ShapeStyleRanges {
    let ranges = cutlass_ffi::SHAPE_STYLE_RANGES;
    ShapeStyleRanges {
        fill_start: ranges.fill_start.to_owned(),
        stroke_max: ranges.stroke_max,
        stroke_start: ranges.stroke_start,
        shadow_distance_max: ranges.shadow_distance_max,
        shadow_distance_start: ranges.shadow_start.0,
        shadow_angle_start: ranges.shadow_start.1,
        shadow_opacity_start: ranges.shadow_start.2,
        pen_min: ranges.pen.0,
        pen_max: ranges.pen.1,
        pen_start: ranges.pen.2,
    }
}

/// One change to a title's look. See [`TextStyle`] for the units.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum TextStyleChange {
    Size {
        size: f64,
    },
    Color {
        color: String,
    },
    Outline {
        color: String,
        width: f64,
    },
    Shadow {
        color: String,
        distance: f64,
        blur: f64,
    },
    Background {
        color: String,
        alpha: f64,
        round: f64,
    },
    Glow {
        color: String,
        strength: f64,
        range: f64,
    },
    Align {
        alignment: i32,
    },
    Pattern {
        bold: bool,
        italic: bool,
        underline: bool,
    },
    LetterSpacing {
        spacing: f64,
    },
    LineSpacing {
        spacing: f64,
    },
}

impl From<TextStyleChange> for cutlass_ffi::TextStyleChange {
    fn from(change: TextStyleChange) -> Self {
        match change {
            TextStyleChange::Size { size } => Self::Size(size),
            TextStyleChange::Color { color } => Self::Color(color),
            TextStyleChange::Outline { color, width } => Self::Outline { color, width },
            TextStyleChange::Shadow {
                color,
                distance,
                blur,
            } => Self::Shadow {
                color,
                distance,
                blur,
            },
            TextStyleChange::Background {
                color,
                alpha,
                round,
            } => Self::Background {
                color,
                alpha,
                round,
            },
            TextStyleChange::Glow {
                color,
                strength,
                range,
            } => Self::Glow {
                color,
                strength,
                range,
            },
            TextStyleChange::Align { alignment } => Self::Align(alignment),
            TextStyleChange::Pattern {
                bold,
                italic,
                underline,
            } => Self::Pattern {
                bold,
                italic,
                underline,
            },
            TextStyleChange::LetterSpacing { spacing } => Self::LetterSpacing(spacing),
            TextStyleChange::LineSpacing { spacing } => Self::LineSpacing(spacing),
        }
    }
}

/// A phone tool bar. See [`tool_bar`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum ToolBar {
    Root,
    MainClip,
    OverlayClip,
    AudioClip,
    TextClip,
    FilterClip,
    AdjustClip,
    OtherClip,
    ShapeClip,
    TemplateClip,
    CompoundClip,
    CaptionClip,
    Audio,
    Text,
    Effects,
    Overlay,
    StickerClip,
    /// Clips picked with Multi-select.
    Picked,
    /// The picked clip's sound tools, opened by its Sound tool.
    Sound,
}

/// One tool. Each shell maps it to its own icon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum ToolKind {
    Edit,
    Audio,
    Text,
    Effects,
    Overlay,
    Captions,
    Filters,
    Adjust,
    Stickers,
    AspectRatio,
    Background,
    Split,
    Volume,
    Speed,
    Animations,
    Delete,
    Duplicate,
    Replace,
    Crop,
    Mirror,
    Rotate,
    Reverse,
    Freeze,
    ExtractAudio,
    Fade,
    Opacity,
    Beats,
    Unlink,
    Splice,
    AddOverlay,
    ImportSound,
    Record,
    AddText,
    EditText,
    Draw,
    VideoEffects,
    ShapeStyle,
    Mask,
    Basic,
    Layers,
    MultiSelect,
    /// An effect clip's own sliders and Save as preset.
    EffectSettings,
    /// What an effect clip runs over: every video, the main video or one
    /// overlay.
    EffectTarget,
    ChromaKey,
    Stabilize,
    RemoveBg,
    AiRemove,
    Retouch,
    Tracking,
    Deflicker,
    AutoReframe,
    AutoBeats,
    Template,
    TemplateMark,
    Compound,
    OpenCompound,
    Ungroup,
    CaptionList,
    CaptionPresets,
    TextToSpeech,
    DeselectAll,
    Slip,
    Frameless,
    Sound,
    Normalize,
    FillChannel,
    VoiceChanger,
    ReduceNoise,
    EnhanceVoice,
    IsolateVoice,
}

/// A tool as a bar shows it. `ready` says it works on the phone today;
/// `opens` names the bar it opens instead of acting.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ToolItem {
    pub kind: ToolKind,
    pub label: String,
    pub ready: bool,
    pub opens: Option<ToolBar>,
}

/// The tools on `bar`, in order.
#[uniffi::export]
#[must_use]
pub fn tool_bar(bar: ToolBar) -> Vec<ToolItem> {
    cutlass_ffi::tools(bar_in(bar))
        .iter()
        .map(|tool| ToolItem {
            kind: tool_kind(tool.id),
            label: tool.label.to_owned(),
            ready: tool.ready,
            opens: tool.opens.map(bar_out),
        })
        .collect()
}

fn bar_in(bar: ToolBar) -> cutlass_ffi::Bar {
    use cutlass_ffi::Bar;
    match bar {
        ToolBar::Root => Bar::Root,
        ToolBar::MainClip => Bar::MainClip,
        ToolBar::OverlayClip => Bar::OverlayClip,
        ToolBar::AudioClip => Bar::AudioClip,
        ToolBar::TextClip => Bar::TextClip,
        ToolBar::FilterClip => Bar::FilterClip,
        ToolBar::AdjustClip => Bar::AdjustClip,
        ToolBar::OtherClip => Bar::OtherClip,
        ToolBar::StickerClip => Bar::StickerClip,
        ToolBar::ShapeClip => Bar::ShapeClip,
        ToolBar::TemplateClip => Bar::TemplateClip,
        ToolBar::CompoundClip => Bar::CompoundClip,
        ToolBar::CaptionClip => Bar::CaptionClip,
        ToolBar::Picked => Bar::Picked,
        ToolBar::Audio => Bar::Audio,
        ToolBar::Text => Bar::Text,
        ToolBar::Effects => Bar::Effects,
        ToolBar::Overlay => Bar::Overlay,
        ToolBar::Sound => Bar::Sound,
    }
}

fn bar_out(bar: cutlass_ffi::Bar) -> ToolBar {
    use cutlass_ffi::Bar;
    match bar {
        Bar::Root => ToolBar::Root,
        Bar::MainClip => ToolBar::MainClip,
        Bar::OverlayClip => ToolBar::OverlayClip,
        Bar::AudioClip => ToolBar::AudioClip,
        Bar::TextClip => ToolBar::TextClip,
        Bar::FilterClip => ToolBar::FilterClip,
        Bar::AdjustClip => ToolBar::AdjustClip,
        Bar::OtherClip => ToolBar::OtherClip,
        Bar::StickerClip => ToolBar::StickerClip,
        Bar::ShapeClip => ToolBar::ShapeClip,
        Bar::TemplateClip => ToolBar::TemplateClip,
        Bar::CompoundClip => ToolBar::CompoundClip,
        Bar::CaptionClip => ToolBar::CaptionClip,
        Bar::Picked => ToolBar::Picked,
        Bar::Audio => ToolBar::Audio,
        Bar::Text => ToolBar::Text,
        Bar::Effects => ToolBar::Effects,
        Bar::Overlay => ToolBar::Overlay,
        Bar::Sound => ToolBar::Sound,
    }
}

fn tool_kind(id: cutlass_ffi::ToolId) -> ToolKind {
    use cutlass_ffi::ToolId as T;
    match id {
        T::Edit => ToolKind::Edit,
        T::Audio => ToolKind::Audio,
        T::Text => ToolKind::Text,
        T::Effects => ToolKind::Effects,
        T::Overlay => ToolKind::Overlay,
        T::Captions => ToolKind::Captions,
        T::Filters => ToolKind::Filters,
        T::Adjust => ToolKind::Adjust,
        T::Stickers => ToolKind::Stickers,
        T::AspectRatio => ToolKind::AspectRatio,
        T::Background => ToolKind::Background,
        T::Split => ToolKind::Split,
        T::Volume => ToolKind::Volume,
        T::Speed => ToolKind::Speed,
        T::Animations => ToolKind::Animations,
        T::Delete => ToolKind::Delete,
        T::Duplicate => ToolKind::Duplicate,
        T::Replace => ToolKind::Replace,
        T::Crop => ToolKind::Crop,
        T::Mirror => ToolKind::Mirror,
        T::Rotate => ToolKind::Rotate,
        T::Reverse => ToolKind::Reverse,
        T::Freeze => ToolKind::Freeze,
        T::ExtractAudio => ToolKind::ExtractAudio,
        T::Fade => ToolKind::Fade,
        T::Opacity => ToolKind::Opacity,
        T::Beats => ToolKind::Beats,
        T::Unlink => ToolKind::Unlink,
        T::Splice => ToolKind::Splice,
        T::AddOverlay => ToolKind::AddOverlay,
        T::ImportSound => ToolKind::ImportSound,
        T::Record => ToolKind::Record,
        T::AddText => ToolKind::AddText,
        T::EditText => ToolKind::EditText,
        T::Draw => ToolKind::Draw,
        T::VideoEffects => ToolKind::VideoEffects,
        T::ShapeStyle => ToolKind::ShapeStyle,
        T::Mask => ToolKind::Mask,
        T::Basic => ToolKind::Basic,
        T::Layers => ToolKind::Layers,
        T::MultiSelect => ToolKind::MultiSelect,
        T::EffectSettings => ToolKind::EffectSettings,
        T::EffectTarget => ToolKind::EffectTarget,
        T::ChromaKey => ToolKind::ChromaKey,
        T::Stabilize => ToolKind::Stabilize,
        T::RemoveBg => ToolKind::RemoveBg,
        T::AiRemove => ToolKind::AiRemove,
        T::Retouch => ToolKind::Retouch,
        T::Tracking => ToolKind::Tracking,
        T::Deflicker => ToolKind::Deflicker,
        T::AutoReframe => ToolKind::AutoReframe,
        T::AutoBeats => ToolKind::AutoBeats,
        T::Template => ToolKind::Template,
        T::TemplateMark => ToolKind::TemplateMark,
        T::Compound => ToolKind::Compound,
        T::OpenCompound => ToolKind::OpenCompound,
        T::Ungroup => ToolKind::Ungroup,
        T::CaptionList => ToolKind::CaptionList,
        T::CaptionPresets => ToolKind::CaptionPresets,
        T::TextToSpeech => ToolKind::TextToSpeech,
        T::DeselectAll => ToolKind::DeselectAll,
        T::Slip => ToolKind::Slip,
        T::Frameless => ToolKind::Frameless,
        T::Sound => ToolKind::Sound,
        T::Normalize => ToolKind::Normalize,
        T::FillChannel => ToolKind::FillChannel,
        T::VoiceChanger => ToolKind::VoiceChanger,
        T::ReduceNoise => ToolKind::ReduceNoise,
        T::EnhanceVoice => ToolKind::EnhanceVoice,
        T::IsolateVoice => ToolKind::IsolateVoice,
    }
}

/// One saved project in the launch list. `modified_ms` is milliseconds
/// since 1970.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ProjectSummary {
    pub path: String,
    pub name: String,
    pub duration_us: i64,
    pub modified_ms: i64,
    /// The canvas in pixels, for the shape of the card's picture.
    pub width: i32,
    pub height: i32,
    /// It opens as the template it was made from, not on the timeline.
    pub as_template: bool,
}

/// Lay out the Cutlass folder under `root` and open the process log in it.
///
/// `root` is the one folder everything Cutlass writes lives under: the
/// projects, the cache, the downloads, the proxies, the models, and the
/// logs. A phone passes a folder in its app container, once at launch.
/// Calling it again with the same root changes nothing.
///
/// It also starts opening the GPU on a thread of its own, which takes
/// seconds on a phone, so a project's first picture waits less for it,
/// and reads the downloaded sticker sets onto the sticker shelf and the
/// About page on another.
#[uniffi::export]
pub fn start(root: String) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    cutlass_ffi::start_log(&home.logs()).map_err(|error| EditorError::Failed {
        message: error.to_string(),
    })?;
    cutlass_ffi::guard_gpu_pipelines(&home.gpu_checks());
    cutlass_ffi::warm_up_gpu();
    // The pickers' tiles are drawn live: build what they need early, on a
    // thread of its own, so a picker opens with its tiles ready.
    let _ = std::thread::Builder::new()
        .name("warm tiles".to_owned())
        .spawn(cutlass_ffi::warm_tiles);
    let content = cutlass_ffi::content_library(&home);
    let _ = std::thread::Builder::new()
        .name("sticker sets".to_owned())
        .spawn(move || cutlass_ffi::load_sticker_sets(&content));
    // A copy of a project that the app was ended in the middle of can be
    // gigabytes, which only this gives back.
    let _ = std::thread::Builder::new()
        .name("stopped copies".to_owned())
        .spawn(move || cutlass_ffi::clear_stopped_copies(&home.projects()));
    Ok(())
}

/// The folders in the Cutlass folder at `root` whose files can be
/// downloaded or made again: the cache, the models, the proxies, the logs
/// and the downloaded content. A phone keeps them out of the person's
/// backups, which are for the projects, templates, presets, stickers and
/// settings: the models alone are gigabytes.
#[uniffi::export]
#[must_use]
pub fn folders_made_again(root: String) -> Vec<String> {
    let Ok(home) = Home::at(root) else {
        return Vec::new();
    };
    [
        home.cache(),
        home.models(),
        home.proxies(),
        home.logs(),
        home.content(),
    ]
    .iter()
    .map(|folder| folder.display().to_string())
    .collect()
}

/// The pixels on a side of a picker tile [`draw_tiles`] draws.
#[uniffi::export]
#[must_use]
pub fn tile_side() -> u32 {
    cutlass_ffi::TILE_SIDE
}

/// Each picker tile of `ids` (effect ids from the effects picker, card ids
/// from the transitions picker) as it shows after playing for
/// `elapsed_us`: opaque RGBA, [`tile_side`] square, top row first; empty
/// for one with no picture. It waits for the GPU: call it off the main
/// thread.
#[uniffi::export]
#[must_use]
pub fn draw_tiles(ids: Vec<String>, elapsed_us: i64) -> Vec<Vec<u8>> {
    cutlass_ffi::draw_tiles(&ids, Micros(elapsed_us))
}

/// Draw every bundled effect's card live on this device's GPU, and play
/// grids of them at the preview rate, and say what it cost, one
/// `PREVIEWBENCH` line each. It waits for the GPU: call it off the main
/// thread.
#[uniffi::export]
pub fn bench_live_previews() -> String {
    cutlass_ffi::bench_live_previews()
}

/// A step of getting or using the speech model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum SpeechStage {
    Downloading,
    /// The download is in; Cutlass writes its own smaller file from it.
    Preparing,
    Loading,
    /// This device readies the model for itself before its first use (on
    /// Apple's devices, Core ML compiling Whisper's encoder and checking
    /// it), 15 to 50 s, in its first launch only.
    ReadyingOnDevice,
    Listening,
}

/// Hears the speech model's download or a transcript. `fraction` is how
/// much of the download is in, 0 to 1; returning false stops it, and the
/// next download goes on from what came in.
#[uniffi::export(with_foreign)]
pub trait SpeechProgress: Send + Sync {
    fn stage(&self, stage: SpeechStage);
    fn fraction(&self, done: f32) -> bool;
}

/// The speech model is in the Cutlass folder at `root`.
#[uniffi::export]
#[must_use]
pub fn speech_model_ready(root: String) -> bool {
    Home::at(root).is_ok_and(|home| cutlass_ffi::speech_model_ready(&home))
}

/// What to ask before the speech model downloads.
#[uniffi::export]
#[must_use]
pub fn speech_model_question() -> String {
    cutlass_ffi::SPEECH_MODEL_QUESTION.to_owned()
}

/// Download the speech model into the Cutlass folder at `root` and prepare
/// it. Slow: 2.5 GB, then packing it into the smaller bytes file; call it off
/// the main thread. Stopped, it keeps what came in for the next try.
#[uniffi::export]
pub fn download_speech_model(
    root: String,
    progress: Arc<dyn SpeechProgress>,
) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    let stop = std::sync::atomic::AtomicBool::new(false);
    progress.stage(SpeechStage::Downloading);
    cutlass_ffi::download_speech_model(
        &home,
        &|| stop.load(std::sync::atomic::Ordering::Relaxed),
        &|done| {
            if !progress.fraction(done) {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        },
        &|| progress.stage(SpeechStage::Preparing),
    )?;
    Ok(())
}

/// The projects in the Cutlass folder at `root`, newest first. A missing
/// root lists nothing.
#[uniffi::export]
#[must_use]
pub fn list_projects(root: String) -> Vec<ProjectSummary> {
    let Ok(home) = Home::at(root) else {
        return Vec::new();
    };
    cutlass_ffi::list_projects(&home.projects())
        .into_iter()
        .map(|project| ProjectSummary {
            path: project.path.display().to_string(),
            name: project.name,
            duration_us: project.duration.0,
            modified_ms: project
                .modified
                .duration_since(UNIX_EPOCH)
                .map_or(0, |since| {
                    i64::try_from(since.as_millis()).unwrap_or(i64::MAX)
                }),
            width: project.width,
            height: project.height,
            as_template: project.as_template,
        })
        .collect()
}

/// The picture on the card of the project at `project`: its first frame,
/// the same file the desktop's list shows. It is drawn first when it is
/// missing or older than the project's last save, with text set in the
/// faces in `font_folders`, so call it off the main thread. `None` when the
/// folder holds no project or the picture did not draw.
#[uniffi::export]
#[must_use]
pub fn project_card(project: String, font_folders: Vec<String>) -> Option<String> {
    let folders: Vec<PathBuf> = font_folders.into_iter().map(Into::into).collect();
    cutlass_ffi::project_card(Path::new(&project), &folders).map(|file| file.display().to_string())
}

/// The ratios a new project can start in: the ones the editor offers,
/// Original first, none chosen.
#[uniffi::export]
#[must_use]
pub fn new_project_ratios() -> Vec<CanvasRatio> {
    cutlass_ffi::new_project_ratios()
        .into_iter()
        .map(canvas_ratio)
        .collect()
}

/// [`create_project`] with the canvas in `ratio`, one of
/// [`new_project_ratios`].
#[uniffi::export]
pub fn create_project_in(root: String, ratio: String) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    cutlass_ffi::create_project_in(&home.projects(), &ratio)
        .map(|path| path.display().to_string())
        .map_err(EditorError::from)
}

/// Write a new empty project in the Cutlass folder at `root`, named like the
/// desktop's, and return its folder.
#[uniffi::export]
pub fn create_project(root: String) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    cutlass_ffi::create_project(&home.projects())
        .map(|path| path.display().to_string())
        .map_err(|error| EditorError::from(FfiError::from(error)))
}

/// Give project `project` in the Cutlass folder at `root` the name
/// `name`. Its folder keeps its own name. An empty name is refused.
#[uniffi::export]
pub fn rename_project(root: String, project: String, name: String) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    let project = PathBuf::from(project);
    project_in(&home, &project)?;
    cutlass_ffi::rename_project(&project, &name)
        .map_err(|error| EditorError::from(FfiError::from(error)))
}

/// Copy project `project` in the Cutlass folder at `root`, media and all,
/// as "… copy", and return the copy's folder.
#[uniffi::export]
pub fn duplicate_project(root: String, project: String) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    let project = PathBuf::from(project);
    project_in(&home, &project)?;
    cutlass_ffi::duplicate_project(&project)
        .map(|path| path.display().to_string())
        .map_err(|error| EditorError::from(FfiError::from(error)))
}

/// Delete project `project` in the Cutlass folder at `root` and every file
/// in it. A folder that holds no project is refused.
#[uniffi::export]
pub fn delete_project(root: String, project: String) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    let project = PathBuf::from(project);
    project_in(&home, &project)?;
    cutlass_ffi::delete_project(&project).map_err(|error| EditorError::from(FfiError::from(error)))
}

/// One project template in the gallery. `modified_ms` is milliseconds
/// since 1970.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TemplateSummary {
    pub path: String,
    pub name: String,
    pub category: String,
    pub duration_us: i64,
    /// How many photos or videos it takes, linked ones counted once.
    pub slots: u32,
    /// How many clips it takes, as the clip picker shows them.
    pub clips: u32,
    /// How many of its texts can be changed.
    pub texts: u32,
    /// Whether its music can be swapped.
    pub music: bool,
    pub width: i32,
    pub height: i32,
    pub modified_ms: i64,
}

/// The templates the user saved in the Cutlass folder at `root`, newest
/// first. A missing root lists nothing.
#[uniffi::export]
#[must_use]
pub fn list_templates(root: String) -> Vec<TemplateSummary> {
    let Ok(home) = Home::at(root) else {
        return Vec::new();
    };
    cutlass_ffi::list_templates(&home.templates())
        .into_iter()
        .map(|template| TemplateSummary {
            path: template.path.display().to_string(),
            name: template.name,
            category: template.category,
            duration_us: template.duration.0,
            slots: u32::try_from(template.slots).unwrap_or(u32::MAX),
            clips: u32::try_from(template.clips).unwrap_or(u32::MAX),
            texts: u32::try_from(template.summary.texts).unwrap_or(u32::MAX),
            music: template.summary.music,
            width: template.width,
            height: template.height,
            modified_ms: millis(template.modified),
        })
        .collect()
}

/// Save project `project` in the Cutlass folder at `root` as a template
/// named `name` under `category`, and return the template's folder. A
/// project with no clip marked as a slot is refused.
#[uniffi::export]
pub fn save_as_template(
    root: String,
    project: String,
    name: String,
    category: String,
) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    let project = PathBuf::from(project);
    project_in(&home, &project)?;
    cutlass_ffi::save_as_template(&project, &home.templates(), &name, &category)
        .map(|path| path.display().to_string())
        .map_err(|error| EditorError::from(FfiError::from(error)))
}

/// Start a new project from template `template` in the Cutlass folder at
/// `root`, and return the new project's folder. The project holds one
/// thing: the template as a single closed clip, which is never opened or
/// ungrouped. The template is not changed.
#[uniffi::export]
pub fn use_template(root: String, template: String) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    let template = PathBuf::from(template);
    inside(&home.templates(), &template, "template")?;
    cutlass_ffi::use_template(&template, &home.projects())
        .map(|path| path.display().to_string())
        .map_err(|error| EditorError::from(FfiError::from(error)))
}

/// Delete template `template` in the Cutlass folder at `root`. A folder
/// that holds no template is refused.
#[uniffi::export]
pub fn delete_template(root: String, template: String) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    let template = PathBuf::from(template);
    inside(&home.templates(), &template, "template")?;
    cutlass_ffi::delete_template(&template)
        .map_err(|error| EditorError::from(FfiError::from(error)))
}

fn millis(time: std::time::SystemTime) -> i64 {
    time.duration_since(UNIX_EPOCH).map_or(0, |since| {
        i64::try_from(since.as_millis()).unwrap_or(i64::MAX)
    })
}

/// One line on the About page: a sticker set or a crate the app is built
/// from.
#[derive(Clone, Debug, uniffi::Record)]
pub struct Notice {
    pub title: String,
    pub license: String,
    pub link: String,
}

/// Cutlass's own license, as an SPDX expression.
#[uniffi::export]
#[must_use]
pub fn cutlass_license() -> String {
    cutlass_ffi::PHONE_LICENSE.to_owned()
}

/// Every notice on the About page, sticker sets first.
#[uniffi::export]
#[must_use]
pub fn notices() -> Vec<Notice> {
    cutlass_ffi::phone_notices()
        .into_iter()
        .map(|notice| Notice {
            title: notice.title,
            license: notice.license,
            link: notice.link,
        })
        .collect()
}

/// The license text of notice `index`, word for word.
#[uniffi::export]
#[must_use]
pub fn notice_text(index: u32) -> String {
    cutlass_ffi::notice_text(usize::try_from(index).unwrap_or(usize::MAX))
}

/// The app hears this device. Tests keep the software buffer, so they need
/// no speaker.
fn device_audio() -> cutlass_ffi::AudioHost {
    if cfg!(test) {
        cutlass_ffi::AudioHost::Software
    } else {
        cutlass_ffi::AudioHost::current()
    }
}

fn open_home(root: &str) -> Result<Home, EditorError> {
    // A project closed a moment ago may still be writing.
    cutlass_ffi::settle_saves();
    settings_home(root)
}

/// The Cutlass folder at `root` for a call that reads or writes its
/// settings and no project. It does not wait for the saves being written,
/// so a tap may call it on the main thread.
fn settings_home(root: &str) -> Result<Home, EditorError> {
    Home::open(root).map_err(|error| EditorError::from(FfiError::from(error)))
}

/// A project folder must sit directly in the root's projects folder,
/// named plainly: no `.` or `..` in the path.
fn project_in(home: &Home, project: &Path) -> Result<(), EditorError> {
    inside(&home.projects(), project, "project")
}

/// `path` must sit directly in `folder`, named plainly: no `.` or `..`.
fn inside(folder: &Path, path: &Path, what: &str) -> Result<(), EditorError> {
    let plain = path.components().all(|part| {
        matches!(
            part,
            std::path::Component::Normal(_)
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        )
    });
    if plain && path.parent() == Some(folder) {
        Ok(())
    } else {
        Err(EditorError::Failed {
            message: format!("{} is not a {what} in the Cutlass folder", path.display()),
        })
    }
}

/// One open project.
///
/// Its host lives on a thread of its own. Dropping the editor ends that
/// thread and waits for it, so the host and its sound are gone when the
/// drop returns. The GPU is the process's, opened once for every project,
/// and is never closed: a process that exits cannot tear down the GPU
/// driver while a host is still closing a device on it.
#[derive(uniffi::Object)]
pub struct Editor {
    /// `None` only while the editor is dropped.
    jobs: Option<Sender<Job>>,
    host: Option<JoinHandle<()>>,
    /// The Cutlass folder the project is in, where the speech model is.
    home: Home,
}

impl Drop for Editor {
    fn drop(&mut self) {
        // Closing the queue ends the host's loop, and the host drops.
        self.jobs = None;
        if let Some(host) = self.host.take()
            && host.thread().id() != std::thread::current().id()
        {
            // A host that panicked has dropped already; there is nothing
            // left to wait for.
            let _ = host.join();
        }
    }
}

type Job = Box<dyn FnOnce(&mut PhoneHost) + Send>;

#[uniffi::export]
impl Editor {
    /// Open a project folder in the Cutlass folder at `root`, or create an
    /// empty one when it has no draft. `bundle` is the app's read-only
    /// resources and must be a directory. The cache is the root's.
    #[uniffi::constructor]
    pub fn open(root: String, bundle: String, project: String) -> Result<Arc<Self>, EditorError> {
        let home = open_home(&root)?;
        let project = PathBuf::from(project);
        project_in(&home, &project)?;
        Self::start(home, bundle, move |bundle, cache| {
            if project.join("draft_info.json").is_file() {
                PhoneHost::open(&project, bundle, cache, 0)
            } else {
                PhoneHost::create(&project, "draft", bundle, cache, 0)
            }
        })
    }

    /// Open template `template` in the Cutlass folder at `root` to play it
    /// before it is used. Its folder is never written: a save is refused.
    #[uniffi::constructor]
    pub fn look_at_template(
        root: String,
        bundle: String,
        template: String,
    ) -> Result<Arc<Self>, EditorError> {
        let home = open_home(&root)?;
        let template = PathBuf::from(template);
        inside(&home.templates(), &template, "template")?;
        Self::start(home, bundle, move |bundle, cache| {
            PhoneHost::look_at_template(&template, bundle, cache, 0)
        })
    }

    /// Hear clip `clip_id` with the speech model and language the
    /// settings choose ([`speech_models::speech_choice`]) and place its
    /// words as caption clips lined up with it: one undo step. Slow (about
    /// a third of the clip's length on a mid-range phone with Parakeet):
    /// call it off the main thread. The editor answers other calls
    /// meanwhile, and a clip changed while it was heard is refused.
    /// `progress` hears each stage; [`SpeechProgress::fraction`] is not
    /// called. The model is let go afterwards, so it is not held while the
    /// phone edits.
    pub fn transcribe(
        &self,
        clip_id: String,
        progress: Arc<dyn SpeechProgress>,
    ) -> Result<(), EditorError> {
        let (model, language) = cutlass_ffi::speech_choice(&self.home);
        self.transcribe_with(clip_id, model, language, progress)
    }

    /// Read a picked file, copy it into the project, and add it to the
    /// library. Rust probes it; the phone only hands over the path.
    /// Returns the material id.
    pub fn import(&self, path: String) -> Result<String, EditorError> {
        self.run(move |host| host.import(&PathBuf::from(path)))?
            .map_err(EditorError::from)
    }

    /// [`Self::import`] for an item of the phone's photo library: the
    /// material keeps `library_id`, the library's own id for the item, so
    /// the media browser can mark it as used.
    pub fn import_from_library(
        &self,
        path: String,
        library_id: String,
    ) -> Result<String, EditorError> {
        self.run(move |host| host.import_from_library(&PathBuf::from(path), &library_id))?
            .map_err(EditorError::from)
    }

    /// Where to write a photo library item called `name` straight into
    /// the project, for `import_in_place`; nothing is written.
    pub fn library_destination(&self, name: String) -> Result<String, EditorError> {
        let path = self
            .run(move |host| host.library_destination(&name))?
            .map_err(EditorError::from)?;
        Ok(path.to_string_lossy().into_owned())
    }

    /// The project's file of the photo library item `library_id`, last
    /// changed there at `modified_ms`, for `import_in_place` to bring in
    /// again with no second copy. `None` when it has none that is still
    /// what the item looks like: then write the item as a new one. Ask
    /// before writing, as the date asked with is kept with what is written.
    pub fn library_file(
        &self,
        library_id: String,
        modified_ms: i64,
    ) -> Result<Option<String>, EditorError> {
        let path = self.run(move |host| host.library_file(&library_id, modified_ms))?;
        Ok(path.map(|path| path.to_string_lossy().into_owned()))
    }

    /// Import the library item the phone wrote at `path`, a path from
    /// `library_destination` or `library_file`, without copying it, keeping
    /// `library_id`. A refused new file there is removed. Returns the
    /// material id.
    pub fn import_in_place(&self, path: String, library_id: String) -> Result<String, EditorError> {
        self.run(move |host| host.import_in_place(&PathBuf::from(path), &library_id))?
            .map_err(EditorError::from)
    }

    /// [`Self::replace_file`] with an item of the phone's photo library,
    /// keeping its `library_id`.
    pub fn replace_file_from_library(
        &self,
        clip_id: String,
        path: String,
        library_id: String,
    ) -> Result<(), EditorError> {
        self.run(move |host| {
            host.replace_file_from(&SegmentId::new(clip_id), &PathBuf::from(path), &library_id)
        })?
        .map_err(EditorError::from)
    }

    /// The phone library ids of the photos and videos the project's clips
    /// play now, for the media browser's "in project" marks.
    pub fn library_ids_in_use(&self) -> Result<Vec<String>, EditorError> {
        self.run(|host| host.library_ids_in_use())
    }

    /// Play the picked file at `path` in `clip_id` in place of its media,
    /// keeping the clip's place and edits: one undo step. A picture takes
    /// a photo or video, a sound a sound.
    pub fn replace_file(&self, clip_id: String, path: String) -> Result<(), EditorError> {
        self.run(move |host| host.replace_file(&SegmentId::new(clip_id), &PathBuf::from(path)))?
            .map_err(EditorError::from)
    }

    /// Bring in the sound of the picked video at `path` as a sound in the
    /// library, without its picture. Returns the material id, for `append`.
    pub fn import_sound_of(&self, path: String) -> Result<String, EditorError> {
        self.run(move |host| host.import_sound_of(&PathBuf::from(path)))?
            .map_err(EditorError::from)
    }

    /// Add a library item at the end of its lane. Returns the clip id.
    pub fn append(&self, material_id: String) -> Result<String, EditorError> {
        self.run(move |host| host.append(&material_id))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Add `part` of a library item, or all of it for none, at the end of
    /// its lane. Returns the clip id.
    pub fn append_part(
        &self,
        material_id: String,
        part: Option<library_pick::ClipPart>,
    ) -> Result<String, EditorError> {
        self.run(move |host| host.append_part(&material_id, part.map(Into::into)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Look for faces in `folders` and the folders below them, replacing
    /// any found before.
    pub fn set_font_folders(&self, folders: Vec<String>) -> Result<(), EditorError> {
        let folders: Vec<PathBuf> = folders.into_iter().map(Into::into).collect();
        self.run(move |host| host.set_font_folders(&folders))
    }

    /// The faces text can be set in, by file name.
    pub fn fonts(&self) -> Result<Vec<Font>, EditorError> {
        let fonts = self.run(|host| host.fonts())?;
        Ok(fonts
            .into_iter()
            .map(|font| Font {
                name: font.name,
                label: font.label,
            })
            .collect())
    }

    /// The faces whose names have every word of `query`, in the order
    /// `fonts` gives them; all of them for no words. Case does not
    /// matter.
    pub fn fonts_matching(&self, query: String) -> Result<Vec<Font>, EditorError> {
        let fonts = self.run(move |host| host.fonts_matching(&query))?;
        Ok(fonts
            .into_iter()
            .map(|font| Font {
                name: font.name,
                label: font.label,
            })
            .collect())
    }

    /// Which of bold, italic and underline every letter of a text clip
    /// from `start` up to `end` has, the two counting characters of its
    /// words. `None` when it is no text clip or has no such letters.
    pub fn text_range_pattern(
        &self,
        clip_id: String,
        start: u32,
        end: u32,
    ) -> Result<Option<TextPattern>, EditorError> {
        let pattern = self.run(move |host| {
            host.text_range_pattern(&SegmentId::new(clip_id), start as usize, end as usize)
        })?;
        Ok(pattern.map(|pattern| TextPattern {
            bold: pattern.bold,
            italic: pattern.italic,
            underline: pattern.underline,
        }))
    }

    /// Turn bold, italic or underline on or off for the letters of a text
    /// clip from `start` up to `end`; a part that is `None` stays as it
    /// is. One undo step.
    pub fn set_text_range_pattern(
        &self,
        clip_id: String,
        start: u32,
        end: u32,
        bold: Option<bool>,
        italic: Option<bool>,
        underline: Option<bool>,
    ) -> Result<(), EditorError> {
        let change = cutlass_ffi::PatternChange {
            bold,
            italic,
            underline,
        };
        self.run(move |host| {
            host.set_text_range_pattern(
                &SegmentId::new(clip_id),
                (start as usize, end as usize),
                change,
            )
        })?
        .map_err(EditorError::from)
    }

    /// The axes a text clip's face varies along, each with where the
    /// clip has it; none for a face that does not vary.
    pub fn text_font_axes(&self, clip_id: String) -> Result<Vec<FontAxis>, EditorError> {
        let axes = self.run(move |host| host.text_font_axes(&SegmentId::new(clip_id)))?;
        Ok(axes
            .into_iter()
            .map(|axis| FontAxis {
                tag: axis.tag,
                name: axis.name,
                min: axis.min,
                default: axis.default,
                max: axis.max,
                value: axis.value,
            })
            .collect())
    }

    /// Move a text clip's face to `value` along the axis `tag`, the other
    /// axes staying where they are. Changes made while `live` join one
    /// undo step, so a slider drag is one step; its last change passes
    /// `live` false.
    pub fn set_text_font_axis(
        &self,
        clip_id: String,
        tag: String,
        value: f64,
        live: bool,
    ) -> Result<(), EditorError> {
        self.run(move |host| host.set_text_font_axis(&SegmentId::new(clip_id), &tag, value, live))?
            .map_err(EditorError::from)
    }

    /// Add `content` at `at_us` in `face`, or in the first face when `face`
    /// is empty, as one undo step. Returns the new clip's id.
    pub fn add_text(
        &self,
        content: String,
        face: String,
        at_us: i64,
    ) -> Result<String, EditorError> {
        self.run(move |host| host.add_text(&content, &face, Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Type into a title as the words change. With no `clip_id`, the first
    /// words that are not blank add one at `at_us` in `face`. The whole
    /// typing is one undo step; blank words change nothing. Returns the
    /// clip, or nothing when none has been added yet.
    pub fn type_text(
        &self,
        clip_id: Option<String>,
        content: String,
        face: String,
        at_us: i64,
    ) -> Result<Option<String>, EditorError> {
        self.run(move |host| {
            let clip = clip_id.map(SegmentId::new);
            host.type_text(clip.as_ref(), &content, &face, Micros(at_us))
        })?
        .map(|id| id.map(|id| id.as_str().to_owned()))
        .map_err(EditorError::from)
    }

    /// Add the effect `effect_id` at `at_us` over everything below it, as
    /// one undo step. Returns the new clip's id.
    pub fn add_effect(&self, effect_id: String, at_us: i64) -> Result<String, EditorError> {
        self.run(move |host| host.add_effect(&effect_id, Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Run effect `effect_id` over the picture clip `clip_id` alone, for
    /// its span. One undo step. Returns the effect clip's id.
    pub fn add_clip_effect(
        &self,
        clip_id: String,
        effect_id: String,
    ) -> Result<String, EditorError> {
        self.run(move |host| host.add_clip_effect(&SegmentId::new(clip_id), &effect_id))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Give the picture clip `clip_id` the filter `filter_id`, swapping out
    /// the one it kept, or take it off with an empty id; a filter layer
    /// swaps in place. One undo step. Returns the new layer's id.
    pub fn set_clip_filter(
        &self,
        clip_id: String,
        filter_id: String,
    ) -> Result<Option<String>, EditorError> {
        self.run(move |host| host.set_clip_filter(&SegmentId::new(clip_id), &filter_id))?
            .map(|id| id.map(|id| id.as_str().to_owned()))
            .map_err(EditorError::from)
    }

    /// Put the filter layer `filter_id` at `at_us`, over every picture
    /// below it. One undo step. Returns the layer's id.
    pub fn add_filter(&self, filter_id: String, at_us: i64) -> Result<String, EditorError> {
        self.run(move |host| host.add_filter(&filter_id, Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Set how strongly a filter, effect or adjustment works, 0 to 1. One
    /// undo step.
    pub fn set_strength(&self, clip_id: String, value: f64) -> Result<(), EditorError> {
        self.edit(move |host| host.set_strength(&SegmentId::new(clip_id), value))
    }

    /// Put an adjustment layer at `at_us`, its sliders at zero. One undo
    /// step. Returns the layer's id.
    pub fn add_adjustment(&self, at_us: i64) -> Result<String, EditorError> {
        self.run(move |host| host.add_adjustment(Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Put sticker `sticker_id` at `at_us` on the first sticker row with
    /// room, else a new one. One undo step. Returns the clip's id.
    pub fn add_sticker(&self, sticker_id: String, at_us: i64) -> Result<String, EditorError> {
        self.run(move |host| host.add_sticker(&sticker_id, Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Your own stickers, kept in the Cutlass folder for every project.
    #[must_use]
    pub fn own_stickers(&self) -> Vec<OwnStickerChoice> {
        cutlass_ffi::phone_own_stickers(&self.home.stickers())
            .into_iter()
            .map(|sticker| OwnStickerChoice {
                file_name: sticker.file_name,
                name: sticker.name,
                path: sticker.path,
                lottie: sticker.lottie,
            })
            .collect()
    }

    /// Keep the file at `path` as your own sticker. Returns its name.
    pub fn import_own_sticker(&self, path: String) -> Result<String, EditorError> {
        cutlass_ffi::import_own_sticker(&self.home.stickers(), Path::new(&path))
            .map_err(EditorError::from)
    }

    /// Delete your own sticker `file_name`. Projects keep their copy.
    pub fn remove_own_sticker(&self, file_name: String) -> Result<(), EditorError> {
        cutlass_ffi::remove_own_sticker(&self.home.stickers(), &file_name)
            .map_err(EditorError::from)
    }

    /// Your own Lottie sticker `file_name`, `side` pixels square.
    #[must_use]
    pub fn own_sticker_poster(&self, file_name: String, side: u32) -> Option<Frame> {
        let picture = cutlass_ffi::own_sticker_poster(&self.home.stickers(), &file_name, side)?;
        Some(Frame {
            width: picture.width,
            height: picture.height,
            rgba: picture.rgba,
        })
    }

    /// Put your own sticker `file_name` at `at_us` as `add_sticker` puts a
    /// shipped one. One undo step. Returns the clip's id.
    pub fn add_own_sticker(&self, file_name: String, at_us: i64) -> Result<String, EditorError> {
        let folder = self.home.stickers();
        self.run(move |host| host.add_own_sticker(&folder, &file_name, Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Put shape `shape_id` at `at_us` on the first sticker row with room,
    /// else a new one. One undo step. Returns the clip's id.
    pub fn add_shape(&self, shape_id: String, at_us: i64) -> Result<String, EditorError> {
        self.run(move |host| host.add_shape(&shape_id, Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Put a freehand stroke through `trace` at `at_us` as a smooth line on
    /// a sticker row, `color` (`#RRGGBB`) and `width` canvas pixels wide.
    /// One undo step. Returns the clip's id.
    pub fn draw_stroke(
        &self,
        trace: Vec<CanvasPoint>,
        at_us: i64,
        color: String,
        width: f64,
    ) -> Result<String, EditorError> {
        let trace: Vec<[f64; 2]> = trace.into_iter().map(|point| [point.x, point.y]).collect();
        self.run(move |host| host.draw_stroke(&trace, Micros(at_us), &color, width))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// How a shape clip looks, or `None` when it is not a shape.
    pub fn shape_style(&self, clip_id: String) -> Result<Option<ShapeStyle>, EditorError> {
        let style = self.run(move |host| host.shape_style(&SegmentId::new(clip_id)))?;
        Ok(style.map(ShapeStyle::from))
    }

    /// Change how a shape looks. Changes made while `live` join one undo
    /// step, so a slider drag is one step; its last change passes `live`
    /// false, and so does a single tap.
    pub fn style_shape(
        &self,
        clip_id: String,
        change: ShapeStyleChange,
        live: bool,
    ) -> Result<(), EditorError> {
        self.run(move |host| host.style_shape(&SegmentId::new(clip_id), change.into(), live))?
            .map_err(EditorError::from)
    }

    /// The cuts between touching clips on the main row, earliest first.
    pub fn cuts(&self) -> Result<Vec<Cut>, EditorError> {
        self.run(|host| cuts_of(host))
    }

    /// Put transition `transition_id` on the cut after `outgoing_id`,
    /// fitted to the clips; one there already is swapped. One undo step.
    pub fn set_transition(
        &self,
        outgoing_id: String,
        transition_id: String,
    ) -> Result<(), EditorError> {
        self.edit(move |host| host.set_transition(&SegmentId::new(outgoing_id), &transition_id))
    }

    /// Make the transition after `outgoing_id` last `duration_us`, held to
    /// its range. One undo step.
    pub fn set_transition_length(
        &self,
        outgoing_id: String,
        duration_us: i64,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_transition_length(&SegmentId::new(outgoing_id), Micros(duration_us))
        })
    }

    /// Copy the transition after `outgoing_id` to every other cut of the
    /// main row, each fitted to its clips. One undo step.
    pub fn transition_everywhere(&self, outgoing_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.transition_everywhere(&SegmentId::new(outgoing_id)))
    }

    /// Take the transition off the cut after `outgoing_id`. One undo step.
    pub fn remove_transition(&self, outgoing_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.remove_transition(&SegmentId::new(outgoing_id)))
    }

    /// Set adjust slider `key` of a picture clip or an adjustment layer to
    /// `value`. One undo step.
    pub fn set_adjust(&self, clip_id: String, key: String, value: f64) -> Result<(), EditorError> {
        self.edit(move |host| host.set_adjust(&SegmentId::new(clip_id), &key, value))
    }

    /// Every adjust slider of `clip_id`, or `None` for a clip that has
    /// none.
    pub fn adjust_sliders(
        &self,
        clip_id: String,
    ) -> Result<Option<Vec<AdjustSlider>>, EditorError> {
        let sliders = self.run(move |host| host.adjust_sliders(&SegmentId::new(clip_id)))?;
        Ok(sliders.map(|sliders| {
            sliders
                .into_iter()
                .map(|slider| AdjustSlider {
                    key: slider.key,
                    label: slider.label,
                    min: slider.min,
                    value: slider.value,
                })
                .collect()
        }))
    }

    /// The filter `clip_id` keeps, or a filter layer's own.
    pub fn clip_filter(&self, clip_id: String) -> Result<Option<ClipFilter>, EditorError> {
        let kept = self.run(move |host| host.clip_filter(&SegmentId::new(clip_id)))?;
        Ok(kept.map(|kept| ClipFilter {
            layer_id: kept.segment_id.as_str().to_owned(),
            filter_id: kept.filter_id,
            strength: kept.strength,
        }))
    }

    /// Bring in a subtitle file (SRT or LRC, by the extension of
    /// `file_name`) whose `text` the phone read, as captions on a new
    /// subtitle lane: one undo step.
    pub fn import_subtitles(&self, file_name: String, text: String) -> Result<(), EditorError> {
        self.run(move |host| host.import_subtitles(&file_name, &text))?
            .map_err(EditorError::from)
    }

    /// [`Self::import_subtitles`] with the picked file at `path`: Rust
    /// reads it, in UTF-8, UTF-16 or Windows-1252, and refuses one over
    /// 8 MB.
    pub fn import_subtitle_file(&self, path: String) -> Result<(), EditorError> {
        self.run(move |host| host.import_subtitle_file(&PathBuf::from(path)))?
            .map_err(EditorError::from)
    }

    /// Change what a text clip says, as one undo step.
    pub fn set_text(&self, clip_id: String, content: String) -> Result<(), EditorError> {
        self.run(move |host| host.set_text(&SegmentId::new(clip_id), &content))?
            .map_err(EditorError::from)
    }

    /// Set a text clip in `face`, as one undo step.
    pub fn set_text_font(&self, clip_id: String, face: String) -> Result<(), EditorError> {
        self.run(move |host| host.set_text_font(&SegmentId::new(clip_id), &face))?
            .map_err(EditorError::from)
    }

    /// Change how a title looks. Changes made while `live` join one undo
    /// step, so a slider drag is one step; its last change passes `live`
    /// false, and so does a single tap.
    pub fn style_text(
        &self,
        clip_id: String,
        change: TextStyleChange,
        live: bool,
    ) -> Result<(), EditorError> {
        self.run(move |host| host.style_text(&SegmentId::new(clip_id), change.into(), live))?
            .map_err(EditorError::from)
    }

    /// What a text clip says, or `None` when it is not a text clip.
    pub fn text(&self, clip_id: String) -> Result<Option<TextInfo>, EditorError> {
        let text = self.run(move |host| host.text(&SegmentId::new(clip_id)))?;
        Ok(text.map(|text| TextInfo {
            content: text.content,
            face: text.face,
            style: text.style.into(),
        }))
    }

    /// The rows to draw, top first.
    pub fn lanes(&self) -> Result<Vec<Lane>, EditorError> {
        self.run(|host| lanes_of(host))
    }

    /// How `clip_id` stands at `at_us`, for its clip tools. `None` when no
    /// row holds it.
    pub fn clip_state(
        &self,
        clip_id: String,
        at_us: i64,
    ) -> Result<Option<ClipState>, EditorError> {
        let state =
            self.run(move |host| host.clip_state(&SegmentId::new(clip_id), Micros(at_us)))?;
        Ok(state.map(ClipState::from))
    }

    /// Flip the picture left to right, or back. One undo step.
    pub fn toggle_mirror(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.toggle_mirror(&SegmentId::new(clip_id)))
    }

    /// Turn the picture a quarter turn clockwise. One undo step.
    pub fn turn(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.turn(&SegmentId::new(clip_id)))
    }

    /// Play the clip backward, or forward again. One undo step.
    pub fn toggle_reverse(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.toggle_reverse(&SegmentId::new(clip_id)))
    }

    /// Crop the video to its middle at `ratio`, or show the whole frame
    /// for an empty ratio. One undo step.
    pub fn set_crop(&self, clip_id: String, ratio: String) -> Result<(), EditorError> {
        self.edit(move |host| host.set_crop(&SegmentId::new(clip_id), &ratio))
    }

    /// Make the picture `opacity` solid, 0 to 1. One undo step.
    pub fn set_opacity(&self, clip_id: String, opacity: f64) -> Result<(), EditorError> {
        self.edit(move |host| host.set_opacity(&SegmentId::new(clip_id), opacity))
    }

    /// Fade the clip in and out over these lengths. One undo step.
    pub fn set_fade(
        &self,
        clip_id: String,
        fade_in_us: i64,
        fade_out_us: i64,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_fade(
                &SegmentId::new(clip_id),
                Micros(fade_in_us),
                Micros(fade_out_us),
            )
        })
    }

    /// Put a copy of the clip right after it. Returns the copy.
    pub fn duplicate(&self, clip_id: String) -> Result<String, EditorError> {
        self.run(move |host| host.duplicate(&SegmentId::new(clip_id)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Remove the clips picked with Multi-select. One undo step.
    pub fn remove_clips(&self, clip_ids: Vec<String>) -> Result<(), EditorError> {
        let ids: Vec<SegmentId> = clip_ids.into_iter().map(SegmentId::new).collect();
        self.run(move |host| host.remove_clips(&ids))?
            .map_err(EditorError::from)
    }

    /// Copy the picked clips to just after the last of them, keeping the
    /// gaps between them. One undo step. Returns the copies.
    pub fn duplicate_clips(&self, clip_ids: Vec<String>) -> Result<Vec<String>, EditorError> {
        let ids: Vec<SegmentId> = clip_ids.into_iter().map(SegmentId::new).collect();
        self.run(move |host| host.duplicate_clips(&ids))?
            .map(|copies| copies.iter().map(|id| id.as_str().to_owned()).collect())
            .map_err(EditorError::from)
    }

    /// Hold the video's frame at `at_us` as a still there. Returns the still.
    pub fn freeze(&self, clip_id: String, at_us: i64) -> Result<String, EditorError> {
        self.run(move |host| host.freeze(&SegmentId::new(clip_id), Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Put the video's sound on a clip of its own. One undo step.
    pub fn extract_audio(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.extract_audio(&SegmentId::new(clip_id)))
    }

    /// Give the video its own sound back. One undo step.
    pub fn recover_audio(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.recover_audio(&SegmentId::new(clip_id)))
    }

    /// Mark a beat at `at_us` on a sound clip, or take that beat off.
    pub fn toggle_beat(&self, clip_id: String, at_us: i64) -> Result<(), EditorError> {
        self.edit(move |host| host.toggle_beat(&SegmentId::new(clip_id), Micros(at_us)))
    }

    /// Move a picture from another row onto main. One undo step.
    pub fn to_main(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.to_main(&SegmentId::new(clip_id)))
    }

    /// Put a library picture at `at_us` on a row above main. Returns the clip.
    pub fn add_overlay(&self, material_id: String, at_us: i64) -> Result<String, EditorError> {
        self.run(move |host| host.add_overlay(&material_id, Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Put `part` of a library picture, or all of it for none, at `at_us`
    /// on a row above main. Returns the clip.
    pub fn add_overlay_part(
        &self,
        material_id: String,
        at_us: i64,
        part: Option<library_pick::ClipPart>,
    ) -> Result<String, EditorError> {
        self.run(move |host| {
            host.add_overlay_part(&material_id, Micros(at_us), part.map(Into::into))
        })?
        .map(|id| id.as_str().to_owned())
        .map_err(EditorError::from)
    }

    /// Whether clips on other rows go with the main clip they sit on.
    pub fn linkage_enabled(&self) -> Result<bool, EditorError> {
        self.run(|host| host.linkage_enabled())
    }

    /// Turn linkage on or off. Not an undo step; kept with the project.
    pub fn set_linkage_enabled(&self, on: bool) -> Result<(), EditorError> {
        self.edit(move |host| host.set_linkage_enabled(on))
    }

    /// Mute or unmute a row. One undo step.
    pub fn set_row_muted(&self, row_id: String, muted: bool) -> Result<(), EditorError> {
        self.edit(move |host| host.set_row_muted(&cutlass_ffi::TrackId::new(row_id), muted))
    }

    /// Turn the rows `row_ids` off or on from their icons, as one undo
    /// step. Main and a row with no icon are refused.
    pub fn set_rows_off(&self, row_ids: Vec<String>, off: bool) -> Result<(), EditorError> {
        self.edit(move |host| {
            let ids: Vec<_> = row_ids.into_iter().map(cutlass_ffi::TrackId::new).collect();
            host.set_rows_off(&ids, off)
        })
    }

    /// The tool bar for `clip_id` while it is selected, or `None` for an id
    /// no row holds.
    pub fn clip_bar(&self, clip_id: String) -> Result<Option<ToolBar>, EditorError> {
        let bar = self.run(move |host| host.clip_bar(&SegmentId::new(clip_id)))?;
        Ok(bar.map(bar_out))
    }

    /// The end of the last clip, in microseconds.
    pub fn duration_us(&self) -> Result<i64, EditorError> {
        self.run(|host| host.draft().duration.0)
    }

    /// Everything a screen redraws after an edit, read in one trip to the
    /// editor's thread: the rows, the cuts, the length, the ratios, the
    /// background, linkage and the cover file. One wait, not seven.
    pub fn snapshot(&self) -> Result<Snapshot, EditorError> {
        self.run(|host| Snapshot {
            lanes: lanes_of(host),
            cuts: cuts_of(host),
            duration_us: host.draft().duration.0,
            ratios: ratios_of(host),
            background: host.background().into(),
            linkage_enabled: host.linkage_enabled(),
            cover_file: host.cover_file().map(|file| file.display().to_string()),
        })
    }

    /// Play from the playhead with sound. An empty project does not play.
    pub fn play(&self) -> Result<(), EditorError> {
        self.run(PhoneHost::play)?.map_err(EditorError::from)
    }

    pub fn pause(&self) -> Result<(), EditorError> {
        self.run(PhoneHost::pause)
    }

    /// Whether the timeline is sliding under a finger or a fling. While it
    /// is, [`Self::present_frame`] shows a clip's last decoded picture
    /// instead of waiting for a far jump to decode, so the strip's reads do
    /// not stand behind it. Set false when the motion ends, then present
    /// again for the exact picture. Does not wait for the editor.
    pub fn set_moving(&self, moving: bool) -> Result<(), EditorError> {
        self.post(move |host| host.set_moving(moving))
    }

    /// Move the playhead to `time_us`, held inside the project. Playing
    /// goes on from there. It does not wait for the editor: a scrub sends
    /// one each screen frame and must not stand behind a picture being
    /// drawn. Calls after it still see the playhead moved, in order.
    pub fn seek(&self, time_us: i64) -> Result<(), EditorError> {
        self.post(move |host| host.seek(Micros(time_us)))
    }

    /// Move a playing playhead by `elapsed_us` with the heard sound and
    /// return it. Call once per screen frame while playing.
    pub fn tick(&self, elapsed_us: i64) -> Result<i64, EditorError> {
        self.run(move |host| host.tick(elapsed_us).0)
    }

    /// Move a playing playhead by `elapsed_us` and draw the picture there,
    /// in one call: play asks once per screen frame, and three calls in a
    /// row would each wait their turn behind the picture before.
    pub fn play_step(&self, elapsed_us: i64) -> Result<PlayStep, EditorError> {
        cutlass_ffi::wait_for_gpu();
        self.run(move |host| {
            let time = host.tick(elapsed_us);
            let frame = host.frame(time).ok().map(|picture| Frame {
                width: picture.width,
                height: picture.height,
                rgba: picture.rgba,
            });
            PlayStep {
                time_us: time.0,
                playing: host.is_playing(),
                frame,
            }
        })
    }

    /// Play stopped at the end, or was never started.
    pub fn is_playing(&self) -> Result<bool, EditorError> {
        self.run(|host| host.is_playing())
    }

    /// Draw pictures no larger than `width` by `height` pixels, the box
    /// the preview shows them in, in screen pixels; zero draws the whole
    /// canvas. A phone shows a 4K canvas in a box a tenth its size.
    pub fn show_preview_at(&self, width: u32, height: u32) -> Result<(), EditorError> {
        self.run(move |host| host.show_preview_at(width, height))
    }

    /// The picture at `time_us`. The first one waits for the GPU to open,
    /// on the calling thread, so the editor answers other calls meanwhile.
    pub fn frame(&self, time_us: i64) -> Result<Frame, EditorError> {
        cutlass_ffi::wait_for_gpu();
        let picture = self
            .run(move |host| host.frame(Micros(time_us)))?
            .map_err(EditorError::from)?;
        Ok(Frame {
            width: picture.width,
            height: picture.height,
            rgba: picture.rgba,
        })
    }

    /// Show the live picture on the `CAMetalLayer` at the address `layer`,
    /// laid out at `width` by `height` pixels, in place of the view attached
    /// before. The caller keeps the layer alive until this returns; it is
    /// held from then on, until [`Self::detach_preview`] or the next attach.
    /// Does not wait for the editor.
    //
    // On Android `layer` is an `ANativeWindow` from the app's
    // `PreviewWindow.acquire`, whose reference this takes over, attached or
    // not. (Kept out of the doc above, which the bindings' checksum covers,
    // so the committed Swift bindings stay valid.)
    pub fn attach_preview(&self, layer: u64, width: u32, height: u32) -> Result<(), EditorError> {
        let screen = preview_screen(layer, width, height)?;
        self.post(move |host| host.attach_screen(Some(screen)))
    }

    /// The attached view was laid out at `width` by `height` pixels. Does
    /// not wait for the editor.
    pub fn resize_preview(&self, width: u32, height: u32) -> Result<(), EditorError> {
        self.post(move |host| host.resize_screen(width, height))
    }

    /// Stop showing on the attached view and let its layer go. Does not
    /// wait for the editor; calls after it see it detached.
    pub fn detach_preview(&self) -> Result<(), EditorError> {
        self.post(|host| host.attach_screen(None))
    }

    /// [`Self::detach_preview`], returning once the view is let go and
    /// nothing draws into it: for a view that goes as soon as the caller
    /// returns, as Android's `Surface` does after `surfaceDestroyed`. Waits
    /// for the editor.
    pub fn release_preview(&self) -> Result<(), EditorError> {
        self.run(|host| host.attach_screen(None))
    }

    /// Give back the memory the project does without while the app is out of
    /// sight: the preview's open clips and pictures, and the filmstrips'.
    /// What is asked for next is read again. Does not wait for the editor,
    /// and does nothing while playing.
    pub fn release_memory(&self) -> Result<(), EditorError> {
        self.post(|host| host.release_memory())
    }

    /// Show the picture at `time_us` on the attached view, as [`Self::frame`]
    /// draws it but never read back. The first one waits for the GPU to
    /// open, on the calling thread.
    pub fn present_frame(&self, time_us: i64) -> Result<Shown, EditorError> {
        cutlass_ffi::wait_for_gpu();
        let (width, height) = self
            .run(move |host| host.present(Micros(time_us)))?
            .map_err(EditorError::from)?;
        Ok(Shown { width, height })
    }

    /// [`Self::play_step`], with the picture shown on the attached view
    /// instead of read back.
    pub fn present_step(&self, elapsed_us: i64) -> Result<PresentStep, EditorError> {
        cutlass_ffi::wait_for_gpu();
        self.run(move |host| {
            let time = host.tick(elapsed_us);
            let shown = host
                .present(time)
                .ok()
                .map(|(width, height)| Shown { width, height });
            PresentStep {
                time_us: time.0,
                playing: host.is_playing(),
                shown,
            }
        })
    }

    /// Cut a clip at `at_us`. Returns the right piece's id.
    pub fn split(&self, clip_id: String, at_us: i64) -> Result<String, EditorError> {
        self.run(move |host| host.split(&SegmentId::new(clip_id), Micros(at_us)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Move a clip to `row` (top is 0) starting near `start_us`, as one undo
    /// step. With `between` set, `row` is the gap above that row (the row
    /// count is under the last) and the clip opens a new row there when its
    /// kind may sit there. A clip with no room on the row under the finger or
    /// the one above of its kind opens a row of its own. It snaps to a cut or
    /// the playhead within `snap_us`. Returns the start it landed on.
    pub fn move_clip(
        &self,
        clip_id: String,
        row: u32,
        between: bool,
        start_us: i64,
        snap_us: i64,
        playhead_us: i64,
    ) -> Result<i64, EditorError> {
        let drag = Drag {
            row,
            time: Micros(start_us),
            snap: Micros(snap_us),
            playhead: Micros(playhead_us),
        };
        self.run(move |host| host.move_clip(&SegmentId::new(clip_id), drag, spot(between)))?
            .map(|start| start.0)
            .map_err(EditorError::from)
    }

    /// Where a clip held at `row` (or the gap above it, with `between`) and
    /// `start_us` would land if let go, as `move_clip` reads it. `None` when
    /// it would miss the rows. Nothing changes.
    pub fn move_landing(
        &self,
        clip_id: String,
        row: u32,
        between: bool,
        start_us: i64,
        snap_us: i64,
        playhead_us: i64,
    ) -> Result<Option<MoveLanding>, EditorError> {
        let drag = Drag {
            row,
            time: Micros(start_us),
            snap: Micros(snap_us),
            playhead: Micros(playhead_us),
        };
        self.run(move |host| host.move_landing(&SegmentId::new(clip_id), drag, spot(between)))?
            .map(|landing| {
                landing.map(|landing| MoveLanding {
                    row: landing.row,
                    opens: landing.opens,
                })
            })
            .map_err(EditorError::from)
    }

    /// Drag a clip's start edge, or its end edge, to `time_us`, as one undo
    /// step. Returns where the edge landed.
    pub fn trim(
        &self,
        clip_id: String,
        start_edge: bool,
        time_us: i64,
        snap_us: i64,
        playhead_us: i64,
    ) -> Result<i64, EditorError> {
        let drag = Drag {
            row: 0,
            time: Micros(time_us),
            snap: Micros(snap_us),
            playhead: Micros(playhead_us),
        };
        self.run(move |host| host.trim(&SegmentId::new(clip_id), start_edge, drag))?
            .map(|time| time.0)
            .map_err(EditorError::from)
    }

    /// Remove one clip.
    /// Set a clip's linear gain, as one undo step. Below zero is refused.
    pub fn set_volume(&self, clip_id: String, volume: f64) -> Result<(), EditorError> {
        self.run(move |host| host.set_volume(&SegmentId::new(clip_id), volume))?
            .map_err(EditorError::from)
    }

    /// The box of a picture clip on the canvas at `at_us`, where its
    /// keyframes put it. Other clips have none.
    pub fn stage(&self, clip_id: String, at_us: i64) -> Result<Option<Stage>, EditorError> {
        Ok(self
            .run(move |host| host.stage(&SegmentId::new(clip_id), Micros(at_us)))?
            .map(Stage::from))
    }

    /// The topmost picture clip under the canvas point `(x, y)` at `at_us`.
    pub fn stage_pick(&self, at_us: i64, x: f64, y: f64) -> Result<Option<String>, EditorError> {
        Ok(self
            .run(move |host| host.stage_pick(Micros(at_us), x, y))?
            .map(|id| id.as_str().to_owned()))
    }

    /// Start moving a picture clip on the preview at `at_us`. A clip with
    /// keyframes keys its new pose there.
    pub fn stage_begin(&self, clip_id: String, at_us: i64) -> Result<(), EditorError> {
        self.run(move |host| host.stage_begin(&SegmentId::new(clip_id), Micros(at_us)))?
            .map_err(EditorError::from)
    }

    /// A picture or title clip's keyframes, and whether one is under
    /// `at_us`. Other clips have none.
    pub fn keyframes(&self, clip_id: String, at_us: i64) -> Result<Option<Keyframes>, EditorError> {
        Ok(self
            .run(move |host| host.keyframes(&SegmentId::new(clip_id), Micros(at_us)))?
            .map(Keyframes::from))
    }

    /// Ease the span between keyframes that `at_us` is in along the Graphs
    /// curve `graph`, or make it straight with an empty name. One undo step.
    pub fn ease_keyframes(
        &self,
        clip_id: String,
        at_us: i64,
        graph: String,
    ) -> Result<(), EditorError> {
        let graph = (!graph.is_empty()).then_some(graph);
        self.run(move |host| host.ease_keyframes(&SegmentId::new(clip_id), Micros(at_us), graph))?
            .map_err(EditorError::from)
    }

    /// The picture or title clip's in and out animations, or nil for a clip
    /// that takes none.
    pub fn animations(&self, clip_id: String) -> Result<Option<ClipAnimations>, EditorError> {
        Ok(self
            .run(move |host| host.animations(&SegmentId::new(clip_id)))?
            .map(ClipAnimations::from))
    }

    /// Give the clip the in (`enter`) or out animation `id`, `duration_us`
    /// long, or clear that side with an empty id. One undo step.
    pub fn set_animation(
        &self,
        clip_id: String,
        enter: bool,
        id: String,
        duration_us: i64,
    ) -> Result<(), EditorError> {
        let id = (!id.is_empty()).then_some(id);
        self.run(move |host| {
            host.set_animation(&SegmentId::new(clip_id), enter, id, Micros(duration_us))
        })?
        .map_err(EditorError::from)
    }

    /// Give the clip `side`'s animation `id`, `duration_us` long (a loop's
    /// is one round), or clear that side with an empty id. One undo step.
    pub fn set_animation_on(
        &self,
        clip_id: String,
        side: AnimationSide,
        id: String,
        duration_us: i64,
    ) -> Result<(), EditorError> {
        let id = (!id.is_empty()).then_some(id);
        self.run(move |host| {
            host.set_animation_on(
                &SegmentId::new(clip_id),
                side.into(),
                id,
                Micros(duration_us),
            )
        })?
        .map_err(EditorError::from)
    }

    /// The keyframe button: remove the keyframe under `at_us`, else key the
    /// clip there. One undo step.
    pub fn toggle_keyframe(&self, clip_id: String, at_us: i64) -> Result<(), EditorError> {
        self.run(move |host| host.toggle_keyframe(&SegmentId::new(clip_id), Micros(at_us)))?
            .map_err(EditorError::from)
    }

    /// Place the clip `(shift_x, shift_y)` canvas pixels from where the
    /// gesture started, `pinch` times its size, turned `turn` degrees
    /// clockwise. The whole gesture is one undo step.
    pub fn stage_move(
        &self,
        shift_x: f64,
        shift_y: f64,
        pinch: f64,
        turn: f64,
    ) -> Result<Stage, EditorError> {
        self.run(move |host| host.stage_move(shift_x, shift_y, pinch, turn))?
            .map(Stage::from)
            .map_err(EditorError::from)
    }

    /// [`Self::stage_move`] without waiting for the editor: a finger on
    /// the preview sends one each screen frame, and none should stand
    /// behind a picture being drawn. Read the box with [`Self::stage`]; a
    /// later call, ending the gesture among them, runs after it.
    pub fn stage_drag(
        &self,
        shift_x: f64,
        shift_y: f64,
        pinch: f64,
        turn: f64,
    ) -> Result<(), EditorError> {
        self.post(move |host| {
            // A gesture already ended has nothing to move.
            let _ = host.stage_move(shift_x, shift_y, pinch, turn);
        })
    }

    /// End the preview gesture.
    pub fn stage_end(&self) -> Result<(), EditorError> {
        self.run(PhoneHost::stage_end)
    }

    /// `clip_id`'s clip masks, or with `color` its colour masks, in order,
    /// each as its keys have it at `at_us`.
    pub fn masks(
        &self,
        clip_id: String,
        color: bool,
        at_us: i64,
    ) -> Result<Vec<ClipMask>, EditorError> {
        let masks =
            self.run(move |host| host.masks(&SegmentId::new(clip_id), color, Micros(at_us)))?;
        Ok(masks.into_iter().map(ClipMask::from).collect())
    }

    /// Where the handles of the mask at `index` are on the canvas at
    /// `at_us`; `None` when there is no such mask or the clip is not shown.
    pub fn mask_handles(
        &self,
        clip_id: String,
        color: bool,
        index: u32,
        at_us: i64,
    ) -> Result<Option<MaskHandles>, EditorError> {
        let handles = self.run(move |host| {
            host.mask_handles(&SegmentId::new(clip_id), color, index, Micros(at_us))
        })?;
        Ok(handles.map(MaskHandles::from))
    }

    /// Put a new mask of `shape`, a key from [`mask_shapes`], at the end of
    /// the list, and give back its place. One undo step.
    pub fn add_mask(
        &self,
        clip_id: String,
        color: bool,
        shape: String,
        at_us: i64,
    ) -> Result<u32, EditorError> {
        self.run(move |host| host.add_mask(&SegmentId::new(clip_id), color, &shape, Micros(at_us)))?
            .map_err(EditorError::from)
    }

    /// Make the mask at `index` into `mask` at `at_us`; a keyed mask is
    /// keyed there. Changes made while `live` join one undo step, so a
    /// slider drag is one step; its last change passes `live` false.
    pub fn edit_mask(
        &self,
        clip_id: String,
        color: bool,
        index: u32,
        at_us: i64,
        mask: ClipMask,
        live: bool,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.edit_mask(
                &SegmentId::new(clip_id),
                color,
                index,
                Micros(at_us),
                &mask.into(),
                live,
            )
        })
    }

    /// Take the mask at `index` off. One undo step.
    pub fn remove_mask(&self, clip_id: String, color: bool, index: u32) -> Result<(), EditorError> {
        self.edit(move |host| host.remove_mask(&SegmentId::new(clip_id), color, index))
    }

    /// Move the mask at `from` to `to` in the list. One undo step.
    pub fn move_mask(
        &self,
        clip_id: String,
        color: bool,
        from: u32,
        to: u32,
    ) -> Result<(), EditorError> {
        self.edit(move |host| host.move_mask(&SegmentId::new(clip_id), color, from, to))
    }

    /// Spell the text mask at `index` `text`. One undo step.
    pub fn set_mask_text(
        &self,
        clip_id: String,
        color: bool,
        index: u32,
        text: String,
    ) -> Result<(), EditorError> {
        self.edit(move |host| host.set_mask_text(&SegmentId::new(clip_id), color, index, &text))
    }

    /// Paint, or with `erase` rub out, a stroke `size` canvas pixels wide
    /// through the canvas points `trace` (x, y pairs) on the brush mask at
    /// `index`. One undo step.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_mask(
        &self,
        clip_id: String,
        color: bool,
        index: u32,
        at_us: i64,
        trace: Vec<f64>,
        size: f64,
        erase: bool,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.paint_mask(
                &SegmentId::new(clip_id),
                color,
                index,
                Micros(at_us),
                &trace,
                cutlass_ffi::PhoneBrush { size, erase },
            )
        })
    }

    /// Make the pen mask at `index` the outline through the canvas points
    /// `corners` (x, y pairs), closed on the first. One undo step.
    pub fn draw_mask_outline(
        &self,
        clip_id: String,
        color: bool,
        index: u32,
        at_us: i64,
        corners: Vec<f64>,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.draw_mask_outline(
                &SegmentId::new(clip_id),
                color,
                index,
                Micros(at_us),
                &corners,
            )
        })
    }

    /// Take hold of the handle of the mask at `index` under canvas point
    /// `(x, y)` at `at_us`; `false` when none is there.
    pub fn mask_begin(
        &self,
        clip_id: String,
        color: bool,
        index: u32,
        at_us: i64,
        x: f64,
        y: f64,
    ) -> Result<bool, EditorError> {
        self.run(move |host| {
            host.mask_begin(&SegmentId::new(clip_id), color, index, Micros(at_us), x, y)
        })?
        .map_err(EditorError::from)
    }

    /// Move the handle taken hold of to canvas point `(x, y)`. The whole
    /// drag is one undo step.
    pub fn mask_drag(&self, x: f64, y: f64) -> Result<ClipMask, EditorError> {
        self.run(move |host| host.mask_drag(x, y))?
            .map(ClipMask::from)
            .map_err(EditorError::from)
    }

    /// End the mask drag.
    pub fn mask_end(&self) -> Result<(), EditorError> {
        self.run(PhoneHost::mask_end)
    }

    /// The canvas ratios, Original first.
    pub fn ratios(&self) -> Result<Vec<CanvasRatio>, EditorError> {
        self.run(|host| ratios_of(host))
    }

    /// What fills the canvas around the main pictures.
    pub fn background(&self) -> Result<Background, EditorError> {
        Ok(self.run(|host| host.background())?.into())
    }

    /// Fill the canvas around the main pictures, as one undo step.
    pub fn set_background(&self, background: Background) -> Result<(), EditorError> {
        let background = cutlass_ffi::PhoneBackground::from(background);
        self.run(move |host| host.set_background(&background))?
            .map_err(EditorError::from)
    }

    /// Give the canvas a ratio from [`Self::ratios`], as one undo step.
    pub fn set_ratio(&self, ratio: String) -> Result<(), EditorError> {
        self.run(move |host| host.set_ratio(&ratio))?
            .map_err(EditorError::from)
    }

    /// Play a clip at a constant speed, as one undo step. Its length follows.
    pub fn set_speed(&self, clip_id: String, speed: f64) -> Result<(), EditorError> {
        self.run(move |host| host.set_speed(&SegmentId::new(clip_id), speed))?
            .map_err(EditorError::from)
    }

    /// Put a main clip at `place` in the main row's order, counted from zero
    /// without it, as one undo step.
    pub fn reorder(&self, clip_id: String, place: u32) -> Result<(), EditorError> {
        self.run(move |host| host.reorder(&SegmentId::new(clip_id), place))?
            .map_err(EditorError::from)
    }

    /// Ruler ticks from `from_us` through `to_us` at `pixel_size` points per
    /// microsecond.
    pub fn ruler(
        &self,
        pixel_size: f64,
        from_us: i64,
        to_us: i64,
    ) -> Result<Vec<Tick>, EditorError> {
        let ticks = self.run(move |host| host.ruler(pixel_size, Micros(from_us), Micros(to_us)))?;
        Ok(ticks
            .into_iter()
            .map(|tick| Tick {
                time_us: tick.time.0,
                major: tick.major,
                label: tick.label,
            })
            .collect())
    }

    /// `pixel_size` times `factor`, held inside what the cut and a row
    /// `lane_width` points wide allow.
    pub fn zoom(&self, pixel_size: f64, factor: f64, lane_width: f64) -> Result<f64, EditorError> {
        self.run(move |host| host.zoom(pixel_size, factor, lane_width))
    }

    /// Filmstrip tiles, `height` points tall, for the picture clips that
    /// meet `from_us` to `to_us`. Pictures not stored yet are asked for.
    pub fn film(
        &self,
        from_us: i64,
        to_us: i64,
        pixel_size: f64,
        height: f64,
    ) -> Result<Vec<Film>, EditorError> {
        let films =
            self.run(move |host| host.film(Micros(from_us), Micros(to_us), pixel_size, height))?;
        Ok(films
            .into_iter()
            .map(|film| Film {
                clip_id: film.id.as_str().to_owned(),
                tiles: film
                    .tiles
                    .into_iter()
                    .map(|tile| Tile {
                        left: tile.left,
                        width: tile.width,
                        key: tile.key,
                        ready: tile.ready,
                    })
                    .collect(),
            })
            .collect())
    }

    /// Where dragging the start or end edge of `clip_id` to `time_us` would
    /// land it, and the clip's filmstrip tiles from `from_us` to `to_us` as
    /// that trim would leave it, from the clip's left edge then. Nothing is
    /// recorded. No tiles when the clip shows no pictures there.
    #[allow(clippy::too_many_arguments)]
    pub fn trim_film(
        &self,
        clip_id: String,
        start_edge: bool,
        time_us: i64,
        playhead_us: i64,
        from_us: i64,
        to_us: i64,
        pixel_size: f64,
        height: f64,
    ) -> Result<TrimFilm, EditorError> {
        let drag = Drag {
            row: 0,
            time: Micros(time_us),
            snap: Micros(0),
            playhead: Micros(playhead_us),
        };
        let (edge, film) = self.run(move |host| {
            host.trim_film(
                &SegmentId::new(clip_id),
                start_edge,
                drag,
                Micros(from_us),
                Micros(to_us),
                pixel_size,
                height,
            )
        })??;
        Ok(TrimFilm {
            edge_us: edge.0,
            tiles: film.map_or_else(Vec::new, |film| {
                film.tiles
                    .into_iter()
                    .map(|tile| Tile {
                        left: tile.left,
                        width: tile.width,
                        key: tile.key,
                        ready: tile.ready,
                    })
                    .collect()
            }),
        })
    }

    /// The waveforms of the clips with sound from `from_us` to `to_us`.
    pub fn waves(
        &self,
        from_us: i64,
        to_us: i64,
        pixel_size: f64,
    ) -> Result<Vec<Wave>, EditorError> {
        let waves = self.run(move |host| host.waves(Micros(from_us), Micros(to_us), pixel_size))?;
        Ok(waves
            .into_iter()
            .map(|wave| Wave {
                clip_id: wave.id.as_str().to_owned(),
                first: wave.first,
                levels: wave.levels,
                under_picture: wave.under_picture,
                muted: wave.muted,
                ready: wave.ready,
            })
            .collect())
    }

    /// The stored pictures of the tiles named in `keys`, each with its
    /// name; names not stored yet are left out. One call for a window's
    /// tiles, where one call each stood in line behind the preview.
    pub fn thumbs(&self, keys: Vec<String>) -> Result<Vec<NamedFrame>, EditorError> {
        let pictures = self.run(move |host| host.thumbs(&keys))?;
        Ok(pictures
            .into_iter()
            .map(|(key, picture)| NamedFrame {
                key,
                frame: Frame {
                    width: picture.width,
                    height: picture.height,
                    rgba: picture.rgba,
                },
            })
            .collect())
    }

    /// The picture of a tile [`Self::film`] named, once stored.
    pub fn thumb(&self, key: String) -> Result<Option<Frame>, EditorError> {
        let picture = self.run(move |host| host.thumb(&key))?;
        Ok(picture.map(|picture| Frame {
            width: picture.width,
            height: picture.height,
            rgba: picture.rgba,
        }))
    }

    /// Write the whole cut to `path` as an MP4, `short_side` pixels on its
    /// short side: one of [`export_sides`]. Play stops first. `progress`
    /// hears each picture on the editor's own thread and stops the export
    /// by returning false; a stopped or failed export leaves no file. Every
    /// other call waits until it is done.
    pub fn export(
        &self,
        path: String,
        short_side: u32,
        progress: Arc<dyn ExportProgress>,
    ) -> Result<Exported, EditorError> {
        self.export_with(
            path,
            ExportOptions {
                short_side,
                frame_rate: 0,
                quality: ExportQuality::Recommended,
            },
            progress,
        )
    }

    /// Write the whole cut to `path` as an MP4 at the size, frame rate and
    /// quality `options` asks for. Otherwise as [`Self::export`].
    pub fn export_with(
        &self,
        path: String,
        options: ExportOptions,
        progress: Arc<dyn ExportProgress>,
    ) -> Result<Exported, EditorError> {
        cutlass_ffi::wait_for_gpu();
        let exported = self.run(move |host| {
            host.export_with(&PathBuf::from(path), options.into(), &mut |done, total| {
                progress.progress(done, total)
            })
        })??;
        Ok(Exported {
            path: exported.path.to_string_lossy().into_owned(),
            frames: exported.frames,
            width: exported.width,
            height: exported.height,
        })
    }

    pub fn remove(&self, clip_id: String) -> Result<(), EditorError> {
        self.run(move |host| host.remove(&SegmentId::new(clip_id)))?
            .map_err(EditorError::from)
    }

    pub fn undo(&self) -> Result<(), EditorError> {
        self.run(|host| host.undo().map(|_| ()))?
            .map_err(EditorError::from)
    }

    pub fn redo(&self) -> Result<(), EditorError> {
        self.run(|host| host.redo().map(|_| ()))?
            .map_err(EditorError::from)
    }

    /// Write the draft into the project folder, on a thread of its own:
    /// the call does not wait for the disk. A write that failed is answered
    /// by the next save, or by [`Self::settle`]. Closing the project waits
    /// for the last write.
    pub fn save(&self) -> Result<(), EditorError> {
        self.run(PhoneHost::save_soon)?.map_err(EditorError::from)
    }

    /// Wait until every save is on the disk, and answer the last one that
    /// failed, if none has been told of it. For a screen that lets go of
    /// the project: after its last save there is no other to answer. Call
    /// it off the main thread.
    pub fn settle(&self) -> Result<(), EditorError> {
        // The wait is on the caller's thread, not the editor's: a slow disk
        // holds up no seek, edit or frame. Said here and not above, as the
        // words above are copied into the Kotlin and Swift bindings, which
        // CI builds again and compares with the committed ones.
        let saves = self.run(|host| host.settling())?;
        saves.settle().map_err(EditorError::from)
    }
}

impl Editor {
    /// Start the thread a project lives on, with the host `open` answers
    /// given the bundle and the cache.
    fn start(
        home: Home,
        bundle: String,
        open: impl FnOnce(&Path, &Path) -> Result<PhoneHost, FfiError> + Send + 'static,
    ) -> Result<Arc<Self>, EditorError> {
        let cache = home.cache();
        let looks = home.text_presets_file();
        let effect_presets = home.effect_presets();
        let speech_home = home.clone();
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (opened, answer) = mpsc::sync_channel(1);
        let host = std::thread::Builder::new()
            .name("cutlass-editor".to_owned())
            .spawn(move || {
                cutlass_ffi::serve_the_interface();
                let bundle = PathBuf::from(bundle);
                let mut host = match open(&bundle, &cache) {
                    Ok(mut host) => {
                        host.open_audio(device_audio());
                        host.keep_looks_file(looks);
                        host.keep_effects_folder(effect_presets);
                        let _ = opened.send(Ok(()));
                        host
                    }
                    Err(error) => {
                        let _ = opened.send(Err(EditorError::from(error)));
                        return;
                    }
                };
                // The loop ends when the editor is dropped.
                while let Ok(job) = inbox.recv() {
                    job(&mut host);
                }
            })
            .map_err(|error| EditorError::Failed {
                message: error.to_string(),
            })?;
        answer.recv().map_err(|_| closed())??;
        Ok(Arc::new(Self {
            jobs: Some(jobs),
            host: Some(host),
            home: speech_home,
        }))
    }
}

impl Editor {
    /// Run an edit on the host's thread and turn its failure into a message.
    fn edit(
        &self,
        job: impl FnOnce(&mut PhoneHost) -> Result<(), FfiError> + Send + 'static,
    ) -> Result<(), EditorError> {
        self.run(job)?.map_err(EditorError::from)
    }

    /// Run `job` on the host's thread and wait for its answer.
    /// Send `job` to the editor's thread without waiting for it. Jobs run
    /// in the order they are sent, so a later call sees what it did.
    fn post(&self, job: impl FnOnce(&mut PhoneHost) + Send + 'static) -> Result<(), EditorError> {
        self.jobs
            .as_ref()
            .ok_or_else(closed)?
            .send(Box::new(job))
            .map_err(|_| closed())
    }

    fn run<T: Send + 'static>(
        &self,
        job: impl FnOnce(&mut PhoneHost) -> T + Send + 'static,
    ) -> Result<T, EditorError> {
        let name = cutlass_ffi::timing::short_name(std::any::type_name_of_val(&job));
        let sent = std::time::Instant::now();
        let (reply, answer) = mpsc::sync_channel(1);
        self.jobs
            .as_ref()
            .ok_or_else(closed)?
            .send(Box::new(move |host| {
                cutlass_ffi::timing::record(("queue wait", name), sent.elapsed());
                let _timer = cutlass_ffi::timing::Timer::start(("call", name));
                let _ = reply.send(job(host));
            }))
            .map_err(|_| closed())?;
        let answer = answer.recv().map_err(|_| closed());
        cutlass_ffi::timing::record(("caller blocked", name), sent.elapsed());
        answer
    }
}

/// The view at `layer` the preview is shown on.
#[cfg(target_vendor = "apple")]
fn preview_screen(
    layer: u64,
    width: u32,
    height: u32,
) -> Result<Box<dyn cutlass_ffi::Screen>, EditorError> {
    let screen = cutlass_ffi::LayerScreen::retain(layer, width, height).ok_or_else(|| {
        EditorError::Failed {
            message: "the preview view is not a Metal layer".to_owned(),
        }
    })?;
    Ok(Box::new(screen))
}

/// The `ANativeWindow` at `layer`, from the shell's `PreviewWindow.acquire`,
/// the preview is shown on. Its reference is let go if this fails.
#[cfg(target_os = "android")]
fn preview_screen(
    layer: u64,
    width: u32,
    height: u32,
) -> Result<Box<dyn cutlass_ffi::Screen>, EditorError> {
    let screen = cutlass_ffi::WindowScreen::adopt(layer, width, height).ok_or_else(|| {
        EditorError::Failed {
            message: "the preview view has no window".to_owned(),
        }
    })?;
    Ok(Box::new(screen))
}

#[cfg(not(any(target_vendor = "apple", target_os = "android")))]
fn preview_screen(
    _layer: u64,
    _width: u32,
    _height: u32,
) -> Result<Box<dyn cutlass_ffi::Screen>, EditorError> {
    Err(EditorError::Failed {
        message: "this phone shows the preview as a picture".to_owned(),
    })
}

fn closed() -> EditorError {
    EditorError::Failed {
        message: "the project is closed".to_owned(),
    }
}

fn lanes_of(host: &PhoneHost) -> Vec<Lane> {
    host.lanes()
        .into_iter()
        .map(|lane| Lane {
            id: lane.track_id.as_str().to_owned(),
            kind: lane_kind(lane.kind),
            main: lane.main,
            group: lane.group.map(RowGroup::from),
            locked: lane.locked,
            muted: lane.muted,
            off: lane.off,
            clips: lane
                .clips
                .into_iter()
                .map(|clip| Clip {
                    id: clip.id.as_str().to_owned(),
                    name: clip.name,
                    start_us: clip.start.0,
                    duration_us: clip.duration.0,
                    volume: clip.volume,
                    speed: clip.speed,
                    beats_us: clip.beats.iter().map(|beat| beat.0).collect(),
                })
                .collect(),
        })
        .collect()
}

fn cuts_of(host: &PhoneHost) -> Vec<Cut> {
    host.cuts()
        .into_iter()
        .map(|cut| Cut {
            outgoing_id: cut.outgoing_id.as_str().to_owned(),
            at_us: cut.at.0,
            transition: cut.transition,
            name: cut.name,
            duration_us: cut.duration.0,
            shortest_us: cut.shortest.0,
            longest_us: cut.longest.0,
        })
        .collect()
}

fn ratios_of(host: &PhoneHost) -> Vec<CanvasRatio> {
    host.ratios().into_iter().map(canvas_ratio).collect()
}

fn canvas_ratio(ratio: cutlass_ffi::PhoneRatio) -> CanvasRatio {
    CanvasRatio {
        ratio: ratio.ratio,
        label: ratio.label,
        width: ratio.width,
        height: ratio.height,
        chosen: ratio.chosen,
    }
}

fn lane_kind(kind: cutlass_ffi::TrackType) -> LaneKind {
    use cutlass_ffi::TrackType;
    match kind {
        TrackType::Video => LaneKind::Video,
        TrackType::Audio => LaneKind::Audio,
        TrackType::Text => LaneKind::Text,
        TrackType::Sticker => LaneKind::Sticker,
        TrackType::Effect => LaneKind::Effect,
        TrackType::Filter => LaneKind::Filter,
        TrackType::Adjust => LaneKind::Adjust,
        _ => LaneKind::Other,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, mpsc};

    use super::{
        Editor, LaneKind, create_project, delete_project, delete_template, duplicate_project,
        list_projects, list_templates, rename_project, save_as_template, start, use_template,
    };

    #[test]
    fn a_reader_of_the_timing_lines_can_wait_for_them() {
        // The waiting itself is tested in cutlass-ffi, against a held log.
        // Here: the call is there for a phone's benchmark, and with a log
        // nobody holds it comes back saying the lines are written.
        assert!(super::timing_written(10_000));
    }

    #[test]
    fn what_can_be_made_again_is_named_for_a_phone_to_keep_out_of_backups() {
        let temp = Temp::new();
        let root = PathBuf::from(temp.root());
        let home = cutlass_ffi::Home::at(&root).unwrap();
        let folders: Vec<PathBuf> = super::folders_made_again(temp.root())
            .into_iter()
            .map(PathBuf::from)
            .collect();
        // Model weights, thumbnails and renders, proxies, logs, sticker sets.
        let names: Vec<_> = folders
            .iter()
            .map(|folder| folder.strip_prefix(&root).unwrap().to_owned())
            .collect();
        assert_eq!(
            names,
            ["Cache", "Models", "Proxies", "Logs", "Content"].map(PathBuf::from)
        );
        assert!(folders.contains(&home.models()));
        assert!(home.thumbnails().starts_with(&folders[0]));
        // What a person made stays in the backup: none of it is in, or is,
        // a folder left out.
        for kept in [
            home.projects(),
            home.templates(),
            home.stickers(),
            home.fonts(),
            home.settings_file(),
            home.text_presets_file(),
            home.colour_presets_file(),
            home.effect_presets(),
            home.downloads(),
        ] {
            assert!(
                !folders.iter().any(|folder| kept.starts_with(folder)),
                "{}",
                kept.display()
            );
        }
        assert_ne!(folders[0], root);
        // A root that is not a whole path names nothing.
        assert!(super::folders_made_again("Cutlass".to_owned()).is_empty());
    }

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("cutlass-bindings-{}-{n}", std::process::id()));
            std::fs::create_dir_all(path.join("bundle")).unwrap();
            Self(path)
        }

        fn root(&self) -> String {
            self.0.join("Cutlass").display().to_string()
        }

        fn bundle(&self) -> String {
            self.0.join("bundle").display().to_string()
        }

        fn project(&self) -> String {
            self.0
                .join("Cutlass/Projects/project")
                .display()
                .to_string()
        }

        fn open(&self) -> Arc<Editor> {
            Editor::open(self.root(), self.bundle(), self.project()).unwrap()
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn pattern() -> String {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../engine/fixtures/pattern.png")
            .display()
            .to_string()
    }

    #[test]
    fn a_snapshot_reads_what_the_single_calls_read() {
        let temp = Temp::new();
        let editor = temp.open();
        let empty = editor.snapshot().unwrap();
        assert!(empty.lanes.iter().all(|lane| lane.clips.is_empty()));
        assert!(empty.cuts.is_empty());
        assert_eq!(empty.duration_us, 0);
        assert_eq!(empty.cover_file, None);

        let first = editor.append(editor.import(pattern()).unwrap()).unwrap();
        editor.append(editor.import(pattern()).unwrap()).unwrap();
        editor.set_linkage_enabled(true).unwrap();
        editor.set_ratio("1:1".to_owned()).unwrap();
        let snapshot = editor.snapshot().unwrap();
        let ids = |lanes: &[super::Lane]| {
            lanes
                .iter()
                .flat_map(|lane| lane.clips.iter().map(|clip| clip.id.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&snapshot.lanes), ids(&editor.lanes().unwrap()));
        assert_eq!(ids(&snapshot.lanes).len(), 2);
        assert_eq!(snapshot.cuts.len(), editor.cuts().unwrap().len());
        assert_eq!(snapshot.cuts[0].outgoing_id, first);
        assert_eq!(snapshot.duration_us, editor.duration_us().unwrap());
        let ratios = |ratios: &[super::CanvasRatio]| {
            ratios
                .iter()
                .map(|ratio| (ratio.ratio.clone(), ratio.width, ratio.height, ratio.chosen))
                .collect::<Vec<_>>()
        };
        assert_eq!(ratios(&snapshot.ratios), ratios(&editor.ratios().unwrap()));
        assert!(
            snapshot
                .ratios
                .iter()
                .any(|ratio| ratio.chosen && ratio.ratio == "1:1")
        );
        assert_eq!(snapshot.background, editor.background().unwrap());
        assert!(snapshot.linkage_enabled);
        assert_eq!(snapshot.cover_file, editor.cover_file().unwrap());
    }

    #[test]
    fn a_snapshot_after_a_refused_edit_shows_the_project_unchanged() {
        let temp = Temp::new();
        let editor = temp.open();
        editor.append(editor.import(pattern()).unwrap()).unwrap();
        let before = editor.snapshot().unwrap();
        assert!(editor.split("nothing".to_owned(), 0).is_err());
        let after = editor.snapshot().unwrap();
        assert_eq!(after.duration_us, before.duration_us);
        assert_eq!(after.lanes.len(), before.lanes.len());
        assert_eq!(
            after
                .lanes
                .iter()
                .map(|lane| lane.clips.len())
                .sum::<usize>(),
            1
        );
    }

    #[test]
    fn a_clip_trims_and_moves_and_a_bad_drop_says_why() {
        let temp = Temp::new();
        let editor = temp.open();
        let first = editor.append(editor.import(pattern()).unwrap()).unwrap();
        let second = editor.append(editor.import(pattern()).unwrap()).unwrap();
        let length = editor.lanes().unwrap()[0].clips[0].duration_us;
        let edge = editor
            .trim(second.clone(), false, length + length / 2, 0, 0)
            .unwrap();
        assert_eq!(edge, length + length / 2);
        assert_eq!(editor.duration_us().unwrap(), length + length / 2);
        let start = editor
            .move_clip(first.clone(), 0, false, 10 * length, 0, 0)
            .unwrap();
        let clips = &editor.lanes().unwrap()[0].clips;
        assert_eq!(
            clips.iter().find(|clip| clip.id == first).unwrap().start_us,
            start
        );
        let super::EditorError::Failed { message } =
            editor.move_clip(first, 9, false, 0, 0, 0).unwrap_err();
        assert!(!message.is_empty());
    }

    #[test]
    fn the_clip_tools_cross_the_boundary_and_show_in_the_clip_state() {
        let temp = Temp::new();
        let editor = temp.open();
        let material = editor.import(pattern()).unwrap();
        let clip = editor.append(material.clone()).unwrap();
        let state = editor.clip_state(clip.clone(), 0).unwrap().unwrap();
        assert!(state.picture && state.on_main && !state.mirrored);
        editor.toggle_mirror(clip.clone()).unwrap();
        editor.turn(clip.clone()).unwrap();
        editor.set_crop(clip.clone(), "1:1".to_owned()).unwrap();
        editor.set_opacity(clip.clone(), 0.5).unwrap();
        let state = editor.clip_state(clip.clone(), 0).unwrap().unwrap();
        assert!(state.mirrored);
        assert_eq!((state.rotation, state.crop.as_str()), (270.0, "1:1"));
        assert_eq!(state.opacity, 0.5);
        assert!(super::crop_ratios().contains(&"1:1".to_owned()));

        let copy = editor.duplicate(clip.clone()).unwrap();
        assert_eq!(editor.lanes().unwrap()[0].clips[1].id, copy);
        let over = editor.add_overlay(material, 0).unwrap();
        let lanes = editor.lanes().unwrap();
        assert_eq!(lanes[0].clips[0].id, over);
        let main = lanes.iter().find(|lane| lane.main).unwrap().id.clone();
        editor.set_row_muted(main, true).unwrap();
        assert!(
            editor
                .lanes()
                .unwrap()
                .iter()
                .any(|lane| lane.main && lane.muted)
        );
        editor.set_linkage_enabled(true).unwrap();
        assert!(editor.linkage_enabled().unwrap());
        assert!(
            editor
                .clip_state("nothing".to_owned(), 0)
                .unwrap()
                .is_none()
        );
        assert!(editor.toggle_beat(clip, 0).is_err());
    }

    #[test]
    fn volume_and_speed_show_on_the_clip_and_a_negative_volume_says_why() {
        let temp = Temp::new();
        let editor = temp.open();
        let clip = editor.append(editor.import(pattern()).unwrap()).unwrap();
        let length = editor.duration_us().unwrap();
        editor.set_volume(clip.clone(), 0.25).unwrap();
        editor.set_speed(clip.clone(), 2.0).unwrap();
        let shown = editor.lanes().unwrap()[0].clips[0].clone();
        assert_eq!((shown.volume, shown.speed), (0.25, 2.0));
        assert_eq!(shown.duration_us, length / 2);
        let super::EditorError::Failed { message } = editor.set_volume(clip, -1.0).unwrap_err();
        assert!(message.contains("volume"), "{message}");
        assert_eq!(editor.lanes().unwrap()[0].clips[0].volume, 0.25);
    }

    #[test]
    fn the_strip_reorders_draws_a_ruler_and_fills_a_filmstrip() {
        let temp = Temp::new();
        let editor = temp.open();
        let first = editor.append(editor.import(pattern()).unwrap()).unwrap();
        let second = editor.append(editor.import(pattern()).unwrap()).unwrap();
        editor.reorder(first.clone(), 1).unwrap();
        let ids: Vec<String> = editor.lanes().unwrap()[0]
            .clips
            .iter()
            .map(|clip| clip.id.clone())
            .collect();
        assert_eq!(ids, [second, first.clone()]);
        assert!(editor.reorder("nope".to_owned(), 0).is_err());
        assert_eq!(
            editor.clip_bar(first.clone()).unwrap(),
            Some(super::ToolBar::MainClip)
        );
        assert_eq!(editor.clip_bar("nope".to_owned()).unwrap(), None);

        let size = 0.000_05;
        let ticks = editor.ruler(size, 0, 1_000_000).unwrap();
        assert_eq!(ticks[0].label.as_deref(), Some("00:00"));
        assert_eq!(editor.zoom(size, 2.0, 400.0).unwrap(), size * 2.0);

        let end = editor.duration_us().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let tile = loop {
            let films = editor.film(0, end, size, 40.0).unwrap();
            assert_eq!(films.len(), 2);
            let tile = films[0].tiles[0].clone();
            if tile.ready || std::time::Instant::now() > deadline {
                break tile;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        let frame = editor.thumb(tile.key).unwrap().expect("stored");
        assert_eq!(frame.rgba.len(), (frame.width * frame.height * 4) as usize);
        assert!(editor.thumb("nothing".to_owned()).unwrap().is_none());
    }

    /// Counts what an export hears and stops it after `stop_at` pictures.
    struct Counter {
        heard: AtomicU64,
        stop_at: u64,
    }

    impl super::ExportProgress for Counter {
        fn progress(&self, done: u64, total: u64) -> bool {
            assert!(done <= total);
            self.heard.fetch_add(1, Ordering::Relaxed);
            done < self.stop_at
        }
    }

    /// The iPhone asks after every edit, on its main thread, just after the
    /// edit's save was handed over.
    #[cfg(unix)]
    #[test]
    fn a_model_is_looked_for_while_a_save_is_still_writing() {
        use std::time::Duration;

        let temp = Temp::new();
        let editor = temp.open();
        // A pipe where the save puts its first file: the write waits in the
        // open until something reads it.
        let timelines = PathBuf::from(temp.project()).join("Timelines");
        let timeline = std::fs::read_dir(&timelines)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.join("draft_info.json").is_file())
            .unwrap();
        let pipe = timeline.join(".draft_info.json.saving");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        editor.save().unwrap();

        let (send, answer) = mpsc::channel();
        let root = temp.root();
        std::thread::spawn(move || {
            send.send(crate::ai::ai_model_ready(
                root,
                crate::ai::AiModelKind::Voice,
            ))
        });
        let ready = answer.recv_timeout(Duration::from_secs(5));
        // Let the save go on before anything can fail.
        let written = std::fs::read(&pipe).unwrap();
        assert!(!written.is_empty(), "the save was not waiting");
        drop(editor);
        assert_eq!(ready, Ok(false));
    }

    #[test]
    fn dropping_the_editor_waits_for_its_host_to_close() {
        // The host thread owns the GPU device. A drop that returned before
        // that thread ended let a test process exit while the device was
        // still closing, and the driver's teardown corrupted the heap.
        let temp = Temp::new();
        let editor = temp.open();
        let finished = Arc::new(AtomicBool::new(false));
        let seen = finished.clone();
        editor
            .jobs
            .as_ref()
            .unwrap()
            .send(Box::new(move |_| {
                std::thread::sleep(std::time::Duration::from_millis(200));
                seen.store(true, Ordering::SeqCst);
            }))
            .unwrap();
        let host = editor.host.as_ref().unwrap().thread().id();
        assert_ne!(host, std::thread::current().id());
        drop(editor);
        assert!(finished.load(Ordering::SeqCst));
    }

    /// A tap that starts a tool or picks a model is on the main thread,
    /// often just after an edit whose save is still being written.
    #[cfg(unix)]
    #[test]
    fn a_model_is_looked_for_and_picked_while_a_save_is_still_writing() {
        use std::time::Duration;
        type Tap = Box<dyn FnOnce(String) -> bool + Send>;

        let temp = Temp::new();
        let editor = temp.open();
        // A pipe where the save puts its first file: the write waits in the
        // open until something reads it.
        let timelines = PathBuf::from(temp.project()).join("Timelines");
        let timeline = std::fs::read_dir(&timelines)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.join("draft_info.json").is_file())
            .unwrap();
        let pipe = timeline.join(".draft_info.json.saving");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        editor.save().unwrap();

        let (send, answers) = mpsc::channel();
        let root = temp.root();
        let speech = crate::speech_models::speech_choice(root.clone());
        let mut voice = crate::voice::voice_choice(root.clone());
        voice.speed = 1.5;
        let (picked, wanted) = (speech.clone(), voice.clone());
        let taps: [(&str, Tap); 4] = [
            (
                "ai_model_ready",
                Box::new(|root| !crate::ai::ai_model_ready(root, crate::ai::AiModelKind::Voice)),
            ),
            (
                "set_speech_choice",
                Box::new(move |root| crate::speech_models::set_speech_choice(root, picked).is_ok()),
            ),
            (
                "decline_speech_speedup",
                Box::new(move |root| {
                    crate::speech_models::decline_speech_speedup(root, speech.model).is_ok()
                }),
            ),
            (
                "set_voice_choice",
                Box::new(move |root| crate::voice::set_voice_choice(root, wanted).is_ok()),
            ),
        ];
        // One after the other, as they all write the one settings file.
        let mut waited = Vec::new();
        let mut wrong = Vec::new();
        for (name, tap) in taps {
            let (send, root) = (send.clone(), root.clone());
            std::thread::spawn(move || send.send((name, tap(root))));
            match answers.recv_timeout(Duration::from_secs(5)) {
                Ok((_, true)) => {}
                Ok((name, false)) => wrong.push(name),
                Err(_) => waited.push(name),
            }
        }
        // Let the save go on before anything can fail.
        let written = std::fs::read(&pipe).unwrap();
        assert!(!written.is_empty(), "the save was not waiting");
        drop(editor);
        assert_eq!(waited, [""; 0], "waited for the save");
        assert_eq!(wrong, [""; 0]);
        assert_eq!(crate::voice::voice_choice(root).speed, voice.speed);
    }

    #[test]
    fn the_cut_exports_through_the_binding_and_a_stop_leaves_no_file() {
        let temp = Temp::new();
        let editor = temp.open();
        let movie = temp.0.join("movie.mp4");
        let path = movie.display().to_string();
        let counter = || {
            Arc::new(Counter {
                heard: AtomicU64::new(0),
                stop_at: u64::MAX,
            })
        };
        assert!(editor.export(path.clone(), 720, counter()).is_err());
        editor.append(editor.import(pattern()).unwrap()).unwrap();
        assert!(editor.export(path.clone(), 333, counter()).is_err());

        let stopping = Arc::new(Counter {
            heard: AtomicU64::new(0),
            stop_at: 2,
        });
        let super::EditorError::Failed { message } = editor
            .export(path.clone(), 720, stopping.clone())
            .unwrap_err();
        assert!(message.contains("stopped"), "{message}");
        assert_eq!(stopping.heard.load(Ordering::Relaxed), 2);
        assert!(!movie.exists());

        let all = counter();
        let done = editor.export(path.clone(), 720, all.clone()).unwrap();
        assert_eq!(done.path, path);
        assert_eq!(all.heard.load(Ordering::Relaxed), done.frames);
        assert_eq!(done.width.min(done.height), 720);
        assert!(std::fs::metadata(&movie).unwrap().len() > 0);
        assert_eq!(super::export_sides(), [720, 1080, 2160]);
        assert_eq!(super::export_rates(), [24, 25, 30, 50, 60]);
        // The editor still answers afterwards.
        assert_eq!(editor.lanes().unwrap()[0].clips.len(), 1);
    }

    #[test]
    fn text_crosses_the_boundary_with_its_face() {
        let temp = Temp::new();
        let fonts = temp.0.join("fonts");
        std::fs::create_dir_all(&fonts).unwrap();
        std::fs::copy(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../font/fixtures/sample.ttf"),
            fonts.join("Sample.ttf"),
        )
        .unwrap();
        let editor = temp.open();
        // The families that ship with the program are there before any
        // folder is looked in; a folder's faces join them.
        let shipped = editor.fonts().unwrap().len();
        assert!(shipped > 100, "{shipped} faces");
        editor
            .set_font_folders(vec![fonts.display().to_string()])
            .unwrap();
        let found = editor.fonts().unwrap();
        assert_eq!(found.len(), shipped + 1);
        let sample = editor.fonts_matching("sample".to_owned()).unwrap();
        assert_eq!(sample.len(), 1);
        assert_eq!(sample[0].name, "Sample.ttf");
        assert_eq!(sample[0].label, "Sample");

        let id = editor
            .add_text("A".to_owned(), "Sample.ttf".to_owned(), 0)
            .unwrap();
        let text = editor.text(id.clone()).unwrap().unwrap();
        assert_eq!(text.content, "A");
        assert_eq!(text.face, "Sample.ttf");
        // A stretch of letters takes a pattern of its own, and a face
        // that varies is moved along an axis.
        let plain = super::TextPattern {
            bold: false,
            italic: false,
            underline: false,
        };
        assert_eq!(
            editor.text_range_pattern(id.clone(), 0, 1).unwrap(),
            Some(plain)
        );
        editor
            .set_text_range_pattern(id.clone(), 0, 1, None, Some(true), None)
            .unwrap();
        assert_eq!(
            editor.text_range_pattern(id.clone(), 0, 1).unwrap(),
            Some(super::TextPattern {
                italic: true,
                ..plain
            })
        );
        assert!(editor.text_font_axes(id.clone()).unwrap().is_empty());
        editor
            .set_text_font(id.clone(), "Inter[opsz,wght].ttf".to_owned())
            .unwrap();
        let axes = editor.text_font_axes(id.clone()).unwrap();
        assert_eq!(axes.len(), 2);
        assert_eq!((axes[1].tag.as_str(), axes[1].value), ("wght", 400.0));
        editor
            .set_text_font_axis(id.clone(), "wght".to_owned(), 700.0, false)
            .unwrap();
        assert_eq!(editor.text_font_axes(id.clone()).unwrap()[1].value, 700.0);
        assert!(
            editor
                .set_text_font_axis(id.clone(), "nope".to_owned(), 1.0, false)
                .is_err()
        );
        editor
            .set_text_font(id.clone(), "Sample.ttf".to_owned())
            .unwrap();
        editor.set_text(id.clone(), "AA".to_owned()).unwrap();
        assert_eq!(editor.text(id.clone()).unwrap().unwrap().content, "AA");
        assert!(editor.set_text(id.clone(), String::new()).is_err());
        assert!(
            editor
                .set_text_font(id.clone(), "a/b.ttf".to_owned())
                .is_err()
        );
        assert_eq!(
            editor.clip_bar(id.clone()).unwrap(),
            Some(super::ToolBar::TextClip)
        );
        assert!(editor.text("nope".to_owned()).unwrap().is_none());
    }

    #[test]
    fn every_tool_bar_crosses_the_boundary_and_names_its_tools() {
        use super::{ToolBar, ToolKind, bar_in, bar_out, tool_bar};
        for bar in [
            ToolBar::Root,
            ToolBar::MainClip,
            ToolBar::OverlayClip,
            ToolBar::AudioClip,
            ToolBar::TextClip,
            ToolBar::FilterClip,
            ToolBar::AdjustClip,
            ToolBar::OtherClip,
            ToolBar::StickerClip,
            ToolBar::ShapeClip,
            ToolBar::TemplateClip,
            ToolBar::CompoundClip,
            ToolBar::CaptionClip,
            ToolBar::Picked,
            ToolBar::Audio,
            ToolBar::Text,
            ToolBar::Effects,
            ToolBar::Overlay,
            ToolBar::Sound,
        ] {
            assert_eq!(bar_out(bar_in(bar)), bar);
            assert!(tool_bar(bar).iter().all(|tool| !tool.label.is_empty()));
        }
        let root = tool_bar(ToolBar::Root);
        assert_eq!(root[0].kind, ToolKind::Edit);
        assert!(
            root.iter()
                .any(|tool| tool.kind == ToolKind::Audio && tool.opens == Some(ToolBar::Audio))
        );
    }

    #[test]
    fn the_phone_bars_offer_exactly_the_phones_ai_tools() {
        use super::{ToolBar, tool_bar};
        use cutlass_ffi::{AiDevice, AiTool};
        // The clip bars, and the Sound bar they open.
        let labels: Vec<String> = [
            ToolBar::MainClip,
            ToolBar::OverlayClip,
            ToolBar::AudioClip,
            ToolBar::Sound,
        ]
        .into_iter()
        .flat_map(tool_bar)
        .map(|tool| tool.label)
        .collect();
        for tool in AiTool::ALL {
            assert_eq!(
                labels.iter().any(|label| label == tool.name()),
                AiDevice::Phone.offers(tool),
                "{tool:?}"
            );
        }
    }

    #[test]
    fn the_control_curves_cross_the_boundary() {
        assert_eq!(super::volume_at(0.5), 1.0);
        assert_eq!(super::volume_position(1.0), 0.5);
        assert_eq!(super::speed_at(0.2), 1.0);
        assert_eq!(super::speed_position(100.0), 1.0);
    }

    #[test]
    fn play_ticks_the_playhead_and_pause_holds_it() {
        let temp = Temp::new();
        let editor = temp.open();
        editor.play().unwrap();
        assert!(
            !editor.is_playing().unwrap(),
            "an empty project does not play"
        );
        let material = editor.import(pattern()).unwrap();
        editor.append(material).unwrap();
        let end = editor.duration_us().unwrap();
        editor.play().unwrap();
        assert!(editor.is_playing().unwrap());
        assert_eq!(editor.tick(40_000).unwrap(), 40_000);
        editor.pause().unwrap();
        assert_eq!(editor.tick(40_000).unwrap(), 40_000);
        editor.seek(end + 1).unwrap();
        editor.play().unwrap();
        assert_eq!(editor.tick(0).unwrap(), 0, "play from the end starts over");
        editor.seek(end - 10).unwrap();
        assert_eq!(editor.tick(20).unwrap(), end);
        assert!(!editor.is_playing().unwrap());
    }

    #[test]
    fn a_picked_still_lands_on_main_draws_and_saves() {
        let temp = Temp::new();
        let editor = temp.open();
        let lanes = editor.lanes().unwrap();
        assert_eq!(lanes.len(), 1);
        assert!(lanes[0].main && lanes[0].clips.is_empty());

        let material = editor.import(pattern()).unwrap();
        let clip = editor.append(material).unwrap();
        let lanes = editor.lanes().unwrap();
        assert_eq!(lanes[0].kind, LaneKind::Video);
        assert_eq!(lanes[0].clips[0].id, clip);
        assert_eq!(lanes[0].clips[0].name, "pattern.png");
        assert_eq!(editor.duration_us().unwrap(), 3_000_000);
        let frame = editor.frame(500_000).unwrap();
        assert_eq!(
            frame.rgba.len(),
            frame.width as usize * frame.height as usize * 4
        );

        let right = editor.split(clip.clone(), 300_000).unwrap();
        assert_eq!(editor.lanes().unwrap()[0].clips.len(), 2);
        editor.undo().unwrap();
        assert_eq!(editor.lanes().unwrap()[0].clips.len(), 1);
        editor.redo().unwrap();
        editor.remove(right).unwrap();
        editor.save().unwrap();
        drop(editor);

        let opened = temp.open();
        let clips = &opened.lanes().unwrap()[0].clips;
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].duration_us, 300_000);
    }

    #[test]
    fn with_no_view_attached_nothing_is_shown_and_the_read_back_still_draws() {
        let temp = Temp::new();
        let editor = temp.open();
        let material = editor.import(pattern()).unwrap();
        editor.append(material).unwrap();
        // Address zero is no layer, and nothing is attached.
        assert!(editor.attach_preview(0, 100, 100).is_err());
        assert!(editor.present_frame(500_000).is_err());
        editor.play().unwrap();
        let step = editor.present_step(40_000).unwrap();
        assert_eq!(step.time_us, 40_000);
        assert!(step.playing);
        assert!(step.shown.is_none());
        editor.pause().unwrap();
        editor.resize_preview(10, 10).unwrap();
        editor.detach_preview().unwrap();
        editor.release_preview().unwrap();
        let frame = editor.frame(500_000).unwrap();
        assert!(!frame.rgba.is_empty());
    }

    #[test]
    fn a_refusal_comes_back_as_a_message_and_changes_nothing() {
        let temp = Temp::new();
        let editor = temp.open();
        let error = editor.append("missing".to_owned()).unwrap_err();
        assert_eq!(error.to_string(), "the media is not in the library");
        let notes = temp.0.join("notes.txt");
        std::fs::write(&notes, b"not media").unwrap();
        let error = editor.import(notes.display().to_string()).unwrap_err();
        assert!(
            error.to_string().contains("not a media container"),
            "{error}"
        );
        assert!(editor.frame(-1).is_err());
        assert!(editor.undo().is_err());
        assert_eq!(editor.lanes().unwrap()[0].clips.len(), 0);
    }

    #[test]
    fn a_bundle_that_is_not_a_folder_refuses_open() {
        let temp = Temp::new();
        let error = Editor::open(
            temp.root(),
            temp.0.join("no-bundle").display().to_string(),
            temp.project(),
        );
        assert!(error.is_err());
    }

    #[test]
    fn a_created_project_is_listed_and_opens() {
        let temp = Temp::new();
        let root = temp.root();
        assert!(list_projects(root.clone()).is_empty());
        let made = create_project(root.clone()).unwrap();
        assert!(made.ends_with("Project"));
        let listed = list_projects(root.clone());
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Project");
        assert_eq!(listed[0].path, made);
        assert_eq!(listed[0].duration_us, 0);
        assert!(listed[0].modified_ms > 0);
        assert!(made.starts_with(&format!("{root}/Projects/")));
        let editor = Editor::open(root, temp.bundle(), made).unwrap();
        assert_eq!(editor.duration_us().unwrap(), 0);
        assert!(temp.0.join("Cutlass/Cache/index.json").is_file());
    }

    #[test]
    fn a_last_save_that_fails_is_answered_before_the_project_is_let_go_of() {
        let temp = Temp::new();
        let editor = temp.open();
        editor
            .add_text("kept".to_owned(), String::new(), 0)
            .unwrap();
        editor.save().unwrap();
        editor.settle().unwrap();
        // A file where the project was cannot be written into, as a full
        // disk cannot be written to.
        let (project, aside) = (PathBuf::from(temp.project()), temp.0.join("aside"));
        std::fs::rename(&project, &aside).unwrap();
        std::fs::write(&project, b"in the way").unwrap();
        editor
            .add_text("lost".to_owned(), String::new(), 0)
            .unwrap();
        editor.save().unwrap();
        let error = editor.settle().unwrap_err().to_string();
        assert!(!error.is_empty());
        assert!(editor.settle().is_ok(), "a failure is told once");
        drop(editor);
        // What was saved before it is still there.
        std::fs::remove_file(&project).unwrap();
        std::fs::rename(&aside, &project).unwrap();
        let lanes = temp.open().lanes().unwrap();
        assert_eq!(lanes.iter().map(|lane| lane.clips.len()).sum::<usize>(), 1);
    }

    #[test]
    fn a_job_left_running_cannot_save_over_the_project_opened_again() {
        let temp = Temp::new();
        let texts = |editor: &Editor| -> usize {
            let lanes = editor.lanes().unwrap();
            lanes.iter().map(|lane| lane.clips.len()).sum()
        };
        // The editor a long job keeps alive after its screen is gone.
        let old = temp.open();
        old.add_text("before".to_owned(), String::new(), 0).unwrap();
        old.save().unwrap();
        // The same project opened again and edited three times.
        let new = temp.open();
        assert_eq!(texts(&new), 1);
        for word in ["one", "two", "three"] {
            new.add_text(word.to_owned(), String::new(), 0).unwrap();
            new.save().unwrap();
        }
        // Those edits are on the disk before the job ends: without that
        // the two copies' writing threads race, and the later one's can
        // land last by luck.
        cutlass_ffi::settle_saves();
        // The job ends, adds its result to its old copy and saves it.
        old.add_text("the job's result".to_owned(), String::new(), 0)
            .unwrap();
        let error = old.save().unwrap_err();
        assert!(error.to_string().contains("opened again"), "{error}");
        drop(old);
        drop(new);
        // The later open's edits are on the disk.
        let again = temp.open();
        assert_eq!(texts(&again), 4);
    }

    #[test]
    fn a_job_left_running_cannot_save_a_deleted_project_into_the_next_new_one() {
        let temp = Temp::new();
        let root = temp.root();
        let texts = |editor: &Editor| -> usize {
            let lanes = editor.lanes().unwrap();
            lanes.iter().map(|lane| lane.clips.len()).sum()
        };
        // The editor a long job keeps alive after its screen is gone.
        let made = create_project(root.clone()).unwrap();
        let old = Editor::open(root.clone(), temp.bundle(), made.clone()).unwrap();
        for word in ["one", "two"] {
            old.add_text(word.to_owned(), String::new(), 0).unwrap();
            old.save().unwrap();
        }
        // Its project is deleted at home, and the next new project takes
        // the folder the deleted one had.
        delete_project(root.clone(), made.clone()).unwrap();
        let next = create_project(root.clone()).unwrap();
        assert_eq!(next, made, "the freed folder is the first free name");
        // The job ends and saves its copy of the deleted project.
        old.add_text("the job's result".to_owned(), String::new(), 0)
            .unwrap();
        let error = old.save().unwrap_err();
        assert!(error.to_string().contains("deleted"), "{error}");
        drop(old);
        // The new project is still empty, and saves.
        let new = Editor::open(root.clone(), temp.bundle(), next.clone()).unwrap();
        assert_eq!(texts(&new), 0);
        new.add_text("first".to_owned(), String::new(), 0).unwrap();
        new.save().unwrap();
        drop(new);
        let again = Editor::open(root, temp.bundle(), next).unwrap();
        assert_eq!(texts(&again), 1);
    }

    /// A named pipe where a save's first file is written holds the write
    /// until someone reads it, as a nearly full phone holds one.
    #[cfg(unix)]
    #[test]
    fn waiting_for_a_slow_save_does_not_hold_the_editor() {
        use std::io::Read as _;
        use std::time::Duration;

        let temp = Temp::new();
        let editor = temp.open();
        editor.save().unwrap();
        editor.settle().unwrap();
        let timelines = PathBuf::from(temp.project()).join("Timelines");
        let main = std::fs::read_dir(&timelines)
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let pipe = main.path().join(".draft_info.json.saving");
        let made = std::process::Command::new("mkfifo")
            .arg(&pipe)
            .status()
            .unwrap();
        assert!(made.success());

        editor
            .add_text("slow".to_owned(), String::new(), 0)
            .unwrap();
        editor.save().unwrap();
        let (told, settled) = mpsc::channel();
        let waiting = Arc::clone(&editor);
        let waiter = std::thread::spawn(move || {
            let _ = told.send(waiting.settle());
        });
        assert!(
            settled.recv_timeout(Duration::from_millis(300)).is_err(),
            "the save is still being written"
        );
        // The editor answers and takes edits meanwhile.
        let (answered, answer) = mpsc::channel();
        let asking = Arc::clone(&editor);
        let asker = std::thread::spawn(move || {
            let _ = answered.send(asking.add_text("meanwhile".to_owned(), String::new(), 0));
        });
        let free = answer.recv_timeout(Duration::from_secs(20));
        // Let the write go on, whatever was found, so nothing is left waiting.
        let mut read = Vec::new();
        std::fs::File::open(&pipe)
            .unwrap()
            .read_to_end(&mut read)
            .unwrap();
        waiter.join().unwrap();
        asker.join().unwrap();
        assert!(
            free.is_ok_and(|added| added.is_ok()),
            "the editor waited for the disk"
        );
        assert!(!read.is_empty());
        // How the write ends is the system's: Linux refuses to flush a
        // pipe, a Mac does not. Either way the one who waited is answered.
        assert!(settled.recv_timeout(Duration::from_secs(20)).is_ok());
    }

    #[test]
    fn a_project_starts_in_each_ratio_the_editor_offers() {
        let temp = Temp::new();
        let root = temp.root();
        let offered = super::new_project_ratios();
        assert_eq!(offered[0].ratio, "original");
        assert!(offered.iter().all(|ratio| !ratio.chosen));
        for ratio in &offered {
            let made = super::create_project_in(root.clone(), ratio.ratio.clone()).unwrap();
            let editor = Editor::open(root.clone(), temp.bundle(), made).unwrap();
            let shown = editor.ratios().unwrap();
            let names = |ratios: &[super::CanvasRatio]| {
                ratios
                    .iter()
                    .map(|ratio| (ratio.ratio.clone(), ratio.label.clone()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(names(&shown), names(&offered));
            let chosen: Vec<_> = shown.iter().filter(|ratio| ratio.chosen).collect();
            assert_eq!(chosen.len(), 1);
            assert_eq!(
                (&chosen[0].ratio, chosen[0].width, chosen[0].height),
                (&ratio.ratio, ratio.width, ratio.height)
            );
        }
        let count = list_projects(root.clone()).len();
        assert!(super::create_project_in(root.clone(), "7:3".to_owned()).is_err());
        assert_eq!(list_projects(root).len(), count);
    }

    #[test]
    fn a_project_is_renamed_copied_and_deleted_only_inside_the_root() {
        let temp = Temp::new();
        let root = temp.root();
        let made = create_project(root.clone()).unwrap();
        rename_project(root.clone(), made.clone(), "Trip".to_owned()).unwrap();
        assert!(rename_project(root.clone(), made.clone(), " ".to_owned()).is_err());
        let copy = duplicate_project(root.clone(), made.clone()).unwrap();
        let mut names: Vec<_> = list_projects(root.clone())
            .into_iter()
            .map(|project| project.name)
            .collect();
        names.sort();
        assert_eq!(names, ["Trip", "Trip copy"]);
        delete_project(root.clone(), copy).unwrap();
        assert_eq!(list_projects(root.clone()).len(), 1);
        // Nothing outside the projects folder, or that climbs out of it.
        let projects = format!("{root}/Projects");
        for outside in [
            root.clone(),
            format!("{projects}/.."),
            format!("{projects}/./x"),
        ] {
            assert!(
                delete_project(root.clone(), outside.clone()).is_err(),
                "{outside}"
            );
        }
        assert!(temp.0.join("Cutlass/Projects").is_dir());
    }

    #[test]
    fn a_project_without_slots_is_not_saved_as_a_template() {
        let temp = Temp::new();
        let root = temp.root();
        assert!(list_templates(root.clone()).is_empty());
        let made = create_project(root.clone()).unwrap();
        let Err(error) = save_as_template(root.clone(), made, "Trip".to_owned(), String::new())
        else {
            panic!("a project with no slot was saved");
        };
        assert!(error.to_string().contains("slot"), "{error}");
        assert!(list_templates(root).is_empty());
        assert!(!temp.0.join("Cutlass/Templates/Trip").exists());
    }

    #[test]
    fn a_template_outside_the_templates_folder_is_refused() {
        let temp = Temp::new();
        let root = temp.root();
        let project = create_project(root.clone()).unwrap();
        let templates = format!("{root}/Templates");
        for outside in [
            project.clone(),
            root.clone(),
            format!("{templates}/.."),
            format!("{templates}/./x"),
        ] {
            assert!(
                use_template(root.clone(), outside.clone()).is_err(),
                "{outside}"
            );
            assert!(
                delete_template(root.clone(), outside.clone()).is_err(),
                "{outside}"
            );
            assert!(
                Editor::look_at_template(root.clone(), root.clone(), outside.clone()).is_err(),
                "{outside}"
            );
        }
        assert!(std::path::Path::new(&project).is_dir());
        assert_eq!(list_projects(root).len(), 1);
    }

    #[test]
    fn start_lays_out_the_root_and_writes_the_log_there() {
        let temp = Temp::new();
        // A copy of a project that the app was ended in the middle of.
        let left = temp.0.join("Cutlass/Projects/.copying/1");
        std::fs::create_dir_all(left.join("project/Resources")).unwrap();
        std::fs::write(left.join(".locked"), b"{\"open\":true}").unwrap();
        start(temp.root()).unwrap();
        for folder in [
            "Projects",
            "Cache",
            "Downloads",
            "Proxies",
            "Models",
            "Logs",
        ] {
            assert!(temp.0.join("Cutlass").join(folder).is_dir(), "{folder}");
        }
        assert!(temp.0.join("Cutlass/Logs/cutlass.log").is_file());
        let begun = std::time::Instant::now();
        while left.exists() && begun.elapsed() < std::time::Duration::from_secs(20) {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!left.exists(), "the stopped copy still takes the space");
        start(temp.root()).unwrap();
    }

    #[test]
    fn a_relative_root_is_refused_and_lists_nothing() {
        assert!(start("Cutlass".to_owned()).is_err());
        assert!(create_project("Cutlass".to_owned()).is_err());
        assert!(list_projects("Cutlass".to_owned()).is_empty());
        assert!(!std::path::Path::new("Cutlass").exists());
    }

    #[test]
    fn a_project_outside_the_root_is_refused_and_not_created() {
        let temp = Temp::new();
        for outside in [
            temp.0.join("elsewhere"),
            temp.0.join("Cutlass/Projects/a/nested"),
            temp.0.join("Cutlass/Projects/../escape"),
        ] {
            let path = outside.display().to_string();
            let Err(error) = Editor::open(temp.root(), temp.bundle(), path) else {
                panic!("{} opened", outside.display());
            };
            assert!(error.to_string().contains("not a project"), "{error}");
            assert!(!outside.exists());
        }
    }

    #[test]
    fn a_root_that_is_a_file_cannot_hold_a_project() {
        let temp = Temp::new();
        let file = temp.0.join("not-a-folder");
        std::fs::write(&file, b"x").unwrap();
        let root = file.display().to_string();
        assert!(list_projects(root.clone()).is_empty());
        assert!(create_project(root).is_err());
    }

    struct Hears;

    impl crate::stable::JobProgress for Hears {
        fn fraction(&self, _: f32) -> bool {
            true
        }
    }

    #[test]
    fn a_photos_retouch_is_eight_sliders_keyed_and_reset_through_the_editor() {
        use crate::retouch::{FaceSearch, no_face_message};

        let temp = Temp::new();
        let editor = temp.open();
        let clip = editor.append(editor.import(pattern()).unwrap()).unwrap();
        let retouch = editor.retouch(clip.clone(), 0).unwrap().unwrap();
        let labels: Vec<&str> = retouch.sliders.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "Clear",
                "Smooth",
                "Whitening",
                "Clear blemishes",
                "Dewrinkle",
                "Even",
                "Smile lines",
                "Dark circles"
            ]
        );
        // The face detector is not in this Cutlass folder: nothing to run.
        assert_eq!(retouch.faces, FaceSearch::NoDetector);
        assert!(!super::picks::pick_models_ready(
            temp.root(),
            super::picks::PickFeature::Retouch
        ));
        assert!(
            !editor
                .find_faces(Some(clip.clone()), Arc::new(Hears))
                .unwrap()
        );
        assert!(!editor.find_faces(None, Arc::new(Hears)).unwrap());
        assert_eq!(no_face_message(), "No face found in this clip");

        let smooth = |at: i64| {
            let retouch = editor.retouch(clip.clone(), at).unwrap().unwrap();
            retouch
                .sliders
                .into_iter()
                .find(|s| s.key == "skin_smooth")
                .unwrap()
        };
        editor
            .set_skin(clip.clone(), "skin_smooth".into(), 0.5, 0)
            .unwrap();
        assert_eq!(smooth(0).value, 0.5);
        editor
            .toggle_skin_key(clip.clone(), "skin_smooth".into(), 0)
            .unwrap();
        assert!(smooth(0).keyed && smooth(0).key_here);
        editor.reset_skin(clip.clone()).unwrap();
        assert!(!smooth(0).keyed && smooth(0).value == 0.0);
        assert!(
            editor
                .set_skin(clip.clone(), "skin_plump".into(), 0.5, 0)
                .is_err()
        );
        assert!(editor.retouch("gone".into(), 0).unwrap().is_none());
    }

    fn lane(id: &str, main: bool, group: Option<super::RowGroup>, clip: &str) -> super::Lane {
        super::Lane {
            id: id.to_owned(),
            kind: LaneKind::Other,
            main,
            group,
            locked: false,
            muted: false,
            off: false,
            clips: vec![super::Clip {
                id: clip.to_owned(),
                name: clip.to_owned(),
                start_us: 0,
                duration_us: 1,
                volume: 1.0,
                speed: 1.0,
                beats_us: Vec::new(),
            }],
        }
    }

    #[test]
    fn the_kinds_not_in_focus_are_lines_by_main() {
        use super::RowGroup::{Audio, TextAndStickers};
        use super::{LineSpan, timeline_lines};
        let mut later = lane("t2", false, Some(TextAndStickers), "sticker");
        later.clips[0].start_us = 5;
        let lanes = vec![
            lane("m", true, None, "main"),
            lane("a", false, Some(Audio), "song"),
            lane("t1", false, Some(TextAndStickers), "title"),
            later,
        ];
        assert!(timeline_lines(lanes.clone(), None).is_empty());
        let lines = timeline_lines(lanes.clone(), Some(Audio));
        assert_eq!(lines.len(), 1, "audio in focus: text is the one line");
        assert_eq!(lines[0].group, TextAndStickers);
        assert!(lines[0].above);
        assert_eq!(
            lines[0].spans,
            [
                LineSpan {
                    start_us: 0,
                    end_us: 1
                },
                LineSpan {
                    start_us: 5,
                    end_us: 6
                }
            ]
        );
        let lines = timeline_lines(lanes, Some(TextAndStickers));
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].group, Audio);
        assert!(!lines[0].above, "audio's line is below main");
    }

    #[test]
    fn the_rows_follow_the_focus_the_selection_gives() {
        use super::RowGroup::{Audio, TextAndStickers};
        use super::{focus_after_select, timeline_rows};
        let lanes = vec![
            lane("t1", false, Some(TextAndStickers), "title"),
            lane("m", true, None, "main"),
            lane("a", false, Some(Audio), "song"),
            lane("t2", false, Some(TextAndStickers), "sticker"),
        ];
        let rows = timeline_rows(lanes.clone(), None);
        assert_eq!(
            rows.iter().map(|row| row.lanes.clone()).collect::<Vec<_>>(),
            [vec![1], vec![2], vec![0, 3]],
            "main first, then audio, then text and stickers"
        );
        assert!(rows[2].summary);
        assert_eq!(rows[2].order, ["title", "sticker"]);
        assert_eq!(
            rows[2].stacked,
            ["sticker"],
            "both start at 0: the lower lane's is drawn over the title"
        );
        assert!(rows[0].order.is_empty(), "a row of one lane draws in place");
        let focus = focus_after_select(lanes.clone(), None, Some("sticker".to_owned()));
        assert_eq!(focus, Some(TextAndStickers));
        let rows = timeline_rows(lanes.clone(), focus);
        assert_eq!(
            rows.iter().map(|row| row.lanes.clone()).collect::<Vec<_>>(),
            [vec![1], vec![0], vec![3]]
        );
        assert_eq!(
            focus_after_select(lanes.clone(), focus, Some("main".to_owned())),
            focus,
            "a main clip keeps it"
        );
        assert_eq!(focus_after_select(lanes.clone(), focus, None), None);
        assert_eq!(
            focus_after_select(lanes, focus, Some("gone".to_owned())),
            None,
            "a clip no lane holds is none"
        );
    }
}
