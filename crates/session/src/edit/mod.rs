mod adjust;
mod animation;
mod beat;
mod blend;
mod camera;
mod carry;
pub use camera::SPREAD_BLUR;
mod canvas;
mod chroma;
mod clean_voice;
mod clip_sound;
mod color;
mod correction;
mod crop;
mod early;
mod effect;
mod enhance;
mod extract;
mod fade;
mod fit_text;
mod flatten;
mod follow;
mod frameless;
mod freeze;
mod grade;
mod group;
mod import;
mod in_place;
mod keyframe;
mod lane;
mod layer;
mod lift;
mod linkage;
mod lock;
mod lut;
mod magnet;
mod mark;
mod mask;
pub mod masks;
mod matte;
mod mirror;
mod model3d;
mod move_segment;
mod multicam;
mod name;
mod nest;
mod own;
mod place;
mod placement;
mod rate;
mod replace;
mod reverse;
mod roll;
mod rotate;
mod shape;
mod slip;
mod solid;
mod speed;
mod split;
mod stable;
mod template;
mod text;
mod track;
mod transition;
mod trim;
mod volume;
mod words;

use std::collections::BTreeSet;

use cutlass_model::{
    Draft, LinkageSettings, MaterialId, Micros, MotionBlur, RangeError, SegmentId, TimeRange,
    TrackAttribute,
};

use crate::request::Request;

pub use canvas::{CANVAS_SHAPES, CanvasShape, canvas_for, follow_first_picture, ratio_request};
pub use flatten::FlattenError;
pub use grade::{GradePart, grade_parts};
pub use group::ClipAttributes;
pub use layer::layer_stack;
pub use lock::{LOCK_BLUR, MAX_FIT_ZOOM, unlocked};
pub use move_segment::move_segment;
pub use multicam::{
    AngleClip, AngleCut, MAX_ANGLE_CUTS, MAX_ANGLE_NAME, MAX_ANGLES, MulticamError, NewAngle,
    changed_cut, cut_run,
};
pub use place::place;
pub(crate) use place::{may_run_short, short_source};
pub use roll::RollError;
pub use text::{
    BOLD_WIDTH, ITALIC_DEGREE, MAX_CAPTION_STAGGER_MS, NEW_TEXT_SIZE, Pattern as TextPattern,
    text_range_color, text_range_pattern,
};
pub use track::{lane_fits, new_lane_index};
pub use trim::trim;
pub use words::{CAPTION_KIND, MAX_TRANSLATED_LINE, set_words, words_over};

/// Why one request did not change the draft.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditError {
    /// The caller read a different revision than the open draft.
    RevisionMismatch {
        expected: u64,
        actual: u64,
    },
    /// No track has the id `id`.
    MissingTrack {
        id: cutlass_model::TrackId,
    },
    MissingSegment,
    /// The segment id `id` is empty or already on the draft.
    DuplicateSegment {
        id: SegmentId,
    },
    /// The track attribute has the lock bit set.
    LockedTrack,
    /// Two positive spans on one track overlap. Touching does not.
    /// `clip` is the clip in the way, and `by` how long the two share.
    Overlap {
        clip: SegmentId,
        by: Micros,
    },
    /// The constant-speed mapping refused the duration or the speed.
    Speed(cutlass_model::ConstantSpeedError),
    /// Word columns disagree, or a word ends before it starts.
    WordShape,
    Range(RangeError),
    EmptyUndo,
    EmptyRedo,
    /// `begin` or `record` was called while a transaction was already open.
    HistoryOpen,
    /// `commit`, `amend`, or `rollback` needs the transaction `begin` or
    /// `record` opened; `undo` and `redo` wait until it is closed.
    HistoryClosed,
    /// The bit is not mute, hide, lock, solo, or muted-by-solo.
    UnknownAttribute,
    MissingMaterial,
    /// A trim reaches before the media's first frame or past its last.
    SourceBounds,
    /// A clip would start before the timeline does.
    BeforeZero,
    /// The lane holds another kind of clip: sound on a picture lane, a
    /// title on a sound lane, and so on.
    LaneKind,
    /// The material id `id` is empty or already in a pool.
    DuplicateMaterial {
        id: MaterialId,
    },
    /// The split time falls inside a blend window.
    TransitionWindow,
    /// The dependent already has an owner, or it is an owner itself.
    AlreadyLinked,
    /// The segment is in no linkage pair.
    NotLinked,
    /// A marker is already stored at that time.
    DuplicateMark,
    /// A beat is already stored at that source time.
    DuplicateBeat,
    /// A beat can be stored only on an audio segment.
    NotAudio,
    /// Extract audio applies to a video clip.
    NotVideo,
    /// Fill and fit need the clip's media size, which is not stored.
    NoSize,
    /// Optical flow fills a clip only to a frame rate it offers.
    FlowRate,
    /// A Relight preset id, strength, color or angle is not one it stores.
    Relight,
    /// An Auto reframe shape, stabilization or speed is not one it offers.
    Reframe,
    /// A Motion blur length, blend, direction or speed is not one it offers.
    MotionBlur,
    /// The picture has no sound to place.
    NoSound,
    /// Enhance voice's intensity is not from 0 to 100.
    CleanVoiceIntensity,
    /// The picture's sound is already its own clip.
    AlreadyExtracted,
    /// Recover audio on a picture that still has its own sound.
    SoundNotSeparate,
    /// A template mark does not fit the clip: a slot on something other
    /// than a photo or video, a slot that takes only a video on a photo or
    /// the other way round, editable text on a clip that is not text, or
    /// music on a clip that is not a sound.
    TemplateMark,
    /// A project template is one closed clip: it is not ungrouped.
    ClosedTemplate,
    /// A draft handed over to play inside a clip names a protocol
    /// (`new_version`) that is not three numbers, or is newer than this
    /// build reads. Saved, it would refuse the whole project at the next
    /// open.
    InsideProtocol,
    /// A track with this id is already on the draft, or this type cannot be a lane.
    TrackKind,
    /// A colour clip's colour is not `#RRGGBB`.
    SolidColor,
    /// The named row holds another kind of clip than the one being put
    /// there: `row` is its kind, `wants` the kind the clip goes on.
    RowKind {
        row: &'static str,
        wants: &'static str,
    },
    /// A new lane's id is already a row's: `row` is that row's kind, and
    /// `main` says it is the main row.
    TrackUsed {
        row: &'static str,
        main: bool,
    },
    /// The index is outside the block a new lane of its kind opens in:
    /// audio under the main track, every other kind above it.
    LaneIndex,
    /// The main track cannot be removed.
    MainTrack,
    /// The rotation is not a finite number of degrees.
    Angle,
    /// A clip's depth or tilt is not a finite number.
    Space,
    /// A card's thickness is below 0 or past [`camera::MAX_THICKNESS`], or
    /// its bend or wave is not a finite number, or its wave's length is
    /// below 0.
    Solid,
    /// A card's edge colour is not written `#rrggbb`.
    EdgeColor,
    /// A camera's lens is not a finite length above 0 mm.
    Lens,
    /// A camera's focus is not a finite depth, or its blur is not from 0
    /// to 1.
    Focus,
    /// A camera's iris is not round (0) or 3 to 9 blades.
    Blades,
    /// The camera move is not one Cutlass ships.
    CameraPreset,
    /// The pivot is not a finite number, or is further from the picture's
    /// middle than [`rotate::PIVOT_REACH`] half sizes.
    Pivot,
    /// Position is not a finite number.
    Position,
    /// Scale is not finite and greater than zero.
    Scale,
    /// A fade duration is negative.
    Fade,
    /// Volume is negative or not a finite number.
    Volume,
    /// A normalize target is outside -40 to -5 LUFS, or its gain is not
    /// finite or past 30 dB.
    Normalize,
    /// A voice id is not lower-case letters, digits and `_`, up to 64, or
    /// its amount is outside 0 to 1.
    Voice,
    /// The clip is a title, sticker, effect or filter, which has no sound.
    SoundTarget,
    /// A compound clip's voice is changed on the clips inside it.
    VoiceTarget,
    /// Opacity is not finite or is outside zero to one.
    Opacity,
    /// A move blur is not finite or is outside zero to
    /// [`cutlass_model::MAX_MOVE_BLUR`] frames.
    MoveBlur,
    /// The clip is a sound, an effect or a filter, which has no picture to
    /// move.
    MoveBlurTarget,
    /// A clip's edge was given nothing to change, or a part past its range.
    ClipEdge,
    /// The clip has no picture box of its own to round or border.
    ClipEdgeTarget,
    /// The key's `offset` is outside clip `segment`, whose keys run from 0
    /// to its `length`, both ends included.
    KeyTime {
        segment: SegmentId,
        offset: Micros,
        length: Micros,
    },
    /// A key the clip already has is not a finite number, so the clip's
    /// pose at that time does not read.
    KeysUnread,
    /// A matte's source is the clip itself, is not a clip of this
    /// timeline, or one of the two has no picture (a sound, an effect, a
    /// filter, an adjustment layer or a camera).
    Matte,
    /// Only a compound clip is drawn frameless.
    Frameless,
    /// No key is at that time.
    NoKey,
    /// The key at `offset` is the first on its settings: a curve eases the
    /// span that ends at a key, so it needs a key before it.
    FirstKey {
        offset: Micros,
    },
    /// `name` is not a setting that takes keys here (empty when the
    /// request names none).
    KeyName {
        name: String,
    },
    /// The value for the keyed setting `name` is outside `range`, or not
    /// a finite number.
    KeyRange {
        name: String,
        range: &'static str,
    },
    /// The curve `name` is not one the Graphs panel offers.
    Graph {
        name: String,
    },
    /// The animation's kind is not in, out, loop or caption.
    Animation,
    /// No animation has that id.
    AnimationUnknown,
    /// The animation is one for another side: an in animation asked for
    /// on the way out, or one that is not a loop asked for as a caption.
    AnimationSide,
    /// The animation moves a title's letters, or is a caption's, and the
    /// clip is not a text clip.
    AnimationText,
    /// The segment is not a text clip.
    NotText,
    /// The title cannot be fitted to that box, for this reason.
    TextFit(&'static str),
    /// A 3D model clip does not take that, or a clip that is no model was
    /// asked for a model's settings, for this reason.
    Model(&'static str),
    /// Text size is not finite, or it is outside zero to 512.
    TextSize,
    /// Text color is not empty and not a hex color.
    TextColor,
    /// A clip's own camera has no such lens.
    OwnLens,
    /// Text alignment is not left, center, or right.
    TextAlign,
    /// The letters to style are not in the text, or the text is a
    /// caption, whose words are styled as one.
    TextRange,
    /// Letter spacing is not a fraction from -1 through 4.
    LetterSpacing,
    /// Line spacing is not greater than -1 and at most 4.
    LineSpacing,
    /// The wrap width is negative or past the picture edge.
    LineWidth,
    /// The face is empty or is not a file name.
    TextFont,
    /// The axes of a text clip's face are not written as tags and numbers.
    TextFontAxes,
    TextFontFeatures,
    TextGradient,
    /// An outline, shadow, or background amount is out of its range.
    TextStyle,
    /// A new text clip needs something to say.
    TextEmpty,
    /// A shape style belongs on a shape.
    NotShape,
    /// A shape's size, stroke, corner, or shadow amount is out of its range.
    ShapeStyle,
    /// The effect is not one the app ships.
    UnknownEffect,
    /// The `.cube` file is not a 3D table, or the clip has no LUT to change.
    Lut,
    /// A mask number is out of its range.
    Mask,
    /// A mask's art is not its shape's kind, or does not fit: a pen mask
    /// takes pen art, a brush mask brush art, and any other shape none.
    MaskArt,
    /// No mask is at that place on the clip, or the clip already lists as
    /// many masks as it may.
    MaskList,
    /// A track's path is empty, out of order, not numbers, or outside its
    /// clip, or a follower is not a picture clip on the path.
    Track,
    /// The clip is not a compound clip, or it plays its inside at another
    /// speed, or a cut inside would split a speed curve.
    Compound,
    /// The edit would nest compound clips more than [`MAX_NESTED`] deep.
    CompoundDepth,
    /// The clip is not an effect, a filter, or an adjustment.
    NotEffect,
    /// A mask goes on a clip whose row takes one: `row` is the kind of row
    /// the clip is on, `wants` the kinds that take a mask.
    MaskTarget {
        row: &'static str,
        wants: String,
    },
    /// An effect binds to a picture clip, and only an effect clip binds.
    EffectTarget,
    /// An effect strength is outside 0 through 1.
    EffectStrength,
    /// The recipe `effect` has no control named `control`; `controls`
    /// lists the ones it has.
    UnknownControl {
        effect: String,
        control: String,
        controls: String,
    },
    /// The value for control `control` of recipe `effect` is outside
    /// `range` (written "min to max"), or not a finite number.
    ControlRange {
        effect: String,
        control: String,
        range: String,
    },
    /// A recipe effect has no strength of its own: its controls, such as
    /// intensity, set how strong it is.
    RecipeStrength,
    /// The recipe has no keyed run to fit to its clip: it holds, loops,
    /// waves or drifts without end.
    EffectFit,
    /// The canvas color is not empty and not a color the preview paints.
    CanvasColor,
    /// A canvas side is outside 1 through 7680.
    CanvasSize,
    /// The canvas ratio is not one of the project shapes.
    CanvasRatio,
    /// Arrange moves picture clips, and only with Free layer on.
    FreeLayer,
    /// A letterbox color belongs on a video or a composition.
    Letterbox,
    /// A letterbox blur is not a fraction from 0 through 1.
    LetterboxBlur,
    /// A pattern backdrop has a color that is not `#RRGGBB`, more than six
    /// colors, or a setting that is not a finite number.
    LetterboxPattern,
    /// The frame rate is not a clock the draft can step.
    FrameRate,
    /// The color space is not one the player keeps.
    ColorSpace,
    /// A mastering ceiling or loudness target is out of range.
    Mastering,
    /// A clip would end past [`MAX_TIMELINE`], or its length or start
    /// does not fit a time at all.
    TooLong,
    /// Clip `clip` was placed with a source range that plays `plays` of the
    /// `needs` its length takes at its speed, so it would run out before it
    /// ends and draw nothing.
    ShortSource {
        clip: SegmentId,
        plays: Micros,
        needs: Micros,
    },
    /// A freeze on clip `clip` would hold its media at `at`, outside the
    /// part from `from` to `to` that the clip plays, and draw nothing.
    FreezeRange {
        clip: SegmentId,
        at: Micros,
        from: Micros,
        to: Micros,
    },
    /// Clip `clip` plays its media up to `reach`, past the end of the new
    /// media, which is `length` long.
    ShortMedia {
        clip: SegmentId,
        reach: Micros,
        length: Micros,
    },
    /// The clip named for its group is in none.
    NoGroup {
        clip: SegmentId,
    },
    /// A slip moves which part of the media a clip plays: a still, a
    /// title, an effect or any clip without a source range has none.
    NothingToSlip,
    /// A request on a multi-camera clip, for the reason inside.
    Multicam(MulticamError),
    /// A multi-camera clip was not made plain clips.
    Flatten(FlattenError),
    /// A cut was not moved.
    Roll(RollError),
}

/// Whether `past` microseconds is less than half a frame of `draft`: a
/// rounding, not a time of its own.
fn under_half_a_frame(draft: &Draft, past: i64) -> bool {
    #[allow(clippy::cast_precision_loss)]
    let frames = past as f64 * draft.fps / 1_000_000.0;
    draft.fps > 0.0 && frames < 0.5
}

/// The latest time a clip may end: 24 hours, in microseconds. Past it a
/// timeline is a mistake, not a film, and an end near the `i64` limit
/// cannot be added to without saturating.
pub const MAX_TIMELINE: i64 = 24 * 60 * 60 * 1_000_000;

/// How deep compound clips may go, one inside another. Each takes four of
/// the 128 levels a project file is read to, and what the innermost clips
/// hold takes the rest: a much deeper project was saved and never opened
/// again.
pub const MAX_NESTED: usize = nest::MAX_COMPOUND_DEPTH;

/// `time` in seconds, as few decimals as it needs: 1260000 is `1.26`.
fn seconds(time: Micros) -> String {
    let whole = time.0 / 1_000_000;
    let part = (time.0 % 1_000_000).abs();
    let sign = if time.0 < 0 && whole == 0 { "-" } else { "" };
    if part == 0 {
        return format!("{sign}{whole}");
    }
    let digits = format!("{part:06}");
    format!("{sign}{whole}.{}", digits.trim_end_matches('0'))
}

impl EditError {
    /// The refusal for the track id `id`, which no track has.
    pub(crate) fn missing_track(id: &cutlass_model::TrackId) -> Self {
        Self::MissingTrack { id: id.clone() }
    }

    /// The refusal for a new clip id `id` that is empty or already used.
    pub(crate) fn duplicate_segment(id: &str) -> Self {
        Self::DuplicateSegment {
            id: SegmentId::new(id),
        }
    }

    /// The refusal for a new material id `id` that is empty or already
    /// used.
    pub(crate) fn duplicate_material(id: &str) -> Self {
        Self::DuplicateMaterial {
            id: MaterialId::new(id),
        }
    }
}

impl std::fmt::Display for EditError {
    /// Why the request was refused, in words a person or a model can act on.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Self::RevisionMismatch { expected, actual } => {
                return write!(
                    formatter,
                    "the draft is at revision {actual}, not {expected}"
                );
            }
            Self::MissingTrack { id } => {
                return write!(
                    formatter,
                    "no track has the id \"{id}\"; add that lane with insert_track first, or name one the project has"
                );
            }
            Self::MissingSegment => "no clip has that id",
            Self::DuplicateSegment { id } => {
                return if id.is_empty() {
                    formatter.write_str("the clip id is empty; give each new clip an id")
                } else {
                    write!(
                        formatter,
                        "clip id \"{id}\" is already used by another clip; give each new clip its own id"
                    )
                };
            }
            Self::LockedTrack => "the track is locked",
            Self::Overlap { clip, by } => {
                return write!(
                    formatter,
                    "it would overlap clip \"{clip}\" on that track by {} microseconds ({} s)",
                    by.0,
                    seconds(*by)
                );
            }
            Self::Speed(_) => "the speed or the length it gives is not usable",
            Self::WordShape => "the word lists differ in length, or a word ends before it starts",
            Self::Range(_) => "a time falls outside its clip, or a length is zero or negative",
            Self::EmptyUndo => "there is nothing to undo",
            Self::EmptyRedo => "there is nothing to redo",
            Self::HistoryOpen => "an edit is already open",
            Self::HistoryClosed => "no edit is open",
            Self::UnknownAttribute => "the bit is not 1 mute, 2 hide, 4 lock or 8 solo",
            Self::MissingMaterial => "no material has that id; import it first",
            Self::SourceBounds => "the media does not reach that far",
            Self::BeforeZero => "the clip would start before the timeline does",
            Self::LaneKind => "that track holds another kind of clip",
            Self::DuplicateMaterial { id } => {
                return if id.is_empty() {
                    formatter.write_str("a new material id is missing or empty")
                } else {
                    write!(
                        formatter,
                        "material id \"{id}\" is already used; give each new material its own id"
                    )
                };
            }
            Self::TransitionWindow => "the time falls inside a transition",
            Self::AlreadyLinked => "the dependent already has an owner, or is an owner itself",
            Self::NotLinked => "the clip is not linked",
            Self::DuplicateMark => "a marker is already at that time",
            Self::DuplicateBeat => "a beat is already at that time",
            Self::NotAudio => "the clip is not on an audio track",
            Self::NotVideo => "the clip is not a video clip",
            Self::NoSize => {
                "the clip's media has no width and height stored to frame it by; import it \
                 with its size"
            }
            Self::NothingToSlip => "the clip plays no stretch of video or sound to slip",
            Self::FlowRate => "the frame rate is not 30, 50 or 60",
            Self::Relight => "a relight preset, strength, color or angle is not one it stores",
            Self::Reframe => "a reframe ratio, stability or speed is not one it offers",
            Self::MotionBlur => "a motion blur amount is out of its range",
            Self::NoSound => "the clip has no sound, or its file path is empty",
            Self::CleanVoiceIntensity => "Enhance voice's intensity is not from 0 to 100",
            Self::AlreadyExtracted => "the clip's sound is already its own clip",
            Self::SoundNotSeparate => "the clip still has its own sound",
            Self::TemplateMark => "that template mark does not fit this kind of clip",
            Self::CompoundDepth => {
                "compound clips nest at most 16 deep; group the clips without putting them in one more"
            }
            Self::ClosedTemplate => "a template stays one clip and is not ungrouped",
            Self::InsideProtocol => {
                "the inside draft's new_version is not one this version reads; leave it out or use the project's"
            }
            Self::TrackKind => "the track id is already used, or that kind cannot be a track",
            Self::SolidColor => "a colour clip's colour is #RRGGBB",
            Self::RowKind { row, wants } => {
                return write!(
                    formatter,
                    "that row is a {row} row; this clip goes on a {wants} row (name a new row id and one is made)"
                );
            }
            Self::TrackUsed { row, main } => {
                return if *main {
                    write!(
                        formatter,
                        "that id is the main row's ({row}, there in every project); place on it, or give the new lane another id"
                    )
                } else {
                    write!(
                        formatter,
                        "that id is already a row's ({row}); place on it, or give the new lane another id"
                    )
                };
            }
            Self::LaneIndex => {
                "the index is outside where that kind of lane goes: audio lanes go under the main track, every other kind above it"
            }
            Self::MainTrack => "the main track cannot be removed",
            Self::Angle => "the rotation is not a finite number of degrees",
            Self::Space => "the depth or a tilt is not a finite number",
            Self::Solid => {
                "the thickness is not from 0 to 1, or the bend or wave is not a finite number, or the wave length is below 0"
            }
            Self::EdgeColor => "the edge colour is not written #rrggbb",
            Self::Lens => "the lens is not a finite length above 0 mm",
            Self::Focus => "the focus is not a finite depth, or the blur is not from 0 to 1",
            Self::Blades => "the iris is not round (0) or 3 to 9 blades",
            Self::CameraPreset => "that camera move is not one Cutlass ships",
            Self::Pivot => {
                "the pivot is not a finite number, or is more than 8 half sizes from the middle"
            }
            Self::Position => "the position is not a finite number",
            Self::Scale => "the scale is not a finite number above zero",
            Self::Fade => "a fade length is negative",
            Self::Volume => "the volume is negative or not a number",
            Self::Normalize => {
                "the loudness target is outside -40 to -5 LUFS, or the gain is past 30 dB"
            }
            Self::Voice => {
                "the voice id is not lower-case letters, digits and _, or the amount is outside 0 to 1"
            }
            Self::SoundTarget => {
                "the clip is a title, sticker, effect or filter, which has no sound"
            }
            Self::VoiceTarget => {
                "a compound clip's voice is changed on the clips inside it, not on the compound"
            }
            Self::Opacity => "the opacity is outside 0 to 1",
            Self::MoveBlur => {
                return write!(
                    formatter,
                    "the move blur is outside 0 to {} frames",
                    cutlass_model::MAX_MOVE_BLUR
                );
            }
            Self::MoveBlurTarget => {
                "a sound, effect or filter clip has no picture to blur along its movement"
            }
            Self::ClipEdge => {
                "give corners 0 to 8192 or border_width 0 to 256 in canvas pixels, or border_color as #rrggbb"
            }
            Self::ClipEdgeTarget => {
                "corners and a border go on a video, photo or compound clip that is not frameless; a shape has its own, and a title or sticker has no box"
            }
            Self::KeyTime {
                segment,
                offset,
                length,
            } => {
                return write!(
                    formatter,
                    "the key at offset {} ({} s) is outside clip \"{segment}\": its keys run from 0 to its length {} ({} s), both ends included",
                    offset.0,
                    seconds(*offset),
                    length.0,
                    seconds(*length)
                );
            }
            Self::KeysUnread => {
                "a key the clip already has is not a finite number, so its pose there does not read"
            }
            Self::Matte => {
                "a matte must be another picture clip on this timeline, and only a picture clip takes one"
            }
            Self::Frameless => "only a compound clip can be drawn frameless",
            Self::NoKey => "no key is at that time",
            Self::FirstKey { offset } => {
                return write!(
                    formatter,
                    "the key at offset {} is the first on its settings: a curve eases the span that ends at a key, so it needs an earlier key",
                    offset.0
                );
            }
            Self::KeyName { name } => {
                return if name.is_empty() {
                    formatter.write_str("the request names no setting to key")
                } else {
                    write!(
                        formatter,
                        "\"{name}\" is not a setting that takes keys here; draft.query \"ops key_values\" lists the names"
                    )
                };
            }
            Self::KeyRange { name, range } => {
                return write!(formatter, "the key on {name} takes {range}");
            }
            Self::Graph { name } => {
                let names: Vec<&str> = cutlass_model::GRAPH_PRESETS
                    .iter()
                    .map(|preset| preset.name)
                    .collect();
                return write!(
                    formatter,
                    "\"{name}\" is not one of the graphs; the names are {} (or null for straight)",
                    names.join(", ")
                );
            }
            Self::Animation => "the animation kind is not in, out, loop or caption",
            Self::AnimationUnknown => {
                "no animation has that id; catalog.search \"animation\" lists them with their ids"
            }
            Self::AnimationSide => {
                "that animation is for another side: catalog.search lists each as animation-in, \
                 animation-out or animation-loop, and kind must be the same (caption takes a \
                 loop one)"
            }
            Self::AnimationText => {
                "that animation is for a text clip only: it moves letters, or its kind is caption"
            }
            Self::NotText => "the clip is not a text clip",
            Self::TextFit(why) | Self::Model(why) => why,
            Self::TextSize => {
                "the text size is outside 0 to 2048; for a larger word, add set_scale on top"
            }
            Self::TextColor => "the color is not written #rrggbb",
            Self::OwnLens => "a clip's own camera takes a lens of 10 to 200 mm, or 0 for none",
            Self::TextAlign => "the alignment is not one of the numbers it takes",
            Self::TextRange => "those letters are not in the text, or the text is a caption",
            Self::LetterSpacing => "the letter spacing is outside -1 to 4",
            Self::LineSpacing => "the line spacing is outside -1 to 4",
            Self::LineWidth => "the wrap width is negative or too wide",
            Self::TextFont => "the face is empty or is not a font file name",
            Self::TextFontAxes => "the font axes are not written tag=value",
            Self::TextFontFeatures => "the font features are not written tag=1 or tag=0",
            Self::TextGradient => {
                "a gradient takes 2 to 8 stops, each #rrggbb at 0 to 1, and an angle"
            }
            Self::TextStyle => "an outline, shadow or background amount is out of its range",
            Self::TextEmpty => "the text is blank",
            Self::NotShape => "the clip is not a shape",
            Self::ShapeStyle => {
                "a shape size, stroke, trim, corner, shadow, softness, frost or glass amount is out of its range"
            }
            Self::UnknownEffect => "that effect, filter or transition id is not one Cutlass ships",
            Self::Lut => "the text is not a 3D .cube table, or the clip has no LUT to change",
            Self::Mask => "a mask number is out of its range",
            Self::MaskArt => {
                "the art does not fit the mask: a pen mask is mask.shape \"pen\" with its drawing in art \
                 {\"kind\":\"pen\",\"points\":[...]} (3 or more points, each within 4 of the box's \
                 middle), a brush mask is shape \"brush\" with art kind brush, and any other shape \
                 takes no art"
            }
            Self::MaskList => {
                "there is no mask at that place on the clip, or it already has eight masks"
            }
            Self::Track => {
                "the path is empty, out of order or outside its clip, or a follower is not a \
                 picture clip that plays along the path"
            }
            Self::Compound => {
                "the clip is not a compound clip, or it plays its inside at another speed"
            }
            Self::NotEffect => "the clip is not an effect, a filter or an adjustment",
            Self::MaskTarget { row, wants } => {
                let article = if row.starts_with(['a', 'e', 'i', 'o', 'u']) {
                    "an"
                } else {
                    "a"
                };
                return write!(
                    formatter,
                    "a mask goes on a clip on a {wants} row, and this clip is on {article} {row} row"
                );
            }
            Self::EffectTarget => {
                "an effect binds to a picture clip, and only an effect clip binds"
            }
            Self::EffectStrength => "the strength is outside 0 to 1",
            Self::UnknownControl {
                effect,
                control,
                controls,
            } => {
                return write!(
                    formatter,
                    "{effect} has no control \"{control}\"; its controls are {controls}"
                );
            }
            Self::ControlRange {
                effect,
                control,
                range,
            } => {
                return write!(
                    formatter,
                    "the value for control \"{control}\" of {effect} is outside its range {range}"
                );
            }
            Self::EffectFit => {
                "that effect has no keyed run or wave to fit to its clip: it holds, jitters or drifts \
                 without end; set its speed instead"
            }
            Self::RecipeStrength => {
                "a recipe effect has no strength; set its controls, such as intensity, with set_effect_control"
            }
            Self::CanvasColor => "the canvas color is not written #rrggbb",
            Self::CanvasSize => "a canvas side is outside 1 to 7680",
            Self::CanvasRatio => "the ratio is not one of the project shapes",
            Self::FreeLayer => "arrange moves picture clips, and only with free layer on",
            Self::Letterbox => "a letterbox belongs on a video or compound clip",
            Self::LetterboxBlur => "the letterbox blur is outside 0 to 1",
            Self::LetterboxPattern => {
                "the background pattern needs up to six #RRGGBB colors and finite settings"
            }
            Self::FrameRate => "the frame rate is not one the project can use",
            Self::ColorSpace => "the color space is not one the project keeps",
            Self::Mastering => {
                "the ceiling is -24 to 0 dBTP and the loudness target -40 to -5 LUFS"
            }
            Self::ShortSource { clip, plays, needs } => {
                return write!(
                    formatter,
                    "clip \"{clip}\" would run out of picture or sound before it ends: its source range is {} microseconds ({} s) and its length at its speed takes {} ({} s); give a range that long, or leave it out to play from the start, or send set_constant_speed in the same apply, which makes the clip as long as its range takes",
                    plays.0,
                    seconds(*plays),
                    needs.0,
                    seconds(*needs)
                );
            }
            Self::FreezeRange { clip, at, from, to } => {
                return write!(
                    formatter,
                    "clip \"{clip}\" cannot hold its media at {} microseconds ({} s): it plays {} to {} ({} s to {} s), and a freeze holds a time in that range",
                    at.0,
                    seconds(*at),
                    from.0,
                    to.0,
                    seconds(*from),
                    seconds(*to)
                );
            }
            Self::ShortMedia {
                clip,
                reach,
                length,
            } => {
                return write!(
                    formatter,
                    "clip \"{clip}\" plays its media up to {} s and the new media is {} s long; use longer media, or replace_media on one clip at a time, which starts at the beginning when it has to",
                    seconds(*reach),
                    seconds(*length)
                );
            }
            Self::NoGroup { clip } => {
                return write!(
                    formatter,
                    "clip \"{clip}\" is in no group; group the clips with set_group first, or use the project scope"
                );
            }
            Self::Multicam(why) => return why.fmt(formatter),
            Self::Flatten(why) => return why.fmt(formatter),
            Self::Roll(why) => return why.fmt(formatter),
            Self::TooLong => "a clip would end past 24 hours (86400000000 microseconds)",
        };
        formatter.write_str(text)
    }
}

impl std::error::Error for EditError {}

pub fn apply_request(draft: &mut Draft, request: &Request) -> Result<(), EditError> {
    if let Some(refusal) = model3d::refused(draft, request) {
        return Err(refusal);
    }
    match request {
        Request::Place { track_id, segment } => {
            // A request that adds its own material (text, an effect, words)
            // places through `place` after pushing it; a bare Place has to
            // name one the draft already holds.
            if draft.materials.get(segment.material_id.as_str()).is_none() {
                return Err(EditError::MissingMaterial);
            }
            let mut segment = extract::sound_alone(draft, track_id, (**segment).clone())?;
            // A copy of a lifted clip is where it is put.
            segment.lifted_from = None;
            let mut segment = place::with_source(draft, segment)?;
            if let Some(cutlass_model::MaterialRef::Video(video)) =
                draft.materials.get(segment.material_id.as_str())
            {
                model3d::may_fill(&segment, video)?;
            }
            model3d::stand(draft, &mut segment);
            place(draft, track_id, segment)
        }
        Request::Move {
            segment_id,
            track_id,
            start,
        } => move_segment(draft, segment_id, track_id, *start),
        Request::Trim {
            segment_id,
            edge,
            time,
        } => trim(draft, segment_id, *edge, *time),
        Request::Slip {
            segment_id,
            source_start,
        } => slip::slip(draft, segment_id, *source_start),
        Request::SetWords { material_id, words } => set_words(draft, material_id, words.clone()),
        Request::AddCaption {
            source_id,
            track_id,
            segment_id,
            material_id,
            words,
            span,
            face,
            heard,
        } => words::add_caption(
            draft,
            &words::NewCaption {
                source_id,
                track_id,
                segment_id,
                material_id,
                span: span.as_deref(),
                face,
                heard: heard.as_deref(),
            },
            words.clone(),
        ),
        Request::AddSubtitles {
            track_id,
            cues,
            face,
        } => words::add_subtitles(draft, track_id, cues, face),
        Request::InsertCaption { like, cue } => words::insert_caption(draft, like, cue),
        Request::TranslateCaptions {
            track_id,
            name,
            language,
            lines,
        } => words::translate_captions(draft, track_id, name, language, lines),
        Request::RecaptionClip {
            source_id,
            like,
            lines,
            face,
            heard,
        } => words::recaption_clip(draft, source_id, like, lines, face, heard.as_deref()),
        Request::ExtractAudio {
            source_id,
            track_id,
            segment_id,
            material_id,
        } => extract::extract_audio(draft, source_id, track_id, segment_id, material_id),
        Request::RecoverAudio { segment_id } => extract::recover_audio(draft, segment_id),
        Request::SetTrackAttribute { track_id, bit, on } => {
            track::set_track_attribute(draft, track_id, *bit, *on)
        }
        Request::SetConstantSpeed { segment_id, speed } => {
            speed::set_constant_speed(draft, segment_id, *speed)
        }
        Request::SetCurveSpeed {
            segment_id,
            speed_id,
            points,
            ease,
        } => {
            if *ease {
                let eased = cutlass_model::eased_curve(points);
                speed::set_curve_speed(draft, segment_id, speed_id, &eased)
            } else {
                speed::set_curve_speed(draft, segment_id, speed_id, points)
            }
        }
        Request::SetChangePitch { segment_id, on } => {
            speed::set_change_pitch(draft, segment_id, *on)
        }
        Request::SetTransition {
            segment_id,
            transition,
        } => transition::set_transition(draft, segment_id, (**transition).clone()),
        Request::RemoveTransition { segment_id } => {
            transition::remove_transition(draft, segment_id)
        }
        Request::Split {
            segment_id,
            at,
            right_id,
        } => split::split(draft, segment_id, *at, right_id),
        Request::Link { owner, dependent } => linkage::link(draft, owner, dependent),
        Request::Unlink { segment_id } => linkage::unlink(draft, segment_id),
        Request::Remove { segment_id } => linkage::remove(draft, segment_id),
        Request::SetReverse {
            segment_id,
            reverse,
            path,
        } => reverse::set_reverse(draft, segment_id, *reverse, path),
        Request::SetFreeze { segment_id, freeze } => {
            freeze::set_freeze(draft, segment_id, freeze.clone())
        }
        Request::SetActive { segment_id, active } => mirror::set_active(draft, segment_id, *active),
        Request::SetGroup {
            segment_ids,
            group_id,
        } => group::set_group(draft, segment_ids, group_id),
        Request::PasteAttributes {
            segment_ids,
            attributes,
        } => group::paste_attributes(draft, segment_ids, attributes),
        Request::SetMirror {
            segment_id,
            horizontal,
        } => mirror::set_mirror(draft, segment_id, *horizontal),
        Request::SetVerticalFlip {
            segment_id,
            vertical,
        } => mirror::set_vertical(draft, segment_id, *vertical),
        Request::SetRotation {
            segment_id,
            degrees,
        } => rotate::set_rotation(draft, segment_id, *degrees),
        Request::SetPivot { segment_id, x, y } => rotate::set_pivot(draft, segment_id, *x, *y),
        Request::SetPosition { segment_id, x, y } => {
            placement::set_position(draft, segment_id, *x, *y)
        }
        Request::SetScale { segment_id, scale } => placement::set_scale(draft, segment_id, *scale),
        Request::SetUniformScale { segment_id, on } => {
            placement::set_uniform_scale(draft, segment_id, *on)
        }
        Request::SetScaleAxes { segment_id, x, y } => {
            placement::set_scale_axes(draft, segment_id, *x, *y)
        }
        Request::SetOpacity {
            segment_id,
            opacity,
        } => placement::set_opacity(draft, segment_id, *opacity),
        Request::SetClipEdge {
            segment_id,
            corners,
            border_width,
            border_color,
        } => placement::set_clip_edge(
            draft,
            segment_id,
            *corners,
            *border_width,
            border_color.as_deref(),
        ),
        Request::SetMoveBlur { segment_id, frames } => {
            placement::set_move_blur(draft, segment_id, *frames)
        }
        Request::SetMatte {
            segment_id,
            source_id,
            mode,
            invert,
        } => matte::set_matte(draft, segment_id, source_id.as_ref(), *mode, *invert),
        Request::SetFrameless { segment_id, on } => {
            frameless::set_frameless(draft, segment_id, *on)
        }
        Request::SetVolume { segment_id, volume } => volume::set_volume(draft, segment_id, *volume),
        Request::SetNormalize {
            segment_id,
            normalize,
        } => clip_sound::set_normalize(draft, segment_id, normalize.as_ref()),
        Request::SetFillChannel { segment_id, side } => {
            clip_sound::set_fill_channel(draft, segment_id, *side)
        }
        Request::SetVoice { segment_id, voice } => {
            clip_sound::set_voice(draft, segment_id, voice.as_ref())
        }
        Request::SetCleanVoice {
            segment_id,
            reduce_noise,
            enhance,
        } => clean_voice::set_clean_voice(draft, segment_id, *reduce_noise, *enhance),
        Request::SetFade {
            segment_id,
            fade_id,
            fade_in,
            fade_out,
        } => fade::set_fade(draft, segment_id, fade_id, *fade_in, *fade_out),
        Request::SetCrop { segment_id, crop } => crop::set_crop(draft, segment_id, *crop),
        Request::FitText {
            segment_id,
            left,
            top,
            width,
            height,
            stretch,
            measured,
        } => fit_text::fit_text(
            draft,
            segment_id,
            [*left, *top, *width, *height],
            *stretch,
            measured.as_deref(),
        ),
        Request::SetFit {
            segment_id,
            fit,
            focus,
        } => crop::set_fit(draft, segment_id, *fit, *focus),
        Request::SetStable { segment_id, level } => stable::set_stable(draft, segment_id, *level),
        Request::SetEnhance { segment_id, level } => {
            enhance::set_enhance(draft, segment_id, *level)
        }
        Request::SetDenoise { segment_id, level } => {
            enhance::set_denoise(draft, segment_id, *level)
        }
        Request::SetDeflicker { segment_id, level } => {
            enhance::set_deflicker(draft, segment_id, *level)
        }
        Request::SetInterpolate { segment_id, fps } => {
            enhance::set_interpolate(draft, segment_id, *fps)
        }
        Request::SetRelight {
            segment_id,
            preset,
            strength,
            color,
            angle,
        } => enhance::set_relight(draft, segment_id, preset, *strength, color, *angle),
        Request::SetReframe {
            segment_id,
            ratio,
            stability,
            speed,
        } => enhance::set_reframe(draft, segment_id, ratio, *stability, *speed),
        Request::SetMotionBlur {
            segment_id,
            on,
            blur,
            blend,
            direction,
            times,
        } => enhance::set_motion_blur(
            draft,
            segment_id,
            *on,
            &MotionBlur {
                blur: *blur,
                blend: *blend,
                direction: *direction,
                times: *times,
            },
        ),
        Request::SetTextContent {
            segment_id,
            content,
        } => text::set_text(draft, segment_id, content),
        Request::SetTextSize {
            segment_id,
            size,
            face,
        } => text::set_text_size(draft, segment_id, *size, face),
        Request::SetTextColor {
            segment_id,
            color,
            face,
        } => text::set_text_color(draft, segment_id, color, face),
        Request::SetTextAlign {
            segment_id,
            alignment,
            face,
            line_width,
        } => text::set_text_align(draft, segment_id, *alignment, face, *line_width),
        Request::SetTextPattern {
            segment_id,
            bold,
            italic,
            underline,
            face,
        } => text::set_text_pattern(
            draft,
            segment_id,
            text::Pattern {
                bold: *bold,
                italic: *italic,
                underline: *underline,
            },
            face,
        ),
        Request::SetTextRangePattern {
            segment_id,
            start,
            end,
            bold,
            italic,
            underline,
            face,
        } => text::set_text_range_pattern(
            draft,
            segment_id,
            (*start, *end),
            cutlass_model::PatternChange {
                bold: *bold,
                italic: *italic,
                underline: *underline,
            },
            face,
        ),
        Request::SetTextRangeColor {
            segment_id,
            start,
            end,
            color,
            face,
        } => text::set_text_range_color(draft, segment_id, (*start, *end), color, face),
        Request::SetLetterSpacing {
            segment_id,
            spacing,
            face,
        } => text::set_letter_spacing(draft, segment_id, *spacing, face),
        Request::SetLineSpacing {
            segment_id,
            spacing,
            face,
        } => text::set_line_spacing(draft, segment_id, *spacing, face),
        Request::SetLineWidth {
            segment_id,
            width,
            face,
        } => text::set_line_width(draft, segment_id, *width, face),
        Request::SetTextFont { segment_id, face } => text::set_text_font(draft, segment_id, face),
        Request::SetTextFontFeatures {
            segment_id,
            features,
        } => text::set_text_font_features(draft, segment_id, features),
        Request::SetTextFontAxes { segment_id, axes } => {
            text::set_text_font_axes(draft, segment_id, axes)
        }
        Request::SetTextOutline {
            segment_id,
            color,
            width,
        } => text::set_text_outline(draft, segment_id, color, *width),
        Request::SetTextShadow {
            segment_id,
            color,
            distance,
            angle,
            blur,
        } => text::set_text_shadow(draft, segment_id, color, [*distance, *angle, *blur]),
        Request::SetTextShadowOpacity {
            segment_id,
            opacity,
        } => text::set_text_shadow_opacity(draft, segment_id, *opacity),
        Request::SetTextSlant {
            segment_id,
            degrees,
        } => text::set_text_slant(draft, segment_id, *degrees),
        Request::SetTextCurve {
            segment_id,
            on,
            degrees,
        } => text::set_text_curve(draft, segment_id, *on, *degrees),
        Request::SetTextGradient {
            segment_id,
            stops,
            angle,
            radial,
        } => text::set_text_gradient(draft, segment_id, stops, *angle, *radial),
        Request::SetTextTyping {
            segment_id,
            on,
            rate,
            duration,
            delay,
            caret,
            caret_color,
            caret_width,
            caret_blink,
        } => text::set_text_typing(
            draft,
            segment_id,
            (*on).then_some(text::Typing {
                rate: *rate,
                duration: *duration,
                delay: *delay,
                caret: (*caret).then_some(text::Caret {
                    color: caret_color,
                    width: caret_width.unwrap_or(cutlass_model::CARET_WIDTH),
                    blink: *caret_blink,
                }),
            }),
        ),
        Request::SetTextCurveFit {
            segment_id,
            fit,
            radius,
        } => text::set_text_curve_fit(draft, segment_id, *fit, *radius),
        Request::SetTextBackground {
            segment_id,
            color,
            alpha,
            round,
        } => text::set_text_background(draft, segment_id, color, *alpha, *round),
        Request::SetTextBackgroundBox {
            segment_id,
            lines,
            width,
            height,
            offset_x,
            offset_y,
        } => text::set_text_background_box(
            draft,
            segment_id,
            *lines,
            [*width, *height],
            [*offset_x, *offset_y],
        ),
        Request::SetCaptionKeyword {
            segment_id,
            word,
            on,
        } => text::set_caption_keyword(draft, segment_id, *word, *on),
        Request::SetCaptionTemplate {
            segment_id,
            resource_id,
            name,
        } => text::set_caption_template(draft, segment_id, resource_id, name),
        Request::SetCaptionStagger { segment_id, millis } => {
            text::set_caption_stagger(draft, segment_id, *millis)
        }
        Request::SetCaptionAccent { segment_id, color } => {
            text::set_caption_accent(draft, segment_id, color)
        }
        Request::SetCaptionStyle { segment_id, style } => {
            text::set_caption_style(draft, segment_id, style)
        }
        Request::SetTextBubble { segment_id, bubble } => {
            text::set_text_bubble(draft, segment_id, bubble)
        }
        Request::SetTextGlow {
            segment_id,
            glow_id,
            color,
            strength,
            range,
            rays,
            lean,
            even,
        } => text::set_text_glow(
            draft,
            segment_id,
            glow_id,
            color,
            [*strength, *range],
            text::GlowDrawn {
                rays: *rays,
                lean: *lean,
                even: *even,
            },
        ),
        Request::AddText {
            track_id,
            segment_id,
            material_id,
            start,
            duration,
            content,
            face,
        } => text::add_text(
            draft,
            track_id,
            segment_id,
            material_id,
            TimeRange::new(start.0, duration.0),
            content,
            face,
        ),
        Request::AddColor {
            track_id,
            segment_id,
            material_id,
            start,
            duration,
            color,
        } => solid::add_color(
            draft,
            track_id,
            segment_id,
            material_id,
            TimeRange::new(start.0, duration.0),
            color,
        ),
        Request::AddShape {
            track_id,
            segment_id,
            material_id,
            start,
            duration,
            kind,
        } => shape::add_shape(
            draft,
            track_id,
            segment_id,
            material_id,
            TimeRange::new(start.0, duration.0),
            *kind,
        ),
        Request::DrawShape {
            track_id,
            segment_id,
            material_id,
            start,
            duration,
            points,
            closed,
        } => shape::draw_shape(
            draft,
            track_id,
            [segment_id.as_str(), material_id.as_str()],
            TimeRange::new(start.0, duration.0),
            points,
            *closed,
        ),
        Request::SetShapeSize {
            segment_id,
            width,
            height,
        } => shape::set_shape_size(draft, segment_id, *width, *height),
        Request::SetShapeFill {
            segment_id,
            color,
            opacity,
        } => shape::set_shape_fill(draft, segment_id, color, *opacity),
        Request::SetShapeGradient {
            segment_id,
            gradient,
        } => shape::set_shape_gradient(draft, segment_id, gradient.as_ref()),
        Request::SetShapeStroke {
            segment_id,
            color,
            width,
            opacity,
            style,
        } => shape::set_shape_stroke(draft, segment_id, color, [*width, *opacity], *style),
        Request::SetShapeStrokeEnds {
            segment_id,
            cap,
            join,
        } => shape::set_shape_stroke_ends(draft, segment_id, *cap, *join),
        Request::SetShapeCorners { segment_id, radius } => {
            shape::set_shape_corners(draft, segment_id, radius)
        }
        Request::SetShapeShadow {
            segment_id,
            color,
            distance,
            angle,
            opacity,
        } => shape::set_shape_shadow(draft, segment_id, color, [*distance, *angle, *opacity]),
        Request::SetShapeSoftness {
            segment_id,
            softness,
        } => shape::set_shape_softness(draft, segment_id, *softness),
        Request::SetShapeGlow {
            segment_id,
            color,
            radius,
            opacity,
        } => shape::set_shape_glow(draft, segment_id, color, *radius, *opacity),
        Request::SetShapeFrost { segment_id, frost } => {
            shape::set_shape_frost(draft, segment_id, *frost)
        }
        Request::SetShapeGlass {
            segment_id,
            edge,
            bend,
            shine,
            split,
            light,
        } => shape::set_shape_glass(
            draft,
            segment_id,
            &cutlass_model::ShapeGlass {
                edge: *edge,
                bend: *bend,
                shine: *shine,
                split: *split,
                light: *light,
                ..cutlass_model::ShapeGlass::default()
            },
        ),
        Request::SetShapeTrim {
            segment_id,
            start,
            end,
            offset,
        } => shape::set_shape_trim(draft, segment_id, *start, *end, *offset),
        Request::AddEffect {
            track_id,
            segment_id,
            material_id,
            start,
            duration,
            effect_id,
        } => effect::add_effect(
            draft,
            track_id,
            segment_id,
            material_id,
            TimeRange::new(start.0, duration.0),
            effect_id,
        ),
        Request::BindEffect { segment_id, clip } => {
            effect::bind_effect(draft, segment_id, clip.as_ref())
        }
        Request::EffectOnMainVideo { segment_id } => {
            effect::effect_on_main_video(draft, segment_id)
        }
        Request::SetBlend {
            segment_id,
            material_id,
            mode,
        } => blend::set_blend(draft, segment_id, material_id, mode),
        Request::SetBlendOn { segment_id, on } => blend::set_blend_on(draft, segment_id, *on),
        Request::SetTemplateMark { segment_id, mark } => {
            template::set_template_mark(draft, segment_id, *mark)
        }
        Request::AddAdjustment {
            track_id,
            segment_id,
            material_id,
            start,
            duration,
        } => adjust::add_adjustment(
            draft,
            track_id,
            segment_id,
            material_id,
            TimeRange::new(start.0, duration.0),
        ),
        Request::AddCamera {
            track_id,
            segment_id,
            material_id,
            start,
            duration,
            lens,
            preset,
        } => camera::add_camera(
            draft,
            track_id,
            segment_id,
            material_id,
            TimeRange::new(start.0, duration.0),
            *lens,
            preset.as_deref(),
        ),
        Request::SetCameraPreset { segment_id, preset } => {
            camera::set_camera_preset(draft, segment_id, preset.as_deref())
        }
        Request::SetCameraLens { segment_id, lens } => {
            camera::set_camera_lens(draft, segment_id, *lens)
        }
        Request::SetCameraFocus {
            segment_id,
            depth,
            blur,
        } => camera::set_camera_focus(draft, segment_id, *depth, *blur),
        Request::SetCameraBlades { segment_id, blades } => {
            camera::set_camera_blades(draft, segment_id, *blades)
        }
        Request::SetSpace {
            segment_id,
            on,
            z,
            rotation_x,
            rotation_y,
        } => camera::set_space(draft, segment_id, *on, *z, *rotation_x, *rotation_y),
        Request::SetModel {
            segment_id,
            light,
            light_angle,
            light_height,
            animation,
            repeats,
            shadow,
        } => model3d::set_model(
            draft,
            segment_id,
            &model3d::ModelChange {
                light: light.as_deref(),
                light_angle: *light_angle,
                light_height: *light_height,
                animation: animation.as_ref(),
                repeats: *repeats,
                shadow: *shadow,
            },
        ),
        Request::SetPivotDepth { segment_id, depth } => {
            camera::set_pivot_depth(draft, segment_id, *depth)
        }
        Request::SetThickness {
            segment_id,
            thickness,
            edge,
        } => camera::set_thickness(draft, segment_id, *thickness, edge),
        Request::SetBend {
            segment_id,
            bend,
            wave,
            wave_length,
            wave_phase,
        } => camera::set_bend(draft, segment_id, [*bend, *wave, *wave_length, *wave_phase]),
        Request::SetOwnCamera { segment_id, lens } => {
            camera::set_own_camera(draft, segment_id, *lens)
        }
        Request::SetHideBack { segment_id, hide } => {
            camera::set_hide_back(draft, segment_id, *hide)
        }
        Request::AddFilter {
            track_id,
            segment_id,
            material_id,
            start,
            duration,
            filter_id,
        } => adjust::add_filter(
            draft,
            track_id,
            segment_id,
            material_id,
            TimeRange::new(start.0, duration.0),
            filter_id,
        ),
        Request::SetHsl {
            segment_id,
            material_id,
            color,
            hue,
            saturation,
            lightness,
        } => grade::set_hsl(
            draft,
            segment_id,
            material_id,
            *color,
            [*hue, *saturation, *lightness],
        ),
        Request::SetCurve {
            segment_id,
            material_id,
            channel,
            points,
        } => grade::set_curve(draft, segment_id, material_id, channel, points),
        Request::SetWheel {
            segment_id,
            material_id,
            wheel,
            x,
            y,
            luma,
        } => grade::set_wheel(draft, segment_id, material_id, wheel, [*x, *y, *luma]),
        Request::ApplyGrade {
            from,
            to,
            material_ids,
        } => grade::apply_grade(draft, from, to, material_ids),
        Request::SetGrade {
            to,
            parts,
            material_ids,
        } => grade::set_grade(draft, to, parts, material_ids),
        Request::SetLutSkin {
            segment_id,
            material_id,
            protect,
        } => lut::set_lut_skin(draft, segment_id, material_id, *protect),
        Request::SetColorCorrection {
            segment_id,
            material_id,
            measured,
            intensity,
        } => correction::set_color_correction(
            draft,
            segment_id,
            material_id,
            measured.as_ref(),
            *intensity,
        ),
        Request::SetLut {
            segment_id,
            material_id,
            name,
            cube,
            strength,
        } => lut::set_lut(
            draft,
            segment_id,
            material_id,
            name,
            cube.as_deref(),
            *strength,
        ),
        Request::SetChroma {
            segment_id,
            material_id,
            color,
            strength,
            shadow,
            feather,
            clean_up,
        } => chroma::set_chroma(
            draft,
            segment_id,
            material_id,
            color,
            [*strength, *shadow, *feather, *clean_up],
        ),
        Request::KeyMaskPoints {
            segment_id,
            index,
            offset,
            points,
        } => keyframe::key_mask_points(draft, segment_id, *index, *offset, points),
        Request::Lift {
            segment_id,
            lift_id,
            track_id,
            start,
            end,
            mask,
            art,
        } => lift::lift(
            draft,
            &lift::Lift {
                segment_id,
                lift_id,
                track_id,
                start: *start,
                end: *end,
                mask: mask.as_ref(),
                art: art.as_ref(),
            },
        ),
        Request::SetMask {
            segment_id,
            material_id,
            mask,
            art,
        } => mask::set_mask(draft, segment_id, material_id, mask.as_ref(), art.as_ref()),
        Request::AddMask {
            segment_id,
            material_id,
            mask,
            art,
            color,
        } => masks::add_mask(draft, segment_id, material_id, mask, art.as_ref(), *color),
        Request::EditMask {
            segment_id,
            index,
            material_id,
            mask,
            art,
            color,
        } => masks::edit_mask(
            draft,
            segment_id,
            *index,
            material_id,
            mask,
            art.as_ref(),
            *color,
        ),
        Request::RemoveMask {
            segment_id,
            index,
            color,
        } => masks::remove_mask(draft, segment_id, *index, *color),
        Request::MoveMask {
            segment_id,
            from,
            to,
            color,
        } => masks::move_mask(draft, segment_id, *from, *to, *color),
        Request::SetSelection {
            segment_id,
            material_id,
            selection,
        } => mask::set_selection(draft, segment_id, material_id, selection.as_ref()),
        Request::SetMatting {
            segment_id,
            material_id,
            matting,
        } => mask::set_matting(draft, segment_id, material_id, matting.as_ref()),
        Request::SetRemoval {
            segment_id,
            material_id,
            removal,
        } => mask::set_removal(draft, segment_id, material_id, removal.as_ref()),
        Request::Track {
            target,
            followers,
            tracking_id,
            anchor,
            path,
            masks,
            with,
        } => follow::track(
            draft,
            &follow::TrackAsk {
                target,
                followers,
                masks,
                tracking_id,
                anchor: *anchor,
                path,
                with: *with,
            },
        ),
        Request::Untrack { segment_id } => follow::untrack(draft, segment_id),
        Request::LockObject {
            segment_id,
            lock_id,
            anchor,
            path,
            picture,
            with,
            canvas_id,
        } => lock::lock(
            draft,
            &lock::LockAsk {
                segment_id,
                lock_id,
                anchor: *anchor,
                path,
                picture: *picture,
                with: *with,
                canvas_id,
            },
        ),
        Request::Unlock { segment_id } => lock::unlock(draft, segment_id),
        Request::SetColorMask {
            segment_id,
            material_id,
            mask,
        } => mask::set_color_mask(draft, segment_id, material_id, mask.as_ref()),
        Request::SetAdjust {
            segment_id,
            material_id,
            key,
            value,
        } => adjust::set_adjust(draft, segment_id, material_id, key, *value),
        Request::SetSkin {
            segment_id,
            material_id,
            key,
            value,
        } => adjust::set_skin(draft, segment_id, material_id, key, *value),
        Request::SetEffectStrength {
            segment_id,
            material_id,
            value,
        } => effect::set_effect_strength(draft, segment_id, material_id, *value),
        Request::SetEffectControl {
            segment_id,
            material_id,
            control,
            value,
        } => effect::set_effect_control(draft, segment_id, material_id, control, *value),
        Request::SetEffectFit {
            segment_id,
            material_id,
            fit,
        } => effect::set_effect_fit(draft, segment_id, material_id, *fit),
        Request::SetKeyframes {
            segment_id,
            keyframes,
        } => keyframe::set_keyframes(draft, segment_id, keyframes),
        Request::AddKeyframe {
            segment_id,
            offset,
            properties,
        } => keyframe::add_keyframe(draft, segment_id, *offset, properties),
        Request::RemoveKeyframe { segment_id, offset } => {
            keyframe::remove_keyframe(draft, segment_id, *offset)
        }
        Request::KeyValues {
            segment_id,
            offset,
            values,
        } => keyframe::key_values(draft, segment_id, *offset, values),
        Request::UnkeyValues {
            segment_id,
            offset,
            properties,
        } => keyframe::unkey_values(draft, segment_id, *offset, properties),
        Request::RestoreGraphs { graphs } => {
            for graph in graphs {
                if graph.id.is_empty() || draft.keyframe_graph_list.iter().any(|g| g.id == graph.id)
                {
                    return Err(EditError::Graph {
                        name: graph.id.clone(),
                    });
                }
                draft.keyframe_graph_list.push(graph.clone());
            }
            Ok(())
        }
        Request::SetKeyframeGraph {
            segment_id,
            offset,
            graph,
            properties,
        } => keyframe::set_keyframe_graph(draft, segment_id, *offset, graph.as_deref(), properties),
        Request::SetAnimation {
            segment_id,
            kind,
            animation,
            duration,
        } => animation::set_animation(draft, segment_id, *kind, animation.as_deref(), *duration),
        Request::KeyPose {
            segment_id,
            offset,
            x,
            y,
            scale,
            rotation,
            key,
        } => keyframe::key_pose(
            draft,
            segment_id,
            *offset,
            keyframe::PoseChange {
                x: *x,
                y: *y,
                scale: *scale,
                rotation: *rotation,
                key: *key,
            },
        ),
        Request::Import { medium } => import::import(draft, medium.clone()),
        Request::RestoreMaterials { materials } => import::restore(draft, materials),
        Request::CreateCompound {
            segment_ids,
            segment_id,
            material_id,
        } => nest::create_compound(draft, segment_ids, segment_id, material_id),
        Request::Ungroup { segment_id } => nest::ungroup(draft, segment_id),
        Request::SetInside {
            material_id,
            inside,
        } => nest::set_inside(draft, material_id, inside),
        Request::ReplaceMedia {
            segment_id,
            material_id,
            keep,
        } => replace::replace_media(draft, segment_id, material_id, *keep),
        Request::ReplaceMediaEverywhere {
            segment_id,
            material_id,
            scope,
        } => replace::replace_everywhere(draft, segment_id, material_id, *scope),
        Request::LinkMedia {
            material_id,
            path,
            width,
            height,
            duration,
        } => replace::link_media(draft, material_id, path, (*width, *height), *duration),
        // A lane added on purpose may stay empty, so the project keeps
        // its empty lanes when it is opened again.
        Request::CreateMulticam {
            segment_id,
            material_id,
            angles,
            angle,
            sound,
            follow,
        } => multicam::create_multicam(
            draft,
            &multicam::NewMulticam {
                segment_id,
                material_id,
                angles,
                angle: angle.as_deref(),
                sound: sound.as_deref(),
                follow: *follow,
            },
        ),
        Request::SetAngle { segment_id, angle } => multicam::set_angle(draft, segment_id, angle),
        Request::SwitchAngle {
            segment_id,
            at,
            angle,
            right_id,
        } => multicam::switch_angle(draft, segment_id, *at, angle, right_id),
        Request::CutAngles {
            segment_id,
            cuts,
            replace,
        } => multicam::cut_angles(draft, segment_id, cuts, *replace),
        Request::SetMulticamSound {
            segment_id,
            angle,
            follow,
        } => multicam::set_multicam_sound(draft, segment_id, angle.as_deref(), *follow),
        Request::SlideAngle {
            segment_id,
            angle,
            by,
        } => multicam::slide_angle(draft, segment_id, angle, *by),
        Request::RenameAngle {
            segment_id,
            angle,
            name,
        } => multicam::rename_angle(draft, segment_id, angle, name),
        Request::FlattenMulticam {
            segment_id,
            sound_track_id,
            prefix,
        } => flatten::flatten_multicam(draft, segment_id, sound_track_id, prefix),
        Request::JoinCuts { left_id, right_id } => multicam::join_two(draft, left_id, right_id),
        Request::RollCut {
            left_id,
            right_id,
            at,
        } => roll::roll_cut(draft, left_id, right_id, *at),
        Request::InsertTrack { track_id, kind } => {
            track::insert_track(draft, track_id, kind)?;
            draft.config.lanes_kept = true;
            Ok(())
        }
        Request::InsertTrackAt {
            track_id,
            kind,
            index,
        } => {
            track::insert_track_at(draft, track_id, kind, *index)?;
            draft.config.lanes_kept = true;
            Ok(())
        }
        Request::RemoveTrack { track_id } => track::remove_track(draft, track_id),
        Request::RenameTrack { track_id, name } => track::rename_track(draft, track_id, name),
        Request::AddTimeMark {
            segment_id,
            at,
            color,
            material_id,
        } => mark::add_time_mark(draft, segment_id.as_ref(), *at, color, material_id),
        Request::RemoveTimeMark { segment_id, start } => {
            mark::remove_time_mark(draft, segment_id.as_ref(), *start)
        }
        Request::AddBeat {
            segment_id,
            source,
            material_id,
        } => beat::add_beat(draft, segment_id, *source, material_id),
        Request::RemoveBeat { segment_id, source } => beat::remove_beat(draft, segment_id, *source),
        Request::SetMagnet { on } => magnet::set_magnet(draft, *on),
        Request::SetCanvasBackground { color } => canvas::set_background(draft, color),
        Request::SetCanvasSize {
            width,
            height,
            ratio,
        } => canvas::set_size(draft, *width, *height, ratio),
        Request::SetLetterbox {
            segment_id,
            color,
            canvas_id,
        } => canvas::set_letterbox(draft, segment_id, color, canvas_id),
        Request::SetLetterboxBlur {
            segment_id,
            blur,
            canvas_id,
        } => canvas::set_letterbox_blur(draft, segment_id, *blur, canvas_id),
        Request::SetLetterboxPattern {
            segment_id,
            pattern,
            canvas_id,
        } => canvas::set_letterbox_pattern(draft, segment_id, pattern.as_ref(), canvas_id),
        Request::SetFrameRate { fps, drop_frame } => rate::set_frame_rate(draft, *fps, *drop_frame),
        Request::SetDropFrame { on } => rate::set_drop_frame(draft, *on),
        Request::SetColorSpace { space } => color::set_color_space(draft, *space),
        Request::SetMastering { ceiling, loudness } => {
            name::set_mastering(draft, *ceiling, *loudness)
        }
        Request::SetProjectName { name } => {
            name::set_project_name(draft, name);
            Ok(())
        }
        Request::SetCover { cover } => {
            name::set_cover(draft, cover.clone());
            Ok(())
        }
        Request::SetFreeLayer { on } => {
            layer::set_free_layer(draft, *on);
            Ok(())
        }
        Request::Arrange { segment_id, step } => layer::arrange(draft, segment_id, *step),
    }
}

/// An empty draft whose pools hold the materials test clips name (pictures,
/// and the sounds `tone` and `song`), so a bare `Place` in a test finds its material.
#[cfg(test)]
pub(crate) fn test_draft(id: &str) -> Draft {
    let mut draft = Draft::empty(id);
    for material in ["media", "m", "x", "v", "pic", "picture", "tall", "old"] {
        draft
            .materials
            .videos
            .push(cutlass_model::MaterialVideo::new(material));
    }
    for material in ["tone", "song"] {
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new(material),
            duration: Micros(10_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
    }
    draft
}

/// [`apply_all_under`] on a project's own draft, for the tests here.
#[cfg(test)]
pub fn apply_all(
    draft: &mut Draft,
    requests: &[Request],
    linkage: &LinkageSettings,
) -> Result<(), EditError> {
    apply_all_under(draft, requests, linkage, 0)
}

/// Apply every request to `draft`, the inside of a compound clip `above`
/// levels down from the project: 0 for the project's own draft, 1 for a
/// compound clip on its timeline. The levels above count toward how deep
/// compound clips nest, as the edit is stored up through each of them.
pub(crate) fn apply_all_under(
    draft: &mut Draft,
    requests: &[Request],
    linkage: &LinkageSettings,
    above: usize,
) -> Result<(), EditError> {
    let depth = nest::depth(draft);
    let mut held = BTreeSet::new();
    note_held_lanes(draft, &mut held);
    let blended = transition::on_cuts(draft);
    let early = early_clips(draft);
    let rows = draft.tracks.iter().map(|track| track.id.clone()).collect();
    let mut carried = BTreeSet::new();
    // Whether the main lane is packed as it stands.
    let mut packed = false;
    for request in requests {
        if in_place::keeps_every_clip_in_place(request) {
            // No clip moved, came or went: nothing follows, no lane's
            // clips changed, and a packed lane is still packed. The walk
            // of every clip is left out, as a look change for every
            // caption would make it once a caption.
            let named = name_record(draft, request);
            apply_request(draft, named.as_ref().unwrap_or(request))?;
            if !packed {
                let before = carry::Before::of(draft);
                magnet::pack(draft, &before, &carry::Waiting::default(), linkage)?;
                early::note_carried(draft, linkage, &mut carried);
                note_held_lanes(draft, &mut held);
                packed = true;
            }
            continue;
        }
        #[cfg(test)]
        in_place::count_walk();
        let mut before = carry::Before::of(draft);
        let named = name_record(draft, request);
        let links = multicam::links_taken_in(draft, request);
        apply_request(draft, named.as_ref().unwrap_or(request))?;
        let waiting = match request {
            // A cut between angles moves nothing and hands its links on
            // itself, and so does taking the cuts apart.
            Request::SwitchAngle { .. }
            | Request::CutAngles { .. }
            | Request::JoinCuts { .. }
            | Request::FlattenMulticam { .. } => carry::Waiting::default(),
            Request::RollCut {
                left_id, right_id, ..
            } => {
                roll::follow(draft, &before.segments, left_id, right_id, linkage)?;
                carry::Waiting::default()
            }
            Request::CreateMulticam { segment_id, .. } => {
                let waiting = linkage::after_request(draft, &before, linkage)?;
                multicam::bring_along(draft, &before.segments, segment_id, &links, linkage)?;
                waiting
            }
            _ => linkage::after_request(draft, &before, linkage)?,
        };
        // These took what is linked along themselves, so it follows only
        // what the magnet moves from here.
        if matches!(
            request,
            Request::SwitchAngle { .. }
                | Request::CutAngles { .. }
                | Request::JoinCuts { .. }
                | Request::FlattenMulticam { .. }
                | Request::RollCut { .. }
                | Request::CreateMulticam { .. }
        ) {
            before = carry::Before::of(draft);
        }
        magnet::pack(draft, &before, &waiting, linkage)?;
        packed = true;
        early::note_carried(draft, linkage, &mut carried);
        note_held_lanes(draft, &mut held);
    }
    // A clip a project already had there does not stop every other edit.
    let new = early_clips(draft).difference(&early).cloned().collect();
    early::start_at_zero(draft, &new, &carried, linkage)?;
    note_held_lanes(draft, &mut held);
    carry::tidy(draft, &rows);
    // A blend whose two clips no longer meet goes with the edit that
    // parted them.
    transition::drop_parted(draft, &blended);
    drop_emptied_lanes(draft, &held);
    check_lengths(draft)?;
    // A project already deeper, from before the limit, is still edited.
    if nest::depth(draft) > depth.max(nest::MAX_COMPOUND_DEPTH.saturating_sub(above)) {
        return Err(EditError::CompoundDepth);
    }
    sync_duration(draft);
    Ok(())
}

/// `request` with its new record named, when it is a request on a clip's
/// look (a blend, a slider, a mask, an effect's strength and the like) sent
/// without a `material_id`: `<segment>-<kind>`, or `<segment>-<kind>-2` and
/// on when that is taken. `None` when the request names its own or has none.
fn name_record(draft: &Draft, request: &Request) -> Option<Request> {
    let mut named = request.clone();
    let (segment_id, slot, kind) = match &mut named {
        Request::SetHsl {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "hsl".to_owned()),
        Request::SetCurve {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "curve".to_owned()),
        Request::SetWheel {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "wheel".to_owned()),
        Request::SetLut {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "lut".to_owned()),
        Request::SetMask {
            segment_id,
            material_id,
            ..
        }
        | Request::AddMask {
            segment_id,
            material_id,
            ..
        }
        | Request::EditMask {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "mask".to_owned()),
        Request::SetMatting {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "matting".to_owned()),
        Request::SetColorMask {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "color-mask".to_owned()),
        Request::SetSkin {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "skin".to_owned()),
        Request::SetAdjust {
            segment_id,
            material_id,
            key,
            ..
        } => {
            let kind = if key.is_empty() {
                "adjust"
            } else {
                key.as_str()
            };
            (segment_id, material_id, kind.to_owned())
        }
        Request::SetBlend {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "blend".to_owned()),
        Request::SetEffectStrength {
            segment_id,
            material_id,
            ..
        }
        | Request::SetEffectControl {
            segment_id,
            material_id,
            ..
        }
        | Request::SetEffectFit {
            segment_id,
            material_id,
            ..
        } => (segment_id, material_id, "effect".to_owned()),
        _ => return None,
    };
    if !slot.is_empty() {
        return None;
    }
    let base = format!("{}-{kind}", segment_id.as_str());
    let mut id = base.clone();
    let mut n = 2;
    while draft.materials.get(&id).is_some() {
        id = format!("{base}-{n}");
        n += 1;
    }
    *slot = MaterialId::new(id);
    Some(named)
}

/// The clips that start before the timeline does. A trim, or a clip that
/// follows another, may reach there on the way; the finished edit may not,
/// and [`early::start_at_zero`] settles each one that did.
fn early_clips(draft: &Draft) -> BTreeSet<SegmentId> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| segment.target.start.0 < 0)
        .map(|segment| segment.id.clone())
        .collect()
}

/// Refuse `id` for a new material when it is empty or taken.
fn ensure_new_material(draft: &Draft, id: &MaterialId) -> Result<(), EditError> {
    if id.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    if draft.materials.get(id.as_str()).is_some() {
        return Err(EditError::duplicate_material(id.as_str()));
    }
    Ok(())
}

/// Refuse a draft with a clip, at any depth, that ends past
/// [`MAX_TIMELINE`] or whose end would overflow.
fn check_lengths(draft: &Draft) -> Result<(), EditError> {
    let fits = |range: &TimeRange| {
        range
            .start
            .0
            .checked_add(range.duration.0)
            .is_some_and(|end| end <= MAX_TIMELINE)
    };
    for track in &draft.tracks {
        for segment in &track.segments {
            if !fits(&segment.target) {
                return Err(EditError::TooLong);
            }
        }
    }
    for nest in &draft.materials.drafts {
        if let Some(inside) = nest.draft.as_deref() {
            check_lengths(inside)?;
        }
    }
    Ok(())
}

/// Add every lane that holds a clip now to `held`.
fn note_held_lanes(draft: &Draft, held: &mut BTreeSet<cutlass_model::TrackId>) {
    for track in &draft.tracks {
        if !track.segments.is_empty() && !held.contains(&track.id) {
            held.insert(track.id.clone());
        }
    }
}

/// A lane other than main that held clips at any point of the edit, before
/// it or between two of its requests, and holds none after it goes, in the
/// same step. So shapes made and grouped in one edit leave the same lanes
/// as made in one and grouped in the next. A lane that never held a clip,
/// such as one just added, stays.
fn drop_emptied_lanes(draft: &mut Draft, held: &BTreeSet<cutlass_model::TrackId>) {
    draft
        .tracks
        .retain(|track| track.is_main() || !track.segments.is_empty() || !held.contains(&track.id));
}

/// Stored duration becomes the latest target end. Playback reads that field.
pub fn sync_duration(draft: &mut Draft) {
    let mut end = 0_i64;
    for track in &draft.tracks {
        for segment in &track.segments {
            end = end.max(segment.target.end().0);
        }
    }
    draft.duration = Micros(end);
}

pub fn ensure_unlocked(attribute: TrackAttribute) -> Result<(), EditError> {
    if attribute.contains(TrackAttribute::LOCK) {
        Err(EditError::LockedTrack)
    } else {
        Ok(())
    }
}

/// Where segment `segment_id` is: its track and its place on that track.
pub(super) fn locate(draft: &Draft, segment_id: &SegmentId) -> Result<(usize, usize), EditError> {
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if let Some(segment_index) = track
            .segments
            .iter()
            .position(|segment| &segment.id == segment_id)
        {
            return Ok((track_index, segment_index));
        }
    }
    Err(EditError::MissingSegment)
}

/// Refuse `candidate` when it overlaps a segment on `track` other than
/// `ignore`, naming the first one in the way. Touching is not overlapping.
pub(super) fn ensure_clear(
    track: &cutlass_model::Track,
    candidate: &cutlass_model::Segment,
    ignore: &SegmentId,
) -> Result<(), EditError> {
    for segment in &track.segments {
        if &segment.id == ignore {
            continue;
        }
        if candidate
            .target
            .overlaps(&segment.target)
            .map_err(EditError::Range)?
        {
            return Err(overlap(&candidate.target, segment));
        }
    }
    Ok(())
}

/// The refusal for a clip over `range` that overlaps `other`.
pub(super) fn overlap(range: &TimeRange, other: &cutlass_model::Segment) -> EditError {
    let end = |range: &TimeRange| range.start.0.saturating_add(range.duration.0);
    let shared = end(range).min(end(&other.target)) - range.start.0.max(other.target.start.0);
    EditError::Overlap {
        clip: other.id.clone(),
        by: Micros(shared.max(0)),
    }
}

#[cfg(test)]
mod long_row_tests;
#[cfg(test)]
mod refusal_tests;
#[cfg(test)]
mod shorthand_tests;

#[cfg(test)]
mod reason_tests {
    use super::EditError;

    #[test]
    fn a_refusal_says_why_in_words() {
        assert_eq!(
            EditError::Overlap {
                clip: "b".into(),
                by: cutlass_model::Micros(250_000),
            }
            .to_string(),
            "it would overlap clip \"b\" on that track by 250000 microseconds (0.25 s)"
        );
        assert_eq!(EditError::MissingSegment.to_string(), "no clip has that id");
        assert_eq!(
            EditError::RevisionMismatch {
                expected: 2,
                actual: 5
            }
            .to_string(),
            "the draft is at revision 5, not 2"
        );
    }
}
