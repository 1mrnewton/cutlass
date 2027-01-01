use serde::{Deserialize, Serialize};

use cutlass_model::{
    AnimType, CanvasPattern, CommonKeyframeGroup, Cover, Crop, FillChannel, FreezeInfo,
    MaterialAudio, MaterialDraft, MaterialId, MaterialTransition, MaterialVideo, MatteMode, Micros,
    Normalize, Segment, SegmentId, ShapeKind, ShapePoint, SpeedPoint, TemplateMark, TimeRange,
    TrackId, TrackType, VoiceChange, WordColumns,
};

/// A media record stored in the library. A segment places it later.
/// The ceiling a `set_mastering` leaves at the default when it names none.
fn default_ceiling() -> Option<f32> {
    Some(cutlass_model::Mastering::DEFAULT_CEILING)
}

/// What a clip keeps, at [`Request::ReplaceMedia`], of how its old media
/// was worked on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplaceKeep {
    /// Its crop and freeze, and its steadying, reframing and enhancing.
    /// Those three are kept as settings: what they need from the new file,
    /// its camera path, its subject and its enhanced copy, the host works
    /// out again, as the desktop does after every edit.
    #[default]
    All,
    /// Its crop and freeze only, for a host that works those three out
    /// only when the user turns one on: kept there, the clip would say it
    /// is steadied and be drawn as it was shot.
    Framing,
    /// Nothing: the media as it was imported, as a template's place takes
    /// it, which is framed for its new media.
    Nothing,
}

/// Which clips [`Request::ReplaceMediaEverywhere`] reaches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplaceScope {
    /// The clip's group, and what the compound clips in it hold.
    Group,
    /// The whole project, inside compound clips too.
    #[default]
    Project,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportedMedium {
    /// A picture, including a still stored as a video material.
    Video(Box<MaterialVideo>),
    /// A sound. Its track type is supplied by the import, not by lane category.
    Audio(Box<MaterialAudio>),
    /// A project template: a draft played as one closed clip. It is
    /// stored as a template whatever the record says, and must carry the
    /// draft it plays.
    Template(Box<MaterialDraft>),
}

/// One timed caption a subtitle file brings in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubtitleCue {
    pub segment_id: SegmentId,
    pub material_id: MaterialId,
    /// Where the caption sits on the timeline, in microseconds.
    pub target: TimeRange,
    /// Word times are milliseconds from the start of `target`.
    pub words: WordColumns,
}

/// One line of a caption translation: the caption it translates and what
/// it says in the new language.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslatedLine {
    /// The caption this line translates. The line takes its time, its look,
    /// its place on the canvas and the clip it follows.
    pub like: SegmentId,
    pub segment_id: SegmentId,
    pub material_id: MaterialId,
    /// What the line says. A line break breaks the caption's line; the
    /// words are spread over the caption by their letters.
    pub text: String,
}

/// The speech model and the language a caption's words were heard with,
/// recorded on the caption so hearing it again uses the same ones. An empty
/// field records nothing.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HeardBy {
    /// The model's id in the speech catalogue.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// The language code the words were heard in, such as `en`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub language: String,
}

impl HeardBy {
    /// Serde's skip test: nothing recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.model.is_empty() && self.language.is_empty()
    }
}

/// How [`Request::SetFit`] frames a picture on the canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanvasFit {
    /// Cover the canvas, cutting what lies past its edges.
    Fill,
    /// Show all of the picture, with bars where it is not the canvas's shape.
    Fit,
}

/// What a [`CanvasFit::Fill`] keeps in view where the canvas cuts the
/// picture.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FitFocus {
    /// A point of the picture, as fractions of it from the top left.
    At([f64; 2]),
    /// Something the host finds in the picture, and names as [`Self::At`]
    /// before the request is applied. Applied as it is, it is the middle.
    Found(FocusOn),
}

/// What a host looks for in a picture, see [`FitFocus::Found`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusOn {
    Faces,
}

/// Which edge of a segment a trim moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimEdge {
    /// The timeline start. The end stays put.
    Start,
    /// The timeline end. The start stays put.
    End,
}

/// Where Arrange moves a clip among the picture clips it overlaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arrange {
    /// Above the next clip over it.
    Forward,
    /// Below the next clip under it.
    Backward,
    /// Above every clip it overlaps.
    Front,
    /// Below every clip it overlaps.
    Back,
    /// At this place among the clips it overlaps, counted from the front:
    /// 0 is the front. A place past the back is the back.
    To(u32),
}

/// One change. A combo is a slice of these.
///
/// As JSON a request names its kind in `op`, in snake case, beside its
/// fields: `{"op":"move","segment_id":"a","track_id":"t","start":0}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    /// Insert `segment` on `track_id`, ordered by its target start.
    Place {
        track_id: TrackId,
        segment: Box<Segment>,
    },
    /// Keep the duration. `start` is the new target start. `track_id` may be the same track.
    Move {
        segment_id: SegmentId,
        track_id: TrackId,
        start: Micros,
    },
    /// Move one target edge. A source range maps through the segment speed.
    Trim {
        segment_id: SegmentId,
        edge: TrimEdge,
        time: Micros,
    },
    /// Play another stretch of the media in the same place: the clip keeps
    /// its timeline start and length, and its source starts at
    /// `source_start`. The source length, speed and keys stay. The
    /// picture's own sound, when it is a clip of its own, slips with it.
    Slip {
        segment_id: SegmentId,
        source_start: Micros,
    },
    /// Replace the recognized words and the current words on one text material.
    ///
    /// Word times are milliseconds. The caption string becomes those words
    /// joined by spaces. Both word arrays receive this result.
    SetWords {
        material_id: MaterialId,
        words: WordColumns,
    },
    /// Place one caption for `source_id` and store its words.
    ///
    /// The caption uses the source clip's timeline range, or `span` inside
    /// it, so one transcript can be placed as a caption per line. `track_id`
    /// is created when it is missing. Word times are milliseconds on the
    /// caption's own range.
    AddCaption {
        source_id: SegmentId,
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        words: WordColumns,
        /// Boxed, so a request stays small.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        span: Option<Box<TimeRange>>,
        /// The font file the caption is set in, as `AddText`'s `face`.
        #[serde(default)]
        face: String,
        /// The model and language that heard `words`. Boxed, as `span`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        heard: Option<Box<HeardBy>>,
    },
    /// Place subtitle cues as captions on a new text lane `track_id`.
    ///
    /// The lane is flagged as subtitles and each cue becomes a caption clip
    /// with its own words. An existing `track_id`, no cues, or cues that
    /// overlap are refused, and the draft stays as it was.
    AddSubtitles {
        track_id: TrackId,
        cues: Vec<SubtitleCue>,
        /// The font file the captions are set in, as `AddText`'s `face`.
        #[serde(default)]
        face: String,
    },
    /// Place one caption on the lane of caption `like`, looking like it.
    ///
    /// The new caption copies `like`'s text look and its place on the
    /// canvas, then takes `cue`'s words. `like` must be a caption on an
    /// unlocked text lane, and the cue must fit beside the lane's clips.
    InsertCaption { like: SegmentId, cue: SubtitleCue },
    /// Place a translation of captions on a new subtitle lane `track_id`
    /// named `name`, right after the lane of the first caption it
    /// translates. Each line copies the look, canvas place, time and link
    /// of the caption it translates and says its own text, so the captions
    /// it came from stay as they are. No lines, a blank or overlong line, a
    /// `like` that is not a caption, and an existing `track_id` are refused.
    TranslateCaptions {
        track_id: TrackId,
        /// The lane's name, such as the language; empty keeps the default.
        #[serde(default)]
        name: String,
        /// The language the lines are in, by name, which the lane keeps so
        /// a re-run translates into it again; empty takes `name`.
        #[serde(default)]
        language: String,
        lines: Vec<TranslatedLine>,
    },
    /// Give the clip `source_id` was heard from new caption lines: every
    /// caption linked to it on `like`'s lane comes off, and each line is
    /// placed there looking like `like`, linked to `source_id`. `like` must
    /// be one of those captions.
    RecaptionClip {
        source_id: SegmentId,
        like: SegmentId,
        lines: Vec<SubtitleCue>,
        /// The font file a line takes when `like` has none.
        #[serde(default)]
        face: String,
        /// The model and language that heard `lines`. Boxed, as
        /// `AddCaption`'s `span`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        heard: Option<Box<HeardBy>>,
    },
    /// Place the picture's sound on an audio clip linked to `source_id`.
    ///
    /// `track_id` is created when it is missing. The picture stays where it is.
    ExtractAudio {
        source_id: SegmentId,
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
    },
    /// Give a picture whose sound was extracted its own sound back, and
    /// take the clip that sound went to off the timeline when it is still
    /// linked to the picture.
    RecoverAudio { segment_id: SegmentId },
    /// Turn one track-attribute bit on or off. Mute and solo are not gains.
    SetTrackAttribute {
        track_id: TrackId,
        bit: i32,
        on: bool,
    },
    /// Set a constant speed. Target duration becomes the source duration mapped by `speed`.
    SetConstantSpeed { segment_id: SegmentId, speed: f64 },
    /// Store a curve. `y` is speed and is linear in `x`. Target duration is the integral.
    /// With `ease`, points are put between each two at different speeds
    /// first, so the speed changes along an S ([`cutlass_model::eased_curve`]).
    SetCurveSpeed {
        segment_id: SegmentId,
        speed_id: MaterialId,
        points: Vec<SpeedPoint>,
        #[serde(default)]
        ease: bool,
    },
    /// Let the clip's pitch follow its speed (`on`), or keep the pitch as
    /// the speed changes.
    SetChangePitch { segment_id: SegmentId, on: bool },
    /// Store a blend on the outgoing segment. Target ranges still only touch.
    SetTransition {
        segment_id: SegmentId,
        transition: Box<MaterialTransition>,
    },
    /// Give the clips one group, so they move together, or take them out
    /// of their groups with an empty `group_id`.
    SetGroup {
        segment_ids: Vec<SegmentId>,
        group_id: String,
    },
    /// Paste what Copy attributes took onto each clip that can take it:
    /// the placement onto clips that draw, the volume onto clips that
    /// sound. At least one clip must take something.
    PasteAttributes {
        segment_ids: Vec<SegmentId>,
        attributes: Box<crate::ClipAttributes>,
    },
    /// Take the blend off the outgoing segment, and its material off the
    /// draft. A segment with no blend is refused.
    RemoveTransition { segment_id: SegmentId },
    /// Split `segment_id` at `at`. The time must sit outside every blend window on the track.
    Split {
        segment_id: SegmentId,
        at: Micros,
        right_id: SegmentId,
    },
    /// Store a linkage pair. `owner` is the segment the request names.
    Link {
        owner: SegmentId,
        dependent: SegmentId,
    },
    /// Drop every linkage pair `segment_id` is in, as owner or dependent.
    /// A segment in no pair is refused.
    Unlink { segment_id: SegmentId },
    /// Remove one segment. An owner takes its dependents with it when follow is on.
    Remove { segment_id: SegmentId },
    /// Store the reverse flag and the path on the video material. This does not seek.
    SetReverse {
        segment_id: SegmentId,
        reverse: bool,
        path: String,
    },
    /// Store a freeze mapping on the video material. This does not seek.
    SetFreeze {
        segment_id: SegmentId,
        freeze: Option<FreezeInfo>,
    },
    /// Activate or deactivate a clip. A deactivated clip stays on its row
    /// and keeps its edits, but is not drawn and not heard.
    SetActive { segment_id: SegmentId, active: bool },
    /// Store a horizontal mirror on the segment. The clip stays where it is.
    SetMirror {
        segment_id: SegmentId,
        horizontal: bool,
    },
    /// Store a top-to-bottom flip on the segment. The clip stays where it is.
    SetVerticalFlip {
        segment_id: SegmentId,
        vertical: bool,
    },
    /// Store the clip rotation in degrees. The clip stays where it is.
    SetRotation { segment_id: SegmentId, degrees: f64 },
    /// Store the point the picture turns and is sized about. `x` and `y`
    /// are shares of the picture's own half size from its middle, y up:
    /// 0 0 is the middle, -1 0 the middle of its left edge. A picture that
    /// is neither turned nor sized stays where it is.
    SetPivot {
        segment_id: SegmentId,
        x: f64,
        y: f64,
    },
    /// Store the picture position. `x` and `y` are fractions of half the canvas.
    SetPosition {
        segment_id: SegmentId,
        x: f64,
        y: f64,
    },
    /// Store the picture scale on the uniform value and on the width. With
    /// uniform scale on the height takes it too; with it off the height
    /// keeps its share of the width.
    SetScale { segment_id: SegmentId, scale: f64 },
    /// Turn uniform scale on, one value driving both axes, or off, each
    /// axis on its own. The picture keeps its size either way.
    SetUniformScale { segment_id: SegmentId, on: bool },
    /// Store the picture's width and height scales, each on its own, as
    /// they are drawn with uniform scale off; a negative one flips that
    /// axis. The switch stays as it was.
    SetScaleAxes {
        segment_id: SegmentId,
        x: f64,
        y: f64,
    },
    /// Store the picture opacity. `1` is solid and `0` is clear.
    SetOpacity { segment_id: SegmentId, opacity: f64 },
    /// Blur the clip along its own movement: `frames` of its travel are
    /// smeared at each frame, 0 for none, up to 4. A clip that stands
    /// still stays sharp.
    SetMoveBlur { segment_id: SegmentId, frames: f64 },
    /// Round a video, photo or compound clip's corners by `corners`, and
    /// draw a border `border_width` wide in `border_color` (`#rrggbb`) just
    /// inside its edge, both in canvas pixels at scale 1. A part left out
    /// stays as it is; 0 takes it off.
    SetClipEdge {
        segment_id: SegmentId,
        #[serde(default)]
        corners: Option<f64>,
        #[serde(default)]
        border_width: Option<f64>,
        #[serde(default)]
        border_color: Option<String>,
    },
    /// Show the clip only where another picture clip of the same timeline,
    /// `source_id`, is drawn: by its coverage or its brightness, inverted
    /// with `invert`. That clip is then not drawn on its own. `None` takes
    /// the matte off.
    SetMatte {
        segment_id: SegmentId,
        #[serde(default)]
        source_id: Option<SegmentId>,
        #[serde(default)]
        mode: MatteMode,
        #[serde(default)]
        invert: bool,
    },
    /// Draw compound clip `segment_id` as a group when `on`: its clips
    /// straight onto the canvas through its pose, so nothing is cut at its
    /// canvas's edge and, in 3D, its clips keep their depth and turn about
    /// its pivot. Off draws it as one picture of its own canvas.
    SetFrameless { segment_id: SegmentId, on: bool },
    /// Set the segment gain. This is not mute, solo, or a fade.
    SetVolume { segment_id: SegmentId, volume: f64 },
    /// Store the loudness a sound clip was brought to and the gain, in dB,
    /// a measure of its sound found for it; `None` takes it off. The gain
    /// plays under the clip's volume.
    SetNormalize {
        segment_id: SegmentId,
        #[serde(default)]
        normalize: Option<Normalize>,
    },
    /// Play one side of a stereo clip in both ears; `None` plays each side
    /// where it is.
    SetFillChannel {
        segment_id: SegmentId,
        #[serde(default)]
        side: Option<FillChannel>,
    },
    /// Change a clip's voice with a voice filter or character, by id, and
    /// an amount from 0 to 1; `None` is the original voice.
    SetVoice {
        segment_id: SegmentId,
        #[serde(default)]
        voice: Option<VoiceChange>,
    },
    /// Clean a clip's sound: Reduce noise on or off, and Enhance voice at
    /// `enhance` (0 to 100) or off with `None`. Both off plays its file
    /// again. The cleaned copy is made apart from the draft.
    SetCleanVoice {
        segment_id: SegmentId,
        #[serde(default)]
        reduce_noise: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        enhance: Option<f64>,
    },
    /// Store fade-in and fade-out durations. The segment volume stays.
    SetFade {
        segment_id: SegmentId,
        /// The new fade record's id when the clip has none; left empty, one
        /// is made from the clip's id.
        #[serde(default)]
        fade_id: MaterialId,
        fade_in: Micros,
        fade_out: Micros,
    },
    /// Store the crop quad. Ratio and scale stay.
    SetCrop { segment_id: SegmentId, crop: Crop },
    /// Frame a picture clip on the canvas: `fill` crops its media to the
    /// canvas's shape about the middle, so at scale 1 it covers the canvas
    /// and nothing is letterboxed; `fit` takes the crop off, so all of it
    /// shows inside the canvas. Scale and keys stay. A fill with a `focus`
    /// is about that point instead, as near it as the picture's edges let.
    SetFit {
        segment_id: SegmentId,
        fit: CanvasFit,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        focus: Option<FitFocus>,
    },
    /// Size and place a title so its letters' ink fills the box `left`,
    /// `top`, `width`, `height`, in canvas pixels from the top left: as
    /// large as fits in its own shape, or stretched to it both ways.
    /// `measured` is what the title's letters measure, filled in by the
    /// host, which holds the faces; without it nothing can be fitted.
    FitText {
        segment_id: SegmentId,
        left: f64,
        top: f64,
        width: f64,
        height: f64,
        #[serde(default)]
        stretch: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        measured: Option<Box<cutlass_model::TextInk>>,
    },
    /// Steady a video clip at `level` (1 cuts least, 2 recommended, 3 most
    /// stable), or stop at 0 or below. The kept camera path stays.
    SetStable { segment_id: SegmentId, level: i64 },
    /// Enhance a video clip's quality at `level` (1 HD, 2 UHD), or stop at
    /// 0 or below. The enhanced copy is made apart from the draft.
    SetEnhance { segment_id: SegmentId, level: i64 },
    /// Reduce a video clip's noise at `level` (1 Weak, 2 Strong), or stop
    /// at 0 or below. The denoised copy is made apart from the draft.
    SetDenoise { segment_id: SegmentId, level: i64 },
    /// Even out a video clip's brightness from frame to frame at `level`
    /// (1), or stop at 0 or below. The evened copy is made apart from the
    /// draft.
    SetDeflicker { segment_id: SegmentId, level: i64 },
    /// Fill a video clip with frames made between its own, to `fps` frames
    /// a second (30, 50 or 60) however slow it plays, or stop at 0 or
    /// below. The filled copy is made apart from the draft.
    SetInterpolate { segment_id: SegmentId, fps: i64 },
    /// Light a video clip again with the preset `preset` at `strength` (0
    /// to 1), or stop with an empty preset. The Custom light takes `color`
    /// (`#rrggbb`, empty for its default) and `angle` (degrees, 0 from the
    /// right, 90 from above). The depth it is lit from is made apart from
    /// the draft.
    SetRelight {
        segment_id: SegmentId,
        preset: String,
        strength: f64,
        color: String,
        angle: f64,
    },
    /// Cut a video clip to `ratio`, one of `Reframe::RATIOS`, following
    /// its subject, holding as still as `stability` (1 Flexible, 2
    /// Default, 3 Stable) and following as fast as `speed` (1 Fast, 2
    /// Default, 3 Slow); or stop with an empty ratio. Where the subject is
    /// is found apart from the draft.
    SetReframe {
        segment_id: SegmentId,
        ratio: String,
        stability: i64,
        speed: i64,
    },
    /// Blur a video clip along how things move through it, or stop when
    /// `on` is false. `blur` is the blur's length as a share of a frame's
    /// time and `blend` the share of the sharp frame mixed back in, both 0
    /// to 1; `direction` is 0 both ways, 1 forward or 2 backward; `times`
    /// is 1, 2, 4 or 6 frames made across each blur. The blurred copy is
    /// made apart from the draft.
    SetMotionBlur {
        segment_id: SegmentId,
        on: bool,
        blur: f64,
        blend: f64,
        direction: i64,
        times: i64,
    },
    /// Replace the text material's string. Word columns stay as stored.
    SetTextContent {
        segment_id: SegmentId,
        content: String,
    },
    /// Store the text size. An empty face path is filled when `face` is not.
    SetTextSize {
        segment_id: SegmentId,
        size: f64,
        #[serde(default)]
        face: String,
    },
    /// Store the text color. An empty string is white. An empty face path is filled.
    SetTextColor {
        segment_id: SegmentId,
        color: String,
        #[serde(default)]
        face: String,
    },
    /// Store left, center, or right across, or top, middle, or bottom down a
    /// vertical column (3 to 5). An empty line width takes `line_width`, and
    /// so does turning the text vertical or back.
    SetTextAlign {
        segment_id: SegmentId,
        alignment: i32,
        #[serde(default)]
        face: String,
        line_width: f64,
    },
    /// Turn bold, italic and underline on or off over the whole text. An
    /// empty face path is filled.
    SetTextPattern {
        segment_id: SegmentId,
        bold: bool,
        italic: bool,
        underline: bool,
        #[serde(default)]
        face: String,
    },
    /// Lean a text clip's letters `degrees` right of upright, -45 to 45,
    /// each about its line's baseline; 0 stands them up. It adds to
    /// italic, and to the lean an italic face is drawn with.
    SetTextSlant { segment_id: SegmentId, degrees: f64 },
    /// Turn bold, italic or underline on or off for the letters from
    /// `start` up to `end`, which count characters of the words; a part
    /// that is `None` stays as it is. A plain title becomes a rich one.
    /// An empty face path is filled.
    SetTextRangePattern {
        segment_id: SegmentId,
        start: usize,
        end: usize,
        bold: Option<bool>,
        italic: Option<bool>,
        underline: Option<bool>,
        #[serde(default)]
        face: String,
    },
    /// Paint the letters from `start` up to `end`, which count characters
    /// of the words, solid `color` ("#rrggbb"); an empty color gives them
    /// back the title's own. A plain title becomes a rich one; a caption
    /// is refused. Setting or keying the title's color repaints every
    /// range. An empty face path is filled.
    SetTextRangeColor {
        segment_id: SegmentId,
        start: usize,
        end: usize,
        color: String,
        #[serde(default)]
        face: String,
    },
    /// Store extra space between letters, as a fraction of the text size.
    SetLetterSpacing {
        segment_id: SegmentId,
        spacing: f64,
        #[serde(default)]
        face: String,
    },
    /// Store extra space between lines, as a fraction of the text size.
    SetLineSpacing {
        segment_id: SegmentId,
        spacing: f64,
        #[serde(default)]
        face: String,
    },
    /// Store the wrap width in pixels. Zero keeps the run on one line.
    SetLineWidth {
        segment_id: SegmentId,
        width: f64,
        #[serde(default)]
        face: String,
    },
    /// Store the face file name on a text clip.
    SetTextFont { segment_id: SegmentId, face: String },
    /// Set a text clip's face along the axes it varies on, written as
    /// `wght=650,wdth=80`: each axis by its tag and a value in the axis's
    /// own units. Empty leaves the face as its file has it.
    SetTextFontAxes { segment_id: SegmentId, axes: String },
    /// Turn OpenType features on or off on a text clip, written as
    /// `tnum=1,liga=0`: each feature by its tag, 1 on and 0 off. Empty
    /// leaves the face's own defaults.
    SetTextFontFeatures {
        segment_id: SegmentId,
        features: String,
    },
    /// Ring the letters in `color`, `width` ems wide. An empty color
    /// takes the outline off.
    SetTextOutline {
        segment_id: SegmentId,
        color: String,
        width: f64,
    },
    /// Cast a shadow in `color`, `distance` hundredths of an em toward
    /// `angle` degrees, blurred by `blur` from 0 to 1. An empty color takes
    /// the shadow off.
    SetTextShadow {
        segment_id: SegmentId,
        color: String,
        distance: f64,
        angle: f64,
        blur: f64,
    },
    /// Make the text's shadow `opacity` from 0 to 1, on or off.
    SetTextShadowOpacity { segment_id: SegmentId, opacity: f64 },
    /// Bend the text's lines along an arc `degrees` wide, from -360 to
    /// 360: above zero they arch up, below zero they dip. Off keeps the
    /// degrees and draws the lines straight.
    SetTextCurve {
        segment_id: SegmentId,
        on: bool,
        degrees: f64,
    },
    /// Fill a text clip's letters drawn in its text color with a gradient
    /// of 2 to 8 stops, each `#rrggbb` or `#rrggbbaa` at 0 to 1, across the
    /// letters at `angle` degrees clockwise from left to right, or out from
    /// their middle when `radial`. No stops takes the gradient off.
    SetTextGradient {
        segment_id: SegmentId,
        #[serde(default)]
        stops: Vec<cutlass_model::GradientStop>,
        #[serde(default)]
        angle: f64,
        #[serde(default)]
        radial: bool,
    },
    /// Ring a text clip's lines round a whole circle, the letters spread
    /// evenly with the seam at the bottom, or take the ring off. `radius`
    /// is how far the first line's baseline lies from the circle's middle,
    /// in ems of the text size, up to 100; 0 keeps the letters' own
    /// spacing. Ringing turns the curve on; the curve's sign stands the
    /// letters outside (zero and above) or inside.
    SetTextCurveFit {
        segment_id: SegmentId,
        fit: bool,
        #[serde(default)]
        radius: f64,
    },
    /// Type a title in evenly, one character after another, spaces and
    /// line breaks too: `rate` characters a second, up to 1000, or over
    /// `duration` microseconds when the rate is 0 (0 is the rest of the
    /// clip), from `delay` microseconds after the clip starts. `caret`
    /// draws a bar where the next character goes, `caret_color` (empty is
    /// the text color) and `caret_width` ems wide (left out 0.06, at most
    /// 0.5), blinking `caret_blink` times a second, at most 10, while
    /// nothing is typed (0 stays lit). `on` false takes typing off.
    SetTextTyping {
        segment_id: SegmentId,
        on: bool,
        #[serde(default)]
        rate: f64,
        #[serde(default)]
        duration: i64,
        #[serde(default)]
        delay: i64,
        #[serde(default)]
        caret: bool,
        #[serde(default)]
        caret_color: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caret_width: Option<f64>,
        #[serde(default)]
        caret_blink: f64,
    },
    /// Make the letters glow in `color`, `strength` and `range` from 0 to 1.
    /// The glow is a bloom effect the clip points at; `glow_id` names a new
    /// one when the clip has none of its own. An empty color takes it off.
    /// `rays` streams it out of the letters as rays of light, leaning
    /// `lean` degrees right and up, at most 45 either way; either left out
    /// keeps what the glow has.
    SetTextGlow {
        segment_id: SegmentId,
        glow_id: MaterialId,
        color: String,
        strength: f64,
        range: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rays: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lean: Option<[f64; 2]>,
        /// As bright round thin letters as round heavy ones.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        even: Option<bool>,
    },
    /// Fill a box behind the letters in `color` at `alpha`, its corners
    /// rounded by `round` from 0 to 1. An empty color takes the box off.
    SetTextBackground {
        segment_id: SegmentId,
        color: String,
        alpha: f64,
        round: f64,
    },
    /// Lay the title's background out: a box around each line with
    /// `lines`, or one around them all; `width` and `height` ems of room
    /// around the letters, each from 0 to 1; moved `offset_x` ems right and
    /// `offset_y` up, each from -1 to 1. Kept with the background on or off.
    SetTextBackgroundBox {
        segment_id: SegmentId,
        lines: bool,
        width: f64,
        height: f64,
        offset_x: f64,
        offset_y: f64,
    },
    /// Shape the title's background as the [`cutlass_model::Bubble`] keyed
    /// `bubble`, or a plain box again when it is empty. A title with no
    /// background yet gets a white one, and white letters turn black.
    SetTextBubble {
        segment_id: SegmentId,
        bubble: String,
    },
    /// Draw the caption in the style keyed `style` (one of
    /// [`cutlass_model::CAPTION_STYLE_KEYS`]), or plain when it is empty.
    SetCaptionStyle {
        segment_id: SegmentId,
        style: String,
    },
    /// Record the caption template the caption is styled with, by its id
    /// and name, or take the record off when `resource_id` is empty. Its
    /// look is set by the requests that go with it.
    SetCaptionTemplate {
        segment_id: SegmentId,
        resource_id: String,
        name: String,
    },
    /// Mark word `word` of the caption as a keyword, drawn in the style's
    /// spoken look while it shows, or take the mark off.
    SetCaptionKeyword {
        segment_id: SegmentId,
        word: usize,
        on: bool,
    },
    /// Start each letter of a caption word `millis` after the one before
    /// it, from 0 to [`crate::MAX_CAPTION_STAGGER_MS`].
    SetCaptionStagger { segment_id: SegmentId, millis: i64 },
    /// Draw the caption style's marking colour as `color`, `#rrggbb`, or as
    /// the style's own again when it is empty.
    SetCaptionAccent {
        segment_id: SegmentId,
        color: String,
    },
    /// Place a new text clip saying `content` in `face`, from `start` for
    /// `duration`. `track_id` is created as a text row when it is missing.
    AddText {
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        start: Micros,
        duration: Micros,
        content: String,
        face: String,
    },
    /// Place a new clip of one `color` (`#RRGGBB`) from `start` for
    /// `duration` on picture row `track_id`, a video row made when it is
    /// missing. Flat it fills the canvas; put in 3D it is a card the
    /// canvas's size.
    AddColor {
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        start: Micros,
        duration: Micros,
        color: String,
    },
    /// Place a new `kind` shape from `start` for `duration` on `track_id`,
    /// a sticker row made when it is missing.
    AddShape {
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        start: Micros,
        duration: Micros,
        kind: ShapeKind,
    },
    /// Place a shape drawn with the pen through `points`, in canvas pixels
    /// from the canvas middle with y up, from `start` for `duration` on
    /// `track_id`. The clip sits where the drawing was. A closed path is
    /// filled; an open one is a line.
    DrawShape {
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        start: Micros,
        duration: Micros,
        points: Vec<ShapePoint>,
        closed: bool,
    },
    /// Make the shape `width` by `height` canvas pixels. Its points are
    /// stretched to the new size; the clip's scale stays.
    SetShapeSize {
        segment_id: SegmentId,
        width: f64,
        height: f64,
    },
    /// Fill the shape with `color` at `opacity` from 0 to 1. An empty color
    /// takes the fill off, and the keys on its color with it.
    SetShapeFill {
        segment_id: SegmentId,
        color: String,
        opacity: f64,
    },
    /// Fill the shape from its fill colour to `gradient`'s end colour, or
    /// flat with `None`.
    SetShapeGradient {
        segment_id: SegmentId,
        gradient: Option<cutlass_model::ShapeGradient>,
    },
    /// Stroke the shape's outline `width` canvas pixels wide in `color` at
    /// `opacity`, solid (0), dashed (1) or dotted (2). A width of 0 takes
    /// the stroke off.
    SetShapeStroke {
        segment_id: SegmentId,
        color: String,
        width: f64,
        opacity: f64,
        /// Left out, solid (0).
        #[serde(default)]
        style: i32,
    },
    /// Draw the shape's stroke with `cap` ends (a line's two ends, a
    /// trimmed stroke's ends and each dash) and `join` corners.
    SetShapeStrokeEnds {
        segment_id: SegmentId,
        cap: cutlass_model::StrokeCap,
        join: cutlass_model::StrokeJoin,
    },
    /// Round the shape's corners by `radius` canvas pixels: one value for
    /// every corner, or one per corner. Zeros take the rounding off.
    SetShapeCorners {
        segment_id: SegmentId,
        /// One number, or a list of one or four.
        #[serde(deserialize_with = "one_or_many")]
        radius: Vec<f64>,
    },
    /// Cast a `color` shadow `distance` canvas pixels away at `angle`
    /// degrees, at `opacity`. An opacity of 0 takes the shadow off.
    SetShapeShadow {
        segment_id: SegmentId,
        color: String,
        distance: f64,
        angle: f64,
        opacity: f64,
    },
    /// Fade the shape's edge out over `softness` canvas pixels, 0 to 2048;
    /// a soft circle is a glow. 0 makes the edge hard again.
    SetShapeSoftness {
        segment_id: SegmentId,
        softness: f64,
    },
    /// Light the outside of the shape with a `color` glow, its filled
    /// outline blurred `radius` canvas pixels (0 to 2048) at `opacity`,
    /// kept outside the outline. A radius or an opacity of 0 takes it off.
    SetShapeGlow {
        segment_id: SegmentId,
        color: String,
        radius: f64,
        opacity: f64,
    },
    /// Blur what is drawn behind the shape, inside its outline, as frosted
    /// glass does: `frost` 0 for none, 1 as the Frosted effect blurs, up
    /// to 3.
    SetShapeFrost { segment_id: SegmentId, frost: f64 },
    /// Make the shape a pane of curved glass: what is behind it bends
    /// through its rounded edge. `edge` is how far in from the outline it
    /// curves, a share of half the shape's shorter side; `bend`, `shine`
    /// and `split` how much it bends what is behind, lights its rim and
    /// parts colours at the edge; each 0 to 1. `light` is where the light
    /// comes from, degrees counterclockwise from the right. `bend`,
    /// `shine` and `split` all 0 take the glass off. Its fill tints the
    /// glass and its frost blurs it.
    SetShapeGlass {
        segment_id: SegmentId,
        edge: f64,
        bend: f64,
        shine: f64,
        split: f64,
        light: f64,
    },
    /// Draw only the part of the shape's stroke from `start` to `end` of
    /// its outline, each 0 to 1 from the outline's first point, moved
    /// along by `offset` outline lengths. 0 to 1 draws all of it.
    SetShapeTrim {
        segment_id: SegmentId,
        start: f64,
        end: f64,
        #[serde(default)]
        offset: f64,
    },
    /// Place the bundled effect `effect_id`, such as `recipe/shake`, from
    /// `start` for `duration`. `track_id` is created as an effect row when
    /// it is missing.
    AddEffect {
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        start: Micros,
        duration: Micros,
        effect_id: String,
    },
    /// Run the effect clip `segment_id` over the picture clip `clip` alone,
    /// or with `None` over every picture below it again.
    BindEffect {
        segment_id: SegmentId,
        clip: Option<SegmentId>,
    },
    /// Run the effect clip `segment_id` over the main row's clips alone,
    /// drawn just over them and under every overlay, title and sticker.
    /// `BindEffect` aims it elsewhere again.
    EffectOnMainVideo { segment_id: SegmentId },
    /// Blend the clip with the picture below by `mode`, a blend package id
    /// such as `blend-multiply`. Normal or empty takes the blend off.
    /// `material_id` names the new `mix_mode` material.
    SetBlend {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        mode: String,
    },
    /// Turn the clip's Blend switch on or off. Off, it is drawn solid and
    /// mixed normally, its opacity and mode kept for when it is on again.
    SetBlendOn { segment_id: SegmentId, on: bool },
    /// Mark the clip as a template slot, editable text, or the music, or
    /// take its mark off with `None`. A draft has one music clip.
    SetTemplateMark {
        segment_id: SegmentId,
        mark: Option<TemplateMark>,
    },
    /// Put an adjustment layer from `start` for `duration` on `track_id`,
    /// an adjust row made when it is missing. Its sliders, set with
    /// [`Request::SetAdjust`], run over every picture below it.
    AddAdjustment {
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        start: Micros,
        duration: Micros,
    },
    /// Put a camera from `start` for `duration` on `track_id`, a camera row
    /// made at the top when it is missing, its lens `lens` mm on a 36 mm
    /// frame (50 sees the canvas as it is). The top camera at a time sees
    /// every clip in 3D. It stands where the default camera does: move it
    /// with [`Request::SetPosition`], [`Request::SetSpace`] (depth, tilt
    /// looking up, turn looking right) and [`Request::SetRotation`] (roll),
    /// and key it like any clip; `KFTypeCameraLens` keys the lens.
    ///
    /// With `preset`, a Cutlass camera move (`cutlass-camera-push-in` and
    /// the rest of [`cutlass_model::CAMERA_PRESETS`]) plays across it, and
    /// the picture clips under it are put in 3D so it sees them. When
    /// none of them is off the canvas plane yet, their rows are spread in
    /// depth, the bottom row farthest, each sized and placed so the camera
    /// at rest sees them as they were flat, and the camera draws the rows
    /// behind the top one a little softer the farther back they are (a
    /// blur of 0.3, focused on the canvas plane; see
    /// [`Request::SetCameraFocus`]).
    AddCamera {
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        start: Micros,
        duration: Micros,
        lens: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preset: Option<String>,
    },
    /// Play a Cutlass camera move across the camera clip, or take it off
    /// with `None`. The clips it sees are left as they are.
    SetCameraPreset {
        segment_id: SegmentId,
        preset: Option<String>,
    },
    /// Set a camera clip's lens, in mm on a 36 mm frame.
    SetCameraLens { segment_id: SegmentId, lens: f64 },
    /// Set what a camera clip keeps sharp: `depth` in the scene in half
    /// canvas widths toward the viewer, as a clip's depth is (0 is the
    /// canvas plane), and `blur` from 0 (all sharp) to 1, how soft the
    /// clips off that depth are drawn. `KFTypeCameraFocus` and
    /// `KFTypeCameraBlur` key them.
    SetCameraFocus {
        segment_id: SegmentId,
        depth: f64,
        blur: f64,
    },
    /// Set the blades of a camera clip's iris, which shape what it draws
    /// off its focus: 0 for a round opening, else 3 to 9, straight edges
    /// with a corner at the top.
    SetCameraBlades { segment_id: SegmentId, blades: u8 },
    /// Draw the clip in 3D (`on`) or flat, with its depth `z` toward the
    /// viewer in half canvas widths and its tilts in degrees: `rotation_x`
    /// tips its top away, `rotation_y` turns its right edge away. On a
    /// camera they are its depth, its tilt looking up and its turn looking
    /// right, and it stays in 3D. Flat, the values are kept.
    SetSpace {
        segment_id: SegmentId,
        on: bool,
        z: f64,
        rotation_x: f64,
        rotation_y: f64,
    },
    /// Light and play a 3D model clip. Every field but `segment_id` may be
    /// left out and then keeps its value: `light` is `studio`, `soft`,
    /// `hard` or `flat`, turned `light_angle` degrees round the model (-180
    /// to 180) and raised `light_height` (-90 to 90) from the light's own
    /// place; `animation` is the number of one of the file's animations,
    /// from 0, or `"none"` to stand still; `loop` starts it over when it
    /// ends, and off holds its last pose; `shadow` draws one on the ground
    /// under the model.
    SetModel {
        segment_id: SegmentId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        light: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        light_angle: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        light_height: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        animation: Option<serde_json::Value>,
        #[serde(default, rename = "loop", skip_serializing_if = "Option::is_none")]
        repeats: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shadow: Option<bool>,
    },
    /// Put the point a clip in 3D tilts and turns about `depth` toward the
    /// viewer from the card, in half canvas widths: 0 is the card's own
    /// pivot, and a negative depth a point behind it, round which a turn
    /// swings the card as a carousel's cards go round. On a camera it is
    /// the point it turns about, `depth` along z from it before it turns
    /// (negative ahead of it), so it orbits that point instead of turning
    /// about its eye.
    SetPivotDepth { segment_id: SegmentId, depth: f64 },
    /// Make a clip in 3D a slab `thickness` half canvas widths deep at its
    /// scale 1, from 0 (a flat card, the default) to 1, its sides (and its
    /// back when that is hidden) `edge`, `#rrggbb`, or a mid grey when
    /// empty. Not on a camera.
    SetThickness {
        segment_id: SegmentId,
        thickness: f64,
        #[serde(default)]
        edge: String,
    },
    /// Curl a clip in 3D `bend` degrees across its width (positive takes
    /// its sides away from the viewer) and push it toward the viewer by a
    /// wave across the canvas, `wave` half canvas widths high and
    /// `wave_length` long (0 reads as 1) starting at `wave_phase` degrees,
    /// so a row of cards with one wave is one ribbon. Not on a camera.
    SetBend {
        segment_id: SegmentId,
        bend: f64,
        #[serde(default)]
        wave: f64,
        #[serde(default)]
        wave_length: f64,
        #[serde(default)]
        wave_phase: f64,
    },
    /// See a clip in 3D through a small camera of its own with a `lens` in
    /// mm (10 to 200, shorter for a stronger curl), square in front of its
    /// pivot, so its bend and tilts look the same wherever on the canvas it
    /// sits; 0 is the canvas's camera again. Not on a camera.
    SetOwnCamera { segment_id: SegmentId, lens: f64 },
    /// Leave a clip in 3D out while the camera sees its back (`hide`), or
    /// draw its back mirrored as before. Not on a camera.
    SetHideBack { segment_id: SegmentId, hide: bool },
    /// Put the bundled filter `filter_id`, such as `look/warm`, from `start`
    /// for `duration` on `track_id`, a filter row made when it is missing.
    /// It runs over every picture below it; its strength is set with
    /// [`Request::SetEffectStrength`].
    AddFilter {
        track_id: TrackId,
        segment_id: SegmentId,
        material_id: MaterialId,
        start: Micros,
        duration: Micros,
        filter_id: String,
    },
    /// Set HSL colour `color`, 0 red to 7 magenta, on the clip: `hue`,
    /// `saturation` and `lightness` from -1 to 1. All zero takes it off.
    SetHsl {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        color: u8,
        hue: f64,
        saturation: f64,
        lightness: f64,
    },
    /// Set the clip's curve `channel` (`rgb`, `red`, `green` or `blue`) to
    /// `points`, each `[x, y]` from 0 to 1. None, or the diagonal, is the
    /// straight line.
    SetCurve {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        channel: String,
        points: Vec<[f64; 2]>,
    },
    /// Set the clip's colour wheel `wheel` (`lift`, `gamma` or `gain`): the
    /// puck at `x`, `y` inside the unit circle, the ring at `luma`.
    SetWheel {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        wheel: String,
        x: f64,
        y: f64,
        luma: f64,
    },
    /// Give each clip of `to` the colour work of `from` in place of its
    /// own: the Adjust sliders, HSL, curves, wheels and LUT, each copy
    /// named from `material_ids` in turn (one a part a clip). Their own
    /// colour keys come off. A clip on a locked row, or one that takes no
    /// colour, is passed over.
    ApplyGrade {
        from: SegmentId,
        to: Vec<SegmentId>,
        material_ids: Vec<MaterialId>,
    },
    /// Give each clip of `to` the colour work `parts` (a colour preset's)
    /// in place of its own, each copy named from `material_ids` in turn
    /// (one a part a clip). Their own colour keys come off. A clip on a
    /// locked row, or one that takes no colour, is passed over.
    SetGrade {
        to: Vec<SegmentId>,
        parts: Vec<crate::GradePart>,
        material_ids: Vec<MaterialId>,
    },
    /// Hold skin colours back from the clip's LUT, so faces stay natural,
    /// or stop. The LUT is stored again as `material_id`.
    SetLutSkin {
        segment_id: SegmentId,
        material_id: MaterialId,
        protect: bool,
    },
    /// Correct the clip's colour cast and exposure: `measured` holds the
    /// Adjust sliders by name at full intensity (`None` keeps what the
    /// clip measured), played at `intensity` from 0 to 1; 0 takes it off.
    /// The sliders themselves stay as they are.
    SetColorCorrection {
        segment_id: SegmentId,
        material_id: MaterialId,
        measured: Option<std::collections::BTreeMap<String, f64>>,
        intensity: f64,
    },
    /// Put a LUT on the clip: `cube` is a `.cube` file's text, kept on the
    /// clip under `name`. `None` keeps the clip's table and sets its
    /// `strength`, from 0 to 1; an empty text takes the LUT off.
    SetLut {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        name: String,
        cube: Option<String>,
        strength: f64,
    },
    /// Key `color` (`#rrggbb`) out of the clip with `strength` and
    /// `shadow`, its edge softened by `feather` and pulled in by
    /// `clean_up`, each 0 to 1 (the edge 0 when left out). An empty colour
    /// takes the key off.
    SetChroma {
        segment_id: SegmentId,
        material_id: MaterialId,
        color: String,
        strength: f64,
        shadow: f64,
        #[serde(default)]
        feather: f64,
        #[serde(default)]
        clean_up: f64,
    },
    /// Key the outline of the clip's pen mask at `index` (0 the first) at
    /// `offset` from the clip's start: `points` is each anchor there, in
    /// the drawing's order and its box's units.
    KeyMaskPoints {
        segment_id: SegmentId,
        #[serde(default)]
        index: usize,
        offset: Micros,
        points: Vec<[f64; 2]>,
    },
    /// Lift a copy of the picture clip `segment_id` onto its own lane
    /// `track_id` (opened just above the clip's when missing) as clip
    /// `lift_id` from `start` to `end`: the same footage at the same times,
    /// framed and posed as the clip, so it lies exactly on the clip where
    /// they overlap and may run before and after it. It leaves the clip's
    /// masks, transition, animations, markers and beats; `mask` (and `art`
    /// for a pen or brush) cuts the object out.
    Lift {
        segment_id: SegmentId,
        lift_id: SegmentId,
        track_id: TrackId,
        start: Micros,
        end: Micros,
        #[serde(default)]
        mask: Option<cutlass_effects::Mask>,
        #[serde(default)]
        art: Option<cutlass_effects::MaskArt>,
    },
    /// Mask the clip with `mask`, in the clip's own frame, or take its mask
    /// off with `None`. A pen or brush mask is drawn from `art`, as in
    /// [`Request::AddMask`].
    SetMask {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        mask: Option<cutlass_effects::Mask>,
        /// What a pen or brush mask is drawn from; a mask already drawn
        /// keeps its own when this is left out.
        #[serde(default)]
        art: Option<cutlass_effects::MaskArt>,
    },
    /// Put `mask` at the end of the clip's masks, as record `material_id`;
    /// with `color`, at the end of the masks on its colour work. A clip
    /// lists eight of each at most.
    AddMask {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        mask: cutlass_effects::Mask,
        /// What a text, brush or pen mask is drawn from.
        #[serde(default)]
        art: Option<cutlass_effects::MaskArt>,
        #[serde(default)]
        color: bool,
    },
    /// Make the clip's mask at `index` (0 the first) into `mask`. A record
    /// another clip shares stays theirs and this clip gets its own, named
    /// `material_id`, with its keys.
    EditMask {
        segment_id: SegmentId,
        index: usize,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        mask: cutlass_effects::Mask,
        /// A new drawing for a text, brush or pen mask; without one it
        /// keeps its own.
        #[serde(default)]
        art: Option<cutlass_effects::MaskArt>,
        #[serde(default)]
        color: bool,
    },
    /// Take the clip's mask at `index` off, with its keys.
    RemoveMask {
        segment_id: SegmentId,
        index: usize,
        #[serde(default)]
        color: bool,
    },
    /// Move the clip's mask at `from` to place `to`; masks join in their
    /// order, so this changes what each one adds to or takes from.
    MoveMask {
        segment_id: SegmentId,
        from: usize,
        to: usize,
        #[serde(default)]
        color: bool,
    },
    /// Cut the video clip down to `selection`, the object click-to-select
    /// found, or take its selection off with `None`.
    SetSelection {
        segment_id: SegmentId,
        material_id: MaterialId,
        selection: Option<cutlass_effects::Selection>,
    },
    /// Remove BG: set the video clip's matting (how its subject is found,
    /// its edge, its outline and Custom removal's picks), or take it off
    /// with `None`. The matte itself is made by a job after.
    SetMatting {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        matting: Option<cutlass_effects::Matting>,
    },
    /// AI remove: set what the video clip has taken out (picks followed
    /// through the clip, and how far the hole grows), or take it off with
    /// `None`. The filled frames are made by a job after.
    SetRemoval {
        segment_id: SegmentId,
        material_id: MaterialId,
        removal: Option<cutlass_effects::Removal>,
    },
    /// Make `followers` (video, sticker or text clips) follow the video clip
    /// `target` along `path`, the target's corners on the canvas frame by
    /// frame. Each follower keeps its offset from the target at `anchor`,
    /// the time the box was drawn at. The path is kept as the
    /// `video_tracking` record `tracking_id`. A clip in `masks` has its
    /// mask follow instead.
    Track {
        target: SegmentId,
        followers: Vec<SegmentId>,
        tracking_id: MaterialId,
        anchor: Micros,
        path: cutlass_model::TrackPath,
        /// Masks that follow instead, each with the path in its clip's own
        /// frame (-1 to 1, y up).
        #[serde(default)]
        masks: Vec<TrackedMask>,
        /// Whether the followers grow with the target and keep their gap
        /// to it in proportion; both when left out.
        #[serde(default)]
        with: cutlass_model::FollowWith,
    },
    /// Camera tracking: move video clip `segment_id`'s own picture so the
    /// subject along `path`, its corners on the canvas frame by frame as
    /// the clip is drawn without camera tracking, holds still where it is
    /// at `anchor`. `with` zooms to hide the picture's edges, keeps the
    /// subject's size, and blurs a copy of the picture behind it (stored
    /// as canvas `canvas_id` when the clip has none). The path is kept as
    /// the `lock_object` record `lock_id`, which replaces any the clip had,
    /// and the clip's Auto reframe goes, as the two cannot both move it.
    LockObject {
        segment_id: SegmentId,
        lock_id: MaterialId,
        anchor: Micros,
        path: cutlass_model::TrackPath,
        /// Half the clip's picture across and up on the canvas at scale 1,
        /// in canvas halves: what Fit to canvas covers the canvas with.
        picture: (f64, f64),
        #[serde(default)]
        with: cutlass_model::LockWith,
        canvas_id: MaterialId,
    },
    /// Stop camera tracking on `segment_id`: the keys it wrote go, with
    /// its record and the blurred backdrop it added.
    Unlock { segment_id: SegmentId },
    /// Stop `segment_id` following the track it lists, and take off the
    /// keys the track wrote: its pose keys, or its mask's when its mask
    /// followed.
    Untrack { segment_id: SegmentId },
    /// Limit the clip's colour work, or an adjustment layer, to `mask`, or
    /// take that limit off with `None`.
    SetColorMask {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        mask: Option<cutlass_effects::Mask>,
    },
    /// Set the adjust slider `key`, its reference name such as
    /// `temperature`, to `value`: -1 to 1, or 0 to 1 for fade, sharpen and
    /// grain. Zero takes it off. `material_id` names a new slider material.
    SetAdjust {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        key: String,
        value: f64,
    },
    /// Set Retouch's skin slider `key` on a video or photo clip, such as
    /// `skin_smooth`, to `value` from 0 to 1, stored as the adjust sliders
    /// are. Zero takes it off. `material_id` names a new slider material.
    /// The faces it touches up are found by a job and kept with the
    /// project; a clip whose faces are not found yet is drawn as it is.
    SetSkin {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        key: String,
        value: f64,
    },
    /// Store `value`, from 0 to 1, as the strength of the effect, filter,
    /// or adjustment the clip uses. When another clip uses that material too,
    /// a copy named `material_id` takes its place on this clip only.
    SetEffectStrength {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        value: f64,
    },
    /// Set the control `control` (such as `speed`) of the recipe effect the
    /// clip uses to `value`, inside the control's range. When another clip
    /// uses that material too, a copy named `material_id` takes its place on
    /// this clip only.
    SetEffectControl {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        control: String,
        value: f64,
    },
    /// Run the recipe effect the clip uses over the clip's whole length
    /// (`fit` on) or on the recipe's own clock (off). Only a recipe whose
    /// keys end, such as an in, out or reveal, can fit. When another clip
    /// uses that material too, a copy named `material_id` takes its place
    /// on this clip only.
    SetEffectFit {
        segment_id: SegmentId,
        /// Left out, the host names a new record `<segment>-<kind>`.
        #[serde(default)]
        material_id: MaterialId,
        fit: bool,
    },
    /// Replace the segment's keyframe groups.
    SetKeyframes {
        segment_id: SegmentId,
        keyframes: Vec<CommonKeyframeGroup>,
    },
    /// Key the clip's place, size, turn, and opacity as they are at
    /// `offset` from its start. A key there takes those values again.
    /// Named `properties` (pose names such as `KFTypePositionX` or
    /// `KFTypeAlpha`) key only those parts and leave the rest of the pose
    /// alone; none keys the whole pose.
    AddKeyframe {
        segment_id: SegmentId,
        offset: Micros,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        properties: Vec<String>,
    },
    /// Key each named setting at `offset` from the clip's start: the
    /// volume (`KFTypeVolume`) or the mask (`KFTypeCommonMask*`), in the
    /// setting's own units. A key there takes the new value.
    KeyValues {
        segment_id: SegmentId,
        offset: Micros,
        values: Vec<(String, f64)>,
    },
    /// Take the keys on the named settings at `offset` off.
    UnkeyValues {
        segment_id: SegmentId,
        offset: Micros,
        properties: Vec<String>,
    },
    /// Remove the pose keys at `offset` from the clip's start.
    RemoveKeyframe {
        segment_id: SegmentId,
        offset: Micros,
    },
    /// Ease the span that ends at the key `offset` from the clip's start
    /// along the Graphs panel curve named `graph`, or make it straight with
    /// `None`. Only the keys on `properties` are eased; none eases every
    /// pose key there, or every key there when no pose key is.
    SetKeyframeGraph {
        segment_id: SegmentId,
        offset: Micros,
        graph: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        properties: Vec<String>,
    },
    /// Set the control points of the span ending at this key.
    SetCustomKeyframeGraph {
        segment_id: SegmentId,
        offset: Micros,
        points: Vec<cutlass_model::GraphPoint>,
        properties: Vec<String>,
    },
    /// Give the clip the in or out animation whose resource id is
    /// `animation`, lasting `duration`, or clear that side with `None`.
    SetAnimation {
        segment_id: SegmentId,
        kind: AnimType,
        animation: Option<String>,
        duration: Micros,
    },
    /// Change the picture's place, size, and turn at `offset` from the
    /// clip's start. Each part that changed is keyed there when it already
    /// has keys and stored, as the three requests above do, when it has
    /// none. A part that did not change, or is `None`, is left alone. With
    /// `key` each part given is keyed there whether or not it has keys yet
    /// or changed, so two of them start an animation.
    KeyPose {
        segment_id: SegmentId,
        offset: Micros,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        x: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        y: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scale: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rotation: Option<f64>,
        #[serde(default, skip_serializing_if = "is_false")]
        key: bool,
    },
    /// Add a material to the library. This does not place a segment.
    Import { medium: ImportedMedium },
    /// Put back `materials` that went with the last clip that used them,
    /// ahead of the paste of that clip. One whose id is in use is refused.
    /// Not read from or written to JSON: it takes materials as they are,
    /// and only this program's own clipboard makes one.
    #[serde(skip)]
    RestoreMaterials {
        materials: Box<cutlass_model::Materials>,
    },
    /// Make the clips `segment_ids` one compound clip `segment_id` playing
    /// a draft of their own, stored as the material `material_id`.
    CreateCompound {
        segment_ids: Vec<SegmentId>,
        segment_id: SegmentId,
        material_id: MaterialId,
    },
    /// Put the clips the compound clip `segment_id` shows back on the
    /// timeline in its place.
    Ungroup { segment_id: SegmentId },
    /// Store `inside` as the draft the compound material `material_id`
    /// plays. A compound clip that showed all of it follows its length.
    SetInside {
        material_id: MaterialId,
        inside: Box<cutlass_model::Draft>,
    },
    /// Make one multi-camera clip `segment_id` of clips shot at the same
    /// time, playing a draft of their own stored as `material_id`: a row for
    /// each of `angles`, their clips where a clock they share says. It shows
    /// `angle`, the longest one when it is `None`, and sounds `sound` all
    /// through, or with `follow` the angle each cut shows.
    CreateMulticam {
        segment_id: SegmentId,
        material_id: MaterialId,
        angles: Vec<crate::edit::NewAngle>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        angle: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sound: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        follow: bool,
    },
    /// Show `angle` in the multi-camera clip `segment_id`.
    SetAngle {
        segment_id: SegmentId,
        angle: String,
    },
    /// Cut the multi-camera clip `segment_id` at `at` and show `angle` from
    /// there to its end, in the new clip `right_id`; an empty one is made
    /// up. At the clip's first moment it shows `angle` with no cut.
    SwitchAngle {
        segment_id: SegmentId,
        at: Micros,
        angle: String,
        #[serde(default, skip_serializing_if = "SegmentId::is_empty")]
        right_id: SegmentId,
    },
    /// Cut the multi-camera clip `segment_id` at each of `cuts`, in time
    /// order, and show the angle each names from there to the next. With
    /// `replace` the cuts it was made into are first joined again, so a
    /// list can be rewritten.
    CutAngles {
        segment_id: SegmentId,
        cuts: Vec<crate::edit::AngleCut>,
        #[serde(default, skip_serializing_if = "is_false")]
        replace: bool,
    },
    /// Sound `angle` under every cut of the multi-camera clip `segment_id`,
    /// or with `follow` the angle each cut shows. `None` keeps the angle.
    SetMulticamSound {
        segment_id: SegmentId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        angle: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        follow: bool,
    },
    /// Play `angle` of the multi-camera clip `segment_id` `by` later beside
    /// the others, or earlier below 0. What every cut shows of the others
    /// stays.
    SlideAngle {
        segment_id: SegmentId,
        angle: String,
        by: Micros,
    },
    /// Name an angle of the multi-camera clip `segment_id`. A blank name
    /// goes back to the one its place gives it.
    RenameAngle {
        segment_id: SegmentId,
        angle: String,
        name: String,
    },
    /// Make the multi-camera clip `segment_id` and the cuts it touches plain
    /// clips of the angles they show, named from `prefix`. The kept sound
    /// goes on the sound row `sound_track_id` in as few clips as it takes;
    /// when the sound follows the picture each clip keeps its own.
    FlattenMulticam {
        segment_id: SegmentId,
        #[serde(default, skip_serializing_if = "TrackId::is_empty")]
        sound_track_id: TrackId,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        prefix: String,
    },
    /// Take the cut between two touching cuts of a multi-camera clip out:
    /// `left_id` plays on to the end of `right_id`, with its own angle.
    JoinCuts {
        left_id: SegmentId,
        right_id: SegmentId,
    },
    /// Move the cut between two clips that touch on one row to `at`: one
    /// gives up what the other plays on into, and nothing else moves.
    RollCut {
        left_id: SegmentId,
        right_id: SegmentId,
        at: Micros,
    },
    /// Play `material_id` in `segment_id` in place of its media, keeping
    /// the clip's edits. A picture takes a picture, a sound a sound. What
    /// the old media was cropped, frozen, steadied, reframed and enhanced
    /// to is kept too, as far as `keep` says; a crop is the one that shows
    /// the same shape on the new media.
    ReplaceMedia {
        segment_id: SegmentId,
        material_id: MaterialId,
        #[serde(default)]
        keep: ReplaceKeep,
    },
    /// Play `material_id` in every clip of `scope` that plays the same file
    /// as `segment_id`, in place of it. Each clip keeps its edits and its
    /// own place in the media.
    ReplaceMediaEverywhere {
        segment_id: SegmentId,
        material_id: MaterialId,
        #[serde(default)]
        scope: ReplaceScope,
    },
    /// Point a material at the file stored at `path`, for media that has
    /// moved. Every clip of the material plays the new file in place of
    /// the old, which must reach as far as they do.
    LinkMedia {
        material_id: MaterialId,
        path: String,
        width: i32,
        height: i32,
        duration: Micros,
    },
    /// Add an empty lane. Video and mixed lanes are overlays above the main track.
    /// Audio is inserted under the main track. This does not place a segment.
    InsertTrack { track_id: TrackId, kind: TrackType },
    /// Add an empty lane at `index` in the track list, which is the row order.
    /// Audio goes under the main track and every other kind above it; an
    /// index outside the kind's block, or past the end, is refused.
    InsertTrackAt {
        track_id: TrackId,
        kind: TrackType,
        index: usize,
    },
    /// Take a lane and its clips off the draft. The main track and a locked
    /// track stay. Each clip leaves as a delete would take it.
    RemoveTrack { track_id: TrackId },
    /// Name a lane. An empty or blank name goes back to the default name.
    RenameTrack { track_id: TrackId, name: String },
    /// Store a marker. `None` is the ruler, at a timeline time. `Some` is a clip,
    /// and the mark is an offset from that clip's target start.
    AddTimeMark {
        segment_id: Option<SegmentId>,
        at: Micros,
        color: String,
        material_id: MaterialId,
    },
    /// Remove one marker. `start` is the timeline time on the ruler, or the
    /// offset stored on a clip.
    RemoveTimeMark {
        segment_id: Option<SegmentId>,
        start: Micros,
    },
    /// Store a beat on an audio segment. `source` is the source time.
    AddBeat {
        segment_id: SegmentId,
        source: Micros,
        material_id: MaterialId,
    },
    /// Remove one beat. `source` is the stored source time.
    RemoveBeat {
        segment_id: SegmentId,
        source: Micros,
    },
    /// Turn main-track packing on or off. Turning it on closes gaps.
    SetMagnet { on: bool },
    /// Store the project canvas color. An empty string clears it.
    SetCanvasBackground { color: String },
    /// Store the project canvas size and ratio. A side is from 1 through 7680.
    SetCanvasSize {
        width: i32,
        height: i32,
        ratio: String,
    },
    /// Store the color around a fitted picture, in place of a drawn
    /// background. An empty string clears it. Clearing it, or putting it in
    /// a drawn background's place, takes the keys on the color off.
    SetLetterbox {
        segment_id: SegmentId,
        color: String,
        canvas_id: MaterialId,
    },
    /// Cover the canvas behind a picture with a blurred copy of it, or
    /// with `None` remove the backdrop and its color, so the project color
    /// shows. `blur` is a fraction of the short side, from 0 through 1.
    SetLetterboxBlur {
        segment_id: SegmentId,
        blur: Option<f64>,
        canvas_id: MaterialId,
    },
    /// Cover the canvas behind a picture with a drawn background, or with
    /// `None` remove the backdrop, so the project color shows. The whole
    /// recipe is stored, so it draws the same after the preset list changes.
    SetLetterboxPattern {
        segment_id: SegmentId,
        pattern: Option<CanvasPattern>,
        canvas_id: MaterialId,
    },
    /// Store the project frame rate. `drop_frame` is a timecode label.
    SetFrameRate {
        fps: f64,
        /// The drop-frame timecode label; off when left out.
        #[serde(default)]
        drop_frame: bool,
    },
    /// Store the drop-frame timecode label. The frame rate stays.
    SetDropFrame { on: bool },
    /// Store the project color space. The preview is not retinted.
    SetColorSpace { space: i32 },
    /// Store how the project's sound is mastered: a true-peak ceiling in
    /// dBTP (-24 to 0; `null` turns the limiter off, and left out it is
    /// -1) and a loudness target in LUFS (-40 to -5; `null` or left out
    /// keeps the mix's own). Playback and exports follow it.
    SetMastering {
        #[serde(default = "default_ceiling")]
        ceiling: Option<f32>,
        #[serde(default)]
        loudness: Option<f32>,
    },
    /// Store the project name. Surrounding whitespace is dropped.
    SetProjectName { name: String },
    /// Store the project's cover, or take it away with `None`. The cover's
    /// picture file is the caller's to write.
    SetCover { cover: Option<Cover> },
    /// Stack picture clips by their own layer (on) or by their tracks
    /// (off, which puts every clip back on its track's layer).
    SetFreeLayer { on: bool },
    /// Move a picture clip up or down among those it overlaps. Needs
    /// Free layer on.
    Arrange {
        segment_id: SegmentId,
        step: Arrange,
    },
}

/// A mask that follows a track: the clip's mask at `index` (0 the first) of
/// its clip masks, or with `color` of its colour masks, along `path`, the
/// target's box in the clip's own frame. It reads from `[clip, path]`, the
/// clip's first clip mask, as well.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "TrackedMaskForm")]
pub struct TrackedMask {
    pub segment_id: SegmentId,
    pub path: cutlass_model::TrackPath,
    pub index: usize,
    pub color: bool,
}

impl From<(SegmentId, cutlass_model::TrackPath)> for TrackedMask {
    fn from((segment_id, path): (SegmentId, cutlass_model::TrackPath)) -> Self {
        Self {
            segment_id,
            path,
            index: 0,
            color: false,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TrackedMaskForm {
    Pair(SegmentId, cutlass_model::TrackPath),
    Full {
        segment_id: SegmentId,
        path: cutlass_model::TrackPath,
        #[serde(default)]
        index: usize,
        #[serde(default)]
        color: bool,
    },
}

impl From<TrackedMaskForm> for TrackedMask {
    fn from(form: TrackedMaskForm) -> Self {
        match form {
            TrackedMaskForm::Pair(segment_id, path) => (segment_id, path).into(),
            TrackedMaskForm::Full {
                segment_id,
                path,
                index,
                color,
            } => Self {
                segment_id,
                path,
                index,
                color,
            },
        }
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if passes a reference"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

/// A list of numbers, or one number standing for a list of it alone.
fn one_or_many<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(f64),
        Many(Vec<f64>),
    }
    Ok(match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(value) => vec![value],
        OneOrMany::Many(values) => values,
    })
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Micros, Segment, SegmentId, TimeRange, TrackId};

    use super::{Request, TrimEdge};

    #[test]
    fn a_request_reads_from_json_with_its_op() {
        let requests: Vec<Request> = serde_json::from_str(
            r#"[
                {"op":"move","segment_id":"a","track_id":"t","start":250000},
                {"op":"trim","segment_id":"a","edge":"end","time":900000}
            ]"#,
        )
        .unwrap();
        assert_eq!(
            requests,
            [
                Request::Move {
                    segment_id: SegmentId::new("a"),
                    track_id: TrackId::new("t"),
                    start: Micros(250_000),
                },
                Request::Trim {
                    segment_id: SegmentId::new("a"),
                    edge: TrimEdge::End,
                    time: Micros(900_000),
                },
            ]
        );
        assert!(serde_json::from_str::<Request>(r#"{"op":"fly"}"#).is_err());
        assert!(serde_json::from_str::<Request>(r#"{"op":"move","segment_id":"a"}"#).is_err());
    }

    #[test]
    fn a_text_style_reads_without_a_face_and_new_text_does_not() {
        let color: Request =
            serde_json::from_str(r##"{"op":"set_text_color","segment_id":"t","color":"#ffcc00"}"##)
                .unwrap();
        assert_eq!(
            color,
            Request::SetTextColor {
                segment_id: SegmentId::new("t"),
                color: "#ffcc00".to_owned(),
                face: String::new(),
            }
        );
        for style in [
            r#"{"op":"set_text_size","segment_id":"t","size":48.0}"#,
            r#"{"op":"set_text_align","segment_id":"t","alignment":1,"line_width":800.0}"#,
            r#"{"op":"set_text_pattern","segment_id":"t","bold":true,"italic":false,"underline":false}"#,
            r#"{"op":"set_letter_spacing","segment_id":"t","spacing":0.1}"#,
            r#"{"op":"set_line_spacing","segment_id":"t","spacing":0.1}"#,
            r#"{"op":"set_line_width","segment_id":"t","width":800.0}"#,
        ] {
            assert!(serde_json::from_str::<Request>(style).is_ok(), "{style}");
        }
        // New text draws nothing without a face, so it must name one.
        let text = r#"{"op":"add_text","track_id":"t","segment_id":"s","material_id":"m","start":0,"duration":1,"content":"Hi"}"#;
        assert!(serde_json::from_str::<Request>(text).is_err());
    }

    #[test]
    fn a_placed_segment_survives_a_round_trip() {
        let request = Request::Place {
            track_id: TrackId::new("main"),
            segment: Box::new(Segment::new("s", "m", TimeRange::new(0, 1_000_000))),
        };
        let text = serde_json::to_string(&request).unwrap();
        assert!(text.starts_with(r#"{"op":"place""#), "{text}");
        assert_eq!(serde_json::from_str::<Request>(&text).unwrap(), request);
    }
}
