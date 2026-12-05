//! The desktop session.
//!
//! A gesture becomes a [`cutlass_session::Request`] and goes through
//! [`Session::apply`]. Play, pause, and seek stay on the shell, so they do
//! not push an undo step. The picture is `eval::frame` on the software
//! device. Video segments open through the shell's reader factory. A repeated
//! playhead reuses the stored picture. A new playhead seeks the open file.
//! This shell does not composite. Play queues the mixed audio into a software
//! buffer. The window opens this host's output. Export asks eval for the
//! frame at the playhead and writes that PNG.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cutlass_decode::{CodecId, CodecParams, DecodeFactory};
use cutlass_editor::{
    Append, AppendLane, ClipMove, ClipboardMiss, CopiedClip, DropGesture, DropOutcome,
    EFFECT_LENGTH, EffectPlace, FreshIds, GestureError, MediaPlace, MoveGesture, MovePlan, Pointer,
    STICKER_LENGTH, TITLE_LENGTH, TimelineScale, TitlePlace, TrimGesture, TrimPlan, Zoom,
    ZoomBounds, append_placement, copy_clips, drop_gesture, effect_of_card, effect_requests,
    effect_row_for, effect_target, fit_pixel_size, free_row, highest_suffix, hit_test,
    last_accuracy_step, material_span, media_requests, minimum_pixel_size, move_requests,
    paste_requests, plan_move, plan_move_between, title_requests, title_style, trim_gesture,
};
use cutlass_encode::EncodeFactory;
use cutlass_engine::{Thumb, ThumbKey, Thumbnails, Waveforms};
use cutlass_eval::{ReaderFactory, SceneError, scene_cuts};
use cutlass_export::{ProresProfile, SidecarKind};
use cutlass_model::{
    Crop, Draft, FrameRate, FreezeInfo, KindSwitches, MaterialAudio, MaterialId, MaterialRef,
    MaterialVideo, MetaType, Micros, Segment, SegmentId, TimeRange, TimecodeLabel, TrackAttribute,
    TrackId, TrackType, WordColumns, linkage_from_biz, source_time_at, track_holds_beats,
    visible_beats, visible_marks,
};
use cutlass_playback::{
    AudioHost, FilmCell, FrameCache, PLAY_FRAMES, Program, Transport, film_cells, media_file,
};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{EditError, HeardBy, ImportedMedium, Request, Session, TrimEdge};
use cutlass_settings::{SeekDuringPlayback, Settings};
use cutlass_storage::Home;
use cutlass_store::{Folder, Hold, StoreError};
use cutlass_transcription::{HeardClip, HeardMiss, PcmSource, Recognizer, caption_requests};

mod assistant;
mod beats;
mod bundled;
mod camera;
mod compound;
mod cover;
mod effect_preview;
mod follow;
mod group;
pub(crate) use follow::clip_path;
mod enhance;
mod hear;
mod inspector;
mod listen;
mod loudness;
mod masks;
mod offscreen;

#[cfg(test)]
pub(crate) use offscreen::tests::{
    absent, movie_middle_and_corner, still_middle_and_corner, vignette_draft,
};
pub use offscreen::{LeftOut, OpenRenderer};
mod proxy;
pub use proxy::ProxyState;
pub use scene::ClipSpace;
mod transition;
pub use cutlass_editor::{SlotView, TemplateClip, TemplateText};
pub use template::{TemplateAsk, template_card_id};
pub use transition::TransitionDrop;
mod matting;
mod precompile;
mod reframe;
mod relight;
mod removal;
mod render;
mod scene;
mod select;
mod shape;
mod slip;
mod sound;
mod speech_model;
mod stable;
mod subject;
pub use subject::install as find_subjects_live;
mod sync;
mod template;
mod thumbnail;
mod update;

pub use assistant::AgentRun;
pub(crate) use assistant::log_tool_call;
pub use update::RUNNING_VERSION;

pub use camera::CameraSettings;
pub use inspector::{KeyedSetting, LetterCase, Panel, SILENT_DB, TextLook, gain_of_db, volume_db};
pub use masks::{MaskDraw, MaskFocus, MaskRow};
pub use matting::{
    Painting, PickRow, Trail, auto_model_here, follow_model_here, matte_model_question,
};
pub use removal::{PickFor, inpaint_model_here, remove_model_question, remove_models_here};

use crate::face::FaceTable;
use crate::tokens;
use cutlass_probe::{self as probe, Probed};

/// Long-side steps the export dialog offers.
pub const SHORT_SIDES: [i32; 6] = [480, 720, 1080, 1440, 2160, 4320];

pub use cutlass_editor::{TransitionOffer, transition_offers};

/// How long a notice shows, its fade in and out included.
pub const NOTICE_SHOWN: Duration = Duration::from_millis(2_160);

/// How long a notice takes to fade out at the end of [`NOTICE_SHOWN`].
pub const NOTICE_FADE: Duration = Duration::from_millis(160);

/// The shortest time between two automatic writes of the project.
pub const AUTOSAVE_GAP: Duration = Duration::from_millis(500);

pub use cutlass_playback::ClipWave;

/// The color stored on a marker dropped from the timeline.
pub const MARKER_COLOR: &str = "#E8B931";

#[derive(Debug)]
pub enum ShellError {
    NoProject,
    Store(StoreError),
    Edit(EditError),
    Probe(String),
    MissingFolder(PathBuf),
    Overwrite(PathBuf),
    CodecDeclined(String),
    ExportUnavailable,
    Unavailable(String),
    Eval(String),
    Zoom,
    Locked,
    Io(String),
}

impl std::fmt::Display for ShellError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoProject => formatter.write_str("no project is open"),
            Self::Store(StoreError::Held { holder, .. }) => write!(
                formatter,
                "this project is open in another Cutlass: it is held by {holder}"
            ),
            Self::Store(error) => write!(formatter, "{error}"),
            Self::Edit(EditError::EmptyUndo) => formatter.write_str("the undo stack is empty"),
            Self::Edit(EditError::EmptyRedo) => formatter.write_str("the redo stack is empty"),
            Self::Edit(EditError::LockedTrack) => formatter.write_str("the track is locked"),
            Self::Edit(EditError::TransitionWindow) => {
                formatter.write_str("a transition cannot be split")
            }
            Self::Edit(EditError::Overlap { .. }) => formatter.write_str("the clips overlap"),
            Self::Edit(EditError::DuplicateMark) => {
                formatter.write_str("a marker is already there")
            }
            Self::Edit(EditError::DuplicateBeat) => formatter.write_str("a beat is already there"),
            Self::Edit(EditError::NotAudio) => formatter.write_str("a beat belongs on audio"),
            Self::Edit(EditError::NotVideo) => formatter.write_str("an extract belongs on video"),
            Self::Edit(EditError::NoSound) => formatter.write_str("the clip has no sound"),
            Self::Edit(EditError::SoundNotSeparate) => {
                formatter.write_str("the clip still has its sound")
            }
            Self::Edit(EditError::TemplateMark) => {
                formatter.write_str("that template mark does not fit this clip")
            }
            Self::Edit(EditError::ClosedTemplate) => {
                formatter.write_str("a template stays one clip")
            }
            Self::Edit(EditError::AlreadyExtracted) => {
                formatter.write_str("the sound is already on its own clip")
            }
            Self::Edit(EditError::AlreadyLinked) => {
                formatter.write_str("the clip is already linked")
            }
            Self::Edit(EditError::Angle) => {
                formatter.write_str("the rotation is not a finite number of degrees")
            }
            Self::Edit(EditError::Pivot) => formatter
                .write_str("the pivot is not a finite number, or is too far from the picture"),
            Self::Edit(EditError::Position) => {
                formatter.write_str("the position is not a finite number")
            }
            Self::Edit(EditError::Scale) => {
                formatter.write_str("the scale must be greater than zero")
            }
            Self::Edit(EditError::Fade) => formatter.write_str("a fade cannot be negative"),
            Self::Edit(EditError::Volume) => formatter.write_str("the volume must be zero or more"),
            Self::Edit(EditError::Opacity) => {
                formatter.write_str("the opacity must be from zero to one")
            }
            Self::Edit(EditError::MoveBlur) => {
                formatter.write_str("the move blur must be from zero to four frames")
            }
            Self::Edit(EditError::Matte) => {
                formatter.write_str("a matte must be another picture clip on this timeline")
            }
            Self::Edit(EditError::Frameless) => {
                formatter.write_str("only a compound clip can be drawn frameless")
            }
            Self::Edit(EditError::NotText) => formatter.write_str("a text style belongs on text"),
            Self::Edit(EditError::TextSize) => {
                formatter.write_str("the text size must be greater than zero and at most 512")
            }
            Self::Edit(EditError::TextColor) => {
                formatter.write_str("the text color is not a hex color")
            }
            Self::Edit(EditError::TextAlign) => {
                formatter.write_str("text alignment is not left, center, or right")
            }
            Self::Edit(EditError::Relight) => {
                formatter.write_str("that light is not one Relight offers")
            }
            Self::Edit(EditError::Reframe) => {
                formatter.write_str("that shape or setting is not one Auto reframe offers")
            }
            Self::Edit(EditError::MotionBlur) => {
                formatter.write_str("that blur is not one Motion blur offers")
            }
            Self::Edit(EditError::FlowRate) => {
                formatter.write_str("Optical flow fills a clip to 30, 50 or 60 frames a second")
            }
            Self::Edit(EditError::TextRange) => {
                formatter.write_str("Those letters are not in the text")
            }
            Self::Edit(EditError::LetterSpacing) => {
                formatter.write_str("letter spacing must be from -1 to 4")
            }
            Self::Edit(EditError::LineSpacing) => {
                formatter.write_str("line spacing must be greater than -1 and at most 4")
            }
            Self::Edit(EditError::LineWidth) => {
                formatter.write_str("the line width must be from zero through 8192")
            }
            Self::Edit(EditError::TextFont) => formatter.write_str("the face is not a file name"),
            Self::Edit(EditError::TextFontAxes) => {
                formatter.write_str("the face's axes are not written as tags and numbers")
            }
            Self::Edit(EditError::TextFontFeatures) => {
                formatter.write_str("the font features are not written as tags with 1 or 0")
            }
            Self::Edit(EditError::TextGradient) => formatter
                .write_str("a gradient takes 2 to 8 stops, each #rrggbb at 0 to 1, and an angle"),
            Self::Edit(EditError::TextEmpty) => formatter.write_str("type something to add text"),
            Self::Edit(EditError::UnknownEffect) => {
                formatter.write_str("that effect is not in this version")
            }
            Self::Edit(EditError::Lut) => formatter.write_str("that file is not a 3D .cube table"),
            Self::Edit(EditError::Mask) => formatter.write_str("a mask number is out of its range"),
            Self::Edit(EditError::Track) => {
                formatter.write_str("the track or its followers do not fit the clip")
            }
            Self::Edit(EditError::Compound) => {
                formatter.write_str("that is not a compound clip played at its own speed")
            }
            Self::Edit(EditError::NotEffect) => {
                formatter.write_str("a strength belongs on an effect, filter, or adjustment")
            }
            Self::Edit(EditError::EffectTarget) => {
                formatter.write_str("an effect goes on a picture clip")
            }
            Self::Edit(EditError::EffectStrength) => {
                formatter.write_str("the strength must be from zero to one")
            }
            Self::Edit(EditError::RecipeStrength) => {
                formatter.write_str("this effect's controls set how strong it is")
            }
            Self::Edit(EditError::CanvasColor) => {
                formatter.write_str("the canvas color is not a hex color")
            }
            Self::Edit(EditError::CanvasSize) => {
                formatter.write_str("the canvas side must be from 1 to 7680")
            }
            Self::Edit(EditError::CanvasRatio) => {
                formatter.write_str("the canvas ratio is not a project ratio")
            }
            Self::Edit(EditError::Letterbox) => {
                formatter.write_str("a letterbox belongs on a picture")
            }
            Self::Edit(EditError::FrameRate) => {
                formatter.write_str("the frame rate is not a project rate")
            }
            Self::Edit(EditError::ColorSpace) => {
                formatter.write_str("the color space is not a project color space")
            }
            Self::Edit(EditError::Mastering) => formatter
                .write_str("the ceiling is -24 to 0 dBTP and the loudness target -40 to -5 LUFS"),
            Self::Edit(error) => write!(formatter, "the edit was refused ({error:?})"),
            Self::Probe(message) | Self::Unavailable(message) | Self::Eval(message) => {
                formatter.write_str(message)
            }
            Self::MissingFolder(path) => {
                write!(formatter, "the folder {} is missing", path.display())
            }
            Self::Overwrite(path) => {
                write!(formatter, "replace {} before writing", path.display())
            }
            Self::CodecDeclined(message) => write!(formatter, "the encoder declined: {message}"),
            Self::ExportUnavailable => formatter.write_str("export is not available"),
            Self::Zoom => formatter.write_str("the timeline has no duration to fit"),
            Self::Locked => formatter.write_str("the track is locked"),
            Self::Io(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for ShellError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Each lane with its clips, in drawing order. An effect riding on a clip
/// is drawn on that clip, so its own row leaves it out.
fn build_lanes(draft: &Draft) -> Vec<LaneView> {
    let mut riding = cutlass_editor::effects_by_clip(draft);
    cutlass_editor::lanes_for(draft, true)
        .into_iter()
        .filter_map(|lane| {
            let track = draft.tracks.get(lane.track_index)?;
            let clips = track
                .segments
                .iter()
                .filter(|segment| !cutlass_editor::rides_on_clip(draft, segment))
                .map(|segment| ClipSpan {
                    effects: riding.remove(&segment.id).unwrap_or_default(),
                    id: segment.id.clone(),
                    name: clip_name(draft, segment),
                    start: segment.target.start,
                    duration: segment.target.duration,
                    active: segment.visible,
                    speed_curve: speed_curve(draft, segment)
                        .map(|points| points.iter().map(|point| (point.x, point.y)).collect()),
                })
                .collect();
            Some(LaneView {
                track_id: lane.track_id,
                kind: lane.kind,
                main: lane.main,
                name: (!track.is_default_name && !track.name.is_empty())
                    .then(|| track.name.clone()),
                mute: bit(track.attribute, TrackAttribute::MUTE),
                hide: bit(track.attribute, TrackAttribute::HIDE),
                lock: bit(track.attribute, TrackAttribute::LOCK),
                solo: bit(track.attribute, TrackAttribute::SOLO),
                mute_by_solo: bit(track.attribute, TrackAttribute::MUTE_BY_SOLO),
                clips,
            })
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct LaneView {
    pub track_id: TrackId,
    pub kind: TrackType,
    pub main: bool,
    /// The name someone gave the track, or `None` for its kind's name.
    pub name: Option<String>,
    pub mute: bool,
    pub hide: bool,
    pub lock: bool,
    pub solo: bool,
    pub mute_by_solo: bool,
    pub clips: Vec<ClipSpan>,
}

/// Where a library card dragged over the lanes would land if let go now.
#[derive(Clone, Debug, PartialEq)]
pub enum LibraryLanding {
    /// On this lane, over `start..start + duration`. A transition lands on
    /// a cut of main and has no span: its duration is zero.
    Row {
        track_id: TrackId,
        start: Micros,
        duration: Micros,
    },
    /// On a new lane opened above view row `row` (the row count is under
    /// the last).
    NewLane {
        row: usize,
        kind: TrackType,
        start: Micros,
        duration: Micros,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClipSpan {
    pub id: SegmentId,
    pub name: String,
    pub start: Micros,
    pub duration: Micros,
    /// Drawn and heard; a deactivated clip is dimmed on its row.
    pub active: bool,
    /// The speed curve the clip runs on: `x` the share of the clip, `y`
    /// the speed there.
    pub speed_curve: Option<Vec<(f64, f64)>>,
    /// The effects that run over this clip alone, drawn on it.
    pub effects: Vec<cutlass_editor::ClipEffect>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inspection {
    pub segment_id: SegmentId,
    pub start: Micros,
    pub duration: Micros,
    pub speed: f64,
    pub volume: f64,
    pub scale_x: f64,
    pub scale_y: f64,
    /// One scale drives both axes; off, `scale_x` and `scale_y` are apart.
    pub uniform_scale: bool,
    /// The Blend switch: off, the clip is drawn solid and normal, its
    /// opacity and blend kept.
    pub blend_on: bool,
    /// How many frames of its own travel the clip is blurred along.
    pub move_blur: f64,
    pub rotation: f64,
    pub transform_x: f64,
    pub transform_y: f64,
    pub opacity: f64,
    pub text_size: f64,
    pub text_color: String,
    pub text_align: i32,
    /// Bold, italic and underline over the whole text.
    pub text_pattern: cutlass_session::TextPattern,
    pub letter_spacing: f64,
    pub line_spacing: f64,
    pub line_width: f64,
    pub font: String,
    pub letterbox: String,
    /// How the clip mixes with the picture below it.
    pub blend: cutlass_effects::BlendMode,
    /// The clip's adjust sliders.
    pub adjust: cutlass_effects::Adjust,
    /// The clip's curves, wheels and HSL.
    pub grade: cutlass_effects::Grade,
    /// The clip's LUT: its name and strength.
    pub lut: Option<(String, f32)>,
    /// Whether the clip's LUT holds skin colours back.
    pub lut_skin: bool,
    /// The clip's colour correction's intensity, when it has one.
    pub correction: Option<f32>,
    /// The clip's chroma key.
    pub chroma: Option<cutlass_effects::Chroma>,
    /// The clip's mask.
    pub mask: Option<cutlass_effects::Mask>,
    /// Whether a click-to-select selection cuts the clip.
    pub selected: bool,
    /// Where the clip's colour work, or the adjustment layer, shows.
    pub color_mask: Option<cutlass_effects::Mask>,
    /// The speed curve in force, when the clip runs on one.
    pub speed_curve: Option<Vec<cutlass_model::SpeedPoint>>,
    /// The pitch follows the speed.
    pub change_pitch: bool,
    /// Fade-in duration, microseconds.
    pub fade_in: i64,
    /// Fade-out duration, microseconds.
    pub fade_out: i64,
    pub material: String,
    pub text: Option<String>,
    pub words: WordColumns,
    /// The caption's style key; empty is plain.
    pub caption_style: String,
    /// The caption's marked words, by index into `words`.
    pub caption_keywords: Vec<usize>,
    /// Milliseconds each letter of a caption word starts after the last.
    pub caption_stagger_ms: i64,
    /// The colour the caption's style marks words in, `#rrggbb`; empty is
    /// the style's own.
    pub caption_accent: String,
    /// The style's own marking colour, `#RRGGBB`; empty for a style that
    /// marks no word in a colour, which has no accent to choose.
    pub caption_style_accent: String,
    pub locked: bool,
}

#[derive(Clone, Debug)]
pub struct ExportRequest {
    /// The main file: a movie (`.mp4`, `.mov`, `.webm`), the sound alone (`.m4a`,
    /// `.wav`), or a GIF when only the GIF is asked for. A GIF or a caption
    /// file asked for beside it takes the same name and folder.
    pub path: PathBuf,
    pub short_side: i32,
    /// PNG writes the frame at the playhead; H.264, HEVC, ProRes, Motion
    /// JPEG, VP8 or VP9 a movie.
    pub codec: CodecId,
    pub replace: bool,
    pub span: ExportSpan,
    /// `None` keeps the project's rate.
    pub frame_rate: Option<FrameRate>,
    pub quality: ExportQuality,
    /// Typed bits a second. `None` takes the rate from `quality`.
    pub bitrate: Option<u32>,
    /// Hold the bitrate over each second instead of on average.
    pub constant_rate: bool,
    pub prores: ProresProfile,
    /// The file has pictures. Off with `sound` on writes the sound alone.
    pub picture: bool,
    /// The file carries the timeline's sound.
    pub sound: bool,
    pub audio: SoundFormat,
    /// Also write an animated GIF.
    pub gif: Option<GifExport>,
    /// Also write the captions as a file.
    pub captions: Option<SidecarKind>,
}

impl Default for ExportRequest {
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            short_side: 1080,
            codec: CodecId::H264,
            replace: false,
            span: ExportSpan::Whole,
            frame_rate: None,
            quality: ExportQuality::Recommended,
            bitrate: None,
            constant_rate: false,
            prores: ProresProfile::Standard,
            picture: true,
            sound: true,
            audio: SoundFormat::default(),
            gif: None,
            captions: None,
        }
    }
}

/// The sound of an export: AAC, AC-3, or E-AC-3 (in an MP4, a movie or an
/// M4A), ALAC (in an M4A), 16-bit PCM (in a movie or a WAV), 16-bit FLAC
/// (alone, in a FLAC file), MP3 (alone, in an MP3 file), or Opus (alone, in
/// an Ogg `.opus` file).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundFormat {
    pub codec: CodecId,
    pub sample_rate: u32,
    pub channels: u16,
    /// Bits a second; the lossless codecs (PCM, FLAC and ALAC) ignore it.
    pub bitrate: u32,
    /// The true peak, in dBTP, the limiter holds the mix under; `None`
    /// turns the limiter off.
    pub ceiling: Option<f32>,
    /// The integrated loudness, in LUFS, one gain brings the mix to before
    /// the limiter; `None` keeps the mix's own.
    pub loudness: Option<f32>,
}

impl Default for SoundFormat {
    fn default() -> Self {
        Self {
            codec: CodecId::Aac,
            sample_rate: 48_000,
            channels: 2,
            bitrate: 192_000,
            ceiling: Some(cutlass_export::DEFAULT_CEILING),
            loudness: None,
        }
    }
}

impl SoundFormat {
    pub const SAMPLE_RATES: [u32; 2] = [44_100, 48_000];
    pub const BITRATES: [u32; 3] = [128_000, 192_000, 320_000];
    /// The limiter ceilings the export dialog offers, in dBTP.
    pub const CEILINGS: [f32; 2] = [-1.0, -2.0];
    /// The loudness targets the export dialog offers, in LUFS: online
    /// video, podcasts, and broadcast (EBU R128).
    pub const LOUDNESS_TARGETS: [f32; 3] = [-14.0, -16.0, -23.0];

    fn export(self) -> cutlass_export::AudioExport {
        cutlass_export::AudioExport {
            codec: self.codec,
            bitrate: if self.lossless() { 0 } else { self.bitrate },
            // Opus is coded at 48 kHz whatever rate was picked.
            sample_rate: if self.codec == CodecId::Opus {
                48_000
            } else {
                self.sample_rate
            },
            channels: self.channels,
            ceiling: self.ceiling,
            loudness: self.loudness,
        }
    }

    /// The extension of a file of this sound alone.
    #[must_use]
    pub fn extension(self) -> &'static str {
        match self.codec {
            CodecId::Pcm => "wav",
            CodecId::Flac => "flac",
            CodecId::Mp3 => "mp3",
            CodecId::Opus => "opus",
            CodecId::Vorbis => "ogg",
            _ => "m4a",
        }
    }

    /// The container of a file of this sound alone.
    fn container(self) -> cutlass_codec::ContainerId {
        match self.codec {
            CodecId::Pcm => cutlass_codec::ContainerId::Riff,
            CodecId::Flac => cutlass_codec::ContainerId::Flac,
            CodecId::Mp3 => cutlass_codec::ContainerId::Mp3,
            CodecId::Opus | CodecId::Vorbis => cutlass_codec::ContainerId::Ogg,
            _ => cutlass_codec::ContainerId::Isobmff,
        }
    }

    /// PCM, FLAC and ALAC keep every sample; a bitrate means nothing to them.
    #[must_use]
    pub fn lossless(self) -> bool {
        matches!(self.codec, CodecId::Pcm | CodecId::Flac | CodecId::Alac)
    }
}

/// An animated GIF, or WebP, beside the export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GifExport {
    /// One of [`cutlass_export::GIF_SHORT_SIDES`].
    pub short_side: u32,
    pub frame_rate: FrameRate,
    /// Plays over and over; otherwise once.
    pub looped: bool,
    /// An animated WebP instead of a GIF: full colour and alpha.
    pub webp: bool,
}

impl GifExport {
    /// The animation's file extension, without the dot.
    #[must_use]
    pub fn extension(&self) -> &'static str {
        if self.webp { "webp" } else { "gif" }
    }
}

impl Default for GifExport {
    fn default() -> Self {
        Self {
            short_side: 320,
            frame_rate: FrameRate {
                numerator: 15,
                denominator: 1,
            },
            looped: true,
            webp: false,
        }
    }
}

/// GIF frame rates the dialog offers.
pub const GIF_RATES: [u32; 3] = [10, 15, 24];

/// The fastest typed bitrate an export takes, in bits a second.
pub const MAX_BITRATE: u32 = 400_000_000;

/// Said when a project opens that the last app holding it did not close.
pub const RECOVERED_NOTICE: &str =
    "Cutlass did not close last time; this is the project as it was last saved";

/// How much of the timeline a movie holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExportSpan {
    #[default]
    Whole,
    /// From the first selected clip's start to the last one's end.
    Selected,
    /// From the in mark, or the start, to the out mark, or the end.
    Marked,
    /// Not the timeline: the library files picked for export, end to end.
    Library,
}

/// How many bits a second a movie spends, around the recommended rate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExportQuality {
    Lower,
    #[default]
    Recommended,
    Higher,
}

impl ExportQuality {
    /// The bitrate for a picture `short_side` pixels on its short side.
    /// HEVC and AV1 get the same picture from fewer bits; MPEG-2 needs twice
    /// what H.264 spends. Motion JPEG codes every frame alone: a 1080p frame of
    /// footage at quality 75 is about 240 KB, near five times H.264's rate at
    /// 30 frames a second. The other picture codecs spend what H.264 does.
    #[must_use]
    pub fn bitrate(self, short_side: u32, codec: CodecId) -> u32 {
        let base = cutlass_export::video_bitrate(short_side);
        let base = match codec {
            CodecId::Hevc | CodecId::Av1 => base / 10 * 6,
            CodecId::Mjpeg => base.saturating_mul(5),
            CodecId::Mpeg2 => base.saturating_mul(2),
            _ => base,
        };
        match self {
            Self::Lower => base / 2,
            Self::Recommended => base,
            Self::Higher => base.saturating_mul(2),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chrome {
    pub project_bar: bool,
    pub library: bool,
    pub preview: bool,
    pub inspector: bool,
    pub timeline: bool,
    pub transport: bool,
    pub export: bool,
    pub projects: bool,
    pub close_requested: bool,
}

pub use cutlass_store::ListedProject;

/// Where a body drag is over: `y` pixels from the top lane, on the editor's
/// lane scale, or the gap above row `n` (the row count is under the last).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Over {
    Y(f64),
    Between(usize),
}

struct ClipDrag {
    id: SegmentId,
    edge: Option<TrimEdge>,
    press_x: f32,
    press_y: f32,
    /// Where the pointer took hold, from the clip's top-left (or the edge), in points.
    grab_x: f32,
    grab_y: f32,
}

struct PendingTrim {
    id: SegmentId,
    edge: TrimEdge,
    time: Micros,
    snapped: bool,
    /// Every clip the trim would move or resize, the trimmed one included,
    /// as (start, duration): later clips a packed row pushes, and linked
    /// clips that follow. Empty when the trim would be refused.
    spans: std::collections::HashMap<SegmentId, (Micros, Micros)>,
}

/// A clip kept for paste. `offset` is its start relative to the earliest copied clip.
/// A beat the timeline draws. `source` is the stored source time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BeatView {
    pub segment_id: SegmentId,
    pub source: i64,
    pub time: Micros,
}

/// The beat Delete will remove.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BeatPick {
    segment_id: SegmentId,
    source: i64,
}

/// A marker the timeline draws. `stored_start` is the file value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarkerView {
    pub segment_id: Option<SegmentId>,
    pub stored_start: i64,
    pub time: Micros,
    pub color: String,
    pub title: String,
}

/// The marker Delete will remove.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MarkerPick {
    segment_id: Option<SegmentId>,
    stored_start: i64,
}

/// The open clip menu, in window points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipMenu {
    pub x: f32,
    pub y: f32,
}

/// A menu opened over a gap: where it shows, and the row and time it is for.
#[derive(Clone, Debug, PartialEq)]
pub struct GapMenu {
    pub x: f32,
    pub y: f32,
    pub track_id: TrackId,
    pub time: Micros,
}

/// Where a clip drag is showing, before the draft is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MovePreview {
    pub id: SegmentId,
    pub name: String,
    pub start: Micros,
    pub duration: Micros,
    pub track_id: TrackId,
}

/// How far ahead playback opens clips and decodes their first pictures.
const PREROLL: Micros = Micros(1_000_000);
/// Card ids on the sticker shelf: this prefix, then the sticker's id.
pub const STICKER_CARD_PREFIX: &str = "sticker:";

/// Card ids for your own stickers, in the shelf's Yours group: this
/// prefix, then the file's name in the Cutlass folder's stickers.
pub const OWN_STICKER_CARD_PREFIX: &str = "own-sticker:";

/// Whether `card_id` is a sticker card, from the catalog or your own.
pub fn is_sticker_card(card_id: &str) -> bool {
    card_id.starts_with(STICKER_CARD_PREFIX) || card_id.starts_with(OWN_STICKER_CARD_PREFIX)
}

/// The card id of your own sticker `sticker`.
pub fn own_sticker_card(sticker: &cutlass_stickers::OwnSticker) -> String {
    format!("{OWN_STICKER_CARD_PREFIX}{}", sticker.file_name())
}

/// A sticker a card places: one from the catalog, or one of your own.
enum ShelfSticker {
    Catalog(&'static cutlass_stickers::Sticker),
    Own(cutlass_stickers::OwnSticker),
}

impl ShelfSticker {
    fn length(&self) -> Micros {
        match self {
            Self::Catalog(sticker) => sticker_length(sticker),
            Self::Own(sticker) => cutlass_editor::sticker_length(sticker.seconds()),
        }
    }

    fn write_into(&self, project: &Path) -> Result<String, String> {
        match self {
            Self::Catalog(sticker) => sticker.write_into(project),
            Self::Own(sticker) => sticker.write_into(project),
        }
    }

    fn size(&self) -> Result<(u32, u32), String> {
        match self {
            Self::Catalog(sticker) => sticker.size(),
            Self::Own(sticker) => sticker.size(),
        }
    }
}

/// How long `sticker` lasts when it is placed, as
/// [`cutlass_editor::sticker_length`] says.
pub fn sticker_length(sticker: &cutlass_stickers::Sticker) -> Micros {
    cutlass_editor::sticker_length(sticker.seconds())
}

pub struct Shell {
    decoders: DecodeFactory,
    encoders: EncodeFactory,
    readers: ReaderFactory,
    transport: Transport,
    /// The loudness gain playback plays the project's target at.
    play_gain: loudness::PlayGain,
    preview_cache: RefCell<FrameCache>,
    /// The mask the Mask page has in hand.
    mask_focus: MaskFocus,
    /// The Mask page showed since the preview last looked.
    mask_page_seen: bool,
    /// A pen or brush mask being drawn on the preview.
    mask_draw: Option<MaskDraw>,
    /// Stretches of the timeline drawn ahead, which the preview plays.
    renders: render::Renders,
    precompiled: precompile::Precompiled,
    proxies: proxy::Proxies,
    /// The lanes as last built, with the revision they were built at.
    lanes_cache: RefCell<Option<(u64, Arc<[LaneView]>)>>,
    /// The transitions on cuts, kept with the lanes: built again when the
    /// revision moves and dropped wherever the lanes are.
    bars_cache: RefCell<Option<(u64, Arc<[cutlass_editor::TransitionBar]>)>>,
    settings: Settings,
    /// Where the settings are saved, and the generation on disk.
    settings_file: Option<(PathBuf, u64)>,
    /// The looks saved with "Save as preset", and their file.
    saved_looks: cutlass_editor::LookShelf,
    /// Where the colour presets are kept, and the ones read from it.
    grades_file: Option<PathBuf>,
    saved_grades: Vec<cutlass_editor::SavedGrade>,
    /// Where your own stickers are kept, and the ones found there.
    stickers_folder: Option<PathBuf>,
    own_stickers: Vec<cutlass_stickers::OwnSticker>,
    /// Where the effects kept with "Save as preset" are, one recipe file
    /// each.
    effects_folder: Option<PathBuf>,
    /// The assistant's notes, when this shell has a file for them.
    notes_file: Option<PathBuf>,
    /// Files dropped on the window, imported one job after another.
    waiting_imports: std::collections::VecDeque<PathBuf>,
    session: Option<Session>,
    /// The levels above an open compound clip, the project first.
    outer: Vec<compound::Outer>,
    /// The open inside seen through the camera above it.
    lent: compound::Lent,
    /// The template clip whose slot strip the person hid.
    template_strip_hidden: Option<SegmentId>,
    /// A file the window should ask for, for a template clip.
    template_ask: Option<TemplateAsk>,
    folder: Option<Folder>,
    /// Library folder edits made, and how many the folder on disk holds.
    /// They are not undo steps, so they count apart from the session.
    library_edits: u64,
    library_saved: u64,
    hold: Option<Hold>,
    /// The loopback socket other hosts reach the held project on.
    socket: Option<cutlass_agent::ProjectSocket>,
    /// Asks the window for a frame; set once the window listens.
    wake: Option<cutlass_agent::Wake>,
    /// The session revision the project folder holds, and when it was written.
    saved: Option<(u64, Instant)>,
    path: Option<PathBuf>,
    playhead: Micros,
    playing: bool,
    /// The J/K/L rate while playing: 1 is real time with sound; any other
    /// moves the picture alone, backward below zero.
    shuttle: i32,
    /// The level meter's bars between frames.
    meter: cutlass_playback::LevelMeter,
    /// The I and O marks.
    marks: cutlass_editor::Marks,
    pixel_size: f64,
    /// Left edge of the lanes, in microseconds.
    view_origin: i64,
    lane_width: f64,
    /// The cut has been fit to the lanes since the project opened.
    fitted: bool,
    library_width: f32,
    inspector_width: f32,
    timeline_height: f32,
    /// Clips the user has picked. The last one is the inspector clip.
    selection: Vec<SegmentId>,
    clipboard: Vec<CopiedClip>,
    clip_menu: Option<ClipMenu>,
    /// The Close gap menu, open over a gap on a row.
    gap_menu: Option<GapMenu>,
    /// Auto snap. A new window starts on. The draft does not store it.
    snapping: bool,
    /// The keys held during the drag under way: Shift keeps it on one axis
    /// and the primary key lets go of snapping while held.
    drag_keys: cutlass_editor::DragKeys,
    /// The split tool cuts a clip at the pointer instead of moving it.
    blade: bool,
    /// Clips on a speed curve draw it on their bar.
    speed_curves: bool,
    /// The marker tool drops a mark on the ruler or on a clip.
    selected_marker: Option<MarkerPick>,
    /// The beat tool drops a mark on an audio clip.
    beating: bool,
    selected_beat: Option<BeatPick>,
    /// Whether each movie file read so far carries sound, so a menu does
    /// not open the file every time it is drawn.
    sound_known: RefCell<std::collections::HashMap<PathBuf, bool>>,
    /// What Copy attributes last took from a clip.
    attributes: Option<cutlass_session::ClipAttributes>,
    /// A clip that just landed on the timeline, for the window to bring
    /// its lane into view once.
    reveal: Option<SegmentId>,
    /// The picked keyframe: its clip, and its time from the clip's start.
    /// The picked keyframes: each its clip and its time from the clip's
    /// start, in the order they were picked.
    selected_keys: Vec<(SegmentId, Micros)>,
    /// The library files Export selected clips was asked for, as material
    /// ids. Empty when the export is of the timeline.
    library_export: Vec<String>,
    /// The picked transition, by the clip it leads out of.
    selected_transition: Option<SegmentId>,
    /// A transition dropped on a cut that has one, held until the user
    /// says whether it takes the other's place.
    asked_transition: Option<Request>,
    clip_drag: Option<ClipDrag>,
    /// An Option-drag slipping a clip's media under it.
    slip_drag: Option<slip::SlipDrag>,
    /// A clip whose drag Escape called off; its release does nothing.
    escaped_drag: Option<SegmentId>,
    pending_trim: Option<PendingTrim>,
    pending_moves: Vec<ClipMove>,
    /// A lane a library drop opens in a gap, sent first in the drop's own
    /// undo step. Set only around one place call.
    gap_lane: Option<Request>,
    notice: String,
    /// When the notice was set; it fades out [`NOTICE_SHOWN`] later.
    notice_since: Instant,
    /// The preview canvas shows black under the picture, or nothing.
    preview_black: bool,
    /// A look or place change on a caption on a subtitle row styles every
    /// caption on that row, as "Apply to all main captions" says.
    all_captions: bool,
    next_id: u64,
    /// The local speech model, loaded on the first transcript that can hear a clip.
    speech: RefCell<Option<cutlass_speech::model::Speech>>,
    /// The selection model, loaded on the first click-to-select.
    vision: Option<select::VisionModel>,
    /// The face, body and hand detectors loaded so far.
    detectors: Vec<cutlass_vision::Detector>,
    /// The object click-to-select is picking, while the preview takes clicks.
    picking: Option<select::Picking>,
    /// Brush strokes being painted for Custom removal, while the preview
    /// takes drags.
    painting: Option<Painting>,
    /// Whether picks and strokes on the preview go to Remove BG or to AI
    /// remove.
    pick_for: PickFor,
    /// The draft revision mattes, filled videos, copies and depth were last
    /// looked for at, so a trim or an edit from the assistant that leaves a
    /// clip without one starts it, once.
    matte_swept: Option<u64>,
    /// Mattes, filled videos, copies and depth whose job failed or could
    /// not start, by what they would be made from, so they are not tried
    /// again on every edit.
    matte_failed: std::collections::HashSet<String>,
    /// A track being set up on the selected clip.
    tracking: Option<follow::Tracking>,
    /// A shape being drawn with the pen, while the preview takes presses.
    pen: Option<cutlass_editor::PenPath>,
    /// Whether the brush is up: each drag on the preview draws a line.
    drawing: bool,
    /// The brush's colour and width, kept between uses.
    brush: shape::Brush,
    /// What each speech job heard, by id, for the assistant's tools.
    heard: std::collections::HashMap<String, Result<String, String>>,
    hearings: u64,
    /// The speech model a transcript or hearing found missing; the window
    /// offers its download.
    wants_speech_model: Option<&'static cutlass_speech::model::SpeechModel>,
    /// The update check, the offer, and the restart after an install.
    updates: update::Updates,
    /// The MCP servers the assistant has started, kept for its next calls.
    mcp_servers: crate::mcp_servers::McpServers,
    /// The assistant's speech jobs, carried from one tool call to the next.
    agent_speech_jobs: std::collections::BTreeMap<String, cutlass_agent::SpeechJob>,
    /// The assistant's tracking jobs, carried from one tool call to the next.
    agent_track_jobs: std::collections::BTreeMap<String, cutlass_agent::TrackJob>,
    /// Each assistant tracking job's path by id: `None` while it runs.
    agent_tracks: follow::AgentTracks,
    /// The request ids the assistant's combos carried, with their answers.
    agent_request_ids: cutlass_agent::Remembered,
    /// How many exports the assistant has asked for, to name the next.
    agent_exports: u32,
    /// The last export the assistant asked for, for `export.poll`.
    agent_export: Option<assistant::AgentExport>,
    /// Work running off the window thread, and the project it was started in.
    job: Option<RunningJob>,
    /// The movie the last export wrote.
    exported: Option<PathBuf>,
    /// Bumped when the cover file is written or removed.
    cover_version: u64,
    /// The cover dialog's strip, while it is drawn.
    cover_strip: Option<cover::CoverStrip>,
    /// The cover dialog's frame, drawn apart from the preview.
    cover_frame: Option<cover::CoverFrame>,
    /// The projects home's first-frame pictures, drawn on their own thread.
    project_pictures: Option<thumbnail::ProjectPictures>,
    /// What the last import that landed added, until the window looks.
    imported: Option<ImportedKind>,
    /// An autosave writing on its own thread.
    saving: Option<Saving>,
    /// The pointer is held down, so like edits join one undo step.
    holding: bool,
    /// The kind, clip and revision of the last edit made while holding.
    held_edit: Option<(HeldEdit, u64)>,
    /// A clip with Optical flow on whose speed changed while the pointer
    /// was held: its copy for the new speed starts once it is let go.
    refill: Option<SegmentId>,
    /// The cameras as they were when the held edit began, looked at again
    /// once it is let go.
    cover_from: Option<cutlass_editor::CameraShots>,
    /// A move, scale or turn on the preview in flight.
    stage: Option<StageLive>,
    /// Timeline thumbnails, once the window starts them.
    thumbnails: Option<Thumbnails>,
    /// Thumbnails this frame's clips asked for, nearest the view first.
    film_asks: Vec<ThumbKey>,
    /// Timeline waveforms, once the window starts them.
    waveforms: Option<Waveforms>,
    /// Files this frame's clips asked for peaks of.
    wave_asks: Vec<PathBuf>,
    /// Library card waves by material id, with the peaks, length and width
    /// they were spread from.
    card_waves: std::collections::HashMap<String, CardWave>,
    /// Shared so an export job reads the same faces.
    face: Arc<FaceTable>,
    /// The preview canvas on eframe's GPU device, once the window has one.
    gpu: Option<crate::gpu::Preview>,
    /// Where exports draw when the preview has no device.
    offscreen: offscreen::Offscreen,
    /// The effect clips the last finished export left out of its picture.
    export_left_out: Option<LeftOut>,
    /// The canvas shows a clip's earlier picture while the asked one decodes.
    preview_stale: bool,
    /// The revision of the open draft the picture on the canvas was drawn
    /// from. `None` while a render plays in its place.
    shown_revision: std::cell::Cell<Option<u64>>,
    /// The playhead is being dragged, so the preview shows a clip's picture
    /// on its way to the asked one.
    scrubbing: bool,
    /// The preview error last logged, so a frame that fails every repaint
    /// is logged once.
    preview_error: Option<String>,
    pub chrome: Chrome,
}

impl Shell {
    pub fn new(decoders: DecodeFactory, encoders: EncodeFactory, mut settings: Settings) -> Self {
        settings.ensure_default_shortcuts();
        Self {
            decoders,
            encoders,
            readers: crate::readers::readers_with(
                crate::register_codecs_with(&settings.hardware).0,
            ),
            transport: Transport::new(),
            play_gain: loudness::PlayGain::default(),
            preview_cache: RefCell::new(FrameCache::new()),
            mask_focus: MaskFocus::default(),
            mask_page_seen: false,
            mask_draw: None,
            renders: render::Renders::new(Self::home().renders()),
            precompiled: precompile::Precompiled::default(),
            proxies: proxy::Proxies::new(proxy::home_folder()),
            lanes_cache: RefCell::new(None),
            bars_cache: RefCell::new(None),
            settings,
            settings_file: None,
            saved_looks: cutlass_editor::LookShelf::default(),
            grades_file: None,
            saved_grades: Vec::new(),
            stickers_folder: None,
            effects_folder: None,
            own_stickers: Vec::new(),
            notes_file: None,
            waiting_imports: std::collections::VecDeque::new(),
            session: None,
            outer: Vec::new(),
            lent: compound::Lent::default(),
            template_strip_hidden: None,
            template_ask: None,
            folder: None,
            library_edits: 0,
            library_saved: 0,
            hold: None,
            socket: None,
            wake: None,
            path: None,
            playhead: Micros(0),
            playing: false,
            shuttle: 0,
            meter: cutlass_playback::LevelMeter::new(),
            marks: cutlass_editor::Marks::default(),
            pixel_size: opening_pixel_size(FrameRate::FPS_30),
            view_origin: 0,
            lane_width: 800.0,
            fitted: false,
            library_width: tokens::LIBRARY_WIDTH,
            inspector_width: tokens::INSPECTOR_WIDTH,
            timeline_height: tokens::TIMELINE_HEIGHT,
            selection: Vec::new(),
            clipboard: Vec::new(),
            clip_menu: None,
            gap_menu: None,
            snapping: true,
            drag_keys: cutlass_editor::DragKeys::default(),
            blade: false,
            speed_curves: false,
            selected_marker: None,
            beating: false,
            selected_beat: None,
            sound_known: RefCell::new(std::collections::HashMap::new()),
            attributes: None,
            reveal: None,
            selected_keys: Vec::new(),
            library_export: Vec::new(),
            selected_transition: None,
            asked_transition: None,
            clip_drag: None,
            slip_drag: None,
            escaped_drag: None,
            pending_trim: None,
            pending_moves: Vec::new(),
            gap_lane: None,
            notice: String::new(),
            notice_since: Instant::now(),
            preview_black: true,
            saved: None,
            all_captions: true,
            next_id: 0,
            speech: RefCell::new(None),
            vision: None,
            detectors: Vec::new(),
            picking: None,
            painting: None,
            pick_for: PickFor::Matting,
            matte_swept: None,
            matte_failed: std::collections::HashSet::new(),
            tracking: None,
            pen: None,
            drawing: false,
            brush: shape::Brush::default(),
            heard: std::collections::HashMap::new(),
            hearings: 0,
            wants_speech_model: None,
            updates: update::Updates::default(),
            mcp_servers: crate::mcp_servers::McpServers::default(),
            agent_speech_jobs: std::collections::BTreeMap::new(),
            agent_track_jobs: std::collections::BTreeMap::new(),
            agent_tracks: follow::AgentTracks::default(),
            agent_request_ids: cutlass_agent::Remembered::default(),
            agent_exports: 0,
            agent_export: None,
            job: None,
            exported: None,
            cover_version: 0,
            cover_strip: None,
            cover_frame: None,
            project_pictures: None,
            imported: None,
            saving: None,
            holding: false,
            held_edit: None,
            refill: None,
            cover_from: None,
            stage: None,
            thumbnails: None,
            film_asks: Vec::new(),
            waveforms: None,
            wave_asks: Vec::new(),
            card_waves: std::collections::HashMap::new(),
            face: crate::face::installed(),
            gpu: None,
            offscreen: offscreen::Offscreen::Off,
            export_left_out: None,
            preview_stale: false,
            shown_revision: std::cell::Cell::new(None),
            scrubbing: false,
            preview_error: None,
            chrome: Chrome::default(),
        }
    }

    pub fn codecs_ready(&self) -> bool {
        let picture = CodecParams::video(CodecId::Png, 1, 1);
        self.decoders.open(&picture).is_ok() && self.encoders.open(&picture).is_ok()
    }

    /// Decode timeline thumbnails on their own thread. `ready` runs there
    /// after each one is stored. They are kept in the Cutlass cache folder,
    /// so a project opened again shows its filmstrips without decoding
    /// them; a test keeps none unless it names a folder.
    pub fn start_thumbnails(&mut self, ready: impl Fn() + Send + 'static) {
        let kept = (!cfg!(test)).then(|| Self::home().cache().join(FILM_CACHE_FOLDER));
        self.start_thumbnails_in(kept, ready);
    }

    /// [`Self::start_thumbnails`], keeping the thumbnails under `folder`,
    /// or only in memory with none.
    pub(crate) fn start_thumbnails_in(
        &mut self,
        folder: Option<PathBuf>,
        ready: impl Fn() + Send + 'static,
    ) {
        let cache = folder.map(|folder| -> Box<dyn cutlass_engine::ThumbCache> {
            Box::new(cutlass_playback::FilmCache::new(folder))
        });
        self.thumbnails = Some(Thumbnails::start_with(self.readers.clone(), cache, ready));
    }

    /// The filmstrip of clip `id`, drawn `clip_width` by `height` pixels:
    /// the tiles that meet `visible`, pixels from the clip's left edge, each
    /// with its picture once stored. A missing picture is asked for when the
    /// frame ends, by [`Self::send_timeline_asks`]. A clip with no picture file
    /// has no filmstrip.
    pub fn film(
        &mut self,
        id: &SegmentId,
        clip_width: f64,
        height: f64,
        visible: std::ops::Range<f64>,
    ) -> Vec<FilmCell> {
        let (Some(thumbnails), Some(session)) = (self.thumbnails.as_ref(), self.session.as_ref())
        else {
            return Vec::new();
        };
        let cells = film_cells(
            session.draft(),
            self.path.as_deref(),
            thumbnails,
            id,
            clip_width,
            height,
            visible,
            self.pixel_size,
        );
        self.film_asks.extend(
            cells
                .iter()
                .filter(|cell| cell.waiting)
                .map(|cell| cell.key.clone()),
        );
        cells
    }

    /// Send this frame's thumbnail and waveform asks, and pause both
    /// workers while playing.
    pub fn send_timeline_asks(&mut self) {
        let asks = std::mem::take(&mut self.film_asks);
        if let Some(thumbnails) = self.thumbnails.as_ref() {
            thumbnails.set_paused(self.playing);
            thumbnails.want(asks);
        }
        let asks = std::mem::take(&mut self.wave_asks);
        if let Some(waveforms) = self.waveforms.as_ref() {
            waveforms.set_paused(self.playing);
            waveforms.want(asks);
        }
    }

    /// Read timeline waveforms on their own thread. `ready` runs there after
    /// each publish.
    pub fn start_waveforms(&mut self, ready: impl Fn() + Send + 'static) {
        self.waveforms = Some(Waveforms::start(self.readers.clone(), ready));
    }

    /// The waveform of clip `id`, `clip_width` pixels wide: one level, 0 to
    /// 1, per pixel column of `visible`, pixels from the clip's left edge,
    /// at the clip's volume. A file not read yet is asked for when the frame
    /// ends: an audio clip has no waveform until its peaks arrive, a video
    /// clip an empty one. A video file with no sound has none.
    pub fn wave(
        &mut self,
        id: &SegmentId,
        clip_width: f64,
        visible: std::ops::Range<f64>,
    ) -> Option<ClipWave> {
        let waveforms = self.waveforms.as_ref()?;
        let draft = self.session.as_ref().map(Session::draft)?;
        cutlass_playback::clip_wave(
            draft,
            self.path.as_deref(),
            waveforms,
            id,
            self.pixel_size,
            clip_width,
            visible,
            &mut self.wave_asks,
        )
    }

    /// The library poster of material `id`: a thumbnail of its first frame,
    /// with the key it is stored under. Asked for when the frame ends while
    /// missing. Sound has no poster.
    pub fn poster(&mut self, id: &str) -> Option<(ThumbKey, Option<Arc<Thumb>>)> {
        let thumbnails = self.thumbnails.as_ref()?;
        let draft = self.session.as_ref().map(Session::draft)?;
        let Some(MaterialRef::Video(video)) = draft.materials.get(id) else {
            return None;
        };
        let path = self.media_file(Some(&video.path))?;
        let key = ThumbKey {
            path,
            time: Micros(0),
        };
        let thumb = thumbnails.get(&key);
        if thumb.is_none() {
            self.film_asks.push(key.clone());
        }
        Some((key, thumb))
    }

    /// The poster of the media file at `path`: a thumbnail of its first
    /// frame, with the key it is stored under. Asked for when the frame
    /// ends while missing.
    pub fn file_poster(&mut self, path: &Path) -> Option<(ThumbKey, Option<Arc<Thumb>>)> {
        self.file_frame(path, Micros(0))
    }

    /// The frame of the file at `path` at `time` in it, as
    /// [`Self::file_poster`] gives the first.
    pub fn file_frame(
        &mut self,
        path: &Path,
        time: Micros,
    ) -> Option<(ThumbKey, Option<Arc<Thumb>>)> {
        let thumbnails = self.thumbnails.as_ref()?;
        let key = ThumbKey {
            path: path.to_path_buf(),
            time,
        };
        let thumb = thumbnails.get(&key);
        if thumb.is_none() {
            self.film_asks.push(key.clone());
        }
        Some((key, thumb))
    }

    /// The library waveform of audio material `id`: `columns` levels, 0 to
    /// 1, across the whole file, once any of it is read. Asked for when the
    /// frame ends while missing or still being read.
    /// Spread again only when the peaks, length or width moved.
    pub fn material_wave(&mut self, id: &str, columns: usize) -> Option<Arc<[f32]>> {
        let waveforms = self.waveforms.as_ref()?;
        let draft = self.session.as_ref().map(Session::draft)?;
        let Some(MaterialRef::Audio(audio)) = draft.materials.get(id) else {
            return None;
        };
        let duration = audio.duration.0;
        let path = self.media_file(Some(&audio.path))?;
        let Some(peaks) = waveforms.get(&path) else {
            self.wave_asks.push(path);
            return None;
        };
        if !peaks.complete {
            self.wave_asks.push(path);
        }
        if let Some(kept) = self.card_waves.get(id)
            && Arc::ptr_eq(&kept.peaks, &peaks)
            && kept.duration == duration
            && kept.columns == columns
        {
            return Some(Arc::clone(&kept.levels));
        }
        let levels: Arc<[f32]> = peaks.spread(duration, columns).into();
        self.card_waves.insert(
            id.to_owned(),
            CardWave {
                peaks,
                duration,
                columns,
                levels: Arc::clone(&levels),
            },
        );
        Some(levels)
    }

    /// A stored media path as a file: inside the project when relative.
    fn media_file(&self, stored: Option<&str>) -> Option<PathBuf> {
        media_file(self.path.as_deref(), stored)
    }

    /// Black under the preview canvas, or nothing so it shows clear.
    pub fn preview_black(&self) -> bool {
        self.preview_black
    }

    pub fn toggle_preview_background(&mut self) {
        self.preview_black = !self.preview_black;
    }

    pub fn notice(&self) -> &str {
        &self.notice
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Save the settings to `path` from now on. `generation` is what the
    /// file held when it was read.
    pub fn keep_settings_file(&mut self, path: PathBuf, generation: u64) {
        self.settings_file = Some((path, generation));
    }

    /// Read and save the looks kept with "Save as preset" at `path` from
    /// now on. A file that is not there yet holds none.
    pub fn keep_presets_file(&mut self, path: PathBuf) {
        self.saved_looks = cutlass_editor::LookShelf::open(path);
    }

    /// Read and save the colour presets at `path` from now on. A file that
    /// is not there yet holds none.
    pub fn keep_grades_file(&mut self, path: PathBuf) {
        self.saved_grades = std::fs::read(&path)
            .map(|bytes| cutlass_editor::read_grades(&bytes))
            .unwrap_or_default();
        self.grades_file = Some(path);
    }

    /// The colour presets, oldest first.
    #[must_use]
    pub fn saved_grades(&self) -> &[cutlass_editor::SavedGrade] {
        &self.saved_grades
    }

    /// Whether the selected clip has colour work to keep as a preset.
    #[must_use]
    pub fn can_save_grade(&self) -> bool {
        let (Ok(segment_id), Some(draft)) = (self.adjust_segment(), self.draft()) else {
            return false;
        };
        !cutlass_session::grade_parts(draft, &segment_id).is_empty()
    }

    /// Keep the selected clip's colour work as a preset, named after how
    /// many there are, for every project.
    pub fn save_grade_preset(&mut self) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        let name = format!("Preset {}", self.saved_grades.len() + 1);
        let grade = cutlass_editor::saved_grade(self.session_draft()?, &segment_id, &name)
            .ok_or_else(|| {
                ShellError::Unavailable("the clip has no colour work to keep".to_owned())
            })?;
        self.saved_grades.push(grade);
        self.write_grades()?;
        self.set_notice(format!("Saved {name}"));
        Ok(())
    }

    /// Whether the clip menu's Save preset has something to keep: a
    /// title's or caption's look, or a picture's colour work.
    #[must_use]
    pub fn can_save_preset(&self) -> bool {
        self.text_segment().is_ok() || self.can_save_grade()
    }

    /// The clip menu's Save preset: a title's or caption's look goes with
    /// the text presets, a picture's colour work with the colour ones.
    pub fn save_preset(&mut self) -> Result<(), ShellError> {
        if self.text_segment().is_ok() {
            self.save_text_preset()?;
            let name = self
                .saved_looks
                .looks()
                .last()
                .map(|look| look.name.clone())
                .unwrap_or_default();
            self.set_notice(format!("Saved {name}"));
            return Ok(());
        }
        self.save_grade_preset()
    }

    /// Forget colour preset `index`.
    pub fn delete_grade_preset(&mut self, index: usize) -> Result<(), ShellError> {
        if index >= self.saved_grades.len() {
            return Err(ShellError::Unavailable("no such preset".to_owned()));
        }
        self.saved_grades.remove(index);
        self.write_grades()
    }

    /// Give the selected clip colour preset `index`'s colour work in place
    /// of its own, as one undo step.
    pub fn set_grade_preset(&mut self, index: usize) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        let Some(grade) = self.saved_grades.get(index).cloned() else {
            return Err(ShellError::Unavailable("no such preset".to_owned()));
        };
        let request =
            cutlass_editor::grade_request(&grade, &[segment_id], &mut |prefix| self.fresh(prefix));
        self.apply(request)
    }

    fn write_grades(&self) -> Result<(), ShellError> {
        let Some(path) = &self.grades_file else {
            return Ok(());
        };
        let failed = |error: std::io::Error| {
            ShellError::Unavailable(format!("the presets were not saved: {error}"))
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(failed)?;
        }
        std::fs::write(path, cutlass_editor::write_grades(&self.saved_grades)).map_err(failed)
    }

    /// Keep the assistant's notes at `path` from now on.
    pub fn keep_notes_file(&mut self, path: PathBuf) {
        self.notes_file = Some(path);
    }

    /// Where the open project's conversation with the assistant is kept,
    /// beside the notes, while Memory is on; `None` with Memory off, no
    /// project open, or no notes folder.
    #[must_use]
    pub fn assistant_chat_file(&self) -> Option<PathBuf> {
        if !self.settings.memory {
            return None;
        }
        let project = self.project_folder()?;
        let notes = self.notes_file.as_ref()?;
        // The notes sit in the Assistant folder of the Cutlass folder.
        let root = notes.parent()?.parent()?;
        Some(Home::at(root).ok()?.assistant_chat_file(project))
    }

    /// What the open project calls itself to the assistant's kept
    /// conversation: its id and when it was made. A project made where a
    /// deleted one was has the same folder and the same id, and was made
    /// at another time. Empty with no project open.
    #[must_use]
    pub fn assistant_chat_project(&self) -> String {
        self.folder
            .as_ref()
            .map(|folder| format!("{}@{}", folder.draft.id, folder.draft.create_time))
            .unwrap_or_default()
    }

    /// The assistant's notes; empty when there are none.
    #[must_use]
    pub fn assistant_notes(&self) -> String {
        self.notes_file
            .as_ref()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .unwrap_or_default()
    }

    /// What the user is looking at now, for the assistant: the playhead,
    /// the selected clips and the clips playing at the playhead. Empty
    /// when no project is open.
    #[must_use]
    pub fn assistant_view(&self) -> String {
        self.draft()
            .map(|draft| cutlass_agent::view_note(draft, self.playhead, &self.selection))
            .unwrap_or_default()
    }

    /// Write the assistant's notes; empty notes delete the file.
    pub fn set_assistant_notes(&mut self, notes: &str) -> Result<(), ShellError> {
        let Some(path) = &self.notes_file else {
            return Err(ShellError::Unavailable(
                "this window keeps no notes".to_owned(),
            ));
        };
        let failed = |error: std::io::Error| {
            ShellError::Unavailable(format!("the notes were not saved: {error}"))
        };
        if notes.trim().is_empty() {
            return match std::fs::remove_file(path) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(failed(error)),
                _ => Ok(()),
            };
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(failed)?;
        }
        std::fs::write(path, notes).map_err(failed)
    }

    /// The looks saved with "Save as preset", oldest first.
    #[must_use]
    pub fn saved_looks(&self) -> &[cutlass_editor::SavedLook] {
        self.saved_looks.looks()
    }

    /// Save the selected title's or caption's look as a preset, named
    /// after how many there are. It is kept for every project.
    pub fn save_text_preset(&mut self) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        let draft = self
            .session
            .as_ref()
            .map(Session::draft)
            .ok_or(ShellError::NoProject)?;
        self.saved_looks
            .keep(draft, &segment_id)
            .map(|_| ())
            .map_err(ShellError::Unavailable)
    }

    /// Forget saved preset `index`.
    pub fn delete_text_preset(&mut self, index: usize) -> Result<(), ShellError> {
        self.saved_looks
            .forget(index)
            .map_err(ShellError::Unavailable)
    }

    /// Give the selected title or caption saved preset `index`'s look, in
    /// one undo step; with "Apply to all main captions" on, every caption
    /// on the row.
    pub fn set_saved_preset(&mut self, index: usize) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let Some(look) = self.saved_looks.looks().get(index).cloned() else {
            return Err(ShellError::Unavailable("no such preset".to_owned()));
        };
        let face = self.face.name().to_owned();
        let line_width = self
            .draft()
            .map_or(0.0, |draft| cutlass_editor::look_line_width(draft, &look));
        let mut requests = cutlass_editor::look_requests(&segment_id, &look, &face, line_width);
        // Each clip the look reaches glows with a glow of its own.
        for clip in self.styled_clips(segment_id) {
            let glow_id = MaterialId::new(self.fresh("glow"));
            requests.extend(cutlass_editor::look_glow_request(&clip, &look, glow_id));
        }
        self.apply_text_requests(requests)
    }

    /// Apply `requests` on the selected text as one step, on every main
    /// caption when "Apply to all main captions" is on.
    pub(super) fn apply_text_requests(&mut self, requests: Vec<Request>) -> Result<(), ShellError> {
        let every = match self.draft() {
            Some(draft) if self.all_captions => requests
                .iter()
                .flat_map(|request| cutlass_editor::for_every_caption(draft, request))
                .collect(),
            _ => requests,
        };
        self.apply_requests(&every)
    }

    /// Write the settings, when they have a file. Another window's write
    /// since the read is taken as the base, and ours is written over it.
    fn save_settings(&mut self) {
        let Some((path, generation)) = self.settings_file.clone() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut written = cutlass_settings::save(&path, generation, &self.settings);
        if let Err(cutlass_settings::SettingsError::GenerationMismatch { actual, .. }) = written {
            written = cutlass_settings::save(&path, actual, &self.settings);
        }
        match written {
            Ok(next) => self.settings_file = Some((path, next)),
            Err(error) => cutlass_logger::warn!("settings: {error}"),
        }
    }

    /// Recent projects that are still there, newest first, leaving out those
    /// under `root`, which the launch list already shows.
    pub fn recent_projects(&self, root: &Path) -> Vec<ListedProject> {
        let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        self.settings
            .recent_projects
            .iter()
            .filter(|path| {
                !path
                    .canonicalize()
                    .unwrap_or_else(|_| path.to_path_buf())
                    .starts_with(&root)
            })
            .filter_map(|path| cutlass_store::listed_project(path))
            .collect()
    }

    pub fn set_seek_during_playback(&mut self, value: SeekDuringPlayback) {
        self.update_settings(|settings| settings.playback.seek_during_playback = value);
    }

    pub fn set_scrub_audio(&mut self, value: bool) {
        self.update_settings(|settings| settings.playback.scrub_audio = value);
    }

    pub fn project_folder(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn project_name(&self) -> String {
        self.session
            .as_ref()
            .map(|session| session.draft().name.clone())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "Untitled".to_owned())
    }

    /// The one folder everything Cutlass writes lives under.
    ///
    /// On macOS this is `~/Library/Application Support/Cutlass`. Naming it
    /// does not create it.
    #[must_use]
    pub fn home() -> Home {
        cutlass_storage::desktop_home()
    }

    /// Where new projects are created and where the launch list looks.
    ///
    /// The directory is created when the first project is saved.
    #[must_use]
    pub fn projects_directory() -> PathBuf {
        Self::home().projects()
    }

    /// The user's settings file.
    #[must_use]
    pub fn settings_path() -> PathBuf {
        Self::home().settings_file()
    }

    /// Projects under `root`, newest first. A folder without a draft is skipped.
    #[must_use]
    pub fn list_projects(root: &Path) -> Vec<ListedProject> {
        cutlass_store::list_projects(root)
    }

    /// Write a new empty project under `root` and return its folder.
    pub fn create_project(root: &Path) -> Result<PathBuf, ShellError> {
        cutlass_store::create_project(root).map_err(ShellError::Store)
    }

    /// Write the open project, then leave it so the launch list is showing.
    pub fn close_project(&mut self) -> Result<(), ShellError> {
        if self.session.is_some() {
            self.save()?;
        }
        if let Some(path) = self.path.as_ref() {
            cutlass_logger::info!("close project {}", path.display());
        }
        self.session = None;
        self.close_proxies();
        self.waiting_imports.clear();
        self.lanes_cache.replace(None);
        self.bars_cache.replace(None);
        self.card_waves.clear();
        self.folder = None;
        self.socket = None;
        self.hold = None;
        self.saved = None;
        self.path = None;
        self.playhead = Micros(0);
        self.playing = false;
        self.marks.clear();
        self.view_origin = 0;
        self.selection.clear();
        self.clipboard.clear();
        self.clip_menu = None;
        self.blade = false;
        self.selected_marker = None;
        self.beating = false;
        self.selected_beat = None;
        self.selected_transition = None;
        self.selected_keys.clear();
        self.cancel_clip_drag();
        self.fitted = false;
        self.notice.clear();
        self.transport.forget_files();
        self.silence();
        Ok(())
    }

    pub fn playing(&self) -> bool {
        self.playing
    }

    pub fn playhead(&self) -> Micros {
        self.playhead
    }

    pub fn pixel_size(&self) -> f64 {
        self.pixel_size
    }

    /// Draw the lanes at `size` pixels a microsecond and keep it, as a
    /// zoom the user chose is kept.
    #[cfg(test)]
    pub(crate) fn pixel_size_for_test(&mut self, size: f64) {
        self.pixel_size = size;
        self.fitted = true;
    }

    /// The time at the left edge of the lanes.
    pub fn view_origin(&self) -> Micros {
        Micros(self.view_origin.max(0))
    }

    pub fn library_width(&self) -> f32 {
        self.library_width
    }

    pub fn inspector_width(&self) -> f32 {
        self.inspector_width
    }

    pub fn timeline_height(&self) -> f32 {
        self.timeline_height
    }

    pub fn set_lane_width(&mut self, width: f32) {
        if width.is_finite() && width > 0.0 {
            self.lane_width = f64::from(width);
        }
    }

    /// Remember the lane width. Until a cut has been fit once, an empty
    /// timeline shows [`EMPTY_SPAN`] across a third of the lanes, and the
    /// first clip, or a saved cut, is fit to three quarters.
    pub fn prepare_lane(&mut self, width: f32) {
        self.set_lane_width(width);
        if self.fitted || self.session.is_none() {
            return;
        }
        if self.cut_duration().0 > 0 {
            self.fitted = self.zoom_fit().is_ok();
        } else if let Some(size) = empty_pixel_size(self.lane_width, self.zoom_bounds().rate) {
            self.pixel_size = size;
        }
    }

    pub fn revision(&self) -> Option<u64> {
        self.session.as_ref().map(Session::revision)
    }

    /// The open session, for a host that edits it elsewhere.
    pub fn session(&self) -> Option<&Session> {
        self.session.as_ref()
    }

    /// Take `session` as the open one, keeping its linkage. A headless host
    /// edits a copy and hands it back before it saves.
    pub fn adopt_session(&mut self, session: Session) -> Result<(), ShellError> {
        if self.session.is_none() {
            return Err(ShellError::NoProject);
        }
        self.session = Some(session);
        self.lanes_cache.replace(None);
        self.bars_cache.replace(None);
        Ok(())
    }

    pub fn draft(&self) -> Option<&Draft> {
        self.session.as_ref().map(Session::draft)
    }

    /// Software output and a live device are open. Linux and a missing device
    /// are not. Pictures still advance either way.
    pub fn audio_output_open(&self) -> bool {
        self.transport.gap().is_none()
    }

    /// Replace the software buffer with the output for `host`.
    pub fn open_preview_audio(&mut self, host: AudioHost) {
        self.transport.open(host);
    }

    #[cfg(test)]
    pub(crate) fn queued_preview(&self) -> &[u8] {
        self.transport.output().queued()
    }

    pub fn open_folder(&mut self, path: &Path) -> Result<(), ShellError> {
        cutlass_logger::info!("open project {}", path.display());
        let opened = self.open_folder_in(path);
        match &opened {
            Ok(()) => {
                cutlass_logger::info!(
                    "opened project {} at revision {}",
                    path.display(),
                    self.session.as_ref().map_or(0, Session::revision)
                );
                self.prune_mattes();
                self.prune_removed();
            }
            Err(error) => cutlass_logger::error!("open project {}: {error}", path.display()),
        }
        opened
    }

    fn open_folder_in(&mut self, path: &Path) -> Result<(), ShellError> {
        self.open_folder_once(path, true)
    }

    /// Open `path`. With `may_ask`, a window that finds it held asks the
    /// holder once to let it go.
    fn open_folder_once(&mut self, path: &Path, may_ask: bool) -> Result<(), ShellError> {
        if self.unsaved() {
            self.save()?;
        }
        let opened = cutlass_store::open(path).map_err(ShellError::Store)?;
        let hold = match cutlass_store::hold(path) {
            // A window asks a `cutlass mcp` that holds the project to hand
            // it over, and reads the folder again as that host saved it.
            Err(StoreError::Held { .. })
                if may_ask
                    && self.wake.is_some()
                    && !self.holds(path)
                    && Self::ask_holder_to_yield(path) =>
            {
                return self.open_folder_once(path, false);
            }
            other => other.map_err(ShellError::Store)?,
        };
        let rate = opened
            .folder
            .draft
            .frame_rate()
            .unwrap_or(FrameRate::FPS_30);
        self.path = Some(path.to_path_buf());
        let has_pairs = draft_has_linkage(&opened.folder.draft);
        let linkage = linkage_from_biz(
            opened.folder.biz_config.as_ref(),
            opened.folder.draft.id.as_str(),
            has_pairs,
        );
        let mut draft = opened.folder.draft.clone();
        // Captions an earlier build made with no font file drew nothing.
        let filled = cutlass_editor::fill_caption_faces(&mut draft, self.face.name());
        if filled > 0 {
            cutlass_logger::info!(
                "{filled} captions had no font file; set in {}",
                self.face.name()
            );
        }
        let mut session = Session::open_project(draft).starting_at(opening_revision());
        session.set_linkage(linkage);
        self.outer.clear();
        self.saved = Some((session.revision(), Instant::now()));
        self.session = Some(session);
        self.lanes_cache.replace(None);
        self.bars_cache.replace(None);
        self.folder = Some(opened.folder);
        self.library_edits = 0;
        self.library_saved = 0;
        let unclean = hold.unclean();
        self.hold = Some(hold);
        self.open_socket();
        self.waiting_imports.clear();
        let recent = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        self.settings.note_recent(&recent);
        self.save_settings();
        self.playhead = Micros(0);
        self.playing = false;
        self.marks.clear();
        self.view_origin = 0;
        self.selection.clear();
        self.clipboard.clear();
        self.clip_menu = None;
        self.blade = false;
        self.selected_marker = None;
        self.beating = false;
        self.selected_beat = None;
        self.selected_transition = None;
        self.selected_keys.clear();
        self.cancel_clip_drag();
        self.pixel_size = opening_pixel_size(rate);
        self.fitted = false;
        self.notice.clear();
        if unclean {
            cutlass_logger::warn!(
                "{} was not closed cleanly last time; recovered",
                path.display()
            );
            self.set_notice(RECOVERED_NOTICE.to_owned());
        }
        self.transport.forget_files();
        self.silence();
        self.find_renders();
        self.open_proxies();
        Ok(())
    }

    pub fn save(&mut self) -> Result<(), ShellError> {
        // A write already under way finishes first, so two never overlap.
        self.finish_background_save();
        let (path, folder, revision) = match self.save_snapshot() {
            Ok(snapshot) => snapshot,
            Err(error) => {
                cutlass_logger::error!("save: {error}");
                return Err(error);
            }
        };
        let library = self.library_edits;
        if let Err(error) = folder.save(&path) {
            cutlass_logger::error!("save {}: {error}", path.display());
            return Err(ShellError::Store(error));
        }
        cutlass_logger::info!("saved {} at revision {revision}", path.display());
        self.saved = Some((revision, Instant::now()));
        self.library_saved = library;
        Ok(())
    }

    /// Bring the folder up to the open draft, and hand back where to write
    /// it, a copy to write, and the revision that copy holds.
    fn save_snapshot(&mut self) -> Result<(PathBuf, Folder, u64), ShellError> {
        let path = self.path.clone().ok_or(ShellError::NoProject)?;
        if !path.is_dir() {
            return Err(ShellError::MissingFolder(path));
        }
        let session = self.session.as_ref().ok_or(ShellError::NoProject)?;
        let linkage = session.linkage();
        let revision = session.revision();
        let draft = self.root_draft().ok_or(ShellError::NoProject)?;
        let folder = self.folder.as_mut().ok_or(ShellError::NoProject)?;
        let main = folder.project.main_timeline_id.clone();
        let name = draft.name.clone();
        folder.draft = draft.clone();
        if let Some(timeline) = folder.timelines.get_mut(&main) {
            *timeline = draft;
        }
        if let Some(entry) = folder
            .project
            .timelines
            .iter_mut()
            .find(|entry| entry.id == main)
        {
            entry.name.clone_from(&name);
        }
        for dock in &mut folder.layout.dock_items {
            if let Some(index) = dock.timeline_ids.iter().position(|id| id == &main)
                && let Some(slot) = dock.timeline_names.get_mut(index)
            {
                slot.clone_from(&name);
            }
        }
        folder.set_linkage(linkage);
        Ok((path, folder.clone(), revision))
    }

    /// Wait for the background write, if one is under way, and record how
    /// it went.
    fn finish_background_save(&mut self) {
        if let Some(saving) = self.saving.take() {
            let written = saving.handle.join();
            if self.path.as_ref() == Some(&saving.project) {
                if matches!(written, Ok(Ok(()))) {
                    self.library_saved = saving.library;
                }
                self.record_background_save(saving.revision, written);
            } else if let Ok(Err(error)) = written {
                cutlass_logger::error!("autosave of {}: {error}", saving.project.display());
            }
        }
    }

    fn record_background_save(
        &mut self,
        revision: u64,
        written: std::thread::Result<Result<(), StoreError>>,
    ) {
        let error = match written {
            Ok(Ok(())) => {
                cutlass_logger::debug!("autosaved revision {revision}");
                self.saved = Some((revision, Instant::now()));
                return;
            }
            Ok(Err(error)) => ShellError::Store(error),
            Err(_) => ShellError::Io("the save stopped unexpectedly".to_owned()),
        };
        self.autosave_failed(&error);
    }

    /// The edits stay unsaved, so quitting still writes them; the clock
    /// restarts so a failing disk is tried once per gap.
    fn autosave_failed(&mut self, error: &ShellError) {
        cutlass_logger::error!("autosave: {error}");
        if let Some((saved, _)) = self.saved {
            self.saved = Some((saved, Instant::now()));
        }
        self.set_notice(format!("Could not save: {error}"));
    }

    /// Write the project when an edit has landed since the last write, at
    /// most once per [`AUTOSAVE_GAP`]. The write runs on its own thread, so
    /// the window does not wait for the disk. Returns how long until the
    /// window should look again.
    pub fn autosave(&mut self) -> Option<Duration> {
        const LOOK_AGAIN: Duration = Duration::from_millis(50);
        if let Some(saving) = self.saving.as_ref() {
            if !saving.handle.is_finished() {
                return Some(LOOK_AGAIN);
            }
            self.finish_background_save();
        }
        if !self.unsaved() {
            return None;
        }
        let (_, at) = self.saved?;
        let wait = AUTOSAVE_GAP.saturating_sub(at.elapsed());
        if !wait.is_zero() {
            return Some(wait);
        }
        let (path, folder, revision) = match self.save_snapshot() {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.autosave_failed(&error);
                return Some(AUTOSAVE_GAP);
            }
        };
        let project = path.clone();
        let spawned = std::thread::Builder::new()
            .name("cutlass autosave".to_owned())
            .spawn(move || folder.save(&path));
        match spawned {
            Ok(handle) => {
                self.saving = Some(Saving {
                    revision,
                    library: self.library_edits,
                    project,
                    handle,
                });
                Some(LOOK_AGAIN)
            }
            Err(error) => {
                self.autosave_failed(&ShellError::Io(error.to_string()));
                Some(AUTOSAVE_GAP)
            }
        }
    }

    /// An edit has landed since the folder was last written.
    pub fn unsaved(&self) -> bool {
        match (self.session.as_ref(), self.saved) {
            (Some(session), Some((saved, _))) => {
                session.revision() != saved || self.library_edits != self.library_saved
            }
            _ => false,
        }
    }

    /// The library's folders, and the cards taken out of it.
    #[must_use]
    pub fn library_store(&self) -> &cutlass_model::VirtualStore {
        static EMPTY: std::sync::LazyLock<cutlass_model::VirtualStore> =
            std::sync::LazyLock::new(cutlass_model::VirtualStore::default);
        self.folder
            .as_ref()
            .and_then(|folder| folder.virtual_store.as_ref())
            .unwrap_or(&EMPTY)
    }

    /// The file cards of `shelf` in `folder`, through the shared rules.
    #[must_use]
    pub fn library_files(
        &self,
        shelf: cutlass_editor::LibraryShelf,
        folder: &str,
        sort: cutlass_editor::LibrarySort,
        query: &str,
    ) -> Vec<cutlass_editor::LibraryFile> {
        let Some(draft) = self.draft() else {
            return Vec::new();
        };
        cutlass_editor::library_files(draft, self.library_store(), shelf, folder, sort, query)
    }

    /// Change the library's folders. The project then has unsaved changes.
    fn edit_library<R>(
        &mut self,
        edit: impl FnOnce(&mut cutlass_model::VirtualStore) -> R,
    ) -> Result<R, ShellError> {
        let folder = self.folder.as_mut().ok_or(ShellError::NoProject)?;
        let store = folder.virtual_store.get_or_insert_with(Default::default);
        let before = store.clone();
        let result = edit(store);
        if *store != before {
            self.library_edits = self.library_edits.wrapping_add(1);
        }
        Ok(result)
    }

    /// A new folder in `parent`, holding `with`. Returns its id.
    pub fn new_library_folder(
        &mut self,
        parent: &str,
        with: &[String],
    ) -> Result<String, ShellError> {
        let mut id = self.fresh("folder");
        while self
            .library_store()
            .folders
            .iter()
            .any(|folder| folder.id == id)
        {
            id = self.fresh("folder");
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| {
                i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
            });
        let with: Vec<&str> = with.iter().map(String::as_str).collect();
        self.edit_library(|store| cutlass_editor::add_folder(store, &id, parent, &with, now))?;
        Ok(id)
    }

    /// Name a library folder. A blank name keeps the old one.
    pub fn rename_library_folder(&mut self, id: &str, name: &str) -> Result<(), ShellError> {
        self.edit_library(|store| cutlass_editor::rename_folder(store, id, name))?;
        Ok(())
    }

    /// Delete a library folder and the folders in it; their files move up.
    /// Returns where they went.
    pub fn delete_library_folder(&mut self, id: &str) -> Result<Option<String>, ShellError> {
        let name = self.library_folder_name(id);
        let parent = self.edit_library(|store| cutlass_editor::delete_folder(store, id))?;
        if parent.is_some() {
            self.set_notice(format!("Deleted {name}"));
        }
        Ok(parent)
    }

    /// Move a card or folder into `parent`. Says where it went.
    pub fn move_library_item(&mut self, child: &str, parent: &str) -> Result<bool, ShellError> {
        let moved = self.edit_library(|store| cutlass_editor::place(store, child, parent))?;
        if moved {
            let name = self.library_item_name(child);
            let place = if parent.is_empty() {
                "All".to_owned()
            } else {
                self.library_folder_name(parent)
            };
            self.set_notice(format!("Moved {name} to {place}"));
        }
        Ok(moved)
    }

    /// Take file cards out of the library. Their clips stay.
    pub fn hide_library_files(&mut self, ids: &[String]) -> Result<(), ShellError> {
        let paths: Vec<(String, String)> = ids
            .iter()
            .filter_map(|id| Some((id.clone(), self.library_path(id)?)))
            .collect();
        let name = match ids {
            [one] => self.library_item_name(one),
            many => format!("{} items", many.len()),
        };
        self.edit_library(|store| {
            for (id, path) in &paths {
                cutlass_editor::hide_file(store, id, path);
            }
        })?;
        if !paths.is_empty() {
            self.set_notice(format!("Deleted {name}"));
        }
        Ok(())
    }

    /// Deactivate the selection, or activate it again when every picked
    /// clip is already off. One undo step. A deactivated clip is neither
    /// drawn nor heard.
    pub fn toggle_active(&mut self) -> Result<(), ShellError> {
        let picked = self.selection();
        if picked.is_empty() {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        }
        let draft = self.session_draft()?;
        let segments: Vec<&Segment> = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .filter(|segment| picked.contains(&segment.id))
            .collect();
        let active = segments.iter().all(|segment| !segment.visible);
        let requests: Vec<Request> = segments
            .iter()
            .map(|segment| Request::SetActive {
                segment_id: segment.id.clone(),
                active,
            })
            .collect();
        self.apply_requests(&requests)
    }

    /// Every picked clip is deactivated.
    #[must_use]
    pub fn selection_inactive(&self) -> bool {
        let picked = self.selection();
        !picked.is_empty()
            && self.draft().is_some_and(|draft| {
                draft
                    .tracks
                    .iter()
                    .flat_map(|track| &track.segments)
                    .filter(|segment| picked.contains(&segment.id))
                    .all(|segment| !segment.visible)
            })
    }

    /// Show the selected clip's file in the system's file manager.
    pub fn reveal_selected_file(&self) -> Result<(), ShellError> {
        let segment = self
            .selected_segment()
            .ok_or_else(|| ShellError::Unavailable("nothing is selected".to_owned()))?;
        self.reveal_library_file(segment.material_id.as_str())
    }

    /// The selected clip names a file on disk.
    #[must_use]
    pub fn selected_has_file(&self) -> bool {
        self.selected_segment()
            .and_then(|segment| self.library_path(segment.material_id.as_str()))
            .is_some_and(|path| !path.is_empty())
    }

    /// Mark in at the selected clips' start.
    pub fn mark_clip_in(&mut self) -> Result<(), ShellError> {
        let start = self.selected_span()?.0;
        self.marks.set_in(start);
        Ok(())
    }

    /// Mark out at the selected clips' end.
    pub fn mark_clip_out(&mut self) -> Result<(), ShellError> {
        let (start, duration) = self.selected_span()?;
        self.marks
            .set_out(Micros(start.0.saturating_add(duration.0)));
        Ok(())
    }

    /// The span the selected clips cover together: the earliest start, and
    /// the length up to the latest end.
    fn selected_span(&self) -> Result<(Micros, Micros), ShellError> {
        let nothing = || ShellError::Unavailable("nothing is selected".to_owned());
        let draft = self.draft().ok_or_else(nothing)?;
        let (start, end) = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .filter(|segment| self.selection.contains(&segment.id))
            .map(|segment| {
                let start = segment.target.start.0;
                (start, start.saturating_add(segment.target.duration.0))
            })
            .reduce(|(start, end), (from, to)| (start.min(from), end.max(to)))
            .ok_or_else(nothing)?;
        Ok((Micros(start), Micros(end - start)))
    }

    /// Show a card's file in the system's file manager.
    pub fn reveal_library_file(&self, id: &str) -> Result<(), ShellError> {
        let path = self
            .library_path(id)
            .filter(|path| !path.is_empty())
            .ok_or_else(|| ShellError::Io("this item has no file".to_owned()))?;
        let file = media_file(self.path.as_deref(), Some(&path))
            .ok_or_else(|| ShellError::Io(format!("{path} is not in the project")))?;
        reveal(&file)
    }

    fn library_path(&self, id: &str) -> Option<String> {
        let materials = &self.draft()?.materials;
        materials
            .videos
            .iter()
            .find(|video| video.id.as_str() == id)
            .map(|video| video.path.clone())
            .or_else(|| {
                materials
                    .audios
                    .iter()
                    .find(|audio| audio.id.as_str() == id)
                    .map(|audio| audio.path.clone())
            })
    }

    fn library_folder_name(&self, id: &str) -> String {
        self.library_store()
            .folders
            .iter()
            .find(|folder| folder.id == id)
            .map_or_else(|| "Folder".to_owned(), |folder| folder.display_name.clone())
    }

    fn library_item_name(&self, id: &str) -> String {
        if self
            .library_store()
            .folders
            .iter()
            .any(|folder| folder.id == id)
        {
            return self.library_folder_name(id);
        }
        match self.library_path(id) {
            Some(path) if !path.is_empty() => Path::new(&path)
                .file_name()
                .map_or(path.clone(), |name| name.to_string_lossy().into_owned()),
            _ => "Clip".to_owned(),
        }
    }

    pub fn import_file(&mut self, path: &Path) -> Result<(), ShellError> {
        match self.import_file_in(path) {
            Ok(()) => Ok(()),
            Err(error) => {
                cutlass_logger::error!("import {}: {error}", path.display());
                Err(error)
            }
        }
    }

    fn import_file_in(&mut self, path: &Path) -> Result<(), ShellError> {
        cutlass_logger::info!("import {}", path.display());
        let probed = probe::probe(path).map_err(|error| ShellError::Probe(error.to_string()))?;
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        let link = self.settings.import.link;
        let (stored, copied) = place_in_project(&project, path, None, link)?;
        let imported = self.import_medium(probed, stored);
        if imported.is_err()
            && let Some(copied) = copied
        {
            let _ = std::fs::remove_file(copied);
        }
        imported
    }

    /// The selected clip's file is no longer where the project stored it,
    /// so Link to media can point the clip at where it is now.
    #[must_use]
    pub fn link_media_enabled(&self) -> bool {
        self.selected_segment()
            .and_then(|segment| self.library_path(segment.material_id.as_str()))
            .filter(|stored| !stored.is_empty())
            .is_some_and(|stored| {
                !self
                    .media_file(Some(&stored))
                    .is_some_and(|file| file.is_file())
            })
    }

    /// Point the selected clip's media at the file at `path`, for a file
    /// that has moved. Every clip that plays the missing file plays this
    /// one from then on, each keeping its edits, in one undo step. Like an
    /// import the file is read and copied as a job.
    pub fn start_link(&mut self, path: &Path) -> Result<(), ShellError> {
        cutlass_logger::info!("link the selected clip's media to {}", path.display());
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        let segment = self
            .selected_segment()
            .ok_or_else(|| ShellError::Unavailable("nothing is selected".to_owned()))?;
        let missing = self
            .library_path(segment.material_id.as_str())
            .filter(|stored| !stored.is_empty())
            .ok_or_else(|| ShellError::Unavailable("the clip has no file".to_owned()))?;
        self.refuse_busy()?;
        let source = path.to_path_buf();
        let name = source
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| ShellError::Io("the file has no name".to_owned()))?;
        let link = self.settings.import.link;
        self.start_job("Link", move |progress| {
            progress.stage(&format!("Reading {name}"));
            let placed = probe::probe(&source)
                .map_err(|error| ShellError::Probe(error.to_string()))
                .and_then(|probed| {
                    progress.stage(&format!("Copying {name}"));
                    let (stored, copied) =
                        place_in_project(&project, &source, Some(progress), link)?;
                    Ok((probed, stored, CopyGuard(copied)))
                });
            Box::new(move |shell: &mut Shell| {
                let (probed, stored, mut copy) = placed?;
                let requests = link_requests(shell.session_draft()?, &missing, &probed, &stored);
                if requests.is_empty() {
                    return Err(ShellError::Unavailable(format!(
                        "{name} is not the kind of file the clip plays"
                    )));
                }
                let count = requests.len();
                shell
                    .apply_requests(&requests)
                    .map_err(|error| match error {
                        ShellError::Edit(EditError::SourceBounds) => ShellError::Unavailable(
                            format!("{name} is shorter than the part the clip plays"),
                        ),
                        other => other,
                    })?;
                copy.keep();
                // The pictures and waves drawn for the missing file are stale.
                shell.preview_cache.borrow_mut().clear();
                shell.transport.forget_files();
                shell.set_notice(match count {
                    1 => format!("Linked to {name}"),
                    n => format!("Linked {n} materials to {name}"),
                });
                Ok(())
            })
        })
    }

    /// Play the file at `path` in the selected clip in place of its media,
    /// keeping the clip's edits. Like an import it is read and copied as a
    /// job; the new media joins the library and the clip takes it in one
    /// undo step.
    pub fn start_replace(&mut self, path: &Path) -> Result<(), ShellError> {
        cutlass_logger::info!("replace the selected clip's media with {}", path.display());
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        self.refuse_busy()?;
        let source = path.to_path_buf();
        let name = source
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| ShellError::Io("the file has no name".to_owned()))?;
        let link = self.settings.import.link;
        self.start_job("Replace", move |progress| {
            progress.stage(&format!("Reading {name}"));
            let placed = probe::probe(&source)
                .map_err(|error| ShellError::Probe(error.to_string()))
                .and_then(|probed| {
                    progress.stage(&format!("Copying {name}"));
                    let (stored, copied) =
                        place_in_project(&project, &source, Some(progress), link)?;
                    Ok((probed, stored, CopyGuard(copied)))
                });
            Box::new(move |shell: &mut Shell| {
                let (probed, stored, mut copy) = placed?;
                let import = shell.medium_request(probed, stored);
                let material_id = match &import {
                    Request::Import {
                        medium: ImportedMedium::Video(video),
                    } => video.id.clone(),
                    Request::Import {
                        medium: ImportedMedium::Audio(audio),
                    } => audio.id.clone(),
                    _ => return Err(ShellError::NoProject),
                };
                shell.apply_requests(&[
                    import,
                    Request::ReplaceMedia {
                        segment_id,
                        material_id,
                    },
                ])?;
                copy.keep();
                shell.set_notice(format!("Replaced with {name}"));
                Ok(())
            })
        })
    }

    /// Import `path` as a job: read it, copy it into the project with a
    /// progress bar, then add it to the library when the job lands. A
    /// cancelled import leaves no copy behind.
    pub fn start_import(&mut self, path: &Path) -> Result<(), ShellError> {
        cutlass_logger::info!("import {}", path.display());
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        self.refuse_busy()?;
        let source = path.to_path_buf();
        let name = source
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| ShellError::Io("the file has no name".to_owned()))?;
        let link = self.settings.import.link;
        self.start_job("Import", move |progress| {
            progress.stage(&format!("Reading {name}"));
            let placed = probe::probe(&source)
                .map_err(|error| ShellError::Probe(error.to_string()))
                .and_then(|probed| {
                    progress.stage(&format!("Copying {name}"));
                    let (stored, copied) =
                        place_in_project(&project, &source, Some(progress), link)?;
                    Ok((probed, stored, CopyGuard(copied)))
                });
            Box::new(move |shell: &mut Shell| {
                let (probed, stored, mut copy) = placed.inspect_err(|error| {
                    cutlass_logger::error!("import {name}: {error}");
                })?;
                let before = shell.draft().map(|draft| draft.materials.videos.len());
                shell.import_medium(probed, stored)?;
                copy.keep();
                let video = shell.draft().map(|draft| draft.materials.videos.len()) != before;
                shell.imported = Some(if video {
                    ImportedKind::Video
                } else {
                    ImportedKind::Audio
                });
                shell.set_notice(format!("Imported {name}"));
                Ok(())
            })
        })
    }

    /// What the last import that landed added, once: the window opens that
    /// shelf.
    pub fn take_imported(&mut self) -> Option<ImportedKind> {
        self.imported.take()
    }

    /// The lanes to draw, built again only when the revision moves.
    pub fn lanes(&self) -> Arc<[LaneView]> {
        let Some(session) = self.session.as_ref() else {
            return Arc::from([]);
        };
        let revision = session.revision();
        if let Some((built, lanes)) = self.lanes_cache.borrow().as_ref()
            && *built == revision
        {
            return Arc::clone(lanes);
        }
        let built: Arc<[LaneView]> = build_lanes(session.draft()).into();
        self.lanes_cache
            .replace(Some((revision, Arc::clone(&built))));
        built
    }

    pub fn seek_ruler(&mut self, x: f64) -> Result<Micros, ShellError> {
        let x = self.time_zero_x(x);
        let draft = self.session_draft()?;
        let hit =
            hit_test(draft, self.scale(), Pointer { x, y: 0.0 }).map_err(|_| ShellError::Zoom)?;
        let Some(hit) = hit else {
            return Err(ShellError::Unavailable(
                "the ruler click missed the timeline".to_owned(),
            ));
        };
        // The playhead lands on the frame nearest the pointer, never between
        // two of the ruler's frames.
        let time = self.nearest_frame(hit.time);
        self.seek(time);
        Ok(time)
    }

    fn project_rate(&self) -> FrameRate {
        self.draft()
            .and_then(Draft::frame_rate)
            .unwrap_or(FrameRate::FPS_30)
    }

    /// The start of the project frame nearest `time`.
    fn nearest_frame(&self, time: Micros) -> Micros {
        let rate = self.project_rate();
        let Some(index) = rate.frame_index(Micros(time.0.max(0))) else {
            return time;
        };
        let (Some(start), Some(next)) = (rate.frame_start(index), rate.frame_start(index + 1))
        else {
            return time;
        };
        if time.0 - start.0 < next.0 - time.0 {
            start
        } else {
            next
        }
    }

    /// The start of the project frame `time` falls in.
    fn frame_floor(&self, time: Micros) -> Micros {
        let rate = self.project_rate();
        rate.frame_index(time)
            .and_then(|index| rate.frame_start(index))
            .unwrap_or(time)
    }

    pub fn seek(&mut self, time: Micros) {
        if self.playing && self.settings.playback.seek_during_playback == SeekDuringPlayback::Pause
        {
            self.playing = false;
            self.silence();
        }
        self.playhead = Micros(time.0.max(0));
        if self.playing && self.shuttle == 1 {
            self.start_stream();
        } else if self.settings.playback.scrub_audio {
            self.queue_preview(PLAY_FRAMES);
        }
        self.reveal_playhead();
    }

    pub fn play(&mut self) {
        let end = self.cut_duration().0;
        if end <= 0 {
            self.playing = false;
            return;
        }
        if self.playhead.0 >= end {
            self.playhead = Micros(0);
        }
        self.playing = true;
        self.shuttle = 1;
        self.start_stream();
        self.preroll();
        self.reveal_playhead();
    }

    /// Stop on the frame being shown: the playhead lands on its start.
    pub fn pause(&mut self) {
        self.playing = false;
        self.shuttle = 0;
        self.silence();
        self.playhead = self.frame_floor(self.playhead);
    }

    /// The shuttle rate: 0 when stopped, 1 for real time, negative backward.
    #[must_use]
    pub fn shuttle_rate(&self) -> i32 {
        if self.playing { self.shuttle } else { 0 }
    }

    /// J, K or L: play backward or forward, faster each press, or stop.
    /// Any rate but real time forward plays the picture without sound.
    pub fn shuttle(&mut self, key: cutlass_editor::Shuttle) {
        let rate = cutlass_editor::shuttle_rate(self.shuttle_rate(), key);
        let end = self.cut_duration().0;
        match rate {
            0 => self.pause(),
            1 => self.play(),
            _ if end <= 0 || (rate < 0 && self.playhead.0 <= 0) => self.pause(),
            _ => {
                if rate > 0 && self.playhead.0 >= end {
                    self.playhead = Micros(0);
                }
                self.silence();
                self.playing = true;
                self.shuttle = rate;
                self.reveal_playhead();
            }
        }
    }

    /// The I and O marks.
    #[must_use]
    pub fn marks(&self) -> cutlass_editor::Marks {
        self.marks
    }

    /// Mark in at the playhead.
    pub fn mark_in(&mut self) {
        self.marks.set_in(self.playhead);
    }

    /// Mark out at the playhead.
    pub fn mark_out(&mut self) {
        self.marks.set_out(self.playhead);
    }

    pub fn clear_marks(&mut self) {
        self.marks.clear();
    }

    /// The span the marks give on the timeline as cut, when they give one.
    #[must_use]
    pub fn marked_span(&self) -> Option<(Micros, Micros)> {
        self.marks.span(self.cut_duration())
    }

    /// Open the clips playback reaches within [`PREROLL`] and start decoding
    /// them, so a cut does not open a file on the frame it lands.
    fn preroll(&self) {
        if !self.playing {
            return;
        }
        if let Some(session) = self.session.as_ref() {
            self.preview_cache.borrow_mut().preroll(
                session,
                self.preview_readers(),
                self.path.as_deref(),
                self.playhead,
                PREROLL,
            );
        }
    }

    /// Stop every sound: the stream and the scrub slice.
    fn silence(&mut self) {
        self.transport.silence();
    }

    /// Stream audio from the playhead. A host with no stream clock queues
    /// one slice per tick instead.
    fn start_stream(&mut self) {
        let end = self.cut_duration();
        let gain_db = self.play_gain_db();
        let Some(session) = self.session.as_ref() else {
            self.transport.silence();
            return;
        };
        self.transport.start(
            Program {
                draft: session.draft(),
                revision: session.revision(),
                root: self.path.as_deref(),
                readers: &self.readers,
                gain_db,
            },
            self.playhead,
            end,
        );
    }

    /// The gain, in dB, playback plays the project's loudness target at:
    /// 0 with none, else the last whole-mix measurement, a new one started
    /// off the main thread when the draft changed since.
    fn play_gain_db(&mut self) -> f64 {
        let mut play_gain = std::mem::take(&mut self.play_gain);
        let gain = match self.session.as_ref() {
            Some(session) => play_gain.gain(
                session.revision(),
                session.draft().mastering.loudness.is_some(),
                || {
                    Some(loudness::Measure {
                        revision: session.revision(),
                        draft: session.draft().clone(),
                        range: TimeRange::new(0, self.cut_duration().0),
                        readers: self.readers.clone(),
                        root: self.path.clone(),
                    })
                },
            ),
            None => 0.0,
        };
        self.play_gain = play_gain;
        gain
    }

    pub fn toggle_play(&mut self) {
        if self.playing {
            self.pause();
        } else {
            self.play();
        }
    }

    /// Move to another frame. A positive count goes forward.
    pub fn step_frame(&mut self, frames: i64) -> Result<(), ShellError> {
        let rate = self.project_rate();
        let index = rate.frame_index(self.playhead).unwrap_or(0);
        let next = index.saturating_add(frames).max(0);
        let time = rate.frame_start(next).ok_or(ShellError::Zoom)?;
        let end = self.cut_duration().0.max(0);
        self.seek(Micros(time.0.min(end)));
        Ok(())
    }

    pub fn scrub(&mut self, time: Micros) -> Result<Picture, ShellError> {
        self.seek(time);
        self.preview_bytes()
    }

    /// Move the level meter on by `elapsed`. It reads what the device plays
    /// while playing with sound, and falls to rest otherwise.
    pub fn update_meter(&mut self, elapsed: i64) {
        let peak = if self.playing && self.shuttle == 1 {
            self.transport.heard_peak()
        } else {
            None
        };
        self.meter.update(peak, elapsed);
    }

    /// The left and right channels of the level meter.
    #[must_use]
    pub fn meter(&self) -> [cutlass_playback::ChannelReading; 2] {
        self.meter.reading()
    }

    /// The meter is at rest, so it needs no more frames.
    #[must_use]
    pub fn meter_resting(&self) -> bool {
        self.meter.is_resting()
    }

    /// Move the playhead while playing, by `elapsed`. With a stream clock it
    /// is also pulled toward the heard audio, so the picture stays with the
    /// sound without taking on the device's uneven steps.
    pub fn advance(&mut self, elapsed: i64) {
        if !self.playing || elapsed <= 0 {
            return;
        }
        let end = self.cut_duration();
        if self.shuttle != 1 {
            // The shuttle moves the picture alone, and stops at either end.
            let moved = self
                .playhead
                .0
                .saturating_add(elapsed.saturating_mul(i64::from(self.shuttle)));
            self.playhead = Micros(moved.clamp(0, end.0.max(0)));
            if moved <= 0 || moved >= end.0 {
                self.pause();
            }
            self.reveal_playhead();
            return;
        }
        let gain_db = self.play_gain_db();
        let Some(session) = self.session.as_ref() else {
            self.playing = false;
            self.silence();
            return;
        };
        let ticked = self.transport.tick(
            Program {
                draft: session.draft(),
                revision: session.revision(),
                root: self.path.as_deref(),
                readers: &self.readers,
                gain_db,
            },
            self.playhead,
            elapsed,
            end,
            self.settings.playback.loop_playback,
        );
        self.playhead = ticked.playhead;
        self.playing = ticked.playing;
        if end.0 <= 0 {
            return;
        }
        self.preroll();
        self.reveal_playhead();
    }

    #[cfg(test)]
    pub(crate) fn set_readers(&mut self, readers: ReaderFactory) {
        self.transport.forget_mixer();
        self.readers = readers;
        self.sync_proxies();
        self.preview_cache.borrow_mut().clear();
        self.transport.forget_files();
    }

    fn queue_preview(&mut self, frames: u32) {
        let gain_db = self.play_gain_db();
        let Some(session) = self.session.as_ref() else {
            self.transport.silence();
            return;
        };
        self.transport.queue(
            Program {
                draft: session.draft(),
                revision: session.revision(),
                root: self.path.as_deref(),
                readers: &self.readers,
                gain_db,
            },
            self.playhead,
            frames,
        );
    }

    /// Draw preview on `state`'s device from now on.
    pub fn attach_gpu(&mut self, state: &eframe::egui_wgpu::RenderState) {
        self.gpu = Some(crate::gpu::Preview::new(state));
    }

    /// The preview as a GPU texture and its size, or `None` before
    /// [`Self::attach_gpu`]. A frame already on the canvas is not drawn again.
    pub fn preview_texture(&mut self) -> Result<Option<(egui::TextureId, [u32; 2])>, ShellError> {
        let time = self.sample_time().0;
        let main = self.session.as_ref().ok_or(ShellError::NoProject)?;
        // A render standing for this stretch plays in its place; else
        // pre-processed clips play their files.
        let key = self.render_key_if_any();
        let render = key.and_then(|key| self.renders.at(key, Micros(time)));
        let precompiled = render
            .is_none()
            .then(|| self.precompiled_session())
            .flatten();
        let (session, preview_cache, revision) = match (render, &precompiled) {
            (Some(render), _) => (&render.session, &self.renders.cache, None),
            (None, Some(copy)) => (&**copy, &self.precompiled.cache, Some(main.revision())),
            (None, None) => (main, &self.preview_cache, Some(main.revision())),
        };
        // Inside a compound clip, the camera above sees its clips.
        let lent = render
            .is_none()
            .then(|| self.lent_session(session, Micros(time)))
            .flatten();
        let (session, preview_cache) = match &lent {
            Some(copy) => (&**copy, &self.lent.cache),
            None => (session, preview_cache),
        };
        let readers = self.proxies.preview(&self.readers);
        let Some(gpu) = self.gpu.as_mut() else {
            return Ok(None);
        };
        let key = crate::gpu::Drawn {
            draft: session.draft().id.to_string(),
            revision: session.revision(),
            time,
            quality: self.settings.playback.preview_quality,
        };
        if let Some(shown) = gpu.shown(&key) {
            self.shown_revision.set(revision);
            return Ok(Some(shown));
        }
        let mut device = SoftwareDevice::new();
        let mut cache = preview_cache.borrow_mut();
        cache.set_patient(false);
        let layers = cache
            .layers(
                session,
                &mut device,
                Micros(time),
                readers,
                self.path.as_deref(),
                &*self.face,
            )
            .map_err(|error| ShellError::Eval(error.to_string()))?;
        let stale = cache.take_stale();
        drop(cache);
        // A seek keeps the whole frame that was on the canvas until every
        // clip has the asked picture, so no clip shows a picture from
        // another time on the way. Playing and dragging show it moving.
        if stale
            && !self.playing
            && !self.scrubbing
            && let Some(held) = gpu.current()
        {
            self.preview_stale = true;
            return Ok(Some(held));
        }
        let shown = gpu
            .show(layers, key)
            .map_err(|error| ShellError::Eval(error.to_string()))?;
        self.shown_revision.set(revision);
        if stale {
            gpu.forget();
        }
        self.preview_stale = stale;
        Ok(Some(shown))
    }

    /// The revision of the open draft the picture last put on the canvas
    /// was drawn from, so marks drawn over it can match it. `None` before
    /// the first picture and while a render plays in the draft's place.
    #[must_use]
    pub fn shown_revision(&self) -> Option<u64> {
        self.shown_revision.get()
    }

    /// Log the preview's error once when it starts or changes, and once
    /// when the preview draws again. The window calls this every repaint.
    pub fn note_preview(&mut self, error: Option<&ShellError>) {
        match error {
            None => {
                if let Some(last) = self.preview_error.take() {
                    cutlass_logger::info!("preview draws again after: {last}");
                }
            }
            Some(error) => {
                let text = error.to_string();
                if self.preview_error.as_deref() != Some(text.as_str()) {
                    cutlass_logger::warn!("preview at {} us: {text}", self.sample_time().0);
                    self.preview_error = Some(text);
                }
            }
        }
    }

    /// Whether the playhead is being dragged. While it is, the preview shows
    /// pictures on the way to the asked time instead of holding the frame.
    pub fn set_scrubbing(&mut self, scrubbing: bool) {
        self.scrubbing = scrubbing;
    }

    /// The preview shows an earlier picture while the one asked for
    /// decodes. The window draws again until this is false.
    #[must_use]
    pub fn preview_pending(&self) -> bool {
        self.preview_stale
    }

    pub fn preview_bytes(&self) -> Result<Picture, ShellError> {
        let main = self.session.as_ref().ok_or(ShellError::NoProject)?;
        let time = self.sample_time();
        let render = self.rendered_at(time);
        let precompiled = render
            .is_none()
            .then(|| self.precompiled_session())
            .flatten();
        let (session, cache, revision) = match (render, &precompiled) {
            (Some(render), _) => (&render.session, &self.renders.cache, None),
            (None, Some(copy)) => (&**copy, &self.precompiled.cache, Some(main.revision())),
            (None, None) => (main, &self.preview_cache, Some(main.revision())),
        };
        let lent = render
            .is_none()
            .then(|| self.lent_session(session, time))
            .flatten();
        let (session, cache) = match &lent {
            Some(copy) => (&**copy, &self.lent.cache),
            None => (session, cache),
        };
        let mut device = SoftwareDevice::new();
        let root = self.path.clone();
        let mut cache = cache.borrow_mut();
        cache.set_patient(true);
        let picture = cache
            .frame(
                session,
                &mut device,
                time,
                self.preview_readers(),
                root.as_deref(),
                &*self.face,
            )
            .map_err(|error| ShellError::Eval(error.to_string()))?;
        self.shown_revision.set(revision);
        Ok(Picture {
            width: picture.width,
            height: picture.height,
            rgba: picture.rgba,
        })
    }

    /// An edit is there to undo.
    pub fn can_undo(&self) -> bool {
        self.session.as_ref().is_some_and(Session::can_undo)
    }

    /// An undone edit is there to redo.
    pub fn can_redo(&self) -> bool {
        self.session.as_ref().is_some_and(Session::can_redo)
    }

    pub fn undo(&mut self) -> Result<(), ShellError> {
        let before = self.cover().cloned();
        let session = self.session.as_mut().ok_or(ShellError::NoProject)?;
        match session.undo() {
            Ok(revision) => {
                cutlass_logger::info!("undo: revision {revision}");
                self.follow_cover(before);
                Ok(())
            }
            Err(error) => {
                let error = ShellError::Edit(error);
                cutlass_logger::warn!("undo refused: {error}");
                Err(error)
            }
        }
    }

    /// Put the project back to `earlier`, a draft it held before, as one
    /// undo step: an undo brings back what it replaced. Refused when the
    /// project is no longer at `revision`, or a drag is open.
    pub fn restore(&mut self, revision: u64, earlier: Draft) -> Result<(), ShellError> {
        let before = self.cover().cloned();
        let session = self.session.as_mut().ok_or(ShellError::NoProject)?;
        match session.restore(revision, earlier) {
            Ok(revision) => {
                cutlass_logger::info!("restore: revision {revision}");
                self.lanes_cache.replace(None);
                self.bars_cache.replace(None);
                self.follow_cover(before);
                Ok(())
            }
            Err(error) => {
                let error = ShellError::Edit(error);
                cutlass_logger::warn!("restore refused: {error}");
                Err(error)
            }
        }
    }

    pub fn redo(&mut self) -> Result<(), ShellError> {
        let before = self.cover().cloned();
        let session = self.session.as_mut().ok_or(ShellError::NoProject)?;
        match session.redo() {
            Ok(revision) => {
                cutlass_logger::info!("redo: revision {revision}");
                self.follow_cover(before);
                Ok(())
            }
            Err(error) => {
                let error = ShellError::Edit(error);
                cutlass_logger::warn!("redo refused: {error}");
                Err(error)
            }
        }
    }

    /// Pick the timeline's tool: the split blade, or select, which also
    /// ends the marker and beat modes.
    pub fn pick_tool(&mut self, blade: bool) {
        if blade {
            if !self.blade() {
                self.toggle_blade();
            }
        } else {
            self.clear_blade();
            self.clear_beat();
        }
    }

    pub fn run_shortcut(&mut self, keys: &str) -> Result<(), ShellError> {
        let action = self.settings.action_for(keys).map(str::to_owned);
        match action {
            Some(action) => self.run_action(&action),
            None => Err(ShellError::Unavailable(format!("{keys} is not available"))),
        }
    }

    /// Run the shortcut action named `action`, as its keys or its menu
    /// item do.
    pub fn run_action(&mut self, action: &str) -> Result<(), ShellError> {
        match Some(action) {
            Some("undo") => self.undo(),
            Some("redo" | "redo_y") => self.redo(),
            Some("select_tool") => {
                self.pick_tool(false);
                Ok(())
            }
            Some("blade_tool") => {
                self.pick_tool(true);
                Ok(())
            }
            Some("play") => {
                self.toggle_play();
                Ok(())
            }
            Some("frame_back") => self.step_frame(-1),
            Some("frame_forward") => self.step_frame(1),
            Some("delete") => self.delete_target(),
            Some("split") => self.split_playhead(),
            Some("copy") => self.copy_selected(),
            Some("cut") => self.cut_selected(),
            Some("paste") => self.paste(),
            // One key for both: it gives the sound back once it is off.
            Some("extract_audio") if self.recover_audio_enabled() => self.recover_audio(),
            Some("extract_audio") => self.extract_audio(),
            Some("select_all") => self.select_all(),
            Some("delete_left") => self.delete_side(TrimEdge::Start),
            Some("delete_right") => self.delete_side(TrimEdge::End),
            Some("ripple_delete") => self.ripple_delete(),
            Some("deactivate") => self.toggle_active(),
            Some("compound") => self.create_compound(),
            Some("group") => self.group_selected(),
            Some("ungroup") => self.ungroup_selected(),
            Some("copy_attributes") => self.copy_attributes(),
            Some("paste_attributes") => self.paste_attributes(),
            Some("speed_curves") => {
                self.toggle_speed_curves();
                Ok(())
            }
            Some("shuttle_back") => {
                self.shuttle(cutlass_editor::Shuttle::Back);
                Ok(())
            }
            Some("shuttle_stop") => {
                self.shuttle(cutlass_editor::Shuttle::Stop);
                Ok(())
            }
            Some("shuttle_forward") => {
                self.shuttle(cutlass_editor::Shuttle::Forward);
                Ok(())
            }
            Some("mark_in") => {
                self.mark_in();
                Ok(())
            }
            Some("mark_out") => {
                self.mark_out();
                Ok(())
            }
            Some("clear_marks") => {
                self.clear_marks();
                Ok(())
            }
            _ => Err(ShellError::Unavailable(format!(
                "{action} is not available"
            ))),
        }
    }

    /// Bind `keys` to `action` and save. Another action that held the
    /// keys loses them; its name comes back.
    pub fn set_shortcut(&mut self, action: &str, keys: &str) -> Option<String> {
        let displaced = self.settings.bind(action, keys);
        self.save_settings();
        displaced
    }

    /// Change the settings and save them.
    pub fn update_settings(&mut self, change: impl FnOnce(&mut Settings)) {
        let before = self.settings.clone();
        change(&mut self.settings);
        if self.settings != before {
            cutlass_logger::info!(
                "settings changed: {}",
                changed_settings(&before, &self.settings).join(", ")
            );
            self.save_settings();
        }
    }

    pub fn toggle_attribute(&mut self, track_id: TrackId, bit: i32) -> Result<(), ShellError> {
        let on = !self.attribute_on(&track_id, bit);
        self.apply(Request::SetTrackAttribute { track_id, bit, on })
    }

    /// Add an empty track of `kind`. The shared rules place it: a video
    /// overlay above the main track, audio under it, the rest above video.
    pub fn add_track(&mut self, kind: TrackType) -> Result<TrackId, ShellError> {
        let taken = |shell: &Self, id: &TrackId| {
            shell
                .draft()
                .is_some_and(|draft| draft.tracks.iter().any(|track| &track.id == id))
        };
        let mut track_id = TrackId::new(self.fresh("track"));
        while taken(self, &track_id) {
            track_id = TrackId::new(self.fresh("track"));
        }
        self.apply(Request::InsertTrack {
            track_id: track_id.clone(),
            kind,
        })?;
        Ok(track_id)
    }

    /// Take a track and its clips off the timeline, as one undo step.
    pub fn remove_track(&mut self, track_id: &TrackId) -> Result<(), ShellError> {
        self.apply(Request::RemoveTrack {
            track_id: track_id.clone(),
        })
    }

    /// Name a track. A blank name goes back to the name its kind gives it.
    /// The same name again changes nothing.
    pub fn rename_track(&mut self, track_id: &TrackId, name: &str) -> Result<(), ShellError> {
        let current = self
            .draft()
            .and_then(|draft| draft.tracks.iter().find(|track| &track.id == track_id))
            .map(|track| (track.name.clone(), track.is_default_name));
        let name = name.trim();
        if current.is_some_and(|(old, default)| old == name && default == name.is_empty()) {
            return Ok(());
        }
        self.apply(Request::RenameTrack {
            track_id: track_id.clone(),
            name: name.to_owned(),
        })
    }

    pub fn drag_segment(
        &mut self,
        segment_id: SegmentId,
        x: f64,
        y: f64,
    ) -> Result<(), ShellError> {
        self.drag_over(segment_id, x, Over::Y(y))
    }

    /// Drop a body drag in the gap above row `boundary`, or past the last
    /// row. A clip whose kind may sit there opens a lane there, in the same
    /// undo step; otherwise it lands on the nearest row.
    pub fn drag_segment_between(
        &mut self,
        segment_id: SegmentId,
        x: f64,
        boundary: usize,
    ) -> Result<(), ShellError> {
        self.drag_over(segment_id, x, Over::Between(boundary))
    }

    fn drag_over(&mut self, segment_id: SegmentId, x: f64, over: Over) -> Result<(), ShellError> {
        let new_track = TrackId::new(self.fresh("track"));
        let moves = self.plan_move(segment_id, x, over, new_track)?;
        self.pending_moves.clear();
        let requests = move_requests(self.session_draft()?, &moves);
        if requests.is_empty() {
            return Ok(());
        }
        for plan in &moves {
            self.refuse_locked(&plan.segment_id)?;
        }
        self.apply_requests(&requests)?;
        self.reveal_playhead();
        Ok(())
    }

    /// Remember which edge a clip drag started on. A body drag clears a trim preview.
    ///
    /// `press` is the pointer where the drag began, in points.
    /// `grab` is where the pointer took hold, from the clip's top-left for a
    /// body drag or from the edge for a trim, so the clip keeps that offset
    /// instead of jumping to the pointer.
    pub fn begin_clip_drag(
        &mut self,
        id: SegmentId,
        edge: Option<TrimEdge>,
        press: (f32, f32),
        grab: (f32, f32),
    ) {
        self.pending_trim = None;
        self.pending_moves.clear();
        self.escaped_drag = None;
        if edge.is_some() {
            self.select(Some(id.clone()));
        }
        self.clip_drag = Some(ClipDrag {
            id,
            edge,
            press_x: press.0,
            press_y: press.1,
            grab_x: grab.0,
            grab_y: grab.1,
        });
    }

    /// Where the pointer holds the clip being dragged, from its top-left (or
    /// the trimmed edge), in points. Zero for a clip that is not dragged.
    #[must_use]
    pub fn clip_grab(&self, id: &SegmentId) -> (f32, f32) {
        self.clip_drag
            .as_ref()
            .filter(|drag| &drag.id == id)
            .map_or((0.0, 0.0), |drag| (drag.grab_x, drag.grab_y))
    }

    /// Where the pointer pressed for the drag of clip `id`, in points.
    #[must_use]
    pub fn clip_press(&self, id: &SegmentId) -> Option<(f32, f32)> {
        self.clip_drag
            .as_ref()
            .filter(|drag| &drag.id == id)
            .map(|drag| (drag.press_x, drag.press_y))
    }

    /// A body drag that stayed on the press is a click, not a move.
    #[must_use]
    pub fn clip_drag_moved(&self, x: f32, y: f32) -> bool {
        let Some(drag) = &self.clip_drag else {
            return false;
        };
        let dx = f64::from(x - drag.press_x);
        let dy = f64::from(y - drag.press_y);
        dx * dx + dy * dy >= 16.0
    }

    /// The edge this clip's current drag is trimming.
    #[must_use]
    pub fn clip_edge(&self, id: &SegmentId) -> Option<TrimEdge> {
        self.clip_drag
            .as_ref()
            .filter(|drag| &drag.id == id)
            .and_then(|drag| drag.edge)
    }

    /// Follow the pointer without writing the draft. The next paint uses this edge.
    pub fn preview_edge(&mut self, segment_id: SegmentId, edge: TrimEdge, x: f64) {
        self.pending_moves.clear();
        if self.drag_escaped(&segment_id) {
            return;
        }
        match self.plan_trim(segment_id, edge, x) {
            Ok(plan) => {
                // A start edge follows the pointer and the clip's end stays,
                // with everything after it. On a packed row the clips before
                // it slide by the same amount to stay attached; the row packs
                // from zero again when the drag lets go. An end edge shows
                // the row where the edit will put it.
                let spans = if plan.edge == TrimEdge::Start {
                    self.start_trim_spans(&plan.segment_id, plan.time)
                } else {
                    self.trim_spans(&plan.request())
                };
                self.pending_trim = Some(PendingTrim {
                    id: plan.segment_id,
                    edge: plan.edge,
                    time: plan.time,
                    snapped: plan.snapped,
                    spans,
                });
            }
            Err(_) => self.pending_trim = None,
        }
    }

    /// Where every clip would be once `request` lands, for the ones it
    /// moves or resizes: the edit runs on a copy of the draft, so packing
    /// and linkage push the same clips the real edit will.
    fn trim_spans(
        &self,
        request: &Request,
    ) -> std::collections::HashMap<SegmentId, (Micros, Micros)> {
        let Some(session) = self.session.as_ref() else {
            return std::collections::HashMap::new();
        };
        let draft = session.draft();
        let mut copy = Session::open(draft.clone());
        copy.set_linkage(session.linkage());
        if copy.apply(0, std::slice::from_ref(request)).is_err() {
            return std::collections::HashMap::new();
        }
        let before: std::collections::HashMap<&SegmentId, (Micros, Micros)> = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .map(|segment| (&segment.id, (segment.target.start, segment.target.duration)))
            .collect();
        copy.draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .filter_map(|segment| {
                let span = (segment.target.start, segment.target.duration);
                (before.get(&segment.id) != Some(&span)).then(|| (segment.id.clone(), span))
            })
            .collect()
    }

    /// A held start drag: the clip from `time` to its end, and on a packed
    /// row each clip before it moved by as much as its start did.
    fn start_trim_spans(
        &self,
        id: &SegmentId,
        time: Micros,
    ) -> std::collections::HashMap<SegmentId, (Micros, Micros)> {
        let mut spans = std::collections::HashMap::new();
        let Some(draft) = self.draft() else {
            return spans;
        };
        let Some(track) = draft
            .tracks
            .iter()
            .find(|track| track.segments.iter().any(|segment| &segment.id == id))
        else {
            return spans;
        };
        let Some(segment) = track.segments.iter().find(|segment| &segment.id == id) else {
            return spans;
        };
        let end = segment.target.end().0;
        let time = time.0.min(end.saturating_sub(1));
        spans.insert(id.clone(), (Micros(time), Micros(end - time)));
        let packed = draft.config.maintrack_adsorb
            && track.is_main()
            && !track.attribute.contains(TrackAttribute::LOCK);
        if packed {
            let shift = time - segment.target.start.0;
            for before in track
                .segments
                .iter()
                .filter(|other| other.target.start.0 < segment.target.start.0)
            {
                spans.insert(
                    before.id.clone(),
                    (
                        Micros(before.target.start.0.saturating_add(shift)),
                        before.target.duration,
                    ),
                );
            }
        }
        spans
    }

    /// Where a clip shows while an edge is dragged, when the trim moves or
    /// resizes it, as (start, duration).
    #[must_use]
    pub fn trim_preview(&self, id: &SegmentId) -> Option<(Micros, Micros)> {
        self.pending_trim
            .as_ref()
            .and_then(|pending| pending.spans.get(id).copied())
    }

    /// The preview edge for this clip, as a timeline time.
    #[must_use]
    pub fn preview_span(&self, id: &SegmentId) -> Option<(TrimEdge, Micros)> {
        self.pending_trim
            .as_ref()
            .filter(|pending| &pending.id == id)
            .map(|pending| (pending.edge, pending.time))
    }

    /// Follow a body drag without writing the draft. The next paint uses this span.
    ///
    /// When the dragged clip is one of several selected clips, each selected
    /// clip keeps its gap and follows by the same amount.
    pub fn preview_move(&mut self, segment_id: SegmentId, x: f64, y: f64) {
        self.preview_over(segment_id, x, Over::Y(y));
    }

    /// Follow a body drag held in the gap above row `boundary`.
    pub fn preview_move_between(&mut self, segment_id: SegmentId, x: f64, boundary: usize) {
        self.preview_over(segment_id, x, Over::Between(boundary));
    }

    fn preview_over(&mut self, segment_id: SegmentId, x: f64, over: Over) {
        self.pending_trim = None;
        if self.drag_escaped(&segment_id) {
            self.pending_moves.clear();
            return;
        }
        // The preview's new lane is not on the draft, so its id is only a name.
        let new_track = TrackId::new("new-lane");
        self.pending_moves = self
            .plan_move(segment_id, x, over, new_track)
            .unwrap_or_default();
    }

    /// The lane a held body drag would open: the row it opens above (the row
    /// count is under the last) and its kind.
    #[must_use]
    pub fn new_lane_preview(&self) -> Option<(usize, TrackType)> {
        let lane = self.pending_moves.first()?.new_lane.as_ref()?;
        Some((self.row_above_track(lane.index), lane.kind.clone()))
    }

    /// The dragged clip's copy. A group drag still reports that clip here.
    #[must_use]
    pub fn move_preview(&self) -> Option<MovePreview> {
        self.pending_moves
            .first()
            .map(|pending| self.move_preview_of(pending))
    }

    /// Every copy following the pointer, including the dragged clip.
    #[must_use]
    pub fn move_previews(&self) -> Vec<MovePreview> {
        self.pending_moves
            .iter()
            .map(|pending| self.move_preview_of(pending))
            .collect()
    }

    fn move_preview_of(&self, pending: &ClipMove) -> MovePreview {
        let name = self
            .draft()
            .and_then(|draft| {
                locate(draft, &pending.segment_id).map(|(segment, _)| clip_name(draft, segment))
            })
            .unwrap_or_else(|| pending.segment_id.as_str().to_owned());
        MovePreview {
            id: pending.segment_id.clone(),
            name,
            start: pending.start,
            duration: pending.duration,
            track_id: pending.track_id.clone(),
        }
    }

    /// The original clip is one of the clips being dragged.
    #[must_use]
    pub fn moving(&self, id: &SegmentId) -> bool {
        self.pending_moves
            .iter()
            .any(|pending| &pending.segment_id == id)
    }

    /// A snap target the trim or move preview is holding.
    #[must_use]
    pub fn snap_line(&self) -> Option<Micros> {
        if let Some(pending) = &self.pending_trim
            && pending.snapped
        {
            return Some(pending.time);
        }
        self.pending_moves
            .first()
            .and_then(|pending| pending.snap_line)
    }

    pub fn cancel_clip_drag(&mut self) {
        self.clip_drag = None;
        self.pending_trim = None;
        self.pending_moves.clear();
    }

    /// A clip drag is held.
    #[must_use]
    pub fn clip_dragging(&self) -> bool {
        self.clip_drag.is_some()
    }

    /// Escape during a drag: the clip goes back and the release that follows
    /// does nothing. The draft is not written, except to put back the media
    /// a slip moved.
    pub fn escape_clip_drag(&mut self) {
        if let Err(error) = self.escape_slip() {
            cutlass_logger::warn!("the slip could not go back: {error}");
        }
        self.escaped_drag = self.clip_drag.take().map(|drag| drag.id);
        self.pending_trim = None;
        self.pending_moves.clear();
    }

    /// Escape called off this clip's drag, which has not been let go yet.
    #[must_use]
    pub fn drag_escaped(&self, id: &SegmentId) -> bool {
        self.escaped_drag.as_ref() == Some(id)
    }

    /// Finish the drag that `begin_clip_drag` started. An edge trims. The body moves.
    pub fn finish_clip_drag(
        &mut self,
        segment_id: SegmentId,
        x: f64,
        y: f64,
    ) -> Result<(), ShellError> {
        self.finish_over(segment_id, x, Over::Y(y))
    }

    /// Finish a drag released in the gap above row `boundary`. An edge still trims.
    pub fn finish_clip_drag_between(
        &mut self,
        segment_id: SegmentId,
        x: f64,
        boundary: usize,
    ) -> Result<(), ShellError> {
        self.finish_over(segment_id, x, Over::Between(boundary))
    }

    fn finish_over(&mut self, segment_id: SegmentId, x: f64, over: Over) -> Result<(), ShellError> {
        if self.escaped_drag.take().is_some_and(|id| id == segment_id) {
            self.clip_drag = None;
            self.pending_trim = None;
            self.pending_moves.clear();
            return Ok(());
        }
        let edge = self
            .clip_drag
            .take()
            .filter(|drag| drag.id == segment_id)
            .and_then(|drag| drag.edge);
        self.pending_trim = None;
        self.pending_moves.clear();
        match edge {
            Some(edge) => self.trim_edge(segment_id, edge, x),
            None => self.drag_over(segment_id, x, over),
        }
    }

    /// Move one edge. `x` is pixels from the left of the lanes.
    ///
    /// The source follows the timeline through the segment speed. The edge
    /// stops at the media and at the next clip. An edge that does not move
    /// does not push an undo step.
    pub fn trim_edge(
        &mut self,
        segment_id: SegmentId,
        edge: TrimEdge,
        x: f64,
    ) -> Result<(), ShellError> {
        let plan = self.plan_trim(segment_id, edge, x)?;
        self.pending_trim = None;
        self.pending_moves.clear();
        let unchanged = self
            .draft()
            .is_some_and(|draft| trim_is_current(draft, &plan));
        if unchanged {
            return Ok(());
        }
        self.apply(plan.request())?;
        self.reveal_playhead();
        Ok(())
    }

    fn plan_trim(
        &self,
        segment_id: SegmentId,
        edge: TrimEdge,
        x: f64,
    ) -> Result<TrimPlan, ShellError> {
        self.refuse_locked(&segment_id)?;
        let x = self.time_zero_x(x);
        let gesture = TrimGesture {
            segment_id,
            edge,
            pointer: Pointer { x, y: 0.0 },
            scale: self.scale(),
            playhead: self.playhead,
            snap_threshold: self.snap_threshold(),
        };
        let draft = self.session_draft()?;
        trim_gesture(draft, &gesture).map_err(|error| match error {
            GestureError::UnknownSegment => {
                ShellError::Unavailable("the clip is not on the timeline".to_owned())
            }
            GestureError::BadScale | GestureError::EmptyDuration => {
                ShellError::Unavailable("the drag could not be read".to_owned())
            }
        })
    }

    /// The body drag lands on the pointer time, pulled to a snap within twelve
    /// pixels. Selected clips travel with the dragged one, which comes first.
    /// A clip with no room on the lane under the pointer or the one above opens
    /// a lane of its kind named `new_track`. The draft is not written here.
    fn plan_move(
        &self,
        segment_id: SegmentId,
        x: f64,
        over: Over,
        new_track: TrackId,
    ) -> Result<Vec<ClipMove>, ShellError> {
        self.refuse_locked(&segment_id)?;
        let y = match over {
            Over::Y(y) => y,
            Over::Between(_) => 0.0,
        };
        let gesture = MoveGesture {
            segment_id: segment_id.clone(),
            pointer: Pointer {
                x: self.time_zero_x(x),
                y,
            },
            scale: self.scale(),
            playhead: self.playhead,
            snap_threshold: self.snap_threshold(),
        };
        let draft = self.session_draft()?;
        let plan = match over {
            Over::Y(_) => plan_move(draft, &gesture, &self.selection),
            Over::Between(boundary) => {
                plan_move_between(draft, &gesture, boundary, &self.selection)
            }
        };
        match plan {
            Ok(MovePlan::Miss) => Err(ShellError::Unavailable(
                "the drag missed the lanes".to_owned(),
            )),
            Ok(plan) => Ok(plan.into_moves(&segment_id, new_track)),
            Err(GestureError::UnknownSegment) => Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            )),
            Err(_) => Err(ShellError::Unavailable(
                "the drag could not be read".to_owned(),
            )),
        }
    }

    /// Where library card `material_id` would land dropped at `x`, `y`,
    /// on the drop rules [`Self::drop_library`] uses, so the lanes can mark
    /// the spot it really goes to, not just the row under the pointer. `gap`
    /// is the view row the pointer is in the gap above, if any: a card whose
    /// kind may sit there opens its own lane there. `None` when it would miss
    /// or the card is unknown.
    #[must_use]
    pub fn library_landing(
        &self,
        material_id: &str,
        x: f64,
        y: f64,
        gap: Option<usize>,
    ) -> Option<LibraryLanding> {
        let draft = self.draft()?;
        let pointer = Pointer {
            x: self.time_zero_x(x),
            y,
        };
        if material_id.starts_with(cutlass_editor::TRANSITION_CARD_PREFIX) {
            let main = draft.tracks.iter().find(|track| track.is_main())?;
            return Some(LibraryLanding::Row {
                track_id: main.id.clone(),
                start: Micros(0),
                duration: Micros(0),
            });
        }
        let (kind, duration) = self.library_kind(material_id)?;
        let gesture = DropGesture {
            kind: kind.clone(),
            duration,
            pointer,
            scale: self.scale(),
            playhead: self.playhead,
            snap_threshold: self.snap_threshold(),
        };
        let outcome = drop_gesture(draft, &gesture).ok()?;
        if let Some(boundary) = gap
            && self.gap_lane_index(&kind, boundary).is_some()
        {
            let start = match &outcome {
                DropOutcome::Place { start, .. } | DropOutcome::NewLane { start, .. } => *start,
                DropOutcome::Miss => return None,
            };
            return Some(LibraryLanding::NewLane {
                row: boundary,
                kind,
                start,
                duration,
            });
        }
        if material_id.starts_with(cutlass_editor::EFFECT_CARD_PREFIX) {
            let on_clip = hit_test(draft, self.scale(), pointer)
                .ok()
                .flatten()
                .and_then(|hit| hit.segment_id)
                .and_then(|clip| {
                    let (start, duration) = effect_target(draft, &clip)?;
                    Some((clip, start, duration))
                });
            if let Some((clip, start, duration)) = on_clip {
                return Some(match effect_row_for(draft, &clip) {
                    Some(track_id) => LibraryLanding::Row {
                        track_id,
                        start,
                        duration,
                    },
                    None => self.new_lane_landing(TrackType::Effect, start, duration),
                });
            }
        }
        match outcome {
            DropOutcome::Miss => None,
            DropOutcome::Place { track_id, start } => Some(LibraryLanding::Row {
                track_id,
                start,
                duration,
            }),
            DropOutcome::NewLane { kind, start } => {
                Some(self.new_lane_landing(kind, start, duration))
            }
        }
    }

    /// The lane kind and length a library card (not a transition) places.
    fn library_kind(&self, material_id: &str) -> Option<(TrackType, Micros)> {
        Some(
            if material_id.starts_with(cutlass_editor::EFFECT_CARD_PREFIX) {
                (TrackType::Effect, EFFECT_LENGTH)
            } else if material_id.starts_with(cutlass_editor::TITLE_CARD_PREFIX) {
                (TrackType::Text, TITLE_LENGTH)
            } else if material_id.starts_with(cutlass_editor::TEMPLATE_CARD_PREFIX) {
                (TrackType::Video, template::card_length(material_id)?)
            } else if material_id == cutlass_editor::ADJUSTMENT_CARD {
                (TrackType::Adjust, EFFECT_LENGTH)
            } else if material_id.starts_with(cutlass_editor::FILTER_CARD_PREFIX) {
                (TrackType::Filter, EFFECT_LENGTH)
            } else if let Some(preset) = cutlass_editor::camera_of_card(material_id) {
                (TrackType::Camera, preset.duration)
            } else if is_sticker_card(material_id) {
                let sticker = self.shelf_sticker(material_id).ok()?;
                (TrackType::Sticker, sticker.length())
            } else if cutlass_editor::shape_of_card(material_id).is_some() {
                (TrackType::Sticker, STICKER_LENGTH)
            } else {
                material_span(self.draft()?, material_id)?
            },
        )
    }

    /// The track index a lane of `kind` opened in the gap above view row
    /// `boundary` takes, when that kind may sit there.
    fn gap_lane_index(&self, kind: &TrackType, boundary: usize) -> Option<usize> {
        let draft = self.draft()?;
        let rows = self.lanes();
        let index_of = |row: &LaneView| {
            draft
                .tracks
                .iter()
                .position(|track| track.id == row.track_id)
        };
        let index = match rows.get(boundary) {
            Some(row) => index_of(row)?,
            None => rows
                .last()
                .and_then(index_of)
                .map_or(draft.tracks.len(), |at| at.saturating_add(1)),
        };
        cutlass_session::lane_fits(&draft.tracks, kind, index).then_some(index)
    }

    /// Drop library card `material_id` at `x`, `y`. In the gap above view row
    /// `gap`, a card whose kind may sit there opens its own lane there, in the
    /// same undo step; otherwise it lands by the card's own drop rules.
    pub fn drop_library(
        &mut self,
        material_id: &str,
        x: f64,
        y: f64,
        gap: Option<usize>,
    ) -> Result<(), ShellError> {
        let opened = gap.and_then(|boundary| {
            let (kind, _) = self.library_kind(material_id)?;
            let index = self.gap_lane_index(&kind, boundary)?;
            Some((kind, index))
        });
        if !material_id.starts_with(cutlass_editor::TRANSITION_CARD_PREFIX)
            && let Some((kind, index)) = opened
        {
            let Some(LibraryLanding::NewLane {
                start, duration, ..
            }) = self.library_landing(material_id, x, y, gap)
            else {
                return Err(ShellError::Unavailable(
                    "the drag missed the lanes".to_owned(),
                ));
            };
            let track_id = TrackId::new(self.fresh("track"));
            self.gap_lane = Some(Request::InsertTrackAt {
                track_id: track_id.clone(),
                kind,
                index,
            });
            let placed = self.place_library(material_id, track_id, start, duration);
            self.gap_lane = None;
            return placed;
        }
        if material_id.starts_with(cutlass_editor::TRANSITION_CARD_PREFIX) {
            // A taken cut asks first; the window shows the question.
            self.drop_transition(material_id, x, y).map(|_| ())
        } else if material_id.starts_with(cutlass_editor::TITLE_CARD_PREFIX) {
            self.drop_title(material_id, x, y)
        } else if material_id.starts_with(cutlass_editor::EFFECT_CARD_PREFIX) {
            self.drop_effect(material_id, x, y)
        } else if material_id == cutlass_editor::ADJUSTMENT_CARD {
            self.drop_adjustment(x, y)
        } else if material_id.starts_with(cutlass_editor::FILTER_CARD_PREFIX) {
            self.drop_filter(material_id, x, y)
        } else if material_id.starts_with(cutlass_editor::CAMERA_CARD_PREFIX) {
            self.drop_camera(material_id, x, y)
        } else if is_sticker_card(material_id) {
            self.drop_sticker(material_id, x, y)
        } else if material_id.starts_with(cutlass_editor::SHAPE_CARD_PREFIX) {
            self.drop_shape(material_id, x, y)
        } else if material_id.starts_with(cutlass_editor::TEMPLATE_CARD_PREFIX) {
            self.drop_template(material_id, x, y)
        } else {
            self.drop_medium(material_id, x, y)
        }
    }

    /// Place library card `material_id` on `track_id` at `start`.
    fn place_library(
        &mut self,
        material_id: &str,
        track_id: TrackId,
        start: Micros,
        duration: Micros,
    ) -> Result<(), ShellError> {
        if material_id.starts_with(cutlass_editor::TITLE_CARD_PREFIX) {
            self.place_title(material_id, track_id, start)
        } else if material_id.starts_with(cutlass_editor::EFFECT_CARD_PREFIX) {
            self.place_effect(material_id, track_id, start, EFFECT_LENGTH, None)
        } else if material_id == cutlass_editor::ADJUSTMENT_CARD {
            self.place_adjustment(track_id, start)
        } else if material_id.starts_with(cutlass_editor::FILTER_CARD_PREFIX) {
            self.place_filter(material_id, track_id, start)
        } else if material_id.starts_with(cutlass_editor::CAMERA_CARD_PREFIX) {
            self.place_camera(material_id, track_id, start)
        } else if is_sticker_card(material_id) {
            let sticker = self.shelf_sticker(material_id)?;
            self.place_sticker(&sticker, duration, Some(track_id), start)
        } else if material_id.starts_with(cutlass_editor::SHAPE_CARD_PREFIX) {
            self.place_shape(material_id, track_id, start)
        } else if let Some(folder) = material_id.strip_prefix(cutlass_editor::TEMPLATE_CARD_PREFIX)
        {
            self.place_template(Path::new(folder), track_id, start, None)
        } else {
            let first_clip = self
                .session_draft()?
                .tracks
                .iter()
                .all(|track| track.segments.is_empty());
            self.place_medium(material_id, track_id, start, duration, None, first_clip)
                .map(drop)
        }
    }

    /// A new lane of `kind` opens where the session puts one.
    fn new_lane_landing(&self, kind: TrackType, start: Micros, duration: Micros) -> LibraryLanding {
        let index = self.draft().map_or(0, |draft| {
            cutlass_session::new_lane_index(&draft.tracks, &kind)
        });
        LibraryLanding::NewLane {
            row: self.row_above_track(index),
            kind,
            start,
            duration,
        }
    }

    /// The view row a lane opened at track index `index` would sit above.
    fn row_above_track(&self, index: usize) -> usize {
        let Some(draft) = self.draft() else {
            return 0;
        };
        let rows = self.lanes();
        rows.iter()
            .position(|row| {
                draft
                    .tracks
                    .iter()
                    .position(|track| track.id == row.track_id)
                    .is_some_and(|at| at >= index)
            })
            .unwrap_or(rows.len())
    }

    /// Place one library material at the timeline point.
    ///
    /// `x` is pixels from time zero and `y` is pixels from the top lane, on
    /// the same scale as a segment drag. The material stays in the library.
    /// A lane of the material's type is added when the pointer lane and the
    /// upper lane of that type are taken. The source range is the whole
    /// material. One undo removes the segment and a lane this drop added.
    /// The first segment on an empty cut fits that cut to three quarters of
    /// the lane. Another segment keeps the scale.
    pub fn drop_medium(&mut self, material_id: &str, x: f64, y: f64) -> Result<(), ShellError> {
        let x = self.time_zero_x(x);
        let (kind, duration, first_clip) = {
            let draft = self.session_draft()?;
            let span = material_span(draft, material_id).ok_or_else(|| {
                ShellError::Unavailable("the media is not in the library".to_owned())
            })?;
            let first_clip = draft.tracks.iter().all(|track| track.segments.is_empty());
            (span.0, span.1, first_clip)
        };
        if duration.0 <= 0 {
            return Err(ShellError::Unavailable(
                "the media has no duration".to_owned(),
            ));
        }
        let outcome = {
            let gesture = DropGesture {
                kind,
                duration,
                pointer: Pointer { x, y },
                scale: self.scale(),
                playhead: self.playhead,
                snap_threshold: self.snap_threshold(),
            };
            let draft = self.session_draft()?;
            drop_gesture(draft, &gesture)
                .map_err(|_| ShellError::Unavailable("the drag could not be read".to_owned()))?
        };
        let (track_id, start, lane) = match outcome {
            DropOutcome::Miss => {
                return Err(ShellError::Unavailable(
                    "the drag missed the lanes".to_owned(),
                ));
            }
            DropOutcome::Place { track_id, start } => (track_id, start, None),
            DropOutcome::NewLane { kind, start } => {
                let track_id = TrackId::new(self.fresh("track"));
                (track_id, start, Some(kind))
            }
        };
        self.place_medium(material_id, track_id, start, duration, lane, first_clip)
            .map(drop)
    }

    /// Add a library item at the end of its lane: main for a picture, else the
    /// first open lane of its kind. A new lane opens when there is none.
    /// The playhead goes to the new clip.
    pub fn add_medium(&mut self, material_id: &str) -> Result<(), ShellError> {
        let (track_id, start, lane, duration, first_clip) = {
            let draft = self.session_draft()?;
            let (kind, duration) = material_span(draft, material_id).ok_or_else(|| {
                ShellError::Unavailable("the media is not in the library".to_owned())
            })?;
            let first_clip = draft.tracks.iter().all(|track| track.segments.is_empty());
            let Append { lane, start } = append_placement(draft, kind);
            match lane {
                AppendLane::Track(track_id) => (track_id, start, None, duration, first_clip),
                AppendLane::New(kind) => (
                    TrackId::new(String::new()),
                    start,
                    Some(kind),
                    duration,
                    first_clip,
                ),
            }
        };
        if duration.0 <= 0 {
            return Err(ShellError::Unavailable(
                "the media has no duration".to_owned(),
            ));
        }
        let track_id = if lane.is_some() {
            TrackId::new(self.fresh("track"))
        } else {
            track_id
        };
        self.place_medium(material_id, track_id, start, duration, lane, first_clip)?;
        self.seek(start);
        Ok(())
    }

    /// Place the whole of `material_id` at `start` on `track_id`, opening the
    /// lane first when `lane` names its kind. Linkage follows the drop rules.
    fn place_medium(
        &mut self,
        material_id: &str,
        track_id: TrackId,
        start: Micros,
        duration: Micros,
        lane: Option<TrackType>,
        first_clip: bool,
    ) -> Result<SegmentId, ShellError> {
        let segment_id = self.put_medium(
            material_id,
            (track_id, lane),
            TimeRange::new(start.0, duration.0),
            false,
        )?;
        self.reveal = Some(segment_id.clone());
        self.select(Some(segment_id.clone()));
        if first_clip {
            let _ = self.zoom_fit();
        }
        Ok(segment_id)
    }

    /// Write one clip of `material_id` over `span` on the row, opening the
    /// lane first when it names a kind; with `fold`, into the last undo
    /// step instead of a new one.
    fn put_medium(
        &mut self,
        material_id: &str,
        (track_id, lane): (TrackId, Option<TrackType>),
        span: TimeRange,
        fold: bool,
    ) -> Result<SegmentId, ShellError> {
        let place = MediaPlace {
            track_id,
            segment_id: SegmentId::new(self.fresh("seg")),
            material_id: material_id.to_owned(),
            start: span.start,
            duration: span.duration,
            new_lane: lane,
        };
        let requests = media_requests(self.session_draft()?, &place, self.linkage_enabled());
        if fold {
            let session = self.session.as_mut().ok_or(ShellError::NoProject)?;
            let revision = session.revision();
            let next = session
                .fold(revision, &requests)
                .map_err(ShellError::Edit)?;
            cutlass_logger::info!(
                "edit {} folded: revision {revision} to {next}",
                request_names(&requests)
            );
        } else {
            self.apply_requests(&requests)?;
        }
        Ok(place.segment_id)
    }

    /// Whether library card `id` is an imported file, which can be carried
    /// with others picked.
    #[must_use]
    pub fn is_media(&self, id: &str) -> bool {
        self.draft()
            .is_some_and(|draft| material_span(draft, id).is_some())
    }

    /// Where several library files dropped at `x`, `y` land, on the scale
    /// and gap rules of [`Self::library_landing`]: the span the first
    /// file's kind takes end to end. `None` when it would miss or a file is
    /// not media.
    #[must_use]
    pub fn media_landing(
        &self,
        material_ids: &[String],
        x: f64,
        y: f64,
        gap: Option<usize>,
    ) -> Option<LibraryLanding> {
        let (runs, _) = self.media_runs(material_ids).ok()?;
        let (kind, files) = runs.first()?;
        let duration = run_length(files);
        let gesture = DropGesture {
            kind: kind.clone(),
            duration,
            pointer: Pointer {
                x: self.time_zero_x(x),
                y,
            },
            scale: self.scale(),
            playhead: self.playhead,
            snap_threshold: self.snap_threshold(),
        };
        let outcome = drop_gesture(self.draft()?, &gesture).ok()?;
        let start = match &outcome {
            DropOutcome::Place { start, .. } | DropOutcome::NewLane { start, .. } => *start,
            DropOutcome::Miss => return None,
        };
        if let Some(boundary) = gap
            && self.gap_lane_index(kind, boundary).is_some()
        {
            return Some(LibraryLanding::NewLane {
                row: boundary,
                kind: kind.clone(),
                start,
                duration,
            });
        }
        Some(match outcome {
            DropOutcome::Place { track_id, .. } => LibraryLanding::Row {
                track_id,
                start,
                duration,
            },
            _ => self.new_lane_landing(kind.clone(), start, duration),
        })
    }

    /// Place several library files at once, as one undo step, dropped at
    /// `x`, `y` as [`Self::drop_library`] takes one, the first file the one
    /// the pointer carried. The first file's kind goes end to end where
    /// [`Self::media_landing`] says; any other kind (sound under pictures)
    /// end to end from the same time on a row of its kind with room, or a
    /// new one. Each keeps its order, and the clips made are picked.
    ///
    /// The first drop on an empty timeline is placed by the empty ruler's
    /// scale. Fitting the lanes to it then would move it from under the
    /// pointer, so the lanes keep that scale unless what landed starts at
    /// zero, where a fit leaves it in place.
    pub fn drop_media(
        &mut self,
        material_ids: &[String],
        x: f64,
        y: f64,
        gap: Option<usize>,
    ) -> Result<(), ShellError> {
        let unfitted = !self.fitted && self.cut_duration().0 == 0;
        let (pixel_size, view_origin) = (self.pixel_size, self.view_origin);
        self.drop_media_here(material_ids, x, y, gap)?;
        if unfitted && self.first_start().is_some_and(|start| start.0 > 0) {
            self.pixel_size = pixel_size;
            self.view_origin = view_origin;
            self.fitted = true;
        }
        Ok(())
    }

    /// When the earliest clip of the cut starts.
    fn first_start(&self) -> Option<Micros> {
        self.draft()?
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .map(|segment| segment.target.start)
            .min()
    }

    fn drop_media_here(
        &mut self,
        material_ids: &[String],
        x: f64,
        y: f64,
        gap: Option<usize>,
    ) -> Result<(), ShellError> {
        if let [one] = material_ids {
            return self.drop_library(one, x, y, gap);
        }
        let missed = || ShellError::Unavailable("the drag missed the lanes".to_owned());
        let landing = self
            .media_landing(material_ids, x, y, gap)
            .ok_or_else(missed)?;
        let (runs, first_clip) = self.media_runs(material_ids)?;
        match landing {
            LibraryLanding::Row {
                track_id, start, ..
            } => self.place_runs(runs, Some((track_id, None)), start, first_clip),
            LibraryLanding::NewLane { kind, start, .. } => {
                let track_id = TrackId::new(self.fresh("track"));
                let opened = gap.and_then(|boundary| self.gap_lane_index(&kind, boundary));
                let Some(index) = opened else {
                    return self.place_runs(runs, Some((track_id, Some(kind))), start, first_clip);
                };
                // In a gap the lane opens there, in the same undo step.
                self.gap_lane = Some(Request::InsertTrackAt {
                    track_id: track_id.clone(),
                    kind,
                    index,
                });
                let placed = self.place_runs(runs, Some((track_id, None)), start, first_clip);
                self.gap_lane = None;
                placed
            }
        }
    }

    /// Add several library files at once, as one undo step: each kind end
    /// to end where [`Self::add_medium`] puts one, after the last clip of
    /// its row. The clips made are picked.
    pub fn add_media(&mut self, material_ids: &[String]) -> Result<(), ShellError> {
        if let [one] = material_ids {
            return self.add_medium(one);
        }
        let (runs, first_clip) = self.media_runs(material_ids)?;
        let mut made = Vec::new();
        let mut fold = false;
        let mut first_start = None;
        for (kind, files) in runs {
            let Append { lane, start } = append_placement(self.session_draft()?, kind);
            let mut row = match lane {
                AppendLane::Track(track_id) => (track_id, None),
                AppendLane::New(kind) => (TrackId::new(self.fresh("track")), Some(kind)),
            };
            first_start.get_or_insert(start);
            let mut at = start;
            for (id, duration) in files {
                made.push(self.put_medium(
                    &id,
                    row.clone(),
                    TimeRange::new(at.0, duration.0),
                    fold,
                )?);
                fold = true;
                row.1 = None;
                at = Micros(at.0.saturating_add(duration.0));
            }
        }
        self.picked_made(made, first_clip);
        if let Some(start) = first_start {
            self.seek(start);
        }
        Ok(())
    }

    /// The files by kind, the first file's kind first, each with its
    /// length, and whether the timeline was empty before.
    #[allow(clippy::type_complexity)]
    fn media_runs(
        &self,
        material_ids: &[String],
    ) -> Result<(Vec<(TrackType, Vec<(String, Micros)>)>, bool), ShellError> {
        let draft = self.session_draft()?;
        let mut runs: Vec<(TrackType, Vec<(String, Micros)>)> = Vec::new();
        for id in material_ids {
            let (kind, duration) = material_span(draft, id).ok_or_else(|| {
                ShellError::Unavailable("the media is not in the library".to_owned())
            })?;
            if duration.0 <= 0 {
                continue;
            }
            match runs.iter_mut().find(|(run, _)| *run == kind) {
                Some((_, files)) => files.push((id.clone(), duration)),
                None => runs.push((kind, vec![(id.clone(), duration)])),
            }
        }
        if runs.is_empty() {
            return Err(ShellError::Unavailable(
                "the media has no duration".to_owned(),
            ));
        }
        let first_clip = draft.tracks.iter().all(|track| track.segments.is_empty());
        Ok((runs, first_clip))
    }

    /// Lay each run end to end from `start`: the first on `lead` when it
    /// is given, every other on a row of its kind with room from `start`,
    /// or a new one.
    fn place_runs(
        &mut self,
        runs: Vec<(TrackType, Vec<(String, Micros)>)>,
        lead: Option<(TrackId, Option<TrackType>)>,
        start: Micros,
        first_clip: bool,
    ) -> Result<(), ShellError> {
        let mut made = Vec::new();
        let mut fold = false;
        let mut lead = lead;
        for (kind, files) in runs {
            let mut row = match lead.take() {
                Some(row) => row,
                None => {
                    let length = run_length(&files);
                    match free_row(self.session_draft()?, kind.clone(), start, length) {
                        Some(track_id) => (track_id, None),
                        None => (TrackId::new(self.fresh("track")), Some(kind)),
                    }
                }
            };
            let mut at = start;
            for (id, duration) in files {
                made.push(self.put_medium(
                    &id,
                    row.clone(),
                    TimeRange::new(at.0, duration.0),
                    fold,
                )?);
                fold = true;
                row.1 = None;
                at = Micros(at.0.saturating_add(duration.0));
            }
        }
        self.picked_made(made, first_clip);
        Ok(())
    }

    /// Pick the clips just made and bring the first into view.
    fn picked_made(&mut self, made: Vec<SegmentId>, first_clip: bool) {
        self.reveal = made.first().cloned();
        self.select_box(made, false);
        if first_clip {
            let _ = self.zoom_fit();
        }
    }

    /// Add the text shelf's `card_id` at the playhead, on the first text row
    /// with room, else on a new one. The new title is picked.
    pub fn add_title(&mut self, card_id: &str) -> Result<(), ShellError> {
        let start = self.playhead;
        let track_id = free_row(self.session_draft()?, TrackType::Text, start, TITLE_LENGTH)
            .unwrap_or_else(|| TrackId::new(self.fresh("track")));
        self.place_title(card_id, track_id, start)
    }

    /// Place the text shelf's `card_id` where it was dropped on the lanes.
    pub fn drop_title(&mut self, card_id: &str, x: f64, y: f64) -> Result<(), ShellError> {
        let x = self.time_zero_x(x);
        let outcome = {
            let gesture = DropGesture {
                kind: TrackType::Text,
                duration: TITLE_LENGTH,
                pointer: Pointer { x, y },
                scale: self.scale(),
                playhead: self.playhead,
                snap_threshold: self.snap_threshold(),
            };
            drop_gesture(self.session_draft()?, &gesture)
                .map_err(|_| ShellError::Unavailable("the drag could not be read".to_owned()))?
        };
        let (track_id, start) = match outcome {
            DropOutcome::Miss => {
                return Err(ShellError::Unavailable(
                    "the drag missed the lanes".to_owned(),
                ));
            }
            DropOutcome::Place { track_id, start } => (track_id, start),
            DropOutcome::NewLane { start, .. } => (TrackId::new(self.fresh("track")), start),
        };
        self.place_title(card_id, track_id, start)
    }

    fn place_title(
        &mut self,
        card_id: &str,
        track_id: TrackId,
        start: Micros,
    ) -> Result<(), ShellError> {
        let style = title_style(card_id).ok_or_else(|| {
            ShellError::Unavailable("the title is not on the text shelf".to_owned())
        })?;
        let place = TitlePlace {
            track_id,
            segment_id: SegmentId::new(self.fresh("seg")),
            material_id: MaterialId::new(self.fresh("text")),
            start,
            face: self.face.name().to_owned(),
        };
        self.apply_requests(&title_requests(style, &place))?;
        self.select(Some(place.segment_id));
        Ok(())
    }

    /// Add the sticker shelf's `card_id` at the playhead, on the first
    /// sticker row with room, else on a new one. The new sticker is picked.
    pub fn add_sticker(&mut self, card_id: &str) -> Result<(), ShellError> {
        let sticker = self.shelf_sticker(card_id)?;
        let length = sticker.length();
        let start = self.playhead;
        let track_id = free_row(self.session_draft()?, TrackType::Sticker, start, length);
        self.place_sticker(&sticker, length, track_id, start)
    }

    /// Place the sticker shelf's `card_id` where it was dropped on the lanes.
    pub fn drop_sticker(&mut self, card_id: &str, x: f64, y: f64) -> Result<(), ShellError> {
        let sticker = self.shelf_sticker(card_id)?;
        let length = sticker.length();
        let x = self.time_zero_x(x);
        let outcome = {
            let gesture = DropGesture {
                kind: TrackType::Sticker,
                duration: length,
                pointer: Pointer { x, y },
                scale: self.scale(),
                playhead: self.playhead,
                snap_threshold: self.snap_threshold(),
            };
            drop_gesture(self.session_draft()?, &gesture)
                .map_err(|_| ShellError::Unavailable("the drag could not be read".to_owned()))?
        };
        match outcome {
            DropOutcome::Miss => Err(ShellError::Unavailable(
                "the drag missed the lanes".to_owned(),
            )),
            DropOutcome::Place { track_id, start } => {
                self.place_sticker(&sticker, length, Some(track_id), start)
            }
            DropOutcome::NewLane { start, .. } => self.place_sticker(&sticker, length, None, start),
        }
    }

    /// Place a sticker `length` long on `track_id`, or on a new sticker row.
    /// Its file (a picture, or a Lottie animation) is written into the
    /// project the first time and its library item is shared after that;
    /// adding it, the row, the clip and its size are one undo step.
    fn place_sticker(
        &mut self,
        sticker: &ShelfSticker,
        length: Micros,
        track_id: Option<TrackId>,
        start: Micros,
    ) -> Result<(), ShellError> {
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        let stored = sticker.write_into(&project).map_err(ShellError::Io)?;
        let (width, height) = sticker.size().map_err(ShellError::Io)?;
        let place = cutlass_editor::StickerPlace {
            new_lane: track_id.is_none(),
            track_id: track_id.unwrap_or_else(|| TrackId::new(self.fresh("track"))),
            segment_id: SegmentId::new(self.fresh("seg")),
            material_id: MaterialId::new(self.fresh("mat")),
            start,
            length,
        };
        let file = cutlass_editor::StickerFile {
            stored: &stored,
            width,
            height,
        };
        let requests = cutlass_editor::sticker_requests(
            self.session_draft()?,
            file,
            &place,
            self.linkage_enabled(),
        );
        self.apply_requests(&requests)?;
        self.select(Some(place.segment_id));
        Ok(())
    }

    /// The sticker card `card_id` places.
    fn shelf_sticker(&self, card_id: &str) -> Result<ShelfSticker, ShellError> {
        if let Some(sticker) = card_id
            .strip_prefix(STICKER_CARD_PREFIX)
            .and_then(cutlass_stickers::sticker)
        {
            return Ok(ShelfSticker::Catalog(sticker));
        }
        card_id
            .strip_prefix(OWN_STICKER_CARD_PREFIX)
            .and_then(|file_name| {
                cutlass_stickers::own_sticker(self.stickers_folder.as_deref()?, file_name)
            })
            .map(ShelfSticker::Own)
            .ok_or_else(|| {
                ShellError::Unavailable("the sticker is not on the sticker shelf".to_owned())
            })
    }

    /// Keep your own stickers in `folder` from now on. A folder that is
    /// not there yet holds none.
    pub fn keep_stickers_folder(&mut self, folder: PathBuf) {
        self.own_stickers = cutlass_stickers::own_stickers(&folder);
        self.stickers_folder = Some(folder);
    }

    /// Your own stickers, by name.
    #[must_use]
    pub fn own_stickers(&self) -> &[cutlass_stickers::OwnSticker] {
        &self.own_stickers
    }

    /// Import the files at `paths` as your own stickers, for every
    /// project. A file that does not read is passed over and the notice
    /// says why.
    pub fn import_own_stickers(&mut self, paths: &[PathBuf]) -> Result<(), ShellError> {
        let folder = self
            .stickers_folder
            .clone()
            .ok_or_else(|| ShellError::Unavailable("there is no stickers folder".to_owned()))?;
        let mut added = 0_usize;
        let mut refused = None;
        for path in paths {
            match cutlass_stickers::import_own(&folder, path) {
                Ok(_) => added += 1,
                Err(why) => {
                    let name = path
                        .file_name()
                        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
                    refused.get_or_insert(format!("{name} was not added: {why}"));
                }
            }
        }
        self.own_stickers = cutlass_stickers::own_stickers(&folder);
        match (added, refused) {
            (0, Some(why)) => return Err(ShellError::Unavailable(why)),
            (_, Some(why)) => self.set_notice(why),
            (1, None) => self.set_notice("Added 1 sticker to Yours".to_owned()),
            (count, None) => self.set_notice(format!("Added {count} stickers to Yours")),
        }
        Ok(())
    }

    /// Delete your own sticker `card_id` from the stickers folder. The
    /// projects it is placed in keep their copy.
    pub fn delete_own_sticker(&mut self, card_id: &str) -> Result<(), ShellError> {
        let folder = self
            .stickers_folder
            .clone()
            .ok_or_else(|| ShellError::Unavailable("there is no stickers folder".to_owned()))?;
        let file_name = card_id
            .strip_prefix(OWN_STICKER_CARD_PREFIX)
            .ok_or_else(|| ShellError::Unavailable("the card is not your sticker".to_owned()))?;
        let removed = cutlass_stickers::remove_own(&folder, file_name);
        self.own_stickers = cutlass_stickers::own_stickers(&folder);
        removed.map_err(ShellError::Unavailable)
    }

    /// Add the shape shelf's `card_id` at the playhead, on the first sticker
    /// row with room, else on a new one. The new shape is picked.
    pub fn add_shape(&mut self, card_id: &str) -> Result<(), ShellError> {
        let start = self.playhead;
        let track_id = free_row(
            self.session_draft()?,
            TrackType::Sticker,
            start,
            STICKER_LENGTH,
        )
        .unwrap_or_else(|| TrackId::new(self.fresh("track")));
        self.place_shape(card_id, track_id, start)
    }

    /// Place the shape shelf's `card_id` where it was dropped on the lanes.
    pub fn drop_shape(&mut self, card_id: &str, x: f64, y: f64) -> Result<(), ShellError> {
        let (track_id, start) = self.layer_drop(TrackType::Sticker, x, y)?;
        self.place_shape(card_id, track_id, start)
    }

    fn place_shape(
        &mut self,
        card_id: &str,
        track_id: TrackId,
        start: Micros,
    ) -> Result<(), ShellError> {
        let kind = cutlass_editor::shape_of_card(card_id).ok_or_else(|| {
            ShellError::Unavailable("the shape is not on the shape shelf".to_owned())
        })?;
        let segment_id = SegmentId::new(self.fresh("seg"));
        let material_id = MaterialId::new(self.fresh("shape"));
        self.apply(Request::AddShape {
            track_id,
            segment_id: segment_id.clone(),
            material_id,
            start,
            duration: STICKER_LENGTH,
            kind,
        })?;
        self.select(Some(segment_id));
        Ok(())
    }

    /// Draw the preview again from its files: a job that just landed, such
    /// as a matte or a depth map, makes the same revision and time draw
    /// differently, so neither the stored frames nor the shown canvas is
    /// current.
    pub(crate) fn redraw_preview(&mut self) {
        self.preview_cache.borrow_mut().clear();
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.forget();
        }
    }

    /// Add the effects shelf's `card_id` at the playhead, on the first effect
    /// row with room, else on a new one. It runs over every picture below.
    ///
    /// A body effect reads a clip's subject, so it goes over one clip
    /// alone: the selected picture clip, else the one under the playhead.
    /// With neither, it goes on a row of its own like any effect, and
    /// lights the people in the clips under it.
    pub fn add_effect(&mut self, card_id: &str) -> Result<(), ShellError> {
        if is_body_card(card_id)
            && let Some((clip, start, duration)) = self.body_target()?
        {
            return self.effect_onto(card_id, clip, start, duration);
        }
        let start = self.playhead;
        let track_id = free_row(
            self.session_draft()?,
            TrackType::Effect,
            start,
            EFFECT_LENGTH,
        )
        .unwrap_or_else(|| TrackId::new(self.fresh("track")));
        self.place_effect(card_id, track_id, start, EFFECT_LENGTH, None)
    }

    /// Place the effects shelf's `card_id` where it was dropped. On a picture
    /// clip it takes the clip's span and runs over that clip alone; anywhere
    /// else on the lanes it goes on an effect row.
    pub fn drop_effect(&mut self, card_id: &str, x: f64, y: f64) -> Result<(), ShellError> {
        let x = self.time_zero_x(x);
        let on_clip = {
            let draft = self.session_draft()?;
            hit_test(draft, self.scale(), Pointer { x, y })
                .map_err(|_| ShellError::Unavailable("the drag could not be read".to_owned()))?
                .and_then(|hit| hit.segment_id)
                .and_then(|clip| {
                    let (start, duration) = effect_target(draft, &clip)?;
                    Some((clip, start, duration))
                })
        };
        if let Some((clip, start, duration)) = on_clip {
            return self.effect_onto(card_id, clip, start, duration);
        }
        let outcome = {
            let gesture = DropGesture {
                kind: TrackType::Effect,
                duration: EFFECT_LENGTH,
                pointer: Pointer { x, y },
                scale: self.scale(),
                playhead: self.playhead,
                snap_threshold: self.snap_threshold(),
            };
            drop_gesture(self.session_draft()?, &gesture)
                .map_err(|_| ShellError::Unavailable("the drag could not be read".to_owned()))?
        };
        let (track_id, start) = match outcome {
            DropOutcome::Miss => {
                return Err(ShellError::Unavailable(
                    "the drag missed the lanes".to_owned(),
                ));
            }
            DropOutcome::Place { track_id, start } => (track_id, start),
            DropOutcome::NewLane { start, .. } => (TrackId::new(self.fresh("track")), start),
        };
        self.place_effect(card_id, track_id, start, EFFECT_LENGTH, None)
    }

    /// The picture clip a body effect goes over and its span: the last
    /// selected one, else the one under the playhead, else none.
    fn body_target(&self) -> Result<Option<(SegmentId, Micros, Micros)>, ShellError> {
        let draft = self.session_draft()?;
        let picked = self
            .selection
            .iter()
            .rev()
            .find(|id| effect_target(draft, id).is_some())
            .cloned();
        let time = self.playhead;
        let under = || {
            cutlass_editor::clip_under(draft, &[], time)
                .filter(|id| effect_target(draft, id).is_some())
                .or_else(|| {
                    draft
                        .tracks
                        .iter()
                        .flat_map(|track| &track.segments)
                        .find(|segment| {
                            let start = segment.target.start.0;
                            let end = start.saturating_add(segment.target.duration.0);
                            (start..end).contains(&time.0)
                                && effect_target(draft, &segment.id).is_some()
                        })
                        .map(|segment| segment.id.clone())
                })
        };
        Ok(picked.or_else(under).and_then(|clip| {
            let (start, duration) = effect_target(draft, &clip)?;
            Some((clip, start, duration))
        }))
    }

    /// Place the effects shelf's `card_id` over the picture clip `clip`
    /// alone, for the clip's span from `start`.
    pub(crate) fn effect_onto(
        &mut self,
        card_id: &str,
        clip: SegmentId,
        start: Micros,
        duration: Micros,
    ) -> Result<(), ShellError> {
        let track_id = effect_row_for(self.session_draft()?, &clip)
            .unwrap_or_else(|| TrackId::new(self.fresh("track")));
        self.place_effect(card_id, track_id, start, duration, Some(clip))
    }

    /// Add an adjustment layer at the playhead, on the first adjust row
    /// with room, else on a new one. It runs over every picture below.
    pub fn add_adjustment(&mut self) -> Result<(), ShellError> {
        let start = self.playhead;
        let track_id = free_row(
            self.session_draft()?,
            TrackType::Adjust,
            start,
            EFFECT_LENGTH,
        )
        .unwrap_or_else(|| TrackId::new(self.fresh("track")));
        self.place_adjustment(track_id, start)
    }

    /// Add the filters shelf's `card_id` at the playhead, on the first
    /// filter row with room, else on a new one.
    pub fn add_filter(&mut self, card_id: &str) -> Result<(), ShellError> {
        let start = self.playhead;
        let track_id = free_row(
            self.session_draft()?,
            TrackType::Filter,
            start,
            EFFECT_LENGTH,
        )
        .unwrap_or_else(|| TrackId::new(self.fresh("track")));
        self.place_filter(card_id, track_id, start)
    }

    /// Add the camera shelf's `card_id` at the playhead, on the first
    /// camera row with room, else on a new one at the top. On a flat
    /// scene its rows are spread in depth first, so the move shows.
    pub fn add_camera(&mut self, card_id: &str) -> Result<(), ShellError> {
        let preset = cutlass_editor::camera_of_card(card_id)
            .ok_or(ShellError::Edit(EditError::CameraPreset))?;
        let start = self.playhead;
        let track_id = free_row(
            self.session_draft()?,
            TrackType::Camera,
            start,
            preset.duration,
        )
        .unwrap_or_else(|| TrackId::new(self.fresh("track")));
        self.place_camera(card_id, track_id, start)
    }

    /// Place the camera shelf's `card_id` where it was dropped on the lanes.
    pub fn drop_camera(&mut self, card_id: &str, x: f64, y: f64) -> Result<(), ShellError> {
        let preset = cutlass_editor::camera_of_card(card_id)
            .ok_or(ShellError::Edit(EditError::CameraPreset))?;
        let (track_id, start) = self.layer_drop_for(TrackType::Camera, preset.duration, x, y)?;
        self.place_camera(card_id, track_id, start)
    }

    fn place_camera(
        &mut self,
        card_id: &str,
        track_id: TrackId,
        start: Micros,
    ) -> Result<(), ShellError> {
        let segment_id = SegmentId::new(self.fresh("seg"));
        let material_id = MaterialId::new(self.fresh("camera"));
        let request = cutlass_editor::camera_request(
            card_id,
            track_id,
            segment_id.clone(),
            material_id,
            start,
        )
        .ok_or(ShellError::Edit(EditError::CameraPreset))?;
        self.apply(request)?;
        self.select(Some(segment_id));
        Ok(())
    }

    /// Grow each picture filling the frame just enough that no camera
    /// changed since `before` shows its edges, in the undo step that changed
    /// the camera. A refused growth leaves the edit as it was made.
    fn cover_cameras(&mut self, before: &cutlass_editor::CameraShots) {
        let Some(draft) = self.draft() else {
            return;
        };
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
        };
        let covers = cutlass_editor::camera_covers(before, draft, &sizes);
        if covers.is_empty() {
            return;
        }
        let Some(session) = self.session.as_mut() else {
            return;
        };
        match session.fold(session.revision(), &covers) {
            Ok(next) => cutlass_logger::info!(
                "{} picture(s) grown to fill the camera's view, revision {next}",
                covers.len()
            ),
            Err(error) => cutlass_logger::warn!("growing pictures for a camera refused: {error}"),
        }
    }

    /// Place the filters shelf's `card_id` where it was dropped on the lanes.
    pub fn drop_filter(&mut self, card_id: &str, x: f64, y: f64) -> Result<(), ShellError> {
        let (track_id, start) = self.layer_drop(TrackType::Filter, x, y)?;
        self.place_filter(card_id, track_id, start)
    }

    fn place_filter(
        &mut self,
        card_id: &str,
        track_id: TrackId,
        start: Micros,
    ) -> Result<(), ShellError> {
        let look = cutlass_editor::filter_of_card(card_id)
            .ok_or(ShellError::Edit(EditError::UnknownEffect))?;
        let segment_id = SegmentId::new(self.fresh("seg"));
        let material_id = MaterialId::new(self.fresh("filter"));
        self.apply(Request::AddFilter {
            track_id,
            segment_id: segment_id.clone(),
            material_id,
            start,
            duration: EFFECT_LENGTH,
            filter_id: look.effect_id(),
        })?;
        self.select(Some(segment_id));
        Ok(())
    }

    /// Place an adjustment layer where the card was dropped on the lanes.
    pub fn drop_adjustment(&mut self, x: f64, y: f64) -> Result<(), ShellError> {
        let (track_id, start) = self.layer_drop(TrackType::Adjust, x, y)?;
        self.place_adjustment(track_id, start)
    }

    /// The row and time a card of `kind` lands on, dropped at `x`, `y`.
    fn layer_drop(
        &mut self,
        kind: TrackType,
        x: f64,
        y: f64,
    ) -> Result<(TrackId, Micros), ShellError> {
        self.layer_drop_for(kind, EFFECT_LENGTH, x, y)
    }

    /// Where a layer `duration` long dropped at `x`, `y` lands: a row of
    /// `kind` with room under the pointer, else a new one.
    fn layer_drop_for(
        &mut self,
        kind: TrackType,
        duration: Micros,
        x: f64,
        y: f64,
    ) -> Result<(TrackId, Micros), ShellError> {
        let x = self.time_zero_x(x);
        let outcome = {
            let gesture = DropGesture {
                kind,
                duration,
                pointer: Pointer { x, y },
                scale: self.scale(),
                playhead: self.playhead,
                snap_threshold: self.snap_threshold(),
            };
            drop_gesture(self.session_draft()?, &gesture)
                .map_err(|_| ShellError::Unavailable("the drag could not be read".to_owned()))?
        };
        let (track_id, start) = match outcome {
            DropOutcome::Miss => {
                return Err(ShellError::Unavailable(
                    "the drag missed the lanes".to_owned(),
                ));
            }
            DropOutcome::Place { track_id, start } => (track_id, start),
            DropOutcome::NewLane { start, .. } => (TrackId::new(self.fresh("track")), start),
        };
        Ok((track_id, start))
    }

    fn place_adjustment(&mut self, track_id: TrackId, start: Micros) -> Result<(), ShellError> {
        let segment_id = SegmentId::new(self.fresh("seg"));
        let material_id = MaterialId::new(self.fresh("adjustment"));
        self.apply(Request::AddAdjustment {
            track_id,
            segment_id: segment_id.clone(),
            material_id,
            start,
            duration: EFFECT_LENGTH,
        })?;
        self.select(Some(segment_id));
        Ok(())
    }

    fn place_effect(
        &mut self,
        card_id: &str,
        track_id: TrackId,
        start: Micros,
        duration: Micros,
        on: Option<SegmentId>,
    ) -> Result<(), ShellError> {
        let effect_id =
            effect_of_card(card_id).ok_or(ShellError::Edit(EditError::UnknownEffect))?;
        let place = EffectPlace {
            track_id,
            segment_id: SegmentId::new(self.fresh("seg")),
            material_id: MaterialId::new(self.fresh("effect")),
            start,
            duration,
            on,
        };
        let requests = effect_requests(self.session_draft()?, &effect_id, &place);
        self.apply_requests(&requests)?;
        self.select(Some(place.segment_id));
        Ok(())
    }

    pub fn zoom_in(&mut self) -> Result<(), ShellError> {
        self.pixel_size = self
            .stored_zoom()?
            .zoom_in(self.zoom_bounds())
            .ok_or(ShellError::Zoom)?
            .pixel_size();
        self.reveal_playhead();
        Ok(())
    }

    pub fn zoom_out(&mut self) -> Result<(), ShellError> {
        self.pixel_size = self
            .stored_zoom()?
            .zoom_out(self.zoom_bounds())
            .ok_or(ShellError::Zoom)?
            .pixel_size();
        self.reveal_playhead();
        Ok(())
    }

    /// Scale the lanes by a pinch. The timeline time under `x_in_view` stays put.
    ///
    /// `x_in_view` is pixels from the left of the lanes. A factor of one does
    /// nothing. The scale still stops at the two-frame step and the quarter lane.
    pub fn zoom_at(&mut self, factor: f64, x_in_view: f64) -> Result<(), ShellError> {
        if !factor.is_finite() || factor <= 0.0 || !x_in_view.is_finite() {
            return Err(ShellError::Zoom);
        }
        if (factor - 1.0).abs() < 1.0e-4 {
            return Ok(());
        }
        let old = self.pixel_size;
        self.pixel_size = self
            .stored_zoom()?
            .scale(factor, self.zoom_bounds())
            .ok_or(ShellError::Zoom)?
            .pixel_size();
        self.hold_under_pointer(x_in_view, old);
        Ok(())
    }

    pub fn zoom_fit(&mut self) -> Result<(), ShellError> {
        let bounds = self.zoom_bounds();
        if bounds.duration.0 <= 0 || fit_pixel_size(bounds.lane_width, bounds.duration).is_none() {
            return Err(ShellError::Zoom);
        }
        self.pixel_size = self
            .stored_zoom()?
            .zoom_to_fit(bounds)
            .ok_or(ShellError::Zoom)?
            .pixel_size();
        self.view_origin = 0;
        self.reveal_playhead();
        Ok(())
    }

    pub fn minimum_pixel_size(&self) -> Option<f64> {
        minimum_pixel_size(self.zoom_bounds())
    }

    /// Pick clip `id` alone, with the clips it is grouped with, or nothing.
    /// The clip named is the last picked, so it is the one inspected.
    pub fn select(&mut self, id: Option<SegmentId>) {
        self.selected_marker = None;
        self.selected_beat = None;
        self.selected_transition = None;
        self.selected_keys.clear();
        self.selection.clear();
        self.mask_focus.index = 0;
        if let Some(id) = id {
            self.selection = self.group_mates(&id);
            self.selection.push(id);
        }
    }

    /// Add `id` to the selection, or drop it when it is already there. The
    /// clips it is grouped with come and go with it.
    pub fn toggle_selected(&mut self, id: SegmentId) {
        self.selected_marker = None;
        self.selected_beat = None;
        self.selected_transition = None;
        self.selected_keys.clear();
        let mates = self.group_mates(&id);
        if self.selection.contains(&id) {
            self.selection
                .retain(|item| item != &id && !mates.contains(item));
        } else {
            for mate in mates {
                if !self.selection.contains(&mate) {
                    self.selection.push(mate);
                }
            }
            self.selection.push(id);
        }
    }

    /// Replace the selection with `ids`. `keep` adds them to the clips already selected.
    pub fn select_box(&mut self, ids: impl IntoIterator<Item = SegmentId>, keep: bool) {
        self.selected_marker = None;
        self.selected_beat = None;
        self.selected_transition = None;
        self.selected_keys.clear();
        if !keep {
            self.selection.clear();
        }
        for id in ids {
            if !self.selection.iter().any(|item| item == &id) {
                self.selection.push(id);
            }
        }
    }

    /// Select every clip on the timeline.
    pub fn select_all(&mut self) -> Result<(), ShellError> {
        let ids: Vec<SegmentId> = self
            .session_draft()?
            .tracks
            .iter()
            .flat_map(|track| track.segments.iter().map(|segment| segment.id.clone()))
            .collect();
        self.select_box(ids, false);
        Ok(())
    }

    pub fn selected(&self) -> Option<&SegmentId> {
        self.selection.last()
    }

    /// The clip that just landed by a paste or from the library, once: the
    /// window scrolls its lane into view.
    pub fn take_reveal(&mut self) -> Option<SegmentId> {
        self.reveal.take()
    }

    pub fn selection(&self) -> &[SegmentId] {
        &self.selection
    }

    #[must_use]
    pub fn is_selected(&self, id: &SegmentId) -> bool {
        self.selection.iter().any(|item| item == id)
    }

    /// Remove the selected keyframe when one is picked; else the selected
    /// clips; else the selected marker, beat or transition.
    pub fn delete_target(&mut self) -> Result<(), ShellError> {
        // Picked keyframes go before the clip they are on.
        if !self.selected_clip_keys().is_empty() {
            return self.remove_selected_key();
        }
        if self.selection.is_empty() {
            if self.selected_marker.is_some() {
                return self.remove_selected_marker();
            }
            if self.selected_beat.is_some() {
                return self.remove_selected_beat();
            }
            if self.selected_transition.is_some() {
                return self.remove_selected_transition();
            }
            return Ok(());
        }
        self.remove_selected()
    }

    /// Auto snap. A new window starts on. The choice lasts until the window closes.
    #[must_use]
    pub fn snap_enabled(&self) -> bool {
        self.snapping
    }

    /// Turn alignment on or off. This does not move a clip and is not an undo step.
    pub fn toggle_snap(&mut self) {
        self.snapping = !self.snapping;
    }

    /// The keys held now, which the next drag step reads. The window sets
    /// them every frame.
    pub fn set_drag_keys(&mut self, keys: cutlass_editor::DragKeys) {
        self.drag_keys = keys;
    }

    #[must_use]
    pub fn drag_keys(&self) -> cutlass_editor::DragKeys {
        self.drag_keys
    }

    fn snap_threshold(&self) -> Micros {
        if self.snapping && !self.drag_keys.no_snap {
            snap_window(self.pixel_size)
        } else {
            Micros(-1)
        }
    }

    /// The linkage switch. A new project starts on. A folder with no stored
    /// switch and no pairs starts off.
    #[must_use]
    pub fn linkage_enabled(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|session| session.linkage().enabled)
    }

    /// The main-track magnet. A new project starts on, and the choice is saved.
    #[must_use]
    pub fn magnet_enabled(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|session| session.draft().config.maintrack_adsorb)
    }

    /// Turn packing on or off. Turning it on closes gaps on the main lane.
    ///
    /// A locked main lane refuses the switch. One undo restores the clips and the switch.
    pub fn toggle_magnet(&mut self) -> Result<(), ShellError> {
        let request = cutlass_editor::magnet_request(self.session_draft()?)
            .ok_or_else(|| ShellError::Unavailable("the main track is locked".to_owned()))?;
        self.apply(request)
    }

    /// Store the color under every layer. An empty string clears it.
    /// One undo restores the previous color. The canvas size stays.
    pub fn set_canvas_background(&mut self, color: &str) -> Result<(), ShellError> {
        self.apply(Request::SetCanvasBackground {
            color: color.to_owned(),
        })
    }

    /// The label for the project frame rate. An unreadable rate stays at 30.
    pub fn frame_rate_label(&self) -> String {
        let rate = self
            .draft()
            .and_then(Draft::frame_rate)
            .unwrap_or(FrameRate::FPS_30);
        cutlass_editor::rate_label(rate)
    }

    /// Drop frame is a timecode label for 29.97 and 59.94.
    pub fn drop_frame_available(&self) -> bool {
        self.draft()
            .and_then(Draft::frame_rate)
            .is_some_and(cutlass_editor::is_drop_rate)
    }

    /// Whether timecode labels use the drop-frame separator.
    pub fn drop_frame_enabled(&self) -> bool {
        self.draft()
            .is_some_and(|draft| draft.is_drop_frame_timecode)
    }

    /// Step to the next project rate. 29.97 and 59.94 turn drop frame on.
    /// Every other rate turns it off. One undo restores the rate and the label.
    pub fn cycle_frame_rate(&mut self) -> Result<(), ShellError> {
        let current = self.session_draft()?.frame_rate();
        let next = cutlass_editor::next_rate(current);
        let drop_frame = cutlass_editor::is_drop_rate(next);
        self.apply(Request::SetFrameRate {
            fps: cutlass_editor::rate_fps(next),
            drop_frame,
        })
    }

    /// Step to the next canvas shape and store its frame size.
    ///
    /// 1920×1080 is the 16:9 frame, so a new project steps to 9:16.
    /// One undo restores the size and the ratio. The background stays.
    pub fn cycle_canvas(&mut self) -> Result<(), ShellError> {
        let (width, height) = {
            let canvas = &self.session_draft()?.canvas_config;
            (canvas.width, canvas.height)
        };
        let next = cutlass_editor::next_canvas(width, height);
        self.apply(Request::SetCanvasSize {
            width: next.width,
            height: next.height,
            ratio: next.ratio.to_owned(),
        })
    }

    /// The label for the project color space. A stored int outside the five
    /// spaces is shown as that int.
    pub fn color_space_label(&self) -> String {
        let space = self.draft().map(|draft| draft.color_space).unwrap_or(0);
        cutlass_editor::color_space_name(space)
    }

    /// Store the project name. Surrounding whitespace is dropped. An empty
    /// name stays empty, and the window shows Untitled. The same name is not
    /// an undo step. The canvas stays.
    pub fn set_project_name(&mut self, name: &str) -> Result<(), ShellError> {
        let current = self.session_draft()?.name.clone();
        let name = name.trim();
        if current == name {
            return Ok(());
        }
        self.apply(Request::SetProjectName {
            name: name.to_owned(),
        })
    }

    /// Store how the project's sound is mastered, as one undo step; the
    /// same values are no step.
    pub fn set_mastering(
        &mut self,
        ceiling: Option<f32>,
        loudness: Option<f32>,
    ) -> Result<(), ShellError> {
        let stored = &self.session_draft()?.mastering;
        if stored.ceiling == ceiling && stored.loudness == loudness {
            return Ok(());
        }
        self.apply(Request::SetMastering { ceiling, loudness })
    }

    /// Step to the next project color space. One undo restores the previous
    /// space. The preview is not retinted. The canvas and the frame rate stay.
    pub fn cycle_color_space(&mut self) -> Result<(), ShellError> {
        let current = self.session_draft()?.color_space;
        self.apply(Request::SetColorSpace {
            space: cutlass_editor::next_color_space(current),
        })
    }

    /// The settings the project dialog opens with.
    pub fn project_settings(&self) -> Option<cutlass_editor::ProjectSettings> {
        self.draft().map(cutlass_editor::project_settings)
    }

    /// Save the project dialog: what changed is one undo step, and nothing
    /// changed is no step.
    pub fn save_project_settings(
        &mut self,
        settings: &cutlass_editor::ProjectSettings,
    ) -> Result<(), ShellError> {
        let requests = cutlass_editor::project_requests(self.session_draft()?, settings)
            .map_err(ShellError::Edit)?;
        if requests.is_empty() {
            return Ok(());
        }
        self.apply_requests(&requests)
    }

    /// Turn the drop-frame timecode label on or off. The frame rate stays.
    /// One undo restores the label.
    pub fn toggle_drop_frame(&mut self) -> Result<(), ShellError> {
        let on = self.session_draft()?.is_drop_frame_timecode;
        self.apply(Request::SetDropFrame { on: !on })
    }

    /// Turn follow on or off. Stored pairs stay either way. This is not an undo step.
    pub fn toggle_linkage(&mut self) -> Result<(), ShellError> {
        let session = self.session.as_mut().ok_or(ShellError::NoProject)?;
        let mut settings = session.linkage();
        settings.enabled = !settings.enabled;
        session.set_linkage(settings);
        Ok(())
    }

    /// The kinds of clip that move or go with the main-track clip they are
    /// linked to. `None` with no project open.
    #[must_use]
    pub fn linkage_kinds(&self) -> Option<KindSwitches> {
        self.session
            .as_ref()
            .map(|session| session.linkage().follow)
    }

    /// Choose the kinds that move, are cut, and are deleted with their
    /// main-track clip. The linkage switch and the stored pairs stay; a
    /// kind turned off just stays where it is. This is not an undo step.
    pub fn set_linkage_kinds(&mut self, kinds: KindSwitches) -> Result<(), ShellError> {
        let session = self.session.as_mut().ok_or(ShellError::NoProject)?;
        let mut settings = session.linkage();
        settings.follow = kinds;
        settings.cut = kinds;
        session.set_linkage(settings);
        Ok(())
    }

    /// Timeline time for a pixel measured from the left of the lanes.
    #[must_use]
    pub fn lane_time_at(&self, x_in_view: f64) -> Option<Micros> {
        let x = self.time_zero_x(x_in_view);
        if !self.pixel_size.is_finite() || self.pixel_size <= 0.0 || !x.is_finite() {
            return None;
        }
        let micros = (x / self.pixel_size).round();
        if !(0.0..=i64::MAX as f64).contains(&micros) {
            return None;
        }
        Some(Micros(micros as i64))
    }

    pub fn inspection(&self) -> Option<Inspection> {
        let draft = self.draft()?;
        let id = self.selected()?;
        let (segment, locked) = locate(draft, id)?;
        let (material, text, words) = material_label(draft, &segment.material_id);
        let (text_size, text_color, text_align, letter_spacing, line_spacing, line_width, font) =
            text_style(draft, &segment.material_id);
        // A keyed text style shows its value where the playhead is.
        let styled = |key: cutlass_model::TextStyleKey, stored: f64| {
            text_style_now(draft, segment, self.playhead, key).unwrap_or(stored)
        };
        let text_size = styled(cutlass_model::TextStyleKey::Size, text_size);
        let letter_spacing = styled(cutlass_model::TextStyleKey::LetterSpacing, letter_spacing);
        let line_spacing = styled(cutlass_model::TextStyleKey::LineSpacing, line_spacing);
        let line_width = styled(cutlass_model::TextStyleKey::LineWidth, line_width);
        // A keyed clip shows its pose where the playhead is.
        let keyed = cutlass_editor::keyed_pose(draft, id, self.playhead).map(|(_, pose)| pose);
        // Keyed, each axis shows its keyed value with uniform scale off.
        let (scale_x, scale_y) =
            keyed.map_or(picture_scale(segment), |pose| match cutlass_model::clip_at(
                segment,
                &draft.keyframe_graph_list,
                self.playhead,
            ) {
                Some((clip, uniform)) if !uniform.on => (clip.scale.x, clip.scale.y),
                _ => (pose.scale, pose.scale),
            });
        Some(Inspection {
            segment_id: segment.id.clone(),
            start: segment.target.start,
            duration: segment.target.duration,
            speed: segment.speed,
            // A keyed setting shows its value where the playhead is.
            volume: cutlass_model::sample(
                &segment.common_keyframes,
                &draft.keyframe_graph_list,
                &[cutlass_model::VOLUME_KEY, "volume"],
                self.playhead.0.saturating_sub(segment.target.start.0),
            )
            .flatten()
            .unwrap_or(segment.volume),
            scale_x,
            scale_y,
            uniform_scale: segment.uniform_scale.on,
            blend_on: !segment.blend_off,
            move_blur: segment.move_blur,
            rotation: keyed.map_or(segment.clip.rotation, |pose| pose.rotation),
            transform_x: keyed.map_or(segment.clip.transform.x, |pose| pose.x),
            transform_y: keyed.map_or(segment.clip.transform.y, |pose| pose.y),
            opacity: cutlass_model::sample(
                &segment.common_keyframes,
                &draft.keyframe_graph_list,
                &cutlass_model::OPACITY_KEYS,
                self.playhead.0.saturating_sub(segment.target.start.0),
            )
            .flatten()
            .unwrap_or(segment.clip.alpha),
            text_size,
            // Keyed letters show their color where the playhead is.
            text_color: cutlass_model::text_color_at(
                segment,
                &draft.keyframe_graph_list,
                self.playhead,
            )
            .map_or(text_color, inspector::rgb_hex),
            text_align,
            text_pattern: draft
                .materials
                .texts
                .iter()
                .find(|text| text.id == segment.material_id)
                .map(cutlass_session::TextPattern::of)
                .unwrap_or_default(),
            letter_spacing,
            line_spacing,
            line_width,
            font,
            // A keyed canvas color shows where the playhead is.
            letterbox: cutlass_model::hex_color_at(
                segment,
                &draft.keyframe_graph_list,
                &cutlass_model::CANVAS_COLOR_KEYS,
                self.playhead,
            )
            .filter(|_| !letterbox_color(draft, segment).is_empty())
            .unwrap_or_else(|| letterbox_color(draft, segment)),
            // The mode kept while the Blend switch is off, too.
            blend: cutlass_effects::stored_blend(draft, segment)
                .unwrap_or(cutlass_effects::BlendMode::SourceOver),
            // Keyed sliders show their value where the playhead is.
            adjust: cutlass_effects::keyed_adjust(
                cutlass_effects::segment_adjust(draft, segment),
                segment,
                &draft.keyframe_graph_list,
                self.playhead,
            ),
            grade: cutlass_effects::keyed_grade(
                cutlass_effects::segment_grade(draft, segment),
                segment,
                &draft.keyframe_graph_list,
                self.playhead,
            ),
            // A keyed LUT intensity and chroma key show where the playhead is.
            lut_skin: cutlass_effects::segment_lut(draft, segment)
                .is_some_and(|lut| lut.protect_skin),
            correction: cutlass_effects::segment_correction(draft, segment)
                .map(|correction| correction.intensity),
            lut: cutlass_effects::segment_lut(draft, segment).map(|lut| {
                let strength = cutlass_effects::keyed_unit(
                    segment,
                    &draft.keyframe_graph_list,
                    &cutlass_model::LUT_STRENGTH_KEYS,
                    self.playhead,
                )
                .unwrap_or(lut.strength);
                (lut.name, strength)
            }),
            chroma: cutlass_effects::segment_colour_at(draft, segment, self.playhead).chroma,
            mask: cutlass_effects::segment_mask(draft, segment)
                .map(|mask| mask.at(segment, &draft.keyframe_graph_list, self.playhead)),
            selected: cutlass_effects::segment_has_selection(draft, segment),
            color_mask: cutlass_effects::segment_color_mask(draft, segment),
            speed_curve: speed_curve(draft, segment),
            change_pitch: segment.is_tone_modify,
            fade_in: fade_durations(draft, segment).0,
            fade_out: fade_durations(draft, segment).1,
            material,
            text,
            words,
            caption_style: match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => text.caption_style.clone(),
                _ => String::new(),
            },
            caption_keywords: match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => text.caption_keywords.clone(),
                _ => Vec::new(),
            },
            caption_stagger_ms: match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => text.caption_stagger_ms,
                _ => 0,
            },
            caption_accent: match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => text.caption_accent.clone(),
                _ => String::new(),
            },
            caption_style_accent: match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => {
                    cutlass_captions::caption_style(&text.caption_style)
                        .and_then(|style| style.accent())
                        .map(inspector::rgb_hex)
                        .unwrap_or_default()
                }
                _ => String::new(),
            },
            locked,
        })
    }

    /// Set the selected clip's volume; with volume keys, key it at the
    /// playhead instead.
    pub fn set_volume(&mut self, volume: f64) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        if volume.is_finite()
            && volume >= 0.0
            && let Some(key) = self.key_setting_here(KeyedSetting::Volume, vec![volume])
        {
            return self.apply(key);
        }
        self.apply(Request::SetVolume { segment_id, volume })
    }

    pub fn set_speed(&mut self, speed: f64) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetConstantSpeed {
            segment_id: segment_id.clone(),
            speed,
        })?;
        self.speed_changed(segment_id);
        Ok(())
    }

    /// Run the selected clip on the speed curve `points`, `x` the share of
    /// the source and `y` the speed there. Its length follows the curve.
    pub fn set_speed_curve(
        &mut self,
        points: &[cutlass_model::SpeedPoint],
    ) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        let speed_id = MaterialId::new(self.fresh("speed"));
        self.apply(Request::SetCurveSpeed {
            segment_id: segment_id.clone(),
            speed_id,
            points: points.to_vec(),
            ease: false,
        })?;
        self.speed_changed(segment_id);
        Ok(())
    }

    /// Let the selected clip's pitch follow its speed, or keep it.
    pub fn set_change_pitch(&mut self, on: bool) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetChangePitch { segment_id, on })
    }

    fn selected_video(&self) -> Option<&MaterialVideo> {
        let draft = self.draft()?;
        let id = self.selected()?;
        let (segment, _) = locate(draft, id)?;
        match draft.materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Video(video)) => Some(video),
            _ => None,
        }
    }

    /// The selected clip is a video that is not already a still, so Freeze
    /// can put a still of one of its frames into the timeline.
    #[must_use]
    pub fn freeze_enabled(&self) -> bool {
        self.selected_video()
            .is_some_and(|video| video.freeze.is_none() && video.kind != "photo")
    }

    /// Put a still of the frame under the playhead into the timeline at the
    /// playhead, for [`cutlass_eval::FREEZE_DURATION`]. The clip is split
    /// around it and later clips on its row move right; near the clip's
    /// edge the still goes beside it instead. The still is selected. One
    /// undo takes it out and puts the clip back together.
    pub fn freeze_frame(&mut self) -> Result<(), ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let point = cutlass_eval::freeze_point(self.session_draft()?, &segment_id, self.playhead)
            .map_err(|miss| {
            ShellError::Unavailable(
                match miss {
                    cutlass_eval::FreezeMiss::UnknownSegment => "the clip is not on the timeline",
                    cutlass_eval::FreezeMiss::NotVideo => "a freeze belongs on video",
                    cutlass_eval::FreezeMiss::NoFrame => "the clip has no frame to hold",
                    cutlass_eval::FreezeMiss::Outside => "move the playhead onto the clip",
                    cutlass_eval::FreezeMiss::AlreadyHeld => "the clip is already a still",
                }
                .to_owned(),
            )
        })?;
        self.refuse_locked(&segment_id)?;
        let (stored, written) = self.save_freeze_image(&segment_id, &point.freeze)?;
        let mut ids = FreshIds::new(self.session_draft()?, self.next_id);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let requests = cutlass_editor::freeze_requests(
            self.session_draft()?,
            &segment_id,
            point.at,
            point.freeze,
            stored,
            cutlass_eval::FREEZE_DURATION,
            &mut fresh,
        );
        let next_id = ids.next;
        self.next_id = next_id;
        let mut written = CopyGuard(Some(written));
        let requests = requests
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        let still = requests.iter().rev().find_map(|request| match request {
            Request::Place { segment, .. } => Some(segment.id.clone()),
            _ => None,
        });
        self.apply_requests(&requests)?;
        written.keep();
        self.select(still);
        Ok(())
    }

    /// Decode the frame `freeze` holds and save it as a PNG in the
    /// project's `Resources` folder, named after the clip and the frame's
    /// time. Returns the picture as the draft stores it and the file
    /// written.
    fn save_freeze_image(
        &self,
        segment_id: &SegmentId,
        freeze: &FreezeInfo,
    ) -> Result<(cutlass_editor::FreezeImage, PathBuf), ShellError> {
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        let unreadable =
            || ShellError::Unavailable("the clip's frame could not be read".to_owned());
        let source = self
            .media_file(Some(&freeze.source_material_path))
            .ok_or_else(unreadable)?;
        let image =
            cutlass_eval::freeze_image(&self.readers, &self.encoders, &source, freeze.timestamp)
                .ok_or_else(unreadable)?;
        let resources = project.join("Resources");
        std::fs::create_dir_all(&resources).map_err(|error| ShellError::Io(error.to_string()))?;
        let name = freeze_file_name(segment_id, freeze.timestamp);
        let destination = unique_file(&resources, std::ffi::OsStr::new(&name))?;
        std::fs::write(&destination, &image.png)
            .map_err(|error| ShellError::Io(error.to_string()))?;
        let stored = destination
            .file_name()
            .map(|file| format!("Resources/{}", file.to_string_lossy()))
            .ok_or_else(|| ShellError::Io("the still has no name".to_owned()))?;
        let size = |side: u32| i32::try_from(side).unwrap_or(i32::MAX);
        Ok((
            cutlass_editor::FreezeImage {
                path: stored,
                width: size(image.width),
                height: size(image.height),
            },
            destination,
        ))
    }

    /// The selected clip is a picture or a sound, so Reverse can flip it.
    #[must_use]
    pub fn reverse_enabled(&self) -> bool {
        let Some(draft) = self.draft() else {
            return false;
        };
        let Some(segment) = self.selected_segment() else {
            return false;
        };
        matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(_) | MaterialRef::Audio(_))
        )
    }

    /// The selected picture or sound plays backward.
    #[must_use]
    pub fn reversed(&self) -> bool {
        self.reverse_enabled()
            && self
                .selected_segment()
                .is_some_and(|segment| segment.reverse)
    }

    /// Play the selected clip backward through its own file. A second click
    /// plays it forward. The clip stays where it is. One undo restores the direction.
    pub fn toggle_reverse(&mut self) -> Result<(), ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let reverse = {
            let draft = self.session_draft()?;
            let (segment, _) = locate(draft, &segment_id).ok_or_else(|| {
                ShellError::Unavailable("the clip is not on the timeline".to_owned())
            })?;
            let reversible = matches!(
                draft.materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Video(_) | MaterialRef::Audio(_))
            );
            if !reversible {
                return Err(ShellError::Unavailable(
                    "reverse belongs on a picture or a sound".to_owned(),
                ));
            }
            !segment.reverse
        };
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetReverse {
            segment_id,
            reverse,
            path: String::new(),
        })
    }

    /// The selected clip is a picture that can flip left to right.
    #[must_use]
    pub fn mirror_enabled(&self) -> bool {
        self.selection_can_turn()
    }

    /// The selected picture is flipped left to right.
    #[must_use]
    pub fn mirrored(&self) -> bool {
        self.mirror_enabled()
            && self
                .selected_segment()
                .is_some_and(|segment| segment.clip.flip.horizontal)
    }

    /// Flip the selected picture left to right. A second click restores it.
    /// The clip stays where it is. One undo restores the previous direction.
    pub fn toggle_mirror(&mut self) -> Result<(), ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let horizontal = {
            let draft = self.session_draft()?;
            let Some((segment, kind)) = placed(draft, &segment_id) else {
                return Err(ShellError::Unavailable(
                    "the clip is not on the timeline".to_owned(),
                ));
            };
            if !cutlass_editor::can_turn(draft, segment, kind) {
                return Err(ShellError::Unavailable(
                    "a mirror belongs on a picture".to_owned(),
                ));
            }
            !segment.clip.flip.horizontal
        };
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetMirror {
            segment_id,
            horizontal,
        })
    }

    /// The selected picture is flipped top to bottom.
    #[must_use]
    pub fn flipped(&self) -> bool {
        self.mirror_enabled()
            && self
                .selected_segment()
                .is_some_and(|segment| segment.clip.flip.vertical)
    }

    /// Flip the selected picture top to bottom. A second click restores it.
    /// The clip stays where it is. One undo restores the previous direction.
    pub fn toggle_vertical_flip(&mut self) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a flip belongs on a picture")?;
        let vertical = self
            .selected_segment()
            .map(|segment| !segment.clip.flip.vertical)
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetVerticalFlip {
            segment_id,
            vertical,
        })
    }

    /// The selected clip is a picture that can turn.
    #[must_use]
    pub fn rotate_enabled(&self) -> bool {
        self.selection_can_turn()
    }

    /// The selected picture is turned away from its stored upright angle.
    #[must_use]
    pub fn rotated(&self) -> bool {
        self.rotate_enabled()
            && self
                .selected_segment()
                .is_some_and(|segment| segment.clip.rotation.rem_euclid(360.0) != 0.0)
    }

    /// Turn the selected picture clockwise by a quarter turn. Four clicks
    /// bring it upright. The clip stays where it is. One undo restores the angle.
    pub fn turn_clockwise(&mut self) -> Result<(), ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let degrees = {
            let draft = self.session_draft()?;
            let Some((segment, kind)) = placed(draft, &segment_id) else {
                return Err(ShellError::Unavailable(
                    "the clip is not on the timeline".to_owned(),
                ));
            };
            if !cutlass_editor::can_turn(draft, segment, kind) {
                return Err(ShellError::Unavailable(
                    "a rotate belongs on a picture".to_owned(),
                ));
            }
            clockwise_quarter(segment.clip.rotation)
        };
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetRotation {
            segment_id,
            degrees,
        })
    }

    /// The selected clip is a video or a composition, so Crop can inset it.
    #[must_use]
    pub fn crop_enabled(&self) -> bool {
        let Some(draft) = self.draft() else {
            return false;
        };
        let Some(segment) = self.selected_segment() else {
            return false;
        };
        stored_crop(draft, segment).is_some()
    }

    /// The selected picture is keeping less than the whole frame.
    #[must_use]
    pub fn cropped(&self) -> bool {
        let Some(draft) = self.draft() else {
            return false;
        };
        let Some(segment) = self.selected_segment() else {
            return false;
        };
        stored_crop(draft, segment).is_some_and(|crop| crop != Crop::default())
    }

    /// Keep the middle of the selected picture. A second click restores the
    /// whole frame. The clip stays where it is. One undo restores the quad.
    ///
    /// The quad is stored on the video, or on the compound. Another clip that
    /// uses that same material keeps the same middle.
    pub fn toggle_crop(&mut self) -> Result<(), ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let crop = {
            let draft = self.session_draft()?;
            let Some((segment, _)) = placed(draft, &segment_id) else {
                return Err(ShellError::Unavailable(
                    "the clip is not on the timeline".to_owned(),
                ));
            };
            let Some(current) = stored_crop(draft, segment) else {
                return Err(ShellError::Unavailable(
                    "a crop belongs on a picture".to_owned(),
                ));
            };
            if current == Crop::default() {
                center_crop()
            } else {
                Crop::default()
            }
        };
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetCrop { segment_id, crop })
    }

    /// Store the color around the fitted picture. An empty string uses the
    /// project color. One undo restores the previous color. The crop stays.
    pub fn set_letterbox(&mut self, color: &str) -> Result<(), ShellError> {
        let segment_id = self.letterbox_segment()?;
        self.refuse_locked(&segment_id)?;
        let canvas_id = MaterialId::new(self.fresh("canvas"));
        let mut requests = vec![Request::SetLetterbox {
            segment_id,
            color: color.to_owned(),
            canvas_id,
        }];
        // A keyed color plays its keys, so a new one keys it here.
        if !color.is_empty()
            && let Some(key) = self.key_setting_here(
                KeyedSetting::CanvasColor,
                inspector::unit_rgb(color).to_vec(),
            )
        {
            requests.push(key);
        }
        self.apply_requests(&requests)
    }

    /// Give every movie or compound clip on the selected clip's row the
    /// selected clip's canvas colour, as one undo step. Clips on a locked
    /// row stay as they are.
    pub fn apply_letterbox_to_all(&mut self) -> Result<(), ShellError> {
        let from = self.letterbox_segment()?;
        let draft = self.session_draft()?;
        let color = self
            .inspection()
            .map(|inspection| inspection.letterbox)
            .unwrap_or_default();
        let targets: Vec<SegmentId> = row_of(draft, &from)
            .filter(|track| !bit(track.attribute, TrackAttribute::LOCK))
            .into_iter()
            .flat_map(|track| &track.segments)
            .filter(|segment| {
                matches!(
                    draft.materials.get(segment.material_id.as_str()),
                    Some(MaterialRef::Video(_) | MaterialRef::Draft(_))
                )
            })
            .map(|segment| segment.id.clone())
            .collect();
        let mut requests = Vec::with_capacity(targets.len());
        for segment_id in targets {
            let canvas_id = MaterialId::new(self.fresh("canvas"));
            requests.push(Request::SetLetterbox {
                segment_id,
                color: color.clone(),
                canvas_id,
            });
        }
        let count = requests.len();
        self.apply_requests(&requests)?;
        self.set_notice(clips_took(count, "the canvas colour"));
        Ok(())
    }

    fn letterbox_segment(&self) -> Result<SegmentId, ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let draft = self.session_draft()?;
        let Some((segment, _)) = placed(draft, &segment_id) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        if stored_crop(draft, segment).is_none() {
            return Err(ShellError::Unavailable(
                "a letterbox belongs on a picture".to_owned(),
            ));
        }
        Ok(segment_id)
    }

    /// The selected clip is a picture or a sound, so Transcribe can hear it.
    #[must_use]
    pub fn transcribe_enabled(&self) -> bool {
        let Some(draft) = self.draft() else {
            return false;
        };
        let Some(segment) = self.selected_segment() else {
            return false;
        };
        // A picture whose sound was extracted has nothing to hear, and
        // neither has one whose file carries no sound.
        if self.recover_audio_enabled() || self.selected_video_has_sound() == Some(false) {
            return false;
        }
        matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(_) | MaterialRef::Audio(_))
        )
    }

    /// Hear the selected clip and place the words on a text track, lined up
    /// with that clip. One undo removes the caption. The local speech model
    /// runs as a job; the caption lands when it finishes, unless the clip
    /// changed meanwhile.
    pub fn transcribe(&mut self) -> Result<(), ShellError> {
        let choice = self.speech_choice();
        self.transcribe_as(choice.0, choice.1)
    }

    /// [`Self::transcribe`] with speech model `model`, told `language`, or
    /// with `None` left to tell it: one caption's choice, whatever the
    /// settings say. A language the model does not hear is left out.
    pub fn transcribe_as(
        &mut self,
        model: &'static cutlass_speech::model::SpeechModel,
        language: Option<String>,
    ) -> Result<(), ShellError> {
        let clip = self.selected_speech()?;
        let language = language.filter(|code| model.multilingual() && model.hears(code));
        self.hear_job(
            "Transcribe",
            clip,
            (model, language),
            |shell, clip, words, heard| shell.write_caption(clip, words, &heard),
        )
    }

    /// The selected caption was heard from a clip still on the timeline, so
    /// Re-run captions can hear it again.
    #[must_use]
    pub fn rerun_caption_enabled(&self) -> bool {
        self.rerun_target().is_ok()
    }

    /// Hear the clip the selected caption was heard from again and give the
    /// caption the new words, keeping its look. One undo restores the old
    /// words. The local speech model runs as a job: the model and language
    /// the caption records, else the ones the settings choose.
    pub fn rerun_caption(&mut self) -> Result<(), ShellError> {
        let (caption, clip) = self.rerun_target()?;
        let choice = self.rerun_choice(&caption);
        self.hear_job(
            "Re-run captions",
            clip,
            choice,
            move |shell, clip, words, heard| shell.write_rerun(&caption, clip, &words, &heard),
        )
    }

    /// The speech model and language caption `caption` records hearing
    /// its words with; the settings' choice for what it does not record, or
    /// records with a model this build does not know.
    fn rerun_choice(
        &self,
        caption: &SegmentId,
    ) -> (&'static cutlass_speech::model::SpeechModel, Option<String>) {
        let chosen = self.speech_choice();
        let Some(text) = self.session_draft().ok().and_then(|draft| {
            let (segment, _) = placed(draft, caption)?;
            match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => Some(text.clone()),
                _ => None,
            }
        }) else {
            return chosen;
        };
        let Some(model) = cutlass_speech::model::find(&text.speech_model) else {
            return chosen;
        };
        let language = text
            .language
            .get()
            .filter(|code| model.multilingual() && model.hears(code))
            .cloned();
        (model, language)
    }

    /// Hear `clip` as a job with `choice`, the speech model and the
    /// language to tell it, then `land` the words and what heard them,
    /// unless the clip changed meanwhile.
    fn hear_job(
        &mut self,
        label: &str,
        clip: HeardClip,
        choice: (&'static cutlass_speech::model::SpeechModel, Option<String>),
        land: impl FnOnce(&mut Shell, &HeardClip, WordColumns, HeardBy) -> Result<(), ShellError>
        + Send
        + 'static,
    ) -> Result<(), ShellError> {
        // The draft keeps a copied file's path inside the project folder.
        let file = self.sound_file(&clip.path)?;
        self.refuse_busy()?;
        let (model, language) = choice;
        let loaded = self.take_speech(model)?;
        let readers = self.readers.clone();
        self.start_job(label, move |progress| {
            let recognizer = load_speech(loaded, model, language.as_deref(), progress);
            let (recognizer, words) = match recognizer {
                Ok(recognizer) => {
                    progress.stage("Listening");
                    let words = heard_words(
                        &recognizer,
                        &mut cutlass_speech::MediaSource::new(&readers, &file),
                        &clip,
                    )
                    .map(|words| (words, heard_by(&recognizer)));
                    (Some(recognizer), words)
                }
                Err(error) => (None, Err(error)),
            };
            Box::new(move |shell: &mut Shell| {
                if recognizer.is_some() {
                    shell.speech.replace(recognizer);
                }
                let (words, heard) = words?;
                shell.still_heard(&clip)?;
                land(shell, &clip, words, heard)
            })
        })
    }

    /// The selected caption and the clip it was heard from.
    fn rerun_target(&self) -> Result<(SegmentId, HeardClip), ShellError> {
        let caption = self.text_segment()?;
        self.refuse_locked(&caption)?;
        let draft = self.session_draft()?;
        let source = cutlass_transcription::caption_source(draft, &caption).map_err(heard_error)?;
        Ok((caption, self.heard_clip(&source)?))
    }

    fn write_rerun(
        &mut self,
        caption: &SegmentId,
        clip: &HeardClip,
        words: &WordColumns,
        heard: &HeardBy,
    ) -> Result<(), ShellError> {
        let face = self.face.name().to_owned();
        let mut ids = FreshIds::new(self.session_draft()?, self.next_id);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let requests = cutlass_transcription::rerun_requests(
            self.session_draft()?,
            caption,
            clip,
            words,
            &face,
            heard,
            &mut fresh,
        )
        .map_err(heard_error);
        let next_id = ids.next;
        self.next_id = next_id;
        let requests = requests?;
        // The re-run lines replace the selected caption: the one now under
        // its start is selected.
        let start = self
            .session_draft()
            .ok()
            .and_then(|draft| placed(draft, caption).map(|(segment, _)| segment.target.start));
        self.apply_requests(&requests)?;
        let lines = match requests.first() {
            Some(Request::RecaptionClip { lines, .. }) => lines.clone(),
            _ => Vec::new(),
        };
        let picked = lines
            .iter()
            .rev()
            .find(|line| start.is_some_and(|start| line.target.start <= start))
            .or_else(|| lines.first())
            .map(|line| line.segment_id.clone());
        if picked.is_some() {
            self.select(picked);
        }
        Ok(())
    }

    /// The clip a transcript was heard from is still the same length and
    /// speed, so the words still line up with it.
    fn still_heard(&self, heard: &HeardClip) -> Result<(), ShellError> {
        let now = self.heard_clip(&heard.source_id)?;
        if !cutlass_speech::same_sound(heard, &now) {
            return Err(ShellError::Unavailable(
                "the clip changed while it was heard".to_owned(),
            ));
        }
        Ok(())
    }

    /// Refuse a second job while one runs, or is still stopping.
    fn refuse_busy(&self) -> Result<(), ShellError> {
        match &self.job {
            Some(running) => Err(ShellError::Unavailable(format!(
                "{} is still running",
                running.job.view().label
            ))),
            None => Ok(()),
        }
    }

    /// Run `work` on its own thread. Its landing runs at a later
    /// [`Self::poll_job`], in the project it was started in.
    pub(crate) fn start_job(
        &mut self,
        label: &str,
        work: impl FnOnce(&crate::jobs::Progress) -> Landing + Send + 'static,
    ) -> Result<(), ShellError> {
        self.refuse_busy()?;
        let job = crate::jobs::Job::start(label, work)
            .map_err(|_| ShellError::Unavailable(format!("{label} could not start")))?;
        self.job = Some(RunningJob {
            job,
            project: self.path.clone(),
            stopping: false,
        });
        Ok(())
    }

    /// The job running now, for the window to show. A cancelled job says
    /// so until its thread has stopped.
    pub fn job(&self) -> Option<crate::jobs::JobView> {
        self.job.as_ref().map(|running| {
            let mut view = running.job.view();
            if running.stopping {
                "Stopping".clone_into(&mut view.stage);
                view.fraction = None;
                view.left = None;
            }
            view
        })
    }

    /// Ask the running job to stop. Whatever it was making is dropped; the
    /// job stays until its thread ends, so a new one waits for it.
    pub fn cancel_job(&mut self) {
        if let Some(running) = self.job.as_mut() {
            cutlass_logger::info!("job {} cancel asked", running.job.view().label);
            running.job.cancel();
            running.stopping = true;
        }
    }

    /// Land the job if it finished. True while one still runs.
    pub fn poll_job(&mut self) -> bool {
        let Some(running) = self.job.as_ref() else {
            self.sweep_mattes();
            return self.job.is_some();
        };
        let landing = match running.job.poll() {
            crate::jobs::Poll::Running => return true,
            crate::jobs::Poll::Finished(landing) => Some(landing),
            crate::jobs::Poll::Lost => None,
        };
        let label = running.job.view().label;
        let elapsed = running.job.elapsed();
        let same_project = running.project == self.path;
        let stopping = running.stopping;
        self.job = None;
        // Another clip may still lack its matte.
        self.matte_swept = None;
        let result = match landing {
            _ if stopping => Ok(()),
            Some(_) if !same_project => Err(ShellError::Unavailable(format!(
                "{label} finished after its project closed"
            ))),
            Some(landing) => landing(self),
            None => Err(ShellError::Unavailable(format!(
                "{label} stopped unexpectedly"
            ))),
        };
        match &result {
            Ok(()) if stopping => {
                cutlass_logger::info!("job {label} cancelled after {elapsed:.1?}");
            }
            Ok(()) => cutlass_logger::info!("job {label} finished in {elapsed:.1?}"),
            Err(error) => {
                cutlass_logger::error!("job {label} failed after {elapsed:.1?}: {error}");
            }
        }
        if let Err(error) = result {
            self.notice_error(&error);
        }
        if stopping {
            self.waiting_imports.clear();
        } else if let Some(next) = self.waiting_imports.pop_front() {
            if let Err(error) = self.start_import(&next) {
                self.waiting_imports.clear();
                self.notice_error(&error);
            }
            return self.job.is_some();
        }
        false
    }

    /// What files dropped on the window do: a project folder opens, and
    /// files go into the open project one import after another.
    pub fn drop_files(&mut self, paths: &[PathBuf]) -> Result<(), ShellError> {
        let Some(first) = paths.first() else {
            return Ok(());
        };
        if first.is_dir() && cutlass_store::listed_project(first).is_some() {
            return self.open_folder(first);
        }
        if self.path.is_none() {
            return Err(ShellError::Unavailable(
                "open a project to import into first".to_owned(),
            ));
        }
        let files: Vec<PathBuf> = paths
            .iter()
            .filter(|path| path.is_file())
            .cloned()
            .collect();
        if files.is_empty() {
            return Err(ShellError::Unavailable(
                "only files and project folders can be dropped".to_owned(),
            ));
        }
        self.waiting_imports.extend(files);
        if self.job.is_none()
            && let Some(next) = self.waiting_imports.pop_front()
        {
            let started = self.start_import(&next);
            if started.is_err() {
                self.waiting_imports.clear();
            }
            return started;
        }
        Ok(())
    }

    /// Hear `source` with `recognizer` and place the caption. Tests pass a
    /// stand-in so they do not load the speech model.
    #[cfg(test)]
    fn transcribe_with(
        &mut self,
        recognizer: &dyn Recognizer,
        source: &mut dyn PcmSource,
    ) -> Result<(), ShellError> {
        self.transcribe_heard_with(recognizer, source, &HeardBy::default())
    }

    /// [`Self::transcribe_with`], recording `heard` on the caption.
    #[cfg(test)]
    fn transcribe_heard_with(
        &mut self,
        recognizer: &dyn Recognizer,
        source: &mut dyn PcmSource,
        heard: &HeardBy,
    ) -> Result<(), ShellError> {
        let clip = self.selected_speech()?;
        let words = heard_words(recognizer, source, &clip)?;
        self.write_caption(&clip, words, heard)
    }

    /// Hear the selected caption's clip again with `recognizer`. Tests pass
    /// a stand-in so they do not load the speech model.
    #[cfg(test)]
    fn rerun_caption_with(
        &mut self,
        recognizer: &dyn Recognizer,
        source: &mut dyn PcmSource,
    ) -> Result<(), ShellError> {
        let (caption, clip) = self.rerun_target()?;
        let words = heard_words(recognizer, source, &clip)?;
        self.write_rerun(&caption, &clip, &words, &HeardBy::default())
    }

    fn selected_speech(&self) -> Result<HeardClip, ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        self.refuse_locked(&segment_id)?;
        self.heard_clip(&segment_id)
    }

    /// The sound of clip `segment_id`, and how it maps onto the timeline.
    fn heard_clip(&self, segment_id: &SegmentId) -> Result<HeardClip, ShellError> {
        cutlass_transcription::heard_clip(self.session_draft()?, segment_id).map_err(heard_error)
    }

    fn write_caption(
        &mut self,
        clip: &HeardClip,
        words: WordColumns,
        heard: &HeardBy,
    ) -> Result<(), ShellError> {
        let mut ids = FreshIds::new(self.session_draft()?, self.next_id);
        let mut fresh = |prefix: &str| ids.make(prefix);
        // One caption clip per line, back to back, as one undo step.
        // Captions are set in the shell's face, as a new title is.
        let face = self.face.name().to_owned();
        let requests =
            caption_requests(self.session_draft()?, clip, words, &face, heard, &mut fresh)
                .map_err(heard_error);
        let next_id = ids.next;
        self.next_id = next_id;
        self.apply_requests(&requests?)
    }

    /// The selected clip is a video whose file carries sound, so that
    /// sound can be placed on its own clip. A picture, or a movie recorded
    /// with no sound, has none to extract.
    #[must_use]
    pub fn extract_audio_enabled(&self) -> bool {
        self.selected_video().is_some() && self.selected_video_has_sound() != Some(false)
    }

    /// What the selected clips are between them, for the menu several
    /// clips share.
    #[must_use]
    pub fn selection_mix(&self) -> SelectionMix {
        let mut mix = SelectionMix::default();
        let Some(draft) = self.draft() else {
            return mix;
        };
        for track in &draft.tracks {
            for segment in &track.segments {
                if !self.selection.contains(&segment.id) {
                    continue;
                }
                let material = draft.materials.get(segment.material_id.as_str());
                mix.compound |= matches!(material, Some(MaterialRef::Draft(_)));
                mix.sound |= match material {
                    Some(MaterialRef::Audio(_)) => true,
                    Some(MaterialRef::Video(video)) => {
                        !cutlass_engine::original_sound_is_separate(draft, segment)
                            && self.video_has_sound(video) != Some(false)
                            && video.kind != "photo"
                    }
                    _ => false,
                };
            }
        }
        mix
    }

    /// Whether the selected video's file carries sound. `None` when no
    /// video is selected or the file cannot be read, so nothing is ruled
    /// out on a guess. The file is read once and remembered.
    fn selected_video_has_sound(&self) -> Option<bool> {
        self.video_has_sound(self.selected_video()?)
    }

    fn video_has_sound(&self, video: &MaterialVideo) -> Option<bool> {
        let file = self.sound_file(&video.path).ok()?;
        if let Some(known) = self.sound_known.borrow().get(&file) {
            return Some(*known);
        }
        let heard = self.readers.carries_sound(&file).ok()?;
        self.sound_known.borrow_mut().insert(file, heard);
        Some(heard)
    }

    /// The selected video's own sound was extracted, so Recover audio can
    /// give it back.
    #[must_use]
    pub fn recover_audio_enabled(&self) -> bool {
        let (Some(draft), Some(segment)) = (self.draft(), self.selected_segment()) else {
            return false;
        };
        cutlass_engine::original_sound_is_separate(draft, segment)
    }

    /// Give the selected video its own sound back, and take the clip that
    /// sound was extracted to off the timeline when it is still there. One
    /// undo step.
    pub fn recover_audio(&mut self) -> Result<(), ShellError> {
        let segment_id = self
            .selected()
            .cloned()
            .ok_or_else(|| ShellError::Unavailable("nothing is selected".to_owned()))?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::RecoverAudio { segment_id })?;
        self.set_notice("The clip has its sound again".to_owned());
        Ok(())
    }

    /// Place the selected video's sound on an audio track, lined up with that
    /// clip. One undo removes the sound. The window checks the file first.
    pub fn extract_audio(&mut self) -> Result<(), ShellError> {
        let segment_id = self.extract_segment()?;
        let path = {
            let draft = self.session_draft()?;
            let (segment, _) = locate(draft, &segment_id).ok_or_else(|| {
                ShellError::Unavailable("the clip is not on the timeline".to_owned())
            })?;
            let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str())
            else {
                return Err(ShellError::Unavailable(
                    "an extract belongs on video".to_owned(),
                ));
            };
            if segment.reverse && !video.reverse_path.is_empty() {
                video.reverse_path.clone()
            } else {
                video.path.clone()
            }
        };
        let file = self.sound_file(&path)?;
        let heard = self.readers.carries_sound(&file).map_err(|_| {
            ShellError::Unavailable("the clip's sound could not be read".to_owned())
        })?;
        if !heard {
            return Err(ShellError::Unavailable("the clip has no sound".to_owned()));
        }
        self.place_extracted(&segment_id)
    }

    /// Place the selected video's sound without opening the file. Tests use this
    /// so a stand-in path does not have to be a movie.
    #[cfg(test)]
    fn extract_sound(&mut self) -> Result<(), ShellError> {
        let segment_id = self.extract_segment()?;
        self.place_extracted(&segment_id)
    }

    fn extract_segment(&self) -> Result<SegmentId, ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let draft = self.session_draft()?;
        let Some((segment, _)) = locate(draft, &segment_id) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        if !matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(_))
        ) {
            return Err(ShellError::Unavailable(
                "an extract belongs on video".to_owned(),
            ));
        }
        self.refuse_locked(&segment_id)?;
        Ok(segment_id)
    }

    fn sound_file(&self, stored: &str) -> Result<PathBuf, ShellError> {
        let path = Path::new(stored);
        if stored.is_empty() {
            return Err(ShellError::Unavailable("the clip has no sound".to_owned()));
        }
        if path.is_absolute() {
            return Ok(path.to_path_buf());
        }
        // A relative path stays inside the project folder.
        if path
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(ShellError::Unavailable("the clip has no sound".to_owned()));
        }
        Ok(match &self.path {
            Some(root) => root.join(path),
            None => path.to_path_buf(),
        })
    }

    fn place_extracted(&mut self, source_id: &SegmentId) -> Result<(), ShellError> {
        let mut ids = FreshIds::new(self.session_draft()?, self.next_id);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let request = cutlass_editor::extract_request(self.session_draft()?, source_id, &mut fresh);
        let next_id = ids.next;
        self.next_id = next_id;
        let request = request
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        self.apply(request)
    }

    /// The selected clip is a video, so Split scenes can cut it.
    #[must_use]
    pub fn split_scenes_enabled(&self) -> bool {
        self.selected_video().is_some()
    }

    /// Cut the selected video where its picture changes. One undo restores
    /// the clip. The pictures are read as a job; the cuts land when it
    /// finishes, unless the clip changed meanwhile.
    pub fn split_scenes(&mut self) -> Result<(), ShellError> {
        let segment_id = self.scene_segment()?;
        let (path, range) = {
            let draft = self.session_draft()?;
            let (segment, _) = locate(draft, &segment_id).ok_or_else(|| {
                ShellError::Unavailable("the clip is not on the timeline".to_owned())
            })?;
            let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str())
            else {
                return Err(ShellError::Unavailable(
                    "a scene split belongs on video".to_owned(),
                ));
            };
            if video.freeze.is_some() {
                return Err(ShellError::Unavailable(
                    "a held frame has one scene".to_owned(),
                ));
            }
            if video.path.is_empty() {
                return Err(ShellError::Unavailable(
                    "the clip has no picture".to_owned(),
                ));
            }
            let range = segment
                .source_range
                .clone()
                .filter(|range| range.duration.0 > 0 && range.start.0 >= 0)
                .unwrap_or_else(|| TimeRange::new(0, segment.target.duration.0));
            (video.path.clone(), range)
        };
        let file = self.opened_media(&path)?;
        self.refuse_busy()?;
        let readers = self.readers.clone();
        self.start_job("Split scenes", move |progress| {
            progress.stage("Looking for cuts");
            let cuts = scene_cuts(&readers, &file, &range).map_err(scene_message);
            Box::new(move |shell: &mut Shell| {
                let cuts = cuts?;
                // The cuts are in the file's time; the clip must still show
                // the same stretch of it for them to land where they belong.
                let times = {
                    let draft = shell.session_draft()?;
                    let still = locate(draft, &segment_id).is_some_and(|(segment, _)| {
                        segment
                            .source_range
                            .as_ref()
                            .is_none_or(|now| *now == range)
                    });
                    if !still {
                        return Err(ShellError::Unavailable(
                            "the clip changed while its scenes were found".to_owned(),
                        ));
                    }
                    cutlass_eval::scene_split_times(draft, &segment_id, &range, &cuts)
                };
                shell.split_at_times(&segment_id, &times)
            })
        })
    }

    /// Cut the selected video at `times` on the timeline. Tests pass known
    /// times so they do not decode a picture.
    #[cfg(test)]
    fn split_scenes_at(&mut self, times: &[Micros]) -> Result<(), ShellError> {
        let segment_id = self.scene_segment()?;
        self.split_at_times(&segment_id, times)
    }

    fn scene_segment(&self) -> Result<SegmentId, ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        self.refuse_locked(&segment_id)?;
        let draft = self.session_draft()?;
        let Some((segment, _)) = locate(draft, &segment_id) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        if !matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(_))
        ) {
            return Err(ShellError::Unavailable(
                "a scene split belongs on video".to_owned(),
            ));
        }
        Ok(segment_id)
    }

    fn opened_media(&self, stored: &str) -> Result<PathBuf, ShellError> {
        let path = Path::new(stored);
        if path
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(ShellError::Unavailable(
                "the clip has no picture".to_owned(),
            ));
        }
        if path.is_absolute() {
            return Ok(path.to_path_buf());
        }
        Ok(match &self.path {
            Some(root) => root.join(path),
            None => path.to_path_buf(),
        })
    }

    fn split_at_times(
        &mut self,
        segment_id: &SegmentId,
        times: &[Micros],
    ) -> Result<(), ShellError> {
        let kept = {
            let draft = self.session_draft()?;
            let (segment, _) = locate(draft, segment_id).ok_or_else(|| {
                ShellError::Unavailable("the clip is not on the timeline".to_owned())
            })?;
            cutlass_eval::kept_cuts(draft, segment, times)
        };
        if kept.is_empty() {
            return Err(ShellError::Unavailable(
                "no scene change was found".to_owned(),
            ));
        }
        let mut requests = Vec::with_capacity(kept.len());
        for time in kept.into_iter().rev() {
            requests.push(Request::Split {
                segment_id: segment_id.clone(),
                at: time,
                right_id: SegmentId::new(self.fresh("seg")),
            });
        }
        self.apply_requests(&requests)?;
        self.select(Some(segment_id.clone()));
        Ok(())
    }

    fn selection_can_turn(&self) -> bool {
        let Some(draft) = self.draft() else {
            return false;
        };
        let Some(id) = self.selected() else {
            return false;
        };
        let Some((segment, kind)) = placed(draft, id) else {
            return false;
        };
        cutlass_editor::can_turn(draft, segment, kind)
    }

    fn selected_segment(&self) -> Option<&Segment> {
        let draft = self.draft()?;
        let id = self.selected()?;
        locate(draft, id).map(|(segment, _)| segment)
    }

    pub fn set_text(&mut self, content: String) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetTextContent {
            segment_id,
            content,
        })
    }

    pub fn set_range_start(&mut self, start: Micros) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.refuse_locked(&segment_id)?;
        let track_id = self.track_of(&segment_id)?.clone();
        self.apply(Request::Move {
            segment_id,
            track_id,
            start,
        })
    }

    /// The selected clip is a picture, so its position and scale can change.
    #[must_use]
    pub fn place_enabled(&self) -> bool {
        self.selection_can_turn()
    }

    /// Move the selected picture. `x` and `y` are fractions of half the canvas,
    /// and positive `y` is up. One undo restores the previous position.
    pub fn set_position(&mut self, x: f64, y: f64) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a placement belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        let request = self.keyed_request(&segment_id, |pose| (pose.x, pose.y) = (x, y));
        self.apply(request.unwrap_or(Request::SetPosition { segment_id, x, y }))
    }

    /// Put the selected picture or title where an align button says: an
    /// edge on the canvas edge, or its centre on a centre line, as it sits
    /// at the playhead. One undo restores the previous place.
    pub fn align_selected(&mut self, align: cutlass_editor::StageAlign) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a placement belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        let draft = self.session_draft()?;
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
        };
        let (x, y) = cutlass_editor::stage_align(draft, &segment_id, self.playhead, &sizes, align)
            .ok_or_else(|| ShellError::Unavailable("the clip has no size to align".to_owned()))?;
        let request = self.keyed_request(&segment_id, |pose| (pose.x, pose.y) = (x, y));
        self.apply(request.unwrap_or(Request::SetPosition { segment_id, x, y }))
    }

    /// The topmost picture or title under canvas pixel `(x, y)` at the
    /// playhead. Hidden and locked rows and clear clips are passed over.
    #[must_use]
    pub fn stage_pick(&self, x: f64, y: f64) -> Option<SegmentId> {
        let seen = self.seen_draft()?;
        let draft = &*seen;
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
        };
        cutlass_editor::stage_pick(draft, self.playhead, (x, y), &sizes)
    }

    /// The fonts titles are drawn with.
    pub(crate) fn face(&self) -> Arc<FaceTable> {
        Arc::clone(&self.face)
    }

    /// Where picture or title `segment_id` sits on the canvas at the
    /// playhead, in canvas pixels with y down. Other clips have none.
    #[must_use]
    pub fn stage_box(&self, segment_id: &SegmentId) -> Option<cutlass_editor::StageBox> {
        let seen = self.seen_draft()?;
        let draft = &*seen;
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
        };
        cutlass_editor::stage_box(draft, segment_id, self.playhead, &sizes)
    }

    /// Start moving, scaling or turning picture or title `segment_id` on the
    /// preview, and select it. A clip with keys keys its new pose at the
    /// playhead. A gesture still open is ended first.
    pub fn stage_begin(&mut self, segment_id: &SegmentId) -> Result<(), ShellError> {
        self.stage = None;
        self.refuse_locked(segment_id)?;
        let seen = self.seen_draft().ok_or(ShellError::NoProject)?;
        let draft = &*seen;
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
        };
        let gesture = cutlass_editor::stage_gesture(draft, segment_id, self.playhead, &sizes)
            .ok_or_else(|| {
                ShellError::Unavailable("only a picture or title moves on the preview".to_owned())
            })?;
        if !self.is_selected(segment_id) || self.selection.len() > 1 {
            self.select(Some(segment_id.clone()));
        }
        self.stage = Some(StageLive {
            last: gesture.start(),
            gesture,
            guides: cutlass_editor::StageGuides::default(),
        });
        Ok(())
    }

    /// Place the clip `(shift_x, shift_y)` canvas pixels from where the
    /// gesture started, `pinch` times its size and turned `turn` degrees
    /// clockwise, snapping as the shared stage rules say. While the
    /// pointer is held every step joins one undo step; a step that lands
    /// on the pose already stored sends nothing.
    pub fn stage_move(
        &mut self,
        shift_x: f64,
        shift_y: f64,
        pinch: f64,
        turn: f64,
    ) -> Result<cutlass_editor::StageStep, ShellError> {
        let live = self
            .stage
            .as_ref()
            .ok_or_else(|| ShellError::Unavailable("no preview gesture is open".to_owned()))?;
        let step = live
            .gesture
            .step_held(shift_x, shift_y, pinch, turn, self.drag_keys);
        if step.pose == live.last {
            if let Some(live) = self.stage.as_mut() {
                live.guides = step.guides;
            }
            return Ok(step);
        }
        let mut requests = live.gesture.requests(step.pose);
        if self.all_captions
            && let Some(draft) = self.draft()
        {
            requests = requests
                .iter()
                .flat_map(|request| cutlass_editor::for_every_caption(draft, request))
                .collect();
        }
        self.apply_requests(&requests)?;
        if let Some(live) = self.stage.as_mut() {
            live.last = step.pose;
            live.guides = step.guides;
        }
        Ok(step)
    }

    /// The canvas centre lines the clip in flight is snapped to.
    #[must_use]
    pub fn stage_guides(&self) -> Option<cutlass_editor::StageGuides> {
        self.stage.as_ref().map(|live| live.guides)
    }

    /// The clip a preview gesture is moving.
    #[must_use]
    pub fn stage_moving(&self) -> Option<&SegmentId> {
        self.stage.as_ref().map(|live| live.gesture.segment_id())
    }

    /// End the preview gesture. Its edits stay as one undo step.
    pub fn stage_end(&mut self) {
        self.stage = None;
    }

    /// The selected clip's in and out animations, when it is a picture or
    /// title on the canvas.
    #[must_use]
    pub fn animations(&self) -> Option<cutlass_editor::ClipAnimations> {
        let segment_id = self.selected()?;
        let draft = self.session_draft().ok()?;
        let sizes = FaceSizes {
            draft,
            fonts: &*self.face,
        };
        cutlass_editor::clip_animations(draft, segment_id, &sizes)
    }

    /// Give the selected clip the in, out or loop animation `resource_id`,
    /// `duration` long, or clear that one with `None`. The session keeps the
    /// in and out inside the clip; a loop's duration is one round. One undo
    /// step.
    pub fn set_animation(
        &mut self,
        kind: cutlass_model::AnimType,
        resource_id: Option<String>,
        duration: Micros,
    ) -> Result<(), ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        if self.animations().is_none() {
            return Err(ShellError::Unavailable(
                "only a picture or title takes animations".to_owned(),
            ));
        }
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetAnimation {
            segment_id,
            kind,
            animation: resource_id,
            duration,
        })
    }

    /// Scale the selected picture. One undo restores the previous scale.
    pub fn set_scale(&mut self, scale: f64) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a placement belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        let request = self.keyed_request(&segment_id, |pose| pose.scale = scale);
        self.apply(request.unwrap_or(Request::SetScale { segment_id, scale }))
    }

    /// Turn the selected picture's uniform scale on or off. It keeps its
    /// size either way. One undo step.
    pub fn set_uniform_scale(&mut self, on: bool) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a placement belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetUniformScale { segment_id, on })
    }

    /// Scale the selected picture's width by `x` and its height by `y`, as
    /// drawn with uniform scale off; a negative one flips that axis. On a keyed clip with the playhead on
    /// it, the two axes are keyed there. One undo step.
    pub fn set_scale_axes(&mut self, x: f64, y: f64) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a placement belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        if !(x.is_finite() && y.is_finite() && x != 0.0 && y != 0.0) {
            return Err(ShellError::Unavailable(
                "a scale is more than nothing".to_owned(),
            ));
        }
        let mut values = vec![x, y];
        // The name that drives both is keyed too when the clip keys it.
        if self.selected_segment().is_some_and(|segment| {
            cutlass_model::has_keys(segment, &cutlass_model::SCALE_KEYS[2..])
        }) {
            values.push(x);
        }
        let request = self.key_setting_here(KeyedSetting::Scale, values);
        self.apply(request.unwrap_or(Request::SetScaleAxes { segment_id, x, y }))
    }

    /// On a clip with keys, with the playhead on it, the request that keys
    /// its pose there after `edit`, as a stage drag does. Elsewhere `None`,
    /// and the edit changes the stored pose.
    fn keyed_request(
        &self,
        segment_id: &SegmentId,
        edit: impl FnOnce(&mut cutlass_editor::Pose),
    ) -> Option<Request> {
        let (offset, mut pose) =
            cutlass_editor::keyed_pose(self.draft()?, segment_id, self.playhead)?;
        edit(&mut pose);
        Some(Request::KeyPose {
            segment_id: segment_id.clone(),
            offset,
            x: Some(pose.x),
            y: Some(pose.y),
            scale: Some(pose.scale),
            rotation: Some(pose.rotation),
            key: false,
        })
    }

    /// Mix the selected picture with what is below it by `mode`. Normal
    /// takes the blend off. One undo step.
    pub fn set_blend(&mut self, mode: cutlass_effects::BlendMode) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a blend belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        let request =
            cutlass_editor::blend_request(&segment_id, mode, || MaterialId::new(self.fresh("mix")));
        self.apply(request)
    }

    /// Turn the selected picture's Blend switch on or off. Off, it is drawn
    /// solid and mixed normally; its opacity and mode stay. One undo step.
    pub fn set_blend_on(&mut self, on: bool) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a blend belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetBlendOn { segment_id, on })
    }

    /// Set one adjust slider on the selected picture; zero takes it off.
    pub fn set_adjust(
        &mut self,
        key: cutlass_effects::AdjustKey,
        value: f64,
    ) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        if let Some(key) = self.key_setting_here(KeyedSetting::Adjust(key), vec![value]) {
            return self.apply(key);
        }
        let material_id = MaterialId::new(self.fresh("adjust"));
        self.apply(Request::SetAdjust {
            segment_id,
            material_id,
            key: key.kind().to_owned(),
            value,
        })
    }

    /// Set HSL colour `color` (0 red to 7 magenta) on the selected picture:
    /// hue, saturation and lightness from -1 to 1.
    pub fn set_hsl(&mut self, color: u8, values: [f64; 3]) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        let material_id = MaterialId::new(self.fresh("hsl"));
        let requests = cutlass_editor::hsl_requests(
            self.session_draft()?,
            &segment_id,
            self.playhead,
            color,
            values,
            material_id,
        );
        self.apply_requests(&requests)
    }

    /// Set one curve on the selected picture; no points is the straight line.
    pub fn set_curve(
        &mut self,
        channel: cutlass_effects::CurveChannel,
        points: &[(f32, f32)],
    ) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        let material_id = MaterialId::new(self.fresh("curves"));
        self.apply(cutlass_editor::curve_request(
            &segment_id,
            channel,
            points,
            material_id,
        ))
    }

    /// Put the `.cube` file at `path` on the selected picture at full
    /// strength, named after the file.
    pub fn load_lut(&mut self, path: &Path) -> Result<(), ShellError> {
        const LARGEST: u64 = 16 * 1024 * 1024;
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        let unreadable = |reason: String| {
            ShellError::Unavailable(format!("the LUT could not be read: {reason}"))
        };
        let size = std::fs::metadata(path)
            .map_err(|error| unreadable(error.to_string()))?
            .len();
        if size > LARGEST {
            return Err(unreadable("it is larger than 16 MB".to_owned()));
        }
        let text = std::fs::read_to_string(path).map_err(|error| unreadable(error.to_string()))?;
        cutlass_effects::Lut::parse_cube(&text).map_err(|error| unreadable(error.to_string()))?;
        let name = path.file_stem().map_or_else(
            || "LUT".to_owned(),
            |stem| stem.to_string_lossy().into_owned(),
        );
        let material_id = MaterialId::new(self.fresh("lut"));
        self.apply(Request::SetLut {
            segment_id,
            material_id,
            name,
            cube: Some(text),
            strength: 1.0,
        })
    }

    /// Bring in the SRT or LRC file at `path`, by its extension, as
    /// captions on a new subtitle lane: one undo step. The captions are set
    /// in the face a new title gets. A file that does not read is refused
    /// with why, and the draft is left as it was.
    pub fn import_captions(&mut self, path: &Path) -> Result<(), ShellError> {
        const LARGEST: u64 = 8 * 1024 * 1024;
        let unreadable = |reason: String| {
            ShellError::Unavailable(format!("the captions could not be read: {reason}"))
        };
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let format = cutlass_editor::SubtitleFormat::of_file(&name)
            .ok_or_else(|| unreadable(format!("{name} is not an SRT or LRC file")))?;
        let size = std::fs::metadata(path)
            .map_err(|error| unreadable(error.to_string()))?
            .len();
        if size > LARGEST {
            return Err(unreadable("it is larger than 8 MB".to_owned()));
        }
        let bytes = std::fs::read(path).map_err(|error| unreadable(error.to_string()))?;
        // Subtitle files are often saved with a byte order mark.
        let text = String::from_utf8_lossy(&bytes);
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let face = self.face.name().to_owned();
        let request =
            cutlass_editor::subtitle_request(text, format, &face, &mut |prefix| self.fresh(prefix))
                .map_err(|miss| unreadable(miss.to_string()))?;
        let count = match &request {
            Request::AddSubtitles { cues, .. } => cues.len(),
            _ => 0,
        };
        self.apply(request)?;
        self.set_notice(format!(
            "Added {count} caption{} from {name}",
            if count == 1 { "" } else { "s" }
        ));
        Ok(())
    }

    /// Soften the selected picture's key edge by `feather` and pull it in
    /// by `clean_up`, each 0 to 1. Refused with no key on.
    pub fn set_chroma_edge(&mut self, feather: f64, clean_up: f64) -> Result<(), ShellError> {
        let Some(was) = self.inspection().and_then(|inspection| inspection.chroma) else {
            return Err(ShellError::Unavailable(
                "turn Chroma key on first".to_owned(),
            ));
        };
        self.put_chroma(
            &was.hex(),
            [
                f64::from(was.strength),
                f64::from(was.shadow),
                feather.clamp(0.0, 1.0),
                clean_up.clamp(0.0, 1.0),
            ],
        )
    }

    /// Key `color` (`#rrggbb`) out of the selected picture with `strength`
    /// and `shadow`, 0 to 1, its edge as it was; an empty colour takes the
    /// key off.
    pub fn set_chroma(
        &mut self,
        color: &str,
        strength: f64,
        shadow: f64,
    ) -> Result<(), ShellError> {
        let edge = self
            .inspection()
            .and_then(|inspection| inspection.chroma)
            .map_or((0.0, 0.0), |was| {
                (f64::from(was.feather), f64::from(was.clean_up))
            });
        self.put_chroma(color, [strength, shadow, edge.0, edge.1])
    }

    /// Key `color` out of the selected picture with its strength, shadow,
    /// feather and clean up, each 0 to 1, all at once.
    pub fn put_chroma(
        &mut self,
        color: &str,
        [strength, shadow, feather, clean_up]: [f64; 4],
    ) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a chroma key belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        let material_id = MaterialId::new(self.fresh("chroma"));
        let draft = self.draft().ok_or(ShellError::NoProject)?;
        let requests = cutlass_editor::chroma_requests(
            draft,
            &segment_id,
            self.playhead,
            color,
            [strength, shadow, feather, clean_up],
            material_id,
        );
        self.apply_requests(&requests)
    }

    /// Make the clip mask in hand on the selected picture `mask`, in the
    /// picture's own frame, or take it off; with no mask yet, `mask` is its
    /// first. With keys on a part of it, a changed part is keyed at the
    /// playhead too, and taking the mask off takes its keys off.
    pub fn set_mask(&mut self, mask: Option<cutlass_effects::Mask>) -> Result<(), ShellError> {
        self.mask_focus.color = false;
        self.set_focused_mask(mask)
    }

    /// Keep the selected picture's colour work, or the selected adjustment
    /// layer or effect, inside `mask`, the colour mask in hand, or take
    /// that limit off.
    pub fn set_color_mask(
        &mut self,
        mask: Option<cutlass_effects::Mask>,
    ) -> Result<(), ShellError> {
        self.mask_focus.color = true;
        self.set_focused_mask(mask)
    }

    /// Set the strength of the selected picture's LUT, from 0 to 1.
    pub fn set_lut_strength(&mut self, strength: f64) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        if let Some(key) = self.key_setting_here(KeyedSetting::LutStrength, vec![strength]) {
            return self.apply(key);
        }
        let material_id = MaterialId::new(self.fresh("lut"));
        self.apply(Request::SetLut {
            segment_id,
            material_id,
            name: String::new(),
            cube: None,
            strength,
        })
    }

    /// Hold skin colours back from the selected picture's LUT, so faces
    /// stay natural, or stop. One undo step.
    pub fn set_lut_skin(&mut self, protect: bool) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        let material_id = MaterialId::new(self.fresh("lut"));
        self.apply(Request::SetLutSkin {
            segment_id,
            material_id,
            protect,
        })
    }

    /// Take the LUT off the selected picture.
    pub fn remove_lut(&mut self) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetLut {
            segment_id,
            material_id: MaterialId::new(""),
            name: String::new(),
            cube: Some(String::new()),
            strength: 1.0,
        })
    }

    /// Set one colour wheel on the selected picture.
    pub fn set_wheel(
        &mut self,
        wheel: cutlass_effects::Wheel,
        setting: cutlass_effects::WheelSetting,
    ) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        let material_id = MaterialId::new(self.fresh("wheels"));
        let requests = cutlass_editor::wheel_requests(
            self.session_draft()?,
            &segment_id,
            self.playhead,
            wheel,
            setting,
            material_id,
        );
        self.apply_requests(&requests)
    }

    /// Give every clip on the selected picture's row its colour work in
    /// place of their own: the Adjust sliders, HSL, curves, wheels and LUT,
    /// as one undo step. Clips on a locked row stay.
    pub fn apply_grade_to_all(&mut self) -> Result<(), ShellError> {
        let from = self.adjust_segment()?;
        let draft = self.session_draft()?;
        let Some(track) = row_of(draft, &from) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        if bit(track.attribute, TrackAttribute::LOCK) {
            return Err(ShellError::Locked);
        }
        let to: Vec<SegmentId> = track
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .filter(|id| id != &from)
            .collect();
        if to.is_empty() {
            return Err(ShellError::Unavailable(
                "no other clip is on this row".to_owned(),
            ));
        }
        // One name a part a clip; the clip lists no more parts than this.
        let parts =
            placed(draft, &from).map_or(0, |(segment, _)| segment.extra_material_refs.len());
        let material_ids: Vec<MaterialId> = (0..parts * to.len())
            .map(|_| MaterialId::new(self.fresh("grade")))
            .collect();
        let count = to.len();
        self.apply(Request::ApplyGrade {
            from,
            to,
            material_ids,
        })?;
        self.set_notice(clips_took(count, "this clip's colour"));
        Ok(())
    }

    /// Put every adjust slider on the selected picture back to zero, as one
    /// undo step. Nothing set is nothing done.
    pub fn reset_adjust(&mut self) -> Result<(), ShellError> {
        let segment_id = self.adjust_segment()?;
        self.refuse_locked(&segment_id)?;
        let Some(segment) = self.selected_segment() else {
            return Ok(());
        };
        let draft = self.session_draft()?;
        // The stored sliders go to zero, and their keys come off.
        let adjust = cutlass_effects::segment_adjust(draft, segment);
        let mut requests: Vec<Request> = cutlass_effects::AdjustKey::ALL
            .into_iter()
            .filter(|key| adjust.get(*key) != 0.0)
            .map(|key| Request::SetAdjust {
                segment_id: segment_id.clone(),
                material_id: MaterialId::new(""),
                key: key.kind().to_owned(),
                value: 0.0,
            })
            .collect();
        if cutlass_model::has_keys(segment, &cutlass_model::ADJUST_KEYS) {
            requests.push(Request::SetKeyframes {
                segment_id: segment_id.clone(),
                keyframes: segment
                    .common_keyframes
                    .iter()
                    .filter(|group| {
                        !cutlass_model::ADJUST_KEYS.contains(&group.property_type.as_str())
                    })
                    .cloned()
                    .collect(),
            });
        }
        if requests.is_empty() {
            return Ok(());
        }
        self.apply_requests(&requests)
    }

    /// Look at the selected picture at the playhead, drawn alone and
    /// without its colour work, and set exposure, contrast, temperature,
    /// tint and saturation to even it out. One undo step.
    pub fn auto_adjust(&mut self) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("auto adjust looks at a picture")?;
        self.refuse_locked(&segment_id)?;
        let own = self.drawn_alone(&segment_id)?;
        let adjust = cutlass_effects::auto_adjust(&own);
        self.set_auto_keys(&segment_id, &adjust)
    }

    /// Switch Color correction on the selected picture: on, its picture at
    /// the playhead, drawn alone without its colour work, is measured for
    /// its colour cast and exposure, and the correction plays at 80%; off,
    /// it comes away. The Adjust sliders stay. One undo step.
    pub fn toggle_color_correction(&mut self) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("color correction looks at a picture")?;
        self.refuse_locked(&segment_id)?;
        let on = self
            .inspection()
            .is_some_and(|inspection| inspection.correction.is_some());
        let material_id = MaterialId::new(self.fresh("correction"));
        if on {
            return self.apply(Request::SetColorCorrection {
                segment_id,
                material_id,
                measured: None,
                intensity: 0.0,
            });
        }
        let own = self.drawn_alone(&segment_id)?;
        let adjust = cutlass_effects::auto_adjust(&own);
        let measured = cutlass_effects::AdjustKey::ALL
            .into_iter()
            .filter(|key| adjust.get(*key) != 0.0)
            .map(|key| (key.kind().to_owned(), f64::from(adjust.get(key))))
            .collect();
        self.apply(Request::SetColorCorrection {
            segment_id,
            material_id,
            measured: Some(measured),
            intensity: cutlass_effects::CORRECTION_START,
        })?;
        if adjust.is_identity() {
            self.set_notice("The picture needs no correction");
        }
        Ok(())
    }

    /// Play the selected picture's colour correction at `intensity`, from
    /// 0 to 1, keeping what it measured.
    pub fn set_correction_intensity(&mut self, intensity: f64) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("color correction looks at a picture")?;
        self.refuse_locked(&segment_id)?;
        let material_id = MaterialId::new(self.fresh("correction"));
        // Zero would take it off; the switch does that.
        self.apply(Request::SetColorCorrection {
            segment_id,
            material_id,
            measured: None,
            intensity: intensity.clamp(0.01, 1.0),
        })
    }

    /// Bring the selected picture's look toward `reference`'s, each drawn
    /// alone and without its colour work at the playhead. One undo step.
    pub fn match_colour(&mut self, reference: &SegmentId) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("colour match looks at a picture")?;
        self.refuse_locked(&segment_id)?;
        if *reference == segment_id {
            return Err(ShellError::Unavailable(
                "pick another clip to match".to_owned(),
            ));
        }
        let own = self.drawn_alone(&segment_id)?;
        let goal = self.drawn_alone(reference)?;
        let adjust = cutlass_effects::match_adjust(&own, &goal);
        self.set_auto_keys(&segment_id, &adjust)
    }

    /// The other picture clips the selected one can match, by name, in
    /// timeline order.
    pub fn match_choices(&self) -> Vec<(SegmentId, String)> {
        let Some(selected) = self.selected().cloned() else {
            return Vec::new();
        };
        let Ok(draft) = self.session_draft() else {
            return Vec::new();
        };
        let mut choices: Vec<(i64, SegmentId, String)> = draft
            .tracks
            .iter()
            .flat_map(|track| {
                track
                    .segments
                    .iter()
                    .map(move |segment| (&track.kind, segment))
            })
            .filter(|(_, segment)| segment.id != selected)
            .filter(|(kind, segment)| cutlass_editor::can_turn(draft, segment, kind))
            .filter(|(_, segment)| {
                matches!(
                    draft.materials.get(segment.material_id.as_str()),
                    Some(MaterialRef::Video(_))
                )
            })
            .map(|(_, segment)| {
                (
                    segment.target.start.0,
                    segment.id.clone(),
                    clip_name(draft, segment),
                )
            })
            .collect();
        choices.sort_by_key(|(start, _, _)| *start);
        choices
            .into_iter()
            .map(|(_, id, name)| (id, name))
            .collect()
    }

    /// Set the sliders auto adjust and colour match set to `adjust`'s, in
    /// one undo step; the ones already there are left.
    fn set_auto_keys(
        &mut self,
        segment_id: &SegmentId,
        adjust: &cutlass_effects::Adjust,
    ) -> Result<(), ShellError> {
        let current = {
            let draft = self.session_draft()?;
            placed(draft, segment_id)
                .map(|(segment, _)| cutlass_effects::segment_adjust(draft, segment))
                .unwrap_or_default()
        };
        let mut requests = Vec::new();
        for key in cutlass_effects::AUTO_KEYS {
            let value = adjust.get(key);
            if value == current.get(key) {
                continue;
            }
            let material_id = MaterialId::new(self.fresh("adjust"));
            requests.push(Request::SetAdjust {
                segment_id: segment_id.clone(),
                material_id,
                key: key.kind().to_owned(),
                value: f64::from(value),
            });
        }
        if requests.is_empty() {
            return Ok(());
        }
        self.apply_requests(&requests)
    }

    /// `segment_id` drawn alone, without its colour work, on a clear
    /// canvas, at the playhead or the nearest frame of the clip.
    fn drawn_alone(&self, segment_id: &SegmentId) -> Result<Vec<u8>, ShellError> {
        let mut draft = self.session_draft()?.clone();
        let mut span = None;
        for track in &mut draft.tracks {
            track.segments.retain(|segment| segment.id == *segment_id);
            if let Some(segment) = track.segments.first() {
                span = Some(segment.target.clone());
            }
        }
        let Some(span) = span else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        let colour: Vec<MaterialId> = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .flat_map(|segment| &segment.extra_material_refs)
            .filter(|id| {
                draft
                    .materials
                    .get(id.as_str())
                    .is_some_and(cutlass_effects::is_colour_work)
            })
            .cloned()
            .collect();
        for segment in draft
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
        {
            segment
                .extra_material_refs
                .retain(|id| !colour.contains(id));
        }
        draft.canvas_config.background = None;
        let end = span.start.0.saturating_add(span.duration.0.max(1) - 1);
        let time = Micros(self.sample_time().0.clamp(span.start.0, end));
        let alone = Session::open(draft);
        let root = self.path.clone();
        let picture = FrameCache::new()
            .frame(
                &alone,
                &mut SoftwareDevice::new(),
                time,
                &self.readers,
                root.as_deref(),
                &*self.face,
            )
            .map_err(|error| ShellError::Eval(error.to_string()))?;
        Ok(picture.rgba)
    }

    /// Set how solid the selected picture is, keyed at the playhead when
    /// its opacity has keys. One undo restores the previous opacity.
    pub fn set_opacity(&mut self, opacity: f64) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("an opacity belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        if let Some(key) = self.key_setting_here(KeyedSetting::Opacity, vec![opacity]) {
            return self.apply(key);
        }
        self.apply(Request::SetOpacity {
            segment_id,
            opacity,
        })
    }

    /// Blur the selected picture along its own movement, `frames` of
    /// travel at each frame; 0 takes it off. One undo step.
    pub fn set_move_blur(&mut self, frames: f64) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a move blur belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetMoveBlur { segment_id, frames })
    }

    /// The selected picture's track matte: the clip it shows inside, how
    /// that clip keeps it, and whether it is inverted. `None` without one,
    /// or when its clip is gone.
    #[must_use]
    pub fn track_matte(&self) -> Option<(SegmentId, cutlass_model::MatteMode, bool)> {
        let draft = self.draft()?;
        let id = self.selected()?;
        let (track, place) = draft.tracks.iter().enumerate().find_map(|(track, row)| {
            row.segments
                .iter()
                .position(|segment| &segment.id == id)
                .map(|place| (track, place))
        })?;
        let (_, _, matte) = cutlass_model::matte_of(draft, track, place)?;
        Some((matte.source.clone(), matte.mode, matte.invert))
    }

    /// The clips the selected picture can show inside: every other picture
    /// clip on this timeline, top row first, each with its name.
    #[must_use]
    pub fn matte_choices(&self) -> Vec<(SegmentId, String)> {
        let (Some(draft), Some(id)) = (self.draft(), self.selected()) else {
            return Vec::new();
        };
        draft
            .tracks
            .iter()
            .filter(|track| {
                matches!(
                    track.kind,
                    TrackType::Video
                        | TrackType::Mixed
                        | TrackType::Sticker
                        | TrackType::Text
                        | TrackType::Composition
                )
            })
            .flat_map(|track| &track.segments)
            .filter(|segment| &segment.id != id)
            .map(|segment| (segment.id.clone(), clip_name(draft, segment)))
            .collect()
    }

    /// Show the selected picture only inside `source`, kept by `mode`,
    /// inverted with `invert`; `None` takes the matte off. One undo step.
    pub fn set_matte(
        &mut self,
        source: Option<SegmentId>,
        mode: cutlass_model::MatteMode,
        invert: bool,
    ) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a matte belongs on a picture")?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetMatte {
            segment_id,
            source_id: source,
            mode,
            invert,
        })
    }

    /// The selected clip is a picture or a sound, so its fade can change.
    #[must_use]
    pub fn fade_enabled(&self) -> bool {
        self.reverse_enabled()
    }

    /// Fade the selected clip in. `seconds` is the duration, and the fade-out
    /// stays. One undo restores the previous fade-in.
    pub fn set_fade_in(&mut self, seconds: f64) -> Result<(), ShellError> {
        let fade_out = self.stored_fade()?.1;
        self.write_fade(fade_micros(seconds)?, fade_out)
    }

    /// Fade the selected clip out. `seconds` is the duration, and the fade-in
    /// stays. One undo restores the previous fade-out.
    pub fn set_fade_out(&mut self, seconds: f64) -> Result<(), ShellError> {
        let fade_in = self.stored_fade()?.0;
        self.write_fade(fade_in, fade_micros(seconds)?)
    }

    fn stored_fade(&self) -> Result<(Micros, Micros), ShellError> {
        let segment_id = self.sound_segment()?;
        self.refuse_locked(&segment_id)?;
        let draft = self.session_draft()?;
        let Some((segment, _)) = placed(draft, &segment_id) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        let (fade_in, fade_out) = fade_durations(draft, segment);
        Ok((Micros(fade_in), Micros(fade_out)))
    }

    fn write_fade(&mut self, fade_in: Micros, fade_out: Micros) -> Result<(), ShellError> {
        let segment_id = self.sound_segment()?;
        self.refuse_locked(&segment_id)?;
        let fade_id = MaterialId::new(self.fresh("fade"));
        self.apply(Request::SetFade {
            segment_id,
            fade_id,
            fade_in,
            fade_out,
        })
    }

    fn sound_segment(&self) -> Result<SegmentId, ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let draft = self.session_draft()?;
        let Some((segment, _)) = placed(draft, &segment_id) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        let sound = matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(_) | MaterialRef::Audio(_))
        );
        if !sound {
            return Err(ShellError::Unavailable(
                "a fade belongs on a picture or a sound".to_owned(),
            ));
        }
        Ok(segment_id)
    }

    /// The selected picture, adjustment layer, or filter: the clips that
    /// take adjust sliders.
    pub(crate) fn adjust_segment(&self) -> Result<SegmentId, ShellError> {
        if let Some(segment_id) = self.selected()
            && let Some((_, TrackType::Adjust | TrackType::Filter)) =
                placed(self.session_draft()?, segment_id)
        {
            return Ok(segment_id.clone());
        }
        self.picture_segment("adjustments belong on a picture")
    }

    fn picture_segment(&self, refusal: &str) -> Result<SegmentId, ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let draft = self.session_draft()?;
        let Some((segment, kind)) = placed(draft, &segment_id) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        if !cutlass_editor::can_turn(draft, segment, kind) {
            return Err(ShellError::Unavailable(refusal.to_owned()));
        }
        Ok(segment_id)
    }

    /// Store the text size in pixels. One undo restores the previous size.
    /// An empty face path takes the editor's face.
    pub fn set_text_size(&mut self, size: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let style = KeyedSetting::TextStyle(cutlass_model::TextStyleKey::Size);
        if let Some(key) = self.key_setting_here(style, vec![size]) {
            return self.apply(key);
        }
        let face = self.face.name().to_owned();
        self.apply(Request::SetTextSize {
            segment_id,
            size,
            face,
        })
    }

    /// Store the extra gap between letters, as a fraction of the size.
    /// `0` is the normal gap. One undo restores the previous gap.
    pub fn set_letter_spacing(&mut self, spacing: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let style = KeyedSetting::TextStyle(cutlass_model::TextStyleKey::LetterSpacing);
        if let Some(key) = self.key_setting_here(style, vec![spacing]) {
            return self.apply(key);
        }
        let face = self.face.name().to_owned();
        self.apply(Request::SetLetterSpacing {
            segment_id,
            spacing,
            face,
        })
    }

    /// Store the wrap width in pixels. `0` keeps one line. One undo restores it.
    pub fn set_line_width(&mut self, width: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let style = KeyedSetting::TextStyle(cutlass_model::TextStyleKey::LineWidth);
        if let Some(key) = self.key_setting_here(style, vec![width]) {
            return self.apply(key);
        }
        let face = self.face.name().to_owned();
        self.apply(Request::SetLineWidth {
            segment_id,
            width,
            face,
        })
    }

    /// Store the extra gap between lines, as a fraction of the size.
    /// `0` is the normal gap. One undo restores the previous gap.
    pub fn set_line_spacing(&mut self, spacing: f64) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let style = KeyedSetting::TextStyle(cutlass_model::TextStyleKey::LineSpacing);
        if let Some(key) = self.key_setting_here(style, vec![spacing]) {
            return self.apply(key);
        }
        let face = self.face.name().to_owned();
        self.apply(Request::SetLineSpacing {
            segment_id,
            spacing,
            face,
        })
    }

    /// Store the text color. An empty string is white. One undo restores it.
    pub fn set_text_color(&mut self, color: &str) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        // With color keys, the color is keyed at the playhead instead.
        if let Some(key) = inspector::hex_rgb(color)
            .and_then(|rgb| self.key_setting_here(KeyedSetting::TextColor, rgb.to_vec()))
        {
            return self.apply(key);
        }
        let face = self.face.name().to_owned();
        self.apply(Request::SetTextColor {
            segment_id,
            color: color.to_owned(),
            face,
        })
    }

    /// Give the selected title or caption the whole look of preset `index`
    /// from [`cutlass_editor::TEXT_PRESETS`]: color, outline, box and
    /// shadow, in one undo step. With "Apply to all main captions" on,
    /// every caption on the row takes it.
    pub fn set_text_preset(&mut self, index: usize) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let Some(preset) = cutlass_editor::TEXT_PRESETS.get(index) else {
            return Err(ShellError::Unavailable("no such preset".to_owned()));
        };
        let face = self.face.name().to_owned();
        let requests = cutlass_editor::preset_requests(&segment_id, preset, &face);
        self.apply_text_requests(requests)
    }

    /// Step to the next installed face. One undo restores the previous name.
    /// The words and the size stay. The same face is not an undo step.
    pub fn cycle_text_font(&mut self) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let current = {
            let draft = self.session_draft()?;
            text_font(draft, &segment_id)
        };
        let names = self.face.names();
        let Some(next) = next_face(&names, &current) else {
            return Err(ShellError::Unavailable("no face is installed".to_owned()));
        };
        if next == current {
            return Ok(());
        }
        self.apply(Request::SetTextFont {
            segment_id,
            face: next,
        })
    }

    /// Cycle left, center, and right. The first step gives the line the canvas
    /// width when it has none. One undo restores the previous alignment.
    pub fn cycle_text_align(&mut self) -> Result<(), ShellError> {
        let segment_id = self.text_segment()?;
        self.refuse_locked(&segment_id)?;
        let alignment = match self.inspection().map(|item| item.text_align).unwrap_or(0) {
            0 => 1,
            1 => 2,
            _ => 0,
        };
        let line_width = f64::from(
            self.draft()
                .map(|draft| draft.canvas_config.width)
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

    fn text_segment(&self) -> Result<SegmentId, ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        let draft = self.session_draft()?;
        let Some((segment, _)) = placed(draft, &segment_id) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        if !matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Text(_))
        ) {
            return Err(ShellError::Unavailable(
                "a text style belongs on text".to_owned(),
            ));
        }
        Ok(segment_id)
    }

    /// Replace the installed face. Tests use this so a frame does not depend
    /// on a font file outside the repo.
    #[cfg(test)]
    pub fn use_face(&mut self, name: &str, bytes: Vec<u8>) {
        self.face = Arc::new(FaceTable::named(name, bytes));
    }

    #[cfg(test)]
    pub fn use_faces(&mut self, faces: Vec<(&str, Vec<u8>)>) {
        self.face = Arc::new(FaceTable::from_pairs(
            faces
                .into_iter()
                .map(|(name, bytes)| (name.to_owned(), bytes))
                .collect(),
        ));
    }

    pub fn remove_selected(&mut self) -> Result<(), ShellError> {
        let ids = {
            let draft = self.session_draft()?;
            self.selection
                .iter()
                .filter(|id| locate(draft, id).is_some())
                .cloned()
                .collect::<Vec<_>>()
        };
        if ids.is_empty() {
            self.selection.clear();
            return Err(ShellError::NoProject);
        }
        for id in &ids {
            self.refuse_locked(id)?;
        }
        let requests: Vec<Request> = ids
            .iter()
            .cloned()
            .map(|segment_id| Request::Remove { segment_id })
            .collect();
        self.apply_requests(&requests)?;
        self.selection.clear();
        if !self.has_clip() {
            self.blade = false;
            self.beating = false;
        }
        Ok(())
    }

    /// Remove the selected clips and pull the later clips on their rows
    /// left into the space. One undo step.
    pub fn ripple_delete(&mut self) -> Result<(), ShellError> {
        let ids: Vec<SegmentId> = {
            let draft = self.session_draft()?;
            self.selection
                .iter()
                .filter(|id| locate(draft, id).is_some())
                .cloned()
                .collect()
        };
        if ids.is_empty() {
            return Err(ShellError::Unavailable("nothing is selected".to_owned()));
        }
        for id in &ids {
            self.refuse_locked(id)?;
        }
        let requests = cutlass_editor::ripple_delete(self.session_draft()?, &ids);
        self.apply_requests(&requests)?;
        self.selection.clear();
        Ok(())
    }

    /// Pull the clips after the gap at `time` on row `track_id` left by the
    /// gap's length. One undo step.
    pub fn close_gap(&mut self, track_id: &TrackId, time: Micros) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let locked = draft
            .tracks
            .iter()
            .find(|track| &track.id == track_id)
            .is_some_and(|track| bit(track.attribute, TrackAttribute::LOCK));
        if locked {
            return Err(ShellError::Locked);
        }
        let requests = cutlass_editor::close_gap(draft, track_id, time);
        if requests.is_empty() {
            return Err(ShellError::Unavailable("there is no gap there".to_owned()));
        }
        self.apply_requests(&requests)
    }

    /// Open the Close gap menu at `(x, y)` when `time` on row `track_id` is
    /// in a gap. Answers whether it opened.
    pub fn open_gap_menu(&mut self, track_id: &TrackId, time: Micros, x: f32, y: f32) -> bool {
        let gap = self
            .draft()
            .and_then(|draft| cutlass_editor::gap_at(draft, track_id, time));
        self.gap_menu = gap.map(|_| GapMenu {
            x,
            y,
            track_id: track_id.clone(),
            time,
        });
        self.gap_menu.is_some()
    }

    pub fn close_gap_menu(&mut self) {
        self.gap_menu = None;
    }

    #[must_use]
    pub fn gap_menu(&self) -> Option<&GapMenu> {
        self.gap_menu.as_ref()
    }

    /// Remember the selection for paste. The draft stays as it is.
    pub fn copy_selected(&mut self) -> Result<(), ShellError> {
        if self.selection.is_empty() {
            return Err(ShellError::Unavailable("nothing is selected".to_owned()));
        }
        let copies =
            copy_clips(self.session_draft()?, &self.selection).map_err(|miss| match miss {
                ClipboardMiss::Locked => ShellError::Locked,
                _ => ShellError::Unavailable("nothing is selected".to_owned()),
            })?;
        self.clipboard = copies;
        Ok(())
    }

    /// Copy the selection, then remove it. One undo puts the clips back.
    pub fn cut_selected(&mut self) -> Result<(), ShellError> {
        self.copy_selected()?;
        self.remove_selected()?;
        self.clip_menu = None;
        Ok(())
    }

    /// Place the copied clips at the playhead, keeping the gaps between them.
    pub fn paste(&mut self) -> Result<(), ShellError> {
        let playhead = self.playhead;
        // Refused before the clipboard is lent out, so it is never lost.
        self.session_draft()?;
        let copies = std::mem::take(&mut self.clipboard);
        let mut ids = FreshIds::new(self.session_draft()?, self.next_id);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let planned = paste_requests(self.session_draft()?, &copies, playhead, &mut fresh)
            .map_err(clipboard_error);
        let next_id = ids.next;
        self.next_id = next_id;
        self.clipboard = copies;
        let (requests, ids) = planned?;
        self.apply_requests(&requests)?;
        // A cut clip whose lane went with it calls the lane it landed on
        // its own, so the next paste goes there too.
        let mut copies = std::mem::take(&mut self.clipboard);
        if let Some(draft) = self.draft() {
            cutlass_editor::rehome(&mut copies, &requests, draft);
        }
        self.clipboard = copies;
        // The pasted clips start at the playhead; their lane may be out of
        // view, or the playhead itself.
        self.reveal = ids.first().cloned();
        self.reveal_playhead();
        self.selection = ids;
        self.clip_menu = None;
        Ok(())
    }

    #[must_use]
    pub fn has_clipboard(&self) -> bool {
        !self.clipboard.is_empty()
    }

    pub fn open_clip_menu(&mut self, x: f32, y: f32) {
        self.clip_menu = Some(ClipMenu { x, y });
    }

    pub fn close_clip_menu(&mut self) {
        self.clip_menu = None;
    }

    #[must_use]
    pub fn clip_menu(&self) -> Option<ClipMenu> {
        self.clip_menu
    }

    /// The kind of track the selected clip sits on.
    #[must_use]
    pub fn selected_track_kind(&self) -> Option<TrackType> {
        let id = self.selected()?;
        self.draft()?
            .tracks
            .iter()
            .find(|track| track.segments.iter().any(|segment| &segment.id == id))
            .map(|track| track.kind.clone())
    }

    /// The split tool is armed. A click on a clip cuts it at that time.
    #[must_use]
    pub fn blade(&self) -> bool {
        self.blade
    }

    /// Clips on a speed curve draw it on their bar.
    pub fn speed_curves_shown(&self) -> bool {
        self.speed_curves
    }

    pub fn toggle_speed_curves(&mut self) {
        self.speed_curves = !self.speed_curves;
    }

    pub fn toggle_blade(&mut self) {
        self.blade = !self.blade && self.has_clip();
        if self.blade {
            self.beating = false;
        }
    }

    /// Turn the blade off. Select uses this.
    pub fn clear_blade(&mut self) {
        self.blade = false;
    }

    /// Markers currently drawn. A clip mark past the clip is omitted.
    #[must_use]
    pub fn markers(&self) -> Vec<MarkerView> {
        let Some(draft) = self.draft() else {
            return Vec::new();
        };
        visible_marks(draft)
            .into_iter()
            .map(|mark| MarkerView {
                segment_id: mark.segment_id,
                stored_start: mark.stored_start,
                time: mark.time,
                color: mark.color,
                title: mark.title,
            })
            .collect()
    }

    #[must_use]
    pub fn marker_selected(&self, segment_id: &Option<SegmentId>, stored_start: i64) -> bool {
        self.selected_marker
            .as_ref()
            .is_some_and(|pick| &pick.segment_id == segment_id && pick.stored_start == stored_start)
    }

    pub fn select_marker(&mut self, segment_id: Option<SegmentId>, stored_start: i64) {
        let present = self
            .markers()
            .iter()
            .any(|mark| mark.segment_id == segment_id && mark.stored_start == stored_start);
        if !present {
            return;
        }
        self.selected_marker = Some(MarkerPick {
            segment_id,
            stored_start,
        });
        self.selected_beat = None;
        self.selected_transition = None;
        self.selected_keys.clear();
        self.selection.clear();
    }

    /// Drop one mark where the playhead is: on the picked clip under it, so
    /// the mark moves with the clip, or else on the ruler.
    pub fn mark_playhead(&mut self) -> Result<(), ShellError> {
        let at = self.playhead();
        let on_clip = self.draft().and_then(|draft| {
            draft
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .filter(|segment| self.selection.contains(&segment.id))
                .find(|segment| {
                    let start = segment.target.start.0;
                    start <= at.0 && at.0 < start.saturating_add(segment.target.duration.0)
                })
                .map(|segment| segment.id.clone())
        });
        self.mark_at(on_clip, at)
    }

    /// Add a mark at timeline time `at`, on `segment_id` when given, which
    /// must cover that time, or else on the ruler.
    fn mark_at(&mut self, segment_id: Option<SegmentId>, at: Micros) -> Result<(), ShellError> {
        if !self.has_clip() {
            return Err(ShellError::Unavailable(
                "marker is not available".to_owned(),
            ));
        }
        if let Some(id) = &segment_id {
            let covers = self
                .session_draft()?
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .any(|segment| {
                    let start = segment.target.start.0;
                    &segment.id == id
                        && start <= at.0
                        && at.0 < start.saturating_add(segment.target.duration.0)
                });
            if !covers {
                return Err(ShellError::Unavailable(
                    "the marker missed the clip".to_owned(),
                ));
            }
        }
        let material_id = MaterialId::new(self.fresh("time-mark"));
        self.apply(Request::AddTimeMark {
            segment_id,
            at: Micros(at.0.max(0)),
            color: MARKER_COLOR.to_owned(),
            material_id,
        })
    }

    fn remove_selected_marker(&mut self) -> Result<(), ShellError> {
        let Some(pick) = self.selected_marker.clone() else {
            return Ok(());
        };
        let present = self.markers().iter().any(|mark| {
            mark.segment_id == pick.segment_id && mark.stored_start == pick.stored_start
        });
        if !present {
            self.selected_marker = None;
            return Ok(());
        }
        self.apply(Request::RemoveTimeMark {
            segment_id: pick.segment_id,
            start: Micros(pick.stored_start),
        })?;
        self.selected_marker = None;
        Ok(())
    }

    /// The beat tool is armed. A click on an audio clip drops a beat.
    #[must_use]
    pub fn beating(&self) -> bool {
        self.beating
    }

    pub fn toggle_beat(&mut self) {
        self.beating = !self.beating && self.has_clip();
        if self.beating {
            self.blade = false;
        }
    }

    /// Turn the beat tool off. Select uses this.
    pub fn clear_beat(&mut self) {
        self.beating = false;
    }

    /// Beats currently drawn. A beat outside the clip is omitted.
    #[must_use]
    pub fn beats(&self) -> Vec<BeatView> {
        let Some(draft) = self.draft() else {
            return Vec::new();
        };
        visible_beats(draft)
            .into_iter()
            .map(|beat| BeatView {
                segment_id: beat.segment_id,
                source: beat.source,
                time: beat.time,
            })
            .collect()
    }

    #[must_use]
    pub fn beat_selected(&self, segment_id: &SegmentId, source: i64) -> bool {
        self.selected_beat
            .as_ref()
            .is_some_and(|pick| &pick.segment_id == segment_id && pick.source == source)
    }

    pub fn select_beat(&mut self, segment_id: SegmentId, source: i64) {
        let present = self
            .beats()
            .iter()
            .any(|beat| beat.segment_id == segment_id && beat.source == source);
        if !present {
            return;
        }
        self.selected_beat = Some(BeatPick { segment_id, source });
        self.selected_marker = None;
        self.selected_transition = None;
        self.selected_keys.clear();
        self.selection.clear();
    }

    /// Drop a beat on an audio clip. The stored time is the source time, so a
    /// later move carries the mark.
    pub fn drop_beat(&mut self, segment_id: SegmentId, x: f64, y: f64) -> Result<(), ShellError> {
        if !self.has_clip() {
            return Err(ShellError::Unavailable("beat is not available".to_owned()));
        }
        let x = self.time_zero_x(x);
        let scale = self.scale();
        let source = {
            let draft = self.session_draft()?;
            let hit = hit_test(draft, scale, Pointer { x, y })
                .map_err(|_| ShellError::Unavailable("the beat missed the clip".to_owned()))?;
            let Some(hit) = hit else {
                return Err(ShellError::Unavailable(
                    "the beat missed the clip".to_owned(),
                ));
            };
            if hit.segment_id.as_ref() != Some(&segment_id) {
                return Err(ShellError::Unavailable(
                    "the beat missed the clip".to_owned(),
                ));
            }
            if !track_holds_beats(&hit.lane.kind) {
                return Err(ShellError::Unavailable(
                    "a beat belongs on audio".to_owned(),
                ));
            }
            let (segment, _) = locate(draft, &segment_id)
                .ok_or_else(|| ShellError::Unavailable("the beat missed the clip".to_owned()))?;
            source_time_at(segment, Micros(hit.time.0.max(0)))
                .ok_or_else(|| ShellError::Unavailable("the beat missed the clip".to_owned()))?
        };
        let material_id = MaterialId::new(self.fresh("beats"));
        self.apply(Request::AddBeat {
            segment_id,
            source: Micros(source),
            material_id,
        })
    }

    fn remove_selected_beat(&mut self) -> Result<(), ShellError> {
        let Some(pick) = self.selected_beat.clone() else {
            return Ok(());
        };
        let present = self
            .beats()
            .iter()
            .any(|beat| beat.segment_id == pick.segment_id && beat.source == pick.source);
        if !present {
            self.selected_beat = None;
            self.selected_transition = None;
            self.selected_keys.clear();
            return Ok(());
        }
        self.apply(Request::RemoveBeat {
            segment_id: pick.segment_id,
            source: Micros(pick.source),
        })?;
        self.selected_beat = None;
        self.selected_transition = None;
        self.selected_keys.clear();
        Ok(())
    }

    /// Any lane has a clip. An empty cut leaves the blade off.
    #[must_use]
    pub fn has_clip(&self) -> bool {
        self.draft()
            .is_some_and(|draft| draft.tracks.iter().any(|track| !track.segments.is_empty()))
    }

    /// Cut the selected clip at the playhead.
    pub fn split_selected(&mut self) -> Result<(), ShellError> {
        let segment_id = self.selected().cloned().ok_or(ShellError::NoProject)?;
        self.split_clip(segment_id, self.playhead)
    }

    /// Cut the clip under the playhead. The selection wins when it covers that time.
    pub fn split_playhead(&mut self) -> Result<(), ShellError> {
        let at = self.playhead;
        let segment_id = self
            .clip_under(at)
            .ok_or_else(|| ShellError::Unavailable("split is not available".to_owned()))?;
        self.split_clip(segment_id, at)
    }

    /// Delete the part of the clip under the playhead before it (`Start`) or after it (`End`).
    ///
    /// The selection wins when it covers the playhead. Each side must keep a
    /// frame, as in a split. After a left delete the playhead goes to the
    /// clip's new start, so the frame under it stays the same with the magnet on.
    pub fn delete_side(&mut self, edge: TrimEdge) -> Result<(), ShellError> {
        let at = self.playhead;
        let request = cutlass_editor::delete_side(self.session_draft()?, &self.selection, at, edge)
            .ok_or_else(|| ShellError::Unavailable("delete is not available".to_owned()))?;
        let Request::Trim { segment_id, .. } = &request else {
            return Err(ShellError::Unavailable(
                "delete is not available".to_owned(),
            ));
        };
        let segment_id = segment_id.clone();
        self.refuse_locked(&segment_id)?;
        self.apply(request)?;
        if edge == TrimEdge::Start
            && let Some((segment, _)) = self.draft().and_then(|draft| locate(draft, &segment_id))
        {
            let start = segment.target.start;
            self.seek(start);
        }
        self.select(Some(segment_id));
        Ok(())
    }

    /// Cut one clip at a lane pixel. `x` is from the left of the lanes.
    pub fn split_pointer(
        &mut self,
        segment_id: SegmentId,
        x: f64,
        y: f64,
    ) -> Result<(), ShellError> {
        let x = self.time_zero_x(x);
        let draft = self.session_draft()?;
        let time = match hit_test(draft, self.scale(), Pointer { x, y }) {
            Ok(Some(hit)) => hit.time,
            Ok(None) | Err(_) => {
                return Err(ShellError::Unavailable("split is not available".to_owned()));
            }
        };
        self.split_clip(segment_id, time)
    }

    fn clip_under(&self, time: Micros) -> Option<SegmentId> {
        cutlass_editor::clip_under(self.draft()?, &self.selection, time)
    }

    /// Cut one clip. Each piece must keep at least one frame. The original id stays selected.
    pub fn split_clip(&mut self, segment_id: SegmentId, at: Micros) -> Result<(), ShellError> {
        self.refuse_locked(&segment_id)?;
        let draft = self.session_draft()?;
        if locate(draft, &segment_id).is_none() {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        }
        if !cutlass_editor::can_cut_at(draft, &segment_id, at) {
            return Err(ShellError::Unavailable("split is not available".to_owned()));
        }
        let right_id = SegmentId::new(self.fresh("seg"));
        self.apply(Request::Split {
            segment_id: segment_id.clone(),
            at,
            right_id,
        })?;
        self.select(Some(segment_id));
        Ok(())
    }

    /// Show `message` under the timeline, and record it at INFO with the
    /// place that raised it.
    #[track_caller]
    pub fn set_notice(&mut self, message: impl Into<String>) {
        let message = message.into();
        let place = std::panic::Location::caller();
        cutlass_logger::info!(
            "notice ({}:{}): {message}",
            notice_file(place.file()),
            place.line()
        );
        self.show_notice(message);
    }

    /// Show a refusal or failure under the timeline, and record it at WARN
    /// with the place that raised it, so the log keeps the cause.
    #[track_caller]
    pub fn notice_error(&mut self, error: &dyn std::fmt::Display) {
        let message = error.to_string();
        let place = std::panic::Location::caller();
        cutlass_logger::warn!(
            "notice ({}:{}): {message}",
            notice_file(place.file()),
            place.line()
        );
        self.show_notice(message);
    }

    fn show_notice(&mut self, message: String) {
        self.notice = message;
        self.notice_since = Instant::now();
    }

    pub fn unavailable(&mut self, control: &str) {
        self.set_notice(format!("{control} is not available"));
    }

    /// How long the notice has shown.
    pub fn notice_age(&self) -> Duration {
        self.notice_since.elapsed()
    }

    /// Drop the notice once it has faded out.
    pub fn expire_notice(&mut self) {
        if self.notice_age() >= NOTICE_SHOWN {
            self.notice.clear();
        }
    }

    /// Writes the export `request` names.
    ///
    /// PNG writes the frame at the playhead at once. Anything else runs as a
    /// job: a movie, or the sound alone when the pictures are off, then a
    /// GIF and a caption file beside it when asked. The window shows the
    /// job's progress; Cancel leaves no file. A codec this machine cannot
    /// encode is refused before anything is written.
    pub fn export(&mut self, request: ExportRequest) -> Result<(), ShellError> {
        cutlass_logger::info!("export asked: {request:?}");
        self.export_left_out = None;
        self.open_offscreen();
        if request.codec == CodecId::Png {
            return self.export_png(request);
        }
        let plan = self.export_plan(&request)?;
        if !request.replace
            && let Some(taken) = plan.paths().into_iter().find(|path| path.exists())
        {
            return Err(ShellError::Overwrite(taken));
        }
        self.run_export(plan)
    }

    /// The loudness and peaks of the whole cut's mix in the default format
    /// (48 kHz stereo), read before the file clips it at full scale: as it
    /// sums, and as an export mastered with `ceiling` and `loudness` (see
    /// [`SoundFormat`]) carries it, with the gain its target took. Nothing
    /// is written.
    pub fn measure_mix(
        &mut self,
        ceiling: Option<f32>,
        loudness: Option<f32>,
    ) -> Result<(cutlass_export::Levels, cutlass_export::SoundMeasure), ShellError> {
        let raw = self.measure_mix_as(SoundFormat {
            ceiling: None,
            loudness: None,
            ..SoundFormat::default()
        })?;
        let mastered = self.measure_mix_as(SoundFormat {
            ceiling,
            loudness,
            ..SoundFormat::default()
        })?;
        Ok((raw.levels, mastered))
    }

    fn measure_mix_as(
        &mut self,
        sound: SoundFormat,
    ) -> Result<cutlass_export::SoundMeasure, ShellError> {
        let draft = self.session_draft()?.clone();
        let range = self.export_range(&draft, ExportSpan::Whole)?;
        let request = loudness::mix_request(&draft, range, sound);
        let root = self.path.clone();
        let audio = cutlass_export::file_audio(&self.readers, &draft, root.as_deref());
        cutlass_export::measure_sound(&draft, &request, audio, None).map_err(export_failure)
    }

    fn export_png(&mut self, request: ExportRequest) -> Result<(), ShellError> {
        if !SHORT_SIDES.contains(&request.short_side) {
            return Err(ShellError::Unavailable(
                "the short side is not one of the steps".to_owned(),
            ));
        }
        if request.path.exists() && !request.replace {
            return Err(ShellError::Overwrite(request.path));
        }
        let root = self.path.clone();
        let draft = self.session_draft()?;
        let (width, height) = self.scaled_canvas(request.short_side)?;
        let params = CodecParams::video(request.codec, width, height);
        if let Err(error) = self.encoders.open(&params) {
            return Err(ShellError::CodecDeclined(error.to_string()));
        }
        let Ok(short_side) = u32::try_from(request.short_side) else {
            return Err(ShellError::Unavailable(
                "the short side is not one of the steps".to_owned(),
            ));
        };
        let rate = draft.frame_rate().unwrap_or(FrameRate::FPS_30);
        let range = playhead_frame(rate, self.playhead)?;
        let export_request = cutlass_export::ExportRequest {
            range,
            short_side,
            codec: CodecId::Png,
            bitrate: 0,
            frame_rate: rate,
            container: cutlass_codec::ContainerId::Still,
            audio: None,
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: ProresProfile::Standard,
        };
        let mut encoders = EncodeFactory::new();
        cutlass_png::register_encoders(&mut encoders);
        let mut mux = cutlass_still::StillMux::new();
        let mut device = SoftwareDevice::new();
        let left_out = self.left_out(draft, &[&export_request.range]);
        cutlass_export::export(
            cutlass_export::ExportRun {
                draft,
                device: &mut device,
                request: &export_request,
                factory: &encoders,
                readers: &self.readers,
                mux: &mut mux,
                destination: None,
                root: root.as_deref(),
                fonts: &*self.face,
                // A GPU device, so an effect clip is in the file.
                renderer: self.export_renderer(),
                progress: None,
            },
            |_, _, _, _| Ok(cutlass_eval::ClipPcm::Missing),
        )
        .map_err(export_failure)?;
        let Some(bytes) = mux.bytes() else {
            return Err(ShellError::Unavailable(
                "export did not finish a file".to_owned(),
            ));
        };
        write_replaced(&request.path, bytes)?;
        self.export_left_out = left_out;
        Ok(())
    }

    /// What a job export writes, checked before it starts.
    fn export_plan(&mut self, request: &ExportRequest) -> Result<ExportPlan, ShellError> {
        if !request.picture && !request.sound && request.gif.is_none() {
            return Err(ShellError::Unavailable(
                "turn on the video, the audio or the GIF".to_owned(),
            ));
        }
        if request.path.is_dir() {
            return Err(ShellError::Io("the export path is a folder".to_owned()));
        }
        if request.path.file_stem().is_none_or(|stem| stem.is_empty())
            || cutlass_export::part_path(&request.path).is_none()
        {
            return Err(ShellError::Io("the export has no file name".to_owned()));
        }
        let draft = match request.span {
            ExportSpan::Library => self.library_cut()?,
            _ => self.session_draft()?.clone(),
        };
        let range = self.export_range(&draft, request.span)?;
        let frame_rate = request
            .frame_rate
            .or_else(|| draft.frame_rate())
            .unwrap_or(FrameRate::FPS_30);
        let base = cutlass_export::ExportRequest {
            range: range.clone(),
            short_side: 0,
            codec: request.codec,
            bitrate: 0,
            frame_rate,
            container: cutlass_codec::ContainerId::Isobmff,
            audio: None,
            sidecar: None,
            late_by: 0,
            constant_rate: request.constant_rate,
            prores: request.prores,
        };
        let captions = request.captions.map(|kind| cutlass_export::SidecarRequest {
            kind,
            name: request
                .path
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_default(),
        });
        let mut main = None;
        if request.picture {
            main = Some(self.movie_output(request, &base, captions.clone())?);
        } else if request.sound {
            let audio = request.audio.export();
            let container = request.audio.container();
            main = Some(ExportOutput::Sound {
                path: request.path.with_extension(request.audio.extension()),
                request: cutlass_export::ExportRequest {
                    audio: Some(audio),
                    container,
                    ..base.clone()
                },
            });
        }
        let gif = request.gif.map(|gif| ExportOutput::Gif {
            path: request.path.with_extension(gif.extension()),
            looped: gif.looped,
            request: cutlass_export::ExportRequest {
                short_side: gif.short_side,
                codec: if gif.webp {
                    CodecId::Webp
                } else {
                    CodecId::Gif
                },
                frame_rate: gif.frame_rate,
                container: cutlass_codec::ContainerId::Still,
                ..base.clone()
            },
        });
        if let Some(ExportOutput::Gif { request, .. }) = &gif {
            cutlass_export::validate(request).map_err(export_failure)?;
        }
        // Without a movie to carry them, the captions are written alone.
        let captions = match (&main, captions) {
            (Some(ExportOutput::Movie { .. }), _) | (_, None) => None,
            (_, Some(sidecar)) => {
                let body = cutlass_export::sidecar_text(&draft, &range, sidecar.kind)
                    .map_err(export_failure)?;
                Some((sidecar, body))
            }
        };
        Ok(ExportPlan {
            draft,
            outputs: main.into_iter().chain(gif).collect(),
            replace: request.replace,
            captions,
            folder: request
                .path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_default(),
        })
    }

    /// The movie a request names, with its encoder probed on this machine.
    fn movie_output(
        &self,
        request: &ExportRequest,
        base: &cutlass_export::ExportRequest,
        captions: Option<cutlass_export::SidecarRequest>,
    ) -> Result<ExportOutput, ShellError> {
        let Ok(short_side) = u32::try_from(request.short_side) else {
            return Err(ShellError::Unavailable(
                "the short side is not one of the steps".to_owned(),
            ));
        };
        if !SHORT_SIDES.contains(&request.short_side) {
            return Err(ShellError::Unavailable(
                "the short side is not one of the steps".to_owned(),
            ));
        }
        let bitrate = match request.bitrate {
            Some(0) => {
                return Err(ShellError::Unavailable(
                    "the bitrate is not a number of bits a second".to_owned(),
                ));
            }
            Some(rate) => rate.min(MAX_BITRATE),
            None => request.quality.bitrate(short_side, request.codec),
        };
        if request.codec == CodecId::Mpeg2
            && let Some(why) =
                self.mpeg2_refusal(request.short_side, Some(base.frame_rate), bitrate)
        {
            return Err(ShellError::Unavailable(why));
        }
        let (width, height) = self.scaled_canvas(request.short_side)?;
        let mut params = CodecParams::with_format(
            request.codec,
            width,
            height,
            cutlass_decode::PixelFormat::Rgba8,
        );
        if request.codec == CodecId::Prores {
            params.extra = request.prores.code().to_vec();
        }
        if let Err(error) = self.encoders.open(&params) {
            return Err(ShellError::CodecDeclined(error.to_string()));
        }
        if !matches!(
            request.codec,
            CodecId::H264
                | CodecId::Hevc
                | CodecId::Mpeg4
                | CodecId::Prores
                | CodecId::Mjpeg
                | CodecId::Vp8
                | CodecId::Vp9
                | CodecId::Av1
                | CodecId::Mpeg2
        ) {
            return Err(ShellError::ExportUnavailable);
        }
        // The destination's extension names the file; each holds its own
        // codecs, by the table every shell shares.
        let format = cutlass_export::MovieFormat::of_path(&request.path).ok_or_else(|| {
            ShellError::Unavailable(
                "a movie is written as MP4, MOV, MKV, WebM, AVI or TS".to_owned(),
            )
        })?;
        if let Some(why) =
            format.refusal(request.codec, request.sound.then_some(request.audio.codec))
        {
            return Err(ShellError::Unavailable(why));
        }
        let movie = cutlass_export::ExportRequest {
            short_side,
            bitrate,
            audio: request.sound.then(|| request.audio.export()),
            sidecar: captions,
            container: format.container(),
            ..base.clone()
        };
        cutlass_export::validate(&movie).map_err(export_failure)?;
        Ok(ExportOutput::Movie {
            path: request.path.clone(),
            request: movie,
        })
    }

    /// Write `plan` as a job. When it lands, [`Self::exported`] names the
    /// main file.
    fn run_export(&mut self, plan: ExportPlan) -> Result<(), ShellError> {
        self.refuse_busy()?;
        let root = self.path.clone();
        let readers = self.readers.clone();
        let encoders = self.encoders.clone();
        let fonts = Arc::clone(&self.face);
        // A GPU device, so an effect clip is in the file.
        let gpu = self.export_gpu();
        let pictures: Vec<&TimeRange> = plan
            .outputs
            .iter()
            .filter_map(|output| match output {
                ExportOutput::Movie { request, .. } | ExportOutput::Gif { request, .. } => {
                    Some(&request.range)
                }
                ExportOutput::Sound { .. } => None,
            })
            .collect();
        let left_out = self.left_out(&plan.draft, &pictures);
        let first = plan.paths().into_iter().next().unwrap_or_default();
        let name = first
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.exported = None;
        self.start_job("Export", move |progress| {
            let renderer = gpu.map(|(device, queue)| cutlass_render::Renderer::new(device, queue));
            // GIF and WebP pictures come from the Rust encoders, whose
            // packets the animation is built from.
            let mut gifs = EncodeFactory::new();
            cutlass_gif::register_encoders(&mut gifs);
            cutlass_webp::register_encoders(&mut gifs);
            let steps = plan.outputs.len().max(1);
            let mut written = Ok(());
            for (step, output) in plan.outputs.iter().enumerate() {
                let path = output.path();
                let file = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                progress.stage(&format!("Writing {file}"));
                let mut report = |done: u64, total: u64| {
                    if total > 0 {
                        let part = done as f32 / total as f32;
                        progress.fraction((step as f32 + part) / steps as f32);
                    }
                    !progress.cancelled()
                };
                let sources = cutlass_export::MovieSources {
                    draft: &plan.draft,
                    root: root.as_deref(),
                    readers: &readers,
                    fonts: &*fonts,
                    renderer: renderer.as_ref(),
                    encoders: &encoders,
                };
                // An export that may not replace a file found its place
                // free before it started, and writing takes a while. So
                // it is written beside its place and moved there only if
                // the place is still free: a file that appeared meanwhile
                // is not written over unasked.
                let staged = if plan.replace {
                    None
                } else {
                    staged_path(path)
                };
                let path = staged.as_deref().unwrap_or(path);
                written = match output {
                    ExportOutput::Movie { request, .. } => {
                        cutlass_export::write_movie(&sources, request, path, &mut report)
                            .map(|_| ())
                    }
                    ExportOutput::Sound { request, .. } => {
                        cutlass_export::write_sound(&sources, request, path, &mut report)
                    }
                    ExportOutput::Gif {
                        request, looped, ..
                    } => cutlass_export::write_animation(
                        &cutlass_export::MovieSources {
                            encoders: &gifs,
                            ..sources
                        },
                        request,
                        *looped,
                        path,
                        &mut report,
                    )
                    .map(|_| ()),
                };
                if let Some(staged) = &staged {
                    written = written.and_then(|()| {
                        place_new(staged, output.path())
                            .map_err(|error| cutlass_export::ExportError::File(error.to_string()))
                    });
                    if written.is_err() {
                        let _ = std::fs::remove_file(staged);
                    }
                }
                if let Err(error) = &written {
                    cutlass_logger::error!("export {}: {error}", output.path().display());
                    break;
                }
            }
            if written.is_ok()
                && let Some((sidecar, body)) = &plan.captions
            {
                let extension = match sidecar.kind {
                    SidecarKind::Plain => "txt",
                    _ => "srt",
                };
                written = cutlass_export::write_sidecar(
                    &plan.folder,
                    &format!("{}.{extension}", sidecar.name),
                    body,
                )
                .map(|_| ());
            }
            Box::new(move |shell: &mut Shell| {
                let written = written.map_err(export_failure);
                // An export the assistant asked for is answered from what
                // became of this job, not from whatever the window shows
                // when the assistant next asks.
                shell.agent_export_landed(&first, written.as_ref(), left_out.as_ref());
                written?;
                shell.set_notice(format!("Exported {name}"));
                shell.exported = Some(first);
                shell.export_left_out = left_out;
                Ok(())
            })
        })
    }

    /// Ask for the picked library cards and folders to be exported: the
    /// files in them, folders opened all the way down, played end to end
    /// as one movie. The export that follows with [`ExportSpan::Library`]
    /// writes them; the timeline is not touched.
    pub fn export_library(&mut self, picked: &[String]) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let files = cutlass_editor::picked_files(draft, self.library_store(), picked);
        if cutlass_editor::library_cut(draft, &files).is_none() {
            return Err(ShellError::Unavailable(
                "there is no file to export there".to_owned(),
            ));
        }
        self.library_export = files;
        Ok(())
    }

    /// The library files waiting to be exported, as material ids.
    #[must_use]
    pub fn library_export(&self) -> &[String] {
        &self.library_export
    }

    /// Forget the library files asked for export, so the next export is
    /// of the timeline.
    pub fn clear_library_export(&mut self) {
        self.library_export.clear();
    }

    /// The cut of the library files asked for export.
    fn library_cut(&self) -> Result<Draft, ShellError> {
        cutlass_editor::library_cut(self.session_draft()?, &self.library_export)
            .ok_or_else(|| ShellError::Unavailable("there is no file to export there".to_owned()))
    }

    /// The stretch of the timeline `span` names.
    fn export_range(&self, draft: &Draft, span: ExportSpan) -> Result<TimeRange, ShellError> {
        let range = match span {
            // The stored length can lag the clips, so the end is where the
            // timeline shows the cut ending.
            ExportSpan::Whole => TimeRange::new(0, self.cut_duration().0),
            ExportSpan::Selected => {
                let picked = draft
                    .tracks
                    .iter()
                    .flat_map(|track| &track.segments)
                    .filter(|segment| self.selection.contains(&segment.id))
                    .map(|segment| {
                        (
                            segment.target.start.0,
                            segment.target.start.0 + segment.target.duration.0,
                        )
                    })
                    .reduce(|(start, end), (from, to)| (start.min(from), end.max(to)));
                let Some((start, end)) = picked else {
                    return Err(ShellError::Unavailable("no clip is selected".to_owned()));
                };
                TimeRange::new(start, end - start)
            }
            // The cut made of the files starts at zero and ends with its
            // last clip.
            ExportSpan::Library => TimeRange::new(0, draft.duration.0),
            ExportSpan::Marked => {
                let (start, end) = self.marked_span().ok_or_else(|| {
                    ShellError::Unavailable("mark an in or an out first".to_owned())
                })?;
                TimeRange::new(start.0, end.0 - start.0)
            }
        };
        if range.duration.0 <= 0 {
            return Err(ShellError::Unavailable(
                "there is nothing to export".to_owned(),
            ));
        }
        Ok(range)
    }

    /// Why an MPEG-2 export at `short_side` and `frame_rate` (`None` is the
    /// project's) cannot be written, or `None` when Main profile holds it.
    /// `bitrate` zero leaves the rate to the quality step. Asked before the
    /// job starts, so a picture past 1920×1152, 1080p at 50 or 60 Hz, or a
    /// frame rate MPEG-2 does not list is named in the dialog.
    pub fn mpeg2_refusal(
        &self,
        short_side: i32,
        frame_rate: Option<FrameRate>,
        bitrate: u32,
    ) -> Option<String> {
        let rate = frame_rate
            .or_else(|| self.draft().and_then(Draft::frame_rate))
            .unwrap_or(FrameRate::FPS_30);
        let size = match self.scaled_canvas(short_side) {
            Ok(size) => size,
            Err(error) => return Some(error.to_string()),
        };
        let (width, height) = cutlass_export::coded_size(CodecId::Mpeg2, size);
        let fps = f64::from(rate.numerator) / f64::from(rate.denominator.max(1));
        match cutlass_mpeg2::main_profile_level(width, height, fps, bitrate) {
            Ok(_) => None,
            Err(cutlass_decode::CodecError::Unsupported { what }) => Some(format!(
                "MPEG-2 cannot carry {width}×{height} at {}: {what}",
                cutlass_editor::rate_label(rate)
            )),
            Err(error) => Some(format!("MPEG-2 cannot carry this export: {error}")),
        }
    }

    /// An encoder for `codec` opens on this machine.
    pub fn encodes(&self, codec: CodecId) -> bool {
        // Export hands the encoder RGBA pictures, so ask for those.
        self.encoders
            .open(&CodecParams::with_format(
                codec,
                1280,
                720,
                cutlass_decode::PixelFormat::Rgba8,
            ))
            .is_ok()
    }

    /// The movie the last export wrote, until the next export starts.
    pub fn exported(&self) -> Option<&Path> {
        self.exported.as_deref()
    }

    /// Save the picture at the playhead to `path` at the canvas size, as
    /// JPEG for a `.jpg` or `.jpeg` name, WebP for `.webp`, and PNG
    /// otherwise. It runs as a
    /// job; when it lands it is offered like a finished export.
    /// Write a copy of the log, the previous file then the current one, to
    /// `path`. Before the log opened, it is the Cutlass root's logs folder.
    pub fn export_log(path: &Path) -> Result<(), ShellError> {
        if path.is_dir() {
            return Err(ShellError::Io("the log path is a folder".to_owned()));
        }
        let directory = cutlass_logger::directory().unwrap_or_else(|| Self::home().logs());
        cutlass_logger::export(&directory, path)
            .map_err(|error| ShellError::Io(format!("the log was not saved: {error}")))
    }

    pub fn export_still(&mut self, path: &Path) -> Result<(), ShellError> {
        self.refuse_busy()?;
        let draft = self.session_draft()?.clone();
        let typed = |names: &[&str]| {
            path.extension()
                .is_some_and(|typed| names.iter().any(|name| typed.eq_ignore_ascii_case(name)))
        };
        let format = if typed(&["jpg", "jpeg"]) {
            cutlass_export::StillFormat::Jpeg
        } else if typed(&["webp"]) {
            cutlass_export::StillFormat::Webp
        } else {
            cutlass_export::StillFormat::Png
        };
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .filter(|_| cutlass_export::part_path(path).is_some())
            .ok_or_else(|| ShellError::Io("the still has no file name".to_owned()))?;
        if path.is_dir() {
            return Err(ShellError::Io("the still path is a folder".to_owned()));
        }
        let time = self.playhead;
        let root = self.path.clone();
        let readers = self.readers.clone();
        let encoders = self.encoders.clone();
        let fonts = Arc::clone(&self.face);
        self.export_left_out = None;
        self.open_offscreen();
        let gpu = self.export_gpu();
        let left_out = self.left_out(&draft, &[&TimeRange::new(time.0, 1)]);
        let destination = path.to_path_buf();
        self.exported = None;
        self.start_job("Still", move |progress| {
            progress.stage(&format!("Writing {name}"));
            let renderer = gpu.map(|(device, queue)| cutlass_render::Renderer::new(device, queue));
            let written = cutlass_export::write_still(
                &cutlass_export::MovieSources {
                    draft: &draft,
                    root: root.as_deref(),
                    readers: &readers,
                    fonts: &*fonts,
                    renderer: renderer.as_ref(),
                    encoders: &encoders,
                },
                time,
                format,
                &destination,
            );
            Box::new(move |shell: &mut Shell| {
                written.map_err(export_failure)?;
                shell.set_notice(format!("Saved {name}"));
                shell.exported = Some(destination);
                shell.export_left_out = left_out;
                Ok(())
            })
        })
    }

    /// Stop offering the last export.
    pub fn forget_export(&mut self) {
        self.exported = None;
    }

    pub fn drag_timeline(&mut self, delta_y: f32, window_height: f32) {
        let chrome = tokens::HEAD_HEIGHT + tokens::SPLIT + tokens::PREVIEW_MIN_HEIGHT;
        let max_timeline = (window_height - chrome).max(tokens::TIMELINE_MIN);
        self.timeline_height =
            (self.timeline_height - delta_y).clamp(tokens::TIMELINE_MIN, max_timeline);
    }

    pub fn drag_library(&mut self, delta_x: f32, window_width: f32) {
        let max = self.side_max(window_width, self.inspector_width, tokens::LIBRARY_MIN);
        self.library_width = (self.library_width + delta_x).clamp(tokens::LIBRARY_MIN, max);
    }

    pub fn drag_inspector(&mut self, delta_x: f32, window_width: f32) {
        let max = self.side_max(window_width, self.library_width, tokens::INSPECTOR_MIN);
        self.inspector_width = (self.inspector_width - delta_x).clamp(tokens::INSPECTOR_MIN, max);
    }

    pub fn preview_width(&self, window_width: f32) -> f32 {
        window_width - self.library_width - self.inspector_width - tokens::SPLIT * 2.0
    }

    pub fn timecode(&self) -> String {
        self.timecode_at(self.playhead)
    }

    pub fn timecode_at(&self, time: Micros) -> String {
        let Some(draft) = self.draft() else {
            return "00:00:00:00".to_owned();
        };
        draft
            .timecode(time)
            .map(format_timecode)
            .unwrap_or_else(|| "00:00:00:00".to_owned())
    }

    fn import_medium(&mut self, probed: Probed, stored: String) -> Result<(), ShellError> {
        let request = self.medium_request(probed, stored);
        self.apply(request)
    }

    /// The request that adds `probed`, stored at `stored`, to the library.
    fn medium_request(&mut self, probed: Probed, stored: String) -> Request {
        match probed {
            Probed::Video {
                meta,
                width,
                height,
                duration,
                has_audio,
            } => {
                let material_id = self.fresh("mat");
                let mut material = MaterialVideo::new(material_id.as_str());
                material.kind = meta.as_str().to_owned();
                material.path = stored;
                material.duration = Micros(duration);
                material.width = width;
                material.height = height;
                material.has_audio = has_audio;
                Request::Import {
                    medium: ImportedMedium::Video(Box::new(material)),
                }
            }
            Probed::Audio { duration } => {
                let material_id = self.fresh("mat");
                let material = MaterialAudio {
                    id: MaterialId::new(&material_id),
                    kind: MetaType::Music.as_str().to_owned(),
                    path: stored,
                    duration: Micros(duration),
                    ..MaterialAudio::default()
                };
                Request::Import {
                    medium: ImportedMedium::Audio(Box::new(material)),
                }
            }
        }
    }

    pub(crate) fn apply(&mut self, request: Request) -> Result<(), ShellError> {
        if self.all_captions
            && let Some(draft) = self.draft()
        {
            let every = cutlass_editor::for_every_caption(draft, &request);
            return self.apply_requests(&every);
        }
        self.apply_requests(std::slice::from_ref(&request))
    }

    /// Whether a caption's look and place changes style every caption on
    /// its subtitle row. On at first.
    #[must_use]
    pub fn all_captions(&self) -> bool {
        self.all_captions
    }

    /// Style every caption on a subtitle row together, or one at a time.
    pub fn set_all_captions(&mut self, on: bool) {
        self.all_captions = on;
    }

    /// The selected clip is a caption on a subtitle row, where "Apply to
    /// all main captions" reaches.
    #[must_use]
    pub fn on_main_captions(&self) -> bool {
        match (self.draft(), self.selected()) {
            (Some(draft), Some(segment_id)) => {
                cutlass_editor::main_caption_lane(draft, segment_id).is_some()
            }
            _ => false,
        }
    }

    fn apply_requests(&mut self, requests: &[Request]) -> Result<(), ShellError> {
        if let Some(lane) = self.gap_lane.take() {
            let mut all = Vec::with_capacity(requests.len() + 1);
            all.push(lane);
            all.extend_from_slice(requests);
            return self.apply_requests(&all);
        }
        let kind = requests
            .first()
            .map(|request| (std::mem::discriminant(request), self.selected().cloned()));
        // The cameras as they were, to see what the edit changed of them. A
        // held edit is looked at once it is let go, from where it began.
        let cameras = match (self.holding, &self.cover_from) {
            (true, Some(_)) => None,
            _ => self.draft().map(cutlass_editor::camera_shots),
        };
        let session = self.session.as_mut().ok_or(ShellError::NoProject)?;
        let revision = session.revision();
        let joins = self.holding
            && kind.is_some()
            && self
                .held_edit
                .as_ref()
                .is_some_and(|(held, at)| Some(held) == kind.as_ref() && *at == revision);
        let applied = if joins {
            session.fold(revision, requests)
        } else {
            session.apply(revision, requests)
        };
        let next = match applied {
            Ok(next) => next,
            Err(error) => {
                let error = ShellError::Edit(error);
                cutlass_logger::warn!(
                    "edit {} refused at revision {revision}: {error}",
                    request_names(requests)
                );
                return Err(error);
            }
        };
        if joins {
            // A held slider folds one edit per frame; only DEBUG keeps those.
            cutlass_logger::debug!(
                "edit {} folded into revision {next}",
                request_names(requests)
            );
        } else {
            cutlass_logger::info!(
                "edit {}: revision {revision} to {next}",
                request_names(requests)
            );
        }
        self.held_edit = if self.holding {
            kind.map(|kind| (kind, next))
        } else {
            None
        };
        match cameras {
            Some(cameras) if self.holding => self.cover_from = Some(cameras),
            Some(cameras) => self.cover_cameras(&cameras),
            None => {}
        }
        Ok(())
    }

    /// Whether the pointer is held down this frame. While it is, edits of
    /// one kind to one clip in a row join one undo step, so a slider drag
    /// shows each value and undoes in one go. Letting go ends the step.
    pub fn hold_edits(&mut self, holding: bool) {
        self.holding = holding;
        if !holding {
            self.held_edit = None;
            if let Some(cameras) = self.cover_from.take() {
                self.cover_cameras(&cameras);
            }
            if let Some(segment_id) = self.refill.take() {
                self.refill_copy(&segment_id);
            }
        }
    }

    /// Clip `segment_id` plays at a new speed: with Optical flow on, its
    /// copy for that speed is made, now or once the pointer is let go.
    fn speed_changed(&mut self, segment_id: SegmentId) {
        if self.holding {
            self.refill = Some(segment_id);
        } else {
            self.refill_copy(&segment_id);
        }
    }

    fn session_draft(&self) -> Result<&Draft, ShellError> {
        self.draft().ok_or(ShellError::NoProject)
    }

    /// A new id `prefix-N`, past every `prefix-N` the open draft already
    /// holds. The counter starts at zero each launch, so a reopened project
    /// would otherwise get ids it already uses and the edit would be refused.
    fn fresh(&mut self, prefix: &str) -> String {
        let taken = self
            .draft()
            .map_or(0, |draft| highest_suffix(draft, prefix));
        self.next_id = self.next_id.max(taken).saturating_add(1);
        format!("{prefix}-{}", self.next_id)
    }

    fn scale(&self) -> TimelineScale {
        TimelineScale {
            lane_height: tokens::LANE_HEIGHT,
            pixel_size: self.pixel_size,
            // The desktop adds and removes tracks, so an empty one stays.
            empty_lanes: true,
        }
    }

    fn zoom_bounds(&self) -> ZoomBounds {
        let rate = self
            .draft()
            .and_then(Draft::frame_rate)
            .unwrap_or(FrameRate::FPS_30);
        ZoomBounds {
            lane_width: self.lane_width,
            duration: self.cut_duration(),
            rate,
        }
    }

    fn cut_duration(&self) -> Micros {
        let Some(draft) = self.draft() else {
            return Micros(0);
        };
        let mut end = draft.duration.0;
        for track in &draft.tracks {
            for segment in &track.segments {
                end = end.max(segment.target.end().0);
            }
        }
        Micros(end.max(0))
    }

    /// `x` is pixels from the left of the lanes. Hit testing counts from time zero.
    /// The picture at the cut's end is the last included microsecond.
    ///
    /// A segment covers `[start, end)`. Playback stops on that end, which would
    /// sample past the clip. A time past the end stays past it.
    fn sample_time(&self) -> Micros {
        let time = self.playhead.0.max(0);
        let end = self.cut_duration().0;
        if end > 0 && time == end {
            Micros(end - 1)
        } else {
            Micros(time)
        }
    }

    fn time_zero_x(&self, x_in_view: f64) -> f64 {
        let shift = self.view_origin.max(0) as f64 * self.pixel_size;
        if shift.is_finite() {
            x_in_view + shift
        } else {
            x_in_view
        }
    }

    fn visible_micros(&self) -> Option<i64> {
        if !self.pixel_size.is_finite()
            || self.pixel_size <= 0.0
            || !self.lane_width.is_finite()
            || self.lane_width <= 0.0
        {
            return None;
        }
        let span = self.lane_width / self.pixel_size;
        if !span.is_finite() || span <= 1.0 || span >= i64::MAX as f64 {
            return None;
        }
        Some(span.round() as i64)
    }

    /// Keep the playhead inside the lanes. A cut that already fits stays at the start.
    fn reveal_playhead(&mut self) {
        let Some(visible) = self.visible_micros() else {
            return;
        };
        let end = self.cut_duration().0.max(0);
        if end <= visible {
            self.view_origin = 0;
            return;
        }
        let lead = ((visible as f64) * 0.15).round() as i64;
        let lead = lead.clamp(0, visible.saturating_sub(1));
        let play = self.playhead.0.max(0);
        let mut origin = self.view_origin.max(0);
        let right = origin.saturating_add(visible).saturating_sub(lead);
        if play >= right {
            origin = play.saturating_sub(visible.saturating_sub(lead));
        } else if play < origin {
            origin = play;
        }
        let max_origin = end.saturating_sub(visible).max(0);
        if origin > max_origin {
            origin = max_origin;
        }
        self.view_origin = origin.max(0);
    }

    /// Keep the timeline time under a lane pixel while the pixel size changes.
    fn hold_under_pointer(&mut self, x_in_view: f64, old_pixel_size: f64) {
        if !old_pixel_size.is_finite() || old_pixel_size <= 0.0 {
            return;
        }
        let time = self.view_origin.max(0) as f64 + x_in_view / old_pixel_size;
        if !self.pixel_size.is_finite() || self.pixel_size <= 0.0 || !time.is_finite() {
            return;
        }
        let mut origin = (time - x_in_view / self.pixel_size).round() as i64;
        if origin < 0 {
            origin = 0;
        }
        let Some(visible) = self.visible_micros() else {
            self.view_origin = origin;
            return;
        };
        let end = self.cut_duration().0.max(0);
        let max_origin = end.saturating_sub(visible).max(0);
        self.view_origin = origin.clamp(0, max_origin);
    }

    /// Scroll while a drag sits against the side of the lanes.
    ///
    /// `x` is pixels from the left of the lanes. The left side shows earlier
    /// time. A cut that already fits does not move.
    pub fn drag_scroll(&mut self, x_in_view: f64) -> bool {
        const EDGE: f64 = 36.0;
        let width = self.lane_width;
        if !x_in_view.is_finite() || !width.is_finite() || width <= EDGE * 2.0 {
            return false;
        }
        let (sign, depth) = if x_in_view < EDGE {
            (-1.0, ((EDGE - x_in_view) / EDGE).clamp(0.0, 1.0))
        } else if x_in_view > width - EDGE {
            (1.0, ((x_in_view - (width - EDGE)) / EDGE).clamp(0.0, 1.0))
        } else {
            return false;
        };
        let Some(visible) = self.visible_micros() else {
            return false;
        };
        let step = ((visible as f64) * 0.08 * depth).round() as i64;
        let delta = if sign < 0.0 {
            -step.max(1)
        } else {
            step.max(1)
        };
        self.pan_micros(delta)
    }

    /// Pan the lanes. Positive pixels show later time.
    pub fn pan_pixels(&mut self, delta_px: f64) -> bool {
        if !delta_px.is_finite() || !self.pixel_size.is_finite() || self.pixel_size <= 0.0 {
            return false;
        }
        let micros = (delta_px / self.pixel_size).round() as i64;
        if micros == 0 {
            return false;
        }
        self.pan_micros(micros)
    }

    fn pan_micros(&mut self, delta: i64) -> bool {
        let Some(visible) = self.visible_micros() else {
            return false;
        };
        let end = self.cut_duration().0.max(0);
        let max_origin = end.saturating_sub(visible).max(0);
        let next = self.view_origin.saturating_add(delta).clamp(0, max_origin);
        if next == self.view_origin {
            return false;
        }
        self.view_origin = next;
        true
    }

    fn attribute_on(&self, track_id: &TrackId, flag: i32) -> bool {
        self.draft()
            .and_then(|draft| draft.tracks.iter().find(|track| &track.id == track_id))
            .is_some_and(|track| bit(track.attribute, flag))
    }

    fn refuse_locked(&self, segment_id: &SegmentId) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let locked = locate(draft, segment_id).is_some_and(|(_, locked)| locked);
        if locked {
            Err(ShellError::Locked)
        } else {
            Ok(())
        }
    }

    fn track_of(&self, segment_id: &SegmentId) -> Result<TrackId, ShellError> {
        let draft = self.session_draft()?;
        draft
            .tracks
            .iter()
            .find(|track| {
                track
                    .segments
                    .iter()
                    .any(|segment| &segment.id == segment_id)
            })
            .map(|track| track.id.clone())
            .ok_or(ShellError::Unavailable(
                "the segment is not on a lane".to_owned(),
            ))
    }

    /// The size export writes the canvas at, from the shared export rule.
    fn scaled_canvas(&self, short_side: i32) -> Result<(u32, u32), ShellError> {
        let (width, height) = self
            .draft()
            .map(|draft| (draft.canvas_config.width, draft.canvas_config.height))
            .unwrap_or((1920, 1080));
        let side = u32::try_from(short_side).unwrap_or(0);
        cutlass_export::output_size(width, height, side).map_err(export_failure)
    }

    fn side_max(&self, window_width: f32, other: f32, floor: f32) -> f32 {
        let gaps = tokens::SPLIT * 2.0;
        (window_width - other - gaps - tokens::PREVIEW_MIN_WIDTH).max(floor)
    }

    fn stored_zoom(&self) -> Result<Zoom, ShellError> {
        Zoom::new(self.pixel_size).ok_or(ShellError::Zoom)
    }
}

/// What one export job writes.
struct ExportPlan {
    draft: Draft,
    /// The main file first, then a GIF beside it.
    outputs: Vec<ExportOutput>,
    /// The export may put its files where files already are.
    replace: bool,
    /// A caption file written alone, when there is no movie to carry it.
    captions: Option<(cutlass_export::SidecarRequest, String)>,
    folder: PathBuf,
}

impl ExportPlan {
    fn paths(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = self
            .outputs
            .iter()
            .map(|output| output.path().to_path_buf())
            .collect();
        let captions = self
            .outputs
            .iter()
            .find_map(|output| match output {
                ExportOutput::Movie { request, .. } => request.sidecar.as_ref(),
                _ => None,
            })
            .or(self.captions.as_ref().map(|(sidecar, _)| sidecar));
        if let Some(sidecar) = captions {
            let extension = match sidecar.kind {
                SidecarKind::Plain => "txt",
                _ => "srt",
            };
            paths.push(self.folder.join(format!("{}.{extension}", sidecar.name)));
        }
        paths
    }
}

enum ExportOutput {
    Movie {
        path: PathBuf,
        request: cutlass_export::ExportRequest,
    },
    Sound {
        path: PathBuf,
        request: cutlass_export::ExportRequest,
    },
    Gif {
        path: PathBuf,
        looped: bool,
        request: cutlass_export::ExportRequest,
    },
}

impl ExportOutput {
    fn path(&self) -> &Path {
        match self {
            Self::Movie { path, .. } | Self::Sound { path, .. } | Self::Gif { path, .. } => path,
        }
    }
}

fn playhead_frame(rate: FrameRate, playhead: Micros) -> Result<TimeRange, ShellError> {
    let index = rate
        .frame_index(Micros(playhead.0.max(0)))
        .ok_or_else(|| ShellError::Unavailable("the playhead is not a frame".to_owned()))?;
    let start = rate
        .frame_start(index)
        .ok_or_else(|| ShellError::Unavailable("the playhead is not a frame".to_owned()))?;
    let next = index
        .checked_add(1)
        .ok_or_else(|| ShellError::Unavailable("the playhead is not a frame".to_owned()))?;
    let end = rate
        .frame_start(next)
        .ok_or_else(|| ShellError::Unavailable("the playhead is not a frame".to_owned()))?;
    let duration = end
        .0
        .checked_sub(start.0)
        .filter(|span| *span > 0)
        .ok_or_else(|| ShellError::Unavailable("the playhead is not a frame".to_owned()))?;
    Ok(TimeRange::new(start.0, duration))
}

fn export_failure(error: cutlass_export::ExportError) -> ShellError {
    match error {
        cutlass_export::ExportError::Encoder(error) => ShellError::CodecDeclined(error.to_string()),
        error => ShellError::Eval(error.to_string()),
    }
}

/// Where a file that must not replace another is written before it is
/// put at `path`: beside it, under a name that keeps its ending.
fn staged_path(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    Some(path.with_file_name(format!(".placing.{name}")))
}

/// Put the file at `staged` at `path` if nothing is there, and refuse if
/// something is: what is there stays as it is. A hard link is made only
/// where no file is, in one step; on a volume that has no hard links the
/// place is looked at and then taken, a moment apart.
fn place_new(staged: &Path, path: &Path) -> std::io::Result<()> {
    let taken = || {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "a file appeared at {} while the export was written, and was left as it is",
                path.display()
            ),
        )
    };
    match std::fs::hard_link(staged, path) {
        Ok(()) => {
            let _ = std::fs::remove_file(staged);
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Err(taken()),
        Err(_) if path.exists() => Err(taken()),
        Err(_) => std::fs::rename(staged, path),
    }
}

fn write_replaced(path: &Path, bytes: &[u8]) -> Result<(), ShellError> {
    if path.is_dir() {
        return Err(ShellError::Io("the export path is a folder".to_owned()));
    }
    let parent = match path.parent() {
        Some(parent) if parent.as_os_str().is_empty() => Path::new("."),
        Some(parent) => parent,
        None => {
            return Err(ShellError::Io("the export path has no folder".to_owned()));
        }
    };
    if !parent.is_dir() {
        return Err(ShellError::MissingFolder(parent.to_path_buf()));
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| ShellError::Io("the export path has no name".to_owned()))?;
    let mut temp_name = std::ffi::OsString::from(".");
    temp_name.push(file_name);
    temp_name.push(".part");
    let temp = parent.join(temp_name);
    if let Err(error) = std::fs::write(&temp, bytes) {
        return Err(ShellError::Io(error.to_string()));
    }
    if let Err(error) = std::fs::rename(&temp, path) {
        let _ = std::fs::remove_file(&temp);
        return Err(ShellError::Io(error.to_string()));
    }
    Ok(())
}

/// The lowest revision a session opens at. Every start has ten digits, so
/// one is not mistaken for a small count.
const OPENING_FLOOR: u64 = 1_000_000_000;

/// How many starts there are from [`OPENING_FLOOR`] up.
const OPENING_SPAN: u64 = 1_000_000_000;

/// Where a newly opened session's revisions start: a different number each
/// time, in this process and in another one that opens the same project.
///
/// A session that always started at 0 let a revision read from one open
/// match another: a `cutlass mcp` client that had made one edit wrote
/// unseen over a window that took the project and made one edit of its
/// own, and so did a turn that outlived a project switch. The number comes
/// from the process's random hash keys, as the project socket's token
/// does, and stays far below what JSON holds exactly.
pub(crate) fn opening_revision() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static LAST: AtomicU64 = AtomicU64::new(0);
    loop {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        hasher.write_u128(now);
        hasher.write_u32(std::process::id());
        let start = OPENING_FLOOR + hasher.finish() % OPENING_SPAN;
        // Never the start of the session opened just before.
        if LAST.swap(start, Ordering::Relaxed) != start {
            return start;
        }
    }
}

fn opening_pixel_size(rate: FrameRate) -> f64 {
    last_accuracy_step(rate).unwrap_or(0.006)
}

/// How much time an empty timeline shows across a third of the lanes.
pub const EMPTY_SPAN: Micros = Micros(10_000_000);

/// [`EMPTY_SPAN`] across a third of `lane_width`, no closer than the
/// finest ruler step.
fn empty_pixel_size(lane_width: f64, rate: FrameRate) -> Option<f64> {
    let size = lane_width / 3.0 / EMPTY_SPAN.0 as f64;
    if !size.is_finite() || size <= 0.0 {
        return None;
    }
    Some(size.min(last_accuracy_step(rate)?))
}

fn bit(attribute: TrackAttribute, flag: i32) -> bool {
    attribute.0 & flag != 0
}

fn heard_error(miss: HeardMiss) -> ShellError {
    ShellError::Unavailable(cutlass_speech::miss_message(miss).to_owned())
}

fn clipboard_error(miss: ClipboardMiss) -> ShellError {
    match miss {
        ClipboardMiss::Empty => ShellError::Unavailable("nothing to paste".to_owned()),
        ClipboardMiss::Locked => ShellError::Locked,
    }
}

fn draft_has_linkage(draft: &Draft) -> bool {
    draft
        .relationships
        .iter()
        .any(|item| item.kind == "linkage" && !item.id_to_id.is_empty())
}

/// Twelve pixels, in microseconds. A bad pixel size snaps to nothing.
/// How long a run of files lasts end to end.
fn run_length(files: &[(String, Micros)]) -> Micros {
    Micros(files.iter().fold(0_i64, |total, (_, duration)| {
        total.saturating_add(duration.0)
    }))
}

fn snap_window(pixel_size: f64) -> Micros {
    const PIXELS: f64 = 12.0;
    if !pixel_size.is_finite() || pixel_size <= 0.0 {
        return Micros(0);
    }
    let micros = PIXELS / pixel_size;
    if !micros.is_finite() || micros <= 0.0 {
        return Micros(0);
    }
    if micros >= i64::MAX as f64 {
        return Micros(i64::MAX);
    }
    Micros(micros.round() as i64)
}

fn trim_is_current(draft: &Draft, plan: &TrimPlan) -> bool {
    let Some((segment, _)) = locate(draft, &plan.segment_id) else {
        return false;
    };
    match plan.edge {
        TrimEdge::Start => segment.target.start == plan.time,
        TrimEdge::End => segment.target.end() == plan.time,
    }
}

fn scene_message(error: SceneError) -> ShellError {
    let message = match error {
        SceneError::Missing | SceneError::NoPicture => "the clip has no picture",
        SceneError::Decode => "the clip's picture could not be read",
    };
    ShellError::Unavailable(message.to_owned())
}

/// What the button that opens a file's folder says on this system.
#[cfg(target_os = "macos")]
pub const REVEAL_LABEL: &str = "Show in Finder";
#[cfg(target_os = "windows")]
pub const REVEAL_LABEL: &str = "Show in Explorer";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub const REVEAL_LABEL: &str = "Show in folder";

/// Open `path`'s folder in the system's file manager, with the file picked
/// where the system can do that.
pub fn reveal(path: &Path) -> Result<(), ShellError> {
    let mut command = if cfg!(target_os = "macos") {
        let mut open = std::process::Command::new("open");
        open.arg("-R").arg(path);
        open
    } else if cfg!(target_os = "windows") {
        let mut explorer = std::process::Command::new("explorer");
        let mut select = std::ffi::OsString::from("/select,");
        select.push(path);
        explorer.arg(select);
        explorer
    } else {
        let mut open = std::process::Command::new("xdg-open");
        open.arg(path.parent().unwrap_or(path));
        open
    };
    command
        .spawn()
        .map(drop)
        .map_err(|error| ShellError::Io(format!("the folder could not be shown: {error}")))
}

/// A job in flight, the project it started in, and whether it was asked
/// to stop.
struct RunningJob {
    job: crate::jobs::Job<Landing>,
    project: Option<PathBuf>,
    stopping: bool,
}

/// The folder of the Cutlass cache that holds filmstrip thumbnails.
const FILM_CACHE_FOLDER: &str = "Thumbnails";

/// The requests that point every material stored at `missing` at the file
/// stored at `stored`, which probed as `probed`. A movie takes a movie, a
/// still a still, and a sound a sound; a material of another kind is left.
fn link_requests(draft: &Draft, missing: &str, probed: &Probed, stored: &str) -> Vec<Request> {
    let mut requests = Vec::new();
    match probed {
        Probed::Video {
            meta,
            width,
            height,
            duration,
            ..
        } => {
            // A photo, an image and a GIF are stills; only a movie is not.
            let movie = *meta == MetaType::Video;
            for video in &draft.materials.videos {
                if video.path == missing && (video.kind == MetaType::Video.as_str()) == movie {
                    requests.push(Request::LinkMedia {
                        material_id: video.id.clone(),
                        path: stored.to_owned(),
                        width: *width,
                        height: *height,
                        duration: Micros(*duration),
                    });
                }
            }
        }
        Probed::Audio { duration } => {
            for audio in &draft.materials.audios {
                if audio.path == missing {
                    requests.push(Request::LinkMedia {
                        material_id: audio.id.clone(),
                        path: stored.to_owned(),
                        width: 0,
                        height: 0,
                        duration: Micros(*duration),
                    });
                }
            }
        }
    }
    requests
}

/// What several selected clips are between them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectionMix {
    /// One of them has sound of its own.
    pub sound: bool,
    /// One of them is a compound clip.
    pub compound: bool,
}

/// What a finished job does on the window thread.
pub(crate) type Landing = Box<dyn FnOnce(&mut Shell) -> Result<(), ShellError> + Send>;

/// Load `model` and tell it `language`; slow, so a job does it.
fn load_speech(
    loaded: Option<cutlass_speech::model::Speech>,
    model: &'static cutlass_speech::model::SpeechModel,
    language: Option<&str>,
    progress: &crate::jobs::Progress,
) -> Result<cutlass_speech::model::Speech, ShellError> {
    let mut speech = match loaded {
        Some(speech) => speech,
        None => {
            progress.stage("Loading the speech model");
            speech_model::load_speech_model(model).map_err(|_| {
                ShellError::Unavailable("the speech model could not be loaded".to_owned())
            })?
        }
    };
    speech.set_language(language);
    Ok(speech)
}

/// The model `speech` is and the language it last heard in, for a caption
/// to record.
fn heard_by(speech: &cutlass_speech::model::Speech) -> HeardBy {
    HeardBy {
        model: speech.model().id.to_owned(),
        language: speech.heard_language().unwrap_or_default(),
    }
}

/// The words of `clip`, heard through the shared speech crate.
fn heard_words(
    recognizer: &dyn Recognizer,
    source: &mut dyn PcmSource,
    clip: &HeardClip,
) -> Result<WordColumns, ShellError> {
    cutlass_speech::hear(recognizer, source, clip).map_err(hear_message)
}

/// [`heard_words`], with `None` for a clip whose file has no sound in it.
fn heard_words_or_silence(
    recognizer: &dyn Recognizer,
    source: &mut dyn PcmSource,
    clip: &HeardClip,
) -> Result<Option<WordColumns>, ShellError> {
    cutlass_speech::hear_or_silence(recognizer, source, clip).map_err(hear_message)
}

fn hear_message(error: cutlass_speech::HearError) -> ShellError {
    ShellError::Unavailable(error.to_string())
}

fn placed<'a>(draft: &'a Draft, id: &SegmentId) -> Option<(&'a Segment, &'a TrackType)> {
    for track in &draft.tracks {
        if let Some(segment) = track.segments.iter().find(|segment| &segment.id == id) {
            return Some((segment, &track.kind));
        }
    }
    None
}

/// A video, a text, a sticker, or a composition can flip or turn. A sound cannot.
/// The scale the preview uses. Uniform scale wins while that switch is on.
fn picture_scale(segment: &Segment) -> (f64, f64) {
    if segment.uniform_scale.on {
        (segment.uniform_scale.value, segment.uniform_scale.value)
    } else {
        (segment.clip.scale.x, segment.clip.scale.y)
    }
}

/// The text style setting `key` of `segment`'s text as keyed at `time`,
/// when it keys it.
pub(crate) fn text_style_now(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    key: cutlass_model::TextStyleKey,
) -> Option<f64> {
    let Some(MaterialRef::Text(text)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    cutlass_model::has_keys(segment, key.names()).then_some(())?;
    let keyed = cutlass_model::text_style_at(text, segment, &draft.keyframe_graph_list, time)?;
    Some(key.get(&keyed))
}

fn text_style(
    draft: &Draft,
    material_id: &MaterialId,
) -> (f64, String, i32, f64, f64, f64, String) {
    draft
        .materials
        .texts
        .iter()
        .find(|text| text.id == *material_id)
        .map(|text| {
            (
                text.font_size,
                text.text_color.clone(),
                // Vertical text reads 3 to 5 however its file stores it.
                if text.typesetting == 1 && (0..=2).contains(&text.alignment) {
                    text.alignment + 3
                } else {
                    text.alignment
                },
                text.letter_spacing,
                text.line_spacing,
                text.line_max_width,
                text.font_path.clone(),
            )
        })
        .unwrap_or((0.0, String::new(), 0, 0.0, 0.0, 0.0, String::new()))
}

/// The text a segment shows, when it is a text clip.
fn text_material<'d>(
    draft: &'d Draft,
    segment_id: &SegmentId,
) -> Option<&'d cutlass_model::MaterialText> {
    placed(draft, segment_id).and_then(|(segment, _)| {
        draft
            .materials
            .texts
            .iter()
            .find(|text| text.id == segment.material_id)
    })
}

fn text_font(draft: &Draft, segment_id: &SegmentId) -> String {
    placed(draft, segment_id)
        .and_then(|(segment, _)| {
            draft
                .materials
                .texts
                .iter()
                .find(|text| text.id == segment.material_id)
        })
        .map(|text| text.font_path.clone())
        .unwrap_or_default()
}

fn next_face(names: &[String], current: &str) -> Option<String> {
    if names.is_empty() {
        return None;
    }
    let index = names
        .iter()
        .position(|name| name == current)
        .map(|index| index.saturating_add(1))
        .unwrap_or(0);
    Some(names[index % names.len()].clone())
}

/// The speed curve `segment` runs on: its curve material's points, when it
/// has two or more.
fn speed_curve(draft: &Draft, segment: &Segment) -> Option<Vec<cutlass_model::SpeedPoint>> {
    cutlass_model::segment_speed_curve(&draft.materials.speeds, segment)
}

fn letterbox_color(draft: &Draft, segment: &Segment) -> String {
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Canvas(canvas)) => Some(canvas.color.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

fn fade_durations(draft: &Draft, segment: &Segment) -> (i64, i64) {
    for id in &segment.extra_material_refs {
        if let Some(MaterialRef::Fade(fade)) = draft.materials.get(id.as_str()) {
            return (fade.fade_in_duration.0, fade.fade_out_duration.0);
        }
    }
    (0, 0)
}

fn fade_micros(seconds: f64) -> Result<Micros, ShellError> {
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(ShellError::Unavailable(
            "a fade cannot be negative".to_owned(),
        ));
    }
    let microseconds = (seconds * 1_000_000.0).round();
    if microseconds > i64::MAX as f64 {
        return Err(ShellError::Unavailable("a fade is too long".to_owned()));
    }
    Ok(Micros(microseconds as i64))
}

/// One clockwise quarter turn. The preview's positive angle is the other way.
fn stored_crop(draft: &Draft, segment: &Segment) -> Option<Crop> {
    match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => Some(video.crop),
        Some(MaterialRef::Draft(compound)) => Some(compound.crop),
        _ => None,
    }
}

/// The middle half of the picture. Coordinates are fractions, Y downward.
fn center_crop() -> Crop {
    Crop {
        upper_left_x: 0.25,
        upper_left_y: 0.25,
        upper_right_x: 0.75,
        upper_right_y: 0.25,
        lower_left_x: 0.25,
        lower_left_y: 0.75,
        lower_right_x: 0.75,
        lower_right_y: 0.75,
    }
}

fn clockwise_quarter(degrees: f64) -> f64 {
    let current = if degrees.is_finite() { degrees } else { 0.0 };
    (current - 90.0).rem_euclid(360.0)
}

/// "3 clips took this clip's colour", for an Apply to all.
fn clips_took(count: usize, what: &str) -> String {
    let clips = if count == 1 { "clip" } else { "clips" };
    format!("{count} {clips} took {what}")
}

/// The row clip `id` is on.
fn row_of<'a>(draft: &'a Draft, id: &SegmentId) -> Option<&'a cutlass_model::Track> {
    draft
        .tracks
        .iter()
        .find(|track| track.segments.iter().any(|segment| &segment.id == id))
}

fn locate<'a>(draft: &'a Draft, id: &SegmentId) -> Option<(&'a Segment, bool)> {
    for track in &draft.tracks {
        if let Some(segment) = track.segments.iter().find(|segment| &segment.id == id) {
            return Some((segment, bit(track.attribute, TrackAttribute::LOCK)));
        }
    }
    None
}

fn clip_name(draft: &Draft, segment: &Segment) -> String {
    match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) if video.freeze.is_some() => "Freeze".to_owned(),
        Some(MaterialRef::Video(video)) if !video.path.is_empty() => file_name(&video.path),
        Some(MaterialRef::Audio(audio)) if !audio.path.is_empty() => file_name(&audio.path),
        Some(MaterialRef::Text(text)) if !text.content.is_empty() => text.content.clone(),
        Some(MaterialRef::Draft(compound)) if !compound.name.is_empty() => compound.name.clone(),
        Some(MaterialRef::Shape(shape)) if !shape.name.is_empty() => shape.name.clone(),
        // A camera is named for its move.
        Some(MaterialRef::Camera(camera)) => cutlass_model::camera_preset(&camera.preset)
            .map_or("Camera", |preset| preset.name)
            .to_owned(),
        _ => segment.id.as_str().to_owned(),
    }
}

fn material_label(draft: &Draft, id: &MaterialId) -> (String, Option<String>, WordColumns) {
    match draft.materials.get(id.as_str()) {
        Some(MaterialRef::Video(video)) => (video.path.clone(), None, Default::default()),
        Some(MaterialRef::Audio(audio)) => (audio.path.clone(), None, Default::default()),
        Some(MaterialRef::Text(text)) => (
            text.content.clone(),
            Some(text.content.clone()),
            text.words.clone(),
        ),
        Some(MaterialRef::Color(color)) => (color.solid_color.clone(), None, Default::default()),
        Some(MaterialRef::Camera(camera)) => (
            cutlass_model::camera_preset(&camera.preset)
                .map_or("Camera", |preset| preset.name)
                .to_owned(),
            None,
            Default::default(),
        ),
        _ => (id.as_str().to_owned(), None, Default::default()),
    }
}

fn file_name(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_owned())
}

fn format_timecode(label: TimecodeLabel) -> String {
    let separator = if label.drop_frame { ';' } else { ':' };
    format!(
        "{:02}:{:02}:{:02}{separator}{:02}",
        label.hours, label.minutes, label.seconds, label.frames
    )
}

/// Which request an edit was, and the clip selected for it.
type HeldEdit = (std::mem::Discriminant<Request>, Option<SegmentId>);

/// An autosave in flight and the revision it writes.
struct Saving {
    revision: u64,
    /// The library edit count the write holds.
    library: u64,
    /// The project it writes; a different one may be open when it lands.
    project: PathBuf,
    handle: std::thread::JoinHandle<Result<(), StoreError>>,
}

/// A preview gesture in flight: the shared geometry, and the pose and
/// guides of its last step.
struct StageLive {
    gesture: cutlass_editor::StageGesture,
    last: cutlass_editor::Pose,
    guides: cutlass_editor::StageGuides,
}

/// Title sizes from the installed faces, for the shared stage rules.
struct FaceSizes<'a> {
    draft: &'a Draft,
    fonts: &'a dyn cutlass_eval::Fonts,
}

impl cutlass_editor::TextSizes for FaceSizes<'_> {
    fn text_size(&self, segment: &Segment, time: Micros) -> Option<(f64, f64)> {
        let (width, height) = cutlass_eval::text_size_at(self.draft, self.fonts, segment, time)?;
        Some((f64::from(width), f64::from(height)))
    }
}

/// What the assistant's and the MCP server's draft tools add to a combo:
/// each camera it adds or changes keeps the pictures filling the frame
/// filling it, as the desktop's own edits do.
pub(crate) fn camera_follow_up(face: Arc<FaceTable>) -> cutlass_agent::FollowUp {
    cutlass_agent::FollowUp::new(move |before, after| {
        let sizes = FaceSizes {
            draft: after,
            fonts: &*face,
        };
        cutlass_editor::camera_covers(&cutlass_editor::camera_shots(before), after, &sizes)
    })
}

/// A file copied into the project for an import, removed unless the import
/// keeps it.
struct CopyGuard(Option<PathBuf>);

impl CopyGuard {
    fn keep(&mut self) {
        self.0 = None;
    }
}

impl Drop for CopyGuard {
    fn drop(&mut self) {
        if let Some(copied) = self.0.take() {
            let _ = std::fs::remove_file(copied);
        }
    }
}

/// What an import added to the library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedKind {
    Video,
    Audio,
}

/// Copy `source` to `destination` a piece at a time, telling `progress`
/// how far it is and stopping when asked. A stopped copy is removed.
fn copy_reporting(
    source: &Path,
    destination: &Path,
    progress: &crate::jobs::Progress,
) -> Result<(), ShellError> {
    use std::io::{Read, Write};
    const PIECE: usize = 4 << 20;
    let io = |error: std::io::Error| ShellError::Io(error.to_string());
    let copied = (|| {
        let mut from = std::fs::File::open(source).map_err(io)?;
        let total = from.metadata().map_err(io)?.len().max(1);
        let mut to = std::fs::File::create(destination).map_err(io)?;
        let mut piece = vec![0; PIECE];
        let mut done = 0_u64;
        loop {
            if progress.cancelled() {
                return Err(ShellError::Unavailable("the import was stopped".to_owned()));
            }
            let read = from.read(&mut piece).map_err(io)?;
            let Some(bytes) = piece.get(..read).filter(|bytes| !bytes.is_empty()) else {
                break;
            };
            to.write_all(bytes).map_err(io)?;
            done += read as u64;
            progress.fraction(done as f32 / total as f32);
        }
        to.sync_all().map_err(io)
    })();
    if copied.is_err() {
        let _ = std::fs::remove_file(destination);
    }
    copied
}

/// Where an imported file is kept, as the path the project stores, and the
/// copy made, if any. A file already in the project is kept where it is. A
/// file outside it is copied into `Resources`, or, when `link` is on,
/// stored by its full path and not copied.
fn place_in_project(
    project: &Path,
    source: &Path,
    progress: Option<&crate::jobs::Progress>,
    link: bool,
) -> Result<(String, Option<PathBuf>), ShellError> {
    let project = project
        .canonicalize()
        .map_err(|error| ShellError::Io(error.to_string()))?;
    let source_path = source
        .canonicalize()
        .map_err(|error| ShellError::Io(error.to_string()))?;
    if source_path.starts_with(&project) {
        let relative = source_path
            .strip_prefix(&project)
            .map_err(|error| ShellError::Io(error.to_string()))?;
        return Ok((portable(relative), None));
    }
    if link {
        return Ok((source_path.to_string_lossy().into_owned(), None));
    }
    let resources = project.join("Resources");
    std::fs::create_dir_all(&resources).map_err(|error| ShellError::Io(error.to_string()))?;
    let name = source
        .file_name()
        .ok_or_else(|| ShellError::Io("the file has no name".to_owned()))?;
    let destination = unique_file(&resources, name)?;
    match progress {
        Some(progress) => copy_reporting(source, &destination, progress)?,
        None => {
            std::fs::copy(source, &destination)
                .map_err(|error| ShellError::Io(error.to_string()))?;
        }
    }
    let stored = destination
        .file_name()
        .map(|file| format!("Resources/{}", file.to_string_lossy()))
        .ok_or_else(|| ShellError::Io("the copy has no name".to_owned()))?;
    Ok((stored, Some(destination)))
}

fn portable(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// `freeze_`, the clip id with anything but letters, digits, `_` and `-`
/// as `_`, then the held time in microseconds: the reference's name for a
/// freeze picture.
fn freeze_file_name(segment_id: &SegmentId, at: Micros) -> String {
    let id: String = segment_id
        .as_str()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let id = if id.is_empty() {
        "segment".to_owned()
    } else {
        id
    };
    format!("freeze_{id}_{}.png", at.0)
}

fn unique_file(directory: &Path, name: &std::ffi::OsStr) -> Result<PathBuf, ShellError> {
    let candidate = directory.join(name);
    if !candidate.exists() {
        return Ok(candidate);
    }
    let parsed = Path::new(name);
    let stem = parsed
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "media".to_owned());
    let extension = parsed
        .extension()
        .map(|ext| ext.to_string_lossy().into_owned());
    for index in 2..10_000 {
        let file_name = match &extension {
            Some(extension) => format!("{stem}-{index}.{extension}"),
            None => format!("{stem}-{index}"),
        };
        let path = directory.join(file_name);
        if !path.exists() {
            return Ok(path);
        }
    }
    Err(ShellError::Io("the project resources are full".to_owned()))
}

/// `peaks` spread over `columns`: the loudest level in each column's share
/// of `duration`, the file's length. Past what was read is silence.
/// A library card's wave and what it was spread from.
struct CardWave {
    peaks: Arc<cutlass_engine::Peaks>,
    duration: i64,
    columns: usize,
    levels: Arc<[f32]>,
}

/// The names of the settings that differ, as `playback.proxies`, one level
/// deep. Values stay out of the log: an MCP server's entry may carry a key.
fn changed_settings(before: &Settings, after: &Settings) -> Vec<String> {
    let (Ok(serde_json::Value::Object(before)), Ok(serde_json::Value::Object(after))) =
        (serde_json::to_value(before), serde_json::to_value(after))
    else {
        return vec!["(unreadable)".to_owned()];
    };
    let mut names = Vec::new();
    let keys: std::collections::BTreeSet<&String> = before.keys().chain(after.keys()).collect();
    for key in keys {
        let (old, new) = (before.get(key), after.get(key));
        if old == new {
            continue;
        }
        match (old, new) {
            (Some(serde_json::Value::Object(old)), Some(serde_json::Value::Object(new))) => {
                let inner: std::collections::BTreeSet<&String> =
                    old.keys().chain(new.keys()).collect();
                for name in inner {
                    if old.get(name) != new.get(name) {
                        names.push(format!("{key}.{name}"));
                    }
                }
            }
            _ => names.push(key.clone()),
        }
    }
    names
}

/// The kinds in one combo, as `move+trim`. Field values stay out of the
/// log: a caption's words are the user's text.
fn request_names(requests: &[Request]) -> String {
    if requests.is_empty() {
        return "(none)".to_owned();
    }
    let mut names = String::new();
    for (index, request) in requests.iter().enumerate() {
        if index == REQUEST_NAMES_LOGGED {
            names.push_str(&format!("+{} more", requests.len() - index));
            break;
        }
        if index > 0 {
            names.push('+');
        }
        names.push_str(cutlass_agent::request_name(request));
    }
    names
}

const REQUEST_NAMES_LOGGED: usize = 8;

/// The source file a notice came from, from `src/` on.
/// The source file from its `src/` folder on, with `/` on every platform:
/// Windows reports `apps\desktop\src\shell.rs`.
fn notice_file(file: &str) -> String {
    let file = file.replace('\\', "/");
    match file.find("src/") {
        Some(at) => file[at..].to_owned(),
        None => file,
    }
}

/// Whether the effects shelf's `card_id` is a body effect: one that reads
/// the subject of the clip it goes over.
#[must_use]
pub(crate) fn is_body_card(card_id: &str) -> bool {
    effect_of_card(card_id)
        .and_then(|id| cutlass_effects::recipe(&id))
        .is_some_and(|recipe| recipe.reads_subject())
}

#[cfg(test)]
mod tests {
    use super::{ExportRequest, SHORT_SIDES, Shell, ShellError};
    use cutlass_codec::{
        CodecId, ContainerId, FrameSize, Packet as FilePacket, StreamCodec, StreamParams,
        Timescale, Timestamp,
    };
    use cutlass_container::{
        Demux, Gap, Landing, OpenError, ProbeResult, ReadError, SeekLanding, SeekTo, Stream,
        TrackId, Trim,
    };
    use cutlass_decode::{
        CodecError, CodecParams, ColorPrimaries, Decoder, Output, Packet, PictureInfo,
        PictureOutput, PixelFormat, Transfer,
    };
    use cutlass_eval::ReaderFactory;
    use cutlass_export::{ProresProfile, SidecarKind};
    use cutlass_model::{
        Crop, Draft, FrameRate, FreezeInfo, MaterialAudio, MaterialColorConfig, MaterialDraft,
        MaterialId, MaterialText, MaterialTransition, MaterialVideo, Micros, RawMaterial, Segment,
        SegmentId, TimeRange, Track, TrackAttribute, TrackType,
    };
    use cutlass_playback::AudioHost;
    use cutlass_session::{EditError, TrimEdge};
    use cutlass_settings::{SeekDuringPlayback, Settings};
    use cutlass_store::Folder;
    use cutlass_transcription::{
        Pcm, PcmSource, PrepareError, RecognizeError, RecognizedWord, Recognizer, Utterance,
    };
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    /// Every AC-3 and E-AC-3 setting the export dialog offers (both sample
    /// rates, stereo and mono, and each bitrate) opens the installed encoder
    /// and codes a second of sound.
    #[test]
    fn the_export_dialogs_ac3_and_eac3_settings_open_the_encoder() {
        use cutlass_encode::{AudioInput, ChannelLayout};
        let (_, encoders) = crate::register_codecs();
        for codec in [CodecId::Ac3, CodecId::Eac3] {
            for sample_rate in super::SoundFormat::SAMPLE_RATES {
                for channels in [2u16, 1] {
                    for bitrate in super::SoundFormat::BITRATES {
                        let sound = super::SoundFormat {
                            codec,
                            sample_rate,
                            channels,
                            bitrate,
                            ..super::SoundFormat::default()
                        };
                        assert_eq!(sound.extension(), "m4a");
                        let export = sound.export();
                        let layout = if channels == 1 {
                            ChannelLayout::mono()
                        } else {
                            ChannelLayout::stereo()
                        };
                        let mut params =
                            CodecParams::audio(export.codec, export.sample_rate, layout.clone());
                        params.bitrate = export.bitrate;
                        let name = format!("{codec:?} {sample_rate} {channels} {bitrate}");
                        let mut encoder = encoders.open(&params).expect(&name);
                        assert_eq!(encoder.codec(), codec, "{name}");
                        let frames = sample_rate as usize * usize::from(channels);
                        let pcm =
                            cutlass_encode::Pcm::from_f32(sample_rate, layout, vec![0.1; frames])
                                .expect("pcm");
                        let mut packets = encoder.push(&AudioInput { pcm }).expect(&name);
                        packets.extend(encoder.drain().expect(&name));
                        assert!(packets.len() > 20, "{name}: {} packets", packets.len());
                    }
                }
            }
        }
    }

    #[test]
    fn vorbis_sound_alone_is_an_ogg_file() {
        let sound = super::SoundFormat {
            codec: CodecId::Vorbis,
            ..super::SoundFormat::default()
        };
        assert_eq!(sound.extension(), "ogg");
        assert_eq!(sound.container(), ContainerId::Ogg);
        assert!(!sound.lossless());
    }

    static MOVIE_OPENS: AtomicU32 = AtomicU32::new(0);
    static KEPT_OPENS: AtomicU32 = AtomicU32::new(0);

    fn probe_counted(header: &[u8]) -> ProbeResult {
        if header.len() < 8 {
            return ProbeResult::NeedBytes {
                have: header.len(),
                need: 8,
            };
        }
        ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 8,
        }
    }

    fn open_counted(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        MOVIE_OPENS.fetch_add(1, Ordering::Relaxed);
        Err(OpenError::Source {
            message: "counted".to_owned(),
        })
    }

    struct Kept {
        streams: Vec<Stream>,
        packet: FilePacket,
        cursor: usize,
        cancelled: bool,
    }

    fn kept_demux() -> Kept {
        let scale = Timescale::new(30);
        let size = FrameSize::try_new(2, 2).expect("size");
        let timestamp = Timestamp::try_new(Some(0), Some(0), Some(1)).expect("time");
        let packet =
            FilePacket::try_new(1, b"unit".to_vec(), timestamp, scale, true).expect("packet");
        Kept {
            streams: vec![Stream::new(
                TrackId::new(1),
                StreamParams::video(StreamCodec::Known(CodecId::Jpeg), size, Vec::new()),
                scale,
                None,
                Vec::new(),
                Trim::default(),
            )],
            packet,
            cursor: 0,
            cancelled: false,
        }
    }

    impl Demux for Kept {
        fn family(&self) -> ContainerId {
            ContainerId::Isobmff
        }

        fn streams(&self) -> &[Stream] {
            &self.streams
        }

        fn gaps(&self) -> &[Gap] {
            &[]
        }

        fn read_packet(&mut self) -> Result<Option<FilePacket>, ReadError> {
            if self.cancelled {
                return Err(ReadError::Cancelled);
            }
            if self.cursor > 0 {
                return Ok(None);
            }
            self.cursor = 1;
            Ok(Some(self.packet.clone()))
        }

        fn seek(&mut self, _to: SeekTo) -> Result<SeekLanding, ReadError> {
            if self.cancelled {
                return Err(ReadError::Cancelled);
            }
            self.cursor = 0;
            Ok(SeekLanding {
                landing: Landing::Packet {
                    ordinal: 0,
                    time: 0,
                    keyframe: true,
                    preroll: 0,
                    byte_position: 0,
                },
                index_used: false,
                payload_scans: 0,
                entries_visited: 0,
            })
        }

        fn cancel(&mut self) {
            self.cancelled = true;
        }

        fn consumed(&self) -> u64 {
            0
        }
    }

    fn open_kept(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        KEPT_OPENS.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(kept_demux()))
    }

    struct Flat;

    impl Decoder for Flat {
        fn codec(&self) -> CodecId {
            CodecId::Jpeg
        }

        fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
            let mut bytes = vec![16; 4];
            bytes.push(128);
            bytes.push(128);
            let picture = PictureOutput::cpu(
                PictureInfo::new(
                    2,
                    2,
                    PixelFormat::Yuv420p,
                    ColorPrimaries::Bt709,
                    Transfer::Bt709,
                ),
                bytes,
                packet.pts,
                packet.timescale,
            )?;
            Ok(vec![Output::Picture(picture)])
        }

        fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
            Ok(Vec::new())
        }

        fn reset(&mut self) {}
    }

    fn open_flat(_params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
        Ok(Box::new(Flat))
    }

    fn digest(bytes: &[u8]) -> u64 {
        let mut hash = 0xcbf29ce484222325_u64;
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }

    pub(super) fn shell() -> Shell {
        let (decoders, encoders) = crate::register_codecs();
        Shell::new(decoders, encoders, Settings::default())
    }

    #[test]
    fn the_side_panels_stop_at_their_minimum_widths() {
        use crate::tokens;
        let mut desktop = shell();
        let window = 1440.0;
        desktop.drag_library(-2000.0, window);
        desktop.drag_inspector(2000.0, window);
        assert_eq!(desktop.library_width(), tokens::LIBRARY_MIN);
        assert_eq!(desktop.inspector_width(), tokens::INSPECTOR_MIN);
        // Wide drags stop where the preview keeps its minimum.
        desktop.drag_library(2000.0, window);
        desktop.drag_inspector(-2000.0, window);
        assert!(desktop.preview_width(window) >= tokens::PREVIEW_MIN_WIDTH - 0.5);
        // The narrowest window fits both panels at their minimum and the
        // preview, and the defaults sit at or above the minimums.
        let narrowest = tokens::LIBRARY_MIN
            + tokens::INSPECTOR_MIN
            + tokens::SPLIT * 2.0
            + tokens::PREVIEW_MIN_WIDTH;
        assert!(narrowest <= tokens::MIN_WINDOW_WIDTH);
        const { assert!(tokens::LIBRARY_WIDTH >= tokens::LIBRARY_MIN) };
        const { assert!(tokens::INSPECTOR_WIDTH >= tokens::INSPECTOR_MIN) };
        let fresh = shell();
        assert!(fresh.preview_width(tokens::MIN_WINDOW_WIDTH) >= tokens::PREVIEW_MIN_WIDTH);
    }

    #[test]
    fn a_lower_preview_quality_draws_a_smaller_frame_laid_out_the_same() {
        let instance = eframe::wgpu::Instance::new(
            eframe::wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.attach_gpu(&state);
        // A red square left of the middle, a sixth of the canvas wide.
        desktop.add_shape("shape:Rectangle").unwrap();
        desktop.set_shape_fill("#ff0000", 1.0).unwrap();
        desktop.set_position(-0.5, 0.0).unwrap();
        let red_at = |desktop: &Shell, x: f64, y: f64| {
            let gpu = desktop.gpu.as_ref().unwrap();
            let [width, height] = gpu.current().unwrap().1;
            let rgba = gpu.read().unwrap();
            let px = (x * f64::from(width)) as usize;
            let py = (y * f64::from(height)) as usize;
            let at = (py * width as usize + px) * 4;
            rgba[at] > 200 && rgba[at + 1] < 50
        };
        let (_, full) = desktop.preview_texture().unwrap().expect("a frame");
        assert_eq!(full, [1920, 1080]);
        assert!(red_at(&desktop, 0.25, 0.5));
        assert!(!red_at(&desktop, 0.5, 0.5));
        desktop.update_settings(|settings| {
            settings.playback.preview_quality = cutlass_settings::PreviewQuality::Low;
        });
        let (_, low) = desktop.preview_texture().unwrap().expect("a frame");
        assert_eq!(low, [480, 270]);
        assert!(red_at(&desktop, 0.25, 0.5));
        assert!(!red_at(&desktop, 0.5, 0.5));
        assert!(!red_at(&desktop, 0.25, 0.3));
    }

    /// Four seconds of a 3840x2160 60 fps BT.2020 HLG movie, repainted at
    /// about 120 Hz as the window does: no repaint waits on a late picture.
    /// Run with `--release --ignored --nocapture` for the timing.
    #[test]
    #[ignore = "plays a 4K60 HDR movie in real time"]
    fn a_4k60_hdr_movie_plays_without_late_pictures() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/15215997_3840_2160_60fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the 4K60 HDR movie is missing");
            return;
        }
        let instance = eframe::wgpu::Instance::new(
            eframe::wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 20_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 20_000_000));
        draft.materials.videos[0].duration = Micros(20_000_000);
        draft.duration = Micros(20_000_000);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.attach_gpu(&state);
        desktop.preview_texture().unwrap().expect("first frame");
        desktop.play();
        let start = std::time::Instant::now();
        let mut last = start;
        let (mut paints, mut stale, mut busy) = (0_u32, 0_u32, std::time::Duration::ZERO);
        let mut worst = std::time::Duration::ZERO;
        while start.elapsed() < std::time::Duration::from_secs(4) {
            let now = std::time::Instant::now();
            desktop.advance(i64::try_from((now - last).as_micros()).unwrap());
            last = now;
            let t = std::time::Instant::now();
            desktop.preview_texture().unwrap();
            let spent = t.elapsed();
            busy += spent;
            worst = worst.max(spent);
            paints += 1;
            if desktop.preview_pending() {
                stale += 1;
            }
            std::thread::sleep(std::time::Duration::from_micros(8_333).saturating_sub(spent));
        }
        eprintln!(
            "playhead {} ms after 4000 ms, {paints} paints, {stale} late, preview {:.2} ms a paint, worst {:.2} ms",
            desktop.playhead.0 / 1000,
            busy.as_secs_f64() * 1000.0 / f64::from(paints),
            worst.as_secs_f64() * 1000.0,
        );
        assert_eq!(stale, 0, "{stale} of {paints} paints showed a late picture");
    }

    #[test]
    #[ignore = "decodes seconds of a real movie; slow in a debug build"]
    fn a_sticker_follows_a_tracked_shirt_on_a_real_movie() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the movie is missing");
            return;
        }
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 4_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_000_000));
        draft.materials.videos[0].duration = Micros(4_000_000);
        draft.duration = Micros(4_000_000);
        let id = draft.tracks[0].segments[0].id.clone();
        let material = draft.tracks[0].segments[0].material_id.clone();
        // A clip on a sticker row stands in for the sticker: above the
        // shirt, a quarter of its size.
        let mut sticker = Segment::new("follower", material.as_str(), TimeRange::new(0, 4_000_000));
        sticker.clip.transform.y = 0.3;
        sticker.uniform_scale.value = 0.25;
        let mut lane = Track::main("stickers");
        lane.kind = TrackType::Sticker;
        lane.segments.push(sticker);
        draft.tracks.push(lane);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(id.clone()));
        desktop.seek(Micros(1_000_000));
        // The shirt at one second, in pixels, then in the clip's own frame.
        let (x0, y0, x1, y1) = (915.0, 435.0, 1080.0, 600.0);
        let unit = |x: f64, y: f64| (2.0 * x / 1920.0 - 1.0, 1.0 - 2.0 * y / 1080.0);
        let corners = [unit(x0, y0), unit(x1, y0), unit(x1, y1), unit(x0, y1)];
        let started = std::time::Instant::now();
        desktop
            .track_object(
                id.clone(),
                Micros(1_000_000),
                corners,
                cutlass_model::TrackMode::Object,
                vec!["follower".into()],
                vec![id.clone()],
            )
            .unwrap();
        let until = started + std::time::Duration::from_secs(600);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        eprintln!(
            "tracked in {:.1}s; notice {:?}",
            started.elapsed().as_secs_f64(),
            desktop.notice()
        );
        let draft = desktop.draft().unwrap();
        let record = &draft.materials.video_trackings[0];
        let samples = record.fields["path"].as_array().map_or(0, Vec::len);
        let follower = &draft.tracks[1].segments[0];
        let keys = cutlass_model::key_offsets(follower);
        eprintln!("{samples} frames tracked, {} keys", keys.len());
        assert!(samples > 60, "{samples} frames");
        assert!(keys.len() >= 2 && keys.len() < samples / 2);
        let pose = |t: i64| {
            let (clip, uniform) =
                cutlass_model::clip_at(follower, &draft.keyframe_graph_list, Micros(t)).unwrap();
            (clip.transform.x, clip.transform.y, uniform.value)
        };
        let (start, later) = (pose(1_000_000), pose(3_900_000));
        eprintln!("at 1s {start:?}, at 3.9s {later:?}");
        // The man walks away: the shirt shrinks, so the follower does too
        // and moves toward the shirt.
        assert!((start.2 - 0.25).abs() < 0.01);
        assert!(later.2 < start.2 * 0.9, "{later:?}");
        assert!(later.1 < start.1, "{later:?}");
        // The movie's own mask is a box on the shirt that shrinks with it.
        let mask_at = |draft: &Draft, t: i64| {
            let clip = &draft.tracks[0].segments[0];
            cutlass_effects::segment_mask(draft, clip).map(|mask| {
                let mask = mask.at(clip, &draft.keyframe_graph_list, Micros(t));
                (mask.x, mask.y, mask.width, mask.height)
            })
        };
        let (mask_start, mask_later) = (
            mask_at(draft, 1_000_000).unwrap(),
            mask_at(draft, 3_900_000).unwrap(),
        );
        eprintln!("mask at 1s {mask_start:?}, at 3.9s {mask_later:?}");
        assert!((mask_start.0 - 0.039).abs() < 0.01 && (mask_start.1 - 0.041).abs() < 0.01);
        assert!((mask_start.2 - 0.086).abs() < 0.005 && (mask_start.3 - 0.153).abs() < 0.005);
        assert!(mask_later.2 < mask_start.2 * 0.9, "{mask_later:?}");

        // Fix the frame at 2.5 s with the box tracked there: the path is
        // redone after it, kept before it, and the follower keeps its pose
        // at the anchor.
        let old_path = record.fields["path"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        desktop.select(Some(id.clone()));
        desktop.seek(Micros(2_500_000));
        desktop.start_fixing().unwrap();
        let fixing = desktop.tracking().unwrap().clone();
        let ((a, b), (c, d)) = fixing.canvas_box.unwrap();
        desktop.set_track_box((a, b), (c, d)).unwrap();
        let started = std::time::Instant::now();
        desktop.run_tracking().unwrap();
        let until = started + std::time::Duration::from_secs(600);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        eprintln!(
            "fixed in {:.1}s; notice {:?}",
            started.elapsed().as_secs_f64(),
            desktop.notice()
        );
        let draft = desktop.draft().unwrap();
        assert_eq!(
            draft.materials.video_trackings.len(),
            1,
            "the old record goes"
        );
        let record = &draft.materials.video_trackings[0];
        assert_eq!(record.fields["anchor"].as_i64(), Some(1_000_000));
        let new_path = record.fields["path"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let before = |rows: &[serde_json::Value]| {
            rows.iter()
                .filter(|row| row[0].as_i64().is_some_and(|t| t < 2_500_000))
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(before(&new_path), before(&old_path));
        assert!(new_path.len() > 60, "{} frames", new_path.len());
        let follower = &draft.tracks[1].segments[0];
        let (clip, uniform) =
            cutlass_model::clip_at(follower, &draft.keyframe_graph_list, Micros(1_000_000))
                .unwrap();
        assert!((clip.transform.x - start.0).abs() < 1e-9);
        assert!((clip.transform.y - start.1).abs() < 1e-9);
        assert!((uniform.value - start.2).abs() < 1e-9);
        let mask_fixed = mask_at(draft, 1_000_000).unwrap();
        assert!(
            (mask_fixed.0 - mask_start.0).abs() < 1e-5
                && (mask_fixed.2 - mask_start.2).abs() < 1e-5,
            "the mask keeps its place at the anchor: {mask_fixed:?}"
        );
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        let draft = desktop.draft().unwrap();
        assert!(draft.materials.video_trackings.is_empty());
        assert!(mask_at(draft, 1_000_000).is_none(), "the box mask goes too");
    }

    #[test]
    #[ignore = "decodes seconds of a real movie; slow in a debug build"]
    fn camera_tracking_holds_a_shirt_still_on_a_real_movie() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the movie is missing");
            return;
        }
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 4_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_000_000));
        draft.materials.videos[0].duration = Micros(4_000_000);
        draft.duration = Micros(4_000_000);
        let id = draft.tracks[0].segments[0].id.clone();
        let material = draft.tracks[0].segments[0].material_id.clone();
        let mut sticker = Segment::new("follower", material.as_str(), TimeRange::new(0, 4_000_000));
        sticker.uniform_scale.value = 0.25;
        // On the shirt's middle, so how far it moves is the shirt's own
        // walk, not its gap to the shirt growing or shrinking.
        sticker.clip.transform.x = (997.5 - 960.0) / 960.0;
        sticker.clip.transform.y = (540.0 - 517.5) / 540.0;
        sticker.render_index = TrackType::Sticker.render_floor().unwrap_or(0);
        let mut lane = Track::main("stickers");
        lane.kind = TrackType::Sticker;
        lane.segments.push(sticker);
        // Above the movie: the first row is the top one.
        draft.tracks.insert(0, lane);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let wait = |desktop: &mut Shell, what: &str| {
            let started = std::time::Instant::now();
            let until = started + std::time::Duration::from_secs(900);
            while desktop.poll_job() && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            eprintln!(
                "{what} in {:.1}s; notice {:?}",
                started.elapsed().as_secs_f64(),
                desktop.notice()
            );
        };
        let shirt = ((915.0, 435.0), (1080.0, 600.0));
        // How far a sticker following the shirt moves from 1 s to 3.9 s.
        let drift = |desktop: &mut Shell, what: &str, shirt: ((f64, f64), (f64, f64))| {
            desktop.select(Some("follower".into()));
            desktop.seek(Micros(1_000_000));
            desktop.start_following().unwrap();
            desktop.set_track_box(shirt.0, shirt.1).unwrap();
            desktop.run_tracking().unwrap();
            wait(desktop, what);
            let draft = desktop.draft().unwrap();
            let follower = &draft.tracks[0].segments[0];
            let at = |t: i64| {
                let (clip, uniform) =
                    cutlass_model::clip_at(follower, &draft.keyframe_graph_list, Micros(t))
                        .unwrap();
                (clip.transform.x, clip.transform.y, uniform.value)
            };
            // The furthest it gets from where it was at 1 s, and its size
            // at the end against its size then.
            let first = at(1_000_000);
            let moved = (1_000_000..=3_900_000)
                .step_by(100_000)
                .map(|t| {
                    let p = at(t);
                    (p.0 - first.0).hypot(p.1 - first.1)
                })
                .fold(0.0, f64::max);
            let grew = at(3_900_000).2 / first.2;
            desktop.stop_following().unwrap();
            (moved, grew)
        };
        let (free, free_size) = drift(&mut desktop, "followed on the plain movie", shirt);

        desktop.select(Some(id.clone()));
        desktop.seek(Micros(1_000_000));
        desktop.start_camera_tracking().unwrap();
        desktop
            .set_camera_with(cutlass_model::LockWith {
                fit: true,
                keep_size: true,
                blur: true,
            })
            .unwrap();
        desktop.set_track_box(shirt.0, shirt.1).unwrap();
        desktop.run_tracking().unwrap();
        wait(&mut desktop, "camera tracked");
        assert!(desktop.camera_lock().is_some(), "{:?}", desktop.notice());
        let draft = desktop.draft().unwrap();
        let record = &draft.materials.lock_objects[0];
        eprintln!(
            "zoom {:?}, {} keys",
            record.fields["zoom"],
            cutlass_model::key_offsets(&draft.tracks[1].segments[0]).len()
        );
        assert!(
            draft
                .materials
                .canvases
                .iter()
                .any(|c| c.kind == "canvas_blur")
        );

        // The subject as the locked clip draws it: its middle in the
        // picture, where the clip's own keys put it on the canvas. The
        // movie sat at the middle at a scale of one when it was tracked.
        let path = super::follow::record_path(record).expect("the lock keeps its path");
        let movie = &draft.tracks[1].segments[0];
        let shown = |sample: &cutlass_model::TrackSample| {
            let (clip, uniform) =
                cutlass_model::clip_at(movie, &draft.keyframe_graph_list, sample.time).unwrap();
            let scale = if uniform.on {
                uniform.value
            } else {
                clip.scale.x
            };
            let middle = sample
                .corners
                .iter()
                .fold((0.0, 0.0), |s, c| (s.0 + c.0 / 4.0, s.1 + c.1 / 4.0));
            (
                clip.transform.x + scale * middle.0,
                clip.transform.y + scale * middle.1,
            )
        };
        let span: Vec<_> = path
            .samples
            .iter()
            .filter(|s| (1_000_000..=3_900_000).contains(&s.time.0))
            .collect();
        let start = shown(span[0]);
        let off = span
            .iter()
            .map(|s| {
                let p = shown(s);
                (p.0 - start.0).hypot(p.1 - start.1)
            })
            .fold(0.0, f64::max);
        eprintln!("through the clip's keys the subject strays {off:.4} at most");
        assert!(off < 0.01, "the keys hold the subject: {off}");

        // The same patch of shirt boxed again where the lock shows it, as
        // big as the zoom draws it, so the tracker starts from what it
        // started from on the plain movie.
        let zoom = record.fields["zoom"].as_f64().unwrap();
        let middle = (960.0 + start.0 * 960.0, 540.0 - start.1 * 540.0);
        let half = 82.5 * zoom;
        let boxed = (
            (middle.0 - half, middle.1 - half),
            (middle.0 + half, middle.1 + half),
        );
        let (held, held_size) = drift(&mut desktop, "followed on the camera-tracked movie", boxed);
        eprintln!(
            "the shirt moves {free:.3} and scales {free_size:.2} on the plain movie, {held:.3} and {held_size:.2} held"
        );
        assert!(free > 0.03, "the shirt walks on the plain movie: {free}");
        assert!(
            held < free / 3.0,
            "camera tracking holds it: {held} against {free}"
        );
        assert!(free_size < 0.8, "the shirt walks away: {free_size}");
        assert!(
            (held_size - 1.0).abs() < 0.1,
            "Lock object size keeps it: {held_size}"
        );
    }

    #[test]
    #[ignore = "decodes seconds of a real movie; slow in a debug build"]
    fn a_sticker_and_a_mask_follow_a_shirt_set_up_from_the_follower_on_a_real_movie() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the movie is missing");
            return;
        }
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 4_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_000_000));
        draft.materials.videos[0].duration = Micros(4_000_000);
        draft.duration = Micros(4_000_000);
        let id = draft.tracks[0].segments[0].id.clone();
        let material = draft.tracks[0].segments[0].material_id.clone();
        let mut sticker = Segment::new("follower", material.as_str(), TimeRange::new(0, 4_000_000));
        sticker.clip.transform.y = 0.3;
        sticker.uniform_scale.value = 0.25;
        // Drawn over the movie, as an added sticker is.
        sticker.render_index = TrackType::Sticker.render_floor().unwrap_or(0);
        let mut lane = Track::main("stickers");
        lane.kind = TrackType::Sticker;
        lane.segments.push(sticker);
        // Above the movie: the first row is the top one.
        draft.tracks.insert(0, lane);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let wait = |desktop: &mut Shell, what: &str| {
            let started = std::time::Instant::now();
            let until = started + std::time::Duration::from_secs(600);
            while desktop.poll_job() && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            eprintln!(
                "{what} in {:.1}s; notice {:?}",
                started.elapsed().as_secs_f64(),
                desktop.notice()
            );
        };
        // The sticker picks the shirt under it at one second, as the
        // Tracking tab's Custom does: a box in canvas pixels.
        desktop.select(Some("follower".into()));
        desktop.seek(Micros(1_000_000));
        desktop.start_following().unwrap();
        assert_eq!(desktop.tracking().unwrap().segment_id, id);
        desktop
            .set_track_box((915.0, 435.0), (1080.0, 600.0))
            .unwrap();
        desktop.run_tracking().unwrap();
        wait(&mut desktop, "tracked");
        let following = desktop.following().expect("the sticker follows");
        assert_eq!(following.target, id);
        assert!(!following.by_mask);
        let draft = desktop.draft().unwrap();
        let follower = &draft.tracks[0].segments[0];
        let pose = |draft: &Draft, t: i64| {
            let follower = &draft.tracks[0].segments[0];
            let (clip, uniform) =
                cutlass_model::clip_at(follower, &draft.keyframe_graph_list, Micros(t)).unwrap();
            (clip.transform.x, clip.transform.y, uniform.value)
        };
        let (start, later) = (pose(draft, 1_000_000), pose(draft, 3_900_000));
        eprintln!(
            "{} keys; at 1s {start:?}, at 3.9s {later:?}",
            cutlass_model::key_offsets(follower).len()
        );
        assert!((start.2 - 0.25).abs() < 0.01);
        assert!(later.2 < start.2 * 0.9, "the shirt walks away: {later:?}");
        assert!(later.1 < start.1, "{later:?}");

        // Fix a frame from the sticker, then stop following.
        desktop.seek(Micros(2_500_000));
        desktop.start_fixing_following().unwrap();
        let ((a, b), (c, d)) = desktop.tracking().unwrap().canvas_box.unwrap();
        desktop.set_track_box((a, b), (c, d)).unwrap();
        desktop.run_tracking().unwrap();
        wait(&mut desktop, "fixed");
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.materials.video_trackings.len(), 1);
        let fixed = pose(draft, 1_000_000);
        assert!((fixed.2 - start.2).abs() < 1e-9, "the anchor pose stays");
        desktop.stop_following().unwrap();
        assert!(desktop.following().is_none());
        let draft = desktop.draft().unwrap();
        assert!(draft.materials.video_trackings.is_empty());
        let after = pose(draft, 3_900_000);
        assert!(
            (after.2 - 0.25).abs() < 1e-9,
            "back to its own size: {after:?}"
        );

        // The movie's mask follows the shirt from the Mask page's Track.
        desktop.select(Some(id.clone()));
        desktop.seek(Micros(1_000_000));
        desktop.start_mask_following().unwrap();
        desktop
            .set_track_box((915.0, 435.0), (1080.0, 600.0))
            .unwrap();
        desktop.run_tracking().unwrap();
        wait(&mut desktop, "mask tracked");
        assert!(desktop.following().is_some_and(|f| f.by_mask));
        let draft = desktop.draft().unwrap();
        let clip = &draft.tracks[1].segments[0];
        let mask = cutlass_effects::segment_mask(draft, clip).expect("a box mask");
        let (m0, m1) = (
            mask.at(clip, &draft.keyframe_graph_list, Micros(1_000_000)),
            mask.at(clip, &draft.keyframe_graph_list, Micros(3_900_000)),
        );
        eprintln!(
            "mask at 1s {:?}, at 3.9s {:?}",
            (m0.x, m0.y, m0.width),
            (m1.x, m1.y, m1.width)
        );
        assert!(m1.width < m0.width * 0.9, "the mask shrinks with the shirt");
    }

    #[test]
    #[ignore = "runs the selection model and the tracker on a real movie"]
    fn a_click_on_the_walking_man_boxes_him_and_a_sticker_follows() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() || !super::select::vision_model_here() {
            eprintln!("skipped: the movie or the selection model is missing");
            return;
        }
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 4_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_000_000));
        draft.materials.videos[0].duration = Micros(4_000_000);
        draft.duration = Micros(4_000_000);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(1_000_000));
        desktop.add_sticker("sticker:heart").unwrap();
        desktop.start_following().unwrap();
        assert!(desktop.track_subject_enabled());
        let started = std::time::Instant::now();
        // The shirt's middle.
        desktop.pick_track_subject(997.0, 517.0).unwrap();
        let until = started + std::time::Duration::from_secs(600);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let ((x0, y0), (x1, y1)) = desktop
            .tracking()
            .and_then(|t| t.canvas_box)
            .unwrap_or_else(|| panic!("a box; notice {:?}", desktop.notice()));
        eprintln!(
            "found in {:.1}s: box ({x0:.0}, {y0:.0}) to ({x1:.0}, {y1:.0})",
            started.elapsed().as_secs_f64()
        );
        // Around the click, and smaller than the frame.
        assert!(x0 < 997.0 && 997.0 < x1 && y0 < 517.0 && 517.0 < y1);
        assert!(x1 - x0 < 960.0 && y1 - y0 < 900.0);
        desktop.run_tracking().unwrap();
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            desktop.following().is_some(),
            "notice {:?}",
            desktop.notice()
        );
    }

    /// A movie from `local-files` trimmed to `seconds`, opened, or `None`
    /// with a note when it or the detectors are missing.
    fn detect_movie(
        temp: &Temp,
        file: &str,
        size: (u32, u32),
        seconds: i64,
    ) -> Option<(Shell, SegmentId)> {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(file);
        let here = [
            cutlass_vision::Part::Face,
            cutlass_vision::Part::Body,
            cutlass_vision::Part::Hand,
        ]
        .into_iter()
        .all(super::select::detector_here);
        if !movie.is_file() || !here {
            eprintln!("skipped: {file} or the detectors are missing");
            return None;
        }
        let mut draft = crate::open_movie::movie_draft(&movie, size.0, size.1, false).unwrap();
        let length = seconds * 1_000_000;
        draft.tracks[0].segments[0].target = TimeRange::new(0, length);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, length));
        draft.materials.videos[0].duration = Micros(length);
        draft.duration = Micros(length);
        let id = draft.tracks[0].segments[0].id.clone();
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        Some((desktop, id))
    }

    fn finish(desktop: &mut Shell, what: &str) {
        let started = std::time::Instant::now();
        let until = started + std::time::Duration::from_secs(600);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        eprintln!(
            "{what} in {:.1}s; notice {:?}",
            started.elapsed().as_secs_f64(),
            desktop.notice()
        );
    }

    #[test]
    #[ignore = "runs the body detector and the tracker on a real movie"]
    fn body_finds_the_walking_man_and_a_sticker_and_a_mask_follow_him() {
        let temp = Temp::new();
        let Some((mut desktop, movie)) =
            detect_movie(&temp, "16929689_1920_1080_30fps.mp4", (1920, 1080), 4)
        else {
            return;
        };
        desktop.seek(Micros(1_000_000));
        desktop.add_sticker("sticker:heart").unwrap();
        desktop.start_following().unwrap();
        desktop.find_track_part(cutlass_vision::Part::Body).unwrap();
        finish(&mut desktop, "body found");
        let tracking = desktop.tracking().unwrap();
        assert_eq!(tracking.found, Some(cutlass_vision::Part::Body));
        let ((x0, y0), (x1, y1)) = tracking.canvas_box.unwrap();
        eprintln!("body box ({x0:.0}, {y0:.0}) to ({x1:.0}, {y1:.0})");
        // Head to foot around the shirt, about (997, 517).
        assert!(x0 < 997.0 && 997.0 < x1 && y0 < 450.0 && y1 > 900.0);
        desktop.run_tracking().unwrap();
        finish(&mut desktop, "tracked");
        assert!(desktop.following().is_some());
        // The mask on the movie, from the Mask page's Find.
        desktop.select(Some(movie.clone()));
        desktop.seek(Micros(1_000_000));
        desktop.start_mask_following().unwrap();
        desktop.find_track_part(cutlass_vision::Part::Body).unwrap();
        finish(&mut desktop, "body found for the mask");
        desktop.run_tracking().unwrap();
        finish(&mut desktop, "mask tracked");
        assert!(desktop.following().is_some_and(|f| f.by_mask));
    }

    #[test]
    #[ignore = "runs the face and hand detectors and the tracker on real movies"]
    fn face_and_hand_find_their_subject_and_a_text_follows_the_face() {
        let temp = Temp::new();
        let Some((mut desktop, _)) =
            detect_movie(&temp, "9489379-uhd_4096_2160_25fps.mp4", (4096, 2160), 3)
        else {
            return;
        };
        desktop.seek(Micros(0));
        let card = cutlass_editor::title_style("title:default")
            .unwrap()
            .card_id();
        desktop.add_title(&card).unwrap();
        desktop.seek(Micros(2_000_000));
        desktop.start_following().unwrap();
        desktop.find_track_part(cutlass_vision::Part::Face).unwrap();
        finish(&mut desktop, "face found");
        let ((x0, y0), (x1, y1)) = desktop.tracking().unwrap().canvas_box.unwrap();
        eprintln!("face box ({x0:.0}, {y0:.0}) to ({x1:.0}, {y1:.0})");
        // The canvas is the movie's 4096 by 2160; at 1280 wide the face was
        // about (549, 140) to (728, 378).
        let k = 4096.0 / 1280.0;
        assert!((x0 - 549.0 * k).abs() < 60.0 && (y1 - 378.0 * k).abs() < 60.0);
        desktop.run_tracking().unwrap();
        finish(&mut desktop, "face tracked");
        assert!(desktop.following().is_some());

        let temp = Temp::new();
        let Some((mut desktop, _)) =
            detect_movie(&temp, "6905095-hd_1920_1080_25fps.mp4", (1920, 1080), 3)
        else {
            return;
        };
        desktop.seek(Micros(0));
        desktop.add_sticker("sticker:heart").unwrap();
        desktop.seek(Micros(2_000_000));
        desktop.start_following().unwrap();
        desktop.find_track_part(cutlass_vision::Part::Hand).unwrap();
        finish(&mut desktop, "hand found");
        let ((x0, y0), (x1, y1)) = desktop.tracking().unwrap().canvas_box.unwrap();
        eprintln!("hand box ({x0:.0}, {y0:.0}) to ({x1:.0}, {y1:.0})");
        // At 1280 wide her palms were near (632, 277) and (496, 229).
        let k = 1920.0 / 1280.0;
        let (cx, cy) = ((x0 + x1) / 2.0 / k, (y0 + y1) / 2.0 / k);
        assert!(
            [(632.0, 277.0), (496.0, 229.0)]
                .iter()
                .any(|(x, y)| (cx - x).abs() < 25.0 && (cy - y).abs() < 25.0),
            "({cx}, {cy})"
        );
    }

    #[test]
    #[ignore = "runs the selection model on a real movie; slow in a debug build"]
    fn a_click_on_a_real_movie_cuts_the_clip_down_to_the_object() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() || !super::select::vision_model_here() {
            eprintln!("skipped: the movie or the selection model is missing");
            return;
        }
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 5_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 5_000_000));
        draft.materials.videos[0].duration = Micros(5_000_000);
        draft.duration = Micros(5_000_000);
        let id = draft.tracks[0].segments[0].id.clone();
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(id.clone()));
        desktop.seek(Micros(1_000_000));
        assert!(desktop.pick_enabled(), "{:?}", desktop.start_picking());
        desktop.start_picking().unwrap();
        let started = std::time::Instant::now();
        desktop.pick_at(960.0, 540.0, true).unwrap();
        let until = started + std::time::Duration::from_secs(300);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        eprintln!("first click: {:.1}s", started.elapsed().as_secs_f64());
        eprintln!("notice: {:?}", desktop.notice());
        let draft = desktop.draft().unwrap();
        let (segment, _) = super::placed(draft, &id).unwrap();
        let selection = cutlass_effects::segment_selection(draft, segment).expect("a selection");
        let alpha = selection.alpha().unwrap();
        let kept = alpha.iter().filter(|&&a| a > 127).count();
        eprintln!(
            "kept {kept} of {} mask pixels ({}x{})",
            alpha.len(),
            selection.width,
            selection.height
        );
        assert!(kept > 0 && kept < alpha.len());
        assert_eq!(desktop.picking().map(|p| p.clicks.len()), Some(1));

        // A second click reuses the frame the model read.
        let again = std::time::Instant::now();
        desktop.pick_at(200.0, 200.0, false).unwrap();
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        eprintln!("second click: {:.1}s", again.elapsed().as_secs_f64());
        assert_eq!(desktop.picking().map(|p| p.clicks.len()), Some(2));
        desktop.stop_picking();
        assert!(desktop.picking().is_none());
    }

    #[test]
    fn a_seek_keeps_the_whole_last_frame_until_the_asked_one_is_ready() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/12471039-uhd_3840_2160_24fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the 4K movie is missing");
            return;
        }
        let instance = eframe::wgpu::Instance::new(
            eframe::wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 3840, 2160, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 9_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 9_000_000));
        draft.materials.videos[0].duration = Micros(9_000_000);
        draft.duration = Micros(9_000_000);
        // Two clips of the movie, so a seek can go back into a clip seen
        // earlier.
        let mut second = draft.tracks[0].segments[0].clone();
        second.id = SegmentId::new("second");
        second.target = TimeRange::new(4_500_000, 4_500_000);
        second.source_range = Some(TimeRange::new(4_500_000, 4_500_000));
        draft.tracks[0].segments[0].target = TimeRange::new(0, 4_500_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_500_000));
        draft.tracks[0].segments.push(second);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.attach_gpu(&state);
        let canvas = |desktop: &Shell| {
            desktop
                .gpu
                .as_ref()
                .and_then(crate::gpu::Preview::read)
                .unwrap()
        };
        desktop.seek(Micros(1_000_000));
        desktop.preview_texture().unwrap().expect("first frame");
        // Into the second clip, back into the first one away from where it
        // was seen, then far in each: each paint before the asked frame is
        // ready shows the frame that was there.
        for to in [6_000_000, 3_100_000, 8_200_000, 400_000, 5_000_000] {
            let before = canvas(&desktop);
            desktop.seek(Micros(to));
            let mut paints = 0;
            loop {
                desktop.preview_texture().unwrap().expect("frame");
                if !desktop.preview_pending() {
                    break;
                }
                assert!(
                    canvas(&desktop) == before,
                    "paint {paints} after seeking to {to} showed another frame"
                );
                assert!(paints < 2_000, "the asked frame never arrived");
                std::thread::sleep(std::time::Duration::from_millis(2));
                paints += 1;
            }
            assert!(
                canvas(&desktop) != before,
                "the seek to {to} showed its frame"
            );
        }
    }

    #[test]
    fn a_far_jump_shows_the_last_picture_until_the_asked_one_decodes() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/12471039-uhd_3840_2160_24fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the 4K movie is missing");
            return;
        }
        let instance = eframe::wgpu::Instance::new(
            eframe::wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 3840, 2160, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 9_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 9_000_000));
        draft.materials.videos[0].duration = Micros(9_000_000);
        draft.duration = Micros(9_000_000);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.attach_gpu(&state);
        desktop.preview_texture().unwrap().expect("first frame");
        assert!(!desktop.preview_pending(), "the first frame waits");

        desktop.seek(Micros(8_200_000));
        desktop.preview_texture().unwrap().expect("held frame");
        assert!(desktop.preview_pending(), "a far jump shows the held frame");
        let mut paints = 0;
        while desktop.preview_pending() {
            assert!(paints < 2_000, "the asked frame never arrived");
            std::thread::sleep(std::time::Duration::from_millis(2));
            desktop.preview_texture().unwrap().expect("frame");
            paints += 1;
        }
        let gpu = desktop
            .gpu
            .as_ref()
            .and_then(crate::gpu::Preview::read)
            .unwrap();
        let cpu = desktop.preview_bytes().unwrap().rgba;
        let off = gpu
            .chunks(4)
            .zip(cpu.chunks(4))
            .filter(|(a, b)| a.iter().zip(b.iter()).any(|(x, y)| x.abs_diff(*y) > 2))
            .count();
        assert!(off * 1000 <= gpu.len() / 4, "{off} pixels differ");
    }

    #[test]
    fn playback_waits_for_the_sound_then_follows_it_and_hears_an_edit() {
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/Expo - You Don't Need a Mac to Build iOS Apps Anymore.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the movie with sound is missing");
            return;
        }
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 8_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 8_000_000));
        draft.materials.videos[0].duration = Micros(8_000_000);
        draft.duration = Micros(8_000_000);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.open_preview_audio(AudioHost::current());
        if desktop.transport.output().clock().is_none() {
            eprintln!("skipped: no audio device");
            return;
        }
        desktop.seek(Micros(1_000_000));
        desktop.play();
        assert!(desktop.transport.is_streaming());
        // Each tick passes the time that really went by, as the window does.
        let mut last = std::time::Instant::now();
        let mut step = |desktop: &mut Shell| {
            std::thread::sleep(std::time::Duration::from_micros(16_667));
            let now = std::time::Instant::now();
            let elapsed = i64::try_from(now.duration_since(last).as_micros()).unwrap();
            last = now;
            desktop.advance(elapsed);
        };
        let mut ticks = 0;
        loop {
            assert!(ticks < 120, "the stream never started");
            step(&mut desktop);
            ticks += 1;
            if desktop.transport.heard_frames() != Some(0) {
                break;
            }
            // Nothing heard after this tick, so nothing was heard during it.
            assert_eq!(desktop.playhead, Micros(1_000_000), "the picture held");
        }
        for _ in 0..30 {
            step(&mut desktop);
        }
        let heard = desktop.transport.heard_time().unwrap();
        assert!(desktop.playhead.0 > 1_300_000, "playback moved");
        assert!(
            (desktop.playhead.0 - heard.0).abs() < 10_000,
            "picture {} audio {}",
            desktop.playhead.0,
            heard.0
        );
        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::MUTE)
            .unwrap();
        step(&mut desktop);
        let revision = desktop.session.as_ref().unwrap().revision();
        assert_eq!(desktop.transport.mix_revision(), Some(revision));
        desktop.pause();
        assert!(!desktop.transport.is_streaming());
    }

    #[test]
    fn preview_draws_a_real_movie_on_the_gpu_like_the_cpu() {
        let movie =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/IMG_8143.MP4");
        if !movie.is_file() {
            eprintln!("skipped: ../local-files/IMG_8143.MP4 is missing");
            return;
        }
        let instance = eframe::wgpu::Instance::new(
            eframe::wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let state = match pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) {
            Ok(state) => state,
            Err(error) => {
                eprintln!("skipped: {error}");
                return;
            }
        };
        let temp = Temp::new();
        let draft = crate::open_movie::movie_draft(&movie, 848, 608, true).unwrap();
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.attach_gpu(&state);
        desktop.seek(Micros(400_000));

        let (id, size) = desktop.preview_texture().unwrap().expect("gpu preview");
        assert_eq!(size, [848, 608]);
        assert!(state.renderer.read().texture(&id).is_some());
        let again = desktop.preview_texture().unwrap().expect("gpu preview");
        assert_eq!(again, (id, size));

        let gpu = desktop
            .gpu
            .as_ref()
            .and_then(crate::gpu::Preview::read)
            .unwrap();
        let cpu = desktop.preview_bytes().unwrap().rgba;
        let off = gpu
            .chunks(4)
            .zip(cpu.chunks(4))
            .filter(|(a, b)| a.iter().zip(b.iter()).any(|(x, y)| x.abs_diff(*y) > 2))
            .count();
        assert!(off * 1000 <= gpu.len() / 4, "{off} pixels differ");

        desktop.seek(Micros(433_334));
        let (next, _) = desktop.preview_texture().unwrap().expect("gpu preview");
        assert_eq!(next, id);
        assert_ne!(
            desktop
                .gpu
                .as_ref()
                .and_then(crate::gpu::Preview::read)
                .unwrap(),
            gpu
        );
    }

    pub(super) struct Temp {
        pub(super) path: PathBuf,
    }

    impl Temp {
        pub(super) fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "cutlass-desktop-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Poll until the job lands, or ten seconds pass.
    fn land(desktop: &mut Shell) {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn a_job_lands_on_the_window_thread_and_one_runs_at_a_time() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let (go, gate) = std::sync::mpsc::channel::<()>();
        desktop
            .start_job("Wait", move |progress| {
                progress.stage("Waiting");
                let _ = gate.recv();
                Box::new(|shell: &mut Shell| {
                    shell.set_notice("landed");
                    Ok(())
                })
            })
            .unwrap();
        assert_eq!(desktop.job().map(|job| job.label), Some("Wait".to_owned()));
        assert!(desktop.poll_job(), "still waiting");
        assert_eq!(
            desktop
                .start_job("Second", |_| Box::new(|_: &mut Shell| Ok(())))
                .unwrap_err()
                .to_string(),
            "Wait is still running"
        );
        go.send(()).unwrap();
        land(&mut desktop);
        assert!(desktop.job().is_none());
        assert_eq!(desktop.notice(), "landed");
    }

    #[test]
    fn a_cancelled_job_or_one_from_a_closed_project_does_not_land() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let landing = || -> super::Landing {
            Box::new(|shell: &mut Shell| {
                shell.set_notice("landed");
                Ok(())
            })
        };
        desktop
            .start_job("Cancel me", move |progress| {
                while !progress.cancelled() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                landing()
            })
            .unwrap();
        desktop.cancel_job();
        assert_eq!(
            desktop.job().map(|job| job.stage),
            Some("Stopping".to_owned())
        );
        land(&mut desktop);
        assert!(desktop.job().is_none());
        assert_ne!(desktop.notice(), "landed");

        let (go, gate) = std::sync::mpsc::channel::<()>();
        desktop
            .start_job("Late", move |_| {
                let _ = gate.recv();
                landing()
            })
            .unwrap();
        desktop.close_project().unwrap();
        go.send(()).unwrap();
        land(&mut desktop);
        assert_eq!(desktop.notice(), "Late finished after its project closed");
    }

    #[test]
    fn transcribe_runs_as_a_job_and_the_caption_lands_when_it_finishes() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let sound = root.join("Expo - You Don't Need a Mac to Build iOS Apps Anymore.m4a");
        if !sound.is_file()
            || !super::speech_model::speech_model_here(&cutlass_speech::model::PARAKEET)
        {
            cutlass_transcription::weights_missing("the sound or the speech model");
            eprintln!("skipped: the sound or the speech model is missing");
            return;
        }
        let temp = Temp::new();
        // An import copies the file in and keeps its path inside the project.
        std::fs::create_dir_all(temp.path.join("Resources")).unwrap();
        std::fs::copy(&sound, temp.path.join("Resources/talk.m4a")).unwrap();
        let mut draft = Draft::empty("draft");
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("talk"),
            path: "Resources/talk.m4a".to_owned(),
            duration: Micros(6_000_000),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("sound");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("talk", "talk", TimeRange::new(0, 6_000_000));
        segment.source_range = Some(TimeRange::new(0, 6_000_000));
        track.segments.push(segment);
        draft.tracks.push(track);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("talk")));
        let revision = desktop.revision();
        desktop.transcribe().unwrap();
        assert_eq!(
            desktop.job().map(|job| job.label),
            Some("Transcribe".to_owned())
        );
        // The window is free while the model runs: nothing has landed yet.
        assert_eq!(desktop.revision(), revision);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(300);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(desktop.job().is_none(), "the transcript took too long");
        assert_eq!(desktop.notice(), "", "{}", desktop.notice());
        let draft = desktop.draft().unwrap();
        assert!(
            draft
                .tracks
                .iter()
                .any(|track| track.kind == TrackType::Text && !track.segments.is_empty()),
            "no caption landed"
        );
        // The model stays loaded for the next transcript.
        assert!(desktop.speech.borrow().is_some());

        // Re-run hears the same project-relative file again.
        let caption = draft
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Text)
            .and_then(|track| track.segments.first())
            .map(|segment| segment.id.clone())
            .unwrap();
        desktop.select(Some(caption));
        assert!(desktop.rerun_caption_enabled());
        desktop.set_caption_style("pop").unwrap();
        let revision = desktop.revision();
        desktop.rerun_caption().unwrap();
        assert_eq!(
            desktop.job().map(|job| job.label),
            Some("Re-run captions".to_owned())
        );
        let until = std::time::Instant::now() + std::time::Duration::from_secs(300);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(desktop.job().is_none(), "the re-run took too long");
        assert_eq!(desktop.notice(), "", "{}", desktop.notice());
        assert_eq!(
            desktop.revision(),
            revision.map(|r| r + 1),
            "the re-run is one step"
        );
        let draft = desktop.draft().unwrap();
        let text = draft
            .materials
            .texts
            .iter()
            .find(|text| !text.words.text.is_empty())
            .expect("the caption keeps words");
        assert_eq!(text.caption_style, "pop");
    }

    #[test]
    fn a_rerun_opens_the_heard_file_through_the_project_folder() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("talk"),
            // A relative path may not step out of the project.
            path: "../outside.m4a".to_owned(),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("sound");
        track.kind = TrackType::Audio;
        track
            .segments
            .push(Segment::new("talk", "talk", TimeRange::new(0, 2_000_000)));
        draft.tracks.push(track);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("talk")));
        assert_eq!(
            desktop.transcribe().unwrap_err().to_string(),
            "the clip has no sound"
        );
        let heard = CaptionStandIn {
            words: vec![RecognizedWord {
                text: "hi".to_owned(),
                start_ms: 0,
                end_ms: 400,
            }],
        };
        desktop.transcribe_with(&heard, &mut CaptionTone).unwrap();
        let caption = desktop
            .draft()
            .unwrap()
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Text)
            .map(|track| track.segments[0].id.clone())
            .unwrap();
        desktop.select(Some(caption));
        assert!(desktop.rerun_caption_enabled());
        let revision = desktop.revision();
        assert_eq!(
            desktop.rerun_caption().unwrap_err().to_string(),
            "the clip has no sound"
        );
        assert!(desktop.job().is_none());
        assert_eq!(desktop.revision(), revision);
    }

    #[test]
    fn split_scenes_runs_as_a_job_and_cuts_a_real_movie_when_it_lands() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let movie =
            root.join("Fireship - 5 open source tools that replaced my $320 mo AI stack.mp4");
        let Ok(movie) = movie.canonicalize() else {
            eprintln!("skipped: {} is missing", movie.display());
            return;
        };
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 30_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 30_000_000));
        draft.duration = Micros(30_000_000);
        let clip = draft.tracks[0].segments[0].id.clone();
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(clip));
        let revision = desktop.revision();
        desktop.split_scenes().unwrap();
        assert_eq!(
            desktop.revision(),
            revision,
            "nothing lands before the job ends"
        );
        assert!(desktop.split_scenes().is_err(), "a second job waits");
        let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(desktop.job().is_none(), "the scenes took too long");
        assert_eq!(desktop.notice(), "", "{}", desktop.notice());
        let clips = desktop.draft().unwrap().tracks[0].segments.len();
        assert!(clips > 1, "30 s of a fast-cut video has a scene change");
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 1);
    }

    fn empty_project(dir: &Path) {
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        Folder::new(draft).save(dir).unwrap();
    }

    fn draft_only(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let mut draft = Draft::empty("draft");
        draft.name = "Only".to_owned();
        std::fs::write(
            dir.join("draft_info.json"),
            cutlass_store::write_draft(&draft).unwrap(),
        )
        .unwrap();
    }

    fn color_project(dir: &Path) {
        let mut draft = Draft::empty("draft");
        draft.name = "Color".to_owned();
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft
            .canvas_config
            .rest
            .insert("kept_field".to_owned(), serde_json::json!({"n": 1}));
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "color".into(),
            is_color_clip: true,
            solid_color: "0xFF336699".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0].segments.push(Segment::new(
            "segment",
            "color",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(dir).unwrap();
    }

    fn write_wav(path: &Path) {
        let data_bytes = 16_000u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&8_000u32.to_le_bytes());
        bytes.extend_from_slice(&16_000u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        bytes.extend(std::iter::repeat_n(0u8, data_bytes as usize));
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn an_empty_folder_opens_one_main_lane_and_a_second_open_is_held() {
        let temp = Temp::new();
        draft_only(&temp.path);
        let mut first = shell();
        first.open_folder(&temp.path).unwrap();
        assert_eq!(first.lanes().len(), 1);
        assert!(first.lanes()[0].main);
        assert!(first.lanes()[0].clips.is_empty());
        assert!(temp.path.join(".locked").is_file());
        let mut second = shell();
        let error = second.open_folder(&temp.path).unwrap_err();
        // The refusal names the process that holds it and its lock file.
        let said = error.to_string();
        assert!(said.contains("open in another Cutlass"), "{said}");
        assert!(
            said.contains(&format!("process {}", std::process::id())),
            "{said}"
        );
        assert!(said.contains(".locked"), "{said}");
        assert!(second.draft().is_none());
    }

    #[test]
    fn opening_a_project_notes_it_as_recent_and_says_when_the_last_app_did_not_close() {
        let temp = Temp::new();
        let elsewhere = temp.path.join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        draft_only(&elsewhere);
        let settings_file = temp.path.join("settings").join("settings.json");
        let mut desktop = shell();
        desktop.keep_settings_file(settings_file.clone(), 0);
        desktop.open_folder(&elsewhere).unwrap();
        assert!(desktop.notice().is_empty(), "{}", desktop.notice());
        let saved = cutlass_settings::load(&settings_file).unwrap();
        let canonical = elsewhere.canonicalize().unwrap();
        assert_eq!(saved.settings.recent_projects, vec![canonical.clone()]);
        let projects_root = temp.path.join("projects");
        let recent = desktop.recent_projects(&projects_root);
        assert_eq!(recent.len(), 1);
        assert_eq!(recent[0].path, canonical);
        // A project under the projects folder is already on the launch list.
        assert!(desktop.recent_projects(&temp.path).is_empty());
        desktop.close_project().unwrap();

        // A shell that stopped without closing leaves the folder saying it
        // is open; the next open says so.
        std::fs::write(
            elsewhere.join(".locked"),
            b"{\"address\":null,\"open\":true}\n",
        )
        .unwrap();
        desktop.open_folder(&elsewhere).unwrap();
        assert_eq!(desktop.notice(), super::RECOVERED_NOTICE);
    }

    #[test]
    fn a_newer_protocol_is_named_and_not_opened() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.new_version = "192.0.0".to_owned();
        Folder::new(draft).save(&temp.path).unwrap();
        let error = shell().open_folder(&temp.path).unwrap_err();
        assert!(error.to_string().contains("192.0.0"), "{error}");
    }

    #[test]
    fn save_keeps_an_unknown_field_and_leaves_the_undo_stack_out_of_the_backup() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("segment")));
        desktop.set_volume(0.5).unwrap();
        desktop.save().unwrap();
        let saved = std::fs::read(temp.path.join("draft_info.json")).unwrap();
        let backup = std::fs::read(temp.path.join("draft_info.json.bak")).unwrap();
        assert_eq!(saved, backup);
        assert!(!String::from_utf8_lossy(&backup).contains("\"undo\""));
        let reopened = cutlass_store::open(&temp.path).unwrap();
        assert_eq!(
            reopened.folder.draft.canvas_config.rest["kept_field"]["n"],
            1
        );
        assert_eq!(reopened.folder.draft.tracks[0].segments[0].volume, 0.5);
    }

    // Windows does not move a folder while a file in it is open, and the
    // held `.locked` is.
    #[cfg(not(windows))]
    #[test]
    fn a_missing_folder_is_named_and_the_session_stays() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let moved = temp.path.with_file_name(format!(
            "{}-moved",
            temp.path.file_name().unwrap().to_string_lossy()
        ));
        std::fs::rename(&temp.path, &moved).unwrap();
        let error = desktop.save().unwrap_err();
        assert!(matches!(error, ShellError::MissingFolder(_)), "{error}");
        assert_eq!(desktop.draft().unwrap().name, "Color");
        std::fs::rename(&moved, &temp.path).unwrap();
    }

    #[test]
    fn a_clip_filmstrip_fills_from_the_thumbnail_worker() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let movie = root.join("Expo - You Don't Need a Mac to Build iOS Apps Anymore.mp4");
        if !movie.is_file() {
            eprintln!("skipped: {} is missing", movie.display());
            return;
        }
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 4_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_000_000));
        draft.duration = Micros(4_000_000);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let id = SegmentId::new("movie");
        assert!(desktop.film(&id, 400.0, 48.0, 0.0..400.0).is_empty());

        let (sender, receiver) = std::sync::mpsc::channel();
        desktop.start_thumbnails(move || {
            let _ = sender.send(());
        });
        // 4 s across 400 px: 85 px tiles at 48 rows of 16:9, five of them.
        desktop.pixel_size = 400.0 / 4_000_000.0;
        let cells = desktop.film(&id, 400.0, 48.0, 0.0..400.0);
        assert_eq!(cells.len(), 5);
        assert!(cells.iter().all(|cell| cell.thumb.is_none()));
        desktop.send_timeline_asks();
        for _ in 0..cells.len() {
            receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("a thumbnail");
        }
        let cells = desktop.film(&id, 400.0, 48.0, 0.0..400.0);
        for cell in &cells {
            let thumb = cell.thumb.as_ref().expect("stored");
            assert_eq!((thumb.width, thumb.height), (284, 160));
            assert!(thumb.rgba.chunks(4).any(|pixel| pixel[..3] != [0, 0, 0]));
        }
        assert_ne!(cells[0].thumb, cells[4].thumb);
    }

    /// Real movies from `../local-files`, one stored upright and one a
    /// phone stored on its side. Skipped where that folder is missing.
    #[test]
    fn a_filmstrip_made_once_comes_back_from_disk_without_decoding() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        for name in ["16929689_1920_1080_30fps.mp4", "IMG_9420.MOV"] {
            let movie = root.join(name);
            if !movie.is_file() {
                eprintln!("skipped: {} is missing", movie.display());
                return;
            }
            let temp = Temp::new();
            let kept = temp.path.join("thumbnails");
            let project = temp.path.join("project");
            let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
            draft.tracks[0].segments[0].target = TimeRange::new(0, 4_000_000);
            draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_000_000));
            draft.duration = Micros(4_000_000);
            Folder::new(draft).save(&project).unwrap();
            let id = SegmentId::new("movie");
            let strip = |desktop: &mut Shell| {
                desktop.pixel_size = 400.0 / 4_000_000.0;
                desktop.film(&id, 400.0, 48.0, 0.0..400.0)
            };
            let wait = |desktop: &mut Shell, receiver: &std::sync::mpsc::Receiver<()>| {
                // The tiles may change shape once the file is opened, so
                // ask until none is waiting.
                for _ in 0..40 {
                    if strip(desktop).iter().all(|cell| !cell.waiting) {
                        break;
                    }
                    desktop.send_timeline_asks();
                    let _ = receiver.recv_timeout(std::time::Duration::from_secs(10));
                }
                strip(desktop)
            };

            // The first run decodes each tile and keeps it.
            let mut desktop = shell();
            desktop.open_folder(&project).unwrap();
            let (sender, receiver) = std::sync::mpsc::channel();
            desktop.start_thumbnails_in(Some(kept.clone()), move || {
                let _ = sender.send(());
            });
            let first = strip(&mut desktop);
            assert!(
                first
                    .iter()
                    .all(|cell| cell.waiting && cell.thumb.is_none())
            );
            let made = wait(&mut desktop, &receiver);
            assert!(made.len() >= 4, "{name}: {} tiles", made.len());
            assert!(
                made.iter()
                    .all(|cell| !cell.waiting && cell.thumb.is_some())
            );
            let files = || -> usize {
                std::fs::read_dir(&kept)
                    .unwrap()
                    .map(|folder| std::fs::read_dir(folder.unwrap().path()).unwrap().count())
                    .sum()
            };
            let on_disk = files();
            assert!(on_disk >= made.len(), "{name}: {on_disk} kept");
            drop(desktop);

            // The next run has no decoder at all: every tile is read back.
            let mut again = shell();
            again.set_readers(ReaderFactory::default());
            again.open_folder(&project).unwrap();
            let (sender, receiver) = std::sync::mpsc::channel();
            again.start_thumbnails_in(Some(kept.clone()), move || {
                let _ = sender.send(());
            });
            let back = wait(&mut again, &receiver);
            assert_eq!(back.len(), made.len(), "{name}");
            for (was, now) in made.iter().zip(&back) {
                assert_eq!(was.key, now.key, "{name}");
                assert!(!now.waiting, "{name}: {:?} was not kept", now.key.time);
                let (was, now) = (was.thumb.as_ref().unwrap(), now.thumb.as_ref().unwrap());
                assert_eq!((was.width, was.height), (now.width, now.height));
                let apart: u64 = was
                    .rgba
                    .iter()
                    .zip(&now.rgba)
                    .map(|(a, b)| u64::from(a.abs_diff(*b)))
                    .sum();
                assert!(apart / (was.rgba.len() as u64) < 6, "{name}: {apart}");
            }
            assert_eq!(files(), on_disk, "nothing is written twice");

            // A tile still waiting borrows the nearest frame it has.
            again.pixel_size = 400.0 / 2_000_000.0;
            let zoomed = again.film(&id, 800.0, 48.0, 0.0..400.0);
            assert!(zoomed.iter().any(|cell| cell.waiting));
            assert!(zoomed.iter().all(|cell| cell.thumb.is_some()), "{name}");
        }
    }

    #[test]
    fn a_portrait_clip_gets_tall_narrow_tiles() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let movie = root.join("7150172-hd_720_1280_50fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: {} is missing", movie.display());
            return;
        }
        let temp = Temp::new();
        // Stored as 16:9, as a bad probe might; the file's own shape wins.
        let draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        desktop.start_thumbnails(move || {
            let _ = sender.send(());
        });
        desktop.pixel_size = 400.0 / 1_000_000.0;
        let id = SegmentId::new("movie");
        let wide = desktop.film(&id, 400.0, 48.0, 0.0..400.0);
        assert_eq!(wide[0].tile.width, 48.0 * 16.0 / 9.0);
        desktop.send_timeline_asks();
        receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("a thumbnail");
        let tall = desktop.film(&id, 400.0, 48.0, 0.0..400.0);
        assert_eq!(tall[0].tile.width, 27.0);
        let thumb = tall[0].thumb.as_ref().expect("stored");
        assert_eq!((thumb.width, thumb.height), (90, 160));
    }

    #[test]
    fn the_meter_rises_with_heard_sound_and_falls_when_paused() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let sound = root.join("Expo - You Don't Need a Mac to Build iOS Apps Anymore.m4a");
        if !sound.is_file() {
            eprintln!("skipped: {} is missing", sound.display());
            return;
        }
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.duration = Micros(20_000_000);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("song"),
            path: sound.display().to_string(),
            duration: Micros(20_000_000),
            ..MaterialAudio::default()
        });
        let mut segment = Segment::new("song", "song", TimeRange::new(0, 20_000_000));
        segment.source_range = Some(TimeRange::new(0, 20_000_000));
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(5_000_000));
        desktop.play();
        let mut loudest = cutlass_playback::METER_FLOOR_DB;
        for _ in 0..25 {
            desktop.advance(40_000);
            desktop.update_meter(40_000);
            loudest = loudest.max(desktop.meter()[0].level);
        }
        assert!(loudest > -40.0, "{loudest}");
        desktop.pause();
        desktop.update_meter(10_000_000);
        assert!(desktop.meter_resting());
    }

    #[test]
    fn an_audio_clip_reads_its_waveform_from_the_worker() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let sound = root.join("Expo - You Don't Need a Mac to Build iOS Apps Anymore.m4a");
        if !sound.is_file() {
            eprintln!("skipped: {} is missing", sound.display());
            return;
        }
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.duration = Micros(20_000_000);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("song"),
            path: sound.display().to_string(),
            duration: Micros(20_000_000),
            ..MaterialAudio::default()
        });
        let mut segment = Segment::new("song", "song", TimeRange::new(0, 20_000_000));
        segment.source_range = Some(TimeRange::new(0, 20_000_000));
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        desktop.start_waveforms(move || {
            let _ = sender.send(());
        });
        // 20 s across 400 px: one column every 50 ms.
        desktop.pixel_size = 400.0 / 20_000_000.0;
        let id = SegmentId::new("song");
        assert_eq!(desktop.wave(&id, 400.0, 100.0..300.0), None);
        desktop.send_timeline_asks();
        let mut levels = None;
        while receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .is_ok()
        {
            levels = desktop.wave(&id, 400.0, 100.0..300.0);
            let read = desktop.waveforms.as_ref().unwrap().get(
                &desktop
                    .media_file(Some(&sound.display().to_string()))
                    .unwrap(),
            );
            if read.is_some_and(|peaks| peaks.complete) {
                break;
            }
        }
        let wave = levels.expect("peaks");
        assert!(!wave.under_picture);
        let (first, levels) = (wave.first, wave.levels);
        assert_eq!(first, 100);
        assert_eq!(levels.len(), 200);
        assert!(levels.iter().all(|level| (0.0..=1.0).contains(level)));
        let loud = levels.iter().filter(|level| **level > 0.05).count();
        assert!(loud > 100, "{loud} of {} columns have sound", levels.len());

        // The library card's wave is spread once and kept while the peaks
        // and width stay; a new width spreads again.
        let card = desktop.material_wave("song", 64).expect("card wave");
        assert_eq!(card.len(), 64);
        let again = desktop.material_wave("song", 64).unwrap();
        assert!(std::sync::Arc::ptr_eq(&card, &again));
        assert_eq!(desktop.material_wave("song", 32).unwrap().len(), 32);
    }

    #[test]
    fn a_library_picture_shows_its_first_frame_once_read() {
        let temp = Temp::new();
        Folder::new(Draft::empty("draft")).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        assert!(desktop.poster(&id).is_none(), "no worker, no poster");
        let (sender, receiver) = std::sync::mpsc::channel();
        desktop.start_thumbnails(move || {
            let _ = sender.send(());
        });
        let (_, thumb) = desktop.poster(&id).expect("a picture has a poster");
        assert!(thumb.is_none());
        desktop.send_timeline_asks();
        receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the poster was read");
        let (_, thumb) = desktop.poster(&id).unwrap();
        assert!(thumb.is_some_and(|thumb| thumb.width > 0 && thumb.height > 0));
        assert!(
            desktop.material_wave(&id, 10).is_none(),
            "a picture has no sound"
        );
    }

    #[test]
    fn a_video_clip_with_sound_reads_its_waveform_under_the_picture() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let movie = root.join("Expo - You Don't Need a Mac to Build iOS Apps Anymore.mp4");
        if !movie.is_file() {
            eprintln!("skipped: {} is missing", movie.display());
            return;
        }
        let temp = Temp::new();
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = TimeRange::new(0, 20_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 20_000_000));
        draft.duration = Micros(20_000_000);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        desktop.start_waveforms(move || {
            let _ = sender.send(());
        });
        desktop.pixel_size = 400.0 / 20_000_000.0;
        let id = SegmentId::new("movie");
        assert_eq!(
            desktop.wave(&id, 400.0, 0.0..400.0),
            Some(super::ClipWave {
                first: 0,
                levels: Vec::new(),
                gains: Vec::new(),
                under_picture: true,
                muted: false,
            }),
            "a video holds its band open while it is read"
        );
        desktop.send_timeline_asks();
        // Wait until the first 20 s, 2000 buckets, have been read.
        let path = desktop
            .media_file(Some(&movie.display().to_string()))
            .unwrap();
        while desktop
            .waveforms
            .as_ref()
            .unwrap()
            .get(&path)
            .is_none_or(|peaks| peaks.levels.len() < 2_000 && !peaks.complete)
        {
            receiver
                .recv_timeout(std::time::Duration::from_secs(30))
                .expect("peaks");
        }
        let wave = desktop.wave(&id, 400.0, 0.0..400.0).expect("peaks");
        assert!(wave.under_picture);
        assert_eq!(wave.levels.len(), 400);
        let loud = wave.levels.iter().filter(|level| **level > 0.05).count();
        assert!(loud > 200, "{loud} of 400 columns have sound");
    }

    #[test]
    fn a_waveform_follows_the_clip_volume() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let sound = root.join("Expo - You Don't Need a Mac to Build iOS Apps Anymore.m4a");
        if !sound.is_file() {
            eprintln!("skipped: {} is missing", sound.display());
            return;
        }
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.duration = Micros(5_000_000);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("song"),
            path: sound.display().to_string(),
            duration: Micros(5_000_000),
            ..MaterialAudio::default()
        });
        let mut segment = Segment::new("song", "song", TimeRange::new(0, 5_000_000));
        segment.source_range = Some(TimeRange::new(0, 5_000_000));
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        desktop.start_waveforms(move || {
            let _ = sender.send(());
        });
        desktop.pixel_size = 400.0 / 5_000_000.0;
        let id = SegmentId::new("song");
        let _ = desktop.wave(&id, 400.0, 0.0..400.0);
        desktop.send_timeline_asks();
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("peaks");
        let full = desktop.wave(&id, 400.0, 0.0..400.0).expect("peaks").levels;
        desktop.select(Some(id.clone()));
        desktop.set_volume(0.5).unwrap();
        let half = desktop.wave(&id, 400.0, 0.0..400.0).expect("peaks");
        assert!(half.gains.iter().all(|gain| *gain == 0.5));
        let half = half.levels;
        for (full, half) in full.iter().zip(&half) {
            assert!((full * 0.5 - half).abs() < 1e-6);
        }
        let track = desktop.draft().unwrap().tracks[0].id.clone();
        assert!(!desktop.wave(&id, 400.0, 0.0..400.0).unwrap().muted);
        desktop
            .toggle_attribute(track.clone(), TrackAttribute::MUTE)
            .unwrap();
        assert!(desktop.wave(&id, 400.0, 0.0..400.0).unwrap().muted);
        desktop
            .toggle_attribute(track, TrackAttribute::MUTE)
            .unwrap();
        desktop.set_volume(0.0).unwrap();
        let muted = desktop.wave(&id, 400.0, 0.0..400.0).expect("peaks").levels;
        assert!(muted.iter().all(|level| *level == 0.0));
        assert!(full.iter().any(|level| *level > 0.05));
    }

    #[test]
    fn a_video_clip_without_sound_has_no_waveform() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let movie = root.join("7150172-hd_720_1280_50fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: {} is missing", movie.display());
            return;
        }
        let temp = Temp::new();
        let draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        desktop.start_waveforms(move || {
            let _ = sender.send(());
        });
        desktop.pixel_size = 400.0 / 1_000_000.0;
        let id = SegmentId::new("movie");
        assert_eq!(
            desktop.wave(&id, 400.0, 0.0..400.0),
            Some(super::ClipWave {
                first: 0,
                levels: Vec::new(),
                gains: Vec::new(),
                under_picture: true,
                muted: false,
            }),
            "a video holds its band open while it is read"
        );
        desktop.send_timeline_asks();
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("read");
        let path = desktop
            .media_file(Some(&movie.display().to_string()))
            .unwrap();
        let peaks = desktop
            .waveforms
            .as_ref()
            .unwrap()
            .get(&path)
            .expect("read");
        assert!(peaks.complete && peaks.levels.is_empty());
        assert_eq!(desktop.wave(&id, 400.0, 0.0..400.0), None);
    }

    #[test]
    fn the_preview_background_starts_black_and_toggles_clear() {
        let mut desktop = shell();
        assert!(desktop.preview_black());
        desktop.toggle_preview_background();
        assert!(!desktop.preview_black());
        desktop.toggle_preview_background();
        assert!(desktop.preview_black());
    }

    #[test]
    fn an_import_is_written_to_the_folder_without_closing_the_project() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert_eq!(desktop.autosave(), None);
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let wait = desktop.autosave().expect("the write waits for the gap");
        std::thread::sleep(wait);
        // The write runs on its own thread; the window looks again until it
        // has landed.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while let Some(wait) = desktop.autosave() {
            assert!(
                std::time::Instant::now() < until,
                "the autosave never landed"
            );
            std::thread::sleep(wait);
        }
        assert!(!desktop.unsaved());
        drop(desktop);

        let mut reopened = shell();
        reopened.open_folder(&temp.path).unwrap();
        let videos = &reopened.draft().unwrap().materials.videos;
        assert_eq!(videos.len(), 1);
        assert!(
            videos[0].path.ends_with("pattern.png"),
            "{}",
            videos[0].path
        );
        assert_eq!(reopened.autosave(), None);
    }

    #[test]
    fn dropped_files_import_one_after_another_and_a_dropped_project_opens() {
        let temp = Temp::new();
        let project = temp.path.join("project");
        std::fs::create_dir_all(&project).unwrap();
        empty_project(&project);
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        let second = temp.path.join("second.png");
        std::fs::copy(&picture, &second).unwrap();

        let mut desktop = shell();
        let refused = desktop.drop_files(std::slice::from_ref(&picture));
        assert_eq!(
            refused.unwrap_err().to_string(),
            "open a project to import into first"
        );
        desktop.drop_files(std::slice::from_ref(&project)).unwrap();
        assert_eq!(desktop.project_folder(), Some(project.as_path()));

        desktop
            .drop_files(&[picture.clone(), second.clone()])
            .unwrap();
        assert_eq!(
            desktop.job().map(|job| job.label),
            Some("Import".to_owned())
        );
        land_job(&mut desktop);
        let videos = &desktop.draft().unwrap().materials.videos;
        assert_eq!(videos.len(), 2, "{}", desktop.notice());
        assert!(
            desktop
                .drop_files(&[temp.path.join("missing.png")])
                .is_err()
        );
    }

    #[test]
    fn an_autosave_writes_on_its_own_thread_and_a_save_waits_for_it() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let wait = desktop.autosave().expect("the write waits for the gap");
        std::thread::sleep(wait);
        // The write starts and the window is told to look again soon.
        assert_eq!(
            desktop.autosave(),
            Some(std::time::Duration::from_millis(50))
        );
        assert!(desktop.saving.is_some());
        // An explicit save, or quitting, waits for it rather than writing
        // the same files at once.
        desktop.save().unwrap();
        assert!(desktop.saving.is_none());
        assert!(!desktop.unsaved());
        assert_eq!(desktop.autosave(), None);

        // A write still under way when another project opens counts for
        // the project it wrote, not the new one.
        desktop.import_file(&picture).unwrap();
        std::thread::sleep(super::AUTOSAVE_GAP);
        assert!(desktop.autosave().is_some());
        let other = Temp::new();
        empty_project(&other.path);
        desktop.open_folder(&other.path).unwrap();
        assert!(!desktop.unsaved());
        let mut reopened = shell();
        reopened.open_folder(&temp.path).unwrap();
        assert_eq!(reopened.draft().unwrap().materials.videos.len(), 2);
    }

    #[test]
    fn a_failed_autosave_keeps_the_edits_unsaved_for_quit() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        std::fs::remove_dir_all(&temp.path).unwrap();
        let wait = desktop.autosave().expect("the write waits for the gap");
        std::thread::sleep(wait);
        assert_eq!(desktop.autosave(), Some(super::AUTOSAVE_GAP));
        assert!(desktop.unsaved());
    }

    #[test]
    fn import_stores_a_still_and_a_sound_without_a_timeline_clip() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);
        assert!(temp.path.join("Resources").join("pattern.png").is_file());
        assert!(
            desktop.draft().unwrap().materials.videos[0]
                .path
                .starts_with("Resources/")
        );
        assert!(!desktop.draft().unwrap().materials.videos[0].has_audio);

        let sound = temp.path.join("tone.wav");
        write_wav(&sound);
        desktop.import_file(&sound).unwrap();
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);
        assert!(
            desktop.draft().unwrap().materials.audios[0]
                .path
                .ends_with("tone.wav")
        );

        let junk = temp.path.join("notes.txt");
        std::fs::write(&junk, b"hello").unwrap();
        let before = desktop.draft().unwrap().clone();
        let error = desktop.import_file(&junk).unwrap_err();
        assert!(
            error.to_string().contains("not a media container"),
            "{error}"
        );
        assert_eq!(desktop.draft().unwrap(), &before);

        let truncated = temp.path.join("short.png");
        std::fs::write(
            &truncated,
            [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'],
        )
        .unwrap();
        let error = desktop.import_file(&truncated).unwrap_err();
        assert!(error.to_string().contains("still"), "{error}");
        assert_eq!(desktop.draft().unwrap(), &before);
        assert!(!temp.path.join("Resources").join("short.png").exists());
    }

    #[test]
    fn open_edit_undo_redo_and_save_are_logged() {
        crate::test_log::path();
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.add_track(TrackType::Audio).unwrap();
        let missing = cutlass_model::TrackId::new("log-test-missing-track");
        desktop.remove_track(&missing).unwrap_err();
        desktop.undo().unwrap();
        desktop.redo().unwrap();
        desktop.save().unwrap();
        let missing_folder = temp.path.join("log-test-not-a-project");
        desktop.open_folder(&missing_folder).unwrap_err();
        let log = crate::test_log::text();
        let place = temp.path.display().to_string();
        let has = |level: &str, words: &str| {
            log.lines()
                .any(|line| line.contains(&format!(" {level} ")) && line.contains(words))
        };
        assert!(
            has("INFO", &format!("opened project {place} at revision")),
            "{log}"
        );
        assert!(has("INFO", "edit insert_track: revision"), "{log}");
        assert!(
            has("WARN", "edit remove_track refused at revision"),
            "{log}"
        );
        assert!(has("INFO", "undo: revision"), "{log}");
        assert!(has("INFO", "redo: revision"), "{log}");
        assert!(has("INFO", &format!("saved {place} at revision")), "{log}");
        assert!(
            has(
                "ERROR",
                &format!("open project {}: ", missing_folder.display())
            ),
            "{log}"
        );
    }

    #[test]
    fn a_settings_change_logs_its_names_and_not_its_values() {
        let before = Settings::default();
        let mut after = before.clone();
        after.playback.proxies = !after.playback.proxies;
        after.memory = !after.memory;
        after
            .rest
            .insert("secret_key".to_owned(), serde_json::json!("sk-do-not-log"));
        let names = super::changed_settings(&before, &after);
        assert_eq!(names, ["memory", "playback.proxies", "secret_key"]);
        assert!(super::changed_settings(&before, &before).is_empty());
        crate::test_log::path();
        let mut desktop = shell();
        desktop.update_settings(|settings| settings.step_cap += 1);
        let log = crate::test_log::text();
        assert!(log.contains("settings changed: step_cap"), "{log}");
        assert!(!log.contains("sk-do-not-log"), "{log}");
    }

    #[test]
    fn a_preview_error_is_logged_once_until_it_changes_or_clears() {
        crate::test_log::path();
        let mut desktop = shell();
        let failing = ShellError::Eval("preview-log-token one".to_owned());
        for _ in 0..50 {
            desktop.note_preview(Some(&failing));
        }
        desktop.note_preview(Some(&ShellError::Eval("preview-log-token two".to_owned())));
        for _ in 0..50 {
            desktop.note_preview(None);
        }
        let log = crate::test_log::text();
        let count = |words: &str| log.lines().filter(|line| line.contains(words)).count();
        assert_eq!(count("preview-log-token one"), 1, "{log}");
        assert_eq!(
            count("draws again after: preview-log-token two"),
            1,
            "{log}"
        );
        assert_eq!(count("preview-log-token two"), 2, "{log}");
    }

    #[test]
    fn a_combo_logs_its_kinds_and_not_its_words() {
        use cutlass_session::Request;
        let words = Request::RenameTrack {
            track_id: cutlass_model::TrackId::new("t"),
            name: "secret words".to_owned(),
        };
        let insert = Request::InsertTrack {
            track_id: cutlass_model::TrackId::new("u"),
            kind: TrackType::Video,
        };
        assert_eq!(super::request_names(&[]), "(none)");
        assert_eq!(
            super::request_names(&[insert.clone(), words.clone()]),
            "insert_track+rename_track"
        );
        let many = vec![words; 11];
        let names = super::request_names(&many);
        assert!(names.ends_with("+3 more"), "{names}");
        assert!(!names.contains("secret"), "{names}");
    }

    #[test]
    fn a_notice_place_reads_the_same_on_every_platform() {
        assert_eq!(
            super::notice_file("apps/desktop/src/shell.rs"),
            "src/shell.rs"
        );
        assert_eq!(
            super::notice_file(r"apps\desktop\src\shell.rs"),
            "src/shell.rs"
        );
        assert_eq!(super::notice_file("build.rs"), "build.rs");
    }

    #[test]
    fn a_notice_is_logged_with_its_level_and_place() {
        crate::test_log::path();
        let mut desktop = shell();
        desktop.set_notice("notice-info-token");
        desktop.notice_error(&ShellError::NoProject);
        let refusal = ShellError::NoProject.to_string();
        assert_eq!(desktop.notice, refusal);
        let log = crate::test_log::text();
        let info = log
            .lines()
            .find(|line| line.contains("notice-info-token"))
            .unwrap_or_default();
        assert!(info.contains(" INFO "), "{log}");
        assert!(info.contains("notice (src/shell.rs:"), "{log}");
        assert!(
            log.lines().any(|line| line.contains(" WARN ")
                && line.contains("notice (src/shell.rs:")
                && line.contains(&refusal)),
            "{log}"
        );
    }

    #[test]
    fn an_import_failure_is_written_to_the_log() {
        crate::test_log::path();
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let junk = temp.path.join("notes.txt");
        std::fs::write(&junk, b"hello").unwrap();
        let error = desktop.import_file(&junk).unwrap_err();
        let log = crate::test_log::text();
        assert!(log.contains(&error.to_string()), "{log}");
        assert!(log.contains("notes.txt"), "{log}");
    }

    #[test]
    fn a_movie_with_sound_imports_with_its_sound_noted() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let movie = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/containers/mpegts/tests/fixtures/h264_aac.ts");
        desktop.import_file(&movie).unwrap();
        let video = &desktop.draft().unwrap().materials.videos[0];
        assert_eq!(video.kind, cutlass_model::MetaType::Video.as_str());
        assert!(video.has_audio, "the fixture carries AAC beside its H.264");
    }

    #[test]
    fn a_fragmented_movie_imports_when_the_header_duration_is_empty() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/GOOGLE IS BACK! (Gemini 3.8 Flash).mp4");
        if !path.is_file() {
            eprintln!("skipped: the fragmented sample is not in ../local-files");
            return;
        }
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.import_file(&path).unwrap();
        let video = &desktop.draft().unwrap().materials.videos[0];
        assert_eq!(video.width, 854);
        assert_eq!(video.height, 480);
        assert!(
            (1_009_000_000..1_011_000_000).contains(&video.duration.0),
            "{}",
            video.duration.0
        );
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
    }

    #[test]
    fn an_empty_timeline_opens_at_a_third_and_the_first_clip_fits() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.prepare_lane(900.0);
        assert_eq!(desktop.pixel_size(), 300.0 / 10_000_000.0);
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.drop_medium(&id, 0.0, y).unwrap();
        desktop.prepare_lane(900.0);
        let cut = desktop.cut_duration().0 as f64;
        let fitted = desktop.pixel_size();
        assert!((fitted * cut - 675.0).abs() < 1.0e-6, "{}", fitted * cut);
        desktop.drop_medium(&id, 0.0, y).unwrap();
        desktop.prepare_lane(900.0);
        assert_eq!(desktop.pixel_size(), fitted);
    }

    #[test]
    fn a_library_drop_places_the_still_and_one_undo_removes_it() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        let duration = desktop.draft().unwrap().materials.videos[0].duration;
        desktop.pixel_size = 0.001;
        let clear = desktop.preview_bytes().unwrap();
        desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        let lanes = desktop.lanes();
        assert_eq!(lanes.len(), 1);
        assert!(lanes[0].main);
        assert_eq!(lanes[0].clips.len(), 1);
        assert_eq!(lanes[0].clips[0].start, Micros(0));
        assert_eq!(lanes[0].clips[0].duration, duration);
        let segment = &desktop.draft().unwrap().tracks[0].segments[0];
        assert_eq!(segment.source_range, Some(TimeRange::new(0, duration.0)));
        assert_eq!(segment.material_id.as_str(), id);
        assert_eq!(
            desktop.selected().map(|item| item.as_str()),
            Some(segment.id.as_str())
        );
        let placed = desktop.preview_bytes().unwrap();
        assert_ne!(digest(&clear.rgba), digest(&placed.rgba));
        desktop
            .drop_medium(&id, 4_000.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);
        assert_eq!(desktop.lanes()[0].clips.len(), 2);
        // Nothing changed, so the lanes are the ones already built.
        assert!(std::sync::Arc::ptr_eq(&desktop.lanes(), &desktop.lanes()));
        let before = desktop.lanes();
        desktop.undo().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&before, &desktop.lanes()));
        assert_eq!(desktop.lanes()[0].clips.len(), 1);
        desktop.undo().unwrap();
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
        desktop.redo().unwrap();
        assert_eq!(desktop.lanes()[0].clips.len(), 1);
    }

    #[test]
    fn several_files_drop_or_add_end_to_end_in_one_undo_step() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let fixtures =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures");
        desktop.import_file(&fixtures.join("pattern.png")).unwrap();
        desktop.import_file(&fixtures.join("pattern.jpg")).unwrap();
        let sound = temp.path.join("tone.wav");
        write_wav(&sound);
        desktop.import_file(&sound).unwrap();
        let draft = desktop.draft().unwrap();
        let png = draft.materials.videos[0].id.as_str().to_owned();
        let jpg = draft.materials.videos[1].id.as_str().to_owned();
        let tone = draft.materials.audios[0].id.as_str().to_owned();
        let lengths = (
            draft.materials.videos[0].duration,
            draft.materials.videos[1].duration,
        );
        desktop.pixel_size = 0.001;
        // The jpg was grabbed, so it leads; the sound goes under, from the
        // same time.
        let carried = [jpg.clone(), tone.clone(), png.clone()];
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        let landing = desktop.media_landing(&carried, 0.0, y, None).unwrap();
        assert!(
            matches!(landing, crate::shell::LibraryLanding::Row { duration, .. } if duration.0 == lengths.1.0 + lengths.0.0),
            "{landing:?}"
        );
        desktop.drop_media(&carried, 0.0, y, None).unwrap();
        let draft = desktop.draft().unwrap();
        let main = draft.tracks.iter().find(|track| track.is_main()).unwrap();
        let on_main: Vec<_> = main
            .segments
            .iter()
            .map(|clip| (clip.material_id.as_str().to_owned(), clip.target.start.0))
            .collect();
        assert_eq!(on_main, [(jpg.clone(), 0), (png.clone(), lengths.1.0)]);
        let audio = draft
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Audio)
            .expect("a sound row");
        assert_eq!(audio.segments.len(), 1);
        assert_eq!(audio.segments[0].material_id.as_str(), tone);
        assert_eq!(audio.segments[0].target.start, Micros(0));
        assert_eq!(desktop.selection().len(), 3, "the clips made are picked");
        desktop.undo().unwrap();
        assert!(
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .all(|track| track.segments.is_empty()),
            "one undo takes them all"
        );
        // The plus puts them after what is there, each kind on its row.
        desktop.drop_medium(&png, 0.0, y).unwrap();
        desktop.add_media(&[jpg.clone(), png.clone()]).unwrap();
        let draft = desktop.draft().unwrap();
        let main = draft.tracks.iter().find(|track| track.is_main()).unwrap();
        let starts: Vec<_> = main
            .segments
            .iter()
            .map(|clip| clip.target.start.0)
            .collect();
        assert_eq!(starts, [0, lengths.0.0, lengths.0.0 + lengths.1.0]);
        assert_eq!(desktop.selection().len(), 2);
        desktop.undo().unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(
            draft
                .tracks
                .iter()
                .map(|track| track.segments.len())
                .sum::<usize>(),
            1
        );
    }

    #[test]
    fn a_linked_import_points_at_the_file_and_copies_nothing() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.update_settings(|settings| settings.import.link = true);
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let stored = desktop.draft().unwrap().materials.videos[0].path.clone();
        assert_eq!(
            PathBuf::from(&stored),
            picture.canonicalize().unwrap(),
            "the project keeps the file's own path"
        );
        let copies = |path: &Path| {
            std::fs::read_dir(path.join("Resources"))
                .map(|entries| {
                    entries
                        .flatten()
                        .filter(|entry| entry.file_name().to_string_lossy().contains("pattern"))
                        .count()
                })
                .unwrap_or(0)
        };
        assert_eq!(copies(&temp.path), 0, "nothing was copied");
        // It plays from where it is.
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        desktop.pixel_size = 0.001;
        let clear = desktop.preview_bytes().unwrap();
        desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        assert_ne!(
            digest(&clear.rgba),
            digest(&desktop.preview_bytes().unwrap().rgba)
        );
        // Copying again puts the next import in the project.
        desktop.update_settings(|settings| settings.import.link = false);
        desktop.import_file(&picture).unwrap();
        assert_eq!(copies(&temp.path), 1);
    }

    #[test]
    fn an_imported_gif_plays_its_frames_in_turn() {
        use cutlass_encode::{CpuFrame, FrameInput, FrameTime};
        let temp = Temp::new();
        empty_project(&temp.path);
        // Three 1/10 s frames: red, green, blue.
        let mut encoder =
            cutlass_gif::GifEncoder::open(&CodecParams::video(CodecId::Gif, 16, 16)).unwrap();
        let mut packets = Vec::new();
        for (n, color) in [[220_u8, 20, 20], [20, 220, 20], [20, 20, 220]]
            .into_iter()
            .enumerate()
        {
            let bytes = [color[0], color[1], color[2], 255].repeat(16 * 16);
            let time = FrameTime::new(i64::try_from(n).unwrap(), 1, 10).unwrap();
            let frame = CpuFrame::new(16, 16, PixelFormat::Rgba8, bytes, time).unwrap();
            packets.extend(
                cutlass_encode::Encoder::push_frame(&mut encoder, &FrameInput::Cpu(frame)).unwrap(),
            );
        }
        packets.extend(cutlass_encode::Encoder::drain(&mut encoder).unwrap());
        let gif = temp.path.join("lights.gif");
        let file: Vec<u8> = packets.into_iter().flat_map(|packet| packet.data).collect();
        std::fs::write(&gif, file).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.import_file(&gif).unwrap();
        let material = &desktop.draft().unwrap().materials.videos[0];
        assert_eq!(material.kind, "gif");
        let id = material.id.as_str().to_owned();
        desktop.pixel_size = 0.001;
        desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        let mut middles = Vec::new();
        // It plays round again for as long as the clip lasts.
        for time in [50_000, 150_000, 250_000, 350_000, 1_160_000] {
            desktop.seek(Micros(time));
            let picture = desktop.preview_bytes().unwrap();
            let at = ((picture.height / 2) * picture.width + picture.width / 2) as usize * 4;
            middles.push([picture.rgba[at], picture.rgba[at + 1], picture.rgba[at + 2]]);
        }
        let strongest = |rgb: [u8; 3]| (0..3).max_by_key(|channel| rgb[*channel]).unwrap();
        assert_eq!(
            middles
                .iter()
                .map(|rgb| strongest(*rgb))
                .collect::<Vec<_>>(),
            [0, 1, 2, 0, 2],
            "{middles:?}"
        );
    }

    #[test]
    fn an_imported_animated_webp_plays_its_frames_and_loops() {
        let temp = Temp::new();
        empty_project(&temp.path);
        // Six frames: 100, 70, 90, 60, 50, and 40 ms; lossy and lossless,
        // blended and not, disposed and not.
        let webp = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/codecs/webp/tests/fixtures/anim-mux.webp");
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.import_file(&webp).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        desktop.pixel_size = 0.001;
        desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        let mut seen = |time: i64| {
            desktop.seek(Micros(time));
            digest(&desktop.preview_bytes().unwrap().rgba)
        };
        let first = seen(50_000);
        let third = seen(200_000);
        let last = seen(390_000);
        assert_ne!(first, third, "the third frame differs from the first");
        assert_ne!(third, last);
        // One round is 410 ms; 460 ms is the first frame again.
        assert_eq!(seen(460_000), first);
    }

    #[test]
    fn align_puts_the_pictures_edge_on_the_canvas_edge() {
        use cutlass_editor::{NoText, StageAlign, stage_box};
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        desktop.pixel_size = 0.001;
        desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        desktop.set_scale(0.5).unwrap();
        let clip = desktop.selected().cloned().unwrap();
        let (width, height) = cutlass_editor::canvas_size(desktop.draft().unwrap());
        let edges = |desktop: &Shell| {
            let stage = stage_box(desktop.draft().unwrap(), &clip, Micros(0), &NoText).unwrap();
            let corners = stage.corners();
            let xs = corners.map(|corner| corner.0);
            let ys = corners.map(|corner| corner.1);
            (
                xs.iter().copied().fold(f64::INFINITY, f64::min),
                xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                ys.iter().copied().fold(f64::INFINITY, f64::min),
                ys.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            )
        };
        let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
        desktop.align_selected(StageAlign::Left).unwrap();
        assert!(near(edges(&desktop).0, 0.0));
        desktop.align_selected(StageAlign::Bottom).unwrap();
        let (left, _, _, bottom) = edges(&desktop);
        assert!(near(left, 0.0) && near(bottom, height));
        desktop.align_selected(StageAlign::Right).unwrap();
        assert!(near(edges(&desktop).1, width));
        desktop.undo().unwrap();
        assert!(near(edges(&desktop).0, 0.0));
    }

    #[test]
    fn a_drop_on_a_taken_span_opens_an_overlay_above_the_main_lane() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        desktop.pixel_size = 0.001;
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.drop_medium(&id, 0.0, y).unwrap();
        desktop.drop_medium(&id, 0.0, y).unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), 2);
        assert!(draft.tracks[0].is_sub_video());
        assert_eq!(draft.tracks[0].segments.len(), 1);
        assert!(draft.tracks[1].is_main());
        assert_eq!(draft.tracks[1].segments.len(), 1);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);
        assert_eq!(desktop.lanes()[0].clips.len(), 1);
    }

    #[test]
    fn the_magnet_packs_the_main_lane_and_a_lock_refuses_the_switch() {
        let mut bare = shell();
        assert_eq!(
            bare.toggle_magnet().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(500_000, 100_000)));
        draft.tracks[0]
            .segments
            .push(Segment::new("b", "media", TimeRange::new(800_000, 100_000)));
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound.segments.push(Segment::new(
            "tone",
            "tone",
            TimeRange::new(400_000, 100_000),
        ));
        draft.tracks.push(sound);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.magnet_enabled());
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(500_000)
        );

        desktop.toggle_magnet().unwrap();
        assert!(!desktop.magnet_enabled());
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(500_000)
        );

        desktop.toggle_magnet().unwrap();
        assert!(desktop.magnet_enabled());
        let packed = desktop.draft().unwrap();
        assert_eq!(packed.tracks[0].segments[0].id, SegmentId::new("a"));
        assert_eq!(
            packed.tracks[0].segments[0].target,
            TimeRange::new(0, 100_000)
        );
        assert_eq!(
            packed.tracks[0].segments[1].target,
            TimeRange::new(100_000, 100_000)
        );
        assert_eq!(packed.tracks[1].segments[0].target.start, Micros(400_000));
        desktop.undo().unwrap();
        assert!(!desktop.magnet_enabled());
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(500_000)
        );
        desktop.redo().unwrap();
        assert!(desktop.magnet_enabled());

        let track_id = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track_id, TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop.toggle_magnet().unwrap_err();
        assert_eq!(locked.to_string(), "the main track is locked");
        assert!(desktop.magnet_enabled());
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(0)
        );
    }

    #[test]
    fn each_open_of_a_project_counts_its_revisions_from_a_start_of_its_own() {
        let root = Temp::new();
        let path = Shell::create_project(&root.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&path).unwrap();
        let first = desktop.revision().unwrap();
        assert!(first >= super::OPENING_FLOOR, "{first}");
        desktop.set_project_name("one edit").unwrap();
        let edited = desktop.revision().unwrap();
        assert_eq!(edited, first + 1);
        // Open again: what was read before the close is not a revision of
        // this open, at the start or after as many edits.
        desktop.close_project().unwrap();
        desktop.open_folder(&path).unwrap();
        let second = desktop.revision().unwrap();
        assert!(second >= super::OPENING_FLOOR, "{second}");
        assert_ne!(second, first);
        // A write that names the old revision is refused and changes nothing.
        let stale = desktop.run_agent_tool(
            &cutlass_agent::ToolCall {
                id: "stale".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: serde_json::json!({
                    "expected_revision": first,
                    "requests": [{ "op": "set_project_name", "name": "unseen" }],
                })
                .to_string(),
            },
            &[],
        );
        assert!(stale.outcome.is_error, "{}", stale.outcome.content);
        assert!(
            stale.outcome.content.contains("does not match"),
            "{}",
            stale.outcome.content
        );
        assert_eq!(desktop.draft().unwrap().name, "one edit");
        assert_eq!(desktop.revision(), Some(second));
        // Many opens, and no two starts in a row the same.
        let mut last = super::opening_revision();
        for _ in 0..1_000 {
            let next = super::opening_revision();
            assert_ne!(next, last);
            assert!(
                (super::OPENING_FLOOR..super::OPENING_FLOOR + super::OPENING_SPAN).contains(&next)
            );
            last = next;
        }
    }

    #[test]
    fn a_project_made_where_another_was_calls_itself_something_else() {
        let root = Temp::new();
        let mut desktop = shell();
        assert_eq!(desktop.assistant_chat_project(), "");
        let first = Shell::create_project(&root.path).unwrap();
        desktop.open_folder(&first).unwrap();
        let before = desktop.assistant_chat_project();
        assert!(!before.is_empty());
        // Open again: it is the same project.
        desktop.close_project().unwrap();
        desktop.open_folder(&first).unwrap();
        assert_eq!(desktop.assistant_chat_project(), before);
        // Delete it and make a new one: the same folder, the same id.
        desktop.close_project().unwrap();
        std::fs::remove_dir_all(&first).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let second = Shell::create_project(&root.path).unwrap();
        assert_eq!(second, first);
        desktop.open_folder(&second).unwrap();
        assert_ne!(desktop.assistant_chat_project(), before);
    }

    #[test]
    fn a_file_is_put_in_place_only_where_no_file_is() {
        let temp = Temp::new();
        std::fs::create_dir_all(&temp.path).unwrap();
        let place = temp.path.join("cut.mp4");
        let staged = super::staged_path(&place).unwrap();
        // Beside its place, under a name that keeps the ending.
        assert_eq!(staged.parent(), place.parent());
        assert_eq!(staged.extension(), place.extension());
        assert_ne!(staged, place);
        // A free place takes the file, and the staged one is gone.
        std::fs::write(&staged, b"new").unwrap();
        super::place_new(&staged, &place).unwrap();
        assert_eq!(std::fs::read(&place).unwrap(), b"new");
        assert!(!staged.exists());
        // A place that was taken meanwhile keeps what is there.
        std::fs::write(&place, b"someone else's").unwrap();
        std::fs::write(&staged, b"newer").unwrap();
        let error = super::place_new(&staged, &place).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(error.to_string().contains("was left as it is"), "{error}");
        assert_eq!(std::fs::read(&place).unwrap(), b"someone else's");
    }

    #[test]
    fn a_new_project_starts_with_linkage_on_and_keeps_the_switch() {
        let root = Temp::new();
        let path = Shell::create_project(&root.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&path).unwrap();
        assert!(desktop.linkage_enabled());
        desktop.toggle_linkage().unwrap();
        assert!(!desktop.linkage_enabled());
        desktop.close_project().unwrap();
        desktop.open_folder(&path).unwrap();
        assert!(!desktop.linkage_enabled());
        let saved = Folder::read(&path).unwrap();
        assert_eq!(
            saved.biz_config.unwrap()["timeline_settings"][saved.draft.id.as_str()]["linkage_enabled"],
            false
        );
    }

    #[test]
    fn linkage_kinds_are_kept_with_the_project() {
        let root = Temp::new();
        let path = Shell::create_project(&root.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&path).unwrap();
        assert_eq!(
            desktop.linkage_kinds(),
            Some(cutlass_model::KindSwitches::ALL)
        );
        let mut kinds = cutlass_model::KindSwitches::ALL;
        kinds.audio = false;
        desktop.set_linkage_kinds(kinds).unwrap();
        desktop.close_project().unwrap();
        desktop.open_folder(&path).unwrap();
        assert_eq!(desktop.linkage_kinds(), Some(kinds));
        assert!(desktop.linkage_enabled());
        assert!(matches!(
            shell().set_linkage_kinds(kinds),
            Err(ShellError::NoProject)
        ));
    }

    #[test]
    fn a_clip_on_one_main_clip_follows_it() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(!desktop.linkage_enabled());
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        desktop.pixel_size = 0.001;
        desktop.toggle_linkage().unwrap();
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.drop_medium(&id, 0.0, y).unwrap();
        assert!(desktop.draft().unwrap().relationships.is_empty());
        desktop.drop_medium(&id, 0.0, y).unwrap();
        let draft = desktop.draft().unwrap();
        let owner = draft.tracks[1].segments[0].id.as_str().to_owned();
        let dependent = draft.tracks[0].segments[0].id.as_str().to_owned();
        let duration = draft.tracks[1].segments[0].target.duration.0;
        let pairs: Vec<_> = draft
            .relationships
            .iter()
            .filter(|item| item.kind == "linkage")
            .flat_map(|item| item.id_to_id.iter())
            .map(|pair| {
                (
                    pair.owner.as_str().to_owned(),
                    pair.dependent.as_str().to_owned(),
                )
            })
            .collect();
        assert_eq!(pairs, [(owner.clone(), dependent.clone())]);
        desktop
            .trim_edge(
                SegmentId::new(owner.clone()),
                TrimEdge::End,
                lane_time(&desktop, duration as f64 / 2.0),
            )
            .unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .target
                .duration
                .0,
            duration / 2
        );
        desktop.undo().unwrap();
        desktop
            .drag_segment(
                SegmentId::new(owner.clone()),
                lane_time(&desktop, 500_000.0),
                crate::tokens::LANE_HEIGHT + y,
            )
            .unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks[1].segments[0].target.start, Micros(500_000));
        assert_eq!(draft.tracks[0].segments[0].target.start, Micros(500_000));
        desktop.undo().unwrap();
        desktop.toggle_linkage().unwrap();
        desktop
            .drag_segment(
                SegmentId::new(owner.clone()),
                lane_time(&desktop, 500_000.0),
                crate::tokens::LANE_HEIGHT + y,
            )
            .unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks[1].segments[0].target.start, Micros(500_000));
        assert_eq!(draft.tracks[0].segments[0].target.start, Micros(0));
        assert_eq!(
            draft.relationships[0].id_to_id[0].dependent.as_str(),
            dependent
        );
        desktop.toggle_linkage().unwrap();
        desktop.undo().unwrap();
        desktop.select(Some(SegmentId::new(owner)));
        desktop.remove_selected().unwrap();
        assert!(
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .all(|track| track.segments.is_empty())
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 1);
        assert_eq!(desktop.draft().unwrap().tracks[1].segments.len(), 1);
    }

    #[test]
    fn a_clip_on_two_main_clips_is_not_linked() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        let mut video = MaterialVideo::new("wide");
        video.duration = Micros(10_000_000);
        draft.materials.videos.push(video);
        draft.tracks[0]
            .segments
            .push(Segment::new("first", "wide", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "second",
            "wide",
            TimeRange::new(3_000_000, 500_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.toggle_linkage().unwrap();
        desktop
            .drop_medium("wide", 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        assert!(desktop.draft().unwrap().relationships.is_empty());
        assert_eq!(desktop.draft().unwrap().tracks.len(), 2);
    }

    #[test]
    fn a_marker_lands_on_the_ruler_or_on_a_clip() {
        let mut bare = shell();
        assert!(bare.mark_playhead().is_err());

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.tracks[0]
            .segments
            .push(Segment::new("clip", "media", TimeRange::new(0, 2_000_000)));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        // Nothing picked: the mark lands on the ruler at the playhead.
        desktop.seek(Micros(1_500_000));
        desktop.mark_playhead().unwrap();
        assert!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .extra_material_refs
                .is_empty()
        );
        let ruler = desktop.markers();
        assert_eq!(ruler.len(), 1);
        assert!(ruler[0].segment_id.is_none());
        assert_eq!(ruler[0].time, Micros(1_500_000));
        assert_eq!(ruler[0].color, super::MARKER_COLOR);
        desktop.undo().unwrap();
        assert!(desktop.markers().is_empty());
        desktop.redo().unwrap();

        // The picked clip under the playhead takes the mark.
        let id = SegmentId::new("clip");
        desktop.select(Some(id.clone()));
        desktop.seek(Micros(400_000));
        desktop.mark_playhead().unwrap();
        let clip_mark = desktop
            .markers()
            .into_iter()
            .find(|mark| mark.segment_id.is_some())
            .expect("clip mark");
        assert_eq!(clip_mark.stored_start, 400_000);
        assert_eq!(clip_mark.time, Micros(400_000));
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target,
            TimeRange::new(0, 2_000_000)
        );
        let again = desktop.mark_playhead().unwrap_err();
        assert_eq!(again.to_string(), "a marker is already there");

        let track_id = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track_id.clone(), TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop
            .mark_at(Some(id.clone()), Micros(800_000))
            .unwrap_err();
        assert_eq!(locked.to_string(), "the track is locked");
        desktop
            .toggle_attribute(track_id, TrackAttribute::LOCK)
            .unwrap();

        desktop.select_marker(Some(id.clone()), 400_000);
        desktop.delete_target().unwrap();
        assert!(
            desktop
                .markers()
                .iter()
                .all(|mark| mark.segment_id.is_none())
        );
        desktop.mark_at(Some(id.clone()), Micros(400_000)).unwrap();
        assert!(
            desktop
                .mark_at(Some(id.clone()), Micros(3_000_000))
                .is_err(),
            "a clip mark must fall on the clip"
        );
        desktop
            .drag_segment(id.clone(), lane_time(&desktop, 1_000_000.0), y)
            .unwrap();
        let moved = desktop
            .markers()
            .into_iter()
            .find(|mark| mark.segment_id.is_some())
            .expect("moved mark");
        let start = desktop.draft().unwrap().tracks[0].segments[0]
            .target
            .start
            .0;
        assert_eq!(moved.stored_start, 400_000);
        assert_eq!(moved.time.0, start + 400_000);
        assert!(start > 0, "the clip did not move");

        desktop.seek(Micros(start.saturating_add(2_000_000)));
        desktop.select(Some(id));
        desktop.copy_selected().unwrap();
        desktop.paste().unwrap();
        let clips: Vec<_> = desktop
            .markers()
            .into_iter()
            .filter(|mark| mark.segment_id.is_some())
            .collect();
        assert_eq!(clips.len(), 2);
        assert_eq!(clips[0].stored_start, 400_000);
        assert_eq!(clips[1].stored_start, 400_000);
        assert_ne!(clips[0].segment_id, clips[1].segment_id);
        assert_ne!(clips[0].time, clips[1].time);
    }

    #[test]
    fn a_beat_lands_on_an_audio_clip() {
        let mut bare = shell();
        bare.toggle_beat();
        assert!(!bare.beating());

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.materials.videos.push(MaterialVideo::new("media"));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "media",
            TimeRange::new(0, 2_000_000),
        ));
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 2_000_000)));
        draft.tracks.push(sound);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        desktop.toggle_beat();
        assert!(desktop.beating());
        desktop.toggle_blade();
        assert!(desktop.blade());
        assert!(!desktop.beating());
        desktop.clear_blade();
        desktop.toggle_beat();

        let picture = crate::tokens::LANE_HEIGHT / 2.0;
        let audio = crate::tokens::LANE_HEIGHT * 1.5;
        let refused = desktop
            .drop_beat(
                SegmentId::new("picture"),
                lane_time(&desktop, 400_000.0),
                picture,
            )
            .unwrap_err();
        assert_eq!(refused.to_string(), "a beat belongs on audio");
        assert!(desktop.beats().is_empty());

        let tone = SegmentId::new("tone");
        desktop
            .drop_beat(tone.clone(), lane_time(&desktop, 400_000.0), audio)
            .unwrap();
        let beats = desktop.beats();
        assert_eq!(beats.len(), 1);
        assert_eq!(beats[0].segment_id, tone);
        assert_eq!(beats[0].source, 400_000);
        assert_eq!(beats[0].time, Micros(400_000));
        desktop.undo().unwrap();
        assert!(desktop.beats().is_empty());
        desktop.redo().unwrap();
        let again = desktop
            .drop_beat(tone.clone(), lane_time(&desktop, 400_000.0), audio)
            .unwrap_err();
        assert_eq!(again.to_string(), "a beat is already there");

        let track_id = desktop.draft().unwrap().tracks[1].id.clone();
        desktop
            .toggle_attribute(track_id.clone(), TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop
            .drop_beat(tone.clone(), lane_time(&desktop, 800_000.0), audio)
            .unwrap_err();
        assert_eq!(locked.to_string(), "the track is locked");
        desktop
            .toggle_attribute(track_id, TrackAttribute::LOCK)
            .unwrap();

        desktop.select_beat(tone.clone(), 400_000);
        desktop.delete_target().unwrap();
        assert!(desktop.beats().is_empty());
        desktop
            .drop_beat(tone.clone(), lane_time(&desktop, 400_000.0), audio)
            .unwrap();
        desktop
            .drag_segment(tone.clone(), lane_time(&desktop, 1_000_000.0), audio)
            .unwrap();
        let moved = desktop.beats();
        assert_eq!(moved.len(), 1);
        let start = desktop.draft().unwrap().tracks[1].segments[0]
            .target
            .start
            .0;
        assert_eq!(moved[0].source, 400_000);
        assert_eq!(moved[0].time.0, start + 400_000);
        assert!(start > 0, "the clip did not move");

        desktop.seek(Micros(start.saturating_add(2_000_000)));
        desktop.select(Some(tone));
        desktop.copy_selected().unwrap();
        desktop.paste().unwrap();
        let copied = desktop.beats();
        assert_eq!(copied.len(), 2);
        assert_eq!(copied[0].source, 400_000);
        assert_eq!(copied[1].source, 400_000);
        assert_ne!(copied[0].segment_id, copied[1].segment_id);
        assert_ne!(copied[0].time, copied[1].time);
    }

    fn touching_cut(dir: &Path) {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.tracks[0]
            .segments
            .push(Segment::new("left", "media", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "right",
            "media",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        Folder::new(draft).save(dir).unwrap();
    }

    #[test]
    fn an_effect_dropped_on_a_clip_runs_over_it_alone_and_one_at_the_playhead_over_all() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let card = cutlass_editor::effect_cards()[0].id.clone();
        let main_row = crate::tokens::LANE_HEIGHT / 2.0;
        desktop
            .drop_effect(&card, lane_time(&desktop, 1_500_000.0), main_row)
            .unwrap();
        let effects = |desktop: &Shell| -> Vec<Segment> {
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .filter(|track| track.kind == TrackType::Effect)
                .flat_map(|track| track.segments.clone())
                .collect()
        };
        let bound = effects(&desktop);
        assert_eq!(bound.len(), 1);
        assert_eq!(bound[0].target, TimeRange::new(1_000_000, 1_000_000));
        assert_eq!(bound[0].bound_clip(), Some(SegmentId::new("right")));
        assert_eq!(desktop.selected(), Some(&bound[0].id));

        desktop.seek(Micros(0));
        desktop.add_effect(&card).unwrap();
        let all = effects(&desktop);
        assert_eq!(all.len(), 2);
        let free = all
            .iter()
            .find(|segment| segment.id != bound[0].id)
            .unwrap();
        assert_eq!(free.bound_clip(), None);
        assert_eq!(
            free.target,
            TimeRange::new(0, cutlass_editor::EFFECT_LENGTH.0)
        );
        desktop.undo().unwrap();
        assert_eq!(effects(&desktop).len(), 1);
        assert!(desktop.add_effect("effect:recipe/none").is_err());
    }

    #[test]
    fn a_job_that_lands_draws_the_preview_again() {
        let instance = eframe::wgpu::Instance::new(
            eframe::wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let temp = Temp::new();
        Folder::new(Draft::empty("draft")).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.attach_gpu(&state);
        desktop.add_shape("shape:Rectangle").unwrap();
        desktop.preview_texture().unwrap().expect("a frame");
        assert!(desktop.gpu.as_ref().unwrap().holds_a_frame());
        // A matte, depth map or the like landed: the same key is stale.
        desktop.redraw_preview();
        assert!(!desktop.gpu.as_ref().unwrap().holds_a_frame());
        desktop.preview_texture().unwrap().expect("drawn again");
        assert!(desktop.gpu.as_ref().unwrap().holds_a_frame());
    }

    #[test]
    fn a_body_effect_follows_the_selected_clip_else_the_one_under_the_playhead_else_its_own_row() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let card = format!("{}recipe/neon-outline", cutlass_editor::EFFECT_CARD_PREFIX);
        assert!(crate::shell::is_body_card(&card));
        assert!(!crate::shell::is_body_card(
            &cutlass_editor::effect_cards()[0].id
        ));
        let bound_to = |desktop: &Shell| {
            let draft = desktop.draft().unwrap();
            let id = desktop.selected().unwrap();
            let segment = draft
                .tracks
                .iter()
                .filter(|track| track.kind == TrackType::Effect)
                .flat_map(|track| &track.segments)
                .find(|segment| &segment.id == id)
                .unwrap();
            (segment.bound_clip(), segment.target.clone())
        };
        desktop.select(None);
        desktop.seek(Micros(1_500_000));
        desktop.add_effect(&card).unwrap();
        assert_eq!(
            bound_to(&desktop),
            (
                Some(SegmentId::new("right")),
                TimeRange::new(1_000_000, 1_000_000)
            )
        );
        // A picked clip wins over the playhead.
        desktop.select(Some(SegmentId::new("left")));
        desktop.add_effect(&card).unwrap();
        assert_eq!(bound_to(&desktop).0, Some(SegmentId::new("left")));
        // Dropped off every clip, it goes where it landed, on a row of
        // its own, and lights whoever is under it.
        desktop.select(None);
        let main_row = crate::tokens::LANE_HEIGHT / 2.0;
        desktop
            .drop_effect(&card, lane_time(&desktop, 3_000_000.0), main_row)
            .unwrap();
        assert_eq!(bound_to(&desktop).0, None);
        // With nothing picked and nothing under the playhead, the same.
        desktop.select(None);
        desktop.seek(Micros(9_000_000));
        let playhead = desktop.playhead;
        desktop.add_effect(&card).unwrap();
        let (bound, span) = bound_to(&desktop);
        assert_eq!((bound, span.start), (None, playhead));
    }

    #[test]
    fn an_effect_dropped_on_a_clip_is_drawn_on_that_clip_and_not_on_a_row() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let card = cutlass_editor::effect_cards()[0].id.clone();
        let rows_before = desktop.lanes().len();
        let main_row = crate::tokens::LANE_HEIGHT / 2.0;
        desktop
            .drop_effect(&card, lane_time(&desktop, 1_500_000.0), main_row)
            .unwrap();
        let effect = desktop.selected().cloned().unwrap();
        let lanes = desktop.lanes();
        assert_eq!(lanes.len(), rows_before, "no row opens for it");
        assert!(lanes.iter().all(|lane| lane.kind != TrackType::Effect));
        let on = |id: &str| -> Vec<SegmentId> {
            lanes
                .iter()
                .flat_map(|lane| &lane.clips)
                .find(|clip| clip.id.as_str() == id)
                .map(|clip| clip.effects.iter().map(|e| e.segment_id.clone()).collect())
                .unwrap()
        };
        assert_eq!(on("right"), vec![effect.clone()]);
        assert!(on("left").is_empty());
        // A second drop on the same clip rides on it too, on the same
        // hidden row, and the clip lists both.
        desktop
            .drop_effect(&card, lane_time(&desktop, 1_200_000.0), main_row)
            .unwrap();
        let lanes = desktop.lanes();
        assert_eq!(lanes.len(), rows_before);
        let listed: usize = lanes
            .iter()
            .flat_map(|lane| &lane.clips)
            .map(|clip| clip.effects.len())
            .sum();
        assert_eq!(listed, 2);
        // One added at the playhead runs over every picture and has a row.
        desktop.seek(Micros(0));
        desktop.add_effect(&card).unwrap();
        let lanes = desktop.lanes();
        assert_eq!(lanes.len(), rows_before + 1);
        let row = lanes
            .iter()
            .find(|lane| lane.kind == TrackType::Effect)
            .unwrap();
        assert_eq!(row.clips.len(), 1);
        assert!(row.clips.iter().all(|clip| clip.id != effect));
    }

    #[test]
    fn a_clips_effects_save_as_one_preset_of_your_own_that_drops_like_any_effect() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let folder = temp.path.join("Presets").join("Effects");
        let mut desktop = shell();
        desktop.keep_effects_folder(folder.clone());
        desktop.open_folder(&temp.path).unwrap();
        let right = SegmentId::new("right");
        let span = (Micros(1_000_000), Micros(1_000_000));
        let card = |id: &str| format!("{}recipe/{id}", cutlass_editor::EFFECT_CARD_PREFIX);
        // Nothing picked, or a picture, is no effect to keep.
        desktop.select(Some(right.clone()));
        assert!(!desktop.can_save_effect_preset());
        for id in ["fractal-clouds", "flow-warp"] {
            desktop
                .effect_onto(&card(id), right.clone(), span.0, span.1)
                .unwrap();
        }
        // The last one added is picked.
        assert!(desktop.can_save_effect_preset());
        assert_eq!(desktop.effect_preset_size(), 2);
        desktop.save_effect_preset("Cloud Flow Test").unwrap();
        let saved: Vec<_> = std::fs::read_dir(&folder)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(saved.len(), 1, "{saved:?}");
        assert!(saved[0].starts_with("my-cloud-flow-test-"), "{saved:?}");
        let mine = cutlass_editor::effect_cards()
            .into_iter()
            .find(|card| card.name == "Cloud Flow Test")
            .expect("on the shelf");
        assert_eq!(mine.category, cutlass_effects::MINE_CATEGORY);

        // It drops on a clip like any effect, and the project carries it.
        desktop
            .effect_onto(
                &mine.id,
                SegmentId::new("left"),
                Micros(0),
                Micros(1_000_000),
            )
            .unwrap();
        let draft = desktop.draft().unwrap();
        let carried = draft
            .materials
            .video_effects
            .iter()
            .find(|effect| effect.effect_id == mine.effect_id)
            .expect("placed");
        assert!(carried.cutlass_recipe.is_some());

        // Deleted, it leaves the shelf and the folder; the clip still has it.
        desktop.delete_effect_preset(&mine.id).unwrap();
        assert!(
            cutlass_editor::effect_cards()
                .iter()
                .all(|card| card.id != mine.id)
        );
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0);
        assert!(cutlass_effects::recipe(&mine.effect_id).is_some());
        assert!(desktop.delete_effect_preset(&card("shake")).is_err());
    }

    #[test]
    fn a_clip_lists_its_own_effects_and_picks_one_to_edit() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let cards = cutlass_editor::effect_cards();
        let right = SegmentId::new("right");
        let span = (Micros(1_000_000), Micros(1_000_000));
        desktop.select(Some(right.clone()));
        assert!(desktop.clip_effects().is_empty());

        for card in &cards[..2] {
            desktop
                .effect_onto(&card.id, right.clone(), span.0, span.1)
                .unwrap();
        }
        // One over every picture is not the clip's own.
        desktop.seek(Micros(0));
        desktop.add_effect(&cards[2].id).unwrap();

        // The other clip has none, and neither do two clips together.
        desktop.select(Some(SegmentId::new("left")));
        assert!(desktop.clip_effects().is_empty());
        desktop.toggle_selected(right.clone());
        assert!(desktop.clip_effects().is_empty());

        desktop.select(Some(right.clone()));
        let effects = desktop.clip_effects();
        let mut names: Vec<&str> = effects.iter().map(|effect| effect.name.as_str()).collect();
        names.sort_unstable();
        let mut wanted = [cards[0].name.as_str(), cards[1].name.as_str()];
        wanted.sort_unstable();
        assert_eq!(names, wanted);

        // An effect that is not this clip's is refused and the clip stays
        // picked.
        let refused = desktop
            .edit_clip_effect(&SegmentId::new("left"))
            .unwrap_err();
        assert_eq!(
            refused.to_string(),
            "that effect is not on the selected clip"
        );
        assert_eq!(desktop.selected(), Some(&right));

        // Picking one selects its clip on the effect row, so the inspector
        // reads its name and settings.
        let revision = desktop.draft().unwrap().clone();
        desktop.edit_clip_effect(&effects[1].segment_id).unwrap();
        assert_eq!(desktop.selected(), Some(&effects[1].segment_id));
        assert_eq!(
            desktop.effect_name().as_deref(),
            Some(effects[1].name.as_str())
        );
        assert_eq!(desktop.selected_track_kind(), Some(TrackType::Effect));
        assert_eq!(desktop.draft().unwrap(), &revision, "nothing was edited");
        // The effect clip is not a picture clip, so it has none of its own.
        assert!(desktop.clip_effects().is_empty());
    }

    #[test]
    fn a_and_b_pick_the_select_and_split_tools() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(!desktop.blade());
        desktop.run_shortcut("b").unwrap();
        assert!(desktop.blade());
        desktop.run_shortcut("b").unwrap();
        assert!(desktop.blade(), "B again keeps the blade");
        desktop.run_shortcut("a").unwrap();
        assert!(!desktop.blade());
    }

    #[test]
    fn v_deactivates_the_picked_clip_dims_it_and_undo_restores_it() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("right")));
        let active = |desktop: &Shell| {
            desktop
                .lanes()
                .iter()
                .flat_map(|lane| lane.clips.iter())
                .find(|clip| clip.id.as_str() == "right")
                .map(|clip| clip.active)
        };
        assert_eq!(active(&desktop), Some(true));
        desktop.run_shortcut("v").unwrap();
        assert_eq!(active(&desktop), Some(false));
        assert!(desktop.selection_inactive());
        desktop.run_shortcut("v").unwrap();
        assert_eq!(active(&desktop), Some(true));
        desktop.undo().unwrap();
        assert_eq!(active(&desktop), Some(false));
        desktop.undo().unwrap();
        assert_eq!(active(&desktop), Some(true));

        desktop.mark_clip_in().unwrap();
        desktop.mark_clip_out().unwrap();
        assert_eq!(desktop.marks().mark_in, Some(Micros(1_000_000)));
        assert_eq!(desktop.marks().mark_out, Some(Micros(2_000_000)));
        // Two clips picked: the range runs from the first's start to the
        // last's end.
        desktop.toggle_selected(SegmentId::new("left"));
        desktop.mark_clip_in().unwrap();
        desktop.mark_clip_out().unwrap();
        assert_eq!(desktop.marks().mark_in, Some(Micros(0)));
        assert_eq!(desktop.marks().mark_out, Some(Micros(2_000_000)));
        desktop.select(None);
        assert!(desktop.toggle_active().is_err());
    }

    /// An 8 by 8 GIF of a red frame then a blue one, a tenth of a second
    /// each.
    fn red_blue_gif() -> Vec<u8> {
        use cutlass_encode::{
            CodecId, CodecParams, CpuFrame, Encoder, FrameInput, FrameTime, PixelFormat,
        };
        let frame = |color: [u8; 3], pts: i64| {
            let bytes: Vec<u8> = (0..64)
                .flat_map(|_| [color[0], color[1], color[2], 255])
                .collect();
            let time = FrameTime::new(pts, 1, 10).unwrap();
            FrameInput::Cpu(CpuFrame::new(8, 8, PixelFormat::Rgba8, bytes, time).unwrap())
        };
        let mut encoder =
            cutlass_gif::GifEncoder::open(&CodecParams::video(CodecId::Gif, 8, 8)).unwrap();
        let mut packets = encoder.push_frame(&frame([220, 20, 20], 0)).unwrap();
        packets.extend(encoder.push_frame(&frame([20, 20, 220], 1)).unwrap());
        packets.extend(encoder.drain().unwrap());
        packets
            .iter()
            .flat_map(|packet| packet.data.clone())
            .collect()
    }

    #[test]
    fn your_own_sticker_is_imported_once_for_every_project_and_plays() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 64;
        draft.canvas_config.height = 64;
        let project = temp.path.join("Project");
        Folder::new(draft).save(&project).unwrap();
        let folder = temp.path.join("Stickers");
        let gif = temp.path.join("Wave.gif");
        std::fs::write(&gif, red_blue_gif()).unwrap();
        let broken = temp.path.join("broken.png");
        std::fs::write(&broken, b"no picture").unwrap();

        let mut desktop = shell();
        desktop.keep_stickers_folder(folder.clone());
        assert!(desktop.own_stickers().is_empty());
        // A file that does not read is passed over and named.
        desktop
            .import_own_stickers(&[gif.clone(), broken.clone()])
            .unwrap();
        assert_eq!(
            desktop.notice(),
            "broken.png was not added: the sticker is not a PNG"
        );
        assert!(desktop.import_own_stickers(&[broken]).is_err());
        let names: Vec<&str> = desktop
            .own_stickers()
            .iter()
            .map(|sticker| sticker.name.as_str())
            .collect();
        assert_eq!(names, ["Wave"]);
        assert!(folder.join("Wave.gif").is_file());
        let card = super::own_sticker_card(&desktop.own_stickers()[0]);
        assert_eq!(card, "own-sticker:Wave.gif");

        // Another shell, another day: the sticker is still there.
        let mut desktop = shell();
        desktop.keep_stickers_folder(folder.clone());
        assert_eq!(desktop.own_stickers().len(), 1);
        desktop.open_folder(&project).unwrap();
        desktop.pixel_size = 0.001;
        desktop.add_sticker(&card).unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.materials.videos.len(), 1);
        assert_eq!(draft.materials.videos[0].kind, "sticker");
        let stored = draft.materials.videos[0].path.clone();
        assert!(stored.contains("own-sticker-"), "{stored}");
        let picked = desktop.selected().cloned().unwrap();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == picked)
            .unwrap();
        // A fifth of a second, played round fifteen times.
        assert_eq!(segment.target, TimeRange::new(0, 3_000_000));

        let middle = |desktop: &Shell| {
            let picture = desktop.preview_bytes().unwrap();
            let at = ((picture.height / 2) * picture.width + picture.width / 2) as usize * 4;
            [picture.rgba[at], picture.rgba[at + 1], picture.rgba[at + 2]]
        };
        let red = middle(&desktop);
        assert!(red[0] > 150 && red[2] < 100, "{red:?}");
        desktop.seek(Micros(150_000));
        let blue = middle(&desktop);
        assert!(blue[2] > 150 && blue[0] < 100, "{blue:?}");
        desktop.seek(Micros(250_000));
        let again = middle(&desktop);
        assert!(
            again[0] > 150 && again[2] < 100,
            "it plays round: {again:?}"
        );

        // Deleted from Yours, the project keeps its copy.
        desktop.delete_own_sticker(&card).unwrap();
        assert!(desktop.own_stickers().is_empty());
        assert!(project.join(&stored).is_file());
        assert!(desktop.add_sticker(&card).is_err());
    }

    #[test]
    fn a_sticker_is_written_once_placed_small_and_undoes_in_one_step() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 64;
        draft.canvas_config.height = 64;
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let rows = |desktop: &Shell| {
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .filter(|track| track.kind == TrackType::Sticker)
                .map(|track| track.segments.len())
                .collect::<Vec<_>>()
        };
        let middle = |desktop: &Shell| {
            let picture = desktop.preview_bytes().unwrap();
            let at = ((picture.height / 2) * picture.width + picture.width / 2) as usize * 4;
            [picture.rgba[at], picture.rgba[at + 1], picture.rgba[at + 2]]
        };
        let clear = middle(&desktop);

        desktop.add_sticker("sticker:heart").unwrap();
        assert_eq!(rows(&desktop), [1]);
        assert!(temp.path.join("Resources/sticker-heart.png").is_file());
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.materials.videos[0].kind, "sticker");
        let picked = desktop.selected().cloned().unwrap();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == picked)
            .unwrap();
        assert_eq!(segment.target, TimeRange::new(0, 3_000_000));
        assert!((segment.clip.scale.x - 0.4).abs() < 1e-9);
        // The heart's red is in the middle of the canvas.
        let red = middle(&desktop);
        assert_ne!(red, clear);
        assert!(red[0] > 200 && red[1] < 120, "{red:?}");

        // A second sticker over the first opens a second row.
        desktop.add_sticker("sticker:star").unwrap();
        assert_eq!(rows(&desktop), [1, 1]);
        // The same sticker again shares its picture.
        desktop.seek(Micros(4_000_000));
        desktop.add_sticker("sticker:heart").unwrap();
        assert_eq!(rows(&desktop), [2, 1]);
        assert_eq!(desktop.draft().unwrap().materials.videos.len(), 2);

        desktop.undo().unwrap();
        assert_eq!(rows(&desktop), [1, 1]);
        desktop.undo().unwrap();
        assert_eq!(rows(&desktop), [1]);
        assert_eq!(desktop.draft().unwrap().materials.videos.len(), 1);

        let sticker_row = crate::tokens::LANE_HEIGHT / 2.0;
        desktop
            .drop_sticker(
                "sticker:bolt",
                lane_time(&desktop, 5_000_000.0),
                sticker_row,
            )
            .unwrap();
        assert_eq!(rows(&desktop), [2], "the drop lands after the heart");
        assert!(desktop.add_sticker("sticker:nope").is_err());
        assert!(
            desktop
                .drop_sticker("title:nope", 0.0, sticker_row)
                .is_err()
        );
    }

    /// A 64 by 64 project, open, with nothing on it.
    fn sticker_project(temp: &Temp) -> Shell {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 64;
        draft.canvas_config.height = 64;
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        desktop
    }

    fn picked_segment(desktop: &Shell) -> Segment {
        let picked = desktop.selected().cloned().unwrap();
        desktop
            .draft()
            .unwrap()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == picked)
            .cloned()
            .unwrap()
    }

    #[test]
    fn a_bundled_picture_sticker_is_written_as_shipped_and_placed() {
        let temp = Temp::new();
        let mut desktop = sticker_project(&temp);
        let clear = digest(&desktop.preview_bytes().unwrap().rgba);
        desktop.add_sticker("sticker:noto-1f525").unwrap();
        let file = temp.path.join("Resources/sticker-noto-1f525.png");
        let shipped = cutlass_stickers::sticker("noto-1f525")
            .unwrap()
            .bytes()
            .unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), shipped);
        let draft = desktop.draft().unwrap();
        let material = &draft.materials.videos[0];
        assert_eq!(material.kind, "sticker");
        assert_eq!((material.width, material.height), (512, 512));
        let segment = picked_segment(&desktop);
        assert_eq!(segment.target, TimeRange::new(0, 3_000_000));
        assert_eq!(
            draft
                .tracks
                .iter()
                .find(|track| track.segments.contains(&segment))
                .unwrap()
                .kind,
            TrackType::Sticker
        );
        let picture = desktop.preview_bytes().unwrap();
        assert_ne!(digest(&picture.rgba), clear);
        // The flame's orange is in the middle of the canvas.
        let at = ((picture.height / 2) * picture.width + picture.width / 2) as usize * 4;
        let middle = &picture.rgba[at..at + 3];
        assert!(middle[0] > 200 && middle[2] < 150, "{middle:?}");
        // Dropped later on, it shares the file and its library item.
        desktop
            .drop_sticker(
                "sticker:noto-1f525",
                lane_time(&desktop, 4_000_000.0),
                crate::tokens::LANE_HEIGHT / 2.0,
            )
            .unwrap();
        assert_eq!(desktop.draft().unwrap().materials.videos.len(), 1);
    }

    #[test]
    fn a_bundled_lottie_sticker_plays_whole_rounds_and_loops() {
        let temp = Temp::new();
        let mut desktop = sticker_project(&temp);
        let sticker = cutlass_stickers::sticker("noto-anim-1f525").unwrap();
        let clear = digest(&desktop.preview_bytes().unwrap().rgba);
        desktop.add_sticker("sticker:noto-anim-1f525").unwrap();
        let file = temp.path.join("Resources/sticker-noto-anim-1f525.json");
        assert_eq!(std::fs::read(&file).unwrap(), sticker.bytes().unwrap());
        let material = desktop.draft().unwrap().materials.videos[0].clone();
        assert_eq!((material.width, material.height), (1024, 1024));
        // One round is 65 frames at 60 a second; two whole rounds fit in
        // three seconds.
        let round = 65.0 / 60.0;
        assert!((sticker.seconds().unwrap() - round).abs() < 1e-9);
        let segment = picked_segment(&desktop);
        let length = (round * 1_000_000.0).round() as i64 * 2;
        assert_eq!(segment.target, TimeRange::new(0, length));
        assert!(material.duration.0 >= length);

        let mut seen = |time: i64| {
            desktop.seek(Micros(time));
            desktop.preview_bytes().unwrap().rgba
        };
        let early = seen(100_000);
        let later = seen(500_000);
        assert_ne!(digest(&early), digest(&later), "the flame moves");
        assert_ne!(digest(&early), clear);
        // A round later it is the same picture again.
        let again = seen(100_000 + (round * 1_000_000.0).round() as i64);
        let off = early
            .iter()
            .zip(&again)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(off <= 2, "{off}");
        // After the clip, nothing.
        assert_eq!(digest(&seen(length + 10_000)), clear);
    }

    #[test]
    fn an_animated_picture_sticker_plays_a_whole_round() {
        let temp = Temp::new();
        let mut desktop = sticker_project(&temp);
        let sticker = cutlass_stickers::sticker("cutlass-anim-fire").unwrap();
        let clear = digest(&desktop.preview_bytes().unwrap().rgba);
        desktop.add_sticker("sticker:cutlass-anim-fire").unwrap();
        let file = temp.path.join("Resources/sticker-cutlass-anim-fire.webp");
        assert_eq!(std::fs::read(&file).unwrap(), sticker.bytes().unwrap());
        let material = desktop.draft().unwrap().materials.videos[0].clone();
        assert_eq!((material.width, material.height), (512, 512));
        // One round is 22 frames of 100 ms; one whole round fits in three
        // seconds.
        let round = 2.2;
        assert!((sticker.seconds().unwrap() - round).abs() < 1e-9);
        let segment = picked_segment(&desktop);
        let length = 2_200_000;
        assert_eq!(segment.target, TimeRange::new(0, length));

        let mut seen = |time: i64| {
            desktop.seek(Micros(time));
            desktop.preview_bytes().unwrap().rgba
        };
        let early = seen(50_000);
        let later = seen(1_050_000);
        assert_ne!(digest(&early), digest(&later), "the flame moves");
        assert_ne!(digest(&early), clear);
        // Its last frame shows to the end of the clip.
        let last = seen(length - 50_000);
        assert_ne!(digest(&last), clear);
        // After the clip, nothing.
        assert_eq!(digest(&seen(length + 10_000)), clear);
    }

    #[test]
    fn a_sticker_lasts_whole_rounds_of_its_animation() {
        use super::{STICKER_LENGTH, sticker_length};
        let fire = cutlass_stickers::sticker("noto-anim-1f525").unwrap();
        assert_eq!(sticker_length(fire), Micros(2_166_666));
        // 2.25 s: one round, the most that fits.
        let hundred = cutlass_stickers::sticker("noto-anim-1f4af").unwrap();
        assert_eq!(sticker_length(hundred), Micros(2_250_000));
        let still = cutlass_stickers::sticker("noto-1f525").unwrap();
        assert_eq!(sticker_length(still), STICKER_LENGTH);
        assert_eq!(
            sticker_length(&cutlass_stickers::STICKERS[0]),
            STICKER_LENGTH
        );
    }

    #[test]
    fn a_sticker_opens_its_panel_and_slides_in_and_pulses() {
        use cutlass_model::AnimType;
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 64;
        draft.canvas_config.height = 64;
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.add_sticker("sticker:heart").unwrap();
        assert_eq!(desktop.panel(), Some(cutlass_editor::Panel::Sticker));
        let middle = |desktop: &mut Shell, time: i64| {
            desktop.seek(Micros(time));
            let picture = desktop.preview_bytes().unwrap();
            let at = ((picture.height / 2) * picture.width + picture.width / 2) as usize * 4;
            [picture.rgba[at], picture.rgba[at + 1], picture.rgba[at + 2]]
        };
        let red = middle(&mut desktop, 0);
        desktop
            .set_animation(
                AnimType::In,
                Some("cutlass-anim-in-slide-left".to_owned()),
                Micros(500_000),
            )
            .unwrap();
        desktop
            .set_animation(
                AnimType::Loop,
                Some("cutlass-anim-loop-pulse".to_owned()),
                Micros(1_000_000),
            )
            .unwrap();
        let animations = desktop.animations().unwrap();
        assert!(animations.enter.is_some() && animations.looped.is_some());
        // At its first frame the heart is still off to the side.
        assert_ne!(middle(&mut desktop, 0), red);
        // Once in, it is back in the middle.
        let landed = middle(&mut desktop, 1_000_000);
        assert!(landed[0] > 200 && landed[1] < 120, "{landed:?}");
    }

    #[test]
    fn a_title_card_lands_at_the_playhead_styled_and_undoes_in_one_step() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        desktop.seek(Micros(500_000));
        let lower = cutlass_editor::title_style("title:default").unwrap();
        desktop.add_title(&lower.card_id()).unwrap();
        desktop.add_title(&lower.card_id()).unwrap();
        let rows = |desktop: &Shell| {
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .filter(|track| track.kind == TrackType::Text)
                .count()
        };
        assert_eq!(rows(&desktop), 2, "the second title overlaps the first");
        let draft = desktop.draft().unwrap();
        let text = &draft.materials.texts[0];
        assert_eq!(text.words().unwrap(), "Default text");
        let picked = desktop.selected().cloned().unwrap();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == picked)
            .unwrap();
        assert_eq!(segment.target.start, Micros(500_000));
        assert_eq!(segment.target.duration, cutlass_editor::TITLE_LENGTH);
        desktop.undo().unwrap();
        assert_eq!(rows(&desktop), 1);
        assert_eq!(desktop.draft().unwrap().materials.texts.len(), 1);

        let end = cutlass_editor::title_style("title:default").unwrap();
        let text_row = crate::tokens::LANE_HEIGHT / 2.0;
        desktop
            .drop_title(&end.card_id(), lane_time(&desktop, 4_000_000.0), text_row)
            .unwrap();
        assert_eq!(rows(&desktop), 1, "the drop lands after the first title");
        assert_eq!(desktop.draft().unwrap().materials.texts.len(), 2);
        assert!(desktop.drop_title("title:nope", 0.0, text_row).is_err());
    }

    #[test]
    fn a_dropped_transition_shows_in_the_preview_with_no_package() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        for (id, color) in [("red", "0xFFFF0000"), ("blue", "0xFF0000FF")] {
            draft.materials.material_colors.push(MaterialColorConfig {
                id: id.into(),
                is_color_clip: true,
                solid_color: color.to_owned(),
                ..MaterialColorConfig::default()
            });
        }
        draft.tracks[0]
            .segments
            .push(Segment::new("left", "red", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "right",
            "blue",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let card = super::transition_offers()
            .iter()
            .find(|offer| offer.id == "dip-white")
            .unwrap()
            .card_id();
        desktop
            .drop_transition(
                &card,
                lane_time(&desktop, 1_000_000.0),
                crate::tokens::LANE_HEIGHT / 2.0,
            )
            .unwrap();
        // The dip runs over the last 0.4s of the red clip: white halfway.
        desktop.seek(Micros(800_000));
        let rgba = desktop.preview_bytes().unwrap().rgba;
        assert_eq!(&rgba[..4], &[255, 255, 255, 255]);
        desktop.seek(Micros(500_000));
        let rgba = desktop.preview_bytes().unwrap().rgba;
        assert_eq!(&rgba[..4], &[255, 0, 0, 255]);
    }

    #[test]
    fn a_transition_lands_on_the_main_cut_and_undo_lifts_it() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        let card = super::transition_offers()[0].card_id();
        assert!(desktop.draft().unwrap().materials.transitions.is_empty());
        let dropped = desktop
            .drop_transition(&card, lane_time(&desktop, 1_000_000.0), y)
            .unwrap();
        assert_eq!(dropped, super::TransitionDrop::Placed);
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), 1);
        assert_eq!(
            draft.tracks[0].segments[0].target,
            TimeRange::new(0, 1_000_000)
        );
        assert_eq!(
            draft.tracks[0].segments[1].target,
            TimeRange::new(1_000_000, 1_000_000)
        );
        assert_eq!(draft.materials.transitions.len(), 1);
        assert_eq!(draft.materials.transitions[0].name, "Dissolve");
        assert_eq!(draft.materials.transitions[0].duration, Micros(500_000));
        assert!(draft.materials.transitions[0].is_overlap);
        assert_eq!(
            draft.tracks[0].segments[0].extra_material_refs,
            vec![draft.materials.transitions[0].id.clone()]
        );
        let error = desktop
            .split_clip(SegmentId::new("left"), Micros(800_000))
            .unwrap_err();
        assert_eq!(error.to_string(), "a transition cannot be split");
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
        desktop.undo().unwrap();
        assert!(desktop.draft().unwrap().materials.transitions.is_empty());
        assert!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .extra_material_refs
                .is_empty()
        );
    }

    /// Three touching clips of two seconds each on the main track.
    fn three_cuts(dir: &Path) {
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        for (id, start) in [("a", 0), ("b", 2_000_000), ("c", 4_000_000)] {
            draft.tracks[0].segments.push(Segment::new(
                id,
                "media",
                TimeRange::new(start, 2_000_000),
            ));
        }
        Folder::new(draft).save(dir).unwrap();
    }

    fn blends(desktop: &Shell) -> Vec<(String, String, i64)> {
        desktop
            .transitions()
            .iter()
            .map(|bar| {
                (
                    bar.segment_id.as_str().to_owned(),
                    bar.name.clone(),
                    bar.duration.0,
                )
            })
            .collect()
    }

    #[test]
    fn a_transition_dropped_on_a_clip_goes_on_the_cut_it_begins_at() {
        let temp = Temp::new();
        three_cuts(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        let card = super::transition_offers()[0].card_id();
        // The middle of the last clip: the cut between b and c.
        desktop
            .drop_transition(&card, lane_time(&desktop, 5_000_000.0), y)
            .unwrap();
        assert_eq!(
            blends(&desktop),
            [("b".to_owned(), "Dissolve".to_owned(), 500_000)]
        );
        // It is picked as it lands.
        assert_eq!(
            desktop.selected_transition().map(|bar| bar.segment_id),
            Some(SegmentId::new("b"))
        );
        assert!(desktop.selection().is_empty());
        // The middle of the first clip, which nothing touches before: the
        // cut it ends at.
        desktop
            .drop_transition(&card, lane_time(&desktop, 1_000_000.0), y)
            .unwrap();
        assert_eq!(blends(&desktop).len(), 2);
        assert_eq!(blends(&desktop)[0].0, "a");
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert!(blends(&desktop).is_empty());
        assert!(desktop.selected_transition().is_none());
    }

    #[test]
    fn a_picked_transition_is_deleted_resized_reset_and_put_on_every_cut() {
        let temp = Temp::new();
        three_cuts(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        let card = super::transition_offers()[0].card_id();
        desktop
            .drop_transition(&card, lane_time(&desktop, 2_000_000.0), y)
            .unwrap();
        let a = SegmentId::new("a");

        // Picking a clip lets go of the transition, and the other way round.
        desktop.select(Some(SegmentId::new("c")));
        assert!(desktop.selected_transition().is_none());
        desktop.select_transition(Some(SegmentId::new("c")));
        assert!(desktop.selected_transition().is_none(), "c has none");
        desktop.select(Some(SegmentId::new("c")));
        desktop.select_transition(Some(a.clone()));
        assert!(desktop.selection().is_empty());
        assert!(desktop.selected_transition().is_some());

        // Its length is held between the shortest and what the clips hold.
        assert_eq!(
            desktop.transition_limits(&a),
            Some((
                Micros(cutlass_editor::TRANSITION_SHORTEST),
                Micros(4_000_000)
            ))
        );
        desktop.set_transition_length(&a, Micros(800_000)).unwrap();
        assert_eq!(blends(&desktop)[0].2, 800_000);
        desktop.set_transition_length(&a, Micros(1)).unwrap();
        assert_eq!(blends(&desktop)[0].2, cutlass_editor::TRANSITION_SHORTEST);
        desktop
            .set_transition_length(&a, Micros(99_000_000))
            .unwrap();
        assert_eq!(blends(&desktop)[0].2, 4_000_000);
        assert!(
            desktop
                .set_transition_length(&SegmentId::new("b"), Micros(500_000))
                .is_err(),
            "b has no transition"
        );

        // An edge dragged to 1.7s leaves 0.3s each side of the 2s cut; a
        // drag held down is one undo step.
        desktop.set_transition_length(&a, Micros(500_000)).unwrap();
        let before = desktop.draft().unwrap().clone();
        desktop.hold_edits(true);
        for time in [1_900_000.0, 1_800_000.0, 1_700_000.0] {
            desktop
                .drag_transition_edge(
                    &a,
                    cutlass_editor::BarEdge::Start,
                    lane_time(&desktop, time),
                )
                .unwrap();
        }
        desktop.hold_edits(false);
        let bar = desktop.selected_transition().unwrap();
        assert_eq!((bar.start, bar.end), (Micros(1_700_000), Micros(2_300_000)));
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);
        desktop.redo().unwrap();

        // Reset puts the shelf's length back.
        assert_eq!(desktop.transition_preset(&a), Some(Micros(500_000)));
        desktop.reset_transition_length(&a).unwrap();
        assert_eq!(blends(&desktop)[0].2, 500_000);

        // Apply to all puts it on the other cut, as one step.
        desktop.apply_transition_to_all(&a).unwrap();
        assert_eq!(desktop.notice(), "Applied to 1 other cut");
        assert_eq!(
            blends(&desktop),
            [
                ("a".to_owned(), "Dissolve".to_owned(), 500_000),
                ("b".to_owned(), "Dissolve".to_owned(), 500_000)
            ]
        );
        desktop.undo().unwrap();
        assert_eq!(blends(&desktop).len(), 1);

        // Delete takes the picked transition and leaves the clips.
        desktop.delete_target().unwrap();
        assert!(blends(&desktop).is_empty());
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 3);
        assert!(desktop.draft().unwrap().materials.transitions.is_empty());
        desktop.undo().unwrap();
        assert_eq!(blends(&desktop).len(), 1);
    }

    #[test]
    fn a_transition_goes_when_its_clips_are_pulled_apart() {
        let temp = Temp::new();
        three_cuts(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        let card = super::transition_offers()[0].card_id();
        desktop
            .drop_transition(&card, lane_time(&desktop, 4_000_000.0), y)
            .unwrap();
        assert_eq!(blends(&desktop)[0].0, "b");
        // The last clip dragged a second later leaves a gap after b.
        desktop
            .drag_segment(SegmentId::new("c"), lane_time(&desktop, 5_000_000.0), y)
            .unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[2].target.start,
            Micros(5_000_000)
        );
        assert!(blends(&desktop).is_empty());
        assert!(desktop.selected_transition().is_none());
        desktop.undo().unwrap();
        assert_eq!(blends(&desktop).len(), 1);
    }

    #[test]
    fn a_transition_dropped_on_one_asks_before_it_takes_its_place() {
        let temp = Temp::new();
        touching_cut(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        let x = lane_time(&desktop, 1_000_000.0);
        let dissolve = super::transition_offers()[0].card_id();
        let dip = super::transition_offers()[1].card_id();
        assert_eq!(
            desktop.drop_transition(&dissolve, x, y).unwrap(),
            super::TransitionDrop::Placed
        );
        assert!(desktop.asked_transition().is_none());

        // A second one waits for an answer; No leaves the first.
        let revision = desktop.session.as_ref().unwrap().revision();
        assert_eq!(
            desktop.drop_transition(&dip, x, y).unwrap(),
            super::TransitionDrop::Asks
        );
        assert_eq!(
            desktop.asked_transition(),
            Some(("Dissolve".to_owned(), "Dip to Black".to_owned()))
        );
        assert_eq!(desktop.session.as_ref().unwrap().revision(), revision);
        desktop.answer_transition(false, true).unwrap();
        assert!(desktop.asked_transition().is_none());
        assert_eq!(blends(&desktop)[0].1, "Dissolve");
        assert!(
            !desktop.settings().confirm.replace_transition_unasked,
            "not replacing does not stop the question"
        );

        // Yes replaces it in one undo step, on the same cut.
        desktop.drop_transition(&dip, x, y).unwrap();
        desktop.answer_transition(true, false).unwrap();
        assert_eq!(
            blends(&desktop),
            [("left".to_owned(), "Dip to Black".to_owned(), 400_000)]
        );
        assert_eq!(desktop.draft().unwrap().materials.transitions.len(), 1);
        desktop.undo().unwrap();
        assert_eq!(blends(&desktop)[0].1, "Dissolve");

        // Yes with "Do not ask again" replaces from then on without asking.
        desktop.drop_transition(&dip, x, y).unwrap();
        desktop.answer_transition(true, true).unwrap();
        assert!(desktop.settings().confirm.replace_transition_unasked);
        assert_eq!(
            desktop.drop_transition(&dissolve, x, y).unwrap(),
            super::TransitionDrop::Placed
        );
        assert_eq!(blends(&desktop)[0].1, "Dissolve");
        // An answer with no question open does nothing.
        desktop.answer_transition(true, false).unwrap();
        assert_eq!(blends(&desktop).len(), 1);
    }

    #[test]
    fn a_transition_refuses_a_gap_another_lane_and_a_locked_main_track() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.tracks[0]
            .segments
            .push(Segment::new("left", "media", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "right",
            "media",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone-a", "tone", TimeRange::new(0, 1_000_000)));
        sound.segments.push(Segment::new(
            "tone-b",
            "tone",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        draft.tracks.push(sound);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        let card = super::transition_offers()[1].card_id();
        let gap = desktop
            .drop_transition(
                &card,
                lane_time(&desktop, 1_000_000.0),
                crate::tokens::LANE_HEIGHT / 2.0,
            )
            .unwrap_err();
        assert_eq!(
            gap.to_string(),
            "a transition goes between two clips that touch"
        );
        // On a clip that touches nothing there is no cut either.
        let alone = desktop
            .drop_transition(
                &card,
                lane_time(&desktop, 500_000.0),
                crate::tokens::LANE_HEIGHT / 2.0,
            )
            .unwrap_err();
        assert_eq!(alone.to_string(), gap.to_string());
        let other = desktop
            .drop_transition(
                &card,
                lane_time(&desktop, 1_000_000.0),
                crate::tokens::LANE_HEIGHT + crate::tokens::LANE_HEIGHT / 2.0,
            )
            .unwrap_err();
        assert_eq!(other.to_string(), "a transition sits on the main track");
        assert!(desktop.draft().unwrap().materials.transitions.is_empty());

        let short = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.tracks[0]
            .segments
            .push(Segment::new("left", "media", TimeRange::new(0, 100)));
        draft.tracks[0]
            .segments
            .push(Segment::new("right", "media", TimeRange::new(100, 100)));
        Folder::new(draft).save(&short.path).unwrap();
        desktop.open_folder(&short.path).unwrap();
        desktop.pixel_size = 1.0;
        desktop
            .drop_transition(
                &super::transition_offers()[0].card_id(),
                lane_time(&desktop, 100.0),
                crate::tokens::LANE_HEIGHT / 2.0,
            )
            .unwrap();
        let blend = &desktop.draft().unwrap().materials.transitions[0];
        assert_eq!(blend.duration, Micros(200));
        assert!(blend.is_overlap);
        desktop.undo().unwrap();
        desktop
            .drop_transition(
                &card,
                lane_time(&desktop, 100.0),
                crate::tokens::LANE_HEIGHT / 2.0,
            )
            .unwrap();
        let blend = &desktop.draft().unwrap().materials.transitions[0];
        assert_eq!(blend.name, "Dip to Black");
        assert_eq!(blend.effect_id, "cutlass-dip");
        assert_eq!(blend.duration, Micros(100));
        assert!(!blend.is_overlap);

        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop
            .drop_transition(
                &card,
                lane_time(&desktop, 100.0),
                crate::tokens::LANE_HEIGHT / 2.0,
            )
            .unwrap_err();
        assert!(matches!(locked, ShellError::Locked));
    }

    #[test]
    fn an_audio_drop_opens_a_lane_under_the_main_track() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let sound = temp.path.join("tone.wav");
        write_wav(&sound);
        desktop.import_file(&sound).unwrap();
        let id = desktop.draft().unwrap().materials.audios[0]
            .id
            .as_str()
            .to_owned();
        let duration = desktop.draft().unwrap().materials.audios[0].duration;
        desktop.pixel_size = 0.001;
        desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), 2);
        assert!(draft.tracks[0].is_main());
        assert!(draft.tracks[0].segments.is_empty());
        assert_eq!(draft.tracks[1].kind, TrackType::Audio);
        assert_eq!(draft.tracks[1].segments.len(), 1);
        assert_eq!(
            draft.tracks[1].segments[0].source_range,
            Some(TimeRange::new(0, duration.0))
        );
        assert_eq!(desktop.lanes().len(), 2);
        assert!(desktop.lanes()[0].main);
        assert!(!desktop.lanes()[1].main);
        assert_eq!(desktop.lanes()[1].clips.len(), 1);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
    }

    #[test]
    fn a_drop_off_the_lanes_and_a_locked_lane_leave_the_draft() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        let revision = desktop.revision();
        let missed = desktop.drop_medium(&id, 10.0, -1.0).unwrap_err();
        assert!(missed.to_string().contains("missed"), "{missed}");
        assert_eq!(desktop.revision(), revision);
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
        let unknown = desktop.drop_medium("missing", 0.0, 24.0).unwrap_err();
        assert!(unknown.to_string().contains("library"), "{unknown}");
        desktop
            .toggle_attribute(desktop.lanes()[0].track_id.clone(), TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap_err();
        assert!(locked.to_string().contains("locked"), "{locked}");
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);
    }

    #[test]
    fn media_with_no_duration_is_not_placed() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let mut video = MaterialVideo::new("empty");
        video.duration = Micros(0);
        desktop
            .apply(cutlass_session::Request::Import {
                medium: cutlass_session::ImportedMedium::Video(Box::new(video)),
            })
            .unwrap();
        let error = desktop
            .drop_medium("empty", 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap_err();
        assert!(error.to_string().contains("no duration"), "{error}");
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
    }

    #[test]
    fn a_real_file_imports_when_local_files_are_present() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        if !root.is_dir() {
            eprintln!("skipped: ../local-files is missing");
            return;
        }
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let samples = [
            ("04-motion-graphics.png", true),
            ("sfx_A_sin_20260721_231942.mp3", false),
            ("snaptik_7282700172428086530_v3.mp4", true),
        ];
        let mut imported = 0;
        for (name, video) in samples {
            let path = root.join(name);
            if !path.is_file() {
                eprintln!("skipped: {name} is not in ../local-files");
                continue;
            }
            desktop.import_file(&path).unwrap();
            imported += 1;
            let draft = desktop.draft().unwrap();
            let stored = if video {
                draft
                    .materials
                    .videos
                    .iter()
                    .any(|item| item.path.ends_with(name))
            } else {
                draft
                    .materials
                    .audios
                    .iter()
                    .any(|item| item.path.ends_with(name))
            };
            assert!(stored, "{name}");
            assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
            assert!(temp.path.join("Resources").join(name).is_file());
        }
        if imported == 0 {
            eprintln!("skipped: ../local-files has none of the sample names");
        }
    }

    #[test]
    fn the_playhead_seeks_from_the_ruler_and_follows_the_playback_setting() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let revision = desktop.revision();
        // 40 ms lands on frame 1 at 30 fps, not between frames 1 and 2.
        let time = desktop.seek_ruler(40_000.0 * desktop.pixel_size()).unwrap();
        assert_eq!(time, Micros(33_334));
        assert_eq!(desktop.playhead(), Micros(33_334));
        assert_eq!(desktop.revision(), revision);
        // 20 ms is nearer frame 1 than frame 0.
        assert_eq!(
            desktop.seek_ruler(20_000.0 * desktop.pixel_size()).unwrap(),
            Micros(33_334)
        );
        // A pause between frames lands on the start of the shown one.
        desktop.seek(Micros(80_000));
        desktop.play();
        desktop.pause();
        assert_eq!(desktop.playhead(), Micros(66_667));

        desktop.play();
        desktop.set_seek_during_playback(SeekDuringPlayback::Pause);
        desktop.seek(Micros(20));
        assert!(!desktop.playing());
        desktop.play();
        desktop.set_seek_during_playback(SeekDuringPlayback::KeepPlaying);
        desktop.seek(Micros(30));
        assert!(desktop.playing());
        assert_eq!(desktop.revision(), revision);
    }

    /// A project with one picture clip `length` long on the main track.
    fn span_shell(temp: &Temp, length: i64) -> Shell {
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, length));
        picture.source_range = Some(TimeRange::new(0, length));
        draft.tracks[0].segments.push(picture);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop
    }

    /// A main row with clips at 0–1, 2–3 and 5–6 seconds, magnet off.
    fn gappy_shell(temp: &Temp) -> Shell {
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        for (id, start) in [("a", 0), ("b", 2_000_000), ("c", 5_000_000)] {
            let mut clip = Segment::new(id, "picture", TimeRange::new(start, 1_000_000));
            clip.source_range = Some(TimeRange::new(0, 1_000_000));
            draft.tracks[0].segments.push(clip);
        }
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop
    }

    fn main_starts(desktop: &Shell) -> Vec<i64> {
        desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.target.start.0)
            .collect()
    }

    #[test]
    fn a_clip_key_moves_to_the_nearest_frame_and_not_onto_another_key() {
        let temp = Temp::new();
        let mut desktop = gappy_shell(&temp);
        let b = SegmentId::new("b");
        assert!(desktop.clip_key_times(&b).is_empty());
        desktop.select(Some(b.clone()));
        let picture = desktop.draft().unwrap().tracks[0].segments[1].clone();
        let mut keyed = picture.clone();
        for offset in [0, 500_000] {
            cutlass_model::put_key(&mut keyed, "KFTypePositionX", Micros(offset), 0.0);
        }
        desktop
            .apply(super::Request::SetKeyframes {
                segment_id: b.clone(),
                keyframes: keyed.common_keyframes,
            })
            .unwrap();
        assert_eq!(
            desktop.clip_key_times(&b),
            [Micros(2_000_000), Micros(2_500_000)]
        );
        // 2.71 s lands on the frame at 2.7 s, at 30 frames a second.
        desktop
            .move_clip_key(&b, Micros(2_500_000), Micros(2_710_000))
            .unwrap();
        assert_eq!(
            desktop.clip_key_times(&b),
            [Micros(2_000_000), Micros(2_700_000)]
        );
        assert_eq!(
            desktop
                .move_clip_key(&b, Micros(2_700_000), Micros(2_000_000))
                .unwrap_err()
                .to_string(),
            "a key is already there"
        );
        // Past the clip's end it stops at the end.
        desktop
            .move_clip_key(&b, Micros(2_700_000), Micros(9_000_000))
            .unwrap();
        assert_eq!(desktop.clip_key_times(&b)[1], Micros(3_000_000));
        let revision = desktop.revision();
        desktop
            .move_clip_key(&b, Micros(3_000_000), Micros(3_000_000))
            .unwrap();
        assert_eq!(desktop.revision(), revision);
        desktop.undo().unwrap();
        assert_eq!(desktop.clip_key_times(&b)[1], Micros(2_700_000));
    }

    #[test]
    fn ripple_delete_and_close_gap_pull_the_later_clips_left() {
        let temp = Temp::new();
        let mut desktop = gappy_shell(&temp);
        assert_eq!(
            desktop.ripple_delete().unwrap_err().to_string(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("a")));
        desktop.run_shortcut("shift+delete").unwrap();
        assert_eq!(main_starts(&desktop), [1_000_000, 4_000_000]);
        assert!(desktop.selection().is_empty());
        desktop.undo().unwrap();
        assert_eq!(main_starts(&desktop), [0, 2_000_000, 5_000_000]);

        let main = desktop.draft().unwrap().tracks[0].id.clone();
        assert!(!desktop.open_gap_menu(&main, Micros(500_000), 10.0, 20.0));
        assert!(desktop.open_gap_menu(&main, Micros(4_000_000), 10.0, 20.0));
        assert_eq!(
            desktop.gap_menu().map(|menu| menu.time),
            Some(Micros(4_000_000))
        );
        desktop.close_gap(&main, Micros(4_000_000)).unwrap();
        assert_eq!(main_starts(&desktop), [0, 2_000_000, 3_000_000]);
        assert_eq!(
            desktop
                .close_gap(&main, Micros(4_000_000))
                .unwrap_err()
                .to_string(),
            "there is no gap there"
        );
        desktop
            .toggle_attribute(main.clone(), TrackAttribute::LOCK)
            .unwrap();
        assert!(matches!(
            desktop.close_gap(&main, Micros(1_500_000)),
            Err(ShellError::Locked)
        ));
    }

    #[test]
    fn the_shuttle_speeds_up_runs_backward_and_stops_at_either_end() {
        use cutlass_editor::Shuttle;
        let temp = Temp::new();
        let mut desktop = span_shell(&temp, 10_000_000);
        desktop.shuttle(Shuttle::Forward);
        assert_eq!(desktop.shuttle_rate(), 1);
        desktop.shuttle(Shuttle::Forward);
        desktop.shuttle(Shuttle::Forward);
        assert_eq!(desktop.shuttle_rate(), 4);
        desktop.advance(1_000_000);
        assert_eq!(desktop.playhead(), Micros(4_000_000));
        desktop.shuttle(Shuttle::Back);
        desktop.shuttle(Shuttle::Back);
        assert_eq!(desktop.shuttle_rate(), -2);
        desktop.advance(1_000_000);
        assert_eq!(desktop.playhead(), Micros(2_000_000));
        desktop.advance(5_000_000);
        assert_eq!(desktop.playhead(), Micros(0));
        assert!(!desktop.playing());
        // Backward from the start has nowhere to go.
        desktop.shuttle(Shuttle::Back);
        assert!(!desktop.playing());
        desktop.shuttle(Shuttle::Forward);
        desktop.shuttle(Shuttle::Forward);
        desktop.advance(20_000_000);
        assert_eq!(desktop.playhead(), Micros(10_000_000));
        assert!(!desktop.playing());
        desktop.shuttle(Shuttle::Forward);
        desktop.shuttle(Shuttle::Stop);
        assert_eq!(desktop.shuttle_rate(), 0);
        assert!(!desktop.playing());
        // Space after a shuttle plays in real time.
        desktop.toggle_play();
        assert_eq!(desktop.shuttle_rate(), 1);
    }

    #[test]
    fn the_keys_mark_in_and_out_and_export_the_marked_span() {
        let temp = Temp::new();
        let mut desktop = span_shell(&temp, 10_000_000);
        for (keys, action) in [
            ("j", "shuttle_back"),
            ("k", "shuttle_stop"),
            ("l", "shuttle_forward"),
            ("i", "mark_in"),
            ("o", "mark_out"),
            ("alt+x", "clear_marks"),
        ] {
            assert!(
                desktop
                    .settings
                    .shortcuts
                    .iter()
                    .any(|shortcut| shortcut.keys == keys && shortcut.action == action),
                "{keys}"
            );
        }
        let draft = desktop.draft().unwrap().clone();
        assert_eq!(
            desktop
                .export_range(&draft, super::ExportSpan::Marked)
                .unwrap_err()
                .to_string(),
            "mark an in or an out first"
        );
        desktop.seek(Micros(2_000_000));
        desktop.run_shortcut("i").unwrap();
        desktop.seek(Micros(6_000_000));
        desktop.run_shortcut("o").unwrap();
        assert_eq!(
            desktop
                .export_range(&draft, super::ExportSpan::Marked)
                .unwrap(),
            TimeRange::new(2_000_000, 4_000_000)
        );
        desktop.run_shortcut("alt+x").unwrap();
        assert_eq!(desktop.marked_span(), None);
        desktop.run_shortcut("o").unwrap();
        assert_eq!(desktop.marked_span(), Some((Micros(0), Micros(6_000_000))));
        desktop.close_project().unwrap();
        assert_eq!(desktop.marks(), cutlass_editor::Marks::default());
    }

    #[test]
    fn play_on_an_empty_cut_stays_at_the_start() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.play();
        assert!(!desktop.playing());
        assert_eq!(desktop.playhead(), Micros(0));
        desktop.playing = true;
        desktop.playhead = Micros(2_000_000);
        desktop.advance(1_000_000);
        assert!(!desktop.playing());
        assert_eq!(desktop.playhead(), Micros(0));
    }

    #[test]
    fn play_at_the_end_starts_again_from_zero() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(1_000_000));
        desktop.play();
        assert!(desktop.playing());
        assert_eq!(desktop.playhead(), Micros(0));
        desktop.advance(1_000_000);
        assert!(!desktop.playing());
        assert_eq!(desktop.playhead(), Micros(1_000_000));
    }

    #[test]
    fn playback_keeps_a_zoomed_playhead_in_the_lane() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.set_lane_width(800.0);
        desktop.play();
        desktop.advance(400_000);
        let origin = desktop.view_origin().0;
        let play = desktop.playhead().0;
        let visible = (800.0 / desktop.pixel_size()).round() as i64;
        assert!(origin > 0, "origin {origin}");
        assert!(
            play >= origin && play <= origin + visible,
            "play {play} origin {origin} visible {visible}"
        );
        let at_left = desktop.seek_ruler(0.0).unwrap();
        assert!(at_left.0 > 0, "{at_left:?}");
        // The frame nearest the lane's left edge: at most one frame past it.
        assert!(at_left.0 <= desktop.view_origin().0.saturating_add(33_334));
        desktop.seek(Micros(0));
        assert_eq!(desktop.view_origin(), Micros(0));
        desktop.zoom_fit().unwrap();
        desktop.advance(400_000);
        assert_eq!(
            desktop.view_origin(),
            Micros(0),
            "a cut that fits the lane stays at the start"
        );
    }

    #[test]
    fn the_end_of_the_cut_keeps_the_last_picture() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let start = desktop.preview_bytes().unwrap();
        desktop.seek(desktop.cut_duration());
        assert_eq!(desktop.playhead(), Micros(1_000_000));
        let end = desktop.preview_bytes().unwrap();
        assert_eq!(end.width, start.width);
        assert_eq!(end.height, start.height);
        assert_eq!(end.rgba, start.rgba);
    }

    #[test]
    fn space_toggles_play_and_the_arrows_step_one_frame() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.run_shortcut("space").unwrap();
        assert!(desktop.playing());
        desktop.run_shortcut("space").unwrap();
        assert!(!desktop.playing());
        desktop.run_shortcut("right").unwrap();
        let frame = FrameRate::FPS_30.frame_start(1).unwrap();
        assert_eq!(desktop.playhead(), frame);
        desktop.run_shortcut("left").unwrap();
        assert_eq!(desktop.playhead(), Micros(0));
        desktop.run_shortcut("left").unwrap();
        assert_eq!(desktop.playhead(), Micros(0));
        desktop.seek(Micros(1_000_000));
        desktop.run_shortcut("right").unwrap();
        assert_eq!(desktop.playhead(), Micros(1_000_000));
        let id = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
        desktop.select(Some(id));
        desktop.run_shortcut("delete").unwrap();
        assert!(desktop.lanes().iter().all(|lane| lane.clips.is_empty()));
        desktop.run_shortcut("delete").unwrap();
    }

    #[test]
    fn play_and_scrub_read_the_software_frame_without_an_undo_step() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let revision = desktop.revision();
        desktop.play();
        assert!(desktop.audio_output_open());
        let colored = desktop.preview_bytes().unwrap();
        assert_eq!(colored.width, 2);
        assert_eq!(colored.height, 1);
        assert_eq!(
            colored.rgba,
            [0x33, 0x66, 0x99, 0xFF, 0x33, 0x66, 0x99, 0xFF]
        );
        desktop.advance(2_000_000);
        let clear = desktop.scrub(Micros(2_000_000)).unwrap();
        assert_eq!(clear.rgba, vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(desktop.revision(), revision);
        desktop.pause();
        assert!(!desktop.playing());
        assert_eq!(desktop.revision(), revision);
    }

    fn write_tone(path: &Path) {
        let mut payload = Vec::new();
        for _ in 0..4 {
            payload.extend_from_slice(&32_767_i16.to_le_bytes());
        }
        let data_bytes = u32::try_from(payload.len()).expect("wav size");
        let rate = 48_000_u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("wav");
    }

    fn tone_project(dir: &Path, stored: &str) {
        let mut draft = Draft::empty("draft");
        draft.duration = Micros(1_000_000);
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: stored.to_owned(),
            duration: Micros(1_000_000),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("audio");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("clip", "tone", TimeRange::new(0, 1_000_000));
        segment.volume = 0.5;
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        track.segments.push(segment);
        draft.tracks.push(track);
        Folder::new(draft).save(dir).unwrap();
    }

    fn preview_samples(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }

    /// The tone ends after four stereo frames; the rest of the asked window
    /// is silence, so the device stays on time.
    fn assert_tone_then_silence(bytes: &[u8]) {
        let played = preview_samples(bytes);
        assert_eq!(played.len(), cutlass_playback::PLAY_FRAMES as usize * 2);
        assert_eq!(played[..8], [0.5; 8]);
        assert!(played[8..].iter().all(|sample| *sample == 0.0));
    }

    /// One second of a full-scale 1 kHz sine, 48 kHz mono 16-bit.
    fn write_sine(path: &Path) {
        let rate = 48_000_u32;
        let mut payload = Vec::new();
        for frame in 0..rate {
            let phase = std::f64::consts::TAU * 1_000.0 * f64::from(frame) / f64::from(rate);
            let sample = (phase.sin() * 32_767.0).round() as i16;
            payload.extend_from_slice(&sample.to_le_bytes());
        }
        let data_bytes = u32::try_from(payload.len()).expect("wav size");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("wav");
    }

    /// v24 and ten more of the film remakes: a hot mix played louder than
    /// it exported. Playback masters it as the movie export does: under
    /// the project's ceiling the lossy headroom lower, and at a loudness
    /// target by the gain a whole-mix measurement off the main thread
    /// found, the same gain the export takes.
    #[test]
    fn playback_masters_a_hot_mix_as_the_movie_export_does() {
        let temp = Temp::new();
        write_sine(&temp.path.join("hot.wav"));
        tone_project(&temp.path, "hot.wav");
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        // The clip at twice full scale: 6 dB over.
        let clip = desktop.draft().unwrap().tracks.last().unwrap().segments[0]
            .id
            .clone();
        desktop
            .apply(super::Request::SetVolume {
                segment_id: clip,
                volume: 2.0,
            })
            .unwrap();
        let ceiling = 10_f32.powf((-1.0 - cutlass_export::LOSSY_HEADROOM_DB) / 20.0);
        desktop.play();
        let played = preview_samples(desktop.queued_preview());
        assert!(!played.is_empty());
        let peak = played.iter().fold(0.0_f32, |peak, s| peak.max(s.abs()));
        assert!(peak <= ceiling && peak > 0.5 * ceiling, "{peak}");
        desktop.pause();

        // A target: the gain is measured on its own thread, and plays once
        // it lands.
        desktop.set_mastering(Some(-1.0), Some(-20.0)).unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
        let mut gain = desktop.play_gain_db();
        while (desktop.play_gain.measuring() || gain == 0.0) && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
            gain = desktop.play_gain_db();
        }
        let (_, mastered) = desktop.measure_mix(Some(-1.0), Some(-20.0)).unwrap();
        assert_eq!(gain, mastered.gain_db);
        assert!(gain < -10.0, "{gain}");
        desktop.seek(Micros(0));
        desktop.play();
        let played = preview_samples(desktop.queued_preview());
        let peak = played.iter().fold(0.0_f32, |peak, s| peak.max(s.abs()));
        // Twice full scale turned down by the gain, under the ceiling.
        let expected = 2.0 * 10_f32.powf(gain as f32 / 20.0);
        assert!((peak / expected - 1.0).abs() < 0.02, "{peak} {expected}");
        // With no target the measured gain is not played.
        desktop.pause();
        desktop.set_mastering(Some(-1.0), None).unwrap();
        assert_eq!(desktop.play_gain_db(), 0.0);
    }

    #[test]
    fn play_queues_the_mixed_tone_and_a_mute_or_a_host_with_no_device_stays_silent() {
        let temp = Temp::new();
        write_tone(&temp.path.join("tone.wav"));
        tone_project(&temp.path, "tone.wav");
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let revision = desktop.revision();
        desktop.play();
        assert!(desktop.audio_output_open());
        assert_tone_then_silence(desktop.queued_preview());
        assert_eq!(desktop.revision(), revision);
        let picture = desktop.preview_bytes().unwrap();
        assert_eq!(picture.width, 2);
        assert_eq!(picture.height, 1);

        desktop.pause();
        desktop.seek(Micros(0));
        assert!(desktop.queued_preview().is_empty());
        desktop.set_scrub_audio(true);
        desktop.seek(Micros(0));
        assert_tone_then_silence(desktop.queued_preview());
        assert_eq!(desktop.revision(), revision);

        let audio = desktop
            .lanes()
            .iter()
            .find(|lane| !lane.main)
            .map(|lane| lane.track_id.clone())
            .expect("audio lane");
        desktop
            .toggle_attribute(audio, TrackAttribute::MUTE)
            .unwrap();
        desktop.play();
        assert!(desktop.queued_preview().is_empty());

        desktop.open_preview_audio(AudioHost::Unnamed);
        assert!(!desktop.audio_output_open());
        desktop.play();
        assert!(desktop.queued_preview().is_empty());
        assert!(desktop.preview_bytes().is_ok());
    }

    #[test]
    fn a_path_that_leaves_the_project_does_not_play() {
        let temp = Temp::new();
        let name = format!(
            "escape-{}.wav",
            temp.path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap()
        );
        let outside = temp.path.join("..").join(&name);
        write_tone(&outside);
        tone_project(&temp.path, &format!("../{name}"));
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let revision = desktop.revision();
        desktop.play();
        assert!(desktop.queued_preview().is_empty());
        assert_eq!(desktop.revision(), revision);
        let _ = std::fs::remove_file(outside);
    }

    #[test]
    fn a_local_wav_queues_when_one_is_present() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let Some(tone) = std::fs::read_dir(&root).ok().and_then(|entries| {
            entries.flatten().find_map(|entry| {
                let path = entry.path();
                if path.extension().and_then(|ext| ext.to_str()) != Some("wav") {
                    return None;
                }
                let len = entry.metadata().ok()?.len();
                (len > 0 && len <= 256 * 1024).then_some(path)
            })
        }) else {
            eprintln!("skipped: ../local-files has no small wav");
            return;
        };
        let temp = Temp::new();
        tone_project(&temp.path, &tone.display().to_string());
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let revision = desktop.revision();
        desktop.play();
        assert!(desktop.queued_preview().len().is_multiple_of(8));
        assert_eq!(desktop.revision(), revision);
        assert!(desktop.preview_bytes().is_ok());
    }

    #[test]
    fn a_second_paint_does_not_open_the_movie() {
        MOVIE_OPENS.store(0, Ordering::Relaxed);
        let temp = Temp::new();
        let movie = temp.path.join("clip.bin");
        std::fs::write(&movie, b"12345678").unwrap();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "color".into(),
            is_color_clip: true,
            solid_color: "0xFF336699".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("color", "color", TimeRange::new(0, 1_000_000)));
        let mut video = MaterialVideo::new("movie");
        video.path = movie.display().to_string();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("movie", "movie", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        segment.render_index = 1;
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let mut readers = ReaderFactory::new();
        readers.register_container(probe_counted, open_counted);
        desktop.set_readers(readers);

        let first = desktop.preview_bytes().unwrap();
        assert_eq!(MOVIE_OPENS.load(Ordering::Relaxed), 1);
        assert_eq!(first.rgba, [0x33, 0x66, 0x99, 0xFF, 0x33, 0x66, 0x99, 0xFF]);
        let second = desktop.preview_bytes().unwrap();
        assert_eq!(MOVIE_OPENS.load(Ordering::Relaxed), 1);
        assert_eq!(second.rgba, first.rgba);

        for (step, time) in [10_i64, 20, 30, 40].into_iter().enumerate() {
            desktop.seek(Micros(time));
            let picture = desktop.preview_bytes().unwrap();
            assert_eq!(picture.rgba, first.rgba);
            assert_eq!(MOVIE_OPENS.load(Ordering::Relaxed), step as u32 + 2);
        }
        desktop.seek(Micros(0));
        let again = desktop.preview_bytes().unwrap();
        assert_eq!(again.rgba, first.rgba);
        assert_eq!(MOVIE_OPENS.load(Ordering::Relaxed), 6);

        desktop.seek(Micros(2_000_000));
        let outside = desktop.preview_bytes().unwrap();
        assert_eq!(outside.rgba, vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(MOVIE_OPENS.load(Ordering::Relaxed), 6);

        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop.seek(Micros(0));
        desktop
            .toggle_attribute(track, TrackAttribute::HIDE)
            .unwrap();
        let hidden = desktop.preview_bytes().unwrap();
        assert_eq!(hidden.rgba, vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(MOVIE_OPENS.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn a_new_time_seeks_the_open_movie() {
        KEPT_OPENS.store(0, Ordering::Relaxed);
        let temp = Temp::new();
        let movie = temp.path.join("clip.bin");
        std::fs::write(&movie, b"12345678").unwrap();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 2;
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "color".into(),
            is_color_clip: true,
            solid_color: "0xFF336699".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("color", "color", TimeRange::new(0, 1_000_000)));
        let mut video = MaterialVideo::new("movie");
        video.path = movie.display().to_string();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("movie", "movie", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        segment.render_index = 1;
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let mut readers = ReaderFactory::new();
        readers.register_container(probe_counted, open_kept);
        readers.decoders_mut().register(CodecId::Jpeg, open_flat);
        desktop.set_readers(readers);

        // Opening the clip reads the movie twice, once to probe it and once
        // to demux it, and its decode thread opens it a third time.
        let first = desktop.preview_bytes().unwrap();
        assert_eq!(KEPT_OPENS.load(Ordering::Relaxed), 3);
        assert_ne!(first.rgba, [0x33, 0x66, 0x99, 0xFF].repeat(4));
        assert!(first.rgba.iter().any(|byte| *byte != 0));

        desktop.seek(Micros(10));
        let later = desktop.preview_bytes().unwrap();
        assert_eq!(KEPT_OPENS.load(Ordering::Relaxed), 3);
        assert_eq!(later.rgba, first.rgba);

        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track.clone(), TrackAttribute::MUTE)
            .unwrap();
        desktop.seek(Micros(20));
        // Muting changes the draft, not how the movie is read, so the open
        // clip is kept.
        let muted = desktop.preview_bytes().unwrap();
        assert_eq!(KEPT_OPENS.load(Ordering::Relaxed), 3);
        assert_eq!(muted.rgba, first.rgba);

        desktop
            .toggle_attribute(track, TrackAttribute::HIDE)
            .unwrap();
        let hidden = desktop.preview_bytes().unwrap();
        assert_eq!(KEPT_OPENS.load(Ordering::Relaxed), 3);
        assert_eq!(hidden.rgba, vec![0; 16]);
    }

    #[test]
    fn undo_uses_the_stored_shortcut_and_does_not_restore_it() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(matches!(
            desktop.undo(),
            Err(ShellError::Edit(EditError::EmptyUndo))
        ));
        desktop.select(Some(SegmentId::new("segment")));
        desktop.set_volume(0.25).unwrap();
        desktop.set_shortcut("undo", "primary+y");
        let error = desktop.run_shortcut("primary+z").unwrap_err();
        assert!(error.to_string().contains("not available"), "{error}");
        assert_eq!(desktop.draft().unwrap().tracks[0].segments[0].volume, 0.25);
        desktop.run_shortcut("primary+y").unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments[0].volume, 1.0);
        assert_eq!(
            desktop
                .settings()
                .shortcuts
                .iter()
                .find(|shortcut| shortcut.action == "undo")
                .unwrap()
                .keys,
            "primary+y"
        );
    }

    #[test]
    fn lane_header_bits_are_attributes_and_a_locked_lane_refuses_a_drag() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let track = desktop.lanes()[0].track_id.clone();
        desktop
            .toggle_attribute(track.clone(), TrackAttribute::MUTE)
            .unwrap();
        assert!(desktop.lanes()[0].mute);
        assert_eq!(desktop.draft().unwrap().tracks[0].segments[0].volume, 1.0);
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        assert!(desktop.lanes()[0].lock);
        let start = desktop.lanes()[0].clips[0].start;
        let error = desktop
            .drag_segment(
                SegmentId::new("segment"),
                50_000.0 * desktop.pixel_size(),
                0.0,
            )
            .unwrap_err();
        assert!(
            matches!(
                error,
                ShellError::Edit(EditError::LockedTrack) | ShellError::Locked
            ),
            "{error}"
        );
        assert_eq!(desktop.lanes()[0].clips[0].start, start);
    }

    #[test]
    fn the_meter_rests_while_paused_and_hears_the_mix_while_playing() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.update_meter(20_000);
        assert!(desktop.meter_resting());
        desktop.play();
        desktop.advance(20_000);
        desktop.update_meter(20_000);
        // A picture with no sound plays silence, so the meter stays down.
        assert!(desktop.meter_resting());
        desktop.pause();
        desktop.update_meter(20_000);
        assert!(desktop.meter_resting());
    }

    #[test]
    fn library_folders_are_kept_with_the_project() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let media = |desktop: &Shell, folder: &str| {
            desktop.library_files(
                cutlass_editor::LibraryShelf::Media,
                folder,
                cutlass_editor::LibrarySort::Name,
                "",
            )
        };
        let card = media(&desktop, "")[0].id.clone();
        let folder = desktop
            .new_library_folder("", std::slice::from_ref(&card))
            .unwrap();
        desktop.rename_library_folder(&folder, "Takes").unwrap();
        assert!(media(&desktop, "").is_empty());
        assert_eq!(media(&desktop, &folder).len(), 1);
        assert!(desktop.unsaved());
        desktop.save().unwrap();
        assert!(!desktop.unsaved());
        drop(desktop);

        let mut again = shell();
        again.open_folder(&temp.path).unwrap();
        assert_eq!(again.library_store().folders[0].display_name, "Takes");
        assert_eq!(media(&again, &folder).len(), 1);
        assert!(again.move_library_item(&card, "").unwrap());
        assert_eq!(
            again.notice(),
            format!("Moved {} to All", media(&again, "")[0].name)
        );
        assert_eq!(
            again.delete_library_folder(&folder).unwrap().as_deref(),
            Some("")
        );
        assert!(again.library_store().folders.is_empty());
        assert!(again.unsaved());
    }

    #[test]
    fn a_track_is_added_named_and_deleted_and_stays_while_empty() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let main = desktop.lanes()[0].track_id.clone();
        let sound = desktop.add_track(TrackType::Audio).unwrap();
        let over = desktop.add_track(TrackType::Video).unwrap();
        // Empty rows stay on the desktop: the overlay above, the sound under.
        let order: Vec<_> = desktop
            .lanes()
            .iter()
            .map(|lane| lane.track_id.clone())
            .collect();
        assert_eq!(order, [over.clone(), main.clone(), sound.clone()]);

        desktop.rename_track(&sound, "  Voice ").unwrap();
        assert_eq!(desktop.lanes()[2].name.as_deref(), Some("Voice"));
        let revision = desktop.session.as_ref().unwrap().revision();
        desktop.rename_track(&sound, "Voice").unwrap();
        assert_eq!(desktop.session.as_ref().unwrap().revision(), revision);
        desktop.rename_track(&sound, " ").unwrap();
        assert_eq!(desktop.lanes()[2].name, None);

        desktop.remove_track(&over).unwrap();
        assert_eq!(desktop.lanes().len(), 2);
        desktop.undo().unwrap();
        assert_eq!(desktop.lanes().len(), 3);
        assert!(matches!(
            desktop.remove_track(&main).unwrap_err(),
            ShellError::Edit(EditError::MainTrack)
        ));
    }

    #[test]
    fn the_first_clip_fits_the_lane_and_the_next_keeps_the_scale() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.set_lane_width(800.0);
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        let duration = desktop.draft().unwrap().materials.videos[0].duration;
        let opening = desktop.pixel_size();
        desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        let fitted = cutlass_editor::fit_pixel_size(800.0, duration).unwrap();
        assert!((desktop.pixel_size() - fitted).abs() < 0.000_000_1);
        assert!(desktop.pixel_size() < opening);
        let kept = desktop.pixel_size();
        desktop
            .drop_medium(&id, 0.0, crate::tokens::LANE_HEIGHT / 2.0)
            .unwrap();
        assert_eq!(desktop.pixel_size(), kept);
        assert_eq!(desktop.draft().unwrap().tracks.len(), 2);
    }

    #[test]
    fn a_saved_cut_fits_once_when_the_lane_is_shown() {
        let temp = Temp::new();
        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let opening = desktop.pixel_size();
        desktop.prepare_lane(800.0);
        let fitted = cutlass_editor::fit_pixel_size(800.0, Micros(1_000_000)).unwrap();
        assert!((desktop.pixel_size() - fitted).abs() < 0.000_000_1);
        assert!(desktop.pixel_size() < opening);
        desktop.zoom_in().unwrap();
        let closer = desktop.pixel_size();
        desktop.prepare_lane(900.0);
        assert_eq!(desktop.pixel_size(), closer);
    }

    #[test]
    fn zoom_stays_on_the_editor_scale_and_fit_refuses_an_empty_duration() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let size = desktop.pixel_size();
        assert!(desktop.zoom_fit().is_err());
        assert_eq!(desktop.pixel_size(), size);

        color_project(&temp.path);
        // The folder is already held by this shell. A second project is a new folder.
        let longer = Temp::new();
        color_project(&longer.path);
        desktop.open_folder(&longer.path).unwrap();
        desktop.set_lane_width(800.0);
        let before = desktop.pixel_size();
        desktop.zoom_out().unwrap();
        assert!(desktop.pixel_size() < before);
        let floor = desktop.minimum_pixel_size().unwrap();
        for _ in 0..8 {
            desktop.zoom_out().unwrap();
        }
        assert!(desktop.pixel_size() + f64::EPSILON >= floor);
        desktop.zoom_fit().unwrap();
        let fitted = cutlass_editor::fit_pixel_size(800.0, Micros(1_000_000)).unwrap();
        assert!(
            (desktop.pixel_size() - fitted).abs() < 0.000_000_1 || desktop.pixel_size() >= floor
        );
    }

    #[test]
    fn a_picture_moves_and_scales_and_a_sound_does_not() {
        let mut bare = shell();
        assert!(!bare.place_enabled());
        assert_eq!(
            bare.set_position(0.0, 0.0).unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 1_000_000));
        picture.clip.flip.horizontal = true;
        draft.tracks[0].segments.push(picture);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("tone");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 500_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 500_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(None);
        assert_eq!(
            desktop.set_position(0.0, 0.0).unwrap_err().to_string(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.place_enabled());
        assert_eq!(
            desktop.set_scale(2.0).unwrap_err().to_string(),
            "a placement belongs on a picture"
        );

        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.place_enabled());
        desktop.set_position(0.5, -0.25).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.transform_x, 0.5);
        assert_eq!(inspection.transform_y, -0.25);
        assert!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .clip
                .flip
                .horizontal
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().transform_x, 0.0);
        desktop.set_scale(2.0).unwrap();
        assert_eq!(desktop.inspection().unwrap().scale_x, 2.0);
        assert_eq!(desktop.inspection().unwrap().scale_y, 2.0);
        assert_eq!(
            desktop.set_scale(0.0).unwrap_err().to_string(),
            "the scale must be greater than zero"
        );
        assert_eq!(
            desktop.set_position(f64::NAN, 0.0).unwrap_err().to_string(),
            "the position is not a finite number"
        );
        assert_eq!(desktop.inspection().unwrap().scale_x, 2.0);

        // Uniform scale off, the axes scale apart; on again, the width
        // drives both. Each is one undo step.
        assert!(desktop.inspection().unwrap().uniform_scale);
        desktop.set_uniform_scale(false).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert!(!inspection.uniform_scale);
        assert_eq!((inspection.scale_x, inspection.scale_y), (2.0, 2.0));
        desktop.set_scale_axes(1.5, 0.5).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!((inspection.scale_x, inspection.scale_y), (1.5, 0.5));
        // The one Scale of a pinch keeps the stretch.
        desktop.set_scale(3.0).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!((inspection.scale_x, inspection.scale_y), (3.0, 1.0));
        assert!(desktop.set_scale_axes(0.0, 1.0).is_err());
        desktop.set_uniform_scale(true).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert!(inspection.uniform_scale);
        assert_eq!((inspection.scale_x, inspection.scale_y), (3.0, 3.0));
        for _ in 0..4 {
            desktop.undo().unwrap();
        }
        let inspection = desktop.inspection().unwrap();
        assert!(inspection.uniform_scale);
        assert_eq!(inspection.scale_x, 2.0);

        let main = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(main, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.set_position(1.0, 0.0).unwrap_err().to_string(),
            "the track is locked"
        );

        desktop.select(Some(SegmentId::new("caption")));
        assert!(desktop.place_enabled());
        desktop.set_position(0.1, 0.2).unwrap();
        assert_eq!(desktop.inspection().unwrap().transform_y, 0.2);
    }

    #[test]
    fn a_clip_fades_in_and_out() {
        let mut bare = shell();
        assert!(!bare.fade_enabled());
        assert_eq!(
            bare.set_fade_in(0.5).unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("tone");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 500_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 500_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(None);
        assert_eq!(
            desktop.set_fade_out(0.1).unwrap_err().to_string(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("caption")));
        assert!(!desktop.fade_enabled());
        assert_eq!(
            desktop.set_fade_in(0.1).unwrap_err().to_string(),
            "a fade belongs on a picture or a sound"
        );

        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.fade_enabled());
        assert_eq!(desktop.inspection().unwrap().fade_in, 0);
        desktop.set_fade_in(0.5).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.fade_in, 500_000);
        assert_eq!(inspection.fade_out, 0);
        assert_eq!(
            desktop.draft().unwrap().materials.audio_fades[0].fade_type,
            2
        );
        assert_eq!(desktop.draft().unwrap().tracks[0].segments[0].volume, 1.0);
        desktop.set_fade_out(0.25).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.fade_in, 500_000);
        assert_eq!(inspection.fade_out, 250_000);
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().fade_out, 0);
        assert_eq!(desktop.inspection().unwrap().fade_in, 500_000);
        assert_eq!(
            desktop.set_fade_in(-1.0).unwrap_err().to_string(),
            "a fade cannot be negative"
        );
        assert_eq!(desktop.inspection().unwrap().fade_in, 500_000);

        desktop.select(Some(SegmentId::new("tone")));
        assert!(desktop.fade_enabled());
        desktop.set_fade_out(1.0).unwrap();
        assert_eq!(desktop.inspection().unwrap().fade_out, 1_000_000);
        assert_eq!(desktop.inspection().unwrap().fade_in, 0);
        assert_eq!(desktop.draft().unwrap().materials.audio_fades.len(), 2);
        let sound_track = desktop.draft().unwrap().tracks[1].id.clone();
        desktop
            .toggle_attribute(sound_track, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.set_fade_in(0.2).unwrap_err().to_string(),
            "the track is locked"
        );
        assert_eq!(desktop.inspection().unwrap().fade_out, 1_000_000);
    }

    #[test]
    fn a_picture_takes_in_and_out_animations_inside_its_length() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        video.width = 640;
        video.height = 360;
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 1_000_000));
        picture.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(picture);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("tone");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 500_000)));
        draft.tracks.push(sound);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();

        desktop.select(Some(SegmentId::new("tone")));
        assert_eq!(desktop.animations(), None);
        assert_eq!(
            desktop
                .set_animation(
                    cutlass_model::AnimType::In,
                    Some("cutlass-anim-in-slide-up".to_owned()),
                    Micros(1)
                )
                .unwrap_err()
                .to_string(),
            "only a picture or title takes animations"
        );

        desktop.select(Some(SegmentId::new("picture")));
        // A title's letter animation does not go on a picture.
        assert!(
            desktop
                .set_animation(
                    cutlass_model::AnimType::In,
                    Some("cutlass-anim-in-typewriter".to_owned()),
                    Micros(500_000)
                )
                .is_err()
        );
        let none = desktop.animations().unwrap();
        assert_eq!(
            (none.enter, none.leave, none.length),
            (None, None, Micros(1_000_000))
        );
        desktop
            .set_animation(
                cutlass_model::AnimType::In,
                Some("cutlass-anim-in-slide-up".to_owned()),
                Micros(700_000),
            )
            .unwrap();
        desktop
            .set_animation(
                cutlass_model::AnimType::Out,
                Some("cutlass-anim-out-zoom-out".to_owned()),
                Micros(700_000),
            )
            .unwrap();
        let both = desktop.animations().unwrap();
        let enter = both.enter.unwrap();
        let leave = both.leave.unwrap();
        assert_eq!(enter.resource_id, "cutlass-anim-in-slide-up");
        assert_eq!(enter.duration, Micros(700_000));
        // The two share the clip, so the out side gets what is left.
        assert_eq!(leave.duration, Micros(300_000));
        // A loop plays the whole clip beside them, a round each duration.
        desktop
            .set_animation(
                cutlass_model::AnimType::Loop,
                Some("cutlass-anim-loop-swing".to_owned()),
                Micros(400_000),
            )
            .unwrap();
        let looped = desktop.animations().unwrap().looped.unwrap();
        assert_eq!(looped.duration, Micros(400_000));
        desktop.undo().unwrap();
        assert_eq!(desktop.animations().unwrap().looped, None);

        desktop.undo().unwrap();
        assert_eq!(desktop.animations().unwrap().leave, None);
        desktop
            .set_animation(cutlass_model::AnimType::In, None, Micros(0))
            .unwrap();
        assert_eq!(desktop.animations().unwrap().enter, None);
    }

    #[test]
    fn each_shape_setting_keys_on_its_own() {
        use super::KeyedSetting;
        use cutlass_model::ShapeStyleKey as Key;
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.add_shape("shape:Rectangle").unwrap();
        desktop.set_shape_fill("#ff0000", 1.0).unwrap();
        desktop.set_shape_stroke("#000000", 4.0, 1.0, 0).unwrap();
        desktop.set_shape_fill("#ff0000", 0.2).unwrap();
        desktop
            .toggle_setting_key(KeyedSetting::ShapeStyle(Key::FillOpacity))
            .unwrap();
        desktop.seek(Micros(2_000_000));
        desktop.set_shape_fill("#ff0000", 1.0).unwrap();
        // Not keyed: stored all along the shape.
        desktop.set_shape_stroke("#000000", 10.0, 1.0, 0).unwrap();
        let times = |desktop: &Shell, key| {
            desktop
                .setting_keys(KeyedSetting::ShapeStyle(key))
                .unwrap()
                .times
        };
        assert_eq!(times(&desktop, Key::FillOpacity).len(), 2);
        for other in [
            Key::Size,
            Key::StrokeWidth,
            Key::StrokeOpacity,
            Key::Corners,
            Key::TrimEnd,
        ] {
            assert!(times(&desktop, other).is_empty(), "{other:?}");
        }
        assert!(!desktop.setting_keyed(KeyedSetting::Position));
        assert!(!desktop.setting_keyed(KeyedSetting::Scale));
        desktop.seek(Micros(1_000_000));
        let shape = desktop.shape().unwrap();
        assert!((shape.global_alpha - 0.6).abs() < 1e-6);
        assert!((shape.border_width - 10.0).abs() < 1e-6);
        assert_eq!(shape.color, "#ff0000");

        // The stroke draws on: its trim end keyed 0 here and 1 a second on,
        // the start stored.
        desktop.set_shape_trim(0.2, 0.0, 0.0).unwrap();
        desktop
            .toggle_setting_key(KeyedSetting::ShapeStyle(Key::TrimEnd))
            .unwrap();
        desktop.seek(Micros(2_000_000));
        desktop.set_shape_trim(0.2, 1.0, 0.0).unwrap();
        assert_eq!(times(&desktop, Key::TrimEnd).len(), 2);
        assert!(times(&desktop, Key::TrimStart).is_empty());
        desktop.seek(Micros(1_500_000));
        let trim = desktop.shape().unwrap().stroke_trim();
        assert!((trim.end - 0.5).abs() < 1e-6, "{trim:?}");
        assert!((trim.start - 0.2).abs() < 1e-9);

        // Frost is stored, and one undo takes it off again.
        desktop.set_shape_frost(1.5).unwrap();
        assert!((desktop.shape().unwrap().frost - 1.5).abs() < 1e-9);
        assert!(times(&desktop, Key::Frost).is_empty());
        assert!(desktop.set_shape_frost(9.0).is_err());
        desktop.undo().unwrap();
        assert!(desktop.shape().unwrap().frost.abs() < 1e-9);
    }

    #[test]
    fn a_curve_on_one_pose_part_leaves_the_others_straight() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        video.width = 640;
        video.height = 360;
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 2_000_000));
        picture.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(picture);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        use super::KeyedSetting;
        desktop.toggle_setting_key(KeyedSetting::Position).unwrap();
        desktop.toggle_setting_key(KeyedSetting::Scale).unwrap();
        desktop.seek(Micros(2_000_000));
        desktop.set_position(0.5, 0.0).unwrap();
        desktop.set_scale(2.0).unwrap();
        desktop.seek(Micros(1_000_000));
        let curve = "Ease In".to_owned();
        desktop
            .ease_setting_keys(KeyedSetting::Position, Some(curve.clone()))
            .unwrap();
        let graph = |desktop: &Shell, setting| desktop.setting_keys(setting).unwrap().graph;
        assert_eq!(graph(&desktop, KeyedSetting::Position), Some(curve));
        assert_eq!(graph(&desktop, KeyedSetting::Scale), None);
        // Scale is still a straight line halfway along.
        assert!((desktop.inspection().unwrap().scale_x - 1.5).abs() < 1e-6);
        assert!(
            desktop
                .ease_setting_keys(KeyedSetting::Rotation, None)
                .is_err()
        );
    }

    #[test]
    fn the_hold_curve_from_the_graphs_row_steps_a_part_on_its_key() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        video.width = 640;
        video.height = 360;
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 2_000_000));
        picture.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(picture);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        use super::KeyedSetting;
        desktop.toggle_setting_key(KeyedSetting::Scale).unwrap();
        desktop.seek(Micros(1_500_000));
        desktop.set_scale(2.0).unwrap();
        desktop.seek(Micros(1_000_000));
        // The Graphs row offers Hold among its curves.
        let hold = cutlass_editor::key_graphs()
            .into_iter()
            .find(|graph| graph.name == cutlass_model::HOLD)
            .unwrap();
        desktop
            .ease_setting_keys(KeyedSetting::Scale, Some(hold.name.clone()))
            .unwrap();
        assert_eq!(
            desktop.setting_keys(KeyedSetting::Scale).unwrap().graph,
            Some(hold.name)
        );
        // Halfway it still holds the first key's size, and on the key it
        // has jumped.
        assert!((desktop.inspection().unwrap().scale_x - 1.0).abs() < 1e-9);
        desktop.seek(Micros(1_499_999));
        assert!((desktop.inspection().unwrap().scale_x - 1.0).abs() < 1e-9);
        desktop.seek(Micros(1_500_000));
        assert!((desktop.inspection().unwrap().scale_x - 2.0).abs() < 1e-9);
    }

    #[test]
    fn each_pose_part_keys_on_its_own() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        video.width = 640;
        video.height = 360;
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 2_000_000));
        picture.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(picture);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        use super::KeyedSetting;
        let keyed = |desktop: &Shell, setting| desktop.setting_keys(setting).unwrap().times;

        // Key the position alone, at both ends.
        desktop.toggle_setting_key(KeyedSetting::Position).unwrap();
        desktop.seek(Micros(2_000_000));
        desktop.set_position(0.5, 0.0).unwrap();
        assert_eq!(
            keyed(&desktop, KeyedSetting::Position),
            vec![Micros(0), Micros(2_000_000)]
        );
        for other in [
            KeyedSetting::Scale,
            KeyedSetting::Rotation,
            KeyedSetting::Opacity,
        ] {
            assert!(keyed(&desktop, other).is_empty(), "{other:?}");
        }

        // A scale or turn edit is stored, the same all along the clip.
        desktop.set_scale(1.5).unwrap();
        desktop.set_rotation(30.0).unwrap();
        assert!(keyed(&desktop, KeyedSetting::Scale).is_empty());
        assert!(keyed(&desktop, KeyedSetting::Rotation).is_empty());
        desktop.seek(Micros(1_000_000));
        let halfway = desktop.inspection().unwrap();
        assert_eq!(halfway.scale_x, 1.5);
        assert_eq!(halfway.rotation, 30.0);
        assert!((halfway.transform_x - 0.25).abs() < 1e-9);

        // Opacity keys apart, and its slider keys it once it has keys.
        desktop.seek(Micros(0));
        desktop.toggle_setting_key(KeyedSetting::Opacity).unwrap();
        desktop.seek(Micros(2_000_000));
        desktop.set_opacity(0.0).unwrap();
        assert_eq!(
            keyed(&desktop, KeyedSetting::Opacity),
            vec![Micros(0), Micros(2_000_000)]
        );
        desktop.seek(Micros(1_000_000));
        assert!((desktop.inspection().unwrap().opacity - 0.5).abs() < 1e-9);
        assert_eq!(keyed(&desktop, KeyedSetting::Position).len(), 2);

        // Taking the position key off leaves the opacity's.
        desktop.seek(Micros(2_000_000));
        desktop.toggle_setting_key(KeyedSetting::Position).unwrap();
        assert_eq!(keyed(&desktop, KeyedSetting::Position), vec![Micros(0)]);
        assert_eq!(keyed(&desktop, KeyedSetting::Opacity).len(), 2);
    }

    #[test]
    fn keys_toggle_step_and_ease_and_a_keyed_clip_keys_its_pose() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        video.width = 640;
        video.height = 360;
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 2_000_000));
        picture.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(picture);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));

        // With no keys a scale is the stored one.
        desktop.set_scale(0.5).unwrap();
        assert!(desktop.keys().unwrap().times.is_empty());
        desktop.toggle_keyframe().unwrap();
        desktop.seek(Micros(2_000_000));
        desktop.set_scale(1.5).unwrap();
        // A pose edit on a keyed clip keys it at the playhead.
        let keys = desktop.keys().unwrap();
        assert_eq!(keys.times, vec![Micros(0), Micros(2_000_000)]);
        assert_eq!(keys.here, Some(Micros(2_000_000)));
        assert_eq!(desktop.inspection().unwrap().scale_x, 1.5);
        desktop.seek(Micros(1_000_000));
        let halfway = desktop.inspection().unwrap().scale_x;
        assert!(halfway > 0.5 && halfway < 1.5, "halfway {halfway}");

        desktop.step_keyframe(true);
        assert_eq!(desktop.playhead(), Micros(2_000_000));
        desktop.step_keyframe(true);
        assert_eq!(desktop.playhead(), Micros(2_000_000));
        desktop.step_keyframe(false);
        assert_eq!(desktop.playhead(), Micros(0));

        desktop.seek(Micros(1_000_000));
        let curve = "Ease In".to_owned();
        desktop.ease_keyframes(Some(curve.clone())).unwrap();
        assert_eq!(desktop.keys().unwrap().graph, Some(curve));
        desktop.undo().unwrap();
        assert_eq!(desktop.keys().unwrap().graph, None);

        desktop.seek(Micros(2_000_000));
        desktop.toggle_keyframe().unwrap();
        assert_eq!(desktop.keys().unwrap().times, vec![Micros(0)]);
        desktop.seek(Micros(5_000_000));
        assert_eq!(
            desktop.toggle_keyframe().unwrap_err().to_string(),
            "move the playhead onto the clip to key it"
        );
    }

    #[test]
    fn a_held_drag_shows_each_value_and_undoes_in_one_step() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        desktop.set_scale(1.5).unwrap();

        desktop.hold_edits(true);
        for opacity in [0.9, 0.6, 0.3] {
            desktop.set_opacity(opacity).unwrap();
            assert_eq!(desktop.inspection().unwrap().opacity, opacity);
        }
        // Another kind of edit in the same hold is its own step.
        desktop.set_scale(2.0).unwrap();
        desktop.hold_edits(false);
        // A new hold starts a new step, though it is the same kind.
        desktop.hold_edits(true);
        desktop.set_scale(2.5).unwrap();
        desktop.hold_edits(false);

        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().scale_x, 2.0);
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().scale_x, 1.5);
        assert_eq!(desktop.inspection().unwrap().opacity, 0.3);
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().opacity, 1.0);
        assert_eq!(desktop.inspection().unwrap().scale_x, 1.5);
    }

    #[test]
    fn edits_made_without_a_hold_each_undo_on_their_own() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        desktop.set_opacity(0.5).unwrap();
        desktop.set_opacity(0.25).unwrap();
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().opacity, 0.5);
    }

    #[test]
    fn a_blend_mode_is_set_shown_saved_and_undone() {
        use cutlass_effects::BlendMode;
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        assert_eq!(desktop.inspection().unwrap().blend, BlendMode::SourceOver);
        desktop.set_blend(BlendMode::Screen).unwrap();
        assert_eq!(desktop.inspection().unwrap().blend, BlendMode::Screen);
        desktop.set_blend(BlendMode::Multiply).unwrap();
        assert_eq!(desktop.inspection().unwrap().blend, BlendMode::Multiply);
        desktop.save().unwrap();
        let saved = Folder::read(&temp.path).unwrap();
        let segment = &saved.draft.tracks[0].segments[0];
        assert_eq!(
            cutlass_effects::segment_blend(&saved.draft, segment),
            Some(BlendMode::Multiply)
        );
        desktop.set_blend(BlendMode::SourceOver).unwrap();
        assert_eq!(desktop.inspection().unwrap().blend, BlendMode::SourceOver);
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().blend, BlendMode::Multiply);
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().blend, BlendMode::Screen);
    }

    #[test]
    fn adjust_sliders_are_set_and_reset_in_one_undo_step() {
        use cutlass_effects::AdjustKey;
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.inspection().unwrap().adjust.is_identity());
        desktop.reset_adjust().unwrap();
        assert!(!desktop.can_undo());
        desktop.set_adjust(AdjustKey::Temperature, 0.4).unwrap();
        desktop.set_adjust(AdjustKey::Contrast, -0.2).unwrap();
        let adjust = desktop.inspection().unwrap().adjust;
        assert!((adjust.get(AdjustKey::Temperature) - 0.4).abs() < 1e-6);
        assert!((adjust.get(AdjustKey::Contrast) + 0.2).abs() < 1e-6);
        assert!(desktop.set_adjust(AdjustKey::Grain, -0.5).is_err());
        desktop.reset_adjust().unwrap();
        assert!(desktop.inspection().unwrap().adjust.is_identity());
        desktop.undo().unwrap();
        assert!(
            (desktop
                .inspection()
                .unwrap()
                .adjust
                .get(AdjustKey::Contrast)
                + 0.2)
                .abs()
                < 1e-6
        );
        assert!(
            (desktop
                .inspection()
                .unwrap()
                .adjust
                .get(AdjustKey::Temperature)
                - 0.4)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn color_correction_corrects_the_picture_and_leaves_the_sliders() {
        use cutlass_effects::AdjustKey;
        let temp = Temp::new();
        let png = temp.path.join("dark.png");
        image::RgbaImage::from_fn(8, 4, |x, _| {
            let lift = u8::try_from(x * 4).unwrap();
            image::Rgba([0x20 + lift, 0x30 + lift, 0x60 + lift, 0xFF])
        })
        .save(&png)
        .unwrap();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 8;
        draft.canvas_config.height = 4;
        let mut photo = MaterialVideo::new("photo");
        photo.kind = "photo".to_owned();
        photo.path = png.display().to_string();
        photo.width = 8;
        photo.height = 4;
        draft.materials.videos.push(photo);
        let mut segment = Segment::new("color", "photo", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("color")));
        let before = desktop.preview_bytes().unwrap();
        desktop.toggle_color_correction().unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.correction, Some(0.8));
        assert!(inspection.adjust.is_identity(), "the sliders stay");
        let corrected = desktop.preview_bytes().unwrap();
        let light = |bytes: &[u8]| bytes.iter().map(|byte| u32::from(*byte)).sum::<u32>();
        assert!(
            light(&corrected.rgba) > light(&before.rgba),
            "a dark picture is lifted"
        );
        desktop.set_correction_intensity(0.3).unwrap();
        let softer = desktop.preview_bytes().unwrap();
        assert!(light(&softer.rgba) < light(&corrected.rgba));
        assert!((desktop.inspection().unwrap().correction.unwrap() - 0.3).abs() < 1e-6);
        // Off takes it away, and one undo brings it back.
        desktop.toggle_color_correction().unwrap();
        assert_eq!(desktop.inspection().unwrap().correction, None);
        assert_eq!(desktop.preview_bytes().unwrap().rgba, before.rgba);
        desktop.undo().unwrap();
        assert!(desktop.inspection().unwrap().correction.is_some());
        desktop.set_adjust(AdjustKey::Exposure, 0.2).unwrap();
        assert!(
            (desktop
                .inspection()
                .unwrap()
                .adjust
                .get(AdjustKey::Exposure)
                - 0.2)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn protect_skin_tone_is_switched_on_a_clips_lut() {
        let (mut desktop, temp) = three_stills();
        assert!(
            desktop.set_lut_skin(true).is_err(),
            "no LUT to protect from"
        );
        let cube = temp.path.join("swap.cube");
        std::fs::write(
            &cube,
            "LUT_3D_SIZE 2\n0 0 0\n0 1 0\n1 0 0\n1 1 0\n0 0 1\n0 1 1\n1 0 1\n1 1 1\n",
        )
        .unwrap();
        desktop.load_lut(&cube).unwrap();
        assert!(!desktop.inspection().unwrap().lut_skin);
        desktop.set_lut_skin(true).unwrap();
        assert!(desktop.inspection().unwrap().lut_skin);
        desktop.set_lut_strength(0.5).unwrap();
        assert!(
            desktop.inspection().unwrap().lut_skin,
            "a strength keeps it"
        );
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert!(!desktop.inspection().unwrap().lut_skin);
    }

    #[test]
    fn auto_adjust_and_colour_match_set_the_sliders_in_one_undo_step() {
        use cutlass_effects::AdjustKey;
        let temp = Temp::new();
        let png = temp.path.join("dark.png");
        image::RgbaImage::from_fn(8, 4, |x, _| {
            let lift = u8::try_from(x * 4).unwrap();
            image::Rgba([0x20 + lift, 0x30 + lift, 0x60 + lift, 0xFF])
        })
        .save(&png)
        .unwrap();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 8;
        draft.canvas_config.height = 4;
        draft.canvas_config.background = Some("#ffffff".to_owned());
        let mut photo = MaterialVideo::new("photo");
        photo.kind = "photo".to_owned();
        photo.path = png.display().to_string();
        photo.width = 8;
        photo.height = 4;
        draft.materials.videos.push(photo);
        let mut segment = Segment::new("color", "photo", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        let warm_png = temp.path.join("warm.png");
        image::RgbaImage::from_fn(8, 4, |x, _| {
            let lift = u8::try_from(x * 8).unwrap();
            image::Rgba([0xB0 + lift, 0x80 + lift, 0x40 + lift, 0xFF])
        })
        .save(&warm_png)
        .unwrap();
        let mut warm = MaterialVideo::new("warm");
        warm.kind = "photo".to_owned();
        warm.path = warm_png.display().to_string();
        warm.width = 8;
        warm.height = 4;
        draft.materials.videos.push(warm);
        let mut segment = Segment::new("warm", "warm", TimeRange::new(1_000_000, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("color")));
        // The clip's own colour work is not what auto adjust looks at.
        desktop.set_adjust(AdjustKey::Exposure, -0.8).unwrap();
        desktop.auto_adjust().unwrap();
        let adjust = desktop.inspection().unwrap().adjust;
        assert!(adjust.get(AdjustKey::Exposure) > 0.3, "{adjust:?}");
        assert!(adjust.get(AdjustKey::Temperature) > 0.2, "{adjust:?}");
        // Again, it lands on the same values and adds no step.
        desktop.auto_adjust().unwrap();
        assert_eq!(desktop.inspection().unwrap().adjust, adjust);
        desktop.undo().unwrap();
        let adjust = desktop.inspection().unwrap().adjust;
        assert!((adjust.get(AdjustKey::Exposure) + 0.8).abs() < 1e-6);
        assert_eq!(adjust.get(AdjustKey::Temperature), 0.0);
        // Colour match warms the blue picture toward the warm one.
        let choices = desktop.match_choices();
        assert_eq!(choices.len(), 1, "{choices:?}");
        assert_eq!(choices[0].0, SegmentId::new("warm"));
        desktop.match_colour(&SegmentId::new("warm")).unwrap();
        let matched = desktop.inspection().unwrap().adjust;
        assert!(matched.get(AdjustKey::Temperature) > 0.5, "{matched:?}");
        assert!(matched.get(AdjustKey::Exposure) > 0.5, "{matched:?}");
        assert!(desktop.match_colour(&SegmentId::new("color")).is_err());
        desktop.undo().unwrap();
        assert_eq!(
            desktop
                .inspection()
                .unwrap()
                .adjust
                .get(AdjustKey::Temperature),
            0.0
        );
        desktop.select(None);
        assert!(desktop.auto_adjust().is_err());
        assert!(desktop.match_choices().is_empty());
    }

    #[test]
    fn an_adjustment_layer_is_added_at_the_playhead_and_adjusted() {
        use cutlass_effects::AdjustKey;
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 5_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(1_000_000));
        desktop.add_adjustment().unwrap();
        let layer = desktop.selected().cloned().unwrap();
        let draft = desktop.draft().unwrap();
        let (segment, kind) = super::placed(draft, &layer).unwrap();
        assert_eq!(*kind, TrackType::Adjust);
        assert_eq!(segment.target.start, Micros(1_000_000));
        assert_eq!(desktop.panel(), Some(cutlass_editor::Panel::Adjust));
        desktop.set_adjust(AdjustKey::Exposure, 0.3).unwrap();
        assert!(
            (desktop
                .inspection()
                .unwrap()
                .adjust
                .get(AdjustKey::Exposure)
                - 0.3)
                .abs()
                < 1e-6
        );
        // A second layer at the same time takes a row of its own.
        desktop.add_adjustment().unwrap();
        let rows = desktop
            .draft()
            .unwrap()
            .tracks
            .iter()
            .filter(|track| track.kind == TrackType::Adjust)
            .count();
        assert_eq!(rows, 2);
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert!(
            !desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .any(|track| track.kind == TrackType::Adjust)
        );
    }

    #[test]
    fn a_filter_is_added_from_its_card_with_strength_and_temperature() {
        use cutlass_effects::AdjustKey;
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 5_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.add_filter("filter:look/none").is_err());
        let (card, _) = cutlass_editor::filter_cards()
            .into_iter()
            .find(|(card, _)| card.ends_with("look/noir"))
            .unwrap();
        desktop.add_filter(&card).unwrap();
        let clip = desktop.selected().cloned().unwrap();
        let draft = desktop.draft().unwrap();
        let (segment, kind) = super::placed(draft, &clip).unwrap();
        assert_eq!(*kind, TrackType::Filter);
        assert!(cutlass_effects::segment_look(draft, segment).is_some());
        assert_eq!(desktop.panel(), Some(cutlass_editor::Panel::Filter));
        assert_eq!(desktop.effect_name().as_deref(), Some("Noir"));
        desktop.set_effect_strength(0.4).unwrap();
        assert!((desktop.effect_strength().unwrap() - 0.4).abs() < 1e-9);
        desktop.set_adjust(AdjustKey::Temperature, 0.2).unwrap();
        assert!(
            (desktop
                .inspection()
                .unwrap()
                .adjust
                .get(AdjustKey::Temperature)
                - 0.2)
                .abs()
                < 1e-6
        );
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert!(
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .all(|track| track.kind != TrackType::Filter)
        );
    }

    #[test]
    fn a_camera_move_from_its_card_spreads_the_scene_and_plays() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 5_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let before = desktop.draft().unwrap().clone();
        assert!(desktop.add_camera("camera:cutlass-camera-spin").is_err());
        let (card, preset) = cutlass_editor::camera_cards()
            .into_iter()
            .find(|(_, preset)| preset.id == "cutlass-camera-orbit-left")
            .unwrap();
        desktop.add_camera(&card).unwrap();
        let camera = desktop.selected().cloned().unwrap();
        let draft = desktop.draft().unwrap();
        let (segment, kind) = super::placed(draft, &camera).unwrap();
        assert_eq!(*kind, TrackType::Camera);
        assert_eq!(segment.target.duration, preset.duration);
        assert_eq!(draft.materials.cameras[0].preset, preset.id);
        assert_eq!(super::clip_name(draft, segment), "Orbit Left");
        assert_eq!(desktop.inspection().unwrap().material, "Orbit Left");
        // The flat picture went into 3D so the camera sees it.
        let picture = draft.tracks.iter().flat_map(|track| &track.segments);
        assert!(
            picture
                .filter(|segment| segment.id.as_str() == "picture")
                .all(|segment| segment.clip.space.on)
        );
        desktop.undo().unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks,
            before.tracks,
            "one undo step"
        );

        // Dropped on the lanes: a camera lane of its own, for its length.
        let x = lane_time(&desktop, 1_000_000.0);
        let top_row = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.drop_library(&card, x, top_row, Some(0)).unwrap();
        let draft = desktop.draft().unwrap();
        let row = draft
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Camera)
            .unwrap();
        assert_eq!(row.segments.len(), 1);
        assert_eq!(row.segments[0].target.duration, preset.duration);
    }

    /// A project with one photo and a Push In camera over it, the camera
    /// picked and the playhead at 1 s.
    fn camera_desktop(temp: &Temp) -> Shell {
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 5_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.add_camera("camera:cutlass-camera-push-in").unwrap();
        desktop.seek(Micros(1_000_000));
        desktop
    }

    /// A backdrop filling the frame under a card, opened with no camera,
    /// and how large the backdrop is drawn.
    fn cover_desktop(temp: &Temp) -> Shell {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let mut video = MaterialVideo::new("wide");
        video.path = "clip.mp4".to_owned();
        (video.width, video.height) = (1920, 1080);
        draft.materials.videos.push(video);
        let clip = |id: &str| {
            let mut segment = Segment::new(id, "wide", TimeRange::new(0, 5_000_000));
            segment.source_range = Some(TimeRange::new(0, 5_000_000));
            segment
        };
        draft.tracks[0].segments.push(clip("back"));
        let mut over = Track::main("over");
        over.flag = cutlass_model::TrackFlag::SubVideo;
        let mut card = clip("card");
        card.uniform_scale.value = 0.4;
        card.clip.scale.x = 0.4;
        card.clip.scale.y = 0.4;
        over.segments.push(card);
        draft.tracks.insert(0, over);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop
    }

    #[test]
    fn a_card_is_put_in_3d_tipped_turned_and_keyed_from_its_own_panel() {
        let temp = Temp::new();
        let mut desktop = cover_desktop(&temp);
        let card = SegmentId::new("card");
        desktop.select(Some(card.clone()));
        desktop.seek(Micros(1_000_000));
        let flat = desktop.clip_space().expect("a picture has a 3D pose");
        assert!(!flat.on);
        let stored = |desktop: &Shell| {
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| segment.id == card)
                .unwrap()
                .clip
                .space
                .clone()
        };
        // On, then tipped, turned and stood nearer, each one undo step.
        desktop.set_clip_in_3d(true).unwrap();
        desktop.set_clip_tilt(30.0).unwrap();
        desktop.set_clip_turn(-20.0).unwrap();
        desktop.set_clip_depth(0.25).unwrap();
        let space = stored(&desktop);
        assert!(space.on);
        assert_eq!(
            (space.z, space.rotation_x, space.rotation_y),
            (0.25, 30.0, -20.0)
        );
        desktop.undo().unwrap();
        assert_eq!(stored(&desktop).z, 0.0);
        desktop.redo().unwrap();
        // Off keeps the numbers for when it is on again.
        desktop.set_clip_in_3d(false).unwrap();
        assert!(!stored(&desktop).on);
        assert_eq!(stored(&desktop).rotation_x, 30.0);
        desktop.set_clip_in_3d(true).unwrap();
        // Keyed tilt: a key here, another later; between them, halfway.
        desktop
            .toggle_setting_key(super::KeyedSetting::CameraTilt)
            .unwrap();
        desktop.seek(Micros(3_000_000));
        desktop.set_clip_tilt(70.0).unwrap();
        assert!(desktop.setting_keyed(super::KeyedSetting::CameraTilt));
        desktop.seek(Micros(2_000_000));
        let halfway = desktop.clip_space().unwrap().tilt;
        assert!((halfway - 50.0).abs() < 1e-6, "{halfway}");
        // The stored tilt is untouched by the keyed edit.
        assert_eq!(stored(&desktop).rotation_x, 30.0);
        // Turning about a point behind it, one undo step.
        desktop.set_clip_pivot_depth(-0.5).unwrap();
        assert_eq!(stored(&desktop).pivot_z, -0.5);
        assert_eq!(desktop.clip_space().unwrap().pivot_depth, -0.5);
        assert!(desktop.set_clip_pivot_depth(f64::NAN).is_err());
        // Its back hidden, then shown again, each one undo step.
        desktop.set_clip_hide_back(true).unwrap();
        assert!(stored(&desktop).hide_back && desktop.clip_space().unwrap().hide_back);
        desktop.undo().unwrap();
        assert!(!stored(&desktop).hide_back);
        desktop.redo().unwrap();
        // Reset: back on the canvas plane facing on and turning about its
        // own pivot, the tilt keyed back to 0 here, one undo step; still
        // in 3D.
        desktop.reset_clip_space().unwrap();
        let now = desktop.clip_space().unwrap();
        assert!(now.on);
        assert_eq!(
            (now.z, now.tilt, now.turn, now.pivot_depth),
            (0.0, 0.0, 0.0, 0.0)
        );
        desktop.undo().unwrap();
        assert!((desktop.clip_space().unwrap().tilt - 50.0).abs() < 1e-6);
        assert_eq!(stored(&desktop).pivot_z, -0.5);
        // A body: thick with dark sides, then bent and waved, each one
        // undo step; a refused thickness leaves it.
        desktop.set_clip_thickness(0.04, "#202020").unwrap();
        assert_eq!(
            (stored(&desktop).thickness, stored(&desktop).edge.as_str()),
            (0.04, "#202020")
        );
        assert_eq!(desktop.clip_space().unwrap().edge, Some([32, 32, 32]));
        assert!(desktop.set_clip_thickness(-1.0, "").is_err());
        assert_eq!(stored(&desktop).thickness, 0.04);
        desktop.set_clip_bend(45.0).unwrap();
        desktop.set_clip_wave(0.1).unwrap();
        desktop.set_clip_wave_length(0.5).unwrap();
        desktop.set_clip_wave_phase(90.0).unwrap();
        let space = stored(&desktop);
        assert_eq!(
            [space.bend, space.wave, space.wave_length, space.wave_phase],
            [45.0, 0.1, 0.5, 90.0]
        );
        desktop.undo().unwrap();
        assert_eq!(stored(&desktop).wave_phase, 0.0);
        desktop.redo().unwrap();
        // Keyed bend: a key here, another later; between them, halfway,
        // the stored bend untouched.
        desktop
            .toggle_setting_key(super::KeyedSetting::Bend)
            .unwrap();
        desktop.seek(Micros(3_000_000));
        desktop.set_clip_bend(85.0).unwrap();
        desktop.seek(Micros(2_500_000));
        let bend = desktop.clip_space().unwrap().bend;
        assert!(bend > 45.0 && bend < 85.0, "{bend}");
        assert_eq!(stored(&desktop).bend, 45.0);
        assert!(desktop.set_clip_bend(f64::NAN).is_err());
        // A camera has its own panel, not this one.
        desktop.add_camera("camera:cutlass-camera-push-in").unwrap();
        assert_eq!(desktop.clip_space(), None);
        assert!(desktop.set_clip_tilt(10.0).is_err());
    }

    fn backdrop_scale(desktop: &Shell) -> f64 {
        desktop
            .draft()
            .unwrap()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "back")
            .unwrap()
            .uniform_scale
            .value
    }

    #[test]
    fn a_wider_move_grows_the_backdrop_in_the_same_undo_step() {
        let temp = Temp::new();
        let mut desktop = cover_desktop(&temp);
        let back = backdrop_scale;
        // Push In spreads the scene and needs no more.
        desktop.add_camera("camera:cutlass-camera-push-in").unwrap();
        let spread = back(&desktop);
        assert!(spread > 1.0);
        // Orbit Right would show the backdrop's edges: it grows.
        desktop
            .set_camera_move(Some("cutlass-camera-orbit-right"))
            .unwrap();
        let grown = back(&desktop);
        assert!(grown > spread * 1.01, "{spread} {grown}");
        // Back to Push In: nothing shrinks.
        desktop
            .set_camera_move(Some("cutlass-camera-push-in"))
            .unwrap();
        assert_eq!(back(&desktop), grown);
        // One undo takes the move change; one more, the orbit and its
        // growth together.
        desktop.undo().unwrap();
        assert_eq!(back(&desktop), grown);
        desktop.undo().unwrap();
        assert_eq!(back(&desktop), spread);
        assert_eq!(
            desktop.camera().map(|camera| camera.preset),
            Some("cutlass-camera-push-in".to_owned())
        );
    }

    #[test]
    fn moving_the_camera_grows_the_backdrop_once_a_drag_is_let_go() {
        let temp = Temp::new();
        let mut desktop = cover_desktop(&temp);
        desktop.add_camera("camera:cutlass-camera-push-in").unwrap();
        let spread = backdrop_scale(&desktop);
        // Standing off to the side shows an edge: the backdrop grows, and
        // one undo takes both.
        desktop.set_camera_place(0.3, 0.0).unwrap();
        let aside = backdrop_scale(&desktop);
        assert!(aside > spread * 1.01, "{spread} {aside}");
        desktop.undo().unwrap();
        assert_eq!(backdrop_scale(&desktop), spread);
        desktop.redo().unwrap();
        // A held drag out to the far side and back is looked at once let
        // go, from where it ended: nothing more is needed.
        desktop.hold_edits(true);
        desktop.set_camera_place(0.6, 0.0).unwrap();
        desktop.set_camera_place(0.2, 0.0).unwrap();
        assert_eq!(backdrop_scale(&desktop), aside);
        desktop.hold_edits(false);
        assert_eq!(backdrop_scale(&desktop), aside);
        // Let go far out, it grows, in the drag's undo step.
        desktop.hold_edits(true);
        desktop.set_camera_place(0.6, 0.0).unwrap();
        desktop.hold_edits(false);
        let far = backdrop_scale(&desktop);
        assert!(far > aside * 1.01, "{aside} {far}");
        desktop.undo().unwrap();
        assert_eq!(backdrop_scale(&desktop), aside);
        // A key counts as the camera changing too: turned at 3 s, keyed
        // straight at 1 s, it shows an edge as it turns.
        desktop.seek(Micros(1_000_000));
        desktop
            .toggle_setting_key(super::KeyedSetting::CameraPan)
            .unwrap();
        assert_eq!(backdrop_scale(&desktop), aside);
        desktop.seek(Micros(3_000_000));
        desktop.set_camera_pan(8.0).unwrap();
        let turned = backdrop_scale(&desktop);
        assert!(turned > aside * 1.01, "{aside} {turned}");
    }

    #[test]
    fn the_camera_panel_orbits_a_point_ahead_and_turns_about_its_eye_again() {
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        assert_eq!(desktop.camera().unwrap().orbit, 0.0);
        let reach = cutlass_model::CAMERA_REACH;
        desktop.set_camera_orbit(reach).unwrap();
        assert_eq!(desktop.camera().unwrap().orbit, reach);
        let camera = desktop.selected().cloned().unwrap();
        let stored = |desktop: &Shell| {
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| segment.id == camera)
                .unwrap()
                .clip
                .space
                .pivot_z
        };
        assert_eq!(stored(&desktop), -reach);
        // A distance behind the camera is refused and changes nothing.
        assert!(desktop.set_camera_orbit(-1.0).is_err());
        assert!(desktop.set_camera_orbit(f64::NAN).is_err());
        assert_eq!(stored(&desktop), -reach);
        // One undo step each way.
        desktop.undo().unwrap();
        assert_eq!(desktop.camera().unwrap().orbit, 0.0);
        desktop.redo().unwrap();
        desktop.set_camera_orbit(0.0).unwrap();
        assert_eq!(stored(&desktop), 0.0);
    }

    #[test]
    fn a_cameras_own_keys_show_on_the_timeline_and_ease_along_a_curve() {
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        let camera = desktop.selected().cloned().unwrap();
        // Depth keyed at 1 s as it is, then at 3 s half a width back.
        desktop
            .toggle_setting_key(super::KeyedSetting::Depth)
            .unwrap();
        desktop.seek(Micros(3_000_000));
        desktop.set_camera_depth(0.5).unwrap();
        // The keys are on the camera's clip on the timeline.
        assert_eq!(
            desktop.clip_key_times(&camera),
            vec![Micros(1_000_000), Micros(3_000_000)]
        );
        // A quarter of the way between, straight: a quarter there.
        desktop.seek(Micros(1_500_000));
        let straight = desktop.camera().unwrap().pose.z;
        assert!((straight - 0.125).abs() < 1e-9, "{straight}");
        let keys = desktop.setting_keys(super::KeyedSetting::Depth).unwrap();
        assert_eq!(keys.span, Some(Micros(3_000_000)));
        assert_eq!(keys.graph, None);
        // Eased in: not a quarter there yet, and the span names its curve.
        let curve = "Ease In".to_owned();
        desktop
            .ease_setting_keys(super::KeyedSetting::Depth, Some(curve.clone()))
            .unwrap();
        let eased = desktop.camera().unwrap().pose.z;
        assert!((eased - straight).abs() > 0.01, "{eased}");
        assert_eq!(
            desktop
                .setting_keys(super::KeyedSetting::Depth)
                .unwrap()
                .graph,
            Some(curve)
        );
        // The lens eases on its own the same way.
        desktop.seek(Micros(1_000_000));
        desktop
            .toggle_setting_key(super::KeyedSetting::CameraLens)
            .unwrap();
        desktop.seek(Micros(3_000_000));
        desktop.set_camera_lens(100.0).unwrap();
        desktop.seek(Micros(2_000_000));
        assert!((desktop.camera().unwrap().pose.lens - 75.0).abs() < 1e-9);
        // One undo puts the depth back to straight.
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        desktop.seek(Micros(1_500_000));
        assert!((desktop.camera().unwrap().pose.z - straight).abs() < 1e-9);
    }

    #[test]
    fn the_camera_inspector_reads_and_sets_the_cameras_own_pose() {
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        assert_eq!(desktop.panel(), Some(cutlass_editor::Panel::Camera));
        let camera = desktop.camera().unwrap();
        assert_eq!(camera.preset, "cutlass-camera-push-in");
        // The pose leaves the move out: at 1 s Push In has moved the
        // camera, the pose has not.
        assert_eq!(camera.pose, cutlass_model::CameraAt::DEFAULT);
        desktop.set_camera_lens(35.0).unwrap();
        desktop.set_camera_place(0.25, -0.5).unwrap();
        desktop.set_camera_depth(0.4).unwrap();
        desktop.set_camera_tilt(5.0).unwrap();
        desktop.set_camera_pan(-12.0).unwrap();
        desktop.set_camera_roll(3.0).unwrap();
        let pose = desktop.camera().unwrap().pose;
        assert_eq!(
            (
                pose.lens, pose.x, pose.y, pose.z, pose.tilt, pose.pan, pose.roll
            ),
            (35.0, 0.25, -0.5, 0.4, 5.0, -12.0, 3.0)
        );
        desktop
            .set_camera_move(Some("cutlass-camera-orbit-right"))
            .unwrap();
        assert_eq!(
            desktop.camera().unwrap().preset,
            "cutlass-camera-orbit-right"
        );
        desktop.set_camera_move(None).unwrap();
        assert_eq!(desktop.camera().unwrap().preset, "");
        assert!(
            desktop
                .set_camera_move(Some("cutlass-camera-spin"))
                .is_err()
        );
        assert!(desktop.set_camera_lens(0.0).is_err());
        // Each reset is one undo step.
        desktop.reset_camera_position().unwrap();
        desktop.reset_camera_turn().unwrap();
        let pose = desktop.camera().unwrap().pose;
        assert_eq!(
            (
                pose.x, pose.y, pose.z, pose.tilt, pose.pan, pose.roll, pose.lens
            ),
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 35.0)
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.camera().unwrap().pose.pan, -12.0);
        assert_eq!(desktop.camera().unwrap().pose.z, 0.0);
        desktop.undo().unwrap();
        assert_eq!(desktop.camera().unwrap().pose.z, 0.4);
        // Not a camera: the camera edits are refused.
        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.camera().is_none());
        assert!(desktop.set_camera_depth(1.0).is_err());
    }

    #[test]
    fn the_camera_inspector_sets_and_keys_what_the_camera_keeps_sharp() {
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        let focus = |desktop: &Shell| desktop.camera().unwrap().focus;
        desktop.set_camera_blur(0.5).unwrap();
        desktop.set_camera_focus(-0.4).unwrap();
        assert_eq!(
            focus(&desktop),
            cutlass_model::CameraFocus {
                depth: -0.4,
                blur: 0.5
            }
        );
        assert!(desktop.set_camera_blur(1.5).is_err());
        // Keyed, a pull of focus: halfway between two keys, halfway there.
        desktop
            .toggle_setting_key(super::KeyedSetting::CameraFocus)
            .unwrap();
        desktop.seek(Micros(3_000_000));
        desktop.set_camera_focus(-1.2).unwrap();
        desktop.seek(Micros(2_000_000));
        assert!((focus(&desktop).depth + 0.8).abs() < 1e-9);
        assert_eq!(focus(&desktop).blur, 0.5, "the blur, not keyed, kept");
        // The reset is one step: the key here back to the canvas plane, and
        // everything sharp.
        desktop.reset_camera_focus().unwrap();
        assert_eq!(
            focus(&desktop),
            cutlass_model::CameraFocus {
                depth: 0.0,
                blur: 0.0
            }
        );
        desktop.undo().unwrap();
        assert!((focus(&desktop).depth + 0.8).abs() < 1e-9);
        assert_eq!(focus(&desktop).blur, 0.5);
        // The iris shapes it: six blades, a count no iris has refused, and
        // the reset back to round in the same step.
        desktop.set_camera_blades(6).unwrap();
        assert_eq!(desktop.camera().unwrap().blades, 6);
        assert!(desktop.set_camera_blades(2).is_err());
        assert_eq!(desktop.camera().unwrap().blades, 6);
        desktop.reset_camera_focus().unwrap();
        assert_eq!(desktop.camera().unwrap().blades, 0);
        assert_eq!(focus(&desktop).blur, 0.0);
        desktop.undo().unwrap();
        assert_eq!(desktop.camera().unwrap().blades, 6);
    }

    #[test]
    fn a_mask_on_a_picture_in_3d_has_its_handles_where_the_camera_shows_it() {
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        let picture = SegmentId::new("picture");
        assert!(desktop.space_place(&picture).is_some(), "in 3D");
        desktop.select(Some(picture));
        desktop
            .add_mask(
                false,
                cutlass_effects::Mask::new(cutlass_effects::MaskShape::Rectangle),
                None,
            )
            .unwrap();
        let mask = desktop.focused_mask().expect("in hand");
        let frame = desktop.mask_frame().expect("a frame in 3D");
        let frame = cutlass_editor::ClipFrame(frame);
        let handles = cutlass_editor::mask_handles(&mask, &frame).expect("handles");
        // Its middle is the picture's own middle where it is drawn.
        let middle = frame.clip(handles.middle.0, handles.middle.1).unwrap();
        assert!(middle.0.abs() < 1e-6 && middle.1.abs() < 1e-6, "{middle:?}");
    }

    #[test]
    fn the_scene_map_moves_a_clip_and_the_camera_in_depth_one_step_a_drag() {
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        let camera = desktop.selected().cloned().unwrap();
        let picture = SegmentId::new("picture");
        // The camera put the flat picture in 3D; the map shows both.
        let map = desktop.scene_map(cutlass_editor::MapView::Top).unwrap();
        assert_eq!(map.camera.segment_id.as_ref(), Some(&camera));
        let start = desktop.space_place(&picture).unwrap();
        let before = desktop.draft().unwrap().clone();
        // A drag: three moves while held, one undo step.
        desktop.hold_edits(true);
        for step in 1..=3 {
            let by = f64::from(step) * 0.1;
            desktop
                .place_in_space(&picture, start[0] + by, start[1] - by)
                .unwrap();
        }
        desktop.hold_edits(false);
        assert_eq!(desktop.selected(), Some(&picture), "the press picks it");
        let moved = desktop.space_place(&picture).unwrap();
        assert!((moved[0] - start[0] - 0.3).abs() < 1e-9);
        assert!((moved[1] - start[1] + 0.3).abs() < 1e-9);
        desktop.undo().unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks,
            before.tracks,
            "one undo step"
        );
        // The camera moves by its own pose; its height stays.
        desktop.select(Some(camera.clone()));
        desktop.set_camera_place(0.0, 0.2).unwrap();
        desktop.place_in_space(&camera, -0.4, 0.6).unwrap();
        let pose = desktop.camera().unwrap().pose;
        assert_eq!((pose.x, pose.y, pose.z), (-0.4, 0.2, 0.6));
        assert_eq!(desktop.space_place(&camera), Some([-0.4, 0.6]));
        // A flat clip is not in the scene.
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert!(desktop.space_place(&picture).is_none());
        assert!(desktop.place_in_space(&picture, 0.0, 0.0).is_err());
    }

    #[test]
    fn from_the_side_the_map_moves_a_clip_and_the_camera_up_and_in_depth() {
        use cutlass_editor::MapView;
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        let camera = desktop.selected().cloned().unwrap();
        let picture = SegmentId::new("picture");
        let map = desktop.scene_map(MapView::Side).unwrap();
        assert_eq!(map.view, MapView::Side);
        assert_eq!(map.camera.segment_id.as_ref(), Some(&camera));
        let (width, height) = cutlass_editor::canvas_size(desktop.draft().unwrap());
        let tall = height / width;
        // From the side a clip stands at its depth and up the canvas.
        let top = desktop.space_place(&picture).unwrap();
        let start = desktop.scene_place(&picture, MapView::Side).unwrap();
        assert!((start[0] - top[1]).abs() < 1e-12);
        // Up the map by a tenth of a half width, and nearer by 0.2.
        desktop
            .place_in_scene(&picture, MapView::Side, [start[0] + 0.2, start[1] - 0.1])
            .unwrap();
        let segment = desktop.selected_segment().unwrap();
        assert_eq!(segment.id, picture, "the press picks it");
        assert!((segment.clip.space.z - start[0] - 0.2).abs() < 1e-9);
        // Stored in half canvas heights: up 0.1 half widths is 0.1 / tall.
        assert!((segment.clip.transform.y - (-start[1] + 0.1) / tall).abs() < 1e-9);
        // Across is kept.
        assert!((desktop.space_place(&picture).unwrap()[0] - top[0]).abs() < 1e-12);
        // One undo step.
        desktop.undo().unwrap();
        assert_eq!(desktop.scene_place(&picture, MapView::Side), Some(start));
        // The camera rises by its own pose; across stays.
        desktop.select(Some(camera.clone()));
        desktop.set_camera_place(0.3, 0.0).unwrap();
        desktop
            .place_in_scene(&camera, MapView::Side, [0.5, -0.45])
            .unwrap();
        let pose = desktop.camera().unwrap().pose;
        assert!((pose.x - 0.3).abs() < 1e-12 && (pose.z - 0.5).abs() < 1e-12);
        assert!((pose.y - 0.45 / tall).abs() < 1e-9, "{}", pose.y);
    }

    #[test]
    fn a_keyed_depth_on_a_clip_is_keyed_from_the_map() {
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        let picture = SegmentId::new("picture");
        desktop.select(Some(picture.clone()));
        desktop
            .toggle_setting_key(super::KeyedSetting::Depth)
            .unwrap();
        desktop.seek(Micros(3_000_000));
        let start = desktop.space_place(&picture).unwrap();
        desktop
            .place_in_space(&picture, start[0], start[1] - 0.5)
            .unwrap();
        assert!((desktop.space_place(&picture).unwrap()[1] - (start[1] - 0.5)).abs() < 1e-9);
        desktop.seek(Micros(1_000_000));
        assert!((desktop.space_place(&picture).unwrap()[1] - start[1]).abs() < 1e-9);
    }

    #[test]
    fn a_keyed_camera_value_is_keyed_where_the_playhead_is() {
        let temp = Temp::new();
        let mut desktop = camera_desktop(&temp);
        // Key the depth at 1 s, then at 3 s set it: a second key, the first
        // kept.
        desktop
            .toggle_setting_key(super::KeyedSetting::Depth)
            .unwrap();
        desktop.seek(Micros(3_000_000));
        desktop.set_camera_depth(-0.6).unwrap();
        assert_eq!(desktop.camera().unwrap().pose.z, -0.6);
        desktop.seek(Micros(1_000_000));
        assert_eq!(desktop.camera().unwrap().pose.z, 0.0);
        let keys = desktop.setting_keys(super::KeyedSetting::Depth).unwrap();
        assert_eq!(keys.times.len(), 2);
        // Only the depth is keyed; the lens and tilt still set the clip.
        assert!(
            desktop
                .setting_keys(super::KeyedSetting::CameraLens)
                .is_none_or(|keys| keys.times.is_empty())
        );
        desktop.set_camera_tilt(7.0).unwrap();
        desktop.seek(Micros(3_000_000));
        assert_eq!(desktop.camera().unwrap().pose.tilt, 7.0);
        // The lens keys too, and reads between its keys.
        desktop.seek(Micros(1_000_000));
        desktop
            .toggle_setting_key(super::KeyedSetting::CameraLens)
            .unwrap();
        desktop.seek(Micros(3_000_000));
        desktop.set_camera_lens(100.0).unwrap();
        desktop.seek(Micros(2_000_000));
        let lens = desktop.camera().unwrap().pose.lens;
        assert!(lens > 50.0 && lens < 100.0, "{lens}");
    }

    #[test]
    fn hsl_and_wheels_are_set_on_a_picture() {
        use cutlass_effects::{Wheel, WheelSetting};
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        desktop.set_hsl(4, [0.2, -0.5, 0.0]).unwrap();
        desktop
            .set_wheel(
                Wheel::Gain,
                WheelSetting {
                    x: 3.0,
                    y: 4.0,
                    luma: 0.1,
                },
            )
            .unwrap();
        let grade = desktop.inspection().unwrap().grade;
        assert_eq!(grade.hsl[4], [0.2, -0.5, 0.0]);
        let gain = grade.wheel(Wheel::Gain);
        assert!((gain.x - 0.6).abs() < 1e-6 && (gain.y - 0.8).abs() < 1e-6);
        assert!(desktop.set_hsl(9, [0.1, 0.0, 0.0]).is_err());
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert!(desktop.inspection().unwrap().grade.is_identity());
    }

    #[test]
    fn each_hsl_slider_and_wheel_part_keys_on_its_own() {
        use super::KeyedSetting;
        use cutlass_effects::{Wheel, WheelSetting};
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        let saturation = KeyedSetting::Hsl(3, 1);
        let ring = KeyedSetting::WheelLuma(Wheel::Gain);
        desktop.toggle_setting_key(saturation).unwrap();
        desktop.toggle_setting_key(ring).unwrap();
        desktop.seek(Micros(800_000));
        desktop.set_hsl(3, [0.0, 0.8, 0.0]).unwrap();
        let wheel = |luma| WheelSetting {
            x: 0.0,
            y: 0.0,
            luma,
        };
        desktop.set_wheel(Wheel::Gain, wheel(0.4)).unwrap();
        // Not keyed: stored all along the clip.
        desktop.set_hsl(3, [0.5, 0.8, 0.0]).unwrap();
        let times = |desktop: &Shell, setting| desktop.setting_keys(setting).unwrap().times;
        assert_eq!(times(&desktop, saturation).len(), 2);
        assert_eq!(times(&desktop, ring).len(), 2);
        for other in [
            KeyedSetting::Hsl(3, 0),
            KeyedSetting::Hsl(3, 2),
            KeyedSetting::Hsl(0, 1),
            KeyedSetting::WheelPuck(Wheel::Gain),
            KeyedSetting::WheelLuma(Wheel::Lift),
        ] {
            assert!(times(&desktop, other).is_empty(), "{other:?}");
        }
        desktop.seek(Micros(400_000));
        let grade = desktop.inspection().unwrap().grade;
        assert!((grade.hsl[3][1] - 0.4).abs() < 1e-6);
        assert!((grade.hsl[3][0] - 0.5).abs() < 1e-6);
        assert!((grade.wheel(Wheel::Gain).luma - 0.2).abs() < 1e-6);
    }

    #[test]
    fn a_subtitle_file_becomes_captions_on_a_new_lane_in_one_undo_step() {
        let temp = Temp::new();
        Folder::new(Draft::empty("draft")).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let lanes = desktop.draft().unwrap().tracks.len();
        // A byte order mark and Windows line ends, as many tools write.
        let srt = temp.path.join("Talk.SRT");
        std::fs::write(
            &srt,
            "\u{feff}1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\n\r\n2\r\n00:00:03,000 --> 00:00:04,500\r\nBye now\r\n",
        )
        .unwrap();
        desktop.import_captions(&srt).unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), lanes + 1);
        let lane = draft
            .tracks
            .iter()
            .find(|track| track.flag == cutlass_model::TrackFlag::TextSubtitle)
            .expect("subtitle lane");
        let targets: Vec<_> = lane.segments.iter().map(|s| s.target.clone()).collect();
        assert_eq!(
            targets,
            [
                TimeRange::new(1_000_000, 1_000_000),
                TimeRange::new(3_000_000, 1_500_000)
            ]
        );
        let texts: Vec<_> = draft
            .materials
            .texts
            .iter()
            .map(|text| text.content.as_str())
            .collect();
        assert_eq!(texts, ["Hello", "Bye now"]);
        assert_eq!(desktop.notice(), "Added 2 captions from Talk.SRT");
        // Timed lyrics too, each line until the next.
        let lrc = temp.path.join("song.lrc");
        std::fs::write(&lrc, "[ti:Song]\n[00:00.50]la\n[00:02.00]di\n").unwrap();
        desktop.import_captions(&lrc).unwrap();
        assert_eq!(desktop.draft().unwrap().tracks.len(), lanes + 2);
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks.len(), lanes);
        assert!(desktop.draft().unwrap().materials.texts.is_empty());
    }

    #[test]
    fn a_subtitle_file_that_does_not_read_is_refused_and_changes_nothing() {
        let temp = Temp::new();
        Folder::new(Draft::empty("draft")).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let before = desktop.draft().unwrap().clone();
        let text = temp.path.join("notes.txt");
        std::fs::write(&text, "00:00:01,000 --> 00:00:02,000\nx\n").unwrap();
        let refused = desktop.import_captions(&text).unwrap_err().to_string();
        assert!(refused.contains("not an SRT or LRC file"), "{refused}");
        let broken = temp.path.join("broken.srt");
        std::fs::write(&broken, "1\nhello\n").unwrap();
        let refused = desktop.import_captions(&broken).unwrap_err().to_string();
        assert!(refused.contains("could not be read"), "{refused}");
        let missing = temp.path.join("gone.srt");
        assert!(desktop.import_captions(&missing).is_err());
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    #[test]
    fn a_lut_file_is_loaded_weakened_and_taken_off() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        let bad = temp.path.join("bad.cube");
        std::fs::write(&bad, "LUT_3D_SIZE 3\n0 0 0\n").unwrap();
        let refused = desktop.load_lut(&bad).unwrap_err().to_string();
        assert!(refused.contains("not 27"), "{refused}");
        assert!(desktop.set_lut_strength(0.5).is_err());
        let good = temp.path.join("Warm film.cube");
        std::fs::write(
            &good,
            "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
        )
        .unwrap();
        desktop.load_lut(&good).unwrap();
        assert_eq!(
            desktop.inspection().unwrap().lut,
            Some(("Warm film".to_owned(), 1.0))
        );
        desktop.set_lut_strength(0.5).unwrap();
        assert_eq!(
            desktop.inspection().unwrap().lut,
            Some(("Warm film".to_owned(), 0.5))
        );
        desktop.remove_lut().unwrap();
        assert_eq!(desktop.inspection().unwrap().lut, None);
        desktop.undo().unwrap();
        assert_eq!(
            desktop
                .inspection()
                .unwrap()
                .lut
                .map(|(_, strength)| strength),
            Some(0.5)
        );
    }

    #[test]
    fn a_picture_changes_opacity_and_a_sound_does_not() {
        let mut bare = shell();
        assert!(!bare.place_enabled());
        assert_eq!(
            bare.set_opacity(0.5).unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 1_000_000));
        picture.clip.rotation = 90.0;
        picture.clip.flip.horizontal = true;
        draft.tracks[0].segments.push(picture);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("tone");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 500_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 500_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(None);
        assert_eq!(
            desktop.set_opacity(0.5).unwrap_err().to_string(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.place_enabled());
        assert_eq!(
            desktop.set_opacity(0.5).unwrap_err().to_string(),
            "an opacity belongs on a picture"
        );

        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.place_enabled());
        assert_eq!(desktop.inspection().unwrap().opacity, 1.0);
        desktop.set_opacity(0.5).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.opacity, 0.5);
        assert_eq!(inspection.rotation, 90.0);
        assert_eq!(inspection.scale_x, 1.0);
        assert!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .clip
                .flip
                .horizontal
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().opacity, 1.0);
        desktop.set_opacity(0.0).unwrap();
        assert_eq!(desktop.inspection().unwrap().opacity, 0.0);
        assert_eq!(
            desktop.set_opacity(1.1).unwrap_err().to_string(),
            "the opacity must be from zero to one"
        );
        assert_eq!(desktop.inspection().unwrap().opacity, 0.0);

        // A move blur is the picture's too, in frames of its travel.
        assert_eq!(desktop.inspection().unwrap().move_blur, 0.0);
        desktop.set_move_blur(1.5).unwrap();
        assert_eq!(desktop.inspection().unwrap().move_blur, 1.5);
        assert_eq!(
            desktop.set_move_blur(4.5).unwrap_err().to_string(),
            "the move blur must be from zero to four frames"
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().move_blur, 0.0);
        desktop.select(Some(SegmentId::new("tone")));
        assert_eq!(
            desktop.set_move_blur(1.0).unwrap_err().to_string(),
            "a move blur belongs on a picture"
        );
        desktop.select(Some(SegmentId::new("picture")));

        // A track matte names another picture clip, not a sound.
        let choices: Vec<SegmentId> = desktop
            .matte_choices()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(choices, [SegmentId::new("caption")]);
        assert_eq!(desktop.track_matte(), None);
        desktop
            .set_matte(
                Some(SegmentId::new("caption")),
                cutlass_model::MatteMode::Luma,
                true,
            )
            .unwrap();
        assert_eq!(
            desktop.track_matte(),
            Some((
                SegmentId::new("caption"),
                cutlass_model::MatteMode::Luma,
                true
            ))
        );
        assert_eq!(
            desktop
                .set_matte(
                    Some(SegmentId::new("tone")),
                    cutlass_model::MatteMode::Alpha,
                    false
                )
                .unwrap_err()
                .to_string(),
            "a matte must be another picture clip on this timeline"
        );
        desktop
            .set_matte(None, cutlass_model::MatteMode::Alpha, false)
            .unwrap();
        assert_eq!(desktop.track_matte(), None);
        desktop.undo().unwrap();
        assert!(desktop.track_matte().is_some());
        desktop.undo().unwrap();
        assert_eq!(desktop.track_matte(), None);

        let main = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(main, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.set_opacity(1.0).unwrap_err().to_string(),
            "the track is locked"
        );
        assert_eq!(desktop.inspection().unwrap().opacity, 0.0);

        desktop.select(Some(SegmentId::new("caption")));
        assert!(desktop.place_enabled());
        desktop.set_opacity(0.25).unwrap();
        assert_eq!(desktop.inspection().unwrap().opacity, 0.25);
    }

    const SAMPLE_TTF: &[u8] = include_bytes!("../../../crates/font/fixtures/sample.ttf");
    const GRAY_OTF: &[u8] = include_bytes!("../../../crates/font/fixtures/gray-strike.otf");

    /// A project with one title, "AA" in the sample face, picked.
    fn one_letter_title(temp: &Temp) -> Shell {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 320;
        draft.canvas_config.height = 180;
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("title"),
            content: "A".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words
            .segments
            .push(Segment::new("title", "title", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(words);
        draft.materials.texts[0].content = "AA".to_owned();
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.use_faces(vec![("sample.ttf", SAMPLE_TTF.to_vec())]);
        desktop.select(Some(SegmentId::new("title")));
        desktop.set_text_size(48.0).unwrap();
        desktop
    }

    #[test]
    fn bold_underline_and_italic_change_the_drawn_letters() {
        let temp = Temp::new();
        let mut desktop = one_letter_title(&temp);
        let plain = digest(&desktop.preview_bytes().unwrap().rgba);
        let mut seen = vec![plain];
        for pattern in [
            cutlass_session::TextPattern {
                bold: true,
                ..Default::default()
            },
            cutlass_session::TextPattern {
                bold: true,
                underline: true,
                ..Default::default()
            },
            cutlass_session::TextPattern {
                bold: true,
                underline: true,
                italic: true,
            },
        ] {
            desktop.set_text_pattern(pattern).unwrap();
            let now = digest(&desktop.preview_bytes().unwrap().rgba);
            assert!(!seen.contains(&now), "{pattern:?} draws something new");
            seen.push(now);
        }
        for _ in 0..3 {
            desktop.undo().unwrap();
        }
        assert_eq!(digest(&desktop.preview_bytes().unwrap().rgba), plain);
    }

    #[test]
    fn the_vertical_alignments_stand_a_title_in_a_column() {
        let temp = Temp::new();
        let mut desktop = one_letter_title(&temp);
        let across = digest(&desktop.preview_bytes().unwrap().rgba);
        let title = SegmentId::new("title");
        let wide = desktop.stage_box(&title).unwrap();
        desktop.set_text_align(3).unwrap();
        assert_eq!(desktop.inspection().unwrap().text_align, 3);
        let text = &desktop.draft().unwrap().materials.texts[0];
        assert_eq!((text.typesetting, text.line_max_width), (1, 180.0));
        assert_ne!(digest(&desktop.preview_bytes().unwrap().rgba), across);
        let tall = desktop.stage_box(&title).unwrap();
        // The column is taller than it is wide, and taller and narrower
        // than the line was. The line's box is as tall as a line of text,
        // so two short letters across are not wider than that.
        assert!(tall.height > tall.width, "{tall:?}");
        assert!(
            tall.height > wide.height && tall.width < wide.width,
            "{wide:?} {tall:?}"
        );
        for alignment in [4, 5] {
            desktop.set_text_align(alignment).unwrap();
            assert_eq!(desktop.inspection().unwrap().text_align, alignment);
        }
        assert!(desktop.set_text_align(6).is_err());
        for _ in 0..3 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.inspection().unwrap().text_align, 0);
        assert_eq!(desktop.draft().unwrap().materials.texts[0].typesetting, 0);
        assert_eq!(digest(&desktop.preview_bytes().unwrap().rgba), across);
    }

    #[test]
    fn a_preset_gives_the_whole_look_in_one_step() {
        let temp = Temp::new();
        let mut desktop = one_letter_title(&temp);
        let plain = desktop.draft().unwrap().materials.texts[0].clone();
        let shown = digest(&desktop.preview_bytes().unwrap().rgba);
        let pick = |name: &str| {
            cutlass_editor::TEXT_PRESETS
                .iter()
                .position(|preset| preset.name == name)
                .unwrap()
        };
        desktop.set_text_preset(pick("Pop")).unwrap();
        let text = &desktop.draft().unwrap().materials.texts[0];
        assert_eq!(text.text_color, "#FF6A9A");
        assert_eq!(text.border_color, "#FFFFFF");
        assert!(text.border_width > 0.0 && text.has_shadow);
        assert_eq!(text.shadow_color, "#000000");
        assert_ne!(digest(&desktop.preview_bytes().unwrap().rgba), shown);
        // A box look takes the outline and shadow off.
        desktop.set_text_preset(pick("Paper box")).unwrap();
        let text = &desktop.draft().unwrap().materials.texts[0];
        assert_eq!(text.background_color, "#FFFFFF");
        assert!(!text.has_shadow && text.border_color.is_empty());
        desktop.undo().unwrap();
        assert_eq!(
            desktop.draft().unwrap().materials.texts[0].text_color,
            "#FF6A9A"
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().materials.texts[0], plain);
        assert!(desktop.set_text_preset(99).is_err());
    }

    #[test]
    fn a_keyed_text_color_blends_between_its_keys() {
        let temp = Temp::new();
        let mut desktop = one_letter_title(&temp);
        let color = super::KeyedSetting::TextColor;
        desktop.set_text_color("#FF0000").unwrap();
        assert!(!desktop.setting_keyed(color));
        desktop.toggle_setting_key(color).unwrap();
        assert!(desktop.setting_keyed(color));
        desktop.seek(Micros(800_000));
        // With keys, a new color keys at the playhead and leaves the rest.
        desktop.set_text_color("#0000FF").unwrap();
        assert_eq!(
            desktop.draft().unwrap().materials.texts[0].text_color,
            "#FF0000"
        );
        assert_eq!(desktop.setting_keys(color).unwrap().times.len(), 2);
        desktop.seek(Micros(400_000));
        assert_eq!(desktop.inspection().unwrap().text_color, "#800080");
        let middle = digest(&desktop.preview_bytes().unwrap().rgba);
        desktop.seek(Micros(0));
        assert_ne!(digest(&desktop.preview_bytes().unwrap().rgba), middle);
        desktop.step_setting_key(color, true);
        assert_eq!(desktop.playhead(), Micros(800_000));
        assert_eq!(desktop.inspection().unwrap().text_color, "#0000FF");
        // The diamond takes the key under the playhead off.
        desktop.toggle_setting_key(color).unwrap();
        assert_eq!(desktop.setting_keys(color).unwrap().times.len(), 1);
        for _ in 0..3 {
            desktop.undo().unwrap();
        }
        assert!(!desktop.setting_keyed(color));
    }

    #[test]
    fn a_saved_preset_is_kept_for_every_project_and_gives_its_look() {
        let temp = Temp::new();
        let file = temp.path.join("home").join("Presets").join("text.json");
        let mut desktop = one_letter_title(&temp);
        desktop.keep_presets_file(file.clone());
        assert!(desktop.saved_looks().is_empty());
        desktop.set_text_color("#00FF00").unwrap();
        desktop
            .set_text_pattern(cutlass_session::TextPattern {
                bold: true,
                ..Default::default()
            })
            .unwrap();
        desktop.set_text_align(4).unwrap();
        desktop.set_text_outline("#000000", 0.1).unwrap();
        desktop.set_text_curve(true, -90.0).unwrap();
        desktop
            .set_text_background_box(true, 0.2, 0.1, 0.0, 0.3)
            .unwrap();
        desktop.set_text_glow_rays(true).unwrap();
        desktop.save_text_preset().unwrap();
        assert_eq!(desktop.saved_looks()[0].name, "Preset 1");
        assert!(file.exists());
        let saved = desktop.draft().unwrap().materials.texts[0].clone();

        // Another window reads it, and a plain title takes the whole look
        // in one step.
        let other = Temp::new();
        let mut plain = one_letter_title(&other);
        plain.keep_presets_file(file.clone());
        assert_eq!(plain.saved_looks(), desktop.saved_looks());
        let before = plain.draft().unwrap().materials.texts[0].clone();
        plain.set_saved_preset(0).unwrap();
        let text = &plain.draft().unwrap().materials.texts[0];
        assert_eq!(text.text_color, saved.text_color);
        assert_eq!(text.bold_width, saved.bold_width);
        assert_eq!((text.alignment, text.typesetting), (4, 1));
        assert_eq!(
            (text.border_color.as_str(), text.border_width),
            ("#000000", 0.1)
        );
        assert_eq!((text.curve_on, text.curve), (true, -90.0));
        assert!(text.background_lines);
        assert_eq!(text.background_offset_y, 0.3);
        let look = plain.text_look().unwrap();
        assert!(look.glow_rays && look.glow_color == "#FFFFFF");
        assert_eq!(text.content, before.content);
        plain.undo().unwrap();
        assert_eq!(plain.draft().unwrap().materials.texts[0], before);
        assert!(plain.set_saved_preset(5).is_err());

        plain.delete_text_preset(0).unwrap();
        assert!(plain.saved_looks().is_empty());
        let mut again = shell();
        again.keep_presets_file(file);
        assert!(again.saved_looks().is_empty());
    }

    #[test]
    fn a_face_changes_the_drawn_letters() {
        let mut bare = shell();
        assert_eq!(
            bare.cycle_text_font().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 320;
        draft.canvas_config.height = 180;
        draft.materials.videos.push(MaterialVideo::new("picture"));
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "A".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.use_faces(vec![
            ("sample.ttf", SAMPLE_TTF.to_vec()),
            ("gray.otf", GRAY_OTF.to_vec()),
        ]);
        desktop.select(Some(SegmentId::new("picture")));
        assert_eq!(
            desktop.cycle_text_font().unwrap_err().to_string(),
            "a text style belongs on text"
        );

        desktop.select(Some(SegmentId::new("caption")));
        desktop.set_text_size(48.0).unwrap();
        assert_eq!(desktop.inspection().unwrap().font, "sample.ttf");
        let sized = desktop.preview_bytes().unwrap();
        desktop.cycle_text_font().unwrap();
        assert_eq!(desktop.inspection().unwrap().font, "gray.otf");
        assert_eq!(desktop.inspection().unwrap().text_size, 48.0);
        assert_eq!(desktop.draft().unwrap().materials.texts[0].content, "A");
        let other = desktop.preview_bytes().unwrap();
        assert_ne!(digest(&sized.rgba), digest(&other.rgba));
        desktop.set_text_size(48.0).unwrap();
        assert_eq!(desktop.inspection().unwrap().font, "gray.otf");
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().font, "sample.ttf");
        assert_eq!(
            digest(&desktop.preview_bytes().unwrap().rgba),
            digest(&sized.rgba)
        );

        desktop.use_face("sample.ttf", SAMPLE_TTF.to_vec());
        let revision = desktop.revision();
        desktop.cycle_text_font().unwrap();
        assert_eq!(desktop.revision(), revision);

        let lane = desktop.draft().unwrap().tracks[1].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.cycle_text_font().unwrap_err().to_string(),
            "the track is locked"
        );
    }

    #[test]
    fn a_text_clip_changes_size_color_and_alignment() {
        let mut bare = shell();
        assert_eq!(
            bare.set_text_size(48.0).unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "A".to_owned(),
            words: cutlass_model::WordColumns {
                text: vec!["A".to_owned()],
                start_time: vec![0],
                end_time: vec![100],
                ..cutlass_model::WordColumns::default()
            },
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        // The face comes first: opening sets a caption with no font file in it.
        desktop.use_face("sample.ttf", SAMPLE_TTF.to_vec());
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(None);
        assert_eq!(
            desktop.set_text_color("#FFFFFF").unwrap_err().to_string(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("picture")));
        assert_eq!(
            desktop.set_text_size(48.0).unwrap_err().to_string(),
            "a text style belongs on text"
        );

        desktop.select(Some(SegmentId::new("caption")));
        let before = desktop.preview_bytes().unwrap();
        desktop.set_text_size(64.0).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.text_size, 64.0);
        assert_eq!(inspection.text.as_deref(), Some("A"));
        assert_eq!(inspection.words.text, ["A"]);
        assert_eq!(
            desktop.draft().unwrap().materials.texts[0].font_path,
            "sample.ttf"
        );
        let sized = desktop.preview_bytes().unwrap();
        assert_ne!(digest(&before.rgba), digest(&sized.rgba));

        desktop.set_text_color("#00FF00").unwrap();
        assert_eq!(desktop.inspection().unwrap().text_color, "#00FF00");
        let colored = desktop.preview_bytes().unwrap();
        assert_ne!(digest(&sized.rgba), digest(&colored.rgba));

        desktop.cycle_text_align().unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.text_align, 1);
        assert_eq!(
            desktop.draft().unwrap().materials.texts[0].line_max_width,
            1920.0
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().text_align, 0);
        assert_eq!(
            desktop.set_text_size(0.0).unwrap_err().to_string(),
            "the text size must be greater than zero and at most 512"
        );
        assert_eq!(
            desktop.set_text_color("#gg0000").unwrap_err().to_string(),
            "the text color is not a hex color"
        );
        assert_eq!(desktop.inspection().unwrap().text_size, 64.0);
        assert_eq!(desktop.inspection().unwrap().words.text, ["A"]);

        let lane = desktop.draft().unwrap().tracks[1].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.cycle_text_align().unwrap_err().to_string(),
            "the track is locked"
        );
        assert_eq!(desktop.inspection().unwrap().text_align, 0);
    }

    #[test]
    fn text_spacing_opens_the_gaps_between_letters_and_lines() {
        let mut bare = shell();
        assert_eq!(
            bare.set_letter_spacing(1.0).unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "AA".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.use_face("sample.ttf", SAMPLE_TTF.to_vec());
        desktop.select(Some(SegmentId::new("picture")));
        assert_eq!(
            desktop.set_line_spacing(0.5).unwrap_err().to_string(),
            "a text style belongs on text"
        );

        desktop.select(Some(SegmentId::new("caption")));
        desktop.set_text_size(64.0).unwrap();
        let fitted = desktop.preview_bytes().unwrap();
        desktop.set_letter_spacing(1.0).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.letter_spacing, 1.0);
        assert_eq!(inspection.line_spacing, 0.0);
        assert_eq!(inspection.text_size, 64.0);
        let opened = desktop.preview_bytes().unwrap();
        assert_ne!(digest(&fitted.rgba), digest(&opened.rgba));
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().letter_spacing, 0.0);
        assert_eq!(
            desktop.set_letter_spacing(4.1).unwrap_err().to_string(),
            "letter spacing must be from -1 to 4"
        );
        assert_eq!(
            desktop.set_line_spacing(-1.0).unwrap_err().to_string(),
            "line spacing must be greater than -1 and at most 4"
        );
        assert_eq!(desktop.inspection().unwrap().letter_spacing, 0.0);

        desktop.set_text("A\nA".to_owned()).unwrap();
        let stacked = desktop.preview_bytes().unwrap();
        desktop.set_line_spacing(1.0).unwrap();
        assert_eq!(desktop.inspection().unwrap().line_spacing, 1.0);
        assert_eq!(desktop.inspection().unwrap().text.as_deref(), Some("A\nA"));
        let spaced = desktop.preview_bytes().unwrap();
        assert_ne!(digest(&stacked.rgba), digest(&spaced.rgba));

        let lane = desktop.draft().unwrap().tracks[1].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.set_letter_spacing(0.5).unwrap_err().to_string(),
            "the track is locked"
        );
        assert_eq!(desktop.inspection().unwrap().line_spacing, 1.0);
    }

    #[test]
    fn the_frame_rate_steps_the_playhead_and_drop_frame_labels_the_clock() {
        let mut bare = shell();
        assert_eq!(
            bare.cycle_frame_rate().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert_eq!(desktop.frame_rate_label(), "30 fps");
        desktop.seek(Micros(0));
        desktop.step_frame(1).unwrap();
        assert_eq!(desktop.playhead(), Micros(33_334));
        desktop.seek(Micros(0));
        desktop.cycle_frame_rate().unwrap();
        assert_eq!(desktop.frame_rate_label(), "50 fps");
        assert!(!desktop.drop_frame_available());
        desktop.step_frame(1).unwrap();
        assert_eq!(desktop.playhead(), Micros(20_000));
        assert_eq!(desktop.draft().unwrap().canvas_config.width, 2);

        desktop.cycle_frame_rate().unwrap();
        assert_eq!(desktop.frame_rate_label(), "59.94 fps");
        assert!(desktop.drop_frame_available());
        assert!(desktop.drop_frame_enabled());
        assert_eq!(desktop.timecode_at(Micros(1_000_000)), "00:00:00;59");
        desktop.toggle_drop_frame().unwrap();
        assert_eq!(desktop.frame_rate_label(), "59.94 fps");
        assert_eq!(desktop.timecode_at(Micros(1_000_000)), "00:00:00:59");
        desktop.undo().unwrap();
        assert!(desktop.drop_frame_enabled());
        desktop.undo().unwrap();
        assert_eq!(desktop.frame_rate_label(), "50 fps");
        assert!(!desktop.drop_frame_enabled());

        let lane = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        desktop.cycle_frame_rate().unwrap();
        assert_eq!(desktop.frame_rate_label(), "59.94 fps");
    }

    /// Three stills on the main row and a fourth on a locked row, with the
    /// first selected.
    fn three_stills() -> (Shell, Temp) {
        let temp = Temp::new();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("still");
        video.path = picture.display().to_string();
        video.duration = Micros(1_000_000);
        draft.materials.videos.push(video);
        for (index, id) in ["a", "b", "c"].into_iter().enumerate() {
            let start = i64::try_from(index).unwrap() * 1_000_000;
            let mut segment = Segment::new(id, "still", TimeRange::new(start, 1_000_000));
            segment.source_range = Some(TimeRange::new(0, 1_000_000));
            draft.tracks[0].segments.push(segment);
        }
        let mut locked = Track::main("locked");
        locked.kind = TrackType::Video;
        locked.attribute = TrackAttribute(TrackAttribute::LOCK);
        let mut held = Segment::new("l", "still", TimeRange::new(0, 1_000_000));
        held.source_range = Some(TimeRange::new(0, 1_000_000));
        locked.segments.push(held);
        draft.tracks.push(locked);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("a")));
        (desktop, temp)
    }

    #[test]
    fn apply_to_all_gives_the_row_one_clips_colour_in_one_undo_step() {
        use cutlass_effects::{AdjustKey, segment_adjust};
        let (mut desktop, _temp) = three_stills();
        let contrast = |desktop: &Shell, id: &str| {
            let draft = desktop.draft().unwrap();
            let (segment, _) = super::placed(draft, &SegmentId::new(id)).unwrap();
            segment_adjust(draft, segment).get(AdjustKey::Contrast)
        };
        desktop.set_adjust(AdjustKey::Contrast, 0.5).unwrap();
        desktop.set_hsl(2, [0.25, 0.0, 0.0]).unwrap();
        desktop.select(Some(SegmentId::new("b")));
        desktop.set_adjust(AdjustKey::Saturation, 0.3).unwrap();
        desktop.select(Some(SegmentId::new("a")));
        desktop.apply_grade_to_all().unwrap();
        assert_eq!(desktop.notice(), "2 clips took this clip's colour");
        for id in ["b", "c"] {
            assert!((contrast(&desktop, id) - 0.5).abs() < 1e-6, "{id}");
        }
        let draft = desktop.draft().unwrap();
        let (b, _) = super::placed(draft, &SegmentId::new("b")).unwrap();
        assert!(segment_adjust(draft, b).get(AdjustKey::Saturation).abs() < 1e-6);
        assert!((cutlass_effects::segment_grade(draft, b).hsl[2][0] - 0.25).abs() < 1e-6);
        assert!(contrast(&desktop, "l").abs() < 1e-6, "a locked row stays");
        desktop.undo().unwrap();
        assert!(contrast(&desktop, "c").abs() < 1e-6);
        let draft = desktop.draft().unwrap();
        let (b, _) = super::placed(draft, &SegmentId::new("b")).unwrap();
        assert!((segment_adjust(draft, b).get(AdjustKey::Saturation) - 0.3).abs() < 1e-6);
    }

    #[test]
    fn apply_to_all_gives_the_row_one_clips_canvas_colour() {
        let (mut desktop, _temp) = three_stills();
        desktop.set_letterbox("#FF0000").unwrap();
        desktop.apply_letterbox_to_all().unwrap();
        for id in ["b", "c"] {
            desktop.select(Some(SegmentId::new(id)));
            assert_eq!(desktop.inspection().unwrap().letterbox, "#FF0000", "{id}");
        }
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().letterbox, "");
    }

    #[test]
    fn a_colour_preset_is_kept_for_every_project_and_given_to_a_clip() {
        use cutlass_effects::{AdjustKey, segment_adjust};
        let (mut desktop, temp) = three_stills();
        let file = temp.path.join("Presets").join("colour.json");
        desktop.keep_grades_file(file.clone());
        assert!(
            !desktop.can_save_grade(),
            "a clip with no colour has none to keep"
        );
        assert!(desktop.save_grade_preset().is_err());
        desktop.set_adjust(AdjustKey::Contrast, 0.5).unwrap();
        assert!(desktop.can_save_grade() && desktop.can_save_preset());
        desktop.save_preset().unwrap();
        assert_eq!(desktop.notice(), "Saved Preset 1");
        assert!(file.exists());

        // Another window reads it, and gives a clip its colour.
        let (mut other, _other_temp) = three_stills();
        other.keep_grades_file(file.clone());
        assert_eq!(other.saved_grades().len(), 1);
        other.select(Some(SegmentId::new("c")));
        other.set_grade_preset(0).unwrap();
        let draft = other.draft().unwrap();
        let (c, _) = super::placed(draft, &SegmentId::new("c")).unwrap();
        assert!((segment_adjust(draft, c).get(AdjustKey::Contrast) - 0.5).abs() < 1e-6);
        assert!(other.set_grade_preset(3).is_err());
        other.delete_grade_preset(0).unwrap();
        let mut again = shell();
        again.keep_grades_file(file);
        assert!(again.saved_grades().is_empty());
    }

    #[test]
    fn a_letterbox_color_fills_the_bars_around_the_picture() {
        let mut bare = shell();
        assert_eq!(
            bare.set_letterbox("#FF0000").unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 16;
        draft.canvas_config.height = 18;
        draft.canvas_config.background = Some("#0000FF".to_owned());
        let mut video = MaterialVideo::new("still");
        video.path = picture.display().to_string();
        video.duration = Micros(1_000_000);
        draft.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        draft.materials.texts.push(MaterialText::new("caption"));
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("caption")));
        assert_eq!(
            desktop.set_letterbox("#FF0000").unwrap_err().to_string(),
            "a letterbox belongs on a picture"
        );

        desktop.select(Some(SegmentId::new("still")));
        let before = desktop.preview_bytes().unwrap();
        assert_eq!(&before.rgba[..4], &[0x00, 0x00, 0xFF, 0xFF]);
        desktop.set_letterbox("#FF0000").unwrap();
        assert_eq!(desktop.inspection().unwrap().letterbox, "#FF0000");
        assert_eq!(desktop.inspection().unwrap().scale_x, 1.0);
        let colored = desktop.preview_bytes().unwrap();
        assert_eq!((colored.width, colored.height), (16, 18));
        assert_eq!(&colored.rgba[..4], &[0xFF, 0x00, 0x00, 0xFF]);
        assert_ne!(&colored.rgba[64..68], &[0xFF, 0x00, 0x00, 0xFF]);
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().letterbox, "");
        let restored = desktop.preview_bytes().unwrap();
        assert_eq!(&restored.rgba[..4], &[0x00, 0x00, 0xFF, 0xFF]);
        assert_eq!(
            desktop.set_letterbox("white").unwrap_err().to_string(),
            "the canvas color is not a hex color"
        );

        // A keyed color moves along the clip.
        desktop.set_letterbox("#FF0000").unwrap();
        desktop
            .toggle_setting_key(super::KeyedSetting::CanvasColor)
            .unwrap();
        desktop.seek(Micros(900_000));
        desktop.set_letterbox("#0000FF").unwrap();
        let keys = desktop
            .setting_keys(super::KeyedSetting::CanvasColor)
            .unwrap();
        assert_eq!(keys.times.len(), 2);
        desktop.seek(Micros(450_000));
        assert_eq!(desktop.inspection().unwrap().letterbox, "#800080");
        let middle = desktop.preview_bytes().unwrap();
        assert_eq!(&middle.rgba[..4], &[0x80, 0x00, 0x80, 0xFF]);
        for _ in 0..3 {
            desktop.undo().unwrap();
        }
        assert_eq!(desktop.inspection().unwrap().letterbox, "");

        let lane = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.set_letterbox("#00FF00").unwrap_err().to_string(),
            "the track is locked"
        );
        assert_eq!(desktop.inspection().unwrap().letterbox, "");
    }

    #[test]
    fn a_project_name_is_the_window_title_and_the_saved_draft() {
        let mut bare = shell();
        assert_eq!(
            bare.set_project_name("Cut").unwrap_err().to_string(),
            "no project is open"
        );

        let root = Temp::new();
        let path = Shell::create_project(&root.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&path).unwrap();
        assert_eq!(desktop.project_name(), "Project");
        let width = desktop.draft().unwrap().canvas_config.width;
        let space = desktop.draft().unwrap().color_space;
        let revision = desktop.revision();
        desktop.set_project_name("Project").unwrap();
        assert_eq!(desktop.revision(), revision);

        desktop.set_project_name("  Cut  ").unwrap();
        assert_eq!(desktop.project_name(), "Cut");
        assert_eq!(desktop.draft().unwrap().canvas_config.width, width);
        assert_eq!(desktop.draft().unwrap().color_space, space);
        desktop.save().unwrap();
        let saved = Folder::read(&path).unwrap();
        assert_eq!(saved.draft.name, "Cut");
        assert_eq!(saved.project.timelines[0].name, "Cut");
        assert_eq!(saved.layout.dock_items[0].timeline_names, ["Cut"]);
        assert_eq!(
            Shell::list_projects(&root.path)
                .into_iter()
                .map(|project| project.name)
                .collect::<Vec<_>>(),
            ["Cut"]
        );

        desktop.undo().unwrap();
        assert_eq!(desktop.project_name(), "Project");
        desktop.set_project_name("   ").unwrap();
        assert_eq!(desktop.draft().unwrap().name, "");
        assert_eq!(desktop.project_name(), "Untitled");

        let lane = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        desktop.set_project_name("Locked").unwrap();
        assert_eq!(desktop.project_name(), "Locked");
    }

    #[test]
    fn the_color_space_steps_and_the_picture_stays() {
        let mut bare = shell();
        assert_eq!(
            bare.cycle_color_space().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.canvas_config.background = Some("#336699".to_owned());
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert_eq!(desktop.color_space_label(), "None");
        let picture = desktop.preview_bytes().unwrap();
        assert_eq!(picture.rgba, [0x33, 0x66, 0x99, 0xFF].repeat(2));

        let steps = ["SDR 2020", "HLG", "PQ", "Unknown", "None"];
        let spaces = [2, 67, 2084, -1, 0];
        for (label, space) in steps.into_iter().zip(spaces) {
            desktop.cycle_color_space().unwrap();
            assert_eq!(desktop.color_space_label(), label);
            assert_eq!(desktop.draft().unwrap().color_space, space);
            assert_eq!(desktop.draft().unwrap().fps, 30.0);
            assert_eq!(desktop.draft().unwrap().canvas_config.width, 2);
            let next = desktop.preview_bytes().unwrap();
            assert_eq!(next.rgba, picture.rgba);
            let compared = cutlass_export::same_software_pixels(
                desktop.draft().unwrap(),
                next.width,
                next.height,
                &picture.rgba,
                &next.rgba,
            );
            if space == 67 || space == 2084 {
                assert_eq!(compared, Err(cutlass_export::ExportError::HdrNotThisCase));
            } else {
                assert_eq!(compared, Ok(()));
            }
        }
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().color_space, -1);

        let lane = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        desktop.cycle_color_space().unwrap();
        assert_eq!(desktop.draft().unwrap().color_space, 0);
    }

    #[test]
    fn the_canvas_shape_changes_the_frame() {
        let mut bare = shell();
        assert_eq!(
            bare.cycle_canvas().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.background = Some("#336699".to_owned());
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.cycle_canvas().unwrap();
        assert_eq!(desktop.draft().unwrap().canvas_config.width, 1_080);
        assert_eq!(desktop.draft().unwrap().canvas_config.height, 1_920);
        assert_eq!(desktop.draft().unwrap().canvas_config.ratio, "9:16");
        assert_eq!(
            desktop.draft().unwrap().canvas_config.background.as_deref(),
            Some("#336699")
        );
        assert_eq!(desktop.draft().unwrap().fps, 30.0);
        let picture = desktop.preview_bytes().unwrap();
        assert_eq!((picture.width, picture.height), (1_080, 1_920));
        assert_eq!(&picture.rgba[..4], &[0x33, 0x66, 0x99, 0xFF]);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().canvas_config.width, 1_920);
        assert_eq!(desktop.draft().unwrap().canvas_config.height, 1_080);
        assert_eq!(desktop.draft().unwrap().canvas_config.ratio, "original");

        let lane = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        desktop.cycle_canvas().unwrap();
        assert_eq!(desktop.draft().unwrap().canvas_config.ratio, "9:16");
    }

    #[test]
    fn the_canvas_color_fills_the_frame_and_an_empty_color_clears_it() {
        let mut bare = shell();
        assert_eq!(
            bare.set_canvas_background("#336699")
                .unwrap_err()
                .to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let clear = desktop.preview_bytes().unwrap();
        assert_eq!(clear.rgba, vec![0, 0, 0, 0, 0, 0, 0, 0]);
        desktop.set_canvas_background("  #336699  ").unwrap();
        let colored = desktop.preview_bytes().unwrap();
        assert_eq!(colored.width, 2);
        assert_eq!(colored.height, 1);
        assert_eq!(colored.rgba, [0x33, 0x66, 0x99, 0xFF].repeat(2));
        assert_eq!(desktop.draft().unwrap().canvas_config.width, 2);
        assert_eq!(desktop.draft().unwrap().canvas_config.height, 1);
        desktop.undo().unwrap();
        assert_eq!(desktop.preview_bytes().unwrap().rgba, vec![0; 8]);

        let lane = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        desktop.set_canvas_background("0xFF336699").unwrap();
        assert_eq!(
            desktop.preview_bytes().unwrap().rgba,
            [0x33, 0x66, 0x99, 0xFF].repeat(2)
        );
        desktop.set_canvas_background("").unwrap();
        assert_eq!(desktop.preview_bytes().unwrap().rgba, vec![0; 8]);
        assert_eq!(
            desktop
                .set_canvas_background("white")
                .unwrap_err()
                .to_string(),
            "the canvas color is not a hex color"
        );
        assert_eq!(desktop.draft().unwrap().canvas_config.background, None);
    }

    #[test]
    fn a_line_width_wraps_the_words_and_zero_keeps_one_line() {
        let mut bare = shell();
        assert_eq!(
            bare.set_line_width(40.0).unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "AB".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.use_face("sample.ttf", SAMPLE_TTF.to_vec());
        desktop.select(Some(SegmentId::new("picture")));
        assert_eq!(
            desktop.set_line_width(40.0).unwrap_err().to_string(),
            "a text style belongs on text"
        );

        desktop.select(Some(SegmentId::new("caption")));
        desktop.set_text_size(64.0).unwrap();
        let one_line = desktop.preview_bytes().unwrap();
        desktop.set_line_width(1.0).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.line_width, 1.0);
        assert_eq!(inspection.text_align, 0);
        assert_eq!(inspection.text_size, 64.0);
        assert_eq!(inspection.text.as_deref(), Some("AB"));
        let wrapped = desktop.preview_bytes().unwrap();
        assert_ne!(digest(&one_line.rgba), digest(&wrapped.rgba));
        desktop.undo().unwrap();
        assert_eq!(desktop.inspection().unwrap().line_width, 0.0);
        assert_eq!(
            desktop.set_line_width(-1.0).unwrap_err().to_string(),
            "the line width must be from zero through 8192"
        );
        assert_eq!(
            desktop.set_line_width(8_193.0).unwrap_err().to_string(),
            "the line width must be from zero through 8192"
        );
        desktop.set_line_width(8_192.0).unwrap();
        assert_eq!(desktop.inspection().unwrap().line_width, 8_192.0);

        let lane = desktop.draft().unwrap().tracks[1].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.set_line_width(40.0).unwrap_err().to_string(),
            "the track is locked"
        );
        assert_eq!(desktop.inspection().unwrap().line_width, 8_192.0);
    }

    #[test]
    fn the_inspector_edits_through_requests_and_leaves_words_on_an_empty_string() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        let mut text = MaterialText::new("caption");
        text.content = "Hello".to_owned();
        text.words.text = vec!["Hello".to_owned()];
        text.words.start_time = vec![0];
        text.words.end_time = vec![100];
        draft.materials.texts.push(text);
        draft.tracks[0].segments.push(Segment::new(
            "caption-segment",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("caption-segment")));
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.text.as_deref(), Some("Hello"));
        assert_eq!(inspection.words.text, ["Hello"]);
        desktop.set_text(String::new()).unwrap();
        let inspection = desktop.inspection().unwrap();
        assert_eq!(inspection.text.as_deref(), Some(""));
        assert_eq!(inspection.words.text, ["Hello"]);
        desktop
            .toggle_attribute(desktop.lanes()[0].track_id.clone(), TrackAttribute::LOCK)
            .unwrap();
        assert!(desktop.set_text("nope".to_owned()).is_err());
        assert_eq!(desktop.inspection().unwrap().text.as_deref(), Some(""));
    }

    #[test]
    fn export_writes_the_playhead_png_and_refuses_a_codec_it_cannot_encode() {
        let temp = Temp::new();
        let missing = shell().export(ExportRequest {
            path: temp.path.join("missing.png"),
            short_side: 480,
            codec: CodecId::Png,
            replace: false,
            ..ExportRequest::default()
        });
        assert!(matches!(missing, Err(ShellError::NoProject)));
        assert!(!temp.path.join("missing.png").exists());

        color_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let before = desktop.draft().unwrap().clone();
        let destination = temp.path.join("out.png");
        let declined = desktop.export(ExportRequest {
            path: destination.clone(),
            short_side: 480,
            // No platform and no Rust crate encodes uncompressed video.
            codec: CodecId::RawVideo,
            replace: false,
            ..ExportRequest::default()
        });
        assert!(matches!(declined, Err(ShellError::CodecDeclined(_))));
        assert!(!destination.exists());
        assert_eq!(desktop.draft().unwrap(), &before);

        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                codec: CodecId::Png,
                replace: false,
                ..ExportRequest::default()
            })
            .unwrap();
        let written = std::fs::read(&destination).unwrap();
        let (width, height, samples) = png_samples(&written);
        // The short side is 480; the 2:1 canvas keeps its shape.
        assert_eq!((width, height), (960, 480));
        assert!(
            samples
                .chunks(4)
                .all(|pixel| pixel == [0x33, 0x66, 0x99, 0xFF])
        );
        assert_eq!(desktop.draft().unwrap(), &before);

        let kept = std::fs::read(&destination).unwrap();
        let overwrite = desktop.export(ExportRequest {
            path: destination.clone(),
            short_side: 480,
            codec: CodecId::Png,
            replace: false,
            ..ExportRequest::default()
        });
        assert!(matches!(overwrite, Err(ShellError::Overwrite(_))));
        assert_eq!(std::fs::read(&destination).unwrap(), kept);

        desktop.seek(Micros(2_000_000));
        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                codec: CodecId::Png,
                replace: true,
                ..ExportRequest::default()
            })
            .unwrap();
        let (width, height, samples) = png_samples(&std::fs::read(&destination).unwrap());
        assert_eq!((width, height), (960, 480));
        assert!(samples.iter().all(|sample| *sample == 0));
        assert_eq!(desktop.draft().unwrap(), &before);

        let step = desktop.export(ExportRequest {
            path: destination.clone(),
            short_side: 1000,
            codec: CodecId::Png,
            replace: true,
            ..ExportRequest::default()
        });
        assert!(matches!(step, Err(ShellError::Unavailable(_))));
        assert_eq!(SHORT_SIDES, [480, 720, 1080, 1440, 2160, 4320]);
    }

    /// A two-second color project, 64 by 32, at 30 frames a second.
    pub(super) fn movie_project(dir: &Path) {
        movie_project_sized(dir, 64, 32);
    }

    /// [`movie_project`] on a `width` × `height` canvas.
    pub(super) fn movie_project_sized(dir: &Path, width: i32, height: i32) {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = width;
        draft.canvas_config.height = height;
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "color".into(),
            is_color_clip: true,
            solid_color: "0xFF336699".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("one", "color", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "two",
            "color",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        draft.duration = Micros(2_000_000);
        Folder::new(draft).save(dir).unwrap();
    }

    pub(crate) fn land_job(desktop: &mut Shell) {
        // A debug Rust encoder on a small CI runner takes well over a minute.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(300);
        while desktop.poll_job() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(desktop.job().is_none(), "the job did not finish");
    }

    #[test]
    fn an_import_job_copies_the_file_and_lands_it_in_the_library() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.start_import(&picture).unwrap();
        assert_eq!(
            desktop.job().map(|job| job.label),
            Some("Import".to_owned())
        );
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Imported pattern.png");
        assert!(temp.path.join("Resources/pattern.png").is_file());
        assert_eq!(desktop.draft().unwrap().materials.videos.len(), 1);
        assert_eq!(desktop.take_imported(), Some(super::ImportedKind::Video));
        assert_eq!(desktop.take_imported(), None);
    }

    #[test]
    fn picked_library_files_export_as_a_movie_and_leave_the_timeline_alone() {
        let temp = Temp::new();
        // A small canvas, as the other export tests use, with no clip.
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 64;
        draft.canvas_config.height = 32;
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.start_import(&picture).unwrap();
        land_job(&mut desktop);
        let file = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        let before = desktop.draft().unwrap().clone();

        // Nothing picked, an id that is no file, and an empty folder are
        // refused, and nothing waits for export.
        let folder = desktop
            .new_library_folder(cutlass_editor::LIBRARY_TOP, &[])
            .unwrap();
        for picked in [vec![], vec!["gone".to_owned()], vec![folder.clone()]] {
            assert_eq!(
                desktop.export_library(&picked).unwrap_err().to_string(),
                "there is no file to export there"
            );
        }
        assert!(desktop.library_export().is_empty());
        let destination = temp.path.join("files.mp4");
        let asked = |path: &Path| ExportRequest {
            path: path.to_path_buf(),
            short_side: 480,
            span: super::ExportSpan::Library,
            ..ExportRequest::default()
        };
        assert_eq!(
            desktop.export(asked(&destination)).unwrap_err().to_string(),
            "there is no file to export there"
        );
        // The timeline is empty, so there is nothing of it to export.
        let whole = desktop.export(ExportRequest {
            path: destination.clone(),
            short_side: 480,
            ..ExportRequest::default()
        });
        assert!(whole.is_err());

        // The file, and the folder it is moved into, each export it.
        desktop.export_library(std::slice::from_ref(&file)).unwrap();
        assert_eq!(desktop.library_export(), std::slice::from_ref(&file));
        desktop.export(asked(&destination)).unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Exported files.mp4");
        assert_eq!(&std::fs::read(&destination).unwrap()[4..8], b"ftyp");

        desktop.move_library_item(&file, &folder).unwrap();
        desktop.clear_library_export();
        desktop
            .export_library(std::slice::from_ref(&folder))
            .unwrap();
        assert_eq!(desktop.library_export(), std::slice::from_ref(&file));
        let second = temp.path.join("folder.mp4");
        desktop.export(asked(&second)).unwrap();
        land_job(&mut desktop);
        assert_eq!(&std::fs::read(&second).unwrap()[4..8], b"ftyp");

        // The project's timeline has no clip still, and nothing to undo.
        assert_eq!(desktop.draft().unwrap(), &before);
        assert!(desktop.draft().unwrap().tracks[0].segments.is_empty());
    }

    #[test]
    fn a_cancelled_import_leaves_no_copy_in_the_project() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.start_import(&picture).unwrap();
        desktop.cancel_job();
        land_job(&mut desktop);
        assert!(!temp.path.join("Resources/pattern.png").exists());
        assert!(desktop.draft().unwrap().materials.videos.is_empty());
        assert_eq!(desktop.take_imported(), None);

        // A file that is not media is refused when the job lands, and
        // nothing is copied.
        let text = temp.path.join("notes.txt");
        std::fs::write(&text, "not a picture").unwrap();
        let outside = Temp::new();
        let moved = outside.path.join("notes.txt");
        std::fs::rename(&text, &moved).unwrap();
        desktop.start_import(&moved).unwrap();
        land_job(&mut desktop);
        assert!(!desktop.notice().is_empty());
        assert!(!temp.path.join("Resources/notes.txt").exists());
    }

    #[test]
    fn a_movie_export_runs_as_a_job_and_lands_an_mp4() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let destination = temp.path.join("cut.mp4");
        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                ..ExportRequest::default()
            })
            .unwrap();
        assert_eq!(
            desktop.job().map(|job| job.label),
            Some("Export".to_owned())
        );
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Exported cut.mp4");
        assert_eq!(desktop.exported(), Some(destination.as_path()));
        let bytes = std::fs::read(&destination).unwrap();
        assert_eq!(&bytes[4..8], b"ftyp");
        assert!(!temp.path.join(".cut.mp4.part").exists());

        // The selected clip alone is half as long, so the file is smaller.
        desktop.select(Some(SegmentId::new("two")));
        let half = temp.path.join("half.mp4");
        desktop
            .export(ExportRequest {
                path: half.clone(),
                short_side: 480,
                span: super::ExportSpan::Selected,
                sound: false,
                ..ExportRequest::default()
            })
            .unwrap();
        assert!(
            desktop.exported().is_none(),
            "a new export forgets the last"
        );
        land_job(&mut desktop);
        assert_eq!(desktop.exported(), Some(half.as_path()));
        assert!(std::fs::metadata(&half).unwrap().len() < bytes.len() as u64);

        // HEVC is offered only where an encoder opens, and then it writes.
        if desktop.encodes(CodecId::Hevc) {
            let hevc = temp.path.join("hevc.mp4");
            desktop
                .export(ExportRequest {
                    path: hevc.clone(),
                    short_side: 480,
                    codec: CodecId::Hevc,
                    ..ExportRequest::default()
                })
                .unwrap();
            land_job(&mut desktop);
            assert_eq!(desktop.notice(), "Exported hevc.mp4");
            assert_eq!(&std::fs::read(&hevc).unwrap()[4..8], b"ftyp");
        }
    }

    /// With the platform encoder off, ProRes export runs the Rust encoder,
    /// and the movie it writes reads back through the Rust decoder.
    #[test]
    fn a_prores_export_without_the_platform_reads_back() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let off = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let (decoders, encoders) = crate::register_codecs_with(&off);
        let mut desktop = Shell::new(decoders, encoders, Settings::default());
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.encodes(CodecId::Prores));
        let path = temp.path.join("proxy.mov");
        desktop
            .export(ExportRequest {
                path: path.clone(),
                short_side: 480,
                codec: CodecId::Prores,
                prores: ProresProfile::Proxy,
                sound: false,
                ..ExportRequest::default()
            })
            .unwrap();
        land_job(&mut desktop);
        assert!(
            desktop.notice().starts_with("Exported"),
            "{}",
            desktop.notice()
        );
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.windows(4).any(|w| w == b"apco"));
        let mut file = cutlass_isobmff::IsoBmffFile::open(std::io::Cursor::new(bytes)).unwrap();
        let stream = file.streams()[0].clone();
        assert_eq!(stream.params().extradata(), b"apco");
        let mut params = CodecParams::with_format(CodecId::Prores, 0, 0, PixelFormat::Yuv420p);
        params.extra = stream.params().extradata().to_vec();
        let mut decoder = cutlass_prores::ProresDecoder::open(&params).unwrap();
        let mut frames = 0;
        while let Some(packet) = file.read_packet().unwrap() {
            let decoded = decoder.decode(packet.bytes()).unwrap();
            assert_eq!(decoded.header.encoder, *b"ctls");
            assert_eq!(decoded.frame.height, 480);
            frames += 1;
        }
        assert!(frames > 0);
    }

    fn rust_only_shell() -> (Shell, ReaderFactory) {
        let off = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let (decoders, encoders) = crate::register_codecs_with(&off);
        let readers = crate::readers::readers_with(decoders.clone());
        let settings = Settings {
            hardware: off,
            ..Settings::default()
        };
        (Shell::new(decoders, encoders, settings), readers)
    }

    fn rgba_at(readers: &ReaderFactory, path: &Path, at: i64) -> (u32, u32, Vec<u8>) {
        let mut media = readers.open(path).unwrap();
        let held = media
            .decode_at(Micros(at), &TimeRange::new(0, 10_000_000))
            .unwrap();
        let cutlass_engine::DecodedFrame::Coded {
            width,
            height,
            pixel,
            bytes,
            ..
        } = held.frame
        else {
            panic!("a coded picture");
        };
        assert_eq!(pixel, PixelFormat::Rgba8);
        (width, height, bytes.to_vec())
    }

    /// Motion JPEG exports through the Rust encoder into a MOV that the
    /// Rust decoder plays back in the clip's colour; an MP4 is refused.
    #[test]
    fn a_motion_jpeg_export_lands_a_mov_that_plays_back() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let (mut desktop, readers) = rust_only_shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.encodes(CodecId::Mjpeg));
        let mp4 = desktop.export(ExportRequest {
            path: temp.path.join("mjpeg.mp4"),
            short_side: 480,
            codec: CodecId::Mjpeg,
            ..ExportRequest::default()
        });
        assert_eq!(
            mp4.unwrap_err().to_string(),
            "Motion JPEG is written in a MOV, an MKV or an AVI"
        );

        let destination = temp.path.join("mjpeg.mov");
        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                codec: CodecId::Mjpeg,
                sound: false,
                ..ExportRequest::default()
            })
            .unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Exported mjpeg.mov");
        let bytes = std::fs::read(&destination).unwrap();
        assert_eq!(&bytes[4..12], b"ftypqt  ");
        assert!(bytes.windows(4).any(|w| w == b"jpeg"));

        let (width, height, rgba) = rgba_at(&readers, &destination, 1_500_000);
        assert_eq!((width, height), (960, 480));
        let near = |pixel: &[u8; 4]| {
            pixel[0].abs_diff(0x33) <= 3
                && pixel[1].abs_diff(0x66) <= 3
                && pixel[2].abs_diff(0x99) <= 3
        };
        let (pixels, rest) = rgba.as_chunks::<4>();
        assert!(rest.is_empty() && pixels.iter().all(near));
    }

    #[test]
    fn motion_jpeg_is_given_five_times_the_h264_rate() {
        use super::ExportQuality;
        for quality in [
            ExportQuality::Lower,
            ExportQuality::Recommended,
            ExportQuality::Higher,
        ] {
            assert_eq!(
                quality.bitrate(1080, CodecId::Mjpeg),
                quality.bitrate(1080, CodecId::H264) * 5
            );
        }
    }

    fn ffmpeg() -> Option<PathBuf> {
        let homebrew = PathBuf::from("/opt/homebrew/bin/ffmpeg");
        if homebrew.is_file() {
            return Some(homebrew);
        }
        std::env::var_os("PATH").and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|dir| dir.join("ffmpeg"))
                .find(|path| path.is_file())
        })
    }

    fn ffmpeg_rgba(ffmpeg: &Path, movie: &Path, frame: u32) -> Vec<u8> {
        let output = std::process::Command::new(ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(movie)
            .args(["-vf", &format!("select=eq(n\\,{frame})"), "-frames:v", "1"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    }

    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let error: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
            .sum::<f64>()
            / a.len() as f64;
        10.0 * (255.0f64 * 255.0 / error.max(1e-9)).log10()
    }

    /// Real footage as FFmpeg's 4:2:2 Motion JPEG movie plays in the app as
    /// FFmpeg decodes it, after seeks either way, and exports to a Motion
    /// JPEG movie FFmpeg reads without complaint.
    #[test]
    fn a_real_motion_jpeg_movie_plays_seeks_and_exports() {
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        let Some(ffmpeg) = ffmpeg() else {
            eprintln!("skipped: ffmpeg is missing");
            return;
        };
        if !source.is_file() {
            eprintln!("skipped: {} is missing", source.display());
            return;
        }
        let temp = Temp::new();
        let movie = temp.path.join("footage.mov");
        let made = std::process::Command::new(&ffmpeg)
            .args(["-v", "error", "-t", "2", "-i"])
            .arg(&source)
            .args(["-vf", "scale=854:480", "-c:v", "mjpeg", "-q:v", "3"])
            .args(["-pix_fmt", "yuvj422p", "-an"])
            .arg(&movie)
            .status()
            .unwrap();
        assert!(made.success());
        let mut desktop = shell();
        let readers = crate::readers::installed_readers();
        // Frame n spans n/30 s; ask for its middle, out of order.
        for frame in [45, 9, 30] {
            let at = (i64::from(frame) * 1_000_000 + 500_000) / 30;
            let (width, height, ours) = rgba_at(&readers, &movie, at);
            assert_eq!((width, height), (854, 480));
            let theirs = ffmpeg_rgba(&ffmpeg, &movie, frame);
            let mean = ours
                .iter()
                .zip(&theirs)
                .map(|(a, b)| f64::from(a.abs_diff(*b)))
                .sum::<f64>()
                / ours.len() as f64;
            assert!(mean < 1.5, "frame {frame}: mean difference {mean}");
        }

        let project = temp.path.join("project");
        std::fs::create_dir_all(&project).unwrap();
        let mut draft = crate::open_movie::movie_draft(&movie, 854, 480, false).unwrap();
        draft.duration = Micros(1_000_000);
        Folder::new(draft).save(&project).unwrap();
        desktop.open_folder(&project).unwrap();
        let exported = temp.path.join("exported.mov");
        desktop
            .export(ExportRequest {
                path: exported.clone(),
                short_side: 480,
                codec: CodecId::Mjpeg,
                sound: false,
                ..ExportRequest::default()
            })
            .unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Exported exported.mov");
        let checked = std::process::Command::new(&ffmpeg)
            .args(["-v", "warning", "-xerror", "-i"])
            .arg(&exported)
            .args(["-f", "null", "-"])
            .output()
            .unwrap();
        assert!(
            checked.status.success() && checked.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&checked.stderr)
        );
        let at = 15 * 1_000_000 / 30 + 16_000;
        let (width, height, ours) = rgba_at(&readers, &exported, at);
        assert_eq!((width, height), (854, 480));
        let (_, _, source_frame) = rgba_at(&readers, &movie, at);
        let quality = psnr(&ours, &source_frame);
        assert!(quality > 30.0, "export PSNR {quality:.1} dB");
        assert_eq!(ffmpeg_rgba(&ffmpeg, &exported, 15).len(), ours.len());
    }

    /// VP8 exports through the Rust encoder into an MP4 that the desktop's
    /// own readers open and decode back to the clip's colour; a MOV is
    /// refused.
    /// H.264 with AAC goes in an MKV, an AVI or a TS too, by the name's
    /// extension, and the desktop's own readers open each one and decode
    /// the clip's colour. A name no movie file has is refused.
    #[test]
    fn an_export_lands_an_mkv_an_avi_and_a_ts_that_play_back() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let odd = desktop.export(ExportRequest {
            path: temp.path.join("cut.flv"),
            short_side: 480,
            ..ExportRequest::default()
        });
        assert_eq!(
            odd.unwrap_err().to_string(),
            "a movie is written as MP4, MOV, MKV, WebM, AVI or TS"
        );
        // Hardware off, so the Rust decoder hands back the picture's bytes.
        let software = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let readers = crate::readers::readers_with(crate::register_codecs_with(&software).0);
        for name in ["cut.mkv", "cut.avi", "cut.ts"] {
            let destination = temp.path.join(name);
            desktop
                .export(ExportRequest {
                    path: destination.clone(),
                    short_side: 480,
                    codec: CodecId::H264,
                    ..ExportRequest::default()
                })
                .unwrap();
            land_job(&mut desktop);
            assert_eq!(desktop.notice(), format!("Exported {name}"));
            let mut media = readers.open(&destination).unwrap();
            assert_eq!(
                (media.info().width, media.info().height),
                (Some(960), Some(480)),
                "{name}"
            );
            let codecs: Vec<&str> = media
                .info()
                .streams
                .iter()
                .map(|stream| stream.codec.as_str())
                .collect();
            assert_eq!(codecs.len(), 2, "{name}: {codecs:?}");
            let held = media
                .decode_at(Micros(1_000_000), &TimeRange::new(0, 2_000_000))
                .unwrap();
            let cutlass_engine::DecodedFrame::Coded { width, bytes, .. } = held.frame else {
                panic!("{name}: a coded picture");
            };
            assert_eq!(width, 960, "{name}");
            let y = &bytes[..960 * 480];
            assert!(y.iter().all(|&s| s.abs_diff(97) <= 6), "{name}");
        }
    }

    #[test]
    fn a_vp8_export_lands_an_mp4_that_plays_back() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.encodes(CodecId::Vp8));
        let mov = desktop.export(ExportRequest {
            path: temp.path.join("vp8.mov"),
            short_side: 480,
            codec: CodecId::Vp8,
            ..ExportRequest::default()
        });
        assert_eq!(
            mov.unwrap_err().to_string(),
            "VP8 is written in an MP4, an MKV, a WebM or an AVI"
        );

        let destination = temp.path.join("vp8.mp4");
        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                codec: CodecId::Vp8,
                ..ExportRequest::default()
            })
            .unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Exported vp8.mp4");
        let bytes = std::fs::read(&destination).unwrap();
        assert!(bytes.windows(4).any(|w| w == b"vp08"));
        assert!(bytes.windows(4).any(|w| w == b"vpcC"));

        let readers = crate::readers::installed_readers();
        let mut media = readers.open(&destination).unwrap();
        assert_eq!(
            (media.info().width, media.info().height),
            (Some(960), Some(480))
        );
        let held = media
            .decode_at(Micros(1_500_000), &TimeRange::new(0, 2_000_000))
            .unwrap();
        let cutlass_engine::DecodedFrame::Coded {
            width,
            height,
            pixel,
            primaries,
            bytes,
            ..
        } = held.frame
        else {
            panic!("a coded picture");
        };
        assert_eq!((width, height), (960, 480));
        assert_eq!(pixel, PixelFormat::Yuv420p);
        assert_eq!(primaries, ColorPrimaries::Bt709);
        // 0x336699 in BT.709 limited range, as export converts it: Y 97,
        // Cb 156, Cr 104.
        let (y, chroma) = bytes.split_at(960 * 480);
        let (u, v) = chroma.split_at(chroma.len() / 2);
        let near = |plane: &[u8], value: u8| plane.iter().all(|&s| s.abs_diff(value) <= 4);
        assert!(near(y, 97) && near(u, 156) && near(v, 104));
    }

    /// VP9 exports through the Rust encoder into a WebM, with Opus sound.
    /// The desktop's readers open it and the Rust decoder gives back the
    /// clip's colour; FFmpeg, when installed, decodes it too. An MP4 or a
    /// MOV is refused (the MP4 muxer writes no VP9), and so is a WebM asked
    /// to hold a codec WebM has no place for.
    #[test]
    fn a_vp9_export_lands_a_webm_that_plays_back() {
        let temp = Temp::new();
        movie_project(&temp.path);
        // Hardware off: the Rust encoder and decoder are the ones asked.
        let software = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let (decoders, encoders) = crate::register_codecs_with(&software);
        let mut desktop = Shell::new(decoders, encoders, Settings::default());
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.encodes(CodecId::Vp9));
        let opus = super::SoundFormat {
            codec: CodecId::Opus,
            ..super::SoundFormat::default()
        };
        let refused = |desktop: &mut Shell, name: &str, codec, audio| {
            desktop
                .export(ExportRequest {
                    path: temp.path.join(name),
                    short_side: 480,
                    codec,
                    audio,
                    ..ExportRequest::default()
                })
                .unwrap_err()
                .to_string()
        };
        for name in ["vp9.mov", "vp9.mp4"] {
            assert_eq!(
                refused(
                    &mut desktop,
                    name,
                    CodecId::Vp9,
                    super::SoundFormat::default()
                ),
                "VP9 is written in an MKV, a WebM or an AVI"
            );
        }
        assert_eq!(
            refused(
                &mut desktop,
                "vp9.webm",
                CodecId::Vp9,
                super::SoundFormat::default()
            ),
            "a WebM holds Opus or Vorbis sound, not AAC"
        );
        assert_eq!(
            refused(&mut desktop, "h264.webm", CodecId::H264, opus),
            "H.264 is written in an MP4, a MOV, an MKV, an AVI or a TS"
        );
        assert_eq!(
            refused(&mut desktop, "vp8.mp4", CodecId::Vp8, opus),
            "an MP4 holds AAC, ALAC, AC-3 or E-AC-3 sound, not Opus"
        );
        assert!(desktop.job().is_none());

        let readers = crate::readers::readers_with(crate::register_codecs_with(&software).0);
        {
            let (name, audio) = ("vp9.webm", opus);
            let marks = [&b"webm"[..], b"V_VP9", b"A_OPUS"];
            let destination = temp.path.join(name);
            desktop
                .export(ExportRequest {
                    path: destination.clone(),
                    short_side: 480,
                    codec: CodecId::Vp9,
                    audio,
                    ..ExportRequest::default()
                })
                .unwrap();
            land_job(&mut desktop);
            assert_eq!(desktop.notice(), format!("Exported {name}"));
            let bytes = std::fs::read(&destination).unwrap();
            for mark in marks {
                assert!(
                    bytes.windows(mark.len()).any(|w| w == mark),
                    "{name}: {}",
                    String::from_utf8_lossy(mark)
                );
            }

            let mut media = readers.open(&destination).unwrap();
            assert_eq!(
                (media.info().width, media.info().height),
                (Some(960), Some(480)),
                "{name}"
            );
            let held = media
                .decode_at(Micros(1_500_000), &TimeRange::new(0, 2_000_000))
                .unwrap();
            let cutlass_engine::DecodedFrame::Coded {
                width,
                height,
                pixel,
                matrix,
                range,
                bytes,
                ..
            } = held.frame
            else {
                panic!("a coded picture");
            };
            assert_eq!((width, height), (960, 480), "{name}");
            assert_eq!(pixel, PixelFormat::Yuv420p);
            assert_eq!(matrix, cutlass_decode::ColorMatrix::Bt709);
            assert_eq!(range, cutlass_decode::ColorRange::Limited);
            // 0x336699 in BT.709 limited range, as export converts it: Y 97,
            // Cb 156, Cr 104.
            let (y, chroma) = bytes.split_at(960 * 480);
            let (u, v) = chroma.split_at(chroma.len() / 2);
            let near = |plane: &[u8], value: u8| plane.iter().all(|&s| s.abs_diff(value) <= 4);
            assert!(near(y, 97) && near(u, 156) && near(v, 104), "{name}");

            // FFmpeg reads the file and decodes the same colour.
            if let Some(ffmpeg) = ffmpeg() {
                let rgba = ffmpeg_rgba(&ffmpeg, &destination, 45);
                assert_eq!(rgba.len(), 960 * 480 * 4, "{name}");
                assert!(
                    rgba.as_chunks::<4>()
                        .0
                        .iter()
                        .all(|p| p[0].abs_diff(0x33) <= 6
                            && p[1].abs_diff(0x66) <= 6
                            && p[2].abs_diff(0x99) <= 6),
                    "{name}: ffmpeg's colour"
                );
            }
        }
    }

    /// AV1 exports through the Rust encoder into an MP4 `av01` track with
    /// its `av1C` record and the `av01` brand, which the desktop's readers
    /// decode back to the clip's colour with the Rust decoder; a MOV is
    /// refused.
    #[test]
    fn an_av1_export_lands_an_mp4_that_plays_back() {
        let temp = Temp::new();
        movie_project(&temp.path);
        // Hardware off: the Rust encoder and decoder are the ones asked.
        let software = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let (decoders, encoders) = crate::register_codecs_with(&software);
        let mut desktop = Shell::new(decoders, encoders, Settings::default());
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.encodes(CodecId::Av1));
        let mov = desktop.export(ExportRequest {
            path: temp.path.join("av1.mov"),
            short_side: 480,
            codec: CodecId::Av1,
            ..ExportRequest::default()
        });
        assert_eq!(
            mov.unwrap_err().to_string(),
            "AV1 is written in an MP4, an MKV, a WebM or an AVI"
        );

        let destination = temp.path.join("av1.mp4");
        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                codec: CodecId::Av1,
                ..ExportRequest::default()
            })
            .unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Exported av1.mp4");
        let bytes = std::fs::read(&destination).unwrap();
        assert!(bytes.windows(4).any(|w| w == b"av1C"));
        let ftyp = u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize;
        assert!(bytes[16..ftyp].chunks(4).any(|brand| brand == b"av01"));

        let readers = crate::readers::readers_with(crate::register_codecs_with(&software).0);
        let mut media = readers.open(&destination).unwrap();
        assert_eq!(
            (media.info().width, media.info().height),
            (Some(960), Some(480))
        );
        let held = media
            .decode_at(Micros(1_500_000), &TimeRange::new(0, 2_000_000))
            .unwrap();
        let cutlass_engine::DecodedFrame::Coded {
            width,
            height,
            pixel,
            primaries,
            matrix,
            range,
            bytes,
            ..
        } = held.frame
        else {
            panic!("a coded picture");
        };
        assert_eq!((width, height), (960, 480));
        assert_eq!(pixel, PixelFormat::Yuv420p);
        assert_eq!(primaries, ColorPrimaries::Bt709);
        assert_eq!(matrix, cutlass_decode::ColorMatrix::Bt709);
        assert_eq!(range, cutlass_decode::ColorRange::Limited);
        // 0x336699 in BT.709 limited range, as export converts it: Y 97,
        // Cb 156, Cr 104.
        let (y, chroma) = bytes.split_at(960 * 480);
        let (u, v) = chroma.split_at(chroma.len() / 2);
        let near = |plane: &[u8], value: u8| plane.iter().all(|&s| s.abs_diff(value) <= 4);
        assert!(near(y, 97) && near(u, 156) && near(v, 104));
    }

    #[test]
    fn av1_spends_what_hevc_does() {
        for quality in [
            super::ExportQuality::Lower,
            super::ExportQuality::Recommended,
            super::ExportQuality::Higher,
        ] {
            assert_eq!(
                quality.bitrate(1080, CodecId::Av1),
                quality.bitrate(1080, CodecId::Hevc)
            );
            assert!(quality.bitrate(1080, CodecId::Av1) < quality.bitrate(1080, CodecId::H264));
        }
    }

    /// MPEG-2 exports through the Rust encoder at twice H.264's rate into
    /// an MP4 `mp4v` track, which the desktop's readers decode back to the
    /// clip's colour with hardware decode on and off; a MOV is refused.
    #[test]
    fn mpeg2_settings_past_main_profile_are_refused_before_the_job() {
        let fps = |numerator| {
            Some(FrameRate {
                numerator,
                denominator: 1,
            })
        };
        for (canvas, side, rate, bitrate, limit) in [
            ((1920, 1080), 1080, fps(50), None, "luma samples"),
            ((1920, 1080), 1080, fps(60), None, "luma samples"),
            ((1920, 1080), 1440, fps(30), None, "1920×1152"),
            ((1920, 1080), 2160, fps(30), None, "1920×1152"),
            ((1080, 1920), 1080, fps(30), None, "1920×1152"),
            ((1080, 1920), 720, fps(30), None, "1920×1152"),
            ((1920, 1080), 720, fps(15), None, "Table 6-4"),
            ((1920, 1080), 720, fps(30), Some(90_000_000), "80 Mb/s"),
        ] {
            let temp = Temp::new();
            movie_project_sized(&temp.path, canvas.0, canvas.1);
            let mut desktop = shell();
            desktop.open_folder(&temp.path).unwrap();
            let refusal = desktop.mpeg2_refusal(side, rate, bitrate.unwrap_or(0));
            let why = refusal.unwrap_or_else(|| panic!("{canvas:?} {side} {rate:?}"));
            assert!(why.starts_with("MPEG-2 cannot carry"), "{why}");
            assert!(why.contains(limit), "{why}");
            let error = desktop
                .export(ExportRequest {
                    path: temp.path.join("mpeg2.mp4"),
                    short_side: side,
                    codec: CodecId::Mpeg2,
                    frame_rate: rate,
                    bitrate,
                    ..ExportRequest::default()
                })
                .unwrap_err();
            assert_eq!(error.to_string(), why);
            assert!(desktop.job().is_none(), "{why}");
        }
        // What Main profile holds stays offered: 1080p30, 720p60, and a
        // portrait 480 short side.
        for (canvas, side, rate) in [
            ((1920, 1080), 1080, fps(30)),
            ((1920, 1080), 720, fps(60)),
            ((1080, 1920), 480, fps(60)),
        ] {
            let temp = Temp::new();
            movie_project_sized(&temp.path, canvas.0, canvas.1);
            let mut desktop = shell();
            desktop.open_folder(&temp.path).unwrap();
            assert_eq!(desktop.mpeg2_refusal(side, rate, 0), None, "{canvas:?}");
        }
    }

    #[test]
    fn an_mpeg2_export_lands_an_mp4_that_plays_back() {
        assert_eq!(
            super::ExportQuality::Recommended.bitrate(1080, CodecId::Mpeg2),
            2 * super::ExportQuality::Recommended.bitrate(1080, CodecId::H264)
        );
        let temp = Temp::new();
        movie_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.encodes(CodecId::Mpeg2));
        let mov = desktop.export(ExportRequest {
            path: temp.path.join("mpeg2.mov"),
            short_side: 480,
            codec: CodecId::Mpeg2,
            ..ExportRequest::default()
        });
        assert_eq!(
            mov.unwrap_err().to_string(),
            "MPEG-2 is written in an MP4, an MKV, an AVI or a TS"
        );

        let destination = temp.path.join("mpeg2.mp4");
        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                codec: CodecId::Mpeg2,
                ..ExportRequest::default()
            })
            .unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Exported mpeg2.mp4");
        let bytes = std::fs::read(&destination).unwrap();
        assert!(bytes.windows(4).any(|w| w == b"mp4v"));
        assert!(bytes.windows(4).any(|w| w == b"esds"));

        let off = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let mut coded = 0;
        for readers in [
            crate::readers::installed_readers(),
            crate::readers::readers_with(crate::register_codecs_with(&off).0),
        ] {
            let mut media = readers.open(&destination).unwrap();
            assert_eq!(
                (media.info().width, media.info().height),
                (Some(960), Some(480))
            );
            let held = media
                .decode_at(Micros(1_500_000), &TimeRange::new(0, 2_000_000))
                .unwrap();
            let (width, height, pixel, bytes) = match held.frame {
                cutlass_engine::DecodedFrame::Coded {
                    width,
                    height,
                    pixel,
                    bytes,
                    ..
                } => (width, height, pixel, bytes),
                cutlass_engine::DecodedFrame::Surface { .. } => continue,
                _ => panic!("a coded picture"),
            };
            assert_eq!((width, height), (960, 480));
            assert_eq!(pixel, PixelFormat::Yuv420p);
            // 0x336699 in BT.709 limited range: Y 97, Cb 156, Cr 104.
            let (y, chroma) = bytes.split_at(960 * 480);
            let (u, v) = chroma.split_at(chroma.len() / 2);
            let near = |plane: &[u8], value: u8| plane.iter().all(|&s| s.abs_diff(value) <= 4);
            assert!(near(y, 97) && near(u, 156) && near(v, 104));
            coded += 1;
        }
        // Hardware decode may hand back a surface; the Rust decoder may not.
        assert!(coded >= 1);
    }

    #[test]
    fn an_export_writes_a_mov_the_sound_alone_a_gif_and_a_caption_file() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let run = |desktop: &mut Shell, request: ExportRequest| {
            desktop.export(request).unwrap();
            land_job(desktop);
            assert!(
                desktop.notice().starts_with("Exported"),
                "{}",
                desktop.notice()
            );
        };

        // A QuickTime movie with PCM sound, a typed bitrate held each
        // second, and its captions beside it.
        let mov = temp.path.join("cut.mov");
        run(
            &mut desktop,
            ExportRequest {
                path: mov.clone(),
                short_side: 480,
                bitrate: Some(3_000_000),
                constant_rate: true,
                audio: super::SoundFormat {
                    codec: CodecId::Pcm,
                    ..super::SoundFormat::default()
                },
                captions: Some(SidecarKind::Srt),
                ..ExportRequest::default()
            },
        );
        let bytes = std::fs::read(&mov).unwrap();
        assert_eq!(&bytes[4..12], b"ftypqt  ");
        assert!(bytes.windows(4).any(|w| w == b"sowt"));
        assert!(temp.path.join("cut.srt").is_file());

        // PCM and ProRes are refused in an MP4.
        let pcm_mp4 = desktop.export(ExportRequest {
            path: temp.path.join("pcm.mp4"),
            short_side: 480,
            audio: super::SoundFormat {
                codec: CodecId::Pcm,
                ..super::SoundFormat::default()
            },
            ..ExportRequest::default()
        });
        assert_eq!(
            pcm_mp4.unwrap_err().to_string(),
            "an MP4 holds AAC, ALAC, AC-3 or E-AC-3 sound, not PCM"
        );
        let prores_mp4 = desktop.export(ExportRequest {
            path: temp.path.join("prores.mp4"),
            short_side: 480,
            codec: CodecId::Prores,
            ..ExportRequest::default()
        });
        assert_eq!(
            prores_mp4.unwrap_err().to_string(),
            "ProRes is written in a MOV or an MKV"
        );
        if desktop.encodes(CodecId::Prores) {
            let prores = temp.path.join("prores.mov");
            run(
                &mut desktop,
                ExportRequest {
                    path: prores.clone(),
                    short_side: 480,
                    codec: CodecId::Prores,
                    prores: ProresProfile::High,
                    ..ExportRequest::default()
                },
            );
            assert!(
                std::fs::read(&prores)
                    .unwrap()
                    .windows(4)
                    .any(|w| w == b"apch")
            );
        }

        // With the pictures off, the sound alone: an M4A for AAC, a WAV for
        // PCM, whatever extension the name had.
        run(
            &mut desktop,
            ExportRequest {
                path: temp.path.join("sound.mp4"),
                picture: false,
                ..ExportRequest::default()
            },
        );
        let m4a = std::fs::read(temp.path.join("sound.m4a")).unwrap();
        assert_eq!(&m4a[4..12], b"ftypM4A ");
        assert_eq!(
            desktop.exported(),
            Some(temp.path.join("sound.m4a").as_path())
        );
        run(
            &mut desktop,
            ExportRequest {
                path: temp.path.join("sound.wav"),
                picture: false,
                audio: super::SoundFormat {
                    codec: CodecId::Pcm,
                    sample_rate: 44_100,
                    channels: 1,
                    bitrate: 0,
                    ..super::SoundFormat::default()
                },
                ..ExportRequest::default()
            },
        );
        assert_eq!(
            &std::fs::read(temp.path.join("sound.wav")).unwrap()[..4],
            b"RIFF"
        );

        // FLAC alone is a FLAC file the readers open again; in a movie it
        // is refused.
        let flac_sound = super::SoundFormat {
            codec: CodecId::Flac,
            ..super::SoundFormat::default()
        };
        run(
            &mut desktop,
            ExportRequest {
                path: temp.path.join("sound.mp4"),
                picture: false,
                audio: flac_sound,
                ..ExportRequest::default()
            },
        );
        let flac = temp.path.join("sound.flac");
        assert_eq!(&std::fs::read(&flac).unwrap()[..4], b"fLaC");
        let info = crate::readers::installed_readers().probe(&flac).unwrap();
        assert!(info.duration.is_some_and(|duration| duration.0 > 0));
        let flac_movie = desktop.export(ExportRequest {
            path: temp.path.join("flac.mov"),
            short_side: 480,
            audio: flac_sound,
            ..ExportRequest::default()
        });
        assert_eq!(
            flac_movie.unwrap_err().to_string(),
            "a MOV holds AAC, ALAC, AC-3, E-AC-3 or PCM sound, not FLAC"
        );

        // MP3 is sound alone: the same samples as the WAV once the LAME
        // tag's delay and padding are trimmed, and refused beside a picture.
        run(
            &mut desktop,
            ExportRequest {
                path: temp.path.join("sound.mp4"),
                picture: false,
                audio: super::SoundFormat {
                    codec: CodecId::Mp3,
                    sample_rate: 44_100,
                    channels: 1,
                    bitrate: 128_000,
                    ..super::SoundFormat::default()
                },
                ..ExportRequest::default()
            },
        );
        {
            use cutlass_mp3_container::Mp3Demux;
            let wav = std::fs::read(temp.path.join("sound.wav")).unwrap();
            let data = wav.windows(4).position(|w| w == b"data").unwrap();
            let wav_samples = (wav.len() - data - 8) as i64 / 2;
            let mp3 = std::fs::File::open(temp.path.join("sound.mp3")).unwrap();
            let mut demux = Mp3Demux::open(std::io::BufReader::new(mp3)).unwrap();
            let trim = cutlass_mp3_container::Demux::streams(&demux)[0]
                .trim
                .unwrap();
            assert_eq!(trim.encoder_delay, cutlass_mp3::ENCODER_DELAY);
            let mut coded = 0;
            while let Some(packet) = cutlass_mp3_container::Demux::next_packet(&mut demux).unwrap()
            {
                assert!(matches!(packet.data.len(), 417 | 418));
                coded += packet.duration;
            }
            let trimmed = coded - i64::from(trim.encoder_delay) - i64::from(trim.trailing_padding);
            assert_eq!(trimmed, wav_samples);
        }
        let mp3_movie = desktop.export(ExportRequest {
            path: temp.path.join("mp3.mp4"),
            short_side: 480,
            audio: super::SoundFormat {
                codec: CodecId::Mp3,
                ..super::SoundFormat::default()
            },
            ..ExportRequest::default()
        });
        assert_eq!(
            mp3_movie.unwrap_err().to_string(),
            "an MP4 holds AAC, ALAC, AC-3 or E-AC-3 sound, not MP3"
        );

        // Opus alone is an Ogg file the readers open again, at 48 kHz
        // whatever rate was picked; in a movie it is refused.
        let opus_sound = super::SoundFormat {
            codec: CodecId::Opus,
            sample_rate: 44_100,
            bitrate: 128_000,
            ..super::SoundFormat::default()
        };
        run(
            &mut desktop,
            ExportRequest {
                path: temp.path.join("sound.mp4"),
                picture: false,
                audio: opus_sound,
                ..ExportRequest::default()
            },
        );
        let opus = temp.path.join("sound.opus");
        let bytes = std::fs::read(&opus).unwrap();
        assert_eq!(&bytes[..4], b"OggS");
        assert_eq!(&bytes[28..36], b"OpusHead");
        let info = crate::readers::installed_readers().probe(&opus).unwrap();
        assert!(info.duration.is_some_and(|duration| duration.0 > 0));
        assert!(
            info.streams
                .iter()
                .any(|stream| stream.sample_rate == Some(48_000))
        );
        let opus_movie = desktop.export(ExportRequest {
            path: temp.path.join("opus.mp4"),
            short_side: 480,
            audio: opus_sound,
            ..ExportRequest::default()
        });
        assert_eq!(
            opus_movie.unwrap_err().to_string(),
            "an MP4 holds AAC, ALAC, AC-3 or E-AC-3 sound, not Opus"
        );
        let vorbis_movie = desktop.export(ExportRequest {
            path: temp.path.join("vorbis.mp4"),
            short_side: 480,
            audio: super::SoundFormat {
                codec: CodecId::Vorbis,
                ..super::SoundFormat::default()
            },
            ..ExportRequest::default()
        });
        assert_eq!(
            vorbis_movie.unwrap_err().to_string(),
            "an MP4 holds AAC, ALAC, AC-3 or E-AC-3 sound, not Vorbis"
        );

        // Vorbis alone is an Ogg file the probe reads and the shell imports
        // again as a sound as long as the probe says.
        run(
            &mut desktop,
            ExportRequest {
                path: temp.path.join("vorbis_sound.mp4"),
                picture: false,
                audio: super::SoundFormat {
                    codec: CodecId::Vorbis,
                    ..super::SoundFormat::default()
                },
                ..ExportRequest::default()
            },
        );
        let vorbis = temp.path.join("vorbis_sound.ogg");
        let bytes = std::fs::read(&vorbis).unwrap();
        assert_eq!(&bytes[..4], b"OggS");
        assert_eq!(&bytes[29..35], b"vorbis");
        let cutlass_probe::Probed::Audio { duration } = cutlass_probe::probe(&vorbis).unwrap()
        else {
            panic!("a Vorbis file probed as video");
        };
        assert!(duration > 0);
        let audios = desktop.draft().unwrap().materials.audios.len();
        desktop.import_file(&vorbis).unwrap();
        let materials = &desktop.draft().unwrap().materials.audios;
        assert_eq!(materials.len(), audios + 1);
        let imported = materials.last().unwrap();
        assert!(
            imported.path.ends_with("vorbis_sound.ogg"),
            "{}",
            imported.path
        );
        assert_eq!(imported.duration.0, duration);

        // A GIF alone, and then again beside a movie, which finds it taken.
        let gif = super::GifExport {
            short_side: 240,
            ..super::GifExport::default()
        };
        run(
            &mut desktop,
            ExportRequest {
                path: temp.path.join("loop.gif"),
                picture: false,
                sound: false,
                gif: Some(gif),
                ..ExportRequest::default()
            },
        );
        let bytes = std::fs::read(temp.path.join("loop.gif")).unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        assert!(bytes.windows(11).any(|w| w == b"NETSCAPE2.0"));
        let taken = desktop.export(ExportRequest {
            path: temp.path.join("loop.mp4"),
            short_side: 480,
            gif: Some(gif),
            ..ExportRequest::default()
        });
        assert!(matches!(taken, Err(ShellError::Overwrite(path)) if path.ends_with("loop.gif")));

        // The same animation as a WebP.
        run(
            &mut desktop,
            ExportRequest {
                path: temp.path.join("loop.webp"),
                picture: false,
                sound: false,
                gif: Some(super::GifExport { webp: true, ..gif }),
                ..ExportRequest::default()
            },
        );
        let bytes = std::fs::read(temp.path.join("loop.webp")).unwrap();
        assert_eq!(
            (&bytes[..4], &bytes[8..16]),
            (&b"RIFF"[..], &b"WEBPVP8X"[..])
        );
        assert!(bytes.windows(4).any(|w| w == b"ANMF"));
        let nothing = desktop.export(ExportRequest {
            path: temp.path.join("none.mp4"),
            picture: false,
            sound: false,
            ..ExportRequest::default()
        });
        assert!(nothing.is_err());
        assert!(!temp.path.join("loop.mp4").exists());
    }

    #[test]
    fn a_still_lands_the_canvas_at_the_playhead_as_png_or_jpeg() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(1_500_000));
        let png = temp.path.join("frame.png");
        desktop.export_still(&png).unwrap();
        assert_eq!(desktop.job().map(|job| job.label), Some("Still".to_owned()));
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Saved frame.png");
        assert_eq!(desktop.exported(), Some(png.as_path()));
        assert!(!temp.path.join(".frame.png.part").exists());
        let picture = image::open(&png).unwrap().to_rgba8();
        assert_eq!(picture.dimensions(), (64, 32));
        let [red, green, blue, alpha] = picture.get_pixel(32, 16).0;
        let near = |got: u8, want: u8| got.abs_diff(want) <= 3;
        assert!(
            near(red, 0x33) && near(green, 0x66) && near(blue, 0x99) && alpha == 255,
            "{:?}",
            (red, green, blue, alpha)
        );

        let jpeg = temp.path.join("frame.JPG");
        desktop.export_still(&jpeg).unwrap();
        land_job(&mut desktop);
        let bytes = std::fs::read(&jpeg).unwrap();
        assert_eq!(&bytes[..2], &[0xff, 0xd8]);

        let webp = temp.path.join("frame.webp");
        desktop.export_still(&webp).unwrap();
        land_job(&mut desktop);
        let bytes = std::fs::read(&webp).unwrap();
        assert_eq!((&bytes[..4], &bytes[8..12]), (&b"RIFF"[..], &b"WEBP"[..]));
        let params = CodecParams::video(CodecId::Webp, 64, 32);
        let mut decoder = cutlass_webp::WebpDecoder::open(&params).unwrap();
        let packet = Packet::video(bytes, 0, 0, 0, true);
        let pictures = decoder.decode_picture(&packet).unwrap();
        let image = &pictures[0].image;
        assert_eq!((image.width, image.height), (64, 32));
        let channels = image.samples.len() / (64 * 32);
        let at = (16 * 64 + 32) * channels;
        let near = |got: u16, want: u16| got.abs_diff(want) <= 8;
        let pixel = &image.samples[at..at + 3];
        assert!(
            near(pixel[0], 0x33) && near(pixel[1], 0x66) && near(pixel[2], 0x99),
            "{pixel:?}"
        );

        assert_eq!(
            desktop.export_still(&temp.path).unwrap_err().to_string(),
            ShellError::Io("the still path is a folder".to_owned()).to_string()
        );
    }

    #[test]
    fn a_cancelled_movie_export_leaves_no_file_and_nothing_selected_is_refused() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(None);
        let destination = temp.path.join("cut.mp4");
        let nothing = desktop.export(ExportRequest {
            path: destination.clone(),
            short_side: 480,
            span: super::ExportSpan::Selected,
            ..ExportRequest::default()
        });
        assert_eq!(nothing.unwrap_err().to_string(), "no clip is selected");
        assert!(desktop.job().is_none());

        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                ..ExportRequest::default()
            })
            .unwrap();
        desktop.cancel_job();
        // The worker sees the cancel at its next frame and removes its part;
        // the job stays until then.
        land_job(&mut desktop);
        assert!(!temp.path.join(".cut.mp4.part").exists());
        assert!(!destination.exists());
        assert!(desktop.exported().is_none());
    }

    #[test]
    fn export_writes_a_placed_still() {
        let temp = Temp::new();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        export_still(&temp.path, &picture);

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let Some(local) = smallest_png(&root) else {
            return;
        };
        let local_dir = Temp::new();
        export_still(&local_dir.path, &local);
    }

    fn png_samples(bytes: &[u8]) -> (u32, u32, Vec<u16>) {
        assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]));
        let mut decoder = cutlass_png::PngDecoder::open(&CodecParams::video(CodecId::Png, 1, 1))
            .expect("decoder");
        let picture = decoder
            .decode_picture(&Packet::video(bytes.to_vec(), 0, 1, 30, true))
            .expect("png");
        let image = &picture[0].image;
        assert_eq!(image.color, cutlass_decode::ColorType::Rgba);
        (image.width, image.height, image.samples.clone())
    }

    /// A grey frame with a vignette clip over it, exported as a PNG at the
    /// first frame: with eframe's GPU the corners are darker than the middle.
    #[test]
    fn an_export_draws_an_effect_clip_through_the_preview_gpu() {
        let instance = eframe::wgpu::Instance::new(
            eframe::wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let state = match pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) {
            Ok(state) => state,
            Err(error) if std::env::var_os(cutlass_render::REQUIRE_GPU).is_some() => {
                panic!("a GPU is required: {error}")
            }
            Err(_) => {
                eprintln!("skipped: no GPU");
                return;
            }
        };
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 16;
        draft.canvas_config.height = 16;
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "grey".into(),
            is_color_clip: true,
            solid_color: "0xFF808080".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("grey", "grey", TimeRange::new(0, 1_000_000)));
        draft
            .materials
            .video_effects
            .push(cutlass_model::MaterialVideoEffect {
                id: "fx".into(),
                effect_id: "recipe/vignette".to_owned(),
                ..cutlass_model::MaterialVideoEffect::default()
            });
        let mut row = Track::main("effects");
        row.kind = TrackType::Effect;
        let mut effect = Segment::new("fx", "fx", TimeRange::new(0, 1_000_000));
        effect.render_index = 11_000;
        row.segments.push(effect);
        // A new effect row opens at the top, over the clips it changes.
        draft.tracks.insert(0, row);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        // A shell with a preview device opens no other to export on.
        desktop.draw_exports_offscreen(|| panic!("the preview has a device"));
        desktop.attach_gpu(&state);
        let destination = temp.path.join("out.png");
        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                codec: CodecId::Png,
                replace: false,
                ..ExportRequest::default()
            })
            .unwrap();
        let (width, height, samples) = png_samples(&std::fs::read(&destination).unwrap());
        let at = |x: u32, y: u32| samples[usize::try_from((y * width + x) * 4).unwrap()];
        let (middle, corner) = (at(width / 2, height / 2), at(0, 0));
        assert!(corner + 40 < middle, "corner {corner}, middle {middle}");
        assert_eq!(desktop.export_left_out(), None);
    }

    fn export_still(dir: &Path, media: &Path) {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 16;
        draft.canvas_config.height = 16;
        let mut video = MaterialVideo::new("still");
        video.path = media.display().to_string();
        video.duration = Micros(1_000_000);
        draft.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(dir).unwrap();
        let mut desktop = shell();
        desktop.open_folder(dir).unwrap();
        let preview = desktop.preview_bytes().unwrap();
        assert!(
            preview.rgba.iter().any(|byte| *byte != 0),
            "the still did not open"
        );
        let destination = dir.join("out.png");
        desktop
            .export(ExportRequest {
                path: destination.clone(),
                short_side: 480,
                codec: CodecId::Png,
                replace: false,
                ..ExportRequest::default()
            })
            .unwrap();
        let (width, height, samples) = png_samples(&std::fs::read(&destination).unwrap());
        assert_eq!((width, height), (preview.width * 30, preview.height * 30));
        for y in 0..height {
            for x in 0..width {
                let sx = x * preview.width / width;
                let sy = y * preview.height / height;
                let from = usize::try_from((sy * preview.width + sx) * 4).unwrap();
                let to = usize::try_from((y * width + x) * 4).unwrap();
                let pixel = &preview.rgba[from..from + 4];
                assert_eq!(
                    samples[to..to + 4],
                    [
                        u16::from(pixel[0]),
                        u16::from(pixel[1]),
                        u16::from(pixel[2]),
                        u16::from(pixel[3]),
                    ]
                );
            }
        }
    }

    fn smallest_png(root: &Path) -> Option<PathBuf> {
        let entries = root.read_dir().ok()?;
        let mut best: Option<(u64, PathBuf)> = None;
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if !path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_file() || meta.len() == 0 || meta.len() > 8_000_000 {
                continue;
            }
            if best.as_ref().is_none_or(|current| meta.len() < current.0) {
                best = Some((meta.len(), path));
            }
        }
        best.map(|(_, path)| path)
    }

    fn trim_project(dir: &Path) {
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        let mut video = MaterialVideo::new("media");
        video.duration = Micros(10_000_000);
        draft.materials.videos.push(video);
        let mut first = Segment::new("clip", "media", TimeRange::new(0, 1_000_000));
        first.source_range = Some(TimeRange::new(0, 1_000_000));
        let mut second = Segment::new("next", "media", TimeRange::new(3_000_000, 500_000));
        second.source_range = Some(TimeRange::new(0, 500_000));
        draft.tracks[0].segments.push(first);
        draft.tracks[0].segments.push(second);
        Folder::new(draft).save(dir).unwrap();
    }

    fn lane_time(desktop: &Shell, time: f64) -> f64 {
        let origin = desktop.view_origin().0 as f64;
        (time - origin) * desktop.pixel_size()
    }

    /// On a packed main row, a held end drag pushes the next clip as it
    /// goes, and the draft is written only when the drag lets go.
    #[test]
    fn a_held_trim_pushes_the_next_clip_live() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = true;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        let mut video = MaterialVideo::new("media");
        video.duration = Micros(10_000_000);
        draft.materials.videos.push(video);
        for (id, start) in [("clip", 0), ("next", 1_000_000)] {
            let mut clip = Segment::new(id, "media", TimeRange::new(start, 1_000_000));
            clip.source_range = Some(TimeRange::new(0, 1_000_000));
            draft.tracks[0].segments.push(clip);
        }
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.toggle_snap();
        let clip = SegmentId::new("clip");
        let next = SegmentId::new("next");
        desktop.preview_edge(
            clip.clone(),
            TrimEdge::End,
            lane_time(&desktop, 1_500_000.0),
        );
        let (start, duration) = desktop.trim_preview(&clip).expect("the clip grows");
        assert_eq!(start, Micros(0));
        let end = duration.0;
        assert!((1_400_000..=1_600_000).contains(&end), "{end}");
        assert_eq!(
            desktop.trim_preview(&next),
            Some((Micros(end), Micros(1_000_000)))
        );
        // Nothing is written while the drag is held.
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[1].target.start,
            Micros(1_000_000)
        );
        desktop
            .trim_edge(
                clip.clone(),
                TrimEdge::End,
                lane_time(&desktop, 1_500_000.0),
            )
            .unwrap();
        assert!(desktop.trim_preview(&next).is_none());
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[1].target.start,
            Micros(end)
        );
    }

    /// On a packed main row a held start edge follows the pointer, the
    /// clip's end and what follows stay, and the clips before slide with
    /// the edge; letting go packs the row from zero again.
    #[test]
    fn a_start_edge_follows_the_pointer_and_the_clips_before_slide() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = true;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        let mut video = MaterialVideo::new("media");
        video.duration = Micros(10_000_000);
        draft.materials.videos.push(video);
        for (id, start, duration, source) in [
            ("first", 0, 1_000_000, 0),
            ("clip", 1_000_000, 2_000_000, 2_000_000),
            ("next", 3_000_000, 1_000_000, 0),
        ] {
            let mut clip = Segment::new(id, "media", TimeRange::new(start, duration));
            clip.source_range = Some(TimeRange::new(source, duration));
            draft.tracks[0].segments.push(clip);
        }
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.toggle_snap();
        let clip = SegmentId::new("clip");
        let next = SegmentId::new("next");
        let first = SegmentId::new("first");
        for pointer in [1_500_000.0, 500_000.0] {
            desktop.preview_edge(clip.clone(), TrimEdge::Start, lane_time(&desktop, pointer));
            let (start, duration) = desktop.trim_preview(&clip).expect("the edge follows");
            assert!((start.0 - pointer as i64).abs() < 100_000, "{start:?}");
            assert_eq!(start.0 + duration.0, 3_000_000);
            assert!(desktop.trim_preview(&next).is_none());
            let (first_start, first_duration) = desktop
                .trim_preview(&first)
                .expect("the clip before slides");
            assert_eq!(first_start.0 + first_duration.0, start.0);
        }
        desktop
            .trim_edge(
                clip.clone(),
                TrimEdge::Start,
                lane_time(&desktop, 1_500_000.0),
            )
            .unwrap();
        let row: Vec<_> = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.target.start.0)
            .collect();
        assert_eq!(row[0], 0);
        assert_eq!(row[1], 1_000_000);
        assert!(row[2] < 3_000_000);
    }

    #[test]
    fn a_dragged_clip_snaps_its_end_and_the_line_marks_the_end() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(2_000_000));
        let next = SegmentId::new("next");
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        // "next" is half a second long: a start 1 ms early puts its end 1 ms from the playhead.
        desktop.preview_move(next.clone(), lane_time(&desktop, 1_499_000.0), y);
        let preview = desktop.move_preview().expect("the drag is showing");
        assert_eq!(preview.start, Micros(1_500_000));
        assert_eq!(desktop.snap_line(), Some(Micros(2_000_000)));
        desktop
            .drag_segment(next.clone(), lane_time(&desktop, 1_499_000.0), y)
            .unwrap();
        let draft = desktop.draft().unwrap();
        let moved = draft.tracks[0]
            .segments
            .iter()
            .find(|segment| segment.id == next)
            .unwrap();
        assert_eq!(moved.target.start, Micros(1_500_000));
    }

    #[test]
    fn dragging_a_clip_onto_a_taken_spot_opens_a_lane_in_one_undo_step() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let before = desktop.draft().unwrap().tracks.clone();
        let next = SegmentId::new("next");
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        let x = lane_time(&desktop, 400_000.0);
        let revision = desktop.revision();

        desktop.preview_move(next.clone(), x, y);
        let preview = desktop.move_preview().expect("the drag is showing");
        assert_eq!(preview.track_id.as_str(), "new-lane");
        assert_eq!(desktop.new_lane_preview(), Some((0, TrackType::Video)));
        assert_eq!(desktop.revision(), revision);
        assert_eq!(desktop.draft().unwrap().tracks, before);

        desktop.drag_segment(next.clone(), x, y).unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), before.len() + 1);
        let opened = draft
            .tracks
            .iter()
            .find(|track| track.segments.iter().any(|segment| segment.id == next))
            .unwrap();
        assert!(!before.iter().any(|track| track.id == opened.id));
        assert_eq!(opened.kind, TrackType::Video);
        assert_eq!(opened.segments.len(), 1);
        let main = draft.tracks.iter().find(|track| track.is_main()).unwrap();
        assert_eq!(main.segments.len(), 1);

        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks, before);
    }

    #[test]
    fn a_text_card_over_an_overlay_marks_the_new_lane_it_really_opens() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.tracks[0]
            .segments
            .push(Segment::new("low", "color", TimeRange::new(0, 2_000_000)));
        let mut overlay = Track::main(cutlass_model::TrackId::new("overlay"));
        overlay.flag = cutlass_model::TrackFlag::SubVideo;
        overlay
            .segments
            .push(Segment::new("high", "color", TimeRange::new(0, 2_000_000)));
        draft.tracks.insert(0, overlay);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let card = cutlass_editor::title_style("title:default")
            .unwrap()
            .card_id();
        let overlay_row = crate::tokens::LANE_HEIGHT / 2.0;
        let x = lane_time(&desktop, 500_000.0);

        // Text never sits on a video lane: the mark is a new lane, not the overlay.
        let landing = desktop
            .library_landing(&card, x, overlay_row, None)
            .unwrap();
        let super::LibraryLanding::NewLane { row, kind, .. } = landing else {
            panic!("a text card marks the overlay it cannot go on: {landing:?}");
        };
        assert_eq!(kind, TrackType::Text);
        assert_eq!(row, 0, "the text lane opens above the overlay");

        desktop.drop_title(&card, x, overlay_row).unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(
            draft.tracks[0].kind,
            TrackType::Text,
            "it landed where marked"
        );

        // Over its own lane now, it marks that lane and the span it takes.
        let landing = desktop
            .library_landing(&card, lane_time(&desktop, 4_000_000.0), overlay_row, None)
            .unwrap();
        let text_lane = draft.tracks[0].id.clone();
        assert!(matches!(
            landing,
            super::LibraryLanding::Row { ref track_id, duration, .. }
                if *track_id == text_lane && duration == cutlass_editor::TITLE_LENGTH
        ));
    }

    #[test]
    fn the_first_drop_on_an_empty_timeline_stays_under_the_pointer() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.prepare_lane(1200.0);
        let empty = desktop.pixel_size();
        let row = crate::tokens::LANE_HEIGHT / 2.0;
        let shape = vec!["shape:Rectangle".to_owned()];
        desktop.drop_media(&shape, 40.0, row, None).unwrap();
        // The next frame lays the lanes out again; they keep their scale.
        desktop.prepare_lane(1200.0);
        assert_eq!(desktop.pixel_size(), empty);
        let start = desktop.first_start().unwrap();
        assert!(start.0 > 0);
        let x = start.0 as f64 * desktop.pixel_size()
            - desktop.view_origin().0 as f64 * desktop.pixel_size();
        assert!((x - 40.0).abs() < 2.0, "landed at {x} px");
    }

    #[test]
    fn a_library_card_dropped_in_a_gap_opens_its_own_lane_there() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.tracks[0]
            .segments
            .push(Segment::new("low", "color", TimeRange::new(0, 2_000_000)));
        let mut words = Track::main(cutlass_model::TrackId::new("words"));
        words.kind = TrackType::Text;
        words.flag = cutlass_model::TrackFlag::None;
        words
            .segments
            .push(Segment::new("hello", "text", TimeRange::new(0, 1_000_000)));
        draft.tracks.insert(0, words);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let card = cutlass_editor::title_style("title:default")
            .unwrap()
            .card_id();
        let x = lane_time(&desktop, 4_000_000.0);
        let top_row = crate::tokens::LANE_HEIGHT / 2.0;
        let before = desktop.draft().unwrap().tracks.clone();

        // The text lane has room at four seconds, but the drop is above it.
        let landing = desktop.library_landing(&card, x, top_row, Some(0));
        assert!(
            matches!(landing, Some(super::LibraryLanding::NewLane { row: 0, .. })),
            "{landing:?}"
        );
        desktop.drop_library(&card, x, top_row, Some(0)).unwrap();
        let tracks = &desktop.draft().unwrap().tracks;
        assert_eq!(tracks.len(), before.len() + 1);
        assert_eq!(tracks[0].kind, TrackType::Text);
        assert_ne!(
            tracks[0].id.as_str(),
            "words",
            "a lane opened above the text lane"
        );
        assert_eq!(tracks[0].segments.len(), 1);
        assert_eq!(tracks[1].id.as_str(), "words");
        assert_eq!(tracks[1].segments.len(), 1);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks, before, "one undo step");

        // Text may not sit under main: that gap falls back to the drop rules,
        // which put it on the text lane with room.
        let under_main = desktop.lanes().len();
        desktop
            .drop_library(&card, x, top_row, Some(under_main))
            .unwrap();
        let tracks = &desktop.draft().unwrap().tracks;
        assert_eq!(tracks.len(), before.len());
        assert_eq!(tracks[0].segments.len(), 2);
    }

    #[test]
    fn a_picture_dropped_above_main_opens_an_overlay() {
        let temp = Temp::new();
        empty_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        desktop.import_file(&picture).unwrap();
        let id = desktop.draft().unwrap().materials.videos[0]
            .id
            .as_str()
            .to_owned();
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.drop_library(&id, 0.0, y, None).unwrap();
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);

        // Main has room after the first clip, but the drop is above main.
        desktop.drop_library(&id, 0.0, y, Some(0)).unwrap();
        let tracks = &desktop.draft().unwrap().tracks;
        assert_eq!(tracks.len(), 2);
        assert!(!tracks[0].is_main());
        assert_eq!(tracks[0].flag, cutlass_model::TrackFlag::SubVideo);
        assert_eq!(tracks[0].segments.len(), 1);
        assert_eq!(tracks[1].segments.len(), 1);
    }

    #[test]
    fn a_reopened_project_opens_a_new_lane_without_reusing_a_lane_id() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let next = SegmentId::new("next");
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        let mut first = shell();
        first.open_folder(&temp.path).unwrap();
        let x = lane_time(&first, 400_000.0);
        first.drag_segment(next.clone(), x, y).unwrap();
        first.save().unwrap();
        let lanes = first.draft().unwrap().tracks.len();
        drop(first);

        // A new launch counts ids from zero again.
        let mut again = shell();
        again.open_folder(&temp.path).unwrap();
        let main_clip = again
            .draft()
            .unwrap()
            .tracks
            .iter()
            .find(|track| track.is_main())
            .and_then(|track| track.segments.first())
            .map(|segment| segment.id.clone())
            .unwrap();
        // Onto the overlay row, over "next": no room, so a lane opens.
        let x = lane_time(&again, 400_000.0);
        again.drag_segment(main_clip, x, y).unwrap();
        assert_eq!(again.draft().unwrap().tracks.len(), lanes + 1);
    }

    #[test]
    fn trimming_an_edge_updates_the_source_and_a_locked_lane_refuses() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let id = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
        let revision = desktop.revision();
        desktop
            .trim_edge(id.clone(), TrimEdge::End, lane_time(&desktop, 1_000_000.0))
            .unwrap();
        assert_eq!(desktop.revision(), revision);
        desktop
            .trim_edge(id.clone(), TrimEdge::End, lane_time(&desktop, 2_000_000.0))
            .unwrap();
        let segment = &desktop.draft().unwrap().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(0, 2_000_000));
        assert_eq!(segment.source_range, Some(TimeRange::new(0, 2_000_000)));
        desktop.undo().unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .target
                .duration,
            Micros(1_000_000)
        );
        desktop
            .trim_edge(id.clone(), TrimEdge::End, lane_time(&desktop, 4_000_000.0))
            .unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.end(),
            Micros(3_000_000)
        );
        desktop.undo().unwrap();
        desktop.seek(Micros(1_500_000));
        desktop.preview_edge(id.clone(), TrimEdge::End, lane_time(&desktop, 1_500_500.0));
        assert_eq!(desktop.snap_line(), Some(Micros(1_500_000)));
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .target
                .duration,
            Micros(1_000_000)
        );
        desktop.cancel_clip_drag();
        let track = desktop.lanes()[0].track_id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        let error = desktop
            .trim_edge(id, TrimEdge::End, lane_time(&desktop, 2_000_000.0))
            .unwrap_err();
        assert_eq!(error.to_string(), "the track is locked");
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .target
                .duration,
            Micros(1_000_000)
        );
    }

    #[test]
    fn crop_keeps_the_middle_of_a_picture() {
        let mut bare = shell();
        assert!(!bare.crop_enabled());
        assert_eq!(
            bare.toggle_crop().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 4;
        draft.canvas_config.height = 4;
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip".to_owned();
        video.duration = Micros(2_000_000);
        video.crop_ratio = "16:9".to_owned();
        video.crop_scale = 2.0;
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 2_000_000),
        ));
        draft.tracks[0].segments.push(Segment::new(
            "again",
            "picture",
            TimeRange::new(3_000_000, 1_000_000),
        ));
        draft.tracks[0].segments.push(Segment::new(
            "plain",
            "plain",
            TimeRange::new(5_000_000, 100_000),
        ));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("compound"),
            ..MaterialDraft::default()
        });
        let mut compound = Track::main("compound");
        compound.kind = TrackType::Composition;
        compound.segments.push(Segment::new(
            "compound",
            "compound",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(compound);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("plain")));
        assert!(!desktop.crop_enabled());
        assert_eq!(
            desktop.toggle_crop().unwrap_err().to_string(),
            "a crop belongs on a picture"
        );
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.crop_enabled());
        assert!(desktop.reverse_enabled());
        desktop.select(Some(SegmentId::new("caption")));
        assert!(desktop.rotate_enabled());
        assert!(!desktop.crop_enabled());

        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.crop_enabled());
        assert!(!desktop.cropped());
        desktop.toggle_crop().unwrap();
        assert!(desktop.cropped());
        // "again" shows the same video; the crop is this clip's alone.
        let draft = desktop.draft().unwrap();
        let own = &draft.tracks[0].segments[0].material_id;
        let video = draft
            .materials
            .videos
            .iter()
            .find(|video| &video.id == own)
            .unwrap();
        assert_eq!(video.crop, super::center_crop());
        assert_eq!(video.crop_ratio, "16:9");
        assert_eq!(video.crop_scale, 2.0);
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target,
            TimeRange::new(0, 2_000_000)
        );
        desktop.select(Some(SegmentId::new("again")));
        assert!(!desktop.cropped());
        desktop.select(Some(SegmentId::new("picture")));
        desktop.undo().unwrap();
        assert!(!desktop.cropped());
        desktop.redo().unwrap();
        assert!(desktop.cropped());
        desktop.toggle_crop().unwrap();
        assert!(!desktop.cropped());
        assert_eq!(
            desktop.draft().unwrap().materials.videos[0].crop,
            Crop::default()
        );

        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop.toggle_crop().unwrap_err();
        assert_eq!(locked.to_string(), "the track is locked");
        assert!(!desktop.cropped());

        desktop.select(Some(SegmentId::new("compound")));
        assert!(desktop.crop_enabled());
        assert!(desktop.mirror_enabled());
        assert!(!desktop.freeze_enabled());
        desktop.toggle_crop().unwrap();
        assert!(desktop.cropped());
        assert_eq!(
            desktop.draft().unwrap().materials.drafts[0].crop,
            super::center_crop()
        );
        // The shared video and the picture's own copy; a compound adds none.
        assert_eq!(desktop.draft().unwrap().materials.videos.len(), 2);
        desktop.toggle_crop().unwrap();
        assert_eq!(
            desktop.draft().unwrap().materials.drafts[0].crop,
            Crop::default()
        );
    }

    struct CaptionStandIn {
        words: Vec<RecognizedWord>,
    }

    impl Recognizer for CaptionStandIn {
        fn sample_rate(&self) -> u32 {
            16_000
        }

        fn recognize(&self, pcm: &Pcm) -> Result<Vec<Utterance>, RecognizeError> {
            if pcm.sample_rate != self.sample_rate() || pcm.samples.is_empty() {
                return Err(RecognizeError::SampleRate {
                    expected: self.sample_rate(),
                    actual: pcm.sample_rate,
                });
            }
            Ok(vec![Utterance {
                words: self.words.clone(),
            }])
        }
    }

    struct CaptionTone;

    impl PcmSource for CaptionTone {
        fn read(&mut self, range: &TimeRange) -> Result<Pcm, PrepareError> {
            if range.duration.0 <= 0 || range.start.0 < 0 {
                return Err(PrepareError::Range);
            }
            Ok(Pcm {
                sample_rate: 16_000,
                samples: vec![0.0; 16],
            })
        }
    }

    #[test]
    fn split_scenes_cuts_a_video_where_the_picture_changes() {
        let mut bare = shell();
        assert!(!bare.split_scenes_enabled());
        assert_eq!(
            bare.split_scenes().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip".to_owned();
        video.duration = Micros(1_200_000);
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 1_200_000));
        picture.source_range = Some(TimeRange::new(0, 1_200_000));
        draft.tracks[0].segments.push(picture);
        let mut joined = Segment::new("joined", "picture", TimeRange::new(8_000_000, 1_200_000));
        joined.source_range = Some(TimeRange::new(0, 1_200_000));
        joined.extra_material_refs.push(MaterialId::new("blend"));
        draft.tracks[0].segments.push(joined);
        draft.materials.transitions.push(MaterialTransition {
            id: MaterialId::new("blend"),
            duration: Micros(500_000),
            is_overlap: false,
            ..MaterialTransition::default()
        });
        let mut held = MaterialVideo::new("held");
        held.path = "clip".to_owned();
        held.duration = Micros(1_000_000);
        held.freeze = Some(FreezeInfo::default());
        draft.materials.videos.push(held);
        draft.tracks[0].segments.push(Segment::new(
            "held",
            "held",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        let mut silent = MaterialVideo::new("silent");
        silent.duration = Micros(1_000_000);
        draft.materials.videos.push(silent);
        draft.tracks[0].segments.push(Segment::new(
            "silent",
            "silent",
            TimeRange::new(4_000_000, 1_000_000),
        ));
        draft.tracks[0].segments.push(Segment::new(
            "plain",
            "plain",
            TimeRange::new(6_000_000, 100_000),
        ));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(None);
        assert_eq!(
            desktop.split_scenes().unwrap_err().to_string(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("plain")));
        assert!(!desktop.split_scenes_enabled());
        assert_eq!(
            desktop.split_scenes().unwrap_err().to_string(),
            "a scene split belongs on video"
        );
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.split_scenes_enabled());
        desktop.select(Some(SegmentId::new("caption")));
        assert!(!desktop.split_scenes_enabled());

        desktop.select(Some(SegmentId::new("silent")));
        assert!(desktop.split_scenes_enabled());
        assert_eq!(
            desktop.split_scenes().unwrap_err().to_string(),
            "the clip has no picture"
        );
        desktop.select(Some(SegmentId::new("held")));
        assert_eq!(
            desktop.split_scenes().unwrap_err().to_string(),
            "a held frame has one scene"
        );

        let main = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(main.clone(), TrackAttribute::LOCK)
            .unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        assert_eq!(
            desktop.split_scenes().unwrap_err().to_string(),
            "the track is locked"
        );
        desktop
            .toggle_attribute(main, TrackAttribute::LOCK)
            .unwrap();

        assert_eq!(
            desktop
                .split_scenes_at(&[Micros(1_000)])
                .unwrap_err()
                .to_string(),
            "no scene change was found"
        );
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 5);

        desktop
            .split_scenes_at(&[Micros(400_000), Micros(800_000)])
            .unwrap();
        let segments = &desktop.draft().unwrap().tracks[0].segments;
        assert_eq!(segments.len(), 7);
        assert_eq!(segments[0].id.as_str(), "picture");
        assert_eq!(segments[0].target, TimeRange::new(0, 400_000));
        assert_eq!(segments[0].source_range, Some(TimeRange::new(0, 400_000)));
        assert_eq!(segments[1].target, TimeRange::new(400_000, 400_000));
        assert_eq!(
            segments[1].source_range,
            Some(TimeRange::new(400_000, 400_000))
        );
        assert_eq!(segments[2].target, TimeRange::new(800_000, 400_000));
        assert_eq!(
            segments[2].source_range,
            Some(TimeRange::new(800_000, 400_000))
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 5);
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target,
            TimeRange::new(0, 1_200_000)
        );

        desktop.select(Some(SegmentId::new("joined")));
        desktop
            .split_scenes_at(&[Micros(8_400_000), Micros(8_800_000)])
            .unwrap();
        let joined = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .find(|segment| segment.id.as_str() == "joined")
            .expect("joined")
            .clone();
        assert_eq!(joined.target, TimeRange::new(8_000_000, 400_000));
        assert_eq!(
            desktop.draft().unwrap().tracks[0]
                .segments
                .iter()
                .filter(|segment| segment.target.start == Micros(8_800_000))
                .count(),
            0
        );
    }

    #[test]
    fn q_and_w_delete_either_side_of_the_playhead_and_command_a_selects_every_clip() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "b",
            "media",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.magnet_enabled());
        let targets = |desktop: &Shell| -> Vec<TimeRange> {
            desktop.draft().unwrap().tracks[0]
                .segments
                .iter()
                .map(|segment| segment.target.clone())
                .collect()
        };

        desktop.seek(Micros(400_000));
        desktop.run_shortcut("q").unwrap();
        assert_eq!(
            targets(&desktop),
            [
                TimeRange::new(0, 600_000),
                TimeRange::new(600_000, 1_000_000)
            ]
        );
        assert_eq!(desktop.playhead(), Micros(0));
        assert_eq!(desktop.selection(), [SegmentId::new("a")]);

        desktop.seek(Micros(300_000));
        desktop.run_shortcut("w").unwrap();
        assert_eq!(
            targets(&desktop),
            [
                TimeRange::new(0, 300_000),
                TimeRange::new(300_000, 1_000_000)
            ]
        );
        assert_eq!(desktop.playhead(), Micros(300_000));

        desktop.seek(Micros(310_000));
        assert_eq!(
            desktop.run_shortcut("q").unwrap_err().to_string(),
            "delete is not available"
        );

        desktop.undo().unwrap();
        assert_eq!(targets(&desktop)[0], TimeRange::new(0, 600_000));
        let redo = if cfg!(target_os = "macos") {
            "ctrl+y"
        } else {
            "primary+y"
        };
        desktop.run_shortcut(redo).unwrap();
        assert_eq!(targets(&desktop)[0], TimeRange::new(0, 300_000));

        desktop.run_shortcut("primary+a").unwrap();
        assert_eq!(
            desktop.selection(),
            [SegmentId::new("a"), SegmentId::new("b")]
        );
    }

    #[test]
    fn the_card_plus_adds_at_the_end_of_the_matching_lane() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        let mut picture = MaterialVideo::new("picture");
        picture.duration = Micros(500_000);
        draft.materials.videos.push(picture);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            duration: Micros(300_000),
            ..MaterialAudio::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "picture", TimeRange::new(0, 1_000_000)));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();

        desktop.add_medium("picture").unwrap();
        let main = &desktop.draft().unwrap().tracks[0];
        assert_eq!(main.segments[1].target, TimeRange::new(1_000_000, 500_000));
        assert_eq!(desktop.playhead(), Micros(1_000_000));

        desktop.add_medium("tone").unwrap();
        desktop.add_medium("tone").unwrap();
        let draft = desktop.draft().unwrap();
        let sound: Vec<&Track> = draft
            .tracks
            .iter()
            .filter(|track| track.kind == TrackType::Audio)
            .collect();
        assert_eq!(sound.len(), 1);
        assert_eq!(
            sound[0]
                .segments
                .iter()
                .map(|segment| segment.target.clone())
                .collect::<Vec<_>>(),
            [TimeRange::new(0, 300_000), TimeRange::new(300_000, 300_000)]
        );
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert!(
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .all(|track| track.kind != TrackType::Audio)
        );
        assert_eq!(
            desktop.add_medium("missing").unwrap_err().to_string(),
            "the media is not in the library"
        );
    }

    #[test]
    fn shift_command_s_extracts_the_audio() {
        let mut bare = shell();
        assert_eq!(
            bare.run_shortcut("primary+shift+s")
                .unwrap_err()
                .to_string(),
            "no project is open"
        );
    }

    /// Real movies from `../local-files`: one recorded with no sound and
    /// one with. Skipped where that folder is missing, as on CI.
    #[test]
    fn a_movie_with_no_sound_has_none_to_extract_or_hear() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let quiet = root.join("7150172-hd_720_1280_50fps.mp4");
        let loud = root.join("IMG_9420.MOV");
        if !quiet.is_file() || !loud.is_file() {
            eprintln!("skipped: {} is missing", root.display());
            return;
        }
        for (movie, sounds) in [(quiet, false), (loud, true)] {
            let temp = Temp::new();
            let draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
            Folder::new(draft).save(&temp.path).unwrap();
            let mut desktop = shell();
            desktop.open_folder(&temp.path).unwrap();
            assert!(!desktop.extract_audio_enabled(), "nothing is selected");
            desktop.select(Some(SegmentId::new("movie")));
            assert_eq!(
                desktop.extract_audio_enabled(),
                sounds,
                "{}",
                movie.display()
            );
            assert_eq!(desktop.transcribe_enabled(), sounds);
            assert!(!desktop.recover_audio_enabled());
            // Asked again, the answer comes from what was read the first time.
            assert_eq!(desktop.sound_known.borrow().len(), 1);
            assert_eq!(desktop.extract_audio_enabled(), sounds);
            assert_eq!(desktop.sound_known.borrow().len(), 1);
        }
    }

    /// Two pictures on main, a title above and a sound under.
    fn mixed_project(dir: &Path) {
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut movie = MaterialVideo::new("movie");
        movie.kind = "video".to_owned();
        draft.materials.videos.push(movie);
        for (id, start) in [("a", 0), ("b", 2_000_000)] {
            draft.tracks[0].segments.push(Segment::new(
                id,
                "movie",
                TimeRange::new(start, 1_000_000),
            ));
        }
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        Folder::new(draft).save(dir).unwrap();
    }

    fn picked(desktop: &Shell) -> Vec<&str> {
        let mut ids: Vec<&str> = desktop.selection().iter().map(SegmentId::as_str).collect();
        ids.sort_unstable();
        ids
    }

    #[test]
    fn grouped_clips_are_picked_and_moved_as_one() {
        let temp = Temp::new();
        mixed_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let id = |name: &str| SegmentId::new(name);

        // One clip, or none, is nothing to group.
        assert!(!desktop.group_enabled() && !desktop.ungroup_enabled());
        desktop.select(Some(id("a")));
        assert!(!desktop.group_enabled());
        assert_eq!(
            desktop.group_selected().unwrap_err().to_string(),
            "pick two or more clips to group"
        );

        desktop.select_box([id("a"), id("tone")], false);
        assert!(desktop.group_enabled());
        desktop.run_action("group").unwrap();
        assert_eq!(desktop.notice(), "Grouped 2 clips");
        // The same clips again are one group already.
        assert!(!desktop.group_enabled());
        assert!(desktop.ungroup_enabled());

        // A click on either picks both; a click elsewhere, neither.
        desktop.select(Some(id("tone")));
        assert_eq!(picked(&desktop), ["a", "tone"]);
        assert_eq!(
            desktop.selected(),
            Some(&id("tone")),
            "the one clicked leads"
        );
        desktop.select(Some(id("b")));
        assert_eq!(picked(&desktop), ["b"]);
        // With Shift, the group comes and goes whole.
        desktop.toggle_selected(id("a"));
        assert_eq!(picked(&desktop), ["a", "b", "tone"]);
        desktop.toggle_selected(id("tone"));
        assert_eq!(picked(&desktop), ["b"]);

        // Dragged, the picture takes its sound along.
        desktop.pixel_size = 0.001;
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop
            .drag_segment(id("a"), lane_time(&desktop, 500_000.0), y)
            .unwrap();
        let starts = |desktop: &Shell| -> Vec<(String, i64)> {
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .map(|segment| (segment.id.as_str().to_owned(), segment.target.start.0))
                .collect()
        };
        assert!(starts(&desktop).contains(&("a".to_owned(), 500_000)));
        assert!(starts(&desktop).contains(&("tone".to_owned(), 500_000)));
        assert!(starts(&desktop).contains(&("b".to_owned(), 2_000_000)));

        // Ungrouped, each is picked alone again. One undo regroups.
        desktop.select(Some(id("a")));
        desktop.run_action("ungroup").unwrap();
        assert_eq!(desktop.notice(), "Ungrouped");
        desktop.select(Some(id("a")));
        assert_eq!(picked(&desktop), ["a"]);
        assert!(!desktop.ungroup_enabled());
        desktop.undo().unwrap();
        desktop.select(Some(id("a")));
        assert_eq!(picked(&desktop), ["a", "tone"]);
    }

    #[test]
    fn attributes_copied_from_one_clip_are_pasted_on_others() {
        let temp = Temp::new();
        mixed_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let id = |name: &str| SegmentId::new(name);
        assert!(!desktop.copy_attributes_enabled() && !desktop.paste_attributes_enabled());
        assert_eq!(
            desktop.paste_attributes().unwrap_err().to_string(),
            "no attributes are copied"
        );

        // Shape the first picture, then copy what it has.
        desktop.select(Some(id("a")));
        desktop
            .apply_requests(&[
                super::Request::SetOpacity {
                    segment_id: id("a"),
                    opacity: 0.5,
                },
                super::Request::SetVolume {
                    segment_id: id("a"),
                    volume: 0.25,
                },
            ])
            .unwrap();
        assert!(desktop.copy_attributes_enabled());
        desktop.run_action("copy_attributes").unwrap();
        assert_eq!(desktop.notice(), "Copied attributes");
        // Two clips picked is no clip to copy from.
        desktop.select_box([id("a"), id("b")], false);
        assert!(!desktop.copy_attributes_enabled());
        assert!(desktop.copy_attributes().is_err());

        // Pasted on the other picture and the sound: each takes its part.
        desktop.select_box([id("b"), id("tone")], false);
        assert!(desktop.paste_attributes_enabled());
        desktop.run_action("paste_attributes").unwrap();
        assert_eq!(desktop.notice(), "Pasted attributes on 2 clips");
        let clip = |desktop: &Shell, name: &str| -> Segment {
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| segment.id.as_str() == name)
                .unwrap()
                .clone()
        };
        assert_eq!(clip(&desktop, "b").clip.alpha, 0.5);
        assert_eq!(clip(&desktop, "b").volume, 0.25);
        assert_eq!(clip(&desktop, "tone").volume, 0.25);
        assert_eq!(clip(&desktop, "tone").clip.alpha, 1.0);
        // One undo takes the paste back from both.
        desktop.undo().unwrap();
        assert_eq!(clip(&desktop, "b").clip.alpha, 1.0);
        assert_eq!(clip(&desktop, "tone").volume, 1.0);
        // The copy is still held, to paste again.
        assert!(desktop.paste_attributes_enabled());
    }

    #[test]
    fn a_clip_whose_file_is_gone_is_linked_to_where_it_is_now() {
        let temp = Temp::new();
        let project = temp.path.join("project");
        let gone = temp.path.join("moved-away.png");
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        // Two materials on the one missing still, and one that has its file.
        let pattern = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        for (id, path) in [("first", &gone), ("second", &gone), ("here", &pattern)] {
            let mut still = MaterialVideo::new(id);
            still.kind = "photo".to_owned();
            still.path = path.to_string_lossy().into_owned();
            draft.materials.videos.push(still);
        }
        for (id, start) in [("first", 0), ("second", 1_000_000), ("here", 2_000_000)] {
            let mut clip = Segment::new(id, id, TimeRange::new(start, 1_000_000));
            clip.clip.alpha = 0.5;
            draft.tracks[0].segments.push(clip);
        }
        Folder::new(draft).save(&project).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();

        // Only a clip whose file is missing can be linked.
        assert!(!desktop.link_media_enabled(), "nothing is selected");
        desktop.select(Some(SegmentId::new("here")));
        assert!(!desktop.link_media_enabled(), "its file is there");
        desktop.select(Some(SegmentId::new("first")));
        assert!(desktop.link_media_enabled());

        // A file that is not media is refused and nothing changes.
        let before = desktop.draft().unwrap().clone();
        let text = temp.path.join("notes.txt");
        std::fs::write(&text, b"not a picture").unwrap();
        desktop.start_link(&text).unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.draft().unwrap(), &before);
        assert!(desktop.link_media_enabled());

        // Linked, both clips of the missing file play the new one, and the
        // clip keeps what was done to it.
        desktop.start_link(&pattern).unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Linked 2 materials to pattern.png");
        let draft = desktop.draft().unwrap();
        for id in ["first", "second"] {
            let material = draft
                .materials
                .videos
                .iter()
                .find(|video| video.id.as_str() == id)
                .unwrap();
            assert!(material.path.ends_with("pattern.png"), "{}", material.path);
            assert_eq!((material.width, material.height), (16, 16));
        }
        assert_eq!(draft.tracks[0].segments[0].clip.alpha, 0.5);
        assert_eq!(draft.tracks[0].segments, before.tracks[0].segments);
        assert!(!desktop.link_media_enabled(), "its file is there now");
        // One undo unlinks both.
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);
        assert!(desktop.link_media_enabled());
    }

    #[test]
    fn several_picked_keyframes_move_and_delete_together() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut clip = Segment::new("a", "color", TimeRange::new(2_000_000, 6_000_000));
        for offset in [0, 1_000_000, 2_000_000, 4_000_000] {
            cutlass_model::put_key(&mut clip, "KFTypePositionX", Micros(offset), 0.0);
        }
        draft.tracks[0].segments.push(clip);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let id = SegmentId::new("a");
        desktop.select(Some(id.clone()));
        let at = |seconds: i64| Micros(seconds * 1_000_000);
        let picked = |desktop: &Shell| -> Vec<i64> {
            desktop
                .selected_clip_keys()
                .iter()
                .map(|(_, time)| time.0 / 1_000_000)
                .collect()
        };

        // A plain pick is alone; a toggle adds, and takes out again.
        desktop.select_clip_key(&id, at(3));
        desktop.toggle_clip_key(&id, at(4));
        desktop.toggle_clip_key(&id, at(6));
        assert_eq!(picked(&desktop), [3, 4, 6]);
        assert!(desktop.clip_key_picked(&id, at(4)));
        desktop.toggle_clip_key(&id, at(6));
        assert_eq!(picked(&desktop), [3, 4]);
        // A time with no key adds nothing.
        desktop.toggle_clip_key(&id, Micros(3_500_000));
        assert_eq!(picked(&desktop), [3, 4]);
        assert!(!desktop.clip_key_picked(&id, at(6)));

        // Dragging one of the two a second later takes both, as one step.
        desktop.move_clip_key(&id, at(3), at(4)).unwrap();
        assert_eq!(desktop.clip_key_times(&id), [at(2), at(4), at(5), at(6)]);
        assert_eq!(picked(&desktop), [4, 5]);
        // They stop where the last of them meets the key that is not
        // moving, and at the clip's start the other way.
        assert_eq!(
            desktop
                .move_clip_key(&id, at(4), at(5))
                .unwrap_err()
                .to_string(),
            "a key is already there"
        );
        desktop.move_clip_key(&id, at(4), at(-9)).unwrap_err();
        assert_eq!(picked(&desktop), [4, 5]);
        desktop.undo().unwrap();
        assert_eq!(desktop.clip_key_times(&id), [at(2), at(3), at(4), at(6)]);

        // Delete takes every picked key in one step and leaves the clip.
        desktop.select_clip_key(&id, at(3));
        desktop.toggle_clip_key(&id, at(6));
        desktop.run_action("delete").unwrap();
        assert_eq!(desktop.clip_key_times(&id), [at(2), at(4)]);
        assert!(desktop.selected_clip_keys().is_empty());
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 1);
        desktop.undo().unwrap();
        assert_eq!(desktop.clip_key_times(&id).len(), 4);

        // A key dragged that is not one of the picked ones moves alone and
        // becomes the only pick.
        desktop.select_clip_key(&id, at(3));
        desktop.toggle_clip_key(&id, at(4));
        desktop.move_clip_key(&id, at(6), at(7)).unwrap();
        assert_eq!(picked(&desktop), [7]);
    }

    #[test]
    fn delete_takes_a_picked_keyframe_before_the_clip_it_is_on() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut clip = Segment::new("a", "color", TimeRange::new(2_000_000, 4_000_000));
        // Position keyed at the clip's start and a second in; opacity
        // keyed a second in as well.
        for offset in [0, 1_000_000] {
            cutlass_model::put_key(&mut clip, "KFTypePositionX", Micros(offset), 0.0);
        }
        cutlass_model::put_key(&mut clip, "KFTypeAlpha", Micros(1_000_000), 0.5);
        draft.tracks[0].segments.push(clip);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let id = SegmentId::new("a");
        desktop.select(Some(id.clone()));
        assert_eq!(
            desktop.clip_key_times(&id),
            [Micros(2_000_000), Micros(3_000_000)]
        );
        assert!(desktop.selected_clip_key().is_none());

        // A time with no key picks nothing.
        desktop.select_clip_key(&id, Micros(2_500_000));
        assert!(desktop.selected_clip_key().is_none());
        assert_eq!(
            desktop.remove_selected_key().unwrap_err().to_string(),
            "no keyframe is selected"
        );

        // The key a second in is picked; Delete takes it, on every setting
        // keyed there, and leaves the clip and its other key.
        desktop.select_clip_key(&id, Micros(3_000_000));
        assert_eq!(
            desktop.selected_clip_key(),
            Some((id.clone(), Micros(3_000_000)))
        );
        desktop.run_action("delete").unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 1);
        assert_eq!(desktop.clip_key_times(&id), [Micros(2_000_000)]);
        assert!(desktop.selected_clip_key().is_none());
        assert_eq!(
            desktop.selection(),
            std::slice::from_ref(&id),
            "the clip stays picked"
        );
        // One undo brings the key back on both settings.
        desktop.undo().unwrap();
        assert_eq!(desktop.clip_key_times(&id).len(), 2);
        let keyed = |desktop: &Shell, property: &str| {
            desktop.draft().unwrap().tracks[0].segments[0]
                .common_keyframes
                .iter()
                .find(|group| group.property_type == property)
                .map_or(0, |group| group.keyframe_list.len())
        };
        assert_eq!(
            (
                keyed(&desktop, "KFTypePositionX"),
                keyed(&desktop, "KFTypeAlpha")
            ),
            (2, 1)
        );

        // A key dragged stays the picked one at its new time.
        desktop.select_clip_key(&id, Micros(3_000_000));
        desktop
            .move_clip_key(&id, Micros(3_000_000), Micros(4_000_000))
            .unwrap();
        assert_eq!(
            desktop.selected_clip_key(),
            Some((id.clone(), Micros(4_000_000)))
        );
        // Picking the clip again lets go of the key, so Delete takes the
        // clip as before.
        desktop.select(Some(id.clone()));
        assert!(desktop.selected_clip_key().is_none());
        desktop.run_action("delete").unwrap();
        assert!(desktop.draft().unwrap().tracks[0].segments.is_empty());
    }

    #[test]
    fn several_picked_clips_say_what_they_are_between_them() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut movie = MaterialVideo::new("movie");
        movie.kind = "video".to_owned();
        let mut quiet = MaterialVideo::new("quiet");
        quiet.kind = "video".to_owned();
        quiet.has_sound_separated = true;
        let mut photo = MaterialVideo::new("photo");
        photo.kind = "photo".to_owned();
        draft.materials.videos.extend([movie, quiet, photo]);
        for (id, start) in [("movie", 0), ("quiet", 1_000_000), ("photo", 2_000_000)] {
            draft.tracks[0]
                .segments
                .push(Segment::new(id, id, TimeRange::new(start, 1_000_000)));
        }
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("title"),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words
            .segments
            .push(Segment::new("title", "title", TimeRange::new(0, 1_000_000)));
        draft.tracks.insert(0, words);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let mut mix = |ids: &[&str]| {
            desktop.select_box(ids.iter().map(|id| SegmentId::new(*id)), false);
            let mix = desktop.selection_mix();
            (mix.sound, mix.compound)
        };
        // A movie and a sound, and with a title among them: there is sound.
        assert_eq!(mix(&["movie", "tone"]), (true, false));
        assert_eq!(mix(&["movie", "tone", "title"]), (true, false));
        // A photo and a movie whose sound was extracted have none.
        assert_eq!(mix(&["quiet", "photo"]), (false, false));
        assert_eq!(mix(&["title", "photo"]), (false, false));
        // Made into one, the two are a compound clip.
        desktop.select_box([SegmentId::new("movie"), SegmentId::new("quiet")], false);
        desktop.create_compound().unwrap();
        let compound = desktop.selection()[0].clone();
        desktop.select_box([compound, SegmentId::new("title")], false);
        assert!(desktop.selection_mix().compound);
        desktop.select(None);
        assert_eq!(desktop.selection_mix(), super::SelectionMix::default());
    }

    #[test]
    fn a_clip_whose_sound_was_extracted_recovers_it() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut quiet = MaterialVideo::new("quiet");
        quiet.kind = "video".to_owned();
        quiet.path = "clip.mp4".to_owned();
        quiet.duration = Micros(1_000_000);
        // As Extract audio leaves it once the sound clip has been deleted.
        quiet.has_sound_separated = true;
        let mut loud = quiet.clone();
        loud.id = MaterialId::new("loud");
        loud.has_sound_separated = false;
        draft.materials.videos.extend([quiet, loud]);
        for (id, material, start) in [("quiet", "quiet", 0), ("loud", "loud", 1_000_000)] {
            draft.tracks[0].segments.push(Segment::new(
                id,
                material,
                TimeRange::new(start, 1_000_000),
            ));
        }
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();

        // A clip with its sound: nothing to recover, and it can be heard.
        desktop.select(Some(SegmentId::new("loud")));
        assert!(!desktop.recover_audio_enabled());
        assert!(desktop.transcribe_enabled());
        assert_eq!(
            desktop.recover_audio().unwrap_err().to_string(),
            "the clip still has its sound"
        );

        // The clip without it: no transcript, no second extract, and the
        // mix leaves it out.
        desktop.select(Some(SegmentId::new("quiet")));
        assert!(desktop.recover_audio_enabled());
        assert!(!desktop.transcribe_enabled());
        let silent = |desktop: &Shell, id: &str| {
            let draft = desktop.draft().unwrap();
            let segment = draft.tracks[0]
                .segments
                .iter()
                .find(|segment| segment.id.as_str() == id)
                .unwrap();
            !cutlass_engine::contributes_sound(draft, segment)
        };
        assert!(silent(&desktop, "quiet"));
        assert!(!silent(&desktop, "loud"));

        // Recover gives it back in one undo step; the shortcut that
        // extracts does the same while the sound is off.
        desktop.recover_audio().unwrap();
        assert_eq!(desktop.notice(), "The clip has its sound again");
        assert!(!silent(&desktop, "quiet"));
        assert!(!desktop.recover_audio_enabled());
        assert!(desktop.transcribe_enabled());
        desktop.undo().unwrap();
        assert!(silent(&desktop, "quiet"));
        desktop.run_action("extract_audio").unwrap();
        assert!(!silent(&desktop, "quiet"));
    }

    #[test]
    fn extract_audio_places_the_sound_on_its_own_clip() {
        let mut bare = shell();
        assert!(!bare.extract_audio_enabled());
        assert_eq!(
            bare.extract_audio().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        video.duration = Micros(1_000_000);
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 1_000_000));
        picture.source_range = Some(TimeRange::new(0, 1_000_000));
        picture.speed = 2.0;
        draft.tracks[0].segments.push(picture);
        let mut silent = MaterialVideo::new("silent");
        silent.duration = Micros(500_000);
        draft.materials.videos.push(silent);
        draft.tracks[0].segments.push(Segment::new(
            "silent",
            "silent",
            TimeRange::new(2_000_000, 500_000),
        ));
        let mut parent = MaterialVideo::new("parent");
        parent.path = "../clip.mp4".to_owned();
        parent.duration = Micros(500_000);
        draft.materials.videos.push(parent);
        draft.tracks[0].segments.push(Segment::new(
            "parent",
            "parent",
            TimeRange::new(3_000_000, 500_000),
        ));
        draft.tracks[0].segments.push(Segment::new(
            "plain",
            "plain",
            TimeRange::new(4_000_000, 100_000),
        ));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("tone");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 500_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 500_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(None);
        assert_eq!(
            desktop.extract_audio().unwrap_err().to_string(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("plain")));
        assert!(!desktop.extract_audio_enabled());
        assert_eq!(
            desktop.extract_audio().unwrap_err().to_string(),
            "an extract belongs on video"
        );
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.extract_audio_enabled());
        desktop.select(Some(SegmentId::new("caption")));
        assert!(!desktop.extract_audio_enabled());

        desktop.select(Some(SegmentId::new("silent")));
        assert!(desktop.extract_audio_enabled());
        assert_eq!(
            desktop.extract_audio().unwrap_err().to_string(),
            "the clip has no sound"
        );
        desktop.select(Some(SegmentId::new("parent")));
        assert_eq!(
            desktop.extract_audio().unwrap_err().to_string(),
            "the clip has no sound"
        );

        let main = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(main.clone(), TrackAttribute::LOCK)
            .unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        assert_eq!(
            desktop.extract_sound().unwrap_err().to_string(),
            "the track is locked"
        );
        desktop
            .toggle_attribute(main, TrackAttribute::LOCK)
            .unwrap();

        desktop.extract_sound().unwrap();
        let draft = desktop.draft().unwrap();
        let lane = draft
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Audio && track.id.as_str() != "tone")
            .expect("sound");
        assert_eq!(lane.segments.len(), 1);
        assert_eq!(lane.segments[0].target, TimeRange::new(0, 1_000_000));
        assert_eq!(lane.segments[0].speed, 2.0);
        assert_eq!(draft.materials.audios.len(), 2);
        // The clip's own copy of the library's card says its sound is apart.
        let (picture, _) = super::placed(draft, &SegmentId::new("picture")).expect("picture");
        assert_ne!(picture.material_id.as_str(), "picture");
        assert!(
            draft
                .materials
                .audios
                .iter()
                .any(|audio| audio.kind == "video_original_sound"
                    && audio.video_id == picture.material_id)
        );
        assert_eq!(
            desktop.extract_sound().unwrap_err().to_string(),
            "the sound is already on its own clip"
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().materials.audios.len(), 1);
        desktop.extract_sound().unwrap();
        assert_eq!(desktop.draft().unwrap().materials.audios.len(), 2);
    }

    #[test]
    fn a_fresh_transcript_draws_with_no_edit() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 320;
        draft.canvas_config.height = 180;
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("talk"),
            path: "/talk.wav".to_owned(),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("sound");
        track.kind = TrackType::Audio;
        track
            .segments
            .push(Segment::new("talk", "talk", TimeRange::new(0, 2_000_000)));
        draft.tracks.push(track);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        if desktop.face.name().is_empty() {
            eprintln!("skipped: no font is installed");
            return;
        }
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("talk")));
        let heard = CaptionStandIn {
            words: vec![
                RecognizedWord {
                    text: "Hello".to_owned(),
                    start_ms: 0,
                    end_ms: 500,
                },
                RecognizedWord {
                    text: "there.".to_owned(),
                    start_ms: 500,
                    end_ms: 1_000,
                },
            ],
        };
        desktop.transcribe_with(&heard, &mut CaptionTone).unwrap();
        let draft = desktop.draft().unwrap().clone();
        let caption = draft
            .materials
            .texts
            .iter()
            .find(|text| text.content == "Hello there.")
            .expect("caption");
        assert_eq!(caption.font_path, desktop.face.name());
        // Drawn straight away, before any look edit.
        let rgba = cutlass_eval::frame(
            &cutlass_eval::Snapshot::with_fonts(&draft, &*desktop.face),
            Micros(250_000),
            &mut cutlass_renderer_software::SoftwareDevice::new(),
            &ReaderFactory::new(),
            &mut cutlass_eval::OpenClips::new(),
            0,
        )
        .unwrap()
        .rgba;
        assert!(
            rgba.chunks(4).any(|pixel| pixel[3] > 0 && pixel[0] > 200),
            "the caption drew nothing"
        );

        // A project an earlier build saved with no font file on its
        // captions opens with them set in the face.
        let mut old = draft;
        for text in &mut old.materials.texts {
            text.font_path.clear();
        }
        let earlier = Temp::new();
        Folder::new(old).save(&earlier.path).unwrap();
        desktop.open_folder(&earlier.path).unwrap();
        let reopened = desktop.draft().unwrap();
        assert!(
            reopened
                .materials
                .texts
                .iter()
                .all(|text| text.font_path == desktop.face.name())
        );
    }

    #[test]
    fn transcribe_places_words_on_a_text_track() {
        let mut bare = shell();
        assert!(!bare.transcribe_enabled());
        assert_eq!(
            bare.transcribe().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip".to_owned();
        video.duration = Micros(2_000_000);
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 2_000_000),
        ));
        let mut fast = Segment::new("fast", "picture", TimeRange::new(3_000_000, 1_000_000));
        fast.speed = 2.0;
        fast.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(fast);
        let mut backward =
            Segment::new("backward", "picture", TimeRange::new(5_000_000, 2_000_000));
        backward.reverse = true;
        backward.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(backward);
        let mut odd = Segment::new("odd", "picture", TimeRange::new(8_000_000, 1_000_000));
        odd.speed = 0.0;
        odd.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(odd);
        let mut silent = MaterialVideo::new("silent");
        silent.duration = Micros(1_000_000);
        draft.materials.videos.push(silent);
        draft.tracks[0].segments.push(Segment::new(
            "silent",
            "silent",
            TimeRange::new(10_000_000, 1_000_000),
        ));
        draft.tracks[0].segments.push(Segment::new(
            "plain",
            "plain",
            TimeRange::new(12_000_000, 100_000),
        ));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone.wav".to_owned(),
            duration: Micros(1_000_000),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound.segments.push(Segment::new(
            "tone",
            "tone",
            TimeRange::new(14_000_000, 1_000_000),
        ));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("compound"),
            ..MaterialDraft::default()
        });
        let mut compound = Track::main("compound");
        compound.kind = TrackType::Composition;
        compound.segments.push(Segment::new(
            "compound",
            "compound",
            TimeRange::new(16_000_000, 1_000_000),
        ));
        draft.tracks.push(compound);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(None);
        assert!(!desktop.transcribe_enabled());
        assert_eq!(
            desktop.transcribe().unwrap_err().to_string(),
            "nothing is selected"
        );
        desktop.select(Some(SegmentId::new("plain")));
        assert!(!desktop.transcribe_enabled());
        assert_eq!(
            desktop.transcribe().unwrap_err().to_string(),
            "a transcript belongs on a picture or a sound"
        );
        desktop.select(Some(SegmentId::new("caption")));
        assert!(!desktop.transcribe_enabled());
        desktop.select(Some(SegmentId::new("compound")));
        assert!(!desktop.transcribe_enabled());

        desktop.select(Some(SegmentId::new("silent")));
        assert!(desktop.transcribe_enabled());
        assert_eq!(
            desktop.transcribe().unwrap_err().to_string(),
            "the clip has no sound"
        );
        assert_eq!(desktop.draft().unwrap().materials.texts.len(), 1);

        let main = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(main.clone(), TrackAttribute::LOCK)
            .unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        assert_eq!(
            desktop.transcribe().unwrap_err().to_string(),
            "the track is locked"
        );
        desktop
            .toggle_attribute(main, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(desktop.draft().unwrap().materials.texts.len(), 1);

        let mut tone = CaptionTone;
        let quiet = CaptionStandIn { words: Vec::new() };
        assert_eq!(
            desktop
                .transcribe_with(&quiet, &mut tone)
                .unwrap_err()
                .to_string(),
            "nothing was heard"
        );
        assert_eq!(desktop.draft().unwrap().materials.texts.len(), 1);

        let heard = CaptionStandIn {
            words: vec![
                RecognizedWord {
                    text: "hi".to_owned(),
                    start_ms: 0,
                    end_ms: 400,
                },
                RecognizedWord {
                    text: "there".to_owned(),
                    start_ms: 400,
                    end_ms: 900,
                },
            ],
        };
        let whisper = &cutlass_speech::model::WHISPER;
        let french = cutlass_session::HeardBy {
            model: whisper.id.to_owned(),
            language: "fr".to_owned(),
        };
        desktop
            .transcribe_heard_with(&heard, &mut tone, &french)
            .unwrap();
        let draft = desktop.draft().unwrap();
        let caption_track = draft
            .tracks
            .iter()
            .find(|track| {
                track.kind == TrackType::Text
                    && track.id.as_str() != "words"
                    && track.segments.len() == 1
            })
            .expect("caption track");
        // A caption line ends with its last word, not with the clip.
        assert_eq!(caption_track.segments[0].target, TimeRange::new(0, 900_000));
        let material = draft
            .materials
            .texts
            .iter()
            .find(|text| text.content == "hi there")
            .expect("words");
        assert_eq!(material.words.start_time, [0, 400]);
        assert_eq!(material.words.end_time, [400, 900]);
        assert_eq!(material.current_words.text, ["hi", "there"]);
        // The caption records what heard it.
        assert_eq!(material.speech_model, whisper.id);
        assert_eq!(material.language.get().map(String::as_str), Some("fr"));
        let pair = draft
            .relationships
            .iter()
            .find(|item| item.kind == "linkage")
            .expect("link")
            .id_to_id
            .iter()
            .find(|pair| pair.owner.as_str() == "picture")
            .expect("pair");
        assert_eq!(pair.dependent, caption_track.segments[0].id);

        // Re-run captions hears the clip again with what heard it, whatever
        // the settings choose, and keeps the caption's look.
        let heard_caption = caption_track.segments[0].id.clone();
        assert_eq!(desktop.speech_choice().0, &cutlass_speech::model::PARAKEET);
        assert_eq!(
            desktop.rerun_choice(&heard_caption),
            (whisper, Some("fr".to_owned()))
        );
        desktop.select(Some(heard_caption.clone()));
        assert!(desktop.rerun_caption_enabled());
        desktop.set_caption_style("pop").unwrap();
        let again = CaptionStandIn {
            words: vec![RecognizedWord {
                text: "hello".to_owned(),
                start_ms: 100,
                end_ms: 700,
            }],
        };
        desktop.rerun_caption_with(&again, &mut tone).unwrap();
        // A caption that records no model hears with the settings' choice.
        let unrecorded = desktop.selected().cloned().unwrap();
        assert_eq!(desktop.rerun_choice(&unrecorded), desktop.speech_choice());
        let rerun = |desktop: &Shell, content: &str| {
            desktop
                .draft()
                .unwrap()
                .materials
                .texts
                .iter()
                .find(|text| text.content == content)
                .map(|text| (text.caption_style.clone(), text.words.start_time.clone()))
        };
        assert_eq!(
            rerun(&desktop, "hello"),
            Some(("pop".to_owned(), vec![0])),
            "the line starts with its word"
        );
        // The re-run line under the caption's start is selected.
        assert_ne!(desktop.selected(), Some(&heard_caption));
        desktop.undo().unwrap();
        desktop.select(Some(heard_caption));
        assert_eq!(
            rerun(&desktop, "hi there"),
            Some(("pop".to_owned(), vec![0, 400]))
        );
        assert_eq!(
            desktop
                .rerun_caption_with(&quiet, &mut tone)
                .unwrap_err()
                .to_string(),
            "nothing was heard"
        );
        desktop.select(Some(SegmentId::new("caption")));
        assert!(!desktop.rerun_caption_enabled());
        assert_eq!(
            desktop.rerun_caption().unwrap_err().to_string(),
            "this caption was not heard from a clip on the timeline"
        );
        // Take the style back off, so the steps below undo as before.
        desktop.undo().unwrap();

        let fast_words = CaptionStandIn {
            words: vec![RecognizedWord {
                text: "quick".to_owned(),
                start_ms: 0,
                end_ms: 1_000,
            }],
        };
        desktop.select(Some(SegmentId::new("fast")));
        desktop.transcribe_with(&fast_words, &mut tone).unwrap();
        let draft = desktop.draft().unwrap();
        let reused = draft
            .tracks
            .iter()
            .find(|track| {
                track.kind == TrackType::Text
                    && track
                        .segments
                        .iter()
                        .any(|segment| segment.target == TimeRange::new(3_000_000, 600_000))
            })
            .expect("reused");
        assert_eq!(reused.segments.len(), 2);
        assert_eq!(
            draft
                .tracks
                .iter()
                .find(|track| track.id.as_str() == "words")
                .expect("words")
                .segments
                .len(),
            1
        );
        let quick = draft
            .materials
            .texts
            .iter()
            .find(|text| text.content == "quick")
            .expect("quick");
        assert_eq!(quick.words.start_time, [0]);
        assert_eq!(quick.words.end_time, [500]);

        desktop.undo().unwrap();
        assert!(
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .filter(|track| track.kind == TrackType::Text && track.id.as_str() != "words")
                .all(|track| track.segments.len() == 1)
        );
        desktop.undo().unwrap();
        assert!(
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .all(|track| track.id.as_str() == "words" || track.kind != TrackType::Text)
        );
        assert!(
            desktop
                .draft()
                .unwrap()
                .materials
                .texts
                .iter()
                .all(|text| text.content == "hi")
        );

        let backward_words = CaptionStandIn {
            words: vec![RecognizedWord {
                text: "back".to_owned(),
                start_ms: 0,
                end_ms: 1_000,
            }],
        };
        desktop.select(Some(SegmentId::new("backward")));
        desktop.transcribe_with(&backward_words, &mut tone).unwrap();
        let back = desktop
            .draft()
            .unwrap()
            .materials
            .texts
            .iter()
            .find(|text| text.content == "back")
            .expect("back")
            .clone();
        // The reversed clip hears the word in its second half; the line
        // starts there, so the word starts its own clock.
        assert_eq!(back.words.start_time, [0]);
        assert_eq!(back.words.end_time, [1_000]);

        let odd_words = CaptionStandIn {
            words: vec![RecognizedWord {
                text: "odd".to_owned(),
                start_ms: 0,
                end_ms: 400,
            }],
        };
        desktop.select(Some(SegmentId::new("odd")));
        desktop.transcribe_with(&odd_words, &mut tone).unwrap();
        let odd = desktop
            .draft()
            .unwrap()
            .materials
            .texts
            .iter()
            .find(|text| text.content == "odd")
            .expect("odd");
        assert_eq!(odd.words.start_time, [0]);
        assert_eq!(odd.words.end_time, [400]);

        desktop.select(Some(SegmentId::new("tone")));
        assert!(desktop.transcribe_enabled());
        assert!(!desktop.crop_enabled());
        let sound_words = CaptionStandIn {
            words: vec![RecognizedWord {
                text: "sound".to_owned(),
                start_ms: 0,
                end_ms: 200,
            }],
        };
        desktop.transcribe_with(&sound_words, &mut tone).unwrap();
        let draft = desktop.draft().unwrap();
        let sound_text = draft
            .materials
            .texts
            .iter()
            .find(|text| text.content == "sound")
            .expect("sound");
        assert_eq!(sound_text.words.end_time, [200]);
        let sound_segment = draft
            .tracks
            .iter()
            .flat_map(|track| track.segments.iter())
            .find(|segment| segment.material_id == sound_text.id)
            .expect("sound clip");
        // A one-word line stays up long enough to read.
        assert_eq!(sound_segment.target, TimeRange::new(14_000_000, 600_000));
        desktop.undo().unwrap();
        assert!(
            desktop
                .draft()
                .unwrap()
                .materials
                .texts
                .iter()
                .all(|text| text.content != "sound")
        );
    }

    #[test]
    fn rotate_turns_a_picture_clockwise_by_a_quarter() {
        let mut bare = shell();
        assert!(!bare.rotate_enabled());
        assert_eq!(
            bare.turn_clockwise().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip".to_owned();
        video.duration = Micros(2_000_000);
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 2_000_000));
        picture.clip.rotation = 15.0;
        picture.clip.flip.horizontal = true;
        draft.tracks[0].segments.push(picture);
        draft.tracks[0].segments.push(Segment::new(
            "plain",
            "plain",
            TimeRange::new(3_000_000, 100_000),
        ));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 2_000_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        draft.materials.stickers.push(RawMaterial {
            id: MaterialId::new("badge"),
            kind: "sticker".to_owned(),
            ..RawMaterial::default()
        });
        let mut stickers = Track::main("stickers");
        stickers.kind = TrackType::Sticker;
        stickers
            .segments
            .push(Segment::new("badge", "badge", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(stickers);
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("compound"),
            ..MaterialDraft::default()
        });
        let mut compound = Track::main("compound");
        compound.kind = TrackType::Composition;
        compound.segments.push(Segment::new(
            "compound",
            "compound",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(compound);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("plain")));
        assert!(!desktop.rotate_enabled());
        assert_eq!(
            desktop.turn_clockwise().unwrap_err().to_string(),
            "a rotate belongs on a picture"
        );
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.rotate_enabled());
        assert!(desktop.reverse_enabled());
        assert_eq!(
            desktop.turn_clockwise().unwrap_err().to_string(),
            "a rotate belongs on a picture"
        );

        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.rotate_enabled());
        assert!(desktop.rotated());
        desktop.turn_clockwise().unwrap();
        assert_eq!(picture_rotation(&desktop, "picture"), 285.0);
        assert!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .clip
                .flip
                .horizontal
        );
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target,
            TimeRange::new(0, 2_000_000)
        );
        desktop.undo().unwrap();
        assert_eq!(picture_rotation(&desktop, "picture"), 15.0);
        desktop.redo().unwrap();
        desktop.turn_clockwise().unwrap();
        desktop.turn_clockwise().unwrap();
        desktop.turn_clockwise().unwrap();
        assert_eq!(picture_rotation(&desktop, "picture"), 15.0);

        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop.turn_clockwise().unwrap_err();
        assert_eq!(locked.to_string(), "the track is locked");
        assert_eq!(picture_rotation(&desktop, "picture"), 15.0);

        desktop.select(Some(SegmentId::new("caption")));
        assert!(desktop.rotate_enabled());
        assert!(!desktop.freeze_enabled());
        assert!(!desktop.reverse_enabled());
        assert!(!desktop.rotated());
        desktop.turn_clockwise().unwrap();
        assert_eq!(picture_rotation(&desktop, "caption"), 270.0);
        assert!(desktop.rotated());
        desktop.turn_clockwise().unwrap();
        desktop.turn_clockwise().unwrap();
        desktop.turn_clockwise().unwrap();
        assert_eq!(picture_rotation(&desktop, "caption"), 0.0);
        assert!(!desktop.rotated());
        desktop.select(Some(SegmentId::new("badge")));
        assert!(desktop.rotate_enabled());
        desktop.select(Some(SegmentId::new("compound")));
        assert!(desktop.rotate_enabled());
        assert!(!desktop.rotated());
    }

    fn picture_rotation(desktop: &Shell, id: &str) -> f64 {
        desktop
            .draft()
            .unwrap()
            .tracks
            .iter()
            .flat_map(|track| track.segments.iter())
            .find(|segment| segment.id.as_str() == id)
            .expect("clip")
            .clip
            .rotation
    }

    #[test]
    fn mirror_flips_a_picture_left_to_right() {
        let mut bare = shell();
        assert!(!bare.mirror_enabled());
        assert_eq!(
            bare.toggle_mirror().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip".to_owned();
        video.duration = Micros(2_000_000);
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 2_000_000));
        picture.clip.flip.vertical = true;
        draft.tracks[0].segments.push(picture);
        draft.tracks[0].segments.push(Segment::new(
            "plain",
            "plain",
            TimeRange::new(3_000_000, 100_000),
        ));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 2_000_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "hi".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        draft.materials.stickers.push(RawMaterial {
            id: MaterialId::new("badge"),
            kind: "sticker".to_owned(),
            ..RawMaterial::default()
        });
        let mut stickers = Track::main("stickers");
        stickers.kind = TrackType::Sticker;
        stickers
            .segments
            .push(Segment::new("badge", "badge", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(stickers);
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("compound"),
            ..MaterialDraft::default()
        });
        let mut compound = Track::main("compound");
        compound.kind = TrackType::Composition;
        compound.segments.push(Segment::new(
            "compound",
            "compound",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(compound);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("plain")));
        assert!(!desktop.mirror_enabled());
        assert_eq!(
            desktop.toggle_mirror().unwrap_err().to_string(),
            "a mirror belongs on a picture"
        );
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.mirror_enabled());
        assert!(desktop.reverse_enabled());
        assert_eq!(
            desktop.toggle_mirror().unwrap_err().to_string(),
            "a mirror belongs on a picture"
        );

        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.mirror_enabled());
        assert!(!desktop.mirrored());
        desktop.toggle_mirror().unwrap();
        assert!(desktop.mirrored());
        let clip = &desktop.draft().unwrap().tracks[0].segments[0].clip;
        assert!(clip.flip.horizontal);
        assert!(clip.flip.vertical);
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target,
            TimeRange::new(0, 2_000_000)
        );
        desktop.undo().unwrap();
        assert!(!desktop.mirrored());
        desktop.redo().unwrap();
        desktop.toggle_mirror().unwrap();
        assert!(!desktop.mirrored());

        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop.toggle_mirror().unwrap_err();
        assert_eq!(locked.to_string(), "the track is locked");
        assert!(!desktop.mirrored());

        desktop.select(Some(SegmentId::new("caption")));
        assert!(desktop.mirror_enabled());
        assert!(!desktop.freeze_enabled());
        assert!(!desktop.reverse_enabled());
        desktop.toggle_mirror().unwrap();
        assert!(desktop.mirrored());
        desktop.select(Some(SegmentId::new("badge")));
        assert!(desktop.mirror_enabled());
        desktop.select(Some(SegmentId::new("compound")));
        assert!(desktop.mirror_enabled());
        assert!(!desktop.mirrored());
    }

    #[test]
    fn a_vertical_flip_turns_the_picture_over() {
        let mut bare = shell();
        assert!(!bare.flipped());
        assert_eq!(
            bare.toggle_vertical_flip().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let picture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 16;
        draft.canvas_config.height = 16;
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("still");
        video.path = picture.display().to_string();
        video.duration = Micros(1_000_000);
        draft.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            duration: Micros(1_000_000),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "A".to_owned(),
            ..MaterialText::default()
        });
        let mut words = Track::main("words");
        words.kind = TrackType::Text;
        words.segments.push(Segment::new(
            "caption",
            "caption",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(words);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.flipped());
        assert_eq!(
            desktop.toggle_vertical_flip().unwrap_err().to_string(),
            "a flip belongs on a picture"
        );

        desktop.select(Some(SegmentId::new("still")));
        assert!(desktop.mirror_enabled());
        assert!(!desktop.flipped());
        let before = desktop.preview_bytes().unwrap();
        assert_eq!((before.width, before.height), (16, 16));
        let row = (before.width as usize) * 4;
        let last = before.rgba.len() - row;
        assert_ne!(&before.rgba[..row], &before.rgba[last..]);
        desktop.toggle_vertical_flip().unwrap();
        assert!(desktop.flipped());
        assert!(!desktop.mirrored());
        let clip = &desktop.draft().unwrap().tracks[0].segments[0].clip;
        assert!(clip.flip.vertical);
        assert!(!clip.flip.horizontal);
        assert_eq!(clip.transform.x, 0.0);
        assert_eq!(clip.scale.x, 1.0);
        let turned = desktop.preview_bytes().unwrap();
        assert_eq!(&turned.rgba[..row], &before.rgba[last..]);
        assert_eq!(&turned.rgba[last..], &before.rgba[..row]);
        desktop.toggle_vertical_flip().unwrap();
        assert!(!desktop.flipped());
        let restored = desktop.preview_bytes().unwrap();
        assert_eq!(restored.rgba, before.rgba);
        desktop.undo().unwrap();
        assert!(desktop.flipped());
        desktop.undo().unwrap();
        assert!(!desktop.flipped());

        desktop.select(Some(SegmentId::new("caption")));
        desktop.toggle_vertical_flip().unwrap();
        assert!(desktop.flipped());
        assert!(!desktop.mirrored());

        desktop.select(Some(SegmentId::new("still")));
        let lane = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(lane, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.toggle_vertical_flip().unwrap_err().to_string(),
            "the track is locked"
        );
        assert!(!desktop.flipped());
    }

    #[test]
    fn reverse_plays_a_picture_or_a_sound_backward() {
        let mut bare = shell();
        assert!(!bare.reverse_enabled());
        assert_eq!(
            bare.toggle_reverse().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip".to_owned();
        video.duration = Micros(2_000_000);
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 2_000_000));
        picture.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(picture);
        draft.tracks[0].segments.push(Segment::new(
            "plain",
            "plain",
            TimeRange::new(3_000_000, 100_000),
        ));
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone".to_owned(),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        let mut tone = Segment::new("tone", "tone", TimeRange::new(0, 2_000_000));
        tone.source_range = Some(TimeRange::new(0, 2_000_000));
        sound.segments.push(tone);
        draft.tracks.push(sound);
        Folder::new(draft).save(&temp.path).unwrap();

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("plain")));
        assert!(!desktop.reverse_enabled());
        assert_eq!(
            desktop.toggle_reverse().unwrap_err().to_string(),
            "reverse belongs on a picture or a sound"
        );

        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.reverse_enabled());
        assert!(!desktop.reversed());
        desktop.toggle_reverse().unwrap();
        assert!(desktop.reversed());
        let draft = desktop.draft().unwrap();
        let (picture, _) = super::placed(draft, &SegmentId::new("picture")).expect("picture");
        let Some(cutlass_model::MaterialRef::Video(own)) =
            draft.materials.get(picture.material_id.as_str())
        else {
            panic!("the clip plays no picture");
        };
        assert_eq!(own.reverse_path, "");
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target,
            TimeRange::new(0, 2_000_000)
        );
        assert_eq!(source_at_start(&desktop, "picture"), 1_999_999);
        desktop.undo().unwrap();
        assert!(!desktop.reversed());
        assert_eq!(source_at_start(&desktop, "picture"), 0);
        desktop.redo().unwrap();
        desktop.toggle_reverse().unwrap();
        assert!(!desktop.reversed());

        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        let locked = desktop.toggle_reverse().unwrap_err();
        assert_eq!(locked.to_string(), "the track is locked");
        assert!(!desktop.reversed());

        desktop.select(Some(SegmentId::new("tone")));
        assert!(desktop.reverse_enabled());
        assert!(!desktop.freeze_enabled());
        let pictures = desktop.draft().unwrap().materials.videos.len();
        desktop.toggle_reverse().unwrap();
        assert!(desktop.reversed());
        assert_eq!(desktop.draft().unwrap().materials.videos.len(), pictures);
        assert_eq!(source_at_start(&desktop, "tone"), 1_999_999);
        desktop.toggle_reverse().unwrap();
        assert_eq!(source_at_start(&desktop, "tone"), 0);
    }

    fn source_at_start(desktop: &Shell, id: &str) -> i64 {
        let draft = desktop.draft().unwrap();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| track.segments.iter())
            .find(|segment| segment.id.as_str() == id)
            .expect("clip");
        let map = cutlass_engine::placement_of(draft, segment).expect("map");
        cutlass_engine::map_timeline(&map, segment.target.start)
            .expect("source")
            .0
    }

    #[test]
    fn a_freeze_puts_a_still_of_the_playhead_frame_into_the_clip() {
        let mut bare = shell();
        assert!(!bare.freeze_enabled());
        assert_eq!(
            bare.freeze_frame().unwrap_err().to_string(),
            "no project is open"
        );

        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.png".to_owned();
        video.duration = Micros(10_000_000);
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 2_000_000));
        picture.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(picture);
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 2_000_000)));
        draft.tracks.push(sound);
        Folder::new(draft).save(&temp.path).unwrap();
        copy_pattern(&temp.path.join("clip.png"));

        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(!desktop.freeze_enabled());
        desktop.select(Some(SegmentId::new("tone")));
        assert!(!desktop.freeze_enabled());
        assert_eq!(
            desktop.freeze_frame().unwrap_err().to_string(),
            "a freeze belongs on video"
        );

        desktop.select(Some(SegmentId::new("picture")));
        assert!(desktop.freeze_enabled());
        desktop.seek(Micros(5_000_000));
        assert_eq!(
            desktop.freeze_frame().unwrap_err().to_string(),
            "move the playhead onto the clip"
        );
        desktop.set_speed(2.0).unwrap();
        desktop.seek(Micros(400_000));
        desktop.freeze_frame().unwrap();
        let draft = desktop.draft().unwrap();
        let row: Vec<_> = draft.tracks[0]
            .segments
            .iter()
            .map(|segment| (segment.target.start.0, segment.target.duration.0))
            .collect();
        assert_eq!(
            row,
            vec![(0, 400_000), (400_000, 3_000_000), (3_400_000, 600_000)]
        );
        let still = &draft.tracks[0].segments[1];
        assert_eq!(desktop.selected(), Some(&still.id));
        let Some(cutlass_model::MaterialRef::Video(photo)) =
            draft.materials.get(still.material_id.as_str())
        else {
            panic!("the still is a picture");
        };
        // The still is a photo of the frame, saved in the project.
        assert_eq!(photo.kind, "photo");
        let stored = "Resources/freeze_picture_800000.png";
        assert_eq!(photo.path, stored);
        assert_eq!((photo.width, photo.height), (16, 16));
        let png = std::fs::read(temp.path.join(stored)).expect("the still's file");
        assert!(png.starts_with(b"\x89PNG"));
        let held = photo.freeze.clone().expect("held frame");
        // The sped clip at 0.4 s shows 0.8 s of the file.
        assert_eq!(held.timestamp, Micros(800_000));
        assert_eq!(held.source_material_path, "clip.png");
        assert_eq!(still.speed, 1.0);
        // The clip it came from still plays.
        let Some(cutlass_model::MaterialRef::Video(source)) = draft
            .materials
            .get(draft.tracks[0].segments[0].material_id.as_str())
        else {
            panic!("the clip is video");
        };
        assert!(source.freeze.is_none());
        assert!(!desktop.freeze_enabled());
        assert_eq!(
            desktop.freeze_frame().unwrap_err().to_string(),
            "the clip is already a still"
        );

        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 1);
        desktop.redo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 3);

        desktop.select(Some(SegmentId::new("picture")));
        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        desktop.seek(Micros(200_000));
        let locked = desktop.freeze_frame().unwrap_err();
        assert_eq!(locked.to_string(), "the track is locked");
    }

    /// A still deep into a long clip shows its frame from its first
    /// microsecond to its last.
    #[test]
    fn a_still_late_in_a_clip_maps_to_its_frame_throughout() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.png".to_owned();
        video.duration = Micros(60_000_000);
        draft.materials.videos.push(video);
        let mut picture = Segment::new("picture", "picture", TimeRange::new(0, 60_000_000));
        picture.source_range = Some(TimeRange::new(0, 60_000_000));
        draft.tracks[0].segments.push(picture);
        Folder::new(draft).save(&temp.path).unwrap();
        copy_pattern(&temp.path.join("clip.png"));
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        desktop.seek(Micros(36_000_000));
        desktop.freeze_frame().unwrap();
        let draft = desktop.draft().unwrap();
        let still = &draft.tracks[0].segments[1];
        let Some(cutlass_model::MaterialRef::Video(photo)) =
            draft.materials.get(still.material_id.as_str())
        else {
            panic!("the still is a picture");
        };
        assert_eq!(
            photo.freeze.as_ref().map(|held| held.timestamp),
            Some(Micros(36_000_000))
        );
        // The photo's own picture plays; the hold is only its record.
        let map = cutlass_engine::placement_of(draft, still).expect("map");
        assert_eq!(map.freeze, None);
        for time in [still.target.start.0, still.target.end().0 - 1] {
            assert!(cutlass_engine::map_timeline(&map, Micros(time)).is_ok());
        }
        // A second freeze of the same frame gets its own file.
        desktop.select(Some(SegmentId::new("picture")));
        desktop.seek(Micros(36_000_000));
        desktop.undo().unwrap();
        desktop.select(Some(SegmentId::new("picture")));
        desktop.seek(Micros(36_000_000));
        desktop.freeze_frame().unwrap();
        assert!(
            temp.path
                .join("Resources/freeze_picture_36000000-2.png")
                .is_file()
        );
    }

    fn copy_pattern(to: &Path) {
        let pattern = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        std::fs::copy(pattern, to).unwrap();
    }

    #[test]
    fn snapping_starts_on_and_a_drag_keeps_the_pointer_when_it_is_off() {
        let mut bare = shell();
        assert!(bare.snap_enabled());
        bare.toggle_snap();
        assert!(!bare.snap_enabled());

        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(desktop.snap_enabled());
        let id = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.seek(Micros(1_500_000));
        desktop.preview_move(id.clone(), lane_time(&desktop, 1_501_000.0), y);
        assert_eq!(
            desktop.move_preview().expect("the drag is showing").start,
            Micros(1_500_000)
        );
        let revision = desktop.revision();
        desktop.toggle_snap();
        assert!(!desktop.snap_enabled());
        assert_eq!(desktop.revision(), revision);
        desktop.preview_move(id.clone(), lane_time(&desktop, 1_501_000.0), y);
        assert_eq!(
            desktop.move_preview().expect("the drag is showing").start,
            Micros(1_501_000)
        );
        assert!(desktop.snap_line().is_none());
        desktop
            .drag_segment(id.clone(), lane_time(&desktop, 1_501_000.0), y)
            .unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(1_501_000)
        );
        desktop.undo().unwrap();
        assert!(!desktop.snap_enabled());
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(0)
        );

        desktop.preview_edge(id.clone(), TrimEdge::End, lane_time(&desktop, 1_501_000.0));
        assert_eq!(
            desktop.preview_span(&id).expect("the edge is showing").1,
            Micros(1_501_000)
        );
        desktop.toggle_snap();
        desktop.seek(Micros(1_500_000));
        desktop.preview_edge(id.clone(), TrimEdge::End, lane_time(&desktop, 1_501_000.0));
        assert_eq!(
            desktop.preview_span(&id).expect("the edge is showing").1,
            Micros(1_500_000)
        );
    }

    #[test]
    fn holding_the_primary_key_lets_go_of_snapping_for_that_drag_only() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let id = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.seek(Micros(1_500_000));
        let held = cutlass_editor::DragKeys {
            no_snap: true,
            ..cutlass_editor::DragKeys::default()
        };
        desktop.set_drag_keys(held);
        desktop.preview_move(id.clone(), lane_time(&desktop, 1_501_000.0), y);
        assert_eq!(
            desktop.move_preview().expect("the drag is showing").start,
            Micros(1_501_000)
        );
        assert!(desktop.snap_line().is_none());
        desktop.preview_edge(id.clone(), TrimEdge::End, lane_time(&desktop, 1_501_000.0));
        assert_eq!(
            desktop.preview_span(&id).expect("the edge is showing").1,
            Micros(1_501_000)
        );
        // Let go of the key and the switch, still on, snaps again.
        desktop.set_drag_keys(cutlass_editor::DragKeys::default());
        assert!(desktop.snap_enabled());
        desktop.preview_move(id.clone(), lane_time(&desktop, 1_501_000.0), y);
        assert_eq!(
            desktop.move_preview().expect("the drag is showing").start,
            Micros(1_500_000)
        );
    }

    #[test]
    fn dragging_a_clip_follows_the_pointer_and_snaps_without_writing() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let id = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.seek(Micros(2_000_000));
        let revision = desktop.revision();
        desktop.preview_move(id.clone(), lane_time(&desktop, 2_001_000.0), y);
        let preview = desktop.move_preview().expect("the drag is showing");
        assert_eq!(preview.start, Micros(2_000_000));
        assert_eq!(preview.duration, Micros(1_000_000));
        assert!(desktop.moving(&id));
        assert_eq!(desktop.snap_line(), Some(Micros(2_000_000)));
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(0)
        );
        assert_eq!(desktop.revision(), revision);
        desktop
            .drag_segment(id.clone(), lane_time(&desktop, 2_001_000.0), y)
            .unwrap();
        assert!(desktop.move_preview().is_none());
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(2_000_000)
        );
        let held = desktop.revision();
        desktop
            .drag_segment(id.clone(), lane_time(&desktop, 2_000_000.0), y)
            .unwrap();
        assert_eq!(desktop.revision(), held);
        desktop.undo().unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(0)
        );
        desktop.seek(Micros(0));
        desktop.preview_move(id.clone(), lane_time(&desktop, 500_000.0), y);
        assert_eq!(
            desktop.move_preview().expect("the drag is showing").start,
            Micros(500_000)
        );
        assert!(desktop.snap_line().is_none());
        desktop
            .drag_segment(id.clone(), lane_time(&desktop, 500_000.0), y)
            .unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(500_000)
        );
        let track = desktop.lanes()[0].track_id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        desktop.preview_move(id.clone(), lane_time(&desktop, 800_000.0), y);
        assert!(desktop.move_preview().is_none());
        let error = desktop
            .drag_segment(id, lane_time(&desktop, 800_000.0), y)
            .unwrap_err();
        assert_eq!(error.to_string(), "the track is locked");
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(500_000)
        );
    }

    #[test]
    fn splitting_keeps_a_frame_on_each_piece_and_the_key_uses_the_playhead() {
        let mut desktop = shell();
        desktop.toggle_blade();
        assert!(!desktop.blade());
        let temp = Temp::new();
        trim_project(&temp.path);
        desktop.open_folder(&temp.path).unwrap();
        let id = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
        let margin = desktop
            .draft()
            .unwrap()
            .frame_rate()
            .unwrap()
            .frame_start(1)
            .unwrap();
        desktop.toggle_blade();
        assert!(desktop.blade());
        desktop.clear_blade();
        desktop.select(Some(id.clone()));
        desktop.seek(Micros(margin.0 - 1));
        let revision = desktop.revision();
        let error = desktop.split_selected().unwrap_err();
        assert_eq!(error.to_string(), "split is not available");
        assert_eq!(desktop.revision(), revision);
        desktop.seek(Micros(500_000));
        desktop.split_selected().unwrap();
        {
            let segments = &desktop.draft().unwrap().tracks[0].segments;
            assert_eq!(segments.len(), 3);
            assert_eq!(segments[0].target, TimeRange::new(0, 500_000));
            assert_eq!(segments[0].source_range, Some(TimeRange::new(0, 500_000)));
            assert_eq!(segments[1].target, TimeRange::new(500_000, 500_000));
            assert_eq!(
                segments[1].source_range,
                Some(TimeRange::new(500_000, 500_000))
            );
        }
        assert_eq!(desktop.selected(), Some(&id));
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
        desktop.select(None);
        desktop.seek(Micros(2_000_000));
        let error = desktop.run_shortcut("s").unwrap_err();
        assert_eq!(error.to_string(), "split is not available");
        desktop.seek(Micros(500_000));
        desktop.run_shortcut("s").unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 3);
        desktop.undo().unwrap();
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop
            .split_pointer(id.clone(), lane_time(&desktop, 500_000.0), y)
            .unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .target
                .duration,
            Micros(500_000)
        );
        desktop.undo().unwrap();
        assert_eq!(
            ShellError::Edit(EditError::TransitionWindow).to_string(),
            "a transition cannot be split"
        );
        let track = desktop.lanes()[0].track_id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        desktop.seek(Micros(500_000));
        desktop.select(Some(id));
        let error = desktop.split_playhead().unwrap_err();
        assert_eq!(error.to_string(), "the track is locked");
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
    }

    #[test]
    fn a_drag_at_the_lane_edge_scrolls_and_stops_at_the_cut() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.set_lane_width(800.0);
        assert!(!desktop.drag_scroll(400.0));
        assert_eq!(desktop.view_origin(), Micros(0));
        assert!(desktop.drag_scroll(790.0));
        let scrolled = desktop.view_origin().0;
        assert!(scrolled > 0);
        assert!(desktop.drag_scroll(0.0));
        assert!(desktop.view_origin().0 < scrolled);
        for _ in 0..8 {
            if desktop.view_origin().0 == 0 {
                break;
            }
            let _ = desktop.drag_scroll(0.0);
        }
        assert_eq!(desktop.view_origin(), Micros(0));
        assert!(!desktop.drag_scroll(0.0));
        let mut reached_end = false;
        for _ in 0..2_000 {
            if !desktop.drag_scroll(800.0) {
                reached_end = true;
                break;
            }
        }
        assert!(reached_end);
        assert!(!desktop.drag_scroll(800.0));
        assert!(desktop.view_origin().0 > 0);
        let at_end = desktop.view_origin();
        assert!(desktop.pan_pixels(-4_000.0));
        assert!(desktop.view_origin().0 < at_end.0);
    }

    #[test]
    fn a_box_selection_deletes_every_clip_in_one_step() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let ids: Vec<_> = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect();
        desktop.select_box(ids.clone(), false);
        assert_eq!(desktop.selection(), ids.as_slice());
        assert!(desktop.is_selected(&ids[0]));
        desktop.toggle_selected(ids[0].clone());
        assert!(!desktop.is_selected(&ids[0]));
        assert_eq!(desktop.selected(), Some(&ids[1]));
        desktop.toggle_selected(ids[0].clone());
        desktop.select(Some(ids[0].clone()));
        assert_eq!(desktop.selection(), std::slice::from_ref(&ids[0]));
        desktop.select_box(ids.iter().cloned(), true);
        assert_eq!(desktop.selection().len(), 2);
        let track = desktop.lanes()[0].track_id.clone();
        desktop
            .toggle_attribute(track.clone(), TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.remove_selected().unwrap_err().to_string(),
            "the track is locked"
        );
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        desktop.remove_selected().unwrap();
        assert!(desktop.selection().is_empty());
        assert!(desktop.draft().unwrap().tracks[0].segments.is_empty());
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
    }

    #[test]
    fn a_drag_moves_every_selected_clip_and_keeps_the_gap() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let ids: Vec<_> = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect();
        desktop.select_box(ids.clone(), false);
        let y = crate::tokens::LANE_HEIGHT / 2.0;
        desktop.preview_move(ids[1].clone(), lane_time(&desktop, 0.0), y);
        let held = desktop.move_previews();
        assert_eq!(held.len(), 2);
        assert_eq!(held[0].id, ids[1]);
        assert_eq!(
            held.iter()
                .find(|preview| preview.id == ids[0])
                .unwrap()
                .start,
            Micros(0)
        );
        assert_eq!(
            held.iter()
                .find(|preview| preview.id == ids[1])
                .unwrap()
                .start,
            Micros(3_000_000)
        );
        desktop.seek(Micros(2_000_000));
        desktop.preview_move(ids[0].clone(), lane_time(&desktop, 2_001_000.0), y);
        let moving = desktop.move_previews();
        assert_eq!(
            moving
                .iter()
                .find(|preview| preview.id == ids[0])
                .unwrap()
                .start,
            Micros(2_000_000)
        );
        assert_eq!(
            moving
                .iter()
                .find(|preview| preview.id == ids[1])
                .unwrap()
                .start,
            Micros(5_000_000)
        );
        assert!(desktop.moving(&ids[0]) && desktop.moving(&ids[1]));
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(0)
        );
        desktop
            .drag_segment(ids[0].clone(), lane_time(&desktop, 2_001_000.0), y)
            .unwrap();
        let starts: Vec<_> = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.target.start)
            .collect();
        assert_eq!(starts, [Micros(2_000_000), Micros(5_000_000)]);
        desktop.undo().unwrap();
        let starts: Vec<_> = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.target.start)
            .collect();
        assert_eq!(starts, [Micros(0), Micros(3_000_000)]);
        let track = desktop.lanes()[0].track_id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        let error = desktop
            .drag_segment(ids[0].clone(), lane_time(&desktop, 500_000.0), y)
            .unwrap_err();
        assert_eq!(error.to_string(), "the track is locked");
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[1].target.start,
            Micros(3_000_000)
        );
    }

    /// A project saved by an earlier run already holds `seg-1` and
    /// `seg-2`; this run's counter starts at zero again.
    #[test]
    fn a_paste_in_a_reopened_project_takes_ids_the_project_does_not_use() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.materials.videos.push(MaterialVideo::new("color"));
        for (id, start) in [("seg-1", 0), ("seg-2", 2_000_000)] {
            draft.tracks[0].segments.push(Segment::new(
                id,
                "color",
                TimeRange::new(start, 1_000_000),
            ));
        }
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("seg-1")));
        desktop.copy_selected().unwrap();
        desktop.seek(Micros(5_000_000));
        desktop.paste().unwrap();
        let ids = |desktop: &Shell| -> Vec<String> {
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .map(|segment| segment.id.as_str().to_owned())
                .collect()
        };
        assert_eq!(ids(&desktop), ["seg-1", "seg-2", "seg-3"]);

        // Onto a clip, the new row's id is the project's to take as well.
        desktop.seek(Micros(2_000_000));
        desktop.paste().unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), 2, "{}", desktop.notice());
        assert_eq!(draft.tracks[0].segments[0].target.start, Micros(2_000_000));
        let mut all = ids(&desktop);
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 4, "every clip has its own id");
    }

    #[test]
    fn a_clip_cut_from_a_lane_it_was_alone_on_pastes_back_onto_one() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.materials.videos.push(MaterialVideo::new("color"));
        draft.tracks[0]
            .segments
            .push(Segment::new("under", "color", TimeRange::new(0, 4_000_000)));
        let mut overlay = Track::main("overlay");
        overlay.flag = cutlass_model::TrackFlag::SubVideo;
        overlay
            .segments
            .push(Segment::new("alone", "color", TimeRange::new(0, 1_000_000)));
        draft.tracks.insert(0, overlay);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("alone")));
        desktop.cut_selected().unwrap();
        // The lane held only that clip, so it went with it.
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);

        desktop.seek(Micros(2_000_000));
        assert!(desktop.take_reveal().is_none());
        desktop.paste().unwrap();
        // The window is told once which clip landed, to scroll to its lane.
        let landed = desktop.selection()[0].clone();
        assert_eq!(desktop.take_reveal(), Some(landed));
        assert!(desktop.take_reveal().is_none());
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), 2, "{}", desktop.notice());
        assert!(!draft.tracks[0].is_main(), "the lane is back above main");
        assert_eq!(
            draft.tracks[0].segments[0].target,
            TimeRange::new(2_000_000, 1_000_000)
        );
        assert_eq!(draft.tracks[1].segments.len(), 1, "main is as it was");

        // Pasted again where that lane is clear, it takes the same lane.
        desktop.seek(Micros(6_000_000));
        desktop.paste().unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), 2);
        assert_eq!(draft.tracks[0].segments.len(), 2);
        // Undo takes each paste back, the lane with the first.
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks.len(), 1);
    }

    #[test]
    fn paste_lands_at_the_playhead_and_keeps_the_gap() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert_eq!(
            desktop.copy_selected().unwrap_err().to_string(),
            "nothing is selected"
        );
        let ids: Vec<_> = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect();
        desktop.select_box(ids, false);
        desktop.copy_selected().unwrap();
        assert!(desktop.has_clipboard());
        // Pasted where the copied clips still are, the copies go on a new
        // row above at the playhead, and the row under them is as it was.
        let under = desktop.draft().unwrap().tracks[0].clone();
        desktop.paste().unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), 2, "{}", desktop.notice());
        assert_eq!(draft.tracks[1], under);
        let targets = |track: &Track| -> Vec<TimeRange> {
            track
                .segments
                .iter()
                .map(|segment| segment.target.clone())
                .collect()
        };
        assert_eq!(targets(&draft.tracks[0]), targets(&under));
        assert_eq!(draft.tracks[0].kind, under.kind);
        assert_eq!(desktop.selection().len(), 2);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks, vec![under]);
        desktop.seek(Micros(4_000_000));
        desktop.paste().unwrap();
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.tracks.len(), 1, "a clear row takes the copies");
        assert_eq!(draft.tracks[0].segments.len(), 4);
        assert_eq!(
            draft.tracks[0].segments[2].target,
            TimeRange::new(4_000_000, 1_000_000)
        );
        assert_eq!(
            draft.tracks[0].segments[3].target,
            TimeRange::new(7_000_000, 500_000)
        );
        assert_eq!(desktop.selection().len(), 2);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
        let ids: Vec<_> = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect();
        desktop.select_box(ids, false);
        desktop.run_shortcut("primary+x").unwrap();
        assert!(desktop.draft().unwrap().tracks[0].segments.is_empty());
        desktop.seek(Micros(0));
        desktop.run_shortcut("primary+v").unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0].target.start,
            Micros(0)
        );
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[1].target.start,
            Micros(3_000_000)
        );
        desktop.undo().unwrap();
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
        let ids: Vec<_> = desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect();
        desktop.select_box(ids, false);
        let track = desktop.lanes()[0].track_id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        assert_eq!(
            desktop.copy_selected().unwrap_err().to_string(),
            "the track is locked"
        );
        assert!(desktop.has_clipboard());
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
    }

    #[test]
    fn a_pinch_keeps_the_time_under_the_pointer() {
        let temp = Temp::new();
        trim_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.set_lane_width(800.0);
        let pixel = desktop.pixel_size();
        assert!(desktop.pan_pixels(400.0));
        let x = 200.0;
        let time = desktop.view_origin().0 as f64 + x / pixel;
        desktop.zoom_at(0.5, x).unwrap();
        assert!((desktop.pixel_size() - pixel * 0.5).abs() < 1.0e-9);
        let after = desktop.view_origin().0 as f64 + x / desktop.pixel_size();
        assert!(
            (after - time).abs() <= 1.0,
            "the time moved from {time} to {after}"
        );
        desktop.zoom_at(2.0, x).unwrap();
        assert!((desktop.pixel_size() - pixel).abs() < 1.0e-9);
        let back = desktop.view_origin().0 as f64 + x / desktop.pixel_size();
        assert!((back - time).abs() <= 1.0);
        let size = desktop.pixel_size();
        let origin = desktop.view_origin();
        desktop.zoom_at(2.0, x).unwrap();
        assert_eq!(desktop.pixel_size(), size);
        assert_eq!(desktop.view_origin(), origin);
        desktop.zoom_at(1.0, x).unwrap();
        assert_eq!(desktop.pixel_size(), size);
    }

    #[test]
    fn the_launch_list_is_the_saved_projects() {
        let root = Temp::new();
        let missing = root.path.join("missing");
        assert!(Shell::list_projects(&missing).is_empty());
        assert!(!missing.exists());
        std::fs::create_dir(root.path.join("notes")).unwrap();
        let first = Shell::create_project(&root.path).unwrap();
        let second = Shell::create_project(&root.path).unwrap();
        let mut names: Vec<_> = Shell::list_projects(&root.path)
            .into_iter()
            .map(|project| project.name)
            .collect();
        names.sort();
        assert_eq!(names, ["Project", "Project 2"]);
        assert!(first.ends_with("Project"));
        assert!(second.ends_with("Project 2"));
        assert!(Folder::read(&first).unwrap().draft.name == "Project");
    }

    #[test]
    fn leaving_a_project_writes_the_folder() {
        let root = Temp::new();
        let path = Shell::create_project(&root.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&path).unwrap();
        let track = desktop.draft().unwrap().tracks[0].id.clone();
        desktop
            .toggle_attribute(track, TrackAttribute::LOCK)
            .unwrap();
        desktop.close_project().unwrap();
        assert!(desktop.draft().is_none());
        let saved = Folder::read(&path).unwrap();
        assert!(
            saved.draft.tracks[0]
                .attribute
                .contains(TrackAttribute::LOCK)
        );
        assert_eq!(Shell::list_projects(&root.path).len(), 1);
    }

    #[test]
    fn naming_the_projects_directory_does_not_create_it() {
        let path = Shell::projects_directory();
        assert_eq!(path, Shell::home().projects());
        assert!(path.starts_with(Shell::home().root()));
    }

    /// A 1920×1080 draft with a full-canvas picture on the main row and a
    /// half-size overlay picture above it, both a second long.
    fn stage_project(temp: &Temp) -> Shell {
        stage_project_with(temp, |_| {})
    }

    fn stage_project_with(temp: &Temp, edit: impl FnOnce(&mut Draft)) -> Shell {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.duration = Micros(1_000_000);
        for id in ["under", "over"] {
            draft.materials.videos.push(MaterialVideo {
                id: id.into(),
                width: 1920,
                height: 1080,
                path: "missing.mp4".into(),
                ..MaterialVideo::default()
            });
        }
        let mut under = Segment::new("under", "under", TimeRange::new(0, 1_000_000));
        under.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(under);
        let mut overlay = Track::main("overlay");
        overlay.flag = cutlass_model::TrackFlag::SubVideo;
        let mut over = Segment::new("over", "over", TimeRange::new(0, 1_000_000));
        over.source_range = Some(TimeRange::new(0, 1_000_000));
        over.clip.scale = cutlass_model::Point::new(0.5, 0.5);
        over.uniform_scale.value = 0.5;
        overlay.segments.push(over);
        // File order is the row order, top first: the overlay above main.
        draft.tracks.insert(0, overlay);
        edit(&mut draft);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop
    }

    fn pose(desktop: &Shell, id: &str) -> (f64, f64, f64, f64) {
        let segment = desktop
            .draft()
            .unwrap()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == id)
            .unwrap();
        (
            segment.clip.transform.x,
            segment.clip.transform.y,
            segment.uniform_scale.value,
            segment.clip.rotation,
        )
    }

    #[test]
    fn a_click_on_the_preview_picks_the_topmost_picture_under_it() {
        let temp = Temp::new();
        let desktop = stage_project(&temp);
        // The overlay is half the canvas, in the middle.
        assert_eq!(
            desktop.stage_pick(960.0, 540.0),
            Some(SegmentId::new("over"))
        );
        // Off the overlay, the main picture is under the pointer.
        assert_eq!(
            desktop.stage_pick(100.0, 100.0),
            Some(SegmentId::new("under"))
        );
        assert_eq!(desktop.stage_pick(-5.0, 540.0), None);
        let stage = desktop.stage_box(&SegmentId::new("over")).unwrap();
        assert_eq!((stage.width, stage.height), (960.0, 540.0));
        assert_eq!((stage.center_x, stage.center_y), (960.0, 540.0));
    }

    #[test]
    fn a_hidden_or_locked_row_is_passed_over_and_a_locked_clip_does_not_move() {
        let temp = Temp::new();
        let hidden = stage_project_with(&temp, |draft| {
            draft.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
        });
        assert_eq!(
            hidden.stage_pick(960.0, 540.0),
            Some(SegmentId::new("under"))
        );
        drop(hidden);
        let temp = Temp::new();
        let mut desktop = stage_project_with(&temp, |draft| {
            draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        });
        assert_eq!(
            desktop.stage_pick(960.0, 540.0),
            Some(SegmentId::new("under"))
        );
        let revision = desktop.revision();
        assert!(matches!(
            desktop.stage_begin(&SegmentId::new("over")),
            Err(ShellError::Locked)
        ));
        assert!(desktop.stage_moving().is_none());
        assert_eq!(desktop.revision(), revision);
    }

    #[test]
    fn a_preview_drag_moves_the_picture_and_undoes_in_one_step() {
        let temp = Temp::new();
        let mut desktop = stage_project(&temp);
        let over = SegmentId::new("over");
        desktop.select(Some(SegmentId::new("under")));
        desktop.stage_begin(&over).unwrap();
        // Starting a gesture selects the clip it moves.
        assert_eq!(desktop.selection(), std::slice::from_ref(&over));
        desktop.hold_edits(true);
        for shift in [40.0, 120.0, 240.0] {
            desktop.stage_move(shift, -shift / 2.0, 1.0, 0.0).unwrap();
        }
        desktop.hold_edits(false);
        desktop.stage_end();
        let (x, y, scale, rotation) = pose(&desktop, "over");
        // 240 px right of 960 is a quarter of half the width; 120 px up is
        // two ninths of half the height, with y up.
        assert!((x - 0.25).abs() < 1e-9 && (y - 120.0 / 540.0).abs() < 1e-9);
        assert_eq!((scale, rotation), (0.5, 0.0));
        desktop.undo().unwrap();
        assert_eq!(pose(&desktop, "over"), (0.0, 0.0, 0.5, 0.0));
    }

    #[test]
    fn a_preview_pinch_and_turn_store_scale_and_rotation() {
        let temp = Temp::new();
        let mut desktop = stage_project(&temp);
        let over = SegmentId::new("over");
        desktop.stage_begin(&over).unwrap();
        desktop.hold_edits(true);
        desktop.stage_move(0.0, 0.0, 1.5, 0.0).unwrap();
        // Thirty degrees clockwise on screen is 330 counter-clockwise.
        let step = desktop.stage_move(0.0, 0.0, 1.5, 30.0).unwrap();
        desktop.hold_edits(false);
        desktop.stage_end();
        assert_eq!(pose(&desktop, "over"), (0.0, 0.0, 0.75, 330.0));
        assert_eq!(step.stage.turn, 30.0);
        assert_eq!(desktop.stage_box(&over).unwrap().width, 1440.0);
        desktop.undo().unwrap();
        assert_eq!(pose(&desktop, "over"), (0.0, 0.0, 0.5, 0.0));
    }

    #[test]
    fn a_preview_drag_snaps_to_the_centre_lines_and_shows_the_guides() {
        let temp = Temp::new();
        let mut desktop = stage_project(&temp);
        desktop.stage_begin(&SegmentId::new("over")).unwrap();
        desktop.hold_edits(true);
        desktop.stage_move(300.0, 8.0, 1.0, 0.0).unwrap();
        let guides = desktop.stage_guides().unwrap();
        assert!(guides.horizontal && !guides.vertical);
        // A turn within five degrees of a quarter lands on it.
        desktop.stage_move(300.0, 8.0, 1.0, 87.0).unwrap();
        desktop.hold_edits(false);
        desktop.stage_end();
        let (_, y, _, rotation) = pose(&desktop, "over");
        assert_eq!((y, rotation), (0.0, 270.0));
        assert!(desktop.stage_guides().is_none());
    }

    #[test]
    fn a_preview_drag_with_shift_keeps_one_axis_and_the_primary_key_no_snap() {
        let temp = Temp::new();
        let mut desktop = stage_project(&temp);
        desktop.stage_begin(&SegmentId::new("over")).unwrap();
        desktop.hold_edits(true);
        desktop.set_drag_keys(cutlass_editor::DragKeys {
            lock_axis: true,
            no_snap: true,
        });
        // Mostly across, so the small move down is dropped; near the middle
        // line it is not pulled onto it.
        let step = desktop.stage_move(300.0, 40.0, 1.0, 87.0).unwrap();
        assert!(!step.guides.horizontal && !step.guides.vertical);
        desktop.hold_edits(false);
        desktop.stage_end();
        desktop.set_drag_keys(cutlass_editor::DragKeys::default());
        let (_, y, _, rotation) = pose(&desktop, "over");
        assert_eq!(y, 0.0, "it stayed on its line across");
        assert!((rotation - 273.0).abs() < 1e-9, "{rotation}");
    }

    #[test]
    fn a_click_without_a_drag_sends_no_edit() {
        let temp = Temp::new();
        let mut desktop = stage_project(&temp);
        let revision = desktop.revision();
        desktop.stage_begin(&SegmentId::new("over")).unwrap();
        desktop.hold_edits(true);
        desktop.stage_move(0.0, 0.0, 1.0, 0.0).unwrap();
        // A drag that snaps back onto the start sends nothing either.
        desktop.stage_move(3.0, 2.0, 1.0, 0.0).unwrap();
        desktop.hold_edits(false);
        desktop.stage_end();
        assert_eq!(desktop.revision(), revision);
        assert!(desktop.stage_move(10.0, 0.0, 1.0, 0.0).is_err());
    }

    #[test]
    fn a_preview_drag_on_a_keyed_clip_keys_the_pose_at_the_playhead() {
        let temp = Temp::new();
        let mut desktop = stage_project(&temp);
        let over = SegmentId::new("over");
        desktop.select(Some(over.clone()));
        desktop.seek(Micros(0));
        desktop.set_position(0.0, 0.0).unwrap();
        desktop.toggle_keyframe().unwrap();
        desktop.seek(Micros(500_000));
        desktop.stage_begin(&over).unwrap();
        desktop.hold_edits(true);
        desktop.stage_move(480.0, 0.0, 1.0, 0.0).unwrap();
        desktop.hold_edits(false);
        desktop.stage_end();
        // The key at 0.5 s holds the move; the key at 0 keeps the start.
        let at = desktop.stage_box(&over).unwrap();
        assert_eq!(at.center_x, 1440.0);
        desktop.seek(Micros(0));
        assert_eq!(desktop.stage_box(&over).unwrap().center_x, 960.0);
        // One undo takes the new key away.
        desktop.undo().unwrap();
        desktop.seek(Micros(500_000));
        assert_eq!(desktop.stage_box(&over).unwrap().center_x, 960.0);
    }

    #[test]
    fn a_sticker_and_a_title_are_picked_and_moved_on_the_preview() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.pixel_size = 0.001;
        desktop.add_sticker("sticker:heart").unwrap();
        let sticker = desktop.selected().cloned().unwrap();
        let stage = desktop.stage_box(&sticker).expect("a sticker has a box");
        assert_eq!(
            desktop.stage_pick(stage.center_x, stage.center_y),
            Some(sticker.clone())
        );
        let title = cutlass_editor::title_style("title:default").unwrap();
        desktop.add_title(&title.card_id()).unwrap();
        let title = desktop.selected().cloned().unwrap();
        let stage = desktop.stage_box(&title).expect("a title has a box");
        assert_eq!(
            desktop.stage_pick(stage.center_x, stage.center_y),
            Some(title.clone())
        );
        desktop.stage_begin(&title).unwrap();
        desktop.hold_edits(true);
        desktop.stage_move(0.0, -100.0, 1.0, 0.0).unwrap();
        desktop.hold_edits(false);
        desktop.stage_end();
        let moved = desktop.stage_box(&title).unwrap();
        assert!((moved.center_y - (stage.center_y - 100.0)).abs() < 1e-6);
    }

    #[test]
    fn a_spoken_caption_is_picked_and_moved_on_the_preview() {
        // The editor's own face, as a title card stores it.
        let font_path = {
            let temp = Temp::new();
            let mut draft = Draft::empty("draft");
            draft.canvas_config.width = 1920;
            draft.canvas_config.height = 1080;
            Folder::new(draft).save(&temp.path).unwrap();
            let mut desktop = shell();
            desktop.open_folder(&temp.path).unwrap();
            desktop.pixel_size = 0.001;
            let title = cutlass_editor::title_style("title:default").unwrap();
            desktop.add_title(&title.card_id()).unwrap();
            desktop.draft().unwrap().materials.texts[0]
                .font_path
                .clone()
        };
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.duration = Micros(2_000_000);
        let mut text = MaterialText::new("caption");
        text.font_path = font_path;
        text.font_size = 64.0;
        text.text_color = "#FFFFFF".to_owned();
        for (word, start, end) in [("Hello", 0, 900), ("there", 900, 2_000)] {
            text.words.text.push(word.to_owned());
            text.words.start_time.push(start);
            text.words.end_time.push(end);
        }
        draft.materials.texts.push(text);
        let mut row = Track::main("captions");
        row.kind = TrackType::Text;
        row.flag = cutlass_model::TrackFlag::TextSubtitle;
        let mut caption = Segment::new("caption", "caption", TimeRange::new(0, 2_000_000));
        caption.render_index = 14_000;
        caption.clip.transform = cutlass_model::Point::new(0.0, -0.7);
        row.segments.push(caption);
        draft.tracks.push(row);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(500_000));
        let id = SegmentId::new("caption");
        let stage = desktop.stage_box(&id).expect("a spoken caption has a box");
        assert!(stage.width > 0.0 && stage.height > 0.0);
        // Low on the canvas, where its place puts it.
        assert!((stage.center_y - 1080.0 * 0.85).abs() < 1e-6);
        assert_eq!(
            desktop.stage_pick(stage.center_x, stage.center_y),
            Some(id.clone())
        );
        desktop.stage_begin(&id).unwrap();
        desktop.hold_edits(true);
        desktop.stage_move(0.0, -200.0, 1.0, 0.0).unwrap();
        desktop.hold_edits(false);
        desktop.stage_end();
        let moved = desktop.stage_box(&id).unwrap();
        assert!((moved.center_y - (stage.center_y - 200.0)).abs() < 1e-6);
    }
}
