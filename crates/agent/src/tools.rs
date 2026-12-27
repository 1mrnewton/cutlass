//! The tool registry for the open draft, settings, and host services.
//!
//! This crate does not open media files and does not start downloads.
//! The traits are the host.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use cutlass_model::{
    Draft, MaterialId, Micros, SegmentId, TrackId, TrackMode, TrackPath, TrackType,
    beat_timeline_time, beats_to_mark, segment_beats, track_holds_beats, user_beats,
};
use cutlass_session::Request;
use cutlass_settings::{McpServer, Settings};

use crate::approval::{ApprovalAction, Approver, authorize, authorize_then};
use crate::draft::{ApplyInput, ApplyMode, DraftQuery, DraftTools};
use crate::heard::note_silent_cameras;
use crate::r#loop::{ToolOutcome, ToolSink};
use crate::mcp::{McpClient, McpError, McpTransport};
use crate::model::{ToolCall, ToolDefinition};
use crate::picture::{PICTURE_LIMIT, Picture};
use crate::sandbox::Sandbox;
use crate::settings_tool::{SettingsTool, SettingsToolError};
use crate::skill::{Skill, SkillLibrary};
use crate::sync_tool::{self, NO_SYNC, SyncAsk, SyncJob, Synced};

/// The model has no approval flag. Host approval ignores this value.
const MODEL_SAYS_APPROVED: bool = false;

/// Tool names the model may call, in registry order.
pub const TOOL_NAMES: &[&str] = &[
    "draft.query",
    "draft.apply",
    "draft.undo",
    "draft.redo",
    "draft.clear_history",
    "settings.get",
    "settings.set",
    "player.seek",
    "player.play",
    "player.pause",
    "player.look",
    "media.probe",
    "speech.start",
    "speech.poll",
    "voice.start",
    "voice.poll",
    "beats.mark",
    "audio.normalize",
    "cuts.find",
    "track.start",
    "track.poll",
    "sync.start",
    "sync.poll",
    "select.object",
    "catalog.search",
    "package.ensure",
    "export.start",
    "export.poll",
    "sandbox.run",
    "skill.load",
    "mcp.call",
];

/// One definition per [`TOOL_NAMES`] entry, in the same order.
#[must_use]
pub fn tool_definitions() -> Vec<ToolDefinition> {
    TOOL_NAMES
        .iter()
        .map(|name| ToolDefinition {
            name: (*name).to_owned(),
            description: description(name).to_owned(),
        })
        .collect()
}

/// The frame the player shows at one time, drawn small for a model to
/// look at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// The time the frame is at, in microseconds.
    pub time_us: i64,
    /// The picture's width in pixels.
    pub width: u32,
    /// The picture's height in pixels.
    pub height: u32,
    /// The encoded picture.
    pub picture: Picture,
    /// What the picture lacks next to the player's, such as effect clips
    /// on a machine with no GPU; empty when it lacks nothing.
    pub missing: String,
}

/// The open player. These calls do not push a draft undo step.
pub trait Player {
    /// Moves the playhead to `time_us` microseconds.
    fn seek(&mut self, time_us: i64) -> Result<(), String>;
    /// Starts playback.
    fn play(&mut self) -> Result<(), String>;
    /// Pauses playback.
    fn pause(&mut self) -> Result<(), String>;
    /// Draws the frame at `time_us`, or at the playhead for `None`, without
    /// moving the playhead: small for `None` `short_side`, else with its
    /// short side at most that many pixels, never past the canvas (so
    /// `u32::MAX` is the canvas's own size). A host that cannot draw says so.
    fn look(&mut self, _time_us: Option<i64>, _short_side: Option<u32>) -> Result<Frame, String> {
        Err("this host cannot draw a frame".to_owned())
    }
}

/// The import type, duration, picture size, and stream names from the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaInfo {
    /// The type an import names: `video`, `photo`, `image` or `gif` for
    /// the video lane, `music` for a sound. Empty when the host cannot say.
    pub kind: String,
    /// Duration in microseconds.
    pub duration_us: i64,
    /// Picture width in pixels.
    pub width: i32,
    /// Picture height in pixels.
    pub height: i32,
    /// Stream names, in host order.
    pub streams: Vec<String>,
    /// The animations of a 3D model file, in the order `set_model` numbers
    /// them: what each is called, and its length in microseconds.
    pub animations: Vec<(String, i64)>,
}

/// A 3D model file a host keeps in the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeptModel {
    /// The path the project stores for it.
    pub path: String,
    /// Whether the file was written for this call, so that it goes again
    /// when the edit that asked for it is refused.
    pub new: bool,
}

/// Probes a media file. The registry does not open the path.
pub trait Media {
    /// Returns duration, size, and streams for `path`, which may also be
    /// one a project stores for a file of its own.
    fn probe(&mut self, path: &str) -> Result<MediaInfo, String>;

    /// Puts the 3D model at `path`, a `.gltf` or one by another name, in
    /// the open project as one `.glb` file with all it needs. With
    /// `dry_run` nothing is written, and the path is where it would go.
    fn keep_model(&mut self, path: &str, _dry_run: bool) -> Result<KeptModel, String> {
        Err(format!(
            "a 3D model is taken as one .glb file here, and {path} is not one; export it as GLB"
        ))
    }

    /// What [`MediaInfo::animations`] has for the 3D model at `path`, one
    /// `.glb` file. Asked for each request that names an animation, so a
    /// host that remembers a file it has read answers from that.
    fn animations(&mut self, path: &str) -> Result<Vec<(String, i64)>, String> {
        self.probe(path).map(|info| info.animations)
    }

    /// Removes a file [`Media::keep_model`] wrote at `stored`.
    fn let_go(&mut self, _stored: &str) {}

    /// Whether the movie the project stores as `stored` has a sound track.
    /// `None` when its file cannot be read. A host whose projects keep files
    /// of their own by a path from the project's folder finds them there.
    fn has_sound(&mut self, stored: &str) -> Option<bool> {
        let info = self.probe(stored).ok()?;
        let has = |kind: &str| info.streams.iter().any(|stream| stream == kind);
        has("video").then(|| has("audio"))
    }
}

/// A transcription job and the draft revision it started on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeechJob {
    /// The id the host assigned.
    pub id: String,
    /// `draft.session().revision()` when the job started.
    pub revision: u64,
}

/// How a transcription poll resolved against the stored revision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpeechPoll {
    /// The host has not finished the job.
    Pending,
    /// Word text from a job whose revision still matches.
    Ready {
        /// The words the host returned.
        words: String,
    },
    /// The draft revision moved, so the words are ignored.
    Stale,
}

/// Starts and polls transcription. The registry stores the draft revision.
/// A stretch of the timeline to hear, and with what.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct HearAsk {
    /// Range start in microseconds.
    pub start_us: i64,
    /// Range length in microseconds.
    pub duration_us: i64,
    /// The speech model's id; empty for the settings' model.
    pub model: String,
    /// The spoken language's code; empty for the settings' language.
    pub language: String,
}

/// Words to say, as the host's text to speech job takes them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SayAsk {
    /// What to say.
    pub text: String,
    /// The voice's id; empty for the host's default.
    pub voice: String,
    /// The pace, 1 the voice's own; `None` for 1.
    pub speed: Option<f32>,
}

/// The answer of a host with no text to speech.
const NO_VOICE: &str = "this Cutlass cannot make speech here; in the window, pick a text or \
    caption clip and use its Text to speech tab";

pub trait Speech {
    /// Starts a job hearing `[start_us, start_us + duration_us)` with the
    /// model and language `ask` names, and returns its id.
    fn start(&mut self, ask: &HearAsk) -> Result<String, String>;
    /// Returns the words for `job_id`, `None` while the host is still
    /// listening, or an error string from the host.
    fn poll(&mut self, job_id: &str) -> Result<Option<String>, String>;
    /// Finds the beats of the audio clip `segment_id` with the Auto beats
    /// model and returns where each is in the clip's file: the source
    /// times a beat mark stores. It marks nothing; `beats.mark` does. A
    /// host that cannot hear beats keeps this answer.
    /// Starts a job saying `ask` into a sound file in the project, and
    /// returns its id. A host with no text to speech keeps this answer.
    fn say(&mut self, ask: &SayAsk) -> Result<String, String> {
        let _ = ask;
        Err(NO_VOICE.to_owned())
    }
    /// What the job `job_id` made, as `path=<full path> duration_us=<n>`
    /// to import, `None` while it is still saying, or an error string.
    fn said(&mut self, job_id: &str) -> Result<Option<String>, String> {
        let _ = job_id;
        Err(NO_VOICE.to_owned())
    }
    fn beats(&mut self, segment_id: &SegmentId) -> Result<Vec<i64>, String> {
        let _ = segment_id;
        Err(
            "this Cutlass cannot find beats here; in the window, right-click the audio clip \
             and choose Auto beats"
                .to_owned(),
        )
    }

    /// Measures the integrated loudness, in LUFS, of clip `segment_id`
    /// alone, as Normalize loudness brings it to a target: with its voice
    /// and speed, at volume 1, with no fades and no normalize gain. It
    /// stores nothing; `audio.normalize` does. A host that cannot measure
    /// keeps this answer.
    fn loudness(&mut self, segment_id: &SegmentId) -> Result<f64, String> {
        let _ = segment_id;
        Err(
            "this Cutlass cannot measure a clip's loudness here; in the window, select the \
             clips and turn on Normalize loudness in the Audio panel"
                .to_owned(),
        )
    }

    /// Starts a job that finds where each clip of `ask` starts on one
    /// clock, by its sound or its clock, and returns the job's id. It
    /// changes nothing. A host that cannot listen to clips keeps this
    /// answer.
    fn line_up(&mut self, ask: &SyncAsk) -> Result<String, String> {
        let _ = ask;
        Err(NO_SYNC.to_owned())
    }

    /// What the job `job_id` found, `None` while it still listens, or why
    /// it stopped.
    fn lined_up(&mut self, job_id: &str) -> Result<Option<Synced>, String> {
        let _ = job_id;
        Err(NO_SYNC.to_owned())
    }
}

/// A box to follow on a video clip, as the host's tracking job takes it.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackAsk {
    /// The video clip the box is on.
    pub target: SegmentId,
    /// The timeline time the box is on, in microseconds.
    pub at_us: i64,
    /// The box's corners in canvas units (0 is the middle, 1 is half the
    /// canvas, y up): top left, top right, bottom right, bottom left.
    pub corners: [(f64, f64); 4],
    pub mode: TrackMode,
}

/// An object to cut out of a clip by taps and a box, as the host's
/// selection model takes it.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectAsk {
    pub segment_id: SegmentId,
    /// The timeline time of the frame to select on; `None` for the clip's
    /// first frame.
    pub at_us: Option<i64>,
    /// Taps in the clip's own picture, over what shows of it after its
    /// crop or fill (-1 to 1, y up), each keeping or
    /// taking out what is under it.
    pub taps: Vec<((f64, f64), bool)>,
    /// A box around the object in the same units: two opposite corners.
    pub area: Option<((f64, f64), (f64, f64))>,
    /// Move the model's edge onto the object's own edge in the picture.
    pub snap: bool,
}

/// A box in a clip's picture: its left top corner, then its right bottom
/// one, -1 to 1 each way, y up.
pub type PictureBox = ((f64, f64), (f64, f64));

/// What the host's selection model found for a [`SelectAsk`].
#[derive(Clone, Debug, PartialEq)]
pub struct Selected {
    pub selection: cutlass_effects::Selection,
    /// The box around what was found, in the clip's own picture as the
    /// ask's box is; past -1 or 1 where a crop hides some of it.
    pub found: Option<PictureBox>,
    /// The ask's box on the media's whole frame, when a crop or a fill
    /// makes that another box than the one asked.
    pub on_file: Option<PictureBox>,
    /// The ask's taps on the media's whole frame, where a pick is kept.
    pub taps: Vec<((f64, f64), bool)>,
}

/// Where the shots of a clip change, from the host's scene detector.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cuts {
    /// Every cut in the part of the file the clip plays, in the file's own
    /// time: the start of a new shot's first frame.
    pub source: Vec<i64>,
    /// The timeline times the clip can be split at for them.
    pub timeline: Vec<i64>,
}

/// How a selection's edge is drawn and whether it follows its object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectEdge {
    pub shrink: u16,
    pub feather: u16,
    pub invert: bool,
    /// Follow the tapped object through a video with Remove BG's custom
    /// removal instead of holding one frame's selection.
    pub follow: bool,
}

/// A tracking job, the draft revision it started on, and what it will do
/// when its path is in.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackJob {
    /// The id the host assigned.
    pub id: String,
    /// `draft.session().revision()` when the job started.
    pub revision: u64,
    pub target: SegmentId,
    pub at_us: i64,
    pub followers: Vec<SegmentId>,
    /// The clips whose mask follows instead.
    pub masks: Vec<SegmentId>,
    /// Whether the followers grow with the target, and their gap to it.
    pub with: cutlass_model::FollowWith,
}

/// Follows a box through a clip. The host reads the frames; the registry
/// writes the path with a `Track` request.
pub trait Tracking {
    /// Starts a job for `ask` and returns its id.
    fn start(&mut self, ask: &TrackAsk) -> Result<String, String>;
    /// Returns the path for `job_id`, `None` while the host is still
    /// tracking, or an error string from the host.
    fn poll(&mut self, job_id: &str) -> Result<Option<TrackPath>, String>;
    /// Returns `path`, in canvas units, in clip `clip`'s own frame (-1 to
    /// 1, y up) over the clip's span, where its mask is drawn; `None` when
    /// the clip is not on the canvas.
    fn clip_path(&self, draft: &Draft, clip: &SegmentId, path: &TrackPath) -> Option<TrackPath>;
    /// The selection `ask`'s taps and box make on its clip's frame, from
    /// the host's selection model.
    fn select(&mut self, ask: &SelectAsk) -> Result<Selected, String> {
        let _ = ask;
        Err("this host has no selection model".to_owned())
    }
    /// The cuts inside the video clip `clip`. It splits nothing;
    /// `cuts.find` does when asked to. A host that cannot wait for a file
    /// to be read keeps this answer.
    fn cuts(&mut self, clip: &SegmentId) -> Result<Cuts, String> {
        let _ = clip;
        Err(
            "this Cutlass cannot look for cuts here; in the window, right-click the video clip \
             and choose Split scenes"
                .to_owned(),
        )
    }
    /// Where a crop of `clip` that fills the canvas of `draft` should have
    /// its middle to keep the clip's faces in view, as fractions of the
    /// picture from its top left; `None` when it shows no face. A few
    /// frames are looked at, and no new one after `until`.
    fn faces(
        &mut self,
        draft: &Draft,
        clip: &SegmentId,
        until: std::time::Instant,
    ) -> Result<Option<(f64, f64)>, String> {
        let _ = (draft, clip, until);
        Err("faces cannot be looked for here".to_owned())
    }
}

/// Searches bundled effect and animation ids.
pub trait Catalog {
    /// Returns ids that match `query`.
    fn search(&mut self, query: &str) -> Result<Vec<String>, String>;
}

/// Makes a package available. The registry does not download it.
pub trait Packages {
    /// Asks the host to make `package_id` available.
    fn ensure(&mut self, package_id: &str) -> Result<(), String>;
}

/// What `export.start` asks the host to write.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExportAsk {
    /// The file: `.png` for the frame at the player's time, `.mp4`, `.mov`
    /// or `.m4v` for the whole project as H.264.
    pub path: String,
    /// The picture's short side, one of [`EXPORT_SIDES`]; `None` is the
    /// canvas's own short side when it is a step, else the next step up.
    pub short_side: Option<u32>,
    /// How the mix is mastered.
    pub sound: SoundAsk,
}

/// How an export masters its mix, one gain to a loudness target then a
/// true-peak limiter, where it differs from the project's own (see
/// `set_mastering`). Each `None` is the project's; `Some(None)` is off.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoundAsk {
    /// The integrated loudness, in LUFS, the mix is brought to; off keeps
    /// its own.
    pub loudness: Option<Option<f32>>,
    /// The true peak, in dBTP, the limiter holds the mix under; off turns
    /// it off.
    pub ceiling: Option<Option<f32>>,
}

impl SoundAsk {
    /// The ceiling and the loudness target asked, the project's `stored`
    /// where none is named.
    #[must_use]
    pub fn over(&self, stored: &cutlass_model::Mastering) -> (Option<f32>, Option<f32>) {
        (
            self.ceiling.unwrap_or(stored.ceiling),
            self.loudness.unwrap_or(stored.loudness),
        )
    }
}

/// The loudness targets `lufs=` takes, in LUFS.
const LOUDNESS_TARGETS: std::ops::RangeInclusive<f32> = -40.0..=-5.0;
/// The ceilings `ceiling=` takes, in dBTP.
const CEILINGS: std::ops::RangeInclusive<f32> = -24.0..=0.0;

/// The short sides, in pixels, `export.start` may name with `size=`.
pub const EXPORT_SIDES: [u32; 6] = [480, 720, 1080, 1440, 2160, 4320];

/// Starts an export job and says what became of it.
pub trait Export {
    /// Starts the export `ask` names and returns the job id.
    fn start(&mut self, ask: &ExportAsk) -> Result<String, String>;
    /// What became of job `job_id`: `None` while it is still writing, what
    /// it wrote once it has, or why it failed.
    fn poll(&mut self, job_id: &str) -> Result<Option<String>, String>;
    /// The loudness and peaks of the project's mix, as it sums and as an
    /// export mastered as `sound` asks would carry it, in words. Nothing is
    /// written.
    fn measure(&mut self, _sound: &SoundAsk) -> Result<String, String> {
        Err("this host cannot measure the mix".to_owned())
    }
}

/// One registry call, after arguments have been parsed or built by the host.
#[derive(Clone, Debug, PartialEq)]
pub enum Invocation {
    /// Read a compact draft view.
    DraftQuery(DraftQuery),
    /// List the request kinds `draft.apply` takes, or show the named ones
    /// with an example each.
    DraftOps {
        /// The kinds to show; empty lists them all.
        names: Vec<String>,
    },
    /// Apply one combo, or preview it.
    DraftApply(ApplyInput),
    /// Undo the last committed combo, on the revision the caller read.
    DraftUndo { expected: u64 },
    /// Redo the combo that undo removed, on the revision the caller read.
    DraftRedo { expected: u64 },
    /// Forget every undo and redo step, on the revision the caller read,
    /// once the user allows it.
    DraftClearHistory { expected: u64 },
    /// Read the settings generation and the switches that leave the machine.
    SettingsGet,
    /// Write settings when `expected` is the current generation.
    SettingsSet {
        /// The generation the caller read.
        expected: u64,
        /// The settings to store.
        settings: Box<Settings>,
    },
    /// Seek the open player.
    PlayerSeek {
        /// Playhead time in microseconds.
        time_us: i64,
    },
    /// Start playback.
    PlayerPlay,
    /// Pause playback.
    PlayerPause,
    /// Look at the frame at a time.
    PlayerLook {
        /// The time in microseconds; the playhead when `None`.
        time_us: Option<i64>,
        /// The picture's short side at most, in pixels, never past the
        /// canvas; `u32::MAX` is the canvas size. `None` is the small look.
        short_side: Option<u32>,
    },
    /// Probe one media path through the host.
    MediaProbe {
        /// The path the host probes.
        path: String,
    },
    /// Start a transcription job.
    SpeechStart(HearAsk),
    /// Poll a transcription job.
    SpeechPoll {
        /// The id returned by start.
        job_id: String,
    },
    /// Start a text to speech job.
    VoiceStart(SayAsk),
    /// Poll a text to speech job.
    VoicePoll {
        /// The id returned by start.
        job_id: String,
    },
    /// Find the cuts inside a video clip.
    CutsFind {
        /// The video clip whose cuts are found.
        segment_id: SegmentId,
        /// Split the clip at them too.
        split: bool,
    },
    /// Find an audio clip's beats and mark them.
    BeatsMark {
        /// The audio clip.
        segment_id: SegmentId,
    },
    /// Measure clips and bring each to one loudness.
    AudioNormalize {
        /// The clips, in the order asked.
        segment_ids: Vec<SegmentId>,
        /// The integrated loudness to bring them to, in LUFS.
        target: f64,
    },
    /// Cut a clip down to an object found by taps and a box.
    SelectObject { ask: SelectAsk, edge: SelectEdge },
    /// Start a tracking job.
    TrackStart {
        /// The box to follow.
        ask: TrackAsk,
        /// The clips that will follow it.
        followers: Vec<SegmentId>,
        /// The clips whose mask will follow it.
        masks: Vec<SegmentId>,
        /// Whether the followers grow with the target, and their gap to it.
        with: cutlass_model::FollowWith,
    },
    /// Poll a tracking job, and write its path when it is in.
    TrackPoll {
        /// The id returned by start.
        job_id: String,
    },
    /// Find where clips of one moment start on one clock.
    SyncStart(SyncAsk),
    /// Read a sync job: pending, stale, or what it found.
    SyncPoll {
        /// The id `sync.start` returned.
        job_id: String,
    },
    /// Search the catalog.
    CatalogSearch {
        /// The search text.
        query: String,
    },
    /// Ask the host to make a package available.
    PackageEnsure {
        /// The package id.
        package_id: String,
    },
    /// Start an export. `replace` asks before a file would be overwritten.
    ExportStart {
        /// The file and how to write it.
        ask: ExportAsk,
        /// Whether an existing file would be replaced.
        replace: bool,
    },
    /// Measure the loudness and peaks of the project's mix, raw and as
    /// `sound` masters it.
    ExportMeasure {
        /// The loudness target and ceiling to measure the export with.
        sound: SoundAsk,
    },
    /// Ask what became of an export.
    ExportPoll {
        /// The id returned by start.
        job_id: String,
    },
    /// Run source in the injected sandbox.
    SandboxRun {
        /// The source text.
        source: String,
        /// The JSON input.
        input_json: String,
    },
    /// Load the one skill that matches `ask`.
    SkillLoad {
        /// The user's ask.
        ask: String,
    },
    /// Add a skill folder from outside the app. This is not a model tool name.
    AddExternalSkill {
        /// The skill path.
        path: String,
    },
    /// Call a tool on one MCP server.
    McpCall {
        /// The server name.
        server: String,
        /// The tool name.
        tool: String,
        /// Opaque arguments.
        arguments: String,
    },
}

/// Why a registry call did not return a tool result.
#[derive(Debug, PartialEq, Eq)]
pub enum ToolError {
    /// The tool name is not in the registry.
    Unknown(String),
    /// The draft tool failed.
    Draft(crate::draft::DraftError),
    /// The settings tool failed.
    Settings(SettingsToolError),
    /// The host refused an approval.
    Approval(crate::approval::ApprovalError),
    /// A skill could not be added.
    Skill(crate::skill::SkillError),
    /// The sandbox did not return JSON.
    Sandbox(crate::sandbox::SandboxError),
    /// The MCP call failed.
    Mcp(McpError),
    /// A host trait returned an error string.
    Host(String),
    /// No skill matched the ask.
    SkillNotFound {
        /// The titles of the skills there are.
        titles: Vec<String>,
    },
    /// `speech.poll` named a job this registry did not start.
    SpeechUnknown {
        /// The id that was asked for.
        job_id: String,
    },
    /// `track.poll` named a job this registry did not start.
    TrackUnknown {
        /// The id that was asked for.
        job_id: String,
    },
    /// `sync.poll` was asked for a job `sync.start` did not start.
    SyncUnknown {
        /// The id asked for.
        job_id: String,
    },
    /// The argument text is not the grammar for that tool.
    BadArguments(String),
}

impl fmt::Display for ToolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(name) => write!(formatter, "unknown tool {name}"),
            Self::Draft(error) => write!(formatter, "{error}"),
            Self::Settings(error) => write!(formatter, "{error}"),
            Self::Approval(error) => write!(formatter, "{error}"),
            Self::Skill(error) => write!(formatter, "{error}"),
            Self::Sandbox(error) => write!(formatter, "{error}"),
            Self::Mcp(error) => write!(formatter, "{error}"),
            Self::Host(message) => write!(formatter, "{message}"),
            Self::SkillNotFound { titles } => write!(
                formatter,
                "skill not found; the skills are: {}. Ask by one of those names, or go on \
                 without one",
                titles.join(", ")
            ),
            Self::SpeechUnknown { job_id } => write!(formatter, "unknown speech job {job_id}"),
            Self::TrackUnknown { job_id } => write!(formatter, "unknown tracking job {job_id}"),
            Self::SyncUnknown { job_id } => write!(formatter, "unknown sync job {job_id}"),
            Self::BadArguments(message) => write!(formatter, "{message}"),
        }
    }
}

impl std::error::Error for ToolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Draft(error) => Some(error),
            Self::Settings(error) => Some(error),
            Self::Approval(error) => Some(error),
            Self::Skill(error) => Some(error),
            Self::Sandbox(error) => Some(error),
            Self::Mcp(error) => Some(error),
            Self::Unknown(_)
            | Self::Host(_)
            | Self::SkillNotFound { .. }
            | Self::SpeechUnknown { .. }
            | Self::TrackUnknown { .. }
            | Self::SyncUnknown { .. }
            | Self::BadArguments(_) => None,
        }
    }
}

/// Draft, settings, skills, and the host services the registry calls.
pub struct Registry<P, Med, Sp, Cat, Pkg, Exp, Sand, Appr, Tr, Trk> {
    /// Draft queries and combos.
    pub draft: DraftTools,
    /// The settings file and its generation.
    pub settings: SettingsTool,
    /// Bundled skills and skills the host has allowed.
    pub skills: SkillLibrary,
    /// The open player.
    pub player: P,
    /// Media probes.
    pub media: Med,
    /// Transcription.
    pub speech: Sp,
    /// Catalog search.
    pub catalog: Cat,
    /// Package installs.
    pub packages: Pkg,
    /// Export jobs.
    pub export: Exp,
    /// The sandbox runner.
    pub sandbox: Sand,
    /// Host approval.
    pub approver: Appr,
    /// MCP calls.
    pub mcp: McpClient<Tr>,
    /// Tracking.
    pub tracking: Trk,
    speech_jobs: BTreeMap<String, SpeechJob>,
    track_jobs: BTreeMap<String, TrackJob>,
    sync_jobs: BTreeMap<String, SyncJob>,
    /// The picture the call running now made, for its outcome.
    looked: Option<Picture>,
}

impl<P, Med, Sp, Cat, Pkg, Exp, Sand, Appr, Tr, Trk>
    Registry<P, Med, Sp, Cat, Pkg, Exp, Sand, Appr, Tr, Trk>
where
    P: Player,
    Med: Media,
    Sp: Speech,
    Cat: Catalog,
    Pkg: Packages,
    Exp: Export,
    Sand: Sandbox,
    Appr: Approver,
    Tr: McpTransport,
    Trk: Tracking,
{
    /// Builds a registry from the draft, settings, player, media, speech, catalog, and `(packages, export, sandbox, approver, mcp, tracking)`.
    #[must_use]
    pub fn new(
        draft: DraftTools,
        settings: SettingsTool,
        player: P,
        media: Med,
        speech: Sp,
        catalog: Cat,
        (packages, export, sandbox, approver, mcp, tracking): (
            Pkg,
            Exp,
            Sand,
            Appr,
            McpClient<Tr>,
            Trk,
        ),
    ) -> Self {
        let skills = SkillLibrary::bundled().with_folders(&settings.settings().skill_folders);
        Self {
            draft,
            settings,
            skills,
            player,
            media,
            speech,
            catalog,
            packages,
            export,
            sandbox,
            approver,
            mcp,
            tracking,
            speech_jobs: BTreeMap::new(),
            track_jobs: BTreeMap::new(),
            sync_jobs: BTreeMap::new(),
            looked: None,
        }
    }

    /// The transcription jobs this registry started, so a host that builds
    /// a registry for each call can hand them to the next one.
    #[must_use]
    pub fn take_speech_jobs(&mut self) -> BTreeMap<String, SpeechJob> {
        std::mem::take(&mut self.speech_jobs)
    }

    /// Carry on the jobs an earlier registry started.
    pub fn set_speech_jobs(&mut self, jobs: BTreeMap<String, SpeechJob>) {
        self.speech_jobs = jobs;
    }

    /// The tracking jobs this registry started, for the next registry.
    #[must_use]
    pub fn take_track_jobs(&mut self) -> BTreeMap<String, TrackJob> {
        std::mem::take(&mut self.track_jobs)
    }

    /// Carry on the tracking jobs an earlier registry started.
    pub fn set_track_jobs(&mut self, jobs: BTreeMap<String, TrackJob>) {
        self.track_jobs = jobs;
    }

    /// The sync jobs this registry started, for the next registry.
    #[must_use]
    pub fn take_sync_jobs(&mut self) -> BTreeMap<String, SyncJob> {
        std::mem::take(&mut self.sync_jobs)
    }

    /// Carry on the sync jobs an earlier registry started.
    pub fn set_sync_jobs(&mut self, jobs: BTreeMap<String, SyncJob>) {
        self.sync_jobs = jobs;
    }

    /// Runs one call and returns its text.
    pub fn invoke(&mut self, call: Invocation) -> Result<String, ToolError> {
        match call {
            Invocation::DraftQuery(query) => self
                .draft
                .query(&query)
                .map(|view| view.to_string())
                .map_err(ToolError::Draft),
            Invocation::DraftOps { names } => {
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                crate::ops::describe(&names).map_err(ToolError::BadArguments)
            }
            Invocation::DraftApply(input) => {
                let mut wrote = Vec::new();
                let applied = self.apply(input, &mut wrote);
                if applied.is_err() {
                    for path in wrote {
                        self.media.let_go(&path);
                    }
                }
                applied
            }
            Invocation::DraftUndo { expected } => {
                same_revision(&self.draft, expected)?;
                self.draft
                    .undo()
                    .map(|revision| format!("revision={revision}"))
                    .map_err(ToolError::Draft)
            }
            Invocation::DraftRedo { expected } => {
                same_revision(&self.draft, expected)?;
                self.draft
                    .redo()
                    .map(|revision| format!("revision={revision}"))
                    .map_err(ToolError::Draft)
            }
            Invocation::DraftClearHistory { expected } => {
                same_revision(&self.draft, expected)?;
                authorize(
                    &mut self.approver,
                    ApprovalAction::ClearUndoHistory,
                    MODEL_SAYS_APPROVED,
                )
                .map_err(ToolError::Approval)?;
                self.draft
                    .clear_history()
                    .map(|revision| format!("revision={revision} cleared: nothing to undo or redo"))
                    .map_err(|error| {
                        ToolError::Host(format!("the undo history was not cleared: {error}"))
                    })
            }
            Invocation::SettingsGet => Ok(show_settings(&self.settings)),
            Invocation::SettingsSet { expected, settings } => {
                set_settings(&mut self.settings, &mut self.approver, expected, *settings)
            }
            Invocation::PlayerSeek { time_us } => {
                let end = timeline_end(self.draft.session().draft());
                if time_us < 0 || (end > 0 && time_us > end) {
                    return Err(ToolError::BadArguments(format!(
                        "player.seek takes a time from 0 to {end}, where the last clip ends, \
                         not {time_us}"
                    )));
                }
                host_unit(self.player.seek(time_us))
            }
            Invocation::PlayerPlay => host_unit(self.player.play()),
            Invocation::PlayerPause => host_unit(self.player.pause()),
            Invocation::PlayerLook {
                time_us,
                short_side,
            } => {
                let end = timeline_end(self.draft.session().draft());
                if let Some(time_us) = time_us
                    && (time_us < 0 || time_us > end)
                {
                    return Err(ToolError::BadArguments(format!(
                        "player.look takes a time from 0 to {end}, where the last clip ends, \
                         not {time_us}"
                    )));
                }
                let frame = self
                    .player
                    .look(time_us, short_side)
                    .map_err(ToolError::Host)?;
                if frame.picture.data.len() > PICTURE_LIMIT {
                    return Err(ToolError::Host(
                        "the frame's picture is too large to send".to_owned(),
                    ));
                }
                let mut said = format!(
                    "frame at {}, {}x{}: the picture is with this result",
                    frame.time_us, frame.width, frame.height
                );
                if !frame.missing.is_empty() {
                    said.push_str(". ");
                    said.push_str(&frame.missing);
                }
                self.looked = Some(frame.picture);
                Ok(said)
            }
            Invocation::MediaProbe { path } => self
                .media
                .probe(&path)
                .map(|info| format_probe(&info))
                .map_err(ToolError::Host),
            Invocation::SpeechStart(ask) => {
                start_speech(&self.draft, &mut self.speech, &mut self.speech_jobs, &ask)
            }
            Invocation::SpeechPoll { job_id } => {
                poll_speech(&self.draft, &mut self.speech, &self.speech_jobs, &job_id)
            }
            Invocation::VoiceStart(ask) => self
                .speech
                .say(&ask)
                .map(|id| format!("job={id}"))
                .map_err(ToolError::Host),
            Invocation::VoicePoll { job_id } => match self.speech.said(&job_id) {
                Ok(Some(made)) => Ok(made),
                Ok(None) => Ok("pending".to_owned()),
                Err(error) => Err(ToolError::Host(error)),
            },
            Invocation::BeatsMark { segment_id } => self.mark_beats(&segment_id),
            Invocation::CutsFind { segment_id, split } => self.find_cuts(&segment_id, split),
            Invocation::AudioNormalize {
                segment_ids,
                target,
            } => self.normalize(&segment_ids, target),
            Invocation::TrackStart {
                ask,
                followers,
                masks,
                with,
            } => {
                // A clip that is not there is said now, not after the
                // tracking has run.
                let draft = self.draft.session().draft();
                for id in std::iter::once(&ask.target).chain(&followers).chain(&masks) {
                    let there = draft
                        .tracks
                        .iter()
                        .any(|track| track.segments.iter().any(|segment| &segment.id == id));
                    if !there {
                        return Err(ToolError::BadArguments(format!(
                            "track.start: no clip has the id {id}"
                        )));
                    }
                }
                let id = self.tracking.start(&ask).map_err(ToolError::Host)?;
                let revision = self.draft.session().revision();
                self.track_jobs.insert(
                    id.clone(),
                    TrackJob {
                        id: id.clone(),
                        revision,
                        target: ask.target,
                        at_us: ask.at_us,
                        followers,
                        masks,
                        with,
                    },
                );
                Ok(format!("job={id} revision={revision}"))
            }
            Invocation::TrackPoll { job_id } => self.poll_track(&job_id),
            Invocation::SyncStart(ask) => {
                let session = self.draft.session();
                sync_tool::start(
                    session.draft(),
                    session.revision(),
                    &mut self.speech,
                    &mut self.sync_jobs,
                    &ask,
                )
            }
            Invocation::SyncPoll { job_id } => sync_tool::poll(
                self.draft.session().revision(),
                &mut self.speech,
                &mut self.sync_jobs,
                &job_id,
            ),
            Invocation::SelectObject { ask, edge } => self.select_object(&ask, edge),
            Invocation::CatalogSearch { query } => self
                .catalog
                .search(&query)
                .map(|ids| catalog_answer(&ids))
                .map_err(ToolError::Host),
            Invocation::PackageEnsure { package_id } => self
                .packages
                .ensure(&package_id)
                .map(|()| "ok".to_owned())
                .map_err(ToolError::Host),
            Invocation::ExportStart { ask, replace } => {
                let id = start_export(&mut self.export, &mut self.approver, &ask, replace)?;
                // A host that writes before it answers has the result now.
                Ok(match self.export.poll(&id) {
                    Ok(Some(done)) => format!("job={id} finished: {done}"),
                    _ => format!("job={id}"),
                })
            }
            Invocation::ExportMeasure { sound } => {
                self.export.measure(&sound).map_err(ToolError::Host)
            }
            Invocation::ExportPoll { job_id } => self
                .export
                .poll(&job_id)
                .map(|done| match done {
                    Some(done) => format!("finished: {done}"),
                    None => "pending".to_owned(),
                })
                .map_err(ToolError::Host),
            Invocation::SandboxRun { source, input_json } => self
                .sandbox
                .run(&source, &input_json)
                .map_err(ToolError::Sandbox),
            Invocation::SkillLoad { ask } if ask.is_empty() || ask == "list" => {
                Ok(self.skills.listing())
            }
            Invocation::SkillLoad { ask } => {
                self.skills
                    .load(&ask)
                    .map(format_skill)
                    .ok_or_else(|| ToolError::SkillNotFound {
                        titles: self
                            .skills
                            .titles()
                            .into_iter()
                            .map(str::to_owned)
                            .collect(),
                    })
            }
            Invocation::AddExternalSkill { path } => {
                add_skill(&mut self.skills, &mut self.approver, Path::new(&path))
                    .map(|()| "ok".to_owned())
            }
            Invocation::McpCall {
                server,
                tool,
                arguments,
            } => call_mcp(
                &mut self.mcp,
                self.settings.settings(),
                &server,
                &tool,
                &arguments,
            ),
        }
    }

    /// Parses a model tool call. `draft.apply` takes JSON; `settings.set`
    /// takes the generation it read and the changes to merge, and any
    /// change that needs the user's allow still asks the host.
    pub fn parse(&self, name: &str, arguments: &str) -> Result<Invocation, ToolError> {
        let arguments = arguments.trim();
        match name {
            "draft.query" => parse_query(arguments),
            "draft.apply" => parse_apply(arguments),
            "draft.undo" => revision_arg(arguments, "draft.undo")
                .map(|expected| Invocation::DraftUndo { expected }),
            "draft.redo" => revision_arg(arguments, "draft.redo")
                .map(|expected| Invocation::DraftRedo { expected }),
            "draft.clear_history" => revision_arg(arguments, "draft.clear_history")
                .map(|expected| Invocation::DraftClearHistory { expected }),
            "settings.get" => bare(arguments, "settings.get", Invocation::SettingsGet),
            "settings.set" => parse_settings_set(self.settings.settings(), arguments),
            "player.seek" => {
                one_i64(arguments, "player.seek").map(|time_us| Invocation::PlayerSeek { time_us })
            }
            "player.play" => bare(arguments, "player.play", Invocation::PlayerPlay),
            "player.pause" => bare(arguments, "player.pause", Invocation::PlayerPause),
            "player.look" => parse_look(arguments),
            "media.probe" => {
                let path = text_arg(arguments, "media.probe")?;
                full_path(&path, "media.probe")?;
                Ok(Invocation::MediaProbe { path })
            }
            "speech.start" => parse_hear(arguments),
            "speech.poll" => {
                text_arg(arguments, "speech.poll").map(|job_id| Invocation::SpeechPoll { job_id })
            }
            "voice.start" => parse_say(arguments),
            "voice.poll" => {
                text_arg(arguments, "voice.poll").map(|job_id| Invocation::VoicePoll { job_id })
            }
            "beats.mark" => text_arg(arguments, "beats.mark").map(|id| Invocation::BeatsMark {
                segment_id: SegmentId::new(id),
            }),
            "cuts.find" => parse_cuts(arguments),
            "audio.normalize" => parse_normalize(arguments),
            "track.start" => parse_track(arguments),
            "sync.start" => sync_tool::parse(arguments),
            "sync.poll" => {
                text_arg(arguments, "sync.poll").map(|job_id| Invocation::SyncPoll { job_id })
            }
            "select.object" => parse_select(arguments),
            "track.poll" => {
                text_arg(arguments, "track.poll").map(|job_id| Invocation::TrackPoll { job_id })
            }
            "catalog.search" => Ok(Invocation::CatalogSearch {
                query: arguments.to_owned(),
            }),
            "package.ensure" => text_arg(arguments, "package.ensure")
                .map(|package_id| Invocation::PackageEnsure { package_id }),
            "export.start" => parse_export(arguments),
            "export.poll" => {
                text_arg(arguments, "export.poll").map(|job_id| Invocation::ExportPoll { job_id })
            }
            "sandbox.run" => Ok(parse_sandbox(arguments)),
            "skill.load" => Ok(Invocation::SkillLoad {
                ask: arguments.to_owned(),
            }),
            "mcp.call" => parse_mcp(arguments),
            other => Err(ToolError::Unknown(other.to_owned())),
        }
    }

    /// Checks and applies `input`. What it wrote into the project on the way
    /// is added to `wrote`.
    fn apply(
        &mut self,
        mut input: ApplyInput,
        wrote: &mut Vec<String>,
    ) -> Result<String, ToolError> {
        let dry_run = input.mode == ApplyMode::DryRun;
        let packed = check_imports(&mut self.media, &mut input.requests, dry_run, wrote)?;
        check_motions(
            &mut self.media,
            self.draft.session(),
            &input.requests,
            &packed,
        )?;
        note_silent_cameras(
            &mut self.media,
            &mut self.draft,
            input.expected_revision,
            &input.requests,
        );
        let focus = self.focus_on_faces(&mut input);
        self.draft
            .apply(input)
            .map(|result| {
                // The focus goes on the first line, before the notes' own.
                let said = result.to_string();
                let end = said.find('\n').unwrap_or(said.len());
                let (first, notes) = said.split_at(end);
                format!("{first}{focus}{notes}")
            })
            .map_err(ToolError::Draft)
    }

    /// Name the point each fill that asks for faces is about, and say what
    /// it was. A combo that is only tried, or that would be refused, is
    /// left as it is.
    fn focus_on_faces(&mut self, input: &mut ApplyInput) -> String {
        let session = self.draft.session();
        if input.mode != ApplyMode::Commit
            || input.expected_revision != session.revision()
            || !input.requests.iter().any(asks_for_faces)
        {
            return String::new();
        }
        // The clip and the canvas are as the requests before it leave them.
        let mut trial = session.clone();
        let until = std::time::Instant::now() + FACES_WITHIN;
        let mut said = Vec::new();
        let mut applied = 0;
        for index in 0..input.requests.len() {
            if !asks_for_faces(&input.requests[index]) {
                continue;
            }
            let before = &input.requests[applied..index];
            if trial.apply(trial.revision(), before).is_err() {
                return String::new();
            }
            applied = index;
            let Some(Request::SetFit {
                segment_id, focus, ..
            }) = input.requests.get_mut(index)
            else {
                continue;
            };
            let found = if std::time::Instant::now() < until {
                self.tracking.faces(trial.draft(), segment_id, until)
            } else {
                Err("no time left to look; ask again for this clip alone".to_owned())
            };
            said.push(match found {
                Ok(Some((x, y))) => {
                    *focus = Some(cutlass_session::FitFocus::At([x, y]));
                    format!("{segment_id}:{x:.3},{y:.3}")
                }
                Ok(None) => format!("{segment_id}:middle (no face found)"),
                Err(why) => format!("{segment_id}:middle ({why})"),
            });
        }
        format!(" focus={}", said.join("; "))
    }

    /// Find where the shots of the video clip `segment_id` change, and
    /// split it there as one undo step when `split`.
    fn find_cuts(&mut self, segment_id: &SegmentId, split: bool) -> Result<String, ToolError> {
        let draft = self.draft.session().draft();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == segment_id)
            .ok_or_else(|| {
                ToolError::BadArguments(format!("cuts.find: no clip has the id {segment_id}"))
            })?;
        if !matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(cutlass_model::MaterialRef::Video(video)) if !video.is_model()
        ) {
            return Err(ToolError::BadArguments(format!(
                "cuts.find: {segment_id} is not a video clip"
            )));
        }
        let mut revision = self.draft.session().revision();
        let cuts = self.tracking.cuts(segment_id).map_err(ToolError::Host)?;
        let joined = |times: &[i64]| {
            let times: Vec<String> = times.iter().map(ToString::to_string).collect();
            times.join(",")
        };
        let mut pieces = Vec::new();
        if split && !cuts.timeline.is_empty() {
            let draft = self.draft.session().draft();
            let taken = |id: &str| {
                draft
                    .tracks
                    .iter()
                    .flat_map(|track| &track.segments)
                    .any(|segment| segment.id.as_str() == id)
            };
            pieces = (1_u32..)
                .map(|n| format!("{segment_id}-shot-{n}"))
                .filter(|id| !taken(id))
                .take(cuts.timeline.len())
                .collect();
            // The last first, so the clip keeps its id and what is left to
            // cut.
            let requests = cuts
                .timeline
                .iter()
                .zip(&pieces)
                .rev()
                .map(|(at, piece)| Request::Split {
                    segment_id: segment_id.clone(),
                    at: Micros(*at),
                    right_id: SegmentId::new(piece),
                })
                .collect();
            revision = self
                .draft
                .apply(ApplyInput {
                    request_id: None,
                    expected_revision: revision,
                    requests,
                    mode: ApplyMode::Commit,
                })
                .map_err(ToolError::Draft)?
                .revision;
        }
        let mut said = format!(
            "revision={revision} found={} cuts_us={} source_us={}",
            cuts.source.len(),
            joined(&cuts.timeline),
            joined(&cuts.source)
        );
        if split {
            said.push_str(&format!(" clips={segment_id}"));
            for piece in &pieces {
                said.push_str(&format!(",{piece}"));
            }
        }
        Ok(said)
    }

    /// Find the beats of the audio clip `segment_id` through the host and
    /// mark the ones not marked yet, as one undo step. The answer gives
    /// the revision after and every beat the clip now has where it sits
    /// on the timeline, so cuts can be put on them.
    fn mark_beats(&mut self, segment_id: &SegmentId) -> Result<String, ToolError> {
        let draft = self.draft.session().draft();
        let Some(kind) = draft.tracks.iter().find_map(|track| {
            track
                .segments
                .iter()
                .any(|segment| &segment.id == segment_id)
                .then_some(&track.kind)
        }) else {
            return Err(ToolError::BadArguments(format!(
                "beats.mark: no clip has the id {segment_id}"
            )));
        };
        if !track_holds_beats(kind) {
            return Err(ToolError::BadArguments(format!(
                "beats.mark: {segment_id} is not on an audio lane; a beat belongs on audio"
            )));
        }
        let revision = self.draft.session().revision();
        let found = self.speech.beats(segment_id).map_err(ToolError::Host)?;
        let draft = self.draft.session().draft();
        let Some(segment) = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == segment_id)
        else {
            return Err(ToolError::Host(format!(
                "{segment_id} went while its beats were found"
            )));
        };
        let marked = segment_beats(&draft.materials, segment)
            .map(user_beats)
            .unwrap_or_default();
        let sources = beats_to_mark(segment, &marked, &found);
        let mut revision = revision;
        if !sources.is_empty() {
            // The first beat makes the clip's beats material when it has none.
            let material_id = (1_u32..)
                .map(|n| format!("beats-{n}"))
                .find(|id| draft.materials.get(id).is_none())
                .map(MaterialId::new)
                .unwrap_or_default();
            let requests = sources
                .iter()
                .map(|source| Request::AddBeat {
                    segment_id: segment_id.clone(),
                    source: Micros(*source),
                    material_id: material_id.clone(),
                })
                .collect();
            revision = self
                .draft
                .apply(ApplyInput {
                    request_id: None,
                    expected_revision: revision,
                    requests,
                    mode: ApplyMode::Commit,
                })
                .map_err(ToolError::Draft)?
                .revision;
        }
        let draft = self.draft.session().draft();
        let mut times: Vec<i64> = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .filter(|segment| &segment.id == segment_id)
            .flat_map(|segment| {
                segment_beats(&draft.materials, segment)
                    .map(user_beats)
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|source| beat_timeline_time(segment, source))
            })
            .map(|time| time.0)
            .collect();
        times.sort_unstable();
        let joined: Vec<String> = times.iter().map(ToString::to_string).collect();
        Ok(format!(
            "revision={revision} found={} marked={} beats_us={}",
            found.len(),
            sources.len(),
            joined.join(",")
        ))
    }

    /// Measure each clip through the host and store the gain that brings
    /// it to `target`, every clip as one undo step. A clip that is not on
    /// the timeline, cannot hold a sound, or measures nothing stops the
    /// call before anything is stored.
    fn normalize(&mut self, segment_ids: &[SegmentId], target: f64) -> Result<String, ToolError> {
        let revision = self.draft.session().revision();
        let mut lines = Vec::new();
        let mut requests = Vec::new();
        for segment_id in segment_ids {
            let draft = self.draft.session().draft();
            let Some(kind) = draft.tracks.iter().find_map(|track| {
                track
                    .segments
                    .iter()
                    .any(|segment| &segment.id == segment_id)
                    .then_some(&track.kind)
            }) else {
                return Err(ToolError::BadArguments(format!(
                    "audio.normalize: no clip on the timeline has the id {segment_id}"
                )));
            };
            if !matches!(kind, TrackType::Audio | TrackType::Video | TrackType::Mixed) {
                return Err(ToolError::BadArguments(format!(
                    "audio.normalize: {segment_id} has no sound to measure"
                )));
            }
            let loudness = self
                .speech
                .loudness(segment_id)
                .map_err(|error| ToolError::Host(format!("{segment_id}: {error}")))?;
            let gain_db = (target - loudness).clamp(
                -cutlass_model::Normalize::MAX_GAIN_DB,
                cutlass_model::Normalize::MAX_GAIN_DB,
            );
            // Two decimals: the gain a tenth of a dB off is not heard.
            let gain_db = (gain_db * 100.0).round() / 100.0;
            lines.push(format!(
                "{segment_id} lufs={loudness:.1} gain_db={gain_db:.2}"
            ));
            requests.push(Request::SetNormalize {
                segment_id: segment_id.clone(),
                normalize: Some(cutlass_model::Normalize::new(target, gain_db)),
            });
        }
        let revision = self
            .draft
            .apply(ApplyInput {
                request_id: None,
                expected_revision: revision,
                requests,
                mode: ApplyMode::Commit,
            })
            .map_err(ToolError::Draft)?
            .revision;
        Ok(format!(
            "revision={revision} target={target}\n{}",
            lines.join("\n")
        ))
    }

    /// Poll `job_id`; once its path is in and the draft has not moved,
    /// write it as one `Track` request.
    fn poll_track(&mut self, job_id: &str) -> Result<String, ToolError> {
        let Some(job) = self.track_jobs.get(job_id).cloned() else {
            return Err(ToolError::TrackUnknown {
                job_id: job_id.to_owned(),
            });
        };
        let polled = self.tracking.poll(job_id);
        if self.draft.session().revision() != job.revision {
            self.track_jobs.remove(job_id);
            return Ok("stale".to_owned());
        }
        let Some(path) = polled.map_err(|error| {
            self.track_jobs.remove(job_id);
            ToolError::Host(error)
        })?
        else {
            return Ok("pending".to_owned());
        };
        self.track_jobs.remove(job_id);
        let draft = self.draft.session().draft();
        let tracking_id = (1_u32..)
            .map(|n| format!("tracking-{n}"))
            .find(|id| draft.materials.get(id).is_none())
            .map(MaterialId::new)
            .unwrap_or_default();
        let frames = path.samples.len();
        let mut masks = Vec::with_capacity(job.masks.len());
        for id in &job.masks {
            let clip_path = self.tracking.clip_path(draft, id, &path).ok_or_else(|| {
                ToolError::Host(format!("clip {id} is not on the canvas along the track"))
            })?;
            masks.push((id.clone(), clip_path).into());
        }
        let result = self
            .draft
            .apply(ApplyInput {
                request_id: None,
                expected_revision: job.revision,
                requests: vec![Request::Track {
                    target: job.target,
                    followers: job.followers,
                    tracking_id,
                    anchor: Micros(job.at_us),
                    path,
                    masks,
                    with: job.with,
                }],
                mode: ApplyMode::Commit,
            })
            .map_err(ToolError::Draft)?;
        Ok(format!("revision={} frames={frames}", result.revision))
    }

    /// Cut `ask`'s clip down to the object its taps and box find, with
    /// `edge`, as one undo step; or, to follow it, set the clip's custom
    /// Remove BG to the taps on that frame.
    fn select_object(&mut self, ask: &SelectAsk, edge: SelectEdge) -> Result<String, ToolError> {
        let draft = self.draft.session().draft();
        let there = draft.tracks.iter().any(|track| {
            track
                .segments
                .iter()
                .any(|segment| segment.id == ask.segment_id)
        });
        if !there {
            return Err(ToolError::BadArguments(format!(
                "select.object: no clip has the id {}",
                ask.segment_id
            )));
        }
        let revision = self.draft.session().revision();
        let Selected {
            mut selection,
            found,
            on_file,
            taps,
        } = self.tracking.select(ask).map_err(ToolError::Host)?;
        let id = &ask.segment_id;
        let (request, said) = if edge.follow {
            let clicks = taps
                .iter()
                .map(|&((u, v), keep)| cutlass_effects::PickClick {
                    x: ((u + 1.0) * 0.5).clamp(0.0, 1.0),
                    y: ((1.0 - v) * 0.5).clamp(0.0, 1.0),
                    keep,
                })
                .collect();
            let matting = cutlass_effects::Matting {
                mode: cutlass_effects::MattingMode::Custom,
                feather: (f64::from(edge.feather) / 32.0).min(1.0),
                clean_up: (f64::from(edge.shrink) / 32.0).min(1.0),
                stroke: None,
                picks: vec![cutlass_effects::Pick {
                    frame: selection.frame,
                    clicks,
                    brushes: Vec::new(),
                }],
            };
            let request = Request::SetMatting {
                segment_id: id.clone(),
                material_id: MaterialId::new(format!("{id}-matting")),
                matting: Some(matting),
            };
            (
                request,
                " following it through the clip; the matte is made by a job".to_owned(),
            )
        } else {
            selection.shrink = edge.shrink;
            selection.feather = edge.feather;
            selection.invert = edge.invert;
            #[allow(clippy::cast_precision_loss)]
            let share = selection.selected() as f64
                / (f64::from(selection.width) * f64::from(selection.height)).max(1.0);
            let request = Request::SetSelection {
                segment_id: id.clone(),
                material_id: MaterialId::new(format!("{id}-selection")),
                selection: Some(selection),
            };
            (request, format!(" selected={share:.3} of the frame"))
        };
        let boxed = |((x0, y0), (x1, y1)): PictureBox| format!("{x0:.3},{y0:.3},{x1:.3},{y1:.3}");
        let mut said = said;
        if let Some(found) = found {
            said.push_str(&format!(" found={}", boxed(found)));
        }
        if let Some(on_file) = on_file {
            said.push_str(&format!(
                " box_on_file={} (the clip is cropped, and the box was read over what shows \
                 after the crop)",
                boxed(on_file)
            ));
        }
        let result = self
            .draft
            .apply(ApplyInput {
                request_id: None,
                expected_revision: revision,
                requests: vec![request],
                mode: ApplyMode::Commit,
            })
            .map_err(ToolError::Draft)?;
        Ok(format!("revision={}{said}", result.revision))
    }

    /// Adds a skill from outside the app after the host approves it.
    pub fn add_skill_outside(&mut self, path: &Path) -> Result<(), ToolError> {
        add_skill(&mut self.skills, &mut self.approver, path)
    }
}

impl<P, Med, Sp, Cat, Pkg, Exp, Sand, Appr, Tr, Trk> ToolSink
    for Registry<P, Med, Sp, Cat, Pkg, Exp, Sand, Appr, Tr, Trk>
where
    P: Player,
    Med: Media,
    Sp: Speech,
    Cat: Catalog,
    Pkg: Packages,
    Exp: Export,
    Sand: Sandbox,
    Appr: Approver,
    Tr: McpTransport,
    Trk: Tracking,
{
    fn run_tool(&mut self, call: &ToolCall) -> ToolOutcome {
        self.looked = None;
        let parsed = self.parse(&call.name, &call.arguments);
        let result = match parsed {
            Ok(invocation) => self.invoke(invocation),
            Err(error) => Err(error),
        };
        outcome_of(result, self.looked.take())
    }
}

/// What a caller hears of `result`, with the picture it made, if any.
fn outcome_of(result: Result<String, ToolError>, picture: Option<Picture>) -> ToolOutcome {
    match result {
        Ok(content) => ToolOutcome {
            content: within_limit(content),
            is_error: false,
            picture,
        },
        Err(error) => ToolOutcome {
            content: within_limit(error.to_string()),
            is_error: true,
            picture: None,
        },
    }
}

/// Whether the tool `name` only waits on another program: it reads and
/// writes nothing of the draft or the window, and may take minutes. A host
/// with a window runs it with [`run_outside`], off the window's thread.
#[must_use]
pub fn is_outside(name: &str) -> bool {
    matches!(name, "sandbox.run" | "mcp.call")
}

/// Run `call`, one that [`is_outside`], as a [`Registry`] holding these
/// parts would.
pub fn run_outside(
    call: &ToolCall,
    settings: &Settings,
    sandbox: &mut impl Sandbox,
    mcp: &mut McpClient<impl McpTransport>,
) -> ToolOutcome {
    let arguments = call.arguments.trim();
    let parsed = match call.name.as_str() {
        "sandbox.run" => Ok(parse_sandbox(arguments)),
        "mcp.call" => parse_mcp(arguments),
        other => Err(ToolError::Unknown(other.to_owned())),
    };
    let result = parsed.and_then(|invocation| match invocation {
        Invocation::SandboxRun { source, input_json } => sandbox
            .run(&source, &input_json)
            .map_err(ToolError::Sandbox),
        Invocation::McpCall {
            server,
            tool,
            arguments,
        } => call_mcp(mcp, settings, &server, &tool, &arguments),
        _ => Err(ToolError::Unknown(call.name.clone())),
    });
    outcome_of(result, None)
}

/// The longest text one tool call answers with. A longer one would fill a
/// model's context by itself.
pub const RESULT_LIMIT: usize = 100_000;

/// `content`, cut to [`RESULT_LIMIT`] with a note saying so.
fn within_limit(content: String) -> String {
    if content.len() <= RESULT_LIMIT {
        return content;
    }
    let mut end = RESULT_LIMIT;
    while !content.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n(cut: {} characters in all; ask for less at a time, such as one track, a shorter \
         stretch, or fewer kinds)",
        &content[..end],
        content.len()
    )
}

fn description(name: &str) -> &'static str {
    match name {
        "draft.query" => {
            "Read the open draft, with its revision. \"project\" lists the tracks; \"track <id>\" \
             its clips as id@start+length; \"segment <id>\" one clip: its track, what it stores \
             beyond a plain clip (position, scale, volume, speed, keys) and the records of its \
             materials, such as a title's words, size and color; \"text_box <id>\" where a \
             title's letters are on the canvas, in pixels: the box their ink fills, its lines' \
             baselines and its whole box; a multi-camera cut also says [angle=id] after its times \
             in a list, and \"segment <id>\" lists its angles (id, name, when each plays on the \
             timeline, how it was lined up) and the angle heard; \"range <start_us> <end_us>\" \
             the clips playing then; \"materials\" the library (media files, texts, effects) and \
             \"material <id>\" one record. \"ops\" lists every request kind draft.apply takes; \
             \"ops add_text set_position\" shows their JSON."
        }
        "draft.apply" => {
            "Session requests as one combo, or a dry run. JSON: {\"expected_revision\":N, \
             \"requests\":[{\"op\":\"move\",...}], \"dry_run\":false, \"request_id\":\"...\"}. \
             There are nearly 200 kinds, from split and add_text to set_freeze, set_matte and \
             set_shape_corners; draft.query \"ops\" lists every one, so read it before you \
             build by hand what one of them does, or say it cannot be done."
        }
        "draft.undo" => {
            "Restore the draft from before the last committed combo. Undo reaches back past \
             closing and opening the project again: its steps are saved with it. Input: the \
             revision draft.query returned, so an edit made since, by anyone, is not undone \
             unseen."
        }
        "draft.redo" => {
            "Reapply the combo that undo removed. Input: the revision draft.query or undo \
             returned."
        }
        "draft.clear_history" => {
            "Forget every undo and redo step, the saved ones too, so what was deleted from the \
             project leaves its folder. It cannot be undone, and the user is asked first: call \
             it only when the user asks. Input: the revision draft.query returned."
        }
        "settings.get" => {
            "The user's settings as JSON, with the generation to send back. An MCP server's \
             args and url are not shown, as they may hold keys: not_shown names the ones that \
             are set, and a settings.set that leaves them out keeps them."
        }
        "settings.set" => {
            "Change the user's app settings (not the project: its canvas and clips are \
             draft.apply): {\"expected_generation\":N, \"changes\":{...}}, the changes merged \
             into the settings settings.get shows (null removes a key; a key settings.get does \
             not show is refused). mcp_servers, skill_folders and shortcuts merge by entry: send \
             only the entries to add or change, each with its name, path or action, and \
             {\"name\":\"x\",\"remove\":true} to take one out. language is the language the \
             app itself is shown in: a tag such as ja, or empty to follow the system (the \
             language heard in a video is speech.language). Turning on the cloud model, the \
             online sandbox, running code on this computer or an MCP server, changing a \
             server's address or the cloud service, adding a program as a local server, adding \
             a skill folder, or raising step_cap asks the user first."
        }
        "player.seek" => {
            "Move the open player to a time in microseconds; a .png export draws that frame."
        }
        "player.play" => "Start the open player.",
        "player.pause" => "Pause the open player.",
        "player.look" => {
            "Look at the project: the frame at a time in microseconds, or at the playhead \
             with no input, comes back as a small picture (480 on its short side, 1024 at \
             most on its long one). Add size=<short side in pixels> for a larger one, such as \
             size=1080, or size=canvas for the canvas's own size, to judge thin type or \
             one-pixel edges; it is never larger than the canvas. It does not move the player. \
             Use it to check what an edit looks like, such as where a title sits or whether an \
             effect shows; one look is one moment, so look at a few times for motion."
        }
        "media.probe" => {
            "The type to import it as, duration, size, and streams (video, audio) reported \
             by the host for one path. A 3D model file (.glb, or .gltf with its files beside \
             it) is type=model: its duration is what to place its clip at, though it can be any \
             length, its size is its shape, and its animations are listed as set_model numbers \
             them, each with its name and length."
        }
        "speech.start" => {
            "Start hearing the speech in a stretch of the timeline, \"<start_us> <duration_us> \
             [model=<id>] [language=<code>]\"; it answers job=<id> for speech.poll. Any edit \
             before the words are read makes the job stale. The models are \
             parakeet-unified-en-0.6b (English) and whisper-large-v3-turbo (about 100 \
             languages); the language is a code such as fr. Left out, they are this hearing's \
             settings: speech.model (Parakeet when empty) and speech.language (empty for the \
             model to tell), changed with settings.set for every hearing after."
        }
        "speech.poll" => {
            "Read a transcription job: pending while it listens (poll again; the answer takes \
             a moment by itself), stale when the draft was edited since it started, or words=, \
             one line a word as \"<start_us> <end_us> <word>\" on the timeline clock. Poll \
             before you edit."
        }
        "voice.start" => {
            "Say words in a voice made on this computer (Kokoro, English), \"[voice=<id>] \
             [speed=<0.5 to 2>] <text>\"; it answers job=<id> for voice.poll. The voices are \
             af_heart (the default), af_bella, af_nicole, af_aoede, af_kore, af_sarah, \
             af_alloy, af_nova, am_fenrir, am_michael and am_puck (American), and bf_emma, \
             bf_isabella, bm_george and bm_fable (British); af and bf are female, am and bm \
             male. Numbers, money, times and dates are read out. Nothing is placed: import the \
             file voice.poll names and place it with draft.apply, one clip per line where a \
             voice-over follows captions."
        }
        "voice.poll" => {
            "Read a text to speech job: pending while it speaks (poll again), or \
             path=<full path of a file in the project> duration_us=<n>, a WAV to import as \
             audio."
        }
        "beats.mark" => {
            "Find the beats of an audio clip, \"<clip id>\", with the on-device Auto beats model \
             and mark them on the clip as one undo step, as the clip menu's Auto beats does; \
             beats already marked stay. It answers the revision after, how many it found and \
             marked, and beats_us=: every beat the clip has, as timeline times in \
             microseconds, to put cuts and effects on. The clip plays at one speed and lasts \
             from a few seconds to a few minutes."
        }
        "cuts.find" => {
            "Find where the shots change inside a video clip, \"<clip id> [split]\": for footage \
             that is already edited, so a clip made from it does not run over into the next \
             shot. Every frame of the part the clip plays is read, so a long clip takes a while. \
             It answers the revision after, found=, cuts_us=, the timeline times to split at, \
             each the first frame of a new shot, and source_us=, the same in the file's own \
             time. A fast pan, a flash that comes back to its shot, a fade and a dissolve are no \
             cuts. With split it also splits the clip at every one, as one undo step, and clips= \
             names the pieces in order; without it nothing changes."
        }
        "audio.normalize" => {
            "Bring clips to one loudness, as Normalize loudness in the Audio panel does: \
             \"<clip id> [<clip id> ...] [lufs=<target>]\". Each clip is measured alone \
             (with its voice and speed, at volume 1, without fades) and stores the gain that \
             brings it to the target, -14 LUFS unless lufs= names one from -40 to -5 (-16 \
             podcasts, -23 broadcast); all as one undo step. The gain plays under the clip's \
             volume; set_normalize with null takes it off. It answers the revision after and \
             each clip's measured lufs= and gain_db=."
        }
        "select.object" => {
            "Cut a clip (video or photo) down to one object, found by MobileSAM from taps and/or a \
             box on one of its frames, so a cut-out follows the object's own outline. JSON: \
             {\"segment_id\":\"<clip id>\", \"at_us\":N, \"taps\":[{\"x\":X, \"y\":Y, \
             \"keep\":true}], \"box\":[x0,y0,x1,y1], \"shrink\":N, \"feather\":N, \
             \"invert\":false, \"follow\":false, \"snap\":true}. Taps and the box are in the clip's own \
             picture as it shows, after its crop or fill and not over the whole file (-1 to 1 \
             across it, y up), as masks are; keep false takes out what is under \
             the tap. A box around the object is the surest prompt, and taps refine it. at_us is \
             the timeline time of the frame (the clip's first frame when left out). shrink pulls \
             the edge in by that many of the media's pixels, leaving the rim of background behind, \
             and feather fades it over that many (0 to 256 each). snap (on unless false) moves \
             the model's coarse edge onto the object's own edge by colour, so no rim of the \
             background comes along. The selection holds that frame's \
             outline over the whole clip, which suits a photo or a still object; for an object \
             that moves in a video, follow true follows the taps through the clip with Remove \
             BG's custom removal instead. A lifted copy is selected on its own id: it shows the \
             same picture, so the cut-out lines up. It answers selected=, the share of the \
             file's frame kept, and found=x0,y0,x1,y1, the box around what was kept in the same \
             units as box: when that is not the object, aim again. On a cropped clip box_on_file= \
             is where your box fell on the whole file. The model (41 MB) downloads on first use."
        }
        "track.start" => {
            "Follow a box on a video clip through it, then make clips follow it. JSON: \
             {\"target\":\"<video clip id>\", \"at_us\":N, \"box\":[x0,y0,x1,y1], \
             \"mode\":\"object\"|\"plane\", \"followers\":[\"<clip id>\"], \
             \"masks\":[\"<clip id>\"]}. The box is two opposite corners in canvas units (0 the \
             middle, 1 half the canvas, y up) on the frame at at_us. Followers are video, sticker \
             or text clips that move with it. Masks are video or sticker clips whose mask moves \
             with it instead (a clip with no mask gets a box), such as a blurred copy that hides \
             a number plate; the target itself may be one. Give followers, masks or both. \
             \"scale\":false keeps the followers' own size as the target grows, and \
             \"distance\":false keeps their gap to it as it is; both are true when left out."
        }
        "track.poll" => {
            "Read a tracking job: pending (poll again), stale when the draft moved, or the revision after \
             the followers were made to follow the path, as one undo step. A clip stops \
             following, and loses the motion the track gave it, with draft.apply \
             {\"op\":\"untrack\",\"segment_id\":\"<clip id>\"}."
        }
        "sync.start" => {
            "Find where clips of one moment (cameras and sound recorders that ran together) \
             start on one clock, by their sound, else their timecode, else the time their file \
             was made. JSON: {\"clips\":[\"<clip id>\", \"<clip id>\"]}, 2 to 64 clips on the \
             timeline, played forwards at normal speed. It changes nothing and returns a job id \
             for sync.poll. For a multi-camera edit, load the multicam skill first."
        }
        "sync.poll" => {
            "Read a sync job: pending (poll again), stale when the draft moved (start again), or \
             one clip= line each with start (microseconds on the shared clock), method \
             (reference, sound, timecode, created or start), confidence 0 to 1, drift_ppm, sure \
             (yes, or guess: check it) and the reason. Then angles=, the \"angles\" to pass as \
             they are in a create_multicam request, with sound= the angle to hear; and moves=, \
             requests to pass as they are to one draft.apply to line the clips up on their \
             tracks instead. Use one of the two. It changes nothing."
        }
        "catalog.search" => {
            "Search the bundled effects, filters, transitions, animations and fonts by a word or \
             two, everyday names too (negative finds Invert); an empty search lists them all. \
             Name the kind to see one alone (\"effect blur\", \"font wide\"). The answer \
             says how many, then one \"<kind> <id> <name>\" a line, the closest first: the id is \
             what add_effect, add_filter, set_transition and set_animation take, and a font's is \
             the face add_text and set_text_font take. A recipe effect's line ends with its \
             controls (id, range, default) for set_effect_control and how long it runs on \
             its own clock (\"runs 3 s, fits\" takes set_effect_fit; \"runs without end\" \
             does not). A control with \"keys: KFTypeEffectControl_<control>\" can be animated: \
             key that name with key_values on the effect clip. An \
             animation's kind is its side: animation-in goes with set_animation kind in, \
             animation-out with out, animation-loop with loop or caption. One ending \
             (text only) moves letters and is refused on a shape, sticker or video clip; one \
             ending (3D only) shows only on a 3D model or another clip in 3D."
        }
        "package.ensure" => {
            "Check that an id from catalog.search (the id alone, such as recipe/shake) is \
             ready to use."
        }
        "export.start" => {
            "Export the project. input: \"new <path>\" for a file that is not there yet, or \
             \"replace <path>\" to overwrite one, which asks the user. A path ending in .png \
             writes the one frame at the player's time (move it with player.seek first); one \
             ending in .mp4 or .mov writes the whole project as H.264 video; no other ending \
             is written. After the path, size=<short side> (480, 720, 1080, 1440, 2160 or \
             4320) sets the picture's size; left out, it is the canvas's own short side when \
             that is one of those, else the next one up, so a 1280x720 canvas writes \
             1280x720. The sound is mastered as the project's set_mastering says (unless \
             set, a limiter holding the true peak under -1 dBTP, so a loud mix is turned down \
             instead of clipped, and no loudness target); ceiling=<dBTP> (-24 to 0) or \
             ceiling=off, and lufs=<target> (-40 to -5) or lufs=off, override it for this \
             export. A target brings the whole mix to that integrated loudness with one gain, \
             the limiter after it, landing within a few tenths of an LU (online video plays \
             near lufs=-14). It answers job=<id>, with \"finished\" when \
             the file is already written; otherwise export.poll says when. input \"loudness\" \
             writes nothing: it measures the whole project's mix as it sums and as the export \
             masters it (with the same lufs= and ceiling=), and answers each one's integrated \
             loudness (LUFS, EBU R128), loudness range, momentary and short-term maxima, true \
             and sample peaks, how many samples pass full scale, and the gain the target took."
        }
        "export.poll" => {
            "What became of an export: pending while it is still writing (poll again), \
             finished with the file it wrote, or why it failed."
        }
        "sandbox.run" => {
            "Run a Rhai script on the machine and return its last value as JSON. \
            The script sees `input`, has no files or network, and cannot edit the project: \
            apply what it computes with draft.apply."
        }
        "skill.load" => {
            "Return the one skill whose description matches the ask; \"list\" names every skill, \
             the bundled ones and the user's own."
        }
        "mcp.call" => {
            "Call a tool on an MCP server the user enabled: {\"server\":\"<name>\", \
             \"tool\":\"<tool>\", \"arguments\":{...}}. The tool tools/list lists that \
             server's tools and their arguments."
        }
        _ => "",
    }
}

/// Settings keys the model does not see: recent projects name the user's
/// folders and say nothing about how Cutlass behaves, and neither does
/// where a damaged settings file was moved to.
const HIDDEN_SETTINGS: &[&str] = &["recent_projects", "set_aside"];

/// What `settings.get` leaves out of each MCP server: the arguments a
/// program is started with and a remote server's address. A key is often
/// written into either, and what this tool answers goes to the model, a
/// cloud one included, and to any MCP client.
const HIDDEN_SERVER_FIELDS: &[&str] = &["args", "url"];

fn show_settings(tool: &SettingsTool) -> String {
    let view = tool.get();
    let mut settings = serde_json::to_value(&view.settings).unwrap_or_default();
    let mut not_shown = Vec::new();
    if let Some(map) = settings.as_object_mut() {
        for key in HIDDEN_SETTINGS {
            map.remove(*key);
        }
        let servers = map
            .get_mut("mcp_servers")
            .and_then(serde_json::Value::as_array_mut);
        for server in servers.into_iter().flatten() {
            let Some(server) = server.as_object_mut() else {
                continue;
            };
            let name = server
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            for field in HIDDEN_SERVER_FIELDS {
                let set = server.remove(*field).is_some_and(|value| match value {
                    serde_json::Value::String(text) => !text.trim().is_empty(),
                    serde_json::Value::Array(items) => !items.is_empty(),
                    serde_json::Value::Null => false,
                    _ => true,
                });
                if set {
                    not_shown.push(format!("mcp_servers.{name}.{field}"));
                }
            }
        }
    }
    let mut shown = serde_json::json!({ "generation": view.generation, "settings": settings });
    // The caller learns which are set without their values: a change that
    // leaves them out keeps them, as the lists merge by entry.
    if !not_shown.is_empty() {
        shown["not_shown"] = serde_json::json!(not_shown);
    }
    shown.to_string()
}

/// `settings.set` as JSON: the generation read and a merge patch
/// (RFC 7386) over the settings as `settings.get` shows them.
fn parse_settings_set(current: &Settings, arguments: &str) -> Result<Invocation, ToolError> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Set {
        expected_generation: u64,
        changes: serde_json::Value,
    }
    let set: Set = serde_json::from_str(arguments).map_err(|error| {
        ToolError::BadArguments(format!(
            "settings.set takes {{\"expected_generation\":N,\"changes\":{{...}}}}: {error}"
        ))
    })?;
    if !set.changes.is_object() {
        return Err(ToolError::BadArguments(
            "settings.set changes must be a JSON object".to_owned(),
        ));
    }
    if let Some(key) = HIDDEN_SETTINGS
        .iter()
        .find(|key| set.changes.get(**key).is_some())
    {
        return Err(ToolError::BadArguments(format!(
            "{key} is not changed through settings.set"
        )));
    }
    let mut value = serde_json::to_value(current)
        .map_err(|error| ToolError::BadArguments(error.to_string()))?;
    merge_settings(&mut value, &set.changes)?;
    let mut settings: Settings = serde_json::from_value(value).map_err(|error| {
        ToolError::BadArguments(format!("those settings do not read back: {error}"))
    })?;
    if let Some(key) = unknown_setting(current, &settings) {
        return Err(ToolError::BadArguments(format!(
            "there is no setting {key}; settings.get shows the settings there are, and the \
             project itself (its canvas, frame rate, clips) is changed with draft.apply"
        )));
    }
    if !STEP_CAP.contains(&settings.step_cap) {
        return Err(ToolError::BadArguments(format!(
            "step_cap is {} to {}, not {}",
            STEP_CAP.start(),
            STEP_CAP.end(),
            settings.step_cap
        )));
    }
    // One the file already holds, perhaps from a newer version, may stay.
    if settings.language != current.language {
        settings.language = app_language(&settings.language)?;
    }
    Ok(Invocation::SettingsSet {
        expected: set.expected_generation,
        settings: Box::new(settings),
    })
}

/// `tag` as the app writes it, or empty to follow the system. A tag the app
/// has no language for is refused with the ones it has.
fn app_language(tag: &str) -> Result<String, ToolError> {
    if tag.is_empty() {
        return Ok(String::new());
    }
    let languages = cutlass_i18n::languages();
    if let Some(known) = languages
        .iter()
        .find(|language| language.tag().eq_ignore_ascii_case(tag))
    {
        return Ok(known.tag().to_owned());
    }
    let known: Vec<String> = languages
        .iter()
        .map(|language| format!("{} ({})", language.tag(), language.name()))
        .collect();
    Err(ToolError::BadArguments(format!(
        "language {tag:?} is not one the app has; it is empty to follow the system, or one of {}",
        known.join(", ")
    )))
}

/// The rounds a turn may be given, as the Settings window offers them.
const STEP_CAP: std::ops::RangeInclusive<u32> = 1..=1000;

/// The lists `settings.set` merges entry by entry, and the field that
/// names an entry. Sending one server adds or changes that one and leaves
/// the user's others; `{"name":"x","remove":true}` takes one out.
const KEYED_LISTS: &[(&str, &str)] = &[
    ("mcp_servers", "name"),
    ("skill_folders", "path"),
    ("shortcuts", "action"),
];

/// [`merge_patch`] over the settings, with [`KEYED_LISTS`] merged by entry.
fn merge_settings(
    target: &mut serde_json::Value,
    changes: &serde_json::Value,
) -> Result<(), ToolError> {
    let mut rest = changes.clone();
    for (list, key) in KEYED_LISTS {
        let Some(entries) = rest.as_object_mut().and_then(|map| map.remove(*list)) else {
            continue;
        };
        let serde_json::Value::Array(entries) = entries else {
            return Err(ToolError::BadArguments(format!(
                "{list} is a list of entries, each with its {key}"
            )));
        };
        let Some(stored) = target
            .as_object_mut()
            .map(|map| {
                map.entry((*list).to_owned())
                    .or_insert_with(|| serde_json::Value::Array(Vec::new()))
            })
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };
        for mut entry in entries {
            let name = entry
                .get(*key)
                .cloned()
                .filter(|name| name.as_str().is_some_and(|name| !name.trim().is_empty()));
            let Some(name) = name else {
                return Err(ToolError::BadArguments(format!(
                    "each entry of {list} needs its {key}"
                )));
            };
            let remove = entry
                .as_object_mut()
                .and_then(|map| map.remove("remove"))
                .is_some_and(|remove| remove == serde_json::Value::Bool(true));
            let at = stored
                .iter()
                .position(|known| known.get(*key) == Some(&name));
            match (at, remove) {
                (Some(at), true) => {
                    stored.remove(at);
                }
                (None, true) => {
                    return Err(ToolError::BadArguments(format!(
                        "{list} has no entry {name} to remove"
                    )));
                }
                (Some(at), false) => merge_patch(&mut stored[at], &entry),
                (None, false) => stored.push(entry),
            }
        }
    }
    merge_patch(target, &rest);
    Ok(())
}

/// A key `next` holds that `current` does not and that no setting is
/// named: one the caller made up, which the file would keep and nothing
/// would read.
fn unknown_setting(current: &Settings, next: &Settings) -> Option<String> {
    type Rest = serde_json::Map<String, serde_json::Value>;
    fn added(at: &str, now: &Rest, then: Option<&Rest>) -> Option<String> {
        now.keys()
            .find(|key| then.is_none_or(|then| !then.contains_key(*key)))
            .map(|key| format!("{at}{key}"))
    }
    added("", &next.rest, Some(&current.rest))
        .or_else(|| {
            added(
                "playback.",
                &next.playback.rest,
                Some(&current.playback.rest),
            )
        })
        .or_else(|| {
            added(
                "hardware.",
                &next.hardware.rest,
                Some(&current.hardware.rest),
            )
        })
        .or_else(|| added("import.", &next.import.rest, Some(&current.import.rest)))
        .or_else(|| added("confirm.", &next.confirm.rest, Some(&current.confirm.rest)))
        .or_else(|| added("model.", &next.model.rest, Some(&current.model.rest)))
        .or_else(|| added("sandbox.", &next.sandbox.rest, Some(&current.sandbox.rest)))
        .or_else(|| added("updates.", &next.updates.rest, Some(&current.updates.rest)))
        .or_else(|| {
            next.mcp_servers.iter().find_map(|server| {
                let known = current
                    .mcp_servers
                    .iter()
                    .find(|known| known.name == server.name);
                added("mcp_servers.", &server.rest, known.map(|known| &known.rest))
            })
        })
        .or_else(|| {
            next.skill_folders.iter().find_map(|folder| {
                let known = current
                    .skill_folders
                    .iter()
                    .find(|known| known.path == folder.path);
                added(
                    "skill_folders.",
                    &folder.rest,
                    known.map(|known| &known.rest),
                )
            })
        })
        .or_else(|| {
            next.shortcuts.iter().find_map(|shortcut| {
                let known = current
                    .shortcuts
                    .iter()
                    .find(|known| known.action == shortcut.action);
                added("shortcuts.", &shortcut.rest, known.map(|known| &known.rest))
            })
        })
        .or_else(|| {
            next.panels.iter().find_map(|panel| {
                let known = current.panels.iter().find(|known| known.id == panel.id);
                added("panels.", &panel.rest, known.map(|known| &known.rest))
            })
        })
}

/// RFC 7386: objects merge key by key, `null` removes a key, anything else
/// replaces.
fn merge_patch(target: &mut serde_json::Value, patch: &serde_json::Value) {
    let serde_json::Value::Object(changes) = patch else {
        *target = patch.clone();
        return;
    };
    if !target.is_object() {
        *target = serde_json::Value::Object(serde_json::Map::new());
    }
    let Some(map) = target.as_object_mut() else {
        return;
    };
    for (key, change) in changes {
        if change.is_null() {
            map.remove(key);
        } else {
            merge_patch(
                map.entry(key.clone()).or_insert(serde_json::Value::Null),
                change,
            );
        }
    }
}

fn set_settings(
    settings_tool: &mut SettingsTool,
    approver: &mut dyn Approver,
    expected: u64,
    next: Settings,
) -> Result<String, ToolError> {
    if expected != settings_tool.generation() {
        let actual = settings_tool.generation();
        return Err(ToolError::Settings(SettingsToolError::GenerationMismatch {
            expected,
            actual,
        }));
    }
    let actions = assistant_approvals(settings_tool.settings(), &next);
    for action in actions {
        authorize(approver, action, MODEL_SAYS_APPROVED).map_err(ToolError::Approval)?;
    }
    let generation = settings_tool
        .set(expected, next)
        .map_err(ToolError::Settings)?;
    Ok(format!("generation={generation}"))
}

/// The approvals a change from `current` to `next` needs: turning on the
/// cloud model or the online sandbox, enabling a remote server, or adding a
/// skill folder. The host asks for each before the change is written,
/// whoever made it.
#[must_use]
pub fn pending_approvals(current: &Settings, next: &Settings) -> Vec<ApprovalAction> {
    let mut actions = Vec::new();
    if !current.model.cloud && next.model.cloud {
        actions.push(ApprovalAction::EnableCloudModel);
    }
    if !current.sandbox.online && next.sandbox.online {
        actions.push(ApprovalAction::EnableOnlineSandbox);
    }
    for server in &next.mcp_servers {
        if server.kind == McpServer::REMOTE
            && server.enabled
            && !already_enabled_remote(current, &server.name)
        {
            actions.push(ApprovalAction::EnableRemoteMcp {
                server: server.name.clone(),
                url: server.url.clone(),
            });
        }
    }
    for folder in &next.skill_folders {
        if !folder.path.is_empty()
            && !current
                .skill_folders
                .iter()
                .any(|known| known.path == folder.path)
        {
            actions.push(ApprovalAction::AddExternalSkill {
                path: folder.path.clone(),
            });
        }
    }
    actions
}

/// The approvals a change the assistant (or another MCP client) asks for
/// needs: [`pending_approvals`], and eight more that the user's own
/// Settings window does without, since there the user typed them. A new
/// program to run as a local server, a local server or the local sandbox
/// the user has off turned on, a new address for a remote server that is
/// on, a new service for the cloud model's requests and key, another
/// cloud model for that key to pay for, more rounds for a turn than the
/// user set, and update checks turned off.
#[must_use]
pub fn assistant_approvals(current: &Settings, next: &Settings) -> Vec<ApprovalAction> {
    let mut actions = pending_approvals(current, next);
    for server in &next.mcp_servers {
        if server.kind == McpServer::REMOTE {
            let moved = server.enabled
                && current.mcp_servers.iter().any(|known| {
                    known.name == server.name
                        && known.kind == McpServer::REMOTE
                        && known.enabled
                        && known.url != server.url
                });
            if moved {
                actions.push(ApprovalAction::MoveRemoteMcp {
                    server: server.name.clone(),
                    url: server.url.clone(),
                });
            }
            continue;
        }
        // Any other kind is started as a program.
        if server.command.trim().is_empty() {
            continue;
        }
        let mut same = current
            .mcp_servers
            .iter()
            .filter(|known| {
                known.kind != McpServer::REMOTE
                    && known.command == server.command
                    && known.args == server.args
            })
            .peekable();
        let known = same.peek().is_some();
        // The switch is all that keeps a server the user named from
        // running, so one they have off is theirs to turn on.
        if known && (!server.enabled || same.any(|known| known.enabled)) {
            continue;
        }
        let mut command = server.command.clone();
        for arg in &server.args {
            command.push(' ');
            command.push_str(arg);
        }
        let server = server.name.clone();
        actions.push(if known {
            ApprovalAction::EnableLocalMcp { server, command }
        } else {
            ApprovalAction::RunLocalMcp { server, command }
        });
    }
    if next.sandbox.local && !current.sandbox.local {
        actions.push(ApprovalAction::EnableLocalSandbox);
    }
    // The user sets how long a turn may run; a turn does not give itself
    // more. Fewer rounds, or the same, is no one's loss.
    if next.step_cap > current.step_cap {
        actions.push(ApprovalAction::RaiseStepCap {
            from: current.step_cap,
            to: next.step_cap,
        });
    }
    let (now, then) = (&next.model, &current.model);
    if now.cloud_provider != then.cloud_provider || now.cloud_url != then.cloud_url {
        let address = if now.cloud_provider == cutlass_settings::ModelChoice::OPENAI {
            if now.cloud_url.trim().is_empty() {
                cutlass_settings::OPENAI_CHAT_URL.to_owned()
            } else {
                now.cloud_url.trim().to_owned()
            }
        } else {
            crate::anthropic::ANTHROPIC_URL.to_owned()
        };
        actions.push(ApprovalAction::ChangeCloudAddress { address });
    }
    // Asked with the cloud off too: the question that turns it on does not
    // name the model. With no name the cloud model does not run.
    let name = now.cloud_name.trim();
    if !name.is_empty() && name != then.cloud_name.trim() {
        actions.push(ApprovalAction::ChangeCloudModel {
            name: name.to_owned(),
        });
    }
    if current.updates.check && !next.updates.check {
        actions.push(ApprovalAction::StopUpdateChecks);
    }
    actions
}

fn already_enabled_remote(settings: &Settings, name: &str) -> bool {
    settings
        .mcp_servers
        .iter()
        .any(|server| server.name == name && server.kind == McpServer::REMOTE && server.enabled)
}

/// Where the last clip on the timeline ends, in microseconds.
fn timeline_end(draft: &Draft) -> i64 {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .map(|segment| {
            segment
                .target
                .start
                .0
                .saturating_add(segment.target.duration.0)
        })
        .max()
        .unwrap_or_default()
}

/// How much longer than the file an import may say its media is: a frame
/// or two of rounding.
const IMPORT_SLACK_US: i64 = 100_000;

/// How long one `draft.apply` may look for faces.
const FACES_WITHIN: std::time::Duration = std::time::Duration::from_secs(20);

fn asks_for_faces(request: &Request) -> bool {
    matches!(
        request,
        Request::SetFit {
            fit: cutlass_session::CanvasFit::Fill,
            focus: Some(cutlass_session::FitFocus::Found(
                cutlass_session::FocusOn::Faces
            )),
            ..
        }
    )
}

/// Refuse an import whose file the host cannot read, or that says a movie
/// or a sound is longer than its file, before the combo runs: the session
/// stores what it is given, and a clip of media that is not there fails
/// only later, at the first frame. An import with no path is a material
/// the caller builds by hand and is left alone. A material linked to a
/// file again, and a reversed copy named for a clip, are files the same
/// way and are checked the same way.
///
/// What an import leaves out (0 or empty) is taken from the file as the
/// probe reads it: the type, width, height and duration, and with the
/// duration left out whether it has sound. A caller that read a file's
/// length with another tool gave the container's, which can run past the
/// picture's, and was refused for it.
///
/// A 3D model that is not one `.glb` file is put in the project as one, and
/// the request names that file; `wrote` gets the ones written for it. The
/// answer is every such file and what it holds.
fn check_imports(
    media: &mut impl Media,
    requests: &mut [Request],
    dry_run: bool,
    wrote: &mut Vec<String>,
) -> Result<Vec<Packed>, ToolError> {
    let mut packed = Vec::new();
    for (index, request) in requests.iter_mut().enumerate() {
        match request {
            Request::Import { medium } => match medium {
                cutlass_session::ImportedMedium::Video(video) => {
                    if video.path.trim().is_empty() {
                        continue;
                    }
                    let stated = (video.duration.0 != 0).then_some(video.duration.0);
                    let info = check_file(media, index, "import", &video.path, stated)?;
                    if info.kind == cutlass_model::MaterialVideo::MODEL {
                        let kept = whole_model(media, (index, "import"), &video.path, dry_run)?;
                        name_packed(kept, &info, &mut video.path, &mut packed, wrote);
                        // Its size is what its clip is fitted by, which only
                        // the file says.
                        video.kind.clone_from(&info.kind);
                        (video.width, video.height) = (info.width, info.height);
                        video.has_audio = false;
                    }
                    if video.kind.is_empty() && !info.kind.is_empty() {
                        video.kind.clone_from(&info.kind);
                    }
                    if video.width == 0 {
                        video.width = info.width;
                    }
                    if video.height == 0 {
                        video.height = info.height;
                    }
                    if stated.is_none() && info.duration_us > 0 {
                        video.duration = Micros(info.duration_us);
                        video.has_audio |= info.streams.iter().any(|stream| stream == "audio");
                    }
                    // A file with no sound has none, whatever was said of it.
                    let streams = |kind: &str| info.streams.iter().any(|stream| stream == kind);
                    if streams("video") && !streams("audio") {
                        video.note_sound(false);
                    }
                }
                cutlass_session::ImportedMedium::Audio(audio) => {
                    if audio.path.trim().is_empty() {
                        continue;
                    }
                    let stated = (audio.duration.0 != 0).then_some(audio.duration.0);
                    let info = check_file(media, index, "import", &audio.path, stated)?;
                    no_model(&info, index, "import")?;
                    if audio.kind.is_empty() && !info.kind.is_empty() {
                        audio.kind.clone_from(&info.kind);
                    }
                    if stated.is_none() && info.duration_us > 0 {
                        audio.duration = Micros(info.duration_us);
                    }
                }
                // A template brings a whole draft with files of its own;
                // only the app places one.
                cutlass_session::ImportedMedium::Template(_) => {
                    return Err(ToolError::BadArguments(format!(
                        "request {index} import: a template is placed from the Templates \
                         shelf, not imported"
                    )));
                }
            },
            // A material pointed at a file is played from it as an import
            // is, so the file is held to the same.
            Request::LinkMedia {
                path,
                duration,
                width,
                height,
                ..
            } => {
                let info = check_file(media, index, "link_media", path, Some(duration.0))?;
                if info.kind == cutlass_model::MaterialVideo::MODEL {
                    let kept = whole_model(media, (index, "link_media"), path, dry_run)?;
                    name_packed(kept, &info, path, &mut packed, wrote);
                    (*width, *height) = (info.width, info.height);
                }
            }
            // A reversed copy is a file to play; no path plays the clip's
            // own file backwards.
            Request::SetReverse { path, .. } if !path.trim().is_empty() => {
                let info = check_file(media, index, "set_reverse", path, None)?;
                no_model(&info, index, "set_reverse")?;
            }
            _ => {}
        }
    }
    Ok(packed)
}

/// A 3D model named in a call that is one GLB file of the project, or would
/// be were the call not a dry run.
struct Packed {
    /// The file it was made from.
    source: String,
    /// The path the project stores for it.
    path: String,
    info: MediaInfo,
}

/// Have a 3D model at `path` that is not one GLB file under that name put in
/// the project as one, for request `index` of kind `what`, and say where: a
/// project knows a model by its name, and a `.gltf` has files beside it.
/// `None` for one that can be played where it is.
fn whole_model(
    media: &mut impl Media,
    (index, what): (usize, &str),
    path: &str,
    dry_run: bool,
) -> Result<Option<KeptModel>, ToolError> {
    if Path::new(path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
    {
        return Ok(None);
    }
    media
        .keep_model(path, dry_run)
        .map(Some)
        .map_err(|error| ToolError::BadArguments(format!("request {index} {what}: {error}")))
}

/// Name the file `kept` in the request that asked for it by `path`, and note
/// that it holds what `info` says.
fn name_packed(
    kept: Option<KeptModel>,
    info: &MediaInfo,
    path: &mut String,
    packed: &mut Vec<Packed>,
    wrote: &mut Vec<String>,
) {
    let Some(mut kept) = kept else {
        return;
    };
    // A dry run writes nothing, so two files of one name are both given the
    // same free one. The call itself would keep them apart.
    let free = kept.path.clone();
    let mut number = 2;
    while packed
        .iter()
        .any(|other| other.path == kept.path && other.source != *path)
    {
        kept.path = format!("{}-{number}.glb", free.trim_end_matches(".glb"));
        number += 1;
    }
    if kept.new {
        wrote.push(kept.path.clone());
    }
    packed.push(Packed {
        source: std::mem::replace(path, kept.path.clone()),
        path: kept.path,
        info: info.clone(),
    });
}

/// Refuse a `set_model` that names an animation its file does not have, and
/// say which it has: the clip would play the first in its place, and nothing
/// would say so. The file is the one the clip plays once the requests before
/// it are made, and one of the `packed` is not looked for on the disk, where
/// a dry run has not put it. A clip that is not there, or whose file is not,
/// is left to the session and to the picture.
fn check_motions(
    media: &mut impl Media,
    session: &cutlass_session::Session,
    requests: &[Request],
    packed: &[Packed],
) -> Result<(), ToolError> {
    let mut trial = None;
    let mut applied = 0;
    for (index, request) in requests.iter().enumerate() {
        let Request::SetModel {
            segment_id,
            animation: Some(animation),
            ..
        } = request
        else {
            continue;
        };
        let Some(cutlass_model::ModelAnimation::Number(number)) =
            cutlass_model::ModelAnimation::from_value(animation)
        else {
            continue;
        };
        let trial = trial.get_or_insert_with(|| session.clone());
        if trial
            .apply(trial.revision(), &requests[applied..index])
            .is_err()
        {
            // The session says which request it was, and why.
            return Ok(());
        }
        applied = index;
        let Some(path) = model_file(trial.draft(), segment_id) else {
            continue;
        };
        let known = packed.iter().find(|model| model.path == path);
        let animations = match known {
            Some(model) => model.info.animations.clone(),
            None => match media.animations(path) {
                Ok(animations) => animations,
                Err(_) => continue,
            },
        };
        if (number as usize) < animations.len() {
            continue;
        }
        let name = Path::new(path)
            .file_name()
            .map_or(path.into(), std::ffi::OsStr::to_string_lossy);
        let has = if animations.is_empty() {
            "it has none, so leave animation out".to_owned()
        } else {
            format!("it has {}", format_animations(&animations))
        };
        return Err(ToolError::BadArguments(format!(
            "request {index} set_model: {name} has no animation {number}; {has}"
        )));
    }
    Ok(())
}

/// The file of the 3D model the clip `id` shows in `draft`.
fn model_file<'a>(draft: &'a Draft, id: &SegmentId) -> Option<&'a str> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == *id)?;
    let mut videos = draft.materials.videos.iter();
    let video = videos.find(|video| video.id == segment.material_id)?;
    video.is_model().then_some(video.path.as_str())
}

/// The most animations of one file a caller is told of.
const MOST_ANIMATIONS: usize = 40;
/// The most letters of an animation's name a caller is told.
const NAME_LETTERS: usize = 60;

/// `3 animations: 0 "Survey" 3416667, 1 "Walk" 708333, 2 "Run" 1158333`, each
/// with its length in microseconds. The names are a stranger's words, so they
/// are held short and to one line.
fn format_animations(animations: &[(String, i64)]) -> String {
    let count = animations.len();
    let listed: Vec<String> = animations
        .iter()
        .take(MOST_ANIMATIONS)
        .enumerate()
        .map(|(number, (name, duration))| {
            let name: String = name.chars().take(NAME_LETTERS).collect();
            format!("{number} {name:?} {duration}")
        })
        .collect();
    let more = match count.saturating_sub(MOST_ANIMATIONS) {
        0 => String::new(),
        more => format!(", and {more} more"),
    };
    let ending = if count == 1 { "" } else { "s" };
    format!("{count} animation{ending}: {}{more}", listed.join(", "))
}

/// Refuse a 3D model where request `index`, of kind `what`, takes sound or
/// footage.
fn no_model(info: &MediaInfo, index: usize, what: &str) -> Result<(), ToolError> {
    if info.kind == cutlass_model::MaterialVideo::MODEL {
        return Err(ToolError::BadArguments(format!(
            "request {index} {what}: the file is a 3D model, which has no sound or footage"
        )));
    }
    Ok(())
}

/// Refuse request `index`, of kind `what`, when the file at `path` is not
/// given from the root, cannot be read, or is a movie or a sound shorter
/// than the `duration` the request says it has. What the probe read
/// otherwise.
fn check_file(
    media: &mut impl Media,
    index: usize,
    what: &str,
    path: &str,
    duration: Option<i64>,
) -> Result<MediaInfo, ToolError> {
    full_path(path, &format!("request {index} {what}"))?;
    let info = media.probe(path).map_err(|error| {
        ToolError::BadArguments(format!(
            "request {index} {what}: the file cannot be read ({error}); give its full \
             path, and media.probe it for its type, duration and size"
        ))
    })?;
    let timed = matches!(info.kind.as_str(), "video" | "music");
    if let Some(duration) = duration
        && timed
        && info.duration_us > 0
        && duration > info.duration_us + IMPORT_SLACK_US
    {
        return Err(ToolError::BadArguments(format!(
            "request {index} {what}: the file is {} long, not {duration}; media.probe \
             gives its duration, or leave duration out to take the file's",
            info.duration_us
        )));
    }
    Ok(info)
}

/// Refuse a path that is not given from the root. A relative one would be
/// read against whatever folder the host happens to run in, which is not
/// the project's, and a draft that kept it would lose the file when it is
/// opened anywhere else.
fn full_path(path: &str, what: &str) -> Result<(), ToolError> {
    if Path::new(path).is_absolute() {
        Ok(())
    } else {
        Err(ToolError::BadArguments(format!(
            "{what}: {path} is not a full path; give the file's path from the root, such as \
             /Users/me/Movies/clip.mp4"
        )))
    }
}

fn host_unit(result: Result<(), String>) -> Result<String, ToolError> {
    result.map(|()| "ok".to_owned()).map_err(ToolError::Host)
}

fn format_probe(info: &MediaInfo) -> String {
    let kind = if info.kind.is_empty() {
        String::new()
    } else {
        format!("type={} ", info.kind)
    };
    let mut said = format!(
        "{kind}duration={} width={} height={}",
        info.duration_us, info.width, info.height
    );
    // A 3D model has animations where a movie has streams.
    if info.kind == cutlass_model::MaterialVideo::MODEL {
        if info.animations.is_empty() {
            said.push_str(" no animations");
        } else {
            said.push(' ');
            said.push_str(&format_animations(&info.animations));
        }
    } else {
        said.push_str(" streams=");
        said.push_str(&info.streams.join(","));
    }
    said
}

fn start_speech(
    draft: &DraftTools,
    speech: &mut impl Speech,
    jobs: &mut BTreeMap<String, SpeechJob>,
    ask: &HearAsk,
) -> Result<String, ToolError> {
    let id = speech.start(ask).map_err(ToolError::Host)?;
    let job = SpeechJob {
        id,
        revision: draft.session().revision(),
    };
    let text = format!("job={} revision={}", job.id, job.revision);
    jobs.insert(job.id.clone(), job);
    Ok(text)
}

fn poll_speech(
    draft: &DraftTools,
    speech: &mut impl Speech,
    jobs: &BTreeMap<String, SpeechJob>,
    job_id: &str,
) -> Result<String, ToolError> {
    let Some(job) = jobs.get(job_id) else {
        return Err(ToolError::SpeechUnknown {
            job_id: job_id.to_owned(),
        });
    };
    let stored = job.revision;
    let polled = speech.poll(job_id);
    if draft.session().revision() != stored {
        return Ok(format_poll(SpeechPoll::Stale));
    }
    Ok(format_poll(match polled.map_err(ToolError::Host)? {
        Some(words) => SpeechPoll::Ready { words },
        None => SpeechPoll::Pending,
    }))
}

fn format_poll(poll: SpeechPoll) -> String {
    match poll {
        SpeechPoll::Pending => "pending".to_owned(),
        SpeechPoll::Ready { words } => format!("words={words}"),
        SpeechPoll::Stale => "stale".to_owned(),
    }
}

fn start_export(
    export: &mut impl Export,
    approver: &mut dyn Approver,
    ask: &ExportAsk,
    replace: bool,
) -> Result<String, ToolError> {
    if replace {
        let started = authorize_then(
            approver,
            ApprovalAction::ExportReplace {
                path: ask.path.clone(),
            },
            MODEL_SAYS_APPROVED,
            || export.start(ask),
        )
        .map_err(ToolError::Approval)?;
        return started.map_err(ToolError::Host);
    }
    export.start(ask).map_err(ToolError::Host)
}

fn add_skill(
    skills: &mut SkillLibrary,
    approver: &mut dyn Approver,
    path: &Path,
) -> Result<(), ToolError> {
    skills
        .add_outside(path, approver, MODEL_SAYS_APPROVED)
        .map_err(ToolError::Skill)
}

fn call_mcp(
    mcp: &mut McpClient<impl McpTransport>,
    settings: &Settings,
    server: &str,
    tool: &str,
    arguments: &str,
) -> Result<String, ToolError> {
    mcp.call(settings, server, tool, arguments)
        .map_err(ToolError::Mcp)
}

fn format_skill(skill: &Skill) -> String {
    format!(
        "title={}\ndescription={}\ntools={}\n{}",
        skill.title,
        skill.description,
        skill.allowed_tools.join(", "),
        skill.body
    )
}

fn parse_query(arguments: &str) -> Result<Invocation, ToolError> {
    if arguments == "ops" {
        return Ok(Invocation::DraftOps { names: Vec::new() });
    }
    if let Some(rest) = headed(arguments, "ops") {
        return Ok(Invocation::DraftOps {
            names: rest
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect(),
        });
    }
    if arguments == "project" {
        return Ok(Invocation::DraftQuery(DraftQuery::Project));
    }
    if arguments == "full" {
        return Ok(Invocation::DraftQuery(DraftQuery::Full));
    }
    if arguments == "materials" {
        return Ok(Invocation::DraftQuery(DraftQuery::Materials));
    }
    if let Some(id) = headed(arguments, "material") {
        return Ok(Invocation::DraftQuery(DraftQuery::Material {
            material_id: MaterialId::new(unquoted(id)),
        }));
    }
    if let Some(id) = headed(arguments, "track") {
        // Quotes come off, as for a segment; an older project's main track
        // has no id, and `""` names it.
        return Ok(Invocation::DraftQuery(DraftQuery::Track {
            track_id: TrackId::new(unquoted(id)),
        }));
    }
    if let Some(id) = headed(arguments, "segment") {
        return Ok(Invocation::DraftQuery(DraftQuery::Segment {
            segment_id: SegmentId::new(unquoted(id)),
        }));
    }
    if let Some(rest) = headed(arguments, "text_box") {
        // A number after the id is a time; an id alone may be one itself.
        let timed = rest
            .rsplit_once(char::is_whitespace)
            .and_then(|(id, time)| {
                let time = time.parse().ok()?;
                Some((id, Micros(time)))
            });
        let (id, time) = timed.map_or((rest, None), |(id, time)| (id, Some(time)));
        return Ok(Invocation::DraftQuery(DraftQuery::TextBox {
            segment_id: SegmentId::new(unquoted(id)),
            time,
        }));
    }
    if let Some(rest) = headed(arguments, "range") {
        let (start, end) = two_i64(rest, "draft.query")?;
        return Ok(Invocation::DraftQuery(DraftQuery::Range {
            start: Micros(start),
            end: Micros(end),
        }));
    }
    Err(bad("draft.query"))
}

/// `draft.apply` as JSON. The revision is required, so a combo built on an
/// old read is refused rather than applied over newer edits. A request that
/// does not read is named by its place in the list and its kind, so the
/// caller knows which one to mend.
fn parse_apply(arguments: &str) -> Result<Invocation, ToolError> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Apply {
        expected_revision: u64,
        requests: Vec<serde_json::Value>,
        #[serde(default)]
        dry_run: bool,
        #[serde(default)]
        request_id: Option<String>,
    }
    let apply: Apply = serde_json::from_str(arguments).map_err(|error| {
        ToolError::BadArguments(format!(
            "bad arguments for draft.apply, which takes \
             {{\"expected_revision\":N,\"requests\":[{{\"op\":...}}]}}: {error}"
        ))
    })?;
    if apply.requests.is_empty() {
        return Err(ToolError::BadArguments(
            "draft.apply needs at least one request in requests".to_owned(),
        ));
    }
    // Every request that does not read is named, not only the first: a
    // caller that mends one at a time sends a long combo again for each.
    let mut requests = Vec::with_capacity(apply.requests.len());
    let mut unread = Vec::new();
    for (index, value) in apply.requests.into_iter().enumerate() {
        match read_request(index, value) {
            Ok(request) => requests.push(request),
            Err(error) => unread.push(error),
        }
    }
    if !unread.is_empty() {
        let count = unread.len();
        let mut said: Vec<String> = unread.iter().take(UNREAD_NAMED).cloned().collect();
        if count > UNREAD_NAMED {
            said.push(format!("and {} more", count - UNREAD_NAMED));
        }
        let head = if count == 1 {
            String::new()
        } else {
            format!("{count} requests do not read, so none was applied:\n")
        };
        return Err(ToolError::BadArguments(format!(
            "{head}{}",
            said.join("\n")
        )));
    }
    Ok(Invocation::DraftApply(ApplyInput {
        request_id: apply.request_id.filter(|id| !id.is_empty()),
        expected_revision: apply.expected_revision,
        requests,
        mode: if apply.dry_run {
            ApplyMode::DryRun
        } else {
            ApplyMode::Commit
        },
    }))
}

/// The most requests that do not read a combo's answer names in full.
const UNREAD_NAMED: usize = 12;

/// One request of a combo, or which one does not read and why. A request
/// of a known kind is answered with that kind's own JSON, so the caller
/// can mend it without a look-up.
fn read_request(index: usize, value: serde_json::Value) -> Result<Request, String> {
    let Some(op) = value
        .get("op")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
    else {
        return Err(format!(
            "request {index} has no \"op\"; each request names its kind, such as \
             {{\"op\":\"move\",...}}, and draft.query \"ops\" lists the kinds"
        ));
    };
    let Some(example) = crate::ops::example_of(&op) else {
        return Err(format!(
            "request {index}: {}",
            crate::ops::no_kind(&op, &op.to_ascii_lowercase().replace('-', "_"))
        ));
    };
    let request: Request = serde_json::from_value(value.clone()).map_err(|error| {
        format!(
            "request {index} {op}: {error}. It is written {example} \
             (draft.query \"ops {op}\" says what each field does)"
        )
    })?;
    // A field the kind does not have is read as nothing, and the caller
    // would take the request to have done what the field asked. It is
    // found by giving it a value no field would keep: a field the kind has
    // then fails to read or reads differently, and one it lacks changes
    // nothing.
    if let serde_json::Value::Object(fields) = &value {
        for key in fields.keys().filter(|key| *key != "op") {
            let mut probe = fields.clone();
            probe.insert(key.clone(), serde_json::json!(987_654_321.5));
            let ignored = serde_json::from_value::<Request>(serde_json::Value::Object(probe))
                .is_ok_and(|same| same == request);
            if ignored {
                return Err(format!(
                    "request {index} {op} has no field {key}, so it would do nothing. It is \
                     written {example} (draft.query \"ops {op}\" says what each field does), \
                     and another request may be the one that sets {key}"
                ));
            }
        }
    }
    Ok(request)
}

/// The file endings `export.start` writes: a still, and H.264 movies.
const EXPORT_ENDINGS: &[&str] = &["png", "mp4", "mov", "m4v"];

fn parse_export(arguments: &str) -> Result<Invocation, ToolError> {
    const NAME: &str = "export.start";
    let (asked, options) = export_options(arguments);
    if unquoted(asked).eq_ignore_ascii_case("loudness") {
        let mut sound = SoundAsk::default();
        let mut seen = Vec::new();
        for (key, value) in options {
            if key == "size" || seen.contains(&key) {
                return Err(ToolError::BadArguments(format!(
                    "export.start loudness takes lufs= and ceiling=, each at most once, not \
                     {key}={value}"
                )));
            }
            seen.push(key);
            sound_option(&mut sound, key, value)?;
        }
        return Ok(Invocation::ExportMeasure { sound });
    }
    for (keyword, replace) in [("replace", true), ("new", false)] {
        let Some(rest) = headed(arguments, keyword) else {
            continue;
        };
        let (path, options) = export_options(rest);
        let path = unquoted(path);
        if path.is_empty() {
            break;
        }
        let ending = Path::new(path)
            .extension()
            .map(|ending| ending.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        full_path(path, NAME)?;
        if !EXPORT_ENDINGS.contains(&ending.as_str()) {
            return Err(ToolError::BadArguments(format!(
                "export.start writes a .png (the frame at the player's time) or a .mp4 or \
                 .mov (the whole project as H.264 video); name the file with one of those \
                 endings, not {}",
                if ending.is_empty() {
                    "none".to_owned()
                } else {
                    format!(".{ending}")
                }
            )));
        }
        let mut ask = ExportAsk {
            path: path.to_owned(),
            ..ExportAsk::default()
        };
        let mut seen = Vec::new();
        for (key, value) in options {
            if seen.contains(&key) {
                return Err(ToolError::BadArguments(format!(
                    "export.start names {key}= twice"
                )));
            }
            seen.push(key);
            if key == "size" {
                ask.short_side = export_size(value)?;
            } else {
                sound_option(&mut ask.sound, key, value)?;
            }
        }
        return Ok(Invocation::ExportStart { ask, replace });
    }
    Err(bad(NAME))
}

/// The options `export.start` takes after its path.
const EXPORT_OPTIONS: [&str; 3] = ["size", "lufs", "ceiling"];

/// `lufs=` or `ceiling=` into `sound`: a number in range, or `off`.
fn sound_option(sound: &mut SoundAsk, key: &str, value: &str) -> Result<(), ToolError> {
    let (range, what) = if key == "lufs" {
        (&LOUDNESS_TARGETS, "a loudness target in LUFS")
    } else {
        (&CEILINGS, "the limiter's true-peak ceiling in dBTP")
    };
    let level = if value.eq_ignore_ascii_case("off") {
        None
    } else {
        match value.parse::<f32>() {
            Ok(level) if range.contains(&level) => Some(level),
            _ => {
                return Err(ToolError::BadArguments(format!(
                    "export.start {key}= takes {what}, from {} to {}, or off; not {value}",
                    range.start(),
                    range.end()
                )));
            }
        }
    };
    if key == "lufs" {
        sound.loudness = Some(level);
    } else {
        sound.ceiling = Some(level);
    }
    Ok(())
}

/// `rest` split into the path and the `key=value` options at its end, in
/// the order written.
fn export_options(rest: &str) -> (&str, Vec<(&str, &str)>) {
    let mut path = rest.trim_end();
    let mut options = Vec::new();
    while let Some((head, last)) = path.rsplit_once(char::is_whitespace) {
        let Some((key, value)) = last.split_once('=') else {
            break;
        };
        let Some(key) = EXPORT_OPTIONS.iter().find(|name| **name == key) else {
            break;
        };
        options.push((*key, value));
        path = head.trim_end();
    }
    options.reverse();
    (path, options)
}

/// `size=`'s value: a step, or `canvas` for the canvas's own size.
fn export_size(value: &str) -> Result<Option<u32>, ToolError> {
    if value.eq_ignore_ascii_case("canvas") {
        return Ok(None);
    }
    match value.parse::<u32>() {
        Ok(side) if EXPORT_SIDES.contains(&side) => Ok(Some(side)),
        _ => Err(ToolError::BadArguments(format!(
            "export.start size= takes the picture's short side, one of {}, or canvas for the \
             canvas's own size (the default); not {value}",
            EXPORT_SIDES.map(|side| side.to_string()).join(", ")
        ))),
    }
}

fn parse_sandbox(arguments: &str) -> Invocation {
    // The object form: `{"source": "...", "input": <any JSON>}`.
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str(arguments)
        && let Some(source) = map.get("source").and_then(serde_json::Value::as_str)
    {
        let input_json = match map.get("input") {
            None | Some(serde_json::Value::Null) => "{}".to_owned(),
            Some(serde_json::Value::String(text))
                if serde_json::from_str::<serde_json::Value>(text).is_ok() =>
            {
                text.clone()
            }
            Some(other) => other.to_string(),
        };
        return Invocation::SandboxRun {
            source: source.to_owned(),
            input_json,
        };
    }
    match arguments.split_once('\n') {
        Some((source, input_json)) => Invocation::SandboxRun {
            source: source.to_owned(),
            input_json: input_json.to_owned(),
        },
        None => Invocation::SandboxRun {
            source: arguments.to_owned(),
            input_json: "{}".to_owned(),
        },
    }
}

fn parse_select(arguments: &str) -> Result<Invocation, ToolError> {
    #[derive(serde::Deserialize)]
    struct Tap {
        x: f64,
        y: f64,
        #[serde(default = "keeps")]
        keep: bool,
    }
    fn keeps() -> bool {
        true
    }
    #[derive(serde::Deserialize)]
    struct Select {
        segment_id: String,
        #[serde(default)]
        at_us: Option<i64>,
        #[serde(default)]
        taps: Vec<Tap>,
        #[serde(default, rename = "box")]
        area: Option<[f64; 4]>,
        #[serde(default)]
        shrink: u16,
        #[serde(default)]
        feather: u16,
        #[serde(default)]
        invert: bool,
        #[serde(default)]
        follow: bool,
        #[serde(default = "keeps")]
        snap: bool,
    }
    let select: Select = serde_json::from_str(arguments)
        .map_err(|error| ToolError::BadArguments(format!("select.object needs JSON: {error}")))?;
    let bad = |message: &str| Err(ToolError::BadArguments(format!("select.object: {message}")));
    let unit = |value: f64| value.is_finite() && (-1.0..=1.0).contains(&value);
    if select.taps.is_empty() && select.area.is_none() {
        return bad("give taps, a box or both");
    }
    if select.taps.iter().any(|tap| !unit(tap.x) || !unit(tap.y)) {
        return bad("taps are in the clip's own picture, -1 to 1 each way");
    }
    let edge = cutlass_effects::MAX_SELECTION_EDGE;
    if select.shrink > edge || select.feather > edge {
        return bad("shrink and feather are 0 to 256 pixels");
    }
    if select.follow && select.taps.is_empty() {
        return bad("follow needs taps, which Remove BG follows through the clip");
    }
    let area = match select.area {
        None => None,
        Some([x0, y0, x1, y1]) => {
            if ![x0, y0, x1, y1].into_iter().all(unit) || x0 == x1 || y0 == y1 {
                return bad("the box is two opposite corners apart, -1 to 1 each way");
            }
            Some(((x0.min(x1), y0.max(y1)), (x0.max(x1), y0.min(y1))))
        }
    };
    Ok(Invocation::SelectObject {
        ask: SelectAsk {
            segment_id: SegmentId::new(select.segment_id),
            at_us: select.at_us,
            taps: select
                .taps
                .iter()
                .map(|tap| ((tap.x, tap.y), tap.keep))
                .collect(),
            area,
            snap: select.snap,
        },
        edge: SelectEdge {
            shrink: select.shrink,
            feather: select.feather,
            invert: select.invert,
            follow: select.follow,
        },
    })
}

fn parse_cuts(arguments: &str) -> Result<Invocation, ToolError> {
    let text = text_arg(arguments, "cuts.find")?;
    let mut words = text.split_whitespace();
    let segment_id = SegmentId::new(words.next().unwrap_or_default());
    let split = match (words.next(), words.next()) {
        (None, _) => false,
        (Some("split"), None) => true,
        _ => {
            return Err(ToolError::BadArguments(
                "cuts.find takes \"<clip id> [split]\"".to_owned(),
            ));
        }
    };
    Ok(Invocation::CutsFind { segment_id, split })
}

fn parse_track(arguments: &str) -> Result<Invocation, ToolError> {
    #[derive(serde::Deserialize)]
    struct Track {
        target: String,
        at_us: i64,
        #[serde(rename = "box")]
        corners: [f64; 4],
        #[serde(default)]
        mode: Option<String>,
        #[serde(default)]
        followers: Vec<String>,
        #[serde(default)]
        masks: Vec<String>,
        #[serde(default)]
        scale: Option<bool>,
        #[serde(default)]
        distance: Option<bool>,
    }
    let track: Track = serde_json::from_str(arguments)
        .map_err(|error| ToolError::BadArguments(format!("track.start needs JSON: {error}")))?;
    let mode = match track.mode.as_deref() {
        None | Some("object") => TrackMode::Object,
        Some("plane") => TrackMode::Plane,
        Some(other) => {
            return Err(ToolError::BadArguments(format!(
                "track.start mode is object or plane, not {other}"
            )));
        }
    };
    let [x0, y0, x1, y1] = track.corners;
    let (left, right, top, bottom) = (x0.min(x1), x0.max(x1), y0.max(y1), y0.min(y1));
    if !track.corners.iter().all(|v| v.is_finite()) || right <= left || top <= bottom {
        return Err(ToolError::BadArguments(
            "track.start box needs two opposite corners apart on both sides".to_owned(),
        ));
    }
    if track.followers.is_empty() && track.masks.is_empty() {
        return Err(ToolError::BadArguments(
            "track.start needs a clip or a mask to follow the box".to_owned(),
        ));
    }
    if track.masks.iter().any(|id| track.followers.contains(id)) {
        return Err(ToolError::BadArguments(
            "track.start: a clip follows by its pose or by its mask, not both".to_owned(),
        ));
    }
    Ok(Invocation::TrackStart {
        ask: TrackAsk {
            target: SegmentId::new(track.target),
            at_us: track.at_us,
            corners: [(left, top), (right, top), (right, bottom), (left, bottom)],
            mode,
        },
        followers: track.followers.into_iter().map(SegmentId::new).collect(),
        masks: track.masks.into_iter().map(SegmentId::new).collect(),
        with: cutlass_model::FollowWith {
            scale: track.scale.unwrap_or(true),
            distance: track.distance.unwrap_or(true),
        },
    })
}

fn parse_mcp(arguments: &str) -> Result<Invocation, ToolError> {
    // The object form: `{"server":"s","tool":"t","arguments":{...}}`.
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str(arguments) {
        let text = |key: &str| {
            map.get(key)
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        };
        let (Some(server), Some(tool)) = (text("server"), text("tool")) else {
            return Err(ToolError::BadArguments(
                "mcp.call takes {\"server\":\"<name>\",\"tool\":\"<tool or tools/list>\",\"arguments\":{...}}"
                    .to_owned(),
            ));
        };
        let arguments = match map.get("arguments") {
            None | Some(serde_json::Value::Null) => String::new(),
            Some(serde_json::Value::String(text)) => text.clone(),
            Some(other) => other.to_string(),
        };
        return Ok(Invocation::McpCall {
            server,
            tool,
            arguments,
        });
    }
    let Some((server, rest)) = arguments.split_once('\n') else {
        return Err(bad("mcp.call"));
    };
    let Some((tool, payload)) = rest.split_once('\n') else {
        return Err(bad("mcp.call"));
    };
    let server = server.trim();
    let tool = tool.trim();
    if server.is_empty() || tool.is_empty() {
        return Err(bad("mcp.call"));
    }
    Ok(Invocation::McpCall {
        server: server.to_owned(),
        tool: tool.to_owned(),
        arguments: payload.to_owned(),
    })
}

fn headed<'a>(arguments: &'a str, keyword: &str) -> Option<&'a str> {
    let rest = arguments.strip_prefix(keyword)?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim();
    if rest.is_empty() { None } else { Some(rest) }
}

fn bare(arguments: &str, name: &str, call: Invocation) -> Result<Invocation, ToolError> {
    if arguments.is_empty() {
        Ok(call)
    } else {
        Err(bad(name))
    }
}

fn text_arg(arguments: &str, name: &str) -> Result<String, ToolError> {
    let arguments = unquoted(arguments);
    if arguments.is_empty() {
        Err(bad(name))
    } else {
        Ok(arguments.to_owned())
    }
}

/// The revision a caller read, as undo and redo take it.
fn revision_arg(arguments: &str, name: &str) -> Result<u64, ToolError> {
    let revision = one_i64(arguments, name)?;
    u64::try_from(revision).map_err(|_| bad(name))
}

/// Refuse a write on a revision other than the open one, as an apply is.
fn same_revision(draft: &DraftTools, expected: u64) -> Result<(), ToolError> {
    let actual = draft.session().revision();
    if expected == actual {
        Ok(())
    } else {
        Err(ToolError::Draft(
            crate::draft::DraftError::RevisionMismatch { expected, actual },
        ))
    }
}

fn one_i64(arguments: &str, name: &str) -> Result<i64, ToolError> {
    let mut parts = arguments.split_whitespace();
    let Some(token) = parts.next() else {
        return Err(bad(name));
    };
    if parts.next().is_some() {
        return Err(bad(name));
    }
    parse_i64(token, name)
}

/// The smallest and largest short side a look may ask for by number.
const LOOK_SIDES: std::ops::RangeInclusive<u32> = 16..=4320;

/// `player.look`'s `[<time_us>] [size=<short side>|size=canvas]`, in either
/// order, each at most once; nothing is the small look at the playhead.
fn parse_look(arguments: &str) -> Result<Invocation, ToolError> {
    const NAME: &str = "player.look";
    let mut time_us = None;
    let mut short_side = None;
    for part in arguments.split_whitespace() {
        if let Some(size) = part.strip_prefix("size=") {
            if short_side.is_some() {
                return Err(bad(NAME));
            }
            short_side = Some(if size.eq_ignore_ascii_case("canvas") {
                u32::MAX
            } else {
                match size.parse::<u32>() {
                    Ok(side) if LOOK_SIDES.contains(&side) => side,
                    _ => {
                        return Err(ToolError::BadArguments(format!(
                            "player.look size= takes the picture's short side in pixels, from \
                             {} to {}, or canvas for the canvas's own size; not {size}",
                            LOOK_SIDES.start(),
                            LOOK_SIDES.end()
                        )));
                    }
                }
            });
        } else if time_us.is_none() {
            time_us = Some(parse_i64(part, NAME)?);
        } else {
            return Err(bad(NAME));
        }
    }
    Ok(Invocation::PlayerLook {
        time_us,
        short_side,
    })
}

/// `voice.start`'s optional `voice=<id>` and `speed=<x>`, each at most
/// once and in either order, then the words.
fn parse_say(arguments: &str) -> Result<Invocation, ToolError> {
    const NAME: &str = "voice.start";
    let mut ask = SayAsk::default();
    let mut rest = arguments.trim_start();
    loop {
        let word = rest.split_whitespace().next().unwrap_or_default();
        match word.split_once('=') {
            Some(("voice", value)) if !value.is_empty() && ask.voice.is_empty() => {
                value.clone_into(&mut ask.voice);
            }
            Some(("speed", value)) if ask.speed.is_none() => {
                let speed = value
                    .parse::<f32>()
                    .ok()
                    .filter(|speed| (0.5..=2.0).contains(speed))
                    .ok_or_else(|| bad(NAME))?;
                ask.speed = Some(speed);
            }
            _ => break,
        }
        rest = rest[word.len()..].trim_start();
    }
    let text = unquoted(rest);
    if text.is_empty() {
        return Err(bad(NAME));
    }
    text.clone_into(&mut ask.text);
    Ok(Invocation::VoiceStart(ask))
}

/// `speech.start`'s `<start_us> <duration_us>`, then `model=<id>` and
/// `language=<code>`, each at most once, in either order.
/// `<clip id> [<clip id> ...] [lufs=<target>]`.
fn parse_normalize(arguments: &str) -> Result<Invocation, ToolError> {
    const NAME: &str = "audio.normalize";
    let mut segment_ids = Vec::new();
    let mut target = None;
    for part in arguments.split_whitespace() {
        if let Some(value) = part.strip_prefix("lufs=") {
            let (low, high) = cutlass_model::Normalize::TARGET_RANGE;
            let asked: f64 = value.parse().map_err(|_| bad(NAME))?;
            if target.is_some() || !(low..=high).contains(&asked) {
                return Err(bad(NAME));
            }
            target = Some(asked);
        } else {
            segment_ids.push(SegmentId::new(unquoted(part)));
        }
    }
    if segment_ids.is_empty() {
        return Err(bad(NAME));
    }
    Ok(Invocation::AudioNormalize {
        segment_ids,
        target: target.unwrap_or(cutlass_model::Normalize::DEFAULT_TARGET),
    })
}

fn parse_hear(arguments: &str) -> Result<Invocation, ToolError> {
    const NAME: &str = "speech.start";
    let mut parts = arguments.split_whitespace();
    let (Some(start), Some(duration)) = (parts.next(), parts.next()) else {
        return Err(bad(NAME));
    };
    let mut ask = HearAsk {
        start_us: parse_i64(start, NAME)?,
        duration_us: parse_i64(duration, NAME)?,
        ..HearAsk::default()
    };
    for part in parts {
        let (slot, value) = match part.split_once('=') {
            Some(("model", value)) => (&mut ask.model, value),
            Some(("language", value)) => (&mut ask.language, value),
            _ => return Err(bad(NAME)),
        };
        if value.is_empty() || !slot.is_empty() {
            return Err(bad(NAME));
        }
        value.clone_into(slot);
    }
    Ok(Invocation::SpeechStart(ask))
}

fn two_i64(arguments: &str, name: &str) -> Result<(i64, i64), ToolError> {
    let mut parts = arguments.split_whitespace();
    let Some(first) = parts.next() else {
        return Err(bad(name));
    };
    let Some(second) = parts.next() else {
        return Err(bad(name));
    };
    if parts.next().is_some() {
        return Err(bad(name));
    }
    Ok((parse_i64(first, name)?, parse_i64(second, name)?))
}

fn parse_i64(token: &str, name: &str) -> Result<i64, ToolError> {
    token.parse::<i64>().map_err(|_| bad(name))
}

/// The refusal for arguments that are not the tool's grammar, with the
/// grammar, so the caller can write them again.
fn bad(name: &str) -> ToolError {
    let hint = crate::mcp_server::input_hint(name);
    ToolError::BadArguments(if hint.is_empty() {
        format!("bad arguments for {name}, which takes no input")
    } else {
        format!("bad arguments for {name}; its input is: {hint}")
    })
}

/// `text` without one pair of quotes around it, as a model may write a
/// path or an id.
fn unquoted(text: &str) -> &str {
    let text = text.trim();
    for quote in ['"', '\''] {
        if text.len() >= 2 && text.starts_with(quote) && text.ends_with(quote) {
            return text[1..text.len() - 1].trim();
        }
    }
    text
}

/// What `catalog.search` answers for the entries `ids` it found: how
/// many, then one entry a line, so a long list can be read down.
#[must_use]
pub fn catalog_answer(ids: &[String]) -> String {
    if ids.is_empty() {
        "0 found (nothing matches; search one word, such as blur or dissolve, \
         or nothing at all for the whole catalog; shapes, masks, text styling and other \
         edits are requests: draft.query \"ops\" lists them)"
            .to_owned()
    } else {
        format!("{} found:\n{}", ids.len(), ids.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{HearAsk, SelectAsk};

    use cutlass_model::{
        Draft, Micros, Segment, SegmentId, TimeRange, TrackId, TrackMode, TrackPath,
    };
    use cutlass_session::{Request, Session};
    use cutlass_settings::{McpServer, Settings, Shortcut};

    use crate::approval::{ApprovalAction, Approver};
    use crate::draft::{ApplyInput, ApplyMode, DraftError, DraftTools};
    use crate::r#loop::ToolSink;
    use crate::mcp::{McpClient, McpError, McpTransport};
    use crate::model::ToolCall;
    use crate::sandbox::{Sandbox, SandboxError};
    use crate::settings_tool::SettingsTool;
    use crate::skill::SkillError;

    use super::{
        Catalog, Export, Invocation, Media, MediaInfo, Packages, Player, Registry, Speech,
        TOOL_NAMES, ToolError, TrackAsk, Tracking, tool_definitions,
    };

    /// The drive a full path names on Windows, and nothing elsewhere.
    #[cfg(windows)]
    macro_rules! drive {
        () => {
            "C:"
        };
    }

    #[cfg(not(windows))]
    macro_rules! drive {
        () => {
            ""
        };
    }

    /// A full path as this system writes one, alone or in the words of a
    /// tool's input: `full!("/tmp/a.mp4")`, `full!("new ", "/tmp/a.mp4")`,
    /// `full!("new ", "/tmp/a.mp4", " size=720")`. A full path names its
    /// drive on Windows, so `/tmp/a.mp4` is not one there, and the tools
    /// refuse any other.
    macro_rules! full {
        ($path:literal) => {
            concat!(drive!(), $path)
        };
        ($before:literal, $path:literal) => {
            concat!($before, drive!(), $path)
        };
        ($before:literal, $path:literal, $after:literal) => {
            concat!($before, drive!(), $path, $after)
        };
    }

    struct Temp {
        dir: PathBuf,
    }

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("cutlass-agent-tools-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }

        fn file(&self) -> PathBuf {
            self.dir.join("settings.json")
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[derive(Default)]
    struct CountPlayer {
        seek: u32,
        play: u32,
        pause: u32,
        time_us: i64,
        /// The frame a look answers with, at the time asked; `None` is a
        /// host that draws none.
        frame: Option<super::Frame>,
        looks: Vec<(Option<i64>, Option<u32>)>,
    }

    impl Player for CountPlayer {
        fn seek(&mut self, time_us: i64) -> Result<(), String> {
            self.seek += 1;
            self.time_us = time_us;
            Ok(())
        }

        fn play(&mut self) -> Result<(), String> {
            self.play += 1;
            Ok(())
        }

        fn pause(&mut self) -> Result<(), String> {
            self.pause += 1;
            Ok(())
        }

        fn look(
            &mut self,
            time_us: Option<i64>,
            short_side: Option<u32>,
        ) -> Result<super::Frame, String> {
            self.looks.push((time_us, short_side));
            let mut frame = self.frame.clone().ok_or("no screen")?;
            frame.time_us = time_us.unwrap_or(self.time_us);
            Ok(frame)
        }
    }

    struct Probe {
        calls: u32,
        path: String,
        info: MediaInfo,
    }

    impl Probe {
        fn sample() -> Self {
            Self {
                calls: 0,
                path: String::new(),
                info: MediaInfo {
                    kind: "video".to_owned(),
                    duration_us: 1_500_000,
                    width: 1280,
                    height: 720,
                    streams: vec!["video".to_owned(), "audio".to_owned()],
                    animations: Vec::new(),
                },
            }
        }
    }

    impl Media for Probe {
        fn probe(&mut self, path: &str) -> Result<MediaInfo, String> {
            self.calls += 1;
            self.path = path.to_owned();
            Ok(self.info.clone())
        }
    }

    struct Talk {
        starts: u32,
        polls: u32,
        start_us: i64,
        duration_us: i64,
        model: String,
        language: String,
        job_id: String,
        polled_id: String,
        words: String,
        /// What `beats` answers, and the clips it was asked about.
        beats: Result<Vec<i64>, String>,
        beats_asked: Vec<SegmentId>,
        /// What `loudness` answers, and the clips it was asked about.
        loudness: Result<f64, String>,
        loudness_asked: Vec<SegmentId>,
        /// What `line_up` and `lined_up` answer, and what they were asked.
        line_up: Result<String, String>,
        lined_up: Result<Option<crate::sync_tool::Synced>, String>,
        line_up_asked: Vec<crate::sync_tool::SyncAsk>,
        lined_up_asked: Vec<String>,
    }

    impl Talk {
        fn scripted() -> Self {
            Self {
                starts: 0,
                polls: 0,
                start_us: 0,
                duration_us: 0,
                model: String::new(),
                language: String::new(),
                job_id: "job-1".to_owned(),
                polled_id: String::new(),
                words: "hello from speech".to_owned(),
                beats: Ok(Vec::new()),
                beats_asked: Vec::new(),
                loudness: Ok(-20.0),
                loudness_asked: Vec::new(),
                line_up: Ok("sync-1".to_owned()),
                lined_up: Ok(None),
                line_up_asked: Vec::new(),
                lined_up_asked: Vec::new(),
            }
        }
    }

    impl Speech for Talk {
        fn start(&mut self, ask: &HearAsk) -> Result<String, String> {
            self.starts += 1;
            self.start_us = ask.start_us;
            self.duration_us = ask.duration_us;
            self.model.clone_from(&ask.model);
            self.language.clone_from(&ask.language);
            Ok(self.job_id.clone())
        }

        fn poll(&mut self, job_id: &str) -> Result<Option<String>, String> {
            self.polls += 1;
            self.polled_id = job_id.to_owned();
            // An empty answer stands for a job still listening.
            Ok((!self.words.is_empty()).then(|| self.words.clone()))
        }

        fn beats(&mut self, segment_id: &SegmentId) -> Result<Vec<i64>, String> {
            self.beats_asked.push(segment_id.clone());
            self.beats.clone()
        }

        fn loudness(&mut self, segment_id: &SegmentId) -> Result<f64, String> {
            self.loudness_asked.push(segment_id.clone());
            self.loudness.clone()
        }

        fn line_up(&mut self, ask: &crate::sync_tool::SyncAsk) -> Result<String, String> {
            self.line_up_asked.push(ask.clone());
            self.line_up.clone()
        }

        fn lined_up(&mut self, job_id: &str) -> Result<Option<crate::sync_tool::Synced>, String> {
            self.lined_up_asked.push(job_id.to_owned());
            self.lined_up.clone()
        }
    }

    struct Search {
        calls: u32,
        query: String,
        ids: Vec<String>,
    }

    impl Search {
        fn fixed() -> Self {
            Self {
                calls: 0,
                query: String::new(),
                ids: vec!["wipe".to_owned(), "title".to_owned()],
            }
        }
    }

    impl Catalog for Search {
        fn search(&mut self, query: &str) -> Result<Vec<String>, String> {
            self.calls += 1;
            self.query = query.to_owned();
            Ok(self.ids.clone())
        }
    }

    #[derive(Default)]
    struct Pack {
        calls: u32,
        id: String,
    }

    impl Packages for Pack {
        fn ensure(&mut self, package_id: &str) -> Result<(), String> {
            self.calls += 1;
            self.id = package_id.to_owned();
            Ok(())
        }
    }

    #[derive(Default)]
    struct Exporter {
        calls: u32,
        path: String,
        /// The last export asked for.
        asked: super::ExportAsk,
        /// What a poll answers; `None` is still writing.
        done: Option<Result<String, String>>,
    }

    impl Export for Exporter {
        fn start(&mut self, ask: &super::ExportAsk) -> Result<String, String> {
            self.calls += 1;
            self.path.clone_from(&ask.path);
            self.asked = ask.clone();
            Ok("export-1".to_owned())
        }

        fn poll(&mut self, job_id: &str) -> Result<Option<String>, String> {
            if job_id != "export-1" {
                return Err(format!("no export {job_id}"));
            }
            self.done.clone().transpose()
        }
    }

    struct Runner {
        calls: u32,
        source: String,
        input: String,
        output: String,
    }

    impl Runner {
        fn json() -> Self {
            Self {
                calls: 0,
                source: String::new(),
                input: String::new(),
                output: "{}".to_owned(),
            }
        }
    }

    impl Sandbox for Runner {
        fn run(&mut self, source: &str, input_json: &str) -> Result<String, SandboxError> {
            self.calls += 1;
            self.source = source.to_owned();
            self.input = input_json.to_owned();
            Ok(self.output.clone())
        }
    }

    struct Gate {
        allow: bool,
        actions: Vec<ApprovalAction>,
    }

    impl Gate {
        fn refuse() -> Self {
            Self {
                allow: false,
                actions: Vec::new(),
            }
        }

        fn allow() -> Self {
            Self {
                allow: true,
                actions: Vec::new(),
            }
        }
    }

    impl Approver for Gate {
        fn decide(&mut self, action: &ApprovalAction) -> bool {
            self.actions.push(action.clone());
            self.allow
        }
    }

    struct CountMcp {
        calls: u32,
        seen: Vec<(String, String, String)>,
        output: String,
    }

    impl CountMcp {
        fn ready() -> Self {
            Self {
                calls: 0,
                seen: Vec::new(),
                output: "pong".to_owned(),
            }
        }
    }

    impl McpTransport for CountMcp {
        fn call(
            &mut self,
            server_name: &str,
            tool: &str,
            arguments: &str,
        ) -> Result<String, McpError> {
            self.calls += 1;
            self.seen.push((
                server_name.to_owned(),
                tool.to_owned(),
                arguments.to_owned(),
            ));
            Ok(self.output.clone())
        }
    }

    /// Tracking that hands back `path` once it is set.
    #[derive(Default)]
    struct Follow {
        asks: Vec<TrackAsk>,
        path: Option<TrackPath>,
    }

    impl Tracking for Follow {
        fn start(&mut self, ask: &TrackAsk) -> Result<String, String> {
            self.asks.push(ask.clone());
            Ok(format!("track-{}", self.asks.len()))
        }

        fn poll(&mut self, _job_id: &str) -> Result<Option<TrackPath>, String> {
            Ok(self.path.clone())
        }

        /// The test clips fill the canvas, so their frame is the canvas.
        fn clip_path(
            &self,
            _draft: &Draft,
            _clip: &SegmentId,
            path: &TrackPath,
        ) -> Option<TrackPath> {
            Some(path.clone())
        }

        fn cuts(&mut self, _clip: &SegmentId) -> Result<super::Cuts, String> {
            let cuts = vec![500_000, 1_200_000];
            Ok(super::Cuts {
                source: cuts.clone(),
                timeline: cuts,
            })
        }

        /// Clip `v` shows a face a quarter in, seen on a tall canvas.
        fn faces(
            &mut self,
            draft: &Draft,
            clip: &SegmentId,
            _until: std::time::Instant,
        ) -> Result<Option<(f64, f64)>, String> {
            assert_eq!(draft.canvas_config.height, 1920);
            Ok((clip.as_str() == "v").then_some((0.25, 0.5)))
        }

        /// The left half of a 2 by 1 frame, whatever is asked.
        /// It is of a clip cropped to the file's left half.
        fn select(&mut self, ask: &SelectAsk) -> Result<super::Selected, String> {
            let on_file = |(x, y): (f64, f64)| ((x - 1.0) / 2.0, y);
            Ok(super::Selected {
                selection: cutlass_effects::Selection::from_alpha(2, 1, &[255, 0], Micros(40_000))
                    .ok_or_else(|| "no selection".to_owned())?,
                found: Some(((-1.0, 1.0), (1.0, -1.0))),
                on_file: ask.area.map(|(low, high)| (on_file(low), on_file(high))),
                taps: ask
                    .taps
                    .iter()
                    .map(|&(tap, keep)| (on_file(tap), keep))
                    .collect(),
            })
        }
    }

    mod heard;
    mod sync;

    type TestRegistry =
        Registry<CountPlayer, Probe, Talk, Search, Pack, Exporter, Runner, Gate, CountMcp, Follow>;

    fn open(temp: &Temp, approver: Gate) -> TestRegistry {
        let mut draft = Draft::empty("D");
        draft
            .materials
            .videos
            .push(cutlass_model::MaterialVideo::new("media"));
        draft.tracks[0].id = TrackId::new("main");
        open_draft(temp, approver, draft)
    }

    fn open_draft(temp: &Temp, approver: Gate, draft: Draft) -> TestRegistry {
        Registry::new(
            DraftTools::new(Session::open(draft)),
            SettingsTool::open(temp.file()).unwrap(),
            CountPlayer::default(),
            Probe::sample(),
            Talk::scripted(),
            Search::fixed(),
            (
                Pack::default(),
                Exporter::default(),
                Runner::json(),
                approver,
                McpClient::new(CountMcp::ready()),
                Follow::default(),
            ),
        )
    }

    fn place() -> Request {
        Request::Place {
            track_id: TrackId::new("main"),
            segment: Box::new(Segment::new("a", "media", TimeRange::new(0, 1_000_000))),
        }
    }

    fn titles(registry: &TestRegistry, ask: &str) -> Vec<String> {
        registry
            .skills
            .for_prompt(ask)
            .into_iter()
            .map(|skill| skill.title.clone())
            .collect()
    }

    fn server(name: &str, enabled: bool, kind: &str, command: &str, url: &str) -> McpServer {
        McpServer {
            name: name.to_owned(),
            enabled,
            kind: kind.to_owned(),
            command: command.to_owned(),
            url: url.to_owned(),
            ..McpServer::default()
        }
    }

    #[test]
    fn registry_lists_exactly_the_tools() {
        assert_eq!(
            TOOL_NAMES,
            &[
                "draft.query",
                "draft.apply",
                "draft.undo",
                "draft.redo",
                "draft.clear_history",
                "settings.get",
                "settings.set",
                "player.seek",
                "player.play",
                "player.pause",
                "player.look",
                "media.probe",
                "speech.start",
                "speech.poll",
                "voice.start",
                "voice.poll",
                "beats.mark",
                "audio.normalize",
                "cuts.find",
                "track.start",
                "track.poll",
                "sync.start",
                "sync.poll",
                "select.object",
                "catalog.search",
                "package.ensure",
                "export.start",
                "export.poll",
                "sandbox.run",
                "skill.load",
                "mcp.call",
            ]
        );
        assert_eq!(TOOL_NAMES.len(), 31);
    }

    #[test]
    fn definitions_match_the_registry() {
        let definitions = tool_definitions();
        assert_eq!(definitions.len(), TOOL_NAMES.len());
        let mut seen = Vec::new();
        for (definition, name) in definitions.iter().zip(TOOL_NAMES.iter()) {
            assert_eq!(&definition.name, name);
            assert!(!definition.description.is_empty());
            assert!(!seen.contains(&definition.description.as_str()));
            seen.push(definition.description.as_str());
        }
    }

    #[test]
    fn export_start_says_how_to_name_the_file_and_how_to_get_a_still() {
        let about = super::description("export.start");
        for words in [
            "\"new <path>\"",
            "\"replace <path>\"",
            ".png",
            "player.seek",
        ] {
            assert!(about.contains(words), "{words} missing from: {about}");
        }
        assert!(super::description("player.seek").contains(".png"));
        let temp = Temp::new();
        let registry = open(&temp, Gate::refuse());
        // The forms the description names are the ones the parser takes.
        assert!(
            registry
                .parse("export.start", full!("new ", "/tmp/frame.png"))
                .is_ok()
        );
        assert!(
            registry
                .parse("export.start", full!("replace ", "/tmp/cut.mp4"))
                .is_ok()
        );
        assert!(
            registry
                .parse("export.start", full!("/tmp/cut.mp4"))
                .is_err()
        );
    }

    #[test]
    fn export_start_takes_a_size_after_the_path() {
        let temp = Temp::new();
        let registry = open(&temp, Gate::refuse());
        let asked = |input: &str| match registry.parse("export.start", input) {
            Ok(Invocation::ExportStart { ask, replace }) => Ok((ask, replace)),
            Ok(other) => panic!("{other:?}"),
            Err(error) => Err(error.to_string()),
        };
        // Left out, or canvas, the host takes the canvas's own size.
        for input in [
            full!("new ", "/tmp/cut.mp4"),
            full!("new ", "/tmp/cut.mp4", " size=canvas"),
        ] {
            let (ask, _) = asked(input).unwrap();
            assert_eq!(ask.path, full!("/tmp/cut.mp4"));
            assert_eq!(ask.short_side, None, "{input}");
        }
        for side in super::EXPORT_SIDES {
            let (ask, replace) = asked(&format!(
                full!("replace ", "/tmp/cut.mov", " size={}"),
                side
            ))
            .unwrap();
            assert_eq!((ask.short_side, replace), (Some(side), true));
        }
        // A quoted path with spaces keeps them, and a still takes a size.
        let (ask, _) = asked(full!("new '", "/a b/c d.png", "' size=720")).unwrap();
        assert_eq!(
            (ask.path.as_str(), ask.short_side),
            (full!("/a b/c d.png"), Some(720))
        );
        // Not a step, twice, or a word: refused, naming the steps.
        for input in [
            full!("new ", "/tmp/cut.mp4", " size=1000"),
            full!("new ", "/tmp/cut.mp4", " size=big"),
            full!("new ", "/tmp/cut.mp4", " size=720 size=1080"),
        ] {
            let refused = asked(input).unwrap_err();
            assert!(refused.contains("size="), "{input}: {refused}");
        }
        assert!(
            asked(full!("new ", "/tmp/cut.mp4", " size=1000"))
                .unwrap_err()
                .contains("480, 720, 1080")
        );
        // An option the tool does not know stays part of the path, whose
        // ending is then refused.
        assert!(asked(full!("new ", "/tmp/cut.mp4", " speed=2")).is_err());
    }

    #[test]
    fn export_start_takes_a_loudness_target_and_a_ceiling() {
        use super::SoundAsk;
        let temp = Temp::new();
        let registry = open(&temp, Gate::refuse());
        let sound = |input: &str| match registry.parse("export.start", input) {
            Ok(Invocation::ExportStart { ask, .. }) => Ok(ask.sound),
            Ok(Invocation::ExportMeasure { sound }) => Ok(sound),
            Ok(other) => panic!("{other:?}"),
            Err(error) => Err(error.to_string()),
        };
        // Left out, both are the project's.
        let project = SoundAsk {
            loudness: None,
            ceiling: None,
        };
        assert_eq!(SoundAsk::default(), project);
        assert_eq!(sound(full!("new ", "/tmp/a.mp4")), Ok(project));
        assert_eq!(
            sound(full!("new ", "/tmp/a.mp4", " lufs=-14 size=720 ceiling=-2")),
            Ok(SoundAsk {
                loudness: Some(Some(-14.0)),
                ceiling: Some(Some(-2.0))
            })
        );
        assert_eq!(
            sound(full!("replace ", "/tmp/a.mp4", " ceiling=off lufs=off")),
            Ok(SoundAsk {
                loudness: Some(None),
                ceiling: Some(None)
            })
        );
        // The measure reads the mix as the export would master it.
        assert_eq!(
            sound("loudness lufs=-16.5"),
            Ok(SoundAsk {
                loudness: Some(Some(-16.5)),
                ceiling: None
            })
        );
        assert_eq!(
            sound("loudness ceiling=off"),
            Ok(SoundAsk {
                loudness: None,
                ceiling: Some(None)
            })
        );
        // What is named wins over the project's; the rest is the project's.
        let stored = cutlass_model::Mastering {
            ceiling: Some(-2.0),
            loudness: Some(-16.0),
            ..cutlass_model::Mastering::default()
        };
        assert_eq!(project.over(&stored), (Some(-2.0), Some(-16.0)));
        let asked = SoundAsk {
            loudness: Some(Some(-14.0)),
            ceiling: Some(None),
        };
        assert_eq!(asked.over(&stored), (None, Some(-14.0)));
        for refused in [
            full!("new ", "/tmp/a.mp4", " lufs=-3"),
            full!("new ", "/tmp/a.mp4", " lufs=-41"),
            full!("new ", "/tmp/a.mp4", " lufs=loud"),
            full!("new ", "/tmp/a.mp4", " ceiling=0.5"),
            full!("new ", "/tmp/a.mp4", " ceiling=-25"),
            full!("new ", "/tmp/a.mp4", " ceiling=NaN"),
            full!("new ", "/tmp/a.mp4", " lufs=-14 lufs=-16"),
            "loudness size=720",
            "loudness lufs=-14 lufs=-14",
        ] {
            assert!(sound(refused).is_err(), "{refused}");
        }
        assert!(
            sound(full!("new ", "/tmp/a.mp4", " ceiling=3"))
                .unwrap_err()
                .contains("-24 to 0, or off")
        );
    }

    #[test]
    fn an_export_is_polled_and_only_a_still_or_a_movie_ending_is_written() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let run = |registry: &mut TestRegistry, name: &str, arguments: &str| {
            registry.run_tool(&ToolCall {
                id: "e".to_owned(),
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            })
        };
        // Still writing: the start names the job, and a poll says pending.
        let started = run(&mut registry, "export.start", full!("new ", "/tmp/cut.mp4"));
        assert_eq!(started.content, "job=export-1");
        assert_eq!(
            run(&mut registry, "export.poll", "export-1").content,
            "pending"
        );
        registry.export.done = Some(Ok("wrote /tmp/cut.mp4".to_owned()));
        assert_eq!(
            run(&mut registry, "export.poll", "export-1").content,
            "finished: wrote /tmp/cut.mp4"
        );
        // A host that writes before it answers says so in the start.
        let at_once = run(
            &mut registry,
            "export.start",
            full!("new ", "/tmp/again.mov"),
        );
        assert_eq!(at_once.content, "job=export-1 finished: wrote /tmp/cut.mp4");
        registry.export.done = Some(Err("the disk is full".to_owned()));
        let failed = run(&mut registry, "export.poll", "export-1");
        assert!(failed.is_error && failed.content.contains("disk is full"));
        assert!(run(&mut registry, "export.poll", "export-9").is_error);
        assert!(run(&mut registry, "export.poll", "").is_error);
        // Another ending would be a movie under the wrong name: refused
        // before anything starts.
        let calls = registry.export.calls;
        for path in [
            full!("/tmp/still.jpg"),
            full!("/tmp/clip.gif"),
            full!("/tmp/noending"),
            full!("/tmp/a.webm"),
        ] {
            let refused = run(&mut registry, "export.start", &format!("new {path}"));
            assert!(refused.is_error, "{path}");
            assert!(refused.content.contains(".png"), "{}", refused.content);
        }
        assert_eq!(registry.export.calls, calls);
        assert!(
            run(
                &mut registry,
                "export.start",
                full!("new ", "/tmp/FRAME.PNG")
            )
            .content
            .starts_with("job=")
        );
    }

    #[test]
    fn a_huge_answer_is_cut_with_a_note() {
        let long = "x".repeat(super::RESULT_LIMIT + 500);
        let cut = super::within_limit(long.clone());
        assert!(cut.len() < long.len());
        assert!(cut.contains(&format!("cut: {} characters in all", long.len())));
        assert_eq!(super::within_limit("short".to_owned()), "short");
        // A multi-byte letter on the limit is not split.
        let wide = "é".repeat(super::RESULT_LIMIT);
        assert!(super::within_limit(wide).contains("(cut: "));
    }

    #[test]
    fn an_older_projects_unnamed_track_is_written_and_read_as_two_quotes() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let mut draft = Draft::empty("D");
        draft
            .materials
            .videos
            .push(cutlass_model::MaterialVideo::new("media"));
        draft.tracks[0].id = TrackId::new("");
        registry.draft = DraftTools::new(Session::open(draft));
        let project = registry.parse("draft.query", "project").unwrap();
        let text = registry.invoke(project).unwrap();
        assert!(text.contains(r#" tracks="":video:0"#), "{text}");
        let track = registry.parse("draft.query", r#"track """#).unwrap();
        let text = registry.invoke(track).unwrap();
        assert!(text.contains("kind=video"), "{text}");
    }

    #[test]
    fn draft_apply_takes_an_untrack_request() {
        let temp = Temp::new();
        let registry = open(&temp, Gate::refuse());
        let parsed = registry
            .parse(
                "draft.apply",
                r#"{"expected_revision":0,"requests":[{"op":"untrack","segment_id":"s"}]}"#,
            )
            .unwrap();
        let Invocation::DraftApply(input) = parsed else {
            panic!("not an apply");
        };
        assert_eq!(
            input.requests,
            vec![Request::Untrack {
                segment_id: "s".into()
            }]
        );
    }

    #[test]
    fn clearing_the_undo_history_asks_the_user_and_keeps_the_draft() {
        let temp = Temp::new();
        let edited = |approver: Gate| {
            let mut registry = open(&temp, approver);
            registry
                .invoke(Invocation::DraftApply(ApplyInput {
                    expected_revision: 0,
                    requests: vec![place()],
                    mode: ApplyMode::Commit,
                    request_id: None,
                }))
                .unwrap();
            registry
        };
        assert_eq!(
            edited(Gate::refuse())
                .parse("draft.clear_history", "1")
                .unwrap(),
            Invocation::DraftClearHistory { expected: 1 }
        );
        // Refused, nothing is forgotten, and the answer says where the user
        // can do it.
        let mut refused = edited(Gate::refuse());
        let error = refused
            .invoke(Invocation::DraftClearHistory { expected: 1 })
            .unwrap_err();
        assert!(
            matches!(&error, ToolError::Approval(refused) if refused.action == ApprovalAction::ClearUndoHistory),
            "{error:?}"
        );
        assert!(error.to_string().contains("Edit menu"), "{error}");
        assert!(refused.draft.session().can_undo());
        // A stale revision is refused before the user is asked.
        let mut stale = edited(Gate::allow());
        assert!(matches!(
            stale.invoke(Invocation::DraftClearHistory { expected: 0 }),
            Err(ToolError::Draft(_))
        ));
        assert!(stale.approver.actions.is_empty());
        // Allowed, undo and redo have nothing, and the draft stays.
        let mut allowed = edited(Gate::allow());
        let draft = allowed.draft.session().draft().clone();
        let said = allowed
            .invoke(Invocation::DraftClearHistory { expected: 1 })
            .unwrap();
        assert_eq!(said, "revision=2 cleared: nothing to undo or redo");
        assert_eq!(allowed.approver.actions, [ApprovalAction::ClearUndoHistory]);
        assert!(!allowed.draft.session().can_undo());
        assert_eq!(allowed.draft.session().draft(), &draft);
    }

    #[test]
    fn draft_query_and_apply_round_trip() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let project = registry.parse("draft.query", "project").unwrap();
        let text = registry.invoke(project).unwrap();
        assert!(text.contains("revision=0"));
        assert!(!text.contains("target_timerange"));
        assert_eq!(registry.draft.session().revision(), 0);
        assert!(matches!(
            registry.parse("draft.apply", "place"),
            Err(ToolError::BadArguments(_))
        ));
        assert_eq!(
            registry.parse("draft.undo", "3").unwrap(),
            Invocation::DraftUndo { expected: 3 }
        );
        assert_eq!(
            registry.parse("draft.redo", " 4\n").unwrap(),
            Invocation::DraftRedo { expected: 4 }
        );
        for blank in ["", " \n", "-1", "x"] {
            assert!(matches!(
                registry.parse("draft.undo", blank),
                Err(ToolError::BadArguments(_))
            ));
        }
        assert!(matches!(
            registry.parse("draft.query", "range 1"),
            Err(ToolError::BadArguments(_))
        ));

        let applied = registry
            .invoke(Invocation::DraftApply(ApplyInput {
                request_id: None,
                expected_revision: 0,
                requests: vec![place()],
                mode: ApplyMode::Commit,
            }))
            .unwrap();
        assert_eq!(applied, "revision=1 committed=true");
        assert_eq!(registry.draft.session().revision(), 1);

        let track = registry
            .invoke(registry.parse("draft.query", "track main").unwrap())
            .unwrap();
        assert!(
            track
                .split_whitespace()
                .any(|word| word.starts_with("a@0+"))
        );
        assert!(track.contains("track=main"));
        let segment = registry
            .invoke(registry.parse("draft.query", "segment a").unwrap())
            .unwrap();
        assert!(segment.contains("segment=a"));
        let range = registry
            .invoke(registry.parse("draft.query", "range 0 1000000").unwrap())
            .unwrap();
        assert!(
            range
                .split_whitespace()
                .any(|word| word.starts_with("a@0+") && word.ends_with(":main"))
        );
        let library = registry
            .invoke(registry.parse("draft.query", "materials").unwrap())
            .unwrap();
        assert!(library.contains("videos media"), "{library}");
        let one = registry
            .invoke(registry.parse("draft.query", "material media").unwrap())
            .unwrap();
        assert!(one.contains("material videos="), "{one}");
        let full = registry
            .invoke(registry.parse("draft.query", "full").unwrap())
            .unwrap();
        assert!(full.contains("revision=1"));
        assert!(full.split_whitespace().any(|word| word == "full"));

        // An undo on a revision other than the open one undoes nothing.
        assert!(
            registry
                .invoke(Invocation::DraftUndo { expected: 0 })
                .unwrap_err()
                .to_string()
                .contains("does not match")
        );
        assert_eq!(registry.draft.session().draft().tracks[0].segments.len(), 1);
        assert_eq!(
            registry
                .invoke(Invocation::DraftUndo { expected: 1 })
                .unwrap(),
            "revision=2"
        );
        assert!(
            registry.draft.session().draft().tracks[0]
                .segments
                .is_empty()
        );
        assert!(
            registry
                .invoke(Invocation::DraftRedo { expected: 1 })
                .is_err()
        );
        assert_eq!(
            registry
                .invoke(Invocation::DraftRedo { expected: 2 })
                .unwrap(),
            "revision=3"
        );
        assert_eq!(registry.draft.session().draft().tracks[0].segments.len(), 1);
    }

    #[test]
    fn draft_apply_reads_json_and_refuses_a_stale_revision() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let place = serde_json::to_string(&place()).unwrap();
        let dry = registry
            .parse(
                "draft.apply",
                &format!(r#"{{"expected_revision":0,"requests":[{place}],"dry_run":true}}"#),
            )
            .unwrap();
        assert!(matches!(
            &dry,
            Invocation::DraftApply(input) if input.mode == ApplyMode::DryRun
        ));
        assert_eq!(registry.invoke(dry).unwrap(), "revision=1 committed=false");
        assert_eq!(registry.draft.session().revision(), 0);
        let commit = format!(r#"{{"expected_revision":0,"requests":[{place}],"request_id":"x"}}"#);
        let applied = registry
            .invoke(registry.parse("draft.apply", &commit).unwrap())
            .unwrap();
        assert_eq!(applied, "revision=1 committed=true");
        // The same request id repeats its first answer.
        let again = registry
            .invoke(registry.parse("draft.apply", &commit).unwrap())
            .unwrap();
        assert_eq!(again, applied);
        let moved = r#"{"expected_revision":0,"requests":[{"op":"move","segment_id":"a","track_id":"main","start":5}]}"#;
        assert!(
            registry
                .invoke(registry.parse("draft.apply", moved).unwrap())
                .is_err()
        );
        assert_eq!(registry.draft.session().revision(), 1);
        for bad in [
            r#"{"expected_revision":1,"requests":[]}"#,
            r#"{"requests":[]}"#,
            r#"{"expected_revision":1,"requests":[],"approved":true}"#,
        ] {
            assert!(matches!(
                registry.parse("draft.apply", bad),
                Err(ToolError::BadArguments(_))
            ));
        }
    }

    #[test]
    fn a_refused_combo_says_which_request_and_why() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let mut run = |arguments: &str| {
            registry.run_tool(&ToolCall {
                id: "1".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: arguments.to_owned(),
            })
        };
        // The second request leaves out a field: it is named by its place
        // and kind, with where to read its fields.
        let short = run(r#"{"expected_revision":0,"requests":[
                {"op":"set_project_name","name":"n"},
                {"op":"move","segment_id":"a"}]}"#);
        assert!(short.is_error);
        assert!(
            short.content.contains("request 1 move"),
            "{}",
            short.content
        );
        assert!(short.content.contains("track_id"), "{}", short.content);
        assert!(short.content.contains("ops move"), "{}", short.content);
        // An unknown kind is said in a line, not with every kind there is.
        let unknown = run(r#"{"expected_revision":0,"requests":[{"op":"fly"}]}"#);
        assert!(
            unknown.content.contains("request 0: no request kind fly"),
            "{}",
            unknown.content
        );
        assert!(unknown.content.len() < 200, "{}", unknown.content);
        // A field the kind does not have is refused, not dropped: the
        // color of new text is another request's to set.
        let made_up = run(
            r##"{"expected_revision":0,"requests":[{"op":"add_text","track_id":"t",
                "segment_id":"s","material_id":"m","start":0,"duration":1000000,
                "content":"Hello","face":"Inter.ttf","text_color":"#FFFF00"}]}"##,
        );
        assert!(made_up.is_error);
        assert!(
            made_up
                .content
                .contains("request 0 add_text has no field text_color"),
            "{}",
            made_up.content
        );
        // Every request that does not read is named at once, each with
        // its kind's own JSON, and the ones that read are not run.
        let several = run(r##"{"expected_revision":0,"requests":[
                {"op":"split","segment_id":"a","at":500000,"right_id":"b"},
                {"op":"set_position","segment_id":"a","x":0.2},
                {"op":"set_shape_stroke","segment_id":"s","color":"#ffffff","width":4.0},
                {"op":"set_background","color":"#101010"}
            ]}"##);
        assert!(several.is_error);
        let lines: Vec<&str> = several.content.lines().collect();
        assert_eq!(lines.len(), 4, "{}", several.content);
        assert_eq!(lines[0], "3 requests do not read, so none was applied:");
        assert!(
            lines[1].starts_with(
                "request 1 set_position: missing field `y`. It is written {\"op\":\"set_position\""
            ),
            "{}",
            lines[1]
        );
        assert!(lines[1].contains("\"y\""), "{}", lines[1]);
        assert!(
            lines[2].starts_with("request 2 set_shape_stroke: missing field `opacity`. It is written {\"op\":\"set_shape_stroke\""),
            "{}",
            lines[2]
        );
        // A wrong name is answered with the kinds it may mean.
        assert!(
            lines[3].starts_with("request 3: no request kind set_background; it may be one of: "),
            "{}",
            lines[3]
        );
        assert!(lines[3].contains("set_canvas_background"), "{}", lines[3]);
        // A long list of them names the first and counts the rest.
        let many: Vec<String> = (0..super::UNREAD_NAMED + 5)
            .map(|_| r#"{"op":"set_position","segment_id":"a","x":0.1}"#.to_owned())
            .collect();
        let many = run(&format!(
            r#"{{"expected_revision":0,"requests":[{}]}}"#,
            many.join(",")
        ));
        assert_eq!(many.content.lines().count(), super::UNREAD_NAMED + 2);
        assert!(many.content.ends_with("and 5 more"), "{}", many.content);
        let nameless = run(r#"{"expected_revision":0,"requests":[{"segment_id":"a"}]}"#);
        assert!(nameless.content.contains("request 0 has no \"op\""));
        let empty = run(r#"{"expected_revision":0,"requests":[]}"#);
        assert!(empty.content.contains("at least one request"));
        // A request the session refuses carries the session's reason.
        let missing = run(
            r#"{"expected_revision":0,"requests":[{"op":"move","segment_id":"ghost","track_id":"main","start":0}]}"#,
        );
        assert!(missing.is_error);
        assert!(
            missing
                .content
                .contains("request 0 move failed: no clip has that id"),
            "{}",
            missing.content
        );
        assert_eq!(registry.draft.session().revision(), 0);
    }

    #[test]
    fn every_documented_request_reads_with_all_its_fields_and_an_empty_face() {
        // No field of a real request is mistaken for a made-up one.
        for op in crate::ops::ops() {
            let value: serde_json::Value = serde_json::from_str(op.example).unwrap();
            if let Err(error) = super::read_request(0, value) {
                panic!("{}: {error}", op.name);
            }
        }
        // A field given the value it has by default is still a field.
        let plain =
            serde_json::json!({"op":"set_text_color","segment_id":"t","color":"","face":""});
        assert!(super::read_request(0, plain).is_ok());
        let nulls = serde_json::json!({"op":"add_caption","source_id":"a","track_id":"c",
            "segment_id":"s","material_id":"m","span":null,"face":"",
            "words":{"start_time":[],"end_time":[],"text":[]}});
        assert!(super::read_request(0, nulls).is_ok());
    }

    #[test]
    fn a_refusal_names_the_input_a_tool_takes_and_quotes_come_off() {
        let temp = Temp::new();
        let registry = open(&temp, Gate::refuse());
        let text = |name: &str, arguments: &str| match registry.parse(name, arguments) {
            Err(error) => error.to_string(),
            Ok(_) => String::new(),
        };
        assert!(text("draft.query", "materials please").contains("project | full"));
        assert!(text("player.seek", "1.5").contains("<time_us>"));
        assert!(text("speech.start", "0").contains("<start_us> <duration_us>"));
        assert!(text("speech.start", "0 10 fr").contains("model=<id>"));
        assert!(text("speech.start", "0 10 language=fr language=de").contains("language=<code>"));
        assert!(text("speech.start", "0 10 model=").contains("model=<id>"));
        assert!(
            text("export.start", full!("/tmp/a.mp4")).contains("new <path> [size=<short side>]")
        );
        assert!(text("draft.undo", "now").contains("<revision>"));
        assert!(text("player.play", "now").contains("takes no input"));
        assert_eq!(
            registry
                .parse("media.probe", full!("\"", "/a b/c.mp4", "\""))
                .unwrap(),
            Invocation::MediaProbe {
                path: full!("/a b/c.mp4").to_owned()
            }
        );
        assert_eq!(
            registry
                .parse("export.start", full!("new '", "/a b/c.mp4", "'"))
                .unwrap(),
            Invocation::ExportStart {
                ask: super::ExportAsk {
                    path: full!("/a b/c.mp4").to_owned(),
                    ..super::ExportAsk::default()
                },
                replace: false
            }
        );
        assert!(registry.parse("export.start", "new \"\"").is_err());
        assert!(registry.parse("export.start", "new size=720").is_err());
        for asked in ["loudness", " \"loudness\" ", "Loudness"] {
            assert_eq!(
                registry.parse("export.start", asked).unwrap(),
                Invocation::ExportMeasure {
                    sound: super::SoundAsk::default()
                }
            );
        }
        // A track id loses its quotes too, and `""` is the id-less main track.
        for (asked, id) in [
            ("track \"main\"", "main"),
            ("track 'a b'", "a b"),
            ("track \"\"", ""),
        ] {
            assert_eq!(
                registry.parse("draft.query", asked).unwrap(),
                Invocation::DraftQuery(crate::draft::DraftQuery::Track {
                    track_id: TrackId::new(id)
                }),
                "{asked}"
            );
        }
    }

    /// A host whose files are the ones named here, each this long.
    struct Files(Vec<(&'static str, i64)>);

    impl Media for Files {
        fn probe(&mut self, path: &str) -> Result<MediaInfo, String> {
            self.0
                .iter()
                .find(|(known, _)| *known == path)
                .map(|(_, duration_us)| MediaInfo {
                    kind: "video".to_owned(),
                    duration_us: *duration_us,
                    width: 1920,
                    height: 1080,
                    streams: vec!["video".to_owned()],
                    animations: Vec::new(),
                })
                .ok_or_else(|| format!("{path}: No such file or directory"))
        }
    }

    /// Every file is a 3D model that is taller than it is wide, with two
    /// animations. What was kept and let go is noted.
    #[derive(Default)]
    struct Models {
        kept: Vec<(String, bool)>,
        let_go: Vec<String>,
    }

    impl Media for Models {
        fn probe(&mut self, path: &str) -> Result<MediaInfo, String> {
            let mut animations = vec![("Walk".to_owned(), 1_200_000), ("Run".to_owned(), 700_000)];
            if path.contains("many") {
                animations.push(("Jump".to_owned(), 500_000));
            }
            Ok(MediaInfo {
                kind: if path.contains("film") {
                    "video".to_owned()
                } else {
                    "model".to_owned()
                },
                duration_us: 3_000_000,
                width: 500,
                height: 1000,
                streams: Vec::new(),
                animations,
            })
        }

        fn keep_model(&mut self, path: &str, dry_run: bool) -> Result<super::KeptModel, String> {
            if path.contains("broken") {
                return Err("a file it names is missing".to_owned());
            }
            self.kept.push((path.to_owned(), dry_run));
            Ok(super::KeptModel {
                path: "Resources/robot.glb".to_owned(),
                new: !dry_run,
            })
        }

        fn let_go(&mut self, stored: &str) {
            self.let_go.push(stored.to_owned());
        }
    }

    #[test]
    fn a_model_is_taken_as_one_glb_file_of_the_size_the_file_has() {
        let check = |request: serde_json::Value| {
            let mut requests = [serde_json::from_value::<Request>(request).unwrap()];
            let mut wrote = Vec::new();
            super::check_imports(&mut Models::default(), &mut requests, false, &mut wrote)
                .map(|_| (requests[0].clone(), wrote))
        };
        let import = |path: &str| {
            check(serde_json::json!({"op": "import", "medium": {"video": {
                "id": "m", "type": "video", "path": path, "width": 1920, "height": 1080}}}))
        };
        let (
            Request::Import {
                medium: cutlass_session::ImportedMedium::Video(video),
            },
            wrote,
        ) = import(full!("/media/robot.GLB")).unwrap()
        else {
            panic!("the import became another request");
        };
        assert_eq!(video.path, full!("/media/robot.GLB"));
        assert!(wrote.is_empty());
        assert_eq!(video.kind, "model");
        assert_eq!((video.width, video.height), (500, 1000));
        assert_eq!(video.duration.0, 3_000_000);
        assert!(!video.has_audio);
        let link = |path: &str| {
            check(
                serde_json::json!({"op": "link_media", "material_id": "m", "path": path,
                "width": 1920, "height": 1080, "duration": 9_000_000}),
            )
        };
        let (Request::LinkMedia { width, height, .. }, _) =
            link(full!("/media/robot.glb")).unwrap()
        else {
            panic!("the link became another request");
        };
        assert_eq!((width, height), (500, 1000));
        // Any other file is put in the project as one.
        for path in [
            full!("/media/robot.gltf"),
            full!("/media/robot"),
            full!("/media/robot.mp4"),
        ] {
            for taken in [import(path), link(path)] {
                let (request, wrote) = taken.unwrap();
                let request = serde_json::to_string(&request).unwrap();
                assert!(
                    request.contains(r#""path":"Resources/robot.glb""#),
                    "{request}"
                );
                assert_eq!(wrote, ["Resources/robot.glb"]);
            }
        }
        for refused in [
            import(full!("/media/broken.gltf")),
            link(full!("/media/broken.gltf")),
        ] {
            let why = refused.unwrap_err().to_string();
            assert!(why.contains("request 0"), "{why}");
            assert!(why.contains("a file it names is missing"), "{why}");
        }
        let sound = check(serde_json::json!({"op": "import", "medium": {"audio": {
            "id": "a", "path": full!("/media/robot.glb")}}}));
        let reverse = check(serde_json::json!({"op": "set_reverse", "segment_id": "c",
            "reverse": true, "path": full!("/media/robot.glb")}));
        for refused in [sound, reverse] {
            let why = refused.unwrap_err().to_string();
            assert!(why.contains("no sound or footage"), "{why}");
        }
    }

    /// A registry whose files are all 3D models.
    fn models(temp: &Temp) -> ModelRegistry {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        Registry::new(
            DraftTools::new(Session::open(draft)),
            SettingsTool::open(temp.file()).unwrap(),
            CountPlayer::default(),
            Models::default(),
            Talk::scripted(),
            Search::fixed(),
            (
                Pack::default(),
                Exporter::default(),
                Runner::json(),
                Gate::refuse(),
                McpClient::new(CountMcp::ready()),
                Follow::default(),
            ),
        )
    }

    type ModelRegistry =
        Registry<CountPlayer, Models, Talk, Search, Pack, Exporter, Runner, Gate, CountMcp, Follow>;

    fn send(
        registry: &mut ModelRegistry,
        dry_run: bool,
        requests: serde_json::Value,
    ) -> Result<String, String> {
        let revision = registry.draft.session().revision();
        let input = serde_json::json!({
            "expected_revision": revision, "dry_run": dry_run, "requests": requests});
        let call = registry.parse("draft.apply", &input.to_string()).unwrap();
        registry.invoke(call).map_err(|error| error.to_string())
    }

    #[test]
    fn a_model_packed_for_an_edit_that_is_refused_goes_again() {
        let temp = Temp::new();
        let mut registry = models(&temp);
        let import = serde_json::json!({"op": "import",
            "medium": {"video": {"id": "m", "path": full!("/media/robot.gltf")}}});
        let gone = serde_json::json!({"op": "remove", "segment_id": "nobody"});
        send(&mut registry, false, serde_json::json!([import, gone])).unwrap_err();
        assert_eq!(registry.media.let_go, ["Resources/robot.glb"]);
        // One that fails its own check takes the ones before it along.
        let broken = serde_json::json!({"op": "import",
            "medium": {"video": {"id": "n", "path": full!("/media/broken.gltf")}}});
        send(&mut registry, false, serde_json::json!([import, broken])).unwrap_err();
        assert_eq!(registry.media.let_go.len(), 2);
        // Trying it out writes nothing, so nothing goes.
        send(&mut registry, true, serde_json::json!([import])).unwrap();
        assert!(registry.media.kept.last().unwrap().1);
        send(&mut registry, false, serde_json::json!([import])).unwrap();
        assert_eq!(registry.media.let_go.len(), 2);
        let draft = registry.draft.session().draft();
        assert_eq!(draft.materials.videos[0].path, "Resources/robot.glb");
        assert!(draft.materials.videos[0].is_model());
    }

    #[test]
    fn an_animation_the_file_lacks_is_refused_with_the_ones_it_has() {
        let temp = Temp::new();
        let mut registry = models(&temp);
        let set = |animation: serde_json::Value| serde_json::json!({"op": "set_model", "segment_id": "a", "animation": animation});
        // In the same call as the import, and in one after it.
        let bring = |last: serde_json::Value| {
            serde_json::json!([
                {"op": "import", "medium": {"video": {"id": "m", "path": full!("/media/robot.glb")}}},
                {"op": "place", "track_id": "main", "segment": {"id": "a", "material_id": "m",
                    "target_timerange": {"start": 0, "duration": 3_000_000}}},
                last,
            ])
        };
        let why = send(&mut registry, false, bring(set(2.into()))).unwrap_err();
        assert!(
            why.contains(
                "request 2 set_model: robot.glb has no animation 2; it has 2 animations: \
                 0 \"Walk\" 1200000, 1 \"Run\" 700000"
            ),
            "{why}"
        );
        assert!(registry.draft.session().draft().materials.videos.is_empty());
        send(&mut registry, false, bring(set(1.into()))).unwrap();
        for wrong in [2, 4_000_000_000_u32] {
            let why = send(&mut registry, false, serde_json::json!([set(wrong.into())]));
            assert!(why.unwrap_err().contains("has no animation"));
        }
        for right in [0.into(), 1.into(), "none".into()] {
            send(&mut registry, false, serde_json::json!([set(right)])).unwrap();
        }
    }

    /// Imports `path` as the material `id`.
    fn bring(id: &str, path: &str) -> serde_json::Value {
        serde_json::json!({"op": "import", "medium": {"video": {"id": id, "path": path}}})
    }

    /// Puts the material `id` on the timeline as a clip of the same name.
    fn put(id: &str) -> serde_json::Value {
        serde_json::json!({"op": "place", "track_id": "main", "segment": {
            "id": id, "material_id": id,
            "target_timerange": {"start": 0, "duration": 3_000_000}}})
    }

    fn play(id: &str, animation: u32) -> serde_json::Value {
        serde_json::json!({"op": "set_model", "segment_id": id, "animation": animation})
    }

    #[test]
    fn an_animation_is_looked_for_in_the_file_the_clip_plays_by_then() {
        for replace in ["replace_media", "replace_media_everywhere"] {
            let temp = Temp::new();
            let mut registry = models(&temp);
            let mut films = models(&temp);
            let (few, many) = (
                bring("few", full!("/media/few.glb")),
                bring("many", full!("/media/many.glb")),
            );
            let film = bring("film", full!("/media/film.mp4"));
            let start = serde_json::json!([few, many, put("few")]);
            send(&mut registry, false, start).unwrap();
            let start = serde_json::json!([few, film, put("film")]);
            send(&mut films, false, start).unwrap();
            let swap = |clip: &str, to: &str| serde_json::json!({"op": replace, "segment_id": clip, "material_id": to});
            // The file it goes to has the number, and the one it had does not.
            let there = serde_json::json!([swap("few", "many"), play("few", 2)]);
            send(&mut registry, true, there.clone()).unwrap();
            send(&mut registry, false, there).unwrap();
            // And the other way round.
            let back = serde_json::json!([swap("few", "few"), play("few", 2)]);
            let why = send(&mut registry, false, back).unwrap_err();
            assert!(
                why.contains("request 1 set_model: few.glb has no animation 2"),
                "{why}"
            );
            // A clip that was a film until then.
            let filmed = serde_json::json!([swap("film", "few"), play("film", 2)]);
            let why = send(&mut films, false, filmed).unwrap_err();
            assert!(why.contains("few.glb has no animation 2"), "{why}");
        }
    }

    #[test]
    fn an_animation_is_looked_for_behind_a_cut_and_a_new_link_of_the_same_call() {
        let temp = Temp::new();
        let mut registry = models(&temp);
        let start = serde_json::json!([bring("few", full!("/media/few.glb")), put("few")]);
        send(&mut registry, false, start).unwrap();
        let split = serde_json::json!({
            "op": "split", "segment_id": "few", "at": 1_000_000, "right_id": "late"});
        let cut = |number: u32| serde_json::json!([split, play("late", number)]);
        let why = send(&mut registry, false, cut(2)).unwrap_err();
        assert!(why.contains("few.glb has no animation 2"), "{why}");
        send(&mut registry, true, cut(1)).unwrap();
        let link = serde_json::json!({"op": "link_media", "material_id": "few",
            "path": full!("/media/many.glb"), "width": 0, "height": 0, "duration": 3_000_000});
        let linked = serde_json::json!([link, split, play("late", 2)]);
        send(&mut registry, false, linked).unwrap();
        // A clip that is not there is the session's to refuse.
        let why = send(&mut registry, false, serde_json::json!([play("gone", 9)])).unwrap_err();
        assert!(!why.contains("has no animation"), "{why}");
    }

    #[test]
    fn a_dry_run_looks_for_an_animation_in_the_file_it_was_given() {
        let temp = Temp::new();
        let mut registry = models(&temp);
        // Both would be kept under one name.
        let both = |first: u32, second: u32| {
            let mut later = put("many");
            later["segment"]["target_timerange"]["start"] = 3_000_000.into();
            serde_json::json!([
                bring("few", full!("/media/few/robot.gltf")),
                bring("many", full!("/media/many/robot.gltf")),
                put("few"),
                later,
                play("few", first),
                play("many", second),
            ])
        };
        send(&mut registry, true, both(1, 2)).unwrap();
        for (first, second, at) in [(2, 2, 4), (1, 3, 5)] {
            let why = send(&mut registry, true, both(first, second)).unwrap_err();
            assert!(why.contains(&format!("request {at} set_model")), "{why}");
        }
    }

    #[test]
    fn a_probed_model_lists_its_animations_by_number_name_and_length() {
        let temp = Temp::new();
        let mut registry = models(&temp);
        let call = registry
            .parse("media.probe", full!("/media/robot.glb"))
            .unwrap();
        assert_eq!(
            registry.invoke(call).unwrap(),
            "type=model duration=3000000 width=500 height=1000 2 animations: \
             0 \"Walk\" 1200000, 1 \"Run\" 700000"
        );
        let mut info = Models::default().probe("").unwrap();
        info.animations = vec![(format!("a\nb\"{}", "é".repeat(90)), 5)];
        let said = super::format_probe(&info);
        assert!(said.contains("1 animation: 0 \"a\\nb\\\"é"), "{said}");
        assert_eq!(said.matches('é').count(), 56, "{said}");
        assert_eq!(said.lines().count(), 1);
        info.animations = vec![("Turn".to_owned(), 1); 45];
        let said = super::format_probe(&info);
        assert!(said.contains("45 animations: "), "{said}");
        assert!(said.ends_with("39 \"Turn\" 1, and 5 more"), "{said}");
        info.animations.clear();
        assert!(super::format_probe(&info).ends_with("height=1000 no animations"));
    }

    #[test]
    fn an_import_of_a_file_that_is_not_there_or_is_shorter_is_refused() {
        let temp = Temp::new();
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut registry = Registry::new(
            DraftTools::new(Session::open(draft)),
            SettingsTool::open(temp.file()).unwrap(),
            CountPlayer::default(),
            Files(vec![(full!("/media/real.mp4"), 8_000_000)]),
            Talk::scripted(),
            Search::fixed(),
            (
                Pack::default(),
                Exporter::default(),
                Runner::json(),
                Gate::refuse(),
                McpClient::new(CountMcp::ready()),
                Follow::default(),
            ),
        );
        let mut import = |path: &str, duration: i64, dry_run: bool| {
            registry.run_tool(&ToolCall {
                id: "i".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: serde_json::json!({
                    "expected_revision": 0,
                    "dry_run": dry_run,
                    "requests": [
                        {"op": "set_project_name", "name": "n"},
                        {"op": "import", "medium": {"video": {
                            "id": "m", "type": "video", "path": path,
                            "width": 1920, "height": 1080, "duration": duration}}},
                    ],
                })
                .to_string(),
            })
        };
        let ghost = import(full!("/media/ghost.mp4"), 8_000_000, false);
        assert!(ghost.is_error);
        assert!(
            ghost.content.contains("request 1 import"),
            "{}",
            ghost.content
        );
        assert!(ghost.content.contains("media.probe"), "{}", ghost.content);
        // A dry run is checked the same way.
        assert!(import(full!("/media/ghost.mp4"), 8_000_000, true).is_error);
        let long = import(full!("/media/real.mp4"), 60_000_000, false);
        assert!(long.is_error);
        assert!(long.content.contains("8000000 long"), "{}", long.content);
        // The file's own length, a frame of rounding, and a material with
        // no file at all are taken.
        assert!(!import(full!("/media/real.mp4"), 8_050_000, true).is_error);
        assert!(!import("", 5_000_000, true).is_error);
        let real = import(full!("/media/real.mp4"), 8_000_000, false);
        assert_eq!(real.content, "revision=1 committed=true");
        // A material linked to a file again is held to the same, and so is
        // a reversed copy named for a clip.
        let mut dry = |request: serde_json::Value| {
            registry.run_tool(&ToolCall {
                id: "f".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: serde_json::json!({
                    "expected_revision": 1,
                    "dry_run": true,
                    "requests": [request],
                })
                .to_string(),
            })
        };
        let link = |path: &str, duration: i64| {
            serde_json::json!({"op": "link_media", "material_id": "m", "path": path,
                "width": 1920, "height": 1080, "duration": duration})
        };
        let ghost = dry(link(full!("/media/ghost.mp4"), 8_000_000));
        assert!(ghost.is_error);
        assert!(
            ghost
                .content
                .contains("request 0 link_media: the file cannot be read"),
            "{}",
            ghost.content
        );
        let long = dry(link(full!("/media/real.mp4"), 60_000_000));
        assert!(long.is_error);
        assert!(long.content.contains("8000000 long"), "{}", long.content);
        let near = dry(link("real.mp4", 8_000_000));
        assert!(near.content.contains("not a full path"), "{}", near.content);
        let linked = dry(link(full!("/media/real.mp4"), 8_000_000));
        assert!(!linked.is_error, "{}", linked.content);
        let reverse = |path: &str| {
            serde_json::json!({"op": "set_reverse", "segment_id": "no clip", "reverse": true,
                "path": path})
        };
        let ghost = dry(reverse(full!("/media/ghost.mp4")));
        assert!(
            ghost
                .content
                .contains("request 0 set_reverse: the file cannot be read"),
            "{}",
            ghost.content
        );
        // With no copy named there is no file to look at: the request goes
        // on to the session, which has no such clip.
        let own = dry(reverse(""));
        assert!(own.is_error);
        assert!(!own.content.contains("cannot be read"), "{}", own.content);
        let copy = dry(reverse(full!("/media/real.mp4")));
        assert!(!copy.content.contains("cannot be read"), "{}", copy.content);
    }

    /// An import that leaves out its type, size and length takes the
    /// file's, as the probe reads them; one that states them keeps its own.
    /// A build that read a file's length with another tool gave the
    /// container's, longer than the picture, and every clip after it was
    /// lost with the refused combo.
    #[test]
    fn an_import_that_leaves_its_facts_out_takes_the_files() {
        let temp = Temp::new();
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut registry = Registry::new(
            DraftTools::new(Session::open(draft)),
            SettingsTool::open(temp.file()).unwrap(),
            CountPlayer::default(),
            Files(vec![(full!("/media/real.mp4"), 5_833_333)]),
            Talk::scripted(),
            Search::fixed(),
            (
                Pack::default(),
                Exporter::default(),
                Runner::json(),
                Gate::refuse(),
                McpClient::new(CountMcp::ready()),
                Follow::default(),
            ),
        );
        let mut apply = |revision: u64, medium: serde_json::Value| {
            registry.run_tool(&ToolCall {
                id: "i".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: serde_json::json!({
                    "expected_revision": revision,
                    "requests": [{"op": "import", "medium": medium}],
                })
                .to_string(),
            })
        };
        let bare = apply(
            0,
            serde_json::json!({"video": {"id": "m-bare", "path": full!("/media/real.mp4")}}),
        );
        assert_eq!(bare.content, "revision=1 committed=true");
        let stated = apply(
            1,
            serde_json::json!({"video": {"id": "m-own", "type": "photo",
                "path": full!("/media/real.mp4"), "width": 640, "height": 360,
                "duration": 2_000_000}}),
        );
        assert_eq!(stated.content, "revision=2 committed=true");
        // A stated length past the file's is still refused, and says how
        // to take the file's instead.
        let long = apply(
            2,
            serde_json::json!({"video": {"id": "m-long", "path": full!("/media/real.mp4"),
                "duration": 5_943_000}}),
        );
        assert!(long.is_error);
        assert!(
            long.content.contains("leave duration out"),
            "{}",
            long.content
        );
        // One with a length stated, and sound it does not have.
        let claimed = apply(
            2,
            serde_json::json!({"video": {"id": "m-claimed", "path": full!("/media/real.mp4"),
                "duration": 2_000_000, "has_audio": true}}),
        );
        assert!(!claimed.is_error, "{}", claimed.content);
        let videos = &registry.draft.session().draft().materials.videos;
        let bare = videos.iter().find(|video| video.id.as_str() == "m-bare");
        let bare = bare.expect("imported");
        assert_eq!(bare.kind, "video");
        assert_eq!((bare.width, bare.height), (1920, 1080));
        assert_eq!(bare.duration.0, 5_833_333);
        // The test host's files have no sound stream.
        assert!(!bare.has_audio && bare.no_sound);
        let own = videos.iter().find(|video| video.id.as_str() == "m-own");
        let own = own.expect("imported");
        assert_eq!(own.kind, "photo");
        assert_eq!((own.width, own.height), (640, 360));
        assert_eq!(own.duration.0, 2_000_000);
        // A still has no sound to speak of.
        assert!(!own.no_sound);
        assert!(!videos.iter().any(|video| video.id.as_str() == "m-long"));
        let claimed = videos.iter().find(|video| video.id.as_str() == "m-claimed");
        let claimed = claimed.expect("imported");
        assert!(!claimed.has_audio && claimed.no_sound);
    }

    #[test]
    fn a_seek_past_the_end_an_unknown_clip_to_track_and_an_empty_search_say_so() {
        let temp = Temp::new();
        let mut registry = open_draft(&temp, Gate::refuse(), tracked_draft());
        let run = |registry: &mut TestRegistry, name: &str, arguments: &str| {
            registry.run_tool(&ToolCall {
                id: "1".to_owned(),
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            })
        };
        // The clips of this draft end at two seconds.
        assert!(!run(&mut registry, "player.seek", "2000000").is_error);
        let past = run(&mut registry, "player.seek", "2000001");
        assert!(
            past.is_error && past.content.contains("0 to 2000000"),
            "{}",
            past.content
        );
        assert!(run(&mut registry, "player.seek", "-1").is_error);
        assert_eq!(registry.player.seek, 1);
        // A clip that is not there is said before any tracking runs.
        let ghost = run(
            &mut registry,
            "track.start",
            r#"{"target":"v","at_us":500000,"box":[-0.2,0.2,0.2,-0.2],"followers":["ghost"]}"#,
        );
        assert!(ghost.is_error);
        assert!(
            ghost.content.contains("no clip has the id ghost"),
            "{}",
            ghost.content
        );
        assert!(registry.tracking.asks.is_empty());
        registry.catalog.ids.clear();
        let none = run(&mut registry, "catalog.search", "blur filter");
        assert!(!none.is_error);
        assert!(none.content.contains("nothing matches"), "{}", none.content);
    }

    #[test]
    fn player_does_not_push_undo() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        assert!(matches!(
            registry.parse("player.seek", "5").unwrap(),
            Invocation::PlayerSeek { time_us: 5 }
        ));
        assert!(matches!(
            registry.parse("player.play", "").unwrap(),
            Invocation::PlayerPlay
        ));
        assert!(matches!(
            registry.parse("player.pause", "  ").unwrap(),
            Invocation::PlayerPause
        ));
        assert_eq!(
            registry
                .invoke(Invocation::PlayerSeek { time_us: 5 })
                .unwrap(),
            "ok"
        );
        assert_eq!(registry.invoke(Invocation::PlayerPlay).unwrap(), "ok");
        assert_eq!(registry.invoke(Invocation::PlayerPause).unwrap(), "ok");
        assert_eq!(registry.player.seek, 1);
        assert_eq!(registry.player.play, 1);
        assert_eq!(registry.player.pause, 1);
        assert_eq!(registry.player.time_us, 5);
        assert_eq!(registry.draft.session().revision(), 0);
        assert!(matches!(
            registry.invoke(Invocation::DraftUndo { expected: 0 }),
            Err(ToolError::Draft(DraftError::EmptyUndo))
        ));
    }

    #[test]
    fn a_look_answers_with_the_frames_picture_and_moves_nothing() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let run = |registry: &mut TestRegistry, name: &str, arguments: &str| {
            registry.run_tool(&ToolCall {
                id: "l".to_owned(),
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            })
        };
        registry
            .draft
            .apply(ApplyInput {
                expected_revision: 0,
                requests: vec![place()],
                mode: ApplyMode::Commit,
                request_id: None,
            })
            .unwrap();
        let picture = crate::Picture::jpeg(b"frame");
        registry.player.time_us = 250_000;
        registry.player.frame = Some(super::Frame {
            time_us: 0,
            width: 853,
            height: 480,
            picture: picture.clone(),
            missing: String::new(),
        });
        // No input is the playhead; a time is that time.
        assert!(matches!(
            registry.parse("player.look", "  ").unwrap(),
            Invocation::PlayerLook {
                time_us: None,
                short_side: None
            }
        ));
        assert!(matches!(
            registry.parse("player.look", "500000").unwrap(),
            Invocation::PlayerLook {
                time_us: Some(500_000),
                short_side: None
            }
        ));
        // A size asks for a larger picture, before or after the time.
        for (asked, time_us, short_side) in [
            ("500000 size=1080", Some(500_000), Some(1080)),
            ("size=720 500000", Some(500_000), Some(720)),
            ("size=canvas", None, Some(u32::MAX)),
            ("size=CANVAS 0", Some(0), Some(u32::MAX)),
        ] {
            assert_eq!(
                registry.parse("player.look", asked).unwrap(),
                Invocation::PlayerLook {
                    time_us,
                    short_side
                },
                "{asked}"
            );
        }
        for refused in [
            "size=15",
            "size=4321",
            "size=big",
            "size=",
            "size=720 size=1080",
            "1 2",
            "soon",
        ] {
            assert!(registry.parse("player.look", refused).is_err(), "{refused}");
        }
        let here = run(&mut registry, "player.look", "");
        assert!(!here.is_error, "{}", here.content);
        assert_eq!(
            here.content,
            "frame at 250000, 853x480: the picture is with this result"
        );
        assert_eq!(here.picture, Some(picture.clone()));
        // The clip's last moment and its end are both in range.
        let there = run(&mut registry, "player.look", "1000000");
        assert_eq!(
            there.content,
            "frame at 1000000, 853x480: the picture is with this result"
        );
        assert_eq!(there.picture, Some(picture.clone()));
        assert_eq!(
            registry.player.looks,
            [(None, None), (Some(1_000_000), None)]
        );
        // The size asked for reaches the host.
        let large = run(&mut registry, "player.look", "1000000 size=1080");
        assert!(!large.is_error, "{}", large.content);
        assert_eq!(
            registry.player.looks.last(),
            Some(&(Some(1_000_000), Some(1080)))
        );
        // Looking is not seeking, and not an edit.
        assert_eq!(registry.player.seek, 0);
        assert_eq!(registry.draft.session().revision(), 1);

        // What the picture lacks is said with it.
        if let Some(frame) = &mut registry.player.frame {
            frame.missing = "1 effect clip is not in the picture (fx): no GPU".to_owned();
        }
        let lacking = run(&mut registry, "player.look", "0");
        assert_eq!(
            lacking.content,
            "frame at 0, 853x480: the picture is with this result. \
             1 effect clip is not in the picture (fx): no GPU"
        );

        // A time off the timeline, and words, are refused before the host
        // draws; the call after a look carries no picture.
        for bad in ["-1", "1000001", "now", "1 2"] {
            let refused = run(&mut registry, "player.look", bad);
            assert!(refused.is_error, "{bad}");
            assert_eq!(refused.picture, None, "{bad}");
        }
        assert_eq!(registry.player.looks.len(), 4);
        let late = run(&mut registry, "player.look", "1000001");
        assert!(
            late.content
                .contains("player.look takes a time from 0 to 1000000"),
            "{}",
            late.content
        );
        let plain = run(&mut registry, "draft.query", "project");
        assert_eq!(plain.picture, None);
    }

    #[test]
    fn a_host_that_draws_no_frame_and_a_picture_too_large_are_errors() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let look = ToolCall {
            id: "l".to_owned(),
            name: "player.look".to_owned(),
            arguments: String::new(),
        };
        let none = registry.run_tool(&look);
        assert!(none.is_error);
        assert_eq!(none.content, "no screen");
        assert_eq!(none.picture, None);
        registry.player.frame = Some(super::Frame {
            time_us: 0,
            width: 1,
            height: 1,
            picture: crate::Picture {
                media_type: "image/jpeg".to_owned(),
                data: "A".repeat(crate::PICTURE_LIMIT + 1),
            },
            missing: String::new(),
        });
        let large = registry.run_tool(&look);
        assert!(large.is_error);
        assert_eq!(large.content, "the frame's picture is too large to send");
        assert_eq!(large.picture, None);

        // A host that leaves the trait's own answer says it cannot draw.
        struct Still;
        impl Player for Still {
            fn seek(&mut self, _time_us: i64) -> Result<(), String> {
                Ok(())
            }
            fn play(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn pause(&mut self) -> Result<(), String> {
                Ok(())
            }
        }
        assert_eq!(
            Still.look(None, None).unwrap_err(),
            "this host cannot draw a frame"
        );
    }

    #[test]
    fn media_probe_uses_the_injected_trait() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let call = registry
            .parse("media.probe", full!("/m/my clip.mov"))
            .unwrap();
        let text = registry.invoke(call).unwrap();
        assert_eq!(
            text,
            "type=video duration=1500000 width=1280 height=720 streams=video,audio"
        );
        assert_eq!(registry.media.calls, 1);
        assert_eq!(registry.media.path, full!("/m/my clip.mov"));
        assert_eq!(registry.draft.session().revision(), 0);
    }

    #[test]
    fn media_probe_leaves_out_a_type_the_host_cannot_name() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        registry.media.info.kind = String::new();
        let call = registry.parse("media.probe", full!("/m/clip.mov")).unwrap();
        assert_eq!(
            registry.invoke(call).unwrap(),
            "duration=1500000 width=1280 height=720 streams=video,audio"
        );
    }

    #[test]
    fn a_path_not_from_the_root_is_refused() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let refused = |result: Result<Invocation, ToolError>| match result {
            Err(ToolError::BadArguments(text)) => text,
            other => panic!("{other:?}"),
        };
        assert!(refused(registry.parse("media.probe", "clip.mov")).contains("not a full path"));
        assert!(
            refused(registry.parse("export.start", "new out/cut.mp4")).contains("not a full path")
        );
        let import = r#"{"expected_revision":0,"requests":[{"op":"import","medium":{"video":
            {"id":"m","type":"video","path":"clip.mov","width":1280,"height":720,
            "duration":1000000,"has_audio":true}}}]}"#;
        let text = registry
            .invoke(registry.parse("draft.apply", import).unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            text.contains("request 0 import: clip.mov is not a full path"),
            "{text}"
        );
        assert_eq!(registry.media.calls, 0, "nothing was probed");
        let link = r#"{"expected_revision":0,"requests":[{"op":"link_media",
            "material_id":"m","path":"moved.mov","width":1280,"height":720,"duration":1000000}]}"#;
        let text = registry
            .invoke(registry.parse("draft.apply", link).unwrap())
            .unwrap_err()
            .to_string();
        assert!(text.contains("request 0 link_media: moved.mov"), "{text}");
        assert_eq!(registry.draft.session().revision(), 0);
    }

    /// A video clip "a" on main, and the audio clip "song" on its own lane
    /// from 1 s for ten seconds, playing its file from 2 s.
    fn with_song(temp: &Temp) -> TestRegistry {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        draft
            .materials
            .videos
            .push(cutlass_model::MaterialVideo::new("media"));
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 1_000_000)));
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: cutlass_model::MaterialId::new("song-file"),
            path: "/song.wav".to_owned(),
            duration: Micros(20_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
        let mut song = Segment::new("song", "song-file", TimeRange::new(1_000_000, 10_000_000));
        song.source_range = Some(TimeRange::new(2_000_000, 10_000_000));
        let mut sound = cutlass_model::Track::main("sound");
        sound.kind = cutlass_model::TrackType::Audio;
        sound.segments.push(song);
        draft.tracks.push(sound);
        open_draft(temp, Gate::refuse(), draft)
    }

    #[test]
    fn beats_mark_marks_the_found_beats_once_as_one_undo_step() {
        let temp = Temp::new();
        let mut registry = with_song(&temp);
        // A beat on one already kept, and one past what the clip plays,
        // are left out.
        registry.speech.beats = Ok(vec![2_100_000, 2_500_000, 2_520_000, 13_000_000, 3_000_000]);
        let call = registry.parse("beats.mark", "song").unwrap();
        assert_eq!(
            call,
            Invocation::BeatsMark {
                segment_id: SegmentId::new("song")
            }
        );
        let marked = registry.invoke(call.clone()).unwrap();
        assert_eq!(
            marked,
            "revision=1 found=5 marked=3 beats_us=1100000,1500000,2000000"
        );
        assert_eq!(registry.speech.beats_asked, [SegmentId::new("song")]);
        // Asked again, nothing new is marked and the draft does not move.
        let again = registry.invoke(call).unwrap();
        assert_eq!(
            again,
            "revision=1 found=5 marked=0 beats_us=1100000,1500000,2000000"
        );
        registry
            .invoke(registry.parse("draft.undo", "1").unwrap())
            .unwrap();
        let draft = registry.draft.session().draft();
        let song = &draft.tracks[1].segments[0];
        assert!(
            cutlass_model::segment_beats(&draft.materials, song)
                .map(cutlass_model::user_beats)
                .unwrap_or_default()
                .is_empty()
        );
    }

    #[test]
    fn beats_mark_refuses_a_clip_that_is_not_audio_before_it_asks_the_host() {
        let temp = Temp::new();
        let mut registry = with_song(&temp);
        let missing = registry
            .invoke(registry.parse("beats.mark", "nothing").unwrap())
            .unwrap_err()
            .to_string();
        assert!(missing.contains("no clip has the id nothing"), "{missing}");
        let video = registry
            .invoke(registry.parse("beats.mark", "a").unwrap())
            .unwrap_err()
            .to_string();
        assert!(video.contains("not on an audio lane"), "{video}");
        assert!(registry.parse("beats.mark", " ").is_err());
        assert!(registry.speech.beats_asked.is_empty());
        registry.speech.beats = Err("the Auto beats model is not on this machine".to_owned());
        assert!(matches!(
            registry.invoke(registry.parse("beats.mark", "song").unwrap()),
            Err(ToolError::Host(error)) if error == "the Auto beats model is not on this machine"
        ));
        assert_eq!(registry.draft.session().revision(), 0);
    }

    /// `voice.start` takes a voice and a speed before the words, and a
    /// host with no text to speech says where to find it.
    #[test]
    fn voice_start_reads_its_voice_speed_and_words() {
        use super::SayAsk;
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let said = |registry: &TestRegistry, arguments: &str| match registry
            .parse("voice.start", arguments)
        {
            Ok(Invocation::VoiceStart(ask)) => Some(ask),
            _ => None,
        };
        assert_eq!(
            said(
                &registry,
                "speed=1.2 voice=bf_emma \"Hello there, speed=fast.\""
            ),
            Some(SayAsk {
                text: "Hello there, speed=fast.".to_owned(),
                voice: "bf_emma".to_owned(),
                speed: Some(1.2),
            })
        );
        assert_eq!(
            said(&registry, "Just words"),
            Some(SayAsk {
                text: "Just words".to_owned(),
                ..SayAsk::default()
            })
        );
        for refused in ["", "voice=af_heart", "speed=9 Hi", "speed=x Hi"] {
            assert!(said(&registry, refused).is_none(), "{refused}");
        }
        let error = registry
            .invoke(registry.parse("voice.start", "Hi").unwrap())
            .unwrap_err();
        assert!(error.to_string().contains("Text to speech tab"), "{error}");
    }

    #[test]
    fn audio_normalize_measures_each_clip_and_stores_its_gain_as_one_undo_step() {
        let temp = Temp::new();
        let mut registry = with_song(&temp);
        let call = registry
            .parse("audio.normalize", "song a lufs=-16")
            .unwrap();
        assert_eq!(
            call,
            Invocation::AudioNormalize {
                segment_ids: vec![SegmentId::new("song"), SegmentId::new("a")],
                target: -16.0,
            }
        );
        let said = registry.invoke(call).unwrap();
        assert_eq!(
            said,
            "revision=1 target=-16\nsong lufs=-20.0 gain_db=4.00\na lufs=-20.0 gain_db=4.00"
        );
        assert_eq!(
            registry.speech.loudness_asked,
            [SegmentId::new("song"), SegmentId::new("a")]
        );
        let draft = registry.draft.session().draft();
        assert_eq!(
            draft.tracks[1].segments[0].normalize,
            Some(cutlass_model::Normalize::new(-16.0, 4.0))
        );
        registry
            .invoke(registry.parse("draft.undo", "1").unwrap())
            .unwrap();
        let draft = registry.draft.session().draft();
        assert!(
            draft
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .all(|segment| segment.normalize.is_none())
        );
        // The default target, and a gain past what a clip stores held to it.
        registry.speech.loudness = Ok(-70.0);
        let call = registry.parse("audio.normalize", "\"song\"").unwrap();
        assert_eq!(
            call,
            Invocation::AudioNormalize {
                segment_ids: vec![SegmentId::new("song")],
                target: -14.0,
            }
        );
        let said = registry.invoke(call).unwrap();
        assert!(said.ends_with("song lufs=-70.0 gain_db=30.00"), "{said}");
    }

    #[test]
    fn audio_normalize_refuses_before_it_stores_anything() {
        let temp = Temp::new();
        let mut registry = with_song(&temp);
        for bad in [
            "",
            "lufs=-14",
            "song lufs=0",
            "song lufs=-14 lufs=-16",
            "song lufs=loud",
        ] {
            assert!(registry.parse("audio.normalize", bad).is_err(), "{bad}");
        }
        let missing = registry
            .invoke(registry.parse("audio.normalize", "song nothing").unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            missing.contains("no clip on the timeline has the id nothing"),
            "{missing}"
        );
        registry.speech.loudness = Err("too quiet".to_owned());
        assert!(matches!(
            registry.invoke(registry.parse("audio.normalize", "song").unwrap()),
            Err(ToolError::Host(error)) if error == "song: too quiet"
        ));
        assert_eq!(registry.draft.session().revision(), 0);
        assert!(
            registry.draft.session().draft().tracks[1].segments[0]
                .normalize
                .is_none()
        );
    }

    #[test]
    fn speech_poll_ignores_a_stale_revision() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        assert!(matches!(
            registry.invoke(Invocation::SpeechPoll {
                job_id: "missing".to_owned(),
            }),
            Err(ToolError::SpeechUnknown { job_id }) if job_id == "missing"
        ));
        assert_eq!(registry.speech.polls, 0);
        let started = registry
            .invoke(registry.parse("speech.start", "10 20").unwrap())
            .unwrap();
        assert_eq!(started, "job=job-1 revision=0");
        assert_eq!(registry.speech.starts, 1);
        assert_eq!(registry.speech.start_us, 10);
        assert_eq!(registry.speech.duration_us, 20);
        assert!(registry.speech.model.is_empty() && registry.speech.language.is_empty());
        let asked = registry
            .parse(
                "speech.start",
                "10 20 language=fr model=whisper-large-v3-turbo",
            )
            .unwrap();
        assert_eq!(
            asked,
            Invocation::SpeechStart(HearAsk {
                start_us: 10,
                duration_us: 20,
                model: "whisper-large-v3-turbo".to_owned(),
                language: "fr".to_owned(),
            })
        );
        let ready = registry
            .invoke(Invocation::SpeechPoll {
                job_id: "job-1".to_owned(),
            })
            .unwrap();
        assert_eq!(ready, "words=hello from speech");
        // A job still listening is pending, and its jobs carry on into the
        // next registry a host builds.
        registry.speech.words.clear();
        let pending = registry
            .invoke(Invocation::SpeechPoll {
                job_id: "job-1".to_owned(),
            })
            .unwrap();
        assert_eq!(pending, "pending");
        "hello from speech".clone_into(&mut registry.speech.words);
        let jobs = registry.take_speech_jobs();
        assert_eq!(jobs.len(), 1);
        registry.set_speech_jobs(jobs);
        registry
            .invoke(Invocation::DraftApply(ApplyInput {
                request_id: None,
                expected_revision: 0,
                requests: vec![place()],
                mode: ApplyMode::Commit,
            }))
            .unwrap();
        assert_eq!(registry.draft.session().revision(), 1);
        let stale = registry
            .invoke(Invocation::SpeechPoll {
                job_id: "job-1".to_owned(),
            })
            .unwrap();
        assert_eq!(stale, "stale");
        assert!(!stale.contains("hello"));
        assert_eq!(registry.speech.polls, 3);
        assert_eq!(registry.speech.polled_id, "job-1");
    }

    #[test]
    fn catalog_search_returns_ids() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let text = registry
            .invoke(registry.parse("catalog.search", "soft wipe").unwrap())
            .unwrap();
        assert_eq!(text, "2 found:\nwipe\ntitle");
        assert_eq!(registry.catalog.calls, 1);
        assert_eq!(registry.catalog.query, "soft wipe");
    }

    #[test]
    fn package_ensure_does_not_download() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let text = registry
            .invoke(registry.parse("package.ensure", "titles pack").unwrap())
            .unwrap();
        assert_eq!(text, "ok");
        assert_eq!(registry.packages.calls, 1);
        assert_eq!(registry.packages.id, "titles pack");
        assert_eq!(registry.draft.session().revision(), 0);
        assert_eq!(registry.settings.generation(), 0);
        assert!(!registry.settings.path().exists());
    }

    #[test]
    fn export_replace_refusal_does_not_start() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let call = registry
            .parse("export.start", full!("replace ", "/m/out file.mp4"))
            .unwrap();
        let error = registry.invoke(call).unwrap_err();
        assert!(error.to_string().contains("refused"));
        assert!(matches!(
            error,
            ToolError::Approval(refused) if refused.action == ApprovalAction::ExportReplace { path: full!("/m/out file.mp4").to_owned() }
        ));
        assert_eq!(registry.export.calls, 0);
        assert_eq!(registry.draft.session().revision(), 0);
        assert_eq!(
            registry.approver.actions,
            vec![ApprovalAction::ExportReplace {
                path: full!("/m/out file.mp4").to_owned(),
            }]
        );
    }

    #[test]
    fn export_replace_allow_starts() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::allow());
        let created = registry
            .invoke(
                registry
                    .parse("export.start", full!("new ", "/m/fresh.mp4"))
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(created, "job=export-1");
        assert!(registry.approver.actions.is_empty());
        assert_eq!(registry.export.calls, 1);
        assert_eq!(registry.export.path, full!("/m/fresh.mp4"));
        let replaced = registry
            .invoke(
                registry
                    .parse("export.start", full!("replace ", "/m/final cut.mp4"))
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(replaced, "job=export-1");
        assert_eq!(registry.export.calls, 2);
        assert_eq!(registry.export.path, full!("/m/final cut.mp4"));
        assert_eq!(registry.draft.session().revision(), 0);
        assert_eq!(
            registry.approver.actions,
            vec![ApprovalAction::ExportReplace {
                path: full!("/m/final cut.mp4").to_owned(),
            }]
        );
    }

    #[test]
    fn cloud_model_refusal_does_not_write_settings() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let before = registry.invoke(Invocation::SettingsGet).unwrap();
        let shown: serde_json::Value = serde_json::from_str(&before).unwrap();
        assert_eq!(shown["generation"], 0);
        assert_eq!(shown["settings"]["model"]["cloud"], false);
        assert_eq!(shown["settings"]["sandbox"]["online"], false);
        assert_eq!(
            shown["settings"]["step_cap"],
            cutlass_settings::DEFAULT_STEP_CAP
        );
        assert!(shown["settings"].get("recent_projects").is_none());
        let mut settings = registry.settings.settings().clone();
        settings.model.cloud = true;
        let error = registry
            .invoke(Invocation::SettingsSet {
                expected: 0,
                settings: Box::new(settings),
            })
            .unwrap_err();
        assert!(error.to_string().contains("refused"));
        assert_eq!(
            registry.approver.actions,
            vec![ApprovalAction::EnableCloudModel]
        );
        assert_eq!(registry.settings.generation(), 0);
        assert!(!registry.settings.settings().model.cloud);
        assert!(!registry.settings.path().exists());
        let after = registry.invoke(Invocation::SettingsGet).unwrap();
        assert_eq!(after, before);
    }

    #[test]
    fn online_sandbox_refusal_does_not_write_settings() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let mut settings = registry.settings.settings().clone();
        settings.sandbox.online = true;
        let error = registry
            .invoke(Invocation::SettingsSet {
                expected: 0,
                settings: Box::new(settings),
            })
            .unwrap_err();
        assert!(matches!(
            error,
            ToolError::Approval(refused) if refused.action == ApprovalAction::EnableOnlineSandbox
        ));
        assert_eq!(registry.settings.generation(), 0);
        assert!(!registry.settings.settings().sandbox.online);
        assert!(registry.settings.settings().sandbox.local);
        assert!(!registry.settings.settings().model.cloud);
        assert!(!registry.settings.path().exists());
    }

    #[test]
    fn remote_mcp_refusal_does_not_write_settings() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let mut settings = registry.settings.settings().clone();
        settings.mcp_servers.push(server(
            "far",
            true,
            McpServer::REMOTE,
            "",
            "http://127.0.0.1:9/mcp",
        ));
        let error = registry
            .invoke(Invocation::SettingsSet {
                expected: 0,
                settings: Box::new(settings),
            })
            .unwrap_err();
        assert!(error.to_string().contains("refused"));
        assert_eq!(
            registry.approver.actions,
            vec![ApprovalAction::EnableRemoteMcp {
                server: "far".to_owned(),
                url: "http://127.0.0.1:9/mcp".to_owned(),
            }]
        );
        assert_eq!(registry.settings.generation(), 0);
        assert!(registry.settings.settings().mcp_servers.is_empty());
        assert!(!registry.settings.settings().model.cloud);
        assert!(!registry.settings.settings().sandbox.online);
        assert!(!registry.settings.path().exists());
        assert_eq!(registry.mcp.transport().calls, 0);
    }

    #[test]
    fn a_new_local_program_asks_and_a_known_one_does_not() {
        let temp = Temp::new();
        let mut initial = Settings::default();
        initial.mcp_servers.push(server(
            "far",
            true,
            McpServer::REMOTE,
            "",
            "http://127.0.0.1:9/mcp",
        ));
        // The user added this one in the Settings window, and has it on.
        initial
            .mcp_servers
            .push(server("mine", true, McpServer::STDIO, "tool", ""));
        cutlass_settings::save(&temp.file(), 0, &initial).unwrap();
        let mut registry = open(&temp, Gate::refuse());
        assert_eq!(registry.settings.generation(), 1);
        // Renaming a program the user has on does not ask, and neither does
        // a plain setting or a shortcut.
        let mut next = registry.settings.settings().clone();
        next.step_cap = 24;
        next.shortcuts.push(Shortcut {
            action: "split".to_owned(),
            keys: "s".to_owned(),
            ..Shortcut::default()
        });
        next.mcp_servers[1].name = "ours".to_owned();
        let text = registry
            .invoke(Invocation::SettingsSet {
                expected: 1,
                settings: Box::new(next),
            })
            .unwrap();
        assert_eq!(text, "generation=2");
        assert!(registry.approver.actions.is_empty());
        let loaded = SettingsTool::open(registry.settings.path()).unwrap();
        assert_eq!(loaded.settings().step_cap, 24);
        assert_eq!(loaded.settings().shortcuts[0].action, "split");
        assert_eq!(loaded.settings().mcp_servers[1].name, "ours");
        // A program the settings do not hold asks, on or off, and so does
        // another command or other arguments for a known server.
        for (name, enabled, command, args) in [
            ("local", true, "other-tool", vec![]),
            ("local", false, "other-tool", vec![]),
            ("ours", true, "tool", vec!["--all".to_owned()]),
        ] {
            let mut next = registry.settings.settings().clone();
            next.mcp_servers.retain(|known| known.name != name);
            next.mcp_servers.push(McpServer {
                args,
                ..server(name, enabled, McpServer::STDIO, command, "")
            });
            let error = registry
                .invoke(Invocation::SettingsSet {
                    expected: 2,
                    settings: Box::new(next),
                })
                .unwrap_err();
            assert!(
                matches!(
                    &error,
                    ToolError::Approval(refused)
                        if matches!(&refused.action, ApprovalAction::RunLocalMcp { server, .. } if server == name)
                ),
                "{error:?}"
            );
        }
        assert_eq!(registry.settings.generation(), 2);
        assert!(
            !registry
                .settings
                .settings()
                .mcp_servers
                .iter()
                .any(|known| known.command == "other-tool")
        );
        // The user's own Settings window adds a program without asking.
        let mut typed = registry.settings.settings().clone();
        typed
            .mcp_servers
            .push(server("typed", true, McpServer::STDIO, "typed-tool", ""));
        assert!(super::pending_approvals(registry.settings.settings(), &typed).is_empty());
    }

    #[test]
    fn turning_on_what_the_user_has_off_asks() {
        let temp = Temp::new();
        let mut initial = Settings::default();
        initial.mcp_servers.push(McpServer {
            args: vec!["--all".to_owned()],
            ..server("mine", false, McpServer::STDIO, "tool", "")
        });
        initial.sandbox.local = false;
        cutlass_settings::save(&temp.file(), 0, &initial).unwrap();
        let mut registry = open(&temp, Gate::refuse());
        let run = |registry: &mut TestRegistry, name: &str, arguments: &str| {
            registry.run_tool(&ToolCall {
                id: "1".to_owned(),
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            })
        };
        for changes in [
            r#"{"mcp_servers":[{"name":"mine","enabled":true}]}"#,
            // Under another name it is the same program.
            r#"{"mcp_servers":[{"name":"new","command":"tool","args":["--all"],"enabled":true}]}"#,
            r#"{"sandbox":{"local":true}}"#,
            // With the key gone the setting falls back to on.
            r#"{"sandbox":{"local":null}}"#,
        ] {
            let set = format!(r#"{{"expected_generation":1,"changes":{changes}}}"#);
            let refused = run(&mut registry, "settings.set", &set);
            assert!(refused.is_error, "{changes}: {}", refused.content);
            assert!(
                refused.content.contains("needs the user's allow"),
                "{changes}: {}",
                refused.content
            );
        }
        assert_eq!(registry.settings.generation(), 1);
        assert_eq!(*registry.settings.settings(), initial);
        let mine = |name: &str| ApprovalAction::EnableLocalMcp {
            server: name.to_owned(),
            command: "tool --all".to_owned(),
        };
        assert_eq!(
            registry.approver.actions,
            [
                mine("mine"),
                mine("new"),
                ApprovalAction::EnableLocalSandbox,
                ApprovalAction::EnableLocalSandbox,
            ]
        );
        let called = run(&mut registry, "mcp.call", "mine\nping\n{}");
        assert!(called.content.contains("disabled"), "{}", called.content);
        assert_eq!(registry.mcp.transport().calls, 0);
        // Turning either off, or leaving it off, is no one's to allow, and
        // the user's own Settings window turns them on without asking.
        let mut on = initial.clone();
        on.mcp_servers[0].enabled = true;
        on.sandbox.local = true;
        assert!(super::assistant_approvals(&on, &initial).is_empty());
        assert!(super::assistant_approvals(&initial, &initial).is_empty());
        assert!(super::assistant_approvals(&on, &on).is_empty());
        assert!(super::pending_approvals(&initial, &on).is_empty());
    }

    #[test]
    fn moving_a_remote_server_or_the_cloud_service_asks() {
        let temp = Temp::new();
        let mut initial = Settings::default();
        initial.mcp_servers.push(server(
            "far",
            true,
            McpServer::REMOTE,
            "",
            "https://one.example/mcp",
        ));
        cutlass_settings::save(&temp.file(), 0, &initial).unwrap();
        let mut registry = open(&temp, Gate::refuse());
        let set = |registry: &mut TestRegistry, change: &dyn Fn(&mut Settings)| {
            let mut next = registry.settings.settings().clone();
            change(&mut next);
            registry.invoke(Invocation::SettingsSet {
                expected: 1,
                settings: Box::new(next),
            })
        };
        let moved = set(&mut registry, &|next| {
            next.mcp_servers[0].url = "https://two.example/mcp".to_owned();
        });
        assert!(matches!(
            moved,
            Err(ToolError::Approval(refused))
                if refused.action == ApprovalAction::MoveRemoteMcp {
                    server: "far".to_owned(),
                    url: "https://two.example/mcp".to_owned(),
                }
        ));
        let service = set(&mut registry, &|next| {
            next.model.cloud_provider = cutlass_settings::ModelChoice::OPENAI.to_owned();
            next.model.cloud_url = "https://two.example/v1/chat/completions".to_owned();
        });
        assert!(matches!(
            service,
            Err(ToolError::Approval(refused))
                if refused.action == ApprovalAction::ChangeCloudAddress {
                    address: "https://two.example/v1/chat/completions".to_owned()
                }
        ));
        // Another model of the same service is paid for by the same key.
        let named = set(&mut registry, &|next| {
            next.model.cloud_name = "another-model".to_owned();
        });
        assert!(matches!(
            named,
            Err(ToolError::Approval(refused))
                if refused.action == ApprovalAction::ChangeCloudModel {
                    name: "another-model".to_owned()
                }
        ));
        let unwatched = set(&mut registry, &|next| next.updates.check = false);
        assert!(matches!(
            unwatched,
            Err(ToolError::Approval(refused))
                if refused.action == ApprovalAction::StopUpdateChecks
        ));
        assert_eq!(registry.settings.generation(), 1);
        assert_eq!(*registry.settings.settings(), initial);
        // The same name with spaces round it, no name, and update checks
        // turned on ask nothing, nor does the user's own Settings window.
        let mut next = initial.clone();
        next.model.cloud_name = format!(" {} ", initial.model.cloud_name);
        assert!(super::assistant_approvals(&initial, &next).is_empty());
        next.model.cloud_name.clear();
        assert!(super::assistant_approvals(&initial, &next).is_empty());
        next.model.cloud_name = "another-model".to_owned();
        next.updates.check = false;
        assert_eq!(super::assistant_approvals(&initial, &next).len(), 2);
        assert!(super::pending_approvals(&initial, &next).is_empty());
        let checks_on = initial.clone();
        let mut checks_off = initial.clone();
        checks_off.updates.check = false;
        assert!(super::assistant_approvals(&checks_off, &checks_on).is_empty());
        let stored = registry.settings.settings();
        assert_eq!(stored.mcp_servers[0].url, "https://one.example/mcp");
        assert_eq!(
            stored.model.cloud_provider,
            cutlass_settings::ModelChoice::CLAUDE
        );
        assert!(stored.model.cloud_url.is_empty());
    }

    #[test]
    fn settings_set_refuses_made_up_keys_and_a_step_cap_out_of_range() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::allow());
        let mut call = |arguments: &str| {
            ToolSink::run_tool(
                &mut registry,
                &ToolCall {
                    id: "s".to_owned(),
                    name: "settings.set".to_owned(),
                    arguments: arguments.to_owned(),
                },
            )
        };
        for (changes, named) in [
            (
                r#"{"settings":{"canvas_size":[1080,1920]}}"#,
                "no setting settings",
            ),
            (r#"{"stepcap":5}"#, "no setting stepcap"),
            (
                r#"{"model":{"temperature":1}}"#,
                "no setting model.temperature",
            ),
            (
                r#"{"mcp_servers":[{"name":"x","command":"t","env":{}}]}"#,
                "no setting mcp_servers.env",
            ),
            (r#"{"step_cap":0}"#, "step_cap is 1 to 1000, not 0"),
            (r#"{"step_cap":4000000000}"#, "step_cap is 1 to 1000"),
        ] {
            let refused = call(&format!(
                r#"{{"expected_generation":0,"changes":{changes}}}"#
            ));
            assert!(refused.is_error, "{changes}");
            assert!(refused.content.contains(named), "{}", refused.content);
        }
        let kept = call(r#"{"expected_generation":0,"changes":{"step_cap":1}}"#);
        assert!(!kept.is_error, "{}", kept.content);
        assert_eq!(registry.settings.generation(), 1);
        assert!(registry.settings.settings().rest.is_empty());
    }

    #[test]
    fn settings_set_takes_a_language_the_app_has_and_names_them_when_it_does_not() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let set = |registry: &mut TestRegistry, changes: &str| {
            let generation = registry.settings.generation();
            ToolSink::run_tool(
                registry,
                &ToolCall {
                    id: "s".to_owned(),
                    name: "settings.set".to_owned(),
                    arguments: format!(
                        r#"{{"expected_generation":{generation},"changes":{changes}}}"#
                    ),
                },
            )
        };
        // Any case is read, and written as the app writes it. Empty, or the
        // key taken out, follows the system.
        for (changes, kept) in [
            (r#"{"language":"ja"}"#, "ja"),
            (r#"{"language":""}"#, ""),
            (r#"{"language":"PT-br"}"#, "pt-BR"),
            (r#"{"language":null}"#, ""),
            (r#"{"language":"de"}"#, "de"),
        ] {
            let done = set(&mut registry, changes);
            assert!(!done.is_error, "{changes}: {}", done.content);
            assert_eq!(registry.settings.settings().language, kept, "{changes}");
        }
        let before = registry.settings.generation();
        for wrong in ["xx", "Japanese", "en-XA", " ", "ja\u{0}"] {
            let changes = serde_json::json!({ "language": wrong }).to_string();
            let refused = set(&mut registry, &changes);
            assert!(refused.is_error, "{wrong:?}");
            for named in [
                format!("{wrong:?}").as_str(),
                "follow the system",
                "en (English)",
                "ja (日本語)",
                "zh-TW",
            ] {
                assert!(refused.content.contains(named), "{}", refused.content);
            }
        }
        assert!(set(&mut registry, r#"{"language":7}"#).is_error);
        assert_eq!(registry.settings.generation(), before, "nothing is written");
        assert_eq!(registry.settings.settings().language, "de");
    }

    #[test]
    fn settings_set_leaves_a_language_from_a_newer_version_alone() {
        let temp = Temp::new();
        let newer = Settings {
            language: "tlh".to_owned(),
            ..Settings::default()
        };
        cutlass_settings::save(&temp.file(), 0, &newer).unwrap();
        let mut registry = open(&temp, Gate::refuse());
        let done = ToolSink::run_tool(
            &mut registry,
            &ToolCall {
                id: "s".to_owned(),
                name: "settings.set".to_owned(),
                arguments: r#"{"expected_generation":1,"changes":{"step_cap":9}}"#.to_owned(),
            },
        );
        assert!(!done.is_error, "{}", done.content);
        assert_eq!(registry.settings.settings().step_cap, 9);
        assert_eq!(registry.settings.settings().language, "tlh");
    }

    #[test]
    fn settings_set_adds_changes_and_removes_one_list_entry_at_a_time() {
        let temp = Temp::new();
        let mut initial = Settings::default();
        initial
            .mcp_servers
            .push(server("mine", true, McpServer::STDIO, "tool", ""));
        initial.shortcuts.push(Shortcut {
            action: "split".to_owned(),
            keys: "s".to_owned(),
            ..Shortcut::default()
        });
        cutlass_settings::save(&temp.file(), 0, &initial).unwrap();
        let mut registry = open(&temp, Gate::allow());
        let call = |registry: &mut TestRegistry, changes: &str| {
            let generation = registry.settings.generation();
            ToolSink::run_tool(
                registry,
                &ToolCall {
                    id: "s".to_owned(),
                    name: "settings.set".to_owned(),
                    arguments: format!(
                        r#"{{"expected_generation":{generation},"changes":{changes}}}"#
                    ),
                },
            )
        };
        // One new server leaves the user's own in place.
        let added = call(
            &mut registry,
            r#"{"mcp_servers":[{"name":"new","command":"other","enabled":true}]}"#,
        );
        assert!(!added.is_error, "{}", added.content);
        let names = |registry: &TestRegistry| -> Vec<String> {
            registry
                .settings
                .settings()
                .mcp_servers
                .iter()
                .map(|known| known.name.clone())
                .collect()
        };
        assert_eq!(names(&registry), ["mine", "new"]);
        // Naming one changes only what is sent.
        let off = call(
            &mut registry,
            r#"{"mcp_servers":[{"name":"mine","enabled":false}]}"#,
        );
        assert!(!off.is_error, "{}", off.content);
        let mine = registry.settings.settings().mcp_servers[0].clone();
        assert!(!mine.enabled);
        assert_eq!(mine.command, "tool");
        let gone = call(
            &mut registry,
            r#"{"mcp_servers":[{"name":"new","remove":true}]}"#,
        );
        assert!(!gone.is_error, "{}", gone.content);
        assert_eq!(names(&registry), ["mine"]);
        let keys = call(
            &mut registry,
            r#"{"shortcuts":[{"action":"split","keys":"k"},{"action":"undo","keys":"u"}]}"#,
        );
        assert!(!keys.is_error, "{}", keys.content);
        let shortcuts = &registry.settings.settings().shortcuts;
        assert_eq!(shortcuts.len(), 2);
        assert_eq!(shortcuts[0].keys, "k");
        for bad in [
            r#"{"mcp_servers":[{"command":"nameless"}]}"#,
            r#"{"mcp_servers":[{"name":"ghost","remove":true}]}"#,
            r#"{"mcp_servers":{"name":"x"}}"#,
        ] {
            assert!(call(&mut registry, bad).is_error, "{bad}");
        }
    }

    #[test]
    fn model_approved_text_does_not_skip_the_gate() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        assert!(matches!(
            registry.parse("settings.set", "approved=true"),
            Err(ToolError::BadArguments(_))
        ));
        assert!(matches!(
            registry.parse("settings.set", ""),
            Err(ToolError::BadArguments(_))
        ));
        assert!(registry.approver.actions.is_empty());
        assert_eq!(registry.settings.generation(), 0);
        assert!(!registry.settings.settings().model.cloud);
        let mut settings = registry.settings.settings().clone();
        settings.model.cloud = true;
        let error = registry
            .invoke(Invocation::SettingsSet {
                expected: 0,
                settings: Box::new(settings),
            })
            .unwrap_err();
        assert!(matches!(
            error,
            ToolError::Approval(refused) if refused.action == ApprovalAction::EnableCloudModel
        ));
        assert!(!registry.settings.settings().model.cloud);
        assert_eq!(registry.settings.generation(), 0);
        assert_eq!(
            registry.approver.actions,
            vec![ApprovalAction::EnableCloudModel]
        );
    }

    #[test]
    fn sandbox_run_uses_the_injected_runner() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        registry.sandbox.output = "{\"ran\":true}".to_owned();
        assert_eq!(
            registry.parse("sandbox.run", "only source").unwrap(),
            Invocation::SandboxRun {
                source: "only source".to_owned(),
                input_json: "{}".to_owned(),
            }
        );
        let call = registry.parse("sandbox.run", "gaps\n{\"a\":1}").unwrap();
        let text = registry.invoke(call).unwrap();
        assert_eq!(text, "{\"ran\":true}");
        assert_eq!(registry.sandbox.calls, 1);
        assert_eq!(registry.sandbox.source, "gaps");
        assert_eq!(registry.sandbox.input, "{\"a\":1}");
    }

    #[test]
    fn skill_load_returns_one_skill() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let call = registry.parse("skill.load", "remove pauses").unwrap();
        let text = registry.invoke(call).unwrap();
        assert!(text.contains("Remove pauses"));
        assert!(!text.contains("Motion graphics"));
        assert!(!text.contains("Product demo"));
        assert!(!text.contains("Captions"));
        assert!(!text.contains("Project setup"));
    }

    #[test]
    fn external_skill_refusal_does_not_add() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let pauses = titles(&registry, "remove pauses");
        let hello = titles(&registry, "hello");
        assert_eq!(pauses, vec!["Remove pauses".to_owned()]);
        assert!(hello.is_empty());
        let path = temp.dir.join("outside").join("SKILL.md");
        let error = registry.add_skill_outside(&path).unwrap_err();
        assert!(error.to_string().contains("refused"));
        assert!(matches!(
            error,
            ToolError::Skill(SkillError::ApprovalRefused)
        ));
        let again = registry
            .invoke(Invocation::AddExternalSkill {
                path: path.display().to_string(),
            })
            .unwrap_err();
        assert!(matches!(
            again,
            ToolError::Skill(SkillError::ApprovalRefused)
        ));
        assert_eq!(titles(&registry, "remove pauses"), pauses);
        assert_eq!(titles(&registry, "hello"), hello);
        assert!(registry.skills.load("remove pauses").is_some());
        assert_eq!(registry.approver.actions.len(), 2);
        assert!(registry.approver.actions.iter().all(|action| {
            matches!(action, ApprovalAction::AddExternalSkill { path } if path.contains("SKILL.md"))
        }));
    }

    #[test]
    fn mcp_call_reaches_only_an_enabled_server() {
        let disabled = Temp::new();
        let mut off = Settings::default();
        off.mcp_servers.push(server(
            "far",
            false,
            McpServer::REMOTE,
            "",
            "http://127.0.0.1:9/mcp",
        ));
        cutlass_settings::save(&disabled.file(), 0, &off).unwrap();
        let mut blocked = open(&disabled, Gate::refuse());
        let error = blocked
            .invoke(Invocation::McpCall {
                server: "far".to_owned(),
                tool: "ping".to_owned(),
                arguments: "hello".to_owned(),
            })
            .unwrap_err();
        assert!(error.to_string().contains("disabled"));
        assert!(matches!(
            error,
            ToolError::Mcp(McpError::Disabled { name, kind })
                if name == "far" && kind == McpServer::REMOTE
        ));
        assert_eq!(blocked.mcp.transport().calls, 0);

        let enabled = Temp::new();
        let mut on = Settings::default();
        on.mcp_servers.push(server(
            "local",
            true,
            McpServer::STDIO,
            "do-not-run",
            "http://127.0.0.1:9/mcp",
        ));
        cutlass_settings::save(&enabled.file(), 0, &on).unwrap();
        let mut registry = open(&enabled, Gate::refuse());
        assert_eq!(
            registry
                .parse("mcp.call", "local\nping\nhello\nthere")
                .unwrap(),
            Invocation::McpCall {
                server: "local".to_owned(),
                tool: "ping".to_owned(),
                arguments: "hello\nthere".to_owned(),
            }
        );
        let text = registry
            .invoke(Invocation::McpCall {
                server: "local".to_owned(),
                tool: "ping".to_owned(),
                arguments: "approved=true".to_owned(),
            })
            .unwrap();
        assert_eq!(text, "pong");
        assert_eq!(registry.mcp.transport().calls, 1);
        assert_eq!(
            registry.mcp.transport().seen,
            vec![(
                "local".to_owned(),
                "ping".to_owned(),
                "approved=true".to_owned()
            )]
        );
        assert!(registry.approver.actions.is_empty());
    }

    #[test]
    fn an_outside_call_answers_as_the_registry_does() {
        let temp = Temp::new();
        let mut initial = Settings::default();
        initial
            .mcp_servers
            .push(server("on", true, McpServer::STDIO, "tool", ""));
        initial
            .mcp_servers
            .push(server("off", false, McpServer::STDIO, "other", ""));
        cutlass_settings::save(&temp.file(), 0, &initial).unwrap();
        let mut registry = open(&temp, Gate::refuse());
        for (name, arguments, fails) in [
            (
                "sandbox.run",
                r#"{"source":"input","input":{"a":1}}"#,
                false,
            ),
            ("mcp.call", "on\nping\n{}", false),
            ("mcp.call", "off\nping\n{}", true),
            ("mcp.call", "nobody\nping\n{}", true),
            ("mcp.call", "on", true),
        ] {
            assert!(super::is_outside(name));
            let call = ToolCall {
                id: "1".to_owned(),
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            };
            let there = registry.run_tool(&call);
            let here =
                super::run_outside(&call, &initial, &mut registry.sandbox, &mut registry.mcp);
            assert_eq!(here.content, there.content);
            assert_eq!(here.is_error, there.is_error);
            assert_eq!(here.is_error, fails, "{arguments}: {}", here.content);
        }
        // Nothing else runs this way: it would miss the draft and the asks.
        for name in TOOL_NAMES.iter().copied() {
            let call = ToolCall {
                id: "1".to_owned(),
                name: name.to_owned(),
                arguments: String::new(),
            };
            let ran = super::run_outside(&call, &initial, &mut registry.sandbox, &mut registry.mcp);
            assert!(super::is_outside(name) || ran.is_error, "{name}");
        }
    }

    #[test]
    fn sink_runs_a_parsed_tool() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let outcome = registry.run_tool(&ToolCall {
            id: "1".to_owned(),
            name: "draft.query".to_owned(),
            arguments: "project".to_owned(),
        });
        assert!(!outcome.is_error);
        assert!(outcome.content.contains("revision=0"));
        assert_eq!(registry.draft.session().revision(), 0);
        let missing = registry.run_tool(&ToolCall {
            id: "2".to_owned(),
            name: "not.a.tool".to_owned(),
            arguments: String::new(),
        });
        assert!(missing.is_error);
        assert!(missing.content.contains("unknown"));
        assert!(missing.content.contains("not.a.tool"));
        let rejected = registry.run_tool(&ToolCall {
            id: "3".to_owned(),
            name: "draft.apply".to_owned(),
            arguments: "approved=true".to_owned(),
        });
        assert!(rejected.is_error);
        assert!(rejected.content.contains("bad arguments"));
        assert_eq!(registry.draft.session().revision(), 0);
    }

    #[test]
    fn a_new_skill_folder_needs_approval_and_a_known_one_does_not() {
        let mut current = Settings::default();
        current.skill_folders.push(cutlass_settings::SkillFolder {
            path: "/known".to_owned(),
            ..Default::default()
        });
        let mut next = current.clone();
        assert!(super::pending_approvals(&current, &next).is_empty());
        next.skill_folders.push(cutlass_settings::SkillFolder {
            path: "/new".to_owned(),
            ..Default::default()
        });
        next.model.cloud = true;
        assert_eq!(
            super::pending_approvals(&current, &next),
            vec![
                ApprovalAction::EnableCloudModel,
                ApprovalAction::AddExternalSkill {
                    path: "/new".to_owned()
                },
            ]
        );
    }

    /// A 1920 by 1080 canvas with a video clip `v` and a sticker `s` over
    /// it, both two seconds long.
    fn tracked_draft() -> Draft {
        let mut draft = Draft::empty("D");
        draft
            .materials
            .videos
            .push(cutlass_model::MaterialVideo::new("media"));
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            id: "m".into(),
            width: 1920,
            height: 1080,
            ..cutlass_model::MaterialVideo::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("v", "m", TimeRange::new(0, 2_000_000)));
        draft.materials.stickers.push(cutlass_model::RawMaterial {
            id: "art".into(),
            kind: "sticker".to_owned(),
            ..cutlass_model::RawMaterial::default()
        });
        let mut lane = cutlass_model::Track::main("stickers");
        lane.kind = cutlass_model::TrackType::Sticker;
        lane.segments
            .push(Segment::new("s", "art", TimeRange::new(0, 2_000_000)));
        draft.tracks.push(lane);
        draft
    }

    fn slide() -> TrackPath {
        TrackPath {
            mode: TrackMode::Object,
            samples: (0..30)
                .map(|i| {
                    let x = -0.5 + 0.01 * f64::from(i);
                    cutlass_model::TrackSample {
                        time: Micros(i64::from(i) * 1_000_000 / 30),
                        corners: [(x, 0.1), (x + 0.2, 0.1), (x + 0.2, -0.1), (x, -0.1)],
                    }
                })
                .collect(),
        }
    }

    #[test]
    fn select_object_cuts_the_clip_to_what_the_host_finds() {
        let temp = Temp::new();
        let mut registry = open_draft(&temp, Gate::refuse(), tracked_draft());
        let run = |registry: &mut TestRegistry, name: &str, arguments: &str| {
            registry.run_tool(&ToolCall {
                id: "e".to_owned(),
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            })
        };
        let done = run(
            &mut registry,
            "select.object",
            r#"{"segment_id":"v","box":[-0.5,0.5,0.5,-0.5],"shrink":2,"feather":3}"#,
        );
        assert!(!done.is_error, "{}", done.content);
        assert!(done.content.contains("selected=0.500"), "{}", done.content);
        // Where it was found, and where the box fell on the cropped file.
        for said in [
            "found=-1.000,1.000,1.000,-1.000",
            "box_on_file=-0.750,0.500,-0.250,-0.500",
        ] {
            assert!(done.content.contains(said), "{}", done.content);
        }
        let draft = registry.draft.session().draft();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == SegmentId::new("v"))
            .unwrap();
        let selection = cutlass_effects::segment_selection(draft, segment).unwrap();
        assert_eq!((selection.shrink, selection.feather), (2, 3));
        // Following sets the clip's custom Remove BG to the taps instead.
        let followed = run(
            &mut registry,
            "select.object",
            r#"{"segment_id":"v","taps":[{"x":0.5,"y":0.5}],"follow":true}"#,
        );
        assert!(!followed.is_error, "{}", followed.content);
        let draft = registry.draft.session().draft();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == SegmentId::new("v"))
            .unwrap();
        let matting = cutlass_effects::segment_matting(draft, segment).unwrap();
        assert_eq!(matting.mode, cutlass_effects::MattingMode::Custom);
        let pick = &matting.picks[0];
        assert_eq!(pick.frame, Micros(40_000));
        // The pick is kept on the whole file, where the clip is cropped.
        assert!((pick.clicks[0].x - 0.375).abs() < 1e-9 && (pick.clicks[0].y - 0.25).abs() < 1e-9);
        for refused in [
            r#"{"segment_id":"v"}"#,
            r#"{"segment_id":"v","box":[0,0,0,0.5]}"#,
            r#"{"segment_id":"v","taps":[{"x":2,"y":0}]}"#,
            r#"{"segment_id":"v","box":[-0.5,0.5,0.5,-0.5],"follow":true}"#,
            r#"{"segment_id":"v","box":[-0.5,0.5,0.5,-0.5],"feather":999}"#,
            r#"{"segment_id":"ghost","box":[-0.5,0.5,0.5,-0.5]}"#,
        ] {
            assert!(
                run(&mut registry, "select.object", refused).is_error,
                "{refused}"
            );
        }
    }

    #[test]
    fn cuts_find_names_the_cuts_and_splits_there_only_when_asked() {
        let temp = Temp::new();
        let mut registry = open_draft(&temp, Gate::refuse(), tracked_draft());
        let mut run = |arguments: &str| {
            registry.run_tool(&ToolCall {
                id: "c".to_owned(),
                name: "cuts.find".to_owned(),
                arguments: arguments.to_owned(),
            })
        };
        let found = "found=2 cuts_us=500000,1200000 source_us=500000,1200000";
        assert_eq!(run("v").content, format!("revision=0 {found}"));
        assert_eq!(
            run("v split").content,
            format!("revision=1 {found} clips=v,v-shot-1,v-shot-2")
        );
        for refused in ["", "v now", "v split now", "ghost", "s"] {
            assert!(run(refused).is_error, "{refused}");
        }
        let spans: Vec<(&str, i64, i64)> = registry.draft.session().draft().tracks[0]
            .segments
            .iter()
            .map(|clip| {
                (
                    clip.id.as_str(),
                    clip.target.start.0,
                    clip.target.duration.0,
                )
            })
            .collect();
        assert_eq!(
            spans,
            [
                ("v", 0, 500_000),
                ("v-shot-1", 500_000, 700_000),
                ("v-shot-2", 1_200_000, 800_000)
            ]
        );
        registry
            .invoke(Invocation::DraftUndo { expected: 1 })
            .unwrap();
        assert_eq!(registry.draft.session().draft().tracks[0].segments.len(), 1);
    }

    #[test]
    fn a_fill_that_asks_for_faces_is_about_where_the_host_finds_them() {
        let temp = Temp::new();
        let mut registry = open_draft(&temp, Gate::refuse(), tracked_draft());
        let mut run = |revision: u64, before: &str, clip: &str| {
            registry.run_tool(&ToolCall {
                id: "f".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: format!(
                    r#"{{"expected_revision":{revision},"requests":[{before}
                        {{"op":"set_fit","segment_id":"{clip}","fit":"fill","focus":"faces"}}]}}"#
                ),
            })
        };
        // The double's face is at a quarter in, on the canvas a request
        // before this one made tall; the clip that request made has none.
        let tall = r#"{"op":"set_canvas_size","width":1080,"height":1920,"ratio":"9:16"},"#;
        let done = run(0, tall, "v");
        assert_eq!(
            done.content,
            "revision=1 committed=true focus=v:0.250,0.500"
        );
        let split = r#"{"op":"split","segment_id":"v","at":1000000,"right_id":"w"},"#;
        let none = run(1, split, "w");
        assert_eq!(
            none.content,
            "revision=2 committed=true focus=w:middle (no face found)"
        );
        assert!(run(2, "", "ghost").is_error);
        let draft = registry.draft.session().draft();
        let left = |id: &str| {
            let clip = draft.tracks[0]
                .segments
                .iter()
                .find(|clip| clip.id.as_str() == id)
                .unwrap();
            let Some(cutlass_model::MaterialRef::Video(video)) =
                draft.materials.get(clip.material_id.as_str())
            else {
                panic!("no video");
            };
            (video.crop.upper_left_x + video.crop.upper_right_x) / 2.0
        };
        assert!((left("v") - 0.25).abs() < 1e-9 && (left("w") - 0.5).abs() < 1e-9);
    }

    #[test]
    fn track_start_reads_a_box_in_canvas_units() {
        let temp = Temp::new();
        let registry = open(&temp, Gate::refuse());
        let call = registry
            .parse(
                "track.start",
                r#"{"target":"v","at_us":500000,"box":[0.2,-0.1,-0.2,0.3],"followers":["s"]}"#,
            )
            .unwrap();
        let Invocation::TrackStart {
            ask,
            followers,
            masks,
            with,
        } = call
        else {
            panic!("{call:?}");
        };
        assert_eq!(ask.target, SegmentId::new("v"));
        assert_eq!(ask.at_us, 500_000);
        assert_eq!(ask.mode, TrackMode::Object);
        assert!(with.scale && with.distance, "both on when left out");
        let call = registry
            .parse(
                "track.start",
                r#"{"target":"v","at_us":0,"box":[0,0,0.2,0.2],"followers":["s"],
                    "scale":false,"distance":false}"#,
            )
            .unwrap();
        let Invocation::TrackStart { with: off, .. } = call else {
            panic!("{call:?}");
        };
        assert!(!off.scale && !off.distance);
        assert_eq!(
            ask.corners,
            [(-0.2, 0.3), (0.2, 0.3), (0.2, -0.1), (-0.2, -0.1)],
            "top left first, y up"
        );
        assert_eq!(followers, vec![SegmentId::new("s")]);
        assert!(masks.is_empty());
        for bad in [
            r#"{"target":"v","at_us":0,"box":[0,0,0,0.3],"followers":["s"]}"#,
            r#"{"target":"v","at_us":0,"box":[0,0,0.2,0.3],"followers":[]}"#,
            r#"{"target":"v","at_us":0,"box":[0,0,0.2,0.3],"followers":["s"],"masks":["s"]}"#,
            r#"{"target":"v","at_us":0,"box":[0,0,0.2,0.3],"mode":"blob","followers":["s"]}"#,
            "v 0",
        ] {
            assert!(
                matches!(
                    registry.parse("track.start", bad),
                    Err(ToolError::BadArguments(_))
                ),
                "{bad}"
            );
        }
    }

    #[test]
    fn a_tracked_path_is_written_once_it_is_in_as_one_undo_step() {
        let temp = Temp::new();
        let mut registry = open_draft(&temp, Gate::refuse(), tracked_draft());
        assert!(matches!(
            registry.invoke(Invocation::TrackPoll {
                job_id: "missing".to_owned()
            }),
            Err(ToolError::TrackUnknown { .. })
        ));
        let started = registry
            .invoke(
                registry
                    .parse(
                        "track.start",
                        r#"{"target":"v","at_us":0,"box":[-0.5,0.1,-0.3,-0.1],"followers":["s"]}"#,
                    )
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(started, "job=track-1 revision=0");
        let poll = |registry: &mut TestRegistry| {
            registry.invoke(Invocation::TrackPoll {
                job_id: "track-1".to_owned(),
            })
        };
        assert_eq!(poll(&mut registry).unwrap(), "pending");
        // The jobs carry on into the next registry a host builds.
        let jobs = registry.take_track_jobs();
        registry.set_track_jobs(jobs);
        registry.tracking.path = Some(slide());
        assert_eq!(poll(&mut registry).unwrap(), "revision=1 frames=30");
        let draft = registry.draft.session().draft();
        assert_eq!(draft.materials.video_trackings.len(), 1);
        assert_eq!(draft.materials.video_trackings[0].id.as_str(), "tracking-1");
        assert!(
            matches!(poll(&mut registry), Err(ToolError::TrackUnknown { .. })),
            "a written job is done"
        );
        registry.draft.undo().unwrap();
        assert!(
            registry
                .draft
                .session()
                .draft()
                .materials
                .video_trackings
                .is_empty()
        );
    }

    #[test]
    fn a_mask_can_follow_a_tracked_box() {
        let temp = Temp::new();
        let mut registry = open_draft(&temp, Gate::refuse(), tracked_draft());
        registry
            .invoke(
                registry
                    .parse(
                        "track.start",
                        r#"{"target":"v","at_us":0,"box":[-0.5,0.1,-0.3,-0.1],"masks":["v"]}"#,
                    )
                    .unwrap(),
            )
            .unwrap();
        registry.tracking.path = Some(slide());
        let poll = registry.invoke(Invocation::TrackPoll {
            job_id: "track-1".to_owned(),
        });
        assert_eq!(poll.unwrap(), "revision=1 frames=30");
        let draft = registry.draft.session().draft();
        let clip = &draft.tracks[0].segments[0];
        assert!(
            clip.common_keyframes
                .iter()
                .any(|group| group.property_type == cutlass_model::MASK_KEYS[0])
        );
        assert!(draft.tracks[1].segments[0].common_keyframes.is_empty());
    }

    #[test]
    fn a_track_whose_draft_moved_is_stale() {
        let temp = Temp::new();
        let mut registry = open_draft(&temp, Gate::refuse(), tracked_draft());
        registry
            .invoke(
                registry
                    .parse(
                        "track.start",
                        r#"{"target":"v","at_us":0,"box":[-0.5,0.1,-0.3,-0.1],"followers":["s"]}"#,
                    )
                    .unwrap(),
            )
            .unwrap();
        registry
            .invoke(Invocation::DraftApply(ApplyInput {
                request_id: None,
                expected_revision: 0,
                requests: vec![Request::Place {
                    track_id: TrackId::new("stickers"),
                    segment: Box::new(Segment::new(
                        "t",
                        "art",
                        TimeRange::new(3_000_000, 1_000_000),
                    )),
                }],
                mode: ApplyMode::Commit,
            }))
            .unwrap();
        registry.tracking.path = Some(slide());
        let poll = registry
            .invoke(Invocation::TrackPoll {
                job_id: "track-1".to_owned(),
            })
            .unwrap();
        assert_eq!(poll, "stale");
        assert!(
            registry
                .draft
                .session()
                .draft()
                .materials
                .video_trackings
                .is_empty()
        );
    }

    #[test]
    fn the_model_changes_settings_by_merging_json() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let call = |registry: &mut _, arguments: &str| {
            ToolSink::run_tool(
                registry,
                &ToolCall {
                    id: "s".to_owned(),
                    name: "settings.set".to_owned(),
                    arguments: arguments.to_owned(),
                },
            )
        };
        let set = call(
            &mut registry,
            r#"{"expected_generation":0,"changes":{"step_cap":24,"playback":{"loop_playback":true}}}"#,
        );
        assert!(!set.is_error, "{}", set.content);
        assert_eq!(registry.settings.settings().step_cap, 24);
        assert!(registry.settings.settings().playback.loop_playback);
        let stale = call(
            &mut registry,
            r#"{"expected_generation":0,"changes":{"step_cap":12}}"#,
        );
        assert!(stale.is_error, "a stale generation is refused");
        assert_eq!(registry.settings.settings().step_cap, 24);
        // Turning the cloud model on asks; refused, nothing is written.
        let generation = registry.settings.generation();
        let cloud = call(
            &mut registry,
            &format!(
                r#"{{"expected_generation":{generation},"changes":{{"model":{{"cloud":true}}}}}}"#
            ),
        );
        assert!(cloud.is_error);
        assert!(cloud.content.contains("refused"), "{}", cloud.content);
        assert!(!registry.settings.settings().model.cloud);
        let hidden = call(
            &mut registry,
            &format!(
                r#"{{"expected_generation":{generation},"changes":{{"recent_projects":[]}}}}"#
            ),
        );
        assert!(hidden.is_error);
        let broken = call(&mut registry, r#"{"changes":{}}"#);
        assert!(broken.is_error);
        assert!(
            broken.content.contains("expected_generation"),
            "{}",
            broken.content
        );
    }

    #[test]
    fn a_turn_does_not_give_itself_more_rounds_without_the_users_allow() {
        let set = |registry: &mut TestRegistry, cap: u32| {
            let generation = registry.settings.generation();
            ToolSink::run_tool(
                registry,
                &ToolCall {
                    id: "cap".to_owned(),
                    name: "settings.set".to_owned(),
                    arguments: format!(
                        r#"{{"expected_generation":{generation},"changes":{{"step_cap":{cap}}}}}"#
                    ),
                },
            )
        };
        let start = cutlass_settings::DEFAULT_STEP_CAP;
        // Refused: the cap stays, nothing is written, and the question
        // named both numbers.
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let more = set(&mut registry, 1000);
        assert!(more.is_error);
        assert!(more.content.contains("refused"), "{}", more.content);
        assert!(more.content.contains("more rounds"), "{}", more.content);
        assert_eq!(registry.settings.settings().step_cap, start);
        assert_eq!(registry.settings.generation(), 0);
        assert_eq!(
            registry.approver.actions,
            vec![ApprovalAction::RaiseStepCap {
                from: start,
                to: 1000
            }]
        );
        // Fewer rounds, or the same, is not asked about.
        let fewer = set(&mut registry, start - 1);
        assert!(!fewer.is_error, "{}", fewer.content);
        let same = set(&mut registry, start - 1);
        assert!(!same.is_error, "{}", same.content);
        assert_eq!(registry.approver.actions.len(), 1);
        // One round more than now asks again, even below where it began.
        assert!(set(&mut registry, start).is_error);
        assert_eq!(registry.settings.settings().step_cap, start - 1);
        // Allowed, it is written.
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::allow());
        let more = set(&mut registry, 1000);
        assert!(!more.is_error, "{}", more.content);
        assert_eq!(registry.settings.settings().step_cap, 1000);
        // The Settings window, where the user types the number, does not
        // ask for it.
        let typed = Settings {
            step_cap: 1000,
            ..Settings::default()
        };
        assert!(super::pending_approvals(&Settings::default(), &typed).is_empty());
    }

    #[test]
    fn settings_get_keeps_a_servers_arguments_and_address_to_itself() {
        let temp = Temp::new();
        let mut initial = Settings::default();
        let mut local = server("notes", true, McpServer::STDIO, "notes-server", "");
        local.args = vec!["--api-key".to_owned(), "sk-local-secret".to_owned()];
        initial.mcp_servers.push(local);
        initial.mcp_servers.push(server(
            "studio",
            false,
            McpServer::REMOTE,
            "",
            "https://studio.example/mcp?token=sk-remote-secret",
        ));
        initial
            .mcp_servers
            .push(server("plain", false, McpServer::STDIO, "plain-server", ""));
        cutlass_settings::save(&temp.file(), 0, &initial).unwrap();
        let mut registry = open(&temp, Gate::refuse());
        let read = ToolSink::run_tool(
            &mut registry,
            &ToolCall {
                id: "g".to_owned(),
                name: "settings.get".to_owned(),
                arguments: String::new(),
            },
        );
        assert!(!read.is_error, "{}", read.content);
        // Neither key reaches the caller, in any form.
        assert!(!read.content.contains("secret"), "{}", read.content);
        assert!(!read.content.contains("studio.example"), "{}", read.content);
        let shown: serde_json::Value = serde_json::from_str(&read.content).unwrap();
        let servers = shown["settings"]["mcp_servers"].as_array().unwrap();
        assert_eq!(servers.len(), 3);
        // What says which server it is, and how it is set, is still there.
        assert_eq!(servers[0]["name"], "notes");
        assert_eq!(servers[0]["command"], "notes-server");
        assert_eq!(servers[0]["enabled"], true);
        assert_eq!(servers[1]["kind"], McpServer::REMOTE);
        for server in servers {
            assert!(server.get("args").is_none(), "{server}");
            assert!(server.get("url").is_none(), "{server}");
        }
        // The caller is told which are set, and only those.
        assert_eq!(
            shown["not_shown"],
            serde_json::json!(["mcp_servers.notes.args", "mcp_servers.studio.url"])
        );
        // A change that does not name them keeps them as they are.
        let generation = registry.settings.generation();
        let set = ToolSink::run_tool(
            &mut registry,
            &ToolCall {
                id: "s".to_owned(),
                name: "settings.set".to_owned(),
                arguments: format!(
                    r#"{{"expected_generation":{generation},"changes":{{"mcp_servers":[{{"name":"notes","enabled":false}}]}}}}"#
                ),
            },
        );
        assert!(!set.is_error, "{}", set.content);
        let kept = &registry.settings.settings().mcp_servers;
        assert!(!kept[0].enabled);
        assert_eq!(kept[0].args, ["--api-key", "sk-local-secret"]);
        assert_eq!(
            kept[1].url,
            "https://studio.example/mcp?token=sk-remote-secret"
        );
        // With nothing set aside, the answer has no such list.
        let bare = Temp::new();
        let mut registry = open(&bare, Gate::refuse());
        let read = registry.invoke(Invocation::SettingsGet).unwrap();
        let shown: serde_json::Value = serde_json::from_str(&read).unwrap();
        assert!(shown.get("not_shown").is_none(), "{read}");
    }

    #[test]
    fn draft_query_ops_lists_and_shows_request_kinds() {
        let temp = Temp::new();
        let mut registry = open(&temp, Gate::refuse());
        let all = registry
            .invoke(registry.parse("draft.query", "ops").unwrap())
            .unwrap();
        assert!(all.contains("split: "), "{all}");
        let some = registry
            .invoke(
                registry
                    .parse("draft.query", "ops split, set_opacity")
                    .unwrap(),
            )
            .unwrap();
        assert!(some.contains(r#"{"op":"split""#), "{some}");
        assert!(some.contains(r#"{"op":"set_opacity""#), "{some}");
        let unknown = registry.invoke(registry.parse("draft.query", "ops nope").unwrap());
        assert!(unknown.is_err());
    }
}
