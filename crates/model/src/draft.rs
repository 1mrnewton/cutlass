use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::enums::CanvasRatio;
use crate::id::DraftId;
use crate::keyframe::KeyframeGraph;
use crate::materials::Materials;
use crate::relationship::Relationship;
use crate::time::{FrameRate, Micros, TimecodeLabel};
use crate::track::Track;

fn default_fps() -> f64 {
    30.0
}

fn video_draft() -> String {
    "video".to_owned()
}

fn original() -> String {
    "original".to_owned()
}

fn width_hd() -> i32 {
    1920
}

fn height_hd() -> i32 {
    1080
}

/// `canvas_config`. A missing size is filled as 1920 by 1080. `background` was null on disk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanvasConfig {
    #[serde(default = "original")]
    pub ratio: String,
    #[serde(default = "width_hd")]
    pub width: i32,
    #[serde(default = "height_hd")]
    pub height: i32,
    #[serde(default)]
    pub background: Option<String>,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Default for CanvasConfig {
    fn default() -> Self {
        Self {
            ratio: original(),
            width: width_hd(),
            height: height_hd(),
            background: None,
            rest: Map::new(),
        }
    }
}

impl CanvasConfig {
    #[must_use]
    pub fn ratio_kind(&self) -> CanvasRatio {
        CanvasRatio::parse(&self.ratio)
    }
}

fn default_ceiling() -> Option<f32> {
    Some(Mastering::DEFAULT_CEILING)
}

/// How the project's sound is mastered, in playback and in an export that
/// names no other: one gain to a loudness target, then a true-peak
/// limiter. The app's own; stored as `cutlass_mastering`, and left out
/// while it is the default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mastering {
    /// The true peak, in dBTP, the sound is held under; `null` turns the
    /// limiter off. A missing value is [`Mastering::DEFAULT_CEILING`].
    #[serde(default = "default_ceiling")]
    pub ceiling: Option<f32>,
    /// The integrated loudness, in LUFS, the whole mix is brought to;
    /// `None` keeps its own.
    #[serde(default)]
    pub loudness: Option<f32>,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Mastering {
    /// The ceiling unless one is set: the usual delivery ceiling.
    pub const DEFAULT_CEILING: f32 = -1.0;
    /// The lowest and highest ceilings, in dBTP.
    pub const MIN_CEILING: f32 = -24.0;
    pub const MAX_CEILING: f32 = 0.0;
    /// The quietest and loudest loudness targets, in LUFS.
    pub const MIN_LOUDNESS: f32 = -40.0;
    pub const MAX_LOUDNESS: f32 = -5.0;

    /// Whether the ceiling and the target are in range.
    #[must_use]
    pub fn in_range(&self) -> bool {
        let ceiling = self
            .ceiling
            .is_none_or(|level| (Self::MIN_CEILING..=Self::MAX_CEILING).contains(&level));
        let loudness = self
            .loudness
            .is_none_or(|level| (Self::MIN_LOUDNESS..=Self::MAX_LOUDNESS).contains(&level));
        ceiling && loudness
    }

    /// Whether this is the default, which is not stored.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

impl Default for Mastering {
    /// The limiter at [`Mastering::DEFAULT_CEILING`] and no loudness target.
    fn default() -> Self {
        Self {
            ceiling: default_ceiling(),
            loudness: None,
            rest: Map::new(),
        }
    }
}

/// Switches that change the edit. The rest of `config` is kept and not interpreted.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct DraftConfig {
    /// The magnetic main track. Off leaves gaps between main clips.
    #[serde(default)]
    pub maintrack_adsorb: bool,
    #[serde(default)]
    pub video_mute: bool,
    #[serde(default)]
    pub subtitle_sync: bool,
    #[serde(default)]
    pub lyrics_sync: bool,
    #[serde(default)]
    pub voice_change_sync: bool,
    #[serde(default)]
    pub use_float_render: bool,
    #[serde(default)]
    pub hdr_vivid: bool,
    #[serde(default)]
    pub material_save_mode: i32,
    /// Free layer: picture clips are stacked by their own layer, set by
    /// Arrange, rather than by their tracks. The app's own.
    #[serde(
        default,
        rename = "cutlass_free_layer",
        skip_serializing_if = "is_false"
    )]
    pub free_layer: bool,
    /// A lane was added on purpose since edits began dropping the lanes
    /// they empty, so an empty lane here is meant and opening the project
    /// keeps it. Without this mark, a project may be from before that
    /// rule, and opening it clears its empty lanes. The app's own.
    #[serde(
        default,
        rename = "cutlass_lanes_kept",
        skip_serializing_if = "is_false"
    )]
    pub lanes_kept: bool,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_false(value: &bool) -> bool {
    !*value
}

/// The cover picture's file name in the project folder, as the reference
/// editor's `draft_meta_info.json` names it under `draft_cover`.
pub const COVER_FILE: &str = "draft_cover.jpg";

/// The project card's picture at home: the timeline's first frame as the
/// compositor draws it, kept apart from the cover the user picks.
pub const THUMBNAIL_FILE: &str = "cutlass_thumbnail.jpg";

/// Where the project's cover came from. The picture itself is
/// [`COVER_FILE`] in the project folder, drawn when the cover was picked, so
/// it does not follow later edits. The app's own; stored as `cutlass_cover`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Cover {
    /// The timeline's picture at `time`.
    Frame { time: Micros },
    /// A picture from disk, cut to the canvas.
    Image { path: String },
}

/// One cut. `draft_info.json` is this object.
///
/// Time is microseconds. Ids are UUID strings. A segment points at materials by id.
/// Keys this model does not name stay in `rest`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Draft {
    pub id: DraftId,
    pub version: i64,
    #[serde(default)]
    pub new_version: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub duration: Micros,
    #[serde(default)]
    pub create_time: i64,
    #[serde(default)]
    pub update_time: i64,
    #[serde(default = "default_fps")]
    pub fps: f64,
    #[serde(default)]
    pub is_drop_frame_timecode: bool,
    /// An int. `-1` unknown, `0` none, `2` SDR 2020, `67` HLG, `2084` PQ.
    /// A missing value is 0. Other ints stay as stored.
    #[serde(default)]
    pub color_space: i32,
    #[serde(default)]
    pub canvas_config: CanvasConfig,
    #[serde(default)]
    pub config: DraftConfig,
    #[serde(default)]
    pub tracks: Vec<Track>,
    #[serde(default)]
    pub materials: Materials,
    #[serde(default, deserialize_with = "crate::serde_util::null_as_default")]
    pub relationships: Vec<Relationship>,
    #[serde(default)]
    pub render_index_track_mode_on: bool,
    #[serde(default)]
    pub free_render_index_mode_on: bool,
    #[serde(default)]
    pub mixed_track_mode_on: bool,
    #[serde(default = "video_draft")]
    pub draft_type: String,
    #[serde(default)]
    pub source: String,
    /// The easing curves keys point at through `graphID`.
    #[serde(default, deserialize_with = "crate::serde_util::null_as_default")]
    pub keyframe_graph_list: Vec<KeyframeGraph>,
    /// The project's cover, when one was picked.
    #[serde(
        default,
        rename = "cutlass_cover",
        skip_serializing_if = "Option::is_none"
    )]
    pub cover: Option<Cover>,
    /// How the sound is mastered.
    #[serde(
        default,
        rename = "cutlass_mastering",
        skip_serializing_if = "Mastering::is_default"
    )]
    pub mastering: Mastering,
    /// Where a frameless compound puts this draft's clips while it is
    /// drawn as a group: lent to a copy of the compound's child draft for
    /// one frame, never stored or read from a file.
    #[serde(skip)]
    pub group_pose: Option<crate::GroupPose>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Draft {
    /// 1920×1080, original ratio, 30 fps, magnet on, and one empty main track.
    ///
    /// `version` is 360000 and `new_version` is 189.0.0.
    pub fn empty(id: impl Into<DraftId>) -> Self {
        Self {
            id: id.into(),
            version: 360_000,
            new_version: crate::Protocol::BUILD.to_string(),
            name: String::new(),
            duration: Micros(0),
            create_time: 0,
            update_time: 0,
            fps: 30.0,
            is_drop_frame_timecode: false,
            color_space: 0,
            canvas_config: CanvasConfig::default(),
            config: DraftConfig {
                maintrack_adsorb: true,
                ..DraftConfig::default()
            },
            tracks: vec![Track::main("main")],
            materials: Materials::default(),
            relationships: Vec::new(),
            render_index_track_mode_on: false,
            free_render_index_mode_on: false,
            mixed_track_mode_on: false,
            draft_type: video_draft(),
            source: "default".to_owned(),
            keyframe_graph_list: Vec::new(),
            cover: None,
            mastering: Mastering::default(),
            group_pose: None,
            rest: Map::new(),
        }
    }

    #[must_use]
    pub fn main_track(&self) -> Option<&Track> {
        self.tracks.iter().find(|track| track.is_main())
    }

    /// The rational rate for the stored `fps` number. Drop frame is a label, not this rate.
    #[must_use]
    pub fn frame_rate(&self) -> Option<FrameRate> {
        FrameRate::from_stored_fps(self.fps)
    }

    #[must_use]
    pub fn timecode(&self, time: Micros) -> Option<TimecodeLabel> {
        self.frame_rate()?.label(time, self.is_drop_frame_timecode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::MaterialRef;
    use crate::time::FrameRate;

    #[test]
    fn an_empty_cut_has_one_main_track() {
        let draft = Draft::empty("D");
        assert_eq!(draft.version, 360_000);
        assert_eq!(draft.canvas_config.ratio_kind(), CanvasRatio::Original);
        assert_eq!(draft.canvas_config.width, 1920);
        assert!(draft.config.maintrack_adsorb);
        assert_eq!(draft.tracks.len(), 1);
        assert!(draft.main_track().unwrap().is_main());
        let back: Draft = serde_json::from_str(&serde_json::to_string(&draft).unwrap()).unwrap();
        assert_eq!(back, draft);
    }

    #[test]
    fn a_null_relationship_list_is_empty() {
        let draft: Draft =
            serde_json::from_str(r#"{"id":"D","version":360000,"relationships":null}"#).unwrap();
        assert!(draft.relationships.is_empty());
    }

    #[test]
    fn unnamed_root_keys_survive() {
        let draft: Draft = serde_json::from_str(
            r#"{"id":"D","version":360000,"new_version":"189.0.0","fps":30.0,"color_space":-1,"draft_type":"video","canvas_config":{"ratio":"original","width":1080,"height":1920,"background":null},"config":{"maintrack_adsorb":false,"export_range":null},"tracks":[],"materials":{"texts":[{"id":"t","type":"text","content":"hi"}]},"time_marks":null}"#,
        )
        .unwrap();
        assert_eq!(draft.color_space, -1);
        assert!(!draft.config.maintrack_adsorb);
        assert!(draft.config.rest["export_range"].is_null());
        assert!(draft.rest["time_marks"].is_null());
        assert_eq!(draft.canvas_config.height, 1920);
        assert!(matches!(
            draft.materials.get("t"),
            Some(MaterialRef::Text(text)) if text.content == "hi"
        ));
    }

    #[test]
    fn canvas_keeps_unnamed_keys() {
        let canvas: CanvasConfig = serde_json::from_str(
            r#"{"ratio":"original","width":1920,"height":1080,"background":null,"future_canvas":1}"#,
        )
        .unwrap();
        assert_eq!(canvas.rest["future_canvas"], 1);
        assert_eq!(serde_json::to_value(&canvas).unwrap()["future_canvas"], 1);
    }

    #[test]
    fn the_stored_fps_is_the_frame_rate_and_drop_frame_is_a_label() {
        let draft = Draft::empty("D");
        assert_eq!(draft.frame_rate(), Some(FrameRate::FPS_30));
        assert_eq!(draft.timecode(Micros(0)).unwrap().format(), "00:00:00:00");
        assert_eq!(
            draft.timecode(Micros(1_000_000)).unwrap().format(),
            "00:00:01:00"
        );
        let mut drop = draft;
        drop.fps = 29.97;
        drop.is_drop_frame_timecode = true;
        assert_eq!(drop.frame_rate(), Some(FrameRate::FPS_29_97));
        assert_eq!(drop.timecode(Micros(0)).unwrap().format(), "00:00:00;00");
    }

    #[test]
    fn the_cover_is_stored_as_the_apps_own_and_the_reference_key_is_kept() {
        let mut draft = Draft::empty("d");
        let bare = serde_json::to_value(&draft).unwrap();
        assert!(bare.get("cutlass_cover").is_none());
        draft.cover = Some(Cover::Frame {
            time: Micros(1_500_000),
        });
        draft.rest.insert("cover".to_owned(), Value::Null);
        let json = serde_json::to_value(&draft).unwrap();
        assert_eq!(
            json["cutlass_cover"],
            serde_json::json!({ "kind": "frame", "time": 1_500_000 })
        );
        assert!(json["cover"].is_null());
        let back: Draft = serde_json::from_value(json).unwrap();
        assert_eq!(back, draft);
        let image: Cover =
            serde_json::from_value(serde_json::json!({ "kind": "image", "path": "/a.png" }))
                .unwrap();
        assert_eq!(
            image,
            Cover::Image {
                path: "/a.png".to_owned()
            }
        );
    }

    #[test]
    fn mastering_is_left_out_while_default_and_round_trips_when_set() {
        // An older draft has none: the limiter at -1 dBTP, no target.
        let mut draft = Draft::empty("d");
        let bare = serde_json::to_value(&draft).unwrap();
        assert!(bare.get("cutlass_mastering").is_none());
        let back: Draft = serde_json::from_value(bare).unwrap();
        assert_eq!(back.mastering, Mastering::default());
        assert_eq!(back.mastering.ceiling, Some(-1.0));
        // A set one is stored, the limiter turned off as null, and a key
        // this model does not name survives.
        draft.mastering = Mastering {
            ceiling: None,
            loudness: Some(-14.0),
            rest: Map::new(),
        };
        draft
            .mastering
            .rest
            .insert("later".to_owned(), Value::from(3));
        let json = serde_json::to_value(&draft).unwrap();
        assert_eq!(
            json["cutlass_mastering"],
            serde_json::json!({ "ceiling": null, "loudness": -14.0, "later": 3 })
        );
        let back: Draft = serde_json::from_value(json).unwrap();
        assert_eq!(back, draft);
        // A stored one naming only a target keeps the default ceiling.
        let partial: Mastering =
            serde_json::from_value(serde_json::json!({ "loudness": -16.0 })).unwrap();
        assert_eq!(partial.ceiling, Some(Mastering::DEFAULT_CEILING));
        assert_eq!(partial.loudness, Some(-16.0));
    }

    #[test]
    fn a_lent_group_pose_is_not_written_or_read() {
        let mut draft = Draft::empty("d");
        draft.group_pose = Some(crate::GroupPose::IDENTITY);
        let stored = serde_json::to_value(&draft).unwrap();
        assert!(stored.get("group_pose").is_none());
        let read: Draft = serde_json::from_value(stored).unwrap();
        assert_eq!(read.group_pose, None);
    }
}
