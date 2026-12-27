//! A camera whose file has no sound track, in a project that never said so.

use cutlass_model::Draft;
use cutlass_session::Session;

use super::super::{Media, MediaInfo, Registry};
use super::sync::cameras;
use super::{
    CountMcp, CountPlayer, Exporter, Follow, Gate, Pack, Runner, Search, Talk, Temp, ToolCall,
};
use crate::draft::DraftTools;
use crate::r#loop::ToolSink;
use crate::mcp::McpClient;
use crate::settings_tool::SettingsTool;

/// Files with a picture, `/media/m-b.mp4` with sound and the rest without.
/// `/media/gone.mp4` is not there.
#[derive(Default)]
struct Files(Vec<String>);

impl Media for Files {
    fn probe(&mut self, path: &str) -> Result<MediaInfo, String> {
        self.0.push(path.to_owned());
        if path.contains("gone") {
            return Err("No such file or directory".to_owned());
        }
        let mut streams = vec!["video".to_owned()];
        if path.contains("m-b") {
            streams.push("audio".to_owned());
        }
        Ok(MediaInfo {
            animations: Vec::new(),
            kind: "video".to_owned(),
            duration_us: 20_000_000,
            width: 1920,
            height: 1080,
            streams,
        })
    }
}

type Tools =
    Registry<CountPlayer, Files, Talk, Search, Pack, Exporter, Runner, Gate, CountMcp, Follow>;

/// The three clips, saying `claimed` of the cameras' sound as a project
/// from before the no-sound mark can.
fn tools(temp: &Temp, claimed: bool, edit: impl FnOnce(&mut Draft)) -> Tools {
    let mut draft = cameras();
    for video in &mut draft.materials.videos {
        video.has_audio = claimed;
    }
    edit(&mut draft);
    Registry::new(
        DraftTools::new(Session::open(draft)),
        SettingsTool::open(temp.file()).unwrap(),
        CountPlayer::default(),
        Files::default(),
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

/// Send `requests`, and what was answered: an error is `Err`.
fn apply(tools: &mut Tools, dry_run: bool, requests: serde_json::Value) -> Result<String, String> {
    let said = tools.run_tool(&ToolCall {
        id: "i".to_owned(),
        name: "draft.apply".to_owned(),
        arguments: serde_json::json!({
            "expected_revision": tools.draft.session().revision(),
            "dry_run": dry_run,
            "requests": requests,
        })
        .to_string(),
    });
    if said.is_error {
        Err(said.content)
    } else {
        Ok(said.content)
    }
}

/// Both cameras in one clip, with the recorder too when `recorder`.
fn create(sound: Option<&str>, recorder: bool) -> serde_json::Value {
    let angle = |id: &str, clip: &str| serde_json::json!({"id": id, "clips": [{"segment_id": clip, "start": 0}]});
    let mut angles = vec![angle("wide", "a"), angle("close", "b")];
    if recorder {
        angles.push(angle("mic", "music-1"));
    }
    let mut made = serde_json::json!({"op": "create_multicam", "segment_id": "cam",
        "material_id": "cams", "angles": angles});
    if let Some(sound) = sound {
        made["sound"] = sound.into();
    }
    made
}

fn hear(angle: &str) -> serde_json::Value {
    serde_json::json!({"op": "set_multicam_sound", "segment_id": "cam", "angle": angle})
}

fn heard(tools: &Tools) -> Option<String> {
    let made = &tools.draft.session().draft().materials.drafts[0];
    made.multicam.as_ref().unwrap().sound.clone()
}

#[test]
fn a_camera_with_no_sound_track_is_refused_whatever_the_project_says() {
    let temp = Temp::new();
    for claimed in [false, true] {
        let mut tools = tools(&temp, claimed, |_| {});
        let refused = |said: Result<String, String>| {
            let said = said.unwrap_err();
            assert!(said.contains("angle \"wide\" has no sound"), "{said}");
        };
        refused(apply(
            &mut tools,
            false,
            serde_json::json!([create(Some("wide"), true)]),
        ));
        assert_eq!(tools.draft.session().revision(), 0);
        apply(&mut tools, false, serde_json::json!([create(None, true)])).unwrap();
        assert_eq!(heard(&tools).as_deref(), Some("mic"));
        for dry_run in [true, false] {
            refused(apply(
                &mut tools,
                dry_run,
                serde_json::json!([hear("wide")]),
            ));
        }
        assert_eq!(tools.draft.session().revision(), 1);
        assert_eq!(heard(&tools).as_deref(), Some("mic"));
        apply(&mut tools, false, serde_json::json!([hear("close")])).unwrap();
        assert_eq!(heard(&tools).as_deref(), Some("close"));
    }
}

#[test]
fn a_clip_made_and_given_its_sound_in_one_go_is_read_as_well() {
    let temp = Temp::new();
    let mut tools = tools(&temp, false, |_| {});
    let asked = serde_json::json!([create(Some("close"), false), hear("wide")]);
    let said = apply(&mut tools, false, asked).unwrap_err();
    assert!(said.contains("request 1"), "{said}");
    assert!(said.contains("angle \"wide\" has no sound"), "{said}");
    assert!(tools.draft.session().draft().materials.drafts.is_empty());
}

#[test]
fn the_sound_chosen_when_none_is_named_is_from_a_camera_that_has_some() {
    let temp = Temp::new();
    let mut tools = tools(&temp, false, |_| {});
    apply(&mut tools, false, serde_json::json!([create(None, false)])).unwrap();
    assert_eq!(heard(&tools).as_deref(), Some("close"));
}

#[test]
fn a_file_that_cannot_be_read_is_not_called_silent_and_other_edits_read_none() {
    let temp = Temp::new();
    let mut tools = tools(&temp, false, |draft| {
        draft.materials.videos[0].path = "/media/gone.mp4".to_owned();
    });
    let name = serde_json::json!([{"op": "set_project_name", "name": "n"}]);
    apply(&mut tools, false, name).unwrap();
    assert!(tools.media.0.is_empty());
    apply(
        &mut tools,
        false,
        serde_json::json!([create(Some("wide"), true)]),
    )
    .unwrap();
    assert_eq!(heard(&tools).as_deref(), Some("wide"));
    assert_eq!(tools.media.0, ["/media/gone.mp4"], "only the one asked for");
}
