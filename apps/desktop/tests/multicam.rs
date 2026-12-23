//! A multi-camera edit through `cutlass mcp`, end to end: the real process
//! makes the cameras' movies, lines them up, cuts between them and exports
//! the result, whose own frames are then looked at.

#![cfg(test)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use cutlass_model::{
    Draft, MaterialAudio, MaterialColorConfig, Micros, Segment, TimeRange, Track, TrackType,
};
use serde_json::{Value, json};

const SECOND: i64 = 1_000_000;
const RATE: u32 = 48_000;
/// How long the moment every camera filmed is.
const WHOLE: i64 = 12;

/// A folder for everything the test makes, the child's home too, so it
/// reads no settings of the user's. Removed when the test ends.
struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("cutlass-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("home");
        // As the child sees it, past any link in the temporary folder.
        Self(root.canonicalize().expect("home"))
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `cutlass mcp` serving one project.
struct Client {
    child: Child,
    answers: Receiver<String>,
    asked: u64,
}

impl Client {
    fn serve(home: &Home, project: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_cutlass"))
            .arg("mcp")
            .arg(project)
            .env("HOME", &home.0)
            .env_remove("XDG_DATA_HOME")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("cutlass mcp");
        let stdout = child.stdout.take().expect("stdout");
        let (send, answers) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            answers,
            asked: 0,
        }
    }

    /// Calls `tool`: its text, or its text as an error.
    fn tool(&mut self, tool: &str, arguments: Value) -> Result<String, String> {
        self.asked += 1;
        let message = json!({"jsonrpc":"2.0","id":self.asked,"method":"tools/call",
            "params":{"name":tool,"arguments":arguments}});
        let stdin = self.child.stdin.as_mut().expect("stdin");
        stdin
            .write_all(format!("{message}\n").as_bytes())
            .and_then(|()| stdin.flush())
            .expect("write");
        let answer = self
            .answers
            .recv_timeout(Duration::from_secs(600))
            .expect("an answer");
        let answer: Value = serde_json::from_str(&answer).expect("an answer in JSON");
        let text = answer["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("{tool}: {answer}"))
            .to_owned();
        if answer["result"]["isError"] == json!(true) {
            Err(text)
        } else {
            Ok(text)
        }
    }

    fn input(&mut self, tool: &str, input: &str) -> String {
        self.tool(tool, json!({ "input": input }))
            .unwrap_or_else(|error| panic!("{tool} {input}: {error}"))
    }

    fn revision(&mut self) -> u64 {
        let project = self.input("draft_query", "project");
        project
            .strip_prefix("revision=")
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|number| number.parse().ok())
            .unwrap_or_else(|| panic!("no revision in {project}"))
    }

    fn apply(&mut self, requests: &Value) -> Result<String, String> {
        let revision = self.revision();
        self.tool(
            "draft_apply",
            json!({"expected_revision": revision, "requests": requests}),
        )
    }

    /// Asks `tool` for the job `job` until it is over.
    fn wait(&mut self, tool: &str, job: &str) -> String {
        let until = Instant::now() + Duration::from_secs(600);
        loop {
            let answer = self.input(tool, job);
            if !answer.starts_with("pending") && !answer.starts_with("running") {
                return answer;
            }
            assert!(Instant::now() < until, "{tool} {job}: {answer}");
        }
    }

    /// Exports the project to `path`.
    fn export(&mut self, path: &Path) {
        let started = self.input("export_start", &format!("new {}", path.display()));
        let job = word_after(&started, "job=");
        self.wait("export_poll", &job);
        assert!(path.is_file(), "no {}", path.display());
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn word_after(text: &str, key: &str) -> String {
    text.split_once(key)
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .unwrap_or_else(|| panic!("no {key} in {text}"))
        .to_owned()
}

/// The whole rest of the line that starts with `name=`.
fn line<'a>(text: &'a str, name: &str) -> &'a str {
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("{name}=")))
        .unwrap_or_else(|| panic!("no {name}= in {text}"))
}

/// The sound of the moment: bursts of noise at uneven times, always the
/// same.
fn room() -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
    };
    let total = (WHOLE * i64::from(RATE)) as usize;
    let mut sound = vec![0.0_f32; total];
    let mut at = 0;
    while at < total {
        let length = ((next().abs() * 0.4 + 0.1) * RATE as f32) as usize;
        let loud = next().abs() * 0.5 + 0.2;
        // Held a few samples each, so the noise is low enough for any codec.
        let mut held = 0.0;
        for (index, sample) in sound.iter_mut().skip(at).take(length).enumerate() {
            if index % 12 == 0 {
                held = next() * loud;
            }
            *sample = held;
        }
        at += length + ((next().abs() * 0.6 + 0.05) * RATE as f32) as usize;
    }
    sound
}

/// The part of the moment from `from` microseconds for `seconds`, as loud
/// as `gain` of it.
fn part(room: &[f32], from: i64, seconds: i64, gain: f32) -> Vec<f32> {
    let from = (from * i64::from(RATE) / SECOND) as usize;
    room[from..from + (seconds * i64::from(RATE)) as usize]
        .iter()
        .map(|sample| sample * gain)
        .collect()
}

fn write_wav(path: &Path, samples: &[f32]) {
    let data = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(samples.len() * 2 + 44);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&RATE.to_le_bytes());
    bytes.extend_from_slice(&(RATE * 2).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&((sample.clamp(-1.0, 1.0) * 30_000.0) as i16).to_le_bytes());
    }
    std::fs::write(path, bytes).expect("wav");
}

fn small() -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = 320;
    draft.canvas_config.height = 180;
    // Few frames, as an unoptimized encoder writes them all.
    draft.fps = 10.0;
    draft
}

/// A movie of `seconds` of one `color` with the sound `sound`, exported by
/// Cutlass itself.
fn camera(home: &Home, name: &str, color: &str, seconds: i64, sound: &[f32]) -> PathBuf {
    let folder = home.0.join(format!("making-{name}"));
    std::fs::create_dir_all(&folder).expect("folder");
    write_wav(&folder.join("sound.wav"), sound);
    let mut draft = small();
    draft.materials.material_colors.push(MaterialColorConfig {
        id: "color".into(),
        is_color_clip: true,
        solid_color: color.to_owned(),
        ..MaterialColorConfig::default()
    });
    draft.materials.audios.push(MaterialAudio {
        id: "sound".into(),
        path: "sound.wav".to_owned(),
        duration: Micros(seconds * SECOND),
        ..MaterialAudio::default()
    });
    let whole = TimeRange::new(0, seconds * SECOND);
    draft.tracks[0]
        .segments
        .push(Segment::new("picture", "color", whole.clone()));
    let mut lane = Track::main("lane");
    lane.kind = TrackType::Audio;
    let mut clip = Segment::new("heard", "sound", whole.clone());
    clip.source_range = Some(whole);
    lane.segments.push(clip);
    draft.tracks.push(lane);
    draft.duration = Micros(seconds * SECOND);
    cutlass_store::Folder::new(draft)
        .save(&folder)
        .expect("save");
    let movie = home.0.join(format!("{name}.mp4"));
    Client::serve(home, &folder).export(&movie);
    movie
}

/// Which camera's color the middle of the picture at `path` is.
fn seen(path: &Path) -> &'static str {
    let picture = image::open(path).expect("still").to_rgb8();
    let image::Rgb([red, green, blue]) =
        *picture.get_pixel(picture.width() / 2, picture.height() / 2);
    match (red > 150, green > 150, blue > 150) {
        (true, false, false) => "wide",
        (false, true, false) => "close",
        (false, false, true) => "side",
        _ => panic!("{red} {green} {blue} is no camera's color"),
    }
}

/// Three cameras and a recorder that ran at different times are lined up,
/// made one clip, cut with one request, read back, undone and redone, and
/// exported; the movie shows the right camera on both sides of every cut.
#[test]
fn an_agent_syncs_cuts_and_exports_a_multi_camera_edit() {
    let home = Home::new("mcp-multicam");
    let room = room();
    // When each began, in microseconds into the moment, and for how long.
    let began = [
        ("wide", 0, WHOLE),
        ("close", 3_200_000, 7),
        ("side", 5_000_000, 5),
        ("mic", 1_500_000, 10),
    ];
    let color = |name: &str| match name {
        "wide" => "0xFFFF0000",
        "close" => "0xFF00FF00",
        _ => "0xFF0000FF",
    };
    let project = home.0.join("edit");
    std::fs::create_dir_all(&project).expect("project");
    cutlass_store::Folder::new(small())
        .save(&project)
        .expect("save");
    let mut requests = Vec::new();
    for (index, (name, from, seconds)) in began.into_iter().enumerate() {
        let sound = part(&room, from, seconds, 1.0 - index as f32 * 0.2);
        let (kind, path) = if name == "mic" {
            let path = home.0.join("mic.wav");
            write_wav(&path, &sound);
            ("audio", path)
        } else {
            let path = camera(&home, name, color(name), seconds, &sound);
            ("video", path)
        };
        let mut medium = json!({ "id": format!("m-{name}"), "path": path });
        if kind == "video" {
            medium["type"] = json!("video");
        }
        requests.push(json!({"op":"import","medium":{kind: medium}}));
        requests.push(json!({"op":"insert_track","track_id":format!("t-{name}"),"kind":kind}));
        let range = json!({"start":0,"duration":seconds * SECOND});
        requests.push(
            json!({"op":"place","track_id":format!("t-{name}"),"segment":{
            "id":name,"material_id":format!("m-{name}"),
            "target_timerange":range,"source_timerange":range}}),
        );
    }
    let mut mcp = Client::serve(&home, &project);
    mcp.apply(&json!(requests)).expect("the footage goes in");

    // Sync: it changes nothing and says where each clip starts.
    let before = mcp.revision();
    let refused = mcp
        .tool("sync_start", json!({"clips":["wide","gone"]}))
        .expect_err("an unknown clip");
    assert!(refused.contains("no clip has the id gone"), "{refused}");
    let started = mcp
        .tool("sync_start", json!({"clips":["wide","close","side","mic"]}))
        .expect("sync");
    let job = word_after(&started, "job=");
    let found = mcp.wait("sync_poll", &job);
    assert_eq!(mcp.revision(), before);
    for (name, from, _) in began {
        let said = found
            .lines()
            .find(|line| line.starts_with(&format!("clip={name} ")))
            .unwrap_or_else(|| panic!("no {name} in {found}"));
        assert!(said.contains(" sure=yes "), "{said}");
        let start: i64 = word_after(said, "start=").parse().expect("a time");
        assert!((start - from).abs() <= 15_000, "{said}, not {from}");
    }

    // Its answer makes the clip as it is.
    let angles: Value = serde_json::from_str(line(&found, "angles")).expect("angles");
    let sound = line(&found, "sound").to_owned();
    let angle_of = |clip: &str| -> String {
        let angles = angles.as_array().expect("a list");
        let angle = angles
            .iter()
            .find(|angle| angle["clips"][0]["segment_id"] == clip);
        angle.expect("an angle")["id"]
            .as_str()
            .expect("an id")
            .to_owned()
    };
    assert_eq!(sound, angle_of("mic"));
    mcp.apply(
        &json!([{"op":"create_multicam","segment_id":"cam","material_id":"cam-draft",
        "angles":angles,"sound":sound}]),
    )
    .expect("the clip is made");
    // The first job was for the draft before.
    assert_eq!(mcp.input("sync_poll", &job), "stale");
    let made = mcp.input("draft_query", "segment cam");
    assert!(
        made.contains(&format!(" sound={sound} follow=false angles=4")),
        "{made}"
    );
    // Its kept sound is heard, for its words and for its loudness. Where the
    // speech model is not on this machine, the answer says that instead.
    if let Err(why) = mcp.tool("speech_start", json!({"input":"0 9000000"})) {
        assert!(!why.contains("nothing with sound"), "{why}");
    }
    let level = mcp.input("audio_normalize", "cam lufs=-20");
    assert!(level.contains("cam lufs="), "{level}");
    let revision = mcp.revision().to_string();
    mcp.input("draft_undo", &revision);
    let track = word_after(&made, "track=");
    let uncut = mcp.input("draft_query", &format!("track {track}"));

    // The whole edit is one request, and one undo.
    let cuts = [
        (0, "wide"),
        (4_000_000, "close"),
        (7_000_000, "side"),
        (9_000_000, "wide"),
    ];
    let list: Vec<Value> = cuts
        .iter()
        .map(|(at, clip)| json!({"at":at,"angle":angle_of(clip)}))
        .collect();
    let late = json!([{"op":"cut_angles","segment_id":"cam",
        "cuts":[{"at":90_000_000,"angle":angle_of("wide")}]}]);
    mcp.apply(&late).expect_err("a cut outside the clip");
    mcp.apply(&json!([{"op":"cut_angles","segment_id":"cam","cuts":list,"replace":true}]))
        .expect("the cut list");
    let cut = mcp.input("draft_query", &format!("track {track}"));
    for (index, (at, clip)) in cuts.iter().enumerate() {
        let end = cuts
            .get(index + 1)
            .map_or(WHOLE * SECOND, |(next, _)| *next);
        let shown = format!("@{at}+{}[angle={}]", end - at, angle_of(clip));
        assert!(cut.contains(&shown), "no {shown} in {cut}");
    }
    let clips = |track: &str| {
        track
            .split_once(' ')
            .map(|(_, rest)| rest.to_owned())
            .expect("a track")
    };
    let revision = mcp.revision().to_string();
    mcp.input("draft_undo", &revision);
    let undone = mcp.input("draft_query", &format!("track {track}"));
    assert_eq!(clips(&undone), clips(&uncut));
    let revision = mcp.revision().to_string();
    mcp.input("draft_redo", &revision);
    let redone = mcp.input("draft_query", &format!("track {track}"));
    assert_eq!(clips(&redone), clips(&cut));

    let movie = home.0.join("edit.mp4");
    mcp.export(&movie);
    let probed = mcp.input("media_probe", &movie.display().to_string());
    assert!(
        probed.contains("video") && probed.contains("audio"),
        "{probed}"
    );
    drop(mcp);

    // Look at the movie itself, the frames on both sides of each cut.
    let viewing = home.0.join("viewing");
    std::fs::create_dir_all(&viewing).expect("folder");
    cutlass_store::Folder::new(small())
        .save(&viewing)
        .expect("save");
    let mut viewer = Client::serve(&home, &viewing);
    let whole = json!({"start":0,"duration":WHOLE * SECOND - 100_000});
    viewer
        .apply(&json!([
            {"op":"import","medium":{"video":{"id":"m","type":"video","path":movie}}},
            {"op":"insert_track","track_id":"t","kind":"video"},
            {"op":"place","track_id":"t","segment":{"id":"movie","material_id":"m",
                "target_timerange":whole,"source_timerange":whole}},
        ]))
        .expect("the movie goes in");
    for (time, camera) in [
        (100_000, "wide"),
        (3_950_000, "wide"),
        (4_050_000, "close"),
        (6_950_000, "close"),
        (7_050_000, "side"),
        (8_950_000, "side"),
        (9_050_000, "wide"),
        (11_800_000, "wide"),
    ] {
        viewer.input("player_seek", &time.to_string());
        let still = home.0.join(format!("at-{time}.png"));
        viewer.export(&still);
        assert_eq!(seen(&still), camera, "at {time}");
    }
}
