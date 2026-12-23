//! A 3D model over MCP with no window: from the probe to an exported file.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cutlass_agent::{ToolCall, ToolOutcome};
use cutlass_glb::testing::{Glb, cube};
use serde_json::{Value, json};

use super::Own;

/// A project of its own, the files brought to it, and the host that has it
/// open.
struct Hosted {
    own: Option<Own>,
    folder: PathBuf,
}

impl Hosted {
    fn new(name: &str) -> Self {
        let folder =
            std::env::temp_dir().join(format!("cutlass-mcp-model-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let mut draft = cutlass_model::Draft::empty("draft");
        draft.tracks[0].id = cutlass_model::TrackId::new("main");
        (draft.canvas_config.width, draft.canvas_config.height) = (640, 360);
        cutlass_store::Folder::new(draft)
            .save(&folder.join("project"))
            .unwrap();
        let mut hosted = Self { own: None, folder };
        hosted.open();
        hosted
    }

    /// Opens the project, as it is saved.
    fn open(&mut self) {
        self.own = None;
        let wake: cutlass_agent::Wake = Arc::new(|| {});
        let own = Own::open(&self.project(), &self.folder.join("settings.json"), &wake);
        self.own = Some(own.ok().unwrap());
    }

    fn project(&self) -> PathBuf {
        self.folder.join("project")
    }

    fn call(&mut self, name: &str, arguments: &str) -> ToolOutcome {
        self.own.as_mut().unwrap().run(&ToolCall {
            id: "call".to_owned(),
            name: name.to_owned(),
            arguments: arguments.to_owned(),
        })
    }

    /// What a call that went well said.
    fn said(&mut self, name: &str, arguments: &str) -> String {
        let outcome = self.call(name, arguments);
        assert!(!outcome.is_error, "{name}: {}", outcome.content);
        outcome.content
    }

    fn apply(&mut self, dry_run: bool, requests: &Value) -> Result<String, String> {
        let project = self.said("draft.query", "project");
        let revision: u64 = project
            .strip_prefix("revision=")
            .and_then(|rest| rest.split(' ').next())
            .unwrap()
            .parse()
            .unwrap();
        let outcome = self.call(
            "draft.apply",
            &json!({"expected_revision": revision, "dry_run": dry_run, "requests": requests})
                .to_string(),
        );
        if outcome.is_error {
            Err(outcome.content)
        } else {
            Ok(outcome.content)
        }
    }

    /// The files kept in the project, by name.
    fn kept(&self) -> Vec<String> {
        let Ok(folder) = std::fs::read_dir(self.project().join("Resources")) else {
            return Vec::new();
        };
        let mut names: Vec<String> = folder
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort_unstable();
        names
    }

    /// `glb` as `name`.gltf with its files beside it, in a folder of its own.
    fn gltf(&self, name: &str, glb: &Glb) -> PathBuf {
        let folder = self.folder.join("from").join(name);
        let (text, files) = glb.apart();
        for (beside, bytes) in &files {
            let path = folder.join(beside);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }
        let path = folder.join(format!("{name}.gltf"));
        std::fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        self.own = None;
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

/// A red cube that slides for two seconds.
fn robot(name: &str) -> Glb {
    let mut glb = cube(json!({"pbrMetallicRoughness": {
        "baseColorFactor": [0.8, 0.02, 0.02, 1.0], "metallicFactor": 0.0}}));
    let times = glb.floats(&[[0.0], [2.0]]);
    let places = glb.floats(&[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]);
    glb.push(
        "animations",
        json!({
            "name": name,
            "samplers": [{"input": times, "output": places}],
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
        }),
    );
    glb
}

fn import(id: &str, path: &Path) -> Value {
    json!({"op": "import", "medium": {"video": {"id": id, "path": path}}})
}

fn place(id: &str, material: &str) -> Value {
    json!({"op": "place", "track_id": "main", "segment": {"id": id, "material_id": material,
        "target_timerange": {"start": 0, "duration": 1_000_000}}})
}

#[test]
fn a_gltf_is_probed_packed_once_and_left_out_when_the_edit_is_refused() {
    let mut host = Hosted::new("pack");
    let path = host.gltf("robot", &robot("Slide"));
    assert_eq!(
        host.said("media.probe", &path.to_string_lossy()),
        "type=model duration=4000000 width=1000 height=1000 1 animation: 0 \"Slide\" 2000000"
    );

    let bring = json!([import("m", &path), place("a", "m")]);
    host.apply(true, &bring).unwrap();
    assert!(host.kept().is_empty(), "a dry run wrote {:?}", host.kept());
    let gone = json!([import("m", &path), {"op": "remove", "segment_id": "nobody"}]);
    host.apply(false, &gone).unwrap_err();
    assert!(host.kept().is_empty(), "left behind: {:?}", host.kept());

    host.apply(false, &bring).unwrap();
    assert_eq!(host.kept(), ["robot.glb"]);
    // The same file again is the one that is there, also when the edit that
    // asks for it is refused.
    host.apply(false, &json!([import("again", &path)])).unwrap();
    let gone = json!([import("third", &path), {"op": "remove", "segment_id": "nobody"}]);
    host.apply(false, &gone).unwrap_err();
    assert_eq!(host.kept(), ["robot.glb"]);
    // Another file by that name is another file.
    let other = host.gltf("other", &robot("Glide"));
    let other = {
        let renamed = other.with_file_name("robot.gltf");
        std::fs::rename(other, &renamed).unwrap();
        renamed
    };
    host.apply(false, &json!([import("other", &other)]))
        .unwrap();
    assert_eq!(host.kept(), ["robot-2.glb", "robot.glb"]);

    // An animation is checked in the packed file, wherever the first was.
    std::fs::remove_dir_all(host.folder.join("from")).unwrap();
    let why = host
        .apply(
            false,
            &json!([{"op": "set_model", "segment_id": "a", "animation": 3}]),
        )
        .unwrap_err();
    assert!(
        why.contains("robot.glb has no animation 3; it has 1 animation: 0 \"Slide\" 2000000"),
        "{why}"
    );

    host.open();
    let shell = host.own.as_ref().unwrap().shell.borrow();
    let videos = &shell.session().unwrap().draft().materials.videos;
    let paths: Vec<&str> = videos.iter().map(|video| video.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "Resources/robot.glb",
            "Resources/robot.glb",
            "Resources/robot-2.glb"
        ]
    );
    assert!(videos.iter().all(cutlass_model::MaterialVideo::is_model));
}

#[test]
fn a_dry_run_answers_as_the_call_itself_would_for_a_model_of_a_name_that_is_taken() {
    let mut host = Hosted::new("dry");
    let mut many = robot("Slide");
    for name in ["Glide", "Ride"] {
        let mut more = many.json["animations"][0].clone();
        more["name"] = json!(name);
        many.push("animations", more);
    }
    let few = host.gltf("robot", &robot("Slide"));
    let many = {
        let path = host.gltf("other", &many);
        let renamed = path.with_file_name("robot.gltf");
        std::fs::rename(path, &renamed).unwrap();
        renamed
    };
    let ask = |path: &Path, id: &str, animation: u32| {
        json!([
            import(id, path),
            {"op": "place", "track_id": id, "segment": {"id": id, "material_id": id,
                "target_timerange": {"start": 0, "duration": 1_000_000}}},
            {"op": "set_model", "segment_id": id, "animation": animation},
        ])
    };
    // No file of the name is there yet, so only the one named can say.
    let why = host.apply(true, &ask(&few, "main", 1)).unwrap_err();
    assert!(why.contains("robot.glb has no animation 1"), "{why}");
    host.apply(false, &json!([import("m", &few)])).unwrap();
    for dry_run in [true, false] {
        let why = host.apply(dry_run, &ask(&many, "main", 3)).unwrap_err();
        assert!(why.contains("robot-2.glb has no animation 3"), "{why}");
        assert_eq!(host.kept(), ["robot.glb"]);
    }
    host.apply(true, &ask(&many, "main", 2)).unwrap();
    assert_eq!(host.kept(), ["robot.glb"]);
    host.apply(false, &ask(&many, "main", 2)).unwrap();
    assert_eq!(host.kept(), ["robot-2.glb", "robot.glb"]);
}

#[test]
fn a_gltf_that_lacks_a_file_is_refused_with_its_name() {
    let mut host = Hosted::new("lacks");
    let path = host.gltf("robot", &robot("Slide"));
    std::fs::remove_file(path.with_file_name("scene.bin")).unwrap();
    let probed = host.call("media.probe", &path.to_string_lossy());
    assert!(probed.is_error);
    assert!(probed.content.contains("scene.bin"), "{:?}", probed.content);
    let why = host.apply(false, &json!([import("m", &path)])).unwrap_err();
    assert!(why.contains("scene.bin"), "{why}");
    assert!(host.kept().is_empty());
}

#[test]
fn a_model_goes_from_the_probe_to_a_picture_and_a_movie() {
    if cutlass_render::Renderer::for_test().unwrap().is_none() {
        return;
    }
    let mut host = Hosted::new("film");
    let path = host.gltf("robot", &robot("Slide"));
    host.apply(
        false,
        &json!([
            import("m", &path),
            place("a", "m"),
            {"op": "set_model", "segment_id": "a", "light": "flat", "animation": 0, "shadow": true},
            {"op": "set_space", "segment_id": "a", "on": true, "z": 0.0,
             "rotation_x": -15.0, "rotation_y": 0.0},
            {"op": "set_animation", "segment_id": "a", "kind": "loop",
             "animation": "cutlass-anim-loop-turntable", "duration": 8_000_000},
            {"op": "add_camera", "track_id": "camera", "segment_id": "cam",
             "material_id": "cam-1", "start": 0, "duration": 1_000_000, "lens": 50.0,
             "preset": "cutlass-camera-push-in"},
        ]),
    )
    .unwrap();
    let looked = host.call("player.look", "500000");
    assert!(!looked.is_error && looked.picture.is_some());
    assert!(
        !looked.content.contains("not in the picture"),
        "{}",
        looked.content
    );

    let still = host.folder.join("still.png");
    let movie = host.folder.join("film.mp4");
    for file in [&still, &movie] {
        let said = host.said("export.start", &format!("new {}", file.display()));
        assert!(
            said.ends_with(&format!("finished: wrote {}", file.display())),
            "{said}"
        );
    }
    let red = |rgb: [u8; 3]| rgb[0] > 90 && rgb[1] < 60 && rgb[2] < 60;
    let picture = image::open(&still).unwrap().to_rgb8();
    assert!(red(picture
        .get_pixel(picture.width() / 2, picture.height() / 2)
        .0));
    assert!(!red(picture.get_pixel(2, 2).0));
    assert!(movie.metadata().unwrap().len() > 1_000);
}

/// Each request read and decoded the whole file, on the window's thread for
/// the assistant in the app.
#[test]
fn the_animations_of_a_model_are_asked_for_without_reading_its_file_again() {
    let mut host = Hosted::new("motions");
    let path = host.folder.join("robot.glb");
    std::fs::write(&path, robot("Slide").bytes()).unwrap();
    host.apply(false, &json!([import("m", &path), place("a", "m")]))
        .unwrap();
    let play = |animation: u32| {
        json!([{"op": "set_model", "segment_id": "a", "animation": animation},
            {"op": "set_model", "segment_id": "a", "animation": animation, "light_angle": 20}])
    };
    host.apply(false, &play(0)).unwrap();
    // Another reading would find no model here, and a file that does not
    // read is let through.
    let about = std::fs::metadata(&path).unwrap();
    std::fs::write(&path, vec![0; about.len() as usize]).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .and_then(|file| file.set_modified(about.modified().unwrap()))
        .unwrap();
    let why = host.apply(false, &play(1)).unwrap_err();
    assert!(
        why.contains("robot.glb has no animation 1; it has 1 animation: 0 \"Slide\" 2000000"),
        "{why}"
    );
    host.apply(false, &play(0)).unwrap();
}
