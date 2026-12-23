//! 3D models as the probe reads them.

#![cfg(test)]

use std::path::{Path, PathBuf};

use cutlass_glb::testing::{Glb, cube, triangle};
use cutlass_probe::{ModelFile, Probed, ProbedAnimation, model_file, probe};
use serde_json::json;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("cutlass-probe-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn gltf(&self, name: &str, glb: &Glb) -> PathBuf {
        let (text, files) = glb.apart();
        for (file, bytes) in files {
            self.write(&file, &bytes);
        }
        self.write(name, &text)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A cube twice as tall as it is wide, with an animation of each length.
fn tall(seconds: &[f32]) -> Glb {
    let mut glb = cube(json!({}));
    glb.json["nodes"][0]["scale"] = json!([1, 2, 1]);
    for end in seconds {
        let times = glb.floats(&[[0.0], [*end]]);
        glb.json["accessors"][times]["min"] = json!([0.0]);
        glb.json["accessors"][times]["max"] = json!([end]);
        let places = glb.floats(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        glb.push(
            "animations",
            json!({
                "samplers": [{"input": times, "output": places}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
            }),
        );
    }
    glb
}

/// [`tall`] as it is probed, its animations as long as `lengths` say.
fn model(duration: i64, lengths: &[i64]) -> Probed {
    Probed::Model {
        width: 500,
        height: 1000,
        duration,
        animations: (1..)
            .zip(lengths)
            .map(|(number, duration)| ProbedAnimation {
                name: format!("Animation {number}"),
                duration: *duration,
            })
            .collect(),
    }
}

fn message(path: &Path) -> String {
    probe(path).unwrap_err().to_string()
}

#[test]
fn a_model_is_known_by_what_is_in_it_as_well_as_by_its_name() {
    let folder = Folder::new("known");
    let still = tall(&[]);
    for name in ["robot.glb", "ROBOT.GLB", "robot.bin", "robot", "robot.gltf"] {
        let path = folder.write(name, &still.bytes());
        assert_eq!(model_file(&path), Some(ModelFile::Glb), "{name}");
        assert_eq!(probe(&path).unwrap(), model(3_000_000, &[]), "{name}");
    }
    for name in ["robot.gltf", "robot.GLTF", "robot.json", "robot.txt"] {
        let path = folder.gltf(name, &still);
        assert_eq!(model_file(&path), Some(ModelFile::Gltf), "{name}");
        assert_eq!(probe(&path).unwrap(), model(3_000_000, &[]), "{name}");
    }
    // With the mark some editors put first.
    let mut text = b"\xef\xbb\xbf".to_vec();
    text.extend(still.apart().0);
    let path = folder.write("marked.json", &text);
    assert_eq!(probe(&path).unwrap(), model(3_000_000, &[]));
}

#[test]
fn a_clip_starts_as_long_as_the_longest_animation_whole_and_repeated() {
    let folder = Folder::new("length");
    let length = |seconds: &[f32]| {
        let path = folder.write("robot.glb", &tall(seconds).bytes());
        probe(&path).unwrap()
    };
    assert_eq!(length(&[4.0]), model(4_000_000, &[4_000_000]));
    assert_eq!(length(&[3.0]), model(3_000_000, &[3_000_000]));
    assert_eq!(
        length(&[1.25, 0.5]),
        model(3_750_000, &[1_250_000, 500_000])
    );
    assert_eq!(length(&[0.5, 1.0]), model(3_000_000, &[500_000, 1_000_000]));
    assert_eq!(length(&[0.0001]), model(3_000_000, &[100]));
}

#[test]
fn an_animation_is_listed_by_the_name_its_file_has_for_it() {
    let folder = Folder::new("names");
    let mut glb = tall(&[1.0, 2.0]);
    glb.json["animations"][1]["name"] = json!(" Walk ");
    let path = folder.write("robot.glb", &glb.bytes());
    let Probed::Model { animations, .. } = probe(&path).unwrap() else {
        panic!("not a model");
    };
    let names: Vec<&str> = animations.iter().map(|one| one.name.as_str()).collect();
    assert_eq!(names, ["Animation 1", "Walk"]);
}

#[test]
fn a_model_that_cannot_be_shown_is_refused_in_the_readers_words() {
    let folder = Folder::new("refused");
    let glb = triangle();
    let whole = glb.bytes();
    for name in ["cut.glb", "cut.mov"] {
        let path = folder.write(name, &whole[..whole.len() / 2]);
        let said = cutlass_glb::Model::parse(&whole[..whole.len() / 2]).unwrap_err();
        assert_eq!(message(&path), said.to_string());
    }
    // What is in the file does not match its name.
    let photo = cutlass_glb::testing::png(1, 1, &[255; 4]).unwrap();
    for bytes in [photo.as_slice(), b"nothing like it"] {
        let path = folder.write("robot.glb", bytes);
        assert_eq!(message(&path), "this is not a GLB file");
    }
    assert!(message(&folder.write("robot.gltf", b"{ not json")).contains("JSON"));
    let empty = folder.write("empty.glb", b"");
    assert_eq!(message(&empty), "the file is empty");
    let mut packed = glb.clone();
    packed.json["extensionsRequired"] = json!(["KHR_draco_mesh_compression"]);
    let said = message(&folder.write("draco.glb", &packed.bytes()));
    assert!(said.contains("without compression"), "{said}");
    // A `.gltf` without its files.
    let said = message(&folder.write("alone/robot.gltf", &glb.apart().0));
    assert!(said.contains("scene.bin"), "{said}");
}

#[test]
fn other_3d_files_say_to_export_a_glb() {
    let folder = Folder::new("others");
    for (name, bytes, kind) in [
        ("robot.fbx", &b"Kaydara FBX Binary  \0"[..], "FBX"),
        ("robot.FBX", b"; FBX 7.3.0 project file", "FBX"),
        ("robot.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "OBJ"),
        ("robot.usdz", b"PK\x03\x04 and the rest", "USDZ"),
    ] {
        let path = folder.write(name, bytes);
        assert_eq!(model_file(&path), None);
        let said = format!("{kind} models cannot be opened; export it as GLB");
        assert_eq!(message(&path), said);
    }
}

#[test]
fn other_text_is_not_taken_for_a_model() {
    let folder = Folder::new("text");
    let sticker = br#"{"v":"5.5.7","assets":[],"layers":[],"w":100,"h":100}"#;
    for (name, bytes) in [("sticker.json", &sticker[..]), ("words.txt", b"{ hello }")] {
        let path = folder.write(name, bytes);
        assert_eq!(model_file(&path), None);
        assert!(message(&path).contains("not a media container"));
    }
    assert_eq!(model_file(&folder.0.join("gone.glb")), None);
    assert_eq!(model_file(&folder.0), None);
}
