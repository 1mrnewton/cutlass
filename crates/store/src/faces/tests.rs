use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-faces-store-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn project() -> (Temp, FacesKey) {
    let temp = Temp::new();
    let source = temp.0.join("talk.mp4");
    fs::write(&source, b"a movie").unwrap();
    let key = FacesKey {
        source,
        range: TimeRange::new(0, 4_000_000),
        model: "yunet-2023mar".into(),
        rate: 10.0,
    };
    (temp, key)
}

fn face(id: u32, x: f32) -> Face {
    Face {
        id,
        seen: Seen {
            x0: x,
            y0: 0.2,
            x1: x + 0.25,
            y1: 0.6,
            score: 0.875,
            points: [
                (x + 0.08, 0.32),
                (x + 0.17, 0.32),
                (x + 0.125, 0.42),
                (x + 0.09, 0.5),
                (x + 0.16, 0.5),
            ],
        },
    }
}

fn faces() -> ClipFaces {
    ClipFaces {
        width: 1920,
        height: 1080,
        track: FaceTrack {
            samples: vec![
                vec![face(0, 0.25), face(3, 0.5)],
                vec![],
                vec![face(0, 0.375)],
            ],
        },
    }
}

fn kept_file(temp: &Temp) -> PathBuf {
    fs::read_dir(temp.0.join("Resources/video_faces"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path()
}

#[test]
fn kept_faces_read_back_and_another_key_or_a_changed_source_finds_none() {
    let (temp, key) = project();
    assert_eq!(load_faces(&temp.0, &key), None);
    save_faces(&temp.0, &key, &faces()).unwrap();
    assert_eq!(load_faces(&temp.0, &key), Some(faces()));
    assert_eq!(
        fs::read_dir(temp.0.join("Resources/video_faces"))
            .unwrap()
            .count(),
        1
    );
    for other in [
        FacesKey {
            rate: 5.0,
            ..key.clone()
        },
        FacesKey {
            model: "other".into(),
            ..key.clone()
        },
        FacesKey {
            range: TimeRange::new(0, 1),
            ..key.clone()
        },
    ] {
        assert_eq!(load_faces(&temp.0, &other), None);
    }
    fs::write(&key.source, b"another movie").unwrap();
    assert_eq!(load_faces(&temp.0, &key), None);
}

#[test]
fn an_unsound_face_is_not_kept_and_a_hostile_file_reads_as_none() {
    let (temp, key) = project();
    let mut broken = faces();
    broken.track.samples[0][1].seen.x1 = f32::NAN;
    save_faces(&temp.0, &key, &broken).unwrap();
    assert_eq!(load_faces(&temp.0, &key).unwrap().track.samples[0].len(), 1);
    let file = kept_file(&temp);
    let row = "[0,0.1,0.1,0.4,0.5,0.9,0.2,0.2,0.3,0.2,0.25,0.3,0.2,0.4,0.3,0.4]";
    let crowd = [row; MAX_FACES + 1].join(",");
    let damaged = [
        "not json".to_owned(),
        format!(r#"{{"version":9,"width":1,"height":1,"samples":[[{row}]]}}"#),
        format!(r#"{{"version":1,"width":0,"height":1,"samples":[[{row}]]}}"#),
        r#"{"version":1,"width":1,"height":1,"samples":[]}"#.to_owned(),
        // A box past the frame, a fractional id, too many faces.
        r#"{"version":1,"width":1,"height":1,"samples":[[[0,0.1,0.1,1.4,0.5,0.9,0.2,0.2,0.3,0.2,0.25,0.3,0.2,0.4,0.3,0.4]]]}"#.to_owned(),
        r#"{"version":1,"width":1,"height":1,"samples":[[[0.5,0.1,0.1,0.4,0.5,0.9,0.2,0.2,0.3,0.2,0.25,0.3,0.2,0.4,0.3,0.4]]]}"#.to_owned(),
        format!(r#"{{"version":1,"width":1,"height":1,"samples":[[{crowd}]]}}"#),
    ];
    for bytes in &damaged {
        fs::write(&file, bytes).unwrap();
        assert_eq!(load_faces(&temp.0, &key), None, "{bytes}");
    }
    fs::write(
        &file,
        format!(r#"{{"version":1,"width":1,"height":1,"samples":[[{row}]]}}"#),
    )
    .unwrap();
    assert!(load_faces(&temp.0, &key).is_some());
    fs::remove_file(&key.source).unwrap();
    assert!(save_faces(&temp.0, &key, &faces()).is_err());
}

#[test]
fn a_project_keeps_its_faces_when_its_folder_moves() {
    let (temp, key) = project();
    save_faces(&temp.0, &key, &faces()).unwrap();
    let moved = Temp::new();
    let to = moved.0.join("Project");
    fs::rename(&temp.0, &to).unwrap();
    let key = FacesKey {
        source: to.join("talk.mp4"),
        ..key
    };
    assert_eq!(load_faces(&to, &key), Some(faces()));
}
