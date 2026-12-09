use std::fs;
use std::path::Path;

use cutlass_effects::SkinKey;
use cutlass_model::{MetaType, Micros};
use cutlass_motion::{Seen, link_faces};
use cutlass_store::{ClipFaces, save_faces};

use super::*;
use crate::tests::{Roots, Temp, fixture, still};

fn home(temp: &Temp) -> Home {
    Home::at(temp.path.join("home")).unwrap()
}

/// A home with the face detector in it, copied from the checkout's local
/// models; `None` without them.
fn home_with_detector(temp: &Temp) -> Option<Home> {
    let local = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/models/detect")
        .join(cutlass_vision::FACE_WEIGHTS);
    if !local.is_file() {
        eprintln!("skipped: the face detector is missing");
        return None;
    }
    let home = home(temp);
    let folder = home.models().join(DETECTOR.folder());
    fs::create_dir_all(&folder).unwrap();
    fs::copy(&local, folder.join(cutlass_vision::FACE_WEIGHTS)).unwrap();
    Some(home)
}

fn slider(host: &PhoneHost, home: &Home, clip: &SegmentId, key: SkinKey, at: i64) -> SkinSlider {
    host.retouch_of(home, clip, Micros(at))
        .unwrap()
        .sliders
        .into_iter()
        .find(|slider| slider.key == key)
        .unwrap()
}

#[test]
fn a_photo_takes_the_eight_sliders_their_keys_and_a_reset() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let home = home(&temp);
    let mut host = roots.create();
    let id = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    let retouch = host.retouch_of(&home, &photo, Micros(0)).unwrap();
    assert_eq!(
        retouch.sliders.iter().map(|s| s.key).collect::<Vec<_>>(),
        SkinKey::ALL
    );
    assert!(retouch.sliders.iter().all(|s| s.value == 0.0 && !s.keyed));
    // No detector on this phone: the panel offers its download, and there
    // is no search to run.
    assert_eq!(retouch.faces, PhoneFaces::NoDetector);
    assert!(!face_detector_ready(&home));
    assert!(host.faces_job(&home, Some(&photo)).unwrap().is_none());
    assert!(host.faces_job(&home, None).unwrap().is_none());

    host.set_skin(&photo, Micros(0), "skin_smooth", 0.5)
        .unwrap();
    assert_eq!(slider(&host, &home, &photo, SkinKey::Smooth, 0).value, 0.5);
    host.toggle_skin_key(&photo, Micros(0), "skin_smooth")
        .unwrap();
    host.set_skin(&photo, Micros(2_000_000), "skin_smooth", 1.0)
        .unwrap();
    let here = slider(&host, &home, &photo, SkinKey::Smooth, 2_000_000);
    assert!(here.keyed && here.key_here && here.value == 1.0);
    let between = slider(&host, &home, &photo, SkinKey::Smooth, 1_000_000);
    assert!(between.keyed && !between.key_here);
    assert!((between.value - 0.75).abs() < 0.01, "{between:?}");
    host.set_skin(&photo, Micros(0), "skin_even", 0.25).unwrap();

    host.reset_skin(&photo).unwrap();
    let after = host.retouch_of(&home, &photo, Micros(1_000_000)).unwrap();
    assert!(after.sliders.iter().all(|s| s.value == 0.0 && !s.keyed));
    // The reset was one step: one undo brings every slider and key back.
    host.undo().unwrap();
    assert_eq!(slider(&host, &home, &photo, SkinKey::Even, 0).value, 0.25);
    assert!(slider(&host, &home, &photo, SkinKey::Smooth, 0).keyed);
    // A clip with nothing to reset takes no step.
    host.reset_skin(&photo).unwrap();
    let revision = host.revision();
    host.reset_skin(&photo).unwrap();
    assert_eq!(host.revision(), revision);

    for (key, value) in [
        ("skin_plump", 0.5),
        ("skin_clear", 1.5),
        ("skin_clear", -0.1),
    ] {
        assert!(
            host.set_skin(&photo, Micros(0), key, value).is_err(),
            "{key} {value}"
        );
    }
    assert!(
        host.toggle_skin_key(&photo, Micros(9_000_000), "skin_clear")
            .is_err()
    );
    let gone = SegmentId::new("gone");
    assert!(host.retouch_of(&home, &gone, Micros(0)).is_none());
    assert!(host.set_skin(&gone, Micros(0), "skin_clear", 0.5).is_err());
}

const SIDE: u32 = 64;

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// `rgb`, `SIDE` square, as a PNG with its rows stored unpacked.
fn png(rgb: &[u8]) -> Vec<u8> {
    let mut raw = Vec::new();
    for row in rgb.chunks(SIDE as usize * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    let mut zlib = vec![0x78, 0x01];
    for (index, block) in raw.chunks(65_535).enumerate() {
        zlib.push(u8::from((index + 1) * 65_535 >= raw.len()));
        zlib.extend_from_slice(&(block.len() as u16).to_le_bytes());
        zlib.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    };
    let mut header = Vec::new();
    header.extend_from_slice(&SIDE.to_be_bytes());
    header.extend_from_slice(&SIDE.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &header);
    chunk(b"IDAT", &zlib);
    chunk(b"IEND", &[]);
    out
}

/// Grainy skin in an oval on a blue ground: a face as Retouch's skin mask
/// reads one.
fn face_png() -> Vec<u8> {
    let rgb: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|index| {
            let (x, y) = (index % SIDE, index / SIDE);
            let (u, v) = (
                (x as f32 + 0.5 - 32.0) / 19.0,
                (y as f32 + 0.5 - 33.0) / 24.0,
            );
            let mut h = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
            h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
            let grain = (h >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            let rgb = if u * u + v * v < 1.0 {
                [
                    0.80 + 0.08 * grain,
                    0.58 + 0.08 * grain,
                    0.47 + 0.08 * grain,
                ]
            } else {
                [0.30, 0.35, 0.55]
            };
            rgb.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)
        })
        .collect();
    png(&rgb)
}

/// A project whose one clip is the face picture as a photo.
fn face_photo(temp: &Temp, roots: &Roots<'_>) -> (PhoneHost, SegmentId) {
    let file = temp.path.join("face.png");
    fs::write(&file, face_png()).unwrap();
    let mut host = roots.create();
    let probed = crate::Probed::Video {
        meta: MetaType::Photo,
        width: SIDE as i32,
        height: SIDE as i32,
        duration: 2_000_000,
        has_audio: false,
    };
    let id = host.import_probed(&file, probed).unwrap();
    let photo = host.append(&id).unwrap();
    (host, photo)
}

#[test]
fn the_preview_touches_a_photo_up_once_its_faces_land() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let home = home(&temp);
    let (mut host, photo) = face_photo(&temp, &roots);
    let plain = host.frame(Micros(500_000)).unwrap();
    host.set_skin(&photo, Micros(0), "skin_smooth", 1.0)
        .unwrap();
    // Not searched yet: drawn as it is.
    assert_eq!(host.frame(Micros(500_000)).unwrap(), plain);
    // A search keeps the face, as a job on another thread does.
    let ask = faces_ask(host.draft(), Some(host.root()), &photo).unwrap();
    assert!(ask.still);
    let seen = Seen {
        x0: 0.2,
        y0: 0.15,
        x1: 0.8,
        y1: 0.9,
        score: 0.9,
        points: [
            (0.38, 0.4),
            (0.62, 0.4),
            (0.5, 0.55),
            (0.4, 0.7),
            (0.6, 0.7),
        ],
    };
    let faces = ClipFaces {
        width: SIDE,
        height: SIDE,
        track: link_faces(&[vec![seen]]),
    };
    save_faces(host.root(), &ask.key(), &faces).unwrap();
    assert_eq!(
        host.retouch_of(&home, &photo, Micros(0)).unwrap().faces,
        PhoneFaces::Faces
    );
    // The preview read "no faces" for this revision: until the search
    // lands it keeps drawing that, and after it the face is smoothed.
    assert_eq!(host.frame(Micros(500_000)).unwrap(), plain);
    host.land_faces();
    let touched = host.frame(Micros(500_000)).unwrap();
    assert_ne!(touched, plain, "the face is smoothed");
    assert_eq!(host.frame(Micros(1_500_000)).unwrap(), touched);
    // Back at zero the picture is its own again.
    host.reset_skin(&photo).unwrap();
    assert_eq!(host.frame(Micros(500_000)).unwrap(), plain);
}

#[test]
fn a_search_runs_off_the_host_stops_when_asked_and_says_when_there_is_no_face() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let Some(home) = home_with_detector(&temp) else {
        return;
    };
    let mut host = roots.create();
    let id = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    assert_eq!(
        host.retouch_of(&home, &photo, Micros(0)).unwrap().faces,
        PhoneFaces::NotLooked
    );
    // No slider is set: the sweep has nothing to find, the panel's own
    // search has.
    assert!(host.faces_job(&home, None).unwrap().is_none());
    let job = host.faces_job(&home, Some(&photo)).unwrap().unwrap();
    assert_eq!(job.rate(), cutlass_eval::FACES_RATE);
    // Stopped: nothing is kept and the draft is as it was.
    let revision = host.revision();
    let stopped = job.run(&mut |_| false).unwrap_err();
    assert!(matches!(stopped, FfiError::Refused { reason } if reason == "stopped"));
    assert_eq!(
        host.retouch_of(&home, &photo, Micros(0)).unwrap().faces,
        PhoneFaces::NotLooked
    );
    // Run on another thread while the host answers, as the app does.
    let mut heard = Vec::new();
    let found = std::thread::scope(|scope| {
        let search = scope.spawn(|| {
            job.run(&mut |done| {
                heard.push(done);
                true
            })
        });
        assert!(host.retouch_of(&home, &photo, Micros(0)).is_some());
        search.join().unwrap()
    });
    assert!(!found.unwrap(), "the test pattern has no face");
    assert_eq!(heard, vec![1.0], "a photo is one sample");
    host.land_faces();
    assert_eq!(host.revision(), revision, "a search is no undo step");
    assert_eq!(
        host.retouch_of(&home, &photo, Micros(0)).unwrap().faces,
        PhoneFaces::NoFace
    );
    assert_eq!(NO_FACE, "No face found in this clip");
    // Kept: not searched again, by the panel or the sweep.
    assert!(host.faces_job(&home, Some(&photo)).unwrap().is_none());
    host.set_skin(&photo, Micros(0), "skin_clear", 0.5).unwrap();
    assert!(host.faces_job(&home, None).unwrap().is_none());
    // A clip that cannot be retouched is refused by name.
    assert!(
        host.faces_job(&home, Some(&SegmentId::new("gone")))
            .is_err()
    );
}

#[test]
fn a_slider_set_elsewhere_is_the_sweeps_next_search() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let Some(home) = home_with_detector(&temp) else {
        return;
    };
    let (mut host, photo) = face_photo(&temp, &roots);
    assert!(host.faces_job(&home, None).unwrap().is_none());
    host.set_skin(&photo, Micros(0), "skin_smooth", 0.6)
        .unwrap();
    let job = host.faces_job(&home, None).unwrap().expect("a search");
    job.run(&mut |_| true).unwrap();
    host.land_faces();
    assert!(host.faces_job(&home, None).unwrap().is_none());
}
