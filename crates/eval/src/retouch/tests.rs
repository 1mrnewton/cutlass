use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
use cutlass_effects::{SkinKey, segment_skin};
use cutlass_engine::ReaderFactory;
use cutlass_model::{MaterialEffect, MaterialVideo, TrackType};
use cutlass_motion::{Seen, link_faces};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};
use cutlass_store::save_faces;

use super::*;
use crate::nested::grouped;
use crate::{OpenClips, Snapshot, frame_in};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-eval-retouch-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn open_still(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let len = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(StillDemux::open(Input::random(
        file,
        len,
        still_limits(),
    ))?))
}

fn stills() -> ReaderFactory {
    let mut factory = ReaderFactory::new();
    factory.register_container(
        |header: &[u8]| -> ProbeResult { StillProbe.probe(header) },
        open_still,
    );
    cutlass_png::register_decoders(factory.decoders_mut());
    factory
}

const SIDE: u32 = 64;

/// The face's box and points, in shares of the picture.
const BOX: [f32; 4] = [0.2, 0.15, 0.8, 0.9];
const POINTS: [(f32, f32); 5] = [
    (0.38, 0.4),
    (0.62, 0.4),
    (0.5, 0.55),
    (0.4, 0.7),
    (0.6, 0.7),
];

/// A small fixed noise, -1 to 1.
fn noise(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    (h >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
}

/// Grainy skin in an oval inside the face's box, on a blue ground, as RGB.
fn face_rgb() -> Vec<u8> {
    let side = SIDE as f32;
    let (cx, cy) = (
        (BOX[0] + BOX[2]) / 2.0 * side,
        (BOX[1] + BOX[3]) / 2.0 * side,
    );
    let (ax, ay) = (
        (BOX[2] - BOX[0]) / 2.0 * side,
        (BOX[3] - BOX[1]) / 2.0 * side,
    );
    (0..SIDE * SIDE)
        .flat_map(|index| {
            let (x, y) = (index % SIDE, index / SIDE);
            let (u, v) = ((x as f32 + 0.5 - cx) / ax, (y as f32 + 0.5 - cy) / ay);
            let grain = noise(x, y);
            let rgb = if u * u + v * v < 1.0 {
                [
                    0.80 + 0.08 * grain,
                    0.58 + 0.08 * grain,
                    0.47 + 0.08 * grain,
                ]
            } else {
                [0.30, 0.35 + 0.05 * grain, 0.55]
            };
            rgb.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)
        })
        .collect()
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// `rgb`, `SIDE` square, as a PNG of stored (uncompressed) deflate blocks.
fn png(rgb: &[u8]) -> Vec<u8> {
    let mut raw = Vec::new();
    for row in rgb.chunks((SIDE * 3) as usize) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (k, block) in blocks.iter().enumerate() {
        zlib.push(u8::from(k + 1 == blocks.len()));
        let len = block.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], data: &[u8]| {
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

/// A project holding the face as `face.png`, and a draft whose one clip
/// shows a second of it from 1 s on a canvas its size, with Smooth at
/// `smooth` when it is above zero.
fn project(smooth: f64) -> (Temp, Draft) {
    let temp = Temp::new();
    fs::write(temp.0.join("face.png"), png(&face_rgb())).unwrap();
    let mut draft = Draft::empty("D");
    draft.fps = 10.0;
    draft.canvas_config.width = SIDE as i32;
    draft.canvas_config.height = SIDE as i32;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        path: "face.png".into(),
        width: SIDE as i32,
        height: SIDE as i32,
        duration: Micros(5_000_000),
        ..MaterialVideo::default()
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(2_000_000, 1_000_000));
    segment.source_range = Some(TimeRange::new(1_000_000, 1_000_000));
    if smooth > 0.0 {
        draft.materials.effects.push(MaterialEffect {
            kind: SkinKey::Smooth.kind().to_owned(),
            value: Some(smooth),
            ..MaterialEffect::new("skin")
        });
        segment.extra_material_refs.push("skin".into());
    }
    draft.tracks[0].segments.push(segment);
    (temp, draft)
}

/// Keeps the face in every sample of the file, as the job would.
fn keep_faces(temp: &Temp, draft: &Draft) {
    let ask = faces_ask(draft, Some(&temp.0), &"v".into()).unwrap();
    let samples = (ask.range.duration.0 as f64 * ask.rate / 1e6).ceil() as usize;
    let seen = Seen {
        x0: BOX[0],
        y0: BOX[1],
        x1: BOX[2],
        y1: BOX[3],
        score: 0.9,
        points: POINTS,
    };
    let faces = ClipFaces {
        width: SIDE,
        height: SIDE,
        track: link_faces(&vec![vec![seen]; samples]),
    };
    save_faces(&temp.0, &ask.key(), &faces).unwrap();
}

fn draw(draft: &Draft, root: &Path, at: i64) -> Vec<u8> {
    let mut clips = OpenClips::new();
    frame_in(
        &Snapshot::new(draft),
        Micros(at),
        &mut SoftwareDevice::new(),
        &stills(),
        &mut clips,
        0,
        Some(root),
    )
    .unwrap()
    .rgba
}

#[test]
fn the_ask_is_the_whole_file_at_the_sample_rate_and_a_photo_is_one_sample() {
    let (temp, draft) = project(0.5);
    let ask = faces_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!(ask.source, temp.0.join("face.png").canonicalize().unwrap());
    assert_eq!(ask.range, TimeRange::new(0, 5_000_000));
    assert_eq!(ask.rate, FACES_RATE);
    assert!(!ask.still);
    assert_eq!(ask.key().model, FACES_MODEL);
    assert_eq!(ask.frames().range, ask.range);
    // A photo, or a still a phone calls an image, is searched once
    // however long its material says it is.
    for kind in ["photo", "image"] {
        let mut photo = draft.clone();
        photo.materials.videos[0].kind = kind.into();
        let ask = faces_ask(&photo, Some(&temp.0), &"v".into()).unwrap();
        assert!(ask.still, "{kind}");
        assert_eq!(ask.range, TimeRange::new(0, 100_000), "{kind}");
        assert_eq!(ask.rate, FACES_RATE);
    }
    let mut text = draft;
    text.tracks[0].kind = TrackType::Text;
    assert!(faces_ask(&text, Some(&temp.0), &"v".into()).is_err());
}

#[test]
fn a_photo_is_touched_up_through_its_whole_clip_by_its_one_sample() {
    let (temp, mut draft) = project(1.0);
    draft.materials.videos[0].kind = "photo".into();
    let (_, mut plain) = project(0.0);
    plain.materials.videos[0].kind = "photo".into();
    let own = draw(&plain, &temp.0, 2_500_000);
    keep_faces(&temp, &draft);
    let ask = faces_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let kept = load_faces(&temp.0, &ask.key()).unwrap();
    assert_eq!(kept.track.samples.len(), 1);
    let segment = draft.tracks[0].segments[0].clone();
    // The clip's start, middle and last frame all read the one sample.
    for at in [2_000_000, 2_500_000, 2_900_000] {
        let mut clips = OpenClips::new();
        clips.set_project(Some(&temp.0));
        let retouch = retouch_at(&mut clips, &draft, &segment, Micros(at)).unwrap();
        assert_eq!(retouch.faces.len(), 1, "{at}");
        assert_eq!(retouch.faces[0].weight, 1.0, "{at}");
        let mut expected = own.clone();
        retouch.apply(&mut expected, SIDE, SIDE);
        assert_ne!(expected, own);
        assert_eq!(draw(&draft, &temp.0, at), expected, "{at}");
    }
}

#[test]
fn only_a_set_or_keyed_slider_wants_faces() {
    let (_, plain) = project(0.0);
    assert!(!wants_faces(&plain, &plain.tracks[0].segments[0]));
    let (_, smooth) = project(0.4);
    let segment = &smooth.tracks[0].segments[0];
    assert!(wants_faces(&smooth, segment));
    assert_eq!(segment_skin(&smooth, segment).get(SkinKey::Smooth), 0.4);
}

#[test]
fn a_clip_is_touched_up_inside_its_face_once_the_faces_are_kept() {
    let (temp, draft) = project(1.0);
    let (_, plain) = project(0.0);
    let own = draw(&plain, &temp.0, 2_500_000);
    let segment = draft.tracks[0].segments[0].clone();
    // Not found yet: drawn as it is.
    let mut clips = OpenClips::new();
    clips.set_project(Some(&temp.0));
    assert_eq!(
        retouch_at(&mut clips, &draft, &segment, Micros(2_500_000)),
        None
    );
    assert_eq!(draw(&draft, &temp.0, 2_500_000), own);
    keep_faces(&temp, &draft);
    let mut clips = OpenClips::new();
    clips.set_project(Some(&temp.0));
    let retouch = retouch_at(&mut clips, &draft, &segment, Micros(2_500_000)).unwrap();
    assert_eq!(retouch.faces.len(), 1);
    let face = retouch.faces[0];
    assert!((face.x0 - BOX[0]).abs() < 1e-5 && (face.y1 - BOX[3]).abs() < 1e-5);
    assert_eq!(face.weight, 1.0);
    assert_eq!(retouch.skin.get(SkinKey::Smooth), 1.0);
    // The picture fills the canvas one to one, so the frame is the plain
    // one touched up as Retouch does it.
    let got = draw(&draft, &temp.0, 2_500_000);
    let mut expected = own.clone();
    retouch.apply(&mut expected, SIDE, SIDE);
    assert_ne!(expected, own, "the face is smoothed");
    assert_eq!(got, expected);
    // Outside the face's reach the frame is the plain one.
    for y in 0..SIDE as usize {
        for x in 0..4 {
            let at = (y * SIDE as usize + x) * 4;
            assert_eq!(got[at..at + 4], own[at..at + 4], "({x}, {y})");
        }
    }
    // Every slider at zero reads no faces.
    let mut clips = OpenClips::new();
    clips.set_project(Some(&temp.0));
    let plain_segment = &plain.tracks[0].segments[0];
    assert_eq!(
        retouch_at(&mut clips, &plain, plain_segment, Micros(2_500_000)),
        None
    );
    assert!(clips.faces().is_empty());
    // No project folder: nothing to read faces from.
    let mut loose = OpenClips::new();
    assert_eq!(
        retouch_at(&mut loose, &draft, &segment, Micros(2_500_000)),
        None
    );
}

#[test]
fn a_computer_reads_ten_a_second_and_a_phone_five_for_a_long_file() {
    for length in [1, 30_000_000, 30_000_001, 3_600_000_000] {
        assert_eq!(faces_rate(false, Micros(length)), FACES_RATE, "{length}");
    }
    assert_eq!(faces_rate(true, Micros(5_000_000)), FACES_RATE);
    assert_eq!(faces_rate(true, FACES_LONG), FACES_RATE);
    assert_eq!(faces_rate(true, Micros(FACES_LONG.0 + 1)), FACES_RATE_LONG);
    assert_eq!(faces_rate(true, Micros(3_600_000_000)), FACES_RATE_LONG);
    assert_eq!(FACES_RATES, [10.0, 5.0]);
}

/// Keeps one face moving right through the file, found at `rate`.
fn keep_moving_face(temp: &Temp, ask: &FacesAsk, rate: f64) {
    let samples = (ask.range.duration.0 as f64 * rate / 1e6).ceil() as usize;
    let seen: Vec<Vec<Seen>> = (0..samples)
        .map(|k| {
            let x = 0.1 + 0.5 * k as f32 / (samples - 1) as f32;
            vec![Seen {
                x0: x,
                y0: 0.2,
                x1: x + 0.3,
                y1: 0.8,
                score: 0.9,
                points: POINTS.map(|(px, py)| ((px - 0.2) / 2.0 + x, py)),
            }]
        })
        .collect();
    let faces = ClipFaces {
        width: SIDE,
        height: SIDE,
        track: link_faces(&seen),
    };
    let mut key = ask.key();
    key.rate = rate;
    save_faces(&temp.0, &key, &faces).unwrap();
}

#[test]
fn faces_kept_at_the_other_rate_are_read_at_the_same_place_in_the_file() {
    let (temp, draft) = project(1.0);
    let ask = faces_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!(ask.rate, FACES_RATE);
    assert_eq!(kept_faces(&temp.0, &ask), None);
    assert_eq!(faces_found(&temp.0, &ask), FacesFound::NotLooked);
    // Only a phone's five a second are kept: they are used, not searched
    // for again.
    keep_moving_face(&temp, &ask, FACES_RATE_LONG);
    let (rate, _) = kept_faces(&temp.0, &ask).unwrap();
    assert_eq!(rate, FACES_RATE_LONG);
    assert_eq!(faces_found(&temp.0, &ask), FacesFound::Faces);
    assert!(missing_faces(&draft, &temp.0, None).is_empty());
    let segment = draft.tracks[0].segments[0].clone();
    let at = |time: i64| {
        let mut clips = OpenClips::new();
        clips.set_project(Some(&temp.0));
        retouch_at(&mut clips, &draft, &segment, Micros(time))
            .unwrap()
            .faces[0]
            .x0
    };
    // The clip shows the file from 1 s to 2 s: the face is a fifth of the
    // way along at its start, whatever rate it was sampled at.
    let slow = [at(2_000_000), at(2_500_000)];
    assert!(
        (slow[0] - (0.1 + 0.5 * 5.0 / 24.0)).abs() < 0.01,
        "{slow:?}"
    );
    assert!(slow[1] > slow[0]);
    // The rate asked for wins once it is kept too.
    keep_moving_face(&temp, &ask, FACES_RATE);
    assert_eq!(kept_faces(&temp.0, &ask).unwrap().0, FACES_RATE);
    let fast = [at(2_000_000), at(2_500_000)];
    assert!((fast[0] - slow[0]).abs() < 0.01, "{fast:?} {slow:?}");
    assert!((fast[1] - slow[1]).abs() < 0.01, "{fast:?} {slow:?}");
}

#[test]
fn a_search_that_found_no_face_is_told_from_one_not_made() {
    let (temp, draft) = project(0.5);
    let ask = faces_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    // A retouched clip with no search is the next one to run.
    let missing = missing_faces(&draft, &temp.0, None);
    assert_eq!(missing.len(), 1);
    assert_eq!(missing[0].ask, ask);
    let (_, plain) = project(0.0);
    assert!(missing_faces(&plain, &temp.0, None).is_empty());
    let none = ClipFaces {
        width: SIDE,
        height: SIDE,
        track: link_faces(&vec![Vec::new(); 50]),
    };
    save_faces(&temp.0, &ask.key(), &none).unwrap();
    assert_eq!(faces_found(&temp.0, &ask), FacesFound::NoFace);
    assert!(missing_faces(&draft, &temp.0, None).is_empty());
    // A face in part of the file is a face.
    keep_faces(&temp, &draft);
    assert_eq!(faces_found(&temp.0, &ask), FacesFound::Faces);
}

#[test]
fn faces_missing_inside_groups_are_found_and_once_kept_touch_up_the_clip_there() {
    let (temp, inner) = project(1.0);
    let root = temp.0.as_path();
    let ask = faces_ask(&inner, Some(root), &"v".into()).unwrap();
    let draft = grouped(grouped(inner.clone(), "one"), "two");
    let missing = missing_faces(&draft, root, None);
    assert_eq!(missing.len(), 1);
    assert_eq!(
        (missing[0].segment_id.as_str(), &missing[0].ask),
        ("v", &ask)
    );
    let own = draw(&draft, root, 2_500_000);
    keep_faces(&temp, &inner);
    assert!(missing_faces(&draft, root, None).is_empty());
    assert_ne!(draw(&draft, root, 2_500_000), own);
}
