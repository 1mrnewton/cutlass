use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_codec::ContainerId;
use cutlass_container::{Demux, OpenError, ProbeResult};
use cutlass_export::{PictureMovie, write_pictures};
use cutlass_isobmff::IsoBmffFile;
use cutlass_model::{Draft, FrameRate, MaterialVideo, Micros, Segment, TimeRange};
use safetensors::SafeTensors;

use super::*;
use crate::{Found, Part};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-faces-job-{}-{}",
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

fn probe(header: &[u8]) -> ProbeResult {
    if header.get(4..8) == Some(b"ftyp") {
        ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 8,
        }
    } else {
        ProbeResult::Refuse { examined: 8 }
    }
}

fn open(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    Ok(Box::new(IsoBmffFile::open(file)?))
}

fn readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe, open);
    cutlass_h264::register_decoders(readers.decoders_mut());
    readers
}

fn encoders() -> cutlass_encode::EncodeFactory {
    let mut encoders = cutlass_encode::EncodeFactory::new();
    cutlass_h264::register_encoders(&mut encoders);
    encoders
}

fn face(x0: f32, score: f32) -> FaceFound {
    FaceFound {
        found: Found {
            x0,
            y0: 20.0,
            x1: x0 + 40.0,
            y1: 70.0,
            score,
        },
        points: [
            (x0 + 10.0, 35.0),
            (x0 + 30.0, 35.0),
            (x0 + 20.0, 48.0),
            (x0 + 12.0, 58.0),
            (x0 + 28.0, 58.0),
        ],
    }
}

#[test]
fn faces_are_kept_as_shares_of_the_frame_the_surest_first() {
    let found: Vec<FaceFound> = (0..10).map(|k| face(k as f32 * 10.0, 0.9)).collect();
    let seen = shares(&found, (200, 100));
    assert_eq!(seen.len(), MAX_FACES);
    assert_eq!(
        (seen[1].x0, seen[1].y0, seen[1].x1, seen[1].y1),
        (0.05, 0.2, 0.25, 0.7)
    );
    assert_eq!(seen[0].points[2], (0.1, 0.48));
    assert_eq!(seen[0].score, 0.9);
    assert!(shares(&found, (0, 100)).is_empty());
}

fn local_models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/detect")
}

/// The first reference frame the face detector finds a face in, cut to
/// even sides, as RGB, with the detector. `None` without the files.
fn face_frame() -> Option<(Detector, u32, u32, Vec<u8>)> {
    let dir = local_models();
    let reference = dir.join("reference_detect.safetensors");
    if !dir.join(crate::FACE_WEIGHTS).is_file() || !reference.is_file() {
        eprintln!("skipped: the face detector or its reference frames are missing");
        return None;
    }
    let detector = Detector::load(&dir, Part::Face).unwrap();
    let bytes = fs::read(&reference).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    for k in 0.. {
        let Ok(rgb) = tensors.tensor(&format!("{k}.rgb")) else {
            break;
        };
        let shape = rgb.shape();
        let (width, height) = (shape[1] as u32, shape[0] as u32);
        let (w, h) = (width & !1, height & !1);
        let data = rgb.data();
        let cut: Vec<u8> = (0..h as usize)
            .flat_map(|y| {
                let from = y * width as usize * 3;
                data[from..from + w as usize * 3].iter().copied()
            })
            .collect();
        let image = Image {
            width: w,
            height: h,
            rgb: &cut,
        };
        if !detector.faces_with_points(&image).unwrap().is_empty() {
            return Some((detector, w, h, cut));
        }
    }
    None
}

/// A project holding a movie of `rgb` held still for half a second at 10
/// frames a second, and a draft whose clip shows all of it.
fn project(width: u32, height: u32, rgb: &[u8]) -> (Temp, Draft) {
    let temp = Temp::new();
    let movie = PictureMovie {
        width,
        height,
        frame_rate: FrameRate {
            numerator: 10,
            denominator: 1,
        },
        bitrate: 8_000_000,
        frames: 5,
    };
    let rgba: Vec<u8> = rgb
        .chunks(3)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    write_pictures(
        &encoders(),
        &movie,
        &temp.0.join("face.mp4"),
        &mut |_| Ok(rgba.clone()),
        &mut |_, _| true,
    )
    .unwrap();
    let mut draft = Draft::empty("D");
    draft.fps = 10.0;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        path: "face.mp4".into(),
        width: width as i32,
        height: height as i32,
        duration: Micros(500_000),
        ..MaterialVideo::default()
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 500_000));
    segment.source_range = Some(TimeRange::new(0, 500_000));
    draft.tracks[0].segments.push(segment);
    (temp, draft)
}

#[test]
fn a_face_in_every_sample_is_one_face_followed_through_the_clip() {
    let Some((detector, width, height, rgb)) = face_frame() else {
        return;
    };
    let image = Image {
        width,
        height,
        rgb: &rgb,
    };
    let want = shares(
        &detector.faces_with_points(&image).unwrap(),
        (width, height),
    );
    let (temp, draft) = project(width, height, &rgb);
    let ask = cutlass_eval::faces_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let mut heard = Vec::new();
    let faces = find_faces(&readers(), &detector, &ask, &mut |done| {
        heard.push(done);
        true
    })
    .unwrap();
    assert_eq!((faces.width, faces.height), (width, height));
    assert_eq!(faces.track.samples.len(), 5, "half a second at 10 a second");
    assert_eq!(heard.last(), Some(&1.0));
    let first = &want[0];
    let middle = |x0: f32, x1: f32| (x0 + x1) / 2.0;
    for (k, sample) in faces.track.samples.iter().enumerate() {
        let near = sample.iter().find(|face| {
            (middle(face.seen.x0, face.seen.x1) - middle(first.x0, first.x1)).abs() < 0.02
                && (middle(face.seen.y0, face.seen.y1) - middle(first.y0, first.y1)).abs() < 0.02
        });
        let near = near.unwrap_or_else(|| panic!("sample {k} lost the face: {sample:?}"));
        // The same face from sample to sample.
        assert_eq!(near.id, faces.track.samples[0][0].id);
    }
    // Stopped half way: nothing, and nothing kept.
    assert!(matches!(
        keep_faces(&readers(), &detector, &ask, &temp.0, &mut |done| done < 0.5),
        Err(EnhanceJobError::Stopped)
    ));
    assert_eq!(cutlass_eval::kept_faces(&temp.0, &ask), None);
    // Run to its end, the job keeps what it found where eval reads it.
    let kept = keep_faces(&readers(), &detector, &ask, &temp.0, &mut |_| true).unwrap();
    assert_eq!(kept, faces);
    assert_eq!(
        cutlass_eval::faces_found(&temp.0, &ask),
        cutlass_eval::FacesFound::Faces
    );
    // A file that is gone.
    fs::remove_file(temp.0.join("face.mp4")).unwrap();
    assert!(matches!(
        find_faces(&readers(), &detector, &ask, &mut |_| true),
        Err(EnhanceJobError::Clip(_))
    ));
}

#[test]
fn a_photo_is_searched_once_and_keeps_the_faces_of_its_one_picture() {
    use image::codecs::png::PngEncoder;
    use image::{ExtendedColorType, ImageEncoder};

    let Some((detector, width, height, rgb)) = face_frame() else {
        return;
    };
    let image = Image {
        width,
        height,
        rgb: &rgb,
    };
    let want = shares(
        &detector.faces_with_points(&image).unwrap(),
        (width, height),
    );
    let (temp, mut draft) = project(width, height, &rgb);
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&rgb, width, height, ExtendedColorType::Rgb8)
        .unwrap();
    fs::write(temp.0.join("face.png"), png).unwrap();
    let video = &mut draft.materials.videos[0];
    video.kind = "photo".into();
    video.path = "face.png".into();
    video.duration = Micros(10_800_000_000);
    let ask = cutlass_eval::faces_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert!(ask.still);
    let readers = crate::matte_job::tests::readers_with_stills();
    let mut heard = Vec::new();
    let faces = find_faces(&readers, &detector, &ask, &mut |done| {
        heard.push(done);
        true
    })
    .unwrap();
    assert_eq!(heard, vec![1.0], "one picture");
    assert_eq!((faces.width, faces.height), (width, height));
    // One sample, and a face found once in it is kept, not dropped as a
    // false find.
    assert_eq!(faces.track.samples.len(), 1);
    assert_eq!(faces.track.samples[0].len(), want.len().min(MAX_FACES));
    let (found, first) = (&faces.track.samples[0][0].seen, &want[0]);
    assert!((found.x0 - first.x0).abs() < 0.02 && (found.y1 - first.y1).abs() < 0.02);
    // A movie's reader refuses the picture: the still must be asked for.
    let mut movie = ask.clone();
    movie.still = false;
    assert!(find_faces(&readers, &detector, &movie, &mut |_| true).is_err());
}

/// How long the face search takes on this machine, for the sample-rate
/// rule in `cutlass_eval::faces_rate`: the whole job on a real movie at
/// each rate, and the detector alone. Run it in a release build:
/// `cargo test -p cutlass-vision --release -- --ignored face_search_cost --nocapture`.
#[test]
#[ignore = "a measurement, on real files"]
fn face_search_cost() {
    let dir = local_models();
    let files = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    if !dir.join(crate::FACE_WEIGHTS).is_file() {
        eprintln!("skipped: the face detector is missing");
        return;
    }
    let detector = Detector::load(&dir, Part::Face).unwrap();
    for name in [
        "16929689_1920_1080_30fps.mp4",
        "7150172-hd_720_1280_50fps.mp4",
        "12129324_3840_2160_30fps.mp4",
    ] {
        let source = files.join(name);
        if !source.is_file() {
            eprintln!("skipped: {name} is missing");
            continue;
        }
        let Ok(media) = readers().open(&source) else {
            eprintln!("skipped: {name} does not open with the test readers");
            continue;
        };
        let length = media
            .info()
            .duration
            .map_or(10_000_000, |d| d.0)
            .min(20_000_000);
        drop(media);
        for rate in [10.0, 5.0] {
            let ask = FacesAsk {
                source: source.clone(),
                range: TimeRange::new(0, length),
                rate,
                still: false,
            };
            let started = std::time::Instant::now();
            let found = find_faces(&readers(), &detector, &ask, &mut |_| true);
            let took = started.elapsed();
            match found {
                Ok(faces) => {
                    let samples = faces.track.samples.len();
                    eprintln!(
                        "{name}: {rate}/s, {samples} samples of {:.1} s in {took:.2?}: \
                         {:.1} ms a sample, {:.2} s for each second of video",
                        length as f64 / 1e6,
                        took.as_secs_f64() * 1e3 / samples as f64,
                        took.as_secs_f64() / (length as f64 / 1e6),
                    );
                }
                Err(error) => eprintln!("{name}: {error}"),
            }
        }
    }
    if let Some((detector, width, height, rgb)) = face_frame() {
        let image = Image {
            width,
            height,
            rgb: &rgb,
        };
        let started = std::time::Instant::now();
        for _ in 0..50 {
            detector.faces_with_points(&image).unwrap();
        }
        eprintln!(
            "the detector alone on a {width} by {height} frame: {:.1} ms",
            started.elapsed().as_secs_f64() * 1e3 / 50.0
        );
    }
}
