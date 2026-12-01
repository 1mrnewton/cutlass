use std::fs::{self, File};
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_codec::ContainerId;
use cutlass_container::{Demux, OpenError, ProbeResult};
use cutlass_effects::{Pick, PickClick, REMOVAL, Removal};
use cutlass_engine::decoded_picture;
use cutlass_export::write_pictures;
use cutlass_isobmff::IsoBmffFile;
use cutlass_model::{Draft, FrameRate, MaterialVideo, Micros, RawMaterial, Segment};
use cutlass_store::find_removed;

use super::*;
use crate::{Matte, Prompt};

const W: usize = 48;
const H: usize = 32;

/// A pattern every pixel of which differs, moved `shift` pixels across.
fn pattern(shift: usize) -> Vec<u8> {
    (0..H)
        .flat_map(|y| {
            (0..W).flat_map(move |x| {
                let x = x + shift;
                let v = |c: usize| ((x * (3 + c) + y * (7 - c) + (x * y) % (11 + c)) % 256) as u8;
                [v(0), v(1), v(2)]
            })
        })
        .collect()
}

/// A hole over columns `x0..x1` and rows 8 to 20.
fn hole(x0: usize, x1: usize) -> Vec<u8> {
    (0..W * H)
        .map(|at| {
            let (x, y) = (at % W, at / W);
            if (x0..x1).contains(&x) && (8..20).contains(&y) {
                255
            } else {
                0
            }
        })
        .collect()
}

/// `rgb` with its hole painted magenta: the object to take out.
fn covered(rgb: &[u8], hole: &[u8]) -> Vec<u8> {
    let mut out = rgb.to_vec();
    for (at, value) in hole.iter().enumerate() {
        if *value == 255 {
            out[at * 3..at * 3 + 3].copy_from_slice(&[255, 0, 255]);
        }
    }
    out
}

/// Invents flat green, counting the pixels it was asked for.
fn green(asked: &mut usize) -> impl FnMut(&Image<'_>, &[u8]) -> Result<Vec<u8>, VisionError> + '_ {
    move |image, hole| {
        let mut out = image.rgb.to_vec();
        for (at, value) in hole.iter().enumerate() {
            if *value >= 128 {
                *asked += 1;
                out[at * 3..at * 3 + 3].copy_from_slice(&[0, 255, 0]);
            }
        }
        Ok(out)
    }
}

#[test]
fn a_still_shot_borrows_the_background_from_the_frames_around() {
    let back = pattern(0);
    let (here, later, earlier) = (hole(10, 18), hole(22, 30), hole(14, 22));
    let frame = covered(&back, &here);
    let after = covered(&back, &later);
    let prior = covered(&back, &earlier);
    let near = [
        Near {
            offset: -1,
            rgb: &prior,
            hole: &earlier,
        },
        Near {
            offset: 1,
            rgb: &after,
            hole: &later,
        },
    ];
    let mut asked = 0;
    let filled = fill_frame(&frame, &here, (W, H), &near, None, &mut green(&mut asked)).unwrap();
    // The frame before shows columns 10 to 13, the frame after the rest.
    assert_eq!(filled.rgb, back);
    assert_eq!(asked, 0);
    assert!(filled.invented.iter().all(|v| !v));
}

#[test]
fn what_no_frame_shows_is_invented_and_evened_with_the_frame_before() {
    let back = pattern(0);
    let here = hole(10, 18);
    let frame = covered(&back, &here);
    // The frame before hides the same place: nothing to borrow.
    let near = [Near {
        offset: -1,
        rgb: &frame,
        hole: &here,
    }];
    let mut asked = 0;
    let filled = fill_frame(&frame, &here, (W, H), &near, None, &mut green(&mut asked)).unwrap();
    assert_eq!(asked, 8 * 12);
    assert_eq!(filled.invented.iter().filter(|v| **v).count(), 8 * 12);
    let at = (12 * W + 12) * 3;
    assert_eq!(&filled.rgb[at..at + 3], &[0, 255, 0]);

    // Invented again on the next frame, the camera still: halfway to the
    // frame before's.
    let mut blue = filled;
    for (at, made) in blue.invented.iter().enumerate() {
        if *made {
            blue.rgb[at * 3..at * 3 + 3].copy_from_slice(&[0, 0, 255]);
        }
    }
    let mut asked = 0;
    let next = fill_frame(
        &frame,
        &here,
        (W, H),
        &near,
        Some(&blue),
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(&next.rgb[at..at + 3], &[0, 128, 128]);
}

#[test]
fn a_moving_camera_borrows_nothing() {
    let here = hole(10, 18);
    let frame = covered(&pattern(0), &here);
    let moved_hole = hole(30, 38);
    let moved = covered(&pattern(5), &moved_hole);
    let near = [Near {
        offset: 1,
        rgb: &moved,
        hole: &moved_hole,
    }];
    let mut asked = 0;
    let filled = fill_frame(&frame, &here, (W, H), &near, None, &mut green(&mut asked)).unwrap();
    assert_eq!(asked, 8 * 12);
    assert!(filled.invented.iter().any(|v| *v));
}

#[test]
fn a_frame_with_no_hole_is_left_as_it_is() {
    let frame = pattern(0);
    let none = vec![0u8; W * H];
    let mut asked = 0;
    let filled = fill_frame(&frame, &none, (W, H), &[], None, &mut green(&mut asked)).unwrap();
    assert_eq!(filled.rgb, frame);
    assert_eq!(asked, 0);
}

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-remove-job-{}-{}",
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

/// Hides a box in the middle of every frame.
struct Middle;

impl Follower for Middle {
    fn id(&self) -> &str {
        "middle"
    }

    fn reset(&mut self) {}

    fn step(&mut self, image: &Image<'_>, _: Option<&Prompt>) -> Result<Matte, VisionError> {
        let (w, h) = (image.width as usize, image.height as usize);
        let alpha = (0..w * h)
            .map(|at| {
                let (x, y) = (at % w, at / w);
                if (16..32).contains(&x) && (8..24).contains(&y) {
                    255
                } else {
                    0
                }
            })
            .collect();
        Ok(Matte::new(image.width, image.height, alpha).unwrap())
    }
}

/// A project holding a six-frame 48 by 32 movie of flat grey at 10 a
/// second, and a draft whose clip shows 0.1 s to 0.5 s of it with
/// `removal`.
fn project(removal: &Removal) -> (Temp, Draft) {
    let temp = Temp::new();
    let movie = PictureMovie {
        width: W as u32,
        height: H as u32,
        frame_rate: FrameRate {
            numerator: 10,
            denominator: 1,
        },
        bitrate: 2_000_000,
        frames: 6,
    };
    write_pictures(
        &encoders(),
        &movie,
        &temp.0.join("walk.mp4"),
        &mut |k| {
            let g = 40 + 30 * k as u8;
            Ok((0..W * H).flat_map(|_| [g, g, g, 255]).collect())
        },
        &mut |_, _| true,
    )
    .unwrap();
    let mut draft = Draft::empty("D");
    draft.fps = 10.0;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        path: "walk.mp4".into(),
        width: W as i32,
        height: H as i32,
        duration: Micros(600_000),
        ..MaterialVideo::default()
    });
    draft.materials.common_mask.push(RawMaterial {
        id: "r".into(),
        kind: REMOVAL.into(),
        fields: removal.to_fields(),
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 400_000));
    segment.source_range = Some(TimeRange::new(100_000, 400_000));
    segment.extra_material_refs.push("r".into());
    draft.tracks[0].segments.push(segment);
    (temp, draft)
}

fn picked() -> Removal {
    Removal {
        picks: vec![Pick {
            frame: Micros(200_000),
            clicks: vec![PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        grow: 0.0,
    }
}

#[test]
fn the_job_writes_a_filled_video_its_clip_finds() {
    let (temp, draft) = project(&picked());
    let ask = cutlass_eval::removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let mut heard = Vec::new();
    let mut asked = 0;
    let file = remove_with(
        &readers(),
        &encoders(),
        &mut Middle,
        &mut green(&mut asked),
        &ask,
        &temp.0,
        &mut |done| {
            heard.push(done);
            true
        },
    )
    .unwrap();
    assert!(file.parent().unwrap().ends_with("Resources/video_removed"));
    let (found, _) = find_removed(&temp.0, &ask.key(), &ask.range).unwrap();
    assert_eq!(found.canonicalize().unwrap(), file.canonicalize().unwrap());
    // Each frame is a different grey: the camera never counts as still, so
    // every frame's hole is invented.
    assert!(asked > 0 && asked % (16 * 16) == 0, "{asked}");
    assert!(heard.windows(2).all(|pair| pair[0] <= pair[1]));
    assert!((heard.last().copied().unwrap() - 1.0).abs() < 1e-6);

    let mut media = readers().open(&file).unwrap();
    let held = media
        .decode_at(Micros(100_000), &TimeRange::new(0, 1_000_000))
        .unwrap();
    let Ok(cutlass_picture::Picture::Cpu(picture)) = decoded_picture(&held.frame) else {
        panic!("not in memory");
    };
    assert_eq!((picture.width(), picture.height()), (W as u32, H as u32));
    let rgba = picture.rgba();
    let middle = (16 * W + 24) * 4;
    assert!(
        rgba[middle + 1] > 200 && rgba[middle] < 60,
        "{:?}",
        &rgba[middle..middle + 4]
    );
    let corner = (2 * W + 2) * 4;
    assert!(rgba[corner].abs_diff(rgba[corner + 1]) < 12);
}

#[test]
fn a_stopped_job_leaves_nothing() {
    let (temp, draft) = project(&picked());
    let ask = cutlass_eval::removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let mut asked = 0;
    let stopped = remove_with(
        &readers(),
        &encoders(),
        &mut Middle,
        &mut green(&mut asked),
        &ask,
        &temp.0,
        &mut |done| done < 0.75,
    );
    assert_eq!(stopped, Err(EnhanceJobError::Stopped));
    assert!(find_removed(&temp.0, &ask.key(), &ask.range).is_none());
}
