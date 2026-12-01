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

/// Lines every frame up where it is.
#[allow(clippy::unnecessary_wraps)]
fn same(_: isize) -> Option<Warp> {
    Some(Warp::SAME)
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
    let filled = fill_frame(
        &frame,
        &here,
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    // The frame before shows columns 10 to 13, the frame after the rest.
    assert_eq!(filled.rgb, back);
    assert_eq!(asked, 0);
    assert!(filled.invented.iter().all(|v| !v));
}

#[test]
fn what_walked_through_in_one_frame_is_outvoted() {
    let back = pattern(0);
    let here = hole(10, 18);
    let frame = covered(&back, &here);
    let away = hole(30, 38);
    let clear = covered(&back, &away);
    // Someone else walks over the place in the frame before, unpicked.
    let mut crossed = clear.clone();
    for y in 6..22 {
        for x in 8..20 {
            crossed[(y * W + x) * 3..(y * W + x) * 3 + 3].copy_from_slice(&[200, 30, 30]);
        }
    }
    let no_hole = vec![0; W * H];
    let near = [
        Near {
            offset: -1,
            rgb: &crossed,
            hole: &no_hole,
        },
        Near {
            offset: 1,
            rgb: &clear,
            hole: &away,
        },
        Near {
            offset: 2,
            rgb: &clear,
            hole: &away,
        },
    ];
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        &here,
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, 0);
    assert_eq!(filled.rgb, back);
}

#[test]
fn frames_that_disagree_lend_nothing() {
    let back = pattern(0);
    let here = hole(10, 18);
    let frame = covered(&back, &here);
    let mut crossed = back.clone();
    for y in 8..20 {
        for x in 10..18 {
            crossed[(y * W + x) * 3..(y * W + x) * 3 + 3].copy_from_slice(&[200, 30, 30]);
        }
    }
    let no_hole = vec![0; W * H];
    let near = [
        Near {
            offset: -1,
            rgb: &crossed,
            hole: &no_hole,
        },
        Near {
            offset: 1,
            rgb: &back,
            hole: &no_hole,
        },
    ];
    let mut asked = 0;
    fill_frame(
        &frame,
        &here,
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, 8 * 12);
}

#[test]
fn what_no_frame_shows_is_invented_in_the_tone_around_it_and_evened_with_the_frame_before() {
    // A flat grey wall: the model's green is moved to grey.
    let back: Vec<u8> = (0..W * H).flat_map(|_| [100, 100, 100]).collect();
    let here = hole(10, 18);
    let frame = covered(&back, &here);
    // The frame before hides the same place: nothing to borrow.
    let near = [Near {
        offset: -1,
        rgb: &frame,
        hole: &here,
    }];
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        &here,
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, 8 * 12);
    assert_eq!(filled.invented.iter().filter(|v| **v).count(), 8 * 12);
    let at = (12 * W + 12) * 3;
    assert_eq!(&filled.rgb[at..at + 3], &[100, 100, 100]);

    // Invented again on the next frame, the camera still: halfway to the
    // frame before's.
    let mut blue = filled;
    for (at, made) in blue.invented.iter().enumerate() {
        if *made {
            blue.rgb[at * 3..at * 3 + 3].copy_from_slice(&[0, 0, 200]);
        }
    }
    let mut asked = 0;
    let next = fill_frame(
        &frame,
        &here,
        (W, H),
        &near,
        &mut same,
        Some(&blue),
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(&next.rgb[at..at + 3], &[50, 50, 150]);
}

#[test]
fn a_hole_is_filled_smoothly_from_around_it() {
    // A ramp from 0 at the left to 200 at the right, its middle unknown.
    let (w, h) = (40, 8);
    let rgb: Vec<f32> = (0..w * h)
        .flat_map(|at| {
            let v = (at % w) as f32 * 200.0 / (w - 1) as f32;
            [v, v, v]
        })
        .collect();
    let hole: Vec<bool> = (0..w * h).map(|at| (12..28).contains(&(at % w))).collect();
    let mut blank = rgb.clone();
    for (at, on) in hole.iter().enumerate() {
        if *on {
            blank[at * 3..at * 3 + 3].fill(0.0);
        }
    }
    let filled = push_pull(&blank, &hole, w, h);
    for y in 0..h {
        let row: Vec<f32> = (0..w).map(|x| filled[(y * w + x) * 3]).collect();
        // Known pixels stay; the hole climbs from one side to the other.
        assert!((row[5] - rgb[(y * w + 5) * 3]).abs() < 1e-3);
        assert!(row[11] < row[20] && row[20] < row[28], "{row:?}");
        assert!((row[20] - 100.0).abs() < 25.0, "{row:?}");
    }
}

#[test]
fn invented_detail_is_no_bolder_than_the_detail_around_it() {
    // A flat wall with faint noise around the hole; the model draws a dark
    // stripe down the middle of it.
    let (w, h) = (64, 64);
    let noise = |at: usize| (((at * 2_654_435_761) >> 7) % 5) as u8;
    let known: Vec<u8> = (0..w * h)
        .flat_map(|at| {
            let v = 120 + noise(at);
            [v, v, v]
        })
        .collect();
    let invented: Vec<bool> = (0..w * h)
        .map(|at| (16..48).contains(&(at % w)) && (16..48).contains(&(at / w)))
        .collect();
    let mut made = known.clone();
    for (at, on) in invented.iter().enumerate() {
        if *on {
            let v = if (30..34).contains(&(at % w)) {
                20
            } else {
                122
            };
            made[at * 3..at * 3 + 3].fill(v);
        }
    }
    let out = settled(&known, made, &invented, (w, h));
    for (at, on) in invented.iter().enumerate() {
        if *on {
            assert!(out[at * 3].abs_diff(122) <= 8, "{} at {at}", out[at * 3]);
        }
    }
}

#[test]
fn a_moving_camera_lends_once_lined_up() {
    let here = hole(10, 18);
    let frame = covered(&pattern(0), &here);
    let moved_hole = hole(30, 38);
    let moved = covered(&pattern(5), &moved_hole);
    let near = [Near {
        offset: 1,
        rgb: &moved,
        hole: &moved_hole,
    }];
    // The camera slid five pixels: what is at x here is at x - 5 there.
    let mut slid = |_| {
        Some(Warp {
            plane: Plane([1.0, 0.0, -5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            shrink: 1.0,
        })
    };
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        &here,
        (W, H),
        &near,
        &mut slid,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, 0);
    assert_eq!(filled.rgb, pattern(0));
}

#[test]
fn a_frame_that_does_not_line_up_lends_nothing() {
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
    let filled = fill_frame(
        &frame,
        &here,
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, 8 * 12);
    assert!(filled.invented.iter().any(|v| *v));
}

#[test]
fn a_frame_with_no_hole_is_left_as_it_is() {
    let frame = pattern(0);
    let none = vec![0u8; W * H];
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        &none,
        (W, H),
        &[],
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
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
    // The green the stand-in invents is moved to the grey around it.
    let rgba = picture.rgba();
    let middle = (16 * W + 24) * 4;
    let corner = (2 * W + 2) * 4;
    assert!(
        (0..3).all(|c| rgba[middle + c].abs_diff(rgba[corner + c]) < 12),
        "{:?} {:?}",
        &rgba[middle..middle + 4],
        &rgba[corner..corner + 4]
    );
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

/// AI remove on a second of a real clip, a dancer against a green wall,
/// with the real follower and fill model. Set `CUTLASS_REMOVE_OUT` to a
/// folder to keep, for some frames, the frame after borrowing and what was
/// left for the model to invent. Slow, so run by hand with `--ignored`.
#[test]
#[ignore = "reads a real clip and runs the real models"]
fn the_real_models_take_a_dancer_out() {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let clip = local.join("6905095-hd_1920_1080_25fps.mp4");
    let (follow, fill) = (
        crate::matte_frame::real::models("follow"),
        crate::matte_frame::real::models("inpaint"),
    );
    if !clip.is_file() || !fill.join(crate::INPAINT_WEIGHTS).is_file() {
        return;
    }
    let compute = if crate::gpu_available() {
        crate::Compute::Gpu
    } else {
        crate::Compute::Cpu
    };
    let mut follower = crate::FollowModel::load(&follow, compute).unwrap();
    let inpainter = Inpainter::load(&fill, compute).unwrap();
    let temp = Temp::new();
    fs::copy(&clip, temp.0.join("dancer.mp4")).unwrap();
    let removal = Removal {
        picks: vec![Pick {
            frame: Micros(2_000_000),
            clicks: [(0.444, 0.333), (0.417, 0.556), (0.417, 0.796)]
                .iter()
                .map(|&(x, y)| PickClick { x, y, keep: true })
                .collect(),
            brushes: Vec::new(),
        }],
        ..Removal::default()
    };
    let mut draft = Draft::empty("D");
    draft.fps = 25.0;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        path: "dancer.mp4".into(),
        width: 1920,
        height: 1080,
        duration: Micros(76_926_667),
        ..MaterialVideo::default()
    });
    draft.materials.common_mask.push(RawMaterial {
        id: "r".into(),
        kind: REMOVAL.into(),
        fields: removal.to_fields(),
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(2_000_000, 1_000_000));
    segment.extra_material_refs.push("r".into());
    draft.tracks[0].segments.push(segment);
    let ask = cutlass_eval::removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let out = std::env::var_os("CUTLASS_REMOVE_OUT").map(PathBuf::from);
    let mut k = 0;
    let mut invented = 0;
    let started = std::time::Instant::now();
    remove_with(
        &readers(),
        &encoders(),
        &mut follower,
        &mut |image, hole| {
            let made = inpainter.fill(image, hole)?;
            invented += hole.iter().filter(|v| **v >= 128).count();
            if let Some(out) = out.as_ref().filter(|_| k % 5 == 0) {
                let (w, h) = (image.width, image.height);
                let mut shown = image.rgb.to_vec();
                for (at, v) in hole.iter().enumerate() {
                    if *v >= 128 {
                        shown[at * 3..at * 3 + 3].copy_from_slice(&[255, 0, 255]);
                    }
                }
                image::RgbImage::from_raw(w, h, shown)
                    .unwrap()
                    .save(out.join(format!("borrowed-{k:02}.png")))
                    .unwrap();
                image::RgbImage::from_raw(w, h, made.clone())
                    .unwrap()
                    .save(out.join(format!("filled-{k:02}.png")))
                    .unwrap();
            }
            k += 1;
            Ok(made)
        },
        &ask,
        &temp.0,
        &mut |_| true,
    )
    .unwrap();
    eprintln!(
        "{k} frames invented, {invented} pixels in all, in {:.2?}",
        started.elapsed()
    );
}

/// Each step of the fill on a project's own clip, for the frames from
/// `CUTLASS_TRACE_FROM` to `CUTLASS_TRACE_TO` (counted among the frames
/// the model fills): what is left to invent over what was borrowed, the
/// model's raw fill, and that fill settled, into `CUTLASS_REMOVE_OUT`. The
/// project (`CUTLASS_TRACE_PROJECT`) is copied, not changed; the filled
/// video lands there as `traced.mp4`. Run by hand with `--ignored`.
#[test]
#[ignore = "reads a project and runs the real models"]
fn trace_a_project_clip() {
    let (Some(project), Some(out)) = (
        std::env::var_os("CUTLASS_TRACE_PROJECT").map(PathBuf::from),
        std::env::var_os("CUTLASS_REMOVE_OUT").map(PathBuf::from),
    ) else {
        return;
    };
    let number = |name: &str, or: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(or)
    };
    let (from, to) = (
        number("CUTLASS_TRACE_FROM", 0),
        number("CUTLASS_TRACE_TO", 0),
    );
    let (follow, fill) = (
        crate::matte_frame::real::models("follow"),
        crate::matte_frame::real::models("inpaint"),
    );
    let compute = if crate::gpu_available() {
        crate::Compute::Gpu
    } else {
        crate::Compute::Cpu
    };
    let mut follower = crate::FollowModel::load(&follow, compute).unwrap();
    let inpainter = Inpainter::load(&fill, compute).unwrap();
    let draft: Draft =
        serde_json::from_slice(&fs::read(project.join("draft_info.json")).unwrap()).unwrap();
    let temp = Temp::new();
    let video = draft.materials.videos.first().unwrap();
    let to_copy = temp.0.join(&video.path);
    fs::create_dir_all(to_copy.parent().unwrap()).unwrap();
    fs::copy(project.join(&video.path), &to_copy).unwrap();
    let segment = draft
        .tracks
        .iter()
        .flat_map(|t| &t.segments)
        .find(|s| !s.extra_material_refs.is_empty())
        .unwrap()
        .id
        .clone();
    let ask = cutlass_eval::removal_ask(&draft, Some(&temp.0), &segment).unwrap();
    fs::create_dir_all(&out).unwrap();
    let save = |rgb: &[u8], w: u32, h: u32, name: String| {
        image::RgbImage::from_raw(w, h, rgb.to_vec())
            .unwrap()
            .save(out.join(name))
            .unwrap();
    };
    let mut k = 0;
    let started = std::time::Instant::now();
    let file = remove_with(
        &readers(),
        &encoders(),
        &mut follower,
        &mut |image, hole| {
            let made = inpainter.fill(image, hole)?;
            if (from..=to).contains(&k) {
                let (w, h) = (image.width, image.height);
                let mut shown = image.rgb.to_vec();
                for (at, v) in hole.iter().enumerate() {
                    if *v >= 128 {
                        shown[at * 3..at * 3 + 3].copy_from_slice(&[255, 0, 255]);
                    }
                }
                save(&shown, w, h, format!("{k:04}-a-left.png"));
                save(&made, w, h, format!("{k:04}-b-model.png"));
                let invented: Vec<bool> = hole.iter().map(|v| *v >= 128).collect();
                let settled = settled(image.rgb, made.clone(), &invented, (w as usize, h as usize));
                save(&settled, w, h, format!("{k:04}-c-settled.png"));
            }
            k += 1;
            Ok(made)
        },
        &ask,
        &temp.0,
        &mut |_| true,
    )
    .unwrap();
    fs::copy(&file, out.join("traced.mp4")).unwrap();
    eprintln!("{k} frames invented in {:.2?}", started.elapsed());
}

/// One traced frame filled with its hole in other shapes: as it is, grown
/// further, and its box. `CUTLASS_TRY_DIR` holds `left.png` (the frame with
/// its hole in magenta) and `src/` (the clip's frames as `f*.png`); the one
/// matching outside the hole is the frame filled. Run by hand.
#[test]
#[ignore = "reads traced frames and runs the real model"]
fn try_hole_shapes() {
    let Some(dir) = std::env::var_os("CUTLASS_TRY_DIR").map(PathBuf::from) else {
        return;
    };
    let fill = crate::matte_frame::real::models("inpaint");
    let compute = if crate::gpu_available() {
        crate::Compute::Gpu
    } else {
        crate::Compute::Cpu
    };
    let inpainter = Inpainter::load(&fill, compute).unwrap();
    let left = image::open(dir.join("left.png")).unwrap().to_rgb8();
    let (w, h) = (left.width() as usize, left.height() as usize);
    let hole: Vec<u8> = left
        .as_raw()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| if *p == [255, 0, 255] { 255 } else { 0 })
        .collect();
    let mut best: Option<(u64, Vec<u8>)> = None;
    for entry in fs::read_dir(dir.join("src")).unwrap() {
        let frame = image::open(entry.unwrap().path())
            .unwrap()
            .to_rgb8()
            .into_raw();
        let off: u64 = (0..w * h)
            .filter(|at| hole[*at] == 0)
            .map(|at| {
                (0..3)
                    .map(|c| u64::from(frame[at * 3 + c].abs_diff(left.as_raw()[at * 3 + c])))
                    .sum::<u64>()
            })
            .sum();
        if best.as_ref().is_none_or(|(b, _)| off < *b) {
            best = Some((off, frame));
        }
    }
    let frame = best.unwrap().1;
    let mut grown = hole.clone();
    grow_hole(&mut grown, w, h, 24);
    let (x0, y0, x1, y1) = bounds(&hole, w, h).unwrap();
    let boxed: Vec<u8> = (0..w * h)
        .map(|at| {
            let (x, y) = (at % w, at / w);
            if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                255
            } else {
                0
            }
        })
        .collect();
    for (name, shape) in [("asis", &hole), ("grown", &grown), ("box", &boxed)] {
        let image = Image {
            width: w as u32,
            height: h as u32,
            rgb: &frame,
        };
        let made = inpainter.fill(&image, shape).unwrap();
        let invented: Vec<bool> = shape.iter().map(|v| *v >= 128).collect();
        let settled = settled(&frame, made.clone(), &invented, (w, h));
        for (step, rgb) in [("model", made), ("settled", settled)] {
            image::RgbImage::from_raw(w as u32, h as u32, rgb)
                .unwrap()
                .save(dir.join(format!("try-{name}-{step}.png")))
                .unwrap();
        }
    }
}
