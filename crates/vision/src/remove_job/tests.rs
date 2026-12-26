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

use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder};

use super::*;
use crate::{Matte, Prompt};

const W: usize = 48;
const H: usize = 32;

/// The pixels the model is asked for in an 8 by 12 hole: grown by
/// [`FILL_GROW`] of the short side, a pixel all round.
const GROWN: usize = 10 * 14;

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

/// Where the follower is sure of the object: all of `hole`.
fn sure(hole: &[u8]) -> Vec<bool> {
    hole.iter().map(|v| *v == 255).collect()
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
fn same(_: isize, _: bool) -> Option<Warp> {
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
        (&here, &sure(&here)),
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
        (&here, &sure(&here)),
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
fn what_lenders_show_of_the_object_itself_is_invented() {
    let back = pattern(0);
    let here = hole(10, 18);
    let frame = covered(&back, &here);
    // Each frame around shows most of the object where their follower
    // missed it, as a hand it took for another's: lent, it would put the
    // object back.
    let away = hole(30, 38);
    let mut missed = covered(&back, &away);
    for y in 8..20 {
        for x in 10..16 {
            missed[(y * W + x) * 3..(y * W + x) * 3 + 3].copy_from_slice(&[250, 6, 248]);
        }
    }
    let near = [
        Near {
            offset: -1,
            rgb: &missed,
            hole: &away,
        },
        Near {
            offset: 1,
            rgb: &missed,
            hole: &away,
        },
    ];
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        (&here, &sure(&here)),
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert!(asked > 0);
    for y in 8..20 {
        for x in 10..16 {
            let at = (y * W + x) * 3;
            assert_eq!(&filled.rgb[at..at + 3], &[0, 255, 0], "({x}, {y})");
        }
    }
    // Where the follower was unsure, the lent colour is taken as it is.
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        (&here, &[false; W * H]),
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, 0);
    assert_eq!(
        &filled.rgb[(8 * W + 10) * 3..(8 * W + 10) * 3 + 3],
        &[250, 6, 248]
    );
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
        (&here, &sure(&here)),
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, GROWN);
}

#[test]
fn what_no_frame_shows_is_invented_and_evened_with_the_frame_before() {
    // A flat grey wall, the model's fill kept as it made it.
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
        (&here, &sure(&here)),
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, GROWN);
    assert_eq!(filled.invented.iter().filter(|v| **v).count(), GROWN);
    let at = (12 * W + 12) * 3;
    assert_eq!(&filled.rgb[at..at + 3], &[0, 255, 0]);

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
        (&here, &sure(&here)),
        (W, H),
        &near,
        &mut same,
        Some(&blue),
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(&next.rgb[at..at + 3], &[0, 128, 100]);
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
    let mut slid = |_, _| {
        Some(Warp {
            plane: Plane([1.0, 0.0, -5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            shrink: 1.0,
        })
    };
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        (&here, &sure(&here)),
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
fn the_move_is_searched_only_when_the_guess_does_not_hold() {
    let here = hole(10, 18);
    let frame = covered(&pattern(0), &here);
    let moved_hole = hole(30, 38);
    let moved = covered(&pattern(5), &moved_hole);
    let near = [
        Near {
            offset: -1,
            rgb: &pattern(0),
            hole: &[0; W * H],
        },
        Near {
            offset: 1,
            rgb: &moved,
            hole: &moved_hole,
        },
    ];
    // The guess is that nothing moved: right for the frame before, wrong
    // for the one after, whose search finds the slide.
    let mut searched = Vec::new();
    let mut guessed = |offset: isize, search: bool| {
        if search {
            searched.push(offset);
            return Some(Warp {
                plane: Plane([1.0, 0.0, -5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                shrink: 1.0,
            });
        }
        Some(Warp::SAME)
    };
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        (&here, &sure(&here)),
        (W, H),
        &near,
        &mut guessed,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(searched, [1]);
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
        (&here, &sure(&here)),
        (W, H),
        &near,
        &mut same,
        None,
        &mut green(&mut asked),
    )
    .unwrap();
    assert_eq!(asked, GROWN);
    assert!(filled.invented.iter().any(|v| *v));
}

#[test]
fn a_frame_with_no_hole_is_left_as_it_is() {
    let frame = pattern(0);
    let none = vec![0u8; W * H];
    let mut asked = 0;
    let filled = fill_frame(
        &frame,
        (&none, &sure(&none)),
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
    assert!(asked > 0, "{asked}");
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
    // The middle is the stand-in's green, kept as it made it; the corner,
    // far from the hole, stays grey.
    let rgba = picture.rgba();
    let middle = (16 * W + 24) * 4;
    let corner = (2 * W + 2) * 4;
    assert!(
        rgba[middle + 1] > 200 && rgba[middle] < 60 && rgba[middle + 2] < 60,
        "{:?}",
        &rgba[middle..middle + 4]
    );
    assert!(
        (0..3).all(|c| rgba[corner + c].abs_diff(100) < 12),
        "{:?}",
        &rgba[corner..corner + 4]
    );
}

#[test]
fn a_photo_is_filled_as_one_picture_its_clip_finds_however_it_is_trimmed() {
    let (temp, mut draft) = project(&picked());
    let rgb: Vec<u8> = (0..W * H).flat_map(|_| [90, 120, 150]).collect();
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&rgb, W as u32, H as u32, ExtendedColorType::Rgb8)
        .unwrap();
    fs::write(temp.0.join("photo.png"), png).unwrap();
    let video = &mut draft.materials.videos[0];
    video.kind = "photo".into();
    video.path = "photo.png".into();
    video.duration = Micros(10_800_000_000);
    // Picked where the playhead stood, past the photo's one picture.
    let mut removal = picked();
    removal.picks[0].frame = Micros(1_700_000);
    draft.materials.common_mask[0].fields = removal.to_fields();
    let ask = cutlass_eval::removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert!(ask.still);
    let readers = crate::matte_job::tests::readers_with_stills();
    // A link left where the picture is written aside is not followed.
    let mine = temp.0.join("mine");
    fs::write(&mine, b"mine").unwrap();
    #[cfg(unix)]
    {
        let kept = removed_file(&temp.0, &ask.key(), &ask.range).unwrap();
        std::os::unix::fs::symlink(&mine, kept.with_extension("part")).unwrap();
    }
    let mut heard = Vec::new();
    let mut asked = 0;
    let file = remove_with(
        &readers,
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
    // No other frame to borrow from: all of the hole is invented.
    assert!(asked > 0);
    assert_eq!(heard.last().copied(), Some(1.0));
    let (found, _) = find_removed(&temp.0, &ask.key(), &ask.range).unwrap();
    assert_eq!(found.canonicalize().unwrap(), file.canonicalize().unwrap());
    let mut media = readers.open(&file).unwrap();
    let held = media.decode_at(Micros(0), &ask.range).unwrap();
    let Ok(cutlass_picture::Picture::Cpu(picture)) = decoded_picture(&held.frame) else {
        panic!("not in memory");
    };
    assert_eq!((picture.width(), picture.height()), (W as u32, H as u32));
    let rgba = picture.rgba();
    let middle = (16 * W + 24) * 4;
    let corner = (2 * W + 2) * 4;
    assert!(
        rgba[middle + 1] > 200 && rgba[middle] < 60,
        "{:?}",
        &rgba[middle..middle + 4]
    );
    assert_eq!(&rgba[corner..corner + 3], &[90, 120, 150]);
    assert_eq!(fs::read(&mine).unwrap(), b"mine");
    let leftovers = fs::read_dir(file.parent().unwrap()).unwrap().count();
    assert_eq!(leftovers, 1, "no part file is left");

    // Trimmed elsewhere, the photo keeps its fill.
    draft.tracks[0].segments[0].source_range = Some(TimeRange::new(5_000_000, 2_000_000));
    let trimmed = cutlass_eval::removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!((trimmed.key(), trimmed.range), (ask.key(), ask.range));
}

/// Hides the middle third of every frame across, whatever its size.
struct MiddleThird {
    seen: Vec<(u32, u32)>,
}

impl Follower for MiddleThird {
    fn id(&self) -> &str {
        "middle third"
    }

    fn reset(&mut self) {}

    fn step(&mut self, image: &Image<'_>, _: Option<&Prompt>) -> Result<Matte, VisionError> {
        self.seen.push((image.width, image.height));
        let (w, h) = (image.width as usize, image.height as usize);
        let alpha = (0..w * h)
            .map(|at| {
                if (w / 3..2 * w / 3).contains(&(at % w)) {
                    255
                } else {
                    0
                }
            })
            .collect();
        Ok(Matte::new(image.width, image.height, alpha).unwrap())
    }
}

#[test]
fn a_big_photo_is_followed_smaller_and_filled_at_its_own_size() {
    let (temp, mut draft) = project(&picked());
    let (pw, ph) = (3000_u32, 60_u32);
    let rgb: Vec<u8> = (0..pw * ph).flat_map(|_| [90, 120, 150]).collect();
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&rgb, pw, ph, ExtendedColorType::Rgb8)
        .unwrap();
    fs::write(temp.0.join("wide.png"), png).unwrap();
    let video = &mut draft.materials.videos[0];
    video.kind = "photo".into();
    video.path = "wide.png".into();
    video.width = pw as i32;
    video.height = ph as i32;
    let ask = cutlass_eval::removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let readers = crate::matte_job::tests::readers_with_stills();
    let mut follower = MiddleThird { seen: Vec::new() };
    let mut asked = 0;
    let file = remove_with(
        &readers,
        &encoders(),
        &mut follower,
        &mut green(&mut asked),
        &ask,
        &temp.0,
        &mut |_| true,
    )
    .unwrap();
    assert_eq!(follower.seen, vec![(2048, 41)], "followed at 2048 across");
    let mut media = readers.open(&file).unwrap();
    let held = media.decode_at(Micros(0), &ask.range).unwrap();
    let Ok(cutlass_picture::Picture::Cpu(picture)) = decoded_picture(&held.frame) else {
        panic!("not in memory");
    };
    assert_eq!(
        (picture.width(), picture.height()),
        (pw, ph),
        "filled at its own size"
    );
    let rgba = picture.rgba();
    let at = |x: u32| ((30 * pw + x) * 4) as usize;
    assert!(
        rgba[at(1500) + 1] > 200,
        "{:?}",
        &rgba[at(1500)..at(1500) + 4]
    );
    assert_eq!(&rgba[at(50)..at(50) + 3], &[90, 120, 150]);
    assert_eq!(&rgba[at(2950)..at(2950) + 3], &[90, 120, 150]);
}

/// A photo's hole is what the follower found grown by the user's grow
/// alone: no video margin past it, which on a big photo filled a wide
/// band of what was not picked with a grey haze.
#[test]
fn a_photo_is_filled_only_where_the_object_is() {
    let mut removal = picked();
    removal.grow = 0.0;
    let (temp, mut draft) = project(&removal);
    let side = 600_u32;
    let rgb: Vec<u8> = (0..side * side).flat_map(|_| [90, 120, 150]).collect();
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&rgb, side, side, ExtendedColorType::Rgb8)
        .unwrap();
    fs::write(temp.0.join("square.png"), png).unwrap();
    let video = &mut draft.materials.videos[0];
    video.kind = "photo".into();
    video.path = "square.png".into();
    video.width = side as i32;
    video.height = side as i32;
    let ask = cutlass_eval::removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let readers = crate::matte_job::tests::readers_with_stills();
    let mut asked = 0;
    let file = remove_with(
        &readers,
        &encoders(),
        &mut MiddleThird { seen: Vec::new() },
        &mut green(&mut asked),
        &ask,
        &temp.0,
        &mut |_| true,
    )
    .unwrap();
    let mut media = readers.open(&file).unwrap();
    let held = media.decode_at(Micros(0), &ask.range).unwrap();
    let Ok(cutlass_picture::Picture::Cpu(picture)) = decoded_picture(&held.frame) else {
        panic!("not in memory");
    };
    let rgba = picture.rgba();
    let at = |x: u32| ((300 * side + x) * 4) as usize;
    // The middle third (200 to 400) is filled; ten pixels past it is not.
    assert!(rgba[at(300) + 1] > 200, "{:?}", &rgba[at(300)..at(300) + 4]);
    for x in [190, 410] {
        assert_eq!(&rgba[at(x)..at(x) + 3], &[90, 120, 150], "at {x}");
    }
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
/// model's fill, the frame as it came, and the hole, into `CUTLASS_REMOVE_OUT`. The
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
    let mut filling = std::time::Duration::ZERO;
    let mut followed_at = None;
    let file = remove_with(
        &readers(),
        &encoders(),
        &mut follower,
        &mut |image, hole| {
            if to > 0 && k > to {
                return Err(VisionError::Model {
                    message: "traced far enough".to_owned(),
                });
            }
            let timer = std::time::Instant::now();
            let made = inpainter.fill(image, hole)?;
            filling += timer.elapsed();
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
                save(image.rgb, w, h, format!("{k:04}-d-raw.png"));
                let holed: Vec<u8> = hole.iter().flat_map(|v| [*v, *v, *v]).collect();
                save(&holed, w, h, format!("{k:04}-e-hole.png"));
            }
            k += 1;
            Ok(made)
        },
        &ask,
        &temp.0,
        &mut |done| {
            if done >= 0.5 && followed_at.is_none() {
                followed_at = Some(started.elapsed());
            }
            true
        },
    );
    // Stopped past CUTLASS_TRACE_TO: no video, only the frames.
    if let Ok(file) = file {
        fs::copy(&file, out.join("traced.mp4")).unwrap();
    } else if to == 0 {
        file.unwrap();
    }
    eprintln!(
        "{k} frames invented in {:.2?}: following {:.2?}, the fill model {filling:.2?}",
        started.elapsed(),
        followed_at.unwrap_or_default()
    );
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
        image::RgbImage::from_raw(w as u32, h as u32, made)
            .unwrap()
            .save(dir.join(format!("try-{name}.png")))
            .unwrap();
    }
}

/// AI remove on a real photo, `CUTLASS_REMOVE_PHOTO`, with the real
/// follower and fill model, from a tap at its middle: how long it takes,
/// and, run under `/usr/bin/time -l`, how much memory a phone-sized photo
/// needs. Set `CUTLASS_REMOVE_OUT` to keep the filled photo.
#[test]
#[ignore = "runs the real models on a real photo; run with --release --ignored --nocapture"]
fn the_real_models_fill_a_photo() {
    let Some(photo) = std::env::var_os("CUTLASS_REMOVE_PHOTO").map(PathBuf::from) else {
        return;
    };
    let (follow, fill) = (
        crate::matte_frame::real::models("follow"),
        crate::matte_frame::real::models("inpaint"),
    );
    let compute = if crate::gpu_available() {
        crate::Compute::Gpu
    } else {
        crate::Compute::Cpu
    };
    let temp = Temp::new();
    fs::copy(&photo, temp.0.join("photo.jpg")).unwrap();
    let (width, height) = image::image_dimensions(&photo).unwrap();
    // `CUTLASS_REMOVE_CLICK` (`x,y` shares) taps elsewhere than the middle.
    let spot: (f64, f64) = std::env::var("CUTLASS_REMOVE_CLICK")
        .ok()
        .and_then(|spot| {
            let (x, y) = spot.split_once(',')?;
            Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
        })
        .unwrap_or((0.5, 0.5));
    let removal = Removal {
        picks: vec![Pick {
            frame: Micros(0),
            clicks: vec![PickClick {
                x: spot.0,
                y: spot.1,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        ..Removal::default()
    };
    let mut draft = Draft::empty("D");
    draft.fps = 30.0;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "photo".into(),
        path: "photo.jpg".into(),
        width: width as i32,
        height: height as i32,
        duration: Micros(10_800_000_000),
        ..MaterialVideo::default()
    });
    draft.materials.common_mask.push(RawMaterial {
        id: "r".into(),
        kind: REMOVAL.into(),
        fields: removal.to_fields(),
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 3_000_000));
    segment.source_range = Some(TimeRange::new(0, 3_000_000));
    segment.extra_material_refs.push("r".into());
    draft.tracks[0].segments.push(segment);
    let ask = cutlass_eval::removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let mut readers = crate::matte_job::tests::readers_with_stills();
    cutlass_jpeg::register_decoders(readers.decoders_mut());
    let started = std::time::Instant::now();
    // As a phone runs it: one model at a time.
    let file = remove_photo(
        &readers,
        &mut || {
            // `CUTLASS_REMOVE_WITH=follow` finds the hole with the follower,
            // else with the selection model, as the apps do.
            let boxed: Box<dyn Follower + Send> =
                if std::env::var("CUTLASS_REMOVE_WITH").is_ok_and(|with| with == "follow") {
                    Box::new(crate::FollowModel::load(&follow, compute)?)
                } else {
                    let select = crate::matte_frame::real::models("vision");
                    Box::new(Selected(crate::MobileSam::load(&select, compute)?))
                };
            Ok(boxed)
        },
        &mut || Inpainter::load(&fill, compute),
        &ask,
        &temp.0,
        &mut || {},
        &mut |_| true,
    )
    .unwrap();
    println!(
        "a {width}x{height} photo filled on the {compute:?} in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    if let Some(out) = std::env::var_os("CUTLASS_REMOVE_OUT").map(PathBuf::from) {
        fs::copy(&file, out.join("filled-photo.png")).unwrap();
    }
}
