use std::fs::{self, File};
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_codec::ContainerId;
use cutlass_container::{Demux, OpenError, Probe, ProbeResult};
use cutlass_effects::{MATTING, Matting, MattingMode, PickClick};
use cutlass_engine::decoded_picture;
use cutlass_export::write_pictures;
use cutlass_isobmff::IsoBmffFile;
use cutlass_model::{Draft, FrameRate, MaterialVideo, Micros, RawMaterial, Segment, TimeRange};
use cutlass_store::find_matte;

use super::*;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-matte-job-{}-{}",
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

const W: u32 = 32;
const H: u32 = 24;

/// Frame `k` of the movie is flat grey `GREYS[k]`, so a stub can tell which
/// frame it was handed.
const GREYS: [u8; 10] = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180];

/// A project holding a ten-frame 32 by 24 movie at 10 a second, and a
/// draft whose clip shows 0.2 s to 0.6 s of it (frames 2 to 5), with
/// `matting`.
fn project(matting: &Matting) -> (Temp, Draft) {
    let temp = Temp::new();
    let movie = PictureMovie {
        width: W,
        height: H,
        frame_rate: FrameRate {
            numerator: 10,
            denominator: 1,
        },
        bitrate: 2_000_000,
        frames: 10,
    };
    write_pictures(
        &encoders(),
        &movie,
        &temp.0.join("walk.mp4"),
        &mut |k| {
            let g = GREYS[k as usize];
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
        duration: Micros(1_000_000),
        ..MaterialVideo::default()
    });
    draft.materials.common_mask.push(RawMaterial {
        id: "r".into(),
        kind: MATTING.into(),
        fields: matting.to_fields(),
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 400_000));
    segment.source_range = Some(TimeRange::new(200_000, 400_000));
    segment.extra_material_refs.push("r".into());
    draft.tracks[0].segments.push(segment);
    (temp, draft)
}

fn ask(temp: &Temp, draft: &Draft) -> MatteAsk {
    cutlass_eval::matte_ask(draft, Some(&temp.0), &"v".into()).unwrap()
}

/// Which movie frame a flat grey picture is, within the codec's error.
fn frame_of(rgb: &[u8]) -> usize {
    let g = rgb[rgb.len() / 2];
    GREYS
        .iter()
        .enumerate()
        .min_by_key(|(_, grey)| grey.abs_diff(g))
        .map(|(k, _)| k)
        .unwrap()
}

/// Keeps the left half, or `width` pixels of it when set; can be told to
/// answer at the wrong size.
struct LeftHalf {
    wrong_size: bool,
}

impl Matter for LeftHalf {
    fn id(&self) -> &str {
        "left-half"
    }

    fn matte(&mut self, image: &Image<'_>) -> Result<Matte, VisionError> {
        let width = if self.wrong_size {
            image.width + 2
        } else {
            image.width
        };
        let alpha = (0..width * image.height)
            .map(|i| if i % width < width / 2 { 255 } else { 0 })
            .collect();
        Ok(Matte::new(width, image.height, alpha).unwrap())
    }
}

/// Answers each step with a matte whose kept share is the frame's own
/// number over ten, keeping the left columns, and records what it saw.
#[derive(Default)]
struct Recorder {
    steps: Vec<(usize, Option<Prompt>)>,
    resets: usize,
}

impl Follower for Recorder {
    fn id(&self) -> &str {
        "recorder"
    }

    fn reset(&mut self) {
        self.resets += 1;
    }

    fn step(&mut self, image: &Image<'_>, prompt: Option<&Prompt>) -> Result<Matte, VisionError> {
        let k = frame_of(image.rgb);
        self.steps.push((k, prompt.cloned()));
        if let Some(mask) = prompt.and_then(|prompt| prompt.mask.clone()) {
            return Ok(mask);
        }
        let kept = image.width * k as u32 / 10;
        let alpha = (0..image.width * image.height)
            .map(|i| if i % image.width < kept { 255 } else { 0 })
            .collect();
        Ok(Matte::new(image.width, image.height, alpha).unwrap())
    }
}

/// The written matte video's frames' first-row greys, decoded.
fn read_back(file: &Path, frames: usize) -> Vec<Vec<u8>> {
    let mut media = readers().open(file).unwrap();
    (0..frames)
        .map(|k| {
            let at = Micros(k as i64 * 100_000);
            let held = media
                .decode_at(at, &TimeRange::new(0, frames as i64 * 100_000))
                .unwrap();
            let Ok(cutlass_picture::Picture::Cpu(picture)) = decoded_picture(&held.frame) else {
                panic!("not in memory");
            };
            let row = picture.width() as usize;
            picture.rgba()[..row * 4].chunks(4).map(|p| p[0]).collect()
        })
        .collect()
}

#[test]
fn auto_removal_writes_a_grey_matte_video_its_stretch_finds() {
    let (temp, draft) = project(&Matting::auto());
    let ask = ask(&temp, &draft);
    let mut heard = Vec::new();
    let file = matte_clip(
        &readers(),
        &encoders(),
        &mut LeftHalf { wrong_size: false },
        &ask,
        &temp.0,
        &mut |done| {
            heard.push(done);
            true
        },
    )
    .unwrap();
    assert_eq!(heard, vec![0.25, 0.5, 0.75, 1.0]);
    assert!(file.parent().unwrap().ends_with("Resources/video_matte"));
    assert_eq!(
        find_matte(&temp.0, &ask.key(), &ask.range),
        Some((file.clone(), ask.range.clone()))
    );
    for row in read_back(&file, 4) {
        assert_eq!(row.len(), W as usize);
        assert!(row[2] > 230, "{row:?}");
        assert!(row[W as usize - 3] < 25, "{row:?}");
    }
}

/// Keeps a share of each frame's columns that tells which movie frame it
/// was: frame `k` keeps `k` tenths.
struct Numbered;

impl Matter for Numbered {
    fn id(&self) -> &str {
        "numbered"
    }

    fn matte(&mut self, image: &Image<'_>) -> Result<Matte, VisionError> {
        let kept = image.width * frame_of(image.rgb) as u32 / 10;
        let alpha = (0..image.width * image.height)
            .map(|i| if i % image.width < kept { 255 } else { 0 })
            .collect();
        Ok(Matte::new(image.width, image.height, alpha).unwrap())
    }
}

#[test]
fn a_movies_matte_has_a_picture_for_each_of_its_own_frames_at_its_time() {
    // The project runs at 4 a second and the clip starts between the
    // file's frames: the matte still follows the file's 10 a second.
    let (temp, mut draft) = project(&Matting::auto());
    draft.fps = 4.0;
    draft.tracks[0].segments[0].source_range = Some(TimeRange::new(250_000, 400_000));
    let ask = ask(&temp, &draft);
    let file = matte_clip(
        &readers(),
        &encoders(),
        &mut Numbered,
        &ask,
        &temp.0,
        &mut |_| true,
    )
    .unwrap();
    // Frames 2 to 6 show in 0.25 s to 0.65 s: the matte runs from frame 2's
    // start to frame 6's end.
    let held = TimeRange::new(200_000, 500_000);
    assert_eq!(
        find_matte(&temp.0, &ask.key(), &ask.range),
        Some((file.clone(), held))
    );
    let mut media = readers().open(&file).unwrap();
    assert_eq!(media.info().duration, Some(Micros(500_000)));
    for (k, frame) in (2..=6).enumerate() {
        let start = k as i64 * 100_000;
        for at in [start, start + 99_999] {
            let held = media
                .decode_at(Micros(at), &TimeRange::new(0, 500_000))
                .unwrap();
            assert_eq!(held.start, Micros(start), "at {at}");
            let Ok(cutlass_picture::Picture::Cpu(picture)) = decoded_picture(&held.frame) else {
                panic!("not in memory");
            };
            let row: Vec<u8> = picture.rgba()[..W as usize * 4]
                .chunks(4)
                .map(|p| p[0])
                .collect();
            let kept = row.iter().filter(|grey| **grey > 128).count();
            let want = W as usize * frame / 10;
            assert!(
                kept.abs_diff(want) <= 1,
                "frame {frame} at {at}: {kept} kept, {row:?}"
            );
        }
    }
}

/// A matte made at the project's rate is not the one a movie uses now.
#[test]
fn a_movies_matte_is_kept_whatever_the_projects_rate() {
    let (temp, mut draft) = project(&Matting::auto());
    let at_ten = ask(&temp, &draft).key();
    draft.fps = 30.0;
    assert_eq!(ask(&temp, &draft).key(), at_ten);
    assert_eq!(at_ten.rate, 0.0);
}

/// Movies and still pictures.
pub(crate) fn readers_with_stills() -> ReaderFactory {
    let mut readers = readers();
    readers.register_container(
        |header: &[u8]| -> ProbeResult { cutlass_still::StillProbe.probe(header) },
        |path: &Path| -> Result<Box<dyn Demux>, OpenError> {
            let file = File::open(path).map_err(|error| OpenError::Source {
                message: error.to_string(),
            })?;
            let len = file
                .metadata()
                .map_err(|error| OpenError::Source {
                    message: error.to_string(),
                })?
                .len();
            Ok(Box::new(cutlass_still::StillDemux::open(
                cutlass_container::Input::random(file, len, cutlass_still::still_limits()),
            )?))
        },
    );
    cutlass_png::register_decoders(readers.decoders_mut());
    readers
}

#[test]
fn a_photos_matte_is_one_grey_picture_found_however_the_clip_is_trimmed() {
    let (temp, mut draft) = project(&Matting::auto());
    let (w, h) = (W as usize, H as usize);
    let rgb: Vec<u8> = (0..w * h).flat_map(|_| [90, 120, 150]).collect();
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(&rgb, W, H, ExtendedColorType::Rgb8)
        .unwrap();
    fs::write(temp.0.join("photo.png"), png).unwrap();
    let video = &mut draft.materials.videos[0];
    video.kind = "photo".into();
    video.path = "photo.png".into();
    video.duration = Micros(10_800_000_000);
    let ask = ask(&temp, &draft);
    assert!(ask.still);
    // A link left where the picture is written aside is not followed.
    let mine = temp.0.join("mine");
    fs::write(&mine, b"mine").unwrap();
    #[cfg(unix)]
    {
        let kept = matte_file(&temp.0, &ask.key(), &ask.range).unwrap();
        std::os::unix::fs::symlink(&mine, kept.with_extension("part")).unwrap();
    }
    let mut heard = Vec::new();
    let file = matte_clip(
        &readers_with_stills(),
        &encoders(),
        &mut LeftHalf { wrong_size: false },
        &ask,
        &temp.0,
        &mut |done| {
            heard.push(done);
            true
        },
    )
    .unwrap();
    assert_eq!(heard, vec![1.0], "one picture");
    // The one question comes before the picture is there: a shell that
    // waits on it, or answers no, has no matte of this job's in the
    // project.
    let other = temp.0.join("other");
    fs::create_dir_all(&other).unwrap();
    fs::copy(temp.0.join("photo.png"), other.join("photo.png")).unwrap();
    let mut found = Vec::new();
    let refused = matte_clip(
        &readers_with_stills(),
        &encoders(),
        &mut LeftHalf { wrong_size: false },
        &ask,
        &other,
        &mut |_| {
            found.push(find_matte(&other, &ask.key(), &ask.range).is_some());
            false
        },
    );
    assert_eq!(refused, Err(EnhanceJobError::Stopped));
    assert_eq!(found, [false], "asked once, with no matte there yet");
    assert_eq!(find_matte(&other, &ask.key(), &ask.range), None);
    let left = fs::read_dir(other.join("Resources/video_matte")).map_or(0, Iterator::count);
    assert_eq!(left, 0, "nothing is left of a refused matte");
    assert_eq!(
        find_matte(&temp.0, &ask.key(), &ask.range).map(|(path, _)| path),
        Some(file.clone())
    );
    let mut media = readers_with_stills().open(&file).unwrap();
    let held = media.decode_at(Micros(0), &ask.range).unwrap();
    let Ok(cutlass_picture::Picture::Cpu(picture)) = decoded_picture(&held.frame) else {
        panic!("not in memory");
    };
    assert_eq!((picture.width(), picture.height()), (W, H));
    let row: Vec<u8> = picture.rgba()[..w * 4].chunks(4).map(|p| p[0]).collect();
    assert_eq!(row[2], 255, "{row:?}");
    assert_eq!(row[w - 3], 0, "{row:?}");
    assert_eq!(fs::read(&mine).unwrap(), b"mine");
    let leftovers: Vec<_> = fs::read_dir(file.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name())
        .collect();
    assert_eq!(leftovers.len(), 1, "{leftovers:?}");

    draft.tracks[0].segments[0].source_range = Some(TimeRange::new(5_000_000, 2_000_000));
    assert_eq!(
        cutlass_eval::matte_ask(&draft, Some(&temp.0), &"v".into())
            .unwrap()
            .key(),
        ask.key()
    );
}

#[test]
fn a_stopped_or_failed_job_leaves_no_matte() {
    let (temp, draft) = project(&Matting::auto());
    let ask = ask(&temp, &draft);
    let stopped = matte_clip(
        &readers(),
        &encoders(),
        &mut LeftHalf { wrong_size: false },
        &ask,
        &temp.0,
        &mut |done| done < 0.5,
    );
    assert_eq!(stopped, Err(EnhanceJobError::Stopped));
    let wrong = matte_clip(
        &readers(),
        &encoders(),
        &mut LeftHalf { wrong_size: true },
        &ask,
        &temp.0,
        &mut |_| true,
    );
    assert!(
        matches!(wrong, Err(EnhanceJobError::Vision(_))),
        "{wrong:?}"
    );
    let no_encoder = matte_clip(
        &readers(),
        &cutlass_encode::EncodeFactory::new(),
        &mut LeftHalf { wrong_size: false },
        &ask,
        &temp.0,
        &mut |_| true,
    );
    assert!(matches!(no_encoder, Err(EnhanceJobError::Movie(_))));
    assert_eq!(find_matte(&temp.0, &ask.key(), &ask.range), None);
    let folder = temp.0.join("Resources/video_matte");
    assert_eq!(fs::read_dir(folder).unwrap().count(), 0);
}

fn picked(frames: &[(i64, f64)]) -> Matting {
    Matting {
        mode: MattingMode::Custom,
        picks: frames
            .iter()
            .map(|(at, x)| Pick {
                frame: Micros(*at),
                clicks: vec![PickClick {
                    x: *x,
                    y: 0.5,
                    keep: true,
                }],
                brushes: Vec::new(),
            })
            .collect(),
        ..Matting::auto()
    }
}

#[test]
fn custom_removal_follows_back_from_the_first_pick_then_forward_correcting_on_each() {
    // Picks on movie frames 3 and 5: the stretch's frames 1 and 3.
    let matting = picked(&[(300_000, 0.25), (500_000, 0.75)]);
    let (temp, draft) = project(&matting);
    let ask = ask(&temp, &draft);
    let mut follower = Recorder::default();
    let mut heard = Vec::new();
    let file = follow_clip(
        &readers(),
        &encoders(),
        &mut follower,
        &ask,
        &temp.0,
        &mut |done| {
            heard.push(done);
            true
        },
    )
    .unwrap();
    assert_eq!(follower.resets, 2);
    let order: Vec<(usize, bool)> = follower
        .steps
        .iter()
        .map(|(k, prompt)| (*k, prompt.is_some()))
        .collect();
    assert_eq!(
        order,
        vec![
            // Back from the first pick.
            (3, true),
            (2, false),
            // Forward from it, corrected on the second.
            (3, true),
            (4, false),
            (5, true),
        ]
    );
    // The clicks are in the frame's own pixels.
    let first = follower.steps[0].1.as_ref().unwrap();
    assert_eq!((first.clicks[0].x, first.clicks[0].y), (8.0, 12.0));
    // Every frame counted once; the share rises to the whole.
    assert_eq!(heard.len(), 5);
    assert_eq!(heard.last(), Some(&1.0));
    assert!(heard.windows(2).all(|pair| pair[0] < pair[1]));
    // Frame 2 came from the backward run: 2 tenths kept, and so on.
    let rows = read_back(&file, 4);
    let kept = |row: &Vec<u8>| row.iter().filter(|v| **v > 128).count();
    assert_eq!(
        rows.iter().map(kept).collect::<Vec<_>>(),
        vec![6, 9, 12, 16]
    );
    assert_eq!(
        find_matte(&temp.0, &ask.key(), &ask.range),
        Some((file, ask.range.clone()))
    );
}

#[test]
fn plain_brush_strokes_paint_the_picked_frame_exactly_and_are_carried_on() {
    let matting = Matting {
        mode: MattingMode::Custom,
        picks: vec![Pick {
            frame: Micros(200_000),
            clicks: Vec::new(),
            brushes: vec![Brush {
                points: vec![[0.0, 0.5], [1.0, 0.5]],
                radius: 0.5,
                keep: true,
                smart: false,
            }],
        }],
        ..Matting::auto()
    };
    let (temp, draft) = project(&matting);
    let ask = ask(&temp, &draft);
    let mut follower = Recorder::default();
    let file = follow_clip(
        &readers(),
        &encoders(),
        &mut follower,
        &ask,
        &temp.0,
        &mut |_| true,
    )
    .unwrap();
    // No clicks: the painted matte is the prompt itself, once a run.
    let painted = follower.steps[0].1.as_ref().unwrap();
    assert!(painted.clicks.is_empty());
    assert!(
        painted
            .mask
            .as_ref()
            .unwrap()
            .alpha
            .iter()
            .all(|a| *a == 255)
    );
    let rows = read_back(&file, 1);
    assert!(rows[0].iter().all(|v| *v > 230), "{:?}", rows[0]);
}

#[test]
fn custom_removal_with_no_pick_is_refused() {
    let unpicked = Matting {
        mode: MattingMode::Custom,
        ..Matting::auto()
    };
    let (temp, draft) = project(&picked(&[(200_000, 0.5)]));
    let mut ask = ask(&temp, &draft);
    ask.matting = unpicked;
    let refused = follow_clip(
        &readers(),
        &encoders(),
        &mut Recorder::default(),
        &ask,
        &temp.0,
        &mut |_| true,
    );
    assert!(matches!(refused, Err(EnhanceJobError::Clip(_))));
}

#[test]
fn a_smart_brush_becomes_clicks_along_its_path() {
    let prompt = PickPrompt {
        pick: Pick {
            frame: Micros(0),
            clicks: vec![PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            }],
            brushes: vec![Brush {
                points: (0..=10).map(|i| [f64::from(i) / 10.0, 0.5]).collect(),
                radius: 0.05,
                keep: false,
                smart: true,
            }],
        },
    };
    // 100 by 100: a click every 10 pixels of path, from the first point.
    let clicks = prompt.clicks(100, 100);
    assert_eq!(
        clicks[0],
        Click {
            x: 50.0,
            y: 50.0,
            keep: true
        }
    );
    let smart: Vec<f32> = clicks[1..].iter().map(|c| c.x).collect();
    assert_eq!(
        smart,
        vec![
            0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0
        ]
    );
    assert!(clicks[1..].iter().all(|c| !c.keep));
    assert!(prompt.painted().is_empty());
}

#[test]
fn painting_keeps_and_erases_round_strokes() {
    let mut matte = Matte::new(10, 10, vec![0; 100]).unwrap();
    let keep = Brush {
        points: vec![[0.5, 0.5]],
        radius: 0.2,
        keep: true,
        smart: false,
    };
    let erase = Brush {
        points: vec![[0.5, 0.5]],
        radius: 0.1,
        keep: false,
        smart: false,
    };
    paint(&mut matte, &[&keep, &erase]);
    let at = |x: usize, y: usize| matte.alpha[y * 10 + x];
    assert_eq!(at(5, 5), 0, "erased in the middle");
    assert_eq!(at(6, 4), 255, "kept around it");
    assert_eq!(at(0, 0), 0, "outside the stroke");
}

#[test]
fn easing_settles_small_changes_and_follows_big_ones() {
    let last = [100, 100, 0];
    let mut now = [110, 200, 40];
    ease(&last, &mut now);
    assert_eq!(now, [105, 200, 20]);
}

#[test]
fn a_matte_video_is_at_most_1080_on_its_short_side_and_even() {
    assert_eq!(matte_size(1920, 1080), (1920, 1080));
    assert_eq!(matte_size(3840, 2160), (1920, 1080));
    assert_eq!(matte_size(2160, 3840), (1080, 1920));
    assert_eq!(matte_size(33, 25), (32, 24));
    assert_eq!(matte_size(1, 1), (2, 2));
}

#[test]
fn packed_mattes_unpack_to_the_same_bytes() {
    for alpha in [vec![], vec![0; 1000], vec![0, 0, 255, 255, 128, 0], vec![7]] {
        let packed = Packed::pack(&alpha);
        assert_eq!(packed.unpack(), alpha);
    }
    assert_eq!(Packed::pack(&[0; 1000]).0.len(), 1);
}

#[test]
fn picks_land_on_the_frame_showing_then_and_two_on_one_keep_the_later() {
    let (temp, draft) = project(&picked(&[(200_000, 0.1), (240_000, 0.2), (900_000, 0.3)]));
    let ask = ask(&temp, &draft);
    let times = [200_000, 300_000, 400_000, 500_000].map(Micros);
    assert_eq!(ask.range.start, times[0]);
    let frames = picked_frames(&ask.matting.picks, &times);
    let at: Vec<usize> = frames.iter().map(|(k, _)| *k).collect();
    assert_eq!(at, vec![0, 3]);
    let kept = &frames[0].1.pick.clicks[0];
    assert!((kept.x - 0.2).abs() < 1e-9);
}

/// BiRefNet_lite on a second of a real clip: three children in a busy room.
/// Slow, so run by hand with `--ignored`; set `CUTLASS_MATTE_OUT` to a
/// folder to keep the matte video and look at it.
#[test]
#[ignore = "reads a real clip and runs the real model"]
fn birefnet_mattes_a_real_clip() {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let clip = local.join("7150172-hd_720_1280_50fps.mp4");
    let weights = local.join("models/matting");
    if !clip.is_file() || !weights.join(crate::MATTING_WEIGHTS).is_file() {
        return;
    }
    let temp = Temp::new();
    fs::copy(&clip, temp.0.join("party.mp4")).unwrap();
    let mut draft = Draft::empty("D");
    draft.fps = 25.0;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        path: "party.mp4".into(),
        width: 720,
        height: 1280,
        duration: Micros(7_820_000),
        ..MaterialVideo::default()
    });
    draft.materials.common_mask.push(RawMaterial {
        id: "r".into(),
        kind: MATTING.into(),
        fields: Matting::auto().to_fields(),
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(2_000_000, 1_000_000));
    segment.extra_material_refs.push("r".into());
    draft.tracks[0].segments.push(segment);
    let ask = cutlass_eval::matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let compute = if crate::gpu_available() {
        crate::Compute::Gpu
    } else {
        crate::Compute::Cpu
    };
    let mut model = crate::Matting::load(&weights, compute).unwrap();
    assert_eq!(model.id(), ask.model());
    let start = std::time::Instant::now();
    let file = matte_clip(
        &readers(),
        &encoders(),
        &mut model,
        &ask,
        &temp.0,
        &mut |_| true,
    )
    .unwrap();
    let took = start.elapsed();
    // Every tenth of a second's first row.
    let frames = read_back(&file, 10);
    // The children fill the middle and lower frame; the wall above them
    // does not.
    let kept = |row: &[u8]| row.iter().filter(|g| **g > 128).count();
    let first = &frames[0];
    assert!(
        kept(first) < first.len() / 4,
        "the wall's top row is dropped"
    );
    eprintln!(
        "25 frames in {took:.2?} on {compute:?}, {:.0} ms a frame",
        took.as_secs_f64() * 40.0
    );
    if let Some(out) = std::env::var_os("CUTLASS_MATTE_OUT") {
        fs::copy(&file, Path::new(&out).join("party-matte.mp4")).unwrap();
    }
}

/// Answers every step with the same soft greys, as SAM 2 does where it is
/// unsure.
struct Hazy;

impl Follower for Hazy {
    fn id(&self) -> &str {
        "hazy"
    }

    fn reset(&mut self) {}

    fn step(&mut self, image: &Image<'_>, _: Option<&Prompt>) -> Result<Matte, VisionError> {
        let alpha = (0..image.width * image.height)
            .map(|i| [90, 127, 128, 170][i as usize % 4])
            .collect();
        Ok(Matte::new(image.width, image.height, alpha).unwrap())
    }
}

#[test]
fn a_followers_unsure_greys_are_cut_at_half() {
    let rgb = vec![50_u8; 8 * 2 * 3];
    let image = Image {
        rgb: &rgb,
        width: 8,
        height: 2,
    };
    let expected: Vec<u8> = (0..16).map(|i| [0, 0, 255, 255][i % 4]).collect();
    let followed = prompted_step(&mut Hazy, &image, None, 0).unwrap();
    assert_eq!(followed.alpha, expected);
    let mut matte = Matte::new(4, 1, vec![0, 127, 128, 255]).unwrap();
    harden(&mut matte);
    assert_eq!(matte.alpha, vec![0, 0, 255, 255]);
}

/// The follower through two seconds of a real clip, as a phone's Custom
/// removal runs it: how long the whole job takes a frame, and how much of
/// that is reading the frames. `CUTLASS_FOLLOW_AT` sets the follower's
/// `side/recent` (`1024/6` if unset), and `CUTLASS_FOLLOW_HALF=1` runs it
/// in 16-bit floats; it says how long each tenth took, to show a run
/// slowing as it goes.
#[test]
#[ignore = "reads a real clip and runs the real model"]
fn the_follower_follows_a_real_clip() {
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let clip = local.join("7150172-hd_720_1280_50fps.mp4");
    let weights = local.join("models/follow");
    if !clip.is_file() || !weights.join(crate::FOLLOW_WEIGHTS).is_file() {
        return;
    }
    let (side, recent) = std::env::var("CUTLASS_FOLLOW_AT")
        .ok()
        .and_then(|at| {
            let (side, recent) = at.split_once('/')?;
            Some((side.parse().ok()?, recent.parse().ok()?))
        })
        .unwrap_or((1024, 6));
    let temp = Temp::new();
    fs::copy(&clip, temp.0.join("party.mp4")).unwrap();
    let mut draft = Draft::empty("D");
    draft.fps = 30.0;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        path: "party.mp4".into(),
        width: 720,
        height: 1280,
        duration: Micros(7_820_000),
        ..MaterialVideo::default()
    });
    let matting = Matting {
        mode: MattingMode::Custom,
        picks: vec![Pick {
            frame: Micros(1_000_000),
            clicks: vec![PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        ..Matting::auto()
    };
    draft.materials.common_mask.push(RawMaterial {
        id: "r".into(),
        kind: MATTING.into(),
        fields: matting.to_fields(),
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 2_000_000));
    segment.source_range = Some(TimeRange::new(0, 2_000_000));
    segment.extra_material_refs.push("r".into());
    draft.tracks[0].segments.push(segment);
    let ask = cutlass_eval::matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let started = std::time::Instant::now();
    let (mut frames, _) = open_frames(&readers(), &ask).unwrap();
    let count = frames.len();
    for k in 0..count {
        read_rgb(&mut frames, k).unwrap();
    }
    let reading = started.elapsed();
    let half = std::env::var("CUTLASS_FOLLOW_HALF").is_ok_and(|on| on == "1");
    let mut follower =
        crate::FollowModel::load_sized(&weights, crate::Compute::Gpu, side, recent, half).unwrap();
    let started = std::time::Instant::now();
    let mut tenths = Vec::new();
    follow_clip(
        &readers(),
        &encoders(),
        &mut follower,
        &ask,
        &temp.0,
        &mut |done| {
            if done * 10.0 >= (tenths.len() + 1) as f32 {
                tenths.push(started.elapsed().as_millis());
            }
            true
        },
    )
    .unwrap();
    eprintln!("tenths done at {tenths:?} ms");
    let took = started.elapsed();
    eprintln!(
        "follow {side}/{recent}: {count} frames in {took:.2?}, {:.0} ms a frame; opening and \
         reading them alone {reading:.2?}",
        took.as_secs_f64() * 1e3 / count as f64
    );
}

/// Remove BG's router on real clips with the real models: people against a
/// green screen go to the person finder; a street, a snowy tram line, and
/// people with what they hold or stand on, to BiRefNet.
/// Slow, so run by hand with `--ignored`; it says how long each took.
#[test]
#[ignore = "reads real clips and runs the real models"]
fn the_router_sends_real_clips_the_right_way() {
    use crate::{HumanSeg, People, ROUTE_SAMPLES, Route, route_clip};
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let subject_dir = local.join("models/matting");
    let people_dir = local.join("models/humanseg");
    if !subject_dir.join(crate::MATTING_WEIGHTS).is_file() || !HumanSeg::present(&people_dir) {
        return;
    }
    let compute = if crate::gpu_available() {
        crate::Compute::Gpu
    } else {
        crate::Compute::Cpu
    };
    let mut people = People::new(HumanSeg::load(&people_dir, compute).unwrap());
    let mut subject = crate::Matting::load(&subject_dir, compute).unwrap();
    // The file, its size, and the route: six seconds from its first.
    // Children in party hats and a man walking off down a pier are
    // people, but the person finder drops the hats (the models agree on
    // 0.85 to 0.90 of the frame) and BiRefNet keeps the pier (0.09 once
    // he is small): both go to BiRefNet, so nothing they hold or stand on
    // is cut off.
    let clips = [
        ("7150172-hd_720_1280_50fps.mp4", 720, 1280, Route::Subject),
        ("16929689_1920_1080_30fps.mp4", 1920, 1080, Route::Subject),
        ("6905095-hd_1920_1080_25fps.mp4", 1920, 1080, Route::People),
        ("9489379-uhd_4096_2160_25fps.mp4", 4096, 2160, Route::People),
        ("14703872_3840_2160_60fps.mp4", 3840, 2160, Route::Subject),
        ("15215997_3840_2160_60fps.mp4", 3840, 2160, Route::Subject),
    ];
    let mut wrong = Vec::new();
    for (name, width, height, expected) in clips {
        let clip = local.join(name);
        if !clip.is_file() {
            continue;
        }
        let temp = Temp::new();
        fs::copy(&clip, temp.0.join("clip.mp4")).unwrap();
        let mut draft = Draft::empty("D");
        draft.fps = 25.0;
        draft.materials.videos.push(MaterialVideo {
            id: "m".into(),
            kind: "video".into(),
            path: "clip.mp4".into(),
            width,
            height,
            duration: Micros(7_000_000),
            ..MaterialVideo::default()
        });
        draft.materials.common_mask.push(RawMaterial {
            id: "r".into(),
            kind: MATTING.into(),
            fields: Matting::auto().to_fields(),
        });
        let mut segment = Segment::new("v", "m", TimeRange::new(0, 6_000_000));
        segment.source_range = Some(TimeRange::new(0, 6_000_000));
        segment.extra_material_refs.push("r".into());
        draft.tracks[0].segments.push(segment);
        let ask = cutlass_eval::matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
        let start = std::time::Instant::now();
        let route = route_clip(
            &readers(),
            &mut people,
            &mut subject,
            &ask,
            ROUTE_SAMPLES,
            &mut |_| true,
        )
        .unwrap();
        eprintln!("{name}: {route:?} in {:.2?}", start.elapsed());
        if route != expected {
            wrong.push(name);
        }
    }
    assert!(wrong.is_empty(), "routed the wrong way: {wrong:?}");
}
