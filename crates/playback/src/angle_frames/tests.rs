use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cutlass_codec::access::{BitDepth, ColorType, StillImage};
use cutlass_codec::{CodecId, FrameSize, Packet, StreamCodec, StreamParams, Timescale, Timestamp};
use cutlass_container::{Demux, Mux, NewStream, OpenError, TrackDuration};
use cutlass_editor::{AngleWall, angle_wall};
use cutlass_encode::{CodecParams, Encoder, PictureInput};
use cutlass_eval::{NoFonts, OpenClips, Snapshot};
use cutlass_model::{Angle, MaterialDraft, MaterialVideo, Multicam, TimeRange, Track};
use cutlass_renderer_software::SoftwareDevice;

use super::*;

const S: i64 = 1_000_000;
const WIDTH: u32 = 64;
const HEIGHT: u32 = 36;
const FPS: i64 = 25;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-angle-frames-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Four seconds of one flat picture that gets redder by the frame, with a
/// green that says which camera it is.
fn film(path: &Path, camera: u8) {
    let mut mux = cutlass_avi::AviMux::new(std::io::Cursor::new(Vec::new()));
    let scale = Timescale::new(u32::try_from(FPS).unwrap());
    let track = mux
        .add_stream(NewStream {
            params: StreamParams::video(
                StreamCodec::Known(CodecId::Mjpeg),
                FrameSize::try_new(WIDTH, HEIGHT).unwrap(),
                Vec::new(),
            ),
            timescale: scale,
            language: None,
        })
        .unwrap();
    for n in 0..4 * FPS {
        let red = u16::try_from(20 + n * 2).unwrap();
        let samples = [red, 40 + u16::from(camera) * 40, 200].repeat((WIDTH * HEIGHT) as usize);
        let image =
            StillImage::from_samples(WIDTH, HEIGHT, ColorType::Rgb, BitDepth::Eight, samples);
        let mut encoder = cutlass_jpeg::JpegEncoder::open(&CodecParams {
            extra: vec![95],
            ..CodecParams::video(CodecId::Jpeg, WIDTH, HEIGHT)
        })
        .unwrap();
        let bytes = encoder
            .push_picture(&PictureInput { image })
            .unwrap()
            .remove(0)
            .data;
        let time = Timestamp::try_new(Some(n), Some(n), Some(1)).unwrap();
        mux.write_packet(&Packet::try_new(0, bytes, time, scale, true).unwrap())
            .unwrap();
    }
    mux.finish(&[TrackDuration {
        track,
        timescale: scale,
        ticks: 4 * FPS,
    }])
    .unwrap();
    std::fs::write(path, mux.into_writer().unwrap().into_inner()).unwrap();
}

fn open_avi(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = std::fs::File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file.metadata().map_or(0, |data| data.len());
    Ok(Box::new(cutlass_avi::AviDemux::open(file, length)?))
}

fn readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_avi::probe, open_avi);
    cutlass_mjpeg::register_decoders(readers.decoders_mut());
    readers
}

/// `count` cameras of 4 s, each its own file.
fn cameras(temp: &Temp, count: u8) -> MaterialDraft {
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = 640;
    inside.canvas_config.height = 360;
    inside.tracks.clear();
    let mut multicam = Multicam::default();
    for camera in 0..count {
        let path = temp.0.join(format!("{camera}.avi"));
        film(&path, camera);
        let mut video = MaterialVideo::new(format!("file-{camera}"));
        video.kind = "video".to_owned();
        video.path = path.display().to_string();
        video.duration = Micros(4 * S);
        video.width = 64;
        video.height = 36;
        inside.materials.videos.push(video);
        let mut row = Track::main(format!("row-{camera}"));
        let mut clip = Segment::new(
            format!("clip-{camera}"),
            format!("file-{camera}"),
            TimeRange::new(0, 4 * S),
        );
        clip.source_range = Some(TimeRange::new(0, 4 * S));
        row.segments.push(clip);
        inside.tracks.push(row);
        multicam.angles.push(Angle {
            id: format!("angle-{camera}"),
            track: format!("row-{camera}").as_str().into(),
            ..Angle::default()
        });
    }
    inside.duration = Micros(4 * S);
    let mut material = MaterialDraft::compound("cams".into(), "Interview", inside);
    material.multicam = Some(multicam);
    material
}

struct Picture {
    width: usize,
    rgba: Vec<u8>,
}

impl Picture {
    fn at(&self, x: usize, y: usize) -> [u8; 4] {
        let start = (y * self.width + x) * 4;
        self.rgba[start..start + 4].try_into().unwrap()
    }
}

fn drawn(draft: &Draft, time: Micros) -> Picture {
    let frame = cutlass_eval::frame(
        &Snapshot::new(draft),
        time,
        &mut SoftwareDevice::new(),
        &readers(),
        &mut OpenClips::new(),
        0,
    )
    .expect("frame");
    Picture {
        width: usize::try_from(draft.canvas_config.width).unwrap(),
        rgba: frame.rgba,
    }
}

/// The colour in the middle of cell `place`.
fn middle(wall: &AngleWall, picture: &Picture, place: usize) -> [u8; 4] {
    let (x, y) = corner(wall, picture, place, 0.5, 0.5);
    picture.at(x, y)
}

/// The point `x` and `y` of the way across cell `place`.
fn corner(wall: &AngleWall, picture: &Picture, place: usize, x: f64, y: f64) -> (usize, usize) {
    let height = picture.rgba.len() / 4 / picture.width;
    let (w, h) = (
        picture.width as f64 / wall.columns as f64,
        height as f64 / wall.rows as f64,
    );
    (
        ((place % wall.columns) as f64 * w + x * w) as usize,
        ((place / wall.columns) as f64 * h + y * h) as usize,
    )
}

fn alike(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(&b).all(|(a, b)| a.abs_diff(*b) <= 3)
}

/// The colour of camera `camera` at frame `n`.
fn colour(camera: u8, n: u8) -> [u8; 4] {
    [20 + n * 2, 40 + camera * 40, 200, 255]
}

#[test]
fn every_camera_is_drawn_in_its_own_cell_at_the_same_moment() {
    let temp = Temp::new();
    let mut material = cameras(&temp, 5);
    let inner = material.draft.as_deref_mut().unwrap();
    // The third camera is turned on its side, the fourth much enlarged and
    // the fifth stopped for a second.
    inner.tracks[2].segments[0].clip.rotation = 90.0;
    inner.tracks[3].segments[0].uniform_scale.value = 6.0;
    inner.tracks[4].segments[0].target = TimeRange::new(2 * S, 2 * S);
    inner.tracks[4].segments[0].source_range = Some(TimeRange::new(2 * S, 2 * S));
    let wall = angle_wall(&material, 0).unwrap();

    let early = drawn(&wall.draft, Micros(S));
    for place in 0..4_u8 {
        let seen = middle(&wall, &early, place.into());
        assert!(alike(seen, colour(place, 25)), "{place} {seen:?}");
    }
    // Turned, it is a third as wide as the cell, with nothing beside it.
    let (x, y) = corner(&wall, &early, 2, 0.1, 0.5);
    assert_eq!(early.at(x, y)[..3], [0, 0, 0], "beside the turned one");
    let (x, y) = corner(&wall, &early, 2, 0.5, 0.05);
    assert!(alike(early.at(x, y), colour(2, 25)), "up to its top");
    // The enlarged one stays in its cell.
    let (x, y) = corner(&wall, &early, 1, 0.02, 0.98);
    assert!(alike(early.at(x, y), colour(1, 25)), "above the big one");
    assert_eq!(middle(&wall, &early, 4)[..3], [0, 0, 0], "not running yet");

    let late = drawn(&wall.draft, Micros(3 * S));
    for place in 0..5_u8 {
        let seen = middle(&wall, &late, place.into());
        assert!(alike(seen, colour(place, 75)), "{place} {seen:?}");
    }
}

#[test]
fn the_wall_shows_the_moment_the_program_plays_fast_or_backwards() {
    let temp = Temp::new();
    let material = cameras(&temp, 2);
    let wall = angle_wall(&material, 0).unwrap();
    for (speed, backwards, time, frame) in [
        (1.0, false, 1_500_000, 25),
        (2.0, false, 1_500_000, 50),
        (0.5, false, 1_500_000, 12),
        (1.0, true, 1_500_000, 74),
        (2.0, true, 1_500_000, 49),
    ] {
        let mut draft = Draft::empty("outer");
        draft.canvas_config.width = 640;
        draft.canvas_config.height = 360;
        draft.materials.drafts.push(material.clone());
        #[allow(clippy::cast_possible_truncation)]
        let length = (4e6 / speed) as i64;
        let mut cut = Segment::new("cut", "cams", TimeRange::new(S / 2, length));
        cut.source_range = Some(TimeRange::new(0, 4 * S));
        cut.speed = speed;
        cut.reverse = backwards;
        cut.angle = Some("angle-1".to_owned());
        draft.duration = Micros(S / 2 + length);
        draft.tracks[0].segments.push(cut);

        let cut = &draft.tracks[0].segments[0];
        let (inside, reversed) = inside_at(&draft, cut, Micros(time)).unwrap();
        assert_eq!(reversed, backwards);
        let program = drawn(&draft, Micros(time)).at(320, 180);
        let cell = middle(&wall, &drawn(&wall.draft, inside), 1);
        assert!(
            alike(program, colour(1, frame)) && alike(cell, program),
            "speed {speed} backwards {backwards}: {program:?} {cell:?}"
        );
        assert_eq!(inside_at(&draft, cut, Micros(S / 2 - 1)), None);
    }
}

fn scene(material: &MaterialDraft) -> Arc<WallScene> {
    let wall = angle_wall(material, 0).unwrap();
    Arc::new(WallScene {
        angles: wall.cells.iter().map(|cell| cell.angle.clone()).collect(),
        draft: wall.draft,
        root: None,
        readers: readers(),
        files: 0,
        fonts: Arc::new(NoFonts),
    })
}

fn ask(scene: &Arc<WallScene>, time: i64) -> WallAsk {
    WallAsk {
        scene: Arc::clone(scene),
        time: Micros(time),
        horizon: Micros(S),
    }
}

fn next(frames: &AngleFrames) -> WallPicture {
    let end = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(picture) = frames.take() {
            return picture;
        }
        assert!(frames.is_busy(), "nothing is coming");
        assert!(Instant::now() < end, "no picture");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// What a cache of its own draws of the wall at `time`.
fn expected(scene: &WallScene, time: Micros) -> FrameLayers {
    FrameCache::new()
        .layers(
            &Session::open(scene.draft.clone()),
            &mut SoftwareDevice::new(),
            time,
            &scene.readers,
            None,
            &NoFonts,
        )
        .unwrap()
}

#[test]
fn the_thread_draws_the_newest_time_and_follows_a_new_scene() {
    let temp = Temp::new();
    let material = cameras(&temp, 3);
    let first = scene(&material);
    let frames = AngleFrames::start(SoftwareDevice::new()).unwrap();
    assert!(!frames.is_busy() && frames.take().is_none());

    for n in 0..50 {
        frames.ask(ask(&first, n * 40_000));
    }
    let mut made = 0;
    let last = loop {
        let picture = next(&frames);
        made += 1;
        if !frames.is_busy() {
            break picture;
        }
    };
    assert!(made < 50, "{made} pictures of 50 times asked for at once");
    assert_eq!(last.time, Micros(49 * 40_000));
    let layers = last.layers.unwrap();
    assert!(!layers.layers.is_empty());
    assert!(layers == expected(&first, last.time));

    // The first camera's clip is gone: the same thread, another wall.
    let mut fewer = material.clone();
    fewer.multicam.as_mut().unwrap().angles.remove(0);
    let second = scene(&fewer);
    frames.ask(ask(&second, S));
    let picture = next(&frames);
    assert!(Arc::ptr_eq(&picture.scene, &second));
    assert!(picture.layers.unwrap() == expected(&second, Micros(S)));
}

#[test]
fn a_camera_whose_file_is_lost_or_broken_leaves_the_others() {
    let temp = Temp::new();
    let material = cameras(&temp, 4);
    std::fs::remove_file(temp.0.join("0.avi")).unwrap();
    std::fs::write(temp.0.join("1.avi"), b"RIFF not a movie").unwrap();
    let whole = std::fs::read(temp.0.join("2.avi")).unwrap();
    std::fs::write(temp.0.join("2.avi"), &whole[..whole.len() / 2]).unwrap();
    let wall = angle_wall(&material, 0).unwrap();
    let picture = drawn(&wall.draft, Micros(3 * S));
    assert!(alike(middle(&wall, &picture, 3), colour(3, 75)));
    let scene = scene(&material);
    let frames = AngleFrames::start(SoftwareDevice::new()).unwrap();
    frames.ask(ask(&scene, 3 * S));
    assert!(!next(&frames).layers.unwrap().layers.is_empty());
}

#[test]
fn dropping_it_ends_the_thread() {
    let temp = Temp::new();
    let frames = AngleFrames::start(SoftwareDevice::new()).unwrap();
    frames.ask(ask(&scene(&cameras(&temp, 2)), S));
    let shared = Arc::downgrade(&frames.shared);
    drop(frames);
    let end = Instant::now() + Duration::from_secs(60);
    while shared.strong_count() > 0 {
        assert!(Instant::now() < end, "the thread is still there");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Paint `from` to `to` 60 times a second, every one of them `late` or not,
/// and count the pictures of the wall.
fn play(pace: &mut WallPace, from: i64, to: i64, late: bool) -> i64 {
    let mut asked = 0;
    let mut now = from;
    while now < to {
        pace.preview_painted(Micros(now), late);
        asked += i64::from(pace.due(Micros(now)));
        now += S / 60;
    }
    asked
}

#[test]
fn the_pace_falls_while_the_preview_is_late_and_comes_back() {
    let mut pace = WallPace::default();
    assert!((29..=31).contains(&play(&mut pace, 0, S, false)));
    // One late picture, now and then, is not the wall's doing.
    for second in [1, 3] {
        play(&mut pace, second * S, second * S + 1, true);
        play(&mut pace, second * S + S / 60, (second + 2) * S, false);
    }
    assert_eq!(pace.rate(), 30);

    play(&mut pace, 5 * S, 5 * S + 100_000, true);
    assert_eq!(pace.rate(), 15);
    assert_eq!(pace.rate(), 15, "a moment to help");
    play(&mut pace, 5 * S + 100_000, 7 * S, true);
    assert_eq!(pace.rate(), 8);
    let asked = play(&mut pace, 7 * S, 8 * S, true);
    assert!((7..=9).contains(&asked), "{asked}, never none");

    play(&mut pace, 8 * S, 10 * S, false);
    assert_eq!(pace.rate(), 8, "not calm for long enough");
    play(&mut pace, 10 * S, 11 * S + S / 2, false);
    assert_eq!(pace.rate(), 15);
    play(&mut pace, 11 * S + S / 2, 15 * S, false);
    assert_eq!(pace.rate(), 30);
}

#[test]
fn a_rate_that_was_too_much_is_tried_again_later_each_time() {
    let mut pace = WallPace::default();
    let mut now = 0;
    let mut waits = Vec::new();
    for _ in 0..6 {
        // It is late whenever the wall asks for 30.
        while pace.rate() == 30 {
            pace.preview_painted(Micros(now), true);
            now += S / 60;
        }
        let fell = now;
        while pace.rate() < 30 {
            pace.preview_painted(Micros(now), false);
            now += S / 60;
        }
        waits.push((now - fell) / S);
    }
    assert_eq!(waits, [3, 6, 12, 24, 24, 24]);
    // Calm at the full rate, it forgets.
    play(&mut pace, now, now + 25 * S, false);
    now += 25 * S;
    play(&mut pace, now, now + 100_000, true);
    assert_eq!(pace.rate(), 15);
    play(&mut pace, now + 100_000, now + 3 * S + 300_000, false);
    assert_eq!(pace.rate(), 30);
}

#[test]
fn a_clock_that_jumps_neither_stops_nor_floods_it() {
    let mut pace = WallPace::default();
    assert!(pace.due(Micros(0)));
    assert!(!pace.due(Micros(1)));
    assert!(pace.due(Micros(i64::MAX - 1)));
    assert!(!pace.due(Micros(i64::MAX - 1)));
    let mut pace = WallPace::default();
    pace.preview_painted(Micros(i64::MIN), true);
    pace.preview_painted(Micros(i64::MAX), true);
    assert_eq!(pace.rate(), 30);
}
