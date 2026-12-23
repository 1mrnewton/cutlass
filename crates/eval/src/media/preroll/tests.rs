//! What is open when, over cameras whose every picture tells its own time.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use cutlass_codec::{
    CodecId, ContainerId, FrameSize, Packet as FilePacket, StreamCodec, StreamParams, Timescale,
    Timestamp,
};
use cutlass_container::{
    Demux, Gap, Landing, OpenError, ProbeResult, ReadError, SeekLanding, SeekTo, Stream, TrackId,
    Trim,
};
use cutlass_decode::{
    CodecError, CodecParams, ColorPrimaries, Decoder, Output, Packet, PictureInfo, PictureOutput,
    PixelFormat, Transfer,
};
use cutlass_engine::ReaderFactory;
use cutlass_model::{
    Angle, Draft, MaterialDraft, MaterialTransition, MaterialVideo, Micros, Multicam, Segment,
    SegmentId, TimeRange, Track,
};
use cutlass_renderer_software::SoftwareDevice;

use super::{NestKey, OpenClips};
use crate::frame::{Snapshot, frame, layers_in};

const SECOND: i64 = 1_000_000;
/// One picture of a camera: they shoot 10 a second for 10 seconds.
const PICTURE: i64 = 100_000;
const PICTURES: u8 = 100;
/// A camera whose pictures decode only once [`OPEN_GATE`] is set.
const GATED: u8 = 7;
/// A camera whose file is damaged from its third second on.
const DAMAGED: u8 = 6;

static OPEN_GATE: AtomicBool = AtomicBool::new(false);
static FOLDERS: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// The cameras whose files this test opened, in order.
    static OPENS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

struct Camera {
    streams: Vec<Stream>,
    number: u8,
    next: u8,
}

impl Demux for Camera {
    fn family(&self) -> ContainerId {
        ContainerId::Isobmff
    }

    fn streams(&self) -> &[Stream] {
        &self.streams
    }

    fn gaps(&self) -> &[Gap] {
        &[]
    }

    fn read_packet(&mut self) -> Result<Option<FilePacket>, ReadError> {
        if self.next >= PICTURES {
            return Ok(None);
        }
        let at = i64::from(self.next);
        let packet = FilePacket::try_new(
            1,
            vec![self.number, self.next],
            Timestamp::try_new(Some(at), Some(at), Some(1)).expect("time"),
            Timescale::new(10),
            true,
        )
        .expect("packet");
        self.next += 1;
        Ok(Some(packet))
    }

    fn seek(&mut self, to: SeekTo) -> Result<SeekLanding, ReadError> {
        self.next = u8::try_from(to.time.clamp(0, i64::from(PICTURES) - 1)).expect("picture");
        Ok(SeekLanding {
            landing: Landing::Packet {
                ordinal: u32::from(self.next),
                time: i64::from(self.next),
                keyframe: true,
                preroll: 0,
                byte_position: 0,
            },
            index_used: false,
            payload_scans: 0,
            entries_visited: 1,
        })
    }

    fn cancel(&mut self) {}

    fn consumed(&self) -> u64 {
        0
    }

    // Told, so the file is not opened once more to read to its end.
    fn indexed_end(&self, _track: TrackId) -> Option<i64> {
        Some(i64::from(PICTURES))
    }
}

fn probe(header: &[u8]) -> ProbeResult {
    if header.starts_with(b"camera") {
        return ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 6,
        };
    }
    ProbeResult::Refuse { examined: 6 }
}

fn open(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let number = std::fs::read(path).expect("camera")[6];
    OPENS.with_borrow_mut(|opens| opens.push(number));
    Ok(Box::new(Camera {
        streams: vec![Stream::new(
            TrackId::new(1),
            StreamParams::video(
                StreamCodec::Known(CodecId::Jpeg),
                FrameSize::try_new(2, 2).expect("size"),
                Vec::new(),
            ),
            Timescale::new(10),
            None,
            Vec::new(),
            Trim::default(),
        )],
        number,
        next: 0,
    }))
}

/// A grey for the time and a tint for the camera.
struct Pictures;

impl Decoder for Pictures {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        let (number, picture) = (packet.data[0], packet.data[1]);
        while number == GATED && !OPEN_GATE.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if number == DAMAGED && picture >= 20 {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "damaged",
            });
        }
        let mut bytes = vec![60 + picture; 4];
        bytes.extend([100 + number * 8, 156 - number * 8]);
        let info = PictureInfo::new(
            2,
            2,
            PixelFormat::Yuv420p,
            ColorPrimaries::Bt709,
            Transfer::Bt709,
        );
        PictureOutput::cpu(info, bytes, packet.pts, packet.timescale)
            .map(|picture| vec![Output::Picture(picture)])
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}
}

fn open_pictures(_params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(Pictures))
}

/// The cameras' files, removed at the end of the test.
struct Shoot {
    folder: PathBuf,
    media: ReaderFactory,
}

impl Shoot {
    fn new() -> Self {
        let folder = std::env::temp_dir().join(format!(
            "cutlass-cameras-{}-{}",
            std::process::id(),
            FOLDERS.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&folder).expect("folder");
        for number in 0..=GATED {
            let mut bytes = b"camera".to_vec();
            bytes.push(number);
            bytes.resize(16, 0);
            std::fs::write(folder.join(number.to_string()), bytes).expect("file");
        }
        let mut media = ReaderFactory::new();
        media.register_container(probe, open);
        media.decoders_mut().register(CodecId::Jpeg, open_pictures);
        Self { folder, media }
    }

    /// A draft with a row for each of `cameras`, ten seconds long.
    fn rows(&self, id: &str, cameras: &[u8]) -> Draft {
        let mut draft = Draft::empty(id);
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 2;
        draft.duration = Micros(10 * SECOND);
        draft.tracks.clear();
        for number in cameras {
            let mut video = MaterialVideo::new(format!("file-{number}"));
            video.kind = "video".to_owned();
            video.path = self.folder.join(number.to_string()).display().to_string();
            video.duration = Micros(10 * SECOND);
            draft.materials.videos.push(video);
            let mut row = Track::main(format!("row-{number}"));
            row.segments.push(clip(
                &format!("clip-{number}"),
                &format!("file-{number}"),
                (0, 10 * SECOND, 0),
            ));
            draft.tracks.push(row);
        }
        draft
    }

    /// A row of cuts of one multi-camera clip.
    fn multicam(&self, cameras: &[u8], cuts: &[Cut]) -> Draft {
        let mut material =
            MaterialDraft::compound("cams".into(), "Cameras", self.rows("inside", cameras));
        material.multicam = Some(Multicam {
            angles: cameras
                .iter()
                .map(|number| Angle {
                    id: format!("angle-{number}"),
                    track: format!("row-{number}").as_str().into(),
                    ..Angle::default()
                })
                .collect(),
            ..Multicam::default()
        });
        let mut draft = Draft::empty("outer");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 2;
        draft.materials.drafts.push(material);
        for (index, (start, length, from, number)) in cuts.iter().enumerate() {
            let mut cut = clip(&format!("cut-{index}"), "cams", (*start, *length, *from));
            cut.angle = Some(format!("angle-{number}"));
            draft.tracks[0].segments.push(cut);
        }
        draft
    }

    fn frame(&self, clips: &mut OpenClips, draft: &Draft, time: i64, revision: u64) -> Vec<u8> {
        frame(
            &Snapshot::new(draft),
            Micros(time),
            &mut SoftwareDevice::new(),
            &self.media,
            clips,
            revision,
        )
        .expect("frame")
        .rgba
    }

    /// Camera `number`'s own picture at `time`.
    fn shot(&self, number: u8, time: i64) -> Vec<u8> {
        let mut clips = OpenClips::new();
        let shot = self.frame(&mut clips, &self.rows("alone", &[number]), time, 0);
        opened();
        shot
    }

    /// Draw a frame as the preview does, waiting for nothing.
    fn paint(&self, clips: &mut OpenClips, draft: &Draft, time: i64, revision: u64) -> Paint {
        clips.set_patient(false);
        let layers = layers_in(
            &Snapshot::new(draft),
            Micros(time),
            &mut SoftwareDevice::new(),
            &self.media,
            clips,
            revision,
            None,
        )
        .expect("layers");
        Paint {
            stale: clips.take_stale(),
            missing: clips.take_missing(),
            layers,
        }
    }
}

struct Paint {
    layers: crate::FrameLayers,
    stale: bool,
    missing: bool,
}

impl Drop for Shoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

/// Where a cut starts, how long it is, the inside time it starts at, and
/// its camera.
type Cut = (i64, i64, i64, u8);

fn clip(id: &str, material: &str, (start, length, from): (i64, i64, i64)) -> Segment {
    let mut clip = Segment::new(id, material, TimeRange::new(start, length));
    clip.source_range = Some(TimeRange::new(from, length));
    clip
}

fn blend(draft: &mut Draft, place: usize, length: i64) {
    draft.materials.transitions.push(MaterialTransition {
        id: "blend".into(),
        effect_id: "cutlass-dissolve".to_owned(),
        duration: Micros(length),
        is_overlap: true,
        ..MaterialTransition::default()
    });
    draft.tracks[0].segments[place]
        .extra_material_refs
        .push("blend".into());
}

/// The cameras opened since the last call. An open clip reads its file
/// twice, once on its own thread, so each is counted once for the two.
fn opened() -> Vec<u8> {
    let opens = OPENS.take();
    let mut cameras: Vec<u8> = Vec::new();
    for pair in opens.chunks(2) {
        assert_eq!(pair[0], pair[pair.len() - 1], "{opens:?}");
        cameras.push(pair[0]);
    }
    cameras
}

/// Ten seconds cut every half second over four cameras.
fn busy() -> Vec<Cut> {
    (0..20)
        .map(|index| {
            let start = i64::from(index) * SECOND / 2;
            (start, SECOND / 2, start, (index % 4) as u8)
        })
        .collect()
}

#[test]
fn many_cuts_open_each_camera_once_and_draw_the_right_pictures() {
    let shoot = Shoot::new();
    let draft = shoot.multicam(&[0, 1, 2, 3], &busy());
    let mut clips = OpenClips::new();
    let mut all = Vec::new();
    let mut seen = Vec::new();
    for time in (0..10 * SECOND).step_by(PICTURE as usize) {
        clips.preroll(&shoot.media, &draft, 1, Micros(time), Micros(SECOND));
        seen.push(shoot.frame(&mut clips, &draft, time, 1));
        all.extend(opened());
    }
    all.sort_unstable();
    assert_eq!(all, [0, 1, 2, 3], "20 cuts");
    for (index, picture) in seen.iter().enumerate() {
        let time = index as i64 * PICTURE;
        let number = (time / (SECOND / 2) % 4) as u8;
        assert_eq!(*picture, shoot.shot(number, time), "at {time}");
    }
    // A picture tells its time and its camera, or that would prove nothing.
    assert_ne!(shoot.shot(0, 0), shoot.shot(0, PICTURE));
    assert_ne!(shoot.shot(0, 0), shoot.shot(1, 0));
}

#[test]
fn the_same_clip_on_another_row_keeps_its_own_files() {
    let shoot = Shoot::new();
    let mut draft = shoot.multicam(&[0, 1], &[(0, SECOND, 0, 0), (SECOND, SECOND, SECOND, 1)]);
    let mut copy = Track::main("copy");
    let mut cut = clip("copy-0", "cams", (0, 2 * SECOND, 5 * SECOND));
    cut.angle = Some("angle-0".to_owned());
    copy.flag = cutlass_model::TrackFlag::SubVideo;
    copy.segments.push(cut);
    draft.tracks.insert(0, copy);
    let mut clips = OpenClips::new();
    for time in (0..2 * SECOND).step_by(PICTURE as usize) {
        // The copy is on top and five seconds on.
        let drawn = shoot.frame(&mut clips, &draft, time, 1);
        assert_eq!(drawn, {
            let opens = OPENS.take();
            let shot = shoot.shot(0, time + 5 * SECOND);
            OPENS.set(opens);
            shot
        });
    }
    let mut cameras = opened();
    cameras.sort_unstable();
    assert_eq!(cameras, [0, 0, 1]);
}

#[test]
fn the_next_camera_is_open_and_decoded_before_its_cut() {
    let shoot = Shoot::new();
    let draft = shoot.multicam(
        &[0, 1],
        &[(0, 3 * SECOND, 0, 0), (3 * SECOND, SECOND, 3 * SECOND, 1)],
    );
    let mut clips = OpenClips::new();
    let look = |clips: &mut OpenClips, time| {
        clips.preroll(&shoot.media, &draft, 1, Micros(time), Micros(SECOND));
        shoot.frame(clips, &draft, time, 1);
        opened()
    };
    assert_eq!(look(&mut clips, 1_900_000), [0], "too far off");
    assert_eq!(look(&mut clips, 2_000_000), [1], "a second before");
    std::thread::sleep(std::time::Duration::from_millis(200));
    clips.set_holding(true);
    let paint = shoot.paint(&mut clips, &draft, 3 * SECOND, 1);
    assert!(!paint.stale && !paint.missing, "it was waiting");
    assert!(opened().is_empty());
}

#[test]
fn a_look_ahead_leaves_the_camera_on_screen_where_it_is() {
    let shoot = Shoot::new();
    // Camera 0 is on, and comes back within the second.
    let cuts = [
        (0, SECOND, 0, 0),
        (SECOND, SECOND / 2, SECOND, 1),
        (3 * SECOND / 2, SECOND, 3 * SECOND / 2, 0),
    ];
    let draft = shoot.multicam(&[0, 1], &cuts);
    let mut clips = OpenClips::new();
    for time in [700_000, 800_000, 900_000] {
        shoot.frame(&mut clips, &draft, time, 1);
        std::thread::sleep(std::time::Duration::from_millis(100));
        // Were it sent on to 1.5 s its next picture would be gone.
        clips.preroll(&shoot.media, &draft, 1, Micros(time), Micros(SECOND));
        std::thread::sleep(std::time::Duration::from_millis(100));
        let paint = shoot.paint(&mut clips, &draft, time + PICTURE - 1, 1);
        assert!(!paint.stale && !paint.missing, "at {time}");
        clips.set_patient(true);
    }
    opened();
}

#[test]
fn a_transition_and_a_slipped_cut_of_one_camera_draw_the_right_pictures() {
    let shoot = Shoot::new();
    // Two cuts of camera 0 that meet, the second showing two seconds later.
    let mut draft = shoot.multicam(
        &[0, 1],
        &[(0, SECOND, 0, 0), (SECOND, SECOND, 3 * SECOND, 0)],
    );
    let mut clips = OpenClips::new();
    for time in (0..2 * SECOND).step_by(PICTURE as usize) {
        clips.preroll(&shoot.media, &draft, 1, Micros(time), Micros(SECOND));
        let drawn = shoot.frame(&mut clips, &draft, time, 1);
        let opens = OPENS.take();
        let inside = if time < SECOND {
            time
        } else {
            time + 2 * SECOND
        };
        assert_eq!(drawn, shoot.shot(0, inside), "at {time}");
        OPENS.set(opens);
    }
    assert_eq!(opened(), [0, 0], "each cut has its own place in the file");

    // The same with a blend, and between two cameras, against the two shots
    // blended by themselves.
    for cuts in [
        [(0, SECOND, 0, 0), (SECOND, SECOND, 3 * SECOND, 0)],
        [(0, SECOND, 0, 0), (SECOND, SECOND, SECOND, 1)],
    ] {
        draft = shoot.multicam(&[0, 1], &cuts);
        blend(&mut draft, 0, 600_000);
        let mut plain = shoot.rows("plain", &[0, 1]);
        plain.tracks.truncate(1);
        plain.tracks[0].segments = cuts
            .iter()
            .enumerate()
            .map(|(index, (start, length, from, number))| {
                clip(
                    &format!("p-{index}"),
                    &format!("file-{number}"),
                    (*start, *length, *from),
                )
            })
            .collect();
        blend(&mut plain, 0, 600_000);
        let (mut clips, mut alone) = (OpenClips::new(), OpenClips::new());
        for time in (0..2 * SECOND).step_by(PICTURE as usize) {
            clips.preroll(&shoot.media, &draft, 1, Micros(time), Micros(SECOND));
            assert_eq!(
                shoot.frame(&mut clips, &draft, time, 1),
                shoot.frame(&mut alone, &plain, time, 1),
                "at {time}"
            );
        }
        opened();
    }
}

#[test]
fn a_plain_compounds_clips_open_ahead_at_the_times_it_will_play() {
    let shoot = Shoot::new();
    for reverse in [false, true] {
        let mut inside = shoot.rows("inside", &[0, 1, 2]);
        // Camera 0, then 1, on one row; camera 2 on a hidden one.
        let mut second = inside.tracks[1].segments[0].clone();
        inside.tracks[0].segments[0].target = TimeRange::new(0, 5 * SECOND);
        inside.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 5 * SECOND));
        second.target = TimeRange::new(5 * SECOND, 5 * SECOND);
        second.source_range = Some(TimeRange::new(5 * SECOND, 5 * SECOND));
        inside.tracks[0].segments.push(second);
        inside.tracks.remove(1);
        inside.tracks[1].attribute = inside.tracks[1]
            .attribute
            .with(cutlass_model::TrackAttribute::HIDE, true);
        let mut draft = Draft::empty("outer");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 2;
        draft
            .materials
            .drafts
            .push(MaterialDraft::compound("nest".into(), "Nest", inside));
        let mut nest = clip("nest", "nest", (3 * SECOND, 10 * SECOND, 0));
        nest.reverse = reverse;
        draft.tracks[0].segments.push(nest);
        let (first, then) = if reverse { (1, 0) } else { (0, 1) };
        let mut clips = OpenClips::new();
        let mut look = |time| {
            clips.preroll(&shoot.media, &draft, 1, Micros(time), Micros(SECOND));
            opened()
        };
        assert!(look(1_900_000).is_empty());
        assert_eq!(look(2_000_000), [first], "reverse {reverse}");
        assert!(look(6_900_000).is_empty());
        assert_eq!(look(7_100_000), [then], "reverse {reverse}");
        // They are the pictures drawn there, and nothing opens again.
        for time in [3 * SECOND, 8_100_000] {
            shoot.frame(&mut clips, &draft, time, 1);
        }
        assert!(opened().is_empty());
        assert!(
            clips
                .nests
                .contains_key(&NestKey::Clip(SegmentId::new("nest")))
        );
    }
}

#[test]
fn cameras_left_by_a_switch_stay_open_and_rest() {
    let shoot = Shoot::new();
    let mut draft = shoot.multicam(&[0, 1, 2], &[(0, 9 * SECOND, 0, 0)]);
    let mut clips = OpenClips::new();
    let mut revision = 0;
    for (step, number) in [0, 1, 2, 0, 1, 2].into_iter().enumerate() {
        draft.tracks[0].segments[0].angle = Some(format!("angle-{number}"));
        revision += 1;
        let time = step as i64 * SECOND;
        assert_eq!(
            shoot.frame(&mut clips, &draft, time, revision),
            shoot.shot_quietly(number, time)
        );
    }
    let mut cameras = opened();
    cameras.sort_unstable();
    assert_eq!(cameras, [0, 1, 2], "six switches");

    for step in 0..12 {
        shoot.frame(&mut clips, &draft, 6 * SECOND + step * PICTURE, revision);
    }
    let nest = clips.nests.values().next().expect("the cameras");
    let held = |number: u8| {
        let id = SegmentId::new(format!("clip-{number}"));
        let source = nest.sources.get(&id).or_else(|| nest.kept.get(&id));
        source.expect("open").cached()
    };
    assert_eq!((held(0), held(1)), (0, 0), "cameras not shown hold nothing");
    assert!(held(2) > 0);

    // One taken out of the clip closes.
    let inside = draft.materials.drafts[0].draft.as_mut().expect("inside");
    inside.tracks.remove(1);
    shoot.frame(&mut clips, &draft, 0, revision + 1);
    let nest = clips.nests.values().next().expect("the cameras");
    let gone = SegmentId::new("clip-1");
    assert!(!nest.kept.contains_key(&gone) && !nest.sources.contains_key(&gone));
}

impl Shoot {
    /// [`Self::shot`] that leaves the count of opens as it was.
    fn shot_quietly(&self, number: u8, time: i64) -> Vec<u8> {
        let opens = OPENS.take();
        let shot = self.shot(number, time);
        OPENS.set(opens);
        shot
    }
}

#[test]
fn a_camera_switched_to_is_missing_until_it_has_a_picture_from_there() {
    let shoot = Shoot::new();
    let mut draft = shoot.multicam(&[0, GATED], &[(0, 9 * SECOND, 0, 0)]);
    let mut clips = OpenClips::new();
    clips.set_holding(true);
    clips.set_patient(false);
    // The first picture is waited for by whoever has nothing to hold; here
    // the caller only asks again.
    let mut tries = 0;
    while shoot.paint(&mut clips, &draft, SECOND, 1).missing {
        std::thread::sleep(std::time::Duration::from_millis(1));
        tries += 1;
        assert!(tries < 5_000);
    }
    draft.tracks[0].segments[0].angle = Some(format!("angle-{GATED}"));
    for step in 0..3 {
        let started = std::time::Instant::now();
        let paint = shoot.paint(&mut clips, &draft, SECOND + step * PICTURE, 2);
        assert!(paint.missing, "nothing to show yet");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "it waited"
        );
    }
    OPEN_GATE.store(true, Ordering::Release);
    let mut tries = 0;
    let shown = loop {
        let paint = shoot.paint(&mut clips, &draft, SECOND + 3 * PICTURE, 2);
        if !paint.missing && !paint.stale {
            break paint.layers;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
        tries += 1;
        assert!(tries < 5_000, "it never came");
    };
    // The same picture as one that waited.
    let mut patient = OpenClips::new();
    let waited = layers_in(
        &Snapshot::new(&draft),
        Micros(SECOND + 3 * PICTURE),
        &mut SoftwareDevice::new(),
        &shoot.media,
        &mut patient,
        2,
        None,
    )
    .expect("layers");
    assert_eq!(shown, waited);

    // With nothing to hold, a switch waits as every clip does.
    let mut clips = OpenClips::new();
    let paint = shoot.paint(&mut clips, &draft, SECOND, 1);
    assert!(!paint.missing);
    opened();
}

#[test]
fn a_camera_switched_to_where_its_file_is_damaged_is_not_waited_for_while_playing() {
    let shoot = Shoot::new();
    let mut draft = shoot.multicam(&[0, DAMAGED], &[(0, 9 * SECOND, 0, 0)]);
    let mut clips = OpenClips::new();
    shoot.frame(&mut clips, &draft, 3 * SECOND, 1);
    clips.set_holding(true);
    draft.tracks[0].segments[0].angle = Some(format!("angle-{DAMAGED}"));
    // It plays on: every paint is of a later time than the one before.
    let mut time = 3 * SECOND;
    let mut paint = |clips: &mut OpenClips| {
        time += 1_000;
        std::thread::sleep(std::time::Duration::from_millis(1));
        (time, shoot.paint(clips, &draft, time, 2))
    };
    let mut tries = 0;
    let (time, shown) = loop {
        let (time, now) = paint(&mut clips);
        if !now.missing {
            break (time, now.layers.clone());
        }
        tries += 1;
        assert!(tries < 4_000, "the camera before stays on screen");
    };
    // What the export has there: no picture.
    let mut patient = OpenClips::new();
    let waited = layers_in(
        &Snapshot::new(&draft),
        Micros(time),
        &mut SoftwareDevice::new(),
        &shoot.media,
        &mut patient,
        2,
        None,
    )
    .expect("layers");
    assert_eq!(shown, waited);
    for _ in 0..20 {
        assert!(!paint(&mut clips).1.missing, "it went back to waiting");
    }
    opened();
}

#[test]
fn an_ordinary_clip_is_never_held() {
    let shoot = Shoot::new();
    let draft = shoot.rows("plain", &[0]);
    let mut clips = OpenClips::new();
    clips.set_holding(true);
    let paint = shoot.paint(&mut clips, &draft, SECOND, 1);
    assert!(
        !paint.missing && !paint.stale,
        "it waits for its first picture"
    );
    opened();
}

#[test]
fn a_long_row_of_cuts_is_looked_over_quickly() {
    let shoot = Shoot::new();
    let cuts: Vec<Cut> = (0..5_000)
        .map(|index| (index * 2_000, 2_000, index * 2_000, (index % 2) as u8))
        .collect();
    let draft = shoot.multicam(&[0, 1], &cuts);
    let mut clips = OpenClips::new();
    let started = std::time::Instant::now();
    clips.preroll(&shoot.media, &draft, 1, Micros(0), Micros(2_000));
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
    assert_eq!(opened(), [1]);
}

/// The clips open in `clips` and every compound inside it.
fn open_in(clips: &OpenClips) -> usize {
    let nests = clips.nests.values().chain(clips.kept_nests.values());
    clips.sources.len() + clips.kept.len() + nests.map(open_in).sum::<usize>()
}

#[test]
fn takes_that_have_played_close_and_the_last_of_them_stay_open() {
    let shoot = Shoot::new();
    // As the viewer plays them: nine cameras side by side, each a compound
    // clip of its own, that stop and start every half second.
    let mut wall = Draft::empty("wall");
    wall.canvas_config.width = 2;
    wall.canvas_config.height = 2;
    wall.tracks.clear();
    for camera in 0..9 {
        let mut inside = shoot.rows(&format!("inside-{camera}"), &[(camera % 4) as u8]);
        let file = inside.tracks[0].segments[0].material_id.clone();
        inside.tracks[0].segments = (0..20)
            .map(|take| {
                let at = take * SECOND / 2;
                let id = format!("take-{take}");
                clip(&id, file.as_str(), (at, SECOND / 2, at))
            })
            .collect();
        let id = format!("cell-{camera}");
        wall.materials
            .drafts
            .push(MaterialDraft::compound(id.as_str().into(), "Cell", inside));
        let mut row = Track::main(format!("row-{camera}"));
        row.segments.push(clip(&id, &id, (0, 10 * SECOND, 0)));
        wall.tracks.push(row);
    }
    // And one row of plain clips.
    let mut plain = shoot.rows("plain", &[0]);
    plain.tracks[0].segments = (0..100)
        .map(|take| {
            let at = take * PICTURE;
            clip(&format!("take-{take}"), "file-0", (at, PICTURE, at))
        })
        .collect();

    // What is on, coming within the second and gone for under eight frames
    // is at most five takes a camera, or nineteen of the plain ones.
    for (draft, wanted) in [(&wall, 5 * 9), (&plain, 20)] {
        let mut clips = OpenClips::new();
        let mut most = 0;
        for time in (0..10 * SECOND).step_by(PICTURE as usize) {
            clips.preroll(&shoot.media, draft, 1, Micros(time), Micros(SECOND));
            let drawn = shoot.frame(&mut clips, draft, time, 1);
            let mut own = OpenClips::new();
            assert_eq!(drawn, shoot.frame(&mut own, draft, time, 1), "at {time}");
            most = most.max(open_in(&clips));
        }
        let limit = wanted + 16;
        assert!(most <= limit, "{most} open at once, of at most {limit}");

        // Going back a second opens nothing.
        OPENS.take();
        shoot.frame(&mut clips, draft, 9 * SECOND, 1);
        assert!(opened().is_empty(), "it was only just played");
    }
}
