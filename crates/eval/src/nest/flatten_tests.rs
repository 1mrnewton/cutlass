//! A multi-camera clip made plain clips looks and sounds as it did, with
//! footage whose every frame is another picture.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_codec::access::{BitDepth, ColorType, StillImage};
use cutlass_codec::{CodecId, FrameSize, Packet, StreamCodec, StreamParams, Timescale, Timestamp};
use cutlass_container::{Demux, Mux, NewStream, OpenError, TrackDuration};
use cutlass_encode::{CodecParams, Encoder, PictureInput};
use cutlass_engine::{ClockKind, ReaderFactory};
use cutlass_model::{
    Angle, CommonKeyframe, CommonKeyframeGroup, Crop, Draft, MaterialAudioFade, MaterialDraft,
    MaterialTransition, MaterialVideo, Micros, Multicam, Segment, TimeRange, Track, TrackType,
};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};

use crate::frame::{Snapshot, frame};
use crate::heard::{ClipAsk, Heard};
use crate::media::OpenClips;
use crate::{MixWindow, Nests, audio_slice_kept};

const S: i64 = 1_000_000;
const WIDTH: u32 = 64;
const HEIGHT: u32 = 36;
const FPS: i64 = 25;
const RATE: u32 = 48_000;
/// The most a sample here differs when it is read one sample early or late:
/// the step between two samples of the loudest tone.
const ROUNDED: f32 = 0.014;
/// The same for a sound stretched to keep its pitch, whose pieces are laid
/// by how many samples were read: a compound clip reads part of a sample
/// more than a plain clip does. A tenth of the loudest tone.
const STRETCHED: f32 = 0.028;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-eval-flatten-{}-{}",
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

/// Frame `n` of a camera: brighter by the frame, with a bright band whose
/// place says which camera it is.
fn picture(camera: u32, n: i64) -> Vec<u8> {
    let level = u16::try_from(20 + n * 3 / 2).unwrap();
    let mut samples = Vec::new();
    for _ in 0..HEIGHT {
        for x in 0..WIDTH {
            let band = x / 16 == camera;
            samples.extend(if band {
                [240, level, 0]
            } else {
                [level, 60, 90]
            });
        }
    }
    let image = StillImage::from_samples(WIDTH, HEIGHT, ColorType::Rgb, BitDepth::Eight, samples);
    let mut encoder = cutlass_jpeg::JpegEncoder::open(&CodecParams {
        extra: vec![95],
        ..CodecParams::video(CodecId::Jpeg, WIDTH, HEIGHT)
    })
    .unwrap();
    let mut packets = encoder.push_picture(&PictureInput { image }).unwrap();
    packets.remove(0).data
}

/// A camera's file: `seconds` of its pictures, and a tone.
fn film(path: &Path, camera: u32, seconds: i64) {
    let mut mux = cutlass_avi::AviMux::new(std::io::Cursor::new(Vec::new()));
    let picture_scale = Timescale::new(u32::try_from(FPS).unwrap());
    let sound_scale = Timescale::new(RATE);
    let size = FrameSize::try_new(WIDTH, HEIGHT).unwrap();
    let motion = StreamCodec::Known(CodecId::Mjpeg);
    let video = mux
        .add_stream(NewStream {
            params: StreamParams::video(motion, size, Vec::new()),
            timescale: picture_scale,
            language: None,
        })
        .unwrap();
    let pcm = StreamCodec::Known(CodecId::Pcm);
    let audio = mux
        .add_stream(NewStream {
            params: StreamParams::try_audio(pcm, RATE, 2, Vec::new()).unwrap(),
            timescale: sound_scale,
            language: None,
        })
        .unwrap();
    let block = i64::from(RATE) / FPS;
    let tone = 200.0 + f64::from(camera) * 130.0;
    for n in 0..seconds * FPS {
        let time = Timestamp::try_new(Some(n), Some(n), Some(1)).unwrap();
        let bytes = picture(camera, n);
        mux.write_packet(&Packet::try_new(0, bytes, time, picture_scale, true).unwrap())
            .unwrap();
        let first = n * block;
        let time = Timestamp::try_new(Some(first), Some(first), Some(block)).unwrap();
        let bytes = (first..first + block)
            .flat_map(|sample| {
                let [low, high] = wave(sample, tone).to_le_bytes();
                [low, high, low, high]
            })
            .collect();
        mux.write_packet(&Packet::try_new(1, bytes, time, sound_scale, true).unwrap())
            .unwrap();
    }
    mux.finish(&[
        TrackDuration {
            track: video,
            timescale: picture_scale,
            ticks: seconds * FPS,
        },
        TrackDuration {
            track: audio,
            timescale: sound_scale,
            ticks: seconds * i64::from(RATE),
        },
    ])
    .unwrap();
    std::fs::write(path, mux.into_writer().unwrap().into_inner()).unwrap();
}

/// Sample `n` of a tone that gets louder by the second.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn wave(n: i64, tone: f64) -> i16 {
    let time = n as f64 / f64::from(RATE);
    let loud = 2_000.0 + 1_500.0 * time;
    ((time * tone * std::f64::consts::TAU).sin() * loud).round() as i16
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
    cutlass_pcm::register_decoders(readers.decoders_mut());
    readers
}

/// Three cameras of 4 s, each a file that started before the clip did and
/// the third one stopped from 1.5 s to 2.5 s, on a canvas of `size`.
fn inside(temp: &Temp, size: (i32, i32)) -> Draft {
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = size.0;
    inside.canvas_config.height = size.1;
    inside.tracks.clear();
    for camera in 0..3 {
        let path = temp.0.join(format!("{camera}.avi"));
        if !path.exists() {
            film(&path, camera, 5);
        }
        let mut video = MaterialVideo::new(format!("file-{camera}"));
        video.kind = "video".to_owned();
        video.path = path.display().to_string();
        video.duration = Micros(5 * S);
        video.width = i32::try_from(WIDTH).unwrap();
        video.height = i32::try_from(HEIGHT).unwrap();
        video.has_audio = true;
        inside.materials.videos.push(video);
        let mut row = Track::main(format!("row-{camera}"));
        let spans: &[(i64, i64)] = match camera {
            // The second one, which is heard, ran on past the last cut: a
            // stretched sound reads a little of what comes next.
            1 => &[(0, 4_400_000)],
            2 => &[(0, 1_500_000), (2_500_000, 1_500_000)],
            _ => &[(0, 4 * S)],
        };
        for (n, (start, length)) in spans.iter().enumerate() {
            let mut clip = Segment::new(
                format!("clip-{camera}-{n}"),
                format!("file-{camera}"),
                TimeRange::new(*start, *length),
            );
            let late = 200_000 * i64::from(camera);
            clip.source_range = Some(TimeRange::new(start + late, *length));
            row.segments.push(clip);
        }
        inside.tracks.push(row);
    }
    inside.duration = Micros(4_400_000);
    inside
}

/// Cuts at 0, 1.234567 and 2.7 s of the inside, to the cameras `shows`,
/// played at `speed`, on a canvas of `size` over an inside of 64 by 36.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn cut_up(temp: &Temp, shows: [u32; 3], speed: f64, size: (i32, i32)) -> Draft {
    let mut draft = Draft::empty("outer");
    draft.canvas_config.width = size.0;
    draft.canvas_config.height = size.1;
    draft.config.maintrack_adsorb = false;
    let mut material = MaterialDraft::compound("cams".into(), "Interview", inside(temp, (64, 36)));
    material.multicam = Some(Multicam {
        angles: (0..3)
            .map(|camera| Angle {
                id: format!("angle-{camera}"),
                track: format!("row-{camera}").as_str().into(),
                ..Angle::default()
            })
            .collect(),
        sound: Some("angle-1".to_owned()),
        ..Multicam::default()
    });
    draft.materials.drafts.push(material);
    let played = |inside: i64| (inside as f64 / speed).round() as i64;
    let at = [0, 1_234_567, 2_700_000, 4 * S];
    for (n, camera) in shows.into_iter().enumerate() {
        let (from, to) = (at[n], at[n + 1]);
        let start = played(from);
        let mut cut = Segment::new(
            format!("cut-{n}"),
            "cams",
            TimeRange::new(start, played(to) - start),
        );
        cut.source_range = Some(TimeRange::new(from, to - from));
        cut.speed = speed;
        cut.angle = Some(format!("angle-{camera}"));
        draft.tracks[0].segments.push(cut);
    }
    draft.duration = Micros(played(4 * S));
    draft
}

fn follow(draft: &mut Draft) {
    let cams = draft.materials.drafts[0].multicam.as_mut().unwrap();
    cams.follow = true;
}

fn flattened(draft: &Draft) -> Draft {
    let mut session = Session::open(draft.clone());
    let request = Request::FlattenMulticam {
        segment_id: "cut-1".into(),
        sound_track_id: "kept".into(),
        prefix: "flat".to_owned(),
    };
    session.apply(session.revision(), &[request]).unwrap();
    let flat = session.draft().clone();
    let mut left = flat.tracks.iter().flat_map(|row| &row.segments);
    assert!(left.all(|clip| clip.material_id.as_str() != "cams"));
    flat
}

fn drawn(draft: &Draft, readers: &ReaderFactory, time: i64) -> Vec<u8> {
    frame(
        &Snapshot::new(draft),
        Micros(time),
        &mut SoftwareDevice::new(),
        readers,
        &mut OpenClips::new(),
        0,
    )
    .expect("frame")
    .rgba
}

/// Both drafts draw one picture at the first, middle and last frame of
/// each cut, and around the changes inside it.
fn looks_the_same(before: &Draft, after: &Draft) {
    let readers = readers();
    let mut seen = Vec::new();
    for cut in &before.tracks[0].segments {
        let (start, length) = (cut.target.start.0, cut.target.duration.0);
        let last = length - 1;
        for into in [0, length / 4, length / 2, length * 3 / 4, last] {
            let time = start + into;
            let was = drawn(before, &readers, time);
            let is = drawn(after, &readers, time);
            let off = was.iter().zip(&is).map(|(a, b)| a.abs_diff(*b)).max();
            assert!(off <= Some(1), "{off:?} off at {time}");
            seen.push(was);
        }
    }
    let count = seen.len();
    seen.sort();
    seen.dedup();
    assert!(seen.len() * 2 > count, "the footage moves");
    assert!(seen.iter().any(|frame| frame.iter().any(|part| *part > 0)));
}

/// All of `draft`'s sound, in windows of `frames`.
fn mixed(draft: &Draft, readers: &ReaderFactory, frames: u32) -> Vec<f32> {
    let mut heard = Heard::new();
    let mut nests = Nests::new();
    let mut all: Vec<f32> = Vec::new();
    let length = draft.duration.0 * i64::from(RATE) / S;
    while i64::try_from(all.len()).unwrap() < length * 2 {
        let done = i64::try_from(all.len()).unwrap() / 2;
        let mixed = audio_slice_kept(
            &Snapshot::new(draft),
            Micros(done * S / i64::from(RATE)),
            MixWindow {
                rate: RATE,
                limiter: 0,
                frames,
            },
            ClockKind::Export,
            &mut nests,
            |segment, time, frames, rate| {
                heard.clip(ClipAsk {
                    readers,
                    draft,
                    revision: 1,
                    segment,
                    time,
                    frames,
                    rate,
                    root: None,
                })
            },
        )
        .expect("mix");
        let samples = mixed.pcm.as_f32().unwrap();
        if samples.is_empty() {
            all.resize(all.len() + frames as usize * 2, 0.0);
        } else {
            assert_eq!(samples.len(), frames as usize * 2, "stereo");
            all.extend_from_slice(samples);
        }
    }
    all
}

fn sounds_the_same(before: &Draft, after: &Draft, most_off: f32) {
    let readers = readers();
    for frames in [1_024, 4_801] {
        let was = mixed(before, &readers, frames);
        let is = mixed(after, &readers, frames);
        assert!(was.iter().any(|sample| sample.abs() > 0.05), "it is heard");
        assert_eq!(was.len(), is.len());
        let (at, off) = was
            .iter()
            .zip(&is)
            .map(|(a, b)| (a - b).abs())
            .enumerate()
            .fold(
                (0, 0.0_f32),
                |most, next| if next.1 > most.1 { next } else { most },
            );
        assert!(off < most_off, "{off} off at sample {}", at / 2);
    }
}

fn same(before: &Draft) -> Draft {
    let after = flattened(before);
    looks_the_same(before, &after);
    sounds_the_same(before, &after, ROUNDED);
    after
}

/// `cuts` as one uncut clip over all of the inside.
fn uncut(cuts: &Draft) -> Draft {
    let mut whole = cuts.clone();
    let clips = &mut whole.tracks[0].segments;
    clips.truncate(1);
    clips[0].target = TimeRange::new(0, cuts.duration.0);
    clips[0].source_range = Some(TimeRange::new(0, 4 * S));
    whole
}

#[test]
fn a_flattened_cut_list_looks_and_sounds_as_it_did() {
    let temp = Temp::new();
    for speed in [1.0, 2.0, 0.8] {
        let before = cut_up(&temp, [0, 1, 0], speed, (64, 36));
        let after = flattened(&before);
        looks_the_same(&before, &after);
        // At another speed the sound of each cut is stretched from its own
        // first sample, so it is the uncut clip the one sound is like.
        let most_off = if speed == 1.0 { ROUNDED } else { STRETCHED };
        sounds_the_same(&uncut(&before), &after, most_off);
        let kept = after.tracks.iter().find(|row| row.id.as_str() == "kept");
        assert_eq!(kept.unwrap().segments.len(), 1, "one sound at {speed}");
    }
    same(&cut_up(&temp, [0, 1, 0], 1.0, (64, 36)));
    // With the pitch going along nothing is stretched, only sped up.
    let mut before = cut_up(&temp, [0, 1, 0], 2.0, (64, 36));
    for cut in &mut before.tracks[0].segments {
        cut.is_tone_modify = true;
    }
    same(&before);
}

#[test]
fn a_gap_in_the_angle_stays_a_gap_and_the_sound_plays_on() {
    let temp = Temp::new();
    let before = cut_up(&temp, [0, 2, 2], 1.0, (64, 36));
    let after = same(&before);
    // Camera three is back at 2.5 s, before the cut at 2.7 s.
    assert_eq!(after.tracks[0].segments.len(), 4);
    let empty = drawn(&after, &readers(), 2 * S);
    assert!(empty.iter().all(|part| *part == 0));
}

#[test]
fn with_follow_each_clip_sounds_as_its_cut_did() {
    let temp = Temp::new();
    let mut before = cut_up(&temp, [0, 1, 2], 1.0, (64, 36));
    follow(&mut before);
    before.tracks[0].segments[1].volume = 0.5;
    let inside = before.materials.drafts[0].draft.as_mut().unwrap();
    inside.tracks[1].segments[0].volume = 0.5;
    let after = same(&before);
    assert!(after.tracks.iter().all(|row| row.kind != TrackType::Audio));
}

#[test]
fn looks_blends_and_volume_come_out_the_same() {
    let temp = Temp::new();
    // On an upright canvas, as a clip filmed on its side is posted.
    for size in [(64, 36), (36, 64)] {
        let mut before = cut_up(&temp, [0, 1, 2], 1.0, size);
        before.materials.transitions.push(MaterialTransition {
            id: "blend".into(),
            effect_id: "cutlass-dissolve".to_owned(),
            duration: Micros(800_000),
            is_overlap: true,
            ..MaterialTransition::default()
        });
        before.materials.audio_fades.push(MaterialAudioFade {
            id: "fade".into(),
            fade_in_duration: Micros(500_000),
            ..MaterialAudioFade::default()
        });
        let keys = |kind: &str, values: [f64; 2]| CommonKeyframeGroup {
            property_type: kind.to_owned(),
            keyframe_list: values
                .into_iter()
                .zip([200_000, 1_000_000])
                .map(|(value, time)| CommonKeyframe {
                    curve_type: "Line".to_owned(),
                    time_offset: Micros(time),
                    values: vec![value],
                    ..CommonKeyframe::default()
                })
                .collect(),
            ..CommonKeyframeGroup::default()
        };
        // Cropped alone, as the crop tool leaves it.
        let mut cropped = before.materials.drafts[0].clone();
        cropped.id = "cropped".into();
        cropped.crop = Crop {
            upper_right_x: 0.5,
            lower_left_y: 1.0,
            lower_right_x: 0.5,
            lower_right_y: 1.0,
            ..Crop::default()
        };
        before.materials.drafts.push(cropped);
        let cuts = &mut before.tracks[0].segments;
        cuts[0]
            .extra_material_refs
            .extend(["blend".into(), "fade".into()]);
        cuts[0].clip.alpha = 0.7;
        cuts[1].common_keyframes = vec![
            keys("KFTypePositionX", [0.0, 0.6]),
            keys("KFTypeVolume", [1.0, 0.2]),
        ];
        cuts[2].material_id = "cropped".into();
        cuts[2].clip.rotation = 20.0;
        same(&before);
    }
}

#[test]
fn a_look_on_the_cameras_own_clip_comes_out_the_same_at_another_speed() {
    let temp = Temp::new();
    let mut before = cut_up(&temp, [0, 1, 0], 2.0, (64, 36));
    let inside = before.materials.drafts[0].draft.as_mut().unwrap();
    let clip = &mut inside.tracks[1].segments[0];
    clip.clip.scale.x = 0.5;
    clip.clip.scale.y = 0.5;
    clip.common_keyframes = vec![CommonKeyframeGroup {
        property_type: "KFTypePositionX".to_owned(),
        keyframe_list: [(S, -0.5), (3 * S, 0.5)]
            .map(|(time, value)| CommonKeyframe {
                curve_type: "Line".to_owned(),
                time_offset: Micros(time),
                values: vec![value],
                ..CommonKeyframe::default()
            })
            .to_vec(),
        ..CommonKeyframeGroup::default()
    }];
    let after = flattened(&before);
    looks_the_same(&before, &after);
    sounds_the_same(&uncut(&before), &after, STRETCHED);
}
