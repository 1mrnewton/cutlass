//! Edits made while a stream plays, over a stream the test pulls from as a
//! device does.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cutlass_audio_stream::Stream as HeldStream;
use cutlass_container::{Demux, OpenError};
use cutlass_eval::{ReaderFactory, sounds_same};
use cutlass_model::{
    Angle, Draft, MaterialAudio, MaterialDraft, MaterialVideo, Micros, Multicam, Segment,
    TimeRange, Track, TrackType,
};
use cutlass_session::{Request, Session};

use super::{Program, Transport};
use crate::apple::{AudioOutput, FRAME_BYTES};
use crate::mixer::{LEAD, MixJob, WINDOW, mastered_mix};

const LENGTH: i64 = 4_000_000;
/// Frames the test takes at a time: 10 ms.
const TAKE: usize = 480;

fn open_wav(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let source = |error: std::io::Error| OpenError::Source {
        message: error.to_string(),
    };
    let file = File::open(path).map_err(source)?;
    let length = file.metadata().map_err(source)?.len();
    Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
}

fn readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_pcm::register_decoders(readers.decoders_mut());
    readers
}

/// Four seconds of noise, so a sample out of place never passes for another.
fn write_noise(path: &Path) {
    let mut state = 0x2545_F491_u32;
    let payload: Vec<u8> = (0..48_000 * 4)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            #[allow(clippy::cast_possible_truncation)]
            let sample = (state >> 18) as i16;
            sample.to_le_bytes()
        })
        .collect();
    let size = u32::try_from(payload.len()).expect("size");
    let mut bytes = b"RIFF".to_vec();
    bytes.extend((36 + size).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16_u32.to_le_bytes());
    bytes.extend([1_u16, 1].into_iter().flat_map(u16::to_le_bytes));
    bytes.extend([48_000_u32, 96_000].into_iter().flat_map(u32::to_le_bytes));
    bytes.extend([2_u16, 16].into_iter().flat_map(u16::to_le_bytes));
    bytes.extend(b"data");
    bytes.extend(size.to_le_bytes());
    bytes.extend(payload);
    std::fs::write(path, bytes).expect("wav");
}

/// Two cameras with no sound and a recorder that is heard all through.
fn cameras(sound: &Path) -> Draft {
    let span = TimeRange::new(0, LENGTH);
    let mut inside = Draft::empty("inside");
    inside.duration = Micros(LENGTH);
    inside.tracks.clear();
    for name in ["one", "two"] {
        inside
            .materials
            .videos
            .push(MaterialVideo::new(format!("{name}-file")));
        let mut row = Track::main(name);
        row.segments.push(Segment::new(
            format!("{name}-clip"),
            format!("{name}-file"),
            span.clone(),
        ));
        inside.tracks.push(row);
    }
    inside.materials.audios.push(MaterialAudio {
        id: "tape-file".into(),
        path: sound.display().to_string(),
        duration: Micros(LENGTH),
        ..MaterialAudio::default()
    });
    let mut row = Track::main("tape");
    row.kind = TrackType::Audio;
    let mut clip = Segment::new("tape-clip", "tape-file", span.clone());
    clip.source_range = Some(span.clone());
    row.segments.push(clip);
    inside.tracks.push(row);
    let mut material = MaterialDraft::compound("cams".into(), "Cameras", inside);
    material.multicam = Some(Multicam {
        angles: ["one", "two", "tape"]
            .map(|name| Angle {
                id: name.to_owned(),
                track: name.into(),
                ..Angle::default()
            })
            .into(),
        sound: Some("tape".to_owned()),
        ..Multicam::default()
    });
    let mut draft = Draft::empty("outer");
    draft.duration = Micros(LENGTH);
    draft.materials.drafts.push(material);
    let mut clip = Segment::new("cut", "cams", span.clone());
    clip.source_range = Some(span);
    clip.angle = Some("one".to_owned());
    draft.tracks[0].segments.push(clip);
    draft
}

/// Play with a device the test stands in for.
struct Playing {
    transport: Transport,
    device: Arc<HeldStream>,
    session: Session,
    readers: ReaderFactory,
    playhead: Micros,
    heard: Vec<u8>,
    file: PathBuf,
}

impl Playing {
    fn start(name: &str) -> Self {
        let file = std::env::temp_dir().join(format!("cutlass-{name}-{}.wav", std::process::id()));
        write_noise(&file);
        let device = Arc::new(HeldStream::new(FRAME_BYTES).expect("stream"));
        let mut transport = Transport::new();
        transport.output = AudioOutput::held(Arc::clone(&device));
        let mut playing = Self {
            transport,
            device,
            session: Session::open(cameras(&file)),
            readers: readers(),
            playhead: Micros(0),
            heard: Vec::new(),
            file,
        };
        playing.transport.start(
            program(&playing.session, &playing.readers),
            Micros(0),
            Micros(LENGTH),
        );
        assert!(playing.transport.is_streaming());
        playing
    }

    /// The device takes 10 ms of sound, and the window paints.
    fn step(&mut self) {
        let started = Instant::now();
        while self.device.buffered_frames() < TAKE {
            assert!(started.elapsed() < Duration::from_secs(20), "no sound came");
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut taken = [0; TAKE * FRAME_BYTES];
        assert_eq!(self.device.pull(&mut taken), taken.len());
        self.heard.extend(taken);
        self.playhead = self
            .transport
            .tick(
                program(&self.session, &self.readers),
                self.playhead,
                10_000,
                Micros(LENGTH),
                false,
            )
            .playhead;
    }

    fn apply(&mut self, request: Request) {
        let revision = self.session.revision();
        self.session.apply(revision, &[request]).expect("applied");
    }

    /// Tell playback of an edit that cannot be heard, as the window does.
    fn tell(&mut self) -> bool {
        let job = self.transport.playing().expect("a stream");
        sounds_same(&job.draft, self.session.draft())
            && self
                .transport
                .adopt(job.revision, self.session.draft(), self.session.revision())
    }

    /// What is heard with no edit made.
    fn unedited(&self, frames: usize) -> Vec<f32> {
        let job = MixJob {
            draft: cameras(&self.file),
            revision: 0,
            root: None,
            start: Micros(0),
            end: Micros(LENGTH),
            mastering: crate::PlayMastering::NONE,
        };
        mastered_mix(&job, &self.readers, frames)
    }
}

impl Drop for Playing {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.file);
    }
}

fn program<'a>(session: &'a Session, readers: &'a ReaderFactory) -> Program<'a> {
    Program {
        draft: session.draft(),
        revision: session.revision(),
        root: None,
        readers,
        gain_db: 0.0,
    }
}

fn samples(bytes: &[u8]) -> Vec<f32> {
    let chunks = bytes.as_chunks::<4>().0.iter();
    chunks.map(|chunk| f32::from_le_bytes(*chunk)).collect()
}

#[test]
fn switching_cameras_live_never_breaks_the_sound() {
    let mut playing = Playing::start("live-silent");
    let mut clip = "cut".to_owned();
    for step in 0..300 {
        playing.step();
        // Every 300 ms, at whatever microsecond the playhead is on.
        if step % 30 == 29 {
            let right = format!("cut-{step}");
            let at = Micros(playing.playhead.0 + 7);
            playing.apply(Request::SwitchAngle {
                segment_id: clip.as_str().into(),
                at,
                angle: if step % 60 == 29 { "two" } else { "one" }.to_owned(),
                right_id: right.as_str().into(),
            });
            clip = right;
            let before = playing.transport.heard_frames();
            assert!(playing.tell(), "step {step}");
            assert_eq!(playing.transport.heard_frames(), before);
            assert_eq!(
                playing.transport.mix_revision(),
                Some(playing.session.revision())
            );
        }
    }
    assert_eq!(playing.transport.heard_frames(), Some(300 * TAKE as u64));
    let heard = samples(&playing.heard);
    assert!(heard.iter().any(|sample| sample.abs() > 0.1), "silence");
    // Every sample is the one the clip without a cut plays there.
    let whole = playing.unedited(300 * TAKE);
    let first = heard.iter().zip(&whole).position(|(a, b)| a != b);
    assert_eq!(first, None, "{} samples", heard.len());
}

/// Everything mixed before an edit is played by this many frames after it:
/// the frames streamed ahead, those of the steps mixed over the edit, and
/// the ones the device takes meanwhile.
const TAKEN_UP: usize = LEAD + 4 * WINDOW as usize;

#[test]
fn an_edit_that_is_heard_goes_on_in_the_same_stream() {
    let mut playing = Playing::start("live-heard");
    for _ in 0..30 {
        playing.step();
    }
    playing.apply(Request::SetVolume {
        segment_id: "cut".into(),
        volume: 0.25,
    });
    assert!(!playing.tell(), "it is not taken for silent");
    for _ in 0..60 {
        playing.step();
    }
    assert_eq!(
        playing.transport.mix_revision(),
        Some(playing.session.revision())
    );
    assert_eq!(playing.transport.heard_frames(), Some(90 * TAKE as u64));
    // What was streamed is heard as it was, and the rest at a quarter.
    let heard = samples(&playing.heard);
    let whole = playing.unedited(90 * TAKE);
    let edited = 30 * TAKE * 2;
    assert_eq!(heard[..edited], whole[..edited]);
    let after = edited + TAKEN_UP * 2;
    assert!(after < heard.len());
    for (quiet, whole) in heard[after..].iter().zip(&whole[after..]) {
        assert!((quiet - whole * 0.25).abs() < 1e-4, "{quiet} {whole}");
    }
}

#[test]
fn a_silent_edit_nobody_tells_of_plays_on_and_a_wrong_revision_is_refused() {
    let mut playing = Playing::start("live-untold");
    for _ in 0..10 {
        playing.step();
    }
    playing.apply(Request::SetAngle {
        segment_id: "cut".into(),
        angle: "two".to_owned(),
    });
    let revision = playing.session.revision();
    assert!(
        !playing
            .transport
            .adopt(revision, playing.session.draft(), revision + 1),
        "that is not what plays"
    );
    playing.step();
    assert_eq!(playing.transport.heard_frames(), Some(11 * TAKE as u64));
    assert_eq!(playing.transport.mix_revision(), Some(revision));
    playing.transport.silence();
    assert!(playing.transport.playing().is_none());
    assert!(
        !playing
            .transport
            .adopt(revision, playing.session.draft(), revision + 1)
    );
}
