//! A long run of cuts under a limit on open files, a clip whose file is
//! there and does not open, and an animated sticker, which has no clip.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use cutlass_codec::{CodecId, ContainerId};
use cutlass_container::{
    Demux, IndexPlace, Input, Limits, MuxDraft, MuxMode, OpenError, Probe, ProbeResult,
};
use cutlass_eval::{ClipPcm, NoFonts, OpenClips, ReaderFactory};
use cutlass_model::{Draft, FrameRate, MaterialVideo, Micros, Segment, TimeRange};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};

use super::{ExportRun, FrameInputs, evaluated_frame, export};
use crate::config::{ExportError, ExportRequest};

/// The files a process in this test may hold open at once.
const FILE_LIMIT: usize = 48;

/// Files held open through [`open_limited`] now.
static HELD: AtomicUsize = AtomicUsize::new(0);
/// The most held at once.
static MOST: AtomicUsize = AtomicUsize::new(0);

/// A file that counts as open until it is dropped.
struct Counted(File);

impl Read for Counted {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(buf)
    }
}

impl Seek for Counted {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(pos)
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        HELD.fetch_sub(1, Ordering::SeqCst);
    }
}

fn probe_still(header: &[u8]) -> ProbeResult {
    StillProbe.probe(header)
}

/// Opens as a process with [`FILE_LIMIT`] files left does: one more is
/// refused.
fn open_limited(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let held = HELD.fetch_add(1, Ordering::SeqCst) + 1;
    MOST.fetch_max(held, Ordering::SeqCst);
    if held > FILE_LIMIT {
        HELD.fetch_sub(1, Ordering::SeqCst);
        return Err(OpenError::Source {
            message: "too many open files".to_owned(),
        });
    }
    let file = Counted(File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?);
    let len = file
        .0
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

fn open_refused(_: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Err(OpenError::Source {
        message: "too many open files".to_owned(),
    })
}

fn readers(open: fn(&Path) -> Result<Box<dyn Demux>, OpenError>) -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_still, open);
    cutlass_gif::register_decoders(readers.decoders_mut());
    readers
}

const CUT: i64 = 100_000;

/// `count` clips of a tenth of a second, one after another, each showing
/// the fixture picture at `path`.
fn cuts(count: usize, path: &Path) -> Draft {
    let mut draft = Draft::empty("cuts");
    draft.canvas_config.width = 16;
    draft.canvas_config.height = 16;
    let mut video = MaterialVideo::new("still");
    video.path = path.display().to_string();
    draft.materials.videos.push(video);
    for place in 0..count {
        let start = i64::try_from(place).expect("place") * CUT;
        let mut segment = Segment::new(format!("cut{place}"), "still", TimeRange::new(start, CUT));
        segment.source_range = Some(TimeRange::new(0, CUT));
        draft.tracks[0].segments.push(segment);
    }
    draft.duration = Micros(i64::try_from(count).expect("count") * CUT);
    draft
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.gif")
}

fn request(range: TimeRange) -> ExportRequest {
    ExportRequest {
        range,
        short_side: 240,
        codec: CodecId::Gif,
        bitrate: 2_000_000,
        frame_rate: FrameRate::FPS_30,
        container: ContainerId::Isobmff,
        audio: None,
        sidecar: None,
        late_by: 0,
        constant_rate: false,
        prores: crate::ProresProfile::Standard,
    }
}

fn exported(
    draft: &Draft,
    readers: &ReaderFactory,
    range: TimeRange,
) -> Result<usize, ExportError> {
    let encoders = super::tests::factory();
    let mut mux = MuxDraft::new(
        ContainerId::Isobmff,
        MuxMode::Progressive,
        IndexPlace::End,
        Limits::standard(),
    );
    let mut device = SoftwareDevice::new();
    export(
        ExportRun {
            draft,
            device: &mut device,
            request: &request(range),
            factory: &encoders,
            readers,
            mux: &mut mux,
            destination: None,
            root: None,
            fonts: &NoFonts,
            renderer: None,
            progress: None,
        },
        |_, _, _, _| Ok(ClipPcm::Missing),
    )
    .map(|result| result.frames.len())
}

#[test]
fn every_cut_of_a_long_run_is_drawn_with_few_files_left_to_open() {
    // Each open clip holds its file twice, so the limit is passed after
    // twenty-four clips unless the ones behind the playhead are closed.
    let count = FILE_LIMIT * 3;
    let draft = cuts(count, &fixture());
    let readers = readers(open_limited);
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let mut picture = |place: usize, clips: &mut OpenClips| {
        let time = Micros(i64::try_from(place).expect("place") * CUT);
        evaluated_frame(FrameInputs {
            draft: &draft,
            device: &mut device,
            time,
            ready_at: time,
            media: &readers,
            clips,
            root: None,
            fonts: &NoFonts,
            renderer: None,
            output: None,
            kept: None,
        })
        .unwrap_or_else(|error| panic!("cut {place}: {error}"))
        .pixels
    };
    let first = picture(0, &mut clips);
    assert!(
        first
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| pixel[..3] != [0, 0, 0]),
        "the fixture is a picture, not black"
    );
    for place in 1..count {
        assert_eq!(picture(place, &mut clips), first, "cut {place}");
    }
    // A clip closed long ago shows the same picture when it opens again.
    assert_eq!(picture(0, &mut clips), first);
    assert!(
        MOST.load(Ordering::SeqCst) <= FILE_LIMIT,
        "the limit was never reached: {}",
        MOST.load(Ordering::SeqCst)
    );
    drop(clips);
    assert_eq!(HELD.load(Ordering::SeqCst), 0, "every file is closed");
}

#[test]
fn an_export_fails_on_a_clip_whose_file_is_there_and_does_not_open() {
    let draft = cuts(2, &fixture());
    let error = exported(&draft, &readers(open_refused), TimeRange::new(0, CUT))
        .expect_err("a clip left out is not a finished file");
    let ExportError::Picture(message) = &error else {
        panic!("{error:?}");
    };
    assert!(message.contains("cut0"), "{message}");
    assert!(message.contains("pattern.gif"), "{message}");
    assert!(message.contains("too many open files"), "{message}");
}

#[test]
fn an_export_still_leaves_out_a_clip_whose_file_is_gone() {
    let draft = cuts(2, Path::new("/no/such/folder/gone.gif"));
    let frames = exported(&draft, &readers(open_refused), TimeRange::new(0, CUT))
        .expect("a missing file is left out, as before");
    assert_eq!(frames, 3);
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

#[test]
fn a_transition_beside_an_animated_sticker_does_not_fail_the_export() {
    use cutlass_model::MaterialTransition;

    // A picture, then an animated sticker on the same row, with a blend
    // over the cut: the blend asks for the sticker's side as a clip, and
    // its file is not one a decoder reads.
    let sticker =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../lottie/tests/fixtures/sticker.json");
    assert!(sticker.exists());
    let mut draft = cuts(2, &fixture());
    let mut animated = MaterialVideo::new("animated");
    animated.path = sticker.display().to_string();
    draft.materials.videos.push(animated);
    draft.tracks[0].segments[1].material_id = "animated".into();
    draft.materials.transitions.push(MaterialTransition {
        id: "blend".into(),
        effect_id: "cutlass-dissolve".to_owned(),
        duration: Micros(CUT),
        is_overlap: true,
        ..MaterialTransition::default()
    });
    draft.tracks[0].segments[0]
        .extra_material_refs
        .push("blend".into());
    // Both sides of the cut, through the blend.
    let frames = exported(&draft, &readers(open_still), TimeRange::new(0, 2 * CUT))
        .expect("the sticker's file is not a clip that failed to open");
    assert_eq!(frames, 6);
}
