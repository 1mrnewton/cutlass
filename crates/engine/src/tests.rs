//! The reader opens fixture files. A generated solid is not a container.

use std::cell::Cell;
use std::fs::File;
use std::path::{Path, PathBuf};

use cutlass_codec::{
    CodecId, ContainerId, FrameSize, Packet as FilePacket, StreamCodec, StreamParams, Timescale,
    Timestamp,
};
use cutlass_container::{
    Demux, DisplayQuarter, Gap, Input, Landing, OpenError, Probe, ProbeResult, ReadError,
    SeekLanding, SeekTo, Stream, TrackId, Trim,
};
use cutlass_decode::{
    BitDepth, CodecError, CodecParams, ColorPrimaries, ColorType, Decoder, Output, Packet,
    PictureInfo, PictureOutput, PixelFormat, Transfer,
};
use cutlass_jpeg::JpegDecoder;
use cutlass_model::{Draft, MaterialVideo, Micros, Segment, SegmentId, TimeRange, TrackType};
use cutlass_picture::{Picture, PictureSource, Sample};
use cutlass_png::PngDecoder;
use cutlass_still::{StillDemux, StillProbe, still_limits};

use crate::ahead::ReadAhead;
use crate::clock::ClockKind;
use crate::error::EngineError;
use crate::map::ticks_to_micros;
use crate::reader::{DecodedFrame, ReaderFactory, Recorded, Steer};
use crate::source::open_segment;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(name)
}

thread_local! {
    static PLATFORM_OPENS: Cell<u32> = const { Cell::new(0) };
    static RUST_OPENS: Cell<u32> = const { Cell::new(0) };
    static PROBES: Cell<u32> = const { Cell::new(0) };
    static SCRIPT_OPENS: Cell<u32> = const { Cell::new(0) };
    static SCRIPT_READS: Cell<u32> = const { Cell::new(0) };
}

fn reset_counts() {
    PLATFORM_OPENS.with(|count| count.set(0));
    RUST_OPENS.with(|count| count.set(0));
    PROBES.with(|count| count.set(0));
}

fn count(slot: &Cell<u32>) -> u32 {
    slot.get()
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

fn probe_still(header: &[u8]) -> ProbeResult {
    PROBES.with(|count| count.set(count.get().saturating_add(1)));
    StillProbe.probe(header)
}

fn movie_probe(header: &[u8]) -> ProbeResult {
    if header.len() < 8 {
        return ProbeResult::NeedBytes {
            have: header.len(),
            need: 8,
        };
    }
    if header.get(4..8) == Some(b"ftyp".as_slice()) {
        ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 8,
        }
    } else {
        ProbeResult::Refuse { examined: 8 }
    }
}

fn movie_open(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Err(OpenError::Unrecognized {
        family: ContainerId::Isobmff,
    })
}

fn open_platform(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    PLATFORM_OPENS.with(|count| count.set(count.get().saturating_add(1)));
    if params.extra.as_slice() != b"hw" {
        return Err(CodecError::Unsupported { what: "platform" });
    }
    Ok(Box::new(Token))
}

fn open_jpeg(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    RUST_OPENS.with(|count| count.set(count.get().saturating_add(1)));
    Ok(Box::new(JpegDecoder::open(params)?))
}

fn open_png(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(PngDecoder::open(params)?))
}

fn open_token(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    if params.codec != CodecId::Jpeg {
        return Err(CodecError::Unsupported { what: "token" });
    }
    Ok(Box::new(Token))
}

struct Planar;

impl Decoder for Planar {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        let mut bytes = vec![16; 4];
        bytes.push(128);
        bytes.push(128);
        let picture = PictureOutput::cpu(
            PictureInfo::new(
                2,
                2,
                PixelFormat::Yuv420p,
                ColorPrimaries::Bt709,
                Transfer::Bt709,
            ),
            bytes,
            packet.pts,
            packet.timescale,
        )?;
        Ok(vec![Output::Picture(picture)])
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}

    fn decode_picture(
        &mut self,
        _packet: &Packet,
    ) -> Result<Vec<cutlass_decode::StillOutput>, CodecError> {
        Err(CodecError::Unsupported {
            what: "picture output",
        })
    }
}

struct Token;

impl Decoder for Token {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        let picture = PictureOutput::platform(
            PictureInfo::new(
                1,
                1,
                PixelFormat::Rgba8,
                ColorPrimaries::Bt709,
                Transfer::Bt709,
            ),
            7,
            packet.pts,
            packet.timescale,
        )?;
        Ok(vec![Output::Picture(picture)])
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}

    fn decode_picture(
        &mut self,
        _packet: &Packet,
    ) -> Result<Vec<cutlass_decode::StillOutput>, CodecError> {
        Err(CodecError::Unsupported {
            what: "picture output",
        })
    }
}

fn factory() -> ReaderFactory {
    let mut factory = ReaderFactory::new();
    factory.register_container(movie_probe, movie_open);
    factory.register_container(probe_still, open_still);
    factory
        .decoders_mut()
        .register(CodecId::Jpeg, open_platform);
    factory.decoders_mut().register(CodecId::Jpeg, open_jpeg);
    factory.decoders_mut().register(CodecId::Png, open_png);
    factory
}

fn draft_for(path: &Path) -> (Draft, SegmentId) {
    let mut draft = Draft::empty("D");
    let mut video = MaterialVideo::new("v");
    video.path = path.display().to_string();
    draft.materials.videos.push(video);
    let mut segment = Segment::new("s", "v", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(0, 1_000_000));
    draft.tracks[0].segments.push(segment);
    (draft, SegmentId::new("s"))
}

#[test]
fn the_engine_does_not_depend_on_a_codec_or_container_crate() {
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
        .expect("toml");
    let dependencies = text.split("[dev-dependencies]").next().expect("deps");
    for banned in [
        "cutlass-jpeg",
        "cutlass-png",
        "cutlass-still",
        "cutlass-gif",
        "cutlass-webp",
        "cutlass-h264",
        "cutlass-isobmff",
    ] {
        assert!(
            !dependencies.contains(banned),
            "{banned} is linked by the engine"
        );
    }
    assert!(dependencies.contains("cutlass-decode"));
    assert!(dependencies.contains("cutlass-container"));
    assert!(dependencies.contains("cutlass-color"));
    assert!(dependencies.contains("cutlass-audio"));
}

#[test]
fn a_fixture_opens_through_the_still_container_after_the_platform_decoder_refuses() {
    reset_counts();
    let factory = factory();
    let path = fixture("pattern.jpg");
    let info = factory.probe(&path).expect("probe");
    assert_eq!(PROBES.with(count), 1);
    assert_eq!(PLATFORM_OPENS.with(count), 0);
    assert_eq!(RUST_OPENS.with(count), 0);
    assert_eq!(info.family, ContainerId::Still);
    assert_eq!(info.streams[0].codec, "Jpeg");
    assert!(info.byte_size > 0);
    assert_eq!(info.width, Some(16));
    assert!(info.duration.is_none());

    let media = factory.open(&path).expect("open");
    assert_eq!(PLATFORM_OPENS.with(count), 1);
    assert_eq!(RUST_OPENS.with(count), 1);
    assert_eq!(media.info().family, ContainerId::Still);
}

#[test]
fn jpeg_png_webp_and_gif_open_as_stills_and_a_bad_file_is_an_error() {
    reset_counts();
    let factory = factory();
    for (name, codec, clock) in [
        ("pattern.jpg", "Jpeg", false),
        ("pattern.png", "Png", false),
        ("pattern.webp", "Webp", false),
        ("pattern.gif", "Gif", true),
    ] {
        let info = factory.probe(&fixture(name)).expect(name);
        assert_eq!(info.family, ContainerId::Still, "{name}");
        assert_eq!(info.streams[0].codec, codec, "{name}");
        assert_eq!(info.duration.is_some(), clock, "{name}");
        assert!(info.byte_size > 0, "{name}");
    }

    let png = factory.open(&fixture("pattern.png")).expect("png");
    let mut png = png;
    let frame = png
        .decode_at(Micros(0), &TimeRange::new(0, 1))
        .expect("png frame");
    assert_eq!(frame.frame.width(), 16);
    assert_eq!(frame.frame.height(), 16);

    let gif = match factory.open(&fixture("pattern.gif")) {
        Err(error) => error,
        Ok(_) => panic!("gif decoder"),
    };
    assert!(matches!(gif, EngineError::NoDecoder { .. }));
    let webp = match factory.open(&fixture("pattern.webp")) {
        Err(error) => error,
        Ok(_) => panic!("webp decoder"),
    };
    assert!(matches!(webp, EngineError::NoDecoder { .. }));

    let hostile = factory.probe(&fixture("hostile.jpg")).expect_err("hostile");
    assert!(matches!(hostile, EngineError::Hostile { .. }), "{hostile}");
    let truncated = factory
        .probe(&fixture("truncated.jpg"))
        .expect_err("truncated");
    assert!(
        matches!(truncated, EngineError::Truncated { .. }),
        "{truncated}"
    );
    let unknown = factory.probe(&fixture("unknown.bin")).expect_err("unknown");
    assert_eq!(unknown, EngineError::UnknownContainer);
}

#[test]
fn gif_duration_uses_the_file_timescale() {
    let factory = factory();
    let path = fixture("pattern.gif");
    let info = factory.probe(&path).expect("gif");
    let file = File::open(&path).expect("file");
    let len = file.metadata().expect("len").len();
    let mut demux = StillDemux::open(Input::random(file, len, still_limits())).expect("still");
    let scale = demux.streams()[0].timescale();
    let mut end_ticks = 0_i64;
    while let Some(packet) = demux.read_packet().expect("packet") {
        let start = packet.timestamp().presentation_or_decode().unwrap_or(0);
        let duration = packet.timestamp().duration().unwrap_or(0);
        end_ticks = end_ticks.max(start.saturating_add(duration));
    }
    let micros = ticks_to_micros(end_ticks, scale).expect("micros");
    assert_eq!(info.duration, Some(micros));
    assert!(micros.0 > 0);
}

#[test]
fn export_returns_the_still_and_playback_does_not_decode() {
    reset_counts();
    let factory = factory();
    let path = fixture("pattern.jpg");
    let (draft, id) = draft_for(&path);
    let before = draft.clone();
    let export = open_segment(&factory, &draft, &id, ClockKind::Export, 4).expect("export");
    assert_eq!(draft, before);
    let picture = export.picture_at(Micros(0)).expect("rgba");
    let Picture::Cpu(bytes) = picture else {
        panic!("cpu picture");
    };
    assert_eq!(bytes.rgba(), jpeg_rgba(&path));
    assert_eq!(export.decodes(), 1);
    assert_eq!(export.cached(), 1);
    let again = export.picture_at(Micros(100)).expect("cached");
    let Picture::Cpu(again) = again else {
        panic!("cpu picture");
    };
    assert_eq!(again.rgba(), bytes.rgba());
    // The still is made into a picture once and shared after that.
    assert!(std::ptr::eq(again.rgba(), bytes.rgba()));
    assert_eq!(export.decodes(), 1);
    assert!(matches!(export.sample(Micros(0)), Sample::Ready(_)));

    let playback = open_segment(&factory, &draft, &id, ClockKind::Playback, 4).expect("play");
    assert!(matches!(playback.sample(Micros(0)), Sample::Miss));
    assert_eq!(playback.decodes(), 0);
    assert_eq!(playback.cached(), 0);
}

#[test]
fn a_decoded_still_is_shared_by_the_cache_and_every_read() {
    // A 12 megapixel photo is 46 MB as a picture. A copy for the cache and
    // one for each read put an iPhone past its memory limit while scrolling.
    let factory = factory();
    let path = fixture("pattern.jpg");
    let (draft, id) = draft_for(&path);
    let source = open_segment(&factory, &draft, &id, ClockKind::Export, 4).expect("export");
    let DecodedFrame::Still(first) = source.decoded_at(Micros(0)).expect("first") else {
        panic!("still");
    };
    let DecodedFrame::Still(again) = source.decoded_at(Micros(100)).expect("again") else {
        panic!("still");
    };
    assert!(std::ptr::eq(first.rgba(), again.rgba()));
    assert_eq!(source.decodes(), 1);
}

#[test]
fn a_still_is_made_at_the_edge_asked_for_and_full_size_by_default() {
    let factory = factory();
    let path = fixture("pattern.jpg");
    let (draft, id) = draft_for(&path);
    let size = |source: &crate::source::VideoSource| {
        let Picture::Cpu(bytes) = source.picture_at(Micros(0)).expect("picture") else {
            panic!("cpu picture");
        };
        (bytes.width(), bytes.height())
    };

    let mut source = open_segment(&factory, &draft, &id, ClockKind::Export, 4).expect("open");
    assert_eq!(source.still_edge(), cutlass_gpu::MAX_EDGE);
    assert_eq!(size(&source), (16, 16));
    // A new edge drops the picture already made at the old one.
    source.set_still_edge(8);
    assert_eq!(size(&source), (8, 8));
    source.set_still_edge(16);
    assert_eq!(size(&source), (16, 16));

    // The decode thread opens the file again at the same edge.
    let mut ahead = open_segment(&factory, &draft, &id, ClockKind::Export, 4).expect("open");
    ahead.set_still_edge(4);
    ahead.read_ahead(&factory, 4).expect("thread");
    assert_eq!(size(&ahead), (4, 4));
}

fn jpeg_rgba(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).expect("jpeg");
    let params = CodecParams::audio(CodecId::Jpeg, 1, cutlass_decode::ChannelLayout::mono());
    let mut decoder = JpegDecoder::open(&params).expect("decoder");
    let image = decoder
        .decode_picture(&Packet::audio(bytes, 0, 1, 1))
        .expect("decode")
        .into_iter()
        .next()
        .expect("still")
        .image;
    assert_eq!(image.color, ColorType::Rgb);
    assert_eq!(image.depth, BitDepth::Eight);
    let mut rgba = Vec::new();
    for chunk in image.samples.as_chunks::<3>().0 {
        rgba.extend([
            u8::try_from(chunk[0]).expect("red"),
            u8::try_from(chunk[1]).expect("green"),
            u8::try_from(chunk[2]).expect("blue"),
            255,
        ]);
    }
    rgba
}

#[test]
fn a_planar_420_frame_uses_the_color_converter() {
    let mut factory = ReaderFactory::new();
    factory.register_container(probe_still, open_still);
    factory
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(Planar)));
    let path = fixture("pattern.jpg");
    let (draft, id) = draft_for(&path);
    let source = open_segment(&factory, &draft, &id, ClockKind::Export, 2).expect("source");
    let picture = source.picture_at(Micros(0)).expect("rgba");
    let Picture::Cpu(bytes) = picture else {
        panic!("cpu picture");
    };
    assert_eq!(bytes.width(), 2);
    assert_eq!(bytes.height(), 2);
    assert_eq!(
        bytes.rgba(),
        &[0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]
    );
}

/// Longer than a read used to wait for the clip's thread before it gave up.
const SLOW: std::time::Duration = std::time::Duration::from_millis(2_500);

/// Decodes after [`SLOW`], or fails after it when the flag is off.
struct Slow(bool);

impl Decoder for Slow {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        std::thread::sleep(SLOW);
        if !self.0 {
            return Err(CodecError::Unsupported { what: "slow" });
        }
        Planar.push(packet)
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}

    fn decode_picture(
        &mut self,
        _packet: &Packet,
    ) -> Result<Vec<cutlass_decode::StillOutput>, CodecError> {
        Err(CodecError::Unsupported {
            what: "picture output",
        })
    }
}

#[test]
fn a_patient_read_waits_for_a_slow_decode_and_a_failed_one_is_its_error() {
    let path = fixture("pattern.jpg");
    let (draft, id) = draft_for(&path);

    let mut factory = ReaderFactory::new();
    factory.register_container(probe_still, open_still);
    factory
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(Slow(true))));
    let mut source = open_segment(&factory, &draft, &id, ClockKind::Export, 1).expect("source");
    source.read_ahead(&factory, 2).expect("thread");
    source.set_patient(true);
    let started = std::time::Instant::now();
    let picture = source.picture_at(Micros(0)).expect("the slow picture");
    assert!(
        started.elapsed() >= SLOW,
        "the picture came from the thread"
    );
    let Picture::Cpu(bytes) = picture else {
        panic!("cpu picture");
    };
    assert_eq!((bytes.width(), bytes.height()), (2, 2));
    assert!(!source.take_stale());

    let mut factory = ReaderFactory::new();
    factory.register_container(probe_still, open_still);
    factory
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(Slow(false))));
    let mut source = open_segment(&factory, &draft, &id, ClockKind::Export, 1).expect("source");
    source.read_ahead(&factory, 2).expect("thread");
    source.set_patient(true);
    let error = source.picture_at(Micros(0)).expect_err("no picture");
    assert_ne!(error, EngineError::NotReady, "the decode's own error");
}

#[test]
fn a_platform_buffer_is_the_picture_source_and_text_does_not_open_a_decoder() {
    reset_counts();
    let mut factory = ReaderFactory::new();
    factory.register_container(probe_still, open_still);
    factory.decoders_mut().register(CodecId::Jpeg, open_token);
    let path = fixture("pattern.jpg");
    let (draft, id) = draft_for(&path);
    let source = open_segment(&factory, &draft, &id, ClockKind::Export, 2).expect("source");
    let picture = source.picture_at(Micros(0)).expect("picture");
    assert!(matches!(
        picture,
        Picture::Platform(buffer) if buffer.token == 7
    ));
    assert!(matches!(
        source.sample(Micros(0)),
        Sample::Ready(Picture::Platform(_))
    ));

    let mut draft = draft;
    draft.tracks[0].kind = TrackType::Text;
    let before = draft.clone();
    let probes = PROBES.with(count);
    let text = match open_segment(&factory, &draft, &id, ClockKind::Playback, 2) {
        Err(error) => error,
        Ok(_) => panic!("text"),
    };
    assert_eq!(text, EngineError::NotMedia);
    assert_eq!(draft, before);
    assert_eq!(PROBES.with(count), probes);
}

#[test]
fn a_reverse_path_opens_that_file_and_a_missing_file_leaves_the_draft() {
    let factory = factory();
    let png = fixture("pattern.png");
    let jpg = fixture("pattern.jpg");
    let (mut draft, id) = draft_for(&png);
    draft.materials.videos[0].reverse_path = jpg.display().to_string();
    draft.tracks[0].segments[0].reverse = true;
    let source = open_segment(&factory, &draft, &id, ClockKind::Playback, 2).expect("reverse");
    assert_eq!(source.path(), jpg.as_path());
    assert_eq!(source.info().streams[0].codec, "Jpeg");

    let (draft, id) = draft_for(Path::new("/no/such/cutlass-segment-media"));
    let before = draft.clone();
    let missing = match open_segment(&factory, &draft, &id, ClockKind::Export, 2) {
        Err(error) => error,
        Ok(_) => panic!("missing"),
    };
    assert!(matches!(missing, EngineError::MissingFile { .. }));
    assert_eq!(draft, before);
}

#[test]
fn a_real_local_file_opens_when_the_folder_is_present() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    if !root.is_dir() {
        eprintln!("skipped: ../local-files is missing");
        return;
    }
    let path = root.join("04-motion-graphics.png");
    if !path.is_file() {
        eprintln!("skipped: 04-motion-graphics.png is not in ../local-files");
        return;
    }
    let factory = factory();
    let info = factory.probe(&path).expect("probe");
    assert_eq!(info.family, ContainerId::Still);
    assert!(info.byte_size > 1_000);
    assert!(info.width.is_some_and(|width| width > 0));
    assert!(info.height.is_some_and(|height| height > 0));
    let mut media = factory.open(&path).expect("open");
    let frame = media
        .decode_at(Micros(0), &TimeRange::new(0, 1))
        .expect("one frame");
    assert!(frame.frame.width() > 0);
    assert!(path.is_file());
    assert!(
        !PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/04-motion-graphics.png")
            .exists()
    );
}

/// A recorder's file: 01:00:10;00 on a 29.97 drop-frame counter, and made at
/// a known second.
struct Stamped(Box<dyn Demux>);

impl Demux for Stamped {
    fn family(&self) -> ContainerId {
        self.0.family()
    }

    fn streams(&self) -> &[Stream] {
        self.0.streams()
    }

    fn gaps(&self) -> &[Gap] {
        self.0.gaps()
    }

    fn read_packet(&mut self) -> Result<Option<FilePacket>, ReadError> {
        self.0.read_packet()
    }

    fn seek(&mut self, to: SeekTo) -> Result<SeekLanding, ReadError> {
        self.0.seek(to)
    }

    fn cancel(&mut self) {
        self.0.cancel();
    }

    fn consumed(&self) -> u64 {
        self.0.consumed()
    }

    fn clock(&mut self) -> Result<cutlass_container::FileClock, ReadError> {
        Ok(cutlass_container::FileClock {
            timecode: Some(cutlass_container::Timecode {
                ticks: 108_192 * 1_001,
                day: 2_589_408 * 1_001,
                timescale: Timescale::new(30_000),
            }),
            created: Some(1_798_020_000),
        })
    }
}

/// The JPEG stands for the recorder's file, and the PNG for its proxy.
fn open_stamped(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let plain = open_eight(path)?;
    if path.extension().is_some_and(|end| end == "jpg") {
        return Ok(Box::new(Stamped(plain)));
    }
    Ok(plain)
}

#[test]
fn a_files_clocks_are_microseconds_and_come_from_the_file_not_its_proxy() {
    let path = fixture("pattern.jpg");
    let proxy = fixture("pattern.png");
    assert_eq!(factory().recorded(&path), Ok(Recorded::default()));
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_stamped);
    let readers = readers.with_stand_ins([(path.clone(), proxy)].into());
    let recorded = readers.recorded(&path).expect("clocks");
    let code = recorded.timecode.expect("timecode");
    assert_eq!((code.start.0, code.day.0), (3_610_006_400, 86_399_913_600));
    assert_eq!(recorded.created, Some(1_798_020_000));
    assert!(matches!(
        readers.recorded(Path::new("/no/such/cutlass-recording")),
        Err(EngineError::MissingFile { .. })
    ));
}

#[test]
fn a_leading_chunk_does_not_spend_the_picture_budget() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_leading);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, open_one_picture);
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let frame = media
        .decode_at(Micros(0), &TimeRange::new(0, 1))
        .expect("picture");
    assert_eq!(frame.frame.width(), 2);
    assert_eq!(frame.frame.height(), 2);
}

#[test]
fn sixty_four_silent_pictures_hit_the_decode_bound() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_silent);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, open_silent_decoder);
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let error = media
        .decode_at(Micros(0), &TimeRange::new(0, 1))
        .expect_err("bound");
    assert!(matches!(error, EngineError::DecodeLimit));
}

#[test]
fn decode_at_returns_the_picture_that_covers_the_time() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_eight);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, open_one_picture);
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let tick = |ticks: i64| ticks_to_micros(ticks, Timescale::new(30)).expect("time");
    let cover = TimeRange::new(0, 1_000_000);
    for wanted in [3, 3, 5, 6, 1, 7, 0] {
        let held = media
            .decode_at(Micros(tick(wanted).0 + 10), &cover)
            .expect("picture");
        assert_eq!(held.start, tick(wanted), "tick {wanted}");
    }
    let past = media.decode_at(tick(20), &cover).expect("last picture");
    assert_eq!(past.start, tick(7));
}

#[test]
fn a_steered_decode_moves_to_a_later_time_or_stops_where_it_got_to() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_eight);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, open_one_picture);
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let tick = |ticks: i64| ticks_to_micros(ticks, Timescale::new(30)).expect("time");
    let cover = TimeRange::new(0, 1_000_000);

    let moved = media
        .decode_steered(Micros(tick(2).0 + 10), &cover, &mut |held| {
            if held.start == tick(1) {
                Steer::Retarget(Micros(tick(5).0 + 10))
            } else {
                Steer::Go
            }
        })
        .expect("retargeted");
    assert_eq!(moved.start, tick(5));

    let mut seen = Vec::new();
    let stopped = media.decode_steered(Micros(tick(1).0 + 10), &cover, &mut |held| {
        seen.push(held.start);
        if held.start == tick(1) {
            Steer::Retarget(tick(0))
        } else {
            Steer::Go
        }
    });
    assert_eq!(stopped, Err(EngineError::Interrupted));
    let next = media
        .decode_steered(Micros(tick(3).0 + 10), &cover, &mut |held| {
            seen.push(held.start);
            Steer::Go
        })
        .expect("continued");
    assert_eq!(next.start, tick(3));
    // After stopping at tick 1 the stream went on from there, without a seek
    // back to tick 0.
    assert_eq!(seen, [tick(0), tick(1), tick(2), tick(3)]);
}

#[test]
fn a_steered_decode_seeks_to_a_target_moved_far_ahead() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_two_hundred);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, open_one_picture);
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let tick = |ticks: i64| ticks_to_micros(ticks, Timescale::new(30)).expect("time");
    let cover = TimeRange::new(0, 10_000_000);
    let mut seen = Vec::new();
    let landed = media
        .decode_steered(Micros(tick(2).0 + 10), &cover, &mut |held| {
            seen.push(held.start);
            if held.start == tick(2) {
                // Five seconds on: past the reach decoding forward covers.
                Steer::Retarget(Micros(tick(150).0 + 10))
            } else {
                Steer::Go
            }
        })
        .expect("landed");
    assert_eq!(landed.start, tick(150), "{seen:?}");
    // Every picture here is a keyframe, so the seek lands on the asked one
    // and none of the pictures between were decoded.
    assert_eq!(seen, [tick(2), tick(150)]);
}

#[test]
fn a_seek_back_shows_the_old_picture_until_the_asked_one_is_ready() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_sparse_keyframes);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(SlowPicture)));
    let media = readers.open(&fixture("pattern.jpg")).expect("open");
    let tick = |ticks: i64| ticks_to_micros(ticks, Timescale::new(30)).expect("time");
    let ahead = ReadAhead::start(media, TimeRange::new(0, 10_000_000), 2).expect("thread");
    let first = ahead.picture(Micros(tick(150).0 + 10)).expect("first");
    assert_eq!(first.start, tick(150));
    // The keyframe before 119 is 90, so the decode passes 29 pictures first.
    let back = Micros(tick(119).0 + 10);
    let mut shown = Vec::new();
    loop {
        if let Some(held) = ahead.try_picture(back).expect("decodes") {
            assert_eq!(held.start, tick(119));
            break;
        }
        if let Some(near) = ahead.nearest(back) {
            shown.push(near.start);
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(!shown.is_empty());
    assert!(shown.iter().all(|start| *start == tick(150)), "{shown:?}");
}

#[test]
fn a_clip_that_comes_on_shows_no_picture_from_before_it_did() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_sparse_keyframes);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(SlowPicture)));
    let media = readers.open(&fixture("pattern.jpg")).expect("open");
    let tick = |ticks: i64| ticks_to_micros(ticks, Timescale::new(30)).expect("time");
    let ahead = ReadAhead::start(media, TimeRange::new(0, 10_000_000), 2).expect("thread");
    ahead.picture(Micros(tick(150).0 + 10)).expect("first");
    // It comes on at 119, and by the time it has a picture is asked for 121.
    let entry = Micros(tick(119).0 + 10);
    let now = Micros(tick(121).0 + 10);
    assert!(ahead.try_picture(entry).expect("decodes").is_none());
    assert!(ahead.since(entry, now).expect("alive").is_none());
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let held = loop {
        if let Some(held) = ahead.since(entry, now).expect("alive") {
            break held;
        }
        assert!(std::time::Instant::now() < until, "nothing came");
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    assert!(
        tick(119) <= held.start && held.start <= tick(121),
        "{held:?}"
    );

    // At rest it holds nothing and decodes nothing, and asked again it reads
    // on from the open file.
    ahead.rest();
    std::thread::sleep(std::time::Duration::from_millis(30));
    ahead.rest();
    std::thread::sleep(std::time::Duration::from_millis(30));
    assert!(ahead.nearest(now).is_none());
    assert_eq!(ahead.picture(now).expect("again").start, tick(121));
}

#[test]
fn pictures_kept_for_stepping_back_are_let_go_once_the_steps_stop() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_sparse_keyframes);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(OnePicture)));
    let media = readers.open(&fixture("pattern.jpg")).expect("open");
    let at = |ticks: i64| {
        let start = ticks_to_micros(ticks, Timescale::new(30)).expect("time");
        Micros(start.0 + 10)
    };
    let ahead = ReadAhead::start(media, TimeRange::new(0, 10_000_000), 2).expect("thread");
    let until = |what: &str, done: &dyn Fn() -> bool| {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !done() {
            assert!(std::time::Instant::now() < end, "{what}: {}", ahead.held());
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };
    ahead.picture(at(150)).expect("first");
    let before = ahead.picture(at(149)).expect("a step back");
    // Small pictures: the whole file before the asked time fits.
    until("the pictures behind are filled in", &|| ahead.held() > 140);
    // The asked time stands still: the picture on screen, the two behind it
    // and the two ahead are left.
    until("the pictures behind are let go", &|| ahead.held() <= 5);
    let again = ahead.picture(at(149)).expect("still there");
    assert_eq!(again.start, before.start);
    // The next step back finds its picture, and fills in behind it again.
    let back = ahead.picture(at(120)).expect("further back");
    assert!(back.start.0 <= at(120).0 && at(120).0 < back.end.0);
    until("the pictures behind are filled in again", &|| {
        ahead.held() > 110
    });
}

/// While set, [`Failing`] refuses every packet.
static REFUSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`Token`], refusing every packet while [`REFUSE`] is set.
struct Failing;

impl Decoder for Failing {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        if REFUSE.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "refused",
            });
        }
        Token.push(packet)
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}
}

#[test]
fn a_read_that_does_not_wait_tries_a_failed_time_again_after_a_while() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_eight);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(Failing)));
    let media = readers.open(&fixture("pattern.jpg")).expect("open");
    let ahead = ReadAhead::start(media, TimeRange::new(0, 1_000_000), 2).expect("thread");
    let at = Micros(40_000);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let failed = loop {
        match ahead.try_picture(at) {
            Err(error) => break error,
            Ok(Some(_)) => panic!("the decoder refuses"),
            Ok(None) => {}
        }
        assert!(std::time::Instant::now() < until, "no answer");
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    assert!(!matches!(failed, EngineError::Interrupted));
    // The file reads now, but the error stands for a moment first.
    REFUSE.store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(ahead.try_picture(at).is_err());
    let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if let Ok(Some(held)) = ahead.try_picture(at) {
            assert!(held.start.0 <= at.0 && at.0 < held.end.0);
            break;
        }
        assert!(std::time::Instant::now() < until, "never tried again");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// [`OnePicture`], with every packet between 100 and 130 thirtieths refused.
struct Damaged;

impl Decoder for Damaged {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        if (100..130).contains(&packet.pts) {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "damaged",
            });
        }
        OnePicture.push(packet)
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}
}

#[test]
fn a_clip_that_comes_on_where_its_file_is_damaged_says_so_while_the_time_moves() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_two_hundred);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(Damaged)));
    let media = readers.open(&fixture("pattern.jpg")).expect("open");
    let tick = |ticks: i64| ticks_to_micros(ticks, Timescale::new(30)).expect("time");
    let ahead = ReadAhead::start(media, TimeRange::new(0, 10_000_000), 2).expect("thread");
    ahead.picture(Micros(tick(20).0 + 10)).expect("first");
    // It comes on at 101 and plays on: no time is asked for twice.
    let entry = Micros(tick(101).0 + 10);
    let mut now = entry;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let step = |now: &mut Micros| {
        now.0 += 100;
        assert!(ahead.try_picture(*now).expect("a new time").is_none());
        std::thread::sleep(std::time::Duration::from_millis(1));
        ahead.since(entry, *now)
    };
    loop {
        match step(&mut now) {
            Err(error) => {
                assert_ne!(error, EngineError::NotReady, "the decode's own error");
                break;
            }
            Ok(held) => assert!(held.is_none(), "{held:?}"),
        }
        assert!(std::time::Instant::now() < until, "it went on waiting");
    }
    // It stands while the damage lasts, and goes when a picture comes.
    for _ in 0..20 {
        assert!(step(&mut now).is_err());
    }
    let past = Micros(tick(131).0 + 10);
    ahead.picture(past).expect("past the damage");
    let held = ahead.since(entry, past).expect("good again");
    assert_eq!(held.map(|held| held.start), Some(tick(131)));
}

#[test]
fn a_clip_that_comes_on_past_its_last_picture_shows_that_one_while_the_time_moves() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_two_hundred);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(SlowPicture)));
    let media = readers.open(&fixture("pattern.jpg")).expect("open");
    let tick = |ticks: i64| ticks_to_micros(ticks, Timescale::new(30)).expect("time");
    let ahead = ReadAhead::start(media, TimeRange::new(0, 20_000_000), 2).expect("thread");
    ahead.picture(Micros(tick(20).0 + 10)).expect("first");
    let entry = Micros(tick(300).0);
    let mut now = entry;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let held = loop {
        now.0 += 100;
        let _ = ahead.try_picture(now).expect("decodes");
        std::thread::sleep(std::time::Duration::from_millis(1));
        if let Some(held) = ahead.since(entry, now).expect("decodes") {
            break held;
        }
        assert!(std::time::Instant::now() < until, "it went on waiting");
    };
    // What a caller that waits is given there.
    let waited = ahead.picture(Micros(now.0 + 100)).expect("the last one");
    assert_eq!(held.start, waited.start);
}

#[test]
fn a_target_that_keeps_moving_past_the_end_is_given_the_last_picture() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_two_hundred);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(OnePicture)));
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let tick = |ticks: i64| ticks_to_micros(ticks, Timescale::new(30)).expect("time");
    // It has moved on by the time each picture is decoded, as while playing.
    let (mut now, mut decoded) = (tick(300), 0);
    let held = media
        .decode_steered(now, &TimeRange::new(0, 20_000_000), &mut |_| {
            decoded += 1;
            now.0 += 16_667;
            Steer::Retarget(now)
        })
        .expect("the last one");
    assert_eq!(held.start, tick(199));
    assert_eq!(decoded, 1, "one seek finds it");
}

/// [`OnePicture`], three milliseconds a picture, so a test sees a decode on
/// its way.
struct SlowPicture;

impl Decoder for SlowPicture {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        std::thread::sleep(std::time::Duration::from_millis(3));
        OnePicture.push(packet)
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}

    fn decode_picture(
        &mut self,
        packet: &Packet,
    ) -> Result<Vec<cutlass_decode::StillOutput>, CodecError> {
        OnePicture.decode_picture(packet)
    }
}

/// Two hundred pictures with a keyframe every thirty, seeking to the
/// keyframe at or before the asked time.
fn open_sparse_keyframes(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let mut movie = scripted(0, 200);
    movie.lands = true;
    movie.packets = (0..200)
        .map(|index| {
            let packet = file_packet(1, index);
            FilePacket::try_new(
                1,
                packet.bytes().to_vec(),
                packet.timestamp(),
                packet.timescale(),
                index % 30 == 0,
            )
            .expect("packet")
        })
        .collect();
    Ok(Box::new(movie))
}

fn open_two_hundred(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let mut movie = scripted(0, 200);
    movie.lands = true;
    Ok(Box::new(movie))
}

fn open_eight(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Ok(Box::new(scripted(0, 8)))
}

#[test]
fn pictures_a_drain_releases_reach_the_scan_at_their_own_times() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_four);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, |_params| Ok(Box::new(Held(Vec::new()))));
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let frames = media
        .pictures_across(&TimeRange::new(0, 1_000_000), 0, 10)
        .expect("scan");
    let starts: Vec<i64> = frames.iter().map(|held| held.start.0).collect();
    let expected: Vec<i64> = (0..4)
        .map(|ticks| ticks_to_micros(ticks, Timescale::new(30)).expect("time").0)
        .collect();
    assert_eq!(starts, expected);
}

/// Ten minutes at 30 fps, every picture a key frame the seek lands on.
fn open_ten_minutes(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let mut movie = scripted(0, 18_000);
    movie.lands = true;
    Ok(Box::new(movie))
}

/// The same ten minutes, where every seek lands on the first picture.
fn open_ten_minutes_unseekable(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Ok(Box::new(scripted(0, 18_000)))
}

#[test]
fn far_apart_pictures_are_sought_so_a_long_range_is_covered() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_ten_minutes);
    readers.decoders_mut().register(CodecId::Jpeg, open_token);
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let _ = script_counts();
    let range = TimeRange::new(0, 600_000_000);
    let frames = media.pictures_across(&range, 2_500_000, 240).expect("scan");
    let (_, reads) = script_counts();
    // All 240 pictures, across the whole ten minutes, from a packet or two
    // each instead of the 4,000 the decode budget would stop at.
    assert_eq!(frames.len(), 240);
    let last = frames.last().expect("last").start.0;
    assert!(last >= 597_000_000, "{last}");
    assert!(reads < 1_000, "{reads} packets read");
    let starts: Vec<i64> = frames.iter().map(|held| held.start.0).collect();
    assert!(starts.windows(2).all(|pair| pair[1] - pair[0] >= 2_500_000));

    // A file whose seeks land back at the start is decoded through after
    // the first seek shows it, and still keeps its pictures in order.
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_ten_minutes_unseekable);
    readers.decoders_mut().register(CodecId::Jpeg, open_token);
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let frames = media.pictures_across(&range, 2_500_000, 240).expect("scan");
    let starts: Vec<i64> = frames.iter().map(|held| held.start.0).collect();
    assert!(starts.len() > 1);
    assert!(starts.windows(2).all(|pair| pair[1] - pair[0] >= 2_500_000));
}

fn open_four(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Ok(Box::new(scripted(0, 4)))
}

/// Holds every picture until `drain`, like a decoder waiting on reorder.
struct Held(Vec<(i64, u32)>);

impl Decoder for Held {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        self.0.push((packet.pts, packet.timescale));
        Ok(Vec::new())
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        let mut outputs = Vec::new();
        for (pts, timescale) in self.0.drain(..) {
            let picture = PictureOutput::cpu(
                PictureInfo::new(
                    2,
                    2,
                    PixelFormat::Yuv420p,
                    ColorPrimaries::Bt709,
                    Transfer::Bt709,
                ),
                vec![16, 16, 16, 16, 128, 128],
                pts,
                timescale,
            )?;
            outputs.push(Output::Picture(picture));
        }
        Ok(outputs)
    }

    fn reset(&mut self) {
        self.0.clear();
    }
}

fn probe_script(header: &[u8]) -> ProbeResult {
    if header.is_empty() {
        return ProbeResult::NeedBytes { have: 0, need: 1 };
    }
    ProbeResult::Accept {
        family: ContainerId::Isobmff,
        examined: 1,
    }
}

fn open_leading(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Ok(Box::new(scripted(80, 1)))
}

fn open_silent(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Ok(Box::new(scripted(0, 64)))
}

fn open_turned(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let mut movie = scripted(0, 1);
    movie.streams[0] = movie.streams[0]
        .clone()
        .with_display(DisplayQuarter::Clockwise90);
    Ok(Box::new(movie))
}

#[test]
fn the_picture_stream_keeps_its_display_quarter() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_turned);
    readers
        .decoders_mut()
        .register(CodecId::Jpeg, open_one_picture);
    let path = fixture("pattern.jpg");
    let info = readers.probe(&path).expect("probe");
    assert_eq!(info.display, DisplayQuarter::Clockwise90);
    let (draft, id) = draft_for(&path);
    let source = open_segment(&readers, &draft, &id, ClockKind::Export, 1).expect("source");
    assert_eq!(source.display(), DisplayQuarter::Clockwise90);
}

fn open_one_picture(_params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(OnePicture))
}

fn open_silent_decoder(_params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(Silent))
}

struct OnePicture;

impl Decoder for OnePicture {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        let mut bytes = vec![16; 4];
        bytes.push(128);
        bytes.push(128);
        let picture = PictureOutput::cpu(
            PictureInfo::new(
                2,
                2,
                PixelFormat::Yuv420p,
                ColorPrimaries::Bt709,
                Transfer::Bt709,
            ),
            bytes,
            packet.pts,
            packet.timescale,
        )?;
        Ok(vec![Output::Picture(picture)])
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}
}

struct Silent;

impl Decoder for Silent {
    fn codec(&self) -> CodecId {
        CodecId::Jpeg
    }

    fn push(&mut self, _packet: &Packet) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}
}

struct Scripted {
    streams: Vec<Stream>,
    packets: Vec<FilePacket>,
    cursor: usize,
    cancelled: bool,
    /// Seek to the asked picture, every one a keyframe, instead of the start.
    lands: bool,
    /// Answer [`Demux::indexed_end`] from the packets, as a file with an
    /// index does, instead of leaving the reader to read them.
    indexed: bool,
}

fn scripted(foreign: usize, pictures: usize) -> Scripted {
    let scale = Timescale::new(30);
    let size = FrameSize::try_new(2, 2).expect("size");
    let picture = Stream::new(
        TrackId::new(1),
        StreamParams::video(StreamCodec::Known(CodecId::Jpeg), size, Vec::new()),
        scale,
        None,
        Vec::new(),
        Trim::default(),
    );
    let other = Stream::new(
        TrackId::new(2),
        StreamParams::opaque(StreamCodec::Known(CodecId::Pcm), Vec::new()),
        scale,
        None,
        Vec::new(),
        Trim::default(),
    );
    let mut packets = Vec::new();
    for index in 0..foreign {
        packets.push(file_packet(2, index));
    }
    for index in 0..pictures {
        packets.push(file_packet(1, foreign.saturating_add(index)));
    }
    Scripted {
        streams: vec![picture, other],
        packets,
        cursor: 0,
        cancelled: false,
        lands: false,
        indexed: false,
    }
}

fn file_packet(stream: u32, index: usize) -> FilePacket {
    let timestamp = Timestamp::try_new(
        Some(i64::try_from(index).unwrap_or(i64::MAX)),
        Some(i64::try_from(index).unwrap_or(i64::MAX)),
        Some(1),
    )
    .expect("time");
    FilePacket::try_new(
        stream,
        b"unit".to_vec(),
        timestamp,
        Timescale::new(30),
        stream == 1,
    )
    .expect("packet")
}

impl Demux for Scripted {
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
        if self.cancelled {
            return Err(ReadError::Cancelled);
        }
        SCRIPT_READS.with(|count| count.set(count.get().saturating_add(1)));
        let Some(packet) = self.packets.get(self.cursor) else {
            return Ok(None);
        };
        self.cursor = self.cursor.saturating_add(1);
        Ok(Some(packet.clone()))
    }

    fn seek(&mut self, to: SeekTo) -> Result<SeekLanding, ReadError> {
        if self.cancelled {
            return Err(ReadError::Cancelled);
        }
        let time = if self.lands {
            self.cursor = self
                .packets
                .iter()
                .rposition(|packet| {
                    packet.stream() == to.track
                        && packet.keyframe()
                        && packet
                            .timestamp()
                            .presentation()
                            .is_some_and(|pts| pts <= to.time)
                })
                .unwrap_or(0);
            to.time
        } else {
            self.cursor = 0;
            0
        };
        Ok(SeekLanding {
            landing: Landing::Packet {
                ordinal: u32::try_from(self.cursor).unwrap_or(0),
                time,
                keyframe: true,
                preroll: 0,
                byte_position: 0,
            },
            index_used: false,
            payload_scans: 0,
            entries_visited: 1,
        })
    }

    fn cancel(&mut self) {
        self.cancelled = true;
    }

    fn consumed(&self) -> u64 {
        0
    }

    fn indexed_end(&self, track: TrackId) -> Option<i64> {
        if !self.indexed {
            return None;
        }
        self.packets
            .iter()
            .filter(|packet| packet.stream() == track.get())
            .filter_map(|packet| {
                let timestamp = packet.timestamp();
                Some(timestamp.presentation()? + timestamp.duration()?)
            })
            .max()
    }
}

fn open_counted(indexed: bool) -> Box<dyn Demux> {
    SCRIPT_OPENS.with(|count| count.set(count.get().saturating_add(1)));
    let mut script = scripted(4, 30);
    script.indexed = indexed;
    Box::new(script)
}

fn open_indexed(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Ok(open_counted(true))
}

fn open_unindexed(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    Ok(open_counted(false))
}

fn script_counts() -> (u32, u32) {
    (
        SCRIPT_OPENS.with(|count| count.replace(0)),
        SCRIPT_READS.with(|count| count.replace(0)),
    )
}

#[test]
fn an_indexed_file_opens_once_and_reads_no_packet_for_its_duration() {
    let path = std::env::temp_dir().join(format!("cutlass-indexed-{}", std::process::id()));
    std::fs::write(&path, b"x").expect("file");
    let mut indexed = ReaderFactory::new();
    indexed.register_container(probe_script, open_indexed);
    indexed.decoders_mut().register(CodecId::Jpeg, open_token);
    let mut unindexed = ReaderFactory::new();
    unindexed.register_container(probe_script, open_unindexed);
    unindexed.decoders_mut().register(CodecId::Jpeg, open_token);
    let _ = script_counts();

    // Pictures 4 to 33 at 30 per second, each one tick long: the last ends
    // at tick 34. The other stream's last packet ends at tick 4.
    let whole = Some(ticks_to_micros(34, Timescale::new(30)).expect("micros"));
    let media = indexed.open(&path).expect("open");
    assert_eq!(media.info().duration, whole);
    assert_eq!(script_counts(), (1, 0), "one open and no packet read");

    // Without an index the packets are read once, then the file is opened
    // again to decode. The factory keeps that probe for the next open.
    let media = unindexed.open(&path).expect("open");
    assert_eq!(media.info().duration, whole);
    assert_eq!(script_counts(), (2, 35));
    let again = unindexed.clone().open(&path).expect("again");
    assert_eq!(again.info().duration, whole);
    assert_eq!(script_counts(), (1, 0), "a kept probe reads nothing");
    assert_eq!(unindexed.probe(&path).expect("probe").duration, whole);
    assert_eq!(script_counts(), (0, 0));

    // A file that changed is probed again.
    std::fs::write(&path, b"longer").expect("rewrite");
    assert_eq!(unindexed.probe(&path).expect("probe").byte_size, 6);
    assert_eq!(script_counts(), (1, 35));
    let _ = std::fs::remove_file(&path);
}

/// Readers of WAV files alone.
pub(crate) fn sound_readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_pcm::register_decoders(readers.decoders_mut());
    readers
}

fn open_wav(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
}

fn write_pcm_wav(path: &Path, rate: u32, bits: u16, samples: &[u8]) {
    let data_bytes = u32::try_from(samples.len()).expect("wav size");
    let channels = 1_u16;
    let align = channels * (bits / 8);
    let byte_rate = rate * u32::from(align);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&align.to_le_bytes());
    bytes.extend_from_slice(&bits.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    bytes.extend_from_slice(samples);
    std::fs::write(path, bytes).expect("wav");
}

#[test]
fn a_pcm_wav_seeks_and_returns_full_scale_samples() {
    let path = std::env::temp_dir().join(format!("cutlass-pcm-window-{}", std::process::id()));
    let mut payload = Vec::new();
    for sample in [0_i16, 32_767, -32_767] {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    write_pcm_wav(&path, 48_000, 16, &payload);
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_pcm::register_decoders(readers.decoders_mut());
    let mut media = readers.open(&path).expect("open");
    let head = media.audio_from(Micros(0), 1).expect("head");
    assert_eq!(head.rate, 48_000);
    assert_eq!(head.as_f32(), Some(&[0.0][..]));
    let later = media.audio_from(Micros(21), 2).expect("seek");
    assert_eq!(later.as_f32(), Some(&[1.0, -1.0][..]));
    std::fs::remove_file(&path).expect("remove");
}

#[test]
fn audio_windows_join_without_a_seam_and_a_seek_lands_on_the_sample() {
    let path = std::env::temp_dir().join(format!("cutlass-pcm-ramp-{}", std::process::id()));
    let ramp: Vec<i16> = (0..9_600_i32)
        .map(|index| i16::try_from(index - 4_800).expect("sample"))
        .collect();
    let payload: Vec<u8> = ramp
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    write_pcm_wav(&path, 48_000, 16, &payload);
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_pcm::register_decoders(readers.decoders_mut());
    let expected = |from: usize, count: usize| -> Vec<f32> {
        ramp[from..from + count]
            .iter()
            .map(|sample| f32::from(*sample) / 32_767.0)
            .collect()
    };

    let mut media = readers.open(&path).expect("open");
    let mut joined = Vec::new();
    for window in 0..10_i64 {
        let pcm = media
            .audio_from(Micros(30_000 + window * 10_000), 480)
            .expect("window");
        joined.extend_from_slice(pcm.as_f32().expect("f32"));
    }
    assert_eq!(joined, expected(1_440, 4_800));

    let mut fresh = readers.open(&path).expect("open");
    let landed = fresh.audio_from(Micros(125_000), 96).expect("seek");
    assert_eq!(landed.as_f32().expect("f32"), &expected(6_000, 96)[..]);
    let back = fresh.audio_from(Micros(20_000), 48).expect("seek back");
    assert_eq!(back.as_f32().expect("f32"), &expected(960, 48)[..]);
    std::fs::remove_file(&path).expect("remove");
}

/// Frames in one [`Ramp`] packet.
const RAMP_FRAMES: i64 = 480;

/// A mono decoder whose sample at stream tick `t` is `t / 100_000`, so a
/// sample out of place shows its own time. A packet whose first byte is
/// `0xff` is malformed.
struct Ramp;

impl Decoder for Ramp {
    fn codec(&self) -> CodecId {
        CodecId::Pcm
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        if packet.data.first() == Some(&0xff) {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "marked packet",
            });
        }
        Ok(vec![ramp_buffer(packet.pts, packet.timescale)?])
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}
}

fn ramp_at(tick: i64) -> f32 {
    tick as f32 / 100_000.0
}

/// One packet's worth of the ramp from stream tick `pts`.
fn ramp_buffer(pts: i64, timescale: u32) -> Result<Output, CodecError> {
    let samples = (0..RAMP_FRAMES).map(|index| ramp_at(pts + index)).collect();
    let pcm = cutlass_codec::access::Pcm::from_f32(
        48_000,
        cutlass_codec::access::ChannelLayout::mono(),
        samples,
    )
    .map_err(|_| CodecError::Limit { what: "pcm" })?;
    Ok(Output::Audio(cutlass_decode::AudioOutput {
        pcm,
        pts,
        timescale,
        skip_leading: 0,
        skip_trailing: 0,
        concealed: false,
    }))
}

/// A ramp decoder that answers each packet with the one before it, as
/// Media Foundation's AAC decoder holds one frame back. A drain gives the
/// held packet and then one packet past it, as the Rust AAC decoder flushes
/// its overlap after the last frame.
struct Lagging(Option<(i64, u32)>);

impl Decoder for Lagging {
    fn codec(&self) -> CodecId {
        CodecId::Pcm
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        self.0
            .replace((packet.pts, packet.timescale))
            .map(|(pts, timescale)| ramp_buffer(pts, timescale))
            .into_iter()
            .collect()
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        let Some((pts, timescale)) = self.0.take() else {
            return Ok(Vec::new());
        };
        Ok(vec![
            ramp_buffer(pts, timescale)?,
            ramp_buffer(pts + RAMP_FRAMES, timescale)?,
        ])
    }

    fn reset(&mut self) {
        self.0 = None;
    }
}

fn open_lagging_decoder(_params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(Lagging(None)))
}

fn open_ramp_decoder(_params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(Ramp))
}

/// Twenty ramp packets at 48 kHz. Packet 5 is malformed, and packet 10
/// comes twice.
fn open_ramp(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let scale = Timescale::new(48_000);
    let params = StreamParams::try_audio(StreamCodec::Known(CodecId::Pcm), 48_000, 1, Vec::new())
        .map_err(|_| OpenError::Source {
        message: "params".to_owned(),
    })?;
    let stream = Stream::new(
        TrackId::new(1),
        params,
        scale,
        None,
        Vec::new(),
        Trim::default(),
    );
    let mut packets = Vec::new();
    for index in (0..20_i64).chain([10]) {
        let pts = index * RAMP_FRAMES;
        let timestamp =
            Timestamp::try_new(Some(pts), Some(pts), Some(RAMP_FRAMES)).map_err(|_| {
                OpenError::Source {
                    message: "time".to_owned(),
                }
            })?;
        let data = if index == 5 { vec![0xff] } else { vec![0] };
        let packet = FilePacket::try_new(1, data, timestamp, scale, true).map_err(|_| {
            OpenError::Source {
                message: "packet".to_owned(),
            }
        })?;
        packets.push(packet);
    }
    // The repeat of packet 10 sits right after the first one.
    let repeat = packets.remove(20);
    packets.insert(11, repeat);
    Ok(Box::new(Scripted {
        streams: vec![stream],
        packets,
        cursor: 0,
        cancelled: false,
        lands: true,
        indexed: false,
    }))
}

/// The ramp the reader should return from `from` for `count` frames:
/// silence where packet 5 was refused, the ramp everywhere else.
fn ramp_expected(from: i64, count: i64) -> Vec<f32> {
    (from..from + count)
        .map(|tick| {
            if (5 * RAMP_FRAMES..6 * RAMP_FRAMES).contains(&tick) {
                0.0
            } else {
                ramp_at(tick)
            }
        })
        .collect()
}

#[test]
fn a_refused_audio_packet_is_silence_and_later_sound_keeps_its_time() {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open_ramp);
    readers
        .decoders_mut()
        .register(CodecId::Pcm, open_ramp_decoder);

    // One window across the refused packet and the repeated one.
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let whole = media.audio_from(Micros(0), 7_200).expect("window");
    assert_eq!(whole.as_f32().expect("f32"), &ramp_expected(0, 7_200)[..]);

    // Windows shorter than the hole join on the same times. One ends inside
    // the hole and the next starts there, with no seek.
    for size in [100_i64, 480, 1_000] {
        let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
        let mut joined = Vec::new();
        let mut at = 0_i64;
        while at + size <= 7_200 {
            let pcm = media
                .audio_from(
                    Micros(at * 1_000_000 / 48_000),
                    u32::try_from(size).expect("size"),
                )
                .expect("window");
            joined.extend_from_slice(pcm.as_f32().expect("f32"));
            at += size;
        }
        assert_eq!(joined, ramp_expected(0, at), "windows of {size}");
    }

    // A seek past the hole lands on the asked sample.
    let mut media = readers.open(&fixture("pattern.jpg")).expect("open");
    let later = media.audio_from(Micros(70_000), 960).expect("seek");
    assert_eq!(later.as_f32().expect("f32"), &ramp_expected(3_360, 960)[..]);
}

/// Ten ramp packets at 48 kHz around 3800 valid samples: 600 of priming
/// before them, stated as the stream's edit and trim, and `padding` after.
fn primed(indexed: bool, padding: Option<u64>) -> Result<Box<dyn Demux>, OpenError> {
    let bad = |message: &str| OpenError::Source {
        message: message.to_owned(),
    };
    let scale = Timescale::new(48_000);
    let params = StreamParams::try_audio(StreamCodec::Known(CodecId::Pcm), 48_000, 1, Vec::new())
        .map_err(|_| bad("params"))?;
    let edit = cutlass_container::Edit::try_new(Some(600), 3_800, 1, 1).map_err(|_| bad("edit"))?;
    let stream = Stream::new(
        TrackId::new(1),
        params,
        scale,
        None,
        vec![edit],
        Trim::new(Some(600), padding),
    );
    let mut packets = Vec::new();
    for index in 0..10_i64 {
        let pts = index * RAMP_FRAMES;
        let timestamp =
            Timestamp::try_new(Some(pts), Some(pts), Some(RAMP_FRAMES)).map_err(|_| bad("time"))?;
        packets.push(
            FilePacket::try_new(1, vec![0], timestamp, scale, true).map_err(|_| bad("packet"))?,
        );
    }
    Ok(Box::new(Scripted {
        streams: vec![stream],
        packets,
        cursor: 0,
        cancelled: false,
        lands: true,
        indexed,
    }))
}

fn open_primed(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    primed(true, Some(400))
}

fn open_primed_unindexed(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    primed(false, Some(400))
}

fn open_primed_unpadded(_path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    primed(true, None)
}

fn ramp(from: i64, to: i64) -> Vec<f32> {
    (from..to).map(ramp_at).collect()
}

fn primed_readers(
    open: fn(&Path) -> Result<Box<dyn Demux>, OpenError>,
    decoder: fn(&CodecParams) -> Result<Box<dyn Decoder>, CodecError>,
) -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_script, open);
    readers.decoders_mut().register(CodecId::Pcm, decoder);
    readers
}

/// A decoder that returns the padding after the last valid sample, as the
/// AAC one does, is cut there: the first sample heard is the first valid
/// one and the last is the last valid one, in one window, in joined
/// windows, after a seek, and in the stated duration.
#[test]
fn sound_starts_after_the_priming_and_ends_before_the_stated_padding() {
    let readers = primed_readers(open_primed, open_ramp_decoder);
    let path = fixture("pattern.jpg");
    let scale = Timescale::new(48_000);

    let mut media = readers.open(&path).expect("open");
    assert_eq!(
        media.info().duration,
        Some(ticks_to_micros(3_800, scale).expect("micros"))
    );
    let whole = media.audio_from(Micros(0), 7_200).expect("window");
    assert_eq!(whole.as_f32().expect("f32"), &ramp(600, 4_400)[..]);

    let mut media = readers.open(&path).expect("open");
    let mut joined = Vec::new();
    for window in 0..8_i64 {
        let pcm = media
            .audio_from(Micros(window * 10_000), 480)
            .expect("window");
        joined.extend_from_slice(pcm.as_f32().expect("f32"));
    }
    assert_eq!(joined, ramp(600, 4_400));

    // Sample 3696 of the valid ones: 104 are left.
    let mut media = readers.open(&path).expect("open");
    let tail = media.audio_from(Micros(77_000), 480).expect("seek");
    assert_eq!(tail.as_f32().expect("f32"), &ramp(4_296, 4_400)[..]);

    // Read packet by packet, the priming is the caller's to drop. The
    // padding is still not handed out.
    let mut media = readers.open(&path).expect("open");
    let mut pulled = Vec::new();
    while let Some(ready) = media.pull_audio().expect("pull") {
        pulled.extend_from_slice(ready.pcm.as_f32().expect("f32"));
    }
    assert_eq!(pulled, ramp(0, 4_400));
}

/// The cut needs both the stated padding and an indexed end to count it
/// back from. Without either the stream plays to its last packet.
#[test]
fn sound_with_no_stated_padding_or_no_index_plays_to_its_last_packet() {
    let path = fixture("pattern.jpg");
    for open in [open_primed_unindexed, open_primed_unpadded] {
        let readers = primed_readers(open, open_ramp_decoder);
        let mut media = readers.open(&path).expect("open");
        assert_eq!(
            media.info().duration,
            Some(ticks_to_micros(4_200, Timescale::new(48_000)).expect("micros"))
        );
        let whole = media.audio_from(Micros(0), 7_200).expect("window");
        assert_eq!(whole.as_f32().expect("f32"), &ramp(600, 4_800)[..]);
    }
}

/// A decoder that holds the last packet's sound back, as Media
/// Foundation's AAC decoder does, gives it up at the end of the stream: the
/// last packet is heard in one window, packet by packet, in joined windows
/// and after a seek, and the stated padding is still cut from it. What the
/// drain flushes past the last packet is not heard.
#[test]
fn a_decoder_that_holds_the_last_packet_back_gives_it_up_at_the_end() {
    let path = fixture("pattern.jpg");
    let readers = primed_readers(open_primed_unpadded, open_lagging_decoder);
    let mut media = readers.open(&path).expect("open");
    let whole = media.audio_from(Micros(0), 7_200).expect("window");
    assert_eq!(whole.as_f32().expect("f32"), &ramp(600, 4_800)[..]);
    // A seek back after the drain decodes again from the start.
    let again = media.audio_from(Micros(0), 480).expect("seek back");
    assert_eq!(again.as_f32().expect("f32"), &ramp(600, 1_080)[..]);

    let mut media = readers.open(&path).expect("open");
    let mut pulled = Vec::new();
    while let Some(ready) = media.pull_audio().expect("pull") {
        pulled.extend_from_slice(ready.pcm.as_f32().expect("f32"));
    }
    assert_eq!(pulled, ramp(0, 4_800));

    let readers = primed_readers(open_primed, open_lagging_decoder);
    let mut media = readers.open(&path).expect("open");
    let mut joined = Vec::new();
    for window in 0..8_i64 {
        let pcm = media
            .audio_from(Micros(window * 10_000), 480)
            .expect("window");
        joined.extend_from_slice(pcm.as_f32().expect("f32"));
    }
    assert_eq!(joined, ramp(600, 4_400));
    let mut media = readers.open(&path).expect("open");
    let tail = media.audio_from(Micros(77_000), 480).expect("seek");
    assert_eq!(tail.as_f32().expect("f32"), &ramp(4_296, 4_400)[..]);
}

/// A decoder whose first packet after open or a reset comes out wrong, as
/// a transform codec's does with no packet before it to overlap.
struct Cold(bool);

impl Decoder for Cold {
    fn codec(&self) -> CodecId {
        CodecId::Pcm
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        let cold = std::mem::take(&mut self.0);
        let samples = (0..RAMP_FRAMES)
            .map(|index| {
                if cold {
                    9.0
                } else {
                    ramp_at(packet.pts + index)
                }
            })
            .collect();
        let pcm = cutlass_codec::access::Pcm::from_f32(
            48_000,
            cutlass_codec::access::ChannelLayout::mono(),
            samples,
        )
        .map_err(|_| CodecError::Limit { what: "pcm" })?;
        Ok(vec![Output::Audio(cutlass_decode::AudioOutput {
            pcm,
            pts: packet.pts,
            timescale: packet.timescale,
            skip_leading: 0,
            skip_trailing: 0,
            concealed: false,
        })])
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {
        self.0 = true;
    }
}

fn open_cold_decoder(_params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(Cold(true)))
}

/// A read at the stream's start decodes the priming packets before it, so
/// the decoder is warm for the first valid sample. The priming straddles
/// packet 1: a seek to the packet that holds the first valid sample would
/// hand out that packet cold.
#[test]
fn the_priming_packets_warm_the_decoder_for_the_first_sample() {
    let readers = primed_readers(open_primed, open_cold_decoder);
    let path = fixture("pattern.jpg");
    let mut media = readers.open(&path).expect("open");
    let head = media.audio_from(Micros(0), 960).expect("head");
    assert_eq!(head.as_f32().expect("f32"), &ramp(600, 1_560)[..]);
    // A seek inside the pre-roll's reach of the start does the same.
    let mut media = readers.open(&path).expect("open");
    let near = media.audio_from(Micros(1_000), 480).expect("near");
    assert_eq!(near.as_f32().expect("f32"), &ramp(648, 1_128)[..]);
}

/// A 16-bit WAVEFORMATEXTENSIBLE file with `channels` interleaved channels
/// and `mask` as its `dwChannelMask`.
fn write_extensible_wav(path: &Path, channels: u16, mask: u32, samples: &[i16]) {
    let data_bytes = u32::try_from(samples.len() * 2).expect("wav size");
    let align = channels * 2;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(60 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&40_u32.to_le_bytes());
    bytes.extend_from_slice(&0xFFFE_u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&48_000_u32.to_le_bytes());
    bytes.extend_from_slice(&(48_000 * u32::from(align)).to_le_bytes());
    bytes.extend_from_slice(&align.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(&22_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(&mask.to_le_bytes());
    // KSDATAFORMAT_SUBTYPE_PCM.
    bytes.extend_from_slice(&[
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B,
        0x71,
    ]);
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, bytes).expect("wav");
}

#[test]
fn a_seven_one_wav_reads_in_its_mask_order_and_its_waveform_sees_every_channel() {
    use cutlass_codec::access::{ChannelLayout, StandardLayout};
    let path = std::env::temp_dir().join(format!("cutlass-seven-one-{}", std::process::id()));
    // Sound on the last channel, side right, only.
    let mut samples = Vec::new();
    for frame in 0_i16..64 {
        samples.extend_from_slice(&[
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            if frame % 2 == 0 { 16_384 } else { -16_384 },
        ]);
    }
    write_extensible_wav(&path, 8, 0x63F, &samples);
    let readers = audio_readers();
    let mut media = readers.open(&path).expect("7.1 opens");
    let pcm = media.audio_from(Micros(0), 64).expect("pcm");
    assert_eq!(
        pcm.layout,
        ChannelLayout::standard(StandardLayout::SevenOne)
    );
    let floats = pcm.as_f32().expect("f32");
    assert_eq!(floats.len(), 64 * 8);
    assert!((floats[7] - 16_384.0 / 32_767.0).abs() < 1e-6);

    // A mask naming two speakers for eight channels is not opened as sound.
    write_extensible_wav(&path, 8, 0x3, &samples);
    assert_eq!(readers.open(&path).err(), Some(EngineError::Layout));
    std::fs::remove_file(&path).expect("remove");
}

#[test]
fn an_eight_bit_wav_plays_as_unsigned_samples() {
    let path = std::env::temp_dir().join(format!("cutlass-pcm-eight-{}", std::process::id()));
    // Wave 8-bit PCM is unsigned: 0x80 is silence, 0x00 the most negative.
    write_pcm_wav(&path, 8_000, 8, &[0x80, 0xFF, 0x00, 0xC0]);
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_pcm::register_decoders(readers.decoders_mut());
    let mut media = readers.open(&path).expect("open");
    let pcm = media.audio_from(Micros(0), 4).expect("samples");
    let expected: Vec<f32> = [0_i16, 32_512, -32_768, 16_384]
        .iter()
        .map(|sample| f32::from(*sample) / 32_767.0)
        .collect();
    assert_eq!(pcm.as_f32(), Some(expected.as_slice()));
    std::fs::remove_file(&path).expect("remove");
}

#[test]
fn a_law_and_mu_law_wavs_play_through_the_g711_expansion() {
    for (tag, bytes, expected) in [
        (0x0006_u16, [0xD5_u8, 0x55, 0xAA], [8_i16, -8, 32_256]),
        (0x0007, [0x80, 0x00, 0xFF], [32_124, -32_124, 0]),
    ] {
        let path =
            std::env::temp_dir().join(format!("cutlass-pcm-g711-{tag}-{}", std::process::id()));
        write_pcm_wav(&path, 8_000, 8, &bytes);
        let mut file = std::fs::read(&path).expect("read");
        file[20..22].copy_from_slice(&tag.to_le_bytes());
        std::fs::write(&path, file).expect("tag");
        let mut readers = ReaderFactory::new();
        readers.register_container(cutlass_riff::probe, open_wav);
        cutlass_pcm::register_decoders(readers.decoders_mut());
        let mut media = readers.open(&path).expect("open");
        let pcm = media.audio_from(Micros(0), 3).expect("samples");
        std::fs::remove_file(&path).expect("remove");
        let expected: Vec<f32> = expected
            .iter()
            .map(|sample| f32::from(*sample) / 32_767.0)
            .collect();
        assert_eq!(pcm.as_f32(), Some(expected.as_slice()), "{tag:#06x}");
    }
}

fn audio_readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_pcm::register_decoders(readers.decoders_mut());
    readers
}

#[test]
fn a_stand_in_opens_in_place_of_its_source_and_probing_still_reads_the_source() {
    let factory = factory();
    let source = fixture("pattern.png");
    let proxy = fixture("pattern.jpg");
    let readers = factory.with_stand_ins(std::collections::HashMap::from([(
        source.canonicalize().expect("source"),
        proxy,
    )]));
    assert_eq!(
        readers.open(&source).expect("open").info().streams[0].codec,
        "Jpeg"
    );
    assert_eq!(
        readers.probe(&source).expect("probe").streams[0].codec,
        "Png"
    );
    // The readers it came from, as export keeps them, open the source.
    assert_eq!(
        factory.open(&source).expect("open").info().streams[0].codec,
        "Png"
    );
    // A stand-in no longer on disk leaves the source to open.
    let gone = factory.with_stand_ins(std::collections::HashMap::from([(
        source.clone(),
        fixture("no-such-proxy.mp4"),
    )]));
    assert_eq!(
        gone.open(&source).expect("open").info().streams[0].codec,
        "Png"
    );
}

#[test]
fn a_copy_of_a_stretch_is_read_at_its_place_in_that_stretch() {
    let factory = factory();
    let path = fixture("pattern.jpg");
    let (mut draft, id) = draft_for(&path);
    let segment = &mut draft.tracks[0].segments[0];
    segment.source_range = Some(TimeRange::new(3_000_000, 1_000_000));
    // The copy starts 2 s into the source, so the clip's 3 s is its 1 s.
    let from = crate::open_segment_from(
        &factory,
        &draft,
        &id,
        ClockKind::Export,
        2,
        path.clone(),
        Micros(2_000_000),
    )
    .expect("copy");
    assert_eq!(from.map.source, TimeRange::new(1_000_000, 1_000_000));
    assert_eq!(from.path(), path.as_path());
    let whole = open_segment(&factory, &draft, &id, ClockKind::Export, 2).expect("source");
    assert_eq!(
        from.map.target, whole.map.target,
        "the timeline place stays"
    );
    // A held frame moves with the copy.
    let frozen = {
        let mut held = draft.clone();
        held.materials.videos[0].freeze = Some(cutlass_model::FreezeInfo {
            timestamp: Micros(3_500_000),
            ..cutlass_model::FreezeInfo::default()
        });
        held
    };
    let still = crate::open_segment_from(
        &factory,
        &frozen,
        &id,
        ClockKind::Export,
        2,
        path.clone(),
        Micros(2_000_000),
    );
    let plain = open_segment(&factory, &frozen, &id, ClockKind::Export, 2).expect("frozen");
    let held = plain.map.freeze.expect("a held frame");
    assert_eq!(
        still.expect("frozen copy").map.freeze,
        Some(Micros(held.0 - 2_000_000))
    );
    // A copy that starts after the clip, or no such clip, is refused.
    let late = crate::open_segment_from(
        &factory,
        &draft,
        &id,
        ClockKind::Export,
        2,
        path.clone(),
        Micros(3_000_001),
    );
    assert!(matches!(late, Err(EngineError::Outside)));
    let missing = crate::open_segment_from(
        &factory,
        &draft,
        &SegmentId::new("nope"),
        ClockKind::Export,
        2,
        path,
        Micros(0),
    );
    assert!(matches!(missing, Err(EngineError::MissingSegment)));
}
