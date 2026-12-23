//! A long edit: many short cuts of one recording. A Mac gives an app
//! 256 files to have open at once, so an export has to close the clips it has
//! passed, or it runs out and loses the picture.

#![cfg(test)]
#![cfg(unix)]

use std::fs::File;
use std::path::Path;

use cutlass_codec::{CodecId, ContainerId};
use cutlass_container::{Demux, OpenError, ProbeResult};
use cutlass_encode::EncodeFactory;
use cutlass_eval::{NoFonts, ReaderFactory};
use cutlass_export::{AudioExport, ExportRequest, MovieSources, ProresProfile, write_movie};
use cutlass_model::{
    Draft, FrameRate, MaterialAudio, MaterialColorConfig, MaterialVideo, Micros, Segment,
    TimeRange, Track, TrackType,
};

const SECOND: i64 = 1_000_000;
/// One frame of the export: the cuts are what is tested, not the pictures.
const CUT: i64 = SECOND / 10;
const CUTS: i64 = 150;
const WIDTH: u32 = 854;
const HEIGHT: u32 = 480;

fn source_error(error: &std::io::Error) -> OpenError {
    OpenError::Source {
        message: error.to_string(),
    }
}

fn probe_movie(header: &[u8]) -> ProbeResult {
    if cutlass_isobmff::probe(header) {
        ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 8,
        }
    } else {
        ProbeResult::Refuse { examined: 8 }
    }
}

fn open_movie(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| source_error(&error))?;
    Ok(Box::new(cutlass_isobmff::IsoBmffFile::open(file)?))
}

fn open_wav(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| source_error(&error))?;
    let length = file.metadata().map_err(|error| source_error(&error))?.len();
    Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
}

fn readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_movie, open_movie);
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_mpeg4::register_engine_decoders(readers.decoders_mut());
    cutlass_pcm::register_decoders(readers.decoders_mut());
    readers
}

fn empty(duration: i64) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.duration = Micros(duration);
    draft
}

/// How many files this process has open.
fn open_files() -> usize {
    std::fs::read_dir("/dev/fd").unwrap().count()
}

/// Writes `draft` to `path`, and gives the most files that were open.
fn export(draft: &Draft, audio: Option<AudioExport>, path: &Path) -> usize {
    let mut encoders = EncodeFactory::new();
    cutlass_mpeg4::register_engine_encoders(&mut encoders);
    cutlass_pcm::register_encoders(&mut encoders);
    let sources = MovieSources {
        draft,
        root: None,
        readers: &readers(),
        fonts: &NoFonts,
        renderer: None,
        encoders: &encoders,
    };
    let request = ExportRequest {
        range: TimeRange::new(0, draft.duration.0),
        short_side: HEIGHT,
        codec: CodecId::Mpeg4,
        bitrate: 400_000,
        frame_rate: FrameRate {
            numerator: 10,
            denominator: 1,
        },
        container: ContainerId::Isobmff,
        audio,
        sidecar: None,
        late_by: 0,
        constant_rate: false,
        prores: ProresProfile::Standard,
    };
    let mut most = 0;
    write_movie(&sources, &request, path, &mut |_, _| {
        most = most.max(open_files());
        true
    })
    .unwrap();
    most
}

/// Three seconds of green.
fn green(path: &Path) {
    let mut draft = empty(3 * SECOND);
    draft.materials.material_colors.push(MaterialColorConfig {
        id: "green".into(),
        is_color_clip: true,
        solid_color: "0xFF10A020".to_owned(),
        ..MaterialColorConfig::default()
    });
    let clip = Segment::new("green", "green", TimeRange::new(0, 3 * SECOND));
    draft.tracks[0].segments.push(clip);
    export(&draft, None, path);
}

/// Three seconds of mono 16-bit sound at 48 kHz.
fn steady_wav(path: &Path) {
    let rate = 48_000_u32;
    let data = rate * 2 * 3;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    bytes.extend(std::iter::repeat_n(8_000_i16.to_le_bytes(), 144_000).flatten());
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn an_export_of_many_cuts_keeps_few_files_open() {
    let folder = std::env::temp_dir().join(format!("cutlass-many-clips-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let named = |file: &str| folder.join(file).to_string_lossy().into_owned();
    green(&folder.join("movie.mp4"));
    steady_wav(&folder.join("sound.wav"));

    let mut draft = empty(CUTS * CUT);
    draft.materials.videos.push(MaterialVideo {
        id: "movie".into(),
        kind: "video".to_owned(),
        path: named("movie.mp4"),
        width: WIDTH as i32,
        height: HEIGHT as i32,
        duration: Micros(3 * SECOND),
        ..MaterialVideo::default()
    });
    draft.materials.audios.push(MaterialAudio {
        id: "sound".into(),
        path: named("sound.wav"),
        duration: Micros(3 * SECOND),
        ..MaterialAudio::default()
    });
    let mut pictures = Track::main("pictures");
    let mut sounds = Track::main("sounds");
    sounds.kind = TrackType::Audio;
    for cut in 0..CUTS {
        // Not a clip that runs on from the one before it.
        let source = TimeRange::new(cut * 7 % 25 * CUT, CUT);
        for (row, material) in [(&mut pictures, "movie"), (&mut sounds, "sound")] {
            let id = format!("{material}-{cut}");
            let mut clip = Segment::new(id.as_str(), material, TimeRange::new(cut * CUT, CUT));
            clip.source_range = Some(source.clone());
            row.segments.push(clip);
        }
    }
    draft.tracks = vec![pictures, sounds];

    let before = open_files();
    let audio = AudioExport {
        codec: CodecId::Pcm,
        bitrate: 0,
        sample_rate: 48_000,
        channels: 2,
        ceiling: None,
        loudness: None,
    };
    let most = export(&draft, Some(audio), &folder.join("out.mp4"));
    println!("{before} files open before the export, {most} at most in it");
    assert!(most > before, "the clips' files were not counted");
    assert!(most < before + 96, "{most} files open, {before} before");
    std::fs::remove_dir_all(&folder).unwrap();
}
