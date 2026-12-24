//! Write a range as a movie file on disk.
//!
//! The file is written beside its destination under a hidden part name and
//! moved there only once it is finished, so a stopped or failed export
//! leaves nothing behind. Every app calls this; each picks its own sizes,
//! bitrates and encoders.
//!
//! An MP4, MOV or M4A file is written as [`MovieLayout`] says. By default
//! its index comes before its media, and while it is being written the part
//! file is a fragmented movie: if the process dies, the part file is still
//! there and plays up to the last fragment written, about a second before
//! the end.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use cutlass_avi::AviMux;
use cutlass_caf::CafMux;
use cutlass_codec::ContainerId;
use cutlass_container::Mux;
use cutlass_encode::EncodeFactory;
use cutlass_eval::{Fonts, ReaderFactory};
use cutlass_flac_container::FlacMux;
use cutlass_isobmff::{FileBrand, MovieFile, Mp4Mux, Mp4Options};
use cutlass_matroska::MatroskaMux;
use cutlass_model::{COVER_FILE, Draft};
use cutlass_mp3_container::Mp3Mux;
use cutlass_mpegts::packet::PacketSize;
use cutlass_mpegts::{MuxOptions, TsMux};
use cutlass_ogg::OggMux;
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_riff::WavMux;
use cutlass_still::StillMux;

use cutlass_codec::CodecId;

use crate::config::DEFAULT_CEILING;
use crate::place::put_in_place;
use crate::run::export_sound;
use crate::{AudioExport, ExportError, ExportRequest, ExportResult, ExportRun, export, file_audio};

/// Stereo AAC at 48 kHz, the sound a movie carries unless asked otherwise,
/// held under [`DEFAULT_CEILING`] by the limiter and left at its own
/// loudness.
pub const MOVIE_SOUND: AudioExport = AudioExport {
    codec: CodecId::Aac,
    bitrate: 192_000,
    sample_rate: 48_000,
    channels: 2,
    ceiling: Some(DEFAULT_CEILING),
    loudness: None,
};

/// Bits a second for an H.264 picture `short_side` pixels on its short
/// side: about what a phone's own camera records at that size.
#[must_use]
pub fn video_bitrate(short_side: u32) -> u32 {
    match short_side {
        0..=720 => 6_000_000,
        721..=1080 => 12_000_000,
        _ => 40_000_000,
    }
}

/// What a movie export reads, draws and encodes with.
pub struct MovieSources<'a> {
    pub draft: &'a Draft,
    /// Project folder for a relative media path.
    pub root: Option<&'a Path>,
    pub readers: &'a ReaderFactory,
    pub fonts: &'a dyn Fonts,
    /// The preview's GPU, so effect clips are in the file. `None` draws on
    /// the CPU without them.
    pub renderer: Option<&'a Renderer>,
    pub encoders: &'a EncodeFactory,
}

/// How an MP4, MOV or M4A file is laid out. Other containers ignore it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MovieLayout {
    /// The index before the media, so a player or a browser starts on the
    /// first bytes. The media is moved up once at the end of the export,
    /// which reads and writes the file one more time.
    pub fast_start: bool,
    /// Write fragments during the export and make them a normal movie at
    /// the end, so a part file left by a crash still plays.
    pub recoverable: bool,
}

impl Default for MovieLayout {
    /// Both on.
    fn default() -> Self {
        Self {
            fast_start: true,
            recoverable: true,
        }
    }
}

impl MovieLayout {
    /// The muxer's options for a file of `brand`, created now.
    fn options(self, brand: FileBrand) -> Mp4Options {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .map(|since| since.as_secs());
        Mp4Options {
            brand,
            fast_start: self.fast_start,
            recoverable: self.recoverable,
            creation_time: now,
        }
    }
}

/// The part file, created or emptied, open for writing and for the reading
/// a muxer does when it moves what it wrote.
fn create(part: &Path) -> Result<BufWriter<File>, ExportError> {
    // Made new, so a link left at the hidden name is not written through.
    cutlass_files::create_fresh(part)
        .map(BufWriter::new)
        .map_err(file)
}

/// The hidden file a movie is written to before it is moved into place.
#[must_use]
pub fn part_path(destination: &Path) -> Option<PathBuf> {
    let name = destination.file_name()?.to_str()?;
    if name.is_empty() {
        return None;
    }
    Some(destination.with_file_name(format!(".{name}.part")))
}

/// Write `request` to `destination` as an MP4, or a QuickTime movie when
/// the destination ends in `.mov`; as an AVI when the request's container
/// is [`ContainerId::Avi`]; as Matroska for [`ContainerId::Matroska`], WebM
/// when the destination ends in `.webm`; or as an MPEG transport stream for
/// [`ContainerId::MpegTs`], M2TS when the destination ends in `.m2ts` or
/// `.mts`. A draft with a cover gives an MP4, MOV or Matroska file its
/// [`COVER_FILE`] as cover art; WebM, AVI and transport streams have none.
/// A caption sidecar the request asks for
/// is written in the same folder. `progress` hears the frames done and the
/// frames in all after each picture, and stops the export by returning
/// false. Clip sound is each clip's file, mixed as in playback. An MP4 or
/// MOV file has the default [`MovieLayout`].
pub fn write_movie(
    sources: &MovieSources<'_>,
    request: &ExportRequest,
    destination: &Path,
    progress: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<ExportResult, ExportError> {
    write_movie_with(
        sources,
        request,
        destination,
        MovieLayout::default(),
        progress,
    )
}

/// [`write_movie`] with the MP4 or MOV file laid out as `layout` says.
pub fn write_movie_with(
    sources: &MovieSources<'_>,
    request: &ExportRequest,
    destination: &Path,
    layout: MovieLayout,
    progress: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<ExportResult, ExportError> {
    if !matches!(
        request.container,
        ContainerId::Isobmff | ContainerId::Avi | ContainerId::Matroska | ContainerId::MpegTs
    ) {
        return Err(ExportError::Container);
    }
    let part = part_path(destination).ok_or(ExportError::Path)?;
    let written = write_part(sources, request, &part, layout, progress);
    if written.is_err() {
        let _ = fs::remove_file(&part);
    }
    let result = written?;
    put_in_place(&part, destination)?;
    Ok(result)
}

fn write_part(
    sources: &MovieSources<'_>,
    request: &ExportRequest,
    part: &Path,
    layout: MovieLayout,
    progress: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<ExportResult, ExportError> {
    let out = create(part)?;
    let (result, out) = match request.container {
        ContainerId::Avi => {
            let mut mux = AviMux::new(out);
            let result = run_movie(sources, request, part, progress, &mut mux)?;
            (result, mux.into_writer().map_err(ExportError::Mux)?)
        }
        ContainerId::MpegTs => {
            // The encoders report presentation times only; a transport stream
            // needs real decode times, so the muxer derives them.
            let packet_size = if has_extension(part, &["m2ts", "mts"]) {
                PacketSize::M2ts
            } else {
                PacketSize::Ts
            };
            let mut mux = TsMux::with_options(
                out,
                MuxOptions {
                    packet_size,
                    derive_decode_times: true,
                    ..MuxOptions::default()
                },
            );
            let result = run_movie(sources, request, part, progress, &mut mux)?;
            (result, mux.into_inner())
        }
        ContainerId::Matroska => {
            let mut mux = if has_extension(part, &["webm"]) {
                // WebM has no attachments, so no cover.
                MatroskaMux::webm(out)
            } else {
                let mut mux = MatroskaMux::new(out);
                if let Some(jpeg) = cover(sources) {
                    // A cover the muxer refuses is left out.
                    let _ = mux.set_cover_art(jpeg);
                }
                mux
            };
            let result = run_movie(sources, request, part, progress, &mut mux)?;
            (result, mux.into_writer().map_err(ExportError::Mux)?)
        }
        _ => {
            let brand = if has_extension(part, &["mov"]) {
                FileBrand::Mov
            } else {
                FileBrand::Mp4
            };
            let mut mux = Mp4Mux::with_options(MovieFile::new(out), layout.options(brand));
            if let Some(jpeg) = cover(sources) {
                // A cover the muxer refuses is left out.
                let _ = mux.set_cover_art(jpeg);
            }
            let result = run_movie(sources, request, part, progress, &mut mux)?;
            let out = mux.into_writer().map_err(ExportError::Mux)?;
            (result, out.into_inner())
        }
    };
    finish(out)?;
    Ok(result)
}

/// Write only the timeline's sound over `request.range` to `destination`:
/// AAC, ALAC, AC-3, or E-AC-3 in an M4A file, PCM in a WAV file, FLAC in a
/// FLAC file, MP3 in an MP3 file, Opus in an Ogg (`.opus`) file, or Vorbis
/// in an Ogg (`.ogg`) file, as `request.audio` names. Any of them but
/// Vorbis also goes in a CAF file when `request.container` asks for one.
/// An M4A carries the draft's cover as cover art, as a movie does, and has
/// the default [`MovieLayout`].
/// The file is written beside its destination and moved there when done.
pub fn write_sound(
    sources: &MovieSources<'_>,
    request: &ExportRequest,
    destination: &Path,
    progress: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<(), ExportError> {
    let codec = request
        .audio
        .as_ref()
        .ok_or(ExportError::AudioLayout)?
        .codec;
    let part = part_path(destination).ok_or(ExportError::Path)?;
    let audio = file_audio(sources.readers, sources.draft, sources.root);
    let written = (|| {
        let out = create(&part)?;
        let out = match (codec, request.container) {
            (CodecId::Aac | CodecId::Alac | CodecId::Ac3 | CodecId::Eac3, ContainerId::Isobmff) => {
                let options = MovieLayout::default().options(FileBrand::M4a);
                let mut mux = Mp4Mux::with_options(MovieFile::new(out), options);
                if let Some(jpeg) = cover(sources) {
                    // A cover the muxer refuses is left out.
                    let _ = mux.set_cover_art(jpeg);
                }
                export_sound(
                    sources.draft,
                    request,
                    sources.encoders,
                    &mut mux,
                    audio,
                    Some(progress),
                )?;
                mux.into_writer().map_err(ExportError::Mux)?.into_inner()
            }
            (CodecId::Pcm, ContainerId::Riff) => {
                let mut mux = WavMux::new(out);
                export_sound(
                    sources.draft,
                    request,
                    sources.encoders,
                    &mut mux,
                    audio,
                    Some(progress),
                )?;
                mux.into_inner()
            }
            (CodecId::Flac, ContainerId::Flac) => {
                let mut mux = FlacMux::new(out);
                export_sound(
                    sources.draft,
                    request,
                    sources.encoders,
                    &mut mux,
                    audio,
                    Some(progress),
                )?;
                mux.into_inner()
            }
            (CodecId::Mp3, ContainerId::Mp3) => {
                let mut mux = Mp3Mux::new(out);
                export_sound(
                    sources.draft,
                    request,
                    sources.encoders,
                    &mut mux,
                    audio,
                    Some(progress),
                )?;
                mux.into_inner()
                    .map_err(|error| ExportError::File(error.to_string()))?
            }
            (CodecId::Opus, ContainerId::Ogg) | (CodecId::Vorbis, ContainerId::Ogg) => {
                let mut mux = OggMux::new(out);
                export_sound(
                    sources.draft,
                    request,
                    sources.encoders,
                    &mut mux,
                    audio,
                    Some(progress),
                )?;
                mux.into_inner()
            }
            (
                CodecId::Pcm
                | CodecId::Aac
                | CodecId::Alac
                | CodecId::Flac
                | CodecId::Opus
                | CodecId::Mp3
                | CodecId::Ac3
                | CodecId::Eac3,
                ContainerId::Caf,
            ) => {
                let mut mux = CafMux::new(out);
                export_sound(
                    sources.draft,
                    request,
                    sources.encoders,
                    &mut mux,
                    audio,
                    Some(progress),
                )?;
                mux.into_inner()
            }
            _ => return Err(ExportError::Container),
        };
        finish(out)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&part);
    }
    written?;
    put_in_place(&part, destination)
}

/// Write `request` to `destination` as an animated GIF or WebP. `looped`
/// plays it over and over; otherwise it plays once. The picture codec must
/// be GIF or WebP, the container the still one, and there is no sound.
pub fn write_animation(
    sources: &MovieSources<'_>,
    request: &ExportRequest,
    looped: bool,
    destination: &Path,
    progress: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<ExportResult, ExportError> {
    if !matches!(request.codec, CodecId::Gif | CodecId::Webp)
        || request.container != ContainerId::Still
        || request.audio.is_some()
    {
        return Err(ExportError::Container);
    }
    let part = part_path(destination).ok_or(ExportError::Path)?;
    let mut mux = StillMux::new();
    if looped {
        mux.set_loop_count(0);
    }
    let mut device = SoftwareDevice::new();
    let written = export(
        ExportRun {
            draft: sources.draft,
            device: &mut device,
            request,
            factory: sources.encoders,
            readers: sources.readers,
            mux: &mut mux,
            destination: None,
            root: sources.root,
            fonts: sources.fonts,
            renderer: sources.renderer,
            progress: Some(progress),
        },
        file_audio(sources.readers, sources.draft, sources.root),
    )
    .and_then(|result| {
        let bytes = mux.bytes().ok_or(ExportError::Container)?;
        let mut out = create(&part)?;
        out.write_all(bytes).map_err(file)?;
        finish(out)?;
        Ok(result)
    });
    if written.is_err() {
        let _ = fs::remove_file(&part);
    }
    let result = written?;
    put_in_place(&part, destination)?;
    Ok(result)
}

fn finish(mut writer: BufWriter<File>) -> Result<(), ExportError> {
    writer.flush().map_err(file)?;
    writer
        .into_inner()
        .map_err(|error| file(error.into_error()))?
        .sync_all()
        .map_err(file)
}

/// Encodes the movie into `mux`, whatever its family.
fn run_movie<M: Mux>(
    sources: &MovieSources<'_>,
    request: &ExportRequest,
    part: &Path,
    progress: &mut dyn FnMut(u64, u64) -> bool,
    mux: &mut M,
) -> Result<ExportResult, ExportError> {
    let mut device = SoftwareDevice::new();
    export(
        ExportRun {
            draft: sources.draft,
            device: &mut device,
            request,
            factory: sources.encoders,
            readers: sources.readers,
            mux,
            // A caption file goes beside the movie.
            destination: request.sidecar.as_ref().and(part.parent()),
            root: sources.root,
            fonts: sources.fonts,
            renderer: sources.renderer,
            progress: Some(progress),
        },
        file_audio(sources.readers, sources.draft, sources.root),
    )
}

/// The project's cover picture, for an MP4, MOV, M4A or Matroska file to
/// carry: [`COVER_FILE`] in the project folder, when the draft has a cover.
/// A file that is missing or cannot be read gives none, and the export goes
/// on without it.
fn cover(sources: &MovieSources<'_>) -> Option<Vec<u8>> {
    sources.draft.cover.as_ref()?;
    fs::read(sources.root?.join(COVER_FILE)).ok()
}

/// Whether the part file's movie name ends in one of `extensions`.
fn has_extension(part: &Path, extensions: &[&str]) -> bool {
    part.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_suffix(".part"))
        .and_then(|name| name.rsplit_once('.'))
        .is_some_and(|(_, extension)| {
            extensions
                .iter()
                .any(|wanted| extension.eq_ignore_ascii_case(wanted))
        })
}

fn file(error: std::io::Error) -> ExportError {
    ExportError::File(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use cutlass_codec::{CodecId, ContainerId};
    use cutlass_encode::EncodeFactory;
    use cutlass_eval::{NoFonts, ReaderFactory};
    use cutlass_model::{Draft, FrameRate, TimeRange};

    use super::{MovieSources, has_extension, part_path, write_animation, write_sound};
    use crate::{AudioExport, ExportRequest};

    fn sound_request(codec: CodecId, container: ContainerId) -> ExportRequest {
        ExportRequest {
            range: TimeRange::new(0, 500_000),
            short_side: 0,
            codec,
            bitrate: 0,
            frame_rate: FrameRate::FPS_30,
            container,
            audio: Some(AudioExport {
                codec,
                bitrate: 128_000,
                // Opus is coded at 48 kHz.
                sample_rate: if codec == CodecId::Opus {
                    48_000
                } else {
                    44_100
                },
                channels: 2,
                ceiling: None,
                loudness: None,
            }),
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: crate::ProresProfile::Standard,
        }
    }

    fn written(codec: CodecId, container: ContainerId, name: &str) -> (PathBuf, Vec<u8>) {
        // Tests run in parallel, and two may write the same file name.
        let dir = std::env::temp_dir().join(format!(
            "cutlass-sound-{}-{codec:?}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut encoders = EncodeFactory::new();
        cutlass_aac::register_encoders(&mut encoders);
        cutlass_alac::register_encoders(&mut encoders);
        cutlass_pcm::register_encoders(&mut encoders);
        cutlass_flac::register_encoders(&mut encoders);
        cutlass_mp3::register_encoders(&mut encoders);
        cutlass_opus::register_encoders(&mut encoders);
        cutlass_ac3::register_encoders(&mut encoders);
        cutlass_vorbis::register_encoders(&mut encoders);
        let draft = Draft::empty("D");
        let readers = ReaderFactory::new();
        let sources = MovieSources {
            draft: &draft,
            root: None,
            readers: &readers,
            fonts: &NoFonts,
            renderer: None,
            encoders: &encoders,
        };
        let path = dir.join(name);
        let mut calls = 0;
        write_sound(
            &sources,
            &sound_request(codec, container),
            &path,
            &mut |done, total| {
                calls += 1;
                done <= total
            },
        )
        .unwrap();
        assert!(calls > 0);
        assert!(!part_path(&path).unwrap().exists());
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        (path, bytes)
    }

    #[test]
    fn sound_alone_writes_an_m4a_a_wav_a_flac_or_an_mp3() {
        let (_, m4a) = written(CodecId::Aac, ContainerId::Isobmff, "cut.m4a");
        assert_eq!(&m4a[4..12], b"ftypM4A ");
        let (_, wav) = written(CodecId::Pcm, ContainerId::Riff, "cut.wav");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let (_, flac) = written(CodecId::Flac, ContainerId::Flac, "cut.flac");
        assert_eq!(&flac[..4], b"fLaC");
        let length = flac.len() as u64;
        let demux =
            cutlass_flac_container::FlacDemux::open(std::io::Cursor::new(flac), length).unwrap();
        let info = demux.stream_info();
        assert_eq!((info.bits, info.channels), (16, 2));
        assert!(info.total_samples > 0, "streaminfo written back at finish");
        assert_ne!(info.md5, [0; 16]);
        let (_, mp3) = written(CodecId::Mp3, ContainerId::Mp3, "cut.mp3");
        // Apple's gapless comment in an ID3v2 tag, then the first frame:
        // the Info tag (constant bitrate) with the LAME delay and padding.
        assert_eq!(&mp3[..3], b"ID3");
        let size = mp3[6..10]
            .iter()
            .fold(0usize, |size, byte| (size << 7) | usize::from(*byte));
        let frame = 10 + size;
        assert_eq!(&mp3[frame..frame + 2], &[0xFF, 0xFB], "MPEG-1 Layer III");
        let at = frame + 4 + 32;
        assert_eq!(&mp3[at..at + 4], b"Info");
        let packed = u32::from_be_bytes([0, mp3[at + 141], mp3[at + 142], mp3[at + 143]]);
        assert_eq!(packed >> 12, cutlass_mp3::ENCODER_DELAY);
        let padding = packed & 0xFFF;
        let frames = u32::from_be_bytes([mp3[at + 8], mp3[at + 9], mp3[at + 10], mp3[at + 11]]);
        // Half a second at 44.1 kHz.
        assert_eq!(frames * 1152 - cutlass_mp3::ENCODER_DELAY - padding, 22_050);
    }

    #[test]
    fn sound_alone_writes_ac3_and_eac3_and_reopens() {
        use cutlass_codec::StreamCodec;
        use cutlass_container::Demux;
        use cutlass_decode::{ChannelLayout, CodecParams, Decoder, Output, Packet as AudioPacket};

        for codec in [CodecId::Ac3, CodecId::Eac3] {
            let (_, bytes) = written(codec, ContainerId::Isobmff, "cut.m4a");
            let mut file =
                cutlass_isobmff::IsoBmffFile::open(std::io::Cursor::new(bytes)).expect("open");
            let streams = Demux::streams(&file);
            assert_eq!(streams[0].params().codec(), &StreamCodec::Known(codec));
            assert!(!streams[0].params().extradata().is_empty());
            let stored = Demux::read_packet(&mut file)
                .expect("read")
                .expect("packet");
            assert_eq!(&stored.bytes()[..2], &[0x0B, 0x77]);
            let mut decoder = cutlass_ac3::Ac3Decoder::open(&CodecParams::audio(
                codec,
                44_100,
                ChannelLayout::stereo(),
            ))
            .expect("decoder");
            let duration = stored.timestamp().duration().expect("duration");
            let packet = AudioPacket::audio(stored.bytes().to_vec(), 0, duration, 44_100);
            let decoded = decoder.push(&packet).expect("decode");
            assert!(
                decoded
                    .iter()
                    .any(|output| matches!(output, Output::Audio(_)))
            );
        }
    }

    #[test]
    fn sound_alone_writes_a_lossless_m4a() {
        let (_, m4a) = written(CodecId::Alac, ContainerId::Isobmff, "lossless.m4a");
        assert_eq!(&m4a[4..12], b"ftypM4A ");
        let file = cutlass_isobmff::IsoBmffFile::open(std::io::Cursor::new(m4a)).unwrap();
        let streams = cutlass_container::Demux::streams(&file);
        let params = streams[0].params();
        assert_eq!(
            params.codec(),
            &cutlass_codec::StreamCodec::Known(CodecId::Alac)
        );
        assert_eq!(params.channels(), Some(2));
        assert_eq!(params.sample_rate(), Some(44_100));
        // The cookie: 24-bit, as the float mix is kept.
        assert_eq!(params.extradata()[5], 24);
    }

    /// Half a second of sound in CAF from each encoder: the codec and its
    /// configuration come back, and the priming, valid and remainder frames
    /// add up to the packets, with half a second valid.
    #[test]
    fn sound_alone_writes_caf() {
        use cutlass_codec::StreamCodec;
        use cutlass_container::Demux;

        for codec in [
            CodecId::Pcm,
            CodecId::Aac,
            CodecId::Alac,
            CodecId::Flac,
            CodecId::Opus,
            CodecId::Mp3,
            CodecId::Ac3,
            CodecId::Eac3,
        ] {
            let (_, bytes) = written(codec, ContainerId::Caf, "cut.caf");
            assert_eq!(&bytes[..4], b"caff", "{codec:?}");
            let length = bytes.len() as u64;
            let mut demux =
                cutlass_caf::CafDemux::open(std::io::Cursor::new(bytes), length).expect("open");
            let stream = demux.streams()[0].clone();
            assert_eq!(stream.params().codec(), &StreamCodec::Known(codec));
            let rate = stream.timescale().ticks_per_second();
            let mut ticks = 0;
            while let Some(packet) = demux.read_packet().expect("read") {
                ticks += packet.timestamp().duration().expect("duration");
            }
            let total = u64::try_from(ticks).expect("ticks");
            assert_eq!(demux.total_frames(), Some(total), "{codec:?}");
            let valid = match demux.packet_table() {
                Some(table) => {
                    let sum = table.valid_frames
                        + u64::from(table.priming_frames)
                        + u64::from(table.remainder_frames);
                    assert_eq!(sum, total, "{codec:?}");
                    table.valid_frames
                }
                None => total,
            };
            assert_eq!(valid, u64::from(rate / 2), "{codec:?} valid frames");
            match codec {
                CodecId::Aac => assert_eq!(stream.trim().encoder_delay(), Some(1024)),
                CodecId::Flac => {
                    // The STREAMINFO written back at finish counts the samples.
                    let info = stream.params().extradata();
                    let samples = u64::from(info[13] & 0x0F) << 32
                        | u64::from(u32::from_be_bytes([info[14], info[15], info[16], info[17]]));
                    assert_eq!(samples, 22_050);
                }
                CodecId::Alac => assert_eq!(stream.params().extradata()[5], 24),
                _ => {}
            }
        }
    }

    /// Half a second of Opus in Ogg: the head, the tags, and audio pages
    /// whose last granule is the pre-skip plus exactly half a second.
    #[test]
    fn sound_alone_writes_an_opus_file() {
        let (_, opus) = written(CodecId::Opus, ContainerId::Ogg, "cut.opus");
        assert_eq!(&opus[..4], b"OggS");
        assert_eq!(&opus[28..36], b"OpusHead");
        let length = opus.len() as u64;
        let mut demux = cutlass_ogg::OggDemux::open(std::io::Cursor::new(opus), length).unwrap();
        let stream = cutlass_container::Demux::streams(&demux)[0].clone();
        let pre_skip = stream.trim().encoder_delay().unwrap();
        assert_eq!(stream.edits()[0].duration(), 24_000);
        let mut ticks = 0;
        while let Some(packet) = cutlass_container::Demux::read_packet(&mut demux).unwrap() {
            ticks += packet.timestamp().duration().unwrap();
        }
        assert_eq!(u64::try_from(ticks).unwrap(), pre_skip + 24_000);
    }

    /// Half a second of silence as Vorbis. Reopening it yields that half
    /// second, and nothing before the first sample.
    #[test]
    fn sound_alone_writes_a_vorbis_file() {
        let (_, ogg) = written(CodecId::Vorbis, ContainerId::Ogg, "cut.ogg");
        assert_eq!(&ogg[..4], b"OggS");
        let length = ogg.len() as u64;
        let mut demux = cutlass_ogg::OggDemux::open(std::io::Cursor::new(ogg), length).unwrap();
        let stream = cutlass_container::Demux::streams(&demux)[0].clone();
        assert_eq!(
            stream.params().codec(),
            &cutlass_codec::StreamCodec::Known(CodecId::Vorbis)
        );
        assert_eq!(stream.edits()[0].duration(), 22_050);
        let mut decoder =
            cutlass_vorbis::VorbisDecoder::from_config(stream.params().extradata()).unwrap();
        let mut samples = Vec::new();
        while let Some(packet) = cutlass_container::Demux::read_packet(&mut demux).unwrap() {
            let decoded = decoder.decode(packet.bytes()).unwrap();
            let keep = usize::try_from(packet.timestamp().duration().unwrap()).unwrap() * 2;
            samples.extend(decoded.into_iter().take(keep));
        }
        assert_eq!(samples.len(), 22_050 * 2);
        assert!(samples.iter().all(|sample| sample.abs() < 1e-3));
    }

    #[test]
    fn a_gif_export_writes_a_looping_animation() {
        let dir = std::env::temp_dir().join(format!("cutlass-gif-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut encoders = EncodeFactory::new();
        cutlass_gif::register_encoders(&mut encoders);
        let mut draft = Draft::empty("D");
        draft.duration = cutlass_model::Micros(1_000_000);
        let readers = ReaderFactory::new();
        let sources = MovieSources {
            draft: &draft,
            root: None,
            readers: &readers,
            fonts: &NoFonts,
            renderer: None,
            encoders: &encoders,
        };
        let request = ExportRequest {
            range: TimeRange::new(0, 400_000),
            short_side: 240,
            codec: CodecId::Gif,
            bitrate: 0,
            frame_rate: FrameRate {
                numerator: 10,
                denominator: 1,
            },
            container: ContainerId::Still,
            audio: None,
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: crate::ProresProfile::Standard,
        };
        let path = dir.join("cut.gif");
        // A link left at the hidden name is not written through.
        let mine = dir.join("mine");
        std::fs::write(&mine, b"mine").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&mine, part_path(&path).unwrap()).unwrap();
        let result = write_animation(&sources, &request, true, &path, &mut |_, _| true).unwrap();
        assert_eq!(result.frames.len(), 4);
        assert_eq!(std::fs::read(&mine).unwrap(), b"mine");
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        assert!(bytes.windows(11).any(|w| w == b"NETSCAPE2.0"));
        assert_eq!(bytes.last(), Some(&0x3B));
        let mut sound = request.clone();
        sound.audio = Some(crate::MOVIE_SOUND);
        assert!(write_animation(&sources, &sound, false, &path, &mut |_, _| true).is_err());
    }

    #[test]
    fn a_webp_export_writes_an_animation_the_still_container_reopens() {
        use cutlass_container::{Demux, Input};
        use cutlass_decode::Decoder;

        let dir = std::env::temp_dir().join(format!("cutlass-webp-anim-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut encoders = EncodeFactory::new();
        cutlass_webp::register_encoders(&mut encoders);
        let mut draft = Draft::empty("D");
        draft.duration = cutlass_model::Micros(1_000_000);
        let readers = ReaderFactory::new();
        let sources = MovieSources {
            draft: &draft,
            root: None,
            readers: &readers,
            fonts: &NoFonts,
            renderer: None,
            encoders: &encoders,
        };
        let request = ExportRequest {
            range: TimeRange::new(0, 400_000),
            short_side: 240,
            codec: CodecId::Webp,
            bitrate: 0,
            frame_rate: FrameRate {
                numerator: 10,
                denominator: 1,
            },
            container: ContainerId::Still,
            audio: None,
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: crate::ProresProfile::Standard,
        };
        let path = dir.join("cut.webp");
        let result = write_animation(&sources, &request, true, &path, &mut |_, _| true).unwrap();
        assert_eq!(result.frames.len(), 4);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            (&bytes[..4], &bytes[8..16]),
            (&b"RIFF"[..], &b"WEBPVP8X"[..])
        );
        let riff = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        assert_eq!(riff + 8, bytes.len());
        assert_eq!(bytes.windows(4).filter(|w| w == b"ANMF").count(), 4);

        // Reopened through the still container, every frame decodes to
        // the whole canvas.
        let length = bytes.len() as u64;
        let mut demux = cutlass_still::StillDemux::open(Input::random(
            std::io::Cursor::new(bytes),
            length,
            cutlass_still::still_limits(),
        ))
        .unwrap();
        let params = cutlass_decode::CodecParams::video(CodecId::Webp, 0, 0);
        let mut decoder = cutlass_webp::WebpDecoder::open(&params).unwrap();
        let mut frames = 0;
        while let Some(packet) = demux.read_packet().unwrap() {
            let packet = cutlass_decode::Packet::video(packet.into_bytes(), 0, 0, 0, true);
            for picture in decoder.decode_picture(&packet).unwrap() {
                assert_eq!(picture.image.height, 240);
                frames += 1;
            }
        }
        assert_eq!(frames, 4);
    }

    #[test]
    fn a_mov_destination_names_a_quicktime_movie() {
        assert!(has_extension(Path::new("/films/.cut.MOV.part"), &["mov"]));
        assert!(!has_extension(Path::new("/films/.cut.mp4.part"), &["mov"]));
        assert!(has_extension(
            Path::new("/films/.cut.m2ts.part"),
            &["m2ts", "mts"]
        ));
    }

    /// H.264 and MPEG-4 Visual with B-VOPs written as TS and M2TS: the
    /// encoders give presentation times only, and the transport stream
    /// reads back with decode times that rise and come no later than each
    /// picture, every picture once at its own time, and FFmpeg decodes it
    /// without a complaint.
    #[test]
    fn a_transport_stream_movie_reads_back_with_decode_times() {
        use cutlass_container::Demux;

        let dir = std::env::temp_dir().join(format!("cutlass-ts-movie-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let draft = two_colours();
        let readers = ReaderFactory::new();
        let ffmpeg = oracle("ffmpeg");
        for codec in [CodecId::H264, CodecId::Mpeg4] {
            let mut encoders = EncodeFactory::new();
            if codec == CodecId::H264 {
                cutlass_h264::register_encoders(&mut encoders);
            } else {
                encoders.register_video(CodecId::Mpeg4, advanced_simple);
            }
            let request = ExportRequest {
                range: TimeRange::new(0, 333_334),
                short_side: 480,
                codec,
                bitrate: 400_000,
                frame_rate: FrameRate::FPS_30,
                container: ContainerId::MpegTs,
                audio: None,
                sidecar: None,
                late_by: 0,
                constant_rate: false,
                prores: crate::ProresProfile::Standard,
            };
            let sources = MovieSources {
                draft: &draft,
                root: None,
                readers: &readers,
                fonts: &NoFonts,
                renderer: None,
                encoders: &encoders,
            };
            for name in ["cut.ts", "cut.m2ts"] {
                let name = format!("{codec:?}-{name}");
                let path = dir.join(&name);
                let result =
                    super::write_movie(&sources, &request, &path, &mut |_, _| true).unwrap();
                assert_eq!(result.frames.len(), 10, "{name}");
                let file = std::fs::File::open(&path).unwrap();
                let length = file.metadata().unwrap().len();
                let mut demux = cutlass_mpegts::TsDemux::open(file, length).unwrap();
                let m2ts = demux.packet_size() == cutlass_mpegts::packet::PacketSize::M2ts;
                assert_eq!(m2ts, name.ends_with(".m2ts"), "{name}");
                let mut times = Vec::new();
                while let Some(packet) = demux.read_packet().unwrap() {
                    let time = packet.timestamp();
                    times.push((time.decode().unwrap(), time.presentation().unwrap()));
                }
                assert_eq!(times.len(), 10, "{name}");
                assert!(
                    times.iter().all(|(dts, pts)| dts <= pts),
                    "{name}: {times:?}"
                );
                assert!(
                    times.windows(2).all(|pair| pair[0].0 < pair[1].0),
                    "{name}: {times:?}"
                );
                let reordered = times.windows(2).any(|pair| pair[1].1 < pair[0].1);
                if codec == CodecId::Mpeg4 {
                    assert!(reordered, "{name}: no B-VOP came out of order");
                }
                let mut shown: Vec<i64> = times.iter().map(|time| time.1).collect();
                shown.sort_unstable();
                let first = shown[0];
                let steps: Vec<i64> = shown.iter().map(|pts| pts - first).collect();
                assert_eq!(
                    steps,
                    (0..10).map(|i| i * 3000).collect::<Vec<_>>(),
                    "{name}"
                );
                if let Some(ffmpeg) = &ffmpeg {
                    let out = std::process::Command::new(ffmpeg)
                        .args(["-v", "error", "-nostdin", "-i"])
                        .arg(&path)
                        .args(["-f", "null", "-"])
                        .output()
                        .unwrap();
                    assert!(out.status.success(), "{name}");
                    assert!(
                        out.stderr.is_empty(),
                        "{name}: {}",
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
                if let Some(ffprobe) = oracle("ffprobe") {
                    assert_eq!(probed_pictures(&ffprobe, &path).len(), 10, "{name}");
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A 16 by 16 red JPEG, as the project's cover picture.
    fn red_jpeg() -> Vec<u8> {
        let pixels: Vec<u8> = [255, 0, 0].repeat(16 * 16);
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode(&pixels, 16, 16, image::ExtendedColorType::Rgb8)
            .unwrap();
        jpeg
    }

    /// `ffprobe`'s streams of `path`: codec name, type and the
    /// `attached_pic` disposition, one line each.
    fn probed_kinds(ffprobe: &str, path: &Path) -> Vec<String> {
        let out = std::process::Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,codec_type:stream_disposition=attached_pic",
                "-of",
                "csv=p=0",
            ])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::to_owned)
            .collect()
    }

    /// A draft with a cover gives an MP4, a movie, a Matroska file and a
    /// sound-only M4A its `draft_cover.jpg` as cover art, which FFmpeg
    /// reads as an attached Motion JPEG picture after the movie's own
    /// streams. WebM goes without. A draft without a cover, a missing
    /// picture, or one that is not a JPEG gives a file without one, and the
    /// export still succeeds.
    #[test]
    fn a_draft_cover_is_the_files_cover_art() {
        use cutlass_container::Demux;
        use cutlass_model::{COVER_FILE, Cover, Micros};

        let dir = std::env::temp_dir().join(format!("cutlass-cover-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let jpeg = red_jpeg();
        std::fs::write(dir.join(COVER_FILE), &jpeg).unwrap();
        let mut draft = two_colours();
        draft.cover = Some(Cover::Frame { time: Micros(0) });
        let readers = ReaderFactory::new();
        let mut encoders = EncodeFactory::new();
        cutlass_mpeg4::register_engine_encoders(&mut encoders);
        cutlass_vp8::register_engine_encoders(&mut encoders);
        cutlass_aac::register_encoders(&mut encoders);
        cutlass_opus::register_encoders(&mut encoders);
        let ffprobe = oracle("ffprobe");
        // A fifth of a second at the smallest size, to keep the exports quick.
        let request = |picture, sound, container| ExportRequest {
            range: TimeRange::new(0, 200_000),
            short_side: 480,
            codec: picture,
            bitrate: 400_000,
            frame_rate: FrameRate::FPS_30,
            container,
            audio: Some(AudioExport {
                codec: sound,
                bitrate: 128_000,
                sample_rate: 48_000,
                channels: 2,
                ceiling: None,
                loudness: None,
            }),
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: crate::ProresProfile::Standard,
        };
        let export = |draft: &Draft, name: &str| {
            let sources = MovieSources {
                draft,
                root: Some(&dir),
                readers: &readers,
                fonts: &NoFonts,
                renderer: None,
                encoders: &encoders,
            };
            let path = dir.join(name);
            if name.ends_with(".m4a") {
                write_sound(
                    &sources,
                    &request(CodecId::Aac, CodecId::Aac, ContainerId::Isobmff),
                    &path,
                    &mut |_, _| true,
                )
                .unwrap();
            } else {
                let (picture, sound, container) = match name.rsplit_once('.').unwrap().1 {
                    "webm" => (CodecId::Vp8, CodecId::Opus, ContainerId::Matroska),
                    "mkv" => (CodecId::Mpeg4, CodecId::Aac, ContainerId::Matroska),
                    _ => (CodecId::Mpeg4, CodecId::Aac, ContainerId::Isobmff),
                };
                super::write_movie(
                    &sources,
                    &request(picture, sound, container),
                    &path,
                    &mut |_, _| true,
                )
                .unwrap();
            }
            (path.clone(), std::fs::read(&path).unwrap())
        };
        let has_cover = |bytes: &[u8]| bytes.windows(jpeg.len()).any(|w| w == jpeg.as_slice());

        for (name, own) in [
            ("cut.mp4", &["mpeg4,video,0", "aac,audio,0"][..]),
            ("cut.mov", &["mpeg4,video,0", "aac,audio,0"][..]),
            ("cut.mkv", &["mpeg4,video,0", "aac,audio,0"][..]),
            ("cut.m4a", &["aac,audio,0"][..]),
        ] {
            let (path, bytes) = export(&draft, name);
            assert!(has_cover(&bytes), "{name}");
            // The crate's own demuxers read the movie's streams only.
            let streams = if name.ends_with(".mkv") {
                let length = bytes.len() as u64;
                cutlass_matroska::MatroskaDemux::open(std::io::Cursor::new(bytes), length)
                    .unwrap()
                    .streams()
                    .len()
            } else {
                assert!(bytes.windows(4).any(|w| w == b"covr"), "{name}");
                cutlass_isobmff::IsoBmffFile::open(std::io::Cursor::new(bytes))
                    .unwrap()
                    .streams()
                    .len()
            };
            assert_eq!(streams, own.len(), "{name}");
            if let Some(ffprobe) = &ffprobe {
                let mut wanted: Vec<&str> = own.to_vec();
                wanted.push("mjpeg,video,1");
                assert_eq!(probed_kinds(ffprobe, &path), wanted, "{name}");
            }
        }

        let (path, bytes) = export(&draft, "cut.webm");
        assert!(!has_cover(&bytes));
        if let Some(ffprobe) = &ffprobe {
            assert_eq!(
                probed_kinds(ffprobe, &path),
                ["vp8,video,0", "opus,audio,0"]
            );
        }

        // No cover on the draft: the picture on disk is not used.
        let mut plain = draft.clone();
        plain.cover = None;
        let (_, bytes) = export(&plain, "plain.mp4");
        assert!(!has_cover(&bytes) && !bytes.windows(4).any(|w| w == b"covr"));
        // A picture that is not a JPEG, and then none at all.
        std::fs::write(dir.join(COVER_FILE), b"not a picture").unwrap();
        let (_, bytes) = export(&draft, "garbage.mkv");
        assert!(!bytes.windows(9).any(|w| w == b"cover.jpg"));
        std::fs::remove_file(dir.join(COVER_FILE)).unwrap();
        let (_, bytes) = export(&draft, "missing.mp4");
        assert!(!bytes.windows(4).any(|w| w == b"covr"));
        let (_, bytes) = export(&draft, "missing.m4a");
        assert!(!bytes.windows(4).any(|w| w == b"covr"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Each format the dialog offers writes a movie whose own signature
    /// opens it, and FFmpeg, where it is installed, reads both streams.
    #[test]
    fn every_movie_format_writes_a_movie_that_reads_back() {
        use crate::MovieFormat;

        let dir = std::env::temp_dir().join(format!("cutlass-formats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let draft = two_colours();
        let readers = ReaderFactory::new();
        let mut encoders = EncodeFactory::new();
        cutlass_mpeg4::register_engine_encoders(&mut encoders);
        cutlass_vp8::register_engine_encoders(&mut encoders);
        cutlass_aac::register_encoders(&mut encoders);
        cutlass_opus::register_encoders(&mut encoders);
        let ffprobe = oracle("ffprobe");
        for format in MovieFormat::ALL {
            let (picture, sound) = if format == MovieFormat::Webm {
                (CodecId::Vp8, CodecId::Opus)
            } else {
                (CodecId::Mpeg4, CodecId::Aac)
            };
            assert!(format.holds_picture(picture) && format.holds_sound(sound));
            let request = ExportRequest {
                range: TimeRange::new(0, 200_000),
                short_side: 480,
                codec: picture,
                bitrate: 400_000,
                frame_rate: FrameRate::FPS_30,
                container: format.container(),
                audio: Some(AudioExport {
                    codec: sound,
                    bitrate: 128_000,
                    sample_rate: 48_000,
                    channels: 2,
                    ceiling: None,
                    loudness: None,
                }),
                sidecar: None,
                late_by: 0,
                constant_rate: false,
                prores: crate::ProresProfile::Standard,
            };
            let sources = MovieSources {
                draft: &draft,
                root: Some(&dir),
                readers: &readers,
                fonts: &NoFonts,
                renderer: None,
                encoders: &encoders,
            };
            let path = dir.join(format!("cut.{}", format.extension()));
            super::write_movie(&sources, &request, &path, &mut |_, _| true).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let signed = match format {
                MovieFormat::Mp4 | MovieFormat::Mov => &bytes[4..8] == b"ftyp",
                MovieFormat::Mkv | MovieFormat::Webm => {
                    bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
                }
                MovieFormat::Avi => bytes.starts_with(b"RIFF") && &bytes[8..12] == b"AVI ",
                MovieFormat::Ts => bytes[0] == 0x47 && bytes[188] == 0x47,
            };
            assert!(signed, "{format:?}");
            let doc_type = |kind: &[u8]| bytes.windows(kind.len()).any(|w| w == kind);
            if format == MovieFormat::Webm {
                assert!(doc_type(b"webm"));
            } else if format == MovieFormat::Mkv {
                assert!(doc_type(b"matroska"));
            }
            if let Some(ffprobe) = &ffprobe {
                let (video, audio) = if format == MovieFormat::Webm {
                    ("vp8", "opus")
                } else {
                    ("mpeg4", "aac")
                };
                let kinds = probed_kinds(ffprobe, &path);
                assert!(
                    kinds
                        .iter()
                        .any(|kind| kind.starts_with(&format!("{video},video")))
                        && kinds
                            .iter()
                            .any(|kind| kind.starts_with(&format!("{audio},audio"))),
                    "{format:?}: {kinds:?}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `ffprobe`'s start of the picture and of the sound of `path`, and
    /// how long the file plays, in seconds.
    fn probed_starts(ffprobe: &str, path: &Path) -> (f64, f64, f64) {
        let out = std::process::Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,start_time:format=duration",
                "-of",
                "csv=p=0",
            ])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let of = |kind: &str| -> f64 {
            text.lines()
                .find_map(|line| line.strip_prefix(kind)?.trim_end_matches(',').parse().ok())
                .unwrap_or_else(|| panic!("no {kind} in {text}"))
        };
        let length = text
            .lines()
            .find_map(|line| line.trim_end_matches(',').parse::<f64>().ok())
            .unwrap_or_else(|| panic!("no duration in {text}"));
        (of("video,"), of("audio,"), length)
    }

    /// A range that starts half a second in is a file that starts at its
    /// own beginning in every format: the picture is not held back behind
    /// the sound by that half second, and the file is as long as the range.
    #[test]
    fn a_range_past_the_start_writes_a_movie_whose_streams_start_together() {
        use crate::MovieFormat;
        use cutlass_container::Demux;

        let dir = std::env::temp_dir().join(format!("cutlass-ranged-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let draft = two_colours();
        let readers = ReaderFactory::new();
        let mut encoders = EncodeFactory::new();
        cutlass_mpeg4::register_engine_encoders(&mut encoders);
        cutlass_vp8::register_engine_encoders(&mut encoders);
        cutlass_aac::register_encoders(&mut encoders);
        cutlass_opus::register_encoders(&mut encoders);
        let ffprobe = oracle("ffprobe");
        for format in MovieFormat::ALL {
            let (picture, sound) = if format == MovieFormat::Webm {
                (CodecId::Vp8, CodecId::Opus)
            } else {
                (CodecId::Mpeg4, CodecId::Aac)
            };
            let request = ExportRequest {
                range: TimeRange::new(500_000, 200_000),
                short_side: 480,
                codec: picture,
                bitrate: 400_000,
                frame_rate: FrameRate::FPS_30,
                container: format.container(),
                audio: Some(AudioExport {
                    codec: sound,
                    bitrate: 128_000,
                    sample_rate: 48_000,
                    channels: 2,
                    ceiling: None,
                    loudness: None,
                }),
                sidecar: None,
                late_by: 0,
                constant_rate: false,
                prores: crate::ProresProfile::Standard,
            };
            let sources = MovieSources {
                draft: &draft,
                root: Some(&dir),
                readers: &readers,
                fonts: &NoFonts,
                renderer: None,
                encoders: &encoders,
            };
            let path = dir.join(format!("part.{}", format.extension()));
            super::write_movie(&sources, &request, &path, &mut |_, _| true).unwrap();
            if format == MovieFormat::Mp4 {
                let bytes = std::fs::read(&path).unwrap();
                let mut movie =
                    cutlass_isobmff::IsoBmffFile::open(std::io::Cursor::new(bytes)).unwrap();
                let picture = movie.streams().first().unwrap().id().get();
                let mut shown = Vec::new();
                while let Some(packet) = movie.read_packet().unwrap() {
                    if packet.stream() == picture {
                        shown.push(packet.timestamp().presentation().unwrap());
                    }
                }
                shown.sort_unstable();
                assert_eq!(
                    shown,
                    [0, 1, 2, 3, 4, 5],
                    "six frames from the file's start"
                );
            }
            if let Some(ffprobe) = &ffprobe {
                let (video, audio, length) = probed_starts(ffprobe, &path);
                assert!(
                    (video - audio).abs() < 0.1,
                    "{format:?}: the picture starts at {video} s, the sound at {audio} s"
                );
                assert!(length < 0.45, "{format:?} plays for {length} s");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_movie_is_written_to_a_hidden_part_beside_its_destination() {
        assert_eq!(
            part_path(Path::new("/films/cut.mp4")).as_deref(),
            Some(Path::new("/films/.cut.mp4.part"))
        );
        assert_eq!(part_path(Path::new("/")), None);
    }

    /// A two-colour draft: red for the first five pictures at 30 a second,
    /// then blue.
    fn two_colours() -> Draft {
        use cutlass_model::{MaterialColorConfig, Micros, Segment};
        let mut draft = Draft::empty("D");
        draft.duration = Micros(1_000_000);
        draft.canvas_config.width = 854;
        draft.canvas_config.height = 480;
        for (id, colour) in [("red", "0xFFFF0000"), ("blue", "0xFF0000FF")] {
            draft.materials.material_colors.push(MaterialColorConfig {
                id: id.into(),
                is_color_clip: true,
                solid_color: colour.to_owned(),
                ..MaterialColorConfig::default()
            });
        }
        // Red on the top row covers blue on the row under it while it lasts.
        draft.tracks[0]
            .segments
            .push(Segment::new("over", "red", TimeRange::new(0, 150_000)));
        let mut lower = cutlass_model::Track::main("lower");
        lower
            .segments
            .push(Segment::new("under", "blue", TimeRange::new(0, 1_000_000)));
        draft.tracks.insert(1, lower);
        draft
    }

    /// An FFmpeg tool, or `None` with a message. `MPEG4_REQUIRE_ORACLES`
    /// turns a missing tool into a failure.
    fn oracle(name: &str) -> Option<String> {
        let found = [
            format!("/opt/homebrew/bin/{name}"),
            format!("/usr/local/bin/{name}"),
            name.to_owned(),
        ]
        .into_iter()
        .find(|path| {
            std::process::Command::new(path)
                .arg("-version")
                .output()
                .is_ok_and(|out| out.status.success())
        });
        if found.is_none() {
            assert!(
                std::env::var_os("MPEG4_REQUIRE_ORACLES").is_none(),
                "{name} is required by MPEG4_REQUIRE_ORACLES"
            );
            eprintln!("skipped: {name} was not found");
        }
        found
    }

    /// Each exported MPEG-4 Visual sample: its decode and presentation
    /// times, and its VOP type.
    type Sample = (i64, i64, u8);

    /// A decoded picture: its presentation time and 4:2:0 bytes.
    type Shown = (i64, Vec<u8>);

    /// Reads `bytes` with the ISOBMFF demuxer and the Rust decoder: the
    /// samples in file order, and each picture's time and 4:2:0 bytes in
    /// display order.
    fn read_back(bytes: Vec<u8>) -> (u32, Vec<Sample>, Vec<Shown>) {
        use cutlass_codec::StreamCodec;
        use cutlass_container::Demux;
        use cutlass_decode::{CodecParams, Decoder, Output, Packet, PictureSamples};

        let mut movie = cutlass_isobmff::IsoBmffFile::open(std::io::Cursor::new(bytes)).unwrap();
        let stream = movie.streams().first().unwrap();
        assert_eq!(stream.params().codec(), &StreamCodec::Known(CodecId::Mpeg4));
        let size = stream.params().size().unwrap();
        assert_eq!((size.width(), size.height()), (854, 480));
        let mut params = CodecParams::video(CodecId::Mpeg4, 854, 480);
        params.extra = stream.params().extradata().to_vec();
        let mut decoder = cutlass_mpeg4::EngineDecoder::open(&params).unwrap();
        let mut timescale = 0;
        let mut samples = Vec::new();
        let mut shown = Vec::new();
        let take = |out: Vec<Output>, shown: &mut Vec<Shown>| {
            for output in out {
                let Output::Picture(picture) = output else {
                    panic!("sound from a picture track");
                };
                let PictureSamples::Cpu(bytes) = picture.samples() else {
                    panic!("platform picture");
                };
                shown.push((picture.pts(), bytes.to_vec()));
            }
        };
        while let Some(packet) = movie.read_packet().unwrap() {
            let time = packet.timestamp();
            let (dts, pts) = (time.decode().unwrap(), time.presentation().unwrap());
            let at = packet
                .bytes()
                .windows(4)
                .position(|w| w == [0, 0, 1, 0xB6])
                .unwrap();
            samples.push((dts, pts, packet.bytes()[at + 4] >> 6));
            timescale = packet.timescale().ticks_per_second();
            let access = Packet::video(
                packet.bytes().to_vec(),
                pts,
                time.duration().unwrap(),
                timescale,
                packet.keyframe(),
            );
            take(decoder.push(&access).unwrap(), &mut shown);
        }
        take(decoder.drain().unwrap(), &mut shown);
        (timescale, samples, shown)
    }

    /// `ffprobe`'s decoded pictures of `path`: presentation times in the
    /// stream's time base, in display order.
    fn probed_pictures(ffprobe: &str, path: &Path) -> Vec<i64> {
        let out = std::process::Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=pts",
                "-of",
                "csv=p=0",
            ])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(|line| line.trim().trim_end_matches(',').parse().unwrap())
            .collect()
    }

    /// FFmpeg's decode of `path`, one thread and the simple inverse
    /// transform, as raw 4:2:0.
    fn ffmpeg_decode(ffmpeg: &str, path: &Path) -> Vec<u8> {
        let out = std::process::Command::new(ffmpeg)
            .args([
                "-v",
                "error",
                "-threads",
                "1",
                "-cpuflags",
                "0",
                "-flags",
                "+bitexact",
                "-idct",
                "simple",
                "-i",
            ])
            .arg(path)
            .args([
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    }

    /// `ffprobe`'s profile name for the first picture stream of `path`.
    fn probed_profile(ffprobe: &str, path: &Path) -> String {
        let out = std::process::Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=profile",
                "-of",
                "csv=p=0",
            ])
            .arg(path)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    }

    /// The MPEG-4 Visual encoder opened at Advanced Simple, which export
    /// asks for through `CodecParams::extra`.
    fn advanced_simple(
        params: &cutlass_encode::CodecParams,
    ) -> Result<Box<dyn cutlass_encode::VideoEncoder>, cutlass_codec::access::CodecError> {
        let mut params = params.clone();
        params.extra = cutlass_mpeg4::ADVANCED_SIMPLE.to_vec();
        Ok(Box::new(cutlass_mpeg4::EngineEncoder::open(&params)?))
    }

    /// Pictures and sound as Matroska and as WebM: the file reads back here,
    /// in FFmpeg and in GStreamer, with every picture, the encoder's delay
    /// as CodecDelay, and the sound as long as the range once the delay and
    /// the end padding are dropped.
    #[test]
    fn a_movie_is_written_as_matroska_or_webm() {
        use cutlass_container::Demux;

        let dir = std::env::temp_dir().join(format!("cutlass-mkv-movie-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let draft = two_colours();
        let readers = ReaderFactory::new();
        let mut encoders = EncodeFactory::new();
        cutlass_mpeg4::register_engine_encoders(&mut encoders);
        cutlass_vp8::register_engine_encoders(&mut encoders);
        cutlass_aac::register_encoders(&mut encoders);
        cutlass_opus::register_encoders(&mut encoders);
        let sources = MovieSources {
            draft: &draft,
            root: None,
            readers: &readers,
            fonts: &NoFonts,
            renderer: None,
            encoders: &encoders,
        };
        let ffprobe = oracle("ffprobe");
        let ffmpeg = oracle("ffmpeg");
        for (name, picture, sound) in [
            ("cut.mkv", CodecId::Mpeg4, CodecId::Aac),
            ("cut.webm", CodecId::Vp8, CodecId::Opus),
        ] {
            let request = ExportRequest {
                range: TimeRange::new(0, 1_000_000),
                short_side: 480,
                codec: picture,
                bitrate: 400_000,
                frame_rate: FrameRate::FPS_30,
                container: ContainerId::Matroska,
                audio: Some(AudioExport {
                    codec: sound,
                    bitrate: 128_000,
                    sample_rate: 48_000,
                    channels: 2,
                    ceiling: None,
                    loudness: None,
                }),
                sidecar: None,
                late_by: 0,
                constant_rate: false,
                prores: crate::ProresProfile::Standard,
            };
            let path = dir.join(name);
            let result = super::write_movie(&sources, &request, &path, &mut |_, _| true).unwrap();
            assert_eq!(result.frames.len(), 30, "{name}");
            let bytes = std::fs::read(&path).unwrap();
            let doc_type: &[u8] = if name.ends_with(".webm") {
                b"webm"
            } else {
                b"matroska"
            };
            assert!(
                bytes.windows(doc_type.len()).any(|w| w == doc_type),
                "{name}"
            );
            let length = bytes.len() as u64;
            let mut demux =
                cutlass_matroska::MatroskaDemux::open(std::io::Cursor::new(bytes), length).unwrap();
            let codecs: Vec<_> = demux
                .streams()
                .iter()
                .map(|stream| stream.params().codec().clone())
                .collect();
            assert_eq!(
                codecs,
                vec![
                    cutlass_codec::StreamCodec::Known(picture),
                    cutlass_codec::StreamCodec::Known(sound)
                ],
                "{name}"
            );
            // The encoder's delay is the track's CodecDelay: AAC's 1024
            // samples, Opus's pre-skip.
            let delay = demux.track_entries()[1].codec_delay;
            assert!(delay > 0, "{name}: no CodecDelay");
            // And its end padding is the last block's DiscardPadding.
            let padding = demux.streams()[1].trim().trailing_padding();
            assert!(padding.is_some_and(|p| p > 0), "{name}: no end padding");
            let mut pictures = 0;
            while let Some(packet) = demux.read_packet().unwrap() {
                pictures += usize::from(packet.stream() == 1);
            }
            assert_eq!(pictures, 30, "{name}");
            if let Some(ffprobe) = &ffprobe {
                assert_eq!(probed_pictures(ffprobe, &path).len(), 30, "{name}");
            }
            if let Some(ffmpeg) = &ffmpeg {
                // The sound decodes to the range's samples: 48,000 a channel.
                let out = std::process::Command::new(ffmpeg)
                    .args(["-v", "error", "-i"])
                    .arg(&path)
                    .args(["-map", "0:a", "-f", "f32le", "-"])
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{name}");
                assert!(
                    out.stderr.is_empty(),
                    "{name}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                assert_eq!(out.stdout.len(), 48_000 * 2 * 4, "{name}: sound length");
            }
            if let Some(gst) = oracle_plain("gst-discoverer-1.0") {
                let out = std::process::Command::new(gst).arg(&path).output().unwrap();
                let text = String::from_utf8_lossy(&out.stdout);
                assert!(out.status.success(), "{name}: {text}");
                assert!(!text.contains("Missing plugins"), "{name}: {text}");
                assert!(
                    text.contains("video") && text.contains("audio"),
                    "{name}: {text}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A tool on the PATH that answers `--help` (GStreamer's have no
    /// `-version`).
    fn oracle_plain(name: &str) -> Option<String> {
        std::process::Command::new(name)
            .arg("--help")
            .output()
            .is_ok_and(|out| out.status.success())
            .then(|| name.to_owned())
    }

    /// Simple, the export default: I then P-VOPs, each sample shown at its
    /// decode time. Advanced Simple, the first reordering encoder: samples
    /// in decode order with a version 1 `ctts` and a `cslg`. Either file
    /// reads back, here and in FFmpeg, as every picture in display order
    /// at its own time.
    #[test]
    fn an_mpeg4_visual_movie_reads_back_in_display_order() {
        let dir = std::env::temp_dir().join(format!("cutlass-mpeg4-movie-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let draft = two_colours();
        let readers = ReaderFactory::new();
        let request = ExportRequest {
            range: TimeRange::new(0, 333_334),
            short_side: 480,
            codec: CodecId::Mpeg4,
            bitrate: 400_000,
            frame_rate: FrameRate::FPS_30,
            container: ContainerId::Isobmff,
            audio: None,
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: crate::ProresProfile::Standard,
        };
        let ffprobe = oracle("ffprobe");
        let ffmpeg = oracle("ffmpeg");
        for advanced in [false, true] {
            let mut encoders = EncodeFactory::new();
            if advanced {
                encoders.register_video(CodecId::Mpeg4, advanced_simple);
            } else {
                cutlass_mpeg4::register_engine_encoders(&mut encoders);
            }
            let sources = MovieSources {
                draft: &draft,
                root: None,
                readers: &readers,
                fonts: &NoFonts,
                renderer: None,
                encoders: &encoders,
            };
            for name in ["visual.mp4", "visual.mov"] {
                let name = format!("{}-{name}", if advanced { "asp" } else { "sp" });
                let path = dir.join(&name);
                let result =
                    super::write_movie(&sources, &request, &path, &mut |_, _| true).unwrap();
                assert_eq!(result.frames.len(), 10, "{name}");
                let bytes = std::fs::read(&path).unwrap();
                let has = |tag: &[u8]| bytes.windows(4).any(|w| w == tag);
                assert_eq!(has(b"ctts"), advanced, "{name}");
                assert_eq!(has(b"cslg"), advanced, "{name}");
                let (timescale, samples, shown) = read_back(bytes);
                assert_eq!(timescale, 30, "{name}");
                // Decode order: I, then P-VOPs, each but the last followed
                // by the B-VOP before it when there are B-VOPs.
                let kinds: Vec<u8> = samples.iter().map(|s| s.2).collect();
                let want: &[u8] = if advanced {
                    &[0, 1, 2, 1, 2, 1, 2, 1, 2, 1]
                } else {
                    &[0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                };
                assert_eq!(kinds, want, "{name}");
                let dts: Vec<i64> = samples.iter().map(|s| s.0).collect();
                assert_eq!(dts, (0..10).collect::<Vec<_>>(), "{name}");
                let mut pts: Vec<i64> = samples.iter().map(|s| s.1).collect();
                assert_eq!(
                    pts[..3],
                    if advanced { [0, 2, 1] } else { [0, 1, 2] },
                    "{name}"
                );
                pts.sort_unstable();
                assert_eq!(pts, (0..10).collect::<Vec<_>>(), "{name}");
                // Display order: every picture at its own time, red then
                // blue (BT.709 luma 63, then 32).
                let times: Vec<i64> = shown.iter().map(|p| p.0).collect();
                assert_eq!(times, (0..10).collect::<Vec<_>>(), "{name}");
                for (time, picture) in &shown {
                    let luma = &picture[..854 * 480];
                    let luma = luma.iter().map(|&y| u32::from(y)).sum::<u32>() / (854 * 480);
                    let want = if *time < 5 { 63 } else { 32 };
                    assert!(
                        luma.abs_diff(want) <= 3,
                        "{name}: picture {time} luma {luma}"
                    );
                }
                if let Some(ffprobe) = &ffprobe {
                    let mut probed = probed_pictures(ffprobe, &path);
                    assert_eq!(probed.len(), 10, "{name}: {probed:?}");
                    let first = probed[0];
                    probed.iter_mut().for_each(|t| *t -= first);
                    assert_eq!(probed, (0..10).collect::<Vec<_>>(), "{name}");
                    let profile = if advanced {
                        "Advanced Simple Profile"
                    } else {
                        "Simple Profile"
                    };
                    assert_eq!(probed_profile(ffprobe, &path), profile, "{name}");
                }
                if let Some(ffmpeg) = &ffmpeg {
                    let ours: Vec<u8> = shown.iter().flat_map(|p| p.1.iter().copied()).collect();
                    assert!(
                        ffmpeg_decode(ffmpeg, &path) == ours,
                        "{name}: FFmpeg decodes otherwise"
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `ffprobe`'s codec name and packet count of each stream of `path`.
    fn probed_streams(ffprobe: &str, path: &Path) -> Vec<(String, usize)> {
        let out = std::process::Command::new(ffprobe)
            .args([
                "-v",
                "error",
                "-count_packets",
                "-show_entries",
                "stream=codec_name,nb_read_packets",
                "-of",
                "csv=p=0",
            ])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(|line| {
                let (name, count) = line.trim().split_once(',').unwrap();
                (
                    name.to_owned(),
                    count.trim_end_matches(',').parse().unwrap(),
                )
            })
            .collect()
    }

    /// GStreamer's `avidemux` buffers on `pad` of `path`, in order, or
    /// `None` when GStreamer is not installed.
    fn gstreamer_buffers(path: &Path, pad: &str) -> Option<Vec<Vec<u8>>> {
        let launch = [
            "/opt/homebrew/bin/gst-launch-1.0",
            "/usr/local/bin/gst-launch-1.0",
            "gst-launch-1.0",
        ]
        .into_iter()
        .find(|path| {
            std::process::Command::new(path)
                .arg("--version")
                .output()
                .is_ok_and(|out| out.status.success())
        });
        let Some(launch) = launch else {
            eprintln!("skipped: gst-launch-1.0 was not found");
            return None;
        };
        let dir = path.with_extension(format!("{pad}.gst"));
        std::fs::create_dir_all(&dir).unwrap();
        let out = std::process::Command::new(launch)
            .arg("-q")
            .arg("filesrc")
            .arg(format!("location={}", path.display()))
            .args(["!", "avidemux", "name=d"])
            .arg(format!("d.{pad}"))
            .args(["!", "queue", "!", "multifilesink"])
            .arg(format!("location={}/%06d", dir.display()))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        names.sort();
        Some(
            names
                .iter()
                .map(|name| std::fs::read(name).unwrap())
                .collect(),
        )
    }

    /// A folder that holds something stands where each export goes: like a
    /// file open in a player on Windows, it cannot be replaced.
    #[test]
    fn a_finished_export_whose_place_is_held_is_kept_beside_it() {
        let dir = std::env::temp_dir().join(format!("cutlass-held-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let draft = two_colours();
        let readers = ReaderFactory::new();
        let mut encoders = EncodeFactory::new();
        cutlass_mpeg4::register_engine_encoders(&mut encoders);
        cutlass_mp3::register_encoders(&mut encoders);
        cutlass_gif::register_encoders(&mut encoders);
        let sources = MovieSources {
            draft: &draft,
            root: None,
            readers: &readers,
            fonts: &NoFonts,
            renderer: None,
            encoders: &encoders,
        };
        let movie = ExportRequest {
            range: TimeRange::new(0, 200_000),
            short_side: 480,
            codec: CodecId::Mpeg4,
            bitrate: 1_000_000,
            frame_rate: FrameRate::FPS_30,
            container: ContainerId::Avi,
            audio: None,
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: crate::ProresProfile::Standard,
        };
        let gif = ExportRequest {
            short_side: 240,
            codec: CodecId::Gif,
            bitrate: 0,
            frame_rate: FrameRate {
                numerator: 10,
                denominator: 1,
            },
            container: ContainerId::Still,
            ..movie.clone()
        };
        let sound = sound_request(CodecId::Mp3, ContainerId::Mp3);
        let export = |name: &str, progress: &mut dyn FnMut(u64, u64) -> bool| {
            let path = dir.join(name);
            std::fs::create_dir_all(path.join("held")).unwrap();
            match name {
                "cut.avi" => super::write_movie(&sources, &movie, &path, progress).map(|_| ()),
                "cut.gif" => write_animation(&sources, &gif, true, &path, progress).map(|_| ()),
                "cut.mp3" => write_sound(&sources, &sound, &path, progress),
                _ => crate::write_still(
                    &sources,
                    cutlass_model::Micros(0),
                    crate::StillFormat::Png,
                    &path,
                )
                .map(|_| ()),
            }
        };
        for (name, kept) in [
            ("cut.avi", "cut 2.avi"),
            ("cut.gif", "cut 2.gif"),
            ("cut.mp3", "cut 2.mp3"),
            ("cut.png", "cut 2.png"),
        ] {
            let error = export(name, &mut |_, _| true).unwrap_err();
            let kept = dir.join(kept);
            assert!(
                matches!(&error, crate::ExportError::Kept { path, .. } if *path == kept),
                "{name}: {error:?}"
            );
            assert!(std::fs::metadata(&kept).unwrap().len() > 0, "{name}");
            assert!(!part_path(&dir.join(name)).unwrap().exists(), "{name}");
        }
        // One that was stopped is not finished, and leaves nothing.
        let before = std::fs::read_dir(&dir).unwrap().count();
        let error = export("cut.avi", &mut |_, _| false).unwrap_err();
        assert_eq!(error, crate::ExportError::Cancelled);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), before);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// H.264 with AAC, the movie default, and MPEG-4 Visual with MP3, the
    /// classic AVI pair, exported as AVI: this crate's demuxer, ffprobe
    /// and GStreamer each read back every picture, byte for byte where
    /// GStreamer hands the buffers over, and FFmpeg decodes the file.
    #[test]
    fn a_movie_exports_as_avi_that_ffprobe_and_gstreamer_read_back() {
        use cutlass_codec::StreamCodec;
        use cutlass_container::Demux;

        let dir = std::env::temp_dir().join(format!("cutlass-avi-movie-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let draft = two_colours();
        let readers = ReaderFactory::new();
        let mut encoders = EncodeFactory::new();
        cutlass_h264::register_encoders(&mut encoders);
        cutlass_mpeg4::register_engine_encoders(&mut encoders);
        cutlass_aac::register_encoders(&mut encoders);
        cutlass_mp3::register_encoders(&mut encoders);
        let sources = MovieSources {
            draft: &draft,
            root: None,
            readers: &readers,
            fonts: &NoFonts,
            renderer: None,
            encoders: &encoders,
        };
        let ffprobe = oracle("ffprobe");
        let ffmpeg = oracle("ffmpeg");
        for (video, sound, names) in [
            (CodecId::H264, CodecId::Aac, ("h264", "aac")),
            (CodecId::Mpeg4, CodecId::Mp3, ("mpeg4", "mp3")),
        ] {
            let request = ExportRequest {
                range: TimeRange::new(0, 1_000_000),
                short_side: 480,
                codec: video,
                bitrate: 1_000_000,
                frame_rate: FrameRate::FPS_30,
                container: ContainerId::Avi,
                audio: Some(AudioExport {
                    codec: sound,
                    ..super::MOVIE_SOUND
                }),
                sidecar: None,
                late_by: 0,
                constant_rate: false,
                prores: crate::ProresProfile::Standard,
            };
            let path = dir.join(format!("{}.avi", names.0));
            let result = super::write_movie(&sources, &request, &path, &mut |_, _| true).unwrap();
            assert!(!part_path(&path).unwrap().exists());
            let frames = result.frames.len();
            assert_eq!(frames, 30, "{}", names.0);
            assert!(result.finished.interleaved(), "{}", names.0);
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!((&bytes[..4], &bytes[8..12]), (&b"RIFF"[..], &b"AVI "[..]));
            let length = bytes.len() as u64;
            let mut demux =
                cutlass_avi::AviDemux::open(std::io::Cursor::new(bytes), length).unwrap();
            let codecs: Vec<_> = demux
                .streams()
                .iter()
                .map(|stream| stream.params().codec().clone())
                .collect();
            assert_eq!(
                codecs,
                [StreamCodec::Known(video), StreamCodec::Known(sound)],
                "{}",
                names.0
            );
            let mut pictures = Vec::new();
            let mut frames_of_sound = Vec::new();
            // In file order the two streams rise together: no packet is
            // more than a frame (1/30 s) behind the latest read before it.
            let mut latest = 0i64;
            while let Some(packet) = demux.read_packet().unwrap() {
                let scale = i64::from(packet.timescale().ticks_per_second());
                let micros = packet.timestamp().decode().unwrap() * 1_000_000 / scale;
                assert!(
                    micros + 33_334 >= latest,
                    "{}: {micros} µs after {latest} µs",
                    names.0
                );
                latest = latest.max(micros);
                if packet.stream() == 0 {
                    pictures.push(packet.into_bytes());
                } else {
                    frames_of_sound.push(packet.into_bytes());
                }
            }
            let sounds = frames_of_sound.len();
            assert_eq!(pictures.len(), frames, "{}", names.0);
            assert!(sounds > 10, "{}: {sounds} sound packets", names.0);
            if let Some(ffprobe) = &ffprobe {
                let probed = probed_streams(ffprobe, &path);
                assert_eq!(
                    probed,
                    [(names.0.to_owned(), frames), (names.1.to_owned(), sounds)],
                    "{}",
                    names.0
                );
            }
            if let Some(ffmpeg) = &ffmpeg {
                let out = std::process::Command::new(ffmpeg)
                    .args(["-v", "error", "-xerror", "-i"])
                    .arg(&path)
                    .args(["-f", "null", "-"])
                    .output()
                    .unwrap();
                assert!(
                    out.status.success() && out.stderr.is_empty(),
                    "{}: {}",
                    names.0,
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            if let Some(buffers) = gstreamer_buffers(&path, "video_0") {
                assert!(
                    buffers == pictures,
                    "{}: GStreamer reads otherwise",
                    names.0
                );
            }
            if let Some(buffers) = gstreamer_buffers(&path, "audio_0") {
                assert!(
                    buffers == frames_of_sound,
                    "{}: GStreamer reads the sound otherwise",
                    names.0
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Top-level boxes of `bytes`: kind, start and end. A size of 0 runs to
    /// the end; a box cut short by the end of the bytes is left out.
    fn boxes(bytes: &[u8]) -> Vec<([u8; 4], usize, usize)> {
        let mut out = Vec::new();
        let mut at = 0usize;
        while at + 8 <= bytes.len() {
            let size32 = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap());
            let kind: [u8; 4] = bytes[at + 4..at + 8].try_into().unwrap();
            let size = match size32 {
                0 => bytes.len() - at,
                1 if at + 16 <= bytes.len() => {
                    u64::from_be_bytes(bytes[at + 8..at + 16].try_into().unwrap()) as usize
                }
                1 => break,
                size => size as usize,
            };
            if size < 8 || at + size > bytes.len() {
                break;
            }
            out.push((kind, at, at + size));
            at += size;
        }
        out
    }

    fn kinds(bytes: &[u8]) -> Vec<String> {
        boxes(bytes)
            .iter()
            .map(|(kind, _, _)| String::from_utf8_lossy(kind).into_owned())
            .collect()
    }

    /// Every packet of an MP4: track, time, bytes.
    fn mp4_packets(bytes: Vec<u8>) -> Vec<(u32, i64, Vec<u8>)> {
        use cutlass_container::Demux;
        let mut movie = cutlass_isobmff::IsoBmffFile::open(std::io::Cursor::new(bytes)).unwrap();
        let mut out = Vec::new();
        while let Some(packet) = movie.read_packet().unwrap() {
            let time = packet.timestamp().presentation_or_decode().unwrap();
            out.push((packet.stream(), time, packet.bytes().to_vec()));
        }
        out.sort();
        out
    }

    /// An MP4 is written index first by default, with the sound's priming
    /// behind an edit and a creation time. The same export with the layout
    /// options off puts the index last and holds the same packets. And the
    /// part file, copied while the export runs as a crash would leave it,
    /// is a fragmented movie that reads back from its first picture.
    #[test]
    fn an_mp4_is_fast_start_and_its_part_file_survives_a_crash() {
        use cutlass_isobmff::{Demux as _, IsoBmff, SliceSource};

        let dir = std::env::temp_dir().join(format!("cutlass-layout-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Three seconds, so that fragments reach the file before the end.
        let mut draft = two_colours();
        draft.duration = cutlass_model::Micros(3_000_000);
        draft.tracks[1].segments[0].target = TimeRange::new(0, 3_000_000);
        let readers = ReaderFactory::new();
        let mut encoders = EncodeFactory::new();
        cutlass_mpeg4::register_engine_encoders(&mut encoders);
        cutlass_aac::register_encoders(&mut encoders);
        let sources = MovieSources {
            draft: &draft,
            root: None,
            readers: &readers,
            fonts: &NoFonts,
            renderer: None,
            encoders: &encoders,
        };
        let request = ExportRequest {
            range: TimeRange::new(0, 3_000_000),
            short_side: 480,
            codec: CodecId::Mpeg4,
            bitrate: 400_000,
            frame_rate: FrameRate {
                numerator: 10,
                denominator: 1,
            },
            container: ContainerId::Isobmff,
            audio: Some(AudioExport {
                codec: CodecId::Aac,
                bitrate: 128_000,
                sample_rate: 48_000,
                channels: 2,
                ceiling: None,
                loudness: None,
            }),
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: crate::ProresProfile::Standard,
        };

        let path = dir.join("cut.mp4");
        let part = part_path(&path).unwrap();
        let crashed = dir.join("crashed.mp4");
        let before = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let result = super::write_movie(&sources, &request, &path, &mut |done, _| {
            // What a crash after the 28th picture would leave behind.
            if done == 28 {
                std::fs::copy(&part, &crashed).unwrap();
            }
            true
        })
        .unwrap();
        assert_eq!(result.frames.len(), 30);
        assert!(!part.exists());
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(kinds(&bytes), ["ftyp", "moov", "mdat"]);
        let moov = boxes(&bytes)[1];
        let moov = &bytes[moov.1 + 8..moov.2];
        let inside: Vec<_> = boxes(moov).iter().map(|found| found.0).collect();
        assert_eq!(
            inside,
            [*b"mvhd", *b"trak", *b"trak"],
            "no mvex: a plain movie"
        );
        // Creation and modification time, in seconds since 1904.
        let created = u64::from(u32::from_be_bytes(moov[12..16].try_into().unwrap()));
        assert!((before..before + 600).contains(&(created - 2_082_844_800)));
        assert_eq!(moov[12..16], moov[16..20]);

        // The sound plays from sample 1024, past the encoder's priming, for
        // the three seconds asked for.
        let mut source = SliceSource::new(&bytes);
        let movie = IsoBmff::open(&mut source).unwrap();
        let sound = &movie.streams()[1];
        assert_eq!(sound.edits.len(), 1);
        assert_eq!(sound.edits[0].media_time, Some(1024));
        assert_eq!(movie.movie_timescale().get(), 48_000);
        assert_eq!(sound.edits[0].segment_duration, 144_000);
        assert!(movie.streams()[0].edits.is_empty());
        if let Some(ffmpeg) = oracle("ffmpeg") {
            let out = std::process::Command::new(ffmpeg)
                .args(["-v", "error", "-i"])
                .arg(&path)
                .args(["-map", "0:a", "-f", "f32le", "-"])
                .output()
                .unwrap();
            assert!(out.status.success() && out.stderr.is_empty());
            // FFmpeg drops the priming packet the edit skips, as it does
            // for a file of its own. Then it decodes the other 141 whole,
            // or, as 9.1 does, stops with the edit at the three seconds
            // asked for.
            let (whole, cut) = (141 * 1024 * 2 * 4, 144_000 * 2 * 4);
            let decoded = out.stdout.len();
            assert!(decoded == whole || decoded == cut, "{decoded}");
        }
        if let Some(ffprobe) = oracle("ffprobe") {
            // And it reports the track as the three seconds asked for.
            let out = std::process::Command::new(ffprobe)
                .args(["-v", "error", "-select_streams", "a:0"])
                .args(["-show_entries", "stream=duration_ts", "-of", "csv=p=0"])
                .arg(&path)
                .output()
                .unwrap();
            assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "144000");
        }

        // The options off: index last, the same packets.
        let plain_path = dir.join("plain.mp4");
        let layout = super::MovieLayout {
            fast_start: false,
            recoverable: false,
        };
        super::write_movie_with(&sources, &request, &plain_path, layout, &mut |_, _| true).unwrap();
        let plain = std::fs::read(&plain_path).unwrap();
        assert_eq!(kinds(&plain), ["ftyp", "mdat", "moov"]);
        let packets = mp4_packets(bytes);
        assert_eq!(packets.iter().filter(|packet| packet.0 == 1).count(), 30);
        assert!(
            packets == mp4_packets(plain),
            "the layouts hold different packets"
        );

        // The crashed copy: a fragmented movie with at least the first two
        // seconds of pictures, each as the finished file has it.
        let crashed = std::fs::read(&crashed).unwrap();
        let found = kinds(&crashed);
        assert_eq!(found[..5], ["ftyp", "free", "moov", "moof", "mdat"]);
        // Cut to its last whole box, as a recovery tool would.
        let whole = boxes(&crashed).last().unwrap().2;
        let recovered = mp4_packets(crashed[..whole].to_vec());
        let pictures: Vec<_> = recovered.iter().filter(|packet| packet.0 == 1).collect();
        assert!(pictures.len() >= 20, "{} pictures", pictures.len());
        for packet in &recovered {
            assert!(packets.contains(packet), "a recovered packet differs");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
