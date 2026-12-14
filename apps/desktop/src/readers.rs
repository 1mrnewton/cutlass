//! Containers and decoders the preview opens.

use std::fs::File;
use std::path::Path;

use cutlass_codec::ContainerId;
use cutlass_container::{Demux, Input, OpenError, ProbeResult};
use cutlass_decode::DecodeFactory;
use cutlass_eval::ReaderFactory;
use cutlass_isobmff::IsoBmffFile;
use cutlass_still::{StillDemux, still_limits};

/// The codecs [`crate::register_codecs`] installs, plus ISOBMFF, AVI, WAV,
/// AIFF, CAF, FLAC, Ogg (Opus and Vorbis), Matroska and WebM, MPEG-TS, raw
/// AAC, MP3, and stills.
#[cfg(test)]
pub(crate) fn installed_readers() -> ReaderFactory {
    readers_with(crate::register_codecs().0)
}

/// ISOBMFF, AVI, WAV, AIFF, CAF, FLAC, Ogg (Opus and Vorbis), Matroska and
/// WebM, MPEG-TS, raw AAC, MP3, and stills, decoded with `decoders`.
pub(crate) fn readers_with(decoders: DecodeFactory) -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    // Stills first: a HEIC photo is an ISO base media file, and the first
    // family that accepts a file opens it.
    readers.register_container(cutlass_still::probe, open_still);
    readers.register_container(probe_isobmff, open_isobmff);
    readers.register_container(cutlass_avi::probe, open_avi);
    readers.register_container(cutlass_riff::probe, open_wav);
    readers.register_container(cutlass_aiff::probe, open_aiff);
    readers.register_container(cutlass_caf::probe, open_caf);
    readers.register_container(cutlass_flac_container::probe, open_flac);
    readers.register_container(cutlass_ogg::probe, open_ogg);
    readers.register_container(cutlass_mpegts::probe, open_ts);
    readers.register_container(cutlass_matroska::probe, open_matroska);
    // Before MP3: an ID3v2 tag alone also matches MP3.
    readers.register_container(cutlass_adts::probe, open_adts);
    readers.register_container(probe_mp3, open_mp3);
    *readers.decoders_mut() = decoders;
    readers
}

fn probe_isobmff(header: &[u8]) -> ProbeResult {
    if header.len() < 8 {
        return ProbeResult::NeedBytes {
            have: header.len(),
            need: 8,
        };
    }
    if header.get(4..8) == Some(b"ftyp") {
        ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 8,
        }
    } else {
        ProbeResult::Refuse { examined: 8 }
    }
}

/// An ID3v2 tag longer than the header window, which cover art often makes,
/// is taken as MP3: [`open_mp3`] opens the file as FLAC when `fLaC` follows
/// the tag, and the MP3 demuxer otherwise skips the tag and refuses the file
/// when no Layer III frame follows it. MP3 is registered last, so a family
/// that names the header itself still wins.
fn probe_mp3(header: &[u8]) -> ProbeResult {
    let accept = ProbeResult::Accept {
        family: ContainerId::Mp3,
        examined: header.len(),
    };
    match cutlass_mp3_container::probe(header) {
        cutlass_mp3_container::Probe::Matched => accept,
        cutlass_mp3_container::Probe::NeedMore { .. } if header.starts_with(b"ID3") => accept,
        cutlass_mp3_container::Probe::NeedMore { minimum } => ProbeResult::NeedBytes {
            have: header.len(),
            need: usize::try_from(minimum).unwrap_or(usize::MAX),
        },
        cutlass_mp3_container::Probe::Reject => ProbeResult::Refuse {
            examined: header.len(),
        },
    }
}

/// Raw AAC. The whole file is indexed on open so it can seek.
fn open_adts(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_adts::AdtsSeekFile::open(file, length)?))
}

fn open_mp3(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let source = |error: std::io::Error| OpenError::Source {
        message: error.to_string(),
    };
    let mut file = File::open(path).map_err(source)?;
    let length = file.metadata().map_err(source)?.len();
    // A FLAC file behind an ID3v2 tag too long for the header window.
    if cutlass_flac_container::starts_with_flac(&mut file, length) {
        return open_flac(path);
    }
    std::io::Seek::rewind(&mut file).map_err(source)?;
    let demux =
        cutlass_mp3_container::Mp3Demux::open(std::io::BufReader::new(file)).map_err(|error| {
            OpenError::Source {
                message: error.to_string(),
            }
        })?;
    Ok(Box::new(demux))
}

fn open_isobmff(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    Ok(Box::new(IsoBmffFile::open(file)?))
}

fn open_avi(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_avi::AviDemux::open(file, length)?))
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

fn open_aiff(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_aiff::AiffDemux::open(file, length)?))
}

fn open_caf(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_caf::CafDemux::open(file, length)?))
}

fn open_flac(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_flac_container::FlacDemux::open(
        std::io::BufReader::new(file),
        length,
    )?))
}

fn open_ogg(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_ogg::OggDemux::open(
        std::io::BufReader::new(file),
        length,
    )?))
}

fn open_ts(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_mpegts::TsDemux::open(
        std::io::BufReader::new(file),
        length,
    )?))
}

fn open_matroska(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    // The demuxer reads ahead itself, so the file goes in unbuffered.
    Ok(Box::new(cutlass_matroska::MatroskaDemux::open(
        file, length,
    )?))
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

#[cfg(test)]
mod tests {
    use super::installed_readers;
    use cutlass_codec::{CodecId, Packet, StreamCodec, StreamParams, Timescale, Timestamp};
    use cutlass_container::{Mux, NewStream, TrackDuration, TrackId};

    #[test]
    fn an_aiff_frame_decodes_as_big_endian_s16() {
        let path =
            std::env::temp_dir().join(format!("cutlass-readers-aiff-{}", std::process::id()));
        std::fs::write(&path, aiff_s16(&[0x40, 0x00])).expect("write");
        let mut media = installed_readers().open(&path).expect("open");
        let ready = media.pull_audio().expect("pull").expect("pcm");
        std::fs::remove_file(&path).expect("remove");
        let samples = ready.pcm.as_i16().expect("i16");
        assert_eq!(samples, &[0x4000]);
    }

    #[test]
    fn a_caf_frame_decodes_as_big_endian_s16() {
        let path = std::env::temp_dir().join(format!("cutlass-readers-caf-{}", std::process::id()));
        write_caf_pcm(&path, [1, 1, 0], &[0x40, 0x00]);
        let mut media = installed_readers().open(&path).expect("open");
        let ready = media.pull_audio().expect("pull").expect("pcm");
        std::fs::remove_file(&path).expect("remove");
        assert_eq!(ready.pcm.as_i16().expect("i16"), &[0x4000]);
    }

    /// CAF's one-byte codings play: signed 8-bit, A-law and mu-law.
    #[test]
    fn caf_eight_bit_and_g711_frames_play() {
        for (coding, byte, expected) in [(6, 0x40, 0x4000), (7, 0xD5, 8), (8, 0x80, 32_124)] {
            let path = std::env::temp_dir().join(format!(
                "cutlass-readers-caf-{coding}-{}",
                std::process::id()
            ));
            write_caf_pcm(&path, [coding, 1, 0], &[byte]);
            let mut media = installed_readers().open(&path).expect("open");
            let ready = media.pull_audio().expect("pull").expect("pcm");
            std::fs::remove_file(&path).expect("remove");
            assert_eq!(ready.pcm.as_i16().expect("i16"), &[expected], "{coding}");
        }
    }

    /// G.711 WAV (tags 6 and 7, extensible, RF64) and AIFC (`alaw`, `ulaw`,
    /// upper case) files from afconvert and ffmpeg play sample for sample as
    /// AudioToolbox and FFmpeg decode them to s16. So do the WAV files
    /// `WavMux` writes back from them. Skips, and says so, without the tools.
    #[test]
    fn g711_wav_and_aiff_files_play_like_afconvert_and_ffmpeg() {
        let apple = tool_exists("afconvert");
        let ffmpeg = tool_exists("ffmpeg");
        if !apple && !ffmpeg {
            eprintln!("skipped: neither afconvert nor ffmpeg is on PATH");
            return;
        }
        let dir = std::env::temp_dir().join(format!("cutlass-readers-g711-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let source = dir.join("source.wav");
        std::fs::write(&source, s16_wav(8_000, 2, &test_signal(6_000))).expect("source");
        let mut files = Vec::new();
        if apple {
            for (kind, ext, format) in [
                ("WAVE", "wav", "alaw"),
                ("WAVE", "wav", "ulaw"),
                ("AIFC", "aifc", "alaw"),
                ("AIFC", "aifc", "ulaw"),
            ] {
                let out = dir.join(format!("apple-{format}.{ext}"));
                run_tool(
                    "afconvert",
                    &["-f", kind, "-d", format, path_str(&source), path_str(&out)],
                );
                files.push(out);
            }
        }
        if ffmpeg {
            for (codec, ext, extra) in [
                ("pcm_alaw", "wav", &[][..]),
                ("pcm_mulaw", "wav", &[][..]),
                ("pcm_alaw", "aiff", &[][..]),
                ("pcm_mulaw", "aiff", &[][..]),
                ("pcm_alaw", "wav", &["-rf64", "always"][..]),
                ("pcm_mulaw", "wav", &["-ac", "3"][..]),
                ("pcm_alaw", "wav", &["-ac", "3"][..]),
            ] {
                let out = dir.join(format!("ffmpeg-{}-{codec}.{ext}", files.len()));
                let mut args = vec!["-v", "error", "-y", "-i", path_str(&source)];
                args.extend_from_slice(extra);
                args.extend_from_slice(&["-c:a", codec, path_str(&out)]);
                run_tool("ffmpeg", &args);
                files.push(out);
            }
        }
        // AudioToolbox does not open the upper-case tags; FFmpeg does.
        let mut upper = Vec::new();
        for (index, path) in files.clone().iter().enumerate() {
            let mut bytes = std::fs::read(path).expect("read");
            if &bytes[8..12] != b"AIFC" || !ffmpeg {
                continue;
            }
            let at = bytes.windows(4).position(|w| w == b"COMM").expect("COMM") + 8 + 18;
            bytes[at..at + 4].make_ascii_uppercase();
            let out = dir.join(format!("upper-{index}.aifc"));
            std::fs::write(&out, bytes).expect("upper");
            upper.push(out);
        }
        let mut checked = 0;
        for path in files.iter().chain(&upper) {
            let ours = play_i16(path);
            assert!(ours.len() >= 12_000, "{}", path.display());
            if ffmpeg {
                assert_eq!(ours, ffmpeg_s16(path, &dir), "ffmpeg {}", path.display());
                checked += 1;
            }
            if apple && !upper.contains(path) {
                assert_eq!(
                    ours,
                    afconvert_s16(path, &dir),
                    "afconvert {}",
                    path.display()
                );
                checked += 1;
            }
            if path.extension().is_some_and(|ext| ext == "wav") {
                let again = dir.join("remux.wav");
                std::fs::write(&again, remux_wav(path)).expect("remux");
                assert_eq!(play_i16(&again), ours, "remux {}", path.display());
                if ffmpeg {
                    assert_eq!(
                        ffmpeg_s16(&again, &dir),
                        ours,
                        "remux ffmpeg {}",
                        path.display()
                    );
                }
                if apple {
                    assert_eq!(
                        afconvert_s16(&again, &dir),
                        ours,
                        "remux afconvert {}",
                        path.display()
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).expect("clean");
        eprintln!(
            "g711: {} files, {checked} oracle decodes",
            files.len() + upper.len()
        );
    }

    fn tool_exists(name: &str) -> bool {
        std::process::Command::new(name)
            .arg("-h")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok()
    }

    fn run_tool(name: &str, args: &[&str]) {
        let status = std::process::Command::new(name)
            .args(args)
            .status()
            .expect(name);
        assert!(status.success(), "{name} {args:?}");
    }

    fn path_str(path: &std::path::Path) -> &str {
        path.to_str().expect("utf-8 path")
    }

    /// Full-scale ramps and a pseudo-random walk, so every A-law and mu-law
    /// code shows up.
    fn test_signal(frames: usize) -> Vec<i16> {
        let mut state = 0x2545_F491_u32;
        (0..frames * 2)
            .map(|index| {
                if index < 2 * 1024 {
                    let step = i32::try_from(index / 2).expect("step");
                    i16::try_from(step * 64 - 32_768).expect("ramp")
                } else {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    i16::from_le_bytes(state.to_le_bytes()[..2].try_into().expect("two"))
                }
            })
            .collect()
    }

    fn s16_wav(rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let size = u32::try_from(data.len()).expect("size");
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(36 + size).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 2 * u32::from(channels)).to_le_bytes());
        out.extend_from_slice(&(2 * channels).to_le_bytes());
        out.extend_from_slice(&16_u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    /// Every sample the desktop readers play from `path`, interleaved.
    fn play_i16(path: &std::path::Path) -> Vec<i16> {
        let mut media = installed_readers().open(path).expect("open");
        let mut out = Vec::new();
        while let Some(ready) = media.pull_audio().expect("pull") {
            out.extend_from_slice(ready.pcm.as_i16().expect("i16"));
        }
        out
    }

    fn ffmpeg_s16(path: &std::path::Path, dir: &std::path::Path) -> Vec<i16> {
        let out = dir.join("oracle.raw");
        run_tool(
            "ffmpeg",
            &[
                "-v",
                "error",
                "-y",
                "-i",
                path_str(path),
                "-f",
                "s16le",
                "-c:a",
                "pcm_s16le",
                path_str(&out),
            ],
        );
        let bytes = std::fs::read(&out).expect("raw");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| i16::from_le_bytes(*pair))
            .collect()
    }

    fn afconvert_s16(path: &std::path::Path, dir: &std::path::Path) -> Vec<i16> {
        let out = dir.join("oracle.wav");
        run_tool(
            "afconvert",
            &["-f", "WAVE", "-d", "LEI16", path_str(path), path_str(&out)],
        );
        let bytes = std::fs::read(&out).expect("wav");
        let mut at = 12;
        loop {
            let id = &bytes[at..at + 4];
            let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().expect("size"));
            let size = usize::try_from(size).expect("size");
            if id == b"data" {
                return bytes[at + 8..at + 8 + size]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| i16::from_le_bytes(*pair))
                    .collect();
            }
            at += 8 + size + size % 2;
        }
    }

    /// `path` through `WavDemux` and back out of `WavMux`.
    fn remux_wav(path: &std::path::Path) -> Vec<u8> {
        use cutlass_container::Demux;
        let bytes = std::fs::read(path).expect("read");
        let length = u64::try_from(bytes.len()).expect("length");
        let mut demux =
            cutlass_riff::WavDemux::open(std::io::Cursor::new(bytes), length).expect("open");
        let params = demux.streams()[0].params().clone();
        let rate = params.sample_rate().expect("rate");
        let mut mux = cutlass_riff::WavMux::new(std::io::Cursor::new(Vec::new()));
        mux.add_stream(NewStream {
            params,
            timescale: Timescale::new(rate),
            language: None,
        })
        .expect("stream");
        let mut ticks = 0;
        while let Some(packet) = demux.read_packet().expect("packet") {
            ticks += packet.timestamp().duration().expect("duration");
            mux.write_packet(&packet).expect("write");
        }
        mux.finish(&[TrackDuration {
            track: TrackId::new(0),
            timescale: Timescale::new(rate),
            ticks,
        }])
        .expect("finish");
        mux.into_inner().into_inner()
    }

    fn write_caf_pcm(path: &std::path::Path, extra: [u8; 3], frame: &[u8]) {
        let mut mux = cutlass_caf::CafMux::new(std::io::Cursor::new(Vec::new()));
        let params =
            StreamParams::try_audio(StreamCodec::Known(CodecId::Pcm), 8_000, 1, extra.to_vec())
                .expect("params");
        mux.add_stream(NewStream {
            params,
            timescale: Timescale::new(8_000),
            language: None,
        })
        .expect("stream");
        let packet = Packet::try_new(
            0,
            frame.to_vec(),
            Timestamp::try_new(Some(0), Some(0), Some(1)).expect("time"),
            Timescale::new(8_000),
            true,
        )
        .expect("packet");
        mux.write_packet(&packet).expect("write");
        mux.finish(&[TrackDuration {
            track: TrackId::new(0),
            timescale: Timescale::new(8_000),
            ticks: 1,
        }])
        .expect("finish");
        std::fs::write(path, mux.into_inner().into_inner()).expect("write");
    }

    /// Opus in CAF, as the Opus encoder hands it over: the pre-skip becomes
    /// the file's priming, and the reader plays from the start exactly what
    /// the decoder gives after it.
    #[test]
    fn a_caf_opus_file_plays_after_the_priming() {
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        let path =
            std::env::temp_dir().join(format!("cutlass-readers-opus-{}.caf", std::process::id()));
        let samples: Vec<f32> = (0..2 * 48_000)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let spec = CodecParams::audio(CodecId::Opus, 48_000, ChannelLayout::stereo());
        let mut encoder = cutlass_opus::OpusEncoder::open(&spec).expect("encoder");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::stereo(), samples).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
        packets.extend(encoder.drain().expect("drain"));
        let mut mux = cutlass_caf::CafMux::new(std::fs::File::create(&path).expect("create"));
        let params =
            StreamParams::try_audio(StreamCodec::Known(CodecId::Opus), 48_000, 2, Vec::new())
                .expect("params");
        let track = mux
            .add_stream(NewStream {
                params,
                timescale: Timescale::new(48_000),
                language: None,
            })
            .expect("stream");
        let mut ticks = 0;
        for packet in &packets {
            for side in &packet.side {
                match side {
                    SideData::Config(head) => mux.set_config(track, head).expect("head"),
                    SideData::Gapless {
                        encoder_delay,
                        trailing_padding,
                        ..
                    } => mux
                        .set_trim(
                            track,
                            cutlass_container::Trim::new(
                                Some(u64::from(*encoder_delay)),
                                Some(u64::from(*trailing_padding)),
                            ),
                        )
                        .expect("trim"),
                    _ => {}
                }
            }
            let timestamp =
                Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                    .expect("timestamp");
            let out = Packet::try_new(
                0,
                packet.data.clone(),
                timestamp,
                Timescale::new(48_000),
                true,
            )
            .expect("packet");
            mux.write_packet(&out).expect("write");
            ticks += packet.duration;
        }
        mux.finish(&[TrackDuration {
            track,
            timescale: Timescale::new(48_000),
            ticks,
        }])
        .expect("finish");
        drop(mux);

        let mut decoder = cutlass_opus::OpusDecoder::open(&spec).expect("decoder");
        let mut expected = Vec::new();
        for packet in &packets {
            expected.extend(decoder.decode(&packet.data).expect("decode"));
        }
        let mut media = installed_readers().open(&path).expect("open");
        let first = media
            .audio_from(cutlass_model::Micros(0), 4800)
            .expect("audio");
        std::fs::remove_file(&path).expect("remove");
        let first = first.as_f32().expect("f32");
        assert_eq!(first.len(), 2 * 4800);
        for (index, value) in first.iter().enumerate() {
            assert!(
                (value - expected[2 * 120 + index]).abs() < 1e-6,
                "sample {index}"
            );
        }
    }

    /// A mono AAC M4A of `samples` from the Rust encoder with no edit list,
    /// as `afconvert` writes one, and the ticks its packets cover. `note`
    /// adds the `iTunSMPB` item such a file states its priming in: this
    /// encoder's 1024 samples, the samples given, and the padding that
    /// fills the last packet.
    fn aac_m4a_without_edits(samples: &[f32], note: bool) -> (Vec<u8>, i64) {
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        let spec = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut encoder = cutlass_aac::AacEncoder::open(&spec).expect("encoder");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::mono(), samples.to_vec()).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
        packets.extend(encoder.drain().expect("drain"));
        // The index after the media, so user data joins it without moving
        // a chunk.
        let mut mux = cutlass_isobmff::Mp4Mux::with_options(
            std::io::Cursor::new(Vec::new()),
            cutlass_isobmff::Mp4Options {
                brand: cutlass_isobmff::FileBrand::M4a,
                fast_start: false,
                recoverable: false,
                creation_time: None,
            },
        );
        let params =
            StreamParams::try_audio(StreamCodec::Known(CodecId::Aac), 48_000, 1, Vec::new())
                .expect("params");
        let track = mux
            .add_stream(NewStream {
                params,
                timescale: Timescale::new(48_000),
                language: None,
            })
            .expect("stream");
        let mut ticks = 0;
        for packet in &packets {
            for side in &packet.side {
                // The encoder's delay is not handed over: the mux would
                // write it as an edit list.
                if let SideData::Config(config) = side {
                    mux.set_config(track, config).expect("config");
                }
            }
            let timestamp =
                Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                    .expect("timestamp");
            let out = Packet::try_new(
                track.get(),
                packet.data.clone(),
                timestamp,
                Timescale::new(48_000),
                true,
            )
            .expect("packet");
            mux.write_packet(&out).expect("write");
            ticks += packet.duration;
        }
        mux.finish(&[TrackDuration {
            track,
            timescale: Timescale::new(48_000),
            ticks,
        }])
        .expect("finish");
        let mut bytes = mux.into_writer().expect("writer").into_inner();
        if !note {
            return (bytes, ticks);
        }
        let valid = i64::try_from(samples.len()).expect("valid");
        let text = format!(
            " 00000000 {:08X} {:08X} {:016X} 00000000 00000000",
            1024,
            ticks - 1024 - valid,
            valid
        );
        let boxed = |kind: &[u8; 4], payload: &[u8]| {
            let mut out = u32::try_from(payload.len() + 8)
                .expect("size")
                .to_be_bytes()
                .to_vec();
            out.extend(kind);
            out.extend(payload);
            out
        };
        let mut item = boxed(b"mean", b"\0\0\0\0com.apple.iTunes");
        item.extend(boxed(b"name", b"\0\0\0\0iTunSMPB"));
        item.extend(boxed(
            b"data",
            &[b"\0\0\0\x01\0\0\0\0".as_slice(), text.as_bytes()].concat(),
        ));
        let mut hdlr = vec![0; 8];
        hdlr.extend(b"mdirappl");
        hdlr.extend([0; 9]);
        let mut meta = vec![0; 4];
        meta.extend(boxed(b"hdlr", &hdlr));
        meta.extend(boxed(b"ilst", &boxed(b"----", &item)));
        let udta = boxed(b"udta", &boxed(b"meta", &meta));
        let mut at = 0;
        loop {
            let mut size = u32::from_be_bytes(bytes[at..at + 4].try_into().expect("size")) as usize;
            if size == 1 {
                let large = u64::from_be_bytes(bytes[at + 8..at + 16].try_into().expect("size"));
                size = usize::try_from(large).expect("size");
            }
            if &bytes[at + 4..at + 8] == b"moov" {
                assert_eq!(at + size, bytes.len(), "moov is not last");
                let grown = u32::try_from(size + udta.len()).expect("size");
                bytes[at..at + 4].copy_from_slice(&grown.to_be_bytes());
                bytes.extend(udta);
                return (bytes, ticks);
            }
            at += size;
        }
    }

    /// An M4A that states its AAC priming only in `iTunSMPB`, with no edit
    /// list, plays from its first valid sample to its last: the click the
    /// encoder was given at sample 5000 is heard at 5000, the padding that
    /// fills the last packet is not heard, and the duration is the valid
    /// samples. The same packets without the note play the priming first.
    #[test]
    fn an_m4a_with_only_an_itunsmpb_note_plays_from_its_first_valid_sample() {
        const VALID: usize = 30_000;
        let mut samples: Vec<f32> = (0..VALID)
            .map(|i| ((i as f32) * 0.05).sin() * 0.1)
            .collect();
        samples[5_000] = 0.9;
        let loudest = |pcm: &[f32]| {
            pcm.iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(index, _)| index)
        };
        let dir = std::env::temp_dir();
        let plain_path = dir.join(format!(
            "cutlass-readers-smpb-plain-{}.m4a",
            std::process::id()
        ));
        let noted_path = dir.join(format!(
            "cutlass-readers-smpb-noted-{}.m4a",
            std::process::id()
        ));
        let (plain, ticks) = aac_m4a_without_edits(&samples, false);
        let (noted, _) = aac_m4a_without_edits(&samples, true);
        let total = usize::try_from(ticks).expect("ticks");
        assert!(total > 1024 + VALID, "no padding to trim");
        std::fs::write(&plain_path, plain).expect("write");
        std::fs::write(&noted_path, noted).expect("write");
        let window = u32::try_from(total + 4_096).expect("window");
        let micros = |sample: usize| cutlass_model::Micros(sample as i64 * 1_000_000 / 48_000);

        // No note: every decoded sample, the priming first.
        let mut media = installed_readers().open(&plain_path).expect("open");
        assert_eq!(media.info().duration, Some(micros(total)));
        let raw = media
            .audio_from(cutlass_model::Micros(0), window)
            .expect("audio");
        let raw = raw.as_f32().expect("f32").to_vec();
        assert_eq!(raw.len(), total);
        assert_eq!(loudest(&raw), Some(1024 + 5_000));

        // The note: the valid samples and nothing else.
        let mut media = installed_readers().open(&noted_path).expect("open");
        assert_eq!(media.info().duration, Some(micros(VALID)));
        let heard = media
            .audio_from(cutlass_model::Micros(0), window)
            .expect("audio");
        let heard = heard.as_f32().expect("f32");
        assert_eq!(heard.len(), VALID);
        assert_eq!(loudest(heard), Some(5_000));
        assert_eq!(heard, &raw[1024..1024 + VALID]);

        // A seek lands on the asked sample, and the end is still cut.
        let mut media = installed_readers().open(&noted_path).expect("open");
        let later = media.audio_from(micros(24_000), window).expect("seek");
        let later = later.as_f32().expect("f32");
        assert_eq!(later.len(), VALID - 24_000);
        for (index, value) in later.iter().enumerate() {
            assert!(
                (value - raw[1024 + 24_000 + index]).abs() < 1e-6,
                "sample {index}"
            );
        }
        std::fs::remove_file(&plain_path).expect("remove");
        std::fs::remove_file(&noted_path).expect("remove");
    }

    /// An `.opus` file opens, plays from the start exactly what the Rust
    /// decoder gives after the pre-skip, and converges on it after a seek.
    #[test]
    fn an_opus_file_opens_seeks_and_decodes_after_the_pre_skip() {
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        let path =
            std::env::temp_dir().join(format!("cutlass-readers-opus-{}.opus", std::process::id()));
        let samples: Vec<f32> = (0..2 * 72_000)
            .map(|i| ((i as f32) * 0.011).sin() * 0.4)
            .collect();
        let mut spec = CodecParams::audio(CodecId::Opus, 48_000, ChannelLayout::stereo());
        spec.bitrate = 128_000;
        let mut encoder = cutlass_opus::OpusEncoder::open(&spec).expect("encoder");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::stereo(), samples).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
        packets.extend(encoder.drain().expect("drain"));
        let mut mux = cutlass_ogg::OggMux::new(std::fs::File::create(&path).expect("create"));
        let params =
            StreamParams::try_audio(StreamCodec::Known(CodecId::Opus), 48_000, 2, Vec::new())
                .expect("params");
        let track = mux
            .add_stream(NewStream {
                params,
                timescale: Timescale::new(48_000),
                language: None,
            })
            .expect("stream");
        let mut ticks = 0;
        for packet in &packets {
            for side in &packet.side {
                if let SideData::Config(head) = side {
                    mux.set_config(track, head).expect("head");
                }
            }
            let timestamp =
                Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                    .expect("timestamp");
            let out = Packet::try_new(
                0,
                packet.data.clone(),
                timestamp,
                Timescale::new(48_000),
                true,
            )
            .expect("packet");
            mux.write_packet(&out).expect("write");
            ticks += packet.duration;
        }
        mux.finish(&[TrackDuration {
            track,
            timescale: Timescale::new(48_000),
            ticks,
        }])
        .expect("finish");
        drop(mux);

        let mut decoder = cutlass_opus::OpusDecoder::open(&spec).expect("decoder");
        let mut expected = Vec::new();
        for packet in &packets {
            expected.extend(decoder.decode(&packet.data).expect("decode"));
        }
        let readers = installed_readers();
        let info = readers.probe(&path).expect("probe");
        // The probe measures from the stream's time zero, as playback places
        // it, so the 2.5 ms pre-skip is not counted: 1.5 s plays.
        assert_eq!(info.duration.map(|d| d.0), Some(1_500_000));
        let mut media = readers.open(&path).expect("open");
        // From the start, the reader plays exactly the samples after the
        // pre-skip.
        let first = media
            .audio_from(cutlass_model::Micros(0), 4800)
            .expect("audio");
        let first = first.as_f32().expect("f32");
        assert_eq!(first.len(), 2 * 4800);
        for (index, value) in first.iter().enumerate() {
            assert!(
                (value - expected[2 * 120 + index]).abs() < 1e-6,
                "sample {index}"
            );
        }
        // A seek decodes from 80 ms early with a fresh decoder, so the
        // samples converge on the continuous decode rather than equal it.
        let later = media
            .audio_from(cutlass_model::Micros(1_000_000), 4800)
            .expect("audio");
        std::fs::remove_file(&path).expect("remove");
        let later = later.as_f32().expect("f32");
        assert_eq!(later.len(), 2 * 4800);
        let start = 2 * (120 + 48_000);
        let (mut signal, mut noise) = (0.0f64, 0.0f64);
        for (index, value) in later.iter().enumerate() {
            let want = f64::from(expected[start + index]);
            signal += want * want;
            noise += (f64::from(*value) - want).powi(2);
        }
        let snr = 10.0 * (signal / noise.max(1e-30)).log10();
        assert!(snr > 30.0, "SNR {snr:.1} dB after a seek");
    }

    /// Opus at 48 kHz, two seconds of a sine, written to a WebM file whose
    /// Segment tick is `scale` nanoseconds. Returns what the Rust decoder
    /// gives for every packet in a row, pre-skip included.
    fn opus_webm(path: &std::path::Path, scale: u64) -> Vec<f32> {
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        let samples: Vec<f32> = (0..2 * 96_000)
            .map(|i| ((i as f32) * 0.011).sin() * 0.4)
            .collect();
        let mut spec = CodecParams::audio(CodecId::Opus, 48_000, ChannelLayout::stereo());
        spec.bitrate = 128_000;
        let mut encoder = cutlass_opus::OpusEncoder::open(&spec).expect("encoder");
        let pcm = Pcm::from_f32(48_000, ChannelLayout::stereo(), samples).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
        packets.extend(encoder.drain().expect("drain"));
        let mut mux =
            cutlass_matroska::MatroskaMux::webm(std::fs::File::create(path).expect("create"))
                .with_timestamp_scale(scale);
        let params =
            StreamParams::try_audio(StreamCodec::Known(CodecId::Opus), 48_000, 2, Vec::new())
                .expect("params");
        let track = mux
            .add_stream(NewStream {
                params,
                timescale: Timescale::new(48_000),
                language: None,
            })
            .expect("stream");
        let mut ticks = 0;
        for packet in &packets {
            for side in &packet.side {
                if let SideData::Config(head) = side {
                    mux.set_config(track, head).expect("head");
                }
            }
            let timestamp =
                Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                    .expect("timestamp");
            let out = Packet::try_new(
                track.get(),
                packet.data.clone(),
                timestamp,
                Timescale::new(48_000),
                true,
            )
            .expect("packet");
            mux.write_packet(&out).expect("write");
            ticks += packet.duration;
        }
        mux.finish(&[TrackDuration {
            track,
            timescale: Timescale::new(48_000),
            ticks,
        }])
        .expect("finish");
        drop(mux);
        let mut decoder = cutlass_opus::OpusDecoder::open(&spec).expect("decoder");
        let mut expected = Vec::new();
        for packet in &packets {
            expected.extend(decoder.decode(&packet.data).expect("decode"));
        }
        expected
    }

    /// A `.webm` file with Opus opens, plays from the start exactly what the
    /// Rust decoder gives after the pre-skip, and converges on it after a
    /// seek. The Segment tick here is 0.5 ms, so the 2.5 ms pre-skip is a
    /// whole number of ticks.
    #[test]
    fn a_webm_opus_file_opens_seeks_and_decodes_after_the_pre_skip() {
        let path =
            std::env::temp_dir().join(format!("cutlass-readers-opus-{}.webm", std::process::id()));
        let expected = opus_webm(&path, 500_000);
        let readers = installed_readers();
        let info = readers.probe(&path).expect("probe");
        // As for an `.opus` file, the duration is what plays: the 2.5 ms
        // pre-skip is not counted.
        assert_eq!(info.duration.map(|d| d.0), Some(2_000_000));
        let mut media = readers.open(&path).expect("open");
        let first = media
            .audio_from(cutlass_model::Micros(0), 4800)
            .expect("audio");
        let first = first.as_f32().expect("f32");
        assert_eq!(first.len(), 2 * 4800);
        for (index, value) in first.iter().enumerate() {
            assert!(
                (value - expected[2 * 120 + index]).abs() < 1e-6,
                "sample {index}"
            );
        }
        let later = media
            .audio_from(cutlass_model::Micros(1_000_000), 4800)
            .expect("audio");
        std::fs::remove_file(&path).expect("remove");
        let later = later.as_f32().expect("f32");
        assert_eq!(later.len(), 2 * 4800);
        let start = 2 * (120 + 48_000);
        let (mut signal, mut noise) = (0.0f64, 0.0f64);
        for (index, value) in later.iter().enumerate() {
            let want = f64::from(expected[start + index]);
            signal += want * want;
            noise += (f64::from(*value) - want).powi(2);
        }
        let snr = 10.0 * (signal / noise.max(1e-30)).log10();
        assert!(snr > 30.0, "SNR {snr:.1} dB after a seek");
    }

    /// At the usual 1 ms Segment tick, the 2.5 ms pre-skip is stored as the
    /// CodecDelay in nanoseconds and the stream's edit counts whole ticks
    /// (3 ms), but the reader takes the pre-skip in samples from the trim and
    /// starts on exactly the sample after it, from the start and after a
    /// seek.
    #[test]
    fn a_millisecond_webm_starts_after_the_exact_opus_pre_skip() {
        let path = std::env::temp_dir().join(format!(
            "cutlass-readers-opus-ms-{}.webm",
            std::process::id()
        ));
        let expected = opus_webm(&path, 1_000_000);
        let mut media = installed_readers().open(&path).expect("open");
        let first = media
            .audio_from(cutlass_model::Micros(0), 480)
            .expect("audio");
        let first = first.as_f32().expect("f32");
        assert_eq!(first.len(), 2 * 480);
        for (index, value) in first.iter().enumerate() {
            assert!(
                (value - expected[2 * 120 + index]).abs() < 1e-6,
                "sample {index}"
            );
        }
        // Mid-stream, after a seek, the decoder converges on the same
        // samples: a 24-sample slip would show as noise here.
        let later = media
            .audio_from(cutlass_model::Micros(1_000_000), 4800)
            .expect("audio");
        std::fs::remove_file(&path).expect("remove");
        let later = later.as_f32().expect("f32");
        assert_eq!(later.len(), 2 * 4800);
        let start = 2 * (120 + 48_000);
        let (mut signal, mut noise) = (0.0f64, 0.0f64);
        for (index, value) in later.iter().enumerate() {
            let want = f64::from(expected[start + index]);
            signal += want * want;
            noise += (f64::from(*value) - want).powi(2);
        }
        let snr = 10.0 * (signal / noise.max(1e-30)).log10();
        assert!(snr > 30.0, "SNR {snr:.1} dB after a seek");
    }

    /// An `.ogg` Vorbis file opens, probes, and plays the decoder's own
    /// samples from the start and after a seek. There is no encoder delay.
    #[test]
    fn an_ogg_vorbis_file_opens_seeks_and_decodes() {
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        let path =
            std::env::temp_dir().join(format!("cutlass-readers-vorbis-{}.ogg", std::process::id()));
        let rate = 44_100_u32;
        let frames = rate as usize * 2;
        let samples: Vec<f32> = (0..frames * 2)
            .map(|i| ((i as f32) * 0.02).sin() * 0.25)
            .collect();
        let spec = CodecParams::audio(CodecId::Vorbis, rate, ChannelLayout::stereo());
        let mut encoder = cutlass_vorbis::VorbisEncoder::open(&spec).expect("encoder");
        let pcm = Pcm::from_f32(rate, ChannelLayout::stereo(), samples).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
        packets.extend(encoder.drain().expect("drain"));
        let config = packets
            .iter()
            .find_map(|packet| {
                packet.side.iter().find_map(|side| match side {
                    SideData::Config(config) => Some(config.clone()),
                    _ => None,
                })
            })
            .expect("headers");
        let mut mux = cutlass_ogg::OggMux::new(std::fs::File::create(&path).expect("create"));
        let params =
            StreamParams::try_audio(StreamCodec::Known(CodecId::Vorbis), rate, 2, config.clone())
                .expect("params");
        let track = mux
            .add_stream(NewStream {
                params,
                timescale: Timescale::new(rate),
                language: None,
            })
            .expect("stream");
        let mut ticks = 0;
        for packet in &packets {
            let timestamp =
                Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                    .expect("timestamp");
            let out = Packet::try_new(
                track.get(),
                packet.data.clone(),
                timestamp,
                Timescale::new(rate),
                true,
            )
            .expect("packet");
            mux.write_packet(&out).expect("write");
            ticks += packet.duration;
        }
        mux.finish(&[TrackDuration {
            track,
            timescale: Timescale::new(rate),
            ticks,
        }])
        .expect("finish");
        drop(mux);

        let mut decoder = cutlass_vorbis::VorbisDecoder::from_config(&config).expect("decoder");
        let mut expected = Vec::new();
        for packet in &packets {
            expected.extend(decoder.decode(&packet.data).expect("decode"));
        }
        expected.truncate(frames * 2);

        let readers = installed_readers();
        let info = readers.probe(&path).expect("probe");
        assert_eq!(info.duration.map(|d| d.0), Some(2_000_000));
        let mut media = readers.open(&path).expect("open");
        let window = 4_096_usize;
        let first = media
            .audio_from(cutlass_model::Micros(0), window as u32)
            .expect("audio");
        let first = first.as_f32().expect("f32");
        assert_eq!(first, &expected[..window * 2]);
        let later = media
            .audio_from(cutlass_model::Micros(1_000_000), window as u32)
            .expect("seek");
        std::fs::remove_file(&path).expect("remove");
        let later = later.as_f32().expect("f32");
        let at = rate as usize * 2;
        assert_eq!(later, &expected[at..at + window * 2]);
    }

    /// A second and a half of a 440 Hz tone, left, and half of it inverted,
    /// right, at 16 bits.
    fn flac_source(rate: u32) -> Vec<i32> {
        (0..rate as usize * 3 / 2)
            .flat_map(|i| {
                let t = i as f64 / f64::from(rate);
                let left = (8000.0 * (t * 440.0 * std::f64::consts::TAU).sin()) as i32;
                [left, -left / 2]
            })
            .collect()
    }

    /// `source`, interleaved stereo, as a native FLAC file.
    fn flac_bytes(rate: u32, source: &[i32]) -> Vec<u8> {
        let settings = cutlass_flac::Settings::level(5).expect("level");
        let mut encoder = cutlass_flac::FlacEncoder::new(rate, 2, 16, settings).expect("encoder");
        let mut frames = encoder.encode(source).expect("encode");
        frames.extend(encoder.finish().expect("finish"));
        let mut mux = cutlass_flac_container::FlacMux::new(std::io::Cursor::new(Vec::new()));
        let params = StreamParams::try_audio(
            StreamCodec::Known(CodecId::Flac),
            rate,
            2,
            encoder.stream_info().to_bytes().to_vec(),
        )
        .expect("params");
        let track = mux
            .add_stream(NewStream {
                params,
                timescale: Timescale::new(rate),
                language: None,
            })
            .expect("stream");
        let mut ticks = 0;
        for frame in frames {
            let pts = i64::try_from(frame.first_sample).expect("pts");
            let duration = i64::from(frame.samples);
            let timestamp =
                Timestamp::try_new(Some(pts), Some(pts), Some(duration)).expect("timestamp");
            let packet = Packet::try_new(0, frame.data, timestamp, Timescale::new(rate), true)
                .expect("packet");
            mux.write_packet(&packet).expect("write");
            ticks += duration;
        }
        mux.finish(&[TrackDuration {
            track,
            timescale: Timescale::new(rate),
            ticks,
        }])
        .expect("finish");
        mux.into_inner().into_inner()
    }

    #[test]
    fn a_flac_file_opens_seeks_and_decodes_exactly() {
        let path =
            std::env::temp_dir().join(format!("cutlass-readers-flac-{}.flac", std::process::id()));
        let rate = 44_100u32;
        let source = flac_source(rate);
        std::fs::write(&path, flac_bytes(rate, &source)).expect("write");
        let readers = installed_readers();
        let info = readers.probe(&path).expect("probe");
        assert_eq!(info.duration.map(|d| d.0), Some(1_500_000));
        let mut media = readers.open(&path).expect("open");
        let pcm = media
            .audio_from(cutlass_model::Micros(1_000_000), 1000)
            .expect("audio");
        std::fs::remove_file(&path).expect("remove");
        let got = pcm.as_f32().expect("f32");
        let start = rate as usize * 2;
        for (index, value) in got.iter().enumerate() {
            let expected = source[start + index] as f32 / 32_767.0;
            assert!((value - expected).abs() < 1e-6, "sample {index}");
        }
    }

    /// `source`, 16-bit stereo at `rate`, as FLAC in an MP4 from the box
    /// writer, with the encoder's 34-byte STREAMINFO as the configuration.
    /// The app exports FLAC only to `.flac` files, so `Mp4Mux` takes no FLAC.
    fn flac_mp4(path: &std::path::Path, rate: u32, source: &[i16]) {
        use cutlass_isobmff::Mux as _;

        let samples: Vec<i32> = source.iter().map(|sample| i32::from(*sample)).collect();
        let settings = cutlass_flac::Settings::level(5).expect("level");
        let mut encoder = cutlass_flac::FlacEncoder::new(rate, 2, 16, settings).expect("encoder");
        let mut frames = encoder.encode(&samples).expect("encode");
        frames.extend(encoder.finish().expect("finish"));
        let mut mux = cutlass_isobmff::IsoBmffMux::new(
            std::fs::File::create(path).expect("create"),
            cutlass_isobmff::MuxOptions {
                brand: cutlass_isobmff::FileBrand::M4a,
                ..Default::default()
            },
        );
        let scale = cutlass_isobmff::Timescale(rate);
        let mut params = cutlass_isobmff::StreamParams::audio(
            cutlass_isobmff::CodecId::Flac,
            scale,
            rate,
            2,
            16,
            cutlass_isobmff::SampleFormat::Unknown,
        );
        params.extradata = encoder.stream_info().to_bytes().to_vec();
        let track = mux.add_stream(&params).expect("stream");
        for frame in frames {
            let pts = i64::try_from(frame.first_sample).expect("pts");
            mux.write_packet(&cutlass_isobmff::Packet {
                track_id: track,
                payload: frame.data,
                dts: pts,
                pts,
                duration: frame.samples,
                timescale: scale,
                keyframe: true,
            })
            .expect("write");
        }
        mux.finish_into().expect("finish");
    }

    /// Every sample the desktop readers play from a 16-bit FLAC track,
    /// interleaved. The decoder gives `s / 32767`, which this undoes.
    fn play_flac_s16(path: &std::path::Path) -> Vec<i16> {
        let mut media = installed_readers().open(path).expect("open");
        let mut out = Vec::new();
        while let Some(ready) = media.pull_audio().expect("pull") {
            let floats = ready.pcm.as_f32().expect("f32");
            out.extend(floats.iter().map(|value| (value * 32_767.0).round() as i16));
        }
        out
    }

    /// A FLAC track in an MP4 opens at its own rate and plays exactly what
    /// was encoded, from the start and after a seek. At 96 kHz the sample
    /// entry's 16-bit rate field cannot hold the rate, so it comes from
    /// STREAMINFO.
    #[test]
    fn a_flac_track_in_an_mp4_opens_seeks_and_decodes_exactly() {
        for rate in [44_100_u32, 96_000] {
            let path = std::env::temp_dir().join(format!(
                "cutlass-readers-flac-mp4-{rate}-{}.m4a",
                std::process::id()
            ));
            let source = test_signal(rate as usize * 3 / 2);
            flac_mp4(&path, rate, &source);
            let readers = installed_readers();
            let info = readers.probe(&path).expect("probe");
            assert_eq!(info.duration.map(|d| d.0), Some(1_500_000), "{rate}");
            let mut media = readers.open(&path).expect("open");
            let rates: Vec<u32> = media
                .info()
                .streams
                .iter()
                .filter_map(|stream| stream.sample_rate)
                .collect();
            assert_eq!(rates, [rate]);
            let later = media
                .audio_from(cutlass_model::Micros(1_000_000), 1_000)
                .expect("seek");
            let later: Vec<i16> = later
                .as_f32()
                .expect("f32")
                .iter()
                .map(|value| (value * 32_767.0).round() as i16)
                .collect();
            let start = rate as usize * 2;
            assert_eq!(later, &source[start..start + 2_000], "{rate}");
            assert_eq!(play_flac_s16(&path), source, "{rate}");
            std::fs::remove_file(&path).expect("remove");
        }
    }

    /// FFmpeg's FLAC in MP4 plays here sample for sample, at 44.1 kHz and
    /// at 96 kHz, where FFmpeg writes 48000 in the sample entry. FFmpeg
    /// plays this writer's file sample for sample too. Skipped without
    /// FFmpeg.
    #[test]
    fn ffmpeg_flac_in_mp4_plays_here_and_ours_plays_in_ffmpeg() {
        if !tool_exists("ffmpeg") {
            eprintln!("skipped: ffmpeg is not on PATH");
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "cutlass-readers-flac-oracle-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        for rate in [44_100_u32, 96_000] {
            let source = test_signal(rate as usize);
            let wav = dir.join("source.wav");
            std::fs::write(&wav, s16_wav(rate, 2, &source)).expect("wav");
            let theirs = dir.join(format!("theirs-{rate}.mp4"));
            run_tool(
                "ffmpeg",
                &[
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    path_str(&wav),
                    "-c:a",
                    "flac",
                    path_str(&theirs),
                ],
            );
            let media = installed_readers().open(&theirs).expect("open");
            let rates: Vec<u32> = media
                .info()
                .streams
                .iter()
                .filter_map(|stream| stream.sample_rate)
                .collect();
            assert_eq!(rates, [rate]);
            assert_eq!(play_flac_s16(&theirs), source, "ffmpeg's at {rate}");

            let ours = dir.join(format!("ours-{rate}.m4a"));
            flac_mp4(&ours, rate, &source);
            assert_eq!(ffmpeg_s16(&ours, &dir), source, "ours at {rate}");
        }
        std::fs::remove_dir_all(&dir).expect("remove");
    }

    /// An ID3v2.3 tag of `body` bytes after its header: a title frame, then
    /// padding, as taggers leave room to grow.
    fn id3v2_tag(body: usize) -> Vec<u8> {
        let size = u32::try_from(body).expect("size");
        let mut tag = b"ID3\x03\x00\x00".to_vec();
        tag.extend(
            (0..4)
                .rev()
                .map(|shift| u8::try_from((size >> (7 * shift)) & 0x7F).expect("seven bits")),
        );
        let title = b"\x00Cutlass test tone";
        tag.extend(b"TIT2");
        tag.extend(u32::try_from(title.len()).expect("len").to_be_bytes());
        tag.extend([0, 0]);
        tag.extend(title);
        tag.resize(10 + body, 0);
        tag
    }

    /// Taggers put ID3v2 in front of `fLaC`. A short tag ends inside the
    /// 4 KiB header the readers probe. Cover art makes one longer, which the
    /// probe takes for MP3 and the MP3 opener hands back to FLAC. Both play
    /// the samples written, from the start and after a seek, and FFmpeg
    /// reads the same files to the same samples.
    #[test]
    fn a_flac_file_behind_an_id3v2_tag_opens_seeks_and_decodes_exactly() {
        let rate = 44_100u32;
        let source = flac_source(rate);
        let bare = flac_bytes(rate, &source);
        let ffmpeg = tool_exists("ffmpeg");
        for body in [1_000usize, 300_000] {
            let path = std::env::temp_dir().join(format!(
                "cutlass-readers-id3-flac-{}-{body}.flac",
                std::process::id()
            ));
            let mut bytes = id3v2_tag(body);
            bytes.extend(&bare);
            std::fs::write(&path, &bytes).expect("write");
            let readers = installed_readers();
            let info = readers.probe(&path).expect("probe");
            assert_eq!(info.duration.map(|d| d.0), Some(1_500_000), "tag {body}");
            let mut media = readers.open(&path).expect("open");
            for (at, frames) in [(0usize, 4096u32), (rate as usize, 1000)] {
                let micros = i64::try_from(at as u64 * 1_000_000 / u64::from(rate)).expect("us");
                let pcm = media
                    .audio_from(cutlass_model::Micros(micros), frames)
                    .expect("audio");
                let got = pcm.as_f32().expect("f32");
                assert_eq!(got.len(), frames as usize * 2, "tag {body} at {at}");
                for (index, value) in got.iter().enumerate() {
                    let expected = source[at * 2 + index] as f32 / 32_767.0;
                    assert!(
                        (value - expected).abs() < 1e-6,
                        "tag {body} at {at}: sample {index}"
                    );
                }
            }
            if ffmpeg {
                let out = std::process::Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(&path)
                    .args(["-map", "0:a", "-f", "s16le", "-"])
                    .output()
                    .expect("ffmpeg");
                assert!(out.status.success(), "ffmpeg refused tag {body}");
                let decoded: Vec<i32> = out
                    .stdout
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| i32::from(i16::from_le_bytes(*pair)))
                    .collect();
                assert_eq!(decoded, source, "ffmpeg, tag {body}");
            }
            std::fs::remove_file(&path).expect("remove");
        }
        if !ffmpeg {
            eprintln!("ffmpeg: skipped");
        }
    }

    #[test]
    fn an_iphone_movie_with_spatial_audio_plays_its_picture_and_aac_sound() {
        // Recent iPhones store an `apac` spatial-audio track beside the AAC.
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/IMG_9197.mov");
        if !path.is_file() {
            eprintln!("skipped: {} is missing", path.display());
            return;
        }
        let mut media = installed_readers().open(&path).expect("open");
        let held = media
            .decode_at(
                cutlass_model::Micros(1_000_000),
                &cutlass_model::TimeRange::new(0, 10_000_000),
            )
            .expect("picture");
        assert_eq!((held.frame.width(), held.frame.height()), (3840, 2160));
        let sound = media.pull_audio().expect("pull").expect("pcm");
        assert_eq!(sound.pcm.rate, 48_000);
    }

    /// The first picture of an AV1 file from `crates/codecs/av1/tests/mp4`,
    /// decoded by the Rust decoder: its coded format and its RGBA.
    fn av1_software_picture(name: &str) -> (cutlass_decode::PixelFormat, (u32, u32), Vec<u8>) {
        software_picture("av1", name)
    }

    /// The first picture of `name` in `crates/codecs/<codec>/tests/mp4`,
    /// decoded with hardware decode off: its coded format and its RGBA.
    fn software_picture(
        codec: &str,
        name: &str,
    ) -> (cutlass_decode::PixelFormat, (u32, u32), Vec<u8>) {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/codecs")
            .join(codec)
            .join("tests/mp4")
            .join(name);
        let software = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let readers = super::readers_with(crate::register_codecs_with(&software).0);
        let mut media = readers.open(&path).expect(name);
        let held = media
            .decode_at(
                cutlass_model::Micros(0),
                &cutlass_model::TimeRange::new(0, 1_000_000),
            )
            .expect(name);
        let cutlass_engine::DecodedFrame::Coded { pixel, .. } = &held.frame else {
            panic!("{name}: not a coded picture");
        };
        let size = (held.frame.width(), held.frame.height());
        let cutlass_picture::Picture::Cpu(bytes) =
            cutlass_engine::decoded_picture(&held.frame).expect(name)
        else {
            panic!("{name}: not on the CPU");
        };
        (*pixel, size, bytes.into_rgba())
    }

    #[test]
    fn av1_of_every_depth_and_chroma_layout_becomes_a_picture() {
        use cutlass_decode::PixelFormat as P;
        // aomenc and SVT-AV1 streams that FFmpeg copied into MP4: HDR10
        // 10-bit, 4:4:4, 4:2:2 at 10 bits, 12-bit 4:2:0 and 4:4:4, and GBR.
        for (name, pixel, size) in [
            ("hdr10.mp4", P::Yuv420p10, (64, 64)),
            ("yuv444.mp4", P::Yuv444p, (64, 64)),
            ("yuv422-10.mp4", P::Yuv422p10, (64, 64)),
            ("yuv420-12.mp4", P::Yuv420p12, (64, 64)),
            ("yuv444-12.mp4", P::Yuv444p12, (64, 64)),
            ("gbr.mp4", P::Gbrp, (128, 128)),
        ] {
            let (got, got_size, rgba) = av1_software_picture(name);
            assert_eq!(got, pixel, "{name}");
            assert_eq!(got_size, size, "{name}");
            assert_eq!(rgba.len(), (size.0 * size.1 * 4) as usize, "{name}");
            assert!(rgba.chunks(4).all(|p| p[3] == 255), "{name}");
            // A picture, not one flat value.
            assert!(rgba.chunks(4).any(|p| p[..3] != rgba[..3]), "{name}");
        }
    }

    #[test]
    fn hevc_four_two_two_and_four_four_four_open_on_the_rust_decoder() {
        use cutlass_decode::PixelFormat as P;
        // x265 streams that FFmpeg wrote as MP4, studio swing BT.709: 0x4080C0
        // above 0xC08040. Chroma rows read as 4:2:0 would paint the lower
        // half in the upper half's color.
        for (name, pixel) in [("yuv422-10.mp4", P::Yuv422p10), ("yuv444.mp4", P::Yuv444p)] {
            let (got, size, rgba) = software_picture("hevc", name);
            assert_eq!(got, pixel, "{name}");
            assert_eq!(size, (128, 96), "{name}");
            for (row, want) in [(12, [64i32, 128, 192]), (84, [192, 128, 64])] {
                for (channel, want) in want.into_iter().enumerate() {
                    let got = i32::from(rgba[4 * (row * 128 + 64) + channel]);
                    assert!(
                        (got - want).abs() <= 5,
                        "{name} row {row} channel {channel}: {got}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_avif_still_decodes_with_the_rust_decoder() {
        // SVT-AV1 stills FFmpeg wrote as AVIF: a flat 0x4080C0, full range
        // with the BT.709 matrix, and FFmpeg's test pattern.
        let (pixel, size, rgba) = av1_software_picture("flat.avif");
        assert_eq!(pixel, cutlass_decode::PixelFormat::Yuv420p);
        assert_eq!(size, (128, 96));
        for (channel, want) in [64i32, 128, 192].into_iter().enumerate() {
            let got = i32::from(rgba[4 * (48 * 128 + 64) + channel]);
            assert!((got - want).abs() <= 3, "channel {channel}: {got}");
        }
        let (pixel, size, rgba) = av1_software_picture("pattern.avif");
        assert_eq!(pixel, cutlass_decode::PixelFormat::Yuv420p);
        assert_eq!(size, (320, 180));
        assert!(rgba.chunks(4).any(|p| p[..3] != rgba[..3]));
    }

    #[test]
    fn av1_full_range_and_a_bt601_matrix_come_out_in_the_color_that_went_in() {
        // SVT-AV1, a flat 0x4080C0: once full range with the BT.709 matrix
        // (libdav1d decodes Y 119, U 167, V 92), once studio swing with the
        // BT.601 matrix (Y 116, U 166, V 95). Read as studio swing BT.709,
        // the first would come out near (55, 120, 197) and the second near
        // (53, 123, 197).
        for name in ["full709.mp4", "limited601.mp4"] {
            let (pixel, size, rgba) = av1_software_picture(name);
            assert_eq!(pixel, cutlass_decode::PixelFormat::Yuv420p);
            assert_eq!(size, (64, 64));
            for (channel, want) in [64i32, 128, 192].into_iter().enumerate() {
                let got = i32::from(rgba[4 * (32 * 64 + 32) + channel]);
                assert!((got - want).abs() <= 3, "{name} channel {channel}: {got}");
            }
        }
    }

    const AV1_SIZE: (u32, u32) = (96, 64);
    const AV1_FRAMES: u32 = 10;

    /// The RGBA picture `index` of the AV1 movie: a gradient that moves.
    fn av1_rgba(index: u32) -> Vec<u8> {
        let (w, h) = AV1_SIZE;
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [
                    (40 + (x * 2 + index * 6) % 160) as u8,
                    (60 + (y * 2) % 120) as u8,
                    (200 - (x + y) % 100) as u8,
                    255,
                ]
            })
            .collect()
    }

    /// What export does with the Rust AV1 encoder: RGBA frames through the
    /// installed encode factory, the packets and the `av1C` record into
    /// `mux`. Returns the record.
    fn av1_into<M: Mux>(mux: &mut M) -> Vec<u8> {
        use cutlass_decode::{CodecParams, PixelFormat, SideData};
        use cutlass_encode::{CpuFrame, FrameInput, FrameTime};

        let software = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let (_, encoders) = crate::register_codecs_with(&software);
        let (w, h) = AV1_SIZE;
        let mut params = CodecParams::with_format(CodecId::Av1, w, h, PixelFormat::Rgba8);
        params.bitrate = 400_000;
        let mut encoder = encoders
            .open(&params)
            .expect("the Rust AV1 encoder takes RGBA");
        assert_eq!(encoder.codec(), CodecId::Av1);
        let mut packets = Vec::new();
        for index in 0..AV1_FRAMES {
            let time = FrameTime::new(i64::from(index), 1, 30).expect("time");
            let frame =
                CpuFrame::new(w, h, PixelFormat::Rgba8, av1_rgba(index), time).expect("frame");
            packets.extend(encoder.push_frame(&FrameInput::Cpu(frame)).expect("push"));
        }
        packets.extend(encoder.drain().expect("drain"));
        assert_eq!(packets.len(), AV1_FRAMES as usize);
        let configs: Vec<&Vec<u8>> = packets
            .iter()
            .flat_map(|packet| &packet.side)
            .filter_map(|side| match side {
                SideData::Config(bytes) => Some(bytes),
                _ => None,
            })
            .collect();
        assert_eq!(configs.len(), 1, "one av1C record");
        assert!(matches!(packets[0].side.first(), Some(SideData::Config(_))));
        let config = configs[0].clone();
        assert_eq!(config[0], 0x81);

        let size = cutlass_codec::FrameSize::try_new(w, h).expect("size");
        let track = mux
            .add_stream(NewStream {
                params: StreamParams::video(StreamCodec::Known(CodecId::Av1), size, Vec::new()),
                timescale: Timescale::new(30),
                language: None,
            })
            .expect("track");
        mux.set_config(track, &config).expect("config");
        for packet in &packets {
            let time =
                Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                    .expect("time");
            let out = Packet::try_new(
                track.get(),
                packet.data.clone(),
                time,
                Timescale::new(30),
                packet.keyframe,
            )
            .expect("packet");
            mux.write_packet(&out).expect("write");
        }
        mux.finish(&[TrackDuration {
            track,
            timescale: Timescale::new(30),
            ticks: i64::from(AV1_FRAMES),
        }])
        .expect("finish");
        config
    }

    /// Every picture of the AV1 movie at `path` through the installed
    /// readers with the Rust decoder: the packed 4:2:0 bytes, and the first
    /// picture's RGBA.
    fn av1_read_back(path: &std::path::Path) -> (Vec<u8>, Vec<u8>) {
        let software = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let readers = super::readers_with(crate::register_codecs_with(&software).0);
        let info = readers.probe(path).expect("probe");
        assert_eq!(
            (info.width, info.height),
            (Some(AV1_SIZE.0), Some(AV1_SIZE.1))
        );
        let length = info.duration.expect("duration").0;
        let want = i64::from(AV1_FRAMES) * 1_000_000 / 30;
        assert!((length - want).abs() <= 34_000, "{length} against {want}");
        let mut media = readers.open(path).expect("open");
        let mut yuv = Vec::new();
        let mut first = Vec::new();
        for index in 0..AV1_FRAMES {
            // The middle of each picture's time.
            let at = cutlass_model::Micros((i64::from(index) * 2 + 1) * 1_000_000 / 60);
            let held = media
                .decode_at(at, &cutlass_model::TimeRange::new(0, 10_000_000))
                .expect("picture");
            let cutlass_engine::DecodedFrame::Coded { pixel, bytes, .. } = &held.frame else {
                panic!("not a coded picture");
            };
            assert_eq!(*pixel, cutlass_decode::PixelFormat::Yuv420p);
            assert_eq!((held.frame.width(), held.frame.height()), AV1_SIZE);
            yuv.extend_from_slice(bytes);
            if index == 0 {
                let cutlass_picture::Picture::Cpu(rgba) =
                    cutlass_engine::decoded_picture(&held.frame).expect("picture")
                else {
                    panic!("not on the CPU");
                };
                first = rgba.into_rgba();
            }
        }
        (yuv, first)
    }

    /// Peak signal to noise of the red, green and blue of two RGBA pictures.
    fn rgb_psnr(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut sum = 0.0f64;
        let mut count = 0.0f64;
        for (pa, pb) in a.chunks(4).zip(b.chunks(4)) {
            for channel in 0..3 {
                let d = f64::from(pa[channel]) - f64::from(pb[channel]);
                sum += d * d;
                count += 1.0;
            }
        }
        10.0 * (255.0 * 255.0 / (sum / count).max(1e-9)).log10()
    }

    /// FFmpeg's libdav1d decodes `path` to `ours`, and ffprobe reads AV1
    /// tagged BT.709. Skipped without FFmpeg.
    fn av1_matches_ffmpeg(path: &std::path::Path, ours: &[u8]) {
        use std::process::Command;
        let Ok(probe) = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,color_range,color_space,color_primaries,color_transfer,nb_read_frames",
                "-count_frames",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(path)
            .output()
        else {
            eprintln!("skipped: ffprobe is missing");
            return;
        };
        assert!(
            probe.status.success(),
            "ffprobe: {}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let text = String::from_utf8_lossy(&probe.stdout);
        for line in [
            "codec_name=av1",
            "pix_fmt=yuv420p",
            "width=96",
            "height=64",
            "color_range=tv",
            "color_space=bt709",
            "color_primaries=bt709",
            "color_transfer=bt709",
            "nb_read_frames=10",
        ] {
            assert!(text.contains(line), "ffprobe has no {line}: {text}");
        }
        let decoded = Command::new("ffmpeg")
            .args(["-v", "error", "-c:v", "libdav1d", "-i"])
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
            .expect("ffmpeg");
        if !decoded.status.success() {
            let message = String::from_utf8_lossy(&decoded.stderr);
            if message.contains("libdav1d") && message.contains("Unknown decoder") {
                eprintln!("skipped: this ffmpeg has no libdav1d");
                return;
            }
            panic!("ffmpeg: {message}");
        }
        assert!(
            decoded.stdout == ours,
            "libdav1d decodes the file differently"
        );
    }

    #[test]
    fn an_av1_export_to_mp4_opens_here_and_in_ffmpeg() {
        let path =
            std::env::temp_dir().join(format!("cutlass-readers-av1-{}.mp4", std::process::id()));
        let mut mux = cutlass_isobmff::Mp4Mux::new(std::fs::File::create(&path).expect("create"));
        let config = av1_into(&mut mux);
        drop(mux);
        // The sample entry holds the record.
        let file = std::fs::read(&path).expect("read");
        let at = file
            .windows(4)
            .position(|bytes| bytes == b"av1C")
            .expect("an av1C box");
        let size = u32::from_be_bytes(file[at - 4..at].try_into().expect("size")) as usize;
        assert_eq!(&file[at + 4..at - 4 + size], config.as_slice());
        let (yuv, first) = av1_read_back(&path);
        assert_eq!(yuv.len(), (96 * 64 * 3 / 2 * AV1_FRAMES) as usize);
        // The picture that went in comes back, through the coding and the
        // BT.709 studio swing both ends agree on.
        let psnr = rgb_psnr(&first, &av1_rgba(0));
        assert!(psnr > 30.0, "first picture {psnr:.1} dB");
        av1_matches_ffmpeg(&path, &yuv);
        std::fs::remove_file(&path).expect("remove");
    }

    #[test]
    fn an_av1_export_to_webm_opens_here_and_in_ffmpeg() {
        let path =
            std::env::temp_dir().join(format!("cutlass-readers-av1-{}.webm", std::process::id()));
        let mut mux =
            cutlass_matroska::MatroskaMux::webm(std::fs::File::create(&path).expect("create"));
        av1_into(&mut mux);
        drop(mux);
        let (yuv, first) = av1_read_back(&path);
        assert_eq!(yuv.len(), (96 * 64 * 3 / 2 * AV1_FRAMES) as usize);
        let psnr = rgb_psnr(&first, &av1_rgba(0));
        assert!(psnr > 30.0, "first picture {psnr:.1} dB");
        av1_matches_ffmpeg(&path, &yuv);
        std::fs::remove_file(&path).expect("remove");
    }

    #[test]
    fn a_fragmented_movie_without_sidx_or_mfra_decodes_the_picture_at_two_seconds() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !path.is_file() {
            eprintln!("skipped: {} is missing", path.display());
            return;
        }
        let mut media = installed_readers().open(&path).expect("open");
        let at = cutlass_model::Micros(2_000_000);
        let held = media
            .decode_at(at, &cutlass_model::TimeRange::new(0, 10_000_000))
            .expect("picture at 2 s");
        assert!(held.start.0 <= at.0 && at.0 < held.end.0);
        assert_eq!(held.frame.width(), 1920);
        assert_eq!(held.frame.height(), 1080);
    }

    /// Transport streams from FFmpeg open through the installed readers,
    /// decode a picture half a second in, and play their sound.
    #[test]
    fn transport_streams_play_their_picture_and_sound() {
        let fixtures = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/containers/mpegts/tests/fixtures");
        for name in [
            "h264_aac.ts",
            "hevc_ac3.ts",
            "h264_eac3.m2ts",
            "h264_opus.ts",
        ] {
            let path = fixtures.join(name);
            // The length counts from the first picture, which a transport
            // stream shows about 1.4 s into its clock.
            let length = installed_readers().probe(&path).expect(name).duration;
            let length = length.expect(name).0;
            assert!(
                (1_150_000..=1_300_000).contains(&length),
                "{name}: {length}"
            );
            let mut media = installed_readers().open(&path).expect(name);
            let at = cutlass_model::Micros(500_000);
            let held = media
                .decode_at(at, &cutlass_model::TimeRange::new(0, 1_200_000))
                .expect(name);
            assert!(held.start.0 <= at.0 && at.0 < held.end.0, "{name}");
            assert_eq!(
                (held.frame.width(), held.frame.height()),
                (96, 64),
                "{name}"
            );
            // Asked for by its time: a picture the platform decodes comes
            // out some packets after it went in, so how much of the file
            // is left unread after one varies from run to run.
            let sound = media.audio_from(at, 4_800).expect(name);
            assert_eq!(sound.rate, 48_000, "{name}");
            let samples = sound.as_f32().expect(name);
            assert_eq!(samples.len(), 4_800 * sound.layout.len(), "{name}");
            assert!(samples.iter().any(|sample| *sample != 0.0), "{name}");
        }
    }

    fn mp3_fixture() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/codecs/mp3/tests/fixtures/sine_44100_j128_crc.mp3")
    }

    /// Amplitude and phase lag, in samples, of a 1 kHz sine fitted to the
    /// left channel of interleaved stereo that should start at `t0` seconds.
    fn sine_fit(samples: &[f32], rate: f64, t0: f64) -> (f64, f64) {
        let w = 2.0 * std::f64::consts::PI * 1000.0 / rate;
        let (mut xs, mut xc, mut ss, mut cc) = (0.0, 0.0, 0.0, 0.0);
        for (i, sample) in samples.iter().step_by(2).enumerate() {
            let t = (i as f64 + t0 * rate) * w;
            xs += f64::from(*sample) * t.sin();
            xc += f64::from(*sample) * t.cos();
            ss += t.sin() * t.sin();
            cc += t.cos() * t.cos();
        }
        let (a, b) = (xs / ss, xc / cc);
        (a.hypot(b), -b.atan2(a) / w)
    }

    #[test]
    fn an_mp3_plays_through_the_rust_decoder_from_its_first_valid_sample() {
        let mut decoders = cutlass_decode::DecodeFactory::new();
        cutlass_mp3::register_decoders(&mut decoders);
        let mut media = super::readers_with(decoders)
            .open(&mp3_fixture())
            .expect("open");
        // The source is a 1 kHz half-scale sine that starts at phase zero.
        // LAME's priming and the decoder delay are trimmed, so it starts
        // at zero here too, and again after a seek.
        for (at, t0) in [(0, 0.0), (250_000, 0.25), (100_000, 0.1)] {
            let pcm = media
                .audio_from(cutlass_model::Micros(at), 2_205)
                .expect("audio");
            assert_eq!(pcm.rate, 44_100);
            let samples = pcm.as_f32().expect("f32");
            assert_eq!(samples.len(), 2 * 2_205);
            let (amplitude, lag) = sine_fit(samples, 44_100.0, t0);
            assert!(amplitude > 0.4, "at {at}: amplitude {amplitude}");
            assert!(lag.abs() < 0.05, "at {at}: lag {lag}");
        }
    }

    #[test]
    fn the_installed_readers_open_an_mp3() {
        let mut media = installed_readers().open(&mp3_fixture()).expect("open");
        let ready = media.pull_audio().expect("pull").expect("pcm");
        assert_eq!(ready.pcm.rate, 44_100);
        assert_eq!(ready.pcm.layout.len(), 2);
    }

    /// An AC-3 or E-AC-3 movie opens, plays the tone, seeks, and opens again.
    #[test]
    fn an_ac3_movie_opens_seeks_and_reopens() {
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        for codec in [CodecId::Ac3, CodecId::Eac3] {
            let path = std::env::temp_dir().join(format!(
                "cutlass-readers-{codec:?}-{}.mp4",
                std::process::id()
            ));
            let rate = 48_000u32;
            let layout = ChannelLayout::stereo();
            let samples: Vec<f32> = (0..rate as usize)
                .flat_map(|i| {
                    let t = i as f32 / rate as f32;
                    let left = (t * 1_000.0 * std::f32::consts::TAU).sin() * 0.4;
                    [left, left * 0.5]
                })
                .collect();
            let mut spec = CodecParams::audio(codec, rate, layout.clone());
            spec.bitrate = 192_000;
            let mut encoder = cutlass_ac3::Ac3Encoder::open(&spec).expect("encoder");
            let pcm = Pcm::from_f32(rate, layout, samples).expect("pcm");
            let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
            packets.extend(encoder.drain().expect("drain"));
            let mut mux =
                cutlass_isobmff::Mp4Mux::new(std::fs::File::create(&path).expect("create"));
            let params = StreamParams::try_audio(StreamCodec::Known(codec), rate, 2, Vec::new())
                .expect("params");
            let track = mux
                .add_stream(NewStream {
                    params,
                    timescale: Timescale::new(rate),
                    language: None,
                })
                .expect("stream");
            let mut ticks = 0i64;
            for packet in &packets {
                for side in &packet.side {
                    if let SideData::Config(config) = side {
                        mux.set_config(track, config).expect("config");
                    }
                }
                let timestamp =
                    Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                        .expect("time");
                let out = Packet::try_new(
                    track.get(),
                    packet.data.clone(),
                    timestamp,
                    Timescale::new(rate),
                    true,
                )
                .expect("packet");
                mux.write_packet(&out).expect("write");
                ticks += packet.duration;
            }
            mux.finish(&[TrackDuration {
                track,
                timescale: Timescale::new(rate),
                ticks,
            }])
            .expect("finish");
            drop(mux);

            let window = |at| {
                let mut media = installed_readers().open(&path).expect("open");
                media
                    .audio_from(cutlass_model::Micros(at), 2_048)
                    .expect("audio")
            };
            let start = window(100_000);
            let later = window(500_000);
            let info = installed_readers().probe(&path).expect("probe");
            assert!(info.duration.is_some(), "{codec:?}");
            installed_readers().open(&path).expect("reopen");
            std::fs::remove_file(&path).expect("remove");
            for (name, pcm) in [("start", &start), ("seek", &later)] {
                let samples = pcm.as_f32().expect("f32");
                assert_eq!(samples.len(), 2 * 2_048, "{codec:?} {name}");
                assert!(
                    tone_margin(samples, rate, 1_000.0) > 20.0,
                    "{codec:?} {name}"
                );
            }
        }
    }

    /// A CRC-failed syncframe in the middle of an AC-3 file is passed over.
    /// Its time is silence, and the sweep after it plays at its own time,
    /// sample for sample as the intact file plays it.
    #[test]
    fn a_bad_ac3_frame_is_skipped_and_the_rest_plays() {
        use cutlass_decode::Decoder;
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        let rate = 48_000u32;
        let layout = ChannelLayout::stereo();
        // A sweep from 200 Hz to 4 kHz: one frame early is a different pitch.
        let samples: Vec<f32> = (0..rate as usize)
            .flat_map(|i| {
                let t = f64::from(i as u32) / f64::from(rate);
                let phase = std::f64::consts::TAU * (200.0 * t + 1_900.0 * t * t);
                let left = (phase.sin() * 0.4) as f32;
                [left, left * 0.5]
            })
            .collect();
        let mut spec = CodecParams::audio(CodecId::Ac3, rate, layout.clone());
        spec.bitrate = 192_000;
        let mut encoder = cutlass_ac3::Ac3Encoder::open(&spec).expect("encoder");
        let pcm = Pcm::from_f32(rate, layout, samples).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
        packets.extend(encoder.drain().expect("drain"));
        assert!(packets.len() > 8, "need a frame in the middle");
        let mut damaged = packets.clone();
        damaged[3].data[20] ^= 0xff;
        let mut check = cutlass_ac3::Ac3Decoder::open(&spec).expect("decoder");
        for (index, packet) in damaged.iter().enumerate().take(5) {
            let pushed = check.push(packet);
            if index == 3 {
                assert!(pushed.is_err(), "the damaged frame was accepted");
            } else {
                pushed.expect("a good frame");
            }
        }
        let write = |name: &str, packets: &[cutlass_encode::Packet]| {
            let path = std::env::temp_dir().join(format!(
                "cutlass-readers-{name}-ac3-{}.mp4",
                std::process::id()
            ));
            let mut mux =
                cutlass_isobmff::Mp4Mux::new(std::fs::File::create(&path).expect("create"));
            let params =
                StreamParams::try_audio(StreamCodec::Known(CodecId::Ac3), rate, 2, Vec::new())
                    .expect("params");
            let track = mux
                .add_stream(NewStream {
                    params,
                    timescale: Timescale::new(rate),
                    language: None,
                })
                .expect("stream");
            let mut ticks = 0i64;
            for packet in packets {
                for side in &packet.side {
                    if let SideData::Config(config) = side {
                        mux.set_config(track, config).expect("config");
                    }
                }
                let timestamp =
                    Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                        .expect("time");
                let out = Packet::try_new(
                    track.get(),
                    packet.data.clone(),
                    timestamp,
                    Timescale::new(rate),
                    true,
                )
                .expect("packet");
                mux.write_packet(&out).expect("write");
                ticks += packet.duration;
            }
            mux.finish(&[TrackDuration {
                track,
                timescale: Timescale::new(rate),
                ticks,
            }])
            .expect("finish");
            path
        };
        let clean_path = write("clean", &packets);
        let bad_path = write("bad", &damaged);

        // One window, then the same span in 1024-frame windows that run on
        // without a seek.
        let frames = 8 * 1_536;
        let read = |path: &std::path::Path, step: u32| {
            let mut media = installed_readers().open(path).expect("open");
            let mut out = Vec::new();
            let mut at = 0u32;
            while at < frames {
                let micros = i64::from(at) * 1_000_000 / i64::from(rate);
                let pcm = media
                    .audio_from(cutlass_model::Micros(micros), step)
                    .expect("audio");
                out.extend_from_slice(pcm.as_f32().expect("f32"));
                at += step;
            }
            out
        };
        let clean = read(&clean_path, frames);
        let whole = read(&bad_path, frames);
        let stepped = read(&bad_path, 1_024);
        let seek = |path: &std::path::Path| {
            installed_readers()
                .open(path)
                .expect("open")
                .audio_from(cutlass_model::Micros(250_000), 2_048)
                .expect("audio")
                .as_f32()
                .expect("f32")
                .to_vec()
        };
        let clean_later = seek(&clean_path);
        let bad_later = seek(&bad_path);
        std::fs::remove_file(&clean_path).expect("remove");
        std::fs::remove_file(&bad_path).expect("remove");

        // The decoder trims the 256-sample delay from the head of the
        // stream, so syncframe `k`'s own sound plays from `1536 k`.
        let frame = |k: usize| 1_536 * k * 2;
        let peak = |samples: &[f32]| samples.iter().fold(0.0f32, |top, x| top.max(x.abs()));
        for (name, bad) in [("one window", &whole), ("stepped", &stepped)] {
            assert_eq!(bad.len(), clean.len(), "{name}");
            assert_eq!(bad[..frame(3)], clean[..frame(3)], "{name} before");
            assert_eq!(peak(&bad[frame(3)..frame(4)]), 0.0, "{name} hole");
            // Syncframe 4 overlaps onto syncframe 2, not 3. From syncframe 5
            // on the decoder is back on the intact file's samples.
            let after = &bad[frame(5)..];
            let reference = &clean[frame(5)..];
            let worst = after
                .iter()
                .zip(reference)
                .fold(0.0f32, |top, (a, b)| top.max((a - b).abs()));
            assert!(worst < 1e-4, "{name} after the hole is off by {worst}");
            assert!(peak(after) > 0.1, "{name} after the hole is quiet");
        }
        assert_eq!(bad_later, clean_later, "seek past the hole");
        assert_eq!(bad_later.len(), 2 * 2_048);
    }

    /// A real recording is imported, exported as AC-3 and E-AC-3, then
    /// reopened and seeked. The file's edit skips the encoder delay, so
    /// playback lines up with the source.
    #[test]
    fn a_real_recording_exports_as_ac3_and_eac3_and_plays_back() {
        use cutlass_encode::EncodeFactory;
        use cutlass_eval::NoFonts;
        use cutlass_export::{AudioExport, ExportRequest, MovieSources, write_sound};
        use cutlass_model::{
            Draft, FrameRate, MaterialAudio, MaterialId, Micros, Segment, TimeRange, Track,
            TrackType,
        };

        let Some(root) = local_media() else {
            return;
        };
        let name = "06 First Person Shooter (feat. J. Cole).m4a";
        let source_path = root.join(name);
        if !source_path.is_file() {
            if std::env::var_os("AC3_REQUIRE_ORACLES").is_some_and(|value| value == "1") {
                panic!("missing {}", source_path.display());
            }
            return;
        }
        let source_at = |at| {
            installed_readers()
                .open(&source_path)
                .expect("import")
                .audio_from(Micros(at), 16_384)
                .expect("source")
        };
        let start = source_at(40_000_000);
        let later = source_at(41_000_000);
        assert_eq!(start.rate, 48_000);
        assert!(
            rms(start.as_f32().expect("f32")) > 0.01,
            "the imported window is silent"
        );

        let mut draft = Draft::empty("song");
        draft.duration = Micros(2_000_000);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("song"),
            path: name.to_owned(),
            duration: Micros(42_000_000),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("song");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("song", "song", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(40_000_000, 2_000_000));
        track.segments.push(segment);
        draft.tracks.push(track);

        for codec in [CodecId::Ac3, CodecId::Eac3] {
            let bitrate = if codec == CodecId::Ac3 {
                192_000
            } else {
                128_000
            };
            let dir =
                std::env::temp_dir().join(format!("cutlass-real-{codec:?}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("dir");
            let path = dir.join("cut.m4a");
            let mut encoders = EncodeFactory::new();
            cutlass_ac3::register_encoders(&mut encoders);
            let readers = installed_readers();
            let sources = MovieSources {
                draft: &draft,
                root: Some(&root),
                readers: &readers,
                fonts: &NoFonts,
                renderer: None,
                encoders: &encoders,
            };
            let request = ExportRequest {
                range: TimeRange::new(0, 2_000_000),
                short_side: 0,
                codec,
                bitrate: 0,
                frame_rate: FrameRate::FPS_30,
                container: cutlass_codec::ContainerId::Isobmff,
                audio: Some(AudioExport {
                    codec,
                    bitrate,
                    sample_rate: 48_000,
                    channels: 2,
                    ceiling: None,
                    loudness: None,
                }),
                sidecar: None,
                late_by: 0,
                constant_rate: false,
                prores: cutlass_export::ProresProfile::Standard,
            };
            write_sound(&sources, &request, &path, &mut |_, _| true).expect("export");

            let file = cutlass_isobmff::IsoBmffFile::open(
                std::fs::File::open(&path).expect("open export"),
            )
            .expect("movie");
            let edit = cutlass_container::Demux::streams(&file)[0].edits()[0];
            assert_eq!(
                edit.media_time(),
                Some(i64::from(cutlass_ac3::ENCODER_DELAY)),
                "{codec:?}"
            );

            let played = installed_readers()
                .open(&path)
                .expect("playback")
                .audio_from(Micros(0), 16_384)
                .expect("play");
            let seeked = installed_readers()
                .open(&path)
                .expect("reopen")
                .audio_from(Micros(1_000_000), 16_384)
                .expect("seek");
            installed_readers().open(&path).expect("reopen");
            std::fs::remove_dir_all(&dir).expect("remove");
            assert_aligned(&start, &played, codec);
            assert_aligned(&later, &seeked, codec);
        }
    }

    fn local_media() -> Option<std::path::PathBuf> {
        let path =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        if path.is_dir() {
            return Some(path);
        }
        if std::env::var_os("AC3_REQUIRE_ORACLES").is_some_and(|value| value == "1") {
            panic!("missing {}", path.display());
        }
        None
    }

    fn rms(samples: &[f32]) -> f64 {
        let energy: f64 = samples
            .iter()
            .map(|sample| f64::from(*sample).powi(2))
            .sum();
        (energy / f64::from(u32::try_from(samples.len()).unwrap_or(1).max(1))).sqrt()
    }

    fn left(pcm: &cutlass_codec::access::Pcm) -> Vec<f32> {
        let channels = pcm.layout.len().max(1);
        pcm.as_f32()
            .expect("f32")
            .iter()
            .step_by(channels)
            .copied()
            .collect()
    }

    fn assert_aligned(
        source: &cutlass_codec::access::Pcm,
        played: &cutlass_codec::access::Pcm,
        codec: CodecId,
    ) {
        assert_eq!(
            (played.rate, played.layout.len()),
            (source.rate, 2),
            "{codec:?}"
        );
        let reference = left(source);
        let got = left(played);
        let mut best_lag = 0;
        let mut best = f64::MIN;
        for lag in -8..=8 {
            let score = lagged_snr(&reference, &got, lag);
            if score > best {
                best = score;
                best_lag = lag;
            }
        }
        let at_zero = lagged_snr(&reference, &got, 0);
        assert_eq!(
            best_lag, 0,
            "{codec:?} lines up at lag {best_lag} ({best:.1} dB), not at 0 ({at_zero:.1} dB)"
        );
        assert!(at_zero > 15.0, "{codec:?} {at_zero:.1} dB");
    }

    /// A positive `lag` drops the start of `got`: the playback is that many
    /// samples late.
    fn lagged_snr(reference: &[f32], got: &[f32], lag: i32) -> f64 {
        let (reference, got) = aligned(reference, got, lag);
        let n = reference.len().min(got.len());
        if n == 0 {
            return f64::MIN;
        }
        let (mut signal, mut noise) = (0.0, 0.0);
        for index in 0..n {
            let sample = f64::from(reference[index]);
            let error = sample - f64::from(got[index]);
            signal += sample * sample;
            noise += error * error;
        }
        if noise == 0.0 {
            return 200.0;
        }
        10.0 * (signal / noise).log10()
    }

    fn aligned<'a>(reference: &'a [f32], got: &'a [f32], lag: i32) -> (&'a [f32], &'a [f32]) {
        let shift = usize::try_from(lag.unsigned_abs()).unwrap_or(0);
        if lag > 0 {
            let got = got.get(shift..).unwrap_or(&[]);
            let reference = reference
                .get(..reference.len().saturating_sub(shift))
                .unwrap_or(&[]);
            (reference, got)
        } else {
            let reference = reference.get(shift..).unwrap_or(&[]);
            let got = got.get(..got.len().saturating_sub(shift)).unwrap_or(&[]);
            (reference, got)
        }
    }

    /// A 5.1 AC-3 or E-AC-3 movie keeps each speaker, including LFE, at
    /// the start and after a seek. Surrounds stay side channels.
    #[test]
    fn a_surround_movie_keeps_each_speaker_through_seek() {
        use cutlass_decode::Channel::{
            self, FrontCenter, FrontLeft, FrontRight, Lfe, SideLeft, SideRight,
        };
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        let speakers = [
            (FrontLeft, 300.0),
            (FrontRight, 600.0),
            (FrontCenter, 900.0),
            (Lfe, 50.0),
            (SideLeft, 1_200.0),
            (SideRight, 1_500.0),
        ];
        let order: Vec<Channel> = speakers.iter().map(|(channel, _)| *channel).collect();
        for codec in [CodecId::Ac3, CodecId::Eac3] {
            let path = std::env::temp_dir().join(format!(
                "cutlass-readers-51-{codec:?}-{}.mp4",
                std::process::id()
            ));
            let rate = 48_000u32;
            let layout = ChannelLayout::new(order.clone()).expect("layout");
            let frames = rate as usize;
            let mut samples = Vec::with_capacity(frames * speakers.len());
            for index in 0..frames {
                let t = index as f32 / rate as f32;
                for (_, hz) in &speakers {
                    samples.push((t * *hz as f32 * std::f32::consts::TAU).sin() * 0.4);
                }
            }
            let bitrate = if codec == CodecId::Ac3 {
                448_000
            } else {
                384_000
            };
            let mut spec = CodecParams::audio(codec, rate, layout.clone());
            spec.bitrate = bitrate;
            let mut encoder = cutlass_ac3::Ac3Encoder::open(&spec).expect("encoder");
            let pcm = Pcm::from_f32(rate, layout, samples).expect("pcm");
            let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
            packets.extend(encoder.drain().expect("drain"));
            let mut mux =
                cutlass_isobmff::Mp4Mux::new(std::fs::File::create(&path).expect("create"));
            let params = StreamParams::try_audio(
                StreamCodec::Known(codec),
                rate,
                u16::try_from(speakers.len()).expect("channels"),
                Vec::new(),
            )
            .expect("params");
            let track = mux
                .add_stream(NewStream {
                    params,
                    timescale: Timescale::new(rate),
                    language: None,
                })
                .expect("stream");
            let mut ticks = 0i64;
            for packet in &packets {
                for side in &packet.side {
                    match side {
                        SideData::Config(config) => mux.set_config(track, config).expect("config"),
                        SideData::Gapless {
                            encoder_delay,
                            trailing_padding,
                            ..
                        } => mux
                            .set_trim(
                                track,
                                cutlass_container::Trim::new(
                                    Some(u64::from(*encoder_delay)),
                                    Some(u64::from(*trailing_padding)),
                                ),
                            )
                            .expect("trim"),
                        _ => {}
                    }
                }
                let timestamp =
                    Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                        .expect("time");
                let out = Packet::try_new(
                    track.get(),
                    packet.data.clone(),
                    timestamp,
                    Timescale::new(rate),
                    true,
                )
                .expect("packet");
                mux.write_packet(&out).expect("write");
                ticks += packet.duration;
            }
            mux.finish(&[TrackDuration {
                track,
                timescale: Timescale::new(rate),
                ticks,
            }])
            .expect("finish");
            drop(mux);

            let info = installed_readers().probe(&path).expect("probe");
            assert_eq!(info.streams[0].channels, Some(6), "{codec:?}");
            for at in [100_000, 500_000] {
                let played = installed_readers()
                    .open(&path)
                    .expect("open")
                    .audio_from(cutlass_model::Micros(at), 4_096)
                    .expect("audio");
                assert_eq!(
                    played.layout.channels(),
                    order.as_slice(),
                    "{codec:?} at {at}"
                );
                let floats = played.as_f32().expect("f32");
                let n = speakers.len();
                assert_eq!(floats.len(), n * 4_096, "{codec:?}");
                for (index, (channel, hz)) in speakers.iter().enumerate() {
                    let mine: Vec<f32> = floats.iter().skip(index).step_by(n).copied().collect();
                    let own = goertzel(&mine, rate, *hz);
                    for (_, other) in speakers.iter().filter(|(_, tone)| *tone != *hz) {
                        let leak = goertzel(&mine, rate, *other);
                        let margin = if *channel == Lfe { 10.0 } else { 50.0 };
                        assert!(
                            own > leak * margin,
                            "{codec:?} {channel:?} at {at} carries {other} Hz"
                        );
                    }
                }
            }
            installed_readers().open(&path).expect("reopen");
            std::fs::remove_file(&path).expect("remove");
        }
    }

    /// A 7.1 E-AC-3 movie keeps the side pair and the back pair after a seek.
    #[test]
    fn a_seven_point_one_movie_keeps_each_speaker_through_seek() {
        use cutlass_decode::Channel::{
            self, BackLeft, BackRight, FrontCenter, FrontLeft, FrontRight, Lfe, SideLeft, SideRight,
        };
        use cutlass_encode::{AudioInput, ChannelLayout, CodecParams, Encoder, Pcm, SideData};

        let speakers = [
            (FrontLeft, 300.0),
            (FrontRight, 600.0),
            (FrontCenter, 900.0),
            (Lfe, 50.0),
            (BackLeft, 1_200.0),
            (BackRight, 1_500.0),
            (SideLeft, 1_800.0),
            (SideRight, 2_100.0),
        ];
        let order: Vec<Channel> = speakers.iter().map(|(channel, _)| *channel).collect();
        let path =
            std::env::temp_dir().join(format!("cutlass-readers-71-{}.mp4", std::process::id()));
        let rate = 48_000u32;
        let layout = ChannelLayout::new(order.clone()).expect("layout");
        let frames = rate as usize;
        let mut samples = Vec::with_capacity(frames * speakers.len());
        for index in 0..frames {
            let t = index as f32 / rate as f32;
            for (_, hz) in &speakers {
                samples.push((t * *hz as f32 * std::f32::consts::TAU).sin() * 0.25);
            }
        }
        let mut spec = CodecParams::audio(CodecId::Eac3, rate, layout.clone());
        spec.bitrate = 1_024_000;
        let mut encoder = cutlass_ac3::Ac3Encoder::open(&spec).expect("encoder");
        let pcm = Pcm::from_f32(rate, layout, samples).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("push");
        packets.extend(encoder.drain().expect("drain"));
        let mut mux = cutlass_isobmff::Mp4Mux::new(std::fs::File::create(&path).expect("create"));
        let params = StreamParams::try_audio(
            StreamCodec::Known(CodecId::Eac3),
            rate,
            u16::try_from(speakers.len()).expect("channels"),
            Vec::new(),
        )
        .expect("params");
        let track = mux
            .add_stream(NewStream {
                params,
                timescale: Timescale::new(rate),
                language: None,
            })
            .expect("stream");
        let mut ticks = 0i64;
        for packet in &packets {
            for side in &packet.side {
                match side {
                    SideData::Config(config) => mux.set_config(track, config).expect("config"),
                    SideData::Gapless {
                        encoder_delay,
                        trailing_padding,
                        ..
                    } => mux
                        .set_trim(
                            track,
                            cutlass_container::Trim::new(
                                Some(u64::from(*encoder_delay)),
                                Some(u64::from(*trailing_padding)),
                            ),
                        )
                        .expect("trim"),
                    _ => {}
                }
            }
            let timestamp =
                Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
                    .expect("time");
            let out = Packet::try_new(
                track.get(),
                packet.data.clone(),
                timestamp,
                Timescale::new(rate),
                true,
            )
            .expect("packet");
            mux.write_packet(&out).expect("write");
            ticks += packet.duration;
        }
        mux.finish(&[TrackDuration {
            track,
            timescale: Timescale::new(rate),
            ticks,
        }])
        .expect("finish");
        drop(mux);

        let info = installed_readers().probe(&path).expect("probe");
        assert_eq!(info.streams[0].channels, Some(8));
        for at in [100_000, 500_000] {
            let played = installed_readers()
                .open(&path)
                .expect("open")
                .audio_from(cutlass_model::Micros(at), 4_096)
                .expect("audio");
            assert_eq!(played.layout.channels(), order.as_slice());
            let floats = played.as_f32().expect("f32");
            let n = speakers.len();
            assert_eq!(floats.len(), n * 4_096);
            for (index, (channel, hz)) in speakers.iter().enumerate() {
                let mine: Vec<f32> = floats.iter().skip(index).step_by(n).copied().collect();
                let own = goertzel(&mine, rate, *hz);
                for (_, other) in speakers.iter().filter(|(_, tone)| *tone != *hz) {
                    let leak = goertzel(&mine, rate, *other);
                    let margin = if *channel == Lfe { 10.0 } else { 50.0 };
                    assert!(
                        own > leak * margin,
                        "{channel:?} at {at} carries {other} Hz"
                    );
                }
            }
        }
        installed_readers().open(&path).expect("reopen");
        std::fs::remove_file(&path).expect("remove");
    }

    fn goertzel(samples: &[f32], rate: u32, hz: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * hz / f64::from(rate);
        let coeff = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for sample in samples {
            let s = f64::from(*sample) + coeff * s1 - s2;
            s2 = s1;
            s1 = s;
        }
        s2 * s2 + s1 * s1 - coeff * s1 * s2
    }

    /// How far, in dB, the left channel's energy at `freq` sits above the
    /// energy an octave up.
    fn tone_margin(interleaved: &[f32], rate: u32, freq: f64) -> f64 {
        let left: Vec<f32> = interleaved.iter().step_by(2).copied().collect();
        let at = |hz: f64| {
            let w = 2.0 * std::f64::consts::PI * hz / f64::from(rate);
            let coeff = 2.0 * w.cos();
            let (mut s1, mut s2) = (0.0f64, 0.0f64);
            for sample in &left {
                let s = f64::from(*sample) + coeff * s1 - s2;
                s2 = s1;
                s1 = s;
            }
            s2 * s2 + s1 * s1 - coeff * s1 * s2
        };
        10.0 * (at(freq) / at(freq * 2.0).max(1e-12)).log10()
    }

    fn aiff_s16(frame: &[u8]) -> Vec<u8> {
        let mut mux = cutlass_aiff::AiffMux::new(std::io::Cursor::new(Vec::new()));
        let params =
            StreamParams::try_audio(StreamCodec::Known(CodecId::Pcm), 8_000, 1, vec![1, 1, 0])
                .expect("params");
        mux.add_stream(NewStream {
            params,
            timescale: Timescale::new(8_000),
            language: None,
        })
        .expect("stream");
        let packet = Packet::try_new(
            0,
            frame.to_vec(),
            Timestamp::try_new(Some(0), Some(0), Some(1)).expect("time"),
            Timescale::new(8_000),
            true,
        )
        .expect("packet");
        mux.write_packet(&packet).expect("write");
        mux.finish(&[TrackDuration {
            track: TrackId::new(0),
            timescale: Timescale::new(8_000),
            ticks: 1,
        }])
        .expect("finish");
        mux.into_inner().into_inner()
    }

    /// The primaries, transfer, matrix and range of the first picture the
    /// app's software decoders give for the file at `path`.
    fn picture_colour(
        path: &std::path::Path,
    ) -> (
        cutlass_decode::ColorPrimaries,
        cutlass_decode::Transfer,
        cutlass_decode::ColorMatrix,
        cutlass_decode::ColorRange,
    ) {
        let software = cutlass_settings::Hardware {
            decode: false,
            encode: false,
            ..cutlass_settings::Hardware::default()
        };
        let readers = super::readers_with(crate::register_codecs_with(&software).0);
        let mut media = readers.open(path).expect("open");
        let held = media
            .decode_at(
                cutlass_model::Micros(0),
                &cutlass_model::TimeRange::new(0, 1_000_000),
            )
            .expect("picture");
        let cutlass_engine::DecodedFrame::Coded {
            primaries,
            transfer,
            matrix,
            range,
            ..
        } = held.frame
        else {
            panic!("{}: not a coded picture", path.display());
        };
        (primaries, transfer, matrix, range)
    }

    /// What `ffprobe` reports for the first video stream of `path`:
    /// primaries, transfer, matrix and range, by FFmpeg's names.
    fn probed_colour(path: &std::path::Path) -> [String; 4] {
        let out = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=color_primaries,color_transfer,color_space,color_range",
                "-of",
                "default=nw=1",
                path_str(path),
            ])
            .output()
            .expect("ffprobe");
        assert!(out.status.success(), "ffprobe {}", path.display());
        let text = String::from_utf8_lossy(&out.stdout);
        let field = |key: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(&format!("{key}=")))
                .unwrap_or("unknown")
                .to_owned()
        };
        [
            field("color_primaries"),
            field("color_transfer"),
            field("color_space"),
            field("color_range"),
        ]
    }

    /// FFmpeg's names for the colours the tests below make.
    fn ffmpeg_names(
        colour: (
            cutlass_decode::ColorPrimaries,
            cutlass_decode::Transfer,
            cutlass_decode::ColorMatrix,
            cutlass_decode::ColorRange,
        ),
    ) -> [String; 4] {
        use cutlass_decode::{ColorMatrix, ColorPrimaries, ColorRange, Transfer};
        let primaries = match colour.0 {
            ColorPrimaries::Bt2020 => "bt2020",
            ColorPrimaries::Bt709 => "bt709",
            _ => "unknown",
        };
        let transfer = match colour.1 {
            Transfer::Pq => "smpte2084",
            Transfer::Hlg => "arib-std-b67",
            Transfer::Bt709 => "bt709",
            _ => "unknown",
        };
        let matrix = match colour.2 {
            ColorMatrix::Bt2020 => "bt2020nc",
            ColorMatrix::Bt709 => "bt709",
            _ => "unknown",
        };
        let range = match colour.3 {
            ColorRange::Limited | ColorRange::Studio => "tv",
            ColorRange::Full => "pc",
            ColorRange::Unspecified => "unknown",
        };
        [primaries, transfer, matrix, range].map(str::to_owned)
    }

    /// An HDR VP9 WebM keeps its colour: the PQ transfer and BT.2020
    /// primaries its Colour element states reach the picture (a VP9 header
    /// names only the colour space, from which the transfer would be
    /// BT.2020's SDR curve), as `ffprobe` reports them and as the same
    /// stream copied into MP4 opens here. An H.264 MKV whose bitstream
    /// states no colour takes its Colour element's primaries, transfer and
    /// matrix. Skips, and says so,
    /// without `ffmpeg`, `ffprobe`, `libvpx-vp9` or `libx264`.
    #[test]
    fn a_webm_keeps_the_colour_its_colour_element_states() {
        use cutlass_decode::{ColorMatrix, ColorPrimaries, ColorRange, Transfer};
        if !tool_exists("ffmpeg") || !tool_exists("ffprobe") {
            eprintln!("skipped: ffmpeg or ffprobe is not on PATH");
            return;
        }
        let dir =
            std::env::temp_dir().join(format!("cutlass-readers-colour-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let ffmpeg = |args: &[&str]| {
            std::process::Command::new("ffmpeg")
                .args(["-hide_banner", "-loglevel", "error", "-y"])
                .args(args)
                .status()
                .is_ok_and(|status| status.success())
        };

        // FFmpeg 9 takes the colour from the frames, so `setparams` tags
        // them as well as the options naming it.
        let webm = dir.join("hdr.webm");
        if !ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x240:d=1",
            "-vf",
            "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            path_str(&webm),
        ]) {
            eprintln!("skipped: ffmpeg could not write VP9 here");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let hdr = (
            ColorPrimaries::Bt2020,
            Transfer::Pq,
            ColorMatrix::Bt2020,
            ColorRange::Limited,
        );
        let ours = picture_colour(&webm);
        assert_eq!(ours, hdr);
        assert_eq!(ffmpeg_names(ours), probed_colour(&webm));
        let mp4 = dir.join("hdr.mp4");
        assert!(ffmpeg(&[
            "-i",
            path_str(&webm),
            "-c",
            "copy",
            path_str(&mp4)
        ]));
        assert_eq!(picture_colour(&mp4), ours);
        assert_eq!(probed_colour(&mp4), probed_colour(&webm));

        // An H.264 stream with no colour in its VUI, tagged by the
        // container only.
        let plain = dir.join("plain.mkv");
        let tagged = dir.join("tagged.mkv");
        if ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x240:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            path_str(&plain),
        ]) {
            assert!(ffmpeg(&[
                "-i",
                path_str(&plain),
                "-c",
                "copy",
                "-color_primaries",
                "bt2020",
                "-color_trc",
                "arib-std-b67",
                "-colorspace",
                "bt2020nc",
                "-color_range",
                "pc",
                path_str(&tagged),
            ]));
            let untagged = picture_colour(&plain);
            assert_eq!(untagged.0, ColorPrimaries::Unspecified);
            assert_eq!(untagged.1, Transfer::Unspecified);
            let ours = picture_colour(&tagged);
            // The H.264 decoder infers limited range from a VUI that does
            // not state one (H.264 E.2.1), so the container's full range
            // does not overrule it; FFmpeg's decoder leaves the range
            // unknown and reports the container's.
            assert_eq!(
                ours,
                (
                    ColorPrimaries::Bt2020,
                    Transfer::Hlg,
                    ColorMatrix::Bt2020,
                    ColorRange::Limited
                )
            );
            let [primaries, transfer, matrix, range] = probed_colour(&tagged);
            assert_eq!(
                ffmpeg_names(ours)[..3],
                [primaries, transfer, matrix],
                "{}",
                tagged.display()
            );
            assert_eq!(range, "pc");
        } else {
            eprintln!("skipped the H.264 half: ffmpeg could not write H.264 here");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
