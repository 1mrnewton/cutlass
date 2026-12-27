#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

pub mod assistant;
mod awake;
pub mod cli;
pub mod cloud;
mod dialogs;
pub mod direction;
mod face;
mod gpu;
pub mod gpu_trust;
pub mod icons;
pub mod jobs;
pub mod language;
pub mod mcp;
pub mod mcp_servers;
pub mod menu;
pub mod menubar;
pub mod open_files;
mod plain_path;
mod readers;
pub mod sandbox;

#[cfg(test)]
mod hevc_export;
#[cfg(test)]
mod open_movie;
pub mod shell;
pub mod tokens;
pub mod ui;
pub mod ui_fonts;
pub mod unseen;
pub mod view;
pub mod widgets;
pub mod window;

/// Platform openers go first. A codec they decline falls through to the
/// software opener registered after them. The Rust FLAC, ALAC, MP3, Opus,
/// Vorbis and WebP codecs are the exception: they go ahead of the platform.
/// Hardware decode and encode are on.
pub fn register_codecs() -> (cutlass_decode::DecodeFactory, cutlass_encode::EncodeFactory) {
    register_codecs_with(&cutlass_settings::Hardware::default())
}

/// [`register_codecs`] with the user's hardware switches. A switch that is
/// off leaves the platform picture codecs out, so the Rust codec decodes or
/// encodes that id.
pub fn register_codecs_with(
    hardware: &cutlass_settings::Hardware,
) -> (cutlass_decode::DecodeFactory, cutlass_encode::EncodeFactory) {
    let mut decoders = cutlass_decode::DecodeFactory::new();
    let mut encoders = cutlass_encode::EncodeFactory::new();
    // Rust audio codecs go ahead of the platform ones, so a file decodes
    // and encodes the same on every platform. FLAC's encoder hands the muxer
    // the STREAMINFO (sample count and MD5) a FLAC file is finished with;
    // ALAC's hands it the final cookie; MP3's hands it the delay and padding
    // its LAME tag needs; AC-3 and E-AC-3 hand it `dac3` or `dec3`; Opus's
    // hands it the OpusHead, with its pre-skip, and the end trim. Vorbis
    // hands it the three headers and has no encoder delay. The Opus
    // decoder matches the RFC vectors and plays
    // multistream and every API rate. WebP still images follow the same
    // rule, and an animated file's later packets are bare frames only the
    // Rust decoder composes. So does Motion JPEG: VideoToolbox refuses 4:2:2
    // frames, the common layout, after it opens, and weaves no fields.
    cutlass_flac::register_decoders(&mut decoders);
    cutlass_flac::register_encoders(&mut encoders);
    cutlass_alac::register_decoders(&mut decoders);
    cutlass_alac::register_encoders(&mut encoders);
    cutlass_mp3::register_decoders(&mut decoders);
    cutlass_mp3::register_encoders(&mut encoders);
    cutlass_ac3::register_decoders(&mut decoders);
    cutlass_ac3::register_encoders(&mut encoders);
    cutlass_opus::register_decoders(&mut decoders);
    cutlass_opus::register_encoders(&mut encoders);
    cutlass_vorbis::register_decoders(&mut decoders);
    cutlass_vorbis::register_encoders(&mut encoders);
    cutlass_webp::register_decoders(&mut decoders);
    cutlass_webp::register_encoders(&mut encoders);
    cutlass_mjpeg::register_decoders(&mut decoders);
    cutlass_mjpeg::register_encoders(&mut encoders);
    #[cfg(target_os = "macos")]
    {
        // Pictures stay in their IOSurface; the preview samples them in place.
        cutlass_platform_apple::register_surface_decoders_with(&mut decoders, hardware.decode);
        cutlass_platform_apple::register_encoders_with(&mut encoders, hardware.encode);
    }
    #[cfg(target_os = "windows")]
    {
        cutlass_platform_windows::register_decoders_with(&mut decoders, hardware.decode);
        cutlass_platform_windows::register_encoders_with(&mut encoders, hardware.encode);
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let _ = hardware;
    cutlass_png::register_decoders(&mut decoders);
    cutlass_png::register_encoders(&mut encoders);
    cutlass_gif::register_decoders(&mut decoders);
    cutlass_jpeg::register_decoders(&mut decoders);
    cutlass_jpeg::register_encoders(&mut encoders);
    cutlass_aac::register_decoders(&mut decoders);
    cutlass_aac::register_encoders(&mut encoders);
    cutlass_av1::register_decoders(&mut decoders);
    cutlass_av1::register_encoders(&mut encoders);
    cutlass_pcm::register_decoders(&mut decoders);
    cutlass_pcm::register_encoders(&mut encoders);
    cutlass_h264::register_decoders(&mut decoders);
    cutlass_h264::register_encoders(&mut encoders);
    cutlass_prores::register_decoders(&mut decoders);
    cutlass_prores::register_encoders(&mut encoders);
    cutlass_vp8::register_engine_decoders(&mut decoders);
    cutlass_vp8::register_engine_encoders(&mut encoders);
    // VP9 beside VP8, after the platform codecs: VideoToolbox decodes VP9
    // where it accepts the stream, and the Rust decoder takes what it
    // declines, every stream on Windows and Linux, and every stream with
    // hardware decode off. No platform encoder here writes VP9, so export
    // opens the Rust one.
    cutlass_vp9::register_engine_decoders(&mut decoders);
    cutlass_vp9::register_engine_encoders(&mut encoders);
    // After the platform codecs: the Rust HEVC, MPEG-2 and MPEG-4 Visual
    // decoders serve Linux, and the other platforms when hardware decode is
    // off. No platform encodes MPEG-2. VideoToolbox claims MPEG-4 Visual on
    // Apple; these openers run when the platform opener is absent, and the
    // MPEG-4 encoder is the same fallback. So is the HEVC encoder: export
    // writes HEVC with it on Linux and with hardware encode off.
    cutlass_hevc::register_decoders(&mut decoders);
    cutlass_hevc::register_encoders(&mut encoders);
    // HEIC photos: the Rust HEVC decoder on each tile, on every platform.
    cutlass_heic::register_decoders(&mut decoders);
    cutlass_mpeg2::register_decoders(&mut decoders);
    cutlass_mpeg2::register_encoders(&mut encoders);
    cutlass_mpeg4::register_engine_decoders(&mut decoders);
    cutlass_mpeg4::register_engine_encoders(&mut encoders);
    (decoders, encoders)
}

/// The user's settings at `path`, or the defaults.
///
/// As [`load_settings_file`].
#[must_use]
pub fn load_settings(path: &Path) -> cutlass_settings::Settings {
    load_settings_file(path).settings
}

/// The user's settings at `path` with the generation a later save sends.
/// A missing file is the defaults. A damaged one is moved aside, so what is
/// changed from now on is kept. One the disk refuses is logged and left as
/// it was: the defaults come with generation `u64::MAX`, which no save takes.
#[must_use]
pub fn load_settings_file(path: &Path) -> cutlass_settings::Loaded {
    open_settings_file(path).loaded
}

/// As [`load_settings_file`], with where a damaged file was moved to.
pub(crate) fn open_settings_file(path: &Path) -> cutlass_settings::Opened {
    match cutlass_settings::open(path) {
        Ok(opened) => {
            if let Some(aside) = &opened.set_aside {
                cutlass_logger::warn!(
                    "{} did not read; it is kept as {}",
                    path.display(),
                    aside.display()
                );
            }
            opened
        }
        Err(error) => {
            cutlass_logger::warn!("{error}");
            cutlass_settings::Opened {
                loaded: cutlass_settings::Loaded {
                    generation: u64::MAX,
                    settings: cutlass_settings::Settings::default(),
                },
                set_aside: None,
            }
        }
    }
}

/// What the window says when its settings file was damaged.
pub(crate) fn settings_note(aside: &Path) -> String {
    format!(
        "Your settings file was damaged, so some settings are back to how they came. \
         The old file is kept as {}.",
        aside.display()
    )
}

/// Open the process log before the window, record panics in it, and say
/// which build started on which system.
///
/// `None` uses the logs folder of the Cutlass root. A public build writes
/// the file and does not write stderr. `CUTLASS_LOG=debug` keeps DEBUG.
pub fn boot(log_directory: Option<&Path>) -> Result<PathBuf, cutlass_logger::InitError> {
    let opened = match log_directory {
        Some(directory) => cutlass_logger::init(directory),
        None => cutlass_logger::init(&shell::Shell::home().logs()),
    };
    cutlass_logger::install_panic_hook();
    cutlass_logger::info!(
        "Cutlass {} ({} build) on {} {}",
        env!("CARGO_PKG_VERSION"),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        std::env::consts::OS,
        std::env::consts::ARCH,
    );
    if let Some((was, now)) = open_files::raise() {
        cutlass_logger::info!("open files allowed raised from {was} to {now}");
    }
    opened
}

/// Record a failure from process start. The public build keeps it in the file.
pub fn report_error(message: &str) {
    cutlass_logger::error!("{message}");
}

#[cfg(test)]
mod tests {
    use cutlass_decode::{CodecId, CodecParams, ColorPrimaries, PixelFormat};

    fn picture(codec: CodecId, width: u32, height: u32) -> CodecParams {
        let mut params = CodecParams::with_format(codec, width, height, PixelFormat::Rgba8);
        params.primaries = ColorPrimaries::Bt709;
        params
    }

    #[test]
    fn the_desktop_opens_png_after_the_platform_codecs() {
        let (_decoders, encoders) = super::register_codecs();
        encoders
            .open(&picture(CodecId::Png, 0, 0))
            .expect("png encoder");
        #[cfg(target_os = "macos")]
        encoders
            .open(&picture(CodecId::H264, 64, 64))
            .expect("h264 encoder");
    }

    #[test]
    fn the_desktop_codes_webp_in_rust_ahead_of_the_platform() {
        let (decoders, encoders) = super::register_codecs();
        let mut encoder = encoders
            .open(&picture(CodecId::Webp, 0, 0))
            .expect("webp encoder");
        assert_eq!(encoder.codec(), CodecId::Webp);
        let image = cutlass_encode::StillImage::from_samples(
            2,
            2,
            cutlass_encode::ColorType::Rgb,
            cutlass_encode::BitDepth::Eight,
            vec![200; 12],
        );
        let packets = encoder
            .push_picture(&cutlass_encode::PictureInput { image })
            .expect("encode");
        let packet = cutlass_decode::Packet::video(packets[0].data.clone(), 0, 0, 0, true);
        let mut decoder = decoders
            .open(&picture(CodecId::Webp, 2, 2))
            .expect("webp decoder");
        let pictures = decoder.decode_picture(&packet).expect("decode");
        assert_eq!((pictures[0].image.width, pictures[0].image.height), (2, 2));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn hardware_decode_off_leaves_videotoolbox_out() {
        use cutlass_settings::Hardware;

        let hevc = CodecParams::with_format(CodecId::Hevc, 64, 48, PixelFormat::Yuv420p);
        let (on, _) = super::register_codecs_with(&Hardware::default());
        on.open(&hevc).expect("videotoolbox hevc");
        let off = Hardware {
            decode: false,
            ..Hardware::default()
        };
        let (decoders, encoders) = super::register_codecs_with(&off);
        // The HEVC decoder left is the Rust one: it decodes an Annex B frame
        // with no extradata into CPU samples, which VideoToolbox would not.
        let frame = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../crates/codecs/hevc/tests/fixtures/testsrc-64x48.hevc"),
        )
        .expect("fixture");
        let mut rust = decoders.open(&hevc).expect("rust hevc");
        let mut outputs = rust
            .push(&cutlass_decode::Packet::audio(frame, 0, 0, 1))
            .expect("decode");
        outputs.extend(rust.drain().expect("drain"));
        let [cutlass_decode::Output::Picture(decoded)] = outputs.as_slice() else {
            panic!("one picture, got {}", outputs.len());
        };
        assert!(matches!(
            decoded.samples(),
            cutlass_decode::PictureSamples::Cpu(_)
        ));
        let h264 = CodecParams::with_format(CodecId::H264, 64, 48, PixelFormat::Yuv420p);
        decoders.open(&h264).expect("rust h264");
        encoders
            .open(&picture(CodecId::H264, 64, 64))
            .expect("hardware encode stays on");
    }

    #[test]
    fn mpeg4_visual_decodes_when_the_platform_decoder_is_absent() {
        use cutlass_decode::{Output, Packet, PictureSamples};
        use cutlass_settings::Hardware;

        #[cfg(target_os = "macos")]
        {
            let (on, _) = super::register_codecs();
            on.open(&CodecParams::video(CodecId::Mpeg4, 48, 32))
                .expect("videotoolbox mpeg4");
        }
        let off = Hardware {
            decode: false,
            ..Hardware::default()
        };
        let (decoders, _) = super::register_codecs_with(&off);
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/codecs/mpeg4/tests/fixtures");
        let stream = std::fs::read(root.join("asp.m4v")).expect("fixture");
        let want = std::fs::read(root.join("asp.yuv")).expect("reference");
        let mut decoder = decoders
            .open(&CodecParams::video(CodecId::Mpeg4, 48, 32))
            .expect("rust mpeg4");
        // One VOP per packet, as a container hands them over; the headers
        // before the first VOP ride with it. The decoder refuses a packet
        // holding more VOPs than a packed stream needs.
        let mut cuts = Vec::new();
        let mut header = None;
        for at in 0..stream.len().saturating_sub(3) {
            if stream[at..at + 3] == [0, 0, 1] {
                if stream[at + 3] == 0xB6 {
                    cuts.push(header.take().unwrap_or(at));
                } else if header.is_none() && cuts.is_empty() {
                    header = Some(at);
                }
            }
        }
        cuts.push(stream.len());
        let mut outputs = Vec::new();
        for (index, pair) in cuts.windows(2).enumerate() {
            let packet = stream[pair[0]..pair[1]].to_vec();
            let pts = i64::try_from(index).expect("index");
            outputs.extend(
                decoder
                    .push(&Packet::video(packet, pts, 1, 25, index == 0))
                    .expect("decode"),
            );
        }
        outputs.extend(decoder.drain().expect("drain"));
        let mut got = Vec::new();
        for output in outputs {
            let Output::Picture(picture) = output else {
                continue;
            };
            let PictureSamples::Cpu(samples) = picture.samples() else {
                panic!("the rust decoder returns cpu samples");
            };
            got.extend_from_slice(samples);
        }
        assert_eq!(got, want);
    }

    /// Hardware encode off leaves VideoToolbox out, so the Rust encoder
    /// writes the VOP. A platform encoder registered first would hide it.
    #[test]
    fn mpeg4_visual_encodes_when_the_platform_encoder_is_absent() {
        use cutlass_settings::Hardware;

        let off = Hardware {
            encode: false,
            ..Hardware::default()
        };
        let (_decoders, encoders) = super::register_codecs_with(&off);
        let mut params = CodecParams::with_format(CodecId::Mpeg4, 16, 16, PixelFormat::Rgba8);
        params.bitrate = 200_000;
        let mut encoder = encoders.open(&params).expect("rust mpeg4 encoder");
        let time = cutlass_encode::FrameTime::new(0, 1, 25).expect("time");
        let frame =
            cutlass_encode::CpuFrame::new(16, 16, PixelFormat::Rgba8, vec![128; 16 * 16 * 4], time)
                .expect("frame");
        let packets = encoder
            .push_frame(&cutlass_encode::FrameInput::Cpu(frame))
            .expect("encode");
        assert!(
            packets[0].data.starts_with(&[0, 0, 1, 0xB6]),
            "the rust encoder writes a VOP"
        );
        assert!(
            packets[0]
                .side
                .iter()
                .any(|side| matches!(side, cutlass_decode::SideData::Config(_))),
            "the layer rides on the first packet"
        );
    }

    /// A second of stereo tones, MP3 packets from the Rust encoder, and
    /// what `decoders` makes of them.
    fn mp3_round_trip(
        encoders: &cutlass_encode::EncodeFactory,
        decoders: &cutlass_decode::DecodeFactory,
    ) -> (Vec<Vec<u8>>, Vec<f32>) {
        use cutlass_decode::{ChannelLayout, Output, Packet, Pcm};
        use cutlass_encode::AudioInput;

        let rate = 44_100;
        let mut params = CodecParams::audio(CodecId::Mp3, rate, ChannelLayout::stereo());
        params.bitrate = 128_000;
        params.constant_rate = true;
        let mut encoder = encoders.open(&params).expect("mp3 encoder");
        let samples: Vec<f32> = (0..rate as usize)
            .flat_map(|i| {
                let t = i as f32 / rate as f32;
                [
                    0.3 * (t * 440.0 * std::f32::consts::TAU).sin(),
                    0.2 * (t * 660.0 * std::f32::consts::TAU).sin(),
                ]
            })
            .collect();
        let pcm = Pcm::from_f32(rate, ChannelLayout::stereo(), samples).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("encode");
        packets.extend(encoder.drain().expect("drain"));
        let mut decoder = decoders
            .open(&CodecParams::audio(
                CodecId::Mp3,
                rate,
                ChannelLayout::stereo(),
            ))
            .expect("mp3 decoder");
        let mut decoded = Vec::new();
        for packet in &packets {
            let packet = Packet::audio(packet.data.clone(), packet.pts, packet.duration, rate);
            for output in decoder.push(&packet).expect("decode") {
                if let Output::Audio(audio) = output {
                    decoded.extend_from_slice(audio.pcm.as_f32().expect("f32"));
                }
            }
        }
        for output in decoder.drain().expect("drain") {
            if let Output::Audio(audio) = output {
                decoded.extend_from_slice(audio.pcm.as_f32().expect("f32"));
            }
        }
        let bytes = packets.into_iter().map(|packet| packet.data).collect();
        (bytes, decoded)
    }

    #[test]
    fn mp3_is_coded_by_the_rust_codec_ahead_of_the_platform() {
        let (decoders, encoders) = super::register_codecs();
        let mut rust_decoders = cutlass_decode::DecodeFactory::new();
        let mut rust_encoders = cutlass_encode::EncodeFactory::new();
        cutlass_mp3::register_decoders(&mut rust_decoders);
        cutlass_mp3::register_encoders(&mut rust_encoders);
        let app = mp3_round_trip(&encoders, &decoders);
        let rust = mp3_round_trip(&rust_encoders, &rust_decoders);
        assert!(!rust.0.is_empty() && !rust.1.is_empty());
        assert!(app.0 == rust.0, "the app encodes MP3 with the Rust encoder");
        assert!(app.1 == rust.1, "the app decodes MP3 with the Rust decoder");

        // With the platform first, macOS decodes MP3 itself, and differently:
        // the check above would fail if the order were reversed.
        #[cfg(target_os = "macos")]
        {
            let mut reversed = cutlass_decode::DecodeFactory::new();
            cutlass_platform_apple::register_surface_decoders_with(&mut reversed, true);
            cutlass_mp3::register_decoders(&mut reversed);
            let platform = mp3_round_trip(&rust_encoders, &reversed);
            assert!(platform.1 != rust.1, "the platform decoder was not picked");
        }
    }

    /// With hardware decode off the VP9 decoder is the Rust one on every
    /// platform: it decodes the crate's libvpx fixture to the pictures
    /// FFmpeg decoded, as CPU samples. The encoder export opens is the Rust
    /// one whatever the switches say.
    #[test]
    fn vp9_decodes_and_encodes_in_rust_when_the_platform_is_off() {
        use cutlass_decode::{Output, Packet, PictureSamples};
        use cutlass_settings::Hardware;

        let off = Hardware {
            decode: false,
            encode: false,
            ..Hardware::default()
        };
        let (decoders, encoders) = super::register_codecs_with(&off);
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/codecs/vp9/fixtures");
        let want = std::fs::read(root.join("vp9_altref64.yuv")).expect("reference");
        let mut decoder = decoders
            .open(&CodecParams::video(CodecId::Vp9, 64, 64))
            .expect("rust vp9 decoder");
        assert_eq!(decoder.codec(), CodecId::Vp9);
        let mut outputs = Vec::new();
        for index in 0..8 {
            let frame =
                std::fs::read(root.join(format!("vp9_altref64_{index}.bin"))).expect("fixture");
            outputs.extend(
                decoder
                    .push(&Packet::video(frame, index, 1, 30, index == 0))
                    .expect("decode"),
            );
        }
        outputs.extend(decoder.drain().expect("drain"));
        assert_eq!(outputs.len(), 8);
        let mut got = Vec::new();
        for (index, output) in outputs.iter().enumerate() {
            let Output::Picture(picture) = output else {
                panic!("a picture");
            };
            assert_eq!(picture.pts(), index as i64);
            assert_eq!(picture.info().pixel, PixelFormat::Yuv420p);
            let PictureSamples::Cpu(samples) = picture.samples() else {
                panic!("the rust decoder returns cpu samples");
            };
            got.extend_from_slice(samples);
        }
        assert_eq!(got, want);

        for factory in [&encoders, &super::register_codecs().1] {
            let encoder = factory
                .open(&picture(CodecId::Vp9, 64, 48))
                .expect("rust vp9 encoder");
            assert_eq!(
                cutlass_encode::Encoder::codec(encoder.as_ref()),
                CodecId::Vp9
            );
        }
    }

    #[test]
    fn prores_opens_in_rust_when_the_platform_is_off() {
        use cutlass_settings::Hardware;

        let off = Hardware {
            decode: false,
            encode: false,
            ..Hardware::default()
        };
        let (decoders, encoders) = super::register_codecs_with(&off);
        let mut read = CodecParams::with_format(CodecId::Prores, 64, 48, PixelFormat::Yuv420p);
        read.extra = b"ap4h".to_vec();
        let decoder = decoders.open(&read).expect("rust prores decoder");
        assert_eq!(
            cutlass_decode::Decoder::codec(decoder.as_ref()),
            CodecId::Prores
        );
        let mut write = picture(CodecId::Prores, 64, 48);
        write.extra = b"apch".to_vec();
        let encoder = encoders.open(&write).expect("rust prores encoder");
        assert_eq!(
            cutlass_encode::Encoder::codec(encoder.as_ref()),
            CodecId::Prores
        );
    }

    #[test]
    fn motion_jpeg_opens_in_rust_when_the_platform_is_off() {
        use cutlass_settings::Hardware;

        let off = Hardware {
            decode: false,
            encode: false,
            ..Hardware::default()
        };
        let (decoders, encoders) = super::register_codecs_with(&off);
        let mut read = CodecParams::with_format(CodecId::Mjpeg, 64, 48, PixelFormat::Rgba8);
        read.extra = b"jpeg\x01\x00".to_vec();
        let decoder = decoders.open(&read).expect("rust motion jpeg decoder");
        assert_eq!(
            cutlass_decode::Decoder::codec(decoder.as_ref()),
            CodecId::Mjpeg
        );
        let encoder = encoders
            .open(&picture(CodecId::Mjpeg, 64, 48))
            .expect("rust motion jpeg encoder");
        assert_eq!(
            cutlass_encode::Encoder::codec(encoder.as_ref()),
            CodecId::Mjpeg
        );
    }

    /// With hardware decode on, Motion JPEG still decodes in Rust: here a
    /// 4:2:2 frame, which VideoToolbox opens for and then refuses.
    #[test]
    fn motion_jpeg_decodes_in_rust_ahead_of_the_platform() {
        let rgba: Vec<u8> = (0..64u32 * 48)
            .flat_map(|i| [(i % 64 * 4) as u8, (i / 64 * 5) as u8, 90, 255])
            .collect();
        let mut encoder = cutlass_mjpeg::MjpegEncoder::open(&picture(CodecId::Mjpeg, 64, 48))
            .expect("encoder")
            .with_sampling(cutlass_mjpeg::Sampling::Yuv422);
        let frame = encoder.encode_rgba(64, 48, &rgba, 1, 30).expect("frame");
        let decode = |decoders: &cutlass_decode::DecodeFactory| {
            let params = CodecParams::with_format(CodecId::Mjpeg, 64, 48, PixelFormat::Rgba8);
            let mut decoder = decoders.open(&params)?;
            let mut outputs =
                decoder.push(&cutlass_decode::Packet::audio(frame.clone(), 0, 1, 30))?;
            outputs.extend(decoder.drain()?);
            Ok::<usize, cutlass_decode::CodecError>(outputs.len())
        };
        let (decoders, _) = super::register_codecs();
        assert_eq!(decode(&decoders).expect("the app decodes it"), 1);
        #[cfg(target_os = "macos")]
        {
            let mut reversed = cutlass_decode::DecodeFactory::new();
            cutlass_platform_apple::register_surface_decoders_with(&mut reversed, true);
            cutlass_mjpeg::register_decoders(&mut reversed);
            let platform = decode(&reversed);
            assert!(!matches!(platform, Ok(1)), "VideoToolbox decoded 4:2:2");
        }
    }

    #[test]
    fn settings_load_from_the_file_or_fall_back_to_defaults() {
        let dir = std::env::temp_dir().join(format!("cutlass-settings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("settings.json");
        assert_eq!(
            super::load_settings(&path),
            cutlass_settings::Settings::default()
        );
        std::fs::write(&path, r#"{"hardware":{"decode":false}}"#).expect("write");
        let loaded = super::load_settings(&path);
        assert!(!loaded.hardware.decode);
        assert!(loaded.hardware.encode);
        // A file that does not read: the defaults, and where it was moved.
        std::fs::write(&path, "{").expect("write");
        let mut loaded = super::load_settings(&path);
        assert_eq!(
            loaded.set_aside.take(),
            Some(dir.join("settings.json.damaged"))
        );
        assert_eq!(loaded, cutlass_settings::Settings::default());
        std::fs::remove_dir_all(&dir).expect("clean");
    }

    #[test]
    fn the_desktop_opens_jpeg_after_the_platform_codecs() {
        let (decoders, encoders) = super::register_codecs();
        decoders
            .open(&picture(CodecId::Jpeg, 8, 8))
            .expect("jpeg decoder");
        encoders
            .open(&picture(CodecId::Jpeg, 8, 8))
            .expect("jpeg encoder");
    }

    /// The app's WebP decoder is the Rust one, ahead of ImageIO: an
    /// animation's later packets paint onto the canvas the first packet
    /// started, which only `cutlass-webp` keeps.
    #[test]
    fn the_desktop_decodes_webp_in_rust_ahead_of_the_platform() {
        use cutlass_decode::{Decoder, Output, Packet, PictureSamples};

        let file = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../crates/codecs/webp/tests/fixtures/anim-mux.webp"),
        )
        .unwrap();
        // The first frame's packet ends where the second `ANMF` starts.
        let second = file
            .windows(4)
            .enumerate()
            .filter(|(_, word)| *word == b"ANMF")
            .nth(1)
            .unwrap()
            .0;
        let packets = [file[..second].to_vec(), file[second..].to_vec()];
        let samples = |decoder: &mut dyn Decoder| -> Vec<Vec<u8>> {
            let mut out = Vec::new();
            for data in &packets {
                for output in decoder
                    .push(&Packet::audio(data.clone(), 0, 0, 1000))
                    .unwrap()
                {
                    let Output::Picture(picture) = output else {
                        panic!("picture");
                    };
                    let PictureSamples::Cpu(bytes) = picture.samples() else {
                        panic!("the platform decoder answered");
                    };
                    out.push(bytes.to_vec());
                }
            }
            out
        };
        let (decoders, _) = super::register_codecs();
        let mut app = decoders.open(&picture(CodecId::Webp, 40, 30)).unwrap();
        assert_eq!(Decoder::codec(app.as_ref()), CodecId::Webp);
        let mut rust = cutlass_webp::WebpDecoder::open(&picture(CodecId::Webp, 40, 30)).unwrap();
        let from_app = samples(app.as_mut());
        assert_eq!(from_app.len(), 6);
        assert_eq!(from_app, samples(&mut rust));
    }

    #[test]
    fn rust_codecs_open_when_the_platform_has_none() {
        let (decoders, encoders) = super::register_codecs();
        let video = CodecParams::video(CodecId::Av1, 16, 16);
        let decoder = decoders.open(&video).expect("decoder");
        let encoder = encoders.open(&video).expect("encoder");
        assert_eq!(
            cutlass_decode::Decoder::codec(decoder.as_ref()),
            CodecId::Av1
        );
        assert_eq!(
            cutlass_encode::Encoder::codec(encoder.as_ref()),
            CodecId::Av1
        );
    }

    #[test]
    fn pcm_falls_through_when_the_platform_declines_the_layout() {
        use cutlass_decode::{ChannelLayout, Decoder, Output, Packet, SampleFormat};
        use cutlass_encode::{AudioInput, Encoder};

        let (decoders, encoders) = super::register_codecs();
        let mut wide = CodecParams::audio(CodecId::Pcm, 48_000, ChannelLayout::mono());
        wide.extra = vec![5, 0, 0];
        wide.sample_format = Some(SampleFormat::F32);
        let mut decoder = decoders.open(&wide).expect("pcm decoder");
        let outputs = decoder
            .push(&Packet::audio(0.5f64.to_le_bytes().to_vec(), 0, 1, 48_000))
            .expect("f64 packet");
        let Output::Audio(audio) = &outputs[0] else {
            panic!("audio");
        };
        assert_eq!(Decoder::codec(decoder.as_ref()), CodecId::Pcm);
        assert_eq!(audio.pcm.samples, 1);
        assert_eq!(audio.pcm.as_f32(), Some(&[0.5][..]));

        let mut spec = CodecParams::audio(CodecId::Pcm, 48_000, ChannelLayout::mono());
        spec.extra = vec![1, 0, 0];
        spec.sample_format = Some(SampleFormat::I16);
        let mut encoder = encoders.open(&spec).expect("pcm encoder");
        assert_eq!(Encoder::codec(encoder.as_ref()), CodecId::Pcm);
        let pcm =
            cutlass_decode::Pcm::from_i16(48_000, ChannelLayout::mono(), vec![7]).expect("pcm");
        let packets = encoder.push(&AudioInput { pcm }).expect("encode");
        assert_eq!(packets.len(), 1);
        assert!(!packets[0].data.is_empty());
    }

    /// Half a second of a stereo chord through `encoder`, in uneven pushes.
    fn opus_packets(encoder: &mut dyn cutlass_encode::Encoder) -> Vec<cutlass_encode::Packet> {
        use cutlass_decode::{ChannelLayout, Pcm};
        let samples: Vec<f32> = (0..2 * 24_000)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4 + ((i as f32) * 0.002).sin() * 0.2)
            .collect();
        let mut packets = Vec::new();
        for chunk in samples.chunks(2 * 1500) {
            let pcm = Pcm::from_f32(48_000, ChannelLayout::stereo(), chunk.to_vec()).expect("pcm");
            let input = cutlass_encode::AudioInput { pcm };
            packets.extend(encoder.push(&input).expect("push"));
        }
        packets.extend(encoder.drain().expect("drain"));
        packets
    }

    /// Every sample `decoder` gives for `packets`.
    fn opus_samples(
        decoder: &mut dyn cutlass_decode::Decoder,
        packets: &[cutlass_encode::Packet],
    ) -> Vec<f32> {
        let mut out = Vec::new();
        for packet in packets {
            for output in decoder.push(packet).expect("push") {
                if let cutlass_decode::Output::Audio(audio) = output {
                    out.extend(audio.pcm.as_f32().expect("f32"));
                }
            }
        }
        out
    }

    #[test]
    fn the_rust_opus_codec_goes_ahead_of_the_platform_one() {
        use cutlass_decode::ChannelLayout;

        let (decoders, encoders) = super::register_codecs();
        let mut spec = CodecParams::audio(CodecId::Opus, 48_000, ChannelLayout::stereo());
        spec.bitrate = 96_000;
        let mut app = encoders.open(&spec).expect("app opus encoder");
        let mut rust = cutlass_opus::OpusEncoder::open(&spec).expect("rust opus encoder");
        let packets = opus_packets(&mut rust);
        assert_eq!(opus_packets(app.as_mut()), packets);

        let listen = CodecParams::audio(CodecId::Opus, 48_000, ChannelLayout::stereo());
        let mut app = decoders.open(&listen).expect("app opus decoder");
        let mut rust = cutlass_opus::OpusDecoder::open(&listen).expect("rust opus decoder");
        let decoded = opus_samples(&mut rust, &packets);
        assert_eq!(opus_samples(app.as_mut(), &packets), decoded);

        // Platform first, the Apple codecs take Opus and give other bytes
        // and samples: the checks above would fail in that order.
        #[cfg(target_os = "macos")]
        {
            let mut reversed = cutlass_encode::EncodeFactory::new();
            cutlass_platform_apple::register_encoders_with(&mut reversed, true);
            cutlass_opus::register_encoders(&mut reversed);
            let mut platform = reversed.open(&spec).expect("platform opus encoder");
            assert_ne!(opus_packets(platform.as_mut()), packets);

            let mut reversed = cutlass_decode::DecodeFactory::new();
            cutlass_platform_apple::register_surface_decoders_with(&mut reversed, true);
            cutlass_opus::register_decoders(&mut reversed);
            let mut platform = reversed.open(&listen).expect("platform opus decoder");
            assert_ne!(opus_samples(platform.as_mut(), &packets), decoded);
        }
    }

    /// Packets and samples from one encoder and one decoder.
    fn ac3_round_trip(
        encoder: &mut dyn cutlass_encode::Encoder,
        decoder: &mut dyn cutlass_decode::Decoder,
    ) -> (Vec<Vec<u8>>, Vec<f32>) {
        use cutlass_decode::{ChannelLayout, Output, Pcm};
        use cutlass_encode::AudioInput;

        let rate = 48_000u32;
        let frames = 1536 * 2;
        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let t = i as f32 / rate as f32;
                [
                    0.3 * (t * 440.0 * std::f32::consts::TAU).sin(),
                    0.2 * (t * 660.0 * std::f32::consts::TAU).sin(),
                ]
            })
            .collect();
        let pcm = Pcm::from_f32(rate, ChannelLayout::stereo(), samples).expect("pcm");
        let mut packets = encoder.push(&AudioInput { pcm }).expect("encode");
        packets.extend(encoder.drain().expect("drain"));
        let mut decoded = Vec::new();
        for packet in &packets {
            for output in decoder.push(packet).expect("decode") {
                if let Output::Audio(audio) = output {
                    decoded.extend_from_slice(audio.pcm.as_f32().expect("f32"));
                }
            }
        }
        for output in decoder.drain().expect("drain") {
            if let Output::Audio(audio) = output {
                decoded.extend_from_slice(audio.pcm.as_f32().expect("f32"));
            }
        }
        let bytes = packets.into_iter().map(|packet| packet.data).collect();
        (bytes, decoded)
    }

    #[test]
    fn ac3_and_eac3_are_coded_by_the_rust_codec_ahead_of_the_platform() {
        use cutlass_decode::ChannelLayout;

        let (decoders, encoders) = super::register_codecs();
        for codec in [CodecId::Ac3, CodecId::Eac3] {
            let mut spec = CodecParams::audio(codec, 48_000, ChannelLayout::stereo());
            spec.bitrate = 192_000;
            let mut rust_encoder = cutlass_ac3::Ac3Encoder::open(&spec).expect("rust encoder");
            let mut rust_decoder = cutlass_ac3::Ac3Decoder::open(&spec).expect("rust decoder");
            let rust = ac3_round_trip(&mut rust_encoder, &mut rust_decoder);
            assert!(!rust.0.is_empty() && !rust.1.is_empty(), "{codec:?}");
            let mut app_encoder = encoders.open(&spec).expect("app encoder");
            let mut app_decoder = decoders.open(&spec).expect("app decoder");
            let app = ac3_round_trip(app_encoder.as_mut(), app_decoder.as_mut());
            assert!(app.0 == rust.0, "{codec:?} encodes with the Rust encoder");
            assert!(app.1 == rust.1, "{codec:?} decodes with the Rust decoder");

            // AudioToolbox registers both ids. When it accepts the
            // parameters its bytes and samples differ, so a reversed
            // registration fails here. A refusal falls through to Rust.
            #[cfg(target_os = "macos")]
            {
                let mut only = cutlass_encode::EncodeFactory::new();
                cutlass_platform_apple::register_encoders_with(&mut only, true);
                if let Ok(mut platform) = only.open(&spec) {
                    let mut again = cutlass_ac3::Ac3Decoder::open(&spec).expect("decoder");
                    let encoded = ac3_round_trip(platform.as_mut(), &mut again);
                    assert!(
                        encoded.0 != rust.0,
                        "{codec:?} platform encoder matched the Rust encoder"
                    );
                }
                let mut only = cutlass_decode::DecodeFactory::new();
                cutlass_platform_apple::register_surface_decoders_with(&mut only, true);
                let mut platform = only.open(&spec).expect("platform decoder");
                let mut rust_encoder = cutlass_ac3::Ac3Encoder::open(&spec).expect("encoder");
                let decoded = ac3_round_trip(&mut rust_encoder, platform.as_mut());
                assert!(
                    decoded.1 != rust.1,
                    "{codec:?} platform decoder matched the Rust decoder"
                );
            }
        }
    }

    /// The codec configuration a Vorbis encoder hands the muxer: the three
    /// headers on its first packet.
    fn vorbis_config(packets: &[cutlass_encode::Packet]) -> Vec<u8> {
        packets
            .iter()
            .flat_map(|packet| &packet.side)
            .find_map(|side| match side {
                cutlass_encode::SideData::Config(config) => Some(config.clone()),
                _ => None,
            })
            .expect("vorbis headers")
    }

    /// The app's Vorbis codec is the Rust one: its packets and its samples
    /// are those `cutlass_vorbis` gives when opened directly, so a platform
    /// codec registered ahead of it would fail both checks.
    #[test]
    fn the_rust_vorbis_codec_goes_ahead_of_the_platform_one() {
        use cutlass_decode::ChannelLayout;

        let (decoders, encoders) = super::register_codecs();
        let mut spec = CodecParams::audio(CodecId::Vorbis, 48_000, ChannelLayout::stereo());
        spec.bitrate = 128_000;
        let mut app = encoders.open(&spec).expect("app vorbis encoder");
        assert_eq!(
            cutlass_encode::Encoder::codec(app.as_ref()),
            CodecId::Vorbis
        );
        let mut rust = cutlass_vorbis::VorbisEncoder::open(&spec).expect("rust vorbis encoder");
        let packets = opus_packets(&mut rust);
        assert!(packets.len() > 10);
        assert_eq!(opus_packets(app.as_mut()), packets);

        let mut listen = CodecParams::audio(CodecId::Vorbis, 48_000, ChannelLayout::stereo());
        listen.extra = vorbis_config(&packets);
        let mut app = decoders.open(&listen).expect("app vorbis decoder");
        assert_eq!(
            cutlass_decode::Decoder::codec(app.as_ref()),
            CodecId::Vorbis
        );
        let mut rust = cutlass_vorbis::VorbisDecoder::open(&listen).expect("rust vorbis decoder");
        let decoded = opus_samples(&mut rust, &packets);
        assert!(decoded.iter().any(|sample| sample.abs() > 0.1));
        assert_eq!(opus_samples(app.as_mut(), &packets), decoded);
    }

    #[test]
    fn alac_opens_for_import_and_export() {
        use cutlass_decode::{ChannelLayout, SampleFormat};

        let (decoders, encoders) = super::register_codecs();
        let mut spec = CodecParams::audio(CodecId::Alac, 48_000, ChannelLayout::stereo());
        spec.sample_format = Some(SampleFormat::F32);
        let encoder = encoders.open(&spec).expect("alac encoder");
        assert_eq!(
            cutlass_encode::Encoder::codec(encoder.as_ref()),
            CodecId::Alac
        );
        spec.extra = cutlass_alac::Cookie::new(cutlass_alac::AlacConfig::new(48_000, 2, 24, 4096))
            .to_bytes();
        let decoder = decoders.open(&spec).expect("alac decoder");
        assert_eq!(
            cutlass_decode::Decoder::codec(decoder.as_ref()),
            CodecId::Alac
        );
    }

    #[test]
    fn the_rust_alac_encoder_goes_ahead_of_the_platform_one() {
        use cutlass_decode::{ChannelLayout, Pcm, SampleFormat};
        use cutlass_encode::{AudioInput, Encoder};

        let (_, encoders) = super::register_codecs();
        let mut spec = CodecParams::audio(CodecId::Alac, 48_000, ChannelLayout::stereo());
        spec.sample_format = Some(SampleFormat::F32);
        let samples: Vec<f32> = (0..2 * 5000)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let pcm = Pcm::from_f32(48_000, ChannelLayout::stereo(), samples).expect("pcm");
        let input = AudioInput { pcm };
        let encode = |encoder: &mut dyn Encoder| {
            let mut packets = encoder.push(&input).expect("push");
            packets.extend(encoder.drain().expect("drain"));
            packets
        };
        let mut app = encoders.open(&spec).expect("app alac encoder");
        let mut rust = cutlass_alac::AlacEncoder::open(&spec).expect("rust alac encoder");
        assert_eq!(encode(app.as_mut()), encode(&mut rust));
    }

    #[test]
    fn boot_writes_the_log_and_an_error() {
        super::test_log::text();
        super::report_error("window failed");
        let text = super::test_log::text();
        assert!(text.contains("log file"), "{text}");
        assert!(
            text.contains(&format!("Cutlass {}", env!("CARGO_PKG_VERSION"))),
            "{text}"
        );
        assert!(text.contains(std::env::consts::OS), "{text}");
        assert!(text.contains("ERROR"), "{text}");
        assert!(text.contains("window failed"), "{text}");
    }
}

/// One log for the whole test process. The logger is global, so tests that
/// read it share this folder and look for their own words.
#[cfg(test)]
pub(crate) mod test_log {
    use std::path::PathBuf;
    use std::sync::OnceLock;

    /// The live log file, opened through [`super::boot`] on first use.
    pub(crate) fn path() -> &'static PathBuf {
        static PATH: OnceLock<PathBuf> = OnceLock::new();
        PATH.get_or_init(|| {
            let directory =
                std::env::temp_dir().join(format!("cutlass-desktop-log-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&directory);
            super::boot(Some(&directory)).unwrap()
        })
    }

    /// Everything logged so far.
    pub(crate) fn text() -> String {
        std::fs::read_to_string(path()).unwrap_or_default()
    }
}
