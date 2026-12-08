//! A Main 10 stream from another encoder than libx265, through the opener
//! the engine uses (`register_decoders` and a `DecodeFactory`).
//!
//! `tests/fixtures/main10-videotoolbox.hevc` was written on a Mac by
//! Apple's VideoToolbox encoder through FFmpeg 8.1.1:
//!
//! ```text
//! ffmpeg -f lavfi -i "testsrc2=size=128x72:rate=30,setparams=color_primaries=bt2020:\
//!   color_trc=smpte2084:colorspace=bt2020nc" -frames:v 12 -pix_fmt p010le \
//!   -c:v hevc_videotoolbox -profile:v main10 -f hevc main10-videotoolbox.hevc
//! ```
//!
//! [`SAMPLES`] holds a hash of each picture `ffmpeg -threads 1 -f rawvideo
//! -pix_fmt yuv420p10le` decoded from it, so the test runs with no FFmpeg;
//! when `ffmpeg` is installed the samples are also compared with a fresh
//! decode, byte for byte.

#[cfg(test)]
#[path = "../examples/common/mod.rs"]
mod common;

#[cfg(test)]
mod videotoolbox {
    use std::path::Path;
    use std::process::Command;

    use cutlass_decode::{
        ColorMatrix, ColorPrimaries, ColorRange, DecodeFactory, Output, Packet, PictureSamples,
        PixelFormat, Transfer,
    };

    use super::common;

    const SIZE: (u32, u32) = (128, 72);

    /// FNV-1a, 64 bits, of each picture FFmpeg decoded, in output order.
    const SAMPLES: [u64; 12] = [
        0x36a2_9d50_454c_5487,
        0x2308_483d_8a78_7993,
        0xe710_76f8_ca80_a8b4,
        0xb3d6_534c_5a0b_829a,
        0x4ab9_c4ff_bce5_e4a5,
        0x0223_a77f_6de0_6ca4,
        0xc16a_aef8_8227_1557,
        0x73c2_efba_fc1b_88e8,
        0x5b62_d936_bf5e_f2cc,
        0x4aba_adbf_711a_f5c2,
        0x092e_d3cd_af7a_7a4a,
        0xa43b_fbdd_8fd8_4b45,
    ];

    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    fn path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/main10-videotoolbox.hevc")
    }

    /// Every picture's packed bytes as the engine's decoder returns them.
    fn engine_pictures() -> Vec<(cutlass_decode::PictureInfo, Vec<u8>)> {
        let (params, units) = common::read(path().to_str().expect("path")).expect("fixture");
        let mut factory = DecodeFactory::new();
        cutlass_hevc::register_decoders(&mut factory);
        let mut decoder = factory.open(&params).expect("the engine's decoder");
        let mut outputs = Vec::new();
        for (n, unit) in units.iter().enumerate() {
            let packet = Packet::video(unit.clone(), n as i64, 1, 30, n == 0);
            outputs.extend(decoder.push(&packet).expect("push"));
        }
        outputs.extend(decoder.drain().expect("drain"));
        outputs
            .into_iter()
            .map(|output| {
                let Output::Picture(picture) = output else {
                    panic!("audio from a video decoder");
                };
                let PictureSamples::Cpu(bytes) = picture.samples() else {
                    panic!("not on the CPU");
                };
                (picture.info(), bytes.to_vec())
            })
            .collect()
    }

    #[test]
    fn a_videotoolbox_main10_stream_reaches_the_engine_as_ffmpeg_decodes_it() {
        let got = engine_pictures();
        assert_eq!(got.len(), SAMPLES.len(), "pictures");
        for (at, ((info, bytes), want)) in got.iter().zip(SAMPLES).enumerate() {
            assert_eq!(info.pixel, PixelFormat::Yuv420p10, "picture {at}");
            assert_eq!((info.width, info.height), SIZE, "picture {at}");
            assert_eq!(info.primaries, ColorPrimaries::Bt2020, "picture {at}");
            assert_eq!(info.transfer, Transfer::Pq, "picture {at}");
            assert_eq!(info.matrix, ColorMatrix::Bt2020, "picture {at}");
            assert_eq!(info.range, ColorRange::Limited, "picture {at}");
            assert_eq!(fnv(bytes), want, "picture {at}: samples");
        }
        let Ok(raw) = Command::new("ffmpeg")
            .args(["-v", "error", "-threads", "1", "-i"])
            .arg(path())
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"])
            .output()
        else {
            eprintln!("skipped the fresh comparison: ffmpeg is not installed");
            return;
        };
        assert!(raw.status.success(), "ffmpeg did not decode the fixture");
        let frame = (SIZE.0 * SIZE.1 * 3) as usize;
        assert_eq!(raw.stdout.len(), frame * got.len());
        for (at, ((_, bytes), want)) in got.iter().zip(raw.stdout.chunks(frame)).enumerate() {
            assert!(bytes.as_slice() == want, "picture {at} against ffmpeg");
        }
    }
}
