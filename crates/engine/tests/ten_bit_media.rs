//! A 10-bit movie through the engine's reader with the Rust decoders: an
//! MP4 of High 10 H.264 and one of Main 10 HEVC, written by libx264 and
//! libx265 through `ffmpeg`, reach the engine as 10-bit 4:2:0 with the
//! PQ and BT.2020 tags they carry, sample for sample as FFmpeg decodes
//! them. The test skips when `ffmpeg` or either encoder is missing.

#[cfg(test)]
mod ten_bit {
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use cutlass_codec::ContainerId;
    use cutlass_codec::access::{ColorMatrix, ColorPrimaries, ColorRange, PixelFormat, Transfer};
    use cutlass_container::{Demux, OpenError, ProbeResult};
    use cutlass_engine::{DecodedFrame, ReaderFactory, decoded_picture};
    use cutlass_picture::Picture;

    const SIZE: (u32, u32) = (96, 64);
    const FRAMES: usize = 12;

    fn probe_mp4(header: &[u8]) -> ProbeResult {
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

    fn open_mp4(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        let file = File::open(path).map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?;
        Ok(Box::new(cutlass_isobmff::IsoBmffFile::open(file)?))
    }

    fn readers() -> ReaderFactory {
        let mut readers = ReaderFactory::new();
        readers.register_container(probe_mp4, open_mp4);
        cutlass_h264::register_decoders(readers.decoders_mut());
        cutlass_hevc::register_decoders(readers.decoders_mut());
        readers
    }

    /// Twelve pictures of a moving pattern in 10-bit 4:2:0 with PQ and
    /// BT.2020 tags, in an MP4, or `None` when this `ffmpeg` cannot write it.
    fn movie(encoder: &str, path: &Path) -> Option<()> {
        let (w, h) = SIZE;
        let output = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i"])
            .arg(format!(
                "testsrc2=size={w}x{h}:rate=30,setparams=color_primaries=bt2020:\
                 color_trc=smpte2084:colorspace=bt2020nc:range=tv"
            ))
            .args(["-frames:v", &FRAMES.to_string(), "-pix_fmt", "yuv420p10le"])
            .args(["-c:v", encoder])
            .arg(path)
            .output()
            .ok()?;
        output.status.success().then_some(())
    }

    fn ffmpeg_frames(path: &Path) -> Vec<Vec<u8>> {
        let raw = Command::new("ffmpeg")
            .args(["-v", "error", "-threads", "1", "-i"])
            .arg(path)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"])
            .output()
            .expect("ffmpeg");
        assert!(raw.status.success(), "ffmpeg did not decode {path:?}");
        let frame = (SIZE.0 * SIZE.1 * 3) as usize;
        raw.stdout.chunks(frame).map(<[u8]>::to_vec).collect()
    }

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "cutlass-engine-ten-bit-{name}-{}.mp4",
            std::process::id()
        ))
    }

    #[test]
    fn ten_bit_movies_reach_the_engine_at_ten_bits() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("skipped: ffmpeg is not installed");
            return;
        }
        let readers = readers();
        for encoder in ["libx264", "libx265"] {
            let path = scratch(encoder);
            if movie(encoder, &path).is_none() {
                eprintln!("skipped {encoder}: this ffmpeg cannot write it");
                continue;
            }
            let want = ffmpeg_frames(&path);
            assert_eq!(want.len(), FRAMES, "{encoder}");
            let mut media = readers.open(&path).expect("open");
            let mut got = 0;
            while let Some(held) = media.next_picture().expect("picture") {
                let DecodedFrame::Coded {
                    width,
                    height,
                    pixel,
                    primaries,
                    transfer,
                    matrix,
                    range,
                    bytes,
                } = &held.frame
                else {
                    panic!("{encoder}: not coded samples");
                };
                assert_eq!((*width, *height), SIZE, "{encoder}");
                assert_eq!(*pixel, PixelFormat::Yuv420p10, "{encoder} picture {got}");
                assert_eq!(*primaries, ColorPrimaries::Bt2020, "{encoder}");
                assert_eq!(*transfer, Transfer::Pq, "{encoder}");
                assert_eq!(*matrix, ColorMatrix::Bt2020, "{encoder}");
                assert_eq!(*range, ColorRange::Limited, "{encoder}");
                assert!(
                    bytes.as_slice() == want[got].as_slice(),
                    "{encoder} picture {got}: samples"
                );
                // The engine converts the 10-bit samples into its picture.
                let Picture::Cpu(rgba) = decoded_picture(&held.frame).expect("picture") else {
                    panic!("{encoder}: a platform picture");
                };
                assert_eq!((rgba.width(), rgba.height()), SIZE);
                got += 1;
            }
            assert_eq!(got, FRAMES, "{encoder}: pictures");
            let _ = std::fs::remove_file(&path);
        }
    }
}
