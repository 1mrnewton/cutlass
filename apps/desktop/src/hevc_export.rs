//! An HEVC movie exported with the codecs the desktop registers, read back
//! the way another player reads it.
//!
//! On a Mac the encoder is VideoToolbox's, as hardware encoding is on
//! unless the user turns it off; elsewhere it is the platform's or the
//! Rust one. Each must leave a real `hvcC` in the file. Cutlass's own
//! reader also takes a private envelope of the same parameter sets, so a
//! round trip inside the app does not show an envelope that got into a file.

use std::path::{Path, PathBuf};
use std::process::Command;

use cutlass_codec::{CodecId, nal};
use cutlass_export::MovieFormat;
use cutlass_model::Micros;

/// A fifth of a second of the engine's pattern picture as an HEVC movie.
fn hevc_movie(path: &Path, format: MovieFormat) {
    let pattern =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png");
    let mut draft = cutlass_export::proxy_draft(&pattern, 64, 32, Micros(200_000), 30.0);
    draft.materials.videos[0].kind = "photo".to_owned();
    let request = cutlass_export::ExportRequest {
        codec: CodecId::Hevc,
        container: format.container(),
        ..cutlass_export::proxy_request(&draft, 720)
    };
    assert!(format.holds_picture(CodecId::Hevc));
    let (decoders, encoders) = crate::register_codecs();
    let readers = crate::readers::readers_with(decoders);
    let fonts = crate::face::FaceTable::default();
    let sources = cutlass_export::MovieSources {
        draft: &draft,
        root: None,
        readers: &readers,
        fonts: &fonts,
        renderer: None,
        encoders: &encoders,
    };
    cutlass_export::write_movie(&sources, &request, path, &mut |_, _| true).unwrap();
}

/// The payload of the file's `hvcC` box.
fn hvcc_box(bytes: &[u8]) -> &[u8] {
    let at = bytes
        .windows(4)
        .position(|name| name == b"hvcC")
        .expect("an hvcC box");
    let size = u32::from_be_bytes(bytes[at - 4..at].try_into().unwrap());
    let end = at - 4 + usize::try_from(size).unwrap();
    &bytes[at + 4..end]
}

/// FFmpeg's `ffprobe`, when this machine has it.
fn ffprobe() -> Option<String> {
    [
        "/opt/homebrew/bin/ffprobe",
        "/usr/local/bin/ffprobe",
        "ffprobe",
    ]
    .into_iter()
    .find(|path| {
        Command::new(path)
            .arg("-version")
            .output()
            .is_ok_and(|out| out.status.success())
    })
    .map(str::to_owned)
}

/// A strict reader takes the `hvcC` of an exported MP4 and movie: version
/// 1, 4-byte lengths, and a VPS, an SPS and a PPS. The private envelope is
/// refused by that reader, and is not what the file holds. FFmpeg, where
/// it is installed, decodes every picture of the MP4, the movie and the
/// Matroska file without a complaint.
#[test]
fn an_exported_hevc_movie_holds_a_real_hvcc_that_other_players_read() {
    let dir = std::env::temp_dir().join(format!("cutlass-hevc-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let envelope =
        nal::write_hevc_envelope(&[vec![0x40, 1], vec![0x42, 1], vec![0x44, 1]]).unwrap();
    assert!(
        nal::hevc_config(&envelope).is_err(),
        "a strict reader refuses the private envelope"
    );
    let ffprobe = ffprobe();
    if ffprobe.is_none() {
        eprintln!("ffprobe was not found: the files are checked by the strict reader only");
    }
    for format in [MovieFormat::Mp4, MovieFormat::Mov, MovieFormat::Mkv] {
        let path = dir.join(format!("cut.{}", format.extension()));
        hevc_movie(&path, format);
        if format != MovieFormat::Mkv {
            let bytes = std::fs::read(&path).unwrap();
            let record = hvcc_box(&bytes);
            assert!(!record.starts_with(nal::HEVC_ENVELOPE), "{format:?}");
            assert_eq!(record[0], 1, "{format:?}: configurationVersion");
            let sets = nal::hevc_config(record)
                .unwrap_or_else(|error| panic!("{format:?}: a strict hvcC parse: {error}"));
            assert_eq!(sets.length_size, 4, "{format:?}");
            for kind in [32, 33, 34] {
                assert!(
                    sets.nals
                        .iter()
                        .any(|set| nal::hevc_type(set) == Some(kind)),
                    "{format:?}: no parameter set of type {kind}"
                );
            }
        }
        if let Some(ffprobe) = &ffprobe {
            let out = Command::new(ffprobe)
                .args([
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,nb_read_frames",
                    "-of",
                    "csv=p=0",
                ])
                .arg(&path)
                .output()
                .unwrap();
            let complaints = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && complaints.trim().is_empty(),
                "{format:?}: {complaints}"
            );
            assert_eq!(
                String::from_utf8_lossy(&out.stdout).trim(),
                "hevc,6",
                "{format:?}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
