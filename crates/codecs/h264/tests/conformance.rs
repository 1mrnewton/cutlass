//! The ITU-T H.264.1 conformance bitstreams, decoded and compared sample by
//! sample with the reference pictures shipped beside each stream.
//!
//! The streams are not in the repository: ITU's terms allow downloading them
//! for use, not redistributing them. Fetch the zips from
//! <https://www.itu.int/wftp3/av-arch/jvt-site/draft_conformance/> (folders
//! `AVCv1`, `FRExt` and `Professional_profiles`), unzip each into its own
//! folder named after the zip, and point `CUTLASS_H264_CONFORMANCE` at the
//! folder that holds them:
//!
//! ```text
//! CUTLASS_H264_CONFORMANCE=/path/to/streams \
//!     cargo test --release -p cutlass-h264 --test conformance -- --ignored --nocapture
//! ```
//!
//! `CUTLASS_H264_CONFORMANCE_ONLY` keeps the streams whose folder name
//! contains it. `CUTLASS_H264_CONFORMANCE_DUMP` names a folder to write each
//! stream's decoded pictures into, laid out as its reference is. The test prints one line a stream and fails when a stream
//! outside [`KNOWN`] fails, or when one inside it passes.

#![allow(clippy::print_stdout)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use cutlass_decode::{CodecId, CodecParams, Packet, VideoDecoder, VideoOutput};
use cutlass_h264::H264Decoder;

/// Streams expected to fail, each with the reason. A stream listed here that
/// passes fails the run, so the list stays true.
const KNOWN: &[(&str, &str)] = &[
    (
        "CABREF3_Sand_D",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CAFI1_SVA_C",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CAMACI3_Sony_C",
        "MBAFF with constrained intra prediction differs from picture 1 (not found yet)",
    ),
    (
        "CAPA1_TOSHIBA_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CAPAMA3_Sand_F",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVFI1_SVA_C",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVFI1_Sony_D",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVFI2_SVA_C",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVFI2_Sony_H",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVMAPAQP3_Sony_E",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVMP_MOT_FLD_L30_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVMP_MOT_FRM_L31_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVNLFI1_Sony_C",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVNLFI2_Sony_H",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "CVPA1_TOSHIBA_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "FM1_BT_B",
        "slice groups with arbitrary slice order: intra mb type error at access unit 5 (not found yet)",
    ),
    (
        "FM1_FT_E",
        "slice groups: slice group map error at access unit 251 (not found yet)",
    ),
    (
        "FRExt2_Panasonic_C",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "FRExt4_Panasonic_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "HCAFF1_HHI_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "HCHP3_HHI_A",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "HPCAFLNL_BRCM_C",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "HPCAFL_BRCM_C",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "HPCAMAPALQ_BRCM_B",
        "MBAFF frames mixed with field pictures differ from picture 1 (not found yet)",
    ),
    ("HPCAMOLQ_BRCM_B", "monochrome (4:0:0) is refused"),
    (
        "HPCVFLNL_BRCM_A",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "HPCVFL_BRCM_A",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    ("HPCVMOLQ_BRCM_B", "monochrome (4:0:0) is refused"),
    (
        "HVLCFI0_Sony_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "HVLCMFF0_Sony_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "HVLCPFF0_Sony_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "Hi422FREXT16_SONY_A",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "Hi422FREXT18_SONY_A",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "MR4_TANDBERG_C",
        "output order only: with no VUI the decoder bumps at reorder 1, not at the DPB size (C.4.5.3)",
    ),
    (
        "MR5_TANDBERG_C",
        "output order only: with no VUI the decoder bumps at reorder 1, not at the DPB size (C.4.5.3)",
    ),
    (
        "MR6_BT_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "MR7_BT_B",
        "memory management on a field picture is refused",
    ),
    (
        "MR8_BT_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "MR9_BT_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "PPCV444I4_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPCV444I5_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPCV444I6_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPCV444I7_SejongUniv_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444I4_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444I5_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444I6_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444I7_SejongUniv_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444P10_SejongUniv_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444P6_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444P7_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444P8_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "PPH444P9_Mitsubishi_A",
        "no reference shipped and FFmpeg does not decode it; not verified",
    ),
    (
        "Sharp_MP_Field_1_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "Sharp_MP_Field_2_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "Sharp_MP_Field_3_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "Sharp_MP_PAFF_1r2",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "Sharp_MP_PAFF_2r",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "alphaconformanceG",
        "alpha auxiliary pictures: 40 of the reference's 43 pictures are output",
    ),
    (
        "brcm_freh10",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "brcm_freh11",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "brcm_freh4",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "brcm_freh6",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "cabac_mot_fld0_full",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "cabac_mot_picaff0_full",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "cama1_vtc_c",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "cama2_vtc_b",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "cama3_vtc_b",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "cavlc_mot_fld0_full_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "cavlc_mot_picaff0_full_B",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "freh7_b",
        "field pictures: inter prediction from fields is not supported (field reference lists)",
    ),
    (
        "sp2_bt_b",
        "SP stream switching differs from picture 10 (not found yet)",
    ),
];

/// A stream that takes longer than this is reported as a hang.
const STREAM_LIMIT: Duration = Duration::from_secs(300);

const STREAM_EXTENSIONS: &[&str] = &["264", "26l", "jsv", "jvt", "avc", "h264", "bit", "bits"];
const SKIP_EXTENSIONS: &[&str] = &[
    "txt", "csv", "trc", "doc", "docx", "pdf", "xls", "md5", "log", "dat",
];

#[test]
#[ignore = "needs the ITU-T conformance streams in CUTLASS_H264_CONFORMANCE"]
fn itu_conformance_streams_match_their_reference_pictures() {
    let Some(root) = std::env::var_os("CUTLASS_H264_CONFORMANCE").map(PathBuf::from) else {
        println!("skip: CUTLASS_H264_CONFORMANCE is not set");
        return;
    };
    let only = std::env::var("CUTLASS_H264_CONFORMANCE_ONLY").ok();
    let mut folders: Vec<PathBuf> = std::fs::read_dir(&root)
        .expect("read the conformance folder")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter(|path| only.as_deref().is_none_or(|only| name(path).contains(only)))
        .collect();
    folders.sort();
    assert!(
        !folders.is_empty(),
        "no stream folders in {}",
        root.display()
    );

    let mut by_profile: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut surprises = Vec::new();
    for folder in &folders {
        let stream = name(folder);
        let outcome = run_with_limit(folder.clone());
        let profile = outcome.profile.clone();
        let entry = by_profile.entry(profile.clone()).or_default();
        let known = KNOWN.iter().find(|(known, _)| *known == stream);
        match (&outcome.result, known) {
            (Ok((frames, oracle)), None) => {
                entry.0 += 1;
                println!("PASS {stream} [{profile}] {frames} pictures, {oracle}");
            }
            (Ok(_), Some(_)) => {
                entry.0 += 1;
                println!("PASS {stream} [{profile}] (listed as known failure)");
                surprises.push(format!("{stream} passes but is listed in KNOWN"));
            }
            (Err(reason), Some((_, why))) => {
                entry.1 += 1;
                println!("KNOWN {stream} [{profile}] {reason} ({why})");
            }
            (Err(reason), None) => {
                entry.1 += 1;
                println!("FAIL {stream} [{profile}] {reason}");
                surprises.push(format!("{stream}: {reason}"));
            }
        }
    }
    for (profile, (passed, failed)) in &by_profile {
        println!("profile {profile}: {passed} passed, {failed} failed");
    }
    assert!(surprises.is_empty(), "{}", surprises.join("\n"));
}

struct Outcome {
    profile: String,
    /// The picture count and what they were checked against.
    result: Result<(usize, &'static str), String>,
}

fn run_with_limit(folder: PathBuf) -> Outcome {
    let (send, receive) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let outcome = std::panic::catch_unwind(|| run(&folder)).unwrap_or_else(|panic| {
            let text = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(ToString::to_string))
                .unwrap_or_default();
            Outcome {
                profile: "?".to_string(),
                result: Err(format!("panic: {text}")),
            }
        });
        let _ = send.send(outcome);
    });
    match receive.recv_timeout(STREAM_LIMIT) {
        Ok(outcome) => {
            let _ = worker.join();
            outcome
        }
        Err(_) => Outcome {
            profile: "?".to_string(),
            result: Err(format!("hang: no result in {} s", STREAM_LIMIT.as_secs())),
        },
    }
}

fn run(folder: &Path) -> Outcome {
    let (stream, references) = match files(folder) {
        Ok(found) => found,
        Err(reason) => {
            return Outcome {
                profile: "?".to_string(),
                result: Err(reason),
            };
        }
    };
    let bytes = match std::fs::read(&stream) {
        Ok(bytes) => bytes,
        Err(err) => {
            return Outcome {
                profile: "?".to_string(),
                result: Err(format!("read {}: {err}", stream.display())),
            };
        }
    };
    let units = access_units(&bytes);
    let profile = units.profile.map_or_else(
        || "?".to_string(),
        |(idc, chroma, depth)| format!("{idc} {} {depth}-bit", chroma_name(chroma)),
    );
    let result = decode(&units.units).and_then(|pictures| {
        if let Some(dump) = std::env::var_os("CUTLASS_H264_CONFORMANCE_DUMP") {
            let bytes: Vec<u8> = pictures
                .iter()
                .flat_map(|picture| planes(picture).2)
                .collect();
            let path = PathBuf::from(dump).join(format!("{}.yuv", name(folder)));
            std::fs::write(&path, bytes)
                .map_err(|err| format!("dump {}: {err}", path.display()))?;
        }
        if references.is_empty() {
            return match ffmpeg_crcs(&stream) {
                Some(Ok(crcs)) => compare_crcs(&pictures, &crcs)
                    .map(|count| (count, "FFmpeg (no reference shipped)")),
                Some(Err(reason)) => Err(format!(
                    "no reference shipped; FFmpeg failed: {reason} ({} decoded)",
                    pictures.len()
                )),
                None => Err(format!(
                    "no reference shipped and no ffmpeg ({} decoded)",
                    pictures.len()
                )),
            };
        }
        // Some folders hold two references (cropped and not, or with and
        // without the repeats picture timing asks for): one must match.
        let mut best: Option<(bool, String)> = None;
        for path in &references {
            let reference =
                std::fs::read(path).map_err(|err| format!("read {}: {err}", path.display()))?;
            match compare(&pictures, &reference) {
                Ok(count) => return Ok((count, "reference pictures")),
                Err((sized, reason)) => {
                    let reason = format!("{reason} [{}]", name(path));
                    if best.as_ref().is_none_or(|(was, _)| sized && !was) {
                        best = Some((sized, reason));
                    }
                }
            }
        }
        Err(best.map(|(_, reason)| reason).unwrap_or_default())
    });
    Outcome { profile, result }
}

/// FFmpeg's Adler-32 of each picture it decodes from `stream`, in its own
/// sample layout, which for these streams is the reference's: planar,
/// 16-bit little-endian above 8 bits, and for 4:4:4 RGB streams G, B, R,
/// the coded planes in order. `None` when `ffmpeg` cannot be run. A second
/// opinion for the streams ITU ships without reference pictures; FFmpeg's
/// own test suite checks its output on them.
fn ffmpeg_crcs(stream: &Path) -> Option<Result<Vec<(usize, u32)>, String>> {
    let output = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-threads", "1", "-i"])
        .arg(stream)
        .args(["-fps_mode", "passthrough", "-f", "framecrc", "-"])
        .output()
        .ok()?;
    if !output.status.success() {
        let text = String::from_utf8_lossy(&output.stderr);
        return Some(Err(text.lines().last().unwrap_or("").to_string()));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let crcs = text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let size = fields.get(4)?.parse().ok()?;
            let crc = u32::from_str_radix(fields.get(5)?.trim_start_matches("0x"), 16).ok()?;
            Some((size, crc))
        })
        .collect();
    Some(Ok(crcs))
}

/// Adler-32 as FFmpeg's `framecrc` computes it, started from 0.
fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (0u32, 0u32);
    for chunk in bytes.chunks(5_552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= 65_521;
        b %= 65_521;
    }
    (b << 16) | a
}

fn compare_crcs(pictures: &[VideoOutput], crcs: &[(usize, u32)]) -> Result<usize, String> {
    let mut first_bad = None;
    let mut bad = 0usize;
    for (index, (picture, &(size, crc))) in pictures.iter().zip(crcs).enumerate() {
        let (width, height, bytes, layout) = planes(picture);
        if bytes.len() != size {
            return Err(format!(
                "picture {index} is {} bytes ({width}x{height} {layout}), FFmpeg's is {size}",
                bytes.len()
            ));
        }
        if adler32(&bytes) != crc {
            bad += 1;
            first_bad.get_or_insert(index);
        }
    }
    if let Some(first) = first_bad {
        return Err(format!(
            "{bad} of {} pictures differ from FFmpeg's, first picture {first}",
            pictures.len()
        ));
    }
    if pictures.len() != crcs.len() {
        return Err(format!(
            "{} pictures decoded, FFmpeg decodes {}",
            pictures.len(),
            crcs.len()
        ));
    }
    Ok(crcs.len())
}

fn chroma_name(chroma: u32) -> &'static str {
    match chroma {
        0 => "4:0:0",
        1 => "4:2:0",
        2 => "4:2:2",
        _ => "4:4:4",
    }
}

/// The bitstream and the reference pictures in one stream's folder. The
/// bitstream is the largest file with a stream extension; the references
/// are the other files that are not traces or notes, largest first.
fn files(folder: &Path) -> Result<(PathBuf, Vec<PathBuf>), String> {
    let mut all = Vec::new();
    collect(folder, &mut all);
    let extension = |path: &Path| {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default()
    };
    let size = |path: &PathBuf| std::fs::metadata(path).map_or(0, |meta| meta.len());
    let stream = all
        .iter()
        .filter(|path| STREAM_EXTENSIONS.contains(&extension(path).as_str()))
        .max_by_key(|path| size(path))
        .cloned()
        .ok_or_else(|| "no bitstream file".to_string())?;
    let mut references: Vec<PathBuf> = all
        .iter()
        .filter(|path| **path != stream && !name(path).starts_with('.'))
        .filter(|path| {
            let ext = extension(path);
            !STREAM_EXTENSIONS.contains(&ext.as_str()) && !SKIP_EXTENSIONS.contains(&ext.as_str())
        })
        .filter(|path| !name(path).to_ascii_lowercase().contains("trace"))
        .cloned()
        .collect();
    references.sort_by_key(|path| std::cmp::Reverse(size(path)));
    Ok((stream, references))
}

fn collect(folder: &Path, into: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, into);
        } else {
            into.push(path);
        }
    }
}

fn name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn decode(units: &[Vec<u8>]) -> Result<Vec<VideoOutput>, String> {
    let mut params = CodecParams::video(CodecId::H264, 16, 16);
    params.nal_length_size = 0;
    let mut decoder = H264Decoder::open(&params).map_err(|err| format!("open: {err}"))?;
    let mut pictures = Vec::new();
    for (index, unit) in units.iter().enumerate() {
        let pts = i64::try_from(index).map_err(|_| "too many units".to_string())?;
        let packet = Packet::video(unit.clone(), pts, 1, 25, index == 0);
        let produced = decoder
            .push(&packet)
            .map_err(|err| format!("access unit {index}: {err}"))?;
        pictures.extend(produced);
    }
    pictures.extend(decoder.drain().map_err(|err| format!("drain: {err}"))?);
    Ok(pictures)
}

/// One picture's planes as the reference writes them: 8-bit samples as
/// bytes, deeper samples as 16-bit little-endian words.
fn planes(picture: &VideoOutput) -> (u32, u32, Vec<u8>, &'static str) {
    fn wide(planes: [&[u16]; 3]) -> Vec<u8> {
        planes
            .iter()
            .flat_map(|plane| plane.iter().flat_map(|sample| sample.to_le_bytes()))
            .collect()
    }
    fn narrow(planes: [&[u8]; 3]) -> Vec<u8> {
        planes.concat()
    }
    if let Some(p) = &picture.yuv444_high {
        return (
            p.width(),
            p.height(),
            wide([p.y(), p.u(), p.v()]),
            "4:4:4 high",
        );
    }
    if let Some(p) = &picture.yuv444 {
        return (
            p.width(),
            p.height(),
            narrow([p.y(), p.u(), p.v()]),
            "4:4:4",
        );
    }
    if let Some(p) = &picture.yuv422_high {
        return (
            p.width(),
            p.height(),
            wide([p.y(), p.u(), p.v()]),
            "4:2:2 high",
        );
    }
    if let Some(p) = &picture.yuv422 {
        return (
            p.width(),
            p.height(),
            narrow([p.y(), p.u(), p.v()]),
            "4:2:2",
        );
    }
    if let Some(p) = &picture.yuv420_high {
        return (
            p.width(),
            p.height(),
            wide([p.y(), p.u(), p.v()]),
            "4:2:0 high",
        );
    }
    if let Some(p) = &picture.yuv420p10 {
        return (
            p.width(),
            p.height(),
            wide([p.y(), p.u(), p.v()]),
            "4:2:0 10-bit",
        );
    }
    let p = &picture.picture;
    (
        p.width(),
        p.height(),
        narrow([p.y(), p.u(), p.v()]),
        "4:2:0",
    )
}

fn compare(pictures: &[VideoOutput], reference: &[u8]) -> Result<usize, (bool, String)> {
    let Some(first) = pictures.first() else {
        return Err((false, "no pictures decoded".to_string()));
    };
    let (width, height, bytes, layout) = planes(first);
    let frame = bytes.len();
    if frame == 0 || !reference.len().is_multiple_of(frame) {
        return Err((
            false,
            format!(
                "reference is {} bytes, not a whole number of {width}x{height} {layout} pictures ({frame} bytes)",
                reference.len()
            ),
        ));
    }
    let expected = reference.len() / frame;
    let mut first_bad = None;
    let mut bad = 0usize;
    for (index, picture) in pictures.iter().enumerate() {
        let (w, h, bytes, _) = planes(picture);
        if (w, h) != (width, height) {
            return Err((
                false,
                format!("picture {index} is {w}x{h}, the first is {width}x{height}"),
            ));
        }
        let Some(want) = reference.get(index * frame..(index + 1) * frame) else {
            break;
        };
        if let Some(at) = bytes.iter().zip(want).position(|(a, b)| a != b) {
            bad += 1;
            if first_bad.is_none() {
                first_bad = Some(locate(index, at, width, height, layout));
            }
        }
    }
    if let Some(first) = first_bad {
        return Err((
            true,
            format!(
                "{bad} of {} pictures differ, first at {first} ({width}x{height} {layout})",
                pictures.len()
            ),
        ));
    }
    if pictures.len() != expected {
        return Err((
            true,
            format!(
                "{} pictures decoded, the reference has {expected} ({width}x{height} {layout})",
                pictures.len()
            ),
        ));
    }
    Ok(expected)
}

fn locate(index: usize, at: usize, width: u32, height: u32, layout: &str) -> String {
    let wide = layout.contains("high") || layout.contains("10-bit");
    let sample = if wide { at / 2 } else { at };
    let (width, height) = (width as usize, height as usize);
    let chroma_width = if layout.starts_with("4:4:4") {
        width
    } else {
        width / 2
    };
    let chroma_height = if layout.starts_with("4:2:0") {
        height / 2
    } else {
        height
    };
    let luma = width * height;
    let chroma = chroma_width * chroma_height;
    let (plane, offset, plane_width) = if sample < luma {
        ("Y", sample, width)
    } else if sample < luma + chroma {
        ("U", sample - luma, chroma_width)
    } else {
        ("V", sample - luma - chroma, chroma_width)
    };
    let plane_width = plane_width.max(1);
    format!(
        "picture {index} {plane} ({}, {})",
        offset % plane_width,
        offset / plane_width
    )
}

struct Units {
    units: Vec<Vec<u8>>,
    /// `profile_idc`, `chroma_format_idc` and luma depth of the first SPS.
    profile: Option<(u32, u32, u32)>,
}

#[derive(Clone, Copy, Default)]
struct Sps {
    separate_planes: bool,
    log2_max_frame_num: u32,
    poc_type: u32,
    log2_max_poc_lsb: u32,
    delta_pic_order_always_zero: bool,
    frame_mbs_only: bool,
}

#[derive(Clone, Copy, Default)]
struct Pps {
    sps: u32,
    bottom_field_pic_order_in_frame_present: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SliceKey {
    frame_num: u32,
    pps: u32,
    field: bool,
    bottom: bool,
    reference: bool,
    idr: bool,
    idr_pic_id: u32,
    poc_lsb: u32,
    delta_bottom: i64,
    delta: [i64; 2],
}

/// Splits an Annex B stream into access units by the rules of H.264
/// 7.4.1.2.3 and 7.4.1.2.4: a unit ends before an access unit delimiter,
/// SPS, PPS, SEI or NAL type 14 to 18 that follows a slice, and before a
/// slice whose header differs from the previous picture's in one of the
/// fields 7.4.1.2.4 lists. Written for this test, independent of the
/// decoder's own parser.
fn access_units(data: &[u8]) -> Units {
    let nals = split_nals(data);
    let mut sps: BTreeMap<u32, Sps> = BTreeMap::new();
    let mut pps: BTreeMap<u32, Pps> = BTreeMap::new();
    let mut profile = None;
    let mut units: Vec<(Vec<u8>, Option<SliceKey>)> = Vec::new();
    let mut begin = 0usize;
    let mut first: Option<SliceKey> = None;
    let mut last: Option<SliceKey> = None;
    let mut saw_slice = false;
    for &(start, body_start, end) in &nals {
        let body = &data[body_start..end];
        let Some(&header) = body.first() else {
            continue;
        };
        let kind = header & 31;
        let rbsp = unescape(&body[1..]);
        let mut boundary = false;
        let mut this_slice = None;
        match kind {
            7 => {
                if let Some((id, parsed, prof)) = parse_sps(&rbsp) {
                    sps.insert(id, parsed);
                    profile.get_or_insert(prof);
                }
                boundary = saw_slice;
            }
            8 => {
                if let Some((id, parsed)) = parse_pps(&rbsp) {
                    pps.insert(id, parsed);
                }
                boundary = saw_slice;
            }
            1 | 2 | 5 => {
                let key = slice_key(&rbsp, header, &sps, &pps);
                if let (Some(key), Some(previous)) = (key, last) {
                    boundary = saw_slice && key != previous;
                }
                if key.is_some() {
                    last = key;
                }
                this_slice = key;
                saw_slice = true;
            }
            6 | 9 | 14..=18 => boundary = saw_slice,
            _ => {}
        }
        if boundary {
            let slice = matches!(kind, 1 | 2 | 5);
            units.push((data[begin..start].to_vec(), first.take()));
            begin = start;
            saw_slice = slice;
        }
        if first.is_none() {
            first = this_slice;
        }
    }
    if begin < data.len() {
        units.push((data[begin..].to_vec(), first));
    }
    Units {
        units: pair_fields(units),
        profile,
    }
}

/// Joins the two fields of a complementary field pair into one unit, as
/// the decoder takes them (one push is one frame or one field pair, as one
/// MP4 sample is): the second field follows the first, has the other
/// parity and the same `frame_num`, is a reference exactly when the first
/// is, and is not an IDR picture.
fn pair_fields(units: Vec<(Vec<u8>, Option<SliceKey>)>) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(units.len());
    let mut open: Option<SliceKey> = None;
    for (bytes, key) in units {
        let pairs = match (open, key) {
            (Some(first), Some(second)) => {
                second.field
                    && second.bottom != first.bottom
                    && second.frame_num == first.frame_num
                    && second.reference == first.reference
                    && !second.idr
            }
            _ => false,
        };
        if pairs && let Some(last) = out.last_mut() {
            last.extend_from_slice(&bytes);
            open = None;
            continue;
        }
        open = key.filter(|key| key.field);
        out.push(bytes);
    }
    out
}

/// `(start code offset, NAL body offset, end)` for each NAL unit.
fn split_nals(data: &[u8]) -> Vec<(usize, usize, usize)> {
    let mut starts = Vec::new();
    let mut index = 0usize;
    while index + 3 <= data.len() {
        if data[index] == 0 && data[index + 1] == 0 && data[index + 2] == 1 {
            let start = if index > 0 && data[index - 1] == 0 {
                index - 1
            } else {
                index
            };
            starts.push((start, index + 3));
            index += 3;
        } else {
            index += 1;
        }
    }
    let mut nals = Vec::with_capacity(starts.len());
    for (position, &(start, body)) in starts.iter().enumerate() {
        let mut end = starts.get(position + 1).map_or(data.len(), |next| next.0);
        while end > body && data[end - 1] == 0 {
            end -= 1;
        }
        nals.push((start, body, end));
    }
    nals
}

fn unescape(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut zeros = 0;
    for &byte in bytes {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
    out
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.at / 8)?;
        let bit = (byte >> (7 - self.at % 8)) & 1;
        self.at += 1;
        Some(u32::from(bit))
    }

    fn bits(&mut self, count: u32) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | self.bit()?;
        }
        Some(value)
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0u32;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        let rest = self.bits(zeros)?;
        Some(((1u64 << zeros) - 1 + u64::from(rest)) as u32)
    }

    fn se(&mut self) -> Option<i64> {
        let code = i64::from(self.ue()?);
        Some(if code % 2 == 1 {
            (code + 1) / 2
        } else {
            -(code / 2)
        })
    }
}

fn parse_sps(rbsp: &[u8]) -> Option<(u32, Sps, (u32, u32, u32))> {
    let mut bits = Bits { data: rbsp, at: 0 };
    let profile_idc = bits.bits(8)?;
    bits.bits(16)?;
    let id = bits.ue()?;
    let mut sps = Sps::default();
    let mut chroma = 1;
    let mut depth = 8;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        chroma = bits.ue()?;
        if chroma == 3 {
            sps.separate_planes = bits.bit()? == 1;
        }
        depth = bits.ue()? + 8;
        bits.ue()?;
        bits.bit()?;
        if bits.bit()? == 1 {
            let lists = if chroma == 3 { 12 } else { 8 };
            for list in 0..lists {
                if bits.bit()? == 1 {
                    let size = if list < 6 { 16 } else { 64 };
                    let (mut last, mut next) = (8i64, 8i64);
                    for _ in 0..size {
                        if next != 0 {
                            next = (last + bits.se()? + 256) % 256;
                        }
                        if next != 0 {
                            last = next;
                        }
                    }
                }
            }
        }
    }
    sps.log2_max_frame_num = bits.ue()? + 4;
    sps.poc_type = bits.ue()?;
    match sps.poc_type {
        0 => sps.log2_max_poc_lsb = bits.ue()? + 4,
        1 => {
            sps.delta_pic_order_always_zero = bits.bit()? == 1;
            bits.se()?;
            bits.se()?;
            let cycle = bits.ue()?;
            for _ in 0..cycle.min(256) {
                bits.se()?;
            }
        }
        _ => {}
    }
    bits.ue()?;
    bits.bit()?;
    bits.ue()?;
    bits.ue()?;
    sps.frame_mbs_only = bits.bit()? == 1;
    Some((id, sps, (profile_idc, chroma, depth)))
}

fn parse_pps(rbsp: &[u8]) -> Option<(u32, Pps)> {
    let mut bits = Bits { data: rbsp, at: 0 };
    let id = bits.ue()?;
    let sps = bits.ue()?;
    bits.bit()?;
    let present = bits.bit()? == 1;
    Some((
        id,
        Pps {
            sps,
            bottom_field_pic_order_in_frame_present: present,
        },
    ))
}

fn slice_key(
    rbsp: &[u8],
    header: u8,
    sps: &BTreeMap<u32, Sps>,
    pps: &BTreeMap<u32, Pps>,
) -> Option<SliceKey> {
    let mut bits = Bits { data: rbsp, at: 0 };
    bits.ue()?;
    bits.ue()?;
    let pps_id = bits.ue()?;
    let picture = pps.get(&pps_id)?;
    let seq = sps.get(&picture.sps)?;
    if seq.separate_planes {
        bits.bits(2)?;
    }
    let idr = header & 31 == 5;
    let mut key = SliceKey {
        frame_num: bits.bits(seq.log2_max_frame_num)?,
        pps: pps_id,
        field: false,
        bottom: false,
        reference: header & 0x60 != 0,
        idr,
        idr_pic_id: 0,
        poc_lsb: 0,
        delta_bottom: 0,
        delta: [0; 2],
    };
    if !seq.frame_mbs_only {
        key.field = bits.bit()? == 1;
        if key.field {
            key.bottom = bits.bit()? == 1;
        }
    }
    if idr {
        key.idr_pic_id = bits.ue()?;
    }
    if seq.poc_type == 0 {
        key.poc_lsb = bits.bits(seq.log2_max_poc_lsb)?;
        if picture.bottom_field_pic_order_in_frame_present && !key.field {
            key.delta_bottom = bits.se()?;
        }
    }
    if seq.poc_type == 1 && !seq.delta_pic_order_always_zero {
        key.delta[0] = bits.se()?;
        if picture.bottom_field_pic_order_in_frame_present && !key.field {
            key.delta[1] = bits.se()?;
        }
    }
    Some(key)
}

#[test]
fn the_splitter_finds_pictures_by_their_slice_headers() {
    // SPS: Baseline, id 0, log2_max_frame_num 4, poc type 2, one ref,
    // 1x1 macroblocks, frame_mbs_only. PPS: id 0 on SPS 0.
    let sps = [0x67, 66, 0, 10, 0b1101_1010, 0b0111_1000];
    let pps = [0x68, 0b1100_0000];
    // Two slices of an IDR picture (frame_num 0, idr_pic_id 0), then a P
    // slice of frame_num 1: first_mb ue, slice_type ue, pps ue, frame_num
    // u(4), idr_pic_id ue.
    let idr_a = [0x65, 0b1011_1000, 0b0100_0000];
    let idr_b = [0x65, 0b0100_1110, 0b0001_0000];
    let next = [0x41, 0b1110_0010];
    let mut stream = Vec::new();
    for nal in [&sps[..], &pps, &idr_a, &idr_b, &next] {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(nal);
    }
    let units = access_units(&stream);
    assert_eq!(units.units.len(), 2);
    assert_eq!(units.profile, Some((66, 1, 8)));
}
