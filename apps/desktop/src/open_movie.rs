//! One real movie and one real still, opened with the codecs the desktop registers.
//!
//! The folder is `../local-files` from the checkout. CI does not have it,
//! so the test returns when that folder or a small movie is missing.

use std::path::{Path, PathBuf};
use std::process::Command;

use cutlass_codec::ContainerId;
use cutlass_codec::access::{
    ColorPrimaries, ColorRange, MatrixCoefficients, PixelFormat, Transfer, Yuv420p,
};
use cutlass_color::{Input, Matrix, Outcome, Picture as ColorPicture, Request};
use cutlass_engine::DecodedFrame;
use cutlass_eval::{OpenClips, ReaderFactory, Snapshot, frame};
use cutlass_model::{
    Crop, Draft, MaterialCanvas, MaterialColorConfig, MaterialDraft, MaterialVideo, Micros,
    Segment, TimeRange, TrackAttribute,
};
use cutlass_renderer_software::SoftwareDevice;

#[test]
fn a_real_movie_can_be_scanned_for_scene_changes() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    if !root.is_dir() {
        eprintln!("skipped: ../local-files is missing");
        return;
    }
    let movies = movies(&root);
    if movies.is_empty() {
        eprintln!("skipped: ../local-files has no small movie");
        return;
    }
    let readers = crate::readers::installed_readers();
    let cuts = cutlass_eval::scene_cuts(
        &readers,
        &movies[0],
        &TimeRange::new(0, 2_000_000),
        &mut |_| true,
    )
    .unwrap_or_else(|error| panic!("{error:?}"));
    for cut in cuts {
        assert!(cut.0 > 0 && cut.0 < 2_000_000);
    }
}

#[test]
fn a_real_movie_carries_a_sound_stream() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    if !root.is_dir() {
        eprintln!("skipped: ../local-files is missing");
        return;
    }
    let movies = movies(&root);
    if movies.is_empty() {
        eprintln!("skipped: ../local-files has no small movie");
        return;
    }
    let readers = crate::readers::installed_readers();
    let heard = readers
        .carries_sound(&movies[0])
        .unwrap_or_else(|error| panic!("{error:?}"));
    assert!(heard);
}

#[test]
fn a_real_movie_returns_a_software_picture_and_audio() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    if !root.is_dir() {
        eprintln!("skipped: ../local-files is missing");
        return;
    }
    let movies = movies(&root);
    if movies.is_empty() {
        eprintln!("skipped: ../local-files has no small movie");
        return;
    }
    let mut failures = Vec::new();
    for path in &movies {
        match open_one(path) {
            Ok(()) => return,
            Err(error) => failures.push(format!("{}: {error}", path.display())),
        }
    }
    panic!("{}", failures.join("\n"));
}

#[test]
fn a_real_movie_is_the_evaluated_frame() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    if !root.is_dir() {
        eprintln!("skipped: ../local-files is missing");
        return;
    }
    let movies = movies(&root);
    if movies.is_empty() {
        eprintln!("skipped: ../local-files has no small movie");
        return;
    }
    let mut failures = Vec::new();
    for path in &movies {
        match evaluated_frame(path) {
            Ok(()) => return,
            Err(error) => failures.push(format!("{}: {error}", path.display())),
        }
    }
    panic!("{}", failures.join("\n"));
}

fn open_one(path: &Path) -> Result<(), String> {
    let readers = crate::readers::installed_readers();
    let mut media = readers
        .open(path)
        .map_err(|error| format!("open {error}"))?;
    let info = media.info().clone();
    if info.family != ContainerId::Isobmff {
        return Err(format!("family {:?}", info.family));
    }
    let Some(video) = info
        .streams
        .iter()
        .find(|stream| stream.codec == "H264" && stream.width.is_some())
    else {
        return Err("no h264 picture stream".to_owned());
    };
    let width = video.width.unwrap_or(0);
    let height = video.height.unwrap_or(0);
    let held = media
        .decode_at(Micros(0), &TimeRange::new(0, 1_000_000))
        .map_err(|error| format!("decode {error}"))?;
    let DecodedFrame::Coded {
        width: got_width,
        height: got_height,
        pixel,
        bytes,
        ..
    } = held
        .frame
        .on_cpu()
        .map_err(|error| format!("copy out {error}"))?
        .into_owned()
    else {
        return Err("picture came from the platform decoder".to_owned());
    };
    if got_width != width || got_height != height || pixel != PixelFormat::Yuv420p {
        return Err(format!(
            "picture {got_width}x{got_height} {pixel:?}, stream {width}x{height}"
        ));
    }
    let packed = width
        .saturating_mul(height)
        .saturating_mul(3)
        .saturating_div(2);
    if bytes.len() != usize::try_from(packed).unwrap_or(usize::MAX) {
        return Err(format!(
            "packed length {} for {width}x{height}",
            bytes.len()
        ));
    }
    if let Some(ffmpeg) = ffmpeg() {
        let expected = first_yuv(&ffmpeg, path)?;
        same_picture(&bytes, &expected)?;
    } else {
        eprintln!("skipped: ffmpeg is not installed, so the picture was not compared");
    }

    let Some(audio) = info
        .streams
        .iter()
        .find(|stream| stream.sample_rate.is_some())
    else {
        return Ok(());
    };
    let mut again = readers
        .open(path)
        .map_err(|error| format!("audio open {error}"))?;
    let ready = again
        .pull_audio()
        .map_err(|error| format!("audio {error}"))?
        .ok_or_else(|| "audio stream produced no buffer".to_owned())?;
    if ready.pcm.samples == 0 {
        return Err("audio buffer is empty".to_owned());
    }
    if ready.pcm.rate != audio.sample_rate.unwrap_or(0) {
        return Err(format!(
            "audio rate {} stream {:?}",
            ready.pcm.rate, audio.sample_rate
        ));
    }
    let channels = usize::from(audio.channels.unwrap_or(0));
    if channels > 0 && ready.pcm.layout.len() != channels {
        return Err(format!(
            "audio channels {} stream {channels}",
            ready.pcm.layout.len()
        ));
    }
    Ok(())
}

fn movies(root: &Path) -> Vec<PathBuf> {
    let preferred = root.join("IMG_8146.MP4");
    if preferred.is_file() {
        return vec![preferred];
    }
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(extension.as_str(), "mp4" | "mov" | "m4v") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.len() == 0 || meta.len() > 2_000_000 {
            continue;
        }
        found.push((meta.len(), path));
    }
    found.sort_by_key(|(len, _)| *len);
    found.into_iter().map(|(_, path)| path).collect()
}

fn ffmpeg() -> Option<String> {
    [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "ffmpeg",
    ]
    .into_iter()
    .find(|path| Command::new(path).arg("-version").output().is_ok())
    .map(str::to_string)
}

fn first_yuv(ffmpeg: &str, path: &Path) -> Result<Vec<u8>, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "cutlass-desktop-movie-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
    let yuv = dir.join("frame.yuv");
    let output = Command::new(ffmpeg)
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-noautorotate",
            "-i",
        ])
        .arg(path)
        .args([
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&yuv)
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!(
            "ffmpeg {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let bytes = std::fs::read(&yuv).map_err(|error| error.to_string());
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

fn same_picture(got: &[u8], expected: &[u8]) -> Result<(), String> {
    if got.len() != expected.len() {
        return Err(format!(
            "picture is {} bytes and ffmpeg is {}",
            got.len(),
            expected.len()
        ));
    }
    if let Some(index) = got
        .iter()
        .zip(expected)
        .position(|(left, right)| left != right)
    {
        return Err(format!(
            "picture differs from ffmpeg at byte {index}: {} vs {}",
            got[index], expected[index]
        ));
    }
    Ok(())
}

#[test]
fn a_real_still_is_the_evaluated_frame() {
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
    evaluated_still(&path).unwrap_or_else(|error| panic!("{error}"));
}

#[test]
fn a_nested_still_matches_the_still() {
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
    nested_still(&path).unwrap_or_else(|error| panic!("{error}"));
}

fn nested_still(path: &Path) -> Result<(), String> {
    let readers = crate::readers::installed_readers();
    let media = readers
        .open(path)
        .map_err(|error| format!("open {error}"))?;
    let Some(stream) = media
        .info()
        .streams
        .iter()
        .find(|stream| stream.codec == "Png" && stream.width.is_some())
    else {
        return Err("no png picture stream".to_owned());
    };
    let width = stream.width.ok_or("width")?;
    let height = stream.height.ok_or("height")?;
    let direct = movie_draft(path, width, height, false)?;
    let mut child = direct.clone();
    child.id = "child".into();
    let mut parent = Draft::empty("parent");
    parent.canvas_config.width = child.canvas_config.width;
    parent.canvas_config.height = child.canvas_config.height;
    let span = TimeRange::new(0, 1_000_000);
    parent.materials.drafts.push(MaterialDraft {
        id: "nest".into(),
        draft: Some(Box::new(child)),
        ..MaterialDraft::default()
    });
    let mut segment = Segment::new("compound", "nest", span.clone());
    segment.source_range = Some(span);
    parent.tracks[0].segments.push(segment);

    let expected = render(&readers, &direct, Micros(0))?;
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let first = frame(
        &Snapshot::new(&parent),
        Micros(0),
        &mut device,
        &readers,
        &mut clips,
        0,
    )
    .map_err(|error| error.to_string())?;
    let second = frame(
        &Snapshot::new(&parent),
        Micros(0),
        &mut device,
        &readers,
        &mut clips,
        0,
    )
    .map_err(|error| error.to_string())?;
    if first.rgba != second.rgba {
        return Err("the second nested frame changed".to_owned());
    }
    same_picture(&first.rgba, &expected)?;
    if render(&readers, &parent, Micros(2_000_000))?
        .iter()
        .any(|byte| *byte != 0)
    {
        return Err("a time outside the compound drew pixels".to_owned());
    }
    Ok(())
}

fn evaluated_still(path: &Path) -> Result<(), String> {
    let readers = crate::readers::installed_readers();
    let media = readers
        .open(path)
        .map_err(|error| format!("open {error}"))?;
    let Some(stream) = media
        .info()
        .streams
        .iter()
        .find(|stream| stream.codec == "Png" && stream.width.is_some())
    else {
        return Err("no png picture stream".to_owned());
    };
    let width = stream.width.ok_or("width")?;
    let height = stream.height.ok_or("height")?;
    let Some(ffmpeg) = ffmpeg() else {
        return Err("ffmpeg is missing".to_owned());
    };
    let expected = ffmpeg_rgba(&ffmpeg, path)?;
    let draft = movie_draft(path, width, height, true)?;
    same_picture(&render(&readers, &draft, Micros(0))?, &expected)?;

    // Twice the picture and a little taller: the fit doubles the picture and
    // leaves [`BAR`] clear rows above and below.
    let mut wide = movie_draft(path, width, height, false)?;
    let canvas_w = width.checked_mul(2).ok_or("canvas width")?;
    let canvas_h = height
        .checked_mul(2)
        .and_then(|rows| rows.checked_add(2 * BAR))
        .ok_or("canvas height")?;
    wide.canvas_config.width = i32::try_from(canvas_w).map_err(|_| "canvas width")?;
    wide.canvas_config.height = i32::try_from(canvas_h).map_err(|_| "canvas height")?;
    doubled(
        &render(&readers, &wide, Micros(0))?,
        canvas_w,
        canvas_h,
        &expected,
        width,
        height,
    )?;

    let mut hidden = draft.clone();
    hidden.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
    if render(&readers, &hidden, Micros(0))?
        .iter()
        .any(|byte| *byte != 0)
    {
        return Err("hidden track drew pixels".to_owned());
    }
    if render(&readers, &draft, Micros(2_000_000))?
        .iter()
        .any(|byte| *byte != 0)
    {
        return Err("a time outside the still drew pixels".to_owned());
    }
    Ok(())
}

fn ffmpeg_rgba(ffmpeg: &str, path: &Path) -> Result<Vec<u8>, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "cutlass-desktop-still-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
    let raw = dir.join("frame.rgba");
    let output = Command::new(ffmpeg)
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba"])
        .arg(&raw)
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!(
            "ffmpeg rgba failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let bytes = std::fs::read(&raw).map_err(|error| error.to_string());
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

fn evaluated_frame(path: &Path) -> Result<(), String> {
    let readers = crate::readers::installed_readers();
    let mut media = readers
        .open(path)
        .map_err(|error| format!("open {error}"))?;
    let info = media.info().clone();
    let Some(video) = info
        .streams
        .iter()
        .find(|stream| stream.codec == "H264" && stream.width.is_some())
    else {
        return Err("no h264 picture stream".to_owned());
    };
    let held = media
        .decode_at(Micros(0), &TimeRange::new(0, 1_000_000))
        .map_err(|error| format!("decode {error}"))?;
    let DecodedFrame::Coded {
        width,
        height,
        pixel,
        primaries,
        transfer,
        ..
    } = held
        .frame
        .on_cpu()
        .map_err(|error| format!("copy out {error}"))?
        .into_owned()
    else {
        return Err("picture came from the platform decoder".to_owned());
    };
    if width == 0 || height == 0 || pixel != PixelFormat::Yuv420p {
        return Err(format!("picture {width}x{height} {pixel:?}"));
    }
    if primaries != ColorPrimaries::Bt709 || transfer != Transfer::Bt709 {
        return Err(format!("color {primaries:?} {transfer:?}"));
    }
    if video.width != Some(width) || video.height != Some(height) {
        return Err(format!(
            "stream {:?}x{:?} picture {width}x{height}",
            video.width, video.height
        ));
    }
    let Some(ffmpeg) = ffmpeg() else {
        return Err("ffmpeg is missing".to_owned());
    };
    let yuv = first_yuv(&ffmpeg, path)?;
    let expected = rgba_from_yuv(&yuv, width, height, primaries, transfer)?;
    let draft = movie_draft(path, width, height, true)?;
    same_picture(&render(&readers, &draft, Micros(0))?, &expected)?;

    // Twice the picture and a little taller: the fit doubles the picture and
    // leaves [`BAR`] clear rows above and below.
    let mut wide = movie_draft(path, width, height, false)?;
    let canvas_w = width.checked_mul(2).ok_or("canvas width")?;
    let canvas_h = height
        .checked_mul(2)
        .and_then(|rows| rows.checked_add(2 * BAR))
        .ok_or("canvas height")?;
    wide.canvas_config.width = i32::try_from(canvas_w).map_err(|_| "canvas width")?;
    wide.canvas_config.height = i32::try_from(canvas_h).map_err(|_| "canvas height")?;
    doubled(
        &render(&readers, &wide, Micros(0))?,
        canvas_w,
        canvas_h,
        &expected,
        width,
        height,
    )?;

    let mut hidden = draft.clone();
    hidden.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
    if render(&readers, &hidden, Micros(0))?
        .iter()
        .any(|byte| *byte != 0)
    {
        return Err("hidden track drew pixels".to_owned());
    }
    if render(&readers, &draft, Micros(2_000_000))?
        .iter()
        .any(|byte| *byte != 0)
    {
        return Err("a time outside the movie drew pixels".to_owned());
    }
    Ok(())
}

pub(crate) fn movie_draft(
    path: &Path,
    width: u32,
    height: u32,
    under: bool,
) -> Result<Draft, String> {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = i32::try_from(width).map_err(|_| "width")?;
    draft.canvas_config.height = i32::try_from(height).map_err(|_| "height")?;
    let span = TimeRange::new(0, 1_000_000);
    if under {
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "under".into(),
            is_color_clip: true,
            solid_color: "0xFFFF00FF".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("under", "under", span.clone()));
    }
    let mut video = MaterialVideo::new("movie");
    video.path = path.display().to_string();
    video.width = draft.canvas_config.width;
    video.height = draft.canvas_config.height;
    video.duration = Micros(1_000_000);
    draft.materials.videos.push(video);
    let mut segment = Segment::new("movie", "movie", span.clone());
    segment.source_range = Some(span);
    segment.render_index = 1;
    draft.tracks[0].segments.push(segment);
    Ok(draft)
}

fn render(readers: &ReaderFactory, draft: &Draft, time: Micros) -> Result<Vec<u8>, String> {
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let picture = frame(
        &Snapshot::new(draft),
        time,
        &mut device,
        readers,
        &mut clips,
        0,
    )
    .map_err(|error| error.to_string())?;
    let width = u32::try_from(draft.canvas_config.width).map_err(|_| "width")?;
    let height = u32::try_from(draft.canvas_config.height).map_err(|_| "height")?;
    if picture.extent.width != width || picture.extent.height != height {
        return Err(format!(
            "frame {}x{} canvas {width}x{height}",
            picture.extent.width, picture.extent.height
        ));
    }
    Ok(picture.rgba)
}

/// Clear rows above and below a doubled picture: more than the pixel or two
/// by which a picture that all but fills the canvas is stretched to fill it.
const BAR: u32 = 8;

/// `canvas` holds `picture` scaled up twice, centered between [`BAR`] clear
/// rows at the top and as many at the bottom. A picture drawn that much larger is
/// read through a cubic B-spline: each output pixel center sits a quarter
/// pixel from a source center, and weighs the four source pixels around it,
/// the edge pixel repeated.
fn doubled(
    canvas: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    picture: &[u8],
    pic_w: u32,
    pic_h: u32,
) -> Result<(), String> {
    let (canvas_w, canvas_h) = (canvas_w as usize, canvas_h as usize);
    let (pic_w, pic_h, bar) = (pic_w as usize, pic_h as usize, BAR as usize);
    if canvas_w != pic_w * 2 || canvas_h != pic_h * 2 + 2 * bar {
        return Err(format!("canvas {canvas_w}x{canvas_h} for {pic_w}x{pic_h}"));
    }
    if canvas.len() != canvas_w * canvas_h * 4 || picture.len() != pic_w * pic_h * 4 {
        return Err(format!("canvas is {} bytes", canvas.len()));
    }
    let stride = canvas_w * 4;
    let last = (canvas_h - bar) * stride;
    if canvas[..bar * stride]
        .iter()
        .chain(&canvas[last..])
        .any(|byte| *byte != 0)
    {
        return Err(format!("corner {:?}", &canvas[..4]));
    }
    // The four source pixels an output pixel weighs, and their weights.
    let taps = |out: usize, len: usize| {
        let center = (out as f64 + 0.5) / 2.0 - 0.5;
        let first = center.floor();
        let f = center - first;
        let (f2, f3) = (f * f, f * f * f);
        let weights = [
            (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0,
            (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0,
            (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0,
            f3 / 6.0,
        ];
        let last = (len - 1) as f64;
        let index = |k: f64| (first + k).clamp(0.0, last) as usize;
        ([index(-1.0), index(0.0), index(1.0), index(2.0)], weights)
    };
    for y in 0..pic_h * 2 {
        let (rows, row_weights) = taps(y, pic_h);
        for x in 0..canvas_w {
            let (columns, column_weights) = taps(x, pic_w);
            for channel in 0..4 {
                let mut sum = 0.0;
                for (row, row_weight) in rows.iter().zip(row_weights) {
                    for (column, column_weight) in columns.iter().zip(column_weights) {
                        let value = f64::from(picture[(row * pic_w + column) * 4 + channel]);
                        sum += value * row_weight * column_weight;
                    }
                }
                let expected = sum.round();
                let got = f64::from(canvas[(y + bar) * stride + x * 4 + channel]);
                if (got - expected).abs() > 1.0 {
                    return Err(format!(
                        "doubled pixel {x},{y} channel {channel}: {got} vs {expected}"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn rgba_from_yuv(
    bytes: &[u8],
    width: u32,
    height: u32,
    primaries: ColorPrimaries,
    transfer: Transfer,
) -> Result<Vec<u8>, String> {
    let yuv = split_yuv(width, height, bytes).ok_or("yuv layout")?;
    let matrix =
        Matrix::from_coefficients(MatrixCoefficients::Bt709).map_err(|error| error.to_string())?;
    let picture = ColorPicture::from_yuv420p(
        &yuv,
        ColorRange::Limited,
        matrix,
        primaries,
        cutlass_color::curve_from_codec(transfer),
    );
    match cutlass_color::convert(Input::Cpu(picture), &Request::draft(0)) {
        Ok(Outcome::Working(working)) => Ok(working.rgba),
        Ok(Outcome::Platform { .. }) => Err("color stayed on the platform".to_owned()),
        Err(error) => Err(error.to_string()),
    }
}

fn split_yuv(width: u32, height: u32, bytes: &[u8]) -> Option<Yuv420p> {
    let y_len = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?;
    let chroma_width = usize::try_from(width / 2).ok()?;
    let chroma_height = usize::try_from(height / 2).ok()?;
    let chroma_len = chroma_width.checked_mul(chroma_height)?;
    let u_end = y_len.checked_add(chroma_len)?;
    let v_end = u_end.checked_add(chroma_len)?;
    if bytes.len() != v_end {
        return None;
    }
    Yuv420p::try_new(
        width,
        height,
        bytes[..y_len].to_vec(),
        bytes[y_len..u_end].to_vec(),
        bytes[u_end..v_end].to_vec(),
    )
    .ok()
}

/// One parity case: a name and an edit to the movie draft.
type Edit = fn(&mut Draft);

/// A layer, or one nested in it, cuts by a picture of its own.
fn cut_on_gpu(source: &cutlass_eval::GpuSource) -> bool {
    match source {
        cutlass_eval::GpuSource::Select(_) => true,
        cutlass_eval::GpuSource::Nested(child) => {
            child.layers.iter().any(|inner| cut_on_gpu(&inner.source))
        }
        _ => false,
    }
}

/// A layer, or a compound's child layer, is a decoded picture the GPU converts.
fn decodes_on_gpu(frame: &cutlass_eval::FrameLayers) -> bool {
    frame.layers.iter().any(|layer| match &layer.source {
        cutlass_eval::GpuSource::Yuv { .. } => true,
        cutlass_eval::GpuSource::Nested(child)
        | cutlass_eval::GpuSource::Blend { layers: child, .. }
        | cutlass_eval::GpuSource::Erase(child)
        | cutlass_eval::GpuSource::Matte { layers: child, .. } => decodes_on_gpu(child),
        cutlass_eval::GpuSource::BodyEffect { subject, .. } => decodes_on_gpu(subject),
        cutlass_eval::GpuSource::Transition {
            outgoing, incoming, ..
        } => decodes_on_gpu(outgoing) && decodes_on_gpu(incoming),
        cutlass_eval::GpuSource::Rgba(_)
        | cutlass_eval::GpuSource::Effect(..)
        | cutlass_eval::GpuSource::Glass { .. }
        | cutlass_eval::GpuSource::Colour { .. }
        | cutlass_eval::GpuSource::Cut(_)
        | cutlass_eval::GpuSource::Edge(_)
        | cutlass_eval::GpuSource::Defocus(_)
        | cutlass_eval::GpuSource::MoveBlur(_)
        | cutlass_eval::GpuSource::Select(_)
        | cutlass_eval::GpuSource::Relight { .. }
        | cutlass_eval::GpuSource::Retouch(_)
        | cutlass_eval::GpuSource::Package(_)
        | cutlass_eval::GpuSource::Vector(_)
        | cutlass_eval::GpuSource::Model(_) => false,
    })
}

/// A decoded picture layer, or a compound's, is a platform surface rather
/// than CPU bytes: the decoder handed the picture over without a copy.
fn decodes_in_place(frame: &cutlass_eval::FrameLayers) -> bool {
    frame.layers.iter().any(|layer| match &layer.source {
        cutlass_eval::GpuSource::Yuv { samples, .. } => {
            matches!(samples, cutlass_eval::YuvSamples::Surface(_))
        }
        cutlass_eval::GpuSource::Nested(child)
        | cutlass_eval::GpuSource::Blend { layers: child, .. }
        | cutlass_eval::GpuSource::Erase(child)
        | cutlass_eval::GpuSource::Matte { layers: child, .. } => decodes_in_place(child),
        cutlass_eval::GpuSource::BodyEffect { subject, .. } => decodes_in_place(subject),
        cutlass_eval::GpuSource::Transition {
            outgoing, incoming, ..
        } => decodes_in_place(outgoing) && decodes_in_place(incoming),
        cutlass_eval::GpuSource::Rgba(_)
        | cutlass_eval::GpuSource::Effect(..)
        | cutlass_eval::GpuSource::Glass { .. }
        | cutlass_eval::GpuSource::Colour { .. }
        | cutlass_eval::GpuSource::Cut(_)
        | cutlass_eval::GpuSource::Edge(_)
        | cutlass_eval::GpuSource::Defocus(_)
        | cutlass_eval::GpuSource::MoveBlur(_)
        | cutlass_eval::GpuSource::Select(_)
        | cutlass_eval::GpuSource::Relight { .. }
        | cutlass_eval::GpuSource::Retouch(_)
        | cutlass_eval::GpuSource::Package(_)
        | cutlass_eval::GpuSource::Vector(_)
        | cutlass_eval::GpuSource::Model(_) => false,
    })
}

/// The test renderer with this platform's surface import, as the preview
/// draws with.
fn importing_renderer() -> Option<cutlass_render::Renderer> {
    let renderer = cutlass_render::Renderer::for_test().expect("a GPU is required")?;
    let (device, queue) = (renderer.device().clone(), renderer.queue().clone());
    Some(crate::gpu::platform_renderer(device, queue))
}

#[test]
fn the_gpu_compositor_matches_the_cpu_frame() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let path = root.join("IMG_8143.MP4");
    if !path.is_file() {
        eprintln!("skipped: ../local-files/IMG_8143.MP4 is missing");
        return;
    }
    let Some(renderer) = importing_renderer() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let fonts = crate::face::installed();
    let cases: [(&str, (u32, u32), Edit); 13] = [
        ("same size", (848, 608), |_| {}),
        ("shrunk to fit", (424, 240), |_| {}),
        ("centered", (1000, 700), |_| {}),
        ("moved, turned, flipped, faded", (848, 608), |draft| {
            let clip = &mut draft.tracks[0].segments[1].clip;
            clip.scale.x = 0.6;
            clip.scale.y = 0.45;
            clip.rotation = 30.0;
            clip.transform.x = 0.2;
            clip.transform.y = -0.1;
            clip.flip.horizontal = true;
            clip.alpha = 0.7;
        }),
        ("a quarter turn", (848, 608), |draft| {
            draft.tracks[0].segments[1].clip.rotation = 90.0;
        }),
        ("cropped", (848, 608), |draft| {
            let crop = &mut draft.materials.videos[0].crop;
            crop.upper_left_x = 0.1;
            crop.upper_left_y = 0.2;
            crop.upper_right_x = 0.8;
            crop.upper_right_y = 0.2;
            crop.lower_left_x = 0.1;
            crop.lower_left_y = 0.9;
            crop.lower_right_x = 0.8;
            crop.lower_right_y = 0.9;
        }),
        ("background", (1000, 700), |draft| {
            draft.canvas_config.background = Some("#336699".to_owned());
        }),
        ("blur backdrop", (1000, 700), |draft| {
            let canvas = MaterialCanvas {
                id: "canvas".into(),
                kind: "canvas_blur".to_owned(),
                blur: 0.05,
                ..MaterialCanvas::default()
            };
            draft.tracks[0].segments[1]
                .extra_material_refs
                .push(canvas.id.clone());
            draft.materials.canvases.push(canvas);
            draft.tracks[0].segments[1].clip.scale.x = 0.7;
            draft.tracks[0].segments[1].clip.scale.y = 0.7;
            draft.tracks[0].segments[1].clip.alpha = 0.8;
        }),
        ("nested compound", (848, 608), |draft| {
            // The movie draft becomes a compound's child, moved, turned,
            // faded and cropped on a parent that has a solid under it.
            let mut child = draft.clone();
            child.id = "child".into();
            let mut parent = Draft::empty("parent");
            parent.canvas_config = draft.canvas_config.clone();
            parent.materials.material_colors = draft.materials.material_colors.clone();
            parent.tracks[0]
                .segments
                .push(draft.tracks[0].segments[0].clone());
            let crop = Crop {
                upper_left_x: 0.05,
                upper_left_y: 0.1,
                upper_right_x: 0.9,
                upper_right_y: 0.1,
                lower_left_x: 0.05,
                lower_left_y: 0.95,
                lower_right_x: 0.9,
                lower_right_y: 0.95,
            };
            parent.materials.drafts.push(MaterialDraft {
                id: "nest".into(),
                draft: Some(Box::new(child)),
                crop,
                ..MaterialDraft::default()
            });
            let mut segment = Segment::new("compound", "nest", TimeRange::new(0, 1_000_000));
            segment.source_range = Some(TimeRange::new(0, 1_000_000));
            segment.render_index = 1;
            segment.clip.scale.x = 0.75;
            segment.clip.scale.y = 0.75;
            segment.clip.rotation = 15.0;
            segment.clip.alpha = 0.85;
            parent.tracks[0].segments.push(segment);
            *draft = parent;
        }),
        ("title over video", (848, 608), |draft| {
            let mut text = cutlass_model::MaterialText::new("words");
            text.content = "Smooth playback".to_owned();
            text.font_size = 72.0;
            text.font_path = crate::face::installed().name().to_owned();
            text.text_color = "#FFFFFF".to_owned();
            draft.materials.texts.push(text);
            let mut title = Segment::new("title", "words", TimeRange::new(0, 1_000_000));
            title.render_index = 2;
            title.clip.transform.y = -0.5;
            title.clip.rotation = 8.0;
            title.clip.alpha = 0.9;
            draft.tracks[0].segments.push(title);
        }),
        ("graded", (848, 608), |draft| {
            let movie = draft.tracks[0].segments[1].id.clone();
            colour_edit(
                draft,
                &movie,
                vec![
                    adjust_request(&movie, "exposure", 0.3),
                    adjust_request(&movie, "temperature", -0.4),
                    adjust_request(&movie, "clear", 0.5),
                    adjust_request(&movie, "vignetting", 0.6),
                    cutlass_session::Request::SetCurve {
                        segment_id: movie.clone(),
                        material_id: "curves".into(),
                        channel: "rgb".to_owned(),
                        points: vec![[0.0, 0.05], [0.5, 0.58], [1.0, 0.95]],
                    },
                    cutlass_session::Request::SetHsl {
                        segment_id: movie.clone(),
                        material_id: "hsl".into(),
                        color: 0,
                        hue: 0.4,
                        saturation: 0.3,
                        lightness: -0.2,
                    },
                ],
            );
        }),
        ("masked and moved", (848, 608), |draft| {
            let movie = draft.tracks[0].segments[1].id.clone();
            let clip = &mut draft.tracks[0].segments[1].clip;
            clip.scale.x = 0.7;
            clip.scale.y = 0.7;
            clip.rotation = 10.0;
            colour_edit(
                draft,
                &movie,
                vec![cutlass_session::Request::SetMask {
                    art: None,
                    segment_id: movie.clone(),
                    material_id: "mask".into(),
                    mask: Some(cutlass_effects::Mask {
                        feather: 0.3,
                        ..cutlass_effects::Mask::new(cutlass_effects::MaskShape::Star)
                    }),
                }],
            );
        }),
        ("selected", (848, 608), |draft| {
            let movie = draft.tracks[0].segments[1].id.clone();
            let (w, h) = (64u32, 48u32);
            let alpha: Vec<u8> = (0..w * h)
                .map(|index| {
                    if (index % w) * 3 > (index / w) * 2 + 40 {
                        255
                    } else {
                        0
                    }
                })
                .collect();
            let selection =
                cutlass_effects::Selection::from_alpha(w, h, &alpha, Micros(0)).unwrap();
            colour_edit(
                draft,
                &movie,
                vec![cutlass_session::Request::SetSelection {
                    segment_id: movie.clone(),
                    material_id: "object".into(),
                    selection: Some(selection),
                }],
            );
        }),
    ];
    let readers = crate::readers::installed_readers();
    for (name, size, edit) in cases {
        gpu_matches_cpu(&renderer, &fonts, &readers, &path, name, size, edit);
    }
}

/// A 10-bit HLG movie with the platform decoders off, as on a PC without
/// one for it: its planes go up as decoded and the GPU converts them as the
/// CPU does, instead of the CPU on the window's thread.
#[test]
fn a_ten_bit_movie_decoded_in_rust_is_converted_on_the_gpu_like_the_cpu() {
    let movies = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let path = movies.join("IMG_9420.MOV");
    if !path.is_file() {
        eprintln!("skipped: ../local-files/IMG_9420.MOV is missing");
        return;
    }
    let Some(renderer) = importing_renderer() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let off = cutlass_settings::Hardware {
        decode: false,
        encode: false,
        ..cutlass_settings::Hardware::default()
    };
    let readers = crate::readers::readers_with(crate::register_codecs_with(&off).0);
    let fonts = crate::face::FaceTable::default();
    let name = "decoded in Rust";
    gpu_matches_cpu(&renderer, &fonts, &readers, &path, name, (960, 540), |_| {});
}

/// The materials `requests` give the clip `movie`, put on `draft`. Only
/// the materials and the clip's list of them are taken: a session lays the
/// main row out again, which would move the movie off the frame's time.
fn colour_edit(
    draft: &mut Draft,
    movie: &cutlass_model::SegmentId,
    requests: Vec<cutlass_session::Request>,
) {
    let mut session = cutlass_session::Session::open(draft.clone());
    session.apply(0, &requests).unwrap();
    let edited = session.draft();
    let refs = edited
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == movie)
        .unwrap()
        .extra_material_refs
        .clone();
    draft.materials = edited.materials.clone();
    let segment = draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
        .find(|segment| &segment.id == movie)
        .unwrap();
    segment.extra_material_refs = refs;
}

fn adjust_request(
    movie: &cutlass_model::SegmentId,
    key: &str,
    value: f64,
) -> cutlass_session::Request {
    cutlass_session::Request::SetAdjust {
        segment_id: movie.clone(),
        material_id: format!("adjust-{key}").into(),
        key: key.to_owned(),
        value,
    }
}

/// The movie lit by Relight presets from a depth the job kept in the
/// project: the GPU lights its upright picture as the CPU does, moved and
/// turned or not.
#[test]
fn a_relit_movie_lights_on_the_gpu_like_the_cpu() {
    let movies = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let path = movies.join("IMG_8143.MP4");
    if !path.is_file() {
        eprintln!("skipped: ../local-files/IMG_8143.MP4 is missing");
        return;
    }
    let Some(renderer) = importing_renderer() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let root = std::env::temp_dir().join(format!("cutlass-relit-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    // The depth "video" is a still whose red varies across it.
    let mut draft = movie_draft(&path, 848, 608, true).unwrap();
    relit_with::<0>(&mut draft);
    let ask = cutlass_eval::relight_ask(&draft, Some(&root), &"movie".into()).unwrap();
    let depth =
        cutlass_store::relight_file(&root, &ask.key(), &TimeRange::new(0, 1_000_000)).unwrap();
    std::fs::copy(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.jpg"),
        &depth,
    )
    .unwrap();
    let fonts = crate::face::installed();
    let readers = crate::readers::installed_readers();
    let cases: [(&str, (u32, u32), Edit); 3] = [
        ("relit", (848, 608), relit_with::<0>),
        ("relit from behind, shrunk", (424, 304), relit_with::<1>),
        ("relit, moved and turned", (848, 608), |draft| {
            relit_with::<2>(draft);
            let clip = &mut draft.tracks[0].segments[1].clip;
            clip.scale.x = 0.6;
            clip.scale.y = 0.5;
            clip.rotation = 25.0;
            clip.alpha = 0.8;
        }),
    ];
    for (name, size, edit) in cases {
        gpu_matches_cpu_in(
            &renderer,
            &fonts,
            &readers,
            &path,
            name,
            size,
            edit,
            Some(&root),
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// The movie touched up by every Retouch skin slider inside faces kept in
/// the project, placed over its warm gradient, which reads as skin: the
/// GPU touches up its upright picture as the CPU does, moved and turned or
/// not, and the frame changes.
#[test]
fn a_retouched_movie_touches_up_on_the_gpu_like_the_cpu() {
    let movies = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let path = movies.join("IMG_8143.MP4");
    if !path.is_file() {
        eprintln!("skipped: ../local-files/IMG_8143.MP4 is missing");
        return;
    }
    let Some(renderer) = importing_renderer() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let root = std::env::temp_dir().join(format!("cutlass-retouch-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mut draft = movie_draft(&path, 848, 608, true).unwrap();
    retouched(&mut draft);
    let ask = cutlass_eval::faces_ask(&draft, Some(&root), &"movie".into()).unwrap();
    let samples = (ask.range.duration.0 as f64 * ask.rate / 1e6).ceil() as usize;
    let seen = cutlass_motion::Seen {
        x0: 0.36,
        y0: 0.28,
        x1: 0.9,
        y1: 0.72,
        score: 0.9,
        points: [
            (0.5, 0.42),
            (0.72, 0.42),
            (0.6, 0.52),
            (0.52, 0.62),
            (0.68, 0.62),
        ],
    };
    let faces = cutlass_store::ClipFaces {
        width: 848,
        height: 608,
        track: cutlass_motion::link_faces(&vec![vec![seen]; samples]),
    };
    cutlass_store::save_faces(&root, &ask.key(), &faces).unwrap();
    let fonts = crate::face::installed();
    let readers = crate::readers::installed_readers();
    let frame = |draft: &Draft| {
        cutlass_eval::frame_in(
            &Snapshot::with_fonts(draft, &*fonts),
            Micros(500_000),
            &mut SoftwareDevice::new(),
            &readers,
            &mut OpenClips::new(),
            0,
            Some(&root),
        )
        .unwrap()
        .rgba
    };
    let plain = frame(&movie_draft(&path, 848, 608, true).unwrap());
    let touched = frame(&draft);
    let changed = plain
        .chunks(4)
        .zip(touched.chunks(4))
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("retouched: {changed} pixels changed");
    assert!(changed > 1_000, "the touch-up changed {changed} pixels");
    let cases: [(&str, (u32, u32), Edit); 2] = [
        ("retouched", (848, 608), retouched),
        ("retouched, moved and turned", (848, 608), |draft| {
            retouched(draft);
            let clip = &mut draft.tracks[0].segments[1].clip;
            clip.scale.x = 0.6;
            clip.scale.y = 0.5;
            clip.rotation = 25.0;
            clip.alpha = 0.8;
        }),
    ];
    for (name, size, edit) in cases {
        gpu_matches_cpu_in(
            &renderer,
            &fonts,
            &readers,
            &path,
            name,
            size,
            edit,
            Some(&root),
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Every skin slider at full on the movie.
fn retouched(draft: &mut Draft) {
    let movie = draft
        .tracks
        .iter_mut()
        .flat_map(|track| track.segments.iter_mut())
        .find(|segment| segment.id.as_str() == "movie")
        .unwrap();
    for key in cutlass_effects::SkinKey::ALL {
        let id = format!("skin-{}", key.kind());
        movie.extra_material_refs.push(id.as_str().into());
        draft.materials.effects.push(cutlass_model::MaterialEffect {
            kind: key.kind().to_owned(),
            value: Some(1.0),
            ..cutlass_model::MaterialEffect::new(id.as_str())
        });
    }
}

/// The movie lit by preset `PRESET` of a few: a warm key, a rim from
/// behind, and coloured moving spots.
/// The movie cut out by a matte the job kept in the project: the GPU
/// cuts its upright picture as the CPU does, with the edge worked and an
/// outline drawn, moved and turned or not.
#[test]
fn a_cut_out_movie_cuts_on_the_gpu_like_the_cpu() {
    let movies = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let path = movies.join("IMG_8143.MP4");
    if !path.is_file() {
        eprintln!("skipped: ../local-files/IMG_8143.MP4 is missing");
        return;
    }
    let Some(renderer) = importing_renderer() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let root = std::env::temp_dir().join(format!("cutlass-matte-gpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    // The matte "video" is a still whose red varies across it, smaller
    // than the movie so it is stretched.
    let mut draft = movie_draft(&path, 848, 608, true).unwrap();
    matted_with::<0>(&mut draft);
    let ask = cutlass_eval::matte_ask(&draft, Some(&root), &"movie".into()).unwrap();
    let matte =
        cutlass_store::matte_file(&root, &ask.key(), &TimeRange::new(0, 1_000_000)).unwrap();
    std::fs::copy(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.jpg"),
        &matte,
    )
    .unwrap();
    let fonts = crate::face::installed();
    let readers = crate::readers::installed_readers();
    let cases: [(&str, (u32, u32), Edit); 4] = [
        ("cut out", (848, 608), matted_with::<0>),
        ("cut out, edge worked", (848, 608), matted_with::<1>),
        ("cut out, outlined, shrunk", (424, 304), matted_with::<2>),
        ("cut out, glowing, moved and turned", (848, 608), |draft| {
            matted_with::<3>(draft);
            let clip = &mut draft.tracks[0].segments[1].clip;
            clip.scale.x = 0.6;
            clip.scale.y = 0.5;
            clip.rotation = 25.0;
            clip.alpha = 0.8;
        }),
    ];
    for (name, size, edit) in cases {
        gpu_matches_cpu_in(
            &renderer,
            &fonts,
            &readers,
            &path,
            name,
            size,
            edit,
            Some(&root),
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Auto removal on the movie: plain, with its edge cleaned and feathered,
/// outlined solid, or glowing.
fn matted_with<const LOOK: usize>(draft: &mut Draft) {
    let mut matting = cutlass_effects::Matting::auto();
    match LOOK {
        1 => {
            matting.clean_up = 0.4;
            matting.feather = 0.6;
        }
        2 => {
            matting.stroke = Some(cutlass_effects::Stroke::new(
                cutlass_effects::StrokeStyle::Solid,
            ));
        }
        3 => {
            matting.feather = 0.3;
            matting.stroke = Some(cutlass_effects::Stroke::new(
                cutlass_effects::StrokeStyle::Glow,
            ));
        }
        _ => {}
    }
    draft
        .materials
        .common_mask
        .push(cutlass_model::RawMaterial {
            id: "matting".into(),
            kind: cutlass_effects::MATTING.into(),
            fields: matting.to_fields(),
        });
    let movie = draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
        .find(|segment| segment.id.as_str() == "movie")
        .unwrap();
    movie.extra_material_refs.push("matting".into());
}

fn relit_with<const PRESET: usize>(draft: &mut Draft) {
    let preset = ["warm_key", "rim_glow", "rainbow_spots"][PRESET];
    draft.materials.videos[0].video_algorithm = Some(cutlass_model::VideoAlgorithm {
        algorithms: vec![cutlass_model::Algorithm {
            kind: cutlass_model::Algorithm::RELIGHT.into(),
            level: 1,
            preset: preset.into(),
            strength: Some(0.9),
            ..cutlass_model::Algorithm::default()
        }],
        ..cutlass_model::VideoAlgorithm::default()
    });
}

/// A BT.2020 HLG movie takes the GPU path, and the shader's transfer and
/// gamut step lands where the CPU conversion does.
#[test]
fn an_hdr_movie_converts_on_the_gpu_like_the_cpu() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let path = root.join("15215997_3840_2160_60fps.mp4");
    if !path.is_file() {
        eprintln!("skipped: ../local-files/15215997_3840_2160_60fps.mp4 is missing");
        return;
    }
    let Some(renderer) = importing_renderer() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let fonts = crate::face::installed();
    let readers = crate::readers::installed_readers();
    let cases: [(&str, (u32, u32), Edit); 3] = [
        ("hdr shrunk to fit", (960, 540), |_| {}),
        ("hdr moved and faded", (960, 540), |draft| {
            let clip = &mut draft.tracks[0].segments[1].clip;
            clip.scale.x = 0.6;
            clip.scale.y = 0.6;
            clip.rotation = 20.0;
            clip.alpha = 0.7;
        }),
        ("hdr blur backdrop", (960, 700), |draft| {
            let canvas = MaterialCanvas {
                id: "canvas".into(),
                kind: "canvas_blur".to_owned(),
                blur: 0.05,
                ..MaterialCanvas::default()
            };
            draft.tracks[0].segments[1]
                .extra_material_refs
                .push(canvas.id.clone());
            draft.materials.canvases.push(canvas);
        }),
    ];
    for (name, size, edit) in cases {
        gpu_matches_cpu(&renderer, &fonts, &readers, &path, name, size, edit);
    }
    // The decoder reads the file's HLG tag, so the shader decodes HLG.
    let draft = movie_draft(&path, 960, 540, false).unwrap();
    let layers = cutlass_eval::layers_in(
        &Snapshot::with_fonts(&draft, &*fonts),
        Micros(500_000),
        &mut SoftwareDevice::new(),
        &readers,
        &mut OpenClips::new(),
        0,
        None,
    )
    .unwrap();
    let tones: Vec<_> = layers
        .layers
        .iter()
        .filter_map(|layer| match &layer.source {
            cutlass_eval::GpuSource::Yuv { tone, .. } => Some(tone.source),
            _ => None,
        })
        .collect();
    assert_eq!(tones, [cutlass_eval::ToneCurve::Hlg]);
}

/// The movie cut at 0.52 s, its second part turned and shrunk, with
/// transition `KIND` over the cut: 0.5 s is just before its middle.
fn joined_by<const KIND: usize>(draft: &mut Draft) {
    let key = ["dissolve", "wipe-left", "blur", "slide-left"][KIND];
    let row = &mut draft.tracks[0].segments;
    row.retain(|segment| segment.id.as_str() == "movie");
    let mut after = row[0].clone();
    after.id = cutlass_model::SegmentId::new("after");
    after.target = TimeRange::new(520_000, 480_000);
    after.source_range = Some(TimeRange::new(100_000, 480_000));
    after.clip.scale = cutlass_model::Point::new(0.7, 0.7);
    after.clip.rotation = 15.0;
    row[0].target = TimeRange::new(0, 520_000);
    row[0].source_range = Some(TimeRange::new(0, 520_000));
    row[0].extra_material_refs.push("join".into());
    row.push(after);
    draft
        .materials
        .transitions
        .push(cutlass_model::MaterialTransition {
            id: "join".into(),
            effect_id: format!("cutlass-{key}"),
            duration: Micros(400_000),
            is_overlap: true,
            ..cutlass_model::MaterialTransition::default()
        });
}

/// Both sides of a transition between movies are converted and placed on
/// the GPU, neither copied out of the decoder's surface, and the mix is the
/// CPU's. Made on the CPU, each frame of a blend between two phone movies
/// took most of a second, so the preview jumped over it.
#[test]
fn a_transition_between_movies_stays_on_the_gpu_and_matches_the_cpu() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
    let Some(renderer) = importing_renderer() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let fonts = crate::face::installed();
    let readers = crate::readers::installed_readers();
    let cases: [(&str, Edit); 4] = [
        ("joined by a dissolve", joined_by::<0>),
        ("joined by a wipe", joined_by::<1>),
        ("joined by a blur", joined_by::<2>),
        ("joined by a slide", joined_by::<3>),
    ];
    for file in [
        "16929689_1920_1080_30fps.mp4",
        "15215997_3840_2160_60fps.mp4",
        "IMG_9196.MOV",
    ] {
        let path = root.join(file);
        if !path.is_file() {
            eprintln!("skipped: ../local-files/{file} is missing");
            continue;
        }
        for (name, edit) in cases {
            gpu_matches_cpu(&renderer, &fonts, &readers, &path, name, (960, 540), edit);
        }
    }
}

/// The GPU layers for `path` under `edit` match the CPU frame at 0.5 s: at
/// most one pixel in a thousand differs by more than 2 in any channel.
fn gpu_matches_cpu(
    renderer: &cutlass_render::Renderer,
    fonts: &crate::face::FaceTable,
    readers: &ReaderFactory,
    path: &Path,
    name: &str,
    size: (u32, u32),
    edit: Edit,
) {
    gpu_matches_cpu_in(renderer, fonts, readers, path, name, size, edit, None);
}

/// [`gpu_matches_cpu`] in the project folder `root`, where the jobs keep
/// what they make.
#[allow(clippy::too_many_arguments)]
fn gpu_matches_cpu_in(
    renderer: &cutlass_render::Renderer,
    fonts: &crate::face::FaceTable,
    readers: &ReaderFactory,
    path: &Path,
    name: &str,
    (width, height): (u32, u32),
    edit: Edit,
    root: Option<&Path>,
) {
    let mut draft = movie_draft(path, width, height, true).unwrap();
    edit(&mut draft);
    let time = Micros(500_000);
    let mut device = SoftwareDevice::new();
    let cpu = cutlass_eval::frame_in(
        &Snapshot::with_fonts(&draft, fonts),
        time,
        &mut device,
        readers,
        &mut OpenClips::new(),
        0,
        root,
    )
    .unwrap()
    .rgba;
    let mut clips = OpenClips::new();
    let layers = cutlass_eval::layers_in(
        &Snapshot::with_fonts(&draft, fonts),
        time,
        &mut device,
        readers,
        &mut clips,
        0,
        root,
    )
    .unwrap();
    assert!(
        decodes_on_gpu(&layers),
        "{name}: the movie did not reach the GPU"
    );
    if name.starts_with("decoded in Rust") {
        assert!(!decodes_in_place(&layers), "{name}: not decoded in Rust");
    } else if cfg!(target_os = "macos") {
        assert!(
            decodes_in_place(&layers),
            "{name}: the movie was copied off the GPU"
        );
    }
    if name.starts_with("cut out") {
        assert!(
            layers.layers.iter().any(|layer| cut_on_gpu(&layer.source)),
            "{name}: the movie was not cut on the GPU"
        );
    }
    if name.starts_with("retouched") {
        assert!(
            layers.layers.iter().any(|layer| matches!(
                &layer.source,
                cutlass_eval::GpuSource::Nested(child) if child.layers.iter().any(|inner| matches!(
                    inner.source,
                    cutlass_eval::GpuSource::Retouch(_)
                ))
            )),
            "{name}: the movie was not touched up on the GPU"
        );
    }
    if name.starts_with("relit") {
        assert!(
            layers.layers.iter().any(|layer| matches!(
                &layer.source,
                cutlass_eval::GpuSource::Nested(child) if child.layers.iter().any(|inner| matches!(
                    inner.source,
                    cutlass_eval::GpuSource::Relight { .. }
                ))
            )),
            "{name}: the movie was not lit on the GPU"
        );
    }
    if name == "title over video" && !fonts.name().is_empty() {
        assert!(
            layers.layers.iter().any(|layer| matches!(
                &layer.source,
                cutlass_eval::GpuSource::Rgba(raster) if raster.width() > 1
            )),
            "the title was not drawn"
        );
    }
    let canvas = renderer.canvas(width, height).unwrap();
    renderer.draw_frame(&canvas, &layers).unwrap();
    let gpu = renderer.read(&canvas).unwrap();
    assert_eq!(gpu.len(), cpu.len(), "{name}");
    let pixels = cpu.len() / 4;
    let mut off = 0;
    let mut worst = 0;
    for (a, b) in gpu.chunks(4).zip(cpu.chunks(4)) {
        let diff = a
            .iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        worst = worst.max(diff);
        if diff > 2 {
            off += 1;
        }
    }
    eprintln!("{name}: {off} of {pixels} pixels differ by more than 2, worst {worst}");
    assert!(
        off * 1000 <= pixels,
        "{name}: {off} of {pixels} pixels differ"
    );
}

/// The movie `CUTLASS_MOVIE` names, walked a frame at a time through the
/// Windows or Apple decoder: each picture covers the time asked for and
/// times only move forward, which a decoder that gave B pictures back out
/// of display order would break. For the first few pictures the Rust
/// decoder also decodes, the two pictures match.
#[test]
#[ignore = "reads the movie CUTLASS_MOVIE names"]
fn a_named_movie_decodes_in_display_order_on_the_platform() {
    let Some(path) = std::env::var_os("CUTLASS_MOVIE").map(PathBuf::from) else {
        eprintln!("skipped: CUTLASS_MOVIE is not set");
        return;
    };
    let platform = crate::readers::installed_readers();
    let off = cutlass_settings::Hardware {
        decode: false,
        encode: false,
        ..cutlass_settings::Hardware::default()
    };
    let rust = crate::readers::readers_with(crate::register_codecs_with(&off).0);
    let mut ours = platform.open(&path).expect("platform open");
    let mut theirs = rust.open(&path).ok();
    let info = ours.info().clone();
    eprintln!("streams {:?}", info.streams);
    let duration = info.duration.map_or(3_000_000, |duration| duration.0);
    let cover = TimeRange::new(0, duration);
    let (mut walked, mut matched, mut last) = (0, 0, -1_i64);
    let mut time = 0_i64;
    while time < duration.min(10_000_000) {
        let held = ours
            .decode_at(Micros(time), &cover)
            .unwrap_or_else(|error| panic!("at {time}: {error}"));
        assert!(
            held.start.0 <= time && time < held.end.0,
            "at {time}: picture covers {:?}..{:?}",
            held.start,
            held.end
        );
        assert!(
            held.start.0 > last,
            "at {time}: {:?} after {last}",
            held.start
        );
        last = held.start.0;
        walked += 1;
        if let Some(reader) = theirs.as_mut() {
            match reader.decode_at(Micros(time), &cover) {
                Ok(other) if other.start == held.start => {
                    let (Some(a), Some(b)) = (luma(&held.frame), luma(&other.frame)) else {
                        panic!("at {time}: a picture that is not CPU 4:2:0");
                    };
                    let psnr = psnr(&a, &b);
                    assert!(psnr > 35.0, "at {time}: {psnr:.1} dB against Rust");
                    matched += 1;
                    // A debug Rust decode of a 4K picture is slow; a few
                    // pictures are enough to check the colour path.
                    if matched == 5 {
                        theirs = None;
                    }
                }
                _ => theirs = None,
            }
        }
        time = held.end.0;
    }
    eprintln!("walked {walked} pictures in order, {matched} matched the Rust decoder");
    assert!(walked > 10);
}

fn luma(frame: &DecodedFrame) -> Option<Vec<u8>> {
    match frame.on_cpu().ok()?.as_ref() {
        DecodedFrame::Coded {
            width,
            height,
            pixel: PixelFormat::Yuv420p,
            bytes,
            ..
        } => bytes
            .get(..(*width as usize) * (*height as usize))
            .map(<[u8]>::to_vec),
        _ => None,
    }
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let error: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum::<f64>()
        / a.len().max(1) as f64;
    10.0 * (255.0_f64 * 255.0 / error.max(1e-9)).log10()
}
