//! Stickers of your own: a PNG, GIF or WebP picture, or a Lottie
//! animation, imported once into one folder in the Cutlass folder and
//! offered in every project after that.
//!
//! The folder is the whole record: each file in it is one sticker, named
//! for the file it came from. A file is read when it is imported, so one
//! that does not read is refused then, not when it is placed. Placing one
//! writes a copy into the project named by its bytes, so the project keeps
//! working when the sticker is deleted from the folder, and two files with
//! the same name do not meet.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use cutlass_container::{Demux, Input};
use cutlass_still::{StillDemux, still_limits};

use crate::{Kind, bundled};

/// The file kinds a sticker of your own can be, by extension.
pub const OWN_EXTENSIONS: [&str; 4] = ["png", "gif", "webp", "json"];

/// The largest file taken, in bytes: the picture reader's own limit.
pub const MAX_OWN_BYTES: u64 = cutlass_still::MAX_FILE_BYTES;

/// The longest edge and the most pixels of a picture taken: what the PNG
/// decoder draws, and about what the GIF and WebP ones do. A larger one
/// could never be placed, and a file of a few hundred kilobytes can name
/// billions of pixels for a shelf to decode.
const MAX_EDGE: u32 = 16_384;
const MAX_PIXELS: u64 = 8192 * 8192;

/// One sticker in the folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnSticker {
    /// The file in the folder.
    pub path: PathBuf,
    /// The name the shelf shows: the file's name without its extension.
    pub name: String,
}

/// What an own sticker's file is, by its extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Png,
    Gif,
    Webp,
    Lottie,
}

fn format_of(path: &Path) -> Option<Format> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match extension.as_str() {
        "png" => Format::Png,
        "gif" => Format::Gif,
        "webp" => Format::Webp,
        "json" => Format::Lottie,
        _ => return None,
    })
}

/// The start of the project folder each of your own stickers is copied
/// into.
const OWN_FOLDER_PREFIX: &str = "own-sticker-";

/// The name of your own sticker a project keeps at `stored`, from the
/// file name it was copied under; `None` for any other file.
#[must_use]
pub fn own_name_of_stored(stored: &str) -> Option<String> {
    let path = Path::new(stored);
    let folder = path.parent()?.file_name()?.to_str()?;
    folder.strip_prefix(OWN_FOLDER_PREFIX)?;
    Some(path.file_stem()?.to_str()?.to_owned())
}

impl OwnSticker {
    fn at(path: PathBuf) -> Option<Self> {
        format_of(&path)?;
        let name = path.file_stem()?.to_str()?.to_owned();
        Some(Self { path, name })
    }

    /// The file's name in the folder, which the shelf keeps as its id.
    #[must_use]
    pub fn file_name(&self) -> String {
        self.path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// Whether it is a Lottie animation, which the shelf draws itself;
    /// a picture's poster is its first frame, as any picture file's is.
    #[must_use]
    pub fn is_lottie(&self) -> bool {
        format_of(&self.path) == Some(Format::Lottie)
    }

    fn bytes(&self) -> Result<Vec<u8>, String> {
        read_capped(&self.path)
    }

    /// What its file is. A GIF or WebP with one frame is a picture.
    pub fn kind(&self) -> Result<Kind, String> {
        let bytes = self.bytes()?;
        Ok(match self.read(&bytes)? {
            Read { seconds: None, .. } => Kind::Picture,
            Read { .. } if self.is_lottie() => Kind::Animation,
            Read { .. } => Kind::AnimatedPicture,
        })
    }

    /// The picture's width and height, in its own pixels.
    pub fn size(&self) -> Result<(u32, u32), String> {
        let bytes = self.bytes()?;
        self.read(&bytes).map(|read| read.size)
    }

    /// One play-through, in seconds; `None` for a still or a file that
    /// does not read.
    #[must_use]
    pub fn seconds(&self) -> Option<f64> {
        let bytes = self.bytes().ok()?;
        self.read(&bytes).ok()?.seconds
    }

    /// A Lottie sticker's still pose, `side` pixels square, straight RGBA.
    pub fn lottie_rgba(&self, side: u32) -> Result<Vec<u8>, String> {
        if !self.is_lottie() {
            return Err("the sticker is not a Lottie animation".to_owned());
        }
        bundled::lottie_poster(&self.bytes()?, side)
    }

    /// Write the sticker's file into the project at `project` the first
    /// time, in a folder named by its bytes and under its own name, so a
    /// clip can show that name, and give the stored path under the
    /// project, `Resources/own-sticker-.../...`.
    pub fn write_into(&self, project: &Path) -> Result<String, String> {
        let bytes = self.bytes()?;
        let folder = format!("Resources/{OWN_FOLDER_PREFIX}{:016x}", fnv(&bytes));
        let stored = format!("{folder}/{}", self.file_name());
        if !project.join(&stored).is_file() {
            cutlass_files::folder_inside(project, &folder)
                .and_then(|folder| {
                    cutlass_files::replace_here(&folder.join(self.file_name()), &bytes)
                })
                .map_err(|error| error.to_string())?;
        }
        Ok(stored)
    }

    fn read(&self, bytes: &[u8]) -> Result<Read, String> {
        let format = format_of(&self.path)
            .ok_or_else(|| "a sticker is a PNG, GIF, WebP or Lottie file".to_owned())?;
        read(format, bytes)
    }
}

/// What reading a sticker's file found.
struct Read {
    size: (u32, u32),
    seconds: Option<f64>,
}

fn read(format: Format, bytes: &[u8]) -> Result<Read, String> {
    let read = match format {
        Format::Png => Read {
            size: bundled::png_size(bytes)?,
            seconds: None,
        },
        Format::Gif | Format::Webp => still(bytes)?,
        Format::Lottie => {
            let animation = bundled::animation(bytes)?;
            let edge = |value: f64| value.round().clamp(1.0, f64::from(u32::MAX)) as u32;
            let seconds = animation.duration();
            Read {
                size: (edge(animation.width()), edge(animation.height())),
                seconds: (seconds.is_finite() && seconds > 0.0).then_some(seconds),
            }
        }
    };
    if read.size.0 == 0 || read.size.1 == 0 {
        return Err("the picture has no pixels".to_owned());
    }
    // A Lottie animation is drawn at the size asked for, whatever its own.
    let (width, height) = read.size;
    if format != Format::Lottie
        && (width.max(height) > MAX_EDGE || u64::from(width) * u64::from(height) > MAX_PIXELS)
    {
        return Err(format!(
            "the picture is too large for a sticker: {width} by {height} pixels"
        ));
    }
    Ok(read)
}

/// A GIF or WebP read by the picture reader: its canvas, and for more than
/// one frame, the frames' delays summed.
fn still(bytes: &[u8]) -> Result<Read, String> {
    let length = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let demux = StillDemux::open(Input::random(
        Cursor::new(bytes.to_vec()),
        length,
        still_limits(),
    ))
    .map_err(|error| error.to_string())?;
    let stream = demux
        .streams()
        .first()
        .ok_or_else(|| "the picture holds no image".to_owned())?;
    let size = stream
        .params()
        .size()
        .ok_or_else(|| "the picture has no size".to_owned())?;
    let ticks = f64::from(stream.timescale().ticks_per_second());
    let seconds = match demux.media_end() {
        Some(end) if demux.frame_count() > 1 && end > 0 && ticks > 0.0 => Some(end as f64 / ticks),
        _ => None,
    };
    Ok(Read {
        size: (size.width(), size.height()),
        seconds,
    })
}

fn read_capped(path: &Path) -> Result<Vec<u8>, String> {
    let length = std::fs::metadata(path)
        .map_err(|error| error.to_string())?
        .len();
    if length > MAX_OWN_BYTES {
        return Err(format!(
            "the file is over {} MB",
            MAX_OWN_BYTES / (1024 * 1024)
        ));
    }
    std::fs::read(path).map_err(|error| error.to_string())
}

/// 64-bit FNV-1a, to name a copy by its bytes.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The stickers in `folder`, by name. A missing folder holds none; a file
/// of another kind is passed over.
#[must_use]
pub fn own_stickers(folder: &Path) -> Vec<OwnSticker> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut stickers: Vec<OwnSticker> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .filter_map(OwnSticker::at)
        .collect();
    stickers.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    stickers
}

/// The sticker in `folder` kept as `file_name`.
#[must_use]
pub fn own_sticker(folder: &Path, file_name: &str) -> Option<OwnSticker> {
    // Only a bare file name, so an id cannot reach out of the folder.
    if Path::new(file_name).file_name()?.to_str()? != file_name {
        return None;
    }
    let path = folder.join(file_name);
    path.is_file().then_some(())?;
    OwnSticker::at(path)
}

/// Import the file at `source` into `folder`, making the folder the first
/// time. It is read first and refused when it does not read. The same
/// bytes already in the folder are that sticker, not a second one; another
/// file under a name in use takes the next free "name 2".
pub fn import_own(folder: &Path, source: &Path) -> Result<OwnSticker, String> {
    let format = format_of(source)
        .ok_or_else(|| "a sticker is a PNG, GIF, WebP or Lottie file".to_owned())?;
    let bytes = read_capped(source)?;
    read(format, &bytes)?;
    for kept in own_stickers(folder) {
        if format_of(&kept.path) == Some(format) && kept.bytes().is_ok_and(|other| other == bytes) {
            return Ok(kept);
        }
    }
    std::fs::create_dir_all(folder).map_err(|error| error.to_string())?;
    let stem = source
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.trim().is_empty())
        .unwrap_or("Sticker");
    let extension = source
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    // Making the file is what claims its name: another Cutlass keeping a
    // sticker of the same name at the same moment gets the next one.
    let (path, mut file) = (1_u32..)
        .find_map(|count| {
            let name = if count == 1 {
                format!("{stem}.{extension}")
            } else {
                format!("{stem} {count}.{extension}")
            };
            let path = folder.join(name);
            match std::fs::File::create_new(&path) {
                Ok(file) => Some(Ok((path, file))),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(error) => Some(Err(error.to_string())),
            }
        })
        .ok_or_else(|| "no free name is left".to_owned())??;
    if let Err(error) = std::io::Write::write_all(&mut file, &bytes) {
        drop(file);
        let _ = std::fs::remove_file(&path);
        return Err(error.to_string());
    }
    OwnSticker::at(path).ok_or_else(|| "the sticker's name does not read".to_owned())
}

/// Delete the sticker kept as `file_name` from `folder`. Projects keep
/// their own copy.
pub fn remove_own(folder: &Path, file_name: &str) -> Result<(), String> {
    let sticker = own_sticker(folder, file_name)
        .ok_or_else(|| "the sticker is not in your stickers".to_owned())?;
    std::fs::remove_file(&sticker.path).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_encode::{
        CodecId, CodecParams, CpuFrame, Encoder, FrameInput, FrameTime, PixelFormat,
    };

    struct Temp(PathBuf);

    impl Temp {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "cutlass-own-stickers-{name}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A 6 by 4 GIF of two frames, a tenth of a second each.
    fn two_frame_gif() -> Vec<u8> {
        let frame = |color: [u8; 3], pts: i64| {
            let bytes: Vec<u8> = (0..24)
                .flat_map(|_| [color[0], color[1], color[2], 255])
                .collect();
            let time = FrameTime::new(pts, 1, 10).unwrap();
            FrameInput::Cpu(CpuFrame::new(6, 4, PixelFormat::Rgba8, bytes, time).unwrap())
        };
        let mut encoder =
            cutlass_gif::GifEncoder::open(&CodecParams::video(CodecId::Gif, 6, 4)).unwrap();
        let mut packets = encoder.push_frame(&frame([200, 10, 10], 0)).unwrap();
        packets.extend(encoder.push_frame(&frame([10, 10, 200], 1)).unwrap());
        packets.extend(encoder.drain().unwrap());
        packets
            .iter()
            .flat_map(|packet| packet.data.clone())
            .collect()
    }

    fn heart_png() -> Vec<u8> {
        crate::sticker("heart").unwrap().bytes().unwrap()
    }

    #[test]
    fn an_imported_file_is_kept_named_for_itself_and_read() {
        let temp = Temp::new("import");
        let folder = temp.0.join("Stickers");
        assert!(
            own_stickers(&folder).is_empty(),
            "a missing folder holds none"
        );
        let source = temp.0.join("My Heart.PNG");
        std::fs::write(&source, heart_png()).unwrap();

        let heart = import_own(&folder, &source).unwrap();
        assert_eq!(heart.name, "My Heart");
        assert_eq!(heart.file_name(), "My Heart.png");
        assert_eq!(heart.size(), Ok((512, 512)));
        assert_eq!(heart.seconds(), None);
        assert_eq!(heart.kind(), Ok(Kind::Picture));
        assert_eq!(own_stickers(&folder), std::slice::from_ref(&heart));

        // The same bytes again are the same sticker.
        assert_eq!(import_own(&folder, &source), Ok(heart.clone()));
        // Other bytes under the same name take the next name.
        std::fs::write(&source, crate::sticker("star").unwrap().bytes().unwrap()).unwrap();
        let star = import_own(&folder, &source).unwrap();
        assert_eq!(star.name, "My Heart 2");

        let gif = temp.0.join("wave.gif");
        std::fs::write(&gif, two_frame_gif()).unwrap();
        let wave = import_own(&folder, &gif).unwrap();
        assert_eq!(wave.size(), Ok((6, 4)));
        let seconds = wave.seconds().unwrap();
        assert!((seconds - 0.2).abs() < 1e-9, "{seconds}");
        assert_eq!(wave.kind(), Ok(Kind::AnimatedPicture));
        let names: Vec<String> = own_stickers(&folder).into_iter().map(|s| s.name).collect();
        assert_eq!(names, ["My Heart", "My Heart 2", "wave"]);

        remove_own(&folder, "My Heart 2.png").unwrap();
        assert_eq!(own_stickers(&folder).len(), 2);
        assert!(remove_own(&folder, "My Heart 2.png").is_err());
    }

    /// The heart's PNG with its header saying `width` by `height`.
    fn png_of(width: u32, height: u32) -> Vec<u8> {
        let mut png = heart_png();
        png[16..20].copy_from_slice(&width.to_be_bytes());
        png[20..24].copy_from_slice(&height.to_be_bytes());
        png
    }

    #[test]
    fn a_small_file_that_names_too_many_pixels_is_refused() {
        let temp = Temp::new("huge");
        let folder = temp.0.join("Stickers");
        let source = temp.0.join("huge.png");
        for (width, height) in [(60_000, 60_000), (8193, 8192), (16_385, 1), (1, u32::MAX)] {
            std::fs::write(&source, png_of(width, height)).unwrap();
            let refused = import_own(&folder, &source).unwrap_err();
            assert_eq!(
                refused,
                format!("the picture is too large for a sticker: {width} by {height} pixels")
            );
        }
        assert!(own_stickers(&folder).is_empty());
        for (width, height) in [(8192, 8192), (16_384, 4096)] {
            std::fs::write(&source, png_of(width, height)).unwrap();
            let kept = import_own(&folder, &source).unwrap();
            assert_eq!(kept.size(), Ok((width, height)));
        }
        // One kept before there was a limit is not placed, and can go.
        std::fs::write(folder.join("old.png"), png_of(60_000, 60_000)).unwrap();
        let old = own_sticker(&folder, "old.png").unwrap();
        assert!(old.kind().is_err() && old.size().is_err());
        remove_own(&folder, "old.png").unwrap();
    }

    #[test]
    fn stickers_of_one_name_imported_at_once_are_all_kept() {
        let temp = Temp::new("at-once");
        let folder = temp.0.join("Stickers");
        let sources: Vec<PathBuf> = ["heart", "star"]
            .iter()
            .map(|name| {
                let source = temp.0.join(name).join("Mine.png");
                std::fs::create_dir_all(source.parent().unwrap()).unwrap();
                std::fs::write(&source, crate::sticker(name).unwrap().bytes().unwrap()).unwrap();
                source
            })
            .collect();
        for _ in 0..40 {
            let _ = std::fs::remove_dir_all(&folder);
            let gate = std::sync::Barrier::new(sources.len());
            std::thread::scope(|scope| {
                for source in &sources {
                    let (folder, gate) = (&folder, &gate);
                    scope.spawn(move || {
                        gate.wait();
                        import_own(folder, source).unwrap();
                    });
                }
            });
            assert_eq!(own_stickers(&folder).len(), 2);
        }
    }

    #[test]
    fn a_file_that_does_not_read_is_refused_and_not_kept() {
        let temp = Temp::new("refuse");
        let folder = temp.0.join("Stickers");
        let broken = temp.0.join("broken.png");
        std::fs::write(&broken, b"not a picture").unwrap();
        assert!(import_own(&folder, &broken).is_err());
        let lottie = temp.0.join("broken.json");
        std::fs::write(&lottie, b"{\"v\":1}").unwrap();
        assert!(import_own(&folder, &lottie).is_err());
        let text = temp.0.join("notes.txt");
        std::fs::write(&text, b"hello").unwrap();
        assert!(import_own(&folder, &text).is_err());
        assert!(own_stickers(&folder).is_empty());
        // An id reaches no file outside the folder.
        assert_eq!(own_sticker(&folder, "../broken.png"), None);
    }

    #[test]
    fn a_lottie_sticker_reads_its_length_and_draws_its_pose() {
        let temp = Temp::new("lottie");
        let folder = temp.0.join("Stickers");
        let sets = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/sets");
        let (loaded, _) = crate::sets::read_folder(&sets);
        let animated = loaded
            .into_iter()
            .find(|sticker| sticker.kind() == Kind::Animation)
            .unwrap();
        let source = temp.0.join("party.json");
        std::fs::write(&source, animated.bytes().unwrap()).unwrap();
        let party = import_own(&folder, &source).unwrap();
        assert!(party.is_lottie());
        assert_eq!(party.kind(), Ok(Kind::Animation));
        assert_eq!(party.seconds(), animated.seconds());
        assert_eq!(party.size(), animated.size());
        let pose = party.lottie_rgba(32).unwrap();
        assert_eq!(pose.len(), 32 * 32 * 4);
        assert!(pose.chunks(4).any(|pixel| pixel[3] > 0));
    }

    #[test]
    fn a_placed_copy_is_named_by_its_bytes_and_written_once() {
        let temp = Temp::new("write");
        let folder = temp.0.join("Stickers");
        let project = temp.0.join("Project");
        let source = temp.0.join("heart.png");
        std::fs::write(&source, heart_png()).unwrap();
        let heart = import_own(&folder, &source).unwrap();
        let stored = heart.write_into(&project).unwrap();
        assert!(stored.starts_with("Resources/own-sticker-") && stored.ends_with("/heart.png"));
        assert_eq!(own_name_of_stored(&stored).as_deref(), Some("heart"));
        assert_eq!(own_name_of_stored("Resources/heart.png"), None);
        assert_eq!(std::fs::read(project.join(&stored)).unwrap(), heart_png());
        assert_eq!(heart.write_into(&project), Ok(stored.clone()));
        // The project keeps its copy when the sticker is deleted.
        remove_own(&folder, &heart.file_name()).unwrap();
        assert!(project.join(&stored).is_file());
    }
}
