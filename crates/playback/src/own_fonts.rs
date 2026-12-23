//! Font files a person brings: checked, then copied into Cutlass's own
//! fonts folder, where every later scan finds them. And the fonts a
//! project asks for that are not here.
//!
//! A font file comes from anywhere, so it is read whole, up to a size,
//! and every face in it must read before a byte is kept.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use cutlass_eval::Fonts;
use cutlass_model::Draft;

use crate::faces::{FaceTable, MAX_FACE_BYTES};

/// The longest file name kept, in bytes: the draft takes 255, and a named
/// style adds to it.
const MAX_NAME: usize = 160;
/// How many other files of one name a new one is numbered past.
const MAX_NUMBERED: u32 = 100;
/// How deep in compound clips fonts are looked for.
const MAX_DEPTH: usize = 16;

/// Why a font file was not added.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FontFileError {
    /// There is no file there, or it cannot be read.
    Unreadable(PathBuf),
    /// Not a `.ttf`, `.otf` or `.ttc` file by its name.
    Kind(PathBuf),
    /// Larger than a face is read.
    TooLarge(PathBuf),
    /// Its bytes are not a font Cutlass can draw.
    NotAFont(PathBuf),
    /// The copy could not be written.
    Unwritten(String),
}

impl std::fmt::Display for FontFileError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreadable(path) => {
                write!(
                    formatter,
                    "{} is not a file that can be read",
                    path.display()
                )
            }
            Self::Kind(path) => write!(
                formatter,
                "{} is not a .ttf, .otf or .ttc font file",
                path.display()
            ),
            Self::TooLarge(path) => write!(
                formatter,
                "{} is too large: a font file may be {} MB",
                path.display(),
                MAX_FACE_BYTES / (1024 * 1024)
            ),
            Self::NotAFont(path) => write!(
                formatter,
                "{} is damaged or not a font: its letters could not be read, so it was not added",
                path.display()
            ),
            Self::Unwritten(why) => write!(formatter, "the font could not be copied: {why}"),
        }
    }
}

impl std::error::Error for FontFileError {}

/// A font file that read as one, and the name it is kept by.
#[derive(Debug)]
pub struct FontFile {
    /// The file name it has in the fonts folder, or that a file with the
    /// same bytes already goes by.
    pub name: String,
    /// `None` when that file is here already.
    bytes: Option<Vec<u8>>,
}

impl FontFile {
    /// Read the font file at `path` and choose the name it goes by among
    /// the faces of `table` and the files of `folder`. Nothing is written.
    pub fn read(path: &Path, folder: &Path, table: &FaceTable) -> Result<Self, FontFileError> {
        let (stem, extension) = name_parts(path)?;
        let bytes = bytes_of(path)?;
        if !reads(&bytes) {
            return Err(FontFileError::NotAFont(path.to_owned()));
        }
        for number in 1..=MAX_NUMBERED {
            let name = if number == 1 {
                format!("{stem}.{extension}")
            } else {
                format!("{stem} {number}.{extension}")
            };
            let kept = folder.join(&name);
            let same = match table.is_file(&name, &bytes) {
                Some(same) => same,
                None if kept.symlink_metadata().is_ok() => {
                    bytes_of(&kept).is_ok_and(|there| there == bytes)
                }
                None => {
                    return Ok(Self {
                        name,
                        bytes: Some(bytes),
                    });
                }
            };
            if same {
                return Ok(Self { name, bytes: None });
            }
        }
        Err(FontFileError::Unwritten(format!(
            "there are too many fonts named {stem}"
        )))
    }

    /// Whether a file with these bytes was here already.
    #[must_use]
    pub fn is_here(&self) -> bool {
        self.bytes.is_none()
    }

    /// Keep the file in `folder`, whole or not at all.
    pub fn keep(&self, folder: &Path) -> Result<(), FontFileError> {
        let Some(bytes) = &self.bytes else {
            return Ok(());
        };
        let failed = |error: std::io::Error| FontFileError::Unwritten(error.to_string());
        std::fs::create_dir_all(folder).map_err(failed)?;
        // A name with a dot first is one no scan lists.
        let part = folder.join(format!(".{}-{}", std::process::id(), self.name));
        let written = File::create(&part)
            .and_then(|mut file| {
                file.write_all(bytes)?;
                file.sync_all()
            })
            .and_then(|()| std::fs::rename(&part, folder.join(&self.name)));
        if written.is_err() {
            let _ = std::fs::remove_file(&part);
        }
        written.map_err(failed)
    }
}

/// The name of the file at `path` as it is kept, without its extension,
/// and the extension. What the names of faces are cut at (`#` a
/// collection's face, `@` a named style) and what no file name takes on
/// some system is a dash.
fn name_parts(path: &Path) -> Result<(String, String), FontFileError> {
    let kind = || FontFileError::Kind(path.to_owned());
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|extension| matches!(extension.as_str(), "ttf" | "otf" | "ttc"))
        .ok_or_else(kind)?;
    let stem = path.file_stem().ok_or_else(kind)?.to_string_lossy();
    let mut kept = String::new();
    for letter in stem.trim().trim_start_matches('.').chars() {
        if kept.len() + letter.len_utf8() > MAX_NAME {
            break;
        }
        kept.push(match letter {
            '#' | '@' | '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '-',
            letter if letter.is_control() || letter == char::REPLACEMENT_CHARACTER => '-',
            letter => letter,
        });
    }
    if kept.trim().is_empty() {
        "Font".clone_into(&mut kept);
    }
    Ok((kept.trim().to_owned(), extension))
}

/// Every byte of the regular file at `path`, up to the size of a face.
fn bytes_of(path: &Path) -> Result<Vec<u8>, FontFileError> {
    let unreadable = |_| FontFileError::Unreadable(path.to_owned());
    // Asked before it is opened: opening a pipe would wait for a writer.
    if !std::fs::metadata(path).map_err(unreadable)?.is_file() {
        return Err(FontFileError::Unreadable(path.to_owned()));
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(unreadable)?
        .take(MAX_FACE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(unreadable)?;
    if bytes.len() as u64 > MAX_FACE_BYTES {
        return Err(FontFileError::TooLarge(path.to_owned()));
    }
    Ok(bytes)
}

/// Whether every face in `bytes` reads as one with letters to draw, and
/// a scan would list one of them.
fn reads(bytes: &[u8]) -> bool {
    let read_at = |offset: u64, len: usize| {
        let start = usize::try_from(offset).ok()?;
        bytes
            .get(start..start.checked_add(len)?)
            .map(<[u8]>::to_vec)
    };
    let Ok(faces) = cutlass_font::list_faces(read_at) else {
        return false;
    };
    let read_into = |offset: u64, wanted: &mut [u8]| {
        let start = usize::try_from(offset).ok()?;
        wanted.copy_from_slice(bytes.get(start..start.checked_add(wanted.len())?)?);
        Some(())
    };
    let listed = |face: &cutlass_font::FaceEntry| {
        !face
            .full_name
            .as_deref()
            .is_some_and(|name| name.starts_with('.'))
    };
    faces.iter().any(listed)
        && faces.iter().all(|face| {
            cutlass_font::load_face(read_into, face.index, bytes.len().saturating_mul(2)).is_ok_and(
                |alone| cutlass_font::read(&alone).is_ok_and(|font| font.glyph_count() > 1),
            )
        })
}

/// The fonts titles of `draft` and of the compound clips in it are set in
/// that `fonts` does not have, by file name, each once.
#[must_use]
pub fn missing_fonts(draft: &Draft, fonts: &dyn Fonts) -> Vec<String> {
    let mut missing = Vec::new();
    look(draft, fonts, 0, &mut missing);
    missing
}

fn look(draft: &Draft, fonts: &dyn Fonts, depth: usize, missing: &mut Vec<String>) {
    for text in &draft.materials.texts {
        let ranges = text.rich().map(|rich| rich.styles).unwrap_or_default();
        let ranges = ranges
            .iter()
            .filter_map(|style| style.font.as_ref().map(|font| font.path.as_str()));
        for path in std::iter::once(text.font_path.as_str()).chain(ranges) {
            let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
            if file.is_empty()
                || missing.iter().any(|have| have == file)
                || [path, file, format!("{file}#0").as_str()]
                    .iter()
                    .any(|name| fonts.face(name).is_some())
            {
                continue;
            }
            missing.push(file.to_owned());
        }
    }
    if depth < MAX_DEPTH {
        for inside in &draft.materials.drafts {
            if let Some(inside) = inside.draft.as_deref() {
                look(inside, fonts, depth + 1, missing);
            }
        }
    }
}

/// What to tell a person about fonts that are not here; `None` when
/// `missing` is empty.
#[must_use]
pub fn missing_fonts_note(missing: &[String]) -> Option<String> {
    let (first, more) = missing.split_first()?;
    let names = more
        .iter()
        .fold(first.clone(), |names, name| format!("{names}, {name}"));
    Some(if more.is_empty() {
        format!(
            "This project uses a font that is not on this computer: {names}. Its text is not \
             drawn as made until you add the font file or pick another font."
        )
    } else {
        format!(
            "This project uses fonts that are not on this computer: {names}. Their text is not \
             drawn as made until you add the font files or pick other fonts."
        )
    })
}

#[cfg(test)]
mod tests {
    use super::{FontFile, FontFileError, missing_fonts, missing_fonts_note};
    use crate::FaceTable;
    use cutlass_eval::Fonts;
    use std::path::{Path, PathBuf};

    const SAMPLE: &[u8] = include_bytes!("../../font/fixtures/sample.ttf");
    const OTHER: &[u8] = include_bytes!("../../font/fixtures/colr.ttf");
    const SAMPLE_TTC: &[u8] = include_bytes!("../../font/fixtures/sample.ttc");

    struct Folder(PathBuf);

    impl Folder {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("cutlass-own-fonts-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(path.join("from")).expect("folder");
            Self(path)
        }

        fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join("from").join(name);
            std::fs::write(&path, bytes).expect("file");
            path
        }

        fn kept(&self) -> PathBuf {
            self.0.join("Fonts")
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn add(path: &Path, folder: &Path) -> Result<String, FontFileError> {
        let font = FontFile::read(path, folder, &FaceTable::scan(&[folder]))?;
        font.keep(folder)?;
        Ok(font.name)
    }

    #[test]
    fn a_font_file_is_kept_once_and_found_by_the_next_scan() {
        let folder = Folder::new("kept");
        let kept = folder.kept();
        let path = folder.file("My Face@Bold#1.TTF", SAMPLE);
        assert_eq!(add(&path, &kept).as_deref(), Ok("My Face-Bold-1.ttf"));
        let table = FaceTable::scan(&[&kept]);
        assert_eq!(table.face("My Face-Bold-1.ttf"), Some(SAMPLE));
        // The same file again is the one that is here.
        assert_eq!(add(&path, &kept).as_deref(), Ok("My Face-Bold-1.ttf"));
        // Another font of that name is numbered; neither is written over.
        let other = folder.file("My Face@Bold#1.TTF", OTHER);
        assert_eq!(add(&other, &kept).as_deref(), Ok("My Face-Bold-1 2.ttf"));
        assert_eq!(add(&other, &kept).as_deref(), Ok("My Face-Bold-1 2.ttf"));
        let table = FaceTable::scan(&[&kept]);
        assert_eq!(table.face("My Face-Bold-1.ttf"), Some(SAMPLE));
        assert!(table.face("My Face-Bold-1 2.ttf").is_some());
        // A collection is kept whole, its faces listed each on its own.
        let set = folder.file("Set.ttc", SAMPLE_TTC);
        assert_eq!(add(&set, &kept).as_deref(), Ok("Set.ttc"));
        assert_eq!(
            FaceTable::scan(&[&kept]).file_name("Set.ttc").as_deref(),
            Some("Set.ttc#0")
        );
        assert_eq!(std::fs::read_dir(&kept).expect("kept").count(), 3);
    }

    #[test]
    fn what_is_not_a_font_is_refused_and_nothing_is_kept() {
        let folder = Folder::new("refused");
        let kept = folder.kept();
        let text = folder.file("notes.txt", SAMPLE);
        assert!(matches!(add(&text, &kept), Err(FontFileError::Kind(_))));
        let words = folder.file("words.ttf", b"these are only words, not a font");
        assert!(matches!(
            add(&words, &kept),
            Err(FontFileError::NotAFont(_))
        ));
        // Cut anywhere, it reads as a font or is refused, and never more.
        for part in 1..16 {
            let cut = folder.file("cut.ttf", &SAMPLE[..SAMPLE.len() * part / 16]);
            assert!(matches!(add(&cut, &kept), Err(FontFileError::NotAFont(_))));
        }
        let gone = folder.0.join("from/gone.ttf");
        assert!(matches!(
            add(&gone, &kept),
            Err(FontFileError::Unreadable(_))
        ));
        std::fs::create_dir(folder.0.join("from/folder.ttf")).expect("folder");
        let inner = folder.0.join("from/folder.ttf");
        assert!(matches!(
            add(&inner, &kept),
            Err(FontFileError::Unreadable(_))
        ));
        assert!(!kept.exists());
    }

    #[test]
    fn a_project_names_the_fonts_that_are_not_here() {
        let titles = |fonts: &[&str]| cutlass_model::Draft {
            materials: cutlass_model::Materials {
                texts: fonts
                    .iter()
                    .map(|font| cutlass_model::MaterialText {
                        font_path: (*font).to_owned(),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            },
            ..cutlass_model::Draft::empty("d")
        };
        let mut draft = titles(&["Here.ttf", "Gone.ttf", "Gone.ttf", ""]);
        draft.materials.drafts.push(cutlass_model::MaterialDraft {
            draft: Some(Box::new(titles(&["Deep.otf"]))),
            ..Default::default()
        });
        let table = FaceTable::named("Here.ttf", SAMPLE.to_vec());
        let missing = missing_fonts(&draft, &table);
        assert_eq!(missing, ["Gone.ttf", "Deep.otf"]);
        let note = missing_fonts_note(&missing).expect("note");
        assert!(note.contains("Gone.ttf, Deep.otf"), "{note}");
        assert_eq!(missing_fonts_note(&[]), None);
    }
}
