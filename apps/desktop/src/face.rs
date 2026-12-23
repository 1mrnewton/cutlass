//! The faces the desktop offers for text clips.
//!
//! The table itself is shared with the phones; this module says where a
//! desktop keeps its fonts: the system's folders, the person's own, the
//! `Fonts` folder of the Cutlass home, and a `fonts` folder shipped beside
//! the app. Only names are read at the start; a face's file is read when a
//! frame first asks for it. A few open faces are part of the program
//! itself, so a system with no fonts still has a face to set text in, and
//! one with no emoji face still draws emoji; the title families of
//! `cutlass_fonts` are listed on every system, among its own; and its
//! symbol faces draw the signs no other face on the system has.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

pub use cutlass_playback::FaceTable;
use cutlass_playback::{FontFile, FontFileError};

/// The faces new text starts in, best first: the first one found is the
/// default. These draw Latin with kerning and ligatures from OpenType
/// tables on each system.
const DEFAULT_FACES: &[&str] = &[
    "Arial.ttf",
    "arial.ttf",
    "Geneva.ttf",
    "NewYork.ttf",
    "DejaVuSans.ttf",
    "LiberationSans-Regular.ttf",
    // The face that is part of the program, where none of those is.
    "Ubuntu-Light.ttf",
];

/// A face that is part of the program: its file name, its bytes, and its
/// credit for the licenses screen.
#[derive(Clone, Copy, Debug)]
pub struct BuiltIn {
    pub name: &'static str,
    pub bytes: &'static [u8],
    pub family: &'static str,
    pub author: &'static str,
    /// The license's name, as its text gives it.
    pub license: &'static str,
    /// The face's home.
    pub link: &'static str,
    /// The license text, word for word.
    pub text: &'static str,
}

/// The faces the window itself is drawn with, so offering them for titles
/// adds nothing to the download. They are where a character is looked for
/// last. The title families the program ships are in `cutlass_fonts`.
pub const BUILT_IN: &[BuiltIn] = &[
    BuiltIn {
        name: "Ubuntu-Light.ttf",
        bytes: epaint_default_fonts::UBUNTU_LIGHT,
        family: "Ubuntu Light",
        author: "Dalton Maag, for Canonical",
        license: "Ubuntu Font Licence 1.0",
        link: "https://design.ubuntu.com/font",
        text: include_str!("../licenses/fonts/Ubuntu-Light.txt"),
    },
    BuiltIn {
        name: "Hack-Regular.ttf",
        bytes: epaint_default_fonts::HACK_REGULAR,
        family: "Hack",
        author: "Source Foundry",
        license: "MIT, with the Bitstream Vera license",
        link: "https://github.com/source-foundry/Hack",
        text: include_str!("../licenses/fonts/Hack-Regular.txt"),
    },
    BuiltIn {
        name: "NotoEmoji-Regular.ttf",
        bytes: epaint_default_fonts::NOTO_EMOJI_REGULAR,
        family: "Noto Emoji",
        author: "Google",
        license: "SIL Open Font License 1.1",
        link: "https://fonts.google.com/noto/specimen/Noto+Emoji",
        text: include_str!("../licenses/fonts/NotoEmoji-Regular.txt"),
    },
];

/// The folders fonts are looked for in, on this system.
fn folders(own: PathBuf) -> Vec<PathBuf> {
    let mut folders = Vec::new();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if cfg!(target_os = "macos") {
        folders.push(PathBuf::from("/System/Library/Fonts"));
        folders.push(PathBuf::from("/Library/Fonts"));
        folders.extend(home.map(|home| home.join("Library/Fonts")));
    } else if cfg!(target_os = "windows") {
        let windows =
            std::env::var_os("WINDIR").map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from);
        folders.push(windows.join("Fonts"));
        folders.extend(
            std::env::var_os("LOCALAPPDATA")
                .map(|local| PathBuf::from(local).join("Microsoft\\Windows\\Fonts")),
        );
    } else {
        folders.push(PathBuf::from("/usr/share/fonts"));
        folders.push(PathBuf::from("/usr/local/share/fonts"));
        if let Some(home) = home {
            folders.push(home.join(".fonts"));
            folders.push(home.join(".local/share/fonts"));
        }
    }
    folders.push(own);
    // Fonts shipped with the app: beside the program, or in a bundle's
    // resources.
    if let Ok(program) = std::env::current_exe()
        && let Some(beside) = program.parent()
    {
        folders.push(beside.join("fonts"));
        folders.push(beside.join("../Resources/fonts"));
    }
    folders
}

/// The faces found on this system, looked for once.
#[must_use]
pub fn installed() -> Arc<FaceTable> {
    static FACES: OnceLock<Arc<FaceTable>> = OnceLock::new();
    Arc::clone(FACES.get_or_init(|| Arc::new(found(own_folder()))))
}

/// Where the fonts a person adds are kept.
fn own_folder() -> PathBuf {
    cutlass_storage::desktop_home().fonts()
}

/// The faces on this system now, with those in the folder `own`.
fn found(own: PathBuf) -> FaceTable {
    let built_in: Vec<(&str, &'static [u8])> = BUILT_IN
        .iter()
        .map(|face| (face.name, face.bytes))
        .collect();
    let bundled: Vec<(&str, &'static [u8])> = cutlass_fonts::files().collect();
    let symbols: Vec<(&str, &'static [u8])> = cutlass_fonts::symbol_files().collect();
    FaceTable::scan(&folders(own))
        .with_bundled(&bundled)
        .with_built_in(&symbols)
        .with_built_in(&built_in)
        .preferring(DEFAULT_FACES)
}

/// The faces a window or an MCP host draws with, and the folder it adds
/// to. A copy is the same faces: a font added through one is in all.
#[derive(Clone)]
pub struct Faces {
    now: Arc<Mutex<Arc<FaceTable>>>,
    folder: PathBuf,
}

impl Faces {
    /// The faces [`installed`], adding to Cutlass's own fonts folder.
    #[must_use]
    pub fn installed() -> Self {
        Self::kept_in(own_folder())
    }

    /// The faces [`installed`], adding to `folder`.
    #[must_use]
    pub fn kept_in(folder: PathBuf) -> Self {
        Self {
            now: Arc::new(Mutex::new(installed())),
            folder,
        }
    }

    /// Draw with `table` alone.
    #[cfg(test)]
    pub fn use_now(&self, table: FaceTable) {
        *self.now.lock().unwrap_or_else(PoisonError::into_inner) = Arc::new(table);
    }

    /// The faces as they are now.
    #[must_use]
    pub fn now(&self) -> Arc<FaceTable> {
        Arc::clone(&self.now.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Add the font file at `path`: the name a title is set in it by.
    /// Without `keep` it is only read, and named as it would be.
    pub fn add(&self, path: &Path, keep: bool) -> Result<String, FontFileError> {
        let table = self.now();
        let font = FontFile::read(path, &self.folder, &table)?;
        if let Some(name) = table.file_name(&font.name) {
            return Ok(name);
        }
        if !keep {
            return Ok(font.name);
        }
        font.keep(&self.folder)?;
        cutlass_logger::info!("added the font {} from {}", font.name, path.display());
        let table = Arc::new(found(self.folder.clone()).sharing(&table));
        let name = table
            .file_name(&font.name)
            .ok_or_else(|| FontFileError::NotAFont(path.to_owned()))?;
        *self.now.lock().unwrap_or_else(PoisonError::into_inner) = table;
        Ok(name)
    }

    /// The name of the font `asked` for: one here by its name, or the
    /// file at a full path, added when `keep` says so.
    pub fn find(&self, asked: &str, keep: bool) -> Result<String, String> {
        if asked.contains(['/', '\\']) {
            let path = Path::new(asked);
            if !path.is_absolute() {
                return Err(format!("{asked} is not a full path to a font file"));
            }
            return self.add(path, keep).map_err(|error| error.to_string());
        }
        self.now().file_name(asked).ok_or_else(|| {
            format!(
                "no font on this computer has the file name {asked}; the full path of a .ttf, \
                 .otf or .ttc file adds one"
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{BUILT_IN, DEFAULT_FACES, FaceTable, folders, installed};

    #[test]
    fn the_title_families_the_program_ships_are_listed_with_every_weight() {
        use cutlass_eval::Fonts;
        let bundled: Vec<(&str, &'static [u8])> = cutlass_fonts::files().collect();
        let table = FaceTable::default().with_bundled(&bundled);
        let labels: Vec<String> = table
            .labelled()
            .into_iter()
            .map(|(_, label)| label)
            .collect();
        // A file to a style is one entry; a family in one file that
        // varies is an entry for each weight its maker named.
        for label in [
            "Bebas Neue Regular",
            "Poppins SemiBold",
            "Inter Regular",
            "Inter Bold",
            "Inter Black",
            "Montserrat Thin",
            "Montserrat Black",
            "Nunito Regular",
            "Fredoka Bold",
            "Playfair Display Italic",
            "Gentium Book Plus",
            "Gentium Book Plus Bold",
            "Permanent Marker Regular",
        ] {
            assert!(
                labels.iter().any(|have| have == label),
                "{label}: {labels:?}"
            );
        }
        // In the order of their labels, each once.
        let mut sorted = labels.clone();
        sorted.sort_by_key(|label| label.to_lowercase());
        sorted.dedup();
        assert_eq!(labels, sorted);
        assert!(labels.len() > 100, "{} entries", labels.len());
        // Every entry reads as a face, and a weight is the face set to
        // it: Inter's bold is wider than its regular.
        for name in table.names() {
            let bytes = table.face(&name).unwrap_or_else(|| panic!("{name}"));
            assert!(cutlass_font::read(bytes).is_ok(), "{name}");
        }
        let width = |name: &str| {
            let font = cutlass_font::read(table.face(name).expect("bytes")).expect("font");
            let glyph = font.glyph_id('m').expect("map").expect("m");
            font.advance(glyph).expect("advance")
        };
        assert!(width("Inter[opsz,wght].ttf@Bold") > width("Inter[opsz,wght].ttf"));
        // The family's bold is its bold weight, and a family with an
        // italic file gives it.
        let (bold, is_bold, _) = table
            .styled("Inter[opsz,wght].ttf", true, false)
            .expect("bold");
        assert!(is_bold);
        assert_eq!(Some(bold), table.face("Inter[opsz,wght].ttf@Bold"));
        let (italic, _, is_italic) = table.styled("Lora[wght].ttf", false, true).expect("italic");
        assert!(is_italic);
        assert_eq!(Some(italic), table.face("Lora-Italic[wght].ttf"));
        let (styled, is_bold, is_italic) = table
            .styled("Poppins-Regular.ttf", true, true)
            .expect("bold italic");
        assert!(is_bold && is_italic);
        assert_eq!(Some(styled), table.face("Poppins-BoldItalic.ttf"));
    }

    #[test]
    fn a_sign_no_title_face_draws_is_drawn_by_a_shipped_symbol_face() {
        use cutlass_eval::Fonts;
        let bundled: Vec<(&str, &'static [u8])> = cutlass_fonts::files().collect();
        let symbols: Vec<(&str, &'static [u8])> = cutlass_fonts::symbol_files().collect();
        // A system with no fonts of its own: scissors, a note of music,
        // undo, the command key and a tick are still drawn.
        let table = FaceTable::default()
            .with_bundled(&bundled)
            .with_built_in(&symbols);
        for sign in ['\u{2702}', '\u{266A}', '\u{21B6}', '\u{2318}', '\u{2713}'] {
            let face = table
                .fallback(sign, false)
                .unwrap_or_else(|| panic!("U+{:04X}", u32::from(sign)));
            let font = cutlass_font::read(face).expect("face");
            assert!(matches!(font.glyph_id(sign), Ok(Some(_))));
        }
        // They are faces of the table like any other.
        let names = table.names();
        for (name, _) in &symbols {
            assert!(names.iter().any(|have| have == name), "{name}");
        }
    }

    #[test]
    fn the_faces_that_are_part_of_the_program_draw_and_carry_their_license() {
        use cutlass_eval::Fonts;
        let table = FaceTable::default()
            .with_built_in(
                &BUILT_IN
                    .iter()
                    .map(|face| (face.name, face.bytes))
                    .collect::<Vec<_>>(),
            )
            .preferring(DEFAULT_FACES);
        // Every one reads as a face and is offered, and with no other
        // font on the system new text starts in the sans face.
        assert_eq!(table.names().len(), BUILT_IN.len());
        assert_eq!(table.name(), "Ubuntu-Light.ttf");
        for face in BUILT_IN {
            let font = cutlass_font::read(face.bytes).expect(face.name);
            assert!(font.glyph_count() > 100, "{}", face.name);
            // Its license is named and its text is there to show.
            assert!(!face.license.is_empty() && !face.author.is_empty());
            assert!(face.text.len() > 500, "{}", face.name);
            assert!(face.link.starts_with("https://"));
            assert!(
                BUILT_IN
                    .iter()
                    .filter(|other| other.name == face.name)
                    .count()
                    == 1
            );
        }
        // Letters come from the sans face, and an emoji from the emoji
        // face even though it has no color.
        let sans = table.face("Ubuntu-Light.ttf").expect("sans");
        assert_eq!(table.fallback('A', false), Some(sans));
        assert_eq!(
            table.fallback('\u{1F600}', true),
            table.face("NotoEmoji-Regular.ttf")
        );
        // Each has outlines for what it is offered for.
        let drawn = |name: &str, character: char| {
            let font = cutlass_font::read(table.face(name).expect(name)).expect(name);
            let glyph = font.glyph_id(character).expect("map").expect("glyph");
            !font.outline(glyph).expect("outline").contours.is_empty()
        };
        assert!(drawn("Ubuntu-Light.ttf", 'A') && drawn("Ubuntu-Light.ttf", '\u{E9}'));
        assert!(drawn("Hack-Regular.ttf", 'A'));
        assert!(drawn("NotoEmoji-Regular.ttf", '\u{1F600}'));
    }

    #[test]
    fn the_folders_hold_the_homes_own_and_the_apps() {
        let folders = folders(super::own_folder());
        assert!(folders.contains(&cutlass_storage::desktop_home().fonts()));
        assert!(folders.iter().any(|folder| folder.ends_with("fonts")));
        assert!(folders.len() >= 4);
    }

    #[test]
    fn the_faces_are_looked_for_once() {
        let first = installed();
        let again = installed();
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        // Whatever the system has, the default is one of its faces.
        assert_eq!(first.name().is_empty(), first.names().is_empty());
    }

    /// The window's face for Traditional Chinese is 55 MB on a Mac.
    #[test]
    fn a_font_that_is_added_does_not_have_the_others_read_again() {
        use cutlass_eval::Fonts;
        const SAMPLE: &[u8] = include_bytes!("../../../crates/font/fixtures/sample.ttf");
        const OTHER: &[u8] = include_bytes!("../../../crates/font/fixtures/han.ttf");
        let folder = std::env::temp_dir().join(format!("cutlass-added-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let own = folder.join("Fonts");
        std::fs::create_dir_all(&folder).unwrap();
        let (one, two) = (folder.join("Zz One.ttf"), folder.join("Zz Two.ttf"));
        std::fs::write(&one, SAMPLE).unwrap();
        std::fs::write(&two, OTHER).unwrap();
        let faces = super::Faces::kept_in(own);
        assert_eq!(faces.add(&one, true).unwrap(), "Zz One.ttf");
        let before = faces.now();
        let read = before.face("Zz One.ttf").unwrap().as_ptr();
        assert_eq!(faces.add(&two, true).unwrap(), "Zz Two.ttf");
        let after = faces.now();
        assert!(!std::sync::Arc::ptr_eq(&before, &after));
        assert_eq!(after.face("Zz One.ttf").unwrap().as_ptr(), read);
        assert!(after.face("Zz Two.ttf").is_some());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// For `/usr/bin/time -l`: the window in `CUTLASS_LANGUAGE_TAG` while
    /// `CUTLASS_ADDED` fonts are added one after another.
    #[test]
    #[ignore = "a measurement"]
    fn fonts_added_while_the_window_draws() {
        const SAMPLE: &[u8] = include_bytes!("../../../crates/font/fixtures/sample.ttf");
        let tag = std::env::var("CUTLASS_LANGUAGE_TAG").unwrap_or_else(|_| "zh-TW".to_owned());
        let added = std::env::var("CUTLASS_ADDED").map_or(3, |many| many.parse().unwrap());
        let folder = std::env::temp_dir().join(format!("cutlass-adding-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let faces = super::Faces::kept_in(folder.join("Fonts"));
        let ctx = egui::Context::default();
        crate::view::install_fonts(&ctx);
        let mut window = crate::ui_fonts::WindowFonts::default();
        cutlass_i18n::within(cutlass_i18n::Language::from_tag(&tag).unwrap(), || {
            for index in 0..=added {
                if index > 0 {
                    let path = folder.join(format!("Zz {index}.ttf"));
                    std::fs::write(&path, SAMPLE).unwrap();
                    faces.add(&path, true).unwrap();
                }
                let from = std::time::Instant::now();
                window.follow(&faces.now(), &ctx);
                let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                    ui.label(cutlass_i18n::t!("settings-language"));
                });
                output.textures_delta.clear();
                eprintln!("{index} added: a frame of {:?}", from.elapsed());
            }
        });
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// How long the scan takes and what it finds, on this machine.
    #[test]
    #[ignore = "prints what this machine's fonts give"]
    fn what_this_machine_gives() {
        let started = std::time::Instant::now();
        let table = FaceTable::scan(&folders(super::own_folder())).preferring(DEFAULT_FACES);
        let took = started.elapsed();
        let names = table.names();
        let line = format!(
            "{} faces in {took:?}; default {}; fallbacks {:?}\n",
            names.len(),
            table.name(),
            table.fallback_names()
        );
        std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes()).expect("stderr");
        // A fallback face is read when a character first needs it.
        use cutlass_eval::Fonts as _;
        for (character, emoji) in [('\u{1F600}', true), ('\u{4E2D}', false), ('\u{915}', false)] {
            let started = std::time::Instant::now();
            let size = table.fallback(character, emoji).map(<[u8]>::len);
            let line = format!(
                "U+{:04X}: {size:?} bytes in {:?}\n",
                u32::from(character),
                started.elapsed()
            );
            std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes()).expect("stderr");
        }
    }

    /// Draw a line in each title family the program ships, and in its
    /// bold where it has one, twelve to a frame, and write the frames as
    /// raw RGBA to be looked at: `CUTLASS_FONT_SHEET` is the path each
    /// frame's number and `.rgba` are added to.
    #[test]
    #[ignore = "writes frames drawn with the families the program ships"]
    #[allow(clippy::print_stdout)]
    fn a_sheet_of_the_shipped_families() {
        use cutlass_eval::Fonts;
        use cutlass_model::{Draft, MaterialText, Micros, Segment, TimeRange};
        let Ok(path) = std::env::var("CUTLASS_FONT_SHEET") else {
            return;
        };
        let bundled: Vec<(&str, &'static [u8])> = cutlass_fonts::files().collect();
        let fonts = FaceTable::default().with_bundled(&bundled);
        let labels = fonts.labelled();
        // Each family's first file as it is, and the bold of its family.
        let mut names: Vec<String> = Vec::new();
        for family in cutlass_fonts::FAMILIES {
            let first = family.files[0].0;
            names.push(first.to_owned());
            if let Some((bold, ..)) = fonts.styled(first, true, false)
                && let Some(name) = fonts
                    .names()
                    .into_iter()
                    .find(|name| fonts.face(name) == Some(bold))
            {
                names.push(name);
            }
        }
        for (page, names) in names.chunks(12).enumerate() {
            let mut draft = Draft::empty("families");
            draft.canvas_config.width = 1_280;
            draft.canvas_config.height = 720;
            for (index, name) in names.iter().enumerate() {
                let label = labels
                    .iter()
                    .find(|(have, _)| have == name)
                    .map_or(name.as_str(), |(_, label)| label.as_str());
                let id = format!("line{index}");
                let mut text = MaterialText::new(id.as_str());
                text.content = format!("{label}: Quick wafting zephyrs, 123 \u{25B}\u{254}\u{14B}");
                text.font_size = 34.0;
                text.font_path.clone_from(name);
                text.text_color = "#FFFFFF".to_owned();
                text.line_max_width = 1_240.0;
                text.alignment = 1;
                draft.materials.texts.push(text);
                let mut segment =
                    Segment::new(id.as_str(), id.as_str(), TimeRange::new(0, 1_000_000));
                segment.render_index = i32::try_from(index).expect("index") + 1;
                #[allow(clippy::cast_precision_loss)]
                {
                    segment.clip.transform.y = 0.88 - index as f64 * 0.16;
                }
                draft.tracks[0].segments.push(segment);
            }
            let frame = cutlass_eval::frame(
                &cutlass_eval::Snapshot::with_fonts(&draft, &fonts),
                Micros(0),
                &mut cutlass_renderer_software::SoftwareDevice::new(),
                &cutlass_engine::ReaderFactory::new(),
                &mut cutlass_eval::OpenClips::new(),
                0,
            )
            .expect("frame");
            let file = format!("{path}{page}.rgba");
            std::fs::write(&file, &frame.rgba).expect("write");
            println!("{file}");
        }
    }

    /// Draw titles in several scripts with this machine's faces and write
    /// the frame as raw RGBA, to be looked at. Runs when
    /// `CUTLASS_TEXT_FRAME` names the file to write.
    #[test]
    #[ignore = "writes a frame drawn with this machine's fonts"]
    fn a_frame_of_many_scripts() {
        use cutlass_model::{Draft, MaterialText, Micros, Segment, TimeRange};
        let Ok(path) = std::env::var("CUTLASS_TEXT_FRAME") else {
            return;
        };
        let fonts = installed();
        let mut draft = Draft::empty("scripts");
        draft.canvas_config.width = 1_280;
        draft.canvas_config.height = 720;
        let lines = [
            "Office waffle AVATAR: fi fl, na\u{EF}ve caf\u{E9} \u{1F600}\u{1F44D}\u{1F3FD}\u{1F1EC}\u{1F1ED}",
            "\u{645}\u{631}\u{62D}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645} 123 (abc) \u{628}\u{650}\u{633}\u{652}\u{645}\u{650} \u{627}\u{644}\u{644}\u{651}\u{64E}\u{647}\u{650}",
            "\u{928}\u{92E}\u{938}\u{94D}\u{924}\u{947} \u{926}\u{941}\u{928}\u{93F}\u{92F}\u{93E} \u{939}\u{93F}\u{928}\u{94D}\u{926}\u{940} \u{915}\u{94D}\u{937}\u{924}\u{94D}\u{930}\u{93F}\u{92F}",
            "\u{5E9}\u{5B8}\u{5C1}\u{5DC}\u{5D5}\u{5B9}\u{5DD} \u{5E2}\u{5D5}\u{5DC}\u{5DD} \u{4E2D}\u{6587}\u{5B57} \u{D55C}\u{AE00} \u{E44}\u{E17}\u{E22}",
            "\u{6771}\u{4EAC}\u{306F}\u{6674}\u{308C}\u{3001}\u{76F4}\u{3059} \u{4E2D}\u{6587}\u{76F4} 1\u{FE0F}\u{20E3} \u{D55C}\u{AD6D}\u{8A9E}",
            "\u{FDFD} bold, italic and underlined.",
        ];
        // With `CUTLASS_TEXT_FRAME_SET=2`, the scripts written by
        // syllable instead, each in whatever face the machine has for it.
        let second = [
            "\u{1797}\u{17B6}\u{179F}\u{17B6}\u{1781}\u{17D2}\u{1798}\u{17C2}\u{179A} \u{179F}\u{17D2}\u{179A}\u{17A1}\u{17B6}\u{1789}\u{17CB} \u{1780}\u{1798}\u{17D2}\u{1796}\u{17BB}\u{1787}\u{17B6} \u{1780}\u{17D2}\u{179A}\u{17BB}\u{1784}",
            "\u{1019}\u{103C}\u{1014}\u{103A}\u{1019}\u{102C} \u{1019}\u{1004}\u{103A}\u{1039}\u{1002}\u{101C}\u{102C}\u{1015}\u{102B} \u{1000}\u{103B}\u{103D}\u{1014}\u{103A}\u{1010}\u{1031}\u{102C}\u{103A} \u{1000}\u{103C}\u{1031}\u{102C}\u{1004}\u{103A}",
            "\u{F56}\u{F7C}\u{F51}\u{F0B}\u{F61}\u{F72}\u{F42}\u{F0B} \u{F56}\u{F40}\u{FB2}\u{F0B}\u{F64}\u{F72}\u{F66}\u{F0B}\u{F56}\u{F51}\u{F7A}\u{F0B}\u{F63}\u{F7A}\u{F42}\u{F66}\u{F0D} \u{F62}\u{F92}\u{FB1}\u{F63}\u{F0B}\u{F54}\u{F7C}",
            "\u{DC3}\u{DD2}\u{D82}\u{DC4}\u{DBD} \u{DC1}\u{DCA}\u{200D}\u{DBB}\u{DD3} \u{DBD}\u{D82}\u{D9A}\u{DCF} \u{D9A}\u{DCA}\u{200D}\u{DBB}\u{DD2}\u{DBA}\u{DCF}",
            "\u{A9A7}\u{A9B1}\u{A997}\u{A9AE} \u{A9B2}\u{A98F}\u{A9C0}\u{A9B1}\u{A9AB} \u{A98F}\u{A9BF}\u{A9A0}\u{A9BA}\u{A9B4}\u{A9A4}\u{A9C0}",
            "\u{E9E}\u{EB2}\u{EAA}\u{EB2}\u{EA5}\u{EB2}\u{EA7} \u{12A0}\u{121B}\u{122D}\u{129B} \u{540}\u{561}\u{575}\u{565}\u{580}\u{565}\u{576} \u{10E5}\u{10D0}\u{10E0}\u{10D7}\u{10E3}\u{10DA}\u{10D8} \u{7D2}\u{7DE}\u{7CF} \u{182E}\u{1823}\u{1829}\u{182D}\u{1823}\u{182F}",
        ];
        let set = std::env::var("CUTLASS_TEXT_FRAME_SET").unwrap_or_default();
        // With `CUTLASS_TEXT_FRAME_SET=3`, Mongolian in columns: two
        // lines down the page, the first on the left.
        let columns = set == "3";
        let third = [
            "\u{182E}\u{1823}\u{1829}\u{182D}\u{1823}\u{182F} \u{182A}\u{1822}\u{1834}\u{1822}\u{182D}\n\u{182E}\u{1823}\u{1829}\u{182D}\u{1823}\u{182F} \u{1824}\u{182F}\u{1824}\u{1830} 123",
            "",
            "",
            "",
            "",
            "",
        ];
        let styled = set != "2" && !columns;
        let lines = match set.as_str() {
            "2" => second,
            "3" => third,
            _ => lines,
        };
        for (index, line) in lines.iter().enumerate() {
            let id = format!("line{index}");
            let mut text = MaterialText::new(id.as_str());
            text.content = (*line).to_owned();
            text.font_size = 48.0;
            // `CUTLASS_TEXT_FRAME_FACE` sets every line in one face, by
            // the name the table has for it: `Skia.ttf@Black`.
            text.font_path = std::env::var("CUTLASS_TEXT_FRAME_FACE")
                .unwrap_or_else(|_| fonts.name().to_owned());
            text.text_color = "#FFFFFF".to_owned();
            text.line_max_width = if columns { 600.0 } else { 1_150.0 };
            text.alignment = if columns { 3 } else { 1 };
            text.typesetting = i32::from(columns);
            // The last line has a pattern on three of its words, each in
            // the family's own bold or italic face where it has one.
            if styled && index + 1 == lines.len() {
                use cutlass_model::PatternChange;
                let on = Some(true);
                let none = PatternChange::default();
                assert!(text.set_range_pattern(2, 6, PatternChange { bold: on, ..none }));
                assert!(text.set_range_pattern(8, 14, PatternChange { italic: on, ..none }));
                assert!(text.set_range_pattern(
                    19,
                    29,
                    PatternChange {
                        underline: on,
                        ..none
                    }
                ));
            }
            draft.materials.texts.push(text);
            let mut segment = Segment::new(id.as_str(), id.as_str(), TimeRange::new(0, 1_000_000));
            segment.render_index = i32::try_from(index).expect("index") + 1;
            #[allow(clippy::cast_precision_loss)]
            {
                segment.clip.transform.y = if columns {
                    0.0
                } else {
                    0.8 - index as f64 * 0.27
                };
            }
            draft.tracks[0].segments.push(segment);
        }
        let frame = cutlass_eval::frame(
            &cutlass_eval::Snapshot::with_fonts(&draft, &*fonts),
            Micros(0),
            &mut cutlass_renderer_software::SoftwareDevice::new(),
            &cutlass_engine::ReaderFactory::new(),
            &mut cutlass_eval::OpenClips::new(),
            0,
        )
        .expect("frame");
        std::fs::write(path, &frame.rgba).expect("write");
    }
}
