//! The faces the window's words are drawn in when its own lack them.
//!
//! The window carries faces for Latin, Greek and Cyrillic. Every other
//! script comes from the faces already on the computer, through the
//! [`FaceTable`] titles use, so nothing more is shipped and a face is in
//! memory once. A language with no face for its script is still offered,
//! and [`label`] says so.
//!
//! These faces only ever follow the window's own in a family. egui draws
//! what one face has as one run, and an Arabic face that came first would
//! take the spaces and digits too, and turn them round.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use cutlass_font::LineMetrics;
use cutlass_i18n::{Language, t, within};
use cutlass_playback::{Han, SharedFace};
use egui::epaint::text::VariationCoords;
use egui::{Context, FallbackRequest, FontData, FontFamily, FontInsert, FontProvider, FontTweak};

use crate::face::FaceTable;

/// Gives the window the faces its language and its user's names need.
#[derive(Default)]
pub struct WindowFonts {
    /// What the window draws with now; `None` before the first time.
    shown: Option<(Arc<FaceTable>, Language)>,
}

impl WindowFonts {
    /// Draw with `table` in the language of the moment from here on. Call
    /// it before anything of a frame is drawn. True when either changed:
    /// egui then forgets the faces it found, since the ones for another
    /// language may have the same characters and draw them its way.
    pub fn follow(&mut self, table: &Arc<FaceTable>, ctx: &Context) -> bool {
        let language = cutlass_i18n::current();
        if let Some((shown, of)) = &self.shown
            && Arc::ptr_eq(shown, table)
            && *of == language
        {
            return false;
        }
        self.shown = Some((Arc::clone(table), language));
        let provider = Installed::new(table, language, crate::language::preferred());
        ctx.set_font_providers(vec![Arc::new(provider)]);
        true
    }
}

/// How a list of languages shows `language`: its own name, or when no face
/// of `table` draws that, its tag and that it needs a font.
#[must_use]
pub fn label(language: Language, table: &FaceTable) -> std::borrow::Cow<'static, str> {
    if draws(language, table) {
        language.name().into()
    } else {
        t!("settings-language-no-font", language = language.tag()).into()
    }
}

/// Whether `table` has the faces to show the window in `language`.
#[must_use]
pub fn draws(language: Language, table: &FaceTable) -> bool {
    foreign(language).all(|character| table.window_draws(character))
}

/// Whether `language` is written in what the window's own faces hold.
#[must_use]
pub fn draws_itself(language: Language) -> bool {
    foreign(language).next().is_none()
}

/// The faces that were read ahead, and whether they all are by now.
#[derive(Clone)]
struct Ahead {
    table: Weak<FaceTable>,
    done: Arc<AtomicBool>,
}

fn ahead() -> egui::Id {
    egui::Id::unique("faces read ahead")
}

#[cfg(test)]
pub(crate) fn are_read_ahead(ctx: &Context) -> bool {
    ctx.data(|data| data.get_temp::<Ahead>(ahead()).is_some())
}

/// Read the faces that the names of all languages are drawn in, on a thread
/// of their own, once for each `table`. Call it when a list of languages is
/// about to open: its first frame would wait for tens of megabytes otherwise.
pub fn read_ahead(table: &Arc<FaceTable>, ctx: &Context) {
    let known: Option<Ahead> = ctx.data(|data| data.get_temp(ahead()));
    if known.is_some_and(|known| std::ptr::eq(known.table.as_ptr(), Arc::as_ptr(table))) {
        return;
    }
    let done = Arc::new(AtomicBool::new(false));
    let started = Ahead {
        table: Arc::downgrade(table),
        done: Arc::clone(&done),
    };
    ctx.data_mut(|data| data.insert_temp(ahead(), started));
    let (han, _) = han(cutlass_i18n::current(), crate::language::preferred());
    let table = Arc::clone(table);
    let read = move || {
        for character in cutlass_i18n::languages().iter().copied().flat_map(foreign) {
            // The list asks whether there is a face, and egui for the face.
            let _ = (
                table.window_draws(character),
                table.window_face(character, han),
            );
        }
        done.store(true, Ordering::Release);
    };
    // Without a thread the list reads them itself.
    if let Err(error) = std::thread::Builder::new()
        .name("faces-ahead".to_owned())
        .spawn(read)
    {
        cutlass_logger::warn!("the languages' faces are not read ahead: {error}");
    }
}

/// How a window in `language` draws Han characters, on a computer whose user
/// reads the languages `reads`, and which of those said so.
fn han(language: Language, reads: &[String]) -> (Option<Han>, Option<&String>) {
    let own = Han::of_language(language.tag());
    if own.is_some() {
        return (own, None);
    }
    // In a language without Han characters, those in the names of files and
    // clips are most likely of one the user reads.
    let tag = reads.iter().find(|tag| Han::of_language(tag).is_some());
    (tag.and_then(|tag| Han::of_language(tag)), tag)
}

/// The characters of `language` that the window's own faces lack: those of
/// its name and of the first words of Settings. A few words stand for the
/// whole script, so a new language needs nothing written down here.
fn foreign(language: Language) -> impl Iterator<Item = char> {
    let words = within(language, || {
        [
            language.name().to_owned(),
            t!("settings-language").to_owned(),
            t!("settings-language-system", language = ""),
        ]
    });
    words
        .concat()
        .chars()
        .collect::<Vec<_>>()
        .into_iter()
        .filter(|character| {
            !matches!(
                &cutlass_text::script_tag(*character),
                b"Zyyy" | b"Zinh" | b"Zzzz" | b"Latn" | b"Grek" | b"Cyrl"
            )
        })
}

/// The faces on the computer, as egui asks for them.
struct Installed {
    table: Arc<FaceTable>,
    /// How Han characters are drawn.
    han: Option<Han>,
    /// The faces of the languages the window is most likely to show, which
    /// go ahead of any found later. Without them the first name met in
    /// another script would decide: a Korean one would bring a face that
    /// has Han characters as well, and draw the Japanese with them.
    first: Vec<SharedFace>,
}

impl Installed {
    /// The faces of `table` for a window in `language`, on a computer whose
    /// user reads the languages `reads`, the preferred one first.
    fn new(table: &Arc<FaceTable>, language: Language, reads: &[String]) -> Self {
        let mut languages = vec![language];
        let (han, read) = han(language, reads);
        if let Some(tag) = read {
            languages.push(cutlass_i18n::choose("", std::slice::from_ref(tag)));
        }
        let mut first: Vec<SharedFace> = Vec::new();
        for character in languages.into_iter().flat_map(foreign) {
            if let Some(face) = table.window_face(character, han)
                && !first.iter().any(|known| known.name() == face.name())
            {
                first.push(face);
            }
        }
        Self {
            table: Arc::clone(table),
            han,
            first,
        }
    }
}

impl FontProvider for Installed {
    /// The window's own faces are asked for before these.
    fn fonts_for_family(&self, _family: &FontFamily) -> Vec<FontInsert> {
        self.first.iter().filter_map(insert).collect()
    }

    fn font_for(&self, request: &FallbackRequest<'_>) -> Option<FontInsert> {
        let character = request.cluster.chars().next()?;
        insert(&self.table.window_face(character, self.han)?)
    }
}

/// `face` as egui takes one: the table's bytes, not a copy of them, and set
/// level with the window's own words.
fn insert(face: &SharedFace) -> Option<FontInsert> {
    let font = cutlass_font::read(face.as_ref()).ok()?;
    // A style of a face that varies is that face with its setting noted in
    // a table of our own, which egui does not read.
    let coords = VariationCoords::new(font.settings().iter().map(|(tag, value)| (tag, *value)));
    let tweak = FontTweak {
        y_offset_factor: lowered(font.line_metrics(), font.units_per_em()),
        coords,
        ..FontTweak::default()
    };
    let data = FontData::from_blob(Arc::new(face.clone()), 0).tweak(tweak);
    Some(FontInsert::new(face.name(), data, Vec::new()))
}

/// How far below where egui puts it a face with these lines stands level
/// with the window's words, as a part of the type's size.
///
/// egui lines up the middles of two faces' lines, and their baselines only
/// meet when both reach as far above and below them. The Mac's Japanese
/// face leaves half its size between lines, all of it at the foot, and
/// would stand a seventh too high.
fn lowered(line: LineMetrics, units_per_em: u16) -> f32 {
    /// From the middle of a line down to its baseline.
    #[allow(clippy::cast_precision_loss)]
    fn below_middle(line: LineMetrics, units_per_em: u16) -> f32 {
        (line.ascent + line.descent - line.gap) as f32 / 2.0 / f32::from(units_per_em.max(1))
    }
    let own = cutlass_font::read(epaint_default_fonts::UBUNTU_LIGHT).map_or(0.0, |font| {
        below_middle(font.line_metrics(), font.units_per_em())
    });
    // A face whose numbers are nonsense is not thrown out of its line.
    (own - below_middle(line, units_per_em)).clamp(-0.4, 0.4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_eval::Fonts;

    /// Water, which every one of these has; the second has kana as well and
    /// the third Hangul.
    const HAN: &[u8] = include_bytes!("../../../crates/font/fixtures/han.ttf");
    const KANA: &[u8] = include_bytes!("../../../crates/font/fixtures/han-kana.ttf");
    const HANGUL: &[u8] = include_bytes!("../../../crates/font/fixtures/han-hangul.ttf");
    const WATER: char = '水';

    fn language(tag: &str) -> Language {
        Language::from_tag(tag).unwrap()
    }

    /// Faces as a Windows has for ja, ko, zh-CN and zh-TW.
    fn windows() -> Arc<FaceTable> {
        Arc::new(FaceTable::from_pairs(
            [
                ("msyh.ttc", HAN),
                ("msjh.ttc", HAN),
                ("malgun.ttf", HANGUL),
                ("YuGothR.ttc", KANA),
            ]
            .map(|(name, bytes)| (name.to_owned(), bytes.to_vec()))
            .to_vec(),
        ))
    }

    /// Whether one pass of a window has a face for each of `characters`, and
    /// the faces it found on the way.
    fn pass(ctx: &Context, characters: &str) -> (Vec<bool>, Vec<String>) {
        let mut answer = Default::default();
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            let font = egui::FontId::proportional(14.0);
            answer = ui.fonts_mut(|fonts| {
                let had = characters
                    .chars()
                    .map(|character| fonts.has_glyph(&font, character))
                    .collect();
                let found = fonts.discovered_fonts().iter();
                (had, found.map(|font| font.name.clone()).collect())
            });
        });
        output.textures_delta.clear();
        answer
    }

    #[test]
    fn each_language_draws_han_its_own_way_and_a_new_one_starts_afresh() {
        let table = windows();
        let title = table.fallback(WATER, false).map(<[u8]>::as_ptr);
        let ctx = Context::default();
        let mut fonts = WindowFonts::default();
        for (tag, face) in [
            ("ja", "YuGothR.ttc"),
            ("ko", "malgun.ttf"),
            ("zh-CN", "msyh.ttc"),
            ("zh-TW", "msjh.ttc"),
            ("ja", "YuGothR.ttc"),
        ] {
            within(language(tag), || {
                assert!(fonts.follow(&table, &ctx), "{tag}");
                assert_eq!(pass(&ctx, "a水"), (vec![true, true], vec![face.into()]));
                // The same language and the same faces: nothing to do again.
                assert!(!fonts.follow(&table, &ctx));
                assert_eq!(pass(&ctx, "水").1, [face]);
            });
        }
        assert_eq!(table.fallback(WATER, false).map(<[u8]>::as_ptr), title);
    }

    #[test]
    fn a_font_that_is_added_is_drawn_with_at_once() {
        let ctx = Context::default();
        let mut fonts = WindowFonts::default();
        within(language("ko"), || {
            assert!(fonts.follow(&Arc::default(), &ctx));
            assert_eq!(pass(&ctx, "가").0, [false]);
            assert!(fonts.follow(&windows(), &ctx));
            assert_eq!(pass(&ctx, "가").0, [true]);
        });
    }

    #[test]
    fn a_character_no_face_has_brings_none() {
        let ctx = Context::default();
        within(language("ja"), || {
            WindowFonts::default().follow(&windows(), &ctx);
            assert_eq!(pass(&ctx, "\u{E01}"), (vec![false], vec![]));
        });
    }

    #[test]
    fn a_language_the_user_reads_says_how_han_is_drawn_in_one_without_it() {
        let table = windows();
        let reads = |tags: &[&str]| -> Vec<String> { tags.iter().map(|&tag| tag.into()).collect() };
        let han =
            |shown: &str, tags: &[&str]| Installed::new(&table, language(shown), &reads(tags)).han;
        assert_eq!(han("de", &["de-DE", "ja-JP", "zh-CN"]), Some(Han::Japanese));
        assert_eq!(han("de", &["zh-Hant-HK"]), Some(Han::Traditional));
        assert_eq!(han("zh-CN", &["ja-JP"]), Some(Han::Simplified));
        assert_eq!(han("de", &["de-DE"]), None);
    }

    #[test]
    fn a_face_is_the_tables_bytes_and_not_a_copy() {
        let table = windows();
        let face = table.window_face(WATER, Some(Han::Korean)).unwrap();
        let font = insert(&face).unwrap();
        assert_eq!(font.name, "malgun.ttf");
        assert_eq!(
            font.data.bytes().as_ptr(),
            table.face("malgun.ttf").unwrap().as_ptr()
        );
    }

    #[test]
    fn a_language_without_a_font_says_so_by_its_tag() {
        let none = FaceTable::default();
        for language in cutlass_i18n::languages() {
            let shown = label(*language, &none);
            assert_eq!(draws(*language, &none), draws_itself(*language));
            if draws_itself(*language) {
                assert_eq!(shown, language.name());
            } else {
                assert_eq!(shown, format!("{} (needs a font)", language.tag()));
            }
        }
        for own in ["en", "de", "es", "fr", "id", "it", "pt-BR", "ru"] {
            assert!(draws_itself(language(own)), "{own}");
        }
        for other in ["ar", "hi", "ja", "ko", "zh-CN", "zh-TW"] {
            assert!(!draws_itself(language(other)), "{other}");
        }
        // Water alone is not Japanese.
        assert!(!draws(language("ja"), &windows()));
    }

    /// A face in a file, as the ones on a computer are.
    #[test]
    fn faces_that_were_read_ahead_need_no_file_any_more() {
        let folder = std::env::temp_dir().join(format!("cutlass-ahead-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let letters: &[u8] = include_bytes!("../../../crates/font/fixtures/right-to-left.ttf");
        std::fs::write(folder.join("Letters.ttf"), letters).unwrap();
        let table = Arc::new(FaceTable::scan(&[&folder]));
        let ctx = Context::default();
        read_ahead(&table, &ctx);
        let started: Ahead = ctx.data(|data| data.get_temp(ahead())).unwrap();
        let from = std::time::Instant::now();
        while !started.done.load(Ordering::Acquire) {
            assert!(from.elapsed().as_secs() < 60, "they are never read");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(table.face("Letters.ttf").is_some());
        assert!(draws(language("ar"), &table));

        // The same faces are not read again, and others are.
        let again = |table: &Arc<FaceTable>| -> bool {
            read_ahead(table, &ctx);
            let now: Ahead = ctx.data(|data| data.get_temp(ahead())).unwrap();
            !Arc::ptr_eq(&now.done, &started.done)
        };
        assert!(!again(&table));
        assert!(again(&windows()));
    }

    #[test]
    fn a_face_is_lowered_until_its_baseline_meets_the_windows() {
        let line = |ascent, descent, gap| LineMetrics {
            ascent,
            descent,
            gap,
        };
        let own = cutlass_font::read(epaint_default_fonts::UBUNTU_LIGHT).unwrap();
        let own = lowered(own.line_metrics(), own.units_per_em());
        assert!(own.abs() < 1e-6, "the window's own stays where it is");
        // As much above and below its middle, twice as finely drawn.
        let near = |a: f32, b: f32| (a - b).abs() < 1e-6;
        let fine = lowered(line(1760, -240, 0), 2000);
        assert!(near(lowered(line(880, -120, 0), 1000), fine));
        // Room between lines raises a face by half of it.
        assert!(near(lowered(line(880, -120, 200), 1000), fine + 0.1));
        // Numbers that make no sense, and no size at all.
        assert!(near(lowered(line(-30_000, -30_000, 0), 16), 0.4));
        assert!(near(lowered(line(30_000, 0, 0), 0), -0.4));
    }

    /// An Arabic face that took the spaces and digits would turn them round.
    #[test]
    fn the_windows_own_faces_come_first_in_every_family_and_language() {
        let table = crate::face::installed();
        for shown in cutlass_i18n::languages() {
            within(*shown, || {
                let ctx = Context::default();
                crate::view::install_fonts(&ctx);
                WindowFonts::default().follow(&table, &ctx);
                let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                    ui.fonts_mut(|fonts| {
                        let families = fonts.definitions().families.clone();
                        assert!(families.len() >= 4, "answers and code have their own");
                        for (family, own) in &families {
                            let faces = fonts.characters(family);
                            for character in " 0aZ()/:.".chars() {
                                let first = faces.get(&character).and_then(|names| names.first());
                                assert!(
                                    first.is_some_and(|name| own.contains(name)),
                                    "{} {family:?} {character:?}: {first:?}",
                                    shown.tag()
                                );
                            }
                        }
                    });
                });
                output.textures_delta.clear();
            });
        }
    }
}
