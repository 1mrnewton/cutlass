//! The faces a program draws its own window with, for the characters its
//! own faces lack.
//!
//! They are a [`FaceTable`]'s, so titles and the window have one search
//! and one copy of each face. Two things differ from a title. A Han
//! character is written a little differently in Japan, Korea, China and
//! Taiwan under one code, and the window draws it the way of its language,
//! while a title keeps the face it always had. And an emoji face is never
//! read for the window: it is tens of megabytes, for signs no word needs.

use std::sync::Arc;

use super::{Asker, FaceTable, fold};

/// Which country's way Han characters are drawn in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Han {
    Japanese,
    Korean,
    /// As in China and Singapore.
    Simplified,
    /// As in Taiwan, Hong Kong and Macau.
    Traditional,
}

impl Han {
    /// The way of the language `tag` names, such as `zh-TW`; `None` for a
    /// language written without Han characters.
    #[must_use]
    pub fn of_language(tag: &str) -> Option<Self> {
        let tag = tag.to_ascii_lowercase().replace('_', "-");
        let mut parts = tag.split('-');
        match parts.next()? {
            "ja" => Some(Self::Japanese),
            "ko" => Some(Self::Korean),
            "zh" => {
                // The script says it, and without one the region does.
                let parts: Vec<&str> = parts.collect();
                let traditional = parts.contains(&"hant")
                    || !parts.contains(&"hans")
                        && parts.iter().any(|part| matches!(*part, "tw" | "hk" | "mo"));
                Some(if traditional {
                    Self::Traditional
                } else {
                    Self::Simplified
                })
            }
            _ => None,
        }
    }

    /// The faces made for it, best first: those of macOS, of Windows, then
    /// of Linux. A name with a dot in it is a file's, with the face's place
    /// in a collection after it when it is not the first; any other is a
    /// family's, whose plain face is meant.
    fn faces(self) -> &'static [&'static str] {
        match self {
            Self::Japanese => &[
                "ヒラギノ角ゴシック W3.ttc",
                "YuGothR.ttc",
                "meiryo.ttc",
                "msgothic.ttc",
                "Noto Sans CJK JP",
                "Noto Sans JP",
                "Source Han Sans JP",
                "IPAGothic",
            ],
            Self::Korean => &[
                "AppleSDGothicNeo.ttc",
                "malgun.ttf",
                "Noto Sans CJK KR",
                "Noto Sans KR",
                "Source Han Sans KR",
                "NanumGothic",
            ],
            Self::Simplified => &[
                "PingFang SC",
                "Hiragino Sans GB.ttc",
                "STHeiti Light.ttc#1",
                "msyh.ttc",
                "simsun.ttc",
                "Noto Sans CJK SC",
                "Noto Sans SC",
                "Source Han Sans SC",
                "WenQuanYi Micro Hei",
                "WenQuanYi Zen Hei",
            ],
            Self::Traditional => &[
                "PingFang TC",
                "STHeiti Light.ttc",
                "msjh.ttc",
                "mingliu.ttc",
                "Noto Sans CJK TC",
                "Noto Sans TC",
                "Source Han Sans TC",
            ],
        }
    }
}

/// Whether `character` is drawn in the way of a [`Han`]: a Han character,
/// or one of the marks and wide forms set between them.
fn follows_han(character: char) -> bool {
    matches!(
        u32::from(character),
        0x3000..=0x303F | 0xFF00..=0xFF65 | 0xFFE0..=0xFFEF
    ) || &cutlass_text::script_tag(character) == b"Hani"
}

/// One face of a table, held with it: its bytes are the table's own, and
/// stay for as long as this does.
#[derive(Clone)]
pub struct SharedFace {
    table: Arc<FaceTable>,
    at: usize,
}

impl SharedFace {
    /// The name the table knows the face by.
    #[must_use]
    pub fn name(&self) -> &str {
        self.table
            .faces
            .get(self.at)
            .map_or("", |face| face.name.as_str())
    }
}

/// The face alone as a font file.
impl AsRef<[u8]> for SharedFace {
    fn as_ref(&self) -> &[u8] {
        self.table.bytes_at(self.at).unwrap_or(&[])
    }
}

impl std::fmt::Debug for SharedFace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("SharedFace")
            .field(&self.name())
            .finish()
    }
}

impl FaceTable {
    /// The face a window draws `character` in when its own faces lack it,
    /// with Han characters drawn as `han` says; `None` when no face here
    /// but one of emoji has it.
    ///
    /// The answer is remembered, so asking again is a look in a map.
    #[must_use]
    pub fn window_face(self: &Arc<Self>, character: char, han: Option<Han>) -> Option<SharedFace> {
        let at = self.find(character, Asker::Window { han })?;
        Some(SharedFace {
            table: Arc::clone(self),
            at,
        })
    }

    /// Whether a face here draws `character` in a window.
    #[must_use]
    pub fn window_draws(&self, character: char) -> bool {
        self.find(character, Asker::Window { han: None }).is_some()
    }

    pub(super) fn look_for_window(&self, character: char, han: Option<Han>) -> Option<usize> {
        let preferred = han.filter(|_| follows_han(character)).and_then(|han| {
            han.faces()
                .iter()
                .filter_map(|name| self.made_for_han(name))
                .find(|at| self.draws_at(*at, character))
        });
        preferred.or_else(|| {
            let written = self.fallbacks.iter().copied();
            let written = written.filter(|at| self.faces.get(*at).is_some_and(|face| !face.emoji));
            self.look(character, false, written.collect())
        })
    }

    /// The place of the face `name` means in [`Han::faces`].
    fn made_for_han(&self, name: &str) -> Option<usize> {
        if name.contains('.') {
            let file = fold(name);
            // A collection's first face is named with `#0` after the file.
            let first = format!("{file}#0");
            return self.faces.iter().position(|face| {
                let named = fold(&face.name);
                named == file || named == first
            });
        }
        let family = name.to_lowercase();
        self.faces
            .iter()
            .position(|face| face.plain && face.style.family == family)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Folder, named_face};
    use super::*;
    use cutlass_eval::Fonts;

    const HAN: &[u8] = include_bytes!("../../../font/fixtures/han.ttf");
    const KANA: &[u8] = include_bytes!("../../../font/fixtures/han-kana.ttf");
    const HANGUL: &[u8] = include_bytes!("../../../font/fixtures/han-hangul.ttf");
    const SAMPLE: &[u8] = include_bytes!("../../../font/fixtures/sample.ttf");
    const WATER: char = '水';

    fn scan(folder: &Folder) -> Arc<FaceTable> {
        Arc::new(FaceTable::scan(&[&folder.0]))
    }

    /// The file the window draws `character` from.
    fn drawn(table: &Arc<FaceTable>, character: char, han: Option<Han>) -> Option<String> {
        table
            .window_face(character, han)
            .map(|face| face.name().trim_end_matches("#0").to_owned())
    }

    const ALL: [Han; 4] = [
        Han::Japanese,
        Han::Korean,
        Han::Simplified,
        Han::Traditional,
    ];

    #[test]
    fn a_language_names_the_way_its_han_characters_are_drawn() {
        for (tag, han) in [
            ("ja", Some(Han::Japanese)),
            ("ja-JP", Some(Han::Japanese)),
            ("ko", Some(Han::Korean)),
            ("zh-CN", Some(Han::Simplified)),
            ("zh", Some(Han::Simplified)),
            ("zh-Hans-HK", Some(Han::Simplified)),
            ("zh_TW", Some(Han::Traditional)),
            ("zh-HK", Some(Han::Traditional)),
            ("zh-Hant", Some(Han::Traditional)),
            ("zh-Hant-CN", Some(Han::Traditional)),
            ("en", None),
            ("ar", None),
            ("", None),
        ] {
            assert_eq!(Han::of_language(tag), han, "{tag}");
        }
    }

    #[test]
    fn a_han_character_is_drawn_in_the_windows_language_and_a_title_keeps_its_face() {
        // What a Mac, a Windows and a Linux have, with one that draws it
        // for each of ja, ko, zh-CN and zh-TW.
        let mac = [
            ("ヒラキ\u{3099}ノ角コ\u{3099}シック W3.ttc", KANA),
            ("AppleSDGothicNeo.ttc", HANGUL),
            ("Hiragino Sans GB.ttc", HAN),
            ("STHeiti Light.ttc", HAN),
        ];
        let windows = [
            ("YuGothR.ttc", KANA),
            ("malgun.ttf", HANGUL),
            ("msyh.ttc", HAN),
            ("msjh.ttc", HAN),
        ];
        for files in [mac, windows] {
            let folder = Folder::new("window-han");
            for (name, bytes) in files {
                std::fs::write(folder.0.join(name), bytes).expect("face");
            }
            let table = scan(&folder);
            let title = |character| table.fallback(character, false).map(<[u8]>::as_ptr);
            let before = [WATER, 'あ', '가'].map(title);
            assert!(before.iter().all(Option::is_some));
            for (han, (name, _)) in ALL.into_iter().zip(files) {
                let shown = drawn(&table, WATER, Some(han)).expect("a face");
                assert_eq!(fold(&shown), fold(name), "{han:?}");
                // Kana and Hangul belong to one language each.
                let kana = drawn(&table, 'あ', Some(han)).expect("a face");
                assert_eq!(fold(&kana), fold(files[0].0));
                assert_eq!(drawn(&table, '가', Some(han)).as_deref(), Some(files[1].0));
            }
            // A title is drawn as it was, whichever language asked first.
            assert_eq!([WATER, 'あ', '가'].map(title), before);
            let untouched = scan(&folder);
            for character in [WATER, 'あ', '가'] {
                assert_eq!(
                    table.fallback(character, false),
                    untouched.fallback(character, false),
                );
            }
        }
    }

    #[test]
    fn a_face_is_found_by_its_family_where_file_names_say_nothing() {
        let folder = Folder::new("window-family");
        for (file, family, bold) in [
            ("a.ttf", "Noto Sans CJK KR", false),
            ("b.ttf", "Noto Sans CJK TC", true),
            ("c.ttf", "Noto Sans CJK TC", false),
            ("d.ttf", "Noto Sans CJK SC", false),
            ("e.ttf", "Noto Sans CJK JP", false),
        ] {
            let bytes = named_face(HAN, family, bold, false);
            std::fs::write(folder.0.join(file), bytes).expect("face");
        }
        let table = scan(&folder);
        let shown = ALL.map(|han| drawn(&table, WATER, Some(han)));
        let shown = shown.iter().map(|name| name.as_deref());
        // The plain face of Traditional, not the bold one before it.
        assert!(shown.eq([Some("e.ttf"), Some("a.ttf"), Some("d.ttf"), Some("c.ttf")]));
    }

    #[test]
    fn a_character_the_languages_face_lacks_comes_from_another_or_from_none() {
        let folder = Folder::new("window-lacks");
        std::fs::write(folder.0.join("msjh.ttc"), HAN).expect("face");
        std::fs::write(folder.0.join("Sample.ttf"), SAMPLE).expect("face");
        std::fs::write(folder.0.join("NotoColorEmoji.ttf"), KANA).expect("face");
        std::fs::write(folder.0.join("msyh.ttc"), b"not a font").expect("junk");
        let table = scan(&folder);
        // No Japanese face here: a Chinese one is better than a box.
        assert_eq!(
            drawn(&table, WATER, Some(Han::Japanese)).as_deref(),
            Some("msjh.ttc")
        );
        assert_eq!(drawn(&table, 'A', None).as_deref(), Some("Sample.ttf"));
        assert!(table.window_draws('A') && table.window_draws(WATER));
        // Only a face of emoji has it, which a title may use and the
        // window does not.
        assert!(table.fallback('あ', false).is_some());
        assert_eq!(drawn(&table, 'あ', Some(Han::Japanese)), None);
        assert!(!table.window_draws('あ') && !table.window_draws('\u{1780}'));
        assert!(!Arc::new(FaceTable::default()).window_draws('A'));
    }

    #[test]
    fn a_shared_face_is_the_tables_own_bytes_and_keeps_them() {
        let folder = Folder::new("window-shared");
        std::fs::write(folder.0.join("Sample.ttf"), SAMPLE).expect("face");
        let table = scan(&folder);
        let face = table.window_face('A', None).expect("a face");
        let own = table.face("Sample.ttf").expect("bytes").as_ptr();
        assert_eq!(face.as_ref().as_ptr(), own, "no copy");
        drop(table);
        assert_eq!(face.as_ref(), SAMPLE);
        assert_eq!(face.name(), "Sample.ttf");
    }
}
