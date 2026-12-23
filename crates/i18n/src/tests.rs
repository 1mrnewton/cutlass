#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use fluent_bundle::FluentValue;
use unic_langid::{CharacterDirection, LanguageIdentifier};

use crate::catalog::{Catalog, Folder};
use crate::support::format;
use crate::{
    CATALOG, EMBEDDED, Language, both, choose, current, decimal, languages, matches, text, within,
};
use crate::{scan, t};

/// The languages the app shipped with first. A new one is found without a line
/// here, and nothing in this file may name how many there are.
const TAGS: [&str; 14] = [
    "en", "ar", "de", "es", "fr", "hi", "id", "it", "ja", "ko", "pt-BR", "ru", "zh-CN", "zh-TW",
];

fn language(tag: &str) -> Language {
    Language::from_tag(tag).unwrap_or_else(|| panic!("no {tag}"))
}

/// A catalog of `(tag, text)`, each language in one file.
fn catalog_of(folders: &[(&str, &str)]) -> &'static Catalog {
    let folders = folders
        .iter()
        .map(|(tag, text)| Folder {
            tag: (*tag).to_owned().into(),
            files: vec![("menu.ftl".into(), (*text).to_owned().into())],
            pseudo: false,
        })
        .collect();
    Box::leak(Box::new(Catalog::new(folders)))
}

fn say(catalog: &'static Catalog, tag: &str, key: &str) -> &'static str {
    let language = catalog.tagged(tag).unwrap();
    catalog.text(language, catalog.slot(key), key)
}

fn fill(catalog: &Catalog, tag: &str, key: &str, variables: &[(&str, FluentValue<'_>)]) -> String {
    let language = catalog.tagged(tag).unwrap();
    catalog.format(language, catalog.slot(key), key, variables)
}

#[test]
fn every_registered_language_names_itself() {
    let tags: Vec<&str> = languages().iter().map(|language| language.tag()).collect();
    assert_eq!(tags.first(), Some(&"en"));
    for tag in TAGS {
        assert!(tags.contains(&tag), "{tag} is gone: {tags:?}");
    }
    let names: BTreeSet<&str> = languages().iter().map(|language| language.name()).collect();
    assert_eq!(names.len(), tags.len(), "{names:?}");
    for language in languages() {
        assert_ne!(language.name(), language.tag());
        let known: LanguageIdentifier = language.tag().parse().unwrap();
        let rtl = known.character_direction() == CharacterDirection::RTL;
        assert_eq!(language.rtl(), rtl, "{}", language.tag());
    }
    assert_eq!(language("pt-br").name(), "Português (Brasil)");
}

#[test]
fn every_embedded_file_reads_without_a_complaint() {
    for (tag, files) in EMBEDDED {
        for (name, words) in *files {
            let read = fluent_bundle::FluentResource::try_new((*words).to_owned());
            assert!(read.is_ok(), "{tag}/{name}");
        }
    }
    // Reading a language resolves its messages without variables.
    for language in languages() {
        for key in CATALOG.keys() {
            let slot = CATALOG.slot(&key).unwrap();
            if let Some(words) = CATALOG.plain(*language, slot) {
                assert!(!words.is_empty(), "{key}");
            }
        }
    }
}

#[test]
fn a_message_a_language_lacks_shows_in_english() {
    let catalog = catalog_of(&[
        (
            "en",
            "menu-save = Save\n    .tip = Saves it\nmenu-open = Open { $name }\nmenu-cut = Cut",
        ),
        ("de", "menu-cut = Schneiden"),
    ]);
    assert_eq!(say(catalog, "de", "menu-cut"), "Schneiden");
    assert_eq!(say(catalog, "de", "menu-save"), "Save");
    assert_eq!(say(catalog, "de", "menu-save.tip"), "Saves it");
    assert_eq!(
        fill(catalog, "de", "menu-open", &[("name", "a".into())]),
        "Open a"
    );
    assert_eq!(catalog.told(), 0, "an untranslated message is not an error");
}

#[test]
fn an_unknown_id_shows_its_own_words_and_is_logged_once() {
    let catalog = catalog_of(&[("en", "menu-save = Save")]);
    let words = say(catalog, "en", "menu-save-as");
    assert_eq!(words, "Save as");
    assert!(std::ptr::eq(words, say(catalog, "en", "menu-save-as")));
    assert_eq!(fill(catalog, "en", "menu-save-as", &[]), "Save as");
    assert_eq!(catalog.told(), 1);
    for blank in ["", "-", "menu-"] {
        assert_eq!(say(catalog, "en", blank), "Missing text");
    }
}

#[test]
fn wrong_ids_do_not_fill_memory() {
    let catalog = catalog_of(&[("en", "menu-save = Save")]);
    for index in 0..2_000 {
        assert!(!say(catalog, "en", &std::format!("menu-made-{index}")).is_empty());
    }
    assert_eq!(catalog.told(), 1024);
    assert_eq!(say(catalog, "en", "menu-made-1999"), "Missing text");
    assert_eq!(say(catalog, "en", "menu-save"), "Save");
}

#[test]
fn plurals_follow_each_language() {
    let catalog = catalog_of(&[
        (
            "en",
            "menu-clips = { $count ->\n [one] { $count } clip\n *[other] { $count } clips\n }",
        ),
        (
            "ar",
            "menu-clips = { $count ->\n [zero] صفر\n [one] واحد\n [two] اثنان\n [few] قليل\n [many] كثير\n *[other] آخر\n }",
        ),
        (
            "ru",
            "menu-clips = { $count ->\n [one] { $count } клип\n [few] { $count } клипа\n *[many] { $count } клипов\n }",
        ),
        ("ja", "menu-clips = クリップ{ $count }個"),
        (
            "pt-BR",
            "menu-clips = { $count ->\n [one] { $count } clipe\n *[other] { $count } clipes\n }",
        ),
    ]);
    let count =
        |tag: &str, count: i64| fill(catalog, tag, "menu-clips", &[("count", count.into())]);
    for (number, words) in [
        (0, "صفر"),
        (1, "واحد"),
        (2, "اثنان"),
        (3, "قليل"),
        (10, "قليل"),
        (11, "كثير"),
        (99, "كثير"),
        (100, "آخر"),
        (103, "قليل"),
    ] {
        assert_eq!(count("ar", number), words, "{number}");
    }
    for (number, words) in [
        (1, "1 клип"),
        (2, "2 клипа"),
        (5, "5 клипов"),
        (11, "11 клипов"),
        (21, "21 клип"),
        (112, "112 клипов"),
    ] {
        assert_eq!(count("ru", number), words);
    }
    assert_eq!(count("ja", 1), "クリップ1個");
    assert_eq!(count("ja", 5), "クリップ5個");
    // Nought is singular in Brazil and plural in English.
    assert_eq!(count("pt-BR", 0), "0 clipe");
    assert_eq!(count("pt-BR", 1), "1 clipe");
    assert_eq!(count("pt-BR", 2), "2 clipes");
    assert_eq!(count("en", 0), "0 clips");
}

/// The CLDR's rules, written out a second time.
fn expected_plural(tag: &str, number: f64) -> Option<&'static str> {
    let whole = number.fract() == 0.0;
    let (tens, hundreds) = (number % 10.0, number % 100.0);
    let one = |is_one: bool| if is_one { "one" } else { "other" };
    Some(match tag {
        "ja" | "ko" | "id" | "zh-CN" | "zh-TW" => "other",
        "en" | "de" | "it" | "es" => one(number == 1.0),
        "fr" | "pt-BR" => one(number < 2.0),
        "hi" => one(number <= 1.0),
        "ru" if !whole => "other",
        "ru" if tens == 1.0 && hundreds != 11.0 => "one",
        "ru" if (2.0..=4.0).contains(&tens) && !(12.0..=14.0).contains(&hundreds) => "few",
        "ru" => "many",
        "ar" if !whole => "other",
        "ar" if number == 0.0 => "zero",
        "ar" if number == 1.0 => "one",
        "ar" if number == 2.0 => "two",
        "ar" if (3.0..=10.0).contains(&hundreds) => "few",
        "ar" if hundreds >= 11.0 => "many",
        "ar" => "other",
        _ => return None,
    })
}

#[test]
fn every_language_counts_as_the_cldr_says() {
    let forms = "menu-n = { $n ->\n [zero] zero\n [one] one\n [two] two\n [few] few\n [many] many\n *[other] other\n }";
    let tags = || languages().iter().map(|language| language.tag());
    let folders: Vec<(&str, &str)> = tags().map(|tag| (tag, forms)).collect();
    let catalog = catalog_of(&folders);
    for tag in tags() {
        for step in 0..2_400 {
            let number = f64::from(step) / 2.0;
            let Some(expected) = expected_plural(tag, number) else {
                // A language is not held up for want of its rule here.
                assert!(!TAGS.contains(&tag), "{tag} has lost its rule");
                break;
            };
            let words = fill(catalog, tag, "menu-n", &[("n", number.into())]);
            assert_eq!(words, expected, "{tag} {number}");
        }
    }
}

#[test]
fn arabic_plurals_hold_past_a_hundred_and_for_fractions() {
    let catalog = catalog_of(&[
        ("en", "menu-n = { $count ->\n [one] x\n *[other] y\n }"),
        (
            "ar",
            "menu-n = { $count ->\n [3] ثلاثة\n [few] ق{ $count }\n *[other] آ{ $count }\n }",
        ),
    ]);
    for (number, words) in [
        (3.0, "ثلاثة"),
        (103.0, "ق103"),
        (1004.0, "ق1004"),
        (3.5, "آ3.5"),
        (-104.0, "ق-104"),
    ] {
        assert_eq!(
            fill(catalog, "ar", "menu-n", &[("count", number.into())]),
            words
        );
    }
}

#[test]
fn only_a_right_to_left_language_isolates_its_variables() {
    let catalog = catalog_of(&[
        (
            "en",
            "language-direction = ltr\nmenu-saved = Saved { $name }",
        ),
        ("ar", "menu-saved = تم حفظ { $name }"),
        ("de", "menu-saved = { $name } gesichert"),
    ]);
    // Direction comes from `language.ftl`, which this catalog's `ar` lacks.
    let name = [("name", FluentValue::from("a.mp4"))];
    assert_eq!(fill(catalog, "ar", "menu-saved", &name), "تم حفظ a.mp4");
    assert_eq!(fill(catalog, "de", "menu-saved", &name), "a.mp4 gesichert");

    let arabic = Folder {
        tag: "ar".into(),
        files: vec![
            ("language.ftl".into(), "language-direction = rtl".into()),
            ("menu.ftl".into(), "menu-saved = تم حفظ { $name }".into()),
        ],
        pseudo: false,
    };
    let english = Folder {
        tag: "en".into(),
        files: vec![("menu.ftl".into(), "menu-saved = Saved { $name }".into())],
        pseudo: false,
    };
    let catalog = Catalog::new(vec![arabic, english]);
    assert_eq!(
        fill(&catalog, "ar", "menu-saved", &name),
        "تم حفظ \u{2068}a.mp4\u{2069}"
    );
    assert_eq!(fill(&catalog, "en", "menu-saved", &name), "Saved a.mp4");
}

#[test]
fn choosing_a_language() {
    let pick = |setting: &str, system: &[&str]| {
        let system: Vec<String> = system.iter().map(|tag| (*tag).to_owned()).collect();
        CATALOG.choose(None, setting, &system).tag()
    };
    for (system, tag) in [
        ("zh-Hant-HK", "zh-TW"),
        ("zh-Hant", "zh-TW"),
        ("zh-TW", "zh-TW"),
        ("zh-HK", "zh-TW"),
        ("zh-MO", "zh-TW"),
        ("zh_TW.UTF-8", "zh-TW"),
        ("zh", "zh-CN"),
        ("zh-SG", "zh-CN"),
        ("zh-Hans-HK", "zh-CN"),
        ("pt-PT", "pt-BR"),
        ("pt", "pt-BR"),
        ("pt_BR", "pt-BR"),
        ("in", "id"),
        ("in-ID", "id"),
        ("de-AT", "de"),
        ("DE-de", "de"),
        ("ar-EG-u-nu-latn", "ar"),
        ("en-GB", "en"),
        ("nl", "en"),
        ("C", "en"),
        ("", "en"),
        ("-", "en"),
        ("no such tag \u{0} é", "en"),
    ] {
        assert_eq!(pick("", &[system]), tag, "{system}");
    }
    assert_eq!(pick("", &[]), "en");
    assert_eq!(pick("", &["nl-NL", "fr-CA", "de"]), "fr");
    assert_eq!(pick("", &["en-US", "de"]), "en");
    assert_eq!(pick("ja", &["de"]), "ja");
    assert_eq!(pick("en", &["de"]), "en");
    assert_eq!(
        pick("tlh", &["de"]),
        "de",
        "an unknown setting follows the system"
    );
    assert_eq!(pick("tlh", &[]), "en");
}

#[test]
fn a_forced_language_comes_before_the_setting() {
    let system = ["de".to_owned()];
    assert_eq!(CATALOG.choose(Some("ko"), "ja", &system).tag(), "ko");
    assert_eq!(CATALOG.choose(Some("nonsense"), "ja", &system).tag(), "ja");
    if std::env::var_os(crate::LANGUAGE_ENV).is_none() {
        assert_eq!(choose("", &system).tag(), "de");
    }
}

#[test]
fn two_threads_keep_their_own_language() {
    let both_in = Barrier::new(2);
    let run = |tag: &'static str, name: &'static str| {
        within(language(tag), || {
            for _ in 0..100 {
                both_in.wait();
                assert_eq!(current().tag(), tag);
                assert_eq!(t!("language-name"), name);
            }
        });
        assert_eq!(current().tag(), "en");
    };
    thread::scope(|scope| {
        scope.spawn(|| run("de", "Deutsch"));
        scope.spawn(|| run("ar", "العربية"));
    });
}

#[test]
fn within_nests_and_survives_a_panic() {
    within(language("de"), || {
        within(language("ja"), || assert_eq!(current().tag(), "ja"));
        assert_eq!(current().tag(), "de");
        let failed = std::panic::catch_unwind(|| within(language("ko"), || panic!("on purpose")));
        assert!(failed.is_err());
        assert_eq!(current().tag(), "de");
    });
}

#[test]
fn a_damaged_file_keeps_its_sound_messages() {
    let catalog = catalog_of(&[
        ("en", "menu-save = Save\nmenu-cut = Cut\nmenu-copy = Copy"),
        (
            "de",
            "menu-save = Sichern\nmenu-cut = { $\n}}}} \u{0} = [\n\nmenu-copy = Kopieren\nmenu-copy = Zweimal",
        ),
        ("fr", "\u{feff}{{{{"),
    ]);
    assert_eq!(say(catalog, "de", "menu-save"), "Sichern");
    assert_eq!(say(catalog, "de", "menu-cut"), "Cut");
    assert_eq!(say(catalog, "de", "menu-copy"), "Kopieren");
    assert_eq!(say(catalog, "fr", "menu-save"), "Save");
    assert_eq!(catalog.about(catalog.tagged("fr").unwrap()).name, "fr");
}

#[test]
fn a_translation_that_does_not_resolve_falls_back_once_logged() {
    let catalog = catalog_of(&[
        (
            "en",
            "menu-a = One\nmenu-b = Two\nmenu-c = Three\nmenu-saved = Saved { $name }",
        ),
        (
            "de",
            "menu-a = { menu-b }\nmenu-b = { menu-a }\nmenu-c = {\"\"}\nmenu-saved = { $datei } gesichert",
        ),
    ]);
    assert_eq!(say(catalog, "de", "menu-a"), "One");
    assert_eq!(say(catalog, "de", "menu-b"), "Two");
    assert_eq!(say(catalog, "de", "menu-c"), "Three", "never a blank");
    assert_eq!(catalog.told(), 3);
    for _ in 0..3 {
        let words = fill(catalog, "de", "menu-saved", &[("name", "a".into())]);
        assert_eq!(words, "Saved a");
    }
    assert_eq!(catalog.told(), 4);
}

#[test]
fn a_missing_variable_shows_english_and_does_not_panic() {
    let catalog = catalog_of(&[
        (
            "en",
            "menu-saved = Saved { $name }\nmenu-only = { $count ->\n [one] a\n *[other] b\n }",
        ),
        ("de", "menu-saved = { $name } gesichert"),
    ]);
    assert_eq!(fill(catalog, "de", "menu-saved", &[]), "Saved {$name}");
    let words = say(catalog, "de", "menu-saved");
    assert_eq!(words, "Saved {$name}");
    assert!(std::ptr::eq(words, say(catalog, "de", "menu-saved")));
    assert!(!fill(catalog, "de", "menu-only", &[]).is_empty());
}

#[test]
fn odd_numbers_do_not_panic() {
    for number in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        1e-300,
        -1.5,
        0.1 + 0.2,
    ] {
        for language in languages() {
            let words = within(*language, || t!("sample-clips", count = number));
            assert!(!words.is_empty());
        }
    }
    let _ = t!("sample-clips", count = i64::MIN);
    let _ = t!("sample-clips", count = u64::MAX);
}

#[test]
fn the_apps_language_and_the_spoken_one_have_names_of_their_own() {
    for language in languages() {
        within(*language, || {
            assert_ne!(
                t!("settings-language"),
                t!("settings-speech-language"),
                "{}",
                language.tag()
            );
        });
    }
}

#[test]
fn an_arabic_proxy_is_no_agent() {
    // The word for an agent, which the assistant is, and its plural.
    let agent = |words: &str| words.contains("وكيل") || words.contains("وكلاء");
    let mut proxies = 0;
    within(language("ar"), || {
        for key in CATALOG.keys() {
            let (english, arabic) = both(&key);
            if english.to_lowercase().contains("prox") {
                proxies += 1;
                assert!(!agent(arabic), "{key}: {arabic}");
            }
        }
    });
    assert!(proxies >= 3);
}

#[test]
fn a_fraction_has_the_sign_its_language_writes() {
    let size = |language| {
        within(language, || {
            t!(
                "settings-speech-note",
                about = "",
                size = decimal(2.5, 1),
                license = "MIT"
            )
        })
    };
    for tag in ["de", "es", "fr", "id", "it", "pt-BR", "ru"] {
        assert!(size(language(tag)).contains("2,5"), "{tag}");
    }
    for tag in ["en", "ar", "hi", "ja", "ko", "zh-CN", "zh-TW"] {
        assert!(size(language(tag)).contains("2.5"), "{tag}");
    }
}

#[test]
fn a_fraction_keeps_its_plural_and_its_places() {
    let root = Scratch::new("fractions");
    let choice = "menu-size = { $size ->\n    [one] { $size } one\n   *[other] { $size } other\n }";
    root.write("en/menu.ftl", choice);
    for (tag, sign) in [("de", ","), ("fr", ","), ("lt", ",")] {
        root.write(
            &std::format!("{tag}/language.ftl"),
            &std::format!("language-name = {tag}\nlanguage-decimal = {sign}"),
        );
        root.write(&std::format!("{tag}/menu.ftl"), choice);
    }
    let catalog = root.catalog();
    let say =
        |tag: &str, size: FluentValue<'_>| fill(&catalog, tag, "menu-size", &[("size", size)]);
    for (tag, size, shown) in [
        ("en", decimal(1.0, 1), "1.0 other"),
        ("en", decimal(1.0, 0), "1 one"),
        ("en", 1.5.into(), "1.5 other"),
        ("de", decimal(1.0, 1), "1,0 other"),
        ("de", decimal(-2.549, 2), "-2,55 other"),
        ("de", decimal(-0.01, 1), "0,0 other"),
        ("de", 1.5.into(), "1,5 other"),
        ("de", 1.into(), "1 one"),
        // One and a half is singular in French.
        ("fr", 1.5.into(), "1,5 one"),
        ("fr", decimal(2.0, 1), "2,0 other"),
        // Through a stand-in for the rules that misread it.
        ("lt", 21.5.into(), "21,5 other"),
        // What is no number is no fraction either, and text is left alone.
        ("de", decimal(f64::INFINITY, 1), "inf other"),
        ("de", "2.5".into(), "2.5 other"),
    ] {
        assert_eq!(say(tag, size), shown, "{tag}");
    }
    assert!(say("de", decimal(0.1, usize::MAX)).starts_with("0,1"));
}

#[test]
fn a_language_is_added_by_adding_its_folder() {
    let root = Scratch::new("new-language");
    root.write(
        "en/language.ftl",
        "language-name = English\nlanguage-direction = ltr",
    );
    root.write("en/menu.ftl", "menu-save = Save\nmenu-cut = Cut");
    let tags = |root: &Scratch| {
        let catalog = root.catalog();
        let languages = catalog.languages().iter();
        let tags: Vec<String> = languages
            .map(|one| catalog.about(*one).tag.clone())
            .collect();
        tags
    };
    assert_eq!(tags(&root), ["en"]);

    // Everything a translator does: one folder. This one has no `cut`, and a
    // glossary that is not a message file.
    root.write(
        "sw/language.ftl",
        "language-name = Kiswahili\nlanguage-direction = ltr\nlanguage-decimal = .",
    );
    root.write("sw/menu.ftl", "menu-save = Hifadhi");
    root.write("sw/glossary.txt", "clip = klipu");
    // What an operating system leaves behind is not a language.
    root.write(".DS_Store", "");
    root.write("notes.txt", "");
    root.write("empty/readme.txt", "");

    assert_eq!(tags(&root), ["en", "sw"]);
    let catalog: &'static Catalog = Box::leak(Box::new(root.catalog()));
    let swahili = catalog.tagged("sw").unwrap();
    assert_eq!(catalog.about(swahili).name, "Kiswahili");
    assert_eq!(catalog.choose(None, "", &["sw-KE".to_owned()]), swahili);
    assert_eq!(say(catalog, "sw", "menu-save"), "Hifadhi");
    assert_eq!(say(catalog, "sw", "menu-cut"), "Cut");

    // The build script writes the same find into the app.
    let code = scan::embed(&scan::scan(&root.0).unwrap());
    assert!(code.contains("(\"sw\", &["), "{code}");
    assert!(code.contains("(\"menu.ftl\", include_str!("), "{code}");
    assert!(!code.contains("glossary"), "{code}");
}

#[test]
fn locales_without_english_do_not_build() {
    let root = Scratch::new("no-english");
    root.write("de/menu.ftl", "menu-save = Sichern");
    assert!(scan::scan(&root.0).is_err());
    assert!(scan::scan(&root.0.join("absent")).is_err());
}

#[test]
fn the_stretched_english_is_accented_longer_and_in_brackets() {
    if !cfg!(debug_assertions) {
        assert_eq!(Language::from_tag("en-XA"), None);
        return;
    }
    let pseudo = language("en-XA");
    assert!(
        !languages().contains(&pseudo),
        "the picker does not offer it"
    );
    within(pseudo, || {
        assert_eq!(t!("sample-plain"), "[Ñóóthííñg tóó séééé hééréé]");
        // A variable stays as it was given.
        assert_eq!(
            t!("sample-saved", name = "a cue.mp4"),
            "[Sáávééd a cue.mp4]"
        );
        let clips = t!("sample-clips", count = 1);
        assert_eq!(clips, "[1 çlííp]");
    });
    let line = "Follow the system language and restart nothing when it changes";
    let longer = crate::pseudo::accent(line).chars().count() as f32 / line.len() as f32;
    assert!((1.25..1.45).contains(&longer), "{longer}");
}

#[test]
fn search_finds_both_languages() {
    within(language("de"), || {
        assert_eq!(both("language-name"), ("English", "Deutsch"));
        for query in ["eng", "DEUTSCH", ""] {
            assert!(matches("language-name", query), "{query}");
        }
        assert!(!matches("language-name", "日本"));
    });
    within(language("es"), || {
        assert!(matches("language-name", "espanol"))
    });
}

#[test]
fn an_effect_is_found_by_its_english_or_its_translated_name() {
    let catalog = catalog_of(&[
        (
            "en",
            "effect-grain = Film grain\neffect-zoom = Zoom blur\neffect-new = Halftone",
        ),
        (
            "ar",
            "effect-grain = حُبَيْبات الفيلم\neffect-zoom = ضبابية التكبير",
        ),
        (
            "ja",
            "effect-grain = フィルムグレイン\neffect-zoom = ズームブラー",
        ),
    ]);
    let ids = ["effect-grain", "effect-zoom", "effect-new"];
    let found = |tag: &str, query: &str| -> Vec<&str> {
        let language = catalog.tagged(tag).unwrap();
        ids.into_iter()
            .filter(|id| catalog.matches(language, id, query))
            .collect()
    };
    for tag in ["en", "ar", "ja"] {
        assert_eq!(found(tag, "Grain"), ["effect-grain"], "{tag}");
        assert_eq!(found(tag, "blur zoom"), ["effect-zoom"], "{tag}");
        assert_eq!(found(tag, "  "), ids, "{tag}");
        assert_eq!(found(tag, "sparkle"), [""; 0], "{tag}");
        // Not translated yet: English still finds it.
        assert_eq!(found(tag, "halft"), ["effect-new"], "{tag}");
    }
    // As people type: no vowel marks, a plain alef, kana of any kind.
    assert_eq!(found("ar", "حبيبات"), ["effect-grain"]);
    assert_eq!(found("ar", "ألتكبير"), ["effect-zoom"]);
    assert_eq!(found("ar", "film حبيبات"), ["effect-grain"]);
    for query in ["グレイン", "ぐれいん", "ｸﾞﾚｲﾝ"] {
        assert_eq!(found("ja", query), ["effect-grain"], "{query}");
    }
    // Another language's word is not looked for.
    assert_eq!(found("ja", "حبيبات"), [""; 0]);
    assert_eq!(found("en", "グレイン"), [""; 0]);
}

/// What a library asks on every frame while something is typed in its search
/// field: 300 names. A coarse bound, for the wall clock of a busy computer.
#[test]
fn searching_a_library_is_quick() {
    within(language("ar"), || {
        let best = (0..3)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..300 {
                    std::hint::black_box(matches("language-name", "عرب"));
                }
                start.elapsed()
            })
            .min()
            .unwrap();
        println!("300 names: {best:?}");
        assert!(best < Duration::from_millis(100), "{best:?}");
    });
}

#[test]
fn ids_made_at_run_time() {
    crate::keys!("sample-", "language-name");
    for part in ["plain", "plain.tooltip"] {
        assert!(!text(&std::format!("sample-{part}")).is_empty());
    }
    assert_eq!(text("sample-plain.tooltip"), "A longer line about it");
    assert_eq!(format("sample-saved", &[("name", "a".into())]), "Saved a");
    assert_eq!(format("sample-plain", &[]), "Nothing to see here");
}

/// A frame asks for a few hundred of these. The bound is far above what they
/// take (about a hundredth of it) and far below formatting each time.
#[test]
fn a_hundred_thousand_lookups_are_quick() {
    let german = language("de");
    within(german, || {
        // The same words each time, not a copy.
        assert!(std::ptr::eq(text("language-name"), t!("language-name")));
        let best = (0..3)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..100_000 {
                    std::hint::black_box(t!("language-name"));
                }
                start.elapsed()
            })
            .min()
            .unwrap();
        println!("100,000 lookups: {best:?}");
        assert!(best < Duration::from_millis(400), "{best:?}");
    });
}

/// A folder of its own in the system's temporary one, removed at the end.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let name = format!("cutlass-i18n-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, path: &str, words: &str) {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, words).unwrap();
    }

    fn catalog(&self) -> Catalog {
        let folders = scan::scan(&self.0)
            .unwrap()
            .into_iter()
            .map(|found| Folder {
                tag: found.tag.into(),
                files: found
                    .files
                    .into_iter()
                    .map(|(name, path)| (name.into(), fs::read_to_string(path).unwrap().into()))
                    .collect(),
                pseudo: false,
            });
        Catalog::new(folders.collect())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
